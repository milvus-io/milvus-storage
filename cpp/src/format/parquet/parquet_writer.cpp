// Copyright 2023 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "milvus-storage/format/parquet/parquet_writer.h"

#include <memory>
#include <utility>

#include <arrow/io/memory.h>
#include <arrow/util/byte_size.h>
#include <fmt/format.h>
#include <parquet/metadata.h>
#include <parquet/properties.h>

#include "format/parquet/parquet_common.h"
#include "milvus-storage/common/config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/filesystem/upload_sizable.h"

namespace milvus_storage::parquet {

ParquetFileWriter::ParquetFileWriter(std::shared_ptr<arrow::Schema> schema,
                                     std::shared_ptr<arrow::fs::FileSystem> fs,
                                     const std::string& file_path,
                                     const milvus_storage::StorageConfig& storage_config,
                                     const std::shared_ptr<::parquet::WriterProperties>& writer_props)
    : fs_(std::move(fs)),
      schema_(std::move(schema)),
      file_path_(file_path),
      storage_config_(storage_config),
      sink_(nullptr),
      writer_(nullptr),
      writer_props_(internal::normalize_writer_properties(schema_, writer_props)),
      cached_batches_(),
      cached_batch_sizes_() {}

arrow::Result<std::unique_ptr<ParquetFileWriter>> ParquetFileWriter::Make(
    std::shared_ptr<arrow::fs::FileSystem> fs,
    std::shared_ptr<arrow::Schema> schema,
    const std::string& file_path,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto part_size,
                        milvus_storage::api::GetValue<int64_t>(properties, PROPERTY_FS_MULTI_PART_UPLOAD_SIZE));
  ARROW_ASSIGN_OR_RAISE(auto writer_properties, internal::convert_write_properties(properties));
  auto writer = std::unique_ptr<ParquetFileWriter>(new ParquetFileWriter(
      std::move(schema), std::move(fs), file_path, milvus_storage::StorageConfig{part_size}, writer_properties));
  ARROW_RETURN_NOT_OK(writer->init());
  return writer;
}

arrow::Result<std::unique_ptr<ParquetFileWriter>> ParquetFileWriter::Make(
    std::shared_ptr<arrow::Schema> schema,
    std::shared_ptr<arrow::fs::FileSystem> fs,
    const std::string& file_path,
    const milvus_storage::StorageConfig& storage_config,
    const std::shared_ptr<::parquet::WriterProperties>& writer_props) {
  auto writer = std::unique_ptr<ParquetFileWriter>(
      new ParquetFileWriter(std::move(schema), std::move(fs), file_path, storage_config, writer_props));
  ARROW_RETURN_NOT_OK(writer->init());
  return writer;
}

arrow::Status ParquetFileWriter::init() {
  if (!fs_) {
    return arrow::Status::Invalid("Invalid file system for parquet file writer");
  }

  ARROW_RETURN_NOT_OK(internal::validate_writer_codecs(schema_, *writer_props_));
  // Although the DIR is created in `column_group_writer`,
  // the current logic cannot be removed. It is still dependent
  // by `packed/`.
  ARROW_RETURN_NOT_OK(internal::ensure_local_parent_dir(fs_, file_path_));

  kv_metadata_ = std::make_shared<arrow::KeyValueMetadata>();

  // Try OpenOutputStreamWithUploadSize first, fall back to normal OpenOutputStream if not supported
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> sink_result;
  auto upload_size_fs = std::dynamic_pointer_cast<UploadSizable>(fs_);
  if (upload_size_fs) {
    sink_result = upload_size_fs->OpenOutputStreamWithUploadSize(file_path_, nullptr, storage_config_.part_size);
    // If not supported, fall back to normal OpenOutputStream
    if (!sink_result.ok() && sink_result.status().code() == arrow::StatusCode::NotImplemented) {
      sink_result = fs_->OpenOutputStream(file_path_);
    }
  } else {
    // Not an UploadSizable filesystem, use normal OpenOutputStream
    sink_result = fs_->OpenOutputStream(file_path_);
  }

  if (!sink_result.ok()) {
    return arrow::Status::IOError(fmt::format("Failed to open output stream: {}", sink_result.status().ToString()));
  }
  sink_ = std::move(sink_result).ValueOrDie();

  auto writer_result = ::parquet::arrow::FileWriter::Open(*schema_, arrow::default_memory_pool(), sink_, writer_props_);
  if (!writer_result.ok()) {
    return arrow::Status::IOError(
        fmt::format("Failed to create parquet writer: {}", writer_result.status().ToString()));
  }
  writer_ = std::move(writer_result).ValueOrDie();
  return arrow::Status::OK();
}

arrow::Status ParquetFileWriter::Write(const std::shared_ptr<arrow::RecordBatch> record) {
  if (closed_) {
    return arrow::Status::Invalid(fmt::format("Cannot write to a closed parquet writer. [file_path={}]", file_path_));
  }
  if (!record) {
    return arrow::Status::OK();
  }
  ARROW_ASSIGN_OR_RAISE(auto referenced_size, arrow::util::ReferencedBufferSize(*record));
  auto batch_size = static_cast<size_t>(referenced_size);
  cached_batches_.push_back(record);
  cached_batch_sizes_.push_back(batch_size);
  cached_size_ += batch_size;
  return arrow::Status::OK();
}

size_t ParquetFileWriter::GetRetainedBufferSize() const {
  return internal::compute_retained_buffer_size(cached_batches_);
}

arrow::Status ParquetFileWriter::Flush() {
  if (closed_) {
    return arrow::Status::Invalid(fmt::format("Cannot flush a closed parquet writer. [file_path={}]", file_path_));
  }
  return internal::flush_cached_batches(cached_batches_, cached_batch_sizes_, cached_size_,
                                        [this](const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,
                                               size_t group_size) { return write_row_group(batches, group_size); });
}

arrow::Status ParquetFileWriter::write_row_group(const std::vector<std::shared_ptr<arrow::RecordBatch>>& batch,
                                                 size_t row_group_size) {
  ARROW_RETURN_NOT_OK(writer_->NewBufferedRowGroup());
  size_t num_rows = 0;
  for (const auto& b : batch) {
    ARROW_RETURN_NOT_OK(writer_->WriteRecordBatch(*b));
    num_rows += b->num_rows();
  }
  // Add row group metadata after writing
  row_group_metadata_.Add(milvus_storage::RowGroupMetadata(row_group_size, num_rows, written_rows_));
  written_rows_ += num_rows;
  return arrow::Status::OK();
}

arrow::Result<size_t> ParquetFileWriter::Tell() const {
  if (closed_) {
    return cached_tell_;
  }
  ARROW_ASSIGN_OR_RAISE(auto pos, sink_->Tell());
  return static_cast<size_t>(pos);
}

arrow::Status ParquetFileWriter::AppendKVMetadata(const std::string& key, const std::string& value) {
  if (closed_) {
    return arrow::Status::Invalid(
        fmt::format("Cannot append metadata to a closed parquet writer. [file_path={}]", file_path_));
  }
  kv_metadata_->Append(key, value);
  return arrow::Status::OK();
}

arrow::Status ParquetFileWriter::AddUserMetadata(const std::vector<std::pair<std::string, std::string>>& metadata) {
  for (const auto& [key, value] : metadata) {
    ARROW_RETURN_NOT_OK(AppendKVMetadata(key, value));
  }
  return arrow::Status::OK();
}

arrow::Result<api::ColumnGroupFile> ParquetFileWriter::Close() {
  if (closed_ || !writer_) {
    return arrow::Status::Invalid(
        fmt::format("Current writer is closed or writer is not initialized. [file_path={}]", file_path_));
  }
  // Flush any pending batches first
  ARROW_RETURN_NOT_OK(Flush());

  // Write any remaining cached batches that are smaller than DEFAULT_MAX_ROW_GROUP_SIZE
  if (!cached_batches_.empty()) {
    ARROW_RETURN_NOT_OK(write_row_group(cached_batches_, cached_size_));
    cached_batches_.clear();
    cached_batch_sizes_.clear();
    cached_size_ = 0;
  }

  ARROW_RETURN_NOT_OK(AppendKVMetadata(milvus_storage::ROW_GROUP_META_KEY, row_group_metadata_.Serialize()));
  ARROW_RETURN_NOT_OK(AppendKVMetadata(milvus_storage::STORAGE_VERSION_KEY, "1.0.0"));
  ARROW_RETURN_NOT_OK(writer_->AddKeyValueMetadata(kv_metadata_));

  ARROW_RETURN_NOT_OK(writer_->Close());
  ARROW_ASSIGN_OR_RAISE(auto pos, sink_->Tell());

  // Measure footer size by re-serializing the metadata to a buffer.
  // Parquet footer = [Thrift FileMetaData][4B footer_length][4B magic "PAR1"]
  // Note: FileMetaData::size() only works for read-path metadata, not writer-created metadata.
  ARROW_ASSIGN_OR_RAISE(auto meta_sink, arrow::io::BufferOutputStream::Create());
  writer_->metadata()->WriteTo(meta_sink.get());
  ARROW_ASSIGN_OR_RAISE(auto meta_buffer, meta_sink->Finish());
  auto footer_size = static_cast<uint64_t>(meta_buffer->size()) + 8;

  cached_tell_ = static_cast<size_t>(pos);
  ARROW_RETURN_NOT_OK(sink_->Flush());
  ARROW_ASSIGN_OR_RAISE(auto file_size, sink_->Tell());
  ARROW_RETURN_NOT_OK(sink_->Close());
  closed_ = true;
  return api::ColumnGroupFile{
      .path = file_path_,
      .start_index = 0,
      .end_index = written_rows_,
      .properties = {{api::kPropertyFileSize, std::to_string(file_size)},
                     {api::kPropertyFooterSize, std::to_string(footer_size)}},
  };
}

}  // namespace milvus_storage::parquet
