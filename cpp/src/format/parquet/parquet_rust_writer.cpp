// Copyright 2026 Zilliz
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

#include "milvus-storage/format/parquet/parquet_rust_writer.h"

#include <memory>
#include <utility>

#include <arrow/util/byte_size.h>
#include <arrow/util/utf8.h>
#include <fmt/format.h>

#include "format/parquet/parquet_common.h"
#include "milvus-storage/common/constants.h"
#include "parquet/parquet_bridge.h"

namespace milvus_storage::parquet {

ParquetRustFileWriter::ParquetRustFileWriter(std::shared_ptr<arrow::Schema> schema,
                                             std::shared_ptr<arrow::fs::FileSystem> fs,
                                             const std::string& file_path,
                                             const std::shared_ptr<::parquet::WriterProperties>& writer_props)
    : fs_(std::move(fs)),
      schema_(std::move(schema)),
      file_path_(file_path),
      writer_props_(internal::normalize_writer_properties(schema_, writer_props)),
      cached_batches_(),
      cached_batch_sizes_() {}

ParquetRustFileWriter::~ParquetRustFileWriter() = default;

arrow::Result<std::unique_ptr<ParquetRustFileWriter>> ParquetRustFileWriter::Make(
    std::shared_ptr<arrow::fs::FileSystem> fs,
    std::shared_ptr<arrow::Schema> schema,
    const std::string& file_path,
    const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto writer_properties, internal::convert_write_properties(properties));
  auto writer = std::unique_ptr<ParquetRustFileWriter>(
      new ParquetRustFileWriter(std::move(schema), std::move(fs), file_path, writer_properties));
  ARROW_RETURN_NOT_OK(writer->init());
  return writer;
}

arrow::Status ParquetRustFileWriter::init() {
  if (!fs_) {
    return arrow::Status::Invalid("Invalid file system for parquet file writer");
  }

  ARROW_RETURN_NOT_OK(internal::validate_writer_codecs(schema_, *writer_props_));
  ARROW_RETURN_NOT_OK(internal::ensure_local_parent_dir(fs_, file_path_));

  kv_metadata_ = std::make_shared<arrow::KeyValueMetadata>();
  ARROW_ASSIGN_OR_RAISE(rust_writer_, RustWriterBridge::Open(fs_, *schema_, file_path_, *writer_props_));
  return arrow::Status::OK();
}

arrow::Status ParquetRustFileWriter::Write(const std::shared_ptr<arrow::RecordBatch> record) {
  if (closed_) {
    return arrow::Status::Invalid(fmt::format("Cannot write to a closed parquet writer. [file_path={}]", file_path_));
  }
  ARROW_RETURN_NOT_OK(rust_status_);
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

size_t ParquetRustFileWriter::GetRetainedBufferSize() const {
  return internal::compute_retained_buffer_size(cached_batches_);
}

arrow::Status ParquetRustFileWriter::Flush() {
  if (closed_) {
    return arrow::Status::Invalid(fmt::format("Cannot flush a closed parquet writer. [file_path={}]", file_path_));
  }
  ARROW_RETURN_NOT_OK(rust_status_);
  return internal::flush_cached_batches(cached_batches_, cached_batch_sizes_, cached_size_,
                                        [this](const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,
                                               size_t group_size) { return write_row_group(batches, group_size); });
}

arrow::Status ParquetRustFileWriter::write_row_group(const std::vector<std::shared_ptr<arrow::RecordBatch>>& batch,
                                                     size_t row_group_size) {
  size_t num_rows = 0;
  for (const auto& b : batch) {
    rust_status_ = rust_writer_->WriteBatch(*b);
    ARROW_RETURN_NOT_OK(rust_status_);
    num_rows += b->num_rows();
  }
  rust_status_ = rust_writer_->FlushRowGroup();
  ARROW_RETURN_NOT_OK(rust_status_);
  row_group_metadata_.Add(milvus_storage::RowGroupMetadata(row_group_size, num_rows, written_rows_));
  written_rows_ += num_rows;
  return arrow::Status::OK();
}

arrow::Result<size_t> ParquetRustFileWriter::Tell() const {
  if (closed_) {
    return cached_tell_;
  }
  ARROW_RETURN_NOT_OK(rust_status_);
  return rust_writer_->Tell();
}

arrow::Status ParquetRustFileWriter::AppendKVMetadata(const std::string& key, const std::string& value) {
  if (closed_) {
    return arrow::Status::Invalid(
        fmt::format("Cannot append metadata to a closed parquet writer. [file_path={}]", file_path_));
  }
  ARROW_RETURN_NOT_OK(rust_status_);
  arrow::util::InitializeUTF8();
  if (!arrow::util::ValidateUTF8(key) || !arrow::util::ValidateUTF8(value)) {
    return arrow::Status::Invalid(
        "Rust Parquet backend requires UTF-8 key-value metadata; use writer.parquet.backend=cpp for binary metadata.");
  }
  kv_metadata_->Append(key, value);
  return arrow::Status::OK();
}

arrow::Status ParquetRustFileWriter::AddUserMetadata(const std::vector<std::pair<std::string, std::string>>& metadata) {
  for (const auto& [key, value] : metadata) {
    ARROW_RETURN_NOT_OK(AppendKVMetadata(key, value));
  }
  return arrow::Status::OK();
}

arrow::Result<api::ColumnGroupFile> ParquetRustFileWriter::Close() {
  ARROW_RETURN_NOT_OK(rust_status_);
  if (closed_ || !rust_writer_) {
    return arrow::Status::Invalid(
        fmt::format("Current writer is closed or writer is not initialized. [file_path={}]", file_path_));
  }
  ARROW_RETURN_NOT_OK(Flush());

  if (!cached_batches_.empty()) {
    ARROW_RETURN_NOT_OK(write_row_group(cached_batches_, cached_size_));
    cached_batches_.clear();
    cached_batch_sizes_.clear();
    cached_size_ = 0;
  }

  ARROW_RETURN_NOT_OK(AppendKVMetadata(milvus_storage::ROW_GROUP_META_KEY, row_group_metadata_.Serialize()));
  ARROW_RETURN_NOT_OK(AppendKVMetadata(milvus_storage::STORAGE_VERSION_KEY, "1.0.0"));

  auto sizes = rust_writer_->Close(*kv_metadata_);
  rust_status_ = sizes.status();
  ARROW_RETURN_NOT_OK(rust_status_);
  cached_tell_ = static_cast<size_t>(sizes->file_size);
  closed_ = true;
  return api::ColumnGroupFile{
      .path = file_path_,
      .start_index = 0,
      .end_index = written_rows_,
      .properties = {{api::kPropertyFileSize, std::to_string(sizes->file_size)},
                     {api::kPropertyFooterSize, std::to_string(sizes->footer_size)}},
  };
}

}  // namespace milvus_storage::parquet
