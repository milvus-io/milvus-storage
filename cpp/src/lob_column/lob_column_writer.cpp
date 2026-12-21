// Copyright 2024 Zilliz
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

#include "milvus-storage/lob_column/lob_column_writer.h"

#include <arrow/array/builder_binary.h>
#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>

#include <limits>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/encryption_util.h"
#include "milvus-storage/lob_column/lob_reference.h"
#include "milvus-storage/filesystem/fs.h"

#include "milvus-storage/format/vortex/vortex_writer.h"

namespace milvus_storage::lob_column {

// implementation of LobColumnWriter using Vortex format
class LobColumnWriterImpl : public LobColumnWriter {
  public:
  LobColumnWriterImpl(std::shared_ptr<arrow::fs::FileSystem> fs, const LobColumnConfig& config)
      : fs_(std::move(fs)),
        config_(config),
        closed_(false),
        written_rows_(0),
        current_file_rows_(0),
        current_file_bytes_(0),
        current_file_mem_bytes_(0),
        pending_bytes_(0) {
    // generate binary UUID for the first LOB file
    GenerateUUIDBinary(current_file_id_);
  }

  ~LobColumnWriterImpl() override {
    if (!closed_) {
      // best effort abort, ignore errors in destructor
      (void)Abort();
    }
  }

  arrow::Result<std::vector<uint8_t>> WriteData(const uint8_t* data, size_t data_size) override {
    if (closed_) {
      return arrow::Status::Invalid("writer is closed");
    }

    if (!data && data_size != 0) {
      return arrow::Status::Invalid("null LOB data with nonzero size");
    }
    // Both external values and inline references (including their flag)
    // must fit the signed 32-bit offsets used by BinaryArray.
    constexpr auto max_size = std::numeric_limits<int32_t>::max();
    if (data_size > max_size || (data_size == max_size && data_size < config_.inline_threshold)) {
      return arrow::Status::Invalid("LOB value exceeds the 32-bit size limit");
    }

    // check if data should be stored inline
    if (data_size < config_.inline_threshold) {
      stats_.inline_entries++;
      stats_.total_entries++;
      stats_.total_bytes += data_size;
      written_rows_++;
      return EncodeInlineData(data, data_size);
    }

    // data is too large, store as LOB
    if (current_file_rows_ > std::numeric_limits<int32_t>::max()) {
      return arrow::Status::Invalid("LOB row offset exceeds the 32-bit limit");
    }
    ARROW_RETURN_NOT_OK(EnsureVortexWriter());

    // get current row offset in the LOB file
    int32_t row_offset = static_cast<int32_t>(current_file_rows_);

    // append directly to Arrow builder (single copy, no intermediate buffer)
    ARROW_RETURN_NOT_OK(pending_builder_.Append(data, static_cast<int32_t>(data_size)));
    pending_bytes_ += data_size;
    current_file_rows_++;

    // encode LOB reference
    auto ref = EncodeLOBReference(current_file_id_, row_offset);

    stats_.lob_entries++;
    stats_.total_entries++;
    stats_.total_bytes += data_size;
    written_rows_++;

    if (pending_bytes_ >= config_.flush_threshold_bytes) {
      ARROW_RETURN_NOT_OK(FlushPending());
      ARROW_RETURN_NOT_OK(MaybeRollFile());
    }

    return ref;
  }

  arrow::Result<std::vector<std::vector<uint8_t>>> WriteBatchData(
      const std::vector<std::pair<const uint8_t*, size_t>>& items) override {
    if (closed_) {
      return arrow::Status::Invalid("writer is closed");
    }

    std::vector<std::vector<uint8_t>> results;
    results.reserve(items.size());

    for (const auto& [data, data_size] : items) {
      ARROW_ASSIGN_OR_RAISE(auto ref, WriteData(data, data_size));
      results.push_back(std::move(ref));
    }
    return results;
  }

  arrow::Result<std::shared_ptr<arrow::BinaryArray>> WriteArrowArray(
      const std::shared_ptr<arrow::BinaryArray>& data_array) override {
    if (closed_) {
      return arrow::Status::Invalid("writer is closed");
    }

    arrow::BinaryBuilder builder;
    ARROW_RETURN_NOT_OK(builder.Reserve(data_array->length()));

    for (int64_t i = 0; i < data_array->length(); i++) {
      if (data_array->IsNull(i)) {
        ARROW_RETURN_NOT_OK(builder.AppendNull());
        stats_.total_entries++;
        written_rows_++;
      } else {
        int32_t length;
        const uint8_t* value = data_array->GetValue(i, &length);
        ARROW_ASSIGN_OR_RAISE(auto ref, WriteData(value, static_cast<size_t>(length)));
        ARROW_RETURN_NOT_OK(builder.Append(ref.data(), ref.size()));
      }
    }

    std::shared_ptr<arrow::BinaryArray> result;
    ARROW_RETURN_NOT_OK(builder.Finish(&result));
    return result;
  }

  arrow::Status Flush() override {
    if (closed_) {
      return arrow::Status::Invalid("writer is closed");
    }

    ARROW_RETURN_NOT_OK(FlushPending());
    ARROW_RETURN_NOT_OK(MaybeRollFile());
    return arrow::Status::OK();
  }

  arrow::Result<std::vector<LobFileResult>> Close() override {
    if (closed_) {
      return arrow::Status::Invalid("writer is already closed");
    }

    ARROW_RETURN_NOT_OK(FlushPending());
    ARROW_RETURN_NOT_OK(CloseCurrentFile());

    closed_ = true;
    return created_files_;
  }

  arrow::Status Abort() override {
    if (closed_) {
      return arrow::Status::OK();
    }

    // discard pending data
    pending_builder_.Reset();

    // close vortex writer without committing
    if (vortex_writer_) {
      vortex_writer_.reset();
    }

    // delete created files (best effort, ignore errors)
    for (const auto& file_result : created_files_) {
      (void)fs_->DeleteFile(file_result.path);
    }

    created_files_.clear();
    closed_ = true;
    return arrow::Status::OK();
  }

  int64_t WrittenRows() const override { return written_rows_; }

  LobColumnWriterStats GetStats() const override { return stats_; }

  bool IsClosed() const override { return closed_; }

  private:
  std::shared_ptr<arrow::DataType> ArrowType() const {
    return config_.data_type == LobDataType::kText ? arrow::utf8() : arrow::binary();
  }

  std::string FieldName() const { return config_.data_type == LobDataType::kText ? "text_data" : "binary_data"; }

  // ensure vortex writer is initialized
  arrow::Status EnsureVortexWriter() {
    if (vortex_writer_) {
      return arrow::Status::OK();
    }

    auto schema = arrow::schema({
        arrow::field(FieldName(), ArrowType(), false),
    });

    // build file path (convert binary UUID to string for path)
    auto file_path = BuildLOBFilePath(config_.lob_base_path, UUIDToString(current_file_id_));

    // ensure parent directory exists (only needed for local filesystem;
    // remote/S3 filesystems auto-create parent paths on put)
    if (IsLocalFileSystem(fs_)) {
      auto parent_dir = file_path.substr(0, file_path.rfind('/'));
      ARROW_RETURN_NOT_OK(fs_->CreateDir(parent_dir, true));
    }

    // Enable Vortex Zstd compression for TEXT LOB files unless explicitly configured.
    auto writer_properties = config_.properties;
    if (config_.data_type == LobDataType::kText &&
        writer_properties->find(PROPERTY_WRITER_VORTEX_ENABLE_ZSTD) == writer_properties->end()) {
      auto props = *writer_properties;
      if (auto err = api::SetValue(props, PROPERTY_WRITER_VORTEX_ENABLE_ZSTD, "true"); err.has_value()) {
        return arrow::Status::Invalid(*err);
      }
      writer_properties = std::make_shared<const api::Properties>(std::move(props));
    }

    // create vortex writer
    ARROW_ASSIGN_OR_RAISE(vortex_writer_, vortex::VortexFileWriter::Open(fs_, schema, file_path, writer_properties));

    // add placeholder entry - will be updated with actual stats when file is closed
    created_files_.push_back(LobFileResult{file_path, 0, 0, 0, 0});
    stats_.lob_files_created++;

    return arrow::Status::OK();
  }

  // flush pending data to the current vortex file
  arrow::Status FlushPending() {
    if (pending_builder_.length() == 0) {
      return arrow::Status::OK();
    }

    std::shared_ptr<arrow::Array> array;
    ARROW_RETURN_NOT_OK(pending_builder_.Finish(&array));

    auto schema = arrow::schema({
        arrow::field(FieldName(), ArrowType(), false),
    });
    auto batch = arrow::RecordBatch::Make(schema, array->length(), {array});
    const auto arrow_bytes = GetArrowArrayMemorySize(array);

    ARROW_RETURN_NOT_OK(vortex_writer_->Write(batch));
    ARROW_RETURN_NOT_OK(vortex_writer_->Flush());

    current_file_bytes_ += pending_bytes_;
    current_file_mem_bytes_ += arrow_bytes;
    pending_bytes_ = 0;

    return arrow::Status::OK();
  }

  // close the current vortex file and finalize its metadata
  arrow::Status CloseCurrentFile() {
    if (!vortex_writer_) {
      return arrow::Status::OK();
    }

    ARROW_ASSIGN_OR_RAISE(auto cgfile, vortex_writer_->Close());

    if (!created_files_.empty()) {
      auto& last_file = created_files_.back();
      last_file.total_rows = current_file_rows_;
      last_file.valid_rows = current_file_rows_;
      last_file.file_size_bytes =
          cgfile.Get<int64_t>(api::kPropertyFileSize, static_cast<int64_t>(current_file_bytes_));
      last_file.total_bytes = static_cast<int64_t>(current_file_mem_bytes_);
    }

    vortex_writer_.reset();
    return arrow::Status::OK();
  }

  // if the current file exceeds max size, close it and prepare for a new one
  arrow::Status MaybeRollFile() {
    if (current_file_bytes_ < config_.max_lob_file_bytes) {
      return arrow::Status::OK();
    }

    ARROW_RETURN_NOT_OK(CloseCurrentFile());

    GenerateUUIDBinary(current_file_id_);
    current_file_rows_ = 0;
    current_file_bytes_ = 0;
    current_file_mem_bytes_ = 0;

    return arrow::Status::OK();
  }

  private:
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  LobColumnConfig config_;
  bool closed_;
  int64_t written_rows_;

  // current LOB file state
  uint8_t current_file_id_[UUID_BINARY_SIZE];  // binary UUID (16 bytes)
  int64_t current_file_rows_;
  size_t current_file_bytes_;  // payload bytes used for file rolling
  size_t current_file_mem_bytes_;
  std::unique_ptr<vortex::VortexFileWriter> vortex_writer_;

  // pending data accumulates directly in Arrow builder to avoid double-copy.
  // BinaryBuilder works for both text (utf8 is binary-compatible) and binary data.
  arrow::BinaryBuilder pending_builder_;
  size_t pending_bytes_;

  // created file results (for cleanup on abort and return on close)
  std::vector<LobFileResult> created_files_;

  // statistics
  LobColumnWriterStats stats_;
};

// factory function to create LobColumnWriter
arrow::Result<std::unique_ptr<LobColumnWriter>> CreateLobColumnWriter(std::shared_ptr<arrow::fs::FileSystem> fs,
                                                                      const LobColumnConfig& config) {
  if (!fs || config.lob_base_path.empty()) {
    return arrow::Status::Invalid("LOB writer requires a filesystem and a non-empty lob_base_path");
  }
  if (!config.inline_threshold || !config.max_lob_file_bytes || !config.flush_threshold_bytes) {
    return arrow::Status::Invalid("LOB writer thresholds must be positive");
  }

  auto normalized = config;
  if (!normalized.properties) {
    normalized.properties = std::make_shared<const api::Properties>();
  }
  const auto& props = normalized.properties;
  ARROW_ASSIGN_OR_RAISE(auto encrypted, api::GetValue<bool>(props, PROPERTY_WRITER_ENC_ENABLE));
  if (encrypted) {
    ARROW_ASSIGN_OR_RAISE(auto algorithm, api::GetValue<std::string>(props, PROPERTY_WRITER_ENC_ALGORITHM));
    if (algorithm != ENCRYPTION_ALGORITHM_AES_GCM_V1) {
      return arrow::Status::Invalid("LOB encryption requires AES_GCM_V1");
    }
    ARROW_ASSIGN_OR_RAISE(auto key, api::GetValue<std::string>(props, PROPERTY_WRITER_ENC_KEY));
    ARROW_ASSIGN_OR_RAISE(auto raw_key, DecodeBase64EncryptionKey(key));
    ARROW_ASSIGN_OR_RAISE(auto meta, api::GetValue<std::string>(props, PROPERTY_WRITER_ENC_META));
    ARROW_ASSIGN_OR_RAISE(auto stats, api::GetValue<bool>(props, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS));
    // File creation is lazy. Check the physical Postscript limit even for all-inline writes.
    ARROW_RETURN_NOT_OK(vortex::ValidateEncryptionOptions(raw_key, meta, stats));
  } else if (props->count(PROPERTY_WRITER_ENC_KEY) || props->count(PROPERTY_WRITER_ENC_META) ||
             props->count(PROPERTY_WRITER_ENC_ALGORITHM)) {
    return arrow::Status::Invalid("LOB encryption properties require writer.enc.enable=true");
  }
  return std::make_unique<LobColumnWriterImpl>(std::move(fs), normalized);
}

}  // namespace milvus_storage::lob_column
