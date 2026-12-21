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

#include "milvus-storage/segment/segment_writer.h"

#include <arrow/array/array_binary.h>
#include <arrow/type.h>

#include <exception>
#include <regex>
#include <unordered_map>
#include <unordered_set>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/encryption_util.h"
#include "milvus-storage/format/parquet/parquet_format.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/lob_column/lob_column_reader.h"
#include "milvus-storage/lob_column/lob_column_writer.h"
#include "milvus-storage/writer.h"
#include "segment/segment_schema.h"

namespace milvus_storage::segment {

namespace {

bool HasEncryptionParameters(const api::Properties& props) {
  return props.contains(PROPERTY_WRITER_ENC_KEY) || props.contains(PROPERTY_WRITER_ENC_META) ||
         props.contains(PROPERTY_WRITER_ENC_ALGORITHM);
}

// Validate the actual destinations before any lazy file creation. Size-based
// policies can only produce groups after sampling the first nonempty batch.
arrow::Status PrepareEncryption(SegmentWriterConfig& config, const api::ColumnGroupPolicy& policy) {
  const auto& props = config.properties;
  ARROW_ASSIGN_OR_RAISE(auto enabled, api::GetValue<bool>(props, PROPERTY_WRITER_ENC_ENABLE));
  if (!enabled && HasEncryptionParameters(*props)) {
    return arrow::Status::Invalid("writer.enc.enable must be true when supplying encryption parameters");
  }

  std::string key, meta, algorithm;
  if (enabled) {
    ARROW_ASSIGN_OR_RAISE(key, api::GetValue<std::string>(props, PROPERTY_WRITER_ENC_KEY));
    ARROW_ASSIGN_OR_RAISE(meta, api::GetValue<std::string>(props, PROPERTY_WRITER_ENC_META));
    ARROW_ASSIGN_OR_RAISE(algorithm, api::GetValue<std::string>(props, PROPERTY_WRITER_ENC_ALGORITHM));
    ARROW_ASSIGN_OR_RAISE(auto raw_key, DecodeBase64EncryptionKey(key));

    std::unordered_set<std::string> formats;
    ARROW_ASSIGN_OR_RAISE(auto policy_name, api::GetValue<std::string>(props, PROPERTY_WRITER_POLICY));
    if (policy_name == LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED) {
      try {
        for (const auto& group : policy.get_column_groups()) {
          formats.insert(group->format);
        }
      } catch (const std::regex_error& e) {
        return arrow::Status::Invalid("invalid schema-based column group pattern: ", e.what());
      }
    } else {
      ARROW_ASSIGN_OR_RAISE(auto format, api::GetValue<std::string>(props, PROPERTY_WRITER_FORMAT));
      formats.insert(format);
    }
    for (const auto& format : formats) {
      if (format != LOON_FORMAT_PARQUET && format != LOON_FORMAT_VORTEX) {
        return arrow::Status::Invalid("encryption is unsupported for format ", format);
      }
    }

    const bool gcm = algorithm == ENCRYPTION_ALGORITHM_AES_GCM_V1;
    if (formats.contains(LOON_FORMAT_PARQUET)) {
      if (meta.empty()) {
        return arrow::Status::Invalid("encrypted Parquet segments require nonempty writer.enc.meta");
      }
      ARROW_ASSIGN_OR_RAISE(auto backend, parquet::GetWriterBackend(props));
      if (backend == parquet::Backend::Rust) {
        if (!gcm || raw_key.size() == 24) {
          return arrow::Status::Invalid("Rust Parquet requires AES_GCM_V1 and a 16 or 32 byte key");
        }
      } else if (!gcm && algorithm != ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1) {
        return arrow::Status::Invalid("unsupported Parquet encryption algorithm");
      }
    }
    if (!gcm && (formats.contains(LOON_FORMAT_VORTEX) || !config.lob_columns.empty())) {
      return arrow::Status::Invalid("Vortex and LOB encryption require AES_GCM_V1");
    }
    if (formats.contains(LOON_FORMAT_VORTEX)) {
      ARROW_ASSIGN_OR_RAISE(auto stats, api::GetValue<bool>(props, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS));
      ARROW_RETURN_NOT_OK(vortex::ValidateEncryptionOptions(raw_key, meta, stats));
    }
  }

  for (auto& [id, lob] : config.lob_columns) {
    if (!lob.properties) {
      lob.properties = std::make_shared<const api::Properties>();
    }
    const bool explicit_options = HasEncryptionParameters(*lob.properties);
    if (enabled && !explicit_options && !lob.properties->contains(PROPERTY_WRITER_ENC_ENABLE)) {
      // Copy effective typed values, including defaults and binary metadata.
      auto inherited = std::make_shared<api::Properties>(*lob.properties);
      (*inherited)[PROPERTY_WRITER_ENC_ENABLE] = true;
      (*inherited)[PROPERTY_WRITER_ENC_KEY] = key;
      (*inherited)[PROPERTY_WRITER_ENC_META] = meta;
      (*inherited)[PROPERTY_WRITER_ENC_ALGORITHM] = algorithm;
      lob.properties = std::move(inherited);
    } else {
      ARROW_ASSIGN_OR_RAISE(auto lob_enabled, api::GetValue<bool>(lob.properties, PROPERTY_WRITER_ENC_ENABLE));
      if (enabled != lob_enabled || (!enabled && explicit_options)) {
        return arrow::Status::Invalid("inconsistent LOB encryption settings for field_id: ", id);
      }
    }
  }
  return arrow::Status::OK();
}

}  // namespace

// implementation of SegmentWriter using api::Writer for regular columns
class SegmentWriterImpl : public SegmentWriter {
  public:
  SegmentWriterImpl(std::shared_ptr<arrow::fs::FileSystem> fs,
                    std::shared_ptr<arrow::Schema> original_schema,
                    std::shared_ptr<arrow::Schema> storage_schema,
                    std::shared_ptr<arrow::Schema> input_schema,
                    const SegmentWriterConfig& config,
                    LobColumnIndices lob_column_indices)
      : fs_(std::move(fs)),
        original_schema_(std::move(original_schema)),
        storage_schema_(std::move(storage_schema)),
        input_schema_(std::move(input_schema)),
        config_(config),
        lob_column_indices_(std::move(lob_column_indices)),
        closed_(false),
        written_rows_(0) {}

  ~SegmentWriterImpl() override {
    if (!closed_) {
      // best effort abort, ignore errors in destructor
      (void)Abort();
    }
  }

  arrow::Status Init() {
    ARROW_ASSIGN_OR_RAISE(auto policy,
                          api::ColumnGroupPolicy::create_column_group_policy(config_.properties, storage_schema_));
    ARROW_RETURN_NOT_OK(PrepareEncryption(config_, *policy));

    for (const auto& [col_idx, field_id] : lob_column_indices_) {
      auto& lob = config_.lob_columns.at(field_id);
      ARROW_ASSIGN_OR_RAISE(auto writer, lob_column::CreateLobColumnWriter(fs_, lob));
      lob_writers_[col_idx] = std::move(writer);

      if (lob.rewrite_mode) {
        if (!lob.key_retriever) {
          lob.key_retriever = config_.key_retriever;
        }
        ARROW_ASSIGN_OR_RAISE(auto reader, lob_column::CreateLobColumnReader(fs_, lob));
        lob_readers_[col_idx] = std::move(reader);
      }
    }
    writer_ = api::Writer::create(config_.segment_path, storage_schema_, std::move(policy), config_.properties);
    return arrow::Status::OK();
  }

  arrow::Status Write(const std::shared_ptr<arrow::RecordBatch>& batch) override {
    ARROW_RETURN_NOT_OK(CheckWritable());
    if (!batch) {
      return arrow::Status::OK();
    }

    // Reject malformed input before any column can consume rows. In rewrite
    // mode this validates reference offsets, not the bytes of the old payload.
    if (!batch->schema()->Equals(input_schema_)) {
      return arrow::Status::Invalid("batch schema does not match writer input schema");
    }
    ARROW_RETURN_NOT_OK(batch->Validate());
    for (const auto& [i, id] : lob_column_indices_) {
      ARROW_RETURN_NOT_OK(batch->column(i)->ValidateFull());
    }
    if (batch->num_rows() == 0) {
      return arrow::Status::OK();
    }
    return RunMutation([&] { return WriteImpl(batch); });
  }

  arrow::Status Flush() override {
    ARROW_RETURN_NOT_OK(CheckWritable());
    return RunMutation([&] { return FlushImpl(); });
  }

  arrow::Result<SegmentWriteOutput> Close() override {
    ARROW_RETURN_NOT_OK(CheckWritable());
    SegmentWriteOutput output;
    ARROW_RETURN_NOT_OK(RunMutation([&] { return CloseImpl(output); }));
    return output;
  }

  arrow::Status Abort() override {
    if (closed_) {
      return arrow::Status::OK();
    }

    // abort all LOB column writers (they will delete their LOB files)
    for (auto& [col_idx, writer] : lob_writers_) {
      // best effort abort, continue on error
      (void)writer->Abort();
    }

    // A sibling writer may have failed after these LOB writers closed.
    // Closed writers no longer remove their completed files on Abort().
    for (const auto& [col_idx, files] : lob_file_results_) {
      for (const auto& file : files) {
        (void)fs_->DeleteFile(file.path);
      }
    }

    // close LOB readers (rewrite mode)
    for (auto& [col_idx, reader] : lob_readers_) {
      (void)reader->Close();
    }

    closed_ = true;
    return arrow::Status::OK();
  }

  int64_t WrittenRows() const override { return written_rows_; }

  SegmentWriterStats GetStats() const override { return stats_; }

  std::shared_ptr<arrow::Schema> GetStorageSchema() const override { return storage_schema_; }

  std::shared_ptr<arrow::Schema> GetOriginalSchema() const override { return original_schema_; }

  std::shared_ptr<arrow::Schema> GetInputSchema() const override { return input_schema_; }

  bool IsClosed() const override { return closed_; }

  private:
  arrow::Status CheckWritable() const {
    ARROW_RETURN_NOT_OK(poison_status_);
    return closed_ ? arrow::Status::Invalid("writer is closed") : arrow::Status::OK();
  }

  // Once processing starts, an error can leave different columns at different
  // row counts. Preserve the first failure and prevent all further writes.
  template <typename Operation>
  arrow::Status RunMutation(Operation operation) {
    try {
      poison_status_ = operation();
    } catch (const std::exception& e) {
      poison_status_ = arrow::Status::IOError("segment writer operation failed: ", e.what());
    } catch (...) {
      poison_status_ = arrow::Status::IOError("segment writer operation failed");
    }
    return poison_status_;
  }

  arrow::Status WriteImpl(const std::shared_ptr<arrow::RecordBatch>& batch) {
    auto columns = batch->columns();
    for (const auto& [i, id] : lob_column_indices_) {
      auto data = std::static_pointer_cast<arrow::BinaryArray>(columns[i]);
      auto reader = lob_readers_.find(i);
      if (reader != lob_readers_.end()) {
        ARROW_ASSIGN_OR_RAISE(data, reader->second->ReadArrowArray(data));
        if (config_.lob_columns.at(id).data_type == lob_column::LobDataType::kText) {
          ARROW_ASSIGN_OR_RAISE(auto utf8_view, data->View(arrow::utf8()));
          ARROW_RETURN_NOT_OK(utf8_view->ValidateFull());
        }
      }
      ARROW_ASSIGN_OR_RAISE(columns[i], lob_writers_.at(i)->WriteArrowArray(data));
    }

    auto storage_batch = arrow::RecordBatch::Make(storage_schema_, batch->num_rows(), std::move(columns));
    ARROW_RETURN_NOT_OK(writer_->write(storage_batch));
    written_rows_ += batch->num_rows();
    stats_.total_rows = written_rows_;
    return arrow::Status::OK();
  }

  arrow::Status FlushImpl() {
    // flush all LOB column writers
    for (auto& [col_idx, writer] : lob_writers_) {
      ARROW_RETURN_NOT_OK(writer->Flush());
    }

    // flush api::Writer
    ARROW_RETURN_NOT_OK(writer_->flush());

    return arrow::Status::OK();
  }

  arrow::Status CloseImpl(SegmentWriteOutput& output) {
    ARROW_RETURN_NOT_OK(FlushImpl());

    // close all LOB column writers and collect LOB file results
    for (auto& [col_idx, writer] : lob_writers_) {
      ARROW_ASSIGN_OR_RAISE(auto lob_files, writer->Close());
      lob_file_results_[col_idx] = std::move(lob_files);

      auto text_stats = writer->GetStats();
      stats_.lob_files_created += text_stats.lob_files_created;
    }

    // close LOB readers (rewrite mode)
    for (auto& [col_idx, reader] : lob_readers_) {
      ARROW_RETURN_NOT_OK(reader->Close());
    }

    // close api::Writer and get ColumnGroups
    ARROW_ASSIGN_OR_RAISE(auto column_groups, writer_->close());
    stats_.parquet_files_created = column_groups->size();

    // build LOB file info and TEXT summaries after all writers close
    std::vector<api::LobFileInfo> lob_file_infos;
    text_summaries_.clear();
    for (const auto& [col_idx, lob_files] : lob_file_results_) {
      auto field_id = lob_column_indices_.at(col_idx);
      if (config_.lob_columns.at(field_id).data_type == lob_column::LobDataType::kText) {
        const auto counters = lob_writers_.at(col_idx)->GetStats();
        text_summaries_.push_back({field_id, counters.total_entries, counters.total_bytes});
      }

      for (const auto& lob_result : lob_files) {
        lob_file_infos.emplace_back(lob_result.path, field_id, lob_result.total_rows, lob_result.valid_rows,
                                    lob_result.file_size_bytes, lob_result.total_bytes);
      }
    }

    closed_ = true;

    output.column_groups = column_groups;
    output.lob_files = std::move(lob_file_infos);
    output.rows_written = written_rows_;
    output.text_summaries = text_summaries_;

    return arrow::Status::OK();
  }

  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> original_schema_;
  std::shared_ptr<arrow::Schema> storage_schema_;
  std::shared_ptr<arrow::Schema> input_schema_;
  SegmentWriterConfig config_;
  LobColumnIndices lob_column_indices_;
  arrow::Status poison_status_ = arrow::Status::OK();

  bool closed_;
  int64_t written_rows_;

  // LOB column writers (TEXT or BINARY), keyed by column index
  std::unordered_map<int, std::unique_ptr<lob_column::LobColumnWriter>> lob_writers_;

  // LOB column readers for rewrite mode — used to decode old LOB references
  std::unordered_map<int, std::unique_ptr<lob_column::LobColumnReader>> lob_readers_;

  // api::Writer for regular columns (Parquet/Vortex/Lance based on policy)
  std::unique_ptr<api::Writer> writer_;

  // LOB file results, keyed by column index
  std::unordered_map<int, std::vector<lob_column::LobFileResult>> lob_file_results_;

  // statistics
  SegmentWriterStats stats_;
  std::vector<LoonTextWriteSummary> text_summaries_;
};

// factory function
arrow::Result<std::unique_ptr<SegmentWriter>> SegmentWriter::Create(std::shared_ptr<arrow::fs::FileSystem> fs,
                                                                    const std::shared_ptr<arrow::Schema>& schema,
                                                                    const SegmentWriterConfig& config) {
  if (!fs) {
    return arrow::Status::Invalid("filesystem is null");
  }

  if (!schema) {
    return arrow::Status::Invalid("schema is null");
  }

  if (config.segment_path.empty()) {
    return arrow::Status::Invalid("segment_path is empty");
  }

  // validate required properties for ColumnGroupPolicy
  if (!config.properties) {
    return arrow::Status::Invalid("Properties must not be null");
  }

  if (config.properties->find(PROPERTY_WRITER_POLICY) == config.properties->end()) {
    return arrow::Status::Invalid("properties must contain " + std::string(PROPERTY_WRITER_POLICY));
  }

  ARROW_ASSIGN_OR_RAISE(auto lob_columns, ValidateLobColumns(*schema, config.lob_columns));
  auto storage_fields = schema->fields();
  auto input_fields = schema->fields();
  for (const auto& [i, id] : lob_columns) {
    storage_fields[i] = LobStorageField(schema->field(i));
    if (config.lob_columns.at(id).rewrite_mode) {
      input_fields[i] = storage_fields[i];
    }
  }

  auto writer = std::make_unique<SegmentWriterImpl>(
      std::move(fs), schema, arrow::schema(std::move(storage_fields), schema->metadata()),
      arrow::schema(std::move(input_fields), schema->metadata()), config, std::move(lob_columns));
  ARROW_RETURN_NOT_OK(writer->Init());

  return writer;
}

}  // namespace milvus_storage::segment
