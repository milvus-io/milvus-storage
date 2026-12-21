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

#include "milvus-storage/segment/segment_reader.h"

#include <arrow/array/array_binary.h>
#include <arrow/table.h>
#include <arrow/type.h>

#include <unordered_map>
#include <unordered_set>

#include "milvus-storage/lob_column/lob_column_reader.h"
#include "milvus-storage/reader.h"
#include "segment/segment_schema.h"

namespace milvus_storage::segment {

namespace {

using LobReaders = std::unordered_map<int, std::shared_ptr<lob_column::LobColumnReader>>;

arrow::Result<std::shared_ptr<arrow::RecordBatch>> ResolveLobColumnsBatch(
    const std::shared_ptr<arrow::RecordBatch>& storage_batch,
    const std::shared_ptr<arrow::Schema>& target_schema,
    const LobReaders& lob_readers) {
  auto columns = storage_batch->columns();
  if (columns.size() != static_cast<size_t>(target_schema->num_fields())) {
    return arrow::Status::Invalid("storage batch column count does not match segment schema");
  }
  for (const auto& [i, reader] : lob_readers) {
    if (columns[i]->type_id() != arrow::Type::BINARY) {
      return arrow::Status::Invalid("expected BinaryArray for LOB column reference");
    }
    auto refs = std::static_pointer_cast<arrow::BinaryArray>(columns[i]);
    ARROW_ASSIGN_OR_RAISE(auto resolved, reader->ReadArrowArray(refs));
    if (target_schema->field(i)->type()->id() == arrow::Type::STRING) {
      ARROW_ASSIGN_OR_RAISE(columns[i], resolved->View(arrow::utf8()));
      ARROW_RETURN_NOT_OK(columns[i]->ValidateFull());
    } else {
      columns[i] = std::move(resolved);
    }
  }
  return arrow::RecordBatch::Make(target_schema, storage_batch->num_rows(), std::move(columns));
}

// Both steps can fail after the underlying stream has already advanced. The
// caller latches the returned error to avoid skipping a batch on retry.
arrow::Status ReadResolvedBatch(arrow::RecordBatchReader& reader,
                                const std::shared_ptr<arrow::Schema>& schema,
                                const LobReaders& lob_readers,
                                std::shared_ptr<arrow::RecordBatch>* batch) {
  std::shared_ptr<arrow::RecordBatch> storage_batch;
  ARROW_RETURN_NOT_OK(reader.ReadNext(&storage_batch));
  if (!storage_batch) {
    *batch = nullptr;
    return arrow::Status::OK();
  }
  ARROW_ASSIGN_OR_RAISE(*batch, ResolveLobColumnsBatch(storage_batch, schema, lob_readers));
  return arrow::Status::OK();
}

class LobResolvingRecordBatchReader : public arrow::RecordBatchReader {
  public:
  LobResolvingRecordBatchReader(std::shared_ptr<arrow::RecordBatchReader> inner,
                                std::shared_ptr<arrow::Schema> resolved_schema,
                                LobReaders lob_readers)
      : inner_(std::move(inner)), resolved_schema_(std::move(resolved_schema)), lob_readers_(std::move(lob_readers)) {}

  std::shared_ptr<arrow::Schema> schema() const override { return resolved_schema_; }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) override {
    ARROW_RETURN_NOT_OK(stream_error_);
    stream_error_ = ReadResolvedBatch(*inner_, resolved_schema_, lob_readers_, batch);
    return stream_error_;
  }

  private:
  std::shared_ptr<arrow::RecordBatchReader> inner_;
  std::shared_ptr<arrow::Schema> resolved_schema_;
  LobReaders lob_readers_;
  arrow::Status stream_error_ = arrow::Status::OK();
};

}  // namespace

// implementation of SegmentReader
class SegmentReaderImpl : public SegmentReader {
  public:
  SegmentReaderImpl(std::shared_ptr<arrow::fs::FileSystem> fs,
                    std::shared_ptr<arrow::Schema> original_schema,
                    std::shared_ptr<arrow::Schema> extracted_schema,
                    std::shared_ptr<arrow::Schema> storage_schema,
                    std::vector<std::string> extracted_columns,
                    const SegmentReaderConfig& config,
                    LobColumnIndices lob_column_indices)
      : fs_(std::move(fs)),
        original_schema_(std::move(original_schema)),
        extracted_schema_(std::move(extracted_schema)),
        storage_schema_(std::move(storage_schema)),
        extracted_columns_(std::move(extracted_columns)),
        config_(config),
        lob_column_indices_(std::move(lob_column_indices)),
        closed_(false),
        total_rows_(0) {}

  ~SegmentReaderImpl() override {
    if (!closed_) {
      (void)Close();
    }
  }

  arrow::Status Init(const std::shared_ptr<api::ColumnGroups>& column_groups) {
    column_groups_ = column_groups;

    // create api::Reader with needed columns (storage schema column names)
    std::vector<std::string> storage_column_names;
    for (int i = 0; i < storage_schema_->num_fields(); i++) {
      storage_column_names.push_back(storage_schema_->field(i)->name());
    }

    auto needed_columns = std::make_shared<std::vector<std::string>>(storage_column_names);
    reader_ = api::Reader::create(column_groups_, storage_schema_, needed_columns, config_.properties);

    if (config_.key_retriever) {
      reader_->set_keyretriever(config_.key_retriever);
    }

    for (const auto& [extracted_idx, field_id] : lob_column_indices_) {
      auto lob = config_.lob_columns.at(field_id);
      if (!lob.key_retriever) {
        lob.key_retriever = config_.key_retriever;
      }
      ARROW_ASSIGN_OR_RAISE(auto lob_reader, lob_column::CreateLobColumnReader(fs_, lob));
      lob_readers_[extracted_idx] = std::move(lob_reader);
    }

    // get record batch reader for sequential access
    ARROW_ASSIGN_OR_RAISE(batch_reader_, reader_->get_record_batch_reader());

    return arrow::Status::OK();
  }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) override {
    if (closed_) {
      return arrow::Status::Invalid("reader is closed");
    }

    ARROW_RETURN_NOT_OK(stream_error_);
    stream_error_ = ReadResolvedBatch(*batch_reader_, extracted_schema_, lob_readers_, batch);
    if (stream_error_.ok() && *batch) {
      total_rows_ += (*batch)->num_rows();
    }
    return stream_error_;
  }

  arrow::Result<std::shared_ptr<arrow::Table>> Take(const std::vector<int64_t>& row_indices,
                                                    size_t parallelism) override {
    if (closed_) {
      return arrow::Status::Invalid("reader is closed");
    }

    if (row_indices.empty()) {
      // return empty table with correct schema
      return arrow::Table::MakeEmpty(extracted_schema_);
    }

    // use api::Reader's take method
    ARROW_ASSIGN_OR_RAISE(auto storage_table, reader_->take(row_indices, parallelism));

    // convert table to batches, resolve TEXT, then convert back
    arrow::TableBatchReader table_reader(*storage_table);
    std::vector<std::shared_ptr<arrow::RecordBatch>> resolved_batches;

    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
      ARROW_RETURN_NOT_OK(table_reader.ReadNext(&batch));
      if (!batch) {
        break;
      }
      ARROW_ASSIGN_OR_RAISE(auto resolved_batch, ResolveLobColumnsBatch(batch, extracted_schema_, lob_readers_));
      resolved_batches.push_back(resolved_batch);
    }

    if (resolved_batches.empty()) {
      return arrow::Table::MakeEmpty(extracted_schema_);
    }

    return arrow::Table::FromRecordBatches(extracted_schema_, resolved_batches);
  }

  std::shared_ptr<arrow::Schema> schema() const override { return extracted_schema_; }

  std::shared_ptr<arrow::Schema> GetOriginalSchema() const override { return original_schema_; }

  const std::vector<std::string>& GetExtractedColumns() const override { return extracted_columns_; }

  int64_t GetTotalRows() const override { return total_rows_; }

  arrow::Status Close() override {
    if (closed_) {
      return arrow::Status::OK();
    }

    // Derived streams own their readers and may outlive this handle.
    lob_readers_.clear();
    batch_reader_.reset();
    reader_.reset();
    closed_ = true;
    return arrow::Status::OK();
  }

  bool IsClosed() const override { return closed_; }

  arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> GetStream(const std::string& predicate) override {
    if (closed_) {
      return arrow::Status::Invalid("reader is closed");
    }

    ARROW_ASSIGN_OR_RAISE(auto inner, reader_->get_record_batch_reader(predicate));

    return std::make_shared<LobResolvingRecordBatchReader>(std::move(inner), extracted_schema_, lob_readers_);
  }

  arrow::Result<std::unique_ptr<api::ChunkReader>> GetChunkReader(
      int64_t column_group_index, const std::shared_ptr<std::vector<std::string>>& needed_columns) override {
    if (closed_) {
      return arrow::Status::Invalid("reader is closed");
    }
    return reader_->get_chunk_reader(column_group_index, needed_columns);
  }

  std::shared_ptr<api::ColumnGroups> GetColumnGroups() const override { return column_groups_; }

  private:
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> original_schema_;
  std::shared_ptr<arrow::Schema> extracted_schema_;
  std::shared_ptr<arrow::Schema> storage_schema_;
  std::vector<std::string> extracted_columns_;
  SegmentReaderConfig config_;
  LobColumnIndices lob_column_indices_;

  bool closed_;
  int64_t total_rows_;

  std::shared_ptr<api::ColumnGroups> column_groups_;
  std::unique_ptr<api::Reader> reader_;
  std::shared_ptr<arrow::RecordBatchReader> batch_reader_;

  // LOB column readers (TEXT or BINARY), keyed by index in extracted schema
  LobReaders lob_readers_;
  arrow::Status stream_error_ = arrow::Status::OK();
};

// factory function - create from ColumnGroups
arrow::Result<std::unique_ptr<SegmentReader>> SegmentReader::Create(
    std::shared_ptr<arrow::fs::FileSystem> fs,
    const std::shared_ptr<api::ColumnGroups>& column_groups,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::vector<std::string>& columns,
    const SegmentReaderConfig& config) {
  if (!fs) {
    return arrow::Status::Invalid("filesystem is null");
  }

  if (!schema) {
    return arrow::Status::Invalid("schema is null");
  }

  if (!column_groups) {
    return arrow::Status::Invalid("column_groups is null");
  }

  if (!config.properties) {
    return arrow::Status::Invalid("Properties must not be null");
  }

  // Validate against the full schema even when only a subset is requested.
  ARROW_ASSIGN_OR_RAISE(auto lob_columns, ValidateLobColumns(*schema, config.lob_columns));
  std::unordered_set<std::string> selected(columns.begin(), columns.end());
  auto extracted_columns = columns.empty() ? schema->field_names() : columns;
  std::vector<std::shared_ptr<arrow::Field>> extracted_fields;
  std::vector<std::shared_ptr<arrow::Field>> storage_fields;
  LobColumnIndices lob_column_indices;
  for (int i = 0; i < schema->num_fields(); ++i) {
    const auto& field = schema->field(i);
    if (!selected.empty() && !selected.contains(field->name())) {
      continue;
    }

    auto it = lob_columns.find(i);
    if (it != lob_columns.end()) {
      lob_column_indices.emplace(extracted_fields.size(), it->second);
      storage_fields.push_back(LobStorageField(field));
    } else {
      storage_fields.push_back(field);
    }
    extracted_fields.push_back(field);
  }

  if (extracted_fields.empty()) {
    return arrow::Status::Invalid("no columns to extract");
  }

  auto extracted_schema = arrow::schema(std::move(extracted_fields), schema->metadata());
  auto storage_schema = arrow::schema(std::move(storage_fields), schema->metadata());
  auto reader =
      std::make_unique<SegmentReaderImpl>(std::move(fs), schema, extracted_schema, storage_schema,
                                          std::move(extracted_columns), config, std::move(lob_column_indices));

  ARROW_RETURN_NOT_OK(reader->Init(column_groups));

  return reader;
}

// factory function - open from manifest
arrow::Result<std::unique_ptr<SegmentReader>> SegmentReader::Open(std::shared_ptr<arrow::fs::FileSystem> fs,
                                                                  const std::shared_ptr<api::Manifest>& manifest,
                                                                  const std::shared_ptr<arrow::Schema>& schema,
                                                                  const std::vector<std::string>& columns,
                                                                  const SegmentReaderConfig& config) {
  if (!fs) {
    return arrow::Status::Invalid("filesystem is null");
  }

  if (!schema) {
    return arrow::Status::Invalid("schema is null");
  }

  if (!manifest) {
    return arrow::Status::Invalid("manifest is null");
  }

  return Create(std::move(fs), std::make_shared<api::ColumnGroups>(manifest->columnGroups()), schema, columns, config);
}

}  // namespace milvus_storage::segment
