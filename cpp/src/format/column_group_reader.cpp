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

#include "tracing/runtime.h"

#include "milvus-storage/format/column_group_reader.h"

#include <algorithm>
#include <iterator>
#include <sstream>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <arrow/array/util.h>
#include <arrow/chunked_array.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/table.h>
#include <arrow/table_builder.h>
#include <arrow/type.h>
#include <arrow/type_fwd.h>
#include <fmt/format.h>

#include "async_read.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/log.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/common/macro.h"  // for UNLIKELY
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"
#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "milvus-storage/format/deltalake/deltalake_format_reader.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "milvus-storage/format/paimon/paimon_format_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"

namespace milvus_storage::api {

using internal::ChunkBatches;

template <typename ReaderT>
class ColumnGroupReaderImpl : public ColumnGroupReader {
  public:
  ColumnGroupReaderImpl(const std::shared_ptr<arrow::Schema>& schema,
                        const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
                        const std::shared_ptr<const milvus_storage::api::Properties>& properties,
                        const std::vector<std::string>& needed_columns,
                        const std::function<std::string(const std::string&)>& key_retriever,
                        const milvus_storage::MetadataCache& cache,
                        const std::string& predicate = "");

  ~ColumnGroupReaderImpl() override = default;

  [[nodiscard]] arrow::Status open() override;
  [[nodiscard]] folly::SemiFuture<arrow::Status> open_async(folly::CancellationToken cancellation);
  [[nodiscard]] size_t total_number_of_chunks() const override;
  [[nodiscard]] size_t total_rows() const override;
  [[nodiscard]] arrow::Result<std::vector<int64_t>> get_chunk_indices(const std::vector<int64_t>& row_indices) override;

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk(int64_t chunk_index) override;

  [[nodiscard]] arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks(
      const std::vector<int64_t>& chunk_indices, size_t parallelism = 1) override;

  [[nodiscard]] arrow::Result<uint64_t> get_chunk_estimated_size(int64_t chunk_index) override;
  [[nodiscard]] arrow::Result<std::vector<uint64_t>> get_chunk_column_estimated_sizes(int64_t chunk_index) override;
  [[nodiscard]] arrow::Result<uint64_t> get_chunk_rows(int64_t chunk_index) override;

  [[nodiscard]] const ChunkInfo& get_chunk_info(int64_t chunk_index) const override;
  [[nodiscard]] folly::SemiFuture<arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>> get_chunks_async(
      const ChunkTask& task) override;

  [[nodiscard]] std::shared_ptr<arrow::Schema> get_schema() const override;

  private:
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk_impl(int64_t chunk_index);
  arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks_impl(
      const std::vector<int64_t>& chunk_indices, size_t parallelism);
  arrow::Result<ChunkBatches> read_chunks_serial(const internal::ChunkPlan& plan);
  folly::SemiFuture<arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>> get_chunks_async_impl(
      const ChunkTask& task, const tracing::OperationTrace& trace);

  struct OpenedFile {
    size_t file_index;
    ColumnGroupFile file;
    std::shared_ptr<ReaderT> reader;
    std::vector<ChunkMetadata> row_group_infos;
    std::shared_ptr<arrow::Schema> file_schema;
  };

  [[nodiscard]] arrow::Status append_file_metadata(size_t file_idx,
                                                   const ColumnGroupFile& cg_file,
                                                   const std::vector<ChunkMetadata>& row_group_in_file,
                                                   size_t& rows_in_all_files);

  arrow::Result<std::shared_ptr<ReaderT>> open_reader_for_file(size_t file_index);
  folly::SemiFuture<arrow::Result<std::shared_ptr<ReaderT>>> open_reader_for_file_async(
      size_t file_index, folly::CancellationToken cancellation);

  protected:
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<milvus_storage::api::ColumnGroup> column_group_;
  std::shared_ptr<const milvus_storage::api::Properties> properties_;
  std::vector<std::string> needed_columns_;
  std::function<std::string(const std::string&)> key_retriever_;
  milvus_storage::MetadataCache cache_;
  std::string predicate_;

  // will be initialized after call open()
  std::vector<ChunkInfo> chunk_infos_;
  std::shared_ptr<arrow::Schema> file_schema_;
  size_t total_rows_ = 0;

  std::vector<std::shared_ptr<ReaderT>> format_readers_;
  bool opened_ = false;
};  // ColumnGroupReaderImpl

std::string ChunkInfo::ToString() const {
  std::stringstream ss;
  ss << "ChunkInfo{"
     << "file_index=" << file_index << ", row_offset_in_row_group=" << row_offset_in_row_group
     << ", row_offset_in_file=" << row_offset_in_file << ", number_of_rows=" << number_of_rows
     << ", row_group_index_in_file=" << row_group_index_in_file << ", global_row_end=" << global_row_end
     << ", avg_memory_size=" << avg_memory_size << "}";
  return ss.str();
}

template <typename ReaderT>
ColumnGroupReaderImpl<ReaderT>::ColumnGroupReaderImpl(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::shared_ptr<api::ColumnGroup>& column_group,
    const std::shared_ptr<const api::Properties>& properties,
    const std::vector<std::string>& needed_columns,
    const std::function<std::string(const std::string&)>& key_retriever,
    const milvus_storage::MetadataCache& cache,
    const std::string& predicate)
    : schema_(schema),
      column_group_(column_group),
      properties_(properties),
      needed_columns_(needed_columns),
      key_retriever_(key_retriever),
      cache_(cache),
      predicate_(predicate) {}

template <typename ReaderT>
arrow::Status ColumnGroupReaderImpl<ReaderT>::append_file_metadata(size_t file_idx,
                                                                   const ColumnGroupFile& cg_file,
                                                                   const std::vector<ChunkMetadata>& row_group_in_file,
                                                                   size_t& rows_in_all_files) {
  if (row_group_in_file.empty()) {
    return arrow::Status::OK();
  }

  size_t rows_in_file = 0;
  if ((cg_file.start_index != 0 || cg_file.end_index != row_group_in_file.back().end_offset)) {
    // A manifest file may expose only a subrange of its physical contents.
    // Intersect that range with row groups to produce logical chunk boundaries.
    const auto& start_index = cg_file.start_index;
    const auto& end_index = cg_file.end_index;

    assert(start_index >= 0 && end_index > 0 && start_index < end_index);

    for (size_t j = 0; j < row_group_in_file.size(); ++j) {
      size_t rg_start = row_group_in_file[j].start_offset;
      size_t rg_end = row_group_in_file[j].end_offset;

      size_t overlap_start = std::max(static_cast<size_t>(start_index), rg_start);
      size_t overlap_end = std::min(static_cast<size_t>(end_index), rg_end);

      if (overlap_start < overlap_end) {
        const auto overlap_rows = overlap_end - overlap_start;
        const auto row_group_rows = rg_end - rg_start;
        uint64_t chunk_memory_size = 0;
        if (row_group_in_file[j].memory_size_available) {
          chunk_memory_size = static_cast<uint64_t>(static_cast<unsigned __int128>(row_group_in_file[j].memory_size) *
                                                    overlap_rows / row_group_rows);
        }
        auto column_statistics = row_group_in_file[j].column_statistics;
        if (column_statistics && overlap_rows != row_group_rows) {
          // Bounds and Bloom filters still cover the slice. The null count
          // must describe only the rows in that slice.
          auto statistics = std::make_shared<ChunkMetadata::ColumnStatistics>(*column_statistics);
          for (auto& [name, column] : *statistics) {
            column.null_count = SubsetNullCount(column.null_count, row_group_rows, overlap_rows);
          }
          column_statistics = std::move(statistics);
        }

        rows_in_file += overlap_rows;
        // global_row_end is exclusive across the whole column group and powers
        // the row-to-chunk binary search used by public readers.
        chunk_infos_.emplace_back(ChunkInfo{
            .file_index = file_idx,
            .row_offset_in_row_group = overlap_start - rg_start,
            .row_offset_in_file = overlap_start,
            .number_of_rows = overlap_rows,
            .row_group_index_in_file = j,
            .global_row_end = rows_in_all_files + rows_in_file,
            .avg_memory_size = chunk_memory_size,
            .memory_size_available = row_group_in_file[j].memory_size_available,
            .read_size = row_group_in_file[j].read_size,
            .column_statistics = std::move(column_statistics),
        });
      }
    }
  } else {
    for (size_t j = 0; j < row_group_in_file.size(); ++j) {
      const auto row_group_rows = row_group_in_file[j].end_offset - row_group_in_file[j].start_offset;
      if (row_group_rows == 0) {
        continue;
      }
      rows_in_file += row_group_rows;
      chunk_infos_.emplace_back(ChunkInfo{
          .file_index = file_idx,
          .row_offset_in_row_group = 0,
          .row_offset_in_file = row_group_in_file[j].start_offset,
          .number_of_rows = row_group_rows,
          .row_group_index_in_file = j,
          .global_row_end = rows_in_all_files + rows_in_file,
          .avg_memory_size = row_group_in_file[j].memory_size,
          .memory_size_available = row_group_in_file[j].memory_size_available,
          .read_size = row_group_in_file[j].read_size,
          .column_statistics = row_group_in_file[j].column_statistics,
      });
    }
  }

  rows_in_all_files += rows_in_file;
  return arrow::Status::OK();
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<ReaderT>> ColumnGroupReaderImpl<ReaderT>::open_reader_for_file(size_t file_index) {
  if (file_index >= column_group_->files.size()) {
    return arrow::Status::Invalid("Column group file index out of range: ", file_index,
                                  " >= ", column_group_->files.size());
  }

  auto file = column_group_->files[file_index];
  if (!cache_.enabled()) {
    ARROW_ASSIGN_OR_RAISE(auto reader, FormatReader::create(schema_, column_group_->format, file, properties_,
                                                            needed_columns_, key_retriever_));
    if (!predicate_.empty()) {
      ARROW_RETURN_NOT_OK(reader->set_predicate(predicate_));
    }
    auto typed_reader = std::dynamic_pointer_cast<ReaderT>(reader);
    if (!typed_reader) {
      return arrow::Status::Invalid("FormatReader::create returned incompatible reader for format: ",
                                    column_group_->format);
    }
    return typed_reader;
  } else {
    auto key = ReaderT::MetaTrait::cache_key(file, properties_);
    ARROW_ASSIGN_OR_RAISE(auto metadata, cache_.get<ReaderT>()->get_or_open(key, [this, file]() {
      return FormatReader::load_metadata<ReaderT>(file, properties_, key_retriever_);
    }));
    return FormatReader::create_from_metadata<ReaderT>(metadata, file, schema_, needed_columns_, predicate_);
  }

  return arrow::Status::Invalid("Unreachable code");
}

template <typename ReaderT>
folly::SemiFuture<arrow::Result<std::shared_ptr<ReaderT>>> ColumnGroupReaderImpl<ReaderT>::open_reader_for_file_async(
    size_t file_index, folly::CancellationToken cancellation) {
  FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
  if (file_index >= column_group_->files.size()) {
    return folly::makeSemiFuture(arrow::Result<std::shared_ptr<ReaderT>>(arrow::Status::Invalid(
        "Column group file index out of range: ", file_index, " >= ", column_group_->files.size())));
  }

  auto file = column_group_->files[file_index];
  if (!cache_.enabled()) {
    // A format factory may open the file inline. Run it on the consuming executor.
    return folly::makeSemiFuture()
        .deferValue([schema = schema_, format = column_group_->format, file = std::move(file), properties = properties_,
                     columns = needed_columns_, key_retriever = key_retriever_, cancellation,
                     context = tracing::Capture()](
                        folly::Unit) -> folly::SemiFuture<arrow::Result<std::shared_ptr<FormatReader>>> {
          tracing::ContextScope scope(context);
          FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
          return FormatReader::create_async(schema, format, file, properties, columns, key_retriever);
        })
        .deferValue([predicate = predicate_,
                     format = column_group_->format](arrow::Result<std::shared_ptr<FormatReader>>&& reader_result)
                        -> arrow::Result<std::shared_ptr<ReaderT>> {
          ARROW_ASSIGN_OR_RAISE(auto reader, std::move(reader_result));
          if (!predicate.empty()) {
            ARROW_RETURN_NOT_OK(reader->set_predicate(predicate));
          }
          auto typed_reader = std::dynamic_pointer_cast<ReaderT>(reader);
          if (!typed_reader) {
            return arrow::Status::Invalid("FormatReader::create_async returned incompatible reader for format: ",
                                          format);
          }
          return typed_reader;
        });
  }

  // Cache lookup is deferred. Synchronous formats must also open inside the
  // continuation so one file cannot block submission of the remaining tasks.
  auto key = ReaderT::MetaTrait::cache_key(file, properties_);
  auto context = tracing::Capture();
  return cache_.get<ReaderT>()
      ->get_or_open_async(
          key,
          [file, properties = properties_, key_retriever = key_retriever_, context]() {
            tracing::ContextScope scope(context);
            if constexpr (FormatReaderWithAsyncMetadata<ReaderT>) {
              return ReaderT::MetaTrait::load_metadata_async(file, properties, key_retriever);
            } else {
              return folly::makeSemiFuture(FormatReader::load_metadata<ReaderT>(file, properties, key_retriever));
            }
          })
      .deferValue([file, schema = schema_, columns = needed_columns_, predicate = predicate_, cancellation,
                   context](arrow::Result<typename ReaderT::MetaTrait::MetadataPtr>&& result)
                      -> folly::SemiFuture<arrow::Result<std::shared_ptr<ReaderT>>> {
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto metadata, std::move(result));
        FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
        tracing::ContextScope scope(context);
        if constexpr (FormatReaderWithAsyncMetadata<ReaderT>) {
          return ReaderT::MetaTrait::create_from_metadata_async(std::move(metadata), file, schema, columns, predicate);
        } else {
          return folly::makeSemiFuture(
              FormatReader::create_from_metadata<ReaderT>(std::move(metadata), file, schema, columns, predicate));
        }
      });
}

template <typename ReaderT>
arrow::Status ColumnGroupReaderImpl<ReaderT>::open() {
  const auto& cg_files = column_group_->files;

  size_t rows_in_all_files = 0;
  file_schema_.reset();
  format_readers_.clear();
  format_readers_.resize(cg_files.size());
  chunk_infos_.clear();

  for (size_t file_idx = 0; file_idx < cg_files.size(); ++file_idx) {
    auto& cg_file = cg_files[file_idx];

    if (cg_file.start_index < 0 || cg_file.end_index < 0 || cg_file.start_index >= cg_file.end_index) {
      return arrow::Status::Invalid(
          fmt::format("Invalid start/end index in [file_index={}, path={}]", file_idx, cg_file.path));
    }

    ARROW_ASSIGN_OR_RAISE(format_readers_[file_idx], open_reader_for_file(file_idx));
    ARROW_ASSIGN_OR_RAISE(auto row_group_in_file, format_readers_[file_idx]->get_chunk_metadatas());
    if (!file_schema_) {
      file_schema_ = format_readers_[file_idx]->get_schema();
    }
    ARROW_RETURN_NOT_OK(append_file_metadata(file_idx, cg_file, row_group_in_file, rows_in_all_files));
  }

  total_rows_ = rows_in_all_files;
  opened_ = true;
  return arrow::Status::OK();
}

template <typename ReaderT>
folly::SemiFuture<arrow::Status> ColumnGroupReaderImpl<ReaderT>::open_async(folly::CancellationToken cancellation) {
  const auto& cg_files = column_group_->files;
  for (size_t file_idx = 0; file_idx < cg_files.size(); ++file_idx) {
    const auto& cg_file = cg_files[file_idx];
    if (cg_file.start_index < 0 || cg_file.end_index < 0 || cg_file.start_index >= cg_file.end_index) {
      return folly::makeSemiFuture(arrow::Status::Invalid(
          fmt::format("Invalid start/end index in [file_index={}, path={}]", file_idx, cg_file.path)));
    }
  }

  std::vector<folly::SemiFuture<arrow::Result<OpenedFile>>> futures;
  futures.reserve(cg_files.size());
  // Build all deferred opens before waiting for any file.
  for (size_t file_idx = 0; file_idx < cg_files.size(); ++file_idx) {
    auto cg_file = cg_files[file_idx];
    auto future =
        open_reader_for_file_async(file_idx, cancellation)
            .deferValue([file_idx, cg_file](
                            arrow::Result<std::shared_ptr<ReaderT>>&& reader_result) -> arrow::Result<OpenedFile> {
              ARROW_ASSIGN_OR_RAISE(auto reader, std::move(reader_result));
              ARROW_ASSIGN_OR_RAISE(auto row_group_infos, reader->get_chunk_metadatas());
              auto file_schema = reader->get_schema();
              return OpenedFile{file_idx, cg_file, std::move(reader), std::move(row_group_infos),
                                std::move(file_schema)};
            });
    futures.push_back(std::move(future));
  }

  // File results stay tagged with their manifest index so shared reader state is
  // assembled deterministically after the fan-in.
  return folly::collectAll(std::move(futures))
      .deferValue([this, file_count = cg_files.size(),
                   cancellation = std::move(cancellation)](auto&& open_results) -> arrow::Status {
        ARROW_RETURN_NOT_OK(internal::UnwrapReadResult(internal::CollectReadStatus(open_results)));
        ARROW_RETURN_IF_CANCELLED(cancellation);
        chunk_infos_.clear();
        file_schema_.reset();
        format_readers_.clear();
        format_readers_.resize(file_count);

        size_t rows_in_all_files = 0;
        for (auto& try_result : open_results) {
          auto opened_file = std::move(try_result.value()).ValueOrDie();
          if (!file_schema_ && opened_file.file_schema) {
            file_schema_ = std::move(opened_file.file_schema);
          }
          format_readers_[opened_file.file_index] = std::move(opened_file.reader);
          ARROW_RETURN_NOT_OK(append_file_metadata(opened_file.file_index, opened_file.file,
                                                   opened_file.row_group_infos, rows_in_all_files));
        }

        total_rows_ = rows_in_all_files;
        opened_ = true;
        return arrow::Status::OK();
      });
}

template <typename ReaderT>
size_t ColumnGroupReaderImpl<ReaderT>::total_number_of_chunks() const {
  assert(opened_);
  return chunk_infos_.size();
}

template <typename ReaderT>
size_t ColumnGroupReaderImpl<ReaderT>::total_rows() const {
  assert(opened_);
  return total_rows_;
}

template <typename ReaderT>
arrow::Result<std::vector<int64_t>> ColumnGroupReaderImpl<ReaderT>::get_chunk_indices(
    const std::vector<int64_t>& row_indices) {
  assert(opened_);
  // Map logical column-group rows through exclusive chunk ends, preserving the
  // first occurrence of every touched chunk.
  std::unordered_set<int64_t> unique_chunk_indices;
  std::vector<int64_t> chunk_indices;
  for (int64_t row_index : row_indices) {
    auto it = std::upper_bound(chunk_infos_.begin(), chunk_infos_.end(), row_index,
                               [](int64_t a, const ChunkInfo& b) { return a < b.global_row_end; });
    auto chunk_index = std::distance(chunk_infos_.begin(), it);
    if (chunk_index >= chunk_infos_.size()) {
      return arrow::Status::Invalid(fmt::format("Row index out of range: {}", row_index));
    }

    if (unique_chunk_indices.find(chunk_index) == unique_chunk_indices.end()) {
      unique_chunk_indices.insert(chunk_index);
      chunk_indices.emplace_back(chunk_index);
    }
  }

  return chunk_indices;
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<arrow::RecordBatch>> ColumnGroupReaderImpl<ReaderT>::get_chunk(int64_t chunk_index) {
  return tracing::Run("storage.read", [&]() { return get_chunk_impl(chunk_index); }, false, {.operation = "get_chunk"});
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<arrow::RecordBatch>> ColumnGroupReaderImpl<ReaderT>::get_chunk_impl(int64_t chunk_index) {
  assert(opened_);
  FIU_RETURN_ON(FIUKEY_COLUMN_GROUP_READ_FAIL,
                arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_COLUMN_GROUP_READ_FAIL)));
  if (chunk_index < 0 || chunk_index >= chunk_infos_.size()) {
    return arrow::Status::Invalid(
        fmt::format("Chunk index out of range: {} out of {}", chunk_index, chunk_infos_.size()));
  }
  auto chunk_info = chunk_infos_[chunk_index];

  if (!format_readers_[chunk_info.file_index]) {
    ARROW_ASSIGN_OR_RAISE(format_readers_[chunk_info.file_index], open_reader_for_file(chunk_info.file_index));
  }
  ARROW_ASSIGN_OR_RAISE(auto rb, format_readers_[chunk_info.file_index]->get_chunk(chunk_info.row_group_index_in_file));

  // Vortex applies the predicate before returning this row group, so its row
  // count no longer matches the pre-filter chunk metadata. Other formats use
  // the default no-op predicate hook and still need fragment slicing here.
  const bool predicate_applied = !predicate_.empty() && column_group_->format == LOON_FORMAT_VORTEX;
  if (!predicate_applied && (chunk_info.row_offset_in_row_group != 0 || chunk_info.number_of_rows != rb->num_rows())) {
    rb = rb->Slice(chunk_info.row_offset_in_row_group, chunk_info.number_of_rows);
  }

  return rb;
}

namespace {

// A task can outlive its caller. Only the row counts are needed to slice its result.
arrow::Result<std::vector<size_t>> TaskChunkRows(const ChunkTask& task, const std::vector<ChunkInfo>& chunks) {
  std::vector<size_t> result;
  result.reserve(task.chunk_indices.size());
  for (auto index : task.chunk_indices) {
    if (UNLIKELY(index < 0 || static_cast<size_t>(index) >= chunks.size())) {
      return arrow::Status::Invalid("Chunk index out of range: ", index, " out of ", chunks.size());
    }
    const auto& info = chunks[index];
    if (UNLIKELY(info.file_index != task.file_index)) {
      return arrow::Status::Invalid("Chunk ", index, " belongs to file ", info.file_index, ", not task file ",
                                    task.file_index);
    }
    result.push_back(info.number_of_rows);
  }
  return result;
}

arrow::Result<ChunkBatches> SliceChunks(arrow::RecordBatchReader& rb_reader, const std::vector<size_t>& chunk_rows) {
  ARROW_ASSIGN_OR_RAISE(auto rbs, rb_reader.ToRecordBatches());

  // A format may coalesce the range into different batch boundaries;
  // slice it back into one result per logical chunk.
  ChunkBatches result;
  result.reserve(chunk_rows.size());
  size_t rbs_idx = 0;
  size_t rbs_offset = 0;
  for (auto rows : chunk_rows) {
    if (UNLIKELY(rbs_idx >= rbs.size() || (rbs[rbs_idx]->num_rows() - rbs_offset) < rows)) {
      return arrow::Status::Invalid("Invalid slice of record batches in range read: chunk ", result.size(),
                                    ", expected ", rows, " rows at batch ", rbs_idx, " offset ", rbs_offset);
    }
    auto rb = rbs[rbs_idx]->Slice(rbs_offset, rows);
    result.push_back(std::move(rb));
    rbs_offset += rows;
    if (rbs_offset == rbs[rbs_idx]->num_rows()) {
      rbs_idx++;
      rbs_offset = 0;
    }
  }
  return result;
}

}  // namespace

namespace internal {

arrow::Result<ChunkPlan> PlanChunks(const std::vector<int64_t>& indices, size_t count) {
  ChunkPlan plan(1, indices);
  auto& sorted = plan.front();
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  if (!sorted.empty() && (sorted.front() < 0 || static_cast<size_t>(sorted.back()) >= count)) {
    return arrow::Status::Invalid("Chunk index out of range: ", sorted.front() < 0 ? sorted.front() : sorted.back(),
                                  " out of ", count);
  }
  return plan;
}

ChunkBatches RestoreOrder(const std::vector<int64_t>& indices,
                          const std::vector<int64_t>& sorted,
                          ChunkBatches batches) {
  if (indices == sorted) {
    return batches;
  }
  ChunkBatches result;
  result.reserve(indices.size());
  for (auto index : indices) {
    result.push_back(batches[std::lower_bound(sorted.begin(), sorted.end(), index) - sorted.begin()]);
  }
  return result;
}

folly::SemiFuture<arrow::Result<std::vector<ChunkBatches>>> ReadChunkGroupsAsync(
    folly::FunctionRef<ColumnGroupReader*(size_t)> reader_at,
    const ChunkPlan& plan,
    const std::shared_ptr<const Properties>& properties,
    size_t parallelism,
    folly::CancellationToken cancellation) {
  FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
  auto lookup = [&](size_t group, int64_t index) -> const ChunkInfo& {
    return reader_at(group)->get_chunk_info(index);
  };
  auto tasks = ChunkTask::Build(plan, lookup);
  SplitAsyncTasks(tasks, std::max<size_t>(parallelism, 1), ChunkTask::SplitTraits{lookup},
                  GetAsyncTaskSplitStrategy(properties),
                  GetValueNoError<uint64_t>(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES));

  // Split appends right halves. collectAll preserves submission order, so
  // restoring range order here also restores chunk order within each group.
  std::sort(tasks.begin(), tasks.end(), [](const ChunkTask& a, const ChunkTask& b) {
    return std::tie(a.reader_index, a.chunk_indices.front()) < std::tie(b.reader_index, b.chunk_indices.front());
  });
  std::vector<folly::SemiFuture<arrow::Result<ChunkBatches>>> futures;
  futures.reserve(tasks.size());
  std::vector<std::pair<size_t, size_t>> layout;
  layout.reserve(tasks.size());
  for (auto& task : tasks) {
    task.cancellation = cancellation;
    layout.emplace_back(task.reader_index, task.chunk_indices.size());
    futures.push_back(reader_at(task.reader_index)->get_chunks_async(task));
  }
  return folly::collectAll(std::move(futures))
      .deferValue([layout = std::move(layout), groups = plan.size(), cancellation = std::move(cancellation)](
                      auto&& all_results) -> arrow::Result<std::vector<ChunkBatches>> {
        ARROW_RETURN_NOT_OK(CollectReadStatus(all_results).value());
        ARROW_RETURN_IF_CANCELLED(cancellation);
        std::vector<ChunkBatches> batches(groups);
        for (size_t i = 0; i < layout.size(); ++i) {
          const auto [group, count] = layout[i];
          auto result = std::move(all_results[i].value()).ValueOrDie();
          if (result.size() != count || std::find(result.begin(), result.end(), nullptr) != result.end()) {
            return arrow::Status::Invalid("Invalid chunk results for column group ", group);
          }
          std::move(result.begin(), result.end(), std::back_inserter(batches[group]));
        }
        ARROW_RETURN_IF_CANCELLED(cancellation);
        return batches;
      });
}

}  // namespace internal

template <typename ReaderT>
arrow::Result<ChunkBatches> ColumnGroupReaderImpl<ReaderT>::get_chunks(const std::vector<int64_t>& chunk_indices,
                                                                       size_t parallelism) {
  return tracing::Run("storage.read",
                      [&] {
                        return internal::UnwrapReadResult(
                            folly::makeTryWith([&] { return get_chunks_impl(chunk_indices, parallelism); }));
                      },
                      false, {.operation = "get_chunks"});
}

template <typename ReaderT>
arrow::Result<ChunkBatches> ColumnGroupReaderImpl<ReaderT>::get_chunks_impl(const std::vector<int64_t>& chunk_indices,
                                                                            size_t parallelism) {
  assert(opened_);
  ARROW_ASSIGN_OR_RAISE(auto plan, internal::PlanChunks(chunk_indices, total_number_of_chunks()));
  if (plan.front().empty()) {
    return ChunkBatches{};
  }

  ChunkBatches batches;
  if (parallelism > 1) {
    auto pool = ThreadPoolHolder::GetThreadPool(parallelism);
    auto read = internal::ReadChunkGroupsAsync([this](size_t) { return this; }, plan, properties_, pool->numThreads());
    ARROW_ASSIGN_OR_RAISE(auto groups, std::move(read).via(pool.get()).get());
    batches = std::move(groups.front());
  } else {
    ARROW_ASSIGN_OR_RAISE(
        batches, tracing::Run("storage.read_task", [&] { return read_chunks_serial(plan); }, false,
                              {.operation = "read_chunks_from_files", .format = column_group_->format.c_str()}));
  }
  return internal::RestoreOrder(chunk_indices, plan.front(), std::move(batches));
}

template <typename ReaderT>
arrow::Result<ChunkBatches> ColumnGroupReaderImpl<ReaderT>::read_chunks_serial(const internal::ChunkPlan& plan) {
  // A serial call can run on the pool's only worker. Read on the caller
  // and reuse one file handle across disjoint ranges of that file.
  FIU_RETURN_ON(FIUKEY_COLUMN_GROUP_READ_FAIL,
                arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_COLUMN_GROUP_READ_FAIL)));
  auto tasks = ChunkTask::Build(plan, [this](size_t, int64_t i) -> const ChunkInfo& { return chunk_infos_[i]; });
  ChunkBatches batches;
  batches.reserve(plan.front().size());
  std::shared_ptr<ReaderT> reader;
  size_t file = 0;
  for (const auto& task : tasks) {
    ARROW_ASSIGN_OR_RAISE(auto rows, TaskChunkRows(task, chunk_infos_));
    if (!reader || file != task.file_index) {
      file = task.file_index;
      ARROW_ASSIGN_OR_RAISE(reader, open_reader_for_file(file));
    }
    ARROW_ASSIGN_OR_RAISE(auto range, reader->read_with_range(task.range_start, task.range_end));
    ARROW_ASSIGN_OR_RAISE(auto result, SliceChunks(*range, rows));
    std::move(result.begin(), result.end(), std::back_inserter(batches));
  }
  return batches;
}

template <typename ReaderT>
arrow::Result<uint64_t> ColumnGroupReaderImpl<ReaderT>::get_chunk_estimated_size(int64_t chunk_index) {
  assert(opened_);
  if (UNLIKELY(chunk_index < 0 || chunk_index >= chunk_infos_.size())) {
    return arrow::Status::Invalid(
        fmt::format("Chunk index out of range: {} out of {}", chunk_index, chunk_infos_.size()));
  }
  const auto& chunk_info = chunk_infos_[chunk_index];
  if (!chunk_info.memory_size_available) {
    return arrow::Status::NotImplemented("Chunk memory size estimate is not available");
  }
  return chunk_info.avg_memory_size;
}

template <typename ReaderT>
arrow::Result<std::vector<uint64_t>> ColumnGroupReaderImpl<ReaderT>::get_chunk_column_estimated_sizes(
    int64_t chunk_index) {
  assert(opened_);
  if (UNLIKELY(chunk_index < 0 || chunk_index >= chunk_infos_.size())) {
    return arrow::Status::Invalid(
        fmt::format("Chunk index out of range: {} out of {}", chunk_index, chunk_infos_.size()));
  }

  const auto& chunk_info = chunk_infos_[chunk_index];
  if (!chunk_info.memory_size_available) {
    return arrow::Status::NotImplemented("Column memory size estimate is not available");
  }

  assert(chunk_info.file_index < format_readers_.size());
  const auto& format_reader = format_readers_[chunk_info.file_index];
  assert(format_reader);
  auto file_schema = format_reader->get_schema();
  assert(file_schema);

  ARROW_ASSIGN_OR_RAISE(auto row_group_memory_sizes,
                        format_reader->get_rg_column_memsz(chunk_info.row_group_index_in_file));
  assert(row_group_memory_sizes.size() == static_cast<size_t>(file_schema->num_fields()));

  for (int field_index = 0; field_index < file_schema->num_fields(); ++field_index) {
    if (file_schema->GetFieldIndex(file_schema->field(field_index)->name()) != field_index) {
      return arrow::Status::NotImplemented("Column memory sizes are unavailable for a schema with duplicate fields");
    }
  }

  ARROW_ASSIGN_OR_RAISE(auto physical_sizes, DistributeMemorySizes(chunk_info.avg_memory_size, row_group_memory_sizes));
  std::vector<uint64_t> result(column_group_->columns.size(), 0);
  for (size_t column_index = 0; column_index < column_group_->columns.size(); ++column_index) {
    const auto field_index = file_schema->GetFieldIndex(column_group_->columns[column_index]);
    if (field_index >= 0) {
      result[column_index] = physical_sizes[field_index];
    }
  }
  return result;
}

template <typename ReaderT>
arrow::Result<uint64_t> ColumnGroupReaderImpl<ReaderT>::get_chunk_rows(int64_t chunk_index) {
  assert(opened_);
  if (UNLIKELY(chunk_index < 0 || chunk_index >= chunk_infos_.size())) {
    return arrow::Status::Invalid(
        fmt::format("Chunk index out of range: {} out of {}", chunk_index, chunk_infos_.size()));
  }
  return chunk_infos_[chunk_index].number_of_rows;
}

template <typename ReaderT>
const ChunkInfo& ColumnGroupReaderImpl<ReaderT>::get_chunk_info(int64_t chunk_index) const {
  assert(chunk_index >= 0 && static_cast<size_t>(chunk_index) < chunk_infos_.size());
  return chunk_infos_[chunk_index];
}

template <typename ReaderT>
folly::SemiFuture<arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>>
ColumnGroupReaderImpl<ReaderT>::get_chunks_async(const ChunkTask& task) {
  return tracing::RunAsync(
      "storage.read_task", [&](const tracing::OperationTrace& trace) { return get_chunks_async_impl(task, trace); },
      "get_chunks_async", column_group_->format.c_str());
}

template <typename ReaderT>
folly::SemiFuture<arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>>
ColumnGroupReaderImpl<ReaderT>::get_chunks_async_impl(const ChunkTask& task, const tracing::OperationTrace& trace) {
  FOLLY_ARROW_RETURN_IF_CANCELLED(task.cancellation);
  FIU_RETURN_ON(FIUKEY_COLUMN_GROUP_READ_FAIL,
                folly::makeSemiFuture(arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>(
                    arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_COLUMN_GROUP_READ_FAIL)))));

  FOLLY_ARROW_ASSIGN_OR_RAISE(auto rows, TaskChunkRows(task, chunk_infos_));

  // Each task opens independent mutable format-reader state; immutable cached
  // metadata may still be shared across those readers.
  return open_reader_for_file_async(task.file_index, task.cancellation)
      .defer(tracing::CompleteAsync(
          trace,
          [trace, range_start = task.range_start, range_end = task.range_end, rows = std::move(rows),
           cancellation = task.cancellation](arrow::Result<std::shared_ptr<ReaderT>>&& reader_result) mutable
          -> folly::SemiFuture<arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>> {
            FOLLY_ARROW_ASSIGN_OR_RAISE(auto reader, std::move(reader_result));
            FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
            return reader->read_with_range_async(range_start, range_end)
                .defer(tracing::CompleteAsync(
                    trace,
                    [reader = std::move(reader), rows = std::move(rows),
                     cancellation](arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>&& rb_reader_result)
                        -> arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> {
                      // Lifetime-only capture: drain the Arrow reader before releasing
                      // the independent FormatReader that produced it.
                      (void)reader;
                      ARROW_ASSIGN_OR_RAISE(auto rb_reader, std::move(rb_reader_result));
                      ARROW_ASSIGN_OR_RAISE(auto result, SliceChunks(*rb_reader, rows));
                      ARROW_RETURN_IF_CANCELLED(cancellation);
                      return result;
                    }));
          }));
}

template <typename ReaderT>
std::shared_ptr<arrow::Schema> ColumnGroupReaderImpl<ReaderT>::get_schema() const {
  return file_schema_;
}

arrow::Result<std::unique_ptr<ColumnGroupReader>> ColumnGroupReader::create(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
    const std::vector<std::string>& needed_columns,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    const std::string& predicate,
    const milvus_storage::MetadataCache& cache) {
  if (!column_group) {
    return arrow::Status::Invalid("Column group cannot be null");
  }
  const bool cache_enabled =
      cache.enabled() && GetValueNoError<bool>(properties, PROPERTY_READER_METADATA_CACHE_ENABLE);

  std::shared_ptr<arrow::Schema> out_schema;
  std::vector<std::string> filtered_columns;
  for (const auto& col_name : needed_columns) {
    if (std::find(column_group->columns.begin(), column_group->columns.end(), col_name) !=
        column_group->columns.end()) {
      filtered_columns.emplace_back(col_name);
    }
  }

  if (schema) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto& col_name : filtered_columns) {
      auto field = schema->GetFieldByName(col_name);
      if (!field) {
        return arrow::Status::Invalid(
            "ColumnGroupReader: column '" + col_name +
            "' found in column_group but not in schema. Schema fields: " + schema->ToString());
      }
      fields.emplace_back(field);
    }
    out_schema = std::make_shared<arrow::Schema>(fields);
  }

  auto create_reader = [&](const milvus_storage::MetadataCache& metadata_cache) {
    return metadata_cache.dispatch(
        column_group->format,
        [&](auto typed_cache) -> arrow::Result<std::unique_ptr<ColumnGroupReader>> {
          if (!typed_cache) {
            return arrow::Status::Invalid("Format reader metadata cache is null");
          }

          using TypedCache = typename decltype(typed_cache)::element_type;
          using ReaderT = typename TypedCache::ReaderType;
          std::unique_ptr<ColumnGroupReader> reader = std::make_unique<ColumnGroupReaderImpl<ReaderT>>(
              out_schema, column_group, properties, filtered_columns, key_retriever, metadata_cache, predicate);
          ARROW_RETURN_NOT_OK(reader->open());
          return reader;
        },
        properties);
  };

  if (!cache_enabled) {
    return create_reader(milvus_storage::MetadataCache(false));
  }

  return create_reader(cache);
}

folly::SemiFuture<arrow::Result<std::unique_ptr<ColumnGroupReader>>> ColumnGroupReader::create_async(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
    const std::vector<std::string>& needed_columns,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    const std::string& predicate,
    const milvus_storage::MetadataCache& cache,
    folly::CancellationToken cancellation) {
  using ResultType = arrow::Result<std::unique_ptr<ColumnGroupReader>>;
  if (!column_group) {
    return folly::makeSemiFuture(ResultType(arrow::Status::Invalid("Column group cannot be null")));
  }
  const bool cache_enabled =
      cache.enabled() && GetValueNoError<bool>(properties, PROPERTY_READER_METADATA_CACHE_ENABLE);

  std::shared_ptr<arrow::Schema> out_schema;
  std::vector<std::string> filtered_columns;
  for (const auto& col_name : needed_columns) {
    if (std::find(column_group->columns.begin(), column_group->columns.end(), col_name) !=
        column_group->columns.end()) {
      filtered_columns.emplace_back(col_name);
    }
  }

  if (schema) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto& col_name : filtered_columns) {
      auto field = schema->GetFieldByName(col_name);
      if (!field) {
        return folly::makeSemiFuture(ResultType(
            arrow::Status::Invalid("ColumnGroupReader: column '" + col_name +
                                   "' found in column_group but not in schema. Schema fields: " + schema->ToString())));
      }
      fields.emplace_back(field);
    }
    out_schema = std::make_shared<arrow::Schema>(fields);
  }

  auto create_reader = [&](const milvus_storage::MetadataCache& metadata_cache) {
    return metadata_cache.dispatch(
        column_group->format,
        [&](auto typed_cache) -> folly::SemiFuture<arrow::Result<std::unique_ptr<ColumnGroupReader>>> {
          if (!typed_cache) {
            return folly::makeSemiFuture(ResultType(arrow::Status::Invalid("Format reader metadata cache is null")));
          }

          using TypedCache = typename decltype(typed_cache)::element_type;
          using ReaderT = typename TypedCache::ReaderType;
          auto reader = std::make_unique<ColumnGroupReaderImpl<ReaderT>>(
              out_schema, column_group, properties, filtered_columns, key_retriever, metadata_cache, predicate);
          auto* reader_ptr = reader.get();
          // The continuation owns the unique_ptr while open_async() uses reader_ptr.
          return reader_ptr->open_async(cancellation)
              .deferValue([reader = std::move(reader)](
                              arrow::Status status) mutable -> arrow::Result<std::unique_ptr<ColumnGroupReader>> {
                ARROW_RETURN_NOT_OK(status);
                return std::move(reader);
              });
        },
        properties);
  };

  if (!cache_enabled) {
    return create_reader(milvus_storage::MetadataCache(false));
  }

  return create_reader(cache);
}

}  // namespace milvus_storage::api
