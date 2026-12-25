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

#include "milvus-storage/column_accessor.h"

#include <algorithm>
#include <optional>
#include <utility>

#include <arrow/chunk_resolver.h>
#include <folly/coro/Task.h>

#include "milvus-storage/common/arrow_util.h"

namespace milvus_storage::api {

std::shared_ptr<BatchPin> get_batch_pin(const arrow::RecordBatch&) {
  // The uncached reader returns independently owned Arrow buffers.
  return nullptr;
}

namespace column_loader {

using ChunkInfos = std::shared_ptr<const std::vector<ChunkInfo>>;
using Batch = std::shared_ptr<arrow::RecordBatch>;
using ChunkReaderResult = arrow::Result<std::unique_ptr<ChunkReader>>;

// The Reader shares file metadata. A ChunkReader lives only for the group open or the single-column read.
static folly::coro::Task<ChunkReaderResult> open_chunk_reader(std::shared_ptr<Reader> reader,
                                                              int64_t group,
                                                              std::shared_ptr<std::vector<std::string>> columns,
                                                              int64_t expected_rows,
                                                              bool async_read,
                                                              folly::CancellationToken cancellation) {
  if (cancellation.isCancellationRequested()) {
    co_return arrow::Status::Cancelled("Column open canceled");
  }
  // GCC 12 can destroy the result twice when a conditional expression
  // mixes co_await with a synchronous return. Keep the two branches separate.
  ChunkReaderResult result;
  if (async_read) {
    result = co_await reader->get_chunk_reader_async(group, columns, cancellation);
  } else {
    result = reader->get_chunk_reader(group, columns);
  }
  if (!result.ok()) {
    co_return result.status();
  }
  if (cancellation.isCancellationRequested()) {
    co_return arrow::Status::Cancelled("Column open canceled");
  }
  const auto count = (*result)->total_number_of_chunks();
  size_t rows = 0;
  if (count > 0) {
    const auto last = (*result)->get_chunk_info(count - 1);
    if (!last.ok()) {
      co_return last.status();
    }
    rows = last->global_row_end;
  }
  if (rows != static_cast<size_t>(expected_rows)) {
    co_return arrow::Status::Invalid("Column row count ", rows, " differs from manifest ", expected_rows);
  }
  co_return std::move(result);
}

class RawColumnAccessor final : public ColumnAccessor, public std::enable_shared_from_this<RawColumnAccessor> {
  public:
  RawColumnAccessor(std::shared_ptr<Reader> reader, const ColumnLoadInfo& column, bool async_read)
      : reader_(std::move(reader)),
        group_(column.column_group_index),
        columns_(std::make_shared<std::vector<std::string>>(1, column.column_name)),
        rows_(column.num_rows),
        async_read_(async_read) {}

  using Self = std::shared_ptr<const RawColumnAccessor>;

  folly::coro::Task<ChunkReaderResult> open(folly::CancellationToken cancellation) const {
    return open_chunk_reader(reader_, group_, columns_, rows_, async_read_, std::move(cancellation));
  }

  folly::SemiFuture<arrow::Result<ChunkInfos>> get_chunk_infos_async(
      folly::CancellationToken cancellation) const override {
    return open(cancellation)
        .semi()
        .deferValue([cancellation](ChunkReaderResult&& result) -> arrow::Result<ChunkInfos> {
          ARROW_ASSIGN_OR_RAISE(auto reader, std::move(result));
          const auto count = reader->total_number_of_chunks();
          auto chunks = std::make_shared<std::vector<ChunkInfo>>();
          chunks->reserve(count);
          size_t rows = 0;
          for (size_t i = 0; i < count; ++i) {
            ARROW_ASSIGN_OR_RAISE(auto info, reader->get_chunk_info(i));
            if (info.global_row_end < rows || info.global_row_end - rows != info.number_of_rows) {
              return arrow::Status::Invalid("Discontinuous logical column at chunk ", i);
            }
            rows = info.global_row_end;
            chunks->emplace_back(std::move(info));
          }
          ARROW_RETURN_IF_CANCELLED(cancellation);
          return chunks;
        });
  }

  folly::SemiFuture<arrow::Result<ScanBatch>> scan_async(int64_t row_offset,
                                                         int64_t max_rows,
                                                         std::string predicate,
                                                         folly::CancellationToken cancellation) const override {
    return scan(shared_from_this(), row_offset, max_rows, std::move(predicate), std::move(cancellation)).semi();
  }

  folly::SemiFuture<arrow::Result<ScanBatch>> scan_async(int64_t chunk_index,
                                                         std::string predicate,
                                                         folly::CancellationToken cancellation) const override {
    return scan(shared_from_this(), chunk_index, std::nullopt, std::move(predicate), std::move(cancellation)).semi();
  }

  folly::SemiFuture<arrow::Result<TakeBatch>> take_async(std::vector<int64_t> offsets,
                                                         size_t parallelism_hint,
                                                         folly::CancellationToken cancellation) const override {
    return take(shared_from_this(), std::move(offsets), parallelism_hint, std::move(cancellation)).semi();
  }

  private:
  folly::coro::Task<arrow::Result<std::vector<Batch>>> read_chunks(ChunkReader& reader,
                                                                   const std::vector<int64_t>& indices,
                                                                   const folly::CancellationToken& cancellation) const {
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column read canceled");
    }
    arrow::Result<std::vector<Batch>> result;
    if (async_read_) {
      result = co_await reader.get_chunks_async(indices, 1, cancellation);
    } else {
      result = reader.get_chunks(indices);
    }
    if (!result.ok()) {
      co_return result.status();
    }
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column read canceled");
    }
    if (result->size() != indices.size()) {
      co_return arrow::Status::Invalid("Missing batches for column read");
    }
    for (size_t i = 0; i < indices.size(); ++i) {
      const auto info = reader.get_chunk_info(indices[i]);
      if (!info.ok()) {
        co_return info.status();
      }
      const auto& batch = (*result)[i];
      if (!batch || batch->num_columns() != 1 || batch->num_rows() != static_cast<int64_t>(info->number_of_rows)) {
        co_return arrow::Status::Invalid("Unexpected column batch for chunk ", indices[i]);
      }
    }
    co_return std::move(result);
  }

  static folly::coro::Task<arrow::Result<ScanBatch>> scan(Self self,
                                                          int64_t start,
                                                          std::optional<int64_t> max_rows,
                                                          std::string predicate,
                                                          folly::CancellationToken cancellation) {
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column scan canceled");
    }
    if (!predicate.empty()) {
      co_return arrow::Status::NotImplemented("Column predicate pushdown is unavailable");
    }
    if (start < 0 || (max_rows && (start > self->rows_ || *max_rows <= 0))) {
      co_return arrow::Status::Invalid("Invalid scan range starting at ", start);
    }
    if (max_rows && start == self->rows_) {
      co_return ScanBatch{start, start, nullptr};
    }
    auto opened = co_await self->open(cancellation);
    if (!opened.ok()) {
      co_return opened.status();
    }
    auto& reader = **opened;
    std::vector<int64_t> indices{start};
    if (max_rows) {
      auto located = reader.get_chunk_indices(indices);
      if (!located.ok()) {
        co_return located.status();
      }
      indices = std::move(located).ValueOrDie();
    }
    const auto info = reader.get_chunk_info(indices.front());
    if (!info.ok()) {
      co_return info.status();
    }
    const int64_t first = info->global_row_end - info->number_of_rows;
    const int64_t offset = max_rows ? start : first;
    const auto remaining = static_cast<int64_t>(info->global_row_end) - offset;
    const auto length = max_rows ? std::min(*max_rows, remaining) : remaining;
    auto read = co_await self->read_chunks(reader, indices, cancellation);
    if (!read.ok()) {
      co_return read.status();
    }
    const auto& batch = read->front();
    co_return ScanBatch{offset, offset + length,
                        length == batch->num_rows() ? batch : batch->Slice(offset - first, length)};
  }

  static folly::coro::Task<arrow::Result<TakeBatch>> take(Self self,
                                                          std::vector<int64_t> offsets,
                                                          size_t parallelism_hint,
                                                          folly::CancellationToken cancellation) {
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column take canceled");
    }
    if (offsets.empty()) {
      co_return TakeBatch{};
    }
    bool sorted_unique = true;
    for (size_t i = 0; i < offsets.size(); ++i) {
      if (offsets[i] < 0 || offsets[i] >= self->rows_) {
        co_return arrow::Status::Invalid("Row offset out of range: ", offsets[i]);
      }
      if (i > 0 && offsets[i] <= offsets[i - 1]) {
        sorted_unique = false;
      }
    }

    // Reader requires strictly increasing offsets. Keep the original order for row references.
    std::vector<int64_t> unique_offsets;
    if (!sorted_unique) {
      unique_offsets = offsets;
      std::sort(unique_offsets.begin(), unique_offsets.end());
      unique_offsets.erase(std::unique(unique_offsets.begin(), unique_offsets.end()), unique_offsets.end());
    }
    const auto& indices = sorted_unique ? offsets : unique_offsets;
    arrow::Result<std::shared_ptr<arrow::Table>> result;
    if (self->async_read_) {
      result = co_await self->reader_->take_async(indices, parallelism_hint, self->columns_, cancellation);
    } else {
      // A synchronous caller may already be running on the Reader's worker pool.
      // Keep the read serial to avoid waiting for work queued to the same pool.
      result = self->reader_->take(indices, 1, self->columns_);
    }
    if (!result.ok()) {
      co_return result.status();
    }
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column take canceled");
    }
    if ((*result)->num_columns() != 1 || (*result)->num_rows() != static_cast<int64_t>(indices.size())) {
      co_return arrow::Status::Invalid("Unexpected table for column take");
    }

    // Keep the Reader's batch boundaries and let duplicates share the same selected row.
    auto batches = ConvertTableToRecordBatchs(*result);
    if (!batches.ok()) {
      co_return batches.status();
    }
    TakeBatch output;
    output.batches = std::move(batches).ValueOrDie();
    const arrow::internal::ChunkResolver resolver(output.batches);
    output.rows.reserve(offsets.size());
    for (size_t i = 0; i < offsets.size(); ++i) {
      const auto row = sorted_unique ? static_cast<int64_t>(i)
                                     : std::lower_bound(indices.begin(), indices.end(), offsets[i]) - indices.begin();
      const auto location = resolver.Resolve(row);
      output.rows.push_back({location.chunk_index, location.index_in_chunk});
    }
    co_return output;
  }

  const std::shared_ptr<Reader> reader_;
  const int64_t group_;
  const std::shared_ptr<std::vector<std::string>> columns_;
  const int64_t rows_;
  const bool async_read_;
};

}  // namespace column_loader

folly::SemiFuture<arrow::Result<ColumnAccessor::GroupAccessors>> ColumnAccessor::create_async(
    const std::shared_ptr<Reader>& reader,
    const std::vector<ColumnLoadInfo>& columns,
    std::shared_ptr<const Properties> properties,
    folly::CancellationToken cancellation) {
  using Result = arrow::Result<GroupAccessors>;
  FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
  if (!reader) {
    return folly::makeSemiFuture(Result(arrow::Status::Invalid("Column accessors require a reader")));
  }
  FOLLY_ARROW_ASSIGN_OR_RAISE(const auto async_read, GetValue<bool>(properties, PROPERTY_LOADER_ASYNC_READ_ENABLED));
  GroupAccessors accessors;
  accessors.reserve(columns.size());
  std::vector<std::string> eager;
  for (const auto& column : columns) {
    if (column.column_group_index != columns.front().column_group_index ||
        column.num_rows != columns.front().num_rows) {
      return folly::makeSemiFuture(Result(arrow::Status::Invalid("Columns must share a group and row count")));
    }
    accessors.emplace_back(std::make_shared<column_loader::RawColumnAccessor>(reader, column, async_read));
    if (!column.lazy_load) {
      eager.push_back(column.column_name);
    }
  }
  if (eager.empty()) {
    return folly::makeSemiFuture(Result(std::move(accessors)));
  }

  // Validate every eager column in one projection, without opening lazy siblings.
  const auto& group = columns.front();
  auto projection = std::make_shared<std::vector<std::string>>(std::move(eager));
  auto opened = column_loader::open_chunk_reader(reader, group.column_group_index, std::move(projection),
                                                 group.num_rows, async_read, std::move(cancellation));
  return std::move(opened).semi().deferValue([accessors = std::move(accessors)](auto&& result) mutable -> Result {
    ARROW_RETURN_NOT_OK(result.status());
    return std::move(accessors);
  });
}

}  // namespace milvus_storage::api
