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
#include <iterator>
#include <map>
#include <optional>
#include <utility>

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

class RawColumnAccessor final : public ColumnAccessor, public std::enable_shared_from_this<RawColumnAccessor> {
  public:
  RawColumnAccessor(std::shared_ptr<Reader> reader,
                    int64_t group,
                    std::string name,
                    int64_t rows,
                    bool async_read,
                    uint64_t window_bytes)
      : reader_(std::move(reader)),
        group_(group),
        columns_(std::make_shared<std::vector<std::string>>(1, std::move(name))),
        rows_(rows),
        async_read_(async_read),
        window_bytes_(window_bytes) {}

  // Reader shares file metadata across opens. Each operation owns its
  // stateful ChunkReader only until that operation has finished.
  using Self = std::shared_ptr<const RawColumnAccessor>;
  static folly::coro::Task<ChunkReaderResult> open(Self self, folly::CancellationToken cancellation) {
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column open canceled");
    }
    // GCC 12 can destroy the result twice when a conditional expression
    // mixes co_await with a synchronous return. Keep the two branches separate.
    ChunkReaderResult result;
    if (self->async_read_) {
      result = co_await self->reader_->get_chunk_reader_async(self->group_, self->columns_, cancellation);
    } else {
      result = self->reader_->get_chunk_reader(self->group_, self->columns_);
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
    if (rows != static_cast<size_t>(self->rows_)) {
      co_return arrow::Status::Invalid("Column row count ", rows, " differs from manifest ", self->rows_);
    }
    co_return std::move(result);
  }

  folly::SemiFuture<arrow::Result<ChunkInfos>> get_chunk_infos_async(
      folly::CancellationToken cancellation) const override {
    return open(shared_from_this(), cancellation)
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
                                                         folly::CancellationToken cancellation) const override {
    return take(shared_from_this(), std::move(offsets), std::move(cancellation)).semi();
  }

  folly::SemiFuture<arrow::Status> prefetch_async(int64_t offset,
                                                  int64_t count,
                                                  folly::CancellationToken cancellation) const override {
    FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
    if (offset < 0 || offset > rows_ || count < 0 || count > rows_ - offset) {
      return folly::makeSemiFuture(arrow::Status::Invalid("Invalid prefetch range"));
    }
    return folly::makeSemiFuture(arrow::Status::OK());
  }

  folly::SemiFuture<arrow::Status> prefetch_async(int64_t index, folly::CancellationToken cancellation) const override {
    FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
    if (index < 0) {
      return folly::makeSemiFuture(arrow::Status::Invalid("Negative chunk index"));
    }
    return folly::makeSemiFuture(arrow::Status::OK());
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
    auto opened = co_await open(self, cancellation);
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
                                                          folly::CancellationToken cancellation) {
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column take canceled");
    }
    if (offsets.empty()) {
      co_return TakeBatch{};
    }
    for (const auto offset : offsets) {
      if (offset < 0 || offset >= self->rows_) {
        co_return arrow::Status::Invalid("Row offset out of range: ", offset);
      }
    }
    auto opened = co_await open(self, cancellation);
    if (!opened.ok()) {
      co_return opened.status();
    }
    auto& reader = **opened;
    auto located = reader.get_chunk_indices(offsets);
    if (!located.ok()) {
      co_return located.status();
    }
    const auto& indices = *located;
    // Only index chunks touched by this take, in the order returned by the reader.
    std::map<int64_t, int64_t> batch_by_end;
    TakeBatch output;
    // Bound transient work; the resulting Arrow arrays belong to the caller.
    // Keep first-touch ordering so the row references remain valid.
    output.batches.reserve(indices.size());
    std::vector<int64_t> window;
    for (size_t next = 0; next < indices.size();) {
      uint64_t remaining = self->window_bytes_;
      window.clear();
      do {
        const auto info = reader.get_chunk_info(indices[next]);
        if (!info.ok()) {
          co_return info.status();
        }
        const auto bytes =
            info->memory_size_available && info->avg_memory_size > 0 ? info->avg_memory_size : self->window_bytes_;
        if (!window.empty() && bytes > remaining) {
          break;
        }
        batch_by_end.emplace(info->global_row_end, next);
        window.push_back(indices[next++]);
        remaining -= std::min(remaining, bytes);
      } while (remaining > 0 && next < indices.size());
      auto read = co_await self->read_chunks(reader, window, cancellation);
      if (!read.ok()) {
        co_return read.status();
      }
      std::move(read->begin(), read->end(), std::back_inserter(output.batches));
    }
    output.rows.reserve(offsets.size());
    for (const auto offset : offsets) {
      const auto [end, batch] = *batch_by_end.upper_bound(offset);
      const auto first = end - output.batches[batch]->num_rows();
      output.rows.push_back({batch, offset - first});
    }
    co_return output;
  }

  const std::shared_ptr<Reader> reader_;
  const int64_t group_;
  const std::shared_ptr<std::vector<std::string>> columns_;
  const int64_t rows_;
  const bool async_read_;
  const uint64_t window_bytes_;
};

}  // namespace column_loader

folly::SemiFuture<arrow::Result<std::shared_ptr<const ColumnAccessor>>> ColumnAccessor::create_async(
    std::shared_ptr<Reader> reader,
    int64_t group,
    std::string name,
    int64_t rows,
    bool async_read,
    uint64_t window_bytes,
    bool lazy,
    folly::CancellationToken cancellation) {
  using Result = arrow::Result<std::shared_ptr<const ColumnAccessor>>;
  auto accessor = std::make_shared<column_loader::RawColumnAccessor>(std::move(reader), group, std::move(name), rows,
                                                                     async_read, window_bytes);
  if (lazy) {
    return folly::makeSemiFuture(Result(std::move(accessor)));
  }
  // Eager loads populate the shared Reader's footer cache and release the temporary ChunkReader.
  auto opened = column_loader::RawColumnAccessor::open(accessor, std::move(cancellation));
  return std::move(opened).semi().deferValue([accessor = std::move(accessor)](auto&& result) -> Result {
    ARROW_RETURN_NOT_OK(result.status());
    return accessor;
  });
}

}  // namespace milvus_storage::api
