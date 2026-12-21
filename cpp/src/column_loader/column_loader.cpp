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

#include "milvus-storage/column_loader.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>

#include <arrow/util/key_value_metadata.h>
#include <folly/coro/Mutex.h>
#include <folly/coro/Task.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"

namespace milvus_storage::api {

std::shared_ptr<BatchPin> get_batch_pin(const arrow::RecordBatch&) {
  // The uncached reader returns independently owned Arrow buffers.
  return nullptr;
}

namespace {

using ChunkInfos = std::shared_ptr<const std::vector<ChunkInfo>>;
using Batch = std::shared_ptr<arrow::RecordBatch>;

// A projection owns only file metadata. Never retain the batches read by a query.
struct Projection {
  std::unique_ptr<ChunkReader> reader;
  std::vector<ChunkInfo> chunks;

  int64_t locate(int64_t offset) const {
    auto it = std::upper_bound(chunks.begin(), chunks.end(), static_cast<size_t>(offset),
                               [](size_t row, const ChunkInfo& chunk) { return row < chunk.global_row_end; });
    return std::distance(chunks.begin(), it);
  }

  static int64_t first_row(const ChunkInfo& chunk) {
    return static_cast<int64_t>(chunk.global_row_end - chunk.number_of_rows);
  }

  arrow::Status validate(const Batch& batch, int64_t index) const {
    if (!batch || batch->num_columns() != 1 ||
        batch->num_rows() != static_cast<int64_t>(chunks[index].number_of_rows)) {
      return arrow::Status::Invalid("Unexpected column batch for chunk ", index);
    }
    return arrow::Status::OK();
  }
};

using Opened = std::shared_ptr<const Projection>;

class Accessor final : public ColumnAccessor, public std::enable_shared_from_this<Accessor> {
  public:
  Accessor(std::shared_ptr<Reader> reader,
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

  folly::SemiFuture<arrow::Result<ChunkInfos>> get_chunk_infos_async(
      folly::CancellationToken cancellation) const override {
    return open(shared_from_this(), std::move(cancellation))
        .semi()
        .deferValue([](arrow::Result<Opened>&& result) -> arrow::Result<ChunkInfos> {
          ARROW_ASSIGN_OR_RAISE(auto projection, std::move(result));
          return ChunkInfos(projection, &projection->chunks);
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
  // Keep all inputs alive even when the caller drops the loader and the accessor
  // before starting the returned SemiFuture. A failed open remains retryable.
  using Self = std::shared_ptr<const Accessor>;
  static folly::coro::Task<arrow::Result<Opened>> open(Self self, folly::CancellationToken cancellation) {
    auto lock = co_await self->mutex_.co_scoped_lock();
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column open canceled");
    }
    if (self->opened_) {
      co_return self->opened_;
    }
    // GCC 12 can destroy the result twice when a conditional expression
    // mixes co_await with a synchronous return. Keep the two branches separate.
    arrow::Result<std::unique_ptr<ChunkReader>> result;
    if (self->async_read_) {
      result = co_await self->reader_->get_chunk_reader_async(self->group_, self->columns_, cancellation);
    } else {
      result = self->reader_->get_chunk_reader(self->group_, self->columns_);
    }
    if (!result.ok()) {
      co_return result.status();
    }
    auto projection = std::make_shared<Projection>();
    projection->reader = std::move(result).ValueOrDie();
    const auto count = projection->reader->total_number_of_chunks();
    projection->chunks.reserve(count);
    size_t rows = 0;
    for (size_t i = 0; i < count; ++i) {
      auto info = projection->reader->get_chunk_info(i);
      if (!info.ok()) {
        co_return info.status();
      }
      if (info->global_row_end < rows || info->global_row_end - rows != info->number_of_rows) {
        co_return arrow::Status::Invalid("Discontinuous logical column at chunk ", i);
      }
      rows = info->global_row_end;
      projection->chunks.emplace_back(std::move(info).ValueOrDie());
    }
    if (rows != static_cast<size_t>(self->rows_)) {
      co_return arrow::Status::Invalid("Column row count ", rows, " differs from manifest ", self->rows_);
    }
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column open canceled");
    }
    self->opened_ = projection;
    co_return self->opened_;
  }

  folly::coro::Task<arrow::Result<std::vector<Batch>>> read_chunks(const Projection& projection,
                                                                   const std::vector<int64_t>& indices,
                                                                   const folly::CancellationToken& cancellation) const {
    if (cancellation.isCancellationRequested()) {
      co_return arrow::Status::Cancelled("Column read canceled");
    }
    arrow::Result<std::vector<Batch>> result;
    if (async_read_) {
      result = co_await projection.reader->get_chunks_async(indices, 1, cancellation);
    } else {
      result = projection.reader->get_chunks(indices);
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
      if (auto status = projection.validate((*result)[i], indices[i]); !status.ok()) {
        co_return status;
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
    const auto& projection = **opened;
    const auto index = max_rows ? projection.locate(start) : start;
    if (static_cast<size_t>(index) >= projection.chunks.size()) {
      co_return arrow::Status::Invalid("Chunk index out of range: ", index);
    }
    const auto& info = projection.chunks[index];
    const int64_t first = Projection::first_row(info);
    const int64_t offset = max_rows ? start : first;
    const auto remaining = static_cast<int64_t>(info.global_row_end) - offset;
    const auto length = max_rows ? std::min(*max_rows, remaining) : remaining;
    const std::vector<int64_t> indices{index};
    auto read = co_await self->read_chunks(projection, indices, cancellation);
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
    const auto& projection = **opened;
    // A chunk is read once. The row references preserve input order, duplicates and NULLs.
    std::unordered_map<int64_t, int64_t> positions;
    std::vector<int64_t> indices;
    TakeBatch output;
    output.rows.reserve(offsets.size());
    for (const auto offset : offsets) {
      const auto index = projection.locate(offset);
      const auto [it, inserted] = positions.try_emplace(index, indices.size());
      if (inserted) {
        indices.push_back(index);
      }
      output.rows.push_back({it->second, offset - Projection::first_row(projection.chunks[index])});
    }
    // Bound transient work; the resulting Arrow arrays belong to the caller.
    // Keep first-touch ordering so the row references remain valid.
    output.batches.reserve(indices.size());
    std::vector<int64_t> window;
    for (size_t next = 0; next < indices.size();) {
      uint64_t remaining = self->window_bytes_;
      window.clear();
      do {
        const auto& info = projection.chunks[indices[next]];
        const auto bytes =
            info.memory_size_available && info.avg_memory_size > 0 ? info.avg_memory_size : self->window_bytes_;
        if (!window.empty() && bytes > remaining) {
          break;
        }
        window.push_back(indices[next++]);
        remaining -= std::min(remaining, bytes);
      } while (remaining > 0 && next < indices.size());
      auto read = co_await self->read_chunks(projection, window, cancellation);
      if (!read.ok()) {
        co_return read.status();
      }
      std::move(read->begin(), read->end(), std::back_inserter(output.batches));
    }
    co_return output;
  }

  const std::shared_ptr<Reader> reader_;
  const int64_t group_;
  const std::shared_ptr<std::vector<std::string>> columns_;
  const int64_t rows_;
  const bool async_read_;
  const uint64_t window_bytes_;
  mutable folly::coro::Mutex mutex_;
  mutable Opened opened_;
};

using GroupMap = std::unordered_map<std::string_view, size_t>;

arrow::Result<GroupMap> index_groups(const ColumnGroups& groups) {
  GroupMap index;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!groups[i]) {
      return arrow::Status::Invalid("Missing column group at index ", i);
    }
    for (const auto& name : groups[i]->columns) {
      if (!index.emplace(name, i).second) {
        return arrow::Status::Invalid("Ambiguous manifest column ", name);
      }
    }
  }
  return index;
}

struct Selection {
  int64_t id;
  int64_t group;
  int64_t rows;
  bool lazy;
};

class Loader final : public ColumnLoader {
  public:
  Loader(std::shared_ptr<const Manifest> manifest,
         std::shared_ptr<arrow::Schema> schema,
         std::shared_ptr<const Properties> properties)
      : manifest_(std::move(manifest)), schema_(std::move(schema)), properties_(std::move(properties)) {}

  arrow::Result<ColumnDiff> diff(const std::shared_ptr<const Manifest>& previous) const override {
    if (!manifest_) {
      return arrow::Status::Invalid("Missing target manifest");
    }
    const ColumnGroups empty;
    const auto& before = previous ? previous->columnGroups() : empty;
    const auto& after = manifest_->columnGroups();
    ARROW_ASSIGN_OR_RAISE(auto old, index_groups(before));
    ARROW_ASSIGN_OR_RAISE(auto current, index_groups(after));
    ColumnDiff changes;
    for (const auto& group : after) {
      for (const auto& name : group->columns) {
        const auto it = old.find(name);
        if (it == old.end()) {
          changes.added.emplace_back(name);
          continue;
        }
        const auto& files = before[it->second]->files;
        if (!std::equal(files.begin(), files.end(), group->files.begin(), group->files.end(),
                        [](const ColumnGroupFile& a, const ColumnGroupFile& b) {
                          return a.path == b.path && a.start_index == b.start_index && a.end_index == b.end_index;
                        })) {
          changes.replaced.emplace_back(name);
        }
      }
    }
    for (const auto& group : before) {
      for (const auto& name : group->columns) {
        if (!current.contains(name)) {
          changes.removed.emplace_back(name);
        }
      }
    }
    return changes;
  }

  arrow::Result<milvus::cachinglayer::LoadingResourceUsage> estimate(
      const std::vector<std::string>& needed_columns) const override {
    ARROW_ASSIGN_OR_RAISE(auto fields, select(needed_columns));
    milvus::cachinglayer::LoadingResourceUsage usage{};
    std::unordered_set<std::string_view> counted;
    for (const auto& field : fields) {
      if (field.lazy) {
        continue;
      }
      // Only opened metadata is resident. Query payloads, including vector
      // buffers, belong to their individual reads in the uncached path.
      for (const auto& file : manifest_->columnGroups()[field.group]->files) {
        if (!counted.emplace(file.path).second) {
          continue;
        }
        auto bytes = file.Get<int64_t>(kPropertyFooterSize);
        if (bytes <= 0) {
          bytes = file.Get<int64_t>(kPropertyFileSize);
        }
        if (bytes <= 0) {
          return arrow::Status::Invalid("Missing footer and file size for ", file.path);
        }
        if (bytes > std::numeric_limits<int64_t>::max() - usage.resident.memory_bytes) {
          return arrow::Status::CapacityError("Projected metadata size exceeds int64");
        }
        usage.resident.memory_bytes += bytes;
      }
    }
    return usage;
  }

  arrow::Result<LoadedColumns> load(const std::vector<std::string>& needed_columns) const override {
    return load_async(needed_columns, {}).get();
  }

  folly::SemiFuture<arrow::Result<LoadedColumns>> load_async(std::vector<std::string> needed_columns,
                                                             folly::CancellationToken cancellation) const override {
    return folly::makeSemiFuture().deferValue(
        [loader = *this, names = std::move(needed_columns),
         cancellation](folly::Unit) mutable -> folly::SemiFuture<arrow::Result<LoadedColumns>> {
          FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
          FOLLY_ARROW_ASSIGN_OR_RAISE(auto fields, loader.select(names));
          if (fields.empty()) {
            return folly::makeSemiFuture(arrow::Result<LoadedColumns>(LoadedColumns{}));
          }
          FOLLY_ARROW_ASSIGN_OR_RAISE(auto async_read,
                                      GetValue<bool>(loader.properties_, PROPERTY_LOADER_ASYNC_READ_ENABLED));
          FOLLY_ARROW_ASSIGN_OR_RAISE(auto window,
                                      GetValue<uint64_t>(loader.properties_, PROPERTY_LOADER_READ_WINDOW_SIZE));
          if (window == 0) {
            return folly::makeSemiFuture(arrow::Result<LoadedColumns>(arrow::Status::Invalid("Empty read window")));
          }
          auto groups = std::make_shared<ColumnGroups>(loader.manifest_->columnGroups());
          const auto projection = std::make_shared<std::vector<std::string>>(std::move(names));
          std::shared_ptr<Reader> reader = Reader::create(groups, loader.schema_, projection, loader.properties_);
          LoadedColumns columns;
          std::vector<folly::SemiFuture<arrow::Result<ChunkInfos>>> opens;
          for (size_t i = 0; i < fields.size(); ++i) {
            const auto& field = fields[i];
            const auto& name = (*projection)[i];
            auto accessor = std::make_shared<Accessor>(reader, field.group, name, field.rows, async_read, window);
            if (!field.lazy) {
              opens.emplace_back(accessor->get_chunk_infos_async(cancellation));
            }
            columns.emplace(field.id, LoadedColumn{reader, name, field.rows, false, std::move(accessor)});
          }
          return folly::collectAll(std::move(opens))
              .deferValue(
                  [columns = std::move(columns), cancellation](auto&& results) mutable -> arrow::Result<LoadedColumns> {
                    auto canceled = arrow::Status::OK();
                    for (auto& result : results) {
                      const auto& status = result.value().status();
                      if (status.IsCancelled()) {
                        canceled = status;
                      } else if (!status.ok()) {
                        return status;
                      }
                    }
                    ARROW_RETURN_NOT_OK(canceled);
                    ARROW_RETURN_IF_CANCELLED(cancellation);
                    return std::move(columns);
                  });
        });
  }

  private:
  arrow::Result<std::vector<Selection>> select(const std::vector<std::string>& names) const {
    std::vector<Selection> fields;
    if (names.empty()) {
      return fields;
    }
    if (!manifest_ || !schema_ || !properties_) {
      return arrow::Status::Invalid("Column load requires manifest, schema and properties");
    }
    const auto& groups = manifest_->columnGroups();
    ARROW_ASSIGN_OR_RAISE(auto index, index_groups(groups));
    ARROW_ASSIGN_OR_RAISE(auto lazy, GetValue<bool>(properties_, PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED));
    std::unordered_set<int64_t> ids;
    fields.reserve(names.size());
    for (const auto& name : names) {
      const auto field = schema_->GetFieldByName(name);
      if (!field) {
        return arrow::Status::Invalid("Unknown or ambiguous logical column ", name);
      }
      const auto& meta = field->metadata();
      auto value = [&](const std::string& key, const std::string& fallback) -> arrow::Result<std::string> {
        return meta && meta->Contains(key) ? meta->Get(key) : arrow::Result<std::string>(fallback);
      };
      auto flag = [&](const char* key, bool fallback) -> arrow::Result<bool> {
        if (!meta || !meta->Contains(key)) {
          return fallback;
        }
        ARROW_ASSIGN_OR_RAISE(auto str, meta->Get(key));
        const auto [ok, enabled] = convert::convertFunc<bool>(str);
        if (!ok) {
          return arrow::Status::Invalid("Invalid ", key, " for column ", name);
        }
        return enabled;
      };
      ARROW_ASSIGN_OR_RAISE(auto id_text, value(ARROW_FIELD_ID_KEY, name));
      const auto [valid, id] = convert::convertFunc<int64_t>(id_text);
      if (!valid || id < 0 || !ids.emplace(id).second) {
        return arrow::Status::Invalid("Invalid or duplicate field id ", id_text);
      }
      const auto it = index.find(name);
      if (it == index.end()) {
        return arrow::Status::Invalid("Missing physical column ", name);
      }
      int64_t rows = 0;
      for (const auto& file : groups[it->second]->files) {
        if (file.start_index < 0 || file.end_index <= file.start_index ||
            file.end_index - file.start_index > std::numeric_limits<int64_t>::max() - rows) {
          return arrow::Status::Invalid("Invalid row range in ", file.path);
        }
        rows += file.end_index - file.start_index;
      }

      ARROW_ASSIGN_OR_RAISE(auto vector, flag("is_vector", false));
      ARROW_ASSIGN_OR_RAISE(auto has_index, flag("has_index", false));
      ARROW_ASSIGN_OR_RAISE(auto preload, flag("preload", true));
      ARROW_ASSIGN_OR_RAISE(auto allow_lazy, flag("allow_lazy", true));
      const char* warmup_key = !vector     ? PROPERTY_LOADER_WARMUP_SCALAR_FIELD
                               : has_index ? PROPERTY_LOADER_WARMUP_VECTOR_FIELD
                                           : PROPERTY_LOADER_WARMUP_VECTOR_INDEX;
      if (properties_->contains(PROPERTY_LOADER_WARMUP) && !properties_->contains(warmup_key)) {
        warmup_key = PROPERTY_LOADER_WARMUP;
      }
      ARROW_ASSIGN_OR_RAISE(auto default_warmup, GetValue<std::string>(properties_, warmup_key));
      ARROW_ASSIGN_OR_RAISE(auto warmup, value("warmup", default_warmup));
      if (warmup != "disable" && warmup != "sync" && warmup != "async") {
        return arrow::Status::Invalid("Invalid warmup for column ", name);
      }
      // Keep the field contract valid even before local cell materialization
      // is enabled. The uncached reader never advertises an mmap allocation.
      ARROW_RETURN_NOT_OK(flag("mmap", false).status());
      const bool defer = lazy && allow_lazy && (!preload || warmup == "disable");
      fields.push_back({id, static_cast<int64_t>(it->second), rows, defer});
    }
    return fields;
  }

  const std::shared_ptr<const Manifest> manifest_;
  const std::shared_ptr<arrow::Schema> schema_;
  const std::shared_ptr<const Properties> properties_;
};

}  // namespace

std::unique_ptr<ColumnLoader> ColumnLoader::create(const std::shared_ptr<const Manifest>& manifest,
                                                   const std::shared_ptr<arrow::Schema>& schema,
                                                   std::shared_ptr<const Properties> properties) {
  return std::make_unique<Loader>(manifest, schema, std::move(properties));
}

}  // namespace milvus_storage::api
