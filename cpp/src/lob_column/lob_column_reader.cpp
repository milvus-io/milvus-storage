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

#include "milvus-storage/lob_column/lob_column_reader.h"

#include <arrow/array/array_binary.h>
#include <arrow/array/builder_binary.h>
#include <arrow/table.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <folly/futures/Future.h>
#include <folly/Synchronized.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"

namespace milvus_storage::lob_column {

namespace {

using Offsets = std::vector<std::pair<size_t, int32_t>>;  // (output position, file row)
using FileGroups = std::map<std::string, Offsets>;

// Validate all references before opening any file. Inline values borrow the
// input until copied by the caller. External references fill their slots later.
arrow::Result<std::string_view> GroupReference(const EncodedRef& ref, size_t position, FileGroups& files) {
  if (!ref.data && !ref.size) {
    return std::string_view{};
  }
  if (!ref.data || !ref.size) {
    return arrow::Status::Invalid("invalid encoded reference at index ", position);
  }
  if (IsInlineData(ref.data)) {
    return std::string_view(reinterpret_cast<const char*>(ref.data + 1), ref.size - 1);
  }
  if (!IsLOBReference(ref.data) || ref.size != LOB_REFERENCE_SIZE) {
    return arrow::Status::Invalid("invalid LOB reference flag or size at index ", position);
  }
  auto [file_id, offset] = DecodeLOBReference(ref.data);
  if (offset < 0) {
    return arrow::Status::Invalid("negative LOB row offset at index ", position);
  }
  files[file_id].emplace_back(position, offset);
  return std::string_view{};
}

// Vortex requires sorted unique indices. Keep the original positions for
// scattering the returned rows, including duplicates, on both read paths.
struct FileTask {
  std::shared_ptr<vortex::VortexFormatReader> reader;
  std::vector<int64_t> rows;
  std::vector<std::vector<size_t>> positions;

  FileTask(std::shared_ptr<vortex::VortexFormatReader> reader, Offsets& offsets) : reader(std::move(reader)) {
    std::sort(offsets.begin(), offsets.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    for (const auto& [position, offset] : offsets) {
      if (rows.empty() || rows.back() != offset) {
        rows.push_back(offset);
        positions.emplace_back();
      }
      positions.back().push_back(position);
    }
  }

  template <typename Store>
  arrow::Status Scatter(const std::shared_ptr<arrow::Table>& table, Store store) const {
    if (!table || table->num_columns() != 1 || table->num_rows() != static_cast<int64_t>(positions.size())) {
      return MakeExtendError(ExtendStatusCode::PackedUnexpected, "LOB take returned an unexpected shape");
    }
    size_t row = 0;
    for (const auto& chunk : table->column(0)->chunks()) {
      const auto type_id = chunk->type_id();
      const bool byte_view = type_id == arrow::Type::STRING_VIEW || type_id == arrow::Type::BINARY_VIEW;
      if (!byte_view && type_id != arrow::Type::STRING && type_id != arrow::Type::BINARY) {
        return MakeExtendError(ExtendStatusCode::PackedUnexpected, "LOB take returned an unexpected type");
      }
      const auto* byte_views = byte_view ? static_cast<const arrow::BinaryViewArray*>(chunk.get()) : nullptr;
      const auto* binary = byte_view ? nullptr : static_cast<const arrow::BinaryArray*>(chunk.get());
      for (int64_t k = 0; k < chunk->length(); ++k) {
        if (chunk->IsNull(k)) {
          return MakeExtendError(ExtendStatusCode::PackedUnexpected, "LOB take returned an unexpected null");
        }
        const auto value = byte_views ? byte_views->GetView(k) : binary->GetView(k);
        for (const auto position : positions[row++]) {
          store(position, value);
        }
      }
    }
    return arrow::Status::OK();
  }
};

std::vector<uint8_t> CopyToBytes(std::string_view view) {
  if (view.empty()) {
    return {};
  }
  const auto* ptr = reinterpret_cast<const uint8_t*>(view.data());
  return std::vector<uint8_t>(ptr, ptr + view.size());
}

}  // namespace

// implementation of LobColumnReader using Vortex format
class LobColumnReaderImpl : public LobColumnReader {
  using BatchResult = arrow::Result<std::vector<std::string>>;
  using TableResult = arrow::Result<std::shared_ptr<arrow::Table>>;

  using ReaderCache =
      folly::Synchronized<std::unordered_map<std::string, std::shared_ptr<vortex::VortexFormatReader>>, std::mutex>;

  public:
  LobColumnReaderImpl(std::shared_ptr<arrow::fs::FileSystem> fs, const LobColumnConfig& config)
      : fs_(std::move(fs)), config_(config), reader_cache_(std::make_shared<ReaderCache>()) {}

  ~LobColumnReaderImpl() override = default;

  arrow::Result<std::vector<uint8_t>> ReadData(const uint8_t* encoded_ref, size_t ref_size) override {
    if (ref_size == 0 || encoded_ref == nullptr) {
      return arrow::Status::Invalid("invalid encoded reference");
    }
    if (IsInlineData(encoded_ref)) {
      ARROW_RETURN_NOT_OK(GetReadCache().status());
      return std::vector<uint8_t>(encoded_ref + 1, encoded_ref + ref_size);
    }
    ARROW_ASSIGN_OR_RAISE(auto results, ReadBatchData({{encoded_ref, ref_size}}));
    return std::move(results.front());
  }

  arrow::Result<std::vector<std::vector<uint8_t>>> ReadBatchData(const std::vector<EncodedRef>& encoded_refs) override {
    ARROW_ASSIGN_OR_RAISE(auto cache, GetReadCache());
    std::vector<std::vector<uint8_t>> results(encoded_refs.size());
    FileGroups files;
    for (size_t i = 0; i < encoded_refs.size(); ++i) {
      ARROW_ASSIGN_OR_RAISE(auto value, GroupReference(encoded_refs[i], i, files));
      results[i] = CopyToBytes(value);
    }
    for (auto& [file_id, offsets] : files) {
      ARROW_RETURN_NOT_OK(ReadFile(cache, file_id, offsets, results));
    }
    return results;
  }

  folly::SemiFuture<BatchResult> ReadBatchAsync(const std::vector<EncodedRef>& encoded_refs) override {
    return ReadBatchAsyncImpl<std::vector<std::string>>(encoded_refs);
  }

  folly::SemiFuture<arrow::Result<LobBatchViews>> ReadBatchViewsAsync(
      const std::vector<EncodedRef>& encoded_refs) override {
    return ReadBatchAsyncImpl<LobBatchViews>(encoded_refs);
  }

  arrow::Result<std::shared_ptr<arrow::BinaryArray>> ReadArrowArray(
      const std::shared_ptr<arrow::BinaryArray>& encoded_refs) override {
    ARROW_ASSIGN_OR_RAISE(auto cache, GetReadCache());

    if (!encoded_refs) {
      return arrow::Status::Invalid("LOB references array is null");
    }
    const int64_t n = encoded_refs->length();
    std::vector<std::string_view> views(n);
    FileGroups files;
    size_t total_bytes = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (encoded_refs->IsNull(i)) {
        continue;
      }
      int32_t length;
      const uint8_t* raw = encoded_refs->GetValue(i, &length);
      if (length <= 0 || !raw) {
        return arrow::Status::Invalid("empty LOB reference at index ", i);
      }
      ARROW_ASSIGN_OR_RAISE(views[i], GroupReference({raw, static_cast<size_t>(length)}, i, files));
      total_bytes += views[i].size();
    }

    // Vortex tables must stay alive until the builder copies their data.
    std::vector<std::shared_ptr<arrow::Table>> keep_alive;
    for (auto& [file_id, offsets] : files) {
      ARROW_ASSIGN_OR_RAISE(auto reader, GetOrOpenReader(fs_, config_, cache, file_id));
      FileTask task(std::move(reader), offsets);
      ARROW_ASSIGN_OR_RAISE(auto table, task.reader->take(task.rows));
      ARROW_RETURN_NOT_OK(task.Scatter(table, [&](size_t position, std::string_view value) {
        views[position] = value;
        total_bytes += value.size();
      }));
      keep_alive.push_back(std::move(table));
    }

    // single copy: views → BinaryBuilder
    arrow::BinaryBuilder builder;
    ARROW_RETURN_NOT_OK(builder.Reserve(n));
    ARROW_RETURN_NOT_OK(builder.ReserveData(static_cast<int64_t>(total_bytes)));

    for (int64_t i = 0; i < n; i++) {
      if (encoded_refs->IsNull(i)) {
        ARROW_RETURN_NOT_OK(builder.AppendNull());
      } else {
        ARROW_RETURN_NOT_OK(builder.Append(views[i]));
      }
    }

    std::shared_ptr<arrow::BinaryArray> result;
    ARROW_RETURN_NOT_OK(builder.Finish(&result));
    return result;
  }

  arrow::Result<std::vector<std::vector<uint8_t>>> TakeData(const std::string& file_id_str,
                                                            const std::vector<int32_t>& row_offsets) override {
    ARROW_ASSIGN_OR_RAISE(auto cache, GetReadCache());

    if (row_offsets.empty()) {
      return arrow::Status::Invalid("LOB row offsets must not be empty");
    }
    Offsets offsets;
    offsets.reserve(row_offsets.size());
    for (size_t i = 0; i < row_offsets.size(); ++i) {
      if (row_offsets[i] < 0) {
        return arrow::Status::Invalid("negative LOB row offset at index ", i);
      }
      offsets.emplace_back(i, row_offsets[i]);
    }
    std::vector<std::vector<uint8_t>> results(row_offsets.size());
    ARROW_RETURN_NOT_OK(ReadFile(cache, file_id_str, offsets, results));
    return results;
  }

  arrow::Status Close() override {
    std::shared_ptr<ReaderCache> retired;
    {
      std::lock_guard lock(state_mutex_);
      retired = std::move(reader_cache_);
    }
    // Reclaim resources outside the lock. Requests retain their own references.
    return arrow::Status::OK();
  }

  bool IsClosed() const override {
    std::lock_guard lock(state_mutex_);
    return !reader_cache_;
  }

  void ClearCache() override {
    std::shared_ptr<ReaderCache> retired;
    {
      std::lock_guard lock(state_mutex_);
      if (!reader_cache_)
        return;
      auto fresh = std::make_shared<ReaderCache>();
      retired = std::exchange(reader_cache_, std::move(fresh));
    }
  }

  private:
  arrow::Status ReadFile(const std::shared_ptr<ReaderCache>& cache,
                         const std::string& file_id,
                         Offsets& offsets,
                         std::vector<std::vector<uint8_t>>& results) {
    ARROW_ASSIGN_OR_RAISE(auto reader, GetOrOpenReader(fs_, config_, cache, file_id));
    FileTask task(std::move(reader), offsets);
    ARROW_ASSIGN_OR_RAISE(auto table, task.reader->take(task.rows));
    return task.Scatter(table,
                        [&](size_t position, std::string_view value) { results[position] = CopyToBytes(value); });
  }

  template <typename Batch>
  folly::SemiFuture<arrow::Result<Batch>> ReadBatchAsyncImpl(const std::vector<EncodedRef>& encoded_refs) {
    FOLLY_ARROW_ASSIGN_OR_RAISE(auto cache, GetReadCache());
    std::vector<std::string> results(encoded_refs.size());
    FileGroups files;
    // Copy inline bytes and decode file references before returning. No caller
    // buffers are retained by the deferred work.
    for (size_t i = 0; i < encoded_refs.size(); ++i) {
      FOLLY_ARROW_ASSIGN_OR_RAISE(auto value, GroupReference(encoded_refs[i], i, files));
      if (!value.empty()) {
        results[i].assign(value);
      }
    }
    Batch batch = [&]() -> Batch {
      if constexpr (std::is_same_v<Batch, LobBatchViews>) {
        return LobBatchViews::FromStrings(std::move(results));
      } else {
        return std::move(results);
      }
    }();
    // The caller selects the executor with via(). Even cold opens run there,
    // not on the thread constructing this future or a storage-owned C++ pool.
    return folly::makeSemiFuture().deferValue([fs = fs_, config = config_, cache = std::move(cache),
                                               files = std::move(files),
                                               batch = std::move(batch)](folly::Unit) mutable {
      return ReadBatchFilesAsync(fs, config, cache, std::move(files), std::move(batch));
    });
  }

  template <typename Batch>
  static folly::SemiFuture<arrow::Result<Batch>> ReadBatchFilesAsync(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                                                     const LobColumnConfig& config,
                                                                     const std::shared_ptr<ReaderCache>& cache,
                                                                     FileGroups files,
                                                                     Batch results) {
    if (files.empty()) {
      return folly::makeSemiFuture(arrow::Result<Batch>(std::move(results)));
    }
    std::vector<FileTask> tasks;
    tasks.reserve(files.size());
    // Open all requested files before any scans are submitted, reusing the same
    // cache as synchronous reads. A failed open cannot abandon a running scan.
    for (auto& [file_id, offsets] : files) {
      FOLLY_ARROW_ASSIGN_OR_RAISE(auto reader, GetOrOpenReader(fs, config, cache, file_id));
      tasks.emplace_back(std::move(reader), offsets);
    }

    std::vector<folly::SemiFuture<TableResult>> futures;
    futures.reserve(tasks.size());
    for (auto& task : tasks) {
      // Defer submission itself: exceptions become failed futures and all
      // siblings still participate in collectAll. Retain each file reader
      // through completion of its native scan.
      futures.push_back(
          folly::makeSemiFuture().deferValue([reader = task.reader, rows = std::move(task.rows)](folly::Unit) {
            return reader->take_async(rows).deferValue([reader](TableResult result) {
              (void)reader;  // Lifetime-only capture.
              return result;
            });
          }));
    }
    return folly::collectAll(std::move(futures))
        .deferValue(
            [results = std::move(results), tasks = std::move(tasks)](auto&& completed) mutable -> arrow::Result<Batch> {
              // collectAll completes every scan before propagating any Arrow error
              // or backend exception. Result assembly runs on the caller executor.
              for (size_t i = 0; i < tasks.size(); ++i) {
                ARROW_ASSIGN_OR_RAISE(auto table, std::move(completed[i]).value());
                ARROW_RETURN_NOT_OK(tasks[i].Scatter(table, [&](size_t position, std::string_view value) {
                  if constexpr (std::is_same_v<Batch, LobBatchViews>) {
                    results.values[position] = value;
                  } else {
                    results[position].assign(value);
                  }
                }));
                if constexpr (std::is_same_v<Batch, LobBatchViews>) {
                  results.owners.push_back(std::move(table));
                }
              }
              return std::move(results);
            });
  }

  static arrow::Result<std::shared_ptr<vortex::VortexFormatReader>> GetOrOpenReader(
      const std::shared_ptr<arrow::fs::FileSystem>& fs,
      const LobColumnConfig& config,
      const std::shared_ptr<ReaderCache>& cache,
      const std::string& file_id) {
    {
      auto locked = cache->lock();
      auto it = locked->find(file_id);
      if (it != locked->end())
        return it->second;
    }
    // Only cache access is locked. Concurrent misses may open duplicate files;
    // publication below reuses the winner, without holding a lock across I/O.
    // Older C writers stored binary LOBs as text_data. Read the sole physical
    // column in Vortex's native view format without projecting a name up front.
    auto reader = std::make_shared<vortex::VortexFormatReader>(
        fs, nullptr, BuildLOBFilePath(config.lob_base_path, file_id), config.properties, std::vector<std::string>{},
        /*file_size=*/0, /*footer_size=*/0, config.key_retriever);
    ARROW_RETURN_NOT_OK(reader->open());
    const auto schema = reader->get_schema();
    if (!schema || schema->num_fields() != 1) {
      return arrow::Status::Invalid("expected a single LOB column in ", file_id);
    }
    const auto& field = schema->field(0);
    const auto type = field->type()->id();
    const bool text = field->name() == "text_data" && (type == arrow::Type::STRING_VIEW || type == arrow::Type::STRING);
    const bool binary = config.data_type == LobDataType::kBinary && field->name() == "binary_data" &&
                        (type == arrow::Type::BINARY_VIEW || type == arrow::Type::BINARY);
    if (!text && !binary) {
      return arrow::Status::Invalid("unexpected LOB column in ", file_id, ": ", field->ToString());
    }
    {
      auto locked = cache->lock();
      return locked->emplace(file_id, reader).first->second;
    }
  }

  arrow::Result<std::shared_ptr<ReaderCache>> GetReadCache() const {
    std::lock_guard lock(state_mutex_);
    if (!reader_cache_)
      return arrow::Status::Invalid("reader is closed");
    return reader_cache_;
  }

  const std::shared_ptr<arrow::fs::FileSystem> fs_;
  const LobColumnConfig config_;
  mutable std::mutex state_mutex_;
  // Each request retains this cache snapshot. ClearCache swaps in an empty map;
  // old in-flight opens can only populate the retired map. nullptr means closed.
  std::shared_ptr<ReaderCache> reader_cache_;
};

// factory function to create LobColumnReader
arrow::Result<std::unique_ptr<LobColumnReader>> CreateLobColumnReader(std::shared_ptr<arrow::fs::FileSystem> fs,
                                                                      const LobColumnConfig& config) {
  if (!fs || config.lob_base_path.empty()) {
    return arrow::Status::Invalid("LOB reader requires a filesystem and a non-empty lob_base_path");
  }
  auto normalized = config;
  if (!normalized.properties) {
    normalized.properties = std::make_shared<const api::Properties>();
  }
  return std::make_unique<LobColumnReaderImpl>(std::move(fs), normalized);
}

}  // namespace milvus_storage::lob_column
