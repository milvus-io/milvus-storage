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

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cachinglayer/LoadingOverhead.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/reader.h"

namespace milvus_storage::api {

// All offsets are absolute segment rows. Even a zero-hit predicate advances
// next_row_offset. Only EOF has a null batch.
struct ScanBatch {
  int64_t row_offset;
  int64_t next_row_offset;
  std::shared_ptr<arrow::RecordBatch> batch;
};

struct TakeBatch {
  struct RowReference {
    int64_t batch_index;
    int64_t row_index;
  };

  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  // One entry per input position, including duplicate offsets and null values.
  std::vector<RowReference> rows;
};

class BatchPin;
// Independent Arrow buffers have no source cell to pin.
[[nodiscard]] std::shared_ptr<BatchPin> get_batch_pin(const arrow::RecordBatch& batch);

// A single logical field bound to an immutable manifest revision. Returned
// batches have one column. Schedule the SemiFuture on the caller's executor.
class ColumnAccessor {
  public:
  virtual ~ColumnAccessor() = default;

  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<std::shared_ptr<const std::vector<ChunkInfo>>>>
  get_chunk_infos_async(folly::CancellationToken cancellation = {}) const = 0;

  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<ScanBatch>> scan_async(
      int64_t row_offset,
      int64_t max_rows,
      std::string predicate = {},
      folly::CancellationToken cancellation = {}) const = 0;

  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<ScanBatch>> scan_async(
      int64_t chunk_index, std::string predicate = {}, folly::CancellationToken cancellation = {}) const = 0;

  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<TakeBatch>> take_async(
      std::vector<int64_t> offsets, folly::CancellationToken cancellation = {}) const = 0;

  // Hints perform no data I/O in the uncached implementation.
  [[nodiscard]] virtual folly::SemiFuture<arrow::Status> prefetch_async(
      int64_t row_offset, int64_t num_rows, folly::CancellationToken cancellation = {}) const = 0;
  [[nodiscard]] virtual folly::SemiFuture<arrow::Status> prefetch_async(
      int64_t chunk_index, folly::CancellationToken cancellation = {}) const = 0;
};

struct LoadedColumn {
  std::shared_ptr<Reader> reader;
  std::string column_name;  // Physical column for multi-field Reader::take.
  int64_t num_rows;
  bool use_mmap;
  std::shared_ptr<const ColumnAccessor> accessor;
};

using LoadedColumns = std::unordered_map<int64_t, LoadedColumn>;

// Physical column names only. Selection, index decisions and defaults belong to the caller.
struct ColumnDiff {
  std::vector<std::string> added;
  std::vector<std::string> replaced;
  std::vector<std::string> removed;
};

class ColumnLoader {
  public:
  // Arrow field names must match manifest column names. PARQUET:field_id
  // (or a numeric name) identifies the result. The caller keeps the manifest immutable.
  static std::unique_ptr<ColumnLoader> create(const std::shared_ptr<const Manifest>& manifest,
                                              const std::shared_ptr<arrow::Schema>& schema,
                                              std::shared_ptr<const Properties> properties);
  virtual ~ColumnLoader() = default;

  [[nodiscard]] virtual arrow::Result<ColumnDiff> diff(const std::shared_ptr<const Manifest>& previous) const = 0;

  // Both calls use the same logical selection. Empty means no columns.
  [[nodiscard]] virtual arrow::Result<milvus::cachinglayer::LoadingResourceUsage> estimate(
      const std::vector<std::string>& needed_columns) const = 0;

  [[nodiscard]] virtual arrow::Result<LoadedColumns> load(const std::vector<std::string>& needed_columns) const = 0;
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<LoadedColumns>> load_async(
      std::vector<std::string> needed_columns, folly::CancellationToken cancellation = {}) const = 0;
};

}  // namespace milvus_storage::api
