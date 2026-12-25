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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "milvus-storage/properties.h"
#include "milvus-storage/reader.h"

namespace milvus_storage::api {

struct ColumnLoadInfo {
  // Logical column identity.
  int64_t field_id;

  // Physical column in the target manifest.
  std::string column_name;
  int64_t column_group_index;
  int64_t num_rows;

  // Loading policy resolved from field metadata and loader defaults.
  bool lazy_load;
};

// Offsets are absolute segment rows. Resume at next_row_offset even when a
// scan ends at a chunk boundary before reaching max_rows. At EOF the offsets
// are equal and batch is null.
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
// The uncached accessor returns independently owned Arrow buffers, so this returns nullptr.
[[nodiscard]] std::shared_ptr<BatchPin> get_batch_pin(const arrow::RecordBatch& batch);

// A single logical field bound to an immutable manifest revision. Returned
// batches have one column. Schedule the SemiFuture on the caller's executor.
class ColumnAccessor {
  public:
  using GroupAccessors = std::vector<std::shared_ptr<const ColumnAccessor>>;

  // Create one accessor per column in input order. Columns must belong to
  // the same group and cover the same rows. Eager columns share one metadata
  // open. Lazy columns defer opening until first use.
  [[nodiscard]] static folly::SemiFuture<arrow::Result<GroupAccessors>> create_async(
      const std::shared_ptr<Reader>& reader,
      const std::vector<ColumnLoadInfo>& columns,
      std::shared_ptr<const Properties> properties,
      folly::CancellationToken cancellation = {});

  virtual ~ColumnAccessor() = default;

  // Returns all logical chunks in row order. A deferred open may read file metadata.
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<std::shared_ptr<const std::vector<ChunkInfo>>>>
  get_chunk_infos_async(folly::CancellationToken cancellation = {}) const = 0;

  // Both scan overloads return NotImplemented for a nonempty predicate.
  // Callers can retry without the predicate and filter the returned rows.
  // The range overload reads at most max_rows (which must be positive).
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<ScanBatch>> scan_async(
      int64_t row_offset,
      int64_t max_rows,
      std::string predicate = {},
      folly::CancellationToken cancellation = {}) const = 0;

  // Reads one whole logical chunk by its zero-based index in get_chunk_infos_async().
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<ScanBatch>> scan_async(
      int64_t chunk_index, std::string predicate = {}, folly::CancellationToken cancellation = {}) const = 0;

  // Offsets may be unordered or repeated. Use rows[i] to find the value for offsets[i].
  // parallelism_hint controls task splitting for asynchronous reads only.
  // Synchronous reads ignore the hint and run serially.
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<TakeBatch>> take_async(
      std::vector<int64_t> offsets, size_t parallelism_hint = 1, folly::CancellationToken cancellation = {}) const = 0;
};

}  // namespace milvus_storage::api
