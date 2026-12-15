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

#include <new>
#include <utility>
#include <vector>

#include <folly/Function.h>
#include <folly/OperationCancelled.h>
#include <folly/Try.h>
#include <folly/futures/Future.h>

#include <parquet/exception.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/format/column_group_reader.h"

namespace milvus_storage::api::internal {

inline bool IsReadCancellation(const folly::exception_wrapper& error) {
  if (auto* parquet_error = error.get_exception<::parquet::ParquetStatusException>()) {
    return parquet_error->status().IsCancelled();
  }
  return error.is_compatible_with<folly::FutureCancellation>() || error.is_compatible_with<folly::OperationCancelled>();
}

inline arrow::Status ReadExceptionStatus(const folly::exception_wrapper& error,
                                         arrow::StatusCode fallback = arrow::StatusCode::IOError) {
  if (error.is_compatible_with<std::bad_alloc>()) {
    return arrow::Status::OutOfMemory("Storage read allocation failed");
  }
  if (auto* parquet_error = error.get_exception<::parquet::ParquetStatusException>()) {
    return parquet_error->status();
  }
  if (auto* native = error.get_exception<milvus::SegcoreError>()) {
    return MakeSegcoreStatus(native->get_error_code(), "Storage read failed");
  }
  if (IsReadCancellation(error)) {
    return arrow::Status::Cancelled("Storage read cancelled");
  }
  return arrow::Status(fallback, error.what().toStdString());
}

// Convert exceptions only where a caller or cache consumes an Arrow result.
template <typename T>
T UnwrapReadResult(folly::Try<T>&& result, arrow::StatusCode fallback = arrow::StatusCode::IOError) {
  if (result.hasException()) {
    return ReadExceptionStatus(result.exception(), fallback);
  }
  return std::move(result).value();
}

// collectAll has drained every child. Keep exceptions intact for async
// callers and let a real error take precedence over cancellation.
template <typename T>
folly::Try<arrow::Status> CollectReadStatus(const std::vector<folly::Try<arrow::Result<T>>>& results) {
  using Status = folly::Try<arrow::Status>;
  Status cancelled(arrow::Status::OK());
  for (const auto& child : results) {
    if (child.hasException()) {
      if (!IsReadCancellation(child.exception())) {
        return Status(child.exception());
      }
      if (!cancelled.hasException()) {
        cancelled = Status(child.exception());
      }
    } else if (const auto& status = child.value().status(); !status.ok()) {
      if (!status.IsCancelled()) {
        return Status(status);
      }
      if (!cancelled.hasException()) {
        cancelled = Status(status);
      }
    }
  }
  return cancelled;
}

using ChunkBatches = std::vector<std::shared_ptr<arrow::RecordBatch>>;
using ChunkPlan = std::vector<std::vector<int64_t>>;

arrow::Result<ChunkPlan> PlanChunks(const std::vector<int64_t>& indices, size_t count);
ChunkBatches RestoreOrder(const std::vector<int64_t>& indices,
                          const std::vector<int64_t>& sorted,
                          ChunkBatches batches);

// Split once across all groups. Only planning and submission borrow reader_at.
// Each future owns the state needed to complete its read.
folly::SemiFuture<arrow::Result<std::vector<ChunkBatches>>> ReadChunkGroupsAsync(
    folly::FunctionRef<ColumnGroupReader*(size_t)> reader_at,
    const ChunkPlan& plan,
    const std::shared_ptr<const Properties>& properties,
    size_t parallelism,
    folly::CancellationToken cancellation = {});

}  // namespace milvus_storage::api::internal
