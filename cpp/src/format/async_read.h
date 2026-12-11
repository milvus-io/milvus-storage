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

#include "milvus-storage/format/column_group_reader.h"

namespace milvus_storage::api::internal {

// collectAll has drained every backend. Preserve a typed read failure even
// if another range was cancelled first.
template <typename T>
arrow::Status CheckReadResults(const std::vector<folly::Try<arrow::Result<T>>>& results) {
  auto cancelled = arrow::Status::OK();
  const folly::exception_wrapper* cancellation_exception = nullptr;
  for (const auto& child : results) {
    if (child.hasException()) {
      if (!child.exception().template is_compatible_with<folly::FutureCancellation>()) {
        child.exception().throw_exception();
      }
      if (!cancellation_exception) {
        cancellation_exception = &child.exception();
      }
      continue;
    }
    const auto& status = child.value().status();
    if (status.IsCancelled()) {
      cancelled = status;
    } else {
      ARROW_RETURN_NOT_OK(status);
    }
  }
  if (cancellation_exception) {
    cancellation_exception->throw_exception();
  }
  return cancelled;
}

using ChunkBatches = std::vector<std::shared_ptr<arrow::RecordBatch>>;
using ChunkPlan = std::vector<std::vector<int64_t>>;

// Each group supplies sorted unique indices. Submit a whole round together
// so splitting uses one target across files and column groups.
folly::SemiFuture<arrow::Result<std::vector<ChunkBatches>>> ReadChunkGroupsAsync(
    const std::vector<ColumnGroupReader*>& readers,
    const ChunkPlan& plan,
    const std::shared_ptr<const Properties>& properties,
    size_t parallelism,
    folly::CancellationToken cancellation = {});

folly::SemiFuture<arrow::Result<ChunkBatches>> ReadChunksAsync(ColumnGroupReader& reader,
                                                               const std::vector<int64_t>& indices,
                                                               const std::shared_ptr<const Properties>& properties,
                                                               size_t parallelism,
                                                               folly::CancellationToken cancellation = {});

}  // namespace milvus_storage::api::internal
