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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <folly/CancellationToken.h>
#include <folly/Try.h>

#include "milvus-storage/common/arrow_util.h"
#include "read_status.h"

namespace milvus_storage::api {

using ChunkBatches = std::vector<std::shared_ptr<arrow::RecordBatch>>;

inline arrow::Result<std::vector<int64_t>> PlanChunks(const std::vector<int64_t>& indices, size_t count) {
  auto sorted = indices;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  // Empty requests are valid. For sorted indices, checking both endpoints is sufficient.
  if (!sorted.empty() && (sorted.front() < 0 || static_cast<size_t>(sorted.back()) >= count)) {
    return arrow::Status::Invalid("Chunk index out of range: ", sorted.front() < 0 ? sorted.front() : sorted.back(),
                                  " out of ", count);
  }
  return sorted;
}

inline arrow::Status AppendChunks(ChunkBatches& batches, ChunkBatches chunks, size_t expected) {
  if (chunks.size() != expected || std::find(chunks.begin(), chunks.end(), nullptr) != chunks.end()) {
    return arrow::Status::Invalid("Invalid chunk results, expected ", expected, " non-null batches");
  }
  std::move(chunks.begin(), chunks.end(), std::back_inserter(batches));
  return arrow::Status::OK();
}

inline arrow::Result<ChunkBatches> CollectChunks(std::vector<folly::Try<arrow::Result<ChunkBatches>>> results,
                                                 const std::vector<size_t>& counts,
                                                 size_t size,
                                                 const folly::CancellationToken& cancellation = {}) {
  // collectAll returns results in submission order, after every task completes.
  ARROW_RETURN_NOT_OK(CollectReadStatus(results).value());
  ARROW_RETURN_IF_CANCELLED(cancellation);
  ChunkBatches batches;
  batches.reserve(size);
  for (size_t i = 0; i < results.size(); ++i) {
    ARROW_RETURN_NOT_OK(AppendChunks(batches, std::move(results[i].value()).ValueOrDie(), counts[i]));
  }
  ARROW_RETURN_IF_CANCELLED(cancellation);
  return batches;
}

inline ChunkBatches RestoreOrder(const std::vector<int64_t>& indices,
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

}  // namespace milvus_storage::api
