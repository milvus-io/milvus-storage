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

#include "milvus-storage/format/format_reader.h"

namespace milvus_storage {

// Distribute total_size proportionally across weights in input order. Zero weights receive
// zero bytes, and the last nonzero weight absorbs any rounding remainder.
// A nonzero total with nonempty weights requires at least one nonzero weight.
arrow::Result<std::vector<uint64_t>> DistributeMemorySizes(uint64_t total_size, const std::vector<uint64_t>& weights);

// Without knowing which values were removed, only all-null and non-null
// columns retain an exact null count when rows are removed.
[[nodiscard]] std::optional<uint64_t> SubsetNullCount(std::optional<uint64_t> null_count,
                                                      uint64_t source_rows,
                                                      uint64_t remaining_rows);

// Build statistics for the logical chunk from the physical chunk's statistics.
// Preserve bounds and Bloom filters that cover the remaining rows and keep only exact null counts.
// A null column_names pointer preserves file column names. Otherwise, keep only mapped columns.
// Returns nullptr when the logical chunk is empty or has no applicable statistics.
[[nodiscard]] std::shared_ptr<const ChunkMetadata::ColumnStatistics> ApplyLogicalChunkStatistics(
    const ChunkMetadata& physical,
    uint64_t rows,
    const std::unordered_map<std::string, std::string>* column_names = nullptr);

// Add the bounds for one column from a zone that covers the chunk. Supply null_counts
// only when they describe the chunk's rows. NullCountArray may be UInt32Array or UInt64Array.
template <typename NullCountArray>
arrow::Status ApplyZoneMapStatistics(std::shared_ptr<ChunkMetadata::ColumnStatistics>& statistics,
                                     const std::string& column_name,
                                     const arrow::Array* min_values,
                                     const arrow::Array* max_values,
                                     const NullCountArray* null_counts,
                                     int64_t zone_row,
                                     uint64_t chunk_rows);

// Match chunks to a non-empty ZoneMap batch. Both are ordered by start offset in the
// same row coordinates. Batch columns hold per-column statistics structs followed
// by a struct with the start and length of each zone.
arrow::Status ApplyZoneMapStatistics(const arrow::RecordBatch& zones, std::vector<ChunkMetadata>& chunks);

}  // namespace milvus_storage
