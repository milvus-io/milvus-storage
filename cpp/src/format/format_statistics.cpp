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

#include "milvus-storage/format/format_statistics.h"

#include <algorithm>
#include <limits>
#include <utility>

#include <arrow/array/array_nested.h>
#include <arrow/array/array_primitive.h>

namespace milvus_storage {

arrow::Result<std::vector<uint64_t>> DistributeMemorySizes(uint64_t total_size, const std::vector<uint64_t>& weights) {
  if (weights.empty()) {
    return std::vector<uint64_t>{};
  }

  std::vector<uint64_t> result(weights.size(), 0);
  if (total_size == 0) {
    return result;
  }

  uint64_t total_weight = 0;
  for (auto weight : weights) {
    if (weight > std::numeric_limits<uint64_t>::max() - total_weight) {
      return arrow::Status::Invalid("Column memory size weights exceed the uint64_t range");
    }
    total_weight += weight;
  }
  if (total_weight == 0) {
    return arrow::Status::Invalid("Cannot distribute a non-zero memory size with zero column weights");
  }

  uint64_t allocated = 0;
  size_t remainder_index = 0;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (weights[i] != 0) {
      remainder_index = i;
    }
    // weights[i] <= total_weight, so the quotient is at most total_size and is safe to cast back to uint64_t.
    result[i] = static_cast<uint64_t>(static_cast<unsigned __int128>(total_size) * weights[i] / total_weight);
    allocated += result[i];
  }

  // Integer division may leave a remainder. Assign it to the last non-zero
  // weight so the estimates still sum exactly to total_size without charging
  // a physically missing column solely because of rounding.
  const auto remainder = total_size - allocated;
  result[remainder_index] += remainder;
  return result;
}

std::optional<uint64_t> SubsetNullCount(std::optional<uint64_t> null_count,
                                        uint64_t source_rows,
                                        uint64_t remaining_rows) {
  if (source_rows == remaining_rows || null_count == 0) {
    return null_count;
  }
  return null_count == source_rows ? std::optional<uint64_t>{remaining_rows} : std::nullopt;
}

std::shared_ptr<const ChunkMetadata::ColumnStatistics> ApplyLogicalChunkStatistics(
    const ChunkMetadata& physical, uint64_t rows, const std::unordered_map<std::string, std::string>* column_names) {
  const auto& source = physical.column_statistics;
  if (!source || rows == 0 || (column_names && column_names->empty())) {
    return nullptr;
  }
  const auto physical_rows = physical.end_offset - physical.start_offset;
  if (rows == physical_rows) {
    const bool same_names = !column_names || std::all_of(source->begin(), source->end(), [&](const auto& entry) {
      const auto name = column_names->find(entry.first);
      return name != column_names->end() && name->second == entry.first;
    });
    if (same_names) {
      return source;
    }
  }

  ChunkMetadata::ColumnStatistics statistics;
  for (const auto& [physical_name, values] : *source) {
    const auto* logical_name = &physical_name;
    if (column_names) {
      const auto name = column_names->find(physical_name);
      if (name == column_names->end()) {
        continue;
      }
      logical_name = &name->second;
    }
    auto column = values;
    column.null_count = SubsetNullCount(column.null_count, physical_rows, rows);
    if (column.min || column.max || column.null_count || column.bloom_filter) {
      statistics.emplace(*logical_name, std::move(column));
    }
  }
  return statistics.empty() ? nullptr : std::make_shared<ChunkMetadata::ColumnStatistics>(std::move(statistics));
}

template <typename NullCountArray>
static arrow::Result<ChunkColumnStatistics> ExtractZoneMapStatistics(const arrow::Array* min_values,
                                                                     const arrow::Array* max_values,
                                                                     const NullCountArray* null_counts,
                                                                     int64_t zone_row) {
  ChunkColumnStatistics column;
  if (min_values && min_values->IsValid(zone_row)) {
    ARROW_ASSIGN_OR_RAISE(column.min, min_values->GetScalar(zone_row));
  }
  if (max_values && max_values->IsValid(zone_row)) {
    ARROW_ASSIGN_OR_RAISE(column.max, max_values->GetScalar(zone_row));
  }
  if (null_counts && null_counts->IsValid(zone_row)) {
    column.null_count = null_counts->Value(zone_row);
  }
  return column;
}

template <typename NullCountArray>
arrow::Status ApplyZoneMapStatistics(std::shared_ptr<ChunkMetadata::ColumnStatistics>& statistics,
                                     const std::string& column_name,
                                     const arrow::Array* min_values,
                                     const arrow::Array* max_values,
                                     const NullCountArray* null_counts,
                                     int64_t zone_row,
                                     uint64_t chunk_rows) {
  ARROW_ASSIGN_OR_RAISE(auto column, ExtractZoneMapStatistics(min_values, max_values, null_counts, zone_row));
  if (column.null_count && *column.null_count > chunk_rows) {
    return arrow::Status::Invalid("Invalid ZoneMap null count for column ", column_name);
  }
  if (column.min || column.max || column.null_count) {
    if (!statistics) {
      statistics = std::make_shared<ChunkMetadata::ColumnStatistics>();
    }
    statistics->emplace(column_name, std::move(column));
  }
  return arrow::Status::OK();
}

template arrow::Status ApplyZoneMapStatistics<arrow::UInt32Array>(std::shared_ptr<ChunkMetadata::ColumnStatistics>&,
                                                                  const std::string&,
                                                                  const arrow::Array*,
                                                                  const arrow::Array*,
                                                                  const arrow::UInt32Array*,
                                                                  int64_t,
                                                                  uint64_t);
template arrow::Status ApplyZoneMapStatistics<arrow::UInt64Array>(std::shared_ptr<ChunkMetadata::ColumnStatistics>&,
                                                                  const std::string&,
                                                                  const arrow::Array*,
                                                                  const arrow::Array*,
                                                                  const arrow::UInt64Array*,
                                                                  int64_t,
                                                                  uint64_t);

static arrow::Result<std::shared_ptr<ChunkMetadata::ColumnStatistics>> ExtractRowGroupZoneMapStatistics(
    const arrow::RecordBatch& zones, int64_t row_group, std::optional<uint64_t> whole_row_group_rows) {
  std::shared_ptr<ChunkMetadata::ColumnStatistics> statistics;
  const int column_count = zones.num_columns() - 1;
  for (int index = 0; index < column_count; ++index) {
    const auto& zone = static_cast<const arrow::StructArray&>(*zones.column(index));
    const auto min_values = zone.GetFieldByName("min");
    const auto max_values = zone.GetFieldByName("max");
    // The bounds cover a contained chunk. The count applies to the whole zone.
    const auto null_counts = whole_row_group_rows ? zone.GetFieldByName("null_count") : nullptr;
    ARROW_RETURN_NOT_OK(ApplyZoneMapStatistics(statistics, zones.column_name(index), min_values.get(), max_values.get(),
                                               static_cast<const arrow::UInt64Array*>(null_counts.get()), row_group,
                                               whole_row_group_rows.value_or(0)));
  }
  return statistics;
}

arrow::Status ApplyZoneMapStatistics(const arrow::RecordBatch& zones, std::vector<ChunkMetadata>& chunks) {
  // The final field in the ZoneMap layout stores the physical row-group boundaries.
  const auto& boundaries = static_cast<const arrow::StructArray&>(*zones.column(zones.num_columns() - 1));
  const auto& starts = static_cast<const arrow::UInt64Array&>(*boundaries.field(0));
  const auto& lengths = static_cast<const arrow::UInt64Array&>(*boundaries.field(1));

  // Match by index while the chunk and row-group ranges agree.
  size_t chunk_index = 0;
  if (chunks.size() == static_cast<size_t>(starts.length())) {
    for (; chunk_index < chunks.size(); ++chunk_index) {
      auto& chunk = chunks[chunk_index];
      const auto row_group = static_cast<int64_t>(chunk_index);
      const auto start = starts.Value(row_group);
      const auto length = lengths.Value(row_group);
      if (chunk.start_offset != start || chunk.end_offset < start || chunk.end_offset - start != length) {
        break;
      }
      ARROW_ASSIGN_OR_RAISE(chunk.column_statistics, ExtractRowGroupZoneMapStatistics(zones, row_group, length));
    }
  }

  // Resume from the last matched group. Both sequences are ordered by row offset.
  int64_t row_group = chunk_index == 0 ? 0 : static_cast<int64_t>(chunk_index - 1);
  for (; chunk_index < chunks.size(); ++chunk_index) {
    auto& chunk = chunks[chunk_index];
    while (row_group + 1 < starts.length() && starts.Value(row_group + 1) <= chunk.start_offset) {
      ++row_group;
    }
    const auto start = starts.Value(row_group);
    const auto length = lengths.Value(row_group);

    if (chunk.start_offset < start) {
      continue;
    }
    if (length > std::numeric_limits<uint64_t>::max() - start) {
      return arrow::Status::Invalid("ZoneMap row group end offset overflows");
    }
    const auto end = start + length;
    // Only use a group's statistics if it covers the entire chunk.
    if (chunk.end_offset > end) {
      continue;
    }
    const auto whole_row_group_rows =
        chunk.start_offset == start && chunk.end_offset == end ? std::optional{length} : std::nullopt;
    ARROW_ASSIGN_OR_RAISE(chunk.column_statistics,
                          ExtractRowGroupZoneMapStatistics(zones, row_group, whole_row_group_rows));
  }
  return arrow::Status::OK();
}

}  // namespace milvus_storage
