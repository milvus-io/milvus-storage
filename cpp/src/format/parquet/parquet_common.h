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
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <arrow/filesystem/filesystem.h>
#include <arrow/io/caching.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <arrow/scalar.h>
#include <arrow/status.h>
#include <arrow/type.h>
#include <parquet/bloom_filter.h>
#include <parquet/properties.h>

#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/properties.h"

namespace milvus_storage::parquet {

// Defined in parquet_bridge.cpp; shared by both C++ and Rust Parquet readers.
arrow::Result<arrow::io::CacheOptions> ResolveParquetCacheOptions(
    const std::shared_ptr<const api::Properties>& properties);

namespace internal {

class ParquetChunkBloomFilter final : public ChunkBloomFilter {
  public:
  ParquetChunkBloomFilter(std::unique_ptr<::parquet::BloomFilter> filter, std::shared_ptr<arrow::DataType> type);

  arrow::Result<bool> may_contain(const arrow::Scalar& value) const override;

  private:
  const std::unique_ptr<::parquet::BloomFilter> filter_;
  const std::shared_ptr<arrow::DataType> type_;
};

// Shared reader helpers
arrow::Result<std::vector<ChunkMetadata>> try_build_row_group_infos_from_kv(const std::string& serialized);

// Older packed files can carry field IDs without column names. Apply the same
// names to the footer and the projected data returned by either backend.
arrow::Status restore_packed_field_names(std::shared_ptr<arrow::Schema>& schema);
arrow::Status restore_packed_field_names(std::shared_ptr<arrow::Table>& table);
arrow::Status restore_packed_field_names(std::vector<std::shared_ptr<arrow::RecordBatch>>& batches);

int get_leaf_column_count(const std::shared_ptr<arrow::DataType>& type);

std::vector<int> get_leaf_column_offsets_by_field(const arrow::Schema& file_schema);

arrow::Result<std::vector<int>> get_leaf_column_indices(const arrow::Schema& file_schema,
                                                        const std::vector<std::string>& needed_columns,
                                                        const std::string& path,
                                                        std::vector<int>* root_indices = nullptr);

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> slice_batches_to_range_reader(
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches,
    uint64_t first_rg_slice_offset,
    uint64_t total_rows,
    std::shared_ptr<arrow::Schema> projected_schema);

arrow::Result<std::shared_ptr<arrow::Schema>> build_projected_schema(const std::shared_ptr<arrow::Schema>& schema,
                                                                     const std::vector<std::string>& needed_columns,
                                                                     const std::string& path);

struct RangeRowGroupPlan {
  std::vector<int> rg_indices;
  uint64_t first_rg_slice_offset = 0;
  uint64_t total_rows = 0;
};

arrow::Result<RangeRowGroupPlan> plan_range_row_groups(const std::vector<ChunkMetadata>& row_group_infos,
                                                       uint64_t start_offset,
                                                       uint64_t end_offset,
                                                       const std::string& path);

arrow::Result<std::vector<int>> resolve_chunk_indices(const std::vector<ChunkMetadata>& row_group_infos,
                                                      const std::vector<int64_t>& row_indices,
                                                      const std::string& path);

std::vector<int64_t> compute_take_indices(const std::vector<ChunkMetadata>& row_group_infos,
                                          const std::vector<int64_t>& row_indices,
                                          const std::vector<int>& chunk_indices,
                                          const std::vector<int>& unique_chunk_indices);

void collect_statistic_fields(const arrow::Schema& schema,
                              const std::vector<int>& leaf_offsets,
                              const std::vector<std::string>& needed_columns,
                              std::vector<int>* field_indices,
                              std::vector<int>* leaf_indices = nullptr);

arrow::Result<std::vector<uint64_t>> distribute_rg_column_memsz(
    const arrow::Schema& schema,
    const std::vector<int>& leaf_offsets,
    uint64_t rg_memory_size,
    const std::function<int64_t(int)>& get_leaf_uncompressed_size,
    const std::string& path,
    int64_t row_group_index);

// Shared writer helpers
::parquet::Compression::type convert_compression_type(const std::string& compression);

arrow::Result<std::shared_ptr<::parquet::WriterProperties>> convert_write_properties(
    const std::shared_ptr<const api::Properties>& properties);

std::shared_ptr<::parquet::WriterProperties> normalize_writer_properties(
    const std::shared_ptr<arrow::Schema>& schema, const std::shared_ptr<::parquet::WriterProperties>& writer_props);

arrow::Status validate_writer_codecs(const std::shared_ptr<arrow::Schema>& schema,
                                     const ::parquet::WriterProperties& writer_props);

arrow::Status ensure_local_parent_dir(const std::shared_ptr<arrow::fs::FileSystem>& fs, const std::string& file_path);

arrow::Status flush_cached_batches(
    std::vector<std::shared_ptr<arrow::RecordBatch>>& cached_batches,
    std::vector<size_t>& cached_batch_sizes,
    size_t& cached_size,
    const std::function<arrow::Status(const std::vector<std::shared_ptr<arrow::RecordBatch>>&, size_t)>&
        write_row_group);

size_t compute_retained_buffer_size(const std::vector<std::shared_ptr<arrow::RecordBatch>>& cached_batches);

}  // namespace internal
}  // namespace milvus_storage::parquet
