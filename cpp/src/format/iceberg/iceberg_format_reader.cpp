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

#include "milvus-storage/format/iceberg/iceberg_format_reader.h"

#include <algorithm>
#include <numeric>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/compute/api.h>
#include <arrow/table.h>
#include <fmt/format.h>
#include <folly/json/json.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"
#include "milvus-storage/format/iceberg/iceberg_common.h"
#include "milvus-storage/format/parquet/parquet_format.h"

namespace milvus_storage::iceberg {
namespace {

std::vector<uint8_t> GetDeleteMetadataBytes(const api::ColumnGroupFile& file) {
  auto metadata_it = file.properties.find(api::kPropertyMetadata);
  if (metadata_it == file.properties.end()) {
    return {};
  }
  return std::vector<uint8_t>(metadata_it->second.begin(), metadata_it->second.end());
}

std::shared_ptr<const std::vector<int64_t>> MakeSortedDeletions(
    const std::shared_ptr<const std::unordered_set<int64_t>>& deleted_positions) {
  auto sorted_deletions = std::make_shared<std::vector<int64_t>>();
  if (deleted_positions) {
    sorted_deletions->assign(deleted_positions->begin(), deleted_positions->end());
    std::sort(sorted_deletions->begin(), sorted_deletions->end());
  }
  return sorted_deletions;
}

std::shared_ptr<const std::unordered_set<int64_t>> EmptyDeletedPositions() {
  return std::make_shared<std::unordered_set<int64_t>>();
}

std::shared_ptr<const std::vector<int64_t>> EmptySortedDeletions() { return std::make_shared<std::vector<int64_t>>(); }

uint64_t EstimateDeleteChargeBytes(const std::vector<uint8_t>& delete_metadata,
                                   const std::unordered_set<int64_t>& deleted_positions,
                                   const std::vector<int64_t>& sorted_deletions,
                                   const std::vector<ChunkMetadata>& logical_row_group_infos) {
  return delete_metadata.size() + deleted_positions.size() * (sizeof(int64_t) + sizeof(void*)) +
         sorted_deletions.size() * sizeof(int64_t) + logical_row_group_infos.size() * sizeof(ChunkMetadata);
}

arrow::Status ReadPositionalDeleteFile(const std::string& delete_file_path,
                                       const std::string& data_file_uri,
                                       const std::shared_ptr<const api::Properties>& properties,
                                       std::unordered_set<int64_t>* deleted_positions) {
  if (!deleted_positions) {
    return arrow::Status::Invalid("Deleted positions output cannot be null");
  }

  // Get filesystem for the delete file
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, delete_file_path));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(delete_file_path));

  // Normalize data_file_uri to scheme://bucket/key for matching.
  // data_file_uri may be in Milvus format (scheme://address/bucket/key),
  // while the delete file's file_path column may use an Azure URI alias with
  // a recorded endpoint. MilvusURIToIcebergURI normalizes both
  // to the same scheme://bucket/key form.
  auto normalized_data_uri = MilvusURIToIcebergURI(data_file_uri);

  // Filter rows where file_path matches our data file and collect pos values
  auto collect_from_arrays = [&](const std::shared_ptr<arrow::Array>& file_path_array,
                                 const std::shared_ptr<arrow::Int64Array>& pos_array) -> arrow::Status {
    auto process_string_array = [&](const auto& arr) {
      for (int64_t row = 0; row < arr->length(); ++row) {
        if (arr->IsNull(row)) {
          continue;
        }
        std::string row_file_path(arr->GetView(row));
        // Match by: 1) exact match with original URI,
        //           2) direct match after Milvus address stripping (S3/GCS),
        //           3) match after Azure @endpoint stripping.
        if (row_file_path == data_file_uri || row_file_path == normalized_data_uri ||
            StripAbfssEndpoint(row_file_path) == normalized_data_uri) {
          if (!pos_array->IsNull(row)) {
            deleted_positions->insert(pos_array->Value(row));
          }
        }
      }
      return arrow::Status::OK();
    };

    if (auto arr = std::dynamic_pointer_cast<arrow::StringArray>(file_path_array)) {
      return process_string_array(arr);
    }
    if (auto arr = std::dynamic_pointer_cast<arrow::StringViewArray>(file_path_array)) {
      return process_string_array(arr);
    }
    if (auto arr = std::dynamic_pointer_cast<arrow::LargeStringArray>(file_path_array)) {
      return process_string_array(arr);
    }
    return arrow::Status::Invalid(
        fmt::format("Positional delete file has invalid column types (expected string file_path, int64 pos): {}",
                    delete_file_path));
  };

  // Open the delete file as Parquet
  // Position deletes are data, even when loaded as part of metadata preparation:
  // disable Talon before reading even the footer (`disable_talon_before_open=true`).
  ARROW_ASSIGN_OR_RAISE(auto backend, parquet::GetReaderBackend(properties));
  std::shared_ptr<FormatReader> reader;
  if (backend == parquet::Backend::Rust) {
    reader = std::make_shared<parquet::ParquetRustFormatReader>(fs, uri.key, properties,
                                                                std::vector<std::string>{"file_path", "pos"}, nullptr,
                                                                0, 0, /*disable_talon_before_open=*/true);
  } else {
    reader = std::make_shared<parquet::ParquetFormatReader>(fs, uri.key, properties,
                                                            std::vector<std::string>{"file_path", "pos"}, nullptr, 0, 0,
                                                            /*disable_talon_before_open=*/true);
  }
  auto open_status = reader->open();
  if (!open_status.ok()) {
    if (open_status.IsInvalid() && open_status.message().find("not found in schema") != std::string::npos) {
      return arrow::Status::Invalid(
          fmt::format("Positional delete file missing required columns (file_path, pos): {}", delete_file_path));
    }
    return open_status;
  }

  // Read all row groups into batches with columns:
  //   file_path (first in our projection)
  //   pos (second in our projection)
  ARROW_ASSIGN_OR_RAISE(auto rg_infos, reader->get_chunk_metadatas());
  if (rg_infos.empty()) {
    return arrow::Status::OK();
  }
  std::vector<int> rg_indices(rg_infos.size());
  std::iota(rg_indices.begin(), rg_indices.end(), 0);
  ARROW_ASSIGN_OR_RAISE(auto batches, reader->get_chunks(rg_indices));
  for (const auto& batch : batches) {
    auto pos_array =
        batch->num_columns() >= 2 ? std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(1)) : nullptr;
    if (batch->num_columns() < 2 || !batch->column(0) || !pos_array) {
      return arrow::Status::Invalid(
          fmt::format("Positional delete file has invalid column types (expected string file_path, int64 pos): {}",
                      delete_file_path));
    }
    ARROW_RETURN_NOT_OK(collect_from_arrays(batch->column(0), pos_array));
  }
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<const std::unordered_set<int64_t>>> LoadPositionalDeletes(
    const std::vector<uint8_t>& delete_metadata,
    const std::string& data_file_uri,
    const std::shared_ptr<const api::Properties>& properties) {
  auto deleted_positions = std::make_shared<std::unordered_set<int64_t>>();
  if (delete_metadata.empty()) {
    return std::static_pointer_cast<const std::unordered_set<int64_t>>(deleted_positions);
  }

  std::string json_str(delete_metadata.begin(), delete_metadata.end());
  folly::dynamic parsed;
  try {
    parsed = folly::parseJson(json_str);
  } catch (const std::exception& e) {
    return arrow::Status::Invalid(fmt::format("Failed to parse delete metadata JSON: {}", e.what()));
  }

  if (!parsed.isArray()) {
    return arrow::Status::Invalid("Delete metadata JSON must be an array");
  }

  for (const auto& entry : parsed) {
    auto file_type = entry.getDefault("file_type", "").asString();
    auto path = entry.getDefault("path", "").asString();

    if (file_type == "equality") {
      return arrow::Status::Invalid(
          fmt::format("Equality deletes not supported at read time. Delete file: {}. "
                      "Equality deletes must be converted to positional deletes before explore.",
                      path));
    }

    if (file_type == "position") {
      ARROW_RETURN_NOT_OK(ReadPositionalDeleteFile(path, data_file_uri, properties, deleted_positions.get()));
    }
    // Skip unknown types (forward compatibility for deletion vectors, etc.)
  }

  return std::static_pointer_cast<const std::unordered_set<int64_t>>(deleted_positions);
}

}  // namespace

std::string IcebergFormatReader::MetaTrait::cache_key(const api::ColumnGroupFile& file,
                                                      const std::shared_ptr<const api::Properties>& properties) {
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);

  std::string key = fmt::format("iceberg:path={};file_size={};footer_size={}", file.path, file_size, footer_size);
  auto metadata_it = file.properties.find(api::kPropertyMetadata);
  if (metadata_it != file.properties.end()) {
    key += fmt::format(";delete_metadata_size={};delete_metadata={}", metadata_it->second.size(), metadata_it->second);
  }
  key += parquet::BackendCacheKeySuffix(properties);
  return key;
}

arrow::Result<IcebergFormatReader::MetaTrait::MetadataPtr> IcebergFormatReader::MetaTrait::load_metadata(
    const api::ColumnGroupFile& file,
    const std::shared_ptr<const api::Properties>& properties,
    const milvus_storage::KeyRetriever& key_retriever) {
  ARROW_ASSIGN_OR_RAISE(auto backend, parquet::GetReaderBackend(properties));
  std::string data_path;
  std::shared_ptr<arrow::Schema> file_schema;
  std::vector<ChunkMetadata> physical_row_groups;
  uint64_t data_cache_size = 0;
  bool data_cacheable;
  decltype(Payload::data_metadata) data_metadata_variant;

  if (backend == parquet::Backend::Rust) {
    ARROW_ASSIGN_OR_RAISE(auto data_metadata,
                          parquet::ParquetRustFormatReader::MetaTrait::load_metadata(file, properties, key_retriever));
    if (!data_metadata) {
      return arrow::Status::Invalid(fmt::format("Failed to load Iceberg data metadata. [path={}]", file.path));
    }
    data_path = data_metadata->path;
    file_schema = data_metadata->file_schema;
    physical_row_groups = data_metadata->row_group_infos;
    data_cacheable = data_metadata->cacheable;
    data_cache_size = data_metadata->cache_size;
    data_metadata_variant = std::move(data_metadata);
  } else {
    ARROW_ASSIGN_OR_RAISE(auto data_metadata,
                          parquet::ParquetFormatReader::MetaTrait::load_metadata(file, properties, key_retriever));
    if (!data_metadata) {
      return arrow::Status::Invalid(fmt::format("Failed to load Iceberg data metadata. [path={}]", file.path));
    }
    data_path = data_metadata->path;
    file_schema = data_metadata->file_schema;
    physical_row_groups = data_metadata->row_group_infos;
    data_cacheable = data_metadata->cacheable;
    data_cache_size = data_metadata->cache_size;
    data_metadata_variant = std::move(data_metadata);
  }

  auto delete_metadata = GetDeleteMetadataBytes(file);
  ARROW_ASSIGN_OR_RAISE(auto deleted_positions, LoadPositionalDeletes(delete_metadata, file.path, properties));
  auto sorted_deletions = MakeSortedDeletions(deleted_positions);
  ARROW_ASSIGN_OR_RAISE(auto logical_row_group_infos,
                        build_logical_row_group_infos(physical_row_groups, *sorted_deletions));

  auto metadata = std::make_shared<Metadata>();
  metadata->cacheable = !key_retriever && !has_writer_encryption_key(properties) && data_cacheable;
  metadata->cache_key = cache_key(file, properties);
  metadata->path = std::move(data_path);
  metadata->file_schema = std::move(file_schema);
  metadata->row_group_infos = std::move(logical_row_group_infos);
  metadata->cache_size = data_cache_size + EstimateDeleteChargeBytes(delete_metadata, *deleted_positions,
                                                                     *sorted_deletions, metadata->row_group_infos);
  metadata->payload.data_metadata = std::move(data_metadata_variant);
  metadata->payload.data_file_uri = file.path;
  metadata->payload.delete_metadata = std::move(delete_metadata);
  metadata->payload.properties = properties;
  metadata->payload.deleted_positions = std::move(deleted_positions);
  metadata->payload.sorted_deletions = std::move(sorted_deletions);

  MetadataPtr metadata_ptr = std::move(metadata);
  return metadata_ptr;
}

arrow::Result<std::shared_ptr<IcebergFormatReader>> IcebergFormatReader::MetaTrait::create_from_metadata(
    MetadataPtr metadata,
    const api::ColumnGroupFile& file,
    const std::shared_ptr<arrow::Schema>& read_schema,
    const std::vector<std::string>& needed_columns,
    const std::string& predicate) {
  if (!metadata) {
    return arrow::Status::Invalid("Cannot open Iceberg reader from null metadata");
  }

  std::shared_ptr<FormatReader> inner_reader;
  if (auto* cpp_meta =
          std::get_if<parquet::ParquetFormatReader::MetaTrait::MetadataPtr>(&metadata->payload.data_metadata);
      cpp_meta && *cpp_meta) {
    ARROW_ASSIGN_OR_RAISE(inner_reader, parquet::ParquetFormatReader::MetaTrait::create_from_metadata(
                                            *cpp_meta, file, read_schema, needed_columns, predicate));
  } else if (auto* rust_meta = std::get_if<parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr>(
                 &metadata->payload.data_metadata);
             rust_meta && *rust_meta) {
    ARROW_ASSIGN_OR_RAISE(inner_reader, parquet::ParquetRustFormatReader::MetaTrait::create_from_metadata(
                                            *rust_meta, file, read_schema, needed_columns, predicate));
  } else {
    return arrow::Status::Invalid(
        fmt::format("Cannot open Iceberg reader from metadata without Parquet metadata. [path={}]", metadata->path));
  }

  auto deleted_positions =
      metadata->payload.deleted_positions ? metadata->payload.deleted_positions : EmptyDeletedPositions();
  auto sorted_deletions =
      metadata->payload.sorted_deletions ? metadata->payload.sorted_deletions : MakeSortedDeletions(deleted_positions);
  ARROW_ASSIGN_OR_RAISE(auto projected_schema, build_projected_schema(metadata->file_schema, needed_columns));

  return std::shared_ptr<IcebergFormatReader>(new IcebergFormatReader(
      std::move(inner_reader), metadata->payload.data_file_uri, metadata->payload.properties,
      metadata->payload.delete_metadata, std::move(deleted_positions), std::move(sorted_deletions),
      metadata->row_group_infos, needed_columns, std::move(projected_schema)));
}

IcebergFormatReader::IcebergFormatReader(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                         const std::string& resolved_path,
                                         const std::string& data_file_uri,
                                         const std::vector<uint8_t>& delete_metadata,
                                         const std::shared_ptr<const api::Properties>& properties,
                                         const std::vector<std::string>& needed_columns,
                                         const std::function<std::string(const std::string&)>& key_retriever)
    : fs_(fs),
      resolved_path_(resolved_path),
      key_retriever_(key_retriever),
      inner_reader_(nullptr),
      data_file_uri_(data_file_uri),
      delete_metadata_(delete_metadata),
      properties_(properties),
      needed_columns_(needed_columns),
      projected_schema_(nullptr),
      deleted_positions_(EmptyDeletedPositions()),
      sorted_deletions_(EmptySortedDeletions()) {}

IcebergFormatReader::IcebergFormatReader(std::shared_ptr<FormatReader> inner,
                                         const std::string& data_file_uri,
                                         const std::shared_ptr<const api::Properties>& properties,
                                         std::vector<uint8_t> delete_metadata,
                                         std::shared_ptr<const std::unordered_set<int64_t>> deleted_positions,
                                         std::shared_ptr<const std::vector<int64_t>> sorted_deletions,
                                         std::vector<ChunkMetadata> logical_row_group_infos,
                                         std::vector<std::string> needed_columns,
                                         std::shared_ptr<arrow::Schema> projected_schema)
    : inner_reader_(std::move(inner)),
      data_file_uri_(data_file_uri),
      delete_metadata_(std::move(delete_metadata)),
      properties_(properties),
      needed_columns_(std::move(needed_columns)),
      projected_schema_(std::move(projected_schema)),
      deleted_positions_(deleted_positions ? std::move(deleted_positions) : EmptyDeletedPositions()),
      sorted_deletions_(sorted_deletions ? std::move(sorted_deletions) : MakeSortedDeletions(deleted_positions_)),
      logical_row_group_infos_(std::move(logical_row_group_infos)) {}

arrow::Status IcebergFormatReader::open() {
  if (!inner_reader_) {
    ARROW_ASSIGN_OR_RAISE(auto backend, parquet::GetReaderBackend(properties_));
    if (backend == parquet::Backend::Rust) {
      inner_reader_ = std::make_shared<parquet::ParquetRustFormatReader>(fs_, resolved_path_, properties_,
                                                                         needed_columns_, key_retriever_);
    } else {
      inner_reader_ = std::make_shared<parquet::ParquetFormatReader>(fs_, resolved_path_, properties_, needed_columns_,
                                                                     key_retriever_);
    }
  }
  ARROW_RETURN_NOT_OK(inner_reader_->open());
  ARROW_ASSIGN_OR_RAISE(projected_schema_, build_projected_schema(inner_reader_->get_schema(), needed_columns_));
  ARROW_ASSIGN_OR_RAISE(deleted_positions_, load_positional_deletes());
  sorted_deletions_ = MakeSortedDeletions(deleted_positions_);

  ARROW_ASSIGN_OR_RAISE(auto physical_row_group_infos, inner_reader_->get_chunk_metadatas());
  ARROW_ASSIGN_OR_RAISE(logical_row_group_infos_,
                        build_logical_row_group_infos(physical_row_group_infos, *sorted_deletions_));
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<const std::unordered_set<int64_t>>> IcebergFormatReader::load_positional_deletes() const {
  return LoadPositionalDeletes(delete_metadata_, data_file_uri_, properties_);
}

arrow::Result<std::shared_ptr<arrow::Schema>> IcebergFormatReader::build_projected_schema(
    const std::shared_ptr<arrow::Schema>& file_schema, const std::vector<std::string>& needed_columns) {
  if (!file_schema) {
    return arrow::Status::Invalid("Cannot build Iceberg projected schema from null file schema");
  }
  if (needed_columns.empty()) {
    return file_schema;
  }

  std::vector<std::shared_ptr<arrow::Field>> fields;
  fields.reserve(needed_columns.size());
  for (const auto& column : needed_columns) {
    auto index = file_schema->GetFieldIndex(column);
    if (index < 0) {
      return arrow::Status::Invalid(fmt::format("Column '{}' not found in Iceberg schema", column));
    }
    fields.emplace_back(file_schema->field(index));
  }
  return arrow::schema(std::move(fields));
}

std::shared_ptr<arrow::Schema> IcebergFormatReader::output_schema() const {
  return projected_schema_ ? projected_schema_ : inner_reader_->get_schema();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> IcebergFormatReader::filter_batch(
    const std::shared_ptr<arrow::RecordBatch>& batch, size_t chunk_start) {
  if (!deleted_positions_ || deleted_positions_->empty()) {
    return batch;
  }

  // Build keep-indices: positions NOT in the deletion set
  std::vector<int64_t> keep_indices;
  keep_indices.reserve(batch->num_rows());
  for (int64_t i = 0; i < batch->num_rows(); ++i) {
    int64_t global_pos = static_cast<int64_t>(chunk_start) + i;
    if (deleted_positions_->find(global_pos) == deleted_positions_->end()) {
      keep_indices.push_back(i);
    }
  }

  if (static_cast<int64_t>(keep_indices.size()) == batch->num_rows()) {
    return batch;  // No rows deleted in this chunk
  }

  // Use arrow::compute::Take to select kept rows
  arrow::Int64Builder builder;
  ARROW_RETURN_NOT_OK(builder.Reserve(keep_indices.size()));
  ARROW_RETURN_NOT_OK(builder.AppendValues(keep_indices));
  ARROW_ASSIGN_OR_RAISE(auto indices_array, builder.Finish());

  ARROW_ASSIGN_OR_RAISE(auto result, arrow::compute::Take(batch, indices_array));
  return result.record_batch();
}

arrow::Result<std::vector<ChunkMetadata>> IcebergFormatReader::build_logical_row_group_infos(
    const std::vector<ChunkMetadata>& physical_row_group_infos, const std::vector<int64_t>& sorted_deletions) {
  if (sorted_deletions.empty()) {
    return physical_row_group_infos;
  }

  std::vector<ChunkMetadata> logical_row_group_infos;
  logical_row_group_infos.reserve(physical_row_group_infos.size());

  uint64_t logical_offset = 0;
  for (const auto& prg : physical_row_group_infos) {
    if (prg.end_offset < prg.start_offset) {
      return arrow::Status::Invalid(fmt::format("Invalid physical row group offsets: {}", prg.ToString()));
    }

    // Count deletions within this physical row group range
    auto lo =
        std::lower_bound(sorted_deletions.begin(), sorted_deletions.end(), static_cast<int64_t>(prg.start_offset));
    auto hi = std::lower_bound(sorted_deletions.begin(), sorted_deletions.end(), static_cast<int64_t>(prg.end_offset));
    auto deletions_in_rg = static_cast<uint64_t>(std::distance(lo, hi));
    auto physical_rows = static_cast<uint64_t>(prg.end_offset - prg.start_offset);
    if (deletions_in_rg > physical_rows) {
      return arrow::Status::Invalid(fmt::format("Invalid deletion count for physical row group: deletions={}, rows={}",
                                                deletions_in_rg, physical_rows));
    }
    uint64_t logical_rows = physical_rows - deletions_in_rg;

    // Positional deletes do not expose the memory size of individual values, so
    // estimate the logical row-group size by assuming deleted rows have the
    // physical row group's average memory size.
    uint64_t logical_memory_size = 0;
    if (prg.memory_size_available && physical_rows != 0) {
      // logical_rows <= physical_rows, so the quotient is at most prg.memory_size and is safe to cast to uint64_t.
      logical_memory_size =
          static_cast<uint64_t>(static_cast<unsigned __int128>(prg.memory_size) * logical_rows / physical_rows);
    }

    logical_row_group_infos.emplace_back(ChunkMetadata{
        .start_offset = logical_offset,
        .end_offset = logical_offset + logical_rows,
        .memory_size = logical_memory_size,
        .memory_size_available = prg.memory_size_available,
    });
    logical_offset += logical_rows;
  }

  return logical_row_group_infos;
}

int64_t IcebergFormatReader::logical_to_physical(int64_t logical_offset) const {
  if (!sorted_deletions_ || sorted_deletions_->empty()) {
    return logical_offset;
  }
  int64_t physical = logical_offset;
  while (true) {
    auto num_dels = static_cast<int64_t>(
        std::upper_bound(sorted_deletions_->begin(), sorted_deletions_->end(), physical) - sorted_deletions_->begin());
    int64_t new_physical = logical_offset + num_dels;
    if (new_physical == physical) {
      break;
    }
    physical = new_physical;
  }
  return physical;
}

arrow::Result<std::vector<ChunkMetadata>> IcebergFormatReader::get_chunk_metadatas() {
  return logical_row_group_infos_;
}

arrow::Result<std::vector<uint64_t>> IcebergFormatReader::get_rg_column_memsz(int64_t row_group_index) const {
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= logical_row_group_infos_.size()) {
    return arrow::Status::Invalid(fmt::format("Iceberg row group index out of range: {}", row_group_index));
  }
  if (!logical_row_group_infos_[row_group_index].memory_size_available) {
    return arrow::Status::NotImplemented("Iceberg column memory size statistics are not available");
  }
  ARROW_ASSIGN_OR_RAISE(auto physical_sizes, inner_reader_->get_rg_column_memsz(row_group_index));
  return DistributeMemorySizes(logical_row_group_infos_[row_group_index].memory_size, physical_sizes);
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> IcebergFormatReader::get_chunk(const int& row_group_index) {
  // Check if this logical row group has zero rows (e.g. all rows deleted)
  if (row_group_index >= 0 && static_cast<size_t>(row_group_index) < logical_row_group_infos_.size()) {
    const auto& lrg = logical_row_group_infos_[row_group_index];
    if (lrg.start_offset == lrg.end_offset) {
      return arrow::RecordBatch::MakeEmpty(output_schema());
    }
  }

  ARROW_ASSIGN_OR_RAISE(auto batch, inner_reader_->get_chunk(row_group_index));

  if (!deleted_positions_ || deleted_positions_->empty()) {
    return batch;
  }

  // Determine the global physical offset for this row group
  ARROW_ASSIGN_OR_RAISE(auto rg_infos, inner_reader_->get_chunk_metadatas());
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= rg_infos.size()) {
    return arrow::Status::Invalid(fmt::format("Row group index out of range: {}", row_group_index));
  }

  return filter_batch(batch, rg_infos[row_group_index].start_offset);
}

arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> IcebergFormatReader::get_chunks(
    const std::vector<int>& rg_indices_in_file) {
  if (rg_indices_in_file.empty()) {
    return std::vector<std::shared_ptr<arrow::RecordBatch>>{};
  }
  ARROW_ASSIGN_OR_RAISE(auto batches, inner_reader_->get_chunks(rg_indices_in_file));

  if (!deleted_positions_ || deleted_positions_->empty()) {
    return batches;
  }

  ARROW_ASSIGN_OR_RAISE(auto rg_infos, inner_reader_->get_chunk_metadatas());
  int64_t expected_rows = 0;
  for (int rg_idx : rg_indices_in_file) {
    if (rg_idx < 0 || static_cast<size_t>(rg_idx) >= rg_infos.size()) {
      return arrow::Status::Invalid(fmt::format("Row group index out of range: {}", rg_idx));
    }
    expected_rows += static_cast<int64_t>(rg_infos[rg_idx].end_offset - rg_infos[rg_idx].start_offset);
  }
  int64_t decoded_rows = 0;
  for (const auto& batch : batches) {
    if (batch) {
      decoded_rows += batch->num_rows();
    }
  }
  if (decoded_rows != expected_rows) {
    return arrow::Status::Invalid(
        fmt::format("Inner reader decoded {} rows, expected {} across {} requested row groups", decoded_rows,
                    expected_rows, rg_indices_in_file.size()));
  }

  // Carry each physical row group's running offset across decoder batches so
  // both split batches (e.g., multi-chunk Binary columns) and 0-row groups map
  // every row to its exact physical row index for delete filtering.
  std::vector<std::shared_ptr<arrow::RecordBatch>> filtered;
  filtered.reserve(batches.size());
  size_t rg_pos = 0;
  int64_t rg_consumed = 0;
  auto advance_exhausted_rgs = [&]() {
    while (rg_pos < rg_indices_in_file.size()) {
      const auto& info = rg_infos[rg_indices_in_file[rg_pos]];
      const auto rg_rows = static_cast<int64_t>(info.end_offset - info.start_offset);
      if (rg_consumed < rg_rows) {
        break;
      }
      ++rg_pos;
      rg_consumed = 0;
    }
  };

  for (const auto& batch : batches) {
    if (!batch || batch->num_rows() == 0) {
      filtered.push_back(batch);
      continue;
    }
    int64_t in_batch_offset = 0;
    while (in_batch_offset < batch->num_rows()) {
      advance_exhausted_rgs();
      if (rg_pos >= rg_indices_in_file.size()) {
        return arrow::Status::Invalid("Decoded batches exceeded requested physical row-group rows");
      }
      const auto& info = rg_infos[rg_indices_in_file[rg_pos]];
      const auto rg_rows = static_cast<int64_t>(info.end_offset - info.start_offset);
      const int64_t rg_remaining = rg_rows - rg_consumed;
      const int64_t take_rows = std::min(batch->num_rows() - in_batch_offset, rg_remaining);
      const auto physical_offset = info.start_offset + static_cast<uint64_t>(rg_consumed);
      auto slice =
          (in_batch_offset == 0 && take_rows == batch->num_rows()) ? batch : batch->Slice(in_batch_offset, take_rows);
      ARROW_ASSIGN_OR_RAISE(auto fb, filter_batch(slice, physical_offset));
      filtered.push_back(std::move(fb));
      in_batch_offset += take_rows;
      rg_consumed += take_rows;
    }
  }

  return filtered;
}

arrow::Result<std::shared_ptr<arrow::Table>> IcebergFormatReader::take(const std::vector<int64_t>& row_indices) {
  if (row_indices.empty()) {
    return arrow::Table::MakeEmpty(output_schema());
  }

  if (!deleted_positions_ || deleted_positions_->empty()) {
    return inner_reader_->take(row_indices);
  }

  // Map logical indices (post-delete) to physical indices (pre-delete)
  // using the pre-sorted sorted_deletions_ member.
  std::vector<int64_t> physical;
  physical.reserve(row_indices.size());
  for (auto logical_idx : row_indices) {
    physical.push_back(logical_to_physical(logical_idx));
  }

  return inner_reader_->take(physical);
}

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> IcebergFormatReader::read_with_range(
    const uint64_t& start_offset, const uint64_t& end_offset) {
  // Empty range — return immediately (e.g. all rows deleted)
  if (start_offset >= end_offset) {
    ARROW_ASSIGN_OR_RAISE(auto empty_batch, arrow::RecordBatch::MakeEmpty(output_schema()));
    return arrow::RecordBatchReader::Make({empty_batch});
  }

  if (!deleted_positions_ || deleted_positions_->empty()) {
    return inner_reader_->read_with_range(start_offset, end_offset);
  }

  // Map logical range to physical range
  auto physical_start = static_cast<uint64_t>(logical_to_physical(static_cast<int64_t>(start_offset)));
  auto physical_end = (end_offset > start_offset)
                          ? static_cast<uint64_t>(logical_to_physical(static_cast<int64_t>(end_offset) - 1) + 1)
                          : physical_start;

  // Read physical range, then filter deleted rows
  ARROW_ASSIGN_OR_RAISE(auto inner_rbreader, inner_reader_->read_with_range(physical_start, physical_end));
  ARROW_ASSIGN_OR_RAISE(auto table, arrow::Table::FromRecordBatchReader(inner_rbreader.get()));
  ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch());

  ARROW_ASSIGN_OR_RAISE(auto filtered, filter_batch(batch, physical_start));
  return arrow::RecordBatchReader::Make({filtered});
}

std::shared_ptr<arrow::Schema> IcebergFormatReader::get_schema() const { return inner_reader_->get_schema(); }

arrow::Result<std::shared_ptr<FormatReader>> IcebergFormatReader::clone_reader() {
  ARROW_ASSIGN_OR_RAISE(auto cloned_inner, inner_reader_->clone_reader());
  if (!cloned_inner) {
    return arrow::Status::Invalid("Failed to clone inner Parquet reader");
  }

  return std::shared_ptr<FormatReader>(new IcebergFormatReader(
      std::move(cloned_inner), data_file_uri_, properties_, delete_metadata_, deleted_positions_, sorted_deletions_,
      logical_row_group_infos_, needed_columns_, projected_schema_));
}

}  // namespace milvus_storage::iceberg
