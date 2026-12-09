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

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"

namespace milvus_storage::iceberg {

/// IcebergFormatReader wraps ParquetFormatReader and applies Iceberg
/// positional deletes on top. Delete metadata is stored as JSON in
/// ColumnGroupFile.metadata and parsed at open() time.
class IcebergFormatReader final : public FormatReader {
  public:
  struct MetaTrait {
    struct Payload {
      std::variant<std::monostate,
                   parquet::ParquetFormatReader::MetaTrait::MetadataPtr,
                   parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr>
          data_metadata;
      std::string data_file_uri;
      std::vector<uint8_t> delete_metadata;
      std::shared_ptr<const api::Properties> properties;
      std::shared_ptr<const std::unordered_set<int64_t>> deleted_positions;
      std::shared_ptr<const std::vector<int64_t>> sorted_deletions;
    };

    using Metadata = FormatReaderMetadata<Payload>;
    using MetadataPtr = std::shared_ptr<const Metadata>;

    static std::string cache_key(const api::ColumnGroupFile& file,
                                 const std::shared_ptr<const api::Properties>& properties = nullptr);
    static arrow::Result<MetadataPtr> load_metadata(const api::ColumnGroupFile& file,
                                                    const std::shared_ptr<const api::Properties>& properties,
                                                    const milvus_storage::KeyRetriever& key_retriever);
    static arrow::Result<std::shared_ptr<IcebergFormatReader>> create_from_metadata(
        MetadataPtr metadata,
        const api::ColumnGroupFile& file,
        const std::shared_ptr<arrow::Schema>& read_schema,
        const std::vector<std::string>& needed_columns,
        const std::string& predicate);

 private:
    static arrow::Result<MetadataPtr> load_metadata_impl(const api::ColumnGroupFile& file,
                                                         const std::shared_ptr<const api::Properties>& properties,
                                                         const KeyRetriever& key_retriever);
  };

  IcebergFormatReader(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                      const std::string& resolved_path,
                      const std::string& data_file_uri,
                      const std::vector<uint8_t>& delete_metadata,
                      const std::shared_ptr<const api::Properties>& properties,
                      const std::vector<std::string>& needed_columns,
                      const std::function<std::string(const std::string&)>& key_retriever);

  [[nodiscard]] arrow::Status open() override;
  [[nodiscard]] arrow::Result<std::vector<ChunkMetadata>> get_chunk_metadatas() override;
  [[nodiscard]] arrow::Result<std::vector<uint64_t>> get_rg_column_memsz(int64_t row_group_index) const override;
  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk(const int& row_group_index) override;
  [[nodiscard]] arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks(
      const std::vector<int>& rg_indices_in_file) override;
  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::Table>> take(const std::vector<int64_t>& row_indices) override;
  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> read_with_range(
      const uint64_t& start_offset, const uint64_t& end_offset) override;
  [[nodiscard]] arrow::Result<std::shared_ptr<FormatReader>> clone_reader() override;

  [[nodiscard]] std::shared_ptr<arrow::Schema> get_schema() const override;

  private:
  arrow::Status open_impl();
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk_impl(const int& row_group_index);
  arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks_impl(
      const std::vector<int>& rg_indices_in_file);
  arrow::Result<std::shared_ptr<arrow::Table>> take_impl(const std::vector<int64_t>& row_indices);
  arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> read_with_range_impl(const uint64_t& start_offset,
                                                                                const uint64_t& end_offset);

  /// Parse delete metadata JSON and read positional delete files.
  [[nodiscard]] arrow::Result<std::shared_ptr<const std::unordered_set<int64_t>>> load_positional_deletes() const;

  /// Filter a RecordBatch by removing rows at deleted positions.
  /// chunk_start is the global physical offset of the first row in the batch.
  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatch>> filter_batch(
      const std::shared_ptr<arrow::RecordBatch>& batch, size_t chunk_start);

  /// Build the schema produced by this reader's projection.
  [[nodiscard]] static arrow::Result<std::shared_ptr<arrow::Schema>> build_projected_schema(
      const std::shared_ptr<arrow::Schema>& file_schema, const std::vector<std::string>& needed_columns);

  [[nodiscard]] std::shared_ptr<arrow::Schema> output_schema() const;

  /// Constructor for clone_reader().
  IcebergFormatReader(std::shared_ptr<FormatReader> inner,
                      const std::string& data_file_uri,
                      const std::shared_ptr<const api::Properties>& properties,
                      std::vector<uint8_t> delete_metadata,
                      std::shared_ptr<const std::unordered_set<int64_t>> deleted_positions,
                      std::shared_ptr<const std::vector<int64_t>> sorted_deletions,
                      std::vector<ChunkMetadata> logical_row_group_infos,
                      std::vector<std::string> needed_columns,
                      std::shared_ptr<arrow::Schema> projected_schema);

  /// Build logical row group infos from physical row groups + deletion set.
  [[nodiscard]] static arrow::Result<std::vector<ChunkMetadata>> build_logical_row_group_infos(
      const std::vector<ChunkMetadata>& physical_row_group_infos, const std::vector<int64_t>& sorted_deletions);

  /// Map a logical row offset to a physical row offset, accounting for deletions.
  int64_t logical_to_physical(int64_t logical_offset) const;

  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::string resolved_path_;
  std::function<std::string(const std::string&)> key_retriever_;
  std::shared_ptr<FormatReader> inner_reader_;
  std::string data_file_uri_;
  std::vector<uint8_t> delete_metadata_;
  std::shared_ptr<const api::Properties> properties_;
  std::vector<std::string> needed_columns_;
  std::shared_ptr<arrow::Schema> projected_schema_;

  // Populated during open(), shared across clones. Read-only after open().
  std::shared_ptr<const std::unordered_set<int64_t>> deleted_positions_;

  // Sorted deletion positions for efficient logical→physical mapping.
  std::shared_ptr<const std::vector<int64_t>> sorted_deletions_;

  // Logical row group infos (post-deletion offsets) returned by get_chunk_metadatas().
  std::vector<ChunkMetadata> logical_row_group_infos_;
};

}  // namespace milvus_storage::iceberg
