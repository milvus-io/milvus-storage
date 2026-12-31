// Copyright 2026 Zilliz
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
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>

#include "milvus-storage/format/footer_bundle.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/properties.h"

namespace milvus_storage::parquet {

class RustParquetMetadataHandle;
class RustReaderBridge;

class ParquetRustFormatReader final : public FormatReader,
                                      public std::enable_shared_from_this<ParquetRustFormatReader> {
  public:
  struct MetaTrait {
    struct Payload {
      std::shared_ptr<arrow::fs::FileSystem> fs;
      std::shared_ptr<RustParquetMetadataHandle> rust_metadata;
      std::shared_ptr<const api::Properties> properties;
      milvus_storage::KeyRetriever key_retriever;
      uint64_t file_size = 0;
    };

    using Metadata = FormatReaderMetadata<Payload>;
    using MetadataPtr = std::shared_ptr<const Metadata>;

    static std::string cache_key(const api::ColumnGroupFile& file,
                                 const std::shared_ptr<const api::Properties>& properties = nullptr);
    static arrow::Result<MetadataPtr> load_metadata_from_footer(
        const api::ColumnGroupFile& file,
        const FooterBytes& footer,
        const std::shared_ptr<const api::Properties>& properties,
        const milvus_storage::KeyRetriever& key_retriever);
    static arrow::Result<MetadataPtr> load_metadata(const api::ColumnGroupFile& file,
                                                    const std::shared_ptr<const api::Properties>& properties,
                                                    const milvus_storage::KeyRetriever& key_retriever);
    static folly::SemiFuture<arrow::Result<MetadataPtr>> load_metadata_async(
        const api::ColumnGroupFile& file,
        const std::shared_ptr<const api::Properties>& properties,
        const milvus_storage::KeyRetriever& key_retriever);
    static arrow::Result<std::shared_ptr<ParquetRustFormatReader>> create_from_metadata(
        MetadataPtr metadata,
        const api::ColumnGroupFile& file,
        const std::shared_ptr<arrow::Schema>& read_schema,
        const std::vector<std::string>& needed_columns,
        const std::string& predicate);
    static folly::SemiFuture<arrow::Result<std::shared_ptr<ParquetRustFormatReader>>> create_from_metadata_async(
        MetadataPtr metadata,
        const api::ColumnGroupFile& file,
        const std::shared_ptr<arrow::Schema>& read_schema,
        const std::vector<std::string>& needed_columns,
        const std::string& predicate);

 private:
    static arrow::Result<MetadataPtr> create_metadata_from_reader(
        const std::shared_ptr<ParquetRustFormatReader>& reader, const api::ColumnGroupFile& file);
  };

  ParquetRustFormatReader(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                          const std::string& path,
                          const std::shared_ptr<const milvus_storage::api::Properties>& properties,
                          const std::vector<std::string>& needed_columns,
                          const std::function<std::string(const std::string&)>& key_retriever,
                          uint64_t file_size = 0,
                          uint64_t footer_size = 0,
                          bool disable_talon_before_open = false);

  ~ParquetRustFormatReader() override;

  [[nodiscard]] arrow::Status open() override;
  [[nodiscard]] folly::SemiFuture<arrow::Status> open_async() override;

  [[nodiscard]] arrow::Result<std::vector<ChunkMetadata>> get_chunk_metadatas() override;

  [[nodiscard]] arrow::Result<std::vector<uint64_t>> get_rg_column_memsz(int64_t row_group_index) const override;

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk(const int& row_group_index) override;

  [[nodiscard]] arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks(
      const std::vector<int>& rg_indices_in_file) override;

  [[nodiscard]] arrow::Result<std::vector<int>> get_chunk_indices(const std::vector<int64_t>& row_indices);

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::Table>> take(const std::vector<int64_t>& row_indices) override;

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> read_with_range(
      const uint64_t& start_offset, const uint64_t& end_offset) override;

  [[nodiscard]] arrow::Result<std::shared_ptr<FormatReader>> clone_reader() override;

  [[nodiscard]] folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> read_with_range_async(
      uint64_t start_offset, uint64_t end_offset) override;

  [[nodiscard]] folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> take_async(
      const std::vector<int64_t>& row_indices) override;

  [[nodiscard]] std::shared_ptr<arrow::Schema> get_schema() const override;

  private:
  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::Table>> get_chunks_internal(
      const std::vector<int>& rg_indices_in_file);

  [[nodiscard]] arrow::Status finish_open(std::shared_ptr<RustReaderBridge> rust_reader);

  [[nodiscard]] arrow::Status load_statistics(const RustParquetMetadataHandle& metadata,
                                              const arrow::Schema& schema,
                                              std::vector<ChunkMetadata>& chunks) const;

  [[nodiscard]] arrow::Status set_needed_columns(const std::vector<std::string>& needed_columns);

  ParquetRustFormatReader(const ParquetRustFormatReader& other, std::shared_ptr<RustReaderBridge> rust_reader);

  std::string path_;
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<const milvus_storage::api::Properties> properties_;
  std::vector<std::string> needed_columns_;
  std::function<std::string(const std::string&)> key_retriever_;
  uint64_t file_size_ = 0;
  uint64_t footer_size_ = 0;
  bool disable_talon_before_open_ = false;

  // init after open()/open_async()
  std::vector<int> projected_leaf_column_indices_;
  std::vector<int> projected_root_column_indices_;
  std::vector<ChunkMetadata> row_group_infos_;
  std::shared_ptr<RustReaderBridge> rust_reader_;
  std::shared_ptr<RustParquetMetadataHandle> rust_metadata_;
};  // ParquetRustFormatReader

}  // namespace milvus_storage::parquet
