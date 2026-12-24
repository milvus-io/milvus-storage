// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz
#pragma once

#include "milvus-storage/format/format_reader.h"

namespace milvus_storage::deltalake {

class DeltaTableContext;
struct DeltaFileMetadata;
class BlockingDeltaReadPlan;

class DeltaLakeFormatReader final : public FormatReader, public std::enable_shared_from_this<DeltaLakeFormatReader> {
  public:
  struct MetaTrait {
    struct Payload {
      std::shared_ptr<DeltaTableContext> table;
      // One immutable file bundle per generic cache entry. Table snapshots are
      // shared independently; projections and clones reuse this file's metadata.
      std::shared_ptr<const DeltaFileMetadata> file;
      std::shared_ptr<const api::Properties> properties;
      KeyRetriever key_retriever;
    };
    using Metadata = FormatReaderMetadata<Payload>;
    using MetadataPtr = std::shared_ptr<const Metadata>;
    static std::string cache_key(const api::ColumnGroupFile& file,
                                 const std::shared_ptr<const api::Properties>& properties = nullptr);
    static arrow::Result<MetadataPtr> load_metadata(const api::ColumnGroupFile& file,
                                                    const std::shared_ptr<const api::Properties>& properties,
                                                    const KeyRetriever& key_retriever);
    // Callers must select metadata for this file and effective snapshot via cache_key or load_metadata.
    // The factory uses the selected file and snapshot directly.
    static arrow::Result<std::shared_ptr<DeltaLakeFormatReader>> create_from_metadata(
        MetadataPtr metadata,
        const api::ColumnGroupFile& file,
        const std::shared_ptr<arrow::Schema>& read_schema,
        const std::vector<std::string>& needed_columns,
        const std::string& predicate);
  };

  arrow::Status open() override;
  arrow::Result<std::vector<ChunkMetadata>> get_chunk_metadatas() override;
  arrow::Result<std::vector<uint64_t>> get_rg_column_memsz(int64_t index) const override;
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk(const int& index) override;
  arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks(const std::vector<int>& indices) override;
  arrow::Result<std::shared_ptr<arrow::Table>> take(const std::vector<int64_t>& indices) override;
  arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> read_with_range(const uint64_t& start,
                                                                           const uint64_t& end) override;
  arrow::Result<std::shared_ptr<FormatReader>> clone_reader() override;
  std::shared_ptr<arrow::Schema> get_schema() const override;

  private:
  class RangeReader;

  DeltaLakeFormatReader(MetaTrait::MetadataPtr metadata, std::shared_ptr<BlockingDeltaReadPlan> plan);
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> transform(const std::shared_ptr<arrow::RecordBatch>& batch,
                                                               uint64_t physical_start) const;
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> materialize_rows(int64_t rows) const;

  MetaTrait::MetadataPtr metadata_;
  std::shared_ptr<const DeltaFileMetadata> file_;
  std::shared_ptr<BlockingDeltaReadPlan> plan_;
  std::shared_ptr<arrow::Schema> output_schema_;
  std::shared_ptr<FormatReader> parquet_;
};

}  // namespace milvus_storage::deltalake
