// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <arrow/filesystem/filesystem.h>
#include <arrow/record_batch.h>
#include <folly/futures/Future.h>
#include <parquet/properties.h>

#include "milvus-storage/properties.h"
#include "rust-bridge/lib.h"

namespace milvus_storage::parquet {

// Resolves Arrow Parquet prebuffer cache options from Milvus properties,
// applying Arrow's default hole/range limits for zero sentinels and validating
// range_size_limit > hole_size_limit. Shared by both C++ and Rust backends.
arrow::Result<arrow::io::CacheOptions> ResolveParquetCacheOptions(
    const std::shared_ptr<const api::Properties>& properties);

// Resolves prebuffer cache options for the Rust Parquet reader. When
// hole_size_limit is unset (0) on a remote non-Talon-Full filesystem, raises
// the default hole limit up to 8 MiB (capped at range_size_limit / 4) to avoid
// excessive small GETs from page-level take() pruning while leaving local
// filesystems, Talon Full data reads, and the C++ reader unchanged.
arrow::Result<arrow::io::CacheOptions> ResolveRustParquetCacheOptions(
    const std::shared_ptr<const api::Properties>& properties, const arrow::fs::FileSystem* fs);

class RustWriterBridge {
  public:
  static arrow::Result<std::unique_ptr<RustWriterBridge>> Open(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                                               const arrow::Schema& schema,
                                                               const std::string& path,
                                                               const ::parquet::WriterProperties& properties);
  arrow::Status WriteBatch(const arrow::RecordBatch& batch);
  arrow::Status FlushRowGroup();
  uint64_t Tell() const;
  arrow::Result<ffi::ParquetFileSizes> Close(const arrow::KeyValueMetadata& metadata);

  private:
  explicit RustWriterBridge(rust::Box<ffi::RustParquetWriter> writer) : writer_(std::move(writer)) {}
  rust::Box<ffi::RustParquetWriter> writer_;
};

class RustParquetMetadataHandle {
  public:
  explicit RustParquetMetadataHandle(rust::Box<ffi::RustParquetMetadata> metadata) : metadata_(std::move(metadata)) {}

  size_t CacheSize() const;
  arrow::Result<std::shared_ptr<arrow::Schema>> ExportSchema() const;
  std::optional<std::string> GetKVMetaData(const std::string& key) const;
  size_t NumRowGroups() const;
  size_t NumLeafColumns() const;
  std::vector<ffi::ParquetRowGroupStat> RowGroupStats() const;
  arrow::Result<uint64_t> RowGroupCompressedSize(size_t rg_idx, const std::vector<int>& leaf_col_indices) const;
  arrow::Result<std::vector<int64_t>> RowGroupUncompressedSizes(size_t rg_idx) const;
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> ExportColumnStatistics(
      const std::vector<int>& field_indices, const std::vector<int>& leaf_col_indices) const;
  arrow::Result<ffi::ParquetBloomFilterLocation> BloomFilterLocation(size_t rg_idx, size_t leaf_col_idx) const;

  const ffi::RustParquetMetadata& Raw() const { return *metadata_; }

  private:
  rust::Box<ffi::RustParquetMetadata> metadata_;
};

class RustReaderBridge {
  public:
  static arrow::Result<std::shared_ptr<RustReaderBridge>> Open(
      const std::shared_ptr<arrow::fs::FileSystem>& fs,
      const std::string& path,
      const std::shared_ptr<const api::Properties>& properties,
      const std::function<std::string(const std::string&)>& key_retriever,
      uint64_t file_size,
      uint64_t footer_size,
      bool disable_talon_before_open = false);

  static arrow::Result<std::shared_ptr<RustReaderBridge>> OpenWithMetadata(
      const std::shared_ptr<arrow::fs::FileSystem>& fs,
      const std::string& path,
      const std::shared_ptr<const api::Properties>& properties,
      const std::shared_ptr<RustParquetMetadataHandle>& metadata,
      uint64_t file_size,
      uint64_t footer_size);

  static folly::SemiFuture<arrow::Result<std::shared_ptr<RustReaderBridge>>> OpenAsync(
      const std::shared_ptr<arrow::fs::FileSystem>& fs,
      const std::string& path,
      const std::shared_ptr<const api::Properties>& properties,
      const std::function<std::string(const std::string&)>& key_retriever,
      uint64_t file_size,
      uint64_t footer_size,
      bool disable_talon_before_open = false);

  static arrow::Result<std::shared_ptr<RustReaderBridge>> FromRawHandle(uint64_t handle);

  std::shared_ptr<RustParquetMetadataHandle> Metadata() const;

  arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> ReadRowGroups(
      const std::vector<int>& rg_indices, const std::vector<int>& root_col_indices) const;

  folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> ReadRowGroupsAsync(
      const std::vector<int>& rg_indices, const std::vector<int>& root_col_indices) const;

  arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> TakeRows(const std::vector<int64_t>& row_indices,
                                                                    const std::vector<int>& root_col_indices) const;

  folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> TakeRowsAsync(
      const std::vector<int64_t>& row_indices, const std::vector<int>& root_col_indices) const;

  private:
  explicit RustReaderBridge(rust::Box<ffi::RustParquetReader> reader) : reader_(std::move(reader)) {}
  rust::Box<ffi::RustParquetReader> reader_;
};

}  // namespace milvus_storage::parquet
