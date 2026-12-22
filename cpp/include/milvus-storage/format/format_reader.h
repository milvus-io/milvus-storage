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

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include <arrow/status.h>
#include <arrow/result.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <folly/futures/Future.h>

#include "milvus-storage/properties.h"
#include "milvus-storage/common/config.h"
#include "milvus-storage/column_groups.h"

namespace milvus_storage {

class ChunkBloomFilter {
  public:
  virtual ~ChunkBloomFilter() = default;

  // A false result rules out the value for every row in the chunk. True allows false positives.
  // The value must be non-null and use a column type supported by the filter.
  [[nodiscard]] virtual arrow::Result<bool> may_contain(const arrow::Scalar& value) const = 0;
};

struct ChunkColumnStatistics {
  // Conservative lower and upper bounds for the chunk's comparable values, in column order.
  // A null pointer indicates that the corresponding bound is unavailable.
  // Floating-point bounds may both be null when NaNs are present or cannot be ruled out.
  std::shared_ptr<arrow::Scalar> min;
  std::shared_ptr<arrow::Scalar> max;
  // Set only when the null count for the chunk's actual rows is known.
  std::optional<uint64_t> null_count;
  // A filter must cover all rows in the chunk. It may also cover additional rows.
  std::shared_ptr<const ChunkBloomFilter> bloom_filter;
};

// Metadata and returned raw AES keys are binary strings. Vortex and C++ Parquet
// accept 16, 24 or 32 bytes and Rust Parquet accepts 16 or 32 bytes.
// Return an empty string if the key is unavailable. C++ Parquet treats thrown
// exceptions as an unavailable key. Vortex reports a generic callback failure.
// Rust Parquet may include std::exception::what() in diagnostics, so never
// include keys or other sensitive data in exception messages.
// Callbacks may run concurrently. Keep external resources alive through all
// derived readers and streams and until all accepted asynchronous requests finish.
// Use bounded timeouts. Do not wait on the storage Tokio runtime or the executor
// performing a synchronous LOB open from within a callback.
using KeyRetriever = std::function<std::string(const std::string&)>;

// Check without copying the key. Malformed values also stay out of shared caches.
inline bool has_writer_encryption_key(const std::shared_ptr<const api::Properties>& properties) {
  if (!properties) {
    return false;
  }
  const auto it = properties->find(PROPERTY_WRITER_ENC_KEY);
  if (it == properties->end()) {
    return false;
  }
  const auto* key = std::get_if<std::string>(&it->second);
  return !key || !key->empty();
}

struct ChunkMetadata {
  using ColumnStatistics = std::unordered_map<std::string, ChunkColumnStatistics>;

  size_t start_offset;
  size_t end_offset;
  uint64_t memory_size;
  // `memory_size` is only a placeholder when this is false. The original
  // statistics failure is intentionally not retained; public estimate APIs
  // return a generic NotImplemented status instead.
  bool memory_size_available = true;
  // Stored bytes for the projected columns of the whole row group, when known.
  std::optional<uint64_t> read_size;
  // Null when the chunk has no available column statistics.
  std::shared_ptr<const ColumnStatistics> column_statistics;

  std::string ToString() const;
};

template <typename Payload>
struct FormatReaderMetadata {
  std::string cache_key;
  std::string path;
  std::shared_ptr<arrow::Schema> file_schema;
  std::vector<ChunkMetadata> row_group_infos;
  uint64_t cache_size = 0;
  Payload payload;
  // False for metadata bound to the credentials of its originating reader.
  bool cacheable = true;
};

/**
 * FormatReader is a reader to read the format file.
 * It exists both blocking and streaming read interfaces.
 * Blocking interface:
 *   - get_chunk
 *   - get_chunks
 *   - take
 * Streaming interface:
 *   - read_with_range
 *
 */
class FormatReader {
  public:
  template <typename ReaderT>
  using MetaTrait = typename ReaderT::MetaTrait;

  template <typename ReaderT>
  using MetadataPtr = typename MetaTrait<ReaderT>::MetadataPtr;

  virtual ~FormatReader() = default;

  // open the format reader, usage to initialize the reader
  // `open` is typically used to open the file's footer.
  [[nodiscard]] virtual arrow::Status open() = 0;

  // Async-shaped version of open. The default implementation runs open() on
  // the caller thread and returns a ready future. Native async readers may override.
  // Therefore the fallback can block before this method returns.
  // FIXME(jiaqizho): Make concrete reader constructors non-public and require
  // shared_ptr-returning factories so shared_from_this() is always valid in native async overrides.
  [[nodiscard]] virtual folly::SemiFuture<arrow::Status> open_async();

  // Return one metadata entry per chunk in the opened input, in chunk order.
  // Offsets are half-open within that input's live rows before query filtering.
  // Column statistics may include columns outside the read projection.
  // This call performs no I/O.
  [[nodiscard]] virtual arrow::Result<std::vector<ChunkMetadata>> get_chunk_metadatas() = 0;

  // Get per-column memory estimates for one row group in physical file schema order.
  // The returned values sum to ChunkMetadata::memory_size.
  [[nodiscard]] virtual arrow::Result<std::vector<uint64_t>> get_rg_column_memsz(int64_t row_group_index) const = 0;

  // get the chunk
  [[nodiscard]] virtual arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk(const int& row_group_index) = 0;

  // get the chunks
  [[nodiscard]] virtual arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks(
      const std::vector<int>& rg_indices_in_file) = 0;

  // take the rows, row_indices MUST be uniqued and sorted
  [[nodiscard]] virtual arrow::Result<std::shared_ptr<arrow::Table>> take(const std::vector<int64_t>& row_indices) = 0;

  // create a streaming reader to read the rows in the range
  //
  // If current format reader support `get_chunk_metadatas`,
  // then the response from the streaming reader should no
  // longer be split from the middle of the row group. Otherwise,
  // there will be an additional memory copy.
  [[nodiscard]] virtual arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> read_with_range(
      const uint64_t& start_offset, const uint64_t& end_offset) = 0;

  // Async version of read_with_range. Must be called on a cloned reader.
  // The default implementation runs the sync method on the caller thread and
  // returns a ready future. Native async readers may override.
  // Concurrent callers must use independent reader state.
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>>
  read_with_range_async(uint64_t start_offset, uint64_t end_offset);

  // Async version of take. Must be called on a cloned reader.
  // The default implementation runs the sync method on the caller thread and
  // returns a ready future. Native async readers may override.
  // row_indices keep the same sorted/unique contract as take().
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> take_async(
      const std::vector<int64_t>& row_indices);

  // clone itself for multi-threading
  // if the reader is not thread-safe, then it should be cloned
  // if the reader is thread-safe, then return itself
  [[nodiscard]] virtual arrow::Result<std::shared_ptr<FormatReader>> clone_reader() = 0;

  // get the file schema of this reader (always derived from file metadata, not projected)
  [[nodiscard]] virtual std::shared_ptr<arrow::Schema> get_schema() const = 0;

  // set a predicate string for filtering (default no-op for formats that don't support it)
  [[nodiscard]] virtual arrow::Status set_predicate(const std::string& /*predicate*/) { return arrow::Status::OK(); }

  // Load reusable file metadata without applying read-time state such as
  // projection or predicate. Only cacheable metadata may be shared through
  // MetadataCache, and only within one filesystem/bucket authorization domain.
  template <typename ReaderT>
  static arrow::Result<MetadataPtr<ReaderT>> load_metadata(const api::ColumnGroupFile& file,
                                                           const std::shared_ptr<const api::Properties>& properties,
                                                           const KeyRetriever& key_retriever);

  // Create a new stateful reader from cached metadata. The file carries
  // manifest-owned values such as file_size and footer_size; read_schema,
  // needed_columns, and predicate are applied here so callers can create
  // independent readers with different projections or filters from the same
  // cached metadata.
  template <typename ReaderT>
  static arrow::Result<std::shared_ptr<ReaderT>> create_from_metadata(MetadataPtr<ReaderT> metadata,
                                                                      const api::ColumnGroupFile& file,
                                                                      const std::shared_ptr<arrow::Schema>& read_schema,
                                                                      const std::vector<std::string>& needed_columns,
                                                                      const std::string& predicate);

  // create format reader
  static arrow::Result<std::shared_ptr<FormatReader>> create(
      const std::shared_ptr<arrow::Schema>& read_schema,
      const std::string& format,
      const api::ColumnGroupFile& file,
      const std::shared_ptr<const api::Properties>& properties,
      const std::vector<std::string>& needed_columns,
      const std::function<std::string(const std::string&)>& key_retriever);

  // Delegate to the format's async factory. Plain formats defer open work until
  // the future is consumed; formats without a native async path keep the
  // synchronous fallback. The shared_ptr result is required because native
  // async readers retain shared ownership while work is in flight.
  static folly::SemiFuture<arrow::Result<std::shared_ptr<FormatReader>>> create_async(
      const std::shared_ptr<arrow::Schema>& read_schema,
      const std::string& format,
      const api::ColumnGroupFile& file,
      const std::shared_ptr<const api::Properties>& properties,
      const std::vector<std::string>& needed_columns,
      const std::function<std::string(const std::string&)>& key_retriever);
};  // class FormatReader

template <typename ReaderT>
concept FormatReaderWithMetadata =
    std::derived_from<ReaderT, FormatReader> && requires(const api::ColumnGroupFile& file,
                                                         const std::shared_ptr<const api::Properties>& properties,
                                                         const KeyRetriever& key_retriever,
                                                         typename ReaderT::MetaTrait::MetadataPtr metadata,
                                                         const api::ColumnGroupFile& metadata_file,
                                                         const std::shared_ptr<arrow::Schema>& read_schema,
                                                         const std::vector<std::string>& needed_columns,
                                                         const std::string& predicate) {
      typename ReaderT::MetaTrait::Payload;
      typename ReaderT::MetaTrait::Metadata;
      typename ReaderT::MetaTrait::MetadataPtr;

      requires std::same_as<typename ReaderT::MetaTrait::Metadata,
                            FormatReaderMetadata<typename ReaderT::MetaTrait::Payload>>;
      requires std::same_as<typename ReaderT::MetaTrait::MetadataPtr,
                            std::shared_ptr<const typename ReaderT::MetaTrait::Metadata>>;

      { ReaderT::MetaTrait::cache_key(file, properties) } -> std::convertible_to<std::string>;
      {
        ReaderT::MetaTrait::load_metadata(file, properties, key_retriever)
      } -> std::same_as<arrow::Result<typename ReaderT::MetaTrait::MetadataPtr>>;
      {
        ReaderT::MetaTrait::create_from_metadata(metadata, metadata_file, read_schema, needed_columns, predicate)
      } -> std::same_as<arrow::Result<std::shared_ptr<ReaderT>>>;
      { metadata->row_group_infos } -> std::same_as<const std::vector<ChunkMetadata>&>;
      { metadata->file_schema } -> std::same_as<const std::shared_ptr<arrow::Schema>&>;
    };

// Identifies formats whose immutable metadata load and reader reconstruction
// both return futures; other formats use the synchronous cache fallback.
template <typename ReaderT>
concept FormatReaderWithAsyncMetadata =
    FormatReaderWithMetadata<ReaderT> && requires(const api::ColumnGroupFile& file,
                                                  const std::shared_ptr<const api::Properties>& properties,
                                                  const KeyRetriever& key_retriever,
                                                  typename ReaderT::MetaTrait::MetadataPtr metadata,
                                                  const std::shared_ptr<arrow::Schema>& read_schema,
                                                  const std::vector<std::string>& needed_columns,
                                                  const std::string& predicate) {
      {
        ReaderT::MetaTrait::load_metadata_async(file, properties, key_retriever)
      } -> std::same_as<folly::SemiFuture<arrow::Result<typename ReaderT::MetaTrait::MetadataPtr>>>;
      {
        ReaderT::MetaTrait::create_from_metadata_async(metadata, file, read_schema, needed_columns, predicate)
      } -> std::same_as<folly::SemiFuture<arrow::Result<std::shared_ptr<ReaderT>>>>;
    };

template <typename ReaderT>
arrow::Result<FormatReader::MetadataPtr<ReaderT>> FormatReader::load_metadata(
    const api::ColumnGroupFile& file,
    const std::shared_ptr<const api::Properties>& properties,
    const KeyRetriever& key_retriever) {
  static_assert(FormatReaderWithMetadata<ReaderT>,
                "ReaderT must derive from FormatReader and define MetaTrait with Payload, Metadata, MetadataPtr, "
                "cache_key, load_metadata, and create_from_metadata.");
  return ReaderT::MetaTrait::load_metadata(file, properties, key_retriever);
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<ReaderT>> FormatReader::create_from_metadata(
    MetadataPtr<ReaderT> metadata,
    const api::ColumnGroupFile& file,
    const std::shared_ptr<arrow::Schema>& read_schema,
    const std::vector<std::string>& needed_columns,
    const std::string& predicate) {
  static_assert(FormatReaderWithMetadata<ReaderT>,
                "ReaderT must derive from FormatReader and define MetaTrait with Payload, Metadata, MetadataPtr, "
                "cache_key, load_metadata, and create_from_metadata.");
  return ReaderT::MetaTrait::create_from_metadata(metadata, file, read_schema, needed_columns, predicate);
}

}  // namespace milvus_storage
