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

#include "milvus-storage/format/parquet/parquet_format_reader.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <arrow/buffer.h>
#include <arrow/io/caching.h>
#include <arrow/record_batch.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/table_builder.h>
#include <arrow/type.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/endian.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/util/ubsan.h>
#include <fmt/format.h>
#include <folly/futures/Promise.h>
#include <parquet/arrow/schema.h>
#include <parquet/bloom_filter.h>
#include <parquet/bloom_filter_reader.h>
#include <parquet/exception.h>
#include <parquet/file_reader.h>
#include <parquet/metadata.h>
#include <parquet/statistics.h>
#include <parquet/type_fwd.h>

#include "format/parquet/parquet_common.h"
#include "milvus-storage/format/footer_bundle.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/macro.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"
#include "milvus-storage/format/parquet/folly_arrow_executor.h"
#include "milvus-storage/format/parquet/key_retriever.h"
#include "tracing/runtime.h"

namespace milvus_storage::parquet {

static constexpr int64_t kParquetFooterTrailerSize = 8;
static constexpr int64_t kParquetMagicSize = 4;
static constexpr char kParquetMagic[] = "PAR1";
static constexpr char kParquetEncryptedMagic[] = "PARE";
// Arrow 17 starts native open with min(file_size, 64 KiB), even for a smaller footer.
static constexpr int64_t kArrowFooterReadSize = 64 * 1024;

using FooterBuffer = ParquetFormatReader::MetaTrait::FooterBuffer;

static arrow::Result<ChunkColumnStatistics> read_parquet_column_statistics(::parquet::ParquetFileReader& reader,
                                                                           const ::parquet::RowGroupMetaData& row_group,
                                                                           int row_group_index,
                                                                           int leaf_column_index,
                                                                           const arrow::Field& field,
                                                                           const std::string& path,
                                                                           const bool load_bloom_filter) {
  ChunkColumnStatistics result;
  const auto& type = field.type();
  bool reading_bloom_filter = false;
  try {
    const auto column = row_group.ColumnChunk(leaf_column_index);
    const auto statistics = column->statistics();
    if (statistics && statistics->HasNullCount()) {
      const auto count = statistics->null_count();
      if (count < 0 || count > row_group.num_rows()) {
        return arrow::Status::Invalid("Invalid Parquet null count for column ", field.name(), " in ", path);
      }
      result.null_count = static_cast<uint64_t>(count);
    }
    if (statistics && statistics->HasMinMax()) {
      std::shared_ptr<arrow::Scalar> min, max;
      const auto status = ::parquet::arrow::StatisticsAsScalars(*statistics, &min, &max);
      if (!status.IsNotImplemented()) {
        ARROW_RETURN_NOT_OK(status);
        if (min && min->is_valid && min->type->Equals(type)) {
          result.min = std::move(min);
        }
        if (max && max->is_valid && max->type->Equals(type)) {
          result.max = std::move(max);
        }
      }
    }
    // Arrow 17 also rejects encrypted column filters when there is no file decryptor.
    if (load_bloom_filter && column->bloom_filter_offset() && !column->crypto_metadata()) {
      reading_bloom_filter = true;
      const auto filters = reader.GetBloomFilterReader().RowGroup(row_group_index);
      // Will do IO if the bloom filter exists and needs to be read.
      auto filter = filters ? filters->GetColumnBloomFilter(leaf_column_index) : nullptr;
      if (filter) {
        result.bloom_filter = std::make_shared<internal::ParquetChunkBloomFilter>(std::move(filter), type);
      }
    }
    return result;
  } catch (const ::parquet::ParquetStatusException& e) {
    // Bloom filters are optional. Keep the column statistics collected above
    // when Arrow reports NotImplemented while reading a filter.
    if (reading_bloom_filter && e.status().IsNotImplemented()) {
      return result;
    }
    return e.status();
  } catch (const ::parquet::ParquetException& e) {
    return arrow::Status::Invalid("Failed to read Parquet statistics for column ", field.name(), " in ", path, ": ",
                                  e.what());
  }
}

// The caller has already checked that the eight-byte trailer is present.
static uint32_t parquet_metadata_length(std::string_view tail) {
  return arrow::bit_util::FromLittleEndian(
      arrow::util::SafeLoadAs<uint32_t>(reinterpret_cast<const uint8_t*>(tail.data()) + tail.size() - 8));
}

static arrow::Result<std::shared_ptr<::parquet::FileMetaData>> parse_plaintext_footer(const FooterBytes& footer) {
  std::string_view tail = footer.bytes;
  if (tail.size() < 8 || !tail.ends_with("PAR1") || footer.file_size < tail.size() + 4 ||
      footer.file_size > INT64_MAX) {
    return arrow::Status::Invalid("Invalid plaintext Parquet footer trailer or file size");
  }
  auto len = parquet_metadata_length(tail);
  if (len == 0 || len != tail.size() - 8) {
    return arrow::Status::Invalid("Invalid Parquet metadata length");
  }
  try {
    auto metadata = ::parquet::FileMetaData::Make(tail.data(), &len);
    if (metadata->is_encryption_algorithm_set() || len != tail.size() - 8) {
      return arrow::Status::Invalid("Encrypted or invalid Parquet file metadata");
    }
    for (int i = 0; i < metadata->num_row_groups(); ++i) {
      auto group = metadata->RowGroup(i);
      for (int j = 0; j < group->num_columns(); ++j) {
        if (group->ColumnChunk(j)->crypto_metadata()) {
          return arrow::Status::Invalid("Encrypted Parquet column chunk");
        }
      }
    }
    return metadata;
  } catch (const std::exception& e) {
    return arrow::Status::Invalid("Invalid Parquet footer: ", e.what());
  }
}

static arrow::Result<std::vector<ChunkMetadata>> create_row_group_infos_from_metadata(
    const std::shared_ptr<::parquet::FileMetaData>& metadata,
    const std::vector<int>& column_indices,
    const std::string& path,
    bool* has_column_keys,
    std::vector<ChunkMetadata> row_group_infos = {});
static arrow::Result<::parquet::ArrowReaderProperties> make_arrow_reader_properties(
    const std::shared_ptr<const milvus_storage::api::Properties>& properties);
static arrow::Status open_parquet_with_footer(::parquet::arrow::FileReaderBuilder& builder,
                                              const std::shared_ptr<arrow::io::RandomAccessFile>& file,
                                              const ::parquet::ReaderProperties& reader_props,
                                              uint64_t file_size,
                                              const std::shared_ptr<arrow::Buffer>& cached_footer);
static arrow::Future<std::shared_ptr<arrow::Buffer>> read_footer_range_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    int64_t position,
    int64_t nbytes,
    const std::shared_ptr<arrow::internal::Executor>& executor);
static arrow::Future<std::shared_ptr<::parquet::FileMetaData>> read_footer_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    int64_t file_size,
    int64_t footer_size,
    ::parquet::ReaderProperties reader_properties,
    const std::shared_ptr<arrow::internal::Executor>& executor,
    std::shared_ptr<FooterBuffer> raw_footer_out);

template <typename ArrowFuture, typename T = typename ArrowFuture::SyncType>
static folly::SemiFuture<T> bridge_arrow_future(
    ArrowFuture arrow_future, std::shared_ptr<arrow::internal::Executor> executor_keep_alive = nullptr) {
  // Arrow defines SyncType as Status for Future<> and Result<V> for Future<V>.
  // The optional executor is retained only for callers whose Arrow work uses
  // a short-lived adapter; it does not affect continuation scheduling here.
  folly::Promise<T> promise;
  auto semi_future = promise.getSemiFuture();
  arrow_future.AddCallback(
      [promise = std::move(promise), executor_keep_alive = std::move(executor_keep_alive)](const T& result) mutable {
        (void)executor_keep_alive;
        promise.setValue(result);
      });
  return semi_future;
}

// Arrow 17's TransferAlways drops Executor::Spawn failures after a DCHECK.
// Keep provider callbacks limited to enqueueing and propagate rejection through
// the transferred Future instead of leaving the open chain without a producer.
template <typename ArrowFuture, typename T = typename ArrowFuture::SyncType>
static ArrowFuture transfer_arrow_future(ArrowFuture arrow_future,
                                         const std::shared_ptr<arrow::internal::Executor>& executor) {
  auto transferred = ArrowFuture::Make();
  try {
    arrow_future.AddCallback([transferred, executor](const T& result) mutable {
      arrow::Status spawn_status;
      try {
        spawn_status =
            executor->Spawn([transferred, result]() mutable { transferred.MarkFinished(std::move(result)); });
      } catch (const std::bad_alloc& e) {
        transferred.MarkFinished(arrow::Status::OutOfMemory("Failed to transfer Arrow future: ", e.what()));
        return;
      } catch (const std::exception& e) {
        transferred.MarkFinished(arrow::Status::UnknownError("Failed to transfer Arrow future: ", e.what()));
        return;
      } catch (...) {
        transferred.MarkFinished(arrow::Status::UnknownError("Unknown exception while transferring Arrow future"));
        return;
      }
      if (!spawn_status.ok()) {
        transferred.MarkFinished(std::move(spawn_status));
      }
    });
  } catch (const std::bad_alloc& e) {
    transferred.MarkFinished(arrow::Status::OutOfMemory("Failed to register Arrow future transfer: ", e.what()));
  } catch (const std::exception& e) {
    transferred.MarkFinished(arrow::Status::UnknownError("Failed to register Arrow future transfer: ", e.what()));
  } catch (...) {
    transferred.MarkFinished(arrow::Status::UnknownError("Unknown exception while registering Arrow future transfer"));
  }
  return transferred;
}

static arrow::Result<std::vector<ChunkMetadata>> try_build_row_group_infos(
    const std::shared_ptr<::parquet::FileMetaData>& metadata) {
  auto key_value_metadata = metadata->key_value_metadata();
  if (!key_value_metadata) {
    return std::vector<ChunkMetadata>{};
  }
  auto row_group_meta_result = key_value_metadata->Get(ROW_GROUP_META_KEY);
  if (!row_group_meta_result.ok()) {
    return std::vector<ChunkMetadata>{};
  }
  return internal::try_build_row_group_infos_from_kv(row_group_meta_result.ValueOrDie());
}

static arrow::Result<std::vector<ChunkMetadata>> create_row_group_infos_from_metadata(
    const std::shared_ptr<::parquet::FileMetaData>& metadata,
    const std::vector<int>& column_indices,
    const std::string& path,
    bool* has_column_keys,
    std::vector<ChunkMetadata> row_group_infos) {
  // Keep the existing row-group memory estimate as the total-size anchor: prefer
  // Milvus private metadata when available, otherwise fall back to the Parquet
  // footer's total byte size.
  if (!metadata) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file metadata for file: {}", path));
  }

  // Reuse cached row ranges and memory sizes, or build them from file metadata.
  if (row_group_infos.empty()) {
    ARROW_ASSIGN_OR_RAISE(row_group_infos, try_build_row_group_infos(metadata));
  }
  if (row_group_infos.empty()) {
    // use the parquet file metadata to build row group infos
    const int num_rgs = metadata->num_row_groups();
    row_group_infos.reserve(static_cast<size_t>(num_rgs));
    size_t offset = 0;
    for (int i = 0; i < num_rgs; ++i) {
      auto row_group_meta = metadata->RowGroup(i);
      const auto num_rows = row_group_meta->num_rows();
      const auto total_byte_size = row_group_meta->total_byte_size();
      if (num_rows < 0 || total_byte_size < 0) {
        return arrow::Status::Invalid(
            fmt::format("Parquet row-group stats are negative. [path={}, row_group={}]", path, i));
      }
      if (static_cast<size_t>(num_rows) > std::numeric_limits<size_t>::max() - offset) {
        return arrow::Status::Invalid(
            fmt::format("Parquet row-group row count exceeds size_t range. [path={}, row_group={}]", path, i));
      }
      row_group_infos.emplace_back(ChunkMetadata{
          .start_offset = offset,
          .end_offset = offset + static_cast<size_t>(num_rows),
          .memory_size = static_cast<uint64_t>(total_byte_size),
      });
      offset += static_cast<size_t>(num_rows);
    }
  }

  if (row_group_infos.size() != static_cast<size_t>(metadata->num_row_groups())) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row-group metadata count does not match the footer. [path={}]", path));
  }
  for (size_t i = 0; i < row_group_infos.size(); ++i) {
    const auto row_group = metadata->RowGroup(static_cast<int>(i));
    // Private row-group metadata drives chunk planning, so its row counts must
    // agree with the real Parquet row groups. Otherwise reads either run past the
    // decoded batches or silently return wrong/missing rows.
    const int64_t actual_rows = row_group->num_rows();
    const auto& info = row_group_infos[i];
    if (actual_rows < 0 || info.end_offset < info.start_offset ||
        info.end_offset - info.start_offset != static_cast<uint64_t>(actual_rows)) {
      return arrow::Status::Invalid(
          fmt::format("Parquet row-group metadata row count does not match the footer. "
                      "[path={}, row_group={}, metadata_rows={}, footer_rows={}]",
                      path, i, info.end_offset - info.start_offset, actual_rows));
    }
    uint64_t bytes = 0;
    for (int column_index : column_indices) {
      // ColumnChunk can request a separate column key even on a cache hit.
      std::unique_ptr<::parquet::ColumnChunkMetaData> column;
      PARQUET_CATCH_NOT_OK(column = row_group->ColumnChunk(column_index));
      if (has_column_keys && !*has_column_keys) {
        const auto crypto = column->crypto_metadata();
        *has_column_keys = crypto && !crypto->encrypted_with_footer_key();
      }
      const auto size = column->total_compressed_size();
      if (size < 0 || static_cast<uint64_t>(size) > std::numeric_limits<uint64_t>::max() - bytes) {
        return arrow::Status::Invalid("Invalid Parquet projected column byte size");
      }
      bytes += static_cast<uint64_t>(size);
    }
    row_group_infos[i].read_size = bytes;
  }
  return row_group_infos;
}

ParquetFormatReader::ParquetFormatReader(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                         const std::string& path,
                                         const std::shared_ptr<const milvus_storage::api::Properties>& properties,
                                         const std::vector<std::string>& needed_columns,
                                         const std::function<std::string(const std::string&)>& key_retriever,
                                         uint64_t file_size,
                                         uint64_t footer_size,
                                         bool disable_talon_before_open)
    : path_(path),
      fs_(fs),
      schema_(nullptr),
      properties_(properties),
      needed_columns_(needed_columns),
      key_retriever_(key_retriever),
      file_size_(file_size),
      footer_size_(footer_size),
      disable_talon_before_open_(disable_talon_before_open),
      file_reader_(nullptr) {}

static ::parquet::ReaderProperties make_reader_properties(
    const std::function<std::string(const std::string&)>& key_retriever) {
  ::parquet::ReaderProperties reader_props = ::parquet::default_reader_properties();
  if (key_retriever) {
    reader_props.file_decryption_properties(::parquet::FileDecryptionProperties::Builder()
                                                .key_retriever(std::make_shared<KeyRetriever>(key_retriever))
                                                ->plaintext_files_allowed()
                                                ->build());
  }
  return reader_props;
}

static arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> open_parquet_input_file(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& path,
    const uint64_t file_size,
    const bool disable_talon_before_open) {
  std::shared_ptr<arrow::io::RandomAccessFile> file;
  if (file_size > 0) {
    // Supply the known size so S3 can skip HEAD, including on cache hits.
    arrow::fs::FileInfo info(path, arrow::fs::FileType::File);
    info.set_size(static_cast<int64_t>(file_size));
    ARROW_ASSIGN_OR_RAISE(file, fs->OpenInputFile(info));
  } else {
    ARROW_ASSIGN_OR_RAISE(file, fs->OpenInputFile(path));
  }
  if (disable_talon_before_open) {
    (void)talon::internal::ControlTalonForFile(file.get(), false);
  }
  return file;
}

static arrow::Result<std::shared_ptr<::parquet::arrow::FileReader>> create_parquet_file_reader(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& file_path,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    std::shared_ptr<::parquet::FileMetaData> metadata,
    const std::shared_ptr<arrow::Buffer>& cached_footer,
    uint64_t& file_size,
    uint64_t footer_size,
    bool disable_talon_before_open = false,
    const std::shared_ptr<FooterBuffer>& raw_footer_out = nullptr) {
  std::unique_ptr<::parquet::arrow::FileReader> result;

  ::parquet::arrow::FileReaderBuilder builder;
  auto reader_props = make_reader_properties(key_retriever);
  ARROW_ASSIGN_OR_RAISE(auto arrow_reader_props, make_arrow_reader_properties(properties));
  if (key_retriever) {
    // Encrypted Parquet needs the parquet reader to initialize decryptors from
    // its own footer read path. Passing caller-supplied FileMetaData can leave
    // page decryptors incomplete.
    metadata = nullptr;
  }

  ARROW_ASSIGN_OR_RAISE(auto parquet_file,
                        open_parquet_input_file(fs, file_path, file_size, disable_talon_before_open));
  const bool try_plain_footer = !key_retriever && !metadata && file_size > 0 && footer_size > 0;
  if (raw_footer_out && !file_size) {
    ARROW_ASSIGN_OR_RAISE(file_size, parquet_file->GetSize());
  }
  if (try_plain_footer || (key_retriever && raw_footer_out)) {
    // A null executor selects synchronous reads. Only the plaintext hint is
    // optional, so preserve its native fallback on a failed prefetch.
    auto prefetched = read_footer_async(parquet_file, file_size, footer_size, reader_props, nullptr, raw_footer_out);
    if (key_retriever) {
      ARROW_RETURN_NOT_OK(prefetched.status());
    } else {
      metadata = prefetched.MoveResult().ValueOr(nullptr);
    }
  }

  if (metadata) {
    ARROW_RETURN_NOT_OK(builder.Open(parquet_file, reader_props, metadata));
  } else {
    ARROW_RETURN_NOT_OK(open_parquet_with_footer(builder, parquet_file, reader_props, file_size,
                                                 raw_footer_out ? *raw_footer_out : cached_footer));
  }
  ARROW_RETURN_NOT_OK(
      builder.memory_pool(arrow::default_memory_pool())->properties(arrow_reader_props)->Build(&result));
  // Also applies on cache hits, where metadata was injected and no footer was read.
  (void)talon::internal::ControlTalonForFile(parquet_file.get(), false);
  return std::shared_ptr<::parquet::arrow::FileReader>(std::move(result));
}

static arrow::Result<::parquet::ArrowReaderProperties> make_arrow_reader_properties(
    const std::shared_ptr<const milvus_storage::api::Properties>& properties) {
  auto arrow_reader_props = ::parquet::default_arrow_reader_properties();
  arrow_reader_props.set_batch_size(INT64_MAX);
  arrow_reader_props.set_pre_buffer(true);
  // Arrow's reader defaults to a lazy cache. It fetches coalesced ranges on demand,
  // including all ranges requested by WhenBuffered for a row group.
  // An eager cache requests the same ranges together when PreBuffer is called.
  ARROW_ASSIGN_OR_RAISE(auto cache_options, ResolveParquetCacheOptions(properties));
  arrow_reader_props.set_cache_options(cache_options);
  return arrow_reader_props;
}

std::string ParquetFormatReader::MetaTrait::cache_key(const api::ColumnGroupFile& file,
                                                      const std::shared_ptr<const api::Properties>& /*properties*/) {
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);

  std::string key = fmt::format("parquet:path={};file_size={};footer_size={}", file.path, file_size, footer_size);
  auto metadata_it = file.properties.find(api::kPropertyMetadata);
  if (metadata_it != file.properties.end()) {
    key += fmt::format(";metadata_size={};metadata={}", metadata_it->second.size(), metadata_it->second);
  }
  return key;
}

arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr> ParquetFormatReader::MetaTrait::create_metadata_from_reader(
    const std::shared_ptr<ParquetFormatReader>& reader,
    const api::ColumnGroupFile& file,
    std::shared_ptr<Metadata> metadata) {
  if (!reader) {
    return arrow::Status::Invalid("Cannot create parquet metadata from an unopened reader");
  }
  if (!reader->schema_) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file schema. [path={}]", reader->path_));
  }
  if (!reader->file_reader_ || !reader->file_reader_->parquet_reader()) {
    return arrow::Status::Invalid("Cannot create parquet metadata from an unopened reader");
  }
  auto parquet_metadata = reader->file_reader_->parquet_reader()->metadata();
  if (!parquet_metadata) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file metadata. [path={}]", reader->path_));
  }

  metadata->cache_key = cache_key(file, reader->properties_);
  metadata->path = reader->path_;
  metadata->file_schema = reader->schema_;
  metadata->row_group_infos = reader->row_group_infos_;
  // Read sizes depend on the reader's projection, not just the cached file.
  for (auto& info : metadata->row_group_infos) {
    info.read_size.reset();
  }
  metadata->payload.fs = reader->fs_;
  metadata->payload.properties = reader->properties_;
  metadata->payload.key_retriever = reader->key_retriever_;
  metadata->payload.file_size = reader->file_size_;
  metadata->payload.has_column_keys = reader->has_column_keys_;
  if (reader->key_retriever_) {
    // Arrow 17 stores the file decryptor in FileMetaData. SerializedFile::Close
    // wipes its keys, so sharing it can break page reads in another live reader.
    // Supplying FileMetaData also skips native decryptor initialization. Replay
    // the raw footer instead so each reader owns its decryption state.
    if (!metadata->payload.footer_buffer) {
      return arrow::Status::Invalid("Missing raw Parquet footer after metadata load. [path=", reader->path_, "]");
    }
    metadata->cache_size = metadata->payload.footer_buffer->size();
  } else {
    metadata->cache_size = parquet_metadata->size();
    metadata->payload.parquet_metadata = std::move(parquet_metadata);
  }

  MetadataPtr metadata_ptr = std::move(metadata);
  return metadata_ptr;
}

folly::SemiFuture<arrow::Result<FooterBytes>> ParquetFormatReader::MetaTrait::extract_footer_async(
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties,
    uint64_t max_bytes,
    uint64_t known_file_size) {
  return folly::makeSemiFuture().deferExValue(
      [path, properties, max_bytes, known_file_size](folly::Executor::KeepAlive<> executor,
                                                     folly::Unit) -> folly::SemiFuture<arrow::Result<FooterBytes>> {
        using FooterFuture = arrow::Future<FooterBytes>;
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_executor, MakeFollyArrowExecutor(std::move(executor)));
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, path));
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(path));

        std::shared_ptr<arrow::io::RandomAccessFile> file;
        arrow::Future<int64_t> size_future;
        if (known_file_size > 0 && known_file_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          arrow::fs::FileInfo info(uri.key, arrow::fs::FileType::File);
          info.set_size(static_cast<int64_t>(known_file_size));
          FOLLY_ARROW_ASSIGN_OR_RAISE(file, fs->OpenInputFile(info));
          size_future = arrow::Future<int64_t>::MakeFinished(static_cast<int64_t>(known_file_size));
        } else {
          FOLLY_ARROW_ASSIGN_OR_RAISE(file, fs->OpenInputFile(uri.key));
          if (auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(file.get())) {
            size_future = transfer_arrow_future(async_file->GetSizeAsync(), arrow_executor);
          } else {
            FOLLY_ARROW_ASSIGN_OR_RAISE(auto submitted,
                                        file->io_context().executor()->Submit([file] { return file->GetSize(); }));
            size_future = transfer_arrow_future(std::move(submitted), arrow_executor);
          }
        }

        auto footer_future =
            size_future.Then([file, max_bytes, arrow_executor](const int64_t size) mutable -> FooterFuture {
              if (size < 12) {
                return FooterFuture::MakeFinished(arrow::Status::Invalid("File too small for Parquet trailer"));
              }
              const auto probe = std::min<int64_t>(size, 64 * 1024);
              return read_footer_range_async(file, size - probe, probe, arrow_executor)
                  .Then([file, size, probe, max_bytes,
                         arrow_executor](const std::shared_ptr<arrow::Buffer>& buffer) mutable -> FooterFuture {
                    if (!buffer || buffer->size() != probe) {
                      return FooterFuture::MakeFinished(arrow::Status::Invalid("Missing plaintext PAR1 trailer"));
                    }
                    std::string_view tail(*buffer);
                    if (!tail.ends_with("PAR1")) {
                      return FooterFuture::MakeFinished(arrow::Status::Invalid("Missing plaintext PAR1 trailer"));
                    }
                    const auto len = parquet_metadata_length(tail);
                    const auto bytes = static_cast<int64_t>(len) + 8;
                    if (!len || len > size - 12 || static_cast<uint64_t>(bytes) > max_bytes) {
                      return FooterFuture::MakeFinished(arrow::Status::Invalid("Parquet footer length out of bounds"));
                    }
                    if (bytes <= probe) {
                      return FooterFuture::MakeFinished(
                          FooterBytes{static_cast<uint64_t>(size), std::string(tail.substr(tail.size() - bytes))});
                    }
                    return read_footer_range_async(file, size - bytes, bytes, arrow_executor)
                        .Then([size, bytes](const std::shared_ptr<arrow::Buffer>& full) -> arrow::Result<FooterBytes> {
                          if (!full || full->size() != bytes) {
                            return arrow::Status::IOError("Short Parquet footer read");
                          }
                          return FooterBytes{static_cast<uint64_t>(size), std::string(std::string_view(*full))};
                        });
                  });
            });

        return bridge_arrow_future(std::move(footer_future), std::move(arrow_executor))
            .deferValue([file = std::move(file)](arrow::Result<FooterBytes> footer) -> arrow::Result<FooterBytes> {
              auto close_status = file->Close();
              ARROW_RETURN_NOT_OK(footer.status());
              ARROW_RETURN_NOT_OK(close_status);
              ARROW_RETURN_NOT_OK(parse_plaintext_footer(*footer).status());
              return footer;
            });
      });
}

arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr> ParquetFormatReader::MetaTrait::load_metadata_from_footer(
    const api::ColumnGroupFile& file,
    const FooterBytes& footer,
    const std::shared_ptr<const api::Properties>& properties,
    const milvus_storage::KeyRetriever& /*key_retriever*/) {
  auto expected = file.Get<uint64_t>(api::kPropertyFileSize);
  if (expected && expected != footer.file_size) {
    return arrow::Status::Invalid("Footer bundle file size differs from manifest");
  }
  ARROW_ASSIGN_OR_RAISE(auto parquet_metadata, parse_plaintext_footer(footer));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
  ARROW_ASSIGN_OR_RAISE(auto props, make_arrow_reader_properties(properties));
  auto metadata = std::make_shared<Metadata>();
  metadata->cache_key = cache_key(file, properties);
  metadata->path = uri.key;
  try {
    ARROW_RETURN_NOT_OK(::parquet::arrow::FromParquetSchema(
        parquet_metadata->schema(), props, parquet_metadata->key_value_metadata(), &metadata->file_schema));
    if (!metadata->file_schema) {
      return arrow::Status::Invalid(fmt::format("Parquet file schema is null. [path={}]", uri.key));
    }
    ARROW_ASSIGN_OR_RAISE(metadata->row_group_infos,
                          create_row_group_infos_from_metadata(parquet_metadata, {}, uri.key, nullptr));
    if (api::GetValueNoError<bool>(properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC)) {
      auto file_size = footer.file_size;
      ARROW_ASSIGN_OR_RAISE(auto file_reader, create_parquet_file_reader(fs, uri.key, properties, {}, parquet_metadata,
                                                                         nullptr, file_size, 0));
      ParquetFormatReader reader(fs, uri.key, properties, {}, {}, footer.file_size, 0);
      ARROW_RETURN_NOT_OK(reader.load_statistics(*file_reader, *metadata->file_schema, metadata->row_group_infos));
    }
  } catch (const std::exception& e) {
    return arrow::Status::Invalid("Invalid Parquet schema or row group: ", e.what());
  }
  for (auto& group : metadata->row_group_infos) {
    group.read_size.reset();
  }
  metadata->cache_size = parquet_metadata->size();
  // Footer is verified plaintext; omit key_retriever so create_from_metadata/clone_reader reuse it without tail reads.
  metadata->payload = {std::move(fs), std::move(parquet_metadata), nullptr, properties, {}, footer.file_size, false};
  return metadata;
}

arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr> ParquetFormatReader::MetaTrait::load_metadata(
    const api::ColumnGroupFile& file,
    const std::shared_ptr<const api::Properties>& properties,
    const milvus_storage::KeyRetriever& key_retriever) {
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
  auto reader = std::make_shared<ParquetFormatReader>(std::move(fs), uri.key, properties, std::vector<std::string>{},
                                                      key_retriever, file.Get<uint64_t>(api::kPropertyFileSize),
                                                      file.Get<uint64_t>(api::kPropertyFooterSize));
  auto metadata = std::make_shared<Metadata>();
  ARROW_RETURN_NOT_OK(reader->open_impl(std::shared_ptr<FooterBuffer>(metadata, &metadata->payload.footer_buffer)));
  return create_metadata_from_reader(reader, file, std::move(metadata));
}

//                   Metadata cache enabled
//                              |
//             get_or_open_async()  (singleflight)
//                   +----------+----------+
//                 miss                   hit
//                   |                     |
//         load_metadata_async()           |
//                   |                     |
//           open_async_impl()             |
//                   |                     |
//     create_metadata_from_reader()       |
//                   +----------+----------+
//                              |
//                         MetadataPtr
//                              |
//                create_from_metadata_async()
//                              |
//                   create_from_metadata()
//               +--------------+--------------+
//       no key retriever             with key retriever
//               |                             |
//      reuse FileMetaData        decrypt cached footer bytes
//               |                             |
//               |                build private FileMetaData
//               +--------------+--------------+
//                              |
//       restore schema, projection and row group infos
folly::SemiFuture<arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr>>
ParquetFormatReader::MetaTrait::load_metadata_async(const api::ColumnGroupFile& file,
                                                    const std::shared_ptr<const api::Properties>& properties,
                                                    const milvus_storage::KeyRetriever& key_retriever) {
  // Metadata loading is deferred so same-key cache followers can join the
  // singleflight before footer work starts.
  return folly::makeSemiFuture().deferValue(
      [file, properties,
       key_retriever](folly::Unit) -> folly::SemiFuture<arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr>> {
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
        auto reader = std::make_shared<ParquetFormatReader>(
            std::move(fs), uri.key, properties, std::vector<std::string>{}, key_retriever,
            file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
        auto metadata = std::make_shared<Metadata>();
        // Alias the output so pending Arrow callbacks keep it alive even if
        // the caller drops the Folly continuation before the read completes.
        auto raw_footer_out = std::shared_ptr<FooterBuffer>(metadata, &metadata->payload.footer_buffer);
        return reader->open_async_impl(std::move(raw_footer_out))
            .deferValue([reader = std::move(reader), file,
                         metadata = std::move(metadata)](arrow::Status status) mutable -> arrow::Result<MetadataPtr> {
              ARROW_RETURN_NOT_OK(status);
              return create_metadata_from_reader(reader, file, std::move(metadata));
            });
      });
}

arrow::Result<std::shared_ptr<ParquetFormatReader>> ParquetFormatReader::MetaTrait::create_from_metadata(
    MetadataPtr metadata,
    const api::ColumnGroupFile& file,
    const std::shared_ptr<arrow::Schema>& /*read_schema*/,
    const std::vector<std::string>& needed_columns,
    const std::string& /*predicate*/) {
  if (!metadata) {
    return arrow::Status::Invalid("Cannot open parquet reader from null metadata");
  }
  if (!metadata->payload.fs) {
    return arrow::Status::Invalid(
        fmt::format("Cannot open parquet reader from metadata without filesystem. [path={}]", metadata->path));
  }
  const auto& payload = metadata->payload;
  auto file_size = payload.file_size ? payload.file_size : file.Get<uint64_t>(api::kPropertyFileSize);
  if (!file_size || file_size > std::numeric_limits<int64_t>::max()) {
    return arrow::Status::Invalid("Invalid cached Parquet file size. [path=", metadata->path, "]");
  }
  if (payload.key_retriever ? !payload.footer_buffer : !payload.parquet_metadata) {
    return arrow::Status::Invalid(
        "Cannot open parquet reader from metadata without parquet footer. [path=", metadata->path, "]");
  }
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);
  ARROW_ASSIGN_OR_RAISE(auto file_reader, create_parquet_file_reader(payload.fs, metadata->path, payload.properties,
                                                                     payload.key_retriever, payload.parquet_metadata,
                                                                     payload.footer_buffer, file_size, footer_size));
  auto reader = std::make_shared<ParquetFormatReader>(payload.fs, metadata->path, payload.properties, needed_columns,
                                                      payload.key_retriever, file_size, footer_size);
  reader->footer_buffer_ = payload.footer_buffer;
  reader->file_reader_ = std::move(file_reader);
  reader->schema_ = metadata->file_schema;
  ARROW_RETURN_NOT_OK(reader->set_needed_columns(needed_columns));
  ARROW_ASSIGN_OR_RAISE(
      reader->row_group_infos_,
      create_row_group_infos_from_metadata(
          reader->file_reader_->parquet_reader()->metadata(), reader->projected_leaf_column_indices_, metadata->path,
          payload.has_column_keys ? &reader->has_column_keys_ : nullptr, metadata->row_group_infos));
  return reader;
}

folly::SemiFuture<arrow::Result<std::shared_ptr<ParquetFormatReader>>>
ParquetFormatReader::MetaTrait::create_from_metadata_async(MetadataPtr metadata,
                                                           const api::ColumnGroupFile& file,
                                                           const std::shared_ptr<arrow::Schema>& read_schema,
                                                           const std::vector<std::string>& needed_columns,
                                                           const std::string& predicate) {
  // Each reader opens its own handle. The cached size and footer avoid
  // another HEAD or footer read on the caller's executor.
  return folly::makeSemiFuture().deferValue(
      [metadata = std::move(metadata), file, read_schema, needed_columns,
       predicate](folly::Unit) mutable -> arrow::Result<std::shared_ptr<ParquetFormatReader>> {
        return create_from_metadata(std::move(metadata), file, read_schema, needed_columns, predicate);
      });
}

arrow::Status ParquetFormatReader::open() { return open_impl(nullptr); }

arrow::Status ParquetFormatReader::open_impl(const std::shared_ptr<FooterBuffer>& raw_footer_out) {
  assert(file_reader_ == nullptr);

  auto file_size = file_size_;
  ARROW_ASSIGN_OR_RAISE(auto file_reader,
                        create_parquet_file_reader(fs_, path_, properties_, key_retriever_, nullptr, nullptr, file_size,
                                                   footer_size_, disable_talon_before_open_, raw_footer_out));
  ARROW_RETURN_NOT_OK(finish_open(std::move(file_reader)));
  file_size_ = file_size;
  return arrow::Status::OK();
}

arrow::Status ParquetFormatReader::finish_open(std::shared_ptr<::parquet::arrow::FileReader> file_reader) {
  try {
    if (!file_reader) {
      return arrow::Status::Invalid(fmt::format("Invalid parquet file reader. [path={}]", path_));
    }
    const auto* const parquet_reader = file_reader->parquet_reader();
    if (!parquet_reader) {
      return arrow::Status::Invalid(fmt::format("Invalid parquet file reader. [path={}]", path_));
    }

    // Prepare every derived value locally so a failure leaves the existing
    // reader state unchanged.
    std::shared_ptr<arrow::Schema> file_schema;
    ARROW_RETURN_NOT_OK(file_reader->GetSchema(&file_schema));
    if (!file_schema) {
      return arrow::Status::Invalid(fmt::format("Parquet file schema is null. [path={}]", path_));
    }

    ARROW_ASSIGN_OR_RAISE(auto projected_leaf_column_indices,
                          internal::get_leaf_column_indices(*file_schema, needed_columns_, path_));
    bool has_column_keys = false;
    ARROW_ASSIGN_OR_RAISE(auto row_group_infos, create_row_group_infos_from_metadata(
                                                    parquet_reader->metadata(), projected_leaf_column_indices, path_,
                                                    key_retriever_ ? &has_column_keys : nullptr));
    ARROW_RETURN_NOT_OK(load_statistics(*file_reader, *file_schema, row_group_infos));

    // Commit only after schema, row-group metadata, and projection have all
    // been validated successfully. These moves do not allocate.
    file_reader_ = std::move(file_reader);
    schema_ = std::move(file_schema);
    has_column_keys_ = has_column_keys;
    row_group_infos_ = std::move(row_group_infos);
    projected_leaf_column_indices_ = std::move(projected_leaf_column_indices);
    return arrow::Status::OK();
  } catch (const ::parquet::ParquetStatusException& e) {
    return e.status();
  } catch (const std::bad_alloc& e) {
    return arrow::Status::OutOfMemory(
        fmt::format("Failed to finalize parquet reader. [path={}, error={}]", path_, e.what()));
  } catch (const std::exception& e) {
    return arrow::Status::UnknownError(
        fmt::format("Exception while finalizing parquet reader. [path={}, error={}]", path_, e.what()));
  } catch (...) {
    return arrow::Status::UnknownError(
        fmt::format("Unknown exception while finalizing parquet reader. [path={}]", path_));
  }
}

static arrow::Future<std::shared_ptr<arrow::Buffer>> read_footer_range_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    const int64_t position,
    const int64_t nbytes,
    const std::shared_ptr<arrow::internal::Executor>& executor) {
  if (position < 0 || nbytes < 0) {
    return arrow::Future<std::shared_ptr<arrow::Buffer>>::MakeFinished(
        arrow::Status::Invalid("Invalid async read range: position=", position, ", size=", nbytes));
  }

  if (auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(file.get())) {
    ARROW_ASSIGN_OR_RAISE(auto buffer, arrow::AllocateResizableBuffer(nbytes, file->io_context().pool()));
    auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(async_file);
    auto read_future = talon_file ? talon_file->ReadExactAtAsync(position, nbytes, buffer->mutable_data())
                                  : async_file->ReadAtAsyncInto(position, nbytes, buffer->mutable_data());
    auto finish_read = [file, buffer = std::move(buffer),
                        nbytes](int64_t bytes_read) mutable -> arrow::Result<FooterBuffer> {
      if (bytes_read < 0 || bytes_read > nbytes) {
        return arrow::Status::IOError("Invalid async read result: requested ", nbytes, " bytes but received ",
                                      bytes_read);
      }
      ARROW_RETURN_NOT_OK(buffer->Resize(bytes_read));
      return FooterBuffer(std::move(buffer));
    };
    if (!executor) {
      // Only synchronous open waits here. Keep CPU work off the CRT callback.
      ARROW_ASSIGN_OR_RAISE(auto bytes_read, read_future.result());
      return finish_read(bytes_read);
    }
    return transfer_arrow_future(std::move(read_future), executor).Then(std::move(finish_read));
  }

  if (!executor) {
    return file->ReadAt(position, nbytes);
  }
  return transfer_arrow_future(file->ReadAsync(file->io_context(), position, nbytes), executor)
      .Then([file](std::shared_ptr<arrow::Buffer> buffer) -> arrow::Result<std::shared_ptr<arrow::Buffer>> {
        return buffer;
      });
}

// During native open, serve a prefetched suffix at its original file offsets.
// FinishOpen restores the underlying file's normal data read path.
class ParquetOpenFile final : public arrow::io::RandomAccessFile {
  public:
  ParquetOpenFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                  std::shared_ptr<arrow::internal::Executor> executor,
                  std::optional<int64_t> file_size,
                  std::shared_ptr<arrow::Buffer> cached_footer = nullptr)
      : file_(std::move(file)),
        executor_(std::move(executor)),
        file_size_(file_size),
        cached_footer_(std::move(cached_footer)) {}

  void FinishOpen() {
    reading_footer_ = false;
    executor_.reset();
    cached_footer_.reset();
  }

  arrow::Status Close() override { return file_->Close(); }
  arrow::Status Abort() override { return file_->Abort(); }
  arrow::Result<int64_t> Tell() const override { return file_->Tell(); }
  bool closed() const override { return file_->closed(); }
  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override { return file_->Read(nbytes, out); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override { return file_->Read(nbytes); }
  const arrow::io::IOContext& io_context() const override { return file_->io_context(); }
  arrow::Result<std::string_view> Peek(int64_t nbytes) override { return file_->Peek(nbytes); }
  bool supports_zero_copy() const override { return file_->supports_zero_copy(); }
  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadata() override {
    return file_->ReadMetadata();
  }
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext& io_context) override {
    return file_->ReadMetadataAsync(io_context);
  }
  arrow::Status Seek(int64_t position) override { return file_->Seek(position); }
  arrow::Result<int64_t> GetSize() override {
    if (file_size_) {
      return *file_size_;
    }
    return file_->GetSize();
  }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    return file_->ReadAt(position, nbytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    if (cached_footer_) {
      return arrow::SliceBufferSafe(cached_footer_, position - (*file_size_ - cached_footer_->size()), nbytes);
    }
    if (reading_footer_) {
      if (auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file_.get())) {
        return talon_file->ReadExact(position, nbytes);
      }
    }
    return file_->ReadAt(position, nbytes);
  }
  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& io_context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    if (cached_footer_) {
      return ReadAt(position, nbytes);
    }
    if (executor_) {
      return read_footer_range_async(file_, position, nbytes, executor_);
    }
    return file_->ReadAsync(io_context, position, nbytes);
  }
  std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> ReadManyAsync(
      const arrow::io::IOContext& io_context, const std::vector<arrow::io::ReadRange>& ranges) override {
    if (executor_) {
      std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> futures;
      futures.reserve(ranges.size());
      for (const auto& range : ranges) {
        futures.emplace_back(ReadAsync(io_context, range.offset, range.length));
      }
      return futures;
    }
    return file_->ReadManyAsync(io_context, ranges);
  }
  arrow::Status WillNeed(const std::vector<arrow::io::ReadRange>& ranges) override { return file_->WillNeed(ranges); }

  private:
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::shared_ptr<arrow::internal::Executor> executor_;
  std::optional<int64_t> file_size_;
  std::shared_ptr<arrow::Buffer> cached_footer_;
  bool reading_footer_ = true;
};

static arrow::Status open_parquet_with_footer(::parquet::arrow::FileReaderBuilder& builder,
                                              const std::shared_ptr<arrow::io::RandomAccessFile>& file,
                                              const ::parquet::ReaderProperties& reader_props,
                                              const uint64_t file_size,
                                              const std::shared_ptr<arrow::Buffer>& cached_footer) {
  const auto size = static_cast<int64_t>(file_size);
  auto footer_file = std::make_shared<ParquetOpenFile>(
      file, nullptr, size > 0 ? std::optional<int64_t>(size) : std::nullopt, cached_footer);
  ARROW_RETURN_NOT_OK(builder.Open(footer_file, reader_props));
  footer_file->FinishOpen();
  return arrow::Status::OK();
}

static std::optional<uint32_t> try_parse_footer_length(const std::shared_ptr<arrow::Buffer>& buffer,
                                                       const int64_t expected_read_size,
                                                       const int64_t file_size,
                                                       const bool allow_encrypted_footer) {
  if (!buffer || buffer->size() != expected_read_size || expected_read_size < kParquetFooterTrailerSize) {
    return std::nullopt;
  }

  const auto* trailer = buffer->data() + buffer->size() - kParquetFooterTrailerSize;
  const auto* magic = trailer + sizeof(uint32_t);
  if (std::memcmp(magic, kParquetMagic, kParquetMagicSize) != 0 &&
      !(allow_encrypted_footer && std::memcmp(magic, kParquetEncryptedMagic, kParquetMagicSize) == 0)) {
    return std::nullopt;
  }

  const auto metadata_length = arrow::util::SafeLoadAs<uint32_t>(trailer);
  if (file_size < kParquetFooterTrailerSize ||
      static_cast<uint64_t>(metadata_length) > static_cast<uint64_t>(file_size - kParquetFooterTrailerSize)) {
    return std::nullopt;
  }
  return metadata_length;
}

static std::shared_ptr<::parquet::FileMetaData> try_parse_plain_footer_metadata(
    const std::shared_ptr<arrow::Buffer>& metadata_buffer,
    const uint32_t metadata_length,
    const ::parquet::ReaderProperties& reader_props) {
  if (!metadata_buffer || metadata_buffer->size() != metadata_length) {
    return nullptr;
  }

  try {
    auto decoded_length = metadata_length;
    return ::parquet::FileMetaData::Make(metadata_buffer->data(), &decoded_length, reader_props);
  } catch (...) {
    return nullptr;
  }
}

// Without a key retriever, use the hint to read and parse FileMetaData.
// With one, prefetch the raw suffix only for metadata loads. Arrow still
// parses these bytes to initialize a separate decryptor for each reader.
static arrow::Future<std::shared_ptr<::parquet::FileMetaData>> read_footer_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    const int64_t file_size,
    const int64_t footer_size,
    ::parquet::ReaderProperties reader_properties,
    const std::shared_ptr<arrow::internal::Executor>& executor,
    std::shared_ptr<FooterBuffer> raw_footer_out) {
  using MetadataFuture = arrow::Future<std::shared_ptr<::parquet::FileMetaData>>;

  const bool keyed = reader_properties.file_decryption_properties() != nullptr;
  const bool valid_hint = footer_size >= kParquetFooterTrailerSize && footer_size <= file_size;
  if (file_size < kParquetFooterTrailerSize || (keyed && !raw_footer_out) || (!keyed && !valid_hint)) {
    return MetadataFuture::MakeFinished(nullptr);
  }

  const auto suffix_size =
      keyed ? std::min(file_size, std::max(kArrowFooterReadSize, valid_hint ? footer_size : 0)) : footer_size;
  auto footer_future = read_footer_range_async(file, file_size - suffix_size, suffix_size, executor);
  return footer_future.Then([file, file_size, suffix_size, keyed, raw_footer_out = std::move(raw_footer_out),
                             reader_properties = std::move(reader_properties),
                             executor](const FooterBuffer& footer_buffer) mutable -> MetadataFuture {
    const auto maybe_metadata_length = try_parse_footer_length(footer_buffer, suffix_size, file_size, keyed);
    if (keyed) {
      if (!footer_buffer || footer_buffer->size() != suffix_size) {
        return arrow::Status::IOError("Short read of Parquet footer");
      }
      // Leave invalid trailers to Arrow's native validation. Otherwise fetch
      // only the missing prefix, without rereading any bytes in the suffix.
      const auto required = static_cast<int64_t>(maybe_metadata_length.value_or(0)) + kParquetFooterTrailerSize;
      if (required <= suffix_size) {
        *raw_footer_out = footer_buffer;
        return MetadataFuture::MakeFinished(nullptr);
      }
      const auto missing = required - suffix_size;
      return read_footer_range_async(file, file_size - required, missing, executor)
          .Then([raw_footer_out = std::move(raw_footer_out), footer_buffer,
                 missing](const FooterBuffer& prefix) -> arrow::Result<std::shared_ptr<::parquet::FileMetaData>> {
            if (!prefix || prefix->size() != missing) {
              return arrow::Status::IOError("Short read of Parquet footer prefix");
            }
            ARROW_ASSIGN_OR_RAISE(*raw_footer_out, arrow::ConcatenateBuffers({prefix, footer_buffer}));
            return std::shared_ptr<::parquet::FileMetaData>{};
          });
    }
    if (!maybe_metadata_length) {
      return MetadataFuture::MakeFinished(nullptr);
    }

    const auto metadata_length = *maybe_metadata_length;
    const auto required_footer_size = static_cast<int64_t>(metadata_length) + kParquetFooterTrailerSize;
    if (required_footer_size <= footer_buffer->size()) {
      // The hinted suffix already contains the full metadata. Decode
      // directly and preserve the single-GET optimization.
      auto metadata_buffer =
          arrow::SliceBuffer(footer_buffer, footer_buffer->size() - required_footer_size, metadata_length);
      return MetadataFuture::MakeFinished(
          try_parse_plain_footer_metadata(metadata_buffer, metadata_length, reader_properties));
    }

    // Synchronous opens historically fall back to native parsing on a short hint.
    if (!executor) {
      return MetadataFuture::MakeFinished(nullptr);
    }
    // The hint contained the trailer but not the complete metadata.
    // Read the full metadata range without fetching the trailer again.
    const auto metadata_offset = file_size - kParquetFooterTrailerSize - static_cast<int64_t>(metadata_length);
    auto metadata_future = read_footer_range_async(file, metadata_offset, metadata_length, executor);
    return metadata_future.Then([reader_properties = std::move(reader_properties),
                                 metadata_length](const std::shared_ptr<arrow::Buffer>& metadata_buffer) {
      return try_parse_plain_footer_metadata(metadata_buffer, metadata_length, reader_properties);
    });
  });
}

// read_footer_async --> parsed metadata / raw suffix / native fallback
//                              |
//                    metadata && known size?
//                       |                  |
//                      yes                 no
//                       |                  |
//                 source = file    source = ParquetOpenFile
//                       +---------+--------+
//                                 v
//                  ParquetFileReader::OpenAsync
//                                 |
//                     move low-level reader
//                                 v
//                  parquet::arrow::FileReader::Make
// The function owns every value needed by its callbacks and never accesses or
// mutates ParquetFormatReader state.
static arrow::Future<std::shared_ptr<::parquet::arrow::FileReader>> create_file_reader_async(
    std::shared_ptr<arrow::io::RandomAccessFile> file,
    const int64_t file_size,
    const int64_t footer_size,
    const bool has_known_file_size,
    ::parquet::ReaderProperties reader_properties,
    ::parquet::ArrowReaderProperties arrow_reader_properties,
    std::shared_ptr<arrow::internal::Executor> executor,
    std::shared_ptr<FooterBuffer> raw_footer_out) {
  using FileReaderFuture = arrow::Future<std::shared_ptr<::parquet::arrow::FileReader>>;

  if (file_size < 0) {
    return FileReaderFuture::MakeFinished(
        arrow::Status::Invalid(fmt::format("Parquet file size is negative. [file_size={}]", file_size)));
  }

  auto metadata_future = read_footer_async(file, file_size, footer_size, reader_properties, executor, raw_footer_out);
  return metadata_future.Then(
      // The first native open and every later rebuild use the same raw suffix.
      [file = std::move(file), file_size, has_known_file_size, raw_footer_out = std::move(raw_footer_out),
       reader_properties = std::move(reader_properties), arrow_reader_properties = std::move(arrow_reader_properties),
       executor =
           std::move(executor)](const std::shared_ptr<::parquet::FileMetaData>& metadata) mutable -> FileReaderFuture {
        try {
          std::shared_ptr<ParquetOpenFile> open_file;
          std::shared_ptr<arrow::io::RandomAccessFile> source = file;
          if (!metadata || !has_known_file_size) {
            // Native footer parsing needs provider-native ReadAsync routing.
            // A size resolved asynchronously must also be exposed through the
            // synchronous GetSize() called by Parquet's reader constructor.
            open_file = std::make_shared<ParquetOpenFile>(std::move(file), executor, file_size,
                                                          raw_footer_out ? *raw_footer_out : nullptr);
            source = open_file;
          }

          // A null metadata pointer lets Parquet parse the prefetched suffix
          // or read the footer itself when no suffix was prepared.
          auto parquet_future = ::parquet::ParquetFileReader::OpenAsync(std::move(source), reader_properties, metadata);
          // Arrow 17 exposes a const Result in callbacks even when T is
          // move-only. Retain the Future for MoveResult() and explicitly
          // submit the CPU work so executor rejection can complete with Status.
          auto file_reader_future = FileReaderFuture::Make();
          try {
            parquet_future.AddCallback(
                [parquet_future, file_reader_future, open_file = std::move(open_file),
                 arrow_reader_properties = std::move(arrow_reader_properties),
                 executor](const arrow::Result<std::unique_ptr<::parquet::ParquetFileReader>>&) mutable {
                  arrow::Status spawn_status;
                  try {
                    spawn_status =
                        executor->Spawn([parquet_future, file_reader_future, open_file = std::move(open_file),
                                         arrow_reader_properties = std::move(arrow_reader_properties)]() mutable {
                          try {
                            const auto& parquet_result = parquet_future.result();
                            if (open_file) {
                              // On success, the low-level reader owns the source. Subsequent data
                              // reads should use the underlying file without open-time routing.
                              open_file->FinishOpen();
                            }
                            if (!parquet_result.ok()) {
                              file_reader_future.MarkFinished(parquet_result.status());
                              return;
                            }

                            auto parquet_reader = parquet_future.MoveResult().ValueOrDie();
                            std::unique_ptr<::parquet::arrow::FileReader> arrow_reader;
                            // Add Arrow schema conversion and read properties around the
                            // fully opened low-level Parquet reader.
                            auto status = ::parquet::arrow::FileReader::Make(arrow::default_memory_pool(),
                                                                             std::move(parquet_reader),
                                                                             arrow_reader_properties, &arrow_reader);
                            if (!status.ok()) {
                              file_reader_future.MarkFinished(std::move(status));
                              return;
                            }
                            file_reader_future.MarkFinished(
                                std::shared_ptr<::parquet::arrow::FileReader>(std::move(arrow_reader)));
                          } catch (const std::bad_alloc& e) {
                            file_reader_future.MarkFinished(arrow::Status::OutOfMemory(
                                fmt::format("Failed to create async parquet reader. [error={}]", e.what())));
                          } catch (const std::exception& e) {
                            file_reader_future.MarkFinished(arrow::Status::UnknownError(
                                fmt::format("Exception while creating async parquet reader. [error={}]", e.what())));
                          } catch (...) {
                            file_reader_future.MarkFinished(
                                arrow::Status::UnknownError("Unknown exception while creating async parquet reader"));
                          }
                        });
                  } catch (const std::bad_alloc& e) {
                    file_reader_future.MarkFinished(
                        arrow::Status::OutOfMemory("Failed to schedule async parquet reader creation: ", e.what()));
                    return;
                  } catch (const std::exception& e) {
                    file_reader_future.MarkFinished(
                        arrow::Status::UnknownError("Failed to schedule async parquet reader creation: ", e.what()));
                    return;
                  } catch (...) {
                    file_reader_future.MarkFinished(arrow::Status::UnknownError(
                        "Unknown exception while scheduling async parquet reader creation"));
                    return;
                  }
                  if (!spawn_status.ok()) {
                    file_reader_future.MarkFinished(std::move(spawn_status));
                  }
                });
          } catch (const std::bad_alloc& e) {
            file_reader_future.MarkFinished(
                arrow::Status::OutOfMemory("Failed to register async parquet reader completion: ", e.what()));
          } catch (const std::exception& e) {
            file_reader_future.MarkFinished(
                arrow::Status::UnknownError("Failed to register async parquet reader completion: ", e.what()));
          } catch (...) {
            file_reader_future.MarkFinished(
                arrow::Status::UnknownError("Unknown exception while registering async parquet reader completion"));
          }
          return file_reader_future;
        } catch (const std::exception& e) {
          return FileReaderFuture::MakeFinished(arrow::Status::UnknownError(
              fmt::format("Exception while starting async parquet open. [error={}]", e.what())));
        } catch (...) {
          return FileReaderFuture::MakeFinished(
              arrow::Status::UnknownError("Unknown exception while starting async parquet open"));
        }
      });
}

folly::SemiFuture<arrow::Status> ParquetFormatReader::open_async() { return open_async_impl(nullptr); }

// lazy SemiFuture --> open file --> file size known?
//                                      +-- yes --> manifest size
//                                      +-- no  --> GetSizeAsync / Submit
//                                                       |
//                                          create_file_reader_async [Arrow]
//                                                       |
//                                             bridge_arrow_future
//                                                       |
//                                          finish_open [Folly, owns self]
folly::SemiFuture<arrow::Status> ParquetFormatReader::open_async_impl(std::shared_ptr<FooterBuffer> raw_footer_out) {
  // Keep filesystem setup lazy. OpenInputFile and all I/O start only
  // when the future is consumed. deferExValue receives the caller's executor
  // for the open-time CPU continuations.
  auto self = shared_from_this();
  return folly::makeSemiFuture().deferExValue([self = std::move(self), raw_footer_out = std::move(raw_footer_out)](
                                                  folly::Executor::KeepAlive<> executor,
                                                  folly::Unit) mutable -> folly::SemiFuture<arrow::Status> {
    assert(self->file_reader_ == nullptr);

    if (self->file_size_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        self->footer_size_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return folly::makeSemiFuture(arrow::Status::Invalid(
          fmt::format("Parquet file or footer size exceeds int64 range. [path={}]", self->path_)));
    }

    auto reader_properties = make_reader_properties(self->key_retriever_);
    FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_reader_properties, make_arrow_reader_properties(self->properties_));
    FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_executor, MakeFollyArrowExecutor(std::move(executor)));
    const auto footer_size = static_cast<int64_t>(self->footer_size_);

    FOLLY_ARROW_ASSIGN_OR_RAISE(
        auto file, open_parquet_input_file(self->fs_, self->path_, self->file_size_, self->disable_talon_before_open_));

    const bool known_size = self->file_size_ > 0;
    arrow::Future<int64_t> file_size_future;
    if (!known_size) {
      // Resolve a missing size without blocking the consuming thread. A
      // native async file owns the request; the generic fallback submits
      // GetSize() to the executor already owned by the file's IOContext.
      if (auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(file.get())) {
        file_size_future = transfer_arrow_future(async_file->GetSizeAsync(), arrow_executor);
      } else {
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto submitted_size_future, file->io_context().executor()->Submit(
                                                                    tracing::Bind([file] { return file->GetSize(); })));
        file_size_future = transfer_arrow_future(std::move(submitted_size_future), arrow_executor);
      }
    }

    // A known size needs no extra future or executor handoff.
    auto open_reader = [file, footer_size, known_size, reader_properties = std::move(reader_properties),
                        arrow_reader_properties = std::move(arrow_reader_properties), arrow_executor,
                        raw_footer_out = std::move(raw_footer_out)](int64_t size) mutable {
      return create_file_reader_async(std::move(file), size, footer_size, known_size, std::move(reader_properties),
                                      std::move(arrow_reader_properties), std::move(arrow_executor),
                                      std::move(raw_footer_out));
    };
    auto file_reader_future = known_size ? open_reader(static_cast<int64_t>(self->file_size_))
                                         : file_size_future.Then(std::move(open_reader));

    // Cross into Folly before publishing state. The Folly continuation
    // retains self so the CRT callback does not have to release the last
    // reference to the reader and its filesystem.
    return bridge_arrow_future(std::move(file_reader_future), std::move(arrow_executor))
        .deferValue(
            [self, footer_stream = std::move(file), file_size_future = std::move(file_size_future)](
                arrow::Result<std::shared_ptr<::parquet::arrow::FileReader>>&& file_reader_result) -> arrow::Status {
              if (!file_reader_result.ok()) {
                const auto& status = file_reader_result.status();
                return status.WithMessage(status.message(), " [path=", self->path_, "]");
              }

              auto file_reader = std::move(file_reader_result).ValueOrDie();
              (void)talon::internal::ControlTalonForFile(footer_stream.get(), false);
              // FIXME: Load Bloom filters asynchronously. finish_open() can issue
              // synchronous Bloom filter reads on the caller's executor.
              ARROW_RETURN_NOT_OK(self->finish_open(std::move(file_reader)));
              // The file reader depends on this size lookup, so it has already succeeded.
              if (file_size_future.is_valid()) {
                self->file_size_ = *file_size_future.result();
              }
              return arrow::Status::OK();
            });
  });
}

arrow::Result<std::vector<ChunkMetadata>> ParquetFormatReader::get_chunk_metadatas() { return row_group_infos_; }

arrow::Status ParquetFormatReader::load_statistics(::parquet::arrow::FileReader& reader,
                                                   const arrow::Schema& schema,
                                                   std::vector<ChunkMetadata>& chunks) const {
  ARROW_ASSIGN_OR_RAISE(const auto enable_statistics,
                        api::GetValue<bool>(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC));
  if (!enable_statistics) {
    return arrow::Status::OK();
  }
  ARROW_ASSIGN_OR_RAISE(const auto enable_bloom_filter,
                        api::GetValue<bool>(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_BLOOMFILTER));
  auto& parquet_reader = *reader.parquet_reader();
  const auto metadata = parquet_reader.metadata();
  const auto leaf_offsets = internal::get_leaf_column_offsets_by_field(schema);
  std::vector<int> fields;
  internal::collect_statistic_fields(schema, leaf_offsets, needed_columns_, &fields);
  for (size_t index = 0; index < chunks.size(); ++index) {
    auto& chunk = chunks[index];
    if (chunk.start_offset == chunk.end_offset) {
      continue;
    }
    const auto row_group_index = static_cast<int>(index);
    const auto row_group = metadata->RowGroup(row_group_index);
    std::shared_ptr<ChunkMetadata::ColumnStatistics> statistics;
    for (const auto field_index : fields) {
      const auto& field = schema.field(field_index);
      // Arrow 17 cannot open a BloomFilterReader for a file with a decryptor.
      ARROW_ASSIGN_OR_RAISE(auto column, read_parquet_column_statistics(parquet_reader, *row_group, row_group_index,
                                                                        leaf_offsets[field_index], *field, path_,
                                                                        enable_bloom_filter && !key_retriever_));
      if (!column.min && !column.max && !column.null_count && !column.bloom_filter) {
        continue;
      }
      if (!statistics) {
        statistics = std::make_shared<ChunkMetadata::ColumnStatistics>();
      }
      statistics->emplace(field->name(), std::move(column));
    }
    chunk.column_statistics = std::move(statistics);
  }
  return arrow::Status::OK();
}

arrow::Result<std::vector<uint64_t>> ParquetFormatReader::get_rg_column_memsz(int64_t row_group_index) const {
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
    return arrow::Status::Invalid(fmt::format("Parquet row group index out of range: {}", row_group_index));
  }
  if (!schema_ || !file_reader_ || !file_reader_->parquet_reader()) {
    return arrow::Status::Invalid(fmt::format("Parquet reader metadata is not initialized. [path={}]", path_));
  }

  const auto leaf_column_offsets_by_field = internal::get_leaf_column_offsets_by_field(*schema_);
  auto metadata = file_reader_->parquet_reader()->metadata();
  if (!metadata || row_group_index >= metadata->num_row_groups()) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row group metadata is not available. [path={}, row_group={}]", path_, row_group_index));
  }
  if (leaf_column_offsets_by_field.back() != metadata->num_columns()) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row-group metadata does not match the file schema. [path={}]", path_));
  }
  auto row_group_meta = metadata->RowGroup(static_cast<int>(row_group_index));
  PARQUET_CATCH_AND_RETURN(internal::distribute_rg_column_memsz(
      *schema_, leaf_column_offsets_by_field, row_group_infos_[row_group_index].memory_size,
      [&](int leaf_col_index) { return row_group_meta->ColumnChunk(leaf_col_index)->total_uncompressed_size(); }, path_,
      row_group_index));
}

// Parquet uses a single schema_ (always derived from the file footer) rather than
// separate read_schema_/file_schema_ like Lance/Vortex. Projection needs both
// Arrow field indices and Parquet leaf column indices.
std::shared_ptr<arrow::Schema> ParquetFormatReader::get_schema() const { return schema_; }

arrow::Status ParquetFormatReader::set_needed_columns(const std::vector<std::string>& needed_columns) {
  if (!schema_) {
    return arrow::Status::Invalid(fmt::format("Parquet file schema is not initialized. [path={}]", path_));
  }

  ARROW_ASSIGN_OR_RAISE(auto leaf_column_indices, internal::get_leaf_column_indices(*schema_, needed_columns, path_));

  needed_columns_ = needed_columns;
  projected_leaf_column_indices_ = std::move(leaf_column_indices);
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> ParquetFormatReader::get_chunk(const int& row_group_index) {
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
    return arrow::Status::Invalid(
        fmt::format("Row group index out of range [path={}, row_group_index={}, row_group_infos={}]", path_,
                    row_group_index, row_group_infos_.size()));
  }

  std::shared_ptr<arrow::Table> table;
  assert(file_reader_);

  ARROW_RETURN_NOT_OK(file_reader_->ReadRowGroup(row_group_index, projected_leaf_column_indices_, &table));

  if (!table) {
    return arrow::Status::Invalid(
        fmt::format("Failed to read row group. Rowgroup Info: {}", row_group_infos_[row_group_index].ToString()));
  }

  return milvus_storage::ConvertTableToRecordBatch(table, false);
}

arrow::Result<std::shared_ptr<arrow::Table>> ParquetFormatReader::get_chunks_internal(
    const std::vector<int>& rg_indices_in_file) {
  std::shared_ptr<arrow::Table> table;
  assert(file_reader_);

  ARROW_RETURN_NOT_OK(file_reader_->ReadRowGroups(rg_indices_in_file, projected_leaf_column_indices_, &table));

  if (!table) {
    return arrow::Status::Invalid(fmt::format("Failed to read row groups. [path={}]", path_));
  }
  return table;
}

arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> ParquetFormatReader::get_chunks(
    const std::vector<int>& rg_indices_in_file) {
  if (rg_indices_in_file.empty()) {
    return std::vector<std::shared_ptr<arrow::RecordBatch>>{};
  }
  const size_t num_physical_rgs = file_reader_ ? static_cast<size_t>(file_reader_->num_row_groups()) : 0;
  for (int rg_idx : rg_indices_in_file) {
    if (rg_idx < 0 || static_cast<size_t>(rg_idx) >= num_physical_rgs) {
      return arrow::Status::Invalid(
          fmt::format("Row group index out of range [path={}, row_group_index={}, num_row_groups={}]", path_, rg_idx,
                      num_physical_rgs));
    }
  }

  std::shared_ptr<arrow::Table> table;
  std::vector<std::shared_ptr<arrow::RecordBatch>> result;
  std::unique_ptr<arrow::RecordBatchReader> rb_reader;
  assert(file_reader_);

  ARROW_ASSIGN_OR_RAISE(table, get_chunks_internal(rg_indices_in_file));
  rb_reader = std::make_unique<arrow::TableBatchReader>(*table);

  std::shared_ptr<arrow::RecordBatch> rb;
  while (true) {
    ARROW_RETURN_NOT_OK(rb_reader->ReadNext(&rb));
    if (!rb) {
      break;
    }
    result.emplace_back(rb);
  }
  ARROW_RETURN_NOT_OK(rb_reader->Close());

  return result;
}

arrow::Result<std::vector<int>> ParquetFormatReader::get_chunk_indices(const std::vector<int64_t>& row_indices) {
  return internal::resolve_chunk_indices(row_group_infos_, row_indices, path_);
}

arrow::Result<std::shared_ptr<arrow::Table>> ParquetFormatReader::take(const std::vector<int64_t>& row_indices) {
  ARROW_ASSIGN_OR_RAISE(auto chunk_indices, get_chunk_indices(row_indices));
  assert(chunk_indices.size() == row_indices.size());

  // Deduplicate chunk indices
  auto unique_chunk_indices = chunk_indices;
  unique_chunk_indices.erase(std::unique(unique_chunk_indices.begin(), unique_chunk_indices.end()),
                             unique_chunk_indices.end());

  // The input row_indices must be sorted and unique
  ARROW_ASSIGN_OR_RAISE(auto table, get_chunks_internal(unique_chunk_indices));
  auto table_take_indices =
      internal::compute_take_indices(row_group_infos_, row_indices, chunk_indices, unique_chunk_indices);
  return CopySelectedRows(table, table_take_indices);
}

// RangeRecordBatchReader: Uses ReadRowGroups for batch I/O (benefits from pre_buffer)
// instead of GetRecordBatchReader which does lazy per-row-group I/O
class RangeRecordBatchReader : public arrow::RecordBatchReader {
  public:
  RangeRecordBatchReader(std::shared_ptr<::parquet::arrow::FileReader> file_reader,
                         std::shared_ptr<arrow::Schema> schema,
                         std::vector<int> rg_indices,
                         std::vector<int> leaf_column_indices,
                         uint64_t first_rg_slice_offset,
                         uint64_t total_rows)
      : file_reader_(std::move(file_reader)),
        schema_(std::move(schema)),
        rg_indices_(std::move(rg_indices)),
        leaf_column_indices_(std::move(leaf_column_indices)),
        first_rg_slice_offset_(first_rg_slice_offset),
        total_rows_(total_rows) {}

  ~RangeRecordBatchReader() override = default;

  arrow::Status ReadNext(std::shared_ptr<::arrow::RecordBatch>* out) override {
    // Lazy load: read all row groups on first ReadNext call
    if (!loaded_) {
      ARROW_RETURN_NOT_OK(LoadData());
    }

    if (current_batch_index_ >= batches_.size()) {
      *out = nullptr;
      return arrow::Status::OK();
    }

    *out = batches_[current_batch_index_++];
    return arrow::Status::OK();
  }

  [[nodiscard]] std::shared_ptr<::arrow::Schema> schema() const override { return schema_; }

  private:
  arrow::Status LoadData() {
    // Read all row groups at once using ReadRowGroups (benefits from pre_buffer)
    std::shared_ptr<arrow::Table> table;
    ARROW_RETURN_NOT_OK(file_reader_->ReadRowGroups(rg_indices_, leaf_column_indices_, &table));

    if (!table) {
      return arrow::Status::Invalid("Failed to read row groups");
    }

    // Apply slicing if needed
    if (first_rg_slice_offset_ > 0 || static_cast<uint64_t>(table->num_rows()) > total_rows_ + first_rg_slice_offset_) {
      table = table->Slice(first_rg_slice_offset_, total_rows_);
    }

    // Convert table to record batches
    ARROW_ASSIGN_OR_RAISE(batches_, ConvertTableToRecordBatchs(table));

    loaded_ = true;
    return arrow::Status::OK();
  }

  std::shared_ptr<::parquet::arrow::FileReader> file_reader_;
  std::shared_ptr<arrow::Schema> schema_;
  std::vector<int> rg_indices_;
  std::vector<int> leaf_column_indices_;
  uint64_t first_rg_slice_offset_;
  uint64_t total_rows_;

  bool loaded_{false};
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches_;
  size_t current_batch_index_{0};
};

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> ParquetFormatReader::read_with_range(
    const uint64_t& start_offset, const uint64_t& end_offset) {
  ARROW_ASSIGN_OR_RAISE(auto plan, internal::plan_range_row_groups(row_group_infos_, start_offset, end_offset, path_));
  ARROW_ASSIGN_OR_RAISE(auto projected_schema, internal::build_projected_schema(schema_, needed_columns_, path_));

  // Use RangeRecordBatchReader which internally uses ReadRowGroups for batch I/O
  return std::make_shared<RangeRecordBatchReader>(file_reader_, std::move(projected_schema), std::move(plan.rg_indices),
                                                  projected_leaf_column_indices_, plan.first_rg_slice_offset,
                                                  plan.total_rows);
}

arrow::Result<std::shared_ptr<FormatReader>> ParquetFormatReader::clone_reader() {
  assert(file_reader_);

  ARROW_ASSIGN_OR_RAISE(
      auto parquet_reader,
      create_parquet_file_reader(fs_, path_, properties_, key_retriever_, file_reader_->parquet_reader()->metadata(),
                                 footer_buffer_, file_size_, footer_size_, disable_talon_before_open_));
  return std::shared_ptr<ParquetFormatReader>(new ParquetFormatReader(*this, std::move(parquet_reader)));
}

ParquetFormatReader::ParquetFormatReader(const ParquetFormatReader& other,
                                         std::shared_ptr<::parquet::arrow::FileReader> cloned_file_reader)
    : path_(other.path_),
      fs_(other.fs_),
      schema_(other.schema_),
      properties_(other.properties_),
      needed_columns_(other.needed_columns_),
      key_retriever_(other.key_retriever_),
      file_size_(other.file_size_),
      footer_size_(other.footer_size_),
      disable_talon_before_open_(other.disable_talon_before_open_),
      has_column_keys_(other.has_column_keys_),
      footer_buffer_(other.footer_buffer_),
      projected_leaf_column_indices_(other.projected_leaf_column_indices_),
      row_group_infos_(other.row_group_infos_),
      file_reader_(std::move(cloned_file_reader)) {}

static arrow::Future<std::vector<std::shared_ptr<arrow::RecordBatch>>> collect_parquet_batches(
    const std::shared_ptr<::parquet::arrow::FileReader>& reader,
    const std::vector<int>& groups,
    std::vector<int> columns,
    arrow::internal::Executor* executor,
    const bool has_column_keys) {
  if (!has_column_keys || groups.size() <= 1) {
    ARROW_ASSIGN_OR_RAISE(auto gen, reader->GetRecordBatchGenerator(reader, groups, columns, executor, 0));
    PARQUET_CATCH_AND_RETURN(arrow::CollectAsyncGenerator(std::move(gen)));
  }

  // Arrow 17's WhenBuffered can request a column key without catching Parquet
  // exceptions. Start each group inside a catch so a later failure
  // completes the Future instead of escaping an Arrow continuation.
  using Batch = std::shared_ptr<arrow::RecordBatch>;
  using Generator = arrow::AsyncGenerator<Batch>;
  arrow::AsyncGenerator<Generator> per_group = [reader, groups, columns = std::move(columns), executor,
                                                i = size_t{0}]() mutable -> arrow::Future<Generator> {
    if (i == groups.size()) {
      return arrow::AsyncGeneratorEnd<Generator>();
    }
    ARROW_ASSIGN_OR_RAISE(auto gen, reader->GetRecordBatchGenerator(reader, {groups[i++]}, columns, executor, 0));
    return Generator([gen = std::move(gen)]() -> arrow::Future<Batch> { PARQUET_CATCH_AND_RETURN(gen()); });
  };
  return arrow::CollectAsyncGenerator(arrow::MakeConcatenatedGenerator(std::move(per_group)));
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> ParquetFormatReader::read_with_range_async(
    uint64_t start_offset, uint64_t end_offset) {
  using ResultType = arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>;

  FOLLY_ARROW_ASSIGN_OR_RAISE(auto plan,
                              internal::plan_range_row_groups(row_group_infos_, start_offset, end_offset, path_));
  // The generator is configured with Parquet leaf indices, while the returned
  // Arrow reader must expose the corresponding top-level projected schema.
  FOLLY_ARROW_ASSIGN_OR_RAISE(auto projected_schema, internal::build_projected_schema(schema_, needed_columns_, path_));

  // Defer both generator work and executor binding until the future is consumed.
  // Building this SemiFuture does not create or select a thread pool: Folly keeps
  // a DeferredExecutor placeholder until via() or get() supplies the executor.
  return folly::makeSemiFuture().deferExValue(
      [file_reader = file_reader_, has_column_keys = has_column_keys_, rg_indices = std::move(plan.rg_indices),
       projected_leaf_column_indices = projected_leaf_column_indices_,
       first_rg_slice_offset = plan.first_rg_slice_offset, total_rows = plan.total_rows,
       projected_schema = std::move(projected_schema)](folly::Executor::KeepAlive<> executor,
                                                       folly::Unit) mutable -> folly::SemiFuture<ResultType> {
        // The callback now receives a concrete KeepAlive token for the consumer's
        // executor. The Arrow adapter only retains that token and forwards work;
        // it does not create an executor or worker thread.
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_executor, MakeFollyArrowExecutor(std::move(executor)));
        // Resolve the future only after all selected row groups are materialized;
        // the returned RecordBatchReader is not progressively fed by the generator.
        auto arrow_future = collect_parquet_batches(file_reader, rg_indices, std::move(projected_leaf_column_indices),
                                                    arrow_executor.get(), has_column_keys);
        return bridge_arrow_future(
            arrow_future.Then([first_rg_slice_offset, total_rows, projected_schema = std::move(projected_schema)](
                                  std::vector<std::shared_ptr<arrow::RecordBatch>> batches)
                                  -> arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> {
              return internal::slice_batches_to_range_reader(std::move(batches), first_rg_slice_offset, total_rows,
                                                             std::move(projected_schema));
            }),
            std::move(arrow_executor));
      });
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> ParquetFormatReader::take_async(
    const std::vector<int64_t>& row_indices) {
  // Keep one row-group id per requested row for final remapping.
  FOLLY_ARROW_ASSIGN_OR_RAISE(auto chunk_indices, get_chunk_indices(row_indices));

  // take() requires sorted row indices, so row-group ids are nondecreasing and
  // adjacent de-duplication is enough to decode every touched row group once.
  auto unique_chunk_indices = chunk_indices;
  unique_chunk_indices.erase(std::unique(unique_chunk_indices.begin(), unique_chunk_indices.end()),
                             unique_chunk_indices.end());

  // As with range reads, keep the executor unbound while constructing the
  // SemiFuture. Folly binds its DeferredExecutor placeholder only when the
  // consumer drives the future with via() or get().
  return folly::makeSemiFuture().deferExValue(
      [file_reader = file_reader_, has_column_keys = has_column_keys_, row_indices,
       chunk_indices = std::move(chunk_indices), unique_chunk_indices = std::move(unique_chunk_indices),
       projected_leaf_column_indices = projected_leaf_column_indices_, row_group_infos = row_group_infos_](
          folly::Executor::KeepAlive<> executor,
          folly::Unit) mutable -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> {
        // KeepAlive is now the concrete consumer executor token. This adapter
        // forwards Arrow work to it without creating a separate thread pool.
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_executor, MakeFollyArrowExecutor(std::move(executor)));
        // Read complete row groups once. Exact row selection happens after the
        // generator output is concatenated below.
        auto arrow_future =
            collect_parquet_batches(file_reader, unique_chunk_indices, std::move(projected_leaf_column_indices),
                                    arrow_executor.get(), has_column_keys);
        return bridge_arrow_future(
            arrow_future.Then(
                [row_indices = std::move(row_indices), chunk_indices = std::move(chunk_indices),
                 unique_chunk_indices = std::move(unique_chunk_indices),
                 row_group_infos = std::move(row_group_infos)](std::vector<std::shared_ptr<arrow::RecordBatch>> batches)
                    -> arrow::Result<std::shared_ptr<arrow::Table>> {
                  // Generator output is ordered by unique_chunk_indices. Record
                  // each row group's base offset in the concatenated table.
                  ARROW_ASSIGN_OR_RAISE(auto table, arrow::Table::FromRecordBatches(batches));
                  // Translate file-global row indices into offsets in the dense
                  // table containing only the selected row groups.
                  auto table_take_indices =
                      internal::compute_take_indices(row_group_infos, row_indices, chunk_indices, unique_chunk_indices);
                  // Materialize exactly the requested rows in caller order.
                  return CopySelectedRows(table, table_take_indices);
                }),
            std::move(arrow_executor));
      });
}

}  // namespace milvus_storage::parquet
