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

#include "tracing/runtime.h"

#include "milvus-storage/format/parquet/parquet_format_reader.h"

#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <iostream>
#include <fmt/format.h>

#include <arrow/array/util.h>
#include <arrow/buffer.h>
#include <arrow/extension_type.h>
#include <arrow/io/caching.h>
#include <arrow/record_batch.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/table_builder.h>
#include <arrow/type.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/util/ubsan.h>
#include <folly/futures/Promise.h>
#include <parquet/file_reader.h>
#include <parquet/arrow/schema.h>
#include <parquet/bloom_filter.h>
#include <parquet/bloom_filter_reader.h>
#include <parquet/exception.h>
#include <parquet/metadata.h>
#include <parquet/statistics.h>
#include <parquet/type_fwd.h>

#include "milvus-storage/format/parquet/folly_arrow_executor.h"
#include "milvus-storage/format/parquet/key_retriever.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/macro.h"  // for UNLIKELY
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"

namespace milvus_storage::parquet {

static constexpr int64_t kParquetFooterTrailerSize = 8;
static constexpr int64_t kParquetMagicSize = 4;
static constexpr char kParquetMagic[] = "PAR1";

class ParquetChunkBloomFilter final : public ChunkBloomFilter {
  public:
  ParquetChunkBloomFilter(std::unique_ptr<::parquet::BloomFilter> filter, std::shared_ptr<arrow::DataType> type)
      : filter_(std::move(filter)), type_(std::move(type)) {}

  arrow::Result<bool> may_contain(const arrow::Scalar& value) const override {
    if (!value.is_valid || !value.type->Equals(type_)) {
      return arrow::Status::Invalid("Bloom filter requires a non-null scalar of type ", type_->ToString());
    }

    switch (type_->id()) {
      case arrow::Type::INT8:
        return filter_->FindHash(filter_->Hash(static_cast<const arrow::Int8Scalar&>(value).value));
      case arrow::Type::UINT8:
        return filter_->FindHash(filter_->Hash(static_cast<const arrow::UInt8Scalar&>(value).value));
      case arrow::Type::INT16:
        return filter_->FindHash(filter_->Hash(static_cast<const arrow::Int16Scalar&>(value).value));
      case arrow::Type::UINT16:
        return filter_->FindHash(filter_->Hash(static_cast<const arrow::UInt16Scalar&>(value).value));
      case arrow::Type::INT32:
        return filter_->FindHash(filter_->Hash(static_cast<const arrow::Int32Scalar&>(value).value));
      case arrow::Type::UINT32:
        return filter_->FindHash(
            filter_->Hash(static_cast<int32_t>(static_cast<const arrow::UInt32Scalar&>(value).value)));
      case arrow::Type::INT64:
        return filter_->FindHash(filter_->Hash(static_cast<const arrow::Int64Scalar&>(value).value));
      case arrow::Type::UINT64:
        return filter_->FindHash(
            filter_->Hash(static_cast<int64_t>(static_cast<const arrow::UInt64Scalar&>(value).value)));
      case arrow::Type::STRING:
      case arrow::Type::BINARY:
      case arrow::Type::LARGE_STRING:
      case arrow::Type::LARGE_BINARY: {
        const auto bytes = static_cast<const arrow::BaseBinaryScalar&>(value).view();
        if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
          return arrow::Status::Invalid("Scalar exceeds the Parquet BYTE_ARRAY length limit");
        }
        const ::parquet::ByteArray encoded(static_cast<uint32_t>(bytes.size()),
                                           reinterpret_cast<const uint8_t*>(bytes.data()));
        return filter_->FindHash(filter_->Hash(&encoded));
      }
      default:
        return arrow::Status::NotImplemented("Bloom filter lookup for Arrow type ", type_->ToString());
    }
  }

  private:
  const std::unique_ptr<::parquet::BloomFilter> filter_;
  const std::shared_ptr<arrow::DataType> type_;
};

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
        result.bloom_filter = std::make_shared<ParquetChunkBloomFilter>(std::move(filter), type);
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

static arrow::Result<std::vector<ChunkMetadata>> try_build_row_group_infos(
    const std::shared_ptr<::parquet::FileMetaData>& metadata);
static arrow::Result<std::vector<ChunkMetadata>> create_row_group_infos_from_metadata(
    const std::shared_ptr<::parquet::FileMetaData>& metadata,
    const std::vector<int>& column_indices,
    const std::string& path,
    std::vector<ChunkMetadata> row_group_infos = {});
static ::parquet::ReaderProperties make_reader_properties(
    const std::function<std::string(const std::string&)>& key_retriever);
static std::shared_ptr<arrow::Buffer> try_read_footer_buffer(const std::shared_ptr<arrow::io::RandomAccessFile>& file,
                                                             uint64_t file_size,
                                                             uint64_t footer_size);
static std::shared_ptr<::parquet::FileMetaData> try_parse_footer_metadata(
    const std::shared_ptr<arrow::Buffer>& suffix, const ::parquet::ReaderProperties& reader_props);
static arrow::Result<::parquet::ArrowReaderProperties> make_arrow_reader_properties(
    const std::shared_ptr<const milvus_storage::api::Properties>& properties);
static arrow::Result<std::shared_ptr<::parquet::arrow::FileReader>> create_parquet_file_reader(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& file_path,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    std::shared_ptr<::parquet::FileMetaData> metadata = nullptr,
    uint64_t file_size = 0,
    uint64_t footer_size = 0);
static arrow::Status open_parquet_with_footer(::parquet::arrow::FileReaderBuilder& builder,
                                              const std::shared_ptr<arrow::io::RandomAccessFile>& file,
                                              const ::parquet::ReaderProperties& reader_props);
static arrow::Future<std::shared_ptr<arrow::Buffer>> read_footer_range_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    int64_t position,
    int64_t nbytes,
    const std::shared_ptr<arrow::internal::Executor>& executor);
static std::optional<uint32_t> try_parse_footer_length(const std::shared_ptr<arrow::Buffer>& buffer,
                                                       const int64_t expected_read_size,
                                                       const int64_t file_size);
static std::shared_ptr<::parquet::FileMetaData> try_parse_plain_footer_metadata(
    const std::shared_ptr<arrow::Buffer>& metadata_buffer,
    const uint32_t metadata_length,
    const ::parquet::ReaderProperties& reader_props);
static int get_leaf_column_count(const std::shared_ptr<arrow::DataType>& type);
static std::vector<int> get_leaf_column_offsets_by_field(const arrow::Schema& file_schema);
static arrow::Result<std::vector<int>> get_leaf_column_indices(const arrow::Schema& file_schema,
                                                               const std::vector<std::string>& needed_columns,
                                                               const std::string& path);

template <typename ArrowFuture, typename T = typename ArrowFuture::SyncType>
static folly::SemiFuture<T> bridge_arrow_future(
    ArrowFuture arrow_future, std::shared_ptr<arrow::internal::Executor> executor_keep_alive = nullptr) {
  // Arrow defines SyncType as Status for Future<> and Result<V> for Future<V>.
  // The optional executor is retained only for callers whose Arrow work uses
  // a short-lived adapter; it does not affect continuation scheduling here.
  folly::Promise<T> promise;
  auto semi_future = promise.getSemiFuture();
  arrow_future.AddCallback([storage_context = tracing::Capture(), promise = std::move(promise),
                            executor_keep_alive = std::move(executor_keep_alive)](const T& result) mutable {
    tracing::ContextScope storage_scope(storage_context);
    tracing::StartCurrent();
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
    arrow_future.AddCallback([storage_context = tracing::Capture(), transferred, executor](const T& result) mutable {
      tracing::ContextScope storage_scope(storage_context);
      tracing::StartCurrent();
      arrow::Status spawn_status;
      try {
        spawn_status = executor->Spawn([storage_context = tracing::Capture(), transferred, result]() mutable {
          tracing::ContextScope storage_scope(storage_context);
          tracing::StartCurrent();
          transferred.MarkFinished(std::move(result));
        });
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
  try {
    std::vector<ChunkMetadata> row_group_infos;
    auto key_value_metadata = metadata->key_value_metadata();
    if (!key_value_metadata) {
      return row_group_infos;
    }

    auto row_group_meta_result = key_value_metadata->Get(ROW_GROUP_META_KEY);
    if (!row_group_meta_result.ok()) {
      return row_group_infos;
    }

    auto row_group_metadatas = RowGroupMetadataVector::Deserialize(row_group_meta_result.ValueOrDie());
    row_group_infos.reserve(row_group_metadatas.size());
    size_t offset = 0;
    for (size_t i = 0; i < row_group_metadatas.size(); ++i) {
      auto row_group_metadata = row_group_metadatas.Get(i);
      row_group_infos.emplace_back(ChunkMetadata{
          .start_offset = offset,
          .end_offset = offset + row_group_metadata.row_num(),
          .memory_size = row_group_metadata.memory_size(),
      });
      offset += row_group_metadata.row_num();
    }

    return row_group_infos;
  } catch (const std::bad_alloc& e) {
    return arrow::Status::OutOfMemory("Failed to build parquet row-group metadata: ", e.what());
  } catch (const std::exception& e) {
    return arrow::Status::Invalid("Invalid parquet row-group metadata: ", e.what());
  } catch (...) {
    return arrow::Status::Invalid("Unknown exception while parsing parquet row-group metadata");
  }
}

static arrow::Result<std::vector<ChunkMetadata>> create_row_group_infos_from_metadata(
    const std::shared_ptr<::parquet::FileMetaData>& metadata,
    const std::vector<int>& column_indices,
    const std::string& path,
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
    row_group_infos.reserve(metadata->num_row_groups());
    size_t offset = 0;
    for (int i = 0; i < metadata->num_row_groups(); ++i) {
      auto row_group_meta = metadata->RowGroup(i);
      auto total_byte_size = row_group_meta->total_byte_size();
      if (total_byte_size < 0) {
        return arrow::Status::Invalid(
            fmt::format("Parquet row-group total byte size is negative. [path={}, row_group={}]", path, i));
      }
      row_group_infos.emplace_back(ChunkMetadata{
          .start_offset = offset,
          .end_offset = offset + static_cast<size_t>(row_group_meta->num_rows()),
          .memory_size = static_cast<uint64_t>(total_byte_size),
      });
      offset += row_group_meta->num_rows();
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
      const auto size = row_group->ColumnChunk(column_index)->total_compressed_size();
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
                                         uint64_t footer_size)
    : path_(path),
      fs_(fs),
      schema_(nullptr),
      properties_(properties),
      needed_columns_(needed_columns),
      key_retriever_(key_retriever),
      file_size_(file_size),
      footer_size_(footer_size),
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

// Parquet file trailer: [4B footer_length (LE)] [4B magic "PAR1"].
// Pre-read the parquet footer in a single IO instead of Arrow's default 2-step approach.
// Returns nullptr on any failure, letting the caller fall back to Arrow's normal path.
static std::shared_ptr<arrow::Buffer> try_read_footer_buffer(const std::shared_ptr<arrow::io::RandomAccessFile>& file,
                                                             uint64_t file_size,
                                                             uint64_t footer_size) {
  const auto offset = static_cast<int64_t>(file_size - footer_size);
  const auto size = static_cast<int64_t>(footer_size);
  std::shared_ptr<arrow::Buffer> suffix;
  if (auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(file.get())) {
    auto maybe_buf = arrow::AllocateResizableBuffer(size, file->io_context().pool());
    if (!maybe_buf.ok()) {
      return nullptr;
    }
    auto buf = std::move(maybe_buf).ValueOrDie();
    auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(async_file);
    auto read_future = talon_file ? talon_file->ReadExactAtAsync(offset, size, buf->mutable_data())
                                  : async_file->ReadAtAsyncInto(offset, size, buf->mutable_data());
    const auto& read_result = read_future.result();
    if (!read_result.ok()) {
      return nullptr;
    }
    const auto bytes_read = *read_result;
    if (bytes_read < 0 || bytes_read > size || !buf->Resize(bytes_read).ok()) {
      return nullptr;
    }
    suffix = std::shared_ptr<arrow::Buffer>(std::move(buf));
  } else {
    auto suffix_result = file->ReadAt(offset, size);
    if (!suffix_result.ok()) {
      return nullptr;
    }
    suffix = *suffix_result;
  }
  if (!suffix || suffix->size() < kParquetFooterTrailerSize) {
    return nullptr;
  }
  const uint8_t* data = suffix->data();

  // Parse footer_length from the 4 bytes before the magic.
  const auto footer_length = arrow::util::SafeLoadAs<uint32_t>(data + suffix->size() - kParquetFooterTrailerSize);

  // Validate magic bytes and ensure the suffix covers the entire Thrift metadata.
  if (std::memcmp(data + suffix->size() - kParquetMagicSize, kParquetMagic, kParquetMagicSize) != 0 ||
      static_cast<int64_t>(footer_length) > suffix->size() - kParquetFooterTrailerSize) {
    return nullptr;
  }

  return suffix;
}

static std::shared_ptr<::parquet::FileMetaData> try_parse_footer_metadata(
    const std::shared_ptr<arrow::Buffer>& suffix, const ::parquet::ReaderProperties& reader_props) {
  if (!suffix) {
    return nullptr;
  }

  if (suffix->size() < kParquetFooterTrailerSize) {
    return nullptr;
  }
  const uint8_t* data = suffix->data();
  auto footer_length = arrow::util::SafeLoadAs<uint32_t>(data + suffix->size() - kParquetFooterTrailerSize);
  if (static_cast<int64_t>(footer_length) > suffix->size() - kParquetFooterTrailerSize) {
    return nullptr;
  }

  // Deserialize the Thrift FileMetaData from the suffix buffer.
  const uint8_t* thrift_data = data + suffix->size() - kParquetFooterTrailerSize - footer_length;
  try {
    return ::parquet::FileMetaData::Make(thrift_data, &footer_length, reader_props);
  } catch (...) {
    return nullptr;
  }
}

static arrow::Result<std::shared_ptr<::parquet::arrow::FileReader>> create_parquet_file_reader(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& file_path,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    std::shared_ptr<::parquet::FileMetaData> metadata,
    uint64_t file_size,
    uint64_t footer_size) {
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

  std::shared_ptr<arrow::io::RandomAccessFile> parquet_file;
  if (file_size > 0) {
    // Use pre-known file size to skip the S3 HEAD request that OpenInputFile(path) would trigger.
    arrow::fs::FileInfo file_info(file_path, arrow::fs::FileType::File);
    file_info.set_size(static_cast<int64_t>(file_size));
    ARROW_ASSIGN_OR_RAISE(parquet_file, fs->OpenInputFile(file_info));
  } else {
    ARROW_ASSIGN_OR_RAISE(parquet_file, fs->OpenInputFile(file_path));
  }

  if (!key_retriever && footer_size > 0 && !metadata && file_size > 0 && footer_size <= file_size) {
    auto footer_buffer = try_read_footer_buffer(parquet_file, file_size, footer_size);
    metadata = try_parse_footer_metadata(footer_buffer, reader_props);
  }

  if (metadata) {
    ARROW_RETURN_NOT_OK(builder.Open(parquet_file, reader_props, metadata));
  } else {
    ARROW_RETURN_NOT_OK(open_parquet_with_footer(builder, parquet_file, reader_props));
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
  auto cache_options = arrow_reader_props.cache_options();
  auto hole_size_limit =
      milvus_storage::api::GetValueNoError<int64_t>(properties, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT);
  auto range_size_limit =
      milvus_storage::api::GetValueNoError<int64_t>(properties, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT);
  if (hole_size_limit > 0) {
    cache_options.hole_size_limit = hole_size_limit;
  }
  if (range_size_limit > 0) {
    cache_options.range_size_limit = range_size_limit;
  }
  // Arrow's reader defaults to a lazy cache, which fetches one coalesced range at a time as decoding reaches it.
  // Every call here pre-buffers only the row groups it decodes, so an eager cache holds no more bytes; it requests
  // the ranges together.
  cache_options.lazy = milvus_storage::api::GetValueNoError<bool>(properties, PROPERTY_READER_PARQUET_PREBUFFER_LAZY);
  if (cache_options.range_size_limit <= cache_options.hole_size_limit) {
    return arrow::Status::Invalid(fmt::format(
        "{} must be greater than {} for Arrow read-range coalescing. [range_size_limit={}, hole_size_limit={}]",
        PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT,
        cache_options.range_size_limit, cache_options.hole_size_limit));
  }
  arrow_reader_props.set_cache_options(cache_options);
  return arrow_reader_props;
}

std::string ParquetFormatReader::MetaTrait::cache_key(const api::ColumnGroupFile& file) {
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
    const std::shared_ptr<ParquetFormatReader>& reader, const api::ColumnGroupFile& file) {
  if (!reader || !reader->file_reader_ || !reader->file_reader_->parquet_reader()) {
    return arrow::Status::Invalid("Cannot create parquet metadata from an unopened reader");
  }

  auto parquet_metadata = reader->file_reader_->parquet_reader()->metadata();
  if (!parquet_metadata) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file metadata. [path={}]", reader->path_));
  }
  if (!reader->schema_) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file schema. [path={}]", reader->path_));
  }

  auto metadata = std::make_shared<Metadata>();
  metadata->cache_key = cache_key(file);
  metadata->path = reader->path_;
  metadata->file_schema = reader->schema_;
  metadata->row_group_infos = reader->row_group_infos_;
  // Read sizes depend on the reader's projection, not just the cached file.
  for (auto& info : metadata->row_group_infos) {
    info.read_size.reset();
  }
  metadata->cache_size = parquet_metadata->size();
  metadata->payload.fs = reader->fs_;
  if (!reader->key_retriever_) {
    metadata->payload.parquet_metadata = std::move(parquet_metadata);
  }
  metadata->payload.properties = reader->properties_;
  metadata->payload.key_retriever = reader->key_retriever_;

  MetadataPtr metadata_ptr = std::move(metadata);
  return metadata_ptr;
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
  ARROW_RETURN_NOT_OK(reader->open());
  return create_metadata_from_reader(reader, file);
}

folly::SemiFuture<arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr>>
ParquetFormatReader::MetaTrait::load_metadata_async(const api::ColumnGroupFile& file,
                                                    const std::shared_ptr<const api::Properties>& properties,
                                                    const milvus_storage::KeyRetriever& key_retriever) {
  // Metadata loading is deferred so same-key cache followers can join the
  // singleflight before footer work starts.
  return folly::makeSemiFuture().deferValue(
      [storage_context = tracing::Capture(), file, properties,
       key_retriever](folly::Unit) -> folly::SemiFuture<arrow::Result<ParquetFormatReader::MetaTrait::MetadataPtr>> {
        tracing::ContextScope storage_scope(storage_context);
        tracing::StartCurrent();
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
        auto reader = std::make_shared<ParquetFormatReader>(
            std::move(fs), uri.key, properties, std::vector<std::string>{}, key_retriever,
            file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
        // Keep the temporary reader alive until its immutable metadata snapshot
        // has been built from the opened footer.
        return reader->open_async().deferValue([storage_context = tracing::Capture(), reader = std::move(reader),
                                                file](arrow::Status status) -> arrow::Result<MetadataPtr> {
          tracing::ContextScope storage_scope(storage_context);
          tracing::StartCurrent();
          ARROW_RETURN_NOT_OK(status);
          return create_metadata_from_reader(reader, file);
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
  if (!metadata->payload.key_retriever && !metadata->payload.parquet_metadata) {
    return arrow::Status::Invalid(
        fmt::format("Cannot open parquet reader from metadata without parquet footer. [path={}]", metadata->path));
  }

  std::shared_ptr<::parquet::FileMetaData> parquet_metadata;
  if (!metadata->payload.key_retriever) {
    parquet_metadata = metadata->payload.parquet_metadata;
  }

  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);

  ARROW_ASSIGN_OR_RAISE(
      auto file_reader,
      create_parquet_file_reader(metadata->payload.fs, metadata->path, metadata->payload.properties,
                                 metadata->payload.key_retriever, std::move(parquet_metadata), file_size, footer_size));

  auto reader =
      std::make_shared<ParquetFormatReader>(metadata->payload.fs, metadata->path, metadata->payload.properties,
                                            needed_columns, metadata->payload.key_retriever, file_size, footer_size);
  reader->schema_ = metadata->file_schema;
  reader->file_reader_ = std::shared_ptr<::parquet::arrow::FileReader>(std::move(file_reader));
  ARROW_RETURN_NOT_OK(reader->set_needed_columns(needed_columns));
  ARROW_ASSIGN_OR_RAISE(reader->row_group_infos_,
                        create_row_group_infos_from_metadata(reader->file_reader_->parquet_reader()->metadata(),
                                                             reader->projected_leaf_column_indices_, metadata->path,
                                                             metadata->row_group_infos));
  return reader;
}

folly::SemiFuture<arrow::Result<std::shared_ptr<ParquetFormatReader>>>
ParquetFormatReader::MetaTrait::create_from_metadata_async(MetadataPtr metadata,
                                                           const api::ColumnGroupFile& file,
                                                           const std::shared_ptr<arrow::Schema>& read_schema,
                                                           const std::vector<std::string>& needed_columns,
                                                           const std::string& predicate) {
  // A non-null key retriever identifies encrypted Parquet in this codebase. Encrypted
  // metadata reconstruction intentionally uses this deferred synchronous fallback;
  // the non-blocking async-open guarantee applies only to unencrypted files.
  return folly::makeSemiFuture().deferValue(
      [storage_context = tracing::Capture(), metadata = std::move(metadata), file, read_schema, needed_columns,
       predicate](folly::Unit) -> arrow::Result<std::shared_ptr<ParquetFormatReader>> {
        tracing::ContextScope storage_scope(storage_context);
        tracing::StartCurrent();
        return create_from_metadata(std::move(metadata), file, read_schema, needed_columns, predicate);
      });
}

arrow::Status ParquetFormatReader::open() {
  return tracing::Run(
      "storage.metadata.load",
      [&]() -> arrow::Status {
        assert(file_reader_ == nullptr);

        // create file reader
        ARROW_ASSIGN_OR_RAISE(auto file_reader,
                              create_parquet_file_reader(fs_, path_, properties_, key_retriever_,
                                                         nullptr /* metadata */, file_size_, footer_size_));
        return finish_open(std::move(file_reader));
      },
      false, "open", "parquet");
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
                          get_leaf_column_indices(*file_schema, needed_columns_, path_));
    ARROW_ASSIGN_OR_RAISE(auto row_group_infos, create_row_group_infos_from_metadata(
                                                    parquet_reader->metadata(), projected_leaf_column_indices, path_));
    ARROW_RETURN_NOT_OK(load_statistics(*file_reader, *file_schema, row_group_infos));

    // Commit only after schema, row-group metadata, and projection have all
    // been validated successfully. These moves do not allocate.
    file_reader_ = std::move(file_reader);
    schema_ = std::move(file_schema);
    row_group_infos_ = std::move(row_group_infos);
    projected_leaf_column_indices_ = std::move(projected_leaf_column_indices);
    return arrow::Status::OK();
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
    auto maybe_buffer = arrow::AllocateResizableBuffer(nbytes, file->io_context().pool());
    if (!maybe_buffer.ok()) {
      return arrow::Future<std::shared_ptr<arrow::Buffer>>::MakeFinished(maybe_buffer.status());
    }
    auto buffer = std::move(maybe_buffer).ValueUnsafe();
    auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(async_file);
    auto read_future = talon_file ? talon_file->ReadExactAtAsync(position, nbytes, buffer->mutable_data())
                                  : async_file->ReadAtAsyncInto(position, nbytes, buffer->mutable_data());
    return transfer_arrow_future(std::move(read_future), executor)
        .Then([storage_context = tracing::Capture(), buffer = std::move(buffer),
               nbytes](const int64_t bytes_read) mutable -> arrow::Result<std::shared_ptr<arrow::Buffer>> {
          tracing::ContextScope storage_scope(storage_context);
          tracing::StartCurrent();
          if (bytes_read < 0 || bytes_read > nbytes) {
            return arrow::Status::IOError("Invalid async read result: requested ", nbytes, " bytes but received ",
                                          bytes_read);
          }
          ARROW_RETURN_NOT_OK(buffer->Resize(bytes_read));
          return std::shared_ptr<arrow::Buffer>(std::move(buffer));
        });
  }

  return transfer_arrow_future(file->ReadAsync(file->io_context(), position, nbytes), executor);
}

// Arrow's native open issues the footer reads, including encrypted footers.
// Mark those requests while open is in progress. Async reads use the
// provider-native path and transfer completion to the caller's executor.
class ParquetOpenFile final : public arrow::io::RandomAccessFile {
  public:
  ParquetOpenFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                  std::shared_ptr<arrow::internal::Executor> executor,
                  std::optional<int64_t> file_size)
      : file_(std::move(file)), executor_(std::move(executor)), file_size_(file_size) {}

  void FinishOpen() {
    reading_footer_ = false;
    executor_.reset();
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
  bool reading_footer_ = true;
};

static arrow::Status open_parquet_with_footer(::parquet::arrow::FileReaderBuilder& builder,
                                              const std::shared_ptr<arrow::io::RandomAccessFile>& file,
                                              const ::parquet::ReaderProperties& reader_props) {
  auto footer_file = std::make_shared<ParquetOpenFile>(file, nullptr, std::nullopt);
  ARROW_RETURN_NOT_OK(builder.Open(footer_file, reader_props));
  footer_file->FinishOpen();
  return arrow::Status::OK();
}

static std::optional<uint32_t> try_parse_footer_length(const std::shared_ptr<arrow::Buffer>& buffer,
                                                       const int64_t expected_read_size,
                                                       const int64_t file_size) {
  if (!buffer || buffer->size() != expected_read_size || expected_read_size < kParquetFooterTrailerSize) {
    return std::nullopt;
  }

  const auto* trailer = buffer->data() + buffer->size() - kParquetFooterTrailerSize;
  const auto* magic = trailer + sizeof(uint32_t);
  if (std::memcmp(magic, kParquetMagic, kParquetMagicSize) != 0) {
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

// footer hint usable and unencrypted?
//   +-- no  --> nullptr (native fallback)
//   +-- yes --> read suffix --> valid trailer?
//                                  +-- no  --> nullptr
//                                  +-- yes --> full metadata?
//                                                 +-- yes --> parse suffix
//                                                 +-- no  --> read missing range --> parse
// This is an optimization-only path: I/O errors fail the Future, while an
// unusable hint or undecodable metadata returns nullptr to request fallback.
static arrow::Future<std::shared_ptr<::parquet::FileMetaData>> read_footer_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    const int64_t file_size,
    const int64_t footer_size,
    ::parquet::ReaderProperties reader_properties,
    const std::shared_ptr<arrow::internal::Executor>& executor) {
  using MetadataFuture = arrow::Future<std::shared_ptr<::parquet::FileMetaData>>;

  // footer_size is an optimization hint, not part of Parquet correctness.
  // Encrypted files and unusable hints are delegated to Parquet's native
  // open path by returning null metadata.
  if (reader_properties.file_decryption_properties() || footer_size < kParquetFooterTrailerSize ||
      footer_size > file_size) {
    return MetadataFuture::MakeFinished(nullptr);
  }

  // Read exactly the hinted suffix. A correct writer-provided hint normally
  // contains both the metadata and the 8-byte Parquet trailer in one request.
  auto footer_future = read_footer_range_async(file, file_size - footer_size, footer_size, executor);
  return footer_future.Then([storage_context = tracing::Capture(), file, file_size, footer_size,
                             reader_properties = std::move(reader_properties),
                             executor](const std::shared_ptr<arrow::Buffer>& footer_buffer) mutable -> MetadataFuture {
    tracing::ContextScope storage_scope(storage_context);
    tracing::StartCurrent();
    auto maybe_metadata_length = try_parse_footer_length(footer_buffer, footer_size, file_size);
    if (!maybe_metadata_length) {
      // The hint is stale, the file is encrypted, or this is not a valid
      // plaintext Parquet trailer. Let Parquet perform its native validation.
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

    // The hint contained the trailer but not the complete metadata.
    // Read only the missing metadata range; the trailer need not be
    // fetched again.
    const auto metadata_offset = file_size - kParquetFooterTrailerSize - static_cast<int64_t>(metadata_length);
    auto metadata_future = read_footer_range_async(file, metadata_offset, metadata_length, executor);
    return metadata_future.Then([storage_context = tracing::Capture(), reader_properties = std::move(reader_properties),
                                 metadata_length](const std::shared_ptr<arrow::Buffer>& metadata_buffer) {
      tracing::ContextScope storage_scope(storage_context);
      tracing::StartCurrent();
      return try_parse_plain_footer_metadata(metadata_buffer, metadata_length, reader_properties);
    });
  });
}

// read_footer_async --> metadata / nullptr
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
    std::shared_ptr<arrow::internal::Executor> executor) {
  using FileReaderFuture = arrow::Future<std::shared_ptr<::parquet::arrow::FileReader>>;

  if (file_size < 0) {
    return FileReaderFuture::MakeFinished(
        arrow::Status::Invalid(fmt::format("Parquet file size is negative. [file_size={}]", file_size)));
  }

  auto metadata_future = read_footer_async(file, file_size, footer_size, reader_properties, executor);
  return metadata_future.Then(
      [storage_context = tracing::Capture(), file = std::move(file), file_size, has_known_file_size,
       reader_properties = std::move(reader_properties), arrow_reader_properties = std::move(arrow_reader_properties),
       executor =
           std::move(executor)](const std::shared_ptr<::parquet::FileMetaData>& metadata) mutable -> FileReaderFuture {
        tracing::ContextScope storage_scope(storage_context);
        tracing::StartCurrent();
        try {
          std::shared_ptr<ParquetOpenFile> open_file;
          std::shared_ptr<arrow::io::RandomAccessFile> source = file;
          if (!metadata || !has_known_file_size) {
            // Native footer parsing needs provider-native ReadAsync routing.
            // A size resolved asynchronously must also be exposed through the
            // synchronous GetSize() called by Parquet's reader constructor.
            open_file = std::make_shared<ParquetOpenFile>(std::move(file), executor, file_size);
            source = open_file;
          }

          // Non-null metadata skips Parquet's native footer read. A nullptr is
          // the explicit fallback signal from read_footer_async.
          auto parquet_future = ::parquet::ParquetFileReader::OpenAsync(std::move(source), reader_properties, metadata);
          // Arrow 17 exposes a const Result in callbacks even when T is
          // move-only. Retain the sole Future for MoveResult() and explicitly
          // submit the CPU work so executor rejection can complete with Status.
          auto file_reader_future = FileReaderFuture::Make();
          try {
            parquet_future.AddCallback(
                [storage_context = tracing::Capture(), parquet_future, file_reader_future,
                 open_file = std::move(open_file), arrow_reader_properties = std::move(arrow_reader_properties),
                 executor](const arrow::Result<std::unique_ptr<::parquet::ParquetFileReader>>&) mutable {
                  tracing::ContextScope storage_scope(storage_context);
                  tracing::StartCurrent();
                  arrow::Status spawn_status;
                  try {
                    spawn_status =
                        executor->Spawn([storage_context = tracing::Capture(), parquet_future, file_reader_future,
                                         open_file = std::move(open_file),
                                         arrow_reader_properties = std::move(arrow_reader_properties)]() mutable {
                          tracing::ContextScope storage_scope(storage_context);
                          tracing::StartCurrent();
                          try {
                            const auto& parquet_result = parquet_future.result();
                            if (open_file) {
                              // The low-level reader now owns the source. Subsequent data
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

// lazy SemiFuture --> open file --> file size known?
//                                      +-- yes --> manifest size
//                                      +-- no  --> GetSizeAsync / Submit
//                                                       |
//                                          create_file_reader_async [Arrow]
//                                                       |
//                                             bridge_arrow_future
//                                                       |
//                                          finish_open [Folly, owns self]
folly::SemiFuture<arrow::Status> ParquetFormatReader::open_async() {
  return tracing::RunAsync(
      "storage.metadata.load",
      [&]() -> folly::SemiFuture<arrow::Status> {
        // Keep filesystem setup lazy: constructing the SemiFuture only retains the
        // reader. OpenInputFile and all I/O start when the future is consumed. The
        // storage layer never selects an executor: deferExValue receives the one
        // supplied by the consumer and only transfers open-time CPU continuations.
        auto self = shared_from_this();
        return folly::makeSemiFuture().deferExValue([storage_context = tracing::Capture(), self = std::move(self)](
                                                        folly::Executor::KeepAlive<> executor,
                                                        folly::Unit) mutable -> folly::SemiFuture<arrow::Status> {
          tracing::ContextScope storage_scope(storage_context);
          tracing::StartCurrent();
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

          // A manifest-provided size lets the filesystem skip its metadata
          // request. Zero means unknown and is resolved asynchronously below.
          std::shared_ptr<arrow::io::RandomAccessFile> file;
          if (self->file_size_ > 0) {
            arrow::fs::FileInfo file_info(self->path_, arrow::fs::FileType::File);
            file_info.set_size(static_cast<int64_t>(self->file_size_));
            FOLLY_ARROW_ASSIGN_OR_RAISE(file, self->fs_->OpenInputFile(file_info));
          } else {
            FOLLY_ARROW_ASSIGN_OR_RAISE(file, self->fs_->OpenInputFile(self->path_));
          }

          auto footer_stream = file;
          // The Arrow Future chain only constructs a complete file reader. It
          // does not publish intermediate state to this ParquetFormatReader.
          arrow::Future<std::shared_ptr<::parquet::arrow::FileReader>> file_reader_future;
          if (self->file_size_ > 0) {
            // The known size is already attached to the opened file.
            file_reader_future = create_file_reader_async(
                std::move(file), static_cast<int64_t>(self->file_size_), footer_size, /*has_known_file_size=*/true,
                std::move(reader_properties), std::move(arrow_reader_properties), arrow_executor);
          } else {
            // Resolve a missing size without blocking the consuming thread. A
            // native async file owns the request; the generic fallback submits
            // GetSize() to the executor already owned by the file's IOContext.
            arrow::Future<int64_t> file_size_future;
            if (auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(file.get())) {
              file_size_future = transfer_arrow_future(async_file->GetSizeAsync(), arrow_executor);
            } else {
              FOLLY_ARROW_ASSIGN_OR_RAISE(auto submitted_size_future,
                                          file->io_context().executor()->Submit([file] { return file->GetSize(); }));
              file_size_future = transfer_arrow_future(std::move(submitted_size_future), arrow_executor);
            }
            file_reader_future = file_size_future.Then([storage_context = tracing::Capture(), file = std::move(file),
                                                        footer_size, reader_properties = std::move(reader_properties),
                                                        arrow_reader_properties = std::move(arrow_reader_properties),
                                                        arrow_executor](const int64_t file_size) mutable {
              tracing::ContextScope storage_scope(storage_context);
              tracing::StartCurrent();
              // file_size is operation-local. ParquetOpenFile supplies it to
              // Parquet without updating ParquetFormatReader::file_size_.
              return create_file_reader_async(std::move(file), file_size, footer_size,
                                              /*has_known_file_size=*/false, std::move(reader_properties),
                                              std::move(arrow_reader_properties), std::move(arrow_executor));
            });
          }

          // Cross into Folly before publishing state. The Folly continuation
          // retains self until the provider callback has returned, so reader and
          // filesystem destruction cannot be triggered by the CRT callback.
          return bridge_arrow_future(std::move(file_reader_future), std::move(arrow_executor))
              .deferValue([storage_context = tracing::Capture(),
                           self, footer_stream = std::move(footer_stream)](
                              arrow::Result<std::shared_ptr<::parquet::arrow::FileReader>>&& file_reader_result)
                              -> arrow::Status {
                tracing::ContextScope storage_scope(storage_context);
                tracing::StartCurrent();
                if (!file_reader_result.ok()) {
                  const auto& status = file_reader_result.status();
                  return status.WithMessage(status.message(), " [path=", self->path_, "]");
                }

                auto file_reader = std::move(file_reader_result).ValueOrDie();
                (void)talon::internal::ControlTalonForFile(footer_stream.get(), false);
                // FIXME: Load Bloom filters asynchronously. finish_open() can issue
                // synchronous Bloom filter reads on the caller's executor.
                return self->finish_open(std::move(file_reader));
              });
        });
      },
      "open_async", "parquet");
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
  const auto leaf_offsets = get_leaf_column_offsets_by_field(schema);
  std::vector<int> fields;
  for (int index = 0; index < schema.num_fields(); ++index) {
    const auto& field = schema.field(index);
    // Leaf statistics cannot summarize a whole nested Arrow field.
    if (field->type()->num_fields() == 0 && leaf_offsets[index + 1] - leaf_offsets[index] == 1 &&
        (needed_columns_.empty() ||
         std::find(needed_columns_.begin(), needed_columns_.end(), field->name()) != needed_columns_.end())) {
      fields.push_back(index);
    }
  }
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

  auto metadata = file_reader_->parquet_reader()->metadata();
  if (!metadata || row_group_index >= metadata->num_row_groups()) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row group metadata is not available. [path={}, row_group={}]", path_, row_group_index));
  }

  const auto leaf_column_offsets_by_field = get_leaf_column_offsets_by_field(*schema_);
  if (leaf_column_offsets_by_field.back() != metadata->num_columns()) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row-group metadata does not match the file schema. [path={}]", path_));
  }

  auto row_group_meta = metadata->RowGroup(static_cast<int>(row_group_index));
  std::vector<uint64_t> column_weights;
  column_weights.reserve(schema_->num_fields());
  for (int field_index = 0; field_index < schema_->num_fields(); ++field_index) {
    uint64_t field_weight = 0;
    for (int leaf_column_index = leaf_column_offsets_by_field[field_index];
         leaf_column_index < leaf_column_offsets_by_field[field_index + 1]; ++leaf_column_index) {
      auto uncompressed_size = row_group_meta->ColumnChunk(leaf_column_index)->total_uncompressed_size();
      if (uncompressed_size < 0) {
        return arrow::Status::Invalid(
            fmt::format("Parquet column uncompressed size is negative. [path={}, row_group={}, column={}]", path_,
                        row_group_index, leaf_column_index));
      }
      auto column_weight = static_cast<uint64_t>(uncompressed_size);
      if (column_weight > std::numeric_limits<uint64_t>::max() - field_weight) {
        return arrow::Status::Invalid(
            fmt::format("Parquet top-level column size exceeds the uint64_t range. [path={}, row_group={}, field={}]",
                        path_, row_group_index, field_index));
      }
      field_weight += column_weight;
    }
    column_weights.emplace_back(field_weight);
  }
  return DistributeMemorySizes(row_group_infos_[row_group_index].memory_size, column_weights);
}

// Parquet uses a single schema_ (always derived from the file footer) rather than
// separate read_schema_/file_schema_ like Lance/Vortex. Projection needs both
// Arrow field indices and Parquet leaf column indices.
std::shared_ptr<arrow::Schema> ParquetFormatReader::get_schema() const { return schema_; }

static int get_leaf_column_count(const std::shared_ptr<arrow::DataType>& type) {
  if (type->id() == arrow::Type::EXTENSION) {
    const auto& extension_type = static_cast<const arrow::ExtensionType&>(*type);
    return get_leaf_column_count(extension_type.storage_type());
  }

  if (type->num_fields() == 0) {
    return 1;
  }

  int count = 0;
  for (int i = 0; i < type->num_fields(); ++i) {
    count += get_leaf_column_count(type->field(i)->type());
  }
  return count;
}

static std::vector<int> get_leaf_column_offsets_by_field(const arrow::Schema& file_schema) {
  std::vector<int> leaf_column_offsets_by_field;
  leaf_column_offsets_by_field.reserve(file_schema.num_fields() + 1);
  leaf_column_offsets_by_field.emplace_back(0);
  for (int field_index = 0; field_index < file_schema.num_fields(); ++field_index) {
    leaf_column_offsets_by_field.emplace_back(leaf_column_offsets_by_field.back() +
                                              get_leaf_column_count(file_schema.field(field_index)->type()));
  }
  return leaf_column_offsets_by_field;
}

static arrow::Result<std::vector<int>> get_leaf_column_indices(const arrow::Schema& file_schema,
                                                               const std::vector<std::string>& needed_columns,
                                                               const std::string& path) {
  // Build the start offset of each top-level Arrow field in the Parquet leaf-column list.
  // ReadRowGroup expects Parquet leaf-column indices, but needed_columns contains
  // top-level Arrow field names. Nested fields therefore need to expand to all
  // leaf columns under that top-level field, while preserving needed_columns order.
  // ex.
  //   schema fields: [id, user struct<age: int32, name: string>, score]
  //   Parquet leaf columns: [id, user.age, user.name, score]
  //   leaf_column_offsets_by_field: [0, 1, 3, 4]
  //   needed columns: [score, user]
  //   leaf column indices: [3, 1, 2]
  const auto leaf_column_offsets_by_field = get_leaf_column_offsets_by_field(file_schema);

  const int leaf_column_count = leaf_column_offsets_by_field.back();
  if (needed_columns.empty()) {
    // No projection: read every Parquet leaf column.
    std::vector<int> leaf_column_indices(leaf_column_count);
    std::iota(leaf_column_indices.begin(), leaf_column_indices.end(), 0);
    return leaf_column_indices;
  }

  // Resolve requested top-level fields in projection order and pre-compute output size.
  // Continue the example above:
  //   needed columns: [score, user]
  //   top-level field indices: [2, 1]
  //   projected leaf column count: 1 + 2 = 3
  std::vector<int> top_level_field_indices;
  top_level_field_indices.reserve(needed_columns.size());
  int projected_leaf_column_count = 0;
  for (const auto& column_name : needed_columns) {
    const int top_level_field_index = file_schema.GetFieldIndex(column_name);
    if (top_level_field_index < 0) {
      return arrow::Status::Invalid(fmt::format("Column '{}' not found in schema. [path={}]", column_name, path));
    }
    top_level_field_indices.emplace_back(top_level_field_index);
    projected_leaf_column_count +=
        leaf_column_offsets_by_field[top_level_field_index + 1] - leaf_column_offsets_by_field[top_level_field_index];
  }

  // Expand each top-level field to the leaf columns that Parquet ReadRowGroup expects.
  // The final order follows needed_columns, not file schema order.
  // ex.
  //   score -> leaf range [3, 4) -> [3]
  //   user  -> leaf range [1, 3) -> [1, 2]
  //   leaf column indices: [3, 1, 2]
  std::vector<int> leaf_column_indices;
  leaf_column_indices.reserve(projected_leaf_column_count);
  for (const int top_level_field_index : top_level_field_indices) {
    for (int column_index = leaf_column_offsets_by_field[top_level_field_index];
         column_index < leaf_column_offsets_by_field[top_level_field_index + 1]; ++column_index) {
      leaf_column_indices.emplace_back(column_index);
    }
  }

  return leaf_column_indices;
}

arrow::Status ParquetFormatReader::set_needed_columns(const std::vector<std::string>& needed_columns) {
  if (!schema_) {
    return arrow::Status::Invalid(fmt::format("Parquet file schema is not initialized. [path={}]", path_));
  }

  ARROW_ASSIGN_OR_RAISE(auto leaf_column_indices, get_leaf_column_indices(*schema_, needed_columns, path_));

  needed_columns_ = needed_columns;
  projected_leaf_column_indices_ = std::move(leaf_column_indices);

  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> ParquetFormatReader::get_chunk(const int& row_group_index) {
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
        std::shared_ptr<arrow::Table> table;
        assert(file_reader_);

        if (row_group_index >= row_group_infos_.size()) {
          return arrow::Status::Invalid(
              fmt::format("Row group index out of range [path={}, row_group_index={}, row_group_infos={}]", path_,
                          row_group_index, row_group_infos_.size()));
        }

        ARROW_RETURN_NOT_OK(file_reader_->ReadRowGroup(row_group_index, projected_leaf_column_indices_, &table));

        if (!table) {
          return arrow::Status::Invalid(
              fmt::format("Failed to read row group. Rowgroup Info: {}", row_group_infos_[row_group_index].ToString()));
        }

        return milvus_storage::ConvertTableToRecordBatch(table, false);
      },
      false, "get_chunk", "parquet");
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
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> {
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
      },
      false, "get_chunks", "parquet");
}

arrow::Result<std::vector<int>> ParquetFormatReader::get_chunk_indices(const std::vector<int64_t>& row_indices) {
  std::vector<int> chunk_indices;
  chunk_indices.reserve(row_indices.size());

  for (const auto& row_index : row_indices) {
    auto it = std::upper_bound(row_group_infos_.begin(), row_group_infos_.end(), row_index,
                               [](int64_t val, const ChunkMetadata& info) { return val < info.start_offset; });

    bool found = false;
    if (it != row_group_infos_.begin()) {
      auto prev = std::prev(it);
      if (row_index < prev->end_offset) {
        chunk_indices.emplace_back(std::distance(row_group_infos_.begin(), prev));
        found = true;
      }
    }

    if (!found) {
      return arrow::Status::Invalid(
          fmt::format("Row index out of range: {}. [path={}, valid_range=[0, {}]]", row_index, path_,
                      row_group_infos_.empty() ? "0" : std::to_string(row_group_infos_.back().end_offset)));
    }
  }
  assert(chunk_indices.size() == row_indices.size());

  return chunk_indices;
}

arrow::Result<std::shared_ptr<arrow::Table>> ParquetFormatReader::take(const std::vector<int64_t>& row_indices) {
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::shared_ptr<arrow::Table>> {
        ARROW_ASSIGN_OR_RAISE(auto chunk_indices, get_chunk_indices(row_indices));
        assert(chunk_indices.size() == row_indices.size());

        // Deduplicate chunk indices
        auto unique_chunk_indices = chunk_indices;
        unique_chunk_indices.erase(std::unique(unique_chunk_indices.begin(), unique_chunk_indices.end()),
                                   unique_chunk_indices.end());

        // The input row_indices must be sorted and unique
        ARROW_ASSIGN_OR_RAISE(auto table, get_chunks_internal(unique_chunk_indices));

        // Build a map of chunk_id -> offset in the result table
        std::unordered_map<int, int64_t> chunk_base_offsets;
        int64_t current_accumulated_rows = 0;
        for (int chunk_id : unique_chunk_indices) {
          chunk_base_offsets[chunk_id] = current_accumulated_rows;
          // Accumulate the number of rows for each chunk (end - start)
          const auto& rg_info = row_group_infos_[chunk_id];
          current_accumulated_rows += (rg_info.end_offset - rg_info.start_offset);
        }

        // Calculate take indices for each target row
        std::vector<int64_t> table_take_indices(row_indices.size());
        for (size_t i = 0; i < row_indices.size(); ++i) {
          int chunk_id = chunk_indices[i];
          // Formula: base_offset_in_table + (global_row_index - chunk_start_offset)
          table_take_indices[i] =
              chunk_base_offsets[chunk_id] + (row_indices[i] - row_group_infos_[chunk_id].start_offset);
        }

        ARROW_ASSIGN_OR_RAISE(table, CopySelectedRows(table, table_take_indices));
        return table;
      },
      false, "take", "parquet");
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
    return tracing::Run(
        "storage.format.read",
        [&]() -> arrow::Status {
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
        },
        false, "ReadNext", "parquet");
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
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> {
        if (row_group_infos_.empty()) {
          return arrow::Status::Invalid(fmt::format("Empty row group infos. [path={}]", path_));
        }

        if (start_offset >= end_offset || start_offset < row_group_infos_.front().start_offset ||
            end_offset > row_group_infos_.back().end_offset) {
          return arrow::Status::Invalid(fmt::format(
              "Invalid range: start_offset={}, end_offset={}. [path={}, valid_range=[{}, {}]]", start_offset,
              end_offset, path_, row_group_infos_.front().start_offset, row_group_infos_.back().end_offset));
        }

        std::vector<int> rg_indices;
        uint64_t first_rg_start_offset = 0;
        bool first_rg_found = false;

        for (size_t i = 0; i < row_group_infos_.size(); ++i) {
          const auto& rg_info = row_group_infos_[i];
          uint64_t rg_start = rg_info.start_offset;
          uint64_t rg_end = rg_info.end_offset;

          if (rg_end > start_offset && rg_start < end_offset) {
            rg_indices.emplace_back(i);
            if (!first_rg_found) {
              first_rg_start_offset = rg_start;
              first_rg_found = true;
            }
          }
        }

        assert(end_offset <= row_group_infos_[rg_indices.back()].end_offset);
        uint64_t first_rg_slice_offset = start_offset - first_rg_start_offset;
        uint64_t total_rows = end_offset - start_offset;

        auto projected_schema = schema_;
        if (!needed_columns_.empty()) {
          std::vector<std::shared_ptr<arrow::Field>> fields;
          fields.reserve(needed_columns_.size());
          for (const auto& column_name : needed_columns_) {
            const int top_level_field_index = schema_->GetFieldIndex(column_name);
            if (top_level_field_index < 0) {
              return arrow::Status::Invalid(
                  fmt::format("Column '{}' not found in schema. [path={}]", column_name, path_));
            }
            fields.emplace_back(schema_->field(top_level_field_index));
          }
          projected_schema = arrow::schema(std::move(fields));
        }

        // Use RangeRecordBatchReader which internally uses ReadRowGroups for batch I/O
        return std::make_shared<RangeRecordBatchReader>(file_reader_, projected_schema, std::move(rg_indices),
                                                        projected_leaf_column_indices_, first_rg_slice_offset,
                                                        total_rows);
      },
      false, "read_with_range", "parquet");
}

arrow::Result<std::shared_ptr<FormatReader>> ParquetFormatReader::clone_reader() {
  assert(file_reader_);

  ARROW_ASSIGN_OR_RAISE(auto parquet_reader, create_parquet_file_reader(fs_, path_, properties_, key_retriever_,
                                                                        file_reader_->parquet_reader()->metadata(),
                                                                        file_size_, footer_size_));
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
      projected_leaf_column_indices_(other.projected_leaf_column_indices_),
      row_group_infos_(other.row_group_infos_),
      file_reader_(std::move(cloned_file_reader)) {}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> ParquetFormatReader::read_with_range_async(
    uint64_t start_offset, uint64_t end_offset) {
  return tracing::RunAsync(
      "storage.format.read",
      [&]() -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> {
        using ResultType = arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>;

        if (row_group_infos_.empty()) {
          return folly::makeSemiFuture(
              ResultType(arrow::Status::Invalid(fmt::format("Empty row group infos. [path={}]", path_))));
        }

        if (start_offset >= end_offset || start_offset < row_group_infos_.front().start_offset ||
            end_offset > row_group_infos_.back().end_offset) {
          return folly::makeSemiFuture(ResultType(arrow::Status::Invalid(fmt::format(
              "Invalid range: start_offset={}, end_offset={}. [path={}, valid_range=[{}, {}]]", start_offset,
              end_offset, path_, row_group_infos_.front().start_offset, row_group_infos_.back().end_offset))));
        }

        // The requested offsets are file-local and half-open. Parquet decodes whole
        // overlapping row groups, so remember the first row-group boundary for trimming.
        std::vector<int> rg_indices;
        uint64_t first_rg_start_offset = 0;
        bool first_rg_found = false;
        for (size_t i = 0; i < row_group_infos_.size(); ++i) {
          const auto& rg_info = row_group_infos_[i];
          if (rg_info.end_offset > start_offset && rg_info.start_offset < end_offset) {
            rg_indices.push_back(static_cast<int>(i));
            if (!first_rg_found) {
              first_rg_start_offset = rg_info.start_offset;
              first_rg_found = true;
            }
          }
        }

        // These offsets describe the exact requested window inside the concatenated
        // row-group output produced by the async generator.
        uint64_t first_rg_slice_offset = start_offset - first_rg_start_offset;
        uint64_t total_rows = end_offset - start_offset;

        // The generator is configured with Parquet leaf indices, while the returned
        // Arrow reader must expose the corresponding top-level projected schema.
        auto projected_schema = schema_;
        if (!needed_columns_.empty()) {
          std::vector<std::shared_ptr<arrow::Field>> fields;
          fields.reserve(needed_columns_.size());
          for (const auto& column_name : needed_columns_) {
            const int top_level_field_index = schema_->GetFieldIndex(column_name);
            if (top_level_field_index < 0) {
              return folly::makeSemiFuture(ResultType(arrow::Status::Invalid(
                  fmt::format("Column '{}' not found in schema. [path={}]", column_name, path_))));
            }
            fields.emplace_back(schema_->field(top_level_field_index));
          }
          projected_schema = arrow::schema(std::move(fields));
        }

        // Defer both generator work and executor binding until the future is consumed.
        // Building this SemiFuture does not create or select a thread pool: Folly keeps
        // a DeferredExecutor placeholder until via() or get() supplies the executor.
        return folly::makeSemiFuture().deferExValue(
            [storage_context = tracing::Capture(), file_reader = file_reader_, rg_indices = std::move(rg_indices),
             projected_leaf_column_indices = projected_leaf_column_indices_, first_rg_slice_offset, total_rows,
             projected_schema = std::move(projected_schema)](folly::Executor::KeepAlive<> executor,
                                                             folly::Unit) mutable -> folly::SemiFuture<ResultType> {
              tracing::ContextScope storage_scope(storage_context);
              tracing::StartCurrent();
              // The callback now receives a concrete KeepAlive token for the consumer's
              // executor. The Arrow adapter only retains that token and forwards work;
              // it does not create an executor or worker thread.
              FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_executor, MakeFollyArrowExecutor(std::move(executor)));
              // file_reader is captured by shared ownership because Arrow may use it
              // after this continuation returns.
              FOLLY_ARROW_ASSIGN_OR_RAISE(
                  auto gen, file_reader->GetRecordBatchGenerator(file_reader, rg_indices, projected_leaf_column_indices,
                                                                 arrow_executor.get(), 0));

              // Resolve the future only after all selected row groups are materialized;
              // the returned RecordBatchReader is not progressively fed by the generator.
              auto arrow_future = arrow::CollectAsyncGenerator(std::move(gen));
              return bridge_arrow_future(
                  arrow_future.Then([storage_context = tracing::Capture(), first_rg_slice_offset, total_rows,
                                     projected_schema = std::move(projected_schema)](
                                        std::vector<std::shared_ptr<arrow::RecordBatch>> batches)
                                        -> arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> {
                    tracing::ContextScope storage_scope(storage_context);
                    tracing::StartCurrent();
                    // Keep the projected schema even when Arrow produces no batches.
                    if (batches.empty()) {
                      return arrow::RecordBatchReader::Make({}, projected_schema);
                    }

                    // Drop rows before start_offset from the first overlapping row group.
                    if (first_rg_slice_offset > 0) {
                      batches[0] = batches[0]->Slice(first_rg_slice_offset);
                    }

                    // The last overlapping row group may extend past end_offset. Trim
                    // only that suffix after accounting for the first-row-group slice.
                    int64_t total_in_batches = 0;
                    for (const auto& batch : batches) {
                      total_in_batches += batch->num_rows();
                    }
                    if (total_in_batches > static_cast<int64_t>(total_rows)) {
                      int64_t excess = total_in_batches - static_cast<int64_t>(total_rows);
                      auto& last = batches.back();
                      last = last->Slice(0, last->num_rows() - excess);
                    }

                    return arrow::RecordBatchReader::Make(std::move(batches), projected_schema);
                  }),
                  std::move(arrow_executor));
            });
      },
      "read_with_range_async", "parquet");
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> ParquetFormatReader::take_async(
    const std::vector<int64_t>& row_indices) {
  return tracing::RunAsync(
      "storage.format.read",
      [&]() -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> {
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
            [storage_context = tracing::Capture(), file_reader = file_reader_, row_indices,
             chunk_indices = std::move(chunk_indices), unique_chunk_indices = std::move(unique_chunk_indices),
             projected_leaf_column_indices = projected_leaf_column_indices_, row_group_infos = row_group_infos_](
                folly::Executor::KeepAlive<> executor,
                folly::Unit) mutable -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> {
              tracing::ContextScope storage_scope(storage_context);
              tracing::StartCurrent();
              // KeepAlive is now the concrete consumer executor token. This adapter
              // forwards Arrow work to it without creating a separate thread pool.
              FOLLY_ARROW_ASSIGN_OR_RAISE(auto arrow_executor, MakeFollyArrowExecutor(std::move(executor)));
              // Read complete row groups once. Exact row selection happens after the
              // generator output is concatenated below.
              FOLLY_ARROW_ASSIGN_OR_RAISE(auto gen, file_reader->GetRecordBatchGenerator(
                                                        file_reader, unique_chunk_indices,
                                                        projected_leaf_column_indices, arrow_executor.get(), 0));

              auto arrow_future = arrow::CollectAsyncGenerator(std::move(gen));
              return bridge_arrow_future(
                  arrow_future.Then(
                      [storage_context = tracing::Capture(), row_indices = std::move(row_indices),
                       chunk_indices = std::move(chunk_indices), unique_chunk_indices = std::move(unique_chunk_indices),
                       row_group_infos =
                           std::move(row_group_infos)](std::vector<std::shared_ptr<arrow::RecordBatch>> batches)
                          -> arrow::Result<std::shared_ptr<arrow::Table>> {
                        tracing::ContextScope storage_scope(storage_context);
                        tracing::StartCurrent();
                        // Generator output is ordered by unique_chunk_indices. Record
                        // each row group's base offset in the concatenated table.
                        ARROW_ASSIGN_OR_RAISE(auto table, arrow::Table::FromRecordBatches(batches));

                        std::unordered_map<int, int64_t> chunk_base_offsets;
                        int64_t current_accumulated_rows = 0;
                        for (int chunk_id : unique_chunk_indices) {
                          chunk_base_offsets[chunk_id] = current_accumulated_rows;
                          const auto& rg_info = row_group_infos[chunk_id];
                          current_accumulated_rows += (rg_info.end_offset - rg_info.start_offset);
                        }

                        // Translate file-global row indices into offsets in the dense
                        // table containing only the selected row groups.
                        std::vector<int64_t> table_take_indices(row_indices.size());
                        for (size_t i = 0; i < row_indices.size(); ++i) {
                          int chunk_id = chunk_indices[i];
                          table_take_indices[i] =
                              chunk_base_offsets[chunk_id] + (row_indices[i] - row_group_infos[chunk_id].start_offset);
                        }

                        // Materialize exactly the requested rows in caller order.
                        return CopySelectedRows(table, table_take_indices);
                      }),
                  std::move(arrow_executor));
            });
      },
      "take_async", "parquet");
}

}  // namespace milvus_storage::parquet
