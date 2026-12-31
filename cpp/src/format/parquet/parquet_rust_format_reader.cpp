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

#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"

#include <algorithm>
#include <cassert>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include <arrow/array/array_nested.h>
#include <arrow/array/array_primitive.h>
#include <arrow/record_batch.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <fmt/format.h>
#include <parquet/bloom_filter.h>
#include <parquet/exception.h>
#include <parquet/properties.h>

#include "format/parquet/parquet_common.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"
#include "parquet/parquet_bridge.h"

namespace milvus_storage::parquet {

static arrow::Result<std::vector<ChunkMetadata>> create_row_group_infos_from_rust_metadata(
    const std::shared_ptr<RustParquetMetadataHandle>& metadata,
    const std::vector<int>& column_indices,
    const std::string& path,
    std::vector<ChunkMetadata> row_group_infos = {}) {
  if (!metadata) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file metadata for file: {}", path));
  }
  auto stats = metadata->RowGroupStats();
  if (row_group_infos.empty()) {
    if (auto kv_value = metadata->GetKVMetaData(ROW_GROUP_META_KEY); kv_value.has_value()) {
      ARROW_ASSIGN_OR_RAISE(row_group_infos, internal::try_build_row_group_infos_from_kv(*kv_value));
    }
  }
  if (row_group_infos.empty()) {
    row_group_infos.reserve(stats.size());
    size_t offset = 0;
    for (size_t i = 0; i < stats.size(); ++i) {
      if (stats[i].num_rows < 0 || stats[i].total_byte_size < 0) {
        return arrow::Status::Invalid(
            fmt::format("Parquet row-group stats are negative. [path={}, row_group={}]", path, i));
      }
      if (static_cast<size_t>(stats[i].num_rows) > std::numeric_limits<size_t>::max() - offset) {
        return arrow::Status::Invalid(
            fmt::format("Parquet row-group row count exceeds size_t range. [path={}, row_group={}]", path, i));
      }
      row_group_infos.emplace_back(ChunkMetadata{
          .start_offset = offset,
          .end_offset = offset + static_cast<size_t>(stats[i].num_rows),
          .memory_size = static_cast<uint64_t>(stats[i].total_byte_size),
      });
      offset += static_cast<size_t>(stats[i].num_rows);
    }
  }
  if (row_group_infos.size() != stats.size()) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row-group metadata count does not match the footer. [path={}]", path));
  }
  for (size_t i = 0; i < row_group_infos.size(); ++i) {
    // Private row-group metadata drives chunk planning, so its row counts must
    // agree with the real Parquet row groups. Otherwise reads either run past the
    // decoded batches or silently return wrong/missing rows.
    const int64_t actual_rows = stats[i].num_rows;
    const auto& info = row_group_infos[i];
    if (actual_rows < 0 || info.end_offset < info.start_offset ||
        info.end_offset - info.start_offset != static_cast<uint64_t>(actual_rows)) {
      return arrow::Status::Invalid(
          fmt::format("Parquet row-group metadata row count does not match the footer. "
                      "[path={}, row_group={}, metadata_rows={}, footer_rows={}]",
                      path, i, info.end_offset - info.start_offset, actual_rows));
    }
    const auto read_size = metadata->RowGroupCompressedSize(i, column_indices);
    if (!read_size.ok()) {
      const auto& status = read_size.status();
      return status.WithMessage(status.message(), " [path=", path, "]");
    }
    row_group_infos[i].read_size = *read_size;
  }
  return row_group_infos;
}

ParquetRustFormatReader::ParquetRustFormatReader(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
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
      disable_talon_before_open_(disable_talon_before_open) {}

ParquetRustFormatReader::~ParquetRustFormatReader() = default;

std::string ParquetRustFormatReader::MetaTrait::cache_key(
    const api::ColumnGroupFile& file, const std::shared_ptr<const api::Properties>& /*properties*/) {
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);

  std::string key = fmt::format("parquet_rust:path={};file_size={};footer_size={}", file.path, file_size, footer_size);
  auto metadata_it = file.properties.find(api::kPropertyMetadata);
  if (metadata_it != file.properties.end()) {
    key += fmt::format(";metadata_size={};metadata={}", metadata_it->second.size(), metadata_it->second);
  }
  return key;
}

arrow::Result<ParquetRustFormatReader::MetaTrait::MetadataPtr>
ParquetRustFormatReader::MetaTrait::create_metadata_from_reader(const std::shared_ptr<ParquetRustFormatReader>& reader,
                                                                const api::ColumnGroupFile& file) {
  if (!reader) {
    return arrow::Status::Invalid("Cannot create parquet metadata from an unopened reader");
  }
  if (!reader->schema_) {
    return arrow::Status::Invalid(fmt::format("Failed to get parquet file schema. [path={}]", reader->path_));
  }
  if (!reader->rust_reader_ || !reader->rust_metadata_) {
    return arrow::Status::Invalid("Cannot create parquet metadata from an unopened Rust reader");
  }

  auto metadata = std::make_shared<Metadata>();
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
  // parquet-rs shares the parsed footer and its decryptor through Arc<ArrowReaderMetadata>.
  // Column keys still use the original retriever. Only reuse metadata within that key registration.
  metadata->payload.rust_metadata = reader->rust_metadata_;
  metadata->payload.file_size = reader->file_size_;
  metadata->cache_size = reader->rust_metadata_->CacheSize();

  MetadataPtr metadata_ptr = std::move(metadata);
  return metadata_ptr;
}

static arrow::Status load_rust_parquet_statistics(const RustParquetMetadataHandle& metadata,
                                                  const arrow::Schema& schema,
                                                  const std::vector<std::string>& needed_columns,
                                                  const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                                  const std::string& path,
                                                  const std::shared_ptr<const api::Properties>& properties,
                                                  uint64_t file_size,
                                                  bool has_key_retriever,
                                                  std::vector<ChunkMetadata>& chunks);

arrow::Result<ParquetRustFormatReader::MetaTrait::MetadataPtr>
ParquetRustFormatReader::MetaTrait::load_metadata_from_footer(const api::ColumnGroupFile& file,
                                                              const FooterBytes& footer,
                                                              const std::shared_ptr<const api::Properties>& properties,
                                                              const milvus_storage::KeyRetriever& /*key_retriever*/) {
  auto expected = file.Get<uint64_t>(api::kPropertyFileSize);
  if (expected && expected != footer.file_size) {
    return arrow::Status::Invalid("Footer bundle file size differs from manifest");
  }
  ARROW_ASSIGN_OR_RAISE(auto rust_metadata, RustParquetMetadataHandle::FromFooterBytes(footer.bytes, footer.file_size));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));

  auto metadata = std::make_shared<Metadata>();
  metadata->cache_key = cache_key(file, properties);
  metadata->path = uri.key;
  try {
    ARROW_ASSIGN_OR_RAISE(metadata->file_schema, rust_metadata->ExportSchema());
    if (!metadata->file_schema) {
      return arrow::Status::Invalid(fmt::format("Parquet file schema is null. [path={}]", uri.key));
    }
    ARROW_ASSIGN_OR_RAISE(auto leaf_column_indices,
                          internal::get_leaf_column_indices(*metadata->file_schema, {}, uri.key));
    ARROW_ASSIGN_OR_RAISE(metadata->row_group_infos,
                          create_row_group_infos_from_rust_metadata(rust_metadata, leaf_column_indices, uri.key));
    ARROW_RETURN_NOT_OK(load_rust_parquet_statistics(*rust_metadata, *metadata->file_schema, {}, fs, uri.key,
                                                     properties, footer.file_size, /*has_key_retriever=*/false,
                                                     metadata->row_group_infos));
  } catch (const std::bad_alloc& e) {
    return arrow::Status::OutOfMemory("Failed to load Rust Parquet metadata from footer: ", e.what());
  } catch (const std::exception& e) {
    return arrow::Status::Invalid("Invalid Parquet schema or row group: ", e.what());
  }
  for (auto& info : metadata->row_group_infos) {
    info.read_size.reset();
  }
  metadata->cache_size = rust_metadata->CacheSize();
  // Footer is verified plaintext; omit key_retriever so create_from_metadata/clone_reader reuse it without tail reads.
  metadata->payload = {std::move(fs), std::move(rust_metadata), properties, {}, footer.file_size};
  return metadata;
}

arrow::Result<ParquetRustFormatReader::MetaTrait::MetadataPtr> ParquetRustFormatReader::MetaTrait::load_metadata(
    const api::ColumnGroupFile& file,
    const std::shared_ptr<const api::Properties>& properties,
    const milvus_storage::KeyRetriever& key_retriever) {
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
  auto reader = std::make_shared<ParquetRustFormatReader>(
      std::move(fs), uri.key, properties, std::vector<std::string>{}, key_retriever,
      file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
  ARROW_RETURN_NOT_OK(reader->open());
  return create_metadata_from_reader(reader, file);
}

folly::SemiFuture<arrow::Result<ParquetRustFormatReader::MetaTrait::MetadataPtr>>
ParquetRustFormatReader::MetaTrait::load_metadata_async(const api::ColumnGroupFile& file,
                                                        const std::shared_ptr<const api::Properties>& properties,
                                                        const milvus_storage::KeyRetriever& key_retriever) {
  return folly::makeSemiFuture().deferValue(
      [file, properties, key_retriever](
          folly::Unit) -> folly::SemiFuture<arrow::Result<ParquetRustFormatReader::MetaTrait::MetadataPtr>> {
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
        auto reader = std::make_shared<ParquetRustFormatReader>(
            std::move(fs), uri.key, properties, std::vector<std::string>{}, key_retriever,
            file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
        return reader->open_async().deferValue(
            [reader = std::move(reader), file](arrow::Status status) -> arrow::Result<MetadataPtr> {
              ARROW_RETURN_NOT_OK(status);
              return create_metadata_from_reader(reader, file);
            });
      });
}

arrow::Result<std::shared_ptr<ParquetRustFormatReader>> ParquetRustFormatReader::MetaTrait::create_from_metadata(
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

  const auto manifest_file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto file_size = manifest_file_size ? manifest_file_size : metadata->payload.file_size;
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);

  auto reader = std::make_shared<ParquetRustFormatReader>(metadata->payload.fs, metadata->path,
                                                          metadata->payload.properties, needed_columns,
                                                          metadata->payload.key_retriever, file_size, footer_size);
  if (!metadata->payload.rust_metadata) {
    return arrow::Status::Invalid(
        fmt::format("Cannot open Rust parquet reader from metadata without cached footer. [path={}]", metadata->path));
  }
  ARROW_ASSIGN_OR_RAISE(auto rust_reader, RustReaderBridge::OpenWithMetadata(
                                              metadata->payload.fs, metadata->path, metadata->payload.properties,
                                              metadata->payload.rust_metadata, file_size, footer_size));
  reader->schema_ = metadata->file_schema;
  reader->rust_reader_ = std::move(rust_reader);
  reader->rust_metadata_ = metadata->payload.rust_metadata;
  ARROW_RETURN_NOT_OK(reader->set_needed_columns(needed_columns));
  ARROW_ASSIGN_OR_RAISE(reader->row_group_infos_, create_row_group_infos_from_rust_metadata(
                                                      reader->rust_metadata_, reader->projected_leaf_column_indices_,
                                                      metadata->path, metadata->row_group_infos));
  return reader;
}

folly::SemiFuture<arrow::Result<std::shared_ptr<ParquetRustFormatReader>>>
ParquetRustFormatReader::MetaTrait::create_from_metadata_async(MetadataPtr metadata,
                                                               const api::ColumnGroupFile& file,
                                                               const std::shared_ptr<arrow::Schema>& read_schema,
                                                               const std::vector<std::string>& needed_columns,
                                                               const std::string& predicate) {
  return folly::makeSemiFuture().deferValue(
      [metadata = std::move(metadata), file, read_schema, needed_columns, predicate](folly::Unit) mutable {
        // OpenWithMetadata only binds a new file handle and never enters Tokio's block_on.
        return create_from_metadata(std::move(metadata), file, read_schema, needed_columns, predicate);
      });
}

arrow::Status ParquetRustFormatReader::open() {
  assert(rust_reader_ == nullptr);

  ARROW_ASSIGN_OR_RAISE(auto rust_reader, RustReaderBridge::Open(fs_, path_, properties_, key_retriever_, file_size_,
                                                                 footer_size_, disable_talon_before_open_));
  return finish_open(std::move(rust_reader));
}

folly::SemiFuture<arrow::Status> ParquetRustFormatReader::open_async() {
  auto self = shared_from_this();
  return folly::makeSemiFuture().deferValue(
      [self = std::move(self)](folly::Unit) mutable -> folly::SemiFuture<arrow::Status> {
        assert(self->rust_reader_ == nullptr);

        if (self->file_size_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
            self->footer_size_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return folly::makeSemiFuture(arrow::Status::Invalid(
              fmt::format("Parquet file or footer size exceeds int64 range. [path={}]", self->path_)));
        }

        return RustReaderBridge::OpenAsync(self->fs_, self->path_, self->properties_, self->key_retriever_,
                                           self->file_size_, self->footer_size_, self->disable_talon_before_open_)
            .deferValue([self](arrow::Result<std::shared_ptr<RustReaderBridge>>&& rust_reader_result) -> arrow::Status {
              if (!rust_reader_result.ok()) {
                const auto& status = rust_reader_result.status();
                return status.WithMessage(status.message(), " [path=", self->path_, "]");
              }
              return self->finish_open(std::move(rust_reader_result).ValueOrDie());
            });
      });
}

arrow::Status ParquetRustFormatReader::finish_open(std::shared_ptr<RustReaderBridge> rust_reader) {
  try {
    if (!rust_reader) {
      return arrow::Status::Invalid(fmt::format("Invalid Rust parquet file reader. [path={}]", path_));
    }
    auto rust_metadata = rust_reader->Metadata();
    if (!rust_metadata) {
      return arrow::Status::Invalid(fmt::format("Invalid Rust parquet metadata. [path={}]", path_));
    }

    ARROW_ASSIGN_OR_RAISE(auto file_schema, rust_metadata->ExportSchema());
    if (!file_schema) {
      return arrow::Status::Invalid(fmt::format("Parquet file schema is null. [path={}]", path_));
    }

    std::vector<int> projected_root_column_indices;
    ARROW_ASSIGN_OR_RAISE(
        auto projected_leaf_column_indices,
        internal::get_leaf_column_indices(*file_schema, needed_columns_, path_, &projected_root_column_indices));
    ARROW_ASSIGN_OR_RAISE(auto row_group_infos, create_row_group_infos_from_rust_metadata(
                                                    rust_metadata, projected_leaf_column_indices, path_));
    ARROW_RETURN_NOT_OK(load_statistics(*rust_metadata, *file_schema, row_group_infos));

    rust_reader_ = std::move(rust_reader);
    rust_metadata_ = std::move(rust_metadata);
    schema_ = std::move(file_schema);
    row_group_infos_ = std::move(row_group_infos);
    projected_leaf_column_indices_ = std::move(projected_leaf_column_indices);
    projected_root_column_indices_ = std::move(projected_root_column_indices);
    return arrow::Status::OK();
  } catch (const std::bad_alloc& e) {
    return arrow::Status::OutOfMemory(
        fmt::format("Failed to finalize Rust parquet reader. [path={}, error={}]", path_, e.what()));
  } catch (const std::exception& e) {
    return arrow::Status::UnknownError(
        fmt::format("Exception while finalizing Rust parquet reader. [path={}, error={}]", path_, e.what()));
  } catch (...) {
    return arrow::Status::UnknownError(
        fmt::format("Unknown exception while finalizing Rust parquet reader. [path={}]", path_));
  }
}

arrow::Result<std::vector<ChunkMetadata>> ParquetRustFormatReader::get_chunk_metadatas() { return row_group_infos_; }

static arrow::Status load_rust_parquet_statistics(const RustParquetMetadataHandle& metadata,
                                                  const arrow::Schema& schema,
                                                  const std::vector<std::string>& needed_columns,
                                                  const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                                  const std::string& path,
                                                  const std::shared_ptr<const api::Properties>& properties,
                                                  uint64_t file_size,
                                                  bool has_key_retriever,
                                                  std::vector<ChunkMetadata>& chunks) {
  ARROW_ASSIGN_OR_RAISE(const auto enable_statistics,
                        api::GetValue<bool>(properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC));
  if (!enable_statistics || chunks.empty()) {
    return arrow::Status::OK();
  }
  ARROW_ASSIGN_OR_RAISE(const auto enable_bloom_filter,
                        api::GetValue<bool>(properties, PROPERTY_READER_ENABLE_OPEN_WITH_BLOOMFILTER));
  const auto leaf_offsets = internal::get_leaf_column_offsets_by_field(schema);
  std::vector<int> fields;
  std::vector<int> leaf_indices;
  internal::collect_statistic_fields(schema, leaf_offsets, needed_columns, &fields, &leaf_indices);
  if (fields.empty()) {
    return arrow::Status::OK();
  }

  ARROW_ASSIGN_OR_RAISE(auto stats_batch, metadata.ExportColumnStatistics(fields, leaf_indices));
  if (!stats_batch || static_cast<size_t>(stats_batch->num_rows()) != chunks.size() ||
      static_cast<size_t>(stats_batch->num_columns()) != fields.size()) {
    return arrow::Status::Invalid("Unexpected Rust Parquet column statistics batch shape for ", path);
  }

  std::shared_ptr<arrow::io::RandomAccessFile> bloom_file;
  int64_t bloom_file_size = 0;
  const auto reader_props = ::parquet::default_reader_properties();
  const bool should_load_bloom = enable_bloom_filter && !has_key_retriever;

  auto ensure_bloom_file = [&]() -> arrow::Status {
    if (bloom_file) {
      return arrow::Status::OK();
    }
    if (file_size > 0) {
      arrow::fs::FileInfo file_info(path, arrow::fs::FileType::File);
      file_info.set_size(static_cast<int64_t>(file_size));
      ARROW_ASSIGN_OR_RAISE(bloom_file, fs->OpenInputFile(file_info));
      bloom_file_size = static_cast<int64_t>(file_size);
    } else {
      ARROW_ASSIGN_OR_RAISE(bloom_file, fs->OpenInputFile(path));
      ARROW_ASSIGN_OR_RAISE(bloom_file_size, bloom_file->GetSize());
    }
    (void)talon::internal::ControlTalonForFile(bloom_file.get(), false);
    return arrow::Status::OK();
  };

  for (size_t index = 0; index < chunks.size(); ++index) {
    auto& chunk = chunks[index];
    if (chunk.start_offset == chunk.end_offset) {
      continue;
    }
    const auto row_index = static_cast<int64_t>(index);
    const auto num_rows = static_cast<uint64_t>(chunk.end_offset - chunk.start_offset);
    std::shared_ptr<ChunkMetadata::ColumnStatistics> statistics;
    for (size_t col_pos = 0; col_pos < fields.size(); ++col_pos) {
      const auto& field = schema.field(fields[col_pos]);
      const auto& col_struct = static_cast<const arrow::StructArray&>(*stats_batch->column(static_cast<int>(col_pos)));
      const auto min_values = col_struct.field(0);
      const auto max_values = col_struct.field(1);
      const auto null_counts = std::static_pointer_cast<arrow::UInt64Array>(col_struct.field(2));

      ChunkColumnStatistics column;
      if (null_counts && null_counts->IsValid(row_index)) {
        const auto count = null_counts->Value(row_index);
        if (count > num_rows) {
          return arrow::Status::Invalid("Invalid Parquet null count for column ", field->name(), " in ", path);
        }
        column.null_count = count;
      }
      if (min_values && min_values->IsValid(row_index)) {
        ARROW_ASSIGN_OR_RAISE(auto min, min_values->GetScalar(row_index));
        if (min && min->is_valid && min->type->Equals(field->type())) {
          column.min = std::move(min);
        }
      }
      if (max_values && max_values->IsValid(row_index)) {
        ARROW_ASSIGN_OR_RAISE(auto max, max_values->GetScalar(row_index));
        if (max && max->is_valid && max->type->Equals(field->type())) {
          column.max = std::move(max);
        }
      }

      if (should_load_bloom) {
        ARROW_ASSIGN_OR_RAISE(auto loc,
                              metadata.BloomFilterLocation(index, static_cast<size_t>(leaf_indices[col_pos])));
        if (loc.has_filter) {
          ARROW_RETURN_NOT_OK(ensure_bloom_file());
          if (loc.offset < 0 || loc.offset >= bloom_file_size) {
            return arrow::Status::Invalid("Invalid Parquet bloom filter offset for column ", field->name(), " in ",
                                          path);
          }
          std::optional<int64_t> bloom_length;
          if (loc.has_length) {
            if (loc.length < 0 || loc.offset > bloom_file_size - loc.length) {
              return arrow::Status::Invalid("Invalid Parquet bloom filter length for column ", field->name(), " in ",
                                            path);
            }
            bloom_length = loc.length;
          }
          try {
            ARROW_ASSIGN_OR_RAISE(auto stream, arrow::io::RandomAccessFile::GetStream(bloom_file, loc.offset,
                                                                                      bloom_file_size - loc.offset));
            auto filter = ::parquet::BlockSplitBloomFilter::Deserialize(reader_props, stream.get(), bloom_length);
            column.bloom_filter = std::make_shared<internal::ParquetChunkBloomFilter>(
                std::make_unique<::parquet::BlockSplitBloomFilter>(std::move(filter)), field->type());
          } catch (const ::parquet::ParquetStatusException& e) {
            if (!e.status().IsNotImplemented()) {
              return e.status();
            }
          } catch (const ::parquet::ParquetException& e) {
            return arrow::Status::Invalid("Failed to read Parquet bloom filter for column ", field->name(), " in ",
                                          path, ": ", e.what());
          }
        }
      }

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

arrow::Status ParquetRustFormatReader::load_statistics(const RustParquetMetadataHandle& metadata,
                                                       const arrow::Schema& schema,
                                                       std::vector<ChunkMetadata>& chunks) const {
  return load_rust_parquet_statistics(metadata, schema, needed_columns_, fs_, path_, properties_, file_size_,
                                      static_cast<bool>(key_retriever_), chunks);
}

arrow::Result<std::vector<uint64_t>> ParquetRustFormatReader::get_rg_column_memsz(int64_t row_group_index) const {
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
    return arrow::Status::Invalid(fmt::format("Parquet row group index out of range: {}", row_group_index));
  }
  if (!schema_) {
    return arrow::Status::Invalid(fmt::format("Parquet reader metadata is not initialized. [path={}]", path_));
  }
  if (!rust_metadata_ || static_cast<size_t>(row_group_index) >= rust_metadata_->NumRowGroups()) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row group metadata is not available. [path={}, row_group={}]", path_, row_group_index));
  }

  const auto leaf_column_offsets_by_field = internal::get_leaf_column_offsets_by_field(*schema_);
  ARROW_ASSIGN_OR_RAISE(auto rust_uncompressed_sizes,
                        rust_metadata_->RowGroupUncompressedSizes(static_cast<size_t>(row_group_index)));
  if (leaf_column_offsets_by_field.back() != static_cast<int>(rust_uncompressed_sizes.size())) {
    return arrow::Status::Invalid(
        fmt::format("Parquet row-group metadata does not match the file schema. [path={}]", path_));
  }
  return internal::distribute_rg_column_memsz(
      *schema_, leaf_column_offsets_by_field, row_group_infos_[row_group_index].memory_size,
      [&](int leaf_col_index) { return rust_uncompressed_sizes[leaf_col_index]; }, path_, row_group_index);
}

std::shared_ptr<arrow::Schema> ParquetRustFormatReader::get_schema() const { return schema_; }

arrow::Status ParquetRustFormatReader::set_needed_columns(const std::vector<std::string>& needed_columns) {
  if (!schema_) {
    return arrow::Status::Invalid(fmt::format("Parquet file schema is not initialized. [path={}]", path_));
  }

  std::vector<int> root_column_indices;
  ARROW_ASSIGN_OR_RAISE(auto leaf_column_indices,
                        internal::get_leaf_column_indices(*schema_, needed_columns, path_, &root_column_indices));

  needed_columns_ = needed_columns;
  projected_leaf_column_indices_ = std::move(leaf_column_indices);
  projected_root_column_indices_ = std::move(root_column_indices);
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> ParquetRustFormatReader::get_chunk(const int& row_group_index) {
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
    return arrow::Status::Invalid(
        fmt::format("Row group index out of range [path={}, row_group_index={}, row_group_infos={}]", path_,
                    row_group_index, row_group_infos_.size()));
  }

  assert(rust_reader_);
  ARROW_ASSIGN_OR_RAISE(auto rb_reader, rust_reader_->ReadRowGroups({row_group_index}, projected_root_column_indices_));
  ARROW_ASSIGN_OR_RAISE(auto batches, rb_reader->ToRecordBatches());
  if (batches.empty()) {
    return arrow::RecordBatch::MakeEmpty(rb_reader->schema());
  }
  if (batches.size() == 1) {
    return batches[0];
  }
  ARROW_ASSIGN_OR_RAISE(auto table, arrow::Table::FromRecordBatches(rb_reader->schema(), batches));
  return milvus_storage::ConvertTableToRecordBatch(table, false);
}

arrow::Result<std::shared_ptr<arrow::Table>> ParquetRustFormatReader::get_chunks_internal(
    const std::vector<int>& rg_indices_in_file) {
  assert(rust_reader_);
  ARROW_ASSIGN_OR_RAISE(auto rb_reader,
                        rust_reader_->ReadRowGroups(rg_indices_in_file, projected_root_column_indices_));
  return rb_reader->ToTable();
}

arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> ParquetRustFormatReader::get_chunks(
    const std::vector<int>& rg_indices_in_file) {
  if (rg_indices_in_file.empty()) {
    return std::vector<std::shared_ptr<arrow::RecordBatch>>{};
  }
  const size_t num_physical_rgs = rust_metadata_ ? rust_metadata_->NumRowGroups() : 0;
  for (int rg_idx : rg_indices_in_file) {
    if (rg_idx < 0 || static_cast<size_t>(rg_idx) >= num_physical_rgs) {
      return arrow::Status::Invalid(
          fmt::format("Row group index out of range [path={}, row_group_index={}, num_row_groups={}]", path_, rg_idx,
                      num_physical_rgs));
    }
  }

  assert(rust_reader_);
  ARROW_ASSIGN_OR_RAISE(auto rb_reader,
                        rust_reader_->ReadRowGroups(rg_indices_in_file, projected_root_column_indices_));
  return rb_reader->ToRecordBatches();
}

arrow::Result<std::vector<int>> ParquetRustFormatReader::get_chunk_indices(const std::vector<int64_t>& row_indices) {
  return internal::resolve_chunk_indices(row_group_infos_, row_indices, path_);
}

arrow::Result<std::shared_ptr<arrow::Table>> ParquetRustFormatReader::take(const std::vector<int64_t>& row_indices) {
  ARROW_ASSIGN_OR_RAISE(auto chunk_indices, get_chunk_indices(row_indices));
  assert(chunk_indices.size() == row_indices.size());

  auto unique_chunk_indices = chunk_indices;
  unique_chunk_indices.erase(std::unique(unique_chunk_indices.begin(), unique_chunk_indices.end()),
                             unique_chunk_indices.end());

  ARROW_ASSIGN_OR_RAISE(auto table, get_chunks_internal(unique_chunk_indices));
  auto table_take_indices =
      internal::compute_take_indices(row_group_infos_, row_indices, chunk_indices, unique_chunk_indices);
  return CopySelectedRows(table, table_take_indices);
}

class RustRangeRecordBatchReader final : public arrow::RecordBatchReader {
  public:
  RustRangeRecordBatchReader(std::shared_ptr<RustReaderBridge> rust_reader,
                             std::shared_ptr<arrow::Schema> schema,
                             std::vector<int> rg_indices,
                             std::vector<int> root_column_indices,
                             uint64_t first_rg_slice_offset,
                             uint64_t total_rows)
      : rust_reader_(std::move(rust_reader)),
        schema_(std::move(schema)),
        rg_indices_(std::move(rg_indices)),
        root_column_indices_(std::move(root_column_indices)),
        first_rg_slice_offset_(first_rg_slice_offset),
        total_rows_(total_rows) {}

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* out) override {
    if (!inner_) {
      ARROW_ASSIGN_OR_RAISE(auto rb_reader, rust_reader_->ReadRowGroups(rg_indices_, root_column_indices_));
      ARROW_ASSIGN_OR_RAISE(auto batches, rb_reader->ToRecordBatches());
      ARROW_ASSIGN_OR_RAISE(inner_, internal::slice_batches_to_range_reader(std::move(batches), first_rg_slice_offset_,
                                                                            total_rows_, schema_));
    }
    return inner_->ReadNext(out);
  }

  [[nodiscard]] std::shared_ptr<arrow::Schema> schema() const override { return schema_; }

  private:
  std::shared_ptr<RustReaderBridge> rust_reader_;
  std::shared_ptr<arrow::Schema> schema_;
  std::vector<int> rg_indices_;
  std::vector<int> root_column_indices_;
  uint64_t first_rg_slice_offset_;
  uint64_t total_rows_;
  std::shared_ptr<arrow::RecordBatchReader> inner_;
};

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> ParquetRustFormatReader::read_with_range(
    const uint64_t& start_offset, const uint64_t& end_offset) {
  ARROW_ASSIGN_OR_RAISE(auto plan, internal::plan_range_row_groups(row_group_infos_, start_offset, end_offset, path_));
  ARROW_ASSIGN_OR_RAISE(auto projected_schema, internal::build_projected_schema(schema_, needed_columns_, path_));

  assert(rust_reader_);
  return std::make_shared<RustRangeRecordBatchReader>(rust_reader_, std::move(projected_schema),
                                                      std::move(plan.rg_indices), projected_root_column_indices_,
                                                      plan.first_rg_slice_offset, plan.total_rows);
}

arrow::Result<std::shared_ptr<FormatReader>> ParquetRustFormatReader::clone_reader() {
  assert(rust_reader_);
  ARROW_ASSIGN_OR_RAISE(auto cloned, RustReaderBridge::OpenWithMetadata(fs_, path_, properties_, rust_metadata_,
                                                                        file_size_, footer_size_));
  return std::shared_ptr<ParquetRustFormatReader>(new ParquetRustFormatReader(*this, std::move(cloned)));
}

ParquetRustFormatReader::ParquetRustFormatReader(const ParquetRustFormatReader& other,
                                                 std::shared_ptr<RustReaderBridge> cloned_rust_reader)
    : path_(other.path_),
      fs_(other.fs_),
      schema_(other.schema_),
      properties_(other.properties_),
      needed_columns_(other.needed_columns_),
      key_retriever_(other.key_retriever_),
      file_size_(other.file_size_),
      footer_size_(other.footer_size_),
      disable_talon_before_open_(other.disable_talon_before_open_),
      projected_leaf_column_indices_(other.projected_leaf_column_indices_),
      projected_root_column_indices_(other.projected_root_column_indices_),
      row_group_infos_(other.row_group_infos_),
      rust_reader_(std::move(cloned_rust_reader)),
      rust_metadata_(other.rust_metadata_) {}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>>
ParquetRustFormatReader::read_with_range_async(uint64_t start_offset, uint64_t end_offset) {
  using ResultType = arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>;

  FOLLY_ARROW_ASSIGN_OR_RAISE(auto plan,
                              internal::plan_range_row_groups(row_group_infos_, start_offset, end_offset, path_));
  FOLLY_ARROW_ASSIGN_OR_RAISE(auto projected_schema, internal::build_projected_schema(schema_, needed_columns_, path_));

  assert(rust_reader_);
  return folly::makeSemiFuture().deferValue(
      [rust_reader = rust_reader_, rg_indices = std::move(plan.rg_indices),
       root_column_indices = projected_root_column_indices_, first_rg_slice_offset = plan.first_rg_slice_offset,
       total_rows = plan.total_rows,
       projected_schema = std::move(projected_schema)](folly::Unit) mutable -> folly::SemiFuture<ResultType> {
        return rust_reader->ReadRowGroupsAsync(rg_indices, root_column_indices)
            .deferValue([first_rg_slice_offset, total_rows, projected_schema = std::move(projected_schema)](
                            arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>&& reader_result) -> ResultType {
              ARROW_ASSIGN_OR_RAISE(auto rb_reader, std::move(reader_result));
              ARROW_ASSIGN_OR_RAISE(auto batches, rb_reader->ToRecordBatches());
              return internal::slice_batches_to_range_reader(std::move(batches), first_rg_slice_offset, total_rows,
                                                             std::move(projected_schema));
            });
      });
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> ParquetRustFormatReader::take_async(
    const std::vector<int64_t>& row_indices) {
  FOLLY_ARROW_ASSIGN_OR_RAISE(auto chunk_indices, get_chunk_indices(row_indices));

  auto unique_chunk_indices = chunk_indices;
  unique_chunk_indices.erase(std::unique(unique_chunk_indices.begin(), unique_chunk_indices.end()),
                             unique_chunk_indices.end());

  assert(rust_reader_);
  return folly::makeSemiFuture().deferValue(
      [rust_reader = rust_reader_, row_indices, chunk_indices = std::move(chunk_indices),
       unique_chunk_indices = std::move(unique_chunk_indices), root_column_indices = projected_root_column_indices_,
       row_group_infos =
           row_group_infos_](folly::Unit) mutable -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> {
        return rust_reader->ReadRowGroupsAsync(unique_chunk_indices, root_column_indices)
            .deferValue([row_indices = std::move(row_indices), chunk_indices = std::move(chunk_indices),
                         unique_chunk_indices = std::move(unique_chunk_indices),
                         row_group_infos = std::move(row_group_infos)](
                            arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>&& reader_result)
                            -> arrow::Result<std::shared_ptr<arrow::Table>> {
              ARROW_ASSIGN_OR_RAISE(auto rb_reader, std::move(reader_result));
              ARROW_ASSIGN_OR_RAISE(auto table, rb_reader->ToTable());
              auto table_take_indices =
                  internal::compute_take_indices(row_group_infos, row_indices, chunk_indices, unique_chunk_indices);
              return CopySelectedRows(table, table_take_indices);
            });
      });
}

}  // namespace milvus_storage::parquet
