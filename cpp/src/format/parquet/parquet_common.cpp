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

#include "format/parquet/parquet_common.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>

#include <arrow/extension_type.h>
#include <arrow/util/compression.h>
#include <boost/filesystem/path.hpp>
#include <fmt/format.h>
#include <parquet/arrow/schema.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/encryption_util.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"

namespace milvus_storage::parquet::internal {

ParquetChunkBloomFilter::ParquetChunkBloomFilter(std::unique_ptr<::parquet::BloomFilter> filter,
                                                 std::shared_ptr<arrow::DataType> type)
    : filter_(std::move(filter)), type_(std::move(type)) {}

arrow::Result<bool> ParquetChunkBloomFilter::may_contain(const arrow::Scalar& value) const {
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

arrow::Result<std::vector<ChunkMetadata>> try_build_row_group_infos_from_kv(const std::string& serialized) {
  try {
    auto row_group_metadatas = RowGroupMetadataVector::Deserialize(serialized);
    std::vector<ChunkMetadata> row_group_infos;
    row_group_infos.reserve(row_group_metadatas.size());
    size_t offset = 0;
    for (size_t i = 0; i < row_group_metadatas.size(); ++i) {
      auto row_group_metadata = row_group_metadatas.Get(i);
      const size_t row_num = row_group_metadata.row_num();
      if (row_num > std::numeric_limits<size_t>::max() - offset) {
        return arrow::Status::Invalid(
            "Parquet row-group metadata row count does not match the footer: row offset overflow");
      }
      row_group_infos.emplace_back(ChunkMetadata{
          .start_offset = offset,
          .end_offset = offset + row_num,
          .memory_size = row_group_metadata.memory_size(),
      });
      offset += row_num;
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

int get_leaf_column_count(const std::shared_ptr<arrow::DataType>& type) {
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

std::vector<int> get_leaf_column_offsets_by_field(const arrow::Schema& file_schema) {
  std::vector<int> leaf_column_offsets_by_field;
  leaf_column_offsets_by_field.reserve(file_schema.num_fields() + 1);
  leaf_column_offsets_by_field.emplace_back(0);
  for (int field_index = 0; field_index < file_schema.num_fields(); ++field_index) {
    leaf_column_offsets_by_field.emplace_back(leaf_column_offsets_by_field.back() +
                                              get_leaf_column_count(file_schema.field(field_index)->type()));
  }
  return leaf_column_offsets_by_field;
}

arrow::Result<std::vector<int>> get_leaf_column_indices(const arrow::Schema& file_schema,
                                                        const std::vector<std::string>& needed_columns,
                                                        const std::string& path,
                                                        std::vector<int>* root_indices) {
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
    if (root_indices) {
      root_indices->clear();  // Empty root projection selects all fields in parquet-rs.
    }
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

  if (root_indices) {
    *root_indices = std::move(top_level_field_indices);
  }
  return leaf_column_indices;
}

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> slice_batches_to_range_reader(
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches,
    uint64_t first_rg_slice_offset,
    uint64_t total_rows,
    std::shared_ptr<arrow::Schema> projected_schema) {
  if (batches.empty()) {
    // Keep the projected schema even when Arrow produces no batches.
    return arrow::RecordBatchReader::Make({}, std::move(projected_schema));
  }
  if (first_rg_slice_offset > 0) {
    // Drop rows before start_offset from the first overlapping row group.
    batches[0] = batches[0]->Slice(static_cast<int64_t>(first_rg_slice_offset));
  }
  int64_t total_in_batches = 0;
  for (const auto& batch : batches) {
    total_in_batches += batch->num_rows();
  }
  if (total_in_batches > static_cast<int64_t>(total_rows)) {
    // The last overlapping row group may extend past end_offset. Trim
    // only that suffix after accounting for the first-row-group slice.
    auto& last = batches.back();
    last = last->Slice(0, last->num_rows() - (total_in_batches - static_cast<int64_t>(total_rows)));
  }
  return arrow::RecordBatchReader::Make(std::move(batches), std::move(projected_schema));
}

arrow::Result<std::shared_ptr<arrow::Schema>> build_projected_schema(const std::shared_ptr<arrow::Schema>& schema,
                                                                     const std::vector<std::string>& needed_columns,
                                                                     const std::string& path) {
  if (needed_columns.empty()) {
    return schema;
  }
  std::vector<std::shared_ptr<arrow::Field>> fields;
  fields.reserve(needed_columns.size());
  for (const auto& column_name : needed_columns) {
    const int top_level_field_index = schema->GetFieldIndex(column_name);
    if (top_level_field_index < 0) {
      return arrow::Status::Invalid(fmt::format("Column '{}' not found in schema. [path={}]", column_name, path));
    }
    fields.emplace_back(schema->field(top_level_field_index));
  }
  return arrow::schema(std::move(fields));
}

arrow::Result<RangeRowGroupPlan> plan_range_row_groups(const std::vector<ChunkMetadata>& row_group_infos,
                                                       uint64_t start_offset,
                                                       uint64_t end_offset,
                                                       const std::string& path) {
  if (row_group_infos.empty()) {
    return arrow::Status::Invalid(fmt::format("Empty row group infos. [path={}]", path));
  }

  if (start_offset >= end_offset || start_offset < row_group_infos.front().start_offset ||
      end_offset > row_group_infos.back().end_offset) {
    return arrow::Status::Invalid(
        fmt::format("Invalid range: start_offset={}, end_offset={}. [path={}, valid_range=[{}, {}]]", start_offset,
                    end_offset, path, row_group_infos.front().start_offset, row_group_infos.back().end_offset));
  }

  // The requested offsets are file-local and half-open. Parquet decodes whole
  // overlapping row groups, so remember the first row-group boundary for trimming.
  RangeRowGroupPlan plan;
  uint64_t first_rg_start_offset = 0;
  bool first_rg_found = false;
  for (size_t i = 0; i < row_group_infos.size(); ++i) {
    const auto& rg_info = row_group_infos[i];
    if (rg_info.end_offset > start_offset && rg_info.start_offset < end_offset) {
      plan.rg_indices.push_back(static_cast<int>(i));
      if (!first_rg_found) {
        first_rg_start_offset = rg_info.start_offset;
        first_rg_found = true;
      }
    }
  }
  assert(end_offset <= row_group_infos[plan.rg_indices.back()].end_offset);
  // These offsets describe the exact requested window inside the concatenated
  // row-group output.
  plan.first_rg_slice_offset = start_offset - first_rg_start_offset;
  plan.total_rows = end_offset - start_offset;
  return plan;
}

arrow::Result<std::vector<int>> resolve_chunk_indices(const std::vector<ChunkMetadata>& row_group_infos,
                                                      const std::vector<int64_t>& row_indices,
                                                      const std::string& path) {
  std::vector<int> chunk_indices;
  chunk_indices.reserve(row_indices.size());

  for (const auto& row_index : row_indices) {
    auto it = std::upper_bound(row_group_infos.begin(), row_group_infos.end(), row_index,
                               [](int64_t val, const ChunkMetadata& info) { return val < info.start_offset; });

    bool found = false;
    if (it != row_group_infos.begin()) {
      auto prev = std::prev(it);
      if (row_index < prev->end_offset) {
        chunk_indices.emplace_back(static_cast<int>(std::distance(row_group_infos.begin(), prev)));
        found = true;
      }
    }

    if (!found) {
      return arrow::Status::Invalid(
          fmt::format("Row index out of range: {}. [path={}, valid_range=[0, {}]]", row_index, path,
                      row_group_infos.empty() ? "0" : std::to_string(row_group_infos.back().end_offset)));
    }
  }
  assert(chunk_indices.size() == row_indices.size());
  return chunk_indices;
}

std::vector<int64_t> compute_take_indices(const std::vector<ChunkMetadata>& row_group_infos,
                                          const std::vector<int64_t>& row_indices,
                                          const std::vector<int>& chunk_indices,
                                          const std::vector<int>& unique_chunk_indices) {
  // Build a map of chunk_id -> offset in the result table
  std::unordered_map<int, int64_t> chunk_base_offsets;
  int64_t current_accumulated_rows = 0;
  for (int chunk_id : unique_chunk_indices) {
    chunk_base_offsets[chunk_id] = current_accumulated_rows;
    const auto& rg_info = row_group_infos[chunk_id];
    // Accumulate the number of rows for each chunk (end - start)
    current_accumulated_rows += static_cast<int64_t>(rg_info.end_offset - rg_info.start_offset);
  }

  // Calculate take indices for each target row
  std::vector<int64_t> table_take_indices(row_indices.size());
  for (size_t i = 0; i < row_indices.size(); ++i) {
    int chunk_id = chunk_indices[i];
    // Formula: base_offset_in_table + (global_row_index - chunk_start_offset)
    table_take_indices[i] =
        chunk_base_offsets[chunk_id] + (row_indices[i] - static_cast<int64_t>(row_group_infos[chunk_id].start_offset));
  }
  return table_take_indices;
}

void collect_statistic_fields(const arrow::Schema& schema,
                              const std::vector<int>& leaf_offsets,
                              const std::vector<std::string>& needed_columns,
                              std::vector<int>* field_indices,
                              std::vector<int>* leaf_indices) {
  for (int index = 0; index < schema.num_fields(); ++index) {
    const auto& field = schema.field(index);
    // Leaf statistics cannot summarize a whole nested Arrow field.
    if (field->type()->num_fields() == 0 && leaf_offsets[index + 1] - leaf_offsets[index] == 1 &&
        (needed_columns.empty() ||
         std::find(needed_columns.begin(), needed_columns.end(), field->name()) != needed_columns.end())) {
      field_indices->push_back(index);
      if (leaf_indices) {
        leaf_indices->push_back(leaf_offsets[index]);
      }
    }
  }
}

arrow::Result<std::vector<uint64_t>> distribute_rg_column_memsz(
    const arrow::Schema& schema,
    const std::vector<int>& leaf_offsets,
    uint64_t rg_memory_size,
    const std::function<int64_t(int)>& get_leaf_uncompressed_size,
    const std::string& path,
    int64_t row_group_index) {
  std::vector<uint64_t> column_weights;
  column_weights.reserve(schema.num_fields());
  for (int field_index = 0; field_index < schema.num_fields(); ++field_index) {
    uint64_t field_weight = 0;
    for (int leaf_column_index = leaf_offsets[field_index]; leaf_column_index < leaf_offsets[field_index + 1];
         ++leaf_column_index) {
      const auto uncompressed_size = get_leaf_uncompressed_size(leaf_column_index);
      if (uncompressed_size < 0) {
        return arrow::Status::Invalid(
            fmt::format("Parquet column uncompressed size is negative. [path={}, row_group={}, column={}]", path,
                        row_group_index, leaf_column_index));
      }
      const auto column_weight = static_cast<uint64_t>(uncompressed_size);
      if (column_weight > std::numeric_limits<uint64_t>::max() - field_weight) {
        return arrow::Status::Invalid(
            fmt::format("Parquet top-level column size exceeds the uint64_t range. [path={}, row_group={}, field={}]",
                        path, row_group_index, field_index));
      }
      field_weight += column_weight;
    }
    column_weights.emplace_back(field_weight);
  }
  return DistributeMemorySizes(rg_memory_size, column_weights);
}

::parquet::Compression::type convert_compression_type(const std::string& compression) {
  if (compression == "uncompressed") {
    return ::parquet::Compression::UNCOMPRESSED;
  } else if (compression == "snappy") {
    return ::parquet::Compression::SNAPPY;
  } else if (compression == "gzip") {
    return ::parquet::Compression::GZIP;
  } else if (compression == "lz4") {
    return ::parquet::Compression::LZ4;
  } else if (compression == "zstd") {
    return ::parquet::Compression::ZSTD;
  } else if (compression == "brotli") {
    return ::parquet::Compression::BROTLI;
  } else {
    return ::parquet::Compression::ZSTD;
  }
}

arrow::Result<std::shared_ptr<::parquet::WriterProperties>> convert_write_properties(
    const std::shared_ptr<const api::Properties>& properties) {
  ::parquet::WriterProperties::Builder builder;

  bool enc_enable = api::GetValueNoError<bool>(properties, PROPERTY_WRITER_ENC_ENABLE);
  if (enc_enable) {
    const auto encoded_key = api::GetValueNoError<std::string>(properties, PROPERTY_WRITER_ENC_KEY);
    auto key_result = DecodeBase64EncryptionKey(encoded_key);
    if (!key_result.ok()) {
      return key_result.status().WithMessage("writer.enc.key: ", key_result.status().message());
    }
    auto enc_key = std::move(key_result).ValueOrDie();
    auto enc_meta = api::GetValueNoError<std::string>(properties, PROPERTY_WRITER_ENC_META);
    auto enc_algorithm = api::GetValueNoError<std::string>(properties, PROPERTY_WRITER_ENC_ALGORITHM);

    // create builder with key
    ::parquet::FileEncryptionProperties::Builder file_encryption_builder(enc_key);
    // set metadata
    file_encryption_builder.footer_key_metadata(enc_meta);

    // set algorithm
    if (enc_algorithm == ENCRYPTION_ALGORITHM_AES_GCM_V1) {
      file_encryption_builder.algorithm(::parquet::ParquetCipher::AES_GCM_V1);
    } else if (enc_algorithm == ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1) {
      file_encryption_builder.algorithm(::parquet::ParquetCipher::AES_GCM_CTR_V1);
    } else {
      return arrow::Status::Invalid("Unsupported Parquet encryption algorithm");
    }

    builder.encryption(file_encryption_builder.build());
  }

  // Set compression
  auto compression = api::GetValueNoError<std::string>(properties, PROPERTY_WRITER_COMPRESSION);
  builder.compression(convert_compression_type(compression));

  auto compression_level = api::GetValueNoError<int32_t>(properties, PROPERTY_WRITER_COMPRESSION_LEVEL);
  if (compression_level >= 0) {
    builder.compression_level(compression_level);
  }

  auto enable_dictionary = api::GetValueNoError<bool>(properties, PROPERTY_WRITER_ENABLE_DICTIONARY);
  if (enable_dictionary) {
    builder.enable_dictionary();
  } else {
    builder.disable_dictionary();
  }

  // Fall back to PLAIN once the per-column dictionary reaches 1/16 of the
  // row group size. With parquet's default 1 MB limit and our ~1 MB row
  // groups, high-cardinality columns end up with a dictionary page that
  // mirrors the column data instead of falling back, inflating the file.
  builder.dictionary_pagesize_limit(DEFAULT_MAX_ROW_GROUP_SIZE / 16);

  return builder.build();
}

std::shared_ptr<::parquet::WriterProperties> normalize_writer_properties(
    const std::shared_ptr<arrow::Schema>& schema, const std::shared_ptr<::parquet::WriterProperties>& writer_props) {
  auto builder = ::parquet::WriterProperties::Builder(*writer_props);
  builder.max_row_group_length(
      std::numeric_limits<int64_t>::max());  // no limit on row group size, let the writer handle it
  if (writer_props->file_encryption_properties()) {
    auto deep_copied_decryption = writer_props->file_encryption_properties()->DeepClone();
    builder.encryption(std::move(deep_copied_decryption));
  }
  // Legacy callers (e.g. PackedRecordBatchWriter) often construct an empty
  // parquet::WriterProperties whose file-level compression defaults to
  // UNCOMPRESSED. Apply ZSTD level 3 in that case so the legacy path
  // matches the property-registry default used by the new properties-based
  // Make. Explicit non-UNCOMPRESSED settings from the caller are preserved.
  if (writer_props->default_column_properties().compression() == ::parquet::Compression::UNCOMPRESSED) {
    builder.compression(::parquet::Compression::ZSTD);
    builder.compression_level(3);
  }

  for (int i = 0; i < schema->num_fields(); ++i) {
    auto field = schema->field(i);
    switch (field->type()->id()) {
      case arrow::Type::FIXED_SIZE_BINARY:
        // Dense vector columns are effectively random bytes; ZSTD wastes
        // CPU on them without shrinking the output. Always emit them
        // UNCOMPRESSED and skip statistics. The per-column level is reset
        // to the codec-default sentinel because parquet rejects
        // "UNCOMPRESSED + explicit level" at build time.
        builder.compression(field->name(), ::parquet::Compression::UNCOMPRESSED);
        builder.compression_level(field->name(), ::arrow::util::kUseDefaultCompressionLevel);
        builder.disable_statistics(field->name());
        break;
      case arrow::Type::BINARY:
        // Variable-length binary may carry LOB payloads or sparse vectors;
        // leave the caller's compression choice alone. Statistics on long
        // binary blobs are not useful, so skip those.
        builder.disable_statistics(field->name());
        break;
      default:
        // TODO: truncate statistics for long variable length columns when arrow supports it.
        // See: https://github.com/apache/arrow/issues/36139
        break;
    }
  }

  return builder.build();
}

arrow::Status validate_writer_codecs(const std::shared_ptr<arrow::Schema>& schema,
                                     const ::parquet::WriterProperties& writer_props) {
  auto check_codec = [](::parquet::Compression::type codec, int level) -> arrow::Status {
    if (level != ::arrow::util::kUseDefaultCompressionLevel && !::arrow::util::Codec::SupportsCompressionLevel(codec)) {
      return arrow::Status::Invalid(fmt::format("Codec '{}' doesn't support setting a compression level.",
                                                ::arrow::util::Codec::GetCodecAsString(codec)));
    }
    return arrow::Status::OK();
  };
  std::shared_ptr<::parquet::SchemaDescriptor> parquet_schema;
  if (schema && ::parquet::arrow::ToParquetSchema(schema.get(), writer_props, &parquet_schema).ok() &&
      parquet_schema->num_columns() > 0) {
    for (int i = 0; i < parquet_schema->num_columns(); ++i) {
      const auto& col_path = parquet_schema->Column(i)->path();
      ARROW_RETURN_NOT_OK(check_codec(writer_props.compression(col_path), writer_props.compression_level(col_path)));
    }
  } else {
    const auto& p = writer_props.default_column_properties();
    ARROW_RETURN_NOT_OK(check_codec(p.compression(), p.compression_level()));
  }
  return arrow::Status::OK();
}

arrow::Status ensure_local_parent_dir(const std::shared_ptr<arrow::fs::FileSystem>& fs, const std::string& file_path) {
  if (IsLocalFileSystem(fs)) {
    boost::filesystem::path dir_path(file_path);
    auto parent_dir_path = dir_path.parent_path();
    auto create_dir_result = fs->CreateDir(parent_dir_path.string());
    if (!create_dir_result.ok()) {
      return arrow::Status::IOError(fmt::format("Failed to create directory [path={}, details: {}]",
                                                parent_dir_path.string(),  // NOLINT
                                                create_dir_result.ToString()));
    }
  }
  return arrow::Status::OK();
}

arrow::Status flush_cached_batches(
    std::vector<std::shared_ptr<arrow::RecordBatch>>& cached_batches,
    std::vector<size_t>& cached_batch_sizes,
    size_t& cached_size,
    const std::function<arrow::Status(const std::vector<std::shared_ptr<arrow::RecordBatch>>&, size_t)>&
        write_row_group) {
  std::vector<std::shared_ptr<arrow::RecordBatch>> row_group_batches;
  std::vector<size_t> row_group_batch_sizes;
  size_t rg_size = 0;

  for (size_t i = 0; i < cached_batches.size(); ++i) {
    const auto& batch = cached_batches[i];
    size_t batch_size = cached_batch_sizes[i];
    int64_t total_rows = batch->num_rows();
    if (total_rows == 0) {
      continue;
    }
    double avg_row_size = static_cast<double>(batch_size) / total_rows;
    int64_t offset = 0;

    while (offset < total_rows) {
      // Check if current row group is already full
      if (rg_size >= DEFAULT_MAX_ROW_GROUP_SIZE) {
        ARROW_RETURN_NOT_OK(write_row_group(row_group_batches, rg_size));
        row_group_batches.clear();
        row_group_batch_sizes.clear();
        rg_size = 0;
      }

      size_t remain_size = 0;
      if (rg_size < DEFAULT_MAX_ROW_GROUP_SIZE) {
        remain_size = DEFAULT_MAX_ROW_GROUP_SIZE - rg_size;
      }

      auto max_rows = static_cast<int64_t>(remain_size / avg_row_size);
      if (max_rows <= 0) {
        max_rows = 1;
      }
      int64_t slice_len = std::min(max_rows, total_rows - offset);
      auto slice = batch->Slice(offset, slice_len);
      size_t slice_size = static_cast<size_t>(avg_row_size * slice_len);
      row_group_batches.emplace_back(std::move(slice));
      row_group_batch_sizes.emplace_back(slice_size);
      rg_size += slice_size;
      offset += slice_len;
    }
  }

  // Keep remaining batches for next flush
  cached_batches = std::move(row_group_batches);
  cached_batch_sizes = std::move(row_group_batch_sizes);
  cached_size = rg_size;
  return arrow::Status::OK();
}

size_t compute_retained_buffer_size(const std::vector<std::shared_ptr<arrow::RecordBatch>>& cached_batches) {
  size_t size = 0;
  for (const auto& batch : cached_batches) {
    // Count backing buffers, not just the logical rows of a retained slice.
    size += GetRecordBatchMemorySize(batch);
  }
  return size;
}

}  // namespace milvus_storage::parquet::internal
