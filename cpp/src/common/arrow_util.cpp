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

#include "milvus-storage/common/arrow_util.h"

#include <cstdint>
#include <iostream>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_base.h>
#include <arrow/array/concatenate.h>
#include <arrow/array/data.h>
#include <arrow/array/util.h>
#include <arrow/chunk_resolver.h>
#include <arrow/compute/cast.h>
#include <arrow/extension_type.h>
#include <arrow/type.h>
#include <arrow/table.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/record_batch.h>
#include <fmt/format.h>

#include "milvus-storage/common/macro.h"

namespace milvus_storage {

arrow::Result<std::unique_ptr<parquet::arrow::FileReader>> MakeArrowFileReader(
    arrow::fs::FileSystem& fs,
    const std::string& file_path,
    const parquet::ReaderProperties& read_properties,
    const parquet::ArrowReaderProperties& arrow_reader_properties) {
  ARROW_ASSIGN_OR_RAISE(auto file, fs.OpenInputFile(file_path));
  parquet::arrow::FileReaderBuilder builder;
  std::unique_ptr<parquet::arrow::FileReader> reader;

  // Create a completely independent deep copy of read_properties to prevent any mutations
  // This ensures the original read_properties object remains unchanged
  auto read_properties_copy = std::make_shared<parquet::ReaderProperties>(read_properties);
  if (read_properties.file_decryption_properties()) {
    auto deep_copied_decryption = read_properties.file_decryption_properties()->DeepClone();
    read_properties_copy->file_decryption_properties(std::move(deep_copied_decryption));
  }

  ARROW_RETURN_NOT_OK(builder.Open(std::move(file), *read_properties_copy));
  ARROW_RETURN_NOT_OK(
      builder.memory_pool(arrow::default_memory_pool())->properties(arrow_reader_properties)->Build(&reader));
  return std::move(reader);
}

size_t CalculateArrayDataMemorySize(const std::shared_ptr<arrow::ArrayData>& array_data,
                                    std::unordered_set<const void*>& seen_buffers) {
  if (!array_data) {
    return 0;
  }
  size_t size = 0;

  for (const auto& buffer : array_data->buffers) {
    if (buffer && buffer->data()) {
      if (seen_buffers.insert(buffer->data()).second) {
        size += buffer->size();
      }
    }
  }

  for (const auto& child : array_data->child_data) {
    size += CalculateArrayDataMemorySize(child, seen_buffers);
  }

  return size;
}

size_t CalculateArrayMemorySize(const std::shared_ptr<arrow::Array>& array,
                                std::unordered_set<const void*>& seen_buffers) {
  if (!array) {
    return 0;
  }
  return CalculateArrayDataMemorySize(array->data(), seen_buffers);
}

size_t GetArrowArrayMemorySize(const std::shared_ptr<arrow::Array>& array) {
  std::unordered_set<const void*> seen_buffers;
  return CalculateArrayMemorySize(array, seen_buffers);
}

size_t GetRecordBatchMemorySize(const std::shared_ptr<arrow::RecordBatch>& record_batch) {
  std::unordered_set<const void*> seen_buffers;
  size_t total_size = 0;

  for (int i = 0; i < record_batch->num_columns(); ++i) {
    total_size += CalculateArrayMemorySize(record_batch->column(i), seen_buffers);
  }
  return total_size;
}

size_t GetTableMemorySize(const std::shared_ptr<arrow::Table>& table) {
  std::unordered_set<const void*> seen_buffers;
  size_t total_size = 0;
  for (int i = 0; i < table->num_columns(); ++i) {
    auto chunked_array = table->column(i);
    for (int j = 0; j < chunked_array->num_chunks(); ++j) {
      total_size += CalculateArrayMemorySize(chunked_array->chunk(j), seen_buffers);
    }
  }
  return total_size;
}

static inline bool WillCombineChunksCopy(const std::shared_ptr<arrow::Table>& table) {
  for (int i = 0; i < table->num_columns(); ++i) {
    if (table->column(i)->num_chunks() > 1) {
      return true;
    }
  }
  return false;
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> ConvertTableToRecordBatch(const std::shared_ptr<arrow::Table>& table,
                                                                             bool allow_concat) {
  assert(table && table->num_rows() != 0);

  if (!allow_concat && WillCombineChunksCopy(table)) {
    return arrow::Status::Invalid(
        "Fail to convert table to record batch, current table has multiple chunks"
        " which will trigger copy when combining chunks");
  }

  return table->CombineChunksToBatch();
}

arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> ConvertTableToRecordBatchs(
    const std::shared_ptr<arrow::Table>& table) {
  std::vector<std::shared_ptr<arrow::RecordBatch>> result;
  std::shared_ptr<arrow::RecordBatch> rb;
  arrow::TableBatchReader table_reader(table);

  while (true) {
    ARROW_RETURN_NOT_OK(table_reader.ReadNext(&rb));
    if (!rb) {
      break;
    }
    result.emplace_back(rb);
  }

  return result;
}

arrow::Result<std::shared_ptr<arrow::Table>> CopySelectedRows(const std::shared_ptr<arrow::Table>& table,
                                                              const std::vector<int64_t>& indices) {
  // Validate all requested row indices before allocating output builders.
  const auto output_length = static_cast<int64_t>(indices.size());
  for (const auto index : indices) {
    if (index < 0 || index >= table->num_rows()) {
      return arrow::Status::IndexError(
          fmt::format("Index {} out of bounds for table with {} rows", index, table->num_rows()));
    }
  }

  // Materialize selected rows one column at a time.
  std::vector<std::shared_ptr<arrow::ChunkedArray>> new_columns;
  new_columns.reserve(table->num_columns());
  for (int i = 0; i < table->num_columns(); ++i) {
    const auto& column = table->column(i);
    arrow::internal::ChunkResolver resolver(column->chunks());

    // Extension arrays are intentionally unsupported because Arrow cannot create
    // a builder for ExtensionType with MakeBuilderExactIndex().
    ARROW_ASSIGN_OR_RAISE(auto builder, arrow::MakeBuilderExactIndex(column->type()));
    ARROW_RETURN_NOT_OK(builder->Reserve(output_length));

    // Resolve each table row index to its source chunk and copy it into the builder.
    int64_t output_index = 0;
    while (output_index < output_length) {
      const auto input_index = indices[output_index];
      const auto location = resolver.Resolve(input_index);
      const auto& chunk = column->chunk(static_cast<int>(location.chunk_index));

      // Coalesce adjacent indices from the same chunk into one slice copy.
      int64_t run_length = 1;
      while (output_index + run_length < output_length && location.index_in_chunk + run_length < chunk->length() &&
             indices[output_index + run_length] == input_index + run_length) {
        ++run_length;
      }

      ARROW_RETURN_NOT_OK(
          builder->AppendArraySlice(arrow::ArraySpan(*chunk->data()), location.index_in_chunk, run_length));
      output_index += run_length;
    }

    // Finish the materialized column before moving to the next one.
    ARROW_ASSIGN_OR_RAISE(auto array, builder->Finish());
    new_columns.emplace_back(std::make_shared<arrow::ChunkedArray>(std::move(array)));
  }

  // Rebuild and validate the table with the original schema.
  auto result = arrow::Table::Make(table->schema(), std::move(new_columns), output_length);
  ARROW_RETURN_NOT_OK(result->Validate());
  return result;
}

arrow::Result<std::shared_ptr<arrow::Array>> AlignArrayToType(const std::shared_ptr<arrow::Array>& array,
                                                              const std::shared_ptr<arrow::DataType>& target_type) {
  if (!array || !target_type) {
    return arrow::Status::Invalid("Cannot align null array or null target type");
  }

  // Zero-copy fast path when source and target types already match.
  if (array->type()->Equals(*target_type)) {
    return array;
  }

  // ExtensionType: align the underlying storage array, then re-wrap with target_type.
  if (target_type->id() == arrow::Type::EXTENSION) {
    const auto& target_ext = static_cast<const arrow::ExtensionType&>(*target_type);
    auto storage = array->type_id() == arrow::Type::EXTENSION
                       ? static_cast<const arrow::ExtensionArray&>(*array).storage()
                       : array;
    ARROW_ASSIGN_OR_RAISE(auto aligned_storage, AlignArrayToType(storage, target_ext.storage_type()));
    return arrow::ExtensionType::WrapArray(target_type, std::move(aligned_storage));
  }
  if (array->type_id() == arrow::Type::EXTENSION) {
    auto storage = static_cast<const arrow::ExtensionArray&>(*array).storage();
    return AlignArrayToType(storage, target_type);
  }

  // Nested types: recursively align child arrays while reusing existing buffers, offsets,
  // and slice offsets. This avoids arrow::compute::Cast limitations on Struct/Map in Arrow 17.
  switch (target_type->id()) {
    case arrow::Type::LIST: {
      if (array->type_id() == arrow::Type::LIST) {
        const auto& target_list = static_cast<const arrow::ListType&>(*target_type);
        const auto& data = array->data();
        if (data->child_data.size() != 1) {
          return arrow::Status::Invalid("Expected 1 child array in ListArray");
        }
        ARROW_ASSIGN_OR_RAISE(auto aligned_values,
                              AlignArrayToType(arrow::MakeArray(data->child_data[0]), target_list.value_type()));
        auto aligned_data = arrow::ArrayData::Make(target_type, data->length, data->buffers, {aligned_values->data()},
                                                   data->null_count, data->offset);
        return arrow::MakeArray(std::move(aligned_data));
      }
      break;
    }
    case arrow::Type::LARGE_LIST: {
      if (array->type_id() == arrow::Type::LARGE_LIST) {
        const auto& target_list = static_cast<const arrow::LargeListType&>(*target_type);
        const auto& data = array->data();
        if (data->child_data.size() != 1) {
          return arrow::Status::Invalid("Expected 1 child array in LargeListArray");
        }
        ARROW_ASSIGN_OR_RAISE(auto aligned_values,
                              AlignArrayToType(arrow::MakeArray(data->child_data[0]), target_list.value_type()));
        auto aligned_data = arrow::ArrayData::Make(target_type, data->length, data->buffers, {aligned_values->data()},
                                                   data->null_count, data->offset);
        return arrow::MakeArray(std::move(aligned_data));
      }
      break;
    }
    case arrow::Type::FIXED_SIZE_LIST: {
      if (array->type_id() == arrow::Type::FIXED_SIZE_LIST) {
        const auto& src_list = static_cast<const arrow::FixedSizeListType&>(*array->type());
        const auto& target_list = static_cast<const arrow::FixedSizeListType&>(*target_type);
        if (src_list.list_size() == target_list.list_size()) {
          const auto& data = array->data();
          if (data->child_data.size() != 1) {
            return arrow::Status::Invalid("Expected 1 child array in FixedSizeListArray");
          }
          ARROW_ASSIGN_OR_RAISE(auto aligned_values,
                                AlignArrayToType(arrow::MakeArray(data->child_data[0]), target_list.value_type()));
          auto aligned_data = arrow::ArrayData::Make(target_type, data->length, data->buffers, {aligned_values->data()},
                                                     data->null_count, data->offset);
          return arrow::MakeArray(std::move(aligned_data));
        }
      }
      break;
    }
    case arrow::Type::MAP: {
      if (array->type_id() == arrow::Type::MAP) {
        const auto& target_map = static_cast<const arrow::MapType&>(*target_type);
        const auto& data = array->data();
        if (data->child_data.size() != 1) {
          return arrow::Status::Invalid("Expected 1 child array in MapArray");
        }
        const auto& entries_data = data->child_data[0];
        if (!entries_data || entries_data->child_data.size() != 2) {
          return arrow::Status::Invalid("Expected 2 child arrays in MapArray entries struct");
        }
        ARROW_ASSIGN_OR_RAISE(auto aligned_keys,
                              AlignArrayToType(arrow::MakeArray(entries_data->child_data[0]), target_map.key_type()));
        ARROW_ASSIGN_OR_RAISE(auto aligned_items,
                              AlignArrayToType(arrow::MakeArray(entries_data->child_data[1]), target_map.item_type()));
        auto aligned_entries = arrow::ArrayData::Make(
            target_map.value_type(), entries_data->length, entries_data->buffers,
            {aligned_keys->data(), aligned_items->data()}, entries_data->null_count, entries_data->offset);
        auto aligned_data = arrow::ArrayData::Make(target_type, data->length, data->buffers,
                                                   {std::move(aligned_entries)}, data->null_count, data->offset);
        return arrow::MakeArray(std::move(aligned_data));
      }
      break;
    }
    case arrow::Type::STRUCT: {
      if (array->type_id() == arrow::Type::STRUCT) {
        const auto& src_struct = static_cast<const arrow::StructType&>(*array->type());
        const auto& target_struct = static_cast<const arrow::StructType&>(*target_type);
        const auto& data = array->data();
        if (src_struct.num_fields() != target_struct.num_fields() ||
            static_cast<int>(data->child_data.size()) != target_struct.num_fields()) {
          return arrow::Status::TypeError(fmt::format(
              "Cannot align struct array from {} to {}: field count mismatch ({} vs {})", array->type()->ToString(),
              target_type->ToString(), src_struct.num_fields(), target_struct.num_fields()));
        }
        std::vector<std::shared_ptr<arrow::ArrayData>> aligned_children;
        aligned_children.reserve(target_struct.num_fields());
        for (int i = 0; i < target_struct.num_fields(); ++i) {
          if (src_struct.field(i)->name() != target_struct.field(i)->name()) {
            return arrow::Status::TypeError(
                fmt::format("Cannot align struct array from {} to {}: field name mismatch at index {} ('{}' vs '{}')",
                            array->type()->ToString(), target_type->ToString(), i, src_struct.field(i)->name(),
                            target_struct.field(i)->name()));
          }
          ARROW_ASSIGN_OR_RAISE(auto aligned_child, AlignArrayToType(arrow::MakeArray(data->child_data[i]),
                                                                     target_struct.field(i)->type()));
          aligned_children.emplace_back(aligned_child->data());
        }
        auto aligned_data = arrow::ArrayData::Make(target_type, data->length, data->buffers,
                                                   std::move(aligned_children), data->null_count, data->offset);
        return arrow::MakeArray(std::move(aligned_data));
      }
      break;
    }
    default:
      break;
  }

  // Scalar and dictionary types: safe cast (rejects silent precision truncation / overflow).
  ARROW_ASSIGN_OR_RAISE(auto casted, arrow::compute::Cast(array, target_type, arrow::compute::CastOptions::Safe()));
  return casted.make_array();
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>> AlignChunkedArrayToType(
    const std::shared_ptr<arrow::ChunkedArray>& chunked_array, const std::shared_ptr<arrow::DataType>& target_type) {
  if (!chunked_array || !target_type) {
    return arrow::Status::Invalid("Cannot align null chunked array or null target type");
  }

  if (chunked_array->type()->Equals(*target_type)) {
    return chunked_array;
  }

  arrow::ArrayVector aligned_chunks;
  aligned_chunks.reserve(chunked_array->num_chunks());
  for (int i = 0; i < chunked_array->num_chunks(); ++i) {
    ARROW_ASSIGN_OR_RAISE(auto aligned_chunk, AlignArrayToType(chunked_array->chunk(i), target_type));
    aligned_chunks.emplace_back(std::move(aligned_chunk));
  }
  return std::make_shared<arrow::ChunkedArray>(std::move(aligned_chunks), target_type);
}

arrow::Result<std::string> GetEnvVar(const char* name) {
#ifdef _WIN32
  // On Windows, getenv() reads an early copy of the process' environment
  // which doesn't get updated when SetEnvironmentVariable() is called.
  constexpr int32_t bufsize = 2000;
  char c_str[bufsize];
  auto res = GetEnvironmentVariableA(name, c_str, bufsize);
  if (res >= bufsize) {
    return arrow::Status::CapacityError("environment variable value too long");
  } else if (res == 0) {
    return arrow::Status::KeyError("environment variable undefined");
  }
  return std::string(c_str);
#else
  char* c_str = getenv(name);
  if (c_str == nullptr) {
    return arrow::Status::KeyError("environment variable undefined");
  }
  return std::string(c_str);
#endif
}

arrow::Result<std::string> GetEnvVar(const std::string& name) { return GetEnvVar(name.c_str()); }

}  // namespace milvus_storage
