// Copyright 2026 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>

#include <arrow/api.h>
#include <arrow/extension_type.h>
#include <optional>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "milvus-storage/common/arrow_util.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

arrow::Result<std::shared_ptr<arrow::Array>> BuildInt64Array(const std::vector<int64_t>& values) {
  arrow::Int64Builder builder;
  ARROW_RETURN_NOT_OK(builder.AppendValues(values));
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildStringViewArray(const std::vector<std::string>& values) {
  arrow::StringViewBuilder builder;
  for (const auto& value : values) {
    ARROW_RETURN_NOT_OK(builder.Append(value));
  }
  return builder.Finish();
}

std::unordered_set<const void*> VariadicBufferAddresses(const std::shared_ptr<arrow::ChunkedArray>& column) {
  std::unordered_set<const void*> addresses;
  for (const auto& chunk : column->chunks()) {
    const auto& buffers = chunk->data()->buffers;
    for (size_t i = 2; i < buffers.size(); ++i) {
      if (buffers[i] && buffers[i]->data()) {
        addresses.insert(buffers[i]->data());
      }
    }
  }
  return addresses;
}

}  // namespace

TEST(ArrowUtilTest, CopySelectedRowsMaterializesAcrossChunks) {
  ASSERT_AND_ASSIGN(auto ids0, BuildInt64Array({10, 20}));
  ASSERT_AND_ASSIGN(auto ids1, BuildInt64Array({30, 40}));
  ASSERT_AND_ASSIGN(auto strings0,
                    BuildStringViewArray({"zero-value-longer-than-inline", "one-value-longer-than-inline"}));
  ASSERT_AND_ASSIGN(auto strings1,
                    BuildStringViewArray({"two-value-longer-than-inline", "three-value-longer-than-inline"}));
  auto id_column = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{ids0, ids1});
  auto string_column = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{strings0, strings1});
  auto table =
      arrow::Table::Make(arrow::schema({arrow::field("id", arrow::int64()), arrow::field("text", arrow::utf8_view())}),
                         {id_column, string_column});

  const auto input_string_buffers = VariadicBufferAddresses(string_column);
  ASSERT_FALSE(input_string_buffers.empty());

  ASSERT_AND_ASSIGN(auto copied, CopySelectedRows(table, {3, 0, 2}));

  ASSERT_EQ(copied->num_rows(), 3);
  ASSERT_EQ(copied->column(0)->num_chunks(), 1);
  ASSERT_EQ(copied->column(1)->num_chunks(), 1);
  ASSERT_EQ(copied->column(1)->type()->id(), arrow::Type::STRING_VIEW);

  auto copied_ids = std::static_pointer_cast<arrow::Int64Array>(copied->column(0)->chunk(0));
  EXPECT_EQ(copied_ids->Value(0), 40);
  EXPECT_EQ(copied_ids->Value(1), 10);
  EXPECT_EQ(copied_ids->Value(2), 30);

  auto copied_strings = std::static_pointer_cast<arrow::StringViewArray>(copied->column(1)->chunk(0));
  EXPECT_EQ(copied_strings->GetView(0), "three-value-longer-than-inline");
  EXPECT_EQ(copied_strings->GetView(1), "zero-value-longer-than-inline");
  EXPECT_EQ(copied_strings->GetView(2), "two-value-longer-than-inline");

  const auto output_string_buffers = VariadicBufferAddresses(copied->column(1));
  ASSERT_FALSE(output_string_buffers.empty());
  for (const auto* address : output_string_buffers) {
    EXPECT_EQ(input_string_buffers.count(address), 0);
  }
}

TEST(ArrowUtilTest, CopySelectedRowsRejectsInvalidIndices) {
  ASSERT_AND_ASSIGN(auto values, BuildInt64Array({10, 20}));
  auto table = arrow::Table::Make(arrow::schema({arrow::field("id", arrow::int64())}), {values});

  EXPECT_FALSE(CopySelectedRows(table, {-1}).ok());
  EXPECT_FALSE(CopySelectedRows(table, {2}).ok());
}

namespace {

class TestTimestampExtType final : public arrow::ExtensionType {
  public:
  explicit TestTimestampExtType(std::shared_ptr<arrow::DataType> storage_type)
      : arrow::ExtensionType(std::move(storage_type)) {}

  std::string extension_name() const override { return "milvus_storage.test_ts_ext"; }

  bool ExtensionEquals(const arrow::ExtensionType& other) const override {
    return other.extension_name() == extension_name() && storage_type_->Equals(*other.storage_type());
  }

  std::shared_ptr<arrow::Array> MakeArray(std::shared_ptr<arrow::ArrayData> data) const override {
    return std::make_shared<arrow::ExtensionArray>(std::move(data));
  }

  arrow::Result<std::shared_ptr<arrow::DataType>> Deserialize(std::shared_ptr<arrow::DataType> storage_type,
                                                              const std::string& /*serialized*/) const override {
    return std::make_shared<TestTimestampExtType>(std::move(storage_type));
  }

  std::string Serialize() const override { return ""; }
};

arrow::Result<std::shared_ptr<arrow::Array>> BuildTimestampArray(const std::shared_ptr<arrow::DataType>& type,
                                                                 const std::vector<std::optional<int64_t>>& values) {
  arrow::TimestampBuilder builder(type, arrow::default_memory_pool());
  for (const auto& v : values) {
    if (v.has_value()) {
      ARROW_RETURN_NOT_OK(builder.Append(*v));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildTime32Array(const std::shared_ptr<arrow::DataType>& type,
                                                              const std::vector<std::optional<int32_t>>& values) {
  arrow::Time32Builder builder(type, arrow::default_memory_pool());
  for (const auto& v : values) {
    if (v.has_value()) {
      ARROW_RETURN_NOT_OK(builder.Append(*v));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildDate32Array(const std::vector<std::optional<int32_t>>& values) {
  arrow::Date32Builder builder;
  for (const auto& v : values) {
    if (v.has_value()) {
      ARROW_RETURN_NOT_OK(builder.Append(*v));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildDate64Array(const std::vector<std::optional<int64_t>>& values) {
  arrow::Date64Builder builder;
  for (const auto& v : values) {
    if (v.has_value()) {
      ARROW_RETURN_NOT_OK(builder.Append(*v));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildInt32NullableArray(
    const std::vector<std::optional<int32_t>>& values) {
  arrow::Int32Builder builder;
  for (const auto& v : values) {
    if (v.has_value()) {
      ARROW_RETURN_NOT_OK(builder.Append(*v));
    } else {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildTimestampListArray(
    const std::shared_ptr<arrow::DataType>& list_type,
    const std::vector<std::optional<std::vector<std::optional<int64_t>>>>& rows) {
  auto value_type = std::static_pointer_cast<arrow::ListType>(list_type)->value_type();
  auto value_builder = std::make_shared<arrow::TimestampBuilder>(value_type, arrow::default_memory_pool());
  arrow::ListBuilder builder(arrow::default_memory_pool(), value_builder, list_type);
  for (const auto& row : rows) {
    if (!row.has_value()) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    ARROW_RETURN_NOT_OK(builder.Append());
    for (const auto& elem : *row) {
      if (elem.has_value()) {
        ARROW_RETURN_NOT_OK(value_builder->Append(*elem));
      } else {
        ARROW_RETURN_NOT_OK(value_builder->AppendNull());
      }
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildTimestampLargeListArray(
    const std::shared_ptr<arrow::DataType>& list_type,
    const std::vector<std::optional<std::vector<std::optional<int64_t>>>>& rows) {
  auto value_type = std::static_pointer_cast<arrow::LargeListType>(list_type)->value_type();
  auto value_builder = std::make_shared<arrow::TimestampBuilder>(value_type, arrow::default_memory_pool());
  arrow::LargeListBuilder builder(arrow::default_memory_pool(), value_builder, list_type);
  for (const auto& row : rows) {
    if (!row.has_value()) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    ARROW_RETURN_NOT_OK(builder.Append());
    for (const auto& elem : *row) {
      if (elem.has_value()) {
        ARROW_RETURN_NOT_OK(value_builder->Append(*elem));
      } else {
        ARROW_RETURN_NOT_OK(value_builder->AppendNull());
      }
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildTimestampFixedSizeListArray(
    const std::shared_ptr<arrow::DataType>& fsl_type,
    const std::vector<std::optional<std::vector<std::optional<int64_t>>>>& rows) {
  auto value_type = std::static_pointer_cast<arrow::FixedSizeListType>(fsl_type)->value_type();
  auto value_builder = std::make_shared<arrow::TimestampBuilder>(value_type, arrow::default_memory_pool());
  arrow::FixedSizeListBuilder builder(arrow::default_memory_pool(), value_builder, fsl_type);
  for (const auto& row : rows) {
    if (!row.has_value()) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    ARROW_RETURN_NOT_OK(builder.Append());
    for (const auto& elem : *row) {
      if (elem.has_value()) {
        ARROW_RETURN_NOT_OK(value_builder->Append(*elem));
      } else {
        ARROW_RETURN_NOT_OK(value_builder->AppendNull());
      }
    }
  }
  return builder.Finish();
}

arrow::Result<std::shared_ptr<arrow::Array>> BuildTimestampMapArray(
    const std::shared_ptr<arrow::DataType>& map_type,
    const std::vector<std::optional<std::vector<std::pair<std::string, std::optional<int64_t>>>>>& rows) {
  auto item_type = std::static_pointer_cast<arrow::MapType>(map_type)->item_type();
  auto key_builder = std::make_shared<arrow::StringBuilder>();
  auto item_builder = std::make_shared<arrow::TimestampBuilder>(item_type, arrow::default_memory_pool());
  arrow::MapBuilder builder(arrow::default_memory_pool(), key_builder, item_builder, map_type);
  for (const auto& row : rows) {
    if (!row.has_value()) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    ARROW_RETURN_NOT_OK(builder.Append());
    for (const auto& [k, v] : *row) {
      ARROW_RETURN_NOT_OK(key_builder->Append(k));
      if (v.has_value()) {
        ARROW_RETURN_NOT_OK(item_builder->Append(*v));
      } else {
        ARROW_RETURN_NOT_OK(item_builder->AppendNull());
      }
    }
  }
  return builder.Finish();
}

}  // namespace

TEST(ArrowUtilTest, AlignArrayToTypeZeroCopyFastPath) {
  ASSERT_AND_ASSIGN(auto values, BuildInt64Array({1, 2, 3}));
  ASSERT_AND_ASSIGN(auto aligned, AlignArrayToType(values, arrow::int64()));
  EXPECT_EQ(aligned.get(), values.get());

  auto chunked = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{values});
  ASSERT_AND_ASSIGN(auto aligned_chunked, AlignChunkedArrayToType(chunked, arrow::int64()));
  EXPECT_EQ(aligned_chunked.get(), chunked.get());
}

TEST(ArrowUtilTest, AlignArrayToTypeTemporalAndSafeTruncation) {
  auto ms_type = arrow::timestamp(arrow::TimeUnit::MILLI);
  auto sec_type = arrow::timestamp(arrow::TimeUnit::SECOND);
  auto ms_utc_type = arrow::timestamp(arrow::TimeUnit::MILLI, "UTC");
  auto sec_utc_type = arrow::timestamp(arrow::TimeUnit::SECOND, "UTC");
  auto time_ms_type = arrow::time32(arrow::TimeUnit::MILLI);
  auto time_sec_type = arrow::time32(arrow::TimeUnit::SECOND);

  ASSERT_AND_ASSIGN(auto ms_arr, BuildTimestampArray(ms_type, {1000, -1000, 0, std::nullopt}));
  ASSERT_AND_ASSIGN(auto expected_sec_arr, BuildTimestampArray(sec_type, {1, -1, 0, std::nullopt}));
  ASSERT_AND_ASSIGN(auto sec_arr, AlignArrayToType(ms_arr, sec_type));
  ASSERT_STATUS_OK(sec_arr->ValidateFull());
  EXPECT_TRUE(sec_arr->Equals(expected_sec_arr));

  ASSERT_AND_ASSIGN(auto ms_utc_arr, BuildTimestampArray(ms_utc_type, {1000, -2000, std::nullopt}));
  ASSERT_AND_ASSIGN(auto expected_sec_utc_arr, BuildTimestampArray(sec_utc_type, {1, -2, std::nullopt}));
  ASSERT_AND_ASSIGN(auto sec_utc_arr, AlignArrayToType(ms_utc_arr, sec_utc_type));
  ASSERT_STATUS_OK(sec_utc_arr->ValidateFull());
  EXPECT_TRUE(sec_utc_arr->Equals(expected_sec_utc_arr));

  ASSERT_AND_ASSIGN(auto time_ms_arr, BuildTime32Array(time_ms_type, {1000, 3661000, 0, std::nullopt}));
  ASSERT_AND_ASSIGN(auto expected_time_sec_arr, BuildTime32Array(time_sec_type, {1, 3661, 0, std::nullopt}));
  ASSERT_AND_ASSIGN(auto time_sec_arr, AlignArrayToType(time_ms_arr, time_sec_type));
  ASSERT_STATUS_OK(time_sec_arr->ValidateFull());
  EXPECT_TRUE(time_sec_arr->Equals(expected_time_sec_arr));

  ASSERT_AND_ASSIGN(auto d32_arr, BuildDate32Array({0, 1, -1, std::nullopt}));
  ASSERT_AND_ASSIGN(auto expected_d64_arr, BuildDate64Array({0, 86400000, -86400000, std::nullopt}));
  ASSERT_AND_ASSIGN(auto d64_arr, AlignArrayToType(d32_arr, arrow::date64()));
  ASSERT_STATUS_OK(d64_arr->ValidateFull());
  EXPECT_TRUE(d64_arr->Equals(expected_d64_arr));

  // Safe cast must reject sub-second values rather than silently truncating.
  ASSERT_AND_ASSIGN(auto non_multiple_ts, BuildTimestampArray(ms_type, {1500}));
  EXPECT_FALSE(AlignArrayToType(non_multiple_ts, sec_type).ok());

  ASSERT_AND_ASSIGN(auto non_multiple_time, BuildTime32Array(time_ms_type, {1500}));
  EXPECT_FALSE(AlignArrayToType(non_multiple_time, time_sec_type).ok());
}

TEST(ArrowUtilTest, AlignArrayToTypeNestedAndSliced) {
  auto ms_type = arrow::timestamp(arrow::TimeUnit::MILLI);
  auto sec_type = arrow::timestamp(arrow::TimeUnit::SECOND);

  // List (including sliced and element vs item field name mismatch)
  auto src_list_type = arrow::list(arrow::field("element", ms_type, true));
  auto dst_list_type = arrow::list(arrow::field("item", sec_type, true));
  ASSERT_AND_ASSIGN(auto src_list,
                    BuildTimestampListArray(src_list_type, {std::vector<std::optional<int64_t>>{1000, -1000},
                                                            std::vector<std::optional<int64_t>>{}, std::nullopt,
                                                            std::vector<std::optional<int64_t>>{2000, std::nullopt}}));
  ASSERT_AND_ASSIGN(auto expected_list,
                    BuildTimestampListArray(dst_list_type, {std::vector<std::optional<int64_t>>{1, -1},
                                                            std::vector<std::optional<int64_t>>{}, std::nullopt,
                                                            std::vector<std::optional<int64_t>>{2, std::nullopt}}));
  ASSERT_AND_ASSIGN(auto aligned_list, AlignArrayToType(src_list->Slice(1, 3), dst_list_type));
  ASSERT_STATUS_OK(aligned_list->ValidateFull());
  EXPECT_TRUE(aligned_list->type()->Equals(*dst_list_type));
  EXPECT_TRUE(aligned_list->Equals(expected_list->Slice(1, 3)));

  // LargeList (including sliced)
  auto src_large_list_type = arrow::large_list(ms_type);
  auto dst_large_list_type = arrow::large_list(sec_type);
  ASSERT_AND_ASSIGN(
      auto src_large_list,
      BuildTimestampLargeListArray(src_large_list_type, {std::vector<std::optional<int64_t>>{1000}, std::nullopt,
                                                         std::vector<std::optional<int64_t>>{3000, -4000}}));
  ASSERT_AND_ASSIGN(
      auto expected_large_list,
      BuildTimestampLargeListArray(dst_large_list_type, {std::vector<std::optional<int64_t>>{1}, std::nullopt,
                                                         std::vector<std::optional<int64_t>>{3, -4}}));
  ASSERT_AND_ASSIGN(auto aligned_large_list, AlignArrayToType(src_large_list->Slice(1, 2), dst_large_list_type));
  ASSERT_STATUS_OK(aligned_large_list->ValidateFull());
  EXPECT_TRUE(aligned_large_list->Equals(expected_large_list->Slice(1, 2)));

  // FixedSizeList (including sliced)
  auto src_fsl_type = arrow::fixed_size_list(ms_type, 2);
  auto dst_fsl_type = arrow::fixed_size_list(sec_type, 2);
  ASSERT_AND_ASSIGN(auto src_fsl, BuildTimestampFixedSizeListArray(
                                      src_fsl_type, {std::vector<std::optional<int64_t>>{1000, 2000}, std::nullopt,
                                                     std::vector<std::optional<int64_t>>{-3000, std::nullopt}}));
  ASSERT_AND_ASSIGN(auto expected_fsl, BuildTimestampFixedSizeListArray(
                                           dst_fsl_type, {std::vector<std::optional<int64_t>>{1, 2}, std::nullopt,
                                                          std::vector<std::optional<int64_t>>{-3, std::nullopt}}));
  ASSERT_AND_ASSIGN(auto aligned_fsl, AlignArrayToType(src_fsl->Slice(1, 2), dst_fsl_type));
  ASSERT_STATUS_OK(aligned_fsl->ValidateFull());
  EXPECT_TRUE(aligned_fsl->Equals(expected_fsl->Slice(1, 2)));

  // Struct (including sliced and null struct rows)
  auto src_struct_type = arrow::struct_({arrow::field("ts", ms_type), arrow::field("d", arrow::date32())});
  auto dst_struct_type = arrow::struct_({arrow::field("ts", sec_type), arrow::field("d", arrow::date64())});
  ASSERT_AND_ASSIGN(auto src_ts_child, BuildTimestampArray(ms_type, {1000, std::nullopt, std::nullopt, -5000}));
  ASSERT_AND_ASSIGN(auto src_d_child, BuildDate32Array({1, std::nullopt, -1, 0}));
  ASSERT_AND_ASSIGN(auto dst_ts_child, BuildTimestampArray(sec_type, {1, std::nullopt, std::nullopt, -5}));
  ASSERT_AND_ASSIGN(auto dst_d_child, BuildDate64Array({86400000, std::nullopt, -86400000, 0}));
  arrow::BooleanBuilder valid_builder;
  ASSERT_STATUS_OK(valid_builder.AppendValues(std::vector<uint8_t>{1, 0, 1, 1}));
  ASSERT_AND_ASSIGN(auto valid_arr, valid_builder.Finish());
  auto validity_bitmap = valid_arr->data()->buffers[1];
  auto src_struct = std::make_shared<arrow::StructArray>(
      src_struct_type, 4, arrow::ArrayVector{src_ts_child, src_d_child}, validity_bitmap, /*null_count=*/1);
  auto expected_struct = std::make_shared<arrow::StructArray>(
      dst_struct_type, 4, arrow::ArrayVector{dst_ts_child, dst_d_child}, validity_bitmap, /*null_count=*/1);
  ASSERT_AND_ASSIGN(auto aligned_struct, AlignArrayToType(src_struct->Slice(1, 3), dst_struct_type));
  ASSERT_STATUS_OK(aligned_struct->ValidateFull());
  EXPECT_TRUE(aligned_struct->type()->Equals(*dst_struct_type));
  EXPECT_TRUE(aligned_struct->Equals(expected_struct->Slice(1, 3)));

  // Map (including sliced and null maps)
  auto src_map_type = arrow::map(arrow::utf8(), ms_type);
  auto dst_map_type = arrow::map(arrow::utf8(), sec_type);
  using MapRow = std::optional<std::vector<std::pair<std::string, std::optional<int64_t>>>>;
  ASSERT_AND_ASSIGN(
      auto src_map,
      BuildTimestampMapArray(
          src_map_type,
          std::vector<MapRow>{
              std::vector<std::pair<std::string, std::optional<int64_t>>>{{"a", 1000}, {"b", -1000}},
              std::vector<std::pair<std::string, std::optional<int64_t>>>{},
              std::nullopt,
              std::vector<std::pair<std::string, std::optional<int64_t>>>{{"c", std::nullopt}, {"d", 42000}},
          }));
  ASSERT_AND_ASSIGN(
      auto expected_map,
      BuildTimestampMapArray(
          dst_map_type, std::vector<MapRow>{
                            std::vector<std::pair<std::string, std::optional<int64_t>>>{{"a", 1}, {"b", -1}},
                            std::vector<std::pair<std::string, std::optional<int64_t>>>{},
                            std::nullopt,
                            std::vector<std::pair<std::string, std::optional<int64_t>>>{{"c", std::nullopt}, {"d", 42}},
                        }));
  ASSERT_AND_ASSIGN(auto aligned_map, AlignArrayToType(src_map->Slice(1, 3), dst_map_type));
  ASSERT_STATUS_OK(aligned_map->ValidateFull());
  EXPECT_TRUE(aligned_map->type()->Equals(*dst_map_type));
  EXPECT_TRUE(aligned_map->Equals(expected_map->Slice(1, 3)));
}

TEST(ArrowUtilTest, AlignArrayToTypeExtensionDictionaryAndChunked) {
  auto ms_type = arrow::timestamp(arrow::TimeUnit::MILLI);
  auto sec_type = arrow::timestamp(arrow::TimeUnit::SECOND);

  // ExtensionType aligned from raw storage array (simulates Parquet without ARROW:schema)
  auto ext_type = std::make_shared<TestTimestampExtType>(sec_type);
  ASSERT_AND_ASSIGN(auto raw_ms, BuildTimestampArray(ms_type, {1000, -2000, std::nullopt}));
  ASSERT_AND_ASSIGN(auto expected_sec, BuildTimestampArray(sec_type, {1, -2, std::nullopt}));
  ASSERT_AND_ASSIGN(auto aligned_ext, AlignArrayToType(raw_ms, ext_type));
  ASSERT_STATUS_OK(aligned_ext->ValidateFull());
  EXPECT_TRUE(aligned_ext->type()->Equals(*ext_type));
  auto ext_arr = std::static_pointer_cast<arrow::ExtensionArray>(aligned_ext);
  EXPECT_TRUE(ext_arr->storage()->Equals(expected_sec));

  // DictionaryType
  auto src_dict_type = arrow::dictionary(arrow::int32(), ms_type);
  auto dst_dict_type = arrow::dictionary(arrow::int32(), sec_type);
  ASSERT_AND_ASSIGN(auto dict_indices, BuildInt32NullableArray({0, 1, std::nullopt, 0}));
  ASSERT_AND_ASSIGN(auto src_dict_values, BuildTimestampArray(ms_type, {1000, -3000}));
  ASSERT_AND_ASSIGN(auto dst_dict_values, BuildTimestampArray(sec_type, {1, -3}));
  ASSERT_AND_ASSIGN(auto src_dict, arrow::DictionaryArray::FromArrays(src_dict_type, dict_indices, src_dict_values));
  ASSERT_AND_ASSIGN(auto expected_dict,
                    arrow::DictionaryArray::FromArrays(dst_dict_type, dict_indices, dst_dict_values));
  ASSERT_AND_ASSIGN(auto aligned_dict, AlignArrayToType(src_dict, dst_dict_type));
  ASSERT_STATUS_OK(aligned_dict->ValidateFull());
  EXPECT_TRUE(aligned_dict->type()->Equals(*dst_dict_type));
  EXPECT_TRUE(aligned_dict->Equals(expected_dict));

  // Multi-chunk and empty ChunkedArray
  ASSERT_AND_ASSIGN(auto chunk0, BuildTimestampArray(ms_type, {1000, -1000}));
  ASSERT_AND_ASSIGN(auto chunk1, BuildTimestampArray(ms_type, {0, std::nullopt}));
  ASSERT_AND_ASSIGN(auto expected_chunk0, BuildTimestampArray(sec_type, {1, -1}));
  ASSERT_AND_ASSIGN(auto expected_chunk1, BuildTimestampArray(sec_type, {0, std::nullopt}));
  auto chunked = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{chunk0, chunk1}, ms_type);
  ASSERT_AND_ASSIGN(auto aligned_chunked, AlignChunkedArrayToType(chunked, sec_type));
  ASSERT_STATUS_OK(aligned_chunked->ValidateFull());
  EXPECT_TRUE(aligned_chunked->type()->Equals(*sec_type));
  EXPECT_EQ(aligned_chunked->num_chunks(), 2);
  EXPECT_TRUE(aligned_chunked->chunk(0)->Equals(expected_chunk0));
  EXPECT_TRUE(aligned_chunked->chunk(1)->Equals(expected_chunk1));

  auto empty_chunked = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{}, ms_type);
  ASSERT_AND_ASSIGN(auto aligned_empty, AlignChunkedArrayToType(empty_chunked, sec_type));
  EXPECT_TRUE(aligned_empty->type()->Equals(*sec_type));
  EXPECT_EQ(aligned_empty->num_chunks(), 0);
}

}  // namespace milvus_storage::test
