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

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/json_simple.h>
#include <arrow/ipc/writer.h>
#include <arrow/util/base64.h>
#include <arrow/util/key_value_metadata.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <parquet/properties.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/format/parquet/file_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/packed/reader.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

using arrow::ipc::internal::json::ArrayFromJSON;

template <typename BuilderT>
arrow::Result<std::shared_ptr<arrow::Array>> MakeFixedSizeList(
    int32_t list_size,
    const std::vector<std::optional<std::vector<std::optional<typename BuilderT::value_type>>>>& rows,
    std::shared_ptr<arrow::DataType> value_type,
    bool item_nullable = true) {
  auto val_b = std::make_shared<BuilderT>();
  auto type = arrow::fixed_size_list(arrow::field("item", std::move(value_type), item_nullable), list_size);
  arrow::FixedSizeListBuilder builder(arrow::default_memory_pool(), val_b, type);
  for (const auto& row : rows) {
    if (!row) {
      ARROW_RETURN_NOT_OK(builder.AppendNull());
      continue;
    }
    ARROW_RETURN_NOT_OK(builder.Append());
    for (const auto& elem : *row) {
      ARROW_RETURN_NOT_OK(elem ? val_b->Append(*elem) : val_b->AppendNull());
    }
  }
  return builder.Finish();
}

// Convert FixedSizeList recursively to variable-size List (zero-length null slots) so Arrow 17.0.0's
// Parquet writer can emit canonical 3-level Parquet LIST data while ARROW:schema keeps FixedSizeList.
std::shared_ptr<arrow::DataType> ConvertTypeToVarList(const std::shared_ptr<arrow::DataType>& type) {
  if (type->id() == arrow::Type::FIXED_SIZE_LIST || type->id() == arrow::Type::LIST) {
    const auto& base = static_cast<const arrow::BaseListType&>(*type);
    return arrow::list(base.value_field()->WithType(ConvertTypeToVarList(base.value_type())));
  }
  return type;
}

arrow::Result<std::shared_ptr<arrow::Array>> ConvertArrayToVarList(const std::shared_ptr<arrow::Array>& array) {
  const bool is_fsl = array->type_id() == arrow::Type::FIXED_SIZE_LIST;
  if (!is_fsl && array->type_id() != arrow::Type::LIST) {
    return array;
  }
  auto target_type = ConvertTypeToVarList(array->type());
  auto child_type = static_cast<const arrow::ListType&>(*target_type).value_type();

  arrow::Int32Builder offsets_b;
  arrow::TypedBufferBuilder<bool> valid_b;
  std::vector<std::shared_ptr<arrow::Array>> slices;
  int32_t offset = 0;
  ARROW_RETURN_NOT_OK(offsets_b.Append(0));
  for (int64_t i = 0; i < array->length(); ++i) {
    ARROW_RETURN_NOT_OK(valid_b.Append(!array->IsNull(i)));
    if (!array->IsNull(i)) {
      auto s = is_fsl ? static_cast<const arrow::FixedSizeListArray&>(*array).value_slice(i)
                      : static_cast<const arrow::ListArray&>(*array).value_slice(i);
      if (s->length() > 0) {
        ARROW_ASSIGN_OR_RAISE(auto conv, ConvertArrayToVarList(s));
        offset += static_cast<int32_t>(conv->length());
        slices.push_back(std::move(conv));
      }
    }
    ARROW_RETURN_NOT_OK(offsets_b.Append(offset));
  }
  ARROW_ASSIGN_OR_RAISE(auto values, slices.empty() ? arrow::MakeEmptyArray(child_type) : arrow::Concatenate(slices));
  ARROW_ASSIGN_OR_RAISE(auto offsets, offsets_b.Finish());
  std::shared_ptr<arrow::Buffer> bitmap;
  if (array->null_count() > 0) {
    ARROW_ASSIGN_OR_RAISE(bitmap, valid_b.Finish());
  }
  ARROW_ASSIGN_OR_RAISE(auto list_arr, arrow::ListArray::FromArrays(*offsets, *values, arrow::default_memory_pool(),
                                                                    bitmap, array->null_count()));
  auto data = list_arr->data()->Copy();
  data->type = std::move(target_type);
  return arrow::MakeArray(std::move(data));
}

arrow::Status WriteParquetWithCustomSchema(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                           const std::string& path,
                                           const std::shared_ptr<arrow::Table>& write_table,
                                           const std::shared_ptr<arrow::Schema>& target_schema,
                                           int64_t chunk_size) {
  ARROW_ASSIGN_OR_RAISE(auto serialized, arrow::ipc::SerializeSchema(*target_schema, arrow::default_memory_pool()));
  auto kv = target_schema->metadata() ? target_schema->metadata()->Copy() : arrow::key_value_metadata({}, {});
  kv->Append("ARROW:schema", arrow::util::base64_encode(serialized->ToString()));
  ARROW_ASSIGN_OR_RAISE(auto sink, fs->OpenOutputStream(path));
  ARROW_ASSIGN_OR_RAISE(auto writer,
                        ::parquet::arrow::FileWriter::Open(*write_table->schema(), arrow::default_memory_pool(), sink,
                                                           ::parquet::WriterProperties::Builder().build(),
                                                           ::parquet::ArrowWriterProperties::Builder().build()));
  ARROW_RETURN_NOT_OK(writer->WriteTable(*write_table, chunk_size));
  ARROW_RETURN_NOT_OK(writer->AddKeyValueMetadata(kv));
  ARROW_RETURN_NOT_OK(writer->Close());
  return sink->Close();
}

arrow::Status WriteParquet(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                           const std::string& path,
                           const std::shared_ptr<arrow::Table>& table,
                           int64_t chunk_size,
                           bool canonical_fsl) {
  if (!canonical_fsl) {
    ARROW_ASSIGN_OR_RAISE(auto sink, fs->OpenOutputStream(path));
    ARROW_RETURN_NOT_OK(::parquet::arrow::WriteTable(
        *table, arrow::default_memory_pool(), sink, chunk_size, ::parquet::WriterProperties::Builder().build(),
        ::parquet::ArrowWriterProperties::Builder().store_schema()->build()));
    return sink->Close();
  }
  ARROW_ASSIGN_OR_RAISE(auto combined, table->CombineChunks(arrow::default_memory_pool()));
  arrow::FieldVector fields;
  arrow::ArrayVector arrays;
  for (int i = 0; i < combined->num_columns(); ++i) {
    fields.push_back(
        combined->schema()->field(i)->WithType(ConvertTypeToVarList(combined->schema()->field(i)->type())));
    ARROW_ASSIGN_OR_RAISE(auto arr, combined->num_rows() == 0 ? arrow::MakeEmptyArray(fields.back()->type())
                                                              : ConvertArrayToVarList(combined->column(i)->chunk(0)));
    arrays.push_back(std::move(arr));
  }
  return WriteParquetWithCustomSchema(fs, path, arrow::Table::Make(arrow::schema(fields), arrays), combined->schema(),
                                      chunk_size);
}

void AssertTablesEqualValues(const std::shared_ptr<arrow::Table>& actual_in,
                             const std::shared_ptr<arrow::Table>& expected_in,
                             const std::string& ctx) {
  ASSERT_NE(actual_in, nullptr) << ctx;
  ASSERT_AND_ASSIGN(auto actual, actual_in->CombineChunks(arrow::default_memory_pool()));
  ASSERT_AND_ASSIGN(auto expected, expected_in->CombineChunks(arrow::default_memory_pool()));
  ASSERT_EQ(actual->num_columns(), expected->num_columns()) << ctx;
  ASSERT_EQ(actual->num_rows(), expected->num_rows()) << ctx;
  for (int i = 0; i < expected->num_columns(); ++i) {
    ASSERT_TRUE(actual->schema()->field(i)->type()->Equals(*expected->schema()->field(i)->type())) << ctx;
    if (expected->num_rows() == 0) {
      ASSERT_EQ(actual->column(i)->length(), 0) << ctx;
      continue;
    }
    const auto& act = actual->column(i)->chunk(0);
    const auto& exp = expected->column(i)->chunk(0);
    ASSERT_STATUS_OK(act->ValidateFull());
    ASSERT_EQ(act->null_count(), exp->null_count()) << ctx;
    ASSERT_TRUE(act->Equals(*exp)) << ctx << "\nexpected:\n" << exp->ToString() << "\nactual:\n" << act->ToString();
  }
}

class NullableFixedSizeListParquetTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<api::Properties>(properties_)));
    base_path_ = GetTestBasePath("nullable_fsl_parquet_test");
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));
  }
  void TearDown() override { ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_)); }
  std::string FilePath(const std::string& name) const { return base_path_ + "/" + name; }

  void VerifyArrowRoundTrip(const std::string& name,
                            const std::shared_ptr<arrow::Table>& expected,
                            bool canonical_fsl,
                            int64_t small_batch_size = 2) {
    auto path = FilePath(name);
    ASSERT_STATUS_OK(WriteParquet(fs_, path, expected, std::max<int64_t>(expected->num_rows(), 1), canonical_fsl));
    ASSERT_AND_ASSIGN(auto reader, MakeArrowFileReader(*fs_, path, ::parquet::default_reader_properties(),
                                                       ::parquet::default_arrow_reader_properties()));
    std::shared_ptr<arrow::Table> actual;
    ASSERT_STATUS_OK(reader->ReadTable(&actual));
    ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(actual, expected, "ReadTable(" + name + ")"));
    if (expected->num_rows() == 0) {
      return;
    }
    auto props = ::parquet::default_arrow_reader_properties();
    props.set_batch_size(small_batch_size);
    ASSERT_AND_ASSIGN(auto batch_fr, MakeArrowFileReader(*fs_, path, ::parquet::default_reader_properties(), props));
    std::vector<int> rgs(batch_fr->num_row_groups());
    for (int i = 0; i < batch_fr->num_row_groups(); ++i) {
      rgs[i] = i;
    }
    std::shared_ptr<arrow::RecordBatchReader> batch_reader;
    ASSERT_STATUS_OK(batch_fr->GetRecordBatchReader(rgs, &batch_reader));
    ASSERT_AND_ASSIGN(auto batches, batch_reader->ToRecordBatches());
    ASSERT_AND_ASSIGN(auto batch_tbl, arrow::Table::FromRecordBatches(batch_reader->schema(), batches));
    ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(batch_tbl, expected, "RecordBatchReader(" + name + ")"));
  }

  void VerifyColRoundTrip(const std::string& name,
                          const std::shared_ptr<arrow::Array>& arr,
                          bool nullable,
                          bool canonical_fsl,
                          int64_t small_batch_size = 2) {
    auto tbl = arrow::Table::Make(arrow::schema({arrow::field("c", arr->type(), nullable)}), {arr});
    ASSERT_NO_FATAL_FAILURE(VerifyArrowRoundTrip(name, tbl, canonical_fsl, small_batch_size));
  }

  api::Properties properties_;
  ArrowFileSystemPtr fs_;
  std::string base_path_;
};

TEST_F(NullableFixedSizeListParquetTest, CoreNullPatternsAndMultiWordBitmap) {
  // 1) Non-null baseline (native Arrow writer)
  auto fsl_i32_nn = arrow::fixed_size_list(arrow::field("item", arrow::int32(), false), 3);
  ASSERT_AND_ASSIGN(auto nn_arr, ArrayFromJSON(fsl_i32_nn, "[[1, 2, 3], [4, 5, 6], [7, 8, 9]]"));
  ASSERT_NO_FATAL_FAILURE(VerifyColRoundTrip("non_null.parquet", nn_arr, false, false));

  // 2) All-null fast path (native Arrow writer)
  auto fsl_i32 = arrow::fixed_size_list(arrow::field("item", arrow::int32(), true), 3);
  auto fsl_f32 = arrow::fixed_size_list(arrow::field("item", arrow::float32(), false), 4);
  ASSERT_AND_ASSIGN(auto ni_arr, ArrayFromJSON(fsl_i32, "[null, null, null]"));
  ASSERT_AND_ASSIGN(auto nf_arr, ArrayFromJSON(fsl_f32, "[null, null, null]"));
  ASSERT_NO_FATAL_FAILURE(VerifyArrowRoundTrip(
      "all_null.parquet",
      arrow::Table::Make(arrow::schema({arrow::field("i", fsl_i32, true), arrow::field("f", fsl_f32, true)}),
                         {ni_arr, nf_arr}),
      false));

  // 3) 261-row (= 4*64 + 5) multi-word bitmap: >64-bit contiguous null/valid runs, alternating runs,
  // 64-bit word boundaries (63/64, 127/128, 191/192, 255/256), non-aligned tail, and nullable leaves.
  std::vector<std::optional<std::vector<std::optional<int32_t>>>> rows(261);
  for (int64_t r = 0; r < 261; ++r) {
    bool is_null = (r >= 63 && r <= 130) || (r >= 201 && r <= 220 && (r % 2 == 1)) || (r >= 221 && r <= 254) ||
                   r == 256 || r == 259;
    if (!is_null) {
      int32_t b = static_cast<int32_t>(r * 3);
      rows[r] =
          std::vector<std::optional<int32_t>>{b, (r % 7 == 0) ? std::nullopt : std::optional<int32_t>(b + 1), b + 2};
    }
  }
  ASSERT_AND_ASSIGN(auto mw_arr, MakeFixedSizeList<arrow::Int32Builder>(3, rows, arrow::int32(), true));
  ASSERT_NO_FATAL_FAILURE(VerifyColRoundTrip("multi_word.parquet", mw_arr, true, true, /*small_batch_size=*/67));
}

TEST_F(NullableFixedSizeListParquetTest, NestedAndListOfFixedSizeList) {
  auto inner2 = arrow::fixed_size_list(arrow::field("leaf", arrow::int32(), true), 2);
  auto nested_type = arrow::fixed_size_list(arrow::field("inner", inner2, true), 2);
  ASSERT_AND_ASSIGN(
      auto nested_arr,
      ArrayFromJSON(nested_type, "[null, [[1, 2], null], [null, [3, null]], [[4, 5], [6, 7]], null, [null, null]]"));
  ASSERT_NO_FATAL_FAILURE(VerifyColRoundTrip("nested.parquet", nested_arr, true, true));

  auto fsl3 = arrow::fixed_size_list(arrow::field("leaf", arrow::int32(), true), 3);
  auto list_fsl_type = arrow::list(arrow::field("elem", fsl3, true));
  ASSERT_AND_ASSIGN(
      auto list_arr,
      ArrayFromJSON(list_fsl_type,
                    "[null, [], [null, [1, 2, 3], null], [null, null], [[4, null, 6], [7, 8, 9]], null]"));
  ASSERT_NO_FATAL_FAILURE(VerifyColRoundTrip("list_fsl.parquet", list_arr, true, true));
}

TEST_F(NullableFixedSizeListParquetTest, EmptyBatchAndZeroListSize) {
  auto fsl3 = arrow::fixed_size_list(arrow::field("item", arrow::int32(), true), 3);
  ASSERT_AND_ASSIGN(auto empty_arr, ArrayFromJSON(fsl3, "[]"));
  ASSERT_NO_FATAL_FAILURE(VerifyColRoundTrip("empty.parquet", empty_arr, true, false));

  auto fsl0 = arrow::fixed_size_list(arrow::field("item", arrow::int32(), true), 0);
  ASSERT_AND_ASSIGN(auto zero_arr, ArrayFromJSON(fsl0, "[null, [], [], null, []]"));
  ASSERT_NO_FATAL_FAILURE(VerifyColRoundTrip("zero.parquet", zero_arr, true, true));
}

TEST_F(NullableFixedSizeListParquetTest, InvalidListLengthRejected) {
  auto list_type = arrow::list(arrow::field("item", arrow::int32(), true));
  ASSERT_AND_ASSIGN(auto bad_list, ArrayFromJSON(list_type, "[null, [1, 2]]"));  // valid list length 2 != 3
  auto path = FilePath("invalid_len.parquet");
  ASSERT_STATUS_OK(WriteParquetWithCustomSchema(
      fs_, path, arrow::Table::Make(arrow::schema({arrow::field("fsl", list_type, true)}), {bad_list}),
      arrow::schema({arrow::field("fsl", arrow::fixed_size_list(arrow::field("item", arrow::int32(), true), 3), true)}),
      2));
  ASSERT_AND_ASSIGN(auto reader, MakeArrowFileReader(*fs_, path, ::parquet::default_reader_properties(),
                                                     ::parquet::default_arrow_reader_properties()));
  std::shared_ptr<arrow::Table> actual;
  auto status = reader->ReadTable(&actual);
  ASSERT_TRUE(status.IsInvalid()) << status.ToString();
  EXPECT_NE(status.message().find("Expected all lists to be of size=3"), std::string::npos) << status.ToString();
}

TEST_F(NullableFixedSizeListParquetTest, MilvusReadersEndToEnd) {
  // 3 row groups of 5 rows each: RG0 mixed alternating nulls, RG1 all-null, RG2 contiguous valid + trailing null.
  constexpr int32_t kDim = 8;
  const std::vector<bool> null_mask = {true, false, true,  false, false, true,  true, true,
                                       true, true,  false, false, true,  false, true};
  arrow::Int64Builder id_b;
  std::vector<std::optional<std::vector<std::optional<float>>>> vec_rows(null_mask.size());
  for (int64_t r = 0; r < static_cast<int64_t>(null_mask.size()); ++r) {
    ASSERT_STATUS_OK(id_b.Append(1000 + r));
    if (!null_mask[r]) {
      vec_rows[r] = std::vector<std::optional<float>>(kDim);
      for (int32_t d = 0; d < kDim; ++d) {
        (*vec_rows[r])[d] = static_cast<float>(r * kDim + d) * 0.25f - 1.5f;
      }
    }
  }
  ASSERT_AND_ASSIGN(auto id_arr, id_b.Finish());
  ASSERT_AND_ASSIGN(auto vec_arr, MakeFixedSizeList<arrow::FloatBuilder>(kDim, vec_rows, arrow::float32(), false));

  RowGroupMetadataVector rg_meta;
  for (size_t rg = 0; rg < 3; ++rg) {
    rg_meta.Add(RowGroupMetadata(1024, 5, rg * 5));
  }
  auto kv = arrow::key_value_metadata({ROW_GROUP_META_KEY, STORAGE_VERSION_KEY, GROUP_FIELD_ID_LIST_META_KEY},
                                      {rg_meta.Serialize(), "test", GroupFieldIDList({{100, 101}}).Serialize()});
  auto schema = arrow::schema(
      {arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
       arrow::field("embedding", vec_arr->type(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"}))},
      kv);
  auto expected = arrow::Table::Make(schema, {id_arr, vec_arr});
  auto path = FilePath("milvus_e2e.parquet");
  ASSERT_STATUS_OK(WriteParquet(fs_, path, expected, /*chunk_size=*/5, true));

  auto verify_take = [&](const std::shared_ptr<arrow::Table>& tbl, const std::vector<int64_t>& idx, const char* tag) {
    ASSERT_AND_ASSIGN(auto combined, tbl->CombineChunks(arrow::default_memory_pool()));
    auto act_ids = std::static_pointer_cast<arrow::Int64Array>(combined->column(0)->chunk(0));
    auto act_vecs = std::static_pointer_cast<arrow::FixedSizeListArray>(combined->column(1)->chunk(0));
    auto exp_vecs = std::static_pointer_cast<arrow::FixedSizeListArray>(vec_arr);
    ASSERT_STATUS_OK(act_vecs->ValidateFull());
    ASSERT_EQ(act_vecs->length(), static_cast<int64_t>(idx.size())) << tag;
    for (size_t i = 0; i < idx.size(); ++i) {
      int64_t row = idx[i];
      ASSERT_EQ(act_ids->Value(static_cast<int64_t>(i)), 1000 + row) << tag;
      ASSERT_EQ(act_vecs->IsNull(static_cast<int64_t>(i)), exp_vecs->IsNull(row)) << tag;
      if (!exp_vecs->IsNull(row)) {
        ASSERT_TRUE(act_vecs->value_slice(static_cast<int64_t>(i))->Equals(*exp_vecs->value_slice(row))) << tag;
      }
    }
  };
  auto read_range_tbl =
      [](const std::shared_ptr<arrow::RecordBatchReader>& rdr) -> arrow::Result<std::shared_ptr<arrow::Table>> {
    ARROW_ASSIGN_OR_RAISE(auto batches, rdr->ToRecordBatches());
    return arrow::Table::FromRecordBatches(rdr->schema(), batches);
  };

  // V3 ParquetFormatReader: sync (get_chunks, cross-RG read_with_range, cross-RG take) + async
  auto props = std::make_shared<const api::Properties>(properties_);
  auto v3 = std::make_shared<parquet::ParquetFormatReader>(fs_, path, props, std::vector<std::string>{}, nullptr);
  ASSERT_STATUS_OK(v3->open());
  ASSERT_AND_ASSIGN(auto chunk_metadatas, v3->get_chunk_metadatas());
  ASSERT_EQ(chunk_metadatas.size(), 3);

  ASSERT_AND_ASSIGN(auto chunks, v3->get_chunks({0, 1, 2}));
  ASSERT_FALSE(chunks.empty());
  ASSERT_AND_ASSIGN(auto chunks_tbl, arrow::Table::FromRecordBatches(chunks));
  ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(chunks_tbl, expected, "V3::get_chunks"));

  ASSERT_AND_ASSIGN(auto rng_rdr, v3->read_with_range(2, 13));
  ASSERT_AND_ASSIGN(auto rng_tbl, read_range_tbl(rng_rdr));
  ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(rng_tbl, expected->Slice(2, 11), "V3::read_with_range"));

  const std::vector<int64_t> take_idx = {0, 1, 4, 5, 8, 10, 12, 13, 14};
  ASSERT_AND_ASSIGN(auto take_tbl, v3->take(take_idx));
  ASSERT_NO_FATAL_FAILURE(verify_take(take_tbl, take_idx, "V3::take"));

  folly::CPUThreadPoolExecutor executor(2);
  ASSERT_AND_ASSIGN(auto arng_rdr, v3->read_with_range_async(2, 13).via(&executor).get());
  ASSERT_AND_ASSIGN(auto arng_tbl, read_range_tbl(arng_rdr));
  ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(arng_tbl, expected->Slice(2, 11), "V3::read_with_range_async"));

  ASSERT_AND_ASSIGN(auto atake_tbl, v3->take_async(take_idx).via(&executor).get());
  ASSERT_NO_FATAL_FAILURE(verify_take(atake_tbl, take_idx, "V3::take_async"));

  // V2 FileRowGroupReader + PackedRecordBatchReader
  ASSERT_AND_ASSIGN(auto fr, FileRowGroupReader::Make(fs_, path, nullptr, 16 * 1024 * 1024));
  ASSERT_STATUS_OK(fr->SetRowGroupOffsetAndCount(0, 3));
  std::vector<std::shared_ptr<arrow::Table>> rg_tables(3);
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_STATUS_OK(fr->ReadNextRowGroup(&rg_tables[i]));
  }
  ASSERT_STATUS_OK(fr->Close());
  ASSERT_AND_ASSIGN(auto v2_tbl, arrow::ConcatenateTables(rg_tables));
  ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(v2_tbl, expected, "V2::FileRowGroupReader"));

  std::vector<std::string> paths = {path};
  PackedRecordBatchReader pr(fs_, paths, schema, 16 * 1024 * 1024);
  ASSERT_AND_ASSIGN(auto packed_tbl, pr.ToTable());
  ASSERT_STATUS_OK(pr.Close());
  ASSERT_NO_FATAL_FAILURE(AssertTablesEqualValues(packed_tbl, expected, "V2::PackedRecordBatchReader"));
}

}  // namespace
}  // namespace milvus_storage::test
