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

#include <gtest/gtest.h>

#include <memory>
#include <chrono>
#include <filesystem>

#include <arrow/type.h>
#include <arrow/type_fwd.h>
#include <arrow/table.h>
#include <arrow/api.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/filesystem/localfs.h>
#include <parquet/arrow/writer.h>
#include <optional>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/packed/reader.h"
#include "milvus-storage/packed/writer.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/common/config.h"
#include "test_env.h"

namespace milvus_storage {

class PackedRecordBatchReaderTest : public ::testing::Test {
  protected:
  void SetUp() override {}
};

TEST_F(PackedRecordBatchReaderTest, RowOffsetMinHeapTest) {
  RowOffsetMinHeap minHeap;

  minHeap.emplace(1, 30);
  minHeap.emplace(2, 20);
  minHeap.emplace(3, 40);
  minHeap.emplace(4, 10);

  EXPECT_EQ(minHeap.top().second, 10);
  minHeap.pop();
  EXPECT_EQ(minHeap.top().second, 20);
  minHeap.pop();
  EXPECT_EQ(minHeap.top().second, 30);
  minHeap.pop();
  EXPECT_EQ(minHeap.top().second, 40);
}

struct ProjectionRefillCase {
  const char* name;
  std::vector<int> selected_groups;
  int64_t buffer_size;
  bool reverse_path_names;
  int expected_batches;
};

class PackedProjectionRefillTest : public ::testing::TestWithParam<ProjectionRefillCase> {
  protected:
  void SetUp() override {
    fs_ = std::make_shared<arrow::fs::LocalFileSystem>();
    path_ = (std::filesystem::temp_directory_path() /
             ("packed-projection-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                .string();
    ASSERT_STATUS_OK(fs_->CreateDir(path_));
  }

  void TearDown() override { ASSERT_STATUS_OK(fs_->DeleteDir(path_)); }

  std::shared_ptr<arrow::fs::LocalFileSystem> fs_;
  std::string path_;
};

TEST_P(PackedProjectionRefillTest, PreservesValuesAcrossRefills) {
  constexpr int64_t rows = 8;
  const auto& config = GetParam();
  std::vector<std::string> paths;
  std::vector<std::shared_ptr<arrow::Field>> fields;
  GroupFieldIDList groups;
  for (int group = 0; group < 4; ++group) {
    const auto field_id = 100 + group;
    groups.AddFieldIDList(FieldIDList({field_id}));
    fields.push_back(arrow::field("field_" + std::to_string(group), arrow::int64(), false,
                                  arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {std::to_string(field_id)})));
    paths.push_back(path_ + "/" + std::to_string(config.reverse_path_names ? 3 - group : group) + ".parquet");
  }

  // The first three groups hold all eight rows in one chunk. The last group
  // has four two-row groups, so its refills must preserve other groups' offsets.
  for (int group = 0; group < 4; ++group) {
    arrow::Int64Builder builder;
    for (int64_t row = 0; row < rows; ++row) {
      ASSERT_STATUS_OK(builder.Append(group * 100 + row));
    }
    ASSERT_AND_ASSIGN(auto values, builder.Finish());
    auto schema = arrow::schema({fields[group]});
    auto table = arrow::Table::Make(schema, {values});
    const int64_t row_group_rows = group == 3 ? 2 : rows;
    RowGroupMetadataVector row_groups;
    for (int64_t offset = 0; offset < rows; offset += row_group_rows) {
      row_groups.Add(RowGroupMetadata(row_group_rows * sizeof(int64_t), row_group_rows, offset));
    }
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(paths[group]));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink,
                                                                      ::parquet::default_writer_properties(),
                                                                      ::parquet::default_arrow_writer_properties()));
    ASSERT_STATUS_OK(writer->WriteTable(*table, row_group_rows));
    ASSERT_STATUS_OK(writer->AddKeyValueMetadata(
        arrow::key_value_metadata({GROUP_FIELD_ID_LIST_META_KEY, ROW_GROUP_META_KEY, STORAGE_VERSION_KEY},
                                  {groups.Serialize(), row_groups.Serialize(), "1.0.0"})));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }

  std::vector<std::shared_ptr<arrow::Field>> selected_fields;
  for (auto group : config.selected_groups) {
    selected_fields.push_back(fields[group]);
  }
  auto arrow_props = ::parquet::default_arrow_reader_properties();
  arrow_props.set_batch_size(rows);
  ASSERT_AND_ASSIGN(auto reader,
                    PackedRecordBatchReader::Make(fs_, paths, arrow::schema(selected_fields), config.buffer_size,
                                                  ::parquet::default_reader_properties(), arrow_props));
  int64_t offset = 0;
  int batches = 0;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_STATUS_OK(reader->ReadNext(&batch));
    if (!batch) {
      break;
    }
    ASSERT_GT(batch->num_rows(), 0);
    ASSERT_LE(offset + batch->num_rows(), rows);
    ASSERT_EQ(batch->num_columns(), config.selected_groups.size());
    for (int column = 0; column < batch->num_columns(); ++column) {
      auto values = std::static_pointer_cast<arrow::Int64Array>(batch->column(column));
      for (int64_t row = 0; row < batch->num_rows(); ++row) {
        EXPECT_EQ(values->Value(row), config.selected_groups[column] * 100 + offset + row)
            << "group=" << config.selected_groups[column] << " row=" << offset + row;
      }
    }
    offset += batch->num_rows();
    ++batches;
  }
  EXPECT_EQ(offset, rows);
  if (config.expected_batches > 0) {
    EXPECT_EQ(batches, config.expected_batches);
  }
  ASSERT_STATUS_OK(reader->Close());
}

TEST_F(PackedRecordBatchReaderTest, CoercedTemporalTypesRoundTrip) {
  auto fs = std::make_shared<arrow::fs::LocalFileSystem>();
  auto dir = (std::filesystem::temp_directory_path() /
              ("packed-temporal-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                 .string();
  ASSERT_STATUS_OK(fs->CreateDir(dir));

  auto ts_s_type = arrow::timestamp(arrow::TimeUnit::SECOND);
  auto ts_s_utc_type = arrow::timestamp(arrow::TimeUnit::SECOND, "UTC");
  auto time32_s_type = arrow::time32(arrow::TimeUnit::SECOND);
  auto date64_type = arrow::date64();
  auto ts_list_type = arrow::list(ts_s_type);
  auto ts_struct_type = arrow::struct_({arrow::field("ts", ts_s_type, true)});
  auto ts_map_type = arrow::map(arrow::utf8(), ts_s_type);

  auto schema = arrow::schema({
      arrow::field("ts_s", ts_s_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"1"})),
      arrow::field("ts_s_utc", ts_s_utc_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"2"})),
      arrow::field("time32_s", time32_s_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"3"})),
      arrow::field("date64", date64_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"4"})),
      arrow::field("ts_list", ts_list_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"5"})),
      arrow::field("ts_struct", ts_struct_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"6"})),
      arrow::field("ts_map", ts_map_type, true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"7"})),
  });

  auto make_ts = [&](const std::shared_ptr<arrow::DataType>& type, const std::vector<std::optional<int64_t>>& vals) {
    arrow::TimestampBuilder b(type, arrow::default_memory_pool());
    for (const auto& v : vals) {
      EXPECT_TRUE((v.has_value() ? b.Append(*v) : b.AppendNull()).ok());
    }
    return b.Finish().ValueOrDie();
  };
  auto ts_s_arr = make_ts(ts_s_type, {1, -1, 0, std::nullopt});
  auto ts_s_utc_arr = make_ts(ts_s_utc_type, {1, -1, 0, std::nullopt});
  auto time32_s_arr = [&]() {
    arrow::Time32Builder b(time32_s_type, arrow::default_memory_pool());
    for (const auto& v : std::vector<std::optional<int32_t>>{1, 3661, 0, std::nullopt}) {
      EXPECT_TRUE((v.has_value() ? b.Append(*v) : b.AppendNull()).ok());
    }
    return b.Finish().ValueOrDie();
  }();
  auto date64_arr = [&]() {
    arrow::Date64Builder b;
    for (const auto& v : std::vector<std::optional<int64_t>>{0, 86400000, -86400000, std::nullopt}) {
      EXPECT_TRUE((v.has_value() ? b.Append(*v) : b.AppendNull()).ok());
    }
    return b.Finish().ValueOrDie();
  }();
  auto ts_list_arr = [&]() {
    auto val_b = std::make_shared<arrow::TimestampBuilder>(ts_s_type, arrow::default_memory_pool());
    arrow::ListBuilder b(arrow::default_memory_pool(), val_b, ts_list_type);
    std::vector<std::optional<std::vector<std::optional<int64_t>>>> rows = {
        std::vector<std::optional<int64_t>>{1, -1},
        std::vector<std::optional<int64_t>>{},
        std::nullopt,
        std::vector<std::optional<int64_t>>{42},
    };
    for (const auto& row : rows) {
      if (!row.has_value()) {
        EXPECT_TRUE(b.AppendNull().ok());
        continue;
      }
      EXPECT_TRUE(b.Append().ok());
      for (const auto& elem : *row) {
        EXPECT_TRUE((elem.has_value() ? val_b->Append(*elem) : val_b->AppendNull()).ok());
      }
    }
    return b.Finish().ValueOrDie();
  }();
  auto ts_struct_arr = [&]() {
    auto child = make_ts(ts_s_type, {1, -1, std::nullopt, std::nullopt});
    arrow::BooleanBuilder vb;
    EXPECT_TRUE(vb.AppendValues(std::vector<uint8_t>{1, 1, 0, 1}).ok());
    auto valid = vb.Finish().ValueOrDie();
    return std::static_pointer_cast<arrow::Array>(std::make_shared<arrow::StructArray>(
        ts_struct_type, 4, arrow::ArrayVector{child}, valid->data()->buffers[1], /*null_count=*/1));
  }();
  auto ts_map_arr = [&]() {
    auto key_b = std::make_shared<arrow::StringBuilder>();
    auto item_b = std::make_shared<arrow::TimestampBuilder>(ts_s_type, arrow::default_memory_pool());
    arrow::MapBuilder b(arrow::default_memory_pool(), key_b, item_b, ts_map_type);
    using MapRow = std::optional<std::vector<std::pair<std::string, std::optional<int64_t>>>>;
    std::vector<MapRow> rows = {
        std::vector<std::pair<std::string, std::optional<int64_t>>>{{"a", 1}},
        std::vector<std::pair<std::string, std::optional<int64_t>>>{},
        std::nullopt,
        std::vector<std::pair<std::string, std::optional<int64_t>>>{{"b", -1}},
    };
    for (const auto& row : rows) {
      if (!row.has_value()) {
        EXPECT_TRUE(b.AppendNull().ok());
        continue;
      }
      EXPECT_TRUE(b.Append().ok());
      for (const auto& [k, v] : *row) {
        EXPECT_TRUE(key_b->Append(k).ok());
        EXPECT_TRUE((v.has_value() ? item_b->Append(*v) : item_b->AppendNull()).ok());
      }
    }
    return b.Finish().ValueOrDie();
  }();

  auto expected_batch = arrow::RecordBatch::Make(
      schema, 4, {ts_s_arr, ts_s_utc_arr, time32_s_arr, date64_arr, ts_list_arr, ts_struct_arr, ts_map_arr});
  ASSERT_STATUS_OK(expected_batch->ValidateFull());

  std::vector<std::string> paths = {dir + "/group0.parquet", dir + "/group1.parquet"};
  std::vector<std::vector<int>> column_groups = {{0, 1, 2, 3}, {4, 5, 6}};
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, PackedRecordBatchWriter::Make(fs, paths, schema, config, column_groups));
  ASSERT_STATUS_OK(writer->Write(expected_batch));
  ASSERT_STATUS_OK(writer->Close());

  ASSERT_AND_ASSIGN(auto reader, PackedRecordBatchReader::Make(fs, paths, schema));
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  while (true) {
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_STATUS_OK(reader->ReadNext(&batch));
    if (!batch) {
      break;
    }
    ASSERT_STATUS_OK(batch->ValidateFull());
    EXPECT_TRUE(batch->schema()->Equals(*schema, false));
    batches.push_back(std::move(batch));
  }
  ASSERT_STATUS_OK(reader->Close());

  ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatches(schema, batches));
  ASSERT_AND_ASSIGN(auto actual_batch, table->CombineChunksToBatch());
  EXPECT_TRUE(actual_batch->Equals(*expected_batch));

  ASSERT_STATUS_OK(fs->DeleteDir(dir));
}

INSTANTIATE_TEST_SUITE_P(PackedReader,
                         PackedProjectionRefillTest,
                         ::testing::Values(ProjectionRefillCase{"OmitMiddleGroup", {0, 2, 3}, 1, false, 4},
                                           ProjectionRefillCase{"FullSchema", {0, 1, 2, 3}, 1, false, 4},
                                           ProjectionRefillCase{"OmitTrailingGroup", {0, 1, 2}, 1, false, 1},
                                           ProjectionRefillCase{"FullSchemaReorderedPaths", {0, 1, 2, 3}, 1, true, 4},
                                           ProjectionRefillCase{
                                               "OmitMiddleGroupUnlimitedBuffer", {0, 2, 3}, 0, false, 0}),
                         [](const ::testing::TestParamInfo<ProjectionRefillCase>& info) { return info.param.name; });

}  // namespace milvus_storage
