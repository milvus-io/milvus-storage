// Copyright 2025 Zilliz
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

#include <numeric>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <parquet/encryption/encryption.h>
#include <parquet/file_reader.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/format_statistics.h"
#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "test_env.h"

namespace milvus_storage::iceberg {
namespace {

using namespace milvus_storage::api;

static_assert(milvus_storage::FormatReaderWithMetadata<IcebergFormatReader>);

class IcebergFormatReaderTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));

    base_path_ = GetTestBasePath("iceberg-format-reader-test");
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));

    data_file_path_ = base_path_ + "/data.parquet";
    delete_file_path_ = base_path_ + "/pos-delete.parquet";
  }

  void TearDown() override { ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_)); }

  // Write a data file with columns: id (int64), value (string)
  void WriteDataFile(int64_t num_rows) {
    auto schema = arrow::schema({arrow::field("id", arrow::int64()), arrow::field("value", arrow::utf8())});

    arrow::Int64Builder id_builder;
    arrow::StringBuilder value_builder;
    for (int64_t i = 0; i < num_rows; ++i) {
      ASSERT_STATUS_OK(id_builder.Append(i));
      ASSERT_STATUS_OK(value_builder.Append("row_" + std::to_string(i)));
    }

    std::shared_ptr<arrow::Array> id_array, value_array;
    ASSERT_STATUS_OK(id_builder.Finish(&id_array));
    ASSERT_STATUS_OK(value_builder.Finish(&value_array));

    auto batch = arrow::RecordBatch::Make(schema, num_rows, {id_array, value_array});

    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(data_file_path_));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());

    data_num_rows_ = num_rows;
  }

  // Write a positional delete file with columns: file_path (string), pos (int64)
  void WritePositionalDeleteFile(const std::string& data_file_uri, const std::vector<int64_t>& deleted_positions) {
    auto schema = arrow::schema({arrow::field("file_path", arrow::utf8()), arrow::field("pos", arrow::int64())});

    arrow::StringBuilder path_builder;
    arrow::Int64Builder pos_builder;
    for (auto pos : deleted_positions) {
      ASSERT_STATUS_OK(path_builder.Append(data_file_uri));
      ASSERT_STATUS_OK(pos_builder.Append(pos));
    }

    std::shared_ptr<arrow::Array> path_array, pos_array;
    ASSERT_STATUS_OK(path_builder.Finish(&path_array));
    ASSERT_STATUS_OK(pos_builder.Finish(&pos_array));

    auto batch = arrow::RecordBatch::Make(schema, deleted_positions.size(), {path_array, pos_array});

    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(delete_file_path_));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }

  // Build delete metadata JSON for a positional delete file
  std::unordered_map<std::string, std::string> MakeDeleteMetadataJson(const std::string& pos_delete_path) {
    std::string json = R"([{"path":")" + pos_delete_path + R"(","file_type":"position"}])";
    return {{kPropertyMetadata, json}};
  }

  std::shared_ptr<arrow::fs::FileSystem> fs_;
  Properties properties_;
  std::string base_path_;
  std::string data_file_path_;
  std::string delete_file_path_;
  int64_t data_num_rows_ = 0;
};

// No deletes — IcebergFormatReader should return all rows
TEST_F(IcebergFormatReaderTest, NoDeletes) {
  WriteDataFile(10);

  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, {}};
  ASSERT_AND_ASSIGN(auto parquet_reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PARQUET, file,
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto parquet_rg_infos, parquet_reader->get_chunk_metadatas());
  ASSERT_FALSE(parquet_rg_infos.empty());
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                                      std::make_shared<const api::Properties>(properties_),
                                                      std::vector<std::string>{"id"}, nullptr));

  ASSERT_AND_ASSIGN(auto rg_infos, reader->get_chunk_metadatas());
  ASSERT_EQ(rg_infos.size(), parquet_rg_infos.size());
  for (size_t i = 0; i < rg_infos.size(); ++i) {
    EXPECT_EQ(rg_infos[i].start_offset, parquet_rg_infos[i].start_offset);
    EXPECT_EQ(rg_infos[i].end_offset, parquet_rg_infos[i].end_offset);
    EXPECT_EQ(rg_infos[i].memory_size, parquet_rg_infos[i].memory_size);
    ASSERT_AND_ASSIGN(auto iceberg_memory_sizes, reader->get_rg_column_memsz(i));
    ASSERT_AND_ASSIGN(auto parquet_memory_sizes, parquet_reader->get_rg_column_memsz(i));
    EXPECT_EQ(iceberg_memory_sizes, parquet_memory_sizes);
  }

  ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
  ASSERT_EQ(batch->num_rows(), data_num_rows_);
}

// Positional deletes — deleted rows should be excluded from get_chunk()
TEST_F(IcebergFormatReaderTest, PositionalDeleteGetChunk) {
  WriteDataFile(10);

  // Delete rows at positions 2, 5, 8
  std::vector<int64_t> deleted_pos = {2, 5, 8};
  WritePositionalDeleteFile(data_file_path_, deleted_pos);

  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                                      std::make_shared<const api::Properties>(properties_),
                                                      std::vector<std::string>{"id"}, nullptr));

  ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));

  // Should have 10 - 3 = 7 rows
  ASSERT_EQ(batch->num_rows(), 7);

  // Verify the remaining row IDs
  auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
  ASSERT_NE(id_array, nullptr);
  std::vector<int64_t> expected_ids = {0, 1, 3, 4, 6, 7, 9};
  ASSERT_EQ(id_array->length(), static_cast<int64_t>(expected_ids.size()));
  for (size_t i = 0; i < expected_ids.size(); ++i) {
    ASSERT_EQ(id_array->Value(i), expected_ids[i]) << "Mismatch at index " << i;
  }
}

TEST_F(IcebergFormatReaderTest, PositionalDeleteMatchesAzureAliasesWithRecordedEndpoint) {
  WriteDataFile(10);

  const auto metadata = MakeDeleteMetadataJson(delete_file_path_).at(kPropertyMetadata);
  const std::vector<uint8_t> delete_metadata(metadata.begin(), metadata.end());
  const std::vector<int64_t> expected_ids = {0, 1, 3, 4, 6, 7, 9};

  for (const auto* scheme : {"azure", "wasb", "wasbs"}) {
    SCOPED_TRACE(scheme);
    const std::string recorded_data_uri =
        std::string(scheme) + "://container@account.blob.core.windows.net/table/data.parquet";
    const std::string milvus_data_uri =
        std::string(scheme) + "://account.blob.core.windows.net/container/table/data.parquet";
    WritePositionalDeleteFile(recorded_data_uri, {2, 5, 8});

    IcebergFormatReader reader(fs_, data_file_path_, milvus_data_uri, delete_metadata,
                               std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
    ASSERT_STATUS_OK(reader.open());
    ASSERT_AND_ASSIGN(auto batch, reader.get_chunk(0));
    ASSERT_EQ(batch->num_rows(), static_cast<int64_t>(expected_ids.size()));

    auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
    ASSERT_NE(id_array, nullptr);
    for (size_t i = 0; i < expected_ids.size(); ++i) {
      EXPECT_EQ(id_array->Value(i), expected_ids[i]) << "Mismatch at index " << i;
    }
  }
}

TEST_F(IcebergFormatReaderTest, PartialDeletesScaleRowGroupMemorySizes) {
  WriteDataFile(10);

  ColumnGroupFile parquet_file{data_file_path_, 0, data_num_rows_, {}};
  ASSERT_AND_ASSIGN(auto parquet_reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PARQUET, parquet_file,
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto physical_infos, parquet_reader->get_chunk_metadatas());
  ASSERT_EQ(physical_infos.size(), 1);
  ASSERT_AND_ASSIGN(auto physical_memory_sizes, parquet_reader->get_rg_column_memsz(0));
  ASSERT_FALSE(physical_memory_sizes.empty());

  WritePositionalDeleteFile(data_file_path_, {2, 5, 8});
  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile iceberg_file{data_file_path_, 0, data_num_rows_, metadata};
  ASSERT_AND_ASSIGN(auto iceberg_reader,
                    FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, iceberg_file,
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto logical_infos, iceberg_reader->get_chunk_metadatas());
  ASSERT_EQ(logical_infos.size(), 1);

  const auto& physical = physical_infos[0];
  const auto& logical = logical_infos[0];
  const auto physical_rows = physical.end_offset - physical.start_offset;
  ASSERT_EQ(physical_rows, 10);
  const size_t logical_rows = 7;
  const auto expected_total =
      static_cast<uint64_t>(static_cast<unsigned __int128>(physical.memory_size) * logical_rows / physical_rows);
  ASSERT_AND_ASSIGN(auto expected_columns,
                    milvus_storage::DistributeMemorySizes(expected_total, physical_memory_sizes));
  ASSERT_AND_ASSIGN(auto logical_memory_sizes, iceberg_reader->get_rg_column_memsz(0));

  EXPECT_EQ(logical.start_offset, 0);
  EXPECT_EQ(logical.end_offset, logical_rows);
  EXPECT_EQ(logical.memory_size, expected_total);
  EXPECT_EQ(logical_memory_sizes, expected_columns);
  EXPECT_EQ(std::accumulate(logical_memory_sizes.begin(), logical_memory_sizes.end(), uint64_t{0}),
            logical.memory_size);
}

TEST_F(IcebergFormatReaderTest, FullDeletesZeroRowGroupMemorySizes) {
  WriteDataFile(10);

  ColumnGroupFile parquet_file{data_file_path_, 0, data_num_rows_, {}};
  ASSERT_AND_ASSIGN(auto parquet_reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PARQUET, parquet_file,
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto physical_infos, parquet_reader->get_chunk_metadatas());
  ASSERT_EQ(physical_infos.size(), 1);
  ASSERT_AND_ASSIGN(auto physical_memory_sizes, parquet_reader->get_rg_column_memsz(0));
  ASSERT_FALSE(physical_memory_sizes.empty());

  WritePositionalDeleteFile(data_file_path_, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile iceberg_file{data_file_path_, 0, 0, metadata};
  ASSERT_AND_ASSIGN(auto iceberg_reader,
                    FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, iceberg_file,
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto logical_infos, iceberg_reader->get_chunk_metadatas());
  ASSERT_EQ(logical_infos.size(), 1);

  const auto& logical = logical_infos[0];
  EXPECT_EQ(logical.start_offset, 0);
  EXPECT_EQ(logical.end_offset, 0);
  EXPECT_EQ(logical.memory_size, 0);
  ASSERT_AND_ASSIGN(auto logical_memory_sizes, iceberg_reader->get_rg_column_memsz(0));
  EXPECT_EQ(logical_memory_sizes, std::vector<uint64_t>(physical_memory_sizes.size(), uint64_t{0}));
}

// Positional deletes — take() maps logical doc IDs to physical positions.
// With 10 rows [0..9] and deletes at {2,5,8}, the post-delete view is:
//   logical 0 -> physical 0 (id=0)
//   logical 1 -> physical 1 (id=1)
//   logical 2 -> physical 3 (id=3)  [physical 2 deleted]
//   logical 3 -> physical 4 (id=4)
//   logical 4 -> physical 6 (id=6)  [physical 5 deleted]
//   logical 5 -> physical 7 (id=7)
//   logical 6 -> physical 9 (id=9)  [physical 8 deleted]
TEST_F(IcebergFormatReaderTest, PositionalDeleteTake) {
  WriteDataFile(10);

  std::vector<int64_t> deleted_pos = {2, 5, 8};
  WritePositionalDeleteFile(data_file_path_, deleted_pos);

  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                                      std::make_shared<const api::Properties>(properties_),
                                                      std::vector<std::string>{"id"}, nullptr));

  // Logical doc IDs from the index perspective
  std::vector<int64_t> take_positions = {1, 2, 4, 6};
  ASSERT_AND_ASSIGN(auto table, reader->take(take_positions));

  ASSERT_EQ(table->num_rows(), 4);

  auto id_col = std::dynamic_pointer_cast<arrow::Int64Array>(table->column(0)->chunk(0));
  ASSERT_NE(id_col, nullptr);
  // logical 1 -> physical 1 (id=1)
  ASSERT_EQ(id_col->Value(0), 1);
  // logical 2 -> physical 3 (id=3)
  ASSERT_EQ(id_col->Value(1), 3);
  // logical 4 -> physical 6 (id=6)
  ASSERT_EQ(id_col->Value(2), 6);
  // logical 6 -> physical 9 (id=9)
  ASSERT_EQ(id_col->Value(3), 9);
}

TEST_F(IcebergFormatReaderTest, CacheCreateReaderReappliesProjectionWhenAllRowsDeleted) {
  WriteDataFile(10);

  std::vector<int64_t> deleted_pos = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  WritePositionalDeleteFile(data_file_path_, deleted_pos);

  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, 0, metadata};
  auto cache = milvus_storage::FormatReaderMetadataCache<IcebergFormatReader>::Make();
  auto key = IcebergFormatReader::MetaTrait::cache_key(file);
  ASSERT_AND_ASSIGN(auto cached_metadata, cache->get_or_open(key, [&]() {
    return IcebergFormatReader::MetaTrait::load_metadata(file, std::make_shared<const api::Properties>(properties_),
                                                         nullptr);
  }));
  ASSERT_AND_ASSIGN(auto cached_metadata_again, cache->get_or_open(key, [&]() {
    return IcebergFormatReader::MetaTrait::load_metadata(file, std::make_shared<const api::Properties>(properties_),
                                                         nullptr);
  }));
  ASSERT_EQ(cached_metadata.get(), cached_metadata_again.get());

  ASSERT_AND_ASSIGN(auto id_reader,
                    IcebergFormatReader::MetaTrait::create_from_metadata(cached_metadata, file, nullptr, {"id"}, ""));
  ASSERT_AND_ASSIGN(auto id_batch, id_reader->get_chunk(0));
  ASSERT_EQ(id_batch->num_rows(), 0);
  ASSERT_EQ(id_batch->num_columns(), 1);
  ASSERT_EQ(id_batch->schema()->field(0)->name(), "id");

  ASSERT_AND_ASSIGN(auto value_reader, IcebergFormatReader::MetaTrait::create_from_metadata(cached_metadata, file,
                                                                                            nullptr, {"value"}, ""));
  ASSERT_AND_ASSIGN(auto value_batch, value_reader->get_chunk(0));
  ASSERT_EQ(value_batch->num_rows(), 0);
  ASSERT_EQ(value_batch->num_columns(), 1);
  ASSERT_EQ(value_batch->schema()->field(0)->name(), "value");

  ASSERT_AND_ASSIGN(auto empty_table, value_reader->take({}));
  ASSERT_EQ(empty_table->num_rows(), 0);
  ASSERT_EQ(empty_table->num_columns(), 1);
  ASSERT_EQ(empty_table->schema()->field(0)->name(), "value");

  ASSERT_AND_ASSIGN(auto empty_range_reader, value_reader->read_with_range(0, 0));
  ASSERT_EQ(empty_range_reader->schema()->num_fields(), 1);
  ASSERT_EQ(empty_range_reader->schema()->field(0)->name(), "value");
}

TEST_F(IcebergFormatReaderTest, CacheCreateReaderReappliesProjectionWithPartialDeletes) {
  WriteDataFile(10);

  std::vector<int64_t> deleted_pos = {2, 5, 8};
  WritePositionalDeleteFile(data_file_path_, deleted_pos);

  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  auto cache = milvus_storage::FormatReaderMetadataCache<IcebergFormatReader>::Make();
  auto key = IcebergFormatReader::MetaTrait::cache_key(file);
  ASSERT_AND_ASSIGN(auto cached_metadata, cache->get_or_open(key, [&]() {
    return IcebergFormatReader::MetaTrait::load_metadata(file, std::make_shared<const api::Properties>(properties_),
                                                         nullptr);
  }));
  ASSERT_AND_ASSIGN(auto cached_metadata_again, cache->get_or_open(key, [&]() {
    return IcebergFormatReader::MetaTrait::load_metadata(file, std::make_shared<const api::Properties>(properties_),
                                                         nullptr);
  }));
  ASSERT_EQ(cached_metadata.get(), cached_metadata_again.get());

  const std::vector<int64_t> expected_ids = {0, 1, 3, 4, 6, 7, 9};
  ASSERT_AND_ASSIGN(auto id_reader,
                    IcebergFormatReader::MetaTrait::create_from_metadata(cached_metadata, file, nullptr, {"id"}, ""));
  ASSERT_AND_ASSIGN(auto id_batch, id_reader->get_chunk(0));
  ASSERT_EQ(id_batch->num_rows(), static_cast<int64_t>(expected_ids.size()));
  ASSERT_EQ(id_batch->num_columns(), 1);
  ASSERT_EQ(id_batch->schema()->field(0)->name(), "id");
  auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(id_batch->column(0));
  ASSERT_NE(id_array, nullptr);
  for (size_t i = 0; i < expected_ids.size(); ++i) {
    ASSERT_EQ(id_array->Value(i), expected_ids[i]) << "Mismatch at index " << i;
  }

  ASSERT_AND_ASSIGN(auto value_reader, IcebergFormatReader::MetaTrait::create_from_metadata(cached_metadata, file,
                                                                                            nullptr, {"value"}, ""));
  ASSERT_AND_ASSIGN(auto value_batch, value_reader->get_chunk(0));
  ASSERT_EQ(value_batch->num_rows(), static_cast<int64_t>(expected_ids.size()));
  ASSERT_EQ(value_batch->num_columns(), 1);
  ASSERT_EQ(value_batch->schema()->field(0)->name(), "value");
  auto value_array = std::dynamic_pointer_cast<arrow::StringArray>(value_batch->column(0));
  ASSERT_NE(value_array, nullptr);
  for (size_t i = 0; i < expected_ids.size(); ++i) {
    ASSERT_EQ(value_array->GetString(i), "row_" + std::to_string(expected_ids[i])) << "Mismatch at index " << i;
  }
}

// No deletes — take() passes through logical == physical
TEST_F(IcebergFormatReaderTest, TakeNoDeletes) {
  WriteDataFile(10);

  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, {}};
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                                      std::make_shared<const api::Properties>(properties_),
                                                      std::vector<std::string>{"id"}, nullptr));

  std::vector<int64_t> take_positions = {0, 3, 9};
  ASSERT_AND_ASSIGN(auto table, reader->take(take_positions));
  ASSERT_EQ(table->num_rows(), 3);

  auto id_col = std::dynamic_pointer_cast<arrow::Int64Array>(table->column(0)->chunk(0));
  ASSERT_NE(id_col, nullptr);
  ASSERT_EQ(id_col->Value(0), 0);
  ASSERT_EQ(id_col->Value(1), 3);
  ASSERT_EQ(id_col->Value(2), 9);
}

// Delete file references a different data file — no rows deleted
TEST_F(IcebergFormatReaderTest, DeleteForDifferentFile) {
  WriteDataFile(5);

  // Delete file references a different data file URI
  WritePositionalDeleteFile("s3://other-bucket/other-file.parquet", {0, 1, 2});

  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                                      std::make_shared<const api::Properties>(properties_),
                                                      std::vector<std::string>{"id"}, nullptr));

  ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
  ASSERT_EQ(batch->num_rows(), 5);
}

// clone_reader() shares deletion state
TEST_F(IcebergFormatReaderTest, CloneSharesDeletes) {
  WriteDataFile(10);

  std::vector<int64_t> deleted_pos = {3, 7};
  WritePositionalDeleteFile(data_file_path_, deleted_pos);

  auto metadata = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                                      std::make_shared<const api::Properties>(properties_),
                                                      std::vector<std::string>{"id"}, nullptr));

  ASSERT_AND_ASSIGN(auto cloned, reader->clone_reader());

  ASSERT_AND_ASSIGN(auto batch, cloned->get_chunk(0));
  ASSERT_EQ(batch->num_rows(), 8);  // 10 - 2 deleted
}

// Equality delete metadata should cause an error at open()
TEST_F(IcebergFormatReaderTest, EqualityDeleteRejected) {
  WriteDataFile(5);

  std::string json = R"([{"path":"eq-delete.parquet","file_type":"equality","equality_ids":[1]}])";
  std::unordered_map<std::string, std::string> metadata{{kPropertyMetadata, json}};

  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  auto result = FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                     std::make_shared<const api::Properties>(properties_),
                                     std::vector<std::string>{"id"}, nullptr);

  ASSERT_FALSE(result.ok());
  ASSERT_TRUE(result.status().ToString().find("Equality") != std::string::npos)
      << "Error should mention equality deletes: " << result.status().ToString();
}

// Invalid JSON metadata should cause an error
TEST_F(IcebergFormatReaderTest, InvalidJsonMetadata) {
  WriteDataFile(5);

  std::string json = "not-valid-json";
  std::unordered_map<std::string, std::string> metadata{{kPropertyMetadata, json}};

  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, metadata};
  auto result = FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, file,
                                     std::make_shared<const api::Properties>(properties_),
                                     std::vector<std::string>{"id"}, nullptr);

  ASSERT_FALSE(result.ok());
}

TEST_F(IcebergFormatReaderTest, RustBackendReadsDataAndPositionalDeletesWithIsolatedCache) {
  WriteDataFile(10);
  WritePositionalDeleteFile(data_file_path_, {1, 4, 7});

  auto delete_meta = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{data_file_path_, 0, data_num_rows_, delete_meta};

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(api::SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(api::SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);

  EXPECT_EQ(IcebergFormatReader::MetaTrait::cache_key(file),
            IcebergFormatReader::MetaTrait::cache_key(file, cpp_props));
  EXPECT_NE(IcebergFormatReader::MetaTrait::cache_key(file, cpp_props),
            IcebergFormatReader::MetaTrait::cache_key(file, rust_props));

  auto cache = milvus_storage::FormatReaderMetadataCache<IcebergFormatReader>::Make();
  ASSERT_AND_ASSIGN(auto cpp_meta,
                    cache->get_or_open(IcebergFormatReader::MetaTrait::cache_key(file, cpp_props), [&]() {
                      return IcebergFormatReader::MetaTrait::load_metadata(file, cpp_props, nullptr);
                    }));
  ASSERT_AND_ASSIGN(auto rust_meta,
                    cache->get_or_open(IcebergFormatReader::MetaTrait::cache_key(file, rust_props), [&]() {
                      return IcebergFormatReader::MetaTrait::load_metadata(file, rust_props, nullptr);
                    }));
  EXPECT_NE(cpp_meta.get(), rust_meta.get());
  EXPECT_TRUE(
      std::holds_alternative<parquet::ParquetFormatReader::MetaTrait::MetadataPtr>(cpp_meta->payload.data_metadata));
  EXPECT_TRUE(std::holds_alternative<parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr>(
      rust_meta->payload.data_metadata));

  ASSERT_AND_ASSIGN(auto cpp_reader,
                    IcebergFormatReader::MetaTrait::create_from_metadata(cpp_meta, file, nullptr, {"value", "id"}, ""));
  ASSERT_AND_ASSIGN(auto rust_reader, IcebergFormatReader::MetaTrait::create_from_metadata(rust_meta, file, nullptr,
                                                                                           {"value", "id"}, ""));
  ASSERT_AND_ASSIGN(auto cpp_chunk, cpp_reader->get_chunk(0));
  ASSERT_AND_ASSIGN(auto rust_chunk, rust_reader->get_chunk(0));
  EXPECT_EQ(rust_chunk->num_rows(), 7);
  EXPECT_TRUE(rust_chunk->Equals(*cpp_chunk));

  ASSERT_AND_ASSIGN(auto cloned, rust_reader->clone_reader());
  ASSERT_AND_ASSIGN(auto cloned_take, cloned->take({0, 3, 6}));
  ASSERT_AND_ASSIGN(auto cpp_take, cpp_reader->take({0, 3, 6}));
  EXPECT_TRUE(cloned_take->Equals(*cpp_take));
}

TEST_F(IcebergFormatReaderTest, PositionalDeletesRejectStalePrivateMetadataAndMatchHonestMetadata) {
  auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  auto write_data_file = [&](const std::string& path, const RowGroupMetadataVector& meta) {
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    for (int rg = 0; rg < 3; ++rg) {
      arrow::Int64Builder b;
      ASSERT_STATUS_OK(b.AppendValues({rg * 3 + 0, rg * 3 + 1, rg * 3 + 2}));
      ASSERT_AND_ASSIGN(auto arr, b.Finish());
      auto batch = arrow::RecordBatch::Make(schema, 3, {arr});
      ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
      ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    }
    ASSERT_STATUS_OK(writer->AddKeyValueMetadata(arrow::key_value_metadata({ROW_GROUP_META_KEY}, {meta.Serialize()})));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  };

  // 1. Stale ROW_GROUP_META_KEY claiming [2, 3, 4] against physical [3, 3, 3]
  // must be rejected on open and metadata load for both backends.
  RowGroupMetadataVector stale_meta;
  stale_meta.Add(RowGroupMetadata(16, 2, 0));
  stale_meta.Add(RowGroupMetadata(24, 3, 2));
  stale_meta.Add(RowGroupMetadata(32, 4, 5));
  const std::string stale_data_path = base_path_ + "/stale_iceberg_data.parquet";
  write_data_file(stale_data_path, stale_meta);

  // Confirm the stale ROW_GROUP_META_KEY is persisted in the reopened Parquet footer.
  {
    ASSERT_AND_ASSIGN(auto raw_file, fs_->OpenInputFile(stale_data_path));
    auto raw_reader = ::parquet::ParquetFileReader::Open(raw_file);
    auto kv = raw_reader->metadata()->key_value_metadata();
    ASSERT_NE(kv, nullptr);
    ASSERT_AND_ASSIGN(auto serialized, kv->Get(ROW_GROUP_META_KEY));
    auto parsed = RowGroupMetadataVector::Deserialize(serialized);
    ASSERT_EQ(parsed.size(), 3u);
    EXPECT_EQ(parsed.Get(0).row_num(), 2u);
    EXPECT_EQ(parsed.Get(1).row_num(), 3u);
    EXPECT_EQ(parsed.Get(2).row_num(), 4u);
  }

  // 2. Honest ROW_GROUP_META_KEY matching physical [3, 3, 3] with positional
  // delete at physical row 3 (ID 3, first row of group 1).
  RowGroupMetadataVector honest_meta;
  honest_meta.Add(RowGroupMetadata(16, 3, 0));
  honest_meta.Add(RowGroupMetadata(24, 3, 3));
  honest_meta.Add(RowGroupMetadata(32, 3, 6));
  const std::string honest_data_path = base_path_ + "/honest_iceberg_data.parquet";
  write_data_file(honest_data_path, honest_meta);

  auto write_delete_file = [&](const std::string& del_path, const std::string& target_data_path) {
    auto del_schema =
        arrow::schema({arrow::field("file_path", arrow::utf8(), false), arrow::field("pos", arrow::int64(), false)});
    arrow::StringBuilder path_b;
    arrow::Int64Builder pos_b;
    ASSERT_STATUS_OK(path_b.Append(target_data_path));
    ASSERT_STATUS_OK(pos_b.Append(3));
    ASSERT_AND_ASSIGN(auto path_arr, path_b.Finish());
    ASSERT_AND_ASSIGN(auto pos_arr, pos_b.Finish());
    auto del_batch = arrow::RecordBatch::Make(del_schema, 1, {path_arr, pos_arr});
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(del_path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*del_schema, arrow::default_memory_pool(), sink));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*del_batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  };

  const std::string stale_del_path = base_path_ + "/stale_iceberg_del.parquet";
  const std::string honest_del_path = base_path_ + "/honest_iceberg_del.parquet";
  write_delete_file(stale_del_path, stale_data_path);
  write_delete_file(honest_del_path, honest_data_path);

  ColumnGroupFile stale_file{stale_data_path, 0, 9, MakeDeleteMetadataJson(stale_del_path)};
  ColumnGroupFile honest_file{honest_data_path, 0, 9, MakeDeleteMetadataJson(honest_del_path)};

  auto collect_ids = [](const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches) {
    std::vector<int64_t> ids;
    for (const auto& b : batches) {
      auto col = std::static_pointer_cast<arrow::Int64Array>(b->column(0));
      for (int64_t i = 0; i < col->length(); ++i) {
        ids.push_back(col->Value(i));
      }
    }
    return ids;
  };

  auto collect_table_ids = [](const std::shared_ptr<arrow::Table>& table) {
    std::vector<int64_t> ids;
    auto col = table->column(0);
    for (int c = 0; c < col->num_chunks(); ++c) {
      auto arr = std::static_pointer_cast<arrow::Int64Array>(col->chunk(c));
      for (int64_t i = 0; i < arr->length(); ++i) {
        ids.push_back(arr->Value(i));
      }
    }
    return ids;
  };

  auto assert_reader_results = [&](const std::shared_ptr<FormatReader>& reader) {
    ASSERT_AND_ASSIGN(auto rg1_single, reader->get_chunk(1));
    EXPECT_EQ(collect_ids({rg1_single}), (std::vector<int64_t>{4, 5}));
    ASSERT_AND_ASSIGN(auto rg1_batch, reader->get_chunks({1}));
    EXPECT_EQ(collect_ids(rg1_batch), (std::vector<int64_t>{4, 5}));
    ASSERT_AND_ASSIGN(auto all_batches, reader->get_chunks({0, 1, 2}));
    EXPECT_EQ(collect_ids(all_batches), (std::vector<int64_t>{0, 1, 2, 4, 5, 6, 7, 8}));

    ASSERT_AND_ASSIGN(auto take_single, reader->take({2}));
    EXPECT_EQ(collect_table_ids(take_single), (std::vector<int64_t>{2}));
    ASSERT_AND_ASSIGN(auto take_multi, reader->take({0, 2, 3}));
    EXPECT_EQ(collect_table_ids(take_multi), (std::vector<int64_t>{0, 2, 4}));
    ASSERT_AND_ASSIGN(auto take_empty, reader->take({}));
    EXPECT_EQ(take_empty->num_rows(), 0);
    EXPECT_FALSE(reader->take({8}).ok());

    ASSERT_AND_ASSIGN(auto range_reader, reader->read_with_range(2, 4));
    ASSERT_AND_ASSIGN(auto range_batches, range_reader->ToRecordBatches());
    EXPECT_EQ(collect_ids(range_batches), (std::vector<int64_t>{2, 4}));

    ASSERT_AND_ASSIGN(auto full_range_reader, reader->read_with_range(0, 8));
    ASSERT_AND_ASSIGN(auto full_range_batches, full_range_reader->ToRecordBatches());
    EXPECT_EQ(collect_ids(full_range_batches), (std::vector<int64_t>{0, 1, 2, 4, 5, 6, 7, 8}));

    ASSERT_AND_ASSIGN(auto empty_range_reader, reader->read_with_range(2, 2));
    ASSERT_AND_ASSIGN(auto empty_range_batches, empty_range_reader->ToRecordBatches());
    EXPECT_EQ(collect_ids(empty_range_batches), (std::vector<int64_t>{}));

    EXPECT_FALSE(reader->read_with_range(0, 9).ok());
  };

  for (const std::string backend : {"cpp", "rust"}) {
    SCOPED_TRACE(backend);
    auto props = std::make_shared<api::Properties>(properties_);
    ASSERT_EQ(api::SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, backend.c_str()), std::nullopt);

    // Stale private metadata must fail on both direct create and metadata load.
    auto stale_reader = FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, stale_file, props, {"id"}, nullptr);
    ASSERT_TRUE(stale_reader.status().IsInvalid()) << stale_reader.status().ToString();
    EXPECT_NE(stale_reader.status().message().find("row count does not match"), std::string::npos)
        << stale_reader.status().ToString();

    auto stale_meta_result = IcebergFormatReader::MetaTrait::load_metadata(stale_file, props, nullptr);
    ASSERT_TRUE(stale_meta_result.status().IsInvalid()) << stale_meta_result.status().ToString();
    EXPECT_NE(stale_meta_result.status().message().find("row count does not match"), std::string::npos)
        << stale_meta_result.status().ToString();

    // Honest private metadata succeeds on both direct and metadata-cache paths.
    ASSERT_AND_ASSIGN(auto reader,
                      FormatReader::create(nullptr, LOON_FORMAT_ICEBERG_TABLE, honest_file, props, {"id"}, nullptr));
    assert_reader_results(reader);

    ASSERT_AND_ASSIGN(auto meta, IcebergFormatReader::MetaTrait::load_metadata(honest_file, props, nullptr));
    ASSERT_EQ(meta->row_group_infos.size(), 3u);
    EXPECT_EQ(meta->row_group_infos[0].end_offset - meta->row_group_infos[0].start_offset, 3u);
    EXPECT_EQ(meta->row_group_infos[1].end_offset - meta->row_group_infos[1].start_offset, 2u);
    EXPECT_EQ(meta->row_group_infos[2].end_offset - meta->row_group_infos[2].start_offset, 3u);
    ASSERT_AND_ASSIGN(auto cached_reader,
                      IcebergFormatReader::MetaTrait::create_from_metadata(meta, honest_file, nullptr, {"id"}, ""));
    assert_reader_results(cached_reader);
  }
}

TEST_F(IcebergFormatReaderTest, EncryptedParquetMetadataLoadAndCreateFromMetadata) {
  auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  const std::string enc_data_path = base_path_ + "/encrypted_iceberg_data.parquet";
  const std::string raw_key = "0123456789abcdef";
  const std::string key_meta = "iceberg_enc_key";
  {
    ::parquet::FileEncryptionProperties::Builder enc_builder(raw_key);
    enc_builder.algorithm(::parquet::ParquetCipher::AES_GCM_V1)->footer_key_metadata(key_meta);
    auto writer_props = ::parquet::WriterProperties::Builder().encryption(enc_builder.build())->build();
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(enc_data_path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink,
                                                                      std::move(writer_props)));
    for (int rg = 0; rg < 2; ++rg) {
      arrow::Int64Builder b;
      ASSERT_STATUS_OK(b.AppendValues({rg * 4 + 0, rg * 4 + 1, rg * 4 + 2, rg * 4 + 3}));
      ASSERT_AND_ASSIGN(auto arr, b.Finish());
      auto batch = arrow::RecordBatch::Make(schema, 4, {arr});
      ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
      ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    }
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }

  // Delete physical rows 1 (RG 0) and 5 (RG 1) -> logical rows [0, 2, 3, 4, 6, 7].
  WritePositionalDeleteFile(enc_data_path, {1, 5});
  auto delete_meta = MakeDeleteMetadataJson(delete_file_path_);
  ColumnGroupFile file{enc_data_path, 0, 8, delete_meta};

  milvus_storage::KeyRetriever key_retriever = [raw_key, key_meta](const std::string& meta) -> std::string {
    return meta == key_meta ? raw_key : std::string();
  };

  auto collect_ids = [](const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches) {
    std::vector<int64_t> ids;
    for (const auto& b : batches) {
      auto col = std::static_pointer_cast<arrow::Int64Array>(b->column(0));
      for (int64_t i = 0; i < col->length(); ++i) {
        ids.push_back(col->Value(i));
      }
    }
    return ids;
  };
  auto collect_table_ids = [](const std::shared_ptr<arrow::Table>& table) {
    std::vector<int64_t> ids;
    auto col = table->column(0);
    for (int c = 0; c < col->num_chunks(); ++c) {
      auto arr = std::static_pointer_cast<arrow::Int64Array>(col->chunk(c));
      for (int64_t i = 0; i < arr->length(); ++i) {
        ids.push_back(arr->Value(i));
      }
    }
    return ids;
  };

  for (const std::string backend : {"cpp", "rust"}) {
    SCOPED_TRACE(backend);
    auto props = std::make_shared<api::Properties>(properties_);
    ASSERT_EQ(api::SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, backend.c_str()), std::nullopt);

    ASSERT_AND_ASSIGN(auto meta, IcebergFormatReader::MetaTrait::load_metadata(file, props, key_retriever));
    ASSERT_NE(meta, nullptr);
    if (backend == "rust") {
      auto* rust_meta =
          std::get_if<parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr>(&meta->payload.data_metadata);
      ASSERT_NE(rust_meta, nullptr);
      ASSERT_NE(*rust_meta, nullptr);
      EXPECT_EQ((*rust_meta)->payload.rust_metadata, nullptr);
    } else {
      auto* cpp_meta = std::get_if<parquet::ParquetFormatReader::MetaTrait::MetadataPtr>(&meta->payload.data_metadata);
      ASSERT_NE(cpp_meta, nullptr);
      ASSERT_NE(*cpp_meta, nullptr);
      EXPECT_EQ((*cpp_meta)->payload.parquet_metadata, nullptr);
    }
    ASSERT_EQ(meta->row_group_infos.size(), 2u);
    EXPECT_EQ(meta->row_group_infos[0].start_offset, 0u);
    EXPECT_EQ(meta->row_group_infos[0].end_offset, 3u);
    EXPECT_EQ(meta->row_group_infos[1].start_offset, 3u);
    EXPECT_EQ(meta->row_group_infos[1].end_offset, 6u);

    ASSERT_AND_ASSIGN(auto reader,
                      IcebergFormatReader::MetaTrait::create_from_metadata(meta, file, nullptr, {"id"}, ""));
    ASSERT_AND_ASSIGN(auto rg0, reader->get_chunk(0));
    EXPECT_EQ(collect_ids({rg0}), (std::vector<int64_t>{0, 2, 3}));
    ASSERT_AND_ASSIGN(auto rg1, reader->get_chunk(1));
    EXPECT_EQ(collect_ids({rg1}), (std::vector<int64_t>{4, 6, 7}));
    ASSERT_AND_ASSIGN(auto taken, reader->take({0, 2, 4}));
    EXPECT_EQ(collect_table_ids(taken), (std::vector<int64_t>{0, 3, 6}));
    ASSERT_AND_ASSIGN(auto range_reader, reader->read_with_range(2, 5));
    ASSERT_AND_ASSIGN(auto range_batches, range_reader->ToRecordBatches());
    EXPECT_EQ(collect_ids(range_batches), (std::vector<int64_t>{3, 4, 6}));
  }
}

}  // namespace
}  // namespace milvus_storage::iceberg
