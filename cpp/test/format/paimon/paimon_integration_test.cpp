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

#include <cerrno>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/util/io_util.h>
#include <arrow/util/uri.h>
#include <fmt/format.h>
#include <folly/json.h>
#include <parquet/arrow/writer.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/format/paimon/paimon_common.h"
#include "milvus-storage/format/paimon/paimon_format_reader.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/reader.h"
#include "paimon/paimon_bridge.h"
#include "runtime/bridge_util.h"
#include "milvus-storage/ffi_c.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

class PaimonIntegrationTest : public ::testing::Test {
  protected:
  void SetUp() override {
    if (IsCloudEnv()) {
      GTEST_SKIP() << "Paimon integration fixtures require a local filesystem";
    }
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_EQ(api::SetValue(properties_, PROPERTY_FS_ROOT_PATH, "/"), std::nullopt);
    ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "4"), std::nullopt);
    FilesystemCache::getInstance().clean();
    table_dir_ = "/tmp/milvus-storage-paimon-integration";
    std::filesystem::remove_all(table_dir_);
  }

  void TearDown() override {
    std::filesystem::remove_all(table_dir_);
    FilesystemCache::getInstance().clean();
  }

  arrow::Result<std::vector<api::ColumnGroupFile>> Explore(const std::string& mode) {
    if (auto error = api::SetValue(properties_, PROPERTY_PAIMON_SCAN_MODE, mode.c_str()); error) {
      return arrow::Status::Invalid(*error);
    }
    ARROW_ASSIGN_OR_RAISE(auto* format, Format::get(LOON_FORMAT_PAIMON_TABLE));
    return format->explore(table_dir_, std::make_shared<const api::Properties>(properties_));
  }

  api::Properties properties_;
  std::string table_dir_;
};

// As in the Iceberg bridge tests, route cloud-style URIs through a supplied
// local filesystem. Any native cloud-provider fallback would fail these reads.
class PaimonTestFileSystem final : public FileSystemProxy {
  public:
  PaimonTestFileSystem() : FileSystemProxy("/", std::make_shared<arrow::fs::LocalFileSystem>()) {}

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    ++opens;
    ARROW_RETURN_NOT_OK(failure);
    return FileSystemProxy::OpenInputFile(path);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    return OpenInputFile(info.path());
  }

  std::atomic<int64_t> opens{0};
  arrow::Status failure;
};

class FailingRecordBatchReader : public arrow::RecordBatchReader {
  public:
  explicit FailingRecordBatchReader(arrow::Status status) : status_(std::move(status)) {}

  std::shared_ptr<arrow::Schema> schema() const override { return arrow::schema({}); }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) override {
    *batch = nullptr;
    return status_;
  }

  arrow::Status Close() override { return status_; }

  private:
  arrow::Status status_;
};

std::string ReadPath(const api::ColumnGroupFile& file) {
  return folly::parseJson(file.Get<std::string>(api::kPropertyMetadata))["read_path"].asString();
}

std::string LocalFilePath(std::string path) {
  if (path.rfind("file://", 0) == 0) {
    return path.substr(7);
  }
  if (path.rfind("file:", 0) == 0) {
    return path.substr(5);
  }
  return path;
}

int64_t ReadAllRows(const std::shared_ptr<FormatReader>& reader) {
  auto infos = reader->get_chunk_metadatas().ValueOrDie();
  int64_t rows = 0;
  for (size_t index = 0; index < infos.size(); ++index) {
    rows += reader->get_chunk(static_cast<int>(index)).ValueOrDie()->num_rows();
  }
  return rows;
}

arrow::Status RewriteParquetWithRowGroups(const std::string& path, int32_t rows_per_group, int32_t group_count) {
  auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::FileOutputStream::Open(path));
  ARROW_ASSIGN_OR_RAISE(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
  for (int32_t group = 0; group < group_count; ++group) {
    arrow::Int64Builder builder;
    for (int32_t row = 0; row < rows_per_group; ++row) {
      ARROW_RETURN_NOT_OK(builder.Append(group * rows_per_group + row));
    }
    ARROW_ASSIGN_OR_RAISE(auto ids, builder.Finish());
    auto batch = arrow::RecordBatch::Make(schema, rows_per_group, {std::move(ids)});
    ARROW_RETURN_NOT_OK(writer->NewBufferedRowGroup());
    ARROW_RETURN_NOT_OK(writer->WriteRecordBatch(*batch));
  }
  ARROW_RETURN_NOT_OK(writer->Close());
  return sink->Close();
}

TEST_F(PaimonIntegrationTest, AutoUsesDirectFileForAppendParquet) {
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  constexpr uint64_t kRows = 12;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "append").status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_FALSE(files.empty());
  for (const auto& file : files) {
    EXPECT_EQ(ReadPath(file), "direct-file");
    EXPECT_GT(file.Get<uint64_t>(api::kPropertyFileSize), 0);
  }

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  EXPECT_EQ(ReadAllRows(reader), files.front().end_index);
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_metadatas());
  ASSERT_FALSE(chunks.empty());
  ASSERT_NE(chunks[0].column_statistics, nullptr);
  EXPECT_TRUE(chunks[0].column_statistics->contains("name"));
  const auto& id_statistics = chunks[0].column_statistics->at("id");
  ASSERT_NE(id_statistics.min, nullptr);
  EXPECT_TRUE(id_statistics.min->Equals(arrow::Int64Scalar(0)));
  EXPECT_EQ(id_statistics.null_count, 0);
}

TEST_F(PaimonIntegrationTest, ReadsWithoutMetadataCache) {
  constexpr uint64_t kRows = 12;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "append").status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_FALSE(files.empty());
  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id", "name"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = files;
  auto schema = arrow::schema({arrow::field("id", arrow::int64()), arrow::field("name", arrow::utf8())});
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);

  ASSERT_AND_ASSIGN(auto reader,
                    api::ColumnGroupReader::create(schema, column_group, {"id", "name"},
                                                   std::make_shared<const api::Properties>(properties_), nullptr));
  EXPECT_EQ(reader->total_rows(), static_cast<int64_t>(kRows));
  std::vector<int64_t> chunk_indices(reader->total_number_of_chunks());
  std::iota(chunk_indices.begin(), chunk_indices.end(), 0);
  ASSERT_AND_ASSIGN(auto batches, reader->get_chunks(chunk_indices, 1));
  EXPECT_EQ(std::accumulate(batches.begin(), batches.end(), int64_t{0},
                            [](int64_t rows, const auto& batch) { return rows + batch->num_rows(); }),
            static_cast<int64_t>(kRows));
}

TEST_F(PaimonIntegrationTest, RejectsBlobTablesAtExploreAndDataSplitOpen) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 1, "append").status());
  ASSERT_AND_ASSIGN(auto files, Explore("data-split"));
  ASSERT_EQ(files.size(), 1);

  const auto schema_path = table_dir_ + "/schema/schema-0";
  std::ifstream input(schema_path);
  auto schema = folly::parseJson(std::string(std::istreambuf_iterator<char>(input), {}));
  input.close();
  schema["fields"][1]["type"] = "BLOB";
  schema["options"]["blob-descriptor-field"] = "name";
  std::ofstream(schema_path) << folly::toJson(schema);

  for (const auto* mode : {"auto", "direct-file", "data-split"}) {
    auto result = Explore(mode);
    EXPECT_TRUE(result.status().IsNotImplemented()) << mode << ": " << result.status();
  }
  // Reopening an existing descriptor must use the same table-level guard,
  // even when the requested projection does not include the BLOB column.
  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  EXPECT_TRUE(reader.status().IsNotImplemented()) << reader.status();
}

TEST_F(PaimonIntegrationTest, DeletionVectorReadsBypassDisabledMetadataCache) {
  constexpr uint64_t kRows = 10;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "deletion-vector", {1, 5, 9}).status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id", "name"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = files;
  auto schema = arrow::schema({arrow::field("id", arrow::int64()), arrow::field("name", arrow::utf8())});
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);

  const auto props = std::make_shared<const api::Properties>(properties_);
  const auto key = paimon::PaimonFormatReader::MetaTrait::cache_key(files.front(), props);
  const std::vector<int64_t> expected_ids = {0, 2, 3, 4, 6, 7, 8};
  MetadataCache cache;
  for (int round = 0; round < 2; ++round) {
    ASSERT_AND_ASSIGN(auto reader, api::ColumnGroupReader::create(schema, column_group, {"id", "name"},
                                                                  std::make_shared<const api::Properties>(properties_),
                                                                  nullptr, "", cache));
    ASSERT_EQ(reader->total_rows(), static_cast<int64_t>(expected_ids.size()));
    std::vector<int64_t> chunk_indices(reader->total_number_of_chunks());
    std::iota(chunk_indices.begin(), chunk_indices.end(), 0);
    ASSERT_AND_ASSIGN(auto batches, reader->get_chunks(chunk_indices, 1));
    std::vector<int64_t> ids;
    for (const auto& batch : batches) {
      auto column = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
      ASSERT_NE(column, nullptr);
      for (int64_t row = 0; row < column->length(); ++row) {
        ids.push_back(column->Value(row));
      }
    }
    EXPECT_EQ(ids, expected_ids);
    // Deletion positions must be reloaded per reader: the caller cache stays
    // empty, proving the disabled flag bypasses it instead of being ignored.
    EXPECT_FALSE(cache.get<paimon::PaimonFormatReader>()->get(key).has_value());
  }

  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  ASSERT_AND_ASSIGN(auto cached_reader, api::ColumnGroupReader::create(
                                            schema, column_group, {"id", "name"},
                                            std::make_shared<const api::Properties>(properties_), nullptr, "", cache));
  ASSERT_EQ(cached_reader->total_rows(), static_cast<int64_t>(expected_ids.size()));
  EXPECT_TRUE(cache.get<paimon::PaimonFormatReader>()->get(key).has_value());
}

TEST_F(PaimonIntegrationTest, AutoUsesDirectFileForAppendVortex) {
  constexpr uint64_t kRows = 17;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "append", {}, "vortex").status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  EXPECT_EQ(ReadPath(files.front()), "direct-file");
  EXPECT_GT(files.front().Get<uint64_t>(api::kPropertyFileSize), 0);
  const auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  EXPECT_EQ(descriptor["data_format"].asString(), "vortex");

  ASSERT_AND_ASSIGN(
      auto reader, FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                        std::make_shared<const api::Properties>(properties_), {"id", "name"}, nullptr));
  EXPECT_EQ(ReadAllRows(reader), static_cast<int64_t>(kRows));

  ASSERT_AND_ASSIGN(auto taken, reader->take({0, 4, 16}));
  ASSERT_EQ(taken->num_rows(), 3);
  const std::vector<int64_t> expected = {0, 4, 16};
  for (int64_t row = 0; row < taken->num_rows(); ++row) {
    ASSERT_AND_ASSIGN(auto scalar, taken->column(0)->GetScalar(row));
    ASSERT_NE(std::dynamic_pointer_cast<arrow::Int64Scalar>(scalar), nullptr);
    EXPECT_EQ(std::dynamic_pointer_cast<arrow::Int64Scalar>(scalar)->value, expected[row]);
  }

  ASSERT_AND_ASSIGN(auto range, reader->read_with_range(3, 9));
  ASSERT_AND_ASSIGN(auto range_table, arrow::Table::FromRecordBatchReader(range.get()));
  ASSERT_EQ(range_table->num_rows(), 6);
  ASSERT_AND_ASSIGN(auto first, range_table->column(0)->GetScalar(0));
  ASSERT_AND_ASSIGN(auto last, range_table->column(0)->GetScalar(5));
  EXPECT_EQ(std::dynamic_pointer_cast<arrow::Int64Scalar>(first)->value, 3);
  EXPECT_EQ(std::dynamic_pointer_cast<arrow::Int64Scalar>(last)->value, 8);

  ASSERT_AND_ASSIGN(auto clone, reader->clone_reader());
  EXPECT_EQ(ReadAllRows(clone), static_cast<int64_t>(kRows));
}

TEST_F(PaimonIntegrationTest, VortexDeletionVectorUsesDirectFile) {
  constexpr uint64_t kRows = 10;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "deletion-vector", {1, 5, 9}, "vortex").status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  EXPECT_EQ(ReadPath(files.front()), "direct-file");
  EXPECT_EQ(files.front().end_index, 7);

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  ASSERT_AND_ASSIGN(auto taken, reader->take({0, 1, 4, 6}));
  ASSERT_EQ(taken->num_rows(), 4);
  const std::vector<int64_t> expected = {0, 2, 6, 8};
  for (int64_t row = 0; row < taken->num_rows(); ++row) {
    ASSERT_AND_ASSIGN(auto scalar, taken->column(0)->GetScalar(row));
    EXPECT_EQ(std::dynamic_pointer_cast<arrow::Int64Scalar>(scalar)->value, expected[row]);
  }
}

TEST_F(PaimonIntegrationTest, ReadsSpecifiedSnapshot) {
  constexpr uint64_t kRows = 9;
  ASSERT_AND_ASSIGN(auto snapshot_id, paimon::CreateTestTable(table_dir_, kRows, "append"));
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID, std::to_string(snapshot_id).c_str()),
            std::nullopt);

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_FALSE(files.empty());
  EXPECT_EQ(files.front().end_index, static_cast<int64_t>(kRows));
}

TEST_F(PaimonIntegrationTest, ScanOptionsAreValidatedForLatestAndPinnedSnapshots) {
  ASSERT_AND_ASSIGN(auto snapshot_id, paimon::CreateTestTable(table_dir_, 1, "append"));

  std::ifstream input(fmt::format("{}/schema/schema-0", table_dir_));
  ASSERT_TRUE(input.is_open());
  auto latest_schema =
      folly::parseJson(std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()));
  latest_schema["id"] = 1;
  latest_schema["options"]["incremental-between"] = "1,2";
  std::ofstream output(fmt::format("{}/schema/schema-1", table_dir_));
  ASSERT_TRUE(output.is_open());
  output << folly::toJson(latest_schema);
  ASSERT_TRUE(output.good());
  output.close();

  auto files = Explore("auto");
  ASSERT_FALSE(files.ok());
  EXPECT_TRUE(files.status().IsNotImplemented()) << files.status().ToString();
  EXPECT_NE(files.status().ToString().find("incremental-between"), std::string::npos);

  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID, std::to_string(snapshot_id).c_str()),
            std::nullopt);
  files = Explore("auto");
  ASSERT_FALSE(files.ok());
  EXPECT_TRUE(files.status().IsNotImplemented()) << files.status().ToString();
  EXPECT_NE(files.status().ToString().find("incremental-between"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, ExplicitDataSplitReadsAppendTable) {
  constexpr uint64_t kRows = 10;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "append").status());

  ASSERT_AND_ASSIGN(auto files, Explore("data-split"));
  ASSERT_EQ(files.size(), 1);
  EXPECT_EQ(ReadPath(files.front()), "data-split");
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  ASSERT_AND_ASSIGN(auto row_groups, reader->get_chunk_metadatas());
  ASSERT_FALSE(row_groups.empty());
  EXPECT_FALSE(row_groups.front().memory_size_available);
  auto column_sizes = reader->get_rg_column_memsz(0);
  ASSERT_FALSE(column_sizes.ok());
  EXPECT_TRUE(column_sizes.status().IsNotImplemented()) << column_sizes.status().ToString();
  EXPECT_EQ(ReadAllRows(reader), static_cast<int64_t>(kRows));

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = files;
  auto schema = arrow::schema({arrow::field("id", arrow::int64())});
  MetadataCache cache;
  const auto props = std::make_shared<const api::Properties>(properties_);
  ASSERT_AND_ASSIGN(auto column_group_reader,
                    api::ColumnGroupReader::create(schema, column_group, {"id"}, props, nullptr, "", cache));
  EXPECT_EQ(column_group_reader->total_rows(), static_cast<int64_t>(kRows));
  EXPECT_FALSE(cache.get<paimon::PaimonFormatReader>()
                   ->get(paimon::PaimonFormatReader::MetaTrait::cache_key(files.front(), props))
                   .has_value());
}

TEST_F(PaimonIntegrationTest, SummaryCountsEachPhysicalFileOnceAcrossSplitsAndDirectReads) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "append").status());
  ASSERT_AND_ASSIGN(auto first_snapshot, Explore("data-split"));
  ASSERT_EQ(first_snapshot.size(), 1);
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 100, "append").status());
  ASSERT_AND_ASSIGN(auto direct, Explore("direct-file"));
  ASSERT_EQ(direct.size(), 2);
  const auto total_size = std::filesystem::file_size(LocalFilePath(direct[0].path)) +
                          std::filesystem::file_size(LocalFilePath(direct[1].path));

  ASSERT_AND_ASSIGN(auto splits, Explore("data-split"));
  ASSERT_EQ(splits.size(), 2);
  ASSERT_EQ(splits[0].path, splits[1].path);
  // Older writers merge file_size by path, so the shared table path must carry no split total.
  for (const auto& split : splits) {
    EXPECT_FALSE(split.properties.contains(api::kPropertyFileSize));
  }
  // Multiple row ranges can share one descriptor. A reformatted copy still names the same files.
  auto tail = splits.front();
  tail.start_index = splits.front().end_index / 2;
  splits.front().end_index = tail.start_index;
  splits.push_back(tail);
  tail.Set(api::kPropertyMetadata, folly::toPrettyJson(folly::parseJson(tail.properties.at(api::kPropertyMetadata))));
  splits.push_back(std::move(tail));
  auto group = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"id"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = std::move(splits)});
  ASSERT_AND_ASSIGN(auto summary, api::Manifest({group}).ComputeSummary());
  EXPECT_EQ(summary.file_size, total_size);
  EXPECT_EQ(summary.file_size_missing_mask, 0);
  EXPECT_EQ(summary.memory_size_missing_mask, api::COLUMN_GROUP);

  // The first file is unchanged even though its serialized split now pins a different snapshot.
  auto previous = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"name"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = std::move(first_snapshot)});
  ASSERT_AND_ASSIGN(auto snapshots, api::Manifest({group, previous}).ComputeSummary());
  EXPECT_EQ(snapshots.file_size, total_size);

  auto physical = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"value"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = std::move(direct)});
  ASSERT_AND_ASSIGN(auto mixed, api::Manifest({physical, group}).ComputeSummary());
  EXPECT_EQ(mixed.file_size, total_size);
  EXPECT_EQ(mixed.file_size_missing_mask, 0);
  physical->files.front().Set(api::kPropertyFileSize, total_size + 1);
  EXPECT_TRUE(api::Manifest({group, physical}).ComputeSummary().status().IsInvalid());

  // Ranges of one split share column sizes even if the JSON envelope was reformatted.
  group->files[0].Set(api::kPropertyColumnUncompressedSizes, R"({"id":80})");
  group->files[1].Set(api::kPropertyColumnUncompressedSizes, R"({"id":160})");
  group->files.back().Set(api::kPropertyColumnUncompressedSizes, R"({"id":80})");
  ASSERT_AND_ASSIGN(auto sized, api::Manifest({group}).ComputeSummary());
  EXPECT_EQ(sized.file_size, total_size);
  EXPECT_EQ(sized.memory_size, 240);
  EXPECT_EQ(sized.memory_size_missing_mask, 0);
  group->files.back().Set(api::kPropertyColumnUncompressedSizes, R"({"id":81})");
  EXPECT_TRUE(api::Manifest({group}).ComputeSummary().status().IsInvalid());
}

TEST_F(PaimonIntegrationTest, SummaryValidatesEveryDataSplitReference) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "append").status());
  ASSERT_AND_ASSIGN(auto files, Explore("data-split"));
  ASSERT_EQ(files.size(), 1);
  auto group = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"id"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = {files[0], files[0]}});
  auto& duplicate = group->files.back();
  for (const auto* size : {"bad", "-1", "9223372036854775808"}) {
    duplicate.Set(api::kPropertyFileSize, size);
    EXPECT_TRUE(api::Manifest({group}).ComputeSummary().status().IsInvalid()) << size;
  }
  duplicate.Set(api::kPropertyFileSize, 0);
  for (const auto* sizes : {"bad-json", R"({"id":-1})", R"({"id":9223372036854775808})"}) {
    duplicate.Set(api::kPropertyColumnUncompressedSizes, sizes);
    EXPECT_TRUE(api::Manifest({group}).ComputeSummary().status().IsInvalid()) << sizes;
  }
  duplicate.Set(api::kPropertyColumnUncompressedSizes, R"({"id":80,"name":20})");
  auto names = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"name"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = files});
  ASSERT_AND_ASSIGN(auto summary, api::Manifest({names, group}).ComputeSummary());
  EXPECT_EQ(summary.memory_size, 100);
  EXPECT_EQ(summary.memory_size_missing_mask, 0);
}

TEST_F(PaimonIntegrationTest, ExplicitDataSplitAppliesDeletionVector) {
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1, 5, 9}).status());

  ASSERT_AND_ASSIGN(auto files, Explore("data-split"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(ReadPath(files.front()), "data-split");
  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));

  std::vector<int64_t> ids;
  ASSERT_AND_ASSIGN(auto groups, reader->get_chunk_metadatas());
  for (size_t group = 0; group < groups.size(); ++group) {
    EXPECT_EQ(groups[group].column_statistics, nullptr);
    ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(static_cast<int>(group)));
    auto values = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
    ASSERT_NE(values, nullptr);
    for (int64_t row = 0; row < values->length(); ++row) {
      ids.push_back(values->Value(row));
    }
  }
  EXPECT_EQ(ids, (std::vector<int64_t>{0, 2, 3, 4, 6, 7, 8}));
}

TEST_F(PaimonIntegrationTest, InvalidScanModeFailsAsInvalid) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "append").status());

  auto files = Explore("invalid-mode");
  ASSERT_FALSE(files.ok());
  EXPECT_TRUE(files.status().IsInvalid()) << files.status().ToString();
}

TEST_F(PaimonIntegrationTest, MalformedMetadataTypesFailClosed) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "append").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  descriptor["record_count"] = "ten";
  files.front().Set(api::kPropertyMetadata, folly::toJson(descriptor));
  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsInvalid());
  EXPECT_NE(reader.status().ToString().find("field types"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, MalformedDeletionMetadataTypesFailClosed) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  descriptor["deletion_file"]["offset"] = "zero";
  files.front().Set(api::kPropertyMetadata, folly::toJson(descriptor));
  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsInvalid());
  EXPECT_NE(reader.status().ToString().find("deletion_file has invalid field types"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, JavaBitmap64DeletionVectorFailsClosedAsNotImplemented) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(ReadPath(files.front()), "direct-file");

  // Serialized by Paimon Java 1.2.0 with deletion-vectors.bitmap64=true:
  // big-endian outer data length, little-endian bitmap64 magic (1681511377)
  // and RoaringTreemap payload; DeletionFile.length covers the complete
  // 64-byte serialized value rather than bitmap32's payload-only length.
  static constexpr unsigned char kJavaBitmap64[] = {
      0x00, 0x00, 0x00, 0x38, 0xd1, 0xd3, 0x39, 0x64, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x3a, 0x30, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x3a, 0x30, 0x00, 0x00, 0x01, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x07, 0x00, 0x89, 0xde, 0xf4, 0x64};

  auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  auto dv_path = LocalFilePath(descriptor["deletion_file"]["path"].asString());
  {
    std::ofstream out(dv_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char*>(kJavaBitmap64), sizeof(kJavaBitmap64));
  }
  descriptor["deletion_file"]["offset"] = 0;
  descriptor["deletion_file"]["length"] = static_cast<int64_t>(sizeof(kJavaBitmap64));
  files.front().Set(api::kPropertyMetadata, folly::toJson(descriptor));

  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsNotImplemented()) << reader.status().ToString();
  const auto message = reader.status().ToString();
  EXPECT_NE(message.find("bitmap64"), std::string::npos) << message;
  EXPECT_NE(message.find("deletion-vectors.bitmap64=false"), std::string::npos) << message;
}

TEST_F(PaimonIntegrationTest, AutoUsesDirectFileAndAppliesDeletionVector) {
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  constexpr uint64_t kRows = 10;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "deletion-vector", {1, 5, 9}).status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(ReadPath(files.front()), "direct-file");
  ASSERT_EQ(files.front().end_index, 7);

  ASSERT_AND_ASSIGN(
      auto reader, FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                        std::make_shared<const api::Properties>(properties_), {"id", "name"}, nullptr));
  EXPECT_EQ(ReadAllRows(reader), 7);
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_metadatas());
  ASSERT_EQ(chunks.size(), 1);
  ASSERT_NE(chunks[0].column_statistics, nullptr);
  const auto& id_statistics = chunks[0].column_statistics->at("id");
  ASSERT_NE(id_statistics.max, nullptr);
  EXPECT_TRUE(id_statistics.max->Equals(arrow::Int64Scalar(9)));
  EXPECT_EQ(id_statistics.null_count, 0);

  ASSERT_AND_ASSIGN(auto taken, reader->take({0, 1, 4, 6}));
  ASSERT_EQ(taken->num_rows(), 4);
  auto ids = std::dynamic_pointer_cast<arrow::Int64Array>(taken->column(0)->chunk(0));
  ASSERT_NE(ids, nullptr);
  EXPECT_EQ(ids->Value(0), 0);
  EXPECT_EQ(ids->Value(1), 2);
  EXPECT_EQ(ids->Value(2), 6);
  EXPECT_EQ(ids->Value(3), 8);

  auto negative_take = reader->take({-1});
  ASSERT_FALSE(negative_take.ok());
  EXPECT_TRUE(negative_take.status().IsInvalid());
  auto past_end_take = reader->take({7});
  ASSERT_FALSE(past_end_take.ok());
  EXPECT_TRUE(past_end_take.status().IsInvalid());

  ASSERT_AND_ASSIGN(auto range, reader->read_with_range(1, 5));
  ASSERT_AND_ASSIGN(auto range_table, arrow::Table::FromRecordBatchReader(range.get()));
  ASSERT_EQ(range_table->num_rows(), 4);
  auto range_ids = std::dynamic_pointer_cast<arrow::Int64Array>(range_table->column(0)->chunk(0));
  ASSERT_NE(range_ids, nullptr);
  EXPECT_EQ(range_ids->Value(0), 2);
  EXPECT_EQ(range_ids->Value(1), 3);
  EXPECT_EQ(range_ids->Value(2), 4);
  EXPECT_EQ(range_ids->Value(3), 6);

  auto tampered = files.front();
  auto descriptor = folly::parseJson(tampered.Get<std::string>(api::kPropertyMetadata));
  descriptor["deletion_file"]["cardinality"] = 99;
  tampered.Set(api::kPropertyMetadata, folly::toJson(descriptor));
  auto invalid = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, tampered,
                                      std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(invalid.ok());
  EXPECT_TRUE(invalid.status().IsInvalid()) << invalid.status().ToString();
}

TEST_F(PaimonIntegrationTest, CorruptDeletionVectorCrcFailsAsInvalid) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1, 5, 9}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  const auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  const auto& deletion = descriptor["deletion_file"];
  const auto path = LocalFilePath(deletion["path"].asString());
  const auto crc_offset = deletion["offset"].asInt() + 4 + deletion["length"].asInt();
  std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
  ASSERT_TRUE(stream.is_open());
  stream.seekg(crc_offset);
  char crc_byte = 0;
  stream.read(&crc_byte, 1);
  ASSERT_EQ(stream.gcount(), 1);
  stream.clear();
  stream.seekp(crc_offset);
  crc_byte ^= 1;
  stream.write(&crc_byte, 1);
  ASSERT_TRUE(stream.good());
  stream.close();

  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsInvalid()) << reader.status().ToString();
  EXPECT_NE(reader.status().ToString().find("CRC mismatch"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, MissingDeletionVectorFileRemainsIOError) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1, 5, 9}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  descriptor["deletion_file"]["path"] = fmt::format("file://{}/missing.dv", table_dir_);
  files.front().Set(api::kPropertyMetadata, folly::toJson(descriptor));

  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsIOError()) << reader.status().ToString();
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(reader.status()), ENOENT);
}

TEST_F(PaimonIntegrationTest, DirectFileFragmentRangeUsesPostDeletionLogicalRows) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1, 5, 9}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(ReadPath(files.front()), "direct-file");

  auto fragment = files.front();
  fragment.start_index = 1;
  fragment.end_index = 5;
  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = {std::move(fragment)};
  auto schema = arrow::schema({arrow::field("id", arrow::int64())});
  ASSERT_AND_ASSIGN(auto reader,
                    api::ColumnGroupReader::create(schema, column_group, {"id"},
                                                   std::make_shared<const api::Properties>(properties_), nullptr));
  ASSERT_EQ(reader->total_rows(), 4);

  std::vector<int64_t> chunk_indices(reader->total_number_of_chunks());
  std::iota(chunk_indices.begin(), chunk_indices.end(), 0);
  ASSERT_AND_ASSIGN(auto batches, reader->get_chunks(chunk_indices, 1));
  std::vector<int64_t> ids;
  for (const auto& batch : batches) {
    auto values = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
    ASSERT_NE(values, nullptr);
    for (int64_t row = 0; row < values->length(); ++row) {
      ids.push_back(values->Value(row));
    }
  }
  EXPECT_EQ(ids, (std::vector<int64_t>{2, 3, 4, 6}));
}

TEST_F(PaimonIntegrationTest, IgnoredPredicatePreservesDirectFileFragmentRange) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "deletion-vector", {1, 5, 9}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  auto fragment = files.front();
  fragment.start_index = 1;
  fragment.end_index = 5;
  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = {std::move(fragment)};
  auto schema = arrow::schema({arrow::field("id", arrow::int64())});
  ASSERT_AND_ASSIGN(auto reader, api::ColumnGroupReader::create(schema, column_group, {"id"},
                                                                std::make_shared<const api::Properties>(properties_),
                                                                nullptr, "id >= 0"));

  ASSERT_EQ(reader->total_number_of_chunks(), 1);
  ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
  const auto& ids = static_cast<const arrow::Int64Array&>(*batch->column(0));
  ASSERT_EQ(ids.length(), 4);
  EXPECT_EQ(ids.Value(0), 2);
  EXPECT_EQ(ids.Value(1), 3);
  EXPECT_EQ(ids.Value(2), 4);
  EXPECT_EQ(ids.Value(3), 6);
}

TEST_F(PaimonIntegrationTest, ExplicitDirectFileRejectsMergeOnRead) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "mor").status());
  auto files = Explore("direct-file");
  ASSERT_FALSE(files.ok());
  EXPECT_NE(files.status().ToString().find("cannot use direct-file"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, AutoUsesDataSplitForMergeOnRead) {
  constexpr uint64_t kRows = 17;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());

  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(ReadPath(files.front()), "data-split");
  uint64_t total_size = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(table_dir_)) {
    if (entry.path().extension() == ".parquet") {
      total_size += entry.file_size();
    }
  }
  ASSERT_GT(total_size, 0);
  EXPECT_FALSE(files.front().properties.contains(api::kPropertyFileSize));
  auto group = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"id"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = files});
  ASSERT_AND_ASSIGN(auto summary, api::Manifest({group}).ComputeSummary());
  EXPECT_EQ(summary.file_size, total_size);
  EXPECT_EQ(summary.file_size_missing_mask, 0);

  // A split's memory belongs to its logical columns, once across all physical files.
  group->columns.push_back("name");
  group->files.front().Set(api::kPropertyFileSize, total_size);
  group->files.front().Set(api::kPropertyColumnUncompressedSizes, R"({"id":136})");
  ASSERT_AND_ASSIGN(auto partial, api::Manifest({group}).ComputeSummary());
  EXPECT_EQ(partial.file_size, total_size);
  EXPECT_EQ(partial.memory_size, 136);
  EXPECT_EQ(partial.memory_size_missing_mask, api::COLUMN_GROUP);
  group->files.front().Set(api::kPropertyColumnUncompressedSizes, R"({"id":136,"name":0})");
  ASSERT_AND_ASSIGN(auto complete, api::Manifest({group}).ComputeSummary());
  EXPECT_EQ(complete.memory_size, 136);
  EXPECT_EQ(complete.memory_size_missing_mask, 0);

  ASSERT_AND_ASSIGN(
      auto reader, FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                        std::make_shared<const api::Properties>(properties_), {"id", "name"}, nullptr));
  int64_t rows = 0;
  ASSERT_AND_ASSIGN(auto groups, reader->get_chunk_metadatas());
  for (size_t group = 0; group < groups.size(); ++group) {
    ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(static_cast<int>(group)));
    auto ids = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
    auto names = std::dynamic_pointer_cast<arrow::StringArray>(batch->column(1));
    ASSERT_NE(ids, nullptr);
    ASSERT_NE(names, nullptr);
    for (int64_t row = 0; row < batch->num_rows(); ++row) {
      const auto id = ids->Value(row);
      const auto multiplier = id < static_cast<int64_t>(kRows / 2) ? 1 : 10;
      EXPECT_EQ(names->GetString(row), fmt::format("row_{}", id * multiplier));
      ++rows;
    }
  }
  EXPECT_EQ(rows, static_cast<int64_t>(kRows));
}

TEST_F(PaimonIntegrationTest, DataSplitSupportsRangeAndCloneReads) {
  constexpr uint64_t kRows = 17;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  ASSERT_AND_ASSIGN(auto range, reader->read_with_range(3, 9));
  ASSERT_AND_ASSIGN(auto range_table, arrow::Table::FromRecordBatchReader(range.get()));
  EXPECT_EQ(range_table->num_rows(), 6);
  for (int64_t row = 0; row < range_table->num_rows(); ++row) {
    ASSERT_AND_ASSIGN(auto scalar, range_table->column(0)->GetScalar(row));
    auto id = std::dynamic_pointer_cast<arrow::Int64Scalar>(scalar);
    ASSERT_NE(id, nullptr);
    EXPECT_EQ(id->value, row + 3);
  }

  ASSERT_AND_ASSIGN(auto clone, reader->clone_reader());
  ASSERT_AND_ASSIGN(auto cloned_head, clone->get_chunk(0));
  EXPECT_EQ(cloned_head->num_rows(), 4);
}

TEST_F(PaimonIntegrationTest, DataSplitLogicalChunkSpansPaimonBatches) {
  constexpr uint64_t kRows = 10000;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "8192"), std::nullopt);

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
  ASSERT_EQ(batch->num_rows(), 8192);
  auto ids = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(0));
  ASSERT_NE(ids, nullptr);
  EXPECT_EQ(ids->Value(0), 0);
  EXPECT_EQ(ids->Value(8191), 8191);
}

TEST_F(PaimonIntegrationTest, DataSplitReadsNonContiguousChunks) {
  constexpr uint64_t kRows = 4096;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "512"), std::nullopt);

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  const std::vector<int> chunks = {0, 2, 4, 6};
  ASSERT_AND_ASSIGN(auto batches, reader->get_chunks(chunks));
  ASSERT_EQ(batches.size(), chunks.size());
  for (size_t index = 0; index < batches.size(); ++index) {
    auto ids = std::dynamic_pointer_cast<arrow::Int64Array>(batches[index]->column(0));
    ASSERT_NE(ids, nullptr);
    ASSERT_EQ(ids->length(), 512);
    EXPECT_EQ(ids->Value(0), chunks[index] * 512);
    EXPECT_EQ(ids->Value(511), chunks[index] * 512 + 511);
  }
}

TEST_F(PaimonIntegrationTest, DataSplitSupportsForwardAndBackwardChunkReads) {
  constexpr uint64_t kRows = 4096;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "512"), std::nullopt);

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  for (auto chunk : {1, 2, 3, 1, 2}) {
    ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(chunk));
    const auto& ids = static_cast<const arrow::Int64Array&>(*batch->column(0));
    ASSERT_EQ(ids.length(), 512);
    EXPECT_EQ(ids.Value(0), chunk * 512);
    EXPECT_EQ(ids.Value(511), chunk * 512 + 511);
  }
}

TEST_F(PaimonIntegrationTest, DataSplitTakeCompactsSparseBatches) {
  constexpr uint64_t kRows = 4096;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  ASSERT_AND_ASSIGN(auto taken, reader->take({0, 2048, 4095}));
  ASSERT_EQ(taken->num_rows(), 3);

  int64_t value_buffer_bytes = 0;
  const auto& id_column = taken->column(0);
  for (const auto& chunk : id_column->chunks()) {
    ASSERT_GE(chunk->data()->buffers.size(), 2);
    ASSERT_NE(chunk->data()->buffers[1], nullptr);
    value_buffer_bytes += chunk->data()->buffers[1]->size();
  }
  EXPECT_LE(value_buffer_bytes, static_cast<int64_t>(3 * sizeof(int64_t)));

  const std::vector<int64_t> expected = {0, 2048, 4095};
  for (int64_t row = 0; row < taken->num_rows(); ++row) {
    ASSERT_AND_ASSIGN(auto scalar, id_column->GetScalar(row));
    ASSERT_NE(std::dynamic_pointer_cast<arrow::Int64Scalar>(scalar), nullptr);
    EXPECT_EQ(std::dynamic_pointer_cast<arrow::Int64Scalar>(scalar)->value, expected[row]);
  }
}

TEST_F(PaimonIntegrationTest, ProjectsReadSchemaParentForDirectFileAndDataSplit) {
  struct TestCase {
    std::string mode;
    std::string format;
    std::string read_path;
  };
  const std::vector<TestCase> cases = {
      {"append", "parquet", "direct-file"},
      {"append", "vortex", "direct-file"},
      {"mor", "parquet", "data-split"},
  };

  for (const auto& test_case : cases) {
    SCOPED_TRACE(fmt::format("mode={}, format={}", test_case.mode, test_case.format));
    table_dir_ = fmt::format("/tmp/milvus-storage-paimon-projection-{}-{}", test_case.mode, test_case.format);
    std::filesystem::remove_all(table_dir_);
    FilesystemCache::getInstance().clean();
    ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 17, test_case.mode, {}, test_case.format).status());
    ASSERT_AND_ASSIGN(auto files, Explore("auto"));
    ASSERT_FALSE(files.empty());
    EXPECT_EQ(ReadPath(files.front()), test_case.read_path);

    auto read_schema = arrow::schema({arrow::field("id", arrow::int64()), arrow::field("name", arrow::utf8()),
                                      arrow::field("value", arrow::float64())});
    ASSERT_AND_ASSIGN(auto reader, FormatReader::create(read_schema, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                                        std::make_shared<const api::Properties>(properties_),
                                                        {"name", "id"}, nullptr));
    ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
    EXPECT_EQ(batch->schema()->field_names(), (std::vector<std::string>{"name", "id"}));
    ASSERT_GT(batch->num_rows(), 0);
    auto names = std::dynamic_pointer_cast<arrow::StringArray>(batch->column(0));
    auto ids = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(1));
    ASSERT_NE(names, nullptr);
    ASSERT_NE(ids, nullptr);
    EXPECT_EQ(names->GetString(0), "row_0");
    EXPECT_EQ(ids->Value(0), 0);

    ASSERT_AND_ASSIGN(auto taken, reader->take({0}));
    EXPECT_EQ(taken->schema()->field_names(), (std::vector<std::string>{"name", "id"}));
    auto taken_names = std::dynamic_pointer_cast<arrow::StringArray>(taken->column(0)->chunk(0));
    auto taken_ids = std::dynamic_pointer_cast<arrow::Int64Array>(taken->column(1)->chunk(0));
    ASSERT_NE(taken_names, nullptr);
    ASSERT_NE(taken_ids, nullptr);
    EXPECT_EQ(taken_names->GetString(0), "row_0");
    EXPECT_EQ(taken_ids->Value(0), 0);
    std::filesystem::remove_all(table_dir_);
  }
}

TEST_F(PaimonIntegrationTest, DataSplitHonorsReadSchemaForTakeAndRange) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 17, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  auto read_schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(read_schema, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));

  ASSERT_AND_ASSIGN(auto taken, reader->take({0, 8, 16}));
  EXPECT_TRUE(taken->schema()->Equals(*read_schema));
  ASSERT_EQ(taken->num_rows(), 3);

  ASSERT_AND_ASSIGN(auto range, reader->read_with_range(3, 9));
  ASSERT_AND_ASSIGN(auto range_table, arrow::Table::FromRecordBatchReader(range.get()));
  EXPECT_TRUE(range_table->schema()->Equals(*read_schema));
  EXPECT_EQ(range_table->num_rows(), 6);

  auto incompatible_schema = arrow::schema({arrow::field("id", arrow::int32())});
  ASSERT_AND_ASSIGN(auto incompatible_reader,
                    FormatReader::create(incompatible_schema, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
  auto incompatible = incompatible_reader->take({0});
  ASSERT_FALSE(incompatible.ok());
  EXPECT_TRUE(incompatible.status().IsInvalid()) << incompatible.status().ToString();
  EXPECT_NE(incompatible.status().ToString().find("schema mismatch"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, AsyncDataSplitChunksSpanSourceBatches) {
  constexpr uint64_t kRows = 10000;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "mor").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "8192"), std::nullopt);

  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->push_back(std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"id"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = {files.front()}}));
  auto schema = arrow::schema({arrow::field("id", arrow::int64())});
  auto reader =
      api::Reader::create(column_groups, schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));

  const std::vector<int64_t> chunks = {0, 1};
  ASSERT_AND_ASSIGN(auto batches, std::move(chunk_reader->get_chunks_async(chunks, 8)).get());
  ASSERT_EQ(batches.size(), chunks.size());
  for (size_t index = 0; index < batches.size(); ++index) {
    auto ids = std::dynamic_pointer_cast<arrow::Int64Array>(batches[index]->column(0));
    ASSERT_NE(ids, nullptr);
    const int64_t expected_rows = index == 0 ? 8192 : 1808;
    ASSERT_EQ(ids->length(), expected_rows);
    EXPECT_EQ(ids->Value(0), chunks[index] * 8192);
    EXPECT_EQ(ids->Value(expected_rows - 1), chunks[index] * 8192 + expected_rows - 1);
  }
}

TEST_F(PaimonIntegrationTest, MalformedDataSplitDescriptorFailsAsInvalid) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "append").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);

  auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  descriptor["read_path"] = "data-split";
  files.front().Set(api::kPropertyMetadata, folly::toJson(descriptor));
  auto group = std::make_shared<api::ColumnGroup>(
      api::ColumnGroup{.columns = {"id"}, .format = LOON_FORMAT_PAIMON_TABLE, .files = files});
  EXPECT_TRUE(api::Manifest({group}).ComputeSummary().status().IsInvalid());
  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsInvalid()) << reader.status().ToString();
}

TEST_F(PaimonIntegrationTest, ZeroRowDataSplitDescriptorFailsAsInvalid) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 10, "append").status());
  ASSERT_AND_ASSIGN(auto files, Explore("data-split"));
  ASSERT_EQ(files.size(), 1);

  auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  descriptor["record_count"] = 0;
  files.front().Set(api::kPropertyMetadata, folly::toJson(descriptor));
  auto reader = FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                     std::make_shared<const api::Properties>(properties_), {"id"}, nullptr);
  ASSERT_FALSE(reader.ok());
  EXPECT_TRUE(reader.status().IsInvalid()) << reader.status().ToString();
  EXPECT_NE(reader.status().ToString().find("zero record_count"), std::string::npos);
}

TEST_F(PaimonIntegrationTest, FullyDeletedTableProducesNoEntries) {
  constexpr uint64_t kRows = 6;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "deletion-vector", {0, 1, 2, 3, 4, 5}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  EXPECT_TRUE(files.empty());
}

TEST_F(PaimonIntegrationTest, FullyDeletedTrailingRowGroupIsNotExposedAsChunk) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 12, "deletion-vector", {8, 9, 10, 11}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  const auto path = LocalFilePath(files.front().path);
  ASSERT_STATUS_OK(RewriteParquetWithRowGroups(path, 4, 3));
  // Explore recorded the original file size, so refresh it after rewriting the row groups.
  files.front().Set(api::kPropertyFileSize, std::filesystem::file_size(path));

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = files;
  auto schema = arrow::schema({arrow::field("id", arrow::int64())});
  ASSERT_AND_ASSIGN(auto reader,
                    api::ColumnGroupReader::create(schema, column_group, {"id"},
                                                   std::make_shared<const api::Properties>(properties_), nullptr));
  ASSERT_EQ(reader->total_number_of_chunks(), 2);

  ASSERT_AND_ASSIGN(auto batches, reader->get_chunks({0, 1}, 1));
  std::vector<int64_t> ids;
  for (const auto& batch : batches) {
    const auto& values = static_cast<const arrow::Int64Array&>(*batch->column(0));
    for (int64_t row = 0; row < values.length(); ++row) {
      ids.push_back(values.Value(row));
    }
  }
  EXPECT_EQ(ids, (std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7}));
}

TEST_F(PaimonIntegrationTest, MissingTableFailsAndWriterIsReadOnly) {
  table_dir_ += "-missing";
  auto files = Explore("auto");
  ASSERT_FALSE(files.ok());

  ASSERT_AND_ASSIGN(auto* format, Format::get(LOON_FORMAT_PAIMON_TABLE));
  auto writer = format->create_writer(nullptr, arrow::schema({arrow::field("id", arrow::int64())}), "unused", "unused",
                                      std::make_shared<const api::Properties>(properties_));
  ASSERT_FALSE(writer.ok());
  EXPECT_TRUE(writer.status().IsNotImplemented());
}

TEST_F(PaimonIntegrationTest, PlanningRejectsInvalidFilesystemOptions) {
  auto filesystem = std::make_shared<PaimonTestFileSystem>();
  const paimon::StorageOptions options{{"milvus_fs_is_local", "false"}, {"milvus_fs_bucket", "bucket"}};
  auto before = filesystem->opens.load();
  for (const auto* prefix : {"s3://other", "cos://other", "cosn://bucket", "tc://bucket"}) {
    const auto result = paimon::PlanFiles(std::string(prefix) + table_dir_, -1, "auto", filesystem, options);
    EXPECT_TRUE(result.status().IsInvalid()) << prefix << ": " << result.status().ToString();
  }
  EXPECT_EQ(filesystem->opens.load(), before);
  auto secret_options = options;
  secret_options["s3.secret-key"] = "must-not-be-logged";
  auto rejected = paimon::PlanFiles("s3://bucket" + table_dir_, -1, "auto", filesystem, secret_options);
  EXPECT_TRUE(rejected.status().IsInvalid());
  EXPECT_EQ(rejected.status().ToString().find("must-not-be-logged"), std::string::npos);
  EXPECT_EQ(filesystem->opens.load(), before);
}

TEST_F(PaimonIntegrationTest, EscapedPathsSurvivePlanningAndReads) {
  const auto table_path = table_dir_ + "/p=a%2Fb%25c%3Dd%252Fe/中文 空格";
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_path, 12, "deletion-vector", {1, 5, 9}).status());
  auto filesystem = std::make_shared<PaimonTestFileSystem>();
  for (const auto& prefix : {"file://", "s3://bucket", "oss://bucket", "cos://bucket", "gs://bucket",
                             "abfss://bucket@account.dfs.core.windows.net"}) {
    SCOPED_TRACE(prefix);
    const paimon::StorageOptions options =
        std::string(prefix) == "file://"
            ? paimon::StorageOptions{{"milvus_fs_is_local", "true"}, {"milvus_fs_root_path", "/"}}
            : paimon::StorageOptions{{"milvus_fs_is_local", "false"}, {"milvus_fs_bucket", "bucket"}};
    const auto location = std::string(prefix) + table_path;
    ASSERT_AND_ASSIGN(auto files, paimon::PlanFiles(location, -1, "direct-file", filesystem, options));
    ASSERT_EQ(files.size(), 1);
    auto descriptor = folly::parseJson(files.front().metadata_json);
    EXPECT_EQ(descriptor["record_count"].asInt(), 9);
    const auto& deletion = descriptor["deletion_file"];
    auto before = filesystem->opens.load();
    ASSERT_AND_ASSIGN(auto positions, paimon::ReadDeletionVector(deletion["path"].asString(), files.front().path,
                                                                 deletion["offset"].asInt(), deletion["length"].asInt(),
                                                                 3, filesystem, options));
    EXPECT_EQ(positions, (std::vector<uint64_t>{1, 5, 9}));
    EXPECT_GT(filesystem->opens.load(), before);

    ASSERT_AND_ASSIGN(files, paimon::PlanFiles(location, -1, "data-split", filesystem, options));
    ASSERT_EQ(files.size(), 1);
    ASSERT_AND_ASSIGN(auto reader, paimon::BlockingPaimonDataSplitReader::Open(files.front().metadata_json, location,
                                                                               filesystem, options));
    ASSERT_AND_ASSIGN(auto stream, reader->OpenStream({"id"}));
    ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
    ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
    EXPECT_EQ(table->num_rows(), 9);
  }
}

TEST_F(PaimonIntegrationTest, DeletionVectorCannotChangeDataFileBinding) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 12, "deletion-vector", {1, 5, 9}).status());
  auto filesystem = std::make_shared<PaimonTestFileSystem>();
  const paimon::StorageOptions options{{"milvus_fs_is_local", "false"}, {"milvus_fs_bucket", "bucket"}};
  ASSERT_AND_ASSIGN(auto files, paimon::PlanFiles("s3://bucket" + table_dir_, -1, "direct-file", filesystem, options));
  ASSERT_EQ(files.size(), 1);
  const auto descriptor = folly::parseJson(files.front().metadata_json);
  const auto& deletion = descriptor["deletion_file"];
  const auto path = deletion["path"].asString();
  ASSERT_EQ(path.rfind("s3://bucket/", 0), 0);
  const auto key = path.substr(std::string("s3://bucket").size());
  // These URIs address the same local fixture if the binding is not checked.
  for (const auto& prefix : {"gs://bucket", "oss://bucket", "cos://bucket", "s3://other", "file://"}) {
    SCOPED_TRACE(prefix);
    const auto before = filesystem->opens.load();
    const auto result =
        paimon::ReadDeletionVector(std::string(prefix) + key, files.front().path, deletion["offset"].asInt(),
                                   deletion["length"].asInt(), 3, filesystem, options);
    EXPECT_TRUE(result.status().IsInvalid()) << result.status().ToString();
    EXPECT_EQ(filesystem->opens.load(), before);
  }
  ASSERT_AND_ASSIGN(auto positions,
                    paimon::ReadDeletionVector("s3a://bucket" + key, files.front().path, deletion["offset"].asInt(),
                                               deletion["length"].asInt(), 3, filesystem, options));
  EXPECT_EQ(positions, (std::vector<uint64_t>{1, 5, 9}));
}

TEST_F(PaimonIntegrationTest, EscapedPathsSurviveFormatExploreAndReads) {
  ASSERT_AND_ASSIGN(auto* format, Format::get(LOON_FORMAT_PAIMON_TABLE));
  for (const auto& data_format : {"parquet", "vortex"}) {
    const auto path = table_dir_ + "/p=a%2Fb%25c%3Dd%252Fe/中文 空格/" + data_format;
    ASSERT_STATUS_OK(paimon::CreateTestTable(path, 12, "deletion-vector", {1, 5, 9}, data_format).status());
    ASSERT_AND_ASSIGN(auto uri, arrow::util::UriFromAbsolutePath(path));
    for (const auto& location : {path, uri}) {
      auto group = std::make_shared<api::ColumnGroup>();
      group->format = LOON_FORMAT_PAIMON_TABLE;
      group->columns = {"id"};
      for (const auto& mode : {"direct-file", "data-split"}) {
        SCOPED_TRACE(location + ": " + mode);
        ASSERT_EQ(api::SetValue(properties_, PROPERTY_PAIMON_SCAN_MODE, mode), std::nullopt);
        ASSERT_AND_ASSIGN(auto files, format->explore(location, std::make_shared<const api::Properties>(properties_)));
        ASSERT_EQ(files.size(), 1);
        EXPECT_EQ(ReadPath(files.front()), mode);
        group->files.push_back(files.front());
        ASSERT_AND_ASSIGN(auto summary, api::Manifest({group}).ComputeSummary());
        EXPECT_EQ(summary.file_size, std::filesystem::file_size(LocalFilePath(group->files.front().path)));
        ASSERT_AND_ASSIGN(auto reader,
                          format->create_reader(nullptr, files.front(),
                                                std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
        ASSERT_AND_ASSIGN(auto stream, reader->read_with_range(0, 9));
        ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(stream.get()));
        const std::vector<int64_t> expected{0, 2, 3, 4, 6, 7, 8, 10, 11};
        ASSERT_EQ(table->num_rows(), expected.size());
        for (int64_t row = 0; row < table->num_rows(); ++row) {
          ASSERT_AND_ASSIGN(auto value, table->column(0)->GetScalar(row));
          EXPECT_TRUE(value->Equals(arrow::Int64Scalar(expected[row])));
        }
        ASSERT_AND_ASSIGN(auto taken, reader->take({1, 8}));
        ASSERT_EQ(taken->num_rows(), 2);
        ASSERT_AND_ASSIGN(auto first, taken->column(0)->GetScalar(0));
        ASSERT_AND_ASSIGN(auto last, taken->column(0)->GetScalar(1));
        EXPECT_TRUE(first->Equals(arrow::Int64Scalar(2)));
        EXPECT_TRUE(last->Equals(arrow::Int64Scalar(11)));
      }
    }
  }
}

TEST_F(PaimonIntegrationTest, CloudManifestPathsSurviveDirectFileReaderResolution) {
  const auto path = table_dir_ + "/p=a%2Fb%25c%3Dd%252Fe/中文 空格";
  ASSERT_STATUS_OK(paimon::CreateTestTable(path, 12, "append").status());
  auto filesystem = std::make_shared<PaimonTestFileSystem>();
  const paimon::StorageOptions options{{"milvus_fs_is_local", "false"}, {"milvus_fs_bucket", "bucket"}};
  // Exercise the same URI conversion/cache resolution as explore -> reader,
  // routing the resulting extfs entry to local fixture files.
  properties_["extfs.test.storage_type"] = std::string("local");
  properties_["extfs.test.root_path"] = std::string("/");
  properties_["extfs.test.bucket_name"] = std::string("bucket");
  int manifest_id = 0;
  for (const auto& prefix :
       {"s3://bucket", "oss://bucket", "cos://bucket", "gs://bucket", "abfss://bucket@account.dfs.core.windows.net"}) {
    SCOPED_TRACE(prefix);
    auto before = filesystem->opens.load();
    ASSERT_AND_ASSIGN(auto files,
                      paimon::PlanFiles(std::string(prefix) + path, -1, "direct-file", filesystem, options));
    ASSERT_EQ(files.size(), 1);
    EXPECT_GT(filesystem->opens.load(), before);
    EXPECT_EQ(folly::parseJson(files.front().metadata_json)["record_count"].asInt(), 12);
    for (const auto& address : {"endpoint", ""}) {
      SCOPED_TRACE(address);
      properties_["extfs.test.address"] = std::string(address);
      api::ColumnGroupFile file{paimon::ToMilvusUri(files.front().path, address), 0, 12, {}};
      file.Set(api::kPropertyMetadata, files.front().metadata_json);
      if (std::string(address).empty()) {
        EXPECT_NE(file.path.find(":///bucket/"), std::string::npos);
      }
      auto group = std::make_shared<api::ColumnGroup>();
      group->columns = {"id"};
      group->format = LOON_FORMAT_PAIMON_TABLE;
      group->files = {file};
      const auto manifest_path = table_dir_ + "/manifest-" + std::to_string(manifest_id++) + ".avro";
      ASSERT_STATUS_OK(api::Manifest::WriteTo(filesystem, manifest_path, api::Manifest({group})));
      api::Manifest::CleanCache();
      ASSERT_AND_ASSIGN(auto manifest, api::Manifest::ReadFrom(filesystem, manifest_path));
      const auto& restored = manifest->columnGroups().front()->files.front();
      EXPECT_EQ(restored.path, file.path);
      EXPECT_EQ(restored.properties, file.properties);
      ASSERT_AND_ASSIGN(auto reader,
                        FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, restored,
                                             std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));
      ASSERT_AND_ASSIGN(auto taken, reader->take({0, 11}));
      ASSERT_EQ(taken->num_rows(), 2);
      ASSERT_AND_ASSIGN(auto last, taken->column(0)->GetScalar(1));
      EXPECT_TRUE(last->Equals(arrow::Int64Scalar(11)));
    }
  }
}

TEST_F(PaimonIntegrationTest, DataSplitStreamRetainsSuppliedFilesystem) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 17, "mor").status());
  auto filesystem = std::make_shared<PaimonTestFileSystem>();
  std::weak_ptr<PaimonTestFileSystem> lease = filesystem;
  const paimon::StorageOptions options{{"milvus_fs_is_local", "false"}, {"milvus_fs_bucket", "bucket"}};
  auto location = "oss://bucket" + table_dir_;
  ASSERT_AND_ASSIGN(auto files, paimon::PlanFiles(location, -1, "auto", filesystem, options));
  ASSERT_EQ(files.size(), 1);
  ASSERT_AND_ASSIGN(auto reader, paimon::BlockingPaimonDataSplitReader::Open(files.front().metadata_json, location,
                                                                             filesystem, options));
  ASSERT_AND_ASSIGN(auto stream, reader->OpenStream({"id"}));
  filesystem.reset();
  reader.reset();
  EXPECT_FALSE(lease.expired());
  ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
  ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
  EXPECT_EQ(table->num_rows(), 17);
  EXPECT_EQ(table->num_columns(), 1);
}

TEST_F(PaimonIntegrationTest, DataSplitStreamDisablesTalonAfterTableMetadataOpen) {
  const std::string bucket = "bucket";
  const auto local_table = table_dir_ + "/" + bucket + "/table";
  ASSERT_STATUS_OK(paimon::CreateTestTable(local_table, 17, "mor").status());

  auto raw_origin = std::make_shared<FileSystemProxy>(table_dir_, std::make_shared<arrow::fs::LocalFileSystem>());
  const paimon::StorageOptions options{{"milvus_fs_is_local", "false"}, {"milvus_fs_bucket", bucket}};
  const auto location = "oss://" + bucket + "/table";
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.bucket_name = bucket;
  config.talon_mode = TalonMode::Full;
  config.talon_coordinator = "127.0.0.1:0";
  ASSERT_AND_ASSIGN(auto talon, TalonFileSystemProducer(config, raw_origin).Make());
  auto filesystem = std::make_shared<FileSystemProxy>(bucket, std::move(talon));
  ASSERT_AND_ASSIGN(auto files, paimon::PlanFiles(location, -1, "auto", filesystem, options));
  ASSERT_EQ(files.size(), 1);

  ASSERT_STATUS_OK(paimon::CreateTestTable(local_table + "-dv", 10, "deletion-vector", {1, 5, 9}).status());
  ASSERT_AND_ASSIGN(auto direct_files, paimon::PlanFiles(location + "-dv", -1, "direct-file", filesystem, options));
  ASSERT_EQ(direct_files.size(), 1);
  const auto deletion = folly::parseJson(direct_files.front().metadata_json)["deletion_file"];

  for (const bool talon_open_only : {false, true}) {
    SCOPED_TRACE(talon_open_only);
    config.talon_open_only = talon_open_only;
    ASSERT_AND_ASSIGN(auto read_talon, TalonFileSystemProducer(config, raw_origin).Make());
    auto read_fs = std::make_shared<FileSystemProxy>(bucket, std::move(read_talon));
    ASSERT_AND_ASSIGN(auto metrics, read_fs->GetMetrics(kTalonMetricsSource));
    ASSERT_NE(metrics, nullptr);
    const auto before_open = metrics->GetReadCount();
    ASSERT_AND_ASSIGN(auto reader, paimon::BlockingPaimonDataSplitReader::Open(files.front().metadata_json, location,
                                                                               read_fs, options));
    const auto after_open = metrics->GetReadCount();
    ASSERT_GT(after_open, before_open);
    ASSERT_AND_ASSIGN(auto stream, reader->OpenStream({"id"}));
    ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
    ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
    EXPECT_EQ(table->num_rows(), 17);
    EXPECT_EQ(table->num_columns(), 1);
    EXPECT_EQ(metrics->GetReadCount() == after_open, talon_open_only);

    // Deletion vectors are data even when fetched while loading file metadata.
    const auto before_deletes = metrics->GetReadCount();
    ASSERT_AND_ASSIGN(auto positions, paimon::ReadDeletionVector(deletion["path"].asString(), direct_files.front().path,
                                                                 deletion["offset"].asInt(), deletion["length"].asInt(),
                                                                 deletion["cardinality"].asInt(), read_fs, options));
    EXPECT_EQ(positions, (std::vector<uint64_t>{1, 5, 9}));
    EXPECT_EQ(metrics->GetReadCount() == before_deletes, talon_open_only);
  }
}

TEST_F(PaimonIntegrationTest, PlanningPreservesFilesystemStatusDetails) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 12, "append").status());
  auto filesystem = std::make_shared<PaimonTestFileSystem>();
  const paimon::StorageOptions options{{"milvus_fs_is_local", "true"}, {"milvus_fs_root_path", "/"}};
  filesystem->failure = MakeExtendError(ExtendStatusCode::StorageTransientThrottling, "injected", "injected");
  auto result = paimon::PlanFiles(table_dir_, -1, "auto", filesystem, options);
  auto detail = ExtendStatusDetail::UnwrapStatus(result.status());
  ASSERT_NE(detail, nullptr) << result.status().ToString();
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientThrottling);
  filesystem->failure =
      arrow::Status::IOError("injected permission error").WithDetail(arrow::internal::StatusDetailFromErrno(EACCES));
  result = paimon::PlanFiles(table_dir_, -1, "auto", filesystem, options);
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(result.status()), EACCES) << result.status().ToString();
}

TEST(PaimonBridgeErrorClassification, StreamReaderPreservesFilesystemStatus) {
  auto message = std::string(kFFIErrorCodeMarker) + std::to_string(LOON_PERMISSION_DENIED) + "; permission denied";
  auto inner = std::make_shared<FailingRecordBatchReader>(arrow::Status::IOError(message));
  auto reader = paimon::internal::WrapPaimonRecordBatchReader(inner, arrow::schema({}));
  std::shared_ptr<arrow::RecordBatch> batch;
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(reader->ReadNext(&batch)), EACCES);
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(reader->Close()), EACCES);
}

TEST(PaimonBridgeErrorClassification, MarkersMapToArrowStatuses) {
  EXPECT_TRUE(paimon::MakePaimonBridgeErrorStatus("[paimon:error=invalid] invalid metadata").IsInvalid());
  EXPECT_TRUE(paimon::MakePaimonBridgeErrorStatus("[paimon:error=not-implemented] direct-file does not support orc")
                  .IsNotImplemented());

  auto not_found = paimon::MakePaimonBridgeErrorStatus("[paimon:error=not-found] missing object");
  EXPECT_TRUE(not_found.IsIOError());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(not_found), ENOENT);

  auto transient = paimon::MakePaimonBridgeErrorStatus("[paimon:error=transient-throttling] object store rate limit");
  auto detail = ExtendStatusDetail::UnwrapStatus(transient);
  ASSERT_NE(detail, nullptr);
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientThrottling);

  transient = paimon::MakePaimonBridgeErrorStatus("[paimon:error=transient-service] object store unavailable");
  detail = ExtendStatusDetail::UnwrapStatus(transient);
  ASSERT_NE(detail, nullptr);
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientService);

  EXPECT_TRUE(paimon::MakePaimonBridgeErrorStatus("unclassified storage failure").IsIOError());
}

TEST(PaimonBridgeErrorClassification, StreamReaderTranslatesReadNextNotFound) {
  auto inner =
      std::make_shared<FailingRecordBatchReader>(arrow::Status::IOError("[paimon:error=not-found] missing object"));
  auto reader = paimon::internal::WrapPaimonRecordBatchReader(std::move(inner), arrow::schema({}));

  std::shared_ptr<arrow::RecordBatch> batch;
  auto status = reader->ReadNext(&batch);

  EXPECT_TRUE(status.IsIOError()) << status.ToString();
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
  EXPECT_EQ(status.ToString().find("[paimon:error="), std::string::npos);
}

TEST(PaimonBridgeErrorClassification, StreamReaderTranslatesReadNextThrottling) {
  auto inner = std::make_shared<FailingRecordBatchReader>(
      arrow::Status::IOError("[paimon:error=transient-throttling] object store rate limit"));
  auto reader = paimon::internal::WrapPaimonRecordBatchReader(std::move(inner), arrow::schema({}));

  std::shared_ptr<arrow::RecordBatch> batch;
  auto status = reader->ReadNext(&batch);

  auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr) << status.ToString();
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientThrottling);
  EXPECT_TRUE(detail->retryable());
  EXPECT_EQ(status.ToString().find("[paimon:error="), std::string::npos);
}

TEST_F(PaimonIntegrationTest, DataSplitMissingObjectPreservesErrno) {
  constexpr uint64_t kRows = 12;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "append").status());

  ASSERT_AND_ASSIGN(auto files, Explore("data-split"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_AND_ASSIGN(auto reader,
                    FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, files.front(),
                                         std::make_shared<const api::Properties>(properties_), {"id"}, nullptr));

  // Delete before opening the stream so the assertion is independent of
  // paimon-rust's eager/lazy open behavior and POSIX unlink semantics.
  size_t removed_files = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(table_dir_)) {
    if (entry.is_regular_file() && entry.path().extension() == ".parquet") {
      ASSERT_TRUE(std::filesystem::remove(entry.path()));
      ++removed_files;
    }
  }
  ASSERT_GT(removed_files, 0);

  auto stream = reader->read_with_range(0, kRows);
  arrow::Status status;
  if (!stream.ok()) {
    status = stream.status();
  } else {
    auto stream_reader = stream.ValueOrDie();
    std::shared_ptr<arrow::RecordBatch> batch;
    do {
      status = stream_reader->ReadNext(&batch);
    } while (status.ok() && batch);
  }

  ASSERT_FALSE(status.ok());
  EXPECT_TRUE(status.IsIOError()) << status.ToString();
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
  EXPECT_EQ(status.ToString().find("[paimon:error="), std::string::npos);
}

TEST_F(PaimonIntegrationTest, MissingPinnedSnapshotFailsPlanAsInvalidWithRefresh) {
  ASSERT_AND_ASSIGN(auto snapshot_id, paimon::CreateTestTable(table_dir_, 10, "append"));
  ASSERT_EQ(
      api::SetValue(properties_, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID, std::to_string(snapshot_id + 1000).c_str()),
      std::nullopt);

  auto files = Explore("auto");
  ASSERT_FALSE(files.ok());
  EXPECT_TRUE(files.status().IsInvalid()) << files.status().ToString();
  const auto message = files.status().ToString();
  EXPECT_NE(message.find("required metadata"), std::string::npos) << message;
  EXPECT_NE(message.find("was not found"), std::string::npos) << message;
  EXPECT_NE(message.find("refresh the external collection"), std::string::npos) << message;
}

TEST_F(PaimonIntegrationTest, VortexWithoutMemoryStatisticsReturnsNotImplemented) {
  constexpr uint64_t kRows = 17;
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, kRows, "append", {}, "vortex").status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(ReadPath(files.front()), "direct-file");

  const auto descriptor = folly::parseJson(files.front().Get<std::string>(api::kPropertyMetadata));
  EXPECT_EQ(descriptor.count("estimated_bytes"), 0);

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id", "name"};
  column_group->format = LOON_FORMAT_PAIMON_TABLE;
  column_group->files = files;
  auto schema = arrow::schema({arrow::field("id", arrow::int64()), arrow::field("name", arrow::utf8())});
  ASSERT_AND_ASSIGN(auto reader,
                    api::ColumnGroupReader::create(schema, column_group, {"id", "name"},
                                                   std::make_shared<const api::Properties>(properties_), nullptr));
  ASSERT_GT(reader->total_number_of_chunks(), 0);
  auto estimate = reader->get_chunk_estimated_size(0);
  EXPECT_TRUE(estimate.status().IsNotImplemented()) << estimate.status().ToString();
}

TEST_F(PaimonIntegrationTest, RustParquetBackendReadsDirectParquetAndIsolatesCache) {
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_dir_, 12, "deletion-vector", {2, 7}).status());
  ASSERT_AND_ASSIGN(auto files, Explore("auto"));
  ASSERT_EQ(files.size(), 1u);
  ASSERT_EQ(ReadPath(files.front()), "direct-file");

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(api::SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(api::SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);

  using Trait = paimon::PaimonFormatReader::MetaTrait;
  EXPECT_EQ(Trait::cache_key(files.front()), Trait::cache_key(files.front(), cpp_props));
  EXPECT_NE(Trait::cache_key(files.front(), cpp_props), Trait::cache_key(files.front(), rust_props));

  ASSERT_AND_ASSIGN(auto cpp_meta, Trait::load_metadata(files.front(), cpp_props, nullptr));
  ASSERT_AND_ASSIGN(auto rust_meta, Trait::load_metadata(files.front(), rust_props, nullptr));
  EXPECT_TRUE(std::holds_alternative<parquet::ParquetFormatReader::MetaTrait::MetadataPtr>(
      cpp_meta->payload.direct_file_metadata));
  EXPECT_TRUE(std::holds_alternative<parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr>(
      rust_meta->payload.direct_file_metadata));
  ASSERT_AND_ASSIGN(auto cpp_reader, Trait::create_from_metadata(cpp_meta, files.front(), nullptr, {"id"}, ""));
  ASSERT_AND_ASSIGN(auto rust_reader, Trait::create_from_metadata(rust_meta, files.front(), nullptr, {"id"}, ""));

  ASSERT_AND_ASSIGN(auto cpp_chunk, cpp_reader->get_chunk(0));
  ASSERT_AND_ASSIGN(auto rust_chunk, rust_reader->get_chunk(0));
  EXPECT_EQ(rust_chunk->num_rows(), 10);
  EXPECT_TRUE(rust_chunk->Equals(*cpp_chunk));

  ASSERT_AND_ASSIGN(auto cloned, rust_reader->clone_reader());
  ASSERT_AND_ASSIGN(auto cloned_take, cloned->take({0, 5, 9}));
  ASSERT_AND_ASSIGN(auto cpp_take, cpp_reader->take({0, 5, 9}));
  EXPECT_TRUE(cloned_take->Equals(*cpp_take));
}

}  // namespace
}  // namespace milvus_storage::test
