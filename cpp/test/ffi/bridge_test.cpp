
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
#include <limits>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <random>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_internal/bridge.h"
#include "test_env.h"

namespace milvus_storage::test {

using namespace milvus_storage::api;

class BridgeTest : public ::testing::Test {};

TEST_F(BridgeTest, CreateColumnGroupsCopiesFileProperties) {
  const char* columns[] = {"id", "value"};
  char path[] = "table/data.parquet";
  char* paths[] = {path, path, path};
  int64_t starts[] = {0, 10, 20};
  int64_t ends[] = {10, 20, 25};
  char version[] = "42";
  char metadata[] = R"({"delete_files":["deletes.parquet"]})";
  LoonProperty first[] = {{const_cast<char*>("dataset_version"), version}};
  LoonProperty second[] = {{const_cast<char*>("metadata"), metadata},
                           {const_cast<char*>("empty"), const_cast<char*>("")}};
  LoonProperties properties[] = {{first, 1}, {second, 2}, {nullptr, 0}};
  LoonColumnGroups* groups = nullptr;
  auto result = loon_column_groups_create(columns, 2, const_cast<char*>("iceberg-table"), paths, starts, ends,
                                          properties, 3, &groups);
  ASSERT_EQ(result.err_code, loon_errcode_success) << result.message;
  std::unique_ptr<LoonColumnGroups, decltype(&loon_column_groups_destroy)> owned(groups, loon_column_groups_destroy);
  // The result must survive reuse of every caller-owned input buffer.
  path[0] = 'X';
  version[0] = '9';
  metadata[0] = 'X';
  ColumnGroups imported;
  ASSERT_STATUS_OK(column_groups_import(groups, &imported));
  ASSERT_EQ(imported.size(), 1);
  const auto& group = *imported[0];
  EXPECT_EQ(group.columns, (std::vector<std::string>{"id", "value"}));
  EXPECT_EQ(group.format, "iceberg-table");
  ASSERT_EQ(group.files.size(), 3);
  for (size_t i = 0; i < group.files.size(); ++i) {
    EXPECT_EQ(group.files[i].path, "table/data.parquet");
    EXPECT_EQ(group.files[i].start_index, starts[i]);
    EXPECT_EQ(group.files[i].end_index, ends[i]);
  }
  EXPECT_EQ(group.files[0].properties, (std::unordered_map<std::string, std::string>{{"dataset_version", "42"}}));
  EXPECT_EQ(group.files[1].properties, (std::unordered_map<std::string, std::string>{
                                           {"metadata", R"({"delete_files":["deletes.parquet"]})"}, {"empty", ""}}));
  EXPECT_TRUE(group.files[2].properties.empty());
}

TEST_F(BridgeTest, CreateColumnGroupsWithoutFileProperties) {
  const char* columns[] = {"id"};
  char* paths[] = {const_cast<char*>("file.parquet")};
  int64_t starts[] = {3};
  int64_t ends[] = {9};
  const LoonProperties empty_properties{nullptr, 0};
  for (const auto* properties : {static_cast<const LoonProperties*>(nullptr), &empty_properties}) {
    LoonColumnGroups* groups = nullptr;
    auto result = loon_column_groups_create(columns, 1, const_cast<char*>("parquet"), paths, starts, ends, properties,
                                            1, &groups);
    ASSERT_EQ(result.err_code, loon_errcode_success) << result.message;
    std::unique_ptr<LoonColumnGroups, decltype(&loon_column_groups_destroy)> owned(groups, loon_column_groups_destroy);
    ColumnGroups imported;
    ASSERT_STATUS_OK(column_groups_import(groups, &imported));
    ASSERT_EQ(imported.size(), 1);
    ASSERT_EQ(imported[0]->files.size(), 1);
    EXPECT_EQ(imported[0]->files[0].start_index, 3);
    EXPECT_EQ(imported[0]->files[0].end_index, 9);
    EXPECT_TRUE(imported[0]->files[0].properties.empty());
  }
}

TEST_F(BridgeTest, CreateColumnGroupsRejectsInvalidFileProperties) {
  const char* columns[] = {"id"};
  char* paths[] = {const_cast<char*>("file.parquet")};
  int64_t starts[] = {0};
  int64_t ends[] = {10};
  LoonProperty no_key{nullptr, const_cast<char*>("value")};
  LoonProperty no_value{const_cast<char*>("key"), nullptr};
  for (const auto properties : {LoonProperties{nullptr, 1}, LoonProperties{&no_key, 1}, LoonProperties{&no_value, 1}}) {
    LoonColumnGroups* groups = nullptr;
    auto result = loon_column_groups_create(columns, 1, const_cast<char*>("parquet"), paths, starts, ends, &properties,
                                            1, &groups);
    EXPECT_EQ(result.err_code, loon_errcode_invalid_args);
    EXPECT_EQ(groups, nullptr);
    loon_ffi_free_result(&result);
    loon_column_groups_destroy(groups);
  }
}

TEST_F(BridgeTest, ExportImportColumnGroups) {
  // create column groups
  ColumnGroups cgs;

  ColumnGroupFile cgf1{
      .path = "test_file1", .start_index = 0, .end_index = 10, .properties = {{"key1", "val1"}, {"key2", "val2"}}};

  ColumnGroupFile cgf2{
      .path = "test_file2",
      .start_index = 2000,
      .end_index = 10000,
  };

  ColumnGroupFile cgf3{
      .path = "test_file2",
      .start_index = 100,
      .end_index = 200,
      .properties = {{"key3", "val3"}},
  };

  ColumnGroup cg1{
      .columns = std::vector<std::string>({"col1", "col2"}),
      .format = "parquet",
      .files = std::vector<ColumnGroupFile>({cgf1, cgf2}),
  };

  ColumnGroup cg2{
      .columns = std::vector<std::string>({"col3"}),
      .format = "parquet",
      .files = std::vector<ColumnGroupFile>({cgf3}),
  };

  cgs.push_back(std::make_shared<ColumnGroup>(cg1));
  cgs.push_back(std::make_shared<ColumnGroup>(cg2));

  // test export and import
  LoonColumnGroups* ccgs = nullptr;
  ASSERT_STATUS_OK(column_groups_export(cgs, &ccgs));

  // verify export C struct
  {
    ASSERT_NE(ccgs, nullptr);
    ASSERT_NE(ccgs->column_group_array, nullptr);
    ASSERT_EQ(ccgs->num_of_column_groups, 2);
    ASSERT_NE(ccgs->column_group_array[0].columns, nullptr);
    ASSERT_EQ(ccgs->column_group_array[0].num_of_columns, 2);
    ASSERT_EQ(ccgs->column_group_array[0].columns[0], cg1.columns[0]);
    ASSERT_EQ(ccgs->column_group_array[0].columns[1], cg1.columns[1]);

    ASSERT_EQ(ccgs->column_group_array[0].format, cg1.format);
    ASSERT_NE(ccgs->column_group_array[0].files, nullptr);
    ASSERT_EQ(ccgs->column_group_array[0].num_of_files, 2);
    ASSERT_EQ(ccgs->column_group_array[0].files[0].path, cg1.files[0].path);
    ASSERT_EQ(ccgs->column_group_array[0].files[0].start_index, cg1.files[0].start_index);
    ASSERT_EQ(ccgs->column_group_array[0].files[0].end_index, cg1.files[0].end_index);
    ASSERT_EQ(ccgs->column_group_array[0].files[0].num_properties, 2u);

    ASSERT_EQ(ccgs->column_group_array[0].files[1].path, cg1.files[1].path);
    ASSERT_EQ(ccgs->column_group_array[0].files[1].start_index, cg1.files[1].start_index);
    ASSERT_EQ(ccgs->column_group_array[0].files[1].end_index, cg1.files[1].end_index);
    ASSERT_EQ(ccgs->column_group_array[0].files[1].num_properties, 0u);

    ASSERT_NE(ccgs->column_group_array[1].columns, nullptr);
    ASSERT_EQ(ccgs->column_group_array[1].num_of_columns, 1);
    ASSERT_EQ(ccgs->column_group_array[1].columns[0], cg2.columns[0]);

    ASSERT_EQ(ccgs->column_group_array[1].format, cg2.format);
    ASSERT_NE(ccgs->column_group_array[1].files, nullptr);
    ASSERT_EQ(ccgs->column_group_array[1].num_of_files, 1);
    ASSERT_EQ(ccgs->column_group_array[1].files[0].path, cgf3.path);
    ASSERT_EQ(ccgs->column_group_array[1].files[0].start_index, cgf3.start_index);
    ASSERT_EQ(ccgs->column_group_array[1].files[0].end_index, cgf3.end_index);
    ASSERT_EQ(ccgs->column_group_array[1].files[0].num_properties, 1u);
  }

  ColumnGroups imported_cgs;
  ASSERT_STATUS_OK(column_groups_import(ccgs, &imported_cgs));

  // verify import column groups should same with origin one
  {
    ASSERT_EQ(cgs.size(), imported_cgs.size());
    for (size_t i = 0; i < cgs.size(); ++i) {
      auto left_cg = cgs[i];
      auto right_cg = imported_cgs[i];

      ASSERT_EQ(left_cg->columns, right_cg->columns);
      ASSERT_EQ(left_cg->format, right_cg->format);
      ASSERT_EQ(left_cg->files.size(), right_cg->files.size());
      for (size_t j = 0; j < left_cg->files.size(); ++j) {
        ASSERT_EQ(left_cg->files[j].path, right_cg->files[j].path);
        ASSERT_EQ(left_cg->files[j].start_index, right_cg->files[j].start_index);
        ASSERT_EQ(left_cg->files[j].end_index, right_cg->files[j].end_index);
        ASSERT_EQ(left_cg->files[j].properties, right_cg->files[j].properties);
      }
    }
  }
  loon_column_groups_destroy(ccgs);
}

// Test empty column groups import
TEST_F(BridgeTest, ImportEmptyColumnGroups) {
  LoonColumnGroups ccgs;
  ccgs.column_group_array = nullptr;
  ccgs.num_of_column_groups = 0;

  ColumnGroups out_cgs;
  ASSERT_STATUS_OK(column_groups_import(&ccgs, &out_cgs));
  ASSERT_TRUE(out_cgs.empty());
}

// Test import with null column_group_array but num > 0 (error case)
TEST_F(BridgeTest, ImportInvalidColumnGroups) {
  LoonColumnGroups ccgs;
  ccgs.column_group_array = nullptr;
  ccgs.num_of_column_groups = 1;  // Invalid: array is null but count > 0

  ColumnGroups out_cgs;
  auto status = column_groups_import(&ccgs, &out_cgs);
  ASSERT_FALSE(status.ok());
}

// Test export and import manifest with delta logs and stats
TEST_F(BridgeTest, ExportImportManifestWithDeltaLogsAndStats) {
  // Create column groups
  ColumnGroups cgs;
  ColumnGroupFile cgf{.path = "data_file.parquet", .start_index = 0, .end_index = 100};
  ColumnGroup cg{.columns = {"col1", "col2"}, .format = "parquet", .files = {cgf}};
  cgs.push_back(std::make_shared<ColumnGroup>(cg));

  // Create delta logs
  std::vector<DeltaLog> delta_logs;
  delta_logs.emplace_back("delta_log_1.log", DeltaLogType::PRIMARY_KEY, 100, 1024, 2048);
  delta_logs.emplace_back("delta_log_2.log", DeltaLogType::PRIMARY_KEY, 200, 0, 0);

  // Create stats
  std::map<std::string, Statistics> stats;
  stats["stat_key_1"] = Statistics{{"stat_file_1.parquet", "stat_file_2.parquet"}, 5000000000, 6000000000};
  stats["stat_key_2"] = Statistics{{"stat_file_3.parquet"}, 0, 0};

  // Create manifest with all components
  auto manifest = std::make_shared<Manifest>(std::move(cgs), delta_logs, stats);

  // Export manifest
  LoonManifest* cmanifest = nullptr;
  ASSERT_STATUS_OK(manifest_export(manifest, &cmanifest));

  // Verify exported manifest
  ASSERT_NE(cmanifest, nullptr);

  // Verify column groups
  ASSERT_EQ(cmanifest->column_groups.num_of_column_groups, 1);
  ASSERT_NE(cmanifest->column_groups.column_group_array, nullptr);

  // Verify delta logs
  ASSERT_EQ(cmanifest->delta_logs.num_delta_logs, 2);
  ASSERT_NE(cmanifest->delta_logs.delta_log_paths, nullptr);
  ASSERT_NE(cmanifest->delta_logs.delta_log_num_entries, nullptr);
  ASSERT_STREQ(cmanifest->delta_logs.delta_log_paths[0], "delta_log_1.log");
  ASSERT_STREQ(cmanifest->delta_logs.delta_log_paths[1], "delta_log_2.log");
  ASSERT_EQ(cmanifest->delta_logs.delta_log_num_entries[0], 100);
  ASSERT_EQ(cmanifest->delta_logs.delta_log_num_entries[1], 200);
  ASSERT_NE(cmanifest->delta_logs.file_sizes, nullptr);
  ASSERT_NE(cmanifest->delta_logs.memory_sizes, nullptr);
  EXPECT_EQ(cmanifest->delta_logs.file_sizes[0], 1024);
  EXPECT_EQ(cmanifest->delta_logs.memory_sizes[0], 2048);
  EXPECT_EQ(cmanifest->delta_logs.properties, nullptr);

  // Verify stats
  ASSERT_EQ(cmanifest->stats.num_stats, 2);
  ASSERT_NE(cmanifest->stats.stat_keys, nullptr);
  ASSERT_NE(cmanifest->stats.stat_files, nullptr);
  ASSERT_NE(cmanifest->stats.stat_file_counts, nullptr);
  ASSERT_NE(cmanifest->stats.file_sizes, nullptr);
  ASSERT_NE(cmanifest->stats.memory_sizes, nullptr);
  EXPECT_EQ(cmanifest->stats.file_sizes[0], 5000000000);
  EXPECT_EQ(cmanifest->stats.memory_sizes[0], 6000000000);

  // Import manifest back
  std::shared_ptr<Manifest> imported_manifest;
  ASSERT_STATUS_OK(manifest_import(cmanifest, &imported_manifest));

  // Verify imported manifest
  ASSERT_NE(imported_manifest, nullptr);

  // Verify imported column groups
  ASSERT_EQ(imported_manifest->columnGroups().size(), 1);

  // Verify imported delta logs
  ASSERT_EQ(imported_manifest->deltaLogs().size(), 2);
  ASSERT_EQ(imported_manifest->deltaLogs()[0].path, "delta_log_1.log");
  ASSERT_EQ(imported_manifest->deltaLogs()[0].num_entries, 100);
  EXPECT_EQ(imported_manifest->deltaLogs()[0].file_size, 1024);
  EXPECT_EQ(imported_manifest->deltaLogs()[0].memory_size, 2048);
  ASSERT_EQ(imported_manifest->deltaLogs()[1].path, "delta_log_2.log");
  ASSERT_EQ(imported_manifest->deltaLogs()[1].num_entries, 200);
  EXPECT_EQ(imported_manifest->deltaLogs()[1].file_size, 0);
  EXPECT_EQ(imported_manifest->deltaLogs()[1].memory_size, 0);

  // Verify imported stats
  const auto& imported_stats = imported_manifest->stats();
  ASSERT_EQ(imported_stats.size(), 2);
  ASSERT_TRUE(imported_stats.count("stat_key_1") > 0);
  ASSERT_TRUE(imported_stats.count("stat_key_2") > 0);
  ASSERT_EQ(imported_stats.at("stat_key_1").paths.size(), 2);
  EXPECT_EQ(imported_stats.at("stat_key_1").file_size, 5000000000);
  EXPECT_EQ(imported_stats.at("stat_key_1").memory_size, 6000000000);
  ASSERT_EQ(imported_stats.at("stat_key_2").paths.size(), 1);
  EXPECT_EQ(imported_stats.at("stat_key_2").file_size, 0);
  EXPECT_EQ(imported_stats.at("stat_key_2").memory_size, 0);

  // Clean up
  loon_manifest_destroy(cmanifest);

  // Transaction and external table reads use the bridge directly, without the backup decoder.
  const std::string embedded_nul("a\0b", 3);
  const std::pair<std::string, std::string> invalid[] = {{embedded_nul, "value"}, {"key", embedded_nul}};
  for (const auto& [key, value] : invalid) {
    manifest->deltaLogs().back().properties = {{key, value}};
    LoonManifest* exported = nullptr;
    EXPECT_TRUE(manifest_export(manifest, &exported).IsNotImplemented());
    EXPECT_EQ(exported, nullptr);
    loon_manifest_destroy(exported);

    auto voe = std::make_shared<Manifest>();
    voe->voeGroups().push_back({0, {100}, {"offsets"}, {{key, value}}});
    EXPECT_TRUE(manifest_export(voe, &exported).IsNotImplemented());
    EXPECT_EQ(exported, nullptr);
    loon_manifest_destroy(exported);
  }
}

// Test export manifest with empty delta logs and stats
TEST_F(BridgeTest, ExportImportManifestEmpty) {
  // Create empty manifest
  ColumnGroups cgs;
  std::vector<DeltaLog> delta_logs;
  std::map<std::string, Statistics> stats;

  auto manifest = std::make_shared<Manifest>(std::move(cgs), delta_logs, stats);

  // Export manifest
  LoonManifest* cmanifest = nullptr;
  ASSERT_STATUS_OK(manifest_export(manifest, &cmanifest));

  // Verify exported manifest
  ASSERT_NE(cmanifest, nullptr);
  ASSERT_EQ(cmanifest->column_groups.num_of_column_groups, 0);
  ASSERT_EQ(cmanifest->delta_logs.num_delta_logs, 0);
  ASSERT_EQ(cmanifest->stats.num_stats, 0);

  // Import back
  std::shared_ptr<Manifest> imported_manifest;
  ASSERT_STATUS_OK(manifest_import(cmanifest, &imported_manifest));

  ASSERT_NE(imported_manifest, nullptr);
  ASSERT_TRUE(imported_manifest->columnGroups().empty());
  ASSERT_TRUE(imported_manifest->deltaLogs().empty());
  ASSERT_TRUE(imported_manifest->stats().empty());

  // Clean up
  loon_manifest_destroy(cmanifest);
}

TEST_F(BridgeTest, ExportImportManifestWithIndexInfo) {
  std::vector<Index> indexes = {{.column_name = "vector",
                                 .index_name = "vector_hnsw",
                                 .index_type = "HNSW",
                                 .path = "_index/vector-hnsw",
                                 .field_id = 100,
                                 .index_id = 10,
                                 .build_id = 20,
                                 .index_version = 3,
                                 .num_rows = 1000,
                                 .serialized_size = 1024,
                                 .mem_size = 2048,
                                 .current_index_version = 15,
                                 .current_scalar_index_version = 7,
                                 .index_store_path_version = 1,
                                 .index_file_keys = {"index.bin", "raw_data.bin"},
                                 .properties = {{"metric_type", "COSINE"}, {"M", "16"}}}};
  auto manifest =
      std::make_shared<Manifest>(ColumnGroups{}, std::vector<DeltaLog>{}, std::map<std::string, Statistics>{}, indexes);

  LoonManifest* cmanifest = nullptr;
  ASSERT_STATUS_OK(manifest_export(manifest, &cmanifest));
  ASSERT_NE(cmanifest, nullptr);
  ASSERT_EQ(cmanifest->indexes.num_indexes, 1);
  const auto& cindex = cmanifest->indexes.indexes[0];
  ASSERT_STREQ(cindex.column_name, "vector");
  ASSERT_STREQ(cindex.index_name, "vector_hnsw");
  ASSERT_STREQ(cindex.index_type, "HNSW");
  ASSERT_STREQ(cindex.path, "_index/vector-hnsw");
  ASSERT_EQ(cindex.field_id, 100);
  ASSERT_EQ(cindex.index_id, 10);
  ASSERT_EQ(cindex.build_id, 20);
  ASSERT_EQ(cindex.index_version, 3);
  ASSERT_EQ(cindex.num_rows, 1000);
  ASSERT_EQ(cindex.serialized_size, 1024);
  ASSERT_EQ(cindex.mem_size, 2048);
  ASSERT_EQ(cindex.current_index_version, 15);
  ASSERT_EQ(cindex.current_scalar_index_version, 7);
  ASSERT_EQ(cindex.index_store_path_version, 1);
  ASSERT_EQ(cindex.num_index_file_keys, 2);
  ASSERT_STREQ(cindex.index_file_keys[0], "index.bin");
  ASSERT_STREQ(cindex.index_file_keys[1], "raw_data.bin");
  ASSERT_EQ(cindex.num_properties, 2);

  std::shared_ptr<Manifest> imported_manifest;
  ASSERT_STATUS_OK(manifest_import(cmanifest, &imported_manifest));
  ASSERT_NE(imported_manifest, nullptr);
  const auto* imported_index = imported_manifest->getIndex("vector", "HNSW");
  ASSERT_NE(imported_index, nullptr);
  EXPECT_EQ(imported_index->index_name, "vector_hnsw");
  EXPECT_EQ(imported_index->path, "_index/vector-hnsw");
  EXPECT_EQ(imported_index->field_id, 100);
  EXPECT_EQ(imported_index->index_id, 10);
  EXPECT_EQ(imported_index->build_id, 20);
  EXPECT_EQ(imported_index->index_version, 3);
  EXPECT_EQ(imported_index->num_rows, 1000);
  EXPECT_EQ(imported_index->serialized_size, 1024);
  EXPECT_EQ(imported_index->mem_size, 2048);
  EXPECT_EQ(imported_index->current_index_version, 15);
  EXPECT_EQ(imported_index->current_scalar_index_version, 7);
  EXPECT_EQ(imported_index->index_store_path_version, 1);
  EXPECT_EQ(imported_index->index_file_keys, std::vector<std::string>({"index.bin", "raw_data.bin"}));
  EXPECT_EQ(imported_index->properties.at("metric_type"), "COSINE");
  EXPECT_EQ(imported_index->properties.at("M"), "16");

  loon_manifest_destroy(cmanifest);
}

TEST_F(BridgeTest, ManifestDestroyReleasesIndexInfo) {
  std::vector<Index> indexes = {{.column_name = "vector",
                                 .index_type = "HNSW",
                                 .path = "_index/vector-hnsw.idx",
                                 .properties = {{"index_id", "10"}, {"build_id", "20"}}}};

  // Repeat the complete ownership cycle so sanitizer-enabled builds verify
  // every index allocation has a matching release in loon_manifest_destroy.
  for (int i = 0; i < 16; ++i) {
    auto manifest = std::make_shared<Manifest>(ColumnGroups{}, std::vector<DeltaLog>{},
                                               std::map<std::string, Statistics>{}, indexes);
    LoonManifest* cmanifest = nullptr;
    ASSERT_STATUS_OK(manifest_export(manifest, &cmanifest));
    ASSERT_NE(cmanifest, nullptr);
    loon_manifest_destroy(cmanifest);
  }
}

// Test export column groups with empty input
TEST_F(BridgeTest, ExportEmptyColumnGroups) {
  ColumnGroups cgs;

  LoonColumnGroups* ccgs = nullptr;
  ASSERT_STATUS_OK(column_groups_export(cgs, &ccgs));

  ASSERT_NE(ccgs, nullptr);
  ASSERT_EQ(ccgs->num_of_column_groups, 0);

  loon_column_groups_destroy(ccgs);
}

// Test column_groups_debug_string with null input
TEST_F(BridgeTest, ColumnGroupsDebugStringNull) {
  std::string result = column_groups_debug_string(nullptr);
  ASSERT_EQ(result, "LoonColumnGroups(null)");
}

// Test column_groups_debug_string with valid input
TEST_F(BridgeTest, ColumnGroupsDebugStringValid) {
  ColumnGroups cgs;
  ColumnGroupFile cgf{.path = "test.parquet", .start_index = 0, .end_index = 100, .properties = {{"k1", "v1"}}};
  ColumnGroup cg{.columns = {"col1", "col2"}, .format = "parquet", .files = {cgf}};
  cgs.push_back(std::make_shared<ColumnGroup>(cg));

  LoonColumnGroups* ccgs = nullptr;
  ASSERT_STATUS_OK(column_groups_export(cgs, &ccgs));

  std::string result = column_groups_debug_string(ccgs);
  ASSERT_TRUE(result.find("LoonColumnGroups(num_of_column_groups=1)") != std::string::npos);
  ASSERT_TRUE(result.find("col1") != std::string::npos);
  ASSERT_TRUE(result.find("test.parquet") != std::string::npos);

  loon_column_groups_destroy(ccgs);
}

// Test manifest_debug_string with null input
TEST_F(BridgeTest, ManifestDebugStringNull) {
  std::string result = manifest_debug_string(nullptr);
  ASSERT_EQ(result, "LoonManifest(null)");
}

// Test manifest_debug_string with valid input
TEST_F(BridgeTest, ManifestDebugStringValid) {
  ColumnGroups cgs;
  ColumnGroupFile cgf{.path = "data.parquet", .start_index = 0, .end_index = 50};
  ColumnGroup cg{.columns = {"col1"}, .format = "parquet", .files = {cgf}};
  cgs.push_back(std::make_shared<ColumnGroup>(cg));

  std::vector<DeltaLog> delta_logs;
  delta_logs.emplace_back("delta.log", DeltaLogType::PRIMARY_KEY, 10, 512, 2048);
  delta_logs.back().properties.emplace("codec", "zstd");

  std::map<std::string, Statistics> stats;
  stats["stat_key"] = Statistics{{"stat_file.parquet"}, 300, 400};

  std::vector<LobFileInfo> lob_files = {{"lobs/100/_data/lob.vortex", 100, 20, 18, 1024, 2048}};
  auto manifest = std::make_shared<Manifest>(std::move(cgs), delta_logs, stats, std::vector<Index>{}, lob_files);

  LoonManifest* cmanifest = nullptr;
  ASSERT_STATUS_OK(manifest_export(manifest, &cmanifest));

  std::string result = manifest_debug_string(cmanifest);
  ASSERT_TRUE(result.find("LoonManifest:") != std::string::npos);
  ASSERT_TRUE(result.find("DeltaLogs") != std::string::npos);
  ASSERT_TRUE(result.find("delta.log") != std::string::npos);
  EXPECT_NE(result.find("file_size=512, memory_size=2048"), std::string::npos);
  EXPECT_NE(result.find("codec=zstd"), std::string::npos);
  ASSERT_TRUE(result.find("Stats") != std::string::npos);
  EXPECT_NE(result.find("file_size=300, memory_size=400"), std::string::npos);
  ASSERT_TRUE(result.find("LobFiles(num_files=1)") != std::string::npos);
  ASSERT_TRUE(result.find("field_id=100") != std::string::npos);
  ASSERT_TRUE(result.find("file_size_bytes=1024") != std::string::npos);

  LoonManifest partial{};
  partial.delta_logs.num_delta_logs = 1;
  const auto partial_result = manifest_debug_string(&partial);
  EXPECT_NE(partial_result.find("path=(null), num_entries=(null), file_size=(null), memory_size=(null)"),
            std::string::npos);

  partial.stats = cmanifest->stats;
  partial.stats.file_sizes = nullptr;
  EXPECT_NE(manifest_debug_string(&partial).find("file_size=(null), memory_size=400"), std::string::npos);
  partial.stats.memory_sizes = nullptr;
  EXPECT_NE(manifest_debug_string(&partial).find("key=stat_key, num_files=1, file_size=(null), memory_size=(null)"),
            std::string::npos);
  partial.stats.file_sizes = cmanifest->stats.file_sizes;
  EXPECT_NE(manifest_debug_string(&partial).find("file_size=300, memory_size=(null)"), std::string::npos);

  loon_manifest_destroy(cmanifest);
}

TEST_F(BridgeTest, DeserializeManifestRejectsUnrepresentableDeltaLogs) {
  std::vector<DeltaLog> unsupported = {
      {"delete.log", DeltaLogType::POSITIONAL, 1, 0, 0},
      {"delete.log", DeltaLogType::EQUALITY, 1, 0, 0},
      {"delete.log", DeltaLogType::PRIMARY_KEY, -1, 0, 0},
      {"delete.log", DeltaLogType::PRIMARY_KEY, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1, 0, 0}};
  const std::string embedded_nul("a\0b", 3);
  unsupported.emplace_back("key.log", DeltaLogType::PRIMARY_KEY, 1, 0, 0).properties.emplace(embedded_nul, "value");
  unsupported.emplace_back("value.log", DeltaLogType::PRIMARY_KEY, 1, 0, 0).properties.emplace("key", embedded_nul);
  for (const auto& delta : unsupported) {
    const Manifest manifest({}, {delta});
    std::ostringstream stream;
    ASSERT_STATUS_OK(manifest.serialize(stream));
    const auto bytes = stream.str();
    LoonManifest* restored = nullptr;
    auto result = loon_manifest_deserialize(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), &restored);
    EXPECT_EQ(result.err_code, loon_errcode_not_support) << result.message;
    EXPECT_EQ(restored, nullptr);
    loon_ffi_free_result(&result);
    loon_manifest_destroy(restored);
  }
}

TEST_F(BridgeTest, DeserializeManifestAcceptsMaximumDeltaEntryCount) {
  const Manifest manifest({}, {{"delete.log", DeltaLogType::PRIMARY_KEY, std::numeric_limits<uint32_t>::max(), 0, 0}});
  std::ostringstream stream;
  ASSERT_STATUS_OK(manifest.serialize(stream));
  const auto bytes = stream.str();
  LoonManifest* restored = nullptr;
  auto result = loon_manifest_deserialize(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), &restored);
  ASSERT_EQ(result.err_code, loon_errcode_success) << result.message;
  std::unique_ptr<LoonManifest, decltype(&loon_manifest_destroy)> owned(restored, loon_manifest_destroy);
  ASSERT_EQ(restored->delta_logs.num_delta_logs, 1);
  EXPECT_STREQ(restored->delta_logs.delta_log_paths[0], "delete.log");
  EXPECT_EQ(restored->delta_logs.delta_log_num_entries[0], std::numeric_limits<uint32_t>::max());
}

TEST_F(BridgeTest, LargeManifestSerializationRoundTrip) {
  // Exceed the codec's stream buffer and default block sizes.
  std::string metadata(128 * 1024, 'x');
  for (size_t i = 0; i < metadata.size(); ++i) {
    metadata[i] = static_cast<char>('!' + i % 90);
  }
  const char* stat_keys[] = {"bloom"};
  const char* metadata_keys[] = {"payload"};
  const char* metadata_values[] = {metadata.c_str()};
  const char** stat_metadata_keys[] = {metadata_keys};
  const char** stat_metadata_values[] = {metadata_values};
  const char** stat_files[] = {nullptr};
  uint32_t file_counts[] = {0};
  uint32_t metadata_counts[] = {1};
  int64_t file_sizes[] = {0};
  int64_t memory_sizes[] = {0};
  LoonManifest manifest{};
  manifest.stats = {stat_keys,       stat_files, file_counts, stat_metadata_keys, stat_metadata_values,
                    metadata_counts, 1,          file_sizes,  memory_sizes};
  uint8_t* data = nullptr;
  size_t size = 0;
  auto result = loon_manifest_serialize(&manifest, &data, &size);
  ASSERT_EQ(result.err_code, loon_errcode_success) << result.message;
  std::unique_ptr<uint8_t, decltype(&loon_manifest_free_buffer)> owned_data(data, loon_manifest_free_buffer);
  ASSERT_GT(size, metadata.size());
  LoonManifest* restored = nullptr;
  result = loon_manifest_deserialize(data, size, &restored);
  ASSERT_EQ(result.err_code, loon_errcode_success) << result.message;
  std::unique_ptr<LoonManifest, decltype(&loon_manifest_destroy)> owned_manifest(restored, loon_manifest_destroy);
  owned_data.reset();
  ASSERT_EQ(restored->stats.num_stats, 1);
  ASSERT_EQ(restored->stats.stat_metadata_counts[0], 1);
  EXPECT_STREQ(restored->stats.stat_metadata_keys[0][0], "payload");
  EXPECT_EQ(std::string(restored->stats.stat_metadata_values[0][0]), metadata);
}

TEST_F(BridgeTest, DeserializeLegacyManifestBytes) {
  // Raw MILV v1: empty column groups, one PRIMARY_KEY delta (7 entries),
  // and one legacy stat with a file path and no metadata map.
  const uint8_t bytes[] = {0xac, 0xb1, 0xca, 0xd4, 0x09, 0x02, 0x00, 0x02, 0x14, 'd',  'e',  'l', 'e', 't',
                           'e',  '.',  'l',  'o',  'g',  0x00, 0x0e, 0x00, 0x02, 0x08, 'r',  'o', 'w', 's',
                           0x02, 0x10, 's',  't',  'a',  't',  '.',  'b',  'i',  'n',  0x00, 0x00};
  LoonManifest* restored = nullptr;
  auto result = loon_manifest_deserialize(bytes, sizeof(bytes), &restored);
  ASSERT_EQ(result.err_code, loon_errcode_success) << result.message;
  std::unique_ptr<LoonManifest, decltype(&loon_manifest_destroy)> owned(restored, loon_manifest_destroy);
  EXPECT_EQ(restored->column_groups.num_of_column_groups, 0);
  ASSERT_EQ(restored->delta_logs.num_delta_logs, 1);
  EXPECT_STREQ(restored->delta_logs.delta_log_paths[0], "delete.log");
  EXPECT_EQ(restored->delta_logs.delta_log_num_entries[0], 7);
  ASSERT_EQ(restored->stats.num_stats, 1);
  EXPECT_STREQ(restored->stats.stat_keys[0], "rows");
  ASSERT_EQ(restored->stats.stat_file_counts[0], 1);
  EXPECT_STREQ(restored->stats.stat_files[0][0], "stat.bin");
  EXPECT_EQ(restored->stats.file_sizes[0], 0);
  EXPECT_EQ(restored->stats.memory_sizes[0], 0);
  EXPECT_EQ(restored->stats.stat_metadata_counts[0], 0);
  EXPECT_EQ(restored->indexes.num_indexes, 0);
  EXPECT_EQ(restored->lob_files.num_files, 0);
}

}  // namespace milvus_storage::test
