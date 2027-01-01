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

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <thread>
#include <future>
#include <filesystem>
#include <sstream>

#include <folly/executors/CPUThreadPoolExecutor.h>

#include <arrow/api.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/api.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/testing/gtest_util.h>

#include "milvus-storage/common/layout.h"
#include "milvus-storage/transaction/transaction.h"
#include "milvus-storage/writer.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/properties.h"
#include "test_env.h"

namespace milvus_storage::test {
using namespace milvus_storage::api;
using namespace milvus_storage::api::transaction;

class TransactionTest : public ::testing::Test {
  protected:
  void SetUp() override {
    // Clean up manifest cache
    milvus_storage::api::Manifest::CleanCache();
    ASSERT_STATUS_OK(milvus_storage::InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));
    // Use a path structure that simulates real {partition}/{seg_id} layout
    // so that kLobPath (../lobs/) can correctly resolve LOB file paths
    partition_path_ = GetTestBasePath("transaction-test-partition");
    base_path_ = partition_path_ + "/seg-001";
    ASSERT_STATUS_OK(DeleteTestDir(fs_, partition_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));

    schema_ = arrow::schema(
        {arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({"PARQUET:field_id"}, {"100"})),
         arrow::field("name", arrow::utf8(), false, arrow::key_value_metadata({"PARQUET:field_id"}, {"101"})),
         arrow::field("value", arrow::float64(), false, arrow::key_value_metadata({"PARQUET:field_id"}, {"102"})),
         arrow::field("vector", arrow::list(arrow::float32()), false,
                      arrow::key_value_metadata({"PARQUET:field_id"}, {"103"}))});
  }

  void TearDown() override {
    // Clean up test directory (fs_ may be null if SetUp failed)
    if (fs_) {
      ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    }
  }

  arrow::Result<ManifestPtr> CreateSampleManifest(const std::string& dummy_name,
                                                  std::vector<std::string> cols = {"id", "name"},
                                                  const std::string& format = LOON_FORMAT_PARQUET) {
    ManifestPtr manifest = std::make_shared<Manifest>();
    auto cg1 = std::make_shared<ColumnGroup>();
    cg1->columns = std::move(cols);
    cg1->files = {
        {.path = base_path_ + dummy_name},
    };
    cg1->format = format;

    manifest->columnGroups().push_back(cg1);
    return manifest;
  }

  arrow::Result<std::shared_ptr<ColumnGroups>> WriteColumnGroups(
      std::shared_ptr<arrow::Schema> schema,
      std::shared_ptr<arrow::RecordBatch> batch,
      const std::shared_ptr<const api::Properties>& properties) {
    ARROW_ASSIGN_OR_RAISE(auto policy, ColumnGroupPolicy::create_column_group_policy(properties, schema));
    auto writer = Writer::create(base_path_, std::move(schema), std::move(policy), properties);
    ARROW_RETURN_NOT_OK(writer->write(batch));
    return writer->close();
  }

  protected:
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  api::Properties properties_;
  std::shared_ptr<arrow::Schema> schema_;
  std::string partition_path_;
  std::string base_path_;
};

TEST_F(TransactionTest, FilePropertyUpdatesPreserveLayoutAndIndexes) {
  auto first = std::make_shared<ColumnGroup>(ColumnGroup{
      {"100", "101"},
      "lance-table",
      {{"same", 0, 2, {{"dataset_version", "2"}, {"obsolete", "yes"}}}, {"same", 0, 2, {{"dataset_version", "2"}}}}});
  auto second =
      std::make_shared<ColumnGroup>(ColumnGroup{{"102"}, "deltalake-table", {{"part", 0, 4, {{"metadata", "old"}}}}});
  auto other = std::make_shared<ColumnGroup>(ColumnGroup{{"103"}, "parquet", {{"extra", 0, 4, {{"custom", "keep"}}}}});
  Index index;
  index.column_name = "id";
  index.field_id = 100;
  index.index_id = 7;
  index.path = "idx";
  index.index_type = "bitmap";
  index.index_file_keys = {"a", "b"};
  ASSERT_AND_ASSIGN(auto seed, Transaction::Open(fs_, base_path_));
  seed->AppendFiles({first, second, other}).AddIndexInfo(index).UpdateStat("bloom", Statistics{{"stat"}, 4, 5});
  ASSERT_AND_ASSIGN(auto v1, seed->Commit());
  ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, LATEST));
  ASSERT_EQ(txn->GetReadVersion(), v1);
  ASSERT_AND_ASSIGN(auto old, txn->GetManifest());
  {
    auto a = *old->columnGroups()[0];
    std::swap(a.columns[0], a.columns[1]);
    a.files[0].properties = {{"dataset_version", "1"}};
    a.files[1].properties.clear();
    auto b = *old->columnGroups()[1];
    b.files[0].properties = {{"metadata", "zero"}};
    txn->UpdateFileProperties(a).UpdateFileProperties(b);
    a.files.clear();
    b.columns.clear();
  }
  ASSERT_AND_ASSIGN(auto v2, txn->Commit());
  ASSERT_GT(v2, v1);
  EXPECT_EQ(old->columnGroups()[0]->files[0].properties.at("obsolete"), "yes");
  EXPECT_EQ(old->columnGroups()[1]->files[0].properties.at("metadata"), "old");
  for (bool cold : {false, true}) {
    if (cold)
      Manifest::CleanCache();
    ASSERT_AND_ASSIGN(auto read, Transaction::Open(fs_, base_path_, v2));
    ASSERT_AND_ASSIGN(auto current, read->GetManifest());
    const auto& groups = current->columnGroups();
    ASSERT_EQ(groups.size(), 3);
    EXPECT_EQ(groups[0]->columns, first->columns);
    ASSERT_EQ(groups[0]->files.size(), 2);
    EXPECT_EQ(groups[0]->files[0].properties.size(), 1);
    EXPECT_EQ(groups[0]->files[0].properties.at("dataset_version"), "1");
    EXPECT_TRUE(groups[0]->files[1].properties.empty());
    EXPECT_EQ(groups[1]->files[0].properties.at("metadata"), "zero");
    EXPECT_EQ(groups[2]->files[0].properties, other->files[0].properties);
    ASSERT_EQ(current->indexes().size(), 1);
    EXPECT_EQ(current->indexes()[0].index_file_keys, index.index_file_keys);
    EXPECT_EQ(current->stats().at("bloom").file_size, 4);
  }
}

TEST_F(TransactionTest, FilePropertyUpdatesRejectInvalidBatchAtomically) {
  auto a = std::make_shared<ColumnGroup>(ColumnGroup{{"a"}, "parquet", {{"one", 0, 4, {}}}});
  auto b = std::make_shared<ColumnGroup>(ColumnGroup{{"b", "c"}, "parquet", {{"two", 0, 2, {}}, {"three", 1, 3, {}}}});
  ASSERT_AND_ASSIGN(auto seed, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto version, seed->AppendFiles({a, b}).Commit());
  ASSERT_AND_ASSIGN(auto base, Transaction::Open(fs_, base_path_, version));
  ASSERT_AND_ASSIGN(auto old, base->GetManifest());
  auto valid = *old->columnGroups()[0];
  valid.files[0].properties = {{"new", "value"}};
  const auto& second = *old->columnGroups()[1];
  auto reject = [&](auto change) {
    auto bad = second;
    change(bad);
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, version));
    txn->UpdateFileProperties(valid).UpdateFileProperties(bad);
    EXPECT_TRUE(txn->Commit().status().IsInvalid());
  };
  reject([&](auto& g) { g = valid; });
  reject([](auto& g) { g.columns.clear(); });
  reject([](auto& g) { g.columns = {"missing"}; });
  reject([](auto& g) { g.columns = {"b", "b"}; });
  reject([](auto& g) { g.columns = {"a", "b"}; });
  reject([](auto& g) { g.columns = {"b"}; });
  reject([](auto& g) { g.format = "vortex"; });
  reject([](auto& g) { g.files.pop_back(); });
  reject([](auto& g) { g.files.push_back(g.files.front()); });
  reject([](auto& g) { std::swap(g.files[0], g.files[1]); });
  reject([](auto& g) { g.files[1].path += "x"; });
  reject([](auto& g) { ++g.files[1].start_index; });
  reject([](auto& g) { ++g.files[1].end_index; });
  reject([](auto& g) { g.files[1].properties[""] = "invalid"; });

  auto ambiguous = std::make_shared<Manifest>(*old);
  ambiguous->columnGroups().push_back(std::make_shared<ColumnGroup>(valid));
  Updates updates;
  updates.UpdateFileProperties(valid);
  EXPECT_TRUE(applyUpdates(ambiguous, updates).status().IsInvalid());
  ASSERT_AND_ASSIGN(auto empty, Transaction::Open(fs_, base_path_, 0, -1, OverwriteResolver));
  EXPECT_TRUE(empty->UpdateFileProperties(valid).Commit().status().IsInvalid());

  // A later invalid mutation must discard even a valid property update.
  ASSERT_AND_ASSIGN(auto mixed, Transaction::Open(fs_, base_path_, version));
  EXPECT_TRUE(mixed->UpdateFileProperties(valid).AddColumnGroup(a).Commit().status().IsInvalid());
  ASSERT_AND_ASSIGN(auto latest, Transaction::Open(fs_, base_path_));
  EXPECT_EQ(latest->GetReadVersion(), version);
  EXPECT_TRUE(old->columnGroups()[0]->files[0].properties.empty());
}

TEST_F(TransactionTest, FilePropertyUpdatesComposeWithAppendInEitherOrder) {
  auto group = std::make_shared<ColumnGroup>(ColumnGroup{{"100"}, "parquet", {{"one", 0, 4, {}}}});
  auto append = std::make_shared<ColumnGroup>(ColumnGroup{{"100"}, "parquet", {{"two", 0, 2, {{"file_size", "5"}}}}});
  Index index;
  index.field_id = 100;
  index.index_id = 7;
  index.path = "idx";
  ASSERT_AND_ASSIGN(auto seed, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto version, seed->AddColumnGroup(group).AddIndexInfo(index).Commit());
  for (bool append_first : {false, true}) {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, version, -1, OverwriteResolver));
    ASSERT_AND_ASSIGN(auto old, txn->GetManifest());
    auto update = *old->columnGroups().at(0);
    update.files[0].properties = {{"file_size", "10"}};
    if (append_first)
      txn->AppendFiles({append});
    txn->UpdateFileProperties(update);
    if (!append_first)
      txn->AppendFiles({append});
    ASSERT_AND_ASSIGN(auto revision, txn->Commit());
    ASSERT_AND_ASSIGN(auto read, Transaction::Open(fs_, base_path_, revision));
    ASSERT_AND_ASSIGN(auto current, read->GetManifest());
    const auto& files = current->columnGroups().at(0)->files;
    ASSERT_EQ(files.size(), 2);
    EXPECT_EQ(files[0].properties.at("file_size"), "10");
    EXPECT_EQ(files[1].properties.at("file_size"), "5");
    EXPECT_EQ(current->summary().file_size, 15);
    EXPECT_TRUE(current->indexes().empty());
    EXPECT_EQ(old->indexes().size(), 1);
    EXPECT_EQ(old->columnGroups().at(0)->files.size(), 1);
  }
}

TEST_F(TransactionTest, FilePropertyUpdatesUseCustomResolverBase) {
  class RebaseResolver final : public Resolver {
 public:
    bool requireLatest() const override { return true; }
    arrow::Result<std::shared_ptr<Manifest>> resolve(const std::shared_ptr<Manifest>&,
                                                     int64_t,
                                                     const std::shared_ptr<Manifest>& latest,
                                                     int64_t,
                                                     const Updates& updates) const override {
      return applyUpdates(latest, updates);
    }
  } resolver;
  auto group = std::make_shared<ColumnGroup>(ColumnGroup{{"a"}, "parquet", {{"one", 0, 4, {}}}});
  ASSERT_AND_ASSIGN(auto seed, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto version, seed->AddColumnGroup(group).Commit());
  ASSERT_AND_ASSIGN(auto custom, Transaction::Open(fs_, base_path_, version, -1, resolver));
  ASSERT_AND_ASSIGN(auto old, custom->GetManifest());
  auto update = *old->columnGroups().at(0);
  update.files[0].properties = {{"key", "new"}};
  custom->UpdateFileProperties(update);
  ASSERT_AND_ASSIGN(auto writer, Transaction::Open(fs_, base_path_, version));
  ASSERT_STATUS_OK(writer->UpdateStat("concurrent", Statistics{}).Commit().status());
  ASSERT_AND_ASSIGN(auto revision, custom->Commit());
  ASSERT_AND_ASSIGN(auto read, Transaction::Open(fs_, base_path_, revision));
  ASSERT_AND_ASSIGN(auto current, read->GetManifest());
  EXPECT_TRUE(current->stats().contains("concurrent"));
  EXPECT_EQ(current->columnGroups().at(0)->files[0].properties.at("key"), "new");
}

TEST_F(TransactionTest, FilePropertyUpdatesCompeteFromExactBase) {
  if (IsCloudEnv())
    GTEST_SKIP() << "Uses the local conditional write fixture";
  auto group = std::make_shared<ColumnGroup>(ColumnGroup{{"id"}, "parquet", {{"file", 0, 1, {}}}});
  ASSERT_AND_ASSIGN(auto seed, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto version, seed->AddColumnGroup(group).Commit());
  ASSERT_AND_ASSIGN(auto stale, Transaction::Open(fs_, base_path_, version));
  ASSERT_AND_ASSIGN(auto manifest, stale->GetManifest());
  const auto& original = *manifest->columnGroups().at(0);
  stale->UpdateFileProperties(original);
  ASSERT_AND_ASSIGN(auto latest, Transaction::Open(fs_, base_path_, LATEST, -1, OverwriteResolver, 3));
  ASSERT_EQ(latest->GetReadVersion(), version);
  ASSERT_AND_ASSIGN(auto orphan, Transaction::Open(fs_, base_path_, version));
  ASSERT_AND_ASSIGN(auto orphan_version, orphan->UpdateStat("orphan", Statistics{}).Commit());
  EXPECT_FALSE(stale->Commit().ok());

  // LATEST selects the read manifest once, even if a newer revision exists at commit.
  ASSERT_AND_ASSIGN(auto updated, latest->UpdateFileProperties(original).Commit());
  ASSERT_AND_ASSIGN(auto reopened, Transaction::Open(fs_, base_path_, updated));
  ASSERT_AND_ASSIGN(auto selected, reopened->GetManifest());
  EXPECT_TRUE(selected->stats().empty());

  // Destroy the promise before joining workers if setup exits early.
  std::vector<std::future<arrow::Result<int64_t>>> commits;
  std::promise<void> start;
  auto signal = start.get_future().share();
  for (int i = 0; i < 2; ++i) {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, version, -1, OverwriteResolver, 3));
    auto candidate = original;
    candidate.files[0].properties["candidate"] = std::to_string(i);
    txn->UpdateFileProperties(candidate);
    commits.push_back(std::async(std::launch::async, [signal, txn = std::move(txn)] {
      signal.get();
      return txn->Commit();
    }));
  }
  start.set_value();
  std::vector<int64_t> revisions;
  for (auto& result : commits) {
    ASSERT_AND_ASSIGN(auto revision, result.get());
    EXPECT_GT(revision, orphan_version);
    revisions.push_back(revision);
  }
  EXPECT_NE(revisions[0], revisions[1]);
  Manifest::CleanCache();
  for (size_t i = 0; i < revisions.size(); ++i) {
    ASSERT_AND_ASSIGN(auto read, Transaction::Open(fs_, base_path_, revisions[i]));
    ASSERT_AND_ASSIGN(auto candidate, read->GetManifest());
    EXPECT_TRUE(candidate->stats().empty());
    EXPECT_EQ(candidate->columnGroups()[0]->files[0].properties.at("candidate"), std::to_string(i));
  }
}

TEST_F(TransactionTest, FooterBundleAppendCopiesAndSorts) {
  auto group = std::make_shared<ColumnGroup>(ColumnGroup{{"id"}, LOON_FORMAT_PARQUET, {{"data", 0, 1}}});
  group->footer_bundles = {{"later", 23, "m", "z"}, {"first", 17, "a", "m"}};
  Updates first;
  first.AppendFiles({group});
  ASSERT_AND_ASSIGN(auto base, applyUpdates(std::make_shared<Manifest>(), first));
  ASSERT_NE(base->columnGroups().front(), group);
  EXPECT_EQ(base->columnGroups()[0]->footer_bundles[0].path, "first");
  group->footer_bundles = {{"overlap", 19, "b", "n"}};
  Updates second;
  second.AppendFiles({group});
  ASSERT_AND_ASSIGN(auto merged, applyUpdates(base, second));
  auto& bundles = merged->columnGroups()[0]->footer_bundles;
  ASSERT_EQ(bundles.size(), 3);
  EXPECT_EQ(bundles[1].path, "overlap");
  EXPECT_EQ(bundles[2].path, "later");
  bundles.clear();
  EXPECT_EQ(base->columnGroups()[0]->footer_bundles.size(), 2);
  EXPECT_EQ(group->footer_bundles.size(), 1);

  ASSERT_STATUS_OK(fs_->CreateDir(get_manifest_path(base_path_)));
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(get_manifest_path(base_path_) + "footers-999.parquet"));
  ASSERT_STATUS_OK(sink->Close());
  ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
  EXPECT_EQ(txn->GetReadVersion(), 0);
  ASSERT_AND_ASSIGN(auto version, txn->AppendFiles({group}).Commit());
  EXPECT_EQ(version, 1);
}

TEST_F(TransactionTest, CommitReturnsManifestSize) {
  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
  transaction->AddDeltaLog({get_delta_filepath(base_path_, "delete"), DeltaLogType::PRIMARY_KEY, 7, 0, 0});
  int64_t size = -1;
  ASSERT_AND_ASSIGN(const auto version, transaction->Commit(&size));
  ASSERT_AND_ASSIGN(auto info, fs_->GetFileInfo(get_manifest_filepath(base_path_, version)));
  ASSERT_EQ(size, info.size());
  ASSERT_GT(size, 0);
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto read, Transaction::Open(fs_, base_path_, version, size, FailResolver, 1));
  ASSERT_AND_ASSIGN(auto manifest, read->GetManifest());
  ASSERT_EQ(manifest->deltaLogs().size(), 1);
  EXPECT_EQ(manifest->deltaLogs()[0].num_entries, 7);

  size = -1;
  EXPECT_FALSE(transaction->Commit(&size).ok());
  EXPECT_EQ(size, -1);

  // LATEST cannot use the size of a caller's previously observed version.
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto latest, Transaction::Open(fs_, base_path_, LATEST, 1, FailResolver, 1));
  EXPECT_EQ(latest->GetReadVersion(), version);
}

TEST_F(TransactionTest, IndexPathsSurviveIndependentCommits) {
  // A bucket-like filesystem keeps manifest paths as object keys, without '/'.
  auto bucket = std::make_shared<arrow::fs::SubTreeFileSystem>(base_path_, fs_);
  folly::CPUThreadPoolExecutor executor(1);
  for (bool async : {false, true}) {
    for (const std::string root : {"", "R/", "tenant/root/"}) {
      SCOPED_TRACE(root + (async ? "async" : "sync"));
      const auto segment = root + "insert_log/C/P/" + (async ? "async" : "sync");
      ASSERT_STATUS_OK(bucket->CreateDir(get_manifest_path(segment), true));
      std::vector<Index> expected;
      std::vector<std::string> stored_paths;
      auto open = [&]() -> std::unique_ptr<Transaction> {
        Manifest::CleanCache();
        if (async) {
          std::shared_ptr<AsyncOperation> operation;
          auto result = Transaction::OpenAsync(segment, std::make_shared<const Properties>(), LATEST, -1, FailResolver,
                                               1, 30000, operation, bucket)
                            .via(&executor)
                            .get();
          EXPECT_TRUE(result.status.ok());
          return std::move(result.transaction);
        }
        auto result = Transaction::Open(bucket, segment);
        EXPECT_TRUE(result.ok()) << result.status();
        return result.ok() ? std::move(result).ValueOrDie() : nullptr;
      };
      auto commit_and_check = [&](Transaction& transaction) {
        int64_t version;
        if (async) {
          std::shared_ptr<AsyncOperation> operation;
          auto result = transaction.CommitAsync(30000, operation).via(&executor).get();
          ASSERT_TRUE(result.status.ok());
          ASSERT_EQ(result.outcome, CommitOutcome::Committed);
          version = result.version;
        } else {
          ASSERT_AND_ASSIGN(version, transaction.Commit());
        }
        const auto path = get_manifest_filepath(segment, version);
        Manifest::CleanCache();
        ASSERT_AND_ASSIGN(auto manifest, Manifest::ReadFrom(bucket, path));
        ASSERT_EQ(manifest->indexes().size(), expected.size());
        // Compare all persisted index fields, not only the newly published entry.
        for (size_t i = 0; i < expected.size(); ++i) {
          const auto& actual = manifest->indexes()[i];
          EXPECT_EQ(actual.path, expected[i].path);
          EXPECT_EQ(actual.index_id, expected[i].index_id);
          EXPECT_EQ(actual.build_id, expected[i].build_id);
          EXPECT_EQ(actual.index_file_keys, expected[i].index_file_keys);
          EXPECT_EQ(actual.properties, expected[i].properties);
          EXPECT_EQ(actual.field_id, expected[i].field_id);
          EXPECT_EQ(actual.index_name, expected[i].index_name);
          EXPECT_EQ(actual.column_name, expected[i].column_name);
          EXPECT_EQ(actual.index_type, expected[i].index_type);
          EXPECT_EQ(actual.index_version, expected[i].index_version);
          EXPECT_EQ(actual.num_rows, expected[i].num_rows);
          EXPECT_EQ(actual.serialized_size, expected[i].serialized_size);
          EXPECT_EQ(actual.mem_size, expected[i].mem_size);
          EXPECT_EQ(actual.current_index_version, expected[i].current_index_version);
          EXPECT_EQ(actual.current_scalar_index_version, expected[i].current_scalar_index_version);
          EXPECT_EQ(actual.index_store_path_version, expected[i].index_store_path_version);
        }
        ASSERT_AND_ASSIGN(auto input, bucket->OpenInputFile(path));
        ASSERT_AND_ASSIGN(auto size, input->GetSize());
        ASSERT_AND_ASSIGN(auto buffer, input->Read(size));
        ASSERT_STATUS_OK(input->Close());
        std::istringstream stream(buffer->ToString());
        Manifest raw;
        ASSERT_STATUS_OK(raw.deserialize(stream));
        ASSERT_EQ(raw.indexes().size(), stored_paths.size());
        for (size_t i = 0; i < stored_paths.size(); ++i) {
          EXPECT_EQ(raw.indexes()[i].path, stored_paths[i]);
          // Stored paths continue to work with the existing reader.
          EXPECT_EQ((std::filesystem::path(segment) / "_index" / raw.indexes()[i].path).lexically_normal().string(),
                    expected[i].path);
        }
      };
      for (int i = 0; i < 10; ++i) {
        auto transaction = open();
        ASSERT_NE(transaction, nullptr);
        const auto relative = "build-" + std::to_string(i);
        const auto target = segment + "/_index/" + relative;
        Index index{.column_name = "vector",
                    .index_name = "index" + std::to_string(i),
                    .index_type = "hnsw",
                    .path = target,
                    .field_id = 100,
                    .index_id = i + 1,
                    .build_id = 1000 + i,
                    .index_version = 3,
                    .num_rows = 42,
                    .serialized_size = 1024,
                    .mem_size = 2048,
                    .current_index_version = 5,
                    .current_scalar_index_version = 6,
                    .index_store_path_version = i % 2,
                    .index_file_keys = {"header", "data"},
                    .properties = {{"M", "32"}}};
        auto input_index = index;
        input_index.path = relative;
        transaction->AddIndexInfo(input_index);
        expected.push_back(index);
        stored_paths.push_back(relative);
        ASSERT_NO_FATAL_FAILURE(commit_and_check(*transaction));
      }
      for (int update = 0; update < 4; ++update) {
        auto transaction = open();
        ASSERT_NE(transaction, nullptr);
        if (update == 0) {
          transaction->UpdateStat("bloom", Statistics{{"bloom.bin"}, 128, 256, {{"fpp", "0.01"}}});
        } else if (update == 1) {
          transaction->AddDeltaLog({"delete.parquet", DeltaLogType::PRIMARY_KEY, 7, 0, 0});
        } else if (update == 2) {
          auto replacement = expected.back();
          replacement.path = segment + "/_index/replacement";
          replacement.build_id = 9999;
          transaction->AddIndexInfo(replacement);
          expected.back() = replacement;
          stored_paths.back() = "replacement";
        } else {
          transaction->DropIndex(expected.back().index_id);
          expected.pop_back();
          stored_paths.pop_back();
        }
        ASSERT_NO_FATAL_FAILURE(commit_and_check(*transaction));
        auto reopened = open();
        ASSERT_NE(reopened, nullptr);
        ASSERT_AND_ASSIGN(auto manifest, reopened->GetManifest());
        EXPECT_EQ(manifest->stats().at("bloom").paths[0], segment + "/_stats/bloom.bin");
        EXPECT_EQ(manifest->stats().at("bloom").file_size, 128);
        EXPECT_EQ(manifest->stats().at("bloom").memory_size, 256);
        if (update >= 1) {
          ASSERT_EQ(manifest->deltaLogs().size(), 1);
          EXPECT_EQ(manifest->deltaLogs()[0].num_entries, 7);
        }
      }
    }
  }
}

TEST_F(TransactionTest, ApplyUpdatesValidatesOnlyAddedIndexPaths) {
  auto manifest = std::make_shared<Manifest>();
  manifest->indexes().push_back(Index{.path = "../existing", .index_id = 1});
  // Applying stats/delta updates does not revalidate retained metadata.
  Updates metadata;
  metadata.UpdateStat("bloom", Statistics{{"bloom.bin"}, 0, 0});
  metadata.AddDeltaLog({"delete.parquet", DeltaLogType::PRIMARY_KEY, 7, 0, 0});
  ASSERT_AND_ASSIGN(auto retained, applyUpdates(manifest, metadata));
  ASSERT_EQ(retained->indexes().size(), 1);
  EXPECT_EQ(retained->indexes()[0].path, "../existing");
  EXPECT_EQ(retained->stats().size(), 1);
  EXPECT_EQ(retained->deltaLogs().size(), 1);

  for (int64_t index_id : {1, 2}) {
    SCOPED_TRACE(index_id);  // Cover replacement and addition.
    for (const std::string path : {"..", "../A", "../../index_files/A", "./../A", "nested/../../A"}) {
      SCOPED_TRACE(path);
      Updates updates;
      updates.AddIndex(Index{.path = path, .index_id = index_id});
      auto result = applyUpdates(manifest, updates);
      EXPECT_TRUE(result.status().IsInvalid()) << result.status();
    }
    for (const std::string path : {"plain", "./plain", "nested/../plain", "..hidden", "segment/_index/plain",
                                   "/absolute/plain", "s3://bucket/plain"}) {
      SCOPED_TRACE(path);
      Updates updates;
      updates.AddIndex(Index{.path = path, .index_id = index_id});
      ASSERT_AND_ASSIGN(auto result, applyUpdates(manifest, updates));
      ASSERT_EQ(result->indexes().size(), static_cast<size_t>(index_id));
      EXPECT_EQ(result->indexes().back().path, path);
    }
  }
  // Neither successful updates nor rejected replacements mutate the input.
  ASSERT_EQ(manifest->indexes().size(), 1);
  EXPECT_EQ(manifest->indexes()[0].path, "../existing");
  EXPECT_TRUE(manifest->stats().empty());
  EXPECT_TRUE(manifest->deltaLogs().empty());
}

TEST_F(TransactionTest, ParentRelativeIndexPathRejectsCommit) {
  folly::CPUThreadPoolExecutor executor(1);
  for (bool async : {false, true}) {
    const auto segment = base_path_ + "/reject-" + std::to_string(async);
    const auto first = get_manifest_filepath(segment, 1);
    ASSERT_STATUS_OK(fs_->CreateDir(get_manifest_path(segment), true));
    // Seed a valid relative index path in the existing manifest.
    Manifest raw({}, {}, {}, {Index{.path = "valid", .index_id = 1}});
    std::ostringstream bytes;
    ASSERT_STATUS_OK(raw.serialize(bytes));
    ASSERT_AND_ASSIGN(auto output, fs_->OpenOutputStream(first));
    ASSERT_STATUS_OK(output->Write(bytes.str()));
    ASSERT_STATUS_OK(output->Close());
    Manifest::CleanCache();
    std::unique_ptr<Transaction> transaction;
    if (async) {
      std::shared_ptr<AsyncOperation> operation;
      auto result = Transaction::OpenAsync(segment, std::make_shared<const Properties>(), LATEST, -1, FailResolver, 1,
                                           30000, operation, fs_)
                        .via(&executor)
                        .get();
      ASSERT_TRUE(result.status.ok());
      transaction = std::move(result.transaction);
    } else {
      ASSERT_AND_ASSIGN(transaction, Transaction::Open(fs_, segment));
    }
    transaction->AddIndexInfo(Index{.path = "../../../../../index_files/B", .index_id = 2});
    arrow::Status status;
    if (async) {
      std::shared_ptr<AsyncOperation> operation;
      auto result = transaction->CommitAsync(30000, operation).via(&executor).get();
      status = result.status.detail;
      EXPECT_FALSE(result.status.ok());
      EXPECT_EQ(result.version, -1);
      EXPECT_EQ(result.manifest_size, -1);
    } else {
      int64_t size = 123;
      auto result = transaction->Commit(&size);
      status = result.status();
      EXPECT_FALSE(result.ok());
      EXPECT_EQ(size, 123);
    }
    EXPECT_NE(status.ToString().find("Invalid index path"), std::string::npos) << status;
    ASSERT_AND_ASSIGN(auto info, fs_->GetFileInfo(get_manifest_filepath(segment, 2)));
    EXPECT_EQ(info.type(), arrow::fs::FileType::NotFound);
    Manifest::CleanCache();
    ASSERT_AND_ASSIGN(auto reopened, Transaction::Open(fs_, segment));
    EXPECT_EQ(reopened->GetReadVersion(), 1);
    ASSERT_AND_ASSIGN(auto manifest, reopened->GetManifest());
    EXPECT_TRUE(manifest->stats().empty());
    EXPECT_EQ(manifest->indexes()[0].path, segment + "/_index/valid");
    // A fresh transaction can commit a valid relative path after rejection.
    reopened->AddIndexInfo(Index{.path = "replacement", .index_id = 2});
    ASSERT_AND_ASSIGN(auto version, reopened->Commit());
    EXPECT_EQ(version, 2);
  }
}

TEST_F(TransactionTest, EmptyManifestTest) {
  // read latest manifest with empty directory
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    ASSERT_EQ(transaction->GetReadVersion(), 0);
    ASSERT_AND_ASSIGN(auto latest_manifest, transaction->GetManifest());
    ASSERT_NE(latest_manifest, nullptr);

    auto reader = Reader::create(std::make_shared<ColumnGroups>(latest_manifest->columnGroups()), schema_, nullptr,
                                 std::make_shared<const api::Properties>(properties_));
    ASSERT_NE(reader, nullptr);

    // Test get_record_batch_reader with empty manifest
    {
      ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());

      std::shared_ptr<arrow::RecordBatch> batch;
      ASSERT_OK(batch_reader->ReadNext(&batch));
      ASSERT_EQ(batch, nullptr);
    }

    // Test get_record_batch_reader with empty manifest
    {
      auto chunk_reader_result = reader->get_chunk_reader(0);
      ASSERT_STATUS_NOT_OK(chunk_reader_result.status());
    }
  }

  // write latest manifest with empty directory
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy1.parquet"));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }
}

TEST_F(TransactionTest, AppendFileTest) {
  size_t loop_times = 10;

  for (size_t i = 0; i <= loop_times; ++i) {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest(("/dummy" + std::to_string(i) + ".parquet").c_str()));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, i + 1);

    // read back the latest manifest
    ASSERT_AND_ASSIGN(auto read_transaction, Transaction::Open(fs_, base_path_));

    ASSERT_AND_ASSIGN(auto latest_manifest, read_transaction->GetManifest());
    ASSERT_NE(latest_manifest, nullptr);
    ASSERT_EQ(latest_manifest->columnGroups().size(), 1);
    ASSERT_EQ(latest_manifest->columnGroups()[0]->files.size(), i + 1);
  }

  // failed to commit with invalid append files, can't apply
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest
    ManifestPtr manifest = std::make_shared<Manifest>();  // empty manifest
    // Empty manifest - no changes to apply
    ASSERT_STATUS_NOT_OK(transaction->Commit());

    // mismatch columns
    ASSERT_AND_ASSIGN(transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(manifest, CreateSampleManifest("/dummy_invalid.parquet", {"mismatched_col"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_STATUS_NOT_OK(transaction->Commit());
  }

  // duplicate paths now allowed in APPENDFILES
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest with a duplicate path
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy0.parquet"));  // duplicate path
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, loop_times + 2);
  }
}

TEST_F(TransactionTest, AddFieldTest) {
  // initial commit with one column group
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // add field with existing columns should fail
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest with one column group for new field
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_invalid_field.parquet", {"name", "value"}));
    transaction->AddColumnGroup(manifest->columnGroups()[0]);
    ASSERT_STATUS_NOT_OK(transaction->Commit());

    // the manifest should be unchanged
    ASSERT_AND_ASSIGN(transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(manifest, transaction->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->files.size(), 1);
  }

  // add field commit
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest with one column group for new field
    ASSERT_AND_ASSIGN(auto new_field_manifest, CreateSampleManifest("/dummy_new_field.parquet", {"value", "vector"}));
    transaction->AddColumnGroup(new_field_manifest->columnGroups()[0]);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // read back the latest manifest
    {
      ASSERT_AND_ASSIGN(auto read_transaction, Transaction::Open(fs_, base_path_));

      ASSERT_AND_ASSIGN(auto latest_manifest, read_transaction->GetManifest());
      ASSERT_NE(latest_manifest, nullptr);
      ASSERT_EQ(latest_manifest->columnGroups().size(), 2);
    }
  }
}

TEST_F(TransactionTest, AddIndexInfoPersistsCompletedIndexMetadata) {
  Index first_index{.column_name = "vector",
                    .index_name = "vector_hnsw",
                    .index_type = "hnsw",
                    .path = base_path_ + "/_index/vector-v1.idx",
                    .field_id = 100,
                    .index_id = 200,
                    .build_id = 300,
                    .index_version = 4,
                    .num_rows = 1000,
                    .serialized_size = 1024,
                    .mem_size = 2048,
                    .current_index_version = 15,
                    .current_scalar_index_version = 7,
                    .index_store_path_version = 1,
                    .index_file_keys = {"index.bin", "raw_data.bin"},
                    .properties = {{"metric_type", "COSINE"}, {"M", "16"}}};

  // Index bytes are already written by the caller. The transaction publishes
  // only their metadata.
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->AddIndexInfo(first_index);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    EXPECT_EQ(committed_version, 1);
  }

  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
    const auto* index = manifest->getIndex("vector", "hnsw");
    ASSERT_NE(index, nullptr);
    EXPECT_EQ(index->index_name, first_index.index_name);
    EXPECT_EQ(index->path, first_index.path);
    EXPECT_EQ(index->field_id, first_index.field_id);
    EXPECT_EQ(index->index_id, first_index.index_id);
    EXPECT_EQ(index->build_id, first_index.build_id);
    EXPECT_EQ(index->index_version, first_index.index_version);
    EXPECT_EQ(index->num_rows, first_index.num_rows);
    EXPECT_EQ(index->serialized_size, first_index.serialized_size);
    EXPECT_EQ(index->mem_size, first_index.mem_size);
    EXPECT_EQ(index->current_index_version, first_index.current_index_version);
    EXPECT_EQ(index->current_scalar_index_version, first_index.current_scalar_index_version);
    EXPECT_EQ(index->index_store_path_version, first_index.index_store_path_version);
    EXPECT_EQ(index->index_file_keys, first_index.index_file_keys);
    EXPECT_EQ(index->properties, first_index.properties);
  }

  // Replacing the matching index metadata updates the recorded artifact.
  Index replacement_index = first_index;
  replacement_index.path = base_path_ + "/_index/vector-v2.idx";
  replacement_index.build_id = 301;
  replacement_index.index_file_keys = {"index-v2.bin"};
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->AddIndexInfo(replacement_index);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    EXPECT_EQ(committed_version, 2);
  }

  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 1);
    const auto* index = manifest->getIndex("vector", "hnsw");
    ASSERT_NE(index, nullptr);
    EXPECT_EQ(index->path, replacement_index.path);
    EXPECT_EQ(index->build_id, replacement_index.build_id);
    EXPECT_EQ(index->index_file_keys, replacement_index.index_file_keys);
  }

  // Removing the final index removes all manifest-published index metadata.
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropIndex(first_index.index_id);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    EXPECT_EQ(committed_version, 3);
  }

  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  EXPECT_TRUE(manifest->indexes().empty());
}

TEST_F(TransactionTest, IndexesWithTheSameColumnAndTypeHaveIndependentIdentities) {
  Index category_index{.column_name = "metadata",
                       .index_name = "idx_category",
                       .index_type = "inverted",
                       .path = base_path_ + "/_index/category.idx",
                       .field_id = 100,
                       .index_id = 200,
                       .build_id = 300};
  Index price_index{.column_name = "metadata",
                    .index_name = "idx_price",
                    .index_type = "inverted",
                    .path = base_path_ + "/_index/price.idx",
                    .field_id = 100,
                    .index_id = 201,
                    .build_id = 301};

  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->AddIndexInfo(category_index);
    transaction->AddIndexInfo(price_index);
    ASSERT_OK(transaction->Commit());
  }

  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 2);
    EXPECT_TRUE(std::any_of(manifest->indexes().begin(), manifest->indexes().end(), [&](const Index& index) {
      return index.index_id == category_index.index_id && index.build_id == category_index.build_id;
    }));
    EXPECT_TRUE(std::any_of(manifest->indexes().begin(), manifest->indexes().end(), [&](const Index& index) {
      return index.index_id == price_index.index_id && index.build_id == price_index.build_id;
    }));
  }

  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropIndex(category_index.index_id);
    ASSERT_OK(transaction->Commit());
  }

  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  ASSERT_EQ(manifest->indexes().size(), 1);
  EXPECT_EQ(manifest->indexes().front().index_id, price_index.index_id);
  EXPECT_EQ(manifest->indexes().front().build_id, price_index.build_id);
}

TEST_F(TransactionTest, ConflictResolveOverwriteTest) {
  // initial 5 commit with one column group
  for (size_t i = 0; i < 5; ++i) {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, i + 1);
  }

  // overwrite from 3
  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_, 3, -1, OverwriteResolver));
  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  ASSERT_EQ(manifest->columnGroups().size(), 1);
  ASSERT_EQ(manifest->columnGroups()[0]->files.size(), 3);

  ASSERT_AND_ASSIGN(auto new_manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
  transaction->AppendFiles(new_manifest->columnGroups());
  ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
  ASSERT_EQ(committed_version, 6);

  // read back the latest manifest
  {
    ASSERT_AND_ASSIGN(auto read_transaction, Transaction::Open(fs_, base_path_));

    ASSERT_AND_ASSIGN(auto latest_manifest, read_transaction->GetManifest());
    ASSERT_NE(latest_manifest, nullptr);
    ASSERT_EQ(latest_manifest->columnGroups().size(), 1);
    ASSERT_EQ(latest_manifest->columnGroups()[0]->files.size(), 4);  // initial + 3 from before + 1 new
  }
}

// Regression for issue #49069: when the resolver doesn't need the latest manifest,
// Commit() must not block on reading manifest-N.avro from storage. A transient read
// failure on an otherwise-unused manifest used to fail an entire successful commit.
TEST_F(TransactionTest, CommitSkipsUnusedLatestManifestReadForOverwrite) {
  // Make a baseline tree with two manifests written by separate transactions.
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_v1.parquet", {"id", "name"}));
    txn->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto v, txn->Commit());
    ASSERT_EQ(v, 1);
  }
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_v2.parquet", {"id", "name"}));
    txn->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto v, txn->Commit());
    ASSERT_EQ(v, 2);
  }

  // Open at read_version=1 so a subsequent commit sees version drift (latest=2).
  ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, 1, -1, OverwriteResolver));

  // Corrupt manifest-2.avro so any attempt to read it fails. The filename still
  // exists so get_latest_version() still reports 2 and the drift branch fires.
  Manifest::CleanCache();
  std::string manifest_2_path = get_manifest_filepath(base_path_, 2);
  {
    ASSERT_AND_ASSIGN(auto out, fs_->OpenOutputStream(manifest_2_path));
    const std::string garbage = "not a valid avro file";
    ASSERT_STATUS_OK(out->Write(garbage.data(), garbage.size()));
    ASSERT_STATUS_OK(out->Close());
  }

  // Commit should succeed: OverwriteResolver declares requireLatest() == false,
  // so Commit() skips reading the (now-corrupt) manifest-2.avro.
  ASSERT_AND_ASSIGN(auto new_manifest, CreateSampleManifest("/dummy_overwrite.parquet", {"id", "name"}));
  txn->AppendFiles(new_manifest->columnGroups());
  ASSERT_AND_ASSIGN(auto committed_version, txn->Commit());
  ASSERT_EQ(committed_version, 3);
}

TEST_F(TransactionTest, CommitSkipsUnusedLatestManifestReadForFailOnDrift) {
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_v1.parquet", {"id", "name"}));
    txn->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto v, txn->Commit());
    ASSERT_EQ(v, 1);
  }
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_v2.parquet", {"id", "name"}));
    txn->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto v, txn->Commit());
    ASSERT_EQ(v, 2);
  }

  ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, 1, -1, FailResolver));

  Manifest::CleanCache();
  std::string manifest_2_path = get_manifest_filepath(base_path_, 2);
  {
    ASSERT_AND_ASSIGN(auto out, fs_->OpenOutputStream(manifest_2_path));
    const std::string garbage = "not a valid avro file";
    ASSERT_STATUS_OK(out->Write(garbage.data(), garbage.size()));
    ASSERT_STATUS_OK(out->Close());
  }

  // With version drift, FailResolver reports TxnResolutionFailed without touching
  // latest_manifest. The corrupt manifest-2.avro must not surface as an IOError.
  ASSERT_AND_ASSIGN(auto new_manifest, CreateSampleManifest("/dummy_fail.parquet", {"id", "name"}));
  txn->AppendFiles(new_manifest->columnGroups());
  auto status = txn->Commit().status();
  ASSERT_FALSE(status.ok());
  EXPECT_EQ(status.code(), arrow::StatusCode::IOError) << status.ToString();
  // Sanity check: the error came from the resolver (concurrent transaction), not from
  // a manifest read failure.
  EXPECT_TRUE(status.ToString().find("concurrent transaction") != std::string::npos) << status.ToString();
  EXPECT_TRUE(status.ToString().find("manifest-2.avro") == std::string::npos) << status.ToString();
}

TEST_F(TransactionTest, WriteReadByVersion) {
  // initial 5 commit with one column group
  int loop_times = 5;
  for (size_t i = 0; i < loop_times; ++i) {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // create a new manifest
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, i + 1);
  }

  for (size_t i = 1; i < loop_times + 1; ++i) {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_, i));
    ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->files.size(), i);
  }

  // should fail as only 5 versions exist
  ASSERT_STATUS_NOT_OK(Transaction::Open(fs_, base_path_, 6));

  // valid, will use the latest version
  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_, LATEST));
  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  ASSERT_EQ(manifest->columnGroups().size(), 1);
  ASSERT_EQ(manifest->columnGroups()[0]->files.size(), loop_times);
}

TEST_F(TransactionTest, ReadFromCachesManifest) {
  // Write a manifest via transaction
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_cache.parquet"));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  std::string manifest_path = get_manifest_filepath(base_path_, 1);

  // Two ReadFrom calls should return the same cached pointer
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto manifest1, Manifest::ReadFrom(fs_, manifest_path));
  ASSERT_AND_ASSIGN(auto manifest2, Manifest::ReadFrom(fs_, manifest_path));
  ASSERT_NE(manifest1, nullptr);
  ASSERT_EQ(manifest1.get(), manifest2.get());
  ASSERT_EQ(manifest1->columnGroups().size(), 1);
}

TEST_F(TransactionTest, ManifestCacheKeyIncludesRootPath) {
  // Write a manifest under base_path_
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_root.parquet"));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Create a second filesystem with a different root path
  std::string alt_base_path = GetTestBasePath("transaction-test-alt");
  ASSERT_STATUS_OK(DeleteTestDir(fs_, alt_base_path));
  ASSERT_STATUS_OK(CreateTestDir(fs_, alt_base_path));

  // Write a different manifest under alt_base_path (same relative structure)
  ASSERT_AND_ASSIGN(auto alt_fs, GetFileSystem(std::make_shared<const api::Properties>(properties_)));
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(alt_fs, alt_base_path));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_alt.parquet", {"id", "name", "value"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Both have manifest-1.avro, but with different base paths in the cache key
  std::string path1 = get_manifest_filepath(base_path_, 1);
  std::string path2 = get_manifest_filepath(alt_base_path, 1);

  ASSERT_AND_ASSIGN(auto manifest1, Manifest::ReadFrom(fs_, path1));
  ASSERT_AND_ASSIGN(auto manifest2, Manifest::ReadFrom(alt_fs, path2));

  // They should be different manifests (different column counts)
  ASSERT_NE(manifest1.get(), manifest2.get());
  ASSERT_EQ(manifest1->columnGroups()[0]->columns.size(), 2);
  ASSERT_EQ(manifest2->columnGroups()[0]->columns.size(), 3);

  // Cleanup
  ASSERT_STATUS_OK(DeleteTestDir(fs_, alt_base_path));
}

TEST_F(TransactionTest, ConcurrentCommitsWithConditionalWrite) {
  // Concurrent commit safety requires conditional write (CAS), not yet supported on Azure
  auto storage_type = GetEnvVar(ENV_VAR_STORAGE_TYPE).ValueOr("");
  if (storage_type != "remote") {
    GTEST_SKIP() << "Concurrent commit test requires remote storage with conditional write support";
  }
  auto bucket_name = GetEnvVar(ENV_VAR_BUCKET_NAME).ValueOr("");
  if (bucket_name.empty()) {
    GTEST_SKIP() << "ENV_VAR_BUCKET_NAME is not set";
  }

  size_t num_transactions = 5;
  std::vector<std::unique_ptr<Transaction>> transactions;
  transactions.resize(num_transactions);
  for (size_t i = 0; i < num_transactions; ++i) {
    ASSERT_AND_ASSIGN(transactions[i], Transaction::Open(fs_, bucket_name));
  }

  std::promise<void> start_promise;
  std::shared_future<void> start_signal(start_promise.get_future());

  std::vector<std::thread> threads;
  threads.reserve(num_transactions);
  std::vector<bool> commit_success;
  commit_success.resize(num_transactions);

  for (size_t i = 0; i < num_transactions; ++i) {
    threads.emplace_back([&, i, start_signal]() {
      start_signal.wait();
      ASSERT_AND_ASSIGN(auto manifest,
                        CreateSampleManifest(("/dummy_atomic_" + std::to_string(i) + ".parquet").c_str()));
      transactions[i]->AppendFiles(manifest->columnGroups());
      auto arrow_commit_result = transactions[i]->Commit();
      commit_success[i] = arrow_commit_result.ok();
    });
  }

  start_promise.set_value();

  for (auto& t : threads) {
    if (t.joinable()) {
      t.join();
    }
  }

  size_t success_count =
      std::count_if(commit_success.begin(), commit_success.end(), [](bool success) { return success; });

  ASSERT_EQ(success_count, 1) << "Only one transaction should succeed in committing.";
}

// ==================== Index Operations Tests ====================

TEST_F(TransactionTest, IndexBasicOperationsTest) {
  // Initial commit with column groups
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Add an index
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    Index idx;
    idx.column_name = "id";
    idx.index_type = "hnsw";
    idx.index_id = 100;
    idx.path = base_path_ + "/_index/id_hnsw.idx";
    idx.properties = {{"ef_construction", "128"}, {"M", "16"}};

    transaction->AddIndexInfo(idx);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Read back and verify
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 1);

    const Index* found = manifest->getIndex("id", "hnsw");
    ASSERT_NE(found, nullptr);
    ASSERT_EQ(found->column_name, "id");
    ASSERT_EQ(found->index_type, "hnsw");
    ASSERT_EQ(found->properties.at("ef_construction"), "128");
    ASSERT_EQ(found->properties.at("M"), "16");
  }

  // Drop the index
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropIndex(100);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 3);

    // Read back and verify index is gone
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 0);
    ASSERT_EQ(manifest->getIndex("id", "hnsw"), nullptr);
  }
}

TEST_F(TransactionTest, IndexUniqueConstraintTest) {
  // Initial commit
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Add index, then add another with same key - should replace
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    Index idx1;
    idx1.column_name = "id";
    idx1.index_type = "hnsw";
    idx1.path = base_path_ + "/_index/id_hnsw_v1.idx";
    idx1.properties = {{"version", "1"}};

    Index idx2;
    idx2.column_name = "id";
    idx2.index_type = "hnsw";
    idx2.path = base_path_ + "/_index/id_hnsw_v2.idx";
    idx2.properties = {{"version", "2"}};

    transaction->AddIndexInfo(idx1);
    transaction->AddIndexInfo(idx2);  // Same key, should replace
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Verify only one index exists and it's the second one
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 1);

    const Index* found = manifest->getIndex("id", "hnsw");
    ASSERT_NE(found, nullptr);
    ASSERT_EQ(found->properties.at("version"), "2");
  }

  // Add index with different type - should coexist
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    Index idx;
    idx.column_name = "id";
    idx.index_type = "inverted";
    idx.path = base_path_ + "/_index/id_inverted.idx";
    idx.properties = {};

    transaction->AddIndexInfo(idx);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 3);

    // Verify two indexes exist
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 2);
    ASSERT_NE(manifest->getIndex("id", "hnsw"), nullptr);
    ASSERT_NE(manifest->getIndex("id", "inverted"), nullptr);
  }
}

// Exercise persisted transactions through both entry points, including cache-free reads.
TEST_F(TransactionTest, IndexInvalidationUsesFieldID) {
  folly::CPUThreadPoolExecutor executor(1);
  for (bool async : {false, true}) {
    for (bool drop : {false, true}) {
      SCOPED_TRACE(std::string(async ? "async/" : "sync/") + (drop ? "drop" : "append"));
      const auto segment = base_path_ + "/identity-" + std::to_string(async) + "-" + std::to_string(drop);
      ASSERT_STATUS_OK(fs_->CreateDir(get_manifest_path(segment), true));
      auto open = [&]() -> std::unique_ptr<Transaction> {
        Manifest::CleanCache();
        if (async) {
          std::shared_ptr<AsyncOperation> operation;
          auto result = Transaction::OpenAsync(segment, std::make_shared<const Properties>(), LATEST, -1, FailResolver,
                                               1, 30000, operation, fs_)
                            .via(&executor)
                            .get();
          EXPECT_TRUE(result.status.ok());
          return std::move(result.transaction);
        }
        auto result = Transaction::Open(fs_, segment);
        EXPECT_TRUE(result.ok()) << result.status();
        return result.ok() ? std::move(result).ValueOrDie() : nullptr;
      };
      auto commit = [&](Transaction& txn) {
        if (async) {
          std::shared_ptr<AsyncOperation> operation;
          auto result = txn.CommitAsync(30000, operation).via(&executor).get();
          ASSERT_TRUE(result.status.ok());
          ASSERT_EQ(result.outcome, CommitOutcome::Committed);
        } else {
          ASSERT_AND_ASSIGN(auto version, txn.Commit());
          ASSERT_GT(version, 0);
        }
      };
      auto group = [&](std::vector<std::string> columns, bool files) {
        auto cg = std::make_shared<ColumnGroup>();
        cg->columns = std::move(columns);
        cg->format = LOON_FORMAT_PARQUET;
        if (files)
          cg->files = {{.path = segment + "/_data/file.parquet"}};
        return cg;
      };
      std::vector<Index> expected;
      auto add = [&](int64_t field, int64_t id, const std::string& name) {
        expected.push_back(Index{.column_name = name,
                                 .index_name = "idx-" + std::to_string(id),
                                 .index_type = "inverted",
                                 .path = segment + "/_index/" + std::to_string(id),
                                 .field_id = field,
                                 .index_id = id,
                                 .build_id = id + 1000,
                                 .index_file_keys = {"data"}});
      };
      add(102, 201, "embedding");
      add(102, 202, "");
      add(102, 203, "chunks[embedding]");
      add(103, 204, "102");  // A misleading name must not invalidate another field.
      add(104, 205, "same_group");
      add(105, 206, "solo");
      add(106, 207, "absent");
      add(0, 208, "102");  // Legacy/default FieldID must not fall back to the name.
      add(107, 209, "external_name");
      auto check = [&](const Manifest& manifest) {
        ASSERT_EQ(manifest.indexes().size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
          const auto& actual = manifest.indexes()[i];
          EXPECT_EQ(actual.field_id, expected[i].field_id);
          EXPECT_EQ(actual.index_id, expected[i].index_id);
          EXPECT_EQ(actual.column_name, expected[i].column_name);
          EXPECT_EQ(actual.index_name, expected[i].index_name);
          EXPECT_EQ(actual.path, expected[i].path);
          EXPECT_EQ(actual.index_type, expected[i].index_type);
          EXPECT_EQ(actual.build_id, expected[i].build_id);
          EXPECT_EQ(actual.index_file_keys, expected[i].index_file_keys);
        }
      };
      auto txn = open();
      ASSERT_NE(txn, nullptr);
      txn->AppendFiles(
          {group({"102", "104"}, true), group({"103"}, true), group({"105"}, true), group({"external_name"}, true)});
      for (const auto& index : expected) txn->AddIndexInfo(index);
      ASSERT_NO_FATAL_FAILURE(commit(*txn));

      // Each independent update must retain indexes, including an orphan for absent column 106.
      for (int update = 0; update < 5; ++update) {
        txn = open();
        ASSERT_NE(txn, nullptr);
        ASSERT_AND_ASSIGN(auto before, txn->GetManifest());
        ASSERT_NO_FATAL_FAILURE(check(*before));
        if (update == 0) {
          txn->DropColumn("106");
        } else if (update == 1) {
          txn->AppendFiles({group({"102", "104"}, false), group({"103"}, false), group({"105"}, false),
                            group({"external_name"}, false)});
        } else if (update == 2) {
          txn->UpdateStat("bloom", Statistics{{"bloom.bin"}, 0, 0});
        } else if (update == 3) {
          txn->AddDeltaLog({"delete.parquet", DeltaLogType::PRIMARY_KEY, 1, 0, 0});
        } else {
          txn->AddColumnGroup(group({"106"}, true));
        }
        ASSERT_NO_FATAL_FAILURE(commit(*txn));
      }
      txn = open();
      ASSERT_NE(txn, nullptr);
      ASSERT_AND_ASSIGN(auto before, txn->GetManifest());
      ASSERT_NO_FATAL_FAILURE(check(*before));
      // Explicit deletion removes just one of the same-field, same-type indexes.
      txn->DropIndex(201);
      expected.erase(expected.begin());
      ASSERT_NO_FATAL_FAILURE(commit(*txn));
      txn = open();
      ASSERT_NE(txn, nullptr);
      ASSERT_AND_ASSIGN(before, txn->GetManifest());
      ASSERT_NO_FATAL_FAILURE(check(*before));
      if (drop) {
        txn->DropColumn("102").DropColumn("102").DropColumn("105").DropColumn("external_name");
      } else {
        txn->AppendFiles({group({"102", "104"}, true), group({"103"}, false), group({"105"}, true),
                          group({"external_name"}, true), group({"106"}, false)});
      }
      expected.erase(std::remove_if(expected.begin(), expected.end(),
                                    [&](const Index& index) {
                                      return index.field_id == 102 || index.field_id == 105 ||
                                             (!drop && index.field_id == 104);
                                    }),
                     expected.end());
      // Data invalidation precedes new indexes even when AddIndexInfo is in the same commit.
      add(102, 210, "rebuilt");
      txn->AddIndexInfo(expected.back());
      ASSERT_NO_FATAL_FAILURE(commit(*txn));
      txn = open();
      ASSERT_NE(txn, nullptr);
      ASSERT_AND_ASSIGN(auto after, txn->GetManifest());
      ASSERT_NO_FATAL_FAILURE(check(*after));
      EXPECT_EQ(after->columnGroups().size(), drop ? 3 : 5);
      EXPECT_EQ(after->columnGroups()[0]->columns,
                drop ? std::vector<std::string>{"104"} : std::vector<std::string>({"102", "104"}));
      EXPECT_EQ(after->columnGroups()[0]->files.size(), drop ? 1 : 2);
      EXPECT_EQ(after->columnGroups()[1]->files.size(), 1);
      if (drop) {
        // Retrying the deletion cannot remove the newly added orphan index.
        txn->DropColumn("102").DropColumn("105");
        ASSERT_NO_FATAL_FAILURE(commit(*txn));
        txn = open();
        ASSERT_NE(txn, nullptr);
        ASSERT_AND_ASSIGN(after, txn->GetManifest());
        ASSERT_NO_FATAL_FAILURE(check(*after));
      }
    }
  }
}

TEST_F(TransactionTest, IndexDeprecationOnAppendFilesTest) {
  // Initial commit with column groups and index
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"100", "101"}));
    transaction->AppendFiles(manifest->columnGroups());

    Index idx;
    idx.column_name = "id";
    idx.field_id = 100;
    idx.index_type = "hnsw";
    idx.path = base_path_ + "/_index/id_hnsw.idx";
    idx.properties = {};

    transaction->AddIndexInfo(idx);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);

    // Verify index exists
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto read_manifest, read_txn->GetManifest());
    ASSERT_EQ(read_manifest->indexes().size(), 1);
  }

  // Append files to the same column group - index should be automatically deprecated
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_append.parquet", {"100", "101"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Verify index is gone (silently deprecated)
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto read_manifest, read_txn->GetManifest());
    ASSERT_EQ(read_manifest->indexes().size(), 0);
    ASSERT_EQ(read_manifest->getIndex("id", "hnsw"), nullptr);
  }
}

TEST_F(TransactionTest, IndexNotDeprecatedByDeltaLogTest) {
  // Initial commit with column groups and index
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());

    Index idx;
    idx.column_name = "id";
    idx.index_type = "hnsw";
    idx.path = base_path_ + "/_index/id_hnsw.idx";
    idx.properties = {};

    transaction->AddIndexInfo(idx);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Add delta log - index should NOT be deprecated
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    transaction->AddDeltaLog({base_path_ + "/_delta/delete_001.parquet", DeltaLogType::PRIMARY_KEY, 100, 0, 0});
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Verify index still exists
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto read_manifest, read_txn->GetManifest());
    ASSERT_EQ(read_manifest->indexes().size(), 1);
    ASSERT_NE(read_manifest->getIndex("id", "hnsw"), nullptr);
  }
}

TEST_F(TransactionTest, IndexMultipleColumnsDeprecationTest) {
  // Setup: Create manifest with two column groups
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    // First column group
    auto cg1 = std::make_shared<ColumnGroup>();
    cg1->columns = {"100", "101"};
    cg1->files = {{.path = base_path_ + "/cg1.parquet"}};
    cg1->format = LOON_FORMAT_PARQUET;

    // Second column group
    auto cg2 = std::make_shared<ColumnGroup>();
    cg2->columns = {"102", "103"};
    cg2->files = {{.path = base_path_ + "/cg2.parquet"}};
    cg2->format = LOON_FORMAT_PARQUET;

    transaction->AddColumnGroup(cg1);
    transaction->AddColumnGroup(cg2);

    // Add indexes on both column groups
    Index idx1;
    idx1.column_name = "id";
    idx1.field_id = 100;
    idx1.index_type = "hnsw";
    idx1.path = base_path_ + "/_index/id_hnsw.idx";
    idx1.properties = {};

    Index idx2;
    idx2.column_name = "vector";
    idx2.field_id = 103;
    idx2.index_type = "ivf-pq";
    idx2.path = base_path_ + "/_index/vector_ivfpq.idx";
    idx2.properties = {};

    transaction->AddIndexInfo(idx1);
    transaction->AddIndexInfo(idx2);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);

    // Verify both indexes exist
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 2);
  }

  // Append files to first column group only - only that index should be deprecated
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    auto cg1_append = std::make_shared<ColumnGroup>();
    cg1_append->columns = {"100", "101"};
    cg1_append->files = {{.path = base_path_ + "/cg1_append.parquet"}};
    cg1_append->format = LOON_FORMAT_PARQUET;

    auto cg2_empty = std::make_shared<ColumnGroup>();
    cg2_empty->columns = {"102", "103"};
    cg2_empty->files = {};  // No files appended to cg2
    cg2_empty->format = LOON_FORMAT_PARQUET;

    transaction->AppendFiles({cg1_append, cg2_empty});
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Verify: id index deprecated, vector index still exists
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->indexes().size(), 1);
    ASSERT_EQ(manifest->getIndex("id", "hnsw"), nullptr);        // Deprecated
    ASSERT_NE(manifest->getIndex("vector", "ivf-pq"), nullptr);  // Still exists
  }
}

TEST_F(TransactionTest, SummaryReflectsFinalSnapshot) {
  auto empty = std::make_shared<Manifest>();
  auto group = std::make_shared<ColumnGroup>();
  group->columns = {"100", "101"};
  group->format = LOON_FORMAT_PARQUET;
  group->files = {
      {.path = "data",
       .properties = {{kPropertyFileSize, "100"}, {kPropertyColumnUncompressedSizes, R"({"100":200,"101":300})"}}}};
  Updates first;
  first.AppendFiles({group});
  first.AddDeltaLog({"delete", DeltaLogType::PRIMARY_KEY, 1, 11, 22});
  first.UpdateStat("bloom", Statistics{{"a", "b"}, 7, 9});
  first.AddIndex(
      {.column_name = "100", .path = "idx", .field_id = 100, .index_id = 1, .serialized_size = 20, .mem_size = 30});
  first.AddLobFile({"lob", 101, 2, 2, 80, 90});
  first.AddVoeGroup({0, {100, 101}, {"x", "y"}, {}, 3});
  ASSERT_AND_ASSIGN(auto v1, applyUpdates(empty, first));
  EXPECT_EQ(v1->summary().file_size, 221);
  EXPECT_EQ(v1->summary().memory_size, 651);
  EXPECT_EQ(v1->summary().file_size_missing_mask, 0);
  EXPECT_EQ(v1->summary().memory_size_missing_mask, 0);

  // The physical file remains, but only the surviving column contributes to memory.
  Updates replace;
  replace.DropColumn("100");
  replace.DropVoeField(100);
  replace.UpdateStat("bloom", Statistics{{"replacement"}, 5, 6});
  ASSERT_AND_ASSIGN(auto v2, applyUpdates(v1, replace));
  EXPECT_EQ(v2->summary().file_size, 199);
  EXPECT_EQ(v2->summary().memory_size, 418);
  EXPECT_EQ(v1->summary().file_size, 221);
  EXPECT_EQ(v1->summary().memory_size, 651);

  Updates retire;
  retire.DropVoeField(101);
  retire.DropColumn("101");
  ASSERT_AND_ASSIGN(auto v3, applyUpdates(v2, retire));
  EXPECT_EQ(v3->summary().file_size, 96);
  EXPECT_EQ(v3->summary().memory_size, 118);
  EXPECT_EQ(v3->summary().file_size_missing_mask, 0);
  EXPECT_EQ(v3->summary().memory_size_missing_mask, 0);
}

TEST_F(TransactionTest, SummaryMissingMasksTrackOnlyLiveFiles) {
  auto group = std::make_shared<ColumnGroup>();
  group->columns = {"100", "101"};
  group->files = {
      {.path = "data", .properties = {{kPropertyFileSize, "10"}, {kPropertyColumnUncompressedSizes, R"({"100":0})"}}}};
  Updates first;
  first.AppendFiles({group});
  first.AddDeltaLog({"delete", DeltaLogType::PRIMARY_KEY, 3, 0, 20});
  first.UpdateStat("bloom", Statistics{{"a", "b"}, 30, 0});
  first.AddIndex({.column_name = "101", .path = "idx", .field_id = 101, .serialized_size = 0, .mem_size = 40});
  first.AddLobFile({"lob", 100, 2, 2, 50, 0});
  first.AddVoeGroup({0, {101}, {"offsets"}});
  ASSERT_AND_ASSIGN(auto v1, applyUpdates(std::make_shared<Manifest>(), first));
  EXPECT_EQ(v1->summary().file_size, 90);
  EXPECT_EQ(v1->summary().memory_size, 60);
  EXPECT_EQ(v1->summary().file_size_missing_mask, DELTA_LOG | INDEX | VOE);
  EXPECT_EQ(v1->summary().memory_size_missing_mask, COLUMN_GROUP | STATS | LOB);

  Updates next;
  next.DropColumn("101");
  next.DropVoeField(101);
  next.UpdateStat("bloom", Statistics{{"replacement"}, 5, 6});
  ASSERT_AND_ASSIGN(auto v2, applyUpdates(v1, next));
  EXPECT_EQ(v2->summary().file_size_missing_mask, DELTA_LOG);
  EXPECT_EQ(v2->summary().memory_size_missing_mask, LOB);
  EXPECT_EQ(v2->summary().file_size, 65);
  EXPECT_EQ(v2->summary().memory_size, 26);
}

TEST_F(TransactionTest, VoeGroupPublication) {
  ASSERT_AND_ASSIGN(auto initial, Transaction::Open(fs_, base_path_));
  const VoeGroup original{0, {101, 102}, {"a", "b"}, {{"key", "value"}}, 123};
  ASSERT_AND_ASSIGN(auto v1, initial->AddVoeGroup(original).Commit());
  ASSERT_AND_ASSIGN(auto move, Transaction::Open(fs_, base_path_, v1));
  ASSERT_AND_ASSIGN(auto old, move->GetManifest());
  move->DropVoeField(101).AddVoeGroup({0, {101}, {"json"}}).UpdateStat("json", Statistics{{}, 0, 0});
  ASSERT_AND_ASSIGN(auto v2, move->Commit());
  EXPECT_EQ(old->voeGroups().at(0).fields, (std::vector<int64_t>{101, 102}));

  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto next, Transaction::Open(fs_, base_path_, v2));
  ASSERT_AND_ASSIGN(auto current, next->GetManifest());
  const auto& groups = current->voeGroups();
  EXPECT_EQ(current->summary().file_size, 123);
  EXPECT_EQ(current->summary().memory_size, 0);
  EXPECT_EQ(current->summary().file_size_missing_mask, VOE);
  EXPECT_EQ(current->summary().memory_size_missing_mask, 0);
  ASSERT_EQ(groups.size(), 2);
  EXPECT_EQ(groups[0].fields, std::vector<int64_t>{102});
  EXPECT_EQ(groups[0].files, old->voeGroups()[0].files);
  EXPECT_EQ(groups[0].properties, original.properties);
  EXPECT_EQ(groups[1].group_id, 1);
  EXPECT_EQ(groups[1].fields, std::vector<int64_t>{101});
  EXPECT_TRUE(groups[1].properties.empty());
  EXPECT_EQ(groups[1].files, std::vector<std::string>{base_path_ + kSep + kVoePath + "json"});

  // Conflicting coverage fails atomically, including conflicts with another staged group.
  for (int64_t field : {101, 103, 104}) {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, v2));
    txn->AddVoeGroup({0, {103}, {"c"}}).AddVoeGroup({0, {104, field}, {"d"}});
    EXPECT_TRUE(txn->Commit().status().IsInvalid());
  }
  ASSERT_AND_ASSIGN(auto v3, next->DropVoeField(101).Commit());
  ASSERT_AND_ASSIGN(auto latest, Manifest::ReadFrom(fs_, get_manifest_filepath(base_path_, v3)));
  const auto& retired = latest->voeGroups().at(1);
  EXPECT_EQ(retired.group_id, 1);
  EXPECT_TRUE(retired.fields.empty());
  EXPECT_TRUE(retired.files.empty());

  const VoeGroup group{0, {101}, {"new"}, {{"key", "value"}}};
  Updates add;
  add.AddVoeGroup(group);
  ASSERT_AND_ASSIGN(auto updated, applyUpdates(latest, add));
  EXPECT_EQ(updated->voeGroups().at(2).properties, group.properties);
}

TEST_F(TransactionTest, DataUpdatesPreserveVoeUnlessExplicitlyDropped) {
  ASSERT_AND_ASSIGN(auto original, CreateSampleManifest("/original.parquet", {"100", "101"}));
  original->columnGroups()[0]->files[0].end_index = 5;
  ASSERT_AND_ASSIGN(auto first, Transaction::Open(fs_, base_path_));
  first->AppendFiles(original->columnGroups()).AddVoeGroup({0, {100, 101, 200}, {"shared"}});
  ASSERT_AND_ASSIGN(auto version, first->Commit());
  ASSERT_AND_ASSIGN(auto before, Manifest::ReadFrom(fs_, get_manifest_filepath(base_path_, version)));
  const auto& group = before->voeGroups().at(0);

  Updates append;
  append.AppendFiles(original->columnGroups());
  ASSERT_AND_ASSIGN(auto appended, applyUpdates(before, append));
  EXPECT_EQ(appended->voeGroups().at(0).fields, group.fields);
  EXPECT_EQ(appended->voeGroups()[0].files, group.files);

  ASSERT_AND_ASSIGN(auto replacement, CreateSampleManifest("/after.parquet", {"100", "200"}));
  replacement->columnGroups()[0]->files[0].end_index = 5;
  Updates replace;
  replace.DropColumn("100");
  replace.AddColumnGroup(replacement->columnGroups()[0]);
  ASSERT_AND_ASSIGN(auto replaced, applyUpdates(before, replace));
  EXPECT_EQ(replaced->voeGroups().at(0).fields, group.fields);

  replace.DropVoeField(100);
  ASSERT_AND_ASSIGN(auto revoked, applyUpdates(before, replace));
  EXPECT_EQ(revoked->voeGroups().at(0).fields, (std::vector<int64_t>{101, 200}));
  EXPECT_EQ(revoked->voeGroups()[0].files, group.files);
  EXPECT_EQ(group.fields, (std::vector<int64_t>{100, 101, 200}));
}

// ==================== LOB Files Tests ====================

TEST_F(TransactionTest, AddLobFile) {
  // Create initial transaction to set up manifest
  ASSERT_AND_ASSIGN(auto txn1, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest1, CreateSampleManifest("/dummy1.parquet"));
  txn1->AddColumnGroup(manifest1->columnGroups()[0]);

  // Add LOB file with absolute path (simulating real SegmentWriter behavior)
  // LOB files live at {partition}/lobs/{field_id}/_data/{uuid}.vx
  std::string lob_path = partition_path_ + "/lobs/101/_data/field101_001.vortex";
  LobFileInfo lob1{lob_path, 101, 1000, 900, 1048576, 2097152};
  txn1->AddLobFile(lob1);

  ASSERT_AND_ASSIGN(auto version1, txn1->Commit());
  ASSERT_EQ(version1, 1);

  // Read back and verify - path should be restored to absolute via kLobPath
  ASSERT_AND_ASSIGN(auto txn2, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto read_manifest, txn2->GetManifest());

  ASSERT_EQ(read_manifest->lobFiles().size(), 1);
  EXPECT_EQ(read_manifest->lobFiles()[0].path, lob_path);
  EXPECT_EQ(read_manifest->lobFiles()[0].field_id, 101);
  EXPECT_EQ(read_manifest->lobFiles()[0].total_rows, 1000);
  EXPECT_EQ(read_manifest->lobFiles()[0].valid_rows, 900);
  EXPECT_EQ(read_manifest->lobFiles()[0].file_size_bytes, 1048576);
  EXPECT_EQ(read_manifest->lobFiles()[0].total_bytes, 2097152);
}

TEST_F(TransactionTest, AddMultipleLobFiles) {
  // Create initial transaction
  ASSERT_AND_ASSIGN(auto txn1, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest1, CreateSampleManifest("/dummy1.parquet"));
  txn1->AddColumnGroup(manifest1->columnGroups()[0]);

  // Add multiple LOB files with absolute paths
  txn1->AddLobFile({partition_path_ + "/lobs/101/_data/field101_001.vortex", 101, 1000, 900, 1048576, 2097152});
  txn1->AddLobFile({partition_path_ + "/lobs/101/_data/field101_002.vortex", 101, 2000, 1800, 2097152, 4194304});
  txn1->AddLobFile({partition_path_ + "/lobs/102/_data/field102_001.vortex", 102, 500, 450, 524288, 1048576});

  ASSERT_AND_ASSIGN(auto version1, txn1->Commit());
  ASSERT_EQ(version1, 1);

  // Read back and verify
  ASSERT_AND_ASSIGN(auto txn2, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto read_manifest, txn2->GetManifest());

  ASSERT_EQ(read_manifest->lobFiles().size(), 3);

  // Test getLobFilesForField
  auto field101_files = read_manifest->getLobFilesForField(101);
  ASSERT_EQ(field101_files.size(), 2);

  auto field102_files = read_manifest->getLobFilesForField(102);
  ASSERT_EQ(field102_files.size(), 1);

  auto field999_files = read_manifest->getLobFilesForField(999);
  ASSERT_TRUE(field999_files.empty());
}

TEST_F(TransactionTest, LobFilesPreservedAcrossTransactions) {
  // Transaction 1: Add column groups and LOB files
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy1.parquet"));
    txn->AddColumnGroup(manifest->columnGroups()[0]);
    txn->AddLobFile({partition_path_ + "/lobs/101/_data/field101_001.vortex", 101, 1000, 900, 1048576, 2097152});
    ASSERT_AND_ASSIGN(auto version, txn->Commit());
    ASSERT_EQ(version, 1);
  }

  // Transaction 2: Add more LOB files
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy2.parquet"));
    txn->AppendFiles(manifest->columnGroups());
    txn->AddLobFile({partition_path_ + "/lobs/101/_data/field101_002.vortex", 101, 2000, 1800, 2097152, 4194304});
    ASSERT_AND_ASSIGN(auto previous, txn->GetManifest());
    txn->AddLobFile(previous->lobFiles().at(0));
    ASSERT_AND_ASSIGN(auto version, txn->Commit());
    ASSERT_EQ(version, 2);
  }

  // Keep all three references but charge for the two physical files.
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, txn->GetManifest());

    ASSERT_EQ(manifest->lobFiles().size(), 3);
    EXPECT_EQ(manifest->lobFiles()[0].path, manifest->lobFiles()[2].path);
    EXPECT_EQ(manifest->summary().file_size, 1048576 + 2097152);
    EXPECT_EQ(manifest->summary().memory_size, 2097152 + 4194304);
    EXPECT_EQ(manifest->lobFiles()[0].total_rows, 1000);
    EXPECT_EQ(manifest->lobFiles()[1].total_rows, 2000);
  }
}

TEST_F(TransactionTest, EmptyLobFiles) {
  // Create transaction without LOB files
  ASSERT_AND_ASSIGN(auto txn1, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest1, CreateSampleManifest("/dummy1.parquet"));
  txn1->AddColumnGroup(manifest1->columnGroups()[0]);

  ASSERT_AND_ASSIGN(auto version1, txn1->Commit());
  ASSERT_EQ(version1, 1);

  // Read back and verify empty LOB files
  ASSERT_AND_ASSIGN(auto txn2, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto read_manifest, txn2->GetManifest());

  ASSERT_TRUE(read_manifest->lobFiles().empty());
}

TEST_F(TransactionTest, LobFileInfoEquality) {
  LobFileInfo file1{"path.vortex", 101, 1000, 900, 1048576, 2097152};
  LobFileInfo file2{"path.vortex", 101, 1000, 900, 1048576, 2097152};
  LobFileInfo file3{"different.vortex", 101, 1000, 900, 1048576, 2097152};

  EXPECT_EQ(file1, file2);
  EXPECT_FALSE(file1 == file3);
}

TEST_F(TransactionTest, SchemaBasedMixedLocalFormatsTransactionPath) {
  ASSERT_AND_ASSIGN(auto batch_v1, CreateTestData(schema_, 0, false, 100));

  auto writer_props = properties_;
  ASSERT_EQ(SetValue(writer_props, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
  ASSERT_EQ(SetValue(writer_props, PROPERTY_WRITER_FORMAT, LOON_FORMAT_PARQUET), std::nullopt);
  ASSERT_EQ(SetValue(writer_props, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "id|value,vector,name"), std::nullopt);
  ASSERT_EQ(SetValue(writer_props, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "vortex,parquet,parquet"), std::nullopt);

  ASSERT_AND_ASSIGN(auto cgs_v1,
                    WriteColumnGroups(schema_, batch_v1, std::make_shared<const api::Properties>(writer_props)));
  ASSERT_EQ(cgs_v1->size(), 3);
  EXPECT_EQ((*cgs_v1)[0]->format, LOON_FORMAT_VORTEX);
  EXPECT_EQ((*cgs_v1)[1]->format, LOON_FORMAT_PARQUET);
  EXPECT_EQ((*cgs_v1)[2]->format, LOON_FORMAT_PARQUET);

  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    txn->AppendFiles(*cgs_v1);
    ASSERT_AND_ASSIGN(auto version, txn->Commit());
    ASSERT_EQ(version, 1);
  }

  ASSERT_AND_ASSIGN(auto batch_bad, CreateTestData(schema_, 100, false, 100));
  auto mismatch_props = writer_props;
  ASSERT_EQ(SetValue(mismatch_props, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "parquet,parquet,parquet"), std::nullopt);
  ASSERT_AND_ASSIGN(auto cgs_bad,
                    WriteColumnGroups(schema_, batch_bad, std::make_shared<const api::Properties>(mismatch_props)));
  ASSERT_EQ((*cgs_bad)[0]->format, LOON_FORMAT_PARQUET);

  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    txn->AppendFiles(*cgs_bad);
    auto commit_result = txn->Commit();
    ASSERT_STATUS_NOT_OK(commit_result.status());
    EXPECT_NE(commit_result.status().ToString().find("Format mismatch"), std::string::npos)
        << commit_result.status().ToString();
  }

  ASSERT_AND_ASSIGN(auto batch_v2, CreateTestData(schema_, 100, false, 100));
  ASSERT_AND_ASSIGN(auto cgs_v2,
                    WriteColumnGroups(schema_, batch_v2, std::make_shared<const api::Properties>(writer_props)));
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    txn->AppendFiles(*cgs_v2);
    ASSERT_AND_ASSIGN(auto version, txn->Commit());
    ASSERT_EQ(version, 2);
  }

  auto new_cg = std::make_shared<ColumnGroup>();
  new_cg->columns = {"tag"};
  new_cg->format = LOON_FORMAT_VORTEX;
  new_cg->files = {{.path = base_path_ + "/_data/tag_v3.vortex", .start_index = 0, .end_index = 200}};
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    txn->AddColumnGroup(new_cg);
    ASSERT_AND_ASSIGN(auto version, txn->Commit());
    ASSERT_EQ(version, 3);
  }

  ColumnGroups cgs_v4;
  {
    ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest_v3, txn->GetManifest());
    ASSERT_EQ(manifest_v3->columnGroups().size(), 4);
    for (size_t i = 0; i < manifest_v3->columnGroups().size(); ++i) {
      const auto& existing = manifest_v3->columnGroups()[i];
      auto cg = std::make_shared<ColumnGroup>();
      cg->columns = existing->columns;
      cg->format = existing->format;
      cg->files = {{.path = base_path_ + "/_data/v4_cg" + std::to_string(i) + "." + existing->format,
                    .start_index = 200,
                    .end_index = 300}};
      cgs_v4.push_back(cg);
    }
    txn->AppendFiles(cgs_v4);
    ASSERT_AND_ASSIGN(auto version, txn->Commit());
    ASSERT_EQ(version, 4);
  }

  ASSERT_AND_ASSIGN(auto txn, Transaction::Open(fs_, base_path_, 4));
  ASSERT_AND_ASSIGN(auto manifest_v4, txn->GetManifest());
  ASSERT_EQ(manifest_v4->columnGroups().size(), 4);
  EXPECT_EQ(manifest_v4->columnGroups()[0]->columns, (std::vector<std::string>{"id", "value"}));
  EXPECT_EQ(manifest_v4->columnGroups()[0]->format, LOON_FORMAT_VORTEX);
  EXPECT_EQ(manifest_v4->columnGroups()[0]->files.size(), 3);
  EXPECT_EQ(manifest_v4->columnGroups()[1]->columns, (std::vector<std::string>{"vector"}));
  EXPECT_EQ(manifest_v4->columnGroups()[1]->format, LOON_FORMAT_PARQUET);
  EXPECT_EQ(manifest_v4->columnGroups()[1]->files.size(), 3);
  EXPECT_EQ(manifest_v4->columnGroups()[2]->columns, (std::vector<std::string>{"name"}));
  EXPECT_EQ(manifest_v4->columnGroups()[2]->format, LOON_FORMAT_PARQUET);
  EXPECT_EQ(manifest_v4->columnGroups()[2]->files.size(), 3);
  EXPECT_EQ(manifest_v4->columnGroups()[3]->columns, (std::vector<std::string>{"tag"}));
  EXPECT_EQ(manifest_v4->columnGroups()[3]->format, LOON_FORMAT_VORTEX);
  EXPECT_EQ(manifest_v4->columnGroups()[3]->files.size(), 2);
}

TEST_F(TransactionTest, DropColumnFromMultiColumnGroup) {
  // Initial commit: CG with {"id", "name"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Drop "name" from the CG — should leave {"id"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropColumn("name");
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Read back and verify
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->columns.size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->columns[0], "id");
  }
}

TEST_F(TransactionTest, DropColumnRemovesEmptyCG) {
  // Initial commit: CG with {"solo"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"solo"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Drop "solo" — CG becomes empty, should be removed entirely
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropColumn("solo");
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Read back and verify
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_TRUE(manifest->columnGroups().empty());
  }
}

TEST_F(TransactionTest, DropColumnNotFoundIsNoop) {
  // Initial commit
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Drop nonexistent column + append files — should succeed (noop for the drop)
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropColumn("nonexistent");
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy2.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Verify original columns unchanged
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto read_manifest, read_txn->GetManifest());
    ASSERT_EQ(read_manifest->columnGroups().size(), 1);
    ASSERT_EQ(read_manifest->columnGroups()[0]->columns.size(), 2);
  }
}

TEST_F(TransactionTest, DropColumnAutoDropsIndex) {
  // Initial commit
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"100", "101"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Add index on "name"
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    Index idx;
    idx.column_name = "name";
    idx.field_id = 101;
    idx.index_type = "inverted";
    idx.path = base_path_ + "/_index/name_inverted.idx";
    transaction->AddIndexInfo(idx);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);
  }

  // Drop physical column "101" (schema name "name") — index should also be removed
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropColumn("101");
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 3);

    // Read back and verify
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->columns.size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->columns[0], "100");
    ASSERT_TRUE(manifest->indexes().empty());
  }
}

TEST_F(TransactionTest, DropColumnThenAddSameName) {
  // Initial commit: CG with {"id", "name"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Drop "name", then add a new CG with "name" — should succeed (drop executes first)
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropColumn("name");

    auto new_cg = std::make_shared<ColumnGroup>();
    new_cg->columns = {"name"};
    new_cg->format = LOON_FORMAT_PARQUET;
    new_cg->files = {{.path = base_path_ + "/new_name.parquet"}};
    transaction->AddColumnGroup(new_cg);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Read back: should have 2 CGs — {"id"} and {"name"}
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 2);
  }
}

TEST_F(TransactionTest, AddColumnGroupThenDropColumn) {
  // Initial commit: CG with {"id", "name"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Call AddColumnGroup first, then DropColumn — should also succeed
  // (applyUpdates guarantees drop before add regardless of user call order)
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

    auto new_cg = std::make_shared<ColumnGroup>();
    new_cg->columns = {"name"};
    new_cg->format = LOON_FORMAT_PARQUET;
    new_cg->files = {{.path = base_path_ + "/new_name.parquet"}};
    transaction->AddColumnGroup(new_cg);
    transaction->DropColumn("name");
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Read back: should have 2 CGs — {"id"} and {"name"}
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 2);
  }
}

TEST_F(TransactionTest, DropMultipleColumns) {
  // Initial commit: CG with {"id", "name", "value"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, CreateSampleManifest("/dummy_initial.parquet", {"id", "name", "value"}));
    transaction->AppendFiles(manifest->columnGroups());
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 1);
  }

  // Drop "name" and "value" — should leave {"id"}
  {
    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    transaction->DropColumn("name");
    transaction->DropColumn("value");
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_EQ(committed_version, 2);

    // Read back and verify
    ASSERT_AND_ASSIGN(auto read_txn, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto manifest, read_txn->GetManifest());
    ASSERT_EQ(manifest->columnGroups().size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->columns.size(), 1);
    ASSERT_EQ(manifest->columnGroups()[0]->columns[0], "id");
  }
}

}  // namespace milvus_storage::test
