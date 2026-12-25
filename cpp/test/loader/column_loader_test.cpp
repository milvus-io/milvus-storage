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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <arrow/api.h>
#include <arrow/testing/gtest_util.h>
#include <folly/coro/BlockingWait.h>
#include <gtest/gtest.h>

#include "milvus-storage/column_accessor.h"
#include "milvus-storage/column_loader.h"
#include "milvus-storage/common/config.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/observable.h"
#include "milvus-storage/thread_pool.h"
#include "milvus-storage/writer.h"
#include "test_env.h"

namespace milvus_storage::test {

using namespace milvus_storage::api;

TEST(ColumnLoaderTest, PropertyDefaultsAndValidation) {
  const auto defaults = std::make_shared<const Properties>();
  EXPECT_TRUE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_ASYNC_READ_ENABLED));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED));
  EXPECT_TRUE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_POPULATE));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_WRITEBACK));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_SCALAR_FIELD));
  EXPECT_TRUE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_VECTOR_FIELD));
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP_SCALAR_FIELD), "sync");
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP_VECTOR_FIELD), "disable");
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP_VECTOR_INDEX), "sync");
  EXPECT_EQ(GetValueNoError<uint64_t>(defaults, PROPERTY_LOADER_CELL_TARGET_SIZE), 4ULL << 20);
  EXPECT_EQ(GetValueNoError<uint64_t>(defaults, PROPERTY_LOADER_READ_WINDOW_SIZE), 16ULL << 20);

  Properties values;
  EXPECT_EQ(SetValue(values, PROPERTY_LOADER_WARMUP_SCALAR_FIELD, "async"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_WARMUP_VECTOR_FIELD, "later"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_MMAP_POPULATE, "later"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_READ_WINDOW_SIZE, "bad-size"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_READ_WINDOW_SIZE, "0"), std::nullopt);
}

TEST(ColumnLoaderTest, DiffUsesPhysicalFilesInOrderAndRowRanges) {
  auto group = [](std::string name, std::vector<ColumnGroupFile> files) {
    return std::make_shared<ColumnGroup>(ColumnGroup{{std::move(name)}, LOON_FORMAT_PARQUET, std::move(files)});
  };
  const ColumnGroupFile a{"a.parquet", 0, 4, {}};
  const ColumnGroupFile b{"b.parquet", 0, 4, {}};
  const ColumnGroupFile c{"c.parquet", 0, 8, {}};
  const auto previous = std::make_shared<Manifest>(
      ColumnGroups{group("id", {a, b}), group("name", {c}), group("value", {a, b}), group("old", {c})});
  // Moving name to another group index is harmless. A different slice of the
  // same file or a different sequence of files changes the column's contents.
  const auto target = std::make_shared<Manifest>(ColumnGroups{
      group("name", {c}), group("id", {a, {"b.parquet", 1, 5, {}}}), group("value", {b, a}), group("vector", {c})});
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  const auto loader = ColumnLoader::create(target, schema, std::make_shared<const Properties>());
  ASSERT_AND_ASSIGN(auto initial, loader->diff(nullptr));
  std::sort(initial.added.begin(), initial.added.end());
  EXPECT_EQ(initial.added, (std::vector<std::string>{"id", "name", "value", "vector"}));
  EXPECT_TRUE(initial.removed.empty());
  EXPECT_TRUE(initial.replaced.empty());

  ASSERT_AND_ASSIGN(auto diff, loader->diff(previous));
  std::sort(diff.replaced.begin(), diff.replaced.end());
  EXPECT_EQ(diff.added, std::vector<std::string>{"vector"});
  EXPECT_EQ(diff.replaced, (std::vector<std::string>{"id", "value"}));
  EXPECT_EQ(diff.removed, std::vector<std::string>{"old"});

  // Two columns stay together, one splits off, and another joins from a different group.
  auto together = group("id", {a, b});
  together->columns = {"id", "name", "value"};
  auto merged = group("id", {b, a});
  merged->columns = {"id", "vector", "name"};
  const auto split = std::make_shared<Manifest>(ColumnGroups{merged, group("value", {a, b})});
  const auto old = std::make_shared<Manifest>(ColumnGroups{together, group("vector", {b, a})});
  ASSERT_AND_ASSIGN(auto regrouped,
                    ColumnLoader::create(split, schema, std::make_shared<const Properties>())->diff(old));
  EXPECT_TRUE(regrouped.added.empty());
  EXPECT_TRUE(regrouped.removed.empty());
  EXPECT_EQ(regrouped.replaced, (std::vector<std::string>{"id", "name"}));
}

TEST(ColumnLoaderTest, EstimatesOnlySelectedPhysicalFootersWithoutOpeningFiles) {
  ColumnGroupFile file{"missing.parquet", 0, 3, {{kPropertyFooterSize, "23"}, {kPropertyFileSize, "512"}}};
  auto shared = std::make_shared<ColumnGroup>(ColumnGroup{{"100", "101"}, LOON_FORMAT_PARQUET, {file}});
  auto unknown =
      std::make_shared<ColumnGroup>(ColumnGroup{{"102"}, LOON_FORMAT_PARQUET, {{"other.parquet", 0, 3, {}}}});
  const auto max_size = std::numeric_limits<int64_t>::max();
  auto file_only = std::make_shared<ColumnGroup>(ColumnGroup{
      {"103"}, LOON_FORMAT_PARQUET, {{"large.parquet", 0, 3, {{kPropertyFileSize, std::to_string(max_size)}}}}});
  const auto manifest = std::make_shared<Manifest>(ColumnGroups{shared, unknown, file_only});
  const auto schema = arrow::schema({arrow::field("100", arrow::int64()), arrow::field("101", arrow::int64()),
                                     arrow::field("102", arrow::int64()), arrow::field("103", arrow::int64())});
  const auto loader = ColumnLoader::create(manifest, schema, std::make_shared<const Properties>());
  ASSERT_AND_ASSIGN(auto usage, loader->estimate({"100", "101"}));
  EXPECT_EQ(usage.resident.memory_bytes, 23);
  EXPECT_EQ(usage.resident.file_bytes, 0);
  EXPECT_TRUE(loader->estimate({"102"}).status().IsInvalid());
  ASSERT_AND_ASSIGN(auto fallback, loader->estimate({"103"}));
  EXPECT_EQ(fallback.resident.memory_bytes, max_size);
  EXPECT_TRUE(loader->estimate({"100", "103"}).status().IsCapacityError());
  ASSERT_AND_ASSIGN(auto empty, loader->estimate({}));
  EXPECT_EQ(empty.resident.memory_bytes, 0);
  ASSERT_AND_ASSIGN(auto columns, loader->load({}));
  EXPECT_TRUE(columns.empty());
}

TEST(ColumnLoaderTest, FieldPoliciesControlLazyMetadata) {
  const auto group =
      std::make_shared<ColumnGroup>(ColumnGroup{{"100", "101", "102", "103", "104", "105"},
                                                LOON_FORMAT_PARQUET,
                                                {{"missing.parquet", 0, 3, {{kPropertyFooterSize, "23"}}}}});
  const auto manifest = std::make_shared<Manifest>(ColumnGroups{group});
  const auto schema = arrow::schema({
      arrow::field("100", arrow::int64(), false, arrow::key_value_metadata({"warmup", "mmap"}, {"disable", "true"})),
      arrow::field("101", arrow::int64(), false, arrow::key_value_metadata({"preload"}, {"false"})),
      arrow::field("102", arrow::int64(), false,
                   arrow::key_value_metadata({"allow_lazy", "warmup"}, {"false", "disable"})),
      arrow::field("103", arrow::binary(), false,
                   arrow::key_value_metadata({"is_vector", "has_index"}, {"true", "true"})),
      arrow::field("104", arrow::binary(), false,
                   arrow::key_value_metadata({"is_vector", "has_index"}, {"true", "false"})),
      arrow::field("105", arrow::binary(), false,
                   arrow::key_value_metadata({"is_vector", "has_index", "warmup"}, {"true", "true", "sync"})),
  });
  Properties properties;
  ASSERT_EQ(SetValue(properties, PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED, "false"), std::nullopt);
  const auto no_lazy = ColumnLoader::create(manifest, schema, std::make_shared<const Properties>(properties));
  ASSERT_AND_ASSIGN(auto forced, no_lazy->estimate({"100"}));
  EXPECT_EQ(forced.resident.memory_bytes, 23);
  ASSERT_STATUS_NOT_OK(no_lazy->load({"100"}));

  ASSERT_EQ(SetValue(properties, PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED, "true"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_LOADER_WARMUP_SCALAR_FIELD, "sync"), std::nullopt);
  const auto loader = ColumnLoader::create(manifest, schema, std::make_shared<const Properties>(properties));
  // Explicit field warmup, disabled preload and an indexed vector can all defer opening.
  const std::vector<std::string> deferred{"100", "101", "103"};
  ASSERT_AND_ASSIGN(auto estimate, loader->estimate(deferred));
  EXPECT_EQ(estimate.resident.memory_bytes, 0);
  ASSERT_AND_ASSIGN(auto columns, loader->load(deferred));
  EXPECT_EQ(columns.size(), 3);
  EXPECT_EQ(columns.at(100).num_rows, 3);
  EXPECT_FALSE(columns.at(100).use_mmap);

  ASSERT_AND_ASSIGN(auto mixed, loader->estimate({"100", "102", "101", "104"}));
  EXPECT_EQ(mixed.resident.memory_bytes, 23);

  // Field 105 explicitly overrides the indexed vector policy of "disable".
  for (const auto* field : {"102", "104", "105"}) {
    SCOPED_TRACE(field);
    ASSERT_AND_ASSIGN(auto eager, loader->estimate({field}));
    EXPECT_EQ(eager.resident.memory_bytes, 23);
    ASSERT_STATUS_NOT_OK(loader->load({field}));
  }

  // Reverse the two vector policies. The scalar field override still takes precedence.
  ASSERT_EQ(SetValue(properties, PROPERTY_LOADER_WARMUP_VECTOR_FIELD, "sync"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_LOADER_WARMUP_VECTOR_INDEX, "disable"), std::nullopt);
  const auto overridden = ColumnLoader::create(manifest, schema, std::make_shared<const Properties>(properties));
  ASSERT_AND_ASSIGN(auto indexed, overridden->estimate({"103"}));
  EXPECT_EQ(indexed.resident.memory_bytes, 23);
  ASSERT_AND_ASSIGN(auto deferred_columns, overridden->load({"100", "104"}));
  EXPECT_EQ(deferred_columns.size(), 2);
}

class ColumnLoaderReadTest : public ::testing::TestWithParam<std::tuple<std::string, bool, size_t>> {
  protected:
  void SetUp() override {
    const auto& [backend, async_read, parallelism] = GetParam();
    parallelism_ = parallelism;
    format_ = backend == LOON_FORMAT_VORTEX ? LOON_FORMAT_VORTEX : LOON_FORMAT_PARQUET;
    Properties properties;
    ASSERT_STATUS_OK(InitTestProperties(properties));
    if (format_ == LOON_FORMAT_PARQUET) {
      ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_BACKEND, backend.c_str()), std::nullopt);
    }
    ASSERT_EQ(SetValue(properties, PROPERTY_LOADER_ASYNC_READ_ENABLED, async_read ? "true" : "false"), std::nullopt);
    properties_ = std::make_shared<const Properties>(std::move(properties));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(properties_));
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema());
    ASSERT_AND_ASSIGN(test_batch_, CreateTestData(schema_));
    ThreadPoolHolder::WithSingleton(parallelism_);
  }

  void TearDown() override {
    ThreadPoolHolder::Release();
    if (fs_) {
      ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    }
  }

  const std::string base_path_ = GetTestBasePath("column-loader-test");
  std::string format_;
  size_t parallelism_;
  std::shared_ptr<const Properties> properties_;
  ArrowFileSystemPtr fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::RecordBatch> test_batch_;
};

TEST_P(ColumnLoaderReadTest, CreatesAccessorsFromReader) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format_, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties_);
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  std::shared_ptr<Reader> reader = Reader::create(groups, schema_, nullptr, properties_);
  const auto rows = test_batch_->num_rows();
  const ColumnLoadInfo name{101, "name", 0, rows, true};
  const ColumnLoadInfo id{100, "id", 0, rows, false};

  folly::CancellationSource source;
  source.requestCancellation();
  EXPECT_TRUE(
      ColumnAccessor::create_async(reader, {name}, properties_, source.getToken()).get().status().IsCancelled());
  EXPECT_TRUE(ColumnAccessor::create_async(nullptr, {id}, properties_).get().status().IsInvalid());
  EXPECT_TRUE(ColumnAccessor::create_async(reader, {name, {100, "id", 1, rows, false}}, properties_)
                  .get()
                  .status()
                  .IsInvalid());
  EXPECT_TRUE(ColumnAccessor::create_async(reader, {name, {100, "id", 0, rows + 1, false}}, properties_)
                  .get()
                  .status()
                  .IsInvalid());

  // The caller can release the reader before scheduling the open.
  auto pending = ColumnAccessor::create_async(reader, {name, id}, properties_);
  reader.reset();
  const auto pool = ThreadPoolHolder::GetThreadPool(parallelism_);
  ASSERT_AND_ASSIGN(auto accessors, std::move(pending).via(pool.get()).get());
  ASSERT_EQ(accessors.size(), 2);
  for (int i = 0; i < 2; ++i) {
    ASSERT_AND_ASSIGN(auto scan, accessors[i]->scan_async(0, 1).via(pool.get()).get());
    ASSERT_NE(scan.batch, nullptr);
    EXPECT_TRUE(scan.batch->column(0)->Equals(test_batch_->column(1 - i)->Slice(0, 1)));
  }
}

TEST_P(ColumnLoaderReadTest, ScansAndTakesIndependentBatches) {
  const auto schema = arrow::schema(
      {schema_->field(0), arrow::field("value", arrow::int64(), true,
                                       arrow::key_value_metadata({"PARQUET:field_id", "preload"}, {"102", "false"}))});
  auto manifest = std::make_shared<Manifest>();
  for (const int64_t start : {0, 4}) {
    arrow::Int64Builder values;
    ASSERT_OK(values.Append(10 + start));
    ASSERT_OK(values.AppendNull());
    ASSERT_OK(values.Append(12 + start));
    ASSERT_OK(values.Append(13 + start));
    ASSERT_AND_ASSIGN(auto array, values.Finish());
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format_, schema));
    auto writer = Writer::create(base_path_, schema, std::move(policy), properties_);
    ASSERT_OK(writer->write(arrow::RecordBatch::Make(schema, 4, {test_batch_->column(0)->Slice(start, 4), array})));
    ASSERT_AND_ASSIGN(auto groups, writer->close());
    ASSERT_EQ(groups->size(), 1);
    ASSERT_EQ(groups->front()->files.size(), 1);
    if (start == 0) {
      manifest->columnGroups() = *groups;
      manifest->columnGroups().front()->files.front().start_index = 1;
    } else {
      manifest->columnGroups().front()->files.push_back(groups->front()->files.front());
    }
  }

  // The first file exposes [1, 4), the second [0, 4). Logical value rows are
  // [null, 12, 13, 14, null, 16, 17], with a boundary at row 3.
  const std::weak_ptr<ColumnGroup> source = manifest->columnGroups().front();
  // The deferred value and eager id must stay bound to their own field IDs.
  auto properties = std::make_shared<Properties>(*properties_);
  (*properties)[PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED] = true;
  auto loader = ColumnLoader::create(manifest, schema, properties);
  auto pool = ThreadPoolHolder::GetThreadPool(parallelism_);
  ASSERT_AND_ASSIGN(auto columns, loader->load_async({"value", "id"}).via(pool.get()).get());
  loader.reset();
  manifest.reset();
  ASSERT_EQ(columns.size(), 2);
  EXPECT_EQ(columns.at(102).column_name, "value");
  EXPECT_EQ(columns.at(102).num_rows, 7);
  EXPECT_FALSE(columns.at(102).use_mmap);
  ASSERT_NE(columns.at(102).reader, nullptr);
  EXPECT_EQ(columns.at(100).reader, columns.at(102).reader);
  ASSERT_NE(columns.at(100).accessor, nullptr);
  ASSERT_AND_ASSIGN(auto ids, columns.at(100).accessor->scan_async(0, 1).via(pool.get()).get());
  ASSERT_NE(ids.batch, nullptr);
  ASSERT_EQ(ids.batch->num_columns(), 1);
  ASSERT_EQ(ids.batch->num_rows(), 1);
  EXPECT_TRUE(ids.batch->column(0)->Equals(test_batch_->column(0)->Slice(1, 1)));
  auto accessor = columns.at(102).accessor;
  columns.clear();
  ASSERT_NE(accessor, nullptr);

  ASSERT_AND_ASSIGN(auto infos, accessor->get_chunk_infos_async().via(pool.get()).get());
  ASSERT_NE(infos, nullptr);
  ASSERT_EQ(infos->size(), 2);
  EXPECT_EQ(infos->at(0).global_row_end, 3);
  EXPECT_EQ(infos->at(1).global_row_end, 7);
  ASSERT_AND_ASSIGN(auto first, accessor->scan_async(1, 6).via(pool.get()).get());
  ASSERT_EQ(first.row_offset, 1);
  ASSERT_EQ(first.next_row_offset, 3);
  ASSERT_NE(first.batch, nullptr);
  ASSERT_EQ(first.batch->num_columns(), 1);
  ASSERT_EQ(first.batch->num_rows(), 2);
  EXPECT_EQ(get_batch_pin(*first.batch), nullptr);
#ifdef BUILD_WITH_FIU
  // A second scan must still read the source and preserve its error code.
  {
    ScopedFiuFault fault(FIUKEY_COLUMN_GROUP_READ_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);
    const auto failed = accessor->scan_async(1, 1).via(pool.get()).get();
    EXPECT_TRUE(failed.status().IsIOError()) << failed.status();
    EXPECT_NE(failed.status().message().find(FIUKEY_COLUMN_GROUP_READ_FAIL), std::string::npos);
  }
#endif
  ASSERT_AND_ASSIGN(auto next, accessor->scan_async(first.next_row_offset, 4).via(pool.get()).get());
  // Segcore drives the deferred chunk scan on the waiting query thread.
  ASSERT_AND_ASSIGN(auto chunk, folly::coro::blockingWait(accessor->scan_async(1)));
  ASSERT_AND_ASSIGN(auto reread, folly::coro::blockingWait(accessor->scan_async(0)));
  ASSERT_NE(reread.batch, nullptr);
  EXPECT_TRUE(reread.batch->column(0)->IsNull(0));
  ASSERT_EQ(chunk.row_offset, 3);
  ASSERT_EQ(chunk.next_row_offset, 7);
  ASSERT_NE(chunk.batch, nullptr);
  ASSERT_NE(next.batch, nullptr);
  EXPECT_TRUE(chunk.batch->Equals(*next.batch));
  EXPECT_TRUE(chunk.batch->column(0)->IsNull(1));
  ASSERT_AND_ASSIGN(auto eof, accessor->scan_async(7, 1).via(pool.get()).get());
  EXPECT_EQ(eof.batch, nullptr);
  EXPECT_EQ(eof.row_offset, 7);
  EXPECT_EQ(eof.next_row_offset, 7);

  ASSERT_AND_ASSIGN(auto empty, accessor->take_async({}).via(pool.get()).get());
  EXPECT_TRUE(empty.batches.empty());
  EXPECT_TRUE(empty.rows.empty());
#ifdef BUILD_WITH_FIU
  {
    ScopedFiuFault fault(FIUKEY_TAKE_ROWS_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);
    const auto failed = accessor->take_async({0}).via(pool.get()).get();
    EXPECT_TRUE(failed.status().IsIOError()) << failed.status();
    EXPECT_NE(failed.status().message().find(FIUKEY_TAKE_ROWS_FAIL), std::string::npos);
  }
#endif
  const std::vector<int64_t> offsets{6, 0, 6, 2, 4, 1};
  // Submit all three operations on the same accessor before waiting for any of them.
  auto scanning = accessor->scan_async(1).via(pool.get());
  auto taking = accessor->take_async(offsets, parallelism_).via(pool.get());
  auto opening = accessor->get_chunk_infos_async().via(pool.get());
  accessor.reset();
  ASSERT_AND_ASSIGN(auto concurrent_scan, std::move(scanning).get());
  ASSERT_AND_ASSIGN(auto take, std::move(taking).get());
  ASSERT_AND_ASSIGN(auto concurrent_infos, std::move(opening).get());
  ASSERT_NE(concurrent_scan.batch, nullptr);
  EXPECT_TRUE(concurrent_scan.batch->Equals(*chunk.batch));
  ASSERT_NE(concurrent_infos, nullptr);
  ASSERT_EQ(concurrent_infos->size(), infos->size());
  EXPECT_EQ(concurrent_infos->at(0).global_row_end, 3);
  EXPECT_EQ(concurrent_infos->at(1).global_row_end, 7);
  // Keeping the metadata snapshot and Arrow results must not retain a ChunkReader.
  EXPECT_TRUE(source.expired());
  ASSERT_EQ(infos->back().global_row_end, 7);
  ASSERT_EQ(take.rows.size(), offsets.size());
  // Only the five distinct rows should be retained, even across file boundaries.
  int64_t retained_rows = 0;
  for (const auto& batch : take.batches) {
    retained_rows += batch->num_rows();
  }
  EXPECT_EQ(retained_rows, 5);
  EXPECT_EQ(take.rows[0].batch_index, take.rows[2].batch_index);
  EXPECT_EQ(take.rows[0].row_index, take.rows[2].row_index);
  for (size_t i = 0; i < offsets.size(); ++i) {
    const auto& ref = take.rows[i];
    ASSERT_LT(static_cast<size_t>(ref.batch_index), take.batches.size());
    const auto& batch = take.batches[ref.batch_index];
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->num_columns(), 1);
    EXPECT_EQ(get_batch_pin(*batch), nullptr);
    ASSERT_GE(ref.row_index, 0);
    ASSERT_LT(ref.row_index, batch->num_rows());
    const auto values = std::static_pointer_cast<arrow::Int64Array>(batch->column(0));
    if (offsets[i] == 0 || offsets[i] == 4) {
      EXPECT_TRUE(values->IsNull(ref.row_index));
    } else {
      ASSERT_TRUE(values->IsValid(ref.row_index));
      EXPECT_EQ(values->Value(ref.row_index), offsets[i] + 11);
    }
  }
  // Prior scans remain usable even after subsequent reads and destruction of the accessor.
  EXPECT_EQ(std::static_pointer_cast<arrow::Int64Array>(first.batch->column(0))->Value(0), 12);
}

TEST_P(ColumnLoaderReadTest, ReopensChunkReadersWithTheReadersMetadataCache) {
  if (!IsLocalFileSystem(fs_)) {
    GTEST_SKIP() << "Exact footer I/O assertions use local files";
  }
  auto group = std::make_shared<ColumnGroup>();
  group->columns = schema_->field_names();
  group->format = format_;
  for (int i = 0; i < 2; ++i) {
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format_, schema_));
    auto writer = Writer::create(base_path_, schema_, std::move(policy), properties_);
    ASSERT_OK(writer->write(test_batch_));
    ASSERT_AND_ASSIGN(auto groups, writer->close());
    ASSERT_EQ(groups->size(), 1);
    ASSERT_EQ(groups->front()->files.size(), 1);
    group->files.push_back(groups->front()->files.front());
  }
  ASSERT_NE(group->files.front().path, group->files.back().path);
  const auto manifest = std::make_shared<Manifest>(ColumnGroups{group});
  const auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);

  for (const bool cache : {true, false}) {
    SCOPED_TRACE(cache);
    auto properties = std::make_shared<Properties>(*properties_);
    (*properties)[PROPERTY_READER_METADATA_CACHE_ENABLE] = cache;
    const auto loader = ColumnLoader::create(manifest, schema_, properties);
    metrics->Reset();
    ASSERT_AND_ASSIGN(auto single, loader->load({"id"}));
    ASSERT_EQ(single.size(), 1);
    const auto single_reads = metrics->GetReadCount();
    ASSERT_GT(single_reads, 0);

    // With the cache off, an extra open per eager sibling would read the footer again.
    metrics->Reset();
    ASSERT_AND_ASSIGN(auto columns, loader->load({"name", "id", "value"}));
    EXPECT_EQ(metrics->GetReadCount(), single_reads);
    EXPECT_EQ(columns.at(101).reader, columns.at(100).reader);
    EXPECT_NE(columns.at(101).accessor, columns.at(100).accessor);
    ASSERT_AND_ASSIGN(auto name, columns.at(101).accessor->scan_async(0, 1).get());
    ASSERT_NE(name.batch, nullptr);
    EXPECT_TRUE(name.batch->column(0)->Equals(test_batch_->column(1)->Slice(0, 1)));

    // A fresh ChunkReader only needs to re-read the footer when the top-level cache is disabled.
    metrics->Reset();
    ASSERT_AND_ASSIGN(auto infos, columns.at(100).accessor->get_chunk_infos_async().get());
    ASSERT_EQ(infos->size(), group->files.size());
    const auto metadata_reads = metrics->GetReadCount();
    const auto metadata_bytes = metrics->GetReadBytes();
    if (cache) {
      EXPECT_EQ(metadata_reads, 0);
      EXPECT_EQ(metadata_bytes, 0);
    } else {
      EXPECT_GT(metadata_reads, 0);
      EXPECT_GT(metadata_bytes, 0);
    }

    // Bound each scan by a data read on an open ChunkReader plus one metadata open.
    // With a warm Reader cache the metadata budget above is zero.
    const auto& column = columns.at(100);
    auto projection = std::make_shared<std::vector<std::string>>(1, "id");
    ASSERT_AND_ASSIGN(auto reader, column.reader->get_chunk_reader(0, projection));
    const auto async_read = GetValueNoError<bool>(properties_, PROPERTY_LOADER_ASYNC_READ_ENABLED);
    for (int64_t i = 0; i < static_cast<int64_t>(infos->size()); ++i) {
      metrics->Reset();
      ASSERT_AND_ASSIGN(auto baseline, async_read ? reader->get_chunks_async({i}, 1).get() : reader->get_chunks({i}));
      ASSERT_EQ(baseline.size(), 1);
      const auto reads = metrics->GetReadCount();
      const auto bytes = metrics->GetReadBytes();
      metrics->Reset();
      ASSERT_AND_ASSIGN(auto scanned, column.accessor->scan_async(i).get());
      EXPECT_LE(metrics->GetReadCount(), reads + metadata_reads);
      EXPECT_LE(metrics->GetReadBytes(), bytes + metadata_bytes);
      ASSERT_NE(scanned.batch, nullptr);
      EXPECT_TRUE(scanned.batch->Equals(*baseline.front()));
      EXPECT_EQ(scanned.row_offset, i * test_batch_->num_rows());
    }
  }
}

TEST_P(ColumnLoaderReadTest, ChecksBoundsAndCancellation) {
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy("id|name,value|vector", format_, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties_);
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 2);
  auto loader = ColumnLoader::create(std::make_shared<Manifest>(*groups), schema_, properties_);
  const auto pool = ThreadPoolHolder::GetThreadPool(parallelism_);
  folly::CancellationSource source;
  source.requestCancellation();
  const auto token = source.getToken();
  const std::vector<std::string> names{"name", "value", "id"};
  EXPECT_TRUE(loader->load_async(names, token).via(pool.get()).get().status().IsCancelled());

  // Retry the interleaved request. Grouping must preserve the field ID and each single-column projection.
  ASSERT_AND_ASSIGN(auto columns, loader->load(names));
  ASSERT_EQ(columns.size(), names.size());
  for (int i = 0; i < 3; ++i) {
    const auto& column = columns.at(100 + i);
    EXPECT_EQ(column.column_name, schema_->field(i)->name());
    ASSERT_AND_ASSIGN(auto scan, column.accessor->scan_async(0, 1).via(pool.get()).get());
    ASSERT_NE(scan.batch, nullptr);
    ASSERT_EQ(scan.batch->num_columns(), 1);
    EXPECT_TRUE(scan.batch->column(0)->Equals(test_batch_->column(i)->Slice(0, 1)));
    ASSERT_AND_ASSIGN(auto take, folly::coro::blockingWait(column.accessor->take_async({0, 1})));
    ASSERT_EQ(take.batches.size(), 1);
    ASSERT_EQ(take.batches.front()->num_columns(), 1);
    EXPECT_TRUE(take.batches.front()->column(0)->Equals(test_batch_->column(i)->Slice(0, 2)));
  }
  const auto& accessor = columns.at(100).accessor;
  ASSERT_NE(accessor, nullptr);
  EXPECT_TRUE(accessor->get_chunk_infos_async(token).via(pool.get()).get().status().IsCancelled());
  EXPECT_TRUE(accessor->scan_async(0, 1, "", token).via(pool.get()).get().status().IsCancelled());
  EXPECT_TRUE(accessor->take_async({0}, parallelism_, token).via(pool.get()).get().status().IsCancelled());
  EXPECT_TRUE(accessor->scan_async(0, 1, "id = 1").via(pool.get()).get().status().IsNotImplemented());
  EXPECT_TRUE(accessor->scan_async(-1, 1).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(-1).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(0, 0).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(0, -1).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(test_batch_->num_rows() + 1, 1).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(test_batch_->num_rows()).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->take_async({-1}).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->take_async({test_batch_->num_rows()}).via(pool.get()).get().status().IsInvalid());
}

TEST_P(ColumnLoaderReadTest, ValidatesManifestCoverageOnFirstOpen) {
  const auto empty_group = std::make_shared<ColumnGroup>(ColumnGroup{{"id"}, format_, {}});
  const auto empty = ColumnLoader::create(std::make_shared<Manifest>(ColumnGroups{empty_group}), schema_, properties_);
  ASSERT_AND_ASSIGN(auto columns, empty->load({"id"}));
  const auto& column = columns.at(100);
  EXPECT_EQ(column.num_rows, 0);
  ASSERT_AND_ASSIGN(auto infos, column.accessor->get_chunk_infos_async().get());
  ASSERT_NE(infos, nullptr);
  EXPECT_TRUE(infos->empty());
  ASSERT_AND_ASSIGN(auto eof, column.accessor->scan_async(0, 1).get());
  EXPECT_EQ(eof.batch, nullptr);
  EXPECT_EQ(eof.next_row_offset, 0);
  EXPECT_TRUE(column.accessor->scan_async(0).get().status().IsInvalid());
  EXPECT_TRUE(column.accessor->take_async({0}).get().status().IsInvalid());

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format_, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties_);
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 1);
  ASSERT_FALSE(groups->front()->files.empty());
  ++groups->front()->files.back().end_index;
  const auto manifest = std::make_shared<Manifest>(*groups);
  const auto eager = ColumnLoader::create(manifest, schema_, properties_);
  const auto failed = eager->load({"id"});
  ASSERT_TRUE(failed.status().IsInvalid()) << failed.status();
  EXPECT_NE(failed.status().message().find("differs from manifest"), std::string::npos);

  auto options = std::make_shared<Properties>(*properties_);
  (*options)[PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED] = true;
  (*options)[PROPERTY_LOADER_WARMUP_SCALAR_FIELD] = std::string("disable");
  const auto lazy = ColumnLoader::create(manifest, schema_, options);
  ASSERT_AND_ASSIGN(auto deferred, lazy->load({"id"}));
  const auto& accessor = deferred.at(100).accessor;
  EXPECT_TRUE(accessor->get_chunk_infos_async().get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(0).get().status().IsInvalid());
}

INSTANTIATE_TEST_SUITE_P(Formats,
                         ColumnLoaderReadTest,
                         ::testing::Combine(::testing::Values("cpp", "rust", LOON_FORMAT_VORTEX),
                                            ::testing::Bool(),
                                            ::testing::Values(1, 4)));

}  // namespace milvus_storage::test
