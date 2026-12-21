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

#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <new>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <arrow/api.h>
#include <arrow/util/base64.h>
#include <arrow/util/thread_pool.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/api.h>
#include <arrow/testing/gtest_util.h>
#include <folly/coro/BlockingWait.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/ManualExecutor.h>
#include <folly/OperationCancelled.h>
#include <folly/executors/ManualExecutor.h>
#include <folly/synchronization/Baton.h>
#include <nlohmann/json.hpp>
#include <parquet/exception.h>

#include "include/test_env.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/writer.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/column_groups.h"
#include "milvus-storage/column_loader.h"
#include "milvus-storage/format/column_group_lazy_reader.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/column_group_writer.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/thread_pool.h"
#include "milvus-storage/transaction/transaction.h"
#include "test_env.h"

namespace milvus_storage::test {

using namespace milvus_storage::api;
using namespace milvus_storage::api::transaction;

namespace {

constexpr int64_t kPrebufferTestRows = 5120;
constexpr int32_t kPrebufferFixedBinaryWidth = 2048;
constexpr int64_t kPrebufferSmallHoleLimit = 1;
constexpr int64_t kPrebufferLargeHoleLimit = 128LL * 1024;
constexpr int64_t kPrebufferRangeSizeLimit = 64LL * 1024 * 1024;

class CountingTaskObserver final : public folly::ThreadPoolExecutor::TaskObserver {
  public:
  void taskEnqueued(const folly::ThreadPoolExecutor::TaskInfo&) noexcept override { ++count; }

  std::atomic<size_t> count{0};
};

class CountingExecutor final : public folly::Executor {
  public:
  void add(folly::Func func) override {
    add_count_.fetch_add(1, std::memory_order_relaxed);
    executor_.add(std::move(func));
  }

  int add_count() const { return add_count_.load(std::memory_order_relaxed); }

  private:
  std::atomic<int> add_count_{0};
  folly::CPUThreadPoolExecutor executor_{1};
};

class RejectOnceExecutor final : public folly::Executor {
  public:
  explicit RejectOnceExecutor(folly::Executor& executor) : executor_(executor) {}

  void add(folly::Func func) override {
    if (add_count_.fetch_add(1) == reject_at_.load()) {
      rejected_.post();
      throw std::runtime_error("intentional executor rejection");
    }
    executor_.add(std::move(func));
  }

  void reject_after(int accepted) {
    rejected_.reset();
    reject_at_.store(add_count_.load() + accepted);
  }

  bool wait_for_rejection() { return rejected_.try_wait_for(std::chrono::seconds(5)); }

  private:
  folly::Executor& executor_;
  std::atomic<int> add_count_{0};
  std::atomic<int> reject_at_{-1};
  folly::Baton<> rejected_;
};

class SyncOnlyChunkReader final : public ChunkReader {
  public:
  [[nodiscard]] size_t total_number_of_chunks() const override { return 3; }

  [[nodiscard]] arrow::Result<std::vector<int64_t>> get_chunk_indices(
      const std::vector<int64_t>& row_indices) override {
    return row_indices;
  }

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatch>> get_chunk(int64_t /*chunk_index*/) override {
    return nullptr;
  }

  [[nodiscard]] arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> get_chunks(
      const std::vector<int64_t>& chunk_indices, size_t parallelism = 1) override {
    last_parallelism = parallelism;
    last_chunk_indices = chunk_indices;
    return std::vector<std::shared_ptr<arrow::RecordBatch>>(chunk_indices.size());
  }

  [[nodiscard]] arrow::Result<std::vector<uint64_t>> get_chunk_estimated_size() override {
    return std::vector<uint64_t>{0, 0, 0};
  }

  [[nodiscard]] arrow::Result<std::vector<std::vector<uint64_t>>> get_chunk_column_estimated_size() override {
    return arrow::Status::NotImplemented("Column estimates are not provided by this test reader");
  }

  [[nodiscard]] arrow::Result<std::vector<uint64_t>> get_chunk_rows() override {
    return std::vector<uint64_t>{0, 0, 0};
  }

  size_t last_parallelism = 0;
  std::vector<int64_t> last_chunk_indices;
};

class SyncOnlyReader final : public Reader {
  public:
  [[nodiscard]] std::shared_ptr<ColumnGroups> get_column_groups() const override { return nullptr; }

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> get_record_batch_reader(
      const std::string& /*predicate*/, folly::Executor::KeepAlive<>, size_t) const override {
    return nullptr;
  }

  [[nodiscard]] arrow::Result<std::unique_ptr<ChunkReader>> get_chunk_reader(
      int64_t column_group_index,
      const std::shared_ptr<std::vector<std::string>>& needed_columns = nullptr) const override {
    last_column_group_index = column_group_index;
    last_chunk_needed_columns = needed_columns;
    std::unique_ptr<ChunkReader> reader = std::make_unique<SyncOnlyChunkReader>();
    return arrow::Result<std::unique_ptr<ChunkReader>>(std::move(reader));
  }

  [[nodiscard]] arrow::Result<std::shared_ptr<arrow::Table>> take(
      const std::vector<int64_t>& row_indices,
      size_t parallelism = 1,
      const std::shared_ptr<std::vector<std::string>>& needed_columns = nullptr) override {
    last_row_indices = row_indices;
    last_take_parallelism = parallelism;
    last_take_needed_columns = needed_columns;
    return arrow::Table::MakeEmpty(arrow::schema({}));
  }

  void set_keyretriever(const std::function<std::string(const std::string&)>& /*callback*/) override {}

  mutable int64_t last_column_group_index = -1;
  mutable std::shared_ptr<std::vector<std::string>> last_chunk_needed_columns;
  size_t last_take_parallelism = 0;
  std::vector<int64_t> last_row_indices;
  std::shared_ptr<std::vector<std::string>> last_take_needed_columns;
};

#ifdef BUILD_WITH_FIU
std::once_flag api_writer_reader_fiu_init_flag;
#endif

std::shared_ptr<arrow::Schema> MakePrebufferFixedBinarySchema() {
  auto embedding = arrow::field("embedding", arrow::fixed_size_binary(kPrebufferFixedBinaryWidth), false,
                                arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"102"}));
  return arrow::schema({embedding});
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakePrebufferFixedBinaryBatch(
    const std::shared_ptr<arrow::Schema>& schema) {
  arrow::FixedSizeBinaryBuilder builder(arrow::fixed_size_binary(kPrebufferFixedBinaryWidth));
  std::vector<uint8_t> value(kPrebufferFixedBinaryWidth);
  for (int64_t row = 0; row < kPrebufferTestRows; ++row) {
    for (int32_t i = 0; i < kPrebufferFixedBinaryWidth; ++i) {
      value[i] = static_cast<uint8_t>((row * 131 + i * 17) & 0xff);
    }
    ARROW_RETURN_NOT_OK(builder.Append(value.data()));
  }

  ARROW_ASSIGN_OR_RAISE(auto array, builder.Finish());
  return arrow::RecordBatch::Make(schema, kPrebufferTestRows, {array});
}

api::Properties MakePrebufferReadProperties(const std::shared_ptr<const api::Properties>& base_properties,
                                            int64_t hole_size_limit) {
  auto properties = *base_properties;
  SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, std::to_string(hole_size_limit).c_str());
  SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT,
           std::to_string(kPrebufferRangeSizeLimit).c_str());
  SetValue(properties, PROPERTY_READER_RECORD_BATCH_MAX_SIZE, std::to_string(kPrebufferRangeSizeLimit).c_str());
  return properties;
}

}  // namespace

TEST(ChunkReaderDefaultAsyncTest, DefaultAsyncDelegatesToSyncGetChunks) {
  SyncOnlyChunkReader reader;
  std::vector<int64_t> chunk_indices = {2, 1};

  ASSERT_AND_ASSIGN(auto chunks, std::move(reader.get_chunks_async(chunk_indices, 7)).get());

  EXPECT_EQ(chunks.size(), chunk_indices.size());
  EXPECT_EQ(reader.last_chunk_indices, chunk_indices);
  EXPECT_EQ(reader.last_parallelism, 7);

  ASSERT_AND_ASSIGN(auto default_chunks, std::move(reader.get_chunks_async(chunk_indices)).get());
  EXPECT_EQ(default_chunks.size(), chunk_indices.size());
  EXPECT_EQ(reader.last_parallelism, 1);

  folly::CancellationSource cancellation;
  cancellation.requestCancellation();
  const auto cancelled = reader.get_chunks_async({0}, 9, cancellation.getToken()).get();
  EXPECT_TRUE(cancelled.status().IsCancelled()) << cancelled.status();
  EXPECT_EQ(reader.last_chunk_indices, chunk_indices);
  EXPECT_EQ(reader.last_parallelism, 1);
}

TEST(ReaderDefaultAsyncTest, DefaultAsyncDelegatesToSyncMethods) {
  SyncOnlyReader reader;
  auto needed_columns = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"a"});

  ASSERT_AND_ASSIGN(auto chunk_reader, std::move(reader.get_chunk_reader_async(5, needed_columns)).get());
  EXPECT_NE(chunk_reader, nullptr);
  EXPECT_EQ(reader.last_column_group_index, 5);
  EXPECT_EQ(reader.last_chunk_needed_columns, needed_columns);

  std::vector<int64_t> row_indices = {1, 3};
  ASSERT_AND_ASSIGN(auto table, std::move(reader.take_async(row_indices, 9, needed_columns)).get());
  EXPECT_EQ(table->num_columns(), 0);
  EXPECT_EQ(reader.last_row_indices, row_indices);
  EXPECT_EQ(reader.last_take_parallelism, 9);
  EXPECT_EQ(reader.last_take_needed_columns, needed_columns);

  folly::CancellationSource cancellation;
  cancellation.requestCancellation();
  const auto cancelled_open = reader.get_chunk_reader_async(6, nullptr, cancellation.getToken()).get();
  const auto cancelled_take = reader.take_async({0}, 2, nullptr, cancellation.getToken()).get();
  EXPECT_TRUE(cancelled_open.status().IsCancelled()) << cancelled_open.status();
  EXPECT_TRUE(cancelled_take.status().IsCancelled()) << cancelled_take.status();
  EXPECT_EQ(reader.last_column_group_index, 5);
  EXPECT_EQ(reader.last_chunk_needed_columns, needed_columns);
  EXPECT_EQ(reader.last_row_indices, row_indices);
  EXPECT_EQ(reader.last_take_parallelism, 9);
}

// Verifies arr->Value(access_row) matches the CreateTestData pattern for col_name
// evaluated at source_row. For a full-table read access_row == source_row; for take()
// results they differ (access_row indexes into the sliced batch, source_row is the
// original global row index whose data should be there).
//   id[i]=i, name[i]="name_"+i, value[i]=i*1.5, vector[i]=[i*0.1+0..i*0.1+3]
static inline void ExpectStandardTestValue(const std::shared_ptr<arrow::Array>& arr,
                                           const std::string& col_name,
                                           int64_t access_row,
                                           int64_t source_row) {
  SCOPED_TRACE("ExpectStandardTestValue col=" + col_name + " access=" + std::to_string(access_row) +
               " source=" + std::to_string(source_row));
  if (col_name == "id") {
    EXPECT_EQ(std::static_pointer_cast<arrow::Int64Array>(arr)->Value(access_row), source_row);
  } else if (col_name == "name") {
    std::string expected = "name_" + std::to_string(source_row);
    if (arr->type()->id() == arrow::Type::STRING) {
      EXPECT_EQ(std::static_pointer_cast<arrow::StringArray>(arr)->GetString(access_row), expected);
    } else if (arr->type()->id() == arrow::Type::STRING_VIEW) {
      EXPECT_EQ(std::static_pointer_cast<arrow::StringViewArray>(arr)->GetString(access_row), expected);
    } else {
      FAIL() << "unexpected name column type: " << arr->type()->ToString();
    }
  } else if (col_name == "value") {
    EXPECT_DOUBLE_EQ(std::static_pointer_cast<arrow::DoubleArray>(arr)->Value(access_row), source_row * 1.5);
  } else if (col_name == "vector") {
    auto list_arr = std::static_pointer_cast<arrow::ListArray>(arr);
    auto slice = list_arr->value_slice(access_row);
    auto float_arr = std::static_pointer_cast<arrow::FloatArray>(slice);
    ASSERT_EQ(float_arr->length(), 4);
    for (int j = 0; j < 4; ++j) {
      EXPECT_FLOAT_EQ(float_arr->Value(j), source_row * 0.1f + j);
    }
  } else {
    FAIL() << "ExpectStandardTestValue: unknown col_name " << col_name;
  }
}

// Convenience for full-table reads (access_row == source_row).
static inline void ExpectStandardTestValue(const std::shared_ptr<arrow::Array>& arr,
                                           const std::string& col_name,
                                           int64_t row) {
  ExpectStandardTestValue(arr, col_name, row, row);
}

class APIWriterReaderTest : public ::testing::TestWithParam<std::tuple<std::string, size_t>> {
  protected:
  void SetUp() override {
#ifdef BUILD_WITH_FIU
    ASSERT_EQ(0, InitFiuOnce());
#endif
    // Clean manifest cache to avoid stale entries from previous tests
    milvus_storage::api::Manifest::CleanCache();
    // Create temporary directory for test files
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));

    base_path_ = GetTestBasePath("api-writer-reader-test");
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));

    // Create a simple test schema with field IDs required by packed writer
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema());

    // Create test data
    ASSERT_AND_ASSIGN(test_batch_, CreateTestData(schema_));

    // Get format and parallelism
    format = std::get<0>(GetParam());
    parallelism_ = std::get<1>(GetParam());

    // Initialize thread pool
    ThreadPoolHolder::WithSingleton(parallelism_);
  }

  void TearDown() override {
#ifdef BUILD_WITH_FIU
    std::call_once(api_writer_reader_fiu_init_flag, []() { FIU_INIT(); });
    FIU_DISABLE_FAULT(FIUKEY_WRITER_INIT_COLUMN_GROUP_WRITERS_FAIL);
#endif

    // Clean up test directory
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ThreadPoolHolder::Release();
  }

  protected:
  std::string format;
  size_t parallelism_;
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::string base_path_;
  std::shared_ptr<arrow::RecordBatch> test_batch_;
  milvus_storage::api::Properties properties_;
};

class VortexWriterBufferTest : public APIWriterReaderTest {};

TEST_P(APIWriterReaderTest, SingleColumnGroupWriteRead) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer_properties = std::make_shared<const Properties>(properties_);
  std::weak_ptr<const Properties> weak_writer_properties = writer_properties;
  auto writer = Writer::create(base_path_, schema_, std::move(policy), writer_properties);
  ASSERT_NE(writer, nullptr);
  writer_properties.reset();
  EXPECT_FALSE(weak_writer_properties.expired());

  // Write test data
  ASSERT_OK(writer->write(test_batch_));

  // Close and get cgs
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();
  writer.reset();
  EXPECT_TRUE(weak_writer_properties.expired());

  EXPECT_EQ(cgs->size(), 1);
  auto column_groups = *cgs;
  EXPECT_EQ(column_groups[0]->format, format);
  EXPECT_EQ(column_groups[0]->columns.size(), 4);

  auto reader_properties = std::make_shared<const Properties>(properties_);
  std::weak_ptr<const Properties> weak_reader_properties = reader_properties;
  auto reader = Reader::create(cgs, schema_, nullptr, reader_properties);

  ASSERT_NE(reader, nullptr);
  reader_properties.reset();
  EXPECT_FALSE(weak_reader_properties.expired());

  // Test get_record_batch_reader (uses PackedRecordBatchReader internally)
  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();
  // A child reader must retain the shared configuration independently of its parent.
  reader.reset();
  EXPECT_FALSE(weak_reader_properties.expired());

  std::shared_ptr<arrow::RecordBatch> batch;
  ASSERT_OK(batch_reader->ReadNext(&batch));
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->num_rows(), 100);
  EXPECT_EQ(batch->num_columns(), 4);

  // Verify data content matches
  // EXPECT_TRUE(batch->Equals(*test_batch_, false));

  // Read until end to verify complete data
  ASSERT_OK(batch_reader->ReadNext(&batch));
  EXPECT_EQ(batch, nullptr);  // Should be at end
  batch_reader.reset();
  EXPECT_TRUE(weak_reader_properties.expired());
}

TEST_P(APIWriterReaderTest, SchemaBasedColumnGroupWriteRead) {
  // Test writing with SchemaBasedColumnGroupPolicy
  std::string patterns = "id|value,name,vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  // Write test data
  ASSERT_OK(writer->write(test_batch_));

  // Close and get cgs
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Verify cgs has multiple column groups
  auto column_groups = *cgs;
  EXPECT_EQ(column_groups.size(), 3);

  // Test reading without column projection first (column groups may not contain all columns)
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // Test chunk reader
  auto chunk_reader_result = reader->get_chunk_reader(0);
  ASSERT_TRUE(chunk_reader_result.ok()) << chunk_reader_result.status().ToString();
  auto chunk_reader = std::move(chunk_reader_result).ValueOrDie();
  ASSERT_NE(chunk_reader, nullptr);
  auto chunk_result = chunk_reader->get_chunk(0);
  ASSERT_TRUE(chunk_result.ok()) << chunk_result.status().ToString();
  auto chunk = std::move(chunk_result).ValueOrDie();
  ASSERT_NE(chunk, nullptr);
  EXPECT_GT(chunk->num_rows(), 0);
}

TEST_P(APIWriterReaderTest, SizeBasedColumnGroupPolicy) {
  // Test SizeBasedColumnGroupPolicy
  int64_t max_avg_column_size = 1000;  // bytes
  int64_t max_columns_in_group = 2;

  ASSERT_AND_ASSIGN(auto policy, CreateSizeBasePolicy(max_avg_column_size, max_columns_in_group, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  // Write test data (this should trigger sampling)
  ASSERT_OK(writer->write(test_batch_));

  // Close and get cgs
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Verify that policy created multiple groups based on size
  auto column_groups = *cgs;
  EXPECT_GE(column_groups.size(), 1);

  // Verify that no group exceeds max columns
  for (const auto& group : column_groups) {
    EXPECT_LE(group->columns.size(), static_cast<size_t>(max_columns_in_group));
  }
}

#ifdef BUILD_WITH_FIU
TEST_P(APIWriterReaderTest, WriterCloseAfterInitColumnGroupWritersFail) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "This cleanup path is covered with parquet format only";
  }
  ASSERT_EQ(0, InitFiuOnce());

  FIU_ENABLE_FAULT_ONETIME(FIUKEY_WRITER_INIT_COLUMN_GROUP_WRITERS_FAIL);

  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy("id,name,value,vector", format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  auto status = writer->write(test_batch_);
  ASSERT_FALSE(status.ok());
  EXPECT_TRUE(status.ToString().find(FIUKEY_WRITER_INIT_COLUMN_GROUP_WRITERS_FAIL) != std::string::npos);

  auto close_result = writer->close();
  ASSERT_TRUE(close_result.ok()) << close_result.status().ToString();
  auto cgs = std::move(close_result).ValueOrDie();
  ASSERT_NE(cgs, nullptr);
  EXPECT_TRUE(cgs->empty());
}
#endif

TEST_P(APIWriterReaderTest, ColumnSizeSerializationFailureOmitsProperty) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Exercise metadata serialization with the Parquet writer";
  }

  const auto schema = arrow::schema({schema_->field(0)->WithName("invalid-\xFF")});
  const auto batch = arrow::RecordBatch::Make(schema, test_batch_->num_rows(), {test_batch_->column(0)});
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
  auto writer = Writer::create(base_path_, schema, std::move(policy), std::make_shared<const Properties>(properties_));
  ASSERT_OK(writer->write(batch));

  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1);
  ASSERT_EQ(cgs->front()->files.size(), 1);
  const auto& file = cgs->front()->files.front();
  EXPECT_EQ(file.end_index - file.start_index, batch->num_rows());
  EXPECT_FALSE(file.properties.contains(kPropertyColumnUncompressedSizes));

  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
  transaction->AppendFiles(*cgs);
  ASSERT_OK(transaction->Commit().status());
}

TEST_P(APIWriterReaderTest, TestWriteNotExistPath) {
  auto verify_writer = [&](const std::string& base_path, const std::shared_ptr<const api::Properties>& properties) {
    ASSERT_AND_ASSIGN(auto temp_fs, GetFileSystem(properties));
    ASSERT_STATUS_OK(DeleteTestDir(temp_fs, base_path));

    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer = Writer::create(base_path, schema_, std::move(policy), properties);

    ASSERT_NE(writer, nullptr);
    ASSERT_OK(writer->write(test_batch_));
    auto cgs_result = writer->close();
    ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
    auto cgs = std::move(cgs_result).ValueOrDie();

    auto reader = Reader::create(cgs, schema_, nullptr, properties);
    ASSERT_NE(reader, nullptr);
    ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_OK(batch_reader->ReadNext(&batch));
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->num_rows(), 100);
    EXPECT_EQ(batch->num_columns(), 4);
    ASSERT_STATUS_OK(DeleteTestDir(temp_fs, base_path));
  };

  // test local with root_path
  api::Properties local_properties;
  api::SetValue(local_properties, PROPERTY_FS_STORAGE_TYPE, "local");
  api::SetValue(local_properties, PROPERTY_FS_ROOT_PATH, "/tmp/");
  verify_writer("not-exist-path1", std::make_shared<const api::Properties>(local_properties));
  verify_writer("not-exist-path2", std::make_shared<const api::Properties>(local_properties));
  verify_writer("not-exist-path3", std::make_shared<const api::Properties>(local_properties));
  verify_writer("not-exist-path4/path1/path2/path3/path4", std::make_shared<const api::Properties>(local_properties));
  verify_writer("not-exist-path5///",
                std::make_shared<const api::Properties>(local_properties));  // will do lexically_normal

  if (!IsCloudEnv()) {
    GTEST_SKIP() << "No cloud env, skipped.";
  }

  // use the properties_ which is the cloud env
  verify_writer("not-exist-path1", std::make_shared<const api::Properties>(properties_));
  verify_writer("not-exist-path2/path1/path2/path3/path4", std::make_shared<const api::Properties>(properties_));
  verify_writer("not-exist-path5///",
                std::make_shared<const api::Properties>(properties_));  // will do lexically_normal
}

TEST_P(APIWriterReaderTest, WriteWithTransactionAppendFiles) {
  int loop_times = 5;
  auto write_file = [&]() -> arrow::Result<std::shared_ptr<ColumnGroups>> {
    ARROW_ASSIGN_OR_RAISE(auto policy, CreateSinglePolicy(format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    // Write test data
    ARROW_RETURN_NOT_OK(writer->write(test_batch_));

    // Close and get cgs
    ARROW_ASSIGN_OR_RAISE(auto cgs, writer->close());
    return cgs;
  };

  auto append_files = [&](std::shared_ptr<ColumnGroups>& cgs) -> arrow::Result<bool> {
    ARROW_ASSIGN_OR_RAISE(auto fs, GetFileSystem(std::make_shared<const api::Properties>(properties_)));
    ARROW_ASSIGN_OR_RAISE(auto transaction, Transaction::Open(fs, base_path_));
    transaction->AppendFiles(*cgs);
    ARROW_ASSIGN_OR_RAISE(auto committed_version, transaction->Commit());
    return committed_version > 0;
  };

  for (int i = 0; i < loop_times; ++i) {
    ASSERT_AND_ASSIGN(auto manifest_ptr, write_file());
    ASSERT_AND_ASSIGN(auto commit_result, append_files(manifest_ptr));
    ASSERT_TRUE(commit_result);
  }

  // verify paths and data
  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));

  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  auto cgs = manifest->columnGroups();
  ASSERT_EQ(cgs.size(), 1);
  ASSERT_EQ(cgs[0]->files.size(), loop_times);
  for (const auto& file : cgs[0]->files) {
    ASSERT_TRUE(file.properties.contains(kPropertyColumnUncompressedSizes));
    const auto sizes = nlohmann::json::parse(file.properties.at(kPropertyColumnUncompressedSizes));
    EXPECT_EQ(sizes.size(), schema_->num_fields());
    EXPECT_EQ(sizes.at("id"), test_batch_->num_rows() * sizeof(int64_t));
  }

  // verify data
  auto cgs_ptr = std::make_shared<ColumnGroups>(cgs);
  auto reader = Reader::create(cgs_ptr, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);
  ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
  ASSERT_NE(batch_reader, nullptr);

  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  ASSERT_STATUS_OK(batch_reader->Close());

  ASSERT_EQ(table->num_rows(), 100 * loop_times);
  ASSERT_AND_ASSIGN(auto combined_batch, table->CombineChunksToBatch());
  ASSERT_STATUS_OK(ValidateRowAlignment(combined_batch));
}

TEST_P(APIWriterReaderTest, RandomAccessReading) {
  // Write data first
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  ASSERT_OK(writer->write(test_batch_));
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Test random access reading
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // Test take with specific row indices
  std::vector<int64_t> row_indices = {0, 10, 25, 50, 75, 99};
  ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
  ASSERT_AND_ASSIGN(auto result_batch, table->CombineChunksToBatch());  // for test

  // Verify result structure
  ASSERT_NE(result_batch, nullptr);
  EXPECT_GT(result_batch->num_rows(), 0);
  EXPECT_EQ(result_batch->num_columns(), 4);

  // Verify data correctness by checking specific values
  // Note: The current take implementation may return full chunks rather than exact rows
  // So we verify that the expected data is present somewhere in the result

  // Get the ID column (first column) to verify values
  auto id_column = std::static_pointer_cast<arrow::Int64Array>(result_batch->column(0));
  auto name_column = std::static_pointer_cast<arrow::StringArray>(result_batch->column(1));
  auto value_column = std::static_pointer_cast<arrow::DoubleArray>(result_batch->column(2));
  auto vector_column = std::static_pointer_cast<arrow::ListArray>(result_batch->column(3));

  // Verify we have some data
  EXPECT_GT(result_batch->num_rows(), 0);

  // Check that the data follows our expected pattern (id = i, name = "name_i", value = i * 1.5)
  // Since take may return chunks rather than exact rows, we verify the pattern holds
  for (int64_t i = 0; i < result_batch->num_rows(); ++i) {
    if (!id_column->IsNull(i)) {
      int64_t id_value = id_column->Value(i);

      // Verify this is a valid ID from our original data (0-99)
      EXPECT_GE(id_value, 0);
      EXPECT_LE(id_value, 99);

      // Verify name matches pattern
      if (!name_column->IsNull(i)) {
        std::string name_value = name_column->GetString(i);
        std::string expected_name = "name_" + std::to_string(id_value);
        EXPECT_EQ(name_value, expected_name);
      }

      // Verify value matches pattern
      if (!value_column->IsNull(i)) {
        double value_val = value_column->Value(i);
        double expected_value = id_value * 1.5;
        EXPECT_DOUBLE_EQ(value_val, expected_value);
      }
    }
  }
}

TEST_P(APIWriterReaderTest, FormatIntegration) {
  // Test that FileFormat uses packed reader/writer correctly
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  // Write multiple batches
  for (int i = 0; i < 5; ++i) {
    ASSERT_OK(writer->write(test_batch_));
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Verify all column groups are format
  auto column_groups = *cgs;
  for (const auto& cg : column_groups) {
    EXPECT_EQ(cg->format, format);
  }

  // Test reading with packed reader integration
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();

  int total_rows = 0;
  std::shared_ptr<arrow::RecordBatch> batch;
  while (true) {
    ASSERT_OK(batch_reader->ReadNext(&batch));
    if (batch == nullptr) {
      break;
    }
    total_rows += batch->num_rows();
    EXPECT_EQ(batch->num_columns(), 4);
  }

  EXPECT_EQ(total_rows, 5 * 100);  // 5 batches × 100 rows each
}

TEST_P(APIWriterReaderTest, ColumnProjection) {
  // Test column projection with packed reader - simplified to avoid memory issues
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  ASSERT_OK(writer->write(test_batch_));
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Test reader with projection
  {
    std::vector<std::vector<std::string>> valid_projections = {{"id"},
                                                               {"value"},
                                                               {"name"},
                                                               {"vector"},
                                                               {"id", "name"},
                                                               {"value", "vector"},
                                                               {"id", "value", "name", "vector"},
                                                               {"value", "id"},
                                                               {"name", "id"}};
    for (const auto& col_names : valid_projections) {
      auto needed_columns = std::make_shared<std::vector<std::string>>(col_names);
      auto reader = Reader::create(cgs, schema_, needed_columns, std::make_shared<const api::Properties>(properties_));

      // record batch reader
      {
        ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader(""));
        std::shared_ptr<arrow::RecordBatch> batch;
        ASSERT_OK(batch_reader->ReadNext(&batch));
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->num_columns(), col_names.size());
        for (int i = 0; i < batch->num_columns(); ++i) {
          EXPECT_EQ(batch->schema()->field(i)->name(), col_names[i]);
        }
      }

      // chunk reader
      {
        ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
        ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
        EXPECT_EQ(chunk->num_columns(), col_names.size());
        for (int i = 0; i < chunk->num_columns(); ++i) {
          EXPECT_EQ(chunk->schema()->field(i)->name(), col_names[i]);
        }
      }

      // take
      {
        std::vector<int64_t> row_indices = {10};
        ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
        ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());  // for test

        ASSERT_EQ(batch->num_rows(), 1);
        for (int i = 0; i < batch->num_columns(); ++i) {
          EXPECT_EQ(batch->schema()->field(i)->name(), col_names[i]);
        }
      }
    }
  }

  // Test basic reading without column projection
  {
    auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

    // record batch reader
    {
      ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());

      std::shared_ptr<arrow::RecordBatch> batch;
      ASSERT_OK(batch_reader->ReadNext(&batch));
      ASSERT_NE(batch, nullptr);

      // Verify basic functionality
      EXPECT_EQ(batch->num_columns(), 4);
      EXPECT_GT(batch->num_rows(), 0);

      // Verify that all columns are present
      EXPECT_EQ(batch->schema()->field(0)->name(), "id");
      EXPECT_EQ(batch->schema()->field(1)->name(), "name");
      EXPECT_EQ(batch->schema()->field(2)->name(), "value");
      EXPECT_EQ(batch->schema()->field(3)->name(), "vector");
    }

    // chunk reader
    {
      ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
      ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));

      // Verify basic functionality
      EXPECT_EQ(chunk->num_columns(), 4);
      EXPECT_GT(chunk->num_rows(), 0);
      // Verify that all columns are present
      EXPECT_EQ(chunk->schema()->field(0)->name(), "id");
      EXPECT_EQ(chunk->schema()->field(1)->name(), "name");
      EXPECT_EQ(chunk->schema()->field(2)->name(), "value");
      EXPECT_EQ(chunk->schema()->field(3)->name(), "vector");
    }

    // take
    {
      std::vector<int64_t> row_indices = {10};
      ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
      ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());  // for test

      ASSERT_EQ(batch->num_rows(), 1);
      ASSERT_EQ(batch->num_columns(), 4);  // All columns

      EXPECT_EQ(batch->schema()->field(0)->name(), "id");
      EXPECT_EQ(batch->schema()->field(1)->name(), "name");
      EXPECT_EQ(batch->schema()->field(2)->name(), "value");
      EXPECT_EQ(batch->schema()->field(3)->name(), "vector");
    }
  }
}

TEST_P(APIWriterReaderTest, ColumnOrderReorderedSchemaAndProjection) {
  // Write with default schema order: a=id, b=name, c=value, d=vector.
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // Read schema reordered to [b, a, c, d] = [name, id, value, vector].
  auto schema_read = arrow::schema({
      schema_->GetFieldByName("name"),
      schema_->GetFieldByName("id"),
      schema_->GetFieldByName("value"),
      schema_->GetFieldByName("vector"),
  });

  // needed_columns in yet another order: [d, c, b, a] = [vector, value, name, id].
  auto needed_columns =
      std::make_shared<std::vector<std::string>>(std::vector<std::string>{"vector", "value", "name", "id"});

  auto reader = Reader::create(cgs, schema_read, needed_columns, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  const std::vector<std::string> kExpectedNames = {"vector", "value", "name", "id"};

  auto verify_reorder_batch = [&](const std::shared_ptr<arrow::RecordBatch>& batch) {
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->num_columns(), 4);
    for (int c = 0; c < 4; ++c) {
      EXPECT_EQ(batch->schema()->field(c)->name(), kExpectedNames[c]);
    }
    // Spot-check data on rows 0, 10, 99 for each projected column; catches
    // name-vs-data misalignment when needed_columns order differs from cg order.
    for (int64_t row : {int64_t{0}, int64_t{10}, int64_t{99}}) {
      for (int c = 0; c < 4; ++c) {
        ExpectStandardTestValue(batch->column(c), kExpectedNames[c], row);
      }
    }
  };

  // PackedRecordBatchReader (via get_record_batch_reader): order follows needed_columns.
  {
    ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
    ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
    ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
    verify_reorder_batch(batch);
  }

  // ChunkReader: order follows needed_columns intersected with the column group.
  {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    verify_reorder_batch(chunk);
  }
}

TEST_P(APIWriterReaderTest, NumericFieldNameRoundTripReorder) {
  // Edge case: field names that look like numbers ("0", "1", "100", "101", "102").
  // This stresses any code path that might conflate a string field NAME with a
  // numeric field ID during projection/reorder.
  //
  // The step-2 read is run twice to exercise both entry points that funnel
  // through resolve_needed_columns -> PackedRecordBatchReader with identical
  // resolved_columns:
  //   (a) reordered read_schema + explicit projection [0,1,100,101,102]
  //   (b) reordered read_schema + projection==nullptr (schema order implies projection)

  // Build the write schema with the order [100, 101, 102, 0, 1].
  // Use unique PARQUET:field_id metadata (1000..1004) that does not coincide with names.
  auto make_field = [](const std::string& name, const std::string& fid) {
    return arrow::field(name, arrow::int64(), false, arrow::key_value_metadata({"PARQUET:field_id"}, {fid}));
  };
  auto write_schema = arrow::schema({
      make_field("100", "1000"),
      make_field("101", "1001"),
      make_field("102", "1002"),
      make_field("0", "1003"),
      make_field("1", "1004"),
  });

  // 20 rows; column i (in write order) holds values [i*20, i*20+20).
  constexpr int64_t kNumRows = 20;
  auto build_col = [&](int64_t base) -> std::shared_ptr<arrow::Array> {
    arrow::Int64Builder b;
    for (int64_t i = 0; i < kNumRows; ++i) {
      EXPECT_TRUE(b.Append(base + i).ok());
    }
    std::shared_ptr<arrow::Array> arr;
    EXPECT_TRUE(b.Finish(&arr).ok());
    return arr;
  };
  auto col_100 = build_col(0);
  auto col_101 = build_col(20);
  auto col_102 = build_col(40);
  auto col_0 = build_col(60);
  auto col_1 = build_col(80);
  auto write_batch = arrow::RecordBatch::Make(write_schema, kNumRows, {col_100, col_101, col_102, col_0, col_1});

  // Step 1: write to disk.
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, write_schema));
  auto writer =
      Writer::create(base_path_, write_schema, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);
  ASSERT_OK(writer->write(write_batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // Step 2: read with reordered schema [0, 1, 100, 101, 102].
  auto read_schema = arrow::schema({
      write_schema->GetFieldByName("0"),
      write_schema->GetFieldByName("1"),
      write_schema->GetFieldByName("100"),
      write_schema->GetFieldByName("101"),
      write_schema->GetFieldByName("102"),
  });

  // Expected base value for column c (in read order [0,1,100,101,102]).
  const std::vector<std::string> kNames = {"0", "1", "100", "101", "102"};
  const std::vector<int64_t> kBases = {60, 80, 0, 20, 40};

  auto verify_batch = [&](const std::shared_ptr<arrow::RecordBatch>& batch) {
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->num_rows(), kNumRows);
    ASSERT_EQ(batch->num_columns(), 5);
    for (int c = 0; c < 5; ++c) {
      EXPECT_EQ(batch->schema()->field(c)->name(), kNames[c]);
      auto arr = std::static_pointer_cast<arrow::Int64Array>(batch->column(c));
      for (int64_t i = 0; i < kNumRows; ++i) {
        EXPECT_EQ(arr->Value(i), kBases[c] + i) << "col=" << kNames[c] << " row=" << i;
      }
    }
  };

  struct ProjectionVariant {
    const char* label;
    std::shared_ptr<std::vector<std::string>> projection;
  };
  std::vector<ProjectionVariant> variants = {
      {"explicit-projection",
       std::make_shared<std::vector<std::string>>(std::vector<std::string>{"0", "1", "100", "101", "102"})},
      {"null-projection", nullptr},
  };

  std::shared_ptr<arrow::RecordBatch> reread_batch;
  for (const auto& v : variants) {
    SCOPED_TRACE(v.label);

    auto reader = Reader::create(cgs, read_schema, v.projection, std::make_shared<const api::Properties>(properties_));
    ASSERT_NE(reader, nullptr);

    // 2a: PackedRecordBatchReader.
    std::shared_ptr<arrow::RecordBatch> batch;
    {
      ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
      ASSERT_OK(batch_reader->ReadNext(&batch));
      verify_batch(batch);

      // No more batches.
      std::shared_ptr<arrow::RecordBatch> tail;
      ASSERT_OK(batch_reader->ReadNext(&tail));
      EXPECT_EQ(tail, nullptr);
    }

    // 2b: ChunkReader (single column group).
    {
      ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
      ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
      verify_batch(chunk);
    }

    // Keep one variant's batch for the step-3 roundtrip; both variants must
    // produce the same logical RecordBatch so either works.
    reread_batch = batch;
  }

  // Step 3: write the re-read batch (now in order [0,1,100,101,102]) to a fresh path.
  std::string step3_path = GetTestBasePath("api-writer-reader-test-numeric-step3");
  ASSERT_STATUS_OK(DeleteTestDir(fs_, step3_path));
  ASSERT_STATUS_OK(CreateTestDir(fs_, step3_path));

  auto step3_schema = reread_batch->schema();
  ASSERT_AND_ASSIGN(auto policy3, CreateSinglePolicy(format, step3_schema));
  auto writer3 = Writer::create(step3_path, step3_schema, std::move(policy3),
                                std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer3, nullptr);
  ASSERT_OK(writer3->write(reread_batch));
  ASSERT_AND_ASSIGN(auto cgs3, writer3->close());

  // Step 4: read back from the new file and verify.
  auto reader3 = Reader::create(cgs3, step3_schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader3, nullptr);

  // 4a: PackedRecordBatchReader.
  {
    ASSERT_AND_ASSIGN(auto batch_reader, reader3->get_record_batch_reader());
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_OK(batch_reader->ReadNext(&batch));
    verify_batch(batch);
    std::shared_ptr<arrow::RecordBatch> tail;
    ASSERT_OK(batch_reader->ReadNext(&tail));
    EXPECT_EQ(tail, nullptr);
  }

  // 4b: ChunkReader.
  {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader3->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    verify_batch(chunk);
  }

  ASSERT_STATUS_OK(DeleteTestDir(fs_, step3_path));
}

// P0: multi-CG + reordered projection + full data verification.
// Exercises the cross-CG merge path in PackedRecordBatchReader::open() where
// each CG's rb only holds a subset of needed_columns.
TEST_P(APIWriterReaderTest, ReorderedProjectionAcrossMultipleColumnGroups) {
  // Two CGs: CG0=[id, value], CG1=[name, vector].
  // Pattern syntax: ',' splits top-level patterns, '|' is regex alternation inside a pattern.
  std::string patterns = "id|value,name|vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 2);

  // needed_columns picks from both CGs in interleaved order.
  // Output should be: [vector(from CG1), id(from CG0), name(from CG1), value(from CG0)]
  auto projection =
      std::make_shared<std::vector<std::string>>(std::vector<std::string>{"vector", "id", "name", "value"});
  auto reader = Reader::create(cgs, schema_, projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  const std::vector<std::string> kExpectedNames = {"vector", "id", "name", "value"};

  auto verify = [&](const std::shared_ptr<arrow::RecordBatch>& batch) {
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->num_columns(), 4);
    for (int c = 0; c < 4; ++c) {
      EXPECT_EQ(batch->schema()->field(c)->name(), kExpectedNames[c]);
    }
    for (int64_t row : {int64_t{0}, int64_t{10}, int64_t{99}}) {
      for (int c = 0; c < 4; ++c) {
        ExpectStandardTestValue(batch->column(c), kExpectedNames[c], row);
      }
    }
  };

  // PackedRecordBatchReader: full output schema across CGs.
  {
    ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
    ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
    ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
    verify(batch);
  }

  // take(): same cross-CG reorder path.
  {
    std::vector<int64_t> rows = {0, 10, 99};
    ASSERT_AND_ASSIGN(auto table, reader->take(rows, parallelism_));
    ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
    ASSERT_EQ(batch->num_rows(), static_cast<int64_t>(rows.size()));
    ASSERT_EQ(batch->num_columns(), 4);
    for (int c = 0; c < 4; ++c) {
      EXPECT_EQ(batch->schema()->field(c)->name(), kExpectedNames[c]);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int c = 0; c < 4; ++c) {
        ExpectStandardTestValue(batch->column(c), kExpectedNames[c], static_cast<int64_t>(i), rows[i]);
      }
    }
  }
}

// P0: projection with real columns interleaved with fields that only exist in
// read_schema (null fill). Also covers the "rename"/"schema evolution add column"
// scenario: any name present in read_schema but absent from every CG should
// materialize as an all-null column in its projection position.
TEST_P(APIWriterReaderTest, ProjectionWithInterleavedNullFill) {
  // Write only id, name (value, vector are missing from CGs).
  ASSERT_AND_ASSIGN(auto schema_write, CreateTestSchema({true, true, false, false}));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_write));
  auto writer =
      Writer::create(base_path_, schema_write, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto batch_write,
                    CreateTestData(schema_write, 0, false, 100, 4, 50, std::array<bool, 4>{true, true, false, false}));
  ASSERT_OK(writer->write(batch_write));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // Read with full schema and projection that interleaves existing and missing cols.
  ASSERT_AND_ASSIGN(auto schema_read, CreateTestSchema({true, true, true, true}));
  auto projection =
      std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "value", "name", "vector"});
  auto reader = Reader::create(cgs, schema_read, projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  ASSERT_NE(batch, nullptr);
  ASSERT_EQ(batch->num_rows(), 100);
  ASSERT_EQ(batch->num_columns(), 4);

  // Output order follows projection: [id, value(null), name, vector(null)].
  EXPECT_EQ(batch->schema()->field(0)->name(), "id");
  EXPECT_EQ(batch->schema()->field(1)->name(), "value");
  EXPECT_EQ(batch->schema()->field(2)->name(), "name");
  EXPECT_EQ(batch->schema()->field(3)->name(), "vector");

  // Real columns carry real data; missing columns are entirely null.
  EXPECT_EQ(batch->column(1)->null_count(), 100);  // value: all null
  EXPECT_EQ(batch->column(3)->null_count(), 100);  // vector: all null
  for (int64_t row : {int64_t{0}, int64_t{50}, int64_t{99}}) {
    ExpectStandardTestValue(batch->column(0), "id", row);
    ExpectStandardTestValue(batch->column(2), "name", row);
    EXPECT_TRUE(batch->column(1)->IsNull(row));
    EXPECT_TRUE(batch->column(3)->IsNull(row));
  }
}

// P1: ChunkReader returns only the intersection of needed_columns and the CG's columns.
// Covers the doc contract in reader.h: "Only the intersection of columns will be returned."
TEST_P(APIWriterReaderTest, ChunkReaderIntersectionSemantics) {
  // CG0=[id, name], CG1=[value, vector]. ',' splits groups; '|' is regex OR inside a group.
  std::string patterns = "id|name,value|vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 2);

  // Projection spans both CGs.
  auto projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "value"});
  auto reader = Reader::create(cgs, schema_, projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // CG0 intersection with projection = [id].
  {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_EQ(chunk->schema()->field(0)->name(), "id");
    ExpectStandardTestValue(chunk->column(0), "id", 0);
    ExpectStandardTestValue(chunk->column(0), "id", chunk->num_rows() - 1);
  }

  // CG1 intersection with projection = [value].
  {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(1));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_EQ(chunk->schema()->field(0)->name(), "value");
    ExpectStandardTestValue(chunk->column(0), "value", 0);
    ExpectStandardTestValue(chunk->column(0), "value", chunk->num_rows() - 1);
  }
}

// P1: per-call needed_columns override on get_chunk_reader() and take().
// These overrides are in the public API (reader.h) but previously unexercised.
TEST_P(APIWriterReaderTest, PerCallProjectionOverride) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // Default projection asks for 2 columns; overrides on individual calls ask for 1.
  auto default_projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "name"});
  auto reader = Reader::create(cgs, schema_, default_projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // get_chunk_reader with override keeps only "name".
  {
    auto override_cols = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"name"});
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0, override_cols));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_EQ(chunk->schema()->field(0)->name(), "name");
    ExpectStandardTestValue(chunk->column(0), "name", 0);
  }

  // take with override keeps only "value" (not even in the default projection).
  {
    auto override_cols = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"value"});
    std::vector<int64_t> rows = {0, 50};
    ASSERT_AND_ASSIGN(auto table, reader->take(rows, parallelism_, override_cols));
    ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
    ASSERT_EQ(batch->num_rows(), static_cast<int64_t>(rows.size()));
    ASSERT_EQ(batch->num_columns(), 1);
    EXPECT_EQ(batch->schema()->field(0)->name(), "value");
    for (size_t i = 0; i < rows.size(); ++i) {
      ExpectStandardTestValue(batch->column(0), "value", static_cast<int64_t>(i), rows[i]);
    }
  }

  // Sanity: calling without override still honors the default.
  {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 2);
    EXPECT_EQ(chunk->schema()->field(0)->name(), "id");
    EXPECT_EQ(chunk->schema()->field(1)->name(), "name");
  }
}

TEST_P(APIWriterReaderTest, ChunkColumnEstimatedSizeMetadataIgnoresProjection) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id"});
  auto reader = Reader::create(cgs, schema_, projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
  ASSERT_AND_ASSIGN(auto chunk_sizes, chunk_reader->get_chunk_estimated_size());
  ASSERT_AND_ASSIGN(auto column_sizes, chunk_reader->get_chunk_column_estimated_size());

  ASSERT_EQ(column_sizes.size(), schema_->num_fields());
  for (const auto& sizes : column_sizes) {
    ASSERT_EQ(sizes.size(), chunk_sizes.size());
  }

  for (size_t chunk_idx = 0; chunk_idx < chunk_sizes.size(); ++chunk_idx) {
    uint64_t column_total = 0;
    for (const auto& sizes : column_sizes) {
      column_total += sizes[chunk_idx];
    }
    EXPECT_EQ(column_total, chunk_sizes[chunk_idx]);
  }
}

TEST_P(APIWriterReaderTest, EmptyTakeHonorsProjection) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  const std::vector<std::string> default_columns = {"name", "id"};
  auto default_projection = std::make_shared<std::vector<std::string>>(default_columns);
  auto reader = Reader::create(cgs, schema_, default_projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  auto verify_empty_table = [](const std::shared_ptr<arrow::Table>& table,
                               const std::vector<std::string>& expected_columns) {
    ASSERT_NE(table, nullptr);
    ASSERT_EQ(table->num_rows(), 0);
    ASSERT_EQ(table->num_columns(), expected_columns.size());
    for (size_t i = 0; i < expected_columns.size(); ++i) {
      EXPECT_EQ(table->schema()->field(i)->name(), expected_columns[i]);
    }
  };

  const std::vector<int64_t> empty_rows;
  ASSERT_AND_ASSIGN(auto sync_default, reader->take(empty_rows, parallelism_));
  verify_empty_table(sync_default, default_columns);
  ASSERT_AND_ASSIGN(auto async_default, std::move(reader->take_async(empty_rows, parallelism_)).get());
  verify_empty_table(async_default, default_columns);

  const std::vector<std::string> override_columns = {"value"};
  auto override_projection = std::make_shared<std::vector<std::string>>(override_columns);
  ASSERT_AND_ASSIGN(auto sync_override, reader->take(empty_rows, parallelism_, override_projection));
  verify_empty_table(sync_override, override_columns);
  ASSERT_AND_ASSIGN(auto async_override,
                    std::move(reader->take_async(empty_rows, parallelism_, override_projection)).get());
  verify_empty_table(async_override, override_columns);
}

TEST_P(APIWriterReaderTest, MetadataCacheWarmupDoesNotFreezePerCallProjection) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1);

  auto default_projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "name"});
  auto reader = Reader::create(cgs, schema_, default_projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  {
    auto id_only = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id"});
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0, id_only));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_EQ(chunk->schema()->field(0)->name(), "id");
    ExpectStandardTestValue(chunk->column(0), "id", 0);
    ExpectStandardTestValue(chunk->column(0), "id", chunk->num_rows() - 1);
  }

  {
    auto value_only = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"value"});
    std::vector<int64_t> rows = {0, 50};
    ASSERT_AND_ASSIGN(auto table, reader->take(rows, parallelism_, value_only));
    ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
    ASSERT_EQ(batch->num_rows(), static_cast<int64_t>(rows.size()));
    ASSERT_EQ(batch->num_columns(), 1);
    EXPECT_EQ(batch->schema()->field(0)->name(), "value");
    for (size_t i = 0; i < rows.size(); ++i) {
      ExpectStandardTestValue(batch->column(0), "value", static_cast<int64_t>(i), rows[i]);
    }
  }

  {
    auto name_only = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"name"});
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0, name_only));
    ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_EQ(chunk->schema()->field(0)->name(), "name");
    ExpectStandardTestValue(chunk->column(0), "name", 0);
    ExpectStandardTestValue(chunk->column(0), "name", chunk->num_rows() - 1);
  }
}

// P1: projection referencing a name that is not in read_schema should fail.
// reader.h doc: "All column names in `needed_columns` must exist as field names in the schema."
TEST_P(APIWriterReaderTest, ProjectionColumnNotInSchemaShouldFail) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // "bogus" is not in schema_.
  auto projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "bogus"});
  auto reader = Reader::create(cgs, schema_, projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // All three entry points funnel through resolve_needed_columns, so every one
  // of them must reject an unknown projected column. A regression that lets any
  // single entry point silently succeed (and return garbage) should fail here.
  EXPECT_FALSE(reader->get_record_batch_reader().ok());
  EXPECT_FALSE(reader->get_chunk_reader(0).ok());
  EXPECT_FALSE(reader->take({0}, parallelism_).ok());
}

// P1: projection containing duplicate column names should be rejected at the reader
// layer. Duplicates would desync PackedRecordBatchReader's (cg_index, idx_in_rb)
// bookkeeping (columnMap keeps only the last occurrence) and also confuse Arrow's
// Parquet ReadRowGroup when duplicate column indices are passed down.
TEST_P(APIWriterReaderTest, ProjectionDuplicateColumnNamesShouldFail) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // Default projection with "id" repeated.
  auto dup_projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "name", "id"});
  auto reader = Reader::create(cgs, schema_, dup_projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // Every entry point that consults resolve_needed_columns must reject.
  EXPECT_FALSE(reader->get_record_batch_reader().ok());
  EXPECT_FALSE(reader->get_chunk_reader(0).ok());
  EXPECT_FALSE(reader->take({0}, parallelism_).ok());

  // Per-call override with duplicates must also be rejected.
  auto override_dup = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "id"});
  EXPECT_FALSE(reader->get_chunk_reader(0, override_dup).ok());
  EXPECT_FALSE(reader->take({0}, parallelism_, override_dup).ok());

  // Sanity: a clean reader with no duplicates still works.
  auto clean = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "name"});
  auto ok_reader = Reader::create(cgs, schema_, clean, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(ok_reader, nullptr);
  EXPECT_TRUE(ok_reader->get_record_batch_reader().ok());
}

TEST_P(APIWriterReaderTest, ColumnProjectionWithMissingField) {
  // Test column projection with packed reader - simplified to avoid memory issues
  ASSERT_AND_ASSIGN(auto schema_write, CreateTestSchema({true, true, false, false}));

  std::vector<std::unique_ptr<api::ColumnGroupPolicy>> policies;
  ASSERT_AND_ASSIGN(auto single_policy, CreateSinglePolicy(format, schema_write));
  policies.push_back(std::move(single_policy));

  std::string patterns = "id|name";
  ASSERT_AND_ASSIGN(auto schema_base_policy, CreateSchemaBasePolicy(patterns, format, schema_write));
  policies.push_back(std::move(schema_base_policy));

  for (auto& policy : policies) {
    auto writer = Writer::create(base_path_, schema_write, std::move(policy),
                                 std::make_shared<const api::Properties>(properties_));
    ASSERT_AND_ASSIGN(auto batch_write,
                      CreateTestData(schema_write /*schema*/, 0 /*start_offset*/, false /*randdata*/, 100 /*num_rows*/,
                                     4 /*vector_dim*/, 50 /*str_length*/,
                                     std::array<bool, 4>{true, true, false, false} /*needed_columns */));

    ASSERT_OK(writer->write(batch_write));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());

    // read schema with full fields
    ASSERT_AND_ASSIGN(auto schema_read, CreateTestSchema({true, true, true, true}));

    {
      auto projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"value", "vector"});
      auto reader = Reader::create(cgs, schema_read, projection, std::make_shared<const api::Properties>(properties_));

      // no exist needed columns in column group 0, should be failed
      ASSERT_STATUS_NOT_OK(reader->get_chunk_reader(0));

      // record batch reader
      {
        ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader(""));
        ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
        ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());

        // Verify basic functionality
        ASSERT_EQ(batch->num_columns(), 2);
        EXPECT_EQ(batch->num_rows(), 100);

        // Verify that all columns are present
        EXPECT_EQ(batch->schema()->field(0)->name(), "value");
        EXPECT_EQ(batch->schema()->field(1)->name(), "vector");
      }

      // take
      {
        std::vector<int64_t> row_indices = {10};
        ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
        ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());  // for test

        ASSERT_EQ(batch->num_rows(), 1);
        ASSERT_EQ(batch->num_columns(), 2);  // All columns

        EXPECT_EQ(batch->schema()->field(0)->name(), "value");
        EXPECT_EQ(batch->schema()->field(1)->name(), "vector");
      }
    }
  }
}

TEST_P(APIWriterReaderTest, MultipleWritesWithFlush) {
  // Test multiple writes with explicit flush operations
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  // Write and flush multiple times
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_OK(writer->flush());

  ASSERT_OK(writer->write(test_batch_));
  ASSERT_OK(writer->flush());

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Verify data integrity after multiple flushes
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();

  int total_rows = 0;
  std::shared_ptr<arrow::RecordBatch> batch;
  while (true) {
    ASSERT_OK(batch_reader->ReadNext(&batch));
    if (batch == nullptr) {
      break;
    }
    total_rows += batch->num_rows();
  }

  EXPECT_EQ(total_rows, 2 * 100);  // 2 batches × 100 rows each
}

TEST_P(APIWriterReaderTest, RowAlignmentMultiColumnGroups) {
  // Test row alignment across multiple column groups
  int batch_size = 1000;

  // Create multiple column groups to test row alignment
  std::string patterns = "id, name|value, vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  // Write test data
  for (int i = 0; i < batch_size / 100; ++i) {
    ASSERT_OK(writer->write(test_batch_));
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Verify we have multiple column groups
  auto column_groups = *cgs;
  EXPECT_EQ(column_groups.size(), 3);

  // Test row alignment with get_record_batch_reader
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();

  std::shared_ptr<arrow::RecordBatch> batch;
  int total_rows = 0;

  while (true) {
    ASSERT_OK(batch_reader->ReadNext(&batch));
    if (batch == nullptr) {
      break;
    }
    total_rows += batch->num_rows();

    // Verify row alignment - all columns should have same number of rows
    EXPECT_EQ(batch->num_columns(), 4);
    for (int i = 0; i < batch->num_columns(); ++i) {
      EXPECT_EQ(batch->column(i)->length(), batch->num_rows());
    }

    // Verify data consistency across columns for same rows
    ASSERT_STATUS_OK(ValidateRowAlignment(batch));
  }

  EXPECT_EQ(total_rows, batch_size);
}

TEST_P(APIWriterReaderTest, RowAlignmentWithTakeOperation) {
  int batch_size = 500;

  // Create multiple column groups
  std::string patterns = "id, name|value, vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  // Write test data
  for (int i = 0; i < batch_size / 100; ++i) {
    ASSERT_OK(writer->write(test_batch_));
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Test take operation with specific row indices
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  std::vector<int64_t> row_indices = {0, 10, 25, 50, 75, 99, 150, 250, 350, 450};

  ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
  ASSERT_AND_ASSIGN(auto result_batch, table->CombineChunksToBatch());  // for test

  // Verify row alignment in result
  ASSERT_NE(result_batch, nullptr);
  EXPECT_GT(result_batch->num_rows(), 0);
  EXPECT_EQ(result_batch->num_columns(), 4);

  // Verify all columns have same number of rows
  for (int i = 0; i < result_batch->num_columns(); ++i) {
    EXPECT_EQ(result_batch->column(i)->length(), result_batch->num_rows());
  }

  // Verify data consistency across columns
  ASSERT_STATUS_OK(ValidateRowAlignment(result_batch));
}

TEST_P(APIWriterReaderTest, RowAlignmentWithChunkReader) {
  // Test row alignment using individual chunk readers
  int batch_size = 200;

  // Create multiple column groups
  std::string patterns = "id, name, value, vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));

  // Write test data
  for (int i = 0; i < batch_size / 100; ++i) {
    ASSERT_OK(writer->write(test_batch_));
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Test chunk readers from different column groups
  auto column_groups = *cgs;
  EXPECT_EQ(column_groups.size(), 4);

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  // Get chunk readers for each column group
  std::vector<std::shared_ptr<ChunkReader>> chunk_readers;
  for (int i = 0; i < column_groups.size(); ++i) {
    const auto& cg = column_groups[i];
    auto chunk_reader_result = reader->get_chunk_reader(i);
    ASSERT_TRUE(chunk_reader_result.ok()) << chunk_reader_result.status().ToString();
    chunk_readers.push_back(std::move(chunk_reader_result).ValueOrDie());
  }

  // Read chunk 0 from each column group and verify row alignment
  std::vector<std::shared_ptr<arrow::RecordBatch>> chunks;
  for (auto& chunk_reader : chunk_readers) {
    auto chunk_result = chunk_reader->get_chunk(0);
    ASSERT_TRUE(chunk_result.ok()) << chunk_result.status().ToString();
    auto chunk = std::move(chunk_result).ValueOrDie();
    ASSERT_NE(chunk, nullptr);
    chunks.push_back(chunk);
  }

  // Verify all chunks have same number of rows (row alignment)
  int64_t expected_rows = chunks[0]->num_rows();
  for (size_t i = 1; i < chunks.size(); ++i) {
    EXPECT_EQ(chunks[i]->num_rows(), expected_rows)
        << "Row count mismatch between column groups " << i - 1 << " and " << i;
  }

  // Verify data consistency by combining chunks and checking alignment
  std::vector<std::shared_ptr<arrow::Array>> combined_arrays;
  std::vector<std::shared_ptr<arrow::Field>> combined_fields;

  for (const auto& chunk : chunks) {
    for (int i = 0; i < chunk->num_columns(); ++i) {
      combined_arrays.push_back(chunk->column(i));
      combined_fields.push_back(chunk->schema()->field(i));
    }
  }

  auto combined_schema = arrow::schema(combined_fields);
  auto combined_batch = arrow::RecordBatch::Make(combined_schema, expected_rows, combined_arrays);

  ASSERT_STATUS_OK(ValidateRowAlignment(combined_batch));
}

TEST_P(APIWriterReaderTest, RowAlignmentWithMultipleRowGroups) {
  // Test row alignment when data spans multiple row groups
  int batch_size = 10000;                // Large amount of data
  const char* small_buffer = "1048576";  // 1MB buffer, forcing multiple row groups

  // Create multiple column groups
  std::string patterns = "id|name, value|vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));

  auto properties = milvus_storage::api::Properties{};
  ASSERT_STATUS_OK(milvus_storage::InitTestProperties(properties));
  SetValue(properties, PROPERTY_WRITER_BUFFER_SIZE, small_buffer);
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties));

  // Write test data
  for (int i = 0; i < batch_size / 100; ++i) {
    ASSERT_OK(writer->write(test_batch_));
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Read and verify row alignment across multiple row groups
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  auto storage_pool = ThreadPoolHolder::GetThreadPool(parallelism_);
  auto observer = std::make_unique<CountingTaskObserver>();
  const auto* storage_tasks = observer.get();
  storage_pool->addTaskObserver(std::move(observer));
  CountingExecutor executor;
  auto batch_reader_result = reader->get_record_batch_reader("", &executor, parallelism_);
  const auto open_count = executor.add_count();
  EXPECT_GT(open_count, 0);
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();

  int total_rows = 0;
  int batch_count = 0;
  std::shared_ptr<arrow::RecordBatch> batch;

  while (true) {
    ASSERT_OK(batch_reader->ReadNext(&batch));
    if (batch == nullptr) {
      break;
    }

    batch_count++;
    total_rows += batch->num_rows();

    // Verify row alignment in each batch
    EXPECT_EQ(batch->num_columns(), 4);
    for (int i = 0; i < batch->num_columns(); ++i) {
      EXPECT_EQ(batch->column(i)->length(), batch->num_rows());
    }

    ASSERT_STATUS_OK(ValidateRowAlignment(batch));
  }

  EXPECT_EQ(total_rows, batch_size);
  EXPECT_GT(batch_count, 1);
  EXPECT_GT(executor.add_count(), open_count);
  EXPECT_EQ(storage_tasks->count.load(), 0);
}

TEST_P(APIWriterReaderTest, PackedScanDoesNotWaitForAsyncMetadataLeader) {
  if (format != LOON_FORMAT_PARQUET || !IsLocalFileSystem(fs_)) {
    GTEST_SKIP() << "This test controls the executor of a cold local Parquet metadata load.";
  }
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  auto properties = std::make_shared<const Properties>(properties_);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->front()->files.size(), 1);
  auto reader = Reader::create(cgs, schema_, nullptr, properties);

  folly::ManualExecutor leader_executor;
  auto leader = reader->get_chunk_reader_async(0).via(&leader_executor);
  // Register the in-flight metadata load, then leave its continuation pending.
  EXPECT_EQ(leader_executor.step(), 1);
  EXPECT_FALSE(leader.isReady());

  folly::CPUThreadPoolExecutor scan_executor(2);
  auto scan = std::async(std::launch::async, [&]() -> arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> {
    ARROW_ASSIGN_OR_RAISE(auto batches, reader->get_record_batch_reader("", &scan_executor, parallelism_));
    return batches->ToRecordBatches();
  });
  const auto completion = scan.wait_for(std::chrono::seconds(5));
  if (completion != std::future_status::ready) {
    // Release a blocked follower even when the regression is present.
    leader_executor.waitFor(leader);
  }
  auto scan_result = scan.get();
  leader_executor.waitFor(leader);
  ASSERT_AND_ASSIGN(auto chunk_reader, std::move(leader).get());
  EXPECT_GT(chunk_reader->total_number_of_chunks(), 0);
  EXPECT_EQ(completion, std::future_status::ready);
  ASSERT_AND_ASSIGN(auto batches, std::move(scan_result));
  ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatches(batches));
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  EXPECT_TRUE(batch->Equals(*test_batch_));
}

TEST_P(APIWriterReaderTest, PackedScanPropagatesExecutorRejection) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "This test exercises the packed Parquet read chain.";
  }
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto properties = std::make_shared<const Properties>(properties_);
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy("id|name,value|vector", format, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 2);
  auto reader = Reader::create(cgs, schema_, nullptr, properties);
  auto check_rejection = [](const arrow::Status& status) {
    EXPECT_EQ(status.code(), arrow::StatusCode::UnknownError) << status;
    EXPECT_NE(status.message().find("intentional executor rejection"), std::string::npos) << status;
  };

  folly::CPUThreadPoolExecutor workers(2);
  RejectOnceExecutor executor(workers);
  executor.reject_after(0);
  check_rejection(reader->get_record_batch_reader("", &executor, parallelism_).status());

  ASSERT_AND_ASSIGN(auto scan, reader->get_record_batch_reader("", &executor, parallelism_));
  executor.reject_after(0);
  std::shared_ptr<arrow::RecordBatch> batch;
  check_rejection(scan->ReadNext(&batch));

  // Reject the second group while the first accepted open is still queued.
  folly::ManualExecutor held_executor;
  RejectOnceExecutor reject_second(held_executor);
  reject_second.reject_after(1);
  auto pending = std::async(std::launch::async,
                            [&]() { return reader->get_record_batch_reader("", &reject_second, parallelism_); });
  EXPECT_TRUE(reject_second.wait_for_rejection());
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  held_executor.drain();
  check_rejection(pending.get().status());
}

TEST_P(VortexWriterBufferTest, V2BoundsRetainedInputBuffers) {
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_BUFFER_SIZE, "262144"), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, "2"), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, "131072"), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy("id|name,value|vector", format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  std::vector<std::weak_ptr<arrow::Buffer>> input_buffers;
  // Exceed one in-flight row group per column group plus the pending input.
  constexpr int kBatchCount = 6;
  constexpr int64_t kRowsPerBatch = 8192;
  for (int batch_index = 0; batch_index < kBatchCount; ++batch_index) {
    ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, batch_index * kRowsPerBatch, false, kRowsPerBatch));
    input_buffers.emplace_back(batch->column(0)->data()->buffers[1]);
    input_buffers.emplace_back(
        std::static_pointer_cast<arrow::ListArray>(batch->column(3))->values()->data()->buffers[1]);
    ASSERT_STATUS_OK(writer->write(batch));
    batch.reset();
  }

  EXPECT_TRUE(input_buffers[0].expired()) << "old input buffers must not remain live until Close";
  EXPECT_TRUE(input_buffers[1].expired()) << "old input buffers must not remain live until Close";

  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  ASSERT_EQ(column_groups->size(), 2);
  for (const auto& buffer : input_buffers) {
    EXPECT_TRUE(buffer.expired());
  }
}

TEST_P(APIWriterReaderTest, TakeMethodTest) {
  std::string patterns = "id, name, value|vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  auto do_take = [parallelism = parallelism_](
                     const auto& reader,
                     const auto& row_indices) -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
    ARROW_ASSIGN_OR_RAISE(auto table, reader->take(row_indices, parallelism));
    ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch());  // for test
    return batch;
  };

  auto verify_take_result = [](const auto& test_batch, const auto& take_result_batch, const auto& row_indices) {
    ASSERT_EQ(take_result_batch->num_rows(), row_indices.size());
    ASSERT_EQ(take_result_batch->num_columns(), test_batch->num_columns());
    for (size_t i = 0; i < row_indices.size(); ++i) {
      auto id_array = std::static_pointer_cast<arrow::Int64Array>(take_result_batch->column(0));
      auto name_array = std::static_pointer_cast<arrow::StringArray>(take_result_batch->column(1));
      auto value_array = std::static_pointer_cast<arrow::DoubleArray>(take_result_batch->column(2));

      EXPECT_EQ(id_array->Value(i),
                std::static_pointer_cast<arrow::Int64Array>(test_batch->column(0))->Value(row_indices[i]));
      EXPECT_EQ(name_array->GetString(i),
                std::static_pointer_cast<arrow::StringArray>(test_batch->column(1))->GetString(row_indices[i]));
      EXPECT_EQ(value_array->Value(i),
                std::static_pointer_cast<arrow::DoubleArray>(test_batch->column(2))->Value(row_indices[i]));
    }
  };

  std::vector<int64_t> all_row_indices(test_batch_->num_rows());
  std::iota(all_row_indices.begin(), all_row_indices.end(), 0);
  std::vector<std::vector<int64_t>> test_row_indices = {// take single row
                                                        {42},
                                                        // take multiple rows
                                                        {10, 50, 90},
                                                        // take all rows with order and uniqued
                                                        all_row_indices};

  for (const auto& row_indices : test_row_indices) {
    ASSERT_AND_ASSIGN(auto batch, do_take(reader, row_indices));
    verify_take_result(test_batch_, batch, row_indices);
  }
}

TEST_P(APIWriterReaderTest, TakeWithMultiFiles) {
  std::string patterns = "id, name|value, vector";

  size_t written_rows = 0;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches_written;
  for (int i = 0; i < 10; ++i) {
    ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, written_rows, false, i * 50 /* num_of_rows */));
    batches_written.emplace_back(batch);

    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer->write(batch));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());
    transaction->AppendFiles(*cgs);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_GT(committed_version, 0);
    written_rows += batch->num_rows();
  }
  ASSERT_AND_ASSIGN(auto verify_batch, ConcatenateRecordBatches(batches_written));

  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  auto cgs = manifest->columnGroups();

  auto projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "name"});
  auto cgs_ptr = std::make_shared<ColumnGroups>(cgs);
  auto reader = Reader::create(cgs_ptr, schema_, projection, std::make_shared<const api::Properties>(properties_));

  auto do_take = [parallelism = parallelism_](
                     const auto& reader,
                     const auto& row_indices) -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
    ARROW_ASSIGN_OR_RAISE(auto table, reader->take(row_indices, parallelism));
    ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch());  // for test
    return batch;
  };

  auto verify_take_result = [](const auto& test_batch, const auto& take_result_batch, const auto& row_indices) {
    ASSERT_EQ(take_result_batch->num_rows(), row_indices.size());
    ASSERT_EQ(take_result_batch->num_columns(), 2);  // only take the id and name
    for (size_t i = 0; i < row_indices.size(); ++i) {
      auto id_array = std::static_pointer_cast<arrow::Int64Array>(take_result_batch->column(0));
      auto name_array = std::static_pointer_cast<arrow::StringArray>(take_result_batch->column(1));

      EXPECT_EQ(id_array->Value(i),
                std::static_pointer_cast<arrow::Int64Array>(test_batch->column(0))->Value(row_indices[i]));
      EXPECT_EQ(name_array->GetString(i),
                std::static_pointer_cast<arrow::StringArray>(test_batch->column(1))->GetString(row_indices[i]));
    }
  };

  // all rows
  std::vector<int64_t> all_row_indices(written_rows);
  std::iota(all_row_indices.begin(), all_row_indices.end(), 0);

  // random rows
  ASSERT_AND_ASSIGN(auto random_indices, GenerateSortedUniqueArray(50, written_rows, true));

  ASSERT_EQ(written_rows, 2250);
  std::vector<std::vector<int64_t>> test_row_indices = {
      // take single row
      {static_cast<int64_t>(written_rows) - 1},
      {static_cast<int64_t>(written_rows) / 2},
      {0},
      // take multiple rows
      {10, 500, 900},
      // take all rows with order and uniqued
      all_row_indices,
      // take random rows
      random_indices,
  };

  for (const auto& row_indices : test_row_indices) {
    ASSERT_AND_ASSIGN(auto batch, do_take(reader, row_indices));
    verify_take_result(verify_batch, batch, row_indices);
  }
}

TEST_P(APIWriterReaderTest, TakeAsyncMultiCGReorder) {
  std::string patterns = "id, name|value, vector";

  size_t written_rows = 0;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches_written;
  for (int i = 0; i < 10; ++i) {
    ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, written_rows, false, i * 50 /* num_of_rows */));
    batches_written.emplace_back(batch);

    ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
    ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer->write(batch));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());
    transaction->AppendFiles(*cgs);
    ASSERT_AND_ASSIGN(auto committed_version, transaction->Commit());
    ASSERT_GT(committed_version, 0);
    written_rows += batch->num_rows();
  }
  ASSERT_AND_ASSIGN(auto verify_batch, arrow::ConcatenateRecordBatches(batches_written));

  ASSERT_AND_ASSIGN(auto transaction, Transaction::Open(fs_, base_path_));
  ASSERT_AND_ASSIGN(auto manifest, transaction->GetManifest());
  auto cgs = manifest->columnGroups();

  auto cgs_ptr = std::make_shared<ColumnGroups>(cgs);
  auto reader = Reader::create(cgs_ptr, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  auto do_take = [parallelism = parallelism_](
                     const auto& reader,
                     const auto& row_indices) -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
    ARROW_ASSIGN_OR_RAISE(auto table, std::move(reader->take_async(row_indices, parallelism)).get());
    ARROW_ASSIGN_OR_RAISE(auto batch, table->CombineChunksToBatch());
    return batch;
  };

  auto verify_take_result = [](const auto& test_batch, const auto& take_result_batch, const auto& row_indices) {
    ASSERT_EQ(take_result_batch->num_rows(), row_indices.size());
    ASSERT_EQ(take_result_batch->num_columns(), test_batch->num_columns());
    for (size_t i = 0; i < row_indices.size(); ++i) {
      auto id_array = std::static_pointer_cast<arrow::Int64Array>(take_result_batch->column(0));
      auto name_array = std::static_pointer_cast<arrow::StringArray>(take_result_batch->column(1));
      auto value_array = std::static_pointer_cast<arrow::DoubleArray>(take_result_batch->column(2));

      EXPECT_EQ(id_array->Value(i),
                std::static_pointer_cast<arrow::Int64Array>(test_batch->column(0))->Value(row_indices[i]));
      EXPECT_EQ(name_array->GetString(i),
                std::static_pointer_cast<arrow::StringArray>(test_batch->column(1))->GetString(row_indices[i]));
      EXPECT_EQ(value_array->Value(i),
                std::static_pointer_cast<arrow::DoubleArray>(test_batch->column(2))->Value(row_indices[i]));
    }
  };

  ASSERT_EQ(written_rows, 2250);

  std::vector<int64_t> all_row_indices(written_rows);
  std::iota(all_row_indices.begin(), all_row_indices.end(), 0);

  std::vector<int64_t> sparse_cross_file;
  for (size_t i = 0; i < written_rows; i += 37) {
    sparse_cross_file.push_back(i);
  }

  ASSERT_AND_ASSIGN(auto random_indices, GenerateSortedUniqueArray(100, written_rows, true));

  std::vector<std::vector<int64_t>> test_row_indices = {
      {0}, {static_cast<int64_t>(written_rows) - 1}, sparse_cross_file, all_row_indices, random_indices,
  };

  for (const auto& row_indices : test_row_indices) {
    ASSERT_AND_ASSIGN(auto batch, do_take(reader, row_indices));
    verify_take_result(verify_batch, batch, row_indices);
  }
}

TEST_P(APIWriterReaderTest, PublicTakeAsync) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  std::vector<int64_t> row_indices = {0, 3, 7, 50};

  ASSERT_AND_ASSIGN(auto table, std::move(reader->take_async(row_indices, parallelism_)).get());
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  ASSERT_EQ(batch->num_rows(), row_indices.size());
  for (size_t i = 0; i < row_indices.size(); ++i) {
    ExpectStandardTestValue(batch->column(0), "id", i, row_indices[i]);
    ExpectStandardTestValue(batch->column(1), "name", i, row_indices[i]);
    ExpectStandardTestValue(batch->column(2), "value", i, row_indices[i]);
  }
}

TEST_P(APIWriterReaderTest, PublicTakeAsyncReverseCompletion) {
  if (format != LOON_FORMAT_PARQUET || !IsLocalFileSystem(fs_)) {
    GTEST_SKIP() << "This test controls the executors used for local Parquet reads.";
  }

  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
  auto properties = std::make_shared<const Properties>(properties_);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  auto reader = Reader::create(cgs, schema_, nullptr, properties);
  auto* io_pool = dynamic_cast<arrow::internal::ThreadPool*>(arrow::io::default_io_context().executor());
  ASSERT_NE(io_pool, nullptr);

  class HoldFirstExecutor : public folly::ManualExecutor {
 public:
    void add(folly::Func func) override {
      if (submissions.fetch_add(1) == 0) {
        first.add(std::move(func));
      } else {
        folly::ManualExecutor::add(std::move(func));
      }
    }
    std::atomic<size_t> submissions{0};
    folly::ManualExecutor first;
  } executor;

  const std::vector<int64_t> rows = {0, 3, 7, 50};
  // Three splits submit rows {0}, {7, 50}, {3}, so submission order also differs from request order.
  auto future = reader->take_async(rows, 3).via(&executor);
  EXPECT_EQ(executor.submissions.load(), 3);
  // Keep the first split queued until both later splits finish their local I/O and continuations.
  EXPECT_GT(executor.drain(), 0);
  do {
    io_pool->WaitForIdle();
    arrow::internal::GetCpuThreadPool()->WaitForIdle();
  } while (executor.drain() != 0);
  EXPECT_FALSE(future.isReady());
  EXPECT_EQ(executor.first.drain(), 1);
  executor.waitFor(future);

  ASSERT_AND_ASSIGN(auto table, std::move(future).get());
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  ASSERT_EQ(batch->num_rows(), rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    ExpectStandardTestValue(batch->column(0), "id", i, rows[i]);
  }
}

TEST_P(APIWriterReaderTest, PublicGetChunksAsync) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));

  ASSERT_AND_ASSIGN(auto chunks, std::move(chunk_reader->get_chunks_async({0}, parallelism_)).get());
  ASSERT_EQ(chunks.size(), 1);
  ASSERT_EQ(chunks[0]->num_rows(), test_batch_->num_rows());
  ExpectStandardTestValue(chunks[0]->column(0), "id", 0);

  ASSERT_AND_ASSIGN(auto default_chunks, std::move(chunk_reader->get_chunks_async({0, 0})).get());
  ASSERT_EQ(default_chunks.size(), 2);
  EXPECT_TRUE(default_chunks[0]->Equals(*chunks[0]));
  EXPECT_TRUE(default_chunks[1]->Equals(*chunks[0]));

  ASSERT_AND_ASSIGN(auto empty_chunks, std::move(chunk_reader->get_chunks_async({}, parallelism_)).get());
  EXPECT_TRUE(empty_chunks.empty());
  ASSERT_STATUS_NOT_OK(std::move(chunk_reader->get_chunks_async({-1, 0}, parallelism_)).get());
  ASSERT_STATUS_NOT_OK(std::move(chunk_reader->get_chunks_async(
                                     {0, static_cast<int64_t>(chunk_reader->total_number_of_chunks())}, parallelism_))
                           .get());
}

TEST_P(APIWriterReaderTest, PublicGetChunksAsyncMultipleRowGroups) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "This test exercises independent ranges within one Parquet file.";
  }

  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, false, 10000, 512));
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_FILE_ROLLING_SIZE, std::to_string(UINT64_MAX).c_str()), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_COMPRESSION, "uncompressed"), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "1048576"), std::nullopt);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1);
  ASSERT_EQ(cgs->front()->files.size(), 1);

  auto columns = std::make_shared<std::vector<std::string>>(std::initializer_list<std::string>{"vector"});
  auto reader = Reader::create(cgs, schema_, columns, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
  ASSERT_GT(chunk_reader->total_number_of_chunks(), 1);
  std::vector<int64_t> indices(chunk_reader->total_number_of_chunks());
  std::iota(indices.begin(), indices.end(), 0);
  ASSERT_AND_ASSIGN(auto expected, chunk_reader->get_chunks(indices, parallelism_));
  std::reverse(indices.begin(), indices.end());
  indices.push_back(indices.front());

  auto pool = ThreadPoolHolder::GetThreadPool(parallelism_);
  for (const auto* strategy : {"parallelism", "none", "all"}) {
    ASSERT_EQ(SetValue(properties_, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, strategy), std::nullopt);
    auto async_reader = Reader::create(cgs, schema_, columns, std::make_shared<const api::Properties>(properties_));
    ASSERT_AND_ASSIGN(auto async_chunks, async_reader->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto actual, std::move(async_chunks->get_chunks_async(indices)).via(pool.get()).get());
    ASSERT_EQ(actual.size(), indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
      EXPECT_TRUE(actual[i]->Equals(*expected[indices[i]]));
    }
  }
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
}

TEST(ColumnLoaderTest, EstimatesOnlySelectedPhysicalFootersWithoutOpeningFiles) {
  ColumnGroupFile file{"missing.parquet", 0, 3, {{kPropertyFooterSize, "23"}, {kPropertyFileSize, "512"}}};
  auto shared = std::make_shared<ColumnGroup>(ColumnGroup{{"100", "101"}, LOON_FORMAT_PARQUET, {file}});
  auto unknown =
      std::make_shared<ColumnGroup>(ColumnGroup{{"102"}, LOON_FORMAT_PARQUET, {{"other.parquet", 0, 3, {}}}});
  const auto manifest = std::make_shared<Manifest>(ColumnGroups{shared, unknown});
  const auto schema = arrow::schema(
      {arrow::field("100", arrow::int64()), arrow::field("101", arrow::int64()), arrow::field("102", arrow::int64())});
  const auto loader = ColumnLoader::create(manifest, schema, std::make_shared<const Properties>());
  ASSERT_AND_ASSIGN(auto usage, loader->estimate({"100", "101"}));
  EXPECT_EQ(usage.resident.memory_bytes, 23);
  EXPECT_EQ(usage.resident.file_bytes, 0);
  ASSERT_STATUS_NOT_OK(loader->estimate({"102"}));
  ASSERT_AND_ASSIGN(auto empty, loader->estimate({}));
  EXPECT_EQ(empty.resident.memory_bytes, 0);
  ASSERT_AND_ASSIGN(auto columns, loader->load({}));
  EXPECT_TRUE(columns.empty());
}

TEST(ColumnLoaderTest, FieldPoliciesControlLazyMetadata) {
  const auto group =
      std::make_shared<ColumnGroup>(ColumnGroup{{"100", "101", "102", "103", "104"},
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
  });
  Properties properties;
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

  // An explicit lazy veto and the unindexed vector's search policy force an open.
  for (const auto* field : {"102", "104"}) {
    SCOPED_TRACE(field);
    ASSERT_AND_ASSIGN(auto eager, loader->estimate({field}));
    EXPECT_EQ(eager.resident.memory_bytes, 23);
    ASSERT_STATUS_NOT_OK(loader->load({field}));
  }
}

TEST_P(APIWriterReaderTest, ColumnLoaderScansAndTakesIndependentBatches) {
  const auto schema =
      arrow::schema({schema_->field(0), arrow::field("value", arrow::int64(), true,
                                                     arrow::key_value_metadata({"PARQUET:field_id"}, {"102"}))});
  // Exercise both native I/O paths with the same scan/take assertions.
  ASSERT_EQ(SetValue(properties_, PROPERTY_LOADER_ASYNC_READ_ENABLED, parallelism_ == 1 ? "false" : "true"),
            std::nullopt);
  const auto properties = std::make_shared<const Properties>(properties_);
  auto manifest = std::make_shared<Manifest>();
  for (const int64_t start : {0, 4}) {
    arrow::Int64Builder values;
    ASSERT_OK(values.Append(10 + start));
    ASSERT_OK(values.AppendNull());
    ASSERT_OK(values.Append(12 + start));
    ASSERT_OK(values.Append(13 + start));
    ASSERT_AND_ASSIGN(auto array, values.Finish());
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
    auto writer = Writer::create(base_path_, schema, std::move(policy), properties);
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
  ExpectStandardTestValue(ids.batch->column(0), "id", 0, 1);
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
  FIU_ENABLE_FAULT_ONETIME(FIUKEY_COLUMN_GROUP_READ_FAIL);
  const auto failed = accessor->scan_async(1, 1).via(pool.get()).get();
  FIU_DISABLE_FAULT(FIUKEY_COLUMN_GROUP_READ_FAIL);
  EXPECT_TRUE(failed.status().IsIOError()) << failed.status();
  EXPECT_NE(failed.status().message().find(FIUKEY_COLUMN_GROUP_READ_FAIL), std::string::npos);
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
  const std::vector<int64_t> offsets{6, 0, 6, 2, 4, 1};
  ASSERT_AND_ASSIGN(auto take, accessor->take_async(offsets).via(pool.get()).get());
  accessor.reset();
  ASSERT_EQ(take.rows.size(), offsets.size());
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

TEST_P(APIWriterReaderTest, ColumnLoaderChecksBoundsAndCancellation) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  auto loader = ColumnLoader::create(std::make_shared<Manifest>(*groups), schema_,
                                     std::make_shared<const Properties>(properties_));
  const auto pool = ThreadPoolHolder::GetThreadPool(parallelism_);
  folly::CancellationSource source;
  source.requestCancellation();
  const auto token = source.getToken();
  EXPECT_TRUE(loader->load_async({"id"}, token).via(pool.get()).get().status().IsCancelled());
  ASSERT_AND_ASSIGN(auto columns, loader->load({"id"}));
  const auto& accessor = columns.at(100).accessor;
  ASSERT_NE(accessor, nullptr);
  EXPECT_TRUE(accessor->get_chunk_infos_async(token).via(pool.get()).get().status().IsCancelled());
  EXPECT_TRUE(accessor->scan_async(0, 1, "", token).via(pool.get()).get().status().IsCancelled());
  EXPECT_TRUE(accessor->take_async({0}, token).via(pool.get()).get().status().IsCancelled());
  EXPECT_TRUE(accessor->prefetch_async(0, token).via(pool.get()).get().IsCancelled());
  ASSERT_OK(accessor->prefetch_async(0, 1).via(pool.get()).get());
  EXPECT_TRUE(accessor->scan_async(0, 1, "id = 1").via(pool.get()).get().status().IsNotImplemented());
  EXPECT_TRUE(accessor->scan_async(-1, 1).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->scan_async(test_batch_->num_rows()).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->take_async({-1}).via(pool.get()).get().status().IsInvalid());
  EXPECT_TRUE(accessor->take_async({test_batch_->num_rows()}).via(pool.get()).get().status().IsInvalid());
}

TEST_P(APIWriterReaderTest, PublicGetChunkReaderAsync) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  ASSERT_AND_ASSIGN(auto chunk_reader, std::move(reader->get_chunk_reader_async(0)).get());
  ASSERT_AND_ASSIGN(auto chunks, std::move(chunk_reader->get_chunks_async({0}, parallelism_)).get());
  ASSERT_EQ(chunks.size(), 1);
  ASSERT_EQ(chunks[0]->num_rows(), test_batch_->num_rows());
  ExpectStandardTestValue(chunks[0]->column(0), "id", 0);
}

TEST_P(APIWriterReaderTest, PublicQueuedCancellationPreservesOpenErrors) {
  if (IsCloudEnv() && GetEnvVar(ENV_VAR_CLOUD_PROVIDER).ValueOr("") == kCloudProviderAzure) {
    // Missing-blob reads parse XML errors on background workers. Azure SDK's
    // static XML cleanup can precede worker exit and leak libxml2 TLS state.
    // Keep this error/cancellation coverage on the other storage backends.
    // https://github.com/apache/arrow/issues/41004
    // https://github.com/apache/arrow/pull/41163#issuecomment-2053787467
    GTEST_SKIP() << "Known Arrow GH-41004: Azure/libxml2 cleanup order leaks thread-local state at process exit.";
  }

  for (const bool cache_enabled : {false, true}) {
    SCOPED_TRACE(cache_enabled);
    ASSERT_EQ(SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, cache_enabled ? "true" : "false"),
              std::nullopt);
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer->write(test_batch_));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());
    auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
    ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_reader(0));
    // Keep the chunk reader's warm cache, but use a cold cache for open/take.
    reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    folly::CancellationSource pre_cancelled;
    pre_cancelled.requestCancellation();
    EXPECT_TRUE(chunks->get_chunks_async({0}, parallelism_, pre_cancelled.getToken()).get().status().IsCancelled());
    EXPECT_TRUE(reader->take_async({0}, parallelism_, nullptr, pre_cancelled.getToken()).get().status().IsCancelled());
    EXPECT_TRUE(reader->get_chunk_reader_async(0, nullptr, pre_cancelled.getToken()).get().status().IsCancelled());

    folly::CancellationSource cancellation;
    folly::ManualExecutor executor;
    auto range = chunks->get_chunks_async({0}, parallelism_, cancellation.getToken())
                     .deferValue([](auto result) { return result.status(); })
                     .via(&executor);
    auto take = reader->take_async({0, 3, 7}, parallelism_, nullptr, cancellation.getToken())
                    .deferValue([](auto result) { return result.status(); })
                    .via(&executor);
    auto open = reader->get_chunk_reader_async(0, nullptr, cancellation.getToken())
                    .deferValue([](auto result) { return result.status(); })
                    .via(&executor);
    cancellation.requestCancellation();
    // Factory/cache work already handed off may still open its files. Preserve
    // those real open errors rather than replacing them with cancellation.
    const auto range_status = std::move(range).getVia(&executor);
    const auto take_status = std::move(take).getVia(&executor);
    const auto open_status = std::move(open).getVia(&executor);
    if (cache_enabled) {
      // Warm metadata reaches the request's next cancellation checkpoint.
      EXPECT_TRUE(range_status.IsCancelled()) << range_status;
    } else {
      EXPECT_FALSE(range_status.ok()) << range_status;
      EXPECT_FALSE(range_status.IsCancelled()) << range_status;
    }
    EXPECT_FALSE(take_status.ok()) << take_status;
    EXPECT_FALSE(take_status.IsCancelled()) << take_status;
    EXPECT_FALSE(open_status.ok()) << open_status;
    EXPECT_FALSE(open_status.IsCancelled()) << open_status;
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));
  }
}

TEST_P(APIWriterReaderTest, ColumnGroupPreCancelledTasksSkipFileOpen) {
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  const auto& group = (*cgs)[0];
  ASSERT_AND_ASSIGN(auto chunks,
                    ColumnGroupReader::create(schema_, group, group->columns,
                                              std::make_shared<const api::Properties>(properties_), nullptr));
  ASSERT_AND_ASSIGN(auto lazy,
                    ColumnGroupLazyReader::create(schema_, group, std::make_shared<const api::Properties>(properties_),
                                                  group->columns, nullptr));
  auto tasks =
      ChunkTask::Build({0}, [&chunks](int64_t index) -> const ChunkInfo& { return chunks->get_chunk_info(index); });
  ASSERT_EQ(tasks.size(), 1);
  TakeTask take_task{0, 0, {0, 3, 7}, 0};
  folly::CancellationSource cancellation;
  tasks[0].cancellation = cancellation.getToken();
  take_task.cancellation = cancellation.getToken();
  cancellation.requestCancellation();
  ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
  auto range = chunks->get_chunks_async(tasks[0]);
  auto take = lazy->take_async(std::move(take_task));
  folly::ManualExecutor executor;
  auto range_result = std::move(range).via(&executor).getVia(&executor);
  auto take_result = std::move(take).via(&executor).getVia(&executor);
  EXPECT_TRUE(range_result.status().IsCancelled()) << range_result.status();
  EXPECT_TRUE(take_result.status().IsCancelled()) << take_result.status();
  ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));
}

TEST_P(APIWriterReaderTest, PublicCancellationDoesNotAffectOtherOperations) {
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_reader(0));
  folly::CancellationSource range_cancellation;
  folly::CancellationSource take_cancellation;
  folly::ManualExecutor range_executor;
  folly::ManualExecutor take_executor;
  auto range = chunks->get_chunks_async({0}, parallelism_, range_cancellation.getToken()).via(&range_executor);
  auto take = reader->take_async({0, 3, 7}, parallelism_, nullptr, take_cancellation.getToken()).via(&take_executor);
  range_cancellation.requestCancellation();
  const auto range_result = std::move(range).getVia(&range_executor);
  const auto take_result = std::move(take).getVia(&take_executor);
  EXPECT_TRUE(range_result.status().IsCancelled()) << range_result.status();
  ASSERT_TRUE(take_result.ok()) << take_result.status();
  EXPECT_EQ(take_result.ValueOrDie()->num_rows(), 3);
}

TEST_P(APIWriterReaderTest, PublicParquetAsyncAPIsPropagateCallerExecutor) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Parquet async open and read inherit the caller executor.";
  }

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  CountingExecutor open_executor;
  auto open_future = reader->get_chunk_reader_async(0);
  ASSERT_AND_ASSIGN(auto chunk_reader, std::move(open_future).via(&open_executor).get());
  ASSERT_NE(chunk_reader, nullptr);
  EXPECT_GT(open_executor.add_count(), 0);

  CountingExecutor read_executor;
  auto read_future = chunk_reader->get_chunks_async({0}, parallelism_);
  ASSERT_AND_ASSIGN(auto chunks, std::move(read_future).via(&read_executor).get());
  ASSERT_EQ(chunks.size(), 1);
  ASSERT_EQ(chunks.front()->num_rows(), test_batch_->num_rows());
  ExpectStandardTestValue(chunks.front()->column(0), "id", 0);
  EXPECT_GT(read_executor.add_count(), 1);

  const std::vector<int64_t> row_indices = {0, 3, 7};
  CountingExecutor take_executor;
  auto take_future = reader->take_async(row_indices, parallelism_);
  ASSERT_AND_ASSIGN(auto table, std::move(take_future).via(&take_executor).get());
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  ASSERT_EQ(batch->num_rows(), row_indices.size());
  for (size_t i = 0; i < row_indices.size(); ++i) {
    ExpectStandardTestValue(batch->column(0), "id", i, row_indices[i]);
  }
  EXPECT_GT(take_executor.add_count(), 1);
}

TEST_P(APIWriterReaderTest, PublicGetChunksAsyncDefersParquetReaderReopen) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Parquet creates an independent file reader from cached metadata.";
  }

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  cgs->front()->files.front().properties.erase(api::kPropertyFileSize);
  cgs->front()->files.front().properties.erase(api::kPropertyFooterSize);

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto chunk_reader, std::move(reader->get_chunk_reader_async(0)).get());

  auto future = [&]() {
    ScopedFiuFault fault(FIUKEY_FS_OPEN_INPUT_FAIL, false);
    EXPECT_EQ(fault.enable_result(), 0);
    return chunk_reader->get_chunks_async({0}, parallelism_);
  }();

  ASSERT_AND_ASSIGN(auto chunks, std::move(future).get());
  ASSERT_EQ(chunks.size(), 1);
  EXPECT_EQ(chunks.front()->num_rows(), test_batch_->num_rows());
}

TEST_P(APIWriterReaderTest, PublicTakeAsyncDefersColdCacheOpen) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  cgs->front()->files.front().properties.erase(api::kPropertyFileSize);
  cgs->front()->files.front().properties.erase(api::kPropertyFooterSize);

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  auto future = [&]() {
    ScopedFiuFault fault(FIUKEY_FS_OPEN_INPUT_FAIL, false);
    EXPECT_EQ(fault.enable_result(), 0);
    return reader->take_async({0, 3, 7}, parallelism_);
  }();

  ASSERT_AND_ASSIGN(auto table, std::move(future).get());
  EXPECT_EQ(table->num_rows(), 3);
}

TEST_P(APIWriterReaderTest, TakeOutOfRangeWithParallelism) {
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  {
    std::vector<int64_t> row_indices = {0, 10, 99999};
    ASSERT_STATUS_NOT_OK(reader->take(row_indices, parallelism_));
  }

  {
    std::vector<int64_t> row_indices = {-1};
    ASSERT_STATUS_NOT_OK(reader->take(row_indices, parallelism_));
  }

  {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
    std::vector<int64_t> bad_indices = {99999};
    ASSERT_STATUS_NOT_OK(chunk_reader->get_chunks(bad_indices, parallelism_));
  }
}

#ifdef BUILD_WITH_FIU
TEST_P(APIWriterReaderTest, TakeRowsFailWithParallelism) {
  std::call_once(api_writer_reader_fiu_init_flag, []() { FIU_INIT(); });

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));

  std::vector<int64_t> row_indices = {0, 10, 50};

  FIU_ENABLE_FAULT_ONETIME(FIUKEY_TAKE_ROWS_FAIL);

  auto result = reader->take(row_indices, parallelism_);
  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().ToString().find("Injected fault") != std::string::npos);

  ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  EXPECT_EQ(batch->num_rows(), row_indices.size());

  FIU_DISABLE_FAULT(FIUKEY_TAKE_ROWS_FAIL);
}
#endif  // BUILD_WITH_FIU

TEST_P(APIWriterReaderTest, GetChucksTest) {
  // Test SizeBasedColumnGroupPolicy
  int64_t max_avg_column_size = 1000;  // bytes
  int64_t max_columns_in_group = 2;

  ASSERT_AND_ASSIGN(auto policy, CreateSizeBasePolicy(max_avg_column_size, max_columns_in_group, format, schema_));

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  // Write test data (this should trigger sampling)
  ASSERT_OK(writer->write(test_batch_));

  // Close and get cgs
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  // Test chunk reader
  {  // chunk reader 0
    auto chunk_reader_result0 = reader->get_chunk_reader(0);
    ASSERT_TRUE(chunk_reader_result0.ok()) << chunk_reader_result0.status().ToString();
    auto chunk_reader0 = std::move(chunk_reader_result0).ValueOrDie();
    ASSERT_NE(chunk_reader0, nullptr);

    auto chunk_indices_result0 = chunk_reader0->get_chunk_indices({0, 1, 11, 99, 1000});
    ASSERT_FALSE(chunk_indices_result0.ok());
  }

  {  // chunk reader 1
    auto chunk_reader_result1 = reader->get_chunk_reader(1);
    ASSERT_TRUE(chunk_reader_result1.ok()) << chunk_reader_result1.status().ToString();
    auto chunk_reader1 = std::move(chunk_reader_result1).ValueOrDie();
    ASSERT_NE(chunk_reader1, nullptr);
  }

  {  // chunk reader N not exist
    auto chunk_reader_resultn = reader->get_chunk_reader(10);
    ASSERT_FALSE(chunk_reader_resultn.ok());
  }
}

TEST_P(APIWriterReaderTest, AsyncReadersConvertBackendExceptionsToStatus) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Encrypted Parquet reopens exercise exceptions inside backend futures.";
  }

  // This contract exercises Arrow C++'s native KeyRetriever callback.
  ASSERT_EQ(SetValue(properties_, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  const std::string key(32, 'k');
  const auto encoded_key = arrow::util::base64_encode(key);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_ENC_ENABLE, "true"), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_ENC_KEY, encoded_key.c_str()), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_ENC_META, "async-exception-test"), std::nullopt);
  ASSERT_EQ(SetValue(properties_, PROPERTY_WRITER_ENC_ALGORITHM, ENCRYPTION_ALGORITHM_AES_GCM_V1), std::nullopt);
  const auto properties = std::make_shared<const api::Properties>(properties_);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer = Writer::create(base_path_, schema_, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  // A second file gives each public API two independently completing tasks.
  auto second_properties = properties_;
  ASSERT_EQ(SetValue(second_properties, PROPERTY_WRITER_ENC_META, "async-exception-second"), std::nullopt);
  ASSERT_AND_ASSIGN(auto second_policy, CreateSinglePolicy(format, schema_));
  auto second_writer = Writer::create(base_path_, schema_, std::move(second_policy),
                                      std::make_shared<const api::Properties>(second_properties));
  ASSERT_STATUS_OK(second_writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto second_cgs, second_writer->close());
  ASSERT_EQ(cgs->front()->files.size(), 1);
  ASSERT_EQ(second_cgs->front()->files.size(), 1);
  cgs->front()->files.push_back(second_cgs->front()->files.front());

  std::exception_ptr failure;
  bool hold_reopen = false;
  bool multiple_children = false;
  folly::Baton<> reopen_started;
  folly::Baton<> allow_reopen;
  folly::Baton<> second_reopen_started;
  folly::Baton<> allow_second_reopen;
  auto reader = Reader::create(cgs, schema_, nullptr, properties);
  reader->set_keyretriever([&](const std::string& metadata) {
    if (multiple_children && metadata == "async-exception-second") {
      second_reopen_started.post();
      allow_second_reopen.wait();
      // A bad key produces a real Arrow decryption error after the other
      // child has been cancelled; aggregation must retain that read error.
      return std::string(32, 'x');
    }
    if (hold_reopen) {
      reopen_started.post();
      allow_reopen.wait();
    }
    if (failure) {
      std::rethrow_exception(failure);
    }
    return key;
  });
  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
  // Populate metadata before injecting failures in each task's independent reopen.
  ASSERT_EQ(chunk_reader->total_number_of_chunks(), 2);
  ASSERT_AND_ASSIGN(auto warm_table, std::move(reader->take_async({0, test_batch_->num_rows()}, parallelism_)).get());
  ASSERT_EQ(warm_table->num_rows(), 2);

  folly::CPUThreadPoolExecutor executor(2);
  struct Failure {
    std::exception_ptr error;
    arrow::StatusCode code;
    milvus::ErrorCode segcore_code = milvus::Success;
    const char* message = "";
  };
  using Code = arrow::StatusCode;
  const auto transient = MakeExtendError(ExtendStatusCode::StorageTransientTimeout, "key request timed out");
  const auto tagged_error = std::make_exception_ptr(::parquet::ParquetStatusException(transient));
  const Failure transient_key_error{
      std::make_exception_ptr(milvus::SegcoreError(milvus::StorageTransientError, "retry key lookup")), Code::IOError,
      milvus::StorageTransientError, "retry key lookup"};
  const std::vector<Failure> failures = {
      {std::make_exception_ptr(std::runtime_error("key unavailable")), Code::UnknownError, milvus::UnexpectedError,
       "key unavailable"},
      {std::make_exception_ptr(42), Code::UnknownError, milvus::UnexpectedError, "Unknown non-standard exception"},
      {std::make_exception_ptr(std::bad_alloc()), Code::OutOfMemory, milvus::MemAllocateFailed},
      {std::make_exception_ptr(folly::OperationCancelled()), Code::Cancelled, milvus::FollyCancel},
      {std::make_exception_ptr(folly::FutureCancellation()), Code::Cancelled, milvus::FollyCancel},
      {std::make_exception_ptr(folly::FutureTimeout()), Code::UnknownError, milvus::FollyOtherException},
      {std::make_exception_ptr(milvus::SegcoreError(milvus::DataFormatBroken, "corrupt backend data")), Code::Invalid,
       milvus::DataFormatBroken, "corrupt backend data"},
      {std::make_exception_ptr(milvus::SegcoreError(milvus::StorageError, "key access denied")), Code::IOError,
       milvus::StorageError, "key access denied"},
      transient_key_error,
      {std::make_exception_ptr(milvus::SegcoreError(milvus::RetrieveError, "key retrieval failed")), Code::UnknownError,
       milvus::RetrieveError, "key retrieval failed"},
      {tagged_error, Code::IOError, milvus::StorageTransientError, "key request timed out"},
      {nullptr, Code::OK}};
  const auto check_status = [&](const arrow::Status& status, const Failure& expected) {
    EXPECT_EQ(status.code(), expected.code) << status;
    if (*expected.message) {
      EXPECT_NE(status.message().find(expected.message), std::string::npos) << status;
    }
    EXPECT_EQ(ToSegcoreError(status).get_error_code(), expected.segcore_code) << status;
    if (expected.segcore_code == milvus::StorageTransientError) {
      auto detail = ExtendStatusDetail::UnwrapStatus(status);
      ASSERT_NE(detail, nullptr);
      EXPECT_TRUE(detail->retryable());
      if (expected.error == tagged_error) {
        EXPECT_EQ(status.detail(), transient.detail());
      }
    }
  };
  // Check the same result contract with and without a metadata cache.
  for (const bool cached : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "cache enabled=" << cached);
    auto options = properties_;
    ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, cached ? "true" : "false"), std::nullopt);
    auto cold = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(options));
    ASSERT_NE(cold, nullptr);
    bool wait_for_follower = false;
    folly::Baton<> started;
    folly::Baton<> release;
    std::atomic<int> calls{0};
    cold->set_keyretriever([&](const std::string&) {
      if (wait_for_follower) {
        ++calls;
        started.post();
        release.try_wait_for(std::chrono::seconds(5));
      }
      if (failure) {
        std::rethrow_exception(failure);
      }
      return key;
    });
    const auto check_failure = [&](auto pending, const Failure& expected) {
      ASSERT_TRUE(pending.wait(std::chrono::seconds(5)).isReady());
      auto result = std::move(pending).getTry();
      ASSERT_TRUE(result.hasValue()) << result.exception().what();
      check_status(result.value().status(), expected);
    };
    for (const auto& injected : failures) {
      if (!injected.error)
        continue;
      failure = injected.error;
      ASSERT_NO_FATAL_FAILURE(check_failure(cold->get_chunk_reader_async(0).via(&executor), injected));
      ASSERT_NO_FATAL_FAILURE(check_failure(cold->take_async({0}, parallelism_).via(&executor), injected));
    }

    if (cached) {
      // Subscribe a second take while the first is retrieving the same file's key.
      wait_for_follower = true;
      failure = transient_key_error.error;
      auto join_load = [&] {
        EXPECT_TRUE(started.try_wait_for(std::chrono::seconds(5)));
        auto follower = cold->take_async({0}, parallelism_).toUnsafeFuture();
        EXPECT_FALSE(follower.isReady());
        release.post();
        return follower;
      };
      auto leader = cold->take_async({0}, parallelism_).via(&executor);
      auto follower = join_load();
      ASSERT_NO_FATAL_FAILURE(check_failure(std::move(leader), transient_key_error));
      ASSERT_NO_FATAL_FAILURE(check_failure(std::move(follower), transient_key_error));
      EXPECT_EQ(calls, 1);
      // A synchronous leader and its asynchronous waiter see the same status.
      started.reset();
      release.reset();
      auto sync_leader = std::async(std::launch::async, [&] { return cold->get_chunk_reader(0); });
      auto async_waiter = join_load();
      check_status(sync_leader.get().status(), transient_key_error);
      ASSERT_NO_FATAL_FAILURE(check_failure(std::move(async_waiter), transient_key_error));
      EXPECT_EQ(calls, 2);
      wait_for_follower = false;
    }
    failure = nullptr;
    ASSERT_AND_ASSIGN(auto retry, cold->get_chunk_reader_async(0).via(&executor).get());
    EXPECT_EQ(retry->total_number_of_chunks(), 2);
  }

  hold_reopen = true;
  for (const auto& injected : failures) {
    failure = injected.error;
    auto verify_completion = [&](auto make_future) {
      for (const std::string cancel_mode : {"none", "late", "in_flight"}) {
        const bool cancel_in_flight = cancel_mode == "in_flight";
        SCOPED_TRACE(::testing::Message()
                     << "failure=" << static_cast<bool>(failure) << " cancel_mode=" << cancel_mode);
        folly::CancellationSource cancellation;
        reopen_started.reset();
        allow_reopen.reset();
        auto token = cancel_mode == "none" ? folly::CancellationToken{} : cancellation.getToken();
        auto future = make_future(std::move(token)).via(&executor);
        EXPECT_TRUE(reopen_started.try_wait_for(std::chrono::seconds(5)));
        if (cancel_in_flight) {
          cancellation.requestCancellation();
        }
        // The public future must retain the started operation until it finishes,
        // even when its caller has already requested cancellation.
        EXPECT_FALSE(future.isReady());
        allow_reopen.post();
        ASSERT_TRUE(future.wait(std::chrono::seconds(5)).isReady());
        if (cancel_mode == "late") {
          // Cancellation after completion must not replace the completed result.
          cancellation.requestCancellation();
        }
        const auto result = std::move(future).get();
        if (failure) {
          check_status(result.status(), injected);
        } else {
          if (cancel_in_flight) {
            EXPECT_TRUE(result.status().IsCancelled()) << result.status();
          } else {
            EXPECT_TRUE(result.ok()) << result.status();
          }
        }
      }
    };
    verify_completion([&](folly::CancellationToken cancellation) {
      return chunk_reader->get_chunks_async({0}, parallelism_, std::move(cancellation));
    });
    verify_completion([&](folly::CancellationToken cancellation) {
      return reader->take_async({0}, parallelism_, nullptr, std::move(cancellation));
    });
  }
  multiple_children = true;
  auto verify_multiple_children = [&](auto make_future) {
    folly::CancellationSource cancellation;
    reopen_started.reset();
    allow_reopen.reset();
    second_reopen_started.reset();
    allow_second_reopen.reset();
    auto future = make_future(cancellation.getToken()).via(&executor);
    EXPECT_TRUE(reopen_started.try_wait_for(std::chrono::seconds(5)));
    EXPECT_TRUE(second_reopen_started.try_wait_for(std::chrono::seconds(5)));
    cancellation.requestCancellation();
    allow_reopen.post();
    // The second file is still opening: neither cancellation nor the first
    // child's cancellation result can complete the aggregate early.
    future.wait(std::chrono::milliseconds(100));
    EXPECT_FALSE(future.isReady());
    allow_second_reopen.post();
    const auto result = std::move(future).get();
    EXPECT_TRUE(result.status().IsIOError()) << result.status();
  };
  for (const auto& cancelled :
       {std::make_exception_ptr(folly::FutureCancellation()), std::make_exception_ptr(folly::OperationCancelled())}) {
    failure = cancelled;
    verify_multiple_children([&](folly::CancellationToken cancellation) {
      return reader->get_chunk_reader_async(0, nullptr, std::move(cancellation));
    });
    verify_multiple_children([&](folly::CancellationToken cancellation) {
      return chunk_reader->get_chunks_async({0, 1}, parallelism_, std::move(cancellation));
    });
    verify_multiple_children([&](folly::CancellationToken cancellation) {
      return reader->take_async({0, test_batch_->num_rows()}, parallelism_, nullptr, std::move(cancellation));
    });
  }
}

TEST_P(APIWriterReaderTest, EnrypytionWriterReaderTest) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "CMEK test is only applicable for Parquet format currently.";
  }

  // Test CMEK integrationfile_reader.cc:304
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto properties = milvus_storage::api::Properties{};
  ASSERT_STATUS_OK(milvus_storage::InitTestProperties(properties));

  SetValue(properties, PROPERTY_WRITER_ENC_ENABLE, "true");
  std::string key(32, '\xff');
  key[16] = '\0';
  key[24] = '\0';
  const auto encoded_key = arrow::util::base64_encode(key);
  ASSERT_EQ(SetValue(properties, PROPERTY_WRITER_ENC_KEY, encoded_key.c_str()), std::nullopt);
  SetValue(properties, PROPERTY_WRITER_ENC_META, "encryption_meta_data");
  SetValue(properties, PROPERTY_WRITER_ENC_ALGORITHM, ENCRYPTION_ALGORITHM_AES_GCM_V1);

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties));
  ASSERT_NE(writer, nullptr);

  // Write test data
  ASSERT_OK(writer->write(test_batch_));

  // Close and get cgs
  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Test reading with encryption
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties));
  ASSERT_NE(reader, nullptr);
  int called_keyretriever = 0;
  std::string key_id_used;
  reader->set_keyretriever([&called_keyretriever, &key_id_used, &key](const std::string& key_id) -> std::string {
    called_keyretriever++;
    key_id_used = key_id;
    return key;
  });

  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();
  ASSERT_NE(batch_reader, nullptr);
  ASSERT_GE(called_keyretriever, 1);
  ASSERT_EQ(key_id_used, "encryption_meta_data");

  auto chunk_reader_result = reader->get_chunk_reader(0);
  ASSERT_TRUE(chunk_reader_result.ok()) << chunk_reader_result.status().ToString();
  auto chunk_reader = std::move(chunk_reader_result).ValueOrDie();
  ASSERT_NE(chunk_reader, nullptr);
  ASSERT_GE(called_keyretriever, 1);
  ASSERT_EQ(key_id_used, "encryption_meta_data");

  auto chunk_result = chunk_reader->get_chunk(0);
  ASSERT_TRUE(chunk_result.ok()) << chunk_result.status().ToString();
  ASSERT_NE(chunk_result.ValueOrDie(), nullptr);
  ASSERT_TRUE(chunk_result.ValueOrDie()->Equals(*test_batch_));
  ASSERT_GE(called_keyretriever, 1);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(properties), PROPERTY_WRITER_ENC_KEY),
            encoded_key);

  ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  auto rust_reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties));
  std::atomic<int> lookups{0};
  rust_reader->set_keyretriever([&](const std::string&) {
    ++lookups;
    return key;
  });
  folly::CPUThreadPoolExecutor executor(2);
  auto open = rust_reader->get_chunk_reader_async(0).via(&executor);
  auto take = rust_reader->take_async({0}, 1).via(&executor);
  ASSERT_AND_ASSIGN(auto original, std::move(open).get());
  ASSERT_AND_ASSIGN(auto row, std::move(take).get());
  EXPECT_EQ(row->num_rows(), 1);
  EXPECT_EQ(lookups, 1);

  // A new registration gets a fresh cache. Existing readers keep the original metadata.
  rust_reader->set_keyretriever([](const std::string&) { return std::string(32, 'x'); });
  EXPECT_FALSE(rust_reader->get_chunk_reader_async(0).via(&executor).get().ok());
  rust_reader->set_keyretriever(nullptr);
  EXPECT_FALSE(rust_reader->get_chunk_reader(0).ok());
  ASSERT_AND_ASSIGN(auto original_chunk, original->get_chunk(0));
  EXPECT_TRUE(original_chunk->Equals(*test_batch_));
}

TEST_P(APIWriterReaderTest, DisabledMetadataCacheReopensEncryptedParquetMetadata) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "CMEK metadata cache test is only applicable for Parquet format currently.";
  }

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto properties = milvus_storage::api::Properties{};
  ASSERT_STATUS_OK(milvus_storage::InitTestProperties(properties));

  ASSERT_EQ(SetValue(properties, PROPERTY_WRITER_ENC_ENABLE, "true"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_WRITER_ENC_KEY, "Zm9vdGVyX2tleV8xNkJfXw=="), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_WRITER_ENC_META, "encryption_meta_data"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_WRITER_ENC_ALGORITHM, ENCRYPTION_ALGORITHM_AES_GCM_V1), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);

  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties));
  ASSERT_NE(writer, nullptr);
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  int called_keyretriever = 0;
  auto key_retriever = [&called_keyretriever](const std::string& key_id) -> std::string {
    EXPECT_EQ(key_id, "encryption_meta_data");
    ++called_keyretriever;
    return "footer_key_16B__";
  };

  std::vector<std::string> all_columns;
  all_columns.reserve(schema_->num_fields());
  for (const auto& field : schema_->fields()) {
    all_columns.emplace_back(field->name());
  }

  ASSERT_AND_ASSIGN(auto direct_chunk_reader,
                    ColumnGroupReader::create(schema_, (*cgs)[0], all_columns,
                                              std::make_shared<const api::Properties>(properties), key_retriever));
  ASSERT_NE(direct_chunk_reader, nullptr);
  ASSERT_GT(called_keyretriever, 0);
  const auto calls_after_direct_chunk_reader = called_keyretriever;

  ASSERT_AND_ASSIGN(
      auto direct_lazy_reader,
      ColumnGroupLazyReader::create(schema_, (*cgs)[0], std::make_shared<const api::Properties>(properties),
                                    all_columns, key_retriever));
  ASSERT_NE(direct_lazy_reader, nullptr);
  ASSERT_AND_ASSIGN(auto direct_table, direct_lazy_reader->take({0}, 1));
  ASSERT_NE(direct_table, nullptr);
  ASSERT_GT(called_keyretriever, calls_after_direct_chunk_reader);
  const auto calls_after_direct_lazy_reader = called_keyretriever;

  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties));
  ASSERT_NE(reader, nullptr);
  reader->set_keyretriever(key_retriever);

  ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
  ASSERT_NE(batch_reader, nullptr);
  ASSERT_GT(called_keyretriever, calls_after_direct_lazy_reader);
  const auto calls_after_record_batch_reader = called_keyretriever;

  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
  ASSERT_NE(chunk_reader, nullptr);
  EXPECT_GT(called_keyretriever, calls_after_record_batch_reader);
  const auto calls_after_chunk_reader = called_keyretriever;

  ASSERT_AND_ASSIGN(auto table, reader->take({0, 50}, 2));
  ASSERT_NE(table, nullptr);
  EXPECT_GT(called_keyretriever, calls_after_chunk_reader);
}

// port by packed/tests
TEST_P(APIWriterReaderTest, TestNullableFields) {
  // Create schema with nullable fields
  auto nullable_schema = arrow::schema(
      {arrow::field("int32", arrow::int32(), true, arrow::key_value_metadata({"PARQUET:field_id"}, {"100"})),
       arrow::field("int64", arrow::int64(), true, arrow::key_value_metadata({"PARQUET:field_id"}, {"200"})),
       arrow::field("str", arrow::utf8(), true, arrow::key_value_metadata({"PARQUET:field_id"}, {"300"}))});

  // Create record batch with null values
  arrow::Int32Builder int_builder;
  arrow::Int64Builder int64_builder;
  arrow::StringBuilder str_builder;

  // Add some null values
  ASSERT_STATUS_OK(int_builder.Append(100));
  ASSERT_STATUS_OK(int_builder.AppendNull());
  ASSERT_STATUS_OK(int_builder.Append(300));
  ASSERT_STATUS_OK(int64_builder.Append(1000));
  ASSERT_STATUS_OK(int64_builder.Append(2000));
  ASSERT_STATUS_OK(int64_builder.AppendNull());
  ASSERT_STATUS_OK(str_builder.Append("hello"));
  ASSERT_STATUS_OK(str_builder.AppendNull());
  ASSERT_STATUS_OK(str_builder.Append("world"));

  std::shared_ptr<arrow::Array> int_array, int64_array, str_array;
  ASSERT_STATUS_OK(int_builder.Finish(&int_array));
  ASSERT_STATUS_OK(int64_builder.Finish(&int64_array));
  ASSERT_STATUS_OK(str_builder.Finish(&str_array));

  std::vector<std::shared_ptr<arrow::Array>> arrays = {int_array, int64_array, str_array};
  auto nullable_batch = arrow::RecordBatch::Make(nullable_schema, 3, arrays);

  int batch_size = 500;
  auto column_groups = std::vector<std::vector<int>>{{2}, {0, 1}};

  // writer
  std::string patterns = "int32|int64,str";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, nullable_schema));
  auto writer = Writer::create(base_path_, nullable_schema, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  for (int i = 0; i < batch_size; ++i) {
    ASSERT_TRUE(writer->write(nullable_batch).ok());
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // reader
  auto reader = Reader::create(cgs, nullable_schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();
  // Read and validate null values
  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  ASSERT_STATUS_OK(batch_reader->Close());

  ASSERT_EQ(table->num_rows(), batch_size * 3);
  ASSERT_EQ(table->num_columns(), 3);

  // Validate null counts
  ASSERT_EQ(table->column(0)->null_count(), batch_size);  // 1 out of every 3 values is null
  ASSERT_EQ(table->column(1)->null_count(), batch_size);  // 1 out of every 3 values is null
  ASSERT_EQ(table->column(2)->null_count(), batch_size);  // 1 out of every 3 values is null
}

TEST_P(APIWriterReaderTest, TestMixedNullableAndNonNullable) {
  // Create schema with mixed nullable and non-nullable fields
  auto mixed_schema = arrow::schema({
      arrow::field("int32", arrow::int32(), false,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"100"})),  // non-nullable
      arrow::field("int64", arrow::int64(), true,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"200"})),  // nullable
      arrow::field("str", arrow::utf8(), false,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"300"}))  // non-nullable
  });

  // Create record batch
  arrow::Int32Builder int_builder;
  arrow::Int64Builder int64_builder;
  arrow::StringBuilder str_builder;

  ASSERT_STATUS_OK(int_builder.AppendValues({100, 200, 300}));
  ASSERT_STATUS_OK(int64_builder.Append(1000));
  ASSERT_STATUS_OK(int64_builder.AppendNull());
  ASSERT_STATUS_OK(int64_builder.Append(3000));
  ASSERT_STATUS_OK(str_builder.AppendValues({"hello", "world", "test"}));

  std::shared_ptr<arrow::Array> int_array, int64_array, str_array;
  ASSERT_STATUS_OK(int_builder.Finish(&int_array));
  ASSERT_STATUS_OK(int64_builder.Finish(&int64_array));
  ASSERT_STATUS_OK(str_builder.Finish(&str_array));

  std::vector<std::shared_ptr<arrow::Array>> arrays = {int_array, int64_array, str_array};
  auto mixed_batch = arrow::RecordBatch::Make(mixed_schema, 3, arrays);

  int batch_size = 300;

  // writer
  std::string patterns = "str,int32|int64";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, mixed_schema));
  auto writer =
      Writer::create(base_path_, mixed_schema, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  for (int i = 0; i < batch_size; ++i) {
    EXPECT_TRUE(writer->write(mixed_batch).ok());
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // Test reading full schema
  auto reader1 = Reader::create(cgs, mixed_schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader1, nullptr);

  auto batch_reader_result1 = reader1->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result1.ok()) << batch_reader_result1.status().ToString();
  auto batch_reader1 = std::move(batch_reader_result1).ValueOrDie();

  ASSERT_AND_ASSIGN(auto table1, batch_reader1->ToTable());
  ASSERT_STATUS_OK(batch_reader1->Close());

  ASSERT_EQ(table1->num_rows(), batch_size * 3);
  ASSERT_EQ(table1->column(0)->null_count(), 0);           // non-nullable
  ASSERT_EQ(table1->column(1)->null_count(), batch_size);  // nullable, 1 out of every 3 values is null
  ASSERT_EQ(table1->column(2)->null_count(), 0);           // non-nullable

  // Test schema evolution - change non-nullable field to nullable for reading
  auto evolved_schema = arrow::schema({
      arrow::field("int32", arrow::int32(), true,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"100"})),  // changed to nullable
      arrow::field("int64", arrow::int64(), true,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"200"})),  // kept nullable
      arrow::field("str", arrow::utf8(), true,
                   arrow::key_value_metadata({"PARQUET:field_id"}, {"300"}))  // changed to nullable
  });

  auto reader2 = Reader::create(cgs, evolved_schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader2, nullptr);

  auto batch_reader_result2 = reader2->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result2.ok()) << batch_reader_result2.status().ToString();
  auto batch_reader2 = std::move(batch_reader_result2).ValueOrDie();

  ASSERT_AND_ASSIGN(auto table2, batch_reader2->ToTable());
  ASSERT_STATUS_OK(batch_reader2->Close());

  ASSERT_EQ(table2->num_rows(), batch_size * 3);
  ASSERT_EQ(table2->column(0)->null_count(),
            0);  // Although schema changed to nullable, data itself does not have nulls
  ASSERT_EQ(table2->column(1)->null_count(), batch_size);
  ASSERT_EQ(table2->column(2)->null_count(), 0);
}

TEST_P(APIWriterReaderTest, TestAllNullFields) {
  int batch_size = 400;
  int number_of_rows = 20;

  // Create schema with all nullable fields
  auto all_nullable_schema = arrow::schema(
      {arrow::field("int32", arrow::int32(), true, arrow::key_value_metadata({"PARQUET:field_id"}, {"100"})),
       arrow::field("int64", arrow::int64(), true, arrow::key_value_metadata({"PARQUET:field_id"}, {"200"})),
       arrow::field("str", arrow::utf8(), true, arrow::key_value_metadata({"PARQUET:field_id"}, {"300"}))});

  // Create record batch with all null values
  arrow::Int32Builder int_builder;
  arrow::Int64Builder int64_builder;
  arrow::StringBuilder str_builder;

  // Append nulls
  for (int i = 0; i < number_of_rows; ++i) {
    ASSERT_STATUS_OK(int_builder.AppendNull());
    ASSERT_STATUS_OK(int64_builder.AppendNull());
    ASSERT_STATUS_OK(str_builder.AppendNull());
  }

  std::shared_ptr<arrow::Array> int_array, int64_array, str_array;
  ASSERT_STATUS_OK(int_builder.Finish(&int_array));
  ASSERT_STATUS_OK(int64_builder.Finish(&int64_array));
  ASSERT_STATUS_OK(str_builder.Finish(&str_array));

  std::vector<std::shared_ptr<arrow::Array>> arrays = {int_array, int64_array, str_array};
  auto all_null_batch = arrow::RecordBatch::Make(all_nullable_schema, number_of_rows, arrays);

  // writer
  std::string patterns = "int32|int64,str";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, all_nullable_schema));
  auto writer = Writer::create(base_path_, all_nullable_schema, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  for (int i = 0; i < batch_size; ++i) {
    EXPECT_TRUE(writer->write(all_null_batch).ok());
  }

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // reader
  auto reader = Reader::create(cgs, all_nullable_schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);
  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();

  // Read and validate all null values
  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  ASSERT_STATUS_OK(batch_reader->Close());
  ASSERT_EQ(table->num_rows(), batch_size * number_of_rows);
  ASSERT_EQ(table->num_columns(), 3);
  // Validate all columns have all nulls
  ASSERT_EQ(table->column(0)->null_count(), batch_size * number_of_rows);
  ASSERT_EQ(table->column(1)->null_count(), batch_size * number_of_rows);
  ASSERT_EQ(table->column(2)->null_count(), batch_size * number_of_rows);
}

TEST_P(APIWriterReaderTest, TestLargeBatch) {
  // Test writing and reading a large record batch
  int large_batch_size = 100000;  // 100k rows

  // Create large record batch by repeating test_batch_
  std::vector<std::shared_ptr<arrow::Array>> large_arrays;
  for (int i = 0; i < test_batch_->num_columns(); ++i) {
    arrow::ArrayVector arrays_to_concat;
    for (int j = 0; j < large_batch_size / test_batch_->num_rows(); ++j) {
      arrays_to_concat.push_back(test_batch_->column(i));
    }
    std::shared_ptr<arrow::Array> large_array;
    auto concat_result = arrow::Concatenate(arrays_to_concat);
    ASSERT_TRUE(concat_result.ok()) << concat_result.status().ToString();
    large_arrays.push_back(concat_result.ValueOrDie());
  }
  auto large_batch = arrow::RecordBatch::Make(schema_, large_batch_size, large_arrays);

  // writer
  std::string patterns = "id|value, name, vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);

  EXPECT_TRUE(writer->write(large_batch).ok());

  auto cgs_result = writer->close();
  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();

  // reader
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);
  auto batch_reader_result = reader->get_record_batch_reader();
  ASSERT_TRUE(batch_reader_result.ok()) << batch_reader_result.status().ToString();
  auto batch_reader = std::move(batch_reader_result).ValueOrDie();
  // Read and validate large batch
  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  ASSERT_STATUS_OK(batch_reader->Close());
  ASSERT_EQ(table->num_rows(), large_batch_size);
  ASSERT_EQ(table->num_columns(), 4);
  // Validate data in each column
  for (int i = 0; i < table->num_columns(); ++i) {
    ASSERT_EQ(table->column(i)->null_count(), 0);
  }

  ASSERT_TRUE(large_batch->Equals(*table->CombineChunksToBatch().ValueOrDie()));
}

TEST_P(APIWriterReaderTest, TestEmptyFiles) {
  // writer
  std::string patterns = "id|value, name, vector";
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());

  for (const auto& cg : *cgs) {
    ASSERT_TRUE(cg->files.empty());
  }

  // reader
  auto reader = Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
  // Read and validate empty batch
  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  ASSERT_STATUS_OK(batch_reader->Close());
  ASSERT_EQ(table->num_rows(), 0);
  ASSERT_EQ(table->num_columns(), 4);

  std::vector<int64_t> row_indices = {0};
  ASSERT_STATUS_NOT_OK(reader->take(row_indices, parallelism_));  // out of range

  cgs = reader->get_column_groups();
  ASSERT_NE(cgs, nullptr);

  for (size_t i = 0; i < cgs->size(); ++i) {
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(i));
    ASSERT_EQ(chunk_reader->total_number_of_chunks(), 0);
    ASSERT_AND_ASSIGN(auto chunk_size, chunk_reader->get_chunk_estimated_size());
    ASSERT_EQ(chunk_size.size(), 0);
    ASSERT_AND_ASSIGN(auto chunk_rows, chunk_reader->get_chunk_rows());
    ASSERT_EQ(chunk_rows.size(), 0);

    ASSERT_STATUS_NOT_OK(chunk_reader->get_chunk_indices(row_indices));         // out of range
    ASSERT_STATUS_NOT_OK(chunk_reader->get_chunk(0));                           // out of range
    ASSERT_STATUS_NOT_OK(chunk_reader->get_chunks(row_indices, parallelism_));  // out of range
  }
}

TEST_P(APIWriterReaderTest, TestFileRolling) {
  size_t write_times = 10;
  const auto sliced_batch = test_batch_->Slice(3, 17);
  const auto single_batch_rows = sliced_batch->num_rows();
  const auto single_batch_size = GetRecordBatchMemorySize(sliced_batch);
  // {rolling size, expected files}
  std::unordered_map<uint64_t, size_t> test_rolling = {
      {0, write_times},                  // always rolling
      {single_batch_size, write_times},  // 1B, always rolling
      {single_batch_size * write_times / 5, 5},
      {single_batch_size * 4, 3},
      {single_batch_size * write_times / 2, 2},
      {single_batch_size * write_times, 1},
      {single_batch_size * write_times * 2, 1},
      {single_batch_size * write_times * 10, 1},
      {UINT64_MAX, 1}  // no rolling
  };

  for (auto& [rolling_size, expected_files] : test_rolling) {
    auto properties = milvus_storage::api::Properties{};
    ASSERT_STATUS_OK(milvus_storage::InitTestProperties(properties));
    SetValue(properties, PROPERTY_WRITER_FILE_ROLLING_SIZE, std::to_string(rolling_size).c_str());

    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties));
    for (size_t i = 0; i < write_times; ++i) {
      ASSERT_OK(writer->write(sliced_batch));
      ASSERT_OK(writer->flush());
    }
    ASSERT_AND_ASSIGN(auto cgs, writer->close());
    ASSERT_EQ(cgs->size(), 1);
    ASSERT_NE((*cgs)[0], nullptr);
    const auto& files = (*cgs)[0]->files;
    ASSERT_EQ(files.size(), expected_files);
    for (const auto& file : files) {
      ASSERT_TRUE(file.properties.contains(kPropertyColumnUncompressedSizes));
      const auto sizes = nlohmann::json::parse(file.properties.at(kPropertyColumnUncompressedSizes));
      ASSERT_EQ(sizes.size(), sliced_batch->num_columns());
      const auto rows = file.end_index - file.start_index;
      ASSERT_GT(rows, 0);
      ASSERT_EQ(rows % single_batch_rows, 0);
      const auto batch_count = rows / single_batch_rows;
      for (int i = 0; i < sliced_batch->num_columns(); ++i) {
        const auto& name = schema_->field(i)->name();
        const auto size = GetArrowArrayMemorySize(sliced_batch->column(i)) * batch_count;
        EXPECT_EQ(sizes.at(name), size) << file.path << " column " << name;
      }
    }
  }

  ASSERT_AND_ASSIGN(
      auto test_batch_512_dim,
      CreateTestData(schema_, 0 /*start_offset */, false /* random data */, 100 /* num_rows */, 512 /* vector_dim */,
                     10 /* string_length */, std::array<bool, 4>{true, true, true, true} /*needed_columns */));

  auto vec_rb_size = GetRecordBatchMemorySize(arrow::RecordBatch::Make(
      arrow::schema({schema_->field(3)}), test_batch_512_dim->num_rows(), {test_batch_512_dim->column(3)}));

  // file rowing with different column groups
  // rolling by size, {rolling size, expected_files in 4 columns}
  std::unordered_map<uint64_t, size_t> test_rolling_in_diff_cgs = {
      {vec_rb_size, write_times},     {vec_rb_size * write_times / 5, 5},  {vec_rb_size * write_times / 2, 2},
      {vec_rb_size * write_times, 1}, {vec_rb_size * write_times * 10, 1},
  };

  for (auto& [rolling_size, expected_files] : test_rolling_in_diff_cgs) {
    auto properties = milvus_storage::api::Properties{};
    ASSERT_STATUS_OK(milvus_storage::InitTestProperties(properties));
    SetValue(properties, PROPERTY_WRITER_FILE_ROLLING_SIZE, std::to_string(rolling_size).c_str());

    ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy("id, value, name, vector", format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties));
    for (size_t i = 0; i < write_times; ++i) {
      ASSERT_OK(writer->write(test_batch_512_dim));
      ASSERT_OK(writer->flush());
    }
    ASSERT_AND_ASSIGN(auto cgs, writer->close());
    ASSERT_EQ(cgs->size(), 4);
    for (size_t i = 0; i < 3; i++) {
      EXPECT_NE((*cgs)[i], nullptr);
      ASSERT_LE((*cgs)[i]->files.size(), expected_files);
    }
    EXPECT_NE((*cgs)[3], nullptr);
    EXPECT_EQ((*cgs)[3]->files.size(), expected_files);
  }
}

TEST_P(APIWriterReaderTest, ReadWithoutSchema) {
  // Test reading without providing a schema (schema=nullptr).
  // The reader should derive field types from the underlying file metadata.

  auto verify_read = [&](const std::shared_ptr<ColumnGroups>& cgs,
                         const std::shared_ptr<std::vector<std::string>>& needed_columns, size_t expected_columns,
                         const std::shared_ptr<const api::Properties>& props = nullptr) {
    auto read_props = props ? props : std::make_shared<const api::Properties>(properties_);
    auto reader = Reader::create(cgs, nullptr, needed_columns, read_props);
    ASSERT_NE(reader, nullptr);

    // get_record_batch_reader
    {
      ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
      ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
      EXPECT_EQ(table->num_rows(), 100);
      EXPECT_EQ(table->num_columns(), expected_columns);
    }

    // get_chunk_reader / get_chunk / get_chunks
    {
      ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
      ASSERT_GT(chunk_reader->total_number_of_chunks(), 0);

      ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
      ASSERT_NE(chunk, nullptr);
      EXPECT_GT(chunk->num_rows(), 0);

      ASSERT_AND_ASSIGN(auto chunks, chunk_reader->get_chunks({0}, parallelism_));
      ASSERT_EQ(chunks.size(), 1);
      EXPECT_EQ(chunks[0]->num_rows(), chunk->num_rows());
    }

    // take
    {
      std::vector<int64_t> row_indices = {0, 10, 50, 99};
      ASSERT_AND_ASSIGN(auto table, reader->take(row_indices, parallelism_));
      ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
      ASSERT_EQ(batch->num_rows(), row_indices.size());
      EXPECT_EQ(batch->num_columns(), expected_columns);
    }
  };

  // Single CG
  {
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    ASSERT_OK(writer->write(test_batch_));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());

    // nc=nullptr: read all columns
    verify_read(cgs, nullptr, 4);

    // nc={"id","value"}: projection
    auto nc = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "value"});
    verify_read(cgs, nc, 2);
  }

  ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
  ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));

  // Multi CG: "id, name | value, vector"
  {
    std::string patterns = "id, name|value, vector";
    ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    ASSERT_OK(writer->write(test_batch_));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());

    // nc=nullptr: read all columns across CGs
    verify_read(cgs, nullptr, 4);

    // nc={"id","value"}: projection across CGs (id from CG0, value from CG1)
    auto nc = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id", "value"});
    verify_read(cgs, nc, 2);

    // tiny memory budget (1 byte): verify schema derivation still works
    auto small_budget_props = properties_;
    SetValue(small_budget_props, PROPERTY_READER_RECORD_BATCH_MAX_SIZE, "1");
    verify_read(cgs, nullptr, 4, std::make_shared<const api::Properties>(small_budget_props));
  }
}

TEST_P(APIWriterReaderTest, ParquetPrebufferHoleSizeLimitReducesReadIOCount) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Parquet prebuffer properties only apply to parquet format.";
  }
  if (!IsLocalFileSystem(fs_)) {
    GTEST_SKIP() << "This metrics assertion is local-fs only.";
  }

  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  if (!observable) {
    GTEST_SKIP() << "Filesystem does not expose metrics.";
  }
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  if (!metrics) {
    GTEST_SKIP() << "Filesystem metrics are unavailable.";
  }

  auto fixed_binary_schema = MakePrebufferFixedBinarySchema();
  ASSERT_AND_ASSIGN(auto fixed_binary_batch, MakePrebufferFixedBinaryBatch(fixed_binary_schema));

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, fixed_binary_schema));
  auto writer = Writer::create(base_path_, fixed_binary_schema, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);
  ASSERT_STATUS_OK(writer->write(fixed_binary_batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1);
  ASSERT_EQ((*cgs)[0]->format, LOON_FORMAT_PARQUET);
  ASSERT_EQ((*cgs)[0]->columns, std::vector<std::string>{"embedding"});

  auto read_count_with_hole_limit = [&](int64_t hole_size_limit) -> arrow::Result<int64_t> {
    auto read_properties =
        MakePrebufferReadProperties(std::make_shared<const api::Properties>(properties_), hole_size_limit);
    auto reader =
        Reader::create(cgs, fixed_binary_schema, nullptr, std::make_shared<const api::Properties>(read_properties));
    if (!reader) {
      return arrow::Status::Invalid("failed to create reader");
    }
    ARROW_ASSIGN_OR_RAISE(auto rb_reader, reader->get_record_batch_reader());

    metrics->Reset();
    ARROW_ASSIGN_OR_RAISE(auto table, rb_reader->ToTable());
    ARROW_RETURN_NOT_OK(rb_reader->Close());

    if (table->num_rows() != kPrebufferTestRows || table->num_columns() != 1) {
      return arrow::Status::Invalid("unexpected table shape: rows=", table->num_rows(),
                                    ", columns=", table->num_columns());
    }
    return metrics->GetReadCount();
  };

  ASSERT_AND_ASSIGN(auto small_hole_read_count, read_count_with_hole_limit(kPrebufferSmallHoleLimit));
  ASSERT_AND_ASSIGN(auto large_hole_read_count, read_count_with_hole_limit(kPrebufferLargeHoleLimit));

  ASSERT_GT(small_hole_read_count, 0);
  ASSERT_GT(large_hole_read_count, 0);
  EXPECT_LT(large_hole_read_count, small_hole_read_count);
}

TEST_P(APIWriterReaderTest, ParquetEagerPrebufferReadsTheSameRangesAsLazy) {
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Parquet prebuffer properties only apply to parquet format.";
  }
  if (!IsLocalFileSystem(fs_)) {
    GTEST_SKIP() << "This metrics assertion is local-fs only.";
  }

  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  if (!observable) {
    GTEST_SKIP() << "Filesystem does not expose metrics.";
  }
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  if (!metrics) {
    GTEST_SKIP() << "Filesystem metrics are unavailable.";
  }

  auto fixed_binary_schema = MakePrebufferFixedBinarySchema();
  ASSERT_AND_ASSIGN(auto fixed_binary_batch, MakePrebufferFixedBinaryBatch(fixed_binary_schema));

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, fixed_binary_schema));
  auto writer = Writer::create(base_path_, fixed_binary_schema, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);
  ASSERT_STATUS_OK(writer->write(fixed_binary_batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1);

  // One read call covers the whole file; 2 MiB ranges cut it into several requests.
  auto read_with_lazy = [&](const char* lazy) -> arrow::Result<std::pair<std::shared_ptr<arrow::Table>, int64_t>> {
    auto read_properties =
        MakePrebufferReadProperties(std::make_shared<const api::Properties>(properties_), kPrebufferLargeHoleLimit);
    SetValue(read_properties, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT,
             std::to_string(2LL * 1024 * 1024).c_str());
    SetValue(read_properties, PROPERTY_READER_PARQUET_PREBUFFER_LAZY, lazy);
    auto reader =
        Reader::create(cgs, fixed_binary_schema, nullptr, std::make_shared<const api::Properties>(read_properties));
    if (!reader) {
      return arrow::Status::Invalid("failed to create reader");
    }
    ARROW_ASSIGN_OR_RAISE(auto rb_reader, reader->get_record_batch_reader());

    metrics->Reset();
    ARROW_ASSIGN_OR_RAISE(auto table, rb_reader->ToTable());
    ARROW_RETURN_NOT_OK(rb_reader->Close());
    return std::make_pair(table, metrics->GetReadCount());
  };

  ASSERT_AND_ASSIGN(auto lazy, read_with_lazy("true"));
  ASSERT_AND_ASSIGN(auto eager, read_with_lazy("false"));

  EXPECT_GT(lazy.second, 1);
  EXPECT_EQ(eager.second, lazy.second);
  ASSERT_EQ(eager.first->num_rows(), kPrebufferTestRows);
  EXPECT_TRUE(eager.first->Equals(*lazy.first));
}

INSTANTIATE_TEST_SUITE_P(APIWriterReaderTestP,
                         APIWriterReaderTest,
                         ::testing::Combine(::testing::Values(LOON_FORMAT_PARQUET, LOON_FORMAT_VORTEX),
                                            ::testing::Values(1, 4)));

INSTANTIATE_TEST_SUITE_P(VortexV2,
                         VortexWriterBufferTest,
                         ::testing::Values(std::make_tuple(std::string(LOON_FORMAT_VORTEX), size_t{1})));

}  // namespace milvus_storage::test
