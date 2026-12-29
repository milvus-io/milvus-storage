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

#include <atomic>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include <arrow/api.h>
#include <arrow/extension_type.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/api.h>
#include <arrow/scalar.h>
#include <arrow/testing/gtest_util.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <arrow/util/ubsan.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/ScopeGuard.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/executors/ThreadedExecutor.h>
#include <folly/synchronization/Baton.h>
#include <parquet/arrow/schema.h>
#include <parquet/metadata.h>
#include <parquet/type_fwd.h>
#include <parquet/arrow/writer.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/writer.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/ffi_filesystem_c.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/format/format_statistics.h"
#include "milvus-storage/format/async_tasks.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "milvus-storage/format/lance/lance_table_writer.h"
#include "milvus-storage/format/parquet/parquet_format.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_writer.h"
#include "milvus-storage/format/parquet/parquet_writer.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "parquet/parquet_bridge.h"
#include "test_env.h"

// Internal bridge entry point exercised with a deferred native completion.
extern "C" LoonFFIResult loon_filesystem_reader_get_size_async(FileSystemReaderHandle,
                                                               void (*)(void*, LoonFFIResult, uint64_t),
                                                               void*);

namespace milvus_storage::test {

using namespace milvus_storage::api;

namespace {

static_assert(FormatReaderWithAsyncMetadata<parquet::ParquetFormatReader>);
static_assert(FormatReaderWithAsyncMetadata<parquet::ParquetRustFormatReader>);
static_assert(FormatReaderWithAsyncMetadata<vortex::VortexFormatReader>);
static_assert(FormatReaderWithAsyncMetadata<lance::LanceTableReader>);
static_assert(!FormatReaderWithAsyncMetadata<iceberg::IcebergFormatReader>);

class NestedStructExtensionType : public arrow::ExtensionType {
  public:
  explicit NestedStructExtensionType(std::shared_ptr<arrow::DataType> storage_type)
      : arrow::ExtensionType(std::move(storage_type)) {}

  std::string extension_name() const override { return "milvus_storage.test.nested_struct"; }

  bool ExtensionEquals(const arrow::ExtensionType& other) const override {
    return extension_name() == other.extension_name() && storage_type()->Equals(*other.storage_type());
  }

  std::shared_ptr<arrow::Array> MakeArray(std::shared_ptr<arrow::ArrayData> data) const override {
    return std::make_shared<arrow::ExtensionArray>(std::move(data));
  }

  arrow::Result<std::shared_ptr<arrow::DataType>> Deserialize(std::shared_ptr<arrow::DataType> storage_type,
                                                              const std::string&) const override {
    return std::make_shared<NestedStructExtensionType>(std::move(storage_type));
  }

  std::string Serialize() const override { return ""; }
};

class ExtensionTypeRegistrationGuard {
  public:
  explicit ExtensionTypeRegistrationGuard(std::string extension_name) : extension_name_(std::move(extension_name)) {}

  ~ExtensionTypeRegistrationGuard() {
    auto status = arrow::UnregisterExtensionType(extension_name_);
    if (!status.ok() && !status.IsKeyError()) {
      ADD_FAILURE() << status.ToString();
    }
  }

  private:
  std::string extension_name_;
};

struct FileSystemReadStats {
  std::atomic<int> open_path_count{0};
  std::atomic<int> open_info_count{0};
  std::atomic<int> close_count{0};
  folly::Baton<> first_close;
  std::atomic<int> async_read_into_count{0};
  std::atomic<int> async_get_size_count{0};
  std::atomic<int64_t> first_async_read_position{-1};
  std::atomic<int64_t> first_async_read_size{-1};
  std::function<arrow::Future<std::shared_ptr<arrow::Buffer>>(
      std::shared_ptr<arrow::io::RandomAccessFile>, int64_t, int64_t)>
      read_async;
  std::function<arrow::Future<int64_t>(std::shared_ptr<arrow::io::RandomAccessFile>, int64_t, int64_t, uint8_t*)>
      read_at_async_into;

  int record_async_read(int64_t position, int64_t nbytes) {
    const auto read_index = async_read_into_count.fetch_add(1, std::memory_order_relaxed);
    if (read_index == 0) {
      first_async_read_position.store(position, std::memory_order_relaxed);
      first_async_read_size.store(nbytes, std::memory_order_relaxed);
    }
    {
      std::lock_guard<std::mutex> lock(async_read_thread_mutex);
      async_read_threads.emplace_back(std::this_thread::get_id());
    }
    return read_index;
  }

  void record_open_thread() {
    std::lock_guard<std::mutex> lock(open_thread_mutex);
    open_thread = std::this_thread::get_id();
  }

  std::thread::id get_open_thread() const {
    std::lock_guard<std::mutex> lock(open_thread_mutex);
    return open_thread;
  }

  std::thread::id get_async_read_thread(size_t read_index) const {
    std::lock_guard<std::mutex> lock(async_read_thread_mutex);
    return async_read_threads.at(read_index);
  }

  private:
  mutable std::mutex open_thread_mutex;
  std::thread::id open_thread;
  mutable std::mutex async_read_thread_mutex;
  std::vector<std::thread::id> async_read_threads;
};

struct PendingAsyncOpenState {
  arrow::Future<int64_t> size_future = arrow::Future<int64_t>::Make();
  arrow::Future<int64_t> read_future = arrow::Future<int64_t>::Make();
  folly::Baton<> size_requested;
  folly::Baton<> read_requested;
  folly::Baton<> second_read_requested;
  std::atomic<int64_t> cached_size{-1};
  std::atomic<bool> sync_get_size_before_ready{false};

  void complete_size(int64_t size) {
    cached_size.store(size, std::memory_order_release);
    size_future.MarkFinished(size);
  }

  void complete_read() {
    std::shared_ptr<arrow::io::RandomAccessFile> file;
    int64_t position = 0;
    int64_t nbytes = 0;
    uint8_t* out = nullptr;
    {
      std::lock_guard<std::mutex> lock(read_mutex);
      file = read_file;
      position = read_position;
      nbytes = read_size;
      out = read_out;
    }

    if (!file || !out) {
      read_future.MarkFinished(arrow::Status::Invalid("Async footer read was not requested"));
      return;
    }
    read_future.MarkFinished(file->ReadAt(position, nbytes, out));
  }

  std::mutex read_mutex;
  std::shared_ptr<arrow::io::RandomAccessFile> read_file;
  int64_t read_position = 0;
  int64_t read_size = 0;
  uint8_t* read_out = nullptr;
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
  void add(folly::Func func) override {
    if (reject_next_.exchange(false, std::memory_order_acq_rel)) {
      throw std::runtime_error("intentional executor rejection");
    }
    executor_.add(std::move(func));
  }

  void reject_next_add() { reject_next_.store(true, std::memory_order_release); }

  private:
  std::atomic<bool> reject_next_{false};
  folly::CPUThreadPoolExecutor executor_{1};
};

class AsyncCountingRandomAccessFile final : public arrow::io::RandomAccessFile,
                                            public milvus_storage::NonBlockingRandomAccessFile {
  public:
  AsyncCountingRandomAccessFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                std::shared_ptr<FileSystemReadStats> stats,
                                std::shared_ptr<PendingAsyncOpenState> pending_open = nullptr)
      : file_(std::move(file)), stats_(std::move(stats)), pending_open_(std::move(pending_open)) {}

  arrow::Status Close() override {
    ARROW_RETURN_NOT_OK(file_->Close());
    if (stats_->close_count.fetch_add(1) == 0) {
      stats_->first_close.post();
    }
    return arrow::Status::OK();
  }
  arrow::Status Abort() override { return file_->Abort(); }
  arrow::Result<int64_t> Tell() const override { return file_->Tell(); }
  bool closed() const override { return file_->closed(); }
  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override { return file_->Read(nbytes, out); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override { return file_->Read(nbytes); }
  const arrow::io::IOContext& io_context() const override { return file_->io_context(); }
  arrow::Result<std::string_view> Peek(int64_t nbytes) override { return file_->Peek(nbytes); }
  bool supports_zero_copy() const override { return file_->supports_zero_copy(); }
  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadata() override {
    return file_->ReadMetadata();
  }
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext& io_context) override {
    return file_->ReadMetadataAsync(io_context);
  }
  arrow::Status Seek(int64_t position) override { return file_->Seek(position); }
  arrow::Result<int64_t> GetSize() override {
    if (!pending_open_) {
      return file_->GetSize();
    }

    const auto size = pending_open_->cached_size.load(std::memory_order_acquire);
    if (size < 0) {
      pending_open_->sync_get_size_before_ready.store(true, std::memory_order_relaxed);
      return arrow::Status::Invalid("Synchronous size lookup before GetSizeAsync completed");
    }
    return size;
  }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    return file_->ReadAt(position, nbytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    return file_->ReadAt(position, nbytes);
  }
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    const auto read_index = stats_->record_async_read(position, nbytes);
    if (stats_->read_at_async_into) {
      return stats_->read_at_async_into(file_, position, nbytes, out);
    }
    if (pending_open_ && read_index == 0) {
      {
        std::lock_guard<std::mutex> lock(pending_open_->read_mutex);
        pending_open_->read_file = file_;
        pending_open_->read_position = position;
        pending_open_->read_size = nbytes;
        pending_open_->read_out = out;
      }
      pending_open_->read_requested.post();
      return pending_open_->read_future;
    }
    if (pending_open_ && read_index == 1) {
      pending_open_->second_read_requested.post();
    }
    return arrow::Future<int64_t>::MakeFinished(file_->ReadAt(position, nbytes, out));
  }
  arrow::Future<int64_t> GetSizeAsync() override {
    stats_->async_get_size_count.fetch_add(1, std::memory_order_relaxed);
    if (pending_open_) {
      pending_open_->size_requested.post();
      return pending_open_->size_future;
    }
    return arrow::Future<int64_t>::MakeFinished(file_->GetSize());
  }
  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& io_context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    if (stats_->read_async) {
      return stats_->read_async(file_, position, nbytes);
    }
    return file_->ReadAsync(io_context, position, nbytes);
  }
  arrow::Status WillNeed(const std::vector<arrow::io::ReadRange>& ranges) override { return file_->WillNeed(ranges); }

  private:
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::shared_ptr<FileSystemReadStats> stats_;
  std::shared_ptr<PendingAsyncOpenState> pending_open_;
};

class AsyncCountingFileSystem final : public arrow::fs::SubTreeFileSystem {
  public:
  using arrow::fs::SubTreeFileSystem::OpenInputFile;

  AsyncCountingFileSystem(std::shared_ptr<arrow::fs::FileSystem> fs,
                          std::shared_ptr<FileSystemReadStats> stats,
                          std::shared_ptr<PendingAsyncOpenState> pending_open = nullptr)
      : arrow::fs::SubTreeFileSystem("", std::move(fs)),
        stats_(std::move(stats)),
        pending_open_(std::move(pending_open)) {}

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(path));
    stats_->open_path_count.fetch_add(1, std::memory_order_relaxed);
    stats_->record_open_thread();
    return std::make_shared<AsyncCountingRandomAccessFile>(std::move(file), stats_, pending_open_);
  }
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(info));
    stats_->open_info_count.fetch_add(1, std::memory_order_relaxed);
    stats_->record_open_thread();
    return std::make_shared<AsyncCountingRandomAccessFile>(std::move(file), stats_, pending_open_);
  }

  private:
  std::shared_ptr<FileSystemReadStats> stats_;
  std::shared_ptr<PendingAsyncOpenState> pending_open_;
};

}  // namespace

TEST(FormatReaderUtilityTest, RustFilesystemSizeCallbackUsesNativeFuture) {
  auto stats = std::make_shared<FileSystemReadStats>();
  auto pending = std::make_shared<PendingAsyncOpenState>();
  auto data = std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("1234"));
  RandomAccessFileWrapper file(std::make_shared<AsyncCountingRandomAccessFile>(data, stats, pending));
  struct CallbackState {
    std::weak_ptr<arrow::io::RandomAccessFile> file;
    std::optional<uint64_t> size;
  } state{file.get(), std::nullopt};
  auto callback = [](void* ctx, LoonFFIResult status, uint64_t value) {
    EXPECT_TRUE(loon_ffi_is_success(&status));
    loon_ffi_free_result(&status);
    auto& state = *static_cast<CallbackState*>(ctx);
    EXPECT_EQ(state.file.use_count(), 1) << "Only the reader handle may own the file when the waiter wakes";
    state.size = value;
  };
  auto submitted =
      loon_filesystem_reader_get_size_async(reinterpret_cast<FileSystemReaderHandle>(&file), callback, &state);
  ASSERT_TRUE(loon_ffi_is_success(&submitted));
  loon_ffi_free_result(&submitted);
  EXPECT_FALSE(state.size.has_value());
  pending->complete_size(4);
  EXPECT_EQ(state.size, 4u);
  EXPECT_EQ(stats->async_get_size_count.load(), 1);
  EXPECT_FALSE(pending->sync_get_size_before_ready.load());
}

TEST(FormatReaderUtilityTest, MemorySizeDistributionAvoidsIntermediateOverflow) {
  constexpr uint64_t kGiB = uint64_t{1} << 30;
  ASSERT_AND_ASSIGN(auto distributed, DistributeMemorySizes(8 * kGiB, {5 * kGiB, 5 * kGiB}));
  EXPECT_EQ(distributed, (std::vector<uint64_t>{4 * kGiB, 4 * kGiB}));
}

TEST(FormatReaderUtilityTest, MemorySizeDistributionKeepsZeroWeightsZero) {
  ASSERT_AND_ASSIGN(auto distributed, DistributeMemorySizes(3, {10, 10, 0}));
  EXPECT_EQ(distributed, (std::vector<uint64_t>{1, 2, 0}));
}

TEST(FormatReaderUtilityTest, ParquetChunkBloomFilterOutlivesReader) {
  // Apache parquet-testing fixture with a BYTE_ARRAY Bloom filter.
  const auto fixture = "data_index_bloom_encoding_with_length.parquet";
  auto path = std::filesystem::path("test/format/parquet/data") / fixture;
  if (!std::filesystem::exists(path)) {
    path = std::filesystem::path(__FILE__).parent_path() / "parquet/data" / fixture;
  }
  const auto fs = std::make_shared<arrow::fs::LocalFileSystem>();
  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  parquet::ParquetFormatReader default_reader(fs, path.string(), std::make_shared<const api::Properties>(properties),
                                              {}, nullptr);
  ASSERT_STATUS_OK(default_reader.open());
  const auto column = default_reader.get_schema()->field(0);
  ASSERT_AND_ASSIGN(auto default_chunks, default_reader.get_chunk_metadatas());
  ASSERT_FALSE(default_chunks.empty());
  const auto& default_statistics = default_chunks.front().column_statistics;
  if (default_statistics && default_statistics->contains(column->name())) {
    EXPECT_EQ(default_statistics->at(column->name()).bloom_filter, nullptr);
  }

  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_ENABLE_OPEN_WITH_BLOOMFILTER, "true"), std::nullopt);
  auto reader = std::make_unique<parquet::ParquetFormatReader>(
      fs, path.string(), std::make_shared<const api::Properties>(std::move(properties)), std::vector<std::string>{},
      nullptr);
  ASSERT_STATUS_OK(reader->open());
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_metadatas());
  ASSERT_FALSE(chunks.empty());
  ASSERT_NE(chunks.front().column_statistics, nullptr);
  ASSERT_TRUE(chunks.front().column_statistics->contains(column->name()));
  const auto statistics = chunks.front().column_statistics->at(column->name());
  ASSERT_NE(statistics.bloom_filter, nullptr);
  chunks.clear();
  reader.reset();

  ASSERT_AND_ASSIGN(auto present, arrow::MakeScalar(column->type(), std::string("Hello")));
  ASSERT_AND_ASSIGN(auto absent, arrow::MakeScalar(column->type(), std::string("NOT_EXISTS")));
  ASSERT_AND_ASSIGN(auto may_contain_present, statistics.bloom_filter->may_contain(*present));
  ASSERT_AND_ASSIGN(auto may_contain_absent, statistics.bloom_filter->may_contain(*absent));
  EXPECT_TRUE(may_contain_present);
  EXPECT_FALSE(may_contain_absent);
}

TEST(FormatReaderUtilityTest, ParquetEncryptedFooterSkipsUnsupportedBloomFilter) {
  // The plaintext Bloom filter fixture with an encrypted footer and explicit UTF-8 sort order.
  const auto fixture = "data_index_bloom_encrypted_footer.parquet";
  auto path = std::filesystem::path("test/format/parquet/data") / fixture;
  if (!std::filesystem::exists(path)) {
    path = std::filesystem::path(__FILE__).parent_path() / "parquet/data" / fixture;
  }
  const std::string key(16, 'k');
  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_ENABLE_OPEN_WITH_BLOOMFILTER, "true"), std::nullopt);
  parquet::ParquetFormatReader reader(std::make_shared<arrow::fs::LocalFileSystem>(), path.string(),
                                      std::make_shared<const api::Properties>(std::move(properties)), {},
                                      [key](const std::string&) { return key; });
  ASSERT_STATUS_OK(reader.open());

  ASSERT_AND_ASSIGN(auto chunks, reader.get_chunk_metadatas());
  ASSERT_FALSE(chunks.empty());
  ASSERT_NE(chunks.front().column_statistics, nullptr);
  const auto& statistics = chunks.front().column_statistics->at(reader.get_schema()->field(0)->name());
  EXPECT_EQ(statistics.bloom_filter, nullptr);
  ASSERT_NE(statistics.min, nullptr);
  ASSERT_NE(statistics.max, nullptr);
  EXPECT_EQ(statistics.min->ToString(), "Hello");
  EXPECT_EQ(statistics.max->ToString(), "today");
  ASSERT_AND_ASSIGN(auto batch, reader.get_chunk(0));
  EXPECT_GT(batch->num_rows(), 0);
}

class FormatReaderTest : public ::testing::TestWithParam<std::string> {
  protected:
  void SetUp() override {
    // Create temporary directory for test files
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));

    // Mirror fs.* into extfs.default.* so resolve_config can match Lance's Milvus-format URI
    ArrowFileSystemConfig fs_config;
    if (ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(properties_),
                                                         fs_config)
            .ok() &&
        fs_config.storage_type == "remote") {
      api::SetValue(properties_, "extfs.default.storage_type", "remote");
      api::SetValue(properties_, "extfs.default.cloud_provider", fs_config.cloud_provider.c_str());
      api::SetValue(properties_, "extfs.default.address", fs_config.address.c_str());
      api::SetValue(properties_, "extfs.default.bucket_name", fs_config.bucket_name.c_str());
      api::SetValue(properties_, "extfs.default.region", fs_config.region.c_str());
      api::SetValue(properties_, "extfs.default.access_key_id", fs_config.access_key_id.c_str());
      api::SetValue(properties_, "extfs.default.access_key_value", fs_config.access_key_value.c_str());
      if (fs_config.use_ssl) {
        api::SetValue(properties_, "extfs.default.use_ssl", "true");
      }
      if (fs_config.use_iam) {
        api::SetValue(properties_, "extfs.default.use_iam", "true");
      }
    }

    base_path_ = GetTestBasePath("format-reader-test");
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));

    // Create a simple test schema with field IDs required by packed writer
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema());

    // Create test data
    ASSERT_AND_ASSIGN(test_batch_, CreateTestData(schema_));
  }

  void TearDown() override {
    // Clean up test directory
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
  }

  protected:
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::string base_path_;
  std::shared_ptr<arrow::RecordBatch> test_batch_;
  milvus_storage::api::Properties properties_;
};

TEST_P(FormatReaderTest, ChunkInfoIncludesStatisticsForManifestRange) {
  const auto format = GetParam();
  if (format == LOON_FORMAT_LANCE_TABLE && IsCloudEnv()) {
    GTEST_SKIP() << "Lance writes in this fixture require a local filesystem.";
  }
  const auto schema = arrow::schema({schema_->GetFieldByName("id"),
                                     schema_->GetFieldByName("value")->WithType(arrow::int64())->WithNullable(true),
                                     schema_->GetFieldByName("name")});
  arrow::Int64Builder values;
  ASSERT_STATUS_OK(values.Append(100));
  ASSERT_STATUS_OK(values.AppendNull());
  ASSERT_STATUS_OK(values.AppendValues({2, 3, -50}));
  ASSERT_AND_ASSIGN(auto value_array, values.Finish());
  const std::string prefix(96, 'a');
  const std::vector<std::string> names{prefix + "z", prefix + "b", prefix + "c", prefix + "d", prefix + "a"};
  arrow::StringBuilder name_builder;
  ASSERT_STATUS_OK(name_builder.AppendValues(names));
  ASSERT_AND_ASSIGN(auto name_array, name_builder.Finish());
  const auto batch =
      arrow::RecordBatch::Make(schema, 5, {test_batch_->GetColumnByName("id")->Slice(0, 5), value_array, name_array});

  const auto properties = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(api::SetValue(*properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
  auto writer = Writer::create(base_path_, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 1);
  ASSERT_EQ(groups->front()->files.size(), 1);

  const auto projection =
      std::make_shared<std::vector<std::string>>(std::initializer_list<std::string>{"value", "name"});
  const auto reader = Reader::create(groups, schema, projection, properties);
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_reader(0));
  ASSERT_EQ(chunks->total_number_of_chunks(), 1);
  ASSERT_AND_ASSIGN(auto full_info, chunks->get_chunk_info(0));
  EXPECT_TRUE(chunks->get_chunk_info(-1).status().IsInvalid());
  EXPECT_TRUE(chunks->get_chunk_info(1).status().IsInvalid());
  EXPECT_EQ(full_info.row_offset_in_file, 0);
  EXPECT_EQ(full_info.number_of_rows, 5);
  EXPECT_EQ(full_info.global_row_end, 5);
  if (format == LOON_FORMAT_LANCE_TABLE) {
    EXPECT_EQ(full_info.column_statistics, nullptr);
  } else {
    ASSERT_NE(full_info.column_statistics, nullptr);
    EXPECT_EQ(full_info.column_statistics->size(), 3);
    EXPECT_TRUE(full_info.column_statistics->contains("id"));
    const auto& full = full_info.column_statistics->at("value");
    ASSERT_NE(full.min, nullptr);
    ASSERT_NE(full.max, nullptr);
    EXPECT_TRUE(full.min->Equals(arrow::Int64Scalar(-50)));
    EXPECT_TRUE(full.max->Equals(arrow::Int64Scalar(100)));
    EXPECT_EQ(full.null_count, 1);
    EXPECT_EQ(full.bloom_filter, nullptr);
  }

  auto sliced_group = std::make_shared<api::ColumnGroup>(*groups->front());
  sliced_group->files.front().start_index = 1;
  sliced_group->files.front().end_index = 4;
  const auto sliced_groups = std::make_shared<ColumnGroups>();
  sliced_groups->push_back(std::move(sliced_group));
  const auto sliced_reader = Reader::create(sliced_groups, schema, projection, properties);
  ASSERT_AND_ASSIGN(auto sliced_chunks, sliced_reader->get_chunk_reader_async(0).get());
  ASSERT_EQ(sliced_chunks->total_number_of_chunks(), 1);
  ASSERT_AND_ASSIGN(auto sliced_info, sliced_chunks->get_chunk_info(0));
  EXPECT_EQ(sliced_info.row_offset_in_file, 1);
  EXPECT_EQ(sliced_info.row_offset_in_row_group, 1);
  EXPECT_EQ(sliced_info.number_of_rows, 3);
  EXPECT_EQ(sliced_info.global_row_end, 3);
  if (format == LOON_FORMAT_LANCE_TABLE) {
    EXPECT_EQ(sliced_info.column_statistics, nullptr);
  } else {
    ASSERT_NE(sliced_info.column_statistics, nullptr);
    const auto& sliced = sliced_info.column_statistics->at("value");
    ASSERT_NE(sliced.min, nullptr);
    ASSERT_NE(sliced.max, nullptr);
    EXPECT_TRUE(sliced.min->Equals(arrow::Int64Scalar(-50)));
    EXPECT_TRUE(sliced.max->Equals(arrow::Int64Scalar(100)));
    EXPECT_EQ(sliced.null_count, std::nullopt);

    const auto& string_bounds = sliced_info.column_statistics->at("name");
    EXPECT_EQ(string_bounds.null_count, 0);
    const auto* lower = dynamic_cast<const arrow::BaseBinaryScalar*>(string_bounds.min.get());
    const auto* upper = dynamic_cast<const arrow::BaseBinaryScalar*>(string_bounds.max.get());
    ASSERT_NE(lower, nullptr);
    ASSERT_NE(upper, nullptr);
    EXPECT_LE(lower->view(), std::string_view(names[1]));
    EXPECT_GE(upper->view(), std::string_view(names[3]));
    if (format == LOON_FORMAT_VORTEX) {
      // The persisted bounds for this long common prefix are looser than even the full row group.
      EXPECT_LT(lower->view(), std::string_view(names.back()));
      EXPECT_GT(upper->view(), std::string_view(names.front()));
    }
  }

  const auto disabled_reader =
      Reader::create(sliced_groups, schema, projection, std::make_shared<const api::Properties>(properties_));
  ASSERT_AND_ASSIGN(auto disabled_chunks, disabled_reader->get_chunk_reader_async(0).get());
  ASSERT_EQ(disabled_chunks->total_number_of_chunks(), 1);
  ASSERT_AND_ASSIGN(auto disabled_info, disabled_chunks->get_chunk_info(0));
  EXPECT_EQ(disabled_info.global_row_end, 3);
  EXPECT_EQ(disabled_info.column_statistics, nullptr);
}

TEST_P(FormatReaderTest, EstimatedMemorySizesAreReasonable) {
  const auto format = GetParam();
  api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "4096");

  ASSERT_AND_ASSIGN(auto estimated_batch, CreateTestData(schema_, 0, false, 10000));

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(estimated_batch));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  ASSERT_EQ(column_groups->size(), 1);
  ASSERT_EQ(column_groups->front()->files.size(), 1);

  ASSERT_AND_ASSIGN(auto format_reader,
                    FormatReader::create(schema_, format, column_groups->front()->files.front(),
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto row_group_infos, format_reader->get_chunk_metadatas());
  ASSERT_FALSE(row_group_infos.empty());

  uint64_t estimated_total_size = 0;
  uint64_t actual_total_size = 0;
  std::vector<uint64_t> estimated_column_sizes(schema_->num_fields(), 0);
  std::vector<uint64_t> actual_column_sizes(schema_->num_fields(), 0);
  for (size_t chunk_idx = 0; chunk_idx < row_group_infos.size(); ++chunk_idx) {
    const auto& row_group_info = row_group_infos[chunk_idx];
    ASSERT_AND_ASSIGN(auto row_group_memory_sizes, format_reader->get_rg_column_memsz(chunk_idx));
    ASSERT_EQ(row_group_memory_sizes.size(), static_cast<size_t>(schema_->num_fields()));
    EXPECT_EQ(std::accumulate(row_group_memory_sizes.begin(), row_group_memory_sizes.end(), uint64_t{0}),
              row_group_info.memory_size);

    ASSERT_AND_ASSIGN(auto chunk, format_reader->get_chunk(chunk_idx));
    ASSERT_EQ(chunk->num_columns(), schema_->num_fields());
    estimated_total_size += row_group_info.memory_size;
    actual_total_size += GetRecordBatchMemorySize(chunk);
    for (int column_idx = 0; column_idx < schema_->num_fields(); ++column_idx) {
      estimated_column_sizes[column_idx] += row_group_memory_sizes[column_idx];
      actual_column_sizes[column_idx] += GetArrowArrayMemorySize(chunk->column(column_idx));
    }
  }

  auto expect_reasonable_estimate = [](uint64_t estimated, uint64_t actual) {
    ASSERT_GT(actual, 0);
    const auto ratio = static_cast<double>(estimated) / static_cast<double>(actual);
    EXPECT_GE(ratio, 0.5) << "estimated=" << estimated << ", actual=" << actual;
    EXPECT_LE(ratio, 2.0) << "estimated=" << estimated << ", actual=" << actual;
  };

  expect_reasonable_estimate(estimated_total_size, actual_total_size);
  for (int column_idx = 0; column_idx < schema_->num_fields(); ++column_idx) {
    SCOPED_TRACE(schema_->field(column_idx)->name());
    expect_reasonable_estimate(estimated_column_sizes[column_idx], actual_column_sizes[column_idx]);
  }
}

TEST_P(FormatReaderTest, MultiFileColumnEstimatesFollowFieldNames) {
  const auto format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto ordered_schema = arrow::schema({schema_->GetFieldByName("id"), schema_->GetFieldByName("name")});
  auto ordered_batch =
      arrow::RecordBatch::Make(ordered_schema, test_batch_->num_rows(),
                               {test_batch_->GetColumnByName("id"), test_batch_->GetColumnByName("name")});
  auto reordered_schema = arrow::schema({schema_->GetFieldByName("name"), schema_->GetFieldByName("id")});
  auto reordered_batch =
      arrow::RecordBatch::Make(reordered_schema, test_batch_->num_rows(),
                               {test_batch_->GetColumnByName("name"), test_batch_->GetColumnByName("id")});
  auto id_only_schema = arrow::schema({schema_->GetFieldByName("id")});
  auto id_only_batch =
      arrow::RecordBatch::Make(id_only_schema, test_batch_->num_rows(), {test_batch_->GetColumnByName("id")});
  auto extra_column_schema =
      arrow::schema({schema_->GetFieldByName("id"), schema_->GetFieldByName("name"), schema_->GetFieldByName("value")});
  auto extra_column_batch =
      arrow::RecordBatch::Make(extra_column_schema, test_batch_->num_rows(),
                               {test_batch_->GetColumnByName("id"), test_batch_->GetColumnByName("name"),
                                test_batch_->GetColumnByName("value")});

  ASSERT_AND_ASSIGN(auto ordered_policy, CreateSinglePolicy(format, ordered_schema));
  auto ordered_writer = Writer::create(base_path_ + "/ordered", ordered_schema, std::move(ordered_policy),
                                       std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(ordered_writer, nullptr);
  ASSERT_OK(ordered_writer->write(ordered_batch));
  ASSERT_AND_ASSIGN(auto ordered_groups, ordered_writer->close());
  ASSERT_EQ(ordered_groups->size(), 1);
  ASSERT_EQ(ordered_groups->front()->files.size(), 1);

  ASSERT_AND_ASSIGN(auto reordered_policy, CreateSinglePolicy(format, reordered_schema));
  auto reordered_writer = Writer::create(base_path_ + "/reordered", reordered_schema, std::move(reordered_policy),
                                         std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reordered_writer, nullptr);
  ASSERT_OK(reordered_writer->write(reordered_batch));
  ASSERT_AND_ASSIGN(auto reordered_groups, reordered_writer->close());
  ASSERT_EQ(reordered_groups->size(), 1);
  ASSERT_EQ(reordered_groups->front()->files.size(), 1);

  ASSERT_AND_ASSIGN(auto id_only_policy, CreateSinglePolicy(format, id_only_schema));
  auto id_only_writer = Writer::create(base_path_ + "/id-only", id_only_schema, std::move(id_only_policy),
                                       std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(id_only_writer, nullptr);
  ASSERT_OK(id_only_writer->write(id_only_batch));
  ASSERT_AND_ASSIGN(auto id_only_groups, id_only_writer->close());
  ASSERT_EQ(id_only_groups->size(), 1);
  ASSERT_EQ(id_only_groups->front()->files.size(), 1);

  ASSERT_AND_ASSIGN(auto extra_column_policy, CreateSinglePolicy(format, extra_column_schema));
  auto extra_column_writer =
      Writer::create(base_path_ + "/extra-column", extra_column_schema, std::move(extra_column_policy),
                     std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(extra_column_writer, nullptr);
  ASSERT_OK(extra_column_writer->write(extra_column_batch));
  ASSERT_AND_ASSIGN(auto extra_column_groups, extra_column_writer->close());
  ASSERT_EQ(extra_column_groups->size(), 1);
  ASSERT_EQ(extra_column_groups->front()->files.size(), 1);

  ASSERT_AND_ASSIGN(auto ordered_format_reader,
                    FormatReader::create(ordered_schema, format, ordered_groups->front()->files.front(),
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto ordered_row_groups, ordered_format_reader->get_chunk_metadatas());
  ASSERT_AND_ASSIGN(auto reordered_format_reader,
                    FormatReader::create(reordered_schema, format, reordered_groups->front()->files.front(),
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto reordered_row_groups, reordered_format_reader->get_chunk_metadatas());
  ASSERT_AND_ASSIGN(auto id_only_format_reader,
                    FormatReader::create(id_only_schema, format, id_only_groups->front()->files.front(),
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto id_only_row_groups, id_only_format_reader->get_chunk_metadatas());
  ASSERT_AND_ASSIGN(auto extra_column_format_reader,
                    FormatReader::create(extra_column_schema, format, extra_column_groups->front()->files.front(),
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto extra_column_row_groups, extra_column_format_reader->get_chunk_metadatas());

  std::vector<uint64_t> expected_id_sizes;
  std::vector<uint64_t> expected_name_sizes;
  std::vector<uint64_t> expected_chunk_sizes;
  for (size_t row_group_index = 0; row_group_index < ordered_row_groups.size(); ++row_group_index) {
    ASSERT_AND_ASSIGN(auto memory_sizes, ordered_format_reader->get_rg_column_memsz(row_group_index));
    ASSERT_EQ(memory_sizes.size(), 2);
    expected_id_sizes.emplace_back(memory_sizes[0]);
    expected_name_sizes.emplace_back(memory_sizes[1]);
    expected_chunk_sizes.emplace_back(ordered_row_groups[row_group_index].memory_size);
  }
  for (size_t row_group_index = 0; row_group_index < reordered_row_groups.size(); ++row_group_index) {
    ASSERT_AND_ASSIGN(auto memory_sizes, reordered_format_reader->get_rg_column_memsz(row_group_index));
    ASSERT_EQ(memory_sizes.size(), 2);
    expected_name_sizes.emplace_back(memory_sizes[0]);
    expected_id_sizes.emplace_back(memory_sizes[1]);
    expected_chunk_sizes.emplace_back(reordered_row_groups[row_group_index].memory_size);
    if (row_group_index == 0) {
      EXPECT_NE(memory_sizes[0], memory_sizes[1]);
    }
  }
  for (size_t row_group_index = 0; row_group_index < id_only_row_groups.size(); ++row_group_index) {
    ASSERT_AND_ASSIGN(auto memory_sizes, id_only_format_reader->get_rg_column_memsz(row_group_index));
    ASSERT_EQ(memory_sizes.size(), 1);
    expected_id_sizes.emplace_back(memory_sizes[0]);
    expected_name_sizes.emplace_back(0);
    expected_chunk_sizes.emplace_back(id_only_row_groups[row_group_index].memory_size);
  }
  for (size_t row_group_index = 0; row_group_index < extra_column_row_groups.size(); ++row_group_index) {
    ASSERT_AND_ASSIGN(auto memory_sizes, extra_column_format_reader->get_rg_column_memsz(row_group_index));
    ASSERT_EQ(memory_sizes.size(), 3);
    expected_id_sizes.emplace_back(memory_sizes[0]);
    expected_name_sizes.emplace_back(memory_sizes[1]);
    expected_chunk_sizes.emplace_back(extra_column_row_groups[row_group_index].memory_size);
    EXPECT_GT(memory_sizes[2], 0);
    EXPECT_LT(memory_sizes[0] + memory_sizes[1], extra_column_row_groups[row_group_index].memory_size);
  }

  auto combined_group = std::make_shared<api::ColumnGroup>(*ordered_groups->front());
  combined_group->files.insert(combined_group->files.end(), reordered_groups->front()->files.begin(),
                               reordered_groups->front()->files.end());
  combined_group->files.insert(combined_group->files.end(), id_only_groups->front()->files.begin(),
                               id_only_groups->front()->files.end());
  combined_group->files.insert(combined_group->files.end(), extra_column_groups->front()->files.begin(),
                               extra_column_groups->front()->files.end());
  auto combined_groups = std::make_shared<api::ColumnGroups>();
  combined_groups->emplace_back(std::move(combined_group));
  auto id_projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id"});

  for (const bool cache_enabled : {false, true}) {
    SCOPED_TRACE(cache_enabled ? "metadata cache enabled" : "metadata cache disabled");
    auto read_properties = properties_;
    api::SetValue(read_properties, PROPERTY_READER_METADATA_CACHE_ENABLE, cache_enabled ? "true" : "false");
    auto reader = api::Reader::create(combined_groups, ordered_schema, nullptr,
                                      std::make_shared<const api::Properties>(read_properties));
    ASSERT_NE(reader, nullptr);
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0, id_projection));

    ASSERT_AND_ASSIGN(auto all_sizes, chunk_reader->get_chunk_column_estimated_size());
    ASSERT_EQ(all_sizes.size(), 2);
    EXPECT_EQ(all_sizes[0], expected_id_sizes);
    EXPECT_EQ(all_sizes[1], expected_name_sizes);

    ASSERT_AND_ASSIGN(auto chunk_sizes, chunk_reader->get_chunk_estimated_size());
    EXPECT_EQ(chunk_sizes, expected_chunk_sizes);
  }
}

TEST_P(FormatReaderTest, MissingPhysicalColumnEstimateIsZero) {
  const auto format = GetParam();
  if (format != LOON_FORMAT_LANCE_TABLE) {
    GTEST_SKIP() << "Test Lance schema evolution only.";
  }
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "1000");

  auto id_field = schema_->GetFieldByName("id");
  auto name_field = schema_->GetFieldByName("name")->WithNullable(true);
  auto original_schema = arrow::schema({id_field});
  auto evolved_schema = arrow::schema({id_field, name_field});
  auto original_batch =
      arrow::RecordBatch::Make(original_schema, test_batch_->num_rows(), {test_batch_->GetColumnByName("id")});
  auto evolved_batch =
      arrow::RecordBatch::Make(evolved_schema, test_batch_->num_rows(),
                               {test_batch_->GetColumnByName("id"), test_batch_->GetColumnByName("name")});

  const auto lance_path = base_path_ + "/missing-physical-column";
  lance::LanceTableWriter initial_writer(lance_path, evolved_schema,
                                         std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(initial_writer.Write(evolved_batch));
  ASSERT_AND_ASSIGN(auto initial_file, initial_writer.Close());

  // The appended fragment omits the nullable logical column. Lance fills it
  // with nulls when reading through the evolved schema.
  lance::LanceTableWriter append_writer(lance_path, original_schema,
                                        std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(append_writer.Write(original_batch));
  ASSERT_AND_ASSIGN(auto appended_file, append_writer.Close());

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id", "name"};
  column_group->format = format;
  column_group->files = {initial_file, appended_file};
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->emplace_back(std::move(column_group));

  for (const bool cache_enabled : {false, true}) {
    SCOPED_TRACE(cache_enabled ? "metadata cache enabled" : "metadata cache disabled");
    auto read_properties = properties_;
    api::SetValue(read_properties, PROPERTY_READER_METADATA_CACHE_ENABLE, cache_enabled ? "true" : "false");
    auto reader = api::Reader::create(column_groups, evolved_schema, nullptr,
                                      std::make_shared<const api::Properties>(read_properties));
    ASSERT_NE(reader, nullptr);
    ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
    ASSERT_EQ(chunk_reader->total_number_of_chunks(), 2);

    ASSERT_AND_ASSIGN(auto column_sizes, chunk_reader->get_chunk_column_estimated_size());
    ASSERT_EQ(column_sizes.size(), 2);
    const auto& name_sizes = column_sizes[1];
    ASSERT_EQ(name_sizes.size(), 2);
    EXPECT_GT(name_sizes[0], 0);
    EXPECT_EQ(name_sizes[1], 0);

    ASSERT_AND_ASSIGN(auto appended_chunk, chunk_reader->get_chunk(1));
    ASSERT_EQ(appended_chunk->num_columns(), 2);
    ASSERT_NE(appended_chunk->GetColumnByName("name"), nullptr);
    EXPECT_EQ(appended_chunk->GetColumnByName("name")->null_count(), appended_chunk->num_rows());
  }
}

TEST_P(FormatReaderTest, ReadParquetWithoutMeta) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  // using arrow origin writer to write a parquet file
  auto parquet_writer_props = ::parquet::WriterProperties::Builder()
                                  .compression(::parquet::Compression::ZSTD)
                                  ->enable_dictionary()
                                  ->enable_statistics()
                                  ->build();

  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(base_path_ + "/test.parquet"));

  ASSERT_AND_ASSIGN(auto parquet_writer, ::parquet::arrow::FileWriter::Open(*schema_, arrow::default_memory_pool(),
                                                                            sink, parquet_writer_props));

  for (size_t i = 0; i < 10; i++) {
    ASSERT_STATUS_OK(parquet_writer->NewBufferedRowGroup());
    ASSERT_STATUS_OK(parquet_writer->WriteRecordBatch(*test_batch_));
  }

  ASSERT_STATUS_OK(parquet_writer->Close());
  ASSERT_STATUS_OK(sink->Close());

  ASSERT_AND_ASSIGN(
      auto format_reader,
      FormatReader::create(
          schema_, LOON_FORMAT_PARQUET,
          api::ColumnGroupFile{
              .path = base_path_ + "/test.parquet", .start_index = 0, .end_index = test_batch_->num_rows() * 10},
          std::make_shared<const api::Properties>(properties_), std::vector<std::string>{"id"}, nullptr));

  ASSERT_AND_ASSIGN(auto row_group_infos, format_reader->get_chunk_metadatas());
  ASSERT_EQ(row_group_infos.size(), 10);

  for (size_t i = 0; i < row_group_infos.size(); i++) {
    ASSERT_EQ(row_group_infos[i].start_offset, i * test_batch_->num_rows());
    ASSERT_EQ(row_group_infos[i].end_offset, (i + 1) * test_batch_->num_rows());
    ASSERT_GT(row_group_infos[i].memory_size, 0);
    ASSERT_AND_ASSIGN(auto memory_sizes, format_reader->get_rg_column_memsz(i));
    ASSERT_EQ(memory_sizes.size(), schema_->num_fields());
    ASSERT_EQ(std::accumulate(memory_sizes.begin(), memory_sizes.end(), uint64_t{0}), row_group_infos[i].memory_size);
    ASSERT_AND_ASSIGN(auto rb, format_reader->get_chunk(i));
    ASSERT_EQ(rb->num_rows(), test_batch_->num_rows());
  }

  std::vector<int> rg_indices_in_file(row_group_infos.size());
  std::iota(rg_indices_in_file.begin(), rg_indices_in_file.end(), 0);
  ASSERT_AND_ASSIGN(auto rbs, format_reader->get_chunks(rg_indices_in_file));

  size_t total_size = 0;
  for (const auto& rb : rbs) {
    total_size += rb->num_rows();
  }
  ASSERT_EQ(total_size, test_batch_->num_rows() * 10);
}

// milvus-io/milvus#55917: the private row-group metadata in the footer drives chunk
// planning. If its row counts disagree with the real Parquet row groups, open must
// fail instead of letting reads index past the decoded record batches (overstated)
// or silently return wrong rows (understated).
TEST_P(FormatReaderTest, ParquetOpenRejectsMismatchedRowGroupMetadataRowCounts) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  constexpr size_t kNumRowGroups = 2;
  constexpr size_t kForgedMemorySize = 1024;
  const int64_t rows_per_group = test_batch_->num_rows();
  ASSERT_GT(rows_per_group, 1);

  // Writes kNumRowGroups real row groups of rows_per_group rows each, but records
  // `claimed_rows[i]` in the private row-group metadata.
  auto write_file = [&](const std::string& path, const std::vector<int64_t>& claimed_rows) {
    RowGroupMetadataVector groups;
    int64_t offset = 0;
    for (int64_t rows : claimed_rows) {
      groups.Add(RowGroupMetadata(kForgedMemorySize, rows, offset));
      offset += rows;
    }
    auto kv = schema_->metadata() ? schema_->metadata()->Copy() : std::make_shared<arrow::KeyValueMetadata>();
    kv->Append(ROW_GROUP_META_KEY, groups.Serialize());
    auto schema = schema_->WithMetadata(kv);

    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
    // store_schema() is required: without it Arrow drops the schema key-value
    // metadata, so ROW_GROUP_META_KEY would never reach the file.
    ASSERT_AND_ASSIGN(auto writer,
                      ::parquet::arrow::FileWriter::Open(
                          *schema, arrow::default_memory_pool(), sink, ::parquet::default_writer_properties(),
                          ::parquet::ArrowWriterProperties::Builder().store_schema()->build()));
    for (size_t i = 0; i < kNumRowGroups; ++i) {
      ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
      ASSERT_STATUS_OK(writer->WriteRecordBatch(*test_batch_));
    }
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  };

  auto open_reader = [&](const std::string& path) {
    auto reader = std::make_shared<parquet::ParquetFormatReader>(
        fs_, path, std::make_shared<const api::Properties>(properties_), std::vector<std::string>{"id"}, nullptr);
    return reader->open();
  };

  // Control: honest metadata opens, and the reader really uses the private
  // metadata (the forged memory size proves the key reached the file; otherwise
  // the reader would silently fall back to Parquet's own counts and every case
  // below would pass or fail for the wrong reason).
  {
    const auto path = base_path_ + "/honest_row_counts.parquet";
    write_file(path, {rows_per_group, rows_per_group});
    auto reader = std::make_shared<parquet::ParquetFormatReader>(
        fs_, path, std::make_shared<const api::Properties>(properties_), std::vector<std::string>{"id"}, nullptr);
    ASSERT_STATUS_OK(reader->open());
    ASSERT_AND_ASSIGN(auto row_group_infos, reader->get_chunk_metadatas());
    ASSERT_EQ(row_group_infos.size(), kNumRowGroups);
    for (const auto& info : row_group_infos) {
      EXPECT_EQ(info.memory_size, kForgedMemorySize);
    }
  }

  // Overstated: footer claims more rows than exist (the reported crash).
  {
    const auto path = base_path_ + "/overstated_row_counts.parquet";
    write_file(path, {rows_per_group, rows_per_group * 1000});
    auto status = open_reader(path);
    ASSERT_TRUE(status.IsInvalid()) << status.ToString();
    EXPECT_NE(status.message().find("row count does not match"), std::string::npos) << status.ToString();
  }

  // Understated: footer claims fewer rows than exist (silent wrong/missing rows).
  {
    const auto path = base_path_ + "/understated_row_counts.parquet";
    write_file(path, {rows_per_group / 2, rows_per_group / 2});
    auto status = open_reader(path);
    ASSERT_TRUE(status.IsInvalid()) << status.ToString();
    EXPECT_NE(status.message().find("row count does not match"), std::string::npos) << status.ToString();
  }
}

TEST_P(FormatReaderTest, ParquetOpenRejectsOverflowingFooterLength) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/overflowing_footer_length.parquet";
  std::string malformed_file = "PAR1";
  malformed_file.append(sizeof(uint32_t), static_cast<char>(0xFF));
  malformed_file.append("PAR1");
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(file_path));
  ASSERT_STATUS_OK(sink->Write(malformed_file.data(), malformed_file.size()));
  ASSERT_STATUS_OK(sink->Close());

  auto reader = std::make_shared<parquet::ParquetFormatReader>(
      fs_, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, nullptr, malformed_file.size(),
      /*footer_size=*/8);
  EXPECT_FALSE(reader->open().ok());
}

TEST_P(FormatReaderTest, ParquetFooterFastPathUsesCrtReadAtAsyncInto) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/footer_async.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);

  parquet::ParquetFormatReader reader(counting_fs, file_path, std::make_shared<const api::Properties>(properties_),
                                      /*needed_columns=*/{}, nullptr, file.Get<uint64_t>(api::kPropertyFileSize),
                                      file.Get<uint64_t>(api::kPropertyFooterSize));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_EQ(stats->open_path_count.load(std::memory_order_relaxed), 0);
  ASSERT_EQ(stats->open_info_count.load(std::memory_order_relaxed), 1);
  ASSERT_GT(stats->async_read_into_count.load(std::memory_order_relaxed), 0);

  ASSERT_AND_ASSIGN(auto batch, reader.get_chunk(0));
  ASSERT_EQ(batch->num_rows(), test_batch_->num_rows());

  // The synchronous hint is best-effort. Async open must propagate the I/O error.
  stats->read_at_async_into = [](auto, int64_t, int64_t, uint8_t*) -> arrow::Future<int64_t> {
    return arrow::Status::IOError("footer prefetch failed");
  };
  auto retry = std::make_shared<parquet::ParquetFormatReader>(
      counting_fs, file_path, std::make_shared<const api::Properties>(properties_), std::vector<std::string>{}, nullptr,
      file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
  CountingExecutor executor;
  const auto status = retry->open_async().via(&executor).get();
  EXPECT_TRUE(status.IsIOError()) << status;
  EXPECT_NE(status.message().find("footer prefetch failed"), std::string::npos);
  ASSERT_STATUS_OK(retry->open());
}

TEST_P(FormatReaderTest, RustParquetReaderSyncAsyncRangeTakeProjectionAndClone) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto nested_schema = arrow::schema({
      arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"1"})),
      arrow::field(
          "user",
          arrow::struct_({arrow::field("age", arrow::int32(), true), arrow::field("name", arrow::utf8(), true)}), true,
          arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"2"})),
      arrow::field("score", arrow::float64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"3"})),
  });

  constexpr int64_t kRows = 200;
  arrow::Int64Builder id_b;
  arrow::Int32Builder age_b;
  arrow::StringBuilder name_b;
  arrow::DoubleBuilder score_b;
  const std::string name_pad(10240, 'x');
  for (int64_t i = 0; i < kRows; ++i) {
    ASSERT_STATUS_OK(id_b.Append(i));
    ASSERT_STATUS_OK(age_b.Append(static_cast<int32_t>(20 + (i % 50))));
    if (i % 7 == 0) {
      ASSERT_STATUS_OK(name_b.AppendNull());
    } else {
      ASSERT_STATUS_OK(name_b.Append("user_" + std::to_string(i) + "_" + name_pad));
    }
    ASSERT_STATUS_OK(score_b.Append(static_cast<double>(i) * 1.5));
  }
  ASSERT_AND_ASSIGN(auto id_arr, id_b.Finish());
  ASSERT_AND_ASSIGN(auto age_arr, age_b.Finish());
  ASSERT_AND_ASSIGN(auto name_arr, name_b.Finish());
  ASSERT_AND_ASSIGN(auto score_arr, score_b.Finish());
  ASSERT_AND_ASSIGN(auto user_arr,
                    arrow::StructArray::Make({age_arr, name_arr}, nested_schema->field(1)->type()->fields()));
  auto full_batch = arrow::RecordBatch::Make(nested_schema, kRows, {id_arr, user_arr, score_arr});

  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);

  for (const std::string writer_backend : {"cpp", "rust"}) {
    SCOPED_TRACE("writer=" + writer_backend);
    auto write_props = std::make_shared<api::Properties>(*rust_props);
    ASSERT_EQ(SetValue(*write_props, PROPERTY_WRITER_PARQUET_BACKEND, writer_backend.c_str()), std::nullopt);
    const auto path = base_path_ + "/rust_reader_from_" + writer_backend + ".parquet";
    ASSERT_AND_ASSIGN(auto parquet_fmt, Format::get(LOON_FORMAT_PARQUET));
    ASSERT_AND_ASSIGN(auto writer, parquet_fmt->create_writer(fs_, nested_schema, path, "", write_props));
    if (writer_backend == "cpp") {
      ASSERT_NE(dynamic_cast<parquet::ParquetFileWriter*>(writer.get()), nullptr);
    } else {
      ASSERT_NE(dynamic_cast<parquet::ParquetRustFileWriter*>(writer.get()), nullptr);
    }
    ASSERT_STATUS_OK(writer->Write(full_batch->Slice(0, 100)));
    ASSERT_STATUS_OK(writer->Flush());
    ASSERT_STATUS_OK(writer->Write(full_batch->Slice(100, 100)));
    ASSERT_STATUS_OK(writer->Flush());
    ASSERT_AND_ASSIGN(auto file, writer->Close());

    // Reverse + nested projection: ["score", "user", "id"]
    const std::vector<std::string> proj{"score", "user", "id"};
    ASSERT_AND_ASSIGN(auto cpp_reader,
                      FormatReader::create(nested_schema, LOON_FORMAT_PARQUET, file, cpp_props, proj, nullptr));
    ASSERT_AND_ASSIGN(auto rust_reader,
                      FormatReader::create(nested_schema, LOON_FORMAT_PARQUET, file, rust_props, proj, nullptr));

    ASSERT_NE(dynamic_cast<parquet::ParquetFormatReader*>(cpp_reader.get()), nullptr);
    ASSERT_NE(dynamic_cast<parquet::ParquetRustFormatReader*>(rust_reader.get()), nullptr);

    // Schema metadata (PARQUET:field_id), row group infos, and column memory estimates must match C++.
    ASSERT_NE(rust_reader->get_schema(), nullptr);
    for (int i = 0; i < nested_schema->num_fields(); ++i) {
      ASSERT_NE(rust_reader->get_schema()->field(i)->metadata(), nullptr);
      ASSERT_AND_ASSIGN(auto fid, rust_reader->get_schema()->field(i)->metadata()->Get(ARROW_FIELD_ID_KEY));
      EXPECT_EQ(fid, std::to_string(i + 1));
    }
    ASSERT_AND_ASSIGN(auto cpp_rgs, cpp_reader->get_chunk_metadatas());
    ASSERT_AND_ASSIGN(auto rust_rgs, rust_reader->get_chunk_metadatas());
    ASSERT_GE(rust_rgs.size(), 2u);
    ASSERT_EQ(rust_rgs.size(), cpp_rgs.size());
    for (size_t i = 0; i < cpp_rgs.size(); ++i) {
      EXPECT_EQ(rust_rgs[i].start_offset, cpp_rgs[i].start_offset);
      EXPECT_EQ(rust_rgs[i].end_offset, cpp_rgs[i].end_offset);
      EXPECT_EQ(rust_rgs[i].memory_size, cpp_rgs[i].memory_size);
      EXPECT_EQ(rust_rgs[i].read_size, cpp_rgs[i].read_size);
      ASSERT_AND_ASSIGN(auto cpp_memsz, cpp_reader->get_rg_column_memsz(static_cast<int64_t>(i)));
      ASSERT_AND_ASSIGN(auto rust_memsz, rust_reader->get_rg_column_memsz(static_cast<int64_t>(i)));
      EXPECT_EQ(rust_memsz, cpp_memsz);
    }

    // get_chunk / get_chunks / take / read_with_range match C++ exactly.
    ASSERT_AND_ASSIGN(auto cpp_c0, cpp_reader->get_chunk(0));
    ASSERT_AND_ASSIGN(auto rust_c0, rust_reader->get_chunk(0));
    EXPECT_TRUE(rust_c0->Equals(*cpp_c0));

    ASSERT_AND_ASSIGN(auto cpp_chunks, cpp_reader->get_chunks({0, 1}));
    ASSERT_AND_ASSIGN(auto rust_chunks, rust_reader->get_chunks({0, 1}));
    EXPECT_EQ(rust_chunks.size(), 2u);
    ASSERT_AND_ASSIGN(auto cpp_chunks_t, arrow::Table::FromRecordBatches(cpp_chunks));
    ASSERT_AND_ASSIGN(auto rust_chunks_t, arrow::Table::FromRecordBatches(rust_chunks));
    EXPECT_TRUE(rust_chunks_t->Equals(*cpp_chunks_t));

    const std::vector<int64_t> take_ids{0, 17, 99, 100, 150, 199};
    ASSERT_AND_ASSIGN(auto cpp_take, cpp_reader->take(take_ids));
    ASSERT_AND_ASSIGN(auto rust_take, rust_reader->take(take_ids));
    EXPECT_TRUE(rust_take->Equals(*cpp_take));

    ASSERT_AND_ASSIGN(auto cpp_range_r, cpp_reader->read_with_range(50, 160));
    ASSERT_AND_ASSIGN(auto rust_range_r, rust_reader->read_with_range(50, 160));
    ASSERT_AND_ASSIGN(auto cpp_range_t, cpp_range_r->ToTable());
    ASSERT_AND_ASSIGN(auto rust_range_t, rust_range_r->ToTable());
    EXPECT_TRUE(rust_range_t->Equals(*cpp_range_t));

    // Async open + async range + async take work with CountingExecutor AND InlineExecutor (Tokio model).
    auto async_reader = std::make_shared<parquet::ParquetRustFormatReader>(fs_, path, rust_props, proj, nullptr,
                                                                           /*file_size=*/0, /*footer_size=*/0);
    CountingExecutor counting_exec;
    ASSERT_STATUS_OK(async_reader->open_async().via(&counting_exec).get());
    EXPECT_GE(counting_exec.add_count(), 1);

    auto inline_exec = &folly::InlineExecutor::instance();
    ASSERT_AND_ASSIGN(auto async_range_r, async_reader->read_with_range_async(50, 160).via(inline_exec).get());
    ASSERT_AND_ASSIGN(auto async_range_t, async_range_r->ToTable());
    EXPECT_TRUE(async_range_t->Equals(*cpp_range_t));

    ASSERT_AND_ASSIGN(auto async_take_t, async_reader->take_async(take_ids).via(&counting_exec).get());
    EXPECT_TRUE(async_take_t->Equals(*cpp_take));

    for (const std::vector<int64_t>& invalid : std::vector<std::vector<int64_t>>{{1, 1}, {7, 2}, {-1}, {kRows}}) {
      EXPECT_TRUE(rust_reader->take(invalid).status().IsInvalid());
      EXPECT_TRUE(rust_reader->take_async(invalid).via(inline_exec).get().status().IsInvalid());
    }
    ASSERT_AND_ASSIGN(auto empty, rust_reader->take({}));
    ASSERT_AND_ASSIGN(auto empty_async, rust_reader->take_async({}).via(inline_exec).get());
    EXPECT_EQ(empty->num_rows(), 0);
    EXPECT_TRUE(empty->schema()->Equals(*rust_take->schema(), true));
    EXPECT_TRUE(empty_async->Equals(*empty, true));

    // clone_reader() works and shares metadata without breaking reads.
    ASSERT_AND_ASSIGN(auto cpp_c1, cpp_reader->get_chunk(1));
    ASSERT_AND_ASSIGN(auto cloned, rust_reader->clone_reader());
    ASSERT_AND_ASSIGN(auto cloned_c1, cloned->get_chunk(1));
    EXPECT_TRUE(cloned_c1->Equals(*cpp_c1));
  }

  // All supported codecs: C++ write -> Rust read and Rust write -> C++/Rust read
  // (brotli is checked against Arrow C++ build availability; Rust always supports brotli).
  auto codec_batch = full_batch->Slice(0, 16);
  const bool cpp_has_brotli = arrow::util::Codec::IsAvailable(arrow::Compression::BROTLI);
  for (const std::string codec : {"uncompressed", "snappy", "gzip", "lz4", "zstd", "brotli"}) {
    for (const std::string writer_backend : {"cpp", "rust"}) {
      if (codec == "brotli" && writer_backend == "cpp" && !cpp_has_brotli) {
        continue;
      }
      SCOPED_TRACE("codec=" + codec + "_writer=" + writer_backend);
      auto wprops = std::make_shared<api::Properties>(properties_);
      ASSERT_EQ(SetValue(*wprops, PROPERTY_WRITER_PARQUET_BACKEND, writer_backend.c_str()), std::nullopt);
      ASSERT_EQ(SetValue(*wprops, PROPERTY_WRITER_COMPRESSION, codec.c_str()), std::nullopt);
      if (codec == "uncompressed" || codec == "snappy" || codec == "lz4") {
        ASSERT_EQ(SetValue(*wprops, PROPERTY_WRITER_COMPRESSION_LEVEL, "-1"), std::nullopt);
      }
      const auto path = base_path_ + "/codec_" + codec + "_" + writer_backend + ".parquet";
      ASSERT_AND_ASSIGN(auto parquet_fmt, Format::get(LOON_FORMAT_PARQUET));
      ASSERT_AND_ASSIGN(auto writer, parquet_fmt->create_writer(fs_, nested_schema, path, "", wprops));
      ASSERT_STATUS_OK(writer->Write(codec_batch));
      ASSERT_AND_ASSIGN(auto file, writer->Close());

      for (const auto& rprops : {cpp_props, rust_props}) {
        if (codec == "brotli" && rprops == cpp_props && !cpp_has_brotli) {
          continue;
        }
        ASSERT_AND_ASSIGN(auto reader,
                          FormatReader::create(nested_schema, LOON_FORMAT_PARQUET, file, rprops, {}, nullptr));
        ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
        EXPECT_TRUE(chunk->Equals(*codec_batch));
      }
    }
  }

  // Empty 0-row Parquet file + missing file async error propagation.
  const auto empty_path = base_path_ + "/rust_empty.parquet";
  ASSERT_AND_ASSIGN(auto empty_writer,
                    parquet::ParquetRustFileWriter::Make(fs_, nested_schema, empty_path, rust_props));
  ASSERT_AND_ASSIGN(auto empty_file, empty_writer->Close());
  ASSERT_AND_ASSIGN(auto empty_reader,
                    FormatReader::create(nested_schema, LOON_FORMAT_PARQUET, empty_file, rust_props, {}, nullptr));
  ASSERT_AND_ASSIGN(auto empty_rgs, empty_reader->get_chunk_metadatas());
  EXPECT_TRUE(empty_rgs.empty());
  EXPECT_EQ(empty_reader->get_schema()->num_fields(), nested_schema->num_fields());

  // Arrow C++ writes a physical zero-row group for an empty table. Its column chunks can have zero bytes.
  const auto zero_group_path = base_path_ + "/zero_row_group.parquet";
  ASSERT_AND_ASSIGN(auto empty_table, arrow::Table::MakeEmpty(nested_schema));
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(zero_group_path));
  const auto props = ::parquet::WriterProperties::Builder().disable_dictionary()->build();
  ASSERT_STATUS_OK(::parquet::arrow::WriteTable(*empty_table, arrow::default_memory_pool(), sink, 1, props));
  ASSERT_STATUS_OK(sink->Close());
  const api::ColumnGroupFile zero_group_file{zero_group_path, 0, 0};
  ASSERT_AND_ASSIGN(auto zero_group_reader,
                    FormatReader::create(nested_schema, LOON_FORMAT_PARQUET, zero_group_file, rust_props, {}, nullptr));
  ASSERT_AND_ASSIGN(auto zero_groups, zero_group_reader->get_chunk_metadatas());
  ASSERT_EQ(zero_groups.size(), 1);
  EXPECT_EQ(zero_groups[0].read_size, 0);

  auto missing_reader = std::make_shared<parquet::ParquetRustFormatReader>(
      fs_, base_path_ + "/does_not_exist.parquet", rust_props, std::vector<std::string>{}, nullptr);
  EXPECT_FALSE(missing_reader->open_async().get().ok());
}

TEST_P(FormatReaderTest, RustParquetLazyPrebufferIssuesWithinRowGroupRangesConcurrently) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  // Build a 2-row-group file with > 8 KiB padding columns separating `c0` and `c2`
  // both within each row group and across the row-group boundary.
  auto wide_schema = arrow::schema({
      arrow::field("c0", arrow::int64(), false),
      arrow::field("pad_mid", arrow::fixed_size_binary(4096), false),
      arrow::field("c2", arrow::int64(), false),
      arrow::field("pad_tail", arrow::fixed_size_binary(4096), false),
  });
  auto make_pad_array = [](int64_t rows, uint64_t seed) -> arrow::Result<std::shared_ptr<arrow::Array>> {
    arrow::FixedSizeBinaryBuilder builder(arrow::fixed_size_binary(4096));
    std::vector<uint8_t> buf(4096);
    uint64_t state = seed;
    for (int64_t r = 0; r < rows; ++r) {
      for (size_t off = 0; off < buf.size(); off += 8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        std::memcpy(buf.data() + off, &state, 8);
      }
      ARROW_RETURN_NOT_OK(builder.Append(buf.data()));
    }
    return builder.Finish();
  };

  const auto file_path = base_path_ + "/rust_lazy_concurrent_ranges.parquet";
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(file_path));
  ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*wide_schema, arrow::default_memory_pool(), sink));
  for (int rg = 0; rg < 2; ++rg) {
    arrow::Int64Builder c0_b;
    arrow::Int64Builder c2_b;
    for (int64_t i = 0; i < 8; ++i) {
      ASSERT_STATUS_OK(c0_b.Append(rg * 8 + i));
      ASSERT_STATUS_OK(c2_b.Append(100 + rg * 8 + i));
    }
    ASSERT_AND_ASSIGN(auto c0_arr, c0_b.Finish());
    ASSERT_AND_ASSIGN(auto c2_arr, c2_b.Finish());
    ASSERT_AND_ASSIGN(auto pad_mid, make_pad_array(8, 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(rg)));
    ASSERT_AND_ASSIGN(auto pad_tail, make_pad_array(8, 0xd1b54a32d192ed03ULL + static_cast<uint64_t>(rg)));
    auto rg_batch = arrow::RecordBatch::Make(wide_schema, 8, {c0_arr, pad_mid, c2_arr, pad_tail});
    ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*rg_batch));
  }
  ASSERT_STATUS_OK(writer->Close());
  ASSERT_STATUS_OK(sink->Close());

  ASSERT_AND_ASSIGN(auto file_info, fs_->GetFileInfo(file_path));
  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_PREBUFFER_LAZY, "true"), std::nullopt);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "8192"), std::nullopt);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "33554432"), std::nullopt);

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto reader = std::make_shared<parquet::ParquetRustFormatReader>(
      counting_fs, file_path, rust_props, std::vector<std::string>{"c0", "c2"}, nullptr,
      static_cast<uint64_t>(file_info.size()), /*footer_size=*/0);
  ASSERT_STATUS_OK(reader->open());

  // Hold RG 0's two ranges concurrently, verify only RG 0's reads are submitted
  // before release, then verify RG 1 submits its two ranges concurrently as well.
  struct PendingRead {
    std::shared_ptr<arrow::io::RandomAccessFile> file;
    int64_t position = 0;
    int64_t nbytes = 0;
    uint8_t* out = nullptr;
    arrow::Future<int64_t> future;
  };
  struct TwoPhaseGate {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<PendingRead> pending;
    int total_data_reads = 0;
    int max_in_flight = 0;
    bool hold_first_group = true;
  };
  auto gate = std::make_shared<TwoPhaseGate>();
  stats->read_at_async_into = [gate](std::shared_ptr<arrow::io::RandomAccessFile> file, int64_t position,
                                     int64_t nbytes, uint8_t* out) {
    auto fut = arrow::Future<int64_t>::Make();
    std::vector<PendingRead> to_complete;
    {
      std::lock_guard<std::mutex> lock(gate->mu);
      ++gate->total_data_reads;
      gate->pending.push_back(PendingRead{std::move(file), position, nbytes, out, fut});
      gate->max_in_flight = std::max(gate->max_in_flight, static_cast<int>(gate->pending.size()));
      if (!gate->hold_first_group && gate->pending.size() == 2) {
        to_complete.swap(gate->pending);
      }
    }
    gate->cv.notify_all();
    for (auto& req : to_complete) {
      req.future.MarkFinished(req.file->ReadAt(req.position, req.nbytes, req.out));
    }
    return fut;
  };

  folly::CPUThreadPoolExecutor executor(2);
  auto release_gate = folly::makeGuard([gate] {
    std::vector<PendingRead> stuck;
    {
      std::lock_guard<std::mutex> lock(gate->mu);
      gate->hold_first_group = false;
      stuck.swap(gate->pending);
    }
    for (auto& req : stuck) {
      req.future.MarkFinished(arrow::Status::Cancelled("test timeout"));
    }
  });
  auto take_future = reader->take_async({0, 15}).via(&executor);

  {
    std::unique_lock<std::mutex> lock(gate->mu);
    ASSERT_TRUE(gate->cv.wait_for(lock, std::chrono::seconds(5), [&] { return gate->pending.size() >= 2; }))
        << "RG 0 did not submit both ranges concurrently";
    EXPECT_EQ(gate->total_data_reads, 2);
    EXPECT_EQ(gate->pending.size(), 2u);
    gate->hold_first_group = false;
    std::vector<PendingRead> rg0_reads;
    rg0_reads.swap(gate->pending);
    lock.unlock();
    for (auto& req : rg0_reads) {
      req.future.MarkFinished(req.file->ReadAt(req.position, req.nbytes, req.out));
    }
  }

  ASSERT_TRUE(take_future.wait(std::chrono::seconds(5)).isReady())
      << "lazy prebuffer did not complete RG 1 ranges concurrently after RG 0 release";
  ASSERT_AND_ASSIGN(auto table, std::move(take_future).get());
  ASSERT_EQ(table->num_rows(), 2);
  ASSERT_EQ(table->num_columns(), 2);
  EXPECT_EQ(gate->total_data_reads, 4);
  EXPECT_EQ(gate->max_in_flight, 2);
  ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
  auto c0_out = std::static_pointer_cast<arrow::Int64Array>(batch->column(0));
  auto c2_out = std::static_pointer_cast<arrow::Int64Array>(batch->column(1));
  EXPECT_EQ(c0_out->Value(0), 0);
  EXPECT_EQ(c0_out->Value(1), 15);
  EXPECT_EQ(c2_out->Value(0), 100);
  EXPECT_EQ(c2_out->Value(1), 115);

  // Failure with a sibling range still pending must propagate cleanly without stalling or crashing.
  auto fail_gate = std::make_shared<TwoPhaseGate>();
  stats->read_at_async_into = [fail_gate](std::shared_ptr<arrow::io::RandomAccessFile> file, int64_t position,
                                          int64_t nbytes, uint8_t* out) {
    auto fut = arrow::Future<int64_t>::Make();
    {
      std::lock_guard<std::mutex> lock(fail_gate->mu);
      ++fail_gate->total_data_reads;
      fail_gate->pending.push_back(PendingRead{std::move(file), position, nbytes, out, fut});
    }
    fail_gate->cv.notify_all();
    return fut;
  };
  auto release_fail_gate = folly::makeGuard([fail_gate] {
    std::vector<PendingRead> stuck;
    {
      std::lock_guard<std::mutex> lock(fail_gate->mu);
      stuck.swap(fail_gate->pending);
    }
    for (auto& req : stuck) {
      req.future.MarkFinished(arrow::Status::IOError("cleanup"));
    }
  });
  auto fail_future = reader->take_async({0, 15}).via(&executor);
  PendingRead sibling_read;
  {
    std::unique_lock<std::mutex> lock(fail_gate->mu);
    ASSERT_TRUE(fail_gate->cv.wait_for(lock, std::chrono::seconds(5), [&] { return fail_gate->pending.size() == 2; }));
    auto first = std::move(fail_gate->pending[0]);
    sibling_read = std::move(fail_gate->pending[1]);
    fail_gate->pending.clear();
    lock.unlock();
    first.future.MarkFinished(arrow::Status::IOError("injected sibling range failure"));
  }
  ASSERT_TRUE(fail_future.wait(std::chrono::seconds(5)).isReady());
  auto fail_res = std::move(fail_future).get();
  EXPECT_FALSE(fail_res.ok());
  // Completing the sibling after cancellation must remain memory-safe.
  sibling_read.future.MarkFinished(
      sibling_read.file->ReadAt(sibling_read.position, sibling_read.nbytes, sibling_read.out));
}

TEST_P(FormatReaderTest, RustParquetReaderEncryptionCompatibilityAndRejections) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto schema = arrow::schema({arrow::field("id", arrow::int64(), false), arrow::field("name", arrow::utf8(), true)});
  arrow::Int64Builder id_b;
  arrow::StringBuilder name_b;
  for (int64_t i = 0; i < 32; ++i) {
    ASSERT_STATUS_OK(id_b.Append(i));
    ASSERT_STATUS_OK(name_b.Append("row_" + std::to_string(i)));
  }
  ASSERT_AND_ASSIGN(auto ids, id_b.Finish());
  ASSERT_AND_ASSIGN(auto names, name_b.Finish());
  auto batch = arrow::RecordBatch::Make(schema, 32, {ids, names});
  ASSERT_AND_ASSIGN(auto expected_table, arrow::Table::FromRecordBatches({batch}));

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);

  // 1. Plaintext file with a configured key_retriever must succeed (plaintext_files_allowed).
  {
    const auto plain_path = base_path_ + "/plain_with_key_retriever.parquet";
    ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(fs_, schema, plain_path, cpp_props));
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_AND_ASSIGN(auto file, writer->Close());
    auto unexpected_key = [](const std::string&) -> std::string { return "should-not-be-needed"; };
    ASSERT_AND_ASSIGN(auto reader,
                      FormatReader::create(schema, LOON_FORMAT_PARQUET, file, rust_props, {}, unexpected_key));
    ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
    EXPECT_TRUE(chunk->Equals(*batch));
  }

  // Helper: write an encrypted Parquet file using Arrow C++ directly (supports GCM/CTR, 16/24/32B, encrypted/plaintext
  // footer).
  auto write_cpp_encrypted = [&](const std::string& path, const std::string& raw_key, const std::string& key_meta,
                                 ::parquet::ParquetCipher::type cipher, bool plaintext_footer) {
    ::parquet::FileEncryptionProperties::Builder enc_builder(raw_key);
    enc_builder.algorithm(cipher)->footer_key_metadata(key_meta);
    if (plaintext_footer) {
      enc_builder.set_plaintext_footer();
    }
    auto writer_props = ::parquet::WriterProperties::Builder()
                            .encryption(enc_builder.build())
                            ->enable_write_page_index()
                            ->disable_dictionary()
                            ->write_batch_size(4)
                            ->data_pagesize(16)
                            ->build();
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink,
                                                                      std::move(writer_props)));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  };

  // 2. AES_GCM_V1 with 16B and 32B binary keys (containing embedded NUL) across encrypted & plaintext footers.
  for (size_t key_len : {size_t{16}, size_t{32}}) {
    for (bool plaintext_footer : {false, true}) {
      SCOPED_TRACE("gcm_len=" + std::to_string(key_len) + "_pt=" + std::to_string(plaintext_footer));
      std::string binary_key(key_len, '\xab');
      binary_key[key_len / 2] = '\0';
      const std::string key_meta = "meta_" + std::to_string(key_len);
      const auto path =
          base_path_ + "/gcm_" + std::to_string(key_len) + "_" + (plaintext_footer ? "pt" : "ef") + ".parquet";
      write_cpp_encrypted(path, binary_key, key_meta, ::parquet::ParquetCipher::AES_GCM_V1, plaintext_footer);

      auto retriever = [binary_key, key_meta](const std::string& meta) -> std::string {
        return meta == key_meta ? binary_key : std::string();
      };
      api::ColumnGroupFile file{path, 0, 32};

      // Without key_retriever, Rust must fail clearly on both encrypted and signed plaintext footers.
      auto no_key = FormatReader::create(schema, LOON_FORMAT_PARQUET, file, rust_props, {}, nullptr);
      ASSERT_FALSE(no_key.ok());

      // With key_retriever, both C++ and Rust read exact data, including clone_reader() and open_async().
      for (const auto& props : {cpp_props, rust_props}) {
        ASSERT_AND_ASSIGN(auto reader, FormatReader::create(schema, LOON_FORMAT_PARQUET, file, props, {}, retriever));
        ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
        EXPECT_TRUE(chunk->Equals(*batch));
        ASSERT_AND_ASSIGN(auto cloned, reader->clone_reader());
        ASSERT_AND_ASSIGN(auto cloned_chunk, cloned->get_chunk(0));
        EXPECT_TRUE(cloned_chunk->Equals(*batch));
      }

      auto async_rust = std::make_shared<parquet::ParquetRustFormatReader>(fs_, path, rust_props,
                                                                           std::vector<std::string>{}, retriever);
      CountingExecutor exec;
      ASSERT_STATUS_OK(async_rust->open_async().via(&exec).get());
      ASSERT_AND_ASSIGN(auto async_chunk, async_rust->get_chunk(0));
      EXPECT_TRUE(async_chunk->Equals(*batch));
      ASSERT_AND_ASSIGN(auto taken, async_rust->take_async({7, 28}).via(&exec).get());
      ASSERT_AND_ASSIGN(auto expected_take, arrow::Table::FromRecordBatches({batch->Slice(7, 1), batch->Slice(28, 1)}));
      EXPECT_TRUE(taken->Equals(*expected_take));

      // A signed plaintext footer lets Arrow request the same key again
      // during page decoding, after open has already completed.
      if (plaintext_footer) {
        for (const bool cached : {false, true}) {
          using ReaderT = parquet::ParquetFormatReader;
          auto fail = std::make_shared<std::atomic<bool>>(false);
          auto callback = [fail, retriever](const std::string& id) {
            if (fail->load()) {
              throw std::runtime_error("page key unavailable");
            }
            return retriever(id);
          };
          std::shared_ptr<ReaderT> reader;
          if (cached) {
            ASSERT_AND_ASSIGN(auto metadata,
                              ReaderT::MetaTrait::load_metadata_async(file, cpp_props, callback).via(&exec).get());
            ASSERT_AND_ASSIGN(
                reader,
                ReaderT::MetaTrait::create_from_metadata_async(metadata, file, schema, {"id"}, "").via(&exec).get());
          } else {
            reader = std::make_shared<ReaderT>(fs_, path, cpp_props, std::vector<std::string>{"id"}, callback);
            ASSERT_STATUS_OK(reader->open_async().via(&exec).get());
          }
          fail->store(true);
          auto verify_failure = [&](auto request) {
            auto result = std::move(request).via(&exec).get(std::chrono::seconds(5));
            EXPECT_TRUE(result.status().IsUnknownError()) << result.status();
            EXPECT_NE(result.status().message().find("page key unavailable"), std::string::npos);
          };
          verify_failure(reader->take_async({0}));
          verify_failure(reader->read_with_range_async(0, 1));
        }
      }
    }
  }

  // Both the default (omitted) and explicit C++ readers decode historical files that Rust rejects.
  auto default_props = std::make_shared<api::Properties>(properties_);
  default_props->erase(PROPERTY_READER_PARQUET_BACKEND);
  auto check_rejected = [&](const std::string& path, const std::string& key, const char* error, const char* secret) {
    auto retriever = [key](const std::string&) { return key; };
    api::ColumnGroupFile file{path, 0, 32};
    ASSERT_AND_ASSIGN(auto def_reader,
                      FormatReader::create(schema, LOON_FORMAT_PARQUET, file, default_props, {}, retriever));
    ASSERT_AND_ASSIGN(auto def_chunk, def_reader->get_chunk(0));
    EXPECT_TRUE(def_chunk->Equals(*batch));
    ASSERT_AND_ASSIGN(auto cpp_reader,
                      FormatReader::create(schema, LOON_FORMAT_PARQUET, file, cpp_props, {}, retriever));
    ASSERT_AND_ASSIGN(auto cpp_chunk, cpp_reader->get_chunk(0));
    EXPECT_TRUE(cpp_chunk->Equals(*batch));

    auto rust_res = FormatReader::create(schema, LOON_FORMAT_PARQUET, file, rust_props, {}, retriever);
    ASSERT_FALSE(rust_res.ok());
    EXPECT_NE(rust_res.status().message().find(error), std::string::npos) << rust_res.status();
    EXPECT_EQ(rust_res.status().message().find(secret), std::string::npos) << rust_res.status();
  };
  for (bool plaintext_footer : {false, true}) {
    SCOPED_TRACE("aes192_plaintext_footer=" + std::to_string(plaintext_footer));
    const std::string key = "secret-aes192-key-24byte";
    const auto path = base_path_ + "/aes192_" + (plaintext_footer ? "pt" : "ef") + ".parquet";
    write_cpp_encrypted(path, key, "k24", ::parquet::ParquetCipher::AES_GCM_V1, plaintext_footer);
    ASSERT_NO_FATAL_FAILURE(check_rejected(path, key, "24 bytes", "secret-aes192"));
  }
  // Arrow C++ hardcodes AES_GCM_V1 for plaintext footers, so the CTR sample has an encrypted footer.
  const std::string key = "secret-ctr-16byt";
  const auto path = base_path_ + "/ctr16_ef.parquet";
  write_cpp_encrypted(path, key, "kctr", ::parquet::ParquetCipher::AES_GCM_CTR_V1, /*plaintext_footer=*/false);
  ASSERT_NO_FATAL_FAILURE(check_rejected(path, key, "AES_GCM_CTR_V1", "secret-ctr"));

  // C++ KeyRetriever exception messages must survive across the Rust FFI boundary on both sync and async open.
  const std::string err_path = base_path_ + "/key_retriever_error.parquet";
  write_cpp_encrypted(err_path, std::string(16, 'k'), "zone17", ::parquet::ParquetCipher::AES_GCM_V1,
                      /*plaintext_footer=*/false);
  const std::string expected_msg = "file encryption zone 17 does not match bound keyset zone 29";
  auto throwing_retriever = [expected_msg](const std::string&) -> std::string {
    throw std::runtime_error(expected_msg);
  };
  {
    auto reader = std::make_shared<parquet::ParquetRustFormatReader>(fs_, err_path, rust_props,
                                                                     std::vector<std::string>{}, throwing_retriever);
    auto status = reader->open();
    ASSERT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find(expected_msg), std::string::npos) << status.ToString();
  }
  {
    auto reader = std::make_shared<parquet::ParquetRustFormatReader>(fs_, err_path, rust_props,
                                                                     std::vector<std::string>{}, throwing_retriever);
    CountingExecutor exec;
    auto status = reader->open_async().via(&exec).get();
    ASSERT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find(expected_msg), std::string::npos) << status.ToString();
  }

  // parquet-rs can return a footer with an empty column chunk if just the first row group's key lookup fails.
  const auto column_path = base_path_ + "/independent_column_key.parquet";
  const std::string footer_key(16, 'f');
  const std::string column_key(16, 'c');
  {
    ::parquet::FileEncryptionProperties::Builder encryption(footer_key);
    ::parquet::ColumnEncryptionProperties::Builder column("id");
    encryption.encrypted_columns({{"id", column.key(column_key)->key_metadata("column")->build()}});
    ::parquet::WriterProperties::Builder props;
    props.encryption(encryption.footer_key_metadata("footer")->build());
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(column_path));
    ASSERT_AND_ASSIGN(auto writer,
                      ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink, props.build()));
    ASSERT_STATUS_OK(writer->WriteTable(*expected_table, 16));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }
  using Trait = parquet::ParquetRustFormatReader::MetaTrait;
  const api::ColumnGroupFile file{column_path, 0, batch->num_rows()};
  const auto cache_key = Trait::cache_key(file, rust_props);
  folly::CPUThreadPoolExecutor executor(2);
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    std::atomic<int> column_lookups{0};
    auto retriever = [&](const std::string& id) {
      if (id == "column" && ++column_lookups == 1) {
        throw milvus::SegcoreError(milvus::StorageTransientError, "column key unavailable");
      }
      return id == "column" ? column_key : footer_key;
    };
    const auto cache = FormatReaderMetadataCache<parquet::ParquetRustFormatReader>::Make();
    auto load = [&] {
      if (async) {
        return cache
            ->get_or_open_async(cache_key, [&] { return Trait::load_metadata_async(file, rust_props, retriever); })
            .get();
      }
      return cache->get_or_open(cache_key, [&] { return Trait::load_metadata(file, rust_props, retriever); });
    };
    const auto failed = load();
    ASSERT_FALSE(failed.ok());
    EXPECT_NE(failed.status().message().find(column_path), std::string::npos) << failed.status();
    EXPECT_NE(failed.status().message().find("row_group=0, column=0"), std::string::npos) << failed.status();
    EXPECT_NE(failed.status().message().find("compressed_size=0"), std::string::npos) << failed.status();
    EXPECT_FALSE(cache->get(cache_key).has_value());
    ASSERT_AND_ASSIGN(auto metadata, load());
    ASSERT_EQ(metadata->row_group_infos.size(), 2);
    ASSERT_AND_ASSIGN(auto reader, Trait::create_from_metadata(metadata, file, schema, {"id"}, ""));
    // A page-key failure must affect only one read, even when a clone shares the same decryptor.
    ASSERT_AND_ASSIGN(auto clone, reader->clone_reader());
    column_lookups = 0;
    auto first = reader->take_async({15, 16}).via(&executor);
    auto second = clone->take_async({15, 16}).via(&executor);
    const auto left = std::move(first).get();
    const auto right = std::move(second).get();
    ASSERT_NE(left.ok(), right.ok()) << left.status() << " / " << right.status();
    const auto& failed_read = left.ok() ? right : left;
    EXPECT_EQ(ToSegcoreError(failed_read.status()).get_error_code(), milvus::StorageTransientError);
    const auto& rows = left.ok() ? *left : *right;
    EXPECT_TRUE(rows->column(0)->Equals(*expected_table->column(0)->Slice(15, 2)));
    ASSERT_AND_ASSIGN(auto cached, load());
    EXPECT_EQ(cached, metadata);
    ASSERT_AND_ASSIGN(auto range, reader->read_with_range(0, batch->num_rows()));
    ASSERT_AND_ASSIGN(auto table, range->ToTable());
    EXPECT_TRUE(table->column(0)->Equals(*expected_table->column(0)));
  }

  // A direct reader validates its projection. A cache entry must be usable for every column.
  for (const auto& invalid_key : {std::string(), std::string(24, 'x')}) {
    auto retriever = [&](const std::string& id) { return id == "column" ? invalid_key : footer_key; };
    const auto result = FormatReader::create(schema, LOON_FORMAT_PARQUET, file, rust_props, {"id"}, retriever);
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.status().message().find("compressed_size=0"), std::string::npos) << result.status();
    ASSERT_AND_ASSIGN(auto reader,
                      FormatReader::create(schema, LOON_FORMAT_PARQUET, file, rust_props, {"name"}, retriever));
    ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
    EXPECT_TRUE(chunk->column(0)->Equals(*names->Slice(0, 16)));
  }
}

TEST_P(FormatReaderTest, ParquetOpenRejectsMismatchedRowGroupMetadataAcrossBackends) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  auto write_with_private_meta = [&](const std::string& path, const RowGroupMetadataVector& meta) {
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

  // Control: honest ROW_GROUP_META_KEY matching physical [3, 3, 3] rows opens cleanly
  // and preserves custom memory_size estimates on both backends.
  RowGroupMetadataVector honest_meta;
  honest_meta.Add(RowGroupMetadata(16, 3, 0));
  honest_meta.Add(RowGroupMetadata(24, 3, 3));
  honest_meta.Add(RowGroupMetadata(32, 3, 6));
  const auto honest_path = base_path_ + "/honest_private_rg_counts_dual.parquet";
  write_with_private_meta(honest_path, honest_meta);

  // Stale: private ROW_GROUP_META_KEY claims [2, 3, 4] rows while the actual
  // physical Parquet row groups contain [3, 3, 3] rows.
  RowGroupMetadataVector stale_meta;
  stale_meta.Add(RowGroupMetadata(16, 2, 0));
  stale_meta.Add(RowGroupMetadata(24, 3, 2));
  stale_meta.Add(RowGroupMetadata(32, 4, 5));
  const auto stale_path = base_path_ + "/stale_private_rg_counts.parquet";
  write_with_private_meta(stale_path, stale_meta);

  // Confirm the stale ROW_GROUP_META_KEY was actually persisted in the Parquet footer.
  {
    ASSERT_AND_ASSIGN(auto raw_file, fs_->OpenInputFile(stale_path));
    auto raw_reader = ::parquet::ParquetFileReader::Open(raw_file);
    auto kv = raw_reader->metadata()->key_value_metadata();
    ASSERT_NE(kv, nullptr);
    ASSERT_AND_ASSIGN(auto serialized, kv->Get(ROW_GROUP_META_KEY));
    auto parsed = RowGroupMetadataVector::Deserialize(serialized);
    ASSERT_EQ(parsed.size(), 3u);
    EXPECT_EQ(parsed.Get(0).row_num(), 2u);
    EXPECT_EQ(parsed.Get(1).row_num(), 3u);
    EXPECT_EQ(parsed.Get(2).row_num(), 4u);
    ASSERT_EQ(raw_reader->metadata()->num_row_groups(), 3);
    EXPECT_EQ(raw_reader->metadata()->RowGroup(0)->num_rows(), 3);
    EXPECT_EQ(raw_reader->metadata()->RowGroup(1)->num_rows(), 3);
    EXPECT_EQ(raw_reader->metadata()->RowGroup(2)->num_rows(), 3);
  }

  auto make_reader = [&](const std::string& backend, const std::string& path,
                         const std::shared_ptr<const api::Properties>& props) -> std::shared_ptr<FormatReader> {
    if (backend == "rust") {
      return std::make_shared<parquet::ParquetRustFormatReader>(fs_, path, props, std::vector<std::string>{"id"},
                                                                nullptr);
    }
    return std::make_shared<parquet::ParquetFormatReader>(fs_, path, props, std::vector<std::string>{"id"}, nullptr);
  };

  for (const std::string backend : {"cpp", "rust"}) {
    SCOPED_TRACE(backend);
    auto props = std::make_shared<api::Properties>(properties_);
    ASSERT_EQ(SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, backend.c_str()), std::nullopt);

    // Honest metadata opens and reads all rows while preserving memory_size from ROW_GROUP_META_KEY.
    {
      auto reader = make_reader(backend, honest_path, props);
      ASSERT_STATUS_OK(reader->open());
      ASSERT_AND_ASSIGN(auto all, reader->get_chunks({0, 1, 2}));
      std::vector<int64_t> values;
      for (const auto& b : all) {
        auto col = std::static_pointer_cast<arrow::Int64Array>(b->column(0));
        for (int64_t i = 0; i < col->length(); ++i) {
          values.push_back(col->Value(i));
        }
      }
      EXPECT_EQ(values, (std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));

      ASSERT_AND_ASSIGN(auto rgs, reader->get_chunk_metadatas());
      ASSERT_EQ(rgs.size(), 3u);
      EXPECT_EQ(rgs[0].start_offset, 0u);
      EXPECT_EQ(rgs[0].end_offset, 3u);
      EXPECT_EQ(rgs[0].memory_size, 16u);
      EXPECT_EQ(rgs[1].start_offset, 3u);
      EXPECT_EQ(rgs[1].end_offset, 6u);
      EXPECT_EQ(rgs[1].memory_size, 24u);
      EXPECT_EQ(rgs[2].start_offset, 6u);
      EXPECT_EQ(rgs[2].end_offset, 9u);
      EXPECT_EQ(rgs[2].memory_size, 32u);
    }

    // Mismatched row counts must be rejected with Status::Invalid on both sync and async open.
    {
      auto reader = make_reader(backend, stale_path, props);
      auto status = reader->open();
      ASSERT_TRUE(status.IsInvalid()) << status.ToString();
      EXPECT_NE(status.message().find("row count does not match"), std::string::npos) << status.ToString();
    }
    {
      auto reader = make_reader(backend, stale_path, props);
      auto status = std::move(reader->open_async()).get();
      ASSERT_TRUE(status.IsInvalid()) << status.ToString();
      EXPECT_NE(status.message().find("row count does not match"), std::string::npos) << status.ToString();
    }
  }
}

TEST_P(FormatReaderTest, RustParquetColdCacheKeyedAsyncOpenWithInlineExecutor) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  arrow::Int64Builder b;
  ASSERT_STATUS_OK(b.AppendValues({10, 20, 30}));
  ASSERT_AND_ASSIGN(auto arr, b.Finish());
  auto batch = arrow::RecordBatch::Make(schema, 3, {arr});

  const std::string raw_key = "0123456789abcdef";
  const auto enc_path = base_path_ + "/keyed_inline_enc.parquet";
  {
    ::parquet::FileEncryptionProperties::Builder enc_builder(raw_key);
    enc_builder.algorithm(::parquet::ParquetCipher::AES_GCM_V1)->footer_key_metadata("k1");
    auto wp = ::parquet::WriterProperties::Builder().encryption(enc_builder.build())->build();
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(enc_path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink, wp));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }
  const auto plain_path = base_path_ + "/keyed_inline_plain.parquet";
  {
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(plain_path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }

  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  std::atomic<int> key_calls{0};
  auto retriever = [&](const std::string&) {
    ++key_calls;
    return raw_key;
  };
  const auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  using Trait = parquet::ParquetRustFormatReader::MetaTrait;
  const auto main_thread = std::this_thread::get_id();
  for (const auto& path : {enc_path, plain_path}) {
    SCOPED_TRACE(path);
    ASSERT_AND_ASSIGN(auto info, fs_->GetFileInfo(path));
    api::ColumnGroupFile file{path, 0, 3};
    file.properties[api::kPropertyFileSize] = std::to_string(info.size());

    // Hold the first footer read until InlineExecutor attaches the continuation,
    // so the Tokio completion thread runs create_from_metadata_async inline.
    ASSERT_AND_ASSIGN(auto base_meta,
                      parquet::ParquetRustFormatReader::MetaTrait::load_metadata(file, rust_props, retriever));
    ASSERT_NE(base_meta->payload.rust_metadata, nullptr);
    auto stats = std::make_shared<FileSystemReadStats>();
    auto pending = std::make_shared<PendingAsyncOpenState>();
    auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats, pending);
    auto release_guard = folly::makeGuard([pending] {
      if (!pending->read_future.is_finished()) {
        pending->read_future.MarkFinished(arrow::Status::Cancelled("cleanup"));
      }
    });

    auto cache = FormatReaderMetadataCache<parquet::ParquetRustFormatReader>::Make();
    const auto key = parquet::ParquetRustFormatReader::MetaTrait::cache_key(file, rust_props);
    std::atomic<std::thread::id> continuation_thread{};
    auto open_fut =
        cache
            ->get_or_open_async(
                key,
                [&] {
                  auto loader_reader = std::make_shared<parquet::ParquetRustFormatReader>(
                      counting_fs, path, rust_props, std::vector<std::string>{"id"}, retriever,
                      static_cast<uint64_t>(info.size()), /*footer_size=*/0);
                  return loader_reader->open_async().deferValue(
                      [loader_reader, base_meta](
                          arrow::Status st) -> arrow::Result<parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr> {
                        ARROW_RETURN_NOT_OK(st);
                        return base_meta;
                      });
                })
            .deferValue([file, schema, &continuation_thread](
                            arrow::Result<parquet::ParquetRustFormatReader::MetaTrait::MetadataPtr>&& meta_res)
                            -> folly::SemiFuture<arrow::Result<std::shared_ptr<parquet::ParquetRustFormatReader>>> {
              continuation_thread.store(std::this_thread::get_id());
              if (!meta_res.ok()) {
                return folly::makeSemiFuture(
                    arrow::Result<std::shared_ptr<parquet::ParquetRustFormatReader>>(meta_res.status()));
              }
              return parquet::ParquetRustFormatReader::MetaTrait::create_from_metadata_async(
                  std::move(meta_res).ValueOrDie(), file, schema, {"id"}, "");
            })
            .via(&folly::InlineExecutor::instance());

    ASSERT_TRUE(pending->read_requested.try_wait_for(std::chrono::seconds(5))) << "first footer read was not started";
    ASSERT_FALSE(open_fut.isReady());
    pending->complete_read();

    ASSERT_AND_ASSIGN(auto reader, std::move(open_fut).get());
    EXPECT_NE(continuation_thread.load(), main_thread)
        << "create_from_metadata_async did not execute inline on the Tokio completion thread";
    ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
    EXPECT_TRUE(chunk->Equals(*batch));

    // Also load asynchronously without a size hint and reopen from the same parsed footer.
    file.properties.erase(api::kPropertyFileSize);
    folly::CPUThreadPoolExecutor executor(2);
    key_calls = 0;
    ASSERT_AND_ASSIGN(auto metadata, Trait::load_metadata_async(file, rust_props, retriever).via(&executor).get());
    ASSERT_NE(metadata->payload.rust_metadata, nullptr);
    const auto reads = metrics->GetReadCount();
    const auto refs = metadata->payload.rust_metadata.use_count();
    ASSERT_AND_ASSIGN(auto first, Trait::create_from_metadata(metadata, file, schema, {"id"}, ""));
    ASSERT_AND_ASSIGN(auto second,
                      Trait::create_from_metadata_async(metadata, file, schema, {"id"}, "").via(&executor).get());
    ASSERT_AND_ASSIGN(auto clone, first->clone_reader());
    EXPECT_EQ(metadata->payload.rust_metadata.use_count(), refs + 3);
    EXPECT_EQ(metrics->GetReadCount(), reads);
    EXPECT_EQ(key_calls, path == enc_path ? 1 : 0);

    // Independent readers must outlive both the cache entry and the reader they cloned.
    metadata.reset();
    first.reset();
    auto left = second->take_async({0, 2}).via(&executor);
    auto right = clone->read_with_range_async(0, 3).via(&executor);
    ASSERT_AND_ASSIGN(auto taken, std::move(left).get());
    EXPECT_TRUE(taken->column(0)->Equals(arrow::ChunkedArray(arrow::ArrayVector{arr->Slice(0, 1), arr->Slice(2, 1)})));
    second.reset();
    ASSERT_AND_ASSIGN(auto range, std::move(right).get());
    ASSERT_AND_ASSIGN(auto table, range->ToTable());
    EXPECT_TRUE(table->column(0)->Equals(arrow::ChunkedArray(arr)));
  }
}

TEST_P(FormatReaderTest, RustParquetRejectsInvalidUtf8Path) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  const std::string invalid_utf8_path = base_path_ + "/\xff\xfe.parquet";

  auto bad_sync = std::make_shared<parquet::ParquetRustFormatReader>(fs_, invalid_utf8_path, rust_props,
                                                                     std::vector<std::string>{"id"}, nullptr);
  auto bad_sync_status = bad_sync->open();
  EXPECT_TRUE(bad_sync_status.IsInvalid()) << bad_sync_status;

  auto bad_async = std::make_shared<parquet::ParquetRustFormatReader>(fs_, invalid_utf8_path, rust_props,
                                                                      std::vector<std::string>{"id"}, nullptr);
  auto bad_async_status = bad_async->open_async().via(&folly::InlineExecutor::instance()).get();
  EXPECT_TRUE(bad_async_status.IsInvalid()) << bad_async_status;
}

TEST_P(FormatReaderTest, RustParquetHistoricalFooterLimitsBinaryKvAndRowGroupOrdinal) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);

  // 1. Non-UTF-8 binary KV metadata value written by Arrow C++: C++ reads it, Rust rejects it cleanly.
  {
    const std::string non_utf8_value("\xff\xfe\x80\x81", 4);
    auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
    arrow::Int64Builder b;
    ASSERT_STATUS_OK(b.Append(42));
    ASSERT_AND_ASSIGN(auto arr, b.Finish());
    auto batch = arrow::RecordBatch::Make(schema, 1, {arr});

    const auto path = base_path_ + "/binary_kv.parquet";
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->AddKeyValueMetadata(arrow::key_value_metadata({"binary_kv"}, {non_utf8_value})));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());

    auto cpp_reader =
        std::make_shared<parquet::ParquetFormatReader>(fs_, path, cpp_props, std::vector<std::string>{"id"}, nullptr);
    ASSERT_STATUS_OK(cpp_reader->open());
    ASSERT_AND_ASSIGN(auto chunk, cpp_reader->get_chunk(0));
    EXPECT_EQ(chunk->num_rows(), 1);

    auto rust_reader = std::make_shared<parquet::ParquetRustFormatReader>(fs_, path, rust_props,
                                                                          std::vector<std::string>{"id"}, nullptr);
    auto rust_status = rust_reader->open();
    EXPECT_FALSE(rust_status.ok());
  }

  // 2. Plaintext footer with 32,769 row groups (> i16::MAX ordinal): C++ reads it, Rust rejects it cleanly.
  {
    auto schema = arrow::schema({arrow::field("id", arrow::int32(), false)});
    arrow::Int32Builder b;
    ASSERT_STATUS_OK(b.Append(1));
    ASSERT_AND_ASSIGN(auto arr, b.Finish());
    auto batch = arrow::RecordBatch::Make(schema, 1, {arr});

    const auto path = base_path_ + "/many_row_groups.parquet";
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    constexpr int kOverflowRowGroups = 32769;
    for (int i = 0; i < kOverflowRowGroups; ++i) {
      ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
      ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    }
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());

    auto cpp_reader =
        std::make_shared<parquet::ParquetFormatReader>(fs_, path, cpp_props, std::vector<std::string>{"id"}, nullptr);
    ASSERT_STATUS_OK(cpp_reader->open());
    ASSERT_AND_ASSIGN(auto rg_infos, cpp_reader->get_chunk_metadatas());
    EXPECT_EQ(rg_infos.size(), static_cast<size_t>(kOverflowRowGroups));

    auto rust_reader = std::make_shared<parquet::ParquetRustFormatReader>(fs_, path, rust_props,
                                                                          std::vector<std::string>{"id"}, nullptr);
    auto rust_status = rust_reader->open();
    EXPECT_FALSE(rust_status.ok());
  }
}

TEST_P(FormatReaderTest, ParquetAsyncReadUsesCallerExecutorForDecode) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_executor.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(schema_, LOON_FORMAT_PARQUET, file, cpp_props,
                                                      /*needed_columns=*/{}, nullptr));

  CountingExecutor executor;
  auto future = reader->read_with_range_async(0, test_batch_->num_rows());
  ASSERT_AND_ASSIGN(auto batch_reader, std::move(future).via(&executor).get());
  ASSERT_AND_ASSIGN(auto batches, batch_reader->ToRecordBatches());

  ASSERT_EQ(batches.size(), 1);
  ASSERT_EQ(batches.front()->num_rows(), test_batch_->num_rows());
  ASSERT_GT(executor.add_count(), 1);
}

TEST_P(FormatReaderTest, ParquetByteTasksProgressWhileEarlierReadsArePending) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, false, 1000, 32));
  for (auto compression : {::parquet::Compression::UNCOMPRESSED, ::parquet::Compression::ZSTD}) {
    SCOPED_TRACE(static_cast<int>(compression));
    const auto path = base_path_ + "/async_ranges.parquet";
    auto writer_properties = ::parquet::WriterProperties::Builder().compression(compression)->build();
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema_, arrow::default_memory_pool(), sink,
                                                                      writer_properties));
    int64_t offset = 0;
    for (int64_t rows : {100, 200, 300, 400}) {
      ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
      ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch->Slice(offset, rows)));
      offset += rows;
    }
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());

    // Keep each selected column chunk in its own lazy read range. Holding a
    // response must not stop independent row groups from issuing their reads.
    auto properties = properties_;
    ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
    ASSERT_EQ(SetValue(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, "bytes"), std::nullopt);
    ASSERT_EQ(SetValue(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES, "2"), std::nullopt);
    ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_LAZY, "true"), std::nullopt);
    ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "1"), std::nullopt);
    ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "2"), std::nullopt);
    auto stats = std::make_shared<FileSystemReadStats>();
    auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
    auto reader = std::make_shared<parquet::ParquetFormatReader>(counting_fs, path,
                                                                 std::make_shared<const api::Properties>(properties),
                                                                 std::vector<std::string>{"vector"}, nullptr);
    ASSERT_STATUS_OK(reader->open());
    ASSERT_AND_ASSIGN(auto row_groups, reader->get_chunk_metadatas());
    ASSERT_EQ(row_groups.size(), 4);

    auto first = arrow::Future<>::Make();
    auto second = arrow::Future<>::Make();
    auto reads = std::make_shared<std::atomic<int>>(0);
    auto later_requested = std::make_shared<folly::Baton<>>();
    stats->read_async = [first, second, reads, later_requested](std::shared_ptr<arrow::io::RandomAccessFile> file,
                                                                int64_t position, int64_t nbytes) {
      const auto index = reads->fetch_add(1);
      auto ready = index == 0 ? first : index == 1 ? second : arrow::Future<>::MakeFinished();
      if (index == 2) {
        later_requested->post();
      }
      return ready.Then([file, position, nbytes] { return file->ReadAt(position, nbytes); });
    };

    folly::CPUThreadPoolExecutor executor(1);
    auto release = folly::makeGuard([&] {
      if (!first.is_finished())
        first.MarkFinished();
      if (!second.is_finished())
        second.MarkFinished();
    });
    std::vector<ChunkInfo> infos;
    for (const auto& group : row_groups) {
      const auto start = std::max<size_t>(group.start_offset, 1);
      const auto end = std::min<size_t>(group.end_offset, 999);
      infos.push_back(
          {.file_index = 0, .row_offset_in_file = start, .number_of_rows = end - start, .read_size = group.read_size});
    }
    auto lookup = [&infos](int64_t index) -> const ChunkInfo& { return infos[index]; };
    auto tasks = ChunkTask::Build({0, 1, 2, 3}, lookup);
    SplitAsyncTasks(tasks, 1, ChunkTask::SplitTraits{lookup},
                    GetAsyncTaskSplitStrategy(std::make_shared<const api::Properties>(properties)),
                    GetValueNoError<uint64_t>(std::make_shared<const api::Properties>(properties),
                                              PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES));
    ASSERT_EQ(tasks.size(), 4);
    std::vector<folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>>> futures;
    for (const auto& task : tasks) {
      ASSERT_AND_ASSIGN(auto task_reader, reader->clone_reader());
      futures.push_back(task_reader->read_with_range_async(task.range_start, task.range_end));
    }
    auto result = folly::collectAll(std::move(futures)).via(&executor);
    EXPECT_TRUE(later_requested->try_wait_for(std::chrono::seconds(5)));
    EXPECT_FALSE(result.isReady());
    second.MarkFinished();
    EXPECT_FALSE(result.isReady());
    first.MarkFinished();
    auto results = std::move(result).get();
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
    for (auto& task_result : results) {
      ASSERT_FALSE(task_result.hasException());
      ASSERT_AND_ASSIGN(auto batch_reader, std::move(task_result.value()));
      ASSERT_AND_ASSIGN(auto task_batches, batch_reader->ToRecordBatches());
      batches.insert(batches.end(), task_batches.begin(), task_batches.end());
    }
    ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatches(batches));
    ASSERT_AND_ASSIGN(auto actual, table->CombineChunksToBatch());
    ASSERT_EQ(actual->num_rows(), 998);
    ASSERT_EQ(actual->num_columns(), 1);
    EXPECT_TRUE(actual->column(0)->Equals(*batch->GetColumnByName("vector")->Slice(1, 998)));
    EXPECT_EQ(reads->load(), 4);
  }
}

TEST_P(FormatReaderTest, CrtPendingRangeOutlivesFailedReader) {
  const auto format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    if (format == LOON_FORMAT_LANCE_TABLE && IsCloudEnv()) {
      GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
    }
    // Generic survival check: dropping the FormatReader must not invalidate an
    // in-flight async range read for formats whose runtime owns the read state.
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer =
        Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer->write(test_batch_));
    ASSERT_AND_ASSIGN(auto column_groups, writer->close());
    ASSERT_AND_ASSIGN(auto id_schema, CreateTestSchema(std::array<bool, 4>{true, false, false, false}));
    ASSERT_AND_ASSIGN(auto reader, FormatReader::create(id_schema, format, column_groups->at(0)->files[0],
                                                        std::make_shared<const api::Properties>(properties_),
                                                        std::vector<std::string>{"id"}, nullptr));
    folly::CPUThreadPoolExecutor executor(1);
    auto future = reader->read_with_range_async(0, test_batch_->num_rows()).via(&executor);
    reader.reset();
    ASSERT_AND_ASSIGN(auto rb_reader, std::move(future).get());
    ASSERT_AND_ASSIGN(auto batches, rb_reader->ToRecordBatches());
    ASSERT_AND_ASSIGN(auto actual, arrow::ConcatenateRecordBatches(batches));
    EXPECT_EQ(actual->num_rows(), test_batch_->num_rows());
    EXPECT_EQ(actual->num_columns(), 1);
    return;
  }
#if defined(_WIN32)
  GTEST_SKIP() << "Test requires POSIX process APIs.";
#else
  const auto original_death_test_style = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto restore = folly::makeGuard([&] { GTEST_FLAG_SET(death_test_style, original_death_test_style); });
  for (const bool late_error : {false, true}) {
    SCOPED_TRACE(late_error ? "B fails after reader destruction" : "B succeeds after reader destruction");
    const auto run_child = [late_error] {
      namespace http = boost::beast::http;
      using Tcp = boost::asio::ip::tcp;
      constexpr int64_t kRows = 1024;
      const auto schema = arrow::schema({arrow::field("a", arrow::int64()), arrow::field("b", arrow::int64())});
      arrow::Int64Builder builder;
      for (int64_t i = 0; i < kRows; ++i) {
        ASSERT_STATUS_OK(builder.Append(i));
      }
      ASSERT_AND_ASSIGN(auto values, builder.Finish());
      const auto table = arrow::Table::Make(schema, {values, values});
      ASSERT_AND_ASSIGN(auto sink, arrow::io::BufferOutputStream::Create());
      const auto writer_properties = ::parquet::WriterProperties::Builder()
                                         .disable_dictionary()
                                         ->compression(::parquet::Compression::UNCOMPRESSED)
                                         ->build();
      ASSERT_STATUS_OK(
          ::parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, kRows, writer_properties));
      ASSERT_AND_ASSIGN(auto contents, sink->Finish());

      boost::asio::io_context server_context;
      Tcp::acceptor acceptor(server_context, {boost::asio::ip::address_v4::loopback(), 0});
      api::Properties properties;
      for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
               {PROPERTY_FS_STORAGE_TYPE, "remote"},
               {PROPERTY_FS_CLOUD_PROVIDER, "aws"},
               {PROPERTY_FS_ADDRESS, "127.0.0.1:" + std::to_string(acceptor.local_endpoint().port())},
               {PROPERTY_FS_BUCKET_NAME, "parquet-lifetime-test"},
               {PROPERTY_FS_REGION, "us-east-1"},
               {PROPERTY_FS_ACCESS_KEY_ID, "ak"},
               {PROPERTY_FS_ACCESS_KEY_VALUE, "sk"},
               {PROPERTY_FS_USE_SSL, "false"},
               {PROPERTY_FS_USE_IAM, "false"},
               {PROPERTY_FS_USE_VIRTUAL_HOST, "false"},
               {PROPERTY_FS_S3_USE_CRT, "true"},
               {PROPERTY_FS_REQUEST_TIMEOUT_MS, "5000"},
               {PROPERTY_READER_PARQUET_PREBUFFER_LAZY, "false"},
               {PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "1"},
               {PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "2"}}) {
        ASSERT_EQ(SetValue(properties, key.c_str(), value.c_str()), std::nullopt);
      }
      const auto props = std::make_shared<const api::Properties>(std::move(properties));
      ASSERT_AND_ASSIGN(auto fs, FilesystemCache::getInstance().get(props));
      std::weak_ptr<arrow::fs::FileSystem> cached_fs = fs;
      ASSERT_AND_ASSIGN(auto metrics, std::dynamic_pointer_cast<Observable>(fs)->GetMetricsSources());
      ASSERT_EQ(metrics.count(kTalonMetricsSource), 0);

      auto stats = std::make_shared<FileSystemReadStats>();
      auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs, stats);
      // Use the real Parquet footer through the metadata-cache entry point. Only
      // the two column ranges go over HTTP, so there is no footer GET to confuse
      // with A or B and no dependency on a cloud service.
      auto metadata = std::make_shared<parquet::ParquetFormatReader::MetaTrait::Metadata>();
      metadata->path = "ranges.parquet";
      metadata->file_schema = schema;
      metadata->payload.fs = counting_fs;
      metadata->payload.properties = props;
      metadata->payload.parquet_metadata =
          ::parquet::ParquetFileReader::Open(std::make_shared<arrow::io::BufferReader>(contents))->metadata();
      ASSERT_EQ(metadata->payload.parquet_metadata->num_row_groups(), 1);
      ASSERT_EQ(metadata->payload.parquet_metadata->RowGroup(0)->num_columns(), 2);
      api::ColumnGroupFile file;
      file.path = metadata->path;
      file.properties[api::kPropertyFileSize] = std::to_string(contents->size());
      ASSERT_AND_ASSIGN(auto reader,
                        parquet::ParquetFormatReader::MetaTrait::create_from_metadata(metadata, file, schema, {}, ""));
      std::weak_ptr<parquet::ParquetFormatReader> weak_reader = reader;
      metadata.reset();
      counting_fs.reset();
      fs.reset();

      arrow::ProxyMemoryPool read_pool(arrow::default_memory_pool());
      std::weak_ptr<arrow::io::RandomAccessFile> weak_file;
      std::vector<arrow::io::ReadRange> ranges;
      folly::Baton<> submitted;
      folly::Baton<> late_finished;
      bool native_reads = true;
      arrow::Status late_status;
      bool late_contents_match = false;
      stats->read_async = [&](std::shared_ptr<arrow::io::RandomAccessFile> input, int64_t position, int64_t nbytes) {
        native_reads &= dynamic_cast<NonBlockingRandomAccessFile*>(input.get()) != nullptr;
        weak_file = input;
        ranges.push_back({position, nbytes});
        // The observer retains neither input nor its Future. In particular it
        // must not keep the cache's abandoned B buffer alive on behalf of CRT.
        auto read = input->ReadAsync(arrow::io::IOContext(&read_pool), position, nbytes);
        if (ranges.size() == 2) {
          read.AddCallback([&, position, nbytes](const arrow::Result<std::shared_ptr<arrow::Buffer>>& result) {
            late_status = result.status();
            if (result.ok()) {
              late_contents_match = (*result)->size() == nbytes &&
                                    std::memcmp((*result)->data(), contents->data() + position, nbytes) == 0;
            }
            late_finished.post();
          });
          submitted.post();
        }
        return read;
      };

      folly::CPUThreadPoolExecutor executor(1);
      // Mirror the task-owned reader in ColumnGroupReader: release it when the
      // Parquet result is delivered, without keeping an extra test-side owner.
      auto result = reader->read_with_range_async(0, kRows)
                        .deferValue([reader](auto&& value) {
                          (void)reader;
                          return std::move(value);
                        })
                        .via(&executor);
      reader.reset();
      std::array<Tcp::socket, 2> sockets{Tcp::socket(server_context), Tcp::socket(server_context)};
      std::array<int64_t, 2> positions{};
      for (size_t i = 0; i < sockets.size(); ++i) {
        acceptor.accept(sockets[i]);
        boost::beast::flat_buffer buffer;
        http::request<http::empty_body> request;
        http::read(sockets[i], buffer, request);
        ASSERT_EQ(request.method(), http::verb::get);
        long long start = -1, end = -1;
        ASSERT_EQ(std::sscanf(std::string(request[http::field::range]).c_str(), "bytes=%lld-%lld", &start, &end), 2);
        positions[i] = start;
        ASSERT_GE(end, start);
      }
      ASSERT_TRUE(submitted.try_wait_for(std::chrono::seconds(5)));
      ASSERT_TRUE(native_reads);
      ASSERT_EQ(ranges.size(), 2);
      ASSERT_NE(positions[0], positions[1]);
      const size_t a = positions[0] == ranges[0].offset ? 0 : 1;
      const size_t b = 1 - a;
      ASSERT_EQ(positions[a], ranges[0].offset);
      ASSERT_EQ(positions[b], ranges[1].offset);
      acceptor.close();
      EXPECT_FALSE(result.isReady());
      EXPECT_FALSE(late_finished.ready());

      http::response<http::string_body> failure{http::status::forbidden, 11};
      failure.body() = "<Error><Code>AccessDenied</Code><Message>range read failed</Message></Error>";
      failure.prepare_payload();
      failure.keep_alive(false);
      http::write(sockets[a], failure);
      sockets[a].close();
      ASSERT_TRUE(result.wait(std::chrono::seconds(5)).isReady());
      auto failed = std::move(result).get();
      ASSERT_FALSE(failed.ok());
      EXPECT_NE(failed.status().ToString().find("AccessDenied"), std::string::npos);
      // A's error must escape CollectAsyncGenerator while B is still pending.
      // Wait only for the finishing Folly continuation to release its captures.
      const auto release_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while ((!weak_reader.expired() || !weak_file.expired()) && std::chrono::steady_clock::now() < release_deadline) {
        std::this_thread::yield();
      }
      ASSERT_TRUE(weak_reader.expired());
      ASSERT_TRUE(weak_file.expired());
      // Drop weak references too: make_shared can otherwise retain the object's
      // allocation after destruction and hide a stale-pointer access from ASan.
      weak_reader.reset();
      weak_file.reset();
      ASSERT_FALSE(cached_fs.expired());
      ASSERT_FALSE(late_finished.ready());
      ASSERT_GT(read_pool.bytes_allocated(), 0) << "B lost its destination before the response arrived";

      if (late_error) {
        http::write(sockets[b], failure);
      } else {
        const auto& range = ranges[1];
        http::response<http::string_body> response{http::status::partial_content, 11};
        response.set(http::field::etag, "\"parquet-lifetime-test\"");
        response.set(http::field::content_range, "bytes " + std::to_string(range.offset) + "-" +
                                                     std::to_string(range.offset + range.length - 1) + "/" +
                                                     std::to_string(contents->size()));
        response.body().assign(reinterpret_cast<const char*>(contents->data() + range.offset), range.length);
        response.prepare_payload();
        response.keep_alive(false);
        http::write(sockets[b], response);
      }
      sockets[b].close();
      ASSERT_TRUE(late_finished.try_wait_for(std::chrono::seconds(5)));
      if (late_error) {
        EXPECT_FALSE(late_status.ok());
        EXPECT_NE(late_status.ToString().find("AccessDenied"), std::string::npos);
      } else {
        ASSERT_STATUS_OK(late_status);
        EXPECT_TRUE(late_contents_match);
      }
      const auto buffer_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (read_pool.bytes_allocated() != 0 && std::chrono::steady_clock::now() < buffer_deadline) {
        std::this_thread::yield();
      }
      EXPECT_EQ(read_pool.bytes_allocated(), 0) << "Abandoned range buffer was not released after CRT completion";
    };
    // Bound native deadlocks without leaving a stuck CRT callback in the test runner.
    EXPECT_EXIT((::alarm(30), run_child(), ::_exit(::testing::Test::HasFailure() ? 1 : 0)),
                ::testing::ExitedWithCode(0), "");
  }
#endif
}

TEST_P(FormatReaderTest, ParquetAsyncReadRejectsInlineExecutor) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_inline_executor.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  ASSERT_AND_ASSIGN(auto reader, FormatReader::create(schema_, LOON_FORMAT_PARQUET, file, cpp_props,
                                                      /*needed_columns=*/{}, nullptr));

  auto range_result = std::move(reader->read_with_range_async(0, test_batch_->num_rows()))
                          .via(&folly::InlineExecutor::instance())
                          .get();
  ASSERT_FALSE(range_result.ok());
  EXPECT_TRUE(range_result.status().IsInvalid()) << range_result.status().ToString();
  EXPECT_NE(range_result.status().ToString().find("non-inline"), std::string::npos);

  auto take_result = std::move(reader->take_async({0})).via(&folly::InlineExecutor::instance()).get();
  ASSERT_FALSE(take_result.ok());
  EXPECT_TRUE(take_result.status().IsInvalid()) << take_result.status().ToString();
  EXPECT_NE(take_result.status().ToString().find("non-inline"), std::string::npos);
}

TEST_P(FormatReaderTest, ParquetOpenAsyncIsLazyAndSupportsThreadedExecutor) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto reader = std::make_shared<parquet::ParquetFormatReader>(
      counting_fs, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, nullptr, file.Get<uint64_t>(api::kPropertyFileSize),
      file.Get<uint64_t>(api::kPropertyFooterSize));

  folly::ThreadedExecutor executor;
  std::weak_ptr<parquet::ParquetFormatReader> weak_reader = reader;
  auto future = reader->open_async();
  reader.reset();

  EXPECT_EQ(stats->open_path_count.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(stats->open_info_count.load(std::memory_order_relaxed), 0);
  ASSERT_FALSE(weak_reader.expired());

  ASSERT_STATUS_OK(std::move(future).via(&executor).get());
  EXPECT_EQ(
      stats->open_path_count.load(std::memory_order_relaxed) + stats->open_info_count.load(std::memory_order_relaxed),
      1);
  EXPECT_EQ(stats->async_read_into_count.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(stats->async_get_size_count.load(std::memory_order_relaxed), 0);
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);
  EXPECT_EQ(stats->first_async_read_position.load(std::memory_order_relaxed), file_size - footer_size);
  EXPECT_EQ(stats->first_async_read_size.load(std::memory_order_relaxed), footer_size);
}

TEST_P(FormatReaderTest, ParquetOpenAsyncReadsMetadataAgainWhenFooterHintIsTooSmall) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_small_footer.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto reader = std::make_shared<parquet::ParquetFormatReader>(
      counting_fs, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, nullptr, file.Get<uint64_t>(api::kPropertyFileSize),
      /*footer_size=*/8);

  CountingExecutor executor;
  ASSERT_STATUS_OK(std::move(reader->open_async()).via(&executor).get());

  EXPECT_EQ(stats->async_read_into_count.load(std::memory_order_relaxed), 2);
  EXPECT_EQ(stats->first_async_read_position.load(std::memory_order_relaxed),
            file.Get<uint64_t>(api::kPropertyFileSize) - 8);
  EXPECT_EQ(stats->first_async_read_size.load(std::memory_order_relaxed), 8);
  ASSERT_AND_ASSIGN(auto row_group_infos, reader->get_chunk_metadatas());
  EXPECT_FALSE(row_group_infos.empty());
}

TEST_P(FormatReaderTest, ParquetOpenAsyncWithoutFooterHintUsesNativeAsyncOpen) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_without_footer_hint.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto reader = std::make_shared<parquet::ParquetFormatReader>(
      counting_fs, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, nullptr, file.Get<uint64_t>(api::kPropertyFileSize),
      /*footer_size=*/0);

  CountingExecutor executor;
  ASSERT_STATUS_OK(std::move(reader->open_async()).via(&executor).get());

  EXPECT_EQ(stats->async_read_into_count.load(std::memory_order_relaxed), 1);
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto native_footer_read_size = std::min<uint64_t>(file_size, 64 * 1024);
  EXPECT_EQ(stats->first_async_read_position.load(std::memory_order_relaxed), file_size - native_footer_read_size);
  EXPECT_EQ(stats->first_async_read_size.load(std::memory_order_relaxed), native_footer_read_size);
  ASSERT_AND_ASSIGN(auto row_group_infos, reader->get_chunk_metadatas());
  EXPECT_FALSE(row_group_infos.empty());
}

TEST_P(FormatReaderTest, ParquetOpenAsyncGetsMissingFileSizeAsynchronously) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_missing_file_size.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto reader =
      std::make_shared<parquet::ParquetFormatReader>(counting_fs, file_path, cpp_props,
                                                     /*needed_columns=*/std::vector<std::string>{}, nullptr,
                                                     /*file_size=*/0, file.Get<uint64_t>(api::kPropertyFooterSize));

  CountingExecutor executor;
  ASSERT_STATUS_OK(std::move(reader->open_async()).via(&executor).get());

  EXPECT_EQ(stats->async_get_size_count.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(stats->async_read_into_count.load(std::memory_order_relaxed), 1);
  ASSERT_AND_ASSIGN(auto row_group_infos, reader->get_chunk_metadatas());
  EXPECT_FALSE(row_group_infos.empty());
}

TEST_P(FormatReaderTest, ParquetOpenAsyncReturnsMalformedRowGroupMetadataAsStatus) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_malformed_row_group_metadata.parquet";
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(file_path));
  ASSERT_AND_ASSIGN(auto parquet_writer,
                    ::parquet::arrow::FileWriter::Open(*schema_, arrow::default_memory_pool(), sink));
  ASSERT_STATUS_OK(parquet_writer->NewBufferedRowGroup());
  ASSERT_STATUS_OK(parquet_writer->WriteRecordBatch(*test_batch_));
  ASSERT_STATUS_OK(parquet_writer->AddKeyValueMetadata(
      arrow::key_value_metadata({ROW_GROUP_META_KEY}, {"malformed-row-group-metadata"})));
  ASSERT_STATUS_OK(parquet_writer->Close());
  ASSERT_STATUS_OK(sink->Close());

  ASSERT_AND_ASSIGN(auto file_info, fs_->GetFileInfo(file_path));
  ASSERT_GT(file_info.size(), 0);
  auto reader = std::make_shared<parquet::ParquetFormatReader>(
      fs_, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, nullptr, static_cast<uint64_t>(file_info.size()),
      /*footer_size=*/0);

  CountingExecutor executor;
  arrow::Status status;
  EXPECT_NO_THROW(status = std::move(reader->open_async()).via(&executor).get());
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.ToString().find("Invalid row group metadata format"), std::string::npos);
  EXPECT_EQ(reader->get_schema(), nullptr);
}

TEST_P(FormatReaderTest, ParquetOpenAsyncKeepsCallerExecutorAvailableWhileIoIsPending) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_pending_io.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto pending_open = std::make_shared<PendingAsyncOpenState>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats, pending_open);
  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto reader =
      std::make_shared<parquet::ParquetFormatReader>(counting_fs, file_path, cpp_props,
                                                     /*needed_columns=*/std::vector<std::string>{}, nullptr,
                                                     /*file_size=*/0, file.Get<uint64_t>(api::kPropertyFooterSize));

  CountingExecutor executor;
  auto open_future = reader->open_async().via(&executor);
  constexpr auto kWaitTimeout = std::chrono::seconds(5);

  const bool size_requested = pending_open->size_requested.try_wait_for(kWaitTimeout);
  EXPECT_FALSE(open_future.isReady()) << "open_async completed without waiting for GetSizeAsync";
  auto size_sentinel = std::make_shared<folly::Baton<>>();
  executor.add([size_sentinel] { size_sentinel->post(); });
  const bool executor_available_during_size = size_sentinel->try_wait_for(kWaitTimeout);
  pending_open->complete_size(static_cast<int64_t>(file.Get<uint64_t>(api::kPropertyFileSize)));

  const bool footer_requested = pending_open->read_requested.try_wait_for(kWaitTimeout);
  EXPECT_FALSE(open_future.isReady()) << "open_async completed without waiting for ReadAtAsyncInto";
  auto footer_sentinel = std::make_shared<folly::Baton<>>();
  executor.add([footer_sentinel] { footer_sentinel->post(); });
  const bool executor_available_during_footer = footer_sentinel->try_wait_for(kWaitTimeout);
  pending_open->complete_read();

  auto status = std::move(open_future).get();
  EXPECT_TRUE(size_requested) << "GetSizeAsync was not used";
  EXPECT_TRUE(executor_available_during_size) << "Caller executor blocked waiting for GetSizeAsync";
  EXPECT_TRUE(footer_requested) << "ReadAtAsyncInto was not used for the footer";
  EXPECT_TRUE(executor_available_during_footer) << "Caller executor blocked waiting for ReadAtAsyncInto";
  EXPECT_FALSE(pending_open->sync_get_size_before_ready.load(std::memory_order_relaxed));
  EXPECT_EQ(stats->async_get_size_count.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(stats->async_read_into_count.load(std::memory_order_relaxed), 1);
  ASSERT_STATUS_OK(status);
}

TEST_P(FormatReaderTest, ParquetOpenAsyncRunsOpenContinuationsOnCallerExecutor) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_executor_affinity.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto pending_open = std::make_shared<PendingAsyncOpenState>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats, pending_open);
  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto reader = std::make_shared<parquet::ParquetFormatReader>(counting_fs, file_path, cpp_props,
                                                               /*needed_columns=*/std::vector<std::string>{}, nullptr,
                                                               /*file_size=*/0, /*footer_size=*/8);

  CountingExecutor executor;
  folly::Baton<> executor_ready;
  std::thread::id executor_thread;
  executor.add([&executor_ready, &executor_thread] {
    executor_thread = std::this_thread::get_id();
    executor_ready.post();
  });

  constexpr auto kWaitTimeout = std::chrono::seconds(5);
  ASSERT_TRUE(executor_ready.try_wait_for(kWaitTimeout));
  ASSERT_NE(executor_thread, std::this_thread::get_id());

  auto open_future = reader->open_async().via(&executor);
  ASSERT_TRUE(pending_open->size_requested.try_wait_for(kWaitTimeout));
  folly::Baton<> size_continuation_registered;
  executor.add([&size_continuation_registered] { size_continuation_registered.post(); });
  ASSERT_TRUE(size_continuation_registered.try_wait_for(kWaitTimeout));
  pending_open->complete_size(static_cast<int64_t>(file.Get<uint64_t>(api::kPropertyFileSize)));

  ASSERT_TRUE(pending_open->read_requested.try_wait_for(kWaitTimeout));
  EXPECT_EQ(stats->get_async_read_thread(0), executor_thread)
      << "GetSizeAsync continuation did not run on the caller executor";
  folly::Baton<> footer_continuation_registered;
  executor.add([&footer_continuation_registered] { footer_continuation_registered.post(); });
  ASSERT_TRUE(footer_continuation_registered.try_wait_for(kWaitTimeout));
  pending_open->complete_read();

  ASSERT_TRUE(pending_open->second_read_requested.try_wait_for(kWaitTimeout));
  EXPECT_EQ(stats->get_async_read_thread(1), executor_thread)
      << "Footer continuation did not run on the caller executor";
  ASSERT_STATUS_OK(std::move(open_future).get());
}

TEST_P(FormatReaderTest, ParquetOpenAsyncPropagatesCallerExecutorRejection) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/async_open_executor_rejection.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto pending_open = std::make_shared<PendingAsyncOpenState>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats, pending_open);
  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto reader =
      std::make_shared<parquet::ParquetFormatReader>(counting_fs, file_path, cpp_props,
                                                     /*needed_columns=*/std::vector<std::string>{}, nullptr,
                                                     /*file_size=*/0, file.Get<uint64_t>(api::kPropertyFooterSize));

  RejectOnceExecutor executor;
  auto open_future = reader->open_async().via(&executor);
  constexpr auto kWaitTimeout = std::chrono::seconds(5);
  ASSERT_TRUE(pending_open->size_requested.try_wait_for(kWaitTimeout));

  folly::Baton<> size_continuation_registered;
  executor.add([&size_continuation_registered] { size_continuation_registered.post(); });
  ASSERT_TRUE(size_continuation_registered.try_wait_for(kWaitTimeout));

  executor.reject_next_add();
  pending_open->complete_size(static_cast<int64_t>(file.Get<uint64_t>(api::kPropertyFileSize)));

  auto result = std::move(open_future).getTry(kWaitTimeout);
  ASSERT_TRUE(result.hasValue()) << result.exception().what();
  const auto& status = result.value();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.ToString().find("intentional executor rejection"), std::string::npos);
}

TEST_P(FormatReaderTest, VortexOpenAsyncUsesTokioRuntime) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test vortex only.";
  }
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "false"), std::nullopt);

  const auto file_path = base_path_ + "/async_open.vortex";
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs_, schema_, file_path,
                                                                std::make_shared<const api::Properties>(properties_)));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto reader = std::make_shared<vortex::VortexFormatReader>(
      counting_fs, schema_, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, file.Get<uint64_t>(api::kPropertyFileSize),
      file.Get<uint64_t>(api::kPropertyFooterSize));

  CountingExecutor executor;
  const auto caller_thread = std::this_thread::get_id();
  ASSERT_STATUS_OK(std::move(reader->open_async()).via(&executor).get());

  EXPECT_NE(stats->get_open_thread(), caller_thread);
  EXPECT_EQ(executor.add_count(), 0);
  ASSERT_NE(reader->get_schema(), nullptr);
  EXPECT_EQ(reader->get_schema()->num_fields(), schema_->num_fields());
  ASSERT_AND_ASSIGN(auto row_group_infos, reader->get_chunk_metadatas());
  EXPECT_FALSE(row_group_infos.empty());
}

TEST_P(FormatReaderTest, VortexOpenAsyncReadsUncachedZoneMaps) {
  if (GetParam() != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test vortex only.";
  }
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true"), std::nullopt);

  // Make the footer larger than the default tail read without writing a large data file.
  auto names = schema_->field_names();
  for (auto& name : names) {
    name.append(32 * 1024, 'x');
  }
  ASSERT_AND_ASSIGN(auto batch, test_batch_->RenameColumns(names));
  const auto path = base_path_ + "/async_zones.vortex";
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs_, batch->schema(), path,
                                                                std::make_shared<const api::Properties>(properties_)));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto file, writer->Close());
  const auto full_tail_size = file.Get<uint64_t>(api::kPropertyFooterSize);
  ASSERT_GT(full_tail_size, 64 * 1024);

  CountingExecutor executor;
  int footer_only_reads = 0;
  for (const auto& [tail_size, load_statistics] :
       {std::pair{full_tail_size, true}, std::pair{uint64_t{0}, false}, std::pair{uint64_t{0}, true}}) {
    ASSERT_EQ(
        api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, load_statistics ? "true" : "false"),
        std::nullopt);
    auto reads = std::make_shared<FileSystemReadStats>();
    auto reader = std::make_shared<vortex::VortexFormatReader>(
        std::make_shared<AsyncCountingFileSystem>(fs_, reads), batch->schema(), path,
        std::make_shared<const api::Properties>(properties_), std::vector<std::string>{names.front()},
        file.Get<uint64_t>(api::kPropertyFileSize), tail_size);
    ASSERT_STATUS_OK(reader->open_async().via(&executor).get());
    ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_metadatas());
    ASSERT_FALSE(chunks.empty());
    const auto read_count = reads->async_read_into_count.load();
    if (load_statistics) {
      ASSERT_NE(chunks.front().column_statistics, nullptr);
      EXPECT_TRUE(chunks.front().column_statistics->contains(names.front()));
      EXPECT_TRUE(chunks.front().column_statistics->contains(names[1]));
      EXPECT_TRUE(chunks.front().column_statistics->contains(names[2]));
      if (tail_size == full_tail_size) {
        EXPECT_EQ(read_count, 1);
      } else {
        EXPECT_GT(read_count, footer_only_reads);
      }
    } else {
      EXPECT_EQ(chunks.front().column_statistics, nullptr);
      footer_only_reads = read_count;
    }
  }
}

TEST_P(FormatReaderTest, VortexReadWithRangeAsyncSharesOneHandleAcrossWindows) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test vortex only.";
  }

  const auto file_path = base_path_ + "/async_read_range.vortex";
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs_, schema_, file_path,
                                                                std::make_shared<const api::Properties>(properties_)));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());

  auto stats = std::make_shared<FileSystemReadStats>();
  auto counting_fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
  auto reader = std::make_shared<vortex::VortexFormatReader>(
      counting_fs, schema_, file_path, std::make_shared<const api::Properties>(properties_),
      /*needed_columns=*/std::vector<std::string>{}, file.Get<uint64_t>(api::kPropertyFileSize),
      file.Get<uint64_t>(api::kPropertyFooterSize));

  ASSERT_STATUS_OK(std::move(reader->open_async()).get());
  auto open_count = [&] { return stats->open_path_count.load() + stats->open_info_count.load(); };
  ASSERT_EQ(open_count(), 1);

  // Both the first and cached large-window scans share the small-window reader.
  for (int i = 0; i < 2; ++i) {
    auto range = reader->read_with_range_async(0, test_batch_->num_rows());
    EXPECT_EQ(open_count(), 1);
    auto take = reader->take_async({0});
    ASSERT_AND_ASSIGN(auto stream, std::move(range).get());
    ASSERT_AND_ASSIGN(auto table, stream->ToTable());
    EXPECT_TRUE(table->column(0)->Equals(arrow::ChunkedArray(test_batch_->column(0))));
    ASSERT_AND_ASSIGN(auto first, std::move(take).get());
    EXPECT_TRUE(first->column(0)->Equals(arrow::ChunkedArray(test_batch_->column(0)->Slice(0, 1))));
    EXPECT_EQ(open_count(), 1);
    EXPECT_EQ(stats->close_count.load(), 0);
  }

  reader.reset();
  // The last segment source can be released asynchronously on Tokio.
  ASSERT_TRUE(stats->first_close.try_wait_for(std::chrono::seconds(5)));
  EXPECT_EQ(stats->close_count.load(), 1);
}

TEST_P(FormatReaderTest, VortexOpenAsyncReturnsFailureThroughFuture) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test vortex only.";
  }

  auto reader = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, base_path_ + "/missing.vortex",
                                                             std::make_shared<const api::Properties>(properties_),
                                                             /*needed_columns=*/std::vector<std::string>{});

  auto status = std::move(reader->open_async()).get();
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(status.IsIOError()) << status.ToString();
}

TEST_P(FormatReaderTest, CreateAsyncDefersPlainFormatOpen) {
  const auto& format = GetParam();
  if (format != LOON_FORMAT_PARQUET && format != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test plain formats with native async open only.";
  }

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  ASSERT_EQ(column_groups->size(), 1);
  ASSERT_EQ(column_groups->front()->files.size(), 1);

  auto shared_properties = std::make_shared<const api::Properties>(properties_);
  std::weak_ptr<const api::Properties> weak_properties = shared_properties;
  auto future = FormatReader::create_async(schema_, format, column_groups->front()->files.front(), shared_properties,
                                           /*needed_columns=*/{}, nullptr);
  shared_properties.reset();
  EXPECT_FALSE(weak_properties.expired());
  EXPECT_FALSE(future.isReady());

  CountingExecutor executor;
  ASSERT_AND_ASSIGN(auto reader, std::move(future).via(&executor).get());
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(reader->get_schema(), nullptr);
  EXPECT_EQ(reader->get_schema()->num_fields(), schema_->num_fields());
  EXPECT_GT(executor.add_count(), 0);
  EXPECT_FALSE(weak_properties.expired());
  reader.reset();
  EXPECT_TRUE(weak_properties.expired());
}

TEST_P(FormatReaderTest, TalonStreamSwitchesToOriginAfterOpen) {
  const auto& format = GetParam();
  if (format != LOON_FORMAT_PARQUET && format != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Requires Parquet or Vortex.";
  }

  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("loon-talon-footer-"));
  const auto root = dir->path().ToString();
  api::Properties properties;
  ASSERT_EQ(SetValue(properties, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  ASSERT_AND_ASSIGN(auto root_fs, GetFileSystem(std::make_shared<const api::Properties>(properties)));
  const auto root_observable = std::dynamic_pointer_cast<Observable>(root_fs);
  ASSERT_NE(root_observable, nullptr);
  ASSERT_AND_ASSIGN(auto root_metrics, root_observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(root_metrics, nullptr);
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.bucket_name = "test-bucket";
  config.talon_mode = TalonMode::Full;
  // The unreachable coordinator makes Talon fall back to the real local origin.
  // Its attempt counter still distinguishes footer routing from origin-only reads.
  config.talon_coordinator = "127.0.0.1:0";

  const auto bucket_root = root + "/" + config.bucket_name;
  ASSERT_EQ(SetValue(properties, PROPERTY_FS_ROOT_PATH, bucket_root.c_str()), std::nullopt);
  auto props = std::make_shared<const api::Properties>(std::move(properties));
  ASSERT_AND_ASSIGN(auto origin, GetFileSystem(props));
  ASSERT_STATUS_OK(CreateTestDir(origin, "test"));
  // Vortex's footer read spans at least 64 KiB, and it can cache covered data.
  // Use enough random IDs that a scan of the first row must issue an actual read.
  constexpr std::array<bool, 4> kIdOnly{true, false, false, false};
  ASSERT_AND_ASSIGN(auto read_schema, CreateTestSchema(kIdOnly));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(read_schema, /*start_offset=*/0, /*randdata=*/true,
                                               /*num_rows=*/16384, 0, 0, kIdOnly));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, read_schema));
  auto writer = Writer::create("test", read_schema, std::move(policy), props);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 1);
  ASSERT_EQ(groups->front()->files.size(), 1);
  const auto& file = groups->front()->files.front();
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);
  ASSERT_GT(file_size, 96 * 1024);
  ASSERT_GT(footer_size, 0);
  ASSERT_AND_ASSIGN(auto uri, StorageUri::Parse(file.path));

  const std::vector<std::string> columns{"id"};
  folly::CPUThreadPoolExecutor executor{2};
  for (const bool talon_open_only : {false, true}) {
    SCOPED_TRACE(talon_open_only);
    config.talon_open_only = talon_open_only;
    ASSERT_AND_ASSIGN(auto talon_fs, TalonFileSystemProducer(config, root_fs).Make());
    auto read_fs = std::make_shared<FileSystemProxy>(config.bucket_name, std::move(talon_fs));
    ASSERT_AND_ASSIGN(auto metrics, read_fs->GetMetrics(kTalonMetricsSource));
    ASSERT_NE(metrics, nullptr);
    for (const bool async : {false, true}) {
      SCOPED_TRACE(async);
      std::shared_ptr<FormatReader> reader;
      if (format == LOON_FORMAT_PARQUET) {
        ASSERT_AND_ASSIGN(auto backend, parquet::GetReaderBackend(props));
        if (backend == parquet::Backend::Rust) {
          reader = std::make_shared<parquet::ParquetRustFormatReader>(read_fs, uri.key, props, columns, KeyRetriever{},
                                                                      file_size, footer_size);
        } else {
          reader = std::make_shared<parquet::ParquetFormatReader>(read_fs, uri.key, props, columns, KeyRetriever{},
                                                                  file_size, footer_size);
        }
      } else {
        reader = std::make_shared<vortex::VortexFormatReader>(read_fs, read_schema, uri.key, props, columns, file_size,
                                                              footer_size);
      }
      const auto before_open = metrics->GetReadCount();
      const auto status = async ? reader->open_async().via(&executor).get() : reader->open();
      ASSERT_STATUS_OK(status);
      const auto after_open = metrics->GetReadCount();
      ASSERT_EQ(after_open, before_open + 1);

      const auto origin_before_read = root_metrics->GetReadCount();
      if (format == LOON_FORMAT_VORTEX) {
        // Take and range reads use different windows over the same reader handle.
        ASSERT_AND_ASSIGN(auto first, reader->take_async({0}).via(&executor).get());
        ASSERT_EQ(first->num_rows(), 1);
        EXPECT_TRUE(first->column(0)->Equals(arrow::ChunkedArray(batch->column(0)->Slice(0, 1))));
        EXPECT_EQ(metrics->GetReadCount() == after_open, talon_open_only);
        EXPECT_GT(root_metrics->GetReadCount(), origin_before_read);
      }
      const auto before_range = metrics->GetReadCount();
      const auto count = batch->num_rows();
      ASSERT_AND_ASSIGN(auto batches, async ? reader->read_with_range_async(0, count).via(&executor).get()
                                            : reader->read_with_range(0, count));
      ASSERT_AND_ASSIGN(auto data, batches->ToTable());
      ASSERT_EQ(data->num_columns(), 1);
      EXPECT_TRUE(data->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
      EXPECT_EQ(metrics->GetReadCount() == before_range, talon_open_only);
      EXPECT_GT(root_metrics->GetReadCount(), origin_before_read);
    }
  }
}

TEST_P(FormatReaderTest, RustParquetTalonOpenOnlyAndDisableBeforeOpen) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("loon-rust-talon-footer-"));
  const auto root = dir->path().ToString();
  api::Properties properties;
  ASSERT_EQ(SetValue(properties, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  ASSERT_AND_ASSIGN(auto root_fs, GetFileSystem(std::make_shared<const api::Properties>(properties)));
  const auto root_observable = std::dynamic_pointer_cast<Observable>(root_fs);
  ASSERT_NE(root_observable, nullptr);
  ASSERT_AND_ASSIGN(auto root_metrics, root_observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(root_metrics, nullptr);

  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.bucket_name = "test-bucket";
  config.talon_mode = TalonMode::Full;
  config.talon_coordinator = "127.0.0.1:0";

  const auto bucket_root = root + "/" + config.bucket_name;
  ASSERT_EQ(SetValue(properties, PROPERTY_FS_ROOT_PATH, bucket_root.c_str()), std::nullopt);
  ASSERT_EQ(SetValue(properties, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  auto props = std::make_shared<const api::Properties>(std::move(properties));
  ASSERT_AND_ASSIGN(auto origin, GetFileSystem(props));
  ASSERT_STATUS_OK(CreateTestDir(origin, "test"));

  constexpr std::array<bool, 4> kIdOnly{true, false, false, false};
  ASSERT_AND_ASSIGN(auto read_schema, CreateTestSchema(kIdOnly));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(read_schema, /*start_offset=*/0, /*randdata=*/true,
                                               /*num_rows=*/16384, 0, 0, kIdOnly));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_PARQUET, read_schema));
  auto writer = Writer::create("test", read_schema, std::move(policy), props);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 1);
  ASSERT_EQ(groups->front()->files.size(), 1);
  const auto& file = groups->front()->files.front();
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = file.Get<uint64_t>(api::kPropertyFooterSize);
  ASSERT_GT(file_size, 96 * 1024);
  ASSERT_GT(footer_size, 0);
  ASSERT_AND_ASSIGN(auto uri, StorageUri::Parse(file.path));

  const std::vector<std::string> columns{"id"};
  folly::CPUThreadPoolExecutor executor{2};
  for (const bool talon_open_only : {false, true}) {
    SCOPED_TRACE("talon_open_only=" + std::to_string(talon_open_only));
    config.talon_open_only = talon_open_only;
    ASSERT_AND_ASSIGN(auto talon_fs, TalonFileSystemProducer(config, root_fs).Make());
    auto read_fs = std::make_shared<FileSystemProxy>(config.bucket_name, std::move(talon_fs));
    ASSERT_AND_ASSIGN(auto metrics, read_fs->GetMetrics(kTalonMetricsSource));
    ASSERT_NE(metrics, nullptr);

    // 1. Standard Rust reader: footer goes through Talon; data bypasses Talon iff talon_open_only.
    for (const bool async : {false, true}) {
      SCOPED_TRACE("async=" + std::to_string(async));
      auto reader = std::make_shared<parquet::ParquetRustFormatReader>(read_fs, uri.key, props, columns, KeyRetriever{},
                                                                       file_size, footer_size);
      const auto before_open = metrics->GetReadCount();
      ASSERT_STATUS_OK(async ? reader->open_async().via(&executor).get() : reader->open());
      const auto after_open = metrics->GetReadCount();
      ASSERT_EQ(after_open, before_open + 1);

      const auto origin_before_read = root_metrics->GetReadCount();
      const auto before_range = metrics->GetReadCount();
      ASSERT_AND_ASSIGN(auto batches, async ? reader->read_with_range_async(0, batch->num_rows()).via(&executor).get()
                                            : reader->read_with_range(0, batch->num_rows()));
      ASSERT_AND_ASSIGN(auto data, batches->ToTable());
      ASSERT_EQ(data->num_columns(), 1);
      EXPECT_TRUE(data->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
      EXPECT_EQ(metrics->GetReadCount() == before_range, talon_open_only);
      EXPECT_GT(root_metrics->GetReadCount(), origin_before_read);

      if (talon_open_only && !async) {
        const auto before_clone = metrics->GetReadCount();
        const auto origin_before_clone = root_metrics->GetReadCount();
        ASSERT_AND_ASSIGN(auto cloned, reader->clone_reader());
        ASSERT_AND_ASSIGN(auto cloned_batches, cloned->read_with_range(0, batch->num_rows()));
        ASSERT_AND_ASSIGN(auto cloned_data, cloned_batches->ToTable());
        EXPECT_TRUE(cloned_data->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
        EXPECT_EQ(metrics->GetReadCount(), before_clone);
        EXPECT_GT(root_metrics->GetReadCount(), origin_before_clone);
      }
    }

    // 2. disable_talon_before_open=true (Iceberg positional delete): both footer and data bypass Talon when open_only
    // on both C++ (sync & async) and Rust backends.
    if (talon_open_only) {
      auto cpp_open_props = std::make_shared<api::Properties>(*props);
      ASSERT_EQ(SetValue(*cpp_open_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
      for (const auto& [name, test_props] : std::vector<std::pair<std::string, std::shared_ptr<const api::Properties>>>{
               {"rust", props}, {"cpp", cpp_open_props}}) {
        for (const bool async : {false, true}) {
          SCOPED_TRACE("disable_before_open_" + name + "_async=" + std::to_string(async));
          std::shared_ptr<FormatReader> del_reader;
          if (name == "rust") {
            del_reader = std::make_shared<parquet::ParquetRustFormatReader>(read_fs, uri.key, test_props, columns,
                                                                            KeyRetriever{}, file_size, footer_size,
                                                                            /*disable_talon_before_open=*/true);
          } else {
            del_reader = std::make_shared<parquet::ParquetFormatReader>(read_fs, uri.key, test_props, columns,
                                                                        KeyRetriever{}, file_size, footer_size,
                                                                        /*disable_talon_before_open=*/true);
          }
          const auto before_open = metrics->GetReadCount();
          const auto origin_before_open = root_metrics->GetReadCount();
          ASSERT_STATUS_OK(async ? del_reader->open_async().via(&executor).get() : del_reader->open());
          EXPECT_EQ(metrics->GetReadCount(), before_open);
          EXPECT_GT(root_metrics->GetReadCount(), origin_before_open);

          const auto origin_before_data = root_metrics->GetReadCount();
          ASSERT_AND_ASSIGN(auto batches,
                            async ? del_reader->read_with_range_async(0, batch->num_rows()).via(&executor).get()
                                  : del_reader->read_with_range(0, batch->num_rows()));
          ASSERT_AND_ASSIGN(auto data, batches->ToTable());
          EXPECT_TRUE(data->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
          EXPECT_EQ(metrics->GetReadCount(), before_open);
          EXPECT_GT(root_metrics->GetReadCount(), origin_before_data);
        }
      }
    }
  }
}

TEST_P(FormatReaderTest, TalonFilesystemSuppliesFooterOnly) {
  const auto& format = GetParam();
  if (!IsTalonEnv() || (format != LOON_FORMAT_PARQUET && format != LOON_FORMAT_VORTEX)) {
    GTEST_SKIP() << "Requires Talon with Parquet or Vortex.";
  }
  for (const bool encrypted : {false, true}) {
    SCOPED_TRACE(encrypted);
    auto reader_properties = properties_;
    reader_properties[PROPERTY_FS_TALON_OPEN_ONLY] = true;
    const std::string key(16, 'k');
    KeyRetriever key_retriever;
    if (encrypted) {
      const auto encoded_key = arrow::util::base64_encode(key);
      SetValue(reader_properties, PROPERTY_WRITER_ENC_ENABLE, "true");
      SetValue(reader_properties, PROPERTY_WRITER_ENC_KEY, encoded_key.c_str());
      SetValue(reader_properties, PROPERTY_WRITER_ENC_META, "key-id");
      key_retriever = [key](const std::string&) { return key; };
    }
    auto props = std::make_shared<const api::Properties>(std::move(reader_properties));
    ASSERT_AND_ASSIGN(auto reader_fs, GetFileSystem(props));
    const auto observable = std::dynamic_pointer_cast<Observable>(reader_fs);
    ASSERT_NE(observable, nullptr);
    ASSERT_AND_ASSIGN(auto talon_metrics, observable->GetMetrics(kTalonMetricsSource));
    ASSERT_NE(talon_metrics, nullptr);
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer = Writer::create(base_path_, schema_, std::move(policy), props);
    ASSERT_STATUS_OK(writer->write(test_batch_));
    ASSERT_AND_ASSIGN(auto groups, writer->close());
    ASSERT_EQ(groups->size(), 1);
    ASSERT_EQ(groups->front()->files.size(), 1);
    const auto& file = groups->front()->files.front();
    const std::vector<std::string> columns{"id"};
    const auto read_schema = arrow::schema({schema_->field(0)});
    folly::CPUThreadPoolExecutor executor{2};
    auto verify_data = [&](const std::shared_ptr<FormatReader>& reader, bool async = false) {
      const auto talon_before_read = talon_metrics->GetReadCount();
      const auto count = test_batch_->num_rows();
      ASSERT_AND_ASSIGN(auto batches, async ? reader->read_with_range_async(0, count).via(&executor).get()
                                            : reader->read_with_range(0, count));
      ASSERT_AND_ASSIGN(auto table, batches->ToTable());
      ASSERT_EQ(table->num_columns(), 1);
      EXPECT_TRUE(table->column(0)->Equals(arrow::ChunkedArray(test_batch_->column(0))));
      EXPECT_EQ(talon_metrics->GetReadCount(), talon_before_read);
    };

    auto talon_before_open = talon_metrics->GetReadCount();
    ASSERT_AND_ASSIGN(auto reader, FormatReader::create(read_schema, format, file, props, columns, key_retriever));
    EXPECT_GT(talon_metrics->GetReadCount(), talon_before_open);
    ASSERT_NO_FATAL_FAILURE(verify_data(reader));
    talon_before_open = talon_metrics->GetReadCount();
    ASSERT_AND_ASSIGN(auto clone, reader->clone_reader());
    const bool cpp_encrypted = encrypted && std::dynamic_pointer_cast<parquet::ParquetFormatReader>(reader);
    EXPECT_EQ(talon_metrics->GetReadCount() > talon_before_open, cpp_encrypted);
    ASSERT_NO_FATAL_FAILURE(verify_data(clone));

    talon_before_open = talon_metrics->GetReadCount();
    ASSERT_AND_ASSIGN(
        auto async_reader,
        FormatReader::create_async(read_schema, format, file, props, columns, key_retriever).via(&executor).get());
    EXPECT_GT(talon_metrics->GetReadCount(), talon_before_open);
    ASSERT_NO_FATAL_FAILURE(verify_data(async_reader, !cpp_encrypted));

    auto verify_cached_data = [&]<typename ReaderT>() {
      talon_before_open = talon_metrics->GetReadCount();
      ASSERT_AND_ASSIGN(auto sync_metadata, FormatReader::load_metadata<ReaderT>(file, props, key_retriever));
      EXPECT_GT(talon_metrics->GetReadCount(), talon_before_open);
      talon_before_open = talon_metrics->GetReadCount();
      ASSERT_AND_ASSIGN(auto async_metadata,
                        ReaderT::MetaTrait::load_metadata_async(file, props, key_retriever).via(&executor).get());

      EXPECT_GT(talon_metrics->GetReadCount(), talon_before_open);
      talon_before_open = talon_metrics->GetReadCount();
      ASSERT_AND_ASSIGN(auto cached,
                        FormatReader::create_from_metadata<ReaderT>(sync_metadata, file, read_schema, columns, ""));
      EXPECT_EQ(talon_metrics->GetReadCount(), talon_before_open);
      ASSERT_NO_FATAL_FAILURE(verify_data(cached));
      talon_before_open = talon_metrics->GetReadCount();
      ASSERT_AND_ASSIGN(auto async_cached,
                        ReaderT::MetaTrait::create_from_metadata_async(async_metadata, file, read_schema, columns, "")
                            .via(&executor)
                            .get());
      EXPECT_EQ(talon_metrics->GetReadCount(), talon_before_open);
      ASSERT_NO_FATAL_FAILURE(verify_data(async_cached, !cpp_encrypted));
    };
    if (format == LOON_FORMAT_PARQUET) {
      ASSERT_AND_ASSIGN(auto backend, parquet::GetReaderBackend(props));
      if (backend == parquet::Backend::Rust) {
        ASSERT_NO_FATAL_FAILURE(verify_cached_data.template operator()<parquet::ParquetRustFormatReader>());
      } else {
        ASSERT_NO_FATAL_FAILURE(verify_cached_data.template operator()<parquet::ParquetFormatReader>());
      }
    } else {
      ASSERT_NO_FATAL_FAILURE(verify_cached_data.template operator()<vortex::VortexFormatReader>());
    }
  }
}

TEST_P(FormatReaderTest, ParquetLoadMetadataAsyncUsesCallerExecutor) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_PARQUET, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  const auto& file = column_groups->front()->files.front();

  auto cpp_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto future = parquet::ParquetFormatReader::MetaTrait::load_metadata_async(file, cpp_props, nullptr);
  EXPECT_FALSE(future.isReady());

  CountingExecutor executor;
  ASSERT_AND_ASSIGN(auto metadata, std::move(future).via(&executor).get());
  ASSERT_NE(metadata, nullptr);
  ASSERT_NE(metadata->file_schema, nullptr);
  ASSERT_FALSE(metadata->row_group_infos.empty());
  EXPECT_NE(metadata->row_group_infos.front().column_statistics, nullptr);
  EXPECT_GT(executor.add_count(), 0);
}

TEST_P(FormatReaderTest, VortexLoadMetadataAsyncUsesTokioOpen) {
  if (GetParam() != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test vortex only.";
  }
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_VORTEX, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  const auto& file = column_groups->front()->files.front();

  auto future = vortex::VortexFormatReader::MetaTrait::load_metadata_async(
      file, std::make_shared<const api::Properties>(properties_), nullptr);
  EXPECT_FALSE(future.isReady());

  CountingExecutor executor;
  ASSERT_AND_ASSIGN(auto metadata, std::move(future).via(&executor).get());
  ASSERT_NE(metadata, nullptr);
  ASSERT_NE(metadata->file_schema, nullptr);
  ASSERT_FALSE(metadata->row_group_infos.empty());
  EXPECT_NE(metadata->row_group_infos.front().column_statistics, nullptr);
  EXPECT_GT(executor.add_count(), 0);
}

TEST_P(FormatReaderTest, VortexCreateFromMetadataAsyncDefersAndAppliesReadState) {
  if (GetParam() != LOON_FORMAT_VORTEX) {
    GTEST_SKIP() << "Test vortex only.";
  }
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_VORTEX, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  const auto& file = column_groups->front()->files.front();
  ASSERT_AND_ASSIGN(auto metadata, FormatReader::load_metadata<vortex::VortexFormatReader>(
                                       file, std::make_shared<const api::Properties>(properties_), nullptr));
  ASSERT_FALSE(metadata->row_group_infos.empty());
  const auto cached_statistics = metadata->row_group_infos.front().column_statistics;
  ASSERT_NE(cached_statistics, nullptr);
  ASSERT_TRUE(cached_statistics->contains("id"));
  ASSERT_NE(cached_statistics->at("id").min, nullptr);

  auto id_schema = arrow::schema({schema_->field(0)});
  auto future = vortex::VortexFormatReader::MetaTrait::create_from_metadata_async(std::move(metadata), file, id_schema,
                                                                                  {"id"}, "id > 1000000");
  EXPECT_FALSE(future.isReady());

  CountingExecutor executor;
  ASSERT_AND_ASSIGN(auto reader, std::move(future).via(&executor).get());
  EXPECT_GT(executor.add_count(), 0);

  ASSERT_AND_ASSIGN(auto chunk_metadatas, reader->get_chunk_metadatas());
  ASSERT_FALSE(chunk_metadatas.empty());
  EXPECT_EQ(chunk_metadatas.front().column_statistics, cached_statistics);

  ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
  EXPECT_EQ(batch->num_rows(), 0);
  ASSERT_EQ(batch->num_columns(), 1);
  EXPECT_EQ(batch->schema()->field(0)->name(), "id");
}

TEST_P(FormatReaderTest, TestReadWithRange) {
  std::string format = GetParam();
  ASSERT_AND_ASSIGN(auto two_cols_schema, CreateTestSchema(std::array<bool, 4>{true, false, false, true}));
  ASSERT_AND_ASSIGN(auto id_schema, CreateTestSchema(std::array<bool, 4>{true, false, false, false}));

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, two_cols_schema));
  auto writer = Writer::create(base_path_, two_cols_schema, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));

  ASSERT_AND_ASSIGN(
      auto rb_2560_rows,
      CreateTestData(two_cols_schema /* schema */, 0, false /* randdata */, 2560 /* num_rows */, 1024 /* vector_dim */,
                     0 /* str_length */, std::array<bool, 4>{true, false, false, true} /*needed_columns */));
  ASSERT_OK(writer->write(rb_2560_rows));
  ASSERT_OK(writer->flush());

  auto cgs_result = writer->close();

  ASSERT_TRUE(cgs_result.ok()) << cgs_result.status().ToString();
  auto cgs = std::move(cgs_result).ValueOrDie();
  auto cg = std::find_if(cgs->begin(), cgs->end(),
                         [](const std::shared_ptr<api::ColumnGroup>& cg) { return cg->columns[0] == "id"; });
  ASSERT_NE(cg, cgs->end());
  ASSERT_EQ((*cg)->files.size(), 1);

  ASSERT_AND_ASSIGN(auto format_reader, FormatReader::create(id_schema, format, (*cg)->files[0],
                                                             std::make_shared<const api::Properties>(properties_),
                                                             std::vector<std::string>{"id"}, nullptr));

  for (int i = 0; i < 10; ++i) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis1(0, 2560 - 1);
    int start = dis1(gen);
    std::uniform_int_distribution<> dis2(start + 1, 2560);
    int end = dis2(gen);

    ASSERT_AND_ASSIGN(auto rb_reader, format_reader->read_with_range(start, end));
    ASSERT_AND_ASSIGN(auto rbs, rb_reader->ToRecordBatches());
    ASSERT_AND_ASSIGN(auto rb, arrow::ConcatenateRecordBatches(rbs));
    // verify rb
    ASSERT_EQ(end - start, rb->num_rows());
    ASSERT_EQ(1, rb->num_columns());

    ASSERT_EQ(arrow::Type::INT64, rb->column(0)->type_id());
    auto i64array = std::dynamic_pointer_cast<arrow::Int64Array>(rb->column(0));
    for (size_t i = 0; i < rb->num_rows(); i++) {
      ASSERT_EQ(i64array->Value(i), (int64_t)(start + i));
    }
  }
}

#ifdef BUILD_WITH_FIU
TEST_P(FormatReaderTest, S3FilesystemWriterCloseFailureShouldPropagate) {
  std::string format = GetParam();
  if (format == LOON_FORMAT_LANCE_TABLE) {
    GTEST_SKIP() << "Test parquet and vortex only.";
  }

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  const auto is_s3_provider =
      fs_config.cloud_provider == kCloudProviderAWS || fs_config.cloud_provider == kCloudProviderAliyun ||
      fs_config.cloud_provider == kCloudProviderTencent || fs_config.cloud_provider == kCloudProviderHuawei;
  if (fs_config.storage_type != "remote" || !is_s3_provider) {
    GTEST_SKIP() << "Test requires S3-backed remote filesystem.";
  }

  const char* fault_keys[] = {
      FIUKEY_S3FS_WRITER_WRITE_FAIL,
      FIUKEY_S3FS_WRITER_FLUSH_FAIL,
      FIUKEY_S3FS_WRITER_CLOSE_FAIL,
  };

  ASSERT_EQ(0, InitFiuOnce());
  for (const auto* fault_key : fault_keys) {
    SCOPED_TRACE(fault_key);
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
    auto writer = Writer::create(base_path_ + "/" + fault_key, schema_, std::move(policy),
                                 std::make_shared<const api::Properties>(properties_));
    ASSERT_OK(writer->write(test_batch_));

    ScopedFiuFault fault(fault_key);
    ASSERT_EQ(0, fault.enable_result());
    auto close_result = writer->close();
    EXPECT_FALSE(close_result.ok()) << "Writer::close unexpectedly succeeded after filesystem fault " << fault_key
                                    << " for format=" << format;
  }
}

TEST_P(FormatReaderTest, S3FilesystemReaderFailureShouldPropagate) {
  std::string format = GetParam();
  if (format == LOON_FORMAT_LANCE_TABLE) {
    GTEST_SKIP() << "Test parquet and vortex only.";
  }

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  const auto is_s3_provider =
      fs_config.cloud_provider == kCloudProviderAWS || fs_config.cloud_provider == kCloudProviderAliyun ||
      fs_config.cloud_provider == kCloudProviderTencent || fs_config.cloud_provider == kCloudProviderHuawei;
  if (fs_config.storage_type != "remote" || !is_s3_provider) {
    GTEST_SKIP() << "Test requires S3-backed remote filesystem.";
  }

  ASSERT_EQ(0, InitFiuOnce());

  if (format == LOON_FORMAT_PARQUET) {
    const std::string raw_path = base_path_ + "/reader-fiu-raw";
    const std::string raw_data = "reader-fiu";
    ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(raw_path));
    ASSERT_STATUS_OK(sink->Write(raw_data.data(), raw_data.size()));
    ASSERT_STATUS_OK(sink->Close());

    {
      ASSERT_AND_ASSIGN(auto input, fs_->OpenInputFile(raw_path));
      ScopedFiuFault fault(FIUKEY_S3FS_READER_READ_FAIL);
      ASSERT_EQ(0, fault.enable_result());
      auto read_result = input->Read(1);
      EXPECT_FALSE(read_result.ok()) << "Read unexpectedly succeeded after filesystem fault "
                                     << FIUKEY_S3FS_READER_READ_FAIL;
    }

    {
      ASSERT_AND_ASSIGN(auto input, fs_->OpenInputFile(raw_path));
      ScopedFiuFault fault(FIUKEY_S3FS_READER_READAT_FAIL);
      ASSERT_EQ(0, fault.enable_result());
      auto read_result = input->ReadAt(0, 1);
      EXPECT_FALSE(read_result.ok()) << "ReadAt unexpectedly succeeded after filesystem fault "
                                     << FIUKEY_S3FS_READER_READAT_FAIL;
    }

    return;
  }

  ASSERT_AND_ASSIGN(auto id_schema, CreateTestSchema(std::array<bool, 4>{true, false, false, false}));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer = Writer::create(base_path_ + "/reader-fiu-" + format, schema_, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  auto cg = std::find_if(cgs->begin(), cgs->end(),
                         [](const std::shared_ptr<api::ColumnGroup>& cg) { return cg->columns[0] == "id"; });
  ASSERT_NE(cg, cgs->end());
  ASSERT_EQ((*cg)->files.size(), 1);

  ScopedFiuFault fault(FIUKEY_S3FS_READER_READAT_FAIL);
  ASSERT_EQ(0, fault.enable_result());
  try {
    auto format_reader_result =
        FormatReader::create(id_schema, format, (*cg)->files[0], std::make_shared<const api::Properties>(properties_),
                             std::vector<std::string>{"id"}, nullptr);
    EXPECT_FALSE(format_reader_result.ok()) << "FormatReader::create unexpectedly succeeded after filesystem fault "
                                            << FIUKEY_S3FS_READER_READAT_FAIL << " for format=" << format;
  } catch (const std::exception& e) {
    FAIL() << "FormatReader::create threw instead of returning status after filesystem fault "
           << FIUKEY_S3FS_READER_READAT_FAIL << " for format=" << format << ": " << e.what();
  }
}
#endif

TEST_P(FormatReaderTest, ReadWithRangeReaderOutlivesFormatReader) {
  std::string format = GetParam();
  if (format == LOON_FORMAT_LANCE_TABLE && IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  // The range reader must keep its backend state alive for every format, not
  // only Parquet.
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
  auto writer =
      Writer::create(base_path_, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer->write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  ASSERT_FALSE(column_groups->empty());
  ASSERT_FALSE(column_groups->at(0)->files.empty());
  ASSERT_AND_ASSIGN(auto id_schema, CreateTestSchema(std::array<bool, 4>{true, false, false, false}));

  std::shared_ptr<arrow::RecordBatchReader> rb_reader;
  {
    std::shared_ptr<FormatReader> format_reader;
    ASSERT_AND_ASSIGN(format_reader, FormatReader::create(id_schema, format, column_groups->at(0)->files[0],
                                                          std::make_shared<const api::Properties>(properties_),
                                                          std::vector<std::string>{"id"}, nullptr));
    ASSERT_AND_ASSIGN(rb_reader, format_reader->read_with_range(1, 4));
  }

  ASSERT_AND_ASSIGN(auto rbs, rb_reader->ToRecordBatches());
  ASSERT_AND_ASSIGN(auto rb, arrow::ConcatenateRecordBatches(rbs));
  ASSERT_EQ(3, rb->num_rows());
  ASSERT_EQ(1, rb->num_columns());
  auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(rb->column(0));
  ASSERT_NE(nullptr, id_array);
  EXPECT_EQ(1, id_array->Value(0));
  EXPECT_EQ(2, id_array->Value(1));
  EXPECT_EQ(3, id_array->Value(2));
}

TEST_P(FormatReaderTest, ParquetCreateFromMetadataReappliesProjection) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);

  ASSERT_AND_ASSIGN(auto two_cols_schema, CreateTestSchema(std::array<bool, 4>{true, false, true, false}));
  ASSERT_AND_ASSIGN(auto two_cols_batch, CreateTestData(two_cols_schema, 0, false, 10, 4, 50,
                                                        std::array<bool, 4>{true, false, true, false}));

  const auto file_path = base_path_ + "/cached_projection.parquet";
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(file_path));
  ASSERT_AND_ASSIGN(auto parquet_writer,
                    ::parquet::arrow::FileWriter::Open(*two_cols_schema, arrow::default_memory_pool(), sink));
  ASSERT_STATUS_OK(parquet_writer->NewBufferedRowGroup());
  ASSERT_STATUS_OK(parquet_writer->WriteRecordBatch(*two_cols_batch));
  ASSERT_STATUS_OK(parquet_writer->Close());
  ASSERT_STATUS_OK(sink->Close());

  api::ColumnGroupFile file{.path = file_path, .start_index = 0, .end_index = two_cols_batch->num_rows()};
  ASSERT_AND_ASSIGN(auto metadata, FormatReader::load_metadata<parquet::ParquetFormatReader>(
                                       file, std::make_shared<const api::Properties>(properties_), nullptr));
  auto id_metadata = metadata;
  auto value_metadata = metadata;
  ASSERT_EQ(id_metadata.get(), value_metadata.get());
  ASSERT_EQ(metadata->row_group_infos.size(), 1);
  EXPECT_FALSE(metadata->row_group_infos[0].read_size.has_value());
  const auto& cached_statistics = metadata->row_group_infos[0].column_statistics;
  ASSERT_NE(cached_statistics, nullptr);
  ASSERT_EQ(cached_statistics->size(), 2);
  ASSERT_NE(cached_statistics->at("id").min, nullptr);
  ASSERT_NE(cached_statistics->at("value").min, nullptr);

  ASSERT_AND_ASSIGN(auto id_reader, FormatReader::create_from_metadata<parquet::ParquetFormatReader>(
                                        id_metadata, file, two_cols_schema, {"id"}, ""));
  ASSERT_AND_ASSIGN(auto id_batch, id_reader->get_chunk(0));
  ASSERT_EQ(id_batch->num_rows(), two_cols_batch->num_rows());
  ASSERT_EQ(id_batch->num_columns(), 1);
  ASSERT_EQ(id_batch->schema()->field(0)->name(), "id");
  auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(id_batch->column(0));
  ASSERT_NE(id_array, nullptr);
  for (int64_t i = 0; i < id_batch->num_rows(); ++i) {
    ASSERT_EQ(id_array->Value(i), i);
  }

  ASSERT_AND_ASSIGN(auto value_reader, FormatReader::create_from_metadata<parquet::ParquetFormatReader>(
                                           value_metadata, file, two_cols_schema, {"value"}, ""));
  ASSERT_AND_ASSIGN(auto value_batch, value_reader->get_chunk(0));
  ASSERT_EQ(value_batch->num_rows(), two_cols_batch->num_rows());
  ASSERT_EQ(value_batch->num_columns(), 1);
  ASSERT_EQ(value_batch->schema()->field(0)->name(), "value");
  ASSERT_AND_ASSIGN(auto id_infos, id_reader->get_chunk_metadatas());
  ASSERT_AND_ASSIGN(auto value_infos, value_reader->get_chunk_metadatas());
  ASSERT_EQ(id_infos.size(), 1);
  ASSERT_EQ(value_infos.size(), 1);
  EXPECT_EQ(id_infos[0].column_statistics, cached_statistics);
  EXPECT_EQ(value_infos[0].column_statistics, cached_statistics);
  ASSERT_AND_ASSIGN(auto raw_file, fs_->OpenInputFile(file_path));
  auto raw_reader = ::parquet::ParquetFileReader::Open(raw_file);
  const auto row_group = raw_reader->metadata()->RowGroup(0);
  EXPECT_EQ(id_infos[0].read_size, row_group->ColumnChunk(0)->total_compressed_size());
  EXPECT_EQ(value_infos[0].read_size, row_group->ColumnChunk(1)->total_compressed_size());
  // Readers with another projection must not overwrite this reader's sizes.
  ASSERT_AND_ASSIGN(auto id_infos_again, id_reader->get_chunk_metadatas());
  EXPECT_EQ(id_infos_again[0].read_size, id_infos[0].read_size);
  EXPECT_FALSE(metadata->row_group_infos[0].read_size.has_value());
  ASSERT_AND_ASSIGN(auto cloned_reader, id_reader->clone_reader());
  ASSERT_AND_ASSIGN(auto cloned_infos, cloned_reader->get_chunk_metadatas());
  ASSERT_EQ(cloned_infos.size(), id_infos.size());
  EXPECT_EQ(cloned_infos[0].read_size, id_infos[0].read_size);
  auto value_array = std::dynamic_pointer_cast<arrow::DoubleArray>(value_batch->column(0));
  ASSERT_NE(value_array, nullptr);
  for (int64_t i = 0; i < value_batch->num_rows(); ++i) {
    ASSERT_DOUBLE_EQ(value_array->Value(i), i * 1.5);
  }
}

TEST_P(FormatReaderTest, ParquetCreateFromMetadataSharesParsedMetadata) {
  std::string format = GetParam();
  if (format != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }

  const auto file_path = base_path_ + "/shared_metadata.parquet";
  StorageConfig config;
  ASSERT_AND_ASSIGN(auto writer, parquet::ParquetFileWriter::Make(schema_, fs_, file_path, config));
  ASSERT_STATUS_OK(writer->Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());
  ASSERT_GT(file.Get<uint64_t>(api::kPropertyFileSize), 0);
  ASSERT_GT(file.Get<uint64_t>(api::kPropertyFooterSize), 0);

  auto verify_shared_metadata = [&]<typename ReaderT>(const auto& get_shared_ptr) {
    ASSERT_AND_ASSIGN(auto metadata, FormatReader::load_metadata<ReaderT>(
                                         file, std::make_shared<const api::Properties>(properties_), nullptr));
    ASSERT_NE(nullptr, get_shared_ptr(metadata));
    const auto metadata_ref_count = get_shared_ptr(metadata).use_count();

    ASSERT_AND_ASSIGN(auto first_reader,
                      FormatReader::create_from_metadata<ReaderT>(metadata, file, schema_, {"id"}, ""));
    ASSERT_AND_ASSIGN(auto second_reader,
                      FormatReader::create_from_metadata<ReaderT>(metadata, file, schema_, {"value"}, ""));

    ASSERT_GE(get_shared_ptr(metadata).use_count(), metadata_ref_count + 2);

    ASSERT_AND_ASSIGN(auto first_batch, first_reader->get_chunk(0));
    ASSERT_AND_ASSIGN(auto second_batch, second_reader->get_chunk(0));
    ASSERT_EQ(first_batch->num_columns(), 1);
    ASSERT_EQ(second_batch->num_columns(), 1);
    ASSERT_EQ(first_batch->schema()->field(0)->name(), "id");
    ASSERT_EQ(second_batch->schema()->field(0)->name(), "value");
  };

  ASSERT_NO_FATAL_FAILURE(verify_shared_metadata.template operator()<parquet::ParquetFormatReader>(
      [](const auto& metadata) -> const auto& { return metadata->payload.parquet_metadata; }));
  ASSERT_NO_FATAL_FAILURE(verify_shared_metadata.template operator()<parquet::ParquetRustFormatReader>(
      [](const auto& metadata) -> const auto& { return metadata->payload.rust_metadata; }));
}

TEST_P(FormatReaderTest, ParquetCreateFromMetadataReusesFooter) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Test parquet only.";
  }
  using Trait = parquet::ParquetFormatReader::MetaTrait;
  const auto props = std::make_shared<const api::Properties>(properties_);
  const auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  const std::string key(16, 'k');
  const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  arrow::Int64Builder b;
  ASSERT_STATUS_OK(b.AppendValues({10, 20, 30}));
  ASSERT_AND_ASSIGN(auto values, b.Finish());
  const auto batch = arrow::RecordBatch::Make(schema, 3, {values});
  folly::CPUThreadPoolExecutor executor(2);
  for (const bool keyed : {false, true}) {
    for (const bool large_footer : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "keyed=" << keyed << " large_footer=" << large_footer);
      const auto path = base_path_ + "/cached_" + std::to_string(keyed) + std::to_string(large_footer) + ".parquet";
      ::parquet::WriterProperties::Builder writer_props;
      // Exercise independent column keys as well as uniform encryption.
      const bool separate_key = keyed && large_footer;
      const std::string column_key(16, 'c');
      KeyRetriever retriever;
      if (keyed) {
        ::parquet::FileEncryptionProperties::Builder encryption(key);
        if (separate_key) {
          ::parquet::ColumnEncryptionProperties::Builder column("id");
          encryption.encrypted_columns({{"id", column.key(column_key)->key_metadata("column")->build()}});
        }
        writer_props.encryption(encryption.footer_key_metadata("id")->build());
        retriever = [key, column_key](const std::string& id) { return id == "column" ? column_key : key; };
      }
      ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(path));
      ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink,
                                                                        writer_props.build()));
      if (large_footer) {
        // Force Arrow to read beyond its initial 64 KiB suffix.
        ASSERT_STATUS_OK(writer->AddKeyValueMetadata(arrow::key_value_metadata({"pad"}, {std::string(96000, 'x')})));
      }
      ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
      if (separate_key) {
        ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
        ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
      }
      ASSERT_STATUS_OK(writer->Close());
      ASSERT_STATUS_OK(sink->Close());
      ASSERT_AND_ASSIGN(auto info, fs_->GetFileInfo(path));
      ASSERT_AND_ASSIGN(auto input, fs_->OpenInputFile(path));
      ASSERT_AND_ASSIGN(auto trailer, input->ReadAt(info.size() - 8, 8));
      ASSERT_EQ(trailer->size(), 8);
      const auto footer_size = arrow::util::SafeLoadAs<uint32_t>(trailer->data()) + 8;
      const auto rows = batch->num_rows() * (separate_key ? 2 : 1);
      for (const bool known_size : {false, true}) {
        api::ColumnGroupFile file{path, 0, rows};
        if (known_size) {
          file.properties[api::kPropertyFileSize] = std::to_string(info.size());
          file.properties[api::kPropertyFooterSize] = std::to_string(footer_size);
        } else if (large_footer) {
          file.properties[api::kPropertyFooterSize] = "8";
        }
        for (const bool async_load : {false, true}) {
          SCOPED_TRACE(::testing::Message() << "known_size=" << known_size << " async_load=" << async_load);
          const auto before_load = metrics->GetReadCount();
          ASSERT_AND_ASSIGN(auto snapshot, async_load
                                               ? Trait::load_metadata_async(file, props, retriever).via(&executor).get()
                                               : Trait::load_metadata(file, props, retriever));
          if (keyed && !IsCloudEnv()) {
            // Arrow must decrypt from the prefetched bytes, including on the first open.
            EXPECT_EQ(metrics->GetReadCount() - before_load, large_footer && !known_size ? 2 : 1);
          }
          EXPECT_EQ(snapshot->payload.file_size, static_cast<uint64_t>(info.size()));
          EXPECT_EQ(snapshot->payload.has_column_keys, separate_key);
          EXPECT_EQ(snapshot->payload.footer_buffer != nullptr, keyed);
          EXPECT_EQ(snapshot->payload.parquet_metadata != nullptr, !keyed);
          auto metadata = std::make_shared<Trait::Metadata>(*snapshot);
          if (separate_key && async_load && known_size) {
            // A cached footer still needs column keys on reopen and during decoding.
            std::atomic<int> calls{0};
            int fail_at = 1;
            metadata->payload.key_retriever = [&](const std::string& id) {
              if (id == "column" && ++calls == fail_at) {
                throw milvus::SegcoreError(milvus::StorageTransientError, "column key unavailable");
              }
              return retriever(id);
            };
            auto check_error = [](const arrow::Status& status) {
              EXPECT_TRUE(status.IsIOError()) << status;
              EXPECT_EQ(ToSegcoreError(status).get_error_code(), milvus::StorageTransientError);
              EXPECT_NE(status.message().find("column key unavailable"), std::string::npos);
            };
            auto reopen = [&] {
              return Trait::create_from_metadata_async(metadata, file, schema, {"id"}, "").via(&executor).get();
            };
            check_error(reopen().status());
            fail_at = 0;
            ASSERT_AND_ASSIGN(auto keyed_reader, reopen());
            fail_at = 1;
            calls = 0;
            check_error(keyed_reader->get_rg_column_memsz(0).status());
            // Fail each lookup in turn without hard-coding Arrow's call count.
            // In particular, WhenBuffered runs inside a callback for the second group.
            auto take = [&] {
              calls = 0;
              return keyed_reader->take_async({0, rows - 1}).via(&executor).get(std::chrono::seconds(5));
            };
            fail_at = 0;
            ASSERT_AND_ASSIGN(auto table, take());
            ASSERT_EQ(table->num_rows(), 2);
            const int lookups = calls;
            ASSERT_GT(lookups, 0);
            for (fail_at = 1; fail_at <= lookups; ++fail_at) {
              SCOPED_TRACE(fail_at);
              check_error(take().status());
            }
            metadata->payload.key_retriever = retriever;
          }
          auto stats = std::make_shared<FileSystemReadStats>();
          metadata->payload.fs = std::make_shared<AsyncCountingFileSystem>(fs_, stats);
          const auto reads = metrics->GetReadCount();
          auto first = Trait::create_from_metadata_async(metadata, file, schema, {"id"}, "").via(&executor);
          ASSERT_AND_ASSIGN(auto second, Trait::create_from_metadata(metadata, file, schema, {"id"}, ""));
          ASSERT_AND_ASSIGN(auto reader, std::move(first).get());
          EXPECT_EQ(reader->get_schema(), snapshot->file_schema);
          // The reader must still be clonable after the cache releases the snapshot.
          metadata.reset();
          snapshot.reset();
          second.reset();
          ASSERT_AND_ASSIGN(auto clone, reader->clone_reader());
          // New handles use the resolved size and must not fetch the footer again.
          EXPECT_EQ(stats->open_path_count, 0);
          EXPECT_EQ(stats->open_info_count, 3);
          EXPECT_EQ(metrics->GetReadCount(), reads);
          reader.reset();
          // Destroying another reader must not wipe this reader's decryption keys.
          ASSERT_AND_ASSIGN(auto chunk, clone->get_chunk(0));
          EXPECT_TRUE(chunk->Equals(*batch));
        }
      }
    }
  }
}

TEST_P(FormatReaderTest, NestedProjectionPreservesTopLevelColumns) {
  std::string format = GetParam();
  auto field_metadata = [](const std::string& field_id) {
    return arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {field_id});
  };

  auto profile_type =
      arrow::struct_({arrow::field("score", arrow::int32(), false), arrow::field("label", arrow::utf8(), false)});
  auto event_type =
      arrow::struct_({arrow::field("code", arrow::int32(), false), arrow::field("message", arrow::utf8(), false)});
  auto events_type = arrow::list(arrow::field("item", event_type, false));
  auto nested_schema = arrow::schema({
      arrow::field("id", arrow::int64(), false, field_metadata("0")),
      arrow::field("profile", profile_type, false, field_metadata("1")),
      arrow::field("events", events_type, false, field_metadata("2")),
      arrow::field("note", arrow::utf8(), false, field_metadata("3")),
  });

  arrow::Int64Builder id_builder;
  ASSERT_STATUS_OK(id_builder.AppendValues({0, 1, 2, 3}));
  ASSERT_AND_ASSIGN(auto ids, id_builder.Finish());

  arrow::Int32Builder score_builder;
  ASSERT_STATUS_OK(score_builder.AppendValues({10, 20, 30, 40}));
  ASSERT_AND_ASSIGN(auto scores, score_builder.Finish());
  arrow::StringBuilder label_builder;
  ASSERT_STATUS_OK(label_builder.AppendValues({"cold", "warm", "hot", "peak"}));
  ASSERT_AND_ASSIGN(auto labels, label_builder.Finish());
  auto profiles =
      std::make_shared<arrow::StructArray>(profile_type, 4, std::vector<std::shared_ptr<arrow::Array>>{scores, labels});

  arrow::Int32Builder event_code_builder;
  ASSERT_STATUS_OK(event_code_builder.AppendValues({1, 2, 3, 4, 5}));
  ASSERT_AND_ASSIGN(auto event_codes, event_code_builder.Finish());
  arrow::StringBuilder event_message_builder;
  ASSERT_STATUS_OK(event_message_builder.AppendValues({"created", "queued", "running", "done", "archived"}));
  ASSERT_AND_ASSIGN(auto event_messages, event_message_builder.Finish());
  auto event_values = std::make_shared<arrow::StructArray>(
      event_type, 5, std::vector<std::shared_ptr<arrow::Array>>{event_codes, event_messages});
  arrow::Int32Builder event_offsets_builder;
  ASSERT_STATUS_OK(event_offsets_builder.AppendValues({0, 2, 3, 3, 5}));
  ASSERT_AND_ASSIGN(auto event_offsets, event_offsets_builder.Finish());
  ASSERT_AND_ASSIGN(auto events, arrow::ListArray::FromArrays(events_type, *event_offsets, *event_values));

  arrow::StringBuilder note_builder;
  ASSERT_STATUS_OK(note_builder.AppendValues({"n0", "n1", "n2", "n3"}));
  ASSERT_AND_ASSIGN(auto notes, note_builder.Finish());

  auto record_batch = arrow::RecordBatch::Make(nested_schema, 4, {ids, profiles, events, notes});

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, nested_schema));
  auto writer = Writer::create(base_path_, nested_schema, std::move(policy),
                               std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(writer->write(record_batch));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());
  ASSERT_EQ(column_groups->size(), 1);
  ASSERT_EQ(column_groups->front()->files.size(), 1);

  if (format == LOON_FORMAT_PARQUET) {
    const auto& file = column_groups->front()->files.front();
    ASSERT_AND_ASSIGN(auto metadata, parquet::ParquetFormatReader::MetaTrait::load_metadata(
                                         file, std::make_shared<const api::Properties>(properties_), nullptr));
    ASSERT_EQ(metadata->row_group_infos.size(), 1);

    ASSERT_AND_ASSIGN(auto uri, StorageUri::Parse(file.path));
    ASSERT_AND_ASSIGN(auto raw_file, fs_->OpenInputFile(uri.key));
    auto raw_reader = ::parquet::ParquetFileReader::Open(raw_file);
    auto parquet_row_group = raw_reader->metadata()->RowGroup(0);
    ASSERT_EQ(parquet_row_group->num_columns(), 6);
    auto leaf_size = [&parquet_row_group](int leaf_column_index) {
      return static_cast<uint64_t>(parquet_row_group->ColumnChunk(leaf_column_index)->total_uncompressed_size());
    };
    const std::vector<uint64_t> top_level_weights = {
        leaf_size(0),
        leaf_size(1) + leaf_size(2),
        leaf_size(3) + leaf_size(4),
        leaf_size(5),
    };
    ASSERT_AND_ASSIGN(auto expected_column_sizes,
                      DistributeMemorySizes(metadata->row_group_infos[0].memory_size, top_level_weights));
    ASSERT_EQ(std::accumulate(expected_column_sizes.begin(), expected_column_sizes.end(), uint64_t{0}),
              metadata->row_group_infos[0].memory_size);

    ASSERT_AND_ASSIGN(auto projected_reader, parquet::ParquetFormatReader::MetaTrait::create_from_metadata(
                                                 metadata, file, nested_schema, std::vector<std::string>{"note"}, ""));
    ASSERT_AND_ASSIGN(auto projected_memory_sizes, projected_reader->get_rg_column_memsz(0));
    ASSERT_EQ(projected_memory_sizes, expected_column_sizes);
  }

  auto assert_batch_equal = [](const std::shared_ptr<arrow::RecordBatch>& actual,
                               const std::shared_ptr<arrow::RecordBatch>& expected) {
    ASSERT_TRUE(actual->Equals(*expected)) << "expected:\n"
                                           << expected->ToString() << "\nactual:\n"
                                           << actual->ToString() << "\nexpected schema:\n"
                                           << expected->schema()->ToString(true) << "\nactual schema:\n"
                                           << actual->schema()->ToString(true);
  };

  const std::vector<std::vector<int>> projection_cases = {
      {0, 1, 2, 3}, {1}, {2}, {3, 2, 1}, {1, 3}, {0, 2},
  };
  for (size_t case_index = 0; case_index < projection_cases.size(); ++case_index) {
    SCOPED_TRACE(::testing::Message() << "projection case " << case_index);

    const auto& projected_field_indices = projection_cases[case_index];
    std::vector<std::string> needed_columns;
    needed_columns.reserve(projected_field_indices.size());
    for (const int field_index : projected_field_indices) {
      needed_columns.emplace_back(nested_schema->field(field_index)->name());
    }

    ASSERT_AND_ASSIGN(auto expected_batch, record_batch->SelectColumns(projected_field_indices));
    ASSERT_AND_ASSIGN(
        auto format_reader,
        FormatReader::create(expected_batch->schema(), format, column_groups->front()->files.front(),
                             std::make_shared<const api::Properties>(properties_), needed_columns, nullptr));

    ASSERT_AND_ASSIGN(auto chunk, format_reader->get_chunk(0));
    assert_batch_equal(chunk, expected_batch);

    ASSERT_AND_ASSIGN(auto chunks, format_reader->get_chunks({0}));
    ASSERT_AND_ASSIGN(auto chunks_batch, arrow::ConcatenateRecordBatches(chunks));
    assert_batch_equal(chunks_batch, expected_batch);

    ASSERT_AND_ASSIGN(auto range_reader, format_reader->read_with_range(1, 3));
    ASSERT_TRUE(range_reader->schema()->Equals(*expected_batch->schema(), false))
        << "expected schema:\n"
        << expected_batch->schema()->ToString(true) << "\nactual schema:\n"
        << range_reader->schema()->ToString(true);
    ASSERT_AND_ASSIGN(auto range_batches, range_reader->ToRecordBatches());
    ASSERT_AND_ASSIGN(auto range_batch, arrow::ConcatenateRecordBatches(range_batches));
    assert_batch_equal(range_batch, expected_batch->Slice(1, 2));
  }

  if (format != LOON_FORMAT_PARQUET) {
    return;
  }

  auto extension_storage_type =
      arrow::struct_({arrow::field("real", arrow::float64(), false), arrow::field("imag", arrow::float64(), false)});
  auto extension_type = std::make_shared<NestedStructExtensionType>(extension_storage_type);
  auto unregister_status = arrow::UnregisterExtensionType(extension_type->extension_name());
  ASSERT_TRUE(unregister_status.ok() || unregister_status.IsKeyError()) << unregister_status.ToString();
  ASSERT_STATUS_OK(arrow::RegisterExtensionType(extension_type));
  ExtensionTypeRegistrationGuard extension_guard(extension_type->extension_name());

  auto extension_schema = arrow::schema({
      arrow::field("id", arrow::int64(), false, field_metadata("0")),
      arrow::field("extension_profile", extension_type, false, field_metadata("1")),
      arrow::field("note", arrow::utf8(), false, field_metadata("2")),
  });
  auto extension_storage_schema = arrow::schema({
      extension_schema->field(0),
      arrow::field("extension_profile", extension_storage_type, false, field_metadata("1")),
      extension_schema->field(2),
  });

  arrow::DoubleBuilder extension_real_builder;
  ASSERT_STATUS_OK(extension_real_builder.AppendValues({1.5, 2.5, 3.5, 4.5}));
  ASSERT_AND_ASSIGN(auto extension_reals, extension_real_builder.Finish());
  arrow::DoubleBuilder extension_imag_builder;
  ASSERT_STATUS_OK(extension_imag_builder.AppendValues({10.5, 20.5, 30.5, 40.5}));
  ASSERT_AND_ASSIGN(auto extension_imags, extension_imag_builder.Finish());
  auto extension_storage = std::make_shared<arrow::StructArray>(
      extension_storage_type, 4, std::vector<std::shared_ptr<arrow::Array>>{extension_reals, extension_imags});
  auto extension_profiles = arrow::ExtensionType::WrapArray(extension_type, extension_storage);

  auto extension_batch = arrow::RecordBatch::Make(extension_schema, 4, {ids, extension_profiles, notes});
  auto extension_storage_batch = arrow::RecordBatch::Make(extension_storage_schema, 4, {ids, extension_storage, notes});

  ASSERT_AND_ASSIGN(auto extension_policy, CreateSinglePolicy(format, extension_schema));
  auto extension_writer = Writer::create(base_path_ + "/extension", extension_schema, std::move(extension_policy),
                                         std::make_shared<const api::Properties>(properties_));
  ASSERT_OK(extension_writer->write(extension_batch));
  ASSERT_AND_ASSIGN(auto extension_column_groups, extension_writer->close());
  ASSERT_EQ(extension_column_groups->size(), 1);
  ASSERT_EQ(extension_column_groups->front()->files.size(), 1);

  const auto& extension_file = extension_column_groups->front()->files.front();
  ASSERT_AND_ASSIGN(auto loaded_metadata,
                    parquet::ParquetFormatReader::MetaTrait::load_metadata(
                        extension_file, std::make_shared<const api::Properties>(properties_), nullptr));
  auto metadata = std::make_shared<parquet::ParquetFormatReader::MetaTrait::Metadata>(*loaded_metadata);

  // The file reader can return the extension column as its storage struct, which is allowed here.
  // This regression is only about projection planning: metadata->file_schema may still contain
  // the logical extension type, so leaf-column expansion must count leaves from storage_type().
  metadata->file_schema = extension_schema;

  const std::vector<int> extension_projected_field_indices = {2, 1};
  const std::vector<std::string> extension_needed_columns = {"note", "extension_profile"};
  ASSERT_AND_ASSIGN(auto extension_expected_logical_batch,
                    extension_batch->SelectColumns(extension_projected_field_indices));
  ASSERT_AND_ASSIGN(auto extension_expected_storage_batch,
                    extension_storage_batch->SelectColumns(extension_projected_field_indices));
  ASSERT_AND_ASSIGN(auto extension_reader, parquet::ParquetFormatReader::MetaTrait::create_from_metadata(
                                               metadata, extension_file, extension_expected_storage_batch->schema(),
                                               extension_needed_columns, ""));

  const auto indexed_path = base_path_ + "/indexed_extension.parquet";
  ASSERT_AND_ASSIGN(auto sink, fs_->OpenOutputStream(indexed_path));
  ASSERT_AND_ASSIGN(
      auto writer_with_schema,
      ::parquet::arrow::FileWriter::Open(*extension_schema, arrow::default_memory_pool(), sink,
                                         ::parquet::WriterProperties::Builder().enable_write_page_index()->build(),
                                         ::parquet::ArrowWriterProperties::Builder().store_schema()->build()));
  ASSERT_STATUS_OK(writer_with_schema->WriteRecordBatch(*extension_batch));
  ASSERT_STATUS_OK(writer_with_schema->Close());
  ASSERT_STATUS_OK(sink->Close());
  auto rust_reader = std::make_shared<parquet::ParquetRustFormatReader>(
      fs_, indexed_path, std::make_shared<const api::Properties>(properties_), extension_needed_columns, nullptr);
  ASSERT_STATUS_OK(rust_reader->open());
  ASSERT_AND_ASSIGN(auto taken, rust_reader->take({1, 3}));
  ASSERT_AND_ASSIGN(auto expected_take,
                    arrow::Table::FromRecordBatches({extension_expected_logical_batch->Slice(1, 1),
                                                     extension_expected_logical_batch->Slice(3, 1)}));
  EXPECT_TRUE(taken->Equals(*expected_take));

  ASSERT_AND_ASSIGN(auto extension_chunk, extension_reader->get_chunk(0));
  if (extension_chunk->schema()->field(1)->type()->id() == arrow::Type::EXTENSION) {
    assert_batch_equal(extension_chunk, extension_expected_logical_batch);
  } else {
    assert_batch_equal(extension_chunk, extension_expected_storage_batch);
  }
}

TEST_P(FormatReaderTest, RustParquetTakeCompactsByteViewsAndDictionaries) {
  if (GetParam() != LOON_FORMAT_PARQUET) {
    GTEST_SKIP() << "Rust Parquet compaction regression applies to Parquet only.";
  }

  constexpr int64_t kRows = 3000;
  constexpr int64_t kPayloadLen = 256;
  constexpr int64_t kTargetRow = 17;

  arrow::StringBuilder str_builder;
  arrow::StringViewBuilder str_view_builder;
  arrow::Int32Builder key_builder;
  std::string expected_val;
  for (int64_t i = 0; i < kRows; ++i) {
    std::string val = "row_" + std::to_string(i) + "_";
    val.resize(kPayloadLen, static_cast<char>('a' + (i % 26)));
    if (i == kTargetRow) {
      expected_val = val;
    }
    ASSERT_STATUS_OK(str_builder.Append(val));
    ASSERT_STATUS_OK(str_view_builder.Append(val));
    ASSERT_STATUS_OK(key_builder.Append(static_cast<int32_t>(i)));
  }

  ASSERT_AND_ASSIGN(auto str_arr, str_builder.Finish());
  ASSERT_AND_ASSIGN(auto str_view_arr, str_view_builder.Finish());
  ASSERT_AND_ASSIGN(auto key_arr, key_builder.Finish());
  auto dict_type = arrow::dictionary(arrow::int32(), arrow::utf8());
  ASSERT_AND_ASSIGN(auto dict_arr, arrow::DictionaryArray::FromArrays(dict_type, key_arr, str_arr));

  auto field_meta = arrow::key_value_metadata({"custom_key"}, {"custom_val"});
  auto schema = arrow::schema({
      arrow::field("str_view", arrow::utf8_view(), true, field_meta),
      arrow::field("dict_str", dict_type, true, field_meta),
  });
  auto batch = arrow::RecordBatch::Make(schema, kRows, {str_view_arr, dict_arr});

  const auto file_path = base_path_ + "/sparse_view_and_dict_compaction.parquet";
  auto writer_props = ::parquet::WriterProperties::Builder()
                          .compression(::parquet::Compression::UNCOMPRESSED)
                          ->disable_dictionary()
                          ->build();
  ASSERT_AND_ASSIGN(auto writer, parquet::RustWriterBridge::Open(fs_, *schema, file_path, *writer_props));
  ASSERT_STATUS_OK(writer->WriteBatch(*batch));
  ASSERT_STATUS_OK(writer->FlushRowGroup());
  ASSERT_AND_ASSIGN(auto sizes, writer->Close(arrow::KeyValueMetadata()));
  ASSERT_GT(sizes.file_size, 0u);

  auto rust_props = std::make_shared<api::Properties>(properties_);
  ASSERT_EQ(api::SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  auto reader =
      std::make_shared<parquet::ParquetRustFormatReader>(fs_, file_path, rust_props, schema->field_names(), nullptr);
  ASSERT_STATUS_OK(reader->open());

  auto payload_bytes = [](const std::shared_ptr<arrow::Array>& array) -> int64_t {
    int64_t total = 0;
    for (size_t i = 2; i < array->data()->buffers.size(); ++i) {
      if (array->data()->buffers[i]) {
        total += array->data()->buffers[i]->size();
      }
    }
    return total;
  };

  auto verify = [&](const std::shared_ptr<arrow::Table>& table, const char* mode) {
    SCOPED_TRACE(mode);
    ASSERT_TRUE(table->schema()->Equals(*schema, /*check_metadata=*/true));
    ASSERT_EQ(table->num_rows(), 1);

    auto out_view = std::static_pointer_cast<arrow::StringViewArray>(table->column(0)->chunk(0));
    EXPECT_EQ(out_view->GetString(0), expected_val);
    EXPECT_EQ(payload_bytes(out_view), kPayloadLen);

    auto out_dict = std::static_pointer_cast<arrow::DictionaryArray>(table->column(1)->chunk(0));
    ASSERT_EQ(out_dict->dictionary()->length(), 1);
    EXPECT_EQ(
        std::static_pointer_cast<arrow::StringArray>(out_dict->dictionary())->GetString(out_dict->GetValueIndex(0)),
        expected_val);
    EXPECT_EQ(payload_bytes(out_dict->dictionary()), kPayloadLen);
  };

  ASSERT_AND_ASSIGN(auto sync_table, reader->take({kTargetRow}));
  verify(sync_table, "take");
  ASSERT_AND_ASSIGN(auto async_table, reader->take_async({kTargetRow}).get());
  verify(async_table, "take_async");
}

INSTANTIATE_TEST_SUITE_P(FormatReaderTestP,
                         FormatReaderTest,
                         ::testing::Values(LOON_FORMAT_PARQUET, LOON_FORMAT_VORTEX, LOON_FORMAT_LANCE_TABLE));

}  // namespace milvus_storage::test
