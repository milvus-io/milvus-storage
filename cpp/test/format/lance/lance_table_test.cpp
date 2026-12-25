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
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <cstdint>

#include <arrow/filesystem/filesystem.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/c/abi.h>
#include <arrow/c/bridge.h>
#include <arrow/api.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/type_fwd.h>
#include <arrow/array.h>
#include <arrow/record_batch.h>
#include <arrow/scalar.h>
#include <arrow/builder.h>
#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/util/io_util.h>
#include <arrow/table.h>
#include <arrow/array/concatenate.h>

#include <boost/filesystem/path.hpp>
#include <boost/filesystem/operations.hpp>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/lance/lance_format.h"
#include "milvus-storage/format/lance/lance_table_writer.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/lance/lance_common.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/transaction/transaction.h"
#include "test_env.h"

namespace milvus_storage {

using namespace lance;

namespace {

class FailingLanceRecordBatchReader final : public arrow::RecordBatchReader {
  public:
  explicit FailingLanceRecordBatchReader(arrow::Status status) : status_(std::move(status)) {}

  std::shared_ptr<arrow::Schema> schema() const override { return arrow::schema({}); }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) override {
    *batch = nullptr;
    return status_;
  }

  arrow::Status Close() override { return status_; }

  private:
  arrow::Status status_;
};

class InjectedFailureRandomAccessFile final : public arrow::io::RandomAccessFile {
  public:
  InjectedFailureRandomAccessFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                  std::shared_ptr<std::atomic<int>> remaining_failures,
                                  arrow::Status failure_status,
                                  int64_t minimum_failure_size)
      : file_(std::move(file)),
        remaining_failures_(std::move(remaining_failures)),
        failure_status_(std::move(failure_status)),
        minimum_failure_size_(minimum_failure_size) {}

  arrow::Status Close() override { return file_->Close(); }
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
  arrow::Result<int64_t> GetSize() override { return file_->GetSize(); }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    if (ShouldFail(nbytes)) {
      return failure_status_;
    }
    return file_->ReadAt(position, nbytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    if (ShouldFail(nbytes)) {
      return failure_status_;
    }
    return file_->ReadAt(position, nbytes);
  }
  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& io_context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    return file_->ReadAsync(io_context, position, nbytes);
  }
  arrow::Status WillNeed(const std::vector<arrow::io::ReadRange>& ranges) override { return file_->WillNeed(ranges); }

  private:
  bool ShouldFail(int64_t nbytes) {
    if (nbytes < minimum_failure_size_) {
      return false;
    }
    auto remaining = remaining_failures_->load(std::memory_order_relaxed);
    while (remaining > 0) {
      if (remaining_failures_->compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::shared_ptr<std::atomic<int>> remaining_failures_;
  arrow::Status failure_status_;
  int64_t minimum_failure_size_;
};

class InjectedFailureFileSystem final : public arrow::fs::SubTreeFileSystem {
  public:
  using arrow::fs::SubTreeFileSystem::OpenInputFile;

  InjectedFailureFileSystem(std::shared_ptr<arrow::fs::FileSystem> filesystem,
                            std::shared_ptr<std::atomic<int>> remaining_failures,
                            arrow::Status failure_status,
                            int64_t minimum_failure_size = 0)
      : arrow::fs::SubTreeFileSystem("", std::move(filesystem)),
        remaining_failures_(std::move(remaining_failures)),
        failure_status_(std::move(failure_status)),
        minimum_failure_size_(minimum_failure_size) {}

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(path));
    return std::make_shared<InjectedFailureRandomAccessFile>(std::move(file), remaining_failures_, failure_status_,
                                                             minimum_failure_size_);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(info));
    return std::make_shared<InjectedFailureRandomAccessFile>(std::move(file), remaining_failures_, failure_status_,
                                                             minimum_failure_size_);
  }

  private:
  std::shared_ptr<std::atomic<int>> remaining_failures_;
  arrow::Status failure_status_;
  int64_t minimum_failure_size_;
};

thread_local bool async_completion_active = false;

class AsyncReaderLifecycleState {
  public:
  void ReaderOpened() {
    std::lock_guard lock(mutex_);
    ++opened_readers_;
    cv_.notify_all();
  }

  void ReadSubmitted() {
    std::lock_guard lock(mutex_);
    ++submitted_reads_;
    cv_.notify_all();
  }

  void ReadCompleted() {
    std::lock_guard lock(mutex_);
    ++completed_reads_;
    cv_.notify_all();
  }

  void ReaderClosed(bool in_completion) {
    std::lock_guard lock(mutex_);
    ++closed_readers_;
    close_in_completion_ |= in_completion;
    cv_.notify_all();
  }

  void ReaderDestroyed(bool in_completion) {
    std::lock_guard lock(mutex_);
    ++destroyed_readers_;
    destroy_in_completion_ |= in_completion;
    cv_.notify_all();
  }

  void AllowCompletions() {
    std::lock_guard lock(mutex_);
    allow_completions_ = true;
    cv_.notify_all();
  }

  size_t PauseCompletions() {
    std::lock_guard lock(mutex_);
    allow_completions_ = false;
    return submitted_reads_;
  }

  void WaitForCompletionPermission() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [this] { return allow_completions_; });
  }

  bool WaitForSubmitted(std::chrono::seconds timeout, size_t previous_reads = 0) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, timeout, [this, previous_reads] { return submitted_reads_ > previous_reads; });
  }

  bool WaitForAllCompletedAndDestroyed(std::chrono::seconds timeout) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, timeout, [this] {
      return submitted_reads_ != 0 && completed_reads_ == submitted_reads_ && opened_readers_ != 0 &&
             closed_readers_ == opened_readers_ && destroyed_readers_ == opened_readers_;
    });
  }

  bool close_in_completion() const {
    std::lock_guard lock(mutex_);
    return close_in_completion_;
  }

  bool destroy_in_completion() const {
    std::lock_guard lock(mutex_);
    return destroy_in_completion_;
  }

  void AddWorker(std::thread worker) {
    std::lock_guard lock(mutex_);
    workers_.emplace_back(std::move(worker));
  }

  void JoinWorkers() {
    std::vector<std::thread> workers;
    {
      std::lock_guard lock(mutex_);
      workers.swap(workers_);
    }
    for (auto& worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::thread> workers_;
  size_t opened_readers_ = 0;
  size_t submitted_reads_ = 0;
  size_t completed_reads_ = 0;
  size_t closed_readers_ = 0;
  size_t destroyed_readers_ = 0;
  bool allow_completions_ = false;
  bool close_in_completion_ = false;
  bool destroy_in_completion_ = false;
};

class CallbackThreadRandomAccessFile final : public arrow::io::RandomAccessFile,
                                             public milvus_storage::NonBlockingRandomAccessFile {
  public:
  CallbackThreadRandomAccessFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                 std::shared_ptr<AsyncReaderLifecycleState> state)
      : file_(std::move(file)), state_(std::move(state)) {
    state_->ReaderOpened();
  }

  ~CallbackThreadRandomAccessFile() override { state_->ReaderDestroyed(async_completion_active); }

  arrow::Status Close() override {
    auto status = file_->Close();
    state_->ReaderClosed(async_completion_active);
    return status;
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
  arrow::Result<int64_t> GetSize() override { return file_->GetSize(); }
  arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(file_->GetSize()); }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    return file_->ReadAt(position, nbytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    return file_->ReadAt(position, nbytes);
  }
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    auto future = arrow::Future<int64_t>::Make();
    auto file = file_;
    auto state = state_;
    auto worker =
        std::thread([file = std::move(file), state = std::move(state), future, position, nbytes, out]() mutable {
          state->ReadSubmitted();
          state->WaitForCompletionPermission();
          auto result = file->ReadAt(position, nbytes, out);
          async_completion_active = true;
          future.MarkFinished(std::move(result));
          async_completion_active = false;
          state->ReadCompleted();
        });
    state_->AddWorker(std::move(worker));
    return future;
  }
  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& io_context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    return file_->ReadAsync(io_context, position, nbytes);
  }
  arrow::Status WillNeed(const std::vector<arrow::io::ReadRange>& ranges) override { return file_->WillNeed(ranges); }

  private:
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::shared_ptr<AsyncReaderLifecycleState> state_;
};

class CallbackThreadFileSystem final : public arrow::fs::SubTreeFileSystem {
  public:
  using arrow::fs::SubTreeFileSystem::OpenInputFile;

  CallbackThreadFileSystem(std::shared_ptr<arrow::fs::FileSystem> filesystem,
                           std::shared_ptr<AsyncReaderLifecycleState> state)
      : arrow::fs::SubTreeFileSystem("", std::move(filesystem)), state_(std::move(state)) {}

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(path));
    return std::make_shared<CallbackThreadRandomAccessFile>(std::move(file), state_);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(info));
    return std::make_shared<CallbackThreadRandomAccessFile>(std::move(file), state_);
  }

  private:
  std::shared_ptr<AsyncReaderLifecycleState> state_;
};

}  // namespace

TEST(LanceBridgeErrorTest, OpenReturnsInvalidStatusForNullFilesystem) {
  auto result = BlockingDataset::Open("file:///does-not-matter", nullptr, {});

  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsInvalid());
}

TEST(LanceBridgeErrorTest, TranslatesDeferredRecordBatchReaderReadNextError) {
  auto inner = std::make_shared<FailingLanceRecordBatchReader>(
      arrow::Status::IOError("__LOON_FFI_ERRCODE__=108; Injected fault"));
  auto reader = internal::WrapLanceRecordBatchReader(std::move(inner));

  std::shared_ptr<arrow::RecordBatch> batch;
  auto status = reader->ReadNext(&batch);

  auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr) << status.ToString();
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientTimeout);
  EXPECT_EQ(status.message().find("__LOON_FFI_ERRCODE__="), std::string::npos);
  EXPECT_NE(status.message().find("Injected fault"), std::string::npos);
}

TEST(LanceBridgeErrorTest, TranslatesDeferredRecordBatchReaderNotSupportedError) {
  auto inner = std::make_shared<FailingLanceRecordBatchReader>(
      arrow::Status::Invalid("__LOON_FFI_ERRCODE__=9; unsupported operation"));
  auto reader = internal::WrapLanceRecordBatchReader(std::move(inner));

  std::shared_ptr<arrow::RecordBatch> batch;
  auto status = reader->ReadNext(&batch);

  EXPECT_TRUE(status.IsNotImplemented()) << status.ToString();
  EXPECT_EQ(status.message().find("__LOON_FFI_ERRCODE__="), std::string::npos);
  EXPECT_NE(status.message().find("unsupported operation"), std::string::npos);
}

TEST(LanceBridgeErrorTest, TranslatesDeferredRecordBatchReaderCloseError) {
  auto inner = std::make_shared<FailingLanceRecordBatchReader>(
      arrow::Status::IOError("__LOON_FFI_ERRCODE__=108; Injected fault"));
  auto reader = internal::WrapLanceRecordBatchReader(std::move(inner));

  auto status = reader->Close();

  auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr) << status.ToString();
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientTimeout);
  EXPECT_EQ(status.message().find("__LOON_FFI_ERRCODE__="), std::string::npos);
  EXPECT_NE(status.message().find("Injected fault"), std::string::npos);
}

TEST(LanceWriterOwnershipTest, RejectedWriterOptionsReleaseBufferedBatches) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, 1));
  std::weak_ptr<arrow::RecordBatch> batch_weak = batch;

  {
    api::Properties properties = {
        {PROPERTY_FS_STORAGE_TYPE, std::string("remote")},
        {PROPERTY_FS_CLOUD_PROVIDER, std::string(kCloudProviderAWS)},
        {PROPERTY_FS_ROLE_ARN, std::string("arn:aws:iam::123456789012:role/test-role")},
    };
    LanceTableWriter writer("unused", schema, std::make_shared<const api::Properties>(properties));
    ASSERT_STATUS_OK(writer.Write(batch));
    batch.reset();

    auto result = writer.Close();
    ASSERT_FALSE(result.ok());
    EXPECT_TRUE(result.status().IsNotImplemented()) << result.status().ToString();
  }

  EXPECT_TRUE(batch_weak.expired());
}

class LanceBasicTest : public ::testing::Test {
  protected:
  struct LanceDataFileVersion {
    uint16_t major;
    uint16_t minor;
  };

  void SetUp() override {
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));

    // For Arrow filesystem operations
    arrow_base_path_ = GetTestBasePath("lance-fragment-test");
    ASSERT_STATUS_OK(DeleteTestDir(fs_, arrow_base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, arrow_base_path_));

    // For Lance, use relative path - BuildLanceBaseUri will be called internally
    base_path_ = arrow_base_path_;

    // Create a simple test schema with field IDs required by packed writer
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema());

    // Create test data
    ASSERT_AND_ASSIGN(test_batch_, CreateTestData(schema_));
  }

  void TearDown() override {
    if (!IsCloudEnv()) {
      ASSERT_STATUS_OK(DeleteTestDir(fs_, arrow_base_path_));
    }
  }

  arrow::Result<LanceDataFileVersion> ReadLanceDataFileVersion() const {
    auto* subtree = dynamic_cast<arrow::fs::SubTreeFileSystem*>(fs_.get());
    if (subtree == nullptr) {
      return arrow::Status::Invalid("Expected a subtree filesystem for local Lance test data");
    }

    const boost::filesystem::path root_path(subtree->base_path());
    const boost::filesystem::path dataset_path = root_path / arrow_base_path_;
    for (boost::filesystem::recursive_directory_iterator it(dataset_path), end; it != end; ++it) {
      if (!boost::filesystem::is_regular_file(it->path()) || it->path().extension() != ".lance") {
        continue;
      }

      const auto file_path = boost::filesystem::relative(it->path(), root_path).generic_string();
      ARROW_ASSIGN_OR_RAISE(auto input, fs_->OpenInputFile(file_path));
      ARROW_ASSIGN_OR_RAISE(auto size, input->GetSize());
      if (size < 8) {
        return arrow::Status::Invalid("Lance data file is too small to contain a version footer: ", file_path);
      }

      ARROW_ASSIGN_OR_RAISE(auto footer, input->ReadAt(size - 8, 8));
      const auto* bytes = footer->data();
      if (footer->size() != 8 || bytes[4] != 'L' || bytes[5] != 'A' || bytes[6] != 'N' || bytes[7] != 'C') {
        return arrow::Status::Invalid("Invalid Lance data file footer: ", file_path);
      }

      return LanceDataFileVersion{
          .major = static_cast<uint16_t>(bytes[0] | (static_cast<uint16_t>(bytes[1]) << 8)),
          .minor = static_cast<uint16_t>(bytes[2] | (static_cast<uint16_t>(bytes[3]) << 8)),
      };
    }

    return arrow::Status::Invalid("No Lance data file found under ", arrow_base_path_);
  }

  struct CloudTakeIops {
    uint64_t total_iops = 0;
    uint64_t peak_one_second_iops = 0;
  };

  void RunCloudWideTableDuplicatedFragmentTake(int64_t column_count,
                                               int64_t row_count,
                                               size_t column_group_file_count,
                                               size_t reader_count,
                                               CloudTakeIops& result);

  protected:
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::string base_path_;        // Lance URI (s3://bucket/path or /tmp/path)
  std::string arrow_base_path_;  // Path for Arrow filesystem operations
  std::shared_ptr<arrow::RecordBatch> test_batch_;
  milvus_storage::api::Properties properties_;
};

class LanceRleStorageVersionTest : public LanceBasicTest,
                                   public ::testing::WithParamInterface<LanceDataStorageFormat> {};

TEST_F(LanceBasicTest, AimdRetriesFfiThrottlingDuringRangeRead) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression test uses an injected local filesystem.";
  }

  api::SetValue(properties_, PROPERTY_FS_LANCE_IO_PARALLELISM, "1");
  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_group_file, writer.Close());
  ASSERT_EQ(column_group_file.end_index, test_batch_->num_rows());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(column_group_file.path));

  auto remaining_failures = std::make_shared<std::atomic<int>>(0);
  auto throttling_fs = std::make_shared<InjectedFailureFileSystem>(
      fs_, remaining_failures,
      MakeExtendError(ExtendStatusCode::StorageTransientThrottling, "Injected throttling", "Injected throttling"));

  LanceTableReader reader(throttling_fs, parsed_uri.first, parsed_uri.second, schema_,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_AND_ASSIGN(auto row_groups, reader.get_chunk_metadatas());
  ASSERT_FALSE(row_groups.empty());

  remaining_failures->store(4, std::memory_order_relaxed);
  auto chunk = reader.get_chunk(0);

  ASSERT_TRUE(chunk.ok()) << chunk.status().ToString();
  EXPECT_EQ(chunk.ValueOrDie()->num_rows(), test_batch_->num_rows());
  EXPECT_EQ(remaining_failures->load(std::memory_order_relaxed), 0);
}

TEST_F(LanceBasicTest, MaterializedReadsTranslateDeferredErrors) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression test uses an injected local filesystem.";
  }

  constexpr int64_t kRows = 32'768;
  api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "32768");
  ASSERT_AND_ASSIGN(auto large_batch, CreateTestData(schema_, 0, false, kRows));
  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(large_batch));
  ASSERT_AND_ASSIGN(auto column_group_file, writer.Close());
  ASSERT_EQ(column_group_file.end_index, large_batch->num_rows());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(column_group_file.path));

  auto remaining_failures = std::make_shared<std::atomic<int>>(0);
  auto failing_fs = std::make_shared<InjectedFailureFileSystem>(
      fs_, remaining_failures,
      MakeExtendError(ExtendStatusCode::StorageTransientTimeout, "Injected read failure", "Injected read failure"),
      4 * 1024);

  auto open_reader = [&]() -> arrow::Result<std::shared_ptr<LanceTableReader>> {
    remaining_failures->store(0, std::memory_order_relaxed);
    auto reader = std::make_shared<LanceTableReader>(failing_fs, parsed_uri.first, parsed_uri.second, schema_,
                                                     std::make_shared<const api::Properties>(properties_));
    ARROW_RETURN_NOT_OK(reader->open());
    return reader;
  };
  auto expect_timeout = [](const arrow::Status& status) {
    ASSERT_FALSE(status.ok());
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr) << status.ToString();
    EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientTimeout);
    EXPECT_EQ(status.message().find("__LOON_FFI_ERRCODE__="), std::string::npos);
  };
  std::vector<int64_t> take_indices(kRows);
  std::iota(take_indices.begin(), take_indices.end(), 0);

  {
    SCOPED_TRACE("get_chunk");
    ASSERT_AND_ASSIGN(auto reader, open_reader());
    remaining_failures->store(1'000, std::memory_order_relaxed);
    expect_timeout(reader->get_chunk(0).status());
  }
  {
    SCOPED_TRACE("get_chunks");
    ASSERT_AND_ASSIGN(auto reader, open_reader());
    remaining_failures->store(1'000, std::memory_order_relaxed);
    expect_timeout(reader->get_chunks({0}).status());
  }
  {
    SCOPED_TRACE("take");
    ASSERT_AND_ASSIGN(auto reader, open_reader());
    remaining_failures->store(1'000, std::memory_order_relaxed);
    expect_timeout(reader->take(take_indices).status());
  }
  {
    SCOPED_TRACE("read_with_range_async");
    ASSERT_AND_ASSIGN(auto reader, open_reader());
    remaining_failures->store(1'000, std::memory_order_relaxed);
    expect_timeout(std::move(reader->read_with_range_async(0, kRows)).get().status());
  }
  {
    SCOPED_TRACE("take_async");
    ASSERT_AND_ASSIGN(auto reader, open_reader());
    remaining_failures->store(1'000, std::memory_order_relaxed);
    expect_timeout(std::move(reader->take_async(take_indices)).get().status());
  }

  failing_fs.reset();

  auto permission_failures = std::make_shared<std::atomic<int>>(0);
  auto permission_status =
      arrow::Status::IOError("Injected permission failure").WithDetail(arrow::internal::StatusDetailFromErrno(EACCES));
  auto permission_fs =
      std::make_shared<InjectedFailureFileSystem>(fs_, permission_failures, std::move(permission_status), 4 * 1024);
  LanceTableReader permission_reader(permission_fs, parsed_uri.first, parsed_uri.second, schema_,
                                     std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(permission_reader.open());

  permission_failures->store(1'000, std::memory_order_relaxed);
  auto permission_result = permission_reader.get_chunk(0);
  ASSERT_FALSE(permission_result.ok());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(permission_result.status()), EACCES);
  EXPECT_EQ(permission_result.status().message().find("__LOON_FFI_ERRCODE__="), std::string::npos);
  EXPECT_EQ(permission_result.status().message().find("Generic filesystem_c error"), std::string::npos)
      << permission_result.status().ToString();
}

TEST_F(LanceBasicTest, AsyncOpenReturnsBeforeIoCompletes) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses an injected local filesystem.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  auto lifecycle = std::make_shared<AsyncReaderLifecycleState>();
  auto filesystem = std::make_shared<CallbackThreadFileSystem>(fs_, lifecycle);
  auto reader = std::make_shared<LanceTableReader>(filesystem, parsed_uri.first, parsed_uri.second, schema_,
                                                   std::make_shared<const api::Properties>(properties_));

  std::promise<void> returned;
  auto invocation = returned.get_future();
  auto completion = std::async(std::launch::async, [&]() {
    auto future = reader->open_async();
    returned.set_value();
    return std::move(future).get();
  });
  const bool submitted = lifecycle->WaitForSubmitted(std::chrono::seconds(5));
  const bool nonblocking = invocation.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
  const bool pending = completion.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout;
  // Always release the I/O gate before assertions or future destruction.
  lifecycle->AllowCompletions();
  const auto status = completion.get();
  lifecycle->JoinWorkers();

  EXPECT_TRUE(submitted);
  EXPECT_TRUE(nonblocking) << "open_async blocked its caller waiting for filesystem I/O";
  EXPECT_TRUE(pending);
  ASSERT_STATUS_OK(status);
  ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
  EXPECT_TRUE(chunk->Equals(*test_batch_));
  reader.reset();
  filesystem.reset();
  lifecycle->JoinWorkers();
}

TEST_F(LanceBasicTest, AsyncRangeMaterializesBeforeCompletionAndRetainsReader) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses an injected local filesystem.";
  }

  constexpr int64_t kRows = 32'768;
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, false, kRows));
  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  auto lifecycle = std::make_shared<AsyncReaderLifecycleState>();
  lifecycle->AllowCompletions();
  auto filesystem = std::make_shared<CallbackThreadFileSystem>(fs_, lifecycle);
  auto reader = std::make_shared<LanceTableReader>(filesystem, parsed_uri.first, parsed_uri.second, schema_,
                                                   std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader->open());
  lifecycle->JoinWorkers();
  const auto previous_reads = lifecycle->PauseCompletions();

  std::promise<void> returned;
  auto invocation = returned.get_future();
  auto completion = std::async(std::launch::async, [&]() {
    auto future = reader->read_with_range_async(0, kRows);
    returned.set_value();
    return std::move(future).get();
  });
  const bool nonblocking = invocation.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
  const bool submitted = lifecycle->WaitForSubmitted(std::chrono::seconds(5), previous_reads);
  const bool pending = completion.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout;
  // Once invocation has returned, only the async operation needs the reader.
  if (nonblocking) {
    reader.reset();
  }
  lifecycle->AllowCompletions();
  auto result = completion.get();
  lifecycle->JoinWorkers();
  EXPECT_TRUE(nonblocking) << "read_with_range_async blocked its caller";
  EXPECT_TRUE(submitted);
  EXPECT_TRUE(pending) << "Range future completed before its data was materialized";
  ASSERT_TRUE(result.ok()) << result.status().ToString();
  auto batch_reader = std::move(result).ValueOrDie();
  reader.reset();

  lifecycle->PauseCompletions();
  auto consumption =
      std::async(std::launch::async, [&]() { return arrow::Table::FromRecordBatchReader(batch_reader.get()); });
  const bool materialized = consumption.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
  lifecycle->AllowCompletions();
  auto table_result = consumption.get();
  lifecycle->JoinWorkers();
  EXPECT_TRUE(materialized) << "Consuming the completed async range performed blocking I/O";
  ASSERT_TRUE(table_result.ok()) << table_result.status().ToString();
  ASSERT_AND_ASSIGN(auto actual, table_result.ValueOrDie()->CombineChunksToBatch());
  EXPECT_TRUE(actual->Equals(*batch));
  batch_reader.reset();
  filesystem.reset();
  lifecycle->JoinWorkers();
}

TEST_F(LanceBasicTest, AsyncTakeRetainsReaderUntilCompletion) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses an injected local filesystem.";
  }

  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, false, 32'768));
  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  auto lifecycle = std::make_shared<AsyncReaderLifecycleState>();
  lifecycle->AllowCompletions();
  auto filesystem = std::make_shared<CallbackThreadFileSystem>(fs_, lifecycle);
  auto reader = std::make_shared<LanceTableReader>(filesystem, parsed_uri.first, parsed_uri.second, schema_,
                                                   std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader->open());
  lifecycle->JoinWorkers();
  const auto previous_reads = lifecycle->PauseCompletions();

  auto future = reader->take_async({0, 1, 2});
  std::weak_ptr<LanceTableReader> weak_reader = reader;
  reader.reset();
  const bool submitted = lifecycle->WaitForSubmitted(std::chrono::seconds(5), previous_reads);
  const bool pending = !future.isReady();
  const bool retained = !weak_reader.expired();
  // Release the I/O gate before assertions or future destruction.
  lifecycle->AllowCompletions();
  auto result = std::move(future).get();
  lifecycle->JoinWorkers();

  EXPECT_TRUE(submitted);
  EXPECT_TRUE(pending);
  EXPECT_TRUE(retained);
  ASSERT_TRUE(result.ok()) << result.status().ToString();
  ASSERT_AND_ASSIGN(auto actual, result.ValueOrDie()->CombineChunksToBatch());
  EXPECT_TRUE(actual->Equals(*batch->Slice(0, 3), true));
}

TEST_F(LanceBasicTest, TimedOutAsyncOpenDoesNotStrandDatasetCache) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses an injected local filesystem.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  auto lifecycle = std::make_shared<AsyncReaderLifecycleState>();
  auto filesystem = std::make_shared<CallbackThreadFileSystem>(fs_, lifecycle);
  // Pin the first write's version so the gated I/O belongs to the dataset
  // singleflight, rather than the preceding latest-version lookup.
  auto reader = std::make_shared<LanceTableReader>(filesystem, parsed_uri.first, parsed_uri.second, schema_,
                                                   std::make_shared<const api::Properties>(properties_),
                                                   std::vector<std::string>{}, 1);
  auto timed_open = std::async(std::launch::async, [reader]() {
    try {
      (void)std::move(reader->open_async()).get(std::chrono::milliseconds(200));
      return false;
    } catch (const folly::FutureTimeout&) {
      return true;
    }
  });
  const bool submitted = lifecycle->WaitForSubmitted(std::chrono::seconds(5));
  const bool finished = timed_open.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
  lifecycle->AllowCompletions();
  const bool timed_out = timed_open.get();
  reader.reset();
  lifecycle->JoinWorkers();
  EXPECT_TRUE(submitted);
  EXPECT_TRUE(finished);
  EXPECT_TRUE(timed_out);

  auto status = arrow::Status::Cancelled("Open has not been retried");
  for (int attempt = 0; attempt < 2 && status.IsCancelled(); ++attempt) {
    reader = std::make_shared<LanceTableReader>(filesystem, parsed_uri.first, parsed_uri.second, schema_,
                                                std::make_shared<const api::Properties>(properties_),
                                                std::vector<std::string>{}, 1);
    try {
      status = std::move(reader->open_async()).get(std::chrono::seconds(5));
    } catch (const folly::FutureTimeout&) {
      status = arrow::Status::IOError("A timed-out open stranded the dataset cache singleflight");
    }
  }
  reader.reset();
  filesystem.reset();
  lifecycle->JoinWorkers();
  ASSERT_STATUS_OK(status);
}

TEST_F(LanceBasicTest, AsyncDatasetCacheSurvivesStaticDestruction) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses an injected local filesystem.";
  }

  const auto original_death_test_style = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(([&] {
                LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
                ASSERT_STATUS_OK(writer.Write(test_batch_));
                ASSERT_AND_ASSIGN(auto file, writer.Close());
                ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));

                struct ExitState {
                  std::shared_ptr<AsyncReaderLifecycleState> lifecycle;
                  folly::Future<arrow::Status> completion = folly::Future<arrow::Status>::makeEmpty();
                };
                // The child keeps this state alive until its exit handler finishes.
                static auto* exit_state = new ExitState;
                exit_state->lifecycle = std::make_shared<AsyncReaderLifecycleState>();
                auto filesystem = std::make_shared<CallbackThreadFileSystem>(fs_, exit_state->lifecycle);
                auto reader = std::make_shared<LanceTableReader>(
                    filesystem, parsed_uri.first, parsed_uri.second, schema_,
                    std::make_shared<const api::Properties>(properties_), std::vector<std::string>{}, 1);

                // Register before the first cache access: exit handlers run in reverse
                // order, so a destructible cache would be gone before this releases I/O.
                ASSERT_EQ(std::atexit([] {
                            exit_state->lifecycle->AllowCompletions();
                            int code = 1;
                            try {
                              const auto status = std::move(exit_state->completion).get(std::chrono::seconds(5));
                              if (status.ok()) {
                                code = 0;
                              } else {
                                std::cerr << status.ToString() << '\n';
                              }
                            } catch (const std::exception& e) {
                              std::cerr << e.what() << '\n';
                            }
                            std::_Exit(code);
                          }),
                          0);

                // Pin version 1 so the gated read starts after the cache is initialized.
                exit_state->completion = std::move(reader->open_async()).toUnsafeFuture();
                ASSERT_TRUE(exit_state->lifecycle->WaitForSubmitted(std::chrono::seconds(5)));
                ASSERT_FALSE(exit_state->completion.isReady());
                reader.reset();
                std::exit(0);
              })(),
              ::testing::ExitedWithCode(0), "");
  GTEST_FLAG_SET(death_test_style, original_death_test_style);
}

TEST_F(LanceBasicTest, AsyncReaderIsReleasedOutsideCrtCompletionCallback) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses an injected local filesystem.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto column_group_file, writer.Close());
  ASSERT_EQ(column_group_file.end_index, test_batch_->num_rows());

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));

  auto lifecycle = std::make_shared<AsyncReaderLifecycleState>();
  auto callback_filesystem = std::make_shared<CallbackThreadFileSystem>(fs_, lifecycle);
  auto open_future = std::async(std::launch::async, [&]() {
    return BlockingDataset::Open(lance_uri, callback_filesystem, ToReaderOptions(fs_config));
  });

  if (!lifecycle->WaitForSubmitted(std::chrono::seconds(5))) {
    lifecycle->AllowCompletions();
    open_future.wait();
    lifecycle->JoinWorkers();
    FAIL() << "The asynchronous reader was not submitted";
  }
  lifecycle->AllowCompletions();
  auto dataset_result = open_future.get();
  lifecycle->JoinWorkers();
  ASSERT_TRUE(dataset_result.ok()) << dataset_result.status().ToString();
  // The dataset owns cached reader handles until it is released.
  auto dataset = std::move(dataset_result).ValueOrDie();
  dataset.reset();
  ASSERT_TRUE(lifecycle->WaitForAllCompletedAndDestroyed(std::chrono::seconds(5)))
      << "The asynchronous readers were not all completed and destroyed";
  EXPECT_FALSE(lifecycle->close_in_completion())
      << "The CRT completion thread closed ReaderHandle inside the CRT callback; CRT resources must be released "
         "outside the callback to avoid destruction deadlock";
  EXPECT_FALSE(lifecycle->destroy_in_completion())
      << "The CRT completion thread destroyed RandomAccessFile inside the CRT callback; CRT resources must be "
         "released outside the callback to avoid destruction deadlock";
}

TEST(LanceReaderAsyncTest, SupportsAsyncMetadataCache) {
  EXPECT_TRUE((FormatReaderWithAsyncMetadata<LanceTableReader>));
}

TEST(LanceZoneMapTest, LoadsBoundsFromCoveringZone) {
  ASSERT_AND_ASSIGN(auto directory, arrow::internal::TemporaryDir::Make("lance-zonemap-"));
  const auto root = directory->path().ToString();
  const auto uri = (boost::filesystem::path(root) / "zonemap.lance").string();
  const auto schema = arrow::schema({arrow::field("value", arrow::int64()), arrow::field("other", arrow::int32())});
  arrow::Int64Builder values_builder;
  ASSERT_STATUS_OK(values_builder.Append(3));
  ASSERT_STATUS_OK(values_builder.AppendNull());
  ASSERT_STATUS_OK(values_builder.AppendValues({2, 100, 4, 5, 6, 7, 8, 9, 10, 11}));
  ASSERT_AND_ASSIGN(auto values, values_builder.Finish());
  ASSERT_AND_ASSIGN(auto other_values, arrow::MakeArrayFromScalar(arrow::Int32Scalar(42), values->length()));
  const auto batch = arrow::RecordBatch::Make(schema, values->length(), {values, other_values});
  ASSERT_AND_ASSIGN(auto batch_reader, arrow::RecordBatchReader::Make({batch}));
  ArrowArrayStream stream{};
  ASSERT_STATUS_OK(arrow::ExportRecordBatchReader(batch_reader, &stream));
  ASSERT_AND_ASSIGN(auto fragment_ids, BlockingDataset::WriteDataset(uri, &stream));
  ASSERT_EQ(fragment_ids.size(), 1);
  const auto fragment_id = fragment_ids.front();

  // Version 3 has both indexes. Version 4 deletes the null at row 1.
  ASSERT_STATUS_OK(BlockingDataset::CreateScalarIndex(uri, "value", "zonemap", R"({"rows_per_zone":4})"));
  const auto indices_dir = boost::filesystem::path(uri) / "_indices";
  const auto value_index = boost::filesystem::directory_iterator(indices_dir);
  ASSERT_NE(value_index, boost::filesystem::directory_iterator{});
  const auto value_index_path = value_index->path() / "zonemap.lance";
  ASSERT_TRUE(boost::filesystem::exists(value_index_path));
  ASSERT_STATUS_OK(BlockingDataset::CreateScalarIndex(uri, "other", "zonemap", R"({"rows_per_zone":4})"));
  ASSERT_STATUS_OK(BlockingDataset::DeleteRows(uri, "value IS NULL"));

  auto filesystem =
      std::make_shared<arrow::fs::SubTreeFileSystem>(root, std::make_shared<arrow::fs::LocalFileSystem>());
  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "4"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  const auto read_properties = std::make_shared<const api::Properties>(properties);
  LanceTableReader no_index_reader(filesystem, uri, fragment_id, schema, read_properties, {"value"}, 1);
  ASSERT_STATUS_OK(no_index_reader.open());
  ASSERT_AND_ASSIGN(auto no_index_chunks, no_index_reader.get_chunk_metadatas());
  ASSERT_EQ(no_index_chunks.size(), 3);
  for (const auto& chunk : no_index_chunks) {
    EXPECT_EQ(chunk.column_statistics, nullptr);
  }

  auto reader = std::make_shared<LanceTableReader>(filesystem, uri, fragment_id, schema, read_properties,
                                                   std::vector<std::string>{"value"}, 3);
  ASSERT_STATUS_OK(reader->open_async().get());
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunk_metadatas());
  ASSERT_EQ(chunks.size(), 3);
  EXPECT_EQ(chunks.front().end_offset, 4);
  ASSERT_NE(chunks.front().column_statistics, nullptr);
  const auto& indexed = chunks.front().column_statistics->at("value");
  ASSERT_NE(indexed.min, nullptr);
  ASSERT_NE(indexed.max, nullptr);
  EXPECT_TRUE(indexed.min->Equals(arrow::Int64Scalar(2)));
  EXPECT_TRUE(indexed.max->Equals(arrow::Int64Scalar(100)));
  EXPECT_EQ(indexed.null_count, 1);
  const auto& other = chunks.front().column_statistics->at("other");
  ASSERT_NE(other.min, nullptr);
  ASSERT_NE(other.max, nullptr);
  EXPECT_TRUE(other.min->Equals(arrow::Int32Scalar(42)));
  EXPECT_TRUE(other.max->Equals(arrow::Int32Scalar(42)));
  EXPECT_EQ(other.null_count, 0);

  const api::ColumnGroupFile file{
      .path = MakeLanceUri(uri, fragment_id),
      .start_index = 0,
      .end_index = values->length(),
      .properties = {{kDatasetVersionProperty, "3"}},
  };
  ASSERT_AND_ASSIGN(auto metadata, LanceTableReader::MetaTrait::load_metadata_async(file, read_properties, {}).get());
  ASSERT_AND_ASSIGN(auto first,
                    LanceTableReader::MetaTrait::create_from_metadata(metadata, file, schema, {"value"}, ""));
  ASSERT_AND_ASSIGN(auto second,
                    LanceTableReader::MetaTrait::create_from_metadata_async(metadata, file, nullptr, {}, "").get());
  ASSERT_AND_ASSIGN(auto first_chunks, first->get_chunk_metadatas());
  ASSERT_AND_ASSIGN(auto second_chunks, second->get_chunk_metadatas());
  ASSERT_EQ(first_chunks.size(), chunks.size());
  ASSERT_EQ(second_chunks.size(), chunks.size());
  ASSERT_NE(first_chunks.front().column_statistics, nullptr);
  EXPECT_EQ(first_chunks.front().column_statistics, second_chunks.front().column_statistics);

  auto misaligned_properties = properties;
  ASSERT_EQ(api::SetValue(misaligned_properties, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "3"), std::nullopt);
  const auto subset_properties = std::make_shared<const api::Properties>(misaligned_properties);
  LanceTableReader misaligned_reader(filesystem, uri, fragment_id, schema, subset_properties, {"value"}, 3);
  ASSERT_STATUS_OK(misaligned_reader.open());
  ASSERT_AND_ASSIGN(auto misaligned_chunks, misaligned_reader.get_chunk_metadatas());
  ASSERT_EQ(misaligned_chunks.size(), 4);
  EXPECT_EQ(misaligned_chunks.front().end_offset, 3);
  ASSERT_NE(misaligned_chunks.front().column_statistics, nullptr);
  const auto& covered = misaligned_chunks.front().column_statistics->at("value");
  ASSERT_NE(covered.min, nullptr);
  ASSERT_NE(covered.max, nullptr);
  EXPECT_TRUE(covered.min->Equals(*indexed.min));
  // The fourth row contributes the zone maximum beyond this three-row chunk.
  EXPECT_TRUE(covered.max->Equals(*indexed.max));
  EXPECT_EQ(covered.null_count, std::nullopt);
  EXPECT_EQ(misaligned_chunks[1].column_statistics, nullptr);

  LanceTableReader deleted_reader(filesystem, uri, fragment_id, schema, subset_properties, {"value"}, 4);
  ASSERT_STATUS_OK(deleted_reader.open());
  ASSERT_AND_ASSIGN(auto deleted_chunks, deleted_reader.get_chunk_metadatas());
  ASSERT_EQ(deleted_chunks.size(), 4);
  EXPECT_EQ(deleted_chunks.back().end_offset, 11);
  // The first chunk covers physical rows 0, 2, and 3. The zone still counts row 1.
  ASSERT_NE(deleted_chunks.front().column_statistics, nullptr);
  const auto& after_delete = deleted_chunks.front().column_statistics->at("value");
  ASSERT_NE(after_delete.min, nullptr);
  ASSERT_NE(after_delete.max, nullptr);
  EXPECT_TRUE(after_delete.min->Equals(*indexed.min));
  EXPECT_TRUE(after_delete.max->Equals(*indexed.max));
  EXPECT_EQ(after_delete.null_count, std::nullopt);

  ASSERT_EQ(api::SetValue(properties, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "false"), std::nullopt);
  LanceTableReader disabled_reader(filesystem, uri, fragment_id, schema,
                                   std::make_shared<const api::Properties>(properties), {"value"}, 3);
  ASSERT_STATUS_OK(disabled_reader.open());
  ASSERT_AND_ASSIGN(auto disabled_chunks, disabled_reader.get_chunk_metadatas());
  ASSERT_EQ(disabled_chunks.size(), 3);
  EXPECT_EQ(disabled_chunks.front().column_statistics, nullptr);

  // The new snapshot starts with cold ZoneMap caches.
  ASSERT_STATUS_OK(BlockingDataset::DeleteRows(uri, "value = 11"));
  bool removed_index = false;
  for (const auto& index : boost::filesystem::directory_iterator(indices_dir)) {
    const auto path = index.path() / "zonemap.lance";
    if (path != value_index_path && boost::filesystem::remove(path)) {
      removed_index = true;
      break;
    }
  }
  ASSERT_TRUE(removed_index);

  LanceTableReader missing_index_reader(filesystem, uri, fragment_id, schema, subset_properties, {"value"}, 5);
  ASSERT_STATUS_OK(missing_index_reader.open());
  ASSERT_AND_ASSIGN(auto missing_index_chunks, missing_index_reader.get_chunk_metadatas());
  ASSERT_FALSE(missing_index_chunks.empty());
  ASSERT_NE(missing_index_chunks.front().column_statistics, nullptr);
  EXPECT_TRUE(missing_index_chunks.front().column_statistics->contains("value"));
  EXPECT_FALSE(missing_index_chunks.front().column_statistics->contains("other"));
  ASSERT_AND_ASSIGN(auto live_chunk, missing_index_reader.get_chunk(0));
  EXPECT_EQ(live_chunk->num_rows(), 3);
}

TEST(LanceReaderAsyncTest, FailedBridgeSubmissionDoesNotInvokeCallback) {
  int callbacks = 0;
  const auto callback = [](void* context, uint64_t, const char*) { ++*static_cast<int*>(context); };
  const auto open_status = BlockingDataset::OpenAsync("unused", nullptr, {}, 1, callback, &callbacks);
  EXPECT_TRUE(open_status.IsInvalid()) << open_status.ToString();
  const auto version_status = BlockingDataset::ResolveLatestVersionAsync("unused", nullptr, {}, callback, &callbacks);
  EXPECT_TRUE(version_status.IsInvalid()) << version_status.ToString();
  EXPECT_EQ(callbacks, 0);
}

TEST_F(LanceBasicTest, AsyncMetadataReadersSurviveCacheReleaseAcrossFragments) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses the local Lance fixture.";
  }

  for (int fragment = 0; fragment < 2; ++fragment) {
    LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer.Write(test_batch_));
    ASSERT_AND_ASSIGN(auto file, writer.Close());
    EXPECT_EQ(file.end_index, test_batch_->num_rows());
  }
  LanceFormat format;
  ASSERT_AND_ASSIGN(auto exploration, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& files = exploration.files;
  ASSERT_EQ(files.size(), 2);

  auto cache = FormatReaderMetadataCache<LanceTableReader>::Make();
  size_t metadata_loads = 0;
  std::vector<folly::SemiFuture<arrow::Result<std::shared_ptr<LanceTableReader>>>> readers;
  for (const auto& file : files) {
    auto metadata_future = cache->get_or_open_async(LanceTableReader::MetaTrait::cache_key(file), [&]() {
      ++metadata_loads;
      return LanceTableReader::MetaTrait::load_metadata_async(
          file, std::make_shared<const api::Properties>(properties_), nullptr);
    });
    ASSERT_AND_ASSIGN(auto metadata, std::move(metadata_future).get());
    readers.emplace_back(
        LanceTableReader::MetaTrait::create_from_metadata_async(metadata, file, nullptr, {"name", "id"}, ""));
  }
  EXPECT_EQ(metadata_loads, 1);
  cache.reset();
  FilesystemCache::getInstance().clean();

  ASSERT_AND_ASSIGN(auto expected, test_batch_->SelectColumns({1, 0}));
  for (auto& reader_future : readers) {
    ASSERT_AND_ASSIGN(auto reader, std::move(reader_future).get());
    auto range_future = reader->read_with_range_async(0, test_batch_->num_rows());
    reader.reset();
    ASSERT_AND_ASSIGN(auto batch_reader, std::move(range_future).get());
    ASSERT_AND_ASSIGN(auto actual_table, arrow::Table::FromRecordBatchReader(batch_reader.get()));
    ASSERT_AND_ASSIGN(auto actual, actual_table->CombineChunksToBatch());
    EXPECT_TRUE(actual->Equals(*expected, true));
  }
}

TEST_F(LanceBasicTest, ConcurrentAsyncMetadataCachesShareDatasetAcrossFragments) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses the local Lance fixture.";
  }

  for (int fragment = 0; fragment < 2; ++fragment) {
    LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer.Write(test_batch_));
    ASSERT_AND_ASSIGN(auto file, writer.Close());
    EXPECT_EQ(file.end_index, test_batch_->num_rows());
  }
  LanceFormat format;
  ASSERT_AND_ASSIGN(auto exploration, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& files = exploration.files;
  ASSERT_EQ(files.size(), 2);
  const auto key = LanceTableReader::MetaTrait::cache_key(files[0]);
  ASSERT_EQ(key, LanceTableReader::MetaTrait::cache_key(files[1]));

  const auto first_cache = FormatReaderMetadataCache<LanceTableReader>::Make();
  const auto second_cache = FormatReaderMetadataCache<LanceTableReader>::Make();
  std::atomic<size_t> metadata_loads = 0;
  constexpr size_t kReaders = 8;
  std::barrier start(kReaders);
  std::vector<std::future<arrow::Result<LanceTableReader::MetaTrait::MetadataPtr>>> futures;
  for (size_t i = 0; i < kReaders; ++i) {
    futures.emplace_back(std::async(std::launch::async, [&, i]() {
      start.arrive_and_wait();
      const auto& cache = i % 2 == 0 ? first_cache : second_cache;
      const auto& file = files[(i / 2) % files.size()];
      return std::move(cache->get_or_open_async(key,
                                                [&]() {
                                                  ++metadata_loads;
                                                  return LanceTableReader::MetaTrait::load_metadata_async(
                                                      file, std::make_shared<const api::Properties>(properties_),
                                                      nullptr);
                                                }))
          .get();
    }));
  }
  std::vector<LanceTableReader::MetaTrait::MetadataPtr> metadata;
  for (auto& future : futures) {
    ASSERT_AND_ASSIGN(auto loaded, future.get());
    metadata.emplace_back(std::move(loaded));
  }
  EXPECT_EQ(metadata_loads.load(), 2);
  EXPECT_NE(metadata[0].get(), metadata[1].get());
  for (size_t i = 0; i < metadata.size(); ++i) {
    EXPECT_EQ(metadata[i].get(), metadata[i % 2].get());
    EXPECT_EQ(metadata[i]->payload.dataset.get(), metadata[0]->payload.dataset.get());
  }
}

TEST_F(LanceBasicTest, PublicAsyncReadersPreserveProjectionAndChunkOrderWithAndWithoutCache) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses the local Lance fixture.";
  }

  const int64_t rows = test_batch_->num_rows();
  ASSERT_AND_ASSIGN(auto second_batch, CreateTestData(schema_, rows, false, rows));
  const std::vector<std::shared_ptr<arrow::RecordBatch>> batches = {test_batch_, second_batch};
  for (const auto& batch : batches) {
    LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(writer.Write(batch));
    ASSERT_AND_ASSIGN(auto file, writer.Close());
    EXPECT_EQ(file.end_index, rows);
  }
  LanceFormat format;
  ASSERT_AND_ASSIGN(auto exploration, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& files = exploration.files;
  ASSERT_EQ(files.size(), 2);
  auto column_group = std::make_shared<api::ColumnGroup>();
  for (const auto& field : schema_->fields()) {
    column_group->columns.emplace_back(field->name());
  }
  column_group->format = LOON_FORMAT_LANCE_TABLE;
  column_group->files = files;
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->emplace_back(std::move(column_group));

  for (const auto* cache_enabled : {"true", "false"}) {
    SCOPED_TRACE(cache_enabled);
    ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, cache_enabled), std::nullopt);
    auto reader =
        api::Reader::create(column_groups, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
    for (const std::vector<int>& projection : {std::vector<int>{0}, std::vector<int>{1, 0}}) {
      auto names = std::make_shared<std::vector<std::string>>();
      for (const auto column : projection) {
        names->emplace_back(schema_->field(column)->name());
      }
      ASSERT_AND_ASSIGN(auto chunk_reader, std::move(reader->get_chunk_reader_async(0, names)).get());
      ASSERT_EQ(chunk_reader->total_number_of_chunks(), 2);
      const std::vector<int64_t> indices = {1, 0, 1};
      ASSERT_AND_ASSIGN(auto chunks, std::move(chunk_reader->get_chunks_async(indices, 2)).get());
      ASSERT_EQ(chunks.size(), indices.size());
      for (size_t i = 0; i < chunks.size(); ++i) {
        ASSERT_AND_ASSIGN(auto expected, batches[indices[i]]->SelectColumns(projection));
        EXPECT_TRUE(chunks[i]->Equals(*expected, true));
      }
    }
    ASSERT_AND_ASSIGN(auto table, std::move(reader->take_async({0, rows, rows + 1}, 2)).get());
    ASSERT_AND_ASSIGN(auto result, table->CombineChunksToBatch());
    ASSERT_EQ(result->num_rows(), 3);
    const auto ids = std::static_pointer_cast<arrow::Int64Array>(result->column(0));
    EXPECT_EQ(ids->Value(0), 0);
    EXPECT_EQ(ids->Value(1), rows);
    EXPECT_EQ(ids->Value(2), rows + 1);
  }
}

TEST_F(LanceBasicTest, AsyncRangeAndTakePreserveProjectionMetadataAndDeletedRows) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses the local Lance fixture.";
  }

  auto schema = schema_->WithMetadata(arrow::key_value_metadata({"dataset-purpose"}, {"async-regression"}));
  auto batch = arrow::RecordBatch::Make(schema, test_batch_->num_rows(), test_batch_->columns());
  LanceTableWriter writer(base_path_, schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto options, ToWriterOptions(fs_config));
  ASSERT_STATUS_OK(BlockingDataset::DeleteRows(ToStandardLanceUri(parsed_uri.first), "id < 20", options));

  auto reader = std::make_shared<LanceTableReader>(fs_, parsed_uri.first, parsed_uri.second, nullptr,
                                                   std::make_shared<const api::Properties>(properties_),
                                                   std::vector<std::string>{"name", "id"});
  ASSERT_STATUS_OK(std::move(reader->open_async()).get());
  ASSERT_AND_ASSIGN(auto groups, reader->get_chunk_metadatas());
  ASSERT_FALSE(groups.empty());
  EXPECT_EQ(groups.back().end_offset, batch->num_rows() - 20);

  ASSERT_AND_ASSIGN(auto batch_reader, std::move(reader->read_with_range_async(3, 15)).get());
  ASSERT_AND_ASSIGN(auto range_table, arrow::Table::FromRecordBatchReader(batch_reader.get()));
  ASSERT_AND_ASSIGN(auto actual, range_table->CombineChunksToBatch());
  ASSERT_AND_ASSIGN(auto expected, test_batch_->Slice(23, 12)->SelectColumns({1, 0}));
  EXPECT_TRUE(actual->Equals(*expected, true));

  EXPECT_EQ(groups.front().column_statistics, nullptr);

  std::vector<int64_t> rows(12);
  std::iota(rows.begin(), rows.end(), 3);
  ASSERT_AND_ASSIGN(auto taken, std::move(reader->take_async(rows)).get());
  EXPECT_TRUE(taken->Equals(*range_table, true));

  ASSERT_AND_ASSIGN(auto empty_reader, std::move(reader->read_with_range_async(5, 5)).get());
  ASSERT_AND_ASSIGN(auto empty_table, arrow::Table::FromRecordBatchReader(empty_reader.get()));
  EXPECT_EQ(empty_table->num_rows(), 0);
  EXPECT_TRUE(empty_table->schema()->Equals(*range_table->schema(), true));
  const auto inverted = std::move(reader->read_with_range_async(15, 3)).get();
  EXPECT_TRUE(inverted.status().IsInvalid()) << inverted.status().ToString();
  const uint64_t beyond_uint32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  const auto oversized = std::move(reader->read_with_range_async(0, beyond_uint32)).get();
  EXPECT_TRUE(oversized.status().IsInvalid()) << oversized.status().ToString();

  auto provided_schema = arrow::schema({schema->field(1), schema->field(0)}, schema->metadata());
  auto explicit_schema_reader = std::make_shared<LanceTableReader>(
      fs_, parsed_uri.first, parsed_uri.second, provided_schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(std::move(explicit_schema_reader->open_async()).get());
  ASSERT_AND_ASSIGN(auto nonempty, std::move(explicit_schema_reader->read_with_range_async(0, 1)).get());
  ASSERT_AND_ASSIGN(auto empty, std::move(explicit_schema_reader->read_with_range_async(0, 0)).get());
  EXPECT_TRUE(nonempty->schema()->Equals(*provided_schema, true));
  EXPECT_TRUE(empty->schema()->Equals(*nonempty->schema(), true));
}

TEST_P(LanceRleStorageVersionTest, WritesAndReadsCustomerShapedRleData) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  constexpr int64_t kRows = 100'000;
  constexpr int64_t kRunLength = 4096;
  constexpr int64_t kSampleSize = 2 * kRunLength + 1;
  constexpr int32_t kEmbeddingDimension = 4;

  auto rle_metadata = arrow::key_value_metadata({"lance-encoding:rle-threshold", "lance-encoding:bss"}, {"1.0", "off"});
  auto curr_time_type = arrow::timestamp(arrow::TimeUnit::MILLI);
  auto rle_schema = arrow::schema({
      arrow::field("embedding", arrow::fixed_size_list(arrow::float32(), kEmbeddingDimension), false),
      arrow::field("uuid", arrow::utf8(), false, rle_metadata),
      arrow::field("curr_time", curr_time_type, false, rle_metadata),
  });

  std::vector<float> embedding_values(kRows * kEmbeddingDimension);
  for (int64_t row = 0; row < kRows; ++row) {
    for (int32_t dim = 0; dim < kEmbeddingDimension; ++dim) {
      embedding_values[row * kEmbeddingDimension + dim] = static_cast<float>(dim) + 0.25F;
    }
  }

  auto embedding_value_builder = std::make_shared<arrow::FloatBuilder>();
  arrow::FixedSizeListBuilder embedding_builder(arrow::default_memory_pool(), embedding_value_builder,
                                                kEmbeddingDimension);
  ASSERT_STATUS_OK(embedding_builder.AppendValues(kRows));
  ASSERT_STATUS_OK(embedding_value_builder->AppendValues(embedding_values));

  constexpr std::string_view kUuidA = "00000000-0000-0000-0000-000000000001";
  constexpr std::string_view kUuidB = "00000000-0000-0000-0000-000000000002";
  arrow::StringBuilder uuid_builder;
  ASSERT_STATUS_OK(uuid_builder.Reserve(kRows));
  ASSERT_STATUS_OK(uuid_builder.ReserveData(kRows * kUuidA.size()));
  for (int64_t row = 0; row < kRows; ++row) {
    uuid_builder.UnsafeAppend((row / kRunLength) % 2 == 0 ? kUuidA : kUuidB);
  }

  constexpr int64_t kBaseTimestamp = 1'784'065'218'692;
  std::vector<int64_t> curr_time_values(kRows);
  for (int64_t row = 0; row < kRows; ++row) {
    curr_time_values[row] = kBaseTimestamp + row / kRunLength;
  }
  arrow::TimestampBuilder curr_time_builder(curr_time_type, arrow::default_memory_pool());
  ASSERT_STATUS_OK(curr_time_builder.AppendValues(curr_time_values));

  std::shared_ptr<arrow::Array> embedding_array;
  std::shared_ptr<arrow::Array> uuid_array;
  std::shared_ptr<arrow::Array> curr_time_array;
  ASSERT_STATUS_OK(embedding_builder.Finish(&embedding_array));
  ASSERT_STATUS_OK(uuid_builder.Finish(&uuid_array));
  ASSERT_STATUS_OK(curr_time_builder.Finish(&curr_time_array));
  auto batch = arrow::RecordBatch::Make(rle_schema, kRows, {embedding_array, uuid_array, curr_time_array});

  LanceTableWriter writer(base_path_, rle_schema, std::make_shared<const api::Properties>(properties_), GetParam());
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_EQ(cgfile.end_index, kRows);

  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));
  ASSERT_AND_ASSIGN(auto storage_version, ReadLanceDataFileVersion());
  ASSERT_EQ(storage_version.major, 2);
  ASSERT_EQ(storage_version.minor, static_cast<uint32_t>(GetParam()));

  std::vector<int64_t> row_indices(kSampleSize);
  std::iota(row_indices.begin(), row_indices.end(), 0);

  const std::vector<std::vector<std::string>> projections = {
      {"embedding"},
      {"uuid", "curr_time"},
      {"embedding", "uuid", "curr_time"},
  };
  for (const auto& projection : projections) {
    LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, nullptr,
                            std::make_shared<const api::Properties>(properties_), projection);
    ASSERT_STATUS_OK(reader.open());
    ASSERT_AND_ASSIGN(auto table, reader.take(row_indices));
    ASSERT_STATUS_OK(table->ValidateFull());
    ASSERT_EQ(table->num_rows(), kSampleSize);
    ASSERT_EQ(table->num_columns(), projection.size());
    for (size_t column = 0; column < projection.size(); ++column) {
      ASSERT_EQ(table->field(column)->name(), projection[column]);
    }

    ASSERT_AND_ASSIGN(auto result_batch, table->CombineChunksToBatch());
    if (auto column = result_batch->GetColumnByName("embedding")) {
      auto embedding = std::dynamic_pointer_cast<arrow::FixedSizeListArray>(column);
      ASSERT_NE(embedding, nullptr);
      auto values = std::dynamic_pointer_cast<arrow::FloatArray>(embedding->values());
      ASSERT_NE(values, nullptr);
      for (int64_t row = 0; row < kSampleSize; ++row) {
        for (int32_t dim = 0; dim < kEmbeddingDimension; ++dim) {
          ASSERT_FLOAT_EQ(values->Value(embedding->value_offset(row) + dim), static_cast<float>(dim) + 0.25F);
        }
      }
    }

    if (auto column = result_batch->GetColumnByName("uuid")) {
      auto uuid = std::dynamic_pointer_cast<arrow::StringArray>(column);
      ASSERT_NE(uuid, nullptr);
      for (int64_t row = 0; row < kSampleSize; ++row) {
        const auto expected = (row_indices[row] / kRunLength) % 2 == 0 ? kUuidA : kUuidB;
        ASSERT_EQ(uuid->GetString(row), std::string(expected));
      }
    }

    if (auto column = result_batch->GetColumnByName("curr_time")) {
      auto curr_time = std::dynamic_pointer_cast<arrow::TimestampArray>(column);
      ASSERT_NE(curr_time, nullptr);
      for (int64_t row = 0; row < kSampleSize; ++row) {
        ASSERT_EQ(curr_time->Value(row), kBaseTimestamp + row_indices[row] / kRunLength);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(DataStorageVersions,
                         LanceRleStorageVersionTest,
                         ::testing::Values(LanceDataStorageFormat::V2_1,
                                           LanceDataStorageFormat::V2_2,
                                           LanceDataStorageFormat::V2_3),
                         [](const ::testing::TestParamInfo<LanceDataStorageFormat>& info) {
                           switch (info.param) {
                             case LanceDataStorageFormat::V2_1:
                               return "V2_1";
                             case LanceDataStorageFormat::V2_2:
                               return "V2_2";
                             case LanceDataStorageFormat::V2_3:
                               return "V2_3";
                             default:
                               return "Unknown";
                           }
                         });

TEST_F(LanceBasicTest, DefaultStorageVersionIsV2_1) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_AND_ASSIGN(auto storage_version, ReadLanceDataFileVersion());
  ASSERT_EQ(storage_version.major, 2);
  ASSERT_EQ(storage_version.minor, 1);
}

TEST_F(LanceBasicTest, WriteDatasetReturnsOnlyFragmentsCreatedByEachWrite) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  ASSERT_AND_ASSIGN(auto storage_options, ToWriterOptions(fs_config));

  auto write_once = [&]() -> arrow::Result<std::vector<uint64_t>> {
    ARROW_ASSIGN_OR_RAISE(
        auto batch_reader,
        arrow::RecordBatchReader::Make(std::vector<std::shared_ptr<arrow::RecordBatch>>{test_batch_}, schema_));
    ArrowArrayStream stream{};
    ARROW_RETURN_NOT_OK(arrow::ExportRecordBatchReader(batch_reader, &stream));
    return BlockingDataset::WriteDataset(lance_uri, &stream, storage_options);
  };

  ASSERT_AND_ASSIGN(auto first_write_fragment_ids, write_once());
  ASSERT_EQ(first_write_fragment_ids.size(), 1);

  ASSERT_AND_ASSIGN(auto second_write_fragment_ids, write_once());
  ASSERT_EQ(second_write_fragment_ids.size(), 1);
  EXPECT_NE(first_write_fragment_ids[0], second_write_fragment_ids[0]);

  ASSERT_AND_ASSIGN(auto read_fs, FilesystemCache::getInstance().get(
                                      std::make_shared<const api::Properties>(properties_), lance_uri));
  ASSERT_AND_ASSIGN(auto dataset, BlockingDataset::Open(lance_uri, read_fs, ToReaderOptions(fs_config)));
  ASSERT_AND_ASSIGN(auto all_fragment_ids, dataset->GetAllFragmentIds());
  std::sort(all_fragment_ids.begin(), all_fragment_ids.end());
  std::vector<uint64_t> expected_fragment_ids = {first_write_fragment_ids[0], second_write_fragment_ids[0]};
  std::sort(expected_fragment_ids.begin(), expected_fragment_ids.end());
  EXPECT_EQ(all_fragment_ids, expected_fragment_ids);
}

TEST_F(LanceBasicTest, InvalidUriCacheKeyDoesNotCollideWithBaseUri) {
  api::ColumnGroupFile invalid_file{.path = base_path_, .start_index = 0, .end_index = 1};
  auto valid_file = invalid_file;
  valid_file.path = MakeLanceUri(base_path_, 0);

  EXPECT_NE(LanceTableReader::MetaTrait::cache_key(invalid_file), LanceTableReader::MetaTrait::cache_key(valid_file));
}

TEST_F(LanceBasicTest, ManagedSnapshotIsolatedAcrossAppendAndExpiry) {
  if (IsCloudEnv())
    GTEST_SKIP();
  auto properties = std::make_shared<api::Properties>(properties_);
  const auto columns = schema_->field_names();
  // The manifest cache assumes each attempt has an immutable destination.
  const auto base = base_path_ + "/" + boost::filesystem::unique_path().string();
  auto append = [&]() {
    LanceTableWriter writer(base_path_, schema_, properties);
    ASSERT_STATUS_OK(writer.Write(test_batch_));
    ASSERT_AND_ASSIGN(auto file, writer.Close());
  };
  ASSERT_NO_FATAL_FAILURE(append());
  constexpr auto pin = PROPERTY_READER_EXTTABLE_SNAPSHOT_ID;
  (*properties)[pin] = int64_t{0};
  LanceFormat format;
  ASSERT_AND_ASSIGN(auto first, format.explore(base_path_, properties));
  ASSERT_EQ(first.snapshot_id, 1);
  ASSERT_EQ(first.files.size(), 1);
  const auto fingerprint = first.files[0].Get<std::string>(api::kPropertyFingerprint);
  ASSERT_EQ(fingerprint.size(), 67);
  EXPECT_EQ(fingerprint.substr(0, 3), "v1:");
  ASSERT_AND_ASSIGN(auto writer, api::transaction::Transaction::Open(fs_, base));
  writer->AppendFiles(
      {std::make_shared<api::ColumnGroup>(api::ColumnGroup{columns, LOON_FORMAT_LANCE_TABLE, std::move(first.files)})});
  ASSERT_AND_ASSIGN(auto revision, writer->Commit());
  const auto path = get_manifest_filepath(base, revision);
  ASSERT_AND_ASSIGN(auto manifest, api::Manifest::ReadFrom(fs_, path));
  const auto& groups = manifest->columnGroups();
  const auto& file = groups.at(0)->files.at(0);
  ASSERT_AND_ASSIGN(auto before, fs_->OpenInputFile(path));
  ASSERT_AND_ASSIGN(auto size, before->GetSize());
  ASSERT_AND_ASSIGN(auto bytes, before->Read(size));
  arrow::fs::FileSelector selector;
  selector.base_dir = base_path_ + "/_versions";
  ASSERT_AND_ASSIGN(auto versions, fs_->GetFileInfo(selector));
  auto open = [&](const std::shared_ptr<api::Properties>& props) {
    return api::Reader::create(std::make_shared<api::ColumnGroups>(groups), schema_, nullptr, props);
  };
  auto historical_properties = std::make_shared<api::Properties>(properties_);
  (*historical_properties)[pin] = *first.snapshot_id;
  auto historical = open(historical_properties);
  auto pending = historical->get_chunk_reader_async(0);
  ASSERT_NO_FATAL_FAILURE(append());
  properties->erase(pin);
  ASSERT_AND_ASSIGN(auto second, format.explore(base_path_, properties));
  ASSERT_EQ(second.snapshot_id, 2);
  ASSERT_EQ(second.files.size(), 2);
  EXPECT_EQ(file.Get<std::string>(api::kPropertyFingerprint), fingerprint);
  EXPECT_EQ(second.files[0].Get<std::string>(api::kPropertyFingerprint), fingerprint);
  EXPECT_NE(second.files[1].Get<std::string>(api::kPropertyFingerprint), fingerprint);
  // A retained v1 entry pinned to v2 must reuse the metadata loaded from the v2 manifest.
  auto current_group =
      std::make_shared<api::ColumnGroup>(api::ColumnGroup{columns, LOON_FORMAT_LANCE_TABLE, {second.files[0]}});
  auto selected = std::make_shared<api::Properties>(*properties);
  (*selected)[pin] = *second.snapshot_id;
  using Trait = LanceTableReader::MetaTrait;
  ASSERT_EQ(Trait::cache_key(second.files[0], properties), Trait::cache_key(file, selected));
  for (bool override_first : {false, true}) {
    MetadataCache cache(true);
    auto open_group = [&](bool use_override) {
      auto group = use_override ? groups[0] : current_group;
      auto request = use_override ? selected : properties;
      return api::ColumnGroupReader::create(schema_, group, columns, request, nullptr, "", cache);
    };
    ASSERT_AND_ASSIGN(auto warm, open_group(override_first));
    ASSERT_AND_ASSIGN(auto hit, open_group(!override_first));
    ASSERT_AND_ASSIGN(auto expected, warm->get_chunk(0));
    ASSERT_AND_ASSIGN(auto actual, hit->get_chunk(0));
    EXPECT_TRUE(expected->Equals(*actual));
  }
  // A warm cache must not hide an invalid selector.
  {
    MetadataCache cache(true);
    (*properties)[PROPERTY_READER_METADATA_CACHE_ENABLE] = true;
    ASSERT_STATUS_OK(
        api::ColumnGroupReader::create(schema_, groups[0], columns, properties, nullptr, "", cache).status());
    ASSERT_TRUE(cache.get<LanceTableReader>()->get(LanceTableReader::MetaTrait::cache_key(file)).has_value());
    auto invalid = std::make_shared<api::Properties>(*properties);
    (*invalid)[pin] = int64_t{-2};
    EXPECT_FALSE(api::ColumnGroupReader::create(schema_, groups[0], columns, invalid, nullptr, "", cache).ok());
    auto rejected = api::ColumnGroupReader::create_async(schema_, groups[0], columns, invalid, nullptr, "", cache);
    EXPECT_FALSE(std::move(rejected).get().ok());
    EXPECT_FALSE(FormatReader::create(schema_, LOON_FORMAT_LANCE_TABLE, file, invalid, columns, nullptr).ok());
    auto direct = FormatReader::create_async(schema_, LOON_FORMAT_LANCE_TABLE, file, invalid, columns, nullptr);
    EXPECT_FALSE(std::move(direct).get().ok());
  }
  for (const auto* invalid : {"2x", "9223372036854775808"}) {
    EXPECT_TRUE(api::SetValue(*properties, pin, invalid).has_value()) << invalid;
  }
  (*properties)[pin] = int64_t{999};
  EXPECT_FALSE(open(properties)->get_chunk_reader(0).ok());
  (*properties)[pin] = *second.snapshot_id;
  ASSERT_STATUS_OK(open(properties)->get_chunk_reader(0).status());
  ASSERT_AND_ASSIGN(auto original, std::move(pending).get());
  ASSERT_AND_ASSIGN(auto old_batch, original->get_chunk(0));
  EXPECT_TRUE(old_batch->Equals(*test_batch_));
  original.reset();
  historical.reset();
  for (const auto& version : versions) {
    if (version.extension() == "manifest") {
      ASSERT_STATUS_OK(fs_->DeleteFile(version.path()));
    }
  }
  EXPECT_FALSE(LanceFormat().explore(base_path_, historical_properties).ok());
  FilesystemCache::getInstance().clean();
  // Only version 2 is available now. Exercise direct and cached opens against the old manifest.
  for (bool cache_enabled : {false, true}) {
    (*properties)[PROPERTY_READER_METADATA_CACHE_ENABLE] = cache_enabled;
    auto current = open(properties);
    ASSERT_AND_ASSIGN(auto chunks, current->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto batch, chunks->get_chunk(0));
    EXPECT_TRUE(batch->Equals(*test_batch_));
    ASSERT_AND_ASSIGN(auto taken, current->take({0, 2, 4}, 2));
    ASSERT_AND_ASSIGN(auto async_taken, std::move(current->take_async({0, 2, 4}, 2)).get());
    EXPECT_TRUE(taken->Equals(*async_taken));
    ASSERT_AND_ASSIGN(auto stream, current->get_record_batch_reader());
    ASSERT_AND_ASSIGN(auto rows, arrow::Table::FromRecordBatchReader(stream.get()));
    ASSERT_AND_ASSIGN(auto combined, rows->CombineChunksToBatch());
    EXPECT_TRUE(combined->Equals(*test_batch_));
  }
  EXPECT_EQ(file.properties.at(kDatasetVersionProperty), "1");
  properties->erase(pin);
  EXPECT_FALSE(open(properties)->get_chunk_reader(0).ok());
  for (int64_t fallback : {-1, 0}) {
    (*properties)[pin] = fallback;
    EXPECT_FALSE(open(properties)->get_chunk_reader(0).ok());
    EXPECT_FALSE(std::move(open(properties)->get_chunk_reader_async(0)).get().ok());
  }
  ASSERT_AND_ASSIGN(auto after, fs_->OpenInputFile(path));
  ASSERT_AND_ASSIGN(auto length, after->GetSize());
  ASSERT_AND_ASSIGN(auto reread, after->Read(length));
  EXPECT_TRUE(bytes->Equals(*reread));
  ASSERT_AND_ASSIGN(auto txn, api::transaction::Transaction::Open(fs_, base));
  EXPECT_EQ(txn->GetReadVersion(), revision);
}

TEST_F(LanceBasicTest, ExploreCarriesDatasetSnapshotVersion) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused snapshot-version test uses the local Lance fixture.";
  }

  LanceTableWriter first_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(first_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto first_file, first_writer.Close());

  LanceFormat format;
  auto selectors = std::make_shared<api::Properties>(properties_);
  (*selectors)[PROPERTY_READER_EXTTABLE_SNAPSHOT_ID] = int64_t{-2};
  EXPECT_TRUE(format.explore(base_path_, selectors).status().IsInvalid());
  (*selectors)[PROPERTY_READER_EXTTABLE_SNAPSHOT_ID] = int64_t{-1};
  ASSERT_AND_ASSIGN(auto first_plan, format.explore(base_path_, selectors));
  auto& first_snapshot_files = first_plan.files;
  EXPECT_EQ(first_plan.snapshot_id, 1);
  ASSERT_EQ(first_snapshot_files.size(), 1);
  auto first_version = first_snapshot_files[0].properties.find(kDatasetVersionProperty);
  ASSERT_NE(first_version, first_snapshot_files[0].properties.end());
  EXPECT_EQ(first_version->second, "1");

  LanceTableWriter second_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(second_writer.Write(test_batch_));
  std::barrier start(2);
  auto append = std::async(std::launch::async, [&] {
    start.arrive_and_wait();
    return second_writer.Close();
  });
  start.arrive_and_wait();
  ASSERT_AND_ASSIGN(auto racing_plan, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& racing = racing_plan.files;
  ASSERT_AND_ASSIGN(auto second_file, append.get());
  ASSERT_TRUE(racing_plan.snapshot_id == 1 || racing_plan.snapshot_id == 2);
  ASSERT_EQ(racing.size(), *racing_plan.snapshot_id);
  for (const auto& file : racing) {
    EXPECT_EQ(file.properties.at(kDatasetVersionProperty), std::to_string(*racing_plan.snapshot_id));
  }

  ASSERT_AND_ASSIGN(auto second_plan, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& second_snapshot_files = second_plan.files;
  EXPECT_EQ(second_plan.snapshot_id, 2);
  ASSERT_EQ(second_snapshot_files.size(), 2);
  for (const auto& file : second_snapshot_files) {
    auto version = file.properties.find(kDatasetVersionProperty);
    ASSERT_NE(version, file.properties.end());
    EXPECT_EQ(version->second, "2");
  }

  auto pinned_properties = properties_;
  ASSERT_EQ(api::SetValue(pinned_properties, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID, "1"), std::nullopt);
  ASSERT_AND_ASSIGN(auto pinned_plan,
                    format.explore(base_path_, std::make_shared<const api::Properties>(pinned_properties)));
  auto& pinned_snapshot_files = pinned_plan.files;
  EXPECT_EQ(pinned_plan.snapshot_id, 1);
  ASSERT_EQ(pinned_snapshot_files.size(), 1);
  auto pinned_version = pinned_snapshot_files[0].properties.find(kDatasetVersionProperty);
  ASSERT_NE(pinned_version, pinned_snapshot_files[0].properties.end());
  EXPECT_EQ(pinned_version->second, "1");
}

TEST_F(LanceBasicTest, SeparateTopLevelReaderCachesShareSameDatasetSnapshot) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused dataset-cache test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());

  LanceFormat format;
  ASSERT_AND_ASSIGN(auto exploration, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& files = exploration.files;
  ASSERT_EQ(files.size(), 1);

  MetadataCache first_reader_cache;
  MetadataCache second_reader_cache;
  const auto key = LanceTableReader::MetaTrait::cache_key(files[0]);
  ASSERT_AND_ASSIGN(auto first_metadata, first_reader_cache.get<LanceTableReader>()->get_or_open(key, [&]() {
    return LanceTableReader::MetaTrait::load_metadata(files[0], std::make_shared<const api::Properties>(properties_),
                                                      nullptr /* key_retriever */);
  }));
  ASSERT_AND_ASSIGN(auto second_metadata, second_reader_cache.get<LanceTableReader>()->get_or_open(key, [&]() {
    return LanceTableReader::MetaTrait::load_metadata(files[0], std::make_shared<const api::Properties>(properties_),
                                                      nullptr /* key_retriever */);
  }));

  EXPECT_EQ(first_metadata->payload.dataset.get(), second_metadata->payload.dataset.get());
}

TEST_F(LanceBasicTest, ConcurrentMetadataLoadsShareSameDatasetSnapshot) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused dataset-cache test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());

  LanceFormat format;
  ASSERT_AND_ASSIGN(auto exploration, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& files = exploration.files;
  ASSERT_EQ(files.size(), 1);

  constexpr size_t kReaderCount = 8;
  std::barrier start(kReaderCount);
  std::vector<std::future<arrow::Result<LanceTableReader::MetaTrait::MetadataPtr>>> futures;
  futures.reserve(kReaderCount);
  for (size_t i = 0; i < kReaderCount; ++i) {
    futures.emplace_back(std::async(std::launch::async, [&]() {
      start.arrive_and_wait();
      return LanceTableReader::MetaTrait::load_metadata(files[0], std::make_shared<const api::Properties>(properties_),
                                                        nullptr /* key_retriever */);
    }));
  }

  std::vector<LanceTableReader::MetaTrait::MetadataPtr> metadata;
  metadata.reserve(kReaderCount);
  for (auto& future : futures) {
    ASSERT_AND_ASSIGN(auto loaded, future.get());
    metadata.emplace_back(std::move(loaded));
  }
  for (size_t i = 1; i < metadata.size(); ++i) {
    EXPECT_EQ(metadata[0]->payload.dataset.get(), metadata[i]->payload.dataset.get());
  }
}

// Lance trusts what it reads from a file, such as offsets and type names, and panics on
// some values that a corrupt file has. Only the call must fail then: a panic that reaches
// C++ aborts the process. The error is Invalid, because callers retry an IOError.
TEST_F(LanceBasicTest, CorruptFileFailsOnlyTheCall) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused corruption test uses the local Lance fixture.";
  }
  auto* subtree = dynamic_cast<arrow::fs::SubTreeFileSystem*>(fs_.get());
  ASSERT_NE(subtree, nullptr);

  const auto properties = std::make_shared<const api::Properties>(properties_);
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, false, 5000));
  LanceTableWriter writer(base_path_, schema_, properties);
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());

  std::string manifest_path;
  std::string data_path;
  const auto dataset_path = boost::filesystem::path(subtree->base_path()) / arrow_base_path_;
  for (boost::filesystem::recursive_directory_iterator it(dataset_path), end; it != end; ++it) {
    if (it->path().extension() == ".manifest") {
      manifest_path = it->path().string();
    } else if (it->path().extension() == ".lance") {
      data_path = it->path().string();
    }
  }
  ASSERT_FALSE(manifest_path.empty());
  ASSERT_FALSE(data_path.empty());

  // Runs call while bytes replace those that end distance bytes before the end of the file.
  const auto with_corruption = [](const std::string& path, int64_t distance, const std::string& bytes,
                                  const auto& call) -> arrow::Status {
    const auto size = static_cast<int64_t>(bytes.size());
    const auto offset = static_cast<int64_t>(boost::filesystem::file_size(path)) - distance - size;
    std::string original(bytes.size(), 0);
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekg(offset).read(original.data(), size);
    file.seekp(offset).write(bytes.data(), size).flush();
    EXPECT_TRUE(file.good()) << path;
    auto status = call();
    file.seekp(offset).write(original.data(), size).flush();
    EXPECT_TRUE(file.good()) << path;
    return status;
  };

  const auto is_panic = [](const arrow::Status& status) {
    EXPECT_EQ(status.message().find("__RUST_PANICKED__"), std::string::npos) << status.ToString();
    return status.message().find("Lance panicked: ") != std::string::npos;
  };

  // A manifest file ends with the position of the manifest in it, two version numbers and a
  // magic number. This position leaves no room for the manifest.
  LanceFormat format;
  const auto explore = [&] { return format.explore(base_path_, properties).status(); };
  const uint64_t position = boost::filesystem::file_size(manifest_path) - 1;
  const std::string position_bytes(reinterpret_cast<const char*>(&position), sizeof(position));
  const auto explored = with_corruption(manifest_path, 8, position_bytes, explore);
  EXPECT_TRUE(is_panic(explored) && explored.IsInvalid()) << explored.ToString();
  ASSERT_STATUS_OK(explore());

  // Explore does not look at the type names of the fields. The last one in the file belongs to
  // the manifest, an earlier one to the transaction that the file also holds.
  std::ifstream manifest_file(manifest_path, std::ios::binary);
  const std::string manifest{std::istreambuf_iterator<char>(manifest_file), std::istreambuf_iterator<char>()};
  const auto type_name = manifest.rfind("int64");
  ASSERT_NE(type_name, std::string::npos);
  const auto type_name_distance = static_cast<int64_t>(manifest.size() - type_name - 5);
  for (const bool async : {false, true}) {
    const auto open = [&]() -> arrow::Status {
      ARROW_ASSIGN_OR_RAISE(auto result, format.explore(base_path_, properties));
      return async ? format.create_reader_async(schema_, result.files[0], properties, {}, nullptr).get().status()
                   : format.create_reader(schema_, result.files[0], properties, {}, nullptr).status();
    };
    const auto opened = with_corruption(manifest_path, type_name_distance, "int65", open);
    EXPECT_TRUE(is_panic(opened) && opened.IsInvalid()) << opened.ToString();
    ASSERT_STATUS_OK(open());
  }

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(properties, fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  LanceTableReader reader(fs_, ToMilvusLanceUri(lance_uri, fs_config.address), 0, schema_, properties);
  ASSERT_STATUS_OK(reader.open());
  for (const bool async : {false, true}) {
    const auto read = [&]() -> arrow::Status {
      ARROW_ASSIGN_OR_RAISE(auto rows, async ? reader.read_with_range_async(0, batch->num_rows()).get()
                                             : reader.read_with_range(0, batch->num_rows()));
      return rows->ToRecordBatches().status();
    };
    // The repetition index of the last page lies within this distance from the end of the file.
    // Its entries are 16 bytes long and aligned.
    int panics = 0;
    for (int64_t distance = boost::filesystem::file_size(data_path) % 16; distance < 4096; distance += 16) {
      const auto status = with_corruption(data_path, distance, std::string(16, '\xFF'), read);
      if (is_panic(status)) {
        ++panics;
        EXPECT_TRUE(status.IsInvalid()) << status.ToString();
      }
    }
    EXPECT_GT(panics, 0) << "Lance reports these corrupt pages as errors now: corrupt another page";
    // The file starts with the first page. Lance decodes it in a task of its own and returns the
    // panic of that task as an error.
    const auto start = static_cast<int64_t>(boost::filesystem::file_size(data_path)) - 16;
    const auto decoded = with_corruption(data_path, start, std::string(16, '\xFF'), read);
    EXPECT_TRUE(is_panic(decoded) && decoded.IsInvalid()) << decoded.ToString();
    EXPECT_NE(decoded.message().find(" panicked with message "), std::string::npos) << decoded.ToString();
    ASSERT_STATUS_OK(read());
  }
}

// C++ code can continue an async call on the runtime thread that completed it. Tokio does not
// allow a blocking call there: it panics before it polls the future. Only the call must fail.
TEST_F(LanceBasicTest, BlockingCallOnRuntimeThreadFails) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused runtime test uses the local Lance fixture.";
  }

  const auto properties = std::make_shared<const api::Properties>(properties_);
  LanceTableWriter writer(base_path_, schema_, properties);
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(properties, fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  LanceTableReader reader(fs_, ToMilvusLanceUri(lance_uri, fs_config.address), 0, schema_, properties);
  ASSERT_STATUS_OK(reader.open());
  ASSERT_AND_ASSIGN(auto rows, reader.read_with_range(0, test_batch_->num_rows()));

  std::shared_ptr<arrow::RecordBatch> batch;
  const auto blocking_calls = [&]() -> std::array<arrow::Status, 2> {
    return {reader.read_with_range(0, 1).status(), rows->ReadNext(&batch)};
  };

  std::promise<std::array<arrow::Status, 2>> promise;
  std::function<void()> continuation = [&] { promise.set_value(blocking_calls()); };
  ASSERT_STATUS_OK(BlockingDataset::ResolveLatestVersionAsync(
      lance_uri, fs_, ToReaderOptions(fs_config),
      [](void* context, uint64_t, const char*) { (*static_cast<std::function<void()>*>(context))(); }, &continuation));
  for (const auto& status : promise.get_future().get()) {
    EXPECT_TRUE(status.IsInvalid()) << status.ToString();
    EXPECT_NE(status.message().find("Lance panicked: Cannot start a runtime"), std::string::npos) << status.ToString();
  }

  // The runtime and the stream still work.
  for (const auto& status : blocking_calls()) {
    ASSERT_STATUS_OK(status);
  }
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->num_rows(), test_batch_->num_rows());
}

TEST_F(LanceBasicTest, FailedDatasetOpenDoesNotPoisonGlobalCache) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused dataset-cache test uses the local Lance fixture.";
  }

  ASSERT_AND_ASSIGN(auto fs_config,
                    FilesystemCache::resolve_config(std::make_shared<const api::Properties>(properties_), base_path_));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  api::ColumnGroupFile file{
      .path = MakeLanceUri(ToMilvusLanceUri(lance_uri, fs_config.address), 0),
      .start_index = 0,
      .end_index = test_batch_->num_rows(),
      .properties = {{kDatasetVersionProperty, "1"}},
  };

  auto missing_result = LanceTableReader::MetaTrait::load_metadata(
      file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */);
  ASSERT_FALSE(missing_result.ok());

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());

  ASSERT_AND_ASSIGN(auto metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  EXPECT_NE(metadata->payload.dataset, nullptr);
}

TEST_F(LanceBasicTest, MissingDatasetSnapshotVersionResolvesLatestAndSharesIt) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused dataset-cache test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_EQ(file.properties.find(kDatasetVersionProperty), file.properties.end());

  ASSERT_AND_ASSIGN(auto first_metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  ASSERT_AND_ASSIGN(auto second_metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));

  EXPECT_EQ(first_metadata->payload.dataset.get(), second_metadata->payload.dataset.get());
}

TEST_F(LanceBasicTest, LatestVersionFallbackDoesNotReadDatasetManifest) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused latest-version test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  ASSERT_AND_ASSIGN(auto fs_config, FilesystemCache::resolve_config(
                                        std::make_shared<const api::Properties>(properties_), parsed_uri.first));

  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);
  metrics->Reset();

  ASSERT_AND_ASSIGN(auto version, BlockingDataset::ResolveLatestVersion(ToStandardLanceUri(parsed_uri.first), fs_,
                                                                        ToReaderOptions(fs_config)));
  EXPECT_EQ(version, 1);
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);

  ASSERT_AND_ASSIGN(auto dataset, BlockingDataset::Open(ToStandardLanceUri(parsed_uri.first), fs_,
                                                        ToReaderOptions(fs_config), version));
  ASSERT_NE(dataset, nullptr);
  EXPECT_GT(metrics->GetReadBytes(), 0);
}

TEST_F(LanceBasicTest, VersionedFileOpensExploredSnapshot) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused snapshot-version test uses the local Lance fixture.";
  }

  LanceTableWriter first_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(first_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto first_file, first_writer.Close());

  LanceFormat format;
  ASSERT_AND_ASSIGN(auto first_plan, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& first_snapshot_files = first_plan.files;
  ASSERT_EQ(first_snapshot_files.size(), 1);

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  ASSERT_AND_ASSIGN(auto storage_options, ToWriterOptions(fs_config));
  ASSERT_STATUS_OK(BlockingDataset::DeleteRows(lance_uri, "id < 10", storage_options));

  ASSERT_AND_ASSIGN(auto metadata, LanceTableReader::MetaTrait::load_metadata(
                                       first_snapshot_files[0], std::make_shared<const api::Properties>(properties_),
                                       nullptr /* key_retriever */));
  EXPECT_EQ(metadata->payload.dataset->Version(), 1);

  ASSERT_AND_ASSIGN(auto reader,
                    format.create_reader(schema_, first_snapshot_files[0],
                                         std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto row_groups, reader->get_chunk_metadatas());
  ASSERT_FALSE(row_groups.empty());
  EXPECT_EQ(row_groups.back().end_offset, test_batch_->num_rows());
}

TEST_F(LanceBasicTest, SharedMetadataCacheIsolatesSnapshotVersions) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses the local Lance fixture.";
  }

  properties_[PROPERTY_READER_METADATA_CACHE_ENABLE] = true;
  auto props = std::make_shared<const api::Properties>(properties_);
  LanceTableWriter writer(base_path_, schema_, props);
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  LanceFormat format;
  ASSERT_AND_ASSIGN(auto first, format.explore(base_path_, props));
  ASSERT_AND_ASSIGN(auto uri, ParseLanceUri(file.path));
  ArrowFileSystemConfig config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(props, config));
  ASSERT_AND_ASSIGN(auto options, ToWriterOptions(config));
  ASSERT_STATUS_OK(BlockingDataset::DeleteRows(ToStandardLanceUri(uri.first), "id = 0", options));
  ASSERT_AND_ASSIGN(auto second, format.explore(base_path_, props));
  ASSERT_EQ(first.snapshot_id, 1);
  ASSERT_EQ(second.snapshot_id, 2);
  ASSERT_EQ(first.files.size(), 1);
  ASSERT_EQ(second.files.size(), 1);
  ASSERT_EQ(first.files.front().path, second.files.front().path);
  ASSERT_FALSE(second.files.front().Get<std::string>(api::kPropertyFingerprint).empty());
  EXPECT_NE(first.files.front().Get<std::string>(api::kPropertyFingerprint),
            second.files.front().Get<std::string>(api::kPropertyFingerprint));

  const auto columns = schema_->field_names();
  for (bool async : {false, true}) {
    SCOPED_TRACE(async);
    MetadataCache cache(true);
    auto open = [&](const ExploreResult& plan, int64_t version) {
      auto selected = std::make_shared<api::Properties>(properties_);
      (*selected)[PROPERTY_READER_EXTTABLE_SNAPSHOT_ID] = version;
      auto group = std::make_shared<api::ColumnGroup>(api::ColumnGroup{columns, LOON_FORMAT_LANCE_TABLE, plan.files});
      if (async) {
        return api::ColumnGroupReader::create_async(schema_, group, columns, selected, nullptr, "", cache).get();
      }
      return api::ColumnGroupReader::create(schema_, group, columns, selected, nullptr, "", cache);
    };
    ASSERT_STATUS_OK(open(first, 1).status());
    ASSERT_TRUE(
        cache.get<LanceTableReader>()->get(LanceTableReader::MetaTrait::cache_key(first.files.front())).has_value());
    EXPECT_FALSE(open(first, 999).ok());
    ASSERT_AND_ASSIGN(auto current, open(second, 2));
    ASSERT_AND_ASSIGN(auto batch, current->get_chunk(0));
    EXPECT_EQ(std::static_pointer_cast<arrow::Int64Array>(batch->column(0))->Value(0), 1);
    for (int64_t fallback : {-1, 0}) {
      ASSERT_AND_ASSIGN(auto original, open(first, fallback));
      ASSERT_AND_ASSIGN(auto rows, original->get_chunk(0));
      EXPECT_EQ(std::static_pointer_cast<arrow::Int64Array>(rows->column(0))->Value(0), 0);
    }
  }
}

TEST_F(LanceBasicTest, InvalidDatasetSnapshotVersionIsRejected) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused snapshot-version test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  file.properties[kDatasetVersionProperty] = "invalid";

  LanceFormat format;
  auto direct_result =
      format.create_reader(schema_, file, std::make_shared<const api::Properties>(properties_), {}, nullptr);
  ASSERT_FALSE(direct_result.ok());
  EXPECT_TRUE(direct_result.status().IsInvalid()) << direct_result.status().ToString();

  auto invalid_result = LanceTableReader::MetaTrait::load_metadata(
      file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */);
  ASSERT_FALSE(invalid_result.ok());
  EXPECT_TRUE(invalid_result.status().IsInvalid()) << invalid_result.status().ToString();

  file.properties[kDatasetVersionProperty] = "0";
  ASSERT_AND_ASSIGN(auto latest_metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  EXPECT_EQ(latest_metadata->payload.dataset->Version(), 1);
}

TEST_F(LanceBasicTest, CachedMetadataUsesSelectedDataset) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused snapshot-version test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  ASSERT_EQ(file.properties.find(kDatasetVersionProperty), file.properties.end());

  ASSERT_AND_ASSIGN(auto metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  EXPECT_EQ(metadata->payload.dataset->Version(), 1);

  // The selected dataset governs legacy, latest, matching and retained manifest entries.
  for (const char* version : {"", "0", "1", "2"}) {
    if (*version) {
      file.properties[kDatasetVersionProperty] = version;
    }
    ASSERT_AND_ASSIGN(auto reader, LanceTableReader::MetaTrait::create_from_metadata(metadata, file, schema_, {}, ""));
    ASSERT_AND_ASSIGN(auto batch, reader->get_chunk(0));
    EXPECT_TRUE(batch->Equals(*test_batch_));
  }

  file.path = base_path_ + "-other?fragment_id=0";
  EXPECT_TRUE(LanceTableReader::MetaTrait::create_from_metadata(metadata, file, schema_, {}, "").status().IsInvalid());
}

TEST_F(LanceBasicTest, DifferentFragmentsShareDatasetMetadata) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused metadata-cache reproduction uses the local Lance fixture.";
  }

  LanceTableWriter first_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(first_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto first_file, first_writer.Close());

  LanceTableWriter second_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(second_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto second_file, second_writer.Close());
  ASSERT_NE(first_file.path, second_file.path);

  const std::vector<api::ColumnGroupFile> files = {std::move(first_file), std::move(second_file)};
  auto cache = FormatReaderMetadataCache<LanceTableReader>::Make();
  size_t metadata_load_count = 0;
  std::vector<LanceTableReader::MetaTrait::MetadataPtr> loaded_metadata;
  std::vector<std::shared_ptr<LanceTableReader>> readers;
  loaded_metadata.reserve(files.size());
  readers.reserve(files.size());

  ASSERT_EQ(LanceTableReader::MetaTrait::cache_key(files[0]), LanceTableReader::MetaTrait::cache_key(files[1]));

  for (size_t i = 0; i < files.size(); ++i) {
    const auto key = LanceTableReader::MetaTrait::cache_key(files[i]);
    std::cout << "[ LANCE_METADATA_CACHE_KEY ] key=" << key << std::endl;
    ASSERT_AND_ASSIGN(
        auto metadata, cache->get_or_open(key, [&]() -> arrow::Result<LanceTableReader::MetaTrait::MetadataPtr> {
          ++metadata_load_count;
          std::cout << "[ LANCE_METADATA_CACHE_MISS ] key=" << key << std::endl;
          return LanceTableReader::MetaTrait::load_metadata(
              files[i], std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */);
        }));
    ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(files[i].path));
    std::cout << "[ LANCE_DATASET ] fragment_id=" << parsed_uri.second
              << ", dataset=" << metadata->payload.dataset.get() << std::endl;
    ASSERT_AND_ASSIGN(auto reader, LanceTableReader::MetaTrait::create_from_metadata(metadata, files[i], schema_,
                                                                                     std::vector<std::string>{}, ""));
    ASSERT_AND_ASSIGN(auto row_group_infos, reader->get_chunk_metadatas());
    ASSERT_FALSE(row_group_infos.empty());
    loaded_metadata.emplace_back(metadata);
    readers.emplace_back(std::move(reader));
  }

  ASSERT_EQ(loaded_metadata.size(), 2);
  EXPECT_EQ(metadata_load_count, 1);
  EXPECT_EQ(loaded_metadata[0].get(), loaded_metadata[1].get());
  EXPECT_EQ(loaded_metadata[0]->payload.dataset.get(), loaded_metadata[1]->payload.dataset.get());
  EXPECT_TRUE(loaded_metadata[0]->row_group_infos.empty());
  EXPECT_NE(readers[0].get(), readers[1].get());

  std::weak_ptr<BlockingDataset> weak_dataset = loaded_metadata[0]->payload.dataset;
  readers.clear();
  loaded_metadata.clear();
  cache.reset();
  EXPECT_TRUE(weak_dataset.expired());
}

TEST_F(LanceBasicTest, DifferentBaseUrisDoNotShareDataset) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused dataset-cache test uses the local Lance fixture.";
  }

  LanceTableWriter first_writer(base_path_ + "/first", schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(first_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto first_file, first_writer.Close());

  LanceTableWriter second_writer(base_path_ + "/second", schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(second_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto second_file, second_writer.Close());

  ASSERT_AND_ASSIGN(auto first_uri, ParseLanceUri(first_file.path));
  ASSERT_AND_ASSIGN(auto second_uri, ParseLanceUri(second_file.path));
  ASSERT_NE(first_uri.first, second_uri.first);

  ASSERT_AND_ASSIGN(auto first_metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        first_file, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  ASSERT_AND_ASSIGN(auto second_metadata, LanceTableReader::MetaTrait::load_metadata(
                                              second_file, std::make_shared<const api::Properties>(properties_),
                                              nullptr /* key_retriever */));
  EXPECT_NE(first_metadata->payload.dataset.get(), second_metadata->payload.dataset.get());
}

TEST_F(LanceBasicTest, DifferentFilesystemCacheKeysDoNotShareDataset) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused filesystem-identity test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());

  LanceFormat format;
  ASSERT_AND_ASSIGN(auto exploration, format.explore(base_path_, std::make_shared<const api::Properties>(properties_)));
  auto& files = exploration.files;
  ASSERT_EQ(files.size(), 1);

  auto alternate_properties = properties_;
  api::SetValue(alternate_properties, PROPERTY_FS_ROOT_PATH, "/tmp/milvus-storage-test/.");
  ASSERT_AND_ASSIGN(auto first_config, FilesystemCache::resolve_config(
                                           std::make_shared<const api::Properties>(properties_), files[0].path));
  ASSERT_AND_ASSIGN(
      auto alternate_config,
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(alternate_properties), files[0].path));
  ASSERT_NE(first_config.GetCacheKey(), alternate_config.GetCacheKey());

  ASSERT_AND_ASSIGN(auto first_metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        files[0], std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  ASSERT_AND_ASSIGN(
      auto alternate_metadata,
      LanceTableReader::MetaTrait::load_metadata(
          files[0], std::make_shared<const api::Properties>(alternate_properties), nullptr /* key_retriever */));
  EXPECT_NE(first_metadata->payload.dataset.get(), alternate_metadata->payload.dataset.get());
}

TEST_F(LanceBasicTest, SeparateTopLevelReaderCachesDoNotShareDataset) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused dataset-cache test uses the local Lance fixture.";
  }

  LanceTableWriter first_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(first_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto first_file, first_writer.Close());
  const auto key = LanceTableReader::MetaTrait::cache_key(first_file);

  // ReaderImpl owns one MetadataCache. Independent handles here model two
  // top-level readers with independent Dataset metadata.
  MetadataCache first_reader_cache;
  ASSERT_AND_ASSIGN(auto first_metadata, first_reader_cache.get<LanceTableReader>()->get_or_open(key, [&]() {
    return LanceTableReader::MetaTrait::load_metadata(first_file, std::make_shared<const api::Properties>(properties_),
                                                      nullptr /* key_retriever */);
  }));

  LanceTableWriter second_writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(second_writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto second_file, second_writer.Close());
  ASSERT_EQ(key, LanceTableReader::MetaTrait::cache_key(second_file));

  ASSERT_AND_ASSIGN(auto first_metadata_again, first_reader_cache.get<LanceTableReader>()->get_or_open(key, [&]() {
    return LanceTableReader::MetaTrait::load_metadata(second_file, std::make_shared<const api::Properties>(properties_),
                                                      nullptr /* key_retriever */);
  }));
  ASSERT_EQ(first_metadata.get(), first_metadata_again.get());
  auto stale_fragment_result = LanceTableReader::MetaTrait::create_from_metadata(
      first_metadata_again, second_file, schema_, std::vector<std::string>{}, "");
  EXPECT_FALSE(stale_fragment_result.ok());

  MetadataCache second_reader_cache;
  ASSERT_AND_ASSIGN(auto second_metadata, second_reader_cache.get<LanceTableReader>()->get_or_open(key, [&]() {
    return LanceTableReader::MetaTrait::load_metadata(second_file, std::make_shared<const api::Properties>(properties_),
                                                      nullptr /* key_retriever */);
  }));
  ASSERT_AND_ASSIGN(auto second_reader, LanceTableReader::MetaTrait::create_from_metadata(
                                            second_metadata, second_file, schema_, std::vector<std::string>{}, ""));

  EXPECT_NE(first_metadata->payload.dataset.get(), second_metadata->payload.dataset.get());
}

TEST_F(LanceBasicTest, SameFragmentMetadataIsReusedWithinReaderCache) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused metadata-cache test uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto file, writer.Close());

  MetadataCache reader_cache;
  auto cache = reader_cache.get<LanceTableReader>();
  const auto key = LanceTableReader::MetaTrait::cache_key(file);
  size_t metadata_load_count = 0;
  auto load_metadata = [&]() -> arrow::Result<LanceTableReader::MetaTrait::MetadataPtr> {
    ++metadata_load_count;
    return LanceTableReader::MetaTrait::load_metadata(file, std::make_shared<const api::Properties>(properties_),
                                                      nullptr /* key_retriever */);
  };

  ASSERT_AND_ASSIGN(auto first_metadata, cache->get_or_open(key, load_metadata));
  ASSERT_AND_ASSIGN(auto second_metadata, cache->get_or_open(key, load_metadata));
  EXPECT_EQ(metadata_load_count, 1);
  EXPECT_EQ(first_metadata.get(), second_metadata.get());
}

TEST_F(LanceBasicTest, TestBasic) {
  size_t num_of_batches = 10;
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  // Build Lance URI from relative path
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  ASSERT_AND_ASSIGN(auto storage_options, milvus_storage::lance::ToWriterOptions(fs_config));
  const auto reader_uri = ToMilvusLanceUri(lance_uri, fs_config.address);

  // write without flush, single fragment
  {
    LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
    for (int i = 0; i < num_of_batches; i++) {
      ASSERT_STATUS_OK(writer.Write(test_batch_));
    }
    ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
    ASSERT_EQ(cgfile.end_index, test_batch_->num_rows() * num_of_batches);
  }

  auto verify_reader = [&]() {
    ASSERT_AND_ASSIGN(auto read_dataset, BlockingDataset::Open(lance_uri, fs_, ToReaderOptions(fs_config)));
    ASSERT_AND_ASSIGN(auto fragment_ids, read_dataset->GetAllFragmentIds());

    uint64_t total_rows = 0;
    for (const auto& fragment_id : fragment_ids) {
      LanceTableReader reader(fs_, reader_uri, fragment_id, schema_,
                              std::make_shared<const api::Properties>(properties_));
      ASSERT_STATUS_OK(reader.open());
      ASSERT_AND_ASSIGN(auto rgs, reader.get_chunk_metadatas());
      ASSERT_FALSE(rgs.empty());
      total_rows += rgs.back().end_offset;
    }
    ASSERT_EQ(total_rows, test_batch_->num_rows() * num_of_batches);
  };

  verify_reader();
  ASSERT_STATUS_OK(DeleteTestDir(fs_, arrow_base_path_));
  ASSERT_STATUS_OK(CreateTestDir(fs_, arrow_base_path_));

  // write with flush, multiple fragments
  {
    LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
    for (int i = 0; i < num_of_batches; i++) {
      ASSERT_STATUS_OK(writer.Write(test_batch_));
      ASSERT_STATUS_OK(writer.Flush());
    }
    ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
    ASSERT_EQ(cgfile.end_index, test_batch_->num_rows() * num_of_batches);
  }

  verify_reader();
}

TEST_F(LanceBasicTest, TestReaderHandlesFragmentMissingNullableDatasetColumn) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  ASSERT_AND_ASSIGN(auto original_schema, CreateTestSchema({true, true, false, false}));
  ASSERT_AND_ASSIGN(auto original_batch,
                    CreateTestData(original_schema, 0, false, 100, 4, 50, {true, true, false, false}));

  auto evolved_fields = original_schema->fields();
  evolved_fields.push_back(
      arrow::field("new_column", arrow::int32(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"102"})));
  auto evolved_schema = arrow::schema(std::move(evolved_fields));
  ASSERT_AND_ASSIGN(auto new_column, arrow::MakeArrayOfNull(arrow::int32(), original_batch->num_rows()));
  auto evolved_columns = original_batch->columns();
  evolved_columns.push_back(std::move(new_column));
  auto evolved_batch = arrow::RecordBatch::Make(evolved_schema, original_batch->num_rows(), std::move(evolved_columns));

  LanceTableWriter initial_writer(base_path_, evolved_schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(initial_writer.Write(evolved_batch));
  ASSERT_AND_ASSIGN(auto initial_file, initial_writer.Close());

  // Lance permits an appended fragment to omit nullable dataset columns. This
  // has the same dataset-schema/physical-fragment shape as an old fragment
  // after a nullable column is added through schema evolution.
  LanceTableWriter append_writer(base_path_, original_schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(append_writer.Write(original_batch));
  ASSERT_AND_ASSIGN(auto appended_file, append_writer.Close());

  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(appended_file.path));

  LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, nullptr,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_EQ(reader.get_schema()->num_fields(), evolved_schema->num_fields());

  ASSERT_AND_ASSIGN(auto row_groups, reader.get_chunk_metadatas());
  ASSERT_FALSE(row_groups.empty());
  for (size_t row_group_index = 0; row_group_index < row_groups.size(); ++row_group_index) {
    ASSERT_AND_ASSIGN(auto memory_sizes, reader.get_rg_column_memsz(row_group_index));
    ASSERT_EQ(memory_sizes.size(), static_cast<size_t>(evolved_schema->num_fields()));
    EXPECT_EQ(memory_sizes.back(), 0);
  }

  ASSERT_AND_ASSIGN(auto table, reader.take({0, 1}));
  ASSERT_EQ(table->num_columns(), evolved_schema->num_fields());
  ASSERT_EQ(table->column(evolved_schema->num_fields() - 1)->null_count(), 2);
}

TEST_F(LanceBasicTest, TestRead) {
  ASSERT_AND_ASSIGN(auto large_batch, CreateTestData(schema_, 0, false, 200000));

  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  // Build Lance URI from relative path
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  ASSERT_AND_ASSIGN(auto storage_options, milvus_storage::lance::ToWriterOptions(fs_config));
  const auto reader_uri = ToMilvusLanceUri(lance_uri, fs_config.address);

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(large_batch));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_EQ(cgfile.end_index, large_batch->num_rows());

  ASSERT_AND_ASSIGN(auto read_dataset, BlockingDataset::Open(lance_uri, fs_, ToReaderOptions(fs_config)));

  ASSERT_AND_ASSIGN(auto fragment_ids, read_dataset->GetAllFragmentIds());
  // The splitting conditions(`WriteParams`) in lance are very strict.
  // So the default setting will only generate one fragment.
  ASSERT_EQ(fragment_ids.size(), 1);
  LanceTableReader reader(fs_, reader_uri, fragment_ids[0], schema_,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_AND_ASSIGN(auto rgs, reader.get_chunk_metadatas());
  ASSERT_FALSE(rgs.empty());
  ASSERT_EQ(rgs.back().end_offset, large_batch->num_rows());
  ArrowSchema fragment_schema{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*schema_, &fragment_schema));
  ASSERT_AND_ASSIGN(auto fragment_reader,
                    BlockingFragmentReader::Open(*read_dataset, fragment_ids[0], fragment_schema));
  ASSERT_AND_ASSIGN(auto fragment_column_memory_sizes, fragment_reader->EstimateFragmentColumnMemory());
  ASSERT_EQ(fragment_column_memory_sizes.size(), schema_->num_fields());
  auto estimated_memory_size =
      std::accumulate(rgs.begin(), rgs.end(), uint64_t{0},
                      [](uint64_t total, const ChunkMetadata& rg) { return total + rg.memory_size; });
  ASSERT_AND_ASSIGN(auto fragment_memory_size, fragment_reader->EstimateFragmentMemory());
  ASSERT_EQ(estimated_memory_size, fragment_memory_size);
  ASSERT_EQ(std::accumulate(fragment_column_memory_sizes.begin(), fragment_column_memory_sizes.end(), uint64_t{0}),
            estimated_memory_size);
  for (size_t row_group_index = 0; row_group_index < rgs.size(); ++row_group_index) {
    ASSERT_AND_ASSIGN(auto memory_sizes, reader.get_rg_column_memsz(row_group_index));
    ASSERT_EQ(memory_sizes.size(), schema_->num_fields());
    ASSERT_EQ(std::accumulate(memory_sizes.begin(), memory_sizes.end(), uint64_t{0}), rgs[row_group_index].memory_size);
  }

  auto verify_recordbatch = [&](const std::shared_ptr<arrow::RecordBatch>& batch, auto start_ridx, auto num_of_row) {
    ASSERT_EQ(batch->num_rows(), num_of_row);
    auto id_column = std::static_pointer_cast<arrow::Int64Array>(batch->column(0));
    for (int i = 0; i < num_of_row; i++) {
      ASSERT_EQ(id_column->Value(i), start_ridx + i);
    }
  };

  // get chunk && read range
  {
    for (size_t rg_idx = 0; rg_idx < rgs.size(); rg_idx++) {
      ASSERT_AND_ASSIGN(auto chunk, reader.get_chunk(rg_idx));
      verify_recordbatch(chunk, rgs[rg_idx].start_offset, rgs[rg_idx].end_offset - rgs[rg_idx].start_offset);

      ASSERT_AND_ASSIGN(auto rbreader, reader.read_with_range(rgs[rg_idx].start_offset, rgs[rg_idx].end_offset));
      ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(rbreader.get()));
      ASSERT_AND_ASSIGN(auto result_batch, table->CombineChunksToBatch());  // for test
      verify_recordbatch(result_batch, rgs[rg_idx].start_offset, rgs[rg_idx].end_offset - rgs[rg_idx].start_offset);
    }
    ASSERT_GT(estimated_memory_size, 0);
  }

  // get chunks
  {
    std::vector<int> chunk_ids(rgs.size());
    std::iota(chunk_ids.begin(), chunk_ids.end(), 0);
    ASSERT_AND_ASSIGN(auto chunks, reader.get_chunks(chunk_ids));
    ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatches(chunks));
    ASSERT_AND_ASSIGN(auto result_batch, table->CombineChunksToBatch());  // for test
    verify_recordbatch(result_batch, 0, rgs.back().end_offset);
  }

  // test projection
  {
    ASSERT_AND_ASSIGN(auto projection_schema, CreateTestSchema({true, true, false, false}));

    LanceTableReader projection_reader(fs_, reader_uri, fragment_ids[0], projection_schema,
                                       std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(projection_reader.open());
    ASSERT_AND_ASSIGN(auto projection_rgs, projection_reader.get_chunk_metadatas());
    ASSERT_EQ(projection_rgs.size(), rgs.size());
    for (size_t rg_idx = 0; rg_idx < rgs.size(); ++rg_idx) {
      ASSERT_EQ(projection_rgs[rg_idx].start_offset, rgs[rg_idx].start_offset);
      ASSERT_EQ(projection_rgs[rg_idx].end_offset, rgs[rg_idx].end_offset);
      ASSERT_EQ(projection_rgs[rg_idx].memory_size, rgs[rg_idx].memory_size);
      ASSERT_AND_ASSIGN(auto projection_memory_sizes, projection_reader.get_rg_column_memsz(rg_idx));
      ASSERT_AND_ASSIGN(auto memory_sizes, reader.get_rg_column_memsz(rg_idx));
      ASSERT_EQ(projection_memory_sizes, memory_sizes);
    }

    for (size_t rg_idx = 0; rg_idx < rgs.size(); rg_idx++) {
      ASSERT_AND_ASSIGN(auto chunk, projection_reader.get_chunk(rg_idx));
      verify_recordbatch(chunk, rgs[rg_idx].start_offset, rgs[rg_idx].end_offset - rgs[rg_idx].start_offset);

      ASSERT_AND_ASSIGN(auto rbreader,
                        projection_reader.read_with_range(rgs[rg_idx].start_offset, rgs[rg_idx].end_offset));
      ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(rbreader.get()));
      ASSERT_AND_ASSIGN(auto result_batch, table->CombineChunksToBatch());  // for test
      verify_recordbatch(result_batch, rgs[rg_idx].start_offset, rgs[rg_idx].end_offset - rgs[rg_idx].start_offset);
    }
  }
}

TEST_F(LanceBasicTest, TalonOpenOnlyRoutesLanceV2FootersWithoutExtraReads) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This test wraps the real local fixture in Talon.";
  }
  class CountingOpenFileSystem final : public FileSystemProxy {
 public:
    using FileSystemProxy::FileSystemProxy;
    using FileSystemProxy::OpenInputFile;

    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(
        const arrow::fs::FileInfo& info) override {
      input_file_opens.fetch_add(1, std::memory_order_relaxed);
      return FileSystemProxy::OpenInputFile(info);
    }

    std::atomic<int64_t> input_file_opens{0};
  };
  const auto counted_origin = std::make_shared<CountingOpenFileSystem>("", fs_);
  const auto subtree = std::dynamic_pointer_cast<arrow::fs::SubTreeFileSystem>(fs_);
  ASSERT_NE(subtree, nullptr);
  ArrowFileSystemConfig talon_config;
  talon_config.storage_type = "remote";
  talon_config.cloud_provider = kCloudProviderAWS;
  talon_config.bucket_name = "lance-talon-bucket";
  talon_config.talon_mode = TalonMode::Full;
  talon_config.talon_open_only = true;
  talon_config.talon_coordinator = "127.0.0.1:0";
  ASSERT_AND_ASSIGN(auto raw_talon, TalonFileSystemProducer(talon_config, counted_origin).Make());
  auto filesystem = std::make_shared<FileSystemProxy>(talon_config.bucket_name, std::move(raw_talon));
  ASSERT_AND_ASSIGN(auto talon_metrics, filesystem->GetMetrics(kTalonMetricsSource));
  ASSERT_AND_ASSIGN(auto origin_metrics, filesystem->GetMetrics(kOriginMetricsSource));
  auto properties = properties_;
  const auto bucket_root = (boost::filesystem::path(subtree->base_path()) / talon_config.bucket_name).string();
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_ROOT_PATH, bucket_root.c_str()), std::nullopt);
  auto props = std::make_shared<const api::Properties>(properties);
  ArrowFileSystemConfig config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(props, config));
  // This service-free fixture uses a local path mapper beneath a real Talon
  // wrapper. Policy and identity must come from that wrapper's actual config.
  auto options = ToReaderOptions(talon_config);
  options["milvus_fs_is_local"] = "true";
  options["milvus_fs_root_path"] = config.root_path;
  auto full_config = talon_config;
  full_config.talon_open_only = false;
  ASSERT_AND_ASSIGN(auto full_raw_talon, TalonFileSystemProducer(full_config, counted_origin).Make());
  auto full_filesystem = std::make_shared<FileSystemProxy>(full_config.bucket_name, std::move(full_raw_talon));
  ASSERT_AND_ASSIGN(auto full_metrics, full_filesystem->GetMetrics(kTalonMetricsSource));
  ASSERT_AND_ASSIGN(auto full_origin_metrics, full_filesystem->GetMetrics(kOriginMetricsSource));
  const auto io_delta = [](const auto& before, const auto& after) {
    return std::array{after.get_file_info_count - before.get_file_info_count, after.read_count - before.read_count,
                      after.read_bytes - before.read_bytes};
  };
  auto full_options = ToReaderOptions(full_config);
  full_options["milvus_fs_is_local"] = "true";
  full_options["milvus_fs_root_path"] = config.root_path;
  ASSERT_NE(options.at("milvus_fs_cache_key"), full_options.at("milvus_fs_cache_key"));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, true, 32768));
  std::shared_ptr<BlockingDataset> legacy_dataset;
  for (const auto version : {LanceDataStorageFormat::Legacy, LanceDataStorageFormat::V2_1, LanceDataStorageFormat::V2_2,
                             LanceDataStorageFormat::V2_3}) {
    SCOPED_TRACE(static_cast<int>(version));
    const auto path = arrow_base_path_ + "/table-" + std::to_string(static_cast<int>(version));
    LanceTableWriter writer(path, schema_, props, version);
    ASSERT_STATUS_OK(writer.Write(batch));
    ASSERT_AND_ASSIGN(auto file, writer.Close());
    ASSERT_AND_ASSIGN(auto parsed, ParseLanceUri(file.path));
    const auto uri = ToStandardLanceUri(parsed.first);
    const auto before_manifest = talon_metrics->GetReadCount();
    ASSERT_AND_ASSIGN(auto dataset, BlockingDataset::Open(uri, filesystem, options));
    EXPECT_GT(talon_metrics->GetReadCount(), before_manifest);
    if (version == LanceDataStorageFormat::Legacy) {
      legacy_dataset = dataset;
    }
    ASSERT_AND_ASSIGN(auto full_dataset, BlockingDataset::Open(uri, full_filesystem, full_options));
    std::shared_ptr<const FragmentFilesMetadata> retained_footers;
    const auto read_fragment = [&](BlockingDataset& current, auto& talon, auto& origin,
                                   bool expect_talon_data) -> arrow::Result<std::array<std::array<int64_t, 3>, 3>> {
      ArrowSchema exported{};
      const auto before_cold = origin->GetSnapshot();
      const auto before_footer = talon->GetReadCount();
      ARROW_RETURN_NOT_OK(arrow::ExportSchema(*schema_, &exported));
      ARROW_ASSIGN_OR_RAISE(auto reader, BlockingFragmentReader::Open(current, parsed.second, exported));
      EXPECT_GT(talon->GetReadCount(), before_footer);
      const auto after_footer = talon->GetReadCount();
      const auto after_footer_opens = counted_origin->input_file_opens.load(std::memory_order_relaxed);

      ARROW_ASSIGN_OR_RAISE(auto stream, reader->ReadAllAsStream(32768));
      ARROW_ASSIGN_OR_RAISE(auto batches, arrow::ImportRecordBatchReader(&stream));
      ARROW_ASSIGN_OR_RAISE(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
      EXPECT_EQ(table->num_rows(), batch->num_rows());
      if (expect_talon_data) {
        EXPECT_GT(talon->GetReadCount(), after_footer);
      } else {
        EXPECT_EQ(talon->GetReadCount(), after_footer);
      }
      const auto after_cold = origin->GetSnapshot();
      const auto after_cold_opens = counted_origin->input_file_opens.load(std::memory_order_relaxed);
      if (version != LanceDataStorageFormat::Legacy) {
        EXPECT_GT(after_cold_opens, after_footer_opens);
      }

      auto metadata = reader->GetFilesMetadata();
      if (expect_talon_data) {
        retained_footers = metadata;
      }
      const auto before_warm = talon->GetReadCount();
      ARROW_RETURN_NOT_OK(arrow::ExportSchema(*schema_, &exported));
      ARROW_ASSIGN_OR_RAISE(auto warm_reader,
                            BlockingFragmentReader::Open(current, parsed.second, exported, metadata.get()));
      if (version != LanceDataStorageFormat::Legacy) {
        EXPECT_EQ(talon->GetReadCount(), before_warm);
      }
      ARROW_ASSIGN_OR_RAISE(auto warm_stream, warm_reader->ReadAllAsStream(32768));
      ARROW_ASSIGN_OR_RAISE(auto warm_batches, arrow::ImportRecordBatchReader(&warm_stream));
      ARROW_ASSIGN_OR_RAISE(auto warm_table, arrow::Table::FromRecordBatchReader(warm_batches.get()));
      EXPECT_TRUE(warm_table->Equals(*table));
      if (!expect_talon_data) {
        EXPECT_EQ(talon->GetReadCount(), after_footer);
      }
      const auto after_warm = origin->GetSnapshot();
      EXPECT_EQ(counted_origin->input_file_opens.load(std::memory_order_relaxed), after_cold_opens);

      // A footer cache miss reuses the footer handle independently of data reads.
      if (version != LanceDataStorageFormat::Legacy) {
        const auto before_reopen = talon->GetReadCount();
        const auto before_native_opens = counted_origin->input_file_opens.load(std::memory_order_relaxed);
        ARROW_RETURN_NOT_OK(arrow::ExportSchema(*schema_, &exported));
        ARROW_RETURN_NOT_OK(BlockingFragmentReader::Open(current, parsed.second, exported).status());
        EXPECT_GT(talon->GetReadCount(), before_reopen);
        EXPECT_EQ(counted_origin->input_file_opens.load(std::memory_order_relaxed), before_native_opens);

        const auto footer_reads = talon->GetReadCount() - before_reopen;
        const auto before_parallel = talon->GetReadCount();
        std::barrier start(2);
        auto footer_open = std::async(std::launch::async, [&]() -> arrow::Status {
          start.arrive_and_wait();
          ArrowSchema footer_schema{};
          ARROW_RETURN_NOT_OK(arrow::ExportSchema(*schema_, &footer_schema));
          return BlockingFragmentReader::Open(current, parsed.second, footer_schema).status();
        });
        start.arrive_and_wait();
        ARROW_ASSIGN_OR_RAISE(auto parallel_stream, reader->ReadAllAsStream(32768));
        ARROW_ASSIGN_OR_RAISE(auto parallel_batches, arrow::ImportRecordBatchReader(&parallel_stream));
        ARROW_ASSIGN_OR_RAISE(auto parallel_table, arrow::Table::FromRecordBatchReader(parallel_batches.get()));
        ARROW_RETURN_NOT_OK(footer_open.get());
        EXPECT_TRUE(parallel_table->Equals(*table));
        if (!expect_talon_data) {
          EXPECT_EQ(talon->GetReadCount() - before_parallel, footer_reads);
        }
        EXPECT_EQ(counted_origin->input_file_opens.load(std::memory_order_relaxed), before_native_opens);
      }
      return std::array{io_delta(before_cold, after_cold), io_delta(after_cold, after_warm),
                        io_delta(after_warm, origin->GetSnapshot())};
    };
    ASSERT_AND_ASSIGN(auto full_io, read_fragment(*full_dataset, full_metrics, full_origin_metrics, true));
    ASSERT_AND_ASSIGN(auto open_only_io, read_fragment(*dataset, talon_metrics, origin_metrics,
                                                       version == LanceDataStorageFormat::Legacy));
    EXPECT_GT(full_io[0][0], 0);
    EXPECT_GT(full_io[0][1], 0);
    EXPECT_GT(full_io[1][1], 0);
    EXPECT_EQ(open_only_io, full_io);

    if (version != LanceDataStorageFormat::Legacy) {
      // Exercise a native handle cache miss with a retained footer. The
      // exported stream must keep data routing alive after the reader drops.
      dataset.reset();
      ASSERT_AND_ASSIGN(dataset, BlockingDataset::Open(uri, filesystem, options));
      const auto before_cache_miss = talon_metrics->GetReadCount();
      ArrowSchema exported{};
      ASSERT_STATUS_OK(arrow::ExportSchema(*schema_, &exported));
      ASSERT_AND_ASSIGN(auto reader,
                        BlockingFragmentReader::Open(*dataset, parsed.second, exported, retained_footers.get()));
      ASSERT_AND_ASSIGN(auto stream, reader->ReadAllAsStream(32768));
      reader.reset();
      ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
      ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
      EXPECT_EQ(table->num_rows(), batch->num_rows());
      EXPECT_EQ(talon_metrics->GetReadCount(), before_cache_miss);
    }
  }
  ASSERT_STATUS_OK(fs_->DeleteDir(talon_config.bucket_name + "/" + arrow_base_path_));
}

TEST_F(LanceBasicTest, ReadsThroughBoundFilesystemMetrics) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused filesystem metrics assertion uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto dataset,
                    BlockingDataset::Open(ToStandardLanceUri(parsed_uri.first), fs_, ToReaderOptions(fs_config)));
  ASSERT_AND_ASSIGN(auto initial_io_stats, dataset->IOStatsIncremental());
  (void)initial_io_stats;

  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);
  metrics->Reset();

  LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, schema_,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  EXPECT_GT(metrics->GetGetFileInfoCount(), 0);
  ASSERT_AND_ASSIGN(auto open_io_stats, dataset->IOStatsIncremental());
  (void)open_io_stats;
  metrics->Reset();

  ASSERT_AND_ASSIGN(auto chunk, reader.get_chunk(0));
  ASSERT_GT(chunk->num_rows(), 0);
  EXPECT_GT(metrics->GetReadCount(), 0);
  EXPECT_GT(metrics->GetReadBytes(), 0);
  ASSERT_AND_ASSIGN(auto lance_io_stats, dataset->IOStatsIncremental());
  EXPECT_EQ(lance_io_stats.read_bytes, metrics->GetReadBytes());
}

TEST_F(LanceBasicTest, EstimatesAndProjectedReadersShareFileMetadata) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused metadata I/O assertions use the local Lance fixture.";
  }

  constexpr int kColumns = 19;
  arrow::FieldVector fields;
  arrow::ArrayVector arrays;
  for (int column = 0; column < kColumns; ++column) {
    fields.push_back(arrow::field("column_" + std::to_string(column), arrow::utf8()));
    arrays.push_back(test_batch_->GetColumnByName("name"));
  }
  const auto schema = arrow::schema(fields);
  const auto batch = arrow::RecordBatch::Make(schema, test_batch_->num_rows(), arrays);
  LanceTableWriter writer(base_path_, schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto file, writer.Close());
  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = schema->field_names();
  column_group->format = LOON_FORMAT_LANCE_TABLE;
  column_group->files = {file};
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->push_back(std::move(column_group));
  auto reader =
      api::Reader::create(column_groups, schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);
  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  metrics->Reset();
  const auto first_projection = std::make_shared<std::vector<std::string>>(std::vector<std::string>{fields[0]->name()});
  ASSERT_AND_ASSIGN(auto first_reader, reader->get_chunk_reader(0, first_projection));
  ASSERT_GT(metrics->GetReadBytes(), 0);
  // The top-level Reader, rather than this first ChunkReader, owns the footers.
  first_reader.reset();

  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent ? "concurrent mixed projections" : "sequential mixed projections");
    metrics->Reset();
    std::vector<std::future<arrow::Result<std::unique_ptr<api::ChunkReader>>>> readers;
    for (int column = 0; column < kColumns; ++column) {
      readers.push_back(std::async(concurrent ? std::launch::async : std::launch::deferred, [&, column]() {
        const auto projection =
            std::make_shared<std::vector<std::string>>(std::vector<std::string>{fields[column]->name()});
        if (column % 2 != 0) {
          return reader->get_chunk_reader_async(0, projection).get();
        }
        return reader->get_chunk_reader(0, projection);
      }));
    }
    std::vector<std::unique_ptr<api::ChunkReader>> opened;
    for (auto& future : readers) {
      ASSERT_AND_ASSIGN(auto projection, future.get());
      opened.push_back(std::move(projection));
    }
    EXPECT_EQ(metrics->GetReadCount(), 0);
    EXPECT_EQ(metrics->GetReadBytes(), 0);
    EXPECT_EQ(metrics->GetGetFileInfoCount(), 0);
    ASSERT_AND_ASSIGN(auto chunk, opened.back()->get_chunk(0));
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_TRUE(chunk->column(0)->Equals(batch->column(kColumns - 1)->Slice(0, chunk->num_rows())));
    EXPECT_GT(metrics->GetReadBytes(), 0);
  }

  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(file.path));
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto dataset,
                    BlockingDataset::Open(ToStandardLanceUri(parsed_uri.first), fs_, ToReaderOptions(fs_config)));
  ArrowSchema first_schema{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*arrow::schema({fields.front()}), &first_schema));
  ASSERT_AND_ASSIGN(auto bridge_reader, BlockingFragmentReader::Open(*dataset, parsed_uri.second, first_schema));
  auto metadata = bridge_reader->GetFilesMetadata();
  ASSERT_NE(metadata, nullptr);
  metrics->Reset();
  ASSERT_AND_ASSIGN(auto sizes, bridge_reader->EstimateFragmentColumnMemory());
  ASSERT_EQ(sizes.size(), kColumns);
  for (const auto size : sizes) {
    EXPECT_GT(size, 0);
  }
  std::promise<arrow::Result<std::vector<uint64_t>>> estimate_promise;
  auto estimate_future = estimate_promise.get_future();
  ASSERT_STATUS_OK(bridge_reader->EstimateFragmentColumnMemoryAsync(
      [](void* context, uint64_t handle, const char* error) {
        auto* promise = static_cast<std::promise<arrow::Result<std::vector<uint64_t>>>*>(context);
        if (error) {
          promise->set_value(arrow::Status::IOError(error));
        } else {
          promise->set_value(BlockingFragmentReader::TakeColumnMemorySizes(handle));
        }
      },
      &estimate_promise));
  // The async estimate and retained metadata must outlive the initial projected reader.
  bridge_reader.reset();
  ASSERT_AND_ASSIGN(auto async_sizes, estimate_future.get());
  EXPECT_EQ(async_sizes, sizes);
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);

  ASSERT_AND_ASSIGN(auto reopened_dataset, BlockingDataset::Open(ToStandardLanceUri(parsed_uri.first), fs_,
                                                                 ToReaderOptions(fs_config), dataset->Version()));
  dataset.reset();
  metrics->Reset();

  ArrowSchema last_schema{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*arrow::schema({fields.back()}), &last_schema));
  ASSERT_AND_ASSIGN(auto reopened,
                    BlockingFragmentReader::Open(*reopened_dataset, parsed_uri.second, last_schema, metadata.get()));
  metadata.reset();
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetGetFileInfoCount(), 0);
  ArrowArray c_batch{};
  ASSERT_STATUS_OK(reopened->TakeAsSingleBatch({0}, c_batch));
  ASSERT_AND_ASSIGN(auto projected_batch, arrow::ImportRecordBatch(&c_batch, arrow::schema({fields.back()})));
  EXPECT_TRUE(projected_batch->column(0)->Equals(batch->column(kColumns - 1)->Slice(0, 1)));
}

TEST_F(LanceBasicTest, CachedReaderReadsAfterMetadataRelease) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Focused filesystem lifetime assertion uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());

  ASSERT_AND_ASSIGN(auto metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        cgfile, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  ASSERT_AND_ASSIGN(auto reader, LanceTableReader::MetaTrait::create_from_metadata(metadata, cgfile, schema_,
                                                                                   std::vector<std::string>{}, ""));
  metadata.reset();
  FilesystemCache::getInstance().clean();

  ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
  EXPECT_EQ(chunk->num_rows(), test_batch_->num_rows());
}

TEST_F(LanceBasicTest, SharedSchedulerReadsAfterOwnerDatasetDrop) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "This regression uses the local Lance fixture.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));

  api::SetValue(properties_, PROPERTY_FS_LANCE_IO_PARALLELISM, "0");
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_EQ(fs_config.lance_io_parallelism, 0);
  auto read_options = ToReaderOptions(fs_config);
  ASSERT_AND_ASSIGN(auto owner_dataset, BlockingDataset::Open(parsed_uri.first, fs_, read_options));
  ASSERT_AND_ASSIGN(auto owner_initial_stats, owner_dataset->IOStatsIncremental());
  (void)owner_initial_stats;

  LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, schema_,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_AND_ASSIGN(auto chunk, reader.get_chunk(0));
  EXPECT_EQ(chunk->num_rows(), test_batch_->num_rows());
  ASSERT_AND_ASSIGN(auto owner_read_stats, owner_dataset->IOStatsIncremental());
  EXPECT_GT(owner_read_stats.read_bytes, 0);

  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);
  metrics->Reset();
  owner_dataset.reset();
  LanceTableReader reader_after_owner_drop(fs_, parsed_uri.first, parsed_uri.second, schema_,
                                           std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader_after_owner_drop.open());
  ASSERT_AND_ASSIGN(auto chunk_after_owner_drop, reader_after_owner_drop.get_chunk(0));
  EXPECT_EQ(chunk_after_owner_drop->num_rows(), test_batch_->num_rows());
  EXPECT_GT(metrics->GetReadCount(), 0);
  EXPECT_GT(metrics->GetReadBytes(), 0);
}

TEST_F(LanceBasicTest, EstimatedMemoryAccountsForDeletions) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  constexpr int64_t kRows = 10'000;
  constexpr int64_t kDeletedRows = 2'000;
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, false, true, false}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, kRows, 4, 50, {true, false, true, false}));

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  ASSERT_AND_ASSIGN(auto storage_options, milvus_storage::lance::ToWriterOptions(fs_config));

  LanceTableWriter writer(base_path_, schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_EQ(cgfile.end_index, kRows);
  ASSERT_STATUS_OK(BlockingDataset::DeleteRows(lance_uri, "id < 2000", storage_options));
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));

  // Count actual reads of deletion files separately from manifests and footers.
  class DeletionMetricsFileSystem final : public arrow::fs::SubTreeFileSystem {
 public:
    DeletionMetricsFileSystem(std::shared_ptr<arrow::fs::FileSystem> filesystem,
                              std::shared_ptr<FilesystemMetrics> metrics)
        : arrow::fs::SubTreeFileSystem("", std::move(filesystem)), metrics_(std::move(metrics)) {}

    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
      ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(path));
      if (path.find("/_deletions/") != std::string::npos) {
        return std::make_shared<MetricsRandomAccessFile>(std::move(file), metrics_);
      }
      return file;
    }

    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(
        const arrow::fs::FileInfo& info) override {
      ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::SubTreeFileSystem::OpenInputFile(info));
      if (info.path().find("/_deletions/") != std::string::npos) {
        return std::make_shared<MetricsRandomAccessFile>(std::move(file), metrics_);
      }
      return file;
    }

 private:
    const std::shared_ptr<FilesystemMetrics> metrics_;
  };
  const auto deletion_metrics = std::make_shared<FilesystemMetrics>();
  const auto filesystem = std::make_shared<DeletionMetricsFileSystem>(fs_, deletion_metrics);
  LanceTableReader reader(filesystem, parsed_uri.first, parsed_uri.second, schema,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  EXPECT_EQ(deletion_metrics->GetReadCount(), 1);
  EXPECT_GT(deletion_metrics->GetReadBytes(), 0);
  ASSERT_AND_ASSIGN(auto rgs, reader.get_chunk_metadatas());
  ASSERT_EQ(rgs.size(), 1);
  ASSERT_EQ(rgs[0].end_offset, kRows - kDeletedRows);
  ASSERT_AND_ASSIGN(auto chunk, reader.get_chunk(0));
  ASSERT_EQ(rgs[0].memory_size, GetRecordBatchMemorySize(chunk));
  EXPECT_TRUE(chunk->column(0)->Equals(batch->column(0)->Slice(kDeletedRows)));

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"id", "value"};
  column_group->format = LOON_FORMAT_LANCE_TABLE;
  // The write returned the pre-delete snapshot; pin readers to the new snapshot.
  ASSERT_AND_ASSIGN(auto version,
                    BlockingDataset::ResolveLatestVersion(lance_uri, filesystem, ToReaderOptions(fs_config)));
  cgfile.properties[kDatasetVersionProperty] = std::to_string(version);
  cgfile.end_index = kRows - kDeletedRows;
  column_group->files = {cgfile};
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->push_back(std::move(column_group));
  const auto properties = std::make_shared<const api::Properties>(properties_);
  const auto ids = std::make_shared<std::vector<std::string>>(std::initializer_list<std::string>{"id"});
  const auto values = std::make_shared<std::vector<std::string>>(std::initializer_list<std::string>{"value"});
  ASSERT_AND_ASSIGN(auto metrics, std::dynamic_pointer_cast<Observable>(fs_)->GetMetrics(kOriginMetricsSource));
  for (const bool async_first : {false, true}) {
    SCOPED_TRACE(async_first ? "async cold open" : "sync cold open");
    auto cached_reader = api::Reader::create(column_groups, schema, nullptr, properties);
    deletion_metrics->Reset();
    ASSERT_AND_ASSIGN(auto first, async_first ? cached_reader->get_chunk_reader_async(0, ids).get()
                                              : cached_reader->get_chunk_reader(0, ids));
    EXPECT_EQ(deletion_metrics->GetReadCount(), 1);
    first.reset();

    metrics->Reset();
    deletion_metrics->Reset();
    ASSERT_AND_ASSIGN(auto same, cached_reader->get_chunk_reader(0, ids));
    ASSERT_AND_ASSIGN(auto other, cached_reader->get_chunk_reader_async(0, values).get());
    EXPECT_EQ(deletion_metrics->GetReadCount(), 0);
    EXPECT_EQ(metrics->GetReadCount(), 0);
    ASSERT_AND_ASSIGN(auto value_chunk, other->get_chunk(0));
    EXPECT_TRUE(value_chunk->column(0)->Equals(batch->column(1)->Slice(kDeletedRows, value_chunk->num_rows())));
    ASSERT_AND_ASSIGN(auto id_chunk, same->get_chunk(0));
    EXPECT_TRUE(id_chunk->column(0)->Equals(batch->column(0)->Slice(kDeletedRows, id_chunk->num_rows())));
  }
}

TEST_F(LanceBasicTest, FixedSizeListUsesExactMemoryEstimate) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  constexpr int64_t kRows = 10'000;
  constexpr int32_t kDimension = 16;
  auto vector_schema = arrow::schema({arrow::field(
      "embedding", arrow::fixed_size_list(arrow::float32(), kDimension), false,
      arrow::key_value_metadata({"lance-encoding:rle-threshold", "lance-encoding:bss"}, {"1.0", "off"}))});

  auto value_builder = std::make_shared<arrow::FloatBuilder>();
  arrow::FixedSizeListBuilder vector_builder(arrow::default_memory_pool(), value_builder, kDimension);
  ASSERT_STATUS_OK(vector_builder.AppendValues(kRows));
  ASSERT_STATUS_OK(value_builder->AppendValues(std::vector<float>(kRows * kDimension, 1.0F)));

  std::shared_ptr<arrow::Array> vector_array;
  ASSERT_STATUS_OK(vector_builder.Finish(&vector_array));
  auto batch = arrow::RecordBatch::Make(vector_schema, kRows, {vector_array});

  LanceTableWriter writer(base_path_, vector_schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));

  LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, vector_schema,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_AND_ASSIGN(auto rgs, reader.get_chunk_metadatas());
  auto estimated_memory_size =
      std::accumulate(rgs.begin(), rgs.end(), uint64_t{0},
                      [](uint64_t total, const ChunkMetadata& rg) { return total + rg.memory_size; });
  ASSERT_EQ(estimated_memory_size, GetRecordBatchMemorySize(batch));
}

#ifdef BUILD_WITH_FIU
TEST_F(LanceBasicTest, MemorySizeEstimationFailureDoesNotBlockOpen) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));

  auto assert_memory_size_unavailable = [](const std::vector<ChunkMetadata>& row_group_infos) {
    ASSERT_FALSE(row_group_infos.empty());
    for (const auto& row_group_info : row_group_infos) {
      EXPECT_FALSE(row_group_info.memory_size_available);
      EXPECT_EQ(row_group_info.memory_size, 0u);
    }
  };

  {
    ScopedFiuFault fault(FIUKEY_MEMORY_SIZE_ESTIMATION_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);

    LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, schema_,
                            std::make_shared<const api::Properties>(properties_));
    ASSERT_STATUS_OK(reader.open());
    ASSERT_AND_ASSIGN(auto row_group_infos, reader.get_chunk_metadatas());
    assert_memory_size_unavailable(row_group_infos);
    EXPECT_TRUE(reader.get_rg_column_memsz(0).status().IsNotImplemented());
    ASSERT_AND_ASSIGN(auto chunk, reader.get_chunk(0));
    EXPECT_GT(chunk->num_rows(), 0);
  }

  LanceTableReader::MetaTrait::MetadataPtr metadata;
  {
    ScopedFiuFault fault(FIUKEY_MEMORY_SIZE_ESTIMATION_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);
    ASSERT_AND_ASSIGN(metadata,
                      LanceTableReader::MetaTrait::load_metadata(
                          cgfile, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  }

  ASSERT_AND_ASSIGN(auto cached_reader, LanceTableReader::MetaTrait::create_from_metadata(
                                            metadata, cgfile, schema_, std::vector<std::string>{}, ""));
  ASSERT_AND_ASSIGN(auto cached_row_group_infos, cached_reader->get_chunk_metadatas());
  assert_memory_size_unavailable(cached_row_group_infos);
  EXPECT_TRUE(cached_reader->get_rg_column_memsz(0).status().IsNotImplemented());
  ASSERT_AND_ASSIGN(auto chunk, cached_reader->get_chunk(0));
  EXPECT_GT(chunk->num_rows(), 0);
}
#endif

TEST_F(LanceBasicTest, LegacyFormatReadsWhenMemoryEstimateIsUnavailable) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  constexpr int64_t kRows = 1'024;
  ASSERT_AND_ASSIGN(auto vector_schema, CreateTestSchema({false, false, false, true}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(vector_schema, 0, false, kRows, 4, 50, {false, false, false, true}));

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_AND_ASSIGN(auto lance_uri, BuildLanceBaseUri(fs_config, base_path_));
  ASSERT_AND_ASSIGN(auto storage_options, milvus_storage::lance::ToWriterOptions(fs_config));

  LanceTableWriter writer(base_path_, vector_schema, std::make_shared<const api::Properties>(properties_),
                          LanceDataStorageFormat::Legacy);
  ASSERT_STATUS_OK(writer.Write(batch));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_EQ(cgfile.end_index, kRows);

  ASSERT_AND_ASSIGN(auto dataset, BlockingDataset::Open(lance_uri, fs_, ToReaderOptions(fs_config)));
  ASSERT_AND_ASSIGN(auto fragment_ids, dataset->GetAllFragmentIds());
  ASSERT_EQ(fragment_ids.size(), 1);
  ASSERT_AND_ASSIGN(auto parsed_uri, ParseLanceUri(cgfile.path));

  ArrowSchema fragment_schema{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*vector_schema, &fragment_schema));
  ASSERT_AND_ASSIGN(auto fragment_reader, BlockingFragmentReader::Open(*dataset, fragment_ids[0], fragment_schema));
  auto estimate_result = fragment_reader->EstimateFragmentColumnMemory();
  ASSERT_TRUE(estimate_result.status().IsNotImplemented()) << estimate_result.status().ToString();

  LanceTableReader reader(fs_, parsed_uri.first, parsed_uri.second, vector_schema,
                          std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(reader.open());
  ASSERT_AND_ASSIGN(auto row_group_infos, reader.get_chunk_metadatas());
  ASSERT_FALSE(row_group_infos.empty());
  for (size_t row_group_index = 0; row_group_index < row_group_infos.size(); ++row_group_index) {
    EXPECT_FALSE(row_group_infos[row_group_index].memory_size_available);
    EXPECT_EQ(row_group_infos[row_group_index].memory_size, 0);
    EXPECT_TRUE(reader.get_rg_column_memsz(row_group_index).status().IsNotImplemented());
  }

  ASSERT_AND_ASSIGN(auto rb_reader, reader.read_with_range(0, kRows));
  ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(rb_reader.get()));
  ASSERT_EQ(table->num_rows(), kRows);

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = {"vector"};
  column_group->format = LOON_FORMAT_LANCE_TABLE;
  column_group->files = {cgfile};
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->emplace_back(std::move(column_group));

  auto api_reader =
      api::Reader::create(column_groups, vector_schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(api_reader, nullptr);
  ASSERT_AND_ASSIGN(auto chunk_reader, api_reader->get_chunk_reader(0));
  EXPECT_TRUE(chunk_reader->get_chunk_estimated_size().status().IsNotImplemented());
  EXPECT_TRUE(chunk_reader->get_chunk_column_estimated_size().status().IsNotImplemented());
  ASSERT_AND_ASSIGN(auto chunk, chunk_reader->get_chunk(0));
  ASSERT_GT(chunk->num_rows(), 0);

  ASSERT_AND_ASSIGN(auto packed_reader, api_reader->get_record_batch_reader());
  ASSERT_AND_ASSIGN(auto packed_table, packed_reader->ToTable());
  ASSERT_EQ(packed_table->num_rows(), kRows);
}

TEST_F(LanceBasicTest, TestCachedOpenRejectsMissingNeededColumnWithoutReadSchema) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());

  ASSERT_AND_ASSIGN(auto metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        cgfile, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));

  auto reader_result = LanceTableReader::MetaTrait::create_from_metadata(metadata, cgfile, nullptr /* read_schema */,
                                                                         {"id", "missing_column"}, "");
  ASSERT_FALSE(reader_result.ok());
  EXPECT_TRUE(reader_result.status().IsInvalid());
  EXPECT_NE(reader_result.status().ToString().find("missing_column"), std::string::npos);
}

TEST_F(LanceBasicTest, CachedCreateReaderReappliesProjection) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Lance fragment writer/reader not supported in cloud environment yet.";
  }

  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());

  ASSERT_AND_ASSIGN(auto metadata,
                    LanceTableReader::MetaTrait::load_metadata(
                        cgfile, std::make_shared<const api::Properties>(properties_), nullptr /* key_retriever */));
  auto id_metadata = metadata;
  auto value_metadata = metadata;
  ASSERT_EQ(id_metadata.get(), value_metadata.get());

  ASSERT_AND_ASSIGN(auto id_reader, LanceTableReader::MetaTrait::create_from_metadata(
                                        id_metadata, cgfile, nullptr /* read_schema */, {"id"}, ""));
  ASSERT_AND_ASSIGN(auto id_rgs, id_reader->get_chunk_metadatas());
  ASSERT_FALSE(id_rgs.empty());
  for (size_t rg_idx = 0; rg_idx < id_rgs.size(); ++rg_idx) {
    ASSERT_AND_ASSIGN(auto memory_sizes, id_reader->get_rg_column_memsz(rg_idx));
    ASSERT_EQ(memory_sizes.size(), static_cast<size_t>(schema_->num_fields()));
    ASSERT_EQ(std::accumulate(memory_sizes.begin(), memory_sizes.end(), uint64_t{0}), id_rgs[rg_idx].memory_size);
  }
  ASSERT_AND_ASSIGN(auto id_chunk, id_reader->get_chunk(0));
  ASSERT_EQ(id_chunk->num_columns(), 1);
  ASSERT_EQ(id_chunk->schema()->field(0)->name(), "id");
  ASSERT_EQ(id_chunk->num_rows(), static_cast<int64_t>(id_rgs[0].end_offset - id_rgs[0].start_offset));
  auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(id_chunk->column(0));
  ASSERT_NE(id_array, nullptr);
  for (int64_t i = 0; i < id_chunk->num_rows(); ++i) {
    ASSERT_EQ(id_array->Value(i), static_cast<int64_t>(id_rgs[0].start_offset) + i);
  }

  ASSERT_AND_ASSIGN(auto value_reader, LanceTableReader::MetaTrait::create_from_metadata(
                                           value_metadata, cgfile, nullptr /* read_schema */, {"value"}, ""));
  ASSERT_AND_ASSIGN(auto value_rgs, value_reader->get_chunk_metadatas());
  ASSERT_FALSE(value_rgs.empty());
  ASSERT_AND_ASSIGN(auto value_chunk, value_reader->get_chunk(0));
  ASSERT_EQ(value_chunk->num_columns(), 1);
  ASSERT_EQ(value_chunk->schema()->field(0)->name(), "value");
  ASSERT_EQ(value_chunk->num_rows(), static_cast<int64_t>(value_rgs[0].end_offset - value_rgs[0].start_offset));
  auto value_array = std::dynamic_pointer_cast<arrow::DoubleArray>(value_chunk->column(0));
  ASSERT_NE(value_array, nullptr);
  for (int64_t i = 0; i < value_chunk->num_rows(); ++i) {
    const auto row = static_cast<int64_t>(value_rgs[0].start_offset) + i;
    ASSERT_DOUBLE_EQ(value_array->Value(i), row * 1.5);
  }
}

void LanceBasicTest::RunCloudWideTableDuplicatedFragmentTake(int64_t column_count,
                                                             int64_t row_count,
                                                             size_t column_group_file_count,
                                                             size_t reader_count,
                                                             CloudTakeIops& result) {
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  api::SetValue(properties_, "extfs.default.storage_type", fs_config.storage_type.c_str());
  api::SetValue(properties_, "extfs.default.cloud_provider", fs_config.cloud_provider.c_str());
  api::SetValue(properties_, "extfs.default.address", fs_config.address.c_str());
  api::SetValue(properties_, "extfs.default.bucket_name", fs_config.bucket_name.c_str());
  api::SetValue(properties_, "extfs.default.region", fs_config.region.c_str());
  api::SetValue(properties_, "extfs.default.access_key_id", fs_config.access_key_id.c_str());
  api::SetValue(properties_, "extfs.default.access_key_value", fs_config.access_key_value.c_str());
  // Reader and IOStats must use the same backend to share the Lance scheduler.
  api::SetValue(properties_, "extfs.default.s3.use_crt", fs_config.s3_use_crt ? "true" : "false");
  api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "true");
  const auto lance_io_parallelism = std::to_string(fs_config.lance_io_parallelism);
  api::SetValue(properties_, "extfs.default.lance_io_parallelism", lance_io_parallelism.c_str());
  if (fs_config.use_ssl) {
    api::SetValue(properties_, "extfs.default.use_ssl", "true");
  }
  if (fs_config.use_iam) {
    api::SetValue(properties_, "extfs.default.use_iam", "true");
  }

  std::vector<std::shared_ptr<arrow::Field>> fields;
  std::vector<std::string> column_names;
  fields.reserve(column_count);
  column_names.reserve(column_count);
  for (int64_t column = 0; column < column_count; ++column) {
    column_names.emplace_back("column_" + std::to_string(column));
    fields.emplace_back(arrow::field(column_names.back(), arrow::int64(), false));
  }
  auto wide_schema = arrow::schema(std::move(fields));

  std::vector<int64_t> row_values(row_count);
  std::iota(row_values.begin(), row_values.end(), 0);
  arrow::Int64Builder value_builder;
  ASSERT_STATUS_OK(value_builder.AppendValues(row_values));
  std::shared_ptr<arrow::Array> values;
  ASSERT_STATUS_OK(value_builder.Finish(&values));
  std::vector<std::shared_ptr<arrow::Array>> columns(column_count, values);
  auto wide_batch = arrow::RecordBatch::Make(wide_schema, row_count, std::move(columns));

  LanceTableWriter writer(base_path_, wide_schema, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(wide_batch));
  ASSERT_AND_ASSIGN(auto written_file, writer.Close());
  ASSERT_EQ(written_file.end_index - written_file.start_index, row_count);

  ASSERT_AND_ASSIGN(auto parsed_lance_uri, ParseLanceUri(written_file.path));
  const auto lance_uri = ToStandardLanceUri(parsed_lance_uri.first);
  // IOStatsIncremental is test-only and reads a dataset-local ObjectStore tracker.
  // The shared scheduler retains the ObjectStore from its first dataset, so keep
  // that owner alive while later Reader datasets generate the measured I/O.
  ASSERT_AND_ASSIGN(auto io_stats_owner_dataset, BlockingDataset::Open(lance_uri, fs_, ToReaderOptions(fs_config)));
  ASSERT_NE(io_stats_owner_dataset, nullptr);
  ASSERT_AND_ASSIGN(auto non_owner_dataset, BlockingDataset::Open(lance_uri, fs_, ToReaderOptions(fs_config)));
  ASSERT_NE(non_owner_dataset, nullptr);
  ASSERT_NE(io_stats_owner_dataset.get(), non_owner_dataset.get());

  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = std::move(column_names);
  column_group->format = LOON_FORMAT_LANCE_TABLE;
  column_group->files.assign(column_group_file_count, written_file);
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->emplace_back(std::move(column_group));

  std::vector<int64_t> first_row_indices;
  first_row_indices.reserve(column_group_file_count);
  for (size_t file = 0; file < column_group_file_count; ++file) {
    first_row_indices.emplace_back(static_cast<int64_t>(file) * row_count);
  }

  std::vector<std::unique_ptr<api::Reader>> readers;
  readers.reserve(reader_count);
  for (size_t reader_index = 0; reader_index < reader_count; ++reader_index) {
    auto reader =
        api::Reader::create(column_groups, wide_schema, nullptr, std::make_shared<const api::Properties>(properties_));
    ASSERT_NE(reader, nullptr);
    readers.emplace_back(std::move(reader));
  }

  // Reader::take opens Lance metadata lazily, and IOStats counts those list
  // requests as read_iops. Warm each Reader's metadata cache before resetting
  // the tracker so the measured interval contains only fragment reads.
  for (auto& reader : readers) {
    ASSERT_AND_ASSIGN(auto metadata_reader, reader->get_chunk_reader(0));
    ASSERT_GT(metadata_reader->total_number_of_chunks(), 0);
  }

  std::barrier start_barrier(static_cast<std::ptrdiff_t>(reader_count + 1));
  std::vector<std::future<arrow::Result<std::shared_ptr<arrow::Table>>>> take_futures;
  take_futures.reserve(reader_count);
  for (size_t reader_index = 0; reader_index < readers.size(); ++reader_index) {
    take_futures.emplace_back(
        std::async(std::launch::async, [reader = readers[reader_index].get(), &first_row_indices, &start_barrier]() {
          start_barrier.arrive_and_wait();
          return reader->take(first_row_indices);
        }));
  }

  struct IopsSample {
    std::chrono::steady_clock::time_point timestamp;
    uint64_t iops;
  };
  ASSERT_AND_ASSIGN(auto initial_owner_stats, io_stats_owner_dataset->IOStatsIncremental());
  ASSERT_AND_ASSIGN(auto initial_non_owner_stats, non_owner_dataset->IOStatsIncremental());
  (void)initial_owner_stats;
  (void)initial_non_owner_stats;
  uint64_t total_iops = 0;
  uint64_t total_bytes_read = 0;
  auto collect_io_stats = [&]() -> arrow::Status {
    ARROW_ASSIGN_OR_RAISE(auto stats, io_stats_owner_dataset->IOStatsIncremental());
    total_iops += stats.read_iops;
    total_bytes_read += stats.read_bytes;
    return arrow::Status::OK();
  };
  const auto take_started_at = std::chrono::steady_clock::now();
  start_barrier.arrive_and_wait();

  std::vector<IopsSample> iops_samples;
  while (true) {
    ASSERT_STATUS_OK(collect_io_stats());
    iops_samples.emplace_back(IopsSample{
        .timestamp = std::chrono::steady_clock::now(),
        .iops = total_iops,
    });
    const bool all_ready = std::all_of(take_futures.begin(), take_futures.end(), [](auto& future) {
      return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    });
    if (all_ready) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto take_finished_at = std::chrono::steady_clock::now();
  ASSERT_STATUS_OK(collect_io_stats());
  iops_samples.emplace_back(IopsSample{.timestamp = take_finished_at, .iops = total_iops});

  uint64_t peak_one_second_iops = 0;
  size_t window_start = 0;
  for (size_t window_end = 0; window_end < iops_samples.size(); ++window_end) {
    while (window_start < window_end &&
           iops_samples[window_end].timestamp - iops_samples[window_start].timestamp > std::chrono::seconds(1)) {
      ++window_start;
    }
    peak_one_second_iops =
        std::max(peak_one_second_iops, iops_samples[window_end].iops - iops_samples[window_start].iops);
  }
  const auto take_seconds = std::chrono::duration<double>(take_finished_at - take_started_at).count();
  const auto average_iops = static_cast<double>(total_iops) / take_seconds;
  std::cout << "[ LANCE_IO_STATS ] parallelism=" << fs_config.lance_io_parallelism << ", read_iops=" << total_iops
            << ", read_bytes=" << total_bytes_read << ", duration_s=" << take_seconds
            << ", average_iops=" << average_iops << ", peak_1s_iops=" << peak_one_second_iops << std::endl;
  ASSERT_GT(total_iops, 0);
  ASSERT_GT(total_bytes_read, 0);
  result = CloudTakeIops{
      .total_iops = total_iops,
      .peak_one_second_iops = peak_one_second_iops,
  };

  // Although both handles share the scheduler, IOStatsIncremental is not a
  // scheduler/domain metric. Only the first owner's tracker receives these reads.
  ASSERT_AND_ASSIGN(auto non_owner_stats, non_owner_dataset->IOStatsIncremental());
  ASSERT_EQ(non_owner_stats.read_iops, 0);
  ASSERT_EQ(non_owner_stats.read_bytes, 0);

  for (size_t reader_index = 0; reader_index < take_futures.size(); ++reader_index) {
    SCOPED_TRACE("reader_index=" + std::to_string(reader_index));
    ASSERT_AND_ASSIGN(auto table, take_futures[reader_index].get());
    ASSERT_STATUS_OK(table->ValidateFull());
    ASSERT_EQ(table->num_rows(), static_cast<int64_t>(column_group_file_count));
    ASSERT_EQ(table->num_columns(), column_count);

    ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
    for (int column_index : {0, static_cast<int>(column_count - 1)}) {
      auto column = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(column_index));
      ASSERT_NE(column, nullptr);
      for (int64_t row = 0; row < column->length(); ++row) {
        EXPECT_EQ(column->Value(row), 0);
      }
    }
  }
}

TEST_F(LanceBasicTest, CloudWideTableDuplicatedFragmentTakeRateLimitRepro) {
  if (!IsCloudEnv()) {
    GTEST_SKIP() << "This Lance rate-limit reproduction requires cloud storage.";
  }

  constexpr uint32_t kLanceIoParallelism = 64;
  constexpr uint64_t kMaxPeakIops = 5'500;
  api::SetValue(properties_, PROPERTY_FS_LANCE_IO_PARALLELISM, "64");

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_EQ(fs_config.lance_io_parallelism, kLanceIoParallelism);

  CloudTakeIops result;
  RunCloudWideTableDuplicatedFragmentTake(1'024, 16'384, 10, 10, result);
  ASSERT_LE(result.peak_one_second_iops, kMaxPeakIops)
      << "Shared Lance scheduler exceeded aggregate IOPS target across all Reader instances";
}

TEST_F(LanceBasicTest, CloudConfiguredAimdRateLimit) {
  if (!IsCloudEnv()) {
    GTEST_SKIP() << "This Lance AIMD rate-limit test requires cloud storage.";
  }

  constexpr uint32_t kAimdRate = 1'500;
  constexpr uint64_t kMaxPeakIops = kAimdRate + 250;
  const auto aimd_rate = std::to_string(kAimdRate);
  api::SetValue(properties_, PROPERTY_FS_LANCE_IO_PARALLELISM, "64");
  api::SetValue(properties_, PROPERTY_FS_IOPS_INITIAL_RATE, aimd_rate.c_str());
  api::SetValue(properties_, PROPERTY_FS_IOPS_MAX_RATE, aimd_rate.c_str());
  // Reader creation resolves the external filesystem independently.
  api::SetValue(properties_, "extfs.default.iops_initial_rate", aimd_rate.c_str());
  api::SetValue(properties_, "extfs.default.iops_max_rate", aimd_rate.c_str());

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  ASSERT_EQ(fs_config.iops_initial_rate, kAimdRate);
  ASSERT_EQ(fs_config.iops_max_rate, kAimdRate);

  const char* previous_burst_capacity = std::getenv("LANCE_AIMD_BURST_CAPACITY");
  const bool had_previous_burst_capacity = previous_burst_capacity != nullptr;
  const std::string saved_burst_capacity = had_previous_burst_capacity ? previous_burst_capacity : "";
  ASSERT_EQ(setenv("LANCE_AIMD_BURST_CAPACITY", "0", 1), 0);
  CloudTakeIops result;
  RunCloudWideTableDuplicatedFragmentTake(256, 8'192, 8, 4, result);
  if (had_previous_burst_capacity) {
    EXPECT_EQ(setenv("LANCE_AIMD_BURST_CAPACITY", saved_burst_capacity.c_str(), 1), 0);
  } else {
    EXPECT_EQ(unsetenv("LANCE_AIMD_BURST_CAPACITY"), 0);
  }
  ASSERT_GT(result.total_iops, kAimdRate * 2);
  ASSERT_LE(result.peak_one_second_iops, kMaxPeakIops) << "Lance ObjectStore exceeded the configured AIMD IOPS target";
}

// Test that storage options are correctly passed through writer and reader
TEST_F(LanceBasicTest, TestStorageOptionsIntegration) {
  // Mirror fs.* into extfs.default.* so resolve_config can match by address+bucket
  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(ArrowFileSystemConfig::create_file_system_config(
      std::make_shared<const api::Properties>(properties_), fs_config));
  if (fs_config.storage_type == "remote") {
    api::SetValue(properties_, "extfs.default.storage_type", "remote");
    api::SetValue(properties_, "extfs.default.cloud_provider", fs_config.cloud_provider.c_str());
    api::SetValue(properties_, "extfs.default.address", fs_config.address.c_str());
    api::SetValue(properties_, "extfs.default.bucket_name", fs_config.bucket_name.c_str());
    api::SetValue(properties_, "extfs.default.region", fs_config.region.c_str());
    api::SetValue(properties_, "extfs.default.access_key_id", fs_config.access_key_id.c_str());
    api::SetValue(properties_, "extfs.default.access_key_value", fs_config.access_key_value.c_str());
    api::SetValue(properties_, "extfs.default.s3.use_crt", fs_config.s3_use_crt ? "true" : "false");
    if (fs_config.use_ssl) {
      api::SetValue(properties_, "extfs.default.use_ssl", "true");
    }
    if (fs_config.use_iam) {
      api::SetValue(properties_, "extfs.default.use_iam", "true");
    }
  }

  // Writer uses storage options from properties
  LanceTableWriter writer(base_path_, schema_, std::make_shared<const api::Properties>(properties_));
  ASSERT_STATUS_OK(writer.Write(test_batch_));
  ASSERT_AND_ASSIGN(auto cgfile, writer.Close());
  ASSERT_EQ(cgfile.end_index, test_batch_->num_rows());

  LanceFormat format;
  ASSERT_AND_ASSIGN(
      auto reader,
      format.create_reader(schema_, cgfile, std::make_shared<const api::Properties>(properties_), {}, nullptr));
  ASSERT_AND_ASSIGN(auto rgs, reader->get_chunk_metadatas());
  ASSERT_FALSE(rgs.empty());
  ASSERT_EQ(rgs.back().end_offset, test_batch_->num_rows());

  // Actually read the data and verify
  ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
  ASSERT_EQ(chunk->num_rows(), test_batch_->num_rows());

  // Verify the data content
  auto expected_id_column = std::static_pointer_cast<arrow::Int64Array>(test_batch_->column(0));
  auto actual_id_column = std::static_pointer_cast<arrow::Int64Array>(chunk->column(0));
  for (int i = 0; i < chunk->num_rows(); i++) {
    ASSERT_EQ(actual_id_column->Value(i), expected_id_column->Value(i));
  }
}

}  // namespace milvus_storage
