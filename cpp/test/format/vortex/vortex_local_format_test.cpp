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
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/filesystem.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/interfaces.h>
#include <arrow/record_batch.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <arrow/util/future.h>
#include <arrow/util/thread_pool.h>

#include <boost/filesystem/operations.hpp>
#include <folly/ScopeGuard.h>
#include <folly/coro/BlockingWait.h>
#include <folly/executors/ManualExecutor.h>

#include "cachinglayer/LoadAdmissionController.h"
#include "cachinglayer/LoadScheduling.h"
#include "common/OpContext.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/vortex/vortex_footer_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_planner.h"
#include "milvus-storage/format/vortex/vortex_translator.h"
#include "milvus-storage/format/vortex/vortex_types.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "talon/talon_bridge.h"
#include "recording_talon_server.h"
#include "test_env.h"

namespace milvus_storage {

using namespace vortex;

namespace {

class InMemoryVortexRangeFile : public VortexRangeFile, public arrow::io::RandomAccessFile {
  public:
  std::function<arrow::Result<int64_t>()> on_read;
  std::atomic<int> punch_count{0};
  arrow::io::IOContext io;

  const arrow::io::IOContext& io_context() const override { return io; }

  // Optional immutable backing for testing the two ReadAt overloads independently.
  std::shared_ptr<arrow::Buffer> backing;
  mutable std::atomic<int> buffer_reads{0};
  std::atomic<bool> short_read{false};
  // Configured before opening the reader. Reject padding, gaps and neighboring segments.
  std::vector<ByteRange> allowed_segments;

  bool throw_on_capability_check = false;

  bool supports_zero_copy() const override {
    if (throw_on_capability_check) {
      throw std::runtime_error("injected capability error");
    }
    return backing != nullptr;
  }

  void Resize(uint64_t size) override {
    std::lock_guard<std::mutex> lock(mutex_);
    data_.resize(size);
  }

  uint64_t Size() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return data_.size();
  }

  arrow::Status WriteAt(const uint64_t& offset, const std::shared_ptr<arrow::Buffer>& data) override {
    if (!data) {
      return arrow::Status::Invalid("InMemoryVortexRangeFile::WriteAt requires non-null data");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto end = offset + static_cast<uint64_t>(data->size());
    if (end < offset) {
      return arrow::Status::Invalid("InMemoryVortexRangeFile::WriteAt offset overflow");
    }
    if (end > data_.size()) {
      data_.resize(end);
    }
    const bool fail = static_cast<int64_t>(offset) == write_failure_offset_;
    const auto written = fail ? data->size() / 2 : data->size();
    std::memcpy(data_.data() + offset, data->data(), written);
    write_ranges_.push_back(ByteRange{offset, static_cast<uint64_t>(written)});
    if (fail) {
      if (throw_write_failure_) {
        throw std::runtime_error("injected partial write exception");
      }
      return arrow::Status::IOError("injected partial write failure");
    }
    return arrow::Status::OK();
  }

  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) const override {
    if (on_read) {
      return on_read();
    }
    if (position < 0 || nbytes < 0) {
      return arrow::Status::Invalid("InMemoryVortexRangeFile::ReadAt requires non-negative position and size");
    }
    if (nbytes == 0) {
      return int64_t{0};
    }
    if (out == nullptr) {
      return arrow::Status::Invalid("InMemoryVortexRangeFile::ReadAt requires non-null output");
    }

    std::memset(out, 0, static_cast<size_t>(nbytes));
    std::lock_guard<std::mutex> lock(mutex_);
    if (position == read_failure_offset_) {
      return arrow::Status::IOError("injected source read failure");
    }
    const auto offset = static_cast<uint64_t>(position);
    if (offset >= data_.size()) {
      return nbytes;
    }
    const auto available = std::min<uint64_t>(static_cast<uint64_t>(nbytes), data_.size() - offset);
    std::memcpy(out, data_.data() + offset, available);
    return nbytes;
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) const override {
    if (position < 0 || nbytes < 0) {
      return arrow::Status::Invalid("InMemoryVortexRangeFile::ReadAt requires non-negative position and size");
    }
    ++buffer_reads;
    if (backing) {
      if (!allowed_segments.empty() &&
          std::none_of(allowed_segments.begin(), allowed_segments.end(), [&](const auto& segment) {
            const auto start = static_cast<uint64_t>(position);
            return start >= segment.offset && start + nbytes <= segment.offset + segment.length;
          })) {
        return arrow::Status::IOError("read outside a single segment");
      }
      return arrow::SliceBufferSafe(backing, position, short_read && nbytes > 0 ? nbytes - 1 : nbytes);
    }
    ARROW_ASSIGN_OR_RAISE(auto buffer, arrow::AllocateResizableBuffer(nbytes));
    ARROW_RETURN_NOT_OK(ReadAt(position, nbytes, buffer->mutable_data()).status());
    return std::shared_ptr<arrow::Buffer>(std::move(buffer));
  }

  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    ARROW_ASSIGN_OR_RAISE(auto bytes_read, ReadAt(position_, nbytes, out));
    position_ += bytes_read;
    return bytes_read;
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(auto buffer, ReadAt(position_, nbytes));
    position_ += nbytes;
    return buffer;
  }

  arrow::Status Close() override {
    closed_ = true;
    return arrow::Status::OK();
  }

  bool closed() const override { return closed_; }

  arrow::Result<int64_t> Tell() const override { return position_; }

  arrow::Status Seek(int64_t position) override {
    if (position < 0) {
      return arrow::Status::Invalid("InMemoryVortexRangeFile::Seek requires non-negative position");
    }
    position_ = position;
    return arrow::Status::OK();
  }

  arrow::Result<int64_t> GetSize() override { return static_cast<int64_t>(Size()); }

  void Punch(uint64_t offset, uint64_t length) override {
    ++punch_count;
    std::lock_guard<std::mutex> lock(mutex_);
    if (offset >= data_.size() || length == 0) {
      return;
    }
    const auto available = std::min<uint64_t>(length, data_.size() - offset);
    std::memset(data_.data() + offset, 0, available);
  }

  std::vector<ByteRange> WriteRanges() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return write_ranges_;
  }

  void FailReadAt(int64_t offset) {
    std::lock_guard<std::mutex> lock(mutex_);
    read_failure_offset_ = offset;
  }

  void FailWriteAt(int64_t offset, bool throw_failure = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    write_failure_offset_ = offset;
    throw_write_failure_ = throw_failure;
  }

  private:
  mutable std::mutex mutex_;
  std::vector<uint8_t> data_;
  std::vector<ByteRange> write_ranges_;
  int64_t position_ = 0;
  bool closed_ = false;
  int64_t read_failure_offset_ = -1;
  int64_t write_failure_offset_ = -1;
  bool throw_write_failure_ = false;
};

class AsyncRangeFile : public InMemoryVortexRangeFile, public NonBlockingRandomAccessFile {
  public:
  using ReadFuture = arrow::Future<int64_t>;
  std::function<ReadFuture(int64_t, int64_t, uint8_t*)> on_read_async;

  ReadFuture ReadAtAsyncInto(int64_t offset, int64_t length, uint8_t* out) override {
    return on_read_async(offset, length, out);
  }
  ReadFuture GetSizeAsync() override { return ReadFuture::MakeFinished(GetSize()); }
};

class InMemoryVortexRangeFileSystem : public arrow::fs::LocalFileSystem, public VortexRangeFileProvider {
  public:
  std::shared_ptr<AsyncRangeFile> async_source;

  arrow::Result<std::shared_ptr<VortexRangeFile>> GetVortexRangeFile(const std::string& path) const override {
    return GetOrCreateFile(path);
  }

  arrow::Result<std::shared_ptr<InMemoryVortexRangeFile>> GetInMemoryFile(const std::string& path) const {
    return GetOrCreateFile(path);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    if (async_source) {
      return async_source;
    }
    ARROW_ASSIGN_OR_RAISE(auto file, GetOrCreateFile(path));
    return std::static_pointer_cast<arrow::io::RandomAccessFile>(file);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    return OpenInputFile(info.path());
  }

  private:
  arrow::Result<std::shared_ptr<InMemoryVortexRangeFile>> GetOrCreateFile(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& file = files_[path];
    if (!file) {
      file = std::make_shared<InMemoryVortexRangeFile>();
    }
    return file;
  }

  mutable std::mutex mutex_;
  mutable std::unordered_map<std::string, std::shared_ptr<InMemoryVortexRangeFile>> files_;
};

void AssertLoadableEmptyCellMetas(const VortexCellMetasPtr& cell_metas) {
  ASSERT_NE(cell_metas, nullptr);
  for (const auto& meta : *cell_metas) {
    ASSERT_EQ(meta.row_count, 0);
    ASSERT_TRUE(meta.flat_segment_ids.empty());
    ASSERT_TRUE(meta.flat_segment_ranges.empty());
    ASSERT_EQ(meta.memory_bytes, 0);
    ASSERT_EQ(meta.storage_bytes, 0);
  }
}

}  // namespace

TEST(VortexTranslatorResourceTest, EstimatesRequestedCellsAndKeepsScratchPrivate) {
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto cell_metas = std::make_shared<VortexCellMetas>(3);
  (*cell_metas)[0].storage_bytes = 8;
  (*cell_metas)[0].flat_segment_ranges = {{0, 8}, {4, 8}};
  (*cell_metas)[1].storage_bytes = 20;
  (*cell_metas)[1].flat_segment_ranges = {{8, 8}};
  (*cell_metas)[2].storage_bytes = 16;
  (*cell_metas)[2].flat_segment_ranges = {{64, 16}};
  ASSERT_AND_ASSIGN(auto translator, VortexTranslator::Make(cell_metas, fs, "source", fs, "sparse"));

  using milvus::cachinglayer::ResourceUsage;
  auto usage = translator->estimated_loading_usage({0});
  EXPECT_EQ(usage.resident, (ResourceUsage{12, 0}));
  EXPECT_EQ(usage.private_overhead, usage.resident);
  EXPECT_EQ(usage.shared_overhead, (ResourceUsage{0, 0}));

  usage = translator->estimated_loading_usage({0, 1});
  // Overlapping cells are still charged independently after loading.
  EXPECT_EQ(usage.resident, (ResourceUsage{32, 0}));
  EXPECT_EQ(usage.private_overhead, usage.resident);
  EXPECT_EQ(usage.shared_overhead, (ResourceUsage{0, 0}));

  usage = translator->estimated_loading_usage({2, 0});
  EXPECT_EQ(usage.resident, (ResourceUsage{28, 0}));
  EXPECT_EQ(usage.private_overhead, usage.resident);
  EXPECT_EQ(usage.shared_overhead, (ResourceUsage{0, 0}));

  usage = translator->estimated_loading_usage({});
  EXPECT_EQ(usage.resident, (ResourceUsage{0, 0}));
  EXPECT_EQ(usage.private_overhead, (ResourceUsage{0, 0}));
  EXPECT_EQ(usage.shared_overhead, (ResourceUsage{0, 0}));
}

TEST(VortexTranslatorResourceTest, AsyncWindowsHoldAdmissionUntilReadDrains) {
  auto& admission = milvus::cachinglayer::LoadAdmissionController::GetInstance();
  const auto bytes = admission.CapacityBytes();
  const auto slots = admission.CapacitySlots();
  auto restore = folly::makeGuard([&] {
    admission.SetCapacityBytes(bytes);
    admission.SetCapacitySlots(slots);
  });
  admission.SetCapacityBytes(8);
  admission.SetCapacitySlots(2);
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto source = std::make_shared<AsyncRangeFile>();
  fs->async_source = source;
  ASSERT_AND_ASSIGN(auto sparse, fs->GetInMemoryFile("sparse"));
  auto cells = std::make_shared<VortexCellMetas>(1);
  cells->front().flat_segment_ranges = {{4, 4}, {0, 5}, {10, 1}};
  ASSERT_AND_ASSIGN(auto loader, VortexTranslator::Make(cells, fs, "source", fs, "sparse",
                                                        CacheWarmupPolicy::CacheWarmupPolicy_Disable,
                                                        VortexTranslator::AsyncLoadOptions{.read_window_bytes = 4}));
  const auto usage = loader->estimated_loading_usage({0});
  EXPECT_EQ(usage.shared_overhead.memory_bytes, 9);
  EXPECT_EQ(usage.private_overhead.memory_bytes, 0);

  using ReadFuture = AsyncRangeFile::ReadFuture;
  std::array<ReadFuture, 2> reads{ReadFuture::Make(), ReadFuture::Make()};
  std::array<std::promise<void>, 2> issued;
  std::atomic<int> attempts{0};
  source->on_read_async = [&](int64_t offset, int64_t length, uint8_t*) {
    ++attempts;
    if ((offset != 0 && offset != 4) || length != 4) {
      return ReadFuture::MakeFinished(arrow::Status::IOError("unexpected window"));
    }
    issued[offset / 4].set_value();
    return reads[offset / 4];
  };

  folly::CancellationSource stop;
  milvus::OpContext ctx(stop.getToken());
  const std::vector<milvus::cachinglayer::cid_t> ids{0};
  auto pending =
      std::async(std::launch::async, [&] { return folly::coro::blockingWait(loader->get_cells_async(&ctx, ids)); });
  for (auto& signal : issued) {
    EXPECT_EQ(signal.get_future().wait_for(std::chrono::seconds(10)), std::future_status::ready);
  }
  stop.requestCancellation();
  EXPECT_EQ(pending.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
  EXPECT_EQ(sparse->punch_count.load(), 0);
  const milvus::cachinglayer::LoadAdmissionRequest spare{1, 1};
  if (admission.TryAcquire(spare, milvus::LoadSchedulingPriority::High)) {
    admission.Release(spare);
    ADD_FAILURE() << "pending reads released admission before completing";
  }
  for (auto& read : reads) {
    read.MarkFinished(4);
  }
  try {
    (void)pending.get();
    FAIL() << "expected cancellation";
  } catch (const milvus::SegcoreError& error) {
    EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::FollyCancel);
  }
  EXPECT_EQ(attempts.load(), 2);
  EXPECT_TRUE(sparse->WriteRanges().empty());
  // Both adjacent windows were submitted, even though neither reached WriteAt.
  EXPECT_EQ(sparse->punch_count.load(), 1);
  const milvus::cachinglayer::LoadAdmissionRequest request{8, 2};
  ASSERT_TRUE(admission.TryAcquire(request, milvus::LoadSchedulingPriority::High));
  admission.Release(request);

  // With one slot, cancelling the next window must not mask the failed read.
  admission.SetCapacitySlots(1);
  attempts = 0;
  source->on_read_async = [&](int64_t, int64_t, uint8_t*) {
    ++attempts;
    return ReadFuture::MakeFinished(arrow::Status::OutOfMemory("first window"));
  };
  try {
    (void)folly::coro::blockingWait(loader->get_cells_async(nullptr, ids));
    FAIL() << "expected the first window failure";
  } catch (const milvus::SegcoreError& error) {
    EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::MemAllocateFailed);
  }
  EXPECT_EQ(attempts.load(), 1);
}

TEST(VortexTranslatorResourceTest, AsyncWindowInheritsUrgentSequenceWithoutContext) {
  using milvus::LoadSchedulingPriority;
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  ASSERT_AND_ASSIGN(auto source, fs->GetInMemoryFile("source"));
  ASSERT_STATUS_OK(source->WriteAt(0, arrow::Buffer::FromString("data")));
  auto cells = std::make_shared<VortexCellMetas>(1);
  cells->front().flat_segment_ranges = {{0, 4}};
  ASSERT_AND_ASSIGN(auto loader, VortexTranslator::Make(cells, fs, "source", fs, "sparse",
                                                        CacheWarmupPolicy::CacheWarmupPolicy_Disable,
                                                        VortexTranslator::AsyncLoadOptions{.read_window_bytes = 4}));

  auto& admission = milvus::cachinglayer::LoadAdmissionController::GetInstance();
  const auto slots = admission.CapacitySlots();
  auto restore = folly::makeGuard([&] { admission.SetCapacitySlots(slots); });
  admission.SetCapacitySlots(1);
  auto held = folly::coro::blockingWait(admission.AcquireAsync({0, 1}, LoadSchedulingPriority::High));
  folly::ManualExecutor driver;
  auto urgent =
      milvus::cachinglayer::ResolveLoadExecutor(folly::getKeepAliveToken(&driver), LoadSchedulingPriority::Urgent, 1);
  const std::vector<milvus::cachinglayer::cid_t> ids{0};
  auto load =
      folly::coro::co_withExecutor(std::move(urgent), loader->get_cells_async(nullptr, ids)).start().via(&driver);
  driver.drain();

  // A zero-cost probe fits, but cannot pass an earlier request in the same priority queue.
  auto later = admission.AcquireAsync({0, 0}, LoadSchedulingPriority::Urgent, {}, 2);
  EXPECT_FALSE(later.isReady());
  held.Release();
  EXPECT_EQ(std::move(load).getVia(&driver).size(), 1);
  EXPECT_TRUE(later.isReady());
}

TEST(VortexTranslatorResourceTest, CancelledBlockingReadSkipsSourceIO) {
  // Cancel after SubmitIO accepts the task, just before its worker runs it.
  struct CancelOnDispatch final : arrow::internal::Executor {
    folly::CancellationSource stop;
    int GetCapacity() override { return 1; }
    arrow::Status SpawnReal(arrow::internal::TaskHints,
                            arrow::internal::FnOnce<void()> task,
                            arrow::StopToken,
                            StopCallback&&) override {
      stop.requestCancellation();
      std::move(task)();
      return arrow::Status::OK();
    }
  } executor;
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  ASSERT_AND_ASSIGN(auto source, fs->GetInMemoryFile("source"));
  source->io = arrow::io::IOContext(&executor);
  source->on_read = [] {
    ADD_FAILURE() << "cancelled window reached ReadAt";
    return 4;
  };
  auto cells = std::make_shared<VortexCellMetas>(1);
  cells->front().flat_segment_ranges = {{0, 4}};
  ASSERT_AND_ASSIGN(auto loader, VortexTranslator::Make(cells, fs, "source", fs, "sparse",
                                                        CacheWarmupPolicy::CacheWarmupPolicy_Disable,
                                                        VortexTranslator::AsyncLoadOptions{.read_window_bytes = 4}));
  milvus::OpContext ctx(executor.stop.getToken());
  try {
    (void)loader->get_cells(&ctx, {0});
    FAIL() << "expected cancellation";
  } catch (const milvus::SegcoreError& error) {
    EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::FollyCancel);
  }
}

TEST(VortexTranslatorResourceTest, AsyncRollbackPunchesSubmittedRanges) {
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  ASSERT_AND_ASSIGN(auto source, fs->GetInMemoryFile("source"));
  ASSERT_STATUS_OK(source->WriteAt(0, arrow::Buffer::FromString("abcdefghijklmnopqrst")));
  ASSERT_AND_ASSIGN(auto sparse, fs->GetInMemoryFile("sparse"));
  auto cells = std::make_shared<VortexCellMetas>(1);
  cells->front().flat_segment_ranges = {{0, 4}, {8, 12}};
  ASSERT_AND_ASSIGN(auto loader, VortexTranslator::Make(cells, fs, "source", fs, "sparse",
                                                        CacheWarmupPolicy::CacheWarmupPolicy_Disable,
                                                        VortexTranslator::AsyncLoadOptions{.read_window_bytes = 4}));
  auto& admission = milvus::cachinglayer::LoadAdmissionController::GetInstance();
  const auto slots = admission.CapacitySlots();
  auto restore = folly::makeGuard([&] { admission.SetCapacitySlots(slots); });
  admission.SetCapacitySlots(1);
  auto held = folly::coro::blockingWait(admission.AcquireAsync({0, 1}, milvus::LoadSchedulingPriority::High));
  folly::ManualExecutor driver;
  folly::CancellationSource stop;
  milvus::OpContext ctx(stop.getToken());
  const std::vector<milvus::cachinglayer::cid_t> ids{0};
  auto load = folly::coro::co_withExecutor(&driver, loader->get_cells_async(&ctx, ids)).start().via(&driver);
  driver.drain();
  EXPECT_FALSE(load.isReady());
  stop.requestCancellation();
  held.Release();
  EXPECT_THROW((void)std::move(load).getVia(&driver), milvus::SegcoreError);
  EXPECT_TRUE(sparse->WriteRanges().empty());
  EXPECT_EQ(sparse->punch_count.load(), 0);

  // With one slot, the failure at 12 prevents submission of [16, 20).
  ASSERT_STATUS_OK(sparse->WriteAt(0, arrow::Buffer::FromString("xxxxgap!xxxxxxxxkeep")));
  sparse->FailWriteAt(12, true);
  EXPECT_THROW((void)loader->get_cells(nullptr, ids), std::runtime_error);
  EXPECT_EQ(sparse->punch_count.load(), 2);
  ASSERT_AND_ASSIGN(auto data, sparse->ReadAt(0, 20));
  EXPECT_EQ(data->ToString(), std::string(4, '\0') + "gap!" + std::string(8, '\0') + "keep");
}

TEST(VortexTranslatorResourceTest, AsyncLoadCleansUpBeforeRetry) {
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  ASSERT_AND_ASSIGN(auto source, fs->GetInMemoryFile("source"));
  ASSERT_STATUS_OK(source->WriteAt(0, arrow::Buffer::FromString("abcdefgh")));
  ASSERT_AND_ASSIGN(auto sparse, fs->GetInMemoryFile("sparse"));
  auto cells = std::make_shared<VortexCellMetas>(1);
  cells->front().flat_segment_ranges = {{0, 8}};
  for (const bool local_io : {false, true}) {
    VortexTranslator::AsyncLoadOptions options{.read_window_bytes = 4, .use_local_io_pool = local_io};
    ASSERT_AND_ASSIGN(auto loader, VortexTranslator::Make(cells, fs, "source", fs, "sparse",
                                                          CacheWarmupPolicy::CacheWarmupPolicy_Disable, options));
    // This throws on the blocking file's I/O worker, not where the read is submitted.
    source->on_read = []() -> arrow::Result<int64_t> { throw std::bad_alloc(); };
    try {
      (void)loader->get_cells(nullptr, {0});
      FAIL() << "expected native allocation failure";
    } catch (const milvus::SegcoreError& error) {
      EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::MemAllocateFailed);
    }
    source->on_read = [] { return 3; };
    EXPECT_THROW((void)loader->get_cells(nullptr, {0}), milvus::SegcoreError);
    source->on_read = {};
    sparse->FailWriteAt(4);
    try {
      (void)loader->get_cells(nullptr, {0});
      FAIL() << "expected partial write failure";
    } catch (const milvus::SegcoreError& error) {
      EXPECT_EQ(error.get_error_code(), milvus::ErrorCode::StorageError);
    }
    ASSERT_AND_ASSIGN(auto cleared, sparse->ReadAt(0, 8));
    EXPECT_EQ(cleared->ToString(), std::string(8, '\0'));
    sparse->FailWriteAt(-1);
    auto pinned = loader->get_cells(nullptr, {0});
    ASSERT_AND_ASSIGN(auto data, sparse->ReadAt(0, 8));
    EXPECT_EQ(data->ToString(), "abcdefgh");
    pinned.clear();
    ASSERT_AND_ASSIGN(auto evicted, sparse->ReadAt(0, 8));
    EXPECT_EQ(evicted->ToString(), std::string(8, '\0'));
  }
}

TEST(VortexTranslatorResourceTest, OpenOnlyPolicyDisablesDataHandleBeforeCellLoadsAndReloads) {
  auto origin = std::make_shared<InMemoryVortexRangeFileSystem>();
  ASSERT_AND_ASSIGN(auto source, origin->GetInMemoryFile("test-bucket/source"));
  ASSERT_STATUS_OK(source->WriteAt(0, arrow::Buffer::FromString("cell-data")));
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.bucket_name = "test-bucket";
  config.talon_mode = TalonMode::Full;
  config.talon_open_only = true;
  config.talon_coordinator = "127.0.0.1:0";
  ASSERT_AND_ASSIGN(auto fs, TalonFileSystemProducer(config, origin).Make());
  auto cells = std::make_shared<VortexCellMetas>(1);
  (*cells)[0].storage_bytes = 9;
  (*cells)[0].flat_segment_ranges = {{0, 9}};
  auto sparse = std::make_shared<InMemoryVortexRangeFileSystem>();
  ASSERT_AND_ASSIGN(auto translator, VortexTranslator::Make(cells, fs, "test-bucket/source", sparse, "sparse",
                                                            CacheWarmupPolicy::CacheWarmupPolicy_Disable));
  ASSERT_AND_ASSIGN(auto output, sparse->GetInMemoryFile("sparse"));
  for (int reload = 0; reload < 2; ++reload) {
    auto loaded = translator->get_cells(nullptr, {0});
    ASSERT_EQ(loaded.size(), 1);
    ASSERT_AND_ASSIGN(auto data, output->ReadAt(0, 9));
    EXPECT_EQ(data->ToString(), "cell-data");
  }
  auto observable = std::dynamic_pointer_cast<Observable>(fs);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetReadCount(), 0);
}

TEST(VortexTranslatorResourceTest, RejectsInvalidCellsAndOverflowingBatches) {
  auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto cell_metas = std::make_shared<VortexCellMetas>(3);
  (*cell_metas)[0].storage_bytes = std::numeric_limits<int64_t>::max();
  (*cell_metas)[1].storage_bytes = 1;
  (*cell_metas)[2].storage_bytes = std::numeric_limits<uint64_t>::max();
  ASSERT_AND_ASSIGN(auto translator, VortexTranslator::Make(cell_metas, fs, "source", fs, "sparse"));

  EXPECT_EQ(translator->estimated_loading_usage({0}).resident.memory_bytes, std::numeric_limits<int64_t>::max());
  EXPECT_THROW((void)translator->estimated_loading_usage({-1}), std::out_of_range);
  EXPECT_THROW((void)translator->estimated_loading_usage({0, 3}), std::out_of_range);
  EXPECT_THROW((void)translator->estimated_loading_usage({0, 1}), std::overflow_error);
  EXPECT_THROW((void)translator->estimated_loading_usage({2}), std::overflow_error);
  EXPECT_THROW((void)translator->estimated_loading_usage({2, 1}), std::overflow_error);
}

TEST(VortexTranslatorResourceTest, FailedLoadsReleaseRequestedRangesAndCanRetry) {
  enum class Failure { Read, PartialWrite, WriteException };
  for (const auto failure : {Failure::Read, Failure::PartialWrite, Failure::WriteException}) {
    SCOPED_TRACE(static_cast<int>(failure));
    auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
    ASSERT_AND_ASSIGN(auto source, fs->GetInMemoryFile("source"));
    ASSERT_STATUS_OK(source->WriteAt(0, arrow::Buffer::FromString(std::string(40, 'x'))));
    ASSERT_AND_ASSIGN(auto sparse, fs->GetInMemoryFile("sparse"));
    ASSERT_STATUS_OK(sparse->WriteAt(8, arrow::Buffer::FromString(std::string(8, 'f'))));

    auto cell_metas = std::make_shared<VortexCellMetas>(3);
    for (size_t i = 0; i < cell_metas->size(); ++i) {
      (*cell_metas)[i].cell_id = i;
      (*cell_metas)[i].storage_bytes = 8;
      (*cell_metas)[i].flat_segment_ranges = {{i * 16, 8}};
    }
    ASSERT_AND_ASSIGN(auto translator, VortexTranslator::Make(cell_metas, fs, "source", fs, "sparse"));
    auto retained = translator->get_cells(nullptr, {2});
    const auto writes_before = sparse->WriteRanges().size();

    // Validate the complete request before creating cleanup owners.
    EXPECT_THROW((void)translator->get_cells(nullptr, {2, -1}), std::out_of_range);
    EXPECT_EQ(sparse->WriteRanges().size(), writes_before);

    if (failure == Failure::Read) {
      source->FailReadAt(16);
    } else {
      sparse->FailWriteAt(16, failure == Failure::WriteException);
    }
    EXPECT_THROW((void)translator->get_cells(nullptr, {0, 1}), std::runtime_error);
    const auto writes = sparse->WriteRanges();
    ASSERT_GT(writes.size(), writes_before);
    EXPECT_EQ(writes[writes_before].offset, 0u);
    EXPECT_EQ(writes[writes_before].length, 8u);
    if (failure != Failure::Read) {
      EXPECT_EQ(writes.back().offset, 16u);
      EXPECT_EQ(writes.back().length, 4u);
    }
    for (const auto offset : {0, 16}) {
      ASSERT_AND_ASSIGN(auto data, sparse->ReadAt(offset, 8));
      EXPECT_EQ(std::string(reinterpret_cast<const char*>(data->data()), 8), std::string(8, '\0'));
    }
    ASSERT_AND_ASSIGN(auto footer, sparse->ReadAt(8, 8));
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(footer->data()), 8), std::string(8, 'f'));
    ASSERT_AND_ASSIGN(auto retained_data, sparse->ReadAt(32, 8));
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(retained_data->data()), 8), std::string(8, 'x'));

    source->FailReadAt(-1);
    sparse->FailWriteAt(-1);
    {
      auto retried = translator->get_cells(nullptr, {0, 1});
      ASSERT_EQ(retried.size(), 2u);
      for (const auto offset : {0, 16}) {
        ASSERT_AND_ASSIGN(auto data, sparse->ReadAt(offset, 8));
        EXPECT_EQ(std::string(reinterpret_cast<const char*>(data->data()), 8), std::string(8, 'x'));
      }
    }
    for (const auto offset : {0, 16}) {
      ASSERT_AND_ASSIGN(auto data, sparse->ReadAt(offset, 8));
      EXPECT_EQ(std::string(reinterpret_cast<const char*>(data->data()), 8), std::string(8, '\0'));
    }
    ASSERT_AND_ASSIGN(auto still_retained, sparse->ReadAt(32, 8));
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(still_retained->data()), 8), std::string(8, 'x'));
  }
}

class VortexLocalFormatTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    api::SetValue(properties_, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, "2");

    ASSERT_AND_ASSIGN(schema_, CreateTestSchema(needed_columns_));
    for (int64_t batch_idx = 0; batch_idx < batch_count_; ++batch_idx) {
      ASSERT_AND_ASSIGN(auto rb, CreateTestData(schema_, batch_idx * rows_per_batch_, false, rows_per_batch_, 4, 50,
                                                needed_columns_));
      record_batches_.emplace_back(std::move(rb));
    }

    ASSERT_AND_ASSIGN(file_system_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));
  }

  void TearDown() override {
    auto storage_type = GetEnvVar(ENV_VAR_STORAGE_TYPE).ValueOr("");
    if (storage_type == "local" || storage_type.empty()) {
      boost::filesystem::remove_all(test_file_name_);
    }
  }

  [[nodiscard]] int64_t recordBatchsRows() const { return batch_count_ * rows_per_batch_; }

  arrow::Result<std::shared_ptr<arrow::RecordBatch>> ChunkedArrayToRecordBatch(
      const std::shared_ptr<arrow::ChunkedArray>& chunkedarray) {
    auto chunk_size = chunkedarray->num_chunks();
    if (chunk_size == 1) {
      return arrow::RecordBatch::FromStructArray(chunkedarray->chunk(0));
    }

    std::vector<std::shared_ptr<arrow::RecordBatch>> rbs;
    for (int i = 0; i < chunk_size; ++i) {
      ARROW_ASSIGN_OR_RAISE(auto rb, arrow::RecordBatch::FromStructArray(chunkedarray->chunk(i)));
      rbs.emplace_back(rb);
    }

    return arrow::ConcatenateRecordBatches(rbs);
  }

  const std::vector<std::string>& data_columns() const { return data_columns_; }

  arrow::Result<api::ColumnGroupFile> WriteVortexFile() {
    ARROW_ASSIGN_OR_RAISE(auto vx_writer,
                          vortex::VortexFileWriter::Open(file_system_, schema_, test_file_name_,
                                                         std::make_shared<const api::Properties>(properties_)));
    for (const auto& rb : record_batches_) {
      ARROW_RETURN_NOT_OK(vx_writer->Write(rb));
    }
    ARROW_RETURN_NOT_OK(vx_writer->Flush());
    return vx_writer->Close();
  }

  arrow::Result<api::ColumnGroupFile> WriteEmptyVortexFile() {
    ARROW_ASSIGN_OR_RAISE(auto vx_writer,
                          vortex::VortexFileWriter::Open(file_system_, schema_, test_file_name_,
                                                         std::make_shared<const api::Properties>(properties_)));
    ARROW_ASSIGN_OR_RAISE(auto empty_rb, CreateTestData(schema_, 0, false, 0, 4, 50, needed_columns_));
    ARROW_RETURN_NOT_OK(vx_writer->Write(empty_rb));
    ARROW_RETURN_NOT_OK(vx_writer->Flush());
    return vx_writer->Close();
  }

  std::shared_ptr<VortexFooterReader> MakeFooterReader(const api::ColumnGroupFile& cgfile,
                                                       const std::shared_ptr<arrow::fs::FileSystem>& sparse_fs) const {
    return std::make_shared<VortexFooterReader>(sparse_fs, "test-file.vx.sparse", test_file_name_,
                                                cgfile.Get<uint64_t>(api::kPropertyFileSize),
                                                cgfile.Get<uint64_t>(api::kPropertyFooterSize));
  }

  protected:
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::fs::FileSystem> file_system_;
  std::vector<std::shared_ptr<arrow::RecordBatch>> record_batches_;
  const char* test_file_name_ = "test-file.vx";
  api::Properties properties_;

  private:
  const std::array<bool, 4> needed_columns_ = {true, true, true, false};
  const std::vector<std::string> data_columns_ = {"id", "name", "value"};
  const int64_t rows_per_batch_ = 8192;
  const int64_t batch_count_ = 4;
};

TEST_F(VortexLocalFormatTest, TestFooterReaderOpensZeroRowVortexFile) {
  ASSERT_AND_ASSIGN(auto cgfile, WriteEmptyVortexFile());
  ASSERT_EQ(0, cgfile.end_index);
  ASSERT_GT(cgfile.Get<uint64_t>(api::kPropertyFileSize), 0);
  ASSERT_GT(cgfile.Get<uint64_t>(api::kPropertyFooterSize), 0);

  auto footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(footer_reader->Open(file_system_));
  ASSERT_TRUE(footer_reader->opened());
  ASSERT_EQ(footer_reader->rows(), 0);
  ASSERT_NE(footer_reader->file_schema(), nullptr);
  const auto physical_footer_size = footer_reader->footer_size();
  ASSERT_GT(physical_footer_size, 0);
  ASSERT_LE(physical_footer_size, cgfile.Get<uint64_t>(api::kPropertyFooterSize));

  auto too_small_footer_file = cgfile;
  too_small_footer_file.Set(api::kPropertyFooterSize, physical_footer_size - 1);
  auto too_small_footer_reader =
      MakeFooterReader(too_small_footer_file, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(too_small_footer_reader->Open(file_system_));
  ASSERT_TRUE(too_small_footer_reader->opened());
  ASSERT_EQ(too_small_footer_reader->rows(), 0);
  ASSERT_EQ(too_small_footer_reader->footer_size(), physical_footer_size);

  auto tiny_footer_file = cgfile;
  tiny_footer_file.Set(api::kPropertyFooterSize, static_cast<uint64_t>(1));
  auto tiny_footer_reader = MakeFooterReader(tiny_footer_file, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(tiny_footer_reader->Open(file_system_));
  ASSERT_TRUE(tiny_footer_reader->opened());
  ASSERT_EQ(tiny_footer_reader->rows(), 0);
  ASSERT_EQ(tiny_footer_reader->footer_size(), physical_footer_size);

  ASSERT_AND_ASSIGN(auto cell_metas, BuildVortexCellMetas(footer_reader, "id"));
  AssertLoadableEmptyCellMetas(cell_metas);
  ASSERT_AND_ASSIGN(auto group_cell_metas, BuildVortexGroupCellMetas(footer_reader, data_columns()));
  AssertLoadableEmptyCellMetas(group_cell_metas);
}

TEST_F(VortexLocalFormatTest, TestFooterReaderOpenAfterWriterCloseWithoutWriteIfFileExists) {
  ASSERT_AND_ASSIGN(auto vx_writer,
                    vortex::VortexFileWriter::Open(file_system_, schema_, test_file_name_,
                                                   std::make_shared<const api::Properties>(properties_)));
  ASSERT_AND_ASSIGN(auto cgfile, vx_writer->Close());
  ASSERT_EQ(0, cgfile.end_index);

  ASSERT_AND_ASSIGN(auto file_info, file_system_->GetFileInfo(test_file_name_));
  ASSERT_TRUE(file_info.IsFile());
  ASSERT_GT(file_info.size(), 0);

  auto footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(footer_reader->Open(file_system_));
  ASSERT_TRUE(footer_reader->opened());
  ASSERT_EQ(footer_reader->rows(), 0);
  ASSERT_NE(footer_reader->file_schema(), nullptr);

  ASSERT_AND_ASSIGN(auto cell_metas, BuildVortexCellMetas(footer_reader, "id"));
  AssertLoadableEmptyCellMetas(cell_metas);
  ASSERT_AND_ASSIGN(auto group_cell_metas, BuildVortexGroupCellMetas(footer_reader, data_columns()));
  AssertLoadableEmptyCellMetas(group_cell_metas);
}

TEST_F(VortexLocalFormatTest, TestFooterReaderMissingFilePreservesEnoent) {
  constexpr const char* kMissingPath = "missing-vortex-file-for-enoent-test.vx";
  boost::filesystem::remove(kMissingPath);
  auto footer_reader = std::make_shared<VortexFooterReader>(std::make_shared<InMemoryVortexRangeFileSystem>(),
                                                            "missing-file.vx.sparse", kMissingPath);

  auto status = footer_reader->Open(std::make_shared<arrow::fs::LocalFileSystem>());

  ASSERT_FALSE(status.ok());
  EXPECT_TRUE(status.IsIOError());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
}

TEST_F(VortexLocalFormatTest, TestFooterReaderRefillsLargeUnknownFooter) {
  constexpr uint64_t kInitialTailSize = 256 * 1024;
  constexpr const char* kSparsePath = "test-file.vx.sparse";
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true"), std::nullopt);
  // Make the serialized schema larger than the initial tail.
  const auto& ids = record_batches_.front()->column(0);
  const std::string name_suffix(20 * 1024, 'x');
  arrow::FieldVector fields;
  arrow::ArrayVector columns;
  for (int i = 0; i < 16; ++i) {
    fields.push_back(arrow::field(std::to_string(i) + name_suffix, ids->type()));
    columns.push_back(ids);
  }
  const auto schema = arrow::schema(std::move(fields));
  const auto batch = arrow::RecordBatch::Make(schema, ids->length(), std::move(columns));
  ASSERT_AND_ASSIGN(auto writer, VortexFileWriter::Open(file_system_, schema, test_file_name_,
                                                        std::make_shared<const api::Properties>(properties_)));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto cgfile, writer->Close());
  const auto file_size = cgfile.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size_hint = cgfile.Get<uint64_t>(api::kPropertyFooterSize);
  const auto prefetch_tail_size = footer_size_hint + VortexEofSize();
  ASSERT_LT(prefetch_tail_size, file_size);

  // V2's tail hint covers ZoneMaps as well as the physical footer.
  auto fs_holder = std::make_shared<FileSystemWrapper>(file_system_);
  ASSERT_AND_ASSIGN(auto vxfile, VortexFile::Open(reinterpret_cast<uint8_t*>(fs_holder.get()), test_file_name_,
                                                  file_size, footer_size_hint));
  ASSERT_AND_ASSIGN(auto footer_range, vxfile.FooterByteRange(file_size));
  ASSERT_EQ(footer_range.size(), 2u);
  ASSERT_GT(footer_range[1], kInitialTailSize);
  ASSERT_LT(footer_range[1], prefetch_tail_size);
  const auto physical_footer_size = footer_range[1] - VortexEofSize();

  auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  VortexFooterReader unknown(sparse_fs, kSparsePath, test_file_name_, file_size);
  ASSERT_STATUS_OK(unknown.Open(file_system_, false));
  EXPECT_EQ(unknown.footer_size(), physical_footer_size);
  EXPECT_EQ(unknown.rows(), static_cast<uint64_t>(batch->num_rows()));
  ASSERT_NE(unknown.file_schema(), nullptr);
  EXPECT_TRUE(unknown.file_schema()->Equals(*schema));

  ASSERT_AND_ASSIGN(auto sparse_file, sparse_fs->GetInMemoryFile(kSparsePath));
  const auto ranges = sparse_file->WriteRanges();
  ASSERT_FALSE(ranges.empty());
  EXPECT_EQ(ranges.front().length, kInitialTailSize);
  ASSERT_GT(ranges.size(), 1u);
  auto next_end = file_size;
  for (const auto& range : ranges) {
    EXPECT_GT(range.length, 0u);
    EXPECT_EQ(range.offset + range.length, next_end);
    next_end = range.offset;
  }
  EXPECT_LE(next_end, footer_range[0]);

  auto known_sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto known = MakeFooterReader(cgfile, known_sparse_fs);
  ASSERT_STATUS_OK(known->Open(file_system_, false));
  EXPECT_EQ(known->footer_size(), physical_footer_size);
  ASSERT_AND_ASSIGN(auto known_sparse_file, known_sparse_fs->GetInMemoryFile(kSparsePath));
  const auto known_ranges = known_sparse_file->WriteRanges();
  ASSERT_EQ(known_ranges.size(), 1u);
  EXPECT_EQ(known_ranges.front().offset, file_size - prefetch_tail_size);
  EXPECT_EQ(known_ranges.front().length, prefetch_tail_size);
}

TEST_F(VortexLocalFormatTest, TestFooterReaderDoesNotPrefetchHeaderRangeWhenFooterSizeKnown) {
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());
  const auto file_size = cgfile.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = cgfile.Get<uint64_t>(api::kPropertyFooterSize);
  const auto tail_read_size = footer_size + VortexEofSize();
  ASSERT_LT(tail_read_size, file_size);

  constexpr const char* kSparsePath = "test-file.vx.sparse";
  auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto footer_reader = MakeFooterReader(cgfile, sparse_fs);
  ASSERT_STATUS_OK(footer_reader->Open(file_system_, false));

  ASSERT_AND_ASSIGN(auto sparse_file, sparse_fs->GetInMemoryFile(kSparsePath));
  const auto write_ranges = sparse_file->WriteRanges();
  ASSERT_FALSE(write_ranges.empty());

  const auto tail_offset = file_size - tail_read_size;
  bool saw_footer_tail = false;
  for (const auto& range : write_ranges) {
    EXPECT_NE(range.offset, 0) << "known footer_size should not trigger a separate header prefetch";
    saw_footer_tail = saw_footer_tail || (range.offset == tail_offset && range.length == tail_read_size);
  }
  ASSERT_TRUE(saw_footer_tail);
}

TEST_F(VortexLocalFormatTest, TestFooterReaderOptionalZoneMapLoadControlsPruning) {
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str());
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());
  const auto file_size = cgfile.Get<uint64_t>(api::kPropertyFileSize);
  const auto footer_size = cgfile.Get<uint64_t>(api::kPropertyFooterSize);

  auto fs_holder = std::make_shared<FileSystemWrapper>(file_system_);
  ASSERT_AND_ASSIGN(auto vxfile, VortexFile::Open(reinterpret_cast<uint8_t*>(fs_holder.get()), test_file_name_,
                                                  file_size, footer_size));
  ASSERT_EQ(vxfile.RootLayoutEncoding(), "milvus.v2_zoned_row_group");
  ASSERT_AND_ASSIGN(auto row_group_zonemap_count, vxfile.RowGroupZoneMapCount());
  ASSERT_GT(row_group_zonemap_count, 1u);

  std::vector<uint64_t> candidate_row_group_ids;
  candidate_row_group_ids.reserve(row_group_zonemap_count);
  for (uint64_t row_group_id = 0; row_group_id < row_group_zonemap_count; ++row_group_id) {
    candidate_row_group_ids.emplace_back(row_group_id);
  }

  auto no_zonemap_footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(no_zonemap_footer_reader->Open(file_system_, false));
  ASSERT_AND_ASSIGN(auto unpruned_row_groups,
                    no_zonemap_footer_reader->PruneRowGroups("id >= 1000000", candidate_row_group_ids));
  ASSERT_EQ(unpruned_row_groups, candidate_row_group_ids);
  ASSERT_STATUS_NOT_OK(no_zonemap_footer_reader->Open(file_system_));

  auto zonemap_sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto zonemap_footer_reader = MakeFooterReader(cgfile, zonemap_sparse_fs);
  ASSERT_STATUS_OK(zonemap_footer_reader->Open(file_system_));
  ASSERT_AND_ASSIGN(auto pruned_row_groups,
                    zonemap_footer_reader->PruneRowGroups("id >= 1000000", candidate_row_group_ids));
  ASSERT_TRUE(pruned_row_groups.empty());

  constexpr auto kSparsePath = "test-file.vx.sparse";
  ASSERT_AND_ASSIGN(auto sparse_file, zonemap_sparse_fs->GetInMemoryFile(kSparsePath));
  const auto reads = sparse_file->WriteRanges();
  ASSERT_EQ(reads.size(), 1u);
  ASSERT_AND_ASSIGN(auto zone_map_segment_ids, vxfile.ZoneMapSegmentIds());
  ASSERT_FALSE(zone_map_segment_ids.empty());
  uint64_t zone_map_start = file_size;
  for (const auto segment_id : zone_map_segment_ids) {
    ASSERT_AND_ASSIGN(auto range, vxfile.SegmentBytes(segment_id));
    zone_map_start = std::min(zone_map_start, range[0]);
  }
  EXPECT_EQ(reads[0].offset, zone_map_start);
  EXPECT_EQ(reads[0].length, footer_size + VortexEofSize());

  // A manifest written with the old hint includes only the physical footer.
  ASSERT_AND_ASSIGN(auto footer_range, vxfile.FooterByteRange(file_size));
  auto legacy_hint_file = cgfile;
  legacy_hint_file.Set(api::kPropertyFooterSize, footer_range[1] - VortexEofSize());
  auto legacy_sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto legacy_reader = MakeFooterReader(legacy_hint_file, legacy_sparse_fs);
  ASSERT_STATUS_OK(legacy_reader->Open(file_system_));
  ASSERT_AND_ASSIGN(auto legacy_pruned, legacy_reader->PruneRowGroups("id >= 1000000", candidate_row_group_ids));
  EXPECT_TRUE(legacy_pruned.empty());
  ASSERT_AND_ASSIGN(auto legacy_sparse_file, legacy_sparse_fs->GetInMemoryFile(kSparsePath));
  EXPECT_GT(legacy_sparse_file->WriteRanges().size(), 1u);
}

TEST_F(VortexLocalFormatTest, TalonFooterReaderUsesOrdinaryRoutingForZoneMaps) {
  test::RecordingTalonServer server(/*fill_byte=*/0x5a, /*fail_reads=*/true);
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("loon-talon-vortex-zonemap-"));
  auto origin = std::make_shared<test::TalonFixtureOrigin>(dir->path().ToString());
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.bucket_name = "test-bucket";
  config.talon_mode = TalonMode::Full;
  config.talon_open_only = true;
  config.talon_coordinator = server.Address();
  ASSERT_STATUS_OK(origin->CreateDir(config.bucket_name));
  ASSERT_AND_ASSIGN(auto wrapped, TalonFileSystemProducer(config, origin).Make());
  auto fs = std::make_shared<FileSystemProxy>(config.bucket_name, std::move(wrapped));
  auto writer_fs = std::make_shared<FileSystemProxy>(config.bucket_name, origin);
  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, "2"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, "131072"), std::nullopt);
  const auto props = std::make_shared<const api::Properties>(properties);
  ASSERT_AND_ASSIGN(auto writer, VortexFileWriter::Open(writer_fs, schema_, test_file_name_, props));
  for (const auto& batch : record_batches_) {
    ASSERT_STATUS_OK(writer->Write(batch));
  }
  ASSERT_AND_ASSIGN(auto file, writer->Close());
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  const auto probe_size = std::min<uint64_t>(file_size, 256 * 1024);
  auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  VortexFooterReader probe_reader(sparse_fs, "probe.vx", test_file_name_, file_size);
  ASSERT_STATUS_OK(probe_reader.Open(fs, /*load_zonemap=*/false));
  const auto probe_reads = server.Reads();
  ASSERT_FALSE(probe_reads.empty());
  EXPECT_EQ(probe_reads.front().msg_type, 12);  // GetExactRange.
  EXPECT_EQ(probe_reads.front().offset, file_size - probe_size);
  EXPECT_EQ(probe_reads.front().length, probe_size);

  // The speculative tail can already cover the zonemaps. Use the physical footer
  // size to exercise separate zonemap reads when reopening the file.
  ASSERT_GT(probe_reader.footer_size(), 0);
  VortexFooterReader reader(sparse_fs, "sparse.vx", test_file_name_, file_size, probe_reader.footer_size());
  ASSERT_STATUS_OK(reader.Open(fs, /*load_zonemap=*/true));
  EXPECT_EQ(reader.rows(), recordBatchsRows());
  const auto reads = server.Reads();
  const auto first_footer_read = probe_reads.size();
  ASSERT_GT(reads.size(), first_footer_read + 1);
  EXPECT_EQ(reads[first_footer_read].msg_type, 12);  // GetExactRange.
  const auto footer_tail_size = probe_reader.footer_size() + VortexEofSize();
  EXPECT_EQ(reads[first_footer_read].offset, file_size - footer_tail_size);
  EXPECT_EQ(reads[first_footer_read].length, footer_tail_size);
  for (size_t i = first_footer_read + 1; i < reads.size(); ++i) {
    EXPECT_EQ(reads[i].msg_type, 10);  // GetVersionedRange.
    EXPECT_LT(reads[i].length, talon::TalonMaxExactReadBytes());
  }
  ASSERT_AND_ASSIGN(auto pruned, reader.PruneRowGroups("id >= 1000000", {0}));
  EXPECT_TRUE(pruned.empty());
}

TEST_F(VortexLocalFormatTest, TestPlannerBuildsRangeAndTakePlans) {
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str());
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());

  auto footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(footer_reader->Open(file_system_));
  ASSERT_AND_ASSIGN(auto cell_metas, BuildVortexCellMetas(footer_reader, "id"));
  ASSERT_AND_ASSIGN(auto planner, VortexPlanner::Make(footer_reader, "id", cell_metas));
  ASSERT_GT(planner->num_cells(), 1u);

  const auto& first_cell = (*cell_metas)[0];
  ASSERT_GT(first_cell.row_count, 2u);

  const auto row_start = first_cell.row_offset + 1;
  const auto row_end = first_cell.row_offset + first_cell.row_count - 1;
  ASSERT_AND_ASSIGN(auto range_plan, planner->PlanForRowRange(row_start, row_end));
  ASSERT_EQ(range_plan.cell_ids, (std::vector<uint64_t>{first_cell.cell_id}));
  auto* range_scan = std::get_if<VortexReadPlan::RangeScan>(&range_plan.read_plan.op);
  ASSERT_NE(range_scan, nullptr);
  ASSERT_EQ(range_scan->ranges.size(), 1u);
  ASSERT_EQ(range_scan->ranges[0].start, row_start);
  ASSERT_EQ(range_scan->ranges[0].end, row_end);
  ASSERT_TRUE(range_plan.read_plan.apply_predicate);

  std::vector<int64_t> offsets{static_cast<int64_t>((*cell_metas)[0].row_offset),
                               static_cast<int64_t>((*cell_metas)[1].row_offset)};
  ASSERT_AND_ASSIGN(auto take_plan, planner->PlanForOffsets(offsets));
  ASSERT_EQ(take_plan.cell_ids, (std::vector<uint64_t>{(*cell_metas)[0].cell_id, (*cell_metas)[1].cell_id}));
  auto* take = std::get_if<VortexReadPlan::Take>(&take_plan.read_plan.op);
  ASSERT_NE(take, nullptr);
  ASSERT_EQ(take->row_indices, offsets);
  ASSERT_EQ(take->ranges.size(), 2u);
  ASSERT_FALSE(take_plan.read_plan.apply_predicate);
}

TEST_F(VortexLocalFormatTest, TestPlannerRejectsInvalidTakeOffsets) {
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str());
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());

  auto footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(footer_reader->Open(file_system_));
  ASSERT_AND_ASSIGN(auto cell_metas, BuildVortexCellMetas(footer_reader, "id"));
  ASSERT_AND_ASSIGN(auto planner, VortexPlanner::Make(footer_reader, "id", std::move(cell_metas)));

  auto duplicate_offsets = planner->PlanForOffsets(std::vector<int64_t>{1, 1});
  ASSERT_STATUS_NOT_OK(duplicate_offsets.status());
  auto unsorted_offsets = planner->PlanForOffsets(std::vector<int64_t>{2, 1});
  ASSERT_STATUS_NOT_OK(unsorted_offsets.status());
  auto negative_offset = planner->PlanForOffsets(std::vector<int64_t>{-1});
  ASSERT_STATUS_NOT_OK(negative_offset.status());
  auto out_of_range_offset = planner->PlanForOffsets(std::vector<int64_t>{recordBatchsRows()});
  ASSERT_STATUS_NOT_OK(out_of_range_offset.status());
}

TEST_F(VortexLocalFormatTest, TestPlannerPredicatePruningFollowsFooterReaderZoneMapState) {
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str());
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());

  auto no_zonemap_footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(no_zonemap_footer_reader->Open(file_system_, false));
  ASSERT_AND_ASSIGN(auto no_zonemap_cell_metas, BuildVortexCellMetas(no_zonemap_footer_reader, "id"));
  ASSERT_AND_ASSIGN(auto no_zonemap_planner,
                    VortexPlanner::Make(no_zonemap_footer_reader, "id", std::move(no_zonemap_cell_metas)));
  ASSERT_GT(no_zonemap_planner->num_cells(), 1u);

  ASSERT_AND_ASSIGN(auto unpruned_plan, no_zonemap_planner->PlanForRowRange(0, recordBatchsRows(), "id >= 1000000"));
  ASSERT_EQ(unpruned_plan.cell_ids.size(), no_zonemap_planner->num_cells());

  auto zonemap_footer_reader = MakeFooterReader(cgfile, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(zonemap_footer_reader->Open(file_system_));
  ASSERT_AND_ASSIGN(auto zonemap_cell_metas, BuildVortexCellMetas(zonemap_footer_reader, "id"));
  ASSERT_AND_ASSIGN(auto zonemap_planner,
                    VortexPlanner::Make(zonemap_footer_reader, "id", std::move(zonemap_cell_metas)));
  ASSERT_EQ(zonemap_planner->num_cells(), no_zonemap_planner->num_cells());

  ASSERT_AND_ASSIGN(auto pruned_plan, zonemap_planner->PlanForRowRange(0, recordBatchsRows(), "id >= 1000000"));
  ASSERT_TRUE(pruned_plan.cell_ids.empty());
}

TEST_F(VortexLocalFormatTest, TakeHonorsSplitRowIndices) {
  ASSERT_EQ(api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, "131072"), std::nullopt);
  ASSERT_AND_ASSIGN(auto file, WriteVortexFile());
  auto schema = arrow::schema({schema_->field(0)});

  MetadataCache cache;
  for (const std::string mode : {"true", "false", "auto"}) {
    SCOPED_TRACE("split_row_indices=" + mode);
    auto properties = std::make_shared<api::Properties>(properties_);
    ASSERT_EQ(api::SetValue(*properties, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES, mode.c_str()), std::nullopt);
    ASSERT_AND_ASSIGN(auto metadata, cache.load_metadata<VortexFormatReader>({}, file, properties, nullptr));
    ASSERT_AND_ASSIGN(auto hit, cache.load_metadata_async<VortexFormatReader>({}, file, properties, nullptr).get());
    ASSERT_EQ(hit, metadata);
    ASSERT_AND_ASSIGN(auto reader, VortexFormatReader::MetaTrait::create_from_metadata(hit, file, schema, {"id"}, ""));
    ASSERT_AND_ASSIGN(auto splits, reader->row_ranges());
    ASSERT_GT(splits.size(), 1);

    // Nearby indices on either side of the auto threshold distinguish both overrides.
    for (size_t count : {splits.size(), splits.size() + 1}) {
      std::vector<int64_t> indices;
      indices.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        indices.push_back(2 * i);
      }
      const bool merge = mode == "true" || (mode == "auto" && count > splits.size());
      for (bool async : {false, true}) {
        SCOPED_TRACE(async ? "take_async" : "take");
        ASSERT_AND_ASSIGN(auto table, async ? reader->take_async(indices).get() : reader->take(indices));
        EXPECT_EQ(table->column(0)->num_chunks(), merge ? 1 : count);
        ASSERT_AND_ASSIGN(auto batch, table->CombineChunksToBatch());
        auto ids = std::static_pointer_cast<arrow::Int64Array>(batch->column(0));
        ASSERT_EQ(ids->length(), count);
        for (size_t i = 0; i < count; ++i) {
          EXPECT_EQ(ids->Value(i), indices[i]);
        }
      }
    }
  }
}

TEST_F(VortexLocalFormatTest, TestReadByPlanAppliesPredicate) {
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str());
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());

  auto vx_reader = vortex::VortexFormatReader(
      file_system_, schema_, test_file_name_, std::make_shared<const api::Properties>(properties_), data_columns(),
      cgfile.Get<uint64_t>(api::kPropertyFileSize), cgfile.Get<uint64_t>(api::kPropertyFooterSize));
  ASSERT_STATUS_OK(vx_reader.open());

  ASSERT_AND_ASSIGN(auto array_stream, vx_reader.read_with_plan(VortexReadPlan{
                                           .op =
                                               VortexReadPlan::RangeScan{
                                                   .ranges = {RowRange{.start = 1000, .end = 1500}},
                                               },
                                           .predicate = "id >= 1200 AND id < 1300",
                                           .apply_predicate = true,
                                       }));
  ASSERT_AND_ASSIGN(auto chunked_array, arrow::ImportChunkedArray(&array_stream));
  ASSERT_AND_ASSIGN(auto rb, ChunkedArrayToRecordBatch(chunked_array));
  ASSERT_EQ(rb->num_rows(), 100);

  auto id_array = std::dynamic_pointer_cast<arrow::Int64Array>(rb->column(0));
  for (int i = 0; i < id_array->length(); ++i) {
    ASSERT_EQ(id_array->Value(i), static_cast<int64_t>(1200 + i));
  }
}

TEST_F(VortexLocalFormatTest, TestReadByPlanEmptyRangeReturnsEmptyStream) {
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());

  auto vx_reader = vortex::VortexFormatReader(
      file_system_, schema_, test_file_name_, std::make_shared<const api::Properties>(properties_), data_columns(),
      cgfile.Get<uint64_t>(api::kPropertyFileSize), cgfile.Get<uint64_t>(api::kPropertyFooterSize));
  ASSERT_STATUS_OK(vx_reader.open());

  ASSERT_AND_ASSIGN(auto array_stream, vx_reader.read_with_plan(VortexReadPlan{
                                           .op =
                                               VortexReadPlan::RangeScan{
                                                   .ranges = {RowRange{.start = 1000, .end = 1000}},
                                               },
                                           .apply_predicate = false,
                                       }));
  ASSERT_AND_ASSIGN(auto chunked_array, arrow::ImportChunkedArray(&array_stream));
  ASSERT_EQ(chunked_array->length(), 0);
}

TEST_F(VortexLocalFormatTest, ReuseReaderOpenedBeforeSparseCellIsLoaded) {
  constexpr int64_t kRows = 1024;
  constexpr const char* kSparsePath = "test-file.vx.sparse";
  const auto schema = arrow::schema({arrow::field("id", arrow::int64())});
  auto properties = std::make_shared<api::Properties>(properties_);
  ASSERT_AND_ASSIGN(auto cache_initial_read,
                    api::GetValue<bool>(properties, PROPERTY_READER_VORTEX_CACHE_INITIAL_READ));
  ASSERT_TRUE(cache_initial_read);
  ASSERT_EQ(api::SetValue(*properties, PROPERTY_READER_VORTEX_CACHE_INITIAL_READ, "false"), std::nullopt);
  arrow::Int64Builder builder;
  std::mt19937 rng(42);
  for (int64_t i = 0; i < kRows; ++i) {
    ASSERT_STATUS_OK(builder.Append(1LL + rng()));
  }
  ASSERT_AND_ASSIGN(auto expected, builder.Finish());
  ASSERT_AND_ASSIGN(auto writer, VortexFileWriter::Open(file_system_, schema, test_file_name_, properties));
  ASSERT_STATUS_OK(writer->Write(arrow::RecordBatch::Make(schema, kRows, {expected})));
  ASSERT_STATUS_OK(writer->Flush());
  ASSERT_AND_ASSIGN(auto file, writer->Close());
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  // The initial footer read must cover the complete data segment for this regression.
  ASSERT_LT(file_size, std::numeric_limits<uint16_t>::max());

  for (const bool async_open : {false, true}) {
    SCOPED_TRACE(async_open);
    auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
    auto footer = MakeFooterReader(file, sparse_fs);
    ASSERT_STATUS_OK(footer->Open(file_system_, /*load_zonemap=*/false));
    ASSERT_AND_ASSIGN(auto metas, BuildVortexCellMetas(footer, "id"));
    ASSERT_EQ(metas->size(), 1u);
    ASSERT_FALSE(metas->front().flat_segment_ranges.empty());
    const auto& range = metas->front().flat_segment_ranges.front();
    ASSERT_GT(range.length, 0u);
    ASSERT_AND_ASSIGN(auto planner, VortexPlanner::Make(footer, "id", metas));
    ASSERT_AND_ASSIGN(auto plan, planner->PlanForRowRange(0, kRows));
    ASSERT_AND_ASSIGN(auto translator,
                      VortexTranslator::Make(metas, file_system_, test_file_name_, sparse_fs, kSparsePath));
    ASSERT_AND_ASSIGN(auto sparse_file, sparse_fs->GetInMemoryFile(kSparsePath));
    auto reader =
        std::make_shared<VortexFormatReader>(sparse_fs, schema, kSparsePath, properties, std::vector<std::string>{"id"},
                                             file_size, file.Get<uint64_t>(api::kPropertyFooterSize));
    ASSERT_STATUS_OK(async_open ? reader->open_async().get() : reader->open());

    for (int load = 0; load < 2; ++load) {
      SCOPED_TRACE(load);
      ASSERT_AND_ASSIGN(auto hole, sparse_file->ReadAt(range.offset, range.length));
      ASSERT_TRUE(std::all_of(hole->data(), hole->data() + hole->size(), [](uint8_t b) { return b == 0; }));
      auto cells = translator->get_cells(nullptr, {0});
      ASSERT_EQ(cells.size(), 1u);
      ASSERT_AND_ASSIGN(auto stream, reader->read_with_plan(plan.read_plan));
      ASSERT_AND_ASSIGN(auto array, arrow::ImportChunkedArray(&stream));
      ASSERT_AND_ASSIGN(auto batch, ChunkedArrayToRecordBatch(array));
      EXPECT_TRUE(batch->column(0)->Equals(expected));
      ASSERT_AND_ASSIGN(auto taken, reader->take({kRows - 1}));
      EXPECT_TRUE(taken->column(0)->Equals(arrow::ChunkedArray(expected->Slice(kRows - 1, 1))));
    }
  }
}

TEST_F(VortexLocalFormatTest, ReferenceOwnedBuffersOnlyForDataReads) {
  ASSERT_AND_ASSIGN(auto file, WriteVortexFile());
  const auto size = file.Get<uint64_t>(api::kPropertyFileSize);
  ASSERT_AND_ASSIGN(auto source, file_system_->OpenInputFile(test_file_name_));
  ASSERT_AND_ASSIGN(auto data, source->ReadAt(0, size));
  auto footer = MakeFooterReader(file, std::make_shared<InMemoryVortexRangeFileSystem>());
  ASSERT_STATUS_OK(footer->Open(file_system_));
  ASSERT_AND_ASSIGN(auto cells, BuildVortexGroupCellMetas(footer, data_columns()));
  ASSERT_FALSE(cells->empty());
  const auto ordinary = VortexFormatReader::MetaTrait::cache_key(file);
  for (bool reference : {false, true}) {
    SCOPED_TRACE(reference);
    auto props = std::make_shared<api::Properties>(properties_);
    if (reference) {
      ASSERT_EQ(api::SetValue(*props, PROPERTY_READER_VORTEX_BUFFER_REFERENCE, "true"), std::nullopt);
    } else {
      // Reference reads must bypass the footer cache even with the default setting.
      ASSERT_EQ(api::SetValue(*props, PROPERTY_READER_VORTEX_CACHE_INITIAL_READ, "false"), std::nullopt);
    }
    EXPECT_EQ(VortexFormatReader::MetaTrait::cache_key(file, props) == ordinary, !reference);
    for (bool async : {false, true}) {
      SCOPED_TRACE(async);
      auto source_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
      ASSERT_AND_ASSIGN(auto input, source_fs->GetInMemoryFile(test_file_name_));
      ASSERT_STATUS_OK(input->WriteAt(0, data));
      input->backing = data;
      if (reference) {
        for (const auto& cell : *cells) {
          input->allowed_segments.insert(input->allowed_segments.end(), cell.flat_segment_ranges.begin(),
                                         cell.flat_segment_ranges.end());
        }
        ASSERT_FALSE(input->allowed_segments.empty());
      }
      auto fs = std::make_shared<arrow::fs::SubTreeFileSystem>("", source_fs);
      auto reader = std::make_shared<VortexFormatReader>(fs, schema_, test_file_name_, props, data_columns(), size,
                                                         file.Get<uint64_t>(api::kPropertyFooterSize));
      ASSERT_STATUS_OK(async ? reader->open_async().get() : reader->open());
      EXPECT_EQ(input->buffer_reads.load(), 0);
      const std::vector<int64_t> indices{0, 1};
      ASSERT_AND_ASSIGN(auto taken, async ? reader->take_async(indices).get() : reader->take(indices));
      EXPECT_TRUE(taken->column(0)->Equals(arrow::ChunkedArray(record_batches_[0]->column(0)->Slice(0, 2))));
      EXPECT_EQ(input->buffer_reads.exchange(0) > 0, reference);

      VortexReadPlan plan;
      plan.op = VortexReadPlan::RangeScan{.ranges = {{0, static_cast<uint64_t>(recordBatchsRows())}}};
      ASSERT_AND_ASSIGN(auto stream, reader->read_with_plan(plan));
      ASSERT_AND_ASSIGN(auto array, arrow::ImportChunkedArray(&stream));
      EXPECT_EQ(array->length(), recordBatchsRows());
      EXPECT_EQ(input->buffer_reads.exchange(0) > 0, reference);

      // get_chunk requests a larger I/O window. It must still respect segment boundaries.
      ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
      ASSERT_GT(chunk->num_rows(), 0);
      EXPECT_EQ(input->buffer_reads.load() > 0, reference);

      if (reference) {
        input->short_read = true;
        EXPECT_FALSE(reader->take({2}).ok());
      }
    }
  }
}

TEST_F(VortexLocalFormatTest, ExplicitReferencesRequireCapableInput) {
  ASSERT_AND_ASSIGN(auto file, WriteVortexFile());
  const auto size = file.Get<uint64_t>(api::kPropertyFileSize);
  ASSERT_AND_ASSIGN(auto source, file_system_->OpenInputFile(test_file_name_));
  ASSERT_AND_ASSIGN(auto data, source->ReadAt(0, size));
  auto props = std::make_shared<api::Properties>(properties_);
  ASSERT_TRUE(api::SetValue(*props, PROPERTY_READER_VORTEX_BUFFER_REFERENCE, "coalesced").has_value());
  ASSERT_EQ(api::SetValue(*props, PROPERTY_READER_VORTEX_BUFFER_REFERENCE, "true"), std::nullopt);
  for (bool async : {false, true}) {
    for (bool throws : {false, true}) {
      auto fs = std::make_shared<InMemoryVortexRangeFileSystem>();
      ASSERT_AND_ASSIGN(auto input, fs->GetInMemoryFile(test_file_name_));
      ASSERT_STATUS_OK(input->WriteAt(0, data));
      input->throw_on_capability_check = throws;
      auto reader = std::make_shared<VortexFormatReader>(fs, schema_, test_file_name_, props, data_columns(), size,
                                                         file.Get<uint64_t>(api::kPropertyFooterSize));
      auto status = async ? reader->open_async().get() : reader->open();
      EXPECT_TRUE(throws ? status.IsIOError() : status.IsNotImplemented()) << status;
      const char* expected = throws ? "injected capability error" : "zero-copy input file";
      EXPECT_NE(status.ToString().find(expected), std::string::npos) << status;
      EXPECT_EQ(input->buffer_reads.load(), 0);
    }
  }
}

TEST_F(VortexLocalFormatTest, TestTranslatorLoadsAndReleasesCellRanges) {
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str());
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());

  auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto footer_reader = MakeFooterReader(cgfile, sparse_fs);
  ASSERT_STATUS_OK(footer_reader->Open(file_system_));
  ASSERT_AND_ASSIGN(auto cell_metas, BuildVortexCellMetas(footer_reader, "id"));
  ASSERT_GT(cell_metas->size(), 1u);

  constexpr const char* kSparsePath = "test-file.vx.sparse";
  ASSERT_AND_ASSIGN(auto translator,
                    VortexTranslator::Make(cell_metas, file_system_, test_file_name_, sparse_fs, kSparsePath));
  ASSERT_EQ(translator->num_cells(), cell_metas->size());
  ASSERT_EQ(translator->key(), test_file_name_);
  ASSERT_EQ(translator->cell_id_of(1), 1);
  ASSERT_EQ(translator->cells_storage_bytes({0, 1}),
            static_cast<int64_t>((*cell_metas)[0].storage_bytes + (*cell_metas)[1].storage_bytes));

  uint64_t expected_pinned_bytes = 0;
  for (const auto& range : MergeByteRanges((*cell_metas)[0].flat_segment_ranges)) {
    expected_pinned_bytes += range.length;
  }
  const auto usage = translator->estimated_loading_usage({0});
  ASSERT_GT(usage.resident.memory_bytes, 0);
  ASSERT_EQ(usage.resident, usage.private_overhead);
  ASSERT_EQ(usage.shared_overhead, (milvus::cachinglayer::ResourceUsage{0, 0}));

  ASSERT_AND_ASSIGN(auto sparse_file, sparse_fs->GetInMemoryFile(kSparsePath));
  ASSERT_EQ(sparse_file->Size(), cgfile.Get<uint64_t>(api::kPropertyFileSize));

  {
    auto cells = translator->get_cells(nullptr, {0});
    ASSERT_EQ(cells.size(), 1u);
    ASSERT_EQ(cells[0].first, 0);
    ASSERT_EQ(cells[0].second->meta().cell_id, 0u);
    ASSERT_EQ(cells[0].second->pinned_bytes(),
              std::max<uint64_t>((*cell_metas)[0].storage_bytes, expected_pinned_bytes));
    ASSERT_EQ(cells[0].second->CellByteSize().memory_bytes, static_cast<int64_t>(cells[0].second->pinned_bytes()));

    const auto& loaded_range = (*cell_metas)[0].flat_segment_ranges[0];
    const auto bytes_to_check = std::min<uint64_t>(loaded_range.length, 64);
    ASSERT_AND_ASSIGN(auto source_file, file_system_->OpenInputFile(test_file_name_));
    ASSERT_AND_ASSIGN(auto source_data, source_file->ReadAt(static_cast<int64_t>(loaded_range.offset), bytes_to_check));
    ASSERT_AND_ASSIGN(auto sparse_data, sparse_file->ReadAt(static_cast<int64_t>(loaded_range.offset), bytes_to_check));
    ASSERT_EQ(std::memcmp(source_data->data(), sparse_data->data(), bytes_to_check), 0);
  }

  ASSERT_AND_ASSIGN(auto punched_data,
                    sparse_file->ReadAt(static_cast<int64_t>((*cell_metas)[0].flat_segment_ranges[0].offset), 1));
  ASSERT_EQ(punched_data->data()[0], 0);

  EXPECT_THROW(
      (void)translator->estimated_loading_usage({static_cast<milvus::cachinglayer::cid_t>(translator->num_cells())}),
      std::out_of_range);
  EXPECT_THROW(
      (void)translator->cells_storage_bytes({static_cast<milvus::cachinglayer::cid_t>(translator->num_cells())}),
      std::out_of_range);
  EXPECT_THROW((void)translator->get_cells(nullptr, {-1}), std::out_of_range);
}

TEST_F(VortexLocalFormatTest, TestTranslatorRejectsInvalidInputs) {
  auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
  auto cell_metas = std::make_shared<const VortexCellMetas>();

  ASSERT_STATUS_NOT_OK(
      VortexTranslator::Make(cell_metas, nullptr, test_file_name_, sparse_fs, "test-file.vx.sparse").status());
  ASSERT_STATUS_NOT_OK(
      VortexTranslator::Make(cell_metas, file_system_, test_file_name_, nullptr, "test-file.vx.sparse").status());
  ASSERT_STATUS_NOT_OK(
      VortexTranslator::Make(nullptr, file_system_, test_file_name_, sparse_fs, "test-file.vx.sparse").status());

  auto local_fs = std::make_shared<arrow::fs::LocalFileSystem>();
  ASSERT_STATUS_NOT_OK(
      VortexTranslator::Make(cell_metas, file_system_, test_file_name_, local_fs, "test-file.vx.sparse").status());
}

TEST_F(VortexLocalFormatTest, TestEncryptedFooterReaderAndTranslator) {
  const std::string key(24, '\x22');
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true");
  api::SetValue(properties_, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, "131072");
  properties_[PROPERTY_WRITER_ENC_ENABLE] = true;
  properties_[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(key);
  properties_[PROPERTY_WRITER_ENC_META] = std::string("sparse-key");

  for (const char* alg : {ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1}) {
    SCOPED_TRACE(alg);
    properties_[PROPERTY_WRITER_ENC_ALGORITHM] = std::string(alg);
    ASSERT_AND_ASSIGN(auto cgfile, WriteVortexFile());
    const auto file_size = cgfile.Get<uint64_t>(api::kPropertyFileSize);
    const auto footer_size = cgfile.Get<uint64_t>(api::kPropertyFooterSize);

    auto sparse_fs = std::make_shared<InMemoryVortexRangeFileSystem>();
    KeyRetriever kr = [key](const std::string& m) {
      EXPECT_EQ(m, "sparse-key");
      return key;
    };
    auto fr =
        std::make_shared<VortexFooterReader>(sparse_fs, "enc.sparse", test_file_name_, file_size, footer_size, kr);
    ASSERT_STATUS_OK(fr->Open(file_system_, true));
    ASSERT_AND_ASSIGN(auto pruned, fr->PruneRowGroups("id >= 1000000", {0}));
    EXPECT_TRUE(pruned.empty());

    ASSERT_AND_ASSIGN(auto metas, BuildVortexCellMetas(fr, "id"));
    ASSERT_AND_ASSIGN(auto planner, VortexPlanner::Make(fr, "id", metas));
    ASSERT_AND_ASSIGN(auto plan, planner->PlanForRowRange(0, recordBatchsRows()));
    ASSERT_AND_ASSIGN(auto translator,
                      VortexTranslator::Make(metas, file_system_, test_file_name_, sparse_fs, "enc.sparse"));
    auto sparse_props = properties_;
    sparse_props[PROPERTY_READER_VORTEX_CACHE_INITIAL_READ] = false;
    auto reader =
        std::make_shared<VortexFormatReader>(sparse_fs, arrow::schema({schema_->field(0)}), "enc.sparse",
                                             std::make_shared<const api::Properties>(sparse_props),
                                             std::vector<std::string>{"id"}, file_size, fr->footer_size(), kr);
    ASSERT_STATUS_OK(reader->open());
    std::vector<milvus::cachinglayer::cid_t> cids(metas->size());
    for (size_t i = 0; i < metas->size(); ++i) cids[i] = static_cast<milvus::cachinglayer::cid_t>(i);
    auto guards = translator->get_cells(nullptr, cids);
    ASSERT_AND_ASSIGN(auto stream, reader->read_with_plan(plan.read_plan));
    ASSERT_AND_ASSIGN(auto chunked, arrow::ImportChunkedArray(&stream));
    ASSERT_EQ(chunked->length(), static_cast<int64_t>(recordBatchsRows()));
    ASSERT_AND_ASSIGN(auto decrypted_rb, ChunkedArrayToRecordBatch(chunked));
    arrow::ArrayVector expected_ids;
    for (const auto& rb : record_batches_) expected_ids.push_back(rb->column(0));
    ASSERT_AND_ASSIGN(auto expected_id_array, arrow::Concatenate(expected_ids));
    EXPECT_TRUE(decrypted_rb->column(0)->Equals(*expected_id_array));
  }
}

}  // namespace milvus_storage
