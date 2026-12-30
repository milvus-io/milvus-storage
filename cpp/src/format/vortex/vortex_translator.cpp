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

#include "milvus-storage/format/vortex/vortex_translator.h"

#include <algorithm>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

#include <arrow/buffer.h>
#include <arrow/io/interfaces.h>
#include <arrow/util/future.h>
#include <fmt/format.h>
#include <folly/coro/AsyncScope.h>
#include <folly/coro/BlockingWait.h>
#include <folly/coro/Promise.h>
#include <folly/coro/WithCancellation.h>

#include "cachinglayer/LoadAdmissionController.h"
#include "cachinglayer/LoadOverheadController.h"
#include "cachinglayer/LoadScheduling.h"
#include "cachinglayer/LocalFileIOPool.h"
#include "cachinglayer/Manager.h"
#include "common/OpContext.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/extend_status.h"

#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "milvus-storage/filesystem/util_internal.h"

namespace milvus_storage::vortex {

namespace cache = milvus::cachinglayer;

namespace {

static uint64_t CheckedAddByteSize(uint64_t total, uint64_t value, const char* label) {
  if (total > std::numeric_limits<uint64_t>::max() - value) {
    throw std::overflow_error(fmt::format("{} overflows uint64_t", label));
  }
  return total + value;
}

static int64_t ToResourceBytes(uint64_t bytes, const char* label) {
  if (bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::overflow_error(fmt::format("{} overflows int64_t", label));
  }
  return static_cast<int64_t>(bytes);
}

static void CheckCellId(milvus::cachinglayer::cid_t cid, size_t count) {
  if (cid < 0 || static_cast<size_t>(cid) >= count) {
    throw std::out_of_range(fmt::format("Vortex cell id {} is out of range, num_cells={}", cid, count));
  }
}

static uint64_t PinnedByteSize(const VortexCellMeta& meta) {
  uint64_t total = 0;
  for (const auto& range : MergeByteRanges(meta.flat_segment_ranges)) {
    total = CheckedAddByteSize(total, range.length, "Merged vortex byte range size");
  }
  return std::max(meta.storage_bytes, total);
}

}  // namespace

VortexCellGuard::VortexCellGuard(VortexCellMetasPtr cell_metas,
                                 uint64_t cell_id,
                                 std::shared_ptr<VortexRangeFile> range_file)
    : cell_metas_(std::move(cell_metas)),
      cell_id_(cell_id),
      range_file_(std::move(range_file)),
      pinned_bytes_(PinnedByteSize(meta())) {}

VortexCellGuard::~VortexCellGuard() {
  if (!range_file_) {
    return;
  }
  for (const auto& byte_range : MergeByteRanges(meta().flat_segment_ranges)) {
    range_file_->Punch(byte_range.offset, byte_range.length);
  }
}

milvus::cachinglayer::ResourceUsage VortexCellGuard::CellByteSize() const {
  const auto bytes = pinned_bytes_ > 0 ? pinned_bytes_ : meta().memory_bytes;
  return {ToResourceBytes(bytes, "Vortex cell byte size"), 0};
}

arrow::Result<std::unique_ptr<VortexTranslator>> VortexTranslator::Make(
    VortexCellMetasPtr cell_metas,
    std::shared_ptr<arrow::fs::FileSystem> source_fs,
    std::string source_path,
    std::shared_ptr<arrow::fs::FileSystem> sparse_fs,
    std::string sparse_path,
    CacheWarmupPolicy cache_warmup_policy,
    std::optional<AsyncLoadOptions> async_load) {
  if (async_load && async_load->read_window_bytes <= 0) {
    return arrow::Status::Invalid("Vortex async read window must be positive");
  }
  if (!source_fs) {
    return arrow::Status::Invalid("VortexTranslator requires a non-null source filesystem");
  }
  if (!sparse_fs) {
    return arrow::Status::Invalid("VortexTranslator requires a non-null range filesystem");
  }
  if (!cell_metas) {
    return arrow::Status::Invalid("VortexTranslator requires non-null cell metas");
  }
  ARROW_ASSIGN_OR_RAISE(auto range_file, GetVortexRangeFile(sparse_fs, sparse_path));
  if (!range_file) {
    return arrow::Status::Invalid("VortexTranslator requires a non-null range file");
  }

  ARROW_ASSIGN_OR_RAISE(auto input_file, source_fs->OpenInputFile(source_path));

  return std::unique_ptr<VortexTranslator>(new VortexTranslator(std::move(cell_metas), std::move(input_file),
                                                                std::move(range_file), std::move(source_path),
                                                                cache_warmup_policy, std::move(async_load)));
}

VortexTranslator::VortexTranslator(VortexCellMetasPtr cell_metas,
                                   std::shared_ptr<arrow::io::RandomAccessFile> input_file,
                                   std::shared_ptr<VortexRangeFile> range_file,
                                   std::string key,
                                   CacheWarmupPolicy cache_warmup_policy,
                                   std::optional<AsyncLoadOptions> async_load)
    : cell_metas_(std::move(cell_metas)),
      input_file_(std::move(input_file)),
      async_load_(std::move(async_load)),
      range_file_(std::move(range_file)),
      key_(std::move(key)),
      meta_(milvus::cachinglayer::StorageType::MEMORY,
            milvus::cachinglayer::CellIdMappingMode::IDENTICAL,
            milvus::cachinglayer::CellDataType::SCALAR_FIELD,
            cache_warmup_policy,
            true) {
  // This handle only fills data cells. Open-only Talon uses the origin's capabilities.
  if (talon::internal::ControlTalonForFile(input_file_.get(), false)) {
    async_file_ = dynamic_cast<NonBlockingRandomAccessFile*>(input_file_.get());
  }
  // Only CacheSlots with eviction enabled reserve shared loading overhead.
  if (async_load_ && cache::Manager::GetInstance().isEvictionEnabled()) {
    meta_.loading_overhead_config = cache::LoadingOverheadConfig{
        cache::LoadingOverheadGroupBinding{cache::LoadMemoryOverheadController::GetInstance().GetOrCreate(),
                                           async_load_->read_window_bytes},
        std::nullopt};
  }
}

milvus::cachinglayer::cid_t VortexTranslator::cell_id_of(milvus::cachinglayer::uid_t uid) const { return uid; }

milvus::cachinglayer::LoadingResourceUsage VortexTranslator::estimated_loading_usage(
    const std::vector<milvus::cachinglayer::cid_t>& cids) const {
  uint64_t total = 0;
  const auto& cell_metas = *cell_metas_;
  for (auto cid : cids) {
    CheckCellId(cid, cell_metas.size());
    total = CheckedAddByteSize(total, PinnedByteSize(cell_metas[cid]), "Vortex cells byte size");
  }
  const auto bytes = ToResourceBytes(total, "Vortex cells byte size");
  // Only async reads hold the shared reservation through the last use of the buffer.
  if (async_load_) {
    return {{bytes, 0}, {}, {bytes, 0}};
  }
  return {{bytes, 0}, {bytes, 0}, {0, 0}};
}

int64_t VortexTranslator::cells_storage_bytes(const std::vector<milvus::cachinglayer::cid_t>& cids) const {
  uint64_t total = 0;
  const auto& cell_metas = *cell_metas_;
  for (auto cid : cids) {
    CheckCellId(cid, cell_metas.size());
    total = CheckedAddByteSize(total, cell_metas[cid].storage_bytes, "Vortex cells storage byte size");
  }
  return ToResourceBytes(total, "Vortex cells storage byte size");
}

VortexTranslator::CellResults VortexTranslator::get_cells(milvus::OpContext* ctx,
                                                          const std::vector<milvus::cachinglayer::cid_t>& cids) {
  return folly::coro::blockingWait(LoadCells(ctx, cids));
}

folly::coro::Task<VortexTranslator::CellResults> VortexTranslator::LoadCells(
    const milvus::OpContext* ctx, const std::vector<milvus::cachinglayer::cid_t>& cids) const try {
  auto caller = co_await folly::coro::co_current_cancellation_token;
  if (ctx) {
    caller = folly::cancellation_token_merge(caller, ctx->cancellation_token);
  }
  // Only the cache translator boundary needs exceptions instead of Arrow statuses.
  const auto check_status = [&](const arrow::Status& status = arrow::Status::OK()) {
    const bool cancelled = caller.isCancellationRequested() || status.IsCancelled();
    if (cancelled || !status.ok()) {
      throw cancelled ? milvus::SegcoreError(milvus::ErrorCode::FollyCancel, "Vortex cell load cancelled")
                      : ToSegcoreError(status);
    }
  };
  check_status();
  size_t range_count = 0;
  for (const auto cid : cids) {
    CheckCellId(cid, cell_metas_->size());
    range_count += (*cell_metas_)[cid].flat_segment_ranges.size();
  }
  // Sync guards own the ranges immediately. Async guards take ownership only after all writes succeed.
  CellResults cells;
  cells.reserve(cids.size());
  std::vector<ByteRange> ranges;
  ranges.reserve(range_count);
  for (const auto cid : cids) {
    const auto& segments = (*cell_metas_)[cid].flat_segment_ranges;
    ranges.insert(ranges.end(), segments.begin(), segments.end());
    cells.emplace_back(cid, std::make_unique<VortexCellGuard>(cell_metas_, static_cast<uint64_t>(cid),
                                                              async_load_ ? nullptr : range_file_));
  }
  ranges = MergeByteRanges(std::move(ranges));
  check_status();
  if (!async_load_ || ranges.empty()) {
    for (const auto& range : ranges) {
      check_status(FillVortexRangeFile(input_file_, range_file_, range.offset, range.length));
    }
    co_return cells;
  }

  auto& admission = cache::LoadAdmissionController::GetInstance();
  // Preserve the caller's scheduling order when moving windows to the shared load pool.
  const auto* current = co_await folly::coro::co_current_executor;
  const auto priority =
      cache::ResolveLoadSchedulingPriority(current, admission.ResolvePriority(ctx, async_load_->priority));
  const auto sequence = ctx ? ctx->sequence_id : cache::GetLoadSequence(current);
  auto executor = cache::ResolveLoadExecutor({}, priority, sequence);
  folly::CancellationSource stop;
  const auto token = folly::cancellation_token_merge(caller, stop.getToken());
  std::once_flag first;
  std::exception_ptr failure;
  // Publish the cause before cancelling peers, whose admission waits may then fail.
  const auto record_failure = [&] {
    std::call_once(first, [&] { failure = std::current_exception(); });
    stop.requestCancellation();
  };
  // Appending windows keeps references stable. Each worker marks only its own slot.
  std::deque<ByteRange> attempted_writes;
  auto read_window = [&](int64_t offset, int64_t length, cache::LoadAdmissionLease lease,
                         ByteRange& attempted) -> folly::coro::Task<void> {
    // The lease must cover the remote buffer until the local write completes.
    (void)lease;
    try {
      if (token.isCancellationRequested()) {
        co_return;
      }
      const auto& io = input_file_->io_context();
      auto buffer = arrow::AllocateBuffer(length, io.pool());
      check_status(buffer.status());
      std::shared_ptr<arrow::Buffer> data = std::move(buffer).ValueOrDie();
      auto* out = data->mutable_data();
      auto [promise, future] = folly::coro::makePromiseContract<void>();
      // Arrow's default ReadAsync does not catch exceptions thrown on its I/O worker.
      auto blocking_read = [this, offset, length, out, token]() -> arrow::Result<int64_t> {
        try {
          ARROW_RETURN_IF_CANCELLED(token);
          return input_file_->ReadAt(offset, length, out);
        } catch (...) {
          return StatusFromException(std::current_exception());
        }
      };
      auto read = async_file_ ? async_file_->ReadAtAsyncInto(offset, length, out)
                              : arrow::DeferNotOk(arrow::io::internal::SubmitIO(io, std::move(blocking_read)));
      try {
        read.AddCallback(
            [completion = std::move(promise)](const arrow::Result<int64_t>&) mutable { completion.setValue(); });
        co_await folly::coro::co_withCancellation(folly::CancellationToken{}, std::move(future));
      } catch (...) {
        record_failure();
        // Callback registration can fail after submission. Keep the lease until the read drains.
        read.Wait();
        co_return;
      }
      const auto& result = read.result();
      check_status(result.status());
      if (*result != length) {
        check_status(arrow::Status::IOError("Short Vortex read at ", offset, ", expected ", length, ", got ", *result));
      }
      if (token.isCancellationRequested()) {
        co_return;
      }
      auto write = [&] {
        // A queued local write may outlive cancellation or a sibling's failure.
        if (token.isCancellationRequested()) {
          return;
        }
        // A failed WriteAt may already have modified part of this window.
        attempted = {static_cast<uint64_t>(offset), static_cast<uint64_t>(length)};
        check_status(range_file_->WriteAt(offset, data));
      };
      if (async_load_->use_local_io_pool) {
        co_await cache::RunLocalFileIOAsync(write, priority);
      } else {
        write();
      }
    } catch (...) {
      record_failure();
    }
  };

  folly::coro::AsyncScope scope;
  try {
    for (const auto& range : ranges) {
      if (range.offset > INT64_MAX || range.length > INT64_MAX - range.offset) {
        check_status(arrow::Status::Invalid("Vortex range exceeds Arrow IO limits"));
      }
      auto offset = static_cast<int64_t>(range.offset);
      const auto end = offset + static_cast<int64_t>(range.length);
      while (offset < end && !token.isCancellationRequested()) {
        const auto length = std::min(end - offset, async_load_->read_window_bytes);
        auto lease = co_await admission.AcquireAsync({static_cast<size_t>(length), 1}, priority, token, sequence);
        if (token.isCancellationRequested()) {
          break;
        }
        auto& attempted = attempted_writes.emplace_back();
        scope.add(
            folly::coro::co_withExecutor(executor.copy(), read_window(offset, length, std::move(lease), attempted)));
        offset += length;
      }
      if (token.isCancellationRequested()) {
        break;
      }
    }
  } catch (...) {
    record_failure();
  }
  // Never punch partially written ranges while another window can still fill them.
  co_await scope.joinAsync();
  if (failure || caller.isCancellationRequested()) {
    for (const auto& range : attempted_writes) {
      if (range.length != 0) {
        range_file_->Punch(range.offset, range.length);
      }
    }
  } else {
    for (auto& [_, guard] : cells) {
      guard->range_file_ = range_file_;
    }
  }
  // Match Raw: only caller cancellation takes precedence over the first window failure.
  check_status();
  if (failure) {
    std::rethrow_exception(failure);
  }
  co_return cells;
} catch (const std::bad_alloc& error) {
  // Preserve native OOM just like Arrow OOM before query operators wrap it.
  throw milvus::SegcoreError(milvus::ErrorCode::MemAllocateFailed, error.what());
}

}  // namespace milvus_storage::vortex
