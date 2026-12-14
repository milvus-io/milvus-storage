// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/filesystem.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>

#include <arrow/buffer.h>
#include <arrow/util/thread_pool.h>

#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "tracing/runtime.h"

namespace milvus_storage::tracing {
namespace {
using File = std::shared_ptr<arrow::io::RandomAccessFile>;
using Buffer = std::shared_ptr<arrow::Buffer>;
using Clock = std::chrono::steady_clock;

int64_t Bytes(int64_t value) { return value; }
int64_t Bytes(const Buffer& buffer) { return buffer ? buffer->size() : 0; }

arrow::internal::Executor* CompletionExecutor(const arrow::io::IOContext& io) noexcept {
#ifdef ARROW_ENABLE_THREADING
  try {
    // IOContext only borrows its executor. The global pools have known lifetime
    // and queue work even when the producer is already running on the pool.
    auto* default_io = arrow::io::default_io_context().executor();
    return io.executor() == default_io ? default_io : arrow::internal::GetCpuThreadPool();
  } catch (...) {
    RecordFailure();
  }
#endif
  return nullptr;
}

void Complete(const OperationTrace& trace,
              arrow::internal::Executor* executor,
              Clock::time_point end_time,
              arrow::StatusCode code,
              const std::shared_ptr<arrow::StatusDetail>& detail,
              std::optional<int64_t> returned = {},
              bool short_read = false) noexcept {
  const auto finish = [trace, end_time, code, detail, returned, short_read]() noexcept {
    trace.Finish(code, detail.get(), returned, short_read, end_time);
  };
  if (executor) {
    try {
      // Spawn takes ownership even on rejection. Keep a callable for fallback.
      if (executor->Spawn(finish).ok())
        return;
    } catch (...) {
    }
    RecordFailure();
  }
  finish();
}

template <typename T, typename F>
bool TryObserve(const arrow::Future<T>& future, F&& complete) noexcept {
  try {
    future.AddCallback(std::forward<F>(complete));
    return true;
  } catch (...) {
    RecordFailure();
    return false;
  }
}

template <typename F>
auto Observe(const char* name, std::string_view backend, const arrow::io::IOContext& io, F&& submit) {
  OperationTrace trace(name, true, {.backend = backend});
  ContextScope scope(trace.context());
  SCOPE_FAIL { trace.FinishException(); };
  auto future = submit();
  using T = typename decltype(future)::ValueType;
  if (trace.NeedsCompletion()) {
    auto* executor = future.is_finished() ? nullptr : CompletionExecutor(io);
    if (!TryObserve(future, [trace, executor](const arrow::Result<T>& result) noexcept {
          const auto end_time = Clock::now();
          Complete(trace, executor, end_time, result.status().code(), result.status().detail());
        })) {
      trace.Abandon();
    }
  }
  return future;
}

class TracedFile : public arrow::io::RandomAccessFile {
  public:
  TracedFile(File file, std::string_view backend) : file_(std::move(file)), backend_(backend) {
    set_mode(file_->mode());
  }
  arrow::Status Close() override { return file_->Close(); }
  arrow::Future<> CloseAsync() override { return file_->CloseAsync(); }
  arrow::Status Abort() override { return file_->Abort(); }
  bool closed() const override { return file_->closed(); }
  arrow::Result<int64_t> Tell() const override { return file_->Tell(); }
  arrow::Status Seek(int64_t position) override { return file_->Seek(position); }
  bool supports_zero_copy() const override { return file_->supports_zero_copy(); }
  const arrow::io::IOContext& io_context() const override { return file_->io_context(); }
  arrow::Result<std::string_view> Peek(int64_t nbytes) override { return file_->Peek(nbytes); }
  arrow::Status WillNeed(const std::vector<arrow::io::ReadRange>& ranges) override { return file_->WillNeed(ranges); }
  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadata() override {
    return Run("storage.fs.metadata", [&] { return file_->ReadMetadata(); }, true, {.backend = backend_});
  }
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext& context) override {
    return Observe("storage.fs.metadata", backend_, context, [&] { return file_->ReadMetadataAsync(context); });
  }
  arrow::Result<int64_t> GetSize() override {
    return Run("storage.fs.head", [&] { return file_->GetSize(); }, true, {.backend = backend_});
  }
  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    return ReadSync(std::nullopt, nbytes, [&] { return file_->Read(nbytes, out); });
  }
  arrow::Result<Buffer> Read(int64_t nbytes) override {
    return ReadSync(std::nullopt, nbytes, [&] { return file_->Read(nbytes); });
  }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    return ReadSync(position, nbytes, [&] { return file_->ReadAt(position, nbytes, out); });
  }
  arrow::Result<Buffer> ReadAt(int64_t position, int64_t nbytes) override {
    return ReadSync(position, nbytes, [&] { return file_->ReadAt(position, nbytes); });
  }
  arrow::Future<Buffer> ReadAsync(const arrow::io::IOContext& context, int64_t position, int64_t nbytes) override {
    return ReadFuture(position, nbytes, context, [&] { return file_->ReadAsync(context, position, nbytes); });
  }
  std::vector<arrow::Future<Buffer>> ReadManyAsync(const arrow::io::IOContext& context,
                                                   const std::vector<arrow::io::ReadRange>& ranges) override {
    int64_t requested = 0;
    for (const auto& range : ranges) {
      requested += std::min(std::max<int64_t>(0, range.length), std::numeric_limits<int64_t>::max() - requested);
    }
    OperationTrace trace("storage.fs.read", true,
                         {.backend = backend_, .requested = requested, .ranges = static_cast<int64_t>(ranges.size())});
    ContextScope scope(trace.context());
    SCOPE_FAIL { trace.FinishException(); };
    auto futures = file_->ReadManyAsync(context, ranges);
    if (!trace.NeedsCompletion())
      return futures;
    if (futures.empty()) {
      trace.FinishRead(arrow::Status::OK(), 0, requested != 0);
      return futures;
    }

    struct Completion {
      std::mutex mutex;
      size_t remaining = 0;
      int64_t bytes = 0;
      arrow::StatusCode code = arrow::StatusCode::OK;
      std::shared_ptr<arrow::StatusDetail> detail;
      Clock::time_point end_time = Clock::time_point::min();

      void Settle(const arrow::Result<Buffer>& result,
                  const OperationTrace& trace,
                  arrow::internal::Executor* executor,
                  int64_t requested) noexcept {
        const auto observed_time = Clock::now();
        {
          std::lock_guard lock(mutex);
          // Callbacks may take the lock in a different order from their arrival.
          end_time = std::max(end_time, observed_time);
          if (!result.ok()) {
            code = result.status().code();
            detail = result.status().detail();
          } else {
            bytes += std::min(Bytes(*result), std::numeric_limits<int64_t>::max() - bytes);
          }
          if (--remaining != 0)
            return;
        }
        Complete(trace, executor, end_time, code, detail, bytes, bytes < requested);
      }
    };
    try {
      auto completion = std::make_shared<Completion>();
      completion->remaining = futures.size();
      const bool pending = std::any_of(futures.begin(), futures.end(), [](const auto& f) { return !f.is_finished(); });
      auto* executor = pending ? CompletionExecutor(context) : nullptr;
      for (const auto& future : futures) {
        if (!TryObserve(future, [completion, trace, executor, requested](const arrow::Result<Buffer>& result) noexcept {
              completion->Settle(result, trace, executor, requested);
            })) {
          trace.Abandon();
          break;
        }
      }
    } catch (...) {
      RecordFailure();
      trace.Abandon();
    }
    return futures;
  }

  protected:
  template <typename F>
  auto ReadSync(std::optional<int64_t> position, int64_t nbytes, F&& fn) -> decltype(fn()) {
    OperationTrace trace("storage.fs.read", true, {.backend = backend_, .offset = position, .requested = nbytes});
    ContextScope scope(trace.context());
    SCOPE_FAIL { trace.FinishException(); };
    auto result = fn();
    FinishRead(trace, result, nbytes);
    return result;
  }

  template <typename F>
  auto ReadFuture(int64_t position, int64_t nbytes, const arrow::io::IOContext& io, F&& submit) -> decltype(submit()) {
    OperationTrace trace("storage.fs.read", true, {.backend = backend_, .offset = position, .requested = nbytes});
    ContextScope scope(trace.context());
    SCOPE_FAIL { trace.FinishException(); };
    auto future = submit();
    using T = typename decltype(future)::ValueType;
    if (trace.NeedsCompletion()) {
      auto* executor = future.is_finished() ? nullptr : CompletionExecutor(io);
      if (!TryObserve(future, [trace, executor, nbytes](const arrow::Result<T>& result) noexcept {
            const auto end_time = Clock::now();
            const auto bytes = result.ok() ? Bytes(*result) : 0;
            Complete(trace, executor, end_time, result.status().code(), result.status().detail(), bytes,
                     bytes < nbytes);
          })) {
        trace.Abandon();
      }
    }
    return future;
  }

  const File file_;
  const std::string backend_;

  private:
  template <typename T>
  static void FinishRead(const OperationTrace& trace, const arrow::Result<T>& result, int64_t requested) noexcept {
    const auto bytes = result.ok() ? Bytes(*result) : 0;
    trace.FinishRead(result.status(), bytes, bytes < requested);
  }
};

class TracedAsyncFile final : public TracedFile, public NonBlockingRandomAccessFile {
  public:
  TracedAsyncFile(File file, std::string_view backend, NonBlockingRandomAccessFile& async)
      : TracedFile(std::move(file), backend), async_(async) {}
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    return ReadFuture(position, nbytes, io_context(), [&] { return async_.ReadAtAsyncInto(position, nbytes, out); });
  }
  arrow::Future<int64_t> GetSizeAsync() override {
    return Observe("storage.fs.head", backend_, io_context(), [&] { return async_.GetSizeAsync(); });
  }

  private:
  NonBlockingRandomAccessFile& async_;
};

File WrapFile(File file, std::string_view backend) noexcept {
  // ControlTalonForFile relies on the identity of Talon's concrete final file.
  if (!file || dynamic_cast<TracedFile*>(file.get()) || dynamic_cast<talon::internal::TalonInputFile*>(file.get()))
    return file;
  try {
    if (auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get()))
      return std::make_shared<TracedAsyncFile>(file, backend, *async);
    return std::make_shared<TracedFile>(file, backend);
  } catch (...) {
    RecordFailure();
    return file;
  }
}

class TracedFileSystem final : public FileSystemProxy {
  public:
  explicit TracedFileSystem(const FileSystemProxy& filesystem)
      : FileSystemProxy(filesystem.base_path(), filesystem.base_fs()), backend_(filesystem.type_name()) {}

  arrow::Result<File> OpenInputFile(const std::string& path) override {
    return Open([&] { return FileSystemProxy::OpenInputFile(path); });
  }
  arrow::Result<File> OpenInputFile(const arrow::fs::FileInfo& info) override {
    return Open([&] { return FileSystemProxy::OpenInputFile(info); });
  }
  arrow::Future<File> OpenInputFileAsync(const std::string& path) override {
    return OpenAsync([&] { return FileSystemProxy::OpenInputFileAsync(path); });
  }
  arrow::Future<File> OpenInputFileAsync(const arrow::fs::FileInfo& info) override {
    return OpenAsync([&] { return FileSystemProxy::OpenInputFileAsync(info); });
  }
  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& path) override {
    return Run("storage.fs.head", [&] { return FileSystemProxy::GetFileInfo(path); }, true, {.backend = backend_});
  }
  arrow::Result<arrow::fs::FileInfoVector> GetFileInfo(const arrow::fs::FileSelector& selector) override {
    return Run("storage.fs.list", [&] { return FileSystemProxy::GetFileInfo(selector); }, true, {.backend = backend_});
  }
  arrow::Future<arrow::fs::FileInfoVector> GetFileInfoAsync(const std::vector<std::string>& paths) override {
    return Observe("storage.fs.head", backend_, io_context(), [&] { return FileSystemProxy::GetFileInfoAsync(paths); });
  }

  private:
  template <typename F>
  arrow::Result<File> Open(F&& open) {
    auto result = Run("storage.fs.open", std::forward<F>(open), true, {.backend = backend_});
    if (result.ok())
      return WrapFile(std::move(result).ValueOrDie(), backend_);
    return result;
  }

  template <typename F>
  arrow::Future<File> OpenAsync(F&& open) {
    OperationTrace trace("storage.fs.open", true, {.backend = backend_});
    ContextScope scope(trace.context());
    SCOPE_FAIL { trace.FinishException(); };
    auto future = open();
    try {
      return future.Then(
          [backend = backend_, trace](const File& file) {
            trace.Finish(arrow::Status::OK());
            return WrapFile(file, backend);
          },
          [trace](const arrow::Status& status) {
            trace.Finish(status);
            return arrow::Result<File>(status);
          });
    } catch (...) {
      RecordFailure();
      trace.Abandon();
      return future;
    }
  }

  const std::string backend_;
};
}  // namespace

std::shared_ptr<FileSystemProxy> WrapFileSystem(std::shared_ptr<FileSystemProxy> filesystem) noexcept {
  if (!ShouldWrapFileSystem())
    return filesystem;
  try {
    return std::make_shared<TracedFileSystem>(*filesystem);
  } catch (...) {
    RecordFailure();
    return filesystem;
  }
}
}  // namespace milvus_storage::tracing
