// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/filesystem.h"
#include <arrow/buffer.h>
#include <limits>
#include "tracing/runtime.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"

namespace milvus_storage::tracing {
namespace {
int64_t Bytes(int64_t value) { return value; }
int64_t Bytes(const std::shared_ptr<arrow::Buffer>& buffer) { return buffer ? buffer->size() : 0; }

template <typename Interface>
class TracedFile : public Interface {
  public:
  TracedFile(std::shared_ptr<arrow::io::RandomAccessFile> file, std::string backend)
      : file_(std::move(file)), backend_(std::move(backend)) {}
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
    return Run("storage.fs.metadata", [&] { return file_->ReadMetadata(); }, true);
  }
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext& context) override {
    auto trace = OperationTrace::Native("storage.fs.metadata", true);
    ContextScope scope(trace.context());
    ExceptionObserver observer(trace);
    return Observe(file_->ReadMetadataAsync(context), trace);
  }
  arrow::Result<int64_t> GetSize() override {
    return Run("storage.fs.head", [&] { return file_->GetSize(); }, true);
  }
  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    return ReadSync(-1, nbytes, [&] { return file_->Read(nbytes, out); });
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    return ReadSync(-1, nbytes, [&] { return file_->Read(nbytes); });
  }
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    return ReadSync(position, nbytes, [&] { return file_->ReadAt(position, nbytes, out); });
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    return ReadSync(position, nbytes, [&] { return file_->ReadAt(position, nbytes); });
  }
  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    return ReadFuture(position, nbytes, [&] { return file_->ReadAsync(context, position, nbytes); });
  }
  std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> ReadManyAsync(
      const arrow::io::IOContext& context, const std::vector<arrow::io::ReadRange>& ranges) override {
    if (!HasContext())
      return file_->ReadManyAsync(context, ranges);
    auto trace = OperationTrace::Native("storage.fs.read", true);
    ContextScope scope(trace.context());
    ExceptionObserver observer(trace);
    if (!trace.IsEnabled())
      return file_->ReadManyAsync(context, ranges);
    trace.Attribute("storage.backend", backend_.c_str());
    trace.Attribute("storage.range_count", static_cast<int64_t>(ranges.size()));
    int64_t requested = 0;
    for (const auto& range : ranges) {
      auto length = std::max<int64_t>(0, range.length);
      requested += std::min(length, std::numeric_limits<int64_t>::max() - requested);
    }
    trace.Attribute("storage.requested_bytes", requested);
    struct Completion {
      explicit Completion(size_t count, OperationTrace trace) : remaining(count), trace(std::move(trace)) {}
      std::mutex mutex;
      size_t remaining;
      int64_t bytes = 0;
      arrow::StatusCode code = arrow::StatusCode::OK;
      std::shared_ptr<arrow::StatusDetail> detail;
      OperationTrace trace;
    };
    auto futures = file_->ReadManyAsync(context, ranges);
    if (futures.empty())
      trace.Finish(arrow::Status::OK());
    auto completion = std::make_shared<Completion>(futures.size(), trace);
    for (auto& future : futures) {
      future.AddCallback([completion, requested](const arrow::Result<std::shared_ptr<arrow::Buffer>>& result) {
        std::lock_guard<std::mutex> lock(completion->mutex);
        if (!result.ok()) {
          completion->code = result.status().code();
          completion->detail = result.status().detail();
        } else
          completion->bytes += std::min(Bytes(*result), std::numeric_limits<int64_t>::max() - completion->bytes);
        if (--completion->remaining == 0) {
          completion->trace.AccountRead(requested, completion->bytes);
          completion->trace.Attribute("storage.returned_bytes", completion->bytes);
          completion->trace.FinishCode(completion->code, completion->detail);
        }
      });
    }
    return futures;
  }

  protected:
  template <typename F>
  auto ReadSync(int64_t position, int64_t nbytes, F&& fn) -> decltype(fn()) {
    if (!HasContext())
      return fn();
    return ReadSyncTraced(position, nbytes, std::forward<F>(fn));
  }
  // Keep the recording path out of the common forwarding path's stack frame.
  template <typename F>
  FOLLY_NOINLINE auto ReadSyncTraced(int64_t position, int64_t nbytes, F&& fn) -> decltype(fn()) {
    OperationTrace trace("storage.fs.read", false, true);
    ContextScope scope(trace.context());
    Attributes(trace, position, nbytes);
    ExceptionObserver observer(trace);
    auto result = fn();
    trace.AccountRead(nbytes, result.ok() ? Bytes(*result) : 0);
    if (result.ok())
      trace.Attribute("storage.returned_bytes", Bytes(*result));
    trace.Finish(result.status());
    return result;
  }
  template <typename F>
  auto ReadFuture(int64_t position, int64_t nbytes, F&& fn) -> decltype(fn()) {
    if (!HasContext())
      return fn();
    return ReadFutureTraced(position, nbytes, std::forward<F>(fn));
  }
  template <typename F>
  FOLLY_NOINLINE auto ReadFutureTraced(int64_t position, int64_t nbytes, F&& fn) -> decltype(fn()) {
    auto trace = OperationTrace::Native("storage.fs.read", true);
    ContextScope scope(trace.context());
    Attributes(trace, position, nbytes);
    ExceptionObserver observer(trace);
    auto future = fn();
    if (!trace.IsEnabled())
      return future;
    future.AddCallback([trace, nbytes](const arrow::Result<typename decltype(future)::ValueType>& result) {
      trace.AccountRead(nbytes, result.ok() ? Bytes(*result) : 0);
      if (result.ok()) {
        trace.Attribute("storage.returned_bytes", Bytes(*result));
        trace.Attribute("storage.short_read", static_cast<int64_t>(Bytes(*result) < nbytes));
      }
      trace.Finish(result.status());
    });
    return future;
  }
  void Attributes(const OperationTrace& trace, int64_t position, int64_t nbytes) {
    trace.Attribute("storage.backend", backend_.c_str());
    trace.Attribute("storage.offset", position);
    trace.Attribute("storage.requested_bytes", nbytes);
  }
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::string backend_;
};

// Only expose this capability when the underlying file implements it. Never
// fall back to blocking I/O from a NonBlockingRandomAccessFile method.
template <typename Interface>
class TracedAsyncFile : public TracedFile<Interface> {
  public:
  TracedAsyncFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                  std::string backend,
                  NonBlockingRandomAccessFile* async)
      : TracedFile<Interface>(std::move(file), std::move(backend)), async_(async) {}
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    return this->ReadFuture(position, nbytes, [&] { return async_->ReadAtAsyncInto(position, nbytes, out); });
  }
  arrow::Future<int64_t> GetSizeAsync() override {
    auto trace = OperationTrace::Native("storage.fs.head", true);
    ContextScope scope(trace.context());
    ExceptionObserver observer(trace);
    return Observe(async_->GetSizeAsync(), trace);
  }

  protected:
  NonBlockingRandomAccessFile* async_;
};

class AsyncFile : public arrow::io::RandomAccessFile, public NonBlockingRandomAccessFile {};
using TracedNativeFile = TracedAsyncFile<AsyncFile>;
using TracedOrdinaryFile = TracedFile<arrow::io::RandomAccessFile>;

class TracedTalonFile final : public TracedAsyncFile<talon::internal::TalonInputFile> {
  public:
  using TracedAsyncFile::TracedAsyncFile;

  bool ControlTalon(bool enable) override { return TalonFile().ControlTalon(enable); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadExact(int64_t position, int64_t nbytes) override {
    return ReadSync(position, nbytes, [&] { return TalonFile().ReadExact(position, nbytes); });
  }
  arrow::Future<int64_t> ReadExactAtAsync(int64_t position, int64_t nbytes, uint8_t* out) override {
    return ReadFuture(position, nbytes, [&] { return TalonFile().ReadExactAtAsync(position, nbytes, out); });
  }

  private:
  talon::internal::TalonInputFile& TalonFile() { return *static_cast<talon::internal::TalonInputFile*>(async_); }
};
}  // namespace
std::shared_ptr<arrow::io::RandomAccessFile> WrapFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                                      std::string backend) {
  if (dynamic_cast<TracedOrdinaryFile*>(file.get()) || dynamic_cast<TracedNativeFile*>(file.get()) ||
      dynamic_cast<TracedTalonFile*>(file.get()))
    return file;
  if (auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file.get()))
    return std::make_shared<TracedTalonFile>(std::move(file), std::move(backend), talon_file);
  if (auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get()))
    return std::make_shared<TracedNativeFile>(std::move(file), std::move(backend), async_file);
  return std::make_shared<TracedOrdinaryFile>(std::move(file), std::move(backend));
}
}  // namespace milvus_storage::tracing
