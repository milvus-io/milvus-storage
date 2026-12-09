// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/filesystem.h"
#include <arrow/buffer.h>
#include <arrow/filesystem/filesystem.h>
#include <limits>
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"

namespace milvus_storage::tracing {
int64_t Bytes(int64_t value) { return value; }
int64_t Bytes(const std::shared_ptr<arrow::Buffer>& buffer) { return buffer ? buffer->size() : 0; }

ReadTrace::ReadTrace(const char* backend, int64_t position, int64_t requested) noexcept
    : trace_(OperationTrace::Native("storage.fs.read", true)), requested_(requested) {
  if (trace_.IsEnabled()) {
    trace_.BeginReadObservation();
    try {
      settled_ = std::make_shared<std::atomic_flag>();
    } catch (const std::exception& error) {
      RecordFailure(TraceFailure::Complete, &error);
      trace_.EndReadObservation(requested_, 0, false);
    }
  }
  trace_.Attribute("storage.backend", backend);
  trace_.Attribute("storage.offset", position);
  trace_.Attribute("storage.requested_bytes", requested);
}

void ReadTrace::Finish(const arrow::Status& status, int64_t returned) const noexcept {
  if (!Settle())
    return;
  trace_.EndReadObservation(requested_, returned);
  if (status.ok()) {
    trace_.Attribute("storage.returned_bytes", returned);
    trace_.Attribute("storage.short_read", static_cast<int64_t>(returned < requested_));
  }
  trace_.Finish(status);
}
void ReadTrace::Finish(const arrow::Result<int64_t>& result) const noexcept {
  Finish(result.status(), result.ok() ? *result : 0);
}
void ReadTrace::Finish(const arrow::Result<std::shared_ptr<arrow::Buffer>>& result) const noexcept {
  Finish(result.status(), result.ok() ? Bytes(*result) : 0);
}
bool ReadTrace::Settle() const noexcept {
  return settled_ && !settled_->test_and_set(std::memory_order_relaxed);
}
void ReadTrace::Miss() const noexcept {
  if (Settle())
    trace_.EndReadObservation(requested_, 0, false);
}
void ReadTrace::Exception() const noexcept {
  Miss();
  trace_.FinishException();
}

namespace {
template <typename Interface>
class TracedFile : public Interface {
  public:
  TracedFile(std::shared_ptr<arrow::io::RandomAccessFile> file, std::string backend)
      : file_(std::move(file)), backend_(std::move(backend)), producer_(dynamic_cast<ObservedReadProducer*>(file_.get())) {}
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
    if (producer_ && HasContext()) {
      return SubmitObserved(position, nbytes, [&](ReadTrace trace) {
        return producer_->ReadAsyncObserved(context, position, nbytes, std::move(trace));
      });
    }
    return ReadFuture(position, nbytes, [&] { return file_->ReadAsync(context, position, nbytes); });
  }
  std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> ReadManyAsync(
      const arrow::io::IOContext& context, const std::vector<arrow::io::ReadRange>& ranges) override {
    if (!HasContext())
      return file_->ReadManyAsync(context, ranges);
    if (producer_) {
      // Storage producers submit these ranges independently.
      std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> futures;
      futures.reserve(ranges.size());
      for (const auto& range : ranges)
        futures.push_back(ReadAsync(context, range.offset, range.length));
      return futures;
    }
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
    using ReadResult = arrow::Result<std::shared_ptr<arrow::Buffer>>;
    struct Completion {
      std::mutex mutex;
      size_t remaining = 0;
      int64_t bytes = 0;
      arrow::StatusCode code = arrow::StatusCode::OK;
      std::shared_ptr<arrow::StatusDetail> detail;
      bool missed = false;

      void Settle(const ReadResult* result, const OperationTrace& trace, int64_t requested) noexcept {
        {
          std::lock_guard lock(mutex);
          if (!result) {
            missed = true;
          } else if (!result->ok()) {
            code = result->status().code();
            detail = result->status().detail();
          } else {
            bytes += std::min(Bytes(**result), std::numeric_limits<int64_t>::max() - bytes);
          }
          if (--remaining != 0)
            return;
        }
        trace.EndReadObservation(requested, bytes, !missed);
        if (missed)
          return;
        trace.Attribute("storage.returned_bytes", bytes);
        trace.FinishCode(code, detail);
      }
    };
    trace.BeginReadObservation();
    std::shared_ptr<Completion> completion;
    try {
      completion = std::make_shared<Completion>();
    } catch (const std::exception& error) {
      RecordFailure(TraceFailure::Complete, &error);
      trace.EndReadObservation(requested, 0, false);
      return file_->ReadManyAsync(context, ranges);
    }
    auto futures = [&] {
      try {
        return file_->ReadManyAsync(context, ranges);
      } catch (...) {
        trace.EndReadObservation(requested, 0, false);
        throw;
      }
    }();
    if (futures.empty()) {
      trace.EndReadObservation(requested, 0);
      trace.Finish(arrow::Status::OK());
      return futures;
    }
    completion->remaining = futures.size();
    for (auto& future : futures) {
      const auto observe = [completion, trace, requested](const ReadResult& result) noexcept {
        completion->Settle(&result, trace, requested);
      };
      if (!TryObserve(future, observe)) {
        completion->Settle(nullptr, trace, requested);
      }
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
    return SubmitObserved(position, nbytes, [&](ReadTrace trace) { return trace.Observe(fn()); });
  }
  template <typename F>
  auto SubmitObserved(int64_t position, int64_t nbytes, F&& fn) -> decltype(fn(ReadTrace{})) {
    ReadTrace trace(backend_.c_str(), position, nbytes);
    ContextScope scope(trace.context());
    try {
      return fn(trace);
    } catch (...) {
      trace.Exception();
      throw;
    }
  }
  void Attributes(const OperationTrace& trace, int64_t position, int64_t nbytes) {
    trace.Attribute("storage.backend", backend_.c_str());
    trace.Attribute("storage.offset", position);
    trace.Attribute("storage.requested_bytes", nbytes);
  }
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
  std::string backend_;
  ObservedReadProducer* producer_;
};

// Only expose this capability when the underlying file implements it. Never
// fall back to blocking I/O from a NonBlockingRandomAccessFile method.
template <typename Interface>
class TracedAsyncFile : public TracedFile<Interface>, public ReadIntoProducer {
  public:
  TracedAsyncFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                  std::string backend,
                  NonBlockingRandomAccessFile* async)
      : TracedFile<Interface>(std::move(file), std::move(backend)),
        async_(async),
        admission_(GetReadIntoProducer(this->file_.get())) {}
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    if (admission_)
      return ReadAdmitted(position, nbytes, out, false);
    return this->ReadFuture(position, nbytes, [&] { return async_->ReadAtAsyncInto(position, nbytes, out); });
  }
  bool CanSubmitRead() const override { return admission_ != nullptr; }
  void SubmitReadInto(int64_t position,
                      int64_t nbytes,
                      uint8_t* out,
                      bool exact,
                      arrow::Future<int64_t> completion,
                      ReadTrace trace) override {
    if (trace.enabled() || !HasContext())
      return admission_->SubmitReadInto(position, nbytes, out, exact, std::move(completion), std::move(trace));
    this->SubmitObserved(position, nbytes, [&](ReadTrace observed) {
      admission_->SubmitReadInto(position, nbytes, out, exact, std::move(completion), std::move(observed));
    });
  }
  arrow::Future<int64_t> GetSizeAsync() override {
    auto trace = OperationTrace::Native("storage.fs.head", true);
    ContextScope scope(trace.context());
    ExceptionObserver observer(trace);
    return Observe(async_->GetSizeAsync(), trace);
  }

  protected:
  arrow::Future<int64_t> ReadAdmitted(int64_t position, int64_t nbytes, uint8_t* out, bool exact) {
    auto completion = arrow::Future<int64_t>::Make();
    SubmitReadInto(position, nbytes, out, exact, completion, {});
    return completion;
  }
  NonBlockingRandomAccessFile* async_;
  ReadIntoProducer* admission_;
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
    if (admission_)
      return ReadAdmitted(position, nbytes, out, true);
    return ReadFuture(position, nbytes, [&] { return TalonFile().ReadExactAtAsync(position, nbytes, out); });
  }

  private:
  talon::internal::TalonInputFile& TalonFile() { return *static_cast<talon::internal::TalonInputFile*>(async_); }
};
}  // namespace
std::shared_ptr<arrow::io::RandomAccessFile> WrapFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                                      std::string_view backend) noexcept {
  try {
    FIU_DO_ON(FIUKEY_TRACING_WRAP_FILE_FAIL, { throw std::bad_alloc(); });
    if (dynamic_cast<TracedOrdinaryFile*>(file.get()) || dynamic_cast<TracedNativeFile*>(file.get()) ||
        dynamic_cast<TracedTalonFile*>(file.get()))
      return file;
    if (auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file.get()))
      return std::make_shared<TracedTalonFile>(file, std::string(backend), talon_file);
    if (auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get()))
      return std::make_shared<TracedNativeFile>(file, std::string(backend), async_file);
    return std::make_shared<TracedOrdinaryFile>(file, std::string(backend));
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Create, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Create);
  }
  return file;
}

std::shared_ptr<arrow::io::RandomAccessFile> WrapFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                                      const arrow::fs::FileSystem& fs) noexcept {
  try {
    return WrapFile(file, fs.type_name());
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Create, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Create);
  }
  return WrapFile(std::move(file), "unknown");
}
}  // namespace milvus_storage::tracing
