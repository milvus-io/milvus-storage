// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <arrow/io/interfaces.h>
#include <memory>
#include <string_view>

#include "tracing/runtime.h"

namespace arrow::fs {
class FileSystem;
}

namespace milvus_storage::tracing {

template <typename T, typename F>
bool TryObserve(arrow::Future<T>& future, F&& complete) noexcept {
  try {
    future.AddCallback(std::forward<F>(complete));
    return true;
  } catch (...) {
    RecordFailure();
    return false;
  }
}

template <typename T>
arrow::Future<T> Observe(arrow::Future<T> future, const OperationTrace& trace) {
  if (trace.NeedsCompletion() &&
      !TryObserve(future, [trace](const arrow::Result<T>& result) { trace.Finish(result.status()); })) {
    trace.Abandon();
  }
  return future;
}

// Storage producers settle this ticket before publishing their business future.
// An opaque Arrow source instead settles it from an eager observer.
class ReadTrace {
  public:
  ReadTrace() = default;
  ReadTrace(std::string_view backend, int64_t position, int64_t requested) noexcept;
  ContextPtr context() const { return trace_.context(); }
  bool enabled() const { return trace_.NeedsCompletion(); }
  const OperationTrace& operation() const { return trace_; }
  void Finish(const arrow::Status& status, int64_t returned) const noexcept;
  void Finish(const arrow::Result<int64_t>& result) const noexcept;
  void Finish(const arrow::Result<std::shared_ptr<arrow::Buffer>>& result) const noexcept;
  template <typename T>
  arrow::Future<T> Observe(arrow::Future<T> future) const noexcept {
    if (enabled() &&
        !TryObserve(future, [trace = *this](const arrow::Result<T>& result) noexcept { trace.Finish(result); })) {
      trace_.Abandon();
    }
    return future;
  }

  private:
  OperationTrace trace_;
  int64_t requested_ = 0;
};

// The caller installs mandatory completion on the pending future before
// submitting. A submission that throws has not borrowed the destination.
class ReadIntoProducer {
  public:
  virtual ~ReadIntoProducer() = default;
  virtual bool CanSubmitRead() const { return true; }
  virtual void SubmitReadInto(int64_t position,
                              int64_t nbytes,
                              uint8_t* out,
                              bool exact,
                              arrow::Future<int64_t> completion,
                              ReadTrace trace = {}) = 0;
};

inline ReadIntoProducer* GetReadIntoProducer(arrow::io::RandomAccessFile* file) {
  auto* producer = dynamic_cast<ReadIntoProducer*>(file);
  return producer && producer->CanSubmitRead() ? producer : nullptr;
}

class ObservedReadProducer : public ReadIntoProducer {
  public:
  virtual arrow::Future<int64_t> ReadIntoObserved(
      int64_t position, int64_t nbytes, uint8_t* out, bool exact, ReadTrace trace) {
    auto completion = arrow::Future<int64_t>::Make();
    SubmitReadInto(position, nbytes, out, exact, completion, std::move(trace));
    return completion;
  }
  virtual arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsyncObserved(const arrow::io::IOContext& context,
                                                                          int64_t position,
                                                                          int64_t nbytes,
                                                                          ReadTrace trace) = 0;
};

// The wrapper stores the backend name only, never a request context or path.
std::shared_ptr<arrow::io::RandomAccessFile> WrapFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                                      std::string_view backend) noexcept;
std::shared_ptr<arrow::io::RandomAccessFile> WrapFile(std::shared_ptr<arrow::io::RandomAccessFile> file,
                                                      const arrow::fs::FileSystem& fs) noexcept;
}  // namespace milvus_storage::tracing
