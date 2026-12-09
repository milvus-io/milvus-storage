// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "milvus-storage/tracing.h"

#include <exception>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <arrow/status.h>
#include <arrow/util/future.h>
#include <folly/futures/Future.h>
#include <folly/io/async/Request.h>

namespace milvus_storage::tracing {

void RecordFailure() noexcept;
struct Context;
using ContextPtr = std::shared_ptr<const Context>;
ContextPtr Capture() noexcept;
inline bool HasContext() noexcept { return static_cast<bool>(Capture()); }

class ContextScope {
  public:
  explicit ContextScope(ContextPtr context) noexcept;
  ~ContextScope();
  ContextScope(const ContextScope&) = delete;
  ContextScope& operator=(const ContextScope&) = delete;

  private:
  std::shared_ptr<folly::RequestContext> previous_;
  bool installed_ = false;
};

struct SpanAttributes {
  const char* operation = nullptr;
  const char* format = nullptr;
  std::string_view backend;
  std::optional<int64_t> offset;
  std::optional<int64_t> requested;
  std::optional<int64_t> ranges;
};

struct SpanState;
class OperationTrace {
  public:
  OperationTrace() = default;
  OperationTrace(const char* name, bool io = false, SpanAttributes attributes = {}) noexcept;

  ContextPtr context() const { return context_; }
  bool NeedsCompletion() const { return static_cast<bool>(state_); }
  void Finish(const arrow::Status& status) const noexcept;
  void FinishRead(const arrow::Status& status, int64_t returned, bool short_read) const noexcept;
  void FinishRead(arrow::StatusCode code,
                  const arrow::StatusDetail* detail,
                  int64_t returned,
                  bool short_read) const noexcept;
  void FinishException() const noexcept;
  void Abandon() const noexcept;

  private:
  ContextPtr context_;
  std::shared_ptr<SpanState> state_;
};

void AnnotateCache(const ContextPtr& context, const char* role) noexcept;

class ExceptionObserver {
  public:
  explicit ExceptionObserver(const OperationTrace& trace) : trace_(trace), exceptions_(std::uncaught_exceptions()) {}
  ~ExceptionObserver() {
    if (std::uncaught_exceptions() > exceptions_)
      trace_.FinishException();
  }

  private:
  const OperationTrace& trace_;
  int exceptions_;
};

inline const arrow::Status& StatusOf(const arrow::Status& status) { return status; }
template <typename T>
const arrow::Status& StatusOf(const arrow::Result<T>& result) {
  return result.status();
}

// Preserve the concrete argument types Arrow 17 uses to select continuations.
template <typename F, size_t... I>
auto Bind(F&& fn, std::index_sequence<I...>) {
  return [context = Capture(), fn = std::forward<F>(fn)](
             arrow::internal::call_traits::argument_type<I, F>... args) mutable -> decltype(auto) {
    ContextScope scope(context);
    return fn(std::forward<arrow::internal::call_traits::argument_type<I, F>>(args)...);
  };
}

template <typename F>
auto Bind(F&& fn) {
  return Bind(std::forward<F>(fn), std::make_index_sequence<arrow::internal::call_traits::argument_count<F>::value>{});
}

// Finish at a business result boundary. A pending future's own producer or
// continuation carries the trace to its result, without an extra observer.
template <typename F>
auto FinishOnReturn(const OperationTrace& trace, F&& fn) {
  ExceptionObserver observer(trace);
  auto result = fn();
  if (trace.NeedsCompletion()) {
    if constexpr (folly::isFutureOrSemiFuture<decltype(result)>::value) {
      if (result.isReady()) {
        if (result.result().hasException())
          trace.FinishException();
        else
          trace.Finish(StatusOf(result.result().value()));
      }
    } else {
      trace.Finish(StatusOf(result));
    }
  }
  return result;
}

template <typename F>
auto Run(const char* name, F&& fn, bool io = false, const char* operation = nullptr, const char* format = nullptr)
    -> decltype(fn()) {
  OperationTrace trace(name, io, {.operation = operation, .format = format});
  ContextScope scope(trace.context());
  return FinishOnReturn(trace, std::forward<F>(fn));
}

// Wrap an existing Folly continuation so it sees both incoming failures and
// the result of its own business logic.
template <typename F>
auto CompleteAsync(const OperationTrace& trace, F&& fn) {
  return [trace, fn = std::forward<F>(fn)](auto&& input) mutable {
    auto complete = [&] { return FinishOnReturn(trace, [&] { return fn(std::move(input).value()); }); };
    using Result = decltype(complete());
    using Carrier = std::conditional_t<folly::isFutureOrSemiFuture<Result>::value, Result, folly::Try<Result>>;
    if (input.hasException()) {
      trace.FinishException();
      return Carrier(std::move(input).exception());
    }
    ContextScope scope(trace.context());
    return Carrier(complete());
  };
}

template <typename F>
auto RunAsync(const char* name, F&& fn, const char* operation = nullptr, const char* format = nullptr) {
  OperationTrace trace(name, false, {.operation = operation, .format = format});
  ContextScope scope(trace.context());
  return FinishOnReturn(trace, [&] { return fn(trace); });
}

}  // namespace milvus_storage::tracing
