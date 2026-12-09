// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "milvus-storage/tracing.h"

#include <chrono>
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
ContextPtr BackgroundContext(const ContextPtr& context) noexcept;
bool HasContext() noexcept;
bool InHooklessContext() noexcept;
void StartCurrent() noexcept;
using TraceTime = std::chrono::steady_clock::time_point;

class ContextScope {
  public:
  explicit ContextScope(ContextPtr context, bool hookless = false) noexcept;
  ~ContextScope();
  ContextScope(const ContextScope&) = delete;
  ContextScope& operator=(const ContextScope&) = delete;

  private:
  friend ContextPtr Capture() noexcept;
  friend bool InHooklessContext() noexcept;
  static ContextScope* CurrentOverride() noexcept;
  void AttachHookless(ContextPtr context) noexcept;

  std::shared_ptr<folly::RequestContext> previous_request_;
  ContextPtr override_context_;
  ContextScope* next_override_ = nullptr;
  const void* fiber_ = nullptr;
  bool hookless_ = false;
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

class OperationTrace {
  public:
  OperationTrace() = default;
  OperationTrace(const char* name, bool lazy = false, bool io = false, SpanAttributes attributes = {}) noexcept;
  static OperationTrace Native(const char* name, bool io = false, SpanAttributes attributes = {}) noexcept;

  ContextPtr context() const { return context_; }
  bool NeedsCompletion() const { return owns_state_; }
  void Start() const noexcept;
  void Finish(const arrow::Status& status) const noexcept;
  void FinishRead(const arrow::Status& status, int64_t returned, bool short_read) const noexcept;
  void FinishRead(arrow::StatusCode code,
                  const arrow::StatusDetail* detail,
                  int64_t returned,
                  bool short_read) const noexcept;
  void FinishException() const noexcept;
  void Abandon() const noexcept;
  opentelemetry::trace::SpanContext span_context() const noexcept;

  private:
  struct Producer;
  OperationTrace(const char* name, bool lazy, bool io, SpanAttributes attributes, bool native) noexcept;
  ContextPtr context_;
  std::shared_ptr<Producer> producer_;
  bool owns_state_ = false;
};

// Use a captured caller context after the cache has published its result.
void AnnotateCache(const ContextPtr& context, bool hit, const char* role) noexcept;
bool WaitForNativeTracingForTest();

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

// Arrow 17 inspects operator()'s concrete argument types. Preserve them for
// ordinary lambdas; only genuinely generic callables need the variadic wrapper.
template <typename F, size_t... I>
auto BindTyped(F&& fn, std::index_sequence<I...>) {
  return [context = Capture(), hookless = InHooklessContext(), fn = std::forward<F>(fn)](
             arrow::internal::call_traits::argument_type<I, F>... args) mutable -> decltype(auto) {
    ContextScope scope(context, hookless);
    StartCurrent();
    return fn(std::forward<arrow::internal::call_traits::argument_type<I, F>>(args)...);
  };
}

template <typename F>
auto Bind(F&& fn) {
  if constexpr (requires { &std::decay_t<F>::operator(); }) {
    return BindTyped(std::forward<F>(fn),
                     std::make_index_sequence<arrow::internal::call_traits::argument_count<F>::value>{});
  } else {
    return [context = Capture(), hookless = InHooklessContext(), fn = std::forward<F>(fn)](
               auto&&... args) mutable -> std::invoke_result_t<std::decay_t<F>&, decltype(args)...> {
      ContextScope scope(context, hookless);
      StartCurrent();
      return fn(std::forward<decltype(args)>(args)...);
    };
  }
}

template <typename F>
auto Run(const char* name, F&& fn, bool io = false, const char* operation = nullptr, const char* format = nullptr)
    -> decltype(fn()) {
  if (!HasContext())
    return fn();
  OperationTrace trace(name, false, io, {.operation = operation, .format = format});
  ContextScope scope(trace.context());
  ExceptionObserver observer(trace);
  auto result = fn();
  trace.Finish(StatusOf(result));
  return result;
}

template <typename T>
void FinishFuture(const OperationTrace& trace, const folly::Try<T>& result) noexcept {
  if (result.hasException()) {
    trace.FinishException();
  } else {
    trace.Finish(StatusOf(result.value()));
  }
}

// Finish at a business result boundary. A pending future's own producer or
// continuation carries the trace to its result, without an extra observer.
template <typename F>
auto FinishOnReturn(const OperationTrace& trace, F&& fn) {
  ExceptionObserver observer(trace);
  auto result = fn();
  if (trace.NeedsCompletion()) {
    if constexpr (folly::isFutureOrSemiFuture<decltype(result)>::value) {
      if (result.isReady())
        FinishFuture(trace, result.result());
    } else {
      trace.Finish(StatusOf(result));
    }
  }
  return result;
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
    return Carrier(complete());
  };
}

// Track early results from the executor-bound start of a deferred operation.
template <typename F>
auto StartAsync(const OperationTrace& trace, F&& fn) {
  return [trace, fn = std::forward<F>(fn)](folly::Executor::KeepAlive<> executor, folly::Unit input) mutable {
    return FinishOnReturn(trace, [&] { return fn(std::move(executor), input); });
  };
}

template <typename F>
auto RunAsync(const char* name, F&& fn, const char* operation = nullptr, const char* format = nullptr) {
  OperationTrace trace(name, true, false, {.operation = operation, .format = format});
  ContextScope scope(trace.context());
  return FinishOnReturn(trace, [&] { return fn(trace); });
}

template <typename F>
auto RunNativeAsync(const char* name, F&& fn, const char* operation = nullptr, const char* format = nullptr)
    -> decltype(fn(std::declval<OperationTrace>())) {
  auto trace = OperationTrace::Native(name, false, {.operation = operation, .format = format});
  ContextScope scope(trace.context());
  ExceptionObserver observer(trace);
  auto future = fn(trace);
  if (trace.NeedsCompletion() && future.isReady())
    FinishFuture(trace, future.result());
  return future;
}

bool CanObserve() noexcept;

template <typename T, typename F>
bool TryObserve(arrow::Future<T>& future, F&& complete) noexcept {
  if (CanObserve()) {
    try {
      future.AddCallback(std::forward<F>(complete));
      return true;
    } catch (...) {
      RecordFailure();
    }
  }
  return false;
}

template <typename T>
arrow::Future<T> Observe(arrow::Future<T> future, const OperationTrace& trace) {
  if (trace.NeedsCompletion() &&
      !TryObserve(future, [trace](const arrow::Result<T>& result) { trace.Finish(result.status()); })) {
    trace.Abandon();
  }
  return future;
}

}  // namespace milvus_storage::tracing
