// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/runtime.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>

#include <opentelemetry/trace/trace_state.h>
#include <opentelemetry/trace/tracer.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"

namespace milvus_storage::tracing {
namespace ot = opentelemetry::trace;
namespace {

struct Configuration {
  opentelemetry::nostd::shared_ptr<ot::Tracer> tracer;
};

std::shared_ptr<const Configuration> configuration;
std::mutex configuration_mutex;
constexpr uint32_t kProviderConfigured = 1u << 0;
constexpr uint32_t kIoSpansEnabled = 1u << 1;
static_assert(std::atomic<uint32_t>::is_always_lock_free);
std::atomic<uint32_t> configuration_flags{kIoSpansEnabled};
std::atomic<uint64_t> failures{0};
const folly::RequestToken storage_key("milvus-storage.tracing.v1");

struct Data final : folly::RequestData {
  explicit Data(ContextPtr context) : context(std::move(context)) {}
  bool hasCallback() override { return false; }
  const ContextPtr context;
};

ContextPtr ContextOf(const folly::RequestContext* request) {
  FIU_DO_ON(FIUKEY_TRACING_CONTEXT_LOOKUP_FAIL, std::rethrow_exception(std::make_exception_ptr(std::bad_alloc{})));
  const auto* data = request ? static_cast<const Data*>(request->getContextData(storage_key)) : nullptr;
  return data ? data->context : nullptr;
}

}  // namespace

struct SpanState {
  explicit SpanState(std::shared_ptr<const Configuration> config) : config(std::move(config)) {}
  ~SpanState() { Finish(arrow::StatusCode::OK, nullptr, {}, false, true); }

  void Finish(arrow::StatusCode code,
              const arrow::StatusDetail* detail,
              std::optional<int64_t> returned = {},
              bool short_read = false,
              bool unobserved = false,
              std::chrono::steady_clock::time_point end_time = {}) noexcept {
    // Keep the tracer alive through End() even for spans that borrow it.
    std::shared_ptr<const Configuration> retained;
    opentelemetry::nostd::shared_ptr<ot::Span> completed;
    {
      std::lock_guard lock(mutex);
      if (!span)
        return;
      completed = std::move(span);
      retained = std::move(config);
    }
    try {
      if (unobserved)
        completed->SetAttribute("storage.completion.unobserved", true);
      if (code != arrow::StatusCode::OK) {
        completed->SetStatus(ot::StatusCode::kError);
        if (auto* extended = dynamic_cast<const ExtendStatusDetail*>(detail)) {
          completed->SetAttribute("error.type", extended->CodeAsString());
          completed->SetAttribute("error.retryable", DefaultRetryableForExtendStatusCode(extended->code()));
        } else {
          completed->SetAttribute("error.type", arrow::Status::CodeAsString(code));
        }
      } else if (returned) {
        completed->SetAttribute("storage.returned_bytes", *returned);
        completed->SetAttribute("storage.short_read", short_read);
      }
    } catch (...) {
      RecordFailure();
    }
    ot::EndSpanOptions options;
    options.end_steady_time = opentelemetry::common::SteadyTimestamp{
        std::chrono::duration_cast<std::chrono::nanoseconds>(end_time.time_since_epoch())};
    completed->End(options);
  }

  std::mutex mutex;
  std::shared_ptr<const Configuration> config;
  opentelemetry::nostd::shared_ptr<ot::Span> span;
};

// Keeping the identity for a later continuation does not keep a span open.
struct Context {
  ot::SpanContext identity;
};

struct TalonTrace {
  std::shared_ptr<const Configuration> config;
  ot::SpanContext parent;
};

void RecordFailure() noexcept { failures.fetch_add(1, std::memory_order_relaxed); }

uint64_t GetTraceFailures() noexcept { return failures.load(std::memory_order_relaxed); }

ContextPtr Capture() noexcept {
  try {
    return ContextOf(folly::RequestContext::try_get());
  } catch (...) {
    RecordFailure();
    return {};
  }
}

std::shared_ptr<TalonTrace> CaptureTalonTrace() noexcept {
  auto context = Capture();
  if (!context || !context->identity.IsValid())
    return nullptr;
  auto config = std::atomic_load(&configuration);
  if (!config)
    return nullptr;
  try {
    return std::make_shared<TalonTrace>(TalonTrace{std::move(config), context->identity});
  } catch (...) {
    RecordFailure();
    return nullptr;
  }
}

const ot::SpanContext& TalonParent(const TalonTrace& trace) noexcept { return trace.parent; }

opentelemetry::nostd::shared_ptr<ot::Span> StartTalonSpan(const TalonTrace& trace,
                                                          opentelemetry::nostd::string_view name,
                                                          const opentelemetry::common::KeyValueIterable& attributes,
                                                          const ot::StartSpanOptions& options) noexcept {
  return trace.config->tracer->StartSpan(name, attributes, options);
}

ContextScope::ContextScope(ContextPtr context) noexcept {
  try {
    auto previous = folly::RequestContext::saveContext();
    if (ContextOf(previous.get()) == context)
      return;
    auto request = previous ? folly::RequestContext::copyAsChild(*previous) : std::make_shared<folly::RequestContext>();
    request->clearContextData(storage_key);
    if (context)
      request->setContextData(storage_key, std::make_unique<Data>(std::move(context)));
    folly::RequestContext::setContext(std::move(request));
    previous_ = std::move(previous);
    installed_ = true;
  } catch (...) {
    RecordFailure();
  }
}

ContextScope::~ContextScope() {
  if (installed_) {
    try {
      folly::RequestContext::setContext(std::move(previous_));
    } catch (...) {
      RecordFailure();
    }
  }
}

TraceParent::TraceParent(const ot::SpanContext& upstream)
    : trace_flags(upstream.trace_flags().flags()),
      tracestate(upstream.trace_state() ? upstream.trace_state()->ToHeader() : std::string{}),
      is_remote(upstream.IsRemote()) {
  const auto trace = upstream.trace_id();
  const auto span = upstream.span_id();
  std::copy(trace.Id().begin(), trace.Id().end(), trace_id.begin());
  std::copy(span.Id().begin(), span.Id().end(), span_id.begin());
}

struct ParentAttachment::Impl {
  explicit Impl(ContextPtr context) : scope(std::move(context)) {}
  ContextScope scope;
};

ParentAttachment::ParentAttachment(const TraceParent& parent) noexcept {
  try {
    auto id = ot::SpanContext(ot::TraceId(parent.trace_id), ot::SpanId(parent.span_id),
                              ot::TraceFlags(parent.trace_flags), parent.is_remote,
                              ot::TraceState::FromHeader({parent.tracestate.data(), parent.tracestate.size()}));
    impl_ = std::make_unique<Impl>(id.IsValid() ? std::make_shared<Context>(Context{id}) : nullptr);
  } catch (...) {
    RecordFailure();
  }
}

ParentAttachment::~ParentAttachment() = default;

ParentAttachment AttachParent(const TraceParent& parent) noexcept { return ParentAttachment(parent); }

TraceConfigResult SetTracerProvider(ProviderPtr provider) noexcept {
  try {
    std::shared_ptr<const Configuration> next;
    if (provider) {
      auto tracer = provider->GetTracer("milvus-storage", MILVUS_STORAGE_VERSION);
      if (!tracer)
        return TraceConfigResult::kError;
      next = std::make_shared<Configuration>(Configuration{std::move(tracer)});
    }
    std::shared_ptr<const Configuration> previous;
    {
      // Publish both values in the same writer order. Resolve the tracer and
      // release the previous configuration outside this lock.
      std::lock_guard lock(configuration_mutex);
      const bool configured = static_cast<bool>(next);
      previous = std::atomic_exchange(&configuration, std::move(next));
      if (configured) {
        configuration_flags.fetch_or(kProviderConfigured, std::memory_order_release);
      } else {
        configuration_flags.fetch_and(~kProviderConfigured, std::memory_order_release);
      }
    }
    return TraceConfigResult::kOk;
  } catch (const std::bad_alloc&) {
    return TraceConfigResult::kOutOfMemory;
  } catch (...) {
    return TraceConfigResult::kError;
  }
}

TraceConfigResult SetTraceOptions(const TraceOptions& options) noexcept {
  if (options.io_spans) {
    configuration_flags.fetch_or(kIoSpansEnabled, std::memory_order_relaxed);
  } else {
    configuration_flags.fetch_and(~kIoSpansEnabled, std::memory_order_relaxed);
  }
  return TraceConfigResult::kOk;
}

bool ShouldWrapFileSystem() noexcept {
  constexpr uint32_t required_flags = kProviderConfigured | kIoSpansEnabled;
  return (configuration_flags.load(std::memory_order_acquire) & required_flags) == required_flags;
}

OperationTrace::OperationTrace(const char* name, bool io, SpanAttributes attributes) noexcept : context_(Capture()) {
  if (!context_ || (io && !(configuration_flags.load(std::memory_order_relaxed) & kIoSpansEnabled)))
    return;
  auto config = std::atomic_load(&configuration);
  if (!config)
    return;
  try {
    auto state = std::make_shared<SpanState>(config);
    auto child = std::make_shared<Context>(Context{context_->identity});
    ot::StartSpanOptions options;
    options.parent = context_->identity;
    using Attribute = std::pair<opentelemetry::nostd::string_view, opentelemetry::common::AttributeValue>;
    std::array<Attribute, 6> values;
    size_t count = 0;
    if (attributes.operation)
      values[count++] = {"storage.operation", attributes.operation};
    if (attributes.format)
      values[count++] = {"storage.format", opentelemetry::nostd::string_view(attributes.format)};
    if (!attributes.backend.empty())
      values[count++] = {"storage.backend",
                         opentelemetry::nostd::string_view(attributes.backend.data(), attributes.backend.size())};
    if (attributes.offset)
      values[count++] = {"storage.offset", *attributes.offset};
    if (attributes.requested)
      values[count++] = {"storage.requested_bytes", *attributes.requested};
    if (attributes.ranges)
      values[count++] = {"storage.range_count", *attributes.ranges};
    state->span =
        config->tracer->StartSpan(name, opentelemetry::nostd::span<const Attribute>(values.data(), count), options);
    if (!state->span)
      return;
    auto identity = state->span->GetContext();
    if (!identity.IsValid())
      return;
    // OTel C++ 1.23 can leave the parent's sampled bit on a dropped child.
    // Clear it before any continuation can propagate that child as a parent.
    if (identity.IsSampled() && !state->span->IsRecording()) {
      const auto flags = ot::TraceFlags(identity.trace_flags().flags() & ~ot::TraceFlags::kIsSampled);
      identity =
          ot::SpanContext(identity.trace_id(), identity.span_id(), flags, identity.IsRemote(), identity.trace_state());
    }
    child->identity = identity;
    context_ = std::move(child);
    state_ = std::move(state);
  } catch (...) {
    RecordFailure();
  }
}

void OperationTrace::Finish(const arrow::Status& status) const noexcept {
  Finish(status.code(), status.detail().get());
}

void OperationTrace::Finish(arrow::StatusCode code,
                            const arrow::StatusDetail* detail,
                            std::optional<int64_t> returned,
                            bool short_read,
                            std::chrono::steady_clock::time_point end_time) const noexcept {
  if (state_)
    state_->Finish(code, detail, returned, short_read, false, end_time);
}

void OperationTrace::FinishRead(const arrow::Status& status, int64_t returned, bool short_read) const noexcept {
  Finish(status.code(), status.detail().get(), returned, short_read);
}

void OperationTrace::FinishException() const noexcept { Finish(arrow::StatusCode::UnknownError); }

void OperationTrace::Abandon() const noexcept {
  if (state_)
    state_->Finish(arrow::StatusCode::OK, nullptr, {}, false, true);
}

}  // namespace milvus_storage::tracing
