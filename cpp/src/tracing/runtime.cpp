// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/runtime.h"

#include <algorithm>
#include <atomic>
#include <mutex>

#include <opentelemetry/trace/trace_state.h>
#include <opentelemetry/trace/tracer.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"

namespace milvus_storage::tracing {
namespace ot = opentelemetry::trace;
namespace {

struct Configuration {
  ProviderPtr provider;
  opentelemetry::nostd::shared_ptr<ot::Tracer> tracer;
};

std::atomic<std::shared_ptr<const Configuration>> configuration;
std::atomic<bool> io_spans{true};
std::atomic<uint64_t> failures{0};
const folly::RequestToken storage_key("milvus-storage.tracing.v1");

struct Data final : folly::RequestData {
  explicit Data(ContextPtr context) : context(std::move(context)) {}
  bool hasCallback() override { return false; }
  const ContextPtr context;
};

ContextPtr ContextOf(const folly::RequestContext* request) noexcept {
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
              bool unobserved = false) noexcept {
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
    completed->End();
  }

  void AnnotateCache(const char* role) noexcept {
    std::lock_guard lock(mutex);
    if (span) {
      span->SetAttribute("cache.hit", std::string_view(role) == "hit");
      span->SetAttribute("cache.role", role);
    }
  }

  std::mutex mutex;
  std::shared_ptr<const Configuration> config;
  opentelemetry::nostd::shared_ptr<ot::Span> span;
};

// Keeping the identity for a later continuation does not keep a span open.
struct Context {
  ot::SpanContext identity;
  std::weak_ptr<SpanState> span;
};

void RecordFailure() noexcept { failures.fetch_add(1, std::memory_order_relaxed); }

uint64_t GetTraceFailures() noexcept { return failures.load(std::memory_order_relaxed); }

ContextPtr Capture() noexcept { return ContextOf(folly::RequestContext::try_get()); }

ContextScope::ContextScope(ContextPtr context) noexcept {
  auto previous = folly::RequestContext::saveContext();
  if (ContextOf(previous.get()) == context)
    return;
  try {
    FIU_DO_ON(FIUKEY_TRACING_CONTEXT_COPY_FAIL, {
      RecordFailure();
      return;
    });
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
      tracestate(upstream.trace_state()->ToHeader()),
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
    auto id =
        ot::SpanContext(ot::TraceId(parent.trace_id), ot::SpanId(parent.span_id), ot::TraceFlags(parent.trace_flags),
                        parent.is_remote, ot::TraceState::FromHeader(parent.tracestate));
    impl_ = std::make_unique<Impl>(id.IsValid() ? std::make_shared<Context>(Context{id, {}}) : nullptr);
  } catch (...) {
    RecordFailure();
  }
}

ParentAttachment::~ParentAttachment() = default;

ParentAttachment AttachParent(const TraceParent& parent) noexcept { return ParentAttachment(parent); }

TraceConfigResult SetTracerProvider(ProviderPtr provider) noexcept {
  try {
    FIU_RETURN_ON(FIUKEY_TRACING_CONFIGURATION_FAIL, TraceConfigResult::kError);
    FIU_RETURN_ON(FIUKEY_TRACING_CONFIGURATION_OOM, TraceConfigResult::kOutOfMemory);
    std::shared_ptr<const Configuration> next;
    if (provider) {
      auto tracer = provider->GetTracer("milvus-storage", MILVUS_STORAGE_VERSION);
      if (!tracer)
        return TraceConfigResult::kError;
      next = std::make_shared<Configuration>(Configuration{std::move(provider), std::move(tracer)});
    }
    configuration.store(std::move(next));
    return TraceConfigResult::kOk;
  } catch (const std::bad_alloc&) {
    return TraceConfigResult::kOutOfMemory;
  } catch (...) {
    return TraceConfigResult::kError;
  }
}

TraceConfigResult SetTraceOptions(const TraceOptions& options) noexcept {
  FIU_RETURN_ON(FIUKEY_TRACING_CONFIGURATION_FAIL, TraceConfigResult::kError);
  FIU_RETURN_ON(FIUKEY_TRACING_CONFIGURATION_OOM, TraceConfigResult::kOutOfMemory);
  io_spans.store(options.io_spans, std::memory_order_relaxed);
  return TraceConfigResult::kOk;
}

OperationTrace::OperationTrace(const char* name, bool io, SpanAttributes attributes) noexcept : context_(Capture()) {
  if (!context_ || (io && !io_spans.load(std::memory_order_relaxed)))
    return;
  auto config = configuration.load();
  if (!config) {
    context_.reset();
    return;
  }
  FIU_DO_ON(FIUKEY_TRACING_SCOPE_FAIL, {
    RecordFailure();
    return;
  });
  try {
    auto state = std::make_shared<SpanState>(config);
    auto child = std::make_shared<Context>(Context{context_->identity, state});
    ot::StartSpanOptions options;
    options.parent = context_->identity;
    using Attribute = std::pair<opentelemetry::nostd::string_view, opentelemetry::common::AttributeValue>;
    std::array<Attribute, 6> values;
    size_t count = 0;
    if (attributes.operation)
      values[count++] = {"storage.operation", attributes.operation};
    if (attributes.format)
      values[count++] = {"storage.format", attributes.format};
    if (!attributes.backend.empty())
      values[count++] = {"storage.backend", attributes.backend};
    if (attributes.offset)
      values[count++] = {"storage.offset", *attributes.offset};
    if (attributes.requested)
      values[count++] = {"storage.requested_bytes", *attributes.requested};
    if (attributes.ranges)
      values[count++] = {"storage.range_count", *attributes.ranges};
    state->span =
        config->tracer->StartSpan(name, opentelemetry::nostd::span<const Attribute>(values.data(), count), options);
    if (state->span && state->span->GetContext().IsValid()) {
      child->identity = state->span->GetContext();
      context_ = std::move(child);
      state_ = std::move(state);
    }
  } catch (...) {
    RecordFailure();
  }
}

void OperationTrace::Finish(const arrow::Status& status) const noexcept {
  if (state_)
    state_->Finish(status.code(), status.detail().get());
}

void OperationTrace::FinishRead(const arrow::Status& status, int64_t returned, bool short_read) const noexcept {
  FinishRead(status.code(), status.detail().get(), returned, short_read);
}

void OperationTrace::FinishRead(arrow::StatusCode code,
                                const arrow::StatusDetail* detail,
                                int64_t returned,
                                bool short_read) const noexcept {
  if (state_)
    state_->Finish(code, detail, returned, short_read);
}

void OperationTrace::FinishException() const noexcept {
  if (state_)
    state_->Finish(arrow::StatusCode::UnknownError, nullptr);
}

void OperationTrace::Abandon() const noexcept {
  if (state_)
    state_->Finish(arrow::StatusCode::OK, nullptr, {}, false, true);
}

void AnnotateCache(const ContextPtr& context, const char* role) noexcept {
  if (context) {
    if (auto span = context->span.lock())
      span->AnnotateCache(role);
  }
}

}  // namespace milvus_storage::tracing
