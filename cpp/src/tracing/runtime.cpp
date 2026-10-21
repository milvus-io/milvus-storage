// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/runtime.h"
#include "common/exception.h"
#include "milvus-storage/common/extend_status.h"
#include <opentelemetry/trace/trace_state.h>
#include <folly/fibers/FiberManager.h>
#include <string_view>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include "milvus-storage/common/fiu_local.h"
#include "rust-bridge/talon/talon_bridge.h"
#include "runtime/bridge_util.h"

namespace milvus_storage::tracing {
namespace ot = opentelemetry::trace;
void TraceCompletionQueue::Enqueue(TraceCompletionNode* node) noexcept {
  node->next = pending_.load(std::memory_order_relaxed);
  while (!pending_.compare_exchange_weak(node->next, node, std::memory_order_release, std::memory_order_relaxed)) {
  }
}
void TraceCompletionQueue::Drain() noexcept {
  // Releasing a completed child can abandon its last native parent. Drain
  // those newly queued nodes too, so a final drain after producer shutdown is
  // sufficient to release the entire retained chain.
  for (;;) {
    auto* pending = pending_.exchange(nullptr, std::memory_order_acquire);
    if (!pending)
      return;
    while (pending) {
      auto* next = pending->next;
      pending->CompletePending();
      pending = next;
    }
  }
}
namespace {
std::array<std::atomic<uint64_t>, static_cast<size_t>(TraceFailure::Count)> failures{};
std::array<std::atomic<uint64_t>, static_cast<size_t>(TraceFailure::Count)> allocation_failures{};
std::array<std::atomic<uint64_t>, static_cast<size_t>(TraceFailure::Count)> standard_exceptions{};
struct Configuration {
  ProviderPtr provider;
  opentelemetry::nostd::shared_ptr<ot::Tracer> tracer;
  TraceOptions options;
};
std::mutex configuration_mutex;
std::shared_ptr<const Configuration> configuration = std::make_shared<Configuration>();
const folly::RequestToken storage_key("milvus-storage.tracing.v1");
// Contexts can only originate from AttachParent. Until the first attachment,
// avoid touching Folly's request-context TLS on the default disabled path.
// Never reset: old operations must retain context after provider replacement.
std::atomic<bool> contexts_seen{false};
struct Budget {
  std::atomic<uint64_t> used{0};
  std::atomic<int64_t> dropped{0};
  struct ReadCounts {
    uint64_t reads = 0, requested = 0, returned = 0, pending = 0;
    bool missed = false;

    void Add(int64_t request, int64_t result) {
      ++reads;
      requested += std::max<int64_t>(0, request);
      returned += std::max<int64_t>(0, result);
    }
  };
  std::mutex reads_mutex;
  ReadCounts reads;
};
using AttributeMap = std::unordered_map<std::string, opentelemetry::common::AttributeValue>;
AttributeMap SamplerAttributes(TraceScope::Attributes attributes) {
  AttributeMap values;
  for (const auto& [key, attribute] : attributes) {
    auto value = attribute;
    if (const auto* text = opentelemetry::nostd::get_if<const char*>(&attribute))
      value = opentelemetry::nostd::string_view(*text);
    values.insert_or_assign(std::string(key), value);
  }
  return values;
}
struct MetadataAttribute {
  std::string key;
  std::variant<int64_t, std::string> value;
};
struct SpanState : TraceCompletionNode {
  std::shared_ptr<TraceCompletionQueue> completions;
  std::shared_ptr<SpanState> pending_owner;
  std::shared_ptr<SpanState> finish_after_start;
  arrow::StatusCode pending_code = arrow::StatusCode::OK;
  std::shared_ptr<ExtendStatusDetail> pending_detail;
  bool pending_exception = false;
  ot::EndSpanOptions end_options;
  std::weak_ptr<MetadataTraceBatch> metadata_batch;
  std::weak_ptr<SpanState> linked_load;
  std::vector<MetadataAttribute> metadata_attributes;
  TraceTime start_time;
  void Deliver(std::shared_ptr<SpanState> owner) noexcept;
  void Complete(const std::shared_ptr<SpanState>& owner) noexcept;
  void CompletePending() noexcept override {
    auto owner = std::move(pending_owner);
    Complete(owner);
    if (!owner)
      delete this;
  }
  bool unobserved = false;
  // Even an abandoned native span must be ended only by the host's drain.
  void Release() noexcept {
    if (completions && span && !finished) {
      finished = true;
      unobserved = true;
      end_options.end_steady_time = std::chrono::steady_clock::now();
      completions->Enqueue(this);
    } else {
      delete this;
    }
  }
  mutable std::mutex mutex;
  opentelemetry::nostd::shared_ptr<ot::Span> span;
  ContextPtr parent;
  std::shared_ptr<const Configuration> config;
  std::shared_ptr<Budget> budget;
  const char* name;
  const char* operation = nullptr;
  const char* format = nullptr;
  ot::SpanContext link = ot::SpanContext::GetInvalid();
  bool finished = false;
  bool starting = false;
  bool root = false;
  // Publishes the immutable span pointer (or a disabled decision) once Start
  // completes. Keep this beside the other flags to reuse their padding.
  std::atomic<bool> started{false};
  void Start(TraceTime time = std::chrono::steady_clock::now(),
             bool wait = false,
             bool publishing_load = false) noexcept;
  ot::SpanContext Identity() const noexcept;
  ~SpanState() override {
    if (span && !finished) {
      span->SetAttribute("storage.completion.unobserved", true);
      span->End();
    }
  }
};
}  // namespace
struct Context {
  ot::SpanContext parent = ot::SpanContext::GetInvalid();
  std::shared_ptr<SpanState> operation;
  // Freeze a disabled operation without allocating SpanState, Budget or a mutex.
  bool disabled = false;
  std::shared_ptr<TraceCompletionQueue> completions;
};
// A metadata loader can execute arbitrary Storage I/O before its result is
// published. Keep completed span states here until that publication, since
// synchronous SDK processors can reenter the cache from Start or End.
struct MetadataTraceBatch {
  std::mutex mutex;
  bool published = false;
  std::vector<std::shared_ptr<SpanState>> finished;

  bool Pending() {
    std::lock_guard lock(mutex);
    return !published;
  }

  bool Hold(const std::shared_ptr<SpanState>& span) noexcept {
    try {
      std::lock_guard lock(mutex);
      if (published)
        return false;
      finished.push_back(span);
    } catch (const std::exception& error) {
      RecordFailure(TraceFailure::Metadata, &error);
    } catch (...) {
      RecordFailure(TraceFailure::Metadata);
    }
    return true;
  }
};

std::shared_ptr<MetadataTraceBatch> MakeMetadataTraceBatch() noexcept {
  try {
    return std::make_shared<MetadataTraceBatch>();
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Metadata, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Metadata);
  }
  return nullptr;
}

void PublishMetadataTraces(const std::shared_ptr<MetadataTraceBatch>& batch, const OperationTrace* load) noexcept {
  if (!batch)
    return;
  // Business results have already been published. Establish the load identity
  // before releasing follower traces so none needs to start the load itself.
  if (load && load->owns_state_)
    load->context_->operation->Start(std::chrono::steady_clock::now(), false, true);
  std::vector<std::shared_ptr<SpanState>> finished;
  {
    std::lock_guard lock(batch->mutex);
    batch->published = true;
    finished.swap(batch->finished);
  }
  for (const auto& span : finished)
    span->Deliver(span);
}

struct ExternalTrace {
  std::shared_ptr<const Configuration> config;
  std::shared_ptr<Budget> budget;
  ot::SpanContext parent;
  std::shared_ptr<TraceCompletionQueue> completions;
};
namespace {
ot::SpanContext Parent(const ContextPtr& context) noexcept {
  if (!context)
    return ot::SpanContext::GetInvalid();
  if (!context->operation)
    return context->parent;
  auto& op = context->operation;
  op->Start();
  if (!op->started.load(std::memory_order_acquire))
    return ot::SpanContext::GetInvalid();
  return op->span ? op->span->GetContext() : Parent(op->parent);
}
ot::SpanContext SpanState::Identity() const noexcept {
  return started.load(std::memory_order_acquire) && span ? span->GetContext() : ot::SpanContext::GetInvalid();
}

void SpanState::Start(TraceTime time, bool wait, bool publishing_load) noexcept {
  if (started.load(std::memory_order_acquire))
    return;
  {
    std::unique_lock lock(mutex);
    if (starting) {
      lock.unlock();
      if (wait)
        started.wait(false, std::memory_order_acquire);
      return;
    }
    if (start_time == TraceTime{})
      start_time = time;
    if (auto batch = metadata_batch.lock(); !publishing_load && batch && batch->Pending())
      return;
    // A host Start callback may synchronously start Storage work again.
    // Publish the immutable span only after the hook returns; competing
    // telemetry may be suppressed, and business work never waits on the hook.
    starting = true;
  }
  try {
    auto parent_context = Parent(parent);
    if (parent_context.IsValid() && config->tracer) {
      ot::StartSpanOptions options;
      options.parent = parent_context;
      options.start_steady_time = start_time;
      options.start_system_time = std::chrono::system_clock::now() + (start_time - std::chrono::steady_clock::now());
      std::array<std::pair<opentelemetry::nostd::string_view, opentelemetry::common::AttributeValue>, 2> values;
      size_t count = 0;
      if (operation)
        values[count++] = {"storage.operation", operation};
      if (format)
        values[count++] = {"storage.format", format};
      auto initial = opentelemetry::nostd::span<const decltype(values)::value_type>(values.data(), count);
      if (auto load = linked_load.lock())
        link = load->Identity();
      if (link.IsValid()) {
        span = config->tracer->StartSpan(name, initial, {{link, {}}}, options);
      } else {
        span = config->tracer->StartSpan(name, initial, options);
      }
    }
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Create, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Create);
  }
  std::shared_ptr<SpanState> finished_span;
  {
    std::lock_guard lock(mutex);
    finished_span = std::move(finish_after_start);
    started.store(true, std::memory_order_release);
  }
  started.notify_all();
  if (finished_span)
    Deliver(std::move(finished_span));
}

struct Data final : folly::RequestData {
  explicit Data(ContextPtr value) : context(std::move(value)) {}
  bool hasCallback() override { return false; }
  const ContextPtr context;
};

void SetRequestContext(std::shared_ptr<folly::RequestContext> request) noexcept {
  try {
    folly::RequestContext::setContext(std::move(request));
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attach, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Attach);
  }
}

std::shared_ptr<folly::RequestContext> WithoutStorage(const folly::RequestContext& request) {
  auto copy = folly::RequestContext::copyAsChild(request);
  copy->clearContextData(storage_key);
  return copy;
}

thread_local ContextScope* overrides = nullptr;

const void* CurrentFiber() noexcept {
  auto* manager = folly::fibers::FiberManager::getFiberManagerUnsafe();
  return manager ? manager->currentFiber() : nullptr;
}
}  // namespace

void RecordFailure(TraceFailure failure, const std::exception* error) noexcept {
  const auto index = static_cast<size_t>(failure);
  failures[index].fetch_add(1, std::memory_order_relaxed);
  if (error) {
    if (dynamic_cast<const std::bad_alloc*>(error))
      allocation_failures[index].fetch_add(1, std::memory_order_relaxed);
    else
      standard_exceptions[index].fetch_add(1, std::memory_order_relaxed);
  }
}
TraceFailures GetTraceFailures() noexcept {
  TraceFailures result;
  for (size_t i = 0; i < result.counts.size(); ++i) {
    result.counts[i] = failures[i].load(std::memory_order_relaxed);
    result.allocation_failures[i] = allocation_failures[i].load(std::memory_order_relaxed);
    result.standard_exceptions[i] = standard_exceptions[i].load(std::memory_order_relaxed);
  }
  return result;
}
ContextScope* ContextScope::CurrentOverride() noexcept {
  if (!overrides)
    return nullptr;
  const auto* fiber = CurrentFiber();
  for (auto* scope = overrides; scope; scope = scope->next_override_) {
    if (scope->fiber_ == fiber)
      return scope;
  }
  return nullptr;
}

bool InHooklessContext() noexcept {
  const auto* scope = ContextScope::CurrentOverride();
  return scope && scope->hookless_;
}

ContextPtr Capture() noexcept {
  if (!contexts_seen.load(std::memory_order_relaxed))
    return nullptr;
  if (const auto* scope = ContextScope::CurrentOverride())
    return scope->override_context_;
  const auto* request = folly::RequestContext::try_get();
  const auto* data = request ? static_cast<const Data*>(request->getContextData(storage_key)) : nullptr;
  return data ? data->context : nullptr;
}
bool HasContext() noexcept {
  if (!contexts_seen.load(std::memory_order_relaxed))
    return false;
  if (const auto* scope = ContextScope::CurrentOverride())
    return static_cast<bool>(scope->override_context_);
  const auto* request = folly::RequestContext::try_get();
  const auto* data = request ? static_cast<const Data*>(request->getContextData(storage_key)) : nullptr;
  return data && data->context;
}
void StartCurrent() noexcept {
  auto context = Capture();
  if (context && context->operation)
    context->operation->Start();
}

std::shared_ptr<ExternalTrace> CaptureExternalTrace() noexcept {
  try {
    // Talon needs real span IDs during the RPC. A pending metadata loader
    // cannot run SDK hooks before publishing its result.
    if (InHooklessContext())
      return nullptr;
    auto context = Capture();
    if (!context || context->disabled)
      return nullptr;
    auto parent = Parent(context);
    if (!parent.IsValid())
      return nullptr;
    std::shared_ptr<const Configuration> config;
    std::shared_ptr<Budget> budget;
    if (context->operation) {
      config = context->operation->config;
      budget = context->operation->budget;
    } else {
      std::lock_guard<std::mutex> lock(configuration_mutex);
      config = configuration;
    }
    if (!config->tracer)
      return nullptr;
    if (!context->completions) {
      RecordFailure(TraceFailure::MissingCompletionQueue);
    } else if (!budget) {
      budget = std::make_shared<Budget>();
    }
    return std::make_shared<ExternalTrace>(
        ExternalTrace{std::move(config), std::move(budget), std::move(parent), context->completions});
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Create, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Create);
  }
  return nullptr;
}
ot::SpanContext ExternalParent(const ExternalTrace& trace) noexcept { return trace.parent; }
const std::shared_ptr<TraceCompletionQueue>& ExternalCompletions(const ExternalTrace& trace) noexcept {
  return trace.completions;
}
opentelemetry::nostd::shared_ptr<ot::Span> StartExternalSpan(const ExternalTrace& trace,
                                                           opentelemetry::nostd::string_view name,
                                                           const opentelemetry::common::KeyValueIterable& attributes,
                                                           const ot::StartSpanOptions& options) noexcept {
  try {
    if (trace.budget->used.fetch_add(1, std::memory_order_relaxed) >=
        std::max<uint32_t>(1, trace.config->options.max_spans_per_operation)) {
      trace.budget->dropped.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    return trace.config->tracer->StartSpan(name, attributes, options);
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Create, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Create);
  }
  return nullptr;
}

ContextScope::ContextScope(ContextPtr context, bool hookless) noexcept { Attach(std::move(context), hookless); }

void ContextScope::Override(ContextPtr context, bool hookless) noexcept {
  fiber_ = CurrentFiber();
  next_override_ = overrides;
  overrides = this;
  override_context_ = std::move(context);
  hookless_ = hookless;
  overriding_ = true;
}

void ContextScope::Attach(ContextPtr context, bool hookless) noexcept {
  if (!context && !contexts_seen.load(std::memory_order_relaxed))
    return;
  auto* outer = CurrentOverride();
  if (hookless || (outer && outer->hookless_)) {
    Override(std::move(context), true);
    return;
  }
  auto previous = folly::RequestContext::saveContext();
  const auto* data = previous ? static_cast<const Data*>(previous->getContextData(storage_key)) : nullptr;
  if (!context && !data && !outer)
    return;
  std::shared_ptr<folly::RequestContext> request;
  try {
    FIU_DO_ON(FIUKEY_TRACING_CONTEXT_COPY_FAIL, { throw std::bad_alloc(); });
    request = previous ? WithoutStorage(*previous) : std::make_shared<folly::RequestContext>();
    FIU_DO_ON(FIUKEY_TRACING_CONTEXT_ATTACH_FAIL, { throw std::bad_alloc(); });
    if (context)
      request->setContextData(storage_key, std::make_unique<Data>(context));
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attach, &error);
    context.reset();
  } catch (...) {
    RecordFailure(TraceFailure::Attach);
    context.reset();
  }
  if (request) {
    SetRequestContext(request);
    installed_ = folly::RequestContext::try_get() == request.get();
    if (installed_)
      previous_request_ = std::move(previous);
  }
  // Controlled continuations capture this negative value even if a Folly
  // carrier could not be made. Arbitrary Folly callbacks need a carrier.
  if (!installed_ || outer)
    Override(installed_ ? std::move(context) : nullptr, false);
}

ContextScope::~ContextScope() { Reset(); }

void ContextScope::Reset() noexcept {
  if (overriding_) {
    auto** link = &overrides;
    while (*link != this) link = &(*link)->next_override_;
    *link = next_override_;
    overriding_ = false;
    override_context_.reset();
  }
  if (installed_) {
    SetRequestContext(previous_request_);
    // Folly calls onUnset before swapping the pointer. An exception after the
    // swap (including a watcher) needs no second transition.
    if (folly::RequestContext::try_get() != previous_request_.get())
      SetRequestContext(previous_request_);
    installed_ = false;
    previous_request_.reset();
  }
}

struct TraceScope::Impl {
  Impl(opentelemetry::nostd::string_view name, Attributes attributes, Links links, ot::SpanKind kind)
      : trace(OperationTrace::WithAttributes(name, attributes, links, kind)) {}
  OperationTrace trace;
  int exceptions = std::uncaught_exceptions();
};
TraceParent::TraceParent(const ot::SpanContext& upstream)
    : trace_flags(upstream.trace_flags().flags()),
      tracestate(upstream.trace_state()->ToHeader()),
      is_remote(upstream.IsRemote()) {
  const auto trace = upstream.trace_id();
  const auto span = upstream.span_id();
  std::copy(trace.Id().begin(), trace.Id().end(), trace_id.begin());
  std::copy(span.Id().begin(), span.Id().end(), span_id.begin());
}
TraceScope::TraceScope(const TraceParent& parent, std::shared_ptr<TraceCompletionQueue> completions) noexcept {
  contexts_seen.store(true, std::memory_order_relaxed);
  try {
    scope_.Attach(std::make_shared<Context>(Context{
        ot::SpanContext(ot::TraceId(parent.trace_id), ot::SpanId(parent.span_id), ot::TraceFlags(parent.trace_flags),
                        parent.is_remote, ot::TraceState::FromHeader(parent.tracestate)),
        nullptr, false, std::move(completions)}));
    return;
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attach, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Attach);
  }
  scope_.Attach(nullptr);
}
TraceScope::TraceScope(opentelemetry::nostd::string_view name,
                       Attributes attributes,
                       Links links,
                       ot::SpanKind kind) noexcept {
  if (!HasContext())
    return;
  try {
    impl_ = std::make_unique<Impl>(name, attributes, links, kind);
    scope_.Attach(impl_->trace.context());
    return;
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attach, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Attach);
  }
  scope_.Attach(nullptr);
}
TraceScope::~TraceScope() noexcept {
  if (impl_) {
    if (std::uncaught_exceptions() > impl_->exceptions)
      impl_->trace.FinishException();
    else
      impl_->trace.FinishScope();
  }
}
void TraceScope::Finish(const arrow::Status& status) noexcept {
  if (impl_)
    impl_->trace.Finish(status);
  scope_.Reset();
  impl_.reset();
}
void TraceScope::SetAttribute(opentelemetry::nostd::string_view key,
                              const opentelemetry::common::AttributeValue& value) noexcept {
  if (impl_)
    impl_->trace.Attribute(key, value);
}
TraceScope AttachParent(const TraceParent& parent, std::shared_ptr<TraceCompletionQueue> completions) noexcept {
  return TraceScope(parent, std::move(completions));
}
arrow::Status SetTracerProvider(ProviderPtr provider) {
  try {
    FIU_RETURN_ON(FIUKEY_TRACING_CONFIGURATION_FAIL, arrow::Status::UnknownError("tracing configuration failure"));
    auto tracer = provider ? provider->GetTracer("milvus-storage", MILVUS_STORAGE_VERSION) : nullptr;
    if (tracer) {
      ARROW_RETURN_NOT_OK(CatchRustStatus("Failed to initialize Talon tracing",
                                         [] { talon::ffi::initialize_storage_talon_tracing(); }));
    }
    std::shared_ptr<const Configuration> retired;
    {
      std::lock_guard<std::mutex> lock(configuration_mutex);
      FIU_DO_ON(FIUKEY_TRACING_CONFIGURATION_OOM, { throw std::bad_alloc(); });
      auto next = std::make_shared<Configuration>();
      next->options = configuration->options;
      next->provider = std::move(provider);
      next->tracer = std::move(tracer);
      retired = std::exchange(configuration, std::move(next));
    }
    return arrow::Status::OK();
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::exception& e) {
    return detail::ExceptionStatus("Failed to configure Storage tracer provider", &e);
  } catch (...) {
    return detail::ExceptionStatus("Failed to configure Storage tracer provider");
  }
}
arrow::Status SetTraceOptions(const TraceOptions& options) {
  try {
    FIU_RETURN_ON(FIUKEY_TRACING_CONFIGURATION_FAIL, arrow::Status::UnknownError("tracing configuration failure"));
    std::lock_guard<std::mutex> lock(configuration_mutex);
    FIU_DO_ON(FIUKEY_TRACING_CONFIGURATION_OOM, { throw std::bad_alloc(); });
    auto next = std::make_shared<Configuration>(*configuration);
    next->options = options;
    configuration = std::move(next);
    return arrow::Status::OK();
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::exception& e) {
    return detail::ExceptionStatus("Failed to configure Storage trace options", &e);
  } catch (...) {
    return detail::ExceptionStatus("Failed to configure Storage trace options");
  }
}
OperationTrace::OperationTrace(const char* name,
                               bool lazy,
                               bool io,
                               ot::SpanContext link,
                               const char* operation,
                               const char* format,
                               bool native_completion) noexcept {
  context_ = Capture();
  try {
    FIU_DO_ON(FIUKEY_TRACING_SCOPE_FAIL, {
      RecordFailure(TraceFailure::Create);
      return;
    });
    if (!context_ || context_->disabled)
      return;
    // The cache leader already owns the physical metadata load. A format open
    // below that leader must not create another span for the same work.
    if (context_->operation && std::string_view(name) == "storage.metadata.load" &&
        std::string_view(context_->operation->name) == "storage.metadata.load")
      return;
    const bool root = !context_->operation;
    std::shared_ptr<const Configuration> config;
    std::shared_ptr<Budget> budget;
    if (!root) {
      config = context_->operation->config;
      // Children retain their parent's fixed configuration even if the host
      // injects a provider later. No child state is needed for suppressed spans.
      if (!config->tracer || (io && !config->options.io_spans))
        return;
      if (native_completion && !context_->completions) {
        RecordFailure(TraceFailure::MissingCompletionQueue);
        return;
      }
      budget = context_->operation->budget;
      if (budget->used.fetch_add(1, std::memory_order_relaxed) >=
          std::max<uint32_t>(1, config->options.max_spans_per_operation)) {
        budget->dropped.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    } else {
      if (!context_->parent.IsValid())
        return;
      {
        std::lock_guard<std::mutex> lock(configuration_mutex);
        config = configuration;
      }
      if (!config->tracer || (io && !config->options.io_spans)) {
        context_ = std::make_shared<Context>(Context{context_->parent, nullptr, true});
        return;
      }
      if (native_completion && !context_->completions) {
        RecordFailure(TraceFailure::MissingCompletionQueue);
        return;
      }
      budget = std::make_shared<Budget>();
    }
    auto state = std::shared_ptr<SpanState>(new SpanState, [](SpanState* state) { state->Release(); });
    if (native_completion)
      state->completions = context_->completions;
    state->parent = context_;
    if (!root)
      state->metadata_batch = context_->operation->metadata_batch;
    state->name = name;
    state->operation = operation;
    state->format = format;
    state->link = std::move(link);
    state->config = std::move(config);
    state->budget = std::move(budget);
    state->root = root;
    if (state->root)
      state->budget->used.store(1, std::memory_order_relaxed);
    context_ = std::make_shared<Context>(
        Context{ot::SpanContext::GetInvalid(), std::move(state), false, context_->completions});
    owns_state_ = true;
    if (!lazy)
      Start();
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Create, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Create);
  }
}
OperationTrace OperationTrace::WithAttributes(opentelemetry::nostd::string_view name,
                                              TraceScope::Attributes attributes,
                                              TraceScope::Links links,
                                              ot::SpanKind kind) noexcept {
  OperationTrace trace("storage.custom", true);
  if (!trace.owns_state_)
    return trace;
  try {
    auto& state = trace.context_->operation;
    if (auto batch = state->metadata_batch.lock(); batch && batch->Pending()) {
      // This public eager extension cannot borrow its attributes across
      // publication. Propagate the loader context without this custom span.
      auto propagation = state->parent;
      trace.context_ = std::move(propagation);
      trace.owns_state_ = false;
      return trace;
    }
    auto parent = Parent(state->parent);
    if (parent.IsValid()) {
      auto values = SamplerAttributes(attributes);
      std::vector<std::pair<ot::SpanContext, AttributeMap>> link_values;
      link_values.reserve(links.size());
      for (const auto& [context, attributes] : links)
        link_values.emplace_back(context, SamplerAttributes(attributes));
      ot::StartSpanOptions options;
      options.parent = parent;
      options.kind = kind;
      state->span = state->config->tracer->StartSpan(name, values, link_values, options);
    }
    state->started.store(true, std::memory_order_release);
    return trace;
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attributes, &error);
    return OperationTrace{};
  } catch (...) {
    RecordFailure(TraceFailure::Attributes);
    return OperationTrace{};
  }
}
bool OperationTrace::IsEnabled() const { return context_ && context_->operation; }
void OperationTrace::AccountRead(int64_t requested, int64_t returned) const noexcept {
  if (!context_ || !context_->operation)
    return;
  auto& budget = *context_->operation->budget;
  std::lock_guard lock(budget.reads_mutex);
  budget.reads.Add(requested, returned);
}
void OperationTrace::BeginReadObservation() const noexcept {
  if (!IsEnabled())
    return;
  auto& budget = *context_->operation->budget;
  std::lock_guard lock(budget.reads_mutex);
  ++budget.reads.pending;
}
void OperationTrace::EndReadObservation(int64_t requested, int64_t returned, bool observed) const noexcept {
  if (!IsEnabled())
    return;
  auto& budget = *context_->operation->budget;
  std::lock_guard lock(budget.reads_mutex);
  --budget.reads.pending;
  if (observed)
    budget.reads.Add(requested, returned);
  else
    budget.reads.missed = true;
}

void CheckObservationSetup() { FIU_DO_ON(FIUKEY_TRACING_OBSERVE_FAIL, { throw std::bad_alloc(); }); }
void OperationTrace::Start() const noexcept { StartAt(std::chrono::steady_clock::now()); }
void OperationTrace::StartAt(TraceTime time) const noexcept {
  if (owns_state_)
    context_->operation->Start(time, context_->operation->metadata_batch.expired());
}
void OperationTrace::DeferMetadata(const std::shared_ptr<MetadataTraceBatch>& batch) const noexcept {
  if (owns_state_)
    context_->operation->metadata_batch = batch;
}
void OperationTrace::LinkTo(const OperationTrace& load) const noexcept {
  if (owns_state_ && load.owns_state_)
    context_->operation->linked_load = load.context_->operation;
}
void OperationTrace::Finish(const arrow::Status& status) const noexcept { FinishAt(status, std::chrono::steady_clock::now()); }
void OperationTrace::FinishAt(const arrow::Status& status, TraceTime time) const noexcept {
  FinishImpl(status.code(), status.detail(), false, time);
}
void OperationTrace::FinishCode(arrow::StatusCode code, std::shared_ptr<arrow::StatusDetail> detail) const noexcept {
  FinishImpl(code, std::move(detail));
}
void OperationTrace::FinishException() const noexcept { FinishImpl(arrow::StatusCode::UnknownError, nullptr, true); }
void OperationTrace::FinishScope() const noexcept {
  if (owns_state_ && context_->operation->started.load(std::memory_order_acquire))
    FinishImpl(arrow::StatusCode::OK, nullptr);
}
void OperationTrace::FinishImpl(arrow::StatusCode code,
                                std::shared_ptr<arrow::StatusDetail> detail,
                                bool exception,
                                TraceTime time) const noexcept {
  if (!owns_state_)
    return;
  auto op = context_->operation;
  {
    std::lock_guard lock(op->mutex);
    if (op->finished)
      return;
    op->finished = true;
    if (op->start_time == TraceTime{})
      op->start_time = time;
    op->end_options.end_steady_time = time;
    // Arrow Status copies allocate. Snapshot only its code and shared detail.
    op->pending_code = code;
    op->pending_detail = std::dynamic_pointer_cast<ExtendStatusDetail>(std::move(detail));
    op->pending_exception = exception;
  }
  if (auto batch = op->metadata_batch.lock(); batch && batch->Hold(op))
    return;
  op->Deliver(op);
}

void SpanState::Deliver(std::shared_ptr<SpanState> owner) noexcept {
  if (completions) {
    pending_owner = std::move(owner);
    completions->Enqueue(this);
  } else {
    Complete(owner);
  }
}

void SpanState::Complete(const std::shared_ptr<SpanState>& owner) noexcept {
  Start();
  if (!started.load(std::memory_order_acquire)) {
    std::lock_guard lock(mutex);
    if (!started.load(std::memory_order_acquire)) {
      // An SDK Start hook can be in flight. Preserve the completion and, for
      // native work, return it to the host's drain once Start publishes.
      finish_after_start = owner;
      return;
    }
  }
  if (!span)
    return;
  try {
    try {
      std::vector<MetadataAttribute> attributes;
      {
        std::lock_guard lock(mutex);
        attributes.swap(metadata_attributes);
      }
      for (const auto& [key, value] : attributes) {
        if (const auto* text = std::get_if<std::string>(&value))
          span->SetAttribute(key, opentelemetry::nostd::string_view(*text));
        else
          span->SetAttribute(key, std::get<int64_t>(value));
      }
      if (unobserved)
        span->SetAttribute("storage.completion.unobserved", true);
      if (pending_exception || pending_code != arrow::StatusCode::OK) {
        span->SetStatus(ot::StatusCode::kError);
        if (span->IsRecording()) {
          if (pending_exception) {
            span->SetAttribute("error.type", "UnknownError");
          } else if (pending_detail) {
            span->SetAttribute("error.type", pending_detail->CodeAsString());
            span->SetAttribute("error.retryable", pending_detail->retryable());
          } else {
            span->SetAttribute("error.type", arrow::Status::CodeAsString(pending_code));
          }
        }
      }
      if (root) {
        Budget::ReadCounts counts;
        {
          std::lock_guard lock(budget->reads_mutex);
          counts = budget->reads;
        }
        span->SetAttribute("storage.spans.dropped", budget->dropped.load());
        span->SetAttribute("storage.io.reads", static_cast<int64_t>(counts.reads));
        span->SetAttribute("storage.io.requested_bytes", static_cast<int64_t>(counts.requested));
        span->SetAttribute("storage.io.returned_bytes", static_cast<int64_t>(counts.returned));
        if (counts.pending || counts.missed)
          span->SetAttribute("storage.io.incomplete", true);
      }
    } catch (const std::exception& error) {
      RecordFailure(TraceFailure::Attributes, &error);
      // Annotation failure must not prevent span completion.
    } catch (...) {
      RecordFailure(TraceFailure::Attributes);
      // Annotation failure must not prevent span completion.
    }
    span->End(end_options);
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Complete, &error);
  } catch (...) {
    RecordFailure(TraceFailure::Complete);
  }
}

void OperationTrace::Attribute(const char* key, int64_t value) const noexcept {
  Attribute(opentelemetry::nostd::string_view(key), opentelemetry::common::AttributeValue(value));
}
void OperationTrace::Attribute(const char* key, const char* value) const noexcept {
  Attribute(opentelemetry::nostd::string_view(key), opentelemetry::common::AttributeValue(value));
}
void OperationTrace::Attribute(opentelemetry::nostd::string_view key,
                               const opentelemetry::common::AttributeValue& value) const noexcept {
  if (!owns_state_)
    return;
  auto& op = *context_->operation;
  op.Start();
  if (op.started.load(std::memory_order_acquire)) {
    if (op.span)
      op.span->SetAttribute(key, value);
    return;
  }
  // Storage's cache-loader annotations are integers and short labels.
  if (!op.metadata_batch.expired()) {
    try {
      std::lock_guard lock(op.mutex);
      if (const auto* count = opentelemetry::nostd::get_if<int64_t>(&value))
        op.metadata_attributes.push_back({std::string(key), *count});
      else if (const auto* text = opentelemetry::nostd::get_if<const char*>(&value))
        op.metadata_attributes.push_back({std::string(key), std::string(*text)});
    } catch (const std::exception& error) {
      RecordFailure(TraceFailure::Attributes, &error);
    } catch (...) {
      RecordFailure(TraceFailure::Attributes);
    }
  }
}
ot::SpanContext OperationTrace::span_context() const noexcept {
  return owns_state_ ? context_->operation->Identity() : ot::SpanContext::GetInvalid();
}
}  // namespace milvus_storage::tracing
