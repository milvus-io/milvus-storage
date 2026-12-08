// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing/runtime.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <future>
#include <list>
#include <mutex>
#include <thread>

#include <folly/fibers/FiberManager.h>
#include <opentelemetry/trace/trace_state.h>
#include <opentelemetry/trace/tracer.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"

namespace milvus_storage::tracing {
namespace ot = opentelemetry::trace;
namespace {

std::atomic<uint64_t> failures{0};
std::atomic<bool> contexts_seen{false};
const folly::RequestToken storage_key("milvus-storage.tracing.v1");

struct Completion {
  using List = std::list<std::shared_ptr<Completion>>;
  List::iterator position;
  bool active = false;

  virtual void Complete() noexcept = 0;
  virtual ~Completion() = default;
};

// A list node is allocated at admission. Settling transfers that node to the
// worker without allocation or running SDK code under the queue lock.
class CompletionWorker {
  public:
  CompletionWorker() : thread_([this] { Run(); }) {}

  bool Register(const std::shared_ptr<Completion>& entry, bool provider = false) {
    std::lock_guard lock(mutex_);
    if (sealed_)
      return false;
    // At shutdown, close live spans before releasing any remaining providers.
    entry->position = live_.insert(provider ? live_.end() : live_.begin(), entry);
    entry->active = true;
    return true;
  }

  void Enqueue(Completion& entry) noexcept {
    {
      std::lock_guard lock(mutex_);
      if (!entry.active)
        return;
      ready_.splice(ready_.end(), live_, entry.position);
      entry.active = false;
    }
    changed_.notify_one();
  }

  void Seal() noexcept {
    {
      std::lock_guard lock(mutex_);
      sealed_ = true;
    }
    changed_.notify_one();
    thread_.join();
  }

  private:
  void Run() noexcept {
    std::unique_lock lock(mutex_);
    for (;;) {
      changed_.wait(lock, [&] { return sealed_ || !ready_.empty(); });
      auto& queue = ready_.empty() ? live_ : ready_;
      if (queue.empty())
        return;
      auto entry = std::move(queue.front());
      entry->active = false;
      queue.pop_front();

      lock.unlock();
      entry->Complete();
      entry.reset();
      lock.lock();
    }
  }

  std::mutex mutex_;
  std::condition_variable changed_;
  Completion::List live_;
  Completion::List ready_;
  bool sealed_ = false;
  std::thread thread_;
};

struct Generation : Completion {
  ProviderPtr provider;
  opentelemetry::nostd::shared_ptr<ot::Tracer> tracer;

  void Complete() noexcept override {
    tracer.reset();
    provider.reset();
  }
};

struct Configuration {
  explicit Configuration(std::shared_ptr<CompletionWorker> worker) : worker(std::move(worker)) {}

  std::shared_ptr<CompletionWorker> worker;
  std::shared_ptr<Generation> generation = std::make_shared<Generation>();

  ~Configuration() { worker->Enqueue(*generation); }
};

struct Runtime {
  std::mutex mutex;
  std::shared_ptr<CompletionWorker> worker;
  std::shared_ptr<const Configuration> current;
  TraceOptions options;
  bool closing = false;

  ~Runtime() {
    std::shared_ptr<const Configuration> retired;
    {
      std::lock_guard lock(mutex);
      closing = true;
      retired = std::move(current);
    }
    retired.reset();
    if (worker)
      worker->Seal();
  }
};

Runtime& GetRuntime() {
  static Runtime runtime;
  return runtime;
}

struct Outcome {
  arrow::StatusCode code = arrow::StatusCode::OK;
  std::optional<ExtendStatusCode> detail;
  std::optional<int64_t> returned;
  bool short_read = false;
  bool abandoned = false;
};

Outcome Snapshot(arrow::StatusCode code, const arrow::StatusDetail* detail) noexcept {
  Outcome outcome;
  outcome.code = code;
  if (auto* extended = dynamic_cast<const ExtendStatusDetail*>(detail))
    outcome.detail = extended->code();
  return outcome;
}

struct SpanState : Completion {
  SpanState(const char* name, SpanAttributes attributes, ContextPtr parent, std::shared_ptr<const Configuration> config)
      : name(name),
        backend(attributes.backend),
        attributes(attributes),
        parent(std::move(parent)),
        config(std::move(config)) {
    this->attributes.backend = backend;
  }

  ~SpanState() override {
    // A synchronous lazy scope that never ran has no SDK span.
    if (!worker && span)
      Complete();
  }

  void Start(bool on_worker = false, bool completing = false) noexcept;
  void Finish(Outcome outcome, TraceTime time) noexcept;
  void Complete() noexcept override;
  void AnnotateCache(bool hit, const char* role) noexcept {
    std::lock_guard lock(mutex);
    if (!finished) {
      cache_hit = hit;
      cache_role = role;
    }
  }

  const char* name;
  const std::string backend;
  SpanAttributes attributes;
  ContextPtr parent;
  std::shared_ptr<const Configuration> config;
  std::shared_ptr<CompletionWorker> worker;
  bool background_start = false;
  ot::SpanContext identity = ot::SpanContext::GetInvalid();
  std::atomic<bool> started{false};

  private:
  std::mutex mutex;
  opentelemetry::nostd::shared_ptr<ot::Span> span;
  bool starting = false;
  bool finished = false;
  Outcome outcome;
  TraceTime start_time;
  TraceTime end_time;
  const char* cache_role = nullptr;
  bool cache_hit = false;
};

}  // namespace

struct Context {
  ot::SpanContext parent = ot::SpanContext::GetInvalid();
  std::shared_ptr<SpanState> operation;
  bool background = false;
};

namespace {

ot::SpanContext ParentOf(const ContextPtr& context, bool on_worker) noexcept {
  if (!context->operation)
    return context->parent;
  const auto& op = context->operation;
  op->Start(on_worker);
  if (!op->started.load(std::memory_order_acquire))
    return ot::SpanContext::GetInvalid();
  return op->identity.IsValid() ? op->identity : ParentOf(op->parent, on_worker);
}

void SpanState::Start(bool on_worker, bool completing) noexcept {
  if (started.load(std::memory_order_acquire))
    return;
  {
    std::lock_guard lock(mutex);
    // Start hooks can reenter Storage. Work on either flow never waits for a
    // hook running on the other flow.
    if (starting || started.load(std::memory_order_relaxed) || (finished && !on_worker))
      return;
    if (start_time == TraceTime{})
      start_time = finished ? end_time : std::chrono::steady_clock::now();
    if (background_start && !on_worker)
      return;
    if (!config)
      return;
    starting = true;
  }

  try {
    auto parent_context = ParentOf(parent, on_worker);
    if (parent_context.IsValid()) {
      ot::StartSpanOptions options;
      options.parent = parent_context;
      options.start_steady_time = start_time;
      options.start_system_time = std::chrono::system_clock::now() + (start_time - std::chrono::steady_clock::now());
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
      span = config->generation->tracer->StartSpan(
          name, opentelemetry::nostd::span<const Attribute>(values.data(), count), options);
      if (span)
        identity = span->GetContext();
    }
  } catch (...) {
    RecordFailure();
  }

  bool complete;
  {
    std::lock_guard lock(mutex);
    starting = false;
    started.store(true, std::memory_order_release);
    complete = finished;
  }
  started.notify_all();
  if (complete && !completing) {
    if (worker)
      worker->Enqueue(*this);
    else
      Complete();
  }
}

void SpanState::Finish(Outcome result, TraceTime time) noexcept {
  {
    std::lock_guard lock(mutex);
    if (finished)
      return;
    finished = true;
    outcome = result;
    end_time = time;
    if (starting)
      return;
  }

  if (worker)
    worker->Enqueue(*this);
  else
    Complete();
}

void SpanState::Complete() noexcept {
  bool needs_start;
  {
    std::lock_guard lock(mutex);
    needs_start = finished && !outcome.abandoned && !started.load(std::memory_order_relaxed);
  }
  if (needs_start)
    Start(true, true);

  opentelemetry::nostd::shared_ptr<ot::Span> completed;
  std::shared_ptr<const Configuration> retired;
  {
    std::unique_lock lock(mutex);
    // Only sealing can claim a native record while Start is still running.
    if (starting) {
      lock.unlock();
      started.wait(false, std::memory_order_acquire);
      lock.lock();
    }
    if (!finished) {
      finished = true;
      outcome.abandoned = true;
      end_time = std::chrono::steady_clock::now();
    }
    completed = std::move(span);
    retired = std::move(config);
  }
  if (!completed)
    return;

  try {
    if (cache_role) {
      completed->SetAttribute("cache.hit", cache_hit);
      completed->SetAttribute("cache.role", cache_role);
    }
    if (outcome.abandoned)
      completed->SetAttribute("storage.completion.unobserved", true);
    if (outcome.returned) {
      completed->SetAttribute("storage.returned_bytes", *outcome.returned);
      completed->SetAttribute("storage.short_read", outcome.short_read);
    }
    if (outcome.code != arrow::StatusCode::OK) {
      completed->SetStatus(ot::StatusCode::kError);
      if (outcome.detail) {
        completed->SetAttribute("error.type", ExtendStatusDetail(*outcome.detail).CodeAsString());
        completed->SetAttribute("error.retryable", DefaultRetryableForExtendStatusCode(*outcome.detail));
      } else {
        completed->SetAttribute("error.type", arrow::Status::CodeAsString(outcome.code));
      }
    }
  } catch (...) {
    RecordFailure();
  }
  ot::EndSpanOptions options;
  options.end_steady_time = end_time;
  completed->End(options);
}

struct Data final : folly::RequestData {
  explicit Data(ContextPtr value) : context(std::move(value)) {}
  bool hasCallback() override { return false; }
  const ContextPtr context;
};

void SetRequestContext(std::shared_ptr<folly::RequestContext> request) noexcept {
  try {
    folly::RequestContext::setContext(std::move(request));
  } catch (...) {
    RecordFailure();
  }
}

thread_local ContextScope* overrides = nullptr;

const void* CurrentFiber() noexcept {
  auto* manager = folly::fibers::FiberManager::getFiberManagerUnsafe();
  return manager ? manager->currentFiber() : nullptr;
}

}  // namespace

void RecordFailure() noexcept { failures.fetch_add(1, std::memory_order_relaxed); }

uint64_t GetTraceFailures() noexcept { return failures.load(std::memory_order_relaxed); }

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

bool InHooklessContext() noexcept { return ContextScope::CurrentOverride() != nullptr; }

ContextPtr Capture() noexcept {
  if (!contexts_seen.load(std::memory_order_relaxed))
    return nullptr;
  if (const auto* scope = ContextScope::CurrentOverride())
    return scope->override_context_;
  const auto* request = folly::RequestContext::try_get();
  const auto* data = request ? static_cast<const Data*>(request->getContextData(storage_key)) : nullptr;
  return data ? data->context : nullptr;
}

ContextPtr BackgroundContext(const ContextPtr& context) noexcept {
  if (!context || context->background)
    return context;
  try {
    return std::make_shared<Context>(Context{context->parent, context->operation, true});
  } catch (...) {
    RecordFailure();
    return nullptr;
  }
}

bool HasContext() noexcept { return static_cast<bool>(Capture()); }

void StartCurrent() noexcept {
  auto context = Capture();
  if (context && context->operation)
    context->operation->Start();
}

void ContextScope::AttachHookless(ContextPtr context) noexcept {
  fiber_ = CurrentFiber();
  next_override_ = overrides;
  overrides = this;
  override_context_ = std::move(context);
  hookless_ = true;
}

ContextScope::ContextScope(ContextPtr context, bool hookless) noexcept {
  if (!context && !contexts_seen.load(std::memory_order_relaxed))
    return;
  if (hookless || (context && context->background) || InHooklessContext()) {
    AttachHookless(std::move(context));
    return;
  }
  auto previous = folly::RequestContext::saveContext();
  const auto* data = previous ? static_cast<const Data*>(previous->getContextData(storage_key)) : nullptr;
  if (!context && !data)
    return;

  std::shared_ptr<folly::RequestContext> request;
  try {
    FIU_DO_ON(FIUKEY_TRACING_CONTEXT_COPY_FAIL, {
      RecordFailure();
      return;
    });
    request = previous ? folly::RequestContext::copyAsChild(*previous) : std::make_shared<folly::RequestContext>();
    request->clearContextData(storage_key);
    FIU_DO_ON(FIUKEY_TRACING_CONTEXT_ATTACH_FAIL, {
      RecordFailure();
      context.reset();
    });
    if (context)
      request->setContextData(storage_key, std::make_unique<Data>(context));
  } catch (...) {
    RecordFailure();
  }
  if (request) {
    SetRequestContext(request);
    installed_ = folly::RequestContext::try_get() == request.get();
    if (installed_)
      previous_request_ = std::move(previous);
  }
}

ContextScope::~ContextScope() {
  if (hookless_) {
    auto** link = &overrides;
    while (*link != this) link = &(*link)->next_override_;
    *link = next_override_;
  }
  if (installed_) {
    SetRequestContext(previous_request_);
    // Folly calls onUnset before swapping. A failed pre-swap hook can leave
    // the temporary request installed.
    if (folly::RequestContext::try_get() != previous_request_.get())
      SetRequestContext(previous_request_);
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
  contexts_seen.store(true, std::memory_order_relaxed);
  try {
    auto id =
        ot::SpanContext(ot::TraceId(parent.trace_id), ot::SpanId(parent.span_id), ot::TraceFlags(parent.trace_flags),
                        parent.is_remote, ot::TraceState::FromHeader(parent.tracestate));
    auto context = id.IsValid() ? std::make_shared<Context>(Context{std::move(id), nullptr}) : nullptr;
    impl_ = std::make_unique<Impl>(std::move(context));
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
    auto& runtime = GetRuntime();

    std::shared_ptr<Configuration> next;
    if (provider) {
      std::shared_ptr<CompletionWorker> worker;
      {
        std::lock_guard lock(runtime.mutex);
        if (runtime.closing)
          return TraceConfigResult::kError;
        if (!runtime.worker)
          runtime.worker = std::make_shared<CompletionWorker>();
        worker = runtime.worker;
      }
      next = std::make_shared<Configuration>(worker);
      next->generation->provider = std::move(provider);
      next->generation->tracer = next->generation->provider->GetTracer("milvus-storage", MILVUS_STORAGE_VERSION);
    }

    std::shared_ptr<const Configuration> retired;
    {
      std::lock_guard lock(runtime.mutex);
      if (runtime.closing)
        return TraceConfigResult::kError;
      if (next && (!next->worker->Register(next->generation, true) || !next->generation->tracer))
        return TraceConfigResult::kError;
      retired = std::exchange(runtime.current, std::move(next));
    }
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
  auto& runtime = GetRuntime();
  std::lock_guard lock(runtime.mutex);
  runtime.options = options;
  return TraceConfigResult::kOk;
}

struct OperationTrace::Producer {
  explicit Producer(std::shared_ptr<SpanState> state) : state(std::move(state)) {}
  ~Producer() { state->Finish({.abandoned = true}, std::chrono::steady_clock::now()); }
  const std::shared_ptr<SpanState> state;
};

OperationTrace::OperationTrace(const char* name, bool lazy, bool io, SpanAttributes attributes) noexcept
    : OperationTrace(name, lazy, io, attributes, false) {}

OperationTrace OperationTrace::Native(const char* name, bool io, SpanAttributes attributes) noexcept {
  return OperationTrace(name, false, io, attributes, true);
}

OperationTrace::OperationTrace(const char* name, bool lazy, bool io, SpanAttributes attributes, bool native) noexcept
    : context_(Capture()) {
  if (!context_)
    return;
  FIU_DO_ON(FIUKEY_TRACING_SCOPE_FAIL, {
    RecordFailure();
    return;
  });
  try {
    std::shared_ptr<const Configuration> config;
    {
      auto& runtime = GetRuntime();
      std::lock_guard lock(runtime.mutex);
      if (io && !runtime.options.io_spans)
        return;
      config = runtime.current;
    }
    if (!config) {
      context_.reset();
      return;
    }

    auto state = std::make_shared<SpanState>(name, attributes, context_, config);
    auto context = std::make_shared<Context>(Context{ot::SpanContext::GetInvalid(), state, context_->background});
    // An inline Folly continuation can settle on a native producer thread.
    if (native || lazy || context_->background || (context_->operation && context_->operation->worker)) {
      auto producer = std::make_shared<Producer>(state);
      state->worker = config->worker;
      state->background_start = context_->background;
      if (!state->worker->Register(state))
        return;
      producer_ = std::move(producer);
    }
    context_ = std::move(context);
    owns_state_ = true;
    if (!lazy)
      state->Start();
  } catch (...) {
    RecordFailure();
  }
}

void OperationTrace::Start() const noexcept {
  if (owns_state_)
    context_->operation->Start();
}

void OperationTrace::Finish(const arrow::Status& status) const noexcept {
  const auto time = std::chrono::steady_clock::now();
  if (owns_state_)
    context_->operation->Finish(Snapshot(status.code(), status.detail().get()), time);
}

void OperationTrace::FinishRead(const arrow::Status& status, int64_t returned, bool short_read) const noexcept {
  FinishRead(status.code(), status.detail().get(), returned, short_read);
}

void OperationTrace::FinishRead(arrow::StatusCode code,
                                const arrow::StatusDetail* detail,
                                int64_t returned,
                                bool short_read) const noexcept {
  const auto time = std::chrono::steady_clock::now();
  if (owns_state_) {
    auto outcome = Snapshot(code, detail);
    if (code == arrow::StatusCode::OK) {
      outcome.returned = returned;
      outcome.short_read = short_read;
    }
    context_->operation->Finish(outcome, time);
  }
}

void OperationTrace::FinishException() const noexcept {
  const auto time = std::chrono::steady_clock::now();
  if (owns_state_)
    context_->operation->Finish({.code = arrow::StatusCode::UnknownError}, time);
}

void OperationTrace::Abandon() const noexcept {
  const auto time = std::chrono::steady_clock::now();
  if (owns_state_)
    context_->operation->Finish({.abandoned = true}, time);
}

ot::SpanContext OperationTrace::span_context() const noexcept {
  return owns_state_ && context_->operation->started.load(std::memory_order_acquire) ? context_->operation->identity
                                                                                     : ot::SpanContext::GetInvalid();
}

void AnnotateCache(const ContextPtr& context, bool hit, const char* role) noexcept {
  if (context && context->operation)
    context->operation->AnnotateCache(hit, role);
}

bool WaitForNativeTracingForTest() {
  struct Barrier : Completion {
    std::promise<void> done;
    void Complete() noexcept override { done.set_value(); }
  };
  auto& runtime = GetRuntime();
  std::shared_ptr<CompletionWorker> worker;
  {
    std::lock_guard lock(runtime.mutex);
    worker = runtime.worker;
  }
  if (!worker)
    return true;
  auto barrier = std::make_shared<Barrier>();
  auto ready = barrier->done.get_future();
  if (!worker->Register(barrier))
    return false;
  worker->Enqueue(*barrier);
  return ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
}

bool CanObserve() noexcept {
  FIU_DO_ON(FIUKEY_TRACING_OBSERVE_FAIL, {
    RecordFailure();
    return false;
  });
  return true;
}

}  // namespace milvus_storage::tracing
