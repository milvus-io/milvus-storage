// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "talon/tracing_bridge.h"
#include "rust-bridge/talon/talon_bridge.h"
#include "tracing/runtime.h"
#include <algorithm>
#include <chrono>
#include <opentelemetry/trace/trace_state.h>
#include "milvus-storage/common/fiu_local.h"

namespace milvus_storage::talon::ffi {
namespace ot = opentelemetry::trace;
namespace {
using Clock = std::chrono::steady_clock;
opentelemetry::nostd::string_view View(rust::Str value) { return {value.data(), value.size()}; }
opentelemetry::nostd::string_view View(const rust::String& value) { return {value.data(), value.size()}; }
TraceCarrier Carrier(const ot::SpanContext& context) {
  TraceCarrier carrier;
  const auto trace = context.trace_id();
  const auto span = context.span_id();
  std::copy(trace.Id().begin(), trace.Id().end(), carrier.trace_id.begin());
  std::copy(span.Id().begin(), span.Id().end(), carrier.span_id.begin());
  carrier.flags = context.trace_flags().flags();
  carrier.remote = context.IsRemote();
  carrier.state = context.trace_state()->ToHeader();
  return carrier;
}
ot::SpanContext Context(const TraceCarrier& carrier, bool remote) {
  return ot::SpanContext(ot::TraceId(carrier.trace_id), ot::SpanId(carrier.span_id), ot::TraceFlags(carrier.flags),
                         remote, ot::TraceState::FromHeader(View(carrier.state)));
}
opentelemetry::common::AttributeValue Value(const SpanAttribute& value) {
  switch (value.kind) {
    case 0:
      return value.boolean;
    case 1:
      return value.integer;
    case 2:
      return value.floating;
    default:
      return View(value.text);
  }
}
class Attributes final : public opentelemetry::common::KeyValueIterable {
  public:
  explicit Attributes(rust::Slice<const SpanAttribute> values) : values_(values) {}
  size_t size() const noexcept override { return values_.size(); }
  bool ForEachKeyValue(
      opentelemetry::nostd::function_ref<bool(opentelemetry::nostd::string_view, opentelemetry::common::AttributeValue)>
          callback) const noexcept override {
    for (const auto& value : values_) {
      if (!callback(View(value.key), Value(value)))
        return false;
    }
    return true;
  }

  private:
  rust::Slice<const SpanAttribute> values_;
};

struct TalonSpanEnd final : tracing::TraceCompletionNode {
  explicit TalonSpanEnd(std::shared_ptr<TalonTrace> trace) : trace(std::move(trace)) {}
  void CompletePending() noexcept override {
    std::unique_ptr<TalonSpanEnd> owner(this);
    span->End(options);
  }

  std::shared_ptr<TalonTrace> trace;
  opentelemetry::nostd::shared_ptr<ot::Span> span;
  ot::EndSpanOptions options;
};
}  // namespace
struct TalonSpan {
  TalonSpan(std::shared_ptr<TalonTrace> trace, uint64_t start_ns, Clock::time_point start_steady)
      : trace(std::move(trace)),
        start_ns(start_ns),
        start_steady(start_steady),
        completion(std::make_unique<TalonSpanEnd>(this->trace)) {}
  ~TalonSpan() {
    if (completion && span) {
      ot::EndSpanOptions options;
      options.end_steady_time = Clock::now();
      End(options);
    }
  }
  void End(const ot::EndSpanOptions& options) const noexcept {
    if (completion) {
      completion->span = span;
      completion->options = options;
      tracing::ExternalCompletions(*trace)->Enqueue(completion.release());
    }
  }

  std::shared_ptr<TalonTrace> trace;  // Retain this request's provider through completion.
  opentelemetry::nostd::shared_ptr<ot::Span> span;
  uint64_t start_ns;
  Clock::time_point start_steady;
  mutable std::unique_ptr<TalonSpanEnd> completion;
};
std::shared_ptr<TalonTrace> capture_talon_trace() noexcept { return tracing::CaptureExternalTrace(); }
TraceCarrier talon_trace_parent(const TalonTrace& trace) { return Carrier(tracing::ExternalParent(trace)); }
bool talon_trace_can_record(const TalonTrace& trace) noexcept {
  return static_cast<bool>(tracing::ExternalCompletions(trace));
}
std::shared_ptr<TalonSpan> start_talon_span(const std::shared_ptr<TalonTrace>& trace,
                                            rust::Str name,
                                            uint8_t kind,
                                            const TraceCarrier& parent,
                                            uint64_t start_ns,
                                            rust::Slice<const SpanAttribute> attributes) noexcept {
  if (!trace || !talon_trace_can_record(*trace))
    return nullptr;
  try {
    // W3C marks every carrier remote. Keep the original parent's remote bit
    // and treat SDK children as local when invoking the host sampler.
    const auto original = tracing::ExternalParent(*trace);
    const bool remote = original.IsRemote() && original.trace_id() == ot::TraceId(parent.trace_id) &&
                        original.span_id() == ot::SpanId(parent.span_id);
    auto parent_context = Context(parent, remote);
    if (!parent_context.IsValid())
      return nullptr;
    ot::StartSpanOptions options;
    options.parent = parent_context;
    options.kind = kind == 1 ? ot::SpanKind::kClient : ot::SpanKind::kInternal;
    const auto start_system = std::chrono::system_clock::time_point(std::chrono::nanoseconds(start_ns));
    const auto start_steady = Clock::now() - (std::chrono::system_clock::now() - start_system);
    options.start_system_time = start_system;
    options.start_steady_time = start_steady;
    FIU_DO_ON(FIUKEY_TRACING_TALON_SPAN_OOM, { throw std::bad_alloc(); });
    auto span = std::make_shared<TalonSpan>(trace, start_ns, start_steady);
    span->span = tracing::StartExternalSpan(*trace, View(name), Attributes(attributes), options);
    return span->span ? span : nullptr;
  } catch (const std::exception& error) {
    tracing::RecordFailure(tracing::TraceFailure::Create, &error);
  } catch (...) {
    tracing::RecordFailure(tracing::TraceFailure::Create);
  }
  return nullptr;
}
TraceCarrier talon_span_context(const TalonSpan& span) { return Carrier(span.span->GetContext()); }
void finish_talon_span(const TalonSpan& span,
                       rust::Str name,
                       uint8_t status,
                       uint64_t end_ns,
                       rust::Slice<const SpanAttribute> attributes) {
  span.span->UpdateName(View(name));
  for (const auto& value : attributes) span.span->SetAttribute(View(value.key), Value(value));
  // Talon reports sanitized outcome labels; do not export business error text.
  if (status != 0)
    span.span->SetStatus(status == 1 ? ot::StatusCode::kOk : ot::StatusCode::kError);
  ot::EndSpanOptions options;
  options.end_steady_time =
      span.start_steady + std::chrono::nanoseconds(end_ns > span.start_ns ? end_ns - span.start_ns : 0);
  span.End(options);
}
}  // namespace milvus_storage::talon::ffi
