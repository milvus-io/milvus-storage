// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <opentelemetry/trace/span_context.h>
#include <opentelemetry/trace/tracer_provider.h>

namespace milvus_storage::tracing {

struct TraceParent {
  TraceParent() = default;
  explicit TraceParent(const opentelemetry::trace::SpanContext& upstream);
  std::array<uint8_t, 16> trace_id{};
  std::array<uint8_t, 8> span_id{};
  uint8_t trace_flags = 0;
  std::string tracestate;
  bool is_remote = false;
};

using ProviderPtr = opentelemetry::nostd::shared_ptr<opentelemetry::trace::TracerProvider>;

enum class TraceConfigResult { kOk, kOutOfMemory, kError };
// Storage starts and ends spans on its calling, executor, and I/O completion
// threads. Use a non-blocking processor such as BatchSpanProcessor. Processor
// callbacks and Folly RequestContext watchers must return normally without
// reentering Storage. Processors that block on synchronous export are unsupported.
//
// Storage retains only the tracer from GetTracer("milvus-storage", MILVUS_STORAGE_VERSION).
// Replacing or clearing the provider affects new Storage spans and Talon requests.
// In-flight spans and submitted Talon requests keep their original tracer.
// Destroying the SDK provider shuts down its BatchSpanProcessor on the host
// thread. Later completions are dropped without joining the worker again.
// If custom tracers or spans depend on their provider, the host must keep it
// alive until all work and callbacks using it are quiescent.
// Clear the provider and quiesce all Storage work before unloading the library.
// To collect filesystem spans, configure the provider and enable I/O spans
// before creating or caching filesystems. Existing undecorated filesystems
// stay undecorated after configuration changes.
TraceConfigResult SetTracerProvider(ProviderPtr provider) noexcept;

struct TraceOptions {
  // Controls filesystem decoration at creation and span emission on existing decorators.
  bool io_spans = true;
};
TraceConfigResult SetTraceOptions(const TraceOptions& options) noexcept;

// Monotonic count of failures in optional tracing work.
uint64_t GetTraceFailures() noexcept;

class ParentAttachment {
  public:
  ~ParentAttachment();
  ParentAttachment(const ParentAttachment&) = delete;
  ParentAttachment& operator=(const ParentAttachment&) = delete;

  private:
  explicit ParentAttachment(const TraceParent& parent) noexcept;
  friend ParentAttachment AttachParent(const TraceParent& parent) noexcept;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Attach a Storage parent for the current execution flow. Destroy the
// attachment on that flow in stack order. An invalid parent masks an outer one.
[[nodiscard]] ParentAttachment AttachParent(const TraceParent& parent) noexcept;

}  // namespace milvus_storage::tracing
