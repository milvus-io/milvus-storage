// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing_bridge.h"
#include "tracing/runtime.h"
namespace milvus_storage::rust_bridge::ffi {
void record_trace_bridge_failure(bool attachment) noexcept {
  tracing::RecordFailure(attachment ? tracing::TraceFailure::RustAttach : tracing::TraceFailure::RustCapture);
}
std::shared_ptr<TraceContext> capture_trace_context() {
  auto snapshot = tracing::Capture();
  if (!snapshot)
    return nullptr;
  auto context = std::make_shared<TraceContext>();
  context->context = std::move(snapshot);
  return context;
}
extern "C" void loon_storage_with_trace_context(const TraceContext* context,
                                                void (*call)(void*),
                                                void* state) noexcept {
  // The scope lives on the C++ stack for one Rust poll or task. It can mask
  // foreign Storage state even when a RequestContext copy cannot be allocated.
  tracing::ContextScope scope(context ? context->context : nullptr, true);
  tracing::StartCurrent();
  call(state);
}
}  // namespace milvus_storage::rust_bridge::ffi
