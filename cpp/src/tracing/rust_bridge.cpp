// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include "tracing_bridge.h"
#include "tracing/runtime.h"
namespace milvus_storage::rust_bridge::ffi {
std::shared_ptr<TraceContext> capture_trace_context() noexcept {
  if (auto snapshot = tracing::Capture()) {
    try {
      return std::make_shared<TraceContext>(TraceContext{std::move(snapshot)});
    } catch (...) {
      tracing::RecordFailure();
    }
  }
  return nullptr;
}
extern "C" void loon_storage_with_trace_context(const TraceContext* context,
                                                void (*call)(void*),
                                                void* state) noexcept {
  tracing::ContextScope scope(context ? context->context : nullptr);
  call(state);
}
}  // namespace milvus_storage::rust_bridge::ffi
