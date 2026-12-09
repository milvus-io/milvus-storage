// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>
namespace milvus_storage::tracing {
struct Context;
}
namespace milvus_storage::rust_bridge::ffi {
void record_trace_bridge_failure(bool attachment) noexcept;
struct TraceContext;
std::shared_ptr<TraceContext> capture_trace_context();
struct TraceContext {
  std::shared_ptr<const tracing::Context> context;
};
extern "C" void loon_storage_with_trace_context(const TraceContext* context, void (*call)(void*), void* state) noexcept;
}  // namespace milvus_storage::rust_bridge::ffi
