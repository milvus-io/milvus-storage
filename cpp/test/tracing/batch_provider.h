// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <utility>

#include <gtest/gtest.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/span_data.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>

#include "milvus-storage/tracing.h"

namespace milvus_storage::tracing::test {
namespace sdk = opentelemetry::sdk::trace;

struct BatchExport {
  std::atomic<size_t> started{0};
  std::atomic<size_t> exported{0};
  std::promise<std::thread::id> shutdown;

  void AssertHostShutdown(ProviderPtr& provider) {
    std::weak_ptr<opentelemetry::trace::TracerProvider> weak = provider;
    provider.reset();
    ASSERT_TRUE(weak.expired());
    auto thread = shutdown.get_future();
    ASSERT_EQ(thread.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_EQ(thread.get(), std::this_thread::get_id());
  }
};

class ObservedExporter final : public sdk::SpanExporter {
  public:
  explicit ObservedExporter(std::shared_ptr<BatchExport> events) : events_(std::move(events)) {}
  std::unique_ptr<sdk::Recordable> MakeRecordable() noexcept override {
    ++events_->started;
    return std::make_unique<sdk::SpanData>();
  }
  opentelemetry::sdk::common::ExportResult Export(
      const opentelemetry::nostd::span<std::unique_ptr<sdk::Recordable>>& spans) noexcept override {
    events_->exported += spans.size();
    return opentelemetry::sdk::common::ExportResult::kSuccess;
  }
  bool ForceFlush(std::chrono::microseconds) noexcept override { return true; }
  bool Shutdown(std::chrono::microseconds) noexcept override {
    // BatchSpanProcessor calls this after joining its worker.
    events_->shutdown.set_value(std::this_thread::get_id());
    return true;
  }

  private:
  std::shared_ptr<BatchExport> events_;
};

inline ProviderPtr BatchProvider(const std::shared_ptr<BatchExport>& events) {
  return std::make_shared<sdk::TracerProvider>(std::make_unique<sdk::BatchSpanProcessor>(
      std::make_unique<ObservedExporter>(events), sdk::BatchSpanProcessorOptions{}));
}
}  // namespace milvus_storage::tracing::test
