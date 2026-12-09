// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <future>
#include <folly/ScopeGuard.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/c/bridge.h>
#include <arrow/memory_pool.h>
#include <stdexcept>
#include <folly/executors/InlineExecutor.h>
#include <folly/executors/ManualExecutor.h>
#include <arrow/io/memory.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/fibers/Baton.h>
#include <folly/fibers/FiberManager.h>
#include <folly/fibers/SimpleLoopController.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/simple_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>
#include <opentelemetry/sdk/trace/samplers/parent.h>
#include <opentelemetry/sdk/trace/samplers/always_on.h>
#include "tracing/runtime.h"
#include "common/exception.h"
#include "milvus-storage/common/fiu_local.h"
#include <opentelemetry/trace/trace_state.h>
#include <opentelemetry/trace/provider.h>
#include "tracing_bridge.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_filesystem_c.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/format/paimon/paimon_format.h"
#include "milvus-storage/format/paimon/paimon_common.h"
#include "milvus-storage/writer.h"
#include "test_env.h"
#include "milvus-storage/common/extend_status.h"
#include "tracing/filesystem.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/format/parquet/folly_arrow_executor.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/filesystem/s3/s3_filesystem.h"
#include "milvus-storage/filesystem/s3/s3_filesystem_producer.h"
#include "vortex/vortex_bridge.h"
#include <cstdlib>
#include <cstdio>

namespace milvus_storage::tracing {
namespace {
namespace sdk = opentelemetry::sdk::trace;
namespace ot = opentelemetry::trace;
using Memory = opentelemetry::exporter::memory::InMemorySpanData;
auto CollectedSpans(const std::shared_ptr<Memory>& data) {
  EXPECT_TRUE(WaitForNativeTracingForTest());
  return data->GetSpans();
}
TraceParent Parent(uint8_t id) {
  TraceParent parent;
  parent.trace_id[0] = id;
  parent.span_id[0] = id;
  parent.trace_flags = 1;
  parent.is_remote = true;
  parent.tracestate = "vendor=value";
  return parent;
}
ot::TraceId ExpectedTrace(uint8_t id) {
  const auto parent = Parent(id);
  return ot::TraceId(opentelemetry::nostd::span<const uint8_t, 16>(parent.trace_id.data(), 16));
}
ot::SpanId ExpectedSpan(uint8_t id) {
  const auto parent = Parent(id);
  return ot::SpanId(opentelemetry::nostd::span<const uint8_t, 8>(parent.span_id.data(), 8));
}
ProviderPtr Provider(std::shared_ptr<Memory>& data, bool parent_based = false) {
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>(4096);
  data = exporter->GetData();
  auto processor = std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter));
  std::unique_ptr<sdk::Sampler> sampler = std::make_unique<sdk::AlwaysOnSampler>();
  if (parent_based)
    sampler = std::make_unique<sdk::ParentBasedSampler>(std::move(sampler));
  return ProviderPtr(new sdk::TracerProvider(std::move(processor), opentelemetry::sdk::resource::Resource::Create({}),
                                             std::move(sampler)));
}
class CallbackProcessor final : public sdk::SpanProcessor {
  public:
  std::function<void(const sdk::SpanData&)> start;
  std::function<void(const sdk::SpanData&)> end;
  std::function<void()> shutdown;

  std::unique_ptr<sdk::Recordable> MakeRecordable() noexcept override { return std::make_unique<sdk::SpanData>(); }
  void OnStart(sdk::Recordable& record, const ot::SpanContext&) noexcept override {
    if (start)
      start(static_cast<const sdk::SpanData&>(record));
  }
  void OnEnd(std::unique_ptr<sdk::Recordable>&& record) noexcept override {
    if (end)
      end(static_cast<const sdk::SpanData&>(*record));
  }
  bool ForceFlush(std::chrono::microseconds) noexcept override { return true; }
  bool Shutdown(std::chrono::microseconds) noexcept override {
    if (auto callback = std::exchange(shutdown, {}))
      callback();
    return true;
  }
};

class StorageTracingTest : public testing::Test {
  protected:
  void SetUp() override { ASSERT_EQ(SetTracerProvider(Provider(data)), TraceConfigResult::kOk); }
  void TearDown() override {
    EXPECT_TRUE(WaitForNativeTracingForTest());
    ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
    ASSERT_EQ(SetTraceOptions({}), TraceConfigResult::kOk);
    EXPECT_TRUE(WaitForNativeTracingForTest());
  }
  std::shared_ptr<Memory> data;
};
arrow::Status Work(const char* name = "storage.read") {
  return tracing::Run(name, [] { return arrow::Status::OK(); });
}
TEST_F(StorageTracingTest, NativeParentPreservesIdentityAndPropagationFlags) {
  const ot::SpanContext upstream(ExpectedTrace(2), ExpectedSpan(2), ot::TraceFlags(0), true,
                                 ot::TraceState::FromHeader("vendor=upstream"));
  const TraceParent parent(upstream);
  EXPECT_EQ(ot::TraceId(parent.trace_id), upstream.trace_id());
  EXPECT_EQ(ot::SpanId(parent.span_id), upstream.span_id());
  EXPECT_EQ(parent.trace_flags, 0);
  EXPECT_TRUE(parent.is_remote);
  EXPECT_EQ(parent.tracestate, "vendor=upstream");
  auto attached = AttachParent(parent);
  ASSERT_TRUE(Work().ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(2));
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(2));
}
TEST_F(StorageTracingTest, ReaderEarlyFailuresRetainSyncAndAsyncErrorSpans) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  auto reader = Reader::create(std::make_shared<ColumnGroups>(), nullptr, nullptr, properties);
  auto parent = AttachParent(Parent(1));
  for (const auto& rows : {std::vector<int64_t>{}, std::vector<int64_t>{0}}) {
    auto sync = reader->take(rows);
    EXPECT_TRUE(sync.status().IsInvalid());
    auto future = reader->take_async(rows);
    EXPECT_TRUE(std::move(future).get().status().IsInvalid());
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 4);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(span->GetAttributes().at("error.type")), "Invalid");
  }
}
#ifdef BUILD_WITH_FIU
TEST_F(StorageTracingTest, TracingFailuresPreserveResultsAndMetadataFlightProgress) {
  auto parent = AttachParent(Parent(1));
  auto before = Capture();
  const auto failures_before = GetTraceFailures();
  const auto original = arrow::Status::Invalid("original");
  for (const auto* key : {FIUKEY_TRACING_SCOPE_FAIL, FIUKEY_TRACING_CONTEXT_ATTACH_FAIL}) {
    {
      ScopedFiuFault fault(key, false);
      ASSERT_EQ(fault.enable_result(), 0);
      EXPECT_EQ(tracing::Run("failed", [&] { return original; }), original);
      EXPECT_EQ(
          std::move(RunAsync("failed.async", [&](const OperationTrace&) { return folly::makeSemiFuture(original); }))
              .get(),
          original);
      using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
      auto cache = Cache::Make();
      int calls = 0;
      auto loader = [&]() -> Cache::MetadataResult {
        ++calls;
        return original;
      };
      EXPECT_EQ(cache->get_or_open("same", loader).status(), original);
      EXPECT_EQ(cache->get_or_open("same", loader).status(), original);
      auto async_loader = [&]() { return folly::makeSemiFuture(loader()); };
      EXPECT_EQ(std::move(cache->get_or_open_async("same", async_loader)).get().status(), original);
      EXPECT_EQ(std::move(cache->get_or_open_async("same", async_loader)).get().status(), original);
      EXPECT_EQ(calls, 4);
    }
    EXPECT_EQ(Capture(), before);
    auto spans = CollectedSpans(data);
    if (std::string_view(key) == FIUKEY_TRACING_SCOPE_FAIL)
      EXPECT_TRUE(spans.empty());
    for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
  }
  EXPECT_GT(GetTraceFailures(), failures_before);
  EXPECT_TRUE(Work("restored").ok());
  EXPECT_EQ(CollectedSpans(data).size(), 1);
}
TEST_F(StorageTracingTest, FailedConfigurationPreservesProviderAndIoOption) {
  ASSERT_EQ(SetTraceOptions({false}), TraceConfigResult::kOk);
  for (const auto& fault : {std::pair{FIUKEY_TRACING_CONFIGURATION_FAIL, TraceConfigResult::kError},
                            std::pair{FIUKEY_TRACING_CONFIGURATION_OOM, TraceConfigResult::kOutOfMemory}}) {
    ScopedFiuFault injection(fault.first, false);
    ASSERT_EQ(injection.enable_result(), 0);
    EXPECT_EQ(SetTracerProvider(nullptr), fault.second);
    EXPECT_EQ(SetTraceOptions({true}), fault.second);
  }
  auto parent = AttachParent(Parent(1));
  auto file = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("a")), "test");
  EXPECT_TRUE(tracing::Run("retained provider", [&] { return file->ReadAt(0, 1); }).ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "retained provider");
}

TEST_F(StorageTracingTest, FailedContextCopyPreservesPreviousRequest) {
  auto outer = AttachParent(Parent(1));
  auto before = folly::RequestContext::saveContext();
  const auto failures = GetTraceFailures();
  ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_COPY_FAIL);
  ASSERT_EQ(fault.enable_result(), 0);
  auto failed = AttachParent(Parent(2));
  EXPECT_EQ(folly::RequestContext::saveContext(), before);
  EXPECT_GT(GetTraceFailures(), failures);
}

TEST_F(StorageTracingTest, FailedParentAttachmentMasksDeferredWorkAfterScopeExits) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  class HostData final : public folly::RequestData {
 public:
    bool hasCallback() override { return true; }
    void onUnset() override {
      if (std::exchange(throw_once, false))
        throw std::runtime_error("host onUnset");
    }
    bool throw_once = false;
  };
  const folly::RequestToken host_key("tracing-test-host");
  folly::RequestContextScopeGuard host_scope;
  auto host_data = std::make_unique<HostData>();
  auto* host = host_data.get();
  folly::RequestContext::get()->setContextData(host_key, std::move(host_data));
  auto parent = AttachParent(Parent(1));
  auto request = folly::RequestContext::saveContext();
  auto cache = Cache::Make();
  auto cache_future = folly::SemiFuture<Cache::MetadataResult>::makeEmpty();
  auto work_future = folly::SemiFuture<arrow::Status>::makeEmpty();
  {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_ATTACH_FAIL, false);
    ASSERT_EQ(fault.enable_result(), 0);
    host->throw_once = true;
    auto failed_parent = AttachParent(Parent(2));
    EXPECT_FALSE(HasContext());
    EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
    EXPECT_TRUE(host->throw_once);
    host->throw_once = false;
    cache_future = cache->get_or_open_async("key", [&] {
      EXPECT_FALSE(HasContext());
      EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
      return folly::makeSemiFuture(Cache::MetadataResult(std::make_shared<Cache::Trait::Metadata>()));
    });
    work_future = RunAsync("failed.async", [&](const OperationTrace&) {
      return folly::makeSemiFuture().deferValue([&](folly::Unit) {
        EXPECT_FALSE(HasContext());
        EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
        return Work("failed.work");
      });
    });
  }
  EXPECT_EQ(folly::RequestContext::saveContext(), request);
  EXPECT_TRUE(std::move(cache_future).get().ok());
  EXPECT_TRUE(std::move(work_future).get().ok());
  EXPECT_EQ(folly::RequestContext::saveContext(), request);
  EXPECT_TRUE(CollectedSpans(data).empty());

  ASSERT_STATUS_OK(Work("restored"));
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "restored");
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
}
TEST_F(StorageTracingTest, FailedAttachmentMaskIsFiberLocal) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  const folly::RequestToken host_key("test-fiber-host");
  folly::fibers::FiberManager manager(folly::fibers::LocalType<int>(),
                                      std::make_unique<folly::fibers::SimpleLoopController>());
  folly::fibers::Baton masked, other_finished;
  manager.addTask([&] {
    folly::RequestContextScopeGuard host_scope;
    folly::RequestContext::get()->setContextData(host_key, std::make_unique<folly::ImmutableRequestData<int>>(1));
    const auto* host = folly::RequestContext::get()->getContextData(host_key);
    auto upstream = AttachParent(Parent(1));
    auto deferred = folly::SemiFuture<arrow::Status>::makeEmpty();
    auto metadata = folly::SemiFuture<Cache::MetadataResult>::makeEmpty();
    {
      auto failed = [] {
        ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_ATTACH_FAIL);
        return AttachParent(Parent(3));
      }();
      EXPECT_FALSE(HasContext());
      deferred = RunAsync("failed.async", [&](const OperationTrace&) {
        return folly::makeSemiFuture().deferValue([&](folly::Unit) {
          EXPECT_FALSE(HasContext());
          EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
          return Work("failed.fiber.work");
        });
      });
      metadata = cache->get_or_open_async("masked", [&] {
        EXPECT_FALSE(HasContext());
        EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
        return folly::makeSemiFuture(Cache::MetadataResult(std::make_shared<Cache::Trait::Metadata>()));
      });
      masked.post();
      other_finished.wait();
      EXPECT_FALSE(HasContext());
      EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
    }
    EXPECT_TRUE(HasContext());
    EXPECT_TRUE(std::move(deferred).get().ok());
    EXPECT_TRUE(std::move(metadata).get().ok());
    EXPECT_TRUE(Work("after-mask").ok());
  });
  manager.addTask([&] {
    masked.wait();
    auto independent = AttachParent(Parent(2));
    EXPECT_FALSE(folly::RequestContext::get()->hasContextData(host_key));
    EXPECT_TRUE(Work("independent-fiber").ok());
    other_finished.post();
  });
  manager.loopUntilNoReady();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(2));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(1));
}

#endif
TEST_F(StorageTracingTest, ThrowingHostUnsetStillRestoresPreviousRequest) {
  class HostData final : public folly::RequestData {
 public:
    bool hasCallback() override { return true; }
    void onUnset() override {
      if (++attempts == 1)
        throw std::runtime_error("one-shot onUnset");
    }
    int attempts = 0;
  };
  const folly::RequestToken key("storage-test.restore-host");
  auto outside = AttachParent(Parent(1));
  auto request = folly::RequestContext::saveContext();
  auto own = std::make_unique<HostData>();
  auto* host = own.get();
  std::shared_ptr<folly::RequestContext> inner_request;
  {
    auto inside = AttachParent(Parent(2));
    folly::RequestContext::get()->setContextData(key, std::move(own));
    ASSERT_STATUS_OK(Work("inner"));
    inner_request = folly::RequestContext::saveContext();
  }
  EXPECT_EQ(host->attempts, 2);
  EXPECT_EQ(folly::RequestContext::saveContext(), request);
  EXPECT_FALSE(request->hasContextData(key));
  ASSERT_STATUS_OK(Work("outer"));
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(2));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(1));
}
TEST_F(StorageTracingTest, ParentScopeNestedMaskAndRestore) {
  static_assert(!std::is_move_constructible_v<ParentAttachment>);
  static_assert(!std::is_copy_constructible_v<ParentAttachment>);
  EXPECT_TRUE(Work().ok());
  {
    auto outer = AttachParent(Parent(1));
    EXPECT_TRUE(Work("outer").ok());
    {
      auto inner = AttachParent(Parent(2));
      EXPECT_TRUE(Work("inner").ok());
    }
    {
      auto empty = AttachParent({});
      EXPECT_TRUE(Work("masked").ok());
    }
    EXPECT_TRUE(Work("restored").ok());
  }
  EXPECT_TRUE(Work().ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 3);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(2));
  EXPECT_EQ(spans[2]->GetTraceId(), spans[0]->GetTraceId());
  EXPECT_EQ(spans[0]->GetInstrumentationScope().GetName(), "milvus-storage");
  EXPECT_EQ(spans[0]->GetSpanContext().trace_state()->ToHeader(), "vendor=value");
}
TEST_F(StorageTracingTest, NullProviderDoesNotUseGlobalProvider) {
  const auto previous = ot::Provider::GetTracerProvider();
  auto restore = folly::makeGuard([&] { ot::Provider::SetTracerProvider(previous); });
  std::shared_ptr<Memory> global_data;
  auto global = Provider(global_data);
  ot::Provider::SetTracerProvider(global);
  global->GetTracer("test")->StartSpan("global-control")->End();
  ASSERT_EQ(global_data->GetSpans().size(), 1);
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  auto scope = AttachParent(Parent(1));
  EXPECT_TRUE(Work().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
  EXPECT_TRUE(global_data->GetSpans().empty());
}
TEST_F(StorageTracingTest, NullProviderKeepsReadyFutureReady) {
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  auto scope = AttachParent(Parent(1));
  auto future = RunAsync("storage.read", [](const OperationTrace&) {
    return RunAsync("child",
                    [](const OperationTrace&) { return folly::makeSemiFuture(arrow::Status::Invalid("original")); });
  });
  EXPECT_TRUE(future.isReady());
  EXPECT_EQ(std::move(future).get(), arrow::Status::Invalid("original"));
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, ProviderShutdownCanStartWorkWithNewConfiguration) {
  auto processor = std::make_unique<CallbackProcessor>();
  std::thread worker;
  std::promise<void> finished;
  auto work_done = finished.get_future();
  processor->shutdown = [&] {
    worker = std::thread([&] {
      auto parent = AttachParent(Parent(3));
      EXPECT_TRUE(Work("shutdown-reentry").ok());
      finished.set_value();
    });
    EXPECT_EQ(work_done.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  };
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))), TraceConfigResult::kOk);
  ASSERT_EQ(SetTracerProvider(Provider(data)), TraceConfigResult::kOk);
  ASSERT_TRUE(WaitForNativeTracingForTest());
  ASSERT_TRUE(worker.joinable());
  worker.join();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "shutdown-reentry");
}

TEST_F(StorageTracingTest, TracedReadyReaderErrorNeverSubmitsToExecutor) {
  class RejectingExecutor : public folly::Executor {
 public:
    void add(folly::Func) override {
      ++submissions;
      throw std::runtime_error("unexpected submission");
    }
    int submissions = 0;
  } executor;
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto reader = Reader::create(std::make_shared<ColumnGroups>(), nullptr, nullptr,
                               std::make_shared<const Properties>(std::move(options)));
  auto parent = AttachParent(Parent(1));
  auto future = reader->get_chunk_reader_async(-1);
  ASSERT_TRUE(future.isReady());
  EXPECT_TRUE(std::move(future).via(&executor).get().status().IsInvalid());
  EXPECT_EQ(executor.submissions, 0);
}

TEST_F(StorageTracingTest, ExceptionsAreIndependentOfTracingConfiguration) {
  using Result = arrow::Result<int64_t>;
  for (int mode : {0, 1, 2, 3}) {
    ASSERT_EQ(SetTracerProvider(mode < 2 ? nullptr : Provider(data, true)), TraceConfigResult::kOk);
    auto parent = Parent(1);
    if (mode == 0)
      parent.trace_id = {};
    if (mode == 2)
      parent.trace_flags = 0;
    auto scope = AttachParent(parent);
    EXPECT_THROW((void)tracing::Run("sync", []() -> Result { throw 42; }), int);
    EXPECT_THROW((void)RunAsync("submit", [](const OperationTrace&) -> folly::SemiFuture<Result> { throw 42; }), int);
    auto ready = RunAsync("ready", [](const OperationTrace&) {
      return folly::makeSemiFuture<Result>(folly::make_exception_wrapper<std::runtime_error>("private"));
    });
    EXPECT_THROW((void)std::move(ready).get(), std::runtime_error);
    auto deferred = RunAsync("deferred", [](const OperationTrace& trace) {
      return folly::makeSemiFuture().defer(CompleteAsync(trace, [](folly::Unit) -> Result { throw 42; }));
    });
    EXPECT_THROW((void)std::move(deferred).get(), int);
    auto spans = CollectedSpans(data);
    EXPECT_EQ(spans.size(), mode == 3 ? 4 : 0);
    for (const auto& span : spans) {
      EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
      EXPECT_TRUE(span->GetDescription().empty());
    }
  }
}
TEST_F(StorageTracingTest, UnsampledParentIsNotPromotedToRoot) {
  ASSERT_EQ(SetTracerProvider(Provider(data, true)), TraceConfigResult::kOk);
  auto parent = Parent(1);
  parent.trace_flags = 0;
  auto scope = AttachParent(parent);
  OperationTrace operation("storage.read");
  EXPECT_EQ(operation.span_context().trace_id(), ExpectedTrace(1));
  EXPECT_FALSE(operation.span_context().IsSampled());
  operation.Finish(arrow::Status::OK());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, UnsampledFlagStillRespectsHostAlwaysOnSampler) {
  auto parent = Parent(1);
  parent.trace_flags = 0;
  auto scope = AttachParent(parent);
  EXPECT_TRUE(Work().ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_TRUE(spans[0]->GetSpanContext().IsSampled());
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
}
TEST_F(StorageTracingTest, ContextPresenceMasksAndRestoresWithoutChangingOtherKeys) {
  struct OtherData : folly::RequestData {
    bool hasCallback() override { return false; }
  };
  folly::RequestContextScopeGuard request_scope;
  const folly::RequestToken key("storage-test.other-key");
  auto* original = new OtherData;
  folly::RequestContext::get()->setContextData(key, std::unique_ptr<OtherData>(original));
  EXPECT_FALSE(HasContext());
  {
    auto parent = AttachParent(Parent(1));
    EXPECT_TRUE(HasContext());
    {
      ContextScope same(Capture());
      EXPECT_TRUE(HasContext());
      EXPECT_EQ(folly::RequestContext::get()->getContextData(key), original);
      folly::RequestContext::get()->clearContextData(key);
      folly::RequestContext::get()->setContextData(key, std::make_unique<OtherData>());
    }
    EXPECT_EQ(folly::RequestContext::get()->getContextData(key), original);
    {
      ContextScope masked(nullptr);
      EXPECT_FALSE(HasContext());
    }
    EXPECT_TRUE(HasContext());
  }
  EXPECT_FALSE(HasContext());
  EXPECT_EQ(folly::RequestContext::get()->getContextData(key), original);
}
TEST_F(StorageTracingTest, RustPollScopeOwnsSnapshotAndRestoresForeignParent) {
  namespace ffi = milvus_storage::rust_bridge::ffi;
  auto context = [&] {
    auto parent = AttachParent(Parent(1));
    return ffi::capture_trace_context();
  }();
  std::thread worker([&] {
    auto parent = AttachParent(Parent(2));
    ffi::loon_storage_with_trace_context(context.get(), [](void*) { EXPECT_TRUE(Work("captured").ok()); }, nullptr);
    ffi::loon_storage_with_trace_context(
        nullptr,
        [](void*) {
          EXPECT_FALSE(HasContext());
          EXPECT_TRUE(Work("masked").ok());
        },
        nullptr);
    EXPECT_TRUE(Work("restored").ok());
  });
  worker.join();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(2));
}
TEST_F(StorageTracingTest, LazyFutureCapturesParentAndProviderBeforeConsumption) {
  auto future = [&] {
    auto scope = AttachParent(Parent(1));
    return RunAsync("storage.read", [](const OperationTrace& trace) {
      std::vector<folly::SemiFuture<arrow::Status>> children;
      children.push_back(folly::makeSemiFuture()
                             .deferValue([](folly::Unit) { return Work("first"); })
                             .deferValue([](arrow::Status status) {
                               EXPECT_TRUE(status.ok());
                               return Work("second");
                             }));
      children.push_back(folly::makeSemiFuture().deferValue([](folly::Unit) { return Work("parallel"); }));
      return folly::collectAll(std::move(children)).defer(CompleteAsync(trace, [](auto results) {
        for (auto& result : results) EXPECT_TRUE(result.value().ok());
        return Work("fan_in");
      }));
    });
  }();
  EXPECT_TRUE(CollectedSpans(data).empty());
  std::shared_ptr<Memory> replacement;
  ASSERT_EQ(SetTracerProvider(Provider(replacement)), TraceConfigResult::kOk);
  folly::CPUThreadPoolExecutor executor(1);
  {
    auto scope = AttachParent(Parent(2));
    EXPECT_TRUE(std::move(future).via(&executor).get().ok());
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "storage.read");
  EXPECT_EQ(spans.front()->GetParentSpanId(), ExpectedSpan(1));
  auto children = CollectedSpans(replacement);
  ASSERT_EQ(children.size(), 4);
  for (const auto& span : children) {
    EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(span->GetParentSpanId(), spans.front()->GetSpanId());
  }
}
TEST_F(StorageTracingTest, NestedFuturesKeepExecutorAndRestoreOuterContext) {
  folly::ManualExecutor executor;
  ContextPtr outer_context;
  auto future = [&] {
    auto scope = AttachParent(Parent(1));
    return RunAsync("outer", [&](const OperationTrace& outer_trace) {
      outer_context = Capture();
      return folly::makeSemiFuture()
          .deferExValue([&](folly::Executor::KeepAlive<> outer, folly::Unit) {
            EXPECT_EQ(outer.get(), &executor);
            EXPECT_EQ(Capture(), outer_context);
            return RunAsync("inner", [&](const OperationTrace& inner_trace) {
              return folly::makeSemiFuture().deferExValue(
                  StartAsync(inner_trace, [&, outer = std::move(outer), inner_context = Capture()](
                                              folly::Executor::KeepAlive<> inner, folly::Unit) {
                    EXPECT_EQ(inner.get(), outer.get());
                    EXPECT_EQ(Capture(), inner_context);
                    EXPECT_NE(inner_context, outer_context);
                    return Work("inner_work");
                  }));
            });
          })
          .defer(CompleteAsync(outer_trace, [&](arrow::Status status) {
            EXPECT_TRUE(status.ok());
            EXPECT_EQ(Capture(), outer_context);
            return Work("outer_work");
          }));
    });
  }();

  auto consumer = AttachParent(Parent(2));
  auto consumer_context = Capture();
  auto result = std::move(future).via(&executor);
  executor.drain();
  ASSERT_TRUE(result.isReady());
  EXPECT_TRUE(std::move(result).get().ok());
  EXPECT_EQ(Capture(), consumer_context);

  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 4);
  EXPECT_EQ(spans[0]->GetName(), "inner_work");
  EXPECT_EQ(spans[1]->GetName(), "inner");
  EXPECT_EQ(spans[2]->GetName(), "outer_work");
  EXPECT_EQ(spans[3]->GetName(), "outer");
  EXPECT_EQ(spans[0]->GetParentSpanId(), spans[1]->GetSpanId());
  EXPECT_EQ(spans[1]->GetParentSpanId(), spans[3]->GetSpanId());
  EXPECT_EQ(spans[2]->GetParentSpanId(), spans[3]->GetSpanId());
}
TEST_F(StorageTracingTest, DeferredChainPropagatesSecondExecutorSubmissionFailure) {
  class SubmissionRejected : public std::runtime_error {
 public:
    using std::runtime_error::runtime_error;
  };
  class BoundedExecutor : public folly::ManualExecutor {
 public:
    void add(folly::Func task) override {
      if (++submissions == 2)
        throw SubmissionRejected("second submission rejected");
      folly::ManualExecutor::add(std::move(task));
    }
    int submissions = 0;
  } executor;
  folly::Promise<arrow::Status> pending;
  auto parent = AttachParent(Parent(1));
  auto future = RunAsync("bounded", [&](const OperationTrace& trace) {
    return folly::makeSemiFuture()
        .deferValue(Bind([&](folly::Unit) { return pending.getSemiFuture(); }))
        .defer(CompleteAsync(trace, [](arrow::Status status) {
          ADD_FAILURE() << "Rejected continuation ran";
          return status;
        }));
  });

  auto result = std::move(future).via(&executor);
  executor.drain();
  EXPECT_EQ(executor.submissions, 1);
  EXPECT_FALSE(result.isReady());
  pending.setValue(arrow::Status::OK());
  executor.drain();
  ASSERT_TRUE(result.isReady());
  try {
    const auto status = std::move(result).get();
    ADD_FAILURE() << "Expected the executor's submission exception, got " << status;
  } catch (const SubmissionRejected& error) {
    EXPECT_STREQ(error.what(), "second submission rejected");
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetStatus(), ot::StatusCode::kError);
}
TEST_F(StorageTracingTest, UnconsumedFutureDoesNotCreateWorkSpans) {
  auto scope = AttachParent(Parent(1));
  {
    auto future = RunAsync("storage.read", [](const OperationTrace& trace) {
      return folly::makeSemiFuture().defer(CompleteAsync(trace, [](folly::Unit) { return Work("storage.fs.read"); }));
    });
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, NoParentKeepsReadyFutureReady) {
  auto future =
      RunAsync("storage.read", [](const OperationTrace&) { return folly::makeSemiFuture(arrow::Status::OK()); });
  EXPECT_TRUE(future.isReady());
  EXPECT_TRUE(std::move(future).get().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, UntracedLazyFutureMasksLaterConsumerParent) {
  { auto scope = AttachParent(Parent(1)); }
  folly::ManualExecutor executor;
  folly::Promise<arrow::Status> promise;
  auto future = RunAsync("untraced", [&](const OperationTrace&) {
    return folly::makeSemiFuture()
        .deferExValue([&](folly::Executor::KeepAlive<> bound, folly::Unit) {
          EXPECT_EQ(bound.get(), &executor);
          EXPECT_FALSE(HasContext());
          EXPECT_TRUE(Work("untraced_first").ok());
          return promise.getSemiFuture();
        })
        .deferValue([](arrow::Status status) {
          EXPECT_TRUE(status.ok());
          EXPECT_FALSE(HasContext());
          return Work("untraced_second");
        });
  });

  auto consumer = AttachParent(Parent(2));
  auto consumer_context = Capture();
  auto result = std::move(future).via(&executor);
  executor.drain();
  EXPECT_FALSE(result.isReady());
  promise.setValue(arrow::Status::OK());
  executor.drain();
  ASSERT_TRUE(result.isReady());
  EXPECT_TRUE(std::move(result).get().ok());
  EXPECT_EQ(Capture(), consumer_context);
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, EmptyCapturedContextMasksLaterParent) {
  auto task = Bind([] { return Work("must_remain_untraced"); });
  auto parent = AttachParent(Parent(1));
  EXPECT_TRUE(task().ok());
  EXPECT_TRUE(Work("restored_parent").ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "restored_parent");
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
}
TEST_F(StorageTracingTest, NativeCompletionDoesNotScheduleConsumerExecutor) {
  folly::ManualExecutor executor;
  folly::Promise<arrow::Status> promise;
  std::optional<OperationTrace> completion;
  auto future =
      [&] {
        auto parent = AttachParent(Parent(1));
        return RunNativeAsync("storage.format.read", [&](OperationTrace trace) {
          completion.emplace(trace);
          return promise.getSemiFuture();
        });
      }()
          .via(&executor);
  std::thread worker([&] {
    completion->Finish(arrow::Status::OK());
    promise.setValue(arrow::Status::OK());
  });
  worker.join();
  EXPECT_TRUE(future.isReady());
  EXPECT_EQ(executor.drain(), 0);
  ASSERT_EQ(CollectedSpans(data).size(), 1);
}

TEST_F(StorageTracingTest, SameThreadFibersRestoreIndependentNestedContexts) {
  folly::fibers::FiberManager manager(std::make_unique<folly::fibers::SimpleLoopController>());
  folly::fibers::Baton a_ready, b_ready;
  manager.addTask([&] {
    auto scope = AttachParent(Parent(1));
    EXPECT_TRUE(Work("a.before").ok());
    a_ready.post();
    b_ready.wait();
    {
      auto nested = AttachParent(Parent(3));
      EXPECT_TRUE(Work("a.nested").ok());
    }
    EXPECT_TRUE(Work("a.after").ok());
  });
  manager.addTask([&] {
    a_ready.wait();
    auto scope = AttachParent(Parent(2));
    EXPECT_TRUE(Work("b").ok());
    b_ready.post();
  });
  manager.loopUntilNoReady();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 4);
  for (auto& span : spans) {
    auto expected = span->GetName() == "b" ? 2 : span->GetName() == "a.nested" ? 3 : 1;
    EXPECT_EQ(span->GetTraceId(), ExpectedTrace(expected));
  }
  EXPECT_TRUE(Work("outside").ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, FinishRacesExportExactlyOnce) {
  auto scope = AttachParent(Parent(1));
  OperationTrace operation("storage.read");
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i)
    threads.emplace_back([operation] { operation.Finish(arrow::Status::IOError("private")); });
  for (auto& thread : threads) thread.join();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetStatus(), ot::StatusCode::kError);
}
TEST_F(StorageTracingTest, ConcurrentLazyStartPublishesOneCompleteSpan) {
  auto scope = AttachParent(Parent(1));
  OperationTrace operation("storage.read", true);
  std::promise<void> start;
  auto ready = start.get_future().share();
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([operation, ready] {
      ready.wait();
      for (int j = 0; j < 50; ++j) {
        operation.Start();
      }
    });
  }
  start.set_value();
  for (auto& thread : threads) thread.join();
  operation.Finish(arrow::Status::OK());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(operation.span_context().trace_id(), ExpectedTrace(1));
}
TEST_F(StorageTracingTest, NativeFinishDuringSDKStartSettlesAfterStart) {
  auto processor = std::make_unique<CallbackProcessor>();
  std::promise<void> entered, release, ended;
  auto entered_future = entered.get_future();
  auto release_future = release.get_future();
  auto ended_future = ended.get_future();
  processor->start = [&](const sdk::SpanData& span) {
    if (span.GetName() == "native-start") {
      entered.set_value();
      release_future.wait();
    }
  };
  const auto finisher = std::this_thread::get_id();
  std::thread::id starter;
  processor->end = [&](const sdk::SpanData& span) {
    if (span.GetName() == "native-start") {
      EXPECT_NE(std::this_thread::get_id(), finisher);
      EXPECT_NE(std::this_thread::get_id(), starter);
      EXPECT_EQ(span.GetStatus(), ot::StatusCode::kError);
      ended.set_value();
    }
  };
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))), TraceConfigResult::kOk);
  auto parent = AttachParent(Parent(1));
  auto root = OperationTrace::Native("native-root");
  ContextScope scope(root.context());
  OperationTrace operation("native-start", true);
  std::jthread thread([&] {
    starter = std::this_thread::get_id();
    operation.Start();
  });
  auto unblock = folly::makeGuard([&] { release.set_value(); });
  ASSERT_EQ(entered_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  operation.Finish(arrow::Status::IOError("private"));
  EXPECT_EQ(ended_future.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
  unblock.dismiss();
  release.set_value();
  thread.join();
  EXPECT_EQ(ended_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  root.Finish(arrow::Status::OK());
  EXPECT_TRUE(WaitForNativeTracingForTest());
  EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
}

class ControlledFile final : public arrow::io::BufferReader, public NonBlockingRandomAccessFile {
  public:
  ControlledFile() : arrow::io::BufferReader(arrow::Buffer::FromString("abcd")) {}
  arrow::Future<int64_t> pending = arrow::Future<int64_t>::Make();
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t, int64_t, uint8_t* out) override {
    destination = out;
    submitted.MarkFinished();
    return pending;
  }
  uint8_t* destination = nullptr;
  arrow::Future<> submitted = arrow::Future<>::Make();
  arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(4); }
};
#ifdef BUILD_WITH_FIU
TEST_F(StorageTracingTest, FFICompletesAcceptedReadsOnceAndRejectsBeforeBorrowing) {
  class AdmittedFile final : public arrow::io::BufferReader,
                             public NonBlockingRandomAccessFile,
                             public ReadIntoProducer {
 public:
    AdmittedFile() : BufferReader(arrow::Buffer::FromString("abcd")) {}
    arrow::Future<int64_t> ReadAtAsyncInto(int64_t pos, int64_t size, uint8_t* out) override {
      auto result = arrow::Future<int64_t>::Make();
      SubmitReadInto(pos, size, out, false, result, {});
      return result;
    }
    arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(4); }
    void SubmitReadInto(int64_t, int64_t, uint8_t* out, bool, arrow::Future<int64_t> result, ReadTrace trace) override {
      result_ = std::move(result);
      trace_ = std::move(trace);
      destination = out;
    }
    void Finish() {
      *destination = 42;
      trace_.Finish(arrow::Status::OK(), 1);
      result_.MarkFinished(1);
    }
    uint8_t* destination = nullptr;
    arrow::Future<int64_t> result_;
    ReadTrace trace_;
  };
  auto raw = std::make_shared<AdmittedFile>();
  auto file = WrapFile(raw, "test");
  RandomAccessFileWrapper wrapper(file);
  const auto handle = reinterpret_cast<FileSystemReaderHandle>(&wrapper);
  uint8_t out = 0;
  int callbacks = 0;
  const auto callback = [](void* state, LoonFFIResult result, uint64_t size) {
    EXPECT_EQ(result.err_code, LOON_SUCCESS);
    EXPECT_EQ(size, 1);
    loon_ffi_free_result(&result);
    ++*static_cast<int*>(state);
    throw std::runtime_error("callback already consumed its state");
  };
  {
    ScopedFiuFault fault(FIUKEY_FFI_ASYNC_READ_CALLBACK_FAIL, false);
    ASSERT_EQ(fault.enable_result(), 0);
    auto result = loon_filesystem_reader_readat_async(handle, 0, 1, &out, false, callback, &callbacks);
    EXPECT_EQ(result.err_code, LOON_GOT_EXCEPTION);
    loon_ffi_free_result(&result);
    EXPECT_EQ(raw->destination, nullptr);
    EXPECT_EQ(callbacks, 0);
    EXPECT_EQ(out, 0);
  }
  auto parent = AttachParent(Parent(1));
  auto result = loon_filesystem_reader_readat_async(handle, 0, 1, &out, false, callback, &callbacks);
  ASSERT_EQ(result.err_code, LOON_SUCCESS);
  EXPECT_EQ(raw->destination, &out);
  EXPECT_EQ(callbacks, 0);
  raw->Finish();
  EXPECT_EQ(callbacks, 1);
  EXPECT_EQ(out, 42);
}

TEST_F(StorageTracingTest, OpaqueBatchSurvivesPartialObservationAndDroppedConsumer) {
  class BatchFile final : public arrow::io::BufferReader {
 public:
    BatchFile() : BufferReader(arrow::Buffer::FromString("abc")) {}
    using Future = arrow::Future<std::shared_ptr<arrow::Buffer>>;
    std::vector<Future> ReadManyAsync(const arrow::io::IOContext&, const std::vector<arrow::io::ReadRange>&) override {
      // Make the first registration complete inline and leave the other
      // accepted operations pending during registration.
      return {Future::MakeFinished(arrow::Buffer::FromString("a")), pending, tail};
    }
    Future pending = Future::Make();
    Future tail = Future::Make();
  };
  auto raw = std::make_shared<BatchFile>();
  auto file = WrapFile(raw, "test");
  const auto fail_second = [](const char*, int*, void** info, unsigned int*) {
    return ++*static_cast<int*>(*info) == 2 ? 1 : 0;
  };
  ASSERT_EQ(InitFiuOnce(), 0);
  int observations = 0;
  ASSERT_EQ(fiu_enable_external(FIUKEY_TRACING_OBSERVE_FAIL, 1, &observations, 0, fail_second), 0);
  auto disable = folly::makeGuard([] { FIU_DISABLE_FAULT(FIUKEY_TRACING_OBSERVE_FAIL); });
  auto parent = AttachParent(Parent(1));
  OperationTrace root("batch-root");
  ContextScope scope(root.context());
  auto futures = file->ReadManyAsync(file->io_context(), {{0, 1}, {1, 1}, {2, 1}});
  ASSERT_EQ(futures.size(), 3);
  EXPECT_EQ(observations, 3);
  futures.pop_back();
  raw->pending.MarkFinished(arrow::Buffer::FromString("b"));
  raw->tail.MarkFinished(arrow::Buffer::FromString("c"));
  EXPECT_EQ(futures[0].result().ValueOrDie()->ToString(), "a");
  EXPECT_EQ(futures[1].result().ValueOrDie()->ToString(), "b");
  root.Finish(arrow::Status::OK());
  auto spans = CollectedSpans(data);
  const auto read =
      std::find_if(spans.begin(), spans.end(), [](const auto& span) { return span->GetName() == "storage.fs.read"; });
  ASSERT_NE(read, spans.end());
  EXPECT_TRUE(opentelemetry::nostd::get<bool>((*read)->GetAttributes().at("storage.completion.unobserved")));
}

TEST_F(StorageTracingTest, SuccessfulOpenSurvivesOptionalDecorationFailures) {
  class ThrowingTypeFileSystem final : public arrow::fs::LocalFileSystem {
 public:
    std::string type_name() const override { throw std::runtime_error("optional name"); }
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string&) override {
      return raw;
    }
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo&) override {
      return raw;
    }
    std::shared_ptr<ControlledFile> raw = std::make_shared<ControlledFile>();
  };
  auto raw = std::make_shared<ThrowingTypeFileSystem>();
  FileSystemProxy fs("prefix", raw);
  for (const bool fault : {false, true}) {
    std::optional<ScopedFiuFault> injection;
    if (fault)
      injection.emplace(FIUKEY_TRACING_WRAP_FILE_FAIL, false);
    ASSERT_AND_ASSIGN(auto path, fs.OpenInputFile("key"));
    ASSERT_AND_ASSIGN(auto info, fs.OpenInputFile(arrow::fs::FileInfo("key", arrow::fs::FileType::File)));
    EXPECT_NE(dynamic_cast<NonBlockingRandomAccessFile*>(path.get()), nullptr);
    EXPECT_NE(dynamic_cast<NonBlockingRandomAccessFile*>(info.get()), nullptr);
    EXPECT_EQ(path.get() == raw->raw.get(), fault);
    EXPECT_EQ(info.get() == raw->raw.get(), fault);
  }
}
#endif

TEST_F(StorageTracingTest, DisabledIOFuturesDoNotRetainTracingContexts) {
  class PendingFile final : public arrow::io::BufferReader {
 public:
    PendingFile() : arrow::io::BufferReader(arrow::Buffer::FromString("abcd")) {}
    arrow::Future<std::shared_ptr<arrow::Buffer>> pending = arrow::Future<std::shared_ptr<arrow::Buffer>>::Make();
    arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext&, int64_t, int64_t) override {
      return pending;
    }
    std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> ReadManyAsync(
        const arrow::io::IOContext&, const std::vector<arrow::io::ReadRange>& ranges) override {
      return std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>>(ranges.size(), pending);
    }
  };
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  auto raw = std::make_shared<PendingFile>();
  auto file = WrapFile(raw, "test");
  std::weak_ptr<const Context> captured;
  std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> futures;
  {
    auto parent = AttachParent(Parent(1));
    OperationTrace operation("storage.read");
    ContextScope scope(operation.context());
    captured = operation.context();
    futures = file->ReadManyAsync(file->io_context(), {{0, 1}, {1, 1}});
    futures.push_back(file->ReadAsync(file->io_context(), 0, 2));
    futures.push_back(Observe(raw->pending, operation));
  }
  // Only tracing callbacks could retain this context: the source future has no
  // context of its own. Disabled reads return it without completion observers.
  EXPECT_TRUE(captured.expired());
  ASSERT_EQ(SetTracerProvider(Provider(data)), TraceConfigResult::kOk);
  auto foreign = AttachParent(Parent(2));
  raw->pending.MarkFinished(arrow::Buffer::FromString("ab"));
  for (const auto& future : futures) {
    ASSERT_TRUE(future.result().ok());
    EXPECT_EQ((*future.result())->size(), 2);
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, NativeIOFinishesAfterDroppedFutureAndPreservesCapability) {
  auto raw = std::make_shared<ControlledFile>();
  auto file = WrapFile(raw, "test");
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async, nullptr);
  uint8_t out[4];
  {
    auto scope = AttachParent(Parent(1));
    auto unused = async->ReadAtAsyncInto(0, 4, out);
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
  std::thread callback([&] {
    auto scope = AttachParent(Parent(2));
    raw->pending.MarkFinished(2);
  });
  callback.join();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(spans[0]->GetAttributes().at("storage.returned_bytes")), 2);
  auto sync = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abcd")), "test");
  EXPECT_EQ(dynamic_cast<NonBlockingRandomAccessFile*>(sync.get()), nullptr);
}
TEST_F(StorageTracingTest, IOOverloadsErrorAndDisabledSwitch) {
  auto file = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abcd")), "test");
  auto scope = AttachParent(Parent(1));
  char out[4];
  EXPECT_TRUE(file->ReadAt(0, 2, out).ok());
  EXPECT_TRUE(file->ReadAt(0, 2).ok());
  EXPECT_TRUE(file->ReadAsync(file->io_context(), 0, 2).result().ok());
  auto futures = file->ReadManyAsync(file->io_context(), {{0, 1}, {1, 1}});
  for (auto& future : futures) EXPECT_TRUE(future.result().ok());
  EXPECT_FALSE(file->ReadAt(-1, 2).ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 5);
  // Native completion order can differ from I/O order.
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [](const auto& span) { return span->GetStatus() == ot::StatusCode::kError; }),
            1);
  ASSERT_EQ(SetTraceOptions({false}), TraceConfigResult::kOk);
  EXPECT_TRUE(tracing::Run("storage.read", [&] { return file->ReadAt(0, 2); }).ok());
  spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.read");
}
TEST_F(StorageTracingTest, ArrowExecutorUsesOperationContextOnForeignSubmissionThread) {
  folly::CPUThreadPoolExecutor pool(1);
  auto executor = [&] {
    auto scope = AttachParent(Parent(1));
    return parquet::MakeFollyArrowExecutor(folly::getKeepAliveToken(&pool)).ValueOrDie();
  }();
  std::promise<void> done;
  std::thread callback([&] {
    auto scope = AttachParent(Parent(2));
    EXPECT_TRUE(executor
                    ->Spawn([&] {
                      EXPECT_TRUE(Work().ok());
                      done.set_value();
                    })
                    .ok());
  });
  done.get_future().get();
  callback.join();
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
}
TEST_F(StorageTracingTest, ArrowExecutorRejectsInlineExecutorFromFuture) {
  auto scope = AttachParent(Parent(1));
  auto future = RunAsync("inline", [](const OperationTrace& trace) {
    return folly::makeSemiFuture().deferExValue(
        StartAsync(trace, [](folly::Executor::KeepAlive<> executor, folly::Unit) {
          return parquet::MakeFollyArrowExecutor(std::move(executor)).status();
        }));
  });
  auto status = std::move(future).via(&folly::InlineExecutor::instance()).get();
  EXPECT_TRUE(status.IsInvalid()) << status;
  EXPECT_EQ(status.message(), "Parquet async reads require a non-inline Folly executor");
}
TEST_F(StorageTracingTest, DeferredParquetSpanStartsBeforeFailedOpen) {
  class FailingFileSystem final : public arrow::fs::LocalFileSystem {
 public:
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string&) override {
      EXPECT_TRUE(span_started);
      entered = std::chrono::steady_clock::now();
      return arrow::Status::IOError("test open");
    }
    bool span_started = false;
    TraceTime entered;
  };
  auto fs = std::make_shared<FailingFileSystem>();
  auto processor = std::make_unique<CallbackProcessor>();
  TraceTime span_ended;
  processor->start = [fs](const sdk::SpanData& span) {
    if (span.GetName() == "storage.format.open")
      fs->span_started = true;
  };
  processor->end = [&](const sdk::SpanData& span) {
    if (span.GetName() == "storage.format.open") {
      EXPECT_EQ(span.GetStatus(), ot::StatusCode::kError);
      span_ended = std::chrono::steady_clock::now();
    }
  };
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))), TraceConfigResult::kOk);
  auto properties = std::make_shared<const api::Properties>();
  auto reader = std::make_shared<parquet::ParquetFormatReader>(fs, "missing", properties, std::vector<std::string>{},
                                                               std::function<std::string(const std::string&)>{});
  auto parent = AttachParent(Parent(1));
  { auto discarded = reader->open_async(); }
  EXPECT_FALSE(fs->span_started);
  folly::CPUThreadPoolExecutor executor(1);
  EXPECT_TRUE(reader->open_async().via(&executor).get().IsIOError());
  ASSERT_TRUE(WaitForNativeTracingForTest());
  EXPECT_TRUE(fs->span_started);
  EXPECT_NE(fs->entered, TraceTime{});
  EXPECT_GE(span_ended, fs->entered);
}

TEST_F(StorageTracingTest, CacheAnnotatesCallerAfterPublishingLeaderAndFollowerResults) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  auto metadata = std::make_shared<Cache::Trait::Metadata>();
  folly::Promise<Cache::MetadataResult> source;
  folly::ManualExecutor executor;

  auto open = [&](uint8_t id, const Cache::AsyncMetadataLoader& load) {
    auto parent = AttachParent(Parent(id));
    return RunAsync("cache caller",
                    [&](const OperationTrace& trace) {
                      return cache->get_or_open_async("key", load)
                          .defer(CompleteAsync(trace, [cache](Cache::MetadataResult result) -> Cache::MetadataResult {
                            ARROW_RETURN_NOT_OK(result.status());
                            EXPECT_EQ(cache->get("key"), *result);
                            return result;
                          }));
                    })
        .via(&executor);
  };
  auto leader = open(1, [&] { return source.getSemiFuture(); });
  executor.drain();
  auto fail_load = [] {
    ADD_FAILURE() << "follower loaded metadata";
    return folly::makeSemiFuture(Cache::MetadataResult(arrow::Status::Invalid("duplicate load")));
  };
  auto follower = open(2, fail_load);
#ifdef BUILD_WITH_FIU
  int callbacks = 0;
  auto without_span =
      [&] {
        ScopedFiuFault fault(FIUKEY_TRACING_SCOPE_FAIL, false);
        EXPECT_EQ(fault.enable_result(), 0);
        return open(4, fail_load);
      }()
          .thenValue([&](Cache::MetadataResult result) {
            ++callbacks;
            return result;
          });
#endif
  executor.drain();
  ASSERT_FALSE(leader.isReady());
  ASSERT_FALSE(follower.isReady());
  source.setValue(metadata);
  executor.drain();
  ASSERT_TRUE(leader.isReady());
  ASSERT_TRUE(follower.isReady());
  EXPECT_EQ(std::move(leader).get().ValueOrDie(), metadata);
  EXPECT_EQ(std::move(follower).get().ValueOrDie(), metadata);
#ifdef BUILD_WITH_FIU
  ASSERT_TRUE(without_span.isReady());
  EXPECT_EQ(std::move(without_span).get().ValueOrDie(), metadata);
  EXPECT_EQ(callbacks, 1);
#endif

  auto parent = AttachParent(Parent(3));
  auto hit = tracing::Run("cache caller", [&] {
    return cache->get_or_open("key", []() -> Cache::MetadataResult {
      ADD_FAILURE() << "cache hit loaded metadata";
      return arrow::Status::Invalid("duplicate load");
    });
  });
  EXPECT_EQ(hit.ValueOrDie(), metadata);
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 3);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetName(), "cache caller");
    const bool hit = span->GetTraceId() == ExpectedTrace(3);
    const bool leader = span->GetTraceId() == ExpectedTrace(1);
    const auto& attributes = span->GetAttributes();
    EXPECT_EQ(opentelemetry::nostd::get<bool>(attributes.at("cache.hit")), hit);
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("cache.role")), hit      ? "hit"
                                                                                   : leader ? "leader"
                                                                                            : "follower");
  }
}

TEST_F(StorageTracingTest, AsyncCacheStartsCallerBeforeSameKeyReentry) {
  using namespace milvus_storage::api;
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  const auto dir = GetTestBasePath("storage-tracing-reentrant-cache");
  ASSERT_STATUS_OK(CreateTestDir(fs, dir));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("parquet", schema));
  auto writer = Writer::create(dir, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  const auto& file = groups->at(0)->files.at(0);

  auto cache = Cache::Make();
  const auto key = Cache::Trait::cache_key(file);
  std::atomic<int> loads{0};
  auto load = [&] {
    ++loads;
    return Cache::Trait::load_metadata_async(file, properties, {});
  };
  Cache::MetadataPtr nested_metadata;
  folly::CPUThreadPoolExecutor executor(2);
  auto processor = std::make_unique<CallbackProcessor>();
  processor->start = [&](const sdk::SpanData& span) {
    if (span.GetName() != "reentrant cache caller")
      return;
    auto nested = folly::makeTryWith(
        [&] { return cache->get_or_open_async(key, load).via(&executor).get(std::chrono::seconds(5)); });
    ASSERT_FALSE(nested.hasException()) << nested.exception().what();
    ASSERT_AND_ASSIGN(nested_metadata, std::move(nested).value());
  };
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))), TraceConfigResult::kOk);

  auto parent = AttachParent(Parent(1));
  auto pending = RunAsync("reentrant cache caller", [&](const OperationTrace& trace) {
    return cache->get_or_open_async(key, load).defer(CompleteAsync(
        trace, [](Cache::MetadataResult result) -> arrow::Result<std::shared_ptr<::parquet::FileMetaData>> {
          ARROW_ASSIGN_OR_RAISE(auto metadata, std::move(result));
          return metadata->payload.parquet_metadata;
        }));
  });
  EXPECT_EQ(loads.load(), 0);
  ASSERT_AND_ASSIGN(auto footer, std::move(pending).via(&executor).get(std::chrono::seconds(15)));
  ASSERT_NE(nested_metadata, nullptr);
  ASSERT_NE(footer, nullptr);
  EXPECT_EQ(footer, nested_metadata->payload.parquet_metadata);
  EXPECT_EQ(footer->num_rows(), batch->num_rows());
  EXPECT_EQ(cache->get(key), nested_metadata);
  EXPECT_EQ(loads.load(), 1);
  ASSERT_STATUS_OK(DeleteTestDir(fs, dir));
}

TEST_F(StorageTracingTest, CacheLoaderDoesNotWaitForReentrantSdkHook) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  auto metadata = std::make_shared<Cache::Trait::Metadata>();
  auto entered = std::make_shared<std::promise<void>>();
  auto start = entered->get_future();
  auto processor = std::make_unique<CallbackProcessor>();
  processor->start = [cache, metadata, entered](const sdk::SpanData& span) {
    if (span.GetName() != "storage.fs.read")
      return;
    entered->set_value();
    auto result = cache->get_or_open("key", []() -> Cache::MetadataResult {
      ADD_FAILURE() << "cache hook loaded metadata";
      return arrow::Status::Invalid("duplicate load");
    });
    EXPECT_EQ(result.ValueOrDie(), metadata);
  };
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))), TraceConfigResult::kOk);
  auto parent = AttachParent(Parent(1));
  auto file = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abc")), "test");
  ASSERT_AND_ASSIGN(auto result, cache->get_or_open("key", [&]() -> Cache::MetadataResult {
    ARROW_RETURN_NOT_OK(file->ReadAt(0, 1));
    EXPECT_EQ(start.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    return metadata;
  }));
  EXPECT_EQ(result, metadata);
  EXPECT_TRUE(WaitForNativeTracingForTest());
}

thread_local std::function<void()>* context_watcher = nullptr;

void WatchContext(const std::shared_ptr<folly::RequestContext>&, const std::shared_ptr<folly::RequestContext>&) {
  if (context_watcher)
    (*context_watcher)();
}

TEST_F(StorageTracingTest, MetadataFlightMakesProgressWithSynchronousContextWatcher) {
  static const bool registered = [] {
    folly::RequestContext::addSetContextWatcher(WatchContext);
    return true;
  }();
  ASSERT_TRUE(registered);
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  auto metadata = std::make_shared<Cache::Trait::Metadata>();
  auto parent = AttachParent(Parent(1));
  auto request = folly::RequestContext::saveContext();
  auto file = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abc")), "test");
  int calls = 0;
  int loads = 0;
  std::function<void()> reenter = [&] {
    ++calls;
    EXPECT_EQ(cache
                  ->get_or_open("key",
                                []() -> Cache::MetadataResult {
                                  ADD_FAILURE() << "watcher must see the published load";
                                  return arrow::Status::Invalid("duplicate load");
                                })
                  .ValueOrDie(),
              metadata);
  };
  context_watcher = &reenter;
  auto disarm = folly::makeGuard([] { context_watcher = nullptr; });
  ASSERT_AND_ASSIGN(auto loaded, cache->get_or_open("key", [&]() -> Cache::MetadataResult {
    ++loads;
    ARROW_RETURN_NOT_OK(file->ReadAt(0, 1));
    return metadata;
  }));
  EXPECT_EQ(loaded, metadata);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(loads, 1);
  folly::RequestContext::setContext(folly::RequestContext::copyAsChild(*request));
  EXPECT_EQ(calls, 1);
  folly::RequestContext::setContext(std::move(request));
}

TEST_F(StorageTracingTest, UncachedPaimonMetadataFailureIsObservedAtLoader) {
  PaimonFormat format;
  auto parent = AttachParent(Parent(1));
  const api::ColumnGroupFile file{"missing", 0, 1, {}};
  auto result = format.create_reader(nullptr, file, std::make_shared<const api::Properties>(), {}, {});
  EXPECT_TRUE(result.status().IsInvalid());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "storage.format.open");
  EXPECT_EQ(spans.front()->GetStatus(), ot::StatusCode::kError);
}

TEST_F(StorageTracingTest, PaimonCloneReusesUncachedMetadataWithoutNewLoadSpan) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  auto path = GetTestBasePath("storage-tracing-paimon-clone");
  ASSERT_STATUS_OK(CreateTestDir(fs, path));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("vortex", schema));
  auto writer = Writer::create(path, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  auto file = groups->at(0)->files.at(0);
  file.Set(kPropertyMetadata, fmt::format(R"({{"read_path":"{}","data_format":"vortex","record_count":{}}})",
                                          paimon::kDirectFileReadPath, batch->num_rows()));
  PaimonFormat format;
  auto parent = AttachParent(Parent(1));
  ASSERT_AND_ASSIGN(auto reader, format.create_reader(schema, file, properties, {}, {}));
  auto spans = CollectedSpans(data);
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [](const auto& span) {
                            return span->GetName() == "storage.format.open" &&
                                   opentelemetry::nostd::get<std::string>(span->GetAttributes().at("storage.format")) ==
                                       "paimon";
                          }),
            1);
  ASSERT_TRUE(reader->clone_reader().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
  ASSERT_STATUS_OK(DeleteTestDir(fs, path));
}

#ifdef BUILD_WITH_FIU
TEST_F(StorageTracingTest, TakeAssemblyKeepsNegativeSnapshotAfterAttachmentFailure) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  const auto path = GetTestBasePath("storage-tracing-negative-assembly");
  ASSERT_STATUS_OK(CreateTestDir(fs, path));
  const auto cleanup = folly::makeGuard([&] { EXPECT_TRUE(DeleteTestDir(fs, path).ok()); });
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("parquet", schema));
  auto writer = Writer::create(path, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  auto reader = Reader::create(groups, schema, nullptr, properties);
  auto ambient = AttachParent(Parent(1));
  auto read = [&] {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_ATTACH_FAIL, false);
    EXPECT_EQ(fault.enable_result(), 0);
    auto failed = AttachParent(Parent(2));
    EXPECT_FALSE(HasContext());
    return reader->take_async({0, 3, 7}, 2);
  }();
  ASSERT_FALSE(read.isReady());
  EXPECT_TRUE(HasContext());
  folly::CPUThreadPoolExecutor executor(2);
  ASSERT_AND_ASSIGN(auto table, std::move(read).via(&executor).get());
  EXPECT_EQ(table->num_rows(), 3);
  for (const auto& span : CollectedSpans(data)) {
    EXPECT_NE(span->GetName(), "storage.assemble");
  }
}
#endif

TEST_F(StorageTracingTest, SharedReaderConcurrentReadsKeepTheirOwnTrace) {
  using namespace milvus_storage::api;
  for (const std::string format : {"parquet", "vortex"}) {
    Properties options;
    ASSERT_STATUS_OK(InitTestProperties(options));
    // Force both operations to perform physical reads. With shared Vortex
    // metadata, a small file may already be satisfied by the leader's reads.
    ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
    auto properties = std::make_shared<const Properties>(std::move(options));
    ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
    auto path = GetTestBasePath("storage-tracing-" + format);
    ASSERT_STATUS_OK(CreateTestDir(fs, path));
    ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
    ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
    auto writer = Writer::create(path, schema, std::move(policy), properties);
    ASSERT_STATUS_OK(writer->write(batch));
    ASSERT_AND_ASSIGN(auto groups, writer->close());
    auto reader = Reader::create(groups, schema, nullptr, properties);
    folly::CPUThreadPoolExecutor executor(2);
    auto make_read = [&](uint8_t id) {
      auto scope = AttachParent(Parent(id));
      return reader->take_async({0, 3, 7}, 2);
    };
    auto first = make_read(1).via(&executor);
    auto second = make_read(2).via(&executor);
    ASSERT_AND_ASSIGN(auto first_table, std::move(first).get());
    ASSERT_TRUE(std::move(second).get().ok());
    auto spans = CollectedSpans(data);
    int roots[2] = {0, 0};
    int reads[2] = {0, 0};
    int format_reads[2] = {0, 0};
    for (auto& span : spans) {
      const int index = span->GetTraceId() == ExpectedTrace(1) ? 0 : 1;
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(index + 1));
      if (span->GetParentSpanId() == ExpectedSpan(index + 1))
        ++roots[index];
      if (span->GetName() == "storage.fs.read")
        ++reads[index];
      if (span->GetName() == "storage.format.read")
        ++format_reads[index];
      EXPECT_NE(span->GetStatus(), ot::StatusCode::kError);
    }
    EXPECT_EQ(roots[0], 1) << format;
    EXPECT_EQ(roots[1], 1) << format;
    EXPECT_GT(reads[0], 0) << format;
    EXPECT_GT(reads[1], 0) << format;
    EXPECT_GT(format_reads[0], 0) << format;
    EXPECT_GT(format_reads[1], 0) << format;
#ifdef BUILD_WITH_FIU
    {
      ScopedFiuFault fault(FIUKEY_TRACING_SCOPE_FAIL, false);
      ASSERT_EQ(fault.enable_result(), 0);
      int callbacks = 0;
      auto faulted = make_read(3).via(&executor).thenValue([&](arrow::Result<std::shared_ptr<arrow::Table>> result) {
        ++callbacks;
        return result;
      });
      ASSERT_AND_ASSIGN(auto actual, std::move(faulted).get());
      EXPECT_TRUE(actual->Equals(*first_table));
      EXPECT_EQ(callbacks, 1);
      EXPECT_TRUE(CollectedSpans(data).empty());
    }
#endif
    ASSERT_STATUS_OK(DeleteTestDir(fs, path));
  }
}
TEST_F(StorageTracingTest, VortexSharedDefaultAndAlternateDriversReadDataWithoutARequestParent) {
  using namespace milvus_storage::api;
  struct ReadCounts {
    std::atomic<int> reads{0};
    std::atomic<int> traced{0};
    std::atomic<int> opens{0};
  };
  class RecordingFile final : public arrow::io::RandomAccessFile {
 public:
    RecordingFile(std::shared_ptr<arrow::Buffer> bytes, ReadCounts& counts)
        : file_(std::move(bytes)), counts_(counts) {}
    arrow::Status Close() override { return file_.Close(); }
    bool closed() const override { return file_.closed(); }
    arrow::Result<int64_t> Tell() const override { return file_.Tell(); }
    arrow::Status Seek(int64_t position) override { return file_.Seek(position); }
    arrow::Result<int64_t> GetSize() override { return file_.GetSize(); }
    arrow::Result<int64_t> Read(int64_t size, void* out) override { return file_.Read(size, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t size) override { return file_.Read(size); }
    arrow::Result<int64_t> ReadAt(int64_t offset, int64_t size, void* out) override {
      ++counts_.reads;
      if (HasContext())
        ++counts_.traced;
      return file_.ReadAt(offset, size, out);
    }

 private:
    arrow::io::BufferReader file_;
    ReadCounts& counts_;
  };
  class RecordingFS final : public arrow::fs::LocalFileSystem {
 public:
    explicit RecordingFS(std::shared_ptr<arrow::Buffer> bytes) : bytes_(std::move(bytes)) {}
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo&) override {
      ++counts.opens;
      return WrapFile(std::make_shared<RecordingFile>(bytes_, counts), "test-vortex");
    }
    ReadCounts counts;

 private:
    std::shared_ptr<arrow::Buffer> bytes_;
  };
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  auto path = GetTestBasePath("storage-tracing-cached-vortex");
  ASSERT_STATUS_OK(CreateTestDir(fs, path));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("vortex", schema));
  auto writer = Writer::create(path, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  const auto& object = groups->at(0)->files.at(0);
  ASSERT_AND_ASSIGN(auto uri, StorageUri::Parse(object.path));
  ASSERT_AND_ASSIGN(auto raw, fs->OpenInputFile(uri.key));
  ASSERT_AND_ASSIGN(auto file_size, raw->GetSize());
  ASSERT_AND_ASSIGN(auto bytes, raw->ReadAt(0, file_size));
  const auto footer_size = object.Get<uint64_t>(kPropertyFooterSize);

  // Each case uses a fresh file instance to require a physical segment read
  // even if Vortex caches the first segment used by the preceding case.
  for (const bool alternate : {false, true}) {
    SCOPED_TRACE(alternate);
    const vortex::ffi::CoalescingWindow window{1024ULL * 1024, alternate ? 8ULL * 1024 * 1024 : 1024ULL * 1024};
    auto recording_fs = std::make_shared<RecordingFS>(bytes);
    FileSystemWrapper wrapper(recording_fs);
    std::unique_ptr<vortex::VortexFile> file;
    {
      auto opener = AttachParent(Parent(1));
      ASSERT_AND_ASSIGN(file, vortex::VortexFile::OpenUnique(reinterpret_cast<uint8_t*>(&wrapper), uri.key, file_size,
                                                             footer_size, false));
      ASSERT_AND_ASSIGN(auto open_view, file->CreateScanBuilder(window));
    }
    auto opened = CollectedSpans(data);
    EXPECT_TRUE(std::any_of(opened.begin(), opened.end(), [](const auto& span) {
      return span->GetName() == "storage.fs.read" && span->GetTraceId() == ExpectedTrace(1);
    }));
    auto& counts = recording_fs->counts;
    ASSERT_EQ(counts.opens.load(), alternate ? 2 : 1);
    const int reads_before = counts.reads.load();
    const int traced_before = counts.traced.load();
    {
      auto subscriber = AttachParent(Parent(2));
      OperationTrace logical("storage.format.read");
      ContextScope logical_scope(logical.context());
      ASSERT_AND_ASSIGN(auto scan, file->CreateScanBuilder(window));
      scan.WithRowRange(0, 1);
      ASSERT_AND_ASSIGN(auto stream, std::move(scan).IntoStream());
      ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
      ASSERT_AND_ASSIGN(auto result, batches->Next());
      ASSERT_NE(result, nullptr);
      EXPECT_EQ(result->num_rows(), 1);
      logical.Finish(arrow::Status::OK());
    }
    EXPECT_EQ(counts.opens.load(), alternate ? 2 : 1);
    EXPECT_GT(counts.reads.load(), reads_before);
    EXPECT_EQ(counts.traced.load(), traced_before);
    auto read = CollectedSpans(data);
    ASSERT_EQ(read.size(), 1);
    EXPECT_EQ(read[0]->GetTraceId(), ExpectedTrace(2));
    EXPECT_EQ(read[0]->GetName(), "storage.format.read");
  }
  ASSERT_STATUS_OK(DeleteTestDir(fs, path));
}

TEST_F(StorageTracingTest, VortexPrivateZoneMapReadsBelongToFormatOpen) {
  using namespace milvus_storage::api;
  using Cache = FormatReaderMetadataCache<vortex::VortexFormatReader>;
  struct PhysicalReads {
    std::atomic<int64_t> requests{0}, requested{0}, returned{0}, traced{0}, data_requests{0};
    std::promise<std::function<void()>> pending_data_read;
  };
  class RecordingFile final : public arrow::io::RandomAccessFile,
                              public NonBlockingRandomAccessFile,
                              public ReadIntoProducer {
 public:
    RecordingFile(std::shared_ptr<arrow::io::RandomAccessFile> file, std::shared_ptr<PhysicalReads> reads)
        : file_(std::move(file)), reads_(std::move(reads)) {}

    arrow::Status Close() override { return file_->Close(); }
    bool closed() const override { return file_->closed(); }
    arrow::Result<int64_t> Tell() const override { return file_->Tell(); }
    arrow::Status Seek(int64_t position) override { return file_->Seek(position); }
    arrow::Result<int64_t> GetSize() override { return file_->GetSize(); }
    arrow::Result<int64_t> Read(int64_t size, void* out) override { return file_->Read(size, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t size) override { return file_->Read(size); }
    arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(GetSize()); }

    arrow::Future<int64_t> ReadAtAsyncInto(int64_t offset, int64_t size, uint8_t* out) override {
      auto completion = arrow::Future<int64_t>::Make();
      SubmitReadInto(offset, size, out, false, completion, {});
      return completion;
    }

    void SubmitReadInto(int64_t offset,
                        int64_t size,
                        uint8_t* out,
                        bool exact,
                        arrow::Future<int64_t> completion,
                        ReadTrace trace) override {
      ++reads_->requests;
      reads_->requested += size;
      if (trace.enabled())
        ++reads_->traced;
      auto finish = [this, offset, size, out, completion = std::move(completion), trace = std::move(trace)]() mutable {
        auto result = file_->ReadAt(offset, size, out);
        if (result.ok())
          reads_->returned += *result;
        trace.Finish(result);
        completion.MarkFinished(std::move(result));
      };
      // The non-exact requests begin after the footer opens and include the ZoneMaps.
      if (!exact && ++reads_->data_requests == 1) {
        reads_->pending_data_read.set_value(std::move(finish));
        return;
      }
      finish();
    }

 private:
    std::shared_ptr<arrow::io::RandomAccessFile> file_;
    std::shared_ptr<PhysicalReads> reads_;
  };
  class RecordingFS final : public arrow::fs::LocalFileSystem {
 public:
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(
        const arrow::fs::FileInfo& info) override {
      ARROW_ASSIGN_OR_RAISE(auto file, arrow::fs::LocalFileSystem::OpenInputFile(info.path()));
      return WrapFile(std::make_shared<RecordingFile>(std::move(file), reads), "test-vortex");
    }
    std::shared_ptr<PhysicalReads> reads = std::make_shared<PhysicalReads>();
  };

  Properties options;
  ASSERT_EQ(SetValue(options, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, "2"), std::nullopt);
  ASSERT_EQ(SetValue(options, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, "true"), std::nullopt);
  ASSERT_EQ(SetValue(options, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
  auto properties = std::make_shared<const Properties>(std::move(options));
  auto fs = std::make_shared<arrow::fs::LocalFileSystem>();
  auto dir = GetTestBasePath("storage-tracing-vortex-zones");
  ASSERT_STATUS_OK(fs->CreateDir(dir));
  const auto path = dir + "/zones.vortex";
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto values, CreateTestData(schema));
  // A large footer keeps ZoneMap segments outside the default tail read.
  auto names = schema->field_names();
  for (auto& name : names) name.append(32 * 1024, 'x');
  ASSERT_AND_ASSIGN(auto batch, values->RenameColumns(names));
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs, batch->schema(), path, properties));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto object, writer->Close());
  ASSERT_GT(object.Get<uint64_t>(kPropertyFooterSize), 64 * 1024);
  const auto file_size = object.Get<uint64_t>(kPropertyFileSize);

  folly::CPUThreadPoolExecutor executor(1);
  for (uint64_t hint : {0, 1}) {
    SCOPED_TRACE(hint);
    object.Set(kPropertyFooterSize, hint);
    const auto key = Cache::Trait::cache_key(object);
    auto cache = Cache::Make();
    auto recording_fs = std::make_shared<RecordingFS>();
    auto reads = recording_fs->reads;
    auto pending = reads->pending_data_read.get_future();
    auto reader = std::make_shared<vortex::VortexFormatReader>(recording_fs, batch->schema(), path, properties,
                                                               std::vector<std::string>{}, file_size, hint);
    auto new_metadata = std::make_shared<Cache::Trait::Metadata>();
    auto open = [&] {
      auto scope = AttachParent(Parent(1));
      return cache->get_or_open_async(key, [reader, new_metadata] {
        return reader->open_async().deferValue([reader, new_metadata](arrow::Status status) -> Cache::MetadataResult {
          ARROW_RETURN_NOT_OK(status);
          ARROW_ASSIGN_OR_RAISE(new_metadata->row_group_infos, reader->get_chunk_metadatas());
          return new_metadata;
        });
      });
    }();
    auto foreign = AttachParent(Parent(2));
    auto loading = std::move(open).via(&executor);
    ASSERT_EQ(pending.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_FALSE(loading.isReady());
    EXPECT_FALSE(cache->get(key).has_value());
    pending.get()();
    ASSERT_AND_ASSIGN(auto metadata, std::move(loading).get());
    ASSERT_FALSE(metadata->row_group_infos.empty());
    EXPECT_NE(metadata->row_group_infos.front().column_statistics, nullptr);
    auto spans = CollectedSpans(data);
    const sdk::SpanData* leader = nullptr;
    const sdk::SpanData* consume = nullptr;
    std::vector<const sdk::SpanData*> physical;
    for (const auto& span : spans) {
      if (span->GetName() == "storage.format.open")
        leader = span.get();
      else if (span->GetName() == "storage.format.read")
        consume = span.get();
      else if (span->GetName() == "storage.fs.read")
        physical.push_back(span.get());
    }
    ASSERT_NE(leader, nullptr);
    ASSERT_NE(consume, nullptr);
    EXPECT_EQ(leader->GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(leader->GetParentSpanId(), ExpectedSpan(1));
    EXPECT_EQ(consume->GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(consume->GetParentSpanId(), leader->GetSpanId());
    EXPECT_EQ(physical.size(), reads->requests.load());
    for (const auto* span : physical) {
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
      EXPECT_EQ(span->GetParentSpanId(), leader->GetSpanId());
    }
    int64_t requested = 0;
    int64_t returned = 0;
    for (const auto* span : physical) {
      requested += opentelemetry::nostd::get<int64_t>(span->GetAttributes().at("storage.requested_bytes"));
      returned += opentelemetry::nostd::get<int64_t>(span->GetAttributes().at("storage.returned_bytes"));
    }
    EXPECT_EQ(requested, reads->requested.load());
    EXPECT_EQ(returned, reads->returned.load());
    EXPECT_GT(reads->data_requests.load(), 0);
    EXPECT_EQ(reads->traced.load(), reads->requests.load());

    // A subscriber reuses the opened file and must cause a neutral segment read.
    ASSERT_AND_ASSIGN(auto hit, cache->get_or_open(key, [] {
      return Cache::MetadataResult(arrow::Status::Invalid("expected cache hit"));
    }));
    EXPECT_EQ(hit, metadata);
    const auto requests = reads->requests.load();
    const auto traced = reads->traced.load();
    ASSERT_AND_ASSIGN(auto cached_reader, reader->clone_reader());
    ASSERT_AND_ASSIGN(auto result, cached_reader->take({0, 3, 7}));
    EXPECT_EQ(result->num_rows(), 3);
    EXPECT_GT(reads->requests.load(), requests);
    EXPECT_EQ(reads->traced.load(), traced);
    for (auto& span : CollectedSpans(data)) EXPECT_EQ(span->GetTraceId(), ExpectedTrace(2));
  }
  ASSERT_STATUS_OK(fs->DeleteDir(dir));
}

TEST_F(StorageTracingTest, UnconsumedReaderFuturesDoNotCreateWorkSpans) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  auto path = GetTestBasePath("storage-tracing-lazy-reader");
  ASSERT_STATUS_OK(CreateTestDir(fs, path));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("parquet", schema));
  auto writer = Writer::create(path, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  auto reader = Reader::create(groups, schema, nullptr, properties);
  // Initialize outside tracing so chunk planning can run without any I/O.
  ASSERT_AND_ASSIGN(auto chunk_reader, reader->get_chunk_reader(0));
  {
    auto scope = AttachParent(Parent(1));
    auto take = reader->take_async({0, 3, 7});
    auto chunks = chunk_reader->get_chunks_async({0});
    auto open = reader->get_chunk_reader_async(0);
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
  // The same deferred read still starts under the entry parent when consumed
  // later, even if the consumer has activated another request.
  auto future = [&] {
    auto scope = AttachParent(Parent(1));
    return reader->take_async({0, 3, 7});
  }();
  folly::CPUThreadPoolExecutor executor(1);
  {
    auto scope = AttachParent(Parent(2));
    auto result = std::move(future).via(&executor).get();
    ASSERT_TRUE(result.ok()) << result.status();
  }
  auto spans = CollectedSpans(data);
  ASSERT_FALSE(spans.empty());
  for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
  ASSERT_STATUS_OK(DeleteTestDir(fs, path));
}
TEST_F(StorageTracingTest, DisabledProviderSnapshotRemainsDisabledAfterInjection) {
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  auto future = [&] {
    auto scope = AttachParent(Parent(1));
    return RunAsync("storage.read", [](const OperationTrace&) {
      return folly::makeSemiFuture().deferValue([](folly::Unit) { return Work("child"); });
    });
  }();
  ASSERT_EQ(SetTracerProvider(Provider(data)), TraceConfigResult::kOk);
  auto consumer = AttachParent(Parent(2));
  EXPECT_TRUE(std::move(future).get().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, PreservesStorageErrorClassificationWithoutExportingMessages) {
  auto scope = AttachParent(Parent(1));
  auto error = MakeExtendError(ExtendStatusCode::StorageTransientTimeout, "secret object path");
  auto result = tracing::Run("storage.read", [&] { return error; });
  EXPECT_EQ(result, error);
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  const auto& attrs = spans[0]->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("error.type")),
            ExtendStatusDetail::UnwrapStatus(error)->CodeAsString());
  EXPECT_TRUE(opentelemetry::nostd::get<bool>(attrs.at("error.retryable")));
  EXPECT_TRUE(spans[0]->GetDescription().empty());
}
TEST_F(StorageTracingTest, InlineIOFailureIsObserved) {
  auto raw = std::make_shared<ControlledFile>();
  raw->pending = arrow::Future<int64_t>::MakeFinished(arrow::Status::IOError("private"));
  auto file = WrapFile(raw, "test");
  auto scope = AttachParent(Parent(1));
  uint8_t out[4];
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  EXPECT_FALSE(async->ReadAtAsyncInto(0, 4, out).result().ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetStatus(), ot::StatusCode::kError);
}
TEST_F(StorageTracingTest, SynchronousExceptionsPropagateAndEndSpans) {
  auto scope = AttachParent(Parent(1));
  EXPECT_THROW((void)tracing::Run("status", []() -> arrow::Status { throw std::runtime_error("private path"); }),
               std::runtime_error);
  EXPECT_THROW((void)tracing::Run("result", []() -> arrow::Result<int64_t> { throw 42; }), int);
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
    EXPECT_TRUE(span->GetDescription().empty());
    EXPECT_EQ(span->GetAttributes().count("storage.completion.unobserved"), 0);
  }
}

TEST_F(StorageTracingTest, AsyncSubmissionAndDeferredExceptionsPropagate) {
  using Result = arrow::Result<int64_t>;
  auto scope = AttachParent(Parent(1));
  EXPECT_THROW(
      (void)RunAsync("submission",
                     [](const OperationTrace&) -> folly::SemiFuture<Result> { throw std::runtime_error("private"); }),
      std::runtime_error);
  auto submission_spans = CollectedSpans(data);
  ASSERT_EQ(submission_spans.size(), 1);
  EXPECT_EQ(submission_spans[0]->GetStatus(), ot::StatusCode::kError);
  auto deferred = RunAsync("deferred", [](const OperationTrace& trace) {
    return folly::makeSemiFuture().defer(CompleteAsync(trace, [](folly::Unit) -> Result { throw 42; }));
  });
  EXPECT_TRUE(CollectedSpans(data).empty());
  EXPECT_THROW((void)std::move(deferred).get(), int);
  EXPECT_THROW(
      (void)RunNativeAsync(
          "native", [](OperationTrace) -> folly::SemiFuture<arrow::Status> { throw std::runtime_error("private"); }),
      std::runtime_error);
  auto ready = RunNativeAsync("ready", [](OperationTrace) {
    return folly::makeSemiFuture<Result>(folly::make_exception_wrapper<std::runtime_error>("private"));
  });
  EXPECT_TRUE(ready.isReady());
  EXPECT_THROW((void)std::move(ready).get(), std::runtime_error);
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 3);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
    EXPECT_EQ(span->GetAttributes().count("storage.completion.unobserved"), 0);
  }
}

class ThrowingFile final : public arrow::io::RandomAccessFile, public NonBlockingRandomAccessFile {
  public:
  arrow::Status Close() override { return arrow::Status::OK(); }
  bool closed() const override { return false; }
  arrow::Result<int64_t> Tell() const override { return 0; }
  arrow::Status Seek(int64_t) override { return arrow::Status::OK(); }
  arrow::Result<int64_t> GetSize() override { return 4; }
  arrow::Result<int64_t> Read(int64_t, void*) override { return arrow::Status::NotImplemented("test"); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t) override { return arrow::Status::NotImplemented("test"); }
  arrow::Result<int64_t> ReadAt(int64_t, int64_t, void*) override { throw std::runtime_error("private"); }
  arrow::Future<int64_t> ReadAtAsyncInto(int64_t, int64_t, uint8_t*) override { throw 42; }
  arrow::Future<int64_t> GetSizeAsync() override { throw std::runtime_error("private"); }
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext&) override {
    throw std::runtime_error("private");
  }
  std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> ReadManyAsync(
      const arrow::io::IOContext&, const std::vector<arrow::io::ReadRange>&) override {
    throw 42;
  }
};

TEST_F(StorageTracingTest, FileSubmissionExceptionsPropagateAndEndSpans) {
  auto file = WrapFile(std::make_shared<ThrowingFile>(), "test");
  auto scope = AttachParent(Parent(1));
  uint8_t out[4];
  EXPECT_THROW((void)file->ReadAt(0, 4, out), std::runtime_error);
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async, nullptr);
  EXPECT_THROW((void)async->ReadAtAsyncInto(0, 4, out), int);
  EXPECT_THROW((void)async->GetSizeAsync(), std::runtime_error);
  EXPECT_THROW((void)file->ReadMetadataAsync(file->io_context()), std::runtime_error);
  EXPECT_THROW((void)file->ReadManyAsync(file->io_context(), {{0, 1}, {1, 2}}), int);
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 5);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
    EXPECT_EQ(span->GetAttributes().count("storage.completion.unobserved"), 0);
  }
}

TEST_F(StorageTracingTest, NativeAbandonmentSettlesWhilePropagationStillOwnsContext) {
  ContextPtr propagation;
  {
    auto parent = AttachParent(Parent(1));
    auto trace = OperationTrace::Native("abandoned");
    propagation = trace.context();
    auto source = arrow::Future<int64_t>::Make();
    (void)Observe(std::move(source), trace);
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_TRUE(opentelemetry::nostd::get<bool>(spans[0]->GetAttributes().at("storage.completion.unobserved")));
  EXPECT_EQ(spans[0]->GetName(), "abandoned");
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  ASSERT_NE(propagation, nullptr);
}

TEST_F(StorageTracingTest, ReplacingProviderRetiresAfterNativeEndAndAllowsReentry) {
  auto processor = std::make_unique<CallbackProcessor>();
  auto ended = std::make_shared<std::promise<std::thread::id>>();
  auto retired = std::make_shared<std::promise<std::thread::id>>();
  auto end_thread = ended->get_future();
  auto retirement_thread = retired->get_future();
  auto replacement = Provider(data);
  processor->end = [ended, replacement](const sdk::SpanData& span) {
    EXPECT_EQ(span.GetName(), "old");
    EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
    EXPECT_EQ(SetTracerProvider(replacement), TraceConfigResult::kOk);
    ended->set_value(std::this_thread::get_id());
  };
  processor->shutdown = [retired] { retired->set_value(std::this_thread::get_id()); };
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))), TraceConfigResult::kOk);
  auto parent = AttachParent(Parent(1));
  auto trace = OperationTrace::Native("old");
  auto propagation = trace.context();
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  EXPECT_EQ(retirement_thread.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
  EXPECT_TRUE(Work("disabled").ok());
  std::jthread thread([&] { trace.Finish(arrow::Status::OK()); });
  const auto producer = thread.get_id();
  thread.join();
  ASSERT_EQ(end_thread.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  ASSERT_EQ(retirement_thread.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  const auto actual_end_thread = end_thread.get();
  EXPECT_NE(actual_end_thread, producer);
  EXPECT_EQ(retirement_thread.get(), actual_end_thread);
  EXPECT_TRUE(Work("replacement").ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "replacement");
  ASSERT_NE(propagation, nullptr);
}

TEST_F(StorageTracingTest, UnknownSizeParquetOpenCapturesHeadSubmission) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  auto path = GetTestBasePath("storage-tracing-unknown-size");
  ASSERT_STATUS_OK(CreateTestDir(fs, path));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("parquet", schema));
  auto writer = Writer::create(path, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  for (auto& group : *groups)
    for (auto& file : group->files) file.Set(kPropertyFileSize, 0);
  auto reader = Reader::create(groups, schema, nullptr, properties);
  folly::CPUThreadPoolExecutor executor(1);
  {
    auto parent = AttachParent(Parent(1));
    ASSERT_TRUE(reader->get_chunk_reader_async(0).via(&executor).get().ok());
  }
  auto spans = CollectedSpans(data);
  size_t heads = 0;
  for (const auto& span : spans) {
    if (span->GetName() == "storage.fs.head") {
      ++heads;
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
    }
  }
  EXPECT_GT(heads, 0);
  ASSERT_STATUS_OK(DeleteTestDir(fs, path));
}

TEST_F(StorageTracingTest, NativeS3HeadPreservesParentAndDefersExport) {
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  ArrowFileSystemConfig config;
  ASSERT_STATUS_OK(S3FileSystemProducer(config).InitS3());
  auto options = S3Options::FromAccessKey("fixture", "fixture-secret");
  options.scheme = "http";
  options.region = "us-east-1";
  options.endpoint_override = endpoint;
  options.cloud_provider = "aws";
  options.use_crt = true;
  ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("bucket/root/slow"));
  auto native = std::dynamic_pointer_cast<NonBlockingRandomAccessFile>(file);
  ASSERT_NE(native, nullptr);
  {
    auto parent = AttachParent(Parent(1));
    auto size = native->GetSizeAsync();
    ASSERT_TRUE(size.Wait(5));
    ASSERT_AND_ASSIGN(auto bytes, size.result());
    EXPECT_EQ(bytes, 6);
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.backend.request");
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(spans[0]->GetAttributes().at("storage.operation")), "head");
}

TEST_F(StorageTracingTest, NativeS3ReadCompletesWhileExporterBlocks) {
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  ASSERT_STATUS_OK(S3FileSystemProducer(ArrowFileSystemConfig{}).InitS3());
  auto options = S3Options::FromAccessKey("fixture", "fixture-secret");
  options.scheme = "http";
  options.region = "us-east-1";
  options.endpoint_override = endpoint;
  options.cloud_provider = "aws";
  options.use_crt = true;
  ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
  ASSERT_AND_ASSIGN(auto raw, fs->OpenInputFile("bucket/root/slow"));
  auto file = WrapFile(std::move(raw), "s3-crt");
  auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(native, nullptr);
  auto parent = AttachParent(Parent(1));
  auto processor = std::make_unique<CallbackProcessor>();
  struct Gate {
    std::promise<void> entered;
    std::promise<void> resume;
    std::atomic<bool> blocked{false};
    std::thread::id thread;
  };
  auto gate = std::make_shared<Gate>();
  auto entered = gate->entered.get_future();
  auto resume = gate->resume.get_future().share();
  auto release = folly::makeGuard([gate] { gate->resume.set_value(); });
  processor->end = [gate, resume](const sdk::SpanData& span) {
    if (span.GetName() == "storage.fs.read" && !gate->blocked.exchange(true)) {
      gate->thread = std::this_thread::get_id();
      gate->entered.set_value();
      resume.wait();
    }
  };
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>();
  data = exporter->GetData();
  std::vector<std::unique_ptr<sdk::SpanProcessor>> processors;
  processors.push_back(std::move(processor));
  processors.push_back(std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter)));
  ASSERT_EQ(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processors)))), TraceConfigResult::kOk);

  uint8_t bytes[3]{};
  auto borrowed = native->ReadAtAsyncInto(0, 3, bytes);
  auto callback_thread = std::make_shared<std::promise<std::thread::id>>();
  auto callback = callback_thread->get_future();
  borrowed.AddCallback(
      [callback_thread](const arrow::Result<int64_t>&) { callback_thread->set_value(std::this_thread::get_id()); });
  ASSERT_EQ(entered.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  ASSERT_TRUE(borrowed.Wait(5));
  ASSERT_EQ(callback.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  const auto borrowed_published = std::chrono::system_clock::now().time_since_epoch();
  EXPECT_NE(callback.get(), gate->thread);

  // The worker is still blocked in OnEnd when a second read returns.
  auto owned = file->ReadAsync(file->io_context(), 3, 3);
  ASSERT_TRUE(owned.Wait(5));
  EXPECT_EQ(borrowed.result().ValueOrDie(), 3);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(bytes), 3), "abc");
  ASSERT_AND_ASSIGN(auto owned_buffer, owned.result());
  EXPECT_EQ(owned_buffer->ToString(), "def");
  const auto owned_published = std::chrono::system_clock::now().time_since_epoch();
  release.dismiss();
  gate->resume.set_value();

  auto spans = CollectedSpans(data);
  int reads = 0;
  int gets = 0;
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
    const auto& attrs = span->GetAttributes();
    if (span->GetName() == "storage.fs.read") {
      ++reads;
      EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.returned_bytes")), 3);
      const auto offset = opentelemetry::nostd::get<int64_t>(attrs.at("storage.offset"));
      EXPECT_TRUE(offset == 0 || offset == 3);
      EXPECT_LE(span->GetStartTime().time_since_epoch() + span->GetDuration(),
                offset == 0 ? borrowed_published : owned_published);
    } else if (span->GetName() == "storage.backend.request") {
      ++gets;
      EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("storage.operation")), "get");
    }
  }
  EXPECT_EQ(reads, 2);
  EXPECT_EQ(gets, 2);
}

TEST_F(StorageTracingTest, NativeS3OwnedReadClampsToEOFPublishedDuringAllocation) {
  class PausingPool final : public arrow::ProxyMemoryPool {
 public:
    PausingPool() : ProxyMemoryPool(arrow::default_memory_pool()) {}
    arrow::Status Allocate(int64_t size, int64_t alignment, uint8_t** out) override {
      if (size > 0) {
        allocating.MarkFinished();
        if (!published.Wait(5)) {
          return arrow::Status::IOError("size publication timed out");
        }
      }
      return ProxyMemoryPool::Allocate(size, alignment, out);
    }
    arrow::Future<> allocating = arrow::Future<>::Make();
    arrow::Future<> published = arrow::Future<>::Make();
  };
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  ASSERT_STATUS_OK(S3FileSystemProducer(ArrowFileSystemConfig{}).InitS3());
  auto options = S3Options::FromAccessKey("fixture", "fixture-secret");
  options.scheme = "http";
  options.region = "us-east-1";
  options.endpoint_override = endpoint;
  options.cloud_provider = "aws";
  options.use_crt = true;
  ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
  for (const bool traced : {false, true}) {
    SCOPED_TRACE(traced);
    PausingPool pool;
    ASSERT_AND_ASSIGN(auto raw, fs->OpenInputFile("bucket/root/slow"));
    auto file = WrapFile(std::move(raw), "s3-crt");
    auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(native, nullptr);
    std::jthread publisher([&] {
      if (pool.allocating.Wait(5)) {
        auto size = native->GetSizeAsync();
        if (size.Wait(5) && size.result().ok() && *size.result() == 6) {
          pool.published.MarkFinished();
          return;
        }
      }
      ADD_FAILURE() << "HEAD did not publish the expected object size";
    });
    auto parent = AttachParent(traced ? Parent(1) : TraceParent{});
    auto read = file->ReadAsync(arrow::io::IOContext(&pool), 6, 8);
    ASSERT_TRUE(read.Wait(5));
    ASSERT_AND_ASSIGN(auto returned, read.result());
    EXPECT_EQ(returned->size(), 0);
  }
}

TEST_F(StorageTracingTest, ExceptionStatusPreservesDetailsAndAllocationClassification) {
  const std::runtime_error ordinary("original diagnostic");
  const std::invalid_argument invalid("invalid option");
  const std::bad_alloc allocation;
  auto status = detail::ExceptionStatus("submit", &ordinary);
  EXPECT_TRUE(status.IsUnknownError());
  EXPECT_NE(status.message().find("original diagnostic"), std::string::npos);
  EXPECT_TRUE(detail::ExceptionStatus("configure", &invalid).IsInvalid());
  EXPECT_TRUE(detail::ExceptionStatus("configure", &allocation).IsOutOfMemory());
}

TEST_F(StorageTracingTest, NativeCompletionRacesExportExactlyOnce) {
  auto parent = AttachParent(Parent(1));
  auto trace = OperationTrace::Native("native-race");
  std::vector<std::jthread> finishers;
  for (size_t i = 0; i < 16; ++i) finishers.emplace_back([trace] { trace.Finish(arrow::Status::OK()); });
  finishers.clear();
  EXPECT_EQ(CollectedSpans(data).size(), 1);
}

// Its producer is released after the library's function-local runtime.
OperationTrace live_at_exit;

TEST_F(StorageTracingTest, RuntimeSealsLiveNativeSpansBeforeLateProducerRelease) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        auto processor = std::make_unique<CallbackProcessor>();
        auto finished = std::make_shared<bool>(false);
        processor->end = [finished](const sdk::SpanData& span) {
          *finished =
              span.GetName() == "live at exit" && span.GetAttributes().contains("storage.completion.unobserved");
        };
        processor->shutdown = [finished] {
          if (*finished)
            std::fputs("sealed native span\n", stderr);
        };
        if (SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))) != TraceConfigResult::kOk)
          std::_Exit(2);
        auto parent = AttachParent(Parent(1));
        live_at_exit = OperationTrace::Native("live at exit");
        std::exit(0);
      },
      testing::ExitedWithCode(0), "sealed native span");
}

}  // namespace
}  // namespace milvus_storage::tracing
