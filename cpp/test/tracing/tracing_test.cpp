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

namespace milvus_storage::tracing {
namespace {
namespace sdk = opentelemetry::sdk::trace;
namespace ot = opentelemetry::trace;
using Memory = opentelemetry::exporter::memory::InMemorySpanData;
std::shared_ptr<TraceCompletionQueue> CompletionQueue() {
  static auto queue = std::make_shared<TraceCompletionQueue>();
  return queue;
}
TraceScope AttachTestParent(const TraceParent& parent) { return AttachParent(parent, CompletionQueue()); }
auto CollectedSpans(const std::shared_ptr<Memory>& data) {
  CompletionQueue()->Drain();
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
  void SetUp() override { ASSERT_STATUS_OK(SetTracerProvider(Provider(data))); }
  void TearDown() override {
    CompletionQueue()->Drain();
    ASSERT_STATUS_OK(SetTracerProvider(nullptr));
    ASSERT_STATUS_OK(SetTraceOptions({}));
  }
  std::shared_ptr<Memory> data;
};
arrow::Status Work(const char* name = "storage.read") {
  return tracing::Run(name, [] { return arrow::Status::OK(); });
}
TEST_F(StorageTracingTest, NativeAttributesReachSamplerAndPreserveTypes) {
  class AttributeSampler final : public sdk::Sampler {
 public:
    sdk::SamplingResult ShouldSample(const ot::SpanContext& parent,
                                     ot::TraceId,
                                     opentelemetry::nostd::string_view,
                                     ot::SpanKind,
                                     const opentelemetry::common::KeyValueIterable& attributes,
                                     const ot::SpanContextKeyValueIterable&) noexcept override {
      bool sample = false;
      attributes.ForEachKeyValue(
          [&](opentelemetry::nostd::string_view key, opentelemetry::common::AttributeValue value) noexcept {
            if (key == "test.sample")
              sample = opentelemetry::nostd::get<bool>(value);
            if (key == "parquet.arrow.physicaltype")
              EXPECT_EQ(opentelemetry::nostd::get<opentelemetry::nostd::string_view>(value), "INT64");
            return true;
          });
      return {sample ? sdk::Decision::RECORD_AND_SAMPLE : sdk::Decision::DROP, nullptr, parent.trace_state()};
    }
    opentelemetry::nostd::string_view GetDescription() const noexcept override { return "attribute sampler"; }
  };
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>(128);
  data = exporter->GetData();
  auto processor = std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter));
  ASSERT_STATUS_OK(SetTracerProvider(
      ProviderPtr(new sdk::TracerProvider(std::move(processor), opentelemetry::sdk::resource::Resource::Create({}),
                                          std::make_unique<AttributeSampler>()))));
  ASSERT_STATUS_OK(SetTraceOptions({false, 256}));
  auto parent = AttachTestParent(Parent(1));
  const int column_index = 3;
  const std::string column_name = "column-name";
  const int64_t records_to_read = 4096;
  {
    TraceScope scope("parquet::arrow::read_column",
                     {{"test.sample", false},
                      {"test.sample", true},
                      {"parquet.arrow.columnindex", column_index},
                      {"parquet.arrow.columnname", column_name},
                      {"parquet.arrow.physicaltype", "INT64"},
                      {"parquet.arrow.records_to_read", records_to_read},
                      {"test.ratio", 0.5}},
                     {}, ot::SpanKind::kClient);
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetSpanKind(), ot::SpanKind::kClient);
  const auto& attributes = spans[0]->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<int32_t>(attributes.at("parquet.arrow.columnindex")), 3);
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("parquet.arrow.columnname")), column_name);
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attributes.at("parquet.arrow.records_to_read")), records_to_read);
  EXPECT_EQ(opentelemetry::nostd::get<double>(attributes.at("test.ratio")), 0.5);
}

TEST_F(StorageTracingTest, EagerSpanCopiesArrayAttributesAndLinksIntoSDK) {
  auto parent = AttachTestParent(Parent(1));
  std::optional<TraceScope> operation;
  const ot::SpanContext link(ExpectedTrace(2), ExpectedSpan(2), ot::TraceFlags(1), false);
  {
    std::string name = "deferred-owned-span-name";
    std::string column = "deferred-owned-column-name";
    std::string text = "deferred-owned-array-element";
    std::string link_label = "deferred-owned-link-label";
    int64_t indices[] = {1, 7};
    bool flags[] = {true, false};
    opentelemetry::nostd::string_view texts[] = {text};
    operation.emplace(
        name,
        TraceScope::Attributes{{"column", column},
         {"indices", opentelemetry::nostd::span<const int64_t>(indices)},
         {"flags", opentelemetry::nostd::span<const bool>(flags)},
         {"texts", opentelemetry::nostd::span<const opentelemetry::nostd::string_view>(texts)}},
        TraceScope::Links{{link, {{"label", link_label}}}}, ot::SpanKind::kClient);
    name.assign("changed");
    column.assign("changed");
    text.assign("changed");
    link_label.assign("changed");
    indices[0] = 99;
    flags[0] = false;
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
  operation->Finish(arrow::Status::OK());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "deferred-owned-span-name");
  EXPECT_EQ(spans[0]->GetSpanKind(), ot::SpanKind::kClient);
  const auto& attributes = spans[0]->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("column")), "deferred-owned-column-name");
  EXPECT_EQ(opentelemetry::nostd::get<std::vector<int64_t>>(attributes.at("indices")), (std::vector<int64_t>{1, 7}));
  EXPECT_EQ(opentelemetry::nostd::get<std::vector<bool>>(attributes.at("flags")), (std::vector<bool>{true, false}));
  EXPECT_EQ(opentelemetry::nostd::get<std::vector<std::string>>(attributes.at("texts")),
            (std::vector<std::string>{"deferred-owned-array-element"}));
  ASSERT_EQ(spans[0]->GetLinks().size(), 1);
  EXPECT_EQ(spans[0]->GetLinks()[0].GetSpanContext().span_id(), ExpectedSpan(2));
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(spans[0]->GetLinks()[0].GetAttributes().at("label")),
            "deferred-owned-link-label");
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
  auto attached = AttachTestParent(parent);
  ASSERT_TRUE(Work().ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(2));
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(2));
}
TEST_F(StorageTracingTest, GenericScopesRestoreContextAndRecordExplicitResult) {
  auto parent = AttachTestParent(Parent(1));
  auto before = Capture();
  {
    TraceScope outer("application.read", {{"rows", int64_t{7}}});
    {
      TraceScope child("application.plan");
      child.SetAttribute("estimated", true);
      child.Finish(arrow::Status::Invalid("private"));
    }
    EXPECT_TRUE(Work("storage.child").ok());
  }
  EXPECT_EQ(Capture(), before);
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 3);
  EXPECT_EQ(spans[0]->GetStatus(), ot::StatusCode::kError);
  EXPECT_EQ(spans[0]->GetParentSpanId(), spans[2]->GetSpanId());
  EXPECT_EQ(spans[1]->GetParentSpanId(), spans[2]->GetSpanId());
  EXPECT_EQ(spans[2]->GetStatus(), ot::StatusCode::kUnset);
  EXPECT_TRUE(spans[0]->GetDescription().empty());
  EXPECT_THROW(([&] {
                 TraceScope operation("application.throw");
                 throw 42;
               }()),
               int);
  auto thrown = CollectedSpans(data);
  ASSERT_EQ(thrown.size(), 1);
  EXPECT_EQ(thrown[0]->GetStatus(), ot::StatusCode::kError);
  EXPECT_TRUE(thrown[0]->GetDescription().empty());
  EXPECT_EQ(Capture(), before);
}
TEST_F(StorageTracingTest, ReaderEarlyFailuresRetainSyncAndAsyncErrorSpans) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  auto reader = Reader::create(std::make_shared<ColumnGroups>(), nullptr, nullptr, properties);
  auto parent = AttachTestParent(Parent(1));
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
  auto parent = AttachTestParent(Parent(1));
  auto before = Capture();
  const auto failures_before = GetTraceFailures();
  const auto original = arrow::Status::Invalid("original");
  for (const auto* key : {FIUKEY_TRACING_SCOPE_FAIL, FIUKEY_TRACING_CONTEXT_ATTACH_FAIL}) {
    {
      ScopedFiuFault fault(key, false);
      ASSERT_EQ(fault.enable_result(), 0);
      EXPECT_EQ(tracing::Run("failed", [&] { return original; }), original);
      EXPECT_EQ(std::move(RunAsync("failed.async", [&] { return folly::makeSemiFuture(original); })).get(), original);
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
  const auto failures_after = GetTraceFailures();
  EXPECT_GT(failures_after.counts[static_cast<size_t>(TraceFailure::Create)],
            failures_before.counts[static_cast<size_t>(TraceFailure::Create)]);
  EXPECT_GT(failures_after.counts[static_cast<size_t>(TraceFailure::Attach)],
            failures_before.counts[static_cast<size_t>(TraceFailure::Attach)]);
  EXPECT_TRUE(Work("restored").ok());
  EXPECT_EQ(CollectedSpans(data).size(), 1);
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
  auto parent = AttachTestParent(Parent(1));
  auto request = folly::RequestContext::saveContext();
  auto cache = Cache::Make();
  auto cache_future = folly::SemiFuture<Cache::MetadataResult>::makeEmpty();
  auto work_future = folly::SemiFuture<arrow::Status>::makeEmpty();
  {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_ATTACH_FAIL, false);
    ASSERT_EQ(fault.enable_result(), 0);
    host->throw_once = true;
    auto failed_parent = AttachTestParent(Parent(2));
    EXPECT_FALSE(HasContext());
    EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
    EXPECT_TRUE(host->throw_once);
    host->throw_once = false;
    cache_future = cache->get_or_open_async("key", [&] {
      EXPECT_FALSE(HasContext());
      EXPECT_EQ(folly::RequestContext::get()->getContextData(host_key), host);
      return folly::makeSemiFuture(Cache::MetadataResult(std::make_shared<Cache::Trait::Metadata>()));
    });
    work_future = RunAsync("failed.async", [&] {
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
    auto upstream = AttachTestParent(Parent(1));
    auto deferred = folly::SemiFuture<arrow::Status>::makeEmpty();
    auto metadata = folly::SemiFuture<Cache::MetadataResult>::makeEmpty();
    {
      auto failed = [] {
        ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_COPY_FAIL);
        return AttachTestParent(Parent(3));
      }();
      EXPECT_FALSE(HasContext());
      deferred = RunAsync("failed.async", [&] {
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
    auto independent = AttachTestParent(Parent(2));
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

TEST_F(StorageTracingTest, FailedConfigurationPreservesProviderAndBudget) {
  ASSERT_STATUS_OK(SetTraceOptions({true, 1}));
  {
    ScopedFiuFault fault(FIUKEY_TRACING_CONFIGURATION_FAIL, false);
    ASSERT_EQ(fault.enable_result(), 0);
    EXPECT_FALSE(SetTracerProvider(nullptr).ok());
    EXPECT_FALSE(SetTraceOptions({true, 256}).ok());
  }
  {
    ScopedFiuFault fault(FIUKEY_TRACING_CONFIGURATION_OOM, false);
    ASSERT_EQ(fault.enable_result(), 0);
    EXPECT_THROW((void)SetTracerProvider(nullptr), std::bad_alloc);
    EXPECT_THROW((void)SetTraceOptions({true, 256}), std::bad_alloc);
  }
  auto parent = AttachTestParent(Parent(1));
  {
    TraceScope root("root");
    EXPECT_TRUE(Work("suppressed").ok());
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "root");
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
  auto outside = AttachTestParent(Parent(1));
  auto request = folly::RequestContext::saveContext();
  auto own = std::make_unique<HostData>();
  auto* host = own.get();
  {
    auto inside = AttachTestParent(Parent(2));
    folly::RequestContext::get()->setContextData(key, std::move(own));
    ASSERT_STATUS_OK(Work("inner"));
    auto inner_request = folly::RequestContext::saveContext();
    inside.Finish(arrow::Status::OK());
    EXPECT_EQ(host->attempts, 2);
  }
  EXPECT_EQ(folly::RequestContext::saveContext(), request);
  EXPECT_FALSE(request->hasContextData(key));
  ASSERT_STATUS_OK(Work("outer"));
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(2));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(1));
}
TEST_F(StorageTracingTest, ParentScopeNestedMaskAndRestore) {
  static_assert(!std::is_move_constructible_v<TraceScope>);
  static_assert(!std::is_copy_constructible_v<TraceScope>);
  EXPECT_TRUE(Work().ok());
  {
    auto outer = AttachTestParent(Parent(1));
    EXPECT_TRUE(Work("outer").ok());
    {
      auto inner = AttachTestParent(Parent(2));
      EXPECT_TRUE(Work("inner").ok());
    }
    {
      auto empty = AttachTestParent({});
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
  ASSERT_STATUS_OK(SetTracerProvider(nullptr));
  auto scope = AttachTestParent(Parent(1));
  EXPECT_TRUE(Work().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
  EXPECT_TRUE(global_data->GetSpans().empty());
}
TEST_F(StorageTracingTest, NullProviderKeepsReadyFutureReady) {
  ASSERT_STATUS_OK(SetTracerProvider(nullptr));
  auto scope = AttachTestParent(Parent(1));
  auto future = RunAsync("storage.read", [] {
    return RunAsync("child", [] { return folly::makeSemiFuture(arrow::Status::Invalid("original")); });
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
      auto parent = AttachTestParent(Parent(3));
      EXPECT_TRUE(Work("shutdown-reentry").ok());
      finished.set_value();
    });
    EXPECT_EQ(work_done.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  };
  ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))));
  ASSERT_STATUS_OK(SetTracerProvider(Provider(data)));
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
  auto parent = AttachTestParent(Parent(1));
  auto future = reader->get_chunk_reader_async(-1);
  ASSERT_TRUE(future.isReady());
  EXPECT_TRUE(std::move(future).via(&executor).get().status().IsInvalid());
  EXPECT_EQ(executor.submissions, 0);
}

TEST_F(StorageTracingTest, ExceptionsAreIndependentOfTracingConfiguration) {
  using Result = arrow::Result<int64_t>;
  for (int mode : {0, 1, 2, 3}) {
    ASSERT_STATUS_OK(SetTracerProvider(mode < 2 ? nullptr : Provider(data, true)));
    auto parent = Parent(1);
    if (mode == 0)
      parent.trace_id = {};
    if (mode == 2)
      parent.trace_flags = 0;
    auto scope = AttachTestParent(parent);
    EXPECT_THROW((void)tracing::Run("sync", []() -> Result { throw 42; }), int);
    EXPECT_THROW((void)RunAsync("submit", []() -> folly::SemiFuture<Result> { throw 42; }), int);
    auto ready = RunAsync("ready", [] {
      return folly::makeSemiFuture<Result>(folly::make_exception_wrapper<std::runtime_error>("private"));
    });
    EXPECT_THROW((void)std::move(ready).get(), std::runtime_error);
    auto deferred = RunAsync(
        "deferred", [] { return folly::makeSemiFuture().deferValue([](folly::Unit) -> Result { throw 42; }); });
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
  ASSERT_STATUS_OK(SetTracerProvider(Provider(data, true)));
  auto parent = Parent(1);
  parent.trace_flags = 0;
  auto scope = AttachTestParent(parent);
  OperationTrace operation("storage.read");
  EXPECT_EQ(operation.span_context().trace_id(), ExpectedTrace(1));
  EXPECT_FALSE(operation.span_context().IsSampled());
  operation.Finish(arrow::Status::OK());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, UnsampledFlagStillRespectsHostAlwaysOnSampler) {
  auto parent = Parent(1);
  parent.trace_flags = 0;
  auto scope = AttachTestParent(parent);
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
    auto parent = AttachTestParent(Parent(1));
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
    auto parent = AttachTestParent(Parent(1));
    return ffi::capture_trace_context();
  }();
  std::thread worker([&] {
    auto parent = AttachTestParent(Parent(2));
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
    auto scope = AttachTestParent(Parent(1));
    return RunAsync("storage.read", [] {
      std::vector<folly::SemiFuture<arrow::Status>> children;
      children.push_back(folly::makeSemiFuture()
                             .deferValue([](folly::Unit) { return Work("first"); })
                             .deferValue([](arrow::Status status) {
                               EXPECT_TRUE(status.ok());
                               return Work("second");
                             }));
      children.push_back(folly::makeSemiFuture().deferValue([](folly::Unit) { return Work("parallel"); }));
      return folly::collectAll(std::move(children)).deferValue([](auto results) {
        for (auto& result : results) EXPECT_TRUE(result.value().ok());
        return Work("fan_in");
      });
    });
  }();
  EXPECT_TRUE(CollectedSpans(data).empty());
  std::shared_ptr<Memory> replacement;
  ASSERT_STATUS_OK(SetTracerProvider(Provider(replacement)));
  folly::CPUThreadPoolExecutor executor(1);
  {
    auto scope = AttachTestParent(Parent(2));
    EXPECT_TRUE(std::move(future).via(&executor).get().ok());
  }
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 5);
  EXPECT_EQ(spans.back()->GetName(), "storage.read");
  EXPECT_EQ(spans.back()->GetParentSpanId(), ExpectedSpan(1));
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
    if (span != spans.back())
      EXPECT_EQ(span->GetParentSpanId(), spans.back()->GetSpanId());
  }
  EXPECT_TRUE(replacement->GetSpans().empty());
}
TEST_F(StorageTracingTest, NestedFuturesKeepExecutorAndRestoreOuterContext) {
  folly::ManualExecutor executor;
  ContextPtr outer_context;
  auto future = [&] {
    auto scope = AttachTestParent(Parent(1));
    return RunAsync("outer", [&] {
      outer_context = Capture();
      return folly::makeSemiFuture()
          .deferExValue([&](folly::Executor::KeepAlive<> outer, folly::Unit) {
            EXPECT_EQ(outer.get(), &executor);
            EXPECT_EQ(Capture(), outer_context);
            return RunAsync("inner", [&] {
              return folly::makeSemiFuture().deferExValue([&, outer = std::move(outer), inner_context = Capture()](
                                                              folly::Executor::KeepAlive<> inner, folly::Unit) {
                EXPECT_EQ(inner.get(), outer.get());
                EXPECT_EQ(Capture(), inner_context);
                EXPECT_NE(inner_context, outer_context);
                return Work("inner_work");
              });
            });
          })
          .deferValue([&](arrow::Status status) {
            EXPECT_TRUE(status.ok());
            EXPECT_EQ(Capture(), outer_context);
            return Work("outer_work");
          });
    });
  }();

  auto consumer = AttachTestParent(Parent(2));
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
  auto parent = AttachTestParent(Parent(1));
  auto future = RunAsync("bounded", [&] {
    return folly::makeSemiFuture()
        .deferValue([&](folly::Unit) { return pending.getSemiFuture(); })
        .deferValue([](arrow::Status status) {
          ADD_FAILURE() << "Rejected continuation ran";
          return status;
        });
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
}
TEST_F(StorageTracingTest, UnconsumedFutureDoesNotCreateWorkSpans) {
  auto scope = AttachTestParent(Parent(1));
  {
    auto future = RunAsync("storage.read", [] {
      return folly::makeSemiFuture().deferValue([](folly::Unit) { return Work("storage.fs.read"); });
    });
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, NoParentKeepsReadyFutureReady) {
  auto future = RunAsync("storage.read", [] { return folly::makeSemiFuture(arrow::Status::OK()); });
  EXPECT_TRUE(future.isReady());
  EXPECT_TRUE(std::move(future).get().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, UntracedLazyFutureMasksLaterConsumerParent) {
  { auto scope = AttachTestParent(Parent(1)); }
  folly::ManualExecutor executor;
  folly::Promise<arrow::Status> promise;
  auto future = RunAsync("untraced", [&] {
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

  auto consumer = AttachTestParent(Parent(2));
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
  auto parent = AttachTestParent(Parent(1));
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
        auto parent = AttachTestParent(Parent(1));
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
    auto scope = AttachTestParent(Parent(1));
    EXPECT_TRUE(Work("a.before").ok());
    a_ready.post();
    b_ready.wait();
    {
      auto nested = AttachTestParent(Parent(3));
      EXPECT_TRUE(Work("a.nested").ok());
    }
    EXPECT_TRUE(Work("a.after").ok());
  });
  manager.addTask([&] {
    a_ready.wait();
    auto scope = AttachTestParent(Parent(2));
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
TEST_F(StorageTracingTest, BudgetSuppressesChildrenWithoutEndingParent) {
  ASSERT_STATUS_OK(SetTraceOptions({true, 2}));
  auto scope = AttachTestParent(Parent(1));
  EXPECT_TRUE(tracing::Run("storage.read", [] {
                for (int i = 0; i < 10; ++i) EXPECT_TRUE(Work("child").ok());
                return arrow::Status::Invalid("sensitive path must not be exported");
              }).IsInvalid());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[1]->GetName(), "storage.read");
  EXPECT_EQ(spans[1]->GetStatus(), ot::StatusCode::kError);
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(spans[1]->GetAttributes().at("storage.spans.dropped")), 9);
  EXPECT_TRUE(spans[1]->GetDescription().empty());
}
TEST_F(StorageTracingTest, FinishRacesExportExactlyOnce) {
  auto scope = AttachTestParent(Parent(1));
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
  auto scope = AttachTestParent(Parent(1));
  OperationTrace operation("storage.read", true);
  std::promise<void> start;
  auto ready = start.get_future().share();
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([operation, ready] {
      ready.wait();
      for (int j = 0; j < 50; ++j) {
        operation.Start();
        EXPECT_EQ(operation.span_context().trace_id(), ExpectedTrace(1));
        operation.Attribute("published", int64_t{1});
      }
    });
  }
  start.set_value();
  for (auto& thread : threads) thread.join();
  operation.Finish(arrow::Status::OK());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(spans[0]->GetAttributes().at("published")), 1);
}
TEST_F(StorageTracingTest, NativeFinishDuringSDKStartReturnsToHostDrain) {
  auto processor = std::make_unique<CallbackProcessor>();
  std::promise<void> entered, release;
  auto entered_future = entered.get_future();
  auto release_future = release.get_future();
  int ended = 0;
  processor->start = [&](const sdk::SpanData&) {
    entered.set_value();
    release_future.wait();
  };
  const auto host = std::this_thread::get_id();
  processor->end = [&](const sdk::SpanData& span) {
    EXPECT_EQ(std::this_thread::get_id(), host);
    EXPECT_EQ(span.GetStatus(), ot::StatusCode::kError);
    ++ended;
  };
  ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))));
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(1), queue);
  OperationTrace operation("native-start", true, false, ot::SpanContext::GetInvalid(), nullptr, nullptr, true);
  std::thread worker([&] { operation.Start(); });
  entered_future.wait();
  operation.Finish(arrow::Status::IOError("private"));
  queue->Drain();
  EXPECT_EQ(ended, 0);
  release.set_value();
  worker.join();
  queue->Drain();
  EXPECT_EQ(ended, 1);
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
TEST_F(StorageTracingTest, OpaqueReadyPublicationReportsPendingObservation) {
  auto raw = std::make_shared<ControlledFile>();
  auto file = WrapFile(raw, "test");
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async, nullptr);
  auto parent = AttachTestParent(Parent(1));
  OperationTrace root("opaque-root");
  ContextScope scope(root.context());
  raw->pending.AddCallback([root](const arrow::Result<int64_t>& result) { root.Finish(result.status()); });
  uint8_t out = 0;
  auto read = async->ReadAtAsyncInto(0, 1, &out);
  raw->pending.MarkFinished(1);
  EXPECT_EQ(read.result().ValueOrDie(), 1);
  auto spans = CollectedSpans(data);
  const auto root_span = std::find_if(spans.begin(), spans.end(), [](const auto& span) {
    return span->GetName() == "opaque-root";
  });
  ASSERT_NE(root_span, spans.end());
  EXPECT_TRUE(opentelemetry::nostd::get<bool>((*root_span)->GetAttributes().at("storage.io.incomplete")));
}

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
  auto parent = AttachTestParent(Parent(1));
  auto result = loon_filesystem_reader_readat_async(handle, 0, 1, &out, false, callback, &callbacks);
  ASSERT_EQ(result.err_code, LOON_SUCCESS);
  EXPECT_EQ(raw->destination, &out);
  EXPECT_EQ(callbacks, 0);
  raw->Finish();
  EXPECT_EQ(callbacks, 1);
  EXPECT_EQ(out, 42);
}

TEST_F(StorageTracingTest, IOTotalsSurviveOptionalChildAllocationFailure) {
  auto parent = AttachTestParent(Parent(1));
  OperationTrace root("root-with-io");
  ContextScope scope(root.context());
  auto raw = std::make_shared<ControlledFile>();
  auto file = WrapFile(raw, "test");
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async, nullptr);
  {
    ScopedFiuFault fault(FIUKEY_TRACING_SCOPE_FAIL, false);
    ASSERT_EQ(fault.enable_result(), 0);
    EXPECT_TRUE(file->ReadAt(0, 2).ok());
    uint8_t out[3]{};
    auto borrowed = async->ReadAtAsyncInto(0, 3, out);
    raw->pending.MarkFinished(2);
    EXPECT_EQ(borrowed.result().ValueOrDie(), 2);
  }
  root.Finish(arrow::Status::OK());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  const auto& attrs = spans[0]->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.reads")), 2);
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.requested_bytes")), 5);
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.returned_bytes")), 4);
  EXPECT_FALSE(attrs.contains("storage.io.incomplete"));
}

TEST_F(StorageTracingTest, OpaqueBatchSurvivesPartialObservationAndDroppedConsumer) {
  class BatchFile final : public arrow::io::BufferReader {
    public:
    BatchFile() : BufferReader(arrow::Buffer::FromString("abc")) {}
    using Future = arrow::Future<std::shared_ptr<arrow::Buffer>>;
    std::vector<Future> ReadManyAsync(
        const arrow::io::IOContext&, const std::vector<arrow::io::ReadRange>&) override {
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
  auto parent = AttachTestParent(Parent(1));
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
  const auto root_span = std::find_if(spans.begin(), spans.end(), [](const auto& span) {
    return span->GetName() == "batch-root";
  });
  ASSERT_NE(root_span, spans.end());
  EXPECT_TRUE(opentelemetry::nostd::get<bool>((*root_span)->GetAttributes().at("storage.io.incomplete")));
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
  ASSERT_STATUS_OK(SetTracerProvider(nullptr));
  auto raw = std::make_shared<PendingFile>();
  auto file = WrapFile(raw, "test");
  std::weak_ptr<const Context> captured;
  std::vector<arrow::Future<std::shared_ptr<arrow::Buffer>>> futures;
  {
    auto parent = AttachTestParent(Parent(1));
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
  ASSERT_STATUS_OK(SetTracerProvider(Provider(data)));
  auto foreign = AttachTestParent(Parent(2));
  raw->pending.MarkFinished(arrow::Buffer::FromString("ab"));
  for (const auto& future : futures) {
    ASSERT_TRUE(future.result().ok());
    EXPECT_EQ((*future.result())->size(), 2);
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, SuppressedIOSpansStillAggregateReads) {
  auto file = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abcd")), "test");
  auto parent = AttachTestParent(Parent(1));
  for (const auto options : {TraceOptions{false, 256}, TraceOptions{true, 1}}) {
    ASSERT_STATUS_OK(SetTraceOptions(options));
    EXPECT_TRUE(tracing::Run("storage.read", [&] {
                  ARROW_RETURN_NOT_OK(file->ReadAt(0, 2));
                  ARROW_RETURN_NOT_OK(file->ReadAsync(file->io_context(), 0, 2).status());
                  for (const auto& future : file->ReadManyAsync(file->io_context(), {{0, 1}, {1, 1}})) {
                    ARROW_RETURN_NOT_OK(future.status());
                  }
                  return arrow::Status::OK();
                }).ok());
    auto spans = CollectedSpans(data);
    ASSERT_EQ(spans.size(), 1);
    const auto& attrs = spans[0]->GetAttributes();
    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.reads")), 3);
    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.requested_bytes")), 6);
    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.returned_bytes")), 6);
  }
}
TEST_F(StorageTracingTest, NativeIOFinishesAfterDroppedFutureAndPreservesCapability) {
  auto raw = std::make_shared<ControlledFile>();
  auto file = WrapFile(raw, "test");
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async, nullptr);
  uint8_t out[4];
  {
    auto scope = AttachTestParent(Parent(1));
    auto unused = async->ReadAtAsyncInto(0, 4, out);
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
  std::thread callback([&] {
    auto scope = AttachTestParent(Parent(2));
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
  auto scope = AttachTestParent(Parent(1));
  char out[4];
  EXPECT_TRUE(file->ReadAt(0, 2, out).ok());
  EXPECT_TRUE(file->ReadAt(0, 2).ok());
  EXPECT_TRUE(file->ReadAsync(file->io_context(), 0, 2).result().ok());
  auto futures = file->ReadManyAsync(file->io_context(), {{0, 1}, {1, 1}});
  for (auto& future : futures) EXPECT_TRUE(future.result().ok());
  EXPECT_FALSE(file->ReadAt(-1, 2).ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 5);
  // Native completions are exported by Drain; export order is not I/O order.
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [](const auto& span) { return span->GetStatus() == ot::StatusCode::kError; }),
            1);
  ASSERT_STATUS_OK(SetTraceOptions({false, 256}));
  EXPECT_TRUE(tracing::Run("storage.read", [&] { return file->ReadAt(0, 2); }).ok());
  spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.read");
}
TEST_F(StorageTracingTest, ArrowExecutorUsesOperationContextOnForeignSubmissionThread) {
  folly::CPUThreadPoolExecutor pool(1);
  auto executor = [&] {
    auto scope = AttachTestParent(Parent(1));
    return parquet::MakeFollyArrowExecutor(folly::getKeepAliveToken(&pool)).ValueOrDie();
  }();
  std::promise<void> done;
  std::thread callback([&] {
    auto scope = AttachTestParent(Parent(2));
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
  auto scope = AttachTestParent(Parent(1));
  auto future = RunAsync("inline", [] {
    return folly::makeSemiFuture().deferExValue([](folly::Executor::KeepAlive<> executor, folly::Unit) {
      return parquet::MakeFollyArrowExecutor(std::move(executor)).status();
    });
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
    if (span.GetName() == "storage.metadata.load")
      fs->span_started = true;
  };
  processor->end = [&](const sdk::SpanData& span) {
    if (span.GetName() == "storage.metadata.load") {
      EXPECT_EQ(span.GetStatus(), ot::StatusCode::kError);
      span_ended = std::chrono::steady_clock::now();
    }
  };
  ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))));
  auto properties = std::make_shared<const api::Properties>();
  auto reader = std::make_shared<parquet::ParquetFormatReader>(
      fs, "missing", properties, std::vector<std::string>{}, std::function<std::string(const std::string&)>{});
  auto parent = AttachTestParent(Parent(1));
  { auto discarded = reader->open_async(); }
  EXPECT_FALSE(fs->span_started);
  folly::CPUThreadPoolExecutor executor(1);
  EXPECT_TRUE(reader->open_async().via(&executor).get().IsIOError());
  EXPECT_TRUE(fs->span_started);
  EXPECT_NE(fs->entered, TraceTime{});
  EXPECT_GE(span_ended, fs->entered);
}

TEST_F(StorageTracingTest, MetadataSDKStartAndEndCanReenterPublishedCache) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  auto metadata = std::make_shared<Cache::Trait::Metadata>();
  auto processor = std::make_unique<CallbackProcessor>();
  std::atomic<int> hooks{0};
  auto reenter = [&](const sdk::SpanData& span) {
    if (span.GetName() != "storage.fs.read" && span.GetName() != "storage.metadata.load")
      return;
    EXPECT_EQ(cache->get_or_open("key", []() -> Cache::MetadataResult {
      ADD_FAILURE() << "SDK hook must see the published metadata";
      return arrow::Status::Invalid("duplicate load");
    }).ValueOrDie(), metadata);
    ++hooks;
  };
  processor->start = reenter;
  processor->end = reenter;
  ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))));
  auto parent = AttachTestParent(Parent(1));
  auto file = WrapFile(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abc")), "test");
  ASSERT_AND_ASSIGN(auto result, cache->get_or_open("key", [&]() -> Cache::MetadataResult {
    ARROW_RETURN_NOT_OK(file->ReadAt(0, 1));
    EXPECT_EQ(hooks.load(), 0);
    return metadata;
  }));
  EXPECT_EQ(result, metadata);
  EXPECT_EQ(hooks.load(), 4);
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
  auto parent = AttachTestParent(Parent(1));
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

TEST_F(StorageTracingTest, MetadataHitExporterDoesNotLockOtherKeys) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  auto metadata = std::make_shared<Cache::Trait::Metadata>();
  ASSERT_STATUS_OK(cache->add("first", metadata));
  ASSERT_STATUS_OK(cache->add("other", metadata));
  auto processor = std::make_unique<CallbackProcessor>();
  std::promise<void> entered, release;
  auto may_finish = release.get_future();
  processor->end = [&](const sdk::SpanData& span) {
    if (span.GetName() == "storage.metadata.lookup") {
      entered.set_value();
      may_finish.wait();
    }
  };
  ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))));
  const auto no_load = []() -> Cache::MetadataResult { return arrow::Status::Invalid("must hit"); };
  auto exported = std::async(std::launch::async, [&] {
    auto parent = AttachTestParent(Parent(1));
    return cache->get_or_open("first", no_load);
  });
  EXPECT_EQ(entered.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
  auto other = std::async(std::launch::async, [&] { return cache->get_or_open("other", no_load); });
  EXPECT_EQ(other.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  release.set_value();
  EXPECT_TRUE(exported.get().ok());
  EXPECT_TRUE(other.get().ok());
}

TEST_F(StorageTracingTest, MetadataWaitersReceiveSuccessAndFailureBeforeSDKHooks) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  for (bool success : {false, true}) {
    auto cache = Cache::Make();
    folly::ManualExecutor leader_executor;
    auto* follower_executor = &folly::InlineExecutor::instance();
    folly::Promise<Cache::MetadataResult> load;
    std::atomic<int> delivered{0};
    auto processor = std::make_unique<CallbackProcessor>();
    const auto check = [&](const sdk::SpanData& span) {
      if (span.GetName() == "storage.metadata.load")
        EXPECT_EQ(delivered.load(), 2);
    };
    processor->start = check;
    processor->end = check;
    ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processor)))));
    auto parent = AttachTestParent(Parent(1));
    auto leader = cache->get_or_open_async("key", [&] { return load.getSemiFuture(); }).via(&leader_executor);
    leader_executor.drain();
    const auto no_load = [] {
      ADD_FAILURE() << "subscriber must join active load";
      return folly::makeSemiFuture(Cache::MetadataResult(arrow::Status::Invalid("duplicate")));
    };
    auto subscriber = [&] {
      auto nested = AttachTestParent(Parent(2));
      return cache->get_or_open_async("key", no_load).via(follower_executor).thenValue(
          [&](Cache::MetadataResult result) {
            EXPECT_EQ(result.ok(), success);
            ++delivered;
          });
    };
    auto first = subscriber();
    auto second = subscriber();
    EXPECT_FALSE(first.isReady());
    EXPECT_FALSE(second.isReady());
    load.setValue(success ? Cache::MetadataResult(std::make_shared<Cache::Trait::Metadata>())
                          : Cache::MetadataResult(arrow::Status::Invalid("loader failed")));
    leader_executor.drain();
    EXPECT_EQ(std::move(leader).get().ok(), success);
    EXPECT_TRUE(first.isReady());
    EXPECT_TRUE(second.isReady());
  }
}

TEST_F(StorageTracingTest, MetadataWaitDoesNotLinkBudgetSuppressedLoadParent) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  folly::ManualExecutor executor;
  folly::Promise<Cache::MetadataResult> load;
  ASSERT_STATUS_OK(SetTraceOptions({true, 2}));
  auto leader = [&] {
    auto parent = AttachTestParent(Parent(1));
    TraceScope root("leader-root");
    return cache->get_or_open_async("key", [&] { return load.getSemiFuture(); });
  }().via(&executor);
  executor.drain();
  ASSERT_STATUS_OK(SetTraceOptions({true, 256}));
  auto follower = [&] {
    auto parent = AttachTestParent(Parent(2));
    return cache->get_or_open_async("key", [] {
      ADD_FAILURE() << "follower must join active load";
      return folly::makeSemiFuture(Cache::MetadataResult(arrow::Status::Invalid("duplicate")));
    });
  }().via(&executor);
  executor.drain();
  load.setValue(Cache::MetadataResult(std::make_shared<Cache::Trait::Metadata>()));
  executor.drain();
  EXPECT_TRUE(std::move(leader).get().ok());
  EXPECT_TRUE(std::move(follower).get().ok());
  auto spans = CollectedSpans(data);
  size_t waits = 0;
  for (const auto& span : spans) {
    EXPECT_NE(span->GetName(), "storage.metadata.load");
    if (span->GetName() == "storage.metadata.wait") {
      ++waits;
      EXPECT_TRUE(span->GetLinks().empty());
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(2));
    }
  }
  EXPECT_EQ(waits, 1);
}

TEST_F(StorageTracingTest, UncachedPaimonMetadataFailureIsObservedAtLoader) {
  PaimonFormat format;
  auto parent = AttachTestParent(Parent(1));
  const api::ColumnGroupFile file{"missing", 0, 1, {}};
  auto result = format.create_reader(nullptr, file, std::make_shared<const api::Properties>(), {}, {});
  EXPECT_TRUE(result.status().IsInvalid());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "storage.metadata.load");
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
  auto parent = AttachTestParent(Parent(1));
  ASSERT_AND_ASSIGN(auto reader, format.create_reader(schema, file, properties, {}, {}));
  auto spans = CollectedSpans(data);
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(), [](const auto& span) {
    return span->GetName() == "storage.metadata.load";
  }), 1);
  ASSERT_TRUE(reader->clone_reader().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
  ASSERT_STATUS_OK(DeleteTestDir(fs, path));
}

TEST_F(StorageTracingTest, MetadataFollowerLinksLeaderAndCacheDoesNotRetainParent) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  auto cache = Cache::Make();
  folly::CPUThreadPoolExecutor executor(2);
  auto promise = std::make_shared<folly::Promise<Cache::MetadataResult>>();
  auto entered = std::make_shared<std::promise<void>>();
  auto leader =
      [&] {
        auto scope = AttachTestParent(Parent(1));
        return cache->get_or_open_async("key", [promise, entered] {
          return folly::makeSemiFuture().deferExValue(tracing::Bind(
              [promise, entered, load_context = Capture()](folly::Executor::KeepAlive<> executor, folly::Unit) {
                auto result = promise->getSemiFuture();
                executor->add(tracing::Bind([entered, load_context] {
                  EXPECT_EQ(Capture(), load_context);
                  entered->set_value();
                }));
                return result;
              }));
        });
      }()
          .via(&executor);
  ASSERT_EQ(entered->get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
  // Drive the follower synchronously until it has subscribed to the active flight.
  folly::ManualExecutor follower_executor;
  auto subscriber_context = [] {
    auto scope = AttachTestParent(Parent(2));
    return Capture();
  }();
  auto follower =
      [&] {
        auto ambient = AttachTestParent(Parent(3));
        ContextScope subscriber(subscriber_context, true);
        return cache->get_or_open_async("key", []() -> folly::SemiFuture<Cache::MetadataResult> {
          ADD_FAILURE() << "follower must not load";
          return folly::makeSemiFuture(Cache::MetadataResult(arrow::Status::Invalid("unexpected loader")));
        });
      }()
          .via(&follower_executor);
  follower_executor.drain();
  EXPECT_FALSE(follower.isReady());
  auto metadata = std::make_shared<Cache::Trait::Metadata>();
  promise->setValue(Cache::MetadataResult(metadata));
  EXPECT_TRUE(std::move(leader).get().ok());
  follower_executor.drain();
  EXPECT_TRUE(std::move(follower).get().ok());
  {
    auto scope = AttachTestParent(Parent(3));
    EXPECT_TRUE(
        cache->get_or_open("key", []() -> Cache::MetadataResult { return arrow::Status::Invalid("must be a hit"); })
            .ok());
  }
  auto spans = CollectedSpans(data);
  const sdk::SpanData* load = nullptr;
  const sdk::SpanData* wait = nullptr;
  int loads = 0;
  for (auto& span : spans) {
    if (span->GetName() == "storage.metadata.load") {
      load = span.get();
      ++loads;
    }
    if (span->GetName() == "storage.metadata.wait")
      wait = span.get();
  }
  ASSERT_EQ(loads, 1);
  ASSERT_NE(wait, nullptr);
  EXPECT_EQ(load->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(wait->GetTraceId(), ExpectedTrace(2));
  ASSERT_EQ(wait->GetLinks().size(), 1);
  EXPECT_EQ(wait->GetLinks()[0].GetSpanContext().span_id(), load->GetSpanId());
  EXPECT_EQ(wait->GetLinks()[0].GetSpanContext().trace_id(), load->GetTraceId());
}
TEST_F(StorageTracingTest, MetadataFlightSupportsMixedTracedAndUntracedCallers) {
  using Cache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
  for (bool trace_leader : {false, true}) {
    SCOPED_TRACE(trace_leader);
    auto cache = Cache::Make();
    folly::ManualExecutor executor;
    folly::Promise<Cache::MetadataResult> promise;
    auto load = [&] { return cache->get_or_open_async("key", [&] { return promise.getSemiFuture(); }); };
    auto leader =
        [&] {
          if (trace_leader) {
            auto parent = AttachTestParent(Parent(1));
            return load();
          }
          return load();
        }()
            .via(&executor);
    executor.drain();
    auto follow = [&] {
      return cache->get_or_open_async("key", []() -> folly::SemiFuture<Cache::MetadataResult> {
        ADD_FAILURE() << "follower must share the load";
        return folly::makeSemiFuture(Cache::MetadataResult(arrow::Status::Invalid("unexpected loader")));
      });
    };
    auto follower =
        [&] {
          if (!trace_leader) {
            auto parent = AttachTestParent(Parent(2));
            return follow();
          }
          return follow();
        }()
            .via(&executor);
    executor.drain();
    EXPECT_FALSE(follower.isReady());
    auto metadata = std::make_shared<Cache::Trait::Metadata>();
    promise.setValue(Cache::MetadataResult(metadata));
    executor.drain();
    EXPECT_EQ(std::move(leader).get().ValueOrDie(), metadata);
    EXPECT_EQ(std::move(follower).get().ValueOrDie(), metadata);
    auto spans = CollectedSpans(data);
    int loads = 0, waits = 0;
    for (const auto& span : spans) {
      loads += span->GetName() == "storage.metadata.load";
      if (span->GetName() == "storage.metadata.wait") {
        ++waits;
        EXPECT_TRUE(span->GetLinks().empty());
        EXPECT_EQ(span->GetTraceId(), ExpectedTrace(2));
      }
    }
    EXPECT_EQ(loads, trace_leader ? 1 : 0);
    EXPECT_EQ(waits, trace_leader ? 0 : 1);
  }
}
#ifdef BUILD_WITH_FIU
TEST_F(StorageTracingTest, TakeAssemblyKeepsNegativeSnapshotAfterShallowCopyFailure) {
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
  auto ambient = AttachTestParent(Parent(1));
  auto read = [&] {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_COPY_FAIL, false);
    EXPECT_EQ(fault.enable_result(), 0);
    auto failed = AttachTestParent(Parent(2));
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
      auto scope = AttachTestParent(Parent(id));
      return reader->take_async({0, 3, 7}, 2);
    };
    auto first = make_read(1).via(&executor);
    auto second = make_read(2).via(&executor);
    ASSERT_TRUE(std::move(first).get().ok());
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
      auto opener = AttachTestParent(Parent(1));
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
      auto subscriber = AttachTestParent(Parent(2));
      TraceScope logical("storage.format.read");
      ASSERT_AND_ASSIGN(auto scan, file->CreateScanBuilder(window));
      scan.WithRowRange(0, 1);
      ASSERT_AND_ASSIGN(auto stream, std::move(scan).IntoStream());
      ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
      ASSERT_AND_ASSIGN(auto result, batches->Next());
      ASSERT_NE(result, nullptr);
      EXPECT_EQ(result->num_rows(), 1);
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

TEST_F(StorageTracingTest, VortexMetadataLeaderTracesPendingUncachedZoneMapsUntilPublication) {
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
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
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
  for (auto& name : names)
    name.append(32 * 1024, 'x');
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
    auto reader = std::make_shared<vortex::VortexFormatReader>(
        recording_fs, batch->schema(), path, properties, std::vector<std::string>{}, file_size, hint);
    auto new_metadata = std::make_shared<Cache::Trait::Metadata>();
    auto hooks = std::make_shared<std::atomic<int>>(0);
    auto processor = std::make_unique<CallbackProcessor>();
    auto reenter = [cache, key, new_metadata, hooks](const sdk::SpanData& span) {
      if ((span.GetName() != "storage.format.read" && span.GetName() != "storage.fs.read") ||
          span.GetTraceId() != ExpectedTrace(1))
        return;
      EXPECT_EQ(cache->get(key), new_metadata);
      auto cached = cache->get_or_open(key, []() -> Cache::MetadataResult {
        ADD_FAILURE() << "ZoneMap span hook must see the published metadata";
        return arrow::Status::Invalid("duplicate load");
      });
      EXPECT_TRUE(cached.ok()) << cached.status();
      if (cached.ok())
        EXPECT_EQ(*cached, new_metadata);
      ++*hooks;
    };
    processor->start = reenter;
    processor->end = reenter;
    auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>(128);
    data = exporter->GetData();
    std::vector<std::unique_ptr<sdk::SpanProcessor>> processors;
    processors.push_back(std::move(processor));
    processors.push_back(std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter)));
    ASSERT_STATUS_OK(SetTracerProvider(ProviderPtr(new sdk::TracerProvider(std::move(processors)))));
    auto open = [&] {
      auto scope = AttachTestParent(Parent(1));
      return cache->get_or_open_async(key, [reader, new_metadata] {
        return reader->open_async().deferValue([reader, new_metadata](arrow::Status status) -> Cache::MetadataResult {
          ARROW_RETURN_NOT_OK(status);
          ARROW_ASSIGN_OR_RAISE(new_metadata->row_group_infos, reader->get_chunk_metadatas());
          return new_metadata;
        });
      });
    }();
    auto foreign = AttachTestParent(Parent(2));
    auto loading = std::move(open).via(&executor);
    ASSERT_EQ(pending.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_FALSE(loading.isReady());
    EXPECT_FALSE(cache->get(key).has_value());
    EXPECT_EQ(hooks->load(), 0);
    pending.get()();
    ASSERT_AND_ASSIGN(auto metadata, std::move(loading).get());
    ASSERT_FALSE(metadata->row_group_infos.empty());
    EXPECT_NE(metadata->row_group_infos.front().column_statistics, nullptr);
    auto spans = CollectedSpans(data);
    const sdk::SpanData* leader = nullptr;
    const sdk::SpanData* consume = nullptr;
    std::vector<const sdk::SpanData*> physical;
    for (const auto& span : spans) {
      if (span->GetName() == "storage.metadata.load")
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
    EXPECT_EQ(hooks->load(), 2 * (physical.size() + 1));
    for (const auto* span : physical) {
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
      EXPECT_EQ(span->GetParentSpanId(), leader->GetSpanId());
    }
    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(leader->GetAttributes().at("storage.io.reads")), reads->requests.load());
    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(leader->GetAttributes().at("storage.io.requested_bytes")),
              reads->requested.load());
    EXPECT_EQ(opentelemetry::nostd::get<int64_t>(leader->GetAttributes().at("storage.io.returned_bytes")),
              reads->returned.load());
    EXPECT_FALSE(leader->GetAttributes().contains("storage.io.incomplete"));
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
    for (auto& span : CollectedSpans(data))
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(2));
  }
  ASSERT_STATUS_OK(fs->DeleteDir(dir));
}

TEST_F(StorageTracingTest, CachedReaderMetadataIOBelongsToSingleLeaderSpan) {
  using namespace milvus_storage::api;
  folly::CPUThreadPoolExecutor executor(2);
  for (const std::string format : {"parquet", "vortex"}) {
    Properties options;
    ASSERT_STATUS_OK(InitTestProperties(options));
    ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
    auto properties = std::make_shared<const Properties>(std::move(options));
    ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
    auto path = GetTestBasePath("storage-tracing-cache-parent-" + format);
    ASSERT_STATUS_OK(CreateTestDir(fs, path));
    ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
    ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
    auto writer = Writer::create(path, schema, std::move(policy), properties);
    ASSERT_STATUS_OK(writer->write(batch));
    ASSERT_AND_ASSIGN(auto groups, writer->close());
    for (bool async : {false, true}) {
      for (bool take : {false, true}) {
        SCOPED_TRACE(testing::Message() << format << " async=" << async << " take=" << take);
        // Each Reader owns a fresh cache. Exercise both column-group reader
        // implementations and both loader entrypoints on an actual cache miss.
        auto reader = Reader::create(groups, schema, nullptr, properties);
        {
          auto scope = AttachTestParent(Parent(1));
          if (take) {
            auto result = async ? reader->take_async({0, 3, 7}).via(&executor).get() : reader->take({0, 3, 7});
            ASSERT_TRUE(result.ok()) << result.status();
          } else {
            auto result = async ? reader->get_chunk_reader_async(0).via(&executor).get() : reader->get_chunk_reader(0);
            ASSERT_TRUE(result.ok()) << result.status();
          }
        }
        auto spans = CollectedSpans(data);
        const sdk::SpanData* load = nullptr;
        size_t loads = 0;
        for (const auto& span : spans) {
          EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
          if (span->GetName() == "storage.metadata.load") {
            load = span.get();
            ++loads;
          }
        }
        ASSERT_EQ(loads, 1);
        if (take && !async) {
          const sdk::SpanData* group_read = nullptr;
          const sdk::SpanData* worker_read = nullptr;
          for (const auto& span : spans) {
            const auto& attrs = span->GetAttributes();
            const auto operation = attrs.find("storage.operation");
            if (operation == attrs.end()) {
              continue;
            }
            const auto& name = opentelemetry::nostd::get<std::string>(operation->second);
            if (span->GetName() == "storage.read" && name == "take" && span->GetParentSpanId() != ExpectedSpan(1)) {
              group_read = span.get();
            }
            if (span->GetName() == "storage.read_task" && name == "take_rows_from_files") {
              worker_read = span.get();
            }
          }
          ASSERT_NE(group_read, nullptr);
          ASSERT_NE(worker_read, nullptr);
          EXPECT_EQ(worker_read->GetParentSpanId(), group_read->GetSpanId());
        }
        bool has_metadata_io = false;
        for (const auto& span : spans) {
          if (span->GetName() == "storage.fs.read" && span->GetParentSpanId() == load->GetSpanId())
            has_metadata_io = true;
        }
        EXPECT_TRUE(has_metadata_io);
      }
    }
    ASSERT_STATUS_OK(DeleteTestDir(fs, path));
  }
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
    auto scope = AttachTestParent(Parent(1));
    auto take = reader->take_async({0, 3, 7});
    auto chunks = chunk_reader->get_chunks_async({0});
    auto open = reader->get_chunk_reader_async(0);
  }
  EXPECT_TRUE(CollectedSpans(data).empty());
  // The same deferred read still starts under the entry parent when consumed
  // later, even if the consumer has activated another request.
  auto future = [&] {
    auto scope = AttachTestParent(Parent(1));
    return reader->take_async({0, 3, 7});
  }();
  folly::CPUThreadPoolExecutor executor(1);
  {
    auto scope = AttachTestParent(Parent(2));
    auto result = std::move(future).via(&executor).get();
    ASSERT_TRUE(result.ok()) << result.status();
  }
  auto spans = CollectedSpans(data);
  ASSERT_FALSE(spans.empty());
  for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
  ASSERT_STATUS_OK(DeleteTestDir(fs, path));
}
TEST_F(StorageTracingTest, DisabledProviderSnapshotRemainsDisabledAfterInjection) {
  ASSERT_STATUS_OK(SetTracerProvider(nullptr));
  auto future = [&] {
    auto scope = AttachTestParent(Parent(1));
    return RunAsync("storage.read",
                    [] { return folly::makeSemiFuture().deferValue([](folly::Unit) { return Work("child"); }); });
  }();
  ASSERT_STATUS_OK(SetTracerProvider(Provider(data)));
  auto consumer = AttachTestParent(Parent(2));
  EXPECT_TRUE(std::move(future).get().ok());
  EXPECT_TRUE(CollectedSpans(data).empty());
}
TEST_F(StorageTracingTest, PreservesStorageErrorClassificationWithoutExportingMessages) {
  auto scope = AttachTestParent(Parent(1));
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
  auto scope = AttachTestParent(Parent(1));
  uint8_t out[4];
  auto* async = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  EXPECT_FALSE(async->ReadAtAsyncInto(0, 4, out).result().ok());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetStatus(), ot::StatusCode::kError);
}
TEST_F(StorageTracingTest, SynchronousExceptionsPropagateAndEndSpans) {
  auto scope = AttachTestParent(Parent(1));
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
  auto scope = AttachTestParent(Parent(1));
  EXPECT_THROW((void)RunAsync("submission", []() -> folly::SemiFuture<Result> { throw std::runtime_error("private"); }),
               std::runtime_error);
  auto submission_spans = CollectedSpans(data);
  ASSERT_EQ(submission_spans.size(), 1);
  EXPECT_EQ(submission_spans[0]->GetStatus(), ot::StatusCode::kError);
  auto deferred =
      RunAsync("deferred", [] { return folly::makeSemiFuture().deferValue([](folly::Unit) -> Result { throw 42; }); });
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
  auto scope = AttachTestParent(Parent(1));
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

TEST_F(StorageTracingTest, NativeCompletionAndAbandonmentOnlyExportWhenCallerDrains) {
  struct Observation {
    std::thread::id exporter_thread;
  };
  class SlowExporter final : public sdk::SpanExporter {
 public:
    explicit SlowExporter(std::shared_ptr<Observation> observation) : observation_(std::move(observation)) {}
    std::unique_ptr<sdk::Recordable> MakeRecordable() noexcept override { return inner.MakeRecordable(); }
    opentelemetry::sdk::common::ExportResult Export(
        const opentelemetry::nostd::span<std::unique_ptr<sdk::Recordable>>& spans) noexcept override {
      observation_->exporter_thread = std::this_thread::get_id();
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      return inner.Export(spans);
    }
    bool ForceFlush(std::chrono::microseconds timeout) noexcept override { return inner.ForceFlush(timeout); }
    bool Shutdown(std::chrono::microseconds timeout) noexcept override { return inner.Shutdown(timeout); }
    opentelemetry::exporter::memory::InMemorySpanExporter inner;
    std::shared_ptr<Observation> observation_;
  };
  auto observation = std::make_shared<Observation>();
  auto exporter = std::make_unique<SlowExporter>(observation);
  data = exporter->inner.GetData();
  ASSERT_STATUS_OK(SetTracerProvider(
      ProviderPtr(new sdk::TracerProvider(std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter))))));
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto future = arrow::Future<int64_t>::Make();
  {
    auto parent = AttachParent(Parent(1), queue);
    auto trace = OperationTrace::Native("native");
    (void)Observe(future, trace);
  }
  std::thread callback([&] { future.MarkFinished(4); });
  callback.join();
  EXPECT_TRUE(future.result().ok());
  // The slow synchronous exporter has not run on the completing thread.
  EXPECT_EQ(observation->exporter_thread, std::thread::id{});
  EXPECT_TRUE(data->GetSpans().empty());
  queue->Drain();
  EXPECT_EQ(observation->exporter_thread, std::this_thread::get_id());
  ASSERT_EQ(data->GetSpans().size(), 1);
  {
    auto parent = AttachParent(Parent(1), queue);
    auto abandoned = OperationTrace::Native("abandoned");
  }
  EXPECT_TRUE(data->GetSpans().empty());
  queue->Drain();
  auto spans = data->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_TRUE(opentelemetry::nostd::get<bool>(spans[0]->GetAttributes().at("storage.completion.unobserved")));
}

TEST_F(StorageTracingTest, MissingCompletionQueuePreservesNativeBusinessResult) {
  auto parent = AttachParent(Parent(1));
  auto before = GetTraceFailures();
  auto future = RunNativeAsync("native", [](OperationTrace) { return folly::makeSemiFuture(arrow::Status::OK()); });
  EXPECT_TRUE(future.isReady());
  EXPECT_TRUE(std::move(future).get().ok());
  EXPECT_TRUE(data->GetSpans().empty());
  EXPECT_EQ(GetTraceFailures().counts[static_cast<size_t>(TraceFailure::MissingCompletionQueue)],
            before.counts[static_cast<size_t>(TraceFailure::MissingCompletionQueue)] + 1);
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
    auto parent = AttachTestParent(Parent(1));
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
    auto parent = AttachTestParent(Parent(1));
    auto size = native->GetSizeAsync();
    ASSERT_TRUE(size.Wait(5));
    ASSERT_AND_ASSIGN(auto bytes, size.result());
    EXPECT_EQ(bytes, 6);
  }
  // The HEAD metadata continuation completes after its trace observer. No span
  // may be exported on the native callback thread, even with a simple processor.
  EXPECT_TRUE(data->GetSpans().empty());
  auto spans = CollectedSpans(data);
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.backend.request");
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(spans[0]->GetAttributes().at("storage.operation")), "head");
}

TEST_F(StorageTracingTest, NativeS3ReadPublishesAccountingBeforeReady) {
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
  auto parent = AttachTestParent(Parent(1));
  OperationTrace root("native-root");
  ContextScope scope(root.context());
  uint8_t bytes[3]{};
  auto borrowed = native->ReadAtAsyncInto(0, 3, bytes);
  auto owned = file->ReadAsync(file->io_context(), 3, 3);
  ASSERT_TRUE(borrowed.Wait(5));
  ASSERT_TRUE(owned.Wait(5));
  // Wait observes ready without waiting for Arrow's completion callbacks.
  root.Finish(arrow::Status::OK());
  EXPECT_EQ(borrowed.result().ValueOrDie(), 3);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(bytes), 3), "abc");
  EXPECT_EQ(owned.result().ValueOrDie()->ToString(), "def");
  auto spans = CollectedSpans(data);
  auto root_span = std::find_if(spans.begin(), spans.end(), [](const auto& span) {
    return span->GetName() == "native-root";
  });
  ASSERT_NE(root_span, spans.end());
  const auto& attrs = (*root_span)->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.reads")), 2);
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.io.returned_bytes")), 6);
  EXPECT_FALSE(attrs.contains("storage.io.incomplete"));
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
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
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
    auto parent = AttachParent(mode == 0 ? TraceParent{} : Parent(1), mode == 2 ? CompletionQueue() : nullptr);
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
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(1), queue);
  auto trace = OperationTrace::Native("native-race");
  std::vector<std::thread> finishers;
  for (size_t i = 0; i < 16; ++i)
    finishers.emplace_back([trace, queue] {
      trace.Finish(arrow::Status::OK());
      queue->Drain();
    });
  for (auto& thread : finishers) thread.join();
  queue->Drain();
  EXPECT_EQ(data->GetSpans().size(), 1);
}

TEST_F(StorageTracingTest, DiagnosticCountersDistinguishAllocationFromOrdinaryExceptions) {
  auto before = GetTraceFailures();
  try {
    throw std::bad_alloc();
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attach, &error);
  }
  try {
    throw std::runtime_error("private reason");
  } catch (const std::exception& error) {
    RecordFailure(TraceFailure::Attach, &error);
  }
  auto after = GetTraceFailures();
  auto index = static_cast<size_t>(TraceFailure::Attach);
  EXPECT_EQ(after.counts[index], before.counts[index] + 2);
  EXPECT_EQ(after.allocation_failures[index], before.allocation_failures[index] + 1);
  EXPECT_EQ(after.standard_exceptions[index], before.standard_exceptions[index] + 1);
}
}  // namespace
}  // namespace milvus_storage::tracing
