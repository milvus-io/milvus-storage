// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdlib>
#include <future>
#include <string_view>
#include <thread>

#include <arrow/array/array_primitive.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/memory.h>
#include <arrow/util/io_util.h>
#include <arrow/util/thread_pool.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gtest/gtest.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/samplers/always_on.h>
#include <opentelemetry/sdk/trace/samplers/parent.h>
#include <opentelemetry/sdk/trace/span_data.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>
#include <opentelemetry/trace/trace_state.h>
#include <parquet/arrow/writer.h>
#include <parquet/metadata.h>

#include "batch_provider.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/column_group_lazy_reader.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/parquet/folly_arrow_executor.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/writer.h"
#include "test_env.h"
#include "tracing/filesystem.h"
#include "tracing/runtime.h"
#include "vortex/vortex_bridge.h"

namespace milvus_storage::tracing {
namespace {
namespace sdk = opentelemetry::sdk::trace;
namespace ot = opentelemetry::trace;
using Memory = opentelemetry::exporter::memory::InMemorySpanData;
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
  auto processor = std::make_unique<sdk::BatchSpanProcessor>(std::move(exporter), sdk::BatchSpanProcessorOptions{});
  std::unique_ptr<sdk::Sampler> sampler = std::make_unique<sdk::AlwaysOnSampler>();
  if (parent_based)
    sampler = std::make_unique<sdk::ParentBasedSampler>(std::move(sampler));
  return ProviderPtr(new sdk::TracerProvider(std::move(processor), opentelemetry::sdk::resource::Resource::Create({}),
                                             std::move(sampler)));
}

class StorageTracingTest : public testing::Test {
  protected:
  void SetUp() override {
    provider = Provider(data);
    ASSERT_EQ(SetTracerProvider(provider), TraceConfigResult::kOk);
  }
  void TearDown() override {
    EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
    EXPECT_EQ(SetTraceOptions({}), TraceConfigResult::kOk);
  }

  void SetUpLocalRoot(api::Properties& options) {
    ASSERT_AND_ASSIGN(local_root, arrow::internal::TemporaryDir::Make("storage-tracing-"));
    ASSERT_EQ(api::SetValue(options, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    ASSERT_EQ(api::SetValue(options, PROPERTY_FS_ROOT_PATH, local_root->path().ToString().c_str()), std::nullopt);
  }

  auto Spans() {
    EXPECT_TRUE(static_cast<sdk::TracerProvider*>(provider.get())->ForceFlush(std::chrono::seconds(5)));
    return data->GetSpans();
  }

  ProviderPtr provider;
  std::shared_ptr<Memory> data;
  std::unique_ptr<arrow::internal::TemporaryDir> local_root;
};

arrow::Status Work(const char* name = "work") {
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
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(2));
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(2));
  EXPECT_TRUE(spans[0]->GetSpanContext().IsSampled());
}

TEST_F(StorageTracingTest, NativeParentAcceptsNullTraceState) {
  const ot::SpanContext upstream(ExpectedTrace(2), ExpectedSpan(2), ot::TraceFlags(1), true, nullptr);
  ASSERT_TRUE(upstream.IsValid());
  const TraceParent parent(upstream);
  EXPECT_EQ(ot::TraceId(parent.trace_id), upstream.trace_id());
  EXPECT_EQ(ot::SpanId(parent.span_id), upstream.span_id());
  EXPECT_EQ(parent.trace_flags, upstream.trace_flags().flags());
  EXPECT_EQ(parent.is_remote, upstream.IsRemote());
  EXPECT_TRUE(parent.tracestate.empty());
  auto attachment = AttachParent(parent);
  ASSERT_STATUS_OK(Work());
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetTraceId(), upstream.trace_id());
  EXPECT_EQ(spans.front()->GetParentSpanId(), upstream.span_id());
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
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 3);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[0]->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(2));
  EXPECT_EQ(spans[2]->GetTraceId(), spans[0]->GetTraceId());
  EXPECT_EQ(spans[0]->GetInstrumentationScope().GetName(), "milvus-storage");
  EXPECT_EQ(spans[0]->GetSpanContext().trace_state()->ToHeader(), "vendor=value");
}
TEST_F(StorageTracingTest, UnsampledParentIsNotPromotedToRoot) {
  ASSERT_EQ(SetTracerProvider(provider = Provider(data, true)), TraceConfigResult::kOk);
  auto parent = Parent(1);
  parent.trace_flags = 0;
  auto scope = AttachParent(parent);
  EXPECT_TRUE(Work().ok());
  EXPECT_TRUE(Spans().empty());
}
TEST_F(StorageTracingTest, UnconfiguredAndBasicFailOpen) {
  auto parent = AttachParent(Parent(1));
  EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  EXPECT_TRUE(Work().ok());
  EXPECT_TRUE(Spans().empty());
  ASSERT_EQ(SetTracerProvider(provider), TraceConfigResult::kOk);
#ifdef BUILD_WITH_FIU
  const auto failures = GetTraceFailures();
  {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_LOOKUP_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);
    EXPECT_TRUE(Work().ok());
  }
  EXPECT_GT(GetTraceFailures(), failures);
  EXPECT_TRUE(Spans().empty());
#endif
  EXPECT_TRUE(Work().ok());
  EXPECT_EQ(Spans().size(), 1);
}

using Buffer = std::shared_ptr<arrow::Buffer>;
using File = std::shared_ptr<arrow::io::RandomAccessFile>;

class AsyncFile final : public arrow::io::BufferReader, public NonBlockingRandomAccessFile {
  public:
  AsyncFile() : BufferReader(arrow::Buffer::FromString("abcdef")) {}

  arrow::Future<Buffer> ReadAsync(const arrow::io::IOContext& io, int64_t, int64_t) override {
    seen_executor = io.executor();
    return read;
  }

  std::vector<arrow::Future<Buffer>> ReadManyAsync(const arrow::io::IOContext& io,
                                                   const std::vector<arrow::io::ReadRange>& ranges) override {
    seen_executor = io.executor();
    EXPECT_EQ(ranges.size(), 2);
    ++many_calls;
    return {first, second};
  }

  arrow::Future<int64_t> ReadAtAsyncInto(int64_t offset, int64_t length, uint8_t* out) override {
    if (into.is_valid())
      return into;
    return ReadAt(offset, length, out);
  }
  arrow::Future<int64_t> GetSizeAsync() override { return size; }
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext&) override {
    return metadata;
  }

  arrow::internal::Executor* seen_executor = nullptr;
  int many_calls = 0;
  arrow::Future<Buffer> read = arrow::Future<Buffer>::Make();
  arrow::Future<Buffer> first = arrow::Future<Buffer>::Make();
  arrow::Future<Buffer> second = arrow::Future<Buffer>::Make();
  arrow::Future<int64_t> size = arrow::Future<int64_t>::Make();
  arrow::Future<int64_t> into;
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> metadata =
      arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
};

class AsyncFileSystem final : public arrow::fs::LocalFileSystem {
  public:
  arrow::Result<File> OpenInputFile(const std::string&) override { return File(ordinary); }
  arrow::Result<File> OpenInputFile(const arrow::fs::FileInfo&) override { return File(async); }
  arrow::Future<File> OpenInputFileAsync(const arrow::fs::FileInfo&) override { return open; }
  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& path) override {
    return arrow::fs::FileInfo(path, arrow::fs::FileType::File);
  }
  arrow::Future<arrow::fs::FileInfoVector> GetFileInfoAsync(const std::vector<std::string>& paths) override {
    EXPECT_EQ(paths, std::vector<std::string>{"root/file"});
    return info;
  }

  std::shared_ptr<arrow::io::BufferReader> ordinary =
      std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("ordinary"));
  std::shared_ptr<AsyncFile> async = std::make_shared<AsyncFile>();
  arrow::Future<File> open = arrow::Future<File>::Make();
  arrow::Future<arrow::fs::FileInfoVector> info = arrow::Future<arrow::fs::FileInfoVector>::Make();
};

class NullTracerProvider final : public ot::TracerProvider {
  public:
  using StringView = opentelemetry::nostd::string_view;
  using TracerPtr = opentelemetry::nostd::shared_ptr<ot::Tracer>;
#if OPENTELEMETRY_ABI_VERSION_NO >= 2
  TracerPtr GetTracer(StringView,
                      StringView,
                      StringView,
                      const opentelemetry::common::KeyValueIterable*) noexcept override {
    return {};
  }
#else
  TracerPtr GetTracer(StringView, StringView, StringView) noexcept override { return {}; }
#endif
};

TEST_F(StorageTracingTest, FilesystemDecorationRequiresProviderAndIoSpans) {
  auto proxy = std::make_shared<FileSystemProxy>("root", std::make_shared<AsyncFileSystem>());
  ProviderPtr invalid(new NullTracerProvider());
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  EXPECT_EQ(WrapFileSystem(proxy), proxy);
  EXPECT_EQ(SetTracerProvider(invalid), TraceConfigResult::kError);
  EXPECT_EQ(WrapFileSystem(proxy), proxy);

  ASSERT_EQ(SetTraceOptions({.io_spans = false}), TraceConfigResult::kOk);
  ASSERT_EQ(SetTracerProvider(provider), TraceConfigResult::kOk);
  EXPECT_EQ(WrapFileSystem(proxy), proxy);

  ASSERT_EQ(SetTraceOptions({}), TraceConfigResult::kOk);
  EXPECT_EQ(SetTracerProvider(invalid), TraceConfigResult::kError);
  auto wrapped = WrapFileSystem(proxy);
  ASSERT_NE(wrapped, proxy);
  auto parent = AttachParent(Parent(1));
  ASSERT_AND_ASSIGN(auto file, wrapped->OpenInputFile("file"));
  ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(0, 8));
  EXPECT_EQ(buffer->ToString(), "ordinary");
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetName(), "storage.fs.open");
  EXPECT_EQ(spans[1]->GetName(), "storage.fs.read");

  ASSERT_EQ(SetTraceOptions({.io_spans = false}), TraceConfigResult::kOk);
  ASSERT_AND_ASSIGN(buffer, file->ReadAt(0, 8));
  EXPECT_EQ(buffer->ToString(), "ordinary");
  EXPECT_TRUE(Spans().empty());
}

TEST_F(StorageTracingTest, FilesystemDecorationStaysOffBetweenDisabledConfigurations) {
  auto proxy = std::make_shared<FileSystemProxy>("root", std::make_shared<AsyncFileSystem>());
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  std::barrier start(2);
  std::atomic<bool> finished{false};
  std::thread writer([&] {
    start.arrive_and_wait();
    for (int i = 0; i < 10000; ++i) {
      // Clear one setting before enabling the other.
      EXPECT_EQ(SetTraceOptions({.io_spans = false}), TraceConfigResult::kOk);
      EXPECT_EQ(SetTracerProvider(provider), TraceConfigResult::kOk);
      EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
      EXPECT_EQ(SetTraceOptions({}), TraceConfigResult::kOk);
    }
    finished.store(true, std::memory_order_release);
  });
  start.arrive_and_wait();
  bool decorated;
  do {
    decorated = WrapFileSystem(proxy) != proxy;
  } while (!decorated && !finished.load(std::memory_order_acquire));
  writer.join();
  EXPECT_FALSE(decorated);
}

TEST_F(StorageTracingTest, FilesystemDecorationAgreesWithSettledConcurrentProviderUpdates) {
  auto proxy = std::make_shared<FileSystemProxy>("root", std::make_shared<AsyncFileSystem>());
  auto parent = AttachParent(Parent(1));
  std::barrier phase(2);
  constexpr int rounds = 128;
  std::thread clearer([&] {
    for (int i = 0; i < rounds; ++i) {
      phase.arrive_and_wait();
      EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
      phase.arrive_and_wait();
    }
  });
  for (int i = 0; i < rounds; ++i) {
    phase.arrive_and_wait();
    EXPECT_EQ(SetTracerProvider(provider), TraceConfigResult::kOk);
    phase.arrive_and_wait();
    OperationTrace trace("work");
    EXPECT_EQ(WrapFileSystem(proxy) != proxy, trace.NeedsCompletion());
    trace.Finish(arrow::Status::OK());
  }
  clearer.join();
}

TEST_F(StorageTracingTest, CachedFilesystemKeepsDecorationUntilRecreated) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_NO_FATAL_FAILURE(SetUpLocalRoot(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  auto& cache = FilesystemCache::getInstance();
  auto evict = folly::makeGuard([&] { EXPECT_TRUE(cache.evict(properties).ok()); });
  ASSERT_EQ(SetTraceOptions({.io_spans = false}), TraceConfigResult::kOk);
  ASSERT_AND_ASSIGN(auto unwrapped, cache.get(properties));

  ASSERT_EQ(SetTraceOptions({}), TraceConfigResult::kOk);
  ASSERT_AND_ASSIGN(auto cached, cache.get(properties));
  ASSERT_EQ(cached, unwrapped);
  auto parent = AttachParent(Parent(1));
  ASSERT_TRUE(cached->GetFileInfo("file").ok());
  EXPECT_TRUE(Spans().empty());

  ASSERT_STATUS_OK(cache.evict(properties));
  ASSERT_AND_ASSIGN(auto reopened, cache.get(properties));
  ASSERT_NE(reopened, cached);
  ASSERT_TRUE(cached->GetFileInfo("file").ok());
  ASSERT_TRUE(reopened->GetFileInfo("file").ok());
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetName(), "storage.fs.head");
}

void DrainFilesystemTracing(const arrow::io::IOContext& io) {
  auto* io_pool = dynamic_cast<arrow::internal::ThreadPool*>(io.executor());
  ASSERT_NE(io_pool, nullptr);
  io_pool->WaitForIdle();
  arrow::internal::GetCpuThreadPool()->WaitForIdle();
}

TEST_F(StorageTracingTest, HostDestroysBatchProviderBeforeStorageAndArrowCompletions) {
  for (bool replace : {false, true}) {
    SCOPED_TRACE(replace);
    auto events = std::make_shared<test::BatchExport>();
    auto old = test::BatchProvider(events);
    ASSERT_EQ(SetTracerProvider(old), TraceConfigResult::kOk);
    EXPECT_EQ(old.use_count(), 1);
    auto backend = std::make_shared<AsyncFileSystem>();
    auto fs = WrapFileSystem(std::make_shared<FileSystemProxy>("root", backend));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(arrow::fs::FileInfo("file", arrow::fs::FileType::File)));
    auto parent = AttachParent(Parent(1));
    OperationTrace sync("storage.read");
    folly::Promise<arrow::Status> promise;
    auto pending = RunAsync(
        "storage.read_task",
        [&](const OperationTrace& trace) {
          return promise.getSemiFuture().defer(CompleteAsync(trace, [](arrow::Status status) { return status; }));
        },
        "read");
    auto& io = arrow::io::default_io_context();
    auto read = file->ReadAsync(io, 0, 3);
    ASSERT_EQ(events->started.load(), 3);

    ASSERT_EQ(SetTracerProvider(replace ? provider : nullptr), TraceConfigResult::kOk);
    ASSERT_NO_FATAL_FAILURE(events->AssertHostShutdown(old));

    sync.Finish(arrow::Status::OK());
    folly::CPUThreadPoolExecutor pool(1);
    auto result = std::move(pending).via(&pool);
    promise.setValue(arrow::Status::OK());
    EXPECT_TRUE(std::move(result).get(std::chrono::seconds(5)).ok());
    backend->async->read.MarkFinished(arrow::Buffer::FromString("abc"));
    ASSERT_TRUE(read.Wait(5));
    ASSERT_TRUE(read.status().ok());
    DrainFilesystemTracing(io);
    EXPECT_EQ(events->exported.load(), 0);
    ASSERT_STATUS_OK(Work());
    EXPECT_EQ(Spans().size(), replace ? 1 : 0);
  }
}

struct CompletedSpans {
  struct Entry {
    std::unique_ptr<sdk::Recordable> span;
    std::thread::id thread;
  };
  std::array<Entry, 6> entries;
  std::atomic<size_t> count{0};
};

class CompletionProcessor final : public sdk::SpanProcessor {
  public:
  explicit CompletionProcessor(CompletedSpans& completed) : completed_(completed) {}
  std::unique_ptr<sdk::Recordable> MakeRecordable() noexcept override { return std::make_unique<sdk::SpanData>(); }
  void OnStart(sdk::Recordable&, const ot::SpanContext&) noexcept override {}
  void OnEnd(std::unique_ptr<sdk::Recordable>&& span) noexcept override {
    const auto index = completed_.count.fetch_add(1);
    if (index < completed_.entries.size())
      completed_.entries[index] = {std::move(span), std::this_thread::get_id()};
  }
  bool ForceFlush(std::chrono::microseconds) noexcept override { return true; }
  bool Shutdown(std::chrono::microseconds) noexcept override { return true; }

  private:
  CompletedSpans& completed_;
};

TEST_F(StorageTracingTest, PendingArrowCompletionsKeepProducerTimeAndEndOnThePool) {
  using Clock = std::chrono::steady_clock;
  CompletedSpans completed;
  auto reset_provider = folly::makeGuard([] { SetTracerProvider(nullptr); });
  auto completion_provider = std::make_shared<sdk::TracerProvider>(std::make_unique<CompletionProcessor>(completed));
  ASSERT_EQ(SetTracerProvider(completion_provider), TraceConfigResult::kOk);
  auto backend = std::make_shared<AsyncFileSystem>();
  auto fs = WrapFileSystem(std::make_shared<FileSystemProxy>("root", backend));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(arrow::fs::FileInfo("file", arrow::fs::FileType::File)));
  auto* capable = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(capable, nullptr);
  backend->async->into = arrow::Future<int64_t>::Make();

  auto& io = arrow::io::default_io_context();
  auto* pool = dynamic_cast<arrow::internal::ThreadPool*>(io.executor());
  ASSERT_NE(pool, nullptr);
  pool->WaitForIdle();
  const auto capacity = pool->GetCapacity();
  ASSERT_STATUS_OK(pool->SetCapacity(1));
  auto restore_capacity = folly::makeGuard([&] { EXPECT_TRUE(pool->SetCapacity(capacity).ok()); });
  std::promise<void> release;
  auto gate = release.get_future();
  ASSERT_STATUS_OK(pool->Spawn([gate = std::move(gate)] { gate.wait(); }));
  auto release_pool = folly::makeGuard([&] {
    release.set_value();
    DrainFilesystemTracing(io);
  });

  auto parent = AttachParent(Parent(1));
  const auto before_submission = Clock::now();
  auto read = file->ReadAsync(io, 10, 3);
  auto many = file->ReadManyAsync(io, {{0, 1}, {1, 2}});
  uint8_t out[3]{};
  auto into = capable->ReadAtAsyncInto(20, sizeof(out), out);
  auto metadata = file->ReadMetadataAsync(io);
  auto size = capable->GetSizeAsync();
  auto producer_finished = before_submission;
  std::thread::id producer_id;
  std::weak_ptr<arrow::Buffer> released_buffer;
  std::thread producer([&] {
    producer_id = std::this_thread::get_id();
    auto buffer = arrow::Buffer::FromString("abc");
    released_buffer = buffer;
    backend->async->read.MarkFinished(std::move(buffer));
    backend->async->first.MarkFinished(arrow::Buffer::FromString("a"));
    backend->async->into.MarkFinished(2);
    backend->async->metadata.MarkFinished(std::shared_ptr<const arrow::KeyValueMetadata>{});
    backend->async->size.MarkFinished(6);
    backend->async->second.MarkFinished(arrow::Buffer::FromString("bc"));
    producer_finished = Clock::now();
  });
  producer.join();
  EXPECT_TRUE(read.is_finished());
  EXPECT_TRUE(many.back().is_finished());
  EXPECT_TRUE(into.is_finished());
  EXPECT_TRUE(metadata.is_finished());
  EXPECT_TRUE(size.is_finished());
  EXPECT_EQ(completed.count.load(), 0);

  EXPECT_TRUE(capable->GetSizeAsync().is_finished());
  EXPECT_EQ(completed.count.load(), 1);
  read = {};
  backend->async->read = {};
  EXPECT_TRUE(released_buffer.expired());
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  // The whole producer phase bounds every recorded duration. Delay the worker
  // past that bound so using its End() timestamp would fail this check.
  const auto producer_window = producer_finished - before_submission;
  std::this_thread::sleep_until(producer_finished + producer_window + std::chrono::milliseconds(1));
  EXPECT_EQ(completed.count.load(), 1);
  release.set_value();
  release_pool.dismiss();
  DrainFilesystemTracing(io);
  ASSERT_EQ(completed.count.load(), completed.entries.size());
  EXPECT_EQ(completed.entries.front().thread, std::this_thread::get_id());
  for (size_t i = 1; i < completed.entries.size(); ++i) {
    const auto& entry = completed.entries[i];
    const auto& span = static_cast<const sdk::SpanData&>(*entry.span);
    EXPECT_NE(entry.thread, producer_id);
    EXPECT_EQ(span.GetParentSpanId(), ExpectedSpan(1));
    EXPECT_LE(span.GetDuration(), producer_window);
  }
}

using StorageTracingDeathTest = StorageTracingTest;

TEST_F(StorageTracingDeathTest, RejectedCompletionPreservesTheCancellationResultAndSpan) {
  // Shut down the global pool only in a fresh process.
  const auto style = GTEST_FLAG_GET(death_test_style);
  auto restore_style = folly::makeGuard([&] { GTEST_FLAG_SET(death_test_style, style); });
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        auto backend = std::make_shared<AsyncFileSystem>();
        auto fs = WrapFileSystem(std::make_shared<FileSystemProxy>("root", backend));
        auto file = fs->OpenInputFile(arrow::fs::FileInfo("file", arrow::fs::FileType::File));
        auto* pool = dynamic_cast<arrow::internal::ThreadPool*>(arrow::io::default_io_context().executor());
        if (!file.ok() || !pool)
          std::_Exit(1);
        auto* capable = dynamic_cast<NonBlockingRandomAccessFile*>(file->get());
        if (!capable)
          std::_Exit(1);
        auto parent = AttachParent(Parent(1));
        auto size = capable->GetSizeAsync();
        if (size.is_finished() || !pool->Shutdown().ok())
          std::_Exit(1);
        const auto failures = GetTraceFailures();
        auto cancelled = arrow::Status::Cancelled("cancelled size request");
        backend->async->size.MarkFinished(cancelled);
        auto spans = Spans();
        const bool finished = size.status() == cancelled && GetTraceFailures() > failures && spans.size() == 1 &&
                              spans[0]->GetParentSpanId() == ExpectedSpan(1) &&
                              spans[0]->GetStatus() == ot::StatusCode::kError;
        std::_Exit(finished ? 0 : 1);
      },
      testing::ExitedWithCode(0), "");
}

TEST_F(StorageTracingTest, ReadSpansIncludeOffsetsOnlyForPositionalReads) {
  auto fs = WrapFileSystem(std::make_shared<FileSystemProxy>("root", std::make_shared<AsyncFileSystem>()));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("file"));
  auto parent = AttachParent(Parent(1));
  char out;
  ASSERT_TRUE(file->Read(1, &out).ok());
  ASSERT_TRUE(file->Read(1).ok());
  ASSERT_TRUE(file->ReadAt(0, 1).ok());

  auto spans = Spans();
  ASSERT_EQ(spans.size(), 3);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetName(), "storage.fs.read");
  }
  EXPECT_FALSE(spans[0]->GetAttributes().contains("storage.offset"));
  EXPECT_FALSE(spans[1]->GetAttributes().contains("storage.offset"));
  const auto& attributes = spans[2]->GetAttributes();
  ASSERT_TRUE(attributes.contains("storage.offset"));
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attributes.at("storage.offset")), 0);
}

TEST_F(StorageTracingTest, ArrowDecoratorsPreservePublicOperations) {
  auto backend = std::make_shared<AsyncFileSystem>();
  auto fs = WrapFileSystem(std::make_shared<FileSystemProxy>("root", backend));
  ASSERT_EQ(fs->io_context().executor(), backend->io_context().executor());
  ASSERT_EQ(fs->base_fs(), backend);
  auto path = arrow::fs::FileInfo("file", arrow::fs::FileType::File);

  // Files opened without a parent can be read by subsequent traced callers.
  ASSERT_AND_ASSIGN(auto ordinary, fs->OpenInputFile("file"));
  EXPECT_FALSE(dynamic_cast<NonBlockingRandomAccessFile*>(ordinary.get()));
  EXPECT_EQ(ordinary->supports_zero_copy(), backend->ordinary->supports_zero_copy());
  EXPECT_EQ(&ordinary->io_context(), &backend->ordinary->io_context());

  auto parent = AttachParent(Parent(1));
  ASSERT_AND_ASSIGN(auto ordinary_bytes, ordinary->ReadAt(0, 20));
  EXPECT_EQ(ordinary_bytes->ToString(), "ordinary");
  ASSERT_AND_ASSIGN(auto sync_info, fs->GetFileInfo("file"));
  EXPECT_EQ(sync_info.path(), "file");
  auto pending_info = fs->GetFileInfoAsync({"file"});
  EXPECT_FALSE(pending_info.is_finished());
  backend->info.MarkFinished(arrow::fs::FileInfoVector{arrow::fs::FileInfo("root/file")});
  ASSERT_AND_ASSIGN(auto infos, pending_info.result());
  ASSERT_EQ(infos.size(), 1);
  EXPECT_EQ(infos[0].path(), "file");

  auto pending_open = fs->OpenInputFileAsync(path);
  EXPECT_FALSE(pending_open.is_finished());
  backend->open.MarkFinished(File(backend->async));
  ASSERT_AND_ASSIGN(auto file, pending_open.result());
  auto* capable = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(capable, nullptr);
  ASSERT_AND_ASSIGN(auto sync_file, fs->OpenInputFile(path));
  EXPECT_TRUE(dynamic_cast<NonBlockingRandomAccessFile*>(sync_file.get()));
  ASSERT_AND_ASSIGN(auto sync_size, file->GetSize());
  EXPECT_EQ(sync_size, 6);
  auto size = capable->GetSizeAsync();
  EXPECT_FALSE(size.is_finished());
  backend->async->size.MarkFinished(6);
  ASSERT_AND_ASSIGN(auto async_size, size.result());
  EXPECT_EQ(async_size, 6);

  folly::CPUThreadPoolExecutor pool(1);
  ASSERT_AND_ASSIGN(auto executor, parquet::MakeFollyArrowExecutor(&pool));
  arrow::io::IOContext io(executor.get());
  auto pending = file->ReadAsync(io, 1, 3);
  EXPECT_EQ(backend->async->seen_executor, executor.get());
  EXPECT_FALSE(pending.is_finished());
  auto failure = MakeExtendError(ExtendStatusCode::StorageTransientTimeout, "async backend failure");
  backend->async->read.MarkFinished(failure);
  EXPECT_EQ(pending.status(), failure);

  auto many = file->ReadManyAsync(io, {{0, 1}, {1, 2}});
  ASSERT_EQ(many.size(), 2);
  EXPECT_EQ(backend->async->many_calls, 1);
  EXPECT_EQ(backend->async->seen_executor, executor.get());
  backend->async->second.MarkFinished(arrow::Buffer::FromString("bc"));
  EXPECT_FALSE(many[0].is_finished());
  backend->async->first.MarkFinished(arrow::Buffer::FromString("a"));
  ASSERT_AND_ASSIGN(auto a, many[0].result());
  ASSERT_AND_ASSIGN(auto bc, many[1].result());
  EXPECT_EQ(a->ToString(), "a");
  EXPECT_EQ(bc->ToString(), "bc");

  uint8_t out[4]{};
  ASSERT_AND_ASSIGN(auto read, capable->ReadAtAsyncInto(4, sizeof(out), out).result());
  EXPECT_EQ(read, 2);
  EXPECT_EQ(std::string_view(reinterpret_cast<char*>(out), read), "ef");

  DrainFilesystemTracing(fs->io_context());
  auto spans = Spans();
  EXPECT_TRUE(std::all_of(spans.begin(), spans.end(),
                          [](const auto& span) { return span->GetParentSpanId() == ExpectedSpan(1); }));
  EXPECT_EQ(
      std::count_if(spans.begin(), spans.end(), [](const auto& span) { return span->GetName() == "storage.fs.head"; }),
      4);
  auto failed = std::find_if(spans.begin(), spans.end(),
                             [](const auto& span) { return span->GetStatus() == ot::StatusCode::kError; });
  ASSERT_NE(failed, spans.end());
  const auto& error_attributes = (*failed)->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(error_attributes.at("error.type")),
            ExtendStatusDetail(ExtendStatusCode::StorageTransientTimeout).CodeAsString());
  EXPECT_TRUE(opentelemetry::nostd::get<bool>(error_attributes.at("error.retryable")));
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [](const auto& span) {
                            const auto& attributes = span->GetAttributes();
                            return attributes.contains("storage.short_read") &&
                                   opentelemetry::nostd::get<bool>(attributes.at("storage.short_read"));
                          }),
            2);
  EXPECT_TRUE(std::any_of(spans.begin(), spans.end(), [](const auto& span) {
    const auto& attributes = span->GetAttributes();
    return attributes.contains("storage.range_count") &&
           opentelemetry::nostd::get<int64_t>(attributes.at("storage.returned_bytes")) == 3;
  }));

  EXPECT_EQ(SetTraceOptions({.io_spans = false}), TraceConfigResult::kOk);
  EXPECT_TRUE(file->GetSize().ok());
  EXPECT_TRUE(Work("logical").ok());
  spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "logical");
}

TEST_F(StorageTracingTest, TalonRoutingKeepsTheConcreteFile) {
  class BlockingOrigin final : public arrow::fs::LocalFileSystem {
    arrow::Result<File> OpenInputFile(const arrow::fs::FileInfo&) override {
      return File(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString("abcdef")));
    }
  };
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.bucket_name = "bucket";
  config.talon_mode = TalonMode::Full;
  config.talon_open_only = true;
  config.talon_coordinator = "127.0.0.1:7000";
  config.talon_block_size = 8388608;
  ASSERT_AND_ASSIGN(auto talon_fs, TalonFileSystemProducer(config, std::make_shared<BlockingOrigin>()).Make());
  auto fs = WrapFileSystem(std::make_shared<FileSystemProxy>(config.bucket_name, std::move(talon_fs)));
  auto parent = AttachParent(Parent(1));
  arrow::fs::FileInfo info("file", arrow::fs::FileType::File);
  info.set_size(6);
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));

  auto* exact = dynamic_cast<talon::internal::TalonInputFile*>(file.get());
  ASSERT_NE(exact, nullptr);
  EXPECT_FALSE(talon::internal::ControlTalonForFile(file.get(), false));
  uint8_t out[2]{};
  ASSERT_AND_ASSIGN(auto size, exact->ReadExactAtAsync(4, sizeof(out), out).result());
  EXPECT_EQ(size, 2);
  EXPECT_EQ(std::string_view(reinterpret_cast<char*>(out), size), "ef");
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.fs.open");
}

TEST_F(StorageTracingTest, FollyArrowExecutorKeepsTheSelectedExecutorAndCaller) {
  folly::CPUThreadPoolExecutor pool(1);
  auto executor_result = [&] {
    auto parent = AttachParent(Parent(1));
    return parquet::MakeFollyArrowExecutor(&pool);
  }();
  ASSERT_AND_ASSIGN(auto executor, std::move(executor_result));
  auto other = AttachParent(Parent(2));
  std::promise<arrow::Status> complete;
  ASSERT_STATUS_OK(executor->Spawn([&] { complete.set_value(Work()); }));
  EXPECT_TRUE(complete.get_future().get().ok());
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
}

TEST_F(StorageTracingTest, ColumnGroupEntriesKeepSeparateParentsWithSharedMetadata) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_NO_FATAL_FAILURE(SetUpLocalRoot(options));
  ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  const auto dir = GetTestBasePath("storage-tracing-column-groups");
  ASSERT_STATUS_OK(CreateTestDir(fs, dir));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("parquet", schema));
  auto writer = Writer::create(dir, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 1);
  MetadataCache cache(true);
  const auto& columns = groups->front()->columns;
  auto warm_cache = [&] {
    auto parent = AttachParent(Parent(4));
    return ColumnGroupReader::create(schema, groups->front(), columns, properties, {}, "", cache);
  }();
  ASSERT_AND_ASSIGN(auto chunk, std::move(warm_cache));
  EXPECT_FALSE(Spans().empty());
  ASSERT_AND_ASSIGN(auto lazy, ColumnGroupLazyReader::create(schema, groups->front(), properties, columns, {}, cache));
  auto tasks = ChunkTask::Build({0}, [&](int64_t index) -> const ChunkInfo& { return chunk->get_chunk_info(index); });
  ASSERT_EQ(tasks.size(), 1);

  auto pending_chunk = [&] {
    auto parent = AttachParent(Parent(1));
    return chunk->get_chunks_async(tasks[0]);
  }();
  auto pending_take = [&] {
    auto parent = AttachParent(Parent(2));
    return lazy->take_async(TakeTask{.file_offsets = {0, 3, 7}});
  }();
  folly::CPUThreadPoolExecutor pool(2);
  auto chunks = std::move(pending_chunk).via(&pool);
  auto table = std::move(pending_take).via(&pool);
  ASSERT_AND_ASSIGN(auto batches, std::move(chunks).get());
  ASSERT_AND_ASSIGN(auto taken, std::move(table).get());
  ASSERT_EQ(batches.size(), 1);
  EXPECT_EQ(taken->num_rows(), 3);
  {
    auto parent = AttachParent(Parent(3));
    ASSERT_AND_ASSIGN(auto sync, chunk->get_chunk(0));
    EXPECT_TRUE(sync->Equals(*batches[0]));
  }
  {
    auto parent = AttachParent(Parent(5));
    ASSERT_AND_ASSIGN(auto sync, chunk->get_chunks({0}));
    ASSERT_EQ(sync.size(), 1);
    EXPECT_TRUE(sync[0]->Equals(*batches[0]));
  }
  {
    auto parent = AttachParent(Parent(6));
    ASSERT_AND_ASSIGN(auto sync, lazy->take({0, 3, 7}));
    EXPECT_TRUE(sync->Equals(*taken));
  }
  DrainFilesystemTracing(fs->io_context());
  auto spans = Spans();
  EXPECT_TRUE(std::none_of(spans.begin(), spans.end(),
                           [](const auto& span) { return span->GetTraceId() == ExpectedTrace(4); }));
  for (uint8_t id : {1, 2, 3}) {
    auto entry = std::find_if(spans.begin(), spans.end(), [id](const auto& span) {
      return span->GetTraceId() == ExpectedTrace(id) && span->GetParentSpanId() == ExpectedSpan(id);
    });
    ASSERT_NE(entry, spans.end()) << +id;
    EXPECT_EQ((*entry)->GetName(), id == 3 ? "storage.read" : "storage.read_task");
    EXPECT_NE((*entry)->GetStatus(), ot::StatusCode::kError);
    EXPECT_TRUE(std::any_of(spans.begin(), spans.end(), [id, &entry](const auto& span) {
      return span->GetName() == "storage.fs.read" && span->GetTraceId() == ExpectedTrace(id) &&
             span->GetParentSpanId() == (*entry)->GetSpanId();
    })) << +id;
  }
  for (uint8_t id : {1, 2, 5, 6}) {
    auto task = std::find_if(spans.begin(), spans.end(), [id](const auto& span) {
      return span->GetName() == "storage.read_task" && span->GetTraceId() == ExpectedTrace(id);
    });
    ASSERT_NE(task, spans.end()) << +id;
    const auto& attributes = (*task)->GetAttributes();
    ASSERT_TRUE(attributes.contains("storage.format"));
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("storage.format")), "parquet");
  }
  ASSERT_STATUS_OK(DeleteTestDir(fs, dir));
}

class ParquetReadTracingTest : public StorageTracingTest {
  protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(StorageTracingTest::SetUp());
    using namespace milvus_storage::api;
    Properties options;
    ASSERT_NO_FATAL_FAILURE(SetUpLocalRoot(options));
    ASSERT_EQ(SetValue(options, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
    ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
    properties = std::make_shared<const Properties>(std::move(options));
    ASSERT_AND_ASSIGN(fs, GetFileSystem(properties));
    dir = GetTestBasePath("storage-tracing-reader");
    ASSERT_STATUS_OK(CreateTestDir(fs, dir));

    ASSERT_AND_ASSIGN(schema, CreateTestSchema());
    ASSERT_AND_ASSIGN(auto first, CreateTestData(schema));
    ASSERT_AND_ASSIGN(auto second, CreateTestData(schema, first->num_rows()));
    auto group = std::make_shared<ColumnGroup>();
    group->format = "parquet";
    group->columns = schema->field_names();
    group->files.push_back({.path = dir + "/data.parquet", .start_index = 0, .end_index = 2 * first->num_rows()});
    groups = std::make_shared<ColumnGroups>(ColumnGroups{group});
    ASSERT_AND_ASSIGN(auto sink, fs->OpenOutputStream(group->files.front().path));
    ASSERT_AND_ASSIGN(auto writer, ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*first));
    ASSERT_STATUS_OK(writer->NewBufferedRowGroup());
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*second));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
  }

  void TearDown() override {
    if (fs && !dir.empty()) {
      EXPECT_TRUE(DeleteTestDir(fs, dir).ok());
    }
    StorageTracingTest::TearDown();
  }

  void DrainIo() { DrainFilesystemTracing(fs->io_context()); }

  std::shared_ptr<const api::Properties> properties;
  ArrowFileSystemPtr fs;
  std::string dir;
  std::shared_ptr<arrow::Schema> schema;
  std::shared_ptr<api::ColumnGroups> groups;
};

TEST_F(ParquetReadTracingTest, ColdAsyncUnknownSizeHeadBelongsToSubmittingTask) {
  using namespace milvus_storage::api;
  const auto& group = groups->front();
  ASSERT_EQ(group->files.front().Get<uint64_t>(kPropertyFileSize), 0);
  ASSERT_AND_ASSIGN(auto chunk,
                    ColumnGroupReader::create(schema, group, group->columns, properties, {}, "", MetadataCache(false)));
  const auto tasks = ChunkTask::Build({0}, [&](int64_t i) -> const ChunkInfo& { return chunk->get_chunk_info(i); });
  ASSERT_EQ(tasks.size(), 1);

  auto parent = AttachParent(Parent(1));
  folly::CPUThreadPoolExecutor pool(1);
  ASSERT_AND_ASSIGN(auto batches, chunk->get_chunks_async(tasks.front()).via(&pool).get());
  ASSERT_EQ(batches.size(), 1);
  EXPECT_GT(batches[0]->num_rows(), 0);
  DrainIo();

  auto spans = Spans();
  auto task = std::find_if(spans.begin(), spans.end(), [](const auto& span) {
    return span->GetName() == "storage.read_task" && span->GetParentSpanId() == ExpectedSpan(1);
  });
  ASSERT_NE(task, spans.end());
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [&](const auto& span) {
                            return span->GetName() == "storage.fs.head" && span->GetTraceId() == ExpectedTrace(1) &&
                                   span->GetParentSpanId() == (*task)->GetSpanId();
                          }),
            1);
}

TEST_F(ParquetReadTracingTest, ReaderEntriesEncloseResults) {
  auto reader = api::Reader::create(groups, schema, nullptr, properties);
  ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk_reader(0));
  {
    auto parent = AttachParent(Parent(1));
    ASSERT_AND_ASSIGN(auto batches, chunk->get_chunks({0}, 1));
    ASSERT_EQ(batches.size(), 1);
  }
  DrainIo();
  auto sync = Spans();

  auto pending = [&] {
    auto parent = AttachParent(Parent(2));
    return chunk->get_chunks_async({0}, 1);
  }();
  folly::CPUThreadPoolExecutor pool(1);
  std::promise<void> release;
  pool.add([wait = release.get_future()] { wait.wait(); });
  const auto blocked_since = std::chrono::steady_clock::now();
  auto running = std::move(pending).via(&pool);
  EXPECT_FALSE(running.isReady());
  EXPECT_TRUE(Spans().empty());
  const auto blocked_for = std::chrono::steady_clock::now() - blocked_since;
  release.set_value();
  ASSERT_AND_ASSIGN(auto batches, std::move(running).get());
  ASSERT_EQ(batches.size(), 1);
  DrainIo();
  auto async = Spans();

  auto check_chain = [&](const auto& spans, uint8_t id, bool synchronous) {
    auto child = [&](ot::SpanId parent, opentelemetry::nostd::string_view name) {
      return std::find_if(spans.begin(), spans.end(), [&](const auto& span) {
        return span->GetTraceId() == ExpectedTrace(id) && span->GetParentSpanId() == parent && span->GetName() == name;
      });
    };
    auto entry = child(ExpectedSpan(id), "storage.read");
    ASSERT_NE(entry, spans.end());
    EXPECT_NE((*entry)->GetStatus(), ot::StatusCode::kError);
    auto read = entry;
    if (synchronous) {
      read = child((*entry)->GetSpanId(), "storage.read");
      ASSERT_NE(read, spans.end());
    } else {
      EXPECT_GE((*entry)->GetDuration(), blocked_for);
    }
    auto task = child((*read)->GetSpanId(), "storage.read_task");
    ASSERT_NE(task, spans.end());
    EXPECT_NE(child((*task)->GetSpanId(), "storage.fs.read"), spans.end());
  };
  check_chain(sync, 1, true);
  check_chain(async, 2, false);

  {
    auto parent = AttachParent(Parent(3));
    auto invalid = chunk->get_chunks_async({-1}, 1).get();
    EXPECT_TRUE(invalid.status().IsInvalid());
  }
  auto invalid = Spans();
  ASSERT_EQ(invalid.size(), 1);
  EXPECT_EQ(invalid[0]->GetName(), "storage.read");
  EXPECT_EQ(invalid[0]->GetTraceId(), ExpectedTrace(3));
  EXPECT_EQ(invalid[0]->GetParentSpanId(), ExpectedSpan(3));
  EXPECT_EQ(invalid[0]->GetStatus(), ot::StatusCode::kError);
}

class SharedParquetFileSystem final : public arrow::fs::LocalFileSystem {
  public:
  explicit SharedParquetFileSystem(File file) : file_(std::move(file)) {}

  arrow::Result<File> OpenInputFile(const std::string&) override { return file_; }
  arrow::Result<File> OpenInputFile(const arrow::fs::FileInfo&) override { return file_; }

  private:
  File file_;
};

TEST_F(ParquetReadTracingTest, SameTraceTasksAttributeReadsOnTheSameFile) {
  using namespace milvus_storage::api;
  using FormatReader = milvus_storage::parquet::ParquetFormatReader;
  using Trait = FormatReader::MetaTrait;
  const auto& group = groups->front();
  const auto& file = group->files.front();
  ASSERT_AND_ASSIGN(auto metadata, Trait::load_metadata(file, properties, {}));
  ASSERT_EQ(metadata->payload.parquet_metadata->num_row_groups(), 2);
  const auto second_row_group = metadata->payload.parquet_metadata->RowGroup(1);
  const auto second_column = second_row_group->ColumnChunk(0);
  const auto second_offset = second_column->has_dictionary_page() ? second_column->dictionary_page_offset()
                                                                  : second_column->data_page_offset();

  // Both format readers receive this exact decorated file, opened without a request parent.
  ASSERT_AND_ASSIGN(auto shared_file, fs->OpenInputFile(file.path));
  auto snapshot = std::make_shared<Trait::Metadata>(*metadata);
  snapshot->payload.fs = std::make_shared<SharedParquetFileSystem>(shared_file);
  MetadataCache cache(true);
  ASSERT_STATUS_OK(cache.get<FormatReader>()->add(Trait::cache_key(file), snapshot));
  ASSERT_AND_ASSIGN(auto chunk, ColumnGroupReader::create(schema, group, group->columns, properties, {}, "", cache));
  ASSERT_EQ(chunk->total_number_of_chunks(), 2);
  auto submit = [&](int64_t index, uint8_t parent_id) {
    auto parent = Parent(parent_id);
    parent.trace_id = Parent(1).trace_id;
    auto scope = AttachParent(parent);
    auto tasks = ChunkTask::Build({index}, [&](int64_t i) -> const ChunkInfo& { return chunk->get_chunk_info(i); });
    return chunk->get_chunks_async(tasks.front());
  };
  auto first = submit(0, 2);
  auto second = submit(1, 3);
  EXPECT_FALSE(first.isReady());
  EXPECT_FALSE(second.isReady());
  EXPECT_TRUE(Spans().empty());
  folly::CPUThreadPoolExecutor pool(2);
  auto first_result = std::move(first).via(&pool);
  auto second_result = std::move(second).via(&pool);
  ASSERT_AND_ASSIGN(auto first_batches, std::move(first_result).get());
  ASSERT_AND_ASSIGN(auto second_batches, std::move(second_result).get());
  ASSERT_EQ(first_batches.size(), 1);
  ASSERT_EQ(second_batches.size(), 1);
  EXPECT_EQ(static_cast<const arrow::Int64Array&>(*first_batches[0]->column(0)).Value(0), 0);
  EXPECT_EQ(static_cast<const arrow::Int64Array&>(*second_batches[0]->column(0)).Value(0),
            metadata->payload.parquet_metadata->RowGroup(0)->num_rows());
  chunk.reset();
  DrainIo();

  auto spans = Spans();
  std::array<ot::SpanId, 2> task_ids;
  for (size_t i = 0; i < task_ids.size(); ++i) {
    auto task = std::find_if(spans.begin(), spans.end(), [&](const auto& span) {
      return span->GetName() == "storage.read_task" && span->GetTraceId() == ExpectedTrace(1) &&
             span->GetParentSpanId() == ExpectedSpan(i + 2);
    });
    ASSERT_NE(task, spans.end());
    task_ids[i] = (*task)->GetSpanId();
  }
  std::array<size_t, 2> reads{};
  for (const auto& span : spans) {
    if (span->GetName() != "storage.fs.read") {
      continue;
    }
    ASSERT_EQ(span->GetTraceId(), ExpectedTrace(1));
    const auto& attrs = span->GetAttributes();
    ASSERT_TRUE(attrs.contains("storage.offset"));
    const size_t row_group = opentelemetry::nostd::get<int64_t>(attrs.at("storage.offset")) >= second_offset;
    EXPECT_EQ(span->GetParentSpanId(), task_ids[row_group]);
    ++reads[row_group];
  }
  EXPECT_GT(reads[0], 0);
  EXPECT_GT(reads[1], 0);
}

TEST_F(StorageTracingTest, TokioFooterCrossesFfiAndSharedDriverStaysNeutral) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_NO_FATAL_FAILURE(SetUpLocalRoot(options));
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  const auto dir = GetTestBasePath("storage-tracing-tokio");
  ASSERT_STATUS_OK(CreateTestDir(fs, dir));
  const auto path = dir + "/data.vortex";
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs, schema, path, properties));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto object, writer->Close());

  FileSystemWrapper wrapper(fs);
  std::promise<arrow::Result<std::unique_ptr<vortex::VortexFile>>> opened;
  {
    auto parent = AttachParent(Parent(1));
    vortex::vortex_open_file_async(
        reinterpret_cast<uint8_t*>(&wrapper), path.data(), path.size(), object.Get<uint64_t>(kPropertyFileSize),
        object.Get<uint64_t>(kPropertyFooterSize), false,
        [](void* state, uintptr_t handle, const char* message) {
          auto& promise = *static_cast<decltype(opened)*>(state);
          if (message) {
            promise.set_value(arrow::Status::IOError(message));
            vortex::vortex_free_error_string(const_cast<char*>(message));
          } else {
            promise.set_value(vortex::VortexFile::FromRawHandle(handle));
          }
        },
        &opened);
  }
  ASSERT_AND_ASSIGN(auto file, opened.get_future().get());
  auto spans = Spans();
  EXPECT_TRUE(std::any_of(spans.begin(), spans.end(), [](const auto& span) {
    return span->GetName() == "storage.fs.read" && span->GetTraceId() == ExpectedTrace(1) &&
           span->GetParentSpanId() == ExpectedSpan(1);
  }));

  auto other = AttachParent(Parent(2));
  ASSERT_AND_ASSIGN(auto scan, file->CreateScanBuilder({1024 * 1024, 1024 * 1024}));
  scan.WithRowRange(0, 1);
  ASSERT_AND_ASSIGN(auto stream, std::move(scan).IntoStream());
  ASSERT_AND_ASSIGN(auto reader, arrow::ImportRecordBatchReader(&stream));
  ASSERT_AND_ASSIGN(auto read, reader->Next());
  ASSERT_NE(read, nullptr);
  EXPECT_EQ(read->num_rows(), 1);
  spans = Spans();
  EXPECT_TRUE(std::none_of(spans.begin(), spans.end(),
                           [](const auto& span) { return span->GetTraceId() == ExpectedTrace(1); }));
  ASSERT_STATUS_OK(DeleteTestDir(fs, dir));
}

}  // namespace
}  // namespace milvus_storage::tracing
