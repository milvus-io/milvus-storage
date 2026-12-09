// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <future>
#include <arrow/filesystem/localfs.h>
#include <arrow/c/bridge.h>
#include <stdexcept>
#include <folly/executors/ManualExecutor.h>
#include <arrow/io/memory.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/json.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>
#include <opentelemetry/sdk/trace/samplers/parent.h>
#include <opentelemetry/sdk/trace/samplers/always_on.h>
#include "tracing/runtime.h"
#include "milvus-storage/common/fiu_local.h"
#include <opentelemetry/trace/trace_state.h>
#include "tracing_bridge.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_filesystem_c.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/writer.h"
#include "test_env.h"
#include "milvus-storage/common/extend_status.h"
#include "tracing/filesystem.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/filesystem/s3/s3_filesystem.h"
#include "milvus-storage/filesystem/s3/s3_filesystem_producer.h"
#include "vortex/vortex_bridge.h"
#include "paimon/paimon_bridge.h"
#include <arrow/util/io_util.h>
#include <cstdlib>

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

  auto Spans() {
    EXPECT_TRUE(static_cast<sdk::TracerProvider*>(provider.get())->ForceFlush(std::chrono::seconds(5)));
    return data->GetSpans();
  }

  auto FormatOpens() {
    auto spans = Spans();
    std::erase_if(spans, [](const auto& span) { return span->GetName() != "storage.format.open"; });
    return spans;
  }

  ProviderPtr provider;
  std::shared_ptr<Memory> data;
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
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(2));
}

TEST_F(StorageTracingTest, PendingSpanKeepsItsProviderAcrossReplacement) {
  auto parent = AttachParent(Parent(1));
  OperationTrace pending("old");
  std::shared_ptr<Memory> new_data;
  auto replacement = Provider(new_data);
  ASSERT_EQ(SetTracerProvider(replacement), TraceConfigResult::kOk);
  {
    ContextScope scope(pending.context());
    EXPECT_TRUE(Work("new child").ok());
  }
  pending.Finish(arrow::Status::OK());
  auto old = Spans();
  ASSERT_EQ(old.size(), 1);
  ASSERT_EQ(old.front()->GetName(), "old");
  EXPECT_TRUE(static_cast<sdk::TracerProvider*>(replacement.get())->ForceFlush(std::chrono::seconds(5)));
  auto spans = new_data->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans.front()->GetParentSpanId(), old.front()->GetSpanId());
  EXPECT_EQ(spans.front()->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
}

#ifdef BUILD_WITH_FIU
TEST_F(StorageTracingTest, ColdContextLookupFailurePreservesBusinessStatus) {
  const auto before = GetTraceFailures();
  const auto original = arrow::Status::Invalid("original");
  std::thread cold([&] {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_LOOKUP_FAIL);
    EXPECT_EQ(fault.enable_result(), 0);
    EXPECT_EQ(tracing::Run("failed lookup", [&] { return original; }), original);
    auto parent = AttachParent(Parent(1));
    EXPECT_TRUE(Work().ok());
  });
  cold.join();
  EXPECT_EQ(GetTraceFailures(), before + 1);

  auto parent = AttachParent(Parent(2));
  {
    ScopedFiuFault fault(FIUKEY_TRACING_CONTEXT_LOOKUP_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);
    ContextScope failed_mask(nullptr);
    EXPECT_TRUE(Work().ok());
  }
  EXPECT_EQ(GetTraceFailures(), before + 2);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(spans[1]->GetTraceId(), ExpectedTrace(2));
}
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
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetTraceId(), ExpectedTrace(1));
}

#endif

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
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 5);
  // Native completion order can differ from I/O order.
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [](const auto& span) { return span->GetStatus() == ot::StatusCode::kError; }),
            1);
  ASSERT_EQ(SetTraceOptions({false}), TraceConfigResult::kOk);
  EXPECT_TRUE(tracing::Run("storage.read", [&] { return file->ReadAt(0, 2); }).ok());
  spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.read");
}
TEST_F(StorageTracingTest, PreservesStorageErrorClassificationWithoutExportingMessages) {
  auto scope = AttachParent(Parent(1));
  auto error = MakeExtendError(ExtendStatusCode::StorageTransientTimeout, "secret object path");
  auto result = tracing::Run("storage.read", [&] { return error; });
  EXPECT_EQ(result, error);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  const auto& attrs = spans[0]->GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("error.type")),
            ExtendStatusDetail::UnwrapStatus(error)->CodeAsString());
  EXPECT_TRUE(opentelemetry::nostd::get<bool>(attrs.at("error.retryable")));
  EXPECT_TRUE(spans[0]->GetDescription().empty());
}
TEST_F(StorageTracingTest, SynchronousExceptionsPropagateAndEndSpans) {
  auto scope = AttachParent(Parent(1));
  EXPECT_THROW((void)tracing::Run("status", []() -> arrow::Status { throw std::runtime_error("private path"); }),
               std::runtime_error);
  EXPECT_THROW((void)tracing::Run("result", []() -> arrow::Result<int64_t> { throw 42; }), int);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
    EXPECT_TRUE(span->GetDescription().empty());
    EXPECT_EQ(span->GetAttributes().count("storage.completion.unobserved"), 0);
  }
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
  executor.drain();
  ASSERT_FALSE(leader.isReady());
  ASSERT_FALSE(follower.isReady());
  source.setValue(metadata);
  executor.drain();
  ASSERT_TRUE(leader.isReady());
  ASSERT_TRUE(follower.isReady());
  EXPECT_EQ(std::move(leader).get().ValueOrDie(), metadata);
  EXPECT_EQ(std::move(follower).get().ValueOrDie(), metadata);
  auto parent = AttachParent(Parent(3));
  auto hit = tracing::Run("cache caller", [&] {
    return cache->get_or_open("key", []() -> Cache::MetadataResult {
      ADD_FAILURE() << "cache hit loaded metadata";
      return arrow::Status::Invalid("duplicate load");
    });
  });
  EXPECT_EQ(hit.ValueOrDie(), metadata);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 3);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetName(), "cache caller");
    const bool hit = span->GetTraceId() == ExpectedTrace(3);
    const bool leader = span->GetTraceId() == ExpectedTrace(1);
    ASSERT_EQ(span->GetEvents().size(), 1);
    const auto& event = span->GetEvents().front();
    EXPECT_EQ(event.GetName(), "storage.cache.lookup");
    const auto& attributes = event.GetAttributes();
    EXPECT_EQ(opentelemetry::nostd::get<bool>(attributes.at("cache.hit")), hit);
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("cache.role")), hit      ? "hit"
                                                                                   : leader ? "leader"
                                                                                            : "follower");
  }
}

TEST_F(StorageTracingTest, ReaderOpenRecordsEachMetadataLookupForOneFile) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  auto properties = std::make_shared<const Properties>(std::move(options));
  ASSERT_AND_ASSIGN(auto fs, GetFileSystem(properties));
  const auto dir = GetTestBasePath("storage-tracing-reader-cache");
  ASSERT_STATUS_OK(CreateTestDir(fs, dir));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy("parquet", schema));
  auto writer = Writer::create(dir, schema, std::move(policy), properties);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto groups, writer->close());
  ASSERT_EQ(groups->size(), 1);
  auto& files = groups->front()->files;
  ASSERT_EQ(files.size(), 1);
  auto second = files.front();
  const auto middle = second.start_index + (second.end_index - second.start_index) / 2;
  ASSERT_GT(middle, second.start_index);
  files.front().end_index = middle;
  second.start_index = middle;
  files.push_back(std::move(second));

  auto reader = Reader::create(groups, schema, nullptr, properties);
  for (const bool warm : {false, true}) {
    auto parent = AttachParent(Parent(warm ? 2 : 1));
    ASSERT_AND_ASSIGN(auto batches, reader->get_record_batch_reader());
    ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
    EXPECT_EQ(table->num_rows(), batch->num_rows());
    auto spans = Spans();
    std::erase_if(spans, [](const auto& span) { return span->GetName() != "storage.open"; });
    ASSERT_EQ(spans.size(), 1);
    const auto& events = spans.front()->GetEvents();
    ASSERT_EQ(events.size(), 2);
    for (size_t i = 0; i < events.size(); ++i) {
      const bool hit = warm || i == 1;
      EXPECT_EQ(events[i].GetName(), "storage.cache.lookup");
      const auto& attributes = events[i].GetAttributes();
      EXPECT_EQ(opentelemetry::nostd::get<bool>(attributes.at("cache.hit")), hit);
      EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("cache.role")), hit ? "hit" : "leader");
    }
  }
  ASSERT_STATUS_OK(DeleteTestDir(fs, dir));
}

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
    folly::CPUThreadPoolExecutor first_executor(1), second_executor(1);
    auto make_read = [&](uint8_t id) {
      auto scope = AttachParent(Parent(id));
      return reader->take_async({0, 3, 7}, 2);
    };
    auto first = make_read(1).via(&first_executor);
    auto second = make_read(2).via(&second_executor);
    ASSERT_AND_ASSIGN(auto first_table, std::move(first).get());
    ASSERT_AND_ASSIGN(auto second_table, std::move(second).get());
    EXPECT_TRUE(first_table->Equals(*second_table));
    auto spans = Spans();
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

TEST_F(StorageTracingTest, ColdPaimonAndIcebergMetadataOpenAndProjectionFailure) {
  using namespace milvus_storage::api;
  if (IsCloudEnv())
    GTEST_SKIP() << "Table fixtures require a local filesystem";
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("storage-tracing-table-"));
  const auto table_path = dir->path().ToString() + "table";
  ASSERT_STATUS_OK(paimon::CreateTestTable(table_path, 10, "append").status());
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  ASSERT_EQ(SetValue(options, PROPERTY_FS_ROOT_PATH, "/"), std::nullopt);
  ASSERT_EQ(SetValue(options, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  ASSERT_AND_ASSIGN(auto* paimon_format, Format::get(LOON_FORMAT_PAIMON_TABLE));
  for (const bool split : {true, false}) {
    const auto* format = split ? "paimon" : "iceberg";
    SCOPED_TRACE(format);
    ASSERT_EQ(SetValue(options, PROPERTY_PAIMON_SCAN_MODE, split ? "data-split" : "direct-file"), std::nullopt);
    auto properties = std::make_shared<const Properties>(options);
    auto group = std::make_shared<ColumnGroup>();
    group->columns = {"id"};
    group->format = split ? LOON_FORMAT_PAIMON_TABLE : LOON_FORMAT_ICEBERG_TABLE;
    ASSERT_AND_ASSIGN(group->files, paimon_format->explore(table_path, properties));
    ASSERT_EQ(group->files.size(), 1);
    if (!split)
      group->files.front().properties.erase(kPropertyMetadata);
    MetadataCache cache;
    auto create = [&] { return ColumnGroupReader::create(nullptr, group, {"id"}, properties, nullptr, "", cache); };
    auto parent = AttachParent(Parent(1));
    ASSERT_AND_ASSIGN(auto reader, create());
    EXPECT_EQ(reader->total_rows(), 10);
    auto spans = FormatOpens();
    ASSERT_EQ(spans.size(), split ? 1 : 2);
    const auto& open = *spans.back();
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(open.GetAttributes().at("storage.format")), format);
    EXPECT_EQ(open.GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(open.GetParentSpanId(), ExpectedSpan(1));
    EXPECT_NE(open.GetStatus(), ot::StatusCode::kError);
    if (!split)
      EXPECT_EQ(spans.front()->GetParentSpanId(), open.GetSpanId());
    ASSERT_AND_ASSIGN(auto cached, create());
    EXPECT_TRUE(FormatOpens().empty());
    if (split) {
      auto missing =
          FormatReader::create(nullptr, group->format, group->files.front(), properties, {"absent"}, nullptr);
      EXPECT_TRUE(missing.status().IsInvalid()) << missing.status();
      auto failed = FormatOpens();
      ASSERT_EQ(failed.size(), 1);
      EXPECT_EQ(failed.front()->GetParentSpanId(), ExpectedSpan(1));
      EXPECT_EQ(failed.front()->GetStatus(), ot::StatusCode::kError);
    }
  }
}

TEST_F(StorageTracingTest, PaimonRangeConsumptionUsesTheDrainingCaller) {
  using namespace milvus_storage::api;
  if (IsCloudEnv())
    GTEST_SKIP() << "Table fixtures require a local filesystem";
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("storage-tracing-paimon-range-"));
  const auto path = dir->path().ToString() + "table";
  ASSERT_STATUS_OK(paimon::CreateTestTable(path, 10, "deletion-vector", {2}).status());
  Properties options;
  ASSERT_STATUS_OK(InitTestProperties(options));
  ASSERT_EQ(SetValue(options, PROPERTY_FS_ROOT_PATH, "/"), std::nullopt);
  ASSERT_AND_ASSIGN(auto* format, Format::get(LOON_FORMAT_PAIMON_TABLE));

  for (const bool split : {true, false}) {
    SCOPED_TRACE(split);
    ASSERT_EQ(SetValue(options, PROPERTY_PAIMON_SCAN_MODE, split ? "data-split" : "direct-file"), std::nullopt);
    auto properties = std::make_shared<const Properties>(options);
    ASSERT_AND_ASSIGN(auto files, format->explore(path, properties));
    ASSERT_EQ(files.size(), 1);
    auto& file = files.front();
    auto descriptor = folly::parseJson(file.Get<std::string>(kPropertyMetadata));
    const auto rows = descriptor["record_count"].asInt();
    ASSERT_EQ(rows, 9);
    if (split) {
      descriptor["record_count"] = rows + 1;
      file.Set(kPropertyMetadata, folly::toJson(descriptor));
    }
    ASSERT_AND_ASSIGN(auto reader,
                      FormatReader::create(nullptr, LOON_FORMAT_PAIMON_TABLE, file, properties, {"id"}, nullptr));
    std::shared_ptr<arrow::RecordBatchReader> range;
    {
      auto opener = AttachParent(Parent(1));
      ASSERT_AND_ASSIGN(range, reader->read_with_range(0, rows + split));
    }
    auto opened = Spans();
    ASSERT_FALSE(opened.empty());
    EXPECT_EQ(opened.back()->GetParentSpanId(), ExpectedSpan(1));
    EXPECT_NE(opened.back()->GetStatus(), ot::StatusCode::kError);
    {
      auto consumer = AttachParent(Parent(2));
      if (split) {
        std::shared_ptr<arrow::RecordBatch> batch;
        auto status = range->ReadNext(&batch);
        ASSERT_TRUE(status.IsInvalid()) << status;
        EXPECT_NE(status.message().find("ended before its declared row count"), std::string::npos);
      } else {
        ASSERT_AND_ASSIGN(auto batch, range->Next());
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->num_rows(), rows);
      }
    }
    auto consumed = Spans();
    std::erase_if(consumed, [](const auto& span) { return span->GetName() != "storage.format.read"; });
    ASSERT_FALSE(consumed.empty());
    const auto& read = *consumed.back();
    EXPECT_EQ(read.GetTraceId(), ExpectedTrace(2));
    EXPECT_EQ(read.GetParentSpanId(), ExpectedSpan(2));
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(read.GetAttributes().at("storage.operation")), "read_next");
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(read.GetAttributes().at("storage.format")), "paimon");
    EXPECT_EQ(read.GetStatus(), split ? ot::StatusCode::kError : ot::StatusCode::kUnset);
  }
}

class VortexRecordingFile : public arrow::io::RandomAccessFile {
  public:
  explicit VortexRecordingFile(std::shared_ptr<arrow::io::RandomAccessFile> file) : file_(std::move(file)) {}
  arrow::Status Close() override { return file_->Close(); }
  bool closed() const override { return file_->closed(); }
  arrow::Result<int64_t> Tell() const override { return file_->Tell(); }
  arrow::Status Seek(int64_t position) override { return file_->Seek(position); }
  arrow::Result<int64_t> GetSize() override { return file_->GetSize(); }
  arrow::Result<int64_t> Read(int64_t size, void* out) override { return file_->Read(size, out); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t size) override { return file_->Read(size); }

  protected:
  std::shared_ptr<arrow::io::RandomAccessFile> file_;
};

TEST_F(StorageTracingTest, VortexSharedDefaultAndAlternateDriversReadDataWithoutARequestParent) {
  using namespace milvus_storage::api;
  struct ReadCounts {
    std::atomic<int> reads{0};
    std::atomic<int> traced{0};
    std::atomic<int> opens{0};
  };
  class RecordingFile final : public VortexRecordingFile {
 public:
    RecordingFile(std::shared_ptr<arrow::Buffer> bytes, ReadCounts& counts)
        : VortexRecordingFile(std::make_shared<arrow::io::BufferReader>(std::move(bytes))), counts_(counts) {}
    arrow::Result<int64_t> ReadAt(int64_t offset, int64_t size, void* out) override {
      ++counts_.reads;
      if (HasContext())
        ++counts_.traced;
      return file_->ReadAt(offset, size, out);
    }

 private:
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
  const auto path = GetTestBasePath("storage-tracing-cached-vortex");
  ASSERT_STATUS_OK(CreateTestDir(fs, path));
  const auto file_path = path + "/data.vortex";
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs, schema, file_path, properties));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto object, writer->Close());
  ASSERT_AND_ASSIGN(auto raw, fs->OpenInputFile(file_path));
  const auto file_size = object.Get<uint64_t>(kPropertyFileSize);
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
      ASSERT_AND_ASSIGN(file, vortex::VortexFile::OpenUnique(reinterpret_cast<uint8_t*>(&wrapper), file_path, file_size,
                                                             footer_size, false));
      ASSERT_AND_ASSIGN(auto open_view, file->CreateScanBuilder(window));
    }
    auto opened = Spans();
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
    auto read = Spans();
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
  class RecordingFile final : public VortexRecordingFile, public NonBlockingRandomAccessFile, public ReadIntoProducer {
 public:
    RecordingFile(std::shared_ptr<arrow::io::RandomAccessFile> file, std::shared_ptr<PhysicalReads> reads)
        : VortexRecordingFile(std::move(file)), reads_(std::move(reads)) {}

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
    auto spans = Spans();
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
    for (auto& span : Spans()) EXPECT_EQ(span->GetTraceId(), ExpectedTrace(2));
  }
  ASSERT_STATUS_OK(fs->DeleteDir(dir));
}

arrow::Result<std::shared_ptr<S3FileSystem>> FixtureS3(const char* endpoint,
                                                       bool crt,
                                                       std::shared_ptr<S3RetryStrategy> retry = nullptr) {
  ARROW_RETURN_NOT_OK(S3FileSystemProducer(ArrowFileSystemConfig{}).InitS3());
  auto options = S3Options::FromAccessKey("fixture", "fixture-secret");
  options.scheme = "http";
  options.region = "us-east-1";
  options.endpoint_override = endpoint;
  options.cloud_provider = "aws";
  options.use_crt = crt;
  options.retry_strategy = std::move(retry);
  return S3FileSystem::Make(options);
}

TEST_F(StorageTracingTest, SdkHeadAndAsyncGetKeepTheSubmittingTrace) {
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  ASSERT_AND_ASSIGN(auto fs, FixtureS3(endpoint, false));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("bucket/root/slow"));
  auto parent = AttachParent(Parent(1));
  ASSERT_AND_ASSIGN(auto size, file->GetSize());
  EXPECT_EQ(size, 6);
  auto read = file->ReadAsync(file->io_context(), 3, 4);
  ASSERT_TRUE(read.Wait(5));
  ASSERT_AND_ASSIGN(auto bytes, read.result());
  EXPECT_EQ(bytes->ToString(), "def");
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetName(), "storage.backend.request");
    EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(span->GetParentSpanId(), ExpectedSpan(1));
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(span->GetAttributes().at("storage.backend")), "s3");
  }
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(spans[1]->GetAttributes().at("storage.returned_bytes")), 3);

  auto properties = std::make_shared<const api::Properties>();
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  const std::string path = "bucket/root/tracing.vortex";
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs, schema, path, properties));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto file_info, writer->Close());
  const auto file_size = file_info.Get<uint64_t>(api::kPropertyFileSize);
  ASSERT_GT(file_size, 0);
  auto vortex_parent = AttachParent(Parent(2));
  for (const auto size_hint : {uint64_t{0}, file_size}) {
    vortex::VortexFormatReader reader(fs, schema, path, properties, {}, size_hint, 0);
    ASSERT_STATUS_OK(reader.open());
    auto opened = Spans();
    ASSERT_FALSE(opened.empty());
    const auto& open = *opened.back();
    ASSERT_EQ(open.GetName(), "storage.format.open");
    EXPECT_EQ(open.GetParentSpanId(), ExpectedSpan(2));
    int heads = 0;
    for (auto& span : opened) {
      const auto& attrs = span->GetAttributes();
      if (span->GetName() == "storage.backend.request" &&
          opentelemetry::nostd::get<std::string>(attrs.at("storage.operation")) == "head") {
        ++heads;
        EXPECT_EQ(span->GetTraceId(), ExpectedTrace(2));
        EXPECT_EQ(span->GetParentSpanId(), open.GetSpanId());
        EXPECT_NE(span->GetStatus(), ot::StatusCode::kError);
      }
    }
    EXPECT_EQ(heads, size_hint == 0 ? 1 : 0);
  }
  auto denied = fs->GetFileInfo("bucket/root/denied");
  EXPECT_FALSE(denied.ok());
  auto failed = Spans();
  ASSERT_EQ(failed.size(), 1);
  EXPECT_EQ(failed.front()->GetStatus(), ot::StatusCode::kError);
}

TEST_F(StorageTracingTest, MinioDirectoryMarkerHeadGetsItsOwnSpan) {
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  for (const bool throttled : {false, true}) {
    ASSERT_AND_ASSIGN(auto fs, FixtureS3(endpoint, false, S3RetryStrategy::GetAwsStandardRetryStrategy(2)));
    auto parent = AttachParent(Parent(1));
    auto info = fs->GetFileInfo(throttled ? "bucket/root/minio-throttled" : "bucket/root/minio-marker");
    auto spans = Spans();
    ASSERT_EQ(spans.size(), 2);
    for (const auto& span : spans) {
      EXPECT_EQ(span->GetName(), "storage.backend.request");
      EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
      EXPECT_EQ(span->GetParentSpanId(), ExpectedSpan(1));
      EXPECT_EQ(opentelemetry::nostd::get<std::string>(span->GetAttributes().at("storage.operation")), "head");
    }
    EXPECT_EQ(spans[0]->GetStatus(), ot::StatusCode::kError);
    if (throttled) {
      auto detail = ExtendStatusDetail::UnwrapStatus(info.status());
      ASSERT_NE(detail, nullptr) << info.status();
      EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientThrottling);
      EXPECT_TRUE(detail->retryable());
      EXPECT_EQ(spans[1]->GetStatus(), ot::StatusCode::kError);
      const auto& attrs = spans[1]->GetAttributes();
      EXPECT_EQ(opentelemetry::nostd::get<std::string>(attrs.at("error.type")), detail->CodeAsString());
      EXPECT_EQ(opentelemetry::nostd::get<bool>(attrs.at("error.retryable")), detail->retryable());
    } else {
      ASSERT_STATUS_OK(info.status());
      EXPECT_EQ(info->type(), arrow::fs::FileType::Directory);
      EXPECT_EQ(spans[1]->GetStatus(), ot::StatusCode::kUnset);
    }
  }
}

TEST_F(StorageTracingTest, NativeCrtBatchStatHeadsKeepTheSubmittingParent) {
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  ASSERT_AND_ASSIGN(auto fs, FixtureS3(endpoint, true));
  const std::vector<std::string> paths{"bucket/root/slow", "bucket/root/slow-list/file"};
  auto stat = [&] {
    auto caller = AttachParent(Parent(1));
    return fs->GetFileInfoAsync(paths);
  }();
  auto foreign = AttachParent(Parent(2));
  EXPECT_FALSE(stat.is_finished());
  auto published = std::make_shared<std::promise<std::chrono::system_clock::duration>>();
  auto publication = published->get_future();
  stat.AddCallback([published](const arrow::Result<arrow::fs::FileInfoVector>&) {
    published->set_value(std::chrono::system_clock::now().time_since_epoch());
  });
  ASSERT_TRUE(stat.Wait(5));
  ASSERT_EQ(publication.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  const auto& info = stat.result();
  ASSERT_STATUS_OK(info.status());
  ASSERT_EQ(info->size(), paths.size());
  EXPECT_EQ((*info)[0].path(), paths[0]);
  EXPECT_EQ((*info)[0].size(), 6);
  EXPECT_EQ((*info)[1].path(), paths[1]);
  EXPECT_EQ((*info)[1].size(), 4);
  const auto finished = publication.get();
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetName(), "storage.backend.request");
    EXPECT_EQ(span->GetParentSpanId(), ExpectedSpan(1));
    EXPECT_EQ(span->GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(span->GetAttributes().at("storage.operation")), "head");
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(span->GetAttributes().at("storage.backend")), "s3-crt");
    EXPECT_LE(span->GetStartTime().time_since_epoch() + span->GetDuration(), finished);
  }
}

TEST_F(StorageTracingTest, NativeCrtHeadAndGetEndBeforePublishingResult) {
  const char* endpoint = std::getenv("STORAGE_NATIVE_S3_ENDPOINT");
  if (!endpoint)
    GTEST_SKIP() << "Run with cpp/scripts/test_native_s3.py for the isolated S3 fixture";
  ASSERT_AND_ASSIGN(auto fs, FixtureS3(endpoint, true));
  ASSERT_AND_ASSIGN(auto raw, fs->OpenInputFile("bucket/root/slow"));
  auto* raw_native = dynamic_cast<NonBlockingRandomAccessFile*>(raw.get());
  ASSERT_NE(raw_native, nullptr);
  auto file = WrapFile(std::move(raw), "s3-crt");
  auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(native, nullptr);
  auto parent = AttachParent(Parent(1));

  auto size = raw_native->GetSizeAsync();
  ASSERT_TRUE(size.Wait(5));
  EXPECT_EQ(size.result().ValueOrDie(), 6);
  auto heads = Spans();
  ASSERT_EQ(heads.size(), 1);
  EXPECT_EQ(heads.front()->GetTraceId(), ExpectedTrace(1));
  EXPECT_EQ(heads.front()->GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(heads.front()->GetName(), "storage.backend.request");
  EXPECT_EQ(opentelemetry::nostd::get<std::string>(heads.front()->GetAttributes().at("storage.operation")), "head");

  uint8_t bytes[4]{};
  auto read = native->ReadAtAsyncInto(3, 4, bytes);
  ASSERT_TRUE(read.Wait(5));
  const auto published = std::chrono::system_clock::now().time_since_epoch();
  EXPECT_EQ(read.result().ValueOrDie(), 3);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(bytes), 3), "def");
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  const auto& backend = *spans[0];
  const auto& logical = *spans[1];
  EXPECT_EQ(backend.GetName(), "storage.backend.request");
  EXPECT_EQ(logical.GetName(), "storage.fs.read");
  EXPECT_EQ(backend.GetParentSpanId(), logical.GetSpanId());
  EXPECT_EQ(logical.GetParentSpanId(), ExpectedSpan(1));
  EXPECT_EQ(logical.GetTraceId(), ExpectedTrace(1));
  EXPECT_LE(logical.GetStartTime().time_since_epoch() + logical.GetDuration(), published);
  const auto& attrs = logical.GetAttributes();
  EXPECT_EQ(opentelemetry::nostd::get<int64_t>(attrs.at("storage.returned_bytes")), 3);
  EXPECT_TRUE(opentelemetry::nostd::get<bool>(attrs.at("storage.short_read")));

  for (const bool metadata_first : {false, true}) {
    ASSERT_AND_ASSIGN(auto cold, fs->OpenInputFile("bucket/root/retry-get"));
    if (metadata_first)
      EXPECT_TRUE(cold->ReadMetadata().ok());
    EXPECT_EQ(cold->GetSize().ValueOrDie(), 6);
    EXPECT_TRUE(cold->ReadMetadata().ok());
    auto cold_heads = Spans();
    ASSERT_EQ(cold_heads.size(), 1);
    EXPECT_EQ(cold_heads.front()->GetParentSpanId(), ExpectedSpan(1));
    EXPECT_EQ(cold_heads.front()->GetTraceId(), ExpectedTrace(1));
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(cold_heads.front()->GetAttributes().at("storage.operation")),
              "head");
  }
  ASSERT_AND_ASSIGN(auto denied, fs->OpenInputFile("bucket/root/denied"));
  EXPECT_FALSE(denied->GetSize().ok());
  auto failed = Spans();
  ASSERT_EQ(failed.size(), 1);
  EXPECT_EQ(failed.front()->GetStatus(), ot::StatusCode::kError);
}

}  // namespace
}  // namespace milvus_storage::tracing
