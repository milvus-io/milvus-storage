// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <future>
#include <string_view>

#include <arrow/c/bridge.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/memory.h>
#include <arrow/util/thread_pool.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gtest/gtest.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/samplers/always_on.h>
#include <opentelemetry/sdk/trace/samplers/parent.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>
#include <opentelemetry/trace/trace_state.h>

#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/column_group_lazy_reader.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/parquet/folly_arrow_executor.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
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

  auto Spans() {
    EXPECT_TRUE(static_cast<sdk::TracerProvider*>(provider.get())->ForceFlush(std::chrono::seconds(5)));
    return data->GetSpans();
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
    return ReadAt(offset, length, out);
  }
  arrow::Future<int64_t> GetSizeAsync() override { return size; }

  arrow::internal::Executor* seen_executor = nullptr;
  int many_calls = 0;
  arrow::Future<Buffer> read = arrow::Future<Buffer>::Make();
  arrow::Future<Buffer> first = arrow::Future<Buffer>::Make();
  arrow::Future<Buffer> second = arrow::Future<Buffer>::Make();
  arrow::Future<int64_t> size = arrow::Future<int64_t>::Make();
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
  backend->async->read.MarkFinished(arrow::Status::IOError("async backend failure"));
  EXPECT_EQ(pending.status(), arrow::Status::IOError("async backend failure"));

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

  auto spans = Spans();
  EXPECT_TRUE(std::all_of(spans.begin(), spans.end(),
                          [](const auto& span) { return span->GetParentSpanId() == ExpectedSpan(1); }));
  EXPECT_EQ(
      std::count_if(spans.begin(), spans.end(), [](const auto& span) { return span->GetName() == "storage.fs.head"; }),
      4);
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [](const auto& span) { return span->GetStatus() == ot::StatusCode::kError; }),
            1);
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
  ASSERT_EQ(SetValue(options, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(SetValue(options, PROPERTY_FS_ROOT_PATH, "/tmp/milvus-storage-test"), std::nullopt);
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
  // Arrow can make read results available before its tracing callbacks finish.
  auto* io_pool = dynamic_cast<arrow::internal::ThreadPool*>(fs->io_context().executor());
  ASSERT_NE(io_pool, nullptr);
  io_pool->WaitForIdle();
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
  ASSERT_STATUS_OK(DeleteTestDir(fs, dir));
}

TEST_F(StorageTracingTest, TokioFooterCrossesFfiAndSharedDriverStaysNeutral) {
  using namespace milvus_storage::api;
  Properties options;
  ASSERT_EQ(SetValue(options, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(SetValue(options, PROPERTY_FS_ROOT_PATH, "/tmp/milvus-storage-test"), std::nullopt);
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
