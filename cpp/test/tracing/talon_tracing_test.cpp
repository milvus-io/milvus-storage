// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/memory.h>
#include <arrow/util/key_value_metadata.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>
#include <opentelemetry/sdk/trace/samplers/parent.h>
#include <opentelemetry/sdk/trace/samplers/always_on.h>
#include <opentelemetry/sdk/trace/samplers/always_off.h>
#include "batch_provider.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "milvus-storage/tracing.h"
#include "talon/talon_bridge.h"
#include "tracing/runtime.h"

namespace milvus_storage::tracing {
namespace {
namespace ot = opentelemetry::trace;
namespace sdk = opentelemetry::sdk::trace;
using Memory = opentelemetry::exporter::memory::InMemorySpanData;

// Serve SDK discovery, stat and one-byte range requests. Hold all ranges
// until the test chooses which RPCs to complete.
class SdkPeer {
  public:
  struct Carrier {
    uint8_t version = 0;
    std::string parent, state;
  };
  struct Read {
    Carrier carrier;
    uint64_t offset;
    int client;
    std::array<uint8_t, 16> header;
  };
  explicit SdkPeer(size_t expected_reads = 0)
      : expected_reads_(expected_reads), release_(release_promise_.get_future()) {
    socket_ = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (socket_ < 0 || bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        listen(socket_, 8) != 0) {
      throw std::runtime_error("failed to start Talon test peer");
    }
    socklen_t size = sizeof(address);
    getsockname(socket_, reinterpret_cast<sockaddr*>(&address), &size);
    address_ = "127.0.0.1:" + std::to_string(ntohs(address.sin_port));
    thread_ = std::thread([this] { Serve(); });
  }
  ~SdkPeer() {
    Release();
    shutdown(socket_, SHUT_RDWR);
    if (thread_.joinable())
      thread_.join();
    for (const auto& read : reads) close(read.client);
    close(socket_);
  }
  const std::string& address() const { return address_; }
  bool Wait() { return received_.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready; }
  bool WaitForMembership() {
    return membership_received_.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  }
  bool WaitForReads() {
    return reads_received_.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  }
  static void ReplyToRead(const Read& read, bool fail = false) {
    auto header = read.header;
    header[3] = 2;  // Raw GetRange response.
    if (fail) {
      header[5] = 2;
      const std::string error = "sibling failed";
      Reply(read.client, header, reinterpret_cast<const uint8_t*>(error.data()), error.size());
    } else {
      const uint8_t value = 0x5a;
      Reply(read.client, header, &value, 1);
    }
  }
  void ReplyWithStatTimeout(std::string diagnostic) {
    stat_timeout_ = std::move(diagnostic);
    Release();
  }
  void Release() {
    if (!released_.exchange(true))
      release_promise_.set_value();
  }
  Carrier stat, membership;
  std::vector<Read> reads;

  private:
  static bool Receive(int fd, uint8_t* out, size_t length) {
    while (length) {
      auto n = recv(fd, out, length, 0);
      if (n <= 0)
        return false;
      out += n;
      length -= n;
    }
    return true;
  }
  void Serve() {
    for (;;) {
      const int client = accept(socket_, nullptr, nullptr);
      if (client < 0)
        return;
      if (!ServeRequest(client)) {
        close(client);
        if (!expected_reads_ && stat.version != 0)
          return;
      } else if (reads.size() == expected_reads_) {
        reads_received_.set_value();
        return;
      }
    }
  }
  static void Reply(int client, std::array<uint8_t, 16> header, const uint8_t* body, size_t size) {
    const auto length = htonl(size);
    std::memcpy(header.data() + 12, &length, sizeof(length));
    std::vector<uint8_t> frame(header.begin(), header.end());
    frame.insert(frame.end(), body, body + size);
    (void)send(client, frame.data(), frame.size(), 0);
  }
  static void AppendString(std::vector<uint8_t>& reply, const std::string& value) {
    const uint64_t size = value.size();
    for (size_t i = 0; i < 8; ++i) reply.push_back(static_cast<uint8_t>(size >> (8 * i)));
    reply.insert(reply.end(), value.begin(), value.end());
  }
  bool ServeRequest(int client) {
    timeval timeout{5, 0};
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    std::array<uint8_t, 16> header{};
    if (!Receive(client, header.data(), header.size()))
      return false;
    uint32_t size;
    std::memcpy(&size, header.data() + 12, sizeof(size));
    size = ntohl(size);
    if (size < 6 || size > 4096)
      return false;
    std::vector<uint8_t> body(size);
    if (!Receive(client, body.data(), body.size()))
      return false;
    const size_t metadata_end = header[2] >= 2 ? 2 + (size_t(body[0]) << 8) + body[1] : 0;
    if (body.size() < metadata_end + 6)
      return false;
    Carrier carrier;
    carrier.version = header[2];
    for (size_t at = 2; at + 3 <= metadata_end;) {
      auto tag = body[at];
      const size_t length = (size_t(body[at + 1]) << 8) + body[at + 2];
      at += 3;
      if (length > metadata_end - at)
        break;
      if (tag == 1)
        carrier.parent.assign(reinterpret_cast<const char*>(body.data() + at), length);
      if (tag == 2)
        carrier.state.assign(reinterpret_cast<const char*>(body.data() + at), length);
      at += length;
    }
    if (header[3] == 10 && expected_reads_) {
      // GetVersionedRange for s3://bucket/key. Bincode encodes the backend
      // as u32 and the two strings with u64 length prefixes.
      const size_t at = metadata_end + 4 + 8 + 6 + 8 + 3;
      if (body.size() < at + 8)
        return false;
      uint64_t offset = 0;
      for (size_t i = 0; i < 8; ++i) offset |= uint64_t(body[at + i]) << (8 * i);
      reads.push_back({std::move(carrier), offset, client, header});
      return true;
    }
    if (header[3] != 0)
      return false;
    const uint8_t message = body[metadata_end + 2];
    if (message == 4) {  // MembershipQuery
      if (membership.version == 0) {
        membership = std::move(carrier);
        membership_received_.set_value();
      }
      // Schema 7 MembershipList, with two tokens, 30000 ms freshness and no zone affinity.
      std::vector<uint8_t> reply(40);
      reply[0] = 7;
      reply[2] = 5;
      reply[6] = 1;   // topology token
      reply[14] = 1;  // state token
      reply[22] = 0x30;
      reply[23] = 0x75;
      if (expected_reads_) {
        reply[32] = 1;  // One serving worker on this listener.
        AppendString(reply, "worker");
        reply.insert(reply.end(), {0, 0, 2, 0, 0, 0});
        AppendString(reply, "instance");
        AppendString(reply, address_);
      }
      Reply(client, header, reply.data(), reply.size());
      return false;
    }
    if (message != 8)  // StatObject
      return false;
    stat = std::move(carrier);
    received_.set_value();
    release_.wait();
    if (!stat_timeout_.empty()) {
      // Schema 7 ControlFailure (18), DataErrorCode::Timeout (5).
      std::vector<uint8_t> reply{7, 0, 18, 0, 0, 0, 5, 0, 0, 0};
      AppendString(reply, stat_timeout_);
      Reply(client, header, reply.data(), reply.size());
      return false;
    }
    // Schema 7 ObjectStat, with size 7 and version "v1".
    const std::array<uint8_t, 24> reply{7, 0, 9, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 'v', '1'};
    Reply(client, header, reply.data(), reply.size());
    return false;
  }
  const size_t expected_reads_;
  int socket_;
  std::string address_;
  std::string stat_timeout_;
  std::thread thread_;
  std::promise<void> received_, membership_received_, reads_received_, release_promise_;
  std::future<void> release_;
  std::atomic<bool> released_{false};
};

class ColdOrigin final : public arrow::fs::LocalFileSystem {
  public:
  ~ColdOrigin() override {
    // An assertion can exit before the shared HEAD is released. Unblock its waiters.
    if (!file->metadata.is_finished())
      file->metadata.MarkFinished(arrow::Status::Cancelled("test ended before HEAD"));
  }
  class File final : public arrow::io::BufferReader {
 public:
    File() : BufferReader(arrow::Buffer::FromString("payload")) {}
    arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
        const arrow::io::IOContext&) override {
      if (++heads == 1)
        requested.MarkFinished();
      return metadata;
    }
    void CompleteHead() {
      metadata.MarkFinished(
          std::shared_ptr<const arrow::KeyValueMetadata>(arrow::key_value_metadata({"ETag"}, {"v1"})));
    }
    std::atomic<int> heads{0};
    arrow::Future<> requested = arrow::Future<>::Make();
    arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> metadata =
        arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
  };
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo&) override {
    return file;
  }
  std::shared_ptr<File> file = std::make_shared<File>();
};

auto OpenColdFile(const SdkPeer& peer, const std::shared_ptr<ColdOrigin>& origin) {
  ArrowFileSystemConfig config;
  config.talon_mode = TalonMode::Full;
  config.talon_coordinator = peer.address();
  auto fs = talon::internal::MakeTalonFileSystem(config, origin, "bucket").ValueOrDie();
  return fs->OpenInputFile("bucket/key").ValueOrDie();
}

// Dropping the caller's future does not cancel a read. The outer completion
// covers deferred HEAD, SDK writes and any subsequent origin fallback.
template <typename T, typename... Owners>
arrow::Future<T> KeepAlive(arrow::Future<T> read, const std::shared_ptr<Owners>&... owners) {
  read.AddCallback([owners...](const arrow::Result<T>&) {});
  return read;
}

std::string WireParent(const sdk::SpanData& span) {
  char trace[32], id[16];
  span.GetTraceId().ToLowerBase16(trace);
  span.GetSpanId().ToLowerBase16(id);
  return "00-" + std::string(trace, sizeof(trace)) + "-" + std::string(id, sizeof(id)) + "-01";
}

class TalonTracingTest : public testing::Test {
  protected:
  static void SetUpTestSuite() { setenv("TALON_TELEMETRY_V2_ENDPOINTS", "*", 1); }
  static ProviderPtr MakeProvider(std::shared_ptr<Memory>& data, bool reject_remote = false) {
    auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>(512);
    data = exporter->GetData();
    std::shared_ptr<sdk::Sampler> remote_sampled = reject_remote
                                                       ? std::shared_ptr<sdk::Sampler>(new sdk::AlwaysOffSampler())
                                                       : std::shared_ptr<sdk::Sampler>(new sdk::AlwaysOnSampler());
    return ProviderPtr(new sdk::TracerProvider(
        std::make_unique<sdk::BatchSpanProcessor>(std::move(exporter), sdk::BatchSpanProcessorOptions{}),
        opentelemetry::sdk::resource::Resource::Create({}),
        std::make_unique<sdk::ParentBasedSampler>(std::make_unique<sdk::AlwaysOnSampler>(), remote_sampled)));
  }
  static TraceParent Parent(uint8_t id = 1, bool sampled = true) {
    TraceParent parent;
    parent.trace_id[0] = id;
    parent.span_id[0] = id;
    parent.trace_flags = sampled ? 1 : 0;
    parent.tracestate = "vendor=value";
    return parent;
  }
  static ot::TraceId TraceId(uint8_t id = 1) {
    const auto parent = Parent(id);
    return ot::TraceId(parent.trace_id);
  }
  static std::shared_ptr<talon::TalonClient> Client(const std::string& address) {
    ArrowFileSystemConfig config;
    config.talon_coordinator = address;
    config.talon_block_size = 8U * 1024U * 1024U;
    config.talon_max_idle_per_addr = 1;
    return talon::TalonClient::Make(config).ValueOrDie();
  }
  static talon::TalonObjectReader Reader(const std::string& address,
                                         std::optional<talon::TalonObjectStat> stat = std::nullopt) {
    return Client(address)->OpenObject("aws", "bucket", "key", stat).ValueOrDie();
  }
  void SetUp() override {
    provider_ = MakeProvider(data_);
    ASSERT_EQ(SetTracerProvider(provider_), TraceConfigResult::kOk);
  }
  void TearDown() override { EXPECT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk); }
  auto Spans() {
    EXPECT_TRUE(static_cast<sdk::TracerProvider*>(provider_.get())->ForceFlush(std::chrono::seconds(5)));
    return data_->GetSpans();
  }

  ProviderPtr provider_;
  std::shared_ptr<Memory> data_;
};

TEST_F(TalonTracingTest, SdkAndWireUseTheStorageProviderAndActualParent) {
  // W3C parsing in Talon must not turn an in-process Storage parent into a
  // remote parent and select a different host sampling policy.
  provider_ = MakeProvider(data_, true);
  ASSERT_EQ(SetTracerProvider(provider_), TraceConfigResult::kOk);
  SdkPeer peer;
  auto reader = Reader(peer.address());
  {
    auto parent = AttachParent(Parent());
    OperationTrace operation("storage.read");
    ContextScope scope(operation.context());
    auto result = reader.StatAsync();
    ASSERT_TRUE(peer.Wait());
    peer.Release();
    ASSERT_TRUE(result.status().ok()) << result.status();
    EXPECT_EQ(*result.result(), 7);
    operation.Finish(result.status());
  }
  auto spans = Spans();
  ASSERT_GE(spans.size(), 3);
  const sdk::SpanData *storage = nullptr, *stat = nullptr, *rpc = nullptr;
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetTraceId(), TraceId());
    if (span->GetName() == "storage.read")
      storage = span.get();
    if (span->GetName() == "talon.stat")
      stat = span.get();
    if (span->GetName() == "talon.rpc")
      rpc = span.get();
  }
  ASSERT_NE(storage, nullptr);
  ASSERT_NE(stat, nullptr);
  ASSERT_NE(rpc, nullptr);
  EXPECT_EQ(stat->GetParentSpanId(), storage->GetSpanId());
  EXPECT_EQ(rpc->GetParentSpanId(), stat->GetSpanId());
  EXPECT_EQ(rpc->GetSpanKind(), ot::SpanKind::kClient);
  EXPECT_EQ(peer.stat.version, 2);
  EXPECT_EQ(peer.stat.parent, WireParent(*rpc));
  EXPECT_EQ(peer.stat.state, "vendor=value");
}

TEST_F(TalonTracingTest, ControlTimeoutMarksStatAndRpcAsErrors) {
  SdkPeer peer;
  auto reader = Reader(peer.address());
  const auto upstream = Parent();
  auto parent = AttachParent(upstream);
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  const std::string diagnostic = "private-stat-deadline-7b91";
  peer.ReplyWithStatTimeout(diagnostic);
  ASSERT_TRUE(result.Wait(5));
  const auto& status = result.status();
  ASSERT_TRUE(status.IsIOError()) << status;
  const auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr) << status;
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientTimeout);
  EXPECT_TRUE(detail->retryable());
  const auto message = "coordinator error: Timeout: " + diagnostic;
  EXPECT_EQ(detail->extra_info(), message);
  EXPECT_EQ(status.message(), "Failed to stat Talon object (Talon error code 4): " + message);

  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  const sdk::SpanData *stat = nullptr, *rpc = nullptr;
  for (const auto& span : spans) {
    SCOPED_TRACE(std::string(span->GetName()));
    if (span->GetName() == "talon.stat")
      stat = span.get();
    if (span->GetName() == "talon.rpc")
      rpc = span.get();
    EXPECT_EQ(span->GetTraceId(), TraceId());
    EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
    const auto& attributes = span->GetAttributes();
    EXPECT_EQ(opentelemetry::nostd::get<std::string>(attributes.at("talon.outcome")), "error");
    for (const auto& [key, value] : attributes) {
      EXPECT_EQ(key.find(diagnostic), std::string::npos);
      if (const auto* text = opentelemetry::nostd::get_if<std::string>(&value))
        EXPECT_EQ(text->find(diagnostic), std::string::npos) << key;
    }
  }
  ASSERT_NE(stat, nullptr);
  ASSERT_NE(rpc, nullptr);
  EXPECT_EQ(stat->GetParentSpanId(), ot::SpanId(upstream.span_id));
  EXPECT_EQ(rpc->GetParentSpanId(), stat->GetSpanId());
  EXPECT_EQ(rpc->GetSpanKind(), ot::SpanKind::kClient);
  EXPECT_EQ(peer.stat.parent, WireParent(*rpc));
}

TEST_F(TalonTracingTest, ProviderChangesKeepInflightSnapshotAndRouteNewRequests) {
  SdkPeer old_peer(1);
  auto old_reader = Reader(old_peer.address());
  auto parent = AttachParent(Parent());
  auto out = std::make_shared<uint8_t>(0);
  auto pending = KeepAlive(old_reader.ReadAtAsync(0, 1, out.get()), out);
  ASSERT_TRUE(old_peer.Wait());
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  SdkPeer disabled_peer;
  auto disabled_reader = Reader(disabled_peer.address());
  auto disabled = disabled_reader.StatAsync();
  ASSERT_TRUE(disabled_peer.Wait());
  disabled_peer.Release();
  ASSERT_TRUE(disabled.status().ok());
  EXPECT_EQ(disabled_peer.stat.version, 1);
  EXPECT_TRUE(disabled_peer.stat.parent.empty());
  EXPECT_TRUE(Spans().empty());
  std::shared_ptr<Memory> replacement_data;
  auto replacement_provider = MakeProvider(replacement_data);
  ASSERT_EQ(SetTracerProvider(replacement_provider), TraceConfigResult::kOk);
  SdkPeer replacement_peer;
  auto replacement = Reader(replacement_peer.address()).StatAsync();
  ASSERT_TRUE(replacement_peer.Wait());
  replacement_peer.Release();
  ASSERT_TRUE(replacement.status().ok());
  EXPECT_EQ(replacement_peer.stat.version, 2);
  EXPECT_TRUE(static_cast<sdk::TracerProvider*>(replacement_provider.get())->ForceFlush(std::chrono::seconds(5)));
  EXPECT_EQ(replacement_data->GetSpans().size(), 2);
  EXPECT_TRUE(Spans().empty());

  // Only the implicit stat has started. The read and its RPC start after
  // replacement but belong to the original request.
  old_peer.Release();
  ASSERT_TRUE(old_peer.WaitForReads());
  SdkPeer::ReplyToRead(old_peer.reads[0]);
  ASSERT_TRUE(pending.status().ok()) << pending.status();
  EXPECT_EQ(*out, 0x5a);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 4);
  EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                          [&](const auto& span) {
                            return span->GetName() == "talon.rpc" &&
                                   WireParent(*span) == old_peer.reads[0].carrier.parent;
                          }),
            1);
  EXPECT_TRUE(static_cast<sdk::TracerProvider*>(replacement_provider.get())->ForceFlush(std::chrono::seconds(5)));
  EXPECT_TRUE(replacement_data->GetSpans().empty());
}

TEST_F(TalonTracingTest, HostDestroysBatchProviderDuringTalonRequest) {
  for (bool replace : {false, true}) {
    SCOPED_TRACE(replace);
    auto events = std::make_shared<test::BatchExport>();
    auto old = test::BatchProvider(events);
    ASSERT_EQ(SetTracerProvider(old), TraceConfigResult::kOk);
    SdkPeer peer(1);
    auto reader = Reader(peer.address());
    auto parent = AttachParent(Parent());
    auto out = std::make_shared<uint8_t>(0);
    auto pending = KeepAlive(reader.ReadAtAsync(0, 1, out.get()), out);
    ASSERT_TRUE(peer.Wait());
    ASSERT_EQ(events->started.load(), 2);
    ASSERT_EQ(SetTracerProvider(replace ? provider_ : nullptr), TraceConfigResult::kOk);
    ASSERT_NO_FATAL_FAILURE(events->AssertHostShutdown(old));

    // The read and its RPC start on the original tracer after shutdown.
    peer.Release();
    ASSERT_TRUE(peer.WaitForReads());
    SdkPeer::ReplyToRead(peer.reads[0]);
    ASSERT_TRUE(pending.Wait(5));
    ASSERT_TRUE(pending.status().ok()) << pending.status();
    EXPECT_EQ(*out, 0x5a);
    EXPECT_EQ(events->started.load(), 4);
    EXPECT_EQ(events->exported.load(), 0);
    EXPECT_TRUE(Spans().empty());
  }
}

TEST_F(TalonTracingTest, ColdFileRestoresEachReadTaskAfterSharedHead) {
  SdkPeer peer(3);
  auto origin = std::make_shared<ColdOrigin>();
  auto file = OpenColdFile(peer, origin);
  auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  std::array parents{Parent(6), Parent(6)};
  parents[1].span_id[0] = 7;
  auto task = [](const TraceParent& upstream) {
    auto parent = AttachParent(upstream);
    return OperationTrace("storage.read_task");
  };
  auto first = task(parents[0]);
  auto second = task(parents[1]);
  auto out = std::make_shared<uint8_t>(0);
  auto into = [&] {
    ContextScope scope(first.context());
    return KeepAlive(async_file->ReadAtAsyncInto(0, 1, out.get()), file, out);
  }();
  ASSERT_TRUE(origin->file->requested.Wait(5));
  auto allocated = [&] {
    ContextScope scope(second.context());
    return KeepAlive(file->ReadAsync({}, 1, 1), file);
  }();
  auto unparented = KeepAlive(file->ReadAsync({}, 2, 1), file);
  EXPECT_FALSE(into.is_finished());
  EXPECT_FALSE(allocated.is_finished());
  EXPECT_FALSE(unparented.is_finished());
  origin->file->CompleteHead();
  ASSERT_TRUE(peer.WaitForReads());
  for (const auto& read : peer.reads) SdkPeer::ReplyToRead(read);
  first.Finish(into.status());
  second.Finish(allocated.status());
  ASSERT_TRUE(into.status().ok()) << into.status();
  ASSERT_TRUE(allocated.status().ok()) << allocated.status();
  ASSERT_TRUE(unparented.status().ok()) << unparented.status();
  EXPECT_EQ(*into.result(), 1);
  EXPECT_EQ(*out, 0x5a);
  EXPECT_EQ((*allocated.result())->ToString(), "Z");
  EXPECT_EQ((*unparented.result())->ToString(), "Z");
  EXPECT_EQ(origin->file->heads.load(), 1);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 6);
  for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), TraceId(6));
  auto child = [&](ot::SpanId parent, const char* name) -> const sdk::SpanData* {
    for (const auto& span : spans)
      if (span->GetParentSpanId() == parent && span->GetName() == name)
        return span.get();
    return nullptr;
  };
  std::sort(peer.reads.begin(), peer.reads.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
  for (size_t i = 0; i < 2; ++i) {
    const opentelemetry::nostd::span<const uint8_t, 8> upstream(parents[i].span_id.data(), 8);
    const auto* task_span = child(ot::SpanId(upstream), "storage.read_task");
    ASSERT_NE(task_span, nullptr);
    const auto* read = child(task_span->GetSpanId(), "talon.read");
    ASSERT_NE(read, nullptr);
    const auto* rpc = child(read->GetSpanId(), "talon.rpc");
    ASSERT_NE(rpc, nullptr);
    EXPECT_EQ(peer.reads[i].offset, i);
    EXPECT_EQ(peer.reads[i].carrier.version, 2);
    EXPECT_EQ(peer.reads[i].carrier.parent, WireParent(*rpc));
    EXPECT_EQ(peer.reads[i].carrier.state, "vendor=value");
  }
  EXPECT_EQ(peer.reads[2].offset, 2);
  EXPECT_EQ(peer.reads[2].carrier.version, 1);
  EXPECT_TRUE(peer.reads[2].carrier.parent.empty());
  EXPECT_TRUE(peer.reads[2].carrier.state.empty());
}

TEST_F(TalonTracingTest, ColdOriginTeardownUnblocksPendingHead) {
  SdkPeer peer;
  arrow::Future<std::shared_ptr<arrow::Buffer>> read;
  {
    auto origin = std::make_shared<ColdOrigin>();
    auto file = OpenColdFile(peer, origin);
    read = KeepAlive(file->ReadAsync({}, 0, 1), file);
    ASSERT_TRUE(origin->file->requested.Wait(5));
  }
  ASSERT_TRUE(read.Wait(5));
  EXPECT_TRUE(read.status().IsCancelled()) << read.status();
}

TEST_F(TalonTracingTest, DroppedColdReadKeepsDestinationThroughPeerTeardown) {
  struct Destination {
    uint8_t value = 0;
    arrow::Future<uint8_t> released = arrow::Future<uint8_t>::Make();
    ~Destination() { released.MarkFinished(value); }
  };
  arrow::Future<uint8_t> released;
  {
    SdkPeer peer(1);
    auto origin = std::make_shared<ColdOrigin>();
    {
      auto file = OpenColdFile(peer, origin);
      auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
      ASSERT_NE(async_file, nullptr);
      auto out = std::make_shared<Destination>();
      released = out->released;
      (void)KeepAlive(async_file->ReadAtAsyncInto(0, 1, &out->value), file, out);
    }
    ASSERT_TRUE(origin->file->requested.Wait(5));
    ASSERT_FALSE(released.is_finished());
    origin->file->CompleteHead();
    ASSERT_TRUE(peer.WaitForReads());
    EXPECT_FALSE(released.is_finished());
    // Closing the held range socket forces a late write through the origin.
  }
  ASSERT_TRUE(released.Wait(5));
  EXPECT_EQ(*released.result(), 'p');
}

TEST_F(TalonTracingTest, CancelledBlockRpcEndsWhenSiblingFails) {
  constexpr uint64_t block = 8U * 1024U * 1024U;
  SdkPeer peer(2);
  auto reader = Reader(peer.address(), talon::TalonObjectStat{block + 1, "v1"});
  auto parent = AttachParent(Parent());
  auto out = std::make_shared<std::array<uint8_t, 2>>();
  out->fill(42);
  auto result = KeepAlive(reader.ReadAtAsync(block - 1, out->size(), out->data()), out);
  ASSERT_TRUE(peer.WaitForReads());
  EXPECT_NE(peer.reads[0].offset, peer.reads[1].offset);
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  constexpr auto delay = std::chrono::milliseconds(80);
  std::this_thread::sleep_for(delay);
  EXPECT_FALSE(result.is_finished());
  // Leave the first socket open. The SDK drops that pending RPC when the
  // sibling's error ends the two-block read.
  SdkPeer::ReplyToRead(peer.reads[1], true);
  ASSERT_TRUE(result.Wait(5));
  EXPECT_FALSE(result.status().ok());
  EXPECT_NE(result.status().message().find("sibling failed"), std::string::npos) << result.status();
  EXPECT_EQ((*out)[0], 42);
  EXPECT_EQ((*out)[1], 42);
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 3);
  unsigned cancelled = 0, errors = 0;
  for (const auto& span : spans) {
    EXPECT_EQ(span->GetTraceId(), TraceId());
    const auto& outcome = opentelemetry::nostd::get<std::string>(span->GetAttributes().at("talon.outcome"));
    if (outcome == "cancelled") {
      ++cancelled;
      EXPECT_EQ(span->GetName(), "talon.rpc");
      EXPECT_EQ(WireParent(*span), peer.reads[0].carrier.parent);
      EXPECT_GE(span->GetDuration(), delay);
    } else {
      ++errors;
      EXPECT_EQ(outcome, "error");
      EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
      if (span->GetName() == "talon.rpc")
        EXPECT_EQ(WireParent(*span), peer.reads[1].carrier.parent);
    }
  }
  EXPECT_EQ(cancelled, 1);
  EXPECT_EQ(errors, 2);
}

TEST_F(TalonTracingTest, UnsampledParentPropagatesWithoutRecording) {
  SdkPeer peer;
  auto reader = Reader(peer.address());
  auto parent = AttachParent(Parent(3, false));
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(result.status().ok());
  EXPECT_EQ(peer.stat.version, 2);
  ASSERT_EQ(peer.stat.parent.size(), 55);
  EXPECT_EQ(peer.stat.parent.substr(53), "00");
  EXPECT_EQ(peer.stat.state, "vendor=value");
  EXPECT_TRUE(Spans().empty());
}

TEST_F(TalonTracingTest, RawStatTracesTheRequestAndLeavesDiscoveryNeutral) {
  SdkPeer peer;
  auto parent = AttachParent(Parent());
  auto client = Client(peer.address());
  ASSERT_TRUE(peer.WaitForMembership());
  EXPECT_EQ(peer.membership.version, 1);
  EXPECT_TRUE(peer.membership.parent.empty());
  EXPECT_TRUE(peer.membership.state.empty());

  auto stat = client->StatAsync("s3://bucket/key");
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(stat.status().ok()) << stat.status();
  EXPECT_EQ(stat.result()->size, 7);
  EXPECT_EQ(stat.result()->version, "v1");
  EXPECT_EQ(peer.stat.version, 2);
  EXPECT_EQ(peer.stat.state, "vendor=value");
  ASSERT_EQ(peer.stat.parent.size(), 55);
  EXPECT_EQ(peer.stat.parent.substr(53), "01");
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), TraceId());
}

TEST_F(TalonTracingTest, RawStatRespectsRemoteSamplerDrop) {
  provider_ = MakeProvider(data_, true);
  ASSERT_EQ(SetTracerProvider(provider_), TraceConfigResult::kOk);
  for (bool remote : {true, false}) {
    SdkPeer peer;
    auto client = Client(peer.address());
    auto upstream = Parent();
    upstream.is_remote = remote;
    auto parent = AttachParent(upstream);
    auto stat = client->StatAsync("s3://bucket/key");
    ASSERT_TRUE(peer.Wait());
    peer.Release();
    ASSERT_TRUE(stat.status().ok()) << stat.status();
    EXPECT_EQ(stat.result()->size, 7);
    EXPECT_EQ(peer.stat.version, 2);
    ASSERT_EQ(peer.stat.parent.size(), 55);
    EXPECT_EQ(peer.stat.parent.substr(0, 36), "00-01000000000000000000000000000000-");
    EXPECT_NE(peer.stat.parent.substr(36, 16), "0000000000000000");
    EXPECT_EQ(peer.stat.state, "vendor=value");
    auto spans = Spans();
    if (remote) {
      EXPECT_EQ(peer.stat.parent.substr(53), "00");
      EXPECT_TRUE(spans.empty());
    } else {
      ASSERT_EQ(spans.size(), 2);
      EXPECT_EQ(std::count_if(spans.begin(), spans.end(),
                              [&](const auto& span) {
                                return span->GetName() == "talon.rpc" && WireParent(*span) == peer.stat.parent;
                              }),
                1);
    }
  }
}

TEST_F(TalonTracingTest, RawStatRespectsStorageSamplerDrop) {
  provider_ = MakeProvider(data_, true);
  ASSERT_EQ(SetTracerProvider(provider_), TraceConfigResult::kOk);
  SdkPeer peer;
  auto client = Client(peer.address());
  auto upstream = Parent();
  upstream.is_remote = true;
  auto parent = AttachParent(upstream);
  OperationTrace operation("storage.read");
  ContextScope scope(operation.context());
  // The host rejects the remote parent. A sampled local child would restart recording in Talon.
  auto snapshot = CaptureTalonTrace();
  ASSERT_NE(snapshot, nullptr);
  const auto& child = TalonParent(*snapshot);
  const opentelemetry::nostd::span<const uint8_t, 8> parent_id(upstream.span_id.data(), 8);
  EXPECT_EQ(child.trace_id(), TraceId());
  EXPECT_NE(child.span_id(), ot::SpanId(parent_id));
  EXPECT_FALSE(child.IsRemote());
  EXPECT_FALSE(child.IsSampled());

  auto stat = client->StatAsync("s3://bucket/key");
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(stat.Wait(5));
  ASSERT_TRUE(stat.status().ok()) << stat.status();
  operation.Finish(stat.status());
  char id[16];
  child.span_id().ToLowerBase16(id);
  EXPECT_EQ(peer.stat.version, 2);
  EXPECT_EQ(peer.stat.parent, "00-01000000000000000000000000000000-" + std::string(id, sizeof(id)) + "-00");
  EXPECT_EQ(peer.stat.state, upstream.tracestate);
  EXPECT_TRUE(Spans().empty());
}

TEST_F(TalonTracingTest, RawStatAndDiscoveryStayNeutralAfterProviderRemoval) {
  ASSERT_EQ(SetTracerProvider(nullptr), TraceConfigResult::kOk);
  SdkPeer peer;
  auto parent = AttachParent(Parent());
  auto client = Client(peer.address());
  ASSERT_TRUE(peer.WaitForMembership());
  EXPECT_EQ(peer.membership.version, 1);
  EXPECT_TRUE(peer.membership.parent.empty());
  auto stat = client->StatAsync("s3://bucket/key");
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(stat.status().ok()) << stat.status();
  EXPECT_EQ(stat.result()->size, 7);
  EXPECT_EQ(peer.stat.version, 1);
  EXPECT_TRUE(peer.stat.parent.empty());
  EXPECT_TRUE(peer.stat.state.empty());
  EXPECT_TRUE(Spans().empty());
}

TEST_F(TalonTracingTest, RawLoadAndBatchLoadUseTheSubmittedParent) {
  auto client = Client("127.0.0.1:0");
  const talon::TalonLoadRequest request{"s3://bucket/key", 0, "v1"};
  {
    auto parent = AttachParent(Parent(4));
    auto load = client->LoadAsync(request);
    ASSERT_TRUE(load.status().ok()) << load.status();
    EXPECT_EQ(load.result()->blocks, 0);
  }
  auto spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "talon.load");
  EXPECT_EQ(spans[0]->GetTraceId(), TraceId(4));

  auto parent = AttachParent(Parent(5));
  auto batch = client->BatchLoadAsync({request, request});
  ASSERT_TRUE(batch.status().ok()) << batch.status();
  ASSERT_TRUE(batch.result()->status.ok()) << batch.result()->status;
  ASSERT_EQ(batch.result()->results.size(), 2);
  for (const auto& result : batch.result()->results) EXPECT_EQ(result.blocks, 0);
  spans = Spans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "talon.batch_load");
  EXPECT_EQ(spans[0]->GetTraceId(), TraceId(5));
}

TEST_F(TalonTracingTest, MissingParentDoesNotCreateTalonRootTraces) {
  SdkPeer peer;
  auto reader = Reader(peer.address());
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(result.status().ok());
  EXPECT_EQ(peer.stat.version, 1);
  EXPECT_TRUE(Spans().empty());
}

TEST_F(TalonTracingTest, InvalidAttachmentSuppressesAnEnclosingParent) {
  SdkPeer peer;
  auto reader = Reader(peer.address());
  auto parent = AttachParent(Parent());
  auto mask = AttachParent({});
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(result.status().ok());
  EXPECT_EQ(peer.stat.version, 1);
  EXPECT_TRUE(Spans().empty());
}

TEST_F(TalonTracingTest, ReadErrorsRetainCallerBufferAndReachProvider) {
  auto reader = Reader("127.0.0.1:0", talon::TalonObjectStat{7, "v1"});
  auto parent = AttachParent(Parent());
  auto destination = std::make_shared<uint8_t>(42);
  auto result = KeepAlive(reader.ReadAtAsync(0, 1, destination.get()), destination);
  EXPECT_FALSE(result.status().ok());
  EXPECT_EQ(*destination, 42);
  auto spans = Spans();
  bool found = false;
  for (const auto& span : spans) {
    if (span->GetName() == "talon.read") {
      found = true;
      EXPECT_EQ(span->GetStatus(), ot::StatusCode::kError);
      EXPECT_EQ(span->GetTraceId(), TraceId());
    }
  }
  EXPECT_TRUE(found);
}
TEST_F(TalonTracingTest, SharedReaderUsesEachCallsParent) {
  auto reader = Reader("127.0.0.1:0", talon::TalonObjectStat{7, "v1"});
  auto submit = [&](uint8_t id) {
    auto parent = AttachParent(Parent(id));
    auto destination = std::make_shared<uint8_t>(0);
    return KeepAlive(reader.ReadAtAsync(0, 1, destination.get()), destination);
  };
  auto first = submit(4);
  auto second = submit(5);
  EXPECT_FALSE(first.status().ok());
  EXPECT_FALSE(second.status().ok());
  auto spans = Spans();
  unsigned first_reads = 0, second_reads = 0;
  for (const auto& span : spans) {
    EXPECT_TRUE(span->GetTraceId() == TraceId(4) || span->GetTraceId() == TraceId(5));
    if (span->GetName() == "talon.read") {
      if (span->GetTraceId() == TraceId(4))
        ++first_reads;
      if (span->GetTraceId() == TraceId(5))
        ++second_reads;
    }
  }
  EXPECT_EQ(first_reads, 1);
  EXPECT_EQ(second_reads, 1);
}

}  // namespace
}  // namespace milvus_storage::tracing
