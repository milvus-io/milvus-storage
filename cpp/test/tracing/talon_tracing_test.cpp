// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/simple_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>
#include <opentelemetry/sdk/trace/samplers/parent.h>
#include <opentelemetry/sdk/trace/samplers/always_on.h>
#include <opentelemetry/sdk/trace/samplers/always_off.h>
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/tracing.h"
#include "talon/talon_bridge.h"
#include "tracing/runtime.h"

namespace milvus_storage::tracing {
namespace {
namespace ot = opentelemetry::trace;
namespace sdk = opentelemetry::sdk::trace;
using Memory = opentelemetry::exporter::memory::InMemorySpanData;

// Serve SDK discovery and stat, capturing their control frames independently.
class StatPeer {
  public:
  struct Carrier {
    uint8_t version = 0;
    std::string parent, state;
  };
  StatPeer() : release_(release_promise_.get_future()) {
    socket_ = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (socket_ < 0 || bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        listen(socket_, 1) != 0) {
      throw std::runtime_error("failed to start Talon test peer");
    }
    socklen_t size = sizeof(address);
    getsockname(socket_, reinterpret_cast<sockaddr*>(&address), &size);
    address_ = "127.0.0.1:" + std::to_string(ntohs(address.sin_port));
    thread_ = std::thread([this] { Serve(); });
  }
  ~StatPeer() {
    Release();
    shutdown(socket_, SHUT_RDWR);
    if (thread_.joinable())
      thread_.join();
    close(socket_);
  }
  const std::string& address() const { return address_; }
  bool Wait() { return received_.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready; }
  bool WaitForMembership() {
    return membership_received_.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  }
  void Release() {
    if (!released_.exchange(true))
      release_promise_.set_value();
  }
  Carrier stat, membership;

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
      const bool served_stat = ServeRequest(client);
      close(client);
      if (served_stat)
        return;
    }
  }
  static void Reply(int client, std::array<uint8_t, 16> header, const uint8_t* body, size_t size) {
    const auto length = htonl(size);
    std::memcpy(header.data() + 12, &length, sizeof(length));
    std::vector<uint8_t> frame(header.begin(), header.end());
    frame.insert(frame.end(), body, body + size);
    (void)send(client, frame.data(), frame.size(), 0);
  }
  bool ServeRequest(int client) {
    timeval timeout{5, 0};
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    std::array<uint8_t, 16> header{};
    if (!Receive(client, header.data(), header.size()) || header[3] != 0)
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
    const uint8_t message = body[metadata_end + 2];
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
    if (message == 4) {  // MembershipQuery
      if (membership.version == 0) {
        membership = std::move(carrier);
        membership_received_.set_value();
      }
      // Schema 6 MembershipList, with two tokens, 30000 ms freshness and zero workers.
      std::array<uint8_t, 38> reply{6, 0, 5};
      reply[6] = 1;   // topology token
      reply[14] = 1;  // state token
      reply[22] = 0x30;
      reply[23] = 0x75;
      Reply(client, header, reply.data(), reply.size());
      return false;
    }
    if (message != 8)  // StatObject
      return false;
    stat = std::move(carrier);
    received_.set_value();
    release_.wait();
    // Schema 6 ObjectStat, with size 7 and version "v1".
    const std::array<uint8_t, 24> reply{6, 0, 9, 0, 0, 0, 7, 0, 0, 0, 0,   0,
                                        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 'v', '1'};
    Reply(client, header, reply.data(), reply.size());
    return true;
  }
  int socket_;
  std::string address_;
  std::thread thread_;
  std::promise<void> received_, membership_received_, release_promise_;
  std::future<void> release_;
  std::atomic<bool> released_{false};
};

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
        std::make_unique<sdk::SimpleSpanProcessor>(std::move(exporter)),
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
  void SetUp() override { ASSERT_TRUE(SetTracerProvider(MakeProvider(data_)).ok()); }
  void TearDown() override {
    EXPECT_TRUE(SetTracerProvider(nullptr).ok());
    EXPECT_TRUE(SetTraceOptions({}).ok());
  }
  std::shared_ptr<Memory> data_;
};

TEST_F(TalonTracingTest, SdkAndWireUseTheStorageProviderAndActualParent) {
  // W3C parsing in Talon must not turn an in-process Storage parent into a
  // remote parent and select a different host sampling policy.
  ASSERT_TRUE(SetTracerProvider(MakeProvider(data_, true)).ok());
  StatPeer peer;
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto reader = Reader(peer.address());
  {
    auto parent = AttachParent(Parent(), queue);
    TraceScope operation("storage.read");
    auto result = reader.StatAsync();
    ASSERT_TRUE(peer.Wait());
    peer.Release();
    ASSERT_TRUE(result.status().ok()) << result.status();
    EXPECT_EQ(*result.result(), 7);
  }
  queue->Drain();
  auto spans = data_->GetSpans();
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
  char id[16];
  rpc->GetSpanId().ToLowerBase16(id);
  EXPECT_EQ(peer.stat.version, 2);
  ASSERT_EQ(peer.stat.parent.size(), 55);
  EXPECT_EQ(peer.stat.parent.substr(36, 16), std::string(id, sizeof(id)));
  EXPECT_EQ(peer.stat.state, "vendor=value");
}

TEST_F(TalonTracingTest, ProviderRemovalKeepsInflightSnapshotAndDisablesNewRequests) {
  StatPeer old_peer;
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto old_reader = Reader(old_peer.address());
  auto parent = AttachParent(Parent(), queue);
  auto pending = old_reader.StatAsync();
  ASSERT_TRUE(old_peer.Wait());
  ASSERT_TRUE(SetTracerProvider(nullptr).ok());
  StatPeer disabled_peer;
  auto disabled_reader = Reader(disabled_peer.address());
  auto disabled = disabled_reader.StatAsync();
  ASSERT_TRUE(disabled_peer.Wait());
  disabled_peer.Release();
  ASSERT_TRUE(disabled.status().ok());
  EXPECT_EQ(disabled_peer.stat.version, 1);
  EXPECT_TRUE(disabled_peer.stat.parent.empty());
  EXPECT_TRUE(data_->GetSpans().empty());
  old_peer.Release();
  ASSERT_TRUE(pending.status().ok());
  queue->Drain();
  EXPECT_GE(data_->GetSpans().size(), 2);
}

TEST_F(TalonTracingTest, UnsampledParentPropagatesWithoutRecording) {
  StatPeer peer;
  auto reader = Reader(peer.address());
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(3, false), queue);
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(result.status().ok());
  EXPECT_EQ(peer.stat.version, 2);
  ASSERT_EQ(peer.stat.parent.size(), 55);
  EXPECT_EQ(peer.stat.parent.substr(53), "00");
  EXPECT_EQ(peer.stat.state, "vendor=value");
  queue->Drain();
  EXPECT_TRUE(data_->GetSpans().empty());
}

TEST_F(TalonTracingTest, RawStatTracesTheRequestAndLeavesDiscoveryNeutral) {
  StatPeer peer;
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(), queue);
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
  EXPECT_TRUE(data_->GetSpans().empty());
  queue->Drain();
  auto spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), TraceId());
}

TEST_F(TalonTracingTest, RawStatAndDiscoveryStayNeutralAfterProviderRemoval) {
  ASSERT_TRUE(SetTracerProvider(nullptr).ok());
  StatPeer peer;
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(), queue);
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
  queue->Drain();
  EXPECT_TRUE(data_->GetSpans().empty());
}

TEST_F(TalonTracingTest, RawLoadAndBatchLoadUseTheSubmittedParent) {
  auto client = Client("127.0.0.1:0");
  auto queue = std::make_shared<TraceCompletionQueue>();
  const talon::TalonLoadRequest request{"s3://bucket/key", 0, "v1"};
  {
    auto parent = AttachParent(Parent(4), queue);
    auto load = client->LoadAsync(request);
    ASSERT_TRUE(load.status().ok()) << load.status();
    EXPECT_EQ(load.result()->blocks, 0);
  }
  EXPECT_TRUE(data_->GetSpans().empty());
  queue->Drain();
  auto spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "talon.load");
  EXPECT_EQ(spans[0]->GetTraceId(), TraceId(4));

  auto parent = AttachParent(Parent(5), queue);
  auto batch = client->BatchLoadAsync({request, request});
  ASSERT_TRUE(batch.status().ok()) << batch.status();
  ASSERT_TRUE(batch.result()->status.ok()) << batch.result()->status;
  ASSERT_EQ(batch.result()->results.size(), 2);
  for (const auto& result : batch.result()->results) EXPECT_EQ(result.blocks, 0);
  EXPECT_TRUE(data_->GetSpans().empty());
  queue->Drain();
  spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "talon.batch_load");
  EXPECT_EQ(spans[0]->GetTraceId(), TraceId(5));
}

TEST_F(TalonTracingTest, MissingParentDoesNotCreateTalonRootTraces) {
  StatPeer peer;
  auto reader = Reader(peer.address());
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(result.status().ok());
  EXPECT_EQ(peer.stat.version, 1);
  EXPECT_TRUE(data_->GetSpans().empty());
}

TEST_F(TalonTracingTest, HooklessMetadataLoadSuppressesSdkHooksAndWireTrace) {
  StatPeer peer;
  auto reader = Reader(peer.address());
  auto parent = AttachParent(Parent());
  auto batch = MakeMetadataTraceBatch();
  OperationTrace load("storage.metadata.load", true);
  load.DeferMetadata(batch);
  {
    ContextScope scope(load.context(), /*hookless=*/true);
    // A valid nested parent still cannot permit SDK callbacks during the loader.
    auto request_parent = AttachParent(Parent(2));
    auto result = reader.StatAsync();
    ASSERT_TRUE(peer.Wait());
    peer.Release();
    ASSERT_TRUE(result.status().ok());
    EXPECT_EQ(peer.stat.version, 1);
    EXPECT_TRUE(data_->GetSpans().empty());
    load.Finish(arrow::Status::OK());
  }
  PublishMetadataTraces(batch, &load);
  auto spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "storage.metadata.load");
}

TEST_F(TalonTracingTest, HostQueueDrainsSdkSpansAfterCompletion) {
  StatPeer peer;
  auto reader = Reader(peer.address());
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(), queue);
  auto result = reader.StatAsync();
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(result.status().ok());
  EXPECT_TRUE(data_->GetSpans().empty());
  queue->Drain();
  auto spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 2);
  for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), TraceId());
}

TEST_F(TalonTracingTest, MissingHostQueuePropagatesTheParentWithoutNativeSpans) {
  StatPeer peer;
  auto client = Client(peer.address());
  auto parent = AttachParent(Parent());
  const auto diagnostic = static_cast<size_t>(TraceFailure::MissingCompletionQueue);
  const auto before = GetTraceFailures();
  auto stat = client->StatAsync("s3://bucket/key");
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(stat.status().ok()) << stat.status();
  EXPECT_EQ(stat.result()->size, 7);
  EXPECT_EQ(peer.stat.version, 2);
  EXPECT_EQ(peer.stat.parent, "00-01000000000000000000000000000000-0100000000000000-01");
  EXPECT_EQ(peer.stat.state, "vendor=value");
  EXPECT_EQ(GetTraceFailures().counts[diagnostic], before.counts[diagnostic] + 1);
  EXPECT_TRUE(data_->GetSpans().empty());
}

#ifdef BUILD_WITH_FIU
TEST_F(TalonTracingTest, SdkSpanWrapperAllocationFailurePreservesStatCompletion) {
  StatPeer peer;
  auto client = Client(peer.address());
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto parent = AttachParent(Parent(), queue);
  const auto diagnostic = static_cast<size_t>(TraceFailure::Create);
  const auto before = GetTraceFailures();
  ScopedFiuFault fault(FIUKEY_TRACING_TALON_SPAN_OOM);
  ASSERT_EQ(fault.enable_result(), 0);
  auto stat = client->StatAsync("s3://bucket/key");
  ASSERT_TRUE(peer.Wait());
  peer.Release();
  ASSERT_TRUE(stat.status().ok()) << stat.status();
  EXPECT_EQ(stat.result()->size, 7);
  EXPECT_EQ(peer.stat.version, 2);
  const auto after = GetTraceFailures();
  EXPECT_EQ(after.counts[diagnostic], before.counts[diagnostic] + 1);
  EXPECT_EQ(after.allocation_failures[diagnostic], before.allocation_failures[diagnostic] + 1);
  EXPECT_TRUE(data_->GetSpans().empty());
  queue->Drain();
  auto spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  EXPECT_EQ(spans[0]->GetName(), "talon.rpc");
  EXPECT_EQ(spans[0]->GetTraceId(), TraceId());
}
#endif

TEST_F(TalonTracingTest, ReadErrorsRetainCallerBufferAndReachProvider) {
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto reader = Reader("127.0.0.1:0", talon::TalonObjectStat{7, "v1"});
  auto parent = AttachParent(Parent(), queue);
  uint8_t destination = 42;
  auto result = reader.ReadAtAsync(0, 1, &destination);
  EXPECT_FALSE(result.status().ok());
  EXPECT_EQ(destination, 42);
  queue->Drain();
  auto spans = data_->GetSpans();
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
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto reader = Reader("127.0.0.1:0", talon::TalonObjectStat{7, "v1"});
  for (uint8_t id : {4, 5}) {
    auto parent = AttachParent(Parent(id), queue);
    uint8_t destination = 0;
    EXPECT_FALSE(reader.ReadAtAsync(0, 1, &destination).status().ok());
    queue->Drain();
    auto spans = data_->GetSpans();
    ASSERT_FALSE(spans.empty());
    for (const auto& span : spans) EXPECT_EQ(span->GetTraceId(), TraceId(id));
  }
}
TEST_F(TalonTracingTest, SpanBudgetPreservesWireParentWhenSdkSpansAreSuppressed) {
  ASSERT_TRUE(SetTraceOptions({true, 1}).ok());
  StatPeer peer;
  auto queue = std::make_shared<TraceCompletionQueue>();
  auto reader = Reader(peer.address());
  {
    auto parent = AttachParent(Parent(), queue);
    TraceScope operation("storage.read");
    auto result = reader.StatAsync();
    ASSERT_TRUE(peer.Wait());
    peer.Release();
    ASSERT_TRUE(result.status().ok());
  }
  queue->Drain();
  auto spans = data_->GetSpans();
  ASSERT_EQ(spans.size(), 1);
  char id[16];
  spans[0]->GetSpanId().ToLowerBase16(id);
  ASSERT_EQ(peer.stat.parent.size(), 55);
  EXPECT_EQ(peer.stat.parent.substr(36, 16), std::string(id, sizeof(id)));
  EXPECT_GT(opentelemetry::nostd::get<int64_t>(spans[0]->GetAttributes().at("storage.spans.dropped")), 0);
}
}  // namespace
}  // namespace milvus_storage::tracing
