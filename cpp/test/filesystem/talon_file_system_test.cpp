// Copyright 2026 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tracing/filesystem.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <exception>
#include <functional>
#include <fstream>
#include <iterator>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/memory.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/io_util.h>
#include <nlohmann/json.hpp>
#include <folly/ScopeGuard.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <opentelemetry/exporters/memory/in_memory_span_exporter.h>
#include <opentelemetry/sdk/trace/batch_span_processor.h>
#include <opentelemetry/sdk/trace/tracer_provider.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/lance/lance_common.h"
#include "milvus-storage/format/lance/lance_table_writer.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_writer.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/ffi_filesystem_metrics_c.h"
#include "milvus-storage/ffi_filesystem_c.h"
#include "milvus-storage/ffi_talon_c.h"
#include "talon/talon_bridge.h"
#include "runtime/rust_runtime.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/writer.h"
#include "recording_talon_server.h"
#include "test_env.h"

extern "C" bool loon_filesystem_reader_control_talon(FileSystemReaderHandle handle, bool enable) noexcept;
extern "C" void talon_dispatch(void (*callback)(void*), void* context);

#if defined(__SANITIZE_ADDRESS__)
#define MILVUS_TEST_WITH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MILVUS_TEST_WITH_ASAN 1
#endif
#endif

#ifdef MILVUS_TEST_WITH_ASAN
// The shared test binary reports unrelated libc++ container-annotation
// overflows. Keep ASan focused on the use-after-free this regression
// reproduces. The same can be requested at run time with
// ASAN_OPTIONS=detect_container_overflow=0.
extern "C" const char* __asan_default_options() { return "detect_container_overflow=0"; }
#endif

namespace milvus_storage::talon::internal {
arrow::Result<int64_t> ToArrowIoResult(const char* operation,
                                       int32_t error_code,
                                       uint64_t value,
                                       const char* error_msg);
}

namespace milvus_storage::test {

class TalonCallbackDeathTest : public ::testing::TestWithParam<bool> {};

TEST_P(TalonCallbackDeathTest, ThrowingContinuationDoesNotRetryCompletion) {
  const auto original_death_test_style = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        ::alarm(10);
        const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listener < 0)
          std::_Exit(1);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t address_size = sizeof(address);
        if (::bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            ::listen(listener, 1) != 0 ||
            ::getsockname(listener, reinterpret_cast<sockaddr*>(&address), &address_size) != 0) {
          std::_Exit(1);
        }
        ArrowFileSystemConfig config;
        config.talon_coordinator = "127.0.0.1:" + std::to_string(ntohs(address.sin_port));
        config.talon_block_size = 8388608;
        config.talon_max_idle_per_addr = 8;
        const auto client = talon::TalonClient::Make(config);
        if (!client.ok())
          std::_Exit(1);
        const bool raw_stat = GetParam();
        uint8_t output = 0;
        // Only an exception escaping completion should reach these handlers.
        if (raw_stat) {
          (*client)->StatAsync("s3://bucket/key").AddCallback([](const arrow::Result<talon::TalonObjectStat>&) {
            std::set_terminate([] { std::_Exit(86); });
            throw std::runtime_error("Talon consumer callback failed");
          });
        } else {
          (*client)->ReadAsync("s3://bucket/key", 0, 1, &output).AddCallback([](const arrow::Result<int64_t>&) {
            std::set_terminate([] { std::_Exit(86); });
            throw 42;
          });
        }
        // Hold the RPC open until the continuation is registered, then fail it.
        const int connection = ::accept(listener, nullptr, nullptr);
        if (connection < 0)
          std::_Exit(1);
        ::close(listener);
        ::close(connection);
        // The old catch-and-retry path silently survives until the alarm fires.
        for (;;) ::pause();
      },
      ::testing::ExitedWithCode(86), "");
  GTEST_FLAG_SET(death_test_style, original_death_test_style);
}

INSTANTIATE_TEST_SUITE_P(Bridge, TalonCallbackDeathTest, ::testing::Bool());

TEST(TalonRawBridgeTest, PropertiesNeedOnlyClientConfiguration) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  properties[PROPERTY_FS_TALON_BLOCK_SIZE] = uint32_t{8388608};
  properties[PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR] = uint32_t{8};
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
  ASSERT_TRUE(talon::TalonClient::Make(config).ok());
}

TEST(TalonRawBridgeTest, RejectsInvalidCredentialEndpointBeforeDispatch) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  properties["fs.credential_endpoint"] = std::string("file:///broker-secret");
  properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string("aws");
  properties[PROPERTY_FS_ADDRESS] = std::string("s3.us-west-2.amazonaws.com");
  properties[PROPERTY_FS_REGION] = std::string("us-west-2");
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  properties[PROPERTY_FS_ROLE_ARN] = std::string("role-secret");
  const auto result = GetFileSystemConfig(std::make_shared<const api::Properties>(properties));
  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsInvalid());
  EXPECT_EQ(result.status().message().find("broker-secret"), std::string::npos);
  EXPECT_EQ(result.status().message().find("role-secret"), std::string::npos);
}

TEST(TalonRawBridgeTest, InvalidBrokerIdentityEncodingReturnsStatus) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/assume-role");
  properties[PROPERTY_FS_REGION] = std::string("us-west-2");
  properties[PROPERTY_FS_ROLE_ARN] = std::string("arn:aws:iam::123456789012:role/reader");
  properties[PROPERTY_FS_EXTERNAL_ID] = std::string("secret-") + char(0xff);
  EXPECT_NO_THROW({
    ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    const auto result = talon::TalonClient::Make(config);
    EXPECT_TRUE(result.status().IsInvalid());
    EXPECT_EQ(result.status().message().find("secret-"), std::string::npos);
  });
}

TEST(TalonRawBridgeTest, UnsupportedBrokerCloudsSkipBrokerDescriptor) {
  for (const auto* provider : {"huawei", "volcengine"}) {
    api::Properties properties;
    properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
    properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/assume-role");
    properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string(provider);
    properties[PROPERTY_FS_REGION] = std::string("us-west-2");
    properties[PROPERTY_FS_ROLE_ARN] = std::string("role");
    ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    EXPECT_FALSE(talon::ShouldTalonUseCredentialBroker(config));
    const auto result = talon::TalonClient::Make(config);
    EXPECT_TRUE(result.ok()) << provider << ": " << result.status();
  }
}

class TalonBrokerRequestTest : public ::testing::Test {
  protected:
  void TearDown() override {
    if (connection_ >= 0)
      ::close(connection_);
    if (listener_ >= 0)
      ::close(listener_);
  }

  enum class Operation { Stat, ImplicitStat, Read, Load, BatchLoad };

  void CaptureRequest(api::Properties properties,
                      const std::string& provider,
                      const std::string& uri,
                      Operation operation,
                      nlohmann::json& descriptor,
                      const LoonTalonRequestOptions* overrides = nullptr,
                      bool expect_worker_broker = false,
                      const std::string& external_path = "") {
    const std::string prefix = external_path.empty() ? PROPERTY_FS_PREFIX : "extfs.source.";
    const auto namespace_it = properties.find(prefix + "talon.namespace");
    std::string expected_namespace =
        namespace_it == properties.end() ? "" : std::get<std::string>(namespace_it->second);
    const auto broker_it = properties.find(prefix + "credential_endpoint");
    bool expect_broker =
        expect_worker_broker || (broker_it != properties.end() && !std::get<std::string>(broker_it->second).empty());
    if (overrides && overrides->namespace_name)
      expected_namespace = overrides->namespace_name;
    if (overrides && overrides->credential_broker)
      expect_broker = *overrides->credential_broker != '\0';
    listener_ = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(listener_, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::bind(listener_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)), 0);
    ASSERT_EQ(::listen(listener_, 1), 0);
    socklen_t size = sizeof(address);
    ASSERT_EQ(::getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &size), 0);
    properties[prefix + "talon.coordinator"] = "127.0.0.1:" + std::to_string(ntohs(address.sin_port));
    ASSERT_AND_ASSIGN(
        const auto config,
        FilesystemCache::resolve_config(std::make_shared<const api::Properties>(std::move(properties)), external_path));
    ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
    if (overrides && overrides->namespace_name) {
      ASSERT_AND_ASSIGN(auto request_client, client->WithNamespace(overrides->namespace_name));
      client = std::move(request_client);
    }
    if (overrides && overrides->credential_broker) {
      ASSERT_AND_ASSIGN(auto request_client, client->WithCredentialBroker(overrides->credential_broker));
      client = std::move(request_client);
    }
    arrow::Future<int64_t> future;
    uint8_t output = 0;
    if (operation == Operation::ImplicitStat) {
      ASSERT_AND_ASSIGN(auto reader, client->OpenObject(provider, "bucket", "key", std::nullopt));
      future = reader.ReadAtAsync(0, 1, &output);
    } else if (operation == Operation::Read) {
      future = client->ReadAsync(uri, 0, 1, &output, talon::TalonObjectStat{1, "v1"});
    } else if (operation == Operation::Load) {
      future = client->LoadAsync({uri, 1, "v1"}).Then([](const talon::TalonLoadResult& result) {
        return int64_t(result.size);
      });
    } else if (operation == Operation::BatchLoad) {
      future = client->BatchLoadAsync({{uri, 1, "v1"}})
                   .Then([](const talon::TalonBatchLoadResult& result) -> arrow::Result<int64_t> {
                     ARROW_RETURN_NOT_OK(result.status);
                     if (result.results.size() != 1)
                       return arrow::Status::Invalid("Expected one batch result");
                     return int64_t(result.results[0].size);
                   });
    } else {
      future = client->StatAsync(uri).Then([](const talon::TalonObjectStat& stat) { return int64_t(stat.size); });
    }
    client.reset();  // Submitted requests must retain both client and credentials.
    for (int exchange = 0; exchange < 4; ++exchange) {
      pollfd ready{listener_, POLLIN, 0};
      ASSERT_EQ(::poll(&ready, 1, 5000), 1);
      connection_ = ::accept(listener_, nullptr, nullptr);
      ASSERT_GE(connection_, 0);
      const timeval timeout{5, 0};
      ASSERT_EQ(::setsockopt(connection_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
      std::array<uint8_t, 16> header{};
      ASSERT_EQ(::recv(connection_, header.data(), header.size(), MSG_WAITALL), header.size());
      uint32_t payload_size;
      std::memcpy(&payload_size, header.data() + 12, sizeof(payload_size));
      payload_size = ntohl(payload_size);
      ASSERT_LT(payload_size, 32768);
      std::vector<uint8_t> payload(payload_size);
      ASSERT_EQ(::recv(connection_, payload.data(), payload.size(), MSG_WAITALL), payload.size());
      size_t metadata_end = 0;
      std::string wire_namespace;
      if (header[2] >= 2) {
        ASSERT_GE(payload.size(), 2);
        metadata_end = 2 + (uint16_t(payload[0]) << 8) + payload[1];
        ASSERT_LE(metadata_end, payload.size());
        for (size_t pos = 2; pos < metadata_end;) {
          ASSERT_LE(pos + 3, metadata_end);
          const uint8_t key = payload[pos];
          const size_t length = (uint16_t(payload[pos + 1]) << 8) + payload[pos + 2];
          pos += 3;
          ASSERT_LE(pos + length, metadata_end);
          if (key == 5)
            wire_namespace.assign(payload.begin() + pos, payload.begin() + pos + length);
          if (key == 6)
            descriptor = nlohmann::json::parse(payload.begin() + pos, payload.begin() + pos + length);
          pos += length;
        }
      }
      if (header[3] == 11) {
        // Named versioned reads carry NamespaceId in the business payload,
        // rather than duplicating it in the metadata envelope.
        ASSERT_GE(payload.size(), metadata_end + 12);
        EXPECT_EQ(payload[metadata_end], 0);  // NamespaceId::Named
        uint64_t length = 0;
        for (int i = 0; i < 8; ++i) length |= uint64_t(payload[metadata_end + 4 + i]) << (8 * i);
        ASSERT_LE(length, payload.size() - metadata_end - 12);
        wire_namespace.assign(payload.begin() + metadata_end + 12, payload.begin() + metadata_end + 12 + length);
      }
      ASSERT_GE(payload.size(), metadata_end + 6);
      const bool membership = header[3] == 0 && payload[metadata_end + 2] == 4;
      std::vector<uint8_t> body;
      if (membership) {
        EXPECT_TRUE(descriptor.empty());  // Shared discovery must not carry request options.
        EXPECT_TRUE(wire_namespace.empty());
        // Control schema 6, MembershipList: one serving worker at this listener.
        body = {6, 0, 5, 0, 0, 0};
        auto append_u64 = [&body](uint64_t value) {
          for (int i = 0; i < 8; ++i) body.push_back(static_cast<uint8_t>(value >> (8 * i)));
        };
        auto append_string = [&body, &append_u64](const std::string& value) {
          append_u64(value.size());
          body.insert(body.end(), value.begin(), value.end());
        };
        append_u64(1);      // topology token
        append_u64(1);      // state token
        append_u64(30000);  // discovery freshness
        append_u64(1);      // worker count
        append_string("worker");
        body.insert(body.end(), {0, 0, 2, 0, 0, 0});  // no zone, not retired, Serving
        append_string("instance");
        append_string("127.0.0.1:" + std::to_string(ntohs(address.sin_port)));
      } else {
        EXPECT_EQ(wire_namespace, expected_namespace == "default" ? "" : expected_namespace);
        EXPECT_EQ(!descriptor.empty(), expect_broker);
        if (expect_broker) {
          EXPECT_EQ(header[2], 4);  // Broker metadata requires the v4 envelope.
        } else if (!wire_namespace.empty() && header[3] != 11) {
          EXPECT_EQ(header[2], 3);
        } else {
          EXPECT_LE(header[2], 2);
        }
        if (operation == Operation::Read) {
          EXPECT_TRUE(header[3] == 10 || header[3] == 11);
          header[3] = 2;  // Raw GetRange response.
          body = {0x5a};
        } else if (operation == Operation::Load) {
          EXPECT_EQ(payload[metadata_end + 2], 19);  // LoadBlock
          body = {6, 0, 6, 0, 0, 0, 1, 0};           // Ack(ok=true, detail=None)
        } else if (operation == Operation::BatchLoad) {
          EXPECT_EQ(payload[metadata_end + 2], 20);  // BatchLoad
          body = {6, 0, 21, 0, 0, 0};                // BatchLoadResult with no failures
          body.resize(14, 0);
        } else {
          EXPECT_EQ(payload[metadata_end + 2], 8);  // StatObject
          // Object backend follows the schema and message discriminant.
          ASSERT_GE(payload.size(), metadata_end + 10);
          constexpr std::array<std::string_view, 5> backend_schemes = {"s3", "gcs", "az", "ali", "tc"};
          const auto scheme = std::string_view(uri).substr(0, uri.find(':'));
          const auto backend = std::find(backend_schemes.begin(), backend_schemes.end(), scheme);
          ASSERT_NE(backend, backend_schemes.end());
          EXPECT_EQ(payload[metadata_end + 6], static_cast<uint8_t>(std::distance(backend_schemes.begin(), backend)));
          body = {6, 0, 9, 0, 0, 0};  // ObjectStat(size=0, version="")
          body.resize(22, 0);
        }
      }
      std::vector<uint8_t> response(header.begin(), header.end());
      const uint32_t response_size = htonl(body.size());
      std::memcpy(response.data() + 12, &response_size, sizeof(response_size));
      response.insert(response.end(), body.begin(), body.end());
      ASSERT_EQ(::send(connection_, response.data(), response.size(), 0), response.size());
      ::close(connection_);
      connection_ = -1;
      if (!membership) {
        ASSERT_TRUE(future.Wait(5.0));
        ASSERT_AND_ASSIGN(const auto result, future.result());
        EXPECT_EQ(result, operation == Operation::Stat || operation == Operation::ImplicitStat ? 0 : 1);
        if (operation == Operation::Read)
          EXPECT_EQ(output, 0x5a);
        return;
      }
    }
    FAIL() << "No object request after discovery";
  }

  int listener_ = -1;
  int connection_ = -1;
};

TEST_F(TalonBrokerRequestTest, S3DescriptorIncludesOriginAndEscapedIdentity) {
  api::Properties properties;
  properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/assume-role");
  properties[PROPERTY_FS_ADDRESS] = std::string("https://s3.us-west-2.amazonaws.com");
  properties[PROPERTY_FS_REGION] = std::string("us-west-2");
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  properties[PROPERTY_FS_ROLE_ARN] = std::string("arn:aws:iam::123456789012:role/reader");
  properties[PROPERTY_FS_EXTERNAL_ID] = std::string("quoted\"identity\\value");
  properties[PROPERTY_FS_USE_VIRTUAL_HOST] = true;
  properties[PROPERTY_FS_REQUEST_TIMEOUT_MS] = int64_t{9100};
  properties[PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS] = int64_t{1400};
  nlohmann::json descriptor;
  CaptureRequest(properties, "aws", "s3://bucket/key", Operation::Stat, descriptor);
  ASSERT_FALSE(descriptor.empty());
  EXPECT_EQ(descriptor["url"], "https://broker/assume-role");
  EXPECT_EQ(descriptor["request"], (nlohmann::json{{"csp", "aws"},
                                                   {"region", "us-west-2"},
                                                   {"bucket", "bucket"},
                                                   {"durationSeconds", 900},
                                                   {"roleArn", "arn:aws:iam::123456789012:role/reader"},
                                                   {"externalId", "quoted\"identity\\value"}}));
  EXPECT_EQ(descriptor["origin"], (nlohmann::json{{"endpoint", "https://s3.us-west-2.amazonaws.com"},
                                                  {"region", "us-west-2"},
                                                  {"use_virtual_host", true},
                                                  {"request_timeout_ms", 1400}}));
}

class TalonGcpBrokerRequestTest : public TalonBrokerRequestTest, public ::testing::WithParamInterface<bool> {};

TEST_P(TalonGcpBrokerRequestTest, GcpImplicitStatUsesBearerBackendAndRetainsDescriptor) {
  const bool use_worker_broker = GetParam();
  api::Properties properties;
  if (use_worker_broker) {
    properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
    properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
    properties[PROPERTY_FS_USE_IAM] = true;
  } else {
    properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/assume-role");
  }
  properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string("gcp");
  properties[PROPERTY_FS_ADDRESS] = std::string("storage.googleapis.com");
  properties[PROPERTY_FS_USE_SSL] = true;
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  properties[PROPERTY_FS_GCP_TARGET_SERVICE_ACCOUNT] = std::string("reader@example.iam.gserviceaccount.com");
  properties[PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS] = int64_t{1200};
  nlohmann::json descriptor;
  CaptureRequest(properties, "gcp", "gcs://bucket/key", Operation::ImplicitStat, descriptor, nullptr,
                 use_worker_broker);
  ASSERT_FALSE(descriptor.empty());
  EXPECT_EQ(descriptor["url"], use_worker_broker ? "" : "https://broker/assume-role");
  EXPECT_EQ(descriptor["request"]["csp"], "gcp");
  EXPECT_EQ(descriptor["request"]["gcpServiceAccountEmail"], "reader@example.iam.gserviceaccount.com");
  EXPECT_FALSE(descriptor["request"].contains("credentialType"));
  EXPECT_EQ(descriptor["origin"]["endpoint"], "https://storage.googleapis.com");
  EXPECT_EQ(descriptor["origin"]["request_timeout_ms"], 1200);
}

INSTANTIATE_TEST_SUITE_P(BrokerUrl, TalonGcpBrokerRequestTest, ::testing::Bool());

enum class TalonBrokerSource { None, Endpoint, Worker };

class TalonBrokerOperationTest : public TalonBrokerRequestTest,
                                 public ::testing::WithParamInterface<std::tuple<int, bool, TalonBrokerSource>> {};

TEST_P(TalonBrokerOperationTest, OptionalNamespaceAndBrokerReachEveryOperation) {
  const auto [operation, with_namespace, broker_source] = GetParam();
  const bool with_broker = broker_source != TalonBrokerSource::None;
  const bool use_worker_broker = broker_source == TalonBrokerSource::Worker;
  api::Properties properties;
  if (with_namespace)
    properties["fs.talon.namespace"] = std::string("tenant-a");
  if (broker_source == TalonBrokerSource::Endpoint) {
    properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/assume-role");
  } else if (use_worker_broker) {
    properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
    properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
    properties[PROPERTY_FS_USE_IAM] = true;
  }
  if (with_broker) {
    properties[PROPERTY_FS_ADDRESS] = std::string("https://s3.us-west-2.amazonaws.com");
    properties[PROPERTY_FS_REGION] = std::string("us-west-2");
    properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
    properties[PROPERTY_FS_ROLE_ARN] = std::string("arn:aws:iam::123456789012:role/reader");
    properties[PROPERTY_FS_EXTERNAL_ID] = std::string("tenant-reader");
  }
  const Operation operations[] = {Operation::Stat, Operation::ImplicitStat, Operation::Read, Operation::Load,
                                  Operation::BatchLoad};
  nlohmann::json descriptor;
  CaptureRequest(properties, "aws", "s3://bucket/key", operations[operation], descriptor, nullptr, use_worker_broker);
  if (with_broker) {
    ASSERT_FALSE(descriptor.empty());
    EXPECT_EQ(descriptor["url"], use_worker_broker ? "" : "https://broker/assume-role");
    EXPECT_EQ(descriptor["request"]["roleArn"], "arn:aws:iam::123456789012:role/reader");
    EXPECT_EQ(descriptor["request"]["externalId"], "tenant-reader");
    EXPECT_FALSE(descriptor["request"].contains("credentialType"));
  } else {
    EXPECT_TRUE(descriptor.empty());
  }
}

INSTANTIATE_TEST_SUITE_P(OptionalRequestOptions,
                         TalonBrokerOperationTest,
                         ::testing::Combine(::testing::Range(0, 5),
                                            ::testing::Bool(),
                                            ::testing::Values(TalonBrokerSource::None,
                                                              TalonBrokerSource::Endpoint,
                                                              TalonBrokerSource::Worker)));

class TalonWorkerBrokerRoleTest
    : public TalonBrokerRequestTest,
      public ::testing::WithParamInterface<std::tuple<const char*, const char*, const char*>> {};

TEST_P(TalonWorkerBrokerRoleTest, ForwardsSupportedTargetRoles) {
  const auto [provider, csp, role] = GetParam();
  api::Properties properties;
  properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
  properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string(provider);
  properties[PROPERTY_FS_USE_IAM] = true;
  properties[PROPERTY_FS_ADDRESS] = std::string("https://storage.example");
  properties[PROPERTY_FS_REGION] = std::string("test-region");
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  properties[PROPERTY_FS_ROLE_ARN] = std::string(role);
  const auto uri = std::string(csp ? csp : "s3") + "://bucket/key";
  nlohmann::json descriptor;
  CaptureRequest(properties, provider, uri, Operation::ImplicitStat, descriptor, nullptr, csp != nullptr);
  if (csp == nullptr) {
    EXPECT_TRUE(descriptor.empty());
    return;
  }
  ASSERT_FALSE(descriptor.empty());
  EXPECT_EQ(descriptor["url"], "");
  EXPECT_EQ(descriptor["request"]["csp"], csp);
  EXPECT_EQ(descriptor["request"]["roleArn"], role);
  EXPECT_FALSE(descriptor["request"].contains("credentialType"));
  EXPECT_FALSE(descriptor["request"].contains("externalId"));
  EXPECT_EQ(descriptor["origin"]["use_virtual_host"], true);
}

INSTANTIATE_TEST_SUITE_P(S3CompatibleClouds,
                         TalonWorkerBrokerRoleTest,
                         ::testing::Values(std::make_tuple("aliyun", "ali", "acs:ram::123456789012:role/reader"),
                                           std::make_tuple("tencent", "tc", "qcs::cam::uin/123456:roleName/reader"),
                                           std::make_tuple("huawei", nullptr, "huawei-reader"),
                                           std::make_tuple("volcengine", nullptr, "trn:iam::123456:role/reader")));

TEST(TalonRawBridgeTest, RejectsInvalidNamespaceWithoutRequiringBroker) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  for (const auto& name : {std::string("../escape"), std::string("worker_identity"), std::string(256, 'n')}) {
    properties["fs.talon.namespace"] = name;
    ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
    EXPECT_TRUE(client->Load({"s3://bucket/empty", 0, ""}).status().IsInvalid());
  }
}

TEST(TalonRawBridgeTest, EmptyNamespaceAndBrokerDoNotRequireCloudProperties) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string();
  for (const auto* name : {"", "default", "tenant-a"}) {
    properties[PROPERTY_FS_TALON_NAMESPACE] = std::string(name);
    ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    EXPECT_TRUE(talon::TalonClient::Make(config).ok());
  }
}

TEST(TalonRawBridgeTest, InvalidNamespaceEncodingReturnsStatus) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  properties[PROPERTY_FS_TALON_NAMESPACE] = std::string(1, char(0xff));
  EXPECT_NO_THROW({
    ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    const auto result = talon::TalonClient::Make(config);
    EXPECT_TRUE(result.status().IsInvalid());
  });
}

class TalonRequestOverrideTest : public TalonBrokerRequestTest, public ::testing::WithParamInterface<int> {};

TEST_P(TalonRequestOverrideTest, OverridesInheritAndClearIndependently) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_NAMESPACE] = std::string("base-ns");
  properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/default");
  properties[PROPERTY_FS_REGION] = std::string("us-west-2");
  properties[PROPERTY_FS_ROLE_ARN] = std::string("role");
  const char* broker =
      R"({"url":"https://broker/request","request":{"csp":"aws"},"origin":{"endpoint":"storage.example","region":"us-west-2"}})";
  const LoonTalonRequestOptions options[] = {
      {nullptr, nullptr}, {"request-ns", nullptr}, {nullptr, broker}, {"", ""}, {"default", nullptr}};
  nlohmann::json descriptor;
  CaptureRequest(properties, "aws", "s3://bucket/key", Operation::Stat, descriptor, &options[GetParam()]);
  if (GetParam() == 3) {
    EXPECT_TRUE(descriptor.empty());
  } else {
    ASSERT_FALSE(descriptor.empty());
    EXPECT_EQ(descriptor["url"], GetParam() == 2 ? "https://broker/request" : "https://broker/default");
  }
}

INSTANTIATE_TEST_SUITE_P(Independent, TalonRequestOverrideTest, ::testing::Range(0, 5));

TEST(TalonRawBridgeTest, EmptyOperationsDoNotContactCoordinator) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:1";
  config.talon_block_size = 8388608;
  config.talon_max_idle_per_addr = 8;
  ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
  uint8_t output = 0x7f;
  ASSERT_AND_ASSIGN(const auto read, client->Read("s3://bucket/empty", 0, 1, &output, talon::TalonObjectStat{0, ""}));
  EXPECT_EQ(read, 0);
  EXPECT_EQ(output, 0x7f);
  ASSERT_AND_ASSIGN(const auto load, client->Load({"s3://bucket/empty", 0, ""}));
  EXPECT_EQ(load.size, 0);
  EXPECT_EQ(load.blocks, 0);
  ASSERT_AND_ASSIGN(const auto batch, client->BatchLoad({}));
  EXPECT_TRUE(batch.status.ok());
  EXPECT_TRUE(batch.results.empty());
  EXPECT_TRUE(batch.failed_files.empty());
}

TEST(TalonRawBridgeTest, ValidatesRawInputsBeforeNetworkIO) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:1";
  config.talon_block_size = 8388608;
  config.talon_max_idle_per_addr = 8;
  ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
  uint8_t output = 0x7f;
  EXPECT_TRUE(client->Stat("invalid").status().IsInvalid());
  EXPECT_TRUE(client->Read("invalid", 0, 0, nullptr).status().IsInvalid());
  EXPECT_TRUE(client->Read("s3://bucket/key", 0, 1, nullptr).status().IsInvalid());
  EXPECT_TRUE(client->Read("s3://bucket/key", 0, UINT64_MAX, &output).status().IsInvalid());
  EXPECT_TRUE(client->Read("s3://bucket/key", UINT64_MAX, 1, &output).status().IsInvalid());
  EXPECT_TRUE(client->Load({"invalid", 0, ""}).status().IsInvalid());
  EXPECT_TRUE(client->Load({"s3://bucket/key", UINT64_MAX, ""}).status().IsInvalid());
  const auto batch = client->BatchLoad({{"s3://bucket/key", 0, ""}, {"invalid", 0, ""}});
  ASSERT_TRUE(batch.ok()) << batch.status();
  EXPECT_TRUE(batch->status.IsInvalid()) << batch->status;
  EXPECT_TRUE(batch->results.empty());
  EXPECT_TRUE(batch->failed_files.empty());
  EXPECT_EQ(output, 0x7f);
}

TEST(TalonRawBridgeTest, InvalidConfigurationPreservesDiagnostic) {
  api::Properties properties;
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  properties[PROPERTY_FS_TALON_BLOCK_SIZE] = uint32_t{0};
  properties[PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR] = uint32_t{8};
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
  const auto result = talon::TalonClient::Make(config);
  ASSERT_FALSE(result.ok());
  EXPECT_NE(result.status().message().find("block_size"), std::string::npos) << result.status();
}

TEST(TalonBrokerLiveTest, ReadsAndPrewarmsWithRequestCredentials) {
  const char* case_path = std::getenv("TEST_ENV_TALON_BROKER_CASE");
  if (case_path == nullptr) {
    GTEST_SKIP() << "Set TEST_ENV_TALON_BROKER_CASE to a test case JSON file";
  }
  std::ifstream case_file(case_path);
  ASSERT_TRUE(case_file.good());
  const auto live = nlohmann::json::parse(case_file);
  api::Properties properties;
  for (const auto& [name, value] : live.at("properties").items()) {
    ASSERT_EQ(api::SetValue(properties, name.c_str(), value.get<std::string>().c_str()), std::nullopt);
  }
  const auto uri = live.at("uri").get<std::string>();
  const auto key = live.at("key").get<std::string>();
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
  const bool use_worker_broker = config.credential_endpoint.empty();
  std::vector<uint8_t> expected;
  std::optional<int64_t> origin_size;
  if (use_worker_broker) {
    ASSERT_TRUE(config.use_iam);
    ASSERT_TRUE(config.role_arn.empty());
    ASSERT_TRUE(config.gcp_target_service_account.empty());
    ASSERT_TRUE(talon::ShouldTalonUseCredentialBroker(config));
    // Read through the workload's native IAM before accessing the same object through Talon.
    auto origin_properties = properties;
    origin_properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Disabled);
    ASSERT_AND_ASSIGN(const auto origin_fs,
                      GetFileSystem(std::make_shared<const api::Properties>(std::move(origin_properties))));
    ASSERT_AND_ASSIGN(const auto origin_file, origin_fs->OpenInputFile(key));
    ASSERT_AND_ASSIGN(origin_size, origin_file->GetSize());
    ASSERT_GT(*origin_size, 0);
    ASSERT_LE(*origin_size, 1024 * 1024);
    ASSERT_AND_ASSIGN(const auto reference, origin_file->ReadAt(0, 1024));
    expected.assign(reference->data(), reference->data() + reference->size());
    ASSERT_STATUS_OK(origin_file->Close());
  } else {
    std::ifstream reference(live.at("reference").get<std::string>(), std::ios::binary);
    ASSERT_TRUE(reference.good());
    expected.assign(std::istreambuf_iterator<char>(reference), std::istreambuf_iterator<char>());
  }
  ASSERT_FALSE(expected.empty());
  ASSERT_LE(expected.size(), 1024);
  ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
  ASSERT_AND_ASSIGN(const auto stat, client->Stat(uri));
  ASSERT_GE(stat.size, expected.size());
  ASSERT_LE(stat.size, 1024U * 1024U);  // Bound real-cloud prewarm traffic.
  RecordProperty("object_size", std::to_string(stat.size));
  RecordProperty("compared_bytes", std::to_string(expected.size()));
  std::vector<uint8_t> output(expected.size());
  for (int i = 0; i < 2; ++i) {
    ASSERT_AND_ASSIGN(const auto count, client->Read(uri, 0, output.size(), output.data()));
    ASSERT_EQ(count, expected.size());
    EXPECT_TRUE(output == expected);
  }
  if (use_worker_broker) {
    EXPECT_EQ(stat.size, static_cast<uint64_t>(*origin_size));
    return;
  }
  ASSERT_AND_ASSIGN(const auto provider, api::GetValue<std::string>(std::make_shared<const api::Properties>(properties),
                                                                    PROPERTY_FS_CLOUD_PROVIDER));
  ASSERT_AND_ASSIGN(const auto bucket, api::GetValue<std::string>(std::make_shared<const api::Properties>(properties),
                                                                  PROPERTY_FS_BUCKET_NAME));
  ASSERT_AND_ASSIGN(auto reader, client->OpenObject(provider, bucket, key, std::nullopt));
  ASSERT_AND_ASSIGN(const auto read, reader.ReadAtAsync(0, output.size(), output.data()).result());
  EXPECT_EQ(read, expected.size());
  EXPECT_TRUE(output == expected);
  const talon::TalonLoadRequest request{uri, stat.size, stat.version};
  ASSERT_AND_ASSIGN(const auto load, client->Load(request));
  EXPECT_EQ(load.size, stat.size);
  ASSERT_AND_ASSIGN(const auto batch, client->BatchLoad({request}));
  ASSERT_STATUS_OK(batch.status);
  ASSERT_EQ(batch.results.size(), 1);
  EXPECT_EQ(batch.results[0].size, stat.size);
  ASSERT_AND_ASSIGN(const auto after_prewarm, client->Read(uri, 0, output.size(), output.data(), stat));
  EXPECT_EQ(after_prewarm, expected.size());
  EXPECT_TRUE(output == expected);

  // A second namespace uses the public C request options on a client with no
  // cloud defaults. The live harness verifies a separate cold fill, then reuse.
  ASSERT_AND_ASSIGN(
      const auto namespace_name,
      api::GetValue<std::string>(std::make_shared<const api::Properties>(properties), PROPERTY_FS_TALON_NAMESPACE));
  ASSERT_AND_ASSIGN(
      const auto coordinator,
      api::GetValue<std::string>(std::make_shared<const api::Properties>(properties), PROPERTY_FS_TALON_COORDINATOR));
  ASSERT_AND_ASSIGN(const auto block_size, api::GetValue<uint32_t>(std::make_shared<const api::Properties>(properties),
                                                                   PROPERTY_FS_TALON_BLOCK_SIZE));
  std::array<std::string, 3> ffi_keys = {PROPERTY_FS_TALON_COORDINATOR, PROPERTY_FS_TALON_BLOCK_SIZE,
                                         PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR};
  std::array<std::string, 3> ffi_values = {coordinator, std::to_string(block_size), "8"};
  LoonProperty ffi_items[3];
  for (size_t i = 0; i < 3; ++i) ffi_items[i] = {ffi_keys[i].data(), ffi_values[i].data()};
  const LoonProperties ffi_properties{ffi_items, 3};
  LoonTalonClientHandle ffi_client = 0;
  const auto ffi_cleanup = folly::makeGuard([&] { loon_talon_client_destroy(ffi_client); });
  const auto ffi_ok = [](LoonFFIResult status) {
    const bool ok = status.err_code == LOON_SUCCESS;
    if (!ok)
      ADD_FAILURE() << loon_ffi_get_errmsg(&status);
    loon_ffi_free_result(&status);
    return ok;
  };
  ASSERT_TRUE(ffi_ok(loon_talon_client_create(&ffi_properties, &ffi_client)));
  const std::string ffi_namespace = namespace_name + "-ffi";
  const auto broker_json = live.at("credential_broker").get<std::string>();
  const LoonTalonRequestOptions options{ffi_namespace.c_str(), broker_json.c_str()};
  LoonTalonResult* raw = nullptr;
  ASSERT_TRUE(ffi_ok(loon_talon_stat(ffi_client, uri.c_str(), &options, &raw)));
  std::unique_ptr<LoonTalonResult, decltype(&loon_talon_result_free)> ffi_result(raw, loon_talon_result_free);
  ASSERT_NE(ffi_result, nullptr);
  EXPECT_EQ(ffi_result->data.stat.size, stat.size);
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(ffi_ok(loon_talon_read(ffi_client, uri.c_str(), 0, output.size(), stat.version.c_str(), &stat.size,
                                       output.data(), &options, &raw)));
    ffi_result.reset(raw);
    ASSERT_NE(ffi_result, nullptr);
    EXPECT_EQ(ffi_result->data.bytes_read, expected.size());
    EXPECT_TRUE(output == expected);
  }
  const LoonTalonLoadRequest ffi_request{uri.c_str(), stat.size, stat.version.c_str()};
  ASSERT_TRUE(ffi_ok(loon_talon_load(ffi_client, &ffi_request, &options, &raw)));
  ffi_result.reset(raw);
  ASSERT_NE(ffi_result, nullptr);
  EXPECT_EQ(ffi_result->data.load.entries.results[0].size, stat.size);
  ASSERT_TRUE(ffi_ok(loon_talon_batch_load(ffi_client, &ffi_request, 1, &options, &raw)));
  ffi_result.reset(raw);
  ASSERT_NE(ffi_result, nullptr);
  EXPECT_EQ(ffi_result->data.load.count, 1);
  auto denied = loon_talon_read(ffi_client, uri.c_str(), 0, output.size(), stat.version.c_str(), &stat.size,
                                output.data(), nullptr, &raw);
  ffi_result.reset(raw);
  EXPECT_NE(denied.err_code, LOON_SUCCESS);
  loon_ffi_free_result(&denied);

  auto static_config = config;
  static_config.credential_endpoint.clear();
  ASSERT_AND_ASSIGN(const auto static_client, talon::TalonClient::Make(static_config));
  EXPECT_FALSE(static_client->Read(uri, 0, output.size(), output.data(), stat).ok());
  if (live.value("reject_external_id", false)) {
    auto wrong_config = config;
    wrong_config.external_id += "-invalid";
    ASSERT_AND_ASSIGN(const auto wrong_identity, talon::TalonClient::Make(wrong_config));
    EXPECT_FALSE(wrong_identity->Read(uri, 0, output.size(), output.data(), stat).ok());
  }
}

namespace {

class ScopedEnv final {
  public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name); old != nullptr) {
      old_value_ = old;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }

  ~ScopedEnv() {
    if (old_value_.has_value()) {
      setenv(name_.c_str(), old_value_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  private:
  const std::string name_;
  std::optional<std::string> old_value_;
};

}  // namespace

class TalonAzureBrokerRequestTest : public TalonBrokerRequestTest, public ::testing::WithParamInterface<bool> {};

TEST_P(TalonAzureBrokerRequestTest, AzureAssumeRoleDescriptorRequiresExplicitEndpoint) {
  ScopedEnv azurite("USE_AZURITE", nullptr);
  const bool has_endpoint = GetParam();
  api::Properties properties;
  if (has_endpoint) {
    properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/assume-role");
  } else {
    properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
    properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
  }
  properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string("azure");
  properties[PROPERTY_FS_ADDRESS] = std::string("core.windows.net");
  properties[PROPERTY_FS_USE_SSL] = true;
  properties[PROPERTY_FS_REGION] = std::string("westus3");
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  properties[PROPERTY_FS_ACCESS_KEY_ID] = std::string("account");
  properties[PROPERTY_FS_AZURE_CLIENT_ID] = std::string("client");
  properties[PROPERTY_FS_AZURE_TENANT_ID] = std::string("tenant");
  nlohmann::json descriptor;
  CaptureRequest(properties, "azure", "az://bucket/key", Operation::Stat, descriptor);
  if (!has_endpoint) {
    EXPECT_TRUE(descriptor.empty());
    return;
  }
  ASSERT_FALSE(descriptor.empty());
  EXPECT_EQ(descriptor["url"], "https://broker/assume-role");
  EXPECT_EQ(descriptor["request"], (nlohmann::json{{"csp", "azure"},
                                                   {"region", "westus3"},
                                                   {"bucket", "bucket"},
                                                   {"durationSeconds", 900},
                                                   {"azureAccountName", "account"},
                                                   {"azureClientId", "client"},
                                                   {"azureTenantId", "tenant"}}));
  EXPECT_EQ(descriptor["origin"]["endpoint"], "https://account.blob.core.windows.net");
  EXPECT_EQ(descriptor["origin"]["use_virtual_host"], true);
}

INSTANTIATE_TEST_SUITE_P(BrokerUrl, TalonAzureBrokerRequestTest, ::testing::Bool());

enum class TalonIamBrokerSource { Explicit, ExplicitWithTarget, Worker };

class TalonBrokerIamTest : public TalonBrokerRequestTest,
                           public ::testing::WithParamInterface<std::tuple<const char*, TalonIamBrokerSource, bool>> {};

TEST_P(TalonBrokerIamTest, UseIamSelectsBrokerIdentityAndOmitsTargetFields) {
  ScopedEnv azurite("USE_AZURITE", nullptr);
  const auto [provider, broker_source, use_virtual_host] = GetParam();
  const bool use_worker_broker = broker_source == TalonIamBrokerSource::Worker;
  api::Properties properties;
  properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string(provider);
  if (use_worker_broker) {
    properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
    properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
  } else {
    properties[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/credentials");
  }
  properties[PROPERTY_FS_REGION] = std::string();
  properties[PROPERTY_FS_USE_IAM] = true;
  properties[PROPERTY_FS_USE_SSL] = true;
  properties[PROPERTY_FS_USE_VIRTUAL_HOST] = use_virtual_host;
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  properties[PROPERTY_FS_LOAD_FREQUENCY] = int32_t{1800};
  properties[PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS] = int64_t{1400};
  std::string uri;
  std::string expected_csp = provider;
  std::string expected_endpoint;
  bool expected_virtual_host = use_virtual_host;
  if (std::string(provider) == "aws") {
    properties[PROPERTY_FS_ADDRESS] = std::string("s3.us-west-2.amazonaws.com");
    properties[PROPERTY_FS_REGION] = std::string("us-west-2");
    uri = "s3://bucket/key";
    expected_endpoint = "https://s3.us-west-2.amazonaws.com";
  } else if (std::string(provider) == "aliyun") {
    properties[PROPERTY_FS_ADDRESS] = std::string("s3.oss-cn-hangzhou.aliyuncs.com");
    properties[PROPERTY_FS_REGION] = std::string("cn-hangzhou");
    uri = "ali://bucket/key";
    expected_csp = "ali";
    expected_endpoint = "https://s3.oss-cn-hangzhou.aliyuncs.com";
    expected_virtual_host = true;
  } else if (std::string(provider) == "tencent") {
    properties[PROPERTY_FS_ADDRESS] = std::string("cos.ap-beijing.myqcloud.com");
    properties[PROPERTY_FS_REGION] = std::string("ap-beijing");
    uri = "tc://bucket/key";
    expected_csp = "tc";
    expected_endpoint = "https://cos.ap-beijing.myqcloud.com";
    expected_virtual_host = true;
  } else if (std::string(provider) == "gcp") {
    properties[PROPERTY_FS_ADDRESS] = std::string("storage.googleapis.com");
    uri = "gcs://bucket/key";
    expected_endpoint = "https://storage.googleapis.com";
  } else {
    properties[PROPERTY_FS_ADDRESS] = std::string("core.windows.net");
    properties[PROPERTY_FS_ACCESS_KEY_ID] = std::string("account");
    uri = "az://bucket/key";
    expected_endpoint = "https://account.blob.core.windows.net";
    expected_virtual_host = true;
  }
  if (broker_source == TalonIamBrokerSource::ExplicitWithTarget) {
    properties[PROPERTY_FS_ROLE_ARN] = std::string("unused-role");
    properties[PROPERTY_FS_EXTERNAL_ID] = std::string("unused-external-id");
    properties[PROPERTY_FS_GCP_TARGET_SERVICE_ACCOUNT] = std::string("unused@example.com");
    properties[PROPERTY_FS_AZURE_CLIENT_ID] = std::string("unused-client");
    properties[PROPERTY_FS_AZURE_TENANT_ID] = std::string("unused-tenant");
  }
  nlohmann::json descriptor;
  CaptureRequest(properties, provider, uri, Operation::ImplicitStat, descriptor, nullptr, use_worker_broker);
  ASSERT_FALSE(descriptor.empty());
  EXPECT_EQ(descriptor.at("url"), use_worker_broker ? "" : "https://broker/credentials");
  const auto& region = std::get<std::string>(properties.at(PROPERTY_FS_REGION));
  const auto& request = descriptor.at("request");
  EXPECT_EQ(request.at("credentialType"), "iam");
  EXPECT_EQ(request.at("csp"), expected_csp);
  EXPECT_EQ(request.at("bucket"), "bucket");
  EXPECT_EQ(request.at("region"), region);
  EXPECT_EQ(request.at("durationSeconds"), 1800);
  EXPECT_EQ(descriptor.at("origin").at("endpoint"), expected_endpoint);
  EXPECT_EQ(descriptor.at("origin").at("use_virtual_host"), expected_virtual_host);
  EXPECT_EQ(descriptor.at("origin").at("request_timeout_ms"), 1400);
  if (!region.empty()) {
    EXPECT_EQ(descriptor.at("origin").at("region"), region);
  } else {
    EXPECT_FALSE(descriptor.at("origin").contains("region"));
  }
  for (const auto* field : {"roleArn", "externalId", "gcpServiceAccountEmail", "azureClientId", "azureTenantId"}) {
    EXPECT_FALSE(request.contains(field));
  }
  if (std::string(provider) == "azure") {
    EXPECT_EQ(request.at("azureAccountName"), "account");
  }
}

INSTANTIATE_TEST_SUITE_P(Clouds,
                         TalonBrokerIamTest,
                         ::testing::Combine(::testing::Values("aws", "aliyun", "tencent", "gcp", "azure"),
                                            ::testing::Values(TalonIamBrokerSource::Explicit,
                                                              TalonIamBrokerSource::ExplicitWithTarget,
                                                              TalonIamBrokerSource::Worker),
                                            ::testing::Bool()));

TEST_F(TalonBrokerRequestTest, ExternalIamUsesWorkerBrokerWithoutEndpoint) {
  api::Properties properties;
  properties["extfs.source.storage_type"] = std::string("remote");
  properties["extfs.source.address"] = std::string("s3.us-west-2.amazonaws.com");
  properties["extfs.source.bucket_name"] = std::string("bucket");
  properties["extfs.source.region"] = std::string("us-west-2");
  properties["extfs.source.use_ssl"] = std::string("true");
  properties["extfs.source.use_iam"] = std::string("true");
  properties["extfs.source.talon.mode"] = std::to_string(static_cast<uint32_t>(TalonMode::Full));

  nlohmann::json descriptor;
  CaptureRequest(properties, "aws", "s3://bucket/key", Operation::ImplicitStat, descriptor, nullptr, true,
                 "s3://s3.us-west-2.amazonaws.com/bucket/key");
  ASSERT_FALSE(descriptor.empty());
  EXPECT_EQ(descriptor.at("url"), "");
  EXPECT_EQ(descriptor.at("request").at("credentialType"), "iam");
  EXPECT_EQ(descriptor.at("request").at("bucket"), "bucket");
  EXPECT_EQ(descriptor.at("origin").at("endpoint"), "https://s3.us-west-2.amazonaws.com");
}

TEST(TalonRawBridgeTest, UseIamSelectsBrokerMode) {
  for (const auto* provider : {kCloudProviderAWS, kCloudProviderAliyun, kCloudProviderTencent}) {
    SCOPED_TRACE(provider);
    ArrowFileSystemConfig config;
    config.cloud_provider = provider;
    config.talon_coordinator = "127.0.0.1:1";
    config.address = "s3.us-west-2.amazonaws.com";
    config.bucket_name = "bucket";
    config.region = "us-west-2";
    config.credential_endpoint = "https://broker/credentials";
    EXPECT_TRUE(talon::TalonClient::Make(config).status().IsInvalid());
    config.use_iam = true;
    EXPECT_TRUE(talon::TalonClient::Make(config).ok());
    auto missing_region = config;
    missing_region.region.clear();
    EXPECT_TRUE(talon::TalonClient::Make(missing_region).status().IsInvalid());
    for (const int32_t duration : {899, 3601}) {
      auto invalid_duration = config;
      invalid_duration.load_frequency = duration;
      EXPECT_TRUE(talon::TalonClient::Make(invalid_duration).status().IsInvalid());
    }
    config.use_iam = false;
    config.role_arn = "arn:aws:iam::123456789012:role/reader";
    EXPECT_TRUE(talon::TalonClient::Make(config).ok());
  }
}

TEST(TalonRawBridgeTest, AzureBrokerIamValidatesActiveRequestConfiguration) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:1";
  config.cloud_provider = kCloudProviderAzure;
  config.address = "core.windows.net";
  config.access_key_id = "account";
  config.bucket_name = "container";
  config.credential_endpoint = "https://broker/credentials";
  config.use_iam = true;
  config.request_timeout_ms = 0;
  EXPECT_TRUE(talon::TalonClient::Make(config).ok());
  auto missing_account = config;
  missing_account.access_key_id.clear();
  EXPECT_TRUE(talon::TalonClient::Make(missing_account).status().IsInvalid());
  auto missing_bucket = config;
  missing_bucket.bucket_name.clear();
  EXPECT_TRUE(talon::TalonClient::Make(missing_bucket).status().IsInvalid());
  auto invalid_timeout = config;
  invalid_timeout.cred_request_timeout_ms = -1;
  EXPECT_TRUE(talon::TalonClient::Make(invalid_timeout).status().IsInvalid());
  config.credential_endpoint = "file:///credentials";
  ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
  EXPECT_TRUE(client->Load({"az://container/empty", 0, ""}).status().IsInvalid());
}

TEST_F(TalonBrokerRequestTest, RawClientIamWithoutBrokerEndpointKeepsStaticRequests) {
  api::Properties properties;
  properties[PROPERTY_FS_USE_IAM] = true;
  nlohmann::json descriptor;
  CaptureRequest(properties, "aws", "s3://bucket/key", Operation::Stat, descriptor);
  EXPECT_TRUE(descriptor.empty());
}

namespace {

class MetadataInputFile final : public arrow::io::RandomAccessFile {
  public:
  explicit MetadataInputFile(int64_t size = 7)
      : metadata_result(std::shared_ptr<const arrow::KeyValueMetadata>(arrow::key_value_metadata(
            {"ETag", "Content-Length", "owner"}, {"\"origin-etag\"", std::to_string(size), "test-owner"}))),
        data_(arrow::Buffer::FromString(size == 7 ? "payload" : std::string(size, 'x'))) {}

  arrow::Status Close() override { return data_.Close(); }
  bool closed() const override { return data_.closed(); }
  arrow::Result<int64_t> Tell() const override { return data_.Tell(); }
  arrow::Status Seek(int64_t position) override { return data_.Seek(position); }
  arrow::Result<int64_t> GetSize() override { return data_.GetSize(); }
  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override { return data_.Read(nbytes, out); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override { return data_.Read(nbytes); }

  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    ++read_calls;
    ARROW_RETURN_NOT_OK(read_status);
    return data_.ReadAt(position, nbytes, out);
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    ++read_calls;
    ARROW_RETURN_NOT_OK(read_status);
    return data_.ReadAt(position, nbytes);
  }

  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadata() override {
    ++metadata_read_calls;
    return metadata_result;
  }

  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext& io_context) override {
    async_pool = io_context.pool();
    if (async_metadata_read_calls.fetch_add(1) == 0) {
      metadata_requested.MarkFinished();
    }
    return async_result.is_valid()
               ? async_result
               : arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::MakeFinished(metadata_result);
  }

  ~MetadataInputFile() override {
    if (on_destroy) {
      on_destroy();
    }
  }

  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> metadata_result;
  int metadata_read_calls = 0;
  std::atomic<int> read_calls{0};
  arrow::Status read_status;
  std::atomic<int> async_metadata_read_calls{0};
  arrow::Future<> metadata_requested = arrow::Future<>::Make();
  std::function<void()> on_destroy;
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> async_result;
  arrow::MemoryPool* async_pool = nullptr;

  private:
  arrow::io::BufferReader data_;
};

class RejectingMemoryPool final : public arrow::ProxyMemoryPool {
  public:
  RejectingMemoryPool() : arrow::ProxyMemoryPool(arrow::default_memory_pool()) {}

  arrow::Status Allocate(int64_t size, int64_t alignment, uint8_t** out) override {
    last_requested_size = size;
    if (size == 0) {
      return arrow::ProxyMemoryPool::Allocate(size, alignment, out);
    }
    // Stop before network I/O so tests can inspect the allocation request itself.
    return arrow::Status::OutOfMemory("Rejected test allocation");
  }

  int64_t last_requested_size = -1;
};

class LegacyAsyncOriginInputFile : public arrow::io::RandomAccessFile, public NonBlockingRandomAccessFile {
  public:
  arrow::Status Close() override { return data_.Close(); }
  bool closed() const override { return data_.closed(); }
  arrow::Result<int64_t> Tell() const override { return data_.Tell(); }
  arrow::Status Seek(int64_t position) override { return data_.Seek(position); }

  arrow::Result<int64_t> Read(int64_t, void*) override { return arrow::Status::Invalid("Unexpected blocking Read"); }

  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t) override {
    return arrow::Status::Invalid("Unexpected blocking Read");
  }

  // Initialization reads the size cached with origin metadata. Data reads must
  // still use the native async API below rather than the blocking ReadAt.
  arrow::Result<int64_t> GetSize() override { return data_.GetSize(); }

  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadata() override {
    return std::shared_ptr<const arrow::KeyValueMetadata>(
        arrow::key_value_metadata({"ETag", "Content-Length"}, {"\"origin-etag\"", "7"}));
  }

  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext&) override {
    if (pending_metadata.is_valid())
      return pending_metadata;
    return arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::MakeFinished(ReadMetadata());
  }

  arrow::Result<int64_t> ReadAt(int64_t, int64_t, void*) override {
    ++blocking_reads;
    return arrow::Status::Invalid("Unexpected blocking ReadAt");
  }

  arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(data_.GetSize()); }

  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    auto read = data_.ReadAt(position, nbytes, out);
    EXPECT_TRUE(read.ok()) << read.status();
    if (on_read)
      on_read(position);
    if (reads.fetch_add(1) == 0)
      started.MarkFinished();
    return completion;
  }

  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& io_context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    async_pool = io_context.pool();
    auto allocated = arrow::AllocateResizableBuffer(nbytes, async_pool);
    if (!allocated.ok()) {
      return arrow::Future<std::shared_ptr<arrow::Buffer>>::MakeFinished(allocated.status());
    }
    auto buffer = std::move(allocated).ValueOrDie();
    auto future = ReadAtAsyncInto(position, nbytes, buffer->mutable_data());
    return future.Then(
        [buffer = std::move(buffer)](int64_t bytes_read) mutable -> arrow::Result<std::shared_ptr<arrow::Buffer>> {
          ARROW_RETURN_NOT_OK(buffer->Resize(bytes_read));
          return std::shared_ptr<arrow::Buffer>(std::move(buffer));
        });
  }

  std::function<void(int64_t)> on_read;
  std::atomic<int> reads{0};
  std::atomic<int> blocking_reads{0};
  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> pending_metadata;
  arrow::Future<> started = arrow::Future<>::Make();
  arrow::Future<int64_t> completion = arrow::Future<int64_t>::Make();
  arrow::MemoryPool* async_pool = nullptr;

  private:
  arrow::io::BufferReader data_{arrow::Buffer::FromString("payload")};
};

class AsyncOriginInputFile final : public LegacyAsyncOriginInputFile, public tracing::ReadIntoProducer {
  public:
  void SubmitReadInto(int64_t position,
                      int64_t nbytes,
                      uint8_t* out,
                      bool,
                      arrow::Future<int64_t> result,
                      tracing::ReadTrace trace) override {
    ReadAtAsyncInto(position, nbytes, out).AddCallback([result, trace](const arrow::Result<int64_t>& value) mutable {
      trace.Finish(value);
      result.MarkFinished(value);
    });
  }
};

class RecordingFileSystem final : public arrow::fs::LocalFileSystem, public Observable {
  public:
  explicit RecordingFileSystem(std::string identity,
                               const arrow::io::IOContext& io_context = arrow::io::default_io_context())
      : arrow::fs::LocalFileSystem(io_context), identity_(std::move(identity)) {}

  std::string type_name() const override { return "recording"; }

  arrow::Result<std::unordered_map<std::string, std::shared_ptr<FilesystemMetrics>>> GetMetricsSources()
      const override {
    return std::unordered_map<std::string, std::shared_ptr<FilesystemMetrics>>{{kOriginMetricsSource, metrics}};
  }

  const std::shared_ptr<FilesystemMetrics> metrics = std::make_shared<FilesystemMetrics>();

  bool Equals(const arrow::fs::FileSystem& other) const override {
    ++equals_calls_;
    if (this == &other) {
      return true;
    }
    const auto* recording = dynamic_cast<const RecordingFileSystem*>(&other);
    return recording != nullptr && identity_ == recording->identity_;
  }

  arrow::Result<arrow::fs::FileInfoVector> GetFileInfo(const arrow::fs::FileSelector& selector) override {
    ++synchronous_listing_calls_;
    return arrow::fs::FileInfoVector{
        arrow::fs::FileInfo(selector.base_dir + "/synchronous", arrow::fs::FileType::File)};
  }

  arrow::fs::FileInfoGenerator GetFileInfoGenerator(const arrow::fs::FileSelector& selector) override {
    ++generator_calls_;
    last_generator_selector_ = selector;
    std::vector<arrow::fs::FileInfoVector> batches;
    batches.push_back({arrow::fs::FileInfo(selector.base_dir + "/first", arrow::fs::FileType::File)});
    batches.push_back({arrow::fs::FileInfo(selector.base_dir + "/second", arrow::fs::FileType::File)});
    return arrow::MakeVectorGenerator(std::move(batches));
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    const std::lock_guard<std::mutex> lock(input_mutex_);
    ++input_open_calls;
    last_input_path = path;
    ARROW_RETURN_NOT_OK(input_open_status);
    if (fallback_file != nullptr) {
      return fallback_file;
    }
    return input_file;
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    last_input_size = info.size();
    return OpenInputFile(info.path());
  }

  std::shared_ptr<MetadataInputFile> input_file = std::make_shared<MetadataInputFile>();
  std::shared_ptr<arrow::io::RandomAccessFile> fallback_file;
  arrow::Status input_open_status;
  int input_open_calls = 0;
  std::string last_input_path;
  std::atomic<int64_t> last_input_size{-1};

  int synchronous_listing_calls() const { return synchronous_listing_calls_; }
  int generator_calls() const { return generator_calls_; }
  int equals_calls() const { return equals_calls_; }
  const arrow::fs::FileSelector& last_generator_selector() const { return last_generator_selector_; }

  private:
  std::mutex input_mutex_;
  const std::string identity_;
  mutable int equals_calls_ = 0;
  int synchronous_listing_calls_ = 0;
  int generator_calls_ = 0;
  arrow::fs::FileSelector last_generator_selector_;
};

static arrow::Result<std::shared_ptr<FilesystemMetrics>> FindMetricsSource(const ArrowFileSystemPtr& fs,
                                                                           const std::string& source) {
  const auto observable = std::dynamic_pointer_cast<Observable>(fs);
  if (observable == nullptr) {
    return nullptr;
  }
  return observable->GetMetrics(source);
}

class TalonFileSystemServiceFreeTest : public ::testing::Test {
  protected:
  static ArrowFileSystemConfig Config() {
    ArrowFileSystemConfig config;
    config.storage_type = "remote";
    config.cloud_provider = kCloudProviderAWS;
    config.bucket_name = "test-bucket";
    config.talon_mode = TalonMode::Full;
    config.talon_coordinator = "127.0.0.1:7000";
    config.talon_block_size = 8388608;
    return config;
  }

  static arrow::Result<ArrowFileSystemPtr> Wrap(const ArrowFileSystemConfig& config, ArrowFileSystemPtr origin) {
    ARROW_ASSIGN_OR_RAISE(auto talon_fs, TalonFileSystemProducer(config, std::move(origin)).Make());
    return std::make_shared<FileSystemProxy>(config.bucket_name, std::move(talon_fs));
  }
};

class TalonIntegrationTest : public ::testing::Test {
  protected:
  void SetUp() override {
    if (!IsTalonEnv()) {
      GTEST_SKIP() << "Talon integration environment is not configured";
    }

    ASSERT_STATUS_OK(InitTestProperties(properties_));
    FilesystemCache::getInstance().clean();
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));

    path_ = "talon-integration/" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()) + "-" +
            std::to_string(getpid());
    parquet_path_ = path_ + "-parquet";
    expected_.resize(1024 * 1024);
    for (size_t i = 0; i < expected_.size(); ++i) {
      expected_[i] = static_cast<uint8_t>(i % 251);
    }

    ASSERT_AND_ASSIGN(auto output, fs_->OpenOutputStream(path_));
    ASSERT_STATUS_OK(output->Write(expected_.data(), static_cast<int64_t>(expected_.size())));
    ASSERT_STATUS_OK(output->Close());
  }

  void TearDown() override {
    if (fs_ != nullptr) {
      // Let request traces distinguish read-path HEADs from cleanup's existence checks.
      RecordProperty("read_phase_end_unix_ns", std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                  std::chrono::system_clock::now().time_since_epoch())
                                                                  .count()));
      (void)fs_->DeleteFile(path_);
      (void)fs_->DeleteDir(parquet_path_);
      FilesystemCache::getInstance().clean();
    }
  }

  api::Properties properties_;
  ArrowFileSystemPtr fs_;
  std::string path_;
  std::string parquet_path_;
  std::vector<uint8_t> expected_;
};

class TalonCloudMetadataTest : public ::testing::TestWithParam<bool> {
  protected:
  void SetUp() override {
    if (!IsCloudEnv()) {
      GTEST_SKIP() << "Cloud metadata validation requires a cloud environment";
    }
    api::Properties properties;
    ASSERT_STATUS_OK(InitTestProperties(properties));
    ASSERT_AND_ASSIGN(config_, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    if (GetParam() && (config_.cloud_provider == kCloudProviderAzure || config_.cloud_provider == kCloudProviderGCP)) {
      GTEST_SKIP() << "This provider does not use the S3 CRT reader";
    }
    config_.talon_mode = TalonMode::Disabled;
    config_.s3_use_crt = GetParam();
    ASSERT_AND_ASSIGN(origin_fs_, CreateArrowFileSystem(config_));
    path_ = "talon-etag-validation-" + std::to_string(getpid()) + "-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    RecordProperty("provider", config_.cloud_provider);
    RecordProperty("reader", GetParam() ? "crt" : "default");
    RecordProperty("object_path", path_);
  }

  void TearDown() override {
    if (origin_fs_ != nullptr && !path_.empty()) {
      (void)origin_fs_->DeleteFile(path_);
    }
  }

  ArrowFileSystemConfig config_;
  ArrowFileSystemPtr origin_fs_;
  std::string path_;
};

}  // namespace

TEST(TalonConfigTest, DefaultsAreDisabled) {
  api::Properties properties;
  ArrowFileSystemConfig config;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(properties), config));
  EXPECT_EQ(config.talon_mode, TalonMode::Disabled);
  EXPECT_FALSE(config.talon_open_only);
  EXPECT_EQ(config.talon_small_read_threshold, 524288U);
  EXPECT_TRUE(config.talon_coordinator.empty());
  EXPECT_EQ(config.talon_block_size, 256U * 1024U * 1024U);
  EXPECT_EQ(config.talon_max_idle_per_addr, 256U);
}

TEST(TalonConfigTest, RoutingPropertiesValidateInput) {
  api::Properties properties;
  for (const char* mode : {"0", "1", "2"}) {
    EXPECT_EQ(api::SetValue(properties, "fs.talon.mode", mode), std::nullopt);
  }
  for (const char* mode : {"", "-1", "3", "256", "4294967296", "disabled", "full", "small_reads"}) {
    EXPECT_NE(api::SetValue(properties, "fs.talon.mode", mode), std::nullopt);
  }
  for (const char* threshold : {"1", "1048576"}) {
    EXPECT_EQ(api::SetValue(properties, "fs.talon.small_read_threshold", threshold), std::nullopt);
  }
  for (const char* threshold : {"0", "-1", "1048577", "1MiB"}) {
    EXPECT_NE(api::SetValue(properties, "fs.talon.small_read_threshold", threshold), std::nullopt);
  }
}

TEST(TalonConfigTest, TypedRoutingPropertiesAreValidated) {
  api::Properties properties;
  properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:7000");
  properties[PROPERTY_FS_TALON_MODE] = std::string("invalid");
  EXPECT_TRUE(GetFileSystemConfig(std::make_shared<const api::Properties>(properties)).status().IsInvalid());
  for (const uint32_t mode : {3U, 255U, 256U, 258U, UINT32_MAX}) {
    properties[PROPERTY_FS_TALON_MODE] = mode;
    EXPECT_TRUE(GetFileSystemConfig(std::make_shared<const api::Properties>(properties)).status().IsInvalid());
  }
  properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::SmallReads);
  for (const uint32_t threshold : {0U, 1048577U}) {
    properties[PROPERTY_FS_TALON_SMALL_READ_THRESHOLD] = threshold;
    EXPECT_TRUE(GetFileSystemConfig(std::make_shared<const api::Properties>(properties)).status().IsInvalid());
  }
  for (const uint32_t threshold : {1U, 1048576U}) {
    properties[PROPERTY_FS_TALON_SMALL_READ_THRESHOLD] = threshold;
    ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
    EXPECT_EQ(config.talon_mode, TalonMode::SmallReads);
    EXPECT_EQ(config.talon_small_read_threshold, threshold);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, SmallReadsBypassTalonAboveThreshold) {
  api::Properties properties;
  properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string(kCloudProviderAWS);
  properties[PROPERTY_FS_BUCKET_NAME] = std::string("test-bucket");
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:0");
  properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::SmallReads);
  properties["fs.talon.small_read_threshold"] = uint32_t{3};
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  // Large reads must work without the ETag required to initialize a Talon reader.
  origin->input_file->metadata_result = arrow::Status::IOError("metadata unavailable");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  uint8_t out[4] = {};
  ASSERT_AND_ASSIGN(const auto bytes_read, file->ReadAt(1, 4, out));
  EXPECT_EQ(bytes_read, 4);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 4), "aylo");
  ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(1, 4));
  EXPECT_EQ(buffer->ToString(), "aylo");
  ASSERT_AND_ASSIGN(auto async_buffer, file->ReadAsync(1, 4).result());
  EXPECT_EQ(async_buffer->ToString(), "aylo");
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  ASSERT_AND_ASSIGN(const auto async_bytes, async_file->ReadAtAsyncInto(1, 4, out).result());
  EXPECT_EQ(async_bytes, 4);
  ASSERT_STATUS_OK(file->Seek(1));
  ASSERT_AND_ASSIGN(auto sequential_buffer, file->Read(4));
  EXPECT_EQ(sequential_buffer->ToString(), "aylo");
  ASSERT_STATUS_OK(file->Seek(1));
  ASSERT_AND_ASSIGN(const auto sequential_bytes, file->Read(4, out));
  EXPECT_EQ(sequential_bytes, 4);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 0);
}

TEST_F(TalonFileSystemServiceFreeTest, ReadRoutingIncludesThreshold) {
  for (const auto mode : {TalonMode::Full, TalonMode::SmallReads}) {
    for (const int64_t nbytes : {2, 3, 4}) {
      SCOPED_TRACE(static_cast<int>(mode));
      SCOPED_TRACE(nbytes);
      auto config = Config();
      config.talon_mode = mode;
      config.talon_small_read_threshold = 3;
      auto origin = std::make_shared<RecordingFileSystem>("origin");
      const auto error = arrow::Status::IOError("Talon requires origin metadata");
      origin->input_file->metadata_result = error;
      ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
      ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
      auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
      ASSERT_NE(async_file, nullptr);
      uint8_t out[4] = {};
      for (const auto& status : {file->ReadAt(0, nbytes, out).status(), file->ReadAt(0, nbytes).status(),
                                 file->ReadAsync(0, nbytes).result().status(),
                                 async_file->ReadAtAsyncInto(0, nbytes, out).result().status()}) {
        if (config.talon_mode == TalonMode::SmallReads && nbytes == 4) {
          EXPECT_TRUE(status.ok()) << status;
        } else {
          EXPECT_EQ(status, error);
        }
      }
    }
  }
}

TEST_F(TalonFileSystemServiceFreeTest, MetricsOnlyCountReadsRoutedThroughTalon) {
  auto config = Config();
  config.talon_mode = TalonMode::SmallReads;
  config.talon_small_read_threshold = 3;
  config.talon_coordinator = "127.0.0.1:0";
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, std::make_shared<RecordingFileSystem>("origin")));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  uint8_t out[4] = {};
  int64_t expected_count = 0;
  for (const int64_t nbytes : {4, 3, 4}) {
    ASSERT_STATUS_OK(file->ReadAt(0, nbytes, out).status());
    ASSERT_STATUS_OK(file->ReadAt(0, nbytes).status());
    ASSERT_STATUS_OK(file->ReadAsync(0, nbytes).result().status());
    ASSERT_STATUS_OK(async_file->ReadAtAsyncInto(0, nbytes, out).result().status());
    if (nbytes == 3) {
      expected_count += 4;
    }
    EXPECT_EQ(metrics->GetReadCount(), expected_count);
  }
  // Only the four threshold-sized requests attempted Talon and fell back.
  EXPECT_EQ(metrics->GetReadCount(), 4);
  EXPECT_EQ(metrics->GetFailedCount(), 4);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
}

TEST_F(TalonFileSystemServiceFreeTest, LargeReadRoutingPrecedesEofClampingAndPreservesOriginErrors) {
  auto config = Config();
  config.talon_mode = TalonMode::SmallReads;
  config.talon_small_read_threshold = 3;
  for (const bool warm_metadata : {false, true}) {
    SCOPED_TRACE(warm_metadata);
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    const auto error = MakeExtendError(ExtendStatusCode::AwsErrorAccessDenied, "origin denied", "provider detail");
    origin->input_file->read_status = error;
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    if (warm_metadata) {
      ASSERT_AND_ASSIGN(const auto size, file->GetSize());
      ASSERT_EQ(size, 7);
    }
    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);
    uint8_t out[4] = {};
    // Four requested bytes exceed the threshold even though only one remains.
    for (const auto& status :
         {file->ReadAt(6, 4, out).status(), file->ReadAt(6, 4).status(), file->ReadAsync(6, 4).result().status(),
          async_file->ReadAtAsyncInto(6, 4, out).result().status()}) {
      EXPECT_EQ(status, error);
      EXPECT_EQ(status.detail(), error.detail());
    }
  }
}

TEST_F(TalonFileSystemServiceFreeTest, LargeReadsPreserveNativeAsyncOriginAndCallerPool) {
  for (const bool allocating : {false, true}) {
    SCOPED_TRACE(allocating);
    auto config = Config();
    config.talon_mode = TalonMode::SmallReads;
    config.talon_small_read_threshold = 2;
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    auto origin_file = std::make_shared<AsyncOriginInputFile>();
    origin->fallback_file = origin_file;
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);
    arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
    uint8_t out[3] = {};
    auto future =
        allocating
            ? file->ReadAsync(arrow::io::IOContext(&pool), 1, 3).Then([](const std::shared_ptr<arrow::Buffer>& buffer) {
                EXPECT_EQ(buffer->ToString(), "ayl");
                return buffer->size();
              })
            : async_file->ReadAtAsyncInto(1, 3, out);
    EXPECT_TRUE(origin_file->started.is_finished());
    EXPECT_FALSE(future.is_finished());
    origin_file->completion.MarkFinished(3);
    ASSERT_AND_ASSIGN(const auto bytes_read, future.result());
    EXPECT_EQ(bytes_read, 3);
    if (allocating) {
      EXPECT_EQ(origin_file->async_pool, &pool);
    } else {
      EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 3), "ayl");
    }
    ASSERT_STATUS_OK(file->Close());
    EXPECT_TRUE(origin_file->closed());
  }
}

TEST_F(TalonFileSystemServiceFreeTest, LargeReadsSupportBlockingOrigin) {
  auto config = Config();
  config.talon_mode = TalonMode::SmallReads;
  config.talon_small_read_threshold = 2;
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);

  uint8_t out[3] = {};
  // Origins without native async reads may complete synchronously.
  auto future = async_file->ReadAtAsyncInto(1, 3, out);
  ASSERT_AND_ASSIGN(const auto bytes_read, future.result());
  EXPECT_EQ(bytes_read, 3);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 3), "ayl");
  EXPECT_EQ(origin->input_file->read_calls.load(), 1);
}

TEST(TalonConfigTest, MaxIdlePerAddressProperty) {
  constexpr auto key = PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR;
  api::Properties properties;
  ASSERT_AND_ASSIGN(const auto default_limit,
                    api::GetValue<uint32_t>(std::make_shared<const api::Properties>(properties), key));
  EXPECT_EQ(default_limit, 256U);
  ASSERT_EQ(api::SetValue(properties, key, "32"), std::nullopt);
  ASSERT_AND_ASSIGN(const auto explicit_limit,
                    api::GetValue<uint32_t>(std::make_shared<const api::Properties>(properties), key));
  EXPECT_EQ(explicit_limit, 32U);
  for (const char* invalid : {"0", "-1", "4294967296", "invalid"}) {
    EXPECT_NE(api::SetValue(properties, key, invalid), std::nullopt);
  }
}

TEST(TalonConfigTest, ChecksTypedPoolLimitOnlyWhenEnabled) {
  api::Properties properties;
  properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  properties[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:7000");
  properties[PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR] = uint32_t{0};
  ArrowFileSystemConfig config;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(properties), config));

  properties[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
  const auto status =
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(properties), config);
  EXPECT_TRUE(status.IsInvalid()) << status;
  EXPECT_NE(status.message().find(PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR), std::string::npos);
}

TEST(TalonConfigTest, ParsesExplicitProperties) {
  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_STORAGE_TYPE, "remote"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_MODE, "1"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_OPEN_ONLY, "true"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_COORDINATOR, "127.0.0.1:7000"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_BLOCK_SIZE, "8388608"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR, "32"), std::nullopt);

  ArrowFileSystemConfig config;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(properties), config));
  EXPECT_EQ(config.talon_mode, TalonMode::Full);
  EXPECT_TRUE(config.talon_open_only);
  EXPECT_EQ(config.talon_coordinator, "127.0.0.1:7000");
  EXPECT_EQ(config.talon_block_size, 8388608U);
  EXPECT_EQ(config.talon_max_idle_per_addr, 32U);
}

TEST(TalonConfigTest, EnabledRequiresRemoteCoordinatorAndBlockSize) {
  for (const auto& [storage_type, coordinator, block_size] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {"local", "127.0.0.1:7000", "8388608"}, {"remote", "", "8388608"}, {"remote", "127.0.0.1:7000", "0"}}) {
    api::Properties properties;
    ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_STORAGE_TYPE, storage_type.c_str()), std::nullopt);
    ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_MODE, "1"), std::nullopt);
    ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_COORDINATOR, coordinator.c_str()), std::nullopt);
    ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_BLOCK_SIZE, block_size.c_str()), std::nullopt);
    ArrowFileSystemConfig config;
    EXPECT_FALSE(
        ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(properties), config)
            .ok());
  }
}

TEST(TalonConfigTest, CacheKeyIgnoresTalonSettingsWhenDisabled) {
  ArrowFileSystemConfig base;
  base.storage_type = "remote";
  base.cloud_provider = kCloudProviderAWS;
  base.address = "127.0.0.1:9000";
  base.bucket_name = "test-bucket";

  auto other_coordinator = base;
  other_coordinator.talon_coordinator = "127.0.0.1:7000";
  EXPECT_EQ(base.GetCacheKey(), other_coordinator.GetCacheKey());

  auto other_block_size = base;
  other_block_size.talon_block_size = 16777216;
  EXPECT_EQ(base.GetCacheKey(), other_block_size.GetCacheKey());

  auto other_pool_size = base;
  other_pool_size.talon_max_idle_per_addr = 32;
  EXPECT_EQ(base.GetCacheKey(), other_pool_size.GetCacheKey());

  auto other_threshold = base;
  other_threshold.talon_small_read_threshold = 1;
  EXPECT_EQ(base.GetCacheKey(), other_threshold.GetCacheKey());
  auto open_only = base;
  open_only.talon_open_only = true;
  EXPECT_EQ(base.GetCacheKey(), open_only.GetCacheKey());
  base.storage_type = "local";
  open_only.storage_type = "local";
  EXPECT_EQ(base.GetCacheKey(), open_only.GetCacheKey());
}

TEST(TalonConfigTest, CacheKeyIncludesOnlyEffectiveReadRouting) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.talon_mode = TalonMode::Full;
  auto other = config;
  other.talon_small_read_threshold = 1;
  EXPECT_EQ(config.GetCacheKey(), other.GetCacheKey());
  other.talon_mode = TalonMode::SmallReads;
  EXPECT_NE(config.GetCacheKey(), other.GetCacheKey());
  config.talon_mode = TalonMode::SmallReads;
  EXPECT_NE(config.GetCacheKey(), other.GetCacheKey());
}

TEST(TalonConfigTest, CacheKeyIncludesTalonRouting) {
  ArrowFileSystemConfig base;
  base.storage_type = "remote";
  base.cloud_provider = kCloudProviderAWS;
  base.address = "127.0.0.1:9000";
  base.bucket_name = "test-bucket";

  auto enabled = base;
  enabled.talon_mode = TalonMode::Full;
  enabled.talon_coordinator = "127.0.0.1:7000";
  enabled.talon_block_size = 8388608;
  EXPECT_NE(base.GetCacheKey(), enabled.GetCacheKey());

  auto other_coordinator = enabled;
  other_coordinator.talon_coordinator = "127.0.0.1:7001";
  EXPECT_NE(enabled.GetCacheKey(), other_coordinator.GetCacheKey());

  auto other_block_size = enabled;
  other_block_size.talon_block_size = 16777216;
  EXPECT_NE(enabled.GetCacheKey(), other_block_size.GetCacheKey());

  auto other_pool_size = enabled;
  other_pool_size.talon_max_idle_per_addr = 32;
  EXPECT_NE(enabled.GetCacheKey(), other_pool_size.GetCacheKey());
  for (const auto mode : {TalonMode::Full, TalonMode::SmallReads}) {
    auto all = enabled;
    all.talon_mode = mode;
    auto open_only = all;
    open_only.talon_open_only = true;
    EXPECT_NE(all.GetCacheKey(), open_only.GetCacheKey());
  }
}

TEST(TalonTestEnvTest, AddsTalonPropertiesWhenEnabled) {
  ScopedEnv storage_type(ENV_VAR_STORAGE_TYPE, "remote");
  ScopedEnv enabled(ENV_VAR_TALON_ENABLED, "true");
  ScopedEnv coordinator(ENV_VAR_TALON_COORDINATOR, "127.0.0.1:7000");
  ScopedEnv block_size(ENV_VAR_TALON_BLOCK_SIZE, "8388608");

  api::Properties properties;
  ASSERT_STATUS_OK(InitTestProperties(properties));
  EXPECT_TRUE(IsTalonEnv());
  EXPECT_EQ(
      api::GetValue<uint32_t>(std::make_shared<const api::Properties>(properties), PROPERTY_FS_TALON_MODE).ValueOrDie(),
      static_cast<uint32_t>(TalonMode::Full));
  EXPECT_EQ(
      api::GetValue<std::string>(std::make_shared<const api::Properties>(properties), PROPERTY_FS_TALON_COORDINATOR)
          .ValueOrDie(),
      "127.0.0.1:7000");
  EXPECT_EQ(api::GetValue<uint32_t>(std::make_shared<const api::Properties>(properties), PROPERTY_FS_TALON_BLOCK_SIZE)
                .ValueOrDie(),
            8388608U);
}

TEST(TalonTestEnvTest, AcceptsOneAndUsesDefaultBlockSize) {
  ScopedEnv storage_type(ENV_VAR_STORAGE_TYPE, "remote");
  ScopedEnv enabled(ENV_VAR_TALON_ENABLED, "1");
  ScopedEnv coordinator(ENV_VAR_TALON_COORDINATOR, "127.0.0.1:7000");
  ScopedEnv block_size(ENV_VAR_TALON_BLOCK_SIZE, nullptr);

  api::Properties properties;
  ASSERT_STATUS_OK(InitTestProperties(properties));
  EXPECT_TRUE(IsTalonEnv());
  EXPECT_EQ(api::GetValue<uint32_t>(std::make_shared<const api::Properties>(properties), PROPERTY_FS_TALON_BLOCK_SIZE)
                .ValueOrDie(),
            268435456U);
}

TEST(TalonTestEnvTest, DoesNotAddTalonPropertiesWhenDisabled) {
  ScopedEnv storage_type(ENV_VAR_STORAGE_TYPE, "remote");
  ScopedEnv enabled(ENV_VAR_TALON_ENABLED, "false");
  ScopedEnv coordinator(ENV_VAR_TALON_COORDINATOR, "127.0.0.1:7000");
  ScopedEnv block_size(ENV_VAR_TALON_BLOCK_SIZE, "8388608");

  api::Properties properties;
  ASSERT_STATUS_OK(InitTestProperties(properties));
  EXPECT_FALSE(IsTalonEnv());
  EXPECT_FALSE(properties.contains(PROPERTY_FS_TALON_MODE));
  EXPECT_FALSE(properties.contains(PROPERTY_FS_TALON_COORDINATOR));
  EXPECT_FALSE(properties.contains(PROPERTY_FS_TALON_BLOCK_SIZE));
}

TEST(TalonTestEnvTest, RejectsEnabledTalonOutsideRemoteStorage) {
  ScopedEnv storage_type(ENV_VAR_STORAGE_TYPE, "local");
  ScopedEnv enabled(ENV_VAR_TALON_ENABLED, "true");
  ScopedEnv coordinator(ENV_VAR_TALON_COORDINATOR, "127.0.0.1:7000");

  api::Properties properties;
  const auto status = InitTestProperties(properties);
  EXPECT_TRUE(status.IsInvalid()) << status.ToString();
}

TEST(TalonTestEnvTest, RequiresCoordinatorWhenEnabled) {
  ScopedEnv storage_type(ENV_VAR_STORAGE_TYPE, "remote");
  ScopedEnv enabled(ENV_VAR_TALON_ENABLED, "true");
  ScopedEnv coordinator(ENV_VAR_TALON_COORDINATOR, nullptr);

  api::Properties properties;
  const auto status = InitTestProperties(properties);
  EXPECT_TRUE(status.IsInvalid()) << status.ToString();
}

TEST(TalonFileSystemTest, S3CompatibleProviderIdentityIsPartOfEquality) {
  ArrowFileSystemConfig aws;
  aws.storage_type = "remote";
  aws.cloud_provider = kCloudProviderAWS;
  aws.address = "127.0.0.1:9000";
  aws.bucket_name = "test-bucket";
  aws.access_key_id = "access-key";
  aws.access_key_value = "secret-key";
  aws.region = "us-east-1";
  aws.use_ssl = false;

  auto aliyun = aws;
  aliyun.cloud_provider = kCloudProviderAliyun;

  ASSERT_AND_ASSIGN(auto aws_fs, CreateArrowFileSystem(aws));
  ASSERT_AND_ASSIGN(auto aliyun_fs, CreateArrowFileSystem(aliyun));
  const auto aws_proxy = std::dynamic_pointer_cast<FileSystemProxy>(aws_fs);
  const auto aliyun_proxy = std::dynamic_pointer_cast<FileSystemProxy>(aliyun_fs);
  ASSERT_NE(aws_proxy, nullptr);
  ASSERT_NE(aliyun_proxy, nullptr);
  EXPECT_EQ(aws_proxy->base_path(), "test-bucket/");
  EXPECT_EQ(aliyun_proxy->base_path(), "test-bucket/");
  EXPECT_EQ(std::dynamic_pointer_cast<FileSystemProxy>(aws_proxy->base_fs()), nullptr);
  EXPECT_EQ(std::dynamic_pointer_cast<FileSystemProxy>(aliyun_proxy->base_fs()), nullptr);
  EXPECT_FALSE(aws_fs->Equals(*aliyun_fs));
  EXPECT_FALSE(aliyun_fs->Equals(*aws_fs));
}

class TalonProviderEqualityTest : public ::testing::TestWithParam<const char*> {};

TEST_P(TalonProviderEqualityTest, ComparesRealProviderAndTalonSymmetrically) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = GetParam();
  config.address = config.cloud_provider == kCloudProviderAzure ? "core.windows.net" : "127.0.0.1:9000";
  config.bucket_name = "test-bucket";
  config.access_key_id = "testaccount";
  config.access_key_value = "c2VjcmV0";
  config.region = "us-east-1";

  ASSERT_AND_ASSIGN(auto disabled, CreateArrowFileSystem(config));
  ASSERT_AND_ASSIGN(auto same_disabled, CreateArrowFileSystem(config));
  EXPECT_TRUE(disabled->Equals(*same_disabled));
  EXPECT_TRUE(same_disabled->Equals(*disabled));

  config.talon_mode = TalonMode::Full;
  config.talon_coordinator = "127.0.0.1:7000";
  ASSERT_AND_ASSIGN(auto enabled, CreateArrowFileSystem(config));
  ASSERT_EQ(disabled->type_name(), enabled->type_name());
  EXPECT_FALSE(enabled->Equals(*disabled));
  EXPECT_FALSE(disabled->Equals(*enabled));

  const auto disabled_proxy = std::dynamic_pointer_cast<FileSystemProxy>(disabled);
  const auto enabled_proxy = std::dynamic_pointer_cast<FileSystemProxy>(enabled);
  ASSERT_NE(disabled_proxy, nullptr);
  ASSERT_NE(enabled_proxy, nullptr);
  EXPECT_FALSE(enabled_proxy->base_fs()->Equals(*disabled_proxy->base_fs()));
  EXPECT_FALSE(disabled_proxy->base_fs()->Equals(*enabled_proxy->base_fs()));
  // A raw provider must also reject its bucket-rooted wrapper despite the matching type name.
  EXPECT_FALSE(disabled_proxy->base_fs()->Equals(*disabled));

  ASSERT_AND_ASSIGN(auto same_enabled, CreateArrowFileSystem(config));
  EXPECT_TRUE(enabled->Equals(*same_enabled));
  EXPECT_TRUE(same_enabled->Equals(*enabled));

  config.talon_mode = TalonMode::Disabled;
  config.access_key_id = "differentaccount";
  ASSERT_AND_ASSIGN(auto different_account, CreateArrowFileSystem(config));
  EXPECT_FALSE(disabled->Equals(*different_account));
  EXPECT_FALSE(different_account->Equals(*disabled));
}

INSTANTIATE_TEST_SUITE_P(CloudProviders,
                         TalonProviderEqualityTest,
                         ::testing::Values(kCloudProviderAWS, kCloudProviderAzure));

TEST(TalonBridgeErrorTest, PreservesClassificationAndDiagnostics) {
  const std::string message =
      "all replicas failed after refresh; last worker 10.0.0.8:9000: worker error: Timeout: backend deadline exceeded";
  for (const auto& [talon_code, storage_code] : {
           std::pair{talon::ffi::TalonErrorCode::Timeout, ExtendStatusCode::StorageTransientTimeout},
           std::pair{talon::ffi::TalonErrorCode::Unavailable, ExtendStatusCode::StorageTransientService},
           std::pair{talon::ffi::TalonErrorCode::RateLimited, ExtendStatusCode::StorageTransientThrottling},
           std::pair{talon::ffi::TalonErrorCode::VersionMismatch, ExtendStatusCode::AwsErrorPreConditionFailed},
           std::pair{talon::ffi::TalonErrorCode::NonRetryable, ExtendStatusCode::AwsErrorNonRetryable},
       }) {
    const auto status =
        talon::internal::ToArrowIoResult("read", static_cast<int32_t>(talon_code), 0, message.c_str()).status();
    const auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), storage_code);
    EXPECT_EQ(detail->retryable(), talon_code == talon::ffi::TalonErrorCode::Timeout ||
                                       talon_code == talon::ffi::TalonErrorCode::Unavailable ||
                                       talon_code == talon::ffi::TalonErrorCode::RateLimited);
    EXPECT_NE(status.message().find(message), std::string::npos);
  }
}

TEST(TalonBridgeErrorTest, HandlesInvalidMissingAndUnknownErrors) {
  EXPECT_TRUE(talon::internal::ToArrowIoResult(
                  "read", static_cast<int32_t>(talon::ffi::TalonErrorCode::InvalidArgument), 0, "bad range")
                  .status()
                  .IsInvalid());
  const auto missing = talon::internal::ToArrowIoResult(
                           "stat", static_cast<int32_t>(talon::ffi::TalonErrorCode::NotFound), 0, "missing object")
                           .status();
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(missing), ENOENT);
  const auto unknown = talon::internal::ToArrowIoResult("read", 99, 0, nullptr).status();
  EXPECT_TRUE(unknown.IsIOError());
  EXPECT_EQ(unknown.detail(), nullptr);
  EXPECT_NE(unknown.message().find("unknown Talon error"), std::string::npos);
  EXPECT_EQ(talon::internal::ToArrowIoResult("read", 0, 42, nullptr).ValueOrDie(), 42);
  EXPECT_TRUE(
      talon::internal::ToArrowIoResult("stat", 0, std::numeric_limits<uint64_t>::max(), nullptr).status().IsIOError());
}

TEST(TalonBridgeTest, MapsClientCreationErrorAndPreservesTalonMessage) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:7000";
  config.talon_block_size = 0;
  config.talon_max_idle_per_addr = 8;
  const auto result = talon::TalonClient::Make(config);

  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsIOError()) << result.status().ToString();
  EXPECT_NE(result.status().message().find("Failed to create Talon client"), std::string::npos);
  EXPECT_NE(result.status().message().find("block_size must be non-zero"), std::string::npos);
}

TEST(TalonBridgeTest, MapsOpenErrorAndPreservesTalonMessage) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:7000";
  config.talon_block_size = 8U * 1024U * 1024U;
  config.talon_max_idle_per_addr = 8;
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));

  const auto result = client->OpenObject("aws", "test-bucket", "", std::nullopt);

  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsIOError()) << result.status().ToString();
  EXPECT_NE(result.status().message().find("Failed to open Talon object"), std::string::npos);
  EXPECT_NE(result.status().message().find("bucket and object key must be non-empty"), std::string::npos);
}

TEST(TalonBridgeTest, OpensVolcengineObjectWithKnownMetadata) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:7000";
  config.talon_block_size = 8U * 1024U * 1024U;
  config.talon_max_idle_per_addr = 8;
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
  ASSERT_AND_ASSIGN(auto reader,
                    client->OpenObject("volcengine", "test-bucket", "path/a", talon::TalonObjectStat{7, "etag"}));
  EXPECT_EQ(reader.KnownSize(), 7);
}

TEST(TalonBridgeTest, MapsAsyncErrorAndPreservesTalonMessage) {
  ArrowFileSystemConfig config;
  config.talon_coordinator = "127.0.0.1:7000";
  config.talon_block_size = 8U * 1024U * 1024U;
  config.talon_max_idle_per_addr = 8;
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
  ASSERT_AND_ASSIGN(auto reader, client->OpenObject("aws", "test-bucket", "path/a", talon::TalonObjectStat{0, ""}));

  const auto result = reader.ReadAtAsync(0, std::numeric_limits<uint64_t>::max(), nullptr).result();

  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsInvalid()) << result.status().ToString();
  EXPECT_NE(result.status().message().find("Failed to read Talon object"), std::string::npos);
  EXPECT_NE(result.status().message().find("Talon read length exceeds isize::MAX"), std::string::npos);
}

TEST(TalonFileSystemTest, PreservesOuterSubtreeAndExtensionInterfaces) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.address = "http://127.0.0.1:9000";
  config.bucket_name = "test-bucket";
  config.access_key_id = "minioadmin";
  config.access_key_value = "minioadmin";
  config.region = "us-east-1";
  config.s3_use_crt = false;
  config.talon_mode = TalonMode::Full;
  config.talon_coordinator = "127.0.0.1:7000";
  config.talon_block_size = 8388608;

  ASSERT_AND_ASSIGN(auto fs, CreateArrowFileSystem(config));
  auto proxy = std::dynamic_pointer_cast<FileSystemProxy>(fs);
  ASSERT_NE(proxy, nullptr);
  EXPECT_EQ(proxy->base_path(), "test-bucket/");
  EXPECT_EQ(std::dynamic_pointer_cast<FileSystemProxy>(proxy->base_fs()), nullptr);
  EXPECT_NE(std::dynamic_pointer_cast<UploadConditional>(fs), nullptr);
  EXPECT_NE(std::dynamic_pointer_cast<UploadSizable>(fs), nullptr);
  EXPECT_NE(std::dynamic_pointer_cast<Observable>(fs), nullptr);
}

TEST(TalonFileSystemTest, UsesNativeAwsIamRegionForWorkerBroker) {
  ScopedEnv region("AWS_REGION", "us-west-2");
  ScopedEnv default_region("AWS_DEFAULT_REGION", nullptr);
  ScopedEnv access_key("AWS_ACCESS_KEY_ID", "test-key");
  ScopedEnv secret_key("AWS_SECRET_ACCESS_KEY", "test-secret");

  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.address = "http://127.0.0.1:9000";
  config.bucket_name = "test-bucket";
  config.use_iam = true;
  config.talon_mode = TalonMode::Full;
  config.talon_coordinator = "127.0.0.1:7000";

  const auto result = CreateArrowFileSystem(config);
  ASSERT_TRUE(result.ok()) << result.status();
}

TEST_F(TalonFileSystemServiceFreeTest, ProducerAcceptsRawProviderFilesystem) {
  const auto config = Config();
  auto origin = std::make_shared<RecordingFileSystem>("origin");

  ASSERT_AND_ASSIGN(auto talon_fs, TalonFileSystemProducer(config, origin).Make());
  EXPECT_EQ(talon_fs->type_name(), "recording");
  EXPECT_EQ(std::dynamic_pointer_cast<FileSystemProxy>(talon_fs), nullptr);
}

TEST_F(TalonFileSystemServiceFreeTest, LazyMetadataIsSharedByConcurrentSizeAndReadRequests) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  const auto origin_file = origin->input_file;
  origin_file->async_result = arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_EQ(origin_file->metadata_read_calls, 0);
  EXPECT_EQ(origin_file->async_metadata_read_calls.load(), 0);
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);

  std::vector<std::future<arrow::Future<int64_t>>> submissions;
  for (int i = 0; i < 16; ++i) {
    submissions.push_back(std::async(std::launch::async, [async_file] { return async_file->GetSizeAsync(); }));
  }
  EXPECT_TRUE(origin_file->metadata_requested.Wait(5));
  for (auto& submitted : submissions) {
    EXPECT_EQ(submitted.wait_for(std::chrono::milliseconds(100)), std::future_status::ready);
  }
  auto buffer = file->ReadAsync({}, 7, 64 * 1024 * 1024);
  uint8_t out = 0;
  auto read_into = async_file->ReadAtAsyncInto(7, 16, &out);
  EXPECT_FALSE(buffer.is_finished());
  EXPECT_FALSE(read_into.is_finished());
  EXPECT_EQ(origin_file->async_metadata_read_calls.load(), 1);
  origin_file->async_result.MarkFinished(origin_file->metadata_result);

  for (auto& submitted : submissions) {
    auto future = submitted.get();
    ASSERT_TRUE(future.Wait(5));
    ASSERT_AND_ASSIGN(const auto size, future.result());
    EXPECT_EQ(size, 7);
  }
  ASSERT_TRUE(buffer.Wait(5));
  ASSERT_AND_ASSIGN(const auto bytes, buffer.result());
  EXPECT_EQ(bytes->size(), 0);
  ASSERT_TRUE(read_into.Wait(5));
  ASSERT_AND_ASSIGN(const auto bytes_read, read_into.result());
  EXPECT_EQ(bytes_read, 0);
  EXPECT_EQ(origin_file->metadata_read_calls, 0);
  EXPECT_EQ(origin_file->async_metadata_read_calls.load(), 1);
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, ThrowingColdCompletionPreservesPublishedResult) {
  for (const auto position : {7, 8, 0}) {
    SCOPED_TRACE(position);
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    auto raw = std::make_shared<MetadataInputFile>();
    raw->async_result = decltype(raw->async_result)::Make();
    origin->fallback_file = raw;
    ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(native, nullptr);
    uint8_t out = 0;
    auto read = native->ReadAtAsyncInto(position, 1, &out);
    ASSERT_FALSE(read.is_finished());
    auto calls = std::make_shared<std::atomic<int>>(0);
    read.AddCallback([calls](const arrow::Result<int64_t>&) {
      if (calls->fetch_add(1) == 0)
        throw std::runtime_error("consumer failed");
    });
    // This subscriber observes the same initialization after the read callback
    // returns, so checking the read result cannot race a second publication.
    auto size = native->GetSizeAsync();
    const auto metadata_error = arrow::Status::IOError("original metadata error");
    raw->async_result.MarkFinished(position == 0 ? metadata_error : raw->metadata_result);
    ASSERT_TRUE(size.Wait(5));
    ASSERT_TRUE(read.Wait(5));
    EXPECT_EQ(calls->load(), 1);
    if (position == 7) {
      ASSERT_AND_ASSIGN(auto count, read.result());
      EXPECT_EQ(count, 0);
    } else if (position == 8) {
      EXPECT_EQ(read.result().status().message(), "Cannot read past end of file");
    } else {
      EXPECT_EQ(read.result().status(), metadata_error);
    }
    EXPECT_EQ(out, 0);
  }
}

#ifdef BUILD_WITH_FIU
TEST_F(TalonFileSystemServiceFreeTest, ColdReadValidationAllocationFailureSettlesOnlyThatRead) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto raw = origin->input_file;
  raw->async_result = decltype(raw->async_result)::Make();
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(native, nullptr);

  uint8_t out = 0;
  auto read = native->ReadAtAsyncInto(8, 1, &out);
  ASSERT_FALSE(read.is_finished());
  auto calls = std::make_shared<std::atomic<int>>(0);
  read.AddCallback([calls](const arrow::Result<int64_t>&) { ++*calls; });
  auto size = native->GetSizeAsync();
  {
    ScopedFiuFault fault(FIUKEY_TALON_READ_SIZE_STATUS_FAIL);
    ASSERT_EQ(fault.enable_result(), 0);
    raw->async_result.MarkFinished(raw->metadata_result);
    ASSERT_TRUE(size.Wait(5));
  }
  ASSERT_TRUE(read.is_finished());
  EXPECT_TRUE(read.result().status().IsIOError()) << read.result().status();
  EXPECT_NE(read.result().status().message().find("Talon read submission"), std::string::npos);
  EXPECT_EQ(calls->load(), 1);
  EXPECT_EQ(size.result().ValueOrDie(), 7);
  auto next = native->ReadAtAsyncInto(7, 1, &out);
  ASSERT_TRUE(next.Wait(5));
  EXPECT_EQ(next.result().ValueOrDie(), 0);
  EXPECT_EQ(out, 0);
  EXPECT_EQ(raw->async_metadata_read_calls.load(), 1);
}
#endif

TEST_F(TalonFileSystemServiceFreeTest, LegacyAsyncOriginCompletesBypassAndFallback) {
  if (std::getenv("STORAGE_TEST_TALON_SINGLE_WORKER"))
    ASSERT_EQ(ConfigureRustRuntime(1, 1), std::nullopt);

  struct ReadCase {
    bool bypass;
    bool ready;
    bool fails;
  };
  const ReadCase cases[] = {{true, true, false}, {true, false, false}, {false, false, false}, {false, false, true}};
  const auto origin_error =
      MakeExtendError(ExtendStatusCode::StorageTransientNetwork, "origin read failed", "origin diagnostic");
  for (const auto& [bypass, ready, fails] : cases) {
    SCOPED_TRACE(::testing::Message() << "bypass=" << bypass << " ready=" << ready << " fails=" << fails);
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    auto raw = std::make_shared<LegacyAsyncOriginInputFile>();
    ASSERT_EQ(tracing::GetReadIntoProducer(raw.get()), nullptr);
    origin->fallback_file = raw;
    auto config = Config();
    config.talon_coordinator = "127.0.0.1:1";
    config.talon_mode = bypass ? TalonMode::SmallReads : TalonMode::Full;
    config.talon_small_read_threshold = 1;
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto underlying, fs->OpenInputFile("prefix/object"));
    auto file = tracing::WrapFile(std::move(underlying), "talon");
    auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(native, nullptr);
    auto out = std::make_shared<std::array<uint8_t, 2>>();
    raw->on_read = [out](int64_t) { (void)out; };  // Keep the destination alive if the wait times out.
    if (ready)
      raw->completion.MarkFinished(out->size());
    auto read = native->ReadAtAsyncInto(0, out->size(), out->data());
    ASSERT_TRUE(raw->started.Wait(5));
    EXPECT_EQ(read.is_finished(), ready);
    if (fails)
      raw->completion.MarkFinished(origin_error);
    else if (!ready)
      raw->completion.MarkFinished(out->size());
    ASSERT_TRUE(read.Wait(5));
    if (bypass)
      EXPECT_EQ(&read.result(), &raw->completion.result());
    if (fails) {
      const auto& status = read.result().status();
      EXPECT_EQ(status.code(), origin_error.code());
      EXPECT_EQ(status.detail(), origin_error.detail());
      EXPECT_NE(status.message().find("Talon failed:"), std::string::npos);
      EXPECT_NE(status.message().find(origin_error.message()), std::string::npos);
    } else {
      ASSERT_AND_ASSIGN(auto count, read.result());
      EXPECT_EQ(count, out->size());
      EXPECT_EQ((*out)[0], 'p');
      EXPECT_EQ((*out)[1], 'a');
    }
    EXPECT_EQ(raw->reads.load(), 1);
    EXPECT_EQ(raw->blocking_reads.load(), 0);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, ColdReadSubscribersBindTheirOwnNativeOriginFallback) {
  namespace ot = opentelemetry::trace;
  namespace sdk = opentelemetry::sdk::trace;
  auto exporter = std::make_unique<opentelemetry::exporter::memory::InMemorySpanExporter>();
  auto data = exporter->GetData();
  auto processor = std::make_unique<sdk::BatchSpanProcessor>(std::move(exporter), sdk::BatchSpanProcessorOptions{});
  tracing::ProviderPtr provider(new sdk::TracerProvider(std::move(processor)));
  ASSERT_EQ(tracing::SetTracerProvider(provider), tracing::TraceConfigResult::kOk);
  const auto reset_provider =
      folly::makeGuard([] { EXPECT_EQ(tracing::SetTracerProvider(nullptr), tracing::TraceConfigResult::kOk); });
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto raw = std::make_shared<AsyncOriginInputFile>();
  raw->pending_metadata = arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
  raw->completion = arrow::Future<int64_t>::MakeFinished(1);
  origin->fallback_file = raw;
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:1";
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(native, nullptr);
  std::array<ot::TraceId, 2> expected;
  raw->on_read = [&](int64_t position) {
    ASSERT_LT(static_cast<size_t>(position), expected.size());
    EXPECT_TRUE(
        tracing::Run(position == 0 ? "leader origin" : "follower origin", [] { return arrow::Status::OK(); }).ok());
  };
  std::array<uint8_t, 2> out{};
  auto submit = [&](size_t index) {
    tracing::TraceParent parent;
    parent.trace_id[0] = parent.span_id[0] = static_cast<uint8_t>(index + 1);
    expected[index] = ot::TraceId(opentelemetry::nostd::span<const uint8_t, 16>(parent.trace_id.data(), 16));
    auto scope = tracing::AttachParent(parent);
    return native->ReadAtAsyncInto(index, 1, &out[index]);
  };
  auto leader = submit(0);
  auto follower = submit(1);
  EXPECT_FALSE(leader.is_finished());
  EXPECT_FALSE(follower.is_finished());
  raw->pending_metadata.MarkFinished(raw->ReadMetadata());
  ASSERT_TRUE(leader.Wait(10));
  ASSERT_TRUE(follower.Wait(10));
  EXPECT_EQ(leader.result().ValueOrDie(), 1);
  EXPECT_EQ(follower.result().ValueOrDie(), 1);
  EXPECT_EQ(raw->reads.load(), 2);
  EXPECT_EQ(out[0], 'p');
  EXPECT_EQ(out[1], 'a');
  ASSERT_TRUE(static_cast<sdk::TracerProvider*>(provider.get())->ForceFlush(std::chrono::seconds(5)));
  std::array<int, 2> origin_spans{};
  for (const auto& span : data->GetSpans()) {
    if (span->GetName() == "leader origin" || span->GetName() == "follower origin") {
      const auto index = span->GetName() == "leader origin" ? 0 : 1;
      EXPECT_EQ(span->GetTraceId(), expected[index]);
      ++origin_spans[index];
    }
  }
  EXPECT_EQ(origin_spans, (std::array{1, 1}));
}

#ifdef BUILD_WITH_FIU
TEST_F(TalonFileSystemServiceFreeTest, ReadAdmissionKeepsSoleTokioWorkerAvailableForCompletion) {
  if (!std::getenv("STORAGE_TEST_TALON_SINGLE_WORKER"))
    GTEST_SKIP() << "Run alone with STORAGE_TEST_TALON_SINGLE_WORKER=1";
  ASSERT_EQ(ConfigureRustRuntime(1, 2), std::nullopt);
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto raw = std::make_shared<AsyncOriginInputFile>();
  raw->completion = arrow::Future<int64_t>::MakeFinished(
      MakeExtendError(ExtendStatusCode::StorageTransientNetwork, "origin read failed", "origin diagnostic"));
  origin->fallback_file = raw;
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:1";
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto underlying, fs->OpenInputFile("prefix/object"));
  auto file = tracing::WrapFile(std::move(underlying), "talon");
  auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(native, nullptr);
  auto warm = native->GetSizeAsync();
  ASSERT_TRUE(warm.Wait(5));
  ASSERT_EQ(warm.result().ValueOrDie(), 7);

  RandomAccessFileWrapper wrapper(file);
  const auto handle = reinterpret_cast<FileSystemReaderHandle>(&wrapper);
  using FFIRead = arrow::Future<std::pair<int, uint64_t>>;
  auto callback = [](void* data, LoonFFIResult result, uint64_t bytes) {
    auto code = result.err_code;
    loon_ffi_free_result(&result);
    static_cast<FFIRead*>(data)->MarkFinished(std::make_pair(code, bytes));
  };
  uint8_t rejected = 0, fallback = 0, eof = 0, seed_out = 0;
  auto unexpected = FFIRead::Make();
  auto delivered = FFIRead::Make();
  auto eof_result = FFIRead::Make();
  auto returned = arrow::Future<>::Make();
  auto direct = arrow::Future<int64_t>::Make();
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
  ASSERT_AND_ASSIGN(auto seed,
                    client->OpenObject("aws", "test-bucket", "prefix/object", talon::TalonObjectStat{7, "etag"}));
  auto seed_read = arrow::Future<int64_t>::Make();
  seed_read.AddCallback([&](const arrow::Result<int64_t>&) {
    // This callback runs on the sole async worker. Both the fallback and its
    // consumer can only make progress once submission returns to Tokio.
    {
      ScopedFiuFault fault(FIUKEY_FFI_ASYNC_READ_CALLBACK_FAIL, false);
      EXPECT_EQ(fault.enable_result(), 0);
      auto result = loon_filesystem_reader_readat_async(handle, 0, 1, &rejected, false, callback, &unexpected);
      EXPECT_EQ(result.err_code, LOON_GOT_EXCEPTION);
      loon_ffi_free_result(&result);
    }
    {
      ScopedFiuFault fault(FIUKEY_TALON_READ_ADMISSION_FAIL, false);
      EXPECT_EQ(fault.enable_result(), 0);
      auto unsuccessful = native->ReadAtAsyncInto(0, 1, &rejected);
      EXPECT_TRUE(unsuccessful.is_finished());
      EXPECT_TRUE(unsuccessful.result().status().IsIOError());
    }
    auto result = loon_filesystem_reader_readat_async(handle, 0, 1, &fallback, true, callback, &delivered);
    EXPECT_EQ(result.err_code, LOON_SUCCESS);
    loon_ffi_free_result(&result);
    EXPECT_FALSE(delivered.is_finished());
    result = loon_filesystem_reader_readat_async(handle, 7, 1, &eof, false, callback, &eof_result);
    EXPECT_EQ(result.err_code, LOON_SUCCESS);
    loon_ffi_free_result(&result);
    direct = native->ReadAtAsyncInto(7, 1, &eof);
    returned.MarkFinished();
  });
  seed.SubmitRead(0, 1, &seed_out, false, std::move(seed_read));
  ASSERT_TRUE(returned.Wait(10));
  ASSERT_TRUE(delivered.Wait(10));
  ASSERT_TRUE(eof_result.Wait(10));
  EXPECT_EQ(delivered.result().ValueOrDie(), std::make_pair(static_cast<int>(LOON_TRANSIENT_NETWORK), uint64_t{0}));
  EXPECT_EQ(eof_result.result().ValueOrDie(), std::make_pair(static_cast<int>(LOON_LOGICAL_ERROR), uint64_t{0}));
  EXPECT_EQ(direct.result().ValueOrDie(), 0);
  EXPECT_FALSE(unexpected.is_finished());
  EXPECT_EQ(rejected, 0);
  EXPECT_EQ(fallback, 'p');
  EXPECT_EQ(eof, 0);
  EXPECT_EQ(raw->reads.load(), 1);
}
#endif

TEST_F(TalonFileSystemServiceFreeTest, PendingLazyInitializationOutlivesClosedFileAndFilesystem) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto destroyed = arrow::Future<std::thread::id>::Make();
  origin->input_file->on_destroy = [destroyed]() mutable { destroyed.MarkFinished(std::this_thread::get_id()); };
  auto metadata = arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
  origin->input_file->async_result = metadata;
  const auto metadata_result = origin->input_file->metadata_result;
  const auto requested = origin->input_file->metadata_requested;
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_EQ(origin->input_file->metadata_read_calls, 0);
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  auto size = async_file->GetSizeAsync();
  EXPECT_TRUE(requested.Wait(5));
  ASSERT_STATUS_OK(file->Close());
  EXPECT_TRUE(file->GetSize().status().IsInvalid());
  file.reset();
  fs.reset();
  origin.reset();
  EXPECT_FALSE(destroyed.is_finished());

  // Stand in for the CRT callback thread. No final origin ownership may be
  // released here, even if the initialization continuation finishes quickly.
  metadata.MarkFinished(metadata_result);
  ASSERT_TRUE(size.Wait(5));
  ASSERT_AND_ASSIGN(const auto resolved_size, size.result());
  EXPECT_EQ(resolved_size, 7);
  ASSERT_TRUE(destroyed.Wait(5));
  EXPECT_NE(destroyed.result().ValueOrDie(), std::this_thread::get_id());
}

TEST_F(TalonFileSystemServiceFreeTest, LazyInitializationRetriesOriginalMetadataErrorOnSameHandle) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  const auto metadata = origin->input_file->metadata_result;
  const auto error = MakeExtendError(ExtendStatusCode::AwsErrorAccessDenied, "metadata denied", "provider detail");
  origin->input_file->metadata_result = error;
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  EXPECT_EQ(file->GetSize().status(), error);
  origin->input_file->metadata_result = metadata;
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, 7);
  EXPECT_EQ(origin->input_file->metadata_read_calls, 0);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 2);
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, LazyInitializationCanRetryFromErrorContinuation) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto metadata = arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
  origin->input_file->async_result = metadata;
  const auto error = MakeExtendError(ExtendStatusCode::AwsErrorAccessDenied, "metadata denied", "provider detail");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  auto recovered = async_file->GetSizeAsync().Then(
      [](const int64_t size) { return arrow::Future<int64_t>::MakeFinished(size); },
      [origin_file = origin->input_file, async_file, error](const arrow::Status& status) {
        EXPECT_EQ(status, error);
        origin_file->async_result = {};
        // Retry while the previous initialization is still completing its
        // callbacks, before that attempt's ownership handle is released.
        return async_file->GetSizeAsync();
      });
  EXPECT_TRUE(origin->input_file->metadata_requested.Wait(5));
  metadata.MarkFinished(error);
  ASSERT_TRUE(recovered.Wait(5));
  ASSERT_AND_ASSIGN(const auto size, recovered.result());
  EXPECT_EQ(size, 7);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 2);
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, InvalidAndZeroLengthReadsDoNotInitializeReader) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  EXPECT_TRUE(async_file->ReadAtAsyncInto(-1, 1, nullptr).result().status().IsInvalid());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(0, -1, nullptr).result().status().IsInvalid());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(0, 1, nullptr).result().status().IsInvalid());
  ASSERT_AND_ASSIGN(const auto bytes_read, async_file->ReadAtAsyncInto(0, 0, nullptr).result());
  EXPECT_EQ(bytes_read, 0);
  ASSERT_AND_ASSIGN(const auto buffer, file->ReadAsync({}, 0, 0).result());
  EXPECT_EQ(buffer->size(), 0);
  ASSERT_STATUS_OK(file->Seek(1));
  ASSERT_AND_ASSIGN(const auto position, file->Tell());
  EXPECT_EQ(position, 1);
  ASSERT_STATUS_OK(file->Close());
  EXPECT_EQ(origin->input_file->metadata_read_calls, 0);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 0);
}

TEST_F(TalonFileSystemServiceFreeTest, CachesObjectMetadataAcrossOpens) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto first, fs->OpenInputFile("prefix/object"));
  ASSERT_EQ(origin->input_open_calls, 1);
  EXPECT_EQ(origin->input_file->metadata_read_calls, 0);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 0);
  ASSERT_AND_ASSIGN(const auto size, first->GetSize());
  EXPECT_EQ(size, 7);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 1);
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(first.get());
  ASSERT_NE(async_file, nullptr);
  ASSERT_AND_ASSIGN(const auto async_size, async_file->GetSizeAsync().result());
  EXPECT_EQ(async_size, 7);
  ASSERT_STATUS_OK(first->Close());

  // Each reader owns an origin file, but cached metadata needs no new HEAD.
  const auto metadata_error = arrow::Status::IOError("origin metadata unavailable");
  const auto second_origin = std::make_shared<MetadataInputFile>(99);
  second_origin->metadata_result = metadata_error;
  origin->input_file = second_origin;
  arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
  ASSERT_AND_ASSIGN(auto second, fs->OpenInputFile(info));
  ASSERT_AND_ASSIGN(const auto cached_size, second->GetSize());
  EXPECT_EQ(cached_size, 7);
  EXPECT_EQ(origin->input_open_calls, 2);
  EXPECT_EQ(second_origin->metadata_read_calls, 0);
  EXPECT_EQ(second_origin->async_metadata_read_calls.load(), 0);
  origin->input_file = std::make_shared<MetadataInputFile>();
  ASSERT_AND_ASSIGN(auto stream, fs->OpenInputStream("prefix/object"));
  EXPECT_EQ(origin->input_open_calls, 3);
  EXPECT_EQ(origin->input_file->metadata_read_calls, 0);
  ASSERT_STATUS_OK(second->Close());
  EXPECT_TRUE(second_origin->closed());
  EXPECT_FALSE(origin->input_file->closed());
  ASSERT_STATUS_OK(stream->Close());
  EXPECT_TRUE(origin->input_file->closed());

  origin->input_file = std::make_shared<MetadataInputFile>();
  origin->input_file->metadata_result = metadata_error;
  ASSERT_AND_ASSIGN(auto other_file, fs->OpenInputFile("prefix/other"));
  EXPECT_EQ(other_file->GetSize().status(), metadata_error);
  auto other_origin = std::make_shared<RecordingFileSystem>("other-origin");
  other_origin->input_file->metadata_result = metadata_error;
  ASSERT_AND_ASSIGN(auto other_fs, Wrap(Config(), other_origin));
  ASSERT_AND_ASSIGN(auto separate_file, other_fs->OpenInputFile("prefix/object"));
  EXPECT_EQ(separate_file->GetSize().status(), metadata_error);
}

TEST_F(TalonFileSystemServiceFreeTest, FailedMetadataLookupCanBeRetried) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  const auto error =
      MakeExtendError(ExtendStatusCode::AwsErrorAccessDenied, "origin metadata denied", "provider detail");
  origin->input_file->metadata_result = error;
  ASSERT_AND_ASSIGN(auto failed_file, fs->OpenInputFile("prefix/object"));
  EXPECT_EQ(failed_file->GetSize().status(), error);
  ASSERT_STATUS_OK(failed_file->Close());

  origin->input_file = std::make_shared<MetadataInputFile>();
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  EXPECT_EQ(origin->input_open_calls, 2);
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, 7);
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, RejectsMissingOrEmptyETag) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  for (const auto& metadata : std::vector<std::shared_ptr<const arrow::KeyValueMetadata>>{
           nullptr, arrow::key_value_metadata({"owner"}, {"test-owner"}), arrow::key_value_metadata({"ETag"}, {""}),
           arrow::key_value_metadata({"ETag"}, {"\"\""})}) {
    origin->input_file = std::make_shared<MetadataInputFile>();
    origin->input_file->metadata_result = metadata;
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    const auto result = file->GetSize();
    ASSERT_FALSE(result.ok());
    EXPECT_TRUE(result.status().IsIOError()) << result.status();
    EXPECT_NE(result.status().message().find("ETag"), std::string::npos);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, EvictsLeastRecentlyUsedObjectMetadata) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  for (int i = 0; i < 4096; ++i) {
    origin->input_file = std::make_shared<MetadataInputFile>();
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/" + std::to_string(i)));
    ASSERT_AND_ASSIGN(const auto size, file->GetSize());
    EXPECT_EQ(size, 7);
    ASSERT_STATUS_OK(file->Close());
  }
  ASSERT_EQ(origin->input_open_calls, 4096);
  origin->input_file = std::make_shared<MetadataInputFile>();
  ASSERT_AND_ASSIGN(auto recent, fs->OpenInputFile("prefix/0"));
  ASSERT_STATUS_OK(recent->Close());
  origin->input_file = std::make_shared<MetadataInputFile>();
  ASSERT_AND_ASSIGN(auto extra, fs->OpenInputFile("prefix/extra"));
  ASSERT_AND_ASSIGN(const auto extra_size, extra->GetSize());
  EXPECT_EQ(extra_size, 7);
  ASSERT_STATUS_OK(extra->Close());

  const auto metadata_error = arrow::Status::IOError("origin metadata unavailable");
  origin->input_file = std::make_shared<MetadataInputFile>();
  origin->input_file->metadata_result = metadata_error;
  ASSERT_AND_ASSIGN(auto retained, fs->OpenInputFile("prefix/0"));
  ASSERT_AND_ASSIGN(const auto retained_size, retained->GetSize());
  EXPECT_EQ(retained_size, 7);
  ASSERT_STATUS_OK(retained->Close());
  origin->input_file = std::make_shared<MetadataInputFile>();
  origin->input_file->metadata_result = metadata_error;
  ASSERT_AND_ASSIGN(auto evicted, fs->OpenInputFile("prefix/1"));
  EXPECT_EQ(evicted->GetSize().status(), metadata_error);
}

TEST_F(TalonFileSystemServiceFreeTest, OwnsConfigWithNormalizedBucket) {
  auto config = Config();
  config.bucket_name = "test-bucket///";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  origin->input_file = std::make_shared<MetadataInputFile>(0);
  ASSERT_AND_ASSIGN(auto fs, TalonFileSystemProducer(config, origin).Make());

  config.bucket_name = "different-bucket";
  config.cloud_provider = "unsupported";
  arrow::fs::FileInfo info("test-bucket/prefix/object", arrow::fs::FileType::File);
  info.set_size(0);
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, 0);
  EXPECT_EQ(origin->input_open_calls, 1);
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, ForwardsPoolLimitAndPreservesTalonValidationError) {
  auto config = Config();
  config.talon_max_idle_per_addr = 0;
  const auto result = Wrap(config, std::make_shared<RecordingFileSystem>("origin"));
  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsIOError()) << result.status();
  EXPECT_NE(result.status().message().find("max_idle_per_addr must be non-zero"), std::string::npos);
}

TEST_F(TalonFileSystemServiceFreeTest, BrokerOriginIsValidatedOnRequest) {
  auto config = Config();
  config.credential_endpoint = "https://broker/assume-role";
  config.region = "us-west-2";
  config.role_arn = "arn:aws:iam::123456789012:role/reader";
  config.address = "https://storage.example/path-not-an-endpoint";
  ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
  const auto result = client->Load({"s3://bucket/empty", 0, ""});
  ASSERT_FALSE(result.ok());
  EXPECT_NE(result.status().message().find("origin endpoint"), std::string::npos);
  EXPECT_EQ(result.status().message().find("path-not-an-endpoint"), std::string::npos);
}

TEST_F(TalonFileSystemServiceFreeTest, NamespaceIsolatesFilesystemIdentityWithoutBroker) {
  auto config = Config();
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto unset_namespace, Wrap(config, origin));
  config.talon_namespace = "default";
  ASSERT_AND_ASSIGN(auto explicit_namespace, Wrap(config, origin));
  EXPECT_FALSE(unset_namespace->Equals(*explicit_namespace));
  config.talon_namespace = "tenant-a";
  ASSERT_AND_ASSIGN(auto tenant_a, Wrap(config, origin));
  config.talon_namespace = "tenant-b";
  ASSERT_AND_ASSIGN(auto tenant_b, Wrap(config, origin));
  EXPECT_FALSE(tenant_a->Equals(*tenant_b));
  EXPECT_FALSE(tenant_a->Equals(*unset_namespace));
}

TEST_F(TalonFileSystemServiceFreeTest, BrokerConfigurationsDoNotShareFilesystemIdentity) {
  auto config = Config();
  config.credential_endpoint = "https://broker/assume-role";
  config.region = "us-west-2";
  config.role_arn = "arn:aws:iam::123456789012:role/reader";
  config.address = "https://storage.example";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto first, Wrap(config, origin));
  config.credential_endpoint = "https://other-broker/assume-role";
  ASSERT_AND_ASSIGN(auto second, Wrap(config, origin));
  EXPECT_FALSE(first->Equals(*second));

  config.credential_endpoint.clear();
  ASSERT_AND_ASSIGN(auto worker_broker, Wrap(config, origin));
  EXPECT_FALSE(first->Equals(*worker_broker));
  config.external_id = "another-tenant";
  ASSERT_AND_ASSIGN(auto different_target, Wrap(config, origin));
  EXPECT_FALSE(worker_broker->Equals(*different_target));
  const auto broker_key = config.GetCacheKey();
  config.use_iam = true;
  ASSERT_AND_ASSIGN(auto role_with_iam, Wrap(config, origin));
  EXPECT_EQ(broker_key, config.GetCacheKey());
  EXPECT_TRUE(different_target->Equals(*role_with_iam));
}

TEST_F(TalonFileSystemServiceFreeTest, OpenWithFileInfoRejectsNonFiles) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  for (const auto type : {arrow::fs::FileType::NotFound, arrow::fs::FileType::Directory}) {
    SCOPED_TRACE(static_cast<int>(type));
    const arrow::fs::FileInfo info("prefix/object", type);
    const auto file = fs->OpenInputFile(info);
    const auto stream = fs->OpenInputStream(info);
    for (const auto& status : {file.status(), stream.status()}) {
      EXPECT_TRUE(status.IsIOError()) << status;
      EXPECT_NE(status.message().find("test-bucket/prefix/object"), std::string::npos);
      if (type == arrow::fs::FileType::NotFound) {
        EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
      } else {
        EXPECT_NE(status.message().find("Not a regular file"), std::string::npos);
      }
    }
  }
  EXPECT_EQ(origin->input_open_calls, 0);
}

TEST_F(TalonFileSystemServiceFreeTest, OpenWithFileInfoAcceptsFileAndUnknown) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  for (const auto type : {arrow::fs::FileType::File, arrow::fs::FileType::Unknown}) {
    for (const int64_t size : {-1, 0, 7}) {
      SCOPED_TRACE(::testing::Message() << "type=" << static_cast<int>(type) << ", size=" << size);
      arrow::fs::FileInfo info("prefix/object", type);
      info.set_size(size);
      origin->input_file = std::make_shared<MetadataInputFile>();
      ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
      origin->input_file = std::make_shared<MetadataInputFile>();
      ASSERT_AND_ASSIGN(auto stream, fs->OpenInputStream(info));
      ASSERT_AND_ASSIGN(const auto known_size, file->GetSize());
      EXPECT_EQ(known_size, size >= 0 ? size : 7);
      ASSERT_STATUS_OK(file->Close());
      ASSERT_STATUS_OK(stream->Close());
    }
  }
  EXPECT_EQ(origin->input_open_calls, 12);
}

TEST_F(TalonFileSystemServiceFreeTest, KnownSizeSkipsMetadataAndReachesOrigin) {
  for (const auto type : {arrow::fs::FileType::File, arrow::fs::FileType::Unknown}) {
    for (const int64_t size : {0, 7}) {
      SCOPED_TRACE(::testing::Message() << "type=" << static_cast<int>(type) << ", size=" << size);
      auto origin = std::make_shared<RecordingFileSystem>("origin");
      origin->input_file = std::make_shared<MetadataInputFile>(size);
      origin->input_file->metadata_result = arrow::Status::IOError("HEAD must not be called");
      auto config = Config();
      config.talon_coordinator = "127.0.0.1:0";
      ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
      arrow::fs::FileInfo info("prefix/object", type);
      info.set_size(size);
      ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
      EXPECT_EQ(origin->last_input_size.load(), size);
      EXPECT_EQ(origin->last_input_path, "test-bucket/prefix/object");
      ASSERT_AND_ASSIGN(const auto known_size, file->GetSize());
      EXPECT_EQ(known_size, size);
      auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
      ASSERT_NE(async_file, nullptr);
      ASSERT_AND_ASSIGN(const auto async_size, async_file->GetSizeAsync().result());
      EXPECT_EQ(async_size, size);
      ASSERT_AND_ASSIGN(const auto buffer, file->ReadAsync({}, 0, 16).result());
      EXPECT_EQ(buffer->ToString(), size == 0 ? "" : "payload");
      EXPECT_EQ(origin->input_file->metadata_read_calls, 0);
      EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 0);
      ASSERT_STATUS_OK(file->Close());

      origin->input_file = std::make_shared<MetadataInputFile>(size);
      origin->input_file->metadata_result = arrow::Status::IOError("HEAD must not be called");
      ASSERT_AND_ASSIGN(auto stream, fs->OpenInputStream(info));
      ASSERT_AND_ASSIGN(const auto bytes, stream->Read(16));
      EXPECT_EQ(bytes->ToString(), size == 0 ? "" : "payload");
      EXPECT_EQ(origin->input_file->metadata_read_calls, 0);
      EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 0);
      ASSERT_STATUS_OK(stream->Close());
    }
  }
}

TEST_F(TalonFileSystemServiceFreeTest, EquivalentTalonFilesystemsCompareEqualSymmetrically) {
  const auto config = Config();
  ASSERT_AND_ASSIGN(auto left, Wrap(config, std::make_shared<RecordingFileSystem>("origin")));
  ASSERT_AND_ASSIGN(auto right, Wrap(config, std::make_shared<RecordingFileSystem>("origin")));
  const auto left_proxy = std::dynamic_pointer_cast<FileSystemProxy>(left);
  const auto right_proxy = std::dynamic_pointer_cast<FileSystemProxy>(right);
  ASSERT_NE(left_proxy, nullptr);
  ASSERT_NE(right_proxy, nullptr);
  const auto left_talon = left_proxy->base_fs();
  const auto right_talon = right_proxy->base_fs();

  EXPECT_TRUE(left_talon->Equals(*right_talon));
  EXPECT_TRUE(right_talon->Equals(*left_talon));
}

TEST_F(TalonFileSystemServiceFreeTest, PreservesProviderTypeName) {
  const auto config = Config();
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, std::make_shared<RecordingFileSystem>("origin")));

  EXPECT_EQ(fs->type_name(), "recording");
}

TEST_F(TalonFileSystemServiceFreeTest, TalonFilesystemComparesUnequalToUndecoratedOrigin) {
  const auto config = Config();
  ASSERT_AND_ASSIGN(auto talon_fs, Wrap(config, std::make_shared<RecordingFileSystem>("origin")));
  auto raw_origin = std::make_shared<RecordingFileSystem>("origin");

  const auto talon_proxy = std::dynamic_pointer_cast<FileSystemProxy>(talon_fs);
  ASSERT_NE(talon_proxy, nullptr);
  const auto talon_base = talon_proxy->base_fs();
  EXPECT_FALSE(talon_base->Equals(*raw_origin));
  EXPECT_FALSE(raw_origin->Equals(*talon_base));
}

TEST_F(TalonFileSystemServiceFreeTest, EqualityIncludesTalonRouting) {
  const auto config = Config();
  ASSERT_AND_ASSIGN(auto base, Wrap(config, std::make_shared<RecordingFileSystem>("origin")));
  const auto base_proxy = std::dynamic_pointer_cast<FileSystemProxy>(base);
  ASSERT_NE(base_proxy, nullptr);
  const auto base_talon = base_proxy->base_fs();

  auto other_coordinator = config;
  other_coordinator.talon_coordinator = "127.0.0.1:7001";
  ASSERT_AND_ASSIGN(auto coordinator_fs, Wrap(other_coordinator, std::make_shared<RecordingFileSystem>("origin")));
  const auto coordinator_proxy = std::dynamic_pointer_cast<FileSystemProxy>(coordinator_fs);
  ASSERT_NE(coordinator_proxy, nullptr);
  const auto coordinator_talon = coordinator_proxy->base_fs();
  EXPECT_FALSE(base_talon->Equals(*coordinator_talon));
  EXPECT_FALSE(coordinator_talon->Equals(*base_talon));

  auto other_block_size = config;
  other_block_size.talon_block_size *= 2;
  ASSERT_AND_ASSIGN(auto block_size_fs, Wrap(other_block_size, std::make_shared<RecordingFileSystem>("origin")));
  const auto block_size_proxy = std::dynamic_pointer_cast<FileSystemProxy>(block_size_fs);
  ASSERT_NE(block_size_proxy, nullptr);
  const auto block_size_talon = block_size_proxy->base_fs();
  EXPECT_FALSE(base_talon->Equals(*block_size_talon));
  EXPECT_FALSE(block_size_talon->Equals(*base_talon));

  auto other_pool_size = config;
  other_pool_size.talon_max_idle_per_addr = 32;
  ASSERT_AND_ASSIGN(auto pool_size_fs, Wrap(other_pool_size, std::make_shared<RecordingFileSystem>("origin")));
  const auto pool_size_proxy = std::dynamic_pointer_cast<FileSystemProxy>(pool_size_fs);
  ASSERT_NE(pool_size_proxy, nullptr);
  const auto pool_size_talon = pool_size_proxy->base_fs();
  EXPECT_FALSE(base_talon->Equals(*pool_size_talon));
  EXPECT_FALSE(pool_size_talon->Equals(*base_talon));

  auto other_threshold = config;
  other_threshold.talon_small_read_threshold = 1;
  ASSERT_AND_ASSIGN(auto threshold_fs, Wrap(other_threshold, std::make_shared<RecordingFileSystem>("origin")));
  EXPECT_TRUE(base->Equals(*threshold_fs));
  EXPECT_TRUE(threshold_fs->Equals(*base));

  auto small_reads = config;
  small_reads.talon_mode = TalonMode::SmallReads;
  ASSERT_AND_ASSIGN(auto small_reads_fs, Wrap(small_reads, std::make_shared<RecordingFileSystem>("origin")));
  EXPECT_FALSE(base->Equals(*small_reads_fs));
  EXPECT_FALSE(small_reads_fs->Equals(*base));

  small_reads.talon_small_read_threshold = 1;
  ASSERT_AND_ASSIGN(auto small_threshold_fs, Wrap(small_reads, std::make_shared<RecordingFileSystem>("origin")));
  EXPECT_FALSE(small_reads_fs->Equals(*small_threshold_fs));
  EXPECT_FALSE(small_threshold_fs->Equals(*small_reads_fs));
  auto open_only = config;
  open_only.talon_open_only = true;
  ASSERT_AND_ASSIGN(auto restricted, Wrap(open_only, std::make_shared<RecordingFileSystem>("origin")));
  EXPECT_FALSE(base->Equals(*restricted));
  EXPECT_FALSE(restricted->Equals(*base));
  ASSERT_AND_ASSIGN(auto same_policy, Wrap(open_only, std::make_shared<RecordingFileSystem>("origin")));
  EXPECT_TRUE(restricted->Equals(*same_policy));
  EXPECT_TRUE(same_policy->Equals(*restricted));
}

TEST_F(TalonFileSystemServiceFreeTest, ForwardsStreamingFileInfoGeneratorWithFullSelector) {
  const auto config = Config();
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));

  arrow::fs::FileSelector selector;
  selector.base_dir = "prefix";
  selector.allow_not_found = true;
  selector.recursive = true;
  selector.max_recursion = 3;
  auto generator = fs->GetFileInfoGenerator(selector);

  EXPECT_EQ(origin->synchronous_listing_calls(), 0);
  EXPECT_EQ(origin->generator_calls(), 1);
  EXPECT_EQ(origin->last_generator_selector().base_dir, "test-bucket/prefix");
  EXPECT_TRUE(origin->last_generator_selector().allow_not_found);
  EXPECT_TRUE(origin->last_generator_selector().recursive);
  EXPECT_EQ(origin->last_generator_selector().max_recursion, 3);

  ASSERT_AND_ASSIGN(auto first, generator().result());
  ASSERT_EQ(first.size(), 1);
  EXPECT_EQ(first[0].path(), "prefix/first");

  ASSERT_AND_ASSIGN(auto second, generator().result());
  ASSERT_EQ(second.size(), 1);
  EXPECT_EQ(second[0].path(), "prefix/second");

  ASSERT_AND_ASSIGN(auto end, generator().result());
  EXPECT_TRUE(end.empty());
}

TEST_F(TalonFileSystemServiceFreeTest, ReadMetadataReusesOriginFileFromCacheMiss) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
  info.set_size(7);
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, 7);
  EXPECT_EQ(origin->input_open_calls, 1);

  ASSERT_AND_ASSIGN(auto metadata, file->ReadMetadata());
  ASSERT_NE(metadata, nullptr);
  ASSERT_AND_ASSIGN(const auto etag, metadata->Get("ETag"));
  ASSERT_AND_ASSIGN(const auto content_length, metadata->Get("Content-Length"));
  ASSERT_AND_ASSIGN(const auto owner, metadata->Get("owner"));
  EXPECT_EQ(etag, "\"origin-etag\"");
  EXPECT_EQ(content_length, "7");
  EXPECT_EQ(owner, "test-owner");
  EXPECT_EQ(origin->last_input_path, "test-bucket/prefix/object");
  ASSERT_AND_ASSIGN(auto repeated, file->ReadMetadata());
  EXPECT_EQ(repeated, metadata);
  ASSERT_AND_ASSIGN(auto async_metadata, file->ReadMetadataAsync().result());
  EXPECT_EQ(async_metadata, metadata);
  EXPECT_EQ(origin->input_open_calls, 1);

  ASSERT_STATUS_OK(file->Close());
  EXPECT_TRUE(origin->input_file->closed());
  EXPECT_TRUE(file->ReadMetadata().status().IsInvalid());
  EXPECT_TRUE(file->ReadMetadataAsync().result().status().IsInvalid());
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, ReadMetadataAsyncForwardsProviderFutureAndContext) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputStream("prefix/object"));
  arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
  origin->input_file->async_result = arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();

  auto future = file->ReadMetadataAsync(arrow::io::IOContext(&pool));
  EXPECT_FALSE(future.is_finished());
  EXPECT_EQ(origin->input_file->async_pool, &pool);
  EXPECT_EQ(origin->last_input_path, "test-bucket/prefix/object");
  origin->input_file->async_result.MarkFinished(origin->input_file->metadata_result);
  ASSERT_AND_ASSIGN(auto metadata, future.result());
  ASSERT_NE(metadata, nullptr);
  ASSERT_AND_ASSIGN(const auto etag, metadata->Get("ETag"));
  EXPECT_EQ(etag, "\"origin-etag\"");
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, ReadMetadataPreservesOriginErrorsAndNullMetadata) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  ASSERT_AND_ASSIGN(auto first, fs->OpenInputFile("prefix/object"));
  ASSERT_STATUS_OK(first->Close());
  origin->input_file = std::make_shared<MetadataInputFile>();
  const auto error =
      MakeExtendError(ExtendStatusCode::AwsErrorAccessDenied, "origin metadata denied", "provider detail");
  origin->input_open_status = error;
  EXPECT_EQ(fs->OpenInputFile("prefix/object").status(), error);

  origin->input_open_status = arrow::Status::OK();
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  origin->input_file->metadata_result = error;
  EXPECT_EQ(file->ReadMetadata().status(), error);
  EXPECT_EQ(file->ReadMetadataAsync().result().status(), error);

  origin->input_file->metadata_result = std::shared_ptr<const arrow::KeyValueMetadata>{};
  ASSERT_AND_ASSIGN(auto metadata, file->ReadMetadata());
  EXPECT_EQ(metadata, nullptr);
  ASSERT_AND_ASSIGN(auto async_metadata, file->ReadMetadataAsync().result());
  EXPECT_EQ(async_metadata, nullptr);
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, AllocatingReadsClampKnownSizeBeforeAllocation) {
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    RejectingMemoryPool pool;
    const arrow::io::IOContext io_context(&pool);
    auto origin = std::make_shared<RecordingFileSystem>("origin", io_context);
    origin->input_file = std::make_shared<MetadataInputFile>(8192);
    ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
    arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
    info.set_size(8192);
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));

    const auto result =
        async ? file->ReadAsync(io_context, 4096, 64 * 1024 * 1024).result() : file->ReadAt(4096, 64 * 1024 * 1024);
    EXPECT_TRUE(result.status().IsOutOfMemory()) << result.status();
    EXPECT_EQ(pool.last_requested_size, 4096);
    ASSERT_STATUS_OK(file->Close());
  }
}

TEST_F(TalonFileSystemServiceFreeTest, AllocatingReadsAtKnownEofDoNotAllocatePayload) {
  for (const bool async : {false, true}) {
    for (const int64_t size : {0, 8192}) {
      SCOPED_TRACE(::testing::Message() << "async=" << async << ", size=" << size);
      arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
      const arrow::io::IOContext io_context(&pool);
      auto origin = std::make_shared<RecordingFileSystem>("origin", io_context);
      origin->input_file = std::make_shared<MetadataInputFile>(size);
      ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
      arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
      info.set_size(size);
      ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));

      ASSERT_AND_ASSIGN(auto buffer, async ? file->ReadAsync(io_context, size, 64 * 1024 * 1024).result()
                                           : file->ReadAt(size, 64 * 1024 * 1024));
      EXPECT_EQ(buffer->size(), 0);
      EXPECT_EQ(pool.max_memory(), 0);
      ASSERT_STATUS_OK(file->Close());
    }
  }
}

TEST_F(TalonFileSystemServiceFreeTest, AllocatingReadsValidateBeforeAllocation) {
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    RejectingMemoryPool pool;
    const arrow::io::IOContext io_context(&pool);
    auto origin = std::make_shared<RecordingFileSystem>("origin", io_context);
    origin->input_file = std::make_shared<MetadataInputFile>(8192);
    ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
    arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
    info.set_size(8192);
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));

    const std::vector<std::tuple<int64_t, int64_t, arrow::StatusCode>> cases{
        {-1, 64 * 1024 * 1024, arrow::StatusCode::Invalid},
        {0, -1, arrow::StatusCode::Invalid},
        {8193, 64 * 1024 * 1024, arrow::StatusCode::IOError}};
    for (const auto& [position, nbytes, expected_code] : cases) {
      const auto result =
          async ? file->ReadAsync(io_context, position, nbytes).result() : file->ReadAt(position, nbytes);
      EXPECT_EQ(result.status().code(), expected_code);
    }
    ASSERT_STATUS_OK(file->Close());
    const auto closed =
        async ? file->ReadAsync(io_context, 0, 64 * 1024 * 1024).result() : file->ReadAt(0, 64 * 1024 * 1024);
    EXPECT_TRUE(closed.status().IsInvalid());
    EXPECT_EQ(pool.last_requested_size, -1);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, OpenWithoutKnownSizeResolvesBeforeAllocatingReads) {
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    RejectingMemoryPool pool;
    const arrow::io::IOContext io_context(&pool);
    auto origin = std::make_shared<RecordingFileSystem>("origin", io_context);
    origin->input_file = std::make_shared<MetadataInputFile>(8192);
    ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));

    const auto result =
        async ? file->ReadAsync(io_context, 4096, 64 * 1024 * 1024).result() : file->ReadAt(4096, 64 * 1024 * 1024);
    EXPECT_TRUE(result.status().IsOutOfMemory()) << result.status();
    EXPECT_EQ(pool.last_requested_size, 4096);
    EXPECT_EQ(origin->input_open_calls, 1);
    ASSERT_STATUS_OK(file->Close());
  }
}

TEST_F(TalonFileSystemServiceFreeTest, OriginMetadataResolvesSizeWhenTalonUnavailable) {
  auto config = Config();
  // Size and ETag now come from origin metadata, without a Talon stat RPC.
  config.talon_coordinator = "127.0.0.1:0";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, 7);
  EXPECT_EQ(origin->last_input_path, "test-bucket/prefix/object");
}

TEST_F(TalonFileSystemServiceFreeTest, TalonFallbackReusesOriginFileWithMetadata) {
  for (const bool metadata_first : {false, true}) {
    SCOPED_TRACE(metadata_first);
    auto config = Config();
    config.talon_coordinator = "127.0.0.1:0";
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    if (metadata_first) {
      ASSERT_AND_ASSIGN(auto metadata, file->ReadMetadata());
      ASSERT_NE(metadata, nullptr);
    }
    ASSERT_AND_ASSIGN(const auto size, file->GetSize());
    EXPECT_EQ(size, 7);
    for (int i = 0; i < 3; ++i) {
      ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(1, 3));
      EXPECT_EQ(buffer->ToString(), "ayl");
    }
    ASSERT_AND_ASSIGN(auto metadata, file->ReadMetadata());
    ASSERT_NE(metadata, nullptr);
    EXPECT_EQ(origin->input_open_calls, 1);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, TalonOpenFailureDoesNotFallBack) {
  auto config = Config();
  // A local provider-mapping error must not be hidden by a usable origin.
  config.cloud_provider = "unsupported-by-talon";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
  info.set_size(7);
  for (const bool known_size : {false, true}) {
    SCOPED_TRACE(known_size);
    origin->input_file = std::make_shared<MetadataInputFile>();
    const auto opens_before = origin->input_open_calls;
    const auto result = known_size ? fs->OpenInputFile(info) : fs->OpenInputFile("prefix/object");
    // A known size initializes the Talon reader immediately; unknown sizes
    // still defer initialization until the first metadata-dependent request.
    EXPECT_EQ(result.ok(), !known_size);
    const auto status = result.ok() ? result.ValueOrDie()->GetSize().status() : result.status();
    ASSERT_FALSE(status.ok());
    EXPECT_NE(status.message().find("Talon does not support cloud provider"), std::string::npos);
    EXPECT_EQ(origin->input_open_calls, opens_before + 1);
    if (result.ok()) {
      EXPECT_FALSE(result.ValueOrDie()->ReadAsync(0, 1).result().ok());
    }
  }
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetFailedCount(), 0);
}

TEST_F(TalonFileSystemServiceFreeTest, ControlTalonPreservesUnrestrictedRoutingAndAsyncCapability) {
  for (const auto mode : {TalonMode::Full, TalonMode::SmallReads}) {
    auto config = Config();
    config.talon_mode = mode;
    config.talon_coordinator = "127.0.0.1:0";
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    // Talon remains native-async even though this origin only supports blocking IO.
    EXPECT_TRUE(talon::internal::ControlTalonForFile(file.get(), false));
    ASSERT_AND_ASSIGN(auto first, file->ReadAt(0, 1));
    EXPECT_TRUE(talon::internal::ControlTalonForFile(file.get(), false));
    ASSERT_AND_ASSIGN(auto second, file->ReadAsync(1, 1).result());
    EXPECT_EQ(first->ToString(), "p");
    EXPECT_EQ(second->ToString(), "a");
    ASSERT_AND_ASSIGN(auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metrics->GetReadCount(), 2);
    EXPECT_EQ(origin->input_open_calls, 1);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, ControlTalonForFileKeepsOriginHandleAndOtherFilesEnabled) {
  for (const auto mode : {TalonMode::Full, TalonMode::SmallReads}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto config = Config();
    config.talon_open_only = true;
    config.talon_mode = mode;
    config.talon_coordinator = "127.0.0.1:0";
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    ASSERT_AND_ASSIGN(auto initial, file->ReadAt(0, 1));
    ASSERT_AND_ASSIGN(auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metrics->GetReadCount(), 1);
    EXPECT_FALSE(talon::internal::ControlTalonForFile(file.get(), false));
    EXPECT_FALSE(talon::internal::ControlTalonForFile(file.get(), false));
    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);
    uint8_t out[3];
    ASSERT_AND_ASSIGN(auto count, file->ReadAt(1, 3, out));
    EXPECT_EQ(count, 3);
    ASSERT_AND_ASSIGN(auto bytes, file->ReadAt(1, 3));
    EXPECT_EQ(bytes->ToString(), "ayl");
    ASSERT_AND_ASSIGN(auto async_bytes, file->ReadAsync(1, 3).result());
    EXPECT_EQ(async_bytes->ToString(), "ayl");
    ASSERT_AND_ASSIGN(auto async_count, async_file->ReadAtAsyncInto(1, 3, out).result());
    EXPECT_EQ(async_count, 3);
    ASSERT_STATUS_OK(file->Seek(1));
    ASSERT_AND_ASSIGN(auto sequential, file->Read(3));
    EXPECT_EQ(sequential->ToString(), "ayl");
    ASSERT_AND_ASSIGN(auto size, async_file->GetSizeAsync().result());
    EXPECT_EQ(size, 7);
    EXPECT_EQ(metrics->GetReadCount(), 1);
    EXPECT_EQ(origin->input_open_calls, 1);

    origin->input_file->read_status = arrow::Status::IOError("origin read rejected");
    const auto error = file->ReadAt(0, 1).status();
    EXPECT_TRUE(error.IsIOError());
    EXPECT_EQ(error.message(), "origin read rejected");
    EXPECT_EQ(metrics->GetReadCount(), 1);
    origin->input_file = std::make_shared<MetadataInputFile>();
    ASSERT_AND_ASSIGN(auto other, fs->OpenInputFile("prefix/other"));
    ASSERT_AND_ASSIGN(auto other_bytes, other->ReadAt(0, 1));
    EXPECT_EQ(metrics->GetReadCount(), 2);
    ASSERT_STATUS_OK(file->Close());
    EXPECT_TRUE(file->GetSize().status().IsInvalid());
    EXPECT_TRUE(file->ReadAt(0, 1).status().IsInvalid());
  }
}

TEST_F(TalonFileSystemServiceFreeTest, ControlTalonPreservesSizeAndNativeAsyncOrigin) {
  auto config = Config();
  config.talon_open_only = true;
  config.talon_coordinator = "127.0.0.1:0";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto origin_file = std::make_shared<AsyncOriginInputFile>();
  origin->fallback_file = origin_file;
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  // Size keeps its existing origin-metadata path; only content reads are disabled.
  EXPECT_TRUE(talon::internal::ControlTalonForFile(file.get(), false));
  ASSERT_AND_ASSIGN(auto size, file->GetSize());
  EXPECT_EQ(size, 7);
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  uint8_t out[3];
  auto pending = async_file->ReadAtAsyncInto(1, 3, out);
  EXPECT_TRUE(origin_file->started.Wait(5.0));
  EXPECT_FALSE(pending.is_finished());
  origin_file->completion.MarkFinished(3);
  ASSERT_AND_ASSIGN(auto count, pending.result());
  EXPECT_EQ(count, 3);
  EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 3), "ayl");
  EXPECT_TRUE(talon::internal::ControlTalonForFile(origin_file.get(), false));
  EXPECT_EQ(origin->input_open_calls, 1);
  ASSERT_AND_ASSIGN(auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetReadCount(), 0);
}

TEST_F(TalonFileSystemServiceFreeTest, FfiControlTalonKeepsLegacyOriginAsync) {
  const bool sole_worker = std::getenv("STORAGE_TEST_TALON_SINGLE_WORKER") != nullptr;
  if (sole_worker)
    ASSERT_EQ(ConfigureRustRuntime(1, 1), std::nullopt);
  auto config = Config();
  config.talon_open_only = true;
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
  ASSERT_AND_ASSIGN(auto seed,
                    client->OpenObject("aws", "test-bucket", "prefix/object", talon::TalonObjectStat{7, "etag"}));

  auto dispatch = [](auto task) {
    using Task = decltype(task);
    talon_dispatch(
        [](void* context) {
          std::unique_ptr<Task> owned(static_cast<Task*>(context));
          (*owned)();
        },
        new Task(std::move(task)));
  };
  for (const bool fails : {false, true}) {
    SCOPED_TRACE(fails);
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    auto raw = std::make_shared<LegacyAsyncOriginInputFile>();
    origin->fallback_file = raw;
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto underlying, fs->OpenInputFile("prefix/object"));
    auto wrapper = std::make_shared<RandomAccessFileWrapper>(tracing::WrapFile(std::move(underlying), "talon"));
    const auto handle = reinterpret_cast<FileSystemReaderHandle>(wrapper.get());
    ASSERT_TRUE(loon_filesystem_reader_control_talon(handle, false));
    bool supports_async = false;
    auto capability = loon_filesystem_reader_supports_async(handle, &supports_async);
    EXPECT_EQ(capability.err_code, LOON_SUCCESS);
    loon_ffi_free_result(&capability);
    EXPECT_TRUE(supports_async);

    struct ReadCompletion {
      std::array<uint8_t, 3> out{};
      std::atomic<int> calls{0};
      std::string message;
      arrow::Future<std::pair<int, uint64_t>> result = arrow::Future<std::pair<int, uint64_t>>::Make();
    };
    auto read = std::make_shared<ReadCompletion>();
    auto callback = [](void* data, LoonFFIResult result, uint64_t bytes) {
      auto& read = *static_cast<ReadCompletion*>(data);
      if (read.calls.fetch_add(1) == 0) {
        if (result.message)
          read.message = result.message;
        read.result.MarkFinished(std::make_pair(result.err_code, bytes));
      }
      loon_ffi_free_result(&result);
    };
    auto returned = arrow::Future<>::Make();
    auto submit = [wrapper, read, returned, callback]() mutable {
      auto result = loon_filesystem_reader_readat_async(reinterpret_cast<FileSystemReaderHandle>(wrapper.get()), 1,
                                                        read->out.size(), read->out.data(), true, callback, read.get());
      EXPECT_EQ(result.err_code, LOON_SUCCESS);
      loon_ffi_free_result(&result);
      returned.MarkFinished();
    };
    auto waited = arrow::Future<bool>::Make();
    if (fails) {
      dispatch([submit = std::move(submit), read, waited]() mutable {
        submit();
        waited.MarkFinished(read->result.Wait(5));
      });
    } else {
      auto seed_read = arrow::Future<int64_t>::Make();
      seed_read.AddCallback([submit = std::move(submit)](const arrow::Result<int64_t>&) mutable { submit(); });
      seed.SubmitRead(0, 0, nullptr, false, std::move(seed_read));
    }
    ASSERT_TRUE(returned.Wait(5));
    EXPECT_TRUE(raw->started.is_finished());
    EXPECT_FALSE(read->result.is_finished());
    EXPECT_TRUE(seed.ReadAtAsync(0, 0, nullptr).Wait(5));

    if (fails) {
      // The origin can finish here while the caller owns the only blocking slot.
      raw->completion.MarkFinished(arrow::Status::IOError("pending legacy origin error"));
      ASSERT_TRUE(waited.Wait(6));
      EXPECT_TRUE(waited.result().ValueOrDie());
      ASSERT_TRUE(read->result.is_finished());
      EXPECT_EQ(read->result.result().ValueOrDie(), std::make_pair(static_cast<int>(LOON_ARROW_ERROR), uint64_t{0}));
      EXPECT_NE(read->message.find("pending legacy origin error"), std::string::npos);
    } else {
      // Here the pending origin itself needs the only blocking slot.
      auto finished = arrow::Future<>::Make();
      dispatch([raw, read, finished]() mutable {
        (void)read;  // Keep the FFI context alive through completion.
        raw->completion.MarkFinished(3);
        finished.MarkFinished();
      });
      ASSERT_TRUE(finished.Wait(5));
      ASSERT_TRUE(read->result.is_finished());
      EXPECT_EQ(read->result.result().ValueOrDie(), std::make_pair(static_cast<int>(LOON_SUCCESS), uint64_t{3}));
      EXPECT_EQ(std::string(read->out.begin(), read->out.end()), "ayl");
    }
    EXPECT_EQ(read->calls.load(), 1);
    EXPECT_EQ(raw->reads.load(), 1);
    EXPECT_EQ(raw->blocking_reads.load(), 0);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, TalonReadFailureFallsBackForEveryReadApi) {
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:0";
  for (const bool known_size : {false, true}) {
    SCOPED_TRACE(known_size);
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
    if (known_size) {
      info.set_size(7);
    }
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
    ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(1, 3));
    EXPECT_EQ(buffer->ToString(), "ayl");
    ASSERT_AND_ASSIGN(auto async_buffer, file->ReadAsync(4, 8).result());
    EXPECT_EQ(async_buffer->ToString(), "oad");

    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);
    uint8_t out[4] = {'x', 'x', 'x', 'x'};
    ASSERT_AND_ASSIGN(const auto bytes_read, async_file->ReadAtAsyncInto(2, 4, out).result());
    EXPECT_EQ(bytes_read, 4);
    EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 4), "yloa");

    ASSERT_STATUS_OK(file->Seek(3));
    ASSERT_AND_ASSIGN(const auto sequential_bytes, file->Read(4, out));
    EXPECT_EQ(sequential_bytes, 4);
    EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 4), "load");
    ASSERT_AND_ASSIGN(const auto position, file->Tell());
    EXPECT_EQ(position, 7);
    EXPECT_EQ(origin->last_input_path, "test-bucket/prefix/object");
    ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metrics->GetReadCount(), 4);
    EXPECT_EQ(metrics->GetReadBytes(), 0);
    EXPECT_EQ(metrics->GetFailedCount(), 4);
    ASSERT_AND_ASSIGN(const auto origin_metrics, FindMetricsSource(fs, kOriginMetricsSource));
    EXPECT_EQ(origin_metrics, origin->metrics);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, MetricsAreSharedByReadersAndIsolatedByFilesystem) {
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:0";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto other_fs, Wrap(config, std::make_shared<RecordingFileSystem>("other")));
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_AND_ASSIGN(const auto other_metrics, FindMetricsSource(other_fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  ASSERT_NE(other_metrics, nullptr);
  EXPECT_NE(metrics, other_metrics);
  std::vector<std::shared_ptr<arrow::io::RandomAccessFile>> files;
  for (int i = 0; i < 2; ++i) {
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    files.push_back(std::move(file));
  }
  // The recording origin shares its input file; keep both wrappers open until all reads finish.
  for (const auto& file : files) {
    const std::vector<arrow::io::ReadRange> ranges = {{0, 2}, {2, 0}, {5, 8}};
    auto futures = file->ReadManyAsync({}, ranges);
    ASSERT_EQ(futures.size(), ranges.size());
    for (auto& future : futures) {
      ASSERT_STATUS_OK(future.result().status());
    }
  }
  EXPECT_EQ(metrics->GetReadCount(), 4);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetFailedCount(), 4);
  EXPECT_EQ(other_metrics->GetReadCount(), 0);
  EXPECT_EQ(other_metrics->GetFailedCount(), 0);
}

TEST_F(TalonFileSystemServiceFreeTest, MetricsSourcesFfiSeparatesOriginAndTalon) {
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:0";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(0, 3));
  // Distinct values verify that each source keeps its own snapshot.
  origin->metrics->IncrementReadBytes(17);
  FileSystemWrapper wrapper(fs);
  const auto handle = reinterpret_cast<FileSystemHandle>(&wrapper);
  LoonFilesystemMetricsSources sources = {};
  auto result = loon_filesystem_get_metrics_sources(handle, &sources);
  ASSERT_TRUE(loon_ffi_is_success(&result)) << loon_ffi_get_errmsg(&result);
  loon_ffi_free_result(&result);
  ASSERT_EQ(sources.count, 2);
  bool found_origin = false;
  bool found_talon = false;
  for (uint32_t i = 0; i < sources.count; ++i) {
    const auto& entry = sources.entries[i];
    EXPECT_EQ(entry.display_key, nullptr);
    if (std::strcmp(entry.source, kOriginMetricsSource) == 0) {
      found_origin = true;
      EXPECT_EQ(entry.metrics.read_count, 0);
      EXPECT_EQ(entry.metrics.read_bytes, 17);
    } else if (std::strcmp(entry.source, kTalonMetricsSource) == 0) {
      found_talon = true;
      EXPECT_EQ(entry.metrics.read_count, 1);
      EXPECT_EQ(entry.metrics.read_bytes, 0);
      EXPECT_EQ(entry.metrics.failed_count, 1);
    } else {
      ADD_FAILURE() << "Unexpected source: " << entry.source;
    }
  }
  EXPECT_TRUE(found_origin);
  EXPECT_TRUE(found_talon);
  loon_filesystem_free_metrics_sources(&sources);
}

TEST_F(TalonFileSystemServiceFreeTest, MetricsSourcesFfiListsAllSourcesAcrossCachedFilesystems) {
  auto& cache = FilesystemCache::getInstance();
  cache.clean();
  // Also clear the global cache when a fatal assertion exits this test early.
  const std::shared_ptr<FilesystemCache> cleanup(&cache, [](FilesystemCache* value) { value->clean(); });
  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_STORAGE_TYPE, "remote"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_CLOUD_PROVIDER, kCloudProviderAWS), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_ADDRESS, "127.0.0.1:9000"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_BUCKET_NAME, "metrics-test-bucket"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_ACCESS_KEY_ID, "test-access-key"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_ACCESS_KEY_VALUE, "test-secret-key"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_REGION, "us-east-1"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_USE_SSL, "false"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_USE_IAM, "false"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_MODE, "0"), std::nullopt);
  ASSERT_AND_ASSIGN(auto origin_fs, cache.get(std::make_shared<const api::Properties>(properties)));
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_MODE, "1"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_COORDINATOR, "127.0.0.1:0"), std::nullopt);
  ASSERT_AND_ASSIGN(auto talon_fs, cache.get(std::make_shared<const api::Properties>(properties)));
  ASSERT_NE(origin_fs, talon_fs);
  ASSERT_EQ(cache.size(), 2);

  // Distinct values verify the flattened list preserves both grouping and snapshots.
  std::map<std::pair<std::string, std::string>, int64_t> expected;
  int64_t bytes = 1;
  for (const auto& [display_key, fs] : cache.list()) {
    const auto observable = std::dynamic_pointer_cast<Observable>(fs);
    ASSERT_NE(observable, nullptr);
    ASSERT_AND_ASSIGN(const auto sources, observable->GetMetricsSources());
    ASSERT_EQ(sources.size(), fs == talon_fs ? 2 : 1);
    for (const auto& [source, metrics] : sources) {
      ASSERT_NE(metrics, nullptr);
      metrics->IncrementReadBytes(bytes);
      EXPECT_TRUE(expected.emplace(std::make_pair(display_key, source), bytes).second);
      ++bytes;
    }
  }
  ASSERT_EQ(expected.size(), 3);
  LoonFilesystemMetricsSources sources = {};
  auto result = loon_filesystem_list_metrics_sources(&sources);
  const bool success = loon_ffi_is_success(&result);
  const std::string error = success ? "" : loon_ffi_get_errmsg(&result);
  loon_ffi_free_result(&result);
  ASSERT_TRUE(success) << error;
  // Snapshots and names must remain valid after the cache releases its references.
  cache.clean();
  EXPECT_EQ(sources.count, 3);
  for (uint32_t i = 0; i < sources.count; ++i) {
    const auto& entry = sources.entries[i];
    EXPECT_NE(entry.display_key, nullptr);
    EXPECT_NE(entry.source, nullptr);
    if (entry.display_key == nullptr || entry.source == nullptr) {
      continue;
    }
    const auto found = expected.find({entry.display_key, entry.source});
    EXPECT_NE(found, expected.end());
    if (found != expected.end()) {
      EXPECT_EQ(entry.metrics.read_bytes, found->second);
      expected.erase(found);
    }
  }
  EXPECT_TRUE(expected.empty());
  loon_filesystem_free_metrics_sources(&sources);
}

TEST_F(TalonFileSystemServiceFreeTest, TalonFallbackPreservesOriginErrorDetails) {
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:0";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  const auto error = MakeExtendError(ExtendStatusCode::AwsErrorAccessDenied, "origin denied", "provider detail");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, 7);
  origin->input_file->read_status = error;
  uint8_t out = 0;
  for (const auto& status : {file->ReadAt(0, 1, &out).status(), file->ReadAsync(0, 1).result().status()}) {
    ASSERT_FALSE(status.ok());
    EXPECT_EQ(status.code(), error.code());
    EXPECT_EQ(status.detail(), error.detail());
    EXPECT_NE(status.message().find("Talon"), std::string::npos);
    EXPECT_NE(status.message().find("origin denied"), std::string::npos);
  }
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetReadCount(), 2);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetFailedCount(), 2);
}

TEST_F(TalonFileSystemServiceFreeTest, TalonFallbackUsesNativeAsyncOrigin) {
  for (const bool allocating : {false, true}) {
    SCOPED_TRACE(allocating);
    auto config = Config();
    config.talon_coordinator = "127.0.0.1:0";
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    auto origin_file = std::make_shared<AsyncOriginInputFile>();
    origin->fallback_file = origin_file;
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);
    uint8_t out[3] = {};
    auto future = allocating ? file->ReadAsync(1, 3).Then([](const std::shared_ptr<arrow::Buffer>& buffer) {
      EXPECT_EQ(buffer->ToString(), "ayl");
      return buffer->size();
    })
                             : async_file->ReadAtAsyncInto(1, 3, out);
    EXPECT_TRUE(origin_file->started.Wait(5.0));
    EXPECT_FALSE(future.is_finished());
    origin_file->completion.MarkFinished(3);
    ASSERT_AND_ASSIGN(const auto result, future.result());
    EXPECT_EQ(result, 3);
    if (!allocating) {
      EXPECT_EQ(std::string(reinterpret_cast<char*>(out), 3), "ayl");
    }
    ASSERT_STATUS_OK(file->Close());
    EXPECT_TRUE(origin_file->closed());
  }
}

TEST_F(TalonFileSystemServiceFreeTest, ConcurrentTalonFallbackReadsReuseOriginFile) {
  auto config = Config();
  config.talon_coordinator = "127.0.0.1:0";
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  ASSERT_AND_ASSIGN(auto metadata, file->ReadMetadata());
  ASSERT_NE(metadata, nullptr);
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  std::vector<std::vector<uint8_t>> outputs(8, std::vector<uint8_t>(3));
  std::vector<arrow::Future<int64_t>> futures;
  for (auto& out : outputs) {
    futures.push_back(async_file->ReadAtAsyncInto(2, 3, out.data()));
  }
  for (const auto& future : futures) {
    future.Wait();
  }
  for (size_t i = 0; i < futures.size(); ++i) {
    ASSERT_AND_ASSIGN(const auto bytes_read, futures[i].result());
    EXPECT_EQ(bytes_read, 3);
    EXPECT_EQ(std::string(outputs[i].begin(), outputs[i].end()), "ylo");
  }
  EXPECT_EQ(origin->input_open_calls, 1);
  ASSERT_STATUS_OK(file->Close());
  EXPECT_TRUE(origin->input_file->closed());
}

TEST_F(TalonFileSystemServiceFreeTest, TalonFallbackPreservesAsyncOriginErrors) {
  for (const bool allocating : {false, true}) {
    SCOPED_TRACE(allocating);
    auto config = Config();
    config.talon_coordinator = "127.0.0.1:0";
    auto origin = std::make_shared<RecordingFileSystem>("origin");
    auto origin_file = std::make_shared<AsyncOriginInputFile>();
    origin->fallback_file = origin_file;
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);
    uint8_t out = 0;
    auto future =
        allocating
            ? file->ReadAsync(0, 1).Then([](const std::shared_ptr<arrow::Buffer>& buffer) { return buffer->size(); })
            : async_file->ReadAtAsyncInto(0, 1, &out);
    EXPECT_TRUE(origin_file->started.Wait(5.0));
    const auto error = MakeExtendError(ExtendStatusCode::StorageTransientNetwork, "origin I/O failed", "detail");
    origin_file->completion.MarkFinished(arrow::Result<int64_t>(error));
    const auto& result = future.result();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), error.code());
    EXPECT_EQ(result.status().detail(), error.detail());
    EXPECT_NE(result.status().message().find("Talon"), std::string::npos);
    EXPECT_NE(result.status().message().find("origin I/O failed"), std::string::npos);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, InvalidReadsAndKnownEofDoNotFallBack) {
  auto origin = std::make_shared<RecordingFileSystem>("origin");
  ASSERT_AND_ASSIGN(auto fs, Wrap(Config(), origin));
  arrow::fs::FileInfo info("prefix/object", arrow::fs::FileType::File);
  info.set_size(7);
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);
  uint8_t out = 0;
  EXPECT_TRUE(async_file->ReadAtAsyncInto(-1, 1, &out).status().IsInvalid());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(0, -1, &out).status().IsInvalid());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(0, 1, nullptr).status().IsInvalid());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(8, 1, &out).status().IsIOError());
  ASSERT_AND_ASSIGN(const auto bytes_read, async_file->ReadAtAsyncInto(7, 1, &out).result());
  EXPECT_EQ(bytes_read, 0);
  ASSERT_STATUS_OK(file->Close());
  EXPECT_TRUE(async_file->ReadAtAsyncInto(0, 1, &out).status().IsInvalid());
  EXPECT_EQ(origin->input_open_calls, 1);
  EXPECT_EQ(origin->input_file->read_calls.load(), 0);
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetFailedCount(), 0);
}

TEST_F(TalonIntegrationTest, WriteOriginReadThroughTalon) {
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(0, static_cast<int64_t>(expected_.size())));
  ASSERT_EQ(buffer->size(), static_cast<int64_t>(expected_.size()));
  EXPECT_EQ(std::memcmp(buffer->data(), expected_.data(), expected_.size()), 0);
}

TEST_F(TalonIntegrationTest, FallsBackToConfiguredOriginWhenTalonUnavailable) {
  // Run with S3/MinIO or Azure/Azurite through TEST_ENV_CLOUD_PROVIDER.
  // This test requires only the origin service: Talon must fail deterministically.
  // Set TEST_ENV_TALON_ENABLED=true and TEST_ENV_TALON_COORDINATOR=127.0.0.1:0.
  // The AWS configuration exercises both the SDK and CRT origin read paths.
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties_)));
  const auto crt_modes =
      config.cloud_provider == kCloudProviderAWS ? std::vector<bool>{false, true} : std::vector<bool>{false};
  for (const bool use_crt : crt_modes) {
    SCOPED_TRACE(::testing::Message() << "provider=" << config.cloud_provider << ", CRT=" << use_crt);
    auto properties = properties_;
    ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_TALON_COORDINATOR, "127.0.0.1:0"), std::nullopt);
    ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_S3_USE_CRT, use_crt ? "true" : "false"), std::nullopt);
    ASSERT_AND_ASSIGN(auto fs, GetFileSystem(std::make_shared<const api::Properties>(properties)));
    ASSERT_AND_ASSIGN(const auto talon_metrics, FindMetricsSource(fs, kTalonMetricsSource));
    ASSERT_AND_ASSIGN(const auto origin_metrics, FindMetricsSource(fs, kOriginMetricsSource));
    ASSERT_NE(talon_metrics, nullptr);
    ASSERT_NE(origin_metrics, nullptr);
    const auto talon_before = talon_metrics->GetSnapshot();
    const auto origin_before = origin_metrics->GetSnapshot();
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(path_));
    auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    ASSERT_NE(async_file, nullptr);

    ASSERT_AND_ASSIGN(const auto size, async_file->GetSizeAsync().result());
    EXPECT_EQ(size, static_cast<int64_t>(expected_.size()));
    constexpr int64_t kOffset = 1024;
    constexpr int64_t kLength = 4096;
    ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(kOffset, kLength));
    ASSERT_EQ(buffer->size(), kLength);
    EXPECT_EQ(std::memcmp(buffer->data(), expected_.data() + kOffset, kLength), 0);

    std::vector<uint8_t> out(kLength);
    ASSERT_AND_ASSIGN(const auto bytes_read, async_file->ReadAtAsyncInto(kOffset, kLength, out.data()).result());
    EXPECT_EQ(bytes_read, kLength);
    EXPECT_TRUE(std::equal(out.begin(), out.end(), expected_.begin() + kOffset));

    ASSERT_AND_ASSIGN(auto tail, file->ReadAsync(size - 5, 16).result());
    ASSERT_EQ(tail->size(), 5);
    EXPECT_EQ(std::memcmp(tail->data(), expected_.data() + expected_.size() - 5, 5), 0);
    ASSERT_AND_ASSIGN(auto metadata, file->ReadMetadata());
    ASSERT_NE(metadata, nullptr);
    ASSERT_STATUS_OK(file->Close());
    EXPECT_EQ(talon_metrics->GetReadCount() - talon_before.read_count, 3);
    EXPECT_EQ(talon_metrics->GetFailedCount() - talon_before.failed_count, 3);
    EXPECT_EQ(talon_metrics->GetReadBytes() - talon_before.read_bytes, 0);
    EXPECT_EQ(origin_metrics->GetReadBytes() - origin_before.read_bytes, 2 * kLength + 5);
  }
}

TEST_P(TalonCloudMetadataTest, ReadsETagAndReusesMetadataWithoutOriginRequests) {
  const std::string content = "Talon ETag and size cache validation";
  ASSERT_AND_ASSIGN(auto output, origin_fs_->OpenOutputStream(path_));
  const auto write_status = output->Write(content);
  ASSERT_STATUS_OK(write_status);
  const auto close_status = output->Close();
  ASSERT_STATUS_OK(close_status);

  ASSERT_AND_ASSIGN(auto origin_file, origin_fs_->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(const auto metadata, origin_file->ReadMetadata());
  ASSERT_NE(metadata, nullptr);
  ASSERT_AND_ASSIGN(const auto etag, metadata->Get("ETag"));
  ASSERT_FALSE(etag.empty());
  RecordProperty("etag", etag);
  ASSERT_AND_ASSIGN(const auto size, origin_file->GetSize());
  ASSERT_EQ(size, content.size());
  ASSERT_AND_ASSIGN(const auto data, origin_file->ReadAt(0, size));
  ASSERT_EQ(data->ToString(), content);

  auto talon_config = config_;
  talon_config.talon_mode = TalonMode::Full;
  // Opening a versioned reader must not require a coordinator RPC.
  talon_config.talon_coordinator = "127.0.0.1:1";
  ASSERT_AND_ASSIGN(auto talon_fs, CreateArrowFileSystem(talon_config));
  arrow::fs::FileInfo info(path_, arrow::fs::FileType::File);
  ASSERT_AND_ASSIGN(auto talon_file, talon_fs->OpenInputFile(info));
  ASSERT_AND_ASSIGN(const auto talon_size, talon_file->GetSize());
  EXPECT_EQ(talon_size, size);
  ASSERT_AND_ASSIGN(const auto talon_metadata, talon_file->ReadMetadata());
  ASSERT_AND_ASSIGN(const auto talon_etag, talon_metadata->Get("ETag"));
  EXPECT_EQ(talon_etag, etag);

  // Once the test object is gone, another HEAD would fail. Success below
  // therefore proves both the provider file cache and the filesystem cache.
  ASSERT_STATUS_OK(origin_fs_->DeleteFile(path_));
  ASSERT_AND_ASSIGN(auto uncached_file, origin_fs_->OpenInputFile(path_));
  ASSERT_FALSE(uncached_file->ReadMetadata().ok());
  ASSERT_STATUS_OK(uncached_file->Close());
  ASSERT_AND_ASSIGN(const auto cached_size, origin_file->GetSize());
  EXPECT_EQ(cached_size, size);
  ASSERT_AND_ASSIGN(const auto cached_metadata, origin_file->ReadMetadata());
  EXPECT_EQ(cached_metadata, metadata);
  ASSERT_STATUS_OK(origin_file->Close());
  ASSERT_STATUS_OK(talon_file->Close());

  ASSERT_AND_ASSIGN(auto reopened, talon_fs->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(const auto reopened_size, reopened->GetSize());
  EXPECT_EQ(reopened_size, size);
  ASSERT_STATUS_OK(reopened->Close());
  RecordProperty("deleted_object_cache_checks", "passed");
}

INSTANTIATE_TEST_SUITE_P(CloudReaders, TalonCloudMetadataTest, ::testing::Bool());

TEST_F(TalonIntegrationTest, EvictionReadsReplacementAtSamePath) {
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(auto warmed, file->ReadAt(0, static_cast<int64_t>(expected_.size())));
  ASSERT_EQ(warmed->size(), expected_.size());
  ASSERT_EQ(std::memcmp(warmed->data(), expected_.data(), expected_.size()), 0);
  ASSERT_STATUS_OK(file->Close());

  // Model final collection release, followed by replacing the external object.
  // Keep the size unchanged: a size-only check must not hide a stale ETag.
  auto& cache = FilesystemCache::getInstance();
  ASSERT_STATUS_OK(cache.evict(std::make_shared<const api::Properties>(properties_)));
  auto replacement = expected_;
  for (auto& byte : replacement) {
    byte ^= 0xff;
  }
  ASSERT_AND_ASSIGN(auto output, fs_->OpenOutputStream(path_));
  ASSERT_STATUS_OK(output->Write(replacement.data(), static_cast<int64_t>(replacement.size())));
  ASSERT_STATUS_OK(output->Close());

  // The retained old filesystem still reads the warmed old-version blocks.
  // This also proves the test is exercising Talon, not just origin fallback.
  ASSERT_AND_ASSIGN(auto stale_reader, fs_->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(auto stale, stale_reader->ReadAt(0, static_cast<int64_t>(expected_.size())));
  ASSERT_EQ(stale->size(), expected_.size());
  ASSERT_EQ(std::memcmp(stale->data(), expected_.data(), expected_.size()), 0);
  ASSERT_STATUS_OK(stale_reader->Close());

  ASSERT_AND_ASSIGN(auto recreated_fs, cache.get(std::make_shared<const api::Properties>(properties_)));
  ASSERT_NE(recreated_fs, fs_);
  ASSERT_AND_ASSIGN(auto reopened, recreated_fs->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(auto actual, reopened->ReadAt(0, static_cast<int64_t>(replacement.size())));
  ASSERT_EQ(actual->size(), replacement.size());
  EXPECT_EQ(std::memcmp(actual->data(), replacement.data(), replacement.size()), 0);
  ASSERT_STATUS_OK(reopened->Close());
}

TEST_F(TalonIntegrationTest, RawPrewarmThenNormalReader) {
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties_)));
  const std::string scheme = config.cloud_provider == kCloudProviderAzure ? "az" : "s3";
  const std::string uri = scheme + "://" + config.bucket_name + "/" + path_;
  RecordProperty("raw_uri", uri);
  RecordProperty("object_path", path_);
  ASSERT_AND_ASSIGN(const auto client, talon::TalonClient::Make(config));
  RecordProperty("prewarm_start_unix_ns", std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                             std::chrono::system_clock::now().time_since_epoch())
                                                             .count()));
  // Normal known-size readers use the unchecked cache identity, so prewarm must match it.
  ASSERT_AND_ASSIGN(const auto load, client->Load({uri, expected_.size(), ""}));
  ASSERT_EQ(load.size, expected_.size());
  RecordProperty("prewarm_end_unix_ns", std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                           std::chrono::system_clock::now().time_since_epoch())
                                                           .count()));
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs_, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  const auto before = metrics->GetSnapshot();
  RecordProperty("read_phase_start_unix_ns", std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                std::chrono::system_clock::now().time_since_epoch())
                                                                .count()));
  arrow::fs::FileInfo info(path_, arrow::fs::FileType::File);
  info.set_size(static_cast<int64_t>(expected_.size()));
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(info));
  ASSERT_AND_ASSIGN(const auto data, file->ReadAt(0, info.size()));
  ASSERT_EQ(data->size(), info.size());
  EXPECT_EQ(std::memcmp(data->data(), expected_.data(), expected_.size()), 0);
  EXPECT_EQ(metrics->GetReadCount() - before.read_count, 1);
  EXPECT_EQ(metrics->GetReadBytes() - before.read_bytes, expected_.size());
  EXPECT_EQ(metrics->GetFailedCount() - before.failed_count, 0);
  ASSERT_STATUS_OK(file->Close());
  RecordProperty("read_phase_end_unix_ns", std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                              std::chrono::system_clock::now().time_since_epoch())
                                                              .count()));
}

TEST_F(TalonIntegrationTest, RawPrewarmReadAndPartialFailure) {
  ASSERT_AND_ASSIGN(const auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties_)));
  const std::string scheme = config.cloud_provider == kCloudProviderAzure ? "az" : "s3";
  const std::string uri = scheme + "://" + config.bucket_name + "/" + path_;
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
  ASSERT_AND_ASSIGN(const auto stat, client->Stat(uri));
  EXPECT_EQ(stat.size, expected_.size());
  ASSERT_FALSE(stat.version.empty());
  ASSERT_AND_ASSIGN(const auto load, client->Load({uri, stat.size, stat.version}));
  EXPECT_EQ(load.size, expected_.size());
  EXPECT_EQ(load.blocks, 1);
  ASSERT_AND_ASSIGN(const auto unchecked, client->Load({uri, stat.size, ""}));
  EXPECT_EQ(unchecked.size, expected_.size());
  std::vector<uint8_t> output(expected_.size());
  ASSERT_AND_ASSIGN(const auto read, client->Read(uri, 0, output.size(), output.data(), stat));
  EXPECT_EQ(read, expected_.size());
  EXPECT_EQ(output, expected_);

  const auto failed = client->Load({uri, stat.size, "missing-version"});
  ASSERT_FALSE(failed.ok());
  const auto failed_detail = ExtendStatusDetail::UnwrapStatus(failed.status());
  ASSERT_NE(failed_detail, nullptr) << failed.status();
  EXPECT_EQ(failed_detail->code(), ExtendStatusCode::AwsErrorNonRetryable);
  EXPECT_NE(failed.status().message().find("worker"), std::string::npos) << failed.status();
  EXPECT_NE(failed.status().message().find("offset"), std::string::npos) << failed.status();
  ASSERT_AND_ASSIGN(const auto partial, client->BatchLoad({{uri, stat.size, stat.version},
                                                           {uri, stat.size, "missing-version"},
                                                           {uri, 0, ""},
                                                           {uri, stat.size, "another-missing-version"}}));
  EXPECT_FALSE(partial.status.ok());
  const auto partial_detail = ExtendStatusDetail::UnwrapStatus(partial.status);
  ASSERT_NE(partial_detail, nullptr) << partial.status;
  EXPECT_EQ(partial_detail->code(), ExtendStatusCode::AwsErrorNonRetryable);
  EXPECT_NE(partial.status.message().find("batch load incomplete for 2 file(s):"), std::string::npos) << partial.status;
  EXPECT_NE(partial.status.message().find("worker"), std::string::npos) << partial.status;
  EXPECT_TRUE(partial.results.empty());
  ASSERT_EQ(partial.failed_files.size(), 2);
  EXPECT_EQ(partial.failed_files[0].index, 1);
  EXPECT_EQ(partial.failed_files[1].index, 3);
  EXPECT_FALSE(partial.failed_files[0].uncertain);
  EXPECT_FALSE(partial.failed_files[1].uncertain);
  EXPECT_FALSE(partial.failed_files[0].error.empty());
  EXPECT_FALSE(partial.failed_files[1].error.empty());

  // Requests and client ownership can disappear immediately after submission.
  arrow::Future<talon::TalonBatchLoadResult> batch;
  {
    std::vector<talon::TalonLoadRequest> requests{
        {uri, stat.size, stat.version}, {uri, 0, ""}, {uri, stat.size, stat.version}};
    batch = client->BatchLoadAsync(requests);
  }
  auto read_future = client->ReadAsync(uri, 4096, 8192, output.data());
  client.reset();
  // Drain both operations before assertions release the caller-owned buffer.
  read_future.Wait();
  batch.Wait();
  ASSERT_AND_ASSIGN(const auto copied_batch, batch.result());
  ASSERT_TRUE(copied_batch.status.ok()) << copied_batch.status;
  ASSERT_EQ(copied_batch.results.size(), 3);
  EXPECT_EQ(copied_batch.results[0].size, expected_.size());
  EXPECT_EQ(copied_batch.results[1].size, 0);
  EXPECT_EQ(copied_batch.results[1].blocks, 0);
  EXPECT_EQ(copied_batch.results[2].size, expected_.size());
  ASSERT_AND_ASSIGN(const auto copied_read, read_future.result());
  EXPECT_EQ(copied_read, 8192);
  EXPECT_TRUE(std::equal(output.begin(), output.begin() + 8192, expected_.begin() + 4096));
}

TEST_F(TalonIntegrationTest, OpenWithKnownSize) {
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs_, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  const auto before = metrics->GetSnapshot();
  // Supply the writer-known size so this test does not issue a HEAD itself.
  arrow::fs::FileInfo info(path_, arrow::fs::FileType::File);
  info.set_size(static_cast<int64_t>(expected_.size()));
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(info));
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  EXPECT_EQ(size, static_cast<int64_t>(expected_.size()));
  ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(0, static_cast<int64_t>(expected_.size())));
  ASSERT_EQ(buffer->size(), static_cast<int64_t>(expected_.size()));
  EXPECT_EQ(std::memcmp(buffer->data(), expected_.data(), expected_.size()), 0);
  EXPECT_EQ(metrics->GetReadCount() - before.read_count, 1);
  EXPECT_EQ(metrics->GetReadBytes() - before.read_bytes, static_cast<int64_t>(expected_.size()));
  EXPECT_EQ(metrics->GetFailedCount() - before.failed_count, 0);
  ASSERT_AND_ASSIGN(auto async_buffer, file->ReadAsync(info.size() - 3, 10).result());
  EXPECT_EQ(async_buffer->size(), 3);
  EXPECT_EQ(metrics->GetReadCount() - before.read_count, 2);
  EXPECT_EQ(metrics->GetReadBytes() - before.read_bytes, static_cast<int64_t>(expected_.size()) + 3);
  EXPECT_EQ(metrics->GetFailedCount() - before.failed_count, 0);
}

TEST_F(TalonIntegrationTest, OpenWithoutKnownSize) {
  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs_, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  const auto before = metrics->GetSnapshot();
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(path_));
  ASSERT_AND_ASSIGN(const auto size, file->GetSize());
  ASSERT_EQ(size, static_cast<int64_t>(expected_.size()));

  constexpr int64_t kOffset = 4096;
  constexpr int64_t kLength = 4096;
  ASSERT_AND_ASSIGN(auto buffer, file->ReadAt(kOffset, kLength));
  ASSERT_EQ(buffer->size(), kLength);
  EXPECT_EQ(std::memcmp(buffer->data(), expected_.data() + kOffset, kLength), 0);
  EXPECT_EQ(metrics->GetReadCount() - before.read_count, 1);
  EXPECT_EQ(metrics->GetReadBytes() - before.read_bytes, kLength);
  EXPECT_EQ(metrics->GetFailedCount() - before.failed_count, 0);
}

TEST_F(TalonIntegrationTest, AsyncReadAtIntoCallerBuffer) {
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(path_));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);

  constexpr int64_t kOffset = 1024;
  std::vector<uint8_t> output(4096);
  auto future = async_file->ReadAtAsyncInto(kOffset, static_cast<int64_t>(output.size()), output.data());
  ASSERT_AND_ASSIGN(const auto bytes_read, future.result());
  ASSERT_EQ(bytes_read, static_cast<int64_t>(output.size()));
  EXPECT_TRUE(std::equal(output.begin(), output.end(), expected_.begin() + kOffset));
}

TEST_F(TalonIntegrationTest, ConcurrentAsyncRanges) {
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(path_));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);

  constexpr size_t kRangeCount = 16;
  constexpr size_t kRangeSize = 64 * 1024;
  std::vector<std::vector<uint8_t>> outputs(kRangeCount, std::vector<uint8_t>(kRangeSize));
  std::vector<arrow::Future<int64_t>> futures;
  futures.reserve(kRangeCount);
  for (size_t i = 0; i < kRangeCount; ++i) {
    futures.push_back(async_file->ReadAtAsyncInto(static_cast<int64_t>(i * kRangeSize),
                                                  static_cast<int64_t>(kRangeSize), outputs[i].data()));
  }

  // Drain all reads before a fatal assertion can release buffers still used by Rust.
  // Each future retains its result for the assertions below, including failures.
  for (const auto& future : futures) {
    future.Wait();
  }

  for (size_t i = 0; i < kRangeCount; ++i) {
    ASSERT_AND_ASSIGN(const auto bytes_read, futures[i].result());
    ASSERT_EQ(bytes_read, static_cast<int64_t>(kRangeSize));
    EXPECT_TRUE(std::equal(outputs[i].begin(), outputs[i].end(), expected_.begin() + i * kRangeSize));
  }
}

TEST_F(TalonIntegrationTest, EofAndClosedFileSemantics) {
  ASSERT_AND_ASSIGN(auto file, fs_->OpenInputFile(path_));
  std::vector<uint8_t> output(4096);
  ASSERT_AND_ASSIGN(const auto bytes_read, file->ReadAt(static_cast<int64_t>(expected_.size()),
                                                        static_cast<int64_t>(output.size()), output.data()));
  EXPECT_EQ(bytes_read, 0);

  ASSERT_STATUS_OK(file->Close());
  const auto closed_read = file->ReadAt(0, static_cast<int64_t>(output.size()), output.data());
  ASSERT_FALSE(closed_read.ok());
  EXPECT_TRUE(closed_read.status().IsInvalid()) << closed_read.status().ToString();
}

TEST_F(TalonIntegrationTest, ParquetReadThroughNormalStorageApi) {
  ASSERT_STATUS_OK(CreateTestDir(fs_, parquet_path_));
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema));
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_PARQUET, schema));

  auto writer = api::Writer::create(parquet_path_, schema, std::move(policy),
                                    std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto column_groups, writer->close());

  auto reader =
      api::Reader::create(column_groups, schema, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);
  ASSERT_AND_ASSIGN(auto batch_reader, reader->get_record_batch_reader());
  std::shared_ptr<arrow::RecordBatch> result;
  ASSERT_STATUS_OK(batch_reader->ReadNext(&result));
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->num_rows(), batch->num_rows());
  ASSERT_STATUS_OK(ValidateRowAlignment(result));
  ASSERT_STATUS_OK(batch_reader->ReadNext(&result));
  EXPECT_EQ(result, nullptr);
}

namespace {

// Fake Talon coordinator for the async UAF regression: answers discovery with
// one worker at this listener, then holds the first data read until the test
// releases it. This makes the Talon read failure deterministic relative to
// destruction of the TalonInputFile.
class HoldingTalonCoordinator {
  public:
  HoldingTalonCoordinator() {
    listener_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener_ < 0) {
      throw std::runtime_error("fake Talon coordinator socket failed");
    }
    const int one = 1;
    (void)::setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(listener_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(listener_, 8) != 0) {
      ::close(listener_);
      throw std::runtime_error("fake Talon coordinator bind/listen failed");
    }
    socklen_t size = sizeof(address);
    if (::getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
      ::close(listener_);
      throw std::runtime_error("fake Talon coordinator getsockname failed");
    }
    port_ = ntohs(address.sin_port);
    thread_ = std::thread([this] { Serve(); });
  }

  ~HoldingTalonCoordinator() {
    Release();
    // Wake a coordinator thread parked in accept() before joining it.
    if (listener_ >= 0) {
      (void)::shutdown(listener_, SHUT_RDWR);
      ::close(listener_);
      listener_ = -1;
    }
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  HoldingTalonCoordinator(const HoldingTalonCoordinator&) = delete;
  HoldingTalonCoordinator& operator=(const HoldingTalonCoordinator&) = delete;

  [[nodiscard]] std::string Address() const { return "127.0.0.1:" + std::to_string(port_); }
  [[nodiscard]] bool WaitForRead(double seconds) const { return read_received_.Wait(seconds); }
  void Release() { release_.MarkFinished(); }

  private:
  static bool RecvAll(int fd, uint8_t* data, size_t size) {
    size_t offset = 0;
    while (offset < size) {
      const auto received = ::recv(fd, data + offset, size - offset, 0);
      if (received <= 0) {
        return false;
      }
      offset += static_cast<size_t>(received);
    }
    return true;
  }

  void Serve() {
    for (;;) {
      const int connection = ::accept(listener_, nullptr, nullptr);
      if (connection < 0) {
        return;
      }
      std::array<uint8_t, 16> header{};
      if (!RecvAll(connection, header.data(), header.size())) {
        ::close(connection);
        continue;
      }
      uint32_t payload_size = 0;
      std::memcpy(&payload_size, header.data() + 12, sizeof(payload_size));
      payload_size = ntohl(payload_size);
      std::vector<uint8_t> payload(payload_size);
      if (payload_size > 0 && !RecvAll(connection, payload.data(), payload.size())) {
        ::close(connection);
        continue;
      }
      size_t metadata_end = 0;
      if (header[2] >= 2) {
        if (payload.size() < 2) {
          ::close(connection);
          continue;
        }
        metadata_end = 2 + (static_cast<size_t>(payload[0]) << 8) + payload[1];
      }
      const bool membership = header[3] == 0 && payload.size() >= metadata_end + 3 && payload[metadata_end + 2] == 4;
      std::vector<uint8_t> body;
      if (membership) {
        // Same membership payload as TalonBrokerRequestTest::CaptureRequest.
        body = {6, 0, 5, 0, 0, 0};
        auto append_u64 = [&body](uint64_t value) {
          for (int i = 0; i < 8; ++i) {
            body.push_back(static_cast<uint8_t>(value >> (8 * i)));
          }
        };
        auto append_string = [&body, &append_u64](const std::string& value) {
          append_u64(value.size());
          body.insert(body.end(), value.begin(), value.end());
        };
        append_u64(1);      // topology token
        append_u64(1);      // state token
        append_u64(30000);  // discovery freshness
        append_u64(1);      // worker count
        append_string("worker");
        body.insert(body.end(), {0, 0, 2, 0, 0, 0});  // no zone, not retired, Serving
        append_string("instance");
        append_string(Address());
      } else {
        // Data read: hold it open so the test can drop the TalonInputFile.
        if (!read_received_.is_finished()) {
          read_received_.MarkFinished();
        }
        release_.Wait();
        ::close(connection);
        continue;
      }
      std::vector<uint8_t> response(header.begin(), header.end());
      const uint32_t response_size = htonl(static_cast<uint32_t>(body.size()));
      std::memcpy(response.data() + 12, &response_size, sizeof(response_size));
      response.insert(response.end(), body.begin(), body.end());
      (void)::send(connection, response.data(), response.size(), 0);
      ::close(connection);
    }
  }

  int listener_ = -1;
  int port_ = 0;
  std::thread thread_;
  arrow::Future<> read_received_ = arrow::Future<>::Make();
  arrow::Future<> release_ = arrow::Future<>::Make();
};

}  // namespace

// Regression test for the Talon async read use-after-free.
//
// TalonInputFile::ReadAtAsyncInto() used to capture the origin file as a raw
// pointer (`state_->origin_file.get()`). If the TalonInputFile was destroyed
// while the Talon read was in flight, ReaderState and the origin file were
// released, and the WithOriginFallback error continuation dereferenced the
// freed origin (SIGSEGV in dyn_cast_get_derived_info).
//
// The read now retains ReaderState until the fallback finishes, so the origin
// file stays open and the read fails cleanly instead of crashing.
TEST_F(TalonFileSystemServiceFreeTest, InFlightTalonReadKeepsOriginAliveAfterFileDestruction) {
  HoldingTalonCoordinator coordinator;
  auto config = Config();
  config.talon_coordinator = coordinator.Address();

  auto origin = std::make_shared<RecordingFileSystem>("origin");
  auto origin_file = std::make_shared<MetadataInputFile>();
  // Hold lazy initialization open until the TalonInputFile has been dropped.
  auto pending_metadata = arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::Make();
  origin_file->async_result = pending_metadata;
  // The fallback must fail so the test can observe that it ran at all.
  origin_file->read_status = arrow::Status::IOError("origin read rejected");
  std::atomic<bool> origin_destroyed{false};
  origin_file->on_destroy = [&origin_destroyed] { origin_destroyed.store(true, std::memory_order_release); };
  origin->input_file = origin_file;

  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* const async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
  ASSERT_NE(async_file, nullptr);

  uint8_t out[3] = {};
  auto pending_read = async_file->ReadAtAsyncInto(1, 3, out);

  // Drop every strong reference except ReaderState, which the pending
  // initialization task still holds.
  origin->input_file.reset();
  origin_file.reset();
  file.reset();
  EXPECT_FALSE(origin_destroyed.load(std::memory_order_acquire));

  // Finish initialization. It opens the Talon reader, submits the data read,
  // then releases ReaderState and therefore the origin file.
  pending_metadata.MarkFinished(std::shared_ptr<const arrow::KeyValueMetadata>(
      arrow::key_value_metadata({"ETag", "Content-Length"}, {"\"origin-etag\"", "7"})));

  ASSERT_TRUE(coordinator.WaitForRead(5.0)) << "Talon data read was never submitted";
  // The in-flight read retains ReaderState, so the origin file must still be
  // alive even though the TalonInputFile has been destroyed.
  EXPECT_FALSE(origin_destroyed.load(std::memory_order_acquire));

  // Failing the held read runs the origin fallback. Before the fix this
  // dereferenced the freed origin file and crashed here.
  coordinator.Release();
  ASSERT_TRUE(pending_read.Wait(5.0));
  const auto status = pending_read.result().status();
  EXPECT_TRUE(status.IsIOError()) << status;
  EXPECT_NE(status.message().find("origin filesystem fallback failed"), std::string::npos) << status;

  // Once the read future is gone, the retained ReaderState and origin file are
  // released.
  pending_read = arrow::Future<int64_t>();
  for (int i = 0; i < 500 && !origin_destroyed.load(std::memory_order_acquire); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(origin_destroyed.load(std::memory_order_acquire));
}

TEST(TalonBridgeTest, ExactReadAcceptsSdkLimitAndRejectsLargerReads) {
  RecordingTalonServer server;
  ArrowFileSystemConfig config;
  config.talon_coordinator = server.Address();
  config.talon_block_size = 8U * 1024U * 1024U;
  config.talon_max_idle_per_addr = 8;
  ASSERT_AND_ASSIGN(auto client, talon::TalonClient::Make(config));
  const auto max_exact_read_bytes = talon::TalonMaxExactReadBytes();
  ASSERT_AND_ASSIGN(auto reader, client->OpenObject("aws", "test-bucket", "path/a",
                                                    talon::TalonObjectStat{max_exact_read_bytes + 1, ""}));

  std::vector<uint8_t> out(max_exact_read_bytes + 1, 0);
  ASSERT_AND_ASSIGN(const auto bytes_read, reader.ReadExactAtAsync(0, max_exact_read_bytes, out.data()).result());
  ASSERT_EQ(bytes_read, max_exact_read_bytes);
  EXPECT_EQ(out.front(), 0x5a);
  EXPECT_EQ(out[bytes_read - 1], 0x5a);
  EXPECT_EQ(out.back(), 0);

  const auto result = reader.ReadExactAtAsync(0, out.size(), out.data()).result();
  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsInvalid()) << result.status().ToString();
  EXPECT_NE(result.status().message().find("Talon exact read length exceeds " + std::to_string(max_exact_read_bytes) +
                                           " bytes"),
            std::string::npos);
  const auto reads = server.Reads();
  ASSERT_EQ(reads.size(), 1);
  EXPECT_EQ(reads[0].msg_type, 12);
  EXPECT_EQ(reads[0].length, max_exact_read_bytes);
}

TEST_F(TalonFileSystemServiceFreeTest, ManifestAndDataFileFootersWithTheSameReadSizeUseDifferentOpcodes) {
  constexpr uint64_t kProbeSize = 64 * 1024;
  RecordingTalonServer server(/*fill_byte=*/0x5a, /*fail_reads=*/true);
  auto config = Config();
  config.talon_open_only = true;
  config.talon_coordinator = server.Address();
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("loon-talon-wire-"));
  const auto root = dir->path().ToString();
  const auto bucket_root = root + "/" + config.bucket_name;
  auto origin = std::make_shared<TalonFixtureOrigin>(root);
  ASSERT_STATUS_OK(origin->CreateDir(config.bucket_name));
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  auto writer_fs = std::make_shared<FileSystemProxy>(config.bucket_name, origin);

  api::Properties properties;
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(properties, PROPERTY_FS_ROOT_PATH, bucket_root.c_str()), std::nullopt);
  auto props = std::make_shared<const api::Properties>(properties);
  constexpr std::array<bool, 4> kIdOnly{true, false, false, false};
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema(kIdOnly));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, true, 32768, 0, 0, kIdOnly));

  // Force a real Lance manifest to exceed the remote adapter's 64 KiB block.
  auto lance_schema = schema->WithMetadata(arrow::key_value_metadata({"padding"}, {std::string(72 * 1024, 'x')}));
  auto lance_batch = arrow::RecordBatch::Make(lance_schema, batch->num_rows(), batch->columns());
  lance::LanceTableWriter lance_writer("table", lance_schema, props, lance::LanceDataStorageFormat::V2_2);
  ASSERT_STATUS_OK(lance_writer.Write(lance_batch));
  ASSERT_AND_ASSIGN(auto lance_file, lance_writer.Close());
  ASSERT_AND_ASSIGN(auto parsed, lance::ParseLanceUri(lance_file.path));
  const auto remote_uri = "s3://" + config.bucket_name + "/table";
  ASSERT_AND_ASSIGN(auto dataset, lance::BlockingDataset::Open(remote_uri, fs, lance::ToReaderOptions(config)));
  const auto manifest_reads = server.Reads();
  EXPECT_TRUE(std::any_of(manifest_reads.begin(), manifest_reads.end(),
                          [](const auto& read) { return read.length == kProbeSize && read.offset > 0; }));
  for (const auto& read : manifest_reads) {
    EXPECT_EQ(read.msg_type, 10);  // GetVersionedRange.
  }

  ArrowSchema exported{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*lance_schema, &exported));
  ASSERT_AND_ASSIGN(auto fragment, lance::BlockingFragmentReader::Open(*dataset, parsed.second, exported));
  const auto fragment_reads = server.Reads();
  ASSERT_GT(fragment_reads.size(), manifest_reads.size());
  EXPECT_EQ(fragment_reads[manifest_reads.size()].length, kProbeSize);
  for (size_t i = manifest_reads.size(); i < fragment_reads.size(); ++i) {
    EXPECT_EQ(fragment_reads[i].msg_type, 12);  // GetExactRange.
  }
  ASSERT_AND_ASSIGN(auto stream, fragment->ReadAllAsStream(batch->num_rows()));
  ASSERT_AND_ASSIGN(auto batches, arrow::ImportRecordBatchReader(&stream));
  ASSERT_AND_ASSIGN(auto table, arrow::Table::FromRecordBatchReader(batches.get()));
  EXPECT_TRUE(table->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
  EXPECT_EQ(server.Reads().size(), fragment_reads.size());

  ASSERT_AND_ASSIGN(auto parquet_writer, parquet::ParquetFileWriter::Make(writer_fs, schema, "file.parquet", props));
  ASSERT_STATUS_OK(parquet_writer->Write(batch));
  ASSERT_AND_ASSIGN(auto parquet_file, parquet_writer->Close());
  const auto file_size = parquet_file.Get<uint64_t>(api::kPropertyFileSize);
  ASSERT_GT(file_size, kProbeSize);
  folly::CPUThreadPoolExecutor executor{2};
  for (const bool async : {false, true}) {
    for (const auto footer_size : {uint64_t{0}, parquet_file.Get<uint64_t>(api::kPropertyFooterSize)}) {
      SCOPED_TRACE(async);
      SCOPED_TRACE(footer_size);
      auto reader = std::make_shared<parquet::ParquetFormatReader>(
          fs, "file.parquet", props, std::vector<std::string>{"id"}, KeyRetriever{}, file_size, footer_size);
      const auto before_open = server.Reads().size();
      ASSERT_STATUS_OK(async ? reader->open_async().via(&executor).get() : reader->open());
      const auto footer_reads = server.Reads();
      ASSERT_EQ(footer_reads.size(), before_open + 1);
      const auto expected_size = footer_size == 0 ? kProbeSize : footer_size;
      EXPECT_EQ(footer_reads.back().msg_type, 12);
      EXPECT_EQ(footer_reads.back().length, expected_size);
      EXPECT_EQ(footer_reads.back().offset, file_size - expected_size);
      ASSERT_AND_ASSIGN(auto data, reader->read_with_range(0, batch->num_rows()));
      ASSERT_AND_ASSIGN(auto parquet_table, data->ToTable());
      EXPECT_TRUE(parquet_table->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
      EXPECT_EQ(server.Reads().size(), footer_reads.size());
    }
  }
}

TEST_F(TalonFileSystemServiceFreeTest, VortexFormatReaderTagsOnlyItsFooterRequests) {
  RecordingTalonServer server(/*fill_byte=*/0x5a, /*fail_reads=*/true);
  auto config = Config();
  config.talon_open_only = true;
  config.talon_coordinator = server.Address();
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("loon-talon-vortex-"));
  auto origin = std::make_shared<TalonFixtureOrigin>(dir->path().ToString());
  ASSERT_STATUS_OK(origin->CreateDir(config.bucket_name));
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  auto writer_fs = std::make_shared<FileSystemProxy>(config.bucket_name, origin);
  auto props = std::make_shared<const api::Properties>();
  constexpr std::array<bool, 4> kIdOnly{true, false, false, false};
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema(kIdOnly));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, true, 32768, 0, 0, kIdOnly));
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(writer_fs, schema, "file.vx", props));
  ASSERT_STATUS_OK(writer->Write(batch));
  ASSERT_AND_ASSIGN(auto file, writer->Close());
  const auto file_size = file.Get<uint64_t>(api::kPropertyFileSize);
  constexpr uint64_t kProbeSize = std::numeric_limits<uint16_t>::max();
  ASSERT_GT(file_size, kProbeSize);

  folly::CPUThreadPoolExecutor executor{2};
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    auto reader = std::make_shared<vortex::VortexFormatReader>(
        fs, schema, "file.vx", props, std::vector<std::string>{"id"}, file_size, /*footer_size=*/0);
    const auto before_open = server.Reads().size();
    ASSERT_STATUS_OK(async ? reader->open_async().via(&executor).get() : reader->open());
    const auto footer_reads = server.Reads();
    ASSERT_EQ(footer_reads.size(), before_open + 1);
    EXPECT_EQ(footer_reads.back().msg_type, 12);
    EXPECT_EQ(footer_reads.back().length, kProbeSize);
    EXPECT_EQ(footer_reads.back().offset, file_size - kProbeSize);
    ASSERT_AND_ASSIGN(auto selected, reader->take_async({0}).via(&executor).get());
    EXPECT_TRUE(selected->column(0)->Equals(arrow::ChunkedArray(batch->column(0)->Slice(0, 1))));
    ASSERT_AND_ASSIGN(auto data, reader->read_with_range(0, batch->num_rows()));
    ASSERT_AND_ASSIGN(auto table, data->ToTable());
    EXPECT_TRUE(table->column(0)->Equals(arrow::ChunkedArray(batch->column(0))));
    EXPECT_EQ(server.Reads().size(), footer_reads.size());
  }
}

TEST_F(TalonFileSystemServiceFreeTest, OpenOnlyHonorsExactIntentBelowSdkLimit) {
  constexpr int64_t kSmallReadLen = 64 * 1024;
  const auto max_exact_len = static_cast<int64_t>(talon::TalonMaxExactReadBytes());
  const auto over_exact_len = max_exact_len + 1;
  const auto object_size = 2 * max_exact_len;

  for (const std::string& ns : {std::string(), std::string("meta-ns")}) {
    SCOPED_TRACE(ns.empty() ? "default-namespace" : ns);
    const uint8_t expected_exact_msg = ns.empty() ? 12 : 13;
    const uint8_t expected_versioned_msg = ns.empty() ? 10 : 11;

    RecordingTalonServer server(/*fill_byte=*/0x5a);
    auto config = Config();
    config.talon_mode = TalonMode::Full;
    config.talon_open_only = true;
    config.talon_coordinator = server.Address();
    config.talon_namespace = ns;
    config.talon_block_size = 8U * 1024U * 1024U;

    auto origin = std::make_shared<RecordingFileSystem>("origin");
    origin->input_file = std::make_shared<MetadataInputFile>(object_size);
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));

    arrow::fs::FileInfo large_info("prefix/large.parquet", arrow::fs::FileType::File);
    large_info.set_size(object_size);
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(large_info));
    auto* const talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file.get());
    ASSERT_NE(talon_file, nullptr);

    // 1. A synchronous request below the SDK limit uses an exact read.
    const int64_t small_offset = object_size - kSmallReadLen;
    ASSERT_AND_ASSIGN(auto small_read, talon_file->ReadExact(small_offset, kSmallReadLen));
    ASSERT_EQ(small_read->size(), kSmallReadLen);
    EXPECT_EQ(small_read->data()[0], 0x5a);

    // 2. A caller-buffer request one byte below the cutoff uses an exact read.
    std::vector<uint8_t> exact_out(max_exact_len - 1, 0);
    ASSERT_AND_ASSIGN(const auto exact_bytes,
                      talon_file->ReadExactAtAsync(1, exact_out.size(), exact_out.data()).result());
    EXPECT_EQ(exact_bytes, exact_out.size());
    EXPECT_EQ(exact_out.back(), 0x5a);

    // 3. A request exactly at the cutoff uses ordinary routing.
    const int64_t exact_boundary_offset = object_size - max_exact_len;
    ASSERT_AND_ASSIGN(auto max_read, talon_file->ReadExact(exact_boundary_offset, max_exact_len));
    ASSERT_EQ(max_read->size(), max_exact_len);
    EXPECT_EQ(max_read->data()[0], 0x5a);

    // 4. A larger range uses the ordinary versioned read.
    std::vector<uint8_t> large_out(static_cast<size_t>(over_exact_len), 0);
    ASSERT_AND_ASSIGN(const auto large_bytes,
                      talon_file->ReadExactAtAsync(0, over_exact_len, large_out.data()).result());
    EXPECT_EQ(large_bytes, over_exact_len);
    EXPECT_EQ(large_out[0], 0x5a);

    // 5. The requested size controls routing even when EOF shortens the range.
    ASSERT_AND_ASSIGN(auto clipped, talon_file->ReadExact(small_offset, over_exact_len));
    ASSERT_EQ(clipped->size(), kSmallReadLen);
    EXPECT_EQ(clipped->data()[0], 0x5a);

    // 6. The ordinary API uses ordinary Talon routing for the same range.
    ASSERT_AND_ASSIGN(auto ordinary, file->ReadAsync(small_offset, kSmallReadLen).result());
    ASSERT_EQ(ordinary->size(), kSmallReadLen);

    // 7. Disabling Talon routes exact intent through the origin.
    EXPECT_FALSE(talon::internal::ControlTalonForFile(file.get(), false));
    ASSERT_AND_ASSIGN(auto origin_data, talon_file->ReadExact(0, 16));
    EXPECT_EQ(origin_data->ToString(), std::string(16, 'x'));
    ASSERT_STATUS_OK(file->Close());

    // 8. Exact intent also works after lazy initialization.
    origin->input_file = std::make_shared<MetadataInputFile>(4096);
    ASSERT_AND_ASSIGN(auto small_file, fs->OpenInputFile("prefix/small.parquet"));
    auto* const small_talon_file = dynamic_cast<talon::internal::TalonInputFile*>(small_file.get());
    ASSERT_NE(small_talon_file, nullptr);
    ASSERT_AND_ASSIGN(auto small_obj_buf, small_talon_file->ReadExact(0, 4096));
    ASSERT_EQ(small_obj_buf->size(), 4096);
    EXPECT_EQ(small_obj_buf->data()[0], 0x5a);
    EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 1);
    ASSERT_STATUS_OK(small_file->Close());

    const auto reads = server.Reads();
    ASSERT_EQ(reads.size(), 7);
    EXPECT_EQ(reads[0].msg_type, expected_exact_msg);
    EXPECT_EQ(reads[0].offset, static_cast<uint64_t>(small_offset));
    EXPECT_EQ(reads[0].length, static_cast<uint64_t>(kSmallReadLen));
    EXPECT_EQ(reads[1].msg_type, expected_exact_msg);
    EXPECT_EQ(reads[1].offset, 1);
    EXPECT_EQ(reads[1].length, static_cast<uint64_t>(max_exact_len - 1));
    EXPECT_EQ(reads[2].msg_type, expected_versioned_msg);
    EXPECT_EQ(reads[2].offset, static_cast<uint64_t>(exact_boundary_offset));
    EXPECT_EQ(reads[2].length, static_cast<uint64_t>(max_exact_len));
    EXPECT_EQ(reads[3].msg_type, expected_versioned_msg);
    EXPECT_EQ(reads[3].offset, 0);
    EXPECT_EQ(reads[3].length, static_cast<uint64_t>(over_exact_len));
    EXPECT_EQ(reads[4].msg_type, expected_versioned_msg);
    EXPECT_EQ(reads[4].offset, static_cast<uint64_t>(small_offset));
    EXPECT_EQ(reads[4].length, static_cast<uint64_t>(kSmallReadLen));
    EXPECT_EQ(reads[5].msg_type, expected_versioned_msg);
    EXPECT_EQ(reads[5].offset, static_cast<uint64_t>(small_offset));
    EXPECT_EQ(reads[5].length, static_cast<uint64_t>(kSmallReadLen));
    EXPECT_EQ(reads[6].msg_type, expected_exact_msg);
    EXPECT_EQ(reads[6].offset, 0);
    EXPECT_EQ(reads[6].length, 4096);
  }
}

TEST_F(TalonFileSystemServiceFreeTest, OpenOnlyExactIntentRespectsSmallReadThreshold) {
  RecordingTalonServer server(/*fill_byte=*/0x5a);
  auto config = Config();
  config.talon_mode = TalonMode::SmallReads;
  config.talon_open_only = true;
  config.talon_small_read_threshold = 8;
  config.talon_coordinator = server.Address();

  auto origin = std::make_shared<RecordingFileSystem>("origin");
  origin->input_file = std::make_shared<MetadataInputFile>(4096);
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile("prefix/object"));
  auto* const talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file.get());
  ASSERT_NE(talon_file, nullptr);

  uint8_t out[16] = {};
  ASSERT_AND_ASSIGN(auto buffer, talon_file->ReadExact(0, sizeof(out)));
  EXPECT_EQ(buffer->ToString(), std::string(sizeof(out), 'x'));
  ASSERT_AND_ASSIGN(auto bytes_read, talon_file->ReadExactAtAsync(0, sizeof(out), out).result());
  EXPECT_EQ(bytes_read, sizeof(out));
  EXPECT_EQ(std::string(reinterpret_cast<char*>(out), sizeof(out)), std::string(sizeof(out), 'x'));
  EXPECT_EQ(origin->input_file->read_calls.load(), 2);
  EXPECT_EQ(origin->input_file->async_metadata_read_calls.load(), 0);
  EXPECT_TRUE(server.Reads().empty());
  ASSERT_STATUS_OK(file->Close());
}

TEST_F(TalonFileSystemServiceFreeTest, AllModeKeepsOrdinaryReadsForSmallRanges) {
  constexpr int64_t kLargeSize = 2 * 1024 * 1024;
  constexpr int64_t kSmallLen = 64 * 1024;

  for (const auto mode : {TalonMode::Full, TalonMode::SmallReads}) {
    SCOPED_TRACE(static_cast<int>(mode));
    RecordingTalonServer server(/*fill_byte=*/0x5a);
    auto config = Config();
    config.talon_mode = mode;
    config.talon_open_only = false;
    config.talon_small_read_threshold = static_cast<uint32_t>(talon::TalonMaxExactReadBytes());
    config.talon_coordinator = server.Address();
    config.talon_block_size = 8U * 1024U * 1024U;

    auto origin = std::make_shared<RecordingFileSystem>("origin");
    origin->input_file = std::make_shared<MetadataInputFile>(kLargeSize);
    ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));

    arrow::fs::FileInfo info("prefix/all.parquet", arrow::fs::FileType::File);
    info.set_size(kLargeSize);
    ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
    auto* const talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file.get());
    ASSERT_NE(talon_file, nullptr);

    ASSERT_AND_ASSIGN(auto buf1, talon_file->ReadExact(kLargeSize - kSmallLen, kSmallLen));
    ASSERT_EQ(buf1->size(), kSmallLen);
    EXPECT_EQ(buf1->data()[0], 0x5a);

    ASSERT_AND_ASSIGN(auto buf2, file->ReadAsync(0, kSmallLen).result());
    ASSERT_EQ(buf2->size(), kSmallLen);
    EXPECT_EQ(buf2->data()[0], 0x5a);

    std::vector<uint8_t> out(static_cast<size_t>(kSmallLen), 0);
    ASSERT_AND_ASSIGN(const auto n, talon_file->ReadExactAtAsync(kSmallLen, kSmallLen, out.data()).result());
    EXPECT_EQ(n, kSmallLen);
    EXPECT_EQ(out[0], 0x5a);
    ASSERT_STATUS_OK(file->Close());

    const auto reads = server.Reads();
    ASSERT_EQ(reads.size(), 3);
    for (const auto& read : reads) {
      EXPECT_EQ(read.msg_type, 10);  // GetVersionedRange, never GetExactRange (12).
    }
  }
}

TEST_F(TalonFileSystemServiceFreeTest, OpenOnlyExactReadFailureFallsBackToOrigin) {
  constexpr int64_t kLargeSize = 2 * 1024 * 1024;
  constexpr int64_t kReadLen = 4096;

  RecordingTalonServer server(/*fill_byte=*/0x5a, /*fail_reads=*/true);
  auto config = Config();
  config.talon_mode = TalonMode::Full;
  config.talon_open_only = true;
  config.talon_coordinator = server.Address();
  config.talon_block_size = 8U * 1024U * 1024U;

  auto origin = std::make_shared<RecordingFileSystem>("origin");
  origin->input_file = std::make_shared<MetadataInputFile>(kLargeSize);
  ASSERT_AND_ASSIGN(auto fs, Wrap(config, origin));

  arrow::fs::FileInfo info("prefix/fallback.parquet", arrow::fs::FileType::File);
  info.set_size(kLargeSize);
  ASSERT_AND_ASSIGN(auto file, fs->OpenInputFile(info));
  auto* const talon_file = dynamic_cast<talon::internal::TalonInputFile*>(file.get());
  ASSERT_NE(talon_file, nullptr);

  ASSERT_AND_ASSIGN(auto buf, talon_file->ReadExact(kLargeSize - kReadLen, kReadLen));
  ASSERT_EQ(buf->size(), kReadLen);
  EXPECT_EQ(buf->ToString(), std::string(kReadLen, 'x'));
  ASSERT_STATUS_OK(file->Close());

  const auto reads = server.Reads();
  ASSERT_EQ(reads.size(), 1);
  EXPECT_EQ(reads[0].msg_type, 12);  // GetExactRange.
  EXPECT_EQ(reads[0].offset, kLargeSize - kReadLen);
  EXPECT_EQ(reads[0].length, kReadLen);
  EXPECT_EQ(origin->input_file->read_calls.load(), 1);
  EXPECT_EQ(origin->input_open_calls, 1);

  ASSERT_AND_ASSIGN(const auto metrics, FindMetricsSource(fs, kTalonMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetReadCount(), 1);
  EXPECT_EQ(metrics->GetFailedCount(), 1);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
}

}  // namespace milvus_storage::test
