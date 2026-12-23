// Copyright 2024 Zilliz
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

#include <arrow/testing/gtest_util.h>
#include <arrow/util/thread_pool.h>
#include <arrow/buffer.h>
#include <arrow/io/memory.h>
#include <arrow/memory_pool.h>
#include <arrow/util/cancel.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#include <boost/filesystem/path.hpp>
#include <boost/filesystem/operations.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>

#include <arrow/util/io_util.h>

#include <aws/core/Globals.h>
#include <aws/crt/io/Bootstrap.h>
#include <aws/io/channel_bootstrap.h>
#include <aws/io/event_loop.h>
#include <aws/core/http/standard/StandardHttpRequest.h>
#include <aws/core/http/standard/StandardHttpResponse.h>
#include <aws/core/utils/stream/ResponseStream.h>
#include <aws/s3/model/PutObjectResult.h>
#include <aws/s3/model/CompleteMultipartUploadRequest.h>

#include "milvus-storage/thread_pool.h"
#include "milvus-storage/filesystem/async_output_stream.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/upload_conditional.h"
#include "milvus-storage/filesystem/upload_sizable.h"
#include "milvus-storage/filesystem/s3/s3_filesystem.h"
#include "milvus-storage/filesystem/s3/s3_internal.h"
#include "milvus-storage/filesystem/s3/s3_options.h"
#include "milvus-storage/filesystem/s3/s3_client.h"
#include "milvus-storage/filesystem/s3/s3_client_builder.h"
#include "milvus-storage/filesystem/s3/s3_crt_client.h"
#include "milvus-storage/filesystem/s3/s3_auth_signer.h"
#include "milvus-storage/filesystem/s3/s3_global.h"
#include "milvus-storage/filesystem/s3/s3_filesystem_producer.h"
#include "milvus-storage/filesystem/gcp/gcp_filesystem_producer.h"
#include "milvus-storage/filesystem/util_internal.h"
#include "milvus-storage/filesystem/fs.h"

#include "test_env.h"

namespace milvus_storage {
// Internal factory shared by ordinary S3 and CRT reads, defined in s3_filesystem.cpp.
Aws::IOStreamFactory AwsWriteableStreamFactory(void* data, int64_t nbytes);

// ============================================================================
// Non-cloud unit tests — S3 SDK initialized but no real cloud connection needed
// ============================================================================

// SDK initialization is process-wide and cannot be reset by a normal fixture.
TEST(S3SdkInitializationDeathTest, ConfiguresSharedBootstrap) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        auto check = [] {
          ASSERT_STATUS_OK(ConfigureStorageRuntime(3, 2));
          ASSERT_STATUS_OK(InitializeS3(S3GlobalOptions::Defaults()));
          auto* bootstrap = Aws::GetDefaultClientBootstrap();
          ASSERT_NE(bootstrap, nullptr);
          ASSERT_TRUE(*bootstrap);
          const auto threads = aws_event_loop_group_get_loop_count(bootstrap->GetUnderlyingHandle()->event_loop_group);
          EXPECT_GT(threads, 0);
#if defined(__linux__)
          std::ifstream smt("/sys/devices/system/cpu/smt/active");
          std::string active;
          if (smt >> active && active == "0") {
            EXPECT_EQ(threads, 3);
          }
#endif
          EXPECT_TRUE(InitializeS3(S3GlobalOptions::Defaults()).IsInvalid());
          S3FileSystemProducer producer(ArrowFileSystemConfig{});
          EXPECT_TRUE(producer.InitS3().IsInvalid());
          EXPECT_EQ(Aws::GetDefaultClientBootstrap(), bootstrap);
          ASSERT_STATUS_OK(FinalizeS3());
          EXPECT_TRUE(InitializeS3(S3GlobalOptions::Defaults()).IsInvalid());
          EXPECT_EQ(Aws::GetDefaultClientBootstrap(), nullptr);
          ASSERT_STATUS_OK(FinalizeS3());
        };
        check();
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

// Exit code, initialize S3 before using the cache, explicitly finalize S3.
class S3ShutdownDeathTest : public ::testing::TestWithParam<std::tuple<int, bool, bool>> {};

TEST_P(S3ShutdownDeathTest, ReleasesCachedCredentialsBeforeSdkShutdown) {
  const auto provider = GetEnvVar(ENV_VAR_CLOUD_PROVIDER).ValueOr(kCloudProviderAWS);
  if (provider != kCloudProviderAWS) {
    GTEST_SKIP() << "S3 shutdown tests require the AWS credential provider";
  }
  const int exit_code = std::get<0>(GetParam());
  const bool s3_first = std::get<1>(GetParam());
  const bool explicit_finalize = std::get<2>(GetParam());
  const auto original_style = GTEST_FLAG_GET(death_test_style);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        // Bound both SDK initialization and exit handlers; a regression must fail
        // the test instead of hanging the test runner indefinitely.
        ::alarm(20);
        auto run = [&] {
          api::Properties properties;
          ASSERT_STATUS_OK(InitTestProperties(properties));
          if (!IsCloudEnv()) {
            // Exercise the S3 lifetime even in the local test configuration.
            properties[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
            properties[PROPERTY_FS_CLOUD_PROVIDER] = std::string(kCloudProviderAWS);
            properties[PROPERTY_FS_ADDRESS] = std::string("127.0.0.1:1");
            properties[PROPERTY_FS_BUCKET_NAME] = std::string("test-bucket");
          }
          auto region = GetEnvVar(ENV_VAR_REGION).ValueOr("");
          if (region.empty()) {
            region = "us-west-2";
          }
          properties[PROPERTY_FS_REGION] = region;
          properties[PROPERTY_FS_USE_IAM] = true;
          const auto config = std::make_shared<const api::Properties>(std::move(properties));

          // Isolate credentials in this child, while preserving the configured
          // endpoint, bucket, TLS and S3 backend from test_env.h. The IAM chain
          // creates a real WebIdentity provider and CRT HTTP pool; dummy
          // environment credentials satisfy lookups without STS or S3 requests.
          ASSERT_EQ(::setenv("AWS_EC2_METADATA_DISABLED", "true", 1), 0);
          ASSERT_EQ(::setenv("AWS_CONFIG_FILE", "/dev/null", 1), 0);
          ASSERT_EQ(::setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null", 1), 0);
          ASSERT_EQ(::setenv("AWS_REGION", region.c_str(), 1), 0);
          ASSERT_EQ(::setenv("AWS_DEFAULT_REGION", region.c_str(), 1), 0);
          ASSERT_EQ(::setenv("AWS_ROLE_ARN", "arn:aws:iam::123456789012:role/test-irsa", 1), 0);
          ASSERT_EQ(::setenv("AWS_WEB_IDENTITY_TOKEN_FILE", "/dev/null", 1), 0);
          ASSERT_EQ(::setenv("AWS_ACCESS_KEY_ID", "test-access-key", 1), 0);
          ASSERT_EQ(::setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key", 1), 0);
          ASSERT_EQ(::setenv("AWS_SESSION_TOKEN", "", 1), 0);

          if (s3_first) {
            ASSERT_AND_ASSIGN(auto fs_config, GetFileSystemConfig(config));
            S3FileSystemProducer producer(fs_config);
            ASSERT_STATUS_OK(producer.InitS3());
          }
          auto& cache = FilesystemCache::getInstance();
          std::weak_ptr<arrow::fs::FileSystem> filesystem;
          try {
            auto result = GetFileSystem(config);
            ASSERT_TRUE(result.ok()) << result.status().ToString();
            auto fs = std::move(result).ValueOrDie();
            filesystem = fs;
            if (exit_code != 0) {
              throw std::runtime_error("simulated application failure");
            }
          } catch (const std::runtime_error&) {
            ASSERT_NE(exit_code, 0);
          }
          // Both normal completion and exception unwinding release the caller's
          // handle, leaving the cache as the only owner.
          ASSERT_EQ(filesystem.use_count(), 1);
          ASSERT_EQ(cache.size(), 1);
          if (explicit_finalize) {
            auto status = FinalizeS3();
            ASSERT_TRUE(status.ok()) << status.ToString();
            ASSERT_TRUE(filesystem.expired());
            ASSERT_EQ(cache.size(), 0);
            status = FinalizeS3();
            ASSERT_TRUE(status.ok()) << status.ToString();
          }
        };
        run();
        if (::testing::Test::HasFailure()) {
          std::_Exit(100);
        }
        // Unlike _Exit, exit executes the native atexit handlers and static
        // destructors. Preserve the application's success or failure exit code.
        std::exit(exit_code);
      },
      ::testing::ExitedWithCode(exit_code), "");
  GTEST_FLAG_SET(death_test_style, original_style);
}

INSTANTIATE_TEST_SUITE_P(ExitPaths,
                         S3ShutdownDeathTest,
                         ::testing::Combine(::testing::Values(0, 42), ::testing::Bool(), ::testing::Bool()));

class S3UnitTest : public ::testing::Test {
  protected:
  void SetUp() override {
    auto provider = GetEnvVar(ENV_VAR_CLOUD_PROVIDER);
    if (provider.ok() && provider.ValueOrDie() != kCloudProviderAWS) {
      GTEST_SKIP() << "S3 unit tests only run for AWS provider";
    }
  }
  static void SetUpTestSuite() {
    auto provider = GetEnvVar(ENV_VAR_CLOUD_PROVIDER);
    if (provider.ok() && provider.ValueOrDie() != kCloudProviderAWS) {
      return;
    }
    ASSERT_STATUS_OK(S3FileSystemProducer(ArrowFileSystemConfig{}).InitS3());
  }
};

class S3ClientConfigTest : public S3UnitTest {
  protected:
  static arrow::Result<S3Options> CreateOptions(const ArrowFileSystemConfig& config) {
    if (config.cloud_provider == kCloudProviderGCP) {
      return GcpFileSystemProducer(config).CreateS3Options();
    }
    return S3FileSystemProducer(config).CreateS3Options();
  }
};

TEST_F(S3ClientConfigTest, PreservesMillisecondsInClientConfiguration) {
  ArrowFileSystemConfig config;
  config.address = "127.0.0.1:1";
  config.region = "us-east-1";
  config.access_key_id = "test-key";
  config.access_key_value = "test-secret";
  const std::vector<int64_t> timeout_cases = {-1, 0, 500, 1500, 2000, config.request_timeout_ms};
  for (const auto& provider : {kCloudProviderAWS, kCloudProviderGCP}) {
    config.cloud_provider = provider;
    for (const int64_t timeout_ms : timeout_cases) {
      SCOPED_TRACE(::testing::Message() << "provider=" << provider << ", timeout_ms=" << timeout_ms);
      config.request_timeout_ms = timeout_ms;
      ASSERT_AND_ASSIGN(auto options, CreateOptions(config));
      const auto expected_ms = timeout_ms > 0 ? timeout_ms : DEFAULT_ARROW_FILESYSTEM_S3_REQUEST_TIMEOUT_SEC * 1000;

      ClientBuilder<S3Client> sdk_builder(options);
      ASSERT_STATUS_OK(sdk_builder.PrepareClientConfig(std::nullopt));
      EXPECT_EQ(sdk_builder.config().requestTimeoutMs, expected_ms);

      ClientBuilder<Aws::S3Crt::S3CrtClient> crt_builder(options);
      ASSERT_STATUS_OK(crt_builder.PrepareClientConfig(std::nullopt));
      EXPECT_EQ(crt_builder.config().requestTimeoutMs, expected_ms);
    }
  }
}

TEST_F(S3ClientConfigTest, PreservesGcpTlsMinimumForHttps) {
  ArrowFileSystemConfig config;
  config.cloud_provider = kCloudProviderGCP;
  config.address = "127.0.0.1:1";
  config.access_key_id = "test-key";
  config.access_key_value = "test-secret";
  config.tls_min_version = "1.3";
  config.use_ssl = true;
  ASSERT_AND_ASSIGN(auto https_options, CreateOptions(config));
  EXPECT_EQ(https_options.tls_min_version, "1.3");

  config.use_ssl = false;
  ASSERT_AND_ASSIGN(auto http_options, CreateOptions(config));
  EXPECT_TRUE(http_options.tls_min_version.empty());
}

TEST_F(S3ClientConfigTest, KeepsHttpsVerificationWithCustomCa) {
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("s3-ca-"));
  const auto aws_ca = dir->path().ToString() + "aws-ca.pem";
  const auto gcp_ca = dir->path().ToString() + "gcp-ca.pem";
  ASSERT_TRUE(std::ofstream(aws_ca).is_open());
  ASSERT_TRUE(std::ofstream(gcp_ca).is_open());

  ArrowFileSystemConfig config;
  config.address = "127.0.0.1:1";
  config.region = "us-east-1";
  config.access_key_id = "test-key";
  config.access_key_value = "test-secret";
  config.use_ssl = true;

  // Interleave option creation before building clients, as on a shared worker.
  config.cloud_provider = kCloudProviderAWS;
  config.ssl_ca_cert = aws_ca;
  ASSERT_AND_ASSIGN(auto aws, CreateOptions(config));
  config.cloud_provider = kCloudProviderGCP;
  config.ssl_ca_cert = gcp_ca;
  ASSERT_AND_ASSIGN(auto gcp, CreateOptions(config));
  config.cloud_provider = kCloudProviderAWS;
  config.ssl_ca_cert.clear();
  ASSERT_AND_ASSIGN(auto defaults, CreateOptions(config));
  EXPECT_FALSE(aws.Equals(defaults));

  const auto check_ca = [](const S3Options& options, const char* file) {
    ClientBuilder<S3Client> sdk_builder(options);
    ASSERT_STATUS_OK(sdk_builder.PrepareClientConfig(std::nullopt));
    EXPECT_EQ(sdk_builder.config().caFile, file);
    EXPECT_TRUE(sdk_builder.config().verifySSL);

    ClientBuilder<Aws::S3Crt::S3CrtClient> crt_builder(options);
    ASSERT_STATUS_OK(crt_builder.PrepareClientConfig(std::nullopt));
    EXPECT_EQ(crt_builder.config().caFile, file);
    EXPECT_TRUE(crt_builder.config().verifySSL);
  };
  check_ca(aws, aws_ca.c_str());
  check_ca(gcp, gcp_ca.c_str());
  check_ca(defaults, "");

  // Mounted CA bundles can be symlinks to regular files.
  config.ssl_ca_cert = dir->path().ToString() + "linked.pem";
  std::filesystem::create_symlink(aws_ca, config.ssl_ca_cert);
  ASSERT_AND_ASSIGN(auto linked, CreateOptions(config));
  check_ca(linked, config.ssl_ca_cert.c_str());

  config.ssl_ca_cert = dir->path().ToString();
  EXPECT_TRUE(CreateOptions(config).status().IsInvalid());

  config.ssl_ca_cert = aws_ca + "/invalid.pem";
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(CreateOptions(config).status()), ENOTDIR);

  config.ssl_ca_cert = dir->path().ToString() + "loop";
  std::filesystem::create_symlink("loop", config.ssl_ca_cert);
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(CreateOptions(config).status()), ELOOP);

  for (const auto* provider : {kCloudProviderAWS, kCloudProviderGCP}) {
    SCOPED_TRACE(provider);
    config.cloud_provider = provider;
    config.ssl_ca_cert = "/path/to/public.crt";
    ASSERT_AND_ASSIGN(auto legacy, CreateOptions(config));
    check_ca(legacy, "");

    config.ssl_ca_cert = dir->path().ToString() + "path/to/public.crt";
    EXPECT_TRUE(CreateOptions(config).status().IsInvalid());
  }
}

// Exercise the real SDK HTTP/error parser with controlled read and upload responses.
// Async server operations let teardown stop a failed test.
class S3ResponseServer {
  using Tcp = boost::asio::ip::tcp;
  using Response = boost::beast::http::response<boost::beast::http::string_body>;

  public:
  explicit S3ResponseServer(std::vector<Response> responses)
      : acceptor_(context_, {boost::asio::ip::address_v4::loopback(), 0}), responses_(std::move(responses)) {
    Accept();
    thread_ = std::thread([this] { context_.run(); });
  }

  ~S3ResponseServer() {
    context_.stop();
    thread_.join();
  }

  std::string endpoint() const { return "127.0.0.1:" + std::to_string(acceptor_.local_endpoint().port()); }
  size_t requests() const { return requests_.load(); }
  bool only_gets() const { return only_gets_.load(); }
  bool last_request_create_only() const { return last_request_create_only_.load(); }
  std::vector<std::string> TakePutBodies() {
    std::lock_guard lock(put_mutex_);
    return std::move(put_bodies_);
  }

  private:
  void Accept() {
    socket_ = std::make_unique<Tcp::socket>(context_);
    acceptor_.async_accept(*socket_, [this](const boost::system::error_code& error) {
      if (error) {
        return;
      }
      parser_ = std::make_unique<boost::beast::http::request_parser<boost::beast::http::string_body>>();
      parser_->body_limit(20 * 1024 * 1024);
      buffer_.consume(buffer_.size());
      boost::beast::http::async_read_header(
          *socket_, buffer_, *parser_, [this](const boost::system::error_code& read_error, size_t) {
            if (read_error) {
              return;
            }
            if (parser_->get()[boost::beast::http::field::expect] == "100-continue") {
              boost::beast::http::async_write(*socket_, continue_response_,
                                              [this](const boost::system::error_code& error, size_t) {
                                                if (!error) {
                                                  ReadBody();
                                                }
                                              });
            } else {
              ReadBody();
            }
          });
    });
  }

  void ReadBody() {
    boost::beast::http::async_read(*socket_, buffer_, *parser_, [this](const boost::system::error_code& error, size_t) {
      if (error) {
        return;
      }
      if (parser_->get().method() != boost::beast::http::verb::get) {
        only_gets_ = false;
      }
      if (parser_->get().method() == boost::beast::http::verb::put) {
        std::lock_guard lock(put_mutex_);
        put_bodies_.push_back(std::move(parser_->get().body()));
      }
      last_request_create_only_ = parser_->get()[boost::beast::http::field::if_none_match] == "*";
      const auto index = requests_.fetch_add(1);
      auto& response = responses_[std::min(index, responses_.size() - 1)];
      response.keep_alive(false);
      // An explicit length allows tests to send a deliberately truncated response.
      if (!response.has_content_length()) {
        response.prepare_payload();
      }
      boost::beast::http::async_write(*socket_, response, [this](const boost::system::error_code&, size_t) {
        boost::system::error_code ignored;
        socket_->close(ignored);
        Accept();
      });
    });
  }

  boost::asio::io_context context_;
  Tcp::acceptor acceptor_;
  std::unique_ptr<Tcp::socket> socket_;
  boost::beast::flat_buffer buffer_;
  std::unique_ptr<boost::beast::http::request_parser<boost::beast::http::string_body>> parser_;
  boost::beast::http::response<boost::beast::http::empty_body> continue_response_{boost::beast::http::status::continue_,
                                                                                  11};
  std::vector<Response> responses_;
  std::mutex put_mutex_;
  std::vector<std::string> put_bodies_;
  std::atomic<size_t> requests_{0};
  std::atomic<bool> only_gets_{true};
  std::atomic<bool> last_request_create_only_{false};
  std::thread thread_;
};

class S3ReadResponseTest : public S3UnitTest, public ::testing::WithParamInterface<bool> {
  protected:
  static void SetUpTestSuite() {
    S3UnitTest::SetUpTestSuite();
    std::atexit([] { (void)EnsureS3Finalized(); });
  }
};

TEST_F(S3UnitTest, ResponseStreamWritesDirectlyIntoCallerBuffer) {
  std::array<char, 10> guarded;
  guarded.fill('?');
  Aws::Utils::Stream::ResponseStream response(AwsWriteableStreamFactory(guarded.data() + 1, 8));
  auto& stream = response.GetUnderlyingStream();
  stream.write("ab", 2);
  ASSERT_TRUE(stream.good());
  EXPECT_EQ(std::string(guarded.data() + 1, 2), "ab");
  EXPECT_EQ(stream.tellp(), std::streampos(2));
  stream.write("cdefgh", 6);
  EXPECT_EQ(std::string(guarded.data() + 1, 8), "abcdefgh");
  EXPECT_EQ(stream.tellp(), std::streampos(8));
  stream.seekg(0);
  EXPECT_EQ(stream.get(), 'a');
  stream.unget();
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "abcdefgh");
  EXPECT_EQ(guarded.front(), '?');
  EXPECT_EQ(guarded.back(), '?');
}

TEST_F(S3UnitTest, ResponseStreamGrowsWithoutOverrunningCallerBuffer) {
  std::array<char, 6> guarded;
  guarded.fill('?');
  Aws::Utils::Stream::ResponseStream response(AwsWriteableStreamFactory(guarded.data() + 1, 4));
  auto& stream = response.GetUnderlyingStream();
  stream.write("ab", 2);
  EXPECT_EQ(stream.get(), 'a');
  EXPECT_EQ(stream.rdbuf()->in_avail(), 1);
  stream.write("cdef", 4);
  ASSERT_TRUE(stream.good());
  EXPECT_EQ(stream.tellp(), std::streampos(6));
  EXPECT_EQ(stream.tellg(), std::streampos(1));
  EXPECT_EQ(stream.rdbuf()->in_avail(), 5);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "bcdef");
  stream.seekg(0);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "abcdef");
  stream.seekg(0);
  stream.seekp(0);
  stream.write("err", 3);
  EXPECT_EQ(stream.tellp(), std::streampos(3));
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "err");
  EXPECT_EQ(guarded.front(), '?');
  EXPECT_EQ(guarded.back(), '?');
}

TEST_F(S3UnitTest, ResponseStreamRewindHidesPreviousResponseTail) {
  std::array<char, 64> data;
  data.fill('?');
  Aws::Utils::Stream::ResponseStream response(AwsWriteableStreamFactory(data.data(), data.size()));
  auto& stream = response.GetUnderlyingStream();
  stream.write("previous successful object bytes", 32);
  stream.seekg(0);
  stream.seekp(0);
  stream.write("<Error/>", 8);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "<Error/>");
  stream.seekg(9);
  EXPECT_TRUE(stream.fail());
  stream.clear();
  stream.seekp(-1);
  EXPECT_TRUE(stream.fail());
  stream.clear();
  stream.seekg(8);
  stream.seekp(0);
  stream.unget();
  EXPECT_TRUE(stream.fail());
}

TEST_P(S3ReadResponseTest, HeadNotFoundPreservesRequestIdAndErrno) {
  namespace http = boost::beast::http;
  http::response<http::string_body> response{http::status::not_found, 11};
  response.set("x-oss-request-id", "head-not-found-request-id");
  S3ResponseServer server({std::move(response)});
  auto options = S3Options::FromAccessKey("ak", "sk");
  options.region = "us-east-1";
  options.scheme = "http";
  options.endpoint_override = server.endpoint();
  options.use_crt = GetParam();
  options.connect_timeout = 2;
  options.request_timeout = 5;
  if (!GetParam()) {
    options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(0);
  }
  ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
  ASSERT_AND_ASSIGN(auto input, fs->OpenInputFile("bucket/object"));
  const auto check = [](const arrow::Status& status) {
    EXPECT_TRUE(status.IsIOError());
    EXPECT_EQ(arrow::internal::ErrnoFromStatus(status), ENOENT);
    EXPECT_NE(status.message().find("request_id:head-not-found-request-id"), std::string::npos) << status;
  };
  check(input->GetSize().status());
  auto* async_input = dynamic_cast<NonBlockingRandomAccessFile*>(input.get());
  ASSERT_EQ(async_input != nullptr, GetParam());
  if (async_input) {
    check(async_input->GetSizeAsync().result().status());
  }
  ASSERT_STATUS_OK(input->Close());
  check(fs->DeleteFile("bucket/object"));
}

TEST_P(S3ReadResponseTest, PreservesErrorsLargerThanReadBuffer) {
  namespace http = boost::beast::http;
  for (const auto& [http_status, code] :
       std::vector<std::pair<http::status, std::string>>{{http::status::not_found, "NoSuchKey"},
                                                         {http::status::forbidden, "AccessDenied"},
                                                         {http::status::service_unavailable, "SlowDown"}}) {
    SCOPED_TRACE(code);
    http::response<http::string_body> response{http_status, 11};
    response.set(http::field::content_type, "application/xml");
    response.body() = "<?xml version=\"1.0\"?><Error><Code>" + code +
                      "</Code><Message>original service diagnostic must survive a small read</Message></Error>";
    S3ResponseServer server({std::move(response)});
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.region = "us-east-1";
    options.scheme = "http";
    options.endpoint_override = server.endpoint();
    options.use_crt = GetParam();
    options.connect_timeout = 2;
    options.request_timeout = 5;
    if (!GetParam()) {
      options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(0);
    }
    ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
    ASSERT_AND_ASSIGN(auto input, fs->OpenInputFile("bucket/object"));
    std::array<uint8_t, 16> data;
    data.fill(0xa5);
    const auto result = input->ReadAt(0, data.size(), data.data());
    ASSERT_FALSE(result.ok());
    // Native CRT reports 503 using its own throttling diagnostic instead of
    // exposing the server XML. Preserve that diagnostic as well.
    const auto* diagnostic = GetParam() && http_status == http::status::service_unavailable
                                 ? "Response code indicates throttling"
                                 : "original service diagnostic";
    EXPECT_NE(result.status().message().find(diagnostic), std::string::npos);
    if (http_status == http::status::not_found) {
      const auto detail = ExtendStatusDetail::UnwrapStatus(result.status());
      ASSERT_NE(detail, nullptr);
      EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorNotFound);
    } else {
      const auto detail = ExtendStatusDetail::UnwrapStatus(result.status());
      ASSERT_NE(detail, nullptr);
      EXPECT_EQ(detail->code(), http_status == http::status::forbidden ? ExtendStatusCode::AwsErrorAccessDenied
                                                                       : ExtendStatusCode::StorageTransientThrottling);
    }
    EXPECT_TRUE(std::all_of(data.begin(), data.end(), [](uint8_t value) { return value == 0xa5; }));
    if (GetParam() && http_status == http::status::service_unavailable) {
      // The CRT read client retries throttling responses before returning the
      // final error. Do not couple this test to its default retry count.
      EXPECT_GT(server.requests(), 1);
    } else {
      EXPECT_EQ(server.requests(), 1);
    }
    EXPECT_TRUE(server.only_gets());
    ASSERT_STATUS_OK(input->Close());
  }
}

TEST_P(S3ReadResponseTest, RetriesErrorThenReadsIntoCallerBuffer) {
  namespace http = boost::beast::http;
  http::response<http::string_body> error{http::status::service_unavailable, 11};
  error.set(http::field::content_type, "application/xml");
  error.body() = "<?xml version=\"1.0\"?><Error><Code>SlowDown</Code><Message>Please retry this read</Message></Error>";
  http::response<http::string_body> success{http::status::partial_content, 11};
  success.set(http::field::etag, "\"4032af8d61035123906e58e067140cc5\"");
  success.set(http::field::content_range, "bytes 0-15/16");
  success.body() = "0123456789abcdef";
  S3ResponseServer server({std::move(error), std::move(success)});
  auto options = S3Options::FromAccessKey("ak", "sk");
  options.region = "us-east-1";
  options.scheme = "http";
  options.endpoint_override = server.endpoint();
  options.use_crt = GetParam();
  options.connect_timeout = 2;
  options.request_timeout = 5;
  if (!GetParam()) {
    options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(1);
  }
  ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
  ASSERT_AND_ASSIGN(auto input, fs->OpenInputFile("bucket/object"));
  std::array<char, 16> data{};
  data.fill('?');
  // Both clients retry internally: a single read must consume the 503 and then
  // return the successful response in the caller's buffer.
  ASSERT_AND_ASSIGN(const auto bytes_read, input->ReadAt(0, data.size(), data.data()));
  EXPECT_EQ(bytes_read, data.size());
  EXPECT_EQ(std::string(data.data(), data.size()), "0123456789abcdef");
  EXPECT_EQ(server.requests(), 2);
  EXPECT_TRUE(server.only_gets());
  ASSERT_STATUS_OK(input->Close());
}

TEST_P(S3ReadResponseTest, ReadsMultiplePartsAndPreservesLaterErrors) {
  if (!GetParam()) {
    GTEST_SKIP() << "Only native CRT splits a range into multiple requests";
  }
  namespace http = boost::beast::http;
  constexpr size_t part_size = 8 * 1024 * 1024;
  constexpr size_t total_size = part_size + 16;
  for (const bool fail_last_part : {false, true}) {
    SCOPED_TRACE(fail_last_part);
    http::response<http::string_body> first{http::status::partial_content, 11};
    first.set(http::field::etag, "\"4032af8d61035123906e58e067140cc5\"");
    first.set(http::field::content_range,
              "bytes 0-" + std::to_string(part_size - 1) + "/" + std::to_string(total_size));
    first.body() = std::string(part_size, 'a');
    http::response<http::string_body> last{fail_last_part ? http::status::not_found : http::status::partial_content,
                                           11};
    if (fail_last_part) {
      last.set(http::field::content_type, "application/xml");
      last.body() =
          "<?xml version=\"1.0\"?><Error><Code>NoSuchKey</Code><Message>object removed between parts</Message></Error>";
    } else {
      last.set(http::field::etag, "\"4032af8d61035123906e58e067140cc5\"");
      last.set(http::field::content_range, "bytes " + std::to_string(part_size) + "-" + std::to_string(total_size - 1) +
                                               "/" + std::to_string(total_size));
      last.body() = std::string(16, 'b');
    }
    S3ResponseServer server({std::move(first), std::move(last)});
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.region = "us-east-1";
    options.scheme = "http";
    options.endpoint_override = server.endpoint();
    options.use_crt = true;
    options.connect_timeout = 2;
    options.request_timeout = 5;
    ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
    ASSERT_AND_ASSIGN(auto input, fs->OpenInputFile("bucket/object"));
    std::vector<uint8_t> guarded(total_size + 2, 0xa5);
    auto* const data = guarded.data() + 1;
    const auto result = input->ReadAt(0, total_size, data);
    if (fail_last_part) {
      ASSERT_FALSE(result.ok());
      const auto detail = ExtendStatusDetail::UnwrapStatus(result.status());
      ASSERT_NE(detail, nullptr);
      EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorNotFound);
      EXPECT_NE(result.status().message().find("object removed between parts"), std::string::npos);
    } else {
      ASSERT_OK(result.status());
      EXPECT_EQ(*result, total_size);
    }
    // Failed reads do not promise valid output, but must never overrun it.
    if (!fail_last_part) {
      EXPECT_TRUE(std::all_of(data, data + part_size, [](uint8_t value) { return value == 'a'; }));
      EXPECT_TRUE(std::all_of(data + part_size, data + total_size, [](uint8_t value) { return value == 'b'; }));
    }
    EXPECT_EQ(guarded.front(), 0xa5);
    EXPECT_EQ(guarded.back(), 0xa5);
    EXPECT_EQ(server.requests(), 2);
    EXPECT_TRUE(server.only_gets());
    ASSERT_STATUS_OK(input->Close());
  }
}

INSTANTIATE_TEST_SUITE_P(SdkAndCrt, S3ReadResponseTest, ::testing::Bool());

static S3Options CrtUploadOptions(const S3ResponseServer& server) {
  auto options = S3Options::FromAccessKey("ak", "sk");
  options.region = "us-east-1";
  options.scheme = "http";
  options.endpoint_override = server.endpoint();
  options.cloud_provider = kCloudProviderAWS;
  options.use_crt = true;
  // Exercise the CRT output stream with native metadata operations disabled.
  options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(0);
  options.multi_part_upload_size = 5 * 1024 * 1024;
  return options;
}

TEST_F(S3UnitTest, ExistingOutputFactoriesSupportAsyncFlushAndAbort) {
  namespace http = boost::beast::http;
  S3ResponseServer server({http::response<http::string_body>{http::status::ok, 11}});
  arrow::StopSource stop;
  ASSERT_OK_AND_ASSIGN(auto executor, arrow::internal::ThreadPool::Make(1));
  ASSERT_OK_AND_ASSIGN(
      auto fs, S3FileSystem::Make(CrtUploadOptions(server), arrow::io::IOContext(executor.get(), stop.token())));
  ASSERT_OK_AND_ASSIGN(auto stream, fs->OpenOutputStream("bucket/abort", nullptr));
  auto async = std::dynamic_pointer_cast<AsyncOutputStream>(stream);
  ASSERT_NE(async, nullptr);
  ASSERT_OK(stream->Write("buffered", 8));
  ASSERT_OK(async->FlushAsync().status());
  ASSERT_OK(stream->Flush());
  auto aborted = async->AbortAsync();
  ASSERT_TRUE(aborted.Wait(5));
  ASSERT_OK(aborted.status());
  EXPECT_TRUE(stream->closed());

  ASSERT_OK_AND_ASSIGN(auto conditional, fs->OpenConditionalOutputStream("bucket/conditional", nullptr));
  ASSERT_NE(std::dynamic_pointer_cast<AsyncOutputStream>(conditional), nullptr);
  ASSERT_OK(conditional->Abort());
  for (const int64_t part_size : {-1LL, 0LL, 512LL * 1024 * 1024 + 1, 5LL * 1024 * 1024 * 1024}) {
    const auto status = fs->OpenOutputStreamWithUploadSize("bucket/key", nullptr, part_size).status();
    EXPECT_TRUE(status.IsInvalid()) << status;
  }
  ASSERT_OK_AND_ASSIGN(auto sized, fs->OpenOutputStreamWithUploadSize("bucket/cancel", nullptr, 6 * 1024 * 1024));
  ASSERT_NE(std::dynamic_pointer_cast<AsyncOutputStream>(sized), nullptr);
  ASSERT_OK(sized->Write(arrow::Buffer::FromString("data")));
  stop.RequestStop();
  auto closed = sized->CloseAsync();
  ASSERT_TRUE(closed.Wait(5));
  EXPECT_TRUE(closed.status().IsCancelled());
  EXPECT_EQ(server.requests(), 0);
  ASSERT_OK_AND_ASSIGN(const auto metrics, fs->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetMultiPartUploadCreated(), 0);
  EXPECT_EQ(metrics->GetWriteCount(), 0);
}

TEST_F(S3UnitTest, SinglePutBelowPartSizeAndMultipartAtBoundary) {
  namespace http = boost::beast::http;
  using Response = http::response<http::string_body>;
  constexpr int part_size = 10 * 1024 * 1024;
  ASSERT_OK_AND_ASSIGN(auto executor, arrow::internal::ThreadPool::Make(1));
  for (const int size : {0, 4, part_size - 1, part_size, part_size + 1}) {
    SCOPED_TRACE(size);
    const bool multipart = size >= part_size;
    const int puts = size > part_size ? 2 : 1;
    Response ok{http::status::ok, 11};
    ok.set(http::field::etag, "\"etag\"");
    const size_t request_count = puts + (multipart ? 2 : 0);
    std::vector<Response> responses(request_count, ok);
    if (multipart) {
      responses.front().body() =
          "<InitiateMultipartUploadResult><UploadId>id</UploadId></InitiateMultipartUploadResult>";
      responses.back().body() = "<CompleteMultipartUploadResult><ETag>etag</ETag></CompleteMultipartUploadResult>";
    }
    S3ResponseServer server(std::move(responses));
    arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
    ASSERT_OK_AND_ASSIGN(auto fs,
                         S3FileSystem::Make(CrtUploadOptions(server), arrow::io::IOContext(&pool, executor.get())));
    const auto condition = arrow::key_value_metadata({"If-None-Match"}, {"*"});
    ASSERT_OK_AND_ASSIGN(auto stream, fs->OpenOutputStreamWithUploadSize("bucket/object", condition, part_size));
    EXPECT_EQ(pool.num_allocations(), 0);
    std::string expected(size, 'c');
    if (size == 4) {
      ASSERT_OK(stream->Write(arrow::Buffer::FromString(expected)));
    } else if (size > 0) {
      std::string prefix = "ab";
      expected.replace(0, prefix.size(), prefix);
      ASSERT_OK(stream->Write(arrow::Buffer::Wrap(prefix.data(), prefix.size())));
      ASSERT_OK(stream->Flush());
      prefix[0] = 'x';
      ASSERT_OK(stream->Write(expected.data() + prefix.size(), expected.size() - prefix.size()));
    }
    EXPECT_EQ(pool.bytes_allocated(), size > 0 && !multipart ? part_size : 0);
    ASSERT_OK_AND_ASSIGN(const auto position, stream->Tell());
    EXPECT_EQ(position, size);
    ASSERT_OK(stream->CloseAsync().status());
    EXPECT_EQ(pool.num_allocations(), size > 0 ? 1 : 0);
    EXPECT_EQ(pool.bytes_allocated(), 0);
    ASSERT_OK_AND_ASSIGN(const auto metrics, fs->GetMetrics(kOriginMetricsSource));
    ASSERT_NE(metrics, nullptr);
    EXPECT_EQ(metrics->GetMultiPartUploadCreated(), multipart ? 1 : 0);
    EXPECT_EQ(metrics->GetMultiPartUploadFinished(), multipart ? 1 : 0);
    EXPECT_EQ(metrics->GetWriteCount(), puts);
    EXPECT_EQ(metrics->GetWriteBytes(), size);
    EXPECT_EQ(metrics->GetFailedCount(), 0);
    EXPECT_EQ(server.requests(), request_count);
    // The condition must reach PutObject or CompleteMultipartUpload, whichever publishes the object.
    EXPECT_TRUE(server.last_request_create_only());
    auto bodies = server.TakePutBodies();
    ASSERT_EQ(bodies.size(), puts);
    // The one-byte tail may arrive before the first part.
    if (puts == 2 && bodies.front().size() == 1) {
      std::swap(bodies.front(), bodies.back());
    }
    EXPECT_EQ(expected.compare(0, part_size, bodies.front()), 0);
    if (puts == 2) {
      EXPECT_EQ(bodies.back(), "c");
    }
  }
}

TEST_F(S3UnitTest, FailedMultipartCreationCountsAttemptAndFailure) {
  namespace http = boost::beast::http;
  http::response<http::string_body> denied{http::status::forbidden, 11};
  denied.body() = "<Error><Code>AccessDenied</Code></Error>";
  S3ResponseServer server({std::move(denied)});
  const auto options = CrtUploadOptions(server);
  ASSERT_OK_AND_ASSIGN(auto executor, arrow::internal::ThreadPool::Make(1));
  ASSERT_OK_AND_ASSIGN(auto fs, S3FileSystem::Make(options, arrow::io::IOContext(executor.get())));
  ASSERT_OK_AND_ASSIGN(auto stream, fs->OpenOutputStream("bucket/object", nullptr));
  auto status = stream->Write(arrow::Buffer::FromString(std::string(options.multi_part_upload_size, 'a')));
  if (status.ok()) {
    status = stream->CloseAsync().status();
  }
  EXPECT_FALSE(status.ok());
  ASSERT_OK_AND_ASSIGN(const auto metrics, fs->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);
  EXPECT_EQ(metrics->GetMultiPartUploadCreated(), 1);
  EXPECT_EQ(metrics->GetMultiPartUploadFinished(), 0);
  EXPECT_EQ(metrics->GetWriteCount(), 0);
  EXPECT_EQ(metrics->GetWriteBytes(), 0);
  EXPECT_EQ(metrics->GetFailedCount(), 1);
}

TEST_F(S3UnitTest, UploadErrorsPreserveServiceDetails) {
  namespace http = boost::beast::http;
  for (const auto& [http_status, code, expected] :
       {std::tuple{http::status::forbidden, "AccessDenied", ExtendStatusCode::AwsErrorAccessDenied},
        std::tuple{http::status::conflict, "ConditionalRequestConflict", ExtendStatusCode::AwsErrorConflict},
        std::tuple{http::status::precondition_failed, "PreconditionFailed",
                   ExtendStatusCode::AwsErrorPreConditionFailed},
        std::tuple{http::status::conflict, "", ExtendStatusCode::AwsErrorConflict},
        std::tuple{http::status::precondition_failed, "", ExtendStatusCode::AwsErrorPreConditionFailed}}) {
    SCOPED_TRACE(::testing::Message() << "HTTP " << static_cast<int>(http_status) << " code=" << code);
    http::response<http::string_body> response{http_status, 11};
    response.set("x-amz-request-id", "upload-request-id");
    if (*code) {
      response.set(http::field::content_type, "application/xml");
      response.body() = std::string("<Error><Code>") + code + "</Code><Message>upload rejected</Message></Error>";
    }
    S3ResponseServer server({std::move(response)});
    auto options = CrtUploadOptions(server);
    options.connect_timeout = 2;
    options.request_timeout = 5;
    ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
    ASSERT_AND_ASSIGN(auto stream, fs->OpenConditionalOutputStream("bucket/object", nullptr));
    ASSERT_STATUS_OK(stream->Write(arrow::Buffer::FromString("data")));
    const auto status = stream->CloseAsync().status();
    ASSERT_FALSE(status.ok());
    const auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr) << status;
    EXPECT_EQ(detail->code(), expected);
    EXPECT_NE(status.message().find("upload-request-id"), std::string::npos);
    if (*code) {
      EXPECT_NE(status.message().find("upload rejected"), std::string::npos);
    }
    ASSERT_AND_ASSIGN(auto metrics, fs->GetMetrics(kOriginMetricsSource));
    EXPECT_EQ(metrics->GetFailedCount(), 1);
    EXPECT_EQ(server.requests(), 1);
    EXPECT_TRUE(server.last_request_create_only());
    ASSERT_STATUS_OK(stream->Abort());
  }
}

TEST_F(S3UnitTest, TruncatedUploadResponseIsNotSuccess) {
  namespace http = boost::beast::http;
  http::response<http::string_body> response{http::status::ok, 11};
  response.content_length(100);
  response.body() = "incomplete";
  S3ResponseServer server({std::move(response)});
  auto options = S3Options::FromAccessKey("ak", "sk");
  options.region = "us-east-1";
  options.scheme = "http";
  options.endpoint_override = server.endpoint();
  options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(0);
  options.connect_timeout = 2;
  options.request_timeout = 5;
  ASSERT_AND_ASSIGN(auto fs, S3FileSystem::Make(options));
  ASSERT_AND_ASSIGN(auto stream, fs->OpenOutputStream("bucket/object", nullptr));
  ASSERT_STATUS_OK(stream->Write(arrow::Buffer::FromString("data")));
  const auto status = stream->CloseAsync().status();
  ASSERT_FALSE(status.ok());
  const auto detail = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(detail, nullptr) << status;
  EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientNetwork);
  ASSERT_STATUS_OK(stream->Abort());
}

TEST_F(S3UnitTest, MultipartCompletionErrorCountsFailure) {
  namespace http = boost::beast::http;
  http::response<http::string_body> response{http::status::ok, 11};
  response.set(http::field::content_type, "application/xml");
  response.body() = "<Error><Code>AccessDenied</Code><Message>completion rejected</Message></Error>";
  S3ResponseServer server({std::move(response)});
  auto options = S3Options::FromAccessKey("ak", "sk");
  options.region = "us-east-1";
  options.scheme = "http";
  options.endpoint_override = server.endpoint();
  options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(0);
  options.connect_timeout = 2;
  options.request_timeout = 5;
  ASSERT_AND_ASSIGN(auto holder, ClientBuilder<S3Client>(options).BuildClient());
  ASSERT_AND_ASSIGN(auto client, holder->Lock());
  Aws::S3::Model::CompleteMultipartUploadRequest request;
  request.SetBucket("bucket");
  request.SetKey("object");
  request.SetUploadId("upload-id");
  const auto outcome = client->CompleteMultipartUploadWithErrorFixup(std::move(request));
  ASSERT_FALSE(outcome.IsSuccess());
  EXPECT_EQ(outcome.GetError().GetErrorType(), Aws::S3::S3Errors::ACCESS_DENIED);
  EXPECT_NE(outcome.GetError().GetMessage().find("completion rejected"), Aws::String::npos);
  EXPECT_EQ(client->GetMetrics()->GetFailedCount(), 1);
  EXPECT_EQ(client->GetMetrics()->GetMultiPartUploadFinished(), 1);
  EXPECT_EQ(server.requests(), 1);
}

TEST_F(S3UnitTest, TestExtendErrorInFs) {
  Aws::Client::AWSError<Aws::S3::S3Errors> test_err(Aws::S3::S3Errors::NO_SUCH_UPLOAD,
                                                    Aws::Client::RetryableType::NOT_RETRYABLE, "AwsErrorNoSuchUpload",
                                                    "Just for test");

  auto status = fs::internal::ErrorToStatus("test", test_err);
  ASSERT_STATUS_NOT_OK(status);
  auto extend_status = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(extend_status, nullptr);
  ASSERT_EQ(extend_status->code(), ExtendStatusCode::AwsErrorNoSuchUpload);
  ASSERT_TRUE(status.ToString().find(extend_status->ToString()) != std::string::npos);
}

TEST(S3ErrorRequestIdTest, SDKRequestId) {
  Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::ACCESS_DENIED, false);
  error.SetResponseCode(Aws::Http::HttpResponseCode::FORBIDDEN);
  error.SetMessage("No response body.");
  error.SetRequestId("sdk-request-id");
  error.SetResponseHeaders({{"x-cos-request-id", "header-request-id"}, {"a-request-id", "generic-request-id"}});
  const auto status = fs::internal::ErrorToStatus("HeadObject", error);
  EXPECT_TRUE(status.IsIOError());
  EXPECT_NE(status.ToString().find("request_id:sdk-request-id"), std::string::npos);
  EXPECT_EQ(status.ToString().find("header-request-id"), std::string::npos);
  EXPECT_EQ(status.ToString().find("generic-request-id"), std::string::npos);
}

TEST(S3ErrorRequestIdTest, RequestIdFromResponseHeaders) {
  for (const auto& header :
       {"x-amz-request-id", "x-cos-request-id", "x-oss-request-id", "x-obs-request-id", "x-tos-request-id",
        "x-guploader-uploadid", "X-Cos-Request-Id", "X-Tos-Request-Id", "X-GUploader-UploadID"}) {
    SCOPED_TRACE(header);
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::ACCESS_DENIED, false);
    error.SetResponseCode(Aws::Http::HttpResponseCode::FORBIDDEN);
    error.SetMessage("No response body.");
    error.SetResponseHeaders({{header, "server-request-id"}, {"authorization", "must-not-be-logged"}});
    const auto status = fs::internal::ErrorToStatus("HeadObject", error);
    EXPECT_NE(status.ToString().find("request_id:server-request-id"), std::string::npos);
    EXPECT_EQ(status.ToString().find("must-not-be-logged"), std::string::npos);
  }
}

TEST(S3ErrorRequestIdTest, KnownHeaderTakesPriorityOverGeneric) {
  for (const auto& header : {"x-amz-request-id", "x-cos-request-id", "x-oss-request-id", "x-obs-request-id",
                             "x-tos-request-id", "x-ms-request-id", "X-GUploader-UploadID"}) {
    SCOPED_TRACE(header);
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::ACCESS_DENIED, false);
    error.SetResponseHeaders(
        {{"a-request-id", "generic-first"}, {header, "provider-request-id"}, {"z-request-id", "generic-last"}});
    const auto status = fs::internal::ErrorToStatus("HeadObject", error);
    EXPECT_NE(status.ToString().find("request_id:provider-request-id"), std::string::npos);
    EXPECT_EQ(status.ToString().find("generic-first"), std::string::npos);
    EXPECT_EQ(status.ToString().find("generic-last"), std::string::npos);
  }
}

TEST(S3ErrorRequestIdTest, GenericRequestIdHeader) {
  for (const auto& header : {"x-request-id", "x-provider-request-id", "X-Provider-Request-ID"}) {
    SCOPED_TRACE(header);
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::UNKNOWN, false);
    error.SetResponseCode(Aws::Http::HttpResponseCode::NOT_FOUND);
    error.SetMessage("No response body.");
    error.SetResponseHeaders({{"a-request-id", ""},
                              {"x-cos-request-id", ""},
                              {header, "fallback-request-id"},
                              {"authorization", "must-not-be-logged"},
                              {"client-request-id", "bare-client-echo"},
                              {"a-client-request-id", "prefixed-client-echo"},
                              {"x-request-id-extra", "not-a-request-id"}});
    const auto status = fs::internal::ErrorToStatus("HeadObject", error);
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.ToString().find("request_id:fallback-request-id"), std::string::npos);
    EXPECT_EQ(status.ToString().find("must-not-be-logged"), std::string::npos);
    EXPECT_EQ(status.ToString().find("not-a-request-id"), std::string::npos);
    EXPECT_EQ(status.ToString().find("client-echo"), std::string::npos);
  }
}

TEST(S3ErrorRequestIdTest, MissingRequestId) {
  Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::ACCESS_DENIED, false);
  error.SetResponseCode(Aws::Http::HttpResponseCode::FORBIDDEN);
  error.SetMessage("No response body.");
  error.SetResponseHeaders({{"x-cos-request-id", ""},
                            {"x-provider-request-id", ""},
                            {"x-request-id-extra", "not-a-request-id"},
                            {"X-Ms-Client-Request-Id", "azure-client-echo"},
                            {"content-type", "application/xml"}});
  const auto status = fs::internal::ErrorToStatus("HeadObject", error);
  EXPECT_NE(status.ToString().find("No response body."), std::string::npos);
  EXPECT_EQ(status.ToString().find("request_id:"), std::string::npos);
}

TEST(S3ErrorRequestIdTest, ClientErrorWithoutResponse) {
  Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::NETWORK_CONNECTION, true);
  error.SetMessage("Connection timed out");
  const auto status = fs::internal::ErrorToStatus("GetObject", error);
  EXPECT_NE(status.ToString().find("Connection timed out"), std::string::npos);
  EXPECT_EQ(status.ToString().find("request_id:"), std::string::npos);
}

TEST_F(S3UnitTest, TestErrorToStatusPermanentVsTransient) {
  // NoSuchKey: permanent, tagged AwsErrorNotFound.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::NO_SUCH_KEY, Aws::Client::RetryableType::NOT_RETRYABLE, "NoSuchKey", "object gone");
    auto status = fs::internal::ErrorToStatus("test", error);
    ASSERT_STATUS_NOT_OK(status);
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorNotFound);
  }
  // AccessDenied: permanent, tagged AwsErrorAccessDenied.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
    auto status = fs::internal::ErrorToStatus("test", error);
    ASSERT_STATUS_NOT_OK(status);
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorAccessDenied);
  }
  // A recognized error type the SDK judged non-retryable: tagged permanent.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::VALIDATION, Aws::Client::RetryableType::NOT_RETRYABLE, "ValidationError", "bad request");
    auto status = fs::internal::ErrorToStatus("test", error);
    ASSERT_STATUS_NOT_OK(status);
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorNonRetryable);
  }
  // MinIO-style SlowDown: arrives as UNKNOWN + non-retryable, but it is a
  // genuine transient (rate limiting), so it must carry retryable throttling
  // detail instead of being tagged permanent.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "SlowDown", "rate limited");
    auto status = fs::internal::ErrorToStatus("test", error);
    ASSERT_STATUS_NOT_OK(status);
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientThrottling);
    EXPECT_TRUE(detail->retryable());
  }
  // Recognized retryable transient: explicit retryable throttling detail.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::SLOW_DOWN, Aws::Client::RetryableType::RETRYABLE_THROTTLING, "SlowDown", "rate limited");
    auto status = fs::internal::ErrorToStatus("test", error);
    ASSERT_STATUS_NOT_OK(status);
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::StorageTransientThrottling);
    EXPECT_TRUE(detail->retryable());
  }
}

TEST_F(S3UnitTest, TestSignRequest) {
  // GET
  {
    Aws::Http::URI uri("https://storage.googleapis.com/my-bucket/my-object");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_GET);

    bool ok = auth_signer::googv4::SignRequest(request, "GOOGACCESSKEY", "SECRET");
    ASSERT_TRUE(ok);
    EXPECT_TRUE(request->HasHeader("Authorization"));
    auto auth = request->GetHeaderValue("Authorization");
    EXPECT_NE(std::string(auth).find("GOOG4-HMAC-SHA256"), std::string::npos);
    EXPECT_TRUE(request->HasHeader("x-goog-date"));
    EXPECT_TRUE(request->HasHeader("x-goog-content-sha256"));
  }

  // POST
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_POST);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    EXPECT_NE(std::string(request->GetHeaderValue("Authorization")).find("GOOG4-HMAC-SHA256"), std::string::npos);
  }

  // PUT
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_PUT);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    EXPECT_NE(std::string(request->GetHeaderValue("Authorization")).find("GOOG4-HMAC-SHA256"), std::string::npos);
  }

  // DELETE
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_DELETE);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    EXPECT_NE(std::string(request->GetHeaderValue("Authorization")).find("GOOG4-HMAC-SHA256"), std::string::npos);
  }

  // HEAD
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_HEAD);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    EXPECT_NE(std::string(request->GetHeaderValue("Authorization")).find("GOOG4-HMAC-SHA256"), std::string::npos);
  }

  // Empty body uses empty SHA256
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_GET);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    auto content_sha = std::string(request->GetHeaderValue("x-goog-content-sha256"));
    EXPECT_EQ(content_sha, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  }

  // With body stream
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_PUT);
    auto body = Aws::MakeShared<Aws::StringStream>("test");
    (*body) << "hello world";
    request->AddContentBody(body);

    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    auto content_sha = std::string(request->GetHeaderValue("x-goog-content-sha256"));
    EXPECT_NE(content_sha, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_FALSE(content_sha.empty());
  }

  // With query params
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key?param_b=2&param_a=1");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_GET);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    EXPECT_TRUE(request->HasHeader("Authorization"));
  }

  // With multiple headers — verify SignedHeaders present
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_GET);
    request->SetHeaderValue("x-custom-header", "value1");
    request->SetHeaderValue("x-another-header", "value2");

    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "AK", "SK"));
    auto auth = std::string(request->GetHeaderValue("Authorization"));
    EXPECT_NE(auth.find("SignedHeaders="), std::string::npos);
  }

  // Credential scope format
  {
    Aws::Http::URI uri("https://storage.googleapis.com/bucket/key");
    auto request =
        Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>("test", uri, Aws::Http::HttpMethod::HTTP_GET);
    ASSERT_TRUE(auth_signer::googv4::SignRequest(request, "MYACCESSKEY", "MYSECRETKEY"));
    auto auth = std::string(request->GetHeaderValue("Authorization"));
    EXPECT_NE(auth.find("Credential=MYACCESSKEY/"), std::string::npos);
    EXPECT_NE(auth.find("/auto/storage/goog4_request"), std::string::npos);
    EXPECT_NE(auth.find("Signature="), std::string::npos);
  }
}

TEST_F(S3UnitTest, TestS3Options) {
  // Defaults
  {
    auto options = S3Options::Defaults();
    EXPECT_EQ(options.credentials_kind, S3CredentialsKind::Default);
    EXPECT_NE(options.credentials_provider, nullptr);
  }

  // Anonymous
  {
    auto options = S3Options::Anonymous();
    EXPECT_EQ(options.credentials_kind, S3CredentialsKind::Anonymous);
    EXPECT_NE(options.credentials_provider, nullptr);
  }

  // FromAccessKey with token
  {
    auto options = S3Options::FromAccessKey("myak", "mysk", "mytoken");
    EXPECT_EQ(options.credentials_kind, S3CredentialsKind::Explicit);
    EXPECT_EQ(options.GetAccessKey(), "myak");
    EXPECT_EQ(options.GetSecretKey(), "mysk");
    EXPECT_EQ(options.GetSessionToken(), "mytoken");
  }

  // FromAccessKey without token
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    EXPECT_EQ(options.credentials_kind, S3CredentialsKind::Explicit);
    EXPECT_EQ(options.GetAccessKey(), "ak");
    EXPECT_EQ(options.GetSecretKey(), "sk");
    EXPECT_EQ(options.GetSessionToken(), "");
  }

  // FromUri — bucket and path
  {
    std::string out_path;
    auto result = S3Options::FromUri("s3://mybucket/some/path?region=us-east-1", &out_path);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(out_path, "mybucket/some/path");
  }

  // FromUri — bucket only
  {
    std::string out_path;
    auto result = S3Options::FromUri("s3://mybucket?region=us-east-1", &out_path);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(out_path, "mybucket");
  }

  // FromUri — empty
  {
    std::string out_path;
    auto result = S3Options::FromUri("s3://", &out_path);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(out_path, "");
  }

  // FromUri — query params (region + scheme)
  {
    std::string out_path;
    auto result = S3Options::FromUri("s3://mybucket/path?region=us-west-2&scheme=http", &out_path);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->region, "us-west-2");
    EXPECT_EQ(result->scheme, "http");
  }

  // FromUri — endpoint_override
  {
    auto result = S3Options::FromUri("s3://mybucket?endpoint_override=localhost:9000&region=us-east-1");
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->endpoint_override, "localhost:9000");
  }

  // FromUri — allow_bucket_creation
  {
    auto result = S3Options::FromUri("s3://mybucket?allow_bucket_creation=true&region=us-east-1");
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_TRUE(result->allow_bucket_creation);
  }

  // FromUri — bad param
  {
    auto result = S3Options::FromUri("s3://mybucket?bad_param=x&region=us-east-1");
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.status().ToString().find("Unexpected query parameter"), std::string::npos);
  }

  // FromUri — credentials in URI
  {
    auto result = S3Options::FromUri("s3://user:pass@mybucket/path?region=us-east-1");
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->GetAccessKey(), "user");
    EXPECT_EQ(result->GetSecretKey(), "pass");
    EXPECT_EQ(result->credentials_kind, S3CredentialsKind::Explicit);
  }

  // Equals
  {
    auto opt1 = S3Options::FromAccessKey("ak", "sk");
    auto opt2 = S3Options::FromAccessKey("ak", "sk");
    EXPECT_TRUE(opt1.Equals(opt2));

    auto opt3 = S3Options::FromAccessKey("ak", "sk2");
    EXPECT_FALSE(opt1.Equals(opt3));
  }

  // S3ProxyOptions::Equals
  {
    S3ProxyOptions p1;
    p1.scheme = "http";
    p1.host = "proxy.example.com";
    p1.port = 8080;
    p1.username = "user";
    p1.password = "pass";

    S3ProxyOptions p2 = p1;
    EXPECT_TRUE(p1.Equals(p2));

    p2.port = 9090;
    EXPECT_FALSE(p1.Equals(p2));
  }

  // ResolveS3BucketRegion
  {
    EXPECT_FALSE(ResolveS3BucketRegion("").ok());
    EXPECT_FALSE(ResolveS3BucketRegion("valid-bucket").ok());
  }
}

TEST_F(S3UnitTest, TestS3RetryStrategy) {
  // Default strategy
  {
    auto strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(3);
    ASSERT_NE(strategy, nullptr);
  }

  // Standard strategy
  {
    auto strategy = S3RetryStrategy::GetAwsStandardRetryStrategy(3);
    ASSERT_NE(strategy, nullptr);
  }

  // ShouldRetry + CalculateDelay
  {
    auto strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(3);
    S3RetryStrategy::AWSErrorDetail detail;
    detail.error_type = static_cast<int>(Aws::Client::CoreErrors::NETWORK_CONNECTION);
    detail.message = "Connection reset";
    detail.exception_name = "NetworkConnection";
    detail.should_retry = true;

    EXPECT_TRUE(strategy->ShouldRetry(detail, 0));
    EXPECT_GE(strategy->CalculateDelayBeforeNextRetry(detail, 0), 0);
  }
}

TEST_F(S3UnitTest, TestDetectS3Backend) {
  {
    Aws::Http::HeaderValueCollection headers;
    headers["server"] = "AmazonS3";
    EXPECT_EQ(fs::internal::DetectS3Backend(headers), fs::internal::S3Backend::Amazon);
  }
  {
    Aws::Http::HeaderValueCollection headers;
    headers["server"] = "MinIO";
    EXPECT_EQ(fs::internal::DetectS3Backend(headers), fs::internal::S3Backend::Minio);
  }
  {
    Aws::Http::HeaderValueCollection headers;
    headers["server"] = "SomeOtherServer";
    EXPECT_EQ(fs::internal::DetectS3Backend(headers), fs::internal::S3Backend::Other);
  }
  {
    Aws::Http::HeaderValueCollection headers;
    EXPECT_EQ(fs::internal::DetectS3Backend(headers), fs::internal::S3Backend::Other);
  }
}

TEST_F(S3UnitTest, TestIsConnectError) {
  // Retryable network error
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(Aws::Client::CoreErrors::NETWORK_CONNECTION, true);
    EXPECT_TRUE(fs::internal::IsConnectError(error));
  }
  // SlowDown
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(
        Aws::Client::CoreErrors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "SlowDown", "rate limited");
    EXPECT_TRUE(fs::internal::IsConnectError(error));
  }
  // SlowDownWrite
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(
        Aws::Client::CoreErrors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "SlowDownWrite", "rate limited");
    EXPECT_TRUE(fs::internal::IsConnectError(error));
  }
  // XMinioServerNotInitialized
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(Aws::Client::CoreErrors::UNKNOWN,
                                                         Aws::Client::RetryableType::NOT_RETRYABLE,
                                                         "XMinioServerNotInitialized", "Server not initialized");
    EXPECT_TRUE(fs::internal::IsConnectError(error));
  }
  // Non-retryable access denied
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(
        Aws::Client::CoreErrors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
    EXPECT_FALSE(fs::internal::IsConnectError(error));
  }
}

TEST_F(S3UnitTest, TestS3ErrorClassification) {
  // IsNotFound — bucket
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::NO_SUCH_BUCKET, Aws::Client::RetryableType::NOT_RETRYABLE, "NoSuchBucket", "not found");
    EXPECT_TRUE(fs::internal::IsNotFound(error));
  }
  // IsNotFound — resource
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::RESOURCE_NOT_FOUND,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "ResourceNotFound",
                                                   "not found");
    EXPECT_TRUE(fs::internal::IsNotFound(error));
  }
  // IsNotFound — false
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
    EXPECT_FALSE(fs::internal::IsNotFound(error));
  }
  // IsAlreadyExists — BUCKET_ALREADY_EXISTS
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::BUCKET_ALREADY_EXISTS,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "BucketAlreadyExists",
                                                   "already exists");
    EXPECT_TRUE(fs::internal::IsAlreadyExists(error));
  }
  // IsAlreadyExists — BUCKET_ALREADY_OWNED_BY_YOU
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::BUCKET_ALREADY_OWNED_BY_YOU,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "BucketAlreadyOwnedByYou",
                                                   "owned");
    EXPECT_TRUE(fs::internal::IsAlreadyExists(error));
  }
}

TEST_F(S3UnitTest, TestS3ErrorToString) {
  EXPECT_EQ(fs::internal::S3ErrorToString(Aws::S3::S3Errors::NO_SUCH_BUCKET), "NO_SUCH_BUCKET");
  EXPECT_EQ(fs::internal::S3ErrorToString(Aws::S3::S3Errors::NO_SUCH_KEY), "NO_SUCH_KEY");
  EXPECT_EQ(fs::internal::S3ErrorToString(Aws::S3::S3Errors::ACCESS_DENIED), "ACCESS_DENIED");
  EXPECT_EQ(fs::internal::S3ErrorToString(Aws::S3::S3Errors::BUCKET_ALREADY_EXISTS), "BUCKET_ALREADY_EXISTS");

  // Unknown error code
  {
    auto unknown_error = static_cast<Aws::S3::S3Errors>(9999);
    auto result = fs::internal::S3ErrorToString(unknown_error);
    EXPECT_NE(result.find("[code "), std::string::npos);
  }
}

TEST_F(S3UnitTest, TestErrorToStatus) {
  auto AssertRetryableCode = [](const arrow::Status& status, ExtendStatusCode expected_code) {
    ASSERT_FALSE(status.ok());
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), expected_code);
    EXPECT_TRUE(detail->retryable());
  };

  auto AssertNonRetryable = [](const arrow::Status& status) {
    ASSERT_FALSE(status.ok());
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    if (detail) {
      EXPECT_FALSE(detail->retryable());
    }
  };

  // NO_SUCH_UPLOAD
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::NO_SUCH_UPLOAD,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "NoSuchUpload",
                                                   "Upload not found");
    auto status = fs::internal::ErrorToStatus("test_prefix", "CompleteMultipart", error);
    AssertRetryableCode(status, ExtendStatusCode::AwsErrorNoSuchUpload);
  }

  // AWS SDK retryable error
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::INTERNAL_FAILURE, Aws::Client::RetryableType::RETRYABLE, "InternalFailure", "retryable");
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientNetwork);
  }

  // NETWORK_CONNECTION
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::NETWORK_CONNECTION,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "NetworkConnection",
                                                   "network");
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientNetwork);
  }

  // REQUEST_TIMEOUT
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::REQUEST_TIMEOUT, Aws::Client::RetryableType::NOT_RETRYABLE, "RequestTimeout", "timeout");
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientTimeout);
  }

  // HTTP 408
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "RequestTimeout", "timeout");
    error.SetResponseCode(Aws::Http::HttpResponseCode::REQUEST_TIMEOUT);
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientTimeout);
  }

  // HTTP 429 from S3-compatible backends may arrive as UNKNOWN.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "TooManyRequests", "rate limited");
    error.SetResponseCode(Aws::Http::HttpResponseCode::TOO_MANY_REQUESTS);
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientThrottling);
  }

  // SLOW_DOWN
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::SLOW_DOWN,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "SlowDown", "slow");
    auto status = fs::internal::ErrorToStatus("prefix", "PutObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientThrottling);
  }

  // THROTTLING
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::THROTTLING, Aws::Client::RetryableType::NOT_RETRYABLE, "Throttling", "throttled");
    auto status = fs::internal::ErrorToStatus("prefix", "PutObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientThrottling);
  }

  // MinIO SlowDown
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::UNKNOWN,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "SlowDown", "slow");
    auto status = fs::internal::ErrorToStatus("prefix", "PutObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientThrottling);
  }

  // MinIO SlowDownWrite
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::UNKNOWN,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "SlowDownWrite", "slow");
    auto status = fs::internal::ErrorToStatus("prefix", "PutObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientThrottling);
  }

  // SERVICE_UNAVAILABLE
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::SERVICE_UNAVAILABLE,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "ServiceUnavailable",
                                                   "unavailable");
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientService);
  }

  // HTTP 500
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "InternalError", "internal");
    error.SetResponseCode(Aws::Http::HttpResponseCode::INTERNAL_SERVER_ERROR);
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientService);
  }

  // HTTP 502
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "BadGateway", "bad gateway");
    error.SetResponseCode(Aws::Http::HttpResponseCode::BAD_GATEWAY);
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientService);
  }

  // HTTP 503
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "ServiceUnavailable", "unavailable");
    error.SetResponseCode(Aws::Http::HttpResponseCode::SERVICE_UNAVAILABLE);
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientService);
  }

  // HTTP 504
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "GatewayTimeout", "gateway timeout");
    error.SetResponseCode(Aws::Http::HttpResponseCode::GATEWAY_TIMEOUT);
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientService);
  }

  // XMinioServerNotInitialized
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::UNKNOWN,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE,
                                                   "XMinioServerNotInitialized", "server not initialized");
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertRetryableCode(status, ExtendStatusCode::StorageTransientService);
  }

  // PRECONDITION_FAILED
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::UNKNOWN,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "PreconditionFailed",
                                                   "condition failed");
    error.SetResponseCode(Aws::Http::HttpResponseCode::PRECONDITION_FAILED);
    auto status = fs::internal::ErrorToStatus("prefix", "PutObject", error);
    ASSERT_FALSE(status.ok());
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorPreConditionFailed);
    EXPECT_FALSE(detail->retryable());
  }

  // CONFLICT
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(Aws::S3::S3Errors::UNKNOWN,
                                                   Aws::Client::RetryableType::NOT_RETRYABLE, "Conflict", "conflict");
    error.SetResponseCode(Aws::Http::HttpResponseCode::CONFLICT);
    auto status = fs::internal::ErrorToStatus("prefix", "PutObject", error);
    ASSERT_FALSE(status.ok());
    auto detail = ExtendStatusDetail::UnwrapStatus(status);
    ASSERT_NE(detail, nullptr);
    EXPECT_EQ(detail->code(), ExtendStatusCode::AwsErrorConflict);
    EXPECT_FALSE(detail->retryable());
  }

  // Generic UNKNOWN IOError with no recognized permanent or transient signal
  // remains plain IOError with no ExtendStatus detail.
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, "SomeBackendSpecificError", "opaque");
    auto status = fs::internal::ErrorToStatus("prefix", "GetObject", error);
    AssertNonRetryable(status);
    EXPECT_TRUE(status.IsIOError());
    EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(status), nullptr);
  }
}

TEST_F(S3UnitTest, TestOutcomeToStatus) {
  // Success
  {
    Aws::S3::Model::PutObjectResult put_result;
    Aws::Utils::Outcome<Aws::S3::Model::PutObjectResult, Aws::Client::AWSError<Aws::S3::S3Errors>> outcome(
        std::move(put_result));
    EXPECT_TRUE(fs::internal::OutcomeToStatus("prefix", "PutObject", outcome).ok());
  }

  // Failure
  {
    Aws::Client::AWSError<Aws::S3::S3Errors> error(
        Aws::S3::S3Errors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
    Aws::Utils::Outcome<Aws::S3::Model::PutObjectResult, Aws::Client::AWSError<Aws::S3::S3Errors>> outcome(
        std::move(error));
    EXPECT_FALSE(fs::internal::OutcomeToStatus("prefix", "PutObject", outcome).ok());
  }
}

TEST_F(S3UnitTest, TestConnectRetryStrategy) {
  // ShouldRetry — retryable vs non-retryable
  {
    fs::internal::ConnectRetryStrategy strategy(200, 6000);

    Aws::Client::AWSError<Aws::Client::CoreErrors> retryable_error(Aws::Client::CoreErrors::NETWORK_CONNECTION, true);
    EXPECT_TRUE(strategy.ShouldRetry(retryable_error, 0));

    Aws::Client::AWSError<Aws::Client::CoreErrors> non_retryable_error(
        Aws::Client::CoreErrors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
    EXPECT_FALSE(strategy.ShouldRetry(non_retryable_error, 0));
  }

  // Max duration boundary
  {
    fs::internal::ConnectRetryStrategy strategy(200, 1000);
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(Aws::Client::CoreErrors::NETWORK_CONNECTION, true);
    EXPECT_FALSE(strategy.ShouldRetry(error, 5));  // 5 * 200ms = 1000ms = max
    EXPECT_TRUE(strategy.ShouldRetry(error, 4));   // 4 * 200ms = 800ms < max
  }

  // CalculateDelay is constant
  {
    fs::internal::ConnectRetryStrategy strategy(300, 6000);
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(Aws::Client::CoreErrors::NETWORK_CONNECTION, true);
    EXPECT_EQ(strategy.CalculateDelayBeforeNextRetry(error, 0), 300);
    EXPECT_EQ(strategy.CalculateDelayBeforeNextRetry(error, 5), 300);
  }
}

TEST_F(S3UnitTest, TestAwsStringConversion) {
  std::string original = "hello-world";
  auto aws_str = fs::internal::ToAwsString(original);
  EXPECT_EQ(fs::internal::FromAwsString(aws_str), original);
}

TEST_F(S3UnitTest, TestPathUtilities) {
  // DetectAbsolutePath
  {
    EXPECT_TRUE(arrow::fs::internal::DetectAbsolutePath("/foo/bar"));
    EXPECT_TRUE(arrow::fs::internal::DetectAbsolutePath("/"));
    EXPECT_FALSE(arrow::fs::internal::DetectAbsolutePath("foo/bar"));
    EXPECT_FALSE(arrow::fs::internal::DetectAbsolutePath(""));
  }

  // PathNotFound
  {
    auto status = arrow::fs::internal::PathNotFound("/missing/path");
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.ToString().find("/missing/path"), std::string::npos);
  }

  // IsADir
  {
    auto status = arrow::fs::internal::IsADir("/some/dir");
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.ToString().find("/some/dir"), std::string::npos);
  }

  // NotADir
  {
    auto status = arrow::fs::internal::NotADir("/some/file");
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.ToString().find("/some/file"), std::string::npos);
  }

  // NotEmpty
  {
    auto status = arrow::fs::internal::NotEmpty("/some/dir");
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.ToString().find("/some/dir"), std::string::npos);
  }

  // NotAFile
  {
    auto status = arrow::fs::internal::NotAFile("/some/dir");
    EXPECT_TRUE(status.IsIOError());
    EXPECT_NE(status.ToString().find("/some/dir"), std::string::npos);
  }
}

TEST_F(S3UnitTest, TestUriParsing) {
  // ParseFileSystemUri — valid
  {
    auto result = arrow::fs::internal::ParseFileSystemUri("s3://mybucket/path");
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->scheme(), "s3");
  }

  // ParseFileSystemUri — invalid
  {
    auto result = arrow::fs::internal::ParseFileSystemUri("://bad-uri");
    EXPECT_FALSE(result.ok());
  }

  // PathFromUriHelper — absolute path accepted
  {
    auto result = arrow::fs::internal::PathFromUriHelper("/some/local/path", {"file"}, true,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kDisallow);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(*result, "/some/local/path");
  }

  // PathFromUriHelper — absolute path not accepted
  {
    auto result = arrow::fs::internal::PathFromUriHelper("/some/local/path", {"s3"}, false,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kDisallow);
    EXPECT_FALSE(result.ok());
  }

  // PathFromUriHelper — supported scheme
  {
    auto result = arrow::fs::internal::PathFromUriHelper("s3://mybucket/path", {"s3"}, false,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kPrepend);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(*result, "mybucket/path");
  }

  // PathFromUriHelper — unsupported scheme
  {
    auto result = arrow::fs::internal::PathFromUriHelper("hdfs://namenode/path", {"s3", "file"}, false,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kPrepend);
    EXPECT_FALSE(result.ok());
  }

  // PathFromUriHelper — disallow authority
  {
    auto result = arrow::fs::internal::PathFromUriHelper("file://somehost/path", {"file"}, false,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kDisallow);
    EXPECT_FALSE(result.ok());
  }

  // PathFromUriHelper — ignore authority
  {
    auto result = arrow::fs::internal::PathFromUriHelper("s3://mybucket/path", {"s3"}, false,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kIgnore);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(*result, "/path");
  }

  // PathFromUriHelper — windows authority
  {
    auto result = arrow::fs::internal::PathFromUriHelper("file://server/share/path", {"file"}, false,
                                                         arrow::fs::internal::AuthorityHandlingBehavior::kWindows);
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(*result, "//server/share/path");
  }
}

TEST_F(S3UnitTest, TestCopyStream) {
  auto src_buf = arrow::Buffer::FromString("hello world test data");
  auto src = std::make_shared<arrow::io::BufferReader>(src_buf);

  ASSERT_AND_ASSIGN(auto dest, arrow::io::BufferOutputStream::Create(1024));
  ASSERT_STATUS_OK(arrow::fs::internal::CopyStream(src, dest, 8, arrow::io::default_io_context()));

  ASSERT_AND_ASSIGN(auto result_buf, dest->Finish());
  EXPECT_EQ(result_buf->ToString(), "hello world test data");
}

TEST_F(S3UnitTest, TestCreateS3Options) {
  // No SSL → scheme=http
  {
    ArrowFileSystemConfig config;
    config.use_ssl = false;
    config.cloud_provider = kCloudProviderAWS;
    config.access_key_id = "test_ak";
    config.access_key_value = "test_sk";
    config.request_timeout_ms = 5000;
    config.region = "us-east-1";

    S3FileSystemProducer producer(config);
    auto result = producer.CreateS3Options();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->scheme, "http");
    EXPECT_EQ(result->endpoint_override, config.address);
    EXPECT_EQ(result->region, "us-east-1");
  }

  // Aliyun → force_virtual_addressing
  {
    ArrowFileSystemConfig config;
    config.use_ssl = false;
    config.cloud_provider = kCloudProviderAliyun;
    config.access_key_id = "ak";
    config.access_key_value = "sk";
    config.region = "cn-hangzhou";

    S3FileSystemProducer producer(config);
    auto result = producer.CreateS3Options();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_TRUE(result->force_virtual_addressing);
  }

  // Tencent → force_virtual_addressing
  {
    ArrowFileSystemConfig config;
    config.use_ssl = false;
    config.cloud_provider = kCloudProviderTencent;
    config.access_key_id = "ak";
    config.access_key_value = "sk";
    config.region = "ap-guangzhou";

    S3FileSystemProducer producer(config);
    auto result = producer.CreateS3Options();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_TRUE(result->force_virtual_addressing);
  }

  // Huawei → force_virtual_addressing
  {
    ArrowFileSystemConfig config;
    config.use_ssl = false;
    config.cloud_provider = kCloudProviderHuawei;
    config.access_key_id = "ak";
    config.access_key_value = "sk";
    config.region = "cn-north-1";

    S3FileSystemProducer producer(config);
    auto result = producer.CreateS3Options();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_TRUE(result->force_virtual_addressing);
  }

  // Timeout 0 → use default
  {
    ArrowFileSystemConfig config;
    config.use_ssl = false;
    config.cloud_provider = kCloudProviderAWS;
    config.access_key_id = "ak";
    config.access_key_value = "sk";
    config.request_timeout_ms = 0;

    S3FileSystemProducer producer(config);
    auto result = producer.CreateS3Options();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_GT(result->request_timeout, 0);
  }

  // Explicit credentials (use_iam=false)
  {
    ArrowFileSystemConfig config;
    config.use_ssl = false;
    config.cloud_provider = kCloudProviderAWS;
    config.access_key_id = "mykey";
    config.access_key_value = "mysecret";
    config.use_iam = false;

    S3FileSystemProducer producer(config);
    auto result = producer.CreateS3Options();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_EQ(result->GetAccessKey(), "mykey");
    EXPECT_EQ(result->GetSecretKey(), "mysecret");
  }
}

TEST_F(S3UnitTest, TestS3GlobalOptions) {
  auto options = S3GlobalOptions::Defaults();
  (void)options;  // Just verify no crash
}

TEST_F(S3UnitTest, TestClientBuilder) {
  // Non-AWS S3-compatible backends must not probe AWS EC2 IMDS while
  // constructing their AWS SDK client configuration.
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.cloud_provider = kCloudProviderAWS;
    ClientBuilder builder(options);
    EXPECT_FALSE(builder.config().disableIMDS);
  }
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.cloud_provider = kCloudProviderAliyun;
    ClientBuilder builder(options);
    EXPECT_TRUE(builder.config().disableIMDS);
  }
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.cloud_provider = kCloudProviderGCP;
    ClientBuilder builder(options);
    EXPECT_TRUE(builder.config().disableIMDS);
  }
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.cloud_provider = kCloudProviderTencent;
    ClientBuilder builder(options);
    EXPECT_TRUE(builder.config().disableIMDS);
  }
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.cloud_provider = kCloudProviderHuawei;
    ClientBuilder builder(options);
    EXPECT_TRUE(builder.config().disableIMDS);
  }

  // Construct and access options/config
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    ClientBuilder<S3Client> builder(options);
    EXPECT_EQ(builder.options().GetAccessKey(), "ak");

    const auto& config = builder.config();
    (void)config.region;
    EXPECT_NE(builder.mutable_config(), nullptr);
  }

  // Build with region + endpoint
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.region = "us-west-2";
    options.scheme = "http";
    options.endpoint_override = "localhost:9000";

    ClientBuilder<S3Client> builder(options);
    auto result = builder.BuildClient();
    ASSERT_TRUE(result.ok()) << result.status().ToString();
    EXPECT_NE(*result, nullptr);
  }

  // Build with https
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.scheme = "https";
    options.endpoint_override = "s3.amazonaws.com";

    ClientBuilder<S3Client> builder(options);
    EXPECT_TRUE(builder.BuildClient().ok());
  }

  // Validate both explicit regions and SDK-resolved environment/profile defaults.
  const std::vector<std::pair<std::string, bool>> region_cases = {{"", true},
                                                                  {"us-west-2", true},
                                                                  {"auto", true},
                                                                  {"cn-beijing", true},
                                                                  {"fips-us-east-1", true},
                                                                  {"bad\"region", false},
                                                                  {"bad\\region", false},
                                                                  {"bad\nregion", false},
                                                                  {std::string("bad\0region", 10), false},
                                                                  {" us-west-2", false},
                                                                  {"us-west-2-", false},
                                                                  {std::string(64, 'a'), false}};
  for (const auto& region_case : region_cases) {
    const auto& region = region_case.first;
    const bool valid = region_case.second;
    for (const bool explicit_region : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "region=" << ::testing::PrintToString(region)
                                        << ", explicit_region=" << explicit_region);
      auto options = S3Options::FromAccessKey("ak", "sk");
      options.endpoint_override = "localhost:9000";
      options.scheme = "http";
      options.region = explicit_region ? region : "";
      const auto check_region = [&](auto& builder) {
        builder.mutable_config()->region = fs::internal::ToAwsString(explicit_region ? "us-east-1" : region);
        const auto result = builder.BuildClient();
        if (valid) {
          ASSERT_TRUE(result.ok()) << result.status().ToString();
          EXPECT_EQ(fs::internal::FromAwsString(builder.config().region),
                    explicit_region && region.empty() ? "us-east-1" : region);
        } else {
          ASSERT_TRUE(result.status().IsInvalid()) << result.status().ToString();
          EXPECT_NE(result.status().message().find("Invalid S3 region"), std::string::npos);
        }
      };
      ClientBuilder<S3Client> builder(options);
      check_region(builder);
      ClientBuilder<Aws::S3Crt::S3CrtClient> crt_builder(options);
      check_region(crt_builder);
      if (explicit_region && !valid) {
        const auto result = S3FileSystem::Make(options);
        ASSERT_TRUE(result.status().IsInvalid()) << result.status().ToString();
        EXPECT_NE(result.status().message().find("Invalid S3 region"), std::string::npos);
      }
    }
  }

  // Build with invalid scheme
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.scheme = "ftp";

    ClientBuilder<S3Client> builder(options);
    EXPECT_FALSE(builder.BuildClient().ok());
  }

  // Build with proxy
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.scheme = "http";
    options.endpoint_override = "localhost:9000";
    options.proxy_options.scheme = "http";
    options.proxy_options.host = "proxy.example.com";
    options.proxy_options.port = 8080;
    options.proxy_options.username = "proxyuser";
    options.proxy_options.password = "proxypass";

    ClientBuilder<S3Client> builder(options);
    EXPECT_TRUE(builder.BuildClient().ok());
  }

  // Build with null credentials
  {
    auto options = S3Options::Defaults();
    options.scheme = "http";
    options.credentials_provider = nullptr;

    ClientBuilder<S3Client> builder(options);
    EXPECT_FALSE(builder.BuildClient().ok());
  }

  // Build with retry strategy
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.scheme = "http";
    options.endpoint_override = "localhost:9000";
    options.retry_strategy = S3RetryStrategy::GetAwsDefaultRetryStrategy(3);

    ClientBuilder<S3Client> builder(options);
    EXPECT_TRUE(builder.BuildClient().ok());
  }

  // Build with invalid proxy scheme
  {
    auto options = S3Options::FromAccessKey("ak", "sk");
    options.scheme = "http";
    options.endpoint_override = "localhost:9000";
    options.proxy_options.scheme = "ftp";

    ClientBuilder<S3Client> builder(options);
    EXPECT_FALSE(builder.BuildClient().ok());
  }
}

TEST_F(S3UnitTest, TestS3ClientHolder) {
  auto options = S3Options::FromAccessKey("ak", "sk");
  options.scheme = "http";
  options.endpoint_override = "localhost:9000";

  ClientBuilder<S3Client> builder(options);
  ASSERT_AND_ASSIGN(auto holder, builder.BuildClient());
  ASSERT_NE(holder, nullptr);

  // Lock
  {
    auto lock_result = holder->Lock();
    ASSERT_TRUE(lock_result.ok()) << lock_result.status().ToString();
    EXPECT_NE(lock_result->get(), nullptr);
  }

  // Lock + Move
  {
    ASSERT_AND_ASSIGN(auto lock, holder->Lock());
    auto* ptr_before = lock.get();
    auto moved = lock.Move();
    EXPECT_EQ(moved.get(), ptr_before);
  }
}

}  // namespace milvus_storage
