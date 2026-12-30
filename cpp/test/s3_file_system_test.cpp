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

#include <gtest/gtest.h>

#include <array>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>

#include <aws/core/utils/stream/ResponseStream.h>

#include "milvus-storage/filesystem/s3/multi_part_upload_s3_fs.h"
#include "milvus-storage/filesystem/s3/s3_fs.h"
#include "milvus-storage/filesystem/s3/s3_internal.h"

#include "test_env.h"

namespace milvus_storage {

class S3FsTest : public ::testing::Test {
  protected:
  void SetUp() override {
    if (!IsCloudEnv()) {
      GTEST_SKIP() << "S3 tests skipped in non-cloud environment";
    }
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(properties_));
  }

  milvus_storage::api::Properties properties_;
  ArrowFileSystemPtr fs_;
};

class A {
  public:
  virtual ~A() = default;
};

class C {
  public:
  virtual ~C() = default;
};

class B : public A, public C {};
class D : public A {};

bool inheritsFromC(const std::shared_ptr<A>& ptr) { return std::dynamic_pointer_cast<C>(ptr) != nullptr; }

TEST_F(S3FsTest, TestExtend) {
  std::shared_ptr<A> b_ptr = std::make_shared<B>();
  std::shared_ptr<A> d_ptr = std::make_shared<D>();

  ASSERT_TRUE(inheritsFromC(b_ptr));
  ASSERT_FALSE(inheritsFromC(d_ptr));
}

TEST_F(S3FsTest, ConditionalWrite) {
  std::string bucket_name = GetEnvVar(ENV_VAR_BUCKET_NAME).ValueOr("");
  std::string file_to = bucket_name + "/test_conditional_write.txt";

  // Ensure source file does not exist
  (void)fs_->DeleteFile(file_to);

  std::string content1 = "This is a test file for conditional write.";
  std::string content2 = "This is a test file for conditional write 2.";

  ASSERT_TRUE(milvus_storage::ExtendFileSystem::IsExtendFileSystem(fs_));

  auto fs_ext = std::dynamic_pointer_cast<milvus_storage::ExtendFileSystem>(fs_);

  // Create source file
  {
    std::shared_ptr<arrow::Buffer> buffer =
        std::make_shared<arrow::Buffer>(reinterpret_cast<const uint8_t*>(content1.c_str()), content1.size());

    ASSERT_AND_ASSIGN(auto output_stream, fs_ext->OpenConditionalOutputStream(file_to));
    ASSERT_STATUS_OK(output_stream->Write(buffer));
    ASSERT_STATUS_OK(output_stream->Close());
  }

  {
    std::shared_ptr<arrow::Buffer> buffer =
        std::make_shared<arrow::Buffer>(reinterpret_cast<const uint8_t*>(content2.c_str()), content2.size());

    ASSERT_AND_ASSIGN(auto output_stream, fs_ext->OpenConditionalOutputStream(file_to));
    ASSERT_STATUS_OK(output_stream->Write(buffer));
    ASSERT_STATUS_NOT_OK(output_stream->Close());
  }
}

TEST_F(S3FsTest, TestExtendErrorInFs) {
  Aws::Client::AWSError<Aws::S3::S3Errors> test_err(
      Aws::S3::S3Errors::NO_SUCH_UPLOAD, Aws::Client::RetryableType::NOT_RETRYABLE, "NoSuchUpload", "Just for test");

  auto status = fs::internal::ErrorToStatus("test", test_err);
  ASSERT_STATUS_NOT_OK(status);
  auto extend_status = ExtendStatusDetail::UnwrapStatus(status);
  ASSERT_NE(extend_status, nullptr);
  ASSERT_EQ(extend_status->code(), ExtendStatusCode::NoSuchUpload);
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

// Defined in multi_part_upload_s3_fs.cpp: the response stream factory used by
// range reads.
Aws::IOStreamFactory AwsWriteableStreamFactory(void* data, int64_t nbytes);

TEST(S3ReadStreamTest, WritesDirectlyIntoCallerBuffer) {
  std::array<char, 10> guarded;
  guarded.fill('?');
  Aws::Utils::Stream::ResponseStream response(AwsWriteableStreamFactory(guarded.data() + 1, 8));
  auto& stream = response.GetUnderlyingStream();
  stream.write("ab", 2);
  ASSERT_TRUE(stream.good());
  EXPECT_EQ(std::string(guarded.data() + 1, 2), "ab");
  EXPECT_EQ(stream.tellp(), std::streampos(2));
  stream.write("cdefgh", 6);
  ASSERT_TRUE(stream.good());
  EXPECT_EQ(std::string(guarded.data() + 1, 8), "abcdefgh");
  EXPECT_EQ(stream.tellp(), std::streampos(8));
  stream.seekg(0);
  EXPECT_EQ(stream.get(), 'a');
  stream.unget();
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "abcdefgh");
  EXPECT_EQ(guarded.front(), '?');
  EXPECT_EQ(guarded.back(), '?');
}

// A body larger than the requested range (an error response, or a server that
// returns more than the range) must not fail the stream or write past the
// caller's buffer; the whole body stays readable for the SDK's error parser.
TEST(S3ReadStreamTest, GrowsWithoutOverrunningCallerBuffer) {
  std::array<char, 6> guarded;
  guarded.fill('?');
  Aws::Utils::Stream::ResponseStream response(AwsWriteableStreamFactory(guarded.data() + 1, 4));
  auto& stream = response.GetUnderlyingStream();
  stream.write("ab", 2);
  EXPECT_EQ(stream.get(), 'a');
  stream.write("cdef", 4);
  ASSERT_TRUE(stream.good());
  EXPECT_EQ(stream.tellp(), std::streampos(6));
  EXPECT_EQ(stream.tellg(), std::streampos(1));
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "bcdef");
  stream.seekg(0);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "abcdef");
  stream.flush();
  EXPECT_FALSE(stream.fail());
  EXPECT_EQ(guarded.front(), '?');
  EXPECT_EQ(guarded.back(), '?');
}

TEST(S3ReadStreamTest, RewindHidesPreviousResponseTail) {
  std::array<char, 64> data;
  data.fill('?');
  Aws::Utils::Stream::ResponseStream response(AwsWriteableStreamFactory(data.data(), data.size()));
  auto& stream = response.GetUnderlyingStream();
  stream.write("previous successful object bytes", 32);
  stream.seekg(0);
  stream.seekp(0);
  stream.write("<Error/>", 8);
  EXPECT_EQ(stream.tellp(), std::streampos(8));
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), "<Error/>");
}

TEST(S3RetryStrategyTest, IsConnectErrorThrottling) {
  // SlowDown codes the SDK may report as non-retryable
  for (const char* name : {"SlowDown", "SlowDownWrite"}) {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(
        Aws::Client::CoreErrors::UNKNOWN, Aws::Client::RetryableType::NOT_RETRYABLE, name, "rate limited");
    EXPECT_TRUE(fs::internal::IsConnectError(error)) << name;
  }
  // HTTP 429 with a code the SDK does not know
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(Aws::Client::CoreErrors::UNKNOWN,
                                                         Aws::Client::RetryableType::NOT_RETRYABLE, "TooManyRequest",
                                                         "Too Many Requests");
    error.SetResponseCode(Aws::Http::HttpResponseCode::TOO_MANY_REQUESTS);
    EXPECT_TRUE(fs::internal::IsConnectError(error));
  }
  // Aliyun OSS throttling code
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(Aws::Client::CoreErrors::UNKNOWN,
                                                         Aws::Client::RetryableType::NOT_RETRYABLE, "QpsLimitExceeded",
                                                         "rate limited");
    EXPECT_TRUE(fs::internal::IsConnectError(error));
  }
  // Non-retryable error
  {
    Aws::Client::AWSError<Aws::Client::CoreErrors> error(
        Aws::Client::CoreErrors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
    EXPECT_FALSE(fs::internal::IsConnectError(error));
  }
}

TEST(S3RetryStrategyTest, ConnectRetryStrategyThrottling) {
  using fs::internal::ConnectRetryStrategy;
  ConnectRetryStrategy strategy;
  const int64_t interval = ConnectRetryStrategy::kDefaultRetryInterval;
  Aws::Client::AWSError<Aws::Client::CoreErrors> throttled(Aws::Client::CoreErrors::UNKNOWN,
                                                           Aws::Client::RetryableType::NOT_RETRYABLE, "TooManyRequest",
                                                           "Too Many Requests");
  throttled.SetResponseCode(Aws::Http::HttpResponseCode::TOO_MANY_REQUESTS);

  // Throttling is retried a bounded number of times.
  EXPECT_TRUE(strategy.ShouldRetry(throttled, 0));
  EXPECT_TRUE(strategy.ShouldRetry(throttled, ConnectRetryStrategy::kMaxThrottlingRetries - 1));
  EXPECT_FALSE(strategy.ShouldRetry(throttled, ConnectRetryStrategy::kMaxThrottlingRetries));

  // Throttling backs off exponentially with jitter, capped at kMaxThrottlingDelay.
  for (int i = 0; i < 100; ++i) {
    auto first = strategy.CalculateDelayBeforeNextRetry(throttled, 0);
    EXPECT_GE(first, interval / 2);
    EXPECT_LE(first, interval);
    auto last = strategy.CalculateDelayBeforeNextRetry(throttled, ConnectRetryStrategy::kMaxThrottlingRetries - 1);
    EXPECT_GE(last, ConnectRetryStrategy::kMaxThrottlingDelay / 2);
    EXPECT_LE(last, ConnectRetryStrategy::kMaxThrottlingDelay);
  }

  // Connect errors keep the fixed interval.
  Aws::Client::AWSError<Aws::Client::CoreErrors> network(Aws::Client::CoreErrors::NETWORK_CONNECTION, true);
  EXPECT_TRUE(strategy.ShouldRetry(network, 0));
  EXPECT_EQ(strategy.CalculateDelayBeforeNextRetry(network, 3), interval);

  // Non-retryable errors are not retried.
  Aws::Client::AWSError<Aws::Client::CoreErrors> denied(
      Aws::Client::CoreErrors::ACCESS_DENIED, Aws::Client::RetryableType::NOT_RETRYABLE, "AccessDenied", "forbidden");
  EXPECT_FALSE(strategy.ShouldRetry(denied, 0));
}

}  // namespace milvus_storage