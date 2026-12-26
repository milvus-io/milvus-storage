// Copyright 2025 Zilliz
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

// Pins how the default S3 retry strategy treats throttling. These run without
// an object store: the strategy only looks at the SDK error.

#include <gtest/gtest.h>

#include <aws/core/client/AWSError.h>
#include <aws/core/client/CoreErrors.h>
#include <aws/core/http/HttpResponse.h>

#include "milvus-storage/filesystem/s3/s3_internal.h"

namespace milvus_storage::test {

using Aws::Client::AWSError;
using Aws::Client::CoreErrors;
using Aws::Http::HttpResponseCode;
using milvus_storage::fs::internal::ConnectRetryStrategy;
using milvus_storage::fs::internal::IsThrottlingError;

static AWSError<CoreErrors> MakeError(const char* exception_name, HttpResponseCode code, bool retryable) {
  AWSError<CoreErrors> error(CoreErrors::UNKNOWN, exception_name, "", retryable);
  error.SetResponseCode(code);
  return error;
}

// HTTP 429 with a code the SDK does not know arrives as UNKNOWN / not retryable.
TEST(S3ThrottlingRetryTest, Retries429WithUnknownCode) {
  ConnectRetryStrategy strategy;
  auto error = MakeError("TooManyRequest", HttpResponseCode::TOO_MANY_REQUESTS, false);
  EXPECT_TRUE(IsThrottlingError(error));
  EXPECT_TRUE(strategy.ShouldRetry(error, 0));
}

TEST(S3ThrottlingRetryTest, RetriesThrottlingNamesWithoutStatus) {
  ConnectRetryStrategy strategy;
  for (const char* name : {"SlowDown", "SlowDownRead", "QpsLimitExceeded", "ThrottlingException"}) {
    auto error = MakeError(name, HttpResponseCode::REQUEST_NOT_MADE, false);
    EXPECT_TRUE(strategy.ShouldRetry(error, 0)) << name;
  }
}

TEST(S3ThrottlingRetryTest, KeepsNonRetryableErrors) {
  ConnectRetryStrategy strategy;
  auto error = MakeError("AccessDenied", HttpResponseCode::FORBIDDEN, false);
  EXPECT_FALSE(IsThrottlingError(error));
  EXPECT_FALSE(strategy.ShouldRetry(error, 0));
}

TEST(S3ThrottlingRetryTest, StopsAfterMaxThrottlingRetries) {
  ConnectRetryStrategy strategy;
  auto error = MakeError("TooManyRequest", HttpResponseCode::TOO_MANY_REQUESTS, false);
  EXPECT_TRUE(strategy.ShouldRetry(error, ConnectRetryStrategy::kMaxThrottlingRetries - 1));
  EXPECT_FALSE(strategy.ShouldRetry(error, ConnectRetryStrategy::kMaxThrottlingRetries));
}

TEST(S3ThrottlingRetryTest, ThrottlingDelayBacksOffWithJitter) {
  ConnectRetryStrategy strategy;
  auto error = MakeError("TooManyRequest", HttpResponseCode::TOO_MANY_REQUESTS, false);
  for (int i = 0; i < 100; ++i) {
    auto first = strategy.CalculateDelayBeforeNextRetry(error, 0);
    EXPECT_GE(first, ConnectRetryStrategy::kDefaultRetryInterval / 2);
    EXPECT_LE(first, ConnectRetryStrategy::kDefaultRetryInterval);
    auto late = strategy.CalculateDelayBeforeNextRetry(error, 6);
    EXPECT_GE(late, ConnectRetryStrategy::kMaxThrottlingDelay / 2);
    EXPECT_LE(late, ConnectRetryStrategy::kMaxThrottlingDelay);
  }
}

// Connect errors keep the fixed interval.
TEST(S3ThrottlingRetryTest, ConnectErrorsKeepFixedInterval) {
  ConnectRetryStrategy strategy;
  auto error = MakeError("", HttpResponseCode::REQUEST_NOT_MADE, true);
  EXPECT_TRUE(strategy.ShouldRetry(error, 0));
  EXPECT_EQ(strategy.CalculateDelayBeforeNextRetry(error, 3), ConnectRetryStrategy::kDefaultRetryInterval);
}

}  // namespace milvus_storage::test
