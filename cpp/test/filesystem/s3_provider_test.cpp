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

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <arrow/util/io_util.h>
#include <aws/core/auth/GeneralHTTPCredentialsProvider.h>
#include <aws/core/auth/SSOCredentialsProvider.h>
#include <aws/core/auth/STSCredentialsProvider.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/standard/StandardHttpResponse.h>
#include <aws/core/utils/DateTime.h>
#include <aws/core/utils/HashingUtils.h>
#include <unistd.h>

#include "milvus-storage/filesystem/s3/s3_fs.h"
#include "milvus-storage/filesystem/s3/s3_global.h"
#include "test_env.h"

namespace milvus_storage {
namespace {

// RAII helper for temporary files
class TempFile {
  public:
  explicit TempFile(const std::string& content) {
    const int fd = mkstemp(path_.data());
    if (fd == -1) {
      throw std::runtime_error("Failed to create temporary AWS test file");
    }
    EXPECT_EQ(write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    EXPECT_EQ(close(fd), 0);
  }

  ~TempFile() { std::remove(path_.c_str()); }

  [[nodiscard]] const std::string& path() const { return path_; }

  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;

  private:
  std::string path_ = "/tmp/s3_provider_XXXXXX";
};

class CredentialHttpClient : public Aws::Http::HttpClient {
  public:
  std::shared_ptr<Aws::Http::HttpResponse> MakeRequest(const std::shared_ptr<Aws::Http::HttpRequest>& request,
                                                       Aws::Utils::RateLimits::RateLimiterInterface*,
                                                       Aws::Utils::RateLimits::RateLimiterInterface*) const override {
    requests.push_back(request);
    auto response = std::make_shared<Aws::Http::Standard::StandardHttpResponse>(request);
    const auto it = responses.find(request->GetUri().GetAuthority() + request->GetUri().GetPath());
    if (it == responses.end()) {
      response->SetResponseCode(Aws::Http::HttpResponseCode::FORBIDDEN);
    } else {
      response->SetResponseCode(Aws::Http::HttpResponseCode::OK);
      response->GetResponseBody() << it->second;
    }
    return response;
  }

  std::map<Aws::String, std::string> responses;
  mutable std::vector<std::shared_ptr<Aws::Http::HttpRequest>> requests;
};

class CredentialHttpFactory : public Aws::Http::HttpClientFactory {
  public:
  std::shared_ptr<Aws::Http::HttpClient> CreateHttpClient(const Aws::Client::ClientConfiguration&) const override {
    return client;
  }

  std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(const Aws::String& uri,
                                                            Aws::Http::HttpMethod method,
                                                            const Aws::IOStreamFactory& factory) const override {
    return CreateHttpRequest(Aws::Http::URI(uri), method, factory);
  }

  std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(const Aws::Http::URI& uri,
                                                            Aws::Http::HttpMethod method,
                                                            const Aws::IOStreamFactory& factory) const override {
    auto request = std::make_shared<Aws::Http::Standard::StandardHttpRequest>(uri, method);
    request->SetResponseStreamFactory(factory);
    return request;
  }

  std::shared_ptr<CredentialHttpClient> client = std::make_shared<CredentialHttpClient>();
};

constexpr char kPodUri[] = "http://169.254.170.23/v1/credentials";
constexpr char kRole[] = "arn:aws:iam::123456789012:role/test-pod-role";

std::string ExpiresIn(std::chrono::seconds lifetime) {
  return (Aws::Utils::DateTime::Now() + lifetime).ToGmtString(Aws::Utils::DateFormat::ISO_8601).c_str();
}

std::string CredentialsJson(const std::string& key, const std::string& expiration = "2099-12-31T23:59:59Z") {
  return R"({"Code":"Success","AccessKeyId":")" + key +
         R"(","SecretAccessKey":"TEST_SK","Token":"TEST_SESSION_TOKEN","Expiration":")" + expiration + R"("})";
}

class S3ProviderTest : public ::testing::Test {
  protected:
  void RunIsolated(const std::function<void()>& test, const std::optional<std::string>& config_content = std::nullopt) {
    const auto provider = GetEnvVar(ENV_VAR_CLOUD_PROVIDER);
    if (provider.ok() && provider.ValueOrDie() != "aws") {
      GTEST_SKIP() << "S3 provider tests only run for AWS provider";
    }

    // GoogleTest 1.13 has no public FlagSaver.
    struct DeathTestStyleSaver {
      const std::string previous = GTEST_FLAG_GET(death_test_style);
      ~DeathTestStyleSaver() { GTEST_FLAG_SET(death_test_style, previous); }
    } save_style;
    // The SDK has no way to restore a previous HTTP factory. Initialize it only in a fresh process.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    ASSERT_EXIT(RunChild(test, config_content), ::testing::ExitedWithCode(0), "");
  }

  void ExpectNoProvider() {
    const auto options = S3FileSystemProducer(config_).CreateS3Options();
    ASSERT_TRUE(options.status().IsInvalid());
    EXPECT_EQ(options.status().message(), "No valid AWS IAM credentials provider configured");
    AwsCredentialsProviderChain chain;
    EXPECT_TRUE(chain.GetProviders().empty());
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    EXPECT_TRUE(http_->requests.empty());
  }

  void RunChild(const std::function<void()>& test, const std::optional<std::string>& config_content) {
    {
      std::optional<TempFile> config_file;
      if (config_content) {
        config_file.emplace(*config_content);
        config_path_ = config_file->path();
      }
      InitializeProvider();
      if (!HasFatalFailure()) {
        test();
      }
      http_.reset();
      EXPECT_TRUE(EnsureS3Finalized().ok());
    }

    // GoogleTest suppresses listeners in death test children. Forward assertion details to the parent.
    const auto* result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
    for (int i = 0; i < result->total_part_count(); ++i) {
      std::cerr << result->GetTestPartResult(i);
    }
    std::_Exit(HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
  }

  void InitializeProvider() {
    for (const auto* name :
         {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_WEB_IDENTITY_TOKEN_FILE",
          "AWS_ROLE_ARN", "AWS_ROLE_SESSION_NAME", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
          "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_CONTAINER_AUTHORIZATION_TOKEN",
          "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "AWS_EC2_METADATA_DISABLED", "AWS_EC2_METADATA_ENABLE"}) {
      ASSERT_EQ(unsetenv(name), 0);
    }
    SetEnv("AWS_PROFILE", "storage-test");
    SetEnv("AWS_DEFAULT_PROFILE", "storage-test");
    SetEnv("AWS_CONFIG_FILE", config_path_);
    SetEnv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null");
    SetEnv("AWS_REGION", "us-east-1");
    SetEnv("AWS_DEFAULT_REGION", "us-east-1");
    SetEnv("AWS_EC2_METADATA_SERVICE_ENDPOINT", "http://169.254.169.254");
    auto factory = std::make_shared<CredentialHttpFactory>();
    http_ = factory->client;
    auto options = S3GlobalOptions::Defaults();
    options.override_default_http_options = true;
    options.http_options.httpClientFactory_create_fn = [factory] { return factory; };
    const auto status = InitializeS3(options);
    ASSERT_STATUS_OK(status);
    config_.cloud_provider = "aws";
    config_.use_iam = true;
  }

  static void SetEnv(const char* name, const std::string& value) { ASSERT_EQ(setenv(name, value.c_str(), 1), 0); }

  std::shared_ptr<CredentialHttpClient> http_;
  ArrowFileSystemConfig config_;
  std::string config_path_ = "/dev/null";
};

TEST_F(S3ProviderTest, WebIdentityDefersStsRequestUntilCredentialsAreNeeded) {
  RunIsolated([&] {
    TempFile token("synthetic-web-identity-token");
    SetEnv("AWS_WEB_IDENTITY_TOKEN_FILE", token.path());
    SetEnv("AWS_ROLE_ARN", kRole);

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    ASSERT_TRUE(http_->requests.empty());
    EXPECT_TRUE(options.credentials_provider->GetAWSCredentials().IsEmpty());
    ASSERT_FALSE(http_->requests.empty());
    for (const auto& request : http_->requests) {
      EXPECT_EQ(request->GetUri().GetAuthority(), "sts.us-east-1.amazonaws.com");
    }
  });
}

TEST_F(S3ProviderTest, FailedWebIdentityDoesNotFallBackToContainerOrNode) {
  RunIsolated([&] {
    TempFile profile("[profile storage-test]\nregion = us-west-2\n");
    SetEnv("AWS_CONFIG_FILE", profile.path());
    SetEnv("AWS_WEB_IDENTITY_TOKEN_FILE", "/dev/null/missing");
    SetEnv("AWS_ROLE_ARN", kRole);
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    EXPECT_FALSE(Aws::Config::HasCachedConfigProfile("storage-test"));
    const auto chain = std::dynamic_pointer_cast<AwsCredentialsProviderChain>(options.credentials_provider);
    ASSERT_NE(chain, nullptr);
    ASSERT_EQ(chain->GetProviders().size(), 1u);
    EXPECT_NE(
        std::dynamic_pointer_cast<Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>(chain->GetProviders()[0]),
        nullptr);
    EXPECT_TRUE(chain->GetAWSCredentials().IsEmpty());
    EXPECT_TRUE(http_->requests.empty());
  });
}

TEST_F(S3ProviderTest, ProfileWebIdentityPrecedesContainerAndNode) {
  const std::string config_content =
      "[profile storage-test]\nweb_identity_token_file = /dev/null/missing\nrole_arn = " + std::string(kRole) + "\n";
  RunIsolated(
      [&] {
        ASSERT_TRUE(Aws::Config::HasCachedConfigProfile("storage-test"));
        SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);

        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        EXPECT_NE(
            std::dynamic_pointer_cast<Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>(chain.GetProviders()[0]),
            nullptr);
        EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
        EXPECT_TRUE(http_->requests.empty());
      },
      config_content);
}

TEST_F(S3ProviderTest, CachedWebIdentitySurvivesMissingConfigFile) {
  const std::string config_content =
      "[profile storage-test]\nweb_identity_token_file = /dev/null/missing\nrole_arn = " + std::string(kRole) + "\n";
  RunIsolated(
      [&] {
        ASSERT_TRUE(Aws::Config::HasCachedConfigProfile("storage-test"));
        ASSERT_EQ(std::remove(config_path_.c_str()), 0);
        SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);

        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        EXPECT_NE(
            std::dynamic_pointer_cast<Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>(chain.GetProviders()[0]),
            nullptr);
        EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
        EXPECT_TRUE(http_->requests.empty());
      },
      config_content);
}

TEST_F(S3ProviderTest, ContainerDiscoveryPreservesCachedRegion) {
  const std::string config_content = "[profile storage-test]\nregion = us-west-2\n";
  RunIsolated(
      [&] {
        ASSERT_EQ(Aws::Config::GetCachedConfigProfile("storage-test").GetRegion(), "us-west-2");
        ASSERT_EQ(std::remove(config_path_.c_str()), 0);
        SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);

        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::GeneralHTTPCredentialsProvider>(chain.GetProviders()[0]),
                  nullptr);
        EXPECT_EQ(Aws::Config::GetCachedConfigProfile("storage-test").GetRegion(), "us-west-2");

        // A readable file without Web Identity must not replace the cached settings either.
        TempFile replacement("[profile storage-test]\nregion = eu-west-1\n");
        SetEnv("AWS_CONFIG_FILE", replacement.path());
        AwsCredentialsProviderChain another;
        EXPECT_EQ(Aws::Config::GetCachedConfigProfile("storage-test").GetRegion(), "us-west-2");
        EXPECT_TRUE(http_->requests.empty());
      },
      config_content);
}

TEST_F(S3ProviderTest, IncompleteWebIdentityStillBlocksFallback) {
  RunIsolated([&] {
    SetEnv("AWS_WEB_IDENTITY_TOKEN_FILE", "/dev/null/missing");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);

    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(
        std::dynamic_pointer_cast<Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>(chain.GetProviders()[0]),
        nullptr);
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    EXPECT_TRUE(http_->requests.empty());
  });
}

TEST_F(S3ProviderTest, EksPodIdentityRefreshesTokenFile) {
  RunIsolated([&] {
    TempFile token("pod-token-one");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token.path());
    auto& response = http_->responses["169.254.170.23/v1/credentials"];
    // Within the SDK's five-second refresh window, the old credentials are still usable.
    response = CredentialsJson("POD_AK_ONE", ExpiresIn(std::chrono::seconds(4)));

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    EXPECT_TRUE(http_->requests.empty());
    EXPECT_EQ(options.credentials_provider->GetAWSCredentials().GetAWSAccessKeyId(), "POD_AK_ONE");
    std::ofstream(token.path()) << "";
    EXPECT_EQ(options.credentials_provider->GetAWSCredentials().GetAWSAccessKeyId(), "POD_AK_ONE");
    ASSERT_EQ(http_->requests.size(), 1u);
    std::ofstream(token.path()) << "pod-token-two";
    response = CredentialsJson("POD_AK_TWO");
    const auto refreshed = options.credentials_provider->GetAWSCredentials();
    EXPECT_EQ(refreshed.GetAWSAccessKeyId(), "POD_AK_TWO");
    EXPECT_EQ(refreshed.GetSessionToken(), "TEST_SESSION_TOKEN");
    ASSERT_EQ(http_->requests.size(), 2u);
    EXPECT_EQ(http_->requests[0]->GetHeaderValue("authorization"), "pod-token-one");
    EXPECT_EQ(http_->requests[1]->GetHeaderValue("authorization"), "pod-token-two");
  });
}

TEST_F(S3ProviderTest, ExpiredContainerCredentialsStayUnavailableUntilRefreshSucceeds) {
  RunIsolated([&] {
    TempFile token("pod-token-one");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token.path());
    AwsCredentialsProviderChain chain;
    const auto endpoint = "169.254.170.23/v1/credentials";
    http_->responses[endpoint] = CredentialsJson("POD_AK_ONE", ExpiresIn(std::chrono::seconds(3)));
    const auto first = chain.GetAWSCredentials();
    ASSERT_EQ(first.GetAWSAccessKeyId(), "POD_AK_ONE");
    ASSERT_TRUE(first.GetExpiration().WasParseSuccessful());
    ASSERT_FALSE(first.IsExpired());

    ASSERT_EQ(std::remove(token.path().c_str()), 0);
    std::this_thread::sleep_until(first.GetExpiration().UnderlyingTimestamp());
    ASSERT_TRUE(first.IsExpired());
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    ASSERT_EQ(http_->requests.size(), 1u);

    std::ofstream(token.path()) << "pod-token-two";
    http_->responses.erase(endpoint);
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    ASSERT_GT(http_->requests.size(), 1u);
    EXPECT_EQ(http_->requests.back()->GetHeaderValue("authorization"), "pod-token-two");

    http_->responses[endpoint] = CredentialsJson("POD_AK_TWO");
    const auto recovered = chain.GetAWSCredentials();
    EXPECT_EQ(recovered.GetAWSAccessKeyId(), "POD_AK_TWO");
    EXPECT_FALSE(recovered.IsExpired());
    for (const auto& request : http_->requests) {
      EXPECT_EQ(request->GetUri().GetAuthority(), "169.254.170.23");
    }
  });
}

TEST_F(S3ProviderTest, MalformedContainerExpirationIsRejected) {
  RunIsolated([&] {
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    const auto endpoint = "169.254.170.23/v1/credentials";
    http_->responses[endpoint] = CredentialsJson("POD_AK", "not-a-timestamp");
    AwsCredentialsProviderChain chain;
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    ASSERT_EQ(http_->requests.size(), 1u);

    http_->responses.erase(endpoint);
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    ASSERT_GT(http_->requests.size(), 1u);

    http_->responses[endpoint] = CredentialsJson("RECOVERED_AK");
    EXPECT_EQ(chain.GetAWSCredentials().GetAWSAccessKeyId(), "RECOVERED_AK");
  });
}

TEST_F(S3ProviderTest, EcsRelativeUriPrecedesFullUri) {
  RunIsolated([&] {
    SetEnv("AWS_EC2_METADATA_DISABLED", "true");
    SetEnv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/task?version=2");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "ecs-token");
    http_->responses["169.254.170.2/v2/credentials/task"] = CredentialsJson("TASK_AK");

    AwsCredentialsProviderChain chain;
    EXPECT_EQ(chain.GetAWSCredentials().GetAWSAccessKeyId(), "TASK_AK");
    ASSERT_EQ(http_->requests.size(), 1u);
    EXPECT_EQ(http_->requests[0]->GetHeaderValue("authorization"), "ecs-token");
    EXPECT_EQ(http_->requests[0]->GetUri().GetQueryString(), "?version=2");
  });
}

TEST_F(S3ProviderTest, ContainerFailureDoesNotUseNodeRole) {
  RunIsolated([&] {
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::GeneralHTTPCredentialsProvider>(chain.GetProviders()[0]), nullptr);
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    ASSERT_FALSE(http_->requests.empty());
    for (const auto& request : http_->requests) {
      EXPECT_EQ(request->GetUri().GetAuthority(), "169.254.170.23");
    }
    // A later lookup must retry the same source even if the environment changes.
    ASSERT_EQ(unsetenv("AWS_CONTAINER_CREDENTIALS_FULL_URI"), 0);
    http_->responses["169.254.170.23/v1/credentials"] = CredentialsJson("RECOVERED_AK");
    EXPECT_EQ(chain.GetAWSCredentials().GetAWSAccessKeyId(), "RECOVERED_AK");
  });
}

TEST_F(S3ProviderTest, InvalidContainerEndpointDoesNotUseNodeRole) {
  RunIsolated([&] {
    for (const auto* uri :
         {"https:///v1/credentials", "http://example.com/v1/credentials", "http://169.254.169.254/latest/meta-data/",
          "   ", "file://127.0.0.1/creds", "https://bad host/creds", "http://127.0.0.256/creds",
          "http://127.0.0.1.example.com/creds", "http://[fd00:ec2::23/creds", "https://example.com:invalid/creds",
          "https://@example.com/creds", "http://127.0.0.1:/creds", "https://example.com:/creds",
          "http://[fd00:ec2::23]:/v1/credentials", "http://user:pass@127.0.0.1/creds", "http://127.0.0.1/creds#frag"}) {
      SCOPED_TRACE(uri);
      SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", uri);
      ExpectNoProvider();
    }

    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    for (const auto* relative : {"missing-leading-slash", "   "}) {
      SetEnv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", relative);
      ExpectNoProvider();
    }
  });
}

TEST_F(S3ProviderTest, InvalidInlineTokenDoesNotUseNodeRole) {
  RunIsolated([&] {
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    for (const auto* token : {"a\rb", "a\nb", "a\r\nb", "   "}) {
      SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN", token);
      ExpectNoProvider();
    }
  });
}

TEST_F(S3ProviderTest, InvalidContainerTokenFileDoesNotUseNodeRole) {
  RunIsolated([&] {
    TempFile token(std::string("pod-token\0extra", 15));
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    for (const auto* path : {token.path().c_str(), "/tmp"}) {
      SCOPED_TRACE(path);
      SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", path);
      AwsCredentialsProviderChain chain;
      ASSERT_EQ(chain.GetProviders().size(), 1u);
      EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
      EXPECT_TRUE(http_->requests.empty());
    }
  });
}

TEST_F(S3ProviderTest, ContainerTokenFileCanAppearAfterConstruction) {
  RunIsolated([&] {
    TempFile token("");
    ASSERT_EQ(std::remove(token.path().c_str()), 0);
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token.path());
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "ignored-inline-token");
    http_->responses["169.254.170.23/v1/credentials"] = CredentialsJson("POD_AK");

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    const auto chain = std::dynamic_pointer_cast<AwsCredentialsProviderChain>(options.credentials_provider);
    ASSERT_NE(chain, nullptr);
    ASSERT_EQ(chain->GetProviders().size(), 1u);
    EXPECT_TRUE(chain->GetAWSCredentials().IsEmpty());
    for (const auto* content : {"", "   ", "invalid\r\ntoken", "pod-token\r\n", "line1\nline2", "pod-token\n\n"}) {
      SCOPED_TRACE(content);
      TempFile projected(content);
      ASSERT_EQ(std::rename(projected.path().c_str(), token.path().c_str()), 0);
      EXPECT_TRUE(chain->GetAWSCredentials().IsEmpty());
    }
    ASSERT_TRUE(http_->requests.empty());

    std::ofstream(token.path()) << "pod-token-lf\n";
    EXPECT_EQ(chain->GetAWSCredentials().GetAWSAccessKeyId(), "POD_AK");
    ASSERT_EQ(http_->requests.size(), 1u);
    EXPECT_EQ(http_->requests[0]->GetHeaderValue("authorization"), "pod-token-lf");
  });
}

TEST_F(S3ProviderTest, EksIpv6PodIdentityDoesNotProbeImdsWithoutRegion) {
  RunIsolated([&] {
    ASSERT_EQ(unsetenv("AWS_REGION"), 0);
    ASSERT_EQ(unsetenv("AWS_DEFAULT_REGION"), 0);
    config_.region = "us-east-1";
    TempFile token("ipv6-token");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://[fd00:ec2::23]/v1/credentials");
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token.path());
    http_->responses["[fd00:ec2::23]/v1/credentials"] = CredentialsJson("IPV6_AK");

    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_TRUE(http_->requests.empty());
    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    EXPECT_TRUE(http_->requests.empty());
    EXPECT_EQ(options.credentials_provider->GetAWSCredentials().GetAWSAccessKeyId(), "IPV6_AK");
    ASSERT_EQ(http_->requests.size(), 1u);
    EXPECT_EQ(http_->requests[0]->GetUri().GetURIString(), "http://[fd00:ec2::23]/v1/credentials");
    EXPECT_EQ(http_->requests[0]->GetHeaderValue("authorization"), "ipv6-token");
  });
}

TEST_F(S3ProviderTest, ContainerFullUriPreservesPortAndQuery) {
  RunIsolated([&] {
    for (const auto* endpoint :
         {"https://example.com", "http://127.1.2.3", "http://localhost", "http://[::1]", "http://169.254.170.2"}) {
      const std::string uri = std::string(endpoint) + ":8080/creds?key=a%2Fb&version=1";
      SCOPED_TRACE(uri);
      SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", uri);
      AwsCredentialsProviderChain chain;
      ASSERT_EQ(chain.GetProviders().size(), 1u);
      EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
      ASSERT_FALSE(http_->requests.empty());
      EXPECT_EQ(http_->requests.back()->GetUri().GetURIString(), uri.c_str());
      http_->requests.clear();
    }
  });
}

TEST_F(S3ProviderTest, LegacyMetadataEnableSwitchIsIgnored) {
  RunIsolated([&] {
    SetEnv("AWS_EC2_METADATA_ENABLE", "false");
    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::InstanceProfileCredentialsProvider>(chain.GetProviders()[0]),
              nullptr);
  });
}

TEST_F(S3ProviderTest, InstanceProfileIsDefaultWhenNoOtherSourceIsConfigured) {
  RunIsolated([&] {
    http_->responses["169.254.169.254/latest/api/token"] = "imds-token";
    // The SDK's EC2InstanceProfileConfigLoader also requests the availability zone after loading credentials.
    http_->responses["169.254.169.254/latest/meta-data/placement/availability-zone"] = "us-east-1a";
    http_->responses["169.254.169.254/latest/meta-data/iam/security-credentials"] = "node-role";
    http_->responses["169.254.169.254/latest/meta-data/iam/security-credentials/node-role"] =
        CredentialsJson("NODE_AK");

    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::InstanceProfileCredentialsProvider>(chain.GetProviders()[0]),
              nullptr);
    EXPECT_EQ(chain.GetAWSCredentials().GetAWSAccessKeyId(), "NODE_AK");
  });
}

TEST_F(S3ProviderTest, MetadataDisabledWithoutAnotherSourceRejectsEmptyChain) {
  RunIsolated([&] {
    SetEnv("AWS_EC2_METADATA_ENABLE", "true");
    for (const auto* disabled : {"true", "TrUe"}) {
      SetEnv("AWS_EC2_METADATA_DISABLED", disabled);
      ExpectNoProvider();
    }
    SetEnv("AWS_EC2_METADATA_DISABLED", "false");
    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::InstanceProfileCredentialsProvider>(chain.GetProviders()[0]),
              nullptr);
  });
}

TEST_F(S3ProviderTest, EnvironmentAndProfilePrecedeCredentialProcessAndWebIdentity) {
  const std::string config_content =
      "[profile storage-test]\n"
      R"(credential_process = /bin/echo '{"Version":1,"AccessKeyId":"PROCESS_AK","SecretAccessKey":"PROCESS_SK"}')";
  RunIsolated(
      [&] {
        TempFile token("synthetic-web-identity-token");
        SetEnv("AWS_WEB_IDENTITY_TOKEN_FILE", token.path());
        SetEnv("AWS_ROLE_ARN", kRole);
        SetEnv("AWS_ACCESS_KEY_ID", "ENV_AK");
        SetEnv("AWS_SECRET_ACCESS_KEY", "ENV_SK");
        SetEnv("AWS_SESSION_TOKEN", "ENV_TOKEN");
        // A lower-priority, malformed container URI must not invalidate the selected source.
        SetEnv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "missing-leading-slash");
        TempFile credentials("[storage-test]\naws_access_key_id = SHARED_AK\naws_secret_access_key = SHARED_SK\n");
        SetEnv("AWS_SHARED_CREDENTIALS_FILE", credentials.path());
        Aws::Config::ReloadCachedCredentialsFile();

        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        const auto env = chain.GetAWSCredentials();
        EXPECT_EQ(env.GetAWSAccessKeyId(), "ENV_AK");
        EXPECT_EQ(env.GetSessionToken(), "ENV_TOKEN");
        ASSERT_EQ(unsetenv("AWS_ACCESS_KEY_ID"), 0);
        EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());

        AwsCredentialsProviderChain profile_chain;
        ASSERT_EQ(profile_chain.GetProviders().size(), 1u);
        EXPECT_EQ(profile_chain.GetAWSCredentials().GetAWSAccessKeyId(), "SHARED_AK");

        SetEnv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null");
        Aws::Config::ReloadCachedCredentialsFile();
        AwsCredentialsProviderChain process_chain;
        ASSERT_EQ(process_chain.GetProviders().size(), 1u);
        EXPECT_EQ(process_chain.GetAWSCredentials().GetAWSAccessKeyId(), "PROCESS_AK");
        EXPECT_TRUE(http_->requests.empty());
      },
      config_content);
}

TEST_F(S3ProviderTest, FailedCredentialProcessDoesNotFallBackToContainer) {
  RunIsolated(
      [&] {
        SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
        http_->responses["169.254.170.23/v1/credentials"] = CredentialsJson("POD_AK");
        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::ProcessCredentialsProvider>(chain.GetProviders()[0]), nullptr);
        EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
        EXPECT_TRUE(http_->requests.empty());
      },
      "[profile storage-test]\ncredential_process = /bin/false\n");
}

TEST_F(S3ProviderTest, SsoSessionWithoutTokenDoesNotFallBackToNode) {
  RunIsolated(
      [&] {
        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::SSOCredentialsProvider>(chain.GetProviders()[0]), nullptr);
        EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
        EXPECT_TRUE(http_->requests.empty());
      },
      "[profile storage-test]\nsso_session = test\nsso_account_id = 123456789012\nsso_role_name = test-role\n"
      "[sso-session test]\nsso_start_url = https://example.com/start\nsso_region = us-east-1\n");
}

TEST_F(S3ProviderTest, SsoPrecedesContainer) {
  const std::string config_content =
      "[profile storage-test]\nsso_start_url = https://example.com/start\nsso_region = us-east-1\n"
      "sso_account_id = 123456789012\nsso_role_name = test-role\n";
  RunIsolated(
      [&] {
        // The SDK looks for cached SSO tokens next to the shared credentials file.
        ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("s3_provider_"));
        SetEnv("AWS_SHARED_CREDENTIALS_FILE", dir->path().ToString() + "credentials");
        ASSERT_AND_ASSIGN(auto cache, dir->path().Join("sso/cache"));
        ASSERT_AND_ASSIGN(auto created, arrow::internal::CreateDirTree(cache));
        ASSERT_TRUE(created);
        using Aws::Utils::HashingUtils;
        const auto hash = HashingUtils::HexEncode(HashingUtils::CalculateSHA1("https://example.com/start"));
        std::ofstream(cache.ToString() + "/" + hash.c_str() + ".json")
            << R"({"accessToken":"sso-token","expiresAt":"2099-12-31T23:59:59Z"})";
        SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
        http_->responses["portal.sso.us-east-1.amazonaws.com/federation/credentials"] =
            R"({"roleCredentials":{"accessKeyId":"SSO_AK","secretAccessKey":"SSO_SK","sessionToken":"SSO_TOKEN",)"
            R"("expiration":4102444800000}})";

        AwsCredentialsProviderChain chain;
        ASSERT_EQ(chain.GetProviders().size(), 1u);
        EXPECT_EQ(chain.GetAWSCredentials().GetAWSAccessKeyId(), "SSO_AK");
        ASSERT_EQ(http_->requests.size(), 1u);
        EXPECT_EQ(http_->requests.front()->GetHeaderValue("x-amz-sso_bearer_token"), "sso-token");
      },
      config_content);
}

TEST_F(S3ProviderTest, AwsExplicitCredentialsTakePrecedenceOverEnvironment) {
  RunIsolated([&] {
    SetEnv("AWS_ACCESS_KEY_ID", "ENV_AK");
    SetEnv("AWS_SECRET_ACCESS_KEY", "ENV_SK");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    config_.use_iam = false;
    config_.access_key_id = "CONFIG_AK";
    config_.access_key_value = "CONFIG_SK";

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    const auto credentials = options.credentials_provider->GetAWSCredentials();
    EXPECT_EQ(credentials.GetAWSAccessKeyId(), "CONFIG_AK");
    EXPECT_EQ(credentials.GetAWSSecretKey(), "CONFIG_SK");
    EXPECT_TRUE(credentials.GetSessionToken().empty());
    EXPECT_TRUE(http_->requests.empty());
  });
}

}  // namespace
}  // namespace milvus_storage
