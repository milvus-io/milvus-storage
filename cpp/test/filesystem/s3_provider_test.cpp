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

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <aws/core/auth/GeneralHTTPCredentialsProvider.h>
#include <aws/core/auth/STSCredentialsProvider.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/standard/StandardHttpResponse.h>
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

std::string CredentialsJson(const std::string& key, const std::string& expiration = "2099-12-31T23:59:59Z") {
  return R"({"Code":"Success","AccessKeyId":")" + key +
         R"(","SecretAccessKey":"TEST_SK","Token":"TEST_SESSION_TOKEN","Expiration":")" + expiration + R"("})";
}

class S3ProviderTest : public ::testing::Test {
  protected:
  void RunIsolated(const std::function<void()>& test) {
    const auto provider = GetEnvVar(ENV_VAR_CLOUD_PROVIDER);
    if (provider.ok() && provider.ValueOrDie() != "aws") {
      GTEST_SKIP() << "S3 provider tests only run for AWS provider";
    }

    // The SDK has no way to restore a previous HTTP factory. Initialize it only in a fresh process.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    ASSERT_EXIT(RunChild(test), ::testing::ExitedWithCode(0), "");
  }

  void RunChild(const std::function<void()>& test) {
    InitializeProvider();
    if (!HasFatalFailure()) {
      test();
    }
    http_.reset();
    EXPECT_TRUE(EnsureS3Finalized().ok());

    // GoogleTest suppresses listeners in death test children. Forward assertion details to the parent.
    const auto* result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
    for (int i = 0; i < result->total_part_count(); ++i) {
      std::cerr << result->GetTestPartResult(i);
    }
    std::_Exit(HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
  }

  void InitializeProvider() {
    for (const auto* name :
         {"AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_ROLE_ARN", "AWS_ROLE_SESSION_NAME",
          "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
          "AWS_CONTAINER_AUTHORIZATION_TOKEN", "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "AWS_EC2_METADATA_DISABLED"}) {
      ASSERT_EQ(unsetenv(name), 0);
    }
    SetEnv("AWS_ACCESS_KEY_ID", "ENV_AK");
    SetEnv("AWS_SECRET_ACCESS_KEY", "ENV_SK");
    SetEnv("AWS_SESSION_TOKEN", "ENV_TOKEN");
    SetEnv("AWS_PROFILE", "storage-test");
    SetEnv("AWS_DEFAULT_PROFILE", "storage-test");
    SetEnv("AWS_CONFIG_FILE", "/dev/null");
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
};

TEST_F(S3ProviderTest, FailedWebIdentityDoesNotFallBackToContainerOrNode) {
  RunIsolated([&] {
    SetEnv("AWS_WEB_IDENTITY_TOKEN_FILE", "/dev/null/missing");
    SetEnv("AWS_ROLE_ARN", kRole);
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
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
  RunIsolated([&] {
    TempFile config(
        "[profile storage-test]\nweb_identity_token_file = /dev/null/missing\nrole_arn = " + std::string(kRole) + "\n");
    SetEnv("AWS_CONFIG_FILE", config.path());
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    Aws::Config::ReloadCachedConfigFile();

    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(
        std::dynamic_pointer_cast<Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>(chain.GetProviders()[0]),
        nullptr);
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    EXPECT_TRUE(http_->requests.empty());
  });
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

TEST_F(S3ProviderTest, EksPodIdentityIgnoresStaticKeysAndRefreshesTokenFile) {
  RunIsolated([&] {
    TempFile token("pod-token-one");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token.path());
    auto& response = http_->responses["169.254.170.23/v1/credentials"];
    response = CredentialsJson("POD_AK_ONE", "2000-01-01T00:00:00Z");

    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    EXPECT_TRUE(http_->requests.empty());
    EXPECT_EQ(options.credentials_provider->GetAWSCredentials().GetAWSAccessKeyId(), "POD_AK_ONE");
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

TEST_F(S3ProviderTest, EcsRelativeUriPrecedesFullUri) {
  RunIsolated([&] {
    SetEnv("AWS_EC2_METADATA_DISABLED", "true");
    SetEnv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/task");
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "ecs-token");
    http_->responses["169.254.170.2/v2/credentials/task"] = CredentialsJson("TASK_AK");

    AwsCredentialsProviderChain chain;
    EXPECT_EQ(chain.GetAWSCredentials().GetAWSAccessKeyId(), "TASK_AK");
    ASSERT_EQ(http_->requests.size(), 1u);
    EXPECT_EQ(http_->requests[0]->GetHeaderValue("authorization"), "ecs-token");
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
    SetEnv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "missing-leading-slash");
    ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
    const auto chain = std::dynamic_pointer_cast<AwsCredentialsProviderChain>(options.credentials_provider);
    ASSERT_NE(chain, nullptr);
    EXPECT_TRUE(chain->GetProviders().empty());
    EXPECT_TRUE(chain->GetAWSCredentials().IsEmpty());
    EXPECT_TRUE(http_->requests.empty());
  });
}

TEST_F(S3ProviderTest, UnreadableContainerTokenFileDoesNotUseNodeRole) {
  RunIsolated([&] {
    SetEnv("AWS_CONTAINER_CREDENTIALS_FULL_URI", kPodUri);
    SetEnv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "/dev/null/missing");
    AwsCredentialsProviderChain chain;
    EXPECT_TRUE(chain.GetProviders().empty());
    EXPECT_TRUE(chain.GetAWSCredentials().IsEmpty());
    EXPECT_TRUE(http_->requests.empty());
  });
}

TEST_F(S3ProviderTest, NoWorkloadUsesInstanceProfileByDefaultAndIgnoresStaticKeys) {
  RunIsolated([&] {
    http_->responses["169.254.169.254/latest/api/token"] = "imds-token";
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

TEST_F(S3ProviderTest, MetadataDisabledIgnoresStaticEnvironmentAndProfileKeys) {
  RunIsolated([&] {
    TempFile config("[profile storage-test]\naws_access_key_id = PROFILE_AK\naws_secret_access_key = PROFILE_SK\n");
    TempFile credentials("[storage-test]\naws_access_key_id = SHARED_AK\naws_secret_access_key = SHARED_SK\n");
    SetEnv("AWS_CONFIG_FILE", config.path());
    SetEnv("AWS_SHARED_CREDENTIALS_FILE", credentials.path());
    Aws::Config::ReloadCachedConfigFile();
    Aws::Config::ReloadCachedCredentialsFile();
    ASSERT_EQ(Aws::Auth::ProfileConfigFileAWSCredentialsProvider().GetAWSCredentials().GetAWSAccessKeyId(),
              "SHARED_AK");
    for (const auto* disabled : {"true", "TrUe"}) {
      SetEnv("AWS_EC2_METADATA_DISABLED", disabled);
      ASSERT_AND_ASSIGN(auto options, S3FileSystemProducer(config_).CreateS3Options());
      const auto chain = std::dynamic_pointer_cast<AwsCredentialsProviderChain>(options.credentials_provider);
      ASSERT_NE(chain, nullptr);
      EXPECT_TRUE(chain->GetProviders().empty());
      EXPECT_TRUE(chain->GetAWSCredentials().IsEmpty());
    }
    EXPECT_TRUE(http_->requests.empty());

    SetEnv("AWS_EC2_METADATA_DISABLED", "false");
    AwsCredentialsProviderChain chain;
    ASSERT_EQ(chain.GetProviders().size(), 1u);
    EXPECT_NE(std::dynamic_pointer_cast<Aws::Auth::InstanceProfileCredentialsProvider>(chain.GetProviders()[0]),
              nullptr);
  });
}

TEST_F(S3ProviderTest, AwsExplicitCredentialsTakePrecedenceOverEnvironment) {
  RunIsolated([&] {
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
