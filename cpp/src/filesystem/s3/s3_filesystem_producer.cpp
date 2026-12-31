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

#include "milvus-storage/filesystem/s3/s3_filesystem_producer.h"
#include "milvus-storage/common/log.h"
#include "milvus-storage/filesystem/fs.h"

#include <arpa/inet.h>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <utility>

#include <aws/core/auth/AWSCredentials.h>
#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/auth/GeneralHTTPCredentialsProvider.h>
#include <aws/core/auth/SSOCredentialsProvider.h>
#include <aws/core/auth/STSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/client/DefaultRetryStrategy.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/HttpClientFactory.h>
#include <aws/core/http/standard/StandardHttpRequest.h>
#include <aws/core/http/URI.h>
#include <aws/core/internal/AWSHttpResourceClient.h>
#include <aws/core/platform/Environment.h>
#include <aws/core/utils/StringUtils.h>
#include <aws/core/utils/logging/ConsoleLogSystem.h>
#include <aws/s3/model/CreateBucketRequest.h>
#include <aws/s3/model/DeleteBucketRequest.h>
#include <aws/s3/model/DeleteObjectRequest.h>
#include <aws/s3/model/GetObjectRequest.h>
#include <aws/s3/model/HeadBucketRequest.h>
#include <aws/s3/model/HeadObjectRequest.h>
#include <aws/s3/model/ListObjectsRequest.h>
#include <aws/s3/model/PutObjectRequest.h>
#include <aws/sts/STSClient.h>

#include <arrow/status.h>
#include <arrow/util/uri.h>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/macro.h"
#include "milvus-storage/filesystem/credential_broker.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/s3/provider/AwsCredentialBrokerProvider.h"
#include "milvus-storage/filesystem/s3/provider/AliyunSTSClient.h"
#include "milvus-storage/filesystem/s3/provider/TencentCloudSTSClient.h"
#include "milvus-storage/filesystem/s3/provider/TencentCloudOIDCAssumeRoleChainProvider.h"
#include "milvus-storage/filesystem/s3/provider/AliyunCredentialsProvider.h"
#include "milvus-storage/filesystem/s3/provider/AliyunOIDCAssumeRoleChainProvider.h"
#include "milvus-storage/filesystem/s3/provider/AliyunRAMCredentialsProvider.h"
#include "milvus-storage/filesystem/s3/provider/TencentCloudCredentialsProvider.h"
#include "milvus-storage/filesystem/s3/provider/HuaweiCloudCredentialsProvider.h"
#include "milvus-storage/filesystem/s3/provider/STSClientUtils.h"
#include "milvus-storage/filesystem/s3/provider/VolcengineCredentialsProvider.h"
#include "milvus-storage/filesystem/s3/provider/VolcengineOIDCAssumeRoleChainProvider.h"
#include "milvus-storage/filesystem/s3/s3_filesystem.h"
#include "milvus-storage/filesystem/s3/s3_global.h"
#include "milvus-storage/filesystem/s3/s3_options.h"
#include "milvus-storage/filesystem/tls_http_client.h"

namespace milvus_storage {

namespace {

constexpr const char* kTlsFactoryAllocationTag = "TlsHttpClientFactory";

// HttpClientFactory that creates TlsCurlHttpClient instances so the AWS SDK
// honors the configured minimum TLS version for S3-compatible providers.
class TlsHttpClientFactory : public Aws::Http::HttpClientFactory {
  public:
  explicit TlsHttpClientFactory(const std::string& tls_min_version) : tls_min_version_(tls_min_version) {}

  [[nodiscard]] std::shared_ptr<Aws::Http::HttpClient> CreateHttpClient(
      const Aws::Client::ClientConfiguration& config) const override {
#ifdef BUILD_GTEST
    // Enable curl verbose tracing in test builds so that TLS handshake details
    // (e.g. "SSL connection using TLSv1.3 / ...") are routed through the AWS SDK logger.
    auto traced_config = config;
    traced_config.enableHttpClientTrace = true;
    return Aws::MakeShared<TlsCurlHttpClient>(kTlsFactoryAllocationTag, traced_config, tls_min_version_);
#else
    return Aws::MakeShared<TlsCurlHttpClient>(kTlsFactoryAllocationTag, config, tls_min_version_);
#endif
  }

  [[nodiscard]] std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
      const Aws::String& uri, Aws::Http::HttpMethod method, const Aws::IOStreamFactory& streamFactory) const override {
    return CreateHttpRequest(Aws::Http::URI(uri), method, streamFactory);
  }

  [[nodiscard]] std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
      const Aws::Http::URI& uri,
      Aws::Http::HttpMethod method,
      const Aws::IOStreamFactory& streamFactory) const override {
    auto request = Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>(kTlsFactoryAllocationTag, uri, method);
    request->SetResponseStreamFactory(streamFactory);
    return request;
  }

  private:
  std::string tls_min_version_;
};

using HttpProvider = Aws::Auth::GeneralHTTPCredentialsProvider;

bool IsAllowedContainerUri(const Aws::String& full_uri) {
  // The SDK defaults unknown schemes to HTTPS and accepts malformed authorities.
  arrow::util::Uri parsed;
  if (!parsed.Parse(full_uri.c_str()).ok() || parsed.host().empty() || full_uri.find('#') != Aws::String::npos) {
    return false;
  }
  // Parsed fields cannot distinguish absent userinfo and port from empty ones.
  const auto separator = full_uri.find("://");
  if (separator == Aws::String::npos) {
    return false;
  }
  const auto start = separator + 3;
  const auto authority = full_uri.substr(start, full_uri.find_first_of("/?#", start) - start);
  if (authority.empty() || authority.find('@') != Aws::String::npos || authority.back() == ':') {
    return false;
  }
  const auto scheme = Aws::Utils::StringUtils::ToLower(parsed.scheme().c_str());
  const Aws::Http::URI uri(full_uri);
  const auto host = Aws::Utils::StringUtils::ToLower(uri.GetAuthority().c_str());
  if (scheme == "https") {
    return !host.empty();
  }
  if (scheme != "http") {
    return false;
  }
  // Validate the literal authority used by the HTTP client without resolving arbitrary hostnames.
  in_addr address{};
  return host == HttpProvider::AWS_ECS_CONTAINER_HOST || host == HttpProvider::AWS_EKS_CONTAINER_HOST ||
         host == "[fd00:ec2::23]" || host == "localhost" || host == "[::1]" || host == "[0:0:0:0:0:0:0:1]" ||
         (inet_pton(AF_INET, host.c_str(), &address) == 1 && (ntohl(address.s_addr) >> 24) == 127);
}

bool IsValidContainerToken(const Aws::String& token) {
  return token.find_first_of("\r\n") == Aws::String::npos && !Aws::Utils::StringUtils::Trim(token.c_str()).empty();
}

class ContainerCredentialsProvider final : public HttpProvider {
  public:
  ContainerCredentialsProvider(const std::shared_ptr<Aws::Internal::ECSCredentialsClient>& client,
                               const Aws::String& token_file)
      : HttpProvider(client), client_(client), token_file_(token_file) {}

  Aws::Auth::AWSCredentials GetAWSCredentials() override {
    const auto credentials = HttpProvider::GetAWSCredentials();
    // GeneralHTTPCredentialsProvider retains its cache on failed refresh. Reject expired or unparseable timestamps.
    return credentials.IsExpired() ? Aws::Auth::AWSCredentials{} : credentials;
  }

  private:
  void Reload() override {
    // The SDK holds m_reloadLock exclusively here. A projected token may appear or rotate between refreshes.
    if (!token_file_.empty()) {
      std::ifstream input(token_file_.c_str(), std::ios::binary);
      Aws::String token;
      std::getline(input, token, '\0');
      if (!token.empty() && token.back() == '\n') {
        token.pop_back();
      }
      if (!input.eof() || !IsValidContainerToken(token)) {
        return;
      }
      client_->SetToken(std::move(token));
    }
    HttpProvider::Reload();
  }

  const std::shared_ptr<Aws::Internal::ECSCredentialsClient> client_;
  const Aws::String token_file_;
};

std::shared_ptr<HttpProvider> MakeContainerProvider(const Aws::String& relative_uri, const Aws::String& full_uri) {
  if (relative_uri.empty() ? !IsAllowedContainerUri(full_uri) : relative_uri.front() != '/') {
    return nullptr;
  }
  const auto token_file = Aws::Environment::GetEnv(HttpProvider::AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE);
  Aws::String token;
  if (token_file.empty()) {
    token = Aws::Environment::GetEnv(HttpProvider::AWS_CONTAINER_AUTHORIZATION_TOKEN);
    if (!token.empty() && !IsValidContainerToken(token)) {
      return nullptr;
    }
  }

  // Match the SDK resource client's timeouts and retry budget, but disable IMDS before region discovery.
  Aws::Client::ClientConfiguration config(Aws::Client::ClientConfigurationInitValues{/*shouldDisableIMDS=*/true});
  config.maxConnections = 2;
  config.connectTimeoutMs = 1000;
  config.requestTimeoutMs = 1000;
  config.retryStrategy = std::make_shared<Aws::Client::DefaultRetryStrategy>(1, 1000);
  // ECSCredentialsClient concatenates endpoint and resource verbatim, including the query string.
  const char* endpoint = relative_uri.empty() ? full_uri.c_str() : "http://169.254.170.2";
  auto client =
      std::make_shared<Aws::Internal::ECSCredentialsClient>(config, relative_uri.c_str(), endpoint, token.c_str());
  return std::make_shared<ContainerCredentialsProvider>(client, token_file);
}

}  // namespace

AwsCredentialsProviderChain::AwsCredentialsProviderChain() {
  // Select the first configured source. A temporary failure must not switch the SDK to another identity.
  //
  //   Environment AK/SK? -------- yes --> Environment
  //           | no
  //   Shared profile AK/SK? ----- yes --> Shared credentials file
  //           | no
  //   credential_process? ------- yes --> Credential process
  //           | no
  //   Web identity token file? -- yes --> IRSA
  //           | no
  //   SSO session or start URL? - yes --> SSO
  //           | no
  //   Container URI? ------------ yes --> ECS / EKS (invalid configuration stops here)
  //           | no
  //   EC2 metadata disabled? ---- yes --> No provider
  //           | no
  //   EC2 instance profile
  if (!Aws::Environment::GetEnv("AWS_ACCESS_KEY_ID").empty() &&
      !Aws::Environment::GetEnv("AWS_SECRET_ACCESS_KEY").empty()) {
    AddProvider(std::make_shared<Aws::Auth::EnvironmentAWSCredentialsProvider>());
    return;
  }

  const auto profile_name = Aws::Auth::GetConfigProfileName();
  const auto credentials = Aws::Config::GetCachedCredentials(profile_name);
  if (!credentials.GetAWSAccessKeyId().empty() && !credentials.GetAWSSecretKey().empty()) {
    AddProvider(std::make_shared<Aws::Auth::ProfileConfigFileAWSCredentialsProvider>(profile_name.c_str()));
    return;
  }

  const auto profile = Aws::Config::GetCachedConfigProfile(profile_name);
  if (!profile.GetCredentialProcess().empty()) {
    AddProvider(std::make_shared<Aws::Auth::ProcessCredentialsProvider>(profile_name));
    return;
  }

  if (!Aws::Environment::GetEnv("AWS_WEB_IDENTITY_TOKEN_FILE").empty() ||
      !profile.GetValue("web_identity_token_file").empty()) {
    AddProvider(std::make_shared<Aws::Auth::STSAssumeRoleWebIdentityCredentialsProvider>());
    return;
  }

  if (profile.IsSsoSessionSet() || !profile.GetSsoStartUrl().empty()) {
    AddProvider(std::make_shared<Aws::Auth::SSOCredentialsProvider>(profile_name));
    return;
  }

  const auto relative_uri = Aws::Environment::GetEnv(HttpProvider::AWS_CONTAINER_CREDENTIALS_RELATIVE_URI);
  const auto full_uri = Aws::Environment::GetEnv(HttpProvider::AWS_CONTAINER_CREDENTIALS_FULL_URI);
  if (!relative_uri.empty() || !full_uri.empty()) {
    if (auto provider = MakeContainerProvider(relative_uri, full_uri)) {
      AddProvider(provider);
    }
    return;
  }

  const auto metadata_disabled = Aws::Environment::GetEnv("AWS_EC2_METADATA_DISABLED");
  if (Aws::Utils::StringUtils::ToLower(metadata_disabled.c_str()) != "true") {
    AddProvider(std::make_shared<Aws::Auth::InstanceProfileCredentialsProvider>());
  }
}

static std::unordered_map<std::string, S3LogLevel> LogLevel_Map = {
    {"off", S3LogLevel::Off},   {"fatal", S3LogLevel::Fatal}, {"error", S3LogLevel::Error}, {"warn", S3LogLevel::Warn},
    {"info", S3LogLevel::Info}, {"debug", S3LogLevel::Debug}, {"trace", S3LogLevel::Trace}};

arrow::Status S3FileSystemProducer::InitS3() {
  static std::once_flag s3_init_flag;
  static arrow::Status init_status = arrow::Status::OK();
  std::call_once(s3_init_flag, [this]() {
    S3GlobalOptions global_options;
    global_options.log_level = LogLevel_Map[config_.log_level];

    // tls_min_version only takes effect when use_ssl is enabled
    std::string tls_min_ver = (config_.use_ssl && !config_.tls_min_version.empty()) ? config_.tls_min_version : "";

    if (!tls_min_ver.empty()) {
      Aws::HttpOptions http_options;
      http_options.httpClientFactory_create_fn = [tls_min_ver]() {
        return Aws::MakeShared<TlsHttpClientFactory>(kTlsFactoryAllocationTag, tls_min_ver);
      };
      global_options.http_options = http_options;
      global_options.override_default_http_options = true;
    }

    auto status = InitializeS3(global_options);
    if (!status.ok()) {
      init_status = arrow::Status::Invalid("S3FileSystemProducer failed to initialize S3: ", status.ToString());
      return;
    }

    // Register cleanup on exit. atexit handlers must not throw, so log on failure.
    std::atexit([]() {
      auto status = EnsureS3Finalized();
      if (!status.ok()) {
        LOG_STORAGE_ERROR_ << "S3FileSystemProducer failed to finalize S3: " << status.ToString();
      }
    });
  });
  return init_status;
}

arrow::Result<S3Options> S3FileSystemProducer::CreateS3Options() {
  S3Options options;
  arrow::util::Uri uri_parser;

  options.scheme = config_.use_ssl ? "https" : "http";
  options.tls_min_version = config_.use_ssl ? config_.tls_min_version : "";
  ARROW_RETURN_NOT_OK(options.ConfigureTlsCaFile(config_.ssl_ca_cert));

  options.endpoint_override = config_.address;

  options.force_virtual_addressing = config_.use_virtual_host;
  if (config_.cloud_provider == kCloudProviderAliyun || config_.cloud_provider == kCloudProviderTencent ||
      config_.cloud_provider == kCloudProviderHuawei || config_.cloud_provider == kCloudProviderVolcengine) {
    options.force_virtual_addressing = true;
  }

  if (!config_.region.empty()) {
    options.region = config_.region;
  }

  options.request_timeout = config_.request_timeout_ms <= 0 ? DEFAULT_ARROW_FILESYSTEM_S3_REQUEST_TIMEOUT_SEC
                                                            : config_.request_timeout_ms / 1000.0;
  options.max_connections = config_.max_connections;
  options.crt_queue_sizes = config_.crt_queue_sizes;
  options.multi_part_upload_size = config_.multi_part_upload_size;
  options.cloud_provider = config_.cloud_provider;
  options.background_writes = config_.background_writes;
  options.use_crc32c_checksum = config_.use_crc32c_checksum;
  options.use_crt = config_.s3_use_crt;

  ARROW_RETURN_NOT_OK(ConfigureCredentials(options));
  return options;
}

arrow::Status S3FileSystemProducer::ConfigureCredentials(S3Options& options) {
  // Credential configuration priority:
  // 1. Shared credential broker for S3/S3-compatible providers, when configured
  // 2. AssumeRole (role_arn) — AWS (AssumeRole) or Aliyun (AssumeRoleWithOIDC)
  // 3. IAM — use provider-specific STS credential providers
  // 4. Explicit access key / secret key
  if (config_.IsAwsCredentialBrokerEnabled()) {
    // Both IAM and target-role requests must identify the actual cloud provider.
    const char* const csp = config_.cloud_provider == kCloudProviderAliyun    ? credential_broker::kCspAliyun
                            : config_.cloud_provider == kCloudProviderTencent ? credential_broker::kCspTencent
                                                                              : credential_broker::kCspAws;
    options.credentials_provider = std::make_shared<AwsCredentialBrokerProvider>(AwsCredentialBrokerConfig{
        .endpoint = config_.credential_endpoint,
        .region = config_.region,
        // Discard inactive target fields so provider equality reflects the IAM request identity.
        .role_arn = config_.use_iam ? "" : config_.role_arn,
        .external_id = config_.use_iam ? "" : config_.external_id,
        .duration_seconds = config_.load_frequency,
        .request_timeout_ms = config_.cred_request_timeout_ms,
        .use_iam = config_.use_iam,
        .csp = csp,
        .initial_retry_count = config_.cred_request_retry_count,
    });
    options.credentials_kind = S3CredentialsKind::Role;
  } else if (!config_.role_arn.empty()) {
    return ConfigureAssumeRoleCredentials(options);
  } else if (config_.use_iam) {
    auto provider = CreateCredentialsProvider();
    if (!provider) {
      return arrow::Status::Invalid("Unknown credentials provider, cloud provider: ", config_.cloud_provider);
    }
    if (config_.cloud_provider == kCloudProviderAWS) {
      // Reject a permanently empty chain. A configured source can retry transient failures on first use.
      if (std::static_pointer_cast<AwsCredentialsProviderChain>(provider)->GetProviders().empty()) {
        LOG_STORAGE_WARNING_ << "AWS IAM credential chain is empty. Check the container credential settings and "
                                "AWS_EC2_METADATA_DISABLED.";
        return arrow::Status::Invalid("No valid AWS IAM credentials provider configured");
      }
    } else {
      auto credentials = provider->GetAWSCredentials();
      assert(!credentials.GetAWSAccessKeyId().empty() && "AWS Access Key ID is empty");
      assert(!credentials.GetAWSSecretKey().empty() && "AWS Secret Key is empty");
    }
    options.credentials_provider = provider;
  } else {
    options.ConfigureAccessKey(config_.access_key_id, config_.access_key_value);
  }

  return arrow::Status::OK();
}

arrow::Status S3FileSystemProducer::ConfigureAssumeRoleCredentials(S3Options& options) const {
  LOG_STORAGE_DEBUG_ << "using AssumeRole credentials, cloud_provider=" << config_.cloud_provider
                     << ", role_arn=" << config_.role_arn
                     << ", external_id_set=" << (config_.external_id.empty() ? "false" : "true")
                     << ", load_frequency=" << config_.load_frequency;
  if (config_.cloud_provider == kCloudProviderAWS) {
    // Build the STS client here even without a region, which is what the SDK
    // provider would otherwise build, so that its attempts and retries are
    // bounded as for the other clouds. Keep IMDS enabled: the client signs
    // AssumeRole with the default credential chain, which on EC2 gets the
    // instance identity from IMDS.
    Aws::Client::ClientConfiguration sts_config;
    if (!config_.region.empty()) {
      sts_config.region = config_.region.c_str();
    }
    const auto sts_options = GetSTSRequestOptions();
    ApplySTSTimeouts(sts_config, sts_options);
    sts_config.retryStrategy =
        Aws::MakeShared<Aws::Client::DefaultRetryStrategy>("S3FileSystemProducer", sts_options.retry_count);
    auto sts_client = Aws::MakeShared<Aws::STS::STSClient>("S3FileSystemProducer", sts_config);
    options.ConfigureAssumeRoleCredentials(config_.role_arn, config_.session_name, config_.external_id,
                                           config_.load_frequency, sts_client);
  } else if (config_.cloud_provider == kCloudProviderAliyun) {
    return ConfigureAliyunAssumeRoleCredentials(options);
  } else if (config_.cloud_provider == kCloudProviderVolcengine) {
    return ConfigureVolcengineAssumeRoleCredentials(options);
  } else if (config_.cloud_provider == kCloudProviderTencent) {
    if (Aws::Environment::GetEnv("TKE_REGION").empty() || Aws::Environment::GetEnv("TKE_ROLE_ARN").empty() ||
        Aws::Environment::GetEnv("TKE_WEB_IDENTITY_TOKEN_FILE").empty() ||
        Aws::Environment::GetEnv("TKE_PROVIDER_ID").empty()) {
      return arrow::Status::Invalid(
          "Tencent role_arn requires TKE_REGION, TKE_ROLE_ARN, "
          "TKE_WEB_IDENTITY_TOKEN_FILE and TKE_PROVIDER_ID in process environment");
    }
    options.credentials_provider = Aws::MakeShared<TencentCloudOIDCAssumeRoleChainProvider>(
        "TencentCloudOIDCAssumeRoleChainProvider", config_.role_arn, config_.session_name, config_.external_id,
        GetSTSRequestOptions());
    options.credentials_kind = S3CredentialsKind::WebIdentity;
  } else {
    return arrow::Status::Invalid("role_arn not supported for cloud provider: ", config_.cloud_provider);
  }
  return arrow::Status::OK();
}

arrow::Status S3FileSystemProducer::ConfigureAliyunAssumeRoleCredentials(S3Options& options) const {
  // Two Aliyun AssumeRole flows are supported; the dispatcher picks one
  // explicitly via ALIYUN_ROLE_ARN_AUTH_MODE. No auto-
  // detect — a silent fallback during a missing-OIDC-token incident in
  // prod would be much harder to diagnose than an explicit mode switch.
  //
  //   unset / "oidc" (default): AssumeRoleWithOIDC. Used when pods carry
  //     K8s-injected ALIBABA_CLOUD_OIDC_TOKEN_FILE / OIDC_PROVIDER_ARN.
  //   "ram": ECS IMDS -> sts:AssumeRole. Used on plain ECS instances
  //     whose attached RAM role is trusted by the customer's target role.
  const auto auth_mode = Aws::Environment::GetEnv("ALIYUN_ROLE_ARN_AUTH_MODE");
  if (auth_mode == "ram") {
    if (config_.load_frequency > 0) {
      LOG_STORAGE_WARNING_ << "Aliyun RAM AssumeRole refresh grace is fixed; load_frequency ignored";
    }
    options.credentials_provider = Aws::MakeShared<AliyunRAMCredentialsProvider>(
        "AliyunRAMCredentialsProvider", config_.role_arn, config_.session_name, config_.external_id,
        GetSTSRequestOptions());
    options.credentials_kind = S3CredentialsKind::Role;
  } else {
    // OIDC chain path: the machine identity (token file, provider ARN,
    // and the same-account role to assume in step 1) must all live in
    // process env. Fail fast if any is missing so the misconfig surfaces
    // here rather than as a silent anonymous OSS request later.
    if (Aws::Environment::GetEnv("ALIBABA_CLOUD_OIDC_TOKEN_FILE").empty() ||
        Aws::Environment::GetEnv("ALIBABA_CLOUD_OIDC_PROVIDER_ARN").empty() ||
        Aws::Environment::GetEnv("ALIBABA_CLOUD_ROLE_ARN").empty()) {
      return arrow::Status::Invalid(
          "Aliyun role_arn requires ALIBABA_CLOUD_OIDC_TOKEN_FILE, "
          "ALIBABA_CLOUD_OIDC_PROVIDER_ARN and ALIBABA_CLOUD_ROLE_ARN "
          "in process environment (or set ALIYUN_ROLE_ARN_AUTH_MODE=ram "
          "for ECS IMDS-based AssumeRole)");
    }
    if (config_.load_frequency > 0) {
      LOG_STORAGE_WARNING_ << "Aliyun OIDC chain AssumeRole refresh grace is fixed; load_frequency ignored";
    }
    // Two-step chain: env-driven AssumeRoleWithOIDC for the machine
    // identity role (account A) -> sts:AssumeRole into the customer's
    // target role (account B). The previous single-step variant fed
    // config_.role_arn straight into AssumeRoleWithOIDC, which Aliyun
    // rejects whenever RoleArn and OIDCProviderArn live in different
    // accounts (the cross-tenant case this provider exists for).
    // external_id is forwarded to step 2 only — Aliyun's
    // AssumeRoleWithOIDC has no ExternalId concept.
    options.credentials_provider = Aws::MakeShared<AliyunOIDCAssumeRoleChainProvider>(
        "AliyunOIDCAssumeRoleChainProvider", config_.role_arn, config_.session_name, config_.external_id,
        GetSTSRequestOptions());
    options.credentials_kind = S3CredentialsKind::WebIdentity;
  }
  return arrow::Status::OK();
}

arrow::Status S3FileSystemProducer::ConfigureVolcengineAssumeRoleCredentials(S3Options& options) const {
  // Two-step chain: env-driven AssumeRoleWithOIDC for the machine-identity
  // role (VOLCENGINE_OIDC_ROLE_TRN, the big account) -> sts:AssumeRole into
  // the customer's target role (config_.role_arn, from extfs.role_arn, a
  // different account). The previous single-step variant fed
  // config_.role_arn straight into AssumeRoleWithOIDC, which Volcengine STS
  // rejects whenever the OIDC IdP and RoleTrn live in different accounts
  // (the cross-tenant external-table case). The chain provider degrades to
  // step-1 credentials automatically when the target role is empty or equals
  // the machine role, so historical single-account role_arn deployments are
  // unaffected.
  //
  // Both the machine-identity token file and the machine role trn must live
  // in process env. Fail fast if either is missing so the misconfig surfaces
  // here rather than as an empty-credential request later.
  if (Aws::Environment::GetEnv("VOLCENGINE_OIDC_TOKEN_FILE").empty() ||
      Aws::Environment::GetEnv("VOLCENGINE_OIDC_ROLE_TRN").empty()) {
    return arrow::Status::Invalid(
        "Volcengine role_arn requires VOLCENGINE_OIDC_TOKEN_FILE and "
        "VOLCENGINE_OIDC_ROLE_TRN in process environment (VKE-injected OIDC "
        "web-identity token and the big-account machine role for the "
        "AssumeRoleWithOIDC step)");
  }
  if (!config_.external_id.empty()) {
    LOG_STORAGE_WARNING_ << "Volcengine AssumeRole has no ExternalId; external_id ignored";
  }
  // load_frequency flows through to both STS hops as DurationSeconds. The
  // inner STS client clamps the value into Volcengine's [900, 43200]
  // window; the refresh grace itself is a separate 3-minute watermark.
  options.credentials_provider = Aws::MakeShared<VolcengineOIDCAssumeRoleChainProvider>(
      "VolcengineOIDCAssumeRoleChainProvider", config_.role_arn, config_.session_name, config_.load_frequency,
      GetSTSRequestOptions());
  options.credentials_kind = S3CredentialsKind::WebIdentity;
  return arrow::Status::OK();
}

STSRequestOptions S3FileSystemProducer::GetSTSRequestOptions() const {
  return {static_cast<long>(config_.cred_request_timeout_ms), config_.cred_request_retry_count};
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> S3FileSystemProducer::CreateCredentialsProvider() {
  if (config_.cloud_provider == kCloudProviderAWS) {
    return CreateAwsCredentialsProvider();
  }
  if (config_.cloud_provider == kCloudProviderAliyun) {
    return CreateAliyunCredentialsProvider();
  }
  if (config_.cloud_provider == kCloudProviderTencent) {
    return CreateTencentCredentialsProvider();
  }
  if (config_.cloud_provider == kCloudProviderHuawei) {
    return CreateHuaweiCredentialsProvider();
  }
  if (config_.cloud_provider == kCloudProviderVolcengine) {
    return CreateVolcengineCredentialsProvider();
  }
  return nullptr;
}

// Factories below deliberately do not cache a `static` instance:
// - FilesystemCache dedupes one level up (fs.cpp:223).
// - Provider construction is cheap; STS I/O happens lazily in GetAWSCredentials().
// - Per-tenant role_arn requires multiple instances per process; `static` defeats that.
// - `static` + AWS SDK has a shutdown-order hazard (Aws::ShutdownAPI runs before static dtors).

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> S3FileSystemProducer::CreateHuaweiCredentialsProvider() {
  return Aws::MakeShared<HuaweiCloudSTSAssumeRoleWebIdentityCredentialsProvider>(
      "HuaweiCloudSTSAssumeRoleWebIdentityCredentialsProvider", GetSTSRequestOptions());
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> S3FileSystemProducer::CreateVolcengineCredentialsProvider() {
  return Aws::MakeShared<VolcengineSTSAssumeRoleWebIdentityCredentialsProvider>(
      "VolcengineSTSAssumeRoleWebIdentityCredentialsProvider", config_.load_frequency, GetSTSRequestOptions());
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> S3FileSystemProducer::CreateAwsCredentialsProvider() {
  return std::make_shared<AwsCredentialsProviderChain>();
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> S3FileSystemProducer::CreateAliyunCredentialsProvider() {
  return Aws::MakeShared<AliyunSTSAssumeRoleWebIdentityCredentialsProvider>(
      "AliyunSTSAssumeRoleWebIdentityCredentialsProvider", GetSTSRequestOptions());
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> S3FileSystemProducer::CreateTencentCredentialsProvider() {
  return Aws::MakeShared<TencentCloudSTSAssumeRoleWebIdentityCredentialsProvider>(
      "TencentCloudSTSAssumeRoleWebIdentityCredentialsProvider", GetSTSRequestOptions());
}

arrow::Result<ArrowFileSystemPtr> S3FileSystemProducer::Make() {
  ARROW_RETURN_NOT_OK(InitS3());

  ARROW_ASSIGN_OR_RAISE(auto s3_options, CreateS3Options());
  return S3FileSystem::Make(s3_options);
}

}  // namespace milvus_storage
