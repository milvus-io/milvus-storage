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

#include "milvus-storage/filesystem/s3/provider/AliyunRAMCredentialsProvider.h"

#include "milvus-storage/common/log.h"

#include <sstream>
#include <string>

#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/client/DefaultRetryStrategy.h>
#include <aws/core/http/HttpClient.h>
#include <aws/core/http/HttpClientFactory.h>
#include <aws/core/http/HttpRequest.h>
#include <aws/core/http/HttpResponse.h>
#include <aws/core/utils/DateTime.h>
#include <aws/core/utils/StringUtils.h>
#include <aws/core/utils/UUID.h>
#include <aws/core/utils/json/JsonSerializer.h>
#include <aws/core/utils/memory/AWSMemory.h>
#include <aws/core/utils/memory/stl/AWSStringStream.h>

namespace milvus_storage {

static const char kLogTag[] = "AliyunRAMCredentialsProvider";
// Refresh credentials when less than this many ms remain until expiry.
// Matches the OIDC provider.
static const int kRefreshGraceMs = 180 * 1000;

// Aliyun ECS metadata service (link-local, HTTP only).
static const char kImdsHost[] = "http://100.100.100.200";
static const char kImdsRoleListPath[] = "/latest/meta-data/ram/security-credentials/";
static const char kImdsV2TokenPath[] = "/latest/api/token";
static const char kImdsV2TtlHeader[] = "X-aliyun-ecs-metadata-token-ttl-seconds";
static const char kImdsV2TokenHeader[] = "X-aliyun-ecs-metadata-token";
// IMDS caps V2 session token TTL at 6h. We only need the token across the
// two GETs that follow a PUT, so anything positive works; this matches what
// Aliyun's own SDKs request.
static const int kImdsV2TtlSecs = 21600;

namespace {

std::shared_ptr<Aws::Http::HttpClient> MakeImdsHttpClient(const long request_timeout_ms) {
  Aws::Client::ClientConfiguration cfg(Aws::Client::ClientConfigurationInitValues{/*shouldDisableIMDS=*/true});
  cfg.scheme = Aws::Http::Scheme::HTTP;
  // IMDS answers in milliseconds on a healthy VM; a multi-second stall means
  // the service is unreachable (e.g. not an ECS). Short caps keep a broken
  // refresh from blocking callers holding the credentials lock.
  cfg.connectTimeoutMs = 2000;
  cfg.requestTimeoutMs = request_timeout_ms;
  // The IMDS calls run under the reload lock as well; bound each whole request.
  cfg.httpRequestTimeoutMs = request_timeout_ms;
  cfg.retryStrategy = Aws::MakeShared<Aws::Client::DefaultRetryStrategy>(kLogTag, 0 /*maxRetries*/);
  return Aws::Http::CreateHttpClient(cfg);
}

std::string ReadBody(const std::shared_ptr<Aws::Http::HttpResponse>& resp) {
  if (!resp)
    return {};
  std::ostringstream ss;
  ss << resp->GetResponseBody().rdbuf();
  return ss.str();
}

// Empty return means IMDSv2 is unavailable — caller must fall back to V1.
std::string TryImdsV2Token(Aws::Http::HttpClient& http) {
  const std::string url = std::string(kImdsHost) + kImdsV2TokenPath;
  auto req = Aws::Http::CreateHttpRequest(url, Aws::Http::HttpMethod::HTTP_PUT,
                                          Aws::Utils::Stream::DefaultResponseStreamFactoryMethod);
  req->SetHeaderValue(kImdsV2TtlHeader, std::to_string(kImdsV2TtlSecs).c_str());
  req->SetContentLength("0");
  req->SetUserAgent(Aws::Client::ComputeUserAgentString());

  auto resp = http.MakeRequest(req);
  if (!resp || resp->GetResponseCode() != Aws::Http::HttpResponseCode::OK) {
    return {};
  }
  auto token = ReadBody(resp);
  return std::string(Aws::Utils::StringUtils::Trim(token.c_str()).c_str());
}

std::shared_ptr<Aws::Http::HttpRequest> MakeImdsGet(const std::string& url, const std::string& v2_token) {
  auto req = Aws::Http::CreateHttpRequest(url, Aws::Http::HttpMethod::HTTP_GET,
                                          Aws::Utils::Stream::DefaultResponseStreamFactoryMethod);
  if (!v2_token.empty()) {
    req->SetHeaderValue(kImdsV2TokenHeader, v2_token.c_str());
  }
  req->SetUserAgent(Aws::Client::ComputeUserAgentString());
  return req;
}

struct ImdsCreds {
  std::string access_key_id;
  std::string access_key_secret;
  std::string security_token;
};

bool FetchImdsCreds(const long request_timeout_ms, ImdsCreds& out) {
  auto http = MakeImdsHttpClient(request_timeout_ms);
  if (!http)
    return false;

  // V2 first; an empty return drops us back to V1-style bare GETs. Probing
  // order is cheap — one PUT — and lets the same code path cover both
  // "hardened mode" and V1-only instances.
  const std::string v2_token = TryImdsV2Token(*http);

  auto list_req = MakeImdsGet(std::string(kImdsHost) + kImdsRoleListPath, v2_token);
  auto list_resp = http->MakeRequest(list_req);
  if (!list_resp || list_resp->GetResponseCode() != Aws::Http::HttpResponseCode::OK) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS role list request failed; no RAM role attached to this ECS?", kLogTag);
    return false;
  }
  const auto role_name = std::string(Aws::Utils::StringUtils::Trim(ReadBody(list_resp).c_str()).c_str());
  if (role_name.empty()) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS returned empty role name", kLogTag);
    return false;
  }

  const std::string creds_url = std::string(kImdsHost) + kImdsRoleListPath + role_name;
  auto creds_req = MakeImdsGet(creds_url, v2_token);
  auto creds_resp = http->MakeRequest(creds_req);
  if (!creds_resp || creds_resp->GetResponseCode() != Aws::Http::HttpResponseCode::OK) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS credentials request failed for role {}", kLogTag, role_name);
    return false;
  }

  Aws::Utils::Json::JsonValue json(ReadBody(creds_resp).c_str());
  if (!json.WasParseSuccessful() || !json.View().IsObject()) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS credentials JSON parse failed", kLogTag);
    return false;
  }
  auto fields = json.View().GetAllObjects();
  if (fields.count("Code") && (!fields.at("Code").IsString() || fields.at("Code").AsString() != "Success")) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS credentials response reported non-Success Code", kLogTag);
    return false;
  }
  for (const char* name : {"AccessKeyId", "AccessKeySecret", "SecurityToken", "Expiration"}) {
    if (!fields.count(name) || !fields.at(name).IsString() ||
        Aws::Utils::StringUtils::Trim(fields.at(name).AsString().c_str()).empty()) {
      LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS credentials response missing or invalid '{}'", kLogTag, name);
      return false;
    }
  }
  const Aws::Utils::DateTime expiration(
      Aws::Utils::StringUtils::Trim(fields.at("Expiration").AsString().c_str()).c_str(),
      Aws::Utils::DateFormat::ISO_8601);
  if (!expiration.WasParseSuccessful() || expiration <= Aws::Utils::DateTime::Now()) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] IMDS credentials response has invalid or expired 'Expiration'", kLogTag);
    return false;
  }
  out.access_key_id = fields.at("AccessKeyId").AsString();
  out.access_key_secret = fields.at("AccessKeySecret").AsString();
  out.security_token = fields.at("SecurityToken").AsString();
  return true;
}

}  // namespace

AliyunRAMCredentialsProvider::AliyunRAMCredentialsProvider(const Aws::String& role_arn,
                                                           const Aws::String& role_session_name,
                                                           const Aws::String& external_id,
                                                           const STSRequestOptions& sts_options)
    : m_roleArn(role_arn),
      m_roleSessionName(role_session_name),
      m_externalId(external_id),
      m_imdsRequestTimeoutMs(sts_options.timeout_ms) {
  if (m_roleSessionName.empty()) {
    m_roleSessionName = Aws::Utils::UUID::RandomUUID();
  }

  Aws::Client::ClientConfiguration cfg(Aws::Client::ClientConfigurationInitValues{/*shouldDisableIMDS=*/true});
  cfg.scheme = Aws::Http::Scheme::HTTPS;
  ApplySTSTimeouts(cfg, sts_options);
  cfg.retryStrategy = Aws::MakeShared<Aws::Client::DefaultRetryStrategy>(kLogTag, sts_options.retry_count);
  m_stsClient = Aws::MakeUnique<AliyunRAMSTSClient>(kLogTag, cfg);

  LOG_STORAGE_INFO_ << fmt::format("[{}] Created RAM provider for role_arn={} session={} external_id_set={}", kLogTag,
                                   m_roleArn, m_roleSessionName, !m_externalId.empty());
}

Aws::Auth::AWSCredentials AliyunRAMCredentialsProvider::GetAWSCredentials() {
  RefreshIfExpired();
  Aws::Utils::Threading::ReaderLockGuard guard(m_reloadLock);
  if (m_credentials.IsExpired()) {
    return {};
  }
  return m_credentials;
}

bool AliyunRAMCredentialsProvider::ExpiresSoon() const {
  return ((m_credentials.GetExpiration() - Aws::Utils::DateTime::Now()).count() < kRefreshGraceMs);
}

void AliyunRAMCredentialsProvider::RefreshIfExpired() {
  Aws::Utils::Threading::ReaderLockGuard guard(m_reloadLock);
  if (!m_credentials.IsEmpty() && !ExpiresSoon()) {
    return;
  }

  guard.UpgradeToWriterLock();
  if (!m_credentials.IsExpiredOrEmpty() && !ExpiresSoon()) {
    return;
  }

  Reload();
}

void AliyunRAMCredentialsProvider::Reload() {
  LOG_STORAGE_INFO_ << fmt::format("[{}] Credentials missing or expiring; refreshing via IMDS → AssumeRole.", kLogTag);

  ImdsCreds imds;
  if (!FetchImdsCreds(m_imdsRequestTimeoutMs, imds)) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] Failed to fetch ECS IMDS credentials", kLogTag);
    return;
  }

  AliyunRAMSTSClient::AssumeRoleRequest req;
  req.callerAccessKeyId = imds.access_key_id.c_str();
  req.callerAccessKeySecret = imds.access_key_secret.c_str();
  req.callerSecurityToken = imds.security_token.c_str();
  req.roleArn = m_roleArn;
  req.roleSessionName = m_roleSessionName;
  req.externalId = m_externalId;
  LOG_STORAGE_INFO_ << fmt::format("[{}] Sending AssumeRole request; external_id_set={}", kLogTag,
                                   !req.externalId.empty());

  auto res = m_stsClient->GetAssumeRoleCredentials(req);
  if (res.creds.IsExpiredOrEmpty()) {
    LOG_STORAGE_ERROR_ << fmt::format("[{}] AssumeRole returned invalid or expired credentials", kLogTag);
    return;
  }
  m_credentials = std::move(res.creds);
  LOG_STORAGE_INFO_ << fmt::format("[{}] AssumeRole succeeded; expires={}", kLogTag,
                                   m_credentials.GetExpiration().ToGmtString(Aws::Utils::DateFormat::ISO_8601));
}

}  // namespace milvus_storage
