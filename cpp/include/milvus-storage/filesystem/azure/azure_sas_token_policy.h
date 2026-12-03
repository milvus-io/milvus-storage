// Copyright 2026 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <arrow/result.h>
#include <azure/core/http/policies/policy.hpp>
#include <azure/core/http/transport.hpp>

#include "milvus-storage/common/constants.h"

namespace milvus_storage::fs {

struct AzureSasBrokerConfig {
  std::string endpoint;
  std::string region;
  std::string bucket;
  std::string client_id;
  std::string tenant_id;
  std::string account_name;
  int32_t duration_seconds = 900;
  int64_t request_timeout_ms = DEFAULT_CREDENTIAL_REQUEST_TIMEOUT_MS;
  bool use_iam = false;
  int32_t initial_retry_count = DEFAULT_CREDENTIAL_REQUEST_RETRY_COUNT;

  bool operator==(const AzureSasBrokerConfig& other) const = default;
};

class AzureSasTokenPolicy final : public Azure::Core::Http::Policies::HttpPolicy {
  public:
  using TimePoint = std::chrono::system_clock::time_point;
  using Clock = std::function<TimePoint()>;

  explicit AzureSasTokenPolicy(AzureSasBrokerConfig config,
                               std::shared_ptr<Azure::Core::Http::HttpTransport> transport = nullptr,
                               Clock clock = {});
  AzureSasTokenPolicy(const AzureSasTokenPolicy&) = default;
  ~AzureSasTokenPolicy() override;

  std::unique_ptr<Azure::Core::Http::Policies::HttpPolicy> Clone() const override;

  std::unique_ptr<Azure::Core::Http::RawResponse> Send(Azure::Core::Http::Request& request,
                                                       Azure::Core::Http::Policies::NextHttpPolicy next_policy,
                                                       const Azure::Core::Context& context) const override;

  [[nodiscard]] bool Equals(const AzureSasTokenPolicy& other) const;

  private:
  struct SharedState;

  arrow::Result<std::string> FetchSasToken(TimePoint now, TimePoint* expires_at) const;
  arrow::Result<std::string> GetSasToken(const Azure::Core::Context& context) const;
  [[nodiscard]] static bool IsFresh(TimePoint expires_at, TimePoint now);

  std::shared_ptr<SharedState> state_;
};

}  // namespace milvus_storage::fs
