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

#include "milvus-storage/format/paimon/paimon_common.h"

#include <cstdlib>

#include <arrow/util/base64.h>
#include <arrow/util/uri.h>

#include "paimon/paimon_bridge.h"
#include "runtime/bridge_util.h"

namespace milvus_storage::paimon {

// Native test-writer options only. Production reads use the supplied C++
// filesystem and credential-free identity options, as in Iceberg.
arrow::Result<std::unordered_map<std::string, std::string>> ToStorageOptions(const ArrowFileSystemConfig& config) {
  std::unordered_map<std::string, std::string> options;
  auto set = [&options](const std::string& key, const std::string& value) {
    if (!value.empty()) {
      options[key] = value;
    }
  };
  auto endpoint = [&config]() {
    return config.address.empty() ? std::string{} : StorageUri::BuildEndpointUrl(config.address, config.use_ssl);
  };

  if (config.storage_type == "local") {
    return options;
  }
  // The native test writer does not share the C++ credential providers.
  // Reject delegated credentials instead of falling back to another source.
  if (!config.credential_endpoint.empty() &&
      (config.cloud_provider == kCloudProviderGCP || config.cloud_provider == kCloudProviderAzure)) {
    return arrow::Status::NotImplemented("Paimon credential broker authentication is not supported");
  }
  if (!config.role_arn.empty()) {
    return arrow::Status::NotImplemented("Paimon role ARN credentials are not supported");
  }
  if (!config.gcp_target_service_account.empty()) {
    return arrow::Status::NotImplemented("Paimon GCS service account impersonation is not supported");
  }
  if (config.cloud_provider == kCloudProviderAWS) {
    set("s3.endpoint", endpoint());
    set("s3.region", config.region);
    options["s3.path-style-access"] = config.use_virtual_host ? "false" : "true";
    if (!config.use_iam) {
      set("s3.access-key", config.access_key_id);
      set("s3.secret-key", config.access_key_value);
    }
    return options;
  }
  if (config.cloud_provider == kCloudProviderAliyun) {
    set("fs.oss.endpoint", endpoint());
    set("fs.oss.accessKeyId", config.access_key_id);
    set("fs.oss.accessKeySecret", config.access_key_value);
    return options;
  }
  if (config.cloud_provider == kCloudProviderTencent) {
    if (config.use_iam || !config.credential_endpoint.empty() || config.access_key_id.empty() ||
        config.access_key_value.empty()) {
      return arrow::Status::NotImplemented("Paimon COS test writer requires static credentials");
    }
    // Paimon's native COS writer uses fs.cosn.* properties for cos:// paths.
    set("fs.cosn.endpoint", endpoint());
    set("fs.cosn.userinfo.secretId", config.access_key_id);
    set("fs.cosn.userinfo.secretKey", config.access_key_value);
    return options;
  }
  if (config.cloud_provider == kCloudProviderAzure) {
    set("azure.endpoint", endpoint());
    set("azure.account-name", config.access_key_id);
    if (config.use_iam) {
      auto nonempty_env = [](const char* name) -> const char* {
        const auto* value = std::getenv(name);
        return value && *value != '\0' ? value : nullptr;
      };
      const auto* client_id = nonempty_env("AZURE_CLIENT_ID");
      const auto* client_secret = nonempty_env("AZURE_CLIENT_SECRET");
      const auto* tenant_id = nonempty_env("AZURE_TENANT_ID");
      if (nonempty_env("AZURE_FEDERATED_TOKEN_FILE") && !(client_id && client_secret && tenant_id)) {
        return arrow::Status::NotImplemented("Paimon Azure workload identity credentials are not supported");
      }
      if (client_id)
        set("azure.client-id", client_id);
      if (client_secret)
        set("azure.client-secret", client_secret);
      if (tenant_id)
        set("azure.tenant-id", tenant_id);
      if (const auto* value = nonempty_env("AZURE_AUTHORITY_HOST"))
        set("azure.authority-host", value);
    } else {
      set("azure.account-key", config.access_key_value);
    }
    return options;
  }
  if (config.cloud_provider == kCloudProviderGCP) {
    set("gcs.endpoint", endpoint());
    set("gcs.credential", arrow::util::base64_encode(config.gcp_credential_json));
    if (config.gcp_native_without_auth) {
      options["gcs.allow-anonymous"] = "true";
    }
    return options;
  }
  return arrow::Status::NotImplemented("Unsupported cloud provider for Paimon: ", config.cloud_provider);
}

std::string ToStandardUri(const std::string& milvus_uri) {
  arrow::util::Uri uri;
  if (uri.Parse(milvus_uri).ok() && uri.is_file_scheme() && uri.host().empty()) {
    return uri.path();
  }
  auto parsed = StorageUri::Parse(milvus_uri);
  if (!parsed.ok() || parsed->scheme.empty()) {
    return milvus_uri;
  }
  auto result = StorageUri::Make(parsed.ValueOrDie(), false);
  return result.ok() ? result.ValueOrDie() : milvus_uri;
}

std::string ToMilvusUri(const std::string& standard_uri, const std::string& address) {
  // Paimon stores raw Path strings, including literal partition escapes.
  // Local paths must not pass through StorageUri's bucket/key parsing.
  if (standard_uri.rfind("file:///", 0) == 0) {
    return standard_uri.substr(7);
  }
  if (standard_uri.rfind("file:/", 0) == 0 && standard_uri.rfind("file://", 0) != 0) {
    return standard_uri.substr(5);
  }
  const auto scheme_end = standard_uri.find("://");
  const auto path_start = scheme_end == std::string::npos ? std::string::npos : standard_uri.find('/', scheme_end + 3);
  if (path_start == std::string::npos) {
    return standard_uri;
  }
  arrow::util::Uri uri;
  if (!uri.Parse(standard_uri.substr(0, path_start) + "/").ok() || uri.is_file_scheme()) {
    return standard_uri;
  }
  auto bucket = uri.host();
  auto path = standard_uri.substr(path_start);
  const auto scheme = uri.scheme();
  if (scheme == "azure" || scheme == "az" || scheme == "azdfs" || scheme == "azdls" || scheme == "abfs" ||
      scheme == "abfss" || scheme == "wasb" || scheme == "wasbs") {
    if (!uri.username().empty()) {
      bucket = uri.username();
    } else if (bucket.find('.') != std::string::npos) {
      const auto separator = path.find('/', 1);
      if (separator == std::string::npos) {
        return standard_uri;
      }
      bucket = path.substr(1, separator - 1);
      path = path.substr(separator);
    }
  }
  // StorageUri::Parse decodes once before C++ opens the file. Encode the raw
  // key here, preserving separators, so p=a%2Fb is not opened as p=a/b.
  auto escaped = arrow::util::UriFromAbsolutePath(path);
  if (!escaped.ok()) {
    return standard_uri;
  }
  StorageUri converted;
  converted.scheme = scheme;
  converted.address = address;
  converted.bucket_name = bucket;
  converted.key = escaped->substr(8);  // file:///key -> key
  auto result = StorageUri::Make(converted);
  return result.ok() ? result.ValueOrDie() : standard_uri;
}

arrow::Result<std::vector<std::pair<std::string, int64_t>>> SplitFileSizes(const std::string& path,
                                                                           const std::string& metadata) {
  ARROW_ASSIGN_OR_RAISE(auto files, CatchRustResult<rust::Vec<ffi::PaimonDataFile>>(MakePaimonBridgeErrorStatus, [&]() {
                          return ffi::paimon_split_data_files(rust::Str(metadata), rust::Str(ToStandardUri(path)));
                        }));
  std::vector<std::pair<std::string, int64_t>> sizes;
  if (!files.empty()) {
    // Use the same endpoint and path escaping as direct-file exploration.
    ARROW_ASSIGN_OR_RAISE(const auto uri, StorageUri::Parse(path));
    sizes.reserve(files.size());
    for (const auto& file : files) {
      sizes.emplace_back(ToMilvusUri(std::string(file.path), uri.address), file.file_size);
    }
  }
  return sizes;
}

}  // namespace milvus_storage::paimon
