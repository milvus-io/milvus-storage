// Copyright 2023 Zilliz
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

#include "milvus-storage/properties.h"

#include <optional>
#include <sstream>
#include <cassert>
#include <type_traits>
#include <utility>
#include <cstdint>
#include <system_error>
#include <thread>

#include <fmt/format.h>

#include "milvus-storage/ffi_c.h"  // for FFI Properties definition
#include "milvus-storage/common/config.h"
#include "milvus-storage/common/properties_convert.h"
#include "milvus-storage/filesystem/fs.h"

namespace milvus_storage::api {

PropertiesValidator::PropertiesValidator() : fn(nullptr) {}
PropertiesValidator::PropertiesValidator(ValidatorFunc f) : fn(std::move(f)) {}

std::optional<std::string> PropertiesValidator::operator()(const PropertyInfo& property_info,
                                                           const std::string& v) const {
  if (!fn) {
    return std::nullopt;
  }
  return fn(property_info, v);
}

PropertiesValidator operator+(const PropertiesValidator& a, const PropertiesValidator& b) {
  return PropertiesValidator(
      [a, b](const PropertyInfo& property_info, const std::string& v) -> std::optional<std::string> {
        if (a.fn) {
          auto r = a.fn(property_info, v);
          if (r != std::nullopt) {
            return r;
          }
        }

        if (b.fn) {
          auto r = b.fn(property_info, v);
          if (r != std::nullopt) {
            return r;
          }
        }

        return std::nullopt;
      });
}

bool ValidatePropertyValueType(const PropertyInfo& property_info, const std::string& v) {
  switch (property_info.type) {
    case PropertyType::STRING:
      return true;  // any string is valid
    case PropertyType::BOOL: {
      auto [ok, _val] = convert::convertFunc<bool>(v);
      return ok;
    }
    case PropertyType::INT32: {
      auto [ok, _val] = convert::convertFunc<int32_t>(v);
      return ok;
    }
    case PropertyType::INT64: {
      auto [ok, _val] = convert::convertFunc<int64_t>(v);
      return ok;
    }
    case PropertyType::VECTOR_STR: {
      auto [ok, _val] = convert::convertFunc<std::vector<std::string>>(v);
      return ok;
    }
    case PropertyType::UINT32: {
      auto [ok, _val] = convert::convertFunc<uint32_t>(v);
      return ok;
    }
    case PropertyType::UINT64: {
      auto [ok, _val] = convert::convertFunc<uint64_t>(v);
      return ok;
    }
    default:
      return false;
  }
}

template <typename T>
T GetPropertyValue(const PropertyInfo& property_info, const std::string& v) {
  switch (property_info.type) {
    case PropertyType::STRING:
      if constexpr (std::is_same_v<T, std::string>) {
        return v;
      }
      break;
    case PropertyType::BOOL:
      if constexpr (std::is_same_v<T, bool>) {
        auto [ok, val] = convert::convertFunc<bool>(v);
        if (ok) {
          return val;
        }
      }
      break;
    case PropertyType::INT32:
      if constexpr (std::is_same_v<T, int>) {
        auto [ok, val] = convert::convertFunc<int>(v);
        if (ok) {
          return val;
        }
      }
      break;
    case PropertyType::INT64:
      if constexpr (std::is_same_v<T, int64_t>) {
        auto [ok, val] = convert::convertFunc<int64_t>(v);
        if (ok) {
          return val;
        }
      }
      break;
    case PropertyType::VECTOR_STR:
      if constexpr (std::is_same_v<T, std::vector<std::string>>) {
        auto [ok, val] = convert::convertFunc<std::vector<std::string>>(v);
        if (ok) {
          return val;
        }
      }
      break;
    case PropertyType::UINT32:
      if constexpr (std::is_same_v<T, uint32_t>) {
        auto [ok, val] = convert::convertFunc<uint32_t>(v);
        if (ok) {
          return val;
        }
      }
      break;
    case PropertyType::UINT64:
      if constexpr (std::is_same_v<T, uint64_t>) {
        auto [ok, val] = convert::convertFunc<uint64_t>(v);
        if (ok) {
          return val;
        }
      }
    default:
      break;
  }

  assert(false && "type mismatch and no default value");
  throw std::runtime_error("Logical fault: type mismatch and no default value");
}

PropertyVariant GetPropertyValue(const PropertyInfo& property_info, const std::string& v) {
  switch (property_info.type) {
    case PropertyType::STRING:
      return GetPropertyValue<std::string>(property_info, v);
    case PropertyType::BOOL:
      return GetPropertyValue<bool>(property_info, v);
    case PropertyType::INT32:
      return GetPropertyValue<int>(property_info, v);
    case PropertyType::INT64:
      return GetPropertyValue<int64_t>(property_info, v);
    case PropertyType::VECTOR_STR:
      return GetPropertyValue<std::vector<std::string>>(property_info, v);
    case PropertyType::UINT32:
      return GetPropertyValue<uint32_t>(property_info, v);
    case PropertyType::UINT64:
      return GetPropertyValue<uint64_t>(property_info, v);
    default:
      assert(false && "unknown property type");
      return nullptr;
  }

  assert(false && "unreachable");
  return nullptr;
}

// Validator: check the type
static PropertiesValidator ValidatePropertyType() {
  return PropertiesValidator([](const PropertyInfo& property_info, const std::string& v) -> std::optional<std::string> {
    if (ValidatePropertyValueType(property_info, v)) {
      return std::nullopt;
    } else {
      return std::string("type mismatch: [key=") + property_info.name + "] [value=" + v + "]";
    }
  });
}

// Validator: check the allowed enum values
template <typename T, typename... Allowed>
static PropertiesValidator ValidatePropertyEnum(Allowed&&... allowed) {
  // capture allowed values as T
  std::vector<T> allowed_values{T(std::forward<Allowed>(allowed))...};

  return PropertiesValidator(
      [allowed_values = std::move(allowed_values)](const PropertyInfo& property_info,
                                                   const std::string& v) -> std::optional<std::string> {
        // Expect PropertyInfo to hold a PropertyVariant named `default_value`
        // to get the value, should checked by `ValidatePropertyType` before
        T val = GetPropertyValue<T>(property_info, v);

        for (const auto& a : allowed_values) {
          if (val == a) {
            return std::nullopt;  // valid
          }
        }

        std::ostringstream oss;
        for (size_t i = 0; i < allowed_values.size(); ++i) {
          if (i) {
            oss << ", ";
          }
          oss << allowed_values[i];
        }

        std::ostringstream msg;
        msg << "value '" << val << "' not in allowed set: [" << oss.str() << "]";
        return msg.str();
      });
}

template <typename... Allowed>
static PropertiesValidator ValidatePropertyVectorEnum(Allowed&&... allowed) {
  std::vector<std::string> allowed_values{std::string(std::forward<Allowed>(allowed))...};

  return PropertiesValidator(
      [allowed_values = std::move(allowed_values)](const PropertyInfo& property_info,
                                                   const std::string& v) -> std::optional<std::string> {
        auto vals = GetPropertyValue<std::vector<std::string>>(property_info, v);

        for (const auto& val : vals) {
          bool matched = false;
          for (const auto& allowed : allowed_values) {
            if (val == allowed) {
              matched = true;
              break;
            }
          }
          if (matched) {
            continue;
          }

          std::ostringstream oss;
          for (size_t i = 0; i < allowed_values.size(); ++i) {
            if (i) {
              oss << ", ";
            }
            oss << allowed_values[i];
          }

          std::ostringstream msg;
          msg << "value '" << val << "' not in allowed set: [" << oss.str() << "]";
          return msg.str();
        }

        return std::nullopt;
      });
}

// Validator: check the allowed enum values
template <typename T>
static PropertiesValidator ValidatePropertyRange(T min, T max) {
  return PropertiesValidator(
      [minval = std::move(min), maxval = std::move(max)](const PropertyInfo& property_info,
                                                         const std::string& v) -> std::optional<std::string> {
        // Expect PropertyInfo to hold a PropertyVariant named `default_value`
        // to get the value, should checked by `ValidatePropertyType` before
        T val = GetPropertyValue<T>(property_info, v);

        if (val >= minval && val <= maxval) {
          return std::nullopt;  // valid
        }

        // invalid
        std::ostringstream oss;
        oss << "value '" << val << "' not in range: [" << minval << ", " << maxval << "]";
        return oss.str();
      });
}

#define REGISTER_PROPERTY(name, type, description, default_value, validator)                  \
  {                                                                                           \
    name, PropertyInfo { name, type, description, PropertyVariant(default_value), validator } \
  }

static std::unordered_map<std::string, PropertyInfo> property_infos = {
    // --- fs properties define ---
    REGISTER_PROPERTY(PROPERTY_FS_ADDRESS,
                      PropertyType::STRING,
                      "The address of the filesystem storage service.",
                      "localhost:9000",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_BUCKET_NAME,
                      PropertyType::STRING,
                      "The bucket name in the filesystem storage service.",
                      "a-bucket",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_ACCESS_KEY_ID,
                      PropertyType::STRING,
                      "The access key id for the filesystem storage service.",
                      "minioadmin",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_ACCESS_KEY_VALUE,
                      PropertyType::STRING,
                      "The access key value for the filesystem storage service.",
                      "minioadmin",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_ROOT_PATH,
                      PropertyType::STRING,
                      "The root path in the bucket for storing data.",
                      "files",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_LOCAL_DURABILITY_ROOT,
                      PropertyType::STRING,
                      "Provisioned local data root for directory synchronization; empty uses fs.root_path. "
                      "The root and its external ancestor links must already be durable and stable.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(
        PROPERTY_FS_STORAGE_TYPE,
        PropertyType::STRING,
        "The type of the filesystem storage service.",
        LOON_FS_TYPE_LOCAL,
        ValidatePropertyType() + ValidatePropertyEnum<std::string>(LOON_FS_TYPE_LOCAL, LOON_FS_TYPE_REMOTE)),
    REGISTER_PROPERTY(PROPERTY_FS_CLOUD_PROVIDER,
                      PropertyType::STRING,
                      "The cloud provider of the filesystem storage service.",
                      kCloudProviderAWS,
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>(kCloudProviderAWS,
                                                                                 kCloudProviderGCP,
                                                                                 kCloudProviderAliyun,
                                                                                 kCloudProviderAzure,
                                                                                 kCloudProviderTencent,
                                                                                 kCloudProviderHuawei,
                                                                                 kCloudProviderVolcengine)),
    REGISTER_PROPERTY(PROPERTY_FS_IAM_ENDPOINT,
                      PropertyType::STRING,
                      "The IAM endpoint for the filesystem storage service.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_LOG_LEVEL,
                      PropertyType::STRING,
                      "The log level for the filesystem storage service.",
                      "fatal",
                      ValidatePropertyType() +
                          ValidatePropertyEnum<std::string>("fatal", "error", "warn", "info", "debug", "trace", "off")),
    REGISTER_PROPERTY(
        PROPERTY_FS_REGION, PropertyType::STRING, "The region for the filesystem storage service.", "", std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_USE_SSL,
                      PropertyType::BOOL,
                      "Whether to use SSL for the filesystem storage service.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_SSL_CA_CERT,
                      PropertyType::STRING,
                      "The CA certificate for the filesystem storage service.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_USE_IAM,
                      PropertyType::BOOL,
                      "Whether to authenticate with this process's own cloud identity (AWS instance role, Azure "
                      "workload/managed identity or service principal, GCP VM service account). For GCP, "
                      "fs.gcp_target_service_account selects impersonation when no credential endpoint is set. "
                      "For AWS, Aliyun, Tencent, GCP, Azure and Talon credential Broker requests, "
                      "true selects the Broker's own IAM identity; false uses the supplied target identity.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_USE_VIRTUAL_HOST,
                      PropertyType::BOOL,
                      "Whether to use virtual host style for the filesystem storage service.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_REQUEST_TIMEOUT_MS,
                      PropertyType::INT64,
                      "The request timeout in milliseconds for object storage I/O. For Azure data operations, "
                      "a non-positive value disables the configured deadline.",
                      DEFAULT_FS_REQUEST_TIMEOUT_MS,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS,
                      PropertyType::INT64,
                      "Timeout in milliseconds for one credential Broker or native STS request.",
                      DEFAULT_CREDENTIAL_REQUEST_TIMEOUT_MS,
                      ValidatePropertyType() + ValidatePropertyRange<int64_t>(MIN_CREDENTIAL_REQUEST_TIMEOUT_MS,
                                                                              MAX_CREDENTIAL_REQUEST_TIMEOUT_MS)),
    REGISTER_PROPERTY(PROPERTY_FS_CRED_REQUEST_RETRY_COUNT,
                      PropertyType::INT32,
                      "Maximum additional attempts for an initial native Broker fetch or a retryable native STS "
                      "request.",
                      DEFAULT_CREDENTIAL_REQUEST_RETRY_COUNT,
                      ValidatePropertyType() + ValidatePropertyRange<int32_t>(0, MAX_CREDENTIAL_REQUEST_RETRY_COUNT)),
    REGISTER_PROPERTY(PROPERTY_FS_GCP_NATIVE_WITHOUT_AUTH,
                      PropertyType::BOOL,
                      "Whether to use GCP native without auth for the filesystem storage service.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_GCP_CREDENTIAL_JSON,
                      PropertyType::STRING,
                      "The GCP credential JSON for the filesystem storage service.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_USE_CUSTOM_PART_UPLOAD,
                      PropertyType::BOOL,
                      "Whether to use custom part upload for the filesystem storage service.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_MAX_CONNECTIONS,
                      PropertyType::UINT32,
                      "The maximum number of connections for the filesystem storage service.",
                      uint32_t(100),
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_S3_CRT_QUEUE_SIZES,
                      PropertyType::UINT32,
                      "S3 CRT queue sizes, converted to the SDK throughput target as value * 0.4 Gbps.",
                      uint32_t(125),
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_MULTI_PART_UPLOAD_SIZE,
                      PropertyType::INT64,
                      "The multi-part upload size(Bytes) used in the writer.",
                      int64_t(DEFAULT_MULTIPART_UPLOAD_PART_SIZE),  // 10 MB
                      // According to https://docs.aws.amazon.com/AmazonS3/latest/userguide/qfacts.html
                      // the part numbers can be 5MB ~ 5GB
                      // R2 limit is 10MB ~ 5GB
                      ValidatePropertyType() + ValidatePropertyRange<int64_t>(MINIMAL_MULTIPART_UPLOAD_PART_SIZE,
                                                                              MAXIMAL_MULTIPART_UPLOAD_PART_SIZE)),
    // --- AssumeRole properties define ---
    REGISTER_PROPERTY(
        PROPERTY_FS_ROLE_ARN, PropertyType::STRING, "The role ARN for AssumeRole credentials.", "", std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_SESSION_NAME,
                      PropertyType::STRING,
                      "The session name for AssumeRole credentials.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(
        PROPERTY_FS_EXTERNAL_ID, PropertyType::STRING, "The external ID for AssumeRole credentials.", "", std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_LOAD_FREQUENCY,
                      PropertyType::INT32,
                      "Lifetime in seconds for cross-tenant temporary credentials (AWS STS AssumeRole, "
                      "GCP IAM service-account impersonation, Azure credential broker). Providers that "
                      "mint short-lived tokens use this as the requested TTL and refresh ahead of expiry. "
                      "Upper bound here is "
                      "the AWS STS hard cap; GCP IAM further caps at 3600s (enforced per-provider).",
                      900,
                      ValidatePropertyType() + ValidatePropertyRange<int32_t>(900, 43200)),
    REGISTER_PROPERTY(PROPERTY_FS_TLS_MIN_VERSION,
                      PropertyType::STRING,
                      "The minimum TLS version for HTTPS connections. Options: (empty), 1.0, 1.1, 1.2, 1.3. "
                      "Empty string means use the system/library default.",
                      std::string(""),
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("", "1.0", "1.1", "1.2", "1.3")),
    REGISTER_PROPERTY(PROPERTY_FS_BACKGROUND_WRITES,
                      PropertyType::BOOL,
                      "Whether OutputStream writes will be issued in the background, without blocking. "
                      "Only applies to S3 filesystem.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_USE_CRC32C_CHECKSUM,
                      PropertyType::BOOL,
                      "Whether to use CRC32C checksum for S3 uploads. "
                      "Only AWS S3 and MinIO support this.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_AZURE_FORCE_FLAT_NAMESPACE,
                      PropertyType::BOOL,
                      "Azure only. Treat the storage account as a flat namespace account (Hierarchical Namespace "
                      "disabled) without checking. The DFS endpoint is never called and only the Blob API is used. "
                      "Set it only for storage accounts without Hierarchical Namespace.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_S3_USE_CRT,
                      PropertyType::BOOL,
                      "Whether S3 reads and supported uploads should use AWS CRT. GCP uploads use the SDK path.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(
        PROPERTY_FS_LANCE_IO_PARALLELISM,
        PropertyType::UINT32,
        "Maximum number of concurrent I/O requests used by the shared Lance scheduler for one cached filesystem. "
        "The valid range is 0 through 256, inclusive, and the default is 64. Set to 0 to use Lance's default of 64; "
        "this does not disable shared scheduling. The value is captured when the first active scheduler for a "
        "filesystem is created; later local or remote readers reusing that scheduler do not change its parallelism. "
        "It applies only to the storage reader's Lance v2 fragment-read path and does not cover dataset open or "
        "manifest I/O, writers, legacy or base_id file reads, or direct Lance Dataset scan/take operations. If "
        "LANCE_IO_THREADS is set, Lance uses that value instead.",
        uint32_t(64),
        ValidatePropertyType() + ValidatePropertyRange<uint32_t>(0, 256)),
    REGISTER_PROPERTY(PROPERTY_FS_IOPS_INITIAL_RATE,
                      PropertyType::UINT32,
                      "Initial ObjectStore request rate in requests per second. Currently only supported by Lance. "
                      "The default is 2000, matching Lance's default.",
                      uint32_t(2000),
                      ValidatePropertyType() + ValidatePropertyRange<uint32_t>(1, UINT32_MAX)),
    REGISTER_PROPERTY(PROPERTY_FS_IOPS_MAX_RATE,
                      PropertyType::UINT32,
                      "Maximum ObjectStore request rate in requests per second. Currently only supported by Lance. "
                      "The default is 5000, matching Lance's default. Set to 0 to disable the AIMD rate ceiling.",
                      uint32_t(5000),
                      ValidatePropertyType() + ValidatePropertyRange<uint32_t>(0, UINT32_MAX)),

    // --- talon properties ---
    REGISTER_PROPERTY(PROPERTY_FS_TALON_MODE,
                      PropertyType::UINT32,
                      "Talon read routing: 0 (disabled) reads from origin, 1 (full) routes all reads through Talon, "
                      "and 2 (small_reads) routes requests up to fs.talon.small_read_threshold through Talon.",
                      static_cast<uint32_t>(TalonMode::Disabled),
                      ValidatePropertyType() +
                          ValidatePropertyEnum<uint32_t>(TalonMode::Disabled, TalonMode::Full, TalonMode::SmallReads)),
    REGISTER_PROPERTY(PROPERTY_FS_TALON_OPEN_ONLY,
                      PropertyType::BOOL,
                      "Limit configured Talon routing to Parquet/Vortex reader-open metadata and Lance V2 "
                      "manifests and data-file footers. Parquet, Vortex, and Lance V2 data-file footer requests "
                      "routed through Talon use the exact range API below 1 MiB. Other reads retain their configured "
                      "Talon or origin routing. "
                      "Data reads use origin storage. Legacy Lance keeps "
                      "fs.talon.mode for both footer and data reads. Paimon data-split readers use Talon for table "
                      "schema/snapshot open, then origin for data-file footers and data. Paimon direct-file readers "
                      "follow Parquet/Vortex routing. OpenDAL reads without an explicit metadata phase use origin, "
                      "including Iceberg FileIO and Paimon planning/deletion-vector reads. "
                      "Ignored when fs.talon.mode is 0.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_TALON_SMALL_READ_THRESHOLD,
                      PropertyType::UINT32,
                      "Inclusive request size threshold in bytes for small_reads mode, before EOF clamping. "
                      "Must be between 1 byte and 1 MiB. Ignored in other modes.",
                      uint32_t(512U * 1024U),
                      ValidatePropertyType() + ValidatePropertyRange<uint32_t>(1, 1024U * 1024U)),
    REGISTER_PROPERTY(PROPERTY_FS_TALON_COORDINATOR,
                      PropertyType::STRING,
                      "The Talon coordinator address used for block routing.",
                      "",
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_TALON_NAMESPACE,
                      PropertyType::STRING,
                      "Optional Talon request namespace. Empty uses the default namespace, independently of "
                      "fs.credential_endpoint.",
                      "",
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_TALON_BLOCK_SIZE,
                      PropertyType::UINT32,
                      "The Talon block size in bytes.",
                      256U * 1024U * 1024U,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR,
                      PropertyType::UINT32,
                      "Maximum idle TCP connections per peer address in each Talon coordinator/worker pool. "
                      "Does not limit active connections.",
                      uint32_t(256),
                      ValidatePropertyType() + ValidatePropertyRange<uint32_t>(1, UINT32_MAX)),
    // --- Cross-tenant access properties define ---
    REGISTER_PROPERTY(PROPERTY_FS_GCP_TARGET_SERVICE_ACCOUNT,
                      PropertyType::STRING,
                      "The target GCP service account email for cross-project impersonation.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_AZURE_CLIENT_ID,
                      PropertyType::STRING,
                      "The Azure client ID sent to the temporary credential broker.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_AZURE_TENANT_ID,
                      PropertyType::STRING,
                      "The Azure tenant ID sent to the temporary credential broker.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_FS_CREDENTIAL_ENDPOINT,
                      PropertyType::STRING,
                      "The HTTP(S) credential Broker endpoint. AWS fetches STS credentials, Azure fetches SAS tokens, "
                      "GCP fetches access tokens, and Talon "
                      "sends its request credentials through it. Talon derives the Broker request and origin settings "
                      "from the filesystem properties. fs.use_iam selects the Broker's own IAM identity; otherwise "
                      "the supplied target identity is used. Talon S3 target-role requests can use the worker's Broker "
                      "URL when this property is empty.",
                      "",
                      std::nullopt),
    REGISTER_PROPERTY(PROPERTY_WRITER_PARQUET_BACKEND,
                      PropertyType::STRING,
                      "V3 Parquet writer backend.",
                      "cpp",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("cpp", "rust")),
    REGISTER_PROPERTY(PROPERTY_READER_PARQUET_BACKEND,
                      PropertyType::STRING,
                      "V3 Parquet reader backend.",
                      "cpp",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("cpp", "rust")),
    // --- writer properties define ---
    REGISTER_PROPERTY(PROPERTY_WRITER_POLICY,
                      PropertyType::STRING,
                      "The column group policy for the writer.",
                      LOON_COLUMN_GROUP_POLICY_SINGLE,
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>(LOON_COLUMN_GROUP_POLICY_SINGLE,
                                                                                 LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED,
                                                                                 LOON_COLUMN_GROUP_POLICY_SIZE_BASED)),
    REGISTER_PROPERTY(
        PROPERTY_WRITER_FORMAT,
        PropertyType::STRING,
        "The default format for writer column groups. Options: parquet, vortex, lance-table, iceberg-table.",
        LOON_FORMAT_PARQUET,
        ValidatePropertyType() +
            ValidatePropertyEnum<std::string>(
                LOON_FORMAT_PARQUET, LOON_FORMAT_VORTEX, LOON_FORMAT_LANCE_TABLE, LOON_FORMAT_ICEBERG_TABLE)),
    REGISTER_PROPERTY(PROPERTY_WRITER_SCHEMA_BASE_PATTERNS,
                      PropertyType::VECTOR_STR,
                      "The column group patterns for the schema_based policy.",
                      std::vector<std::string>{},
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_SCHEMA_BASE_FORMATS,
                      PropertyType::VECTOR_STR,
                      "The local formats for the schema_based policy pattern groups. Empty uses writer.format.",
                      std::vector<std::string>{},
                      ValidatePropertyType() + ValidatePropertyVectorEnum(LOON_FORMAT_PARQUET,
                                                                          LOON_FORMAT_VORTEX,
                                                                          LOON_FORMAT_LANCE_TABLE,
                                                                          LOON_FORMAT_ICEBERG_TABLE)),
    REGISTER_PROPERTY(PROPERTY_WRITER_SIZE_BASE_MACS,
                      PropertyType::INT64,
                      "The max size in bytes for each column group file when using the size_based policy.",
                      int64_t(0),  // 0 is invalid value
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_SIZE_BASE_MCIG,
                      PropertyType::INT64,
                      "The max number of columns in each column group file when using the size_based policy.",
                      int64_t(0),  // 0 is invalid value
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_BUFFER_SIZE,
                      PropertyType::INT32,
                      "The buffer size(Bytes) used in the writer.",
                      32 * 1024 * 1024,  // 32MB
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_FILE_ROLLING_SIZE,
                      PropertyType::UINT64,
                      "The max size(Bytes) for each data file rolling. Current size is uncompressed data size. Default "
                      "is 2GB. If the writer is configured with 2GB rolling size, and the writer has written 2GB data, "
                      "it will roll the file and start a new file. But the file size in disk(or object store) may be "
                      "smaller than 2GB, because of format writer may do the encoding or compression.",
                      uint64_t(2ULL * 1024 * 1024 * 1024),  // 2GB
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_COMPRESSION,
                      PropertyType::STRING,
                      "The compression type used in the writer.",
                      "zstd",
                      ValidatePropertyType() +
                          ValidatePropertyEnum<std::string>("uncompressed", "snappy", "gzip", "lz4", "zstd", "brotli")),
    REGISTER_PROPERTY(PROPERTY_WRITER_COMPRESSION_LEVEL,
                      PropertyType::INT32,
                      "The compression level used in the writer.",
                      3,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_ENABLE_DICTIONARY,
                      PropertyType::BOOL,
                      "Whether to enable dictionary encoding in the writer.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_ENC_ENABLE,
                      PropertyType::BOOL,
                      "Enable single-key file encryption for Parquet and Vortex.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_ENC_KEY,
                      PropertyType::STRING,
                      "Standard padded Base64 of a 16, 24 or 32 byte AES key. Rust Parquet excludes 24 bytes.",
                      "",
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_ENC_META,
                      PropertyType::STRING,
                      "The metadata generated by KMS for encryption in the writer.",
                      "",
                      ValidatePropertyType()),
    REGISTER_PROPERTY(
        PROPERTY_WRITER_ENC_ALGORITHM,
        PropertyType::STRING,
        "Rust Parquet requires AES_GCM_V1. Vortex and C++ Parquet also support AES_GCM_CTR_V1 "
        "(authenticates metadata/footer with GCM and encrypts data/auxiliary segments with unauthenticated CTR).",
        ENCRYPTION_ALGORITHM_AES_GCM_V1,
        ValidatePropertyType() +
            ValidatePropertyEnum<std::string>(ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1)),
    REGISTER_PROPERTY(PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS,
                      PropertyType::BOOL,
                      "Whether to enable statistics collection in Vortex writer.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_WRITER_VORTEX_FORMAT_VERSION,
                      PropertyType::UINT64,
                      "Vortex format version: 1 for default layout, 2 for row-group layout.",
                      uint64_t(2),
                      ValidatePropertyType() + ValidatePropertyRange<uint64_t>(1, 2)),
    REGISTER_PROPERTY(PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE,
                      PropertyType::UINT64,
                      "Max uncompressed size in bytes per row group for Vortex V2 layout.",
                      uint64_t(DEFAULT_MAX_ROW_GROUP_SIZE),
                      ValidatePropertyType() + ValidatePropertyRange<uint64_t>(128 * 1024, UINT64_MAX)),
    REGISTER_PROPERTY(PROPERTY_WRITER_VORTEX_ENABLE_ZSTD,
                      PropertyType::BOOL,
                      "Whether to enable per-value Zstd compression for UTF-8 columns in Vortex V2 writer.",
                      false,
                      ValidatePropertyType()),

    // --- column loader properties ---
    REGISTER_PROPERTY(PROPERTY_LOADER_ASYNC_READ_ENABLED,
                      PropertyType::BOOL,
                      "Use asynchronous I/O for metadata opens, scans and takes.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED,
                      PropertyType::BOOL,
                      "Defer eligible metadata opens when preload is false or warmup is disabled.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_LOADER_WARMUP_SCALAR_FIELD,
                      PropertyType::STRING,
                      "Scalar field warmup. The uncached loader treats sync and async alike.",
                      "sync",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("sync", "async", "disable")),
    REGISTER_PROPERTY(PROPERTY_LOADER_WARMUP_VECTOR_FIELD,
                      PropertyType::STRING,
                      "Warmup for raw vectors with an index. The uncached loader treats sync and async alike.",
                      "disable",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("sync", "async", "disable")),
    REGISTER_PROPERTY(PROPERTY_LOADER_WARMUP_VECTOR_INDEX,
                      PropertyType::STRING,
                      "Warmup for vectors serving as the index. The uncached loader treats sync and async alike.",
                      "sync",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("sync", "async", "disable")),
    REGISTER_PROPERTY(PROPERTY_LOADER_MMAP_SCALAR_FIELD,
                      PropertyType::BOOL,
                      "Reserved for mapping cached scalar fields. The uncached loader ignores this setting.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_LOADER_MMAP_VECTOR_FIELD,
                      PropertyType::BOOL,
                      "Reserved for mapping cached vector fields. The uncached loader ignores this setting.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_LOADER_MMAP_POPULATE,
                      PropertyType::BOOL,
                      "Reserved for populating mapped cache pages. The uncached loader ignores this setting.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_LOADER_MMAP_WRITEBACK,
                      PropertyType::BOOL,
                      "Reserved for mmap writeback. The uncached loader ignores this setting.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_LOADER_CELL_TARGET_SIZE,
                      PropertyType::UINT64,
                      "Reserved target cell size in bytes. The uncached loader ignores this setting.",
                      uint64_t(4 * 1024 * 1024),
                      ValidatePropertyType() + ValidatePropertyRange<uint64_t>(1, INT64_MAX)),
    REGISTER_PROPERTY(PROPERTY_LOADER_READ_WINDOW_SIZE,
                      PropertyType::UINT64,
                      "Reserved read window size in bytes. The uncached column loader ignores this setting.",
                      uint64_t(16 * 1024 * 1024),
                      ValidatePropertyType() + ValidatePropertyRange<uint64_t>(1, INT64_MAX)),

    // --- reader properties define ---
    REGISTER_PROPERTY(PROPERTY_READER_RECORD_BATCH_MAX_ROWS,
                      PropertyType::INT64,
                      "The maximum number of rows per record batch when reading.",
                      int64_t(8192),  // 8192 rows
                      ValidatePropertyType() + ValidatePropertyRange<int64_t>(1, INT64_MAX)),
    REGISTER_PROPERTY(
        PROPERTY_READER_RECORD_BATCH_MAX_SIZE,
        PropertyType::INT64,
        "The maximum size in bytes per record batch when reading.",
        int64_t(32LL * 1024 * 1024),                                                            // 32 MB
        ValidatePropertyType() + ValidatePropertyRange<int64_t>(1, 4LL * 1024 * 1024 * 1024)),  // max 4 GB

    REGISTER_PROPERTY(PROPERTY_READER_LOGICAL_CHUNK_ROWS,
                      PropertyType::UINT64,
                      "The logical chunk rows for Vortex/Lance-table/Paimon data-split readers; the actual chunk rows "
                      "may be smaller. "
                      "Although vortex does not divide according to row groups, but it still have the split strategy to"
                      "split the row ranges(default strategy is base on the layout rows). So this property can help to"
                      "control the rows read per chunk. The actual chunk rows is min(logical_chunk_rows, layout_rows).",
                      uint64_t(8192),  // 8192 rows
                      ValidatePropertyType() + ValidatePropertyRange<uint64_t>(1, UINT64_MAX)),
    REGISTER_PROPERTY(PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC,
                      PropertyType::BOOL,
                      "Whether to load projected chunk column statistics when opening a reader.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_ENABLE_OPEN_WITH_BLOOMFILTER,
                      PropertyType::BOOL,
                      "Whether to load Parquet Bloom filters when opening a reader with statistics enabled.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE,
                      PropertyType::BOOL,
                      "Build footer bundles for external Parquet files.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_FOOTER_BUNDLE_ENABLE,
                      PropertyType::BOOL,
                      "Use footer bundles when loading cached reader metadata.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_METADATA_CACHE_ENABLE,
                      PropertyType::BOOL,
                      "Whether to cache reusable format reader metadata while reading.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT,
                      PropertyType::INT64,
                      "Max gap in bytes between read ranges to coalesce for Parquet reader. 0 uses Arrow default.",
                      int64_t(0),
                      ValidatePropertyType() + ValidatePropertyRange<int64_t>(0, INT64_MAX)),
    REGISTER_PROPERTY(PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT,
                      PropertyType::INT64,
                      "Max coalesced read range size in bytes for Parquet reader. 0 uses Arrow default.",
                      int64_t(0),
                      ValidatePropertyType() + ValidatePropertyRange<int64_t>(0, INT64_MAX)),
    REGISTER_PROPERTY(PROPERTY_READER_PARQUET_PREBUFFER_LAZY,
                      PropertyType::BOOL,
                      "Whether the Parquet reader requests each coalesced pre-buffer range only when decoding "
                      "reaches it, one range at a time (Arrow's default). false requests every range of a read "
                      "call when the call starts, so the ranges are fetched concurrently on the Arrow IO pool.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_VORTEX_BUFFER_REFERENCE,
                      PropertyType::BOOL,
                      "Require a zero-copy input file with immutable, owner-backed buffers. Disables I/O coalescing "
                      "and caching of data read alongside the footer. When only selected cells are pinned, "
                      "also set reader.vortex.split_row_indices=false to avoid reading intervening cells.",
                      false,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_VORTEX_CACHE_INITIAL_READ,
                      PropertyType::BOOL,
                      "Cache data segments read alongside the Vortex footer. Disable for sparse files "
                      "whose data ranges are populated after open.",
                      true,
                      ValidatePropertyType()),
    REGISTER_PROPERTY(PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES,
                      PropertyType::STRING,
                      "For indexed reads, true allows nearby indices to share a row range, false reads one range "
                      "per index. auto allows merging when the index count exceeds the file's natural split count.",
                      "auto",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("auto", "true", "false")),
    REGISTER_PROPERTY(
        PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY,
        PropertyType::STRING,
        "Async read task split strategy. Options: parallelism, none, all, bytes. bytes groups chunks by projected "
        "stored-byte size; unavailable sizes and take tasks use parallelism.",
        "parallelism",
        ValidatePropertyType() + ValidatePropertyEnum<std::string>("parallelism", "none", "all", "bytes")),
    REGISTER_PROPERTY(PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES,
                      PropertyType::UINT64,
                      "Target stored bytes per async chunk task with bytes strategy. A larger chunk remains one task.",
                      uint64_t(8 * 1024 * 1024),
                      ValidatePropertyType() + ValidatePropertyRange<uint64_t>(1, UINT64_MAX)),

    // --- Define external table common property keys ---
    REGISTER_PROPERTY(PROPERTY_READER_EXTTABLE_SNAPSHOT_ID,
                      PropertyType::INT64,
                      "External table snapshot ID. -1 reads the latest snapshot.",
                      int64_t(-1),
                      ValidatePropertyType() + ValidatePropertyRange<int64_t>(-1, INT64_MAX)),

    // --- Define Paimon property keys ---
    REGISTER_PROPERTY(PROPERTY_PAIMON_SCAN_MODE,
                      PropertyType::STRING,
                      "Paimon split routing mode: auto, direct-file, or data-split.",
                      "auto",
                      ValidatePropertyType() + ValidatePropertyEnum<std::string>("auto", "direct-file", "data-split")),

    // --- transaction properties define ---
    REGISTER_PROPERTY(PROPERTY_TRANSACTION_COMMIT_NUM_RETRIES,
                      PropertyType::INT32,
                      "The number of retries for committing a transaction.",
                      1,                                                                // default 1 retry
                      ValidatePropertyType() + ValidatePropertyRange<int32_t>(0, 10)),  // [0, 10] retries
};

template <typename T>
arrow::Result<T> GetValue(const std::shared_ptr<const Properties>& properties, const char* key) {
  if (!properties) {
    return arrow::Status::Invalid("Properties must not be null");
  }
  auto it = properties->find(key);
  if (it == properties->end()) {
    auto pisit = property_infos.find(key);
    if (pisit == property_infos.end()) {
      return arrow::Status::Invalid(fmt::format("[key={}] not found(no predefined and no inserted)", std::string(key)));
    }

    if (!std::holds_alternative<T>(pisit->second.defval)) {
      return arrow::Status::Invalid(fmt::format("[key={}] with invalid default type.", std::string(key)));
    }

    return std::get<T>(pisit->second.defval);
  }

  if (!std::holds_alternative<T>(it->second)) {
    return arrow::Status::Invalid(fmt::format("[key={}] with invalid type.", std::string(key)));
  }

  return std::get<T>(it->second);
}

template arrow::Result<std::string> GetValue<std::string>(const std::shared_ptr<const Properties>&, const char*);
template arrow::Result<int32_t> GetValue<int32_t>(const std::shared_ptr<const Properties>&, const char*);
template arrow::Result<int64_t> GetValue<int64_t>(const std::shared_ptr<const Properties>&, const char*);
template arrow::Result<uint32_t> GetValue<uint32_t>(const std::shared_ptr<const Properties>&, const char*);
template arrow::Result<uint64_t> GetValue<uint64_t>(const std::shared_ptr<const Properties>&, const char*);
template arrow::Result<bool> GetValue<bool>(const std::shared_ptr<const Properties>&, const char*);
template arrow::Result<std::vector<std::string>> GetValue<std::vector<std::string>>(
    const std::shared_ptr<const Properties>&, const char*);

template <typename T>
T GetValueNoError(const std::shared_ptr<const Properties>& properties, const char* key) {
  assert(properties);
  auto it = properties->find(key);
  if (it == properties->end()) {
    auto pisit = property_infos.find(key);
    assert(pisit != property_infos.end() && "key not found(no predefined and no inserted)");
    return std::get<T>(pisit->second.defval);
  }

  assert(std::holds_alternative<T>(it->second) && "The key with invalid type.");
  return std::get<T>(it->second);
}

template std::string GetValueNoError<std::string>(const std::shared_ptr<const Properties>&, const char*);
template int32_t GetValueNoError<int32_t>(const std::shared_ptr<const Properties>&, const char*);
template int64_t GetValueNoError<int64_t>(const std::shared_ptr<const Properties>&, const char*);
template uint32_t GetValueNoError<uint32_t>(const std::shared_ptr<const Properties>&, const char*);
template uint64_t GetValueNoError<uint64_t>(const std::shared_ptr<const Properties>&, const char*);
template bool GetValueNoError<bool>(const std::shared_ptr<const Properties>&, const char*);
template std::vector<std::string> GetValueNoError<std::vector<std::string>>(const std::shared_ptr<const Properties>&,
                                                                            const char*);

std::optional<std::string> SetValue(Properties& properties,
                                    const char* key,
                                    const char* value,
                                    bool allow_undefined_key) {
  if (property_infos.find(key) == property_infos.end()) {
    if (allow_undefined_key) {
      properties[key] = std::string(value);
      return std::nullopt;
    } else {
      {
        std::ostringstream oss;
        oss << "undefined key: '" << key << "'."
            << " should define the property first.";
        return oss.str();
      }
    }
  }
  const auto& property_info = property_infos.at(key);
  if (auto v = property_info.validator; v) {
    if (auto err = (*v)(property_info, value); err) {
      return err;
    }
  }
  properties[key] = GetPropertyValue(property_info, value);
  return std::nullopt;
}

std::optional<std::string> ConvertFFIProperties(std::shared_ptr<const Properties>& result,
                                                const ::LoonProperties* properties) {
  if (!properties || !properties->properties || properties->count == 0) {
    if (!result) {
      result = std::make_shared<const Properties>();
    }
    return std::nullopt;
  }

  // FFI entry points start with a null result, so parsing builds the only map.
  // When merging into an existing snapshot, copy once without mutating its owners.
  Properties values = result ? *result : Properties{};
  for (size_t i = 0; i < properties->count; ++i) {
    const auto& prop = properties->properties[i];
    assert(prop.key && prop.value);
    if (auto rc = SetValue(values, prop.key, prop.value, true); rc != std::nullopt) {
      return rc;
    }
  }
  result = std::make_shared<const Properties>(std::move(values));
  return std::nullopt;
}

}  // namespace milvus_storage::api
