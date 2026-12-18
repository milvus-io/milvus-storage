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

#pragma once

#include <memory>
#include <string>
#include <mutex>
#include <map>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <list>
#include <vector>

#include <arrow/filesystem/filesystem.h>
#include <arrow/util/uri.h>
#include <arrow/result.h>
#include <fmt/format.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/filesystem/observable.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "milvus-storage/filesystem/upload_conditional.h"
#include "milvus-storage/filesystem/upload_sizable.h"
#include "milvus-storage/properties.h"

namespace milvus_storage {

inline constexpr const char* kCloudProviderAWS = "aws";
inline constexpr const char* kCloudProviderGCP = "gcp";
inline constexpr const char* kCloudProviderAliyun = "aliyun";
inline constexpr const char* kCloudProviderTencent = "tencent";
inline constexpr const char* kCloudProviderHuawei = "huawei";
inline constexpr const char* kCloudProviderAzure = "azure";
inline constexpr const char* kCloudProviderVolcengine = "volcengine";

inline constexpr const char* kAzureFileSystemName = "abfs";

using ArrowFileSystemPtr = std::shared_ptr<arrow::fs::FileSystem>;

class FileSystemProxy : public arrow::fs::SubTreeFileSystem,
                        public UploadConditional,
                        public Observable,
                        public UploadSizable {
  public:
  FileSystemProxy(const std::string& base_path, std::shared_ptr<arrow::fs::FileSystem> base_fs)
      : arrow::fs::SubTreeFileSystem(base_path, std::move(base_fs)) {}

  std::string type_name() const override { return base_fs()->type_name(); }

  using arrow::fs::SubTreeFileSystem::OpenInputFile;
  using arrow::fs::SubTreeFileSystem::OpenOutputStream;
  // Arrow 17 SubTreeFileSystem does not forward async batch stat to base_fs().
  // Forward it here to preserve native I/O and translate subtree paths.
  arrow::Future<arrow::fs::FileInfoVector> GetFileInfoAsync(const std::vector<std::string>& paths) override;

  // Override OpenOutputStream to add fault injection point
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStream(
      const std::string& path, const std::shared_ptr<const arrow::KeyValueMetadata>& metadata) override {
    FIU_RETURN_ON(FIUKEY_FS_OPEN_OUTPUT_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_FS_OPEN_OUTPUT_FAIL)));
    return SubTreeFileSystem::OpenOutputStream(path, metadata);
  }

  // Override OpenInputFile to add fault injection point
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    FIU_RETURN_ON(FIUKEY_FS_OPEN_INPUT_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_FS_OPEN_INPUT_FAIL)));
    return SubTreeFileSystem::OpenInputFile(path);
  }

  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenConditionalOutputStream(
      const std::string& path, std::shared_ptr<arrow::KeyValueMetadata> metadata) override {
    FIU_RETURN_ON(FIUKEY_FS_OPEN_OUTPUT_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_FS_OPEN_OUTPUT_FAIL)));
    auto conditional = std::dynamic_pointer_cast<UploadConditional>(base_fs());
    if (!conditional) {
      return arrow::Status::NotImplemented("Filesystem does not implement UploadConditional");
    }

    ARROW_ASSIGN_OR_RAISE(auto full_path, PrependBase(path));
    return conditional->OpenConditionalOutputStream(full_path, std::move(metadata));
  }

  arrow::Result<std::unordered_map<std::string, std::shared_ptr<FilesystemMetrics>>> GetMetricsSources()
      const override {
    auto observable = std::dynamic_pointer_cast<Observable>(base_fs());
    if (!observable) {
      return std::unordered_map<std::string, std::shared_ptr<FilesystemMetrics>>{};
    }
    return observable->GetMetricsSources();
  }

  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStreamWithUploadSize(
      const std::string& path,
      const std::shared_ptr<const arrow::KeyValueMetadata>& metadata,
      int64_t part_size) override {
    auto sizable = std::dynamic_pointer_cast<UploadSizable>(base_fs());
    if (!sizable) {
      return arrow::Status::NotImplemented("Filesystem does not implement UploadSizable");
    }

    ARROW_ASSIGN_OR_RAISE(auto full_path, PrependBase(path));
    return sizable->OpenOutputStreamWithUploadSize(full_path, metadata, part_size);
  }
};

/**
 * Check current filesystem is local filesystem
 * If current filesystem is "SubTreeFileSystem", it will check the base filesystem
 */
bool IsLocalFileSystem(const ArrowFileSystemPtr& fs);

/**
 * @brief Parsed storage URI components
 *
 * A generic URI parser for cloud storage systems that supports:
 * - Absolute URIs: s3://[endpoint/]bucket/key
 * - Relative paths: path/to/file
 */
struct StorageUri {
  std::string scheme;       // URI scheme (e.g., "s3"), or "" for relative paths
  std::string address;      // Optional endpoint/host, or "" for relative paths
  std::string bucket_name;  // Bucket/container name, or "" for relative paths
  std::string key;          // Object key/path, or full path for relative paths

  [[nodiscard]] bool IsRelativeUri() const { return scheme.empty(); }
  [[nodiscard]] bool IsAbsoluteUri() const { return !scheme.empty(); }
  [[nodiscard]] const std::string& ToRelativePath() const { return key; }

  /**
   * @brief Parse a storage URI or relative path into components
   *
   * @param uri The URI string or relative path to parse
   * @param include_address If true (default), host is treated as endpoint/address
   *   and first path segment as bucket: s3://endpoint/bucket/key.
   *   If false, host is treated as bucket: s3://bucket/key.
   */
  static arrow::Result<StorageUri> Parse(const std::string& uri, bool include_address = true);

  /**
   * @brief Construct a URI string from components (inverse of Parse)
   *
   * @param include_address If true (default), produces scheme://address/bucket/key.
   *   If false, produces scheme://bucket/key (address is ignored).
   */
  static arrow::Result<std::string> Make(const StorageUri& uri, bool include_address = true);

  /// Ensure address has a URL scheme. If no scheme is present, uses use_ssl
  /// to choose "https://" or "http://".
  static std::string BuildEndpointUrl(const std::string& address, bool use_ssl = true);

  /// Build Azure endpoint URL from authority and account name.
  /// '.' prefix → virtual-hosted: https://account.blob.core.windows.net
  /// otherwise  → path-style:     http://127.0.0.1:10000/account
  static std::string BuildAzureEndpointAddress(const std::string& address,
                                               const std::string& account_name,
                                               bool use_ssl);
};

// TODO: it's not `arrow` namespace, we should change this struct name.
// TODO: after chunkmanager(in milvus) removed, we can remove the used key in storage
struct ArrowFileSystemConfig {
  std::string address = "";
  std::string bucket_name = "";
  std::string access_key_id = "";
  std::string access_key_value = "";

  // Only applies to the local filesystem.
  // It is used to pin the data directory to a specific path.
  // Supports absolute and relative paths, A relative path
  // is relative to the working directory of the current process.
  std::string root_path = "files";
  // Does not prefix object keys. Empty uses root_path.
  std::string local_durability_root;
  std::string storage_type = "local";
  std::string cloud_provider = kCloudProviderAWS;
  std::string iam_endpoint = "";   // Deprecated
  std::string log_level = "warn";  // only use on global config
  std::string region = "";
  bool use_ssl = false;
  std::string ssl_ca_cert = "";
  // With a credential Broker, select its own IAM identity instead of a target
  // identity. Without one, authenticate with this process's cloud identity
  // (instance role, VM service account, workload/managed identity). Native GCP
  // gcp_target_service_account selects impersonation with or without use_iam.
  bool use_iam = false;
  bool use_virtual_host = false;
  int64_t request_timeout_ms = DEFAULT_FS_REQUEST_TIMEOUT_MS;
  // Native Broker clients use the timeout per request and the retry count on initial fetches.
  // Both fields apply to explicit AWS STS AssumeRole (fs.role_arn). Talon uses the timeout and its own retries.
  // The SDK controls timeouts and retries on these paths.
  // AWS
  // - Web Identity (IRSA), the AWS CRT provider calls STS.
  // - EC2 instance profile, the AWS SDK queries IMDS.
  // - AssumeRole source credentials, the AWS SDK's default chain obtains signing credentials.
  // GCP
  // - Application Default Credentials (including VM identity), the Google Cloud SDK fetches tokens.
  // - Service account impersonation, the Google Cloud SDK calls IAM Credentials.
  // Azure
  // - Workload Identity, Azure Identity exchanges the federated token.
  // - Managed Identity, Azure Identity calls the managed identity endpoint.
  // - Service principal (client secret), Azure Identity uses EnvironmentCredential.
  int64_t cred_request_timeout_ms = DEFAULT_CREDENTIAL_REQUEST_TIMEOUT_MS;
  int32_t cred_request_retry_count = DEFAULT_CREDENTIAL_REQUEST_RETRY_COUNT;
  bool gcp_native_without_auth = false;  // Deprecated
  std::string gcp_credential_json = "";  // Deprecated
  bool use_custom_part_upload = true;    // Deprecated
  uint32_t max_connections = 100;
  uint32_t crt_queue_sizes = 125;

  // Work on S3FileSystem, not worked on azurefs
  // To align with the old logical, set to `int64_t`(should be `uint64_t`)
  int64_t multi_part_upload_size = DEFAULT_MULTIPART_UPLOAD_PART_SIZE;

  // Temporary credentials can come from this HTTP(S) broker or from native
  // cloud APIs, such as AWS STS AssumeRole or GCP Service Account Impersonation.
  // With an empty endpoint, S3 uses native AssumeRole when role_arn is set,
  // otherwise IAM when use_iam=true, or explicit AK/SK. Azure broker identity
  // fields still require an endpoint; incomplete broker settings are rejected.
  // With an endpoint and use_iam=true, AWS, Aliyun, Tencent, GCP and Azure use
  // the Broker's own IAM identity. Talon uses the endpoint independently.
  // Native filesystem support:
  //
  // Cloud              | Native role/identity delegation   | credential_endpoint
  // -------------------+-----------------------------------+---------------------------
  // S3 / S3-compatible | AssumeRole / OIDC role chains [1] | STS credentials [2]
  // Azure              | No target-role delegation [3]     | SAS
  // GCP                | Service Account Impersonation     | OAuth2 access token
  //
  // [1] Native role_arn supports AWS, Aliyun OSS, Tencent COS and Volcengine TOS.
  // [2] IAM and target-role Broker requests use csp=aws/ali/tc for
  //     AWS/Aliyun/Tencent respectively.
  // [3] Azure supports native workload/managed identity authentication, which
  //     is separate from target-role delegation.
  // GCP's native path uses use_iam + gcp_target_service_account, not role_arn.

  // AssumeRole credentials for supported S3 / S3-compatible providers.
  // The target role is used by native STS and the shared STS broker flow. external_id
  // is forwarded where supported; session_name applies only to native requests.
  std::string role_arn = "";
  std::string session_name = "";
  std::string external_id = "";

  // GCP cross-tenant access (Service Account Impersonation)
  // Target service account email to impersonate (e.g., "sa@project.iam.gserviceaccount.com")
  std::string gcp_target_service_account = "";

  // HTTP(S) credential Broker endpoint for S3 credentials, Azure SAS tokens,
  // GCP access tokens, and Talon request credentials. use_iam selects the
  // Broker's own identity; otherwise the supplied target identity is used.
  // True indicates supported Broker authentication for that cloud and mode.
  //
  // Cloud provider | IAM Broker API | Non-IAM Broker API (native) | Non-IAM Broker API (Talon)
  // ---------------+----------------+-----------------------------+---------------------------
  // aws            | True           | True                        | True
  // aliyun         | True           | True                        | True
  // tencent        | True           | True                        | True
  // huawei         | False          | False                       | False
  // volcengine     | False          | False                       | False
  // gcp            | True           | True                        | True
  // azure          | True           | True                        | True
  // The Talon column describes worker-side exchange support.
  std::string credential_endpoint = "";

  // Azure broker-backed temporary SAS authentication.
  std::string azure_client_id = "";
  std::string azure_tenant_id = "";

  // Lifetime requested for cross-tenant temporary credentials, in seconds.
  // Shared across providers that mint short-lived tokens:
  //   - AWS STS AssumeRole: STS session length (valid range [900, 43200],
  //     reachable only when the target role's MaxSessionDuration is raised
  //     from the 3600s default).
  //   - GCP IAM impersonated service account: lifetime passed to
  //     `iamcredentials.generateAccessToken`; rejected at provider-build time
  //     if outside [900, 3600] (the `iam.allowServiceAccountCredentialLifetimeExtension`
  //     org-policy escape hatch is not plumbed through).
  //   - Azure credential broker: requested SAS lifetime.
  //   - AWS credential broker: requested STS lifetime in [900, 3600].
  // Long-lived readers refresh credentials ahead of expiry; one-shot readers
  // request credentials with this lifetime when they start.
  // Ignored by providers that don't mint temporary credentials (plain AKSK,
  // Azure account key, etc.).
  int32_t load_frequency = 900;

  // Minimum TLS version for HTTPS connections.
  // Supported values: "", "1.0", "1.1", "1.2", "1.3"
  // Empty string means use the system/library default.
  std::string tls_min_version = "";

  // Whether OutputStream writes will be issued in the background, without blocking.
  // Only applies to S3 filesystem. It will use the thread pool which in arrow.
  bool background_writes = true;

  // Whether to use CRC32C checksum for S3 uploads.
  // Only AWS S3 and MinIO support this; other providers (Huawei OBS, Aliyun OSS,
  // Tencent COS, GCS S3-compat) will silently ignore the checksum header.
  bool use_crc32c_checksum = false;

  // Whether S3 reads and supported uploads use AWS CRT.
  // Ignored by non-S3 filesystems. GCP uploads always use the SDK path.
  bool s3_use_crt = true;

  // Azure only. Treat the storage account as a flat namespace account (Hierarchical
  // Namespace disabled) without checking. The DFS endpoint is never called and only the
  // Blob API is used. Set it only for storage accounts without Hierarchical Namespace.
  bool azure_force_flat_namespace = false;

  // Shared Lance scheduler capacity for local and remote reader fragment I/O.
  // Zero selects Lance's default of 64; it does not disable scheduler sharing.
  uint32_t lance_io_parallelism = 64;

  // ObjectStore request-rate settings. Currently only Lance supports them.
  uint32_t iops_initial_rate = 2000;
  uint32_t iops_max_rate = 5000;

  // Remote read routing: disabled, full, or small_reads.
  TalonMode talon_mode = TalonMode::Disabled;
  // Immutable read policy. Data boundaries disable Talon on individual files;
  // unrestricted files ignore that transition. Ignored when Talon is disabled.
  bool talon_open_only = false;
  // Inclusive limit in bytes for small_reads, applied before EOF clamping.
  uint32_t talon_small_read_threshold = 512U * 1024U;
  std::string talon_coordinator = "";
  // Optional request namespace. Empty selects Talon's default namespace.
  std::string talon_namespace = "";
  uint32_t talon_block_size = 256U * 1024U * 1024U;
  // Maximum idle TCP connections per peer in each Talon pool; does not cap active connections.
  uint32_t talon_max_idle_per_addr = 256;

  // Alias for external filesystem identification (e.g., "prod", "backup")
  // Empty for default filesystem
  std::string alias = "";

  static arrow::Status create_file_system_config(
      const std::shared_ptr<const milvus_storage::api::Properties>& properties_map, ArrowFileSystemConfig& result);

  /**
   * @brief Return whether an Azure Broker endpoint was supplied.
   *
   * A non-empty endpoint selects the Broker in either credential mode.
   * Set include_iam to false to select target-identity configurations only.
   */
  [[nodiscard]] bool IsAzureCredentialBrokerEnabled(bool include_iam = true) const;

  /**
   * @brief Return whether credential broker authentication was requested for S3.
   *
   * A non-empty credential_endpoint selects the broker for AWS, Aliyun and
   * Tencent: use_iam chooses the broker's own identity, otherwise a target role.
   * Required settings are validated separately; an empty endpoint keeps native
   * role/IAM/AKSK selection. Set include_iam to false to select target roles only.
   */
  [[nodiscard]] bool IsAwsCredentialBrokerEnabled(bool include_iam = true) const;

  /**
   * @brief Return whether a GCP Broker endpoint was supplied.
   *
   * With use_iam=true, the Broker uses its own IAM identity. With use_iam=false,
   * it uses gcp_target_service_account. Set include_iam to false to match only
   * the target service account mode. create_file_system_config validates the
   * endpoint and the required parameters.
   */
  [[nodiscard]] bool IsGcpCredentialBrokerEnabled(bool include_iam = true) const;

  /**
   * @brief Get the cache key for this filesystem configuration
   *
   * The cache key includes filesystem location, client behavior, and credential
   * identity fields. This prevents sharing one cached filesystem across configs
   * that target the same bucket with different credentials (for example,
   * different role_arn values).
   *
   * The key has the form `fs:<64 lowercase hex digits>`: the SHA-256 digest
   * of an injective encoding of those fields, so configs that differ in any of
   * them get different keys. The key is derived from credential values and is
   * not exported.
   *
   * If the SHA-256 digest cannot be computed, the key starts with
   * `fs-unhashed:` instead, differs from every other key returned in this
   * process, and FilesystemCache::get() and evict() return an error for it.
   */
  [[nodiscard]] std::string GetCacheKey() const;

  [[nodiscard]] std::string ToString() const;
};

using FileSystemPtr = std::shared_ptr<FileSystemProxy>;

arrow::Result<FileSystemPtr> CreateArrowFileSystem(const ArrowFileSystemConfig& config);

class FileSystemProducer {
  public:
  virtual ~FileSystemProducer() = default;

  virtual arrow::Result<ArrowFileSystemPtr> Make() = 0;
};

/**
 * @brief Unified filesystem cache and external filesystem registry
 *
 * This singleton manages both:
 * 1. LRU cache of filesystem instances (by address+bucket combination)
 * 2. External filesystem configurations from properties (extfs.* entries)
 *
 * Filesystems resolved from the default fs.* configuration and from extfs.*
 * configurations are kept in separate LRU caches of the same capacity, so
 * external configurations cannot evict or share a default filesystem.
 *
 * Thread-safe for concurrent access.
 */
class FilesystemCache {
  public:
  static FilesystemCache& getInstance();

  /**
   * @brief Get or create a filesystem from properties and path
   *
   * This is the main API for obtaining filesystems. It automatically:
   * - Resolves external filesystems (extfs.*) if path has a scheme
   * - Falls back to default filesystem (fs.*) otherwise
   * - Caches all filesystems by address+bucket
   *
   * @param properties Properties containing filesystem configuration
   * @param path Optional path to determine filesystem (empty = default filesystem)
   * @return Result containing the cached or newly created filesystem
   */
  [[nodiscard]] arrow::Result<FileSystemPtr> get(const std::shared_ptr<const api::Properties>& properties,
                                                 const std::string& path = "");

  /**
   * @brief Resolve filesystem config from properties and URI path
   *
   * If path has a scheme, matches extfs.* config by address+bucket.
   * Otherwise returns default fs.* config.
   * Does NOT create a filesystem or touch the cache.
   */
  [[nodiscard]] static arrow::Result<ArrowFileSystemConfig> resolve_config(
      const std::shared_ptr<const api::Properties>& properties, const std::string& path = "");

  /**
   * @brief Evict the filesystem selected by the same properties/path as get().
   * A cache miss succeeds without creating a filesystem; a configuration whose
   * cache key cannot be computed returns an error. Existing holders remain
   * valid; subsequent get() calls create a new instance with fresh metadata.
   */
  [[nodiscard]] arrow::Status evict(const std::shared_ptr<const api::Properties>& properties,
                                    const std::string& path = "");

  /**
   * @brief Get the size of cached filesystems
   */
  [[nodiscard]] size_t size() const;

  /**
   * @brief List all cached filesystems without changing their recency
   *
   * Each returned pair is `{display_key, filesystem}`. See MakeDisplayKey()
   * for the display key composition. The display key is not the internal cache
   * key accepted by remove() and does not depend on the configuration's
   * credentials.
   */
  [[nodiscard]] std::vector<std::pair<std::string, FileSystemPtr>> list() const;

  /**
   * @brief Remove the cached filesystems with this cache key from both the
   * default and the external cache
   */
  void remove(const std::string& key);

  /**
   * @brief Clear all cached filesystems and external filesystem registrations
   */
  void clean();

  /**
   * @brief Set the capacity of the default and of the external cache
   */
  void set_capacity(size_t capacity);

  public:
  FilesystemCache(const FilesystemCache&) = delete;
  FilesystemCache& operator=(const FilesystemCache&) = delete;

  private:
  struct CacheEntry {
    std::string display_key;
    FileSystemPtr filesystem;
  };

  /**
   * @brief Build a display key from the filesystem location and a cache entry ID
   *
   * Local format: `file://{root_path}#fs:{entry_id}`.
   * Remote format: `{address}/{bucket_name}#fs:{entry_id}`. An empty remote
   * address is rendered as `<null>`.
   * Talon format: `{address}/{bucket_name}?talon={coordinator}#fs:{entry_id}`.
   * `entry_id` numbers the cache entries in creation order within this process.
   * It distinguishes entries for the same location and is not derived from the
   * configuration.
   */
  [[nodiscard]] static std::string MakeDisplayKey(const ArrowFileSystemConfig& config, uint64_t entry_id);

  /**
   * @brief resolve_config(), also reporting whether the config came from extfs.*
   */
  [[nodiscard]] static arrow::Result<ArrowFileSystemConfig> ResolveConfig(
      const std::shared_ptr<const api::Properties>& properties, const std::string& path, bool* external);

  explicit FilesystemCache(size_t capacity) : cache_(capacity), external_cache_(capacity) {}
  ~FilesystemCache() = default;

  // Filesystem instance caches (LRU): default fs.* and extfs.* configurations.
  mutable std::mutex mutex_;
  LRUCache<std::string, std::shared_ptr<CacheEntry>> cache_;
  LRUCache<std::string, std::shared_ptr<CacheEntry>> external_cache_;
  // ID of the most recently created cache entry; guarded by mutex_.
  uint64_t last_entry_id_ = 0;
};

}  // namespace milvus_storage
