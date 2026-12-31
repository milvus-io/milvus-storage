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

#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <functional>
#include <optional>
#include <variant>
#include <cstdint>
#include <arrow/result.h>

struct LoonProperties;

namespace milvus_storage::api {
struct PropertyInfo;
// Define property types and variants
enum class PropertyType { STRING, INT32, INT64, UINT32, UINT64, BOOL, VECTOR_STR };
// A variant that can hold any of the property types
using PropertyVariant =
    std::variant<std::string, int32_t, int64_t, uint32_t, uint64_t, bool, std::vector<std::string>, std::nullptr_t>;
// Build a map with SetValue/ConvertFFIProperties, then publish it as
// std::shared_ptr<const Properties>. Readers, writers and deferred operations
// share that immutable configuration; callers must not mutate it through aliases.
using Properties = std::unordered_map<std::string, PropertyVariant>;
// Validator function type
using ValidatorFunc = std::function<std::optional<std::string>(const PropertyInfo& property_info, const std::string&)>;

// A validator returns std::nullopt if validation passes,
// or an error message if validation fails.
class PropertiesValidator {
  public:
  PropertiesValidator();
  explicit PropertiesValidator(ValidatorFunc f);

  std::optional<std::string> operator()(const PropertyInfo& property_info, const std::string& v) const;

  // compose AND: a + b means run a then b, return first failure or success
  friend PropertiesValidator operator+(const PropertiesValidator& a, const PropertiesValidator& b);

  private:
  ValidatorFunc fn;
};

// Internal interface for properties
struct PropertyInfo {
  public:
  std::string name;
  PropertyType type;
  std::string desc;
  PropertyVariant defval;
  std::optional<PropertiesValidator> validator;
};

// --- Define FS property keys ---
// Standard filesystem properties (fs.*)
// These configure the default filesystem for the storage instance
#define PROPERTY_FS_PREFIX "fs."
#define PROPERTY_EXTFS_PREFIX "extfs."
#define PROPERTY_FS_ADDRESS "fs.address"
#define PROPERTY_FS_BUCKET_NAME "fs.bucket_name"
#define PROPERTY_FS_ACCESS_KEY_ID "fs.access_key_id"
#define PROPERTY_FS_ACCESS_KEY_VALUE "fs.access_key_value"
#define PROPERTY_FS_ROOT_PATH "fs.root_path"
#define PROPERTY_FS_LOCAL_DURABILITY_ROOT "fs.local_durability_root"
#define PROPERTY_FS_STORAGE_TYPE "fs.storage_type"
#define PROPERTY_FS_CLOUD_PROVIDER "fs.cloud_provider"
#define PROPERTY_FS_IAM_ENDPOINT "fs.iam_endpoint"
#define PROPERTY_FS_LOG_LEVEL "fs.log_level"
#define PROPERTY_FS_REGION "fs.region"
#define PROPERTY_FS_USE_SSL "fs.use_ssl"
#define PROPERTY_FS_SSL_CA_CERT "fs.ssl_ca_cert"
#define PROPERTY_FS_USE_IAM "fs.use_iam"
#define PROPERTY_FS_USE_VIRTUAL_HOST "fs.use_virtual_host"
#define PROPERTY_FS_REQUEST_TIMEOUT_MS "fs.request_timeout_ms"
#define PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS "fs.cred_request_timeout_ms"
#define PROPERTY_FS_CRED_REQUEST_RETRY_COUNT "fs.cred_request_retry_count"
#define PROPERTY_FS_GCP_NATIVE_WITHOUT_AUTH "fs.gcp_native_without_auth"
#define PROPERTY_FS_GCP_CREDENTIAL_JSON "fs.gcp_credential_json"
#define PROPERTY_FS_USE_CUSTOM_PART_UPLOAD "fs.use_custom_part_upload"
#define PROPERTY_FS_MAX_CONNECTIONS "fs.max_connections"
#define PROPERTY_FS_S3_CRT_QUEUE_SIZES "fs.s3.crt_queue_sizes"
#define PROPERTY_FS_MULTI_PART_UPLOAD_SIZE "fs.multi_part_upload_size"
#define PROPERTY_FS_ROLE_ARN "fs.role_arn"
#define PROPERTY_FS_SESSION_NAME "fs.session_name"
#define PROPERTY_FS_EXTERNAL_ID "fs.external_id"
#define PROPERTY_FS_LOAD_FREQUENCY "fs.load_frequency"
#define PROPERTY_FS_TLS_MIN_VERSION "fs.tls_min_version"
#define PROPERTY_FS_BACKGROUND_WRITES "fs.background_writes"
#define PROPERTY_FS_USE_CRC32C_CHECKSUM "fs.use_crc32c_checksum"
#define PROPERTY_FS_S3_USE_CRT "fs.s3.use_crt"
#define PROPERTY_FS_AZURE_FORCE_FLAT_NAMESPACE "fs.azure_force_flat_namespace"
#define PROPERTY_FS_LANCE_IO_PARALLELISM "fs.lance_io_parallelism"
#define PROPERTY_FS_IOPS_INITIAL_RATE "fs.iops_initial_rate"
#define PROPERTY_FS_IOPS_MAX_RATE "fs.iops_max_rate"

// talon properties
#define PROPERTY_FS_TALON_MODE "fs.talon.mode"
#define PROPERTY_FS_TALON_OPEN_ONLY "fs.talon.open_only"
#define PROPERTY_FS_TALON_SMALL_READ_THRESHOLD "fs.talon.small_read_threshold"
#define PROPERTY_FS_TALON_COORDINATOR "fs.talon.coordinator"
#define PROPERTY_FS_TALON_NAMESPACE "fs.talon.namespace"
#define PROPERTY_FS_TALON_BLOCK_SIZE "fs.talon.block_size"
#define PROPERTY_FS_TALON_MAX_IDLE_PER_ADDR "fs.talon.max_idle_per_addr"

// Cross-tenant access properties
#define PROPERTY_FS_GCP_TARGET_SERVICE_ACCOUNT "fs.gcp_target_service_account"
#define PROPERTY_FS_AZURE_CLIENT_ID "fs.azure_client_id"
#define PROPERTY_FS_AZURE_TENANT_ID "fs.azure_tenant_id"
#define PROPERTY_FS_CREDENTIAL_ENDPOINT "fs.credential_endpoint"

// --- External Filesystem Properties ---
// External filesystems are configured with properties following the pattern:
//   extfs.<name>.<property>
//
// Where:
//   - <name> is a unique identifier for the external filesystem (e.g., "prod", "backup")
//   - <property> is any of the standard fs.* property names (without the "fs." prefix)
//
// Example configuration:
//   extfs.prod.address = "s3.us-west-2.amazonaws.com"
//   extfs.prod.bucket_name = "prod-data"
//   extfs.prod.access_key_id = "AKIAXXXXXXXX"
//   extfs.prod.access_key_value = "secret"
//   extfs.prod.storage_type = "remote"
//   extfs.prod.cloud_provider = kCloudProviderAWS
//
// Multiple external filesystems can be configured simultaneously:
//   extfs.backup.address = "s3.us-east-1.amazonaws.com"
//   extfs.backup.bucket_name = "backup-data"
//   ...
//
// When readers encounter absolute storage URIs (scheme://address/bucket/path or scheme://bucket/path),
// they will automatically match the address and bucket with registered external filesystems
// and use the appropriate credentials and configuration.

// --- Define Writer property keys ---
#define PROPERTY_WRITER_POLICY "writer.policy"
#define PROPERTY_WRITER_PARQUET_BACKEND "writer.parquet.backend"
#define PROPERTY_WRITER_FORMAT "writer.format"
#define PROPERTY_WRITER_SCHEMA_BASE_PATTERNS "writer.split.schema_based.patterns"
#define PROPERTY_WRITER_SCHEMA_BASE_FORMATS "writer.split.schema_based.formats"
#define PROPERTY_WRITER_SIZE_BASE_MACS "writer.split.size_based.max_avg_column_size"
#define PROPERTY_WRITER_SIZE_BASE_MCIG "writer.split.size_based.max_columns_in_group"
#define PROPERTY_WRITER_BUFFER_SIZE "writer.buffer_size"

#define PROPERTY_WRITER_FILE_ROLLING_SIZE "writer.file_rolling.size"

#define PROPERTY_WRITER_COMPRESSION "writer.compression"
#define PROPERTY_WRITER_COMPRESSION_LEVEL "writer.compression_level"
#define PROPERTY_WRITER_ENABLE_DICTIONARY "writer.enable_dictionary"
#define PROPERTY_WRITER_ENC_ENABLE "writer.enc.enable"
#define PROPERTY_WRITER_ENC_KEY "writer.enc.key"
#define PROPERTY_WRITER_ENC_META "writer.enc.meta"
#define PROPERTY_WRITER_ENC_ALGORITHM "writer.enc.algorithm"

#define PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS "writer.vortex.enable_statistics"
#define PROPERTY_WRITER_VORTEX_FORMAT_VERSION "writer.vortex.format_version"
#define PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE "writer.vortex_v2.row_group_max_size"
#define PROPERTY_WRITER_VORTEX_ENABLE_ZSTD "writer.vortex.enable_zstd"

// --- Column loader ---
#define PROPERTY_LOADER_ASYNC_READ_ENABLED "loader.async_read_enabled"
#define PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED "loader.lazy_column_group_enabled"
// The uncached loader uses warmup only to decide whether metadata can open lazily.
// "sync" and "async" have the same effect until data warmup is supported.
#define PROPERTY_LOADER_WARMUP_SCALAR_FIELD "loader.warmup.scalar_field"
#define PROPERTY_LOADER_WARMUP_VECTOR_FIELD "loader.warmup.vector_field"
#define PROPERTY_LOADER_WARMUP_VECTOR_INDEX "loader.warmup.vector_index"
// Reserved for cached columns and windowed reads. The uncached loader ignores these settings.
#define PROPERTY_LOADER_MMAP_SCALAR_FIELD "loader.mmap.scalar_field"
#define PROPERTY_LOADER_MMAP_VECTOR_FIELD "loader.mmap.vector_field"
#define PROPERTY_LOADER_MMAP_POPULATE "loader.mmap_populate"
#define PROPERTY_LOADER_MMAP_WRITEBACK "loader.mmap_writeback"
#define PROPERTY_LOADER_CELL_TARGET_SIZE "loader.cell_target_size"
#define PROPERTY_LOADER_READ_WINDOW_SIZE "loader.read_window_size"

// --- Define Reader property keys ---
#define PROPERTY_READER_RECORD_BATCH_MAX_ROWS "reader.record_batch_max_rows"
#define PROPERTY_READER_RECORD_BATCH_MAX_SIZE "reader.record_batch_max_size"
#define PROPERTY_READER_LOGICAL_CHUNK_ROWS "reader.logical_chunk_rows"
#define PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC "reader.enable_open_with_statistic"
#define PROPERTY_READER_ENABLE_OPEN_WITH_BLOOMFILTER "reader.enable_open_with_bloomfilter"
#define PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE "segment.footer_bundle.enable"
#define PROPERTY_READER_FOOTER_BUNDLE_ENABLE "reader.footer_bundle.enable"
#define PROPERTY_READER_METADATA_CACHE_ENABLE "reader.metadata_cache.enable"
#define PROPERTY_READER_PARQUET_BACKEND "reader.parquet.backend"
#define PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT "reader.parquet.prebuffer.hole_size_limit"
#define PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT "reader.parquet.prebuffer.range_size_limit"
#define PROPERTY_READER_PARQUET_PREBUFFER_LAZY "reader.parquet.prebuffer.lazy"
#define PROPERTY_READER_VORTEX_BUFFER_REFERENCE "reader.vortex.buffer_reference"
#define PROPERTY_READER_VORTEX_CACHE_INITIAL_READ "reader.vortex.cache_initial_read"
#define PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES "reader.vortex.split_row_indices"
#define PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY "reader.async.task_split_strategy"
#define PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES "reader.async.task_split_size_bytes"

// --- Define external table common property keys ---
#define PROPERTY_READER_EXTTABLE_SNAPSHOT_ID "reader.exttable.snapshot_id"

// --- Define Paimon property keys ---
#define PROPERTY_PAIMON_SCAN_MODE "paimon.scan_mode"

// --- Define Transaction property keys ---
#define PROPERTY_TRANSACTION_COMMIT_NUM_RETRIES "transaction.commit.num-retries"

/**
 * Get the value of a property by key, returning an error if the key does
 * not exist.
 *
 * 1. If the key exist in the `Properties`, will direct return the value.
 * 2. If the key does not exist in the `Properties`, but is a predefined
 *    property, will return the default value.
 * 3. If the key does not exist both in the `Properties` and predefined
 *    properties, will return an error.
 * The shared configuration must not be null.
 */
template <typename T>
arrow::Result<T> GetValue(const std::shared_ptr<const Properties>& properties, const char* key);

/**
 * Get the value of a property by key. Will raise assert if the key does
 * not exist.
 *
 * `GetValueNoError` can only be called inside storage.If we do have not
 * predefined the property, but still get the value of the key, it's a
 * logical error.
 */
template <typename T>
T GetValueNoError(const std::shared_ptr<const Properties>& properties, const char* key);

/**
 * Set a value while building a mutable configuration, e.g. during FFI/external
 * filesystem parsing or in tools, gtests and benchmarks. Once the map is shared
 * as std::shared_ptr<const Properties>, it must not be modified through aliases.
 * Reader/writer paths consume the shared immutable configuration.
 * Returns std::nullopt on success, or the validation error.
 */
std::optional<std::string> SetValue(Properties& properties,
                                    const char* key,
                                    const char* value,
                                    bool allow_undefined_key = true);
// Merge FFI values into a new immutable configuration, preserving any existing
// result and its shared owners on error. Success always produces a non-null result.
std::optional<std::string> ConvertFFIProperties(std::shared_ptr<const Properties>& result,
                                                const ::LoonProperties* properties);

}  // namespace milvus_storage::api
