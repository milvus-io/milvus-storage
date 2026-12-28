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

#include <memory>
#include <gtest/gtest.h>
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/ffi_filesystem_c.h"
#include "milvus-storage/properties.h"

namespace milvus_storage::test {

class ExternalFilesystemTest : public ::testing::Test {
  protected:
  void SetUp() override {
    // Clear any existing registrations before each test
    auto& cache = FilesystemCache::getInstance();
    cache.clean();
  }

  void TearDown() override {
    // Clean up after each test
    auto& cache = FilesystemCache::getInstance();
    cache.clean();
  }
};

// ==================== StorageUri Tests ====================

TEST_F(ExternalFilesystemTest, StorageUriParseRelativePath) {
  // Test relative paths - should return empty scheme, address, and bucket_name
  std::vector<std::string> relative_paths = {"relative/path/to/file.parquet", "file.parquet", "dir/subdir/file.txt",
                                             "/absolute/local/path.txt"};

  for (const auto& path : relative_paths) {
    auto result = StorageUri::Parse(path);
    ASSERT_TRUE(result.ok()) << "Failed to parse: " << path << " - " << result.status().ToString();

    auto uri = result.ValueOrDie();
    EXPECT_EQ(uri.scheme, "") << "Path: " << path;
    EXPECT_EQ(uri.address, "") << "Path: " << path;
    EXPECT_EQ(uri.bucket_name, "") << "Path: " << path;
    EXPECT_EQ(uri.key, path) << "Path: " << path;
  }
}

TEST_F(ExternalFilesystemTest, StorageUriParseS3Simple) {
  auto result = StorageUri::Parse("s3://my-bucket/path/to/file.parquet");
  ASSERT_TRUE(result.ok()) << result.status().ToString();

  auto uri = result.ValueOrDie();
  EXPECT_EQ(uri.scheme, "s3");
  EXPECT_EQ(uri.address, "my-bucket");  // Host is treated as address
  EXPECT_EQ(uri.bucket_name, "path");   // First path component is bucket
  EXPECT_EQ(uri.key, "to/file.parquet");
}

TEST_F(ExternalFilesystemTest, StorageUriParseS3WithEndpoint) {
  auto result = StorageUri::Parse("s3://s3.us-west-2.amazonaws.com/prod-bucket/data/file.parquet");
  ASSERT_TRUE(result.ok()) << result.status().ToString();

  auto uri = result.ValueOrDie();
  EXPECT_EQ(uri.scheme, "s3");
  EXPECT_EQ(uri.address, "s3.us-west-2.amazonaws.com");
  EXPECT_EQ(uri.bucket_name, "prod-bucket");
  EXPECT_EQ(uri.key, "data/file.parquet");
}

TEST_F(ExternalFilesystemTest, StorageUriParseCustomScheme) {
  auto result = StorageUri::Parse("custom://endpoint.example.com/bucket/path/to/object");
  ASSERT_TRUE(result.ok()) << result.status().ToString();

  auto uri = result.ValueOrDie();
  EXPECT_EQ(uri.scheme, "custom");
  EXPECT_EQ(uri.address, "endpoint.example.com");
  EXPECT_EQ(uri.bucket_name, "bucket");
  EXPECT_EQ(uri.key, "path/to/object");
}

TEST_F(ExternalFilesystemTest, StorageUriParseInvalid) {
  // Missing bucket in URI with scheme
  auto result1 = StorageUri::Parse("s3://");
  EXPECT_FALSE(result1.ok());

  // Empty after scheme
  auto result2 = StorageUri::Parse("s3:///");
  EXPECT_FALSE(result2.ok());

  // With simplified parsing: host is always address, bucket comes from path
  // s3://my-bucket has no path, so it's invalid (missing bucket)
  auto result = StorageUri::Parse("s3://my-bucket");
  EXPECT_FALSE(result.ok());
  EXPECT_TRUE(result.status().IsInvalid());
}

// ==================== External Filesystem Property Tests ====================

TEST_F(ExternalFilesystemTest, ExternalFsRejectInvalidFormat) {
  // Test 1: Missing property name after fs name
  {
    api::Properties props;
    props["extfs.prod"] = std::string("value");

    // With lazy evaluation, provide a path with scheme to trigger extraction
    auto fs_result = milvus_storage::FilesystemCache::getInstance().get(std::make_shared<const api::Properties>(props),
                                                                        "s3://test.com/bucket/key");
    EXPECT_FALSE(fs_result.ok());
    EXPECT_TRUE(fs_result.status().IsInvalid());
    EXPECT_NE(fs_result.status().ToString().find("Invalid external filesystem property format"), std::string::npos);
  }

  // Test 2: Empty filesystem name
  {
    api::Properties props;
    props["extfs..address"] = std::string("value");

    auto fs_result = milvus_storage::FilesystemCache::getInstance().get(std::make_shared<const api::Properties>(props),
                                                                        "s3://test.com/bucket/key");
    EXPECT_FALSE(fs_result.ok());
    EXPECT_TRUE(fs_result.status().IsInvalid());
    EXPECT_NE(fs_result.status().ToString().find("Empty external filesystem name"), std::string::npos);
  }

  // Test 3: Empty property name
  {
    api::Properties props;
    props["extfs.prod."] = std::string("value");

    auto fs_result = milvus_storage::FilesystemCache::getInstance().get(std::make_shared<const api::Properties>(props),
                                                                        "s3://test.com/bucket/key");
    EXPECT_FALSE(fs_result.ok());
    EXPECT_TRUE(fs_result.status().IsInvalid());
    EXPECT_NE(fs_result.status().ToString().find("Empty property name"), std::string::npos);
  }
}

// ==================== External Filesystem Tests ====================

TEST_F(ExternalFilesystemTest, ExternalFsAllowDifferentBuckets) {
  api::Properties props;

  // Add default filesystem properties
  props[PROPERTY_FS_STORAGE_TYPE] = std::string("local");
  props[PROPERTY_FS_ROOT_PATH] = std::string("/tmp/test");

  // First external filesystem
  props["extfs.prod.address"] = std::string("s3.amazonaws.com");
  props["extfs.prod.bucket_name"] = std::string("prod-bucket");
  props["extfs.prod.access_key_id"] = std::string("PROD_KEY");
  props["extfs.prod.access_key_value"] = std::string("PROD_SECRET");
  props["extfs.prod.storage_type"] = std::string("remote");
  props["extfs.prod.cloud_provider"] = std::string(kCloudProviderAWS);

  // Second external filesystem with same address but DIFFERENT bucket
  props["extfs.backup.address"] = std::string("s3.amazonaws.com");
  props["extfs.backup.bucket_name"] = std::string("backup-bucket");  // Different bucket - OK
  props["extfs.backup.access_key_id"] = std::string("BACKUP_KEY");
  props["extfs.backup.access_key_value"] = std::string("BACKUP_SECRET");
  props["extfs.backup.storage_type"] = std::string("remote");
  props["extfs.backup.cloud_provider"] = std::string(kCloudProviderAWS);

  // Should succeed - different buckets are allowed
  auto fs_result =
      milvus_storage::FilesystemCache::getInstance().get(std::make_shared<const api::Properties>(props), "");
  ASSERT_TRUE(fs_result.ok()) << fs_result.status().ToString();
  fs_result = milvus_storage::FilesystemCache::getInstance().get(
      std::make_shared<const api::Properties>(props), "s3://s3.amazonaws.com/backup-bucket/data/file.parquet");
  ASSERT_TRUE(fs_result.ok()) << fs_result.status().ToString();
  fs_result = milvus_storage::FilesystemCache::getInstance().get(std::make_shared<const api::Properties>(props),
                                                                 "s3://s3.amazonaws.com/prod-bucket/data/file.parquet");
  ASSERT_TRUE(fs_result.ok()) << fs_result.status().ToString();
}

// ==================== Integration Tests ====================

TEST_F(ExternalFilesystemTest, IntegrationExternalFsWithPath) {
  api::Properties props;

  // Add default filesystem properties
  props[PROPERTY_FS_STORAGE_TYPE] = std::string("local");
  props[PROPERTY_FS_ROOT_PATH] = std::string("/tmp/test");

  // Add external filesystem for prod-bucket
  props["extfs.prod.address"] = std::string("s3.amazonaws.com");
  props["extfs.prod.bucket_name"] = std::string("prod-bucket");
  props["extfs.prod.storage_type"] = std::string("remote");
  props["extfs.prod.cloud_provider"] = std::string(kCloudProviderAWS);
  props["extfs.prod.access_key_id"] = std::string("test");
  props["extfs.prod.access_key_value"] = std::string("test");

  // Get filesystem with matching URI - should use extfs.prod config
  auto fs_result = milvus_storage::FilesystemCache::getInstance().get(
      std::make_shared<const api::Properties>(props), "s3://s3.amazonaws.com/prod-bucket/data/file.parquet");
  ASSERT_TRUE(fs_result.ok()) << fs_result.status().ToString();

  // Get filesystem with non-matching URI - should use default fs
  auto fs_default =
      milvus_storage::FilesystemCache::getInstance().get(std::make_shared<const api::Properties>(props), "");
  ASSERT_TRUE(fs_default.ok()) << fs_default.status().ToString();
}

TEST_F(ExternalFilesystemTest, IntegrationMultipleExternalFs) {
  api::Properties props;

  // Production filesystem for prod-data bucket
  props["extfs.prod.address"] = std::string("s3.us-west-2.amazonaws.com");
  props["extfs.prod.bucket_name"] = std::string("prod-data");
  props["extfs.prod.storage_type"] = std::string("remote");
  props["extfs.prod.cloud_provider"] = std::string(kCloudProviderAWS);
  props["extfs.prod.access_key_id"] = std::string("prod_key");
  props["extfs.prod.access_key_value"] = std::string("prod_secret");

  // Backup filesystem for backup-data bucket
  props["extfs.backup.address"] = std::string("s3.us-east-1.amazonaws.com");
  props["extfs.backup.bucket_name"] = std::string("backup-data");
  props["extfs.backup.storage_type"] = std::string("remote");
  props["extfs.backup.cloud_provider"] = std::string(kCloudProviderAWS);
  props["extfs.backup.access_key_id"] = std::string("backup_key");
  props["extfs.backup.access_key_value"] = std::string("backup_secret");

  // Get filesystem with prod bucket URI
  auto fs_prod = milvus_storage::FilesystemCache::getInstance().get(
      std::make_shared<const api::Properties>(props), "s3://s3.us-west-2.amazonaws.com/prod-data/file.parquet");
  ASSERT_TRUE(fs_prod.ok()) << fs_prod.status().ToString();

  // Get filesystem with backup bucket URI
  auto fs_backup = milvus_storage::FilesystemCache::getInstance().get(
      std::make_shared<const api::Properties>(props), "s3://s3.us-east-1.amazonaws.com/backup-data/file.parquet");
  ASSERT_TRUE(fs_backup.ok()) << fs_backup.status().ToString();
}

// ==================== Type Conversion Tests ====================

TEST_F(ExternalFilesystemTest, ExtractExternalFsPropertiesTypeConversion) {
  api::Properties props;

  // Set ALL extfs.* properties as strings (simulating user input)
  // String properties
  props["extfs.myfs.address"] = std::string("s3.us-west-2.amazonaws.com");
  props["extfs.myfs.bucket_name"] = std::string("my-bucket");
  props["extfs.myfs.access_key_id"] = std::string("AKIAIOSFODNN7EXAMPLE");
  props["extfs.myfs.access_key_value"] = std::string("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY");
  props["extfs.myfs.root_path"] = std::string("/data/storage");
  props["extfs.myfs.storage_type"] = std::string("remote");
  props["extfs.myfs.cloud_provider"] = std::string(kCloudProviderAWS);
  props["extfs.myfs.iam_endpoint"] = std::string("https://iam.amazonaws.com");
  props["extfs.myfs.log_level"] = std::string("info");
  props["extfs.myfs.region"] = std::string("us-west-2");
  props["extfs.myfs.ssl_ca_cert"] = std::string("/etc/ssl/certs/ca.pem");
  props["extfs.myfs.gcp_credential_json"] = std::string(R"({"type":"service_account"})");
  props["extfs.myfs.role_arn"] = std::string("arn:aws:iam::123456789012:role/myrole");
  props["extfs.myfs.session_name"] = std::string("my-session");
  props["extfs.myfs.external_id"] = std::string("ext-id-123");
  props["extfs.myfs.tls_min_version"] = std::string("1.2");

  // Bool properties (as string "true"/"false" - this is the bug scenario)
  props["extfs.myfs.use_ssl"] = std::string("true");
  props["extfs.myfs.use_iam"] = std::string("true");
  props["extfs.myfs.use_virtual_host"] = std::string("true");
  props["extfs.myfs.gcp_native_without_auth"] = std::string("true");
  props["extfs.myfs.use_custom_part_upload"] = std::string("false");
  props["extfs.myfs.background_writes"] = std::string("false");
  props["extfs.myfs.use_crc32c_checksum"] = std::string("true");

  // Numeric properties (as strings)
  props["extfs.myfs.request_timeout_ms"] = std::string("5000");
  props["extfs.myfs.max_connections"] = std::string("200");
  props["extfs.myfs.multi_part_upload_size"] = std::string("20971520");
  props["extfs.myfs.load_frequency"] = std::string("1800");
  props["extfs.myfs.iops_initial_rate"] = std::string("4000");
  props["extfs.myfs.iops_max_rate"] = std::string("5000");

  // resolve_config should succeed and produce correctly typed values
  auto config_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                                       "s3://s3.us-west-2.amazonaws.com/my-bucket/data/file.parquet");
  ASSERT_TRUE(config_result.ok()) << config_result.status().ToString();

  auto config = config_result.ValueOrDie();

  // Verify string properties
  EXPECT_EQ(config.address, "s3.us-west-2.amazonaws.com");
  EXPECT_EQ(config.bucket_name, "my-bucket");
  EXPECT_EQ(config.access_key_id, "AKIAIOSFODNN7EXAMPLE");
  EXPECT_EQ(config.access_key_value, "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY");
  EXPECT_EQ(config.root_path, "/data/storage");
  EXPECT_EQ(config.storage_type, "remote");
  EXPECT_EQ(config.cloud_provider, kCloudProviderAWS);
  EXPECT_EQ(config.iam_endpoint, "https://iam.amazonaws.com");
  EXPECT_EQ(config.log_level, "info");
  EXPECT_EQ(config.region, "us-west-2");
  EXPECT_EQ(config.ssl_ca_cert, "/etc/ssl/certs/ca.pem");
  EXPECT_EQ(config.gcp_credential_json, "{\"type\":\"service_account\"}");
  EXPECT_EQ(config.role_arn, "arn:aws:iam::123456789012:role/myrole");
  EXPECT_EQ(config.session_name, "my-session");
  EXPECT_EQ(config.external_id, "ext-id-123");
  EXPECT_EQ(config.tls_min_version, "1.2");

  // Verify bool properties (these would crash with bad_variant_access before the fix)
  EXPECT_EQ(config.use_ssl, true);
  EXPECT_EQ(config.use_iam, true);
  EXPECT_EQ(config.use_virtual_host, true);
  EXPECT_EQ(config.gcp_native_without_auth, true);
  EXPECT_EQ(config.use_custom_part_upload, false);
  EXPECT_EQ(config.background_writes, false);
  EXPECT_EQ(config.use_crc32c_checksum, true);

  // Verify numeric properties
  EXPECT_EQ(config.request_timeout_ms, 5000);
  EXPECT_EQ(config.max_connections, 200u);
  EXPECT_EQ(config.multi_part_upload_size, 20971520);
  EXPECT_EQ(config.load_frequency, 1800);
  EXPECT_EQ(config.iops_initial_rate, 4000u);
  EXPECT_EQ(config.iops_max_rate, 5000u);

  // Verify alias
  EXPECT_EQ(config.alias, "myfs");
}

TEST_F(ExternalFilesystemTest, TalonBrokerReusesExternalUseIam) {
  api::Properties props;
  props["extfs.source.storage_type"] = std::string("remote");
  props["extfs.source.cloud_provider"] = std::string("aws");
  props["extfs.source.address"] = std::string("s3.us-west-2.amazonaws.com");
  props["extfs.source.bucket_name"] = std::string("bucket");
  props["extfs.source.region"] = std::string("us-west-2");
  props["extfs.source.credential_endpoint"] = std::string("https://broker/credentials");
  props["extfs.source.use_iam"] = std::string("true");
  props["extfs.source.talon.mode"] = std::string("1");
  props["extfs.source.talon.coordinator"] = std::string("127.0.0.1:1");
  const auto config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                                      "s3://s3.us-west-2.amazonaws.com/bucket/key");
  ASSERT_TRUE(config.ok()) << config.status();
  EXPECT_TRUE(config->use_iam);
  EXPECT_EQ(config->talon_mode, TalonMode::Full);
  EXPECT_EQ(config->credential_endpoint, "https://broker/credentials");
}

TEST_F(ExternalFilesystemTest, AwsCredentialBrokerExternalConfig) {
  for (const auto* cloud : {kCloudProviderAWS, kCloudProviderAliyun, kCloudProviderTencent}) {
    SCOPED_TRACE(cloud);
    api::Properties props;
    props["extfs.broker.storage_type"] = std::string("remote");
    props["extfs.broker.cloud_provider"] = std::string(cloud);
    props["extfs.broker.address"] = std::string("s3.us-west-2.amazonaws.com");
    props["extfs.broker.bucket_name"] = std::string("customer-bucket");
    props["extfs.broker.region"] = std::string("us-west-2");
    props["extfs.broker.role_arn"] = std::string("arn:aws:iam::123456789012:role/reader");
    props["extfs.broker.credential_endpoint"] = std::string("http://credential-broker/v1/credentials/assume-role");

    auto result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                                  "s3://s3.us-west-2.amazonaws.com/customer-bucket/file");
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->credential_endpoint, "http://credential-broker/v1/credentials/assume-role");
    EXPECT_TRUE(result->IsAwsCredentialBrokerEnabled());
    EXPECT_TRUE(result->IsAwsCredentialBrokerEnabled(/*include_iam=*/false));
    EXPECT_FALSE(result->IsAzureCredentialBrokerEnabled());

    api::Properties default_props;
    const std::string external_prefix = "extfs.broker.";
    for (const auto& [key, value] : props) {
      default_props[std::string(PROPERTY_FS_PREFIX) + key.substr(external_prefix.size())] = value;
    }
    auto default_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(default_props));
    ASSERT_TRUE(default_result.ok()) << default_result.status();
    EXPECT_EQ(default_result->GetCacheKey(), result->GetCacheKey());

    const std::pair<const char*, api::PropertyVariant> invalid_credential_options[] = {
        {PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS, int64_t{0}},
        {PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS, MIN_CREDENTIAL_REQUEST_TIMEOUT_MS - 1},
        {PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS, MAX_CREDENTIAL_REQUEST_TIMEOUT_MS + 1},
        {PROPERTY_FS_CRED_REQUEST_RETRY_COUNT, int32_t{-1}},
        {PROPERTY_FS_CRED_REQUEST_RETRY_COUNT, MAX_CREDENTIAL_REQUEST_RETRY_COUNT + 1},
    };
    for (const auto& [key, value] : invalid_credential_options) {
      SCOPED_TRACE(key);
      auto invalid = default_props;
      invalid[key] = value;
      const auto invalid_config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid));
      EXPECT_TRUE(invalid_config.status().IsInvalid()) << invalid_config.status();
      EXPECT_NE(invalid_config.status().message().find(key), std::string::npos);
    }

    auto maximum = default_props;
    maximum[PROPERTY_FS_CRED_REQUEST_TIMEOUT_MS] = MAX_CREDENTIAL_REQUEST_TIMEOUT_MS;
    maximum[PROPERTY_FS_CRED_REQUEST_RETRY_COUNT] = MAX_CREDENTIAL_REQUEST_RETRY_COUNT;
    const auto maximum_config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(maximum));
    EXPECT_TRUE(maximum_config.ok()) << maximum_config.status();

    auto tuned = props;
    tuned["extfs.broker.request_timeout_ms"] = std::string("0");
    tuned["extfs.broker.cred_request_timeout_ms"] = std::string("500");
    tuned["extfs.broker.cred_request_retry_count"] = std::string("0");
    const auto tuned_config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(tuned),
                                                              "s3://s3.us-west-2.amazonaws.com/customer-bucket/file");
    ASSERT_TRUE(tuned_config.ok()) << tuned_config.status();
    EXPECT_EQ(tuned_config->request_timeout_ms, 0);
    EXPECT_EQ(tuned_config->cred_request_timeout_ms, 500);
    EXPECT_EQ(tuned_config->cred_request_retry_count, 0);
    EXPECT_EQ(result->cred_request_timeout_ms, DEFAULT_CREDENTIAL_REQUEST_TIMEOUT_MS);
    EXPECT_EQ(result->cred_request_retry_count, 3);
    auto other_timeout = *tuned_config;
    other_timeout.cred_request_timeout_ms = 501;
    EXPECT_NE(tuned_config->GetCacheKey(), other_timeout.GetCacheKey());
    auto other_retries = *tuned_config;
    other_retries.cred_request_retry_count = 1;
    EXPECT_NE(tuned_config->GetCacheKey(), other_retries.GetCacheKey());

    const auto valid = props;
    for (const auto* field : {"region", "role_arn"}) {
      auto invalid = valid;
      invalid[std::string("extfs.broker.") + field] = std::string("");
      EXPECT_FALSE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid),
                                                   "s3://s3.us-west-2.amazonaws.com/customer-bucket/file")
                       .ok());
    }
    auto invalid_duration = valid;
    invalid_duration["extfs.broker.load_frequency"] = std::string("3601");
    EXPECT_FALSE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid_duration),
                                                 "s3://s3.us-west-2.amazonaws.com/customer-bucket/file")
                     .ok());

    props["extfs.broker.credential_endpoint"] = std::string("file:///credentials");
    result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                             "s3://s3.us-west-2.amazonaws.com/customer-bucket/file");
    ASSERT_FALSE(result.ok());
    EXPECT_TRUE(result.status().IsInvalid());

    // Broker IAM has no target role, but still validates its active request settings.
    props["extfs.broker.use_iam"] = std::string("true");
    props.erase("extfs.broker.role_arn");
    result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                             "s3://s3.us-west-2.amazonaws.com/customer-bucket/file");
    ASSERT_FALSE(result.ok());
    EXPECT_TRUE(result.status().IsInvalid());
    props["extfs.broker.credential_endpoint"] = valid.at("extfs.broker.credential_endpoint");
    result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                             "s3://s3.us-west-2.amazonaws.com/customer-bucket/file");
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_TRUE(result->IsAwsCredentialBrokerEnabled());
    EXPECT_FALSE(result->IsAwsCredentialBrokerEnabled(/*include_iam=*/false));
    for (const auto& [field, value] : {std::pair{"region", ""},
                                       {"cred_request_timeout_ms", "0"},
                                       {"cred_request_timeout_ms", "499"},
                                       {"cred_request_retry_count", "-1"},
                                       {"load_frequency", "3601"}}) {
      auto invalid_iam = props;
      invalid_iam[std::string("extfs.broker.") + field] = std::string(value);
      EXPECT_FALSE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid_iam),
                                                   "s3://s3.us-west-2.amazonaws.com/customer-bucket/file")
                       .ok());
    }
  }
}

TEST_F(ExternalFilesystemTest, AzureCredentialBrokerConfigValidation) {
  api::Properties props;
  props[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  props[PROPERTY_FS_CLOUD_PROVIDER] = std::string(kCloudProviderAzure);
  props[PROPERTY_FS_ADDRESS] = std::string("core.windows.net");
  props[PROPERTY_FS_ACCESS_KEY_ID] = std::string("account");
  props[PROPERTY_FS_BUCKET_NAME] = std::string("container");
  props[PROPERTY_FS_REGION] = std::string("westus3");
  props[PROPERTY_FS_AZURE_CLIENT_ID] = std::string("client");
  props[PROPERTY_FS_AZURE_TENANT_ID] = std::string("tenant");
  props["fs.credential_endpoint"] = std::string("http://credential-broker/v1/credentials/assume-role");

  auto config_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props));
  ASSERT_TRUE(config_result.ok()) << config_result.status().ToString();
  EXPECT_TRUE(config_result->IsAzureCredentialBrokerEnabled());
  EXPECT_TRUE(config_result->IsAzureCredentialBrokerEnabled(/*include_iam=*/false));
  EXPECT_FALSE(config_result->IsAwsCredentialBrokerEnabled());
  EXPECT_EQ(config_result->azure_client_id, "client");
  EXPECT_EQ(config_result->azure_tenant_id, "tenant");
  EXPECT_EQ(config_result->credential_endpoint, "http://credential-broker/v1/credentials/assume-role");

  api::Properties external_props;
  const std::string fs_prefix = PROPERTY_FS_PREFIX;
  for (const auto& [key, value] : props) {
    external_props["extfs.broker." + key.substr(fs_prefix.size())] = value;
  }
  auto external_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(external_props),
                                                         "azure://core.windows.net/container/file");
  ASSERT_TRUE(external_result.ok()) << external_result.status();
  EXPECT_EQ(external_result->GetCacheKey(), config_result->GetCacheKey());

  auto non_azure_config = *config_result;
  non_azure_config.cloud_provider = kCloudProviderAWS;
  EXPECT_FALSE(non_azure_config.IsAzureCredentialBrokerEnabled());

  auto native_props = props;
  native_props.erase(PROPERTY_FS_CREDENTIAL_ENDPOINT);
  native_props[PROPERTY_FS_TALON_MODE] = static_cast<uint32_t>(TalonMode::Full);
  native_props[PROPERTY_FS_TALON_COORDINATOR] = std::string("127.0.0.1:1");
  native_props[PROPERTY_FS_USE_IAM] = true;
  const auto native_config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(native_props));
  ASSERT_TRUE(native_config.ok()) << native_config.status();
  EXPECT_FALSE(native_config->IsAzureCredentialBrokerEnabled());
  auto other_target = *native_config;
  other_target.azure_client_id = "other-client";
  other_target.azure_tenant_id = "other-tenant";
  EXPECT_EQ(native_config->GetCacheKey(), other_target.GetCacheKey());

  auto partial = props;
  partial.erase(PROPERTY_FS_AZURE_TENANT_ID);
  auto partial_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(partial));
  ASSERT_FALSE(partial_result.ok());
  EXPECT_TRUE(partial_result.status().IsInvalid());

  auto invalid_endpoint = props;
  invalid_endpoint[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("file:///tmp/credentials");
  auto invalid_endpoint_result =
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid_endpoint));
  ASSERT_FALSE(invalid_endpoint_result.ok());
  EXPECT_TRUE(invalid_endpoint_result.status().IsInvalid());

  auto missing_host = props;
  missing_host[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("http:///credentials");
  auto missing_host_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(missing_host));
  ASSERT_FALSE(missing_host_result.ok());
  EXPECT_TRUE(missing_host_result.status().IsInvalid());
}

TEST_F(ExternalFilesystemTest, AzureBrokerIamValidatesActiveConfiguration) {
  api::Properties props;
  props[PROPERTY_FS_CLOUD_PROVIDER] = std::string(kCloudProviderAzure);
  props[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("https://broker/credentials");
  props[PROPERTY_FS_ACCESS_KEY_ID] = std::string("account");
  props[PROPERTY_FS_BUCKET_NAME] = std::string("container");
  props[PROPERTY_FS_REGION] = std::string();
  props[PROPERTY_FS_USE_IAM] = true;
  const auto config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props));
  ASSERT_TRUE(config.ok()) << config.status();
  EXPECT_TRUE(config->IsAzureCredentialBrokerEnabled());
  EXPECT_FALSE(config->IsAzureCredentialBrokerEnabled(/*include_iam=*/false));
  EXPECT_TRUE(config->azure_client_id.empty());
  EXPECT_TRUE(config->azure_tenant_id.empty());
  EXPECT_TRUE(config->region.empty());

  auto invalid_broker = props;
  invalid_broker[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("file:///credentials");
  EXPECT_TRUE(
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid_broker)).status().IsInvalid());
  for (const auto* key : {PROPERTY_FS_ACCESS_KEY_ID, PROPERTY_FS_BUCKET_NAME}) {
    auto missing = props;
    missing[key] = std::string();
    EXPECT_TRUE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(missing)).status().IsInvalid());
  }
  for (const int32_t duration : {899, 3601}) {
    auto invalid = props;
    invalid[PROPERTY_FS_LOAD_FREQUENCY] = duration;
    EXPECT_TRUE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid)).status().IsInvalid());
  }
  auto unused_broker = props;
  unused_broker[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string();
  unused_broker[PROPERTY_FS_AZURE_CLIENT_ID] = std::string("unused-client");
  EXPECT_TRUE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(unused_broker)).ok());
  props[PROPERTY_FS_USE_IAM] = false;
  EXPECT_TRUE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props)).status().IsInvalid());
}

TEST_F(ExternalFilesystemTest, GcpCredentialBrokerConfigValidation) {
  api::Properties props;
  props[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  props[PROPERTY_FS_CLOUD_PROVIDER] = std::string(kCloudProviderGCP);
  props[PROPERTY_FS_ADDRESS] = std::string("storage.googleapis.com");
  props[PROPERTY_FS_BUCKET_NAME] = std::string("bucket");
  props[PROPERTY_FS_GCP_TARGET_SERVICE_ACCOUNT] = std::string("reader@project.iam.gserviceaccount.com");
  props[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("http://credential-broker/v1/credentials/assume-role");

  auto config_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props));
  ASSERT_TRUE(config_result.ok()) << config_result.status().ToString();
  EXPECT_EQ(config_result->credential_endpoint, "http://credential-broker/v1/credentials/assume-role");
  EXPECT_TRUE(config_result->IsGcpCredentialBrokerEnabled(/*include_iam=*/false));

  auto missing_target = props;
  missing_target[PROPERTY_FS_GCP_TARGET_SERVICE_ACCOUNT] = std::string();
  EXPECT_TRUE(
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(missing_target)).status().IsInvalid());

  auto invalid_endpoint = props;
  invalid_endpoint[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string("file:///tmp/credentials");
  EXPECT_TRUE(
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid_endpoint)).status().IsInvalid());

  invalid_endpoint[PROPERTY_FS_USE_IAM] = true;
  EXPECT_TRUE(
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(invalid_endpoint)).status().IsInvalid());

  auto broker_iam = missing_target;
  broker_iam[PROPERTY_FS_USE_IAM] = true;
  const auto iam_config = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(broker_iam));
  ASSERT_TRUE(iam_config.ok()) << iam_config.status();
  EXPECT_TRUE(iam_config->IsGcpCredentialBrokerEnabled());
  EXPECT_FALSE(iam_config->IsGcpCredentialBrokerEnabled(/*include_iam=*/false));
  auto missing_bucket = broker_iam;
  missing_bucket[PROPERTY_FS_BUCKET_NAME] = std::string();
  EXPECT_TRUE(
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(missing_bucket)).status().IsInvalid());
  broker_iam[PROPERTY_FS_CREDENTIAL_ENDPOINT] = std::string();
  EXPECT_TRUE(FilesystemCache::resolve_config(std::make_shared<const api::Properties>(broker_iam)).ok());
}

TEST_F(ExternalFilesystemTest, GcpCacheKeySeparatesTargetIdentities) {
  ArrowFileSystemConfig base;
  base.storage_type = "remote";
  base.cloud_provider = kCloudProviderGCP;
  base.address = "storage.googleapis.com";
  base.bucket_name = "bucket";
  base.gcp_target_service_account = "a@project.iam.gserviceaccount.com";

  auto other_target = base;
  other_target.gcp_target_service_account = "b@project.iam.gserviceaccount.com";
  EXPECT_NE(base.GetCacheKey(), other_target.GetCacheKey());

  auto broker = base;
  broker.credential_endpoint = "https://broker/credentials";
  EXPECT_NE(base.GetCacheKey(), broker.GetCacheKey());

  auto iam_target = base;
  iam_target.use_iam = true;
  auto iam_other_target = other_target;
  iam_other_target.use_iam = true;
  EXPECT_NE(iam_target.GetCacheKey(), iam_other_target.GetCacheKey());
}

TEST_F(ExternalFilesystemTest, ExtractExternalFsRejectsUndefinedProperty) {
  api::Properties props;

  // Set required properties
  props["extfs.myfs.address"] = std::string("s3.amazonaws.com");
  props["extfs.myfs.bucket_name"] = std::string("my-bucket");
  props["extfs.myfs.storage_type"] = std::string("remote");

  // Set an undefined property that doesn't map to any registered fs.* key
  props["extfs.myfs.nonexistent_key"] = std::string("some_value");

  auto config_result = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props),
                                                       "s3://s3.amazonaws.com/my-bucket/data/file.parquet");
  EXPECT_FALSE(config_result.ok());
  EXPECT_TRUE(config_result.status().IsInvalid());
}

// ==================== StorageUri Format Conversion Tests ====================

TEST_F(ExternalFilesystemTest, StorageUriParseStandardFormat) {
  // Standard S3 format: host = bucket
  auto result = StorageUri::Parse("s3://my-bucket/warehouse/data/file.parquet", false);
  ASSERT_TRUE(result.ok()) << result.status().ToString();
  EXPECT_EQ(result->scheme, "s3");
  EXPECT_EQ(result->address, "");
  EXPECT_EQ(result->bucket_name, "my-bucket");
  EXPECT_EQ(result->key, "warehouse/data/file.parquet");
}

TEST_F(ExternalFilesystemTest, StorageUriMakeStandardFormat) {
  StorageUri uri;
  uri.scheme = "s3";
  uri.address = "s3.us-west-2.amazonaws.com";  // should be ignored
  uri.bucket_name = "my-bucket";
  uri.key = "warehouse/data/file.parquet";

  auto result = StorageUri::Make(uri, false);
  ASSERT_TRUE(result.ok()) << result.status().ToString();
  EXPECT_EQ(result.ValueOrDie(), "s3://my-bucket/warehouse/data/file.parquet");
}

TEST_F(ExternalFilesystemTest, StorageUriDefaultToStandard) {
  // Parse Milvus format, Make as standard → drops endpoint
  auto parsed =
      StorageUri::Parse("s3://s3.us-west-2.amazonaws.com/my-bucket/warehouse/table/metadata/v1.metadata.json");
  ASSERT_TRUE(parsed.ok());
  auto standard = StorageUri::Make(parsed.ValueOrDie(), false);
  ASSERT_TRUE(standard.ok());
  EXPECT_EQ(standard.ValueOrDie(), "s3://my-bucket/warehouse/table/metadata/v1.metadata.json");
}

TEST_F(ExternalFilesystemTest, StorageUriStandardToDefault) {
  // Parse standard format, set address, Make as default → inserts endpoint
  auto parsed = StorageUri::Parse("s3://my-bucket/warehouse/data/file.parquet", false);
  ASSERT_TRUE(parsed.ok());
  auto uri = parsed.ValueOrDie();
  uri.address = "s3.us-west-2.amazonaws.com";
  auto milvus = StorageUri::Make(uri);
  ASSERT_TRUE(milvus.ok());
  EXPECT_EQ(milvus.ValueOrDie(), "s3://s3.us-west-2.amazonaws.com/my-bucket/warehouse/data/file.parquet");
}

TEST_F(ExternalFilesystemTest, StorageUriFormatRoundTrip) {
  std::string original = "s3://s3.us-west-2.amazonaws.com/my-bucket/warehouse/table/data/file.parquet";
  std::string address = "s3.us-west-2.amazonaws.com";

  // Milvus → Standard
  auto parsed = StorageUri::Parse(original);
  ASSERT_TRUE(parsed.ok());
  auto standard = StorageUri::Make(parsed.ValueOrDie(), false);
  ASSERT_TRUE(standard.ok());
  EXPECT_EQ(standard.ValueOrDie(), "s3://my-bucket/warehouse/table/data/file.parquet");

  // Standard → Milvus (re-insert address)
  auto parsed2 = StorageUri::Parse(standard.ValueOrDie(), false);
  ASSERT_TRUE(parsed2.ok());
  auto uri = parsed2.ValueOrDie();
  uri.address = address;
  auto restored = StorageUri::Make(uri);
  ASSERT_TRUE(restored.ok());
  EXPECT_EQ(restored.ValueOrDie(), original);
}

TEST_F(ExternalFilesystemTest, StorageUriStandardWithPort) {
  auto parsed = StorageUri::Parse("s3://my-bucket/data/file.parquet", false);
  ASSERT_TRUE(parsed.ok());
  auto uri = parsed.ValueOrDie();
  uri.address = "localhost:9000";
  auto result = StorageUri::Make(uri);
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.ValueOrDie(), "s3://localhost:9000/my-bucket/data/file.parquet");
}

TEST_F(ExternalFilesystemTest, StorageUriRoundTripIPv6Endpoint) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"http://[::1]:9000", "[::1]:9000"},
      {"https://[2001:db8::1]", "[2001:db8::1]"},
      {"[::1]:9000", "[::1]:9000"},
      {"http://127.0.0.1:9000", "127.0.0.1:9000"},
  };
  for (const auto& [endpoint, authority] : cases) {
    SCOPED_TRACE(endpoint);
    StorageUri uri{"s3", endpoint, "my-bucket", "data/table.lance"};
    auto path = StorageUri::Make(uri);
    ASSERT_TRUE(path.ok()) << path.status();
    EXPECT_EQ(*path, "s3://" + authority + "/my-bucket/data/table.lance");
    auto parsed = StorageUri::Parse(*path);
    ASSERT_TRUE(parsed.ok()) << parsed.status();
    EXPECT_EQ(parsed->address, authority);
    EXPECT_EQ(parsed->bucket_name, uri.bucket_name);
    EXPECT_EQ(parsed->key, uri.key);

    auto props = std::make_shared<api::Properties>();
    (*props)["extfs.source.address"] = endpoint;
    (*props)["extfs.source.bucket_name"] = uri.bucket_name;
    (*props)["extfs.source.storage_type"] = std::string("remote");
    auto cfg = FilesystemCache::resolve_config(props, *path + "?fragment_id=5");
    ASSERT_TRUE(cfg.ok()) << cfg.status();
    EXPECT_EQ(cfg->alias, "source");
  }
}

// Lance reader passes its uri (which may carry "?fragment_id=N") straight to
// FilesystemCache::resolve_config. Verify the query component is ignored by URI
// parsing, so extfs.<alias>.* still matches by address+bucket — across the
// single-alias, multi-alias, no-match, and standard (no-address) forms.
TEST_F(ExternalFilesystemTest, ResolveConfigWithQueryComponent) {
  api::Properties props;

  // Set default fs.* to distinct credentials/bucket so that any accidental
  // fall-through to the default config (instead of extfs match) is detected
  // by the alias/key assertions below.
  props[PROPERTY_FS_ADDRESS] = std::string("s3.default.amazonaws.com");
  props[PROPERTY_FS_BUCKET_NAME] = std::string("default-bucket");
  props[PROPERTY_FS_STORAGE_TYPE] = std::string("remote");
  props[PROPERTY_FS_CLOUD_PROVIDER] = std::string(kCloudProviderAWS);
  props[PROPERTY_FS_ACCESS_KEY_ID] = std::string("default_key");
  props[PROPERTY_FS_ACCESS_KEY_VALUE] = std::string("default_secret");

  // S3 (AWS)
  props["extfs.s3prod.address"] = std::string("s3.us-west-2.amazonaws.com");
  props["extfs.s3prod.bucket_name"] = std::string("prod-data");
  props["extfs.s3prod.storage_type"] = std::string("remote");
  props["extfs.s3prod.cloud_provider"] = std::string(kCloudProviderAWS);
  props["extfs.s3prod.access_key_id"] = std::string("s3prod_key");
  props["extfs.s3prod.access_key_value"] = std::string("s3prod_secret");

  // GCS (GCP)
  props["extfs.gcsprod.address"] = std::string("storage.googleapis.com");
  props["extfs.gcsprod.bucket_name"] = std::string("gcs-bucket");
  props["extfs.gcsprod.storage_type"] = std::string("remote");
  props["extfs.gcsprod.cloud_provider"] = std::string(kCloudProviderGCP);
  props["extfs.gcsprod.access_key_id"] = std::string("gcsprod_key");
  props["extfs.gcsprod.access_key_value"] = std::string("gcsprod_secret");

  // Azure (abfss)
  props["extfs.azprod.address"] = std::string("myaccount.dfs.core.windows.net");
  props["extfs.azprod.bucket_name"] = std::string("az-container");
  props["extfs.azprod.storage_type"] = std::string("remote");
  props["extfs.azprod.cloud_provider"] = std::string(kCloudProviderAzure);
  props["extfs.azprod.access_key_id"] = std::string("azprod_key");
  props["extfs.azprod.access_key_value"] = std::string("azprod_secret");

  struct Case {
    std::string uri;
    std::string expected_alias;
    std::string expected_key;
    std::string expected_bucket;
  };

  // 1) Address-form URIs with ?fragment_id=N across all Iceberg-supported schemes.
  const std::vector<Case> match_cases = {
      // s3 (AWS)
      {"s3://s3.us-west-2.amazonaws.com/prod-data/lance-path?fragment_id=7", "s3prod", "s3prod_key", "prod-data"},
      // gs (GCP)
      {"gs://storage.googleapis.com/gcs-bucket/tbl?fragment_id=3", "gcsprod", "gcsprod_key", "gcs-bucket"},
      // abfss (Azure)
      {"abfss://myaccount.dfs.core.windows.net/az-container/tbl?fragment_id=5", "azprod", "azprod_key", "az-container"},
      // abfs (Azure, alt scheme)
      {"abfs://myaccount.dfs.core.windows.net/az-container/tbl?fragment_id=6", "azprod", "azprod_key", "az-container"},
  };
  for (const auto& c : match_cases) {
    auto cfg = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props), c.uri);
    ASSERT_TRUE(cfg.ok()) << c.uri << ": " << cfg.status().ToString();
    EXPECT_EQ(cfg.ValueOrDie().alias, c.expected_alias) << c.uri;
    EXPECT_EQ(cfg.ValueOrDie().access_key_id, c.expected_key) << c.uri;
    EXPECT_EQ(cfg.ValueOrDie().bucket_name, c.expected_bucket) << c.uri;
  }

  // 2) No match with query across schemes: must error, not fall back to fs.*.
  for (const auto& uri : std::vector<std::string>{
           "s3://s3.us-west-2.amazonaws.com/other-bucket/tbl?fragment_id=9",
           "gs://storage.googleapis.com/other-bucket/tbl?fragment_id=9",
           "abfss://myaccount.dfs.core.windows.net/other-container/tbl?fragment_id=9",
       }) {
    auto cfg = FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props), uri);
    EXPECT_FALSE(cfg.ok()) << uri;
  }

  // 3) Relative path (no scheme): resolve_config must fall back to default fs.*.
  auto rel =
      FilesystemCache::resolve_config(std::make_shared<const api::Properties>(props), "lance-dir/tbl?fragment_id=42");
  ASSERT_TRUE(rel.ok()) << rel.status().ToString();
  EXPECT_EQ(rel.ValueOrDie().bucket_name, "default-bucket");
  EXPECT_EQ(rel.ValueOrDie().access_key_id, "default_key");
}

TEST_F(ExternalFilesystemTest, EvictRecreatesOnlyMatchingFilesystem) {
  auto& cache = FilesystemCache::getInstance();
  api::Properties props;
  props[PROPERTY_FS_STORAGE_TYPE] = std::string("local");
  props[PROPERTY_FS_ROOT_PATH] = std::string("/tmp/evict-default");
  props["extfs.collection.storage_type"] = std::string("local");
  props["extfs.collection.root_path"] = std::string("/tmp/evict-external");
  props["extfs.collection.address"] = std::string("endpoint");
  props["extfs.collection.bucket_name"] = std::string("bucket");
  const std::string path = "s3://endpoint/bucket/object";
  const auto original = cache.get(std::make_shared<const api::Properties>(props), path);
  const auto unrelated = cache.get(std::make_shared<const api::Properties>(props));
  ASSERT_TRUE(original.ok()) << original.status();
  ASSERT_TRUE(unrelated.ok()) << unrelated.status();
  ASSERT_EQ(cache.size(), 2);

  ASSERT_TRUE(cache.evict(std::make_shared<const api::Properties>(props), path).ok());
  EXPECT_EQ(cache.size(), 1);
  // Repeated eviction must not create a filesystem on a miss.
  ASSERT_TRUE(cache.evict(std::make_shared<const api::Properties>(props), path).ok());
  EXPECT_EQ(cache.size(), 1);
  const auto replacement = cache.get(std::make_shared<const api::Properties>(props), path);
  ASSERT_TRUE(replacement.ok()) << replacement.status();
  EXPECT_NE(*original, *replacement);
  EXPECT_EQ(*unrelated, *cache.get(std::make_shared<const api::Properties>(props)));
  // Eviction releases the cache's reference, not the caller's live handle.
  EXPECT_TRUE((*original)->GetFileInfo("missing-file").ok());
}

TEST_F(ExternalFilesystemTest, FFIEvictUsesConfigurationAndPreservesErrors) {
  const char* keys[] = {"fs.storage_type", "fs.root_path"};
  const char* values[] = {"local", "/tmp/evict-ffi"};
  LoonProperties props;
  auto result = loon_properties_create(keys, values, 2, &props);
  ASSERT_TRUE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  FileSystemHandle handle = 0;
  result = loon_filesystem_get(&props, nullptr, 0, &handle);
  ASSERT_TRUE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  ASSERT_EQ(FilesystemCache::getInstance().size(), 1);
  result = loon_filesystem_evict(&props, nullptr, 0);
  EXPECT_TRUE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  EXPECT_EQ(FilesystemCache::getInstance().size(), 0);
  result = loon_filesystem_evict(&props, nullptr, 0);
  EXPECT_TRUE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  result = loon_filesystem_evict(nullptr, nullptr, 0);
  EXPECT_FALSE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  result = loon_filesystem_evict(&props, nullptr, 1);
  EXPECT_FALSE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  const std::string unknown = "s3://unknown/bucket/file";
  result = loon_filesystem_evict(&props, unknown.data(), unknown.size());
  EXPECT_FALSE(loon_ffi_is_success(&result));
  EXPECT_NE(std::string(loon_ffi_get_errmsg(&result)).find("No matching external"), std::string::npos);
  loon_ffi_free_result(&result);
  loon_filesystem_destroy(handle);
  loon_properties_free(&props);
}

}  // namespace milvus_storage::test
