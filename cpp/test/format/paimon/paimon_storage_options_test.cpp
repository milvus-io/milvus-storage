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

#include <cstdlib>
#include <optional>
#include <string>

#include <gtest/gtest.h>
#include <arrow/util/uri.h>

#include "milvus-storage/format/paimon/paimon_common.h"
#include "test_env.h"

namespace milvus_storage::paimon::test {
namespace {

class ScopedEnvVar {
  public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const auto* old_value = std::getenv(name)) {
      old_value_ = old_value;
    }
    if (value) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }

  ~ScopedEnvVar() { old_value_ ? setenv(name_.c_str(), old_value_->c_str(), 1) : unsetenv(name_.c_str()); }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

  private:
  std::string name_;
  std::optional<std::string> old_value_;
};

ArrowFileSystemConfig MakeAwsConfig() {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAWS;
  config.access_key_id = "access-key";
  config.access_key_value = "secret-key";
  config.region = "us-west-2";
  config.address = "s3.us-west-2.amazonaws.com";
  config.use_ssl = true;
  return config;
}

TEST(PaimonStorageOptionsTest, AwsStaticCredentialsAndAddressing) {
  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(MakeAwsConfig()));
  EXPECT_EQ(options.at("s3.access-key"), "access-key");
  EXPECT_EQ(options.at("s3.secret-key"), "secret-key");
  EXPECT_EQ(options.at("s3.region"), "us-west-2");
  EXPECT_EQ(options.at("s3.endpoint"), "https://s3.us-west-2.amazonaws.com");
  EXPECT_EQ(options.at("s3.path-style-access"), "true");

  auto virtual_host = MakeAwsConfig();
  virtual_host.use_virtual_host = true;
  ASSERT_AND_ASSIGN(auto virtual_host_options, ToStorageOptions(virtual_host));
  EXPECT_EQ(virtual_host_options.at("s3.path-style-access"), "false");
}

TEST(PaimonStorageOptionsTest, DelegatedCredentialsFailClosed) {
  auto config = MakeAwsConfig();
  config.role_arn = "arn:aws:iam::123456789012:role/paimon-reader";
  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());

  config.role_arn.clear();
  config.cloud_provider = kCloudProviderGCP;
  config.gcp_target_service_account = "target@project.iam.gserviceaccount.com";
  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());
}

TEST(PaimonStorageOptionsTest, AwsIamUsesDefaultCredentialChain) {
  auto config = MakeAwsConfig();
  config.use_iam = true;
  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(config));
  EXPECT_EQ(options.count("s3.access-key"), 0);
  EXPECT_EQ(options.count("s3.secret-key"), 0);
}

TEST(PaimonStorageOptionsTest, EndpointSchemeIsNormalized) {
  auto config = MakeAwsConfig();
  config.address = "localhost:9000";
  config.use_ssl = false;
  ASSERT_AND_ASSIGN(auto path_style_options, ToStorageOptions(config));
  EXPECT_EQ(path_style_options.at("s3.endpoint"), "http://localhost:9000");

  config.address = "https://s3.us-west-2.amazonaws.com";
  ASSERT_AND_ASSIGN(auto virtual_host_options, ToStorageOptions(config));
  EXPECT_EQ(virtual_host_options.at("s3.endpoint"), "https://s3.us-west-2.amazonaws.com");
}

TEST(PaimonStorageOptionsTest, LocalIsEmpty) {
  ArrowFileSystemConfig config;
  config.storage_type = "local";
  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(config));
  EXPECT_TRUE(options.empty());
}

TEST(PaimonStorageOptionsTest, AliyunStaticCredentials) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAliyun;
  config.address = "oss-cn-hangzhou.aliyuncs.com";
  config.use_ssl = true;
  config.access_key_id = "oss-access-key";
  config.access_key_value = "oss-secret-key";

  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(config));
  EXPECT_EQ(options.at("fs.oss.endpoint"), "https://oss-cn-hangzhou.aliyuncs.com");
  EXPECT_EQ(options.at("fs.oss.accessKeyId"), config.access_key_id);
  EXPECT_EQ(options.at("fs.oss.accessKeySecret"), config.access_key_value);
}

TEST(PaimonStorageOptionsTest, TencentStaticCredentials) {
  auto config = MakeAwsConfig();
  config.cloud_provider = kCloudProviderTencent;
  config.address = "cos.ap-shanghai.myqcloud.com";
  ASSERT_AND_ASSIGN(const auto options, ToStorageOptions(config));
  EXPECT_EQ(options.at("fs.cosn.endpoint"), "https://cos.ap-shanghai.myqcloud.com");
  EXPECT_EQ(options.at("fs.cosn.userinfo.secretId"), config.access_key_id);
  EXPECT_EQ(options.at("fs.cosn.userinfo.secretKey"), config.access_key_value);

  config.use_iam = true;
  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());
  config.use_iam = false;
  config.credential_endpoint = "https://broker/credentials";
  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());
  config.credential_endpoint.clear();
  config.access_key_value.clear();
  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());
}

TEST(PaimonStorageOptionsTest, AzureAccountKey) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAzure;
  config.address = "account.dfs.core.windows.net";
  config.use_ssl = true;
  config.access_key_id = "account";
  config.access_key_value = "account-key";

  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(config));
  EXPECT_EQ(options.at("azure.endpoint"), "https://account.dfs.core.windows.net");
  EXPECT_EQ(options.at("azure.account-name"), "account");
  EXPECT_EQ(options.at("azure.account-key"), "account-key");
}

TEST(PaimonStorageOptionsTest, AzureWorkloadIdentityRequiresCompleteServicePrincipal) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderAzure;
  config.use_iam = true;

  ScopedEnvVar token("AZURE_FEDERATED_TOKEN_FILE", "/var/run/secrets/azure/tokens/azure-identity-token");
  ScopedEnvVar client_id("AZURE_CLIENT_ID", "client-id");
  ScopedEnvVar tenant_id("AZURE_TENANT_ID", "tenant-id");
  ScopedEnvVar missing_secret("AZURE_CLIENT_SECRET", nullptr);

  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());

  ScopedEnvVar client_secret("AZURE_CLIENT_SECRET", "client-secret");
  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(config));
  EXPECT_EQ(options.at("azure.client-id"), "client-id");
  EXPECT_EQ(options.at("azure.client-secret"), "client-secret");
  EXPECT_EQ(options.at("azure.tenant-id"), "tenant-id");
}

TEST(PaimonStorageOptionsTest, GcpStaticAndAnonymous) {
  ArrowFileSystemConfig config;
  config.storage_type = "remote";
  config.cloud_provider = kCloudProviderGCP;
  config.address = "storage.googleapis.com";
  config.use_ssl = true;
  config.gcp_credential_json = R"({"type":"service_account"})";
  config.gcp_native_without_auth = true;

  ASSERT_AND_ASSIGN(auto options, ToStorageOptions(config));
  EXPECT_EQ(options.at("gcs.endpoint"), "https://storage.googleapis.com");
  EXPECT_EQ(options.at("gcs.credential"), "eyJ0eXBlIjoic2VydmljZV9hY2NvdW50In0=");
  EXPECT_EQ(options.at("gcs.allow-anonymous"), "true");
}

TEST(PaimonStorageOptionsTest, WriterRejectsGcpAndAzureBrokerCredentials) {
  for (const auto* provider : {kCloudProviderGCP, kCloudProviderAzure}) {
    for (const bool use_iam : {false, true}) {
      ArrowFileSystemConfig config;
      config.storage_type = "remote";
      config.cloud_provider = provider;
      config.use_iam = use_iam;
      config.credential_endpoint = "https://broker/credentials";
      EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented()) << provider << ": " << use_iam;
      if (config.cloud_provider == kCloudProviderAzure) {
        config.azure_credential_endpoint = config.credential_endpoint;
        config.credential_endpoint.clear();
        EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());
      }
    }
  }
}

TEST(PaimonStorageOptionsTest, UnsupportedProviderFailsClosed) {
  auto config = MakeAwsConfig();
  config.cloud_provider = kCloudProviderHuawei;
  EXPECT_TRUE(ToStorageOptions(config).status().IsNotImplemented());
}

TEST(PaimonStorageOptionsTest, MilvusUriConversion) {
  EXPECT_EQ(ToStandardUri("s3://localhost:9000/bucket/table"), "s3://bucket/table");
  EXPECT_EQ(ToMilvusUri("s3://bucket/table/data.parquet", "localhost:9000"),
            "s3://localhost:9000/bucket/table/data.parquet");
  EXPECT_EQ(ToMilvusUri("/tmp/table/data.parquet", "localhost:9000"), "/tmp/table/data.parquet");
  EXPECT_EQ(ToMilvusUri("s3://bucket/table/data.parquet", ""), "s3:///bucket/table/data.parquet");
}

TEST(PaimonStorageOptionsTest, RawObjectKeysSurviveMilvusUriRoundTrip) {
  const std::string key = "table/p=a%2Fb%25c%3Dd%252Fe/中文 空格/data.parquet";
  for (const auto& prefix : {"s3://bucket/", "s3a://bucket/", "oss://bucket/", "cos://bucket/", "gs://bucket/",
                             "gcs://bucket/", "abfss://bucket@account.dfs.core.windows.net/",
                             "abfss://account.dfs.core.windows.net/bucket/", "az://bucket/"}) {
    for (const auto& address : {"endpoint:9000", ""}) {
      SCOPED_TRACE(std::string(prefix) + address);
      auto milvus_uri = ToMilvusUri(std::string(prefix) + key, address);
      ASSERT_AND_ASSIGN(auto parsed, StorageUri::Parse(milvus_uri));
      EXPECT_EQ(parsed.address, address);
      EXPECT_EQ(parsed.bucket_name, "bucket");
      EXPECT_EQ(parsed.key, key);
      EXPECT_EQ(ToStandardUri(milvus_uri), parsed.scheme + "://bucket/" + key);
    }
  }
}

TEST(PaimonStorageOptionsTest, LocalFileUriPreservesRawPath) {
  const std::string path = "/tmp/table/p=a%2Fb/中文 空格/data.parquet";
  ASSERT_AND_ASSIGN(auto encoded_uri, arrow::util::UriFromAbsolutePath(path));
  EXPECT_EQ(ToStandardUri(encoded_uri), path);
  EXPECT_EQ(ToMilvusUri("file://" + path, ""), path);
  EXPECT_EQ(ToMilvusUri("file:" + path, ""), path);
  EXPECT_EQ(ToMilvusUri(path, ""), path);
}

}  // namespace
}  // namespace milvus_storage::paimon::test
