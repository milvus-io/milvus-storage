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

#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentialsProviderChain.h>
#include <aws/core/http/HttpClientFactory.h>
#include <aws/core/http/curl/CurlHttpClient.h>
#include <aws/core/http/standard/StandardHttpRequest.h>
#include <arrow/util/uri.h>
#include <google/cloud/internal/oauth2_credentials.h>
#include <google/cloud/internal/oauth2_google_credentials.h>
#include <google/cloud/storage/oauth2/compute_engine_credentials.h>
#include <google/cloud/storage/oauth2/google_credentials.h>
#include <google/cloud/status_or.h>
#include <cstdlib>
#include "milvus-storage/common/macro.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/s3/multi_part_upload_s3_fs.h"
#include "milvus-storage/filesystem/s3/s3_options.h"

namespace milvus_storage {

/// Shared AWS credential-source policy for storage filesystems and external
/// callers such as Milvus ChunkManager.
///
/// IAM mode selects one source at construction: Web Identity (IRSA) configured
/// by environment or AWS config profile, then a configured container endpoint
/// (EKS Pod Identity or ECS task role), otherwise the EC2 instance profile
/// unless AWS_EC2_METADATA_DISABLED is "true" (case-insensitive).
/// Invalid configuration or retrieval failure never enables a fallback to the
/// node role. Static environment and profile credentials and SSO are ignored.
/// An invalid endpoint or disabled metadata with no workload leaves the chain
/// empty. A configured token file can become available after construction.
/// Construct and destroy this provider within the initialized AWS SDK lifetime.
class AwsCredentialsProviderChain final : public Aws::Auth::AWSCredentialsProviderChain {
  public:
  AwsCredentialsProviderChain();
};

class S3FileSystemProducer : public FileSystemProducer {
  public:
  S3FileSystemProducer(const ArrowFileSystemConfig& config) : config_(config) {}

  arrow::Result<ArrowFileSystemPtr> Make() override;

  arrow::Result<S3Options> CreateS3Options();

  void InitS3();

  private:
  std::shared_ptr<Aws::Auth::AWSCredentialsProvider> CreateCredentialsProvider();

  std::shared_ptr<Aws::Auth::AWSCredentialsProvider> CreateAwsCredentialsProvider();

  std::shared_ptr<Aws::Auth::AWSCredentialsProvider> CreateAliyunCredentialsProvider();

  std::shared_ptr<Aws::Auth::AWSCredentialsProvider> CreateTencentCredentialsProvider();

  std::shared_ptr<Aws::Auth::AWSCredentialsProvider> CreateHuaweiCredentialsProvider();

  private:
  const ArrowFileSystemConfig config_;
};

}  // namespace milvus_storage
