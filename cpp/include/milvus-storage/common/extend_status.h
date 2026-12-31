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

#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <arrow/status.h>
#include <arrow/result.h>

#include "milvus-storage/ffi_internal/ffi_error_code.h"

// from milvus-common repo
#include "common/EasyAssert.h"

namespace milvus_storage {
enum class ExtendStatusCode : char {
  // arrow::StatusCode biggest is 45.
  // Packed-specific error codes.
  PackedInvalidArgs = 50,
  PackedStorageIO = 51,
  PackedMetadataCorrupted = 52,
  PackedFileCorrupted = 53,
  PackedArrowError = 54,
  PackedUnexpected = 55,

  AwsErrorNoSuchUpload = LOON_AWS_ERROR_NO_SUCH_UPLOAD,
  AwsErrorConflict = LOON_AWS_ERROR_CONFLICT,
  AwsErrorPreConditionFailed = LOON_AWS_ERROR_PRECONDITION_FAILED,
  // Permanently-failing object-storage errors that must NOT be classified as
  // transient/retriable by consumers: the object/bucket is gone (retrying or
  // rerouting to another replica hits the same shared object store and fails
  // identically), the credentials/permissions are wrong, or the AWS SDK itself
  // judged the error non-retryable (AWSError::ShouldRetry() == false).
  AwsErrorNotFound = LOON_AWS_ERROR_NOT_FOUND,          // NoSuchKey / NoSuchBucket / ResourceNotFound
  AwsErrorAccessDenied = LOON_AWS_ERROR_ACCESS_DENIED,  // AccessDenied / InvalidAccessKeyId / SignatureDoesNotMatch
  AwsErrorNonRetryable = LOON_AWS_ERROR_NON_RETRYABLE,  // any other error with ShouldRetry() == false

  StorageTransientNetwork = LOON_TRANSIENT_NETWORK,
  StorageTransientTimeout = LOON_TRANSIENT_TIMEOUT,
  StorageTransientThrottling = LOON_TRANSIENT_THROTTLING,
  StorageTransientService = LOON_TRANSIENT_SERVICE,

  // Transaction-specific error codes
  TxnExhaustedRetry = LOON_TXN_EXHAUSTED_RETRY,
  TxnResolutionFailed = LOON_TXN_RESOLUTION_FAILED,
};

class ExtendStatusDetail : public arrow::StatusDetail {
  public:
  explicit ExtendStatusDetail(ExtendStatusCode code);
  ExtendStatusDetail(ExtendStatusCode code, const char* extra_info);
  ExtendStatusDetail(ExtendStatusCode code, std::string extra_info);

  [[nodiscard]] const char* type_id() const override;

  [[nodiscard]] std::string ToString() const override;

  /// \brief Get the Flight status code.
  [[nodiscard]] ExtendStatusCode code() const;

  /// \brief Get the extra error info
  [[nodiscard]] std::string extra_info() const;

  [[nodiscard]] bool retryable() const;

  /// \brief Get the human-readable name of the status code.
  [[nodiscard]] std::string CodeAsString() const;

  /// \brief Set the extra error info
  void set_extra_info(std::string extra_info);

  /// \brief Try to extract a \a ExtendStatusDetail from any Arrow
  /// status.
  ///
  /// \return a \a ExtendStatusDetail if it could be unwrapped, \a
  /// nullptr otherwise
  static std::shared_ptr<ExtendStatusDetail> UnwrapStatus(const arrow::Status& status);

  private:
  ExtendStatusCode code_;
  std::string extra_info_;
  bool retryable_ = false;
};

std::optional<ExtendStatusCode> ExtendStatusCodeFromInt(int code);
bool DefaultRetryableForExtendStatusCode(ExtendStatusCode code);

arrow::Status MakeExtendError(ExtendStatusCode code, std::string message, std::string extra_info = "");

// A Segcore retry hint for IOErrors that retain their existing FFI classification.
extern const std::shared_ptr<arrow::StatusDetail> kSegcoreTransientDetail;

arrow::Status WrapExtendError(ExtendStatusCode code, std::string message, const arrow::Status& cause);

// Convert a caught exception or an exceptional Folly completion to an Arrow error.
arrow::Status StatusFromException(const std::exception_ptr& error);

// collectAll has drained every task. A cancellation must not hide another
// task's failure, whether it arrived as a status or an exception.
template <typename Results>
arrow::Status CheckAsyncResults(const Results& results) {
  auto cancelled = arrow::Status::OK();
  for (const auto& result : results) {
    const auto status =
        result.hasException() ? StatusFromException(result.exception().to_exception_ptr()) : result.value().status();
    if (status.IsCancelled()) {
      cancelled = status;
    } else if (!status.ok()) {
      return status;
    }
  }
  return cancelled;
}

milvus::ErrorCode ToSegcoreErrorCode(ExtendStatusCode code);

milvus::SegcoreError ToSegcoreError(const arrow::Status& status);

}  // namespace milvus_storage
