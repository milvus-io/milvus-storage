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

#include <gtest/gtest.h>

#include <cerrno>
#include <functional>

#include <arrow/buffer.h>
#include <arrow/io/memory.h>
#include <arrow/status.h>
#include <arrow/util/io_util.h>

#include "runtime/bridge_util.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/ffi_filesystem_c.h"
#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"

namespace milvus_storage::test {
namespace {

LoonFFIResult ReturnArrowErrorIf(const arrow::Status& status, int fallback) {
  RETURN_ARROW_ERROR_IF(status, fallback, status.ToString());
  RETURN_SUCCESS();
}

LoonFFIResult ReturnArrowError(const arrow::Status& status, int fallback) {
  RETURN_ARROW_ERROR(status, fallback, status.ToString());
}

class LegacyAsyncRandomAccessFile final : public arrow::io::BufferReader, public NonBlockingRandomAccessFile {
  public:
  explicit LegacyAsyncRandomAccessFile(arrow::Status status = arrow::Status::OK(),
                                       std::function<void()>* deferred = nullptr)
      : BufferReader(arrow::Buffer::FromString("test payload")), status_(std::move(status)), deferred_(deferred) {}

  arrow::Future<int64_t> ReadAtAsyncInto(int64_t offset, int64_t length, uint8_t* out) override {
    auto read = arrow::Future<int64_t>::Make();
    auto finish = [this, read, offset, length, out]() mutable {
      if (status_.ok()) {
        read.MarkFinished(ReadAt(offset, length, out));
      } else {
        read.MarkFinished(status_);
      }
    };
    if (deferred_) {
      *deferred_ = std::move(finish);
    } else {
      finish();
    }
    return read;
  }

  arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(GetSize()); }

  private:
  arrow::Status status_;
  std::function<void()>* deferred_;
};

struct AsyncReadCallbackCapture {
  int callback_count = 0;
  LoonFFIResult result{LOON_SUCCESS, nullptr};
  uint64_t bytes_read = 0;
};

void CaptureAsyncReadResult(void* user_data, LoonFFIResult result, uint64_t bytes_read) {
  auto* capture = static_cast<AsyncReadCallbackCapture*>(user_data);
  capture->callback_count++;
  capture->result = result;
  capture->bytes_read = bytes_read;
}

}  // namespace

TEST(FFIInternalResultTest, MapsStatusDetailsToFfiResults) {
  EXPECT_EQ(FFIErrorCodeFromExtendStatus(arrow::Status::Invalid("plain"), LOON_LOGICAL_ERROR), LOON_LOGICAL_ERROR);

  auto timeout_status = MakeExtendError(ExtendStatusCode::StorageTransientTimeout, "timeout", "timeout");
  EXPECT_EQ(FFIErrorCodeFromExtendStatus(timeout_status, LOON_ARROW_ERROR), LOON_TRANSIENT_TIMEOUT);

  auto code = ExtendStatusCodeFromFFIErrorCode(LOON_AWS_ERROR_NO_SUCH_UPLOAD);
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, ExtendStatusCode::AwsErrorNoSuchUpload);

  code = ExtendStatusCodeFromFFIErrorCode(LOON_TRANSIENT_TIMEOUT);
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, ExtendStatusCode::StorageTransientTimeout);
  EXPECT_FALSE(ExtendStatusCodeFromFFIErrorCode(LOON_ARROW_ERROR).has_value());

  auto conflict_status = MakeExtendError(ExtendStatusCode::AwsErrorConflict, "conflict", "conflict");
  EXPECT_EQ(FFIErrorCodeFromExtendStatus(conflict_status, LOON_ARROW_ERROR), LOON_AWS_ERROR_CONFLICT);
  code = ExtendStatusCodeFromFFIErrorCode(LOON_AWS_ERROR_CONFLICT);
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, ExtendStatusCode::AwsErrorConflict);

  auto precondition_status =
      MakeExtendError(ExtendStatusCode::AwsErrorPreConditionFailed, "precondition", "precondition");
  EXPECT_EQ(FFIErrorCodeFromExtendStatus(precondition_status, LOON_ARROW_ERROR), LOON_AWS_ERROR_PRECONDITION_FAILED);
  code = ExtendStatusCodeFromFFIErrorCode(LOON_AWS_ERROR_PRECONDITION_FAILED);
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, ExtendStatusCode::AwsErrorPreConditionFailed);

  auto not_found_status = MakeExtendError(ExtendStatusCode::AwsErrorNotFound, "missing", "missing");
  EXPECT_EQ(FFIErrorCodeFromExtendStatus(not_found_status, LOON_ARROW_ERROR), LOON_AWS_ERROR_NOT_FOUND);
  code = ExtendStatusCodeFromFFIErrorCode(LOON_AWS_ERROR_NOT_FOUND);
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, ExtendStatusCode::AwsErrorNotFound);

  EXPECT_TRUE(loon_ffi_is_retryable_errcode(LOON_AWS_ERROR_NO_SUCH_UPLOAD));
  EXPECT_FALSE(loon_ffi_is_retryable_errcode(LOON_AWS_ERROR_ACCESS_DENIED));

  auto throttling_status = MakeExtendError(ExtendStatusCode::StorageTransientThrottling, "throttled", "throttled");
  auto throttling_result = ReturnArrowErrorIf(throttling_status, LOON_ARROW_ERROR);
  EXPECT_EQ(throttling_result.err_code, LOON_TRANSIENT_THROTTLING);
  ASSERT_NE(throttling_result.message, nullptr);
  EXPECT_NE(std::string(throttling_result.message).find("throttled"), std::string::npos);
  loon_ffi_free_result(&throttling_result);

  auto network_status = MakeExtendError(ExtendStatusCode::StorageTransientNetwork, "network", "network");
  auto network_result = ReturnArrowError(network_status, LOON_ARROW_ERROR);
  EXPECT_EQ(network_result.err_code, LOON_TRANSIENT_NETWORK);
  ASSERT_NE(network_result.message, nullptr);
  EXPECT_NE(std::string(network_result.message).find("network"), std::string::npos);
  loon_ffi_free_result(&network_result);

  auto ok_result = ReturnArrowErrorIf(arrow::Status::OK(), LOON_ARROW_ERROR);
  EXPECT_EQ(ok_result.err_code, LOON_SUCCESS);
  EXPECT_EQ(ok_result.message, nullptr);
}

TEST(FFIInternalResultTest, MapsPlainPathNotFoundToFileNotFound) {
  auto status = arrow::Status::IOError("missing-file").WithDetail(arrow::internal::StatusDetailFromErrno(ENOENT));

  EXPECT_EQ(FFIErrorCodeFromExtendStatus(status, LOON_ARROW_ERROR), LOON_FILE_NOT_FOUND);
}

TEST(FFIInternalResultTest, RoundTripsGenericPermissionStatus) {
  int permission_code = LOON_ARROW_ERROR;
  for (int error_number : {EACCES, EPERM}) {
    auto status =
        arrow::Status::IOError("permission denied").WithDetail(arrow::internal::StatusDetailFromErrno(error_number));
    auto ffi_code = FFIErrorCodeFromExtendStatus(status, LOON_ARROW_ERROR);

    EXPECT_NE(ffi_code, LOON_ARROW_ERROR);
    EXPECT_NE(ffi_code, LOON_AWS_ERROR_ACCESS_DENIED);
    if (permission_code == LOON_ARROW_ERROR) {
      permission_code = ffi_code;
    } else {
      EXPECT_EQ(ffi_code, permission_code);
    }
  }

  auto message = std::string(kFFIErrorCodeMarker) + std::to_string(permission_code) + "; permission denied";
  auto restored = MakeBridgeErrorStatus("read object", message);
  EXPECT_TRUE(restored.IsIOError());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(restored), EACCES);
  EXPECT_EQ(restored.message().find(kFFIErrorCodeMarker), std::string::npos);
}

TEST(FFIInternalResultTest, RoundTripsNotSupportedStatus) {
  auto ffi_code =
      FFIErrorCodeFromExtendStatus(arrow::Status::NotImplemented("unsupported operation"), LOON_ARROW_ERROR);
  EXPECT_EQ(ffi_code, LOON_NOT_SUPPORT);

  auto message = std::string(kFFIErrorCodeMarker) + std::to_string(ffi_code) + "; unsupported operation";
  auto restored = MakeBridgeErrorStatus("read object", message);
  EXPECT_TRUE(restored.IsNotImplemented()) << restored.ToString();
  EXPECT_EQ(restored.message().find(kFFIErrorCodeMarker), std::string::npos);
}

TEST(FFIInternalResultTest, RestoresStatusFromFFIErrorMessage) {
  auto timeout = MakeBridgeErrorStatus("outer: __LOON_FFI_ERRCODE__=108; read: timeout");
  auto timeout_detail = ExtendStatusDetail::UnwrapStatus(timeout);
  ASSERT_NE(timeout_detail, nullptr);
  EXPECT_EQ(timeout_detail->code(), ExtendStatusCode::StorageTransientTimeout);
  EXPECT_TRUE(timeout_detail->retryable());
  EXPECT_EQ(timeout.message().find("__LOON_FFI_ERRCODE__="), std::string::npos);

  auto not_found = MakeBridgeErrorStatus("__LOON_FFI_ERRCODE__=12; object missing");
  EXPECT_TRUE(not_found.IsIOError());
  EXPECT_EQ(arrow::internal::ErrnoFromStatus(not_found), ENOENT);
  EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(not_found), nullptr);

  auto aws_not_found = MakeBridgeErrorStatus("__LOON_FFI_ERRCODE__=104; object missing");
  auto aws_not_found_detail = ExtendStatusDetail::UnwrapStatus(aws_not_found);
  ASSERT_NE(aws_not_found_detail, nullptr);
  EXPECT_EQ(aws_not_found_detail->code(), ExtendStatusCode::AwsErrorNotFound);
  EXPECT_FALSE(aws_not_found_detail->retryable());

  auto ordinary = MakeBridgeErrorStatus("ordinary FFI failure");
  EXPECT_TRUE(ordinary.IsIOError());
  EXPECT_EQ(ExtendStatusDetail::UnwrapStatus(ordinary), nullptr);
  EXPECT_EQ(ordinary.message(), "ordinary FFI failure");
}

TEST(FFIInternalResultTest, PublicAsyncReadsDeliverBytesAndRetainTheFileUntilCompletion) {
  for (const bool deferred : {false, true}) {
    SCOPED_TRACE(deferred);
    std::function<void()> finish;
    auto file = std::make_shared<LegacyAsyncRandomAccessFile>(arrow::Status::OK(), deferred ? &finish : nullptr);
    std::weak_ptr<LegacyAsyncRandomAccessFile> origin = file;
    uint8_t buffer[4]{};
    AsyncReadCallbackCapture capture;
    {
      RandomAccessFileWrapper wrapper(std::move(file));
      auto handle = reinterpret_cast<FileSystemReaderHandle>(&wrapper);
      bool supported = false;
      auto capability = loon_filesystem_reader_supports_async(handle, &supported);
      ASSERT_EQ(capability.err_code, LOON_SUCCESS);
      ASSERT_TRUE(supported);
      auto submit = loon_filesystem_reader_readat_async(handle, 5, sizeof(buffer), buffer, true, CaptureAsyncReadResult,
                                                        &capture);
      ASSERT_EQ(submit.err_code, LOON_SUCCESS);
      EXPECT_EQ(capture.callback_count, deferred ? 0 : 1);
    }
    if (deferred) {
      EXPECT_FALSE(origin.expired());
      ASSERT_TRUE(finish);
      finish();
      finish = {};
    }
    EXPECT_TRUE(origin.expired());
    EXPECT_EQ(capture.callback_count, 1);
    EXPECT_EQ(capture.result.err_code, LOON_SUCCESS);
    EXPECT_EQ(capture.bytes_read, sizeof(buffer));
    EXPECT_EQ(std::string(reinterpret_cast<char*>(buffer), sizeof(buffer)), "payl");
    loon_ffi_free_result(&capture.result);
  }
}

TEST(FFIInternalResultTest, AsyncReadCallbackPreservesExtendStatusCode) {
  auto status = MakeExtendError(ExtendStatusCode::StorageTransientNetwork, "network", "network detail");
  auto file = std::make_shared<LegacyAsyncRandomAccessFile>(status);
  auto wrapper = std::make_unique<RandomAccessFileWrapper>(std::move(file));
  auto handle = reinterpret_cast<FileSystemReaderHandle>(wrapper.get());
  uint8_t buffer[4] = {};
  for (bool should_exact_read : {false, true}) {
    SCOPED_TRACE(should_exact_read);
    AsyncReadCallbackCapture capture;
    auto submit_result = loon_filesystem_reader_readat_async(handle, 0, sizeof(buffer), buffer, should_exact_read,
                                                             CaptureAsyncReadResult, &capture);

    EXPECT_EQ(submit_result.err_code, LOON_SUCCESS);
    EXPECT_EQ(submit_result.message, nullptr);
    EXPECT_EQ(capture.callback_count, 1);
    EXPECT_EQ(capture.result.err_code, LOON_TRANSIENT_NETWORK);
    EXPECT_EQ(capture.bytes_read, 0);
    ASSERT_NE(capture.result.message, nullptr);
    EXPECT_NE(std::string(capture.result.message).find("network"), std::string::npos);
    loon_ffi_free_result(&capture.result);
  }
}

}  // namespace milvus_storage::test
