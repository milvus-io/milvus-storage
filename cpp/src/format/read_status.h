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

#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <arrow/result.h>
#include <folly/OperationCancelled.h>
#include <folly/Try.h>
#include <folly/futures/Future.h>
#include <parquet/exception.h>

namespace milvus_storage {

inline bool IsReadCancellation(const folly::exception_wrapper& error) {
  if (auto* parquet_error = error.get_exception<::parquet::ParquetStatusException>()) {
    return parquet_error->status().IsCancelled();
  }
  return error.is_compatible_with<folly::FutureCancellation>() || error.is_compatible_with<folly::OperationCancelled>();
}

inline arrow::Status ReadExceptionStatus(const folly::exception_wrapper& error,
                                         const char* operation = "Storage read",
                                         arrow::StatusCode fallback = arrow::StatusCode::IOError) {
  if (error.is_compatible_with<std::bad_alloc>()) {
    return arrow::Status::OutOfMemory(operation, " allocation failed");
  }
  if (auto* parquet_error = error.get_exception<::parquet::ParquetStatusException>()) {
    return parquet_error->status();
  }
  if (IsReadCancellation(error)) {
    return arrow::Status::Cancelled(operation, " cancelled");
  }
  // Callback diagnostics can contain key material. Preserve the operation context.
  return arrow::Status(fallback, std::string(operation) + " failed");
}

inline arrow::Status CurrentReadExceptionStatus(const char* operation) {
  return ReadExceptionStatus(folly::exception_wrapper(std::current_exception()), operation,
                             arrow::StatusCode::UnknownError);
}

// Convert exceptions only where a caller or cache consumes an Arrow result.
template <typename T>
T UnwrapReadResult(folly::Try<T>&& result,
                   const char* operation = "Storage read",
                   arrow::StatusCode fallback = arrow::StatusCode::IOError) {
  if (result.hasException()) {
    return ReadExceptionStatus(result.exception(), operation, fallback);
  }
  return std::move(result).value();
}

// collectAll has drained every child. Preserve backend exceptions and
// their typed errors, and give real read failures precedence over cancellation.
template <typename T>
folly::Try<arrow::Status> CollectReadStatus(const std::vector<folly::Try<arrow::Result<T>>>& results) {
  using Status = folly::Try<arrow::Status>;
  Status cancelled(arrow::Status::OK());
  for (const auto& child : results) {
    if (child.hasException()) {
      if (!IsReadCancellation(child.exception())) {
        return Status(child.exception());
      }
      if (!cancelled.hasException()) {
        cancelled = Status(child.exception());
      }
    } else if (const auto& status = child.value().status(); !status.ok()) {
      if (!status.IsCancelled()) {
        return Status(status);
      }
      if (!cancelled.hasException()) {
        cancelled = Status(status);
      }
    }
  }
  return cancelled;
}

}  // namespace milvus_storage
