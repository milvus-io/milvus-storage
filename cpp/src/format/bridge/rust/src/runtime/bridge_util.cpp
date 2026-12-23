// Copyright 2026 Zilliz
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

#include "runtime/bridge_util.h"

#include <cerrno>
#include <charconv>
#include <string>

#include <arrow/util/io_util.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/ffi_c.h"

namespace milvus_storage {
namespace {

std::string JoinContextAndMessage(std::string_view context, std::string_view message) {
  if (context.empty()) {
    return std::string(message);
  }
  if (message.empty()) {
    return std::string(context);
  }
  std::string result;
  result.reserve(context.size() + 2 + message.size());
  result.append(context);
  result.append(": ");
  result.append(message);
  return result;
}

/// Returns the message without the marker in [begin, end) and the "; " that follows it.
std::string RemoveMarker(std::string_view message, size_t begin, size_t end) {
  if (end < message.size() && message[end] == ';') {
    ++end;
  }
  if (end < message.size() && message[end] == ' ') {
    ++end;
  }
  std::string result;
  result.reserve(message.size());
  result.append(message.substr(0, begin));
  result.append(message.substr(end));
  return result;
}

}  // namespace

arrow::Status MakeBridgeErrorStatus(std::string_view message) {
  if (auto panic_pos = message.find(kPanicMarker); panic_pos != std::string_view::npos) {
    // An FFI error code in the message decides about a panic too.
    const auto panic_message = RemoveMarker(message, panic_pos, panic_pos + kPanicMarker.size());
    return panic_message.find(kFFIErrorCodeMarker) == std::string::npos ? arrow::Status::Invalid(panic_message)
                                                                        : MakeBridgeErrorStatus(panic_message);
  }

  auto marker_pos = message.find(kFFIErrorCodeMarker);
  if (marker_pos == std::string_view::npos) {
    return arrow::Status::IOError(message);
  }

  auto code_start = marker_pos + kFFIErrorCodeMarker.size();
  auto code_end = code_start;
  while (code_end < message.size() && message[code_end] >= '0' && message[code_end] <= '9') {
    ++code_end;
  }
  if (code_end == code_start) {
    return arrow::Status::IOError(message);
  }

  int ffi_err_code = 0;
  auto parse_result = std::from_chars(message.data() + code_start, message.data() + code_end, ffi_err_code);
  if (parse_result.ec != std::errc()) {
    return arrow::Status::IOError(message);
  }

  std::string clean_message = RemoveMarker(message, marker_pos, code_end);
  if (clean_message.empty()) {
    clean_message = "Unknown FFI error";
  }

  if (ffi_err_code == LOON_FILE_NOT_FOUND) {
    return arrow::Status::IOError(clean_message).WithDetail(arrow::internal::StatusDetailFromErrno(ENOENT));
  }
  if (ffi_err_code == LOON_PERMISSION_DENIED) {
    return arrow::Status::IOError(clean_message).WithDetail(arrow::internal::StatusDetailFromErrno(EACCES));
  }
  if (ffi_err_code == LOON_NOT_SUPPORT) {
    return arrow::Status::NotImplemented(clean_message);
  }
  if (auto code = ExtendStatusCodeFromInt(ffi_err_code); code.has_value()) {
    return MakeExtendError(*code, clean_message, clean_message);
  }
  return arrow::Status::IOError(clean_message);
}

arrow::Status MakeBridgeErrorStatus(std::string_view context, std::string_view message) {
  auto status = MakeBridgeErrorStatus(message);
  return status.WithMessage(JoinContextAndMessage(context, status.message()));
}

arrow::Status MakeBridgeErrorStatus(std::string_view context, const arrow::Status& status) {
  if (status.ok()) {
    return status;
  }
  if (status.message().find(kFFIErrorCodeMarker) != std::string::npos ||
      status.message().find(kPanicMarker) != std::string::npos) {
    return MakeBridgeErrorStatus(context, status.message());
  }
  return status.WithMessage(JoinContextAndMessage(context, status.message()));
}

}  // namespace milvus_storage
