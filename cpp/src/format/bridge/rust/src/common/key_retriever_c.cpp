// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

#include "common/key_retriever_c.h"

#include <cstring>
#include <new>
#include <string_view>

#include <fmt/format.h>
#include <folly/Try.h>

#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/ffi_internal/result.h"
#include "runtime/bridge_util.h"

namespace milvus_storage {
namespace {

constexpr int32_t kKeyOk = 0;
constexpr int32_t kKeyGenericError = 1;
constexpr int32_t kKeyNotFound = 4;

bool copy_bytes_to_buffer(std::string_view src, uint8_t** out_ptr, size_t* out_len) noexcept {
  if (src.empty()) {
    return true;
  }
  auto* buf = new (std::nothrow) uint8_t[src.size()];
  if (!buf) {
    return false;
  }
  std::memcpy(buf, src.data(), src.size());
  *out_ptr = buf;
  *out_len = src.size();
  return true;
}

int32_t retrieve_key_trampoline(void* ctx_raw,
                                const uint8_t* meta_ptr,
                                size_t meta_len,
                                uint8_t** out_key,
                                size_t* out_len,
                                uint8_t** out_err,
                                size_t* out_err_len) noexcept {
  *out_key = nullptr;
  *out_len = 0;
  *out_err = nullptr;
  *out_err_len = 0;
  auto* ctx = static_cast<CppKeyRetrieverContext*>(ctx_raw);
  if (!ctx || !ctx->callback || (!meta_ptr && meta_len != 0)) {
    return kKeyGenericError;
  }
  constexpr std::string_view failure = "KeyRetriever callback failed";
  try {
    std::string meta;
    if (meta_len != 0) {
      meta.assign(reinterpret_cast<const char*>(meta_ptr), meta_len);
    }
    const auto retrieved = folly::makeTryWith([&] { return ctx->callback(meta); });
    if (retrieved.hasException()) {
      if (ctx->include_diagnostic) {
        // Preserve the retry classification, but never trust markers in callback text.
        const auto status = StatusFromException(retrieved.exception().to_exception_ptr());
        const std::string_view diagnostic = status.message();
        const auto prefix = diagnostic.substr(0, diagnostic.find(kFFIErrorCodeMarker));
        const auto message = fmt::format("{}{}; {}", kFFIErrorCodeMarker, FFIErrorCodeFromExtendStatus(status),
                                         prefix.empty() ? failure : prefix);
        (void)copy_bytes_to_buffer(message, out_err, out_err_len);
      } else {
        (void)copy_bytes_to_buffer(failure, out_err, out_err_len);
      }
      return kKeyGenericError;
    }
    const auto& key = retrieved.value();
    if (key.empty()) {
      return kKeyNotFound;
    }
    return copy_bytes_to_buffer(key, out_key, out_len) ? kKeyOk : kKeyGenericError;
  } catch (...) {
    (void)copy_bytes_to_buffer(failure, out_err, out_err_len);
  }
  return kKeyGenericError;
}

void free_key_trampoline(uint8_t* key_ptr, size_t /*key_len*/) noexcept { delete[] key_ptr; }

void drop_key_ctx_trampoline(void* ctx_raw) noexcept { delete static_cast<CppKeyRetrieverContext*>(ctx_raw); }

}  // namespace

KeyRetrieverCallbacks ReleaseKeyRetriever(std::unique_ptr<CppKeyRetrieverContext> context) noexcept {
  if (!context) {
    return {};
  }
  return {reinterpret_cast<size_t>(context.release()), reinterpret_cast<size_t>(&retrieve_key_trampoline),
          reinterpret_cast<size_t>(&free_key_trampoline), reinterpret_cast<size_t>(&drop_key_ctx_trampoline)};
}

}  // namespace milvus_storage
