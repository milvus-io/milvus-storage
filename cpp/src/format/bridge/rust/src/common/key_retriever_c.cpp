// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

#include "common/key_retriever_c.h"

#include <cstring>
#include <exception>
#include <new>
#include <string_view>

#include "runtime/bridge_util.h"

namespace milvus_storage {
namespace {

constexpr int32_t kKeyOk = 0;
constexpr int32_t kKeyGenericError = 1;
constexpr int32_t kKeyNotFound = 4;

void wipe_bytes(void* ptr, size_t len) noexcept {
  auto* bytes = static_cast<volatile uint8_t*>(ptr);
  for (size_t i = 0; i < len; ++i) {
    bytes[i] = 0;
  }
}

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
    std::string key = ctx->callback(meta);
    if (key.empty()) {
      return kKeyNotFound;
    }
    bool copied = copy_bytes_to_buffer(key, out_key, out_len);
    wipe_bytes(key.data(), key.size());
    return copied ? kKeyOk : kKeyGenericError;
  } catch (const std::exception& e) {
    auto message = failure;
    if (ctx->include_diagnostic && e.what() && *e.what()) {
      std::string_view diagnostic(e.what());
      // Native exceptions must never select a storage error code.
      auto prefix = diagnostic.substr(0, diagnostic.find(kFFIErrorCodeMarker));
      if (!prefix.empty()) {
        message = prefix;
      }
    }
    (void)copy_bytes_to_buffer(message, out_err, out_err_len);
  } catch (...) {
    (void)copy_bytes_to_buffer(failure, out_err, out_err_len);
  }
  return kKeyGenericError;
}

void free_key_trampoline(uint8_t* key_ptr, size_t key_len) noexcept {
  if (key_ptr) {
    wipe_bytes(key_ptr, key_len);
    delete[] key_ptr;
  }
}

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
