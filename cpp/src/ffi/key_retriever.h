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

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "milvus-storage/ffi_c.h"
#include "milvus-storage/format/format_reader.h"

namespace milvus_storage {

struct CKeyRetrieverContext {
  void* ctx = nullptr;
  void (*release_ctx)(void*) = nullptr;

  ~CKeyRetrieverContext() {
    if (release_ctx) {
      release_ctx(ctx);
    }
  }
};

// Keeps a reference to CKeyRetrieverContext across a fallible FFI registration
// and disarms release_ctx on any early error return or exception so storage
// never takes ownership of ctx when an FFI entry point fails.
struct CKeyRetrieverGuard {
  std::shared_ptr<CKeyRetrieverContext> holder;
  bool committed = false;

  ~CKeyRetrieverGuard() {
    if (!committed && holder) {
      holder->release_ctx = nullptr;
    }
  }
};

// Lock-free, binary-safe wrapper with shared ownership of ctx across the handle
// and all derived streams, chunk readers, and async tasks.
// Arms release_ctx before returning (after all fallible allocations succeed).
// When out_holder is provided, callers can disarm holder->release_ctx via
// CKeyRetrieverGuard before unwinding if subsequent registration fails.
inline KeyRetriever WrapCKeyRetriever(const LoonKeyRetriever& retriever,
                                      std::shared_ptr<CKeyRetrieverContext>* out_holder = nullptr) {
  if (!retriever.retrieve) {
    return {};
  }
  auto holder = std::make_shared<CKeyRetrieverContext>();
  holder->ctx = retriever.ctx;
  auto retrieve = retriever.retrieve;
  auto free_key = retriever.free_key;
  KeyRetriever wrapped = [holder, retrieve, free_key](const std::string& metadata) -> std::string {
    uint8_t* out_key = nullptr;
    size_t out_len = 0;
    const int rc =
        retrieve(holder->ctx, reinterpret_cast<const uint8_t*>(metadata.data()), metadata.size(), &out_key, &out_len);
    if (rc != 0) {
      return {};
    }
    struct KeyGuard {
      void* ctx;
      void (*free_fn)(void*, uint8_t*, size_t);
      uint8_t* key;
      size_t len;
      ~KeyGuard() {
        if (free_fn && key) {
          free_fn(ctx, key, len);
        }
      }
    } guard{holder->ctx, free_key, out_key, out_len};
    if (!out_key || out_len == 0) {
      return {};
    }
    return std::string(reinterpret_cast<const char*>(out_key), out_len);
  };
  holder->release_ctx = retriever.release_ctx;
  if (out_holder) {
    *out_holder = std::move(holder);
  }
  return wrapped;
}

}  // namespace milvus_storage
