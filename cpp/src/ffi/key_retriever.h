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

#include <memory>
#include <mutex>

#include "milvus-storage/common/encryption_util.h"
#include "milvus-storage/format/format_reader.h"

namespace milvus_storage {

// Serialize the callback and the copy of its borrowed result across all
// readers derived from one registration.
template <typename Mutex = std::mutex>
inline KeyRetriever WrapCKeyRetriever(const char* (*cb)(const char*)) {
  if (!cb) {
    return {};
  }
  return [cb, mutex = std::make_shared<Mutex>()](const std::string& metadata) -> std::string {
    if (metadata.find('\0') != std::string::npos) {
      return {};
    }
    std::lock_guard lock(*mutex);
    const char* result = cb(metadata.c_str());
    if (!result) {
      return {};
    }
    auto key = DecodeBase64EncryptionKey(result);
    return key.ok() ? std::move(key).ValueOrDie() : std::string{};
  };
}

}  // namespace milvus_storage
