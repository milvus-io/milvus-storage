// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace milvus_storage {

struct CppKeyRetrieverContext {
  std::function<std::string(const std::string&)> callback;
  // Only Parquet exposes the sanitized diagnostic from a native callback.
  bool include_diagnostic = false;
};

struct KeyRetrieverCallbacks {
  size_t ctx = 0;
  size_t retrieve_fn = 0;
  size_t free_fn = 0;
  size_t drop_ctx_fn = 0;
};

// Transfer ownership only at the call into Rust. Rust adopts the entire table
// on entry, including on validation errors and failed asynchronous submission.
KeyRetrieverCallbacks ReleaseKeyRetriever(std::unique_ptr<CppKeyRetrieverContext> context) noexcept;

}  // namespace milvus_storage
