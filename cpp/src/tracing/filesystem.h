// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

namespace milvus_storage {
class FileSystemProxy;

namespace tracing {
// Keep the original subtree and all its filesystem capabilities.
std::shared_ptr<FileSystemProxy> WrapFileSystem(std::shared_ptr<FileSystemProxy> filesystem) noexcept;
}  // namespace tracing
}  // namespace milvus_storage
