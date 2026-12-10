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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <arrow/status.h>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/properties.h"

namespace milvus_storage {

inline constexpr size_t kDefaultFooterBundleParallelism = 8;
inline constexpr uint64_t kDefaultFooterBundleRowGroupBytes = 512 * 1024;
inline constexpr uint64_t kDefaultFooterBundleMaxShardBytes = 512 * 1024;
inline constexpr uint64_t kMaxSingleFooterBytes = 32 * 1024 * 1024;

struct FooterBytes {
  uint64_t file_size = 0;
  std::string bytes;
};

struct FooterBundleBuildOptions {
  size_t parallelism = kDefaultFooterBundleParallelism;
  uint64_t row_group_bytes = kDefaultFooterBundleRowGroupBytes;
  uint64_t max_shard_bytes = kDefaultFooterBundleMaxShardBytes;
  uint64_t max_single_footer_bytes = kMaxSingleFooterBytes;
};

class FooterBundleBuilder {
  public:
  static arrow::Status BuildForColumnGroups(const std::string& base_path,
                                            api::ColumnGroups& groups,
                                            const std::shared_ptr<const api::Properties>& properties,
                                            const FooterBundleBuildOptions& options = {});
};

}  // namespace milvus_storage
