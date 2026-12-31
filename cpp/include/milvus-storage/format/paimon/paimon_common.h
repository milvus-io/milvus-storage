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

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <arrow/result.h>
#include <arrow/status.h>

#include "milvus-storage/filesystem/fs.h"

namespace milvus_storage::paimon {

inline constexpr char kReadPathKey[] = "read_path";
inline constexpr char kRecordCountKey[] = "record_count";
inline constexpr char kDirectFileReadPath[] = "direct-file";
inline constexpr char kDataSplitReadPath[] = "data-split";

arrow::Result<std::unordered_map<std::string, std::string>> ToStorageOptions(const ArrowFileSystemConfig& config);

// Convert a Milvus URI with a percent-encoded key to Paimon's raw path form.
// file: inputs are encoded URIs; plain local paths are left unchanged.
std::string ToStandardUri(const std::string& milvus_uri);

// Paimon paths contain literal partition escapes, not URI-encoded keys.
// Encode remote keys once; an empty address produces scheme:///bucket/key.
std::string ToMilvusUri(const std::string& standard_uri, const std::string& address);

// Resolve the physical files of a persisted DataSplit without opening the table.
// Direct-file descriptors return an empty list.
arrow::Result<std::vector<std::pair<std::string, int64_t>>> SplitFileSizes(const std::string& path,
                                                                           const std::string& metadata);

}  // namespace milvus_storage::paimon
