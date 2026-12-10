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

#include <arrow/type.h>

#include "milvus-storage/format/footer_bundle.h"

namespace milvus_storage::footer_bundle {

inline constexpr char kVersionKey[] = "milvus.footer_bundle.format_version";
inline constexpr char kEncodingKey[] = "milvus.footer_bundle.encoding";
inline constexpr char kEncoding[] = "raw_tail_v1";
inline constexpr int64_t kMaxFullReadBytes = 16 * 1024 * 1024;

inline std::shared_ptr<arrow::Schema> schema() {
  return arrow::schema({arrow::field("path", arrow::utf8(), false), arrow::field("file_size", arrow::uint64(), false),
                        arrow::field("footer_bytes", arrow::binary(), false)});
}

}  // namespace milvus_storage::footer_bundle
