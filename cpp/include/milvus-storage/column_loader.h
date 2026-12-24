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

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cachinglayer/LoadingOverhead.h"
#include "milvus-storage/column_accessor.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/reader.h"

namespace milvus_storage::api {

struct LoadedColumn {
  std::shared_ptr<Reader> reader;
  std::string column_name;  // Physical column for multi-field Reader::take.
  int64_t num_rows;
  bool use_mmap;
  std::shared_ptr<const ColumnAccessor> accessor;
};

using LoadedColumns = std::unordered_map<int64_t, LoadedColumn>;

// Physical column names only. Selection, index decisions and defaults belong to the caller.
struct ColumnDiff {
  std::vector<std::string> added;
  std::vector<std::string> replaced;
  std::vector<std::string> removed;
};

class ColumnLoader {
  public:
  // Arrow field names must match manifest column names. PARQUET:field_id
  // (or a numeric name) identifies the result. The caller keeps the manifest immutable.
  // The optional key retriever is shared by eager and lazy reads. It may be
  // called concurrently and must remain usable after the loader is destroyed.
  static std::unique_ptr<ColumnLoader> create(const std::shared_ptr<const Manifest>& manifest,
                                              const std::shared_ptr<arrow::Schema>& schema,
                                              std::shared_ptr<const Properties> properties,
                                              KeyRetriever key_retriever = {});
  virtual ~ColumnLoader() = default;

  [[nodiscard]] virtual arrow::Result<ColumnDiff> diff(const std::shared_ptr<const Manifest>& previous) const = 0;

  // Both calls use the same logical selection. Empty means no columns.
  [[nodiscard]] virtual arrow::Result<milvus::cachinglayer::LoadingResourceUsage> estimate(
      const std::vector<std::string>& needed_columns) const = 0;

  [[nodiscard]] virtual arrow::Result<LoadedColumns> load(const std::vector<std::string>& needed_columns) const = 0;
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<LoadedColumns>> load_async(
      std::vector<std::string> needed_columns, folly::CancellationToken cancellation = {}) const = 0;
};

}  // namespace milvus_storage::api
