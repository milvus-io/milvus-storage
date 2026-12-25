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
  // Columns from one load() or load_async() call share this Reader. Only combine
  // fields in Reader::take when their Reader instances match. Do not call
  // set_keyretriever concurrently with reads through the Reader or its accessors.
  std::shared_ptr<Reader> reader;
  std::string column_name;  // Physical column for multi-field Reader::take.
  int64_t num_rows;
  bool use_mmap;  // Always false for the uncached loader.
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
  // Keep the target manifest immutable. Arrow field names must match manifest
  // column names. LoadedColumns uses PARQUET:field_id or a numeric field name as its key.
  //
  // Optional Arrow field metadata controls how each column opens.
  // - is_vector and has_index default to false. Scalars use loader.warmup.scalar_field.
  //   Vectors with an index use loader.warmup.vector_field. Without an index the
  //   raw vector serves searches and uses loader.warmup.vector_index.
  // - warmup overrides that default with "sync", "async" or "disable".
  // - preload and allow_lazy default to true. Lazy opening requires both
  //   loader.lazy_column_group_enabled and allow_lazy. When enabled, it defers
  //   the column until first use if preload is false or warmup is "disable".
  // - mmap is a reserved boolean. The uncached loader validates it but never maps data.
  //
  // Eager and lazy reads share the optional key retriever. It may be called
  // concurrently and must remain usable after the loader is destroyed.
  static std::unique_ptr<ColumnLoader> create(const std::shared_ptr<const Manifest>& manifest,
                                              const std::shared_ptr<arrow::Schema>& schema,
                                              std::shared_ptr<const Properties> properties,
                                              KeyRetriever key_retriever = {});
  virtual ~ColumnLoader() = default;

  // A null previous manifest marks every column as added. A retained column is
  // replaced when its ordered file paths or row ranges change.
  [[nodiscard]] virtual arrow::Result<ColumnDiff> diff(const std::shared_ptr<const Manifest>& previous) const = 0;

  // estimate(), load() and load_async() use the same column names. An empty list
  // selects no columns. The uncached estimate uses manifest size hints for eager
  // files and returns Invalid if both footer size and file size are unavailable.
  [[nodiscard]] virtual arrow::Result<milvus::cachinglayer::LoadingResourceUsage> estimate(
      const std::vector<std::string>& needed_columns) const = 0;

  [[nodiscard]] virtual arrow::Result<LoadedColumns> load(const std::vector<std::string>& needed_columns) const = 0;
  // Schedule the returned SemiFuture on the caller's executor.
  [[nodiscard]] virtual folly::SemiFuture<arrow::Result<LoadedColumns>> load_async(
      std::vector<std::string> needed_columns, folly::CancellationToken cancellation = {}) const = 0;
};

}  // namespace milvus_storage::api
