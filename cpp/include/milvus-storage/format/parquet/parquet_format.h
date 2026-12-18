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

#include <memory>
#include <string>

#include "milvus-storage/format/format.h"
#include "milvus-storage/properties.h"

namespace milvus_storage {

namespace parquet {

enum class Backend { Cpp, Rust };

inline arrow::Result<Backend> ParseBackend(const std::shared_ptr<const api::Properties>& properties, const char* key) {
  ARROW_ASSIGN_OR_RAISE(auto backend, api::GetValue<std::string>(properties, key));
  if (backend == "cpp") {
    return Backend::Cpp;
  }
  if (backend == "rust") {
    return Backend::Rust;
  }
  return arrow::Status::Invalid("Invalid ", key, ": ", backend);
}

inline arrow::Result<Backend> GetReaderBackend(const std::shared_ptr<const api::Properties>& properties) {
  return ParseBackend(properties, PROPERTY_READER_PARQUET_BACKEND);
}

inline arrow::Result<Backend> GetWriterBackend(const std::shared_ptr<const api::Properties>& properties) {
  return ParseBackend(properties, PROPERTY_WRITER_PARQUET_BACKEND);
}

// Use the same reader backend as dispatch so a cache hit cannot
// bypass validation or reuse metadata from another backend.
inline std::string BackendCacheKeySuffix(const std::shared_ptr<const api::Properties>& properties) {
  if (!properties) {
    return ";backend=cpp";
  }
  auto backend_res = GetReaderBackend(properties);
  if (!backend_res.ok()) {
    return ";backend=invalid";
  }
  return *backend_res == Backend::Rust ? ";backend=rust" : ";backend=cpp";
}

}  // namespace parquet

class ParquetFormat final : public PlainFormat {
  protected:
  [[nodiscard]] arrow::Result<std::shared_ptr<FormatReader>> make_reader(
      const std::shared_ptr<arrow::fs::FileSystem>& fs,
      const std::shared_ptr<arrow::Schema>& read_schema,
      const std::string& resolved_path,
      const std::shared_ptr<const api::Properties>& properties,
      const std::vector<std::string>& needed_columns,
      const std::function<std::string(const std::string&)>& key_retriever,
      uint64_t file_size,
      uint64_t footer_size) override;

  [[nodiscard]] arrow::Result<std::unique_ptr<FormatWriter>> make_writer(
      const std::shared_ptr<arrow::fs::FileSystem>& fs,
      const std::shared_ptr<arrow::Schema>& schema,
      const std::string& file_path,
      const std::shared_ptr<const api::Properties>& properties) override;
};

}  // namespace milvus_storage
