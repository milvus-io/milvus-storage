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

#include "milvus-storage/format/column_group_writer.h"

#include <algorithm>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <iostream>
#include <regex>
#include <sstream>
#include <filesystem>

#include <nlohmann/json.hpp>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/common/log.h"
#include "milvus-storage/common/path_util.h"  // for kSep
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/format/column_group_reader.h"
#include <fmt/format.h>
#include "milvus-storage/properties.h"

namespace milvus_storage::api {

class ColumnGroupWriterImpl final : public ColumnGroupWriter {
  public:
  ColumnGroupWriterImpl(const std::string& base_path,
                        const size_t& column_group_id,
                        const std::shared_ptr<ColumnGroup>& column_group,
                        const std::shared_ptr<arrow::Schema>& schema,
                        const std::shared_ptr<const Properties>& properties)
      : base_path_(base_path),
        column_group_id_(column_group_id),
        column_group_(column_group),
        schema_(schema),
        properties_(properties),
        format_writer_(nullptr),
        column_uncompressed_sizes_(schema->num_fields()) {}

  [[nodiscard]] arrow::Status Write(const std::shared_ptr<arrow::RecordBatch> record) override {
    // Fault injection point for testing
    FIU_RETURN_ON(FIUKEY_COLUMN_GROUP_WRITE_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_COLUMN_GROUP_WRITE_FAIL)));

    ARROW_RETURN_NOT_OK(format_writer_->Write(record));
    written_bytes_ += GetRecordBatchMemorySize(record);
    // Each column's footprint is computed independently of buffers shared with other columns.
    for (int i = 0; i < record->num_columns(); ++i) {
      column_uncompressed_sizes_[i] += GetArrowArrayMemorySize(record->column(i));
    }
    return arrow::Status::OK();
  }

  [[nodiscard]] arrow::Status Flush() override {
    ARROW_RETURN_NOT_OK(format_writer_->Flush());

    if (written_bytes_ == 0 || written_bytes_ < max_bytes_limit_) {
      return arrow::Status::OK();
    }

    // rolling to next file
    ARROW_RETURN_NOT_OK(finalize_current_file());
    written_bytes_ = 0;
    std::fill(column_uncompressed_sizes_.begin(), column_uncompressed_sizes_.end(), 0);

    ARROW_ASSIGN_OR_RAISE(format_writer_,
                          create_format_writer(base_path_, column_group_id_, column_group_, schema_, properties_));

    return arrow::Status::OK();
  }

  [[nodiscard]] size_t GetRetainedBufferSize() const override { return format_writer_->GetRetainedBufferSize(); }

  [[nodiscard]] arrow::Result<std::vector<ColumnGroupFile>> Close() override {
    assert(format_writer_);
    ARROW_RETURN_NOT_OK(finalize_current_file());
    return written_files_;
  }

  [[nodiscard]] arrow::Status Open() override {
    assert(!format_writer_);
    ARROW_ASSIGN_OR_RAISE(format_writer_,
                          create_format_writer(base_path_, column_group_id_, column_group_, schema_, properties_));
    ARROW_ASSIGN_OR_RAISE(max_bytes_limit_, api::GetValue<uint64_t>(properties_, PROPERTY_WRITER_FILE_ROLLING_SIZE));
    return arrow::Status::OK();
  }

  private:
  arrow::Status finalize_current_file() {
    if (written_bytes_ == 0) {
      return format_writer_->Close().status();
    }

    // Serialize the optional property before closing the format writer.
    std::optional<std::string> serialized_sizes;
    try {
      auto sizes = nlohmann::json::object();
      for (int i = 0; i < schema_->num_fields(); ++i) {
        sizes[schema_->field(i)->name()] = column_uncompressed_sizes_[i];
      }
      serialized_sizes = sizes.dump();
    } catch (const nlohmann::json::exception& error) {
      LOG_STORAGE_WARNING_ << fmt::format(
          "Skipping column uncompressed sizes. [base_path={}, column_group_id={}, error={}]", base_path_,
          column_group_id_, error.what());
    } catch (const std::bad_alloc& error) {
      return arrow::Status::OutOfMemory("Failed to serialize column uncompressed sizes: ", error.what());
    }

    ARROW_ASSIGN_OR_RAISE(auto file, format_writer_->Close());
    if (serialized_sizes) {
      // JSON mapping physical column names to their cumulative uncompressed Arrow buffer bytes in this file.
      // ex. "column_uncompressed_sizes" : json`{"100": 8192, "101": 32768}`
      file.properties.emplace(kPropertyColumnUncompressedSizes, std::move(*serialized_sizes));
    }
    written_files_.emplace_back(std::move(file));
    return arrow::Status::OK();
  }

  static arrow::Result<std::unique_ptr<FormatWriter>> create_format_writer(
      const std::string& base_path,
      const size_t& column_group_id,
      const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
      const std::shared_ptr<arrow::Schema>& schema,
      const std::shared_ptr<const milvus_storage::api::Properties>& properties) {
    assert(column_group && schema);
    auto format = column_group->format;

    // Create schema with only the columns for this column group
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto& column_name : column_group->columns) {
      auto field = schema->GetFieldByName(column_name);
      if (!field) {
        return arrow::Status::Invalid(fmt::format("Column '{}' not found in schema. [base_path={}, column_group_id={}]",
                                                  column_name, base_path, column_group_id));
      }
      fields.emplace_back(field);
    }
    auto column_group_schema = arrow::schema(fields);
    ARROW_ASSIGN_OR_RAISE(auto file_system, milvus_storage::FilesystemCache::getInstance().get(properties, base_path));

    // If current file system is local, create the parent directory if not exist
    // If current file system is remote, putobject will auto
    // create the parent directory if not exist
    if (IsLocalFileSystem(file_system)) {
      ARROW_RETURN_NOT_OK(file_system->CreateDir(get_data_path(base_path)));
    }

    ARROW_ASSIGN_OR_RAISE(auto* fmt, milvus_storage::Format::get(format));
    auto file_path = get_data_filepath(base_path, column_group_id, format);
    return fmt->create_writer(file_system, schema, file_path, base_path, properties);
  }

  private:
  std::string base_path_;
  size_t column_group_id_;
  std::shared_ptr<ColumnGroup> column_group_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<const Properties> properties_;

  std::unique_ptr<FormatWriter> format_writer_;

  uint64_t max_bytes_limit_{0};
  uint64_t written_bytes_{0};
  std::vector<uint64_t> column_uncompressed_sizes_;

  std::vector<ColumnGroupFile> written_files_;
};

arrow::Result<std::unique_ptr<ColumnGroupWriter>> ColumnGroupWriter::create(
    const std::string& base_path,
    const size_t& column_group_id,
    const std::shared_ptr<ColumnGroup>& column_group,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::shared_ptr<const Properties>& properties) {
  std::unique_ptr<ColumnGroupWriterImpl> writer;
  assert(column_group && schema);
  writer = std::make_unique<ColumnGroupWriterImpl>(base_path, column_group_id, column_group, schema, properties);
  ARROW_RETURN_NOT_OK(writer->Open());
  return writer;
}

}  // namespace milvus_storage::api
