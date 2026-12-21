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

#include "milvus-storage/format/vortex/vortex_writer.h"
#include <arrow/c/bridge.h>
#include <arrow/chunked_array.h>
#include <arrow/array.h>
#include <string>
#include <utility>

#include "milvus-storage/properties.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/encryption_util.h"
#include "milvus-storage/filesystem/fs.h"

namespace milvus_storage::vortex {

using namespace milvus_storage::api;

namespace {

struct VortexEncryptionOptions {
  bool enabled = false;
  std::string raw_key;
  std::string enc_meta;
};

arrow::Result<VortexEncryptionOptions> ResolveEncryptionOptions(
    const std::shared_ptr<const api::Properties>& properties, bool reject_disabled_params) {
  ARROW_ASSIGN_OR_RAISE(auto enabled, GetValue<bool>(properties, PROPERTY_WRITER_ENC_ENABLE));
  if (!enabled) {
    if (reject_disabled_params && properties &&
        (properties->contains(PROPERTY_WRITER_ENC_KEY) || properties->contains(PROPERTY_WRITER_ENC_META) ||
         properties->contains(PROPERTY_WRITER_ENC_ALGORITHM))) {
      return arrow::Status::Invalid("Vortex encryption properties require writer.enc.enable=true");
    }
    return VortexEncryptionOptions{};
  }
  ARROW_ASSIGN_OR_RAISE(auto algorithm, GetValue<std::string>(properties, PROPERTY_WRITER_ENC_ALGORITHM));
  if (algorithm != ENCRYPTION_ALGORITHM_AES_GCM_V1) {
    return arrow::Status::Invalid("Vortex encryption requires AES_GCM_V1");
  }
  ARROW_ASSIGN_OR_RAISE(auto key, GetValue<std::string>(properties, PROPERTY_WRITER_ENC_KEY));
  ARROW_ASSIGN_OR_RAISE(auto raw_key, DecodeBase64EncryptionKey(key));
  ARROW_ASSIGN_OR_RAISE(auto enc_meta, GetValue<std::string>(properties, PROPERTY_WRITER_ENC_META));
  return VortexEncryptionOptions{true, std::move(raw_key), std::move(enc_meta)};
}

}  // namespace

arrow::Status ValidateEncryptionProperties(const std::shared_ptr<const api::Properties>& properties,
                                           bool reject_disabled_params) {
  ARROW_ASSIGN_OR_RAISE(auto enc, ResolveEncryptionOptions(properties, reject_disabled_params));
  if (!enc.enabled) {
    return arrow::Status::OK();
  }
  ARROW_ASSIGN_OR_RAISE(auto enable_stats, GetValue<bool>(properties, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS));
  return CatchRustStatus(
      [](std::string_view message) { return arrow::Status::Invalid("Invalid Vortex encryption options: ", message); },
      [&] {
        ffi::vortex_validate_encryption_options(
            {reinterpret_cast<const uint8_t*>(enc.raw_key.data()), enc.raw_key.size()},
            {reinterpret_cast<const uint8_t*>(enc.enc_meta.data()), enc.enc_meta.size()}, enable_stats);
      });
}

arrow::Result<std::unique_ptr<VortexFileWriter>> VortexFileWriter::Open(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    std::shared_ptr<arrow::Schema> schema,
    const std::string& file_path,
    const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto enable_stats, GetValue<bool>(properties, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS));
  ARROW_ASSIGN_OR_RAISE(auto version, GetValue<uint64_t>(properties, PROPERTY_WRITER_VORTEX_FORMAT_VERSION));
  ARROW_ASSIGN_OR_RAISE(auto group_size, GetValue<uint64_t>(properties, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE));
  ARROW_ASSIGN_OR_RAISE(auto enable_zstd, GetValue<bool>(properties, PROPERTY_WRITER_VORTEX_ENABLE_ZSTD));
  ARROW_ASSIGN_OR_RAISE(auto enc, ResolveEncryptionOptions(properties, /*reject_disabled_params=*/false));
  auto fs_holder = std::make_unique<FileSystemWrapper>(fs);
  ARROW_ASSIGN_OR_RAISE(auto vx_writer, VortexWriter::Open(reinterpret_cast<uint8_t*>(fs_holder.get()), file_path,
                                                           enable_stats, static_cast<uint32_t>(version), group_size,
                                                           enable_zstd, enc.enabled, enc.raw_key, enc.enc_meta));
  return std::unique_ptr<VortexFileWriter>(
      new VortexFileWriter(std::move(fs_holder), std::move(vx_writer), std::move(schema), file_path));
}

VortexFileWriter::VortexFileWriter(std::unique_ptr<FileSystemWrapper> fs_holder,
                                   VortexWriter vx_writer,
                                   std::shared_ptr<arrow::Schema> schema,
                                   std::string file_path)
    : closed_(false),
      file_path_(std::move(file_path)),
      fs_holder_(std::move(fs_holder)),
      vx_writer_(std::move(vx_writer)),
      schema_(std::move(schema)) {}

arrow::Status VortexFileWriter::Write(const std::shared_ptr<arrow::RecordBatch> batch) {
  if (closed_) {
    return arrow::Status::Invalid("Vortex writer is closed. [file_path=", file_path_, "]");
  }

  assert(!closed_);
  assert(batch->schema()->Equals(*schema_, false));

  ARROW_ASSIGN_OR_RAISE(auto arrow_struct_array, batch->ToStructArray());
  assert(arrow_struct_array->num_fields() != 0);
  ArrowArray exported_array;
  ArrowSchema exported_schema;
  ARROW_RETURN_NOT_OK(arrow::ExportArray(*arrow_struct_array, &exported_array, &exported_schema));
  auto status = vx_writer_.Write(exported_schema, exported_array);
  if (!status.ok()) {
    closed_ = true;
    return MakeBridgeErrorStatus("Failed to write Vortex file", status);
  }
  written_rows_ += batch->num_rows();
  return arrow::Status::OK();
}

arrow::Status VortexFileWriter::Flush() {
  if (closed_) {
    return arrow::Status::Invalid("Vortex writer is closed. [file_path=", file_path_, "]");
  }

  assert(!closed_);
  auto status = vx_writer_.Flush();
  if (!status.ok()) {
    closed_ = true;
    return MakeBridgeErrorStatus("Failed to flush Vortex file", status);
  }
  return arrow::Status::OK();
}

arrow::Result<api::ColumnGroupFile> VortexFileWriter::Close() {
  if (closed_) {
    return arrow::Status::Invalid("Vortex writer is closed. [file_path=", file_path_, "]");
  }

  assert(!closed_);

  // Close returns the total file size and footer size from WriteSummary
  auto summary_result = vx_writer_.Close();
  if (!summary_result.ok()) {
    closed_ = true;
    return MakeBridgeErrorStatus("Failed to close Vortex file", summary_result.status());
  }
  auto summary = summary_result.ValueOrDie();
  closed_ = true;
  return api::ColumnGroupFile{
      .path = file_path_,
      .start_index = 0,
      .end_index = written_rows_,
      .properties = {{api::kPropertyFileSize, std::to_string(summary.file_size)},
                     {api::kPropertyFooterSize, std::to_string(summary.footer_size)}},
  };
}

}  // namespace milvus_storage::vortex
