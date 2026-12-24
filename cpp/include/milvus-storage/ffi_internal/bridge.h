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

#include <arrow/status.h>

#include "milvus-storage/ffi_c.h"
#include "milvus-storage/column_groups.h"

namespace milvus_storage {

// Forward declarations
namespace api {
class Manifest;
struct ColumnGroup;
struct DeltaLog;
struct LobFileInfo;
struct VoeGroup;
}  // namespace api

// Main functions for exporting/importing Manifest (includes column groups, delta logs, and stats)
// Export function allocates and returns the structure - caller must call loon_manifest_destroy to free
arrow::Status manifest_export(const std::shared_ptr<milvus_storage::api::Manifest>& manifest,
                              LoonManifest** out_cmanifest);

arrow::Status manifest_import(const LoonManifest* cmanifest,
                              std::shared_ptr<milvus_storage::api::Manifest>* out_manifest);

arrow::Status delta_log_properties_import(const LoonProperties* properties, api::DeltaLog& delta_log);

arrow::Status lob_file_import(const LoonLobFileInfo& in_file, api::LobFileInfo* out_file);

// Exported arrays and their properties are owned by the library.
arrow::Status lob_files_export(const std::vector<api::LobFileInfo>& lob_files, LoonLobFileInfo** out_files);
void lob_files_destroy(LoonLobFileInfo* files, size_t num_files);

arrow::Status voe_group_import(const LoonVoeGroup& in_group, api::VoeGroup* out_group);

// Get debug string representation of manifest
std::string manifest_debug_string(const LoonManifest* cmanifest);

// Helper functions for column groups only (for backward compatibility)
// Export function allocates and returns the structure - caller must call `loon_column_groups_destroy` to free
arrow::Status column_groups_export(const milvus_storage::api::ColumnGroups& cgs, LoonColumnGroups** out_ccgs);

arrow::Status column_groups_import(const LoonColumnGroups* ccgs, milvus_storage::api::ColumnGroups* out_cgs);

// Get debug string representation of column groups
std::string column_groups_debug_string(const LoonColumnGroups* ccgs);

}  // namespace milvus_storage
