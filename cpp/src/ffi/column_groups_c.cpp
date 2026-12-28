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

#include "milvus-storage/ffi_c.h"

#include <cstring>

#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/ffi_internal/bridge.h"
#include "milvus-storage/manifest.h"

using namespace milvus_storage::api;

LoonFFIResult loon_column_groups_create(const char** columns,
                                        size_t col_lens,
                                        char* format,
                                        char** paths,
                                        int64_t* start_indices,
                                        int64_t* end_indices,
                                        const LoonProperties* file_properties,
                                        size_t file_lens,
                                        LoonColumnGroups** out_column_groups) {
  if (out_column_groups) {
    *out_column_groups = nullptr;
  }
  if (!columns || !col_lens || !paths || !format || !file_lens || !out_column_groups || !start_indices ||
      !end_indices) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments");
  }

  try {
    // The external table will generate a `single` column group
    ColumnGroups cgs;
    std::shared_ptr<ColumnGroup> cg = std::make_shared<ColumnGroup>();
    cg->columns.reserve(col_lens);
    for (size_t col_idx = 0; col_idx < col_lens; col_idx++) {
      cg->columns.emplace_back(columns[col_idx]);
    }

    cg->files.reserve(file_lens);
    for (size_t file_idx = 0; file_idx < file_lens; file_idx++) {
      if (!paths[file_idx]) {
        RETURN_ERROR(LOON_INVALID_ARGS, "Path is null [index=" + std::to_string(file_idx) + "]");
      }

      cg->files.emplace_back(ColumnGroupFile{
          .path = paths[file_idx],
          .start_index = start_indices[file_idx],
          .end_index = end_indices[file_idx],
      });
      if (file_properties) {
        const auto& properties = file_properties[file_idx];
        if (properties.count > 0 && !properties.properties) {
          RETURN_ERROR(LOON_INVALID_ARGS, "File properties are null [index=", file_idx, "]");
        }
        for (size_t property_idx = 0; property_idx < properties.count; ++property_idx) {
          const auto& property = properties.properties[property_idx];
          if (!property.key || !property.value) {
            RETURN_ERROR(LOON_INVALID_ARGS, "File property key/value is null [file=", file_idx,
                         ", property=", property_idx, "]");
          }
          // File properties are opaque metadata; do not parse them as reader configuration.
          cg->files.back().properties[property.key] = property.value;
        }
      }
    }
    cg->format = format;
    cgs.push_back(cg);

    // Export to LoonColumnGroups structure
    auto st = milvus_storage::column_groups_export(cgs, out_column_groups);
    RETURN_ARROW_ERROR_IF(st, LOON_LOGICAL_ERROR, st.ToString());

    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

static void destroy_column_group_file(LoonColumnGroupFile* ccgf) {
  if (!ccgf) {
    return;
  }

  // Free path
  if (ccgf->path) {
    delete[] const_cast<char*>(ccgf->path);
    ccgf->path = nullptr;
  }

  // Free properties
  if (ccgf->property_keys) {
    for (uint32_t i = 0; i < ccgf->num_properties; i++) {
      delete[] const_cast<char*>(ccgf->property_keys[i]);
      delete[] const_cast<char*>(ccgf->property_values[i]);
    }
    delete[] ccgf->property_keys;
    delete[] ccgf->property_values;
    ccgf->property_keys = nullptr;
    ccgf->property_values = nullptr;
    ccgf->num_properties = 0;
  }
}

void destroy_column_group(LoonColumnGroup* ccg) {
  if (!ccg) {
    return;
  }

  if (ccg->footer_bundles) {
    for (uint32_t i = 0; i < ccg->num_of_footer_bundles; ++i) {
      delete[] const_cast<char*>(ccg->footer_bundles[i].path);
      delete[] const_cast<char*>(ccg->footer_bundles[i].min_path);
      delete[] const_cast<char*>(ccg->footer_bundles[i].max_path);
      delete[] const_cast<char*>(ccg->footer_bundles[i].format_version);
      delete[] const_cast<char*>(ccg->footer_bundles[i].encoding);
    }
    delete[] ccg->footer_bundles;
    ccg->footer_bundles = nullptr;
  }
  ccg->num_of_footer_bundles = 0;

  // Free column names
  if (ccg->columns) {
    for (uint32_t i = 0; i < ccg->num_of_columns; i++) {
      if (ccg->columns[i]) {
        delete[] const_cast<char*>(ccg->columns[i]);
      }
    }
    delete[] ccg->columns;
    ccg->columns = nullptr;
    ccg->num_of_columns = 0;
  }

  // Free format
  if (ccg->format) {
    delete[] const_cast<char*>(ccg->format);
    ccg->format = nullptr;
  }

  // Free files
  if (ccg->files) {
    for (uint32_t i = 0; i < ccg->num_of_files; i++) {
      destroy_column_group_file(&ccg->files[i]);
    }
    delete[] ccg->files;
    ccg->files = nullptr;
    ccg->num_of_files = 0;
  }
}

// Helper function to destroy embedded column groups (used by loon_manifest_destroy)
void destroy_column_groups_contents(LoonColumnGroups* cgroups) {
  if (!cgroups) {
    return;
  }

  // Destroy column groups
  if (cgroups->column_group_array) {
    for (uint32_t i = 0; i < cgroups->num_of_column_groups; i++) {
      destroy_column_group(&cgroups->column_group_array[i]);
    }
    delete[] cgroups->column_group_array;
    cgroups->column_group_array = nullptr;
    cgroups->num_of_column_groups = 0;
  }
}

void loon_column_groups_destroy(LoonColumnGroups* cgroups) {
  if (!cgroups) {
    return;
  }

  // Destroy contents
  destroy_column_groups_contents(cgroups);

  // Free the structure itself
  delete cgroups;
}

char* loon_column_groups_debug_string(const LoonColumnGroups* cgroups) {
  std::string result = milvus_storage::column_groups_debug_string(cgroups);
  return strdup(result.c_str());
}
