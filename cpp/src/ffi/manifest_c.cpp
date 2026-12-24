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
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>

#include <boost/iostreams/device/array.hpp>
#include <boost/iostreams/stream.hpp>

#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/ffi_internal/bridge.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/transaction/transaction.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/common/extend_status.h"

// Forward declaration
extern void destroy_column_groups_contents(LoonColumnGroups* cgroups);

using namespace milvus_storage::api;
using namespace milvus_storage::api::transaction;

LoonFFIResult loon_manifest_serialize(const LoonManifest* manifest, uint8_t** out_data, size_t* out_size) {
  if (out_data) {
    *out_data = nullptr;
  }
  if (out_size) {
    *out_size = 0;
  }
  if (!manifest || !out_data || !out_size) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: manifest, out_data, and out_size must not be null");
  }
  try {
    std::shared_ptr<Manifest> cpp_manifest;
    const auto import_status = milvus_storage::manifest_import(manifest, &cpp_manifest);
    RETURN_ARROW_ERROR_IF(import_status, LOON_LOGICAL_ERROR, import_status.ToString());
    const auto summary_status = cpp_manifest->ComputeSummary().status();
    RETURN_ARROW_ERROR_IF(summary_status, LOON_ARROW_ERROR, summary_status.ToString());

    // Expose the written range without str()'s copy or C++20 stringbuf::view(),
    // which is unavailable in some supported standard libraries (e.g. GCC 10).
    struct OutputBuffer : std::stringbuf {
      using std::stringbuf::pbase;
      using std::stringbuf::pptr;
    } output;
    std::ostream stream(&output);
    const auto status = cpp_manifest->serialize(stream);
    RETURN_ARROW_ERROR_IF(status, LOON_ARROW_ERROR, status.ToString());
    const auto size = static_cast<size_t>(output.pptr() - output.pbase());
    auto* buffer = new uint8_t[size];
    std::memcpy(buffer, output.pbase(), size);
    *out_data = buffer;
    *out_size = size;
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

LoonFFIResult loon_manifest_deserialize(const uint8_t* data, const size_t size, LoonManifest** out_manifest) {
  if (out_manifest) {
    *out_manifest = nullptr;
  }
  if (!data || size == 0 || !out_manifest) {
    RETURN_ERROR(LOON_INVALID_ARGS,
                 "Invalid arguments: data and out_manifest must not be null and size must be nonzero");
  }
  try {
    // Borrow the input bytes while supporting the codec's format probe and seekg(0).
    boost::iostreams::stream<boost::iostreams::array_source> stream(reinterpret_cast<const char*>(data), size);
    auto manifest = std::make_shared<Manifest>();
    const auto status = manifest->deserialize(stream);
    RETURN_ARROW_ERROR_IF(status, LOON_ARROW_ERROR, status.ToString());
    const auto summary_status = manifest->ComputeSummary().status();
    RETURN_ARROW_ERROR_IF(summary_status, LOON_ARROW_ERROR, summary_status.ToString());

    // Backup/restore must fail if the FFI representation would lose metadata.
    for (const auto& delta : manifest->deltaLogs()) {
      if (delta.type != DeltaLogType::PRIMARY_KEY || delta.num_entries < 0 ||
          delta.num_entries > std::numeric_limits<uint32_t>::max()) {
        RETURN_ERROR(LOON_NOT_SUPPORT, "Delta log cannot be represented by LoonManifest: ", delta.path);
      }
    }
    const auto export_status = milvus_storage::manifest_export(manifest, out_manifest);
    RETURN_ARROW_ERROR_IF(export_status, LOON_LOGICAL_ERROR, export_status.ToString());
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

void loon_manifest_free_buffer(uint8_t* data) { delete[] data; }

LoonFFIResult loon_transaction_open(const char* base_path,
                                    const ::LoonProperties* properties,
                                    int64_t read_version,
                                    const int64_t manifest_size,
                                    int32_t resolve_id,
                                    uint32_t retry_limit,
                                    LoonTransactionHandle* out_handle) {
  if (!base_path || !properties) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: base_path, properties must not be null");
  }
  try {
    std::shared_ptr<const milvus_storage::api::Properties> properties_map;
    auto opt = ConvertFFIProperties(properties_map, properties);
    if (opt != std::nullopt) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, "Failed to parse properties [", opt->c_str(), "]");
    }

    // Select resolver based on resolve_id
    const Resolver* resolver = nullptr;
    switch (resolve_id) {
      case LOON_TRANSACTION_RESOLVE_OVERWRITE:
        resolver = &OverwriteResolver;
        break;
      case LOON_TRANSACTION_RESOLVE_FAIL:
      default:
        resolver = &FailResolver;
        break;
    }

    // Open transaction
    auto fs_result = milvus_storage::FilesystemCache::getInstance().get(properties_map, base_path);
    RETURN_ARROW_ERROR_IF(fs_result.status(), LOON_ARROW_ERROR, fs_result.status().ToString());
    auto transaction_result =
        Transaction::Open(fs_result.ValueOrDie(), base_path, read_version, manifest_size, *resolver, retry_limit);
    RETURN_ARROW_ERROR_IF(transaction_result.status(), LOON_ARROW_ERROR, transaction_result.status().ToString());
    auto transaction = std::move(transaction_result.ValueOrDie());

    auto raw_transaction = reinterpret_cast<LoonTransactionHandle>(transaction.release());
    assert(raw_transaction);
    *out_handle = raw_transaction;

    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_commit(LoonTransactionHandle handle,
                                      int64_t* out_committed_version,
                                      int64_t* out_manifest_size) {
  if (!handle || !out_committed_version) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and out_committed_version must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    // Commit
    auto commit_result = cpp_transaction->Commit(out_manifest_size);
    RETURN_ARROW_ERROR_IF(commit_result.status(), LOON_LOGICAL_ERROR, commit_result.status().ToString());

    *out_committed_version = commit_result.ValueOrDie();
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

void loon_transaction_destroy(LoonTransactionHandle handle) {
  if (handle) {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    delete cpp_transaction;
  }
}

LoonFFIResult loon_transaction_get_manifest(LoonTransactionHandle handle, LoonManifest** out_manifest) {
  if (!handle || !out_manifest) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and out_manifest must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    auto manifest_result = cpp_transaction->GetManifest();
    RETURN_ARROW_ERROR_IF(manifest_result.status(), LOON_ARROW_ERROR, manifest_result.status().ToString());
    auto manifest = manifest_result.ValueOrDie();
    // Export manifest to LoonManifest structure
    auto st = milvus_storage::manifest_export(manifest, out_manifest);
    RETURN_ARROW_ERROR_IF(st, LOON_LOGICAL_ERROR, st.ToString());

    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_get_manifest_summary(LoonTransactionHandle handle, LoonManifestSummary* out_summary) {
  if (!handle || !out_summary) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Transaction handle and summary output are required");
  }
  try {
    const auto manifest = reinterpret_cast<Transaction*>(handle)->GetManifest();
    RETURN_ARROW_ERROR_IF(manifest.status(), LOON_LOGICAL_ERROR, manifest.status().ToString());
    const auto& summary = (*manifest)->summary();
    *out_summary = {summary.file_size, summary.memory_size, summary.file_size_missing_mask,
                    summary.memory_size_missing_mask};
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

LoonFFIResult loon_transaction_get_read_version(LoonTransactionHandle handle, int64_t* out_read_version) {
  if (!handle || !out_read_version) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and out_read_version must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    if (!cpp_transaction) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: transaction handle must not be null");
    }
    *out_read_version = cpp_transaction->GetReadVersion();

    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_drop_column(LoonTransactionHandle handle, const char* column_name) {
  if (!handle || !column_name) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and column_name must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    cpp_transaction->DropColumn(column_name);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_add_column_group(LoonTransactionHandle handle, const LoonColumnGroup* column_group) {
  if (!handle || !column_group) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and column_group must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);

    // Import LoonColumnGroup to ColumnGroup
    // Create a temporary LoonColumnGroups with one element
    LoonColumnGroups temp_ccgs;
    temp_ccgs.column_group_array = const_cast<LoonColumnGroup*>(column_group);
    temp_ccgs.num_of_column_groups = 1;

    ColumnGroups cgs;
    auto import_st = milvus_storage::column_groups_import(&temp_ccgs, &cgs);
    RETURN_ARROW_ERROR_IF(import_st, LOON_LOGICAL_ERROR, import_st.ToString());

    if (cgs.empty()) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Failed to import column group");
    }

    cpp_transaction->AddColumnGroup(cgs[0]);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_update_file_properties(LoonTransactionHandle handle,
                                                      const LoonColumnGroup* column_group) {
  if (!handle || !column_group || !column_group->format || !*column_group->format || !column_group->num_of_columns ||
      !column_group->columns || (column_group->num_of_files && !column_group->files)) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid column group for file property update");
  }
  try {
    ColumnGroup group;
    group.format = column_group->format;
    for (size_t i = 0; i < column_group->num_of_columns; ++i) {
      const auto* name = column_group->columns[i];
      if (!name || !*name) {
        RETURN_ERROR(LOON_INVALID_ARGS, "Missing column name");
      }
      group.columns.emplace_back(name);
    }
    for (size_t i = 0; i < column_group->num_of_files; ++i) {
      const auto& input = column_group->files[i];
      if (!input.path || !*input.path || (input.num_properties && (!input.property_keys || !input.property_values))) {
        RETURN_ERROR(LOON_INVALID_ARGS, "Invalid file or property arrays");
      }
      ColumnGroupFile file{input.path, input.start_index, input.end_index, {}};
      for (size_t j = 0; j < input.num_properties; ++j) {
        const auto* key = input.property_keys[j];
        const auto* value = input.property_values[j];
        if (!key || !*key || !value || !file.properties.emplace(key, value).second) {
          RETURN_ERROR(LOON_INVALID_ARGS, "Missing or duplicate file property");
        }
      }
      group.files.push_back(std::move(file));
    }
    reinterpret_cast<Transaction*>(handle)->UpdateFileProperties(std::move(group));
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_append_files(LoonTransactionHandle handle, const LoonColumnGroups* column_groups) {
  if (!handle) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);

    // Import LoonColumnGroups to ColumnGroups
    ColumnGroups cgs;
    auto import_st = milvus_storage::column_groups_import(column_groups, &cgs);
    RETURN_ARROW_ERROR_IF(import_st, LOON_LOGICAL_ERROR, import_st.ToString());

    cpp_transaction->AppendFiles(cgs);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_add_delta_log(LoonTransactionHandle handle,
                                             const char* path,
                                             int64_t num_entries,
                                             int64_t file_size,
                                             int64_t memory_size,
                                             const LoonProperties* properties) {
  if (!handle || !path) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and path must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);

    DeltaLog delta_log(path, DeltaLogType::PRIMARY_KEY, num_entries, file_size, memory_size);
    const auto size_status = delta_log.ValidateSizes();
    RETURN_ARROW_ERROR_IF(size_status, LOON_INVALID_ARGS, size_status.ToString());
    const auto import_status = milvus_storage::delta_log_properties_import(properties, delta_log);
    RETURN_ARROW_ERROR_IF(import_status, LOON_INVALID_ARGS, import_status.ToString());

    cpp_transaction->AddDeltaLog(delta_log);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_update_stat(LoonTransactionHandle handle,
                                           const char* key,
                                           const char* const* files,
                                           size_t files_len,
                                           int64_t file_size,
                                           int64_t memory_size,
                                           const char* const* metadata_keys,
                                           const char* const* metadata_values,
                                           size_t metadata_len) {
  if (!handle || !key || !files) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, key, and files must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);

    Statistics stat({}, file_size, memory_size);
    const auto size_status = stat.ValidateSizes(key);
    RETURN_ARROW_ERROR_IF(size_status, LOON_INVALID_ARGS, size_status.ToString());
    stat.paths.reserve(files_len);
    for (size_t i = 0; i < files_len; ++i) {
      if (files[i]) {
        stat.paths.emplace_back(files[i]);
      }
    }
    if (metadata_keys && metadata_values) {
      for (size_t i = 0; i < metadata_len; ++i) {
        if (metadata_keys[i] && metadata_values[i]) {
          stat.metadata[metadata_keys[i]] = metadata_values[i];
        }
      }
    }

    cpp_transaction->UpdateStat(key, stat);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_add_index_info(LoonTransactionHandle handle, const LoonIndexInfo* index_info) {
  if (!handle || !index_info || !index_info->column_name || !index_info->index_type || !index_info->path) {
    RETURN_ERROR(LOON_INVALID_ARGS,
                 "Invalid arguments: handle, index_info, column_name, index_type, and path must not be null");
  }
  if (index_info->num_properties > 0 && (!index_info->property_keys || !index_info->property_values)) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: index properties must not be null");
  }
  try {
    Index index;
    index.column_name = index_info->column_name;
    if (index_info->index_name) {
      index.index_name = index_info->index_name;
    }
    index.index_type = index_info->index_type;
    index.path = index_info->path;
    index.field_id = index_info->field_id;
    index.index_id = index_info->index_id;
    index.build_id = index_info->build_id;
    index.index_version = index_info->index_version;
    index.num_rows = index_info->num_rows;
    index.serialized_size = index_info->serialized_size;
    index.mem_size = index_info->mem_size;
    index.current_index_version = index_info->current_index_version;
    index.current_scalar_index_version = index_info->current_scalar_index_version;
    index.index_store_path_version = index_info->index_store_path_version;
    if (index_info->num_index_file_keys > 0 && !index_info->index_file_keys) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: index file keys must not be null");
    }
    index.index_file_keys.reserve(index_info->num_index_file_keys);
    for (uint32_t i = 0; i < index_info->num_index_file_keys; ++i) {
      if (!index_info->index_file_keys[i]) {
        RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: index file key must not be null");
      }
      index.index_file_keys.emplace_back(index_info->index_file_keys[i]);
    }
    for (uint32_t i = 0; i < index_info->num_properties; ++i) {
      if (!index_info->property_keys[i] || !index_info->property_values[i]) {
        RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: index property key and value must not be null");
      }
      index.properties[index_info->property_keys[i]] = index_info->property_values[i];
    }

    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    cpp_transaction->AddIndexInfo(index);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_drop_index(LoonTransactionHandle handle, int64_t index_id) {
  if (!handle || index_id == 0) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and index_id must be non-zero");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    cpp_transaction->DropIndex(index_id);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_transaction_drop_voe_field(LoonTransactionHandle handle, int64_t field_id) {
  if (!handle) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Missing transaction handle");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    cpp_transaction->DropVoeField(field_id);
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

LoonFFIResult loon_transaction_add_voe_group(LoonTransactionHandle handle, LoonVoeGroup group) {
  if (!handle) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Missing transaction handle");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);
    VoeGroup cpp_group;
    const auto import_status = milvus_storage::voe_group_import(group, &cpp_group);
    RETURN_ARROW_ERROR_IF(import_status, LOON_INVALID_ARGS, import_status.ToString());
    cpp_transaction->AddVoeGroup(std::move(cpp_group));
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

LoonFFIResult loon_transaction_add_lob_file(LoonTransactionHandle handle, const LoonLobFileInfo* lob_file) {
  if (!handle || !lob_file) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and lob_file must not be null");
  }
  try {
    auto* cpp_transaction = reinterpret_cast<Transaction*>(handle);

    LobFileInfo cpp_lob_file;
    const auto import_status = milvus_storage::lob_file_import(*lob_file, &cpp_lob_file);
    RETURN_ARROW_ERROR_IF(import_status, LOON_INVALID_ARGS, import_status.ToString());

    cpp_transaction->AddLobFile(cpp_lob_file);
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

static void destroy_manifest_properties(const LoonProperties& properties) {
  for (size_t i = 0; i < properties.count; ++i) {
    delete[] properties.properties[i].key;
    delete[] properties.properties[i].value;
  }
  delete[] properties.properties;
}

void loon_manifest_destroy(LoonManifest* cmanifest) {
  if (!cmanifest) {
    return;
  }

  // Destroy column groups (embedded structure, not a pointer)
  destroy_column_groups_contents(&cmanifest->column_groups);

  // Destroy delta logs
  if (cmanifest->delta_logs.delta_log_paths) {
    for (uint32_t i = 0; i < cmanifest->delta_logs.num_delta_logs; i++) {
      delete[] const_cast<char*>(cmanifest->delta_logs.delta_log_paths[i]);
    }
    delete[] cmanifest->delta_logs.delta_log_paths;
    cmanifest->delta_logs.delta_log_paths = nullptr;
  }
  if (cmanifest->delta_logs.delta_log_num_entries) {
    delete[] cmanifest->delta_logs.delta_log_num_entries;
    cmanifest->delta_logs.delta_log_num_entries = nullptr;
  }
  delete[] cmanifest->delta_logs.file_sizes;
  delete[] cmanifest->delta_logs.memory_sizes;
  if (cmanifest->delta_logs.properties) {
    for (uint32_t i = 0; i < cmanifest->delta_logs.num_delta_logs; ++i) {
      destroy_manifest_properties(cmanifest->delta_logs.properties[i]);
    }
    delete[] cmanifest->delta_logs.properties;
  }
  cmanifest->delta_logs.num_delta_logs = 0;

  // Destroy stats
  delete[] cmanifest->stats.file_sizes;
  delete[] cmanifest->stats.memory_sizes;
  if (cmanifest->stats.stat_keys) {
    for (uint32_t i = 0; i < cmanifest->stats.num_stats; i++) {
      delete[] const_cast<char*>(cmanifest->stats.stat_keys[i]);
    }
    delete[] cmanifest->stats.stat_keys;
    cmanifest->stats.stat_keys = nullptr;
  }
  if (cmanifest->stats.stat_files) {
    for (uint32_t i = 0; i < cmanifest->stats.num_stats; i++) {
      if (cmanifest->stats.stat_files[i]) {
        for (uint32_t j = 0; j < cmanifest->stats.stat_file_counts[i]; j++) {
          delete[] const_cast<char*>(cmanifest->stats.stat_files[i][j]);
        }
        delete[] cmanifest->stats.stat_files[i];
      }
    }
    delete[] cmanifest->stats.stat_files;
    cmanifest->stats.stat_files = nullptr;
  }
  if (cmanifest->stats.stat_file_counts) {
    delete[] cmanifest->stats.stat_file_counts;
    cmanifest->stats.stat_file_counts = nullptr;
  }
  // Destroy stats metadata
  if (cmanifest->stats.stat_metadata_keys) {
    for (uint32_t i = 0; i < cmanifest->stats.num_stats; i++) {
      if (cmanifest->stats.stat_metadata_keys[i]) {
        for (uint32_t j = 0; j < cmanifest->stats.stat_metadata_counts[i]; j++) {
          delete[] const_cast<char*>(cmanifest->stats.stat_metadata_keys[i][j]);
        }
        delete[] cmanifest->stats.stat_metadata_keys[i];
      }
    }
    delete[] cmanifest->stats.stat_metadata_keys;
    cmanifest->stats.stat_metadata_keys = nullptr;
  }
  if (cmanifest->stats.stat_metadata_values) {
    for (uint32_t i = 0; i < cmanifest->stats.num_stats; i++) {
      if (cmanifest->stats.stat_metadata_values[i]) {
        for (uint32_t j = 0; j < cmanifest->stats.stat_metadata_counts[i]; j++) {
          delete[] const_cast<char*>(cmanifest->stats.stat_metadata_values[i][j]);
        }
        delete[] cmanifest->stats.stat_metadata_values[i];
      }
    }
    delete[] cmanifest->stats.stat_metadata_values;
    cmanifest->stats.stat_metadata_values = nullptr;
  }
  if (cmanifest->stats.stat_metadata_counts) {
    delete[] cmanifest->stats.stat_metadata_counts;
    cmanifest->stats.stat_metadata_counts = nullptr;
  }
  cmanifest->stats.num_stats = 0;

  // Destroy LOB files
  milvus_storage::lob_files_destroy(cmanifest->lob_files.files, cmanifest->lob_files.num_files);

  // Destroy VOE groups
  for (size_t i = 0; i < cmanifest->num_voe_groups; ++i) {
    const auto& group = cmanifest->voe_groups[i];
    delete[] group.fields;
    for (size_t j = 0; j < group.num_files; ++j) {
      delete[] group.files[j];
    }
    delete[] group.files;
    destroy_manifest_properties(group.properties);
  }
  delete[] cmanifest->voe_groups;

  // Destroy indexes
  if (cmanifest->indexes.indexes) {
    for (uint32_t i = 0; i < cmanifest->indexes.num_indexes; ++i) {
      auto& index = cmanifest->indexes.indexes[i];
      delete[] const_cast<char*>(index.column_name);
      delete[] const_cast<char*>(index.index_name);
      delete[] const_cast<char*>(index.index_type);
      delete[] const_cast<char*>(index.path);
      if (index.index_file_keys) {
        for (uint32_t j = 0; j < index.num_index_file_keys; ++j) {
          delete[] const_cast<char*>(index.index_file_keys[j]);
        }
        delete[] index.index_file_keys;
      }
      if (index.property_keys) {
        for (uint32_t j = 0; j < index.num_properties; ++j) {
          delete[] const_cast<char*>(index.property_keys[j]);
        }
        delete[] index.property_keys;
      }
      if (index.property_values) {
        for (uint32_t j = 0; j < index.num_properties; ++j) {
          delete[] const_cast<char*>(index.property_values[j]);
        }
        delete[] index.property_values;
      }
    }
    delete[] cmanifest->indexes.indexes;
    cmanifest->indexes.indexes = nullptr;
  }
  cmanifest->indexes.num_indexes = 0;

  // Free the structure itself
  delete cmanifest;
}

char* loon_manifest_debug_string(const LoonManifest* manifest) {
  std::string result = milvus_storage::manifest_debug_string(manifest);
  return strdup(result.c_str());
}

#ifdef BUILD_GTEST
void loon_reset_context(void) {
  milvus_storage::api::Manifest::CleanCache();
  milvus_storage::FilesystemCache::getInstance().clean();
}
#endif
