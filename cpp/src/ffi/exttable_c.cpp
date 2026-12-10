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
#include "milvus-storage/ffi_exttable_c.h"

#include <cstring>
#include <memory>
#include <optional>

#include "milvus-storage/common/layout.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/ffi_internal/bridge.h"
#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/format/footer_bundle.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/transaction/transaction.h"

using namespace milvus_storage::api;
using namespace milvus_storage::api::transaction;

LoonFFIResult loon_exttable_build_footer_bundle(const char* base_path,
                                                const LoonColumnGroups* in_cgs,
                                                const LoonProperties* properties,
                                                LoonColumnGroups** out_cgs) {
  if (out_cgs) {
    *out_cgs = nullptr;
  }
  if (!out_cgs || !base_path || !*base_path || !in_cgs || !properties) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Missing footer bundle build argument");
  }
  try {
    std::shared_ptr<const Properties> props;
    if (auto error = ConvertFFIProperties(props, properties)) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, error->c_str());
    }
    ColumnGroups groups;
    auto status = milvus_storage::column_groups_import(in_cgs, &groups);
    RETURN_ARROW_ERROR_IF(status, LOON_INVALID_ARGS, status.ToString());
    status = milvus_storage::FooterBundleBuilder::BuildForColumnGroups(base_path, groups, props);
    RETURN_ARROW_ERROR_IF(status, LOON_ARROW_ERROR, status.ToString());
    status = milvus_storage::column_groups_export(groups, out_cgs);
    RETURN_ARROW_ERROR_IF(status, LOON_LOGICAL_ERROR, status.ToString());
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

LoonFFIResult loon_exttable_explore(const char** columns,
                                    size_t col_lens,
                                    const char* format,
                                    const char* base_path,
                                    const char* explore_dir,
                                    const ::LoonProperties* properties,
                                    LoonExploreResult* out_result) {
  if (out_result) {
    *out_result = {};
  }
  if (!columns || !format || !base_path || !explore_dir || !properties || !out_result) {
    RETURN_ERROR(LOON_INVALID_ARGS,
                 "Invalid arguments, columns, format, base_path, explore_dir, properties, out_result must not be null");
  }

  if (col_lens == 0) {
    RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments, col_lens should GT 0");
  }

  try {
    std::shared_ptr<const milvus_storage::api::Properties> properties_map;
    std::string format_str(format);

    auto opt = milvus_storage::api::ConvertFFIProperties(properties_map, properties);
    if (opt != std::nullopt) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, "Failed to parse properties [", opt->c_str(), "]");
    }

    auto fmt_res = milvus_storage::Format::get(format_str);
    RETURN_ARROW_ERROR_IF(fmt_res.status(), LOON_INVALID_ARGS, fmt_res.status().ToString());

    auto explored = fmt_res.ValueOrDie()->explore(explore_dir, properties_map);
    RETURN_ARROW_ERROR_IF(explored.status(), LOON_ARROW_ERROR, explored.status().ToString());
    auto plan = std::move(explored).ValueOrDie();
    const auto count = plan.files.size();

    std::vector<std::string> columns_cpp;
    for (size_t i = 0; i < col_lens; i++) {
      columns_cpp.emplace_back(columns[i]);
    }

    // construct the column groups
    ColumnGroups cgs;
    cgs.push_back(std::make_shared<ColumnGroup>(
        ColumnGroup{.columns = columns_cpp, .format = format_str, .files = std::move(plan.files)}));

    // commit the column groups
    auto fs_result = milvus_storage::FilesystemCache::getInstance().get(properties_map);
    RETURN_ARROW_ERROR_IF(fs_result.status(), LOON_ARROW_ERROR, fs_result.status().ToString());
    auto transaction_result = Transaction::Open(fs_result.ValueOrDie(), base_path);
    RETURN_ARROW_ERROR_IF(transaction_result.status(), LOON_LOGICAL_ERROR, transaction_result.status().ToString());
    auto transaction = std::move(transaction_result.ValueOrDie());

    // Append column groups directly
    transaction->AppendFiles(cgs);

    auto commit_result = transaction->Commit();
    RETURN_ARROW_ERROR_IF(commit_result.status(), LOON_LOGICAL_ERROR, commit_result.status().ToString());

    auto committed_version = commit_result.ValueOrDie();

    auto path = milvus_storage::get_manifest_filepath(base_path, committed_version);
    auto* owned_path = strdup(path.c_str());
    if (!owned_path) {
      RETURN_ERROR(LOON_MEMORY_ERROR, "Cannot allocate Explore manifest path");
    }
    *out_result = LoonExploreResult{count, owned_path, plan.snapshot_id.value_or(0), plan.snapshot_id.has_value()};
    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_exttable_get_file_info(const char* format,
                                          const char* file_path,
                                          const ::LoonProperties* properties,
                                          uint64_t* out_num_of_rows) {
  if (!format || !file_path || !properties || !out_num_of_rows) {
    RETURN_ERROR(LOON_INVALID_ARGS,
                 "Invalid arguments: format, file_path, properties, and out_num_of_rows must not be null");
  }

  try {
    std::shared_ptr<const milvus_storage::api::Properties> properties_map;
    std::string format_str(format);

    auto opt = milvus_storage::api::ConvertFFIProperties(properties_map, properties);
    if (opt != std::nullopt) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, "Failed to parse properties [", opt->c_str(), "]");
    }

    auto fmt_res = milvus_storage::Format::get(format_str);
    RETURN_ARROW_ERROR_IF(fmt_res.status(), LOON_INVALID_ARGS, fmt_res.status().ToString());

    // Resolve filesystem and validate file existence before creating reader
    auto fs_res = milvus_storage::FilesystemCache::getInstance().get(properties_map, file_path);
    RETURN_ARROW_ERROR_IF(fs_res.status(), LOON_ARROW_ERROR, fs_res.status().ToString());
    auto fs = fs_res.ValueOrDie();

    auto uri_res = milvus_storage::StorageUri::Parse(file_path);
    RETURN_ARROW_ERROR_IF(uri_res.status(), LOON_ARROW_ERROR, "Failed to parse file_path URI '", file_path,
                          "': ", uri_res.status().ToString());
    std::string resolved_path = uri_res->scheme.empty() ? file_path : uri_res->key;

    auto file_info_res = fs->GetFileInfo(resolved_path);
    RETURN_ARROW_ERROR_IF(file_info_res.status(), LOON_ARROW_ERROR, file_info_res.status().ToString());
    auto file_info = file_info_res.ValueOrDie();

    if (file_info.type() == arrow::fs::FileType::NotFound) {
      RETURN_ERROR(LOON_FILE_NOT_FOUND, "File not found: ", file_path);
    }
    if (file_info.type() != arrow::fs::FileType::File) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Path is not a file: ", file_path);
    }

    // Create a ColumnGroupFile to pass to the reader factory
    ColumnGroupFile cg_file{std::string(file_path), 0, 0, {}};
    auto reader_res = fmt_res.ValueOrDie()->create_reader(nullptr, cg_file, properties_map, {}, nullptr);
    RETURN_ARROW_ERROR_IF(reader_res.status(), LOON_ARROW_ERROR, reader_res.status().ToString());

    auto rg_infos_res = reader_res.ValueOrDie()->get_chunk_metadatas();
    RETURN_ARROW_ERROR_IF(rg_infos_res.status(), LOON_ARROW_ERROR, rg_infos_res.status().ToString());
    auto& rg_infos = rg_infos_res.ValueOrDie();
    *out_num_of_rows = rg_infos.empty() ? 0 : rg_infos.back().end_offset;

    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

static arrow::Result<std::shared_ptr<milvus_storage::api::Manifest>> read_manifest(const char* path,
                                                                                   const ::LoonProperties* properties) {
  std::shared_ptr<const milvus_storage::api::Properties> properties_map;

  auto opt = milvus_storage::api::ConvertFFIProperties(properties_map, properties);
  if (opt != std::nullopt) {
    return arrow::Status::Invalid("Failed to parse properties [", opt->c_str(), "]");
  }

  ARROW_ASSIGN_OR_RAISE(auto fs, milvus_storage::FilesystemCache::getInstance().get(properties_map, path));
  return milvus_storage::api::Manifest::ReadFrom(fs, path);
}

LoonFFIResult loon_exttable_read_manifest(const char* manifest_file_path,
                                          const ::LoonProperties* properties,
                                          LoonManifest** out_manifest) {
  if (!manifest_file_path || !properties || !out_manifest) {
    RETURN_ERROR(LOON_INVALID_ARGS,
                 "Invalid arguments: manifest_file_path, properties, and out_manifest must not be null");
  }

  try {
    auto manifest_res = read_manifest(manifest_file_path, properties);
    RETURN_ARROW_ERROR_IF(manifest_res.status(), LOON_ARROW_ERROR, manifest_res.status().ToString());
    auto manifest = manifest_res.ValueOrDie();

    // Export full manifest including column groups, delta logs, and stats
    auto st = milvus_storage::manifest_export(manifest, out_manifest);
    RETURN_ARROW_ERROR_IF(st, LOON_LOGICAL_ERROR, st.ToString());

    RETURN_SUCCESS();
  } catch (std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}
