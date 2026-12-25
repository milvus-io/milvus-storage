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

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LOON_FFI_EXTERNAL_TABLE_C
#define LOON_FFI_EXTERNAL_TABLE_C

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "milvus-storage/ffi_c.h"

typedef struct LoonExploreResult {
  uint64_t num_of_files;
  char* column_groups_file_path;
  int64_t snapshot_id;
  bool has_snapshot_id;
} LoonExploreResult;

/**
 * @brief Build optional Parquet footer bundles for a persistent segment.
 *
 * On success, `*out_cgs` receives a standalone copy of the column groups that
 * the caller releases with `loon_column_groups_destroy`.
 */
FFI_EXPORT LoonFFIResult loon_exttable_build_footer_bundle(const char* base_path,
                                                           const LoonColumnGroups* in_cgs,
                                                           const LoonProperties* properties,
                                                           LoonColumnGroups** out_cgs);

/**
 * @brief Explore external files and commit the resulting manifest
 *
 * @param columns Array of column names
 * @param col_lens Number of column names
 * @param format External file or table format
 * @param base_dir Fresh manifest output directory, separate from explore_dir.
 *        Use a new directory for every attempt, including retries. Reusing a
 *        directory with a manifest can retain earlier files even though the
 *        file count and snapshot ID describe only the current scan.
 * @param explore_dir Source directory or table metadata location
 * @param properties Filesystem and snapshot selection properties
 * @param out_result Caller-provided, zero-initialized result. On success, free
 *        column_groups_file_path once with `loon_free_cstr`. Check has_snapshot_id
 *        before using snapshot_id because zero is a valid Delta version.
 * @return LoonFFIResult. On error, a non-null out_result is cleared, even if
 *         path allocation fails after the manifest is committed.
 */
FFI_EXPORT LoonFFIResult loon_exttable_explore(const char** columns,
                                               size_t col_lens,
                                               const char* format,
                                               const char* base_dir,
                                               const char* explore_dir,
                                               const LoonProperties* properties,
                                               LoonExploreResult* out_result);

/**
 * @brief Get file info
 *
 * @param format The file format type (currently only "parquet" is supported)
 * @param file_path file path
 * @param properties Configuration properties for filesystem access (e.g., S3 credentials, Azure config)
 * @param out_num_of_rows output number of rows
 * @return LoonFFIResult
 */
FFI_EXPORT LoonFFIResult loon_exttable_get_file_info(const char* format,
                                                     const char* file_path,
                                                     const LoonProperties* properties,
                                                     uint64_t* out_num_of_rows);

/**
 * @brief Read manifest from file
 *
 * @param manifest_file_path manifest file path
 * @param properties Configuration properties for filesystem access (e.g., S3 credentials, Azure config)
 * @param out_manifest output manifest (includes column groups, delta logs, and stats)
 * @return LoonFFIResult
 */
FFI_EXPORT LoonFFIResult loon_exttable_read_manifest(const char* manifest_file_path,
                                                     const LoonProperties* properties,
                                                     LoonManifest** out_manifest);

#endif  // LOON_FFI_EXTERNAL_TABLE_C

#ifdef __cplusplus
}
#endif
