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

#ifndef LOON_FFI_C
#define LOON_FFI_C

#include "milvus-storage/ffi_async_context.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "arrow/c/abi.h"

// ==================== Result C Interface ====================

// --- Export error codes ---
FFI_EXPORT extern const int loon_errcode_success;
FFI_EXPORT extern const int loon_errcode_invalid_args;
FFI_EXPORT extern const int loon_errcode_memory;
FFI_EXPORT extern const int loon_errcode_arrow;
FFI_EXPORT extern const int loon_errcode_logical;
FFI_EXPORT extern const int loon_errcode_got_exception;
FFI_EXPORT extern const int loon_errcode_unreachable;
FFI_EXPORT extern const int loon_errcode_invalid_properties;
FFI_EXPORT extern const int loon_errcode_fault_inject;
FFI_EXPORT extern const int loon_errcode_not_support;
FFI_EXPORT extern const int loon_errcode_file_not_found;
FFI_EXPORT extern const int loon_errcode_permission_denied;

FFI_EXPORT extern const int loon_errcode_aws_no_such_upload;
FFI_EXPORT extern const int loon_errcode_aws_conflict;
FFI_EXPORT extern const int loon_errcode_aws_precondition_failed;
FFI_EXPORT extern const int loon_errcode_aws_not_found;
FFI_EXPORT extern const int loon_errcode_aws_access_denied;
FFI_EXPORT extern const int loon_errcode_aws_non_retryable;
FFI_EXPORT extern const int loon_errcode_transient_network;
FFI_EXPORT extern const int loon_errcode_transient_timeout;
FFI_EXPORT extern const int loon_errcode_transient_throttling;
FFI_EXPORT extern const int loon_errcode_transient_service;
FFI_EXPORT extern const int loon_errcode_txn_exhausted_retry;
FFI_EXPORT extern const int loon_errcode_txn_resolution_failed;

FFI_EXPORT extern const int loon_errcode_async_cancelled;
FFI_EXPORT extern const int loon_errcode_async_deadline;
FFI_EXPORT extern const int loon_errcode_async_overloaded;
FFI_EXPORT extern const int loon_errcode_async_busy;

// usage example(caller must free the message string):
//
// LoonFFIResult result = SomeFFIFunction(...);
// if (!loon_ffi_is_success(&result)) {
//    printf("Error: %s\n", loon_ffi_get_errmsg(&result));
//    ... // handle error, e.g. log result.message
//    loon_ffi_free_result(&result); // free the message string
// }
// check result is success
FFI_EXPORT int loon_ffi_is_success(LoonFFIResult* result);

// get the error message, return NULL if success
FFI_EXPORT const char* loon_ffi_get_errmsg(LoonFFIResult* result);

// free the message string inside LoonFFIResult
FFI_EXPORT void loon_ffi_free_result(LoonFFIResult* result);

FFI_EXPORT int loon_ffi_is_retryable_errcode(int err_code);

// ==================== End of Result C Interface ====================

// ==================== Properties C Interface ====================

// --- Export FS property keys ---
FFI_EXPORT extern const char* loon_properties_fs_address;
FFI_EXPORT extern const char* loon_properties_fs_bucket_name;
FFI_EXPORT extern const char* loon_properties_fs_access_key_id;
FFI_EXPORT extern const char* loon_properties_fs_access_key_value;
FFI_EXPORT extern const char* loon_properties_fs_root_path;
FFI_EXPORT extern const char* loon_properties_fs_storage_type;
FFI_EXPORT extern const char* loon_properties_fs_cloud_provider;
FFI_EXPORT extern const char* loon_properties_fs_iam_endpoint;
FFI_EXPORT extern const char* loon_properties_fs_log_level;
FFI_EXPORT extern const char* loon_properties_fs_region;
FFI_EXPORT extern const char* loon_properties_fs_use_ssl;
FFI_EXPORT extern const char* loon_properties_fs_ssl_ca_cert;
FFI_EXPORT extern const char* loon_properties_fs_use_iam;
FFI_EXPORT extern const char* loon_properties_fs_use_virtual_host;
FFI_EXPORT extern const char* loon_properties_fs_request_timeout_ms;
FFI_EXPORT extern const char* loon_properties_fs_cred_request_timeout_ms;
FFI_EXPORT extern const char* loon_properties_fs_cred_request_retry_count;
FFI_EXPORT extern const char* loon_properties_fs_gcp_native_without_auth;
FFI_EXPORT extern const char* loon_properties_fs_gcp_credential_json;
FFI_EXPORT extern const char* loon_properties_fs_use_custom_part_upload;
FFI_EXPORT extern const char* loon_properties_fs_max_connections;
FFI_EXPORT extern const char* loon_properties_fs_multi_part_upload_size;
FFI_EXPORT extern const char* loon_properties_fs_role_arn;
FFI_EXPORT extern const char* loon_properties_fs_session_name;
FFI_EXPORT extern const char* loon_properties_fs_external_id;
FFI_EXPORT extern const char* loon_properties_fs_load_frequency;
FFI_EXPORT extern const char* loon_properties_fs_tls_min_version;
FFI_EXPORT extern const char* loon_properties_fs_background_writes;
FFI_EXPORT extern const char* loon_properties_fs_use_crc32c_checksum;
FFI_EXPORT extern const char* loon_properties_fs_s3_use_crt;
FFI_EXPORT extern const char* loon_properties_fs_azure_force_flat_namespace;
FFI_EXPORT extern const char* loon_properties_fs_lance_io_parallelism;
FFI_EXPORT extern const char* loon_properties_fs_iops_initial_rate;
FFI_EXPORT extern const char* loon_properties_fs_iops_max_rate;

// --- Export Writer property keys ---
FFI_EXPORT extern const char* loon_properties_writer_policy;
FFI_EXPORT extern const char* loon_properties_writer_parquet_backend;
FFI_EXPORT extern const char* loon_properties_writer_format;
FFI_EXPORT extern const char* loon_properties_writer_schema_base_patterns;
FFI_EXPORT extern const char* loon_properties_writer_schema_base_formats;
FFI_EXPORT extern const char* loon_properties_writer_size_base_macs;
FFI_EXPORT extern const char* loon_properties_writer_size_base_mcig;
FFI_EXPORT extern const char* loon_properties_writer_buffer_size;
FFI_EXPORT extern const char* loon_properties_writer_file_rolling_size;
FFI_EXPORT extern const char* loon_properties_writer_compression;
FFI_EXPORT extern const char* loon_properties_writer_compression_level;
FFI_EXPORT extern const char* loon_properties_writer_enable_dictionary;
FFI_EXPORT extern const char* loon_properties_writer_enc_enable;
FFI_EXPORT extern const char* loon_properties_writer_enc_key;
FFI_EXPORT extern const char* loon_properties_writer_enc_meta;
FFI_EXPORT extern const char* loon_properties_writer_enc_algorithm;
FFI_EXPORT extern const char* loon_properties_writer_vortex_enable_statistics;

// --- Export Reader property keys ---
FFI_EXPORT extern const char* loon_properties_reader_record_batch_max_rows;
FFI_EXPORT extern const char* loon_properties_reader_record_batch_max_size;
FFI_EXPORT extern const char* loon_properties_reader_logical_chunk_rows;
FFI_EXPORT extern const char* loon_properties_segment_footer_bundle_enable;
FFI_EXPORT extern const char* loon_properties_reader_footer_bundle_enable;
FFI_EXPORT extern const char* loon_properties_reader_metadata_cache_enable;
FFI_EXPORT extern const char* loon_properties_reader_parquet_backend;
FFI_EXPORT extern const char* loon_properties_reader_parquet_prebuffer_hole_size_limit;
FFI_EXPORT extern const char* loon_properties_reader_parquet_prebuffer_range_size_limit;
FFI_EXPORT extern const char* loon_properties_reader_parquet_prebuffer_lazy;
FFI_EXPORT extern const char* loon_properties_reader_vortex_split_row_indices;
FFI_EXPORT extern const char* loon_properties_reader_async_task_split_strategy;
FFI_EXPORT extern const char* loon_properties_reader_exttable_snapshot_id;

// --- Export Paimon property keys ---
FFI_EXPORT extern const char* loon_properties_paimon_scan_mode;

// --- Export Transaction property keys ---
FFI_EXPORT extern const char* loon_properties_transaction_commit_num_retries;

/// C struct for a single property key-value pair
typedef struct LoonProperty {
  char* key;    ///< Property key (caller owns memory)
  char* value;  ///< Property value (caller owns memory)
} LoonProperty;

/// C struct for read properties (array of key-value pairs)
typedef struct LoonProperties {
  LoonProperty* properties;
  size_t count;
} LoonProperties;

/**
 * @brief Creates read properties from key-value arrays
 *
 * @param keys Array of property keys
 * @param values Array of property values
 * @param count Number of key-value pairs
 * @param properties Output parameter for created properties (caller must free)
 */
FFI_EXPORT LoonFFIResult loon_properties_create(const char* const* keys,
                                                const char* const* values,
                                                size_t count,
                                                LoonProperties* properties);

/**
 * @brief Gets a property value by key
 *
 * @param properties Properties to search
 * @param key Property key to find
 * @return Property value if found, NULL otherwise (do not free)
 */
FFI_EXPORT const char* loon_properties_get(const LoonProperties* properties, const char* key);

/**
 * @brief Frees memory allocated for Properties
 *
 * @param properties Properties to free
 */
FFI_EXPORT void loon_properties_free(LoonProperties* properties);

// ==================== End of Properties C Interface ====================

// ==================== ColumnGroups C Interface ====================
typedef struct LoonColumnGroupFile {
  const char* path;
  int64_t start_index;
  int64_t end_index;

  // Extensible key-value properties
  const char** property_keys;
  const char** property_values;
  uint32_t num_properties;
} LoonColumnGroupFile;

typedef struct LoonFooterBundleInfo {
  const char* path;
  int64_t file_size;
  const char* min_path;
  const char* max_path;
  const char* format_version;
  const char* encoding;
} LoonFooterBundleInfo;

typedef struct LoonColumnGroup {
  const char** columns;
  uint32_t num_of_columns;
  const char* format;

  LoonColumnGroupFile* files;
  uint32_t num_of_files;
  LoonFooterBundleInfo* footer_bundles;
  uint32_t num_of_footer_bundles;
} LoonColumnGroup;

typedef struct LoonColumnGroups {
  LoonColumnGroup* column_group_array;
  uint32_t num_of_column_groups;
} LoonColumnGroups;

/**
 * @brief C structure representing delta logs
 */
typedef struct LoonDeltaLogs {
  const char** delta_log_paths;
  uint32_t* delta_log_num_entries;
  uint32_t num_delta_logs;
  int64_t* file_sizes;               ///< File bytes per log, 0 if unknown
  int64_t* memory_sizes;             ///< Uncompressed bytes per log, 0 if unknown
  const LoonProperties* properties;  ///< Optional array with one entry per log, owned by the manifest on output
} LoonDeltaLogs;

/**
 * @brief C structure representing stats
 */
typedef struct LoonStatsLog {
  const char** stat_keys;              // Array of stat key strings
  const char*** stat_files;            // Array of file path arrays per stat
  uint32_t* stat_file_counts;          // Count of files per stat
  const char*** stat_metadata_keys;    // Array of metadata key arrays per stat
  const char*** stat_metadata_values;  // Array of metadata value arrays per stat
  uint32_t* stat_metadata_counts;      // Count of metadata entries per stat
  uint32_t num_stats;
  int64_t* file_sizes;    ///< Total file bytes per stat key, 0 if unknown
  int64_t* memory_sizes;  ///< Total uncompressed bytes per stat key, 0 if unknown
} LoonStatsLog;

/**
 * @brief C structure representing a single LOB file info
 * Used for TEXT column compaction strategy decision (hole ratio calculation)
 */
typedef struct LoonLobFileInfo {
  const char* path;         ///< Relative path to the LOB file
  int64_t field_id;         ///< Field ID this LOB file belongs to
  int64_t total_rows;       ///< Total number of rows in the LOB file
  int64_t valid_rows;       ///< Number of valid (non-deleted) rows
  int64_t file_size_bytes;  ///< Size of the LOB file in bytes
  int64_t total_bytes;      ///< Cumulative Arrow buffer bytes before encoding, or 0 if unavailable

  // Optional key-value metadata
  const char** property_keys;
  const char** property_values;
  uint32_t num_properties;
} LoonLobFileInfo;

/**
 * @brief C structure representing LOB files in manifest
 */
typedef struct LoonLobFiles {
  LoonLobFileInfo* files;  ///< Array of LOB file info
  uint32_t num_files;      ///< Number of LOB files
} LoonLobFiles;

/**
 * @brief Metadata for one completed index artifact.
 *
 * Fields through index_file_keys are the typed metadata required to load an
 * artifact. property_keys/property_values are reserved for index-specific
 * parameters such as metric_type and Knowhere options.
 */
typedef struct LoonIndexInfo {
  // A dropped index is represented by removing its Index entry from the
  // manifest. Build-task state is intentionally not persisted here: this
  // structure describes only a completed artifact that QueryNode can load.
  const char* column_name;  ///< User-visible schema field name, not the physical data column name
  const char* index_name;
  const char* index_type;
  const char* path;  ///< Artifact directory/prefix
  int64_t field_id;  ///< Decimal string matches Milvus internal data columns
  int64_t index_id;
  int64_t build_id;
  int64_t index_version;
  int64_t num_rows;
  int64_t serialized_size;
  int64_t mem_size;
  int32_t current_index_version;
  int32_t current_scalar_index_version;
  int32_t index_store_path_version;
  const char** index_file_keys;
  uint32_t num_index_file_keys;
  const char** property_keys;
  const char** property_values;
  uint32_t num_properties;
} LoonIndexInfo;

typedef struct LoonIndexes {
  LoonIndexInfo* indexes;
  uint32_t num_indexes;
} LoonIndexes;

// Retired groups keep their ordinal with zero fields and files.
typedef struct LoonVoeGroup {
  int64_t group_id;
  const int64_t* fields;
  size_t num_fields;
  const char* const* files;
  size_t num_files;
  int64_t file_size;          ///< Total file bytes for the group, or 0 if unknown
  LoonProperties properties;  ///< Optional metadata, owned by the manifest on output
} LoonVoeGroup;

#define LOON_MANIFEST_FILE_COLUMN_GROUP (1U << 0)
#define LOON_MANIFEST_FILE_DELTA_LOG (1U << 1)
#define LOON_MANIFEST_FILE_STATS (1U << 2)
#define LOON_MANIFEST_FILE_INDEX (1U << 3)
#define LOON_MANIFEST_FILE_LOB (1U << 4)
#define LOON_MANIFEST_FILE_VOE (1U << 5)  // File size only.

// Totals include known sizes. Each mask is the OR of LOON_MANIFEST_FILE_* types with missing sizes.
typedef struct LoonManifestSummary {
  int64_t file_size;
  int64_t memory_size;
  uint32_t file_size_missing_mask;
  uint32_t memory_size_missing_mask;
} LoonManifestSummary;

/**
 * @brief C structure representing a Manifest
 * Use matching headers and library. Zero-initialize caller-built manifests.
 */
typedef struct LoonManifest {
  // Embedded ColumnGroups
  LoonColumnGroups column_groups;

  // Delta logs (PRIMARY_KEY type only)
  LoonDeltaLogs delta_logs;

  // Stats
  LoonStatsLog stats;

  // LOB files (TEXT column metadata)
  LoonLobFiles lob_files;

  // Index metadata. Appended to retain the layout of the existing prefix for
  // older consumers.
  LoonIndexes indexes;
  LoonVoeGroup* voe_groups;
  size_t num_voe_groups;
  LoonManifestSummary summary;  ///< Backup and restore preserve the supplied totals and missing size masks.
} LoonManifest;

/**
 * @brief Serialize a manifest to an Avro binary buffer for backup/restore only.
 *
 * @warning This low-level interface bypasses transaction-safe reads and commits.
 * Do not use it in normal read/write paths; use the transaction APIs instead.
 * It performs no filesystem I/O or path normalization. Paths are serialized as-is.
 * Restore only matching data and row order. Use raw _voe/ filenames from
 * loon_manifest_deserialize. Transaction reads return full paths.
 *
 * @param manifest Fully initialized manifest, borrowed for this call
 * @param out_data Output binary buffer (not a C string); release with loon_manifest_free_buffer
 * @param out_size Output buffer size in bytes
 * @return FFI result; on failure, supplied outputs are set to NULL and zero
 */
FFI_EXPORT LoonFFIResult loon_manifest_serialize(const LoonManifest* manifest, uint8_t** out_data, size_t* out_size);

/**
 * @brief Deserialize manifest bytes for backup/restore only.
 *
 * @warning This low-level interface bypasses transaction-safe reads and commits.
 * Do not use it in normal read/write paths; use the transaction APIs instead.
 * It performs no filesystem I/O or path normalization. Paths are returned as stored.
 * Supports the same Avro and legacy formats as the manifest reader. Returns
 * loon_errcode_not_support for non-PRIMARY_KEY delta logs, entry counts outside
 * uint32_t, or delta log property keys or values containing embedded NULs.
 *
 * @param data Input binary buffer, borrowed only for this call
 * @param size Input buffer size in bytes (must be nonzero)
 * @param out_manifest Output manifest owning all nested data; release with loon_manifest_destroy
 * @return FFI result; on failure, out_manifest is set to NULL when supplied
 */
FFI_EXPORT LoonFFIResult loon_manifest_deserialize(const uint8_t* data, size_t size, LoonManifest** out_manifest);

/**
 * @brief Free a buffer returned by loon_manifest_serialize (NULL is allowed).
 */
FFI_EXPORT void loon_manifest_free_buffer(uint8_t* data);

/**
 * @brief Destroys a CManifest and frees all allocated memory
 *
 * A manifest returned by this library owns all of its nested storage,
 * including index strings, index property arrays, and their entries. Release
 * it only with this function.
 *
 * @param manifest CManifest to destroy (can be null)
 */
FFI_EXPORT void loon_manifest_destroy(LoonManifest* manifest);

/**
 * @brief Get a debug string representation of the manifest
 *
 * @param manifest LoonManifest to format
 * @return Allocated string containing debug info (caller must call loon_free_cstr to free)
 */
FFI_EXPORT char* loon_manifest_debug_string(const LoonManifest* manifest);

/**
 * @brief Generate column groups from external files
 *
 * @param columns Array of column names
 * @param col_lens Number of columns
 * @param format Format of the files
 * @param paths Array of file paths
 * @param start_indices Array of start indices
 * @param end_indices Array of end indices
 * @param file_properties Optional array of file_lens entries. Null, or count == 0, means no properties.
 * @param file_lens Number of files
 * @param out_column_groups Output parameter for generated LoonColumnGroups (function allocates and returns pointer)
 *                          Caller must call `loon_column_groups_destroy` to free allocated memory
 * @return 0 on success, others is error code
 *
 * All inputs are borrowed only for this call; the result owns a deep copy.
 * File properties are opaque strings, not reader/filesystem configuration.
 * On failure, out_column_groups is set to null when supplied.
 */
FFI_EXPORT LoonFFIResult loon_column_groups_create(const char** columns,
                                                   size_t col_lens,
                                                   char* format,
                                                   char** paths,
                                                   int64_t* start_indices,
                                                   int64_t* end_indices,
                                                   const LoonProperties* file_properties,
                                                   size_t file_lens,
                                                   LoonColumnGroups** out_column_groups);

/**
 * @brief Destroys a LoonColumnGroups and frees all allocated memory
 *
 * @param cgroups LoonColumnGroups to destroy (can be null)
 */
FFI_EXPORT void loon_column_groups_destroy(LoonColumnGroups* cgroups);

/**
 * @brief Get a debug string representation of the column groups
 *
 * @param cgroups LoonColumnGroups to format
 * @return Allocated string containing debug info (caller must call loon_free_cstr to free)
 */
FFI_EXPORT char* loon_column_groups_debug_string(const LoonColumnGroups* cgroups);

// ==================== End of ColumnGroups C Interface ====================

// ==================== ThreadPool C Interface ====================
/**
 * @brief Initialize the thread pool singleton
 *        If current singleton thread pool is not null, update the number of threads
 *        Otherwise, create a new thread pool singleton
 *
 * @param num_of_thread Number of threads in the thread pool
 */
FFI_EXPORT LoonFFIResult loon_thread_pool_singleton(size_t num_of_thread);

/**
 * @brief Configure storage runtimes before first Rust bridge use.
 *
 * This configures Arrow CPU/IO pools and the shared Rust Tokio runtime. It must
 * be called during process initialization before Lance/Iceberg/Vortex touches
 * the Rust bridge; late or duplicate configuration returns an error.
 *
 * @param num_of_cpu_threads Number of Arrow CPU pool and Tokio worker threads
 * @param num_of_io_threads Number of Arrow IO pool and Tokio blocking threads
 */
FFI_EXPORT LoonFFIResult loon_configure_storage_runtime(uint32_t num_of_cpu_threads, uint32_t num_of_io_threads);

/**
 * @brief Release the thread pool singleton
 *        If current singleton thread pool is not null, waiting
 *        all threads join and release the thread pool singleton
 */
FFI_EXPORT void loon_thread_pool_singleton_release();

// ==================== End of ThreadPool C Interface ====================

// ==================== Writer C Interface ====================
typedef uintptr_t LoonWriterHandle;

/**
 * @brief Creates a new Writer for a milvus storage dataset
 *
 * When writer.enc.enable is true, writer.enc.key must contain the standard
 * padded Base64 encoding of the binary AES key (Vortex and C++ Parquet: 16, 24 or 32 bytes;
 * Rust Parquet: 16 or 32 bytes), for both C and native C++ writers. Properties retain this text;
 * the writer decodes the key when creating encryption properties. Invalid keys fail the
 * write/close operation that creates the format writer. writer.enc.meta is
 * passed through as a NUL-terminated string in the C API (embedded NUL bytes
 * are not supported through C properties or C key-retriever callbacks).
 *
 * @param base_path Base path in the filesystem to write data
 * @param schema Arrow schema handle
 * @param properties configuration properties
 * @param out_handle Output (caller must call `writer_destroy` to destory the handle)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_writer_new(const char* base_path,
                                         struct ArrowSchema* schema,
                                         const LoonProperties* properties,
                                         LoonWriterHandle* out_handle);

/**
 * @brief Writes a record batch to the dataset
 *
 * With valid non-null arguments, consumes the ArrowArray, including on import
 * failure. On success, releases the root before returning; individual columns
 * may remain retained until flushed or closed. No input buffers are copied.
 * @param handle Writer handle
 * @param array Arrow array representing the record batch to write
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_writer_write(LoonWriterHandle handle, struct ArrowArray* array);

/**
 * @brief Flushes the buffer to the storage
 * @param handle Writer handle
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_writer_flush(LoonWriterHandle handle);

/**
 * @brief Closes the writer and returns the column groups for a successfully written dataset.
 *
 * If a previous operation on this writer has already failed, close may still be called to
 * release/finalize resources owned by the writer. In that case, even if close succeeds,
 * the returned column groups are not a valid dataset manifest and must be discarded by
 * the caller.
 *
 * @param handle Writer handle
 * @param out_columngroups Output LoonColumnGroups structure (function allocates and returns pointer)
 *                         Caller must call `loon_column_groups_destroy` to free allocated memory
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_writer_close(LoonWriterHandle handle,
                                           char** meta_keys,
                                           char** meta_vals,
                                           uint16_t meta_len,
                                           LoonColumnGroups** out_columngroups);

/**
 * @brief Destroys a Writer
 *
 * @param handle Writer handle to destroy
 */
FFI_EXPORT void loon_writer_destroy(LoonWriterHandle handle);

/**
 * @brief Frees a column groups buffer allocated by writer_close
 *
 * @param c_str buffer to free
 */
FFI_EXPORT void loon_free_cstr(char* c_str);

// ==================== End of Writer C Interface ====================

// ==================== ChunkReader C Interface ====================

/// Opaque handle for ChunkReader
typedef uintptr_t LoonChunkReaderHandle;

// Metadata type flags(maximum 32 bits)
#define LOON_CHUNK_METADATA_ESTIMATED_MEMORY 0x01
#define LOON_CHUNK_METADATA_NUMOFROWS 0x02
#define LOON_CHUNK_METADATA_ALL (LOON_CHUNK_METADATA_ESTIMATED_MEMORY | LOON_CHUNK_METADATA_NUMOFROWS)

// Chunk metadata struct
typedef struct LoonChunkMetadata {
  // metadata type, 32bits is enough
  uint32_t metadata_type;

  /* clang-format off */
  // metadata content
  union result_u {
    uint64_t estimated_memsz;
    uint64_t number_of_rows;
  } *data;
  /* clang-format on */

  uint64_t number_of_chunks;
} LoonChunkMetadata;

typedef struct LoonChunkMetadatas {
  LoonChunkMetadata* metadatas;
  uint8_t metadatas_size;
} LoonChunkMetadatas;

/**
 * @brief Get the total number of chunks in the ChunkReader
 *
 * @param chunk_reader ChunkReader handle
 * @param out_number_of_chunks Output total number of chunks
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_get_number_of_chunks(LoonChunkReaderHandle chunk_reader, uint64_t* out_number_of_chunks);

/**
 * @brief Get chunk metadata for a specific column group
 *
 * @param reader Reader handle
 * @param out_chunk_metadata Output chunk metadata (caller must call `free_chunk_metadata` to free)
 */
FFI_EXPORT LoonFFIResult loon_get_chunk_metadatas(LoonChunkReaderHandle reader,
                                                  uint32_t metadata_type,
                                                  LoonChunkMetadatas* out_chunk_metadata);

/**
 * @brief Maps row indices to their corresponding chunk indices
 *
 * @param reader ChunkReader handle
 * @param row_indices Array of global row indices to map
 * @param num_indices Number of indices in the array
 * @param chunk_indices Output array of chunk indices (caller must call `free_chunk_indices` to free)
 * @param num_chunk_indices Output number of chunk indices
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_get_chunk_indices(LoonChunkReaderHandle reader,
                                                const int64_t* row_indices,
                                                size_t num_indices,
                                                int64_t** chunk_indices,
                                                size_t* num_chunk_indices);

/**
 * @brief Frees a chunk indices array allocated by get_chunk_indices
 *
 * @param chunk_indices Chunk indices array to free
 */
FFI_EXPORT void loon_free_chunk_indices(int64_t* chunk_indices);

/**
 * @brief Retrieves a single chunk by its index
 *
 * @param reader ChunkReader handle
 * @param chunk_index Zero-based index of the chunk to retrieve
 * @param out_array Output array of RecordBatch (caller must free)
 * @param out_schema Output schema of the RecordBatch (nullable, caller must free if non-null)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_get_chunk(LoonChunkReaderHandle reader,
                                        int64_t chunk_index,
                                        struct ArrowArray* out_array,
                                        struct ArrowSchema* out_schema);

/**
 * @brief Retrieves multiple chunks by their indices with optional parallel processing
 *
 * @param reader ChunkReader handle
 * @param chunk_indices Array of chunk indices to retrieve
 * @param num_indices Number of indices in the array
 * @param parallelism Number of parallel threads to use for I/O
 * @param arrays Output array of RecordBatch handles (caller must free)
 * @param num_arrays Output number of record batches
 * @param out_schema Output schema of the RecordBatches (nullable, caller must free if non-null)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_get_chunks(LoonChunkReaderHandle reader,
                                         const int64_t* chunk_indices,
                                         size_t num_indices,
                                         size_t parallelism,
                                         struct ArrowArray** arrays,
                                         size_t* num_arrays,
                                         struct ArrowSchema* out_schema);

/**
 * @brief Frees an array of ArrowArray allocated by get_chunks
 *
 * @param arrays Array of ArrowArray to free
 * @param num_arrays Number of arrays in the array
 */
FFI_EXPORT void loon_free_chunk_arrays(struct ArrowArray* arrays, size_t num_arrays);

/**
 * @brief Frees a ChunkMetadatas allocated by `loon_get_chunk_metadatas`
 *
 * @param chunk_metadata ChunkMetadatas to free
 */
FFI_EXPORT void loon_free_chunk_metadatas(LoonChunkMetadatas* chunk_metadata);

/**
 * @brief Destroys a ChunkReader
 *
 * @param reader ChunkReader handle to destroy
 */
FFI_EXPORT void loon_chunk_reader_destroy(LoonChunkReaderHandle reader);

// ==================== Reader C Interface ====================

/**
 * @brief Opens a sequential logical reader for a pinned V3 segment
 *
 * All inputs are borrowed only for the duration of this call.
 *
 * @param column_groups Column groups from the pinned manifest
 * @param properties Filesystem properties used to open the manifest
 * @param segment_base_path Nonempty segment directory without the manifest filename or its _metadata directory
 * @param collection_schema Serialized Milvus CollectionSchema protobuf bytes
 * @param schema_size Number of bytes in collection_schema
 * @param field_ids Unique top-level field IDs in output order (use the parent ID for a struct array)
 * @param num_field_ids Number of field IDs (must be greater than zero)
 * @param out_stream Empty ArrowArrayStream to populate. On success, the caller must move or release the stream
 *                   exactly once. On failure, the release callback is NULL.
 * @return 0 on success, otherwise an error code
 */
FFI_EXPORT LoonFFIResult loon_logical_reader_open(const LoonColumnGroups* column_groups,
                                                  const LoonProperties* properties,
                                                  const char* segment_base_path,
                                                  const char* collection_schema,
                                                  size_t schema_size,
                                                  const int64_t* field_ids,
                                                  size_t num_field_ids,
                                                  struct ArrowArrayStream* out_stream);

/// Opaque handle for Reader
typedef uintptr_t LoonReaderHandle;

/**
 * @brief Creates a new Reader for a milvus storage dataset
 *
 * @param column_groups Dataset column groups handle
 * @param schema Arrow schema handle
 * @param needed_columns Array of column names to read (NULL for all columns)
 * @param num_columns Number of columns in needed_columns array
 * @param properties Read configuration properties
 * @param out_handle Output (caller must call `reader_destroy` to destory the handle)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_reader_new(const LoonColumnGroups* column_groups,
                                         struct ArrowSchema* schema,
                                         const char* const* needed_columns,
                                         size_t num_columns,
                                         const LoonProperties* properties,
                                         LoonReaderHandle* out_handle);

/**
 * @brief Lock-free, binary-safe key retriever with explicit buffer and context ownership.
 *
 * All callbacks must never throw across the C boundary.
 * - retrieve: thread-safe, invoked concurrently with binary (meta, meta_len).
 *   Returns 0 and sets (out_key, out_len) on success; non-zero on miss/error
 *   (free_key is not called).
 * - free_key (optional): thread-safe; invoked once per successful non-NULL
 *   out_key after storage copies the bytes. If NULL, buffers must stay valid
 *   until release_ctx.
 * - release_ctx (optional): invoked at most once on an arbitrary thread
 *   (including synchronously on destroy/set/stream release) when the last
 *   reference drops. Must not re-enter the handle being destroyed/updated.
 *   Never invoked if registration/open returns an error.
 */
typedef struct LoonKeyRetriever {
  void* ctx;
  int (*retrieve)(void* ctx, const uint8_t* meta, size_t meta_len, uint8_t** out_key, size_t* out_len);
  void (*free_key)(void* ctx, uint8_t* key, size_t len);
  void (*release_ctx)(void* ctx);
} LoonKeyRetriever;

/**
 * @brief Registers a lock-free, binary-safe key retriever (setup-only, not thread-safe with reads).
 *
 * Passing NULL clears any previous retriever. When non-NULL, retriever->retrieve
 * must be non-NULL; on error, ctx ownership is not taken.
 */
FFI_EXPORT LoonFFIResult loon_reader_set_keyretriever(LoonReaderHandle reader, const LoonKeyRetriever* retriever);

/**
 * @brief Performs a full table scan with optional filtering and buffering
 *
 * Creates a RecordBatchReader for sequential reading of the entire dataset.
 * The reader automatically handles column group coordination and provides
 * efficient streaming access to large datasets.
 *
 * @param reader Reader handle
 * @param predicate Filter expression string for row-level filtering (NULL or empty disables filtering)
 * @param out_array_stream Output the ArrowArrayStream (caller must call `out_array_stream->release()`)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_get_record_batch_reader(LoonReaderHandle reader,
                                                      const char* predicate,
                                                      struct ArrowArrayStream* out_array_stream);

/**
 * @brief Get a chunk reader for a specific column group.
 *        The chunk reader is opened after call this function,
 *        means the file FOOTER HAS BEEN READ!
 *
 * @param reader Reader handle
 * @param column_group_id ID of the column group to read from
 * @param needed_columns Optional per-call column projection (NULL uses default from reader_new)
 * @param num_columns Number of columns in needed_columns array
 * @param out_handle Output (caller must call `loon_chunk_reader_destroy` to destory the handle)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_get_chunk_reader(LoonReaderHandle reader,
                                               int64_t column_group_id,
                                               const char* const* needed_columns,
                                               size_t num_columns,
                                               LoonChunkReaderHandle* out_handle);

/**
 * @brief Extracts specific rows by their global indices with parallel processing
 *
 * Efficiently retrieves rows at the specified global indices from across all
 * column groups in the dataset. This method is optimized for random access
 * patterns and supports parallel I/O for improved performance.
 *
 * @param reader Reader handle
 * @param row_indices Array of global row indices to extract, MUST be uniqued and sorted
 * @param num_indices Number of indices in the array
 * @param parallelism Number of parallel threads to use for I/O
 * @param needed_columns Optional per-call column projection (NULL uses default from reader_new)
 * @param num_columns Number of columns in needed_columns array
 * @param out_arrays Output array of RecordBatch handles (caller must call `free_chunk_arrays` to free)
 * @param num_arrays Number of record batches in the output array
 * @param out_schema Output schema of the RecordBatches (nullable, caller must free if non-null)
 * @return 0 on success, others is error code
 */
FFI_EXPORT LoonFFIResult loon_take(LoonReaderHandle reader,
                                   const int64_t* row_indices,
                                   size_t num_indices,
                                   size_t parallelism,
                                   const char* const* needed_columns,
                                   size_t num_columns,
                                   struct ArrowArray** out_arrays,
                                   size_t* num_arrays,
                                   struct ArrowSchema* out_schema);

/**
 * @brief Destroys a Reader
 *
 * @param reader Reader handle to destroy
 */
FFI_EXPORT void loon_reader_destroy(LoonReaderHandle reader);

// ==================== End of Reader C Interface ====================

// ==================== Manifest C Interface ====================
typedef uintptr_t LoonTransactionHandle;

/** Asynchronous scheduling of existing synchronous manifest operations. Submission errors never invoke the callback.
 * Accepted operations invoke it exactly once, normally on the supplied executor,
 * possibly before submission returns. Exceptional enqueue failure runs accepted
 * work on the completing thread. Inputs are copied. The receiver owns the callback result and
 * successful transaction. release(NULL)/cancel(NULL) are no-ops; release does not cancel.
 * manifest_size is the exact file size in bytes, or <= 0 if unknown; ignored for LATEST.
 * See docs/manifest-async.md for supported configurations and lifetime requirements.
 */
typedef void (*LoonTransactionOpenCallback)(uintptr_t user_data,
                                            LoonFFIResult result,
                                            LoonTransactionHandle transaction);
FFI_EXPORT LoonFFIResult loon_transaction_open_async(LoonAsyncContextHandle async_context,
                                                     const char* base_path,
                                                     const LoonProperties* properties,
                                                     int64_t read_version,
                                                     int64_t manifest_size,
                                                     int32_t resolve_id,
                                                     uint32_t retry_limit,
                                                     LoonTransactionOpenCallback callback,
                                                     uintptr_t user_data,
                                                     LoonAsyncHandle* operation);
/* Fixed int32_t values; outcome and retryability are independent dimensions. */
#define LOON_COMMIT_NOT_COMMITTED 0
#define LOON_COMMIT_COMMITTED 1
#define LOON_COMMIT_UNKNOWN 2
typedef void (*LoonTransactionCommitCallback)(uintptr_t user_data,
                                              LoonFFIResult result,
                                              int32_t commit_outcome,
                                              int64_t committed_version,
                                              int64_t manifest_size);
/** Runs the existing synchronous commit on the caller executor. Errors after
 * execution begins conservatively report UNKNOWN; backend retries are unchanged.
 * Cancellation/deadline only prevent execution before it starts.
 * Accepted commits consume the transaction: only destroy it after the callback.
 * It must remain alive and unmodified until then. Another submission returns busy.
 * UNKNOWN must never be automatically replayed based on the error's retryability.
 * The callback may destroy the transaction immediately. Version and manifest size are -1 unless COMMITTED.
 */
FFI_EXPORT LoonFFIResult loon_transaction_commit_async(LoonAsyncContextHandle async_context,
                                                       LoonTransactionHandle transaction,
                                                       LoonTransactionCommitCallback callback,
                                                       uintptr_t user_data,
                                                       LoonAsyncHandle* operation);

#define LOON_TRANSACTION_RESOLVE_FAIL 0
#define LOON_TRANSACTION_RESOLVE_OVERWRITE 2

/**
 * @brief Opens a transaction at the specified base path
 *
 * @param base_path Base path in the filesystem for the transaction
 * @param properties configuration properties
 * @param read_version Version to read (<0 means fetch greatest version)
 * @param manifest_size Exact size in bytes of read_version, or <= 0 if unknown; ignored for LATEST
 * @param resolve_id The resolve strategy, see LOON_TRANSACTION_RESOLVE_*
 * @param retry_limit Maximum number of retry attempts on commit conflicts (default: 1)
 * @param out_handle Output transaction handle
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_open(const char* base_path,
                                               const LoonProperties* properties,
                                               int64_t read_version,
                                               int64_t manifest_size,
                                               int32_t resolve_id,
                                               uint32_t retry_limit,
                                               LoonTransactionHandle* out_handle);

/**
 * @brief get the manifest of the transaction
 *
 * @param handle Transaction handle
 * @param out_manifest Output CManifest structure (function allocates and returns pointer)
 *                     Caller must call manifest_destroy to free allocated memory
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_get_manifest(LoonTransactionHandle handle, LoonManifest** out_manifest);

/** Copy the read snapshot's known byte totals without exporting the full manifest. */
FFI_EXPORT LoonFFIResult loon_transaction_get_manifest_summary(LoonTransactionHandle handle,
                                                               LoonManifestSummary* out_summary);

/**
 * @brief Get the read version of the transaction
 *
 * @param handle Transaction handle
 * @param out_read_version Output read version number
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_get_read_version(LoonTransactionHandle handle, int64_t* out_read_version);

/**
 * @brief Commits the transaction
 *
 * @param handle Transaction handle
 * @param out_committed_version Output committed version (valid only if commit succeeds)
 * @param out_manifest_size Optional output size in bytes (may be NULL); unchanged on failure
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_commit(LoonTransactionHandle handle,
                                                 int64_t* out_committed_version,
                                                 int64_t* out_manifest_size);

/**
 * @brief Destroys a Transaction
 *
 * @param handle Transaction handle to destroy
 */
FFI_EXPORT void loon_transaction_destroy(LoonTransactionHandle handle);

/**
 * @brief Drop a single column from the manifest
 *
 * Removes the column from its column group. If the column group becomes
 * empty after removal, the entire column group is removed.
 * For Milvus internal numeric columns, drops indexes whose decimal field_id
 * matches the removed data column name, regardless of the index column_name.
 * Noop if the column doesn't exist.
 *
 * @param handle Transaction handle
 * @param column_name Name of the column to drop
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_drop_column(LoonTransactionHandle handle, const char* column_name);

/**
 * @brief Add a new column group to the transaction updates
 *
 * @param handle Transaction handle
 * @param column_group LoonColumnGroup structure to add
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_add_column_group(LoonTransactionHandle handle,
                                                           const LoonColumnGroup* column_group);

/**
 * @brief Queue complete file property maps for one existing column group.
 *
 * All inputs are borrowed for this call and copied. Omitted keys are removed.
 * Commit checks the complete column set, format and ordered file paths and
 * ranges before applying other mutations. This update alone preserves indexes
 * and statistics. The caller must ensure their validity and consistency with
 * other mutations. On any call error discard the transaction.
 */
FFI_EXPORT LoonFFIResult loon_transaction_update_file_properties(LoonTransactionHandle handle,
                                                                 const LoonColumnGroup* column_group);

/**
 * @brief Append files to existing column groups in the transaction updates
 *
 * Groups with new files invalidate indexes whose decimal field_id matches a
 * data column name (Milvus internal layout). Index column_name is not used.
 * Groups without new files leave their indexes unchanged.
 *
 * @param handle Transaction handle
 * @param column_groups LoonColumnGroups structure containing files to append
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_append_files(LoonTransactionHandle handle,
                                                       const LoonColumnGroups* column_groups);

/**
 * @brief Add a delta log to the transaction updates
 *
 * @param handle Transaction handle
 * @param path Relative path to the delta log file
 * @param num_entries Number of entries in the delta log
 * @param file_size Nonnegative file size in bytes, or 0 if unknown
 * @param memory_size Nonnegative uncompressed size in bytes, or 0 if unknown
 * @param properties Optional metadata copied by this call, or NULL
 * @return result of FFI
 * @note Type is hardcoded to PRIMARY_KEY internally
 */
FFI_EXPORT LoonFFIResult loon_transaction_add_delta_log(LoonTransactionHandle handle,
                                                        const char* path,
                                                        int64_t num_entries,
                                                        int64_t file_size,
                                                        int64_t memory_size,
                                                        const LoonProperties* properties);

/**
 * @brief Add or replace one stat entry, preserving other keys
 *
 * @param handle Transaction handle
 * @param key Stat key (e.g., "pk.delete", "bloomfilter", "bm25")
 * @param files Array of file paths for this stat
 * @param files_len Number of files in the array
 * @param file_size Nonnegative total file bytes for this key, or 0 if unknown
 * @param memory_size Nonnegative total uncompressed bytes for this key, or 0 if unknown
 * @param metadata_keys Array of metadata key strings (NULL if no metadata)
 * @param metadata_values Array of metadata value strings (NULL if no metadata)
 * @param metadata_len Number of metadata key-value pairs
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_update_stat(LoonTransactionHandle handle,
                                                      const char* key,
                                                      const char* const* files,
                                                      size_t files_len,
                                                      int64_t file_size,
                                                      int64_t memory_size,
                                                      const char* const* metadata_keys,
                                                      const char* const* metadata_values,
                                                      size_t metadata_len);

/**
 * @brief Record metadata for an index file that has already been written.
 *
 * The transaction stores metadata only; it does not create or write the file
 * identified by index_info->path. Relative paths are resolved under _index/;
 * commit rejects newly added/replaced paths that normalize to a leading parent component.
 */
FFI_EXPORT LoonFFIResult loon_transaction_add_index_info(LoonTransactionHandle handle, const LoonIndexInfo* index_info);

/**
 * @brief Remove all completed artifacts for an index from the transaction updates.
 *
 * This only removes matching index metadata from the manifest; it does not
 * delete the index artifact files.
 *
 * @param handle Transaction handle
 * @param index_id Stable user index ID
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_drop_index(LoonTransactionHandle handle, int64_t index_id);

/**
 * @brief Add a LOB file info to the transaction updates
 * Used during compaction REUSE_ALL mode to merge LOB file references
 *
 * @param handle Transaction handle
 * @param lob_file LOB file info to add
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_transaction_add_lob_file(LoonTransactionHandle handle, const LoonLobFileInfo* lob_file);

// Explicitly revoke coverage. Appending files or changing columns leaves VOE untouched.
FFI_EXPORT LoonFFIResult loon_transaction_drop_voe_field(LoonTransactionHandle handle, int64_t field_id);

// Commit assigns group_id. Supply all final rows and either filenames or full segment/_voe/ paths.
FFI_EXPORT LoonFFIResult loon_transaction_add_voe_group(LoonTransactionHandle handle, LoonVoeGroup group);

// ==================== End of Manifest C Interface ====================

// ==================== Test-only Interface ====================
#ifdef BUILD_GTEST
/**
 * @brief Reset all global context: filesystem cache, manifest cache, etc.
 *
 * Not intended for production use. Useful in testing to ensure
 * test isolation when the same paths are reused across tests.
 */
void loon_reset_context(void);
#endif  // BUILD_GTEST

// ==================== SegmentWriter C Interface ====================

/// opaque handle for SegmentWriter
typedef uintptr_t LoonSegmentWriterHandle;

/// configuration for TEXT column
typedef struct LoonLobColumnConfig {
  const char* lob_base_path;      // base path for LOB files
  int64_t field_id;               // field ID
  int64_t inline_threshold;       // threshold for inline storage (bytes)
  int64_t max_lob_file_bytes;     // max size per LOB file
  int64_t flush_threshold_bytes;  // flush threshold
  bool rewrite_mode;              // true = input is LOB references, decode & rewrite
} LoonLobColumnConfig;

/// configuration for SegmentWriter
typedef struct LoonSegmentWriterConfig {
  const char* segment_path;          // segment path for manifest and data
  LoonLobColumnConfig* lob_columns;  // TEXT column configurations
  size_t num_lob_columns;            // number of TEXT columns
} LoonSegmentWriterConfig;

/// Encoder counters for one TEXT column. A failed write can advance the encoder
/// before the segment accepts the batch. Check total_entries against rows_written.
typedef struct LoonTextWriteSummary {
  int64_t field_id;
  int64_t total_entries;  // includes nulls
  int64_t total_bytes;    // UTF-8 body bytes, excluding nulls and reference encoding
} LoonTextWriteSummary;

/// output of SegmentWriter close — caller commits column groups and LOB files via Transaction
typedef struct LoonSegmentWriteOutput {
  LoonColumnGroups* column_groups;             // parquet column group metadata
  LoonLobFileInfo* lob_files;                  // LOB file metadata (release with loon_segment_write_output_free)
  size_t num_lob_files;                        // number of LOB files
  int64_t rows_written;                        // number of rows written
  const LoonTextWriteSummary* text_summaries;  // borrowed until loon_segment_writer_destroy
  size_t num_text_summaries;                   // one entry per configured TEXT field
} LoonSegmentWriteOutput;

/**
 * @brief Creates a new SegmentWriter
 *
 * @param schema Arrow schema handle
 * @param config Writer configuration
 * @param properties Storage properties
 * @param out_handle Output writer handle
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_writer_new(struct ArrowSchema* schema,
                                                 const LoonSegmentWriterConfig* config,
                                                 const LoonProperties* properties,
                                                 LoonSegmentWriterHandle* out_handle);

/**
 * @brief Creates a new SegmentWriter with a key retriever for historical LOBs in rewrite mode.
 *
 * Follows LoonKeyRetriever ownership and concurrency rules. key_retriever may
 * be NULL. When non-NULL, key_retriever->retrieve must be non-NULL; on error,
 * storage does not take ownership of key_retriever->ctx and does not invoke
 * key_retriever->release_ctx.
 */
FFI_EXPORT LoonFFIResult loon_segment_writer_new_with_keyretriever(struct ArrowSchema* schema,
                                                                   const LoonSegmentWriterConfig* config,
                                                                   const LoonProperties* properties,
                                                                   const LoonKeyRetriever* key_retriever,
                                                                   LoonSegmentWriterHandle* out_handle);

/**
 * @brief Writes a record batch to the segment
 *
 * Imports top-level columns with independent ownership, without copying buffers.
 * For a valid handle and non-null array, consumes array on success and failure.
 *
 * @param handle SegmentWriter handle
 * @param array Arrow array representing the record batch
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_writer_write(LoonSegmentWriterHandle handle, struct ArrowArray* array);

/**
 * @brief Flushes pending data to storage
 *
 * @param handle SegmentWriter handle
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_writer_flush(LoonSegmentWriterHandle handle);

/**
 * @brief Closes the writer and returns column groups, LOB files, and TEXT summaries.
 *
 * Commit the column groups and LOB files via Transaction. Look up TEXT summaries
 * by field_id and copy them before destroying the writer.
 *
 * @param handle SegmentWriter handle
 * @param out_output Write output populated on success
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_writer_close(LoonSegmentWriterHandle handle, LoonSegmentWriteOutput* out_output);

/**
 * @brief Destroys a SegmentWriter handle
 *
 * @param handle SegmentWriter handle to destroy
 */
FFI_EXPORT void loon_segment_writer_destroy(LoonSegmentWriterHandle handle);

/**
 * @brief Frees a SegmentWriteOutput
 *
 * @param output Output to free
 */
FFI_EXPORT void loon_segment_write_output_free(LoonSegmentWriteOutput* output);

// ==================== End of SegmentWriter C Interface ====================

// ==================== SegmentReader C Interface ====================

/// opaque handle for SegmentReader
typedef uintptr_t LoonSegmentReaderHandle;

/// configuration for SegmentReader
typedef struct LoonSegmentReaderConfig {
  LoonLobColumnConfig* lob_columns;  ///< TEXT column configurations (reuses SegmentWriter's struct)
  size_t num_lob_columns;            ///< number of TEXT columns
  int64_t read_buffer_size;          ///< read buffer size (0 = default 64MB)
} LoonSegmentReaderConfig;

/**
 * @brief Opens a SegmentReader from manifest path
 *
 * TEXT columns are automatically resolved: LOBReferences in parquet are decoded
 * to actual text strings in the returned RecordBatches.
 *
 * @param segment_path Base path where manifest and data files are stored
 * @param version Manifest version to read (-1 = latest)
 * @param manifest_size Exact size in bytes of that version, or <= 0 if unknown; ignored for latest
 * @param schema Arrow schema with TEXT columns as utf8() type
 * @param needed_columns Column names to read (NULL = all columns)
 * @param num_columns Number of needed columns
 * @param config Reader configuration with TEXT column LOB paths
 * @param properties Storage properties
 * @param out_handle Output reader handle
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_reader_open(const char* segment_path,
                                                  int64_t version,
                                                  int64_t manifest_size,
                                                  struct ArrowSchema* schema,
                                                  const char** needed_columns,
                                                  int64_t num_columns,
                                                  const LoonSegmentReaderConfig* config,
                                                  const LoonProperties* properties,
                                                  LoonSegmentReaderHandle* out_handle);

/**
 * @brief Opens a SegmentReader with a shared key retriever for the main table and LOBs.
 *
 * Follows LoonKeyRetriever ownership and concurrency rules. key_retriever may
 * be NULL. When non-NULL, key_retriever->retrieve must be non-NULL; on error,
 * storage does not take ownership of key_retriever->ctx and does not invoke
 * key_retriever->release_ctx. Derived ArrowArrayStream instances (from both
 * loon_segment_reader_get_stream and loon_segment_reader_get_filtered_stream)
 * must still be released before loon_segment_reader_destroy.
 */
FFI_EXPORT LoonFFIResult loon_segment_reader_open_with_keyretriever(const char* segment_path,
                                                                    int64_t version,
                                                                    int64_t manifest_size,
                                                                    struct ArrowSchema* schema,
                                                                    const char** needed_columns,
                                                                    int64_t num_columns,
                                                                    const LoonSegmentReaderConfig* config,
                                                                    const LoonProperties* properties,
                                                                    const LoonKeyRetriever* key_retriever,
                                                                    LoonSegmentReaderHandle* out_handle);

/**
 * @brief Gets an ArrowArrayStream from the SegmentReader
 *
 * TEXT columns are returned as utf8 strings (LOBReferences auto-resolved).
 *
 * @param handle SegmentReader handle
 * @param out_stream Output ArrowArrayStream
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_reader_get_stream(LoonSegmentReaderHandle handle,
                                                        struct ArrowArrayStream* out_stream);

/**
 * @brief Random access: extract specific rows by indices
 *
 * TEXT columns are automatically resolved (LOBReferences decoded to utf8).
 * Returns result as an ArrowArrayStream containing the selected rows.
 *
 * @param handle SegmentReader handle
 * @param row_indices Array of global row indices (0-based)
 * @param num_indices Number of row indices
 * @param parallelism Number of parallel I/O threads (0 = default 1)
 * @param out_stream Output ArrowArrayStream with selected rows
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_reader_take(LoonSegmentReaderHandle handle,
                                                  const int64_t* row_indices,
                                                  int64_t num_indices,
                                                  int64_t parallelism,
                                                  struct ArrowArrayStream* out_stream);

/**
 * @brief Gets a filtered ArrowArrayStream with predicate support
 *
 * TEXT columns are automatically resolved (LOBReferences decoded to utf8).
 *
 * @param handle SegmentReader handle
 * @param predicate Filter expression string (NULL or empty = no filtering)
 * @param out_stream Output ArrowArrayStream
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_reader_get_filtered_stream(LoonSegmentReaderHandle handle,
                                                                 const char* predicate,
                                                                 struct ArrowArrayStream* out_stream);

/**
 * @brief Gets a ChunkReader for a specific column group from the SegmentReader
 *
 * NOTE: chunk-level data is NOT LOB-resolved. TEXT columns remain as binary LOBReferences.
 * This is intended for segment load / mmap scenarios where raw storage format is needed.
 *
 * @param handle SegmentReader handle
 * @param column_group_index Index of the column group
 * @param needed_columns Optional column names to read (NULL = all)
 * @param num_columns Number of column names
 * @param out_handle Output ChunkReader handle
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_segment_reader_get_chunk_reader(LoonSegmentReaderHandle handle,
                                                              int64_t column_group_index,
                                                              const char* const* needed_columns,
                                                              size_t num_columns,
                                                              LoonChunkReaderHandle* out_handle);

/**
 * @brief Destroys a SegmentReader handle
 *
 * @param handle SegmentReader handle to destroy
 */
FFI_EXPORT void loon_segment_reader_destroy(LoonSegmentReaderHandle handle);

// ==================== End of SegmentReader C Interface ====================

#endif  // LOON_FFI_C

#ifdef __cplusplus
}
#endif
