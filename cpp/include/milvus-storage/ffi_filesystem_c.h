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

#ifndef LOON_FILESYSTEM_C
#define LOON_FILESYSTEM_C

#include <stdbool.h>
#include <stdint.h>

#include "milvus-storage/ffi_c.h"

typedef uintptr_t FileSystemHandle;
typedef uintptr_t FileSystemWriterHandle;
typedef uintptr_t FileSystemReaderHandle;

/**
 * Metadata key-value pair for filesystem operations.
 */
typedef struct LoonFileSystemMeta {
  char* key;
  char* value;
} LoonFileSystemMeta;

/**
 * File information entry for directory listing.
 */
typedef struct LoonFileInfo {
  char* path;
  uint32_t path_len;
  bool is_dir;
  uint64_t size;
  int64_t mtime_ns;
} LoonFileInfo;

/**
 * List of file information entries.
 */
typedef struct LoonFileInfoList {
  LoonFileInfo* entries;
  uint32_t count;
} LoonFileInfoList;

/**
 * Get a filesystem from cache or create a new one.
 * This function uses FilesystemCache internally to manage filesystem instances.
 *
 * @param properties The properties of the filesystem.
 * @param path Optional path to determine filesystem (empty = default filesystem).
 *             If path is provided with a scheme (e.g., "s3://bucket/key"), it will
 *             try to resolve external filesystem (extfs.*) configurations.
 * @param path_len The length of the path string (0 if path is NULL or empty).
 * @param out_handle The output filesystem instance handle.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_get(const LoonProperties* properties,
                                             const char* path,
                                             uint32_t path_len,
                                             FileSystemHandle* out_handle);

/**
 * @brief Evict one filesystem selected by properties and optional path.
 *
 * Uses the same selection as loon_filesystem_get, including extfs.* resolution.
 * A missing entry succeeds without creating a filesystem. Already-open handles
 * remain usable; subsequent gets create a new filesystem with fresh metadata.
 * The path may be NULL only when path_len is zero. Safe for concurrent cache access.
 */
FFI_EXPORT LoonFFIResult loon_filesystem_evict(const LoonProperties* properties, const char* path, uint32_t path_len);

/**
 * @brief Destroy a filesystem handle
 *
 * This function releases the resources associated with a filesystem handle.
 * After calling this function, the handle becomes invalid and should not be used.
 *
 * @param handle The filesystem handle to destroy
 */
FFI_EXPORT void loon_filesystem_destroy(FileSystemHandle handle);

/**
 * @brief Cleans the global filesystem cache
 *
 * This function clears the LRUCache used for storing ArrowFileSystem instances.
 * Useful for testing or when resetting the environment.
 */
FFI_EXPORT void loon_close_filesystems();

/**
 * Open a outputstream for a file.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file to write.
 * @param path_len The length of the path.
 * @param meta_array The metadata array.
 * @param num_of_meta The number of metadata.
 * @param conditional If true, use conditional write (fail if file already exists).
 *                    Returns loon_errcode_not_support if the filesystem does not support conditional writes.
 * @param out_handle The output writer instance.
 *
 * The metadata will be passed into the `OpenOutputStream` or `OpenConditionalOutputStream`.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_open_writer(FileSystemHandle handle,
                                                     const char* path_ptr,
                                                     uint32_t path_len,
                                                     const LoonFileSystemMeta* meta_array,
                                                     uint32_t num_of_meta,
                                                     bool conditional,
                                                     FileSystemWriterHandle* out_handle);

/**
 * Write data to the outputstream.
 *
 * @param handle The outputstream instance.
 * @param data The data to write.
 * @param size The size of the data.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_writer_write(FileSystemWriterHandle handle,
                                                      const uint8_t* data,
                                                      uint64_t size);

/**
 * Flush the outputstream.
 *
 * @param handle The outputstream instance.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_writer_flush(FileSystemWriterHandle handle);

/**
 * Close the outputstream.
 *
 * @param handle The outputstream instance.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_writer_close(FileSystemWriterHandle handle);

/**
 * Destroy the outputstream.
 *
 * @param handle The outputstream instance.
 */
FFI_EXPORT void loon_filesystem_writer_destroy(FileSystemWriterHandle handle);

/**
 * Get the size of the file.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file.
 * @param path_len The length of the path.
 * @param out_size The size of the file.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_get_file_info(FileSystemHandle handle,
                                                       const char* path_ptr,
                                                       uint32_t path_len,
                                                       uint64_t* out_size);

/**
 * Get object metadata with one filesystem lookup.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the object.
 * @param path_len The length of the path.
 * @param out_size The object size, or zero for a directory.
 * @param out_mtime_ns The modification time in nanoseconds since the Unix epoch.
 * @param out_is_dir Whether the path is a directory.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_get_object_info(FileSystemHandle handle,
                                                         const char* path_ptr,
                                                         uint32_t path_len,
                                                         uint64_t* out_size,
                                                         int64_t* out_mtime_ns,
                                                         bool* out_is_dir);

/**
 * Get the content of the file.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file.
 * @param path_len The length of the path.
 * @param offset The start position of the file.
 * @param nbytes The number of bytes to read
 * @param out_data The buffer to read bytes into
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_read_file(FileSystemHandle handle,
                                                   const char* path_ptr,
                                                   uint32_t path_len,
                                                   uint64_t offset,
                                                   uint64_t nbytes,
                                                   uint8_t* out_data);

/**
 * Open a inputstream for a file.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file.
 * @param path_len The length of the path.
 * @param file_size Known file size in bytes (0 = unknown). Remote filesystems may defer existence and size
 * checks until the first read or size query.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_open_reader(FileSystemHandle handle,
                                                     const char* path_ptr,
                                                     uint32_t path_len,
                                                     uint64_t file_size,
                                                     FileSystemReaderHandle* out_reader_ptr);

/**
 * Read data from the inputstream.
 *
 * @param handle The inputstream instance.
 * @param offset The start position of the file.
 * @param nbytes The number of bytes to read
 * @param out_data The buffer to read bytes into.
 *                 The `out_data` must be allocated by caller, the allocated size must GE `nbytes`.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_reader_readat(FileSystemReaderHandle handle,
                                                       uint64_t offset,
                                                       uint64_t nbytes,
                                                       uint8_t* out_data);

typedef void (*LoonFileSystemReadAsyncCallback)(void* user_data, LoonFFIResult result, uint64_t bytes_read);

/**
 * Check whether the reader supports non-blocking read-at.
 *
 * @param handle The inputstream instance.
 * @param out_supported Set to true when readat_async is supported.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_reader_supports_async(FileSystemReaderHandle handle, bool* out_supported);

/**
 * Read data asynchronously from the inputstream.
 *
 * The callback is invoked exactly once after a successful async submission; it may be invoked before this
 * function returns if the underlying future is already complete or if registering its callback failed after
 * accepting the read. In that failure path the function waits for the accepted read before invoking the callback.
 * The caller owns any error message in the
 * callback result and must release it with loon_ffi_free_result. out_data must remain valid and writable
 * until the callback is invoked.
 *
 * @param handle The inputstream instance.
 * @param offset The start position of the file.
 * @param nbytes The number of bytes to read.
 * @param out_data The buffer to read bytes into.
 * @param should_exact_read Request Talon's exact-range policy for this call. The reader
 *                          applies its configured routing policy. Other readers use ordinary async reads.
 * @param callback Completion callback.
 * @param user_data Opaque caller data passed to callback.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_reader_readat_async(FileSystemReaderHandle handle,
                                                             uint64_t offset,
                                                             uint64_t nbytes,
                                                             uint8_t* out_data,
                                                             bool should_exact_read,
                                                             LoonFileSystemReadAsyncCallback callback,
                                                             void* user_data);

/**
 * Close the inputstream.
 *
 * @param handle The inputstream instance.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_reader_close(FileSystemReaderHandle handle);

/**
 * Destroy the inputstream.
 *
 * @param handle The inputstream instance.
 */
FFI_EXPORT void loon_filesystem_reader_destroy(FileSystemReaderHandle handle);

/**
 * Get file statistics including size and metadata.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file.
 * @param path_len The length of the path.
 * @param out_size The output file size.
 * @param out_meta_array The output metadata array (caller must free using loon_filesystem_free_meta_array).
 * @param out_meta_count The output metadata count.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_get_file_stats(FileSystemHandle handle,
                                                        const char* path_ptr,
                                                        uint32_t path_len,
                                                        uint64_t* out_size,
                                                        LoonFileSystemMeta** out_meta_array,
                                                        uint32_t* out_meta_count);

/**
 * Free metadata array returned by loon_filesystem_get_file_stats.
 *
 * @param meta_array The metadata array to free.
 * @param meta_count The number of metadata entries in the array.
 */
FFI_EXPORT void loon_filesystem_free_meta_array(LoonFileSystemMeta* meta_array, uint32_t meta_count);

/**
 * Read entire file content into memory.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file.
 * @param path_len The length of the path.
 * @param out_data The output buffer containing file data (caller must free).
 * @param out_size The output size of the data.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_read_file_all(
    FileSystemHandle handle, const char* path_ptr, uint32_t path_len, uint8_t** out_data, uint64_t* out_size);

/**
 * Write data to a file with optional metadata.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file to write.
 * @param path_len The length of the path.
 * @param data The data to write.
 * @param data_size The size of the data.
 * @param meta_array The metadata array (optional, can be NULL if meta_count is 0).
 * @param meta_count The number of metadata pairs.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_write_file(FileSystemHandle handle,
                                                    const char* path_ptr,
                                                    uint32_t path_len,
                                                    const uint8_t* data,
                                                    uint64_t data_size,
                                                    const LoonFileSystemMeta* meta_array,
                                                    uint32_t meta_count);

/**
 * Delete a file.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the file to delete.
 * @param path_len The length of the path.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_delete_file(FileSystemHandle handle, const char* path_ptr, uint32_t path_len);

/**
 * Get path information (existence, type, timestamps).
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path to check.
 * @param path_len The length of the path.
 * @param out_exists Output flag indicating if path exists.
 * @param out_is_dir Output flag indicating if path is a directory (can be NULL).
 * @param out_mtime_ns Output modification time in nanoseconds (can be NULL).
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_get_path_info(FileSystemHandle handle,
                                                       const char* path_ptr,
                                                       uint32_t path_len,
                                                       bool* out_exists,
                                                       bool* out_is_dir,
                                                       int64_t* out_mtime_ns);

/**
 * Create a directory.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the directory to create.
 * @param path_len The length of the path.
 * @param recursive If true, create parent directories as needed.
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_create_dir(FileSystemHandle handle,
                                                    const char* path_ptr,
                                                    uint32_t path_len,
                                                    bool recursive);

/**
 * List directory contents.
 *
 * @param handle The filesystem instance.
 * @param path_ptr The path of the directory to list.
 * @param path_len The length of the path (zero lists the filesystem root).
 * @param recursive If true, list recursively.
 * @param out_list Output file info list (caller must free using loon_filesystem_free_file_info_list).
 * @return result of FFI
 */
FFI_EXPORT LoonFFIResult loon_filesystem_list_dir(
    FileSystemHandle handle, const char* path_ptr, uint32_t path_len, bool recursive, LoonFileInfoList* out_list);

/**
 * Free file info list returned by loon_filesystem_list_dir.
 *
 * @param list The file info list to free.
 */
FFI_EXPORT void loon_filesystem_free_file_info_list(LoonFileInfoList* list);

#endif  // LOON_FILESYSTEM_C

#ifdef __cplusplus
}
#endif
