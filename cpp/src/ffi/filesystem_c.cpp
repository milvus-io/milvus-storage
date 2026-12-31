// Copyright 2024 Zilliz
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
#include "milvus-storage/ffi_filesystem_c.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include <cerrno>

#include <arrow/filesystem/filesystem.h>
#include <arrow/util/io_util.h>
#include <arrow/util/key_value_metadata.h>
#include <fmt/format.h>

#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"
#include "milvus-storage/filesystem/upload_conditional.h"
#include "milvus-storage/properties.h"

using namespace milvus_storage::api;
using namespace milvus_storage;

LoonFFIResult loon_filesystem_get(const ::LoonProperties* properties,
                                  const char* path,
                                  uint32_t path_len,
                                  FileSystemHandle* out_handle) {
  try {
    if (!properties || !out_handle) {
      RETURN_ERROR(LOON_INVALID_ARGS, "properties and out_handle must not be null");
    }

    std::shared_ptr<const milvus_storage::api::Properties> properties_map;
    auto opt = ConvertFFIProperties(properties_map, properties);
    if (opt != std::nullopt) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, "Failed to parse properties [", opt->c_str(), "]");
    }

    std::string path_str;
    if (path && path_len > 0) {
      path_str = std::string(path, path_len);
    }

    auto& cache = FilesystemCache::getInstance();
    auto fs_result = cache.get(properties_map, path_str);
    RETURN_ARROW_ERROR_IF(fs_result.status(), LOON_ARROW_ERROR, fs_result.status().ToString());

    auto fs_wrapper = std::make_unique<FileSystemWrapper>(fs_result.ValueOrDie());
    *out_handle = reinterpret_cast<FileSystemHandle>(fs_wrapper.release());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_evict(const ::LoonProperties* properties, const char* path, uint32_t path_len) {
  try {
    if (properties == nullptr || (path == nullptr && path_len != 0)) {
      RETURN_ERROR(LOON_INVALID_ARGS, "properties must not be null and a non-empty path requires a pointer");
    }
    std::shared_ptr<const api::Properties> properties_map;
    const auto error = ConvertFFIProperties(properties_map, properties);
    if (error.has_value()) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, "Failed to parse properties [", *error, "]");
    }
    const std::string path_str = path_len == 0 ? std::string() : std::string(path, path_len);
    const auto status = FilesystemCache::getInstance().evict(properties_map, path_str);
    RETURN_ARROW_ERROR_IF(status, LOON_ARROW_ERROR, status.ToString());
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

void loon_filesystem_destroy(FileSystemHandle handle) {
  if (handle) {
    auto* wrapper = reinterpret_cast<FileSystemWrapper*>(handle);
    delete wrapper;
  }
}

void loon_close_filesystems() {
  auto& fs_cache = milvus_storage::FilesystemCache::getInstance();
  fs_cache.clean();
}

LoonFFIResult loon_filesystem_open_writer(FileSystemHandle handle,
                                          const char* path_ptr,
                                          uint32_t path_len,
                                          const LoonFileSystemMeta* meta_array,
                                          uint32_t num_of_meta,
                                          bool conditional,
                                          FileSystemWriterHandle* out_writer_ptr) {
  try {
    // Note: fs.open.fail fault injection is in FileSystemProxy::OpenOutputStream
    if (!handle || !path_ptr || path_len == 0 || !out_writer_ptr) {
      RETURN_ERROR(LOON_INVALID_ARGS,
                   "Invalid arguments: handle, path_ptr, path_len, and out_writer_ptr must not be null");
    }

    if (num_of_meta > 0 && !meta_array) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: meta_array must not be null if current num_of_meta > 0");
    }

    // build metadata if passed
    std::shared_ptr<arrow::KeyValueMetadata> metadatas = nullptr;
    if (num_of_meta > 0) {
      std::vector<std::string> keys(num_of_meta);
      std::vector<std::string> values(num_of_meta);
      for (size_t i = 0; i < num_of_meta; i++) {
        if (!meta_array[i].key || !meta_array[i].value) {
          RETURN_ERROR(LOON_INVALID_ARGS, "The meta_array[", i, "].key or value is nullptr");
        }
        keys[i] = std::string(meta_array[i].key);
        values[i] = std::string(meta_array[i].value);
      }

      metadatas = arrow::KeyValueMetadata::Make(keys, values);
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(reinterpret_cast<const char*>(path_ptr), path_len);

    arrow::Result<std::shared_ptr<arrow::io::OutputStream>> output_stream_result;
    if (conditional) {
      auto conditional_fs = std::dynamic_pointer_cast<milvus_storage::UploadConditional>(fs);
      if (!conditional_fs) {
        RETURN_ERROR(LOON_NOT_SUPPORT, "Filesystem does not support conditional write, [type=", fs->type_name(),
                     ", path=", path, "]");
      }
      output_stream_result = conditional_fs->OpenConditionalOutputStream(path, metadatas);
    } else {
      output_stream_result = fs->OpenOutputStream(path, metadatas);
    }

    RETURN_ARROW_ERROR_IF(output_stream_result.status(), LOON_ARROW_ERROR, output_stream_result.status().ToString());

    auto output_stream = output_stream_result.ValueOrDie();
    auto wrapper = std::make_unique<OutputStreamWrapper>(output_stream);
    *out_writer_ptr = reinterpret_cast<FileSystemWriterHandle>(wrapper.release());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_writer_write(FileSystemWriterHandle handle, const uint8_t* data, uint64_t size) {
  try {
    if (!handle || !data || size == 0) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, data, and size must not be null");
    }

    auto output_stream = reinterpret_cast<OutputStreamWrapper*>(handle)->get();
    auto write_status = output_stream->Write(data, size);
    RETURN_ARROW_ERROR_IF(write_status, LOON_ARROW_ERROR, write_status.ToString());
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_writer_flush(FileSystemWriterHandle handle) {
  try {
    if (!handle) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle must not be null");
    }

    auto output_stream = reinterpret_cast<OutputStreamWrapper*>(handle)->get();
    auto flush_result = output_stream->Flush();
    RETURN_ARROW_ERROR_IF(flush_result, LOON_ARROW_ERROR, flush_result.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_writer_close(FileSystemWriterHandle handle) {
  try {
    if (!handle) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle must not be null");
    }

    auto output_stream = reinterpret_cast<OutputStreamWrapper*>(handle)->get();
    auto close_result = output_stream->Close();
    RETURN_ARROW_ERROR_IF(close_result, LOON_ARROW_ERROR, close_result.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
  RETURN_UNREACHABLE();
}

extern "C" LoonFFIResult loon_filesystem_writer_abort(FileSystemWriterHandle handle) {
  try {
    if (!handle) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle must not be null");
    }

    auto output_stream = reinterpret_cast<OutputStreamWrapper*>(handle)->get();
    auto abort_result = output_stream->Abort();
    RETURN_ARROW_ERROR_IF(abort_result, LOON_ARROW_ERROR, abort_result.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
  RETURN_UNREACHABLE();
}

void loon_filesystem_writer_destroy(FileSystemWriterHandle handle) {
  if (handle) {
    auto* wrapper = reinterpret_cast<OutputStreamWrapper*>(handle);
    delete wrapper;
  }
}

LoonFFIResult loon_filesystem_get_file_info(FileSystemHandle handle,
                                            const char* path_ptr,
                                            uint32_t path_len,
                                            uint64_t* out_size) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_size) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr, path_len, and out_size must not be null");
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(reinterpret_cast<const char*>(path_ptr), path_len);
    auto info_result = fs->GetFileInfo(path);
    RETURN_ARROW_ERROR_IF(info_result.status(), LOON_ARROW_ERROR, "Fail to get file info, [path=", path,
                          "] details: ", info_result.status().ToString());

    auto info = info_result.ValueOrDie();
    if (info.type() == arrow::fs::FileType::NotFound) {
      RETURN_ERROR(LOON_FILE_NOT_FOUND, "File not found: ", path);
    }
    *out_size = static_cast<uint64_t>(info.size());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_get_object_info(FileSystemHandle handle,
                                              const char* path_ptr,
                                              uint32_t path_len,
                                              uint64_t* out_size,
                                              int64_t* out_mtime_ns,
                                              bool* out_is_dir) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_size || !out_mtime_ns || !out_is_dir) {
      RETURN_ERROR(LOON_INVALID_ARGS,
                   "Invalid arguments: handle, path_ptr, path_len, out_size, out_mtime_ns, and out_is_dir must not "
                   "be null");
    }

    *out_size = 0;
    *out_mtime_ns = 0;
    *out_is_dir = false;

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);
    auto info_result = fs->GetFileInfo(path);
    if (!info_result.ok()) {
      RETURN_ARROW_ERROR(info_result.status(), LOON_ARROW_ERROR, "Fail to get object info, [path=", path,
                         "] details: ", info_result.status().ToString());
    }

    const auto& info = info_result.ValueOrDie();
    if (info.type() == arrow::fs::FileType::NotFound) {
      RETURN_ERROR(LOON_FILE_NOT_FOUND, "File not found: ", path);
    }

    *out_is_dir = info.type() == arrow::fs::FileType::Directory;
    if (!*out_is_dir && (info.type() != arrow::fs::FileType::File || info.size() < 0)) {
      RETURN_ERROR(LOON_NOT_SUPPORT, "Unsupported filesystem entry or unknown size, [path=", path,
                   ", type=", info.type(), ", size=", info.size(), "]");
    }
    *out_size = *out_is_dir ? 0 : static_cast<uint64_t>(info.size());
    auto mtime = info.mtime();
    if (mtime.time_since_epoch().count() > 0) {
      *out_mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mtime.time_since_epoch()).count();
    }

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_read_file(FileSystemHandle handle,
                                        const char* path_ptr,
                                        uint32_t path_len,
                                        uint64_t offset,
                                        uint64_t nbytes,
                                        uint8_t* out_data) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_data || nbytes == 0) {
      RETURN_ERROR(LOON_INVALID_ARGS,
                   "Invalid arguments: handle, path_ptr, path_len, out_data, and nbytes must not be null");
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(reinterpret_cast<const char*>(path_ptr), path_len);

    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> input_file_result;
    std::shared_ptr<arrow::io::RandomAccessFile> input_file;

    arrow::Result<int64_t> read_result;
    int64_t read_size = 0;

    input_file_result = fs->OpenInputFile(path);
    if (!input_file_result.ok()) {
      RETURN_ARROW_ERROR(input_file_result.status(), LOON_ARROW_ERROR, "Fail to open input stream, [path=", path,
                         "] details: ", input_file_result.status().ToString());
    }

    input_file = input_file_result.ValueOrDie();

    read_result = input_file->ReadAt(offset, nbytes, out_data);
    if (!read_result.ok()) {
      // won't fail, no need check
      (void)input_file->Close();
      RETURN_ARROW_ERROR(read_result.status(), LOON_ARROW_ERROR, "Fail to read object data, [path=", path,
                         ", offset=", offset, ", size=", nbytes, "] details: ", read_result.status().ToString());
    }

    read_size = read_result.ValueOrDie();

    if (read_size != nbytes) {
      (void)input_file->Close();
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Read size mismatch, expected size=", nbytes, ", actual size=", read_size,
                   ", [path=", path, ", offset=", offset, "]");
    }

    // close the inputstream
    auto close_result = input_file->Close();
    RETURN_ARROW_ERROR_IF(close_result, LOON_ARROW_ERROR,
                          "Fail to close inputstream, details: ", close_result.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_open_reader(FileSystemHandle handle,
                                          const char* path_ptr,
                                          uint32_t path_len,
                                          uint64_t file_size,
                                          FileSystemReaderHandle* out_reader_ptr) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_reader_ptr) {
      RETURN_ERROR(LOON_INVALID_ARGS,
                   "Invalid arguments: handle, path_ptr, path_len, and out_reader_ptr must not be null");
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(reinterpret_cast<const char*>(path_ptr), path_len);

    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> input_file_result;
    if (file_size > 0) {
      arrow::fs::FileInfo info;
      info.set_path(path);
      info.set_type(arrow::fs::FileType::File);
      info.set_size(static_cast<int64_t>(file_size));
      input_file_result = fs->OpenInputFile(info);
    } else {
      input_file_result = fs->OpenInputFile(path);
    }
    if (!input_file_result.ok()) {
      RETURN_ARROW_ERROR(input_file_result.status(), LOON_ARROW_ERROR, input_file_result.status().ToString());
    }

    auto input_file = input_file_result.ValueOrDie();

    auto wrapper = std::make_unique<RandomAccessFileWrapper>(input_file);
    *out_reader_ptr = reinterpret_cast<FileSystemReaderHandle>(wrapper.release());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_reader_readat(FileSystemReaderHandle handle,
                                            uint64_t offset,
                                            uint64_t nbytes,
                                            uint8_t* out_data) {
  try {
    if (!handle || !out_data || nbytes == 0) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, out_data, and nbytes must not be null");
    }

    auto input_file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
    auto read_result = input_file->ReadAt(offset, nbytes, out_data);
    RETURN_ARROW_ERROR_IF(read_result.status(), LOON_ARROW_ERROR, "Fail to read object data, [offset=", offset,
                          ", size=", nbytes, "] details: ", read_result.status().ToString());

    auto read_size = read_result.ValueOrDie();
    if (read_size != nbytes) {
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Read size mismatch, expected size=", nbytes, ", actual size=", read_size,
                   ", [offset=", offset, "]");
    }

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

// Reference mode requires the file to keep each ReadAt buffer immutable and
// valid after Close until its last reference is released on any thread.
extern "C" LoonFFIResult loon_filesystem_reader_check_buffer_reference(void* reader) {
  try {
    if (!reader) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Null reader for buffer references");
    }
    if (!static_cast<RandomAccessFileWrapper*>(reader)->get()->supports_zero_copy()) {
      RETURN_ERROR(LOON_NOT_SUPPORT, "Vortex buffer references require a zero-copy input file");
    }
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  } catch (...) {
    RETURN_EXCEPTION("Unknown exception checking buffer reference support");
  }
}

extern "C" LoonFFIResult loon_filesystem_reader_read_buffer(
    void* reader, uint64_t offset, uint64_t nbytes, const uint8_t** data, void** owner) {
  try {
    if (!reader || !data || !owner || nbytes == 0 || offset > INT64_MAX || nbytes > INT64_MAX - offset) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid buffer read arguments");
    }
    const auto file = static_cast<RandomAccessFileWrapper*>(reader)->get();
    auto result = file->ReadAt(offset, nbytes);
    RETURN_ARROW_ERROR_IF(result.status(), LOON_ARROW_ERROR, "Failed to read buffer at ", offset, " length ", nbytes,
                          ": ", result.status().ToString());
    auto buffer = std::move(result).ValueOrDie();
    if (!buffer || !buffer->is_cpu() || !buffer->data() || buffer->size() != static_cast<int64_t>(nbytes)) {
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Invalid read buffer at ", offset, " expected ", nbytes, " bytes");
    }
    auto* retained = new std::shared_ptr<arrow::Buffer>(std::move(buffer));
    *data = (*retained)->data();
    *owner = retained;
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  } catch (...) {
    RETURN_EXCEPTION("Unknown exception reading an Arrow buffer");
  }
}

extern "C" void loon_filesystem_release_buffer(void* owner) noexcept {
  delete static_cast<std::shared_ptr<arrow::Buffer>*>(owner);
}

// Internal read policy hook. The Rust owner keeps the handle alive during the transition.
extern "C" bool loon_filesystem_reader_control_talon(FileSystemReaderHandle handle, bool enable) noexcept {
  auto input_file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
  return talon::internal::ControlTalonForFile(input_file.get(), enable);
}

extern "C" LoonFFIResult loon_filesystem_reader_get_size(FileSystemReaderHandle handle, uint64_t* out_size) {
  try {
    if (!handle || !out_size) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments to reader get size");
    }
    auto file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
    auto size = file->GetSize();
    RETURN_ARROW_ERROR_IF(size.status(), LOON_ARROW_ERROR, size.status().ToString());
    if (*size < 0) {
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Negative file size");
    }
    *out_size = static_cast<uint64_t>(*size);
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

using LoonFileSystemGetSizeAsyncCallback = void (*)(void*, LoonFFIResult, uint64_t);

extern "C" LoonFFIResult loon_filesystem_reader_get_size_async(FileSystemReaderHandle handle,
                                                               LoonFileSystemGetSizeAsyncCallback callback,
                                                               void* user_data) {
  try {
    if (!handle || !callback) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments to async reader get size");
    }
    auto file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
    auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(file.get());
    if (!native) {
      RETURN_ERROR(LOON_NOT_SUPPORT, "Reader does not support async get size");
    }
    native->GetSizeAsync().AddCallback([file, callback, user_data](const arrow::Result<int64_t>& size) mutable {
      // The waiting Rust task still owns its reader until callback wakes it.
      file.reset();
      if (!size.ok()) {
        auto code = FFIErrorCodeFromExtendStatus(size.status(), LOON_ARROW_ERROR);
        callback(user_data, CreateFFIResult(code, size.status().ToString()), 0);
      } else if (*size < 0) {
        callback(user_data, CreateFFIResult(LOON_LOGICAL_ERROR, "Negative file size"), 0);
      } else {
        callback(user_data, LoonFFIResult{LOON_SUCCESS, nullptr}, static_cast<uint64_t>(*size));
      }
    });
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}

LoonFFIResult loon_filesystem_reader_supports_async(FileSystemReaderHandle handle, bool* out_supported) {
  try {
    if (!handle || !out_supported) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle and out_supported must not be null");
    }

    auto input_file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
    *out_supported = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(input_file.get()) != nullptr;

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_reader_readat_async(FileSystemReaderHandle handle,
                                                  uint64_t offset,
                                                  uint64_t nbytes,
                                                  uint8_t* out_data,
                                                  bool should_exact_read,
                                                  LoonFileSystemReadAsyncCallback callback,
                                                  void* user_data) {
  try {
    if (!handle || !out_data || nbytes == 0 || !callback) {
      RETURN_ERROR(LOON_INVALID_ARGS,
                   "Invalid arguments: handle, out_data, and callback must not be null; nbytes must be non-zero");
    }

    auto input_file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
    auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(input_file.get());
    if (!async_file) {
      RETURN_ERROR(LOON_NOT_SUPPORT, "Reader does not support async read-at");
    }

    auto* talon_file = should_exact_read ? dynamic_cast<talon::internal::TalonInputFile*>(async_file) : nullptr;
    auto future = talon_file ? talon_file->ReadExactAtAsync(offset, nbytes, out_data)
                             : async_file->ReadAtAsyncInto(offset, nbytes, out_data);
    future.AddCallback(
        [input_file, callback, user_data, nbytes, offset](const arrow::Result<int64_t>& read_result) mutable {
          (void)input_file;
          if (read_result.ok()) {
            auto bytes_read = read_result.ValueOrDie();
            if (bytes_read != nbytes) {
              auto result = CreateFFIResult(LOON_LOGICAL_ERROR, "Read size mismatch, expected size=", nbytes,
                                            ", actual size=", bytes_read, ", [offset=", offset, "]");
              callback(user_data, result, 0);
              return;
            }

            callback(user_data, LoonFFIResult{LOON_SUCCESS, nullptr}, static_cast<uint64_t>(bytes_read));
            return;
          }

          auto status = read_result.status();
          auto result = CreateFFIResult(FFIErrorCodeFromExtendStatus(status, LOON_ARROW_ERROR),
                                        "Fail to read object data asynchronously, details: ", status.ToString());
          callback(user_data, result, 0);
          return;
        });

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

/**
 * Close the inputstream.
 *
 * @param handle The inputstream instance.
 * @return result of FFI
 */
LoonFFIResult loon_filesystem_reader_close(FileSystemReaderHandle handle) {
  try {
    if (!handle) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle must not be null");
    }

    auto input_file = reinterpret_cast<RandomAccessFileWrapper*>(handle)->get();
    auto close_result = input_file->Close();
    RETURN_ARROW_ERROR_IF(close_result, LOON_ARROW_ERROR,
                          "Fail to close inputstream, details: ", close_result.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

void loon_filesystem_reader_destroy(FileSystemReaderHandle handle) {
  if (handle) {
    auto* wrapper = reinterpret_cast<RandomAccessFileWrapper*>(handle);
    delete wrapper;
  }
}

LoonFFIResult loon_filesystem_get_file_stats(FileSystemHandle handle,
                                             const char* path_ptr,
                                             uint32_t path_len,
                                             uint64_t* out_size,
                                             LoonFileSystemMeta** out_meta_array,
                                             uint32_t* out_meta_count) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_size) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr, path_len, and out_size must not be null");
    }

    // Initialize outputs
    *out_size = 0;
    if (out_meta_array) {
      *out_meta_array = nullptr;
    }
    if (out_meta_count) {
      *out_meta_count = 0;
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Open input file to read size and metadata
    auto input_result = fs->OpenInputFile(path);
    if (!input_result.ok()) {
      RETURN_ARROW_ERROR(input_result.status(), LOON_ARROW_ERROR,
                         "Failed to open input file: ", input_result.status().ToString());
    }
    auto input_file = input_result.ValueOrDie();

    // Get file size
    auto size_result = input_file->GetSize();
    if (!size_result.ok()) {
      (void)input_file->Close();
      RETURN_ARROW_ERROR(size_result.status(), LOON_ARROW_ERROR,
                         "Failed to get file size: ", size_result.status().ToString());
    }
    *out_size = static_cast<uint64_t>(size_result.ValueOrDie());

    // Read metadata if requested
    if (out_meta_array && out_meta_count) {
      auto metadata_result = input_file->ReadMetadata();
      if (!metadata_result.ok()) {
        (void)input_file->Close();
        RETURN_ARROW_ERROR(metadata_result.status(), LOON_ARROW_ERROR,
                           "Failed to read metadata: ", metadata_result.status().ToString());
      }
      auto metadata = metadata_result.ValueOrDie();
      if (metadata && metadata->size() > 0) {
        const auto& keys = metadata->keys();
        const auto& values = metadata->values();
        auto count = static_cast<uint32_t>(keys.size());

        // Allocate array of LoonFileSystemMeta structs
        *out_meta_array = static_cast<LoonFileSystemMeta*>(malloc(count * sizeof(LoonFileSystemMeta)));

        if (!*out_meta_array) {
          (void)input_file->Close();
          RETURN_ERROR(LOON_LOGICAL_ERROR, "Failed to allocate memory for metadata array");
        }

        // Initialize all pointers to nullptr
        for (uint32_t i = 0; i < count; i++) {
          (*out_meta_array)[i].key = nullptr;
          (*out_meta_array)[i].value = nullptr;
        }

        // Copy key-value pairs
        for (uint32_t i = 0; i < count; i++) {
          (*out_meta_array)[i].key = strdup(keys[i].c_str());
          (*out_meta_array)[i].value = strdup(values[i].c_str());

          if (!(*out_meta_array)[i].key || !(*out_meta_array)[i].value) {
            // Clean up on error
            for (uint32_t j = 0; j <= i; j++) {
              if ((*out_meta_array)[j].key) {
                free((*out_meta_array)[j].key);
              }
              if ((*out_meta_array)[j].value) {
                free((*out_meta_array)[j].value);
              }
            }
            free(*out_meta_array);
            *out_meta_array = nullptr;
            (void)input_file->Close();
            RETURN_ERROR(LOON_LOGICAL_ERROR, "Failed to duplicate metadata strings");
          }
        }

        *out_meta_count = count;
      }
    }

    auto close_result = input_file->Close();
    RETURN_ARROW_ERROR_IF(close_result, LOON_ARROW_ERROR, "Failed to close input file: ", close_result.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    // Clean up on error
    if (out_size) {
      *out_size = 0;
    }
    if (out_meta_array && *out_meta_array) {
      for (uint32_t i = 0; i < (out_meta_count && *out_meta_count ? *out_meta_count : 0); i++) {
        if ((*out_meta_array)[i].key) {
          free((*out_meta_array)[i].key);
        }
        if ((*out_meta_array)[i].value) {
          free((*out_meta_array)[i].value);
        }
      }
      free(*out_meta_array);
      *out_meta_array = nullptr;
    }
    if (out_meta_count) {
      *out_meta_count = 0;
    }
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

void loon_filesystem_free_meta_array(LoonFileSystemMeta* meta_array, uint32_t meta_count) {
  if (!meta_array) {
    return;
  }

  // Free each key and value string
  for (uint32_t i = 0; i < meta_count; i++) {
    if (meta_array[i].key) {
      free(meta_array[i].key);
    }
    if (meta_array[i].value) {
      free(meta_array[i].value);
    }
  }

  // Free the array itself
  free(meta_array);
}

LoonFFIResult loon_filesystem_read_file_all(
    FileSystemHandle handle, const char* path_ptr, uint32_t path_len, uint8_t** out_data, uint64_t* out_size) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_data || !out_size) {
      RETURN_ERROR(LOON_INVALID_ARGS,
                   "Invalid arguments: handle, path_ptr, path_len, out_data, and out_size must not be null");
    }

    *out_data = nullptr;
    *out_size = 0;

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Open input file
    auto input_result = fs->OpenInputFile(path);
    if (!input_result.ok()) {
      RETURN_ARROW_ERROR(input_result.status(), LOON_ARROW_ERROR,
                         "Failed to open input file: ", input_result.status().ToString());
    }
    auto input_file = input_result.ValueOrDie();

    // Get file size
    auto size_result = input_file->GetSize();
    if (!size_result.ok()) {
      (void)input_file->Close();
      RETURN_ARROW_ERROR(size_result.status(), LOON_ARROW_ERROR,
                         "Failed to get file size: ", size_result.status().ToString());
    }
    auto file_size = size_result.ValueOrDie();

    // Allocate memory for file content
    *out_size = static_cast<uint64_t>(file_size);
    *out_data = static_cast<uint8_t*>(malloc(file_size));
    if (!*out_data) {
      *out_size = 0;
      (void)input_file->Close();
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Failed to allocate memory for file data");
    }

    auto read_result = input_file->Read(static_cast<int64_t>(file_size));
    if (!read_result.ok()) {
      free(*out_data);
      *out_data = nullptr;
      *out_size = 0;
      (void)input_file->Close();
      RETURN_ARROW_ERROR(read_result.status(), LOON_ARROW_ERROR,
                         "Failed to read file: ", read_result.status().ToString());
    }
    auto buffer = read_result.ValueOrDie();

    // Copy data to output
    std::memcpy(*out_data, buffer->data(), file_size);

    auto close_result = input_file->Close();
    if (!close_result.ok()) {
      free(*out_data);
      *out_data = nullptr;
      *out_size = 0;
      RETURN_ARROW_ERROR(close_result, LOON_ARROW_ERROR, "Failed to close input file: ", close_result.ToString());
    }

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    if (out_data && *out_data) {
      free(*out_data);
      *out_data = nullptr;
    }
    if (out_size) {
      *out_size = 0;
    }
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_write_file(FileSystemHandle handle,
                                         const char* path_ptr,
                                         uint32_t path_len,
                                         const uint8_t* data,
                                         uint64_t data_size,
                                         const LoonFileSystemMeta* meta_array,
                                         uint32_t meta_count) {
  try {
    if (!handle || !path_ptr || path_len == 0) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr, and path_len must not be null");
    }

    if (data_size > 0 && !data) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Data cannot be null if data_size > 0");
    }

    if (meta_count > 0 && !meta_array) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Metadata array must not be null if meta_count > 0");
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Build metadata if provided
    std::shared_ptr<const arrow::KeyValueMetadata> metadata = nullptr;
    if (meta_count > 0) {
      std::vector<std::string> keys(meta_count);
      std::vector<std::string> values(meta_count);
      for (uint32_t i = 0; i < meta_count; i++) {
        if (!meta_array[i].key || !meta_array[i].value) {
          RETURN_ERROR(LOON_INVALID_ARGS, "Metadata key or value is null at index ", i);
        }
        keys[i] = std::string(meta_array[i].key);
        values[i] = std::string(meta_array[i].value);
      }
      metadata = arrow::KeyValueMetadata::Make(keys, values);
    }

    // Open output stream
    auto stream_result = fs->OpenOutputStream(path, metadata);
    RETURN_ARROW_ERROR_IF(stream_result.status(), LOON_ARROW_ERROR,
                          "Failed to open output stream: ", stream_result.status().ToString());
    auto output_stream = stream_result.ValueOrDie();

    // Write data
    if (data_size > 0) {
      auto write_status = output_stream->Write(data, data_size);
      if (!write_status.ok()) {
        (void)output_stream->Close();  // Try to close, ignore errors
        RETURN_ARROW_ERROR(write_status, LOON_ARROW_ERROR, "Failed to write data: ", write_status.ToString());
      }
    }

    // Close the stream
    auto close_status = output_stream->Close();
    RETURN_ARROW_ERROR_IF(close_status, LOON_ARROW_ERROR, "Failed to close output stream: ", close_status.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_delete_file(FileSystemHandle handle, const char* path_ptr, uint32_t path_len) {
  try {
    if (!handle || !path_ptr || path_len == 0) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr, and path_len must not be null");
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Verify file exists before deletion
    auto file_info_result = fs->GetFileInfo(path);
    RETURN_ARROW_ERROR_IF(file_info_result.status(), LOON_ARROW_ERROR,
                          "Failed to get file info: ", file_info_result.status().ToString());
    auto file_info = file_info_result.ValueOrDie();

    if (file_info.type() == arrow::fs::FileType::NotFound) {
      RETURN_ERROR(LOON_FILE_NOT_FOUND, "File not found: ", path);
    }

    if (file_info.type() != arrow::fs::FileType::File) {
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Path is not a file: ", path);
    }

    // Delete the file
    auto delete_status = fs->DeleteFile(path);
    RETURN_ARROW_ERROR_IF(delete_status, LOON_ARROW_ERROR, "Failed to delete file: ", delete_status.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_get_path_info(FileSystemHandle handle,
                                            const char* path_ptr,
                                            uint32_t path_len,
                                            bool* out_exists,
                                            bool* out_is_dir,
                                            int64_t* out_mtime_ns) {
  try {
    if (!handle || !path_ptr || path_len == 0 || !out_exists) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr, path_len, and out_exists must not be null");
    }

    // Initialize outputs
    *out_exists = false;
    if (out_is_dir) {
      *out_is_dir = false;
    }
    if (out_mtime_ns) {
      *out_mtime_ns = 0;
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Get file info
    auto file_info_result = fs->GetFileInfo(path);
    RETURN_ARROW_ERROR_IF(file_info_result.status(), LOON_ARROW_ERROR,
                          "Failed to get file info: ", file_info_result.status().ToString());

    auto file_info = file_info_result.ValueOrDie();

    // Check if path exists
    if (file_info.type() == arrow::fs::FileType::NotFound) {
      RETURN_ERROR(LOON_FILE_NOT_FOUND, "File not found: ", path);
    }

    // Path exists
    *out_exists = true;

    // Check if it's a directory
    if (out_is_dir) {
      *out_is_dir = (file_info.type() == arrow::fs::FileType::Directory);
    }

    // Get modification time
    if (out_mtime_ns) {
      auto mtime = file_info.mtime();
      if (mtime.time_since_epoch().count() > 0) {
        auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mtime.time_since_epoch());
        *out_mtime_ns = duration_ns.count();
      }
    }

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    if (out_exists) {
      *out_exists = false;
    }
    if (out_is_dir) {
      *out_is_dir = false;
    }
    if (out_mtime_ns) {
      *out_mtime_ns = 0;
    }
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

LoonFFIResult loon_filesystem_create_dir(FileSystemHandle handle,
                                         const char* path_ptr,
                                         uint32_t path_len,
                                         bool recursive) {
  try {
    if (!handle || !path_ptr || path_len == 0) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr, and path_len must not be null");
    }

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Create directory
    auto create_status = fs->CreateDir(path, recursive);
    RETURN_ARROW_ERROR_IF(create_status, LOON_ARROW_ERROR, "Failed to create directory: ", create_status.ToString());

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}

void loon_filesystem_free_file_info_list(LoonFileInfoList* list) {
  if (!list) {
    return;
  }
  if (list->entries) {
    for (uint32_t i = 0; i < list->count; i++) {
      if (list->entries[i].path) {
        free(list->entries[i].path);
      }
    }
    free(list->entries);
    list->entries = nullptr;
  }
  list->count = 0;
}

LoonFFIResult loon_filesystem_list_dir(
    FileSystemHandle handle, const char* path_ptr, uint32_t path_len, bool recursive, LoonFileInfoList* out_list) {
  try {
    if (!handle || !path_ptr || !out_list) {
      RETURN_ERROR(LOON_INVALID_ARGS, "Invalid arguments: handle, path_ptr and out_list must not be null");
    }

    // Initialize output
    out_list->entries = nullptr;
    out_list->count = 0;

    auto fs = reinterpret_cast<FileSystemWrapper*>(handle)->get();
    std::string path(path_ptr, path_len);

    // Create FileSelector
    arrow::fs::FileSelector selector;
    selector.base_dir = path;
    selector.recursive = recursive;
    selector.allow_not_found = false;

    // Get file info list
    auto file_info_result = fs->GetFileInfo(selector);
    if (!file_info_result.ok()) {
      RETURN_ARROW_ERROR(file_info_result.status(), LOON_ARROW_ERROR,
                         "Failed to list directory: ", file_info_result.status().ToString());
    }

    auto file_infos = file_info_result.ValueOrDie();
    auto count = static_cast<uint32_t>(file_infos.size());

    if (count == 0) {
      RETURN_SUCCESS();
    }

    // Allocate entries array
    out_list->entries = static_cast<LoonFileInfo*>(malloc(count * sizeof(LoonFileInfo)));
    if (!out_list->entries) {
      RETURN_ERROR(LOON_LOGICAL_ERROR, "Failed to allocate memory for file info list");
    }

    // Initialize all entries to zero
    memset(out_list->entries, 0, count * sizeof(LoonFileInfo));

    // Fill entries with file info
    for (uint32_t i = 0; i < count; i++) {
      const auto& file_info = file_infos[i];
      if (!file_info.IsDirectory() && (!file_info.IsFile() || file_info.size() < 0)) {
        out_list->count = i;
        loon_filesystem_free_file_info_list(out_list);
        RETURN_ERROR(LOON_NOT_SUPPORT, "Unsupported filesystem entry or unknown size, [path=", file_info.path(),
                     ", type=", file_info.type(), ", size=", file_info.size(), "]");
      }
      LoonFileInfo* entry = &out_list->entries[i];

      // Copy path
      entry->path = strdup(file_info.path().c_str());
      if (!entry->path) {
        // Clean up on error - count reflects how many we've fully initialized
        out_list->count = i;
        loon_filesystem_free_file_info_list(out_list);
        RETURN_ERROR(LOON_LOGICAL_ERROR, "Failed to duplicate path string");
      }

      entry->path_len = static_cast<uint32_t>(file_info.path().length());
      entry->is_dir = (file_info.type() == arrow::fs::FileType::Directory);
      entry->size = entry->is_dir ? 0 : static_cast<uint64_t>(file_info.size());

      auto mtime = file_info.mtime();
      if (mtime.time_since_epoch().count() > 0) {
        auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mtime.time_since_epoch());
        entry->mtime_ns = duration_ns.count();
      } else {
        entry->mtime_ns = 0;
      }
    }

    out_list->count = count;

    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    if (out_list) {
      loon_filesystem_free_file_info_list(out_list);
    }
    RETURN_EXCEPTION(e.what());
  }

  RETURN_UNREACHABLE();
}
