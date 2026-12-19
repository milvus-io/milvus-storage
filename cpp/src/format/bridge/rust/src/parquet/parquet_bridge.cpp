// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

#include "parquet/parquet_bridge.h"

#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>

#include <arrow/c/abi.h>
#include <arrow/c/bridge.h>
#include <arrow/util/compression.h>
#include <arrow/util/key_value_metadata.h>
#include <fmt/format.h>
#include <folly/futures/Promise.h>
#include <parquet/properties.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "runtime/bridge_util.h"

namespace milvus_storage::parquet {

arrow::Result<arrow::io::CacheOptions> ResolveParquetCacheOptions(
    const std::shared_ptr<const api::Properties>& properties) {
  auto cache_options = ::parquet::default_arrow_reader_properties().cache_options();
  const auto hole_size_limit =
      api::GetValueNoError<int64_t>(properties, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT);
  const auto range_size_limit =
      api::GetValueNoError<int64_t>(properties, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT);
  if (hole_size_limit > 0) {
    cache_options.hole_size_limit = hole_size_limit;
  }
  if (range_size_limit > 0) {
    cache_options.range_size_limit = range_size_limit;
  }
  cache_options.lazy = api::GetValueNoError<bool>(properties, PROPERTY_READER_PARQUET_PREBUFFER_LAZY);
  if (cache_options.range_size_limit <= cache_options.hole_size_limit) {
    return arrow::Status::Invalid(fmt::format(
        "{} must be greater than {} for Arrow read-range coalescing. [range_size_limit={}, hole_size_limit={}]",
        PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT,
        cache_options.range_size_limit, cache_options.hole_size_limit));
  }
  return cache_options;
}

namespace {

constexpr int32_t kKeyOk = 0;
constexpr int32_t kKeyGenericError = 1;
constexpr int32_t kKeyNotFound = 4;

struct CppKeyRetrieverContext {
  std::function<std::string(const std::string&)> callback;
};

bool copy_bytes_to_buffer(std::string_view src, uint8_t** out_ptr, size_t* out_len) noexcept {
  if (src.empty()) {
    return true;
  }
  auto* buf = new (std::nothrow) uint8_t[src.size()];
  if (!buf) {
    return false;
  }
  std::memcpy(buf, src.data(), src.size());
  *out_ptr = buf;
  *out_len = src.size();
  return true;
}

int32_t retrieve_key_trampoline(void* ctx_raw,
                                const uint8_t* meta_ptr,
                                size_t meta_len,
                                uint8_t** out_key,
                                size_t* out_len,
                                uint8_t** out_err,
                                size_t* out_err_len) noexcept {
  *out_key = nullptr;
  *out_len = 0;
  *out_err = nullptr;
  *out_err_len = 0;
  try {
    auto* ctx = static_cast<CppKeyRetrieverContext*>(ctx_raw);
    if (!ctx || !ctx->callback) {
      return kKeyGenericError;
    }
    std::string meta(reinterpret_cast<const char*>(meta_ptr), meta_ptr ? meta_len : 0);
    std::string key = ctx->callback(meta);
    if (key.empty()) {
      return kKeyNotFound;
    }
    if (!copy_bytes_to_buffer(key, out_key, out_len)) {
      return kKeyGenericError;
    }
    return kKeyOk;
  } catch (const std::exception& e) {
    const char* what = e.what();
    if (what && *what != '\0') {
      (void)copy_bytes_to_buffer(what, out_err, out_err_len);
    }
    return kKeyGenericError;
  } catch (...) {
    return kKeyGenericError;
  }
}

void free_key_trampoline(uint8_t* key_ptr, size_t /*key_len*/) noexcept { delete[] key_ptr; }

void drop_key_ctx_trampoline(void* ctx_raw) noexcept { delete static_cast<CppKeyRetrieverContext*>(ctx_raw); }

struct PreparedReaderConfig {
  ffi::ParquetReaderConfig config{};
  std::unique_ptr<CppKeyRetrieverContext> key_ctx;

  // Transfers key-retriever context ownership into `config` immediately before
  // handing `config` to Rust (which always adopts and drops it on every exit path).
  ffi::ParquetReaderConfig ReleaseForRust() noexcept {
    if (key_ctx) {
      config.key_retriever_ctx = reinterpret_cast<size_t>(key_ctx.release());
      config.key_retrieve_fn = reinterpret_cast<size_t>(&retrieve_key_trampoline);
      config.key_free_fn = reinterpret_cast<size_t>(&free_key_trampoline);
      config.key_drop_ctx_fn = reinterpret_cast<size_t>(&drop_key_ctx_trampoline);
    }
    return std::move(config);
  }
};

// Construct and UTF-8-validate a rust::Str before any ownership transfer
// (.release()) so invalid native paths return Status::Invalid instead of
// throwing std::invalid_argument past a released context.
arrow::Result<rust::Str> ValidateUtf8Str(const std::string& value, std::string_view label) {
  try {
    return rust::Str(value.data(), value.size());
  } catch (const std::invalid_argument& e) {
    return arrow::Status::Invalid(fmt::format("Invalid UTF-8 {}: {}", label, e.what()));
  }
}

arrow::Result<PreparedReaderConfig> prepare_reader_config(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::shared_ptr<const api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    uint64_t file_size,
    uint64_t footer_size,
    bool disable_talon_before_open) {
  if (file_size > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      footer_size > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return arrow::Status::Invalid("Parquet file or footer size exceeds int64 range");
  }

  ARROW_ASSIGN_OR_RAISE(auto cache_options, ResolveParquetCacheOptions(properties));

  PreparedReaderConfig prepared;
  prepared.config.file_size = file_size;
  prepared.config.footer_size = footer_size;
  prepared.config.hole_size_limit = static_cast<uint64_t>(cache_options.hole_size_limit);
  prepared.config.range_size_limit = static_cast<uint64_t>(cache_options.range_size_limit);
  prepared.config.lazy_prebuffer = cache_options.lazy;
  prepared.config.disable_talon_before_open = disable_talon_before_open;
  prepared.config.prune_pages = talon::internal::IsTalonDataReadEnabled(fs.get());

  if (key_retriever) {
    prepared.key_ctx = std::make_unique<CppKeyRetrieverContext>(CppKeyRetrieverContext{key_retriever});
  }
  return prepared;
}

struct OpenReaderAsyncContext {
  folly::Promise<arrow::Result<std::shared_ptr<RustReaderBridge>>> promise;
};

template <typename Read>
arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> read_batches(std::string_view operation, Read read) {
  ArrowArrayStream stream{};
  ArrowCDataReleaseGuard guard(&stream);
  ARROW_RETURN_NOT_OK(CatchRustStatus(operation, [&] { read(reinterpret_cast<uint8_t*>(&stream)); }));
  ARROW_ASSIGN_OR_RAISE(auto rb_reader, arrow::ImportRecordBatchReader(&stream));
  guard.Disarm();
  return rb_reader;
}

struct ReadBatchesAsyncContext {
  const char* operation = "read Rust Parquet row groups";
  folly::Promise<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> promise;
  ArrowArrayStream stream{};

  ArrowCDataReleaseGuard<ArrowArrayStream> guard{&stream};
};

// All potentially throwing setup (e.g. FileSystemWrapper allocation) must happen
// BEFORE calling `submit_async`, so the only operations after `ctx.release()`
// are the FFI submission itself.
template <typename Context, typename Submit>
auto submit_async(std::string_view operation, Submit submit) {
  auto ctx = std::make_unique<Context>();
  auto future = ctx->promise.getSemiFuture();
  // A successful submission may already have called back and destroyed the context.
  auto* raw = ctx.release();
  auto status = CatchRustStatus(operation, [&] { submit(raw); });
  if (!status.ok()) {
    ctx.reset(raw);
    ctx->promise.setValue(std::move(status));
  }
  return future;
}

void open_reader_async_callback(void* ctx_raw, uint64_t handle, const char* error_msg) noexcept {
  std::unique_ptr<OpenReaderAsyncContext> ctx(static_cast<OpenReaderAsyncContext*>(ctx_raw));
  try {
    if (error_msg != nullptr) {
      ctx->promise.setValue(MakeBridgeErrorStatus("open Rust Parquet reader", error_msg));
      return;
    }
    if (handle == 0) {
      ctx->promise.setValue(arrow::Status::IOError("Rust Parquet async open returned null handle"));
      return;
    }
    ctx->promise.setValue(RustReaderBridge::FromRawHandle(handle));
  } catch (const std::exception& e) {
    ctx->promise.setValue(MakeBridgeErrorStatus("open Rust Parquet reader", e.what()));
  } catch (...) {
    ctx->promise.setValue(arrow::Status::IOError("open Rust Parquet reader: unknown exception"));
  }
}

void read_batches_async_callback(void* ctx_raw, uint64_t /*unused*/, const char* error_msg) noexcept {
  std::unique_ptr<ReadBatchesAsyncContext> ctx(static_cast<ReadBatchesAsyncContext*>(ctx_raw));
  try {
    if (error_msg != nullptr) {
      ctx->promise.setValue(MakeBridgeErrorStatus(ctx->operation, error_msg));
      return;
    }
    auto reader_result = arrow::ImportRecordBatchReader(&ctx->stream);
    if (!reader_result.ok()) {
      ctx->promise.setValue(MakeBridgeErrorStatus(ctx->operation, reader_result.status()));
      return;
    }
    ctx->promise.setValue(std::move(reader_result).ValueOrDie());
  } catch (const std::exception& e) {
    ctx->promise.setValue(MakeBridgeErrorStatus(ctx->operation, e.what()));
  } catch (...) {
    ctx->promise.setValue(arrow::Status::IOError(ctx->operation, ": unknown exception"));
  }
}

}  // namespace

arrow::Result<std::unique_ptr<RustWriterBridge>> RustWriterBridge::Open(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const arrow::Schema& schema,
    const std::string& path,
    const ::parquet::WriterProperties& properties) {
  const auto& default_column_props = properties.default_column_properties();
  ffi::ParquetWriterConfig config{};
  // Note: Arrow maps ::parquet::Compression::LZ4 to "lz4_raw", matching the Parquet Thrift codec.
  config.compression = arrow::util::Codec::GetCodecAsString(default_column_props.compression());
  config.compression_level = default_column_props.compression_level();
  config.enable_dictionary = default_column_props.dictionary_enabled();
  config.dictionary_page_size_limit = properties.dictionary_pagesize_limit();

  if (auto encryption_props = properties.file_encryption_properties()) {
    config.enc_enable = true;
    config.enc_algorithm = encryption_props->algorithm().algorithm == ::parquet::ParquetCipher::AES_GCM_V1
                               ? "AES_GCM_V1"
                               : "AES_GCM_CTR_V1";
    for (uint8_t byte : encryption_props->footer_key()) {
      config.enc_key.push_back(byte);
    }
    for (uint8_t byte : encryption_props->footer_key_metadata()) {
      config.enc_meta.push_back(byte);
    }
  }

  ARROW_ASSIGN_OR_RAISE(auto rust_path, ValidateUtf8Str(path, "Parquet writer path"));

  // Export schema via Arrow C Data Interface. Ownership transfers to Rust on entry;
  // schema_guard releases it only if an error occurs before Rust consumes it.
  ArrowSchema exported_schema{};
  ArrowCDataReleaseGuard schema_guard(&exported_schema);
  ARROW_RETURN_NOT_OK(arrow::ExportSchema(schema, &exported_schema));
  return CatchRustResult<std::unique_ptr<RustWriterBridge>>("open Rust Parquet writer", [&] {
    auto writer = ffi::open_parquet_writer(std::make_shared<FileSystemWrapper>(fs), rust_path,
                                           reinterpret_cast<uint8_t*>(&exported_schema), std::move(config));
    return std::unique_ptr<RustWriterBridge>(new RustWriterBridge(std::move(writer)));
  });
}

arrow::Status RustWriterBridge::WriteBatch(const arrow::RecordBatch& batch) {
  ArrowArray exported_array{};
  ArrowSchema exported_schema{};
  ArrowCDataReleaseGuard array_guard(&exported_array);
  ArrowCDataReleaseGuard schema_guard(&exported_schema);
  ARROW_RETURN_NOT_OK(arrow::ExportRecordBatch(batch, &exported_array, &exported_schema));
  return CatchRustStatus("write Rust Parquet batch", [&] {
    writer_->write_batch(reinterpret_cast<uint8_t*>(&exported_array), reinterpret_cast<uint8_t*>(&exported_schema));
  });
}

arrow::Status RustWriterBridge::FlushRowGroup() {
  return CatchRustStatus("flush Rust Parquet row group", [&] { writer_->flush_row_group(); });
}

uint64_t RustWriterBridge::Tell() const { return writer_->tell(); }

arrow::Result<ffi::ParquetFileSizes> RustWriterBridge::Close(const arrow::KeyValueMetadata& metadata) {
  auto to_rust_slice = [](const std::string& str) {
    return rust::Slice<const uint8_t>(reinterpret_cast<const uint8_t*>(str.data()), str.size());
  };
  return CatchRustResult<ffi::ParquetFileSizes>("close Rust Parquet writer", [&] {
    for (int64_t i = 0; i < metadata.size(); ++i) {
      writer_->append_kv_metadata(to_rust_slice(metadata.key(i)), to_rust_slice(metadata.value(i)));
    }
    return writer_->close();
  });
}

// ==================== RustParquetMetadataHandle ====================

size_t RustParquetMetadataHandle::CacheSize() const { return metadata_->cache_size(); }

arrow::Result<std::shared_ptr<arrow::Schema>> RustParquetMetadataHandle::ExportSchema() const {
  ArrowSchema c_schema{};
  ArrowCDataReleaseGuard guard(&c_schema);
  ARROW_RETURN_NOT_OK(CatchRustStatus("export Rust Parquet schema",
                                      [&] { metadata_->export_schema(reinterpret_cast<uint8_t*>(&c_schema)); }));
  ARROW_ASSIGN_OR_RAISE(auto schema, arrow::ImportSchema(&c_schema));
  guard.Disarm();
  return schema;
}

std::optional<std::string> RustParquetMetadataHandle::GetKVMetaData(const std::string& key) const {
  auto rust_key = ValidateUtf8Str(key, "Parquet metadata key");
  if (!rust_key.ok()) {
    return std::nullopt;
  }
  rust::String out_value;
  if (metadata_->get_kv_metadata(rust_key.ValueUnsafe(), out_value)) {
    return std::string(out_value.data(), out_value.size());
  }
  return std::nullopt;
}

size_t RustParquetMetadataHandle::NumRowGroups() const { return metadata_->num_row_groups(); }

size_t RustParquetMetadataHandle::NumLeafColumns() const { return metadata_->num_leaf_columns(); }

std::vector<ffi::ParquetRowGroupStat> RustParquetMetadataHandle::RowGroupStats() const {
  auto stats = metadata_->row_group_stats();
  return std::vector<ffi::ParquetRowGroupStat>(stats.begin(), stats.end());
}

arrow::Result<uint64_t> RustParquetMetadataHandle::RowGroupCompressedSize(
    size_t rg_idx, const std::vector<int>& leaf_col_indices) const {
  return CatchRustResult<uint64_t>("query Rust Parquet row group compressed size", [&] {
    return metadata_->row_group_compressed_size(
        rg_idx, rust::Slice<const int32_t>(leaf_col_indices.data(), leaf_col_indices.size()));
  });
}

arrow::Result<std::vector<int64_t>> RustParquetMetadataHandle::RowGroupUncompressedSizes(size_t rg_idx) const {
  return CatchRustResult<std::vector<int64_t>>("query Rust Parquet row group uncompressed sizes", [&] {
    auto sizes = metadata_->row_group_uncompressed_sizes(rg_idx);
    return std::vector<int64_t>(sizes.begin(), sizes.end());
  });
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> RustParquetMetadataHandle::ExportColumnStatistics(
    const std::vector<int>& field_indices, const std::vector<int>& leaf_col_indices) const {
  ArrowArray c_array{};
  ArrowSchema c_schema{};
  ArrowCDataReleaseGuard array_guard(&c_array);
  ArrowCDataReleaseGuard schema_guard(&c_schema);
  ARROW_RETURN_NOT_OK(CatchRustStatus("export Rust Parquet column statistics", [&] {
    metadata_->export_column_statistics(rust::Slice<const int32_t>(field_indices.data(), field_indices.size()),
                                        rust::Slice<const int32_t>(leaf_col_indices.data(), leaf_col_indices.size()),
                                        reinterpret_cast<uint8_t*>(&c_array), reinterpret_cast<uint8_t*>(&c_schema));
  }));
  ARROW_ASSIGN_OR_RAISE(auto batch, arrow::ImportRecordBatch(&c_array, &c_schema));
  array_guard.Disarm();
  schema_guard.Disarm();
  return batch;
}

arrow::Result<ffi::ParquetBloomFilterLocation> RustParquetMetadataHandle::BloomFilterLocation(
    size_t rg_idx, size_t leaf_col_idx) const {
  return CatchRustResult<ffi::ParquetBloomFilterLocation>("query Rust Parquet bloom filter location", [&] {
    return metadata_->bloom_filter_location(rg_idx, leaf_col_idx);
  });
}

// ==================== RustReaderBridge ====================

arrow::Result<std::shared_ptr<RustReaderBridge>> RustReaderBridge::Open(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    uint64_t file_size,
    uint64_t footer_size,
    bool disable_talon_before_open) {
  ARROW_ASSIGN_OR_RAISE(auto rust_path, ValidateUtf8Str(path, "Parquet reader path"));
  ARROW_ASSIGN_OR_RAISE(auto prepared, prepare_reader_config(fs, properties, key_retriever, file_size, footer_size,
                                                             disable_talon_before_open));
  return CatchRustResult<std::shared_ptr<RustReaderBridge>>("open Rust Parquet reader", [&] {
    // Allocate the wrapper while `prepared.key_ctx` is still RAII-owned.
    auto fs_wrapper = std::make_shared<FileSystemWrapper>(fs);
    auto reader = ffi::open_parquet_reader(std::move(fs_wrapper), rust_path, prepared.ReleaseForRust());
    return std::shared_ptr<RustReaderBridge>(new RustReaderBridge(std::move(reader)));
  });
}

arrow::Result<std::shared_ptr<RustReaderBridge>> RustReaderBridge::OpenWithMetadata(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties,
    const std::shared_ptr<RustParquetMetadataHandle>& metadata,
    uint64_t file_size,
    uint64_t footer_size) {
  if (!metadata) {
    return arrow::Status::Invalid("Cannot open Rust Parquet reader with null cached metadata");
  }
  ARROW_ASSIGN_OR_RAISE(auto rust_path, ValidateUtf8Str(path, "Parquet reader path"));
  ARROW_ASSIGN_OR_RAISE(auto prepared, prepare_reader_config(fs, properties, nullptr, file_size, footer_size,
                                                             /*disable_talon_before_open=*/true));
  return CatchRustResult<std::shared_ptr<RustReaderBridge>>("open Rust Parquet reader from metadata", [&] {
    auto fs_wrapper = std::make_shared<FileSystemWrapper>(fs);
    auto reader = ffi::open_parquet_reader_with_metadata(std::move(fs_wrapper), rust_path, prepared.ReleaseForRust(),
                                                         metadata->Raw());
    return std::shared_ptr<RustReaderBridge>(new RustReaderBridge(std::move(reader)));
  });
}

folly::SemiFuture<arrow::Result<std::shared_ptr<RustReaderBridge>>> RustReaderBridge::OpenAsync(
    const std::shared_ptr<arrow::fs::FileSystem>& fs,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties,
    const std::function<std::string(const std::string&)>& key_retriever,
    uint64_t file_size,
    uint64_t footer_size,
    bool disable_talon_before_open) {
  auto rust_path_result = ValidateUtf8Str(path, "Parquet reader path");
  if (!rust_path_result.ok()) {
    return folly::makeSemiFuture(arrow::Result<std::shared_ptr<RustReaderBridge>>(rust_path_result.status()));
  }
  const auto rust_path = rust_path_result.ValueUnsafe();

  auto prepared_result =
      prepare_reader_config(fs, properties, key_retriever, file_size, footer_size, disable_talon_before_open);
  if (!prepared_result.ok()) {
    return folly::makeSemiFuture(arrow::Result<std::shared_ptr<RustReaderBridge>>(prepared_result.status()));
  }
  auto prepared = std::move(prepared_result).ValueOrDie();

  // Complete all potentially throwing setup under RAII before releasing
  // ownership of either the async promise context or the key-retriever context.
  std::shared_ptr<FileSystemWrapper> fs_wrapper;
  try {
    fs_wrapper = std::make_shared<FileSystemWrapper>(fs);
  } catch (const std::bad_alloc&) {
    return folly::makeSemiFuture(
        arrow::Result<std::shared_ptr<RustReaderBridge>>(arrow::Status::OutOfMemory("Failed to allocate fs wrapper")));
  }

  return submit_async<OpenReaderAsyncContext>("open Rust Parquet reader async", [&](auto* ctx) {
    ffi::open_parquet_reader_async(std::move(fs_wrapper), rust_path, prepared.ReleaseForRust(),
                                   reinterpret_cast<size_t>(&open_reader_async_callback),
                                   reinterpret_cast<size_t>(ctx));
  });
}

arrow::Result<std::shared_ptr<RustReaderBridge>> RustReaderBridge::FromRawHandle(uint64_t handle) {
  if (handle == 0) {
    return arrow::Status::Invalid("Cannot construct RustReaderBridge from a null handle");
  }
  return CatchRustResult<std::shared_ptr<RustReaderBridge>>("adopt Rust Parquet reader handle", [&] {
    auto reader = ffi::take_parquet_reader_handle(handle);
    return std::shared_ptr<RustReaderBridge>(new RustReaderBridge(std::move(reader)));
  });
}

std::shared_ptr<RustParquetMetadataHandle> RustReaderBridge::Metadata() const {
  return std::make_shared<RustParquetMetadataHandle>(reader_->metadata());
}

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> RustReaderBridge::ReadRowGroups(
    const std::vector<int>& rg_indices, const std::vector<int>& root_col_indices) const {
  return read_batches("read Rust Parquet row groups", [&](uint8_t* stream) {
    reader_->read_row_groups(rust::Slice<const int32_t>(rg_indices), rust::Slice<const int32_t>(root_col_indices),
                             stream);
  });
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> RustReaderBridge::ReadRowGroupsAsync(
    const std::vector<int>& rg_indices, const std::vector<int>& root_col_indices) const {
  return submit_async<ReadBatchesAsyncContext>("read Rust Parquet row groups async", [&](auto* ctx) {
    reader_->read_row_groups_async(rust::Slice<const int32_t>(rg_indices), rust::Slice<const int32_t>(root_col_indices),
                                   reinterpret_cast<uint8_t*>(&ctx->stream),
                                   reinterpret_cast<size_t>(&read_batches_async_callback),
                                   reinterpret_cast<size_t>(ctx));
  });
}

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> RustReaderBridge::TakeRows(
    const std::vector<int64_t>& row_indices, const std::vector<int>& root_col_indices) const {
  return read_batches("take Rust Parquet rows", [&](uint8_t* stream) {
    reader_->take_rows(rust::Slice<const int64_t>(row_indices), rust::Slice<const int32_t>(root_col_indices), stream);
  });
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> RustReaderBridge::TakeRowsAsync(
    const std::vector<int64_t>& row_indices, const std::vector<int>& root_col_indices) const {
  return submit_async<ReadBatchesAsyncContext>("take Rust Parquet rows async", [&](auto* ctx) {
    ctx->operation = "take Rust Parquet rows";
    reader_->take_rows_async(rust::Slice<const int64_t>(row_indices), rust::Slice<const int32_t>(root_col_indices),
                             reinterpret_cast<uint8_t*>(&ctx->stream),
                             reinterpret_cast<size_t>(&read_batches_async_callback), reinterpret_cast<size_t>(ctx));
  });
}

}  // namespace milvus_storage::parquet
