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

#include "tracing/runtime.h"

#include "milvus-storage/format/vortex/vortex_format_reader.h"

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/format/vortex/vortex_planner.h"
#include "runtime/bridge_util.h"
#include "vortex/vortex_bridge.h"

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <arrow/chunked_array.h>  // keep this line before other arrow header
#include <arrow/c/abi.h>
#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <arrow/status.h>
#include <arrow/result.h>
#include <fmt/format.h>
#include <folly/futures/Promise.h>

#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/log.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_statistics.h"

namespace milvus_storage::vortex {

extern const ffi::CoalescingWindow kSmallCoalescingWindow{1024 * 1024, 1024 * 1024};

namespace {
const ffi::CoalescingWindow kLargeCoalescingWindow{1024 * 1024, 8 * 1024 * 1024};

struct MemorySizeEstimate {
  uint64_t total_size;
  std::vector<uint64_t> column_sizes;
};

static uint8_t arrow_type_to_tag(const arrow::DataType& dt) {
  switch (dt.id()) {
    case arrow::Type::INT8:
    case arrow::Type::INT16:
    case arrow::Type::INT32:
    case arrow::Type::INT64:
      return 0;  // Int
    case arrow::Type::UINT8:
    case arrow::Type::UINT16:
    case arrow::Type::UINT32:
    case arrow::Type::UINT64:
      return 1;  // UInt
    case arrow::Type::HALF_FLOAT:
    case arrow::Type::FLOAT:
    case arrow::Type::DOUBLE:
      return 2;  // Float
    case arrow::Type::STRING:
    case arrow::Type::LARGE_STRING:
    case arrow::Type::STRING_VIEW:
      return 3;  // Utf8 — Vortex round-trips arrow::utf8() back as STRING_VIEW
    case arrow::Type::BOOL:
      return 4;  // Bool
    default:
      return 5;  // Other
  }
}

static expr::Expr build_projection(const std::vector<std::string>& ncs) {
  std::vector<std::string_view> field_views;
  field_views.reserve(ncs.size());
  for (const auto& field : ncs) {
    field_views.emplace_back(field);
  }
  return expr::select(field_views, expr::root());
}

static arrow::Result<std::optional<expr::Expr>> parse_predicate_for_schema(
    const std::string& predicate, const std::shared_ptr<arrow::Schema>& file_schema) {
  if (predicate.empty()) {
    return std::nullopt;
  }
  if (!file_schema) {
    return arrow::Status::Invalid("Vortex predicate requires an opened reader with file schema");
  }

  std::vector<expr::PredicateColumn> schema;
  schema.reserve(file_schema->num_fields());
  for (const auto& field : file_schema->fields()) {
    schema.push_back({field->name(), arrow_type_to_tag(*field->type())});
  }
  auto parsed = expr::parse_predicate(predicate, schema);
  if (!parsed.ok()) {
    return arrow::Status::Invalid(
        fmt::format("Failed to parse Vortex predicate '{}': {}", predicate, parsed.status().message()));
  }
  return std::move(parsed).ValueOrDie();
}

static arrow::Result<std::shared_ptr<arrow::Schema>> project_schema(const std::shared_ptr<arrow::Schema>& schema,
                                                                    const std::vector<std::string>& columns) {
  if (!schema) {
    return arrow::Status::Invalid("Vortex output schema requires an opened reader");
  }
  if (columns.empty()) {
    return schema;
  }

  arrow::FieldVector fields;
  fields.reserve(columns.size());
  for (const auto& column : columns) {
    auto field = schema->GetFieldByName(column);
    if (!field) {
      return arrow::Status::KeyError(fmt::format("Vortex projection field not found: {}", column));
    }
    fields.emplace_back(std::move(field));
  }
  return arrow::schema(std::move(fields));
}

static arrow::Status apply_row_ranges_selection(ScanBuilder* scan_builder,
                                                const std::vector<RowRange>& row_ranges,
                                                uint64_t row_count) {
  std::vector<uint64_t> starts;
  std::vector<uint64_t> ends;
  starts.reserve(row_ranges.size());
  ends.reserve(row_ranges.size());
  uint64_t previous_end = 0;
  bool first_range = true;
  for (const auto& range : row_ranges) {
    if (range.start > range.end || range.end > row_count) {
      return arrow::Status::Invalid(
          fmt::format("Vortex read row range [{}, {}) out of rows {}", range.start, range.end, row_count));
    }
    if (range.start == range.end) {
      continue;
    }
    if (!first_range && range.start < previous_end) {
      return arrow::Status::Invalid("Vortex read row ranges must be sorted and non-overlapping");
    }
    first_range = false;
    previous_end = range.end;
    starts.emplace_back(range.start);
    ends.emplace_back(range.end);
  }
  scan_builder->WithRowRanges(starts.data(), ends.data(), starts.size());
  return arrow::Status::OK();
}

static arrow::Result<std::vector<uint64_t>> validate_and_cast_row_indices(const std::vector<int64_t>& row_indices,
                                                                          uint64_t row_count,
                                                                          const std::string& path) {
  std::vector<uint64_t> include_indices;
  include_indices.reserve(row_indices.size());
  for (const auto row_index : row_indices) {
    if (row_index < 0 || static_cast<uint64_t>(row_index) >= row_count) {
      return arrow::Status::Invalid(
          fmt::format("Row index out of range: {}. [path={}, valid_range=[0, {}]]", row_index, path, row_count));
    }
    include_indices.emplace_back(static_cast<uint64_t>(row_index));
  }
  return include_indices;
}

static arrow::Status apply_read_plan_selection(ScanBuilder* scan_builder,
                                               const VortexReadPlan& plan,
                                               uint64_t row_count,
                                               const std::string& path) {
  if (const auto* range_scan = std::get_if<VortexReadPlan::RangeScan>(&plan.op)) {
    ARROW_RETURN_NOT_OK(apply_row_ranges_selection(scan_builder, range_scan->ranges, row_count));
    return arrow::Status::OK();
  }

  if (const auto* take = std::get_if<VortexReadPlan::Take>(&plan.op)) {
    ARROW_ASSIGN_OR_RAISE(auto include_indices, validate_and_cast_row_indices(take->row_indices, row_count, path));
    scan_builder->WithIncludeByIndex(include_indices.data(), include_indices.size());
    // Take::ranges is used by Milvus to pin/load sparse-file cells. Applying
    // those ranges here would re-run the global include indices inside each
    // range and can make variable-length arrays read out of bounds.
    return arrow::Status::OK();
  }

  return arrow::Status::Invalid("Unsupported Vortex read plan operation");
}

static void remove_metadata_from_schema(ArrowSchema* schema) {
  assert(schema != nullptr);
  for (int64_t i = 0; i < schema->n_children; ++i) {
    remove_metadata_from_schema(schema->children[i]);
  }
  schema->metadata = nullptr;
}

static arrow::Result<ArrowSchema> export_c_arrow_schema(const std::shared_ptr<arrow::Schema>& schema) {
  ArrowSchema c_arrow_schema;

  ARROW_RETURN_NOT_OK(arrow::ExportSchema(*schema, &c_arrow_schema));
  // Can't use metadata in vortex, because different implementation of arrow in rust and c++:
  // the datatype compare in rust will check the metadata equality, but vortex won't record the metadata
  // in writer side. So caller have to set metadata to nullptr here.
  // Don't consider memory leak here, direct set to nullptr is safe, because the metadata alloced by arrow::ExportSchema
  // which stored in the private_data of c_schema_, so when c_schema_ destructed, the metadata will be freed too.
  remove_metadata_from_schema(&c_arrow_schema);

  return c_arrow_schema;
}

static arrow::Result<std::shared_ptr<arrow::Schema>> import_vortex_file_schema(const VortexFile& vxfile) {
  ArrowSchema c_schema;
  ARROW_RETURN_NOT_OK(MakeBridgeErrorStatus("Failed to get vortex file schema", vxfile.GetFileSchema(c_schema)));
  return arrow::ImportSchema(&c_schema);
}

static arrow::Result<std::vector<uint64_t>> get_vortex_splits(const VortexFile& vxfile) {
  auto splits = vxfile.Splits();
  if (!splits.ok()) {
    return MakeBridgeErrorStatus("Failed to get vortex splits", splits.status());
  }
  return std::move(splits).ValueOrDie();
}

static arrow::Result<std::vector<ChunkMetadata>> create_row_group_infos(
    uint64_t rows_in_file,
    const std::vector<uint64_t>& row_ranges,
    const std::optional<MemorySizeEstimate>& memory_size_estimate) {
  if (rows_in_file == 0) {
    return std::vector<ChunkMetadata>{};
  }

  std::vector<ChunkMetadata> result;
  result.reserve(row_ranges.size());
  uint64_t last_offset = 0;

  for (auto row_range : row_ranges) {
    if (row_range > rows_in_file) {
      return arrow::Status::Invalid("Vortex row range exceeds the file row count");
    }
    uint64_t memory_size = 0;
    if (memory_size_estimate) {
      // row_range <= rows_in_file, so the quotient is at most the file memory size and is safe to cast to uint64_t.
      memory_size = static_cast<uint64_t>(static_cast<unsigned __int128>(memory_size_estimate->total_size) * row_range /
                                          rows_in_file);
    }
    result.emplace_back(ChunkMetadata{
        .start_offset = last_offset,
        .end_offset = last_offset + row_range,
        .memory_size = memory_size,
        .memory_size_available = memory_size_estimate.has_value(),
    });
    last_offset += row_range;
  }
  return result;
}

static arrow::Result<std::shared_ptr<arrow::Schema>> projected_file_schema(
    const std::shared_ptr<arrow::Schema>& file_schema,
    const std::vector<std::string>& projected_columns,
    const std::string& path) {
  if (!file_schema) {
    return arrow::Status::Invalid(fmt::format("Vortex file schema is not initialized. [path={}]", path));
  }
  if (projected_columns.empty()) {
    return file_schema;
  }

  std::vector<std::shared_ptr<arrow::Field>> fields;
  fields.reserve(projected_columns.size());
  for (const auto& col_name : projected_columns) {
    auto field = file_schema->GetFieldByName(col_name);
    if (!field) {
      return arrow::Status::Invalid(
          fmt::format("Column '{}' not found in vortex file schema. [path={}]", col_name, path));
    }
    fields.emplace_back(std::move(field));
  }
  return arrow::schema(std::move(fields));
}

static arrow::Result<std::shared_ptr<arrow::Schema>> output_schema_for_empty_batch(
    const std::shared_ptr<arrow::Schema>& file_schema,
    const std::shared_ptr<arrow::Schema>& read_schema,
    const std::vector<std::string>& projected_columns,
    const std::string& path) {
  if (read_schema) {
    return read_schema;
  }
  return projected_file_schema(file_schema, projected_columns, path);
}

static std::vector<uint64_t> recalc_row_ranges(const std::vector<uint64_t>& original_ranges,
                                               size_t logical_chunk_rows) {
  std::vector<uint64_t> new_ranges;
  for (const auto& range : original_ranges) {
    size_t full_chunks = range / logical_chunk_rows;
    size_t remainder = range % logical_chunk_rows;

    for (size_t i = 0; i < full_chunks; i++) {
      new_ranges.emplace_back(logical_chunk_rows);
    }

    if (remainder > 0) {
      new_ranges.emplace_back(remainder);
    }
  }

  return new_ranges;
}

static arrow::Result<std::vector<uint64_t>> get_column_uncompressed_sizes(const VortexFile& vxfile,
                                                                          size_t column_count) {
  if (vxfile.RowCount() == 0) {
    return std::vector<uint64_t>(column_count, 0);
  }
  FIU_RETURN_ON(FIUKEY_MEMORY_SIZE_ESTIMATION_FAIL,
                arrow::Status::NotImplemented("Injected fault: ", FIUKEY_MEMORY_SIZE_ESTIMATION_FAIL));

  auto sizes = vxfile.GetUncompressedSizes();
  if (sizes.empty()) {
    if (column_count == 0) {
      return sizes;
    }
    return arrow::Status::NotImplemented("Vortex column memory size statistics are not available");
  }
  if (sizes.size() != column_count) {
    return arrow::Status::Invalid(fmt::format(
        "Vortex column memory estimate count does not match the file schema: {} != {}", sizes.size(), column_count));
  }
  for (auto size : sizes) {
    if (size == UINT64_MAX) {
      return arrow::Status::NotImplemented("Vortex column memory size statistics are not available");
    }
  }

  return sizes;
}

static arrow::Result<uint64_t> compute_total_mem_usage(const std::vector<uint64_t>& file_column_uncompressed_sizes) {
  uint64_t total_size = 0;
  for (auto size : file_column_uncompressed_sizes) {
    if (size > std::numeric_limits<uint64_t>::max() - total_size) {
      return arrow::Status::Invalid("Vortex column memory estimates exceed the uint64_t range");
    }
    total_size += size;
  }
  return total_size;
}

static std::optional<MemorySizeEstimate> estimate_memory_sizes(const VortexFile& vxfile,
                                                               size_t column_count,
                                                               const std::string& path) {
  auto column_sizes_result = get_column_uncompressed_sizes(vxfile, column_count);
  if (!column_sizes_result.ok()) {
    // Memory statistics are optional. Do not retain the underlying failure in
    // row-group metadata: estimate APIs return a generic NotImplemented status
    // instead. Keep the detailed reason in the debug log for diagnostics only.
    LOG_STORAGE_DEBUG_ << "Vortex memory estimation is unavailable"
                       << ", path=" << path << ", status=" << column_sizes_result.status().ToString();
    return std::nullopt;
  }

  auto column_sizes = std::move(column_sizes_result).ValueOrDie();
  auto total_size_result = compute_total_mem_usage(column_sizes);
  if (!total_size_result.ok()) {
    LOG_STORAGE_DEBUG_ << "Vortex memory estimation is unavailable"
                       << ", path=" << path << ", status=" << total_size_result.status().ToString();
    return std::nullopt;
  }
  return MemorySizeEstimate{
      .total_size = total_size_result.ValueOrDie(),
      .column_sizes = std::move(column_sizes),
  };
}

struct VortexOpenAsyncContext {
  VortexOpenAsyncContext(tracing::OperationTrace trace, bool load_statistics)
      : trace(std::move(trace)), load_statistics(load_statistics) {}
  tracing::OperationTrace trace;
  bool load_statistics;
  void Complete(arrow::Status result) {
    if (!load_statistics || !result.ok()) {
      trace.Finish(result);
    }
    promise.setValue(std::move(result));
  }
  folly::Promise<arrow::Status> promise;
  std::function<arrow::Status(uintptr_t)> initialize;
};

template <typename T>
static void set_vortex_callback_exception(folly::Promise<T>& promise,
                                          const tracing::OperationTrace& trace,
                                          const char* operation,
                                          const char* message) noexcept {
  try {
    auto result = T(arrow::Status::IOError(fmt::format("{}: {}", operation, message)));
    trace.Finish(tracing::StatusOf(result));
    promise.setValue(std::move(result));
  } catch (...) {
    // No further error reporting is safe from a callback crossing the C ABI.
  }
}

static void vortex_open_async_callback(void* ctx_raw, uintptr_t handle, const char* error_msg) noexcept {
  // The FFI contract invokes this callback exactly once; reclaim the context
  // ownership transferred before vortex_open_file_async().
  std::unique_ptr<VortexOpenAsyncContext> ctx(static_cast<VortexOpenAsyncContext*>(ctx_raw));
  std::unique_ptr<char, decltype(&vortex_free_error_string)> error(const_cast<char*>(error_msg),
                                                                   &vortex_free_error_string);

  try {
    tracing::ContextScope scope(ctx->trace.context());
    if (error) {
      ctx->Complete(MakeBridgeErrorStatus("Failed to open vortex file", error.get()));
      return;
    }

    if (handle == 0) {
      ctx->Complete(arrow::Status::IOError("Vortex async open returned a null file handle"));
      return;
    }

    ctx->Complete(ctx->initialize(handle));
  } catch (const std::exception& e) {
    set_vortex_callback_exception(ctx->promise, ctx->trace, "Failed to import opened vortex file", e.what());
  } catch (...) {
    set_vortex_callback_exception(ctx->promise, ctx->trace, "Failed to import opened vortex file", "unknown exception");
  }
}

}  // namespace

std::string VortexFormatReader::MetaTrait::cache_key(const api::ColumnGroupFile& file,
                                                     const std::shared_ptr<const api::Properties>& /*properties*/) {
  std::string key =
      fmt::format("vortex:path={};file_size={};footer_size={}", file.path, file.Get<uint64_t>(api::kPropertyFileSize),
                  file.Get<uint64_t>(api::kPropertyFooterSize));
  auto metadata = file.properties.find(api::kPropertyMetadata);
  if (metadata != file.properties.end()) {
    key += fmt::format(";metadata_size={};metadata={}", metadata->second.size(), metadata->second);
  }
  return key;
}

arrow::Result<VortexFormatReader::MetaTrait::MetadataPtr> VortexFormatReader::MetaTrait::create_metadata_from_reader(
    const std::shared_ptr<VortexFormatReader>& reader, const api::ColumnGroupFile& file) {
  if (!reader || !reader->vxfile_ || !reader->fs_holder_ || !reader->file_schema_) {
    return arrow::Status::Invalid("Cannot create vortex metadata from an unopened reader");
  }

  auto metadata = std::make_shared<Metadata>(Metadata{
      .cache_key = cache_key(file, reader->properties_),
      .path = reader->path_,
      .file_schema = reader->file_schema_,
      .row_group_infos = reader->row_group_infos_,
      .cache_size = file.Get<uint64_t>(api::kPropertyFooterSize),
      .payload =
          Payload{
              .fs_holder = reader->fs_holder_,
              .vxfile = reader->vxfile_,
              .logical_chunk_rows = reader->logical_chunk_rows_,
              .column_memory_weights = reader->column_memory_weights_,
              .properties = reader->properties_,
          },
  });
  return std::static_pointer_cast<const Metadata>(metadata);
}

arrow::Result<VortexFormatReader::MetaTrait::MetadataPtr> VortexFormatReader::MetaTrait::load_metadata(
    const api::ColumnGroupFile& file,
    const std::shared_ptr<const api::Properties>& properties,
    const KeyRetriever& key_retriever) {
  (void)key_retriever;
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
  auto reader = std::make_shared<VortexFormatReader>(
      std::move(fs), nullptr, uri.key, properties, std::vector<std::string>{},
      file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
  ARROW_RETURN_NOT_OK(reader->open());
  return create_metadata_from_reader(reader, file);
}

folly::SemiFuture<arrow::Result<VortexFormatReader::MetaTrait::MetadataPtr>>
VortexFormatReader::MetaTrait::load_metadata_async(const api::ColumnGroupFile& file,
                                                   const std::shared_ptr<const api::Properties>& properties,
                                                   const KeyRetriever& key_retriever) {
  (void)key_retriever;

  // Defer reader construction so cache followers can join the same-key
  // singleflight before the Tokio open is submitted.
  return folly::makeSemiFuture().deferValue(
      [storage_context = tracing::Capture(), file,
       properties](folly::Unit) -> folly::SemiFuture<arrow::Result<VortexFormatReader::MetaTrait::MetadataPtr>> {
        tracing::ContextScope storage_scope(storage_context);
        tracing::StartCurrent();
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, file.path));
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(file.path));
        auto reader = std::make_shared<VortexFormatReader>(
            std::move(fs), nullptr, uri.key, properties, std::vector<std::string>{},
            file.Get<uint64_t>(api::kPropertyFileSize), file.Get<uint64_t>(api::kPropertyFooterSize));
        // Snapshot immutable schema/split metadata only after async open succeeds.
        return reader->open_async().deferValue([storage_context = tracing::Capture(), reader = std::move(reader),
                                                file](arrow::Status status) -> arrow::Result<MetadataPtr> {
          tracing::ContextScope storage_scope(storage_context);
          tracing::StartCurrent();
          ARROW_RETURN_NOT_OK(status);
          return create_metadata_from_reader(reader, file);
        });
      });
}

arrow::Result<std::shared_ptr<VortexFormatReader>> VortexFormatReader::MetaTrait::create_from_metadata(
    MetadataPtr metadata,
    const api::ColumnGroupFile& file,
    const std::shared_ptr<arrow::Schema>& read_schema,
    const std::vector<std::string>& needed_columns,
    const std::string& predicate) {
  if (!metadata || !metadata->payload.vxfile || !metadata->payload.fs_holder) {
    return arrow::Status::Invalid("Cannot open vortex reader from incomplete metadata");
  }

  auto reader = std::shared_ptr<VortexFormatReader>(
      new VortexFormatReader(metadata, file.Get<uint64_t>(api::kPropertyFileSize),
                             file.Get<uint64_t>(api::kPropertyFooterSize), read_schema, needed_columns));
  ARROW_ASSIGN_OR_RAISE(
      auto split_row_indices_mode,
      api::GetValue<std::string>(metadata->payload.properties, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES));
  ARROW_ASSIGN_OR_RAISE(reader->split_row_indices_,
                        VortexFormatReader::parse_split_row_indices_override(split_row_indices_mode));
  ARROW_RETURN_NOT_OK(reader->set_predicate(predicate));
  return reader;
}

folly::SemiFuture<arrow::Result<std::shared_ptr<VortexFormatReader>>>
VortexFormatReader::MetaTrait::create_from_metadata_async(MetadataPtr metadata,
                                                          const api::ColumnGroupFile& file,
                                                          const std::shared_ptr<arrow::Schema>& read_schema,
                                                          const std::vector<std::string>& needed_columns,
                                                          const std::string& predicate) {
  return folly::makeSemiFuture().deferValue(
      [storage_context = tracing::Capture(), metadata = std::move(metadata), file, read_schema, needed_columns,
       predicate](folly::Unit) -> arrow::Result<std::shared_ptr<VortexFormatReader>> {
        tracing::ContextScope storage_scope(storage_context);
        tracing::StartCurrent();
        return create_from_metadata(std::move(metadata), file, read_schema, needed_columns, predicate);
      });
}

VortexFormatReader::VortexFormatReader(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                       const std::shared_ptr<arrow::Schema>& schema,
                                       const std::string& path,
                                       const std::shared_ptr<const milvus_storage::api::Properties>& properties,
                                       const std::vector<std::string>& needed_columns,
                                       uint64_t file_size,
                                       uint64_t footer_size)
    : fs_holder_(std::make_shared<FileSystemWrapper>(fs)),
      proj_cols_(needed_columns),
      path_(path),
      read_schema_(schema),
      properties_(properties),
      file_size_(file_size),
      footer_size_(footer_size),
      vxfile_(nullptr) {}

VortexFormatReader::~VortexFormatReader() = default;

arrow::Result<std::optional<bool>> VortexFormatReader::parse_split_row_indices_override(const std::string& mode) {
  if (mode == "auto") {
    return std::nullopt;
  }
  if (mode == "true") {
    return true;
  }
  if (mode == "false") {
    return false;
  }
  return arrow::Status::Invalid(fmt::format("Invalid Vortex split row indices mode: {}", mode));
}

VortexFormatReader::VortexFormatReader(MetaTrait::MetadataPtr metadata,
                                       uint64_t file_size,
                                       uint64_t footer_size,
                                       const std::shared_ptr<arrow::Schema>& read_schema,
                                       const std::vector<std::string>& needed_columns)
    : fs_holder_(metadata->payload.fs_holder),
      proj_cols_(needed_columns),
      path_(metadata->path),
      read_schema_(read_schema),
      properties_(metadata->payload.properties),
      file_size_(file_size),
      footer_size_(footer_size),
      file_schema_(metadata->file_schema),
      logical_chunk_rows_(metadata->payload.logical_chunk_rows),
      column_memory_weights_(metadata->payload.column_memory_weights),
      row_group_infos_(metadata->row_group_infos),
      vxfile_(metadata->payload.vxfile) {
  if (read_schema_ && read_schema_->num_fields() == 0) {
    read_schema_ = nullptr;
  }
}

arrow::Status VortexFormatReader::open() {
  return tracing::Run(
      "storage.metadata.load",
      [&]() -> arrow::Status {
        assert(!vxfile_);

        ARROW_ASSIGN_OR_RAISE(logical_chunk_rows_, api::GetValue<uint64_t>(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS));
        ARROW_ASSIGN_OR_RAISE(auto split_row_indices_mode,
                              api::GetValue<std::string>(properties_, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES));
        ARROW_ASSIGN_OR_RAISE(split_row_indices_, parse_split_row_indices_override(split_row_indices_mode));
        if (read_schema_ && read_schema_->num_fields() == 0) {
          read_schema_ = nullptr;
        }
        ARROW_ASSIGN_OR_RAISE(const bool cache_initial_read,
                              api::GetValue<bool>(properties_, PROPERTY_READER_VORTEX_CACHE_INITIAL_READ));
        auto vxfile = VortexFile::OpenUnique(reinterpret_cast<uint8_t*>(fs_holder_.get()), path_, file_size_, footer_size_,
                                             cache_initial_read);
        if (!vxfile.ok()) {
          return MakeBridgeErrorStatus("Failed to open vortex file", vxfile.status());
        }
        vxfile_ = std::move(vxfile).ValueUnsafe();

        // Always derive full file schema from file metadata
        ARROW_ASSIGN_OR_RAISE(file_schema_, import_vortex_file_schema(*vxfile_));

        ARROW_ASSIGN_OR_RAISE(auto row_ranges, get_vortex_splits(*vxfile_));
        auto memory_size_estimate =
            estimate_memory_sizes(*vxfile_, static_cast<size_t>(file_schema_->num_fields()), path_);
        ARROW_ASSIGN_OR_RAISE(
            row_group_infos_,
            create_row_group_infos(vxfile_->RowCount(), recalc_row_ranges(row_ranges, logical_chunk_rows_),
                                   memory_size_estimate));
        column_memory_weights_ =
            memory_size_estimate
                ? std::make_shared<const std::vector<uint64_t>>(std::move(memory_size_estimate->column_sizes))
                : nullptr;

        return load_statistics();
      },
      false, "open", "vortex");
}

folly::SemiFuture<arrow::Status> VortexFormatReader::open_async() {
  return tracing::RunNativeAsync(
      "storage.metadata.load",
      [&](tracing::OperationTrace trace) -> folly::SemiFuture<arrow::Status> {
        assert(!vxfile_);

        // Keep the reader alive until the asynchronous open finishes.
        auto self = shared_from_this();

        // Validate configuration synchronously so no Rust task is spawned for an
        // invalid reader setup.
        auto logical_chunk_rows_result = api::GetValue<uint64_t>(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS);
        if (!logical_chunk_rows_result.ok()) {
          return folly::makeSemiFuture(logical_chunk_rows_result.status());
        }
        logical_chunk_rows_ = std::move(logical_chunk_rows_result).ValueUnsafe();

        auto split_row_indices_mode_result =
            api::GetValue<std::string>(properties_, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES);
        if (!split_row_indices_mode_result.ok()) {
          return folly::makeSemiFuture(split_row_indices_mode_result.status());
        }
        auto split_row_indices_result =
            parse_split_row_indices_override(std::move(split_row_indices_mode_result).ValueUnsafe());
        if (!split_row_indices_result.ok()) {
          return folly::makeSemiFuture(split_row_indices_result.status());
        }
        split_row_indices_ = std::move(split_row_indices_result).ValueUnsafe();
        FOLLY_ARROW_ASSIGN_OR_RAISE(const auto enable_statistics,
                                    api::GetValue<bool>(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC));
        if (read_schema_ && read_schema_->num_fields() == 0) {
          read_schema_ = nullptr;
        }

        FOLLY_ARROW_ASSIGN_OR_RAISE(const bool cache_initial_read,
                                  api::GetValue<bool>(properties_, PROPERTY_READER_VORTEX_CACHE_INITIAL_READ));
        auto ctx = std::make_unique<VortexOpenAsyncContext>(trace, enable_statistics);
        auto semi_future = ctx->promise.getSemiFuture();
        // The callback imports the owned Rust handle and publishes reader state only
        // after schema and logical chunk metadata have both been derived successfully.
        ctx->initialize = [storage_context = tracing::Capture(), self](uintptr_t handle) -> arrow::Status {
          tracing::ContextScope storage_scope(storage_context);
          tracing::StartCurrent();
          ARROW_ASSIGN_OR_RAISE(auto vxfile_unique, VortexFile::FromRawHandle(handle));
          auto vxfile = std::shared_ptr<VortexFile>(std::move(vxfile_unique));
          ARROW_ASSIGN_OR_RAISE(auto file_schema, import_vortex_file_schema(*vxfile));
          ARROW_ASSIGN_OR_RAISE(auto row_ranges, get_vortex_splits(*vxfile));
          auto memory_size_estimate =
              estimate_memory_sizes(*vxfile, static_cast<size_t>(file_schema->num_fields()), self->path_);
          ARROW_ASSIGN_OR_RAISE(
              auto row_group_infos,
              create_row_group_infos(vxfile->RowCount(), recalc_row_ranges(row_ranges, self->logical_chunk_rows_),
                                     memory_size_estimate));
          auto column_memory_weights =
              memory_size_estimate
                  ? std::make_shared<const std::vector<uint64_t>>(std::move(memory_size_estimate->column_sizes))
                  : nullptr;
          self->vxfile_ = std::move(vxfile);
          self->file_schema_ = std::move(file_schema);
          self->column_memory_weights_ = std::move(column_memory_weights);
          self->row_group_infos_ = std::move(row_group_infos);
          return arrow::Status::OK();
        };
        // Validation failures may call back synchronously, so transfer ownership
        // before crossing the FFI boundary.
        auto* raw_ctx = ctx.release();

        vortex_open_file_async(reinterpret_cast<uint8_t*>(fs_holder_.get()), path_.data(), path_.size(), file_size_,
                               footer_size_, cache_initial_read, vortex_open_async_callback, raw_ctx);
        if (!enable_statistics) {
          return semi_future;
        }
        // A successful footer open is only the first stage when statistics are requested.
        return std::move(semi_future)
            .deferValue(tracing::Bind([self](arrow::Status status) -> folly::SemiFuture<arrow::Status> {
              FOLLY_ARROW_RETURN_NOT_OK(status);
              return self->load_statistics_async().deferValue([self](arrow::Status status) {
                if (!status.ok()) {
                  self->vxfile_.reset();
                }
                return status;
              });
            }))
            .defer([trace](folly::Try<arrow::Status>&& result) {
              trace.Finish(result.hasException() ? arrow::Status::UnknownError("exception") : result.value());
              return std::move(result);
            });
      },
      "open_async", "vortex");
}

std::shared_ptr<arrow::Schema> VortexFormatReader::get_schema() const { return file_schema_; }

arrow::Status VortexFormatReader::set_predicate(const std::string& predicate) {
  if (predicate.empty()) {
    return arrow::Status::OK();
  }
  if (!file_schema_) {
    return arrow::Status::Invalid("predicate set before file schema is available");
  }
  ARROW_ASSIGN_OR_RAISE(auto maybe_expr, parse_predicate_for_schema(predicate, file_schema_));
  if (maybe_expr.has_value()) {
    parsed_predicate_ = std::make_unique<expr::Expr>(std::move(*maybe_expr));
  }
  return arrow::Status::OK();
}

arrow::Result<std::vector<uint64_t>> VortexFormatReader::row_ranges() const {
  assert(vxfile_);
  return vxfile_->Splits();
}

size_t VortexFormatReader::rows() const {
  assert(vxfile_);
  return vxfile_->RowCount();
}

arrow::Result<std::shared_ptr<arrow::Schema>> VortexFormatReader::output_schema() const {
  if (read_schema_) {
    return read_schema_;
  }
  return project_schema(file_schema_, proj_cols_);
}

arrow::Result<std::vector<ChunkMetadata>> VortexFormatReader::get_chunk_metadatas() {
  assert(vxfile_);
  return row_group_infos_;
}

arrow::Result<std::vector<uint64_t>> VortexFormatReader::get_rg_column_memsz(int64_t row_group_index) const {
  if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
    return arrow::Status::Invalid(
        fmt::format("Vortex row group index {} out of range {}", row_group_index, row_group_infos_.size()));
  }
  if (!row_group_infos_[row_group_index].memory_size_available || !column_memory_weights_) {
    return arrow::Status::NotImplemented("Vortex column memory size statistics are not available");
  }
  return DistributeMemorySizes(row_group_infos_[row_group_index].memory_size, *column_memory_weights_);
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>> VortexFormatReader::get_chunk(const int& row_group_index) {
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::shared_ptr<arrow::RecordBatch>> {
        assert(vxfile_);
        if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
          return arrow::Status::Invalid(
              fmt::format("Vortex row group index {} out of range {}", row_group_index, row_group_infos_.size()));
        }
        ARROW_ASSIGN_OR_RAISE(auto chunkedarray,
                              blocking_read(row_group_infos_[row_group_index].start_offset,
                                            row_group_infos_[row_group_index].end_offset, kLargeCoalescingWindow));
        assert(chunkedarray != nullptr);

        if (chunkedarray->num_chunks() == 0) {
          ARROW_ASSIGN_OR_RAISE(auto output_schema,
                                output_schema_for_empty_batch(file_schema_, read_schema_, proj_cols_, path_));
          return arrow::RecordBatch::MakeEmpty(output_schema);
        }

        assert(chunkedarray->num_chunks() == 1);
        ARROW_ASSIGN_OR_RAISE(auto rb, arrow::RecordBatch::FromStructArray(chunkedarray->chunk(0)));
        return rb;
      },
      false, "get_chunk", "vortex");
}

arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> VortexFormatReader::get_chunks(
    const std::vector<int>& rg_indices_in_file) {
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> {
        assert(vxfile_);
        std::vector<std::shared_ptr<arrow::RecordBatch>> rbs;
        if (rg_indices_in_file.empty()) {
          return rbs;
        }

#ifndef NDEBUG
        // verify rg_indices_in_file have been sorted
        for (size_t i = 1; i < rg_indices_in_file.size(); ++i) {
          assert(rg_indices_in_file[i] >= rg_indices_in_file[i - 1]);
        }
#endif

        std::vector<std::pair<uint64_t, uint64_t>> rg_idx_ranges;
        for (const auto row_group_index : rg_indices_in_file) {
          if (row_group_index < 0 || static_cast<size_t>(row_group_index) >= row_group_infos_.size()) {
            return arrow::Status::Invalid(
                fmt::format("Vortex row group index {} out of range {}", row_group_index, row_group_infos_.size()));
          }
        }

        // calc continuous ranges
        // ex. [1, 2, 3, 5] -> [(1, 3), (5, 5)]
        size_t start_idx = 0;
        for (size_t i = 1; i < rg_indices_in_file.size(); ++i) {
          if (rg_indices_in_file[i] != rg_indices_in_file[i - 1] + 1) {
            rg_idx_ranges.emplace_back(rg_indices_in_file[start_idx], rg_indices_in_file[i - 1]);
            start_idx = i;
          }
        }

        if (start_idx < rg_indices_in_file.size()) {
          rg_idx_ranges.emplace_back(rg_indices_in_file[start_idx], rg_indices_in_file.back());
        }

        for (const auto& rg_range : rg_idx_ranges) {
          // load continuous chunks in one read
          const auto& start_rg_info = row_group_infos_[rg_range.first];
          const auto& end_rg_info = row_group_infos_[rg_range.second];

          ARROW_ASSIGN_OR_RAISE(auto chunked_array, blocking_read(start_rg_info.start_offset, end_rg_info.end_offset,
                                                                  kLargeCoalescingWindow));
          // assign to rbs
          for (size_t j = 0; j < chunked_array->num_chunks(); ++j) {
            ARROW_ASSIGN_OR_RAISE(auto rb, arrow::RecordBatch::FromStructArray(chunked_array->chunk(j)));
            rbs.emplace_back(rb);
          }
        }

        return rbs;
      },
      false, "get_chunks", "vortex");
}

arrow::Result<std::shared_ptr<FormatReader>> VortexFormatReader::clone_reader() {
  assert(vxfile_);  // already opened
  return this->shared_from_this();
}

arrow::Result<ArrowArrayStream> VortexFormatReader::read_with_plan(const VortexReadPlan& plan) {
  if (!vxfile_) {
    return arrow::Status::Invalid("VortexFormatReader is not opened");
  }

  ARROW_ASSIGN_OR_RAISE(auto scan_builder, vxfile_->CreateScanBuilder(kSmallCoalescingWindow));
  if (split_row_indices_.has_value()) {
    scan_builder.WithSplitRowIndices(*split_row_indices_);
  }
  if (!proj_cols_.empty()) {
    scan_builder.WithProjection(build_projection(proj_cols_));
  }

  if (read_schema_) {
    ARROW_ASSIGN_OR_RAISE(auto c_arrow_schema, export_c_arrow_schema(read_schema_));
    ARROW_RETURN_NOT_OK(
        MakeBridgeErrorStatus("Failed to read vortex file with plan", scan_builder.WithOutputSchema(c_arrow_schema)));
  }

  if (plan.apply_predicate) {
    ARROW_ASSIGN_OR_RAISE(auto parsed_predicate, parse_predicate_for_schema(plan.predicate, file_schema_));
    if (parsed_predicate.has_value()) {
      scan_builder.WithFilter(*parsed_predicate);
    }
  }

  ARROW_RETURN_NOT_OK(apply_read_plan_selection(&scan_builder, plan, vxfile_->RowCount(), path_));

  auto stream = std::move(scan_builder).IntoStream();
  if (!stream.ok()) {
    return MakeBridgeErrorStatus("Failed to read vortex file with plan", stream.status());
  }
  return std::move(stream).ValueOrDie();
}

arrow::Result<ArrowArrayStream> VortexFormatReader::read_row_ids_with_plan(const VortexReadPlan& plan) {
  if (!vxfile_) {
    return arrow::Status::Invalid("VortexFormatReader is not opened");
  }

  ARROW_ASSIGN_OR_RAISE(auto scan_builder, vxfile_->CreateScanBuilder(kSmallCoalescingWindow));
  if (split_row_indices_.has_value()) {
    scan_builder.WithSplitRowIndices(*split_row_indices_);
  }
  scan_builder.WithRowIndicesProjection("__milvus_row_id");

  if (plan.apply_predicate) {
    ARROW_ASSIGN_OR_RAISE(auto parsed_predicate, parse_predicate_for_schema(plan.predicate, file_schema_));
    if (parsed_predicate.has_value()) {
      scan_builder.WithFilter(*parsed_predicate);
    }
  }

  ARROW_RETURN_NOT_OK(apply_read_plan_selection(&scan_builder, plan, vxfile_->RowCount(), path_));
  auto stream = std::move(scan_builder).IntoStream();
  if (!stream.ok()) {
    return MakeBridgeErrorStatus("Failed to read vortex row ids with plan", stream.status());
  }
  return std::move(stream).ValueOrDie();
}

arrow::Result<ArrowArrayStream> VortexFormatReader::read(uint64_t row_start,
                                                         uint64_t row_end,
                                                         const ffi::CoalescingWindow& coalescing_window) {
  ARROW_ASSIGN_OR_RAISE(auto scan_builder, vxfile_->CreateScanBuilder(coalescing_window));
  if (!proj_cols_.empty()) {
    scan_builder.WithProjection(build_projection(proj_cols_));
  }

  if (read_schema_) {
    ARROW_ASSIGN_OR_RAISE(auto c_arrow_schema, export_c_arrow_schema(read_schema_));
    ARROW_RETURN_NOT_OK(
        MakeBridgeErrorStatus("Failed to read vortex file", scan_builder.WithOutputSchema(c_arrow_schema)));
  }

  if (parsed_predicate_) {
    scan_builder.WithFilter(*parsed_predicate_);
  }

  scan_builder.WithRowRange(row_start, row_end);
  auto stream = std::move(scan_builder).IntoStream();
  if (!stream.ok()) {
    return MakeBridgeErrorStatus("Failed to read vortex file", stream.status());
  }
  return std::move(stream).ValueOrDie();
}

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> VortexFormatReader::streaming_read(
    uint64_t row_start, uint64_t row_end, const ffi::CoalescingWindow& coalescing_window) {
  ARROW_ASSIGN_OR_RAISE(auto array_stream, read(row_start, row_end, coalescing_window));
  auto reader_result = arrow::ImportRecordBatchReader(&array_stream);
  if (!reader_result.ok()) {
    return MakeBridgeErrorStatus("Failed to import vortex record batch reader", reader_result.status());
  }
  return internal::WrapVortexRecordBatchReader(reader_result.ValueOrDie());
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>> VortexFormatReader::blocking_read(
    uint64_t row_start, uint64_t row_end, const ffi::CoalescingWindow& coalescing_window) {
  ARROW_ASSIGN_OR_RAISE(auto array_stream, read(row_start, row_end, coalescing_window));
  auto chunked_array_result = arrow::ImportChunkedArray(&array_stream);
  if (!chunked_array_result.ok()) {
    return MakeBridgeErrorStatus("Failed to import vortex chunked array", chunked_array_result.status());
  }
  return chunked_array_result.ValueOrDie();
}

arrow::Result<std::shared_ptr<arrow::Table>> VortexFormatReader::take(const std::vector<int64_t>& row_indices) {
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::shared_ptr<arrow::Table>> {
        assert(vxfile_);
        ARROW_ASSIGN_OR_RAISE(auto scan_builder, vxfile_->CreateScanBuilder(kSmallCoalescingWindow));
        if (!proj_cols_.empty()) {
          scan_builder.WithProjection(build_projection(proj_cols_));
        }

        if (read_schema_) {
          ARROW_ASSIGN_OR_RAISE(auto c_arrow_schema, export_c_arrow_schema(read_schema_));
          ARROW_RETURN_NOT_OK(
              MakeBridgeErrorStatus("Failed to take from vortex file", scan_builder.WithOutputSchema(c_arrow_schema)));
        }

        ARROW_ASSIGN_OR_RAISE(auto include_indices,
                              validate_and_cast_row_indices(row_indices, vxfile_->RowCount(), path_));
        scan_builder.WithIncludeByIndex(include_indices.data(), include_indices.size());

        auto array_stream = std::move(scan_builder).IntoStream();
        if (!array_stream.ok()) {
          return MakeBridgeErrorStatus("Failed to take from vortex file", array_stream.status());
        }
        auto stream = std::move(array_stream).ValueOrDie();
        auto chunkedarray_result = arrow::ImportChunkedArray(&stream);
        if (!chunkedarray_result.ok()) {
          return MakeBridgeErrorStatus("Failed to import vortex take result", chunkedarray_result.status());
        }
        auto chunkedarray = chunkedarray_result.ValueOrDie();

        // out of range
        if (chunkedarray->num_chunks() == 0) {
          return arrow::Status::Invalid(fmt::format("out of row range[0, {}].", vxfile_->RowCount()));
        }

        std::vector<std::shared_ptr<arrow::RecordBatch>> rbs;
        for (size_t i = 0; i < chunkedarray->num_chunks(); ++i) {
          ARROW_ASSIGN_OR_RAISE(auto rb, arrow::RecordBatch::FromStructArray(chunkedarray->chunk(i)));
          rbs.emplace_back(rb);
        }

        return arrow::Table::FromRecordBatches(rbs);
      },
      false, "take", "vortex");
}

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> VortexFormatReader::read_with_range(
    const uint64_t& start_offset, const uint64_t& end_offset) {
  return tracing::Run(
      "storage.format.read",
      [&]() -> arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> {
        assert(vxfile_);
        return streaming_read(start_offset, end_offset, kLargeCoalescingWindow);
      },
      false, "read_with_range", "vortex");
}

arrow::Result<uint64_t> VortexFormatReader::total_mem_usage() {
  ARROW_ASSIGN_OR_RAISE(auto column_sizes,
                        get_column_uncompressed_sizes(*vxfile_, static_cast<size_t>(file_schema_->num_fields())));
  return compute_total_mem_usage(column_sizes);
}

template <typename T>
struct VortexAsyncContext {
  explicit VortexAsyncContext(tracing::OperationTrace trace) : trace(std::move(trace)) {}
  tracing::OperationTrace trace;
  void Complete(arrow::Result<T> result) {
    trace.Finish(result.status());
    promise.setValue(std::move(result));
  }
  folly::Promise<arrow::Result<T>> promise;
  // Rust writes the owned C stream here before invoking a success callback.
  ArrowArrayStream stream{};

  ~VortexAsyncContext() noexcept {
    // Arrow clears release after taking ownership; otherwise this context still
    // owns the Rust stream and must release it on every exit path.
    if (stream.release) {
      stream.release(&stream);
    }
  }
};

static void vortex_take_async_callback(void* ctx_raw,
                                       ArrowArrayStream* /*out_stream*/,
                                       const char* error_msg) noexcept {
  // Reclaim the callback context exactly once after Rust finishes the scan.
  std::unique_ptr<VortexAsyncContext<std::shared_ptr<arrow::Table>>> ctx(
      static_cast<VortexAsyncContext<std::shared_ptr<arrow::Table>>*>(ctx_raw));
  std::unique_ptr<char, decltype(&vortex_free_error_string)> error(const_cast<char*>(error_msg),
                                                                   &vortex_free_error_string);

  try {
    tracing::ContextScope scope(ctx->trace.context());
    if (error) {
      ctx->Complete(MakeBridgeErrorStatus("Failed to take from vortex file", error.get()));
      return;
    }

    // Rust has already collected the scan and written its C stream into the
    // context. Importing it transfers the stream into Arrow-owned objects.
    auto result = arrow::ImportChunkedArray(&ctx->stream);
    if (!result.ok()) {
      ctx->Complete(MakeBridgeErrorStatus("Failed to import vortex take result", result.status()));
      return;
    }

    auto chunked_array = result.ValueUnsafe();
    if (chunked_array->num_chunks() == 0) {
      ctx->Complete(arrow::Status::Invalid("take_async: empty result"));
      return;
    }

    // A Vortex take is exported as struct-array chunks; convert each chunk back
    // to a RecordBatch before assembling the public Table result.
    std::vector<std::shared_ptr<arrow::RecordBatch>> rbs;
    rbs.reserve(chunked_array->num_chunks());
    for (int i = 0; i < chunked_array->num_chunks(); ++i) {
      auto rb = arrow::RecordBatch::FromStructArray(chunked_array->chunk(i));
      if (!rb.ok()) {
        ctx->Complete(rb.status());
        return;
      }
      rbs.emplace_back(rb.ValueUnsafe());
    }

    ctx->Complete(arrow::Table::FromRecordBatches(rbs));
  } catch (const std::exception& e) {
    set_vortex_callback_exception(ctx->promise, ctx->trace, "Failed to process vortex take result", e.what());
  } catch (...) {
    set_vortex_callback_exception(ctx->promise, ctx->trace, "Failed to process vortex take result",
                                  "unknown exception");
  }
}

static void vortex_record_batch_reader_async_callback(void* ctx_raw,
                                                      ArrowArrayStream* /*out_stream*/,
                                                      const char* error_msg) noexcept {
  // Reclaim the callback context exactly once after Rust publishes the stream.
  std::unique_ptr<VortexAsyncContext<std::shared_ptr<arrow::RecordBatchReader>>> ctx(
      static_cast<VortexAsyncContext<std::shared_ptr<arrow::RecordBatchReader>>*>(ctx_raw));
  std::unique_ptr<char, decltype(&vortex_free_error_string)> error(const_cast<char*>(error_msg),
                                                                   &vortex_free_error_string);

  try {
    tracing::ContextScope scope(ctx->trace.context());
    if (error) {
      ctx->Complete(MakeBridgeErrorStatus("Failed to read vortex file", error.get()));
      return;
    }

    // The Rust task has finished collecting before this callback runs. The reader
    // therefore exposes materialized batches rather than a live Tokio stream.
    auto reader_result = arrow::ImportRecordBatchReader(&ctx->stream);
    if (!reader_result.ok()) {
      ctx->Complete(MakeBridgeErrorStatus("Failed to import vortex record batch reader", reader_result.status()));
      return;
    }
    ctx->Complete(internal::WrapVortexRecordBatchReader(reader_result.ValueOrDie()));
  } catch (const std::exception& e) {
    set_vortex_callback_exception(ctx->promise, ctx->trace, "Failed to process vortex record batch result", e.what());
  } catch (...) {
    set_vortex_callback_exception(ctx->promise, ctx->trace, "Failed to process vortex record batch result",
                                  "unknown exception");
  }
}

arrow::Status VortexFormatReader::load_statistics() {
  auto status = load_statistics_async().get();
  if (!status.ok()) {
    vxfile_.reset();
  }
  return status;
}

folly::SemiFuture<arrow::Status> VortexFormatReader::load_statistics_async() {
  FOLLY_ARROW_ASSIGN_OR_RAISE(const auto enable_statistics,
                              api::GetValue<bool>(properties_, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC));
  if (row_group_infos_.empty() || !enable_statistics) {
    return folly::makeSemiFuture(arrow::Status::OK());
  }
  FOLLY_ARROW_ASSIGN_OR_RAISE(const auto zone_count, vxfile_->RowGroupZoneMapCount());
  if (zone_count == 0) {
    return folly::makeSemiFuture(arrow::Status::OK());
  }

  using Context = VortexAsyncContext<std::shared_ptr<arrow::RecordBatchReader>>;
  auto ctx = std::make_unique<Context>(tracing::OperationTrace{});
  auto future = ctx->promise.getSemiFuture();
  auto* raw = ctx.release();
  auto submitted = vxfile_->ReadRowGroupZoneMapsAsync(raw->stream, vortex_record_batch_reader_async_callback, raw);
  if (!submitted.ok()) {
    std::unique_ptr<Context> failed(raw);
    failed->promise.setValue(std::move(submitted));
  }

  return std::move(future).deferValue([this](arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> result) {
    ARROW_ASSIGN_OR_RAISE(auto reader, std::move(result));
    std::shared_ptr<arrow::RecordBatch> zones;
    ARROW_RETURN_NOT_OK(reader->ReadNext(&zones));
    if (!zones || zones->num_rows() == 0) {
      return arrow::Status::OK();
    }
    return ApplyZoneMapStatistics(*zones, row_group_infos_);
  });
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> VortexFormatReader::take_async(
    const std::vector<int64_t>& row_indices) {
  return tracing::RunNativeAsync(
      "storage.format.read",
      [&](tracing::OperationTrace trace) -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> {
        assert(vxfile_);

        // Configure one native scan from the already-open Vortex file. Actual scan
        // execution is handed to the shared Rust Tokio runtime below.
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto scan_builder, vxfile_->CreateScanBuilder(kSmallCoalescingWindow));
        // Projection is pushed into Vortex so unneeded columns are not materialized.
        if (!proj_cols_.empty()) {
          scan_builder.WithProjection(build_projection(proj_cols_));
        }

        // read_schema_ carries logical Arrow types that may require conversion on the
        // Rust side; it is independent of the physical column projection above.
        if (read_schema_) {
          FOLLY_ARROW_ASSIGN_OR_RAISE(auto c_schema, export_c_arrow_schema(read_schema_));
          FOLLY_ARROW_RETURN_NOT_OK(
              MakeBridgeErrorStatus("Failed to take from vortex file", scan_builder.WithOutputSchema(c_schema)));
        }

        // The bridge accepts unsigned file-local indices. Validate before the FFI
        // handoff and attach the exact sparse-row selection to the scan.
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto include_indices,
                                    validate_and_cast_row_indices(row_indices, vxfile_->RowCount(), path_));
        scan_builder.WithIncludeByIndex(include_indices.data(), include_indices.size());

        auto ctx = std::make_unique<VortexAsyncContext<std::shared_ptr<arrow::Table>>>(trace);
        auto semi_future = ctx->promise.getSemiFuture();
        // Rust consumes the scan handle and may invoke the callback synchronously on
        // setup failure, so hand off the callback context before the FFI call.
        uintptr_t handle = std::move(scan_builder).IntoRawHandle();
        auto* raw_ctx = ctx.release();

        // This call schedules collection on Tokio. The Folly promise is only the C++
        // completion bridge; a caller-supplied Folly executor does not run the scan.
        vortex_scan_collect_async(handle, &raw_ctx->stream, vortex_take_async_callback, static_cast<void*>(raw_ctx));
        return semi_future;
      },
      "take_async", "vortex");
}

folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> VortexFormatReader::read_with_range_async(
    uint64_t start_offset, uint64_t end_offset) {
  return tracing::RunNativeAsync(
      "storage.format.read",
      [&](tracing::OperationTrace trace)
          -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>> {
        assert(vxfile_);

        // Match the synchronous range path's I/O coalescing. The first call may
        // synchronously create a cached view, but it reuses the already-loaded footer.
        FOLLY_ARROW_ASSIGN_OR_RAISE(auto scan_builder, vxfile_->CreateScanBuilder(kLargeCoalescingWindow));
        // Push projection, logical output conversion, predicate, and the half-open
        // file-local row range into a single native scan before handing it to Rust.
        if (!proj_cols_.empty()) {
          scan_builder.WithProjection(build_projection(proj_cols_));
        }

        if (read_schema_) {
          FOLLY_ARROW_ASSIGN_OR_RAISE(auto c_schema, export_c_arrow_schema(read_schema_));
          FOLLY_ARROW_RETURN_NOT_OK(
              MakeBridgeErrorStatus("Failed to read vortex file", scan_builder.WithOutputSchema(c_schema)));
        }

        if (parsed_predicate_) {
          scan_builder.WithFilter(*parsed_predicate_);
        }

        // Vortex interprets this as the file-local interval [start_offset, end_offset).
        scan_builder.WithRowRange(start_offset, end_offset);

        auto ctx = std::make_unique<VortexAsyncContext<std::shared_ptr<arrow::RecordBatchReader>>>(trace);
        auto semi_future = ctx->promise.getSemiFuture();
        // Rust consumes the scan handle and may invoke the callback synchronously on
        // setup failure, so hand off the callback context before the FFI call.
        uintptr_t handle = std::move(scan_builder).IntoRawHandle();
        auto* raw_ctx = ctx.release();

        // Rust collects the selected batches on Tokio, writes the Arrow C stream into
        // raw_ctx, and invokes the callback that fulfills this Folly future.
        vortex_scan_collect_async(handle, &raw_ctx->stream, vortex_record_batch_reader_async_callback,
                                  static_cast<void*>(raw_ctx));
        return semi_future;
      },
      "read_with_range_async", "vortex");
}

}  // namespace milvus_storage::vortex
