// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "vortex/vortex_bridge.h"

#include <optional>
#include <string>
#include <string_view>

#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>

#include "common/key_retriever_c.h"
#include "runtime/bridge_util.h"

namespace milvus_storage::vortex {
namespace {

class VortexErrorTranslatingReader final : public arrow::RecordBatchReader {
  public:
  explicit VortexErrorTranslatingReader(std::shared_ptr<arrow::RecordBatchReader> inner) : inner_(std::move(inner)) {}

  std::shared_ptr<arrow::Schema> schema() const override { return inner_->schema(); }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) override {
    return MakeBridgeErrorStatus("Failed to read vortex record batch", inner_->ReadNext(batch));
  }

  arrow::Status Close() override {
    return MakeBridgeErrorStatus("Failed to close vortex record batch reader", inner_->Close());
  }

  private:
  std::shared_ptr<arrow::RecordBatchReader> inner_;
};

}  // namespace

namespace internal {
std::shared_ptr<arrow::RecordBatchReader> WrapVortexRecordBatchReader(std::shared_ptr<arrow::RecordBatchReader> inner) {
  return std::make_shared<VortexErrorTranslatingReader>(std::move(inner));
}
}  // namespace internal

uint64_t VortexEofSize() { return ffi::vortex_eof_size(); }

arrow::Result<uint64_t> VortexRequiredFooterTailSize(const uint8_t* tail_bytes, size_t tail_len, uint64_t file_size) {
  static constexpr uint8_t kEmptyByte = 0;
  const uint8_t* safe_ptr = tail_len == 0 ? &kEmptyByte : tail_bytes;
  return CatchRustResult<uint64_t>([&]() {
    return ffi::vortex_required_footer_tail_size(rust::Slice<const uint8_t>(safe_ptr, tail_len), file_size);
  });
}

namespace dtype {

DType null() { return DType(ffi::dtype_null()); }

DType bool_(bool nullable) { return DType(ffi::dtype_bool(nullable)); }

DType primitive(PType ptype, bool nullable) {
  return DType(ffi::dtype_primitive(static_cast<ffi::PType>(ptype), nullable));
}

DType int8(bool nullable) { return primitive(PType::I8, nullable); }

DType int16(bool nullable) { return primitive(PType::I16, nullable); }

DType int32(bool nullable) { return primitive(PType::I32, nullable); }

DType int64(bool nullable) { return primitive(PType::I64, nullable); }

DType uint8(bool nullable) { return primitive(PType::U8, nullable); }

DType uint16(bool nullable) { return primitive(PType::U16, nullable); }

DType uint32(bool nullable) { return primitive(PType::U32, nullable); }

DType uint64(bool nullable) { return primitive(PType::U64, nullable); }

DType float16(bool nullable) { return primitive(PType::F16, nullable); }

DType float32(bool nullable) { return primitive(PType::F32, nullable); }

DType float64(bool nullable) { return primitive(PType::F64, nullable); }

DType decimal(uint8_t precision, int8_t scale, bool nullable) {
  return DType(ffi::dtype_decimal(precision, scale, nullable));
}

DType utf8(bool nullable) { return DType(ffi::dtype_utf8(nullable)); }

DType binary(bool nullable) { return DType(ffi::dtype_binary(nullable)); }

arrow::Result<DType> from_arrow(struct ArrowSchema& schema, bool non_nullable) {
  return CatchRustResult<DType>(
      [&]() { return DType(ffi::from_arrow(reinterpret_cast<uint8_t*>(&schema), non_nullable)); });
}
// Methods
std::string DType::ToString() const {
  auto rust_str = impl_->to_string();
  return {rust_str.data(), rust_str.length()};
}
}  // namespace dtype

namespace expr {

Expr literal(Scalar scalar) { return Expr(ffi::literal(std::move(scalar).IntoImpl())); }

Expr root() { return Expr(ffi::root()); }

Expr column(std::string_view name) { return Expr(ffi::column(rust::String(name.data(), name.length()))); }

Expr get_item(std::string_view field, Expr child) {
  return Expr(ffi::get_item(rust::String(field.data(), field.length()), std::move(child).IntoImpl()));
}

Expr not_(Expr child) { return Expr(ffi::not_(std::move(child).IntoImpl())); }

Expr is_null(Expr child) { return Expr(ffi::is_null(std::move(child).IntoImpl())); }

// Macro to define binary operator functions
#define DEFINE_BINARY_OP(name) \
  Expr name(Expr lhs, Expr rhs) { return Expr(ffi::name(std::move(lhs).IntoImpl(), std::move(rhs).IntoImpl())); }

DEFINE_BINARY_OP(eq)
DEFINE_BINARY_OP(not_eq_)
DEFINE_BINARY_OP(gt)
DEFINE_BINARY_OP(gt_eq)
DEFINE_BINARY_OP(lt)
DEFINE_BINARY_OP(lt_eq)
DEFINE_BINARY_OP(and_)
DEFINE_BINARY_OP(or_)
DEFINE_BINARY_OP(checked_add)

#undef DEFINE_BINARY_OP

Expr select(const std::vector<std::string_view>& fields, Expr child) {
  ::rust::Vec<::rust::String> rs_fields;
  for (auto f : fields) {
    rs_fields.emplace_back(f.data(), f.length());
  }
  return Expr(ffi::select(rs_fields, std::move(child).IntoImpl()));
}

arrow::Result<std::optional<Expr>> parse_predicate(const std::string& predicate,
                                                   const std::vector<PredicateColumn>& schema) {
  rust::Vec<rust::String> names;
  rust::Vec<uint8_t> tags;
  for (const auto& c : schema) {
    names.push_back(rust::String(c.name));
    tags.push_back(c.type_tag);
  }
  ARROW_ASSIGN_OR_RAISE(auto parsed, CatchRustResult<rust::Box<ffi::ParsedPredicate>>([&]() {
                          return ffi::parse_predicate_string(rust::Str(predicate.data(), predicate.length()),
                                                             std::move(names), std::move(tags));
                        }));
  if (!parsed->has_filter()) {
    return std::nullopt;
  }
  return Expr(parsed->take_filter());
}

}  // namespace expr

namespace scalar {

Scalar bool_(bool value) { return Scalar(ffi::bool_scalar_new(value)); }

Scalar int8(int8_t value) { return Scalar(ffi::i8_scalar_new(value)); }

Scalar int16(int16_t value) { return Scalar(ffi::i16_scalar_new(value)); }

Scalar int32(int32_t value) { return Scalar(ffi::i32_scalar_new(value)); }

Scalar int64(int64_t value) { return Scalar(ffi::i64_scalar_new(value)); }

Scalar uint8(uint8_t value) { return Scalar(ffi::u8_scalar_new(value)); }

Scalar uint16(uint16_t value) { return Scalar(ffi::u16_scalar_new(value)); }

Scalar uint32(uint32_t value) { return Scalar(ffi::u32_scalar_new(value)); }

Scalar uint64(uint64_t value) { return Scalar(ffi::u64_scalar_new(value)); }

Scalar float32(float value) { return Scalar(ffi::f32_scalar_new(value)); }

Scalar float64(double value) { return Scalar(ffi::f64_scalar_new(value)); }

Scalar string(std::string_view value) {
  return Scalar(ffi::string_scalar_new(rust::Str(value.data(), value.length())));
}

Scalar binary(const uint8_t* data, size_t length) {
  return Scalar(ffi::binary_scalar_new(rust::Slice<const uint8_t>(data, length)));
}

arrow::Result<Scalar> cast(Scalar scalar, DType dtype) {
  return CatchRustResult<Scalar>(
      [&]() { return Scalar(std::move(scalar).IntoImpl()->cast_scalar(*std::move(dtype).GetImpl())); });
}

}  // namespace scalar

arrow::Result<VortexWriter> VortexWriter::Open(uint8_t* fs_rawptr,
                                               const std::string& path,
                                               bool enable_stats,
                                               uint32_t format_version,
                                               uint64_t row_group_size,
                                               bool enable_zstd,
                                               bool enc_enable,
                                               const std::string& raw_key,
                                               const std::string& enc_meta,
                                               const std::string& enc_algorithm) {
  try {
    return VortexWriter(ffi::open_writer(fs_rawptr, rust::Str(path.data(), path.length()), enable_stats, format_version,
                                         row_group_size, enable_zstd, enc_enable,
                                         {reinterpret_cast<const uint8_t*>(raw_key.data()), raw_key.size()},
                                         {reinterpret_cast<const uint8_t*>(enc_meta.data()), enc_meta.size()},
                                         rust::Str(enc_algorithm.data(), enc_algorithm.size())));
  } catch (const std::invalid_argument& e) {
    return arrow::Status::Invalid("Invalid Vortex writer argument: ", e.what());
  } catch (const rust::Error& e) {
    return MakeBridgeErrorStatus(e.what());
  }
}

arrow::Status VortexWriter::Write(ArrowSchema& in_schema, ArrowArray& in_array) {
  return CatchRustStatus(
      [&]() { impl_->write(reinterpret_cast<uint8_t*>(&in_schema), reinterpret_cast<uint8_t*>(&in_array)); });
}

arrow::Status VortexWriter::Flush() {
  return CatchRustStatus([&]() { impl_->flush(); });
}

arrow::Result<ffi::VortexWriteSummary> VortexWriter::Close() {
  return CatchRustResult<ffi::VortexWriteSummary>([&]() { return impl_->close(); });
}

VortexBufferWriter VortexBufferWriter::Open() { return VortexBufferWriter(ffi::open_buffer_writer()); }

arrow::Result<uint64_t> VortexBufferWriter::Push(ArrowSchema& in_schema, ArrowArray& in_array) {
  return CatchRustResult<uint64_t>(
      [&]() { return impl_->push(reinterpret_cast<uint8_t*>(&in_schema), reinterpret_cast<uint8_t*>(&in_array)); });
}

uint64_t VortexBufferWriter::CompressedBytes() const { return impl_->compressed_bytes(); }

arrow::Result<rust::Vec<uint8_t>> VortexBufferWriter::Finish() {
  return CatchRustResult<rust::Vec<uint8_t>>([&]() { return impl_->finish(); });
}

arrow::Result<ArrowArrayStream> ReadVortexBuffer(const uint8_t* data, size_t size, ArrowSchema& expected_schema) {
  ArrowArrayStream stream{};
  ARROW_RETURN_NOT_OK(CatchRustStatus([&]() {
    ffi::read_vortex_buffer(rust::Slice<const uint8_t>(data, size), reinterpret_cast<uint8_t*>(&expected_schema),
                            reinterpret_cast<uint8_t*>(&stream));
  }));
  return stream;
}

arrow::Result<VortexFile> VortexFile::Open(
    uint8_t* fs_rawptr, const std::string& path, uint64_t file_size, uint64_t footer_size, KeyRetriever key_retriever) {
  ARROW_ASSIGN_OR_RAISE(auto file, OpenUnique(fs_rawptr, path, file_size, footer_size, true, std::move(key_retriever)));
  return std::move(*file);
}

arrow::Result<std::unique_ptr<VortexFile>> VortexFile::OpenUnique(uint8_t* fs_rawptr,
                                                                  const std::string& path,
                                                                  uint64_t file_size,
                                                                  uint64_t footer_size,
                                                                  bool cache_initial_read,
                                                                  KeyRetriever key_retriever,
                                                                  bool reference) {
  try {
    rust::Str rust_path(path);
    std::unique_ptr<CppKeyRetrieverContext> key_ctx;
    if (key_retriever) {
      // Request the structured error-code prefix; Rust strips all callback diagnostic text.
      key_ctx = std::make_unique<CppKeyRetrieverContext>(
          CppKeyRetrieverContext{std::move(key_retriever), /*include_diagnostic=*/true});
    }
    auto keys = ReleaseKeyRetriever(std::move(key_ctx));
    auto file = ffi::open_file(fs_rawptr, rust_path, file_size, footer_size, cache_initial_read, reference, keys.ctx,
                               keys.retrieve_fn, keys.free_fn, keys.drop_ctx_fn);
    return std::unique_ptr<VortexFile>(new VortexFile(std::move(file)));
  } catch (const std::invalid_argument& e) {
    return arrow::Status::Invalid("Invalid Vortex path: ", e.what());
  } catch (const rust::Error& e) {
    return MakeBridgeErrorStatus(e.what());
  }
}

arrow::Result<std::unique_ptr<VortexFile>> VortexFile::FromRawHandle(uintptr_t handle) {
  if (handle == 0) {
    return arrow::Status::Invalid("Cannot construct VortexFile from a null handle");
  }
  auto* raw = reinterpret_cast<ffi::VortexFile*>(handle);
  // Reconstructing rust::Box adopts the allocation returned by Rust; the
  // resulting VortexFile must be the only owner of this handle.
  return std::unique_ptr<VortexFile>(new VortexFile(rust::Box<ffi::VortexFile>::from_raw(raw)));
}

uint64_t VortexFile::RowCount() const { return impl_->row_count(); }

arrow::Status VortexFile::ReadRowGroupZoneMapsAsync(ArrowArrayStream& stream,
                                                    VortexAsyncCallback callback,
                                                    void* context) const {
  return CatchRustStatus("Failed to read Vortex ZoneMap", [&]() {
    impl_->read_row_group_zone_maps_async(reinterpret_cast<uint8_t*>(&stream), reinterpret_cast<size_t>(callback),
                                          reinterpret_cast<size_t>(context));
  });
}

arrow::Status VortexFile::GetFileSchema(ArrowSchema& out_schema) const {
  return CatchRustStatus([&]() { impl_->get_schema(reinterpret_cast<uint8_t*>(&out_schema)); });
}

arrow::Result<ScanBuilder> VortexFile::CreateScanBuilder(ffi::CoalescingWindow coalescing_window) const {
  return CatchRustResult<ScanBuilder>([&]() { return ScanBuilder(impl_->scan_builder(coalescing_window)); });
}

arrow::Result<ScanBuilder> VortexFile::CreateScanBuilderWithSchema(ArrowSchema& in_schema) const {
  return CatchRustResult<ScanBuilder>(
      [&]() { return ScanBuilder(impl_->scan_builder_with_schema(reinterpret_cast<uint8_t*>(&in_schema))); });
}

arrow::Result<std::vector<uint64_t>> VortexFile::Splits() const {
  return CatchRustResult<std::vector<uint64_t>>([&]() {
    const auto rs_splits = impl_->splits();
    return std::vector<uint64_t>(rs_splits.begin(), rs_splits.end());
  });
}

std::vector<uint64_t> VortexFile::GetUncompressedSizes() const {
  ::rust::Vec<::rust::u64> rs_sizes = impl_->uncompressed_sizes();

  return {rs_sizes.begin(), rs_sizes.end()};
}

std::string VortexFile::RootLayoutEncoding() const {
  auto rust_str = impl_->root_layout_encoding();
  return {rust_str.data(), rust_str.length()};
}

arrow::Result<uint64_t> VortexFile::RowGroupZoneMapCount() const {
  return CatchRustResult<uint64_t>([&]() { return impl_->row_group_zone_map_count(); });
}

arrow::Result<bool> VortexFile::RowGroupZoneMapDataBeforeZones() const {
  return CatchRustResult<bool>([&]() { return impl_->row_group_zone_map_data_before_zones(); });
}

arrow::Result<std::vector<uint64_t>> VortexFile::ZoneMapSegmentIds() const {
  return CatchRustResult<std::vector<uint64_t>>([&]() {
    ::rust::Vec<::rust::u64> rs = impl_->zone_map_segment_ids();
    return std::vector<uint64_t>(rs.begin(), rs.end());
  });
}

arrow::Result<std::vector<uint64_t>> VortexFile::FooterByteRange(uint64_t file_size) const {
  return CatchRustResult<std::vector<uint64_t>>([&]() {
    ::rust::Vec<::rust::u64> rs = impl_->footer_byte_range(file_size);
    return std::vector<uint64_t>(rs.begin(), rs.end());
  });
}

arrow::Result<std::vector<uint64_t>> VortexFile::SegmentBytes(uint64_t flat_segment_id) const {
  return CatchRustResult<std::vector<uint64_t>>([&]() {
    ::rust::Vec<::rust::u64> rs = impl_->segment_bytes(flat_segment_id);
    return std::vector<uint64_t>(rs.begin(), rs.end());
  });
}

arrow::Result<std::vector<uint64_t>> VortexFile::FieldLayoutUnits(const std::string& field_name) const {
  return CatchRustResult<std::vector<uint64_t>>([&]() {
    ::rust::Vec<::rust::u64> rs_units = impl_->field_layout_units(::rust::Str(field_name.data(), field_name.size()));
    return std::vector<uint64_t>(rs_units.begin(), rs_units.end());
  });
}

arrow::Result<std::vector<uint64_t>> VortexFile::PruneRowGroups(
    const std::string& predicate, const std::vector<uint64_t>& candidate_row_group_ids) const {
  return CatchRustResult<std::vector<uint64_t>>([&]() {
    ::rust::Vec<::rust::u64> rs_ids = impl_->prune_row_groups(
        ::rust::Str(predicate.data(), predicate.size()),
        rust::Slice<const uint64_t>(candidate_row_group_ids.data(), candidate_row_group_ids.size()));
    return std::vector<uint64_t>(rs_ids.begin(), rs_ids.end());
  });
}

ScanBuilder& ScanBuilder::WithFilter(expr::Expr&& expr) & {
  impl_->with_filter(std::move(expr).IntoImpl());
  return *this;
}
ScanBuilder& ScanBuilder::WithFilter(const expr::Expr& expr) & {
  impl_->with_filter_ref(expr.Impl());
  return *this;
}
ScanBuilder&& ScanBuilder::WithFilter(expr::Expr&& expr) && {
  impl_->with_filter(std::move(expr).IntoImpl());
  return std::move(*this);
}
ScanBuilder&& ScanBuilder::WithFilter(const expr::Expr& expr) && {
  impl_->with_filter_ref(expr.Impl());
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithProjection(expr::Expr&& expr) & {
  impl_->with_projection(std::move(expr).IntoImpl());
  return *this;
}
ScanBuilder& ScanBuilder::WithProjection(const expr::Expr& expr) & {
  impl_->with_projection_ref(expr.Impl());
  return *this;
}
ScanBuilder&& ScanBuilder::WithProjection(expr::Expr&& expr) && {
  impl_->with_projection(std::move(expr).IntoImpl());
  return std::move(*this);
}
ScanBuilder&& ScanBuilder::WithProjection(const expr::Expr& expr) && {
  impl_->with_projection_ref(expr.Impl());
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithRowIndicesProjection(const std::string& field_name) & {
  impl_->with_row_indices_projection(rust::Str(field_name.data(), field_name.length()));
  return *this;
}

ScanBuilder&& ScanBuilder::WithRowIndicesProjection(const std::string& field_name) && {
  impl_->with_row_indices_projection(rust::Str(field_name.data(), field_name.length()));
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithSplitRowIndices(bool split_row_indices) & {
  impl_->with_split_row_indices(split_row_indices);
  return *this;
}
ScanBuilder&& ScanBuilder::WithSplitRowIndices(bool split_row_indices) && {
  impl_->with_split_row_indices(split_row_indices);
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithRowRange(uint64_t row_range_start, uint64_t row_range_end) & {
  impl_->with_row_range(row_range_start, row_range_end);
  return *this;
}
ScanBuilder&& ScanBuilder::WithRowRange(uint64_t row_range_start, uint64_t row_range_end) && {
  impl_->with_row_range(row_range_start, row_range_end);
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithRowRanges(const uint64_t* starts, const uint64_t* ends, std::size_t size) & {
  impl_->with_row_ranges(rust::Slice<const uint64_t>(starts, size), rust::Slice<const uint64_t>(ends, size));
  return *this;
}

ScanBuilder&& ScanBuilder::WithRowRanges(const uint64_t* starts, const uint64_t* ends, std::size_t size) && {
  impl_->with_row_ranges(rust::Slice<const uint64_t>(starts, size), rust::Slice<const uint64_t>(ends, size));
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithLimit(uint64_t limit) & {
  impl_->with_limit(limit);
  return *this;
}

ScanBuilder&& ScanBuilder::WithLimit(uint64_t limit) && {
  impl_->with_limit(limit);
  return std::move(*this);
}

ScanBuilder& ScanBuilder::WithIncludeByIndex(const uint64_t* indices, std::size_t size) & {
  impl_->with_include_by_index(rust::Slice<const uint64_t>(indices, size));
  return *this;
}

ScanBuilder&& ScanBuilder::WithIncludeByIndex(const uint64_t* indices, std::size_t size) && {
  impl_->with_include_by_index(rust::Slice<const uint64_t>(indices, size));
  return std::move(*this);
}

arrow::Status ScanBuilder::WithOutputSchema(ArrowSchema& output_schema) & {
  return CatchRustStatus([&]() { impl_->with_output_schema(reinterpret_cast<uint8_t*>(&output_schema)); });
}

arrow::Status ScanBuilder::WithOutputSchema(ArrowSchema& output_schema) && {
  return CatchRustStatus([&]() { impl_->with_output_schema(reinterpret_cast<uint8_t*>(&output_schema)); });
}

arrow::Result<ArrowArrayStream> ScanBuilder::IntoStream() && {
  return CatchRustResult<ArrowArrayStream>([&]() {
    ArrowArrayStream stream;
    ffi::scan_builder_into_stream(std::move(impl_), reinterpret_cast<uint8_t*>(&stream));
    return stream;
  });
}

// Consuming impl_ transfers the builder to the extern "C" async collector.
uintptr_t ScanBuilder::IntoRawHandle() && { return ffi::scan_builder_into_raw_handle(std::move(impl_)); }

}  // namespace milvus_storage::vortex
