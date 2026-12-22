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

#include "lance/lance_bridge.h"

#include <memory>
#include <string_view>
#include <utility>

#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>

#include "runtime/bridge_util.h"
#include "milvus-storage/filesystem/ffi/filesystem_internal.h"

namespace milvus_storage::lance {
namespace {

class LanceErrorTranslatingReader final : public arrow::RecordBatchReader {
  public:
  explicit LanceErrorTranslatingReader(std::shared_ptr<arrow::RecordBatchReader> inner) : inner_(std::move(inner)) {}

  std::shared_ptr<arrow::Schema> schema() const override { return inner_->schema(); }

  arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) override;

  arrow::Status Close() override;

  private:
  std::shared_ptr<arrow::RecordBatchReader> inner_;
};

arrow::Status LanceErrorTranslatingReader::ReadNext(std::shared_ptr<arrow::RecordBatch>* batch) {
  auto status = inner_->ReadNext(batch);
  return MakeBridgeErrorStatus("Failed to read Lance record batch", status);
}

arrow::Status LanceErrorTranslatingReader::Close() {
  return MakeBridgeErrorStatus("Failed to close Lance record batch reader", inner_->Close());
}

}  // namespace

namespace internal {

std::shared_ptr<arrow::RecordBatchReader> WrapLanceRecordBatchReader(std::shared_ptr<arrow::RecordBatchReader> inner) {
  return std::make_shared<LanceErrorTranslatingReader>(std::move(inner));
}

}  // namespace internal

void ReplaceLanceRuntime(uint32_t num_threads) {}

using milvus_storage::ConvertStorageOptions;

#ifdef BUILD_GTEST
arrow::Status ExternalizeRowIdsForTesting(const std::string& uri) {
  return CatchRustStatus("Failed to externalize Lance row IDs for testing",
                         [&]() { ffi::externalize_row_ids_for_testing(rust::Str(uri.data(), uri.length())); });
}
#endif  // BUILD_GTEST

arrow::Result<std::shared_ptr<BlockingDataset>> BlockingDataset::Open(
    const std::string& uri,
    const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
    const StorageOptions& read_options,
    uint64_t version) {
  if (!filesystem) {
    return arrow::Status::Invalid("BlockingDataset::Open requires a non-null filesystem");
  }
  return CatchRustResult<std::shared_ptr<BlockingDataset>>("Failed to open Lance dataset", [&]() {
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(read_options, keys, values);
    auto filesystem_lease = std::make_shared<FileSystemWrapper>(filesystem);
    auto impl = ffi::open_dataset(std::move(filesystem_lease), rust::Str(uri.data(), uri.length()), std::move(keys),
                                  std::move(values), version);
    return std::make_shared<BlockingDataset>(std::move(impl));
  });
}

arrow::Status BlockingDataset::OpenAsync(const std::string& uri,
                                         const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                         const StorageOptions& read_options,
                                         uint64_t version,
                                         LanceAsyncCallback callback,
                                         void* context) {
  if (!filesystem) {
    return arrow::Status::Invalid("BlockingDataset::OpenAsync requires a non-null filesystem");
  }
  return CatchRustStatus("Failed to open Lance dataset", [&]() {
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(read_options, keys, values);
    auto filesystem_lease = std::make_shared<FileSystemWrapper>(filesystem);
    ffi::open_dataset_async(std::move(filesystem_lease), rust::Str(uri.data(), uri.length()), std::move(keys),
                            std::move(values), version, reinterpret_cast<size_t>(callback),
                            reinterpret_cast<size_t>(context));
  });
}

arrow::Result<uint64_t> BlockingDataset::ResolveLatestVersion(const std::string& uri,
                                                              const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                                              const StorageOptions& read_options) {
  if (!filesystem) {
    return arrow::Status::Invalid("BlockingDataset::ResolveLatestVersion requires a non-null filesystem");
  }
  return CatchRustResult<uint64_t>("Failed to resolve latest Lance dataset version", [&]() {
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(read_options, keys, values);
    auto filesystem_lease = std::make_shared<FileSystemWrapper>(filesystem);
    return ffi::resolve_latest_dataset_version(std::move(filesystem_lease), rust::Str(uri.data(), uri.length()),
                                               std::move(keys), std::move(values));
  });
}

arrow::Status BlockingDataset::ResolveLatestVersionAsync(const std::string& uri,
                                                         const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                                         const StorageOptions& read_options,
                                                         LanceAsyncCallback callback,
                                                         void* context) {
  if (!filesystem) {
    return arrow::Status::Invalid("BlockingDataset::ResolveLatestVersionAsync requires a non-null filesystem");
  }
  return CatchRustStatus("Failed to resolve latest Lance dataset version", [&]() {
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(read_options, keys, values);
    auto filesystem_lease = std::make_shared<FileSystemWrapper>(filesystem);
    ffi::resolve_latest_dataset_version_async(std::move(filesystem_lease), rust::Str(uri.data(), uri.length()),
                                              std::move(keys), std::move(values), reinterpret_cast<size_t>(callback),
                                              reinterpret_cast<size_t>(context));
  });
}

uint64_t BlockingDataset::Version() const { return impl_->version(); }

arrow::Result<std::vector<uint64_t>> BlockingDataset::WriteDataset(const std::string& uri,
                                                                   struct ArrowArrayStream* stream,
                                                                   const StorageOptions& storage_options,
                                                                   LanceDataStorageFormat format,
                                                                   bool enable_stable_row_ids) {
  return CatchRustResult<std::vector<uint64_t>>("Failed to write Lance dataset", [&]() {
    ArrowCDataReleaseGuard stream_guard(stream);
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(storage_options, keys, values);
    auto ffi_format = static_cast<ffi::LanceDataStorageFormat>(format);
    auto fragment_ids = ffi::write_dataset(rust::Str(uri.data(), uri.length()), reinterpret_cast<uint8_t*>(stream),
                                           std::move(keys), std::move(values), ffi_format, enable_stable_row_ids);
    stream_guard.Disarm();
    return std::vector<uint64_t>(fragment_ids.begin(), fragment_ids.end());
  });
}

arrow::Status BlockingDataset::DeleteRows(const std::string& uri,
                                          const std::string& predicate,
                                          const StorageOptions& native_options) {
  return CatchRustStatus("Failed to delete Lance rows", [&]() {
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(native_options, keys, values);
    ffi::delete_rows(rust::Str(uri.data(), uri.length()), rust::Str(predicate.data(), predicate.length()),
                     std::move(keys), std::move(values));
  });
}

arrow::Status BlockingDataset::CreateScalarIndex(const std::string& uri,
                                                 const std::string& column,
                                                 const std::string& index_type,
                                                 const std::string& index_params_json,
                                                 const StorageOptions& native_options) {
  return CatchRustStatus("Failed to create Lance scalar index", [&]() {
    rust::Vec<rust::String> keys, values;
    ConvertStorageOptions(native_options, keys, values);
    ffi::create_scalar_index(rust::Str(uri), rust::Str(column), rust::Str(index_type), rust::Str(index_params_json),
                             std::move(keys), std::move(values));
  });
}

arrow::Result<rust::Vec<ffi::LanceFragmentInfo>> BlockingDataset::ExploreFragments() const {
  return CatchRustResult<rust::Vec<ffi::LanceFragmentInfo>>("Failed to explore Lance fragments",
                                                            [&]() { return impl_->explore_fragments(); });
}

arrow::Result<std::vector<uint64_t>> BlockingDataset::GetAllFragmentIds() const {
  return CatchRustResult<std::vector<uint64_t>>("Failed to get Lance fragment IDs", [&]() {
    auto fragment_ids = impl_->get_all_fragment_ids();
    return std::vector<uint64_t>(fragment_ids.begin(), fragment_ids.end());
  });
}

arrow::Result<std::vector<uint64_t>> BlockingDataset::GetFragmentDeletionPositions(uint64_t fragment_id) const {
  return CatchRustResult<std::vector<uint64_t>>("Failed to get Lance fragment deletion positions", [&]() {
    auto positions = ffi::get_fragment_deletion_positions(*impl_, fragment_id);
    return std::vector<uint64_t>(positions.begin(), positions.end());
  });
}

arrow::Result<uint64_t> BlockingDataset::GetFragmentPhysicalRowCount(uint64_t fragment_id) const {
  return CatchRustResult<uint64_t>("Failed to get Lance fragment physical row count",
                                   [&]() { return ffi::get_fragment_physical_row_count(*impl_, fragment_id); });
}

arrow::Result<uint64_t> BlockingDataset::GetFragmentRowCount(uint64_t fragment_id) const {
  return CatchRustResult<uint64_t>("Failed to get Lance fragment row count",
                                   [&]() { return ffi::get_fragment_row_count(*impl_, fragment_id); });
}

arrow::Status BlockingDataset::GetFragmentRowCountAsync(uint64_t fragment_id,
                                                        LanceAsyncCallback callback,
                                                        void* context) const {
  return CatchRustStatus("Failed to get Lance fragment row count", [&]() {
    ffi::get_fragment_row_count_async(*impl_, fragment_id, reinterpret_cast<size_t>(callback),
                                      reinterpret_cast<size_t>(context));
  });
}

arrow::Status BlockingDataset::GetFragmentSchema(uint64_t fragment_id, ArrowSchema& out_schema) const {
  out_schema = {};
  return CatchRustStatus("Failed to get Lance fragment schema", [&]() {
    ArrowCDataReleaseGuard schema_guard(&out_schema);
    ffi::get_fragment_schema(*impl_, fragment_id, reinterpret_cast<uint8_t*>(&out_schema));
    schema_guard.Disarm();
  });
}

arrow::Result<std::unique_ptr<BlockingFragmentReader>> BlockingFragmentReader::Open(
    const BlockingDataset& dataset, uint64_t fragment_id, ArrowSchema& schema, const FragmentFilesMetadata* metadata) {
  return CatchRustResult<std::unique_ptr<BlockingFragmentReader>>("Failed to open Lance fragment reader", [&]() {
    ArrowCDataReleaseGuard schema_guard(&schema);
    auto impl = ffi::open_fragment_reader(dataset.Impl(), fragment_id, reinterpret_cast<uint8_t*>(&schema),
                                          metadata ? &metadata->Impl() : nullptr);
    schema_guard.Disarm();
    return std::make_unique<BlockingFragmentReader>(std::move(impl));
  });
}

arrow::Status BlockingFragmentReader::OpenAsync(const BlockingDataset& dataset,
                                                uint64_t fragment_id,
                                                ArrowSchema& schema,
                                                LanceAsyncCallback callback,
                                                void* context,
                                                const FragmentFilesMetadata* metadata) {
  ArrowCDataReleaseGuard schema_guard(&schema);
  return CatchRustStatus("Failed to open Lance fragment reader", [&]() {
    ffi::open_fragment_reader_async(dataset.Impl(), fragment_id, reinterpret_cast<uint8_t*>(&schema),
                                    metadata ? &metadata->Impl() : nullptr, reinterpret_cast<size_t>(callback),
                                    reinterpret_cast<size_t>(context));
  });
}

arrow::Result<uint64_t> BlockingFragmentReader::RowCount() const {
  return CatchRustResult<uint64_t>("Failed to get Lance fragment row count", [&]() { return impl_->number_of_rows(); });
}

std::shared_ptr<const FragmentFilesMetadata> BlockingFragmentReader::GetFilesMetadata() const {
  return std::make_shared<FragmentFilesMetadata>(impl_->get_files_metadata());
}

arrow::Status BlockingFragmentReader::ReadFragmentZoneMapsAsync(const BlockingDataset& dataset,
                                                                const std::vector<uint64_t>& chunk_ends,
                                                                LanceAsyncCallback callback,
                                                                void* context) const {
  return CatchRustStatus("Failed to read Lance ZoneMap", [&]() {
    impl_->read_fragment_zone_maps_async(dataset.Impl(),
                                         rust::Slice<const uint64_t>(chunk_ends.data(), chunk_ends.size()),
                                         reinterpret_cast<size_t>(callback), reinterpret_cast<size_t>(context));
  });
}

arrow::Result<std::vector<uint64_t>> BlockingFragmentReader::EstimateFragmentColumnMemory() const {
  auto result = CatchRustResult<std::vector<uint64_t>>([&]() {
    auto estimates = impl_->estimate_fragment_column_memory();
    std::vector<uint64_t> memory_sizes;
    memory_sizes.reserve(estimates.size());
    for (const auto& estimate : estimates) {
      memory_sizes.push_back(estimate.memory_size);
    }
    return memory_sizes;
  });
  if (!result.ok()) {
    return arrow::Status::NotImplemented("Lance column memory size estimation is not available: ",
                                         result.status().message());
  }
  return result;
}

arrow::Status BlockingFragmentReader::EstimateFragmentColumnMemoryAsync(LanceAsyncCallback callback,
                                                                        void* context) const {
  return CatchRustStatus("Failed to estimate Lance column memory", [&]() {
    impl_->estimate_fragment_column_memory_async(reinterpret_cast<size_t>(callback), reinterpret_cast<size_t>(context));
  });
}

std::vector<uint64_t> BlockingFragmentReader::TakeColumnMemorySizes(uint64_t handle) {
  const auto sizes = ffi::take_column_memory_sizes(handle);
  return std::vector<uint64_t>(sizes.begin(), sizes.end());
}

arrow::Result<uint64_t> BlockingFragmentReader::EstimateFragmentMemory() const {
  return CatchRustResult<uint64_t>("Failed to estimate Lance fragment memory",
                                   [&]() { return impl_->estimate_fragment_memory(); });
}

arrow::Status BlockingFragmentReader::TakeAsSingleBatch(const std::vector<int64_t>& indices, ArrowArray& out_array) {
  out_array = {};
  return CatchRustStatus("Failed to take Lance rows as a single batch", [&]() {
    ArrowCDataReleaseGuard array_guard(&out_array);
    std::vector<uint32_t> uint32_indices(indices.begin(), indices.end());
    rust::Slice<const uint32_t> indices_slice(uint32_indices.data(), uint32_indices.size());
    impl_->take_as_single_batch(indices_slice, reinterpret_cast<uint8_t*>(&out_array));
    array_guard.Disarm();
  });
}

arrow::Result<ArrowArrayStream> BlockingFragmentReader::TakeAsStream(const std::vector<int64_t>& indices,
                                                                     uint32_t batch_size) {
  return CatchRustResult<ArrowArrayStream>("Failed to take Lance rows as a stream", [&]() {
    ArrowArrayStream stream{};
    ArrowCDataReleaseGuard stream_guard(&stream);
    std::vector<uint32_t> uint32_indices(indices.begin(), indices.end());
    rust::Slice<const uint32_t> indices_slice(uint32_indices.data(), uint32_indices.size());
    impl_->take_as_stream(indices_slice, batch_size, reinterpret_cast<uint8_t*>(&stream));
    stream_guard.Disarm();
    return stream;
  });
}

arrow::Status BlockingFragmentReader::TakeAsync(const std::vector<uint32_t>& indices,
                                                ArrowArrayStream* out_stream,
                                                LanceAsyncCallback callback,
                                                void* context) {
  return CatchRustStatus("Failed to submit Lance take", [&]() {
    impl_->take_async(rust::Slice<const uint32_t>(indices.data(), indices.size()),
                      reinterpret_cast<uint8_t*>(out_stream), reinterpret_cast<size_t>(callback),
                      reinterpret_cast<size_t>(context));
  });
}

arrow::Result<ArrowArrayStream> BlockingFragmentReader::ReadAllAsStream(uint32_t batch_size) {
  return CatchRustResult<ArrowArrayStream>("Failed to read Lance fragment", [&]() {
    ArrowArrayStream stream{};
    ArrowCDataReleaseGuard stream_guard(&stream);
    impl_->read_all_as_stream(batch_size, reinterpret_cast<uint8_t*>(&stream));
    stream_guard.Disarm();
    return stream;
  });
}

arrow::Result<ArrowArrayStream> BlockingFragmentReader::ReadRangesAsStream(uint32_t row_range_start,
                                                                           uint32_t row_range_end,
                                                                           uint32_t batch_size) {
  return CatchRustResult<ArrowArrayStream>("Failed to read Lance row range", [&]() {
    ArrowArrayStream stream{};
    ArrowCDataReleaseGuard stream_guard(&stream);
    impl_->read_ranges_as_stream(row_range_start, row_range_end, batch_size, reinterpret_cast<uint8_t*>(&stream));
    stream_guard.Disarm();
    return stream;
  });
}

arrow::Status BlockingFragmentReader::ReadRangesAsync(
    uint32_t row_range_start, uint32_t row_range_end, uint32_t batch_size, LanceAsyncCallback callback, void* context) {
  return CatchRustStatus("Failed to read Lance fragment range", [&]() {
    impl_->read_ranges_async(row_range_start, row_range_end, batch_size, reinterpret_cast<size_t>(callback),
                             reinterpret_cast<size_t>(context));
  });
}

arrow::Result<std::unique_ptr<BlockingScanner>> BlockingDataset::Scan(ArrowSchema& schema, uint32_t batch_size) {
  return CatchRustResult<std::unique_ptr<BlockingScanner>>("Failed to create Lance scanner", [&]() {
    ArrowCDataReleaseGuard schema_guard(&schema);
    auto impl = ffi::create_scanner(*impl_, reinterpret_cast<uint8_t*>(&schema), batch_size);
    schema_guard.Disarm();
    return std::make_unique<BlockingScanner>(std::move(impl));
  });
}

#ifdef BUILD_GTEST
arrow::Result<LanceIOStats> BlockingDataset::IOStatsIncremental() {
  return CatchRustResult<LanceIOStats>("Failed to get Lance IO statistics", [&]() {
    auto stats = impl_->io_stats_incremental();
    return LanceIOStats{stats.read_iops, stats.read_bytes};
  });
}
#endif  // BUILD_GTEST

arrow::Result<ArrowArrayStream> BlockingDataset::Take(const std::vector<int64_t>& indices, ArrowSchema& schema) {
  return CatchRustResult<ArrowArrayStream>("Failed to take Lance dataset rows", [&]() {
    ArrowCDataReleaseGuard schema_guard(&schema);
    ArrowArrayStream stream{};
    ArrowCDataReleaseGuard stream_guard(&stream);
    std::vector<uint64_t> uint64_indices(indices.begin(), indices.end());
    rust::Slice<const uint64_t> indices_slice(uint64_indices.data(), uint64_indices.size());
    ffi::dataset_take(*impl_, indices_slice, reinterpret_cast<uint8_t*>(&schema), reinterpret_cast<uint8_t*>(&stream));
    schema_guard.Disarm();
    stream_guard.Disarm();
    return stream;
  });
}

arrow::Result<uint64_t> BlockingScanner::CountRows() const {
  return CatchRustResult<uint64_t>("Failed to count Lance scanner rows", [&]() { return impl_->count_rows(); });
}

arrow::Result<ArrowArrayStream> BlockingScanner::OpenStream() {
  return CatchRustResult<ArrowArrayStream>("Failed to open Lance scanner stream", [&]() {
    ArrowArrayStream stream{};
    ArrowCDataReleaseGuard stream_guard(&stream);
    impl_->open_stream(reinterpret_cast<uint8_t*>(&stream));
    stream_guard.Disarm();
    return stream;
  });
}

}  // namespace milvus_storage::lance
