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

#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <arrow/c/abi.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <arrow/status.h>

#include "rust/cxx.h"
#include "rust-bridge/lib.h"

namespace milvus_storage::lance {

namespace internal {
std::shared_ptr<arrow::RecordBatchReader> WrapLanceRecordBatchReader(std::shared_ptr<arrow::RecordBatchReader> inner);
}  // namespace internal

/// Replace the global Lance tokio runtime with a new one using the specified number of worker threads.
///
/// **WARNING: DANGEROUS. For benchmarks/tests ONLY. DO NOT use in production.**
///
/// Caller MUST guarantee ALL of the following before calling:
/// - No Lance operations are in-flight (no pending scans, reads, writes, or any other async work).
/// - No references to the old runtime are held anywhere.
/// - No other thread is concurrently calling any Lance API.
///
/// Violating any of the above leads to undefined behavior (use-after-free, data races).
void ReplaceLanceRuntime(uint32_t num_threads);

class BlockingFragmentReader;
class BlockingScanner;

#ifdef BUILD_GTEST
/// Test-only Lance IO statistics with read-and-reset semantics.
struct LanceIOStats {
  uint64_t read_iops = 0;
  uint64_t read_bytes = 0;
};

/// Move existing stable row IDs to external files for local cache tests.
arrow::Status ExternalizeRowIdsForTesting(const std::string& uri);
#endif  // BUILD_GTEST

/// Storage options type for S3/cloud access (key-value pairs).
using StorageOptions = std::unordered_map<std::string, std::string>;

// Successful submission invokes the callback exactly once; failed submission never does.
// Error text is borrowed during the callback. A successful result handle must be consumed once.
using LanceAsyncCallback = void (*)(void*, uint64_t, const char*);

/// Lance data storage format (file version)
enum class LanceDataStorageFormat : uint8_t {
  Legacy = 0,  // Lance 0.1 format, data in data/
  V2_1 = 1,
  Stable = V2_1,  // Backward-compatible name for the default format.
  V2_2 = 2,
  V2_3 = 3,
};

/// Shared file footers, deletion state, and stable row IDs for one snapshot's fragment.
///
/// Obtained from BlockingFragmentReader::GetFilesMetadata() after opening a reader.
/// Keeping this handle in the top-level Reader's cache lets later Open/OpenAsync
/// calls reuse footers, the deletion vector, sorted deletion positions, and the
/// row-ID sequence across projections, even after the first reader is destroyed.
///
/// The Rust object maps (base_id, path) to Arc<CachedFileMetadata> and retains the
/// decoded deletion vector, sorted positions, and row-ID sequence through shared allocations.
/// Reuse requires the same dataset URI, snapshot version, and fragment ID, but
/// not the original Session. Allocations are freed with their last shared owner.
class FragmentFilesMetadata {
  public:
  explicit FragmentFilesMetadata(rust::Box<ffi::FragmentFilesMetadata> impl) : impl_(std::move(impl)) {}

  const ffi::FragmentFilesMetadata& Impl() const { return *impl_; }

  private:
  rust::Box<ffi::FragmentFilesMetadata> impl_;
};

class BlockingDataset {
  public:
  static arrow::Result<std::shared_ptr<BlockingDataset>> Open(const std::string& uri,
                                                              const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                                              const StorageOptions& read_options,
                                                              uint64_t version = 0 /* 0 means latest snapshot */);

  static arrow::Status OpenAsync(const std::string& uri,
                                 const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                 const StorageOptions& read_options,
                                 uint64_t version,
                                 LanceAsyncCallback callback,
                                 void* context);

  static arrow::Result<uint64_t> ResolveLatestVersion(const std::string& uri,
                                                      const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                                      const StorageOptions& read_options);

  static arrow::Status ResolveLatestVersionAsync(const std::string& uri,
                                                 const std::shared_ptr<arrow::fs::FileSystem>& filesystem,
                                                 const StorageOptions& read_options,
                                                 LanceAsyncCallback callback,
                                                 void* context);

  static arrow::Result<std::vector<uint64_t>> WriteDataset(
      const std::string& uri,
      struct ArrowArrayStream* stream,
      const StorageOptions& storage_options = {},
      LanceDataStorageFormat format = LanceDataStorageFormat::Stable,
      bool enable_stable_row_ids = false);

  static arrow::Status DeleteRows(const std::string& uri,
                                  const std::string& predicate,
                                  const StorageOptions& native_options = {});

  /// Build a Lance scalar index on the latest snapshot and commit a new version.
  /// An empty index_params_json uses the defaults for index_type.
  static arrow::Status CreateScalarIndex(const std::string& uri,
                                         const std::string& column,
                                         const std::string& index_type,
                                         const std::string& index_params_json = {},
                                         const StorageOptions& native_options = {});

  explicit BlockingDataset(rust::Box<ffi::BlockingDataset> impl) : impl_(std::move(impl)) {}

  static std::shared_ptr<BlockingDataset> FromHandle(uint64_t handle) {
    auto impl = ffi::take_dataset_handle(handle);
    return std::make_shared<BlockingDataset>(std::move(impl));
  }

  BlockingDataset(BlockingDataset&&) noexcept = default;
  BlockingDataset& operator=(BlockingDataset&&) noexcept = default;

  BlockingDataset(const BlockingDataset&) = delete;
  BlockingDataset& operator=(const BlockingDataset&) = delete;

  [[nodiscard]] uint64_t Version() const;

  arrow::Result<std::vector<uint64_t>> GetAllFragmentIds() const;

  arrow::Result<std::vector<uint64_t>> GetFragmentDeletionPositions(uint64_t fragment_id) const;

  arrow::Result<uint64_t> GetFragmentPhysicalRowCount(uint64_t fragment_id) const;

  arrow::Result<uint64_t> GetFragmentRowCount(uint64_t fragment_id) const;

  // Bytes of the fragment's data files as the manifest records them, deleted
  // rows included, or 0 when the manifest does not record every file's size.
  arrow::Result<uint64_t> GetFragmentDataFileSize(uint64_t fragment_id) const;

  arrow::Status GetFragmentRowCountAsync(uint64_t fragment_id, LanceAsyncCallback callback, void* context) const;

  // Lance 7 exposes the current dataset schema through FileFragment::schema().
  // It can include evolved nullable columns that are not physically stored in this fragment.
  arrow::Status GetFragmentSchema(uint64_t fragment_id, ArrowSchema& out_schema) const;

  // Dataset-level scan: create a scanner for projected columns
  arrow::Result<std::unique_ptr<BlockingScanner>> Scan(ArrowSchema& schema, uint32_t batch_size);

  // Dataset-level take: random access by global row indices
  arrow::Result<ArrowArrayStream> Take(const std::vector<int64_t>& indices, ArrowSchema& schema);

#ifdef BUILD_GTEST
  /// Test-only instrumentation for Lance's ObjectStore counters.
  ///
  /// With a shared ScanScheduler, reads are charged to the ObjectStore captured
  /// from the dataset that created the scheduler. This is not per-dataset accounting.
  arrow::Result<LanceIOStats> IOStatsIncremental();
#endif  // BUILD_GTEST

  const ffi::BlockingDataset& Impl() const { return *impl_; }

  private:
  rust::Box<ffi::BlockingDataset> impl_;
};

class BlockingFragmentReader {
  public:
  static arrow::Result<std::unique_ptr<BlockingFragmentReader>> Open(const BlockingDataset& dataset,
                                                                     uint64_t fragment_id,
                                                                     ArrowSchema& schema,
                                                                     const FragmentFilesMetadata* metadata = nullptr);

  // Consumes schema before returning; the task retains its own dataset reference.
  static arrow::Status OpenAsync(const BlockingDataset& dataset,
                                 uint64_t fragment_id,
                                 ArrowSchema& schema,
                                 LanceAsyncCallback callback,
                                 void* context,
                                 const FragmentFilesMetadata* metadata = nullptr);

  explicit BlockingFragmentReader(rust::Box<ffi::BlockingFragmentReader> impl) : impl_(std::move(impl)) {}

  static std::unique_ptr<BlockingFragmentReader> FromHandle(uint64_t handle) {
    auto impl = ffi::take_fragment_reader_handle(handle);
    return std::make_unique<BlockingFragmentReader>(std::move(impl));
  }

  BlockingFragmentReader(BlockingFragmentReader&&) noexcept = default;
  BlockingFragmentReader& operator=(BlockingFragmentReader&&) noexcept = default;

  BlockingFragmentReader(const BlockingFragmentReader&) = delete;
  BlockingFragmentReader& operator=(const BlockingFragmentReader&) = delete;

  arrow::Result<uint64_t> RowCount() const;

  // Shares retained v2 footers, deletion state, and row IDs, independent of this projection.
  std::shared_ptr<const FragmentFilesMetadata> GetFilesMetadata() const;

  // Returns one statistics batch for the contiguous logical chunks ending at chunk_ends.
  // Indexed columns are structs with min, max, and a nullable UInt64 null count, in that order.
  // Handle 0 indicates unavailable statistics.
  arrow::Status ReadFragmentZoneMapsAsync(const BlockingDataset& dataset,
                                          const std::vector<uint64_t>& chunk_ends,
                                          LanceAsyncCallback callback,
                                          void* context) const;

  // Top-level dataset columns in schema order. Uses retained footers without I/O;
  // returns NotImplemented when estimation is unavailable, including legacy files.
  arrow::Result<std::vector<uint64_t>> EstimateFragmentColumnMemory() const;
  arrow::Status EstimateFragmentColumnMemoryAsync(LanceAsyncCallback callback, void* context) const;

  // Consumes the async estimate result exactly once.
  static std::vector<uint64_t> TakeColumnMemorySizes(uint64_t handle);

  arrow::Result<uint64_t> EstimateFragmentMemory() const;

  arrow::Status TakeAsSingleBatch(const std::vector<int64_t>& indices, ArrowArray& out_array);

  arrow::Result<ArrowArrayStream> TakeAsStream(const std::vector<int64_t>& indices, uint32_t batch_size);

  // Writes a materialized stream before completion; callback value is unused.
  // Output storage must remain valid until the callback returns.
  arrow::Status TakeAsync(const std::vector<uint32_t>& indices,
                          ArrowArrayStream* out_stream,
                          LanceAsyncCallback callback,
                          void* context);

  arrow::Result<ArrowArrayStream> ReadAllAsStream(uint32_t batch_size);

  arrow::Result<ArrowArrayStream> ReadRangesAsStream(uint32_t row_range_start,
                                                     uint32_t row_range_end,
                                                     uint32_t batch_size);

  // Completes after all requested batches are materialized; ReadNext performs no I/O.
  arrow::Status ReadRangesAsync(uint32_t row_range_start,
                                uint32_t row_range_end,
                                uint32_t batch_size,
                                LanceAsyncCallback callback,
                                void* context);

  static void TakeRecordBatchStream(uint64_t handle, ArrowArrayStream& out_stream) {
    ffi::take_record_batch_stream(handle, reinterpret_cast<uint8_t*>(&out_stream));
  }

  private:
  rust::Box<ffi::BlockingFragmentReader> impl_;
};

class BlockingScanner {
  public:
  explicit BlockingScanner(rust::Box<ffi::BlockingScanner> impl) : impl_(std::move(impl)) {}

  BlockingScanner(BlockingScanner&&) noexcept = default;
  BlockingScanner& operator=(BlockingScanner&&) noexcept = default;

  BlockingScanner(const BlockingScanner&) = delete;
  BlockingScanner& operator=(const BlockingScanner&) = delete;

  arrow::Result<uint64_t> CountRows() const;

  arrow::Result<ArrowArrayStream> OpenStream();

  private:
  rust::Box<ffi::BlockingScanner> impl_;
};

}  // namespace milvus_storage::lance
