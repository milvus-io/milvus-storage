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

#[path = "deltalake/deltalake_bridgeimpl.rs"]
mod deltalake_bridgeimpl;
#[path = "deltalake/deltalake_engine.rs"]
mod deltalake_engine;
#[path = "deltalake/deltalake_fingerprint.rs"]
mod deltalake_fingerprint;
#[path = "deltalake/deltalake_object_store.rs"]
mod deltalake_object_store;
#[path = "deltalake/deltalake_projection.rs"]
mod deltalake_projection;
#[path = "deltalake/deltalake_reader.rs"]
mod deltalake_reader;
#[path = "deltalake/deltalake_testutil.rs"]
mod deltalake_testutil;
#[path = "filesystem/filesystem_opendal.rs"]
mod filesystem_opendal;
mod fingerprint;
#[path = "iceberg/iceberg_bridgeimpl.rs"]
mod iceberg_bridgeimpl;
#[path = "iceberg/iceberg_opendal.rs"]
mod iceberg_opendal;
#[path = "iceberg/iceberg_testutil.rs"]
mod iceberg_testutil;
#[path = "common/key_retriever_ffi.rs"]
mod key_retriever_ffi;
#[path = "lance/lance_bridgeimpl.rs"]
mod lance_bridgeimpl;
#[path = "lance/lance_fingerprint.rs"]
mod lance_fingerprint;
#[path = "lance/lance_memory_estimator.rs"]
mod lance_memory_estimator;
#[path = "lance/lance_object_store.rs"]
mod lance_object_store;
#[path = "paimon/paimon_bridgeimpl.rs"]
mod paimon_bridgeimpl;
#[path = "paimon/paimon_opendal.rs"]
mod paimon_opendal;
#[path = "paimon/paimon_split_serde.rs"]
mod paimon_split_serde;
#[path = "paimon/paimon_testutil.rs"]
mod paimon_testutil;
#[path = "parquet/parquet_encryption.rs"]
mod parquet_encryption;
#[path = "parquet/parquet_io.rs"]
mod parquet_io;
#[path = "parquet/parquet_reader_impl.rs"]
mod parquet_reader_impl;
#[path = "parquet/parquet_writer_impl.rs"]
mod parquet_writer_impl;
use parquet_reader_impl::{
    RustParquetMetadata, RustParquetReader, open_parquet_reader, open_parquet_reader_async,
    open_parquet_reader_with_metadata, parse_parquet_metadata_from_footer,
    take_parquet_reader_handle,
};
use parquet_writer_impl::{RustParquetWriter, open_parquet_writer};

#[path = "vortex/predicate_parser.rs"]
mod predicate_parser;
#[path = "runtime/rust_runtime.rs"]
mod rust_runtime;
#[path = "runtime/storage_tracing.rs"]
mod storage_tracing;
#[cfg(feature = "talon")]
#[path = "talon/talon_bridge.rs"]
mod talon_bridge;
#[path = "vortex/vortex_bridgeimpl.rs"]
mod vortex_bridgeimpl;
#[path = "vortex/vortex_layout_strategy_v2.rs"]
mod vortex_layout_strategy_v2;

#[path = "filesystem/filesystem_c.rs"]
mod filesystem_c;
#[path = "filesystem/filesystem_object_store.rs"]
mod filesystem_object_store;
use deltalake_bridgeimpl::*;
use deltalake_reader::*;
use deltalake_testutil::*;
use iceberg_bridgeimpl::*;
use iceberg_testutil::*;
use lance_bridgeimpl::*;
use paimon_bridgeimpl::*;
use paimon_testutil::*;
use rust_runtime::configure_rust_runtime;
use vortex_bridgeimpl::*;

use std::sync::LazyLock;

use vortex::VortexSessionDefault;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::tokio::TokioRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::LayoutEncodingRef;
use vortex::layout::session::LayoutSessionExt;
use vortex::session::VortexSession;

use crate::vortex_layout_strategy_v2::RowGroupZoneMapLayoutEncoding;

pub(crate) use rust_runtime::TOKIO_RT;

/// Vortex runtime adapter backed by the shared Tokio runtime.
///
/// This is not a second Tokio runtime; it only gives Vortex APIs a
/// `BlockingRuntime` view over `TOKIO_RT`.
static VORTEX_RT: LazyLock<TokioRuntime> =
    LazyLock::new(|| TokioRuntime::new(TOKIO_RT.handle().clone()));

static VORTEX_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::default().with_handle(VORTEX_RT.handle());
    session.layouts().register(LayoutEncodingRef::new_ref(
        RowGroupZoneMapLayoutEncoding.as_ref(),
    ));
    session
});

#[cxx::bridge(namespace = "milvus_storage::rust_bridge::ffi")]
pub mod rust_runtime_ffi {
    unsafe extern "C++" {
        include!("tracing_bridge.h");
        type TraceContext;
        fn capture_trace_context() -> SharedPtr<TraceContext>;
    }
    extern "Rust" {
        fn configure_rust_runtime(worker_threads: u32, max_blocking_threads: u32) -> Result<()>;
    }
}

#[cxx::bridge(namespace = "milvus_storage::parquet::ffi")]
pub mod parquet_ffi {
    unsafe extern "C++" {
        #[namespace = ""]
        #[cxx_name = "FileSystemWrapper"]
        type ParquetFileSystemWrapper = crate::lance_ffi::FileSystemWrapper;
    }

    struct ParquetWriterConfig {
        compression: String,
        compression_level: i32,
        enable_dictionary: bool,
        dictionary_page_size_limit: usize,
        enc_enable: bool,
        enc_algorithm: String,
        enc_key: Vec<u8>,
        enc_meta: Vec<u8>,
    }

    struct ParquetFileSizes {
        file_size: u64,
        footer_size: u64,
    }

    #[derive(Clone, Default)]
    struct ParquetReaderConfig {
        file_size: u64,
        footer_size: u64,
        hole_size_limit: u64,
        range_size_limit: u64,
        lazy_prebuffer: bool,
        disable_talon_before_open: bool,
        key_retriever_ctx: usize,
        key_retrieve_fn: usize,
        key_free_fn: usize,
        key_drop_ctx_fn: usize,
    }

    struct ParquetRowGroupStat {
        num_rows: i64,
        total_byte_size: i64,
    }

    #[derive(Clone, Copy, Default)]
    struct ParquetBloomFilterLocation {
        has_filter: bool,
        offset: i64,
        has_length: bool,
        length: i64,
    }

    extern "Rust" {
        type RustParquetWriter;
        type RustParquetMetadata;
        type RustParquetReader;

        unsafe fn open_parquet_writer(
            fs: SharedPtr<ParquetFileSystemWrapper>,
            path: &str,
            schema: *mut u8,
            config: ParquetWriterConfig,
        ) -> Result<Box<RustParquetWriter>>;
        unsafe fn write_batch(
            self: &mut RustParquetWriter,
            array: *mut u8,
            schema: *mut u8,
        ) -> Result<()>;
        fn flush_row_group(self: &mut RustParquetWriter) -> Result<()>;
        fn append_kv_metadata(self: &mut RustParquetWriter, key: &[u8], value: &[u8])
        -> Result<()>;
        fn tell(self: &RustParquetWriter) -> u64;
        fn close(self: &mut RustParquetWriter) -> Result<ParquetFileSizes>;

        fn open_parquet_reader(
            fs: SharedPtr<ParquetFileSystemWrapper>,
            path: &str,
            config: ParquetReaderConfig,
        ) -> Result<Box<RustParquetReader>>;
        fn open_parquet_reader_with_metadata(
            fs: SharedPtr<ParquetFileSystemWrapper>,
            path: &str,
            config: ParquetReaderConfig,
            metadata: &RustParquetMetadata,
        ) -> Result<Box<RustParquetReader>>;
        unsafe fn open_parquet_reader_async(
            fs: SharedPtr<ParquetFileSystemWrapper>,
            path: &str,
            config: ParquetReaderConfig,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        unsafe fn take_parquet_reader_handle(handle: u64) -> Box<RustParquetReader>;
        fn parse_parquet_metadata_from_footer(
            footer_bytes: &[u8],
            file_size: u64,
        ) -> Result<Box<RustParquetMetadata>>;

        fn metadata(self: &RustParquetReader) -> Box<RustParquetMetadata>;
        unsafe fn read_row_groups(
            self: &RustParquetReader,
            rg_indices: &[i32],
            root_col_indices: &[i32],
            out_stream: *mut u8,
        ) -> Result<()>;
        unsafe fn read_row_groups_async(
            self: &RustParquetReader,
            rg_indices: &[i32],
            root_col_indices: &[i32],
            out_stream: *mut u8,
            callback: usize,
            context: usize,
        ) -> Result<()>;

        fn cache_size(self: &RustParquetMetadata) -> usize;
        unsafe fn export_schema(self: &RustParquetMetadata, out_schema: *mut u8) -> Result<()>;
        fn get_kv_metadata(self: &RustParquetMetadata, key: &str, out_value: &mut String) -> bool;
        fn num_row_groups(self: &RustParquetMetadata) -> usize;
        fn num_leaf_columns(self: &RustParquetMetadata) -> usize;
        fn row_group_stats(self: &RustParquetMetadata) -> Vec<ParquetRowGroupStat>;
        fn row_group_compressed_size(
            self: &RustParquetMetadata,
            rg_idx: usize,
            leaf_col_indices: &[i32],
        ) -> Result<u64>;
        fn row_group_uncompressed_sizes(
            self: &RustParquetMetadata,
            rg_idx: usize,
        ) -> Result<Vec<i64>>;
        unsafe fn export_column_statistics(
            self: &RustParquetMetadata,
            field_indices: &[i32],
            leaf_col_indices: &[i32],
            out_array: *mut u8,
            out_schema: *mut u8,
        ) -> Result<()>;
        fn bloom_filter_location(
            self: &RustParquetMetadata,
            rg_idx: usize,
            leaf_col_idx: usize,
        ) -> Result<ParquetBloomFilterLocation>;
        fn clone_metadata(self: &RustParquetMetadata) -> Box<RustParquetMetadata>;
    }
}

#[cxx::bridge(namespace = "milvus_storage::lance::ffi")]
pub mod lance_ffi {
    unsafe extern "C++" {
        include!("milvus-storage/filesystem/ffi/filesystem_internal.h");

        // Lance may share one ScanScheduler across datasets. The scheduler
        // retains the ObjectStore created by the first dataset, so a
        // reader-owned C++ filesystem holder cannot keep that ObjectStore's
        // wrapper address valid after the originating dataset is destroyed.
        // Pass an opaque shared lease instead, allowing the Rust ObjectStore
        // and scheduler to retain the exact FileSystemWrapper they use.
        // Vortex's reader-local holder is sufficient because it does not have
        // this cross-dataset scheduler ownership path.
        #[namespace = ""]
        type FileSystemWrapper;
    }

    /// Lance data storage format
    #[repr(u8)]
    #[derive(Debug, Clone, Copy)]
    enum LanceDataStorageFormat {
        Legacy = 0,
        V2_1 = 1,
        V2_2 = 2,
        V2_3 = 3,
    }

    /// Test-only Lance IO statistics with read-and-reset semantics.
    struct LanceIOStats {
        read_iops: u64,
        read_bytes: u64,
    }

    struct LanceFragmentInfo {
        id: u64,
        row_count: u64,
        /// Total data file bytes, or zero if any file size is unknown.
        file_size: u64,
        fingerprint: String,
    }

    struct LanceColumnMemoryEstimate {
        field_id: i32,
        memory_size: u64,
    }

    extern "Rust" {

        type BlockingDataset;
        /// Test instrumentation for the ObjectStore retained by this dataset.
        ///
        /// When datasets share a ScanScheduler, scheduled reads are tracked by the
        /// ObjectStore captured from the dataset that created that scheduler. This
        /// method therefore must not be interpreted as per-dataset accounting.
        pub fn io_stats_incremental(self: &BlockingDataset) -> LanceIOStats;
        /// Open the latest Dataset when version is zero, or the exact snapshot
        /// identified by a non-zero version.
        pub fn open_dataset(
            filesystem: SharedPtr<FileSystemWrapper>,
            uri: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
            version: u64,
        ) -> Result<Box<BlockingDataset>>;
        pub unsafe fn open_dataset_async(
            filesystem: SharedPtr<FileSystemWrapper>,
            uri: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
            version: u64,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        pub unsafe fn take_dataset_handle(handle: u64) -> Box<BlockingDataset>;
        /// Resolve only the latest manifest location and return its version.
        /// This does not load or decode the manifest, construct a Dataset, or
        /// initialize a ScanScheduler.
        pub fn resolve_latest_dataset_version(
            filesystem: SharedPtr<FileSystemWrapper>,
            uri: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
        ) -> Result<u64>;
        pub unsafe fn resolve_latest_dataset_version_async(
            filesystem: SharedPtr<FileSystemWrapper>,
            uri: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        pub unsafe fn write_dataset(
            uri: &str,
            stream_ptr: *mut u8,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
            data_storage_format: LanceDataStorageFormat,
            enable_stable_row_ids: bool,
        ) -> Result<Vec<u64>>;
        pub fn delete_rows(
            uri: &str,
            predicate: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
        ) -> Result<()>;
        pub fn create_scalar_index(
            uri: &str,
            column: &str,
            index_type: &str,
            index_params_json: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
        ) -> Result<()>;

        pub fn externalize_row_ids_for_testing(uri: &str) -> Result<()>;

        pub fn version(self: &BlockingDataset) -> u64;
        pub fn get_all_fragment_ids(self: &BlockingDataset) -> Vec<u64>;
        fn explore_fragments(self: &BlockingDataset) -> Result<Vec<LanceFragmentInfo>>;
        pub fn get_fragment_deletion_positions(
            dataset: &BlockingDataset,
            fragment_id: u64,
        ) -> Result<Vec<u64>>;
        pub fn get_fragment_physical_row_count(
            dataset: &BlockingDataset,
            fragment_id: u64,
        ) -> Result<u64>;
        pub fn get_fragment_row_count(dataset: &BlockingDataset, fragment_id: u64) -> Result<u64>;
        pub unsafe fn get_fragment_row_count_async(
            dataset: &BlockingDataset,
            fragment_id: u64,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        type FragmentFilesMetadata;
        pub unsafe fn take_column_memory_sizes(handle: u64) -> Vec<u64>;
        pub unsafe fn get_fragment_schema(
            dataset: &BlockingDataset,
            fragment_id: u64,
            out_schema_ptr: *mut u8,
        ) -> Result<()>;

        type BlockingFragmentReader;
        pub unsafe fn open_fragment_reader(
            dataset: &BlockingDataset,
            fragment_id: u64,
            schema_rawptr: *mut u8,
            metadata: *const FragmentFilesMetadata,
        ) -> Result<Box<BlockingFragmentReader>>;
        pub unsafe fn open_fragment_reader_async(
            dataset: &BlockingDataset,
            fragment_id: u64,
            schema_rawptr: *mut u8,
            metadata: *const FragmentFilesMetadata,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        pub unsafe fn take_fragment_reader_handle(handle: u64) -> Box<BlockingFragmentReader>;

        // BlockingFragmentReader functions
        pub fn get_files_metadata(self: &BlockingFragmentReader) -> Box<FragmentFilesMetadata>;
        pub unsafe fn read_fragment_zone_maps_async(
            self: &BlockingFragmentReader,
            dataset: &BlockingDataset,
            chunk_ends: &[u64],
            callback: usize,
            context: usize,
        ) -> Result<()>;
        // Top-level dataset columns in schema order, using retained footers.
        pub fn estimate_fragment_column_memory(
            self: &BlockingFragmentReader,
        ) -> Result<Vec<LanceColumnMemoryEstimate>>;
        pub unsafe fn estimate_fragment_column_memory_async(
            self: &BlockingFragmentReader,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        pub fn estimate_fragment_memory(self: &BlockingFragmentReader) -> Result<u64>;
        pub fn number_of_rows(self: &BlockingFragmentReader) -> Result<u64>;
        pub unsafe fn take_as_single_batch(
            self: &BlockingFragmentReader,
            indices: &[u32],
            out_array: *mut u8,
        ) -> Result<()>;

        pub unsafe fn take_as_stream(
            self: &BlockingFragmentReader,
            indices: &[u32],
            batch_size: u32,
            out_stream: *mut u8,
        ) -> Result<()>;

        pub unsafe fn take_async(
            self: &BlockingFragmentReader,
            indices: &[u32],
            out_stream: *mut u8,
            callback: usize,
            context: usize,
        ) -> Result<()>;

        pub unsafe fn read_all_as_stream(
            self: &BlockingFragmentReader,
            batch_size: u32,
            out_stream: *mut u8,
        ) -> Result<()>;

        pub unsafe fn read_ranges_as_stream(
            self: &BlockingFragmentReader,
            row_range_start: u32,
            row_range_end: u32,
            batch_size: u32,
            out_stream: *mut u8,
        ) -> Result<()>;
        pub unsafe fn read_ranges_async(
            self: &BlockingFragmentReader,
            row_range_start: u32,
            row_range_end: u32,
            batch_size: u32,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        pub unsafe fn take_record_batch_stream(handle: u64, out_stream: *mut u8);

        // BlockingScanner: dataset-level scan
        type BlockingScanner;
        pub unsafe fn create_scanner(
            dataset: &BlockingDataset,
            schema_ptr: *mut u8,
            batch_size: u32,
        ) -> Result<Box<BlockingScanner>>;

        pub fn count_rows(self: &BlockingScanner) -> Result<u64>;

        pub unsafe fn open_stream(self: &BlockingScanner, out_stream: *mut u8) -> Result<()>;

        // Dataset-level take
        pub unsafe fn dataset_take(
            dataset: &BlockingDataset,
            indices: &[u64],
            schema_ptr: *mut u8,
            out_stream: *mut u8,
        ) -> Result<()>;

    }
} // mod lance_ffi

// FileSystemWrapper is immutable after construction. Its shared Arrow
// filesystem is already used concurrently by C++ format readers.
unsafe impl Send for lance_ffi::FileSystemWrapper {}
unsafe impl Sync for lance_ffi::FileSystemWrapper {}

#[cxx::bridge(namespace = "milvus_storage::deltalake::ffi")]
pub mod deltalake_ffi {
    unsafe extern "C++" {
        #[namespace = ""]
        #[cxx_name = "FileSystemWrapper"]
        type DeltaFileSystemWrapper = crate::lance_ffi::FileSystemWrapper;
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DeltaStorageKind {
        Local,
        Remote,
    }

    struct DeltaFilesystemBinding {
        kind: DeltaStorageKind,
        scheme: String,
        authority: String,
        local_root: String,
    }

    struct DeltaFileInfo {
        fingerprint: String,
        path: String,
        file_size: u64,
        row_count: u64,
    }

    struct DeltaStatisticsColumn {
        physical_name: String,
        logical_name: String,
    }

    struct GeneratedDeltaDv {
        bytes: Vec<u8>,
        offset: i32,
        size: i32,
        cardinality: i64,
    }

    struct DeltaDvPositions {
        rows: Vec<u64>,
    }

    struct GeneratedDeltaDvDescriptor {
        offset: i32,
        size: i32,
        cardinality: i64,
        inline_data: String,
    }

    struct GeneratedDeltaDvContainer {
        bytes: Vec<u8>,
        descriptors: Vec<GeneratedDeltaDvDescriptor>,
    }

    #[repr(u8)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DeltaTestTableKind {
        Basic,
        Appended,
        Partitioned,
        Checkpointed,
    }

    extern "Rust" {
        type DeltaSnapshotContext;
        fn delta_test_write_local_table(
            path: &str,
            num_rows: u64,
            kind: DeltaTestTableKind,
        ) -> Result<()>;
        fn delta_test_deletion_vector(positions: &[u64]) -> Result<GeneratedDeltaDv>;
        fn delta_test_deletion_vectors(
            vectors: Vec<DeltaDvPositions>,
        ) -> Result<GeneratedDeltaDvContainer>;
        fn delta_open_snapshot(
            filesystem: SharedPtr<DeltaFileSystemWrapper>,
            table_url: &str,
            requested_version: i64,
            binding: DeltaFilesystemBinding,
        ) -> Result<Box<DeltaSnapshotContext>>;
        fn delta_snapshot_version(self: &DeltaSnapshotContext) -> u64;
        fn delta_snapshot_files(self: &DeltaSnapshotContext) -> &[DeltaFileInfo];
        fn delta_load_snapshot(
            filesystem: SharedPtr<DeltaFileSystemWrapper>,
            table_url: &str,
            version: i64,
            binding: DeltaFilesystemBinding,
        ) -> Result<Box<DeltaSnapshotContext>>;
        unsafe fn delta_snapshot_export_schema(
            self: &DeltaSnapshotContext,
            output: usize,
        ) -> Result<()>;
        fn delta_snapshot_memory_size(self: &DeltaSnapshotContext) -> u64;
        fn delta_snapshot_has_partition_columns(self: &DeltaSnapshotContext) -> bool;
        type DeltaFileContext;
        unsafe fn delta_load_file(
            self: &DeltaSnapshotContext,
            location: &str,
            file_schema: usize,
            physical_rows: u64,
            expected_live: u64,
            expected_size: u64,
        ) -> Result<Box<DeltaFileContext>>;
        fn delta_file_deletions(self: &DeltaFileContext) -> &[u64];
        fn delta_file_rows(self: &DeltaFileContext) -> u64;
        fn delta_file_live_rows(self: &DeltaFileContext) -> u64;
        fn delta_file_memory_size(self: &DeltaFileContext) -> u64;
        fn delta_file_plan(
            self: &DeltaFileContext,
            snapshot: &DeltaSnapshotContext,
            names: Vec<String>,
        ) -> Result<Box<DeltaReadPlan>>;
        type DeltaReadPlan;
        fn delta_plan_columns(self: &DeltaReadPlan) -> &[String];
        fn delta_plan_statistics_columns(self: &DeltaReadPlan) -> Vec<DeltaStatisticsColumn>;
        unsafe fn delta_plan_export_schema(self: &DeltaReadPlan, output: usize) -> Result<()>;
        unsafe fn delta_plan_apply(
            self: &DeltaReadPlan,
            input_array: usize,
            input_schema: usize,
            output_array: usize,
            output_schema: usize,
        ) -> Result<()>;
    }
}

#[cxx::bridge(namespace = "milvus_storage::paimon::ffi")]
pub mod paimon_ffi {
    unsafe extern "C++" {
        #[namespace = ""]
        #[cxx_name = "FileSystemWrapper"]
        type PaimonFileSystemWrapper = crate::lance_ffi::FileSystemWrapper;
    }

    /// A single physical file or atomic DataSplit returned by Paimon planning.
    struct PaimonFileInfo {
        path: String,
        file_size: u64,
        metadata_json: String,
    }

    struct PaimonDataFile {
        path: String,
        file_size: i64,
    }

    extern "Rust" {
        type BlockingPaimonDataSplitReader;

        fn paimon_split_data_files(
            metadata_json: &str,
            expected_table_location: &str,
        ) -> Result<Vec<PaimonDataFile>>;

        fn paimon_plan_files(
            filesystem: SharedPtr<PaimonFileSystemWrapper>,
            table_location: &str,
            snapshot_id: i64,
            scan_mode: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
        ) -> Result<Vec<PaimonFileInfo>>;

        fn paimon_read_deletion_vector(
            filesystem: SharedPtr<PaimonFileSystemWrapper>,
            path: &str,
            data_file_path: &str,
            offset: u64,
            length: u64,
            expected_cardinality: i64,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
        ) -> Result<Vec<u64>>;

        fn paimon_open_data_split_reader(
            filesystem: SharedPtr<PaimonFileSystemWrapper>,
            metadata_json: &str,
            expected_table_location: &str,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
        ) -> Result<Box<BlockingPaimonDataSplitReader>>;

        unsafe fn export_schema(
            self: &BlockingPaimonDataSplitReader,
            out_schema_ptr: *mut u8,
        ) -> Result<()>;

        unsafe fn open_stream(
            self: &BlockingPaimonDataSplitReader,
            projected_columns: Vec<String>,
            out_stream_ptr: *mut u8,
        ) -> Result<()>;
    }
}

#[cxx::bridge(namespace = "milvus_storage::paimon::ffi")]
pub mod paimon_test_ffi {
    struct PaimonTestTableInfo {
        snapshot_ids: Vec<i64>,
    }

    extern "Rust" {
        /// Create a repository-owned local Paimon fixture through the public
        /// paimon-rust writer/commit APIs.
        fn paimon_create_test_table(
            table_location: &str,
            num_rows: u64,
            mode: &str,
            deleted_positions: Vec<i64>,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
            file_format: &str,
            dimension: u32,
        ) -> Result<PaimonTestTableInfo>;
    }
}

#[cxx::bridge(namespace = "milvus_storage::vortex::ffi")]
pub mod vortex_ffi {
    struct VortexWriteSummary {
        file_size: u64,
        footer_size: u64,
    }

    struct CoalescingWindow {
        distance: u64,
        max_size: u64,
    }

    struct RowGroupZoneMapPruningStats {
        prune_eval_count: u64,
        pruned_row_group_count: u64,
    }

    extern "Rust" {
        type DType;
        // Factory functions for creating DType
        fn dtype_null() -> Box<DType>;
        fn dtype_bool(nullable: bool) -> Box<DType>;
        fn dtype_primitive(ptype: PType, nullable: bool) -> Box<DType>;
        fn dtype_decimal(precision: u8, scale: i8, nullable: bool) -> Box<DType>;
        fn dtype_utf8(nullable: bool) -> Box<DType>;
        fn dtype_binary(nullable: bool) -> Box<DType>;
        unsafe fn from_arrow(ffi_schema: *mut u8, non_nullable: bool) -> Result<Box<DType>>;
        // Methods for DType
        fn to_string(self: &DType) -> String;

        type Scalar;
        fn bool_scalar_new(value: bool) -> Box<Scalar>;
        fn i8_scalar_new(value: i8) -> Box<Scalar>;
        fn i16_scalar_new(value: i16) -> Box<Scalar>;
        fn i32_scalar_new(value: i32) -> Box<Scalar>;
        fn i64_scalar_new(value: i64) -> Box<Scalar>;
        fn u8_scalar_new(value: u8) -> Box<Scalar>;
        fn u16_scalar_new(value: u16) -> Box<Scalar>;
        fn u32_scalar_new(value: u32) -> Box<Scalar>;
        fn u64_scalar_new(value: u64) -> Box<Scalar>;
        fn f32_scalar_new(value: f32) -> Box<Scalar>;
        fn f64_scalar_new(value: f64) -> Box<Scalar>;
        fn string_scalar_new(value: &str) -> Box<Scalar>;
        fn binary_scalar_new(value: &[u8]) -> Box<Scalar>;
        fn cast_scalar(self: &Scalar, dtype: &DType) -> Result<Box<Scalar>>;

        type Expr;
        fn literal(scalar: Box<Scalar>) -> Box<Expr>;
        fn root() -> Box<Expr>;
        fn column(name: String) -> Box<Expr>;
        fn get_item(field: String, child: Box<Expr>) -> Box<Expr>;
        fn not_(child: Box<Expr>) -> Box<Expr>;
        fn is_null(child: Box<Expr>) -> Box<Expr>;
        // binary op
        fn eq(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn not_eq_(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn gt(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn gt_eq(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn lt(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn lt_eq(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn and_(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn or_(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn checked_add(lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr>;
        fn select(fields: Vec<String>, child: Box<Expr>) -> Box<Expr>;

        type ParsedPredicate;
        fn parse_predicate_string(
            predicate: &str,
            column_names: Vec<String>,
            column_type_tags: Vec<u8>,
        ) -> Result<Box<ParsedPredicate>>;
        fn has_filter(self: &ParsedPredicate) -> bool;
        fn take_filter(self: &mut ParsedPredicate) -> Box<Expr>;

        // writer
        type VortexWriter;
        unsafe fn open_writer(
            fswrapper_ptr: *mut u8,
            path: &str,
            enable_stats: bool,
            format_version: u32,
            row_group_size: u64,
            enable_zstd: bool,
            enc_enable: bool,
            raw_key: &[u8],
            enc_meta: &[u8],
            enc_algorithm: &str,
        ) -> Result<Box<VortexWriter>>;
        unsafe fn write(
            self: &mut VortexWriter,
            in_schema: *mut u8,
            in_array: *mut u8,
        ) -> Result<()>;
        unsafe fn flush(self: &mut VortexWriter) -> Result<()>;
        unsafe fn close(self: &mut VortexWriter) -> Result<VortexWriteSummary>;

        // in-memory buffer codec (for footer bundles)
        type VortexBufferWriter;
        fn open_buffer_writer() -> Box<VortexBufferWriter>;
        unsafe fn push(
            self: &mut VortexBufferWriter,
            in_schema: *mut u8,
            in_array: *mut u8,
        ) -> Result<u64>;
        fn compressed_bytes(self: &VortexBufferWriter) -> u64;
        fn finish(self: &mut VortexBufferWriter) -> Result<Vec<u8>>;
        unsafe fn read_vortex_buffer(
            bytes: &[u8],
            expected_schema: *mut u8,
            out_stream: *mut u8,
        ) -> Result<()>;

        // reader
        type VortexFile;
        fn row_count(self: &VortexFile) -> u64;
        unsafe fn get_schema(self: &VortexFile, out_schema: *mut u8) -> Result<()>;
        fn scan_builder(
            self: &VortexFile,
            window: CoalescingWindow,
        ) -> Result<Box<VortexScanBuilder>>;
        unsafe fn scan_builder_with_schema(
            self: &VortexFile,
            in_schema: *mut u8,
        ) -> Result<Box<VortexScanBuilder>>;
        fn splits(self: &VortexFile) -> Result<&[u64]>;
        fn uncompressed_sizes(self: &VortexFile) -> Vec<u64>;
        fn root_layout_encoding(self: &VortexFile) -> String;
        fn row_group_zone_map_count(self: &VortexFile) -> Result<u64>;
        unsafe fn read_row_group_zone_maps_async(
            self: &VortexFile,
            out_stream: *mut u8,
            callback: usize,
            context: usize,
        ) -> Result<()>;
        fn row_group_zone_map_data_before_zones(self: &VortexFile) -> Result<bool>;
        fn zone_map_segment_ids(self: &VortexFile) -> Result<Vec<u64>>;
        fn footer_byte_range(self: &VortexFile, file_size: u64) -> Result<Vec<u64>>;
        fn segment_bytes(self: &VortexFile, flat_segment_id: u64) -> Result<Vec<u64>>;
        fn field_layout_units(self: &VortexFile, field_name: &str) -> Result<Vec<u64>>;
        fn prune_row_groups(
            self: &VortexFile,
            predicate: &str,
            candidate_row_group_ids: &[u64],
        ) -> Result<Vec<u64>>;
        fn vortex_eof_size() -> u64;
        fn vortex_required_footer_tail_size(tail_bytes: &[u8], file_size: u64) -> Result<u64>;

        unsafe fn open_file(
            fswrapper_ptr: *mut u8,
            path: &str,
            file_size: u64,
            footer_size: u64,
            cache_initial_read: bool,
            key_retriever_ctx: usize,
            key_retrieve_fn: usize,
            key_free_fn: usize,
            key_drop_ctx_fn: usize,
        ) -> Result<Box<VortexFile>>;

        type VortexScanBuilder;
        fn with_filter(self: &mut VortexScanBuilder, filter: Box<Expr>);
        fn with_filter_ref(self: &mut VortexScanBuilder, filter: &Expr);
        fn with_projection(self: &mut VortexScanBuilder, projection: Box<Expr>);
        fn with_projection_ref(self: &mut VortexScanBuilder, projection: &Expr);
        fn with_row_indices_projection(self: &mut VortexScanBuilder, field_name: &str);
        fn with_split_row_indices(self: &mut VortexScanBuilder, split_row_indices: bool);
        fn with_row_range(self: &mut VortexScanBuilder, row_range_start: u64, row_range_end: u64);
        fn with_row_ranges(self: &mut VortexScanBuilder, starts: &[u64], ends: &[u64]);
        fn with_include_by_index(self: &mut VortexScanBuilder, include_by_index: &[u64]);
        fn with_limit(self: &mut VortexScanBuilder, limit: u64);
        unsafe fn with_output_schema(
            self: &mut VortexScanBuilder,
            output_schema: *mut u8,
        ) -> Result<()>;
        unsafe fn scan_builder_into_stream(
            builder: Box<VortexScanBuilder>,
            out_stream: *mut u8,
        ) -> Result<()>;
        fn scan_builder_into_raw_handle(builder: Box<VortexScanBuilder>) -> usize;

        // IO trace
        fn reset_io_trace_ffi();
        fn print_io_trace_ffi();
        fn disable_io_trace_ffi();

        // Row-group zonemap pruning diagnostics
        fn reset_row_group_zone_map_pruning_stats_ffi();
        fn row_group_zone_map_pruning_stats_ffi() -> RowGroupZoneMapPruningStats;
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy)]
    enum PType {
        U8,
        U16,
        U32,
        U64,
        I8,
        I16,
        I32,
        I64,
        F16,
        F32,
        F64,
    }
}

#[cxx::bridge(namespace = "milvus_storage::iceberg::ffi")]
pub mod iceberg_ffi {
    unsafe extern "C++" {
        #[namespace = ""]
        #[cxx_name = "FileSystemWrapper"]
        type IcebergFileSystemWrapper = crate::lance_ffi::FileSystemWrapper;
    }

    /// Per-file info returned from plan_files.
    struct IcebergFileInfo {
        /// Absolute data file URI from Iceberg metadata
        data_file_path: String,
        /// Physical row count (before deletes)
        record_count: u64,
        /// Data file bytes from the snapshot manifest.
        file_size: u64,
        /// Number of rows deleted from this data file
        num_deleted_rows: u64,
        /// JSON-serialized delete file references.
        /// Empty Vec when no deletes apply to this file.
        delete_metadata_json: Vec<u8>,
    }

    extern "Rust" {
        /// Plan files for a given Iceberg table + snapshot.
        /// Returns one IcebergFileInfo per data file.
        ///
        /// Uses iceberg-rust's TableScan::plan_files() internally
        /// which handles snapshot resolution, delete file association,
        /// sequence number filtering, and partition matching.
        fn iceberg_plan_files(
            filesystem: SharedPtr<IcebergFileSystemWrapper>,
            metadata_location: &str,
            snapshot_id: i64,
            read_option_keys: Vec<String>,
            read_option_values: Vec<String>,
        ) -> Result<Vec<IcebergFileInfo>>;
    }
}

#[cxx::bridge(namespace = "milvus_storage::iceberg::ffi")]
pub mod iceberg_test_ffi {
    /// Info returned after creating a test Iceberg table.
    struct IcebergTestTableInfo {
        /// Path to the metadata.json file
        metadata_location: String,
        /// Snapshot ID of the created snapshot
        snapshot_id: i64,
        /// URI of the data file written
        data_file_uri: String,
    }

    extern "Rust" {
        /// Create a test Iceberg table on local filesystem or cloud storage.
        ///
        /// Schema: id (int64), name (string), value (float64)
        /// Data: id=0..N-1, name="row_0".."row_{N-1}", value=i*1.5
        ///
        /// For cloud storage, pass storage options (e.g., s3.access-key-id, s3.region).
        /// For local filesystem, pass empty storage options.
        fn iceberg_create_test_table(
            table_dir: &str,
            num_rows: u64,
            with_positional_deletes: bool,
            deleted_positions: Vec<i64>,
            storage_options_keys: Vec<String>,
            storage_options_values: Vec<String>,
            // Empty string = no override. Set e.g. to "gs" when physically
            // writing via "s3://" S3-compat to GCS but intending to read via
            // native "gs://" — iceberg-rust otherwise bakes the write-time
            // scheme into every level of metadata and never swaps it on read.
            record_scheme_override: &str,
        ) -> Result<IcebergTestTableInfo>;
    }
}
