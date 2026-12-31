// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::TOKIO_RT;

use futures::stream::StreamExt;
use futures::{FutureExt, TryStreamExt};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::result::Result as RustResult;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use tokio::runtime::Handle;
use tokio::sync::{Mutex, OnceCell};

use arrow::compute::interleave;
use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::Array;
use arrow_array::ffi::FFI_ArrowArray;
use arrow_array::{
    ArrayRef, RecordBatch, RecordBatchReader, StructArray, UInt32Array, UInt64Array, new_null_array,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

use lance::dataset::AutoCleanupParams;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::cleanup::{CleanupPolicy, RemovalStats};
use lance::dataset::fragment::{FileFragment, FileMetadataMap, FragReadConfig, FragmentReader};
use lance::dataset::index::LanceIndexStoreExt;
use lance::dataset::optimize::{CompactionOptions as RustCompactionOptions, compact_files};
use lance::dataset::refs::{Ref, TagContents};
use lance::dataset::scanner::Scanner;
use lance::dataset::statistics::{DataStatistics, DatasetStatisticsExt};
use lance::dataset::transaction::{Operation, Transaction};
use lance::dataset::{CommitBuilder, Dataset, ReadParams, Version, WriteMode, WriteParams};
use lance::{Error as LanceError, Result};
use lance_core::utils::deletion::DeletionVector;
use lance_encoding::version::LanceFileVersion;

use crate::lance_ffi::{LanceColumnMemoryEstimate, LanceDataStorageFormat};
use crate::lance_fingerprint::LanceFingerprint;

use lance::index::DatasetIndexExt;
use lance_index::IndexType;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::scalar::{IndexStore, ScalarIndexParams, lance_format::LanceIndexStore};
use lance_table::format::{Fragment, IndexMetadata};
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::rowids::RowIdSequence;
use lance_table::utils::stream::ReadBatchFutStream;

use lance::io::ObjectStoreParams;
use lance_io::object_store::{ObjectStoreProvider, StorageOptionsAccessor};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};

use crate::filesystem_object_store::FooterRead;
use crate::lance_object_store::{
    FFIObjectStoreProvider, FFIReadOptions, build_filesystem_session, native_mutation_store_params,
    shared_scan_scheduler,
};

#[derive(Clone)]
pub struct BlockingDataset {
    pub(crate) inner: Dataset,
    object_store: Arc<lance::io::ObjectStore>,
    // The scheduler is dataset-local by default and domain-shared when explicitly
    // configured.
    scan_scheduler: Arc<OnceLock<Arc<ScanScheduler>>>,
    zone_maps: Arc<ZoneMapCache>,
}

#[derive(Default)]
struct ZoneMapCache {
    indices: OnceCell<Arc<Vec<IndexMetadata>>>,
    batches: Mutex<HashMap<uuid::Uuid, Arc<OnceCell<Arc<ZoneMapBatch>>>>>,
}

struct ZoneMapBatch {
    ranges_by_fragment: HashMap<u64, Vec<ZoneMapRange>>,
    statistics: RecordBatch,
}

struct ZoneMapRange {
    start: u64,
    end: u64,
    row: usize,
}

#[derive(Clone, Copy)]
struct ZoneMapMatch {
    batch_index: usize,
    row: usize,
    whole_zone: bool,
}

impl ZoneMapCache {
    async fn load_batch(
        &self,
        dataset: &Dataset,
        index: &IndexMetadata,
    ) -> Result<Arc<ZoneMapBatch>> {
        let cached = self
            .batches
            .lock()
            .await
            .entry(index.uuid)
            .or_default()
            .clone();
        cached
            .get_or_try_init(|| async {
                let store = LanceIndexStore::from_dataset_for_existing(dataset, index).await?;
                let file = store.open_index_file("zonemap.lance").await?;
                let batch = file.read_range(0..file.num_rows(), None).await?;
                let coordinate = |name| -> Result<&UInt64Array> {
                    batch
                        .column_by_name(name)
                        .and_then(|array| array.as_any().downcast_ref::<UInt64Array>())
                        .filter(|array| array.null_count() == 0)
                        .ok_or_else(|| {
                            LanceError::invalid_input(format!(
                                "Invalid Lance ZoneMap column {name}"
                            ))
                        })
                };
                let fragments = coordinate("fragment_id")?;
                let starts = coordinate("zone_start")?;
                let lengths = coordinate("zone_length")?;
                let nans = batch
                    .column_by_name("nan_count")
                    .and_then(|array| array.as_any().downcast_ref::<UInt32Array>())
                    .filter(|array| array.null_count() == 0)
                    .ok_or_else(|| {
                        LanceError::invalid_input("Invalid Lance ZoneMap column nan_count")
                    })?;
                let mut ranges_by_fragment = HashMap::<u64, Vec<ZoneMapRange>>::new();
                for row in 0..batch.num_rows() {
                    // The ZoneMap and Arrow MinMax can order NaNs differently.
                    if nans.value(row) == 0 {
                        let start = starts.value(row);
                        let end = start.checked_add(lengths.value(row)).ok_or_else(|| {
                            LanceError::invalid_input("Lance ZoneMap row range overflows")
                        })?;
                        ranges_by_fragment
                            .entry(fragments.value(row))
                            .or_default()
                            .push(ZoneMapRange { start, end, row });
                    }
                }
                for ranges in ranges_by_fragment.values_mut() {
                    ranges.sort_unstable_by_key(|range| range.start);
                }
                let schema = batch.schema();
                let statistics = batch.project(&[
                    schema.index_of("min")?,
                    schema.index_of("max")?,
                    schema.index_of("null_count")?,
                ])?;
                Ok::<_, LanceError>(Arc::new(ZoneMapBatch {
                    ranges_by_fragment,
                    statistics,
                }))
            })
            .await
            .map(Arc::clone)
    }
}

/// Immutable file footers, deletion state, and stable row IDs for one snapshot's fragment.
#[derive(Clone)]
pub struct FragmentFilesMetadata {
    files: Arc<FileMetadataMap>,
    deletion_vector: Option<Arc<DeletionVector>>,
    sorted_deletions: Arc<[u32]>,
    row_id_sequence: Option<Arc<RowIdSequence>>,
    uri: String,
    version: u64,
    fragment_id: u64,
}

impl FragmentFilesMetadata {
    fn for_fragment(&self, dataset: &BlockingDataset, fragment_id: u64) -> Result<Self> {
        if self.fragment_id != fragment_id
            || self.uri != dataset.inner.uri()
            || self.version != dataset.inner.version().version
        {
            return Err(LanceError::invalid_input(format!(
                "File metadata does not belong to this dataset and fragment: expected fragment {} version {}, got fragment {} version {}",
                fragment_id,
                dataset.inner.version().version,
                self.fragment_id,
                self.version
            )));
        }
        Ok(self.clone())
    }
}

impl BlockingDataset {
    fn new(inner: Dataset) -> Result<Self> {
        let object_store = TOKIO_RT.block_on(inner.object_store(None))?;
        Ok(Self {
            inner,
            object_store,
            scan_scheduler: Arc::new(OnceLock::new()),
            zone_maps: Arc::default(),
        })
    }

    // Called inside TOKIO_RT when opening fragment readers.
    fn fragment_read_config(&self, read_config: FragReadConfig) -> FragReadConfig {
        if read_config.scan_scheduler.is_some() {
            return read_config;
        }

        let scan_scheduler = self
            .scan_scheduler
            .get_or_init(|| {
                ScanScheduler::new(
                    self.object_store.clone(),
                    SchedulerConfig::max_bandwidth(&self.object_store),
                )
            })
            .clone();
        read_config.with_scan_scheduler(scan_scheduler)
    }

    pub fn write(
        reader: impl RecordBatchReader + Send + 'static,
        uri: &str,
        params: Option<WriteParams>,
    ) -> Result<Self> {
        let inner = TOKIO_RT.block_on(Dataset::write(reader, uri, params))?;
        Self::new(inner)
    }

    pub fn commit(
        uri: &str,
        operation: Operation,
        read_version: Option<u64>,
        storage_options: HashMap<String, String>,
    ) -> Result<Self> {
        let inner = TOKIO_RT.block_on(Dataset::commit(
            uri,
            operation,
            read_version,
            Some(ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(storage_options),
                )),
                ..Default::default()
            }),
            None,
            Default::default(),
            false, // TODO: support enable_v2_manifest_paths
        ))?;
        Self::new(inner)
    }

    pub fn latest_version(&self) -> Result<u64> {
        let version = TOKIO_RT.block_on(self.inner.latest_version_id())?;
        Ok(version)
    }

    pub fn list_versions(&self) -> Result<Vec<Version>> {
        let versions = TOKIO_RT.block_on(self.inner.versions())?;
        Ok(versions)
    }

    pub fn version(&self) -> u64 {
        self.inner.version().version
    }

    pub fn checkout_version(&mut self, version: u64) -> Result<Self> {
        let inner = TOKIO_RT.block_on(self.inner.checkout_version(version))?;
        Self::new(inner)
    }

    pub fn checkout_tag(&mut self, tag: &str) -> Result<Self> {
        let inner = TOKIO_RT.block_on(self.inner.checkout_version(tag))?;
        Self::new(inner)
    }

    pub fn checkout_latest(&mut self) -> Result<()> {
        TOKIO_RT.block_on(self.inner.checkout_latest())?;
        Ok(())
    }

    pub fn restore(&mut self) -> Result<()> {
        TOKIO_RT.block_on(self.inner.restore())?;
        Ok(())
    }

    pub fn list_tags(&self) -> Result<HashMap<String, TagContents>> {
        let tags = TOKIO_RT.block_on(self.inner.tags().list())?;
        Ok(tags)
    }

    pub fn list_branches(&self) -> Result<HashMap<String, lance::dataset::refs::BranchContents>> {
        let branches = TOKIO_RT.block_on(self.inner.list_branches())?;
        Ok(branches)
    }

    pub fn create_branch(
        &mut self,
        branch: &str,
        version: u64,
        source_branch: Option<&str>,
    ) -> Result<Self> {
        let reference = match source_branch {
            Some(b) => Ref::from((b, version)),
            None => Ref::from(version),
        };
        let inner = TOKIO_RT.block_on(self.inner.create_branch(branch, reference, None))?;
        Self::new(inner)
    }

    pub fn delete_branch(&mut self, branch: &str) -> Result<()> {
        TOKIO_RT.block_on(self.inner.delete_branch(branch))?;
        Ok(())
    }

    pub fn checkout_reference(
        &mut self,
        branch: Option<String>,
        version: Option<u64>,
        tag: Option<String>,
    ) -> Result<Self> {
        let reference = if let Some(tag_name) = tag {
            Ref::from(tag_name.as_str())
        } else {
            Ref::Version(branch, version)
        };
        let inner = TOKIO_RT.block_on(self.inner.checkout_version(reference))?;
        Self::new(inner)
    }

    pub fn create_tag(
        &mut self,
        tag: &str,
        version_number: u64,
        branch: Option<&str>,
    ) -> Result<()> {
        let reference = Ref::Version(branch.map(str::to_string), Some(version_number));
        TOKIO_RT.block_on(self.inner.tags().create(tag, reference))?;
        Ok(())
    }

    pub fn delete_tag(&mut self, tag: &str) -> Result<()> {
        TOKIO_RT.block_on(self.inner.tags().delete(tag))?;
        Ok(())
    }

    pub fn update_tag(&mut self, tag: &str, version: u64, branch: Option<&str>) -> Result<()> {
        let reference = Ref::Version(branch.map(str::to_string), Some(version));
        TOKIO_RT.block_on(self.inner.tags().update(tag, reference))?;
        Ok(())
    }

    pub fn get_version(&self, tag: &str) -> Result<u64> {
        let version = TOKIO_RT.block_on(self.inner.tags().get_version(tag))?;
        Ok(version)
    }

    pub fn count_rows(&self, filter: Option<String>) -> Result<usize> {
        let rows = TOKIO_RT.block_on(self.inner.count_rows(filter))?;
        Ok(rows)
    }

    pub fn calculate_data_stats(&self) -> Result<DataStatistics> {
        let stats = TOKIO_RT.block_on(Arc::new(self.clone().inner).calculate_data_stats())?;
        Ok(stats)
    }

    pub fn list_indexes(&self) -> Result<Arc<Vec<IndexMetadata>>> {
        let indexes = TOKIO_RT.block_on(self.inner.load_indices())?;
        Ok(indexes)
    }

    pub fn commit_transaction(
        &mut self,
        transaction: Transaction,
        write_params: HashMap<String, String>,
    ) -> Result<Self> {
        let new_dataset = TOKIO_RT.block_on(
            CommitBuilder::new(Arc::new(self.clone().inner))
                .with_store_params(ObjectStoreParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(write_params),
                    )),
                    ..Default::default()
                })
                .execute(transaction),
        )?;
        Self::new(new_dataset)
    }

    pub fn read_transaction(&self) -> Result<Option<Transaction>> {
        let transaction = TOKIO_RT.block_on(self.inner.read_transaction())?;
        Ok(transaction)
    }

    pub fn get_table_metadata(&self) -> Result<HashMap<String, String>> {
        Ok(self.inner.metadata().clone())
    }

    pub fn compact(&mut self, options: RustCompactionOptions) -> Result<()> {
        // Compaction can advance the dataset snapshot in place.
        self.zone_maps = Arc::default();
        TOKIO_RT.block_on(compact_files(&mut self.inner, options, None))?;
        Ok(())
    }

    pub fn cleanup_with_policy(&mut self, policy: CleanupPolicy) -> Result<RemovalStats> {
        Ok(TOKIO_RT.block_on(self.inner.cleanup_with_policy(policy))?)
    }

    pub fn get_all_fragments(&self) -> Vec<Fragment> {
        self.inner.manifest().fragments.clone().to_vec()
    }

    pub fn get_fragment(&self, id: u64) -> Option<Fragment> {
        self.inner
            .manifest()
            .fragments
            .iter()
            .find(|f| f.id == id)
            .cloned()
    }

    pub fn explore_fragments(&self) -> Result<Vec<crate::lance_ffi::LanceFragmentInfo>> {
        let manifest = self.inner.manifest();
        let root = self.inner.uri();
        if manifest.fragments.is_empty() {
            return Ok(Vec::new());
        }
        let fingerprints = LanceFingerprint::new(manifest, root)?;
        // Readers look up fragments by ID, so each ID must identify exactly one file set.
        let mut ids = HashSet::with_capacity(manifest.fragments.len());
        manifest
            .fragments
            .iter()
            .map(|fragment| {
                if !ids.insert(fragment.id) {
                    return Err(LanceError::invalid_input(format!(
                        "Duplicate Lance fragment ID {}",
                        fragment.id
                    )));
                }
                let row_count = fragment.num_rows().ok_or_else(|| {
                    LanceError::invalid_input(format!(
                        "Fragment {} has no row count metadata",
                        fragment.id
                    ))
                })? as u64;
                let fingerprint = fingerprints.calculate(fragment, row_count)?;
                // Only publish complete fragment totals that fit the manifest's signed byte count.
                let file_size = fragment
                    .files
                    .iter()
                    .try_fold(0_u64, |total, file| {
                        total.checked_add(file.file_size_bytes.get()?.get())
                    })
                    .filter(|&size| size <= i64::MAX as u64)
                    .unwrap_or(0);
                Ok(crate::lance_ffi::LanceFragmentInfo {
                    id: fragment.id,
                    row_count,
                    file_size,
                    fingerprint,
                })
            })
            .collect()
    }

    pub fn io_stats_incremental(&self) -> crate::lance_ffi::LanceIOStats {
        let stats = self.object_store.io_stats_incremental();
        crate::lance_ffi::LanceIOStats {
            read_iops: stats.read_iops,
            read_bytes: stats.read_bytes,
        }
    }

    pub fn get_all_fragment_ids(&self) -> Vec<u64> {
        self.inner
            .manifest()
            .fragments
            .iter()
            .map(|f| f.id)
            .collect()
    }
}

use crate::iceberg_bridgeimpl::vec_to_hashmap;

fn filesystem_dataset_builder(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
) -> Result<(DatasetBuilder, FFIReadOptions)> {
    if filesystem.is_null() {
        return Err(LanceError::invalid_input(
            "open_dataset requires a non-null filesystem",
        ));
    }

    let storage_options = vec_to_hashmap(storage_options_keys, storage_options_values);
    let read_options = FFIReadOptions::parse(storage_options)?;
    let dataset_url = lance_io::object_store::uri_to_url(uri)?;
    let provider = Arc::new(FFIObjectStoreProvider::new(
        filesystem,
        &dataset_url,
        &read_options,
    )?) as Arc<dyn ObjectStoreProvider>;
    let session = build_filesystem_session(dataset_url.scheme(), provider);
    let read_params = ReadParams {
        index_cache_size_bytes: 0,
        metadata_cache_size_bytes: 0,
        store_options: Some(ObjectStoreParams::default()),
        ..Default::default()
    };
    let builder = DatasetBuilder::from_uri(uri)
        .with_read_params(read_params)
        .with_session(session);
    Ok((builder, read_options))
}

async fn open_dataset_impl(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
    version: u64,
) -> Result<Box<BlockingDataset>> {
    let (mut builder, read_options) = filesystem_dataset_builder(
        filesystem,
        uri,
        storage_options_keys,
        storage_options_values,
    )?;
    if version != 0 {
        builder = builder.with_version(version);
    }
    let inner = builder.load().await?;
    let object_store = inner.object_store(None).await?;
    // FIXME: Add FooterRead Extensions to Legacy's PreviousFileReader before
    // enabling footer-only Talon for Legacy. Its footer and data requests
    // currently both use untagged GETs and need the original filesystem policy.
    let is_v2 =
        inner.manifest().data_storage_format.lance_file_version()? != LanceFileVersion::Legacy;
    let scan_scheduler = OnceLock::new();
    if is_v2 {
        read_options
            .disable_talon_by_default
            .store(true, Ordering::Relaxed);
        // Legacy reads bypass this scheduler and use their dataset's store.
        // Only publish V2 stores here, so all shared schedulers use this policy.
        scan_scheduler
            .set(shared_scan_scheduler(
                read_options.object_store_prefix().to_string(),
                &object_store,
            )?)
            .expect("a newly opened BlockingDataset has no scan scheduler");
    }
    let dataset = BlockingDataset {
        inner,
        object_store,
        scan_scheduler: Arc::new(scan_scheduler),
        zone_maps: Arc::default(),
    };
    Ok(Box::new(dataset))
}

pub fn open_dataset(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
    version: u64,
) -> Result<Box<BlockingDataset>> {
    block_on(open_dataset_impl(
        filesystem,
        uri,
        storage_options_keys,
        storage_options_values,
        version,
    ))
}

/// Marks the message of a panic for the C++ bridge (kPanicMarker), which reports an error
/// that callers do not retry.
const RUST_PANIC_MARKER: &str = "__RUST_PANICKED__";

/// Returns a caught panic as an error, and marks the panic of a task that Lance spawned,
/// which Lance itself returns as an error.
fn panic_to_error<T>(result: std::thread::Result<Result<T>>) -> Result<T> {
    let message = match result {
        Ok(Err(error)) if is_task_panic(&error) => error.to_string(),
        Ok(result) => return result,
        Err(payload) => payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("unknown panic payload")
            .to_owned(),
    };
    Err(LanceError::Internal {
        message: format!("{RUST_PANIC_MARKER}; Lance panicked: {message}"),
        location: snafu::location!(),
    })
}

fn is_task_panic(error: &LanceError) -> bool {
    std::iter::successors(Some(error as &(dyn std::error::Error + 'static)), |cause| {
        cause.source()
    })
    .filter_map(|cause| cause.downcast_ref::<tokio::task::JoinError>())
    .any(tokio::task::JoinError::is_panic)
}

/// Returns a panic as an error. Lance trusts what it reads from a file, such as offsets and
/// type names, so a corrupt file can make it panic, and a panic that reaches the C++ caller
/// aborts the process.
fn catch_panic<T>(call: impl FnOnce() -> Result<T>) -> Result<T> {
    panic_to_error(std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)))
}

/// Runs a Lance future on the bridge's runtime and returns a panic as an error. That
/// includes the panic of Tokio itself when C++ calls this on a thread of the runtime.
fn block_on<T>(future: impl std::future::Future<Output = Result<T>>) -> Result<T> {
    catch_panic(|| TOKIO_RT.block_on(future))
}

// transfer owned results through the completion callback. The callback reclaims
// every handle, even if the future was dropped. Submission errors never invoke
// the callback; successful submissions invoke it once.
unsafe fn spawn_lance_async(
    future: impl std::future::Future<Output = Result<u64>> + Send + 'static,
    callback: usize,
    context: usize,
) -> Result<()> {
    let callback: unsafe extern "C" fn(*mut std::ffi::c_void, u64, *const std::ffi::c_char) =
        unsafe { std::mem::transmute(callback) };
    catch_panic(|| {
        TOKIO_RT.spawn(async move {
            let result = std::panic::AssertUnwindSafe(future).catch_unwind().await;
            let error = match panic_to_error(result) {
                Ok(value) => {
                    unsafe { callback(context as *mut std::ffi::c_void, value, std::ptr::null()) };
                    return;
                }
                Err(error) => error.to_string(),
            };
            let error = std::ffi::CString::new(error.replace('\0', "\\0"))
                .expect("interior NULs were escaped");
            unsafe { callback(context as *mut std::ffi::c_void, 0, error.as_ptr()) };
        });
        Ok(())
    })
}

pub unsafe fn open_dataset_async(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
    version: u64,
    callback: usize,
    context: usize,
) -> Result<()> {
    let uri = uri.to_owned();
    unsafe {
        spawn_lance_async(
            async move {
                let dataset = open_dataset_impl(
                    filesystem,
                    &uri,
                    storage_options_keys,
                    storage_options_values,
                    version,
                )
                .await?;
                Ok(Box::into_raw(dataset) as u64)
            },
            callback,
            context,
        )
    }
}

pub unsafe fn take_dataset_handle(handle: u64) -> Box<BlockingDataset> {
    unsafe { Box::from_raw(handle as *mut BlockingDataset) }
}

async fn resolve_latest_dataset_version_impl(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
) -> Result<u64> {
    let (builder, _) = filesystem_dataset_builder(
        filesystem,
        uri,
        storage_options_keys,
        storage_options_values,
    )?;
    let (object_store, base_path, commit_handler) = builder.build_object_store().await?;
    let location = commit_handler
        .resolve_latest_location(&base_path, object_store.as_ref())
        .await?;
    Ok(location.version)
}

pub fn resolve_latest_dataset_version(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
) -> Result<u64> {
    block_on(resolve_latest_dataset_version_impl(
        filesystem,
        uri,
        storage_options_keys,
        storage_options_values,
    ))
}

pub unsafe fn resolve_latest_dataset_version_async(
    filesystem: cxx::SharedPtr<crate::lance_ffi::FileSystemWrapper>,
    uri: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
    callback: usize,
    context: usize,
) -> Result<()> {
    let uri = uri.to_owned();
    unsafe {
        spawn_lance_async(
            async move {
                resolve_latest_dataset_version_impl(
                    filesystem,
                    &uri,
                    storage_options_keys,
                    storage_options_values,
                )
                .await
            },
            callback,
            context,
        )
    }
}

pub unsafe fn write_dataset(
    uri: &str,
    stream_ptr: *mut u8,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
    data_storage_format: LanceDataStorageFormat,
    enable_stable_row_ids: bool,
) -> Result<Vec<u64>> {
    let storage_options = vec_to_hashmap(storage_options_keys, storage_options_values);
    let store_params = native_mutation_store_params(storage_options)?;

    let read_params = ReadParams {
        index_cache_size_bytes: 0,
        metadata_cache_size_bytes: 0,
        store_options: Some(store_params.clone()),
        ..Default::default()
    };
    let builder = DatasetBuilder::from_uri(uri).with_read_params(read_params);
    let existing_dataset = match block_on(builder.load()) {
        Ok(dataset) => Some(dataset),
        Err(LanceError::DatasetNotFound { .. } | LanceError::NotFound { .. }) => None,
        Err(error) => return Err(error),
    };
    let original_fragment_ids = existing_dataset
        .as_ref()
        .map(|dataset| {
            dataset
                .manifest()
                .fragments
                .iter()
                .map(|fragment| fragment.id)
                .collect::<HashSet<_>>()
        })
        .unwrap_or_default();

    let stream_ptr = stream_ptr as *mut FFI_ArrowArrayStream;
    let stream = unsafe { std::ptr::replace(stream_ptr, FFI_ArrowArrayStream::empty()) };
    let reader = ArrowArrayStreamReader::try_new(stream).map_err(|e| LanceError::IO {
        source: Box::new(e),
        location: snafu::location!(),
    })?;

    let lance_file_version = match data_storage_format {
        LanceDataStorageFormat::Legacy => LanceFileVersion::Legacy,
        LanceDataStorageFormat::V2_1 => LanceFileVersion::V2_1,
        LanceDataStorageFormat::V2_2 => LanceFileVersion::V2_2,
        LanceDataStorageFormat::V2_3 => LanceFileVersion::V2_3,
        _ => LanceFileVersion::Legacy,
    };

    let mut write_params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(lance_file_version),
        enable_stable_row_ids,
        enable_v2_manifest_paths: false,
        auto_cleanup: Some(AutoCleanupParams::default()),
        ..Default::default()
    };
    write_params.store_params = Some(store_params);

    let inner = match existing_dataset {
        Some(dataset) => block_on(Dataset::write(
            reader,
            Arc::new(dataset),
            Some(write_params),
        ))?,
        None => block_on(Dataset::write(reader, uri, Some(write_params)))?,
    };
    Ok(inner
        .manifest()
        .fragments
        .iter()
        .filter_map(|fragment| {
            (!original_fragment_ids.contains(&fragment.id)).then_some(fragment.id)
        })
        .collect())
}

pub fn delete_rows(
    uri: &str,
    predicate: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
) -> Result<()> {
    let storage_options = vec_to_hashmap(storage_options_keys, storage_options_values);
    let store_params = native_mutation_store_params(storage_options)?;
    let read_params = ReadParams {
        index_cache_size_bytes: 0,
        metadata_cache_size_bytes: 0,
        store_options: Some(store_params),
        ..Default::default()
    };
    let builder = DatasetBuilder::from_uri(uri).with_read_params(read_params);
    let mut dataset = block_on(builder.load())?;
    block_on(dataset.delete(predicate))?;
    Ok(())
}

pub fn create_scalar_index(
    uri: &str,
    column: &str,
    index_type: &str,
    index_params_json: &str,
    storage_options_keys: Vec<String>,
    storage_options_values: Vec<String>,
) -> Result<()> {
    let storage_options = vec_to_hashmap(storage_options_keys, storage_options_values);
    let store_params = native_mutation_store_params(storage_options)?;
    let read_params = ReadParams {
        index_cache_size_bytes: 0,
        metadata_cache_size_bytes: 0,
        store_options: Some(store_params),
        ..Default::default()
    };
    let params = ScalarIndexParams {
        index_type: index_type.to_owned(),
        params: (!index_params_json.is_empty()).then(|| index_params_json.to_owned()),
    };
    let builder = DatasetBuilder::from_uri(uri).with_read_params(read_params);
    block_on(async {
        let mut dataset = builder.load().await?;
        dataset
            .create_index_builder(&[column], IndexType::Scalar, &params)
            .await?;
        Ok(())
    })
}

/// Convert existing stable row IDs to external files for local cache tests.
pub fn externalize_row_ids_for_testing(uri: &str) -> Result<()> {
    use lance_table::format::{ExternalFile, RowIdMeta};

    block_on(async {
        let dataset = Dataset::open(uri).await?;
        let store = dataset.object_store(None).await?;
        let mut updated_fragments = dataset.manifest().fragments.as_ref().clone();
        for metadata in &mut updated_fragments {
            let Some(RowIdMeta::Inline(data)) = &metadata.row_id_meta else {
                return Err(LanceError::invalid_input(
                    "test requires inline stable row IDs",
                ));
            };
            let path = format!("row_ids_{}.bin", metadata.id);
            store
                .put(&dataset.branch_location().path.join(path.as_str()), data)
                .await?;
            metadata.row_id_meta = Some(RowIdMeta::External(ExternalFile {
                path,
                offset: 0,
                size: data.len() as u64,
            }));
        }
        // Publish the new row-ID references, preserving all data and deletions.
        // A false predicate records that this metadata update deletes no rows.
        let transaction = Transaction::new_from_version(
            dataset.version().version,
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids: Vec::new(),
                predicate: "false".into(),
            },
        );
        CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await?;
        Ok(())
    })
}

struct BatchFutStreamReader {
    stream: futures::stream::Buffered<ReadBatchFutStream>,
    schema: SchemaRef,
    runtime_handle: Handle,
}

impl Iterator for BatchFutStreamReader {
    type Item = RustResult<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        // Use the runtime handle to block on the async stream. The C++ caller gets this
        // batch through an Arrow C callback, which must not unwind (see catch_panic).
        catch_panic(|| self.runtime_handle.block_on(self.stream.next()).transpose())
            .transpose()
            .map(|res| {
                // Convert Lance Error to Arrow Error
                res.map_err(|e| ArrowError::from_external_error(Box::new(e)))
            })
    }
}

impl RecordBatchReader for BatchFutStreamReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

pub trait ToFFIStream {
    fn to_ffi_stream(self, schema: SchemaRef, handle: Handle) -> FFI_ArrowArrayStream;
}

pub trait ToFFIArray {
    fn to_ffi_array(self) -> FFI_ArrowArray;
}

impl ToFFIStream for ReadBatchFutStream {
    fn to_ffi_stream(self, schema: SchemaRef, handle: Handle) -> FFI_ArrowArrayStream {
        // Buffer the stream for concurrency
        let buffered_stream = self.buffered(1); // Adjust buffer size as needed

        let reader = BatchFutStreamReader {
            stream: buffered_stream,
            schema,
            runtime_handle: handle,
        };

        // Create FFI stream from the reader
        FFI_ArrowArrayStream::new(Box::new(reader))
    }
}

impl ToFFIArray for RecordBatch {
    fn to_ffi_array(self) -> FFI_ArrowArray {
        let struct_array = StructArray::from(self);
        let data = struct_array.into_data();
        FFI_ArrowArray::new(&data)
    }
}

pub async fn collect_stream_to_batches(
    stream: ReadBatchFutStream,
    concurrency: usize,
) -> Result<Vec<RecordBatch>> {
    stream.buffered(concurrency).try_collect::<Vec<_>>().await
}

#[derive(Clone)]
pub struct BlockingFragmentReader {
    pub inner: Arc<FragmentReader>,
    pub fragment: FileFragment,
    pub projection: ArrowSchema,
    files_metadata: FragmentFilesMetadata,
}

impl BlockingFragmentReader {
    pub async fn open(
        dataset: &BlockingDataset,
        fragment: Fragment,
        arrow_projection: &ArrowSchema,
        mut read_config: FragReadConfig,
        files_metadata: Option<FragmentFilesMetadata>,
    ) -> Result<Self> {
        let projection = arrow_projection.clone();
        let fragment = FileFragment::new(Arc::new(dataset.inner.clone()), fragment);

        // Retain all v2 footers, deletions, and row IDs before applying the initial
        // projection. Later readers share both without rereading or sorting.
        let files_metadata = match files_metadata {
            Some(metadata) => metadata,
            None => {
                let deletion_vector = fragment.get_deletion_vector().await?;
                let mut sorted_deletions = deletion_vector
                    .as_ref()
                    .map(|vector| vector.iter().collect::<Vec<_>>())
                    .unwrap_or_default();
                sorted_deletions.sort_unstable();
                let row_id_sequence = fragment.get_row_id_sequence().await?;
                let mut files = FileMetadataMap::with_capacity(fragment.metadata().files.len());
                for data_file in &fragment.metadata().files {
                    // Legacy readers use their own footer format and still open normally.
                    if data_file.is_legacy_file() {
                        continue;
                    }
                    let data_dir = match data_file.base_id {
                        Some(base_id) => {
                            let base_path = dataset
                                .inner
                                .manifest()
                                .base_paths
                                .get(&base_id)
                                .ok_or_else(|| {
                                    LanceError::invalid_input(format!(
                                        "base path {} not found",
                                        base_id
                                    ))
                                })?;
                            let path =
                                base_path.extract_path(dataset.inner.session().store_registry())?;
                            if base_path.is_dataset_root {
                                path.join("data")
                            } else {
                                path
                            }
                        }
                        None => dataset.inner.data_dir(),
                    };
                    let path = data_dir.join(data_file.path.as_str());
                    let scheduler = if data_file.base_id.is_none() {
                        read_config
                            .scan_scheduler
                            .as_ref()
                            .expect("V2 fragment reads have a scheduler")
                            .clone()
                    } else {
                        let object_store = dataset.inner.object_store(data_file.base_id).await?;
                        ScanScheduler::new(
                            object_store.clone(),
                            SchedulerConfig::max_bandwidth(&object_store),
                        )
                    };
                    let mut extensions = object_store::Extensions::new();
                    extensions.insert(FooterRead);
                    let file_scheduler = scheduler
                        .open_file_with_priority_and_extensions(
                            &path,
                            0,
                            &data_file.file_size_bytes,
                            extensions,
                        )
                        .await?;
                    let metadata = fragment.get_file_metadata(&file_scheduler).await?;
                    files.insert((data_file.base_id, data_file.path.clone()), metadata);
                }
                FragmentFilesMetadata {
                    files: Arc::new(files),
                    deletion_vector,
                    sorted_deletions: sorted_deletions.into(),
                    row_id_sequence,
                    uri: dataset.inner.uri().to_string(),
                    version: dataset.inner.version().version,
                    fragment_id: fragment.id() as u64,
                }
            }
        };
        if let Some(vector) = &files_metadata.deletion_vector {
            read_config = read_config.with_deletion_vector(vector.clone());
        }
        if let Some(sequence) = &files_metadata.row_id_sequence {
            read_config = read_config.with_row_id_sequence(sequence.clone());
        }

        let meta_schema = fragment.schema();
        let meta_columns: std::collections::HashSet<_> =
            meta_schema.fields.iter().map(|f| f.name.clone()).collect();

        let columns: Vec<_> = arrow_projection
            .fields()
            .iter()
            .map(|f| f.name())
            .filter(|n| meta_columns.contains(*n))
            .map(|n| n.clone())
            .collect();

        let projected_schema = meta_schema.project(&columns)?;
        let fragment_reader = fragment
            .open(&projected_schema, read_config, Some(&files_metadata.files))
            .await?;

        Ok(Self {
            inner: Arc::new(fragment_reader),
            fragment,
            projection,
            files_metadata,
        })
    }

    /// Map logical index to physical index, accounting for deletions.
    fn logical_to_physical(&self, logical: u32) -> u32 {
        if self.files_metadata.sorted_deletions.is_empty() {
            return logical;
        }
        let mut physical = logical;
        loop {
            let num_dels = self
                .files_metadata
                .sorted_deletions
                .partition_point(|&d| d <= physical) as u32;
            let new_physical = logical + num_dels;
            if new_physical == physical {
                break;
            }
            physical = new_physical;
        }
        physical
    }

    fn map_logical_indices(&self, logical_indices: &[u32]) -> Vec<u32> {
        if self.files_metadata.sorted_deletions.is_empty() {
            return logical_indices.to_vec();
        }
        logical_indices
            .iter()
            .map(|&i| self.logical_to_physical(i))
            .collect()
    }

    pub fn get_files_metadata(&self) -> Box<FragmentFilesMetadata> {
        Box::new(self.files_metadata.clone())
    }

    pub unsafe fn read_fragment_zone_maps_async(
        &self,
        dataset: &BlockingDataset,
        chunk_ends: &[u64],
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let reader = self.clone();
        let dataset = dataset.clone();
        let chunk_ends = chunk_ends.to_vec();
        unsafe {
            spawn_lance_async(
                async move {
                    let Some(batch) = reader.fragment_zone_maps(&dataset, &chunk_ends).await?
                    else {
                        return Ok(0);
                    };
                    let schema = batch.schema();
                    let batches = arrow_array::RecordBatchIterator::new([Ok(batch)], schema);
                    let stream = FFI_ArrowArrayStream::new(Box::new(batches));
                    Ok(Box::into_raw(Box::new(stream)) as u64)
                },
                callback,
                context,
            )
        }
    }

    async fn fragment_zone_maps(
        &self,
        dataset: &BlockingDataset,
        chunk_ends: &[u64],
    ) -> Result<Option<RecordBatch>> {
        if self.files_metadata.uri != dataset.inner.uri()
            || self.files_metadata.version != dataset.inner.version().version
        {
            return Err(LanceError::invalid_input(
                "Lance ZoneMap lookup requires the fragment reader's dataset snapshot",
            ));
        }
        // Inspect the manifest descriptors before opening any index data.
        let indices = dataset
            .zone_maps
            .indices
            .get_or_try_init(|| async {
                read_manifest_indexes(
                    &dataset.object_store,
                    dataset.inner.manifest_location(),
                    dataset.inner.manifest(),
                )
                .await
                .map(Arc::new)
            })
            .await?;
        // Reuse can change physical row addresses while raw zones keep their original addresses.
        if indices
            .iter()
            .any(|index| index.name == FRAG_REUSE_INDEX_NAME)
        {
            return Ok(None);
        }
        let fragment_id = self.files_metadata.fragment_id;
        let mut indices_by_field = HashMap::<i32, Vec<&IndexMetadata>>::new();
        for index in indices.iter().filter(|index| {
            index.index_version == 0
                && index
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|bitmap| bitmap.contains(fragment_id as u32))
                && index
                    .index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with(".ZoneMapIndexDetails"))
        }) {
            if let [field_id] = index.fields.as_slice() {
                indices_by_field.entry(*field_id).or_default().push(index);
            }
        }
        let schema = dataset.inner.schema();
        let columns_by_index = self
            .projection
            .fields()
            .iter()
            .filter_map(|field| {
                let field_id = schema.field(field.name())?.id;
                Some((field, indices_by_field.get(&field_id)?))
            })
            .collect::<Vec<_>>();
        if columns_by_index.is_empty() || chunk_ends.is_empty() {
            return Ok(None);
        }

        // Resolve live-row offsets once so every indexed column can reuse the physical ranges.
        let starts = std::iter::once(0).chain(chunk_ends.iter().copied());
        let mut physical_chunks = Vec::with_capacity(chunk_ends.len());
        for (start, end) in starts.zip(chunk_ends.iter().copied()) {
            if start >= end || end > self.inner.num_rows() as u64 {
                return Err(LanceError::invalid_input("Invalid Lance ZoneMap row range"));
            }
            let end = u32::try_from(end).map_err(|_| {
                LanceError::invalid_input("Lance statistics row range must fit in uint32")
            })?;
            let physical_start = u64::from(self.logical_to_physical(start as u32));
            let physical_end = u64::from(self.logical_to_physical(end - 1)) + 1;
            let has_deleted_rows = physical_end - physical_start != u64::from(end) - start;
            physical_chunks.push((physical_start..physical_end, has_deleted_rows));
        }

        // Overlap the index reads within this fragment's task.
        let results =
            futures::future::join_all(columns_by_index.iter().map(|&(field, indices)| {
                self.read_column_zone_maps(dataset, field, indices, &physical_chunks)
            }))
            .await;
        let mut columns = Vec::<(String, ArrayRef)>::with_capacity(columns_by_index.len());
        for ((field, _), result) in columns_by_index.into_iter().zip(results) {
            if let Some(zones) = result? {
                columns.push((field.name().clone(), Arc::new(zones)));
            }
        }
        if columns.is_empty() {
            return Ok(None);
        }
        // The batch has one row per logical chunk in input order.
        Ok(Some(RecordBatch::try_from_iter(columns)?))
    }

    async fn read_column_zone_maps(
        &self,
        dataset: &BlockingDataset,
        field: &ArrowField,
        indices: &[&IndexMetadata],
        chunks: &[(Range<u64>, bool)],
    ) -> Result<Option<StructArray>> {
        let mut matches = vec![None; chunks.len()];
        let mut batches = Vec::new();
        let needs_match = |matched: &Option<ZoneMapMatch>, has_deleted_rows: bool| {
            matched
                .as_ref()
                .is_none_or(|matched| !matched.whole_zone && !has_deleted_rows)
        };
        for index in indices {
            if !matches
                .iter()
                .zip(chunks)
                .any(|(matched, (_, deleted))| needs_match(matched, *deleted))
            {
                break;
            }
            let batch = match dataset.zone_maps.load_batch(&dataset.inner, index).await {
                Ok(batch) => batch,
                Err(error) => {
                    eprintln!(
                        "Warning: Skipping Lance ZoneMap statistics for column {} (index {}): {error:#}",
                        field.name(),
                        index.uuid
                    );
                    return Ok(None);
                }
            };
            if batch.statistics.column(0).data_type() != field.data_type()
                || batch.statistics.column(1).data_type() != field.data_type()
            {
                continue;
            }
            let Some(ranges) = batch
                .ranges_by_fragment
                .get(&self.files_metadata.fragment_id)
            else {
                continue;
            };
            for ((chunk, deleted), matched) in chunks.iter().zip(&mut matches) {
                if !needs_match(matched, *deleted) {
                    continue;
                }
                let position = ranges.partition_point(|range| range.start <= chunk.start);
                if position == 0 || ranges[position - 1].end < chunk.end {
                    continue;
                }
                let range = &ranges[position - 1];
                let whole_zone = !*deleted && range.start == chunk.start && range.end == chunk.end;
                // Keep the first covering bounds and prefer an exact match when it can supply a null count.
                if whole_zone || matched.is_none() {
                    *matched = Some(ZoneMapMatch {
                        batch_index: batches.len(),
                        row: range.row,
                        whole_zone,
                    });
                }
            }
            batches.push(batch);
        }
        if matches.iter().all(Option::is_none) {
            return Ok(None);
        }

        // Gather each bound into one array with one entry per logical chunk.
        let missing = new_null_array(field.data_type(), 1);
        let selection = matches
            .iter()
            .map(|matched| matched.map_or((0, 0), |matched| (matched.batch_index + 1, matched.row)))
            .collect::<Vec<_>>();
        let bounds = |column| {
            let inputs = std::iter::once(missing.as_ref())
                .chain(
                    batches
                        .iter()
                        .map(|batch| batch.statistics.column(column).as_ref()),
                )
                .collect::<Vec<_>>();
            interleave(&inputs, &selection)
        };
        let null_counts = matches
            .iter()
            .map(|matched| -> Result<Option<u64>> {
                let Some(matched) = matched.filter(|matched| matched.whole_zone) else {
                    return Ok(None);
                };
                let counts = batches[matched.batch_index]
                    .statistics
                    .column(2)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .filter(|counts| counts.is_valid(matched.row))
                    .ok_or_else(|| {
                        LanceError::invalid_input(format!(
                            "Invalid Lance ZoneMap null count for column {}",
                            field.name()
                        ))
                    })?;
                Ok(Some(u64::from(counts.value(matched.row))))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(StructArray::try_new(
            vec![
                Arc::new(ArrowField::new("min", field.data_type().clone(), true)),
                Arc::new(ArrowField::new("max", field.data_type().clone(), true)),
                Arc::new(ArrowField::new("null_count", DataType::UInt64, true)),
            ]
            .into(),
            vec![
                bounds(0)?,
                bounds(1)?,
                Arc::new(UInt64Array::from(null_counts)),
            ],
            None,
        )?))
    }

    /// Estimate all top-level dataset columns from retained footers, without I/O.
    pub fn estimate_fragment_column_memory(&self) -> Result<Vec<LanceColumnMemoryEstimate>> {
        catch_panic(|| {
            crate::lance_memory_estimator::estimate_fragment_column_memory(
                self.fragment.schema(),
                self.fragment.metadata(),
                &self.files_metadata.files,
                self.files_metadata.sorted_deletions.len() as u64,
            )
        })
    }

    pub unsafe fn estimate_fragment_column_memory_async(
        &self,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        // Own every estimator input before the borrowed C++ reader can expire.
        let fragment = self.fragment.clone();
        let files = self.files_metadata.files.clone();
        let deletion_count = self.files_metadata.sorted_deletions.len() as u64;
        unsafe {
            spawn_lance_async(
                async move {
                    let sizes = crate::lance_memory_estimator::estimate_fragment_column_memory(
                        fragment.schema(),
                        fragment.metadata(),
                        &files,
                        deletion_count,
                    )?
                    .into_iter()
                    .map(|estimate| estimate.memory_size)
                    .collect::<Vec<_>>();
                    Ok(Box::into_raw(Box::new(sizes)) as u64)
                },
                callback,
                context,
            )
        }
    }

    pub fn estimate_fragment_memory(&self) -> Result<u64> {
        Ok(self
            .estimate_fragment_column_memory()?
            .into_iter()
            .map(|estimate| estimate.memory_size)
            .fold(0_u64, u64::saturating_add))
    }

    pub fn number_of_rows(&self) -> Result<u64> {
        Ok(self.inner.num_rows() as u64)
    }

    pub fn take_as_single_batch(&self, indices: &[u32], out_array: *mut u8) -> Result<()> {
        let physical_indices = self.map_logical_indices(indices);
        let ffi_array = block_on(self.inner.take_as_batch(&physical_indices, None))?.to_ffi_array();
        let out_array = out_array as *mut FFI_ArrowArray;
        // # Safety
        // Arrow C array interface
        unsafe { std::ptr::write(out_array, ffi_array) };
        Ok(())
    }

    /// Schedule a take without blocking the C++ caller. The task owns its reader
    /// and indices, and writes the result into C++ context-owned output storage.
    ///
    /// # Safety
    /// Output storage, callback and context must remain valid until completion.
    /// The callback value is unused; the materialized stream is written before completion.
    pub unsafe fn take_async(
        &self,
        indices: &[u32],
        out_stream: *mut u8,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let reader = self.inner.clone();
        let indices = self.map_logical_indices(indices);
        let schema = Arc::new(self.projection.clone());
        let out_stream = out_stream as usize;
        unsafe {
            spawn_lance_async(
                async move {
                    let stream = reader.take(&indices, indices.len() as u32, None).await?;
                    let batches: Vec<RecordBatch> = stream.buffered(1).try_collect().await?;
                    // Export materialized batches so C stream get_next never re-enters Tokio.
                    let batches = arrow_array::RecordBatchIterator::new(
                        batches.into_iter().map(Ok::<_, ArrowError>),
                        schema,
                    );
                    let stream = FFI_ArrowArrayStream::new(Box::new(batches));
                    std::ptr::write(out_stream as *mut FFI_ArrowArrayStream, stream);
                    Ok(0)
                },
                callback,
                context,
            )
        }
    }

    pub unsafe fn take_as_stream(
        &self,
        indices: &[u32],
        batch_size: u32,
        out_stream: *mut u8,
    ) -> Result<()> {
        let physical_indices = self.map_logical_indices(indices);
        let read_batch_fut_stream = block_on(self.inner.take(&physical_indices, batch_size, None));

        let ffi_stream = read_batch_fut_stream?
            .to_ffi_stream(Arc::new(self.projection.clone()), TOKIO_RT.handle().clone());
        let out_stream = out_stream as *mut FFI_ArrowArrayStream;
        // # Safety
        // Arrow C stream interface
        unsafe { std::ptr::write(out_stream, ffi_stream) };
        Ok(())
    }

    pub unsafe fn read_all_as_stream(&self, batch_size: u32, out_stream: *mut u8) -> Result<()> {
        let read_batch_fut_stream = block_on(self.inner.read_all(batch_size))?;

        let ffi_stream = read_batch_fut_stream
            .to_ffi_stream(Arc::new(self.projection.clone()), TOKIO_RT.handle().clone());
        let out_stream = out_stream as *mut FFI_ArrowArrayStream;
        unsafe { std::ptr::write(out_stream, ffi_stream) };
        Ok(())
    }

    pub unsafe fn read_ranges_as_stream_internal(
        &self,
        range: Range<u32>,
        batch_size: u32,
        out_stream: *mut u8,
    ) -> Result<()> {
        let read_batch_fut_stream = block_on(self.inner.read_range(range, batch_size))?;

        let ffi_stream = read_batch_fut_stream
            .to_ffi_stream(Arc::new(self.projection.clone()), TOKIO_RT.handle().clone());
        let out_stream = out_stream as *mut FFI_ArrowArrayStream;
        unsafe { std::ptr::write(out_stream, ffi_stream) };
        Ok(())
    }

    pub unsafe fn read_ranges_as_stream(
        self: &BlockingFragmentReader,
        row_range_start: u32,
        row_range_end: u32,
        batch_size: u32,
        out_stream: *mut u8,
    ) -> Result<()> {
        unsafe {
            self.read_ranges_as_stream_internal(
                Range {
                    start: row_range_start,
                    end: row_range_end,
                },
                batch_size,
                out_stream,
            )
        }
    }

    pub unsafe fn read_ranges_async(
        &self,
        row_range_start: u32,
        row_range_end: u32,
        batch_size: u32,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let reader = self.inner.clone();
        let schema = Arc::new(self.projection.clone());
        unsafe {
            spawn_lance_async(
                async move {
                    if row_range_start > row_range_end || batch_size == 0 {
                        return Err(LanceError::invalid_input(
                            "invalid Lance range or zero batch size",
                        ));
                    }
                    let batches: Vec<RecordBatch> = if row_range_start == row_range_end {
                        Vec::new()
                    } else {
                        let stream = reader
                            .read_range(row_range_start..row_range_end, batch_size)
                            .await?;
                        stream.buffered(1).try_collect().await?
                    };
                    // As in Vortex, the returned C stream owns materialized batches and
                    // never drives Tokio or performs I/O from the C++ ReadNext call.
                    let batches = arrow_array::RecordBatchIterator::new(
                        batches.into_iter().map(Ok::<_, ArrowError>),
                        schema,
                    );
                    let stream = FFI_ArrowArrayStream::new(Box::new(batches));
                    Ok(Box::into_raw(Box::new(stream)) as u64)
                },
                callback,
                context,
            )
        }
    }
}

pub unsafe fn take_record_batch_stream(handle: u64, out_stream: *mut u8) {
    let stream = unsafe { Box::from_raw(handle as *mut FFI_ArrowArrayStream) };
    unsafe { std::ptr::write(out_stream as *mut FFI_ArrowArrayStream, *stream) };
}

async fn open_fragment_reader_impl(
    dataset: &BlockingDataset,
    fragment_id: u64,
    ffi_schema: arrow::ffi::FFI_ArrowSchema,
    files_metadata: Option<FragmentFilesMetadata>,
) -> Result<Box<BlockingFragmentReader>> {
    let fragment = dataset
        .get_fragment(fragment_id)
        .ok_or_else(|| LanceError::InvalidInput {
            source: format!("Fragment {} not found", fragment_id).into(),
            location: snafu::location!(),
        })?;

    let arrow_schema =
        ArrowSchema::try_from(&ffi_schema).map_err(|e| LanceError::InvalidInput {
            source: format!("Failed to convert schema: {}", e.to_string()).into(),
            location: snafu::location!(),
        })?;

    let read_config = if fragment.files.iter().any(|file| !file.is_legacy_file()) {
        dataset.fragment_read_config(FragReadConfig::default())
    } else {
        FragReadConfig::default()
    };
    let reader = BlockingFragmentReader::open(
        dataset,
        fragment,
        &arrow_schema,
        read_config,
        files_metadata,
    )
    .await?;
    Ok(Box::new(reader))
}

pub unsafe fn open_fragment_reader(
    dataset: &BlockingDataset,
    fragment_id: u64,
    schema_rawptr: *mut u8,
    metadata: *const FragmentFilesMetadata,
) -> Result<Box<BlockingFragmentReader>> {
    let schema = unsafe {
        arrow::ffi::FFI_ArrowSchema::from_raw(schema_rawptr as *mut arrow::ffi::FFI_ArrowSchema)
    };
    let files_metadata = unsafe { metadata.as_ref() }
        .map(|metadata| metadata.for_fragment(dataset, fragment_id))
        .transpose()?;
    block_on(open_fragment_reader_impl(
        dataset,
        fragment_id,
        schema,
        files_metadata,
    ))
}

pub unsafe fn open_fragment_reader_async(
    dataset: &BlockingDataset,
    fragment_id: u64,
    schema_rawptr: *mut u8,
    metadata: *const FragmentFilesMetadata,
    callback: usize,
    context: usize,
) -> Result<()> {
    // Consume the C schema and clone the dataset before the borrowed C++ inputs
    // expire. Both remain owned by the task until opening the fragment finishes.
    let schema = unsafe {
        arrow::ffi::FFI_ArrowSchema::from_raw(schema_rawptr as *mut arrow::ffi::FFI_ArrowSchema)
    };
    // Retain supplied metadata before the borrowed C++ handle can be released.
    let files_metadata = unsafe { metadata.as_ref() }
        .map(|metadata| metadata.for_fragment(dataset, fragment_id))
        .transpose()?;
    let dataset = dataset.clone();
    unsafe {
        spawn_lance_async(
            async move {
                let reader =
                    open_fragment_reader_impl(&dataset, fragment_id, schema, files_metadata)
                        .await?;
                Ok(Box::into_raw(reader) as u64)
            },
            callback,
            context,
        )
    }
}

pub unsafe fn take_fragment_reader_handle(handle: u64) -> Box<BlockingFragmentReader> {
    unsafe { Box::from_raw(handle as *mut BlockingFragmentReader) }
}

/// Get sorted deletion positions for a fragment. Returns empty vec if no deletions.
pub fn get_fragment_deletion_positions(
    dataset: &BlockingDataset,
    fragment_id: u64,
) -> Result<Vec<u64>> {
    let fragment_meta =
        dataset
            .get_fragment(fragment_id)
            .ok_or_else(|| LanceError::InvalidInput {
                source: format!("Fragment {} not found", fragment_id).into(),
                location: snafu::location!(),
            })?;
    let fragment = FileFragment::new(Arc::new(dataset.inner.clone()), fragment_meta);
    let dv = block_on(fragment.get_deletion_vector())?;
    match dv {
        Some(dv) => {
            let mut positions: Vec<u64> =
                dv.as_ref().clone().into_iter().map(|i| i as u64).collect();
            positions.sort();
            Ok(positions)
        }
        None => Ok(vec![]),
    }
}

pub fn get_fragment_physical_row_count(dataset: &BlockingDataset, fragment_id: u64) -> Result<u64> {
    let fragment = dataset
        .get_fragment(fragment_id)
        .ok_or_else(|| LanceError::InvalidInput {
            source: format!("Fragment {} not found", fragment_id).into(),
            location: snafu::location!(),
        })?;
    fragment
        .physical_rows
        .map(|n| n as u64)
        .ok_or_else(|| LanceError::InvalidInput {
            source: format!("Fragment {} has no physical_rows metadata", fragment_id).into(),
            location: snafu::location!(),
        })
}

pub fn get_fragment_row_count(dataset: &BlockingDataset, fragment_id: u64) -> Result<u64> {
    let fragment = dataset
        .get_fragment(fragment_id)
        .ok_or_else(|| LanceError::InvalidInput {
            source: format!("Fragment {} not found", fragment_id).into(),
            location: snafu::location!(),
        })?;
    fragment
        .num_rows()
        .map(|n| n as u64)
        .ok_or_else(|| LanceError::InvalidInput {
            source: format!("Fragment {} has no row count metadata", fragment_id).into(),
            location: snafu::location!(),
        })
}

pub unsafe fn get_fragment_row_count_async(
    dataset: &BlockingDataset,
    fragment_id: u64,
    callback: usize,
    context: usize,
) -> Result<()> {
    let dataset = dataset.clone();
    unsafe {
        spawn_lance_async(
            async move {
                let metadata = dataset.get_fragment(fragment_id).ok_or_else(|| {
                    LanceError::invalid_input(format!("Fragment {} not found", fragment_id))
                })?;
                let fragment = FileFragment::new(Arc::new(dataset.inner), metadata);
                Ok(fragment.count_rows(None).await? as u64)
            },
            callback,
            context,
        )
    }
}

/// Consume the successful async estimator result exactly once.
pub unsafe fn take_column_memory_sizes(handle: u64) -> Vec<u64> {
    unsafe { *Box::from_raw(handle as *mut Vec<u64>) }
}

pub unsafe fn get_fragment_schema(
    dataset: &BlockingDataset,
    fragment_id: u64,
    out_schema_ptr: *mut u8,
) -> Result<()> {
    let fragment_meta =
        dataset
            .get_fragment(fragment_id)
            .ok_or_else(|| LanceError::InvalidInput {
                source: format!("Fragment {} not found", fragment_id).into(),
                location: snafu::location!(),
            })?;

    // In Lance 7, FileFragment::schema() returns the current dataset schema. It
    // includes evolved nullable fields that may not be physically stored in this
    // fragment, matching the schema order used by the column memory estimator.
    // The clone is cheap because Dataset internally wraps state in Arcs.
    let file_fragment = FileFragment::new(Arc::new(dataset.inner.clone()), fragment_meta);
    let ffi_schema = catch_panic(|| {
        let arrow_schema: ArrowSchema = file_fragment.schema().into();
        arrow::ffi::FFI_ArrowSchema::try_from(&arrow_schema).map_err(|e| LanceError::InvalidInput {
            source: format!("Failed to export fragment schema: {}", e).into(),
            location: snafu::location!(),
        })
    })?;

    let out_ptr = out_schema_ptr as *mut arrow::ffi::FFI_ArrowSchema;
    unsafe { std::ptr::write(out_ptr, ffi_schema) };
    Ok(())
}

//=============================================================================
// BlockingScanner: dataset-level scan support
//=============================================================================

/// Simple RecordBatchReader backed by a Vec of batches
struct VecBatchReader {
    batches: std::vec::IntoIter<RecordBatch>,
    schema: SchemaRef,
}

impl Iterator for VecBatchReader {
    type Item = RustResult<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.batches.next().map(Ok)
    }
}

impl RecordBatchReader for VecBatchReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

pub struct BlockingScanner {
    inner: Scanner,
    schema: SchemaRef,
}

impl BlockingScanner {
    pub fn count_rows(&self) -> Result<u64> {
        Ok(block_on(self.inner.count_rows())?)
    }

    pub unsafe fn open_stream(&self, out_stream: *mut u8) -> Result<()> {
        let stream = block_on(self.inner.try_into_stream())?;
        let batches: Vec<RecordBatch> = block_on(stream.try_collect::<Vec<_>>())?;

        let reader = VecBatchReader {
            batches: batches.into_iter(),
            schema: self.schema.clone(),
        };
        let ffi_stream = FFI_ArrowArrayStream::new(Box::new(reader));
        let out_stream_ptr = out_stream as *mut FFI_ArrowArrayStream;
        unsafe { std::ptr::write(out_stream_ptr, ffi_stream) };
        Ok(())
    }
}

pub unsafe fn create_scanner(
    dataset: &BlockingDataset,
    schema_ptr: *mut u8,
    batch_size: u32,
) -> Result<Box<BlockingScanner>> {
    let ffi_schema = unsafe {
        arrow::ffi::FFI_ArrowSchema::from_raw(schema_ptr as *mut arrow::ffi::FFI_ArrowSchema)
    };
    let arrow_schema =
        ArrowSchema::try_from(&ffi_schema).map_err(|e| LanceError::InvalidInput {
            source: format!("Failed to convert schema: {}", e).into(),
            location: snafu::location!(),
        })?;

    let column_names: Vec<&str> = arrow_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();

    let scanner = catch_panic(|| {
        let mut scanner = dataset.inner.scan();
        scanner.project(&column_names)?;
        scanner.batch_size(batch_size as usize);
        Ok(scanner)
    })?;

    Ok(Box::new(BlockingScanner {
        inner: scanner,
        schema: Arc::new(arrow_schema),
    }))
}

pub unsafe fn dataset_take(
    dataset: &BlockingDataset,
    indices: &[u64],
    schema_ptr: *mut u8,
    out_stream: *mut u8,
) -> Result<()> {
    let ffi_schema = unsafe {
        arrow::ffi::FFI_ArrowSchema::from_raw(schema_ptr as *mut arrow::ffi::FFI_ArrowSchema)
    };
    let arrow_schema =
        ArrowSchema::try_from(&ffi_schema).map_err(|e| LanceError::InvalidInput {
            source: format!("Failed to convert schema: {}", e).into(),
            location: snafu::location!(),
        })?;

    let column_names: Vec<&str> = arrow_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();

    let projection = catch_panic(|| dataset.inner.schema().project(&column_names))?;
    let batch = block_on(dataset.inner.take(indices, projection))?;

    let reader = VecBatchReader {
        batches: vec![batch].into_iter(),
        schema: Arc::new(arrow_schema),
    };
    let ffi_stream = FFI_ArrowArrayStream::new(Box::new(reader));
    let out_stream_ptr = out_stream as *mut FFI_ArrowArrayStream;
    unsafe { std::ptr::write(out_stream_ptr, ffi_stream) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance::dataset::NewColumnTransform;
    use lance_table::format::{ExternalFile, RowIdMeta};

    #[test]
    fn projected_readers_reuse_stable_row_ids_across_sessions() {
        for external in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let uri = directory.path().to_str().unwrap();
            let batch =
                arrow_array::record_batch!(("i", Int32, [1, 2, 3]), ("j", Int32, [10, 20, 30]))
                    .unwrap();
            let mut manifest = TOKIO_RT.block_on(async {
                let mut dataset = Dataset::write(
                    arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                    uri,
                    Some(WriteParams {
                        enable_stable_row_ids: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
                dataset.delete("i = 1").await.unwrap();
                dataset.manifest().clone()
            });
            if external {
                let Some(RowIdMeta::Inline(data)) = &manifest.fragments[0].row_id_meta else {
                    panic!("small fixture should have inline row IDs");
                };
                let size = data.len() as u64;
                std::fs::write(directory.path().join("row_ids.bin"), data).unwrap();
                Arc::make_mut(&mut manifest.fragments)[0].row_id_meta =
                    Some(RowIdMeta::External(ExternalFile {
                        path: "row_ids.bin".into(),
                        offset: 0,
                        size,
                    }));
            }
            let serialized = manifest.serialized();
            let dataset = TOKIO_RT
                .block_on(
                    DatasetBuilder::from_uri(uri)
                        .with_serialized_manifest(&serialized)
                        .unwrap()
                        .with_session(Arc::new(lance::session::Session::new(
                            0,
                            0,
                            Default::default(),
                        )))
                        .load(),
                )
                .unwrap();
            let dataset = BlockingDataset::new(dataset).unwrap();
            let fragment = dataset.inner.manifest().fragments[0].clone();
            let projection = ArrowSchema::from(&dataset.inner.schema().project(&["i"]).unwrap());
            dataset.object_store.io_stats_incremental();
            let reader = TOKIO_RT
                .block_on(async {
                    BlockingFragmentReader::open(
                        &dataset,
                        fragment.clone(),
                        &projection,
                        dataset.fragment_read_config(FragReadConfig::default().with_row_id(true)),
                        None,
                    )
                    .await
                })
                .unwrap();
            let cold_io = dataset.object_store.io_stats_incremental();
            assert_eq!(cold_io.read_iops, 2 + u64::from(external));
            let metadata = reader.get_files_metadata();
            let session = Arc::downgrade(&dataset.inner.session());
            drop(reader);
            drop(dataset);
            assert!(session.upgrade().is_none());

            let dataset = TOKIO_RT
                .block_on(
                    DatasetBuilder::from_uri(uri)
                        .with_serialized_manifest(&serialized)
                        .unwrap()
                        .with_session(Arc::new(lance::session::Session::new(
                            0,
                            0,
                            Default::default(),
                        )))
                        .load(),
                )
                .unwrap();
            let dataset = BlockingDataset::new(dataset).unwrap();
            let metadata = metadata.for_fragment(&dataset, fragment.id).unwrap();
            let projection = ArrowSchema::from(&dataset.inner.schema().project(&["j"]).unwrap());
            dataset.object_store.io_stats_incremental();
            let reader = TOKIO_RT
                .block_on(async {
                    BlockingFragmentReader::open(
                        &dataset,
                        fragment,
                        &projection,
                        dataset.fragment_read_config(FragReadConfig::default().with_row_id(true)),
                        Some(metadata),
                    )
                    .await
                })
                .unwrap();
            let warm_io = dataset.object_store.io_stats_incremental();
            assert_eq!(warm_io.read_iops, 0, "external row IDs: {external}");
            assert_eq!(warm_io.read_bytes, 0, "external row IDs: {external}");
            let batches = TOKIO_RT
                .block_on(async {
                    reader
                        .inner
                        .read_all(3)
                        .await?
                        .buffered(1)
                        .try_collect::<Vec<_>>()
                        .await
                })
                .unwrap();
            assert_eq!(batches.len(), 1);
            let batch = &batches[0];
            assert_eq!(batch.num_rows(), 2);
            let values = batch["j"]
                .as_any()
                .downcast_ref::<arrow_array::Int32Array>()
                .unwrap();
            assert_eq!(values.values().as_ref(), &[20, 30]);
            let ids = batch["_rowid"]
                .as_any()
                .downcast_ref::<arrow_array::UInt64Array>()
                .unwrap();
            assert_eq!(ids.values().as_ref(), &[1, 2]);
        }
    }

    #[test]
    fn legacy_reader_opens_without_v2_footers() {
        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let batch = arrow_array::record_batch!(("i", Int32, [1, 2, 3])).unwrap();
        let projection = batch.schema();
        let dataset = TOKIO_RT
            .block_on(Dataset::write(
                arrow_array::RecordBatchIterator::new(vec![Ok(batch)], projection.clone()),
                uri,
                Some(lance::dataset::WriteParams {
                    data_storage_version: Some(lance_encoding::version::LanceFileVersion::Legacy),
                    ..Default::default()
                }),
            ))
            .unwrap();
        let dataset = BlockingDataset::new(dataset).unwrap();
        let fragment = dataset.inner.manifest().fragments[0].clone();
        assert!(fragment.files[0].is_legacy_file());
        let reader = TOKIO_RT
            .block_on(async {
                BlockingFragmentReader::open(
                    &dataset,
                    fragment,
                    &projection,
                    dataset.fragment_read_config(FragReadConfig::default()),
                    None,
                )
                .await
            })
            .unwrap();
        assert!(reader.get_files_metadata().files.is_empty());
        assert!(reader.estimate_fragment_column_memory().is_err());
        let batches = TOKIO_RT
            .block_on(async {
                let stream = reader.inner.read_all(3).await?;
                stream.buffered(1).try_collect::<Vec<_>>().await
            })
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    }

    #[test]
    fn narrow_projection_retains_footers_for_all_physical_files() {
        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let batch = arrow_array::record_batch!(("i", Int32, [1, 2, 3])).unwrap();
        let dataset = TOKIO_RT.block_on(async {
            let mut dataset = Dataset::write(
                arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                uri,
                None,
            )
            .await
            .unwrap();
            dataset
                .add_columns(
                    NewColumnTransform::SqlExpressions(vec![("j".into(), "i + 1".into())]),
                    None,
                    None,
                )
                .await
                .unwrap();
            dataset.delete("i = 1").await.unwrap();
            dataset
        });
        let dataset = BlockingDataset::new(dataset).unwrap();
        let fragment = dataset.inner.manifest().fragments[0].clone();
        assert_eq!(fragment.files.len(), 2);
        let projection = ArrowSchema::from(&dataset.inner.schema().project(&["i"]).unwrap());
        let reader = TOKIO_RT
            .block_on(async {
                BlockingFragmentReader::open(
                    &dataset,
                    fragment.clone(),
                    &projection,
                    dataset.fragment_read_config(FragReadConfig::default()),
                    None,
                )
                .await
            })
            .unwrap();
        let metadata = reader.get_files_metadata();
        assert_eq!(reader.number_of_rows().unwrap(), 2);
        assert_eq!(metadata.sorted_deletions.as_ref(), &[0]);
        let previous = TOKIO_RT
            .block_on(
                dataset
                    .inner
                    .checkout_version(dataset.inner.version().version - 1),
            )
            .unwrap();
        let previous = BlockingDataset::new(previous).unwrap();
        assert!(metadata.for_fragment(&previous, fragment.id).is_err());
        drop(previous);
        assert_eq!(metadata.files.len(), 2);
        assert!(metadata.for_fragment(&dataset, fragment.id + 1).is_err());
        assert!(Arc::ptr_eq(
            &metadata.for_fragment(&dataset, fragment.id).unwrap().files,
            &metadata.files,
        ));
        assert!(Arc::ptr_eq(&metadata.files, &reader.files_metadata.files));
        assert!(
            reader
                .estimate_fragment_column_memory()
                .unwrap()
                .iter()
                .all(|estimate| estimate.memory_size > 0)
        );

        // Footers and deletion state can be reused by another Session for the
        // same snapshot after the original Dataset and reader are gone.
        let version = dataset.inner.version().version;
        let previous_session = Arc::downgrade(&dataset.inner.session());
        drop(reader);
        drop(dataset);
        assert!(previous_session.upgrade().is_none());
        let dataset = TOKIO_RT
            .block_on(
                lance::dataset::builder::DatasetBuilder::from_uri(uri)
                    .with_version(version)
                    .with_session(Arc::new(lance::session::Session::new(
                        0,
                        0,
                        Default::default(),
                    )))
                    .load(),
            )
            .unwrap();
        let dataset = BlockingDataset::new(dataset).unwrap();
        assert!(!previous_session.ptr_eq(&Arc::downgrade(&dataset.inner.session())));
        let shared_metadata = metadata.for_fragment(&dataset, fragment.id).unwrap();
        assert!(Arc::ptr_eq(&shared_metadata.files, &metadata.files));
        dataset.object_store.io_stats_incremental();
        let projection = ArrowSchema::from(&dataset.inner.schema().project(&["j"]).unwrap());
        let reader = TOKIO_RT
            .block_on(async {
                BlockingFragmentReader::open(
                    &dataset,
                    fragment,
                    &projection,
                    dataset.fragment_read_config(FragReadConfig::default()),
                    Some(shared_metadata),
                )
                .await
            })
            .unwrap();
        let open_io = dataset.object_store.io_stats_incremental();
        assert_eq!(open_io.read_iops, 0);
        assert_eq!(open_io.read_bytes, 0);
        let batches = TOKIO_RT
            .block_on(async {
                let stream = reader.inner.read_all(3).await?;
                stream.buffered(1).try_collect::<Vec<_>>().await
            })
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        assert_eq!(batches[0].schema().field(0).name(), "j");
        assert_eq!(reader.map_logical_indices(&[0, 1]), vec![1, 2]);
        assert!(Arc::ptr_eq(
            &metadata.sorted_deletions,
            &reader.files_metadata.sorted_deletions
        ));
    }
}
