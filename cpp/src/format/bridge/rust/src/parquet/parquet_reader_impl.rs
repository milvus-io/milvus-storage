// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

use std::collections::HashSet;
use std::ffi::{CString, c_char, c_void};
use std::future::Future;
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, TryFutureExt, TryStreamExt};
use parquet::DecodeResult;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::async_reader::{AsyncFileReader, ParquetRecordBatchStreamBuilder};
use parquet::encryption::decrypt::{FileDecryptionProperties, KeyRetriever};
use parquet::file::metadata::{
    PageIndexPolicy, ParquetMetaData, ParquetMetaDataPushDecoder, RowGroupMetaData,
};
use parquet_arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, to_ffi};
use parquet_arrow_array::ffi_stream::FFI_ArrowArrayStream;
use parquet_arrow_array::{
    Array, ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchOptions, StructArray,
};
use parquet_arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};

use crate::TOKIO_RT;
use crate::key_retriever_ffi::FfiKeyRetrieverCore;
use crate::lance_ffi::FileSystemWrapper;
use crate::parquet_ffi::{ParquetBloomFilterLocation, ParquetReaderConfig, ParquetRowGroupStat};
use crate::parquet_io::{
    FilesystemParquetReader, PrebufferConfig, catch_ffi_panic, coalesce_ranges,
    panic_payload_message,
};

type AsyncCallback = unsafe extern "C" fn(*mut c_void, u64, *const c_char);

fn block_on_parquet<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
    if tokio::runtime::Handle::try_current().is_ok() {
        bail!(
            "cannot run synchronous Rust Parquet operation inside an active Tokio runtime thread; \
             dispatch continuations onto a non-inline executor"
        );
    }
    catch_ffi_panic("Rust Parquet reader", || TOKIO_RT.block_on(future))
}

unsafe fn spawn_parquet_async(
    future: impl Future<Output = Result<u64>> + Send + 'static,
    callback: usize,
    context: usize,
) -> Result<()> {
    if callback == 0 {
        bail!("null async callback for Rust Parquet reader");
    }
    let callback: AsyncCallback = unsafe { std::mem::transmute(callback) };
    catch_ffi_panic("Rust Parquet async spawn", || {
        TOKIO_RT.spawn(async move {
            let error = match AssertUnwindSafe(future).catch_unwind().await {
                Ok(Ok(value)) => {
                    unsafe { callback(context as *mut c_void, value, ptr::null()) };
                    return;
                }
                Ok(Err(err)) => err.to_string(),
                Err(payload) => panic_payload_message("Rust Parquet async task", payload),
            };
            let c_err = CString::new(error.replace('\0', "\\0")).expect("NULs escaped");
            unsafe { callback(context as *mut c_void, 0, c_err.as_ptr()) };
        });
        Ok(())
    })
}

/// Transfers ownership of an optional C++ key-retriever callback into a Rust
/// `FfiKeyRetrieverCore` immediately so its drop callback is always invoked on every
/// exit path (including config validation failures).
fn take_key_retriever(
    config: &ParquetReaderConfig,
) -> Result<Option<Arc<FileDecryptionProperties>>> {
    let retriever = unsafe {
        FfiKeyRetrieverCore::take(
            config.key_retriever_ctx,
            config.key_retrieve_fn,
            config.key_free_fn,
            config.key_drop_ctx_fn,
        )?
    };
    let Some(retriever) = retriever else {
        return Ok(None);
    };
    let props = FileDecryptionProperties::with_key_retriever(Arc::new(retriever)).build()?;
    Ok(Some(props))
}

fn export_batches_to_stream(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    out_stream: *mut u8,
) -> Result<()> {
    if out_stream.is_null() {
        bail!("null ArrowArrayStream output pointer");
    }
    let iterator = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let stream = FFI_ArrowArrayStream::new(Box::new(iterator));
    unsafe {
        ptr::write(out_stream.cast::<FFI_ArrowArrayStream>(), stream);
    }
    Ok(())
}

/// Projection resolved against the file schema.
struct ResolvedProjection {
    mask: ProjectionMask,
    leaf_indices: Vec<usize>,
    projected_schema: SchemaRef,
    /// Maps each output column position to its index in parquet-rs's file-ordered batch.
    /// `None` when the requested columns are already strictly increasing (no reordering needed).
    output_permutation: Option<Vec<usize>>,
}

fn resolve_projection_by_root_indices(
    metadata: &ArrowReaderMetadata,
    root_indices: &[i32],
) -> Result<ResolvedProjection> {
    let arrow_schema = metadata.schema();
    let parquet_schema = metadata.parquet_schema();
    let num_fields = arrow_schema.fields().len();

    if root_indices.is_empty() {
        return Ok(ResolvedProjection {
            mask: ProjectionMask::all(),
            leaf_indices: (0..parquet_schema.num_columns()).collect(),
            projected_schema: arrow_schema.clone(),
            output_permutation: None,
        });
    }

    let mut requested_roots = Vec::with_capacity(root_indices.len());
    for &raw_idx in root_indices {
        let root_idx = usize::try_from(raw_idx)
            .map_err(|_| anyhow!("negative projection field index: {raw_idx}"))?;
        if root_idx >= num_fields {
            bail!(
                "projection field index {root_idx} out of range (schema has {num_fields} fields)"
            );
        }
        requested_roots.push(root_idx);
    }

    let mut sorted_unique_roots = requested_roots.clone();
    sorted_unique_roots.sort_unstable();
    sorted_unique_roots.dedup();

    let mask = ProjectionMask::roots(parquet_schema, sorted_unique_roots.iter().copied());
    let leaf_indices: Vec<usize> = (0..parquet_schema.num_columns())
        .filter(|&leaf_idx| mask.leaf_included(leaf_idx))
        .collect();

    let output_permutation = (requested_roots != sorted_unique_roots).then(|| {
        requested_roots
            .iter()
            .map(|idx| {
                sorted_unique_roots
                    .binary_search(idx)
                    .expect("requested root exists in sorted_unique_roots")
            })
            .collect()
    });

    Ok(ResolvedProjection {
        mask,
        leaf_indices,
        projected_schema: Arc::new(arrow_schema.project(&requested_roots)?),
        output_permutation,
    })
}

fn reorder_batch(
    batch: &RecordBatch,
    projected_schema: &SchemaRef,
    permutation: &[usize],
) -> Result<RecordBatch> {
    let columns = permutation
        .iter()
        .map(|&idx| batch.column(idx).clone())
        .collect();
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        projected_schema.clone(),
        columns,
        &options,
    )?)
}

struct PlannedEntry {
    byte_range: Range<u64>,
    data: Option<Bytes>,
}

/// Plans coalesced column chunk byte ranges across all requested row groups.
///
/// With `lazy == false` (eager), every coalesced span across all requested row
/// groups is fetched concurrently up front. With `lazy == true` (Arrow C++
/// `ReadRangeCache::LazyImpl::WaitFor` semantics), spans are fetched on demand
/// per `get_byte_ranges` call (one row group at a time in `parquet-rs`), with
/// all missing spans required by that call fetched concurrently while keeping
/// cross-row-group coalesced buffers cached for subsequent row groups.
struct PrebufferedReader<R> {
    entries: Vec<PlannedEntry>,
    fallback: R,
}

impl<R: AsyncFileReader> PrebufferedReader<R> {
    async fn prepare(
        mut fallback: R,
        prebuffer_config: PrebufferConfig,
        metadata: &ParquetMetaData,
        rg_indices: &[usize],
        leaf_indices: &[usize],
    ) -> Result<Self> {
        let mut seen = HashSet::new();
        let mut ranges = Vec::new();
        for &rg_idx in rg_indices {
            let row_group = metadata.row_group(rg_idx);
            for &col_idx in leaf_indices {
                let col = row_group.column(col_idx);
                let data_offset = col.data_page_offset();
                if data_offset < 0 {
                    bail!("negative Parquet data page offset: {data_offset}");
                }
                let raw_start = match col.dictionary_page_offset() {
                    Some(d) if d < 0 => bail!("negative Parquet dictionary page offset: {d}"),
                    Some(d) if d > 0 && d < data_offset => d,
                    _ => data_offset,
                };
                let len = u64::try_from(col.compressed_size())
                    .map_err(|_| anyhow!("negative Parquet column compressed size"))?;
                if len == 0 {
                    continue;
                }
                let end = (raw_start as u64)
                    .checked_add(len)
                    .ok_or_else(|| anyhow!("Parquet column byte range overflow"))?;
                let range = (raw_start as u64)..end;
                if seen.insert(range.clone()) {
                    ranges.push(range);
                }
            }
        }

        let coalesced = coalesce_ranges(&ranges, prebuffer_config)?;
        let mut entries: Vec<PlannedEntry> = coalesced
            .into_iter()
            .map(|group| PlannedEntry {
                byte_range: group.byte_range,
                data: None,
            })
            .collect();

        if !prebuffer_config.lazy() && !entries.is_empty() {
            let fetch_ranges: Vec<Range<u64>> = entries
                .iter()
                .map(|entry| entry.byte_range.clone())
                .collect();
            let buffers = fallback.get_byte_ranges(fetch_ranges).await?;
            for (entry, bytes) in entries.iter_mut().zip(buffers) {
                entry.data = Some(bytes);
            }
        }

        Ok(Self { entries, fallback })
    }

    fn find_entry_index(&self, range: &Range<u64>) -> Option<usize> {
        let pos = self
            .entries
            .partition_point(|entry| entry.byte_range.start <= range.start);
        for idx in (0..pos).rev() {
            let entry = &self.entries[idx];
            if entry.byte_range.end >= range.end {
                return Some(idx);
            }
            if entry.byte_range.end <= range.start {
                break;
            }
        }
        None
    }

    fn slice_entry(&self, entry_idx: usize, range: &Range<u64>) -> Option<Bytes> {
        let entry = &self.entries[entry_idx];
        let bytes = entry.data.as_ref()?;
        let offset = (range.start - entry.byte_range.start) as usize;
        let end = (range.end - entry.byte_range.start) as usize;
        Some(bytes.slice(offset..end))
    }
}

impl<R: AsyncFileReader + Send> AsyncFileReader for PrebufferedReader<R> {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        if range.is_empty() {
            return futures::future::ready(Ok(Bytes::new())).boxed();
        }
        if let Some(entry_idx) = self.find_entry_index(&range) {
            if let Some(bytes) = self.slice_entry(entry_idx, &range) {
                return futures::future::ready(Ok(bytes)).boxed();
            }
            let span = self.entries[entry_idx].byte_range.clone();
            return async move {
                let bytes = self.fallback.get_bytes(span).await?;
                self.entries[entry_idx].data = Some(bytes);
                Ok(self
                    .slice_entry(entry_idx, &range)
                    .expect("planned entry populated immediately above"))
            }
            .boxed();
        }
        self.fallback.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        enum Target {
            Empty,
            Entry(usize),
            Fallback(usize),
        }

        let mut targets = Vec::with_capacity(ranges.len());
        let mut missing_entry_indices = Vec::new();
        let mut seen_missing_entries = HashSet::new();
        let mut fallback_ranges = Vec::new();

        for range in &ranges {
            if range.is_empty() {
                targets.push(Target::Empty);
            } else if let Some(entry_idx) = self.find_entry_index(range) {
                if self.entries[entry_idx].data.is_none() && seen_missing_entries.insert(entry_idx)
                {
                    missing_entry_indices.push(entry_idx);
                }
                targets.push(Target::Entry(entry_idx));
            } else {
                let fb_idx = fallback_ranges.len();
                fallback_ranges.push(range.clone());
                targets.push(Target::Fallback(fb_idx));
            }
        }

        let assemble = move |reader: &Self, fallback: &[Bytes], populated: &str| {
            targets
                .into_iter()
                .zip(&ranges)
                .map(|(target, range)| match target {
                    Target::Empty => Bytes::new(),
                    Target::Entry(idx) => reader.slice_entry(idx, range).expect(populated),
                    Target::Fallback(idx) => fallback[idx].clone(),
                })
                .collect()
        };
        if missing_entry_indices.is_empty() && fallback_ranges.is_empty() {
            return futures::future::ready(Ok(assemble(
                self,
                &[],
                "planned entry already populated",
            )))
            .boxed();
        }

        async move {
            let num_missing_entries = missing_entry_indices.len();
            let mut fetch_ranges = Vec::with_capacity(num_missing_entries + fallback_ranges.len());
            for &entry_idx in &missing_entry_indices {
                fetch_ranges.push(self.entries[entry_idx].byte_range.clone());
            }
            fetch_ranges.extend(fallback_ranges);

            let mut fetched = self.fallback.get_byte_ranges(fetch_ranges).await?;
            let fallback_buffers = fetched.split_off(num_missing_entries);
            for (entry_idx, bytes) in missing_entry_indices.into_iter().zip(fetched) {
                self.entries[entry_idx].data = Some(bytes);
            }

            Ok(assemble(
                self,
                &fallback_buffers,
                "planned entry populated immediately above",
            ))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        self.fallback.get_metadata(options)
    }
}

async fn read_row_groups_impl(
    io: FilesystemParquetReader,
    metadata: Arc<ArrowReaderMetadata>,
    rg_indices: Vec<i32>,
    root_col_indices: Vec<i32>,
) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    let projection = resolve_projection_by_root_indices(&metadata, &root_col_indices)?;
    if rg_indices.is_empty() {
        return Ok((projection.projected_schema, Vec::new()));
    }

    let num_rgs = metadata.metadata().num_row_groups();
    let mut validated_rgs = Vec::with_capacity(rg_indices.len());
    for raw_rg in rg_indices {
        let rg_idx = usize::try_from(raw_rg)
            .map_err(|_| anyhow!("negative Parquet row group index: {raw_rg}"))?;
        if rg_idx >= num_rgs {
            bail!("Row group index out of range: {rg_idx} >= {num_rgs}");
        }
        validated_rgs.push(rg_idx);
    }

    let prebuffer_config = io.prebuffer_config();
    let prebuffered = PrebufferedReader::prepare(
        io,
        prebuffer_config,
        metadata.metadata(),
        &validated_rgs,
        &projection.leaf_indices,
    )
    .await?;

    let stream =
        ParquetRecordBatchStreamBuilder::new_with_metadata(prebuffered, metadata.as_ref().clone())
            .with_batch_size(usize::MAX)
            .with_row_groups(validated_rgs)
            .with_projection(projection.mask)
            .build()?;

    let mut raw_batches: Vec<RecordBatch> = stream.try_collect().await?;
    if let Some(permutation) = projection.output_permutation.as_deref() {
        for batch in &mut raw_batches {
            *batch = reorder_batch(batch, &projection.projected_schema, permutation)?;
        }
    }

    Ok((projection.projected_schema, raw_batches))
}

// Take ownership of the key callback and validate limits before spawning or entering Tokio.
fn prepare_open_reader(
    fs: cxx::SharedPtr<FileSystemWrapper>,
    path: &str,
    config: ParquetReaderConfig,
) -> Result<impl Future<Output = Result<Box<RustParquetReader>>> + use<>> {
    let decryption_props = take_key_retriever(&config)?;
    let prebuffer_config = config.prebuffer_config()?;
    let path = path.to_owned();
    Ok(async move {
        let mut io = FilesystemParquetReader::open(
            &fs,
            &path,
            config.file_size,
            config.footer_size,
            prebuffer_config,
            config.disable_talon_before_open,
        )?;

        let mut options = ArrowReaderOptions::new();
        if let Some(props) = decryption_props {
            options = options.with_file_decryption_properties(props);
        }
        let metadata = ArrowReaderMetadata::load_async(&mut io, options).await?;
        Ok(Box::new(RustParquetReader {
            io,
            metadata: Arc::new(metadata),
        }))
    })
}

impl ParquetReaderConfig {
    fn prebuffer_config(&self) -> parquet::errors::Result<PrebufferConfig> {
        PrebufferConfig::new(
            self.hole_size_limit,
            self.range_size_limit,
            self.lazy_prebuffer,
        )
    }
}

pub struct RustParquetMetadata {
    metadata: Arc<ArrowReaderMetadata>,
}

impl RustParquetMetadata {
    pub fn cache_size(&self) -> usize {
        self.metadata.metadata().memory_size()
    }

    pub unsafe fn export_schema(&self, out_schema: *mut u8) -> Result<()> {
        if out_schema.is_null() {
            bail!("null ArrowSchema output pointer");
        }
        let ffi_schema = FFI_ArrowSchema::try_from(self.metadata.schema().as_ref())?;
        unsafe {
            ptr::write(out_schema.cast::<FFI_ArrowSchema>(), ffi_schema);
        }
        Ok(())
    }

    pub fn get_kv_metadata(&self, key: &str, out_value: &mut String) -> bool {
        let Some(kv_list) = self
            .metadata
            .metadata()
            .file_metadata()
            .key_value_metadata()
        else {
            return false;
        };
        for kv in kv_list {
            if kv.key == key
                && let Some(value) = &kv.value
            {
                *out_value = value.clone();
                return true;
            }
        }
        false
    }

    pub fn num_row_groups(&self) -> usize {
        self.metadata.metadata().num_row_groups()
    }

    pub fn num_leaf_columns(&self) -> usize {
        self.metadata.parquet_schema().num_columns()
    }

    pub fn row_group_stats(&self) -> Vec<ParquetRowGroupStat> {
        self.metadata
            .metadata()
            .row_groups()
            .iter()
            .map(|rg| ParquetRowGroupStat {
                num_rows: rg.num_rows(),
                total_byte_size: rg.total_byte_size(),
            })
            .collect()
    }

    fn row_group(&self, rg_idx: usize) -> Result<&RowGroupMetaData> {
        let groups = self.metadata.metadata().row_groups();
        groups.get(rg_idx).ok_or_else(|| {
            anyhow!(
                "Parquet row group index out of range: {rg_idx} >= {}",
                groups.len()
            )
        })
    }

    pub fn row_group_compressed_size(
        &self,
        rg_idx: usize,
        leaf_col_indices: &[i32],
    ) -> Result<u64> {
        let row_group = self.row_group(rg_idx)?;
        let num_cols = row_group.num_columns();
        let mut total: u64 = 0;
        for &raw_col in leaf_col_indices {
            let col_idx = usize::try_from(raw_col)
                .map_err(|_| anyhow!("Invalid Parquet projected column index: {raw_col}"))?;
            if col_idx >= num_cols {
                bail!("Parquet projected column index out of range: {col_idx} >= {num_cols}");
            }
            let size = row_group.column(col_idx).compressed_size();
            // A failed column-key lookup can leave a zero-length placeholder.
            // Cache loads visit all leaves here before publishing the footer.
            if size < 0 || (size == 0 && row_group.num_rows() > 0) {
                bail!(
                    "Invalid Parquet column chunk metadata [row_group={rg_idx}, column={col_idx}, num_rows={}, compressed_size={size}]",
                    row_group.num_rows()
                );
            }
            total = total
                .checked_add(size as u64)
                .ok_or_else(|| anyhow!("Invalid Parquet projected column byte size"))?;
        }
        Ok(total)
    }

    pub fn row_group_uncompressed_sizes(&self, rg_idx: usize) -> Result<Vec<i64>> {
        Ok(self
            .row_group(rg_idx)?
            .columns()
            .iter()
            .map(|col| col.uncompressed_size())
            .collect())
    }

    pub unsafe fn export_column_statistics(
        &self,
        field_indices: &[i32],
        leaf_col_indices: &[i32],
        out_array: *mut u8,
        out_schema: *mut u8,
    ) -> Result<()> {
        if out_array.is_null() || out_schema.is_null() {
            bail!("null Arrow C Data output pointer for Parquet column statistics");
        }
        if field_indices.len() != leaf_col_indices.len() {
            bail!(
                "mismatched field_indices ({}) and leaf_col_indices ({}) lengths",
                field_indices.len(),
                leaf_col_indices.len()
            );
        }

        let arrow_schema = self.metadata.schema();
        let parquet_schema = self.metadata.parquet_schema();
        let row_groups = self.metadata.metadata().row_groups();

        let mut schema_fields = Vec::with_capacity(field_indices.len());
        let mut columns = Vec::with_capacity(field_indices.len());

        for (&raw_field_idx, &raw_leaf_idx) in field_indices.iter().zip(leaf_col_indices.iter()) {
            let field_idx = usize::try_from(raw_field_idx)
                .map_err(|_| anyhow!("negative Arrow field index: {raw_field_idx}"))?;
            let leaf_idx = usize::try_from(raw_leaf_idx)
                .map_err(|_| anyhow!("negative Parquet leaf column index: {raw_leaf_idx}"))?;
            if field_idx >= arrow_schema.fields().len() {
                bail!(
                    "Arrow field index {field_idx} out of range (schema has {} fields)",
                    arrow_schema.fields().len()
                );
            }
            let arrow_field = arrow_schema.field(field_idx);
            let converter =
                StatisticsConverter::from_column_index(leaf_idx, arrow_field, parquet_schema)?
                    .with_missing_null_counts_as_zero(false);
            let mins = converter.row_group_mins(row_groups.iter())?;
            let maxes = converter.row_group_maxes(row_groups.iter())?;
            let null_counts: ArrayRef =
                Arc::new(converter.row_group_null_counts(row_groups.iter())?);

            let struct_fields = Fields::from(vec![
                Field::new("min", mins.data_type().clone(), true),
                Field::new("max", maxes.data_type().clone(), true),
                Field::new("null_count", DataType::UInt64, true),
            ]);
            let struct_array =
                StructArray::try_new(struct_fields.clone(), vec![mins, maxes, null_counts], None)?;
            schema_fields.push(Field::new(
                arrow_field.name(),
                DataType::Struct(struct_fields),
                false,
            ));
            columns.push(Arc::new(struct_array) as ArrayRef);
        }

        let options = RecordBatchOptions::new().with_row_count(Some(row_groups.len()));
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::new(schema_fields)),
            columns,
            &options,
        )?;
        let struct_batch = StructArray::from(batch);
        let (ffi_array, ffi_schema) = to_ffi(&struct_batch.to_data())?;
        unsafe {
            ptr::write(out_array.cast::<FFI_ArrowArray>(), ffi_array);
            ptr::write(out_schema.cast::<FFI_ArrowSchema>(), ffi_schema);
        }
        Ok(())
    }

    pub fn bloom_filter_location(
        &self,
        rg_idx: usize,
        leaf_col_idx: usize,
    ) -> Result<ParquetBloomFilterLocation> {
        let row_group = self.row_group(rg_idx)?;
        if leaf_col_idx >= row_group.num_columns() {
            bail!(
                "Parquet column index out of range: {leaf_col_idx} >= {}",
                row_group.num_columns()
            );
        }
        let col = row_group.column(leaf_col_idx);
        if col.crypto_metadata().is_some() {
            return Ok(ParquetBloomFilterLocation::default());
        }
        let Some(offset) = col.bloom_filter_offset() else {
            return Ok(ParquetBloomFilterLocation::default());
        };
        let (has_length, length) = match col.bloom_filter_length() {
            Some(len) => (true, i64::from(len)),
            None => (false, 0),
        };
        Ok(ParquetBloomFilterLocation {
            has_filter: true,
            offset,
            has_length,
            length,
        })
    }

    pub fn clone_metadata(&self) -> Box<RustParquetMetadata> {
        Box::new(RustParquetMetadata {
            metadata: self.metadata.clone(),
        })
    }
}

pub struct RustParquetReader {
    io: FilesystemParquetReader,
    metadata: Arc<ArrowReaderMetadata>,
}

impl RustParquetReader {
    pub fn metadata(&self) -> Box<RustParquetMetadata> {
        Box::new(RustParquetMetadata {
            metadata: self.metadata.clone(),
        })
    }

    pub unsafe fn read_row_groups(
        &self,
        rg_indices: &[i32],
        root_col_indices: &[i32],
        out_stream: *mut u8,
    ) -> Result<()> {
        let (schema, batches) = block_on_parquet(read_row_groups_impl(
            self.io.clone(),
            self.metadata.clone(),
            rg_indices.to_vec(),
            root_col_indices.to_vec(),
        ))?;
        catch_ffi_panic("Rust Parquet reader", || {
            export_batches_to_stream(schema, batches, out_stream)
        })
    }

    pub unsafe fn read_row_groups_async(
        &self,
        rg_indices: &[i32],
        root_col_indices: &[i32],
        out_stream: *mut u8,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let io = self.io.clone();
        let metadata = self.metadata.clone();
        let rg_indices = rg_indices.to_vec();
        let root_col_indices = root_col_indices.to_vec();
        let out_stream_addr = out_stream as usize;
        unsafe {
            spawn_parquet_async(
                async move {
                    let (schema, batches) =
                        read_row_groups_impl(io, metadata, rg_indices, root_col_indices).await?;
                    export_batches_to_stream(schema, batches, out_stream_addr as *mut u8)?;
                    Ok(0)
                },
                callback,
                context,
            )
        }
    }
}

pub fn open_parquet_reader(
    fs: cxx::SharedPtr<FileSystemWrapper>,
    path: &str,
    config: ParquetReaderConfig,
) -> Result<Box<RustParquetReader>> {
    block_on_parquet(prepare_open_reader(fs, path, config)?)
}

pub fn open_parquet_reader_with_metadata(
    fs: cxx::SharedPtr<FileSystemWrapper>,
    path: &str,
    config: ParquetReaderConfig,
    metadata: &RustParquetMetadata,
) -> Result<Box<RustParquetReader>> {
    // Drop any unused key-retriever callback safely if passed alongside cached metadata.
    let _decryption_props = take_key_retriever(&config)?;
    let prebuffer_config = config.prebuffer_config()?;
    // Cache hit / clone skips footer I/O: disable Talon immediately on open so data
    // reads bypass Talon according to `fs.talon.open_only`.
    let io = FilesystemParquetReader::open(
        &fs,
        path,
        config.file_size,
        config.footer_size,
        prebuffer_config,
        true,
    )?;
    Ok(Box::new(RustParquetReader {
        io,
        metadata: metadata.metadata.clone(),
    }))
}

pub unsafe fn open_parquet_reader_async(
    fs: cxx::SharedPtr<FileSystemWrapper>,
    path: &str,
    config: ParquetReaderConfig,
    callback: usize,
    context: usize,
) -> Result<()> {
    let open = prepare_open_reader(fs, path, config)?;
    unsafe {
        spawn_parquet_async(
            open.map_ok(|reader| Box::into_raw(reader) as u64),
            callback,
            context,
        )
    }
}

pub unsafe fn take_parquet_reader_handle(handle: u64) -> Box<RustParquetReader> {
    assert!(handle != 0, "null RustParquetReader handle");
    unsafe { Box::from_raw(handle as *mut RustParquetReader) }
}

struct RejectEncryptedKeyRetriever;

impl KeyRetriever for RejectEncryptedKeyRetriever {
    fn retrieve_key(&self, _key_metadata: &[u8]) -> parquet::errors::Result<Vec<u8>> {
        Err(parquet::errors::ParquetError::General(
            "Encrypted Parquet footer or column chunk is not supported in footer bundle".into(),
        ))
    }
}

pub fn parse_parquet_metadata_from_footer(
    footer_bytes: &[u8],
    file_size: u64,
) -> Result<Box<RustParquetMetadata>> {
    catch_ffi_panic("parse Rust Parquet footer metadata", || {
        if footer_bytes.len() < 8
            || !footer_bytes.ends_with(b"PAR1")
            || file_size > i64::MAX as u64
            || file_size < (footer_bytes.len() as u64).saturating_add(4)
        {
            bail!("Invalid plaintext Parquet footer trailer or file size");
        }
        let len_offset = footer_bytes.len() - 8;
        let declared_len = u32::from_le_bytes(
            footer_bytes[len_offset..len_offset + 4]
                .try_into()
                .expect("4-byte footer length slice"),
        ) as usize;
        if declared_len == 0 || declared_len != len_offset {
            bail!("Invalid Parquet metadata length");
        }

        // Reject any signed plaintext footer (encryption_algorithm set) or encrypted column chunk
        // by supplying a decryption policy whose key retriever always fails while allowing plaintext files.
        let decryption_props =
            FileDecryptionProperties::with_key_retriever(Arc::new(RejectEncryptedKeyRetriever))
                .build()?;
        let mut decoder = ParquetMetaDataPushDecoder::try_new(file_size)?
            .with_page_index_policy(PageIndexPolicy::Skip)
            .with_file_decryption_properties(Some(decryption_props));
        let footer_start = file_size - footer_bytes.len() as u64;
        decoder.push_ranges(
            vec![footer_start..file_size],
            vec![Bytes::copy_from_slice(footer_bytes)],
        )?;
        let parquet_metadata = match decoder.try_decode()? {
            DecodeResult::Data(metadata) => metadata,
            DecodeResult::NeedsData(_) | DecodeResult::Finished => {
                bail!("Incomplete Parquet footer metadata");
            }
        };
        for row_group in parquet_metadata.row_groups() {
            for column in row_group.columns() {
                if column.crypto_metadata().is_some() {
                    bail!("Encrypted Parquet column chunk");
                }
            }
        }
        let arrow_metadata =
            ArrowReaderMetadata::try_new(Arc::new(parquet_metadata), ArrowReaderOptions::new())?;
        Ok(Box::new(RustParquetMetadata {
            metadata: Arc::new(arrow_metadata),
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filesystem_opendal::tests::LocalOperatorFixture;
    use crate::key_retriever_ffi::KEY_NOT_FOUND;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use parquet_arrow_array::builder::{Int32Builder, ListBuilder, MapBuilder, StringBuilder};
    use parquet_arrow_array::ffi_stream::ArrowArrayStreamReader;
    use parquet_arrow_array::{ArrayRef, Int64Array, StringArray, StructArray};
    use parquet_arrow_schema::{DataType, Field, Fields, Schema};
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn config_with_key_retriever(drops: &AtomicUsize) -> ParquetReaderConfig {
        unsafe extern "C" fn retrieve(
            _: *mut c_void,
            _: *const u8,
            _: usize,
            _: *mut *mut u8,
            _: *mut usize,
            _: *mut *mut u8,
            _: *mut usize,
        ) -> i32 {
            KEY_NOT_FOUND
        }
        unsafe extern "C" fn free(_: *mut u8, _: usize) {}
        unsafe extern "C" fn record_drop(ctx: *mut c_void) {
            unsafe { &*ctx.cast::<AtomicUsize>() }.fetch_add(1, Ordering::Relaxed);
        }

        ParquetReaderConfig {
            hole_size_limit: 1,
            range_size_limit: 2,
            key_retriever_ctx: ptr::from_ref(drops) as usize,
            key_retrieve_fn: retrieve as *const () as usize,
            key_free_fn: free as *const () as usize,
            key_drop_ctx_fn: record_drop as *const () as usize,
            ..Default::default()
        }
    }

    #[test]
    fn key_retriever_drops_context_only_after_last_owner() {
        let drops = AtomicUsize::new(0);
        let config = config_with_key_retriever(&drops);
        // The counter outlives both owners. No callback allocates a buffer.
        let core = unsafe {
            FfiKeyRetrieverCore::take(
                config.key_retriever_ctx,
                config.key_retrieve_fn,
                config.key_free_fn,
                config.key_drop_ctx_fn,
            )
        }
        .unwrap()
        .unwrap();
        let first = Arc::new(core);
        let last = Arc::clone(&first);
        drop(first);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        last.retrieve_with(b"id", |result| {
            assert_eq!(result.unwrap_err().0, KEY_NOT_FOUND);
        });
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(last);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn invalid_prebuffer_config_drops_key_retriever_once() {
        let drops = AtomicUsize::new(0);
        let mut config = config_with_key_retriever(&drops);
        config.hole_size_limit = 0;
        let err = prepare_open_reader(cxx::SharedPtr::null(), "", config)
            .err()
            .expect("invalid prebuffer config");
        assert!(err.to_string().contains("hole size limit"), "{err}");
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn rejected_async_open_drops_key_retriever_once() {
        let drops = AtomicUsize::new(0);
        let config = config_with_key_retriever(&drops);
        // A null completion callback rejects submission before any filesystem I/O.
        let err = unsafe { open_parquet_reader_async(cxx::SharedPtr::null(), "", config, 0, 0) }
            .unwrap_err();
        assert!(err.to_string().contains("null async callback"), "{err}");
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    fn write_parquet_batch(batch: &RecordBatch, row_group_size: usize) -> Bytes {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(row_group_size))
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        Bytes::from(writer.into_inner().unwrap())
    }

    fn read_two_row_groups(
        reader: &RustParquetReader,
        projection: &[i32],
    ) -> Result<Vec<RecordBatch>> {
        let mut stream = FFI_ArrowArrayStream::empty();
        unsafe { reader.read_row_groups(&[0, 1], projection, ptr::from_mut(&mut stream).cast())? };
        Ok(ArrowArrayStreamReader::try_new(stream)?.collect::<Result<_, _>>()?)
    }

    fn int64_values(batches: &[RecordBatch], column: usize) -> Vec<i64> {
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(column)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    }

    fn make_nested_parquet_bytes() -> (RecordBatch, Bytes) {
        let user_fields = Fields::from(vec![
            Field::new("age", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]);
        let list_field = Arc::new(Field::new("item", DataType::Int32, true));
        let map_entries = Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("keys", DataType::Utf8, false),
                Field::new("values", DataType::Int32, true),
            ])),
            false,
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("user", DataType::Struct(user_fields.clone()), false),
            Field::new("tags", DataType::List(list_field.clone()), true),
            Field::new("attrs", DataType::Map(map_entries, false), true),
            Field::new("score", DataType::Int64, false),
        ]));

        let id = Arc::new(Int64Array::from(vec![10, 20])) as ArrayRef;
        let user = Arc::new(
            StructArray::try_new(
                user_fields,
                vec![
                    Arc::new(parquet_arrow_array::Int32Array::from(vec![30, 40])) as ArrayRef,
                    Arc::new(StringArray::from(vec![Some("alice"), None])) as ArrayRef,
                ],
                None,
            )
            .unwrap(),
        ) as ArrayRef;

        let mut list_b = ListBuilder::new(Int32Builder::new());
        list_b.values().append_value(1);
        list_b.values().append_value(2);
        list_b.append(true);
        list_b.append(false);
        let tags = Arc::new(list_b.finish()) as ArrayRef;

        let mut map_b = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        map_b.keys().append_value("k1");
        map_b.values().append_value(7);
        map_b.append(true).unwrap();
        map_b.keys().append_value("k2");
        map_b.values().append_null();
        map_b.append(true).unwrap();
        let attrs = Arc::new(map_b.finish()) as ArrayRef;

        let score = Arc::new(Int64Array::from(vec![100, 200])) as ArrayRef;
        let batch =
            RecordBatch::try_new(schema.clone(), vec![id, user, tags, attrs, score]).unwrap();

        let data = write_parquet_batch(&batch, 1);
        (batch, data)
    }

    #[test]
    fn projection_reorders_reverse_and_nested_columns() -> Result<()> {
        let (batch, data) = make_nested_parquet_bytes();
        let metadata = ArrowReaderMetadata::load(&data, ArrowReaderOptions::new())?;

        // Reverse projection across scalar + Map + List + Struct: [score(4), attrs(3), user(1), id(0)]
        let resolved = resolve_projection_by_root_indices(&metadata, &[4, 3, 1, 0])?;
        assert_eq!(
            resolved
                .projected_schema
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            vec!["score", "attrs", "user", "id"]
        );
        // Leaves: id(0), user.age(1), user.name(2), attrs.keys(4), attrs.values(5), score(6)
        assert_eq!(resolved.leaf_indices, vec![0, 1, 2, 4, 5, 6]);
        // File order among selected roots is [0(id), 1(user), 3(attrs), 4(score)] -> permutation [3, 2, 1, 0]
        assert_eq!(resolved.output_permutation, Some(vec![3, 2, 1, 0]));

        // Verify out-of-range / negative root indices fail cleanly.
        assert!(resolve_projection_by_root_indices(&metadata, &[-1]).is_err());
        assert!(resolve_projection_by_root_indices(&metadata, &[5]).is_err());

        // Verify reorder_batch produces exact expected column order and values.
        let file_ordered = batch.project(&[0, 1, 3, 4])?;
        let reordered = reorder_batch(
            &file_ordered,
            &resolved.projected_schema,
            resolved.output_permutation.as_deref().unwrap(),
        )?;
        assert_eq!(reordered.num_rows(), 2);
        assert_eq!(reordered.column(0).as_ref(), batch.column(4).as_ref());
        assert_eq!(reordered.column(1).as_ref(), batch.column(3).as_ref());
        assert_eq!(reordered.column(2).as_ref(), batch.column(1).as_ref());
        assert_eq!(reordered.column(3).as_ref(), batch.column(0).as_ref());
        Ok(())
    }

    #[test]
    fn filesystem_reader_reads_multi_rg_with_reverse_projection_and_metadata_reuse() -> Result<()> {
        let (expected_batch, data) = make_nested_parquet_bytes();
        let fixture = LocalOperatorFixture::new();
        std::fs::write(fixture.root.path().join("nested.parquet"), &data)?;

        let config = ParquetReaderConfig {
            file_size: data.len() as u64,
            hole_size_limit: 8 * 1024,
            range_size_limit: 32 * 1024 * 1024,
            ..Default::default()
        };
        let reader =
            open_parquet_reader(fixture.filesystem.clone(), "nested.parquet", config.clone())?;
        let meta = reader.metadata();
        assert_eq!(meta.num_row_groups(), 2);
        assert_eq!(meta.num_leaf_columns(), 7);
        assert!(meta.cache_size() > 0);

        // Reuse cached metadata on a second reader (zero footer I/O).
        let reader2 = open_parquet_reader_with_metadata(
            fixture.filesystem.clone(),
            "nested.parquet",
            config,
            &meta,
        )?;
        let batches = read_two_row_groups(&reader2, &[4, 1, 0])?;
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].num_rows(), 1);
        assert_eq!(batches[1].num_rows(), 1);
        assert_eq!(
            batches[0]
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            vec!["score", "user", "id"]
        );
        assert_eq!(
            int64_values(&batches, 0),
            int64_values(&[expected_batch], 4)
        );
        Ok(())
    }

    fn make_wide_non_adjacent_parquet_bytes(with_tail_pad: bool) -> (Bytes, Vec<i64>, Vec<i64>) {
        use parquet_arrow_array::FixedSizeBinaryArray;

        let mut fields = vec![
            Field::new("c0", DataType::Int64, false),
            Field::new("pad_mid", DataType::FixedSizeBinary(4096), false),
            Field::new("c2", DataType::Int64, false),
        ];
        let c0_vals: Vec<i64> = (0..16).collect();
        let c2_vals: Vec<i64> = (100..116).collect();
        // High-entropy pad bytes so each RG's pad column stays well above 8 KiB
        // even after compression, forcing separate coalesced ranges.
        let make_pad = |seed: u64| -> ArrayRef {
            let mut pad_raw = vec![0u8; 16 * 4096];
            let mut state = seed;
            for chunk in pad_raw.chunks_exact_mut(8) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            Arc::new(FixedSizeBinaryArray::try_from_iter(pad_raw.chunks_exact(4096)).unwrap())
                as ArrayRef
        };

        let mut columns = vec![
            Arc::new(Int64Array::from(c0_vals.clone())) as ArrayRef,
            make_pad(0x9e37_79b9_7f4a_7c15),
            Arc::new(Int64Array::from(c2_vals.clone())) as ArrayRef,
        ];
        if with_tail_pad {
            fields.push(Field::new(
                "pad_tail",
                DataType::FixedSizeBinary(4096),
                false,
            ));
            columns.push(make_pad(0xd1b5_4a32_d192_ed03));
        }

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();

        (write_parquet_batch(&batch, 8), c0_vals, c2_vals)
    }

    struct RecordingConcurrentReader {
        data: Bytes,
        batch_widths: Arc<Mutex<Vec<usize>>>,
        expected_parallelism: VecDeque<usize>,
    }

    impl AsyncFileReader for RecordingConcurrentReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            let bytes = self.data.slice(range.start as usize..range.end as usize);
            self.batch_widths.lock().unwrap().push(1);
            futures::future::ready(Ok(bytes)).boxed()
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            self.batch_widths.lock().unwrap().push(ranges.len());
            let expected = self
                .expected_parallelism
                .pop_front()
                .unwrap_or(ranges.len());
            let data = self.data.clone();
            async move {
                assert_eq!(
                    ranges.len(),
                    expected,
                    "unexpected concurrent batch width in get_byte_ranges"
                );
                let barrier = Arc::new(tokio::sync::Barrier::new(expected));
                let futs = ranges.into_iter().map(|r| {
                    let barrier = barrier.clone();
                    let data = data.clone();
                    async move {
                        tokio::time::timeout(std::time::Duration::from_secs(2), barrier.wait())
                            .await
                            .expect("coalesced spans must run concurrently");
                        Ok::<Bytes, parquet::errors::ParquetError>(
                            data.slice(r.start as usize..r.end as usize),
                        )
                    }
                });
                futures::future::try_join_all(futs).await
            }
            .boxed()
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            unreachable!("metadata already loaded")
        }
    }

    async fn check_prebuffer_reads(
        data: &Bytes,
        metadata: &ArrowReaderMetadata,
        leaves: &[usize],
        mask: ProjectionMask,
        lazy: bool,
        expected: &[usize],
    ) -> Result<Vec<RecordBatch>> {
        let widths = Arc::new(Mutex::new(Vec::new()));
        let reader = RecordingConcurrentReader {
            data: data.clone(),
            batch_widths: widths.clone(),
            expected_parallelism: expected.iter().copied().collect(),
        };
        let config = PrebufferConfig::new(8 * 1024, 32 * 1024 * 1024, lazy)?;
        let prebuffered =
            PrebufferedReader::prepare(reader, config, metadata.metadata(), &[0, 1], leaves)
                .await?;
        assert_eq!(
            widths.lock().unwrap().as_slice(),
            if lazy { &[][..] } else { expected }
        );
        let batches =
            ParquetRecordBatchStreamBuilder::new_with_metadata(prebuffered, metadata.clone())
                .with_batch_size(usize::MAX)
                .with_row_groups(vec![0, 1])
                .with_projection(mask)
                .build()?
                .try_collect()
                .await?;
        assert_eq!(widths.lock().unwrap().as_slice(), expected);
        Ok(batches)
    }

    #[tokio::test]
    async fn prebuffered_reader_lazy_defers_row_groups_and_fetches_within_rg_concurrently()
    -> Result<()> {
        // Case A: 4 columns [c0, pad_mid, c2, pad_tail], projecting [c0, c2].
        // Every projected chunk is separated by > 8 KiB, yielding 4 disjoint spans (2 per RG).
        let (data, expected_c0, expected_c2) = make_wide_non_adjacent_parquet_bytes(true);
        let metadata = ArrowReaderMetadata::load(&data, ArrowReaderOptions::new())?;
        assert_eq!(metadata.metadata().num_row_groups(), 2);

        let (c0_start, c0_len) = metadata.metadata().row_group(0).column(0).byte_range();
        let (c2_start, c2_len) = metadata.metadata().row_group(0).column(2).byte_range();
        let (rg1_c0_start, _) = metadata.metadata().row_group(1).column(0).byte_range();
        assert!(c2_start - (c0_start + c0_len) > 8 * 1024);
        assert!(rg1_c0_start - (c2_start + c2_len) > 8 * 1024);

        // Disjoint chunks: lazy reads two spans per group, eager reads all four up front.
        let leaves = [0, 2];
        let mask = ProjectionMask::roots(metadata.parquet_schema(), leaves);
        let decoded =
            check_prebuffer_reads(&data, &metadata, &leaves, mask.clone(), true, &[2, 2]).await?;
        let eager = check_prebuffer_reads(&data, &metadata, &leaves, mask, false, &[4]).await?;
        assert_eq!(decoded.len(), 2);
        assert_eq!(eager, decoded);
        assert_eq!(int64_values(&decoded, 0), expected_c0);
        assert_eq!(int64_values(&decoded, 1), expected_c2);

        // Without tail padding, the second group reuses the span crossing the boundary.
        let (boundary_data, _, _) = make_wide_non_adjacent_parquet_bytes(false);
        let boundary_meta = ArrowReaderMetadata::load(&boundary_data, ArrowReaderOptions::new())?;
        let mask = ProjectionMask::roots(boundary_meta.parquet_schema(), leaves);
        let boundary =
            check_prebuffer_reads(&boundary_data, &boundary_meta, &leaves, mask, true, &[2, 1])
                .await?;
        assert_eq!(boundary, decoded);

        // Selecting all contiguous columns needs a single cross-group span.
        let all = check_prebuffer_reads(
            &data,
            &metadata,
            &[0, 1, 2, 3],
            ProjectionMask::all(),
            true,
            &[1],
        )
        .await?;
        assert_eq!(all.len(), 2);
        Ok(())
    }

    #[test]
    fn prebuffered_reader_lazy_checkpoint_does_not_submit_rg1_before_rg0_release() -> Result<()> {
        use std::task::{Context, Poll};

        struct GatedRangeReader {
            data: Bytes,
            requested: Arc<Mutex<Vec<Range<u64>>>>,
            rg0_gate: Option<tokio::sync::oneshot::Receiver<()>>,
        }

        impl AsyncFileReader for GatedRangeReader {
            fn get_bytes(
                &mut self,
                range: Range<u64>,
            ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
                self.requested.lock().unwrap().push(range.clone());
                futures::future::ready(Ok(self
                    .data
                    .slice(range.start as usize..range.end as usize)))
                .boxed()
            }

            fn get_byte_ranges(
                &mut self,
                ranges: Vec<Range<u64>>,
            ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
                self.requested
                    .lock()
                    .unwrap()
                    .extend(ranges.iter().cloned());
                let gate = self.rg0_gate.take();
                let data = self.data.clone();
                async move {
                    if let Some(rx) = gate {
                        let _ = rx.await;
                    }
                    Ok(ranges
                        .into_iter()
                        .map(|r| data.slice(r.start as usize..r.end as usize))
                        .collect())
                }
                .boxed()
            }

            fn get_metadata<'a>(
                &'a mut self,
                _options: Option<&'a ArrowReaderOptions>,
            ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
                unreachable!("metadata already loaded")
            }
        }

        let (data, expected_c0, expected_c2) = make_wide_non_adjacent_parquet_bytes(true);
        let metadata = ArrowReaderMetadata::load(&data, ArrowReaderOptions::new())?;
        let (rg0_c0_start, rg0_c0_len) = metadata.metadata().row_group(0).column(0).byte_range();
        let (rg0_c2_start, rg0_c2_len) = metadata.metadata().row_group(0).column(2).byte_range();
        let (rg1_c0_start, _) = metadata.metadata().row_group(1).column(0).byte_range();
        let rg0_end = rg0_c2_start + rg0_c2_len;
        assert!(rg0_c0_start + rg0_c0_len < rg0_c2_start);
        assert!(rg0_end < rg1_c0_start);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let requested = Arc::new(Mutex::new(Vec::new()));
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let reader = GatedRangeReader {
            data: data.clone(),
            requested: requested.clone(),
            rg0_gate: Some(release_rx),
        };
        let leaves = [0, 2];
        let mask = ProjectionMask::roots(metadata.parquet_schema(), leaves);
        let config = PrebufferConfig::new(8 * 1024, 32 * 1024 * 1024, true)?;

        let batches = rt.block_on(async {
            let prebuffered =
                PrebufferedReader::prepare(reader, config, metadata.metadata(), &[0, 1], &leaves)
                    .await?;
            // Lazy prepare must issue zero reads up front.
            assert!(requested.lock().unwrap().is_empty());

            let stream =
                ParquetRecordBatchStreamBuilder::new_with_metadata(prebuffered, metadata.clone())
                    .with_batch_size(usize::MAX)
                    .with_row_groups(vec![0, 1])
                    .with_projection(mask)
                    .build()?;
            let mut collect_fut = Box::pin(stream.try_collect::<Vec<RecordBatch>>());

            // Poll once to drive the stream synchronously to its first Pending checkpoint.
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(matches!(collect_fut.as_mut().poll(&mut cx), Poll::Pending));

            // Only RG 0's two ranges should be requested before release.
            {
                let reqs = requested.lock().unwrap();
                assert_eq!(
                    reqs.len(),
                    2,
                    "expected only RG 0's two ranges before release"
                );
                assert!(
                    reqs.iter().all(|r| r.end <= rg0_end),
                    "RG 1 range was eagerly submitted before RG 0 release: {reqs:?}"
                );
            }

            release_tx.send(()).unwrap();
            let result = collect_fut.await?;
            assert_eq!(requested.lock().unwrap().len(), 4);
            Ok::<_, anyhow::Error>(result)
        })?;

        assert_eq!(batches.len(), 2);
        assert_eq!(int64_values(&batches, 0), expected_c0);
        assert_eq!(int64_values(&batches, 1), expected_c2);
        Ok(())
    }

    #[test]
    fn filesystem_reader_reads_non_adjacent_projection_with_lazy_and_eager() -> Result<()> {
        let (data, expected_c0, expected_c2) = make_wide_non_adjacent_parquet_bytes(true);
        let fixture = LocalOperatorFixture::new();
        std::fs::write(fixture.root.path().join("wide.parquet"), &data)?;

        for lazy_prebuffer in [true, false] {
            let config = ParquetReaderConfig {
                file_size: data.len() as u64,
                footer_size: 0,
                hole_size_limit: 8 * 1024,
                range_size_limit: 32 * 1024 * 1024,
                lazy_prebuffer,
                ..Default::default()
            };
            let reader = open_parquet_reader(fixture.filesystem.clone(), "wide.parquet", config)?;
            let batches = read_two_row_groups(&reader, &[2, 0])?;
            assert_eq!(int64_values(&batches, 0), expected_c2);
            assert_eq!(int64_values(&batches, 1), expected_c0);
        }
        Ok(())
    }

    #[test]
    fn parse_parquet_metadata_from_footer_plaintext_and_rejects_encrypted() -> Result<()> {
        use parquet::encryption::encrypt::FileEncryptionProperties;

        let (data, _, _) = make_wide_non_adjacent_parquet_bytes(false);
        let file_size = data.len() as u64;
        let len_offset = data.len() - 8;
        let declared_len =
            u32::from_le_bytes(data[len_offset..len_offset + 4].try_into().unwrap()) as usize;
        let footer = &data[data.len() - declared_len - 8..];

        let parsed = parse_parquet_metadata_from_footer(footer, file_size)?;
        assert_eq!(parsed.num_row_groups(), 2);
        assert_eq!(parsed.num_leaf_columns(), 4);

        // Reject invalid trailer, mismatched length, too-small file_size, and corrupt Thrift bytes.
        assert!(parse_parquet_metadata_from_footer(b"short", file_size).is_err());
        assert!(parse_parquet_metadata_from_footer(footer, footer.len() as u64 + 3).is_err());
        let mut bad_magic = footer.to_vec();
        *bad_magic.last_mut().unwrap() = b'E';
        assert!(parse_parquet_metadata_from_footer(&bad_magic, file_size).is_err());
        let mut corrupt_thrift = footer.to_vec();
        corrupt_thrift[0] ^= 0xFF;
        assert!(parse_parquet_metadata_from_footer(&corrupt_thrift, file_size).is_err());

        // Reject signed plaintext footer (with encrypted columns) and encrypted footer ("PARE").
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef],
        )?;
        let key = b"0123456789012345".to_vec();
        for plaintext_footer in [true, false] {
            let enc_props = FileEncryptionProperties::builder(key.clone())
                .with_plaintext_footer(plaintext_footer)
                .build()?;
            let writer_props = WriterProperties::builder()
                .with_file_encryption_properties(enc_props)
                .build();
            let mut enc_buf = Vec::new();
            let mut writer =
                ArrowWriter::try_new(&mut enc_buf, schema.clone(), Some(writer_props))?;
            writer.write(&batch)?;
            writer.close()?;
            let enc_len_off = enc_buf.len() - 8;
            let enc_len =
                u32::from_le_bytes(enc_buf[enc_len_off..enc_len_off + 4].try_into().unwrap())
                    as usize;
            let enc_footer = &enc_buf[enc_buf.len() - enc_len - 8..];
            assert!(
                parse_parquet_metadata_from_footer(enc_footer, enc_buf.len() as u64).is_err(),
                "expected error for encrypted file with plaintext_footer={plaintext_footer}"
            );
        }
        Ok(())
    }
}
