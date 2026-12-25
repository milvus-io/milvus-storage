// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

use std::borrow::Cow;
use std::collections::HashSet;
use std::ffi::{CString, c_char, c_void};
use std::future::Future;
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Result, anyhow, bail};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, TryFutureExt, TryStreamExt};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelectionPolicy,
};
use parquet::arrow::async_reader::{AsyncFileReader, ParquetRecordBatchStreamBuilder};
use parquet::encryption::decrypt::FileDecryptionProperties;
use parquet::file::metadata::{
    PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData,
};
use parquet_arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, to_ffi};
use parquet_arrow_array::ffi_stream::FFI_ArrowArrayStream;
use parquet_arrow_array::types::{
    ArrowDictionaryKeyType, BinaryViewType, ByteViewType, StringViewType,
};
use parquet_arrow_array::{
    Array, ArrayRef, DictionaryArray, GenericByteViewArray, RecordBatch, RecordBatchIterator,
    RecordBatchOptions, StructArray, downcast_dictionary_array, make_array,
};
use parquet_arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use parquet_arrow_data::ArrayData;
use parquet_arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};
use tokio::sync::watch;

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

fn export_batches_to_stream(schema: SchemaRef, batches: Vec<RecordBatch>, out_stream: *mut u8) {
    let iterator = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let stream = FFI_ArrowArrayStream::new(Box::new(iterator));
    unsafe {
        ptr::write(out_stream.cast::<FFI_ArrowArrayStream>(), stream);
    }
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

/// Plans coalesced column chunk or selected page ranges across the requested row groups.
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
    // Page pruning needs a complete OffsetIndex. Native writer defaults omit it, so RowSelection decodes from whole chunks.
    async fn prepare(
        mut fallback: R,
        prebuffer_config: PrebufferConfig,
        metadata: &ParquetMetaData,
        rg_indices: &[usize],
        leaf_indices: &[usize],
        selections: Option<&[RowSelection]>,
    ) -> Result<Self> {
        let mut seen = HashSet::new();
        let mut ranges = Vec::new();
        for (pos, &rg_idx) in rg_indices.iter().enumerate() {
            let pages = metadata
                .offset_index()
                .zip(selections)
                .and_then(|(index, selections)| {
                    let selection = &selections[pos];
                    (selection.skipped_row_count() != 0)
                        .then(|| index.get(rg_idx).map(|rg_index| (rg_index, selection)))
                        .flatten()
                });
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
                if let Some((index, selection)) = pages
                    && let Some(col_index) = index.get(col_idx)
                    && !col_index.page_locations.is_empty()
                {
                    let locations = &col_index.page_locations;
                    if let Some(first) = locations.first()
                        && first.offset > raw_start
                    {
                        ranges.push(raw_start as u64..first.offset as u64);
                    }
                    ranges.extend(selection.scan_ranges(locations));
                    continue;
                }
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

enum ReadRequest<'a> {
    RowGroups(&'a [i32]),
    Rows(&'a [i64]),
}

fn select_rows(
    metadata: &ParquetMetaData,
    mut rows: &[i64],
) -> Result<(Vec<usize>, Vec<RowSelection>)> {
    if rows.first().is_some_and(|&row| row < 0) {
        bail!("negative Parquet take row index");
    }
    if !rows.windows(2).all(|w| w[0] < w[1]) {
        bail!("Parquet take row indices must be strictly increasing");
    }
    let mut groups = Vec::new();
    let mut selections = Vec::new();
    let mut start = 0_i64;
    for (idx, group) in metadata.row_groups().iter().enumerate() {
        if rows.is_empty() {
            break;
        }
        let group_rows = usize::try_from(group.num_rows())
            .map_err(|_| anyhow!("invalid Parquet row count in row group {idx}"))?;
        let end = start
            .checked_add(group.num_rows())
            .ok_or_else(|| anyhow!("Parquet row group offset overflow"))?;
        let count = rows.partition_point(|&row| row < end);
        if count != 0 {
            let ranges = rows[..count]
                .chunk_by(|a, b| b.checked_sub(*a) == Some(1))
                .map(|run| (run[0] - start) as usize..(run[run.len() - 1] - start) as usize + 1);
            groups.push(idx);
            selections.push(RowSelection::from_consecutive_ranges(ranges, group_rows));
            rows = &rows[count..];
        }
        start = end;
    }
    if let Some(row) = rows.first() {
        bail!("Parquet take row index out of range: {row}");
    }
    Ok((groups, selections))
}

fn has_wide_fixed_width(mut dt: &DataType) -> bool {
    use DataType::*;
    let mut elements = 1_i64;
    while let FixedSizeList(field, len) = dt {
        elements = elements.saturating_mul(i64::from(*len)).max(1);
        dt = field.data_type();
    }
    let bytes = match dt {
        FixedSizeBinary(len) => i64::from(*len),
        Struct(fields) => return fields.iter().any(|f| has_wide_fixed_width(f.data_type())),
        List(f) | LargeList(f) | ListView(f) | LargeListView(f) | Map(f, _) => {
            return has_wide_fixed_width(f.data_type());
        }
        _ => dt.primitive_width().unwrap_or(0) as i64,
    };
    elements.saturating_mul(bytes) >= 256
}

fn oversized(buf: &Buffer) -> bool {
    buf.capacity() > buf.len().saturating_mul(2) && buf.capacity() > 4096
}

fn compact_byte_view<T: ByteViewType>(data: &ArrayData) -> Option<ArrayData> {
    let array = GenericByteViewArray::<T>::from(data.clone());
    let backing: usize = array
        .data_buffers()
        .iter()
        .map(|buf| buf.capacity().max(buf.len()))
        .sum();
    let used = array.total_buffer_bytes_used();
    let needs_gc = (used == 0 && !array.data_buffers().is_empty())
        || (backing > used.saturating_mul(2) && backing > 4096);
    needs_gc.then(|| array.gc().into_data())
}

fn compact_dictionary_typed<K: ArrowDictionaryKeyType>(
    dict: &DictionaryArray<K>,
) -> Result<Option<ArrayData>> {
    let values_len = dict.values().len();
    if values_len == 0 {
        return Ok(None);
    }
    let occupied = dict.occupancy().count_set_bits();
    if occupied == values_len {
        return Ok(None);
    }
    let values_bytes = dict.values().get_array_memory_size();
    let needs_gc =
        occupied == 0 || (values_len > occupied.saturating_mul(2) && values_bytes > 4096);
    if !needs_gc {
        return Ok(None);
    }
    Ok(Some(
        parquet_arrow_select::dictionary::garbage_collect_dictionary(dict)?.into_data(),
    ))
}

fn compact_dictionary(data: &ArrayData) -> Result<Option<ArrayData>> {
    let array = make_array(data.clone());
    let array = array.as_ref();
    downcast_dictionary_array!(
        array => compact_dictionary_typed(array),
        _ => Ok(None)
    )
}

fn compact_data(data: &ArrayData) -> Result<Option<ArrayData>> {
    let compacted = match data.data_type() {
        DataType::Utf8View => compact_byte_view::<StringViewType>(data),
        DataType::BinaryView => compact_byte_view::<BinaryViewType>(data),
        DataType::Dictionary(_, _) => compact_dictionary(data)?,
        _ => None,
    };
    let changed = compacted.is_some();
    let current = compacted.map_or(Cow::Borrowed(data), Cow::Owned);

    let mut children = None;
    for (i, child) in current.child_data().iter().enumerate() {
        if let Some(compact) = compact_data(child)? {
            children.get_or_insert_with(|| current.child_data().to_vec())[i] = compact;
        }
    }
    let nulls = current.nulls().filter(|n| oversized(n.buffer())).map(|n| {
        let bits = BooleanBuffer::new(Buffer::from(n.buffer().as_slice()), n.offset(), n.len());
        NullBuffer::new(bits)
    });
    if children.is_none() && nulls.is_none() && !current.buffers().iter().any(oversized) {
        return Ok(changed.then(|| current.into_owned()));
    }
    let buffers = current
        .buffers()
        .iter()
        .map(|buf| {
            if oversized(buf) {
                Buffer::from(buf.as_slice())
            } else {
                buf.clone()
            }
        })
        .collect();
    let mut builder = current.into_owned().into_builder().buffers(buffers);
    if let Some(children) = children {
        builder = builder.child_data(children);
    }
    if let Some(nulls) = nulls {
        builder = builder.nulls(Some(nulls));
    }
    Ok(Some(builder.build()?))
}

fn compact_take_batch(batch: &mut RecordBatch) -> Result<()> {
    let mut columns = None;
    for (i, column) in batch.columns().iter().enumerate() {
        if let Some(data) = compact_data(&column.to_data())? {
            columns.get_or_insert_with(|| batch.columns().to_vec())[i] = make_array(data);
        }
    }
    if let Some(columns) = columns {
        *batch = RecordBatch::try_new(batch.schema(), columns)?;
    }
    Ok(())
}

async fn read_batches(
    mut io: impl AsyncFileReader + Unpin + 'static,
    prebuffer_config: PrebufferConfig,
    cached: &RustParquetMetadata,
    groups: Vec<usize>,
    selections: Option<Vec<RowSelection>>,
    projection: ResolvedProjection,
) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    if groups.is_empty() {
        return Ok((projection.projected_schema, Vec::new()));
    }
    if selections
        .as_ref()
        .is_some_and(|sels| sels.iter().any(|s| s.skipped_row_count() != 0))
    {
        cached.load_offset_index(&mut io).await;
    }
    let metadata = cached.snapshot();
    let batch_size = match &selections {
        Some(sels) => sels
            .iter()
            .map(RowSelection::row_count)
            .max()
            .unwrap_or(1)
            .clamp(1, 8192),
        None => groups
            .iter()
            .map(|&rg| metadata.metadata().row_group(rg).num_rows().max(0) as usize)
            .max()
            .unwrap_or(1)
            .max(1),
    };
    let prebuffered = PrebufferedReader::prepare(
        io,
        prebuffer_config,
        metadata.metadata(),
        &groups,
        &projection.leaf_indices,
        selections.as_deref(),
    )
    .await?;

    let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(prebuffered, metadata)
        .with_batch_size(batch_size)
        .with_row_groups(groups)
        .with_projection(projection.mask);
    let expected_rows = selections
        .as_ref()
        .map(|sels| sels.iter().map(RowSelection::row_count).sum::<usize>());
    if let Some(selections) = selections {
        let policy = if projection
            .projected_schema
            .fields()
            .iter()
            .any(|f| has_wide_fixed_width(f.data_type()))
        {
            RowSelectionPolicy::Selectors
        } else {
            RowSelectionPolicy::Auto { threshold: 32 }
        };
        builder = builder
            .with_row_selection(selections.into_iter().collect())
            .with_row_selection_policy(policy);
    }
    let mut raw_batches: Vec<RecordBatch> = builder.build()?.try_collect().await?;
    if let Some(expected_rows) = expected_rows {
        let actual_rows: usize = raw_batches.iter().map(RecordBatch::num_rows).sum();
        if actual_rows != expected_rows {
            bail!("Parquet take decoded {actual_rows} rows, expected {expected_rows}");
        }
        for batch in &mut raw_batches {
            compact_take_batch(batch)?;
        }
    }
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
            metadata: RustParquetMetadata::new(metadata),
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

#[derive(Clone)]
pub struct RustParquetMetadata(Arc<MetadataState>);

struct MetadataState {
    metadata: RwLock<ArrowReaderMetadata>,
    offset_index: Mutex<OffsetIndexState>,
}

enum OffsetIndexState {
    Unloaded,
    Loading(watch::Receiver<()>),
    Loaded,
}

struct OffsetIndexLoad<'a> {
    state: &'a Mutex<OffsetIndexState>,
    loaded: bool,
    // Closing the channel wakes waiters after Drop publishes the outcome, including on cancellation.
    _done: watch::Sender<()>,
}

impl Drop for OffsetIndexLoad<'_> {
    fn drop(&mut self) {
        *self.state.lock().unwrap() = if self.loaded {
            OffsetIndexState::Loaded
        } else {
            OffsetIndexState::Unloaded
        };
    }
}

impl RustParquetMetadata {
    fn new(metadata: ArrowReaderMetadata) -> Self {
        Self(Arc::new(MetadataState {
            metadata: RwLock::new(metadata),
            offset_index: Mutex::new(OffsetIndexState::Unloaded),
        }))
    }

    fn snapshot(&self) -> ArrowReaderMetadata {
        self.0.metadata.read().unwrap().clone()
    }

    async fn load_offset_index(&self, io: &mut impl AsyncFileReader) {
        let attempt = {
            let mut state = self.0.offset_index.lock().unwrap();
            match &*state {
                OffsetIndexState::Loaded => return,
                OffsetIndexState::Loading(rx) => Err(rx.clone()),
                OffsetIndexState::Unloaded => {
                    let (done, rx) = watch::channel(());
                    *state = OffsetIndexState::Loading(rx);
                    Ok(OffsetIndexLoad {
                        state: &self.0.offset_index,
                        loaded: false,
                        _done: done,
                    })
                }
            }
        };
        match attempt {
            Ok(mut leader) => leader.loaded = self.try_load_offset_index(io).await.is_ok(),
            Err(mut waiter) => {
                let _ = waiter.changed().await;
            }
        }
    }

    async fn try_load_offset_index(&self, io: &mut impl AsyncFileReader) -> Result<()> {
        const MAX_OFFSET_INDEX_SPAN_BYTES: u64 = 64 * 1024 * 1024;
        let footer = self.0.metadata.read().unwrap().metadata().clone();
        let groups = footer.row_groups();
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        let mut has_columns = false;
        for col in groups.iter().flat_map(|rg| rg.columns()) {
            has_columns = true;
            let (Some(offset), Some(length)) =
                (col.offset_index_offset(), col.offset_index_length())
            else {
                return Ok(());
            };
            if offset < 0 || length < 0 {
                return Ok(());
            }
            let start = offset as u64;
            let Some(end) = start.checked_add(length as u64) else {
                return Ok(());
            };
            min_start = min_start.min(start);
            max_end = max_end.max(end);
        }
        if !has_columns || max_end.saturating_sub(min_start) > MAX_OFFSET_INDEX_SPAN_BYTES {
            return Ok(());
        }
        let mut reader = ParquetMetaDataReader::new_with_metadata(footer.as_ref().clone())
            .with_offset_index_policy(PageIndexPolicy::Optional);
        reader.load_page_index(io).await?;
        let indexed =
            ArrowReaderMetadata::try_new(Arc::new(reader.finish()?), ArrowReaderOptions::new())?;
        if indexed.metadata().offset_index().is_some() {
            *self.0.metadata.write().unwrap() = indexed;
        }
        Ok(())
    }

    // C++ FormatReaderMetadata::cache_size captures the footer estimate at open; this includes any index loaded since.
    pub fn cache_size(&self) -> usize {
        self.snapshot().metadata().memory_size()
    }

    pub unsafe fn export_schema(&self, out_schema: *mut u8) -> Result<()> {
        if out_schema.is_null() {
            bail!("null ArrowSchema output pointer");
        }
        let ffi_schema = FFI_ArrowSchema::try_from(self.snapshot().schema().as_ref())?;
        unsafe {
            ptr::write(out_schema.cast::<FFI_ArrowSchema>(), ffi_schema);
        }
        Ok(())
    }

    pub fn get_kv_metadata(&self, key: &str, out_value: &mut String) -> bool {
        let metadata = self.snapshot();
        let Some(kv_list) = metadata.metadata().file_metadata().key_value_metadata() else {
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
        self.snapshot().metadata().num_row_groups()
    }

    pub fn num_leaf_columns(&self) -> usize {
        self.snapshot().parquet_schema().num_columns()
    }

    pub fn row_group_stats(&self) -> Vec<ParquetRowGroupStat> {
        self.snapshot()
            .metadata()
            .row_groups()
            .iter()
            .map(|rg| ParquetRowGroupStat {
                num_rows: rg.num_rows(),
                total_byte_size: rg.total_byte_size(),
            })
            .collect()
    }

    fn row_group(metadata: &ArrowReaderMetadata, rg_idx: usize) -> Result<&RowGroupMetaData> {
        let groups = metadata.metadata().row_groups();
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
        let metadata = self.snapshot();
        let row_group = Self::row_group(&metadata, rg_idx)?;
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
        Ok(Self::row_group(&self.snapshot(), rg_idx)?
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

        let metadata = self.snapshot();
        let arrow_schema = metadata.schema();
        let parquet_schema = metadata.parquet_schema();
        let row_groups = metadata.metadata().row_groups();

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
        let metadata = self.snapshot();
        let row_group = Self::row_group(&metadata, rg_idx)?;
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
        Box::new(self.clone())
    }
}

#[derive(Clone)]
pub struct RustParquetReader {
    io: FilesystemParquetReader,
    metadata: RustParquetMetadata,
}

impl RustParquetReader {
    pub fn metadata(&self) -> Box<RustParquetMetadata> {
        self.metadata.clone_metadata()
    }

    fn prepare_read(
        &self,
        request: ReadRequest<'_>,
        columns: &[i32],
        out_stream: *mut u8,
    ) -> Result<impl Future<Output = Result<u64>> + use<>> {
        catch_ffi_panic("Rust Parquet reader", || {
            if out_stream.is_null() {
                bail!("null ArrowArrayStream output pointer");
            }
            let metadata = self.metadata.snapshot();
            let projection = resolve_projection_by_root_indices(&metadata, columns)?;
            let footer = metadata.metadata();
            let (groups, selections) = match request {
                ReadRequest::RowGroups(indices) => {
                    let num_rgs = footer.num_row_groups();
                    let groups = indices
                        .iter()
                        .map(|&raw_rg| {
                            let rg_idx = usize::try_from(raw_rg).map_err(|_| {
                                anyhow!("negative Parquet row group index: {raw_rg}")
                            })?;
                            if rg_idx >= num_rgs {
                                bail!("Row group index out of range: {rg_idx} >= {num_rgs}");
                            }
                            Ok(rg_idx)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    (groups, None)
                }
                ReadRequest::Rows(rows) => {
                    let (groups, selections) = select_rows(footer, rows)?;
                    (groups, Some(selections))
                }
            };
            let reader = self.clone();
            let stream_addr = out_stream as usize;
            Ok(async move {
                let config = reader.io.prebuffer_config();
                let (schema, batches) = read_batches(
                    reader.io,
                    config,
                    &reader.metadata,
                    groups,
                    selections,
                    projection,
                )
                .await?;
                export_batches_to_stream(schema, batches, stream_addr as *mut u8);
                Ok(0)
            })
        })
    }

    pub unsafe fn read_row_groups(
        &self,
        groups: &[i32],
        columns: &[i32],
        out_stream: *mut u8,
    ) -> Result<()> {
        block_on_parquet(self.prepare_read(
            ReadRequest::RowGroups(groups),
            columns,
            out_stream,
        )?)?;
        Ok(())
    }

    pub unsafe fn take_rows(
        &self,
        rows: &[i64],
        columns: &[i32],
        out_stream: *mut u8,
    ) -> Result<()> {
        block_on_parquet(self.prepare_read(ReadRequest::Rows(rows), columns, out_stream)?)?;
        Ok(())
    }

    pub unsafe fn read_row_groups_async(
        &self,
        groups: &[i32],
        columns: &[i32],
        out_stream: *mut u8,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let read = self.prepare_read(ReadRequest::RowGroups(groups), columns, out_stream)?;
        unsafe { spawn_parquet_async(read, callback, context) }
    }

    pub unsafe fn take_rows_async(
        &self,
        rows: &[i64],
        columns: &[i32],
        out_stream: *mut u8,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let read = self.prepare_read(ReadRequest::Rows(rows), columns, out_stream)?;
        unsafe { spawn_parquet_async(read, callback, context) }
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
        metadata: metadata.clone(),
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

    async fn take_from_io(
        io: impl AsyncFileReader + Unpin + 'static,
        cached: &RustParquetMetadata,
        rows: &[i64],
    ) -> Result<Vec<RecordBatch>> {
        let metadata = cached.snapshot();
        let projection = resolve_projection_by_root_indices(&metadata, &[0])?;
        let (groups, selections) = select_rows(metadata.metadata(), rows)?;
        let (_, batches) = read_batches(
            io,
            PrebufferConfig::new(1, 8192, false)?,
            cached,
            groups,
            Some(selections),
            projection,
        )
        .await?;
        Ok(batches)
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
        let mut stream = FFI_ArrowArrayStream::empty();
        unsafe { reader2.take_rows(&[1], &[3, 2, 1], ptr::from_mut(&mut stream).cast())? };
        let taken = ArrowArrayStreamReader::try_new(stream)?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(taken, [expected_batch.project(&[3, 2, 1])?.slice(1, 1)]);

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

    #[test]
    fn take_rows_rejects_invalid_ffi_arguments() -> Result<()> {
        let (_, data) = make_nested_parquet_bytes();
        let fixture = LocalOperatorFixture::new();
        std::fs::write(fixture.root.path().join("take.parquet"), &data)?;
        let config = ParquetReaderConfig {
            file_size: data.len() as u64,
            hole_size_limit: 1,
            range_size_limit: 8192,
            ..Default::default()
        };
        let reader = open_parquet_reader(fixture.filesystem.clone(), "take.parquet", config)?;
        let mut stream = FFI_ArrowArrayStream::empty();
        for (rows, reason) in [
            (&[-1][..], "negative"),
            (&[1, 0], "strictly increasing"),
            (&[0, 0], "strictly increasing"),
            (&[0, 2], "out of range"),
        ] {
            let err = unsafe { reader.take_rows(rows, &[0], ptr::from_mut(&mut stream).cast()) }
                .unwrap_err();
            assert!(err.to_string().contains(reason), "{err}");
        }
        assert!(unsafe { reader.take_rows(&[0], &[], ptr::null_mut()) }.is_err());
        Ok(())
    }

    #[test]
    fn wide_fixed_width_respects_nested_types_and_byte_threshold() {
        use DataType::*;
        let item = |dt| Arc::new(Field::new("item", dt, false));
        assert!(!has_wide_fixed_width(&Int64));
        assert!(!has_wide_fixed_width(&FixedSizeBinary(255)));
        assert!(has_wide_fixed_width(&FixedSizeBinary(3072)));
        assert!(!has_wide_fixed_width(&FixedSizeList(item(Float32), 63)));
        let vector = FixedSizeList(item(Float32), 64);
        assert!(has_wide_fixed_width(&List(item(Struct(
            vec![item(vector)].into()
        )))));
        assert!(has_wide_fixed_width(&FixedSizeList(
            item(FixedSizeBinary(128)),
            2
        )));
    }

    #[tokio::test]
    async fn sparse_take_bounds_fixed_size_binary_buffer_capacity() -> Result<()> {
        use parquet_arrow_array::FixedSizeBinaryArray;

        let vectors = FixedSizeBinaryArray::try_from_iter((0..1024).map(|row| [row as u8; 3072]))?;
        let batch = RecordBatch::try_from_iter([("vector", Arc::new(vectors) as ArrayRef)])?;
        let bytes = write_parquet_batch(&batch, 512);
        let metadata = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new())?;
        let projection = resolve_projection_by_root_indices(&metadata, &[0])?;
        let (groups, selections) = select_rows(metadata.metadata(), &[5, 9, 900])?;
        let (_, taken) = read_batches(
            std::io::Cursor::new(bytes),
            PrebufferConfig::new(1, 8192, false)?,
            &RustParquetMetadata::new(metadata),
            groups,
            Some(selections),
            projection,
        )
        .await?;
        assert_eq!(
            taken.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            [2, 1]
        );
        // The C Data Interface exposes buffer lengths. Check retained capacity before export.
        for batch in taken {
            let vectors = batch
                .column(0)
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap();
            let capacity = vectors.values().capacity();
            assert!(capacity <= 2 * 3072, "retained {capacity} bytes");
        }
        Ok(())
    }

    #[tokio::test]
    async fn mixed_density_take_compacts_singleton_vector_buffer() -> Result<()> {
        use parquet_arrow_array::FixedSizeBinaryArray;

        let vectors = FixedSizeBinaryArray::try_from_iter((0..256).map(|row| [row as u8; 3072]))?;
        let batch = RecordBatch::try_from_iter([("vector", Arc::new(vectors) as ArrayRef)])?;
        let bytes = write_parquet_batch(&batch, 128);
        let cached = RustParquetMetadata::new(ArrowReaderMetadata::load(
            &bytes,
            ArrowReaderOptions::new(),
        )?);
        let rows = (0..128).chain([255]).collect::<Vec<_>>();
        let taken = take_from_io(std::io::Cursor::new(bytes), &cached, &rows).await?;
        assert_eq!(taken, [batch.slice(0, 128), batch.slice(255, 1)]);
        let capacity = taken[1].column(0).to_data().buffers()[0].capacity();
        assert!(capacity <= 6144, "retained {capacity} bytes");
        Ok(())
    }

    #[test]
    fn compaction_preserves_nested_sliced_nulls_and_untouched_columns() -> Result<()> {
        let mut bitmap = Vec::with_capacity(8192);
        bitmap.push(0b0001_0100u8);
        let child = ArrayData::builder(DataType::UInt8)
            .len(3)
            .offset(1)
            .add_buffer(Buffer::from(&[0, 10, 20, 30][..]))
            .nulls(Some(NullBuffer::new(BooleanBuffer::new(
                Buffer::from_vec(bitmap),
                2,
                3,
            ))))
            .build()?;
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("child", DataType::UInt8, true)),
            make_array(child),
        )]);
        let ids = Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef;
        let original = RecordBatch::try_from_iter([
            ("nested", Arc::new(nested) as ArrayRef),
            ("id", ids.clone()),
        ])?;
        let mut compact = original.clone();
        compact_take_batch(&mut compact)?;
        assert_eq!(compact, original);
        assert!(Arc::ptr_eq(compact.column(1), &ids));
        let data = compact.column(0).to_data();
        let nulls = data.child_data()[0].nulls().unwrap();
        assert_eq!(nulls.offset(), 2);
        assert!(nulls.buffer().capacity() <= 4096);
        Ok(())
    }

    #[tokio::test]
    async fn sparse_take_compacts_byte_views_and_dictionaries() -> Result<()> {
        use parquet::basic::Compression;
        use parquet_arrow_array::types::Int32Type;
        use parquet_arrow_array::{BinaryArray, BinaryViewArray, Int32Array, StringViewArray};

        const ROWS: usize = 3000;
        const PAYLOAD_LEN: usize = 256;
        let strings: Vec<String> = (0..ROWS)
            .map(|i| format!("v{i:06}_{}", "x".repeat(PAYLOAD_LEN - 8)))
            .collect();
        let str_refs: Vec<&str> = strings.iter().map(String::as_str).collect();
        let bin_refs: Vec<&[u8]> = strings.iter().map(String::as_bytes).collect();
        let view_bytes =
            |bufs: &[Buffer]| -> usize { bufs.iter().map(|b| b.capacity().max(b.len())).sum() };

        let str_view = Arc::new(StringViewArray::from(str_refs.clone())) as ArrayRef;
        let keys = Int32Array::from_iter_values(0..ROWS as i32);
        let null_keys = Int32Array::from_iter((0..ROWS as i32).map(|i| (i != 17).then_some(i)));
        let batch = RecordBatch::try_from_iter([
            ("str_view", str_view.clone()),
            (
                "bin_view",
                Arc::new(BinaryViewArray::from(bin_refs.clone())) as ArrayRef,
            ),
            (
                "dict_str",
                Arc::new(DictionaryArray::<Int32Type>::try_new(
                    keys.clone(),
                    Arc::new(StringArray::from(str_refs.clone())),
                )?) as ArrayRef,
            ),
            (
                "dict_bin",
                Arc::new(DictionaryArray::<Int32Type>::try_new(
                    keys,
                    Arc::new(BinaryArray::from(bin_refs)),
                )?) as ArrayRef,
            ),
            (
                "nullable_view",
                Arc::new(StringViewArray::from_iter(
                    str_refs
                        .iter()
                        .enumerate()
                        .map(|(i, &s)| (i != 17).then_some(s)),
                )) as ArrayRef,
            ),
            (
                "nullable_dict",
                Arc::new(DictionaryArray::<Int32Type>::try_new(
                    null_keys,
                    Arc::new(StringArray::from(str_refs)),
                )?) as ArrayRef,
            ),
        ])?;

        let props = WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_max_row_group_row_count(Some(ROWS))
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props))?;
        writer.write(&batch)?;
        let bytes = Bytes::from(writer.into_inner()?);

        let cached = RustParquetMetadata::new(ArrowReaderMetadata::load(
            &bytes,
            ArrowReaderOptions::new(),
        )?);
        let metadata = cached.snapshot();
        let projection = resolve_projection_by_root_indices(&metadata, &[0, 1, 2, 3, 4, 5])?;
        let (groups, selections) = select_rows(metadata.metadata(), &[17])?;
        let (_, taken) = read_batches(
            std::io::Cursor::new(bytes),
            PrebufferConfig::new(8 * 1024, 32 * 1024 * 1024, true)?,
            &cached,
            groups,
            Some(selections),
            projection,
        )
        .await?;
        assert_eq!(taken.len(), 1);
        let out = &taken[0];
        assert_eq!(out.schema(), batch.schema());
        assert_eq!(out.num_rows(), 1);

        let sv = out
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(sv.value(0), strings[17]);
        assert_eq!(view_bytes(sv.data_buffers()), PAYLOAD_LEN);

        let bv = out
            .column(1)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        assert_eq!(bv.value(0), strings[17].as_bytes());
        assert_eq!(view_bytes(bv.data_buffers()), PAYLOAD_LEN);

        let ds = out
            .column(2)
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap();
        assert_eq!((ds.values().len(), ds.key(0)), (1, Some(0)));
        let ds_vals = ds.values().as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(ds_vals.value(0), strings[17]);
        assert!(ds_vals.value_data().len() <= PAYLOAD_LEN);

        let db = out
            .column(3)
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap();
        assert_eq!((db.values().len(), db.key(0)), (1, Some(0)));
        let db_vals = db.values().as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(db_vals.value(0), strings[17].as_bytes());
        assert!(db_vals.value_data().len() <= PAYLOAD_LEN);

        let nv = out
            .column(4)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert!(nv.is_null(0) && nv.data_buffers().is_empty());

        let nd = out
            .column(5)
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap();
        assert!(nd.is_null(0) && nd.values().is_empty());

        // Recursive compaction of Dictionary<Int32, Utf8View> in-memory.
        let dict_view = Arc::new(DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![17]),
            str_view,
        )?) as ArrayRef;
        let mut dict_view_batch = RecordBatch::try_from_iter([("dict_view", dict_view)])?;
        compact_take_batch(&mut dict_view_batch)?;
        let dv = dict_view_batch
            .column(0)
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .unwrap();
        let dv_vals = dv
            .values()
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(
            (dv.values().len(), dv.key(0), dv_vals.value(0)),
            (1, Some(0), strings[17].as_str())
        );
        assert_eq!(view_bytes(dv_vals.data_buffers()), PAYLOAD_LEN);
        Ok(())
    }

    #[tokio::test]
    async fn full_group_take_rejects_short_data_pages() -> Result<()> {
        use parquet::file::metadata::ParquetMetaDataWriter;
        use parquet::file::properties::EnabledStatistics;

        let ids = Arc::new(Int64Array::from(vec![10, 20])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)])?;
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true)
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props))?;
        writer.write(&batch)?;
        let bytes = Bytes::from(writer.into_inner()?);
        let metadata = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new())?;
        let mut footer = metadata.metadata().as_ref().clone().into_builder();
        let group = footer
            .take_row_groups()
            .pop()
            .unwrap()
            .into_builder()
            .set_num_rows(3)
            .build()?;
        let mut bytes = bytes.to_vec();
        ParquetMetaDataWriter::new(&mut bytes, &footer.add_row_group(group).build()).finish()?;
        let bytes = Bytes::from(bytes);
        let cached = RustParquetMetadata::new(ArrowReaderMetadata::load(
            &bytes,
            ArrowReaderOptions::new(),
        )?);
        let err = take_from_io(std::io::Cursor::new(bytes), &cached, &[0, 1, 2])
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "Parquet take decoded 2 rows, expected 3");
        Ok(())
    }

    #[tokio::test]
    async fn encrypted_take_loads_page_indexes_with_original_row_group_ordinals() -> Result<()> {
        use parquet::encryption::encrypt::FileEncryptionProperties;
        use parquet_arrow_array::{FixedSizeListArray, types::Int32Type};

        let key = vec![42; 32];
        let props = WriterProperties::builder()
            .with_file_encryption_properties(
                FileEncryptionProperties::builder(key.clone()).build()?,
            )
            .set_max_row_group_row_count(Some(16))
            .set_data_page_row_count_limit(4)
            .set_write_batch_size(4)
            .build();
        let vectors = FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>(
            (0..64).map(|row| Some((0..32).map(move |i| Some(row * 32 + i)))),
            32,
        );
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int64Array::from_iter_values(0..64)) as ArrayRef,
            ),
            ("vector", Arc::new(vectors) as ArrayRef),
        ])?;
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props))?;
        writer.write(&batch)?;
        let bytes = Bytes::from(writer.into_inner()?);
        let options = ArrowReaderOptions::new()
            .with_file_decryption_properties(FileDecryptionProperties::builder(key).build()?);
        let metadata = ArrowReaderMetadata::load(&bytes, options)?;
        assert!(metadata.metadata().offset_index().is_none());
        let (groups, selections) = select_rows(metadata.metadata(), &[23, 57])?;
        let projection = resolve_projection_by_root_indices(&metadata, &[1, 0])?;
        let old_footer = Arc::downgrade(metadata.metadata());
        let cached = RustParquetMetadata::new(metadata);
        let mut unavailable = std::io::Cursor::new(Bytes::new());
        cached.load_offset_index(&mut unavailable).await;
        assert!(cached.snapshot().metadata().offset_index().is_none());

        let (_, taken) = read_batches(
            std::io::Cursor::new(bytes),
            PrebufferConfig::new(1, 8192, true)?,
            &cached,
            groups,
            Some(selections),
            projection,
        )
        .await?;
        let projected = batch.project(&[1, 0])?;
        assert_eq!(taken, [projected.slice(23, 1), projected.slice(57, 1)]);
        assert!(old_footer.upgrade().is_none());
        let snapshot = cached.snapshot();
        let indexed = snapshot.metadata();
        assert_eq!(cached.cache_size(), indexed.memory_size());
        let offsets = indexed.offset_index().unwrap();
        for rg in [1, 3] {
            assert!(
                indexed
                    .row_group(rg)
                    .column(0)
                    .dictionary_page_offset()
                    .is_some()
            );
            assert!(offsets[rg][0].page_locations.len() > 1);
        }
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

    #[derive(Clone)]
    struct IndexReadProbe {
        data: Bytes,
        index_offset: u64,
        attempts: Arc<AtomicUsize>,
        fail_index: bool,
    }

    impl AsyncFileReader for IndexReadProbe {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            async move {
                if range.contains(&self.index_offset) {
                    self.attempts.fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                    if self.fail_index {
                        return Err(parquet::errors::ParquetError::General(
                            "index unavailable".into(),
                        ));
                    }
                }
                Ok(self.data.slice(range.start as usize..range.end as usize))
            }
            .boxed()
        }

        fn get_metadata<'a>(
            &'a mut self,
            _: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            unreachable!("metadata already loaded")
        }
    }

    fn indexed_take_fixture() -> Result<(IndexReadProbe, RustParquetMetadata)> {
        let (data, _, _) = make_wide_non_adjacent_parquet_bytes(false);
        let metadata = ArrowReaderMetadata::load(&data, ArrowReaderOptions::new())?;
        let index_offset = metadata
            .metadata()
            .row_group(0)
            .column(0)
            .offset_index_offset()
            .unwrap() as u64;
        Ok((
            IndexReadProbe {
                data,
                index_offset,
                attempts: Arc::default(),
                fail_index: true,
            },
            RustParquetMetadata::new(metadata),
        ))
    }

    #[tokio::test]
    async fn complete_group_take_skips_offset_index() -> Result<()> {
        let (io, cached) = indexed_take_fixture()?;
        let rows: Vec<_> = (8..16).collect();
        let taken = take_from_io(io.clone(), &cached, &rows).await?;
        assert_eq!(int64_values(&taken, 0), rows);
        assert_eq!(io.attempts.load(Ordering::Relaxed), 0);
        assert!(cached.snapshot().metadata().offset_index().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn overlapping_sparse_takes_share_failed_index_read_and_later_take_retries() -> Result<()>
    {
        let (mut io, cached) = indexed_take_fixture()?;
        let mut leader = Box::pin(take_from_io(io.clone(), &cached, &[1]));
        let mut waiter = Box::pin(take_from_io(io.clone(), &cached, &[9]));
        assert!(futures::poll!(&mut leader).is_pending());
        assert!(futures::poll!(&mut waiter).is_pending());
        let (first, second) = futures::try_join!(leader, waiter)?;
        assert_eq!(int64_values(&first, 0), [1]);
        assert_eq!(int64_values(&second, 0), [9]);
        assert_eq!(io.attempts.load(Ordering::Relaxed), 1);
        assert!(cached.snapshot().metadata().offset_index().is_none());

        io.fail_index = false;
        let taken = take_from_io(io.clone(), &cached, &[2]).await?;
        assert_eq!(int64_values(&taken, 0), [2]);
        assert_eq!(io.attempts.load(Ordering::Relaxed), 2);
        assert!(cached.snapshot().metadata().offset_index().is_some());
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_index_load_releases_waiters_and_allows_retry() -> Result<()> {
        let (mut io, cached) = indexed_take_fixture()?;
        let mut leader = Box::pin(take_from_io(io.clone(), &cached, &[1]));
        let mut waiter = Box::pin(take_from_io(io.clone(), &cached, &[2]));
        assert!(futures::poll!(&mut leader).is_pending());
        assert!(futures::poll!(&mut waiter).is_pending());
        drop(leader);
        let taken = tokio::time::timeout(std::time::Duration::from_secs(2), waiter).await??;
        assert_eq!(int64_values(&taken, 0), [2]);
        assert_eq!(io.attempts.load(Ordering::Relaxed), 1);
        io.fail_index = false;
        take_from_io(io.clone(), &cached, &[3]).await?;
        assert_eq!(io.attempts.load(Ordering::Relaxed), 2);
        assert!(cached.snapshot().metadata().offset_index().is_some());
        Ok(())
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

    #[tokio::test]
    async fn partial_offset_index_take_only_reads_the_column_chunk() -> Result<()> {
        use parquet::file::metadata::ParquetMetaDataWriter;

        let (data, ids, _) = make_wide_non_adjacent_parquet_bytes(false);
        let metadata = ArrowReaderMetadata::load(&data, ArrowReaderOptions::new())?;
        let mut footer = metadata.metadata().as_ref().clone().into_builder();
        let mut groups = footer.take_row_groups();
        let mut rg = groups[1].clone().into_builder();
        let mut cols = rg.take_columns();
        cols[0] = cols[0]
            .clone()
            .into_builder()
            .set_offset_index_length(None)
            .build()?;
        groups[1] = rg.set_column_metadata(cols).build()?;
        let mut bytes = data.to_vec();
        ParquetMetaDataWriter::new(&mut bytes, &footer.set_row_groups(groups).build()).finish()?;

        let data = Bytes::from(bytes);
        let metadata = ArrowReaderMetadata::load(&data, ArrowReaderOptions::new())?;
        assert!(
            metadata
                .metadata()
                .row_group(0)
                .column(0)
                .offset_index_offset()
                .is_some()
        );
        assert!(
            metadata
                .metadata()
                .row_group(1)
                .column(0)
                .offset_index_length()
                .is_none()
        );
        let projection = resolve_projection_by_root_indices(&metadata, &[0])?;
        let (groups, selections) = select_rows(metadata.metadata(), &[2, 6])?;
        let reads = Arc::new(Mutex::new(Vec::new()));
        let io = RecordingConcurrentReader {
            data,
            batch_widths: reads.clone(),
            expected_parallelism: VecDeque::new(),
        };
        let cached = RustParquetMetadata::new(metadata);
        let (_, taken) = read_batches(
            io,
            PrebufferConfig::new(1, 8192, false)?,
            &cached,
            groups,
            Some(selections),
            projection,
        )
        .await?;
        assert_eq!(int64_values(&taken, 0), [ids[2], ids[6]]);
        assert_eq!(*reads.lock().unwrap(), [1]);
        assert!(cached.snapshot().metadata().offset_index().is_none());
        Ok(())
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
            PrebufferedReader::prepare(reader, config, metadata.metadata(), &[0, 1], leaves, None)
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
            let prebuffered = PrebufferedReader::prepare(
                reader,
                config,
                metadata.metadata(),
                &[0, 1],
                &leaves,
                None,
            )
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
}
