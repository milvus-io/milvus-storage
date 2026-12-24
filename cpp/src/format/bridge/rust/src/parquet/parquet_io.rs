// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

use std::ffi::c_void;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::FutureExt;
use futures::future::{BoxFuture, try_join_all};
use object_store::path::Path;
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::{AsyncFileReader, MetadataFetch};
use parquet::errors::{ParquetError, Result};
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use tokio::sync::oneshot;

use crate::TOKIO_RT;
use crate::filesystem_c::*;
use crate::filesystem_object_store::read_object_store_blocking;
use crate::lance_ffi::FileSystemWrapper;
use crate::parquet_encryption::build_reader_decryption_properties;

const DEFAULT_FOOTER_PREFETCH_SIZE: u64 = 64 * 1024;
const PARQUET_TRAILER_SIZE: u64 = 8;

fn to_parquet_error(err: impl std::error::Error + Send + Sync + 'static) -> ParquetError {
    ParquetError::External(Box::new(err))
}

pub(crate) fn panic_payload_message(
    context: &str,
    payload: Box<dyn std::any::Any + Send>,
) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        format!("{context} panicked: {msg}")
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        format!("{context} panicked: {msg}")
    } else {
        format!("{context} panicked")
    }
}

pub(crate) fn catch_ffi_panic<T>(
    context: &str,
    f: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => anyhow::bail!("{}", panic_payload_message(context, payload)),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PrebufferConfig {
    hole_size_limit: u64,
    range_size_limit: u64,
    lazy: bool,
}

impl PrebufferConfig {
    pub(crate) fn new(hole_size_limit: u64, range_size_limit: u64, lazy: bool) -> Result<Self> {
        if hole_size_limit == 0 {
            return Err(ParquetError::General(
                "hole size limit must be positive".into(),
            ));
        }
        if range_size_limit <= hole_size_limit {
            return Err(ParquetError::General(
                "range size limit must exceed hole size limit".into(),
            ));
        }
        Ok(Self {
            hole_size_limit,
            range_size_limit,
            lazy,
        })
    }

    pub(crate) fn lazy(self) -> bool {
        self.lazy
    }
}

/// A merged I/O span covering one or more original range requests.
pub(crate) struct CoalescedRange {
    pub(crate) byte_range: Range<u64>,
    /// Indices into the caller's original `ranges` slice that fall within `byte_range`.
    request_indices: Vec<usize>,
}

fn validate_range(range: &Range<u64>) -> Result<()> {
    if range.start > range.end || range.end > i64::MAX as u64 {
        return Err(ParquetError::General(
            "invalid Arrow file byte range".into(),
        ));
    }
    Ok(())
}

/// Sorts requested byte ranges and merges neighbors whose gap is at most
/// `hole_size_limit` and whose combined span stays within `range_size_limit`.
pub(crate) fn coalesce_ranges(
    ranges: &[Range<u64>],
    config: PrebufferConfig,
) -> Result<Vec<CoalescedRange>> {
    let mut sorted_indices: Vec<usize> = (0..ranges.len()).collect();
    sorted_indices.sort_unstable_by_key(|&idx| ranges[idx].start);

    let mut coalesced: Vec<CoalescedRange> = Vec::new();
    for request_idx in sorted_indices {
        let range = &ranges[request_idx];
        validate_range(range)?;
        if range.is_empty() {
            continue;
        }
        if let Some(last) = coalesced.last_mut() {
            let merged_end = last.byte_range.end.max(range.end);
            let gap = range.start.saturating_sub(last.byte_range.end);
            if gap <= config.hole_size_limit
                && merged_end - last.byte_range.start <= config.range_size_limit
            {
                last.byte_range.end = merged_end;
                last.request_indices.push(request_idx);
                continue;
            }
        }
        coalesced.push(CoalescedRange {
            byte_range: range.clone(),
            request_indices: vec![request_idx],
        });
    }
    Ok(coalesced)
}

/// Reads the Parquet footer (metadata + 8-byte trailer) in 1 GET I/O when
/// `footer_size_hint` (or the default 64 KiB suffix window) covers it, falling
/// back to a second GET for only the missing prefix bytes otherwise.
async fn read_footer_bytes(
    fetch: &mut impl MetadataFetch,
    file_size: u64,
    footer_size_hint: u64,
) -> Result<Bytes> {
    if !(PARQUET_TRAILER_SIZE..=i64::MAX as u64).contains(&file_size) {
        return Err(ParquetError::General("invalid Parquet file size".into()));
    }
    let initial_read_len = if (PARQUET_TRAILER_SIZE..=file_size).contains(&footer_size_hint) {
        footer_size_hint
    } else {
        file_size.min(DEFAULT_FOOTER_PREFETCH_SIZE)
    };
    let suffix_start = file_size - initial_read_len;
    let suffix = fetch.fetch(suffix_start..file_size).await?;
    if suffix.len() as u64 != initial_read_len {
        return Err(ParquetError::EOF("short Parquet footer read".into()));
    }

    let trailer = &suffix[suffix.len() - PARQUET_TRAILER_SIZE as usize..];
    if !matches!(&trailer[4..], b"PAR1" | b"PARE") {
        return Err(ParquetError::General("invalid Parquet footer magic".into()));
    }
    let footer_total_len =
        u64::from(u32::from_le_bytes(trailer[..4].try_into().unwrap())) + PARQUET_TRAILER_SIZE;
    let footer_start = file_size
        .checked_sub(footer_total_len)
        .ok_or_else(|| ParquetError::EOF("footer length exceeds file size".into()))?;

    // Fast path: the single suffix read already contains the entire footer.
    if footer_start >= suffix_start {
        return Ok(suffix.slice((footer_start - suffix_start) as usize..));
    }

    // Slow path: fetch only the missing front portion and stitch it with `suffix`.
    let missing_prefix = fetch.fetch(footer_start..suffix_start).await?;
    if missing_prefix.len() as u64 != suffix_start - footer_start {
        return Err(ParquetError::EOF("short Parquet footer prefix".into()));
    }
    let mut combined =
        BytesMut::with_capacity(usize::try_from(footer_total_len).map_err(to_parquet_error)?);
    combined.extend_from_slice(&missing_prefix);
    combined.extend_from_slice(&suffix);
    Ok(combined.freeze())
}

/// Wraps `ReaderHandle` so its final `Drop` (`Close()`) never blocks a Tokio
/// async worker thread, regardless of which owner releases the last `Arc`.
struct ParquetReaderHandle(Option<ReaderHandle>);

impl ParquetReaderHandle {
    fn new(handle: ReaderHandle) -> Self {
        Self(Some(handle))
    }

    fn as_reader(&self) -> &ReaderHandle {
        self.0.as_ref().expect("reader handle live until drop")
    }

    fn as_ptr(&self) -> *mut c_void {
        self.as_reader().as_ptr()
    }
}

impl Drop for ParquetReaderHandle {
    fn drop(&mut self) {
        let Some(handle) = self.0.take() else {
            return;
        };
        if tokio::task::try_id().is_some() {
            let _ = TOKIO_RT.spawn_blocking(move || drop(handle));
        } else {
            drop(handle);
        }
    }
}

type FileSizeSender = oneshot::Sender<std::result::Result<u64, LoonFFIError>>;

unsafe extern "C" fn file_size_callback(
    ctx: *mut c_void,
    mut status: LoonFFIResult,
    file_size: u64,
) {
    let sender = unsafe { Box::from_raw(ctx.cast::<FileSizeSender>()) };
    let _ = sender.send(check_loon_ffi_result(&mut status, "get file size").map(|()| file_size));
}

/// Queries the file size from an open reader handle, preferring the native async
/// path and falling back to a blocking call when the filesystem returns `NOT_SUPPORT`.
async fn get_file_size_async(reader: Arc<ParquetReaderHandle>) -> Result<u64> {
    // Spawn on TOKIO_RT so `reader` stays alive until the native callback
    // finishes even if the caller drops this future after submission.
    TOKIO_RT
        .spawn(async move {
            let (sender, receiver) = oneshot::channel();
            let submit_reader = reader.clone();
            let submit_result = TOKIO_RT
                .spawn_blocking(move || {
                    let callback_ctx: *mut FileSizeSender = Box::into_raw(Box::new(sender));
                    let mut status = unsafe {
                        loon_filesystem_reader_get_size_async(
                            submit_reader.as_ptr(),
                            file_size_callback,
                            callback_ctx.cast(),
                        )
                    };
                    let result = check_loon_ffi_result(&mut status, "submit get size");
                    if result.is_err() {
                        unsafe { drop(Box::from_raw(callback_ctx)) };
                    }
                    result
                })
                .await
                .map_err(to_parquet_error)?;

            let async_result = match submit_result {
                Ok(()) => receiver.await.map_err(to_parquet_error)?,
                Err(err) => Err(err),
            };
            match async_result {
                Ok(file_size) => Ok(file_size),
                Err(err) if err.err_code == unsafe { loon_errcode_not_support } => TOKIO_RT
                    .spawn_blocking(move || {
                        let mut file_size = 0;
                        let mut status = unsafe {
                            loon_filesystem_reader_get_size(reader.as_ptr(), &mut file_size)
                        };
                        check_loon_ffi_result(&mut status, "get file size")
                            .map_err(to_parquet_error)?;
                        Ok(file_size)
                    })
                    .await
                    .map_err(to_parquet_error)?,
                Err(err) => Err(to_parquet_error(err)),
            }
        })
        .await
        .map_err(to_parquet_error)?
}

struct AsyncReadCallbackState {
    sender: oneshot::Sender<Result<Bytes>>,
    buffer: BytesMut,
    expected_len: usize,
}

unsafe extern "C" fn parquet_async_read_callback(
    user_data: *mut c_void,
    mut result: LoonFFIResult,
    _bytes_read: u64,
) {
    // SAFETY: a successful native submission transfers exactly one Box to an
    // exactly-once callback; immediate submission failure is reclaimed by the
    // submitter instead.
    let AsyncReadCallbackState {
        sender,
        mut buffer,
        expected_len,
    } = *unsafe { Box::from_raw(user_data.cast::<AsyncReadCallbackState>()) };

    let read_result = check_loon_ffi_result(&mut result, "async Parquet read failed")
        .map_err(to_parquet_error)
        .map(|()| {
            // SAFETY: `loon_filesystem_reader_readat_async` reports success only
            // after writing the exact `expected_len` bytes into `buffer`.
            unsafe { buffer.set_len(expected_len) };
            buffer.freeze()
        });
    let _ = sender.send(read_result);
}

async fn submit_ffi_read(
    reader: &Arc<ParquetReaderHandle>,
    range: Range<u64>,
    is_footer_read: bool,
    done_tx: oneshot::Sender<Result<Bytes>>,
) -> Result<()> {
    let length = range.end - range.start;
    let expected_len = usize::try_from(length).map_err(to_parquet_error)?;
    let submit_reader = reader.clone();
    TOKIO_RT
        .spawn_blocking(move || {
            let mut buffer = BytesMut::with_capacity(expected_len);
            let out_data = buffer.spare_capacity_mut().as_mut_ptr().cast::<u8>();
            let state_ptr = Box::into_raw(Box::new(AsyncReadCallbackState {
                sender: done_tx,
                buffer,
                expected_len,
            }));

            let mut result = unsafe {
                loon_filesystem_reader_readat_async(
                    submit_reader.as_ptr(),
                    range.start,
                    length,
                    out_data,
                    is_footer_read,
                    parquet_async_read_callback,
                    state_ptr.cast::<c_void>(),
                )
            };
            if result.err_code != 0 {
                unsafe { drop(Box::from_raw(state_ptr)) };
                check_loon_ffi_result(&mut result, "submit async Parquet read")
                    .map_err(to_parquet_error)?;
            }
            Ok(())
        })
        .await
        .map_err(to_parquet_error)?
}

async fn read_range_async_via_ffi(
    reader: Arc<ParquetReaderHandle>,
    range: Range<u64>,
    is_footer_read: bool,
) -> Result<Bytes> {
    // Detached waiter keeps `reader` alive until native completion even if the
    // caller cancels its wait; the callback only sends the read result.
    let waiter = TOKIO_RT.spawn(async move {
        let (done_tx, done_rx) = oneshot::channel();
        submit_ffi_read(&reader, range, is_footer_read, done_tx).await?;
        let result = done_rx.await;
        drop(reader);
        result.map_err(|_| {
            ParquetError::General("async Parquet read completion channel closed".into())
        })?
    });
    waiter.await.map_err(to_parquet_error)?
}

#[derive(Clone)]
pub(crate) struct FilesystemParquetReader {
    reader: Arc<ParquetReaderHandle>,
    supports_native_async: bool,
    reading_footer: bool,
    path: Path,
    file_size: u64,
    footer_size_hint: u64,
    prebuffer_config: PrebufferConfig,
}

impl FilesystemParquetReader {
    pub(crate) fn open(
        fs: &cxx::SharedPtr<FileSystemWrapper>,
        path: &str,
        file_size: u64,
        footer_size_hint: u64,
        prebuffer_config: PrebufferConfig,
        disable_talon_before_open: bool,
    ) -> Result<Self> {
        validate_range(&(0..file_size))?;
        let mut raw_reader_ptr = ptr::null_mut();
        let mut status = unsafe {
            loon_filesystem_open_reader(
                fs.as_mut_ptr().cast(),
                path.as_ptr(),
                path.len().try_into().map_err(to_parquet_error)?,
                file_size,
                &mut raw_reader_ptr,
            )
        };
        check_loon_ffi_result(&mut status, "open Parquet reader").map_err(to_parquet_error)?;
        let mut reader = ReaderHandle {
            ptr: raw_reader_ptr,
            supports_async: false,
        };
        // Positional delete files disable Talon before reading even the footer;
        // regular data files disable Talon right after parsing the footer (open_only).
        reader.supports_async = if disable_talon_before_open {
            unsafe { loon_filesystem_reader_control_talon(raw_reader_ptr, false) }
        } else {
            reader_supports_async(raw_reader_ptr).map_err(to_parquet_error)?
        };
        Ok(Self {
            supports_native_async: reader.supports_async,
            reading_footer: !disable_talon_before_open,
            reader: Arc::new(ParquetReaderHandle::new(reader)),
            path: Path::from(path),
            file_size,
            footer_size_hint,
            prebuffer_config,
        })
    }

    pub(crate) fn prebuffer_config(&self) -> PrebufferConfig {
        self.prebuffer_config
    }

    async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
        validate_range(&range)?;
        if range.is_empty() {
            return Ok(Bytes::new());
        }
        let reader = self.reader.clone();
        if self.supports_native_async {
            read_range_async_via_ffi(reader, range, self.reading_footer).await
        } else {
            let path = self.path.clone();
            let read_len = usize::try_from(range.end - range.start).map_err(to_parquet_error)?;
            TOKIO_RT
                .spawn_blocking(move || {
                    read_object_store_blocking(reader.as_reader(), &path, range.start, read_len)
                })
                .await
                .map_err(to_parquet_error)?
                .map_err(to_parquet_error)
        }
    }
}

impl AsyncFileReader for FilesystemParquetReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
        self.read_range(range).boxed()
    }

    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, Result<Vec<Bytes>>> {
        async move {
            let coalesced = coalesce_ranges(&ranges, self.prebuffer_config)?;
            let read_futures = coalesced
                .iter()
                .map(|group| self.read_range(group.byte_range.clone()));
            // Every range in a single `get_byte_ranges` call is needed immediately
            // by the caller (e.g. one row group's projected column chunks under lazy
            // prebuffer, or all row groups under eager prebuffer), so always issue
            // coalesced spans concurrently.
            let buffers = try_join_all(read_futures).await?;

            let mut outputs = vec![Bytes::new(); ranges.len()];
            for (group, buffer) in coalesced.into_iter().zip(buffers) {
                for request_idx in group.request_indices {
                    let slice_start = (ranges[request_idx].start - group.byte_range.start) as usize;
                    let slice_end = (ranges[request_idx].end - group.byte_range.start) as usize;
                    outputs[request_idx] = buffer.slice(slice_start..slice_end);
                }
            }
            Ok(outputs)
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
        async move {
            if self.file_size == 0 {
                self.file_size = get_file_size_async(self.reader.clone()).await?;
            }
            let (file_size, footer_size_hint) = (self.file_size, self.footer_size_hint);
            let footer_bytes =
                read_footer_bytes(&mut &mut *self, file_size, footer_size_hint).await?;

            // Keep one ParquetMetaDataReader across footer parse and page index load so
            // metadata_options and decryption properties are shared consistently.
            let mut metadata_reader = ParquetMetaDataReader::new()
                .with_metadata_options(options.map(|o| o.metadata_options().clone()))
                .with_decryption_properties(Some(build_reader_decryption_properties(
                    options.and_then(ArrowReaderOptions::file_decryption_properties),
                )?));
            metadata_reader.try_parse(&footer_bytes)?;

            // Enforce `fs.talon.open_only`: disable Talon after footer parse and refresh
            // the underlying reader's native async capability for subsequent data reads.
            self.reading_footer = false;
            self.supports_native_async =
                unsafe { loon_filesystem_reader_control_talon(self.reader.as_ptr(), false) };

            if let Some(reader_options) = options {
                metadata_reader = metadata_reader
                    .with_column_index_policy(reader_options.column_index_policy())
                    .with_offset_index_policy(reader_options.offset_index_policy());
                metadata_reader.load_page_index(&mut *self).await?;
            }
            Ok(Arc::new(metadata_reader.finish()?))
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filesystem_opendal::tests::LocalOperatorFixture;
    use std::io::{self, Write};

    #[test]
    fn range_limits_and_order() {
        let config = PrebufferConfig::new(2, 10, false).unwrap();
        assert!(PrebufferConfig::new(0, 10, false).is_err());
        assert!(PrebufferConfig::new(10, 10, false).is_err());
        assert!(PrebufferConfig::new(11, 10, false).is_err());
        let ranges = [12..16, 2..4, 6..10, 1..1, 4..6];
        let groups = coalesce_ranges(&ranges, config).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].byte_range, 2..10);
        assert_eq!(groups[0].request_indices, [1, 4, 2]);
        assert_eq!(groups[1].byte_range, 12..16);
        assert!(coalesce_ranges(&[0..u64::MAX], config).is_err());
        assert!(coalesce_ranges(&[Range { start: 4, end: 2 }], config).is_err());
        let groups = coalesce_ranges(&[1..3, 6..7], config).unwrap();
        assert_eq!(groups.len(), 2);
    }

    struct FooterSource {
        file: Bytes,
        reads: Vec<Range<u64>>,
    }

    impl MetadataFetch for FooterSource {
        fn fetch(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
            let bytes = self.file.slice(range.start as usize..range.end as usize);
            self.reads.push(range);
            futures::future::ready(Ok(bytes)).boxed()
        }
    }

    #[tokio::test]
    async fn footer_reads_only_missing_bytes() {
        let mut data = vec![0; 99_992];
        data.extend_from_slice(&72_000u32.to_le_bytes());
        data.extend_from_slice(b"PAR1");
        let file = Bytes::from(data);
        for (hint, expected) in [
            (72_008, vec![27_992..100_000]),
            (8, vec![99_992..100_000, 27_992..99_992]),
            (0, vec![34_464..100_000, 27_992..34_464]),
            (100_001, vec![34_464..100_000, 27_992..34_464]),
        ] {
            let mut source = FooterSource {
                file: file.clone(),
                reads: vec![],
            };
            assert_eq!(
                read_footer_bytes(&mut source, 100_000, hint).await.unwrap(),
                file.slice(27_992..)
            );
            assert_eq!(source.reads, expected);
        }
    }

    #[tokio::test]
    async fn malformed_footer_is_rejected() {
        for bytes in [b"tiny".as_slice(), b"\xff\xff\xff\xffPAR1", b"\0\0\0\0oops"] {
            let mut source = FooterSource {
                file: Bytes::copy_from_slice(bytes),
                reads: vec![],
            };
            assert!(
                read_footer_bytes(&mut source, bytes.len() as u64, 0)
                    .await
                    .is_err()
            );
        }
    }

    #[test]
    fn metadata_with_unknown_size_and_configured_key_reads_plaintext() {
        use parquet::arrow::ArrowWriter;
        use parquet::encryption::decrypt::{FileDecryptionProperties, KeyRetriever};
        use parquet_arrow_schema::{DataType, Field, Schema};

        struct UnexpectedRetrieve;
        impl KeyRetriever for UnexpectedRetrieve {
            fn retrieve_key(&self, _: &[u8]) -> Result<Vec<u8>> {
                panic!("plaintext metadata must not request a key");
            }
        }

        let fixture = LocalOperatorFixture::new();
        let path = "plain.parquet";
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let file = std::fs::File::create(fixture.root.path().join(path)).unwrap();
        ArrowWriter::try_new(file, schema, None)
            .unwrap()
            .close()
            .unwrap();
        let properties = FileDecryptionProperties::with_key_retriever(Arc::new(UnexpectedRetrieve))
            .build()
            .unwrap();
        let options = ArrowReaderOptions::new().with_file_decryption_properties(properties);
        let config = PrebufferConfig::new(8 * 1024, 32 * 1024 * 1024, false).unwrap();
        let mut reader =
            FilesystemParquetReader::open(&fixture.filesystem, path, 0, 8, config, false).unwrap();
        let metadata = TOKIO_RT
            .block_on(reader.get_metadata(Some(&options)))
            .unwrap();
        assert_eq!(metadata.file_metadata().num_rows(), 0);
        assert_eq!(metadata.file_metadata().schema_descr().num_columns(), 1);
    }

    #[test]
    fn encrypted_footer_and_page_indexes_use_reader_options() {
        use parquet::arrow::ArrowWriter;
        use parquet::encryption::{
            decrypt::FileDecryptionProperties, encrypt::FileEncryptionProperties,
        };
        use parquet::file::metadata::{PageIndexPolicy, ParquetStatisticsPolicy};
        use parquet::file::page_index::column_index::ColumnIndexMetaData;
        use parquet::file::properties::{EnabledStatistics, WriterProperties};
        use parquet_arrow_array::{ArrayRef, Int32Array, RecordBatch};

        let fixture = LocalOperatorFixture::new();
        for key_len in [16, 32] {
            let path = format!("indexed-{key_len}.parquet");
            let key = vec![42; key_len];
            let encryption = FileEncryptionProperties::builder(key.clone())
                .build()
                .unwrap();
            let props = WriterProperties::builder()
                .with_file_encryption_properties(encryption)
                .set_statistics_enabled(EnabledStatistics::Page)
                .build();
            let batch = RecordBatch::try_from_iter([(
                "id",
                Arc::new(Int32Array::from(vec![3, 7])) as ArrayRef,
            )])
            .unwrap();
            let file = std::fs::File::create(fixture.root.path().join(&path)).unwrap();
            let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();

            let decryption = FileDecryptionProperties::builder(key).build().unwrap();
            let options = ArrowReaderOptions::new()
                .with_file_decryption_properties(decryption)
                .with_page_index_policy(PageIndexPolicy::Required)
                .with_column_stats_policy(ParquetStatisticsPolicy::SkipAll);
            let config = PrebufferConfig::new(8 * 1024, 32 * 1024 * 1024, false).unwrap();
            let mut reader =
                FilesystemParquetReader::open(&fixture.filesystem, &path, 0, 8, config, true)
                    .unwrap();
            let meta = TOKIO_RT
                .block_on(reader.get_metadata(Some(&options)))
                .unwrap();
            assert!(meta.row_group(0).column(0).statistics().is_none());
            let ColumnIndexMetaData::INT32(index) = &meta.column_index().unwrap()[0][0] else {
                panic!("expected an INT32 column index");
            };
            assert_eq!(index.min_value(0), Some(&3));
            assert_eq!(index.max_value(0), Some(&7));
            assert_eq!(
                meta.offset_index().unwrap()[0][0].page_locations[0].first_row_index,
                0
            );
        }
    }

    #[test]
    fn filesystem_writer_can_retry_after_abandoning_partial_output() {
        let fixture = LocalOperatorFixture::new();
        let path = "retry.parquet";
        let mut partial = FilesystemWriter::open(&fixture.filesystem, path).unwrap();
        partial.write_all(b"partial data").unwrap();
        drop(partial);

        let mut retry = FilesystemWriter::open(&fixture.filesystem, path).unwrap();
        retry.write_all(b"retry").unwrap();
        retry.close().unwrap();
        assert_eq!(
            std::fs::read(fixture.root.path().join(path)).unwrap(),
            b"retry"
        );
    }

    #[test]
    fn filesystem_writer_repeats_close_error() {
        let fixture = LocalOperatorFixture::new();
        let parent = fixture.root.path().join("pending");
        std::fs::create_dir(&parent).unwrap();
        let mut writer = FilesystemWriter::open(&fixture.filesystem, "pending/io.parquet").unwrap();
        writer.write_all(b"data").unwrap();

        // Local Close syncs the parent directory. Moving it makes that sync fail.
        std::fs::rename(&parent, fixture.root.path().join("moved")).unwrap();
        let first_error = writer.close().unwrap_err();
        std::fs::create_dir(&parent).unwrap();
        assert_eq!(
            writer.close().unwrap_err().to_string(),
            first_error.to_string()
        );
    }

    #[test]
    fn filesystem_writer_counts_bytes_and_reader_reuses_handle() {
        let fixture = LocalOperatorFixture::new();
        let path = "io.parquet";
        let mut writer = FilesystemWriter::open(&fixture.filesystem, path).unwrap();
        assert_eq!(writer.write(b"").unwrap(), 0);
        writer.write_all(b"12345678").unwrap();
        assert_eq!(writer.bytes_written(), 8);
        writer.flush().unwrap();
        writer.close().unwrap();
        writer.close().unwrap();
        assert_eq!(
            writer.write(b"9").unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            writer.flush().unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(writer.bytes_written(), 8);
        assert_eq!(
            std::fs::read(fixture.root.path().join(path)).unwrap(),
            b"12345678"
        );
        for lazy in [true, false] {
            let config = PrebufferConfig::new(1, 3, lazy).unwrap();
            let mut reader =
                FilesystemParquetReader::open(&fixture.filesystem, path, 0, 0, config, false)
                    .unwrap();
            TOKIO_RT.block_on(async {
                assert_eq!(get_file_size_async(reader.reader.clone()).await.unwrap(), 8);
                let ranges = reader
                    .get_byte_ranges(vec![6..8, 0..1, 2..3, 4..4])
                    .await
                    .unwrap();
                assert_eq!(
                    ranges,
                    [
                        Bytes::from_static(b"78"),
                        Bytes::from_static(b"1"),
                        Bytes::from_static(b"3"),
                        Bytes::new()
                    ]
                );
            });
        }
    }
}
