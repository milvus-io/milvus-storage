// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, bail};
use parquet::arrow::{ARROW_SCHEMA_META_KEY, ArrowWriter};
use parquet::basic::{BrotliLevel, Compression, GzipLevel, ZstdLevel};
use parquet::encryption::encrypt::FileEncryptionProperties;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::schema::types::ColumnPath;
use parquet_arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi};
use parquet_arrow_array::{RecordBatch, StructArray};
use parquet_arrow_schema::{DataType, Schema};

use crate::filesystem_c::FilesystemWriter;
use crate::lance_ffi::FileSystemWrapper;
use crate::parquet_encryption::validate_writer_encryption;
use crate::parquet_ffi::{ParquetFileSizes, ParquetWriterConfig};
use crate::parquet_io::catch_ffi_panic;

pub struct RustParquetWriter {
    writer: ArrowWriter<FilesystemWriter>,
    /// Merged Parquet file-level KV metadata. Initialized from the input Arrow
    /// schema metadata (excluding `ARROW:schema`) and overwritten by explicit
    /// `append_kv_metadata()` calls before `finish()`, so fresh values such as
    /// `row_group_metadata` always win over stale keys carried by a rewritten schema.
    kv_metadata: BTreeMap<String, String>,
}

fn build_writer_properties(
    config: ParquetWriterConfig,
    schema: &Schema,
) -> Result<WriterProperties> {
    let compression_level = config.compression_level;
    // FixedSizeBinary columns are always forced to UNCOMPRESSED below, so skip
    // constructing/validating the file-level default codec when every column
    // overrides it (matching C++ ParquetFileWriter::init).
    let uses_default_compression = schema.fields().is_empty()
        || schema
            .fields()
            .iter()
            .any(|field| !matches!(field.data_type(), DataType::FixedSizeBinary(_)));
    let compression = if !uses_default_compression {
        Compression::UNCOMPRESSED
    } else {
        match config.compression.as_str() {
            codec @ ("uncompressed" | "snappy") if compression_level >= 0 => {
                bail!("Codec '{codec}' doesn't support setting a compression level.");
            }
            "uncompressed" => Compression::UNCOMPRESSED,
            "snappy" => Compression::SNAPPY,
            // Arrow C++ writes Parquet Thrift LZ4_RAW for "lz4" (not deprecated Hadoop LZ4).
            "lz4" | "lz4_raw" => Compression::LZ4_RAW,
            "gzip" => Compression::GZIP(if compression_level < 0 {
                GzipLevel::default()
            } else {
                GzipLevel::try_new(compression_level.try_into()?)?
            }),
            "brotli" => Compression::BROTLI(if compression_level < 0 {
                BrotliLevel::default()
            } else {
                BrotliLevel::try_new(compression_level.try_into()?)?
            }),
            // Match libzstd / Arrow C++ where level 0 means the codec default.
            "zstd" => Compression::ZSTD(if compression_level <= 0 {
                ZstdLevel::default()
            } else {
                ZstdLevel::try_new(compression_level)?
            }),
            other => bail!("unsupported Rust Parquet compression: {other}"),
        }
    };

    // Row group boundaries are controlled explicitly by C++ ParquetFileWriter::Flush().
    // Disable page/offset indexes to match Arrow C++ 17 defaults and keep footer_size exact.
    let mut properties = WriterProperties::builder()
        .set_max_row_group_row_count(None)
        .set_max_row_group_bytes(None)
        .set_compression(compression)
        .set_dictionary_enabled(config.enable_dictionary)
        .set_dictionary_page_size_limit(config.dictionary_page_size_limit)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true);

    // Match C++ per-column rules: dense vectors (FixedSizeBinary) skip compression
    // and stats; variable binary blobs skip stats.
    for field in schema.fields() {
        let column_path = ColumnPath::new(vec![field.name().clone()]);
        match field.data_type() {
            DataType::FixedSizeBinary(_) => {
                properties = properties
                    .set_column_compression(column_path.clone(), Compression::UNCOMPRESSED)
                    .set_column_statistics_enabled(column_path, EnabledStatistics::None);
            }
            DataType::Binary => {
                properties =
                    properties.set_column_statistics_enabled(column_path, EnabledStatistics::None);
            }
            _ => {}
        }
    }

    if config.enc_enable {
        validate_writer_encryption(&config.enc_algorithm, &config.enc_key)?;
        let mut encryption_builder = FileEncryptionProperties::builder(config.enc_key);
        // Match Arrow C++: omit footer_key_metadata when empty.
        if !config.enc_meta.is_empty() {
            encryption_builder = encryption_builder.with_footer_key_metadata(config.enc_meta);
        }
        properties = properties.with_file_encryption_properties(encryption_builder.build()?);
    }

    Ok(properties.build())
}

/// Opens a Parquet writer backed by the C++ filesystem.
///
/// # Safety
/// `raw_schema` must point to a valid exported Arrow C Data Interface `ArrowSchema`,
/// whose ownership is transferred to Rust (`FFI_ArrowSchema::from_raw` clears `release`).
pub unsafe fn open_parquet_writer(
    fs: cxx::SharedPtr<FileSystemWrapper>,
    path: &str,
    raw_schema: *mut u8,
    config: ParquetWriterConfig,
) -> Result<Box<RustParquetWriter>> {
    catch_ffi_panic("Rust Parquet writer", move || {
        let ffi_schema = unsafe { FFI_ArrowSchema::from_raw(raw_schema.cast()) };
        let input_schema = Arc::new(Schema::try_from(&ffi_schema)?);

        let mut kv_metadata: BTreeMap<String, String> =
            input_schema.metadata().clone().into_iter().collect();
        kv_metadata.remove(ARROW_SCHEMA_META_KEY);

        // Validate config and build WriterProperties before opening the output stream
        // so invalid encryption or codec configs never create an empty file.
        let properties = build_writer_properties(config, &input_schema)?;
        let sink = FilesystemWriter::open(&fs, path)?;
        let writer = ArrowWriter::try_new(sink, input_schema, Some(properties))?;
        Ok(Box::new(RustParquetWriter {
            writer,
            kv_metadata,
        }))
    })
}

impl RustParquetWriter {
    /// Writes one RecordBatch exported via the Arrow C Data Interface.
    ///
    /// # Safety
    /// `raw_array` and `raw_schema` must point to valid exported `ArrowArray` and
    /// `ArrowSchema` structs representing a struct array; ownership is transferred to Rust.
    pub unsafe fn write_batch(&mut self, raw_array: *mut u8, raw_schema: *mut u8) -> Result<()> {
        catch_ffi_panic("Rust Parquet writer", || {
            let ffi_array = unsafe { FFI_ArrowArray::from_raw(raw_array.cast()) };
            let ffi_schema = unsafe { FFI_ArrowSchema::from_raw(raw_schema.cast()) };
            let array_data = unsafe { from_ffi(ffi_array, &ffi_schema)? };
            let batch = RecordBatch::from(StructArray::from(array_data));
            Ok(self.writer.write(&batch)?)
        })
    }

    pub fn flush_row_group(&mut self) -> Result<()> {
        catch_ffi_panic("Rust Parquet writer", || Ok(self.writer.flush()?))
    }

    pub fn append_kv_metadata(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        catch_ffi_panic("Rust Parquet writer", || {
            let key = std::str::from_utf8(key)?.to_owned();
            let value = std::str::from_utf8(value)?.to_owned();
            if key != ARROW_SCHEMA_META_KEY {
                self.kv_metadata.insert(key, value);
            }
            Ok(())
        })
    }

    pub fn tell(&self) -> u64 {
        self.writer.bytes_written() as u64
    }

    pub fn close(&mut self) -> Result<ParquetFileSizes> {
        catch_ffi_panic("Rust Parquet writer", || {
            self.writer.flush()?;
            for (key, value) in std::mem::take(&mut self.kv_metadata) {
                self.writer
                    .append_key_value_metadata(KeyValue::new(key, value));
            }
            // All row groups are flushed and page indexes are disabled, so the bytes
            // written by `finish()` are strictly the Parquet footer + 8-byte trailer.
            let footer_start = self.tell();
            self.writer.finish()?;
            let sink = self.writer.inner_mut();
            let file_size = sink.bytes_written();
            sink.close()?;
            Ok(ParquetFileSizes {
                file_size,
                footer_size: file_size - footer_start,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::basic::Encoding;
    use parquet_arrow_array::{ArrayRef, BinaryArray, FixedSizeBinaryArray, Int32Array};

    fn writer_config(compression: &str, compression_level: i32) -> ParquetWriterConfig {
        ParquetWriterConfig {
            compression: compression.into(),
            compression_level,
            enable_dictionary: true,
            dictionary_page_size_limit: 65536,
            enc_enable: false,
            enc_algorithm: String::new(),
            enc_key: vec![],
            enc_meta: vec![],
        }
    }

    #[test]
    fn lz4_roundtrip_with_binary_overrides() -> Result<()> {
        let fixed = FixedSizeBinaryArray::try_from_iter([b"ab", b"cd"].into_iter())?;
        let batch = RecordBatch::try_from_iter([
            ("fixed", Arc::new(fixed) as ArrayRef),
            (
                "binary",
                Arc::new(BinaryArray::from_vec(vec![b"a", b"bc"])) as ArrayRef,
            ),
            (
                "number",
                Arc::new(Int32Array::from(vec![42, 42])) as ArrayRef,
            ),
        ])?;
        for dictionary in [true, false] {
            let config = ParquetWriterConfig {
                enable_dictionary: dictionary,
                ..writer_config("lz4_raw", 3)
            };
            let props = build_writer_properties(config, batch.schema_ref())?;
            assert_eq!(props.dictionary_page_size_limit(), 65536);
            let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props))?;
            writer.write(&batch)?;
            let reader =
                ParquetRecordBatchReaderBuilder::try_new(Bytes::from(writer.into_inner()?))?;
            let group = reader.metadata().row_group(0);
            assert_eq!(group.column(0).compression(), Compression::UNCOMPRESSED);
            assert!(group.column(0).statistics().is_none());
            assert_eq!(group.column(1).compression(), Compression::LZ4_RAW);
            assert!(group.column(1).statistics().is_none());
            assert_eq!(group.column(2).compression(), Compression::LZ4_RAW);
            assert!(group.column(2).statistics().is_some());
            assert_eq!(
                group
                    .column(2)
                    .encodings()
                    .any(|enc| enc == Encoding::RLE_DICTIONARY),
                dictionary
            );
            let batches: Vec<_> = reader.build()?.collect::<Result<_, _>>()?;
            assert_eq!(batches, vec![batch.clone()]);
        }
        Ok(())
    }

    #[test]
    fn default_levels_uncompressed_metadata_and_empty_enc_meta() -> Result<()> {
        use parquet_arrow_schema::Field;
        use std::collections::HashMap;

        let schema = Arc::new(
            Schema::new(vec![Field::new("id", DataType::Int32, false)])
                .with_metadata(HashMap::from([("application".into(), "roundtrip".into())])),
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef],
        )?;
        for (compression, level, expected) in [
            ("uncompressed", -1, Compression::UNCOMPRESSED),
            ("snappy", -1, Compression::SNAPPY),
            ("lz4", 0, Compression::LZ4_RAW),
            ("zstd", 0, Compression::ZSTD(ZstdLevel::default())),
            ("zstd", -1, Compression::ZSTD(ZstdLevel::default())),
            ("gzip", -1, Compression::GZIP(GzipLevel::default())),
            ("brotli", -1, Compression::BROTLI(BrotliLevel::default())),
        ] {
            let props = build_writer_properties(writer_config(compression, level), &schema)?;
            assert_eq!(props.compression(&ColumnPath::from("id")), expected);
            let mut writer = ArrowWriter::try_new(Vec::new(), schema.clone(), Some(props))?;
            writer.write(&batch)?;
            let reader =
                ParquetRecordBatchReaderBuilder::try_new(Bytes::from(writer.into_inner()?))?;
            assert_eq!(
                reader
                    .schema()
                    .metadata()
                    .get("application")
                    .map(String::as_str),
                Some("roundtrip")
            );
        }

        for compression in ["snappy", "uncompressed"] {
            let err = build_writer_properties(writer_config(compression, 3), &schema).expect_err(
                "codecs without level support must reject non-negative compression_level",
            );
            assert!(
                err.to_string()
                    .contains("doesn't support setting a compression level"),
                "unexpected error for {compression}: {err}"
            );
        }

        for expected in [None, Some(b"k1".as_slice())] {
            let props = build_writer_properties(
                ParquetWriterConfig {
                    enc_enable: true,
                    enc_algorithm: "AES_GCM_V1".into(),
                    enc_key: vec![7; 32],
                    enc_meta: expected.unwrap_or_default().to_vec(),
                    ..writer_config("zstd", 3)
                },
                &schema,
            )?;
            let encryption = props.file_encryption_properties().unwrap();
            assert_eq!(
                encryption.footer_key_metadata().map(Vec::as_slice),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn vector_only_schema_skips_unused_default_codec_while_mixed_schema_validates_it() -> Result<()>
    {
        use parquet_arrow_schema::Field;

        let vector_only = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeBinary(16),
            false,
        )]));
        // Invalid gzip level 10 must be ignored when all columns override to UNCOMPRESSED.
        let props = build_writer_properties(writer_config("gzip", 10), &vector_only)?;
        assert_eq!(
            props.compression(&ColumnPath::from("vec")),
            Compression::UNCOMPRESSED
        );

        let mixed = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vec", DataType::FixedSizeBinary(16), false),
        ]));
        assert!(build_writer_properties(writer_config("gzip", 10), &mixed).is_err());
        Ok(())
    }
}
