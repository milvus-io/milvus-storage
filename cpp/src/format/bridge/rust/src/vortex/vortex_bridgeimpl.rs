// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use anyhow::{Result, anyhow, bail};
use futures::FutureExt;
use once_cell::sync::OnceCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

use arrow::array::ArrayData;
use arrow::compute::nullif;
use arrow::ffi::FFI_ArrowArray;
use arrow_array::cast::AsArray;
use arrow_array::ffi::FFI_ArrowSchema;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{
    Array, ArrayRef as ArrowArrayRef, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray,
    RecordBatch, RecordBatchReader, StructArray, UInt8Array, UInt64Array, make_array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};

use vortex::array::arrays::StructArray as VortexStructArray;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::arrow::{ArrowSessionExt, FromArrowArray};
use vortex::array::stream::ArrayStreamAdapter;
use vortex::array::validity::Validity;
use vortex::array::{ArrayRef, Canonical, ExecutionCtx, IntoArray, VortexSessionExecute};
use vortex::buffer::{Buffer, ByteBuffer};
use vortex::dtype::arrow::FromArrowType;
use vortex::dtype::{DType as RustDType, DecimalDType, FieldName, Nullability, PType as RustPType};
use vortex::encodings::zstd::Zstd;
use vortex::error::{VortexError, VortexResult, vortex_err};
use vortex::expr::Expression;
use vortex::expr::stats::Stat;
use vortex::file::encryption::{
    EncryptionAlgorithm, EncryptionKey, FileDecryption, FileEncryption, KeyConfig, KeyRetriever,
};
use vortex::file::{OpenOptionsSessionExt, SegmentSpec, WriteOptionsSessionExt, Writer};
use vortex::io::VortexReadAt;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::collect::CollectStrategy;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::layout::layouts::row_idx::row_idx;
use vortex::layout::layouts::table::TableStrategy;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::{LayoutChildType, LayoutRef};
use vortex::scan::selection::Selection;
use vortex_btrblocks::schemes::binary::{BinaryConstantScheme, BinaryDictScheme};
use vortex_btrblocks::schemes::float::ALPRDScheme;
use vortex_btrblocks::schemes::string::{
    FSSTScheme, NullDominatedSparseScheme, StringConstantScheme, StringDictScheme,
};
use vortex_btrblocks::{
    ArrayAndStats, BtrBlocksCompressor, BtrBlocksCompressorBuilder, CascadingCompressor,
    CompressorContext, Scheme, SchemeExt,
};
use vortex_compressor::estimate::{CompressionEstimate, EstimateVerdict};

use vortex::file::VortexWriteOptions;
use vortex::file::WriteStrategyBuilder;

use crate::VORTEX_RT;
use crate::VORTEX_SESSION;
use crate::filesystem_c::*;
use crate::key_retriever_ffi::{FfiKeyRetrieverCore, KEY_NOT_FOUND};
use crate::parquet_io::catch_ffi_panic;
use crate::vortex_ffi as ffi;
use crate::vortex_layout_strategy_v2::{LAYOUT_ID, build_row_group_strategy};

// Upstream Vortex's built-in ZonedLayout is encoded as "vortex.stats".
// It is the regular V1 zonemap layout, distinct from Milvus' V2 row-group zonemap.
const VORTEX_ZONED_LAYOUT_ID: &str = "vortex.stats";
const VORTEX_HEADER_SIZE: u64 = 4;

pub(crate) fn unwrap_data_layout(root: &LayoutRef) -> VortexResult<LayoutRef> {
    if root.encoding_id().as_ref() == "vortex.encrypted" {
        root.child(0)
    } else {
        Ok(root.clone())
    }
}

fn footer_start_from_segments(segments: &[SegmentSpec]) -> Result<u64, VortexError> {
    segments
        .iter()
        .try_fold(VORTEX_HEADER_SIZE, |footer_start, segment| {
            let segment_end = segment
                .offset
                .checked_add(u64::from(segment.length))
                .ok_or_else(|| {
                    vortex::error::vortex_err!(
                        "Vortex segment end overflows u64, offset={}, length={}",
                        segment.offset,
                        segment.length
                    )
                })?;
            Ok(footer_start.max(segment_end))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float64Array;
    use vortex::buffer::Alignment;

    #[test]
    fn overflowing_segment_end_is_rejected() {
        let segments = [SegmentSpec {
            offset: u64::MAX,
            length: 1,
            alignment: Alignment::none(),
        }];

        assert!(footer_start_from_segments(&segments).is_err());
    }

    #[test]
    fn required_footer_tail_size_handles_encrypted_and_malformed_tails() -> Result<()> {
        use vortex::buffer::ByteBufferMut;
        use vortex::file::WriteOptionsSessionExt;

        assert!(vortex_required_footer_tail_size(&[], 0).is_err());
        assert!(vortex_required_footer_tail_size(&[0u8; 8], 8).is_err());

        let key = EncryptionKey::from([0x33; 32]);
        let array = Buffer::from((0i64..4096).collect::<Vec<_>>()).into_array();
        let mut bytes = ByteBufferMut::empty();
        VORTEX_RT.block_on(
            VORTEX_SESSION
                .write_options()
                .with_encryption(FileEncryption::new(KeyConfig::new(key, b"k".as_slice())))
                .write(&mut bytes, array.to_array_stream()),
        )?;
        let file = bytes.freeze();
        let file_size = file.len() as u64;

        // Only EOF bytes -> asks for exact postscript + EOF tail.
        let eof_only = &file[file.len() - vortex::file::EOF_SIZE..];
        let ps_tail = vortex_required_footer_tail_size(eof_only, file_size)?;
        assert!(ps_tail > vortex::file::EOF_SIZE as u64);
        assert!(ps_tail < file_size);

        // Postscript + EOF -> asks for exact full footer tail without calling KMS.
        let ps_slice = &file[file.len() - ps_tail as usize..];
        let full_footer_tail = vortex_required_footer_tail_size(ps_slice, file_size)?;
        assert!(full_footer_tail >= ps_tail);
        assert!(full_footer_tail < file_size);

        // Full footer tail -> satisfied without further expansion.
        let footer_slice = &file[file.len() - full_footer_tail as usize..];
        assert_eq!(
            vortex_required_footer_tail_size(footer_slice, file_size)?,
            full_footer_tail
        );
        Ok(())
    }

    #[test]
    fn zone_map_float_bounds_require_known_zero_nan_count() -> Result<()> {
        let bounds: ArrowArrayRef = Arc::new(Float64Array::from(vec![5.0, 5.0, 5.0]));
        let null_counts: ArrowArrayRef = Arc::new(UInt64Array::from(vec![0, 1, 0]));
        let nan_counts: ArrowArrayRef = Arc::new(UInt64Array::from(vec![Some(0), Some(1), None]));
        for (counts, expected_nulls) in [
            (Some(nan_counts), [false, true, true]),
            (None, [true, true, true]),
        ] {
            let mut fields = vec![
                (Stat::Min.name(), bounds.clone()),
                (Stat::Max.name(), bounds.clone()),
                (Stat::NullCount.name(), null_counts.clone()),
            ];
            if let Some(counts) = counts {
                fields.push((Stat::NaNCount.name(), counts));
            }
            let (fields, arrays): (Vec<_>, _) = fields
                .into_iter()
                .map(|(name, array)| (Field::new(name, array.data_type().clone(), true), array))
                .unzip();
            let column_stats: ArrowArrayRef =
                Arc::new(StructArray::try_new(fields.into(), arrays, None)?);
            let zones = StructArray::try_from(vec![("value", column_stats)])?;
            let batch = zone_map_statistics_batch(&zones)?;
            let zone = batch.column(0).as_struct();
            for stat in [Stat::Min, Stat::Max] {
                let bound = zone.column_by_name(stat.name()).unwrap();
                for (index, is_null) in expected_nulls.into_iter().enumerate() {
                    assert_eq!(bound.is_null(index), is_null);
                }
            }
            assert_eq!(
                zone.column_by_name(Stat::NullCount.name())
                    .unwrap()
                    .to_data(),
                null_counts.to_data(),
            );
        }
        Ok(())
    }
}

/*
 * Type
 */
pub(crate) struct DType {
    pub(crate) inner: RustDType,
}

pub(crate) fn dtype_null() -> Box<DType> {
    Box::new(DType {
        inner: RustDType::Null,
    })
}

pub(crate) fn dtype_bool(nullable: bool) -> Box<DType> {
    Box::new(DType {
        inner: RustDType::Bool(nullability_from_bool(nullable)),
    })
}

pub(crate) fn dtype_primitive(ptype: ffi::PType, nullable: bool) -> Box<DType> {
    let vortex_ptype = match ptype {
        ffi::PType::U8 => RustPType::U8,
        ffi::PType::U16 => RustPType::U16,
        ffi::PType::U32 => RustPType::U32,
        ffi::PType::U64 => RustPType::U64,
        ffi::PType::I8 => RustPType::I8,
        ffi::PType::I16 => RustPType::I16,
        ffi::PType::I32 => RustPType::I32,
        ffi::PType::I64 => RustPType::I64,
        ffi::PType::F16 => RustPType::F16,
        ffi::PType::F32 => RustPType::F32,
        ffi::PType::F64 => RustPType::F64,
        _ => unreachable!(),
    };
    Box::new(DType {
        inner: RustDType::Primitive(vortex_ptype, nullability_from_bool(nullable)),
    })
}

pub(crate) fn dtype_decimal(precision: u8, scale: i8, nullable: bool) -> Box<DType> {
    Box::new(DType {
        inner: RustDType::Decimal(
            DecimalDType::new(precision, scale),
            nullability_from_bool(nullable),
        ),
    })
}

pub(crate) fn dtype_utf8(nullable: bool) -> Box<DType> {
    Box::new(DType {
        inner: RustDType::Utf8(nullability_from_bool(nullable)),
    })
}

pub(crate) fn dtype_binary(nullable: bool) -> Box<DType> {
    Box::new(DType {
        inner: RustDType::Binary(nullability_from_bool(nullable)),
    })
}

impl Display for DType {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{0}", self.inner)
    }
}

pub(crate) fn nullability_from_bool(nullable: bool) -> Nullability {
    if nullable {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    }
}

pub(crate) unsafe fn from_arrow(ffi_schema: *mut u8, non_nullable: bool) -> Result<Box<DType>> {
    let arrow_schema = unsafe { FFI_ArrowSchema::from_raw(ffi_schema as *mut FFI_ArrowSchema) };
    let arrow_dtype = arrow_schema::DataType::try_from(&arrow_schema)?;
    Ok(Box::new(DType {
        inner: RustDType::from_arrow(&Field::new("_", arrow_dtype, !non_nullable)),
    }))
}

/*
 * Scalar
 */
pub(crate) struct Scalar {
    pub(crate) inner: vortex::scalar::Scalar,
}

macro_rules! primitive_scalar_new {
    ($name:ident, $type:ty) => {
        pub(crate) fn $name(value: $type) -> Box<Scalar> {
            Box::new(Scalar {
                inner: vortex::scalar::Scalar::from(value),
            })
        }
    };
}

primitive_scalar_new!(bool_scalar_new, bool); // bool is not primitive but reuse the macro here
primitive_scalar_new!(i8_scalar_new, i8);
primitive_scalar_new!(i16_scalar_new, i16);
primitive_scalar_new!(i32_scalar_new, i32);
primitive_scalar_new!(i64_scalar_new, i64);
primitive_scalar_new!(u8_scalar_new, u8);
primitive_scalar_new!(u16_scalar_new, u16);
primitive_scalar_new!(u32_scalar_new, u32);
primitive_scalar_new!(u64_scalar_new, u64);
primitive_scalar_new!(f32_scalar_new, f32);
primitive_scalar_new!(f64_scalar_new, f64);

pub(crate) fn string_scalar_new(value: &str) -> Box<Scalar> {
    Box::new(Scalar {
        inner: vortex::scalar::Scalar::from(value),
    })
}

pub(crate) fn binary_scalar_new(value: &[u8]) -> Box<Scalar> {
    Box::new(Scalar {
        inner: vortex::scalar::Scalar::from(value),
    })
}

impl Scalar {
    pub(crate) fn cast_scalar(&self, dtype: &DType) -> Result<Box<Scalar>> {
        Ok(Box::new(Scalar {
            inner: self.inner.cast(&dtype.inner)?,
        }))
    }
}

/*
 * expr
 */
pub(crate) struct Expr {
    pub(crate) inner: Expression,
}

pub(crate) fn literal(scalar: Box<Scalar>) -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::lit(scalar.inner),
    })
}

pub(crate) fn root() -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::root(),
    })
}

pub(crate) fn column(name: String) -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::get_item(name, vortex::expr::root()),
    })
}

pub(crate) fn get_item(field: String, child: Box<Expr>) -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::get_item(field, child.inner),
    })
}

pub(crate) fn not_(child: Box<Expr>) -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::not(child.inner),
    })
}

pub(crate) fn is_null(child: Box<Expr>) -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::is_null(child.inner),
    })
}

macro_rules! binary_op {
    ($fn_name:ident $(, $suffix:tt)?) => {
        paste::paste! {
            pub(crate) fn [<$fn_name $($suffix)?>](
                lhs: Box<Expr>,
                rhs: Box<Expr>,
            ) -> Box<Expr> {
                Box::new(Expr {
                    inner: vortex::expr::$fn_name(lhs.inner, rhs.inner),
                })
            }
        }
    };
}

binary_op!(eq);
binary_op!(not_eq, _);
binary_op!(gt);
binary_op!(gt_eq);
binary_op!(lt);
binary_op!(lt_eq);
binary_op!(and, _);
binary_op!(or, _);
binary_op!(checked_add);

pub(crate) struct ParsedPredicate {
    filter: Option<Expression>,
}

pub(crate) fn parse_predicate_string(
    predicate: &str,
    column_names: Vec<String>,
    column_type_tags: Vec<u8>,
) -> anyhow::Result<Box<ParsedPredicate>> {
    use crate::predicate_parser::ColumnType;
    if column_names.len() != column_type_tags.len() {
        anyhow::bail!(
            "schema length mismatch: {} names vs {} tags",
            column_names.len(),
            column_type_tags.len()
        );
    }
    let schema: Vec<(String, ColumnType)> = column_names
        .into_iter()
        .zip(column_type_tags.into_iter())
        .map(|(n, t)| {
            let ct = match t {
                0 => ColumnType::Int,
                1 => ColumnType::UInt,
                2 => ColumnType::Float,
                3 => ColumnType::Utf8,
                4 => ColumnType::Bool,
                _ => ColumnType::Other,
            };
            (n, ct)
        })
        .collect();
    let filter = crate::predicate_parser::parse_predicate_with_schema(predicate, &schema)?;
    Ok(Box::new(ParsedPredicate { filter }))
}

impl ParsedPredicate {
    pub(crate) fn has_filter(&self) -> bool {
        self.filter.is_some()
    }

    pub(crate) fn take_filter(&mut self) -> Box<Expr> {
        let f = self
            .filter
            .take()
            .expect("take_filter called when no filter is present");
        Box::new(Expr { inner: f })
    }
}

pub(crate) fn select(fields: Vec<String>, child: Box<Expr>) -> Box<Expr> {
    Box::new(Expr {
        inner: vortex::expr::select(
            fields.into_iter().map(FieldName::from).collect::<Vec<_>>(),
            child.inner,
        ),
    })
}

/*
 * FixedSizeBinary <-> FixedSizeList<u8> conversion utilities
 *
 * Vortex doesn't support Arrow FixedSizeBinary type directly.
 * We convert FixedSizeBinary(N) <-> FixedSizeList<u8, N> transparently.
 * Both types have identical memory layout, enabling zero-copy conversion.
 */

#[derive(Clone)]
enum VortexArrayConversion {
    FixedSizeBinary {
        converted_type: DataType,
    },
    List {
        converted_type: DataType,
        child: Box<VortexArrayConversion>,
    },
    Struct {
        converted_type: DataType,
        children: Vec<Option<VortexArrayConversion>>,
    },
}

impl VortexArrayConversion {
    fn converted_type(&self) -> &DataType {
        match self {
            Self::FixedSizeBinary { converted_type }
            | Self::List { converted_type, .. }
            | Self::Struct { converted_type, .. } => converted_type,
        }
    }
}

struct VortexSchemaConversion {
    schema: Schema,
    fields: Vec<Option<VortexArrayConversion>>,
}

fn convert_field_for_vortex(
    field: &Field,
) -> Result<Option<(Arc<Field>, VortexArrayConversion)>, ArrowError> {
    let Some(conversion) = build_vortex_array_conversion(field.data_type())? else {
        return Ok(None);
    };
    Ok(Some((
        Arc::new(
            field
                .clone()
                .with_data_type(conversion.converted_type().clone()),
        ),
        conversion,
    )))
}

fn build_vortex_array_conversion(
    dt: &DataType,
) -> Result<Option<VortexArrayConversion>, ArrowError> {
    match dt {
        DataType::FixedSizeBinary(byte_width) => Ok(Some(VortexArrayConversion::FixedSizeBinary {
            converted_type: DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, false)),
                *byte_width,
            ),
        })),
        DataType::List(field) => {
            Ok(
                convert_field_for_vortex(field)?.map(|(field, child)| {
                    VortexArrayConversion::List {
                        converted_type: DataType::List(field),
                        child: Box::new(child),
                    }
                }),
            )
        }
        DataType::LargeList(field) => {
            Ok(
                convert_field_for_vortex(field)?.map(|(field, child)| {
                    VortexArrayConversion::List {
                        converted_type: DataType::LargeList(field),
                        child: Box::new(child),
                    }
                }),
            )
        }
        DataType::ListView(field) => {
            Ok(
                convert_field_for_vortex(field)?.map(|(field, child)| {
                    VortexArrayConversion::List {
                        converted_type: DataType::ListView(field),
                        child: Box::new(child),
                    }
                }),
            )
        }
        DataType::LargeListView(field) => Ok(convert_field_for_vortex(field)?.map(
            |(field, child)| VortexArrayConversion::List {
                converted_type: DataType::LargeListView(field),
                child: Box::new(child),
            },
        )),
        DataType::FixedSizeList(field, list_size) => Ok(convert_field_for_vortex(field)?.map(
            |(field, child)| VortexArrayConversion::List {
                converted_type: DataType::FixedSizeList(field, *list_size),
                child: Box::new(child),
            },
        )),
        DataType::Struct(fields) => {
            let mut changed = false;
            let mut child_conversions = Vec::with_capacity(fields.len());
            let mut converted_fields = Vec::with_capacity(fields.len());
            for field in fields {
                match convert_field_for_vortex(field)? {
                    Some((converted_field, conversion)) => {
                        changed = true;
                        child_conversions.push(Some(conversion));
                        converted_fields.push(converted_field);
                    }
                    None => {
                        child_conversions.push(None);
                        converted_fields.push(field.clone());
                    }
                }
            }
            if changed {
                Ok(Some(VortexArrayConversion::Struct {
                    converted_type: DataType::Struct(converted_fields.into()),
                    children: child_conversions,
                }))
            } else {
                Ok(None)
            }
        }
        DataType::Dictionary(_, _) if contains_fixed_size_binary(dt) => {
            Err(unsupported_container_error(
                "Dictionary",
                "FixedSizeBinary nested inside Dictionary is not supported by the Vortex bridge conversion",
            ))
        }
        DataType::Map(_, _) if contains_fixed_size_binary(dt) => Err(unsupported_container_error(
            "Map",
            "FixedSizeBinary nested inside Map is not supported by the Vortex bridge conversion",
        )),
        DataType::Union(_, _) if contains_fixed_size_binary(dt) => {
            Err(unsupported_container_error(
                "Union",
                "FixedSizeBinary nested inside Union is not supported by the Vortex bridge conversion",
            ))
        }
        DataType::RunEndEncoded(_, _) if contains_fixed_size_binary(dt) => {
            Err(unsupported_container_error(
                "RunEndEncoded",
                "FixedSizeBinary nested inside RunEndEncoded is not supported by the Vortex bridge conversion",
            ))
        }
        _ => Ok(None),
    }
}

fn contains_fixed_size_binary(dt: &DataType) -> bool {
    match dt {
        DataType::FixedSizeBinary(_) => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _) => contains_fixed_size_binary(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| contains_fixed_size_binary(field.data_type())),
        DataType::Dictionary(_, value_type) => contains_fixed_size_binary(value_type),
        DataType::Map(field, _) => contains_fixed_size_binary(field.data_type()),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| contains_fixed_size_binary(field.data_type())),
        DataType::RunEndEncoded(run_ends, values) => {
            contains_fixed_size_binary(run_ends.data_type())
                || contains_fixed_size_binary(values.data_type())
        }
        _ => false,
    }
}

fn unsupported_container_error(container: &str, message: &str) -> ArrowError {
    arrow_conversion_error(format!("{container} conversion is unsupported: {message}"))
}

/// Convert schema: replace FixedSizeBinary with FixedSizeList<u8>
fn convert_schema_for_vortex(
    schema: &Schema,
) -> Result<Option<VortexSchemaConversion>, ArrowError> {
    let mut changed = false;
    let mut field_conversions = Vec::with_capacity(schema.fields().len());
    let mut new_fields = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        match convert_field_for_vortex(field)? {
            Some((converted_field, conversion)) => {
                changed = true;
                field_conversions.push(Some(conversion));
                new_fields.push(converted_field);
            }
            None => {
                field_conversions.push(None);
                new_fields.push(field.clone());
            }
        }
    }

    if changed {
        Ok(Some(VortexSchemaConversion {
            schema: Schema::new_with_metadata(new_fields, schema.metadata().clone()),
            fields: field_conversions,
        }))
    } else {
        Ok(None)
    }
}

fn arrow_conversion_error(message: impl Into<String>) -> ArrowError {
    ArrowError::InvalidArgumentError(message.into())
}

/// Convert FixedSizeBinary array to FixedSizeList<u8> array (zero-copy)
fn convert_fixed_size_binary_to_list(
    array: &FixedSizeBinaryArray,
) -> Result<ArrowArrayRef, ArrowError> {
    let byte_width = array.value_length();
    if byte_width <= 0 {
        return Err(arrow_conversion_error(format!(
            "FixedSizeBinary byte width must be positive, got {byte_width}"
        )));
    }

    // Get the underlying data buffer directly (zero-copy via Arc)
    let data = array.to_data();
    let values_buffer = data.buffers().first().cloned().ok_or_else(|| {
        arrow_conversion_error("FixedSizeBinary array is missing its values buffer")
    })?;
    let values_offset = data.offset() * byte_width as usize;

    // Create UInt8Array from the buffer directly (zero-copy)
    let child_data = ArrayData::builder(DataType::UInt8)
        .len(array.len() * byte_width as usize)
        .offset(values_offset)
        .add_buffer(values_buffer)
        .build()?;
    let child_array = UInt8Array::from(child_data);

    // Create FixedSizeList array
    let list_field = Arc::new(Field::new("item", DataType::UInt8, false));
    let nulls = array.nulls().cloned();

    Ok(Arc::new(FixedSizeListArray::try_new(
        list_field,
        byte_width,
        Arc::new(child_array),
        nulls,
    )?))
}

/// Convert FixedSizeList<u8> array to FixedSizeBinary array (zero-copy)
fn convert_list_to_fixed_size_binary(
    array: &FixedSizeListArray,
    byte_width: i32,
) -> Result<ArrowArrayRef, ArrowError> {
    if byte_width <= 0 {
        return Err(arrow_conversion_error(format!(
            "FixedSizeBinary byte width must be positive, got {byte_width}"
        )));
    }
    if array.value_length() != byte_width {
        return Err(arrow_conversion_error(format!(
            "FixedSizeList<u8> value width {} does not match target FixedSizeBinary width {}",
            array.value_length(),
            byte_width
        )));
    }

    let values = array.values();

    // Get the u8 child array
    let u8_array = values
        .as_any()
        .downcast_ref::<UInt8Array>()
        .ok_or_else(|| arrow_conversion_error("Expected UInt8 child array"))?;

    // Milvus only creates this FixedSizeList<u8> as a bridge representation for
    // FixedSizeBinary, whose nullability is row-level. Byte-level child nulls
    // cannot be represented when converting back to FixedSizeBinary.
    if u8_array.nulls().is_some() {
        return Err(arrow_conversion_error(format!(
            "FixedSizeList<u8> child UInt8 array must not contain byte-level nulls when converting to FixedSizeBinary; null_count={}",
            u8_array.null_count()
        )));
    }

    // Get the underlying buffer directly (zero-copy via Arc)
    let u8_data = u8_array.to_data();
    let values_buffer =
        u8_data.buffers().first().cloned().ok_or_else(|| {
            arrow_conversion_error("UInt8 child array is missing its values buffer")
        })?;
    let byte_width_usize = byte_width as usize;
    if u8_data.offset() % byte_width_usize != 0 {
        return Err(arrow_conversion_error(format!(
            "FixedSizeList<u8> child offset {} must align to FixedSizeBinary width {}",
            u8_data.offset(),
            byte_width
        )));
    }
    let values_offset = array.offset() + u8_data.offset() / byte_width_usize;

    // Build FixedSizeBinaryArray from the buffer directly (zero-copy)
    let fsb_data = ArrayData::builder(DataType::FixedSizeBinary(byte_width))
        .len(array.len())
        .offset(values_offset)
        .add_buffer(values_buffer)
        .nulls(array.nulls().cloned())
        .build()?;
    Ok(Arc::new(FixedSizeBinaryArray::from(fsb_data)))
}

fn rebuild_array_with_children(
    array: &ArrowArrayRef,
    data_type: DataType,
    child_data: Vec<ArrayData>,
    context: &str,
) -> Result<ArrowArrayRef, ArrowError> {
    let data = array.to_data();
    let converted_data = data
        .into_builder()
        .data_type(data_type)
        .child_data(child_data)
        .build()
        .map_err(|e| arrow_conversion_error(format!("{context}: {e}")))?;
    Ok(make_array(converted_data))
}

fn apply_vortex_array_conversion(
    array: &ArrowArrayRef,
    conversion: &VortexArrayConversion,
) -> Result<ArrowArrayRef, ArrowError> {
    match conversion {
        VortexArrayConversion::FixedSizeBinary { .. } => {
            let fsb_array = array
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .ok_or_else(|| arrow_conversion_error("Expected FixedSizeBinaryArray"))?;
            convert_fixed_size_binary_to_list(fsb_array)
        }
        VortexArrayConversion::List {
            converted_type,
            child,
        } => {
            let data = array.to_data();
            let child_data = data.child_data();
            if child_data.len() != 1 {
                return Err(arrow_conversion_error(format!(
                    "Expected one child array for {}, got {}",
                    array.data_type(),
                    child_data.len()
                )));
            }
            let child_array = make_array(child_data[0].clone());
            let converted_child = apply_vortex_array_conversion(&child_array, child)?;
            rebuild_array_with_children(
                array,
                converted_type.clone(),
                vec![converted_child.to_data()],
                "Failed to build Arrow nested array converted for Vortex",
            )
        }
        VortexArrayConversion::Struct {
            converted_type,
            children,
        } => {
            let data = array.to_data();
            let child_data = data.child_data();
            if child_data.len() != children.len() {
                return Err(arrow_conversion_error(format!(
                    "Struct child count mismatch for {}: array has {}, conversion expects {}",
                    array.data_type(),
                    child_data.len(),
                    children.len()
                )));
            }

            let mut converted_children = Vec::with_capacity(child_data.len());
            for (child, child_conversion) in child_data.iter().zip(children.iter()) {
                match child_conversion {
                    Some(child_conversion) => {
                        let child_array = make_array(child.clone());
                        converted_children.push(
                            apply_vortex_array_conversion(&child_array, child_conversion)?
                                .to_data(),
                        );
                    }
                    None => {
                        converted_children.push(child.clone());
                    }
                }
            }
            rebuild_array_with_children(
                array,
                converted_type.clone(),
                converted_children,
                "Failed to build Arrow struct array converted for Vortex",
            )
        }
    }
}

fn apply_arrow_array_conversion(
    array: &ArrowArrayRef,
    target_type: &DataType,
    conversion: &VortexArrayConversion,
) -> Result<ArrowArrayRef, ArrowError> {
    match conversion {
        VortexArrayConversion::FixedSizeBinary { .. } => {
            let DataType::FixedSizeBinary(byte_width) = target_type else {
                return Err(arrow_conversion_error(format!(
                    "Expected FixedSizeBinary target type for read-back conversion, got {target_type}"
                )));
            };
            let fsl_array = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| arrow_conversion_error("Expected FixedSizeListArray"))?;
            convert_list_to_fixed_size_binary(fsl_array, *byte_width)
        }
        VortexArrayConversion::List { child, .. } => {
            let data = array.to_data();
            let child_data = data.child_data();
            if child_data.len() != 1 {
                return Err(arrow_conversion_error(format!(
                    "Expected one child array for {}, got {}",
                    target_type,
                    child_data.len()
                )));
            }
            let child_array = make_array(child_data[0].clone());
            let target_child_type = match target_type {
                DataType::List(field)
                | DataType::LargeList(field)
                | DataType::ListView(field)
                | DataType::LargeListView(field)
                | DataType::FixedSizeList(field, _) => field.data_type(),
                _ => {
                    return Err(arrow_conversion_error(format!(
                        "Expected list target type for read-back conversion, got {target_type}"
                    )));
                }
            };
            let converted_child =
                apply_arrow_array_conversion(&child_array, target_child_type, child)?;
            rebuild_array_with_children(
                array,
                target_type.clone(),
                vec![converted_child.to_data()],
                "Failed to build Arrow nested array converted from Vortex",
            )
        }
        VortexArrayConversion::Struct { children, .. } => {
            let DataType::Struct(fields) = target_type else {
                return Err(arrow_conversion_error(format!(
                    "Expected struct target type for read-back conversion, got {target_type}"
                )));
            };
            let data = array.to_data();
            let child_data = data.child_data();
            if child_data.len() != fields.len() {
                return Err(arrow_conversion_error(format!(
                    "Struct child count mismatch for read-back conversion: array has {}, target schema expects {} ({})",
                    child_data.len(),
                    fields.len(),
                    target_type
                )));
            }
            if child_data.len() != children.len() {
                return Err(arrow_conversion_error(format!(
                    "Struct child count mismatch for read-back conversion plan: array has {}, conversion expects {}",
                    child_data.len(),
                    children.len()
                )));
            }

            let mut converted_children = Vec::with_capacity(child_data.len());
            for ((child, field), child_conversion) in
                child_data.iter().zip(fields.iter()).zip(children.iter())
            {
                match child_conversion {
                    Some(child_conversion) => {
                        let child_array = make_array(child.clone());
                        converted_children.push(
                            apply_arrow_array_conversion(
                                &child_array,
                                field.data_type(),
                                child_conversion,
                            )?
                            .to_data(),
                        );
                    }
                    None => converted_children.push(child.clone()),
                }
            }
            rebuild_array_with_children(
                array,
                target_type.clone(),
                converted_children,
                "Failed to build Arrow struct array converted from Vortex",
            )
        }
    }
}

/// Convert RecordBatch: replace FixedSizeList<u8> columns with FixedSizeBinary
/// based on the original schema that specifies FixedSizeBinary
fn convert_record_batch_from_vortex(
    batch: &RecordBatch,
    original_schema: &Schema,
    conversion: &VortexSchemaConversion,
) -> Result<RecordBatch, ArrowError> {
    if batch.num_columns() != original_schema.fields().len() {
        return Err(arrow_conversion_error(format!(
            "RecordBatch column count mismatch for read-back conversion: batch has {}, original schema expects {}",
            batch.num_columns(),
            original_schema.fields().len()
        )));
    }
    if batch.num_columns() != conversion.fields.len() {
        return Err(arrow_conversion_error(format!(
            "RecordBatch column count mismatch for read-back conversion plan: batch has {}, conversion expects {}",
            batch.num_columns(),
            conversion.fields.len()
        )));
    }

    let mut new_columns = Vec::with_capacity(batch.num_columns());
    for ((col, orig_field), field_conversion) in batch
        .columns()
        .iter()
        .zip(original_schema.fields().iter())
        .zip(conversion.fields.iter())
    {
        match field_conversion {
            Some(field_conversion) => {
                new_columns.push(apply_arrow_array_conversion(
                    col,
                    orig_field.data_type(),
                    field_conversion,
                )?);
            }
            None => new_columns.push(col.clone()),
        }
    }

    Ok(RecordBatch::try_new(
        Arc::new(original_schema.clone()),
        new_columns,
    )?)
}

/// Convert StructArray: replace FixedSizeBinary columns with FixedSizeList<u8>
fn convert_struct_array_for_vortex(
    struct_array: &StructArray,
    conversion: &VortexSchemaConversion,
) -> Result<StructArray, ArrowError> {
    let array = Arc::new(struct_array.clone()) as ArrowArrayRef;
    let root_conversion = VortexArrayConversion::Struct {
        converted_type: DataType::Struct(conversion.schema.fields().clone()),
        children: conversion.fields.clone(),
    };
    Ok(apply_vortex_array_conversion(&array, &root_conversion)?
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| arrow_conversion_error("Expected converted StructArray"))?
        .clone())
}

/*
 * writer
 */

pub const VORTEX_BASIC_STATS: &[Stat] = &[
    Stat::Min,
    Stat::Max,
    Stat::Sum,
    Stat::NullCount,
    Stat::NaNCount,
    Stat::UncompressedSizeInBytes,
];

pub const VORTEX_NON_STATS: &[Stat] = &[Stat::UncompressedSizeInBytes];

const VORTEX_FORMAT_V2: u32 = 2;

/// Per-value Zstd level 3 compression scheme for UTF-8 columns.
///
/// Keeps each value in its own Zstd frame (`values_per_frame = 1`, no dict) so
/// sparse row takes decompress only the requested rows instead of an entire
/// 8192-value frame. This is purely a writer selection policy; it emits the
/// standard Vortex Zstd encoding and requires no custom decoder.
#[derive(Debug, Copy, Clone)]
pub(crate) struct StringZstdScheme;

impl Scheme for StringZstdScheme {
    fn scheme_name(&self) -> &'static str {
        "milvus.string.zstd"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // Registered as the sole UTF-8 scheme when Zstd is enabled. Always run a
        // single ZSTD pass directly without sampling; CascadingCompressor still
        // keeps the uncompressed input if compression would expand it.
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compacted = data.array_as_varbinview().into_owned().compact_buffers()?;
        Ok(Zstd::from_var_bin_view_without_dict(&compacted, 3, 1, exec_ctx)?.into_array())
    }
}

/// Cross-row Zstd level 3 compression scheme for UTF-8 columns in whole-shard
/// bundles (`values_per_frame = 8192`, no dict). Emits the standard Vortex Zstd
/// encoding so any standard Vortex reader can decode it.
#[derive(Debug, Copy, Clone)]
struct BundleStringZstdScheme;

impl Scheme for BundleStringZstdScheme {
    fn scheme_name(&self) -> &'static str {
        "milvus.bundle.string.zstd"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compacted = data.array_as_varbinview().into_owned().compact_buffers()?;
        Ok(Zstd::from_var_bin_view_without_dict(&compacted, 3, 8192, exec_ctx)?.into_array())
    }
}

/// Cross-row Zstd level 3 compression scheme for Binary columns in whole-shard
/// bundles (`values_per_frame = 8192`, no dict).
#[derive(Debug, Copy, Clone)]
struct BundleBinaryZstdScheme;

impl Scheme for BundleBinaryZstdScheme {
    fn scheme_name(&self) -> &'static str {
        "milvus.bundle.binary.zstd"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_binary()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compacted = data.array_as_varbinview().into_owned().compact_buffers()?;
        Ok(Zstd::from_var_bin_view_without_dict(&compacted, 3, 8192, exec_ctx)?.into_array())
    }
}

fn bundle_compressor() -> BtrBlocksCompressor {
    BtrBlocksCompressorBuilder::default()
        .exclude_schemes([
            ALPRDScheme.id(),
            StringDictScheme.id(),
            FSSTScheme.id(),
            StringConstantScheme.id(),
            NullDominatedSparseScheme.id(),
            BinaryDictScheme.id(),
            BinaryConstantScheme.id(),
        ])
        .with_new_scheme(&BundleStringZstdScheme)
        .with_new_scheme(&BundleBinaryZstdScheme)
        .build()
}

pub(crate) struct VortexBufferWriter {
    dtype: Option<RustDType>,
    chunks: Vec<ArrayRef>,
    compressed_bytes: u64,
    compressor: BtrBlocksCompressor,
}

pub(crate) fn open_buffer_writer() -> Box<VortexBufferWriter> {
    Box::new(VortexBufferWriter {
        dtype: None,
        chunks: Vec::new(),
        compressed_bytes: 0,
        compressor: bundle_compressor(),
    })
}

impl VortexBufferWriter {
    pub(crate) unsafe fn push(&mut self, in_schema: *mut u8, in_array: *mut u8) -> Result<u64> {
        catch_ffi_panic("VortexBufferWriter::push", || {
            let ffi_array = unsafe { FFI_ArrowArray::from_raw(in_array as *mut FFI_ArrowArray) };
            let ffi_schema =
                unsafe { FFI_ArrowSchema::from_raw(in_schema as *mut FFI_ArrowSchema) };
            let arrow_schema = Schema::try_from(&ffi_schema)?;
            let arrow_struct = StructArray::from(
                unsafe { arrow_array::ffi::from_ffi(ffi_array, &ffi_schema) }
                    .map_err(VortexError::from)?,
            );
            let vortex_schema = RustDType::from_arrow(&arrow_schema);
            match &self.dtype {
                Some(existing) if existing != &vortex_schema => {
                    bail!("VortexBufferWriter schema mismatch");
                }
                None => self.dtype = Some(vortex_schema),
                _ => {}
            }
            if arrow_struct.len() == 0 {
                return Ok(0);
            }

            let mut exec_ctx = VORTEX_SESSION.create_execution_ctx();
            let vortex_array = ArrayRef::from_arrow(&arrow_struct, false)?;
            let struct_array = vortex_array.execute::<VortexStructArray>(&mut exec_ctx)?;
            let names = struct_array.names().clone();
            let len = struct_array.len();
            let mut compressed_fields = Vec::with_capacity(names.len());
            let mut chunk_bytes = 0u64;
            for field in struct_array.iter_unmasked_fields() {
                let compressed = self.compressor.compress(field, &mut exec_ctx)?;
                chunk_bytes = chunk_bytes.saturating_add(compressed.nbytes() as u64);
                compressed_fields.push(compressed);
            }
            let compressed_struct =
                VortexStructArray::try_new(names, compressed_fields, len, Validity::NonNullable)?
                    .into_array();
            self.chunks.push(compressed_struct);
            self.compressed_bytes = self.compressed_bytes.saturating_add(chunk_bytes);
            Ok(chunk_bytes)
        })
    }

    pub(crate) fn compressed_bytes(&self) -> u64 {
        self.compressed_bytes
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<u8>> {
        catch_ffi_panic("VortexBufferWriter::finish", || {
            let dtype = self
                .dtype
                .take()
                .ok_or_else(|| anyhow!("Cannot finish empty VortexBufferWriter"))?;
            let chunks = std::mem::take(&mut self.chunks);
            let estimated = self.compressed_bytes as usize;
            self.compressed_bytes = 0;

            ensure_not_in_tokio_runtime("VortexBufferWriter::finish")?;
            let flat = FlatLayoutStrategy::default();
            let chunked = Arc::new(ChunkedLayoutStrategy::new(flat.clone()));
            let validity = Arc::new(CollectStrategy::new(flat));
            let strategy = Arc::new(TableStrategy::new(validity, chunked));

            let mut out = Vec::with_capacity(estimated.saturating_add(4096));
            let stream =
                ArrayStreamAdapter::new(dtype, futures::stream::iter(chunks.into_iter().map(Ok)));
            VORTEX_RT
                .block_on(
                    VORTEX_SESSION
                        .write_options()
                        .with_strategy(strategy)
                        .with_file_statistics(vec![])
                        .write(&mut out, stream),
                )
                .map_err(VortexError::from)?;
            Ok(out)
        })
    }
}

pub(crate) unsafe fn read_vortex_buffer(
    bytes: &[u8],
    expected_schema: *mut u8,
    out_stream: *mut u8,
) -> Result<()> {
    catch_ffi_panic("read_vortex_buffer", || {
        let ffi_schema =
            unsafe { FFI_ArrowSchema::from_raw(expected_schema as *mut FFI_ArrowSchema) };
        let arrow_schema = Schema::try_from(&ffi_schema)?;
        let expected_dtype = RustDType::from_arrow(&arrow_schema);

        let file = VORTEX_SESSION
            .open_options()
            .open_buffer(ByteBuffer::copy_from(bytes))
            .map_err(VortexError::from)?;
        if file.dtype() != &expected_dtype {
            bail!(
                "Unexpected vortex buffer schema: expected {:?}, got {:?}",
                expected_dtype,
                file.dtype()
            );
        }

        ensure_not_in_tokio_runtime("read_vortex_buffer")?;
        let data_type = DataType::Struct(arrow_schema.fields().clone());
        let scan = file
            .scan()?
            .map(move |chunk| {
                let target = Field::new("", data_type.clone(), chunk.dtype().is_nullable());
                let mut ctx = VORTEX_SESSION.create_execution_ctx();
                let arrow = VORTEX_SESSION
                    .arrow()
                    .execute_arrow(chunk, Some(&target), &mut ctx)?;
                Ok(RecordBatch::from(arrow.as_struct().clone()))
            })
            .prepare()?;
        let mut batches = Vec::new();
        for batch in VORTEX_RT.block_on_stream(scan.execute_stream(None)?) {
            batches.push(batch.map_err(VortexError::from)?);
        }
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(VecBatchReader {
            schema: Arc::new(arrow_schema),
            batches: batches.into_iter(),
        });
        let stream = FFI_ArrowArrayStream::new(reader);
        unsafe { std::ptr::write(out_stream as *mut FFI_ArrowArrayStream, stream) };
        Ok(())
    })
}

pub(crate) struct VortexWriter {
    pub fswrapper_ptr: *mut u8,
    pub path: String,
    pub inner_writer: Option<Writer<'static>>,
    pub writer_handle: Option<ObjectStoreWriterHandle>,
    pub enable_stats: bool,
    pub format_version: u32,
    pub row_group_max_size: u64,
    pub enable_zstd: bool,
    encryption: Option<FileEncryption>,
}

fn ensure_not_in_tokio_runtime(op: &str) -> Result<()> {
    if tokio::runtime::Handle::try_current().is_ok() {
        bail!("Cannot synchronously invoke {op} from within an active Tokio runtime");
    }
    Ok(())
}

fn build_vortex_write_options(
    enable_stats: bool,
    format_version: u32,
    row_group_max_size: u64,
    enable_zstd: bool,
    encryption: Option<FileEncryption>,
) -> VortexWriteOptions {
    let stats_options = if enable_stats {
        VORTEX_BASIC_STATS.to_vec()
    } else {
        VORTEX_NON_STATS.to_vec()
    };
    let strategy = if format_version == VORTEX_FORMAT_V2 {
        build_row_group_strategy(
            row_group_max_size,
            enable_stats,
            Arc::<[Stat]>::from(stats_options.clone()),
            enable_zstd,
        )
    } else {
        // Preserve the original V1 layout strategy.
        WriteStrategyBuilder::default()
            .with_inline_array_node(true)
            .build()
    };
    let mut options = VortexWriteOptions::new(VORTEX_SESSION.clone())
        .with_file_statistics(stats_options)
        .with_strategy(strategy);
    if let Some(enc) = encryption {
        options = options.with_encryption(enc);
    }
    options
}

pub(crate) unsafe fn open_writer(
    fswrapper_ptr: *mut u8,
    path: &str,
    enable_stats: bool,
    format_version: u32,
    row_group_max_size: u64,
    enable_zstd: bool,
    enc_enable: bool,
    raw_key: &[u8],
    enc_meta: &[u8],
    enc_algorithm: &str,
) -> Result<Box<VortexWriter>, Box<dyn std::error::Error>> {
    if format_version == VORTEX_FORMAT_V2 && row_group_max_size == 0 {
        return Err("format_version=V2 requires row_group_max_size > 0".into());
    }
    let encryption = if enc_enable {
        let algorithm = match enc_algorithm {
            "AES_GCM_V1" => EncryptionAlgorithm::AesGcm,
            "AES_GCM_CTR_V1" => EncryptionAlgorithm::MilvusAesGcmCtr,
            other => {
                return Err(format!("Unsupported Vortex encryption algorithm: {other}").into());
            }
        };
        let enc = FileEncryption::new(KeyConfig::new(
            EncryptionKey::try_from_slice(raw_key)?,
            enc_meta.to_vec(),
        ))
        .with_algorithm(algorithm);
        build_vortex_write_options(
            enable_stats,
            format_version,
            row_group_max_size,
            enable_zstd,
            Some(enc.clone()),
        )
        .validate_encryption()?;
        Some(enc)
    } else {
        None
    };
    Ok(Box::new(VortexWriter {
        fswrapper_ptr,
        path: path.to_string(),
        inner_writer: None,
        writer_handle: None,
        enable_stats,
        format_version,
        row_group_max_size,
        enable_zstd,
        encryption,
    }))
}

impl VortexWriter {
    pub(crate) unsafe fn write(&mut self, in_schema: *mut u8, in_array: *mut u8) -> Result<()> {
        let ffi_array = unsafe { FFI_ArrowArray::from_raw(in_array as *mut FFI_ArrowArray) };

        let ffi_schema = unsafe { FFI_ArrowSchema::from_raw(in_schema as *mut FFI_ArrowSchema) };
        let arrow_schema = Schema::try_from(&ffi_schema)?;

        let arrow_array_data = arrow_array::array::StructArray::from(
            unsafe { arrow_array::ffi::from_ffi(ffi_array, &ffi_schema) }
                .map_err(|e| VortexError::from(e))?,
        );

        let (converted_schema, converted_array) = if let Some(conversion) =
            convert_schema_for_vortex(&arrow_schema)?
        {
            let converted_array = convert_struct_array_for_vortex(&arrow_array_data, &conversion)?;
            (conversion.schema, converted_array)
        } else {
            (arrow_schema, arrow_array_data)
        };
        let vortex_schema = RustDType::from_arrow(&converted_schema);

        // lazy init the inner_writer
        if self.inner_writer.is_none() {
            let (objw, writer_handle) = ObjectStoreWriterCpp::new(
                self.fswrapper_ptr as *mut c_void,
                &self.path,
                VORTEX_RT.handle(),
            )
            .map_err(|e| VortexError::from(e))?;
            self.writer_handle = Some(writer_handle);

            let options = build_vortex_write_options(
                self.enable_stats,
                self.format_version,
                self.row_group_max_size,
                self.enable_zstd,
                self.encryption.clone(),
            );
            self.inner_writer = Some(options.writer(objw, vortex_schema));
        }
        ensure_not_in_tokio_runtime("VortexWriter::write")?;
        let mut inner_writer = self.inner_writer.take().unwrap();

        let converted_array = ArrayRef::from_arrow(&converted_array, false)?;
        VORTEX_RT
            .block_on(inner_writer.push(converted_array))
            .map_err(|e| Box::new(VortexError::from(e)))?;

        self.inner_writer = Some(inner_writer);
        Ok(())
    }

    pub(crate) unsafe fn flush(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(writer_handle) = self.writer_handle.as_ref() {
            ensure_not_in_tokio_runtime("VortexWriter::flush")?;
            VORTEX_RT
                .block_on(writer_handle.flush())
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn close(
        &mut self,
    ) -> Result<crate::vortex_ffi::VortexWriteSummary, Box<dyn std::error::Error>> {
        if let Some(w) = self.inner_writer.take() {
            ensure_not_in_tokio_runtime("VortexWriter::close")?;
            let summary = VORTEX_RT
                .block_on(w.finish())
                .map_err(|e| Box::new(VortexError::from(e)) as Box<dyn std::error::Error>)?;
            if let Some(writer_handle) = self.writer_handle.take() {
                VORTEX_RT
                    .block_on(writer_handle.close())
                    .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
            }
            let file_size = summary.size();

            let footer = summary.footer();
            let footer_start = footer_start_from_segments(footer.segment_map())
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;

            if footer_start > file_size {
                return Err(Box::new(vortex::error::vortex_err!(
                    "Vortex footer start {} exceeds file size {}",
                    footer_start,
                    file_size
                )));
            }

            // The Milvus V2 writer places the ZoneMap segments before the footer.
            // Include them in the tail read hint so the initial read caches them.
            let mut tail_start = footer_start;
            let root = unwrap_data_layout(footer.layout())?;
            if root.encoding_id().as_ref() == LAYOUT_ID {
                let mut zones = Vec::new();
                collect_layout_segment_ids(&root.child(1)?, &mut zones)?;
                for segment_id in zones {
                    tail_start = tail_start.min(footer.segment_map()[segment_id].offset);
                }
            }
            let tail_size = file_size - tail_start;
            let eof_size = vortex::file::EOF_SIZE as u64;
            if tail_size < eof_size {
                return Err(Box::new(vortex::error::vortex_err!(
                    "Vortex footer tail size {} is smaller than EOF size {}",
                    tail_size,
                    eof_size
                )));
            }
            let footer_size = tail_size - eof_size;

            return Ok(crate::vortex_ffi::VortexWriteSummary {
                file_size,
                footer_size,
            });
        }
        Ok(crate::vortex_ffi::VortexWriteSummary {
            file_size: 0,
            footer_size: 0,
        })
    }
}

pub(crate) struct VortexFile {
    inner: vortex::file::VortexFile,
    resolved_key: Option<Arc<EncryptionKey>>,
    read_source: Arc<ObjectStoreReadSourceCpp>,
    default_window: CoalescingWindowKey,
    views_by_window: Mutex<HashMap<CoalescingWindowKey, vortex::file::VortexFile>>,
    split_lengths: OnceCell<Box<[u64]>>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct CoalescingWindowKey {
    distance: u64,
    max_size: u64,
}

impl CoalescingWindowKey {
    fn from_ffi(window: &crate::vortex_ffi::CoalescingWindow) -> Self {
        Self {
            distance: window.distance,
            max_size: window.max_size,
        }
    }
}

fn to_vortex_coalesce_window(
    window: &crate::vortex_ffi::CoalescingWindow,
) -> vortex::io::CoalesceConfig {
    vortex::io::CoalesceConfig {
        distance: window.distance,
        max_size: window.max_size,
    }
}

fn default_ffi_coalescing_window() -> crate::vortex_ffi::CoalescingWindow {
    crate::vortex_ffi::CoalescingWindow {
        distance: crate::filesystem_c::DEFAULT_COALESCING_WINDOW.distance,
        max_size: crate::filesystem_c::DEFAULT_COALESCING_WINDOW.max_size,
    }
}

pub(crate) fn vortex_eof_size() -> u64 {
    vortex::file::EOF_SIZE as u64
}

pub(crate) fn vortex_required_footer_tail_size(tail_bytes: &[u8], file_size: u64) -> Result<u64> {
    let eof_size = vortex::file::EOF_SIZE;
    if tail_bytes.len() < eof_size {
        bail!(
            "Vortex tail read of {} bytes is smaller than EOF size {}",
            tail_bytes.len(),
            eof_size
        );
    }
    if tail_bytes.len() as u64 > file_size {
        bail!(
            "Vortex tail read of {} bytes exceeds file size {}",
            tail_bytes.len(),
            file_size
        );
    }

    let eof_loc = tail_bytes.len() - eof_size;
    if tail_bytes[eof_loc + 4..] != vortex::file::MAGIC_BYTES {
        bail!("Malformed Vortex file: invalid magic bytes");
    }
    let version = u16::from_le_bytes([tail_bytes[eof_loc], tail_bytes[eof_loc + 1]]);
    if version != vortex::file::VERSION {
        bail!("Malformed Vortex file: unsupported version {version}");
    }
    let ps_size = u16::from_le_bytes([tail_bytes[eof_loc + 2], tail_bytes[eof_loc + 3]]) as usize;
    if ps_size > usize::from(vortex::file::MAX_POSTSCRIPT_SIZE) {
        bail!("Vortex postscript exceeds maximum size");
    }
    let ps_tail_size = (ps_size + eof_size) as u64;
    if ps_tail_size > file_size {
        bail!(
            "Vortex postscript tail size {} exceeds file size {}",
            ps_tail_size,
            file_size
        );
    }
    if tail_bytes.len() < ps_size + eof_size {
        return Ok(ps_tail_size);
    }

    struct ProbeKeyRetriever;
    #[async_trait::async_trait]
    impl KeyRetriever for ProbeKeyRetriever {
        async fn retrieve_key(&self, _: &[u8]) -> VortexResult<EncryptionKey> {
            Err(vortex_err!("Probe key retriever should not be invoked"))
        }
    }

    let mut deserializer = vortex::file::Footer::deserializer(
        vortex::buffer::ByteBuffer::copy_from(tail_bytes),
        VORTEX_SESSION.clone(),
    )
    .with_size(file_size)
    .with_decryption(
        FileDecryption::new(Arc::new(ProbeKeyRetriever)).with_plaintext_files_allowed(),
    );

    match deserializer.deserialize()? {
        vortex::file::DeserializeStep::NeedMoreData { offset, .. } => {
            if offset < VORTEX_HEADER_SIZE {
                bail!(
                    "Vortex footer offset {offset} overlaps file header ({VORTEX_HEADER_SIZE} bytes)"
                );
            }
            if offset > file_size {
                bail!("Vortex footer offset {offset} exceeds file size {file_size}");
            }
            Ok(file_size - offset)
        }
        vortex::file::DeserializeStep::NeedKeys | vortex::file::DeserializeStep::Done(_) => {
            Ok(tail_bytes.len() as u64)
        }
        vortex::file::DeserializeStep::NeedFileSize => {
            bail!("Unexpected Vortex footer NeedFileSize step")
        }
    }
}

fn zone_map_statistics_batch(zones: &StructArray) -> Result<RecordBatch> {
    let mut columns = zones.columns().to_vec();
    for column in &mut columns {
        let zone = column.as_struct();
        let bounds = [Stat::Min, Stat::Max].map(|stat| zone.fields().find(stat.name()));
        if !bounds
            .iter()
            .flatten()
            .any(|(_, field)| field.data_type().is_floating())
        {
            continue;
        }

        // Vortex excludes NaNs from its bounds. Its comparisons use a total order.
        let nan_counts = zone
            .column_by_name(Stat::NaNCount.name())
            .and_then(|counts| counts.as_any().downcast_ref::<UInt64Array>());
        let mask: BooleanArray = (0..zone.len())
            .map(|row| {
                nan_counts.is_none_or(|counts| counts.is_null(row) || counts.value(row) != 0)
            })
            .collect();
        if mask.true_count() == 0 {
            continue;
        }
        let mut stats = zone.columns().to_vec();
        for (index, _) in bounds.into_iter().flatten() {
            stats[index] = nullif(stats[index].as_ref(), &mask)?;
        }
        *column = Arc::new(StructArray::try_new(
            zone.fields().clone(),
            stats,
            zone.nulls().cloned(),
        )?);
    }
    Ok(RecordBatch::from(StructArray::try_new(
        zones.fields().clone(),
        columns,
        zones.nulls().cloned(),
    )?))
}

impl VortexFile {
    fn open(
        &self,
        window: &crate::vortex_ffi::CoalescingWindow,
    ) -> Result<vortex::file::VortexFile> {
        let read_source = self
            .read_source
            .with_coalesce_config(to_vortex_coalesce_window(window));
        let footer = self.inner.footer().clone();
        let mut options = VORTEX_SESSION.open_options().with_footer(footer);
        if let Some(key) = &self.resolved_key {
            options = options.with_decryption(FileDecryption::new(key.clone()));
        }
        // Both the footer and key are already available. This path also runs
        // on inline continuations where blocking a Tokio worker would panic.
        let file = options
            .open(Arc::new(read_source))
            .now_or_never()
            .ok_or_else(|| vortex_err!("Unexpected pending Vortex window open"))??;
        Ok(file)
    }

    fn open_with_coalescing_window(
        &self,
        window: crate::vortex_ffi::CoalescingWindow,
    ) -> Result<vortex::file::VortexFile> {
        let key = CoalescingWindowKey::from_ffi(&window);
        // Exact reads have no window. A scan cannot re-enable coalescing.
        if key == self.default_window || self.read_source.coalesce_config().is_none() {
            return Ok(self.inner.clone());
        }

        if let Some(file) = self.views_by_window.lock().unwrap().get(&key).cloned() {
            return Ok(file);
        }

        let opened = self.open(&window)?;
        let mut guard = self.views_by_window.lock().unwrap();
        let file = guard.entry(key).or_insert_with(|| opened.clone()).clone();
        Ok(file)
    }

    pub(crate) fn row_count(&self) -> u64 {
        self.inner.row_count()
    }

    pub(crate) fn scan_builder(
        &self,
        window: crate::vortex_ffi::CoalescingWindow,
    ) -> Result<Box<VortexScanBuilder>> {
        let file = self.open_with_coalescing_window(window)?;
        let num_natural_splits = self.splits()?.len();
        Ok(Box::new(VortexScanBuilder {
            inner: file.scan()?,
            filter: None,
            output_schema: None,
            original_schema: None,
            conversion_plan: None,
            row_range: None,
            row_ranges: None,
            split_row_indices_override: None,
            num_natural_splits,
        }))
    }

    pub(crate) fn scan_builder_with_schema(
        &self,
        in_schema: *mut u8,
    ) -> Result<Box<VortexScanBuilder>> {
        let ffi_schema = unsafe { FFI_ArrowSchema::from_raw(in_schema as *mut FFI_ArrowSchema) };
        let original_schema = Arc::new(Schema::try_from(&ffi_schema)?);

        let schema_conversion = convert_schema_for_vortex(original_schema.as_ref())?;
        let converted_schema = schema_conversion
            .as_ref()
            .map(|conversion| Arc::new(conversion.schema.clone()))
            .unwrap_or_else(|| original_schema.clone());
        let num_natural_splits = self.splits()?.len();

        Ok(Box::new(VortexScanBuilder {
            inner: self.inner.scan()?,
            filter: None,
            output_schema: Some(converted_schema),
            original_schema: Some(original_schema),
            conversion_plan: schema_conversion,
            row_range: None,
            row_ranges: None,
            split_row_indices_override: None,
            num_natural_splits,
        }))
    }

    pub(crate) unsafe fn get_schema(&self, out_schema: *mut u8) -> Result<()> {
        let dtype = self.inner.dtype();
        let arrow_schema = VORTEX_SESSION.arrow().to_arrow_schema(&dtype)?;
        let ffi_schema = FFI_ArrowSchema::try_from(&arrow_schema)?;
        unsafe { std::ptr::write(out_schema as *mut FFI_ArrowSchema, ffi_schema) };
        Ok(())
    }

    pub(crate) fn splits(&self) -> Result<&[u64]> {
        // All coalescing windows share the same footer. Keep the physical lengths
        // once per file so scan builders can read the count without copying them.
        self.split_lengths
            .get_or_try_init(|| {
                let ranges = self.inner.splits()?;
                Ok(ranges.into_iter().map(|r| r.end - r.start).collect())
            })
            .map(Box::as_ref)
    }

    pub(crate) fn uncompressed_sizes(&self) -> Vec<u64> {
        let stats_opt = self.inner.footer().statistics();

        match stats_opt {
            None => vec![],
            Some(file_statistics) => {
                let stats_sets = file_statistics.stats_sets();
                let mut sizes = Vec::with_capacity(stats_sets.len());
                stats_sets.iter().for_each(|stats| {
                    let byte_size = stats
                        .get_as::<u64>(Stat::UncompressedSizeInBytes, &RustPType::U64.into())
                        .into_inner()
                        .unwrap_or(u64::MAX);

                    sizes.push(byte_size);
                });

                sizes
            }
        }
    }

    pub(crate) fn root_layout_encoding(&self) -> String {
        let layout = self.inner.footer().layout();
        let data_layout = unwrap_data_layout(layout).unwrap_or_else(|_| layout.clone());
        data_layout.encoding_id().as_ref().to_string()
    }

    pub(crate) fn row_group_zone_map_count(&self) -> Result<u64> {
        let root = unwrap_data_layout(self.inner.footer().layout())?;
        if root.encoding_id().as_ref() != LAYOUT_ID {
            return Ok(0);
        }
        Ok(root.child(1)?.row_count())
    }

    pub(crate) unsafe fn read_row_group_zone_maps_async(
        &self,
        out_stream: *mut u8,
        callback: usize,
        context: usize,
    ) -> Result<()> {
        let callback: VortexAsyncCallback = unsafe { std::mem::transmute(callback) };
        let inner = self.inner.clone();
        let out_stream = out_stream as usize;

        crate::TOKIO_RT.spawn(async move {
            let read = async move {
                let session = inner.session();
                let zones = crate::vortex_layout_strategy_v2::read_row_group_zone_maps(
                    inner.footer().layout(),
                    inner.segment_source(),
                    session,
                )
                .await?;
                let batch = if let Some(zones) = zones {
                    let mut ctx = session.create_execution_ctx();
                    let target = session.arrow().to_arrow_field("", zones.dtype())?;
                    let array = session
                        .arrow()
                        .execute_arrow(zones, Some(&target), &mut ctx)?;
                    zone_map_statistics_batch(array.as_struct())?
                } else {
                    RecordBatch::new_empty(Arc::new(Schema::empty()))
                };
                let reader = VecBatchReader {
                    schema: batch.schema(),
                    batches: vec![batch].into_iter(),
                };
                Ok::<_, anyhow::Error>(FFI_ArrowArrayStream::new(Box::new(reader)))
            };
            match std::panic::AssertUnwindSafe(read).catch_unwind().await {
                Ok(Ok(stream)) => {
                    let out_stream = out_stream as *mut FFI_ArrowArrayStream;
                    unsafe { std::ptr::write(out_stream, stream) };
                    unsafe { callback(context as *mut c_void, out_stream, std::ptr::null()) };
                }
                Ok(Err(error)) => callback_error(
                    callback,
                    context as *mut c_void,
                    format!("Failed to read Vortex ZoneMap: {error:#}"),
                ),
                Err(_) => callback_error(
                    callback,
                    context as *mut c_void,
                    "vortex async ZoneMap read panicked",
                ),
            }
        });
        Ok(())
    }

    pub(crate) fn row_group_zone_map_data_before_zones(&self) -> Result<bool> {
        let root = unwrap_data_layout(self.inner.footer().layout())?;
        if root.encoding_id().as_ref() != LAYOUT_ID {
            return Ok(false);
        }

        let data_child = root.child(0)?;
        let zones_child = root.child(1)?;
        let mut data_segment_ids = Vec::new();
        collect_layout_segment_ids(&data_child, &mut data_segment_ids)?;
        let mut zones_segment_ids = Vec::new();
        collect_layout_segment_ids(&zones_child, &mut zones_segment_ids)?;

        if data_segment_ids.is_empty() || zones_segment_ids.is_empty() {
            return Ok(false);
        }

        let segments = self.inner.footer().segment_map();
        let max_data_offset = data_segment_ids
            .iter()
            .map(|idx| segments[*idx].offset)
            .max()
            .expect("checked non-empty data segments");
        let min_zones_offset = zones_segment_ids
            .iter()
            .map(|idx| segments[*idx].offset)
            .min()
            .expect("checked non-empty zones segments");

        Ok(max_data_offset < min_zones_offset)
    }

    pub(crate) fn zone_map_segment_ids(&self) -> Result<Vec<u64>> {
        let root = unwrap_data_layout(self.inner.footer().layout())?;
        let mut segment_ids = Vec::new();
        collect_zone_map_segment_ids(&root, &mut segment_ids)?;
        sorted_u64_segment_ids(segment_ids)
    }

    /// Returns [offset, length] for the physical footer and EOF marker.
    pub(crate) fn footer_byte_range(&self, file_size: u64) -> Result<Vec<u64>> {
        let footer = self.inner.footer();
        let footer_start = footer_start_from_segments(footer.segment_map())?;
        if footer_start > file_size {
            anyhow::bail!(
                "Vortex footer start {} exceeds file size {}",
                footer_start,
                file_size
            );
        } else {
            Ok(vec![footer_start, file_size - footer_start])
        }
    }

    /// Returns [offset, length] for a given flat segment ID.
    pub(crate) fn segment_bytes(&self, flat_segment_id: u64) -> Result<Vec<u64>> {
        let footer = self.inner.footer();
        let segment_map = footer.segment_map();
        let idx = flat_segment_id as usize;
        if idx >= segment_map.len() {
            anyhow::bail!(
                "Vortex flat segment id {} out of range, segment count {}",
                flat_segment_id,
                segment_map.len()
            );
        }
        Ok(vec![
            segment_map[idx].offset,
            u64::from(segment_map[idx].length),
        ])
    }

    /// Returns Vortex physical layout units for a specific field.
    /// Output format: [granularity, total_units,
    ///                 unit_id, row_offset, row_count, num_flat_segments,
    ///                 flat_segment_id0, flat_segment_id1, ...]
    ///
    /// V2 units use row-group granularity. V1 units use field/flat granularity.
    pub(crate) fn field_layout_units(&self, field_name: &str) -> Result<Vec<u64>> {
        let footer = self.inner.footer();
        let root = unwrap_data_layout(footer.layout())?;

        let units = if root.encoding_id().as_ref() == LAYOUT_ID {
            build_v2_row_group_units(&root, field_name)?
        } else {
            build_v1_flat_units(&root, field_name)?
        };

        Ok(units)
    }

    pub(crate) fn prune_row_groups(
        &self,
        predicate: &str,
        candidate_row_group_ids: &[u64],
    ) -> Result<Vec<u64>> {
        if predicate.trim().is_empty() || candidate_row_group_ids.is_empty() {
            return Ok(candidate_row_group_ids.to_vec());
        }

        let Some(expr) = crate::predicate_parser::parse_predicate(predicate)? else {
            return Ok(candidate_row_group_ids.to_vec());
        };

        ensure_not_in_tokio_runtime("VortexFile::prune_row_groups")?;
        crate::vortex_layout_strategy_v2::prune_row_groups(
            self.inner.footer().layout(),
            self.inner.segment_source(),
            self.inner.session(),
            &expr,
            candidate_row_group_ids,
        )
        .map_err(Into::into)
    }
}

fn collect_layout_segment_ids(
    layout: &vortex::layout::LayoutRef,
    out: &mut Vec<usize>,
) -> Result<()> {
    for segment_id in layout.segment_ids() {
        out.push(usize::try_from(*segment_id)?);
    }
    for child in layout.children()? {
        collect_layout_segment_ids(&child, out)?;
    }
    Ok(())
}

fn collect_zone_map_segment_ids(layout: &LayoutRef, out: &mut Vec<usize>) -> Result<()> {
    let encoding_id = layout.encoding_id();
    let encoding_id = encoding_id.as_ref();
    if encoding_id == LAYOUT_ID || encoding_id == VORTEX_ZONED_LAYOUT_ID {
        let zones_child = zone_map_child(layout, encoding_id)?;
        collect_layout_segment_ids(&zones_child, out)?;

        let data_child = layout.child(0)?;
        collect_zone_map_segment_ids(&data_child, out)?;
        return Ok(());
    }

    for child in layout.children()? {
        collect_zone_map_segment_ids(&child, out)?;
    }
    Ok(())
}

fn zone_map_child(layout: &LayoutRef, encoding_id: &str) -> Result<LayoutRef> {
    let child_count = layout.nchildren();
    if child_count != 2 {
        anyhow::bail!(
            "Vortex zonemap layout {} expected 2 children, got {}",
            encoding_id,
            child_count
        );
    }
    Ok(layout.child(1)?)
}

fn sorted_u64_segment_ids(mut segment_ids: Vec<usize>) -> Result<Vec<u64>> {
    segment_ids.sort_unstable();
    segment_ids.dedup();
    segment_ids
        .into_iter()
        .map(|segment_id| Ok(u64::try_from(segment_id)?))
        .collect()
}

fn find_field_layout(layout: &LayoutRef, field_name: &str) -> Result<Option<LayoutRef>> {
    for i in 0..layout.nchildren() {
        let child_type = layout.child_type(i);
        let child = layout.child(i).map_err(VortexError::from)?;
        if let LayoutChildType::Field(ref name) = child_type {
            if name.as_ref() == field_name {
                return Ok(Some(child));
            }
            continue;
        }
        if matches!(child_type, LayoutChildType::Auxiliary(_)) {
            continue;
        }
        if let Some(found) = find_field_layout(&child, field_name)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

fn append_layout_unit(
    result: &mut Vec<u64>,
    unit_id: u64,
    row_offset: u64,
    row_count: u64,
    mut seg_ids: Vec<usize>,
) {
    seg_ids.sort_unstable();
    seg_ids.dedup();

    result.push(unit_id);
    result.push(row_offset);
    result.push(row_count);
    result.push(seg_ids.len() as u64);
    for sid in seg_ids {
        result.push(sid as u64);
    }
}

fn collect_v2_row_group_units(
    layout: &LayoutRef,
    field_name: &str,
    result: &mut Vec<u64>,
    total_units: &mut u64,
) -> Result<()> {
    for i in 0..layout.nchildren() {
        let child_type = layout.child_type(i);
        let child = layout.child(i).map_err(VortexError::from)?;
        match child_type {
            LayoutChildType::Chunk((row_group_idx, row_offset)) => {
                if find_field_layout(&child, field_name)?.is_some() {
                    let mut seg_ids = Vec::new();
                    collect_layout_segment_ids(&child, &mut seg_ids)?;
                    append_layout_unit(
                        result,
                        row_group_idx as u64,
                        row_offset,
                        child.row_count(),
                        seg_ids,
                    );
                    *total_units += 1;
                }
            }
            LayoutChildType::Auxiliary(_) => {}
            _ => collect_v2_row_group_units(&child, field_name, result, total_units)?,
        }
    }
    Ok(())
}

fn build_v2_row_group_units(root: &LayoutRef, field_name: &str) -> Result<Vec<u64>> {
    let data = root.child(0).map_err(VortexError::from)?;
    let mut result = vec![2, 0];
    let mut total_units = 0u64;

    collect_v2_row_group_units(&data, field_name, &mut result, &mut total_units)?;
    if total_units == 0 {
        if find_field_layout(&data, field_name)?.is_some() {
            let mut seg_ids = Vec::new();
            collect_layout_segment_ids(&data, &mut seg_ids)?;
            append_layout_unit(&mut result, 0, 0, data.row_count(), seg_ids);
            total_units = 1;
        }
    }

    result[1] = total_units;
    Ok(result)
}

fn build_v1_flat_units(root: &LayoutRef, field_name: &str) -> Result<Vec<u64>> {
    let mut result = vec![1, 0];
    if let Some(field) = find_field_layout(root, field_name)? {
        let mut seg_ids = Vec::new();
        collect_layout_segment_ids(&field, &mut seg_ids)?;
        append_layout_unit(&mut result, 0, 0, field.row_count(), seg_ids);
        result[1] = 1;
    }
    Ok(result)
}

// Each open tracks its own resolved key for additional coalescing windows.
// The dynamic callback is only needed during this first open.
struct TrackingVortexKeyRetriever {
    core: Arc<FfiKeyRetrieverCore>,
    resolved: OnceLock<Arc<EncryptionKey>>,
}

#[async_trait::async_trait]
impl KeyRetriever for TrackingVortexKeyRetriever {
    async fn retrieve_key(&self, key_metadata: &[u8]) -> VortexResult<EncryptionKey> {
        let meta = key_metadata.to_vec();
        let core = self.core.clone();
        let key = crate::TOKIO_RT
            .spawn_blocking(move || {
                core.retrieve_with(&meta, |result| match result {
                    Ok(key) => EncryptionKey::try_from_slice(key),
                    // Never forward raw native diagnostic text through the Vortex bridge;
                    // keep only a pure-digit FFI error code marker for retry classification.
                    Err((KEY_NOT_FOUND, _)) => Err(vortex_err!("Vortex key not found")),
                    Err((_, err_bytes)) => {
                        const MARKER: &[u8] = b"__LOON_FFI_ERRCODE__=";
                        if let Some(rest) = err_bytes.strip_prefix(MARKER)
                            && let Some(semi) = rest.iter().position(|&b| b == b';')
                            && semi > 0
                            && rest[..semi].iter().all(|b| b.is_ascii_digit())
                        {
                            // Safe: verified all ASCII digits above.
                            let code = std::str::from_utf8(&rest[..semi]).unwrap();
                            Err(vortex_err!(
                                "__LOON_FFI_ERRCODE__={code}; Vortex KeyRetriever callback failed"
                            ))
                        } else {
                            Err(vortex_err!("Vortex KeyRetriever callback failed"))
                        }
                    }
                })
            })
            .await
            .map_err(|_| vortex_err!("Vortex key retrieval task failed"))??;
        self.resolved
            .set(Arc::new(key.clone()))
            .map_err(|_| vortex_err!("Vortex file requested more than one key"))?;
        Ok(key)
    }
}

async fn open_file_impl(
    fswrapper_addr: usize,
    path: String,
    file_size: u64,
    footer_size: u64,
    cache_initial_read: bool,
    reference: bool,
    key_retriever: Option<FfiKeyRetrieverCore>,
) -> Result<Box<VortexFile>> {
    let default_window = default_ffi_coalescing_window();
    let read_source = ObjectStoreReadSourceCpp::new(
        fswrapper_addr as *mut c_void,
        &path,
        file_size,
        // A borrowed slice must never include mutable gaps or alignment padding.
        (!reference).then(|| to_vortex_coalesce_window(&default_window)),
        VORTEX_RT.handle(),
    )
    .map_err(VortexError::from)?;
    let mut open_options = VORTEX_SESSION
        .open_options()
        .with_initial_read_cache(cache_initial_read && !reference);
    if file_size > 0 {
        // Use pre-known file size to skip the S3 HEAD request that size() would trigger.
        open_options = open_options.with_file_size(file_size);
    }
    if footer_size > 0 {
        // The tail read hint can cover both the footer and the ZoneMap segments.
        // Add EOF_SIZE for the EOF marker (version + postscript length + magic) that follows the footer.
        open_options =
            open_options.with_initial_read_size(footer_size as usize + vortex::file::EOF_SIZE);
    }
    let tracker = key_retriever.map(|core| {
        Arc::new(TrackingVortexKeyRetriever {
            core: Arc::new(core),
            resolved: OnceLock::new(),
        })
    });
    if let Some(retriever) = &tracker {
        open_options = open_options
            .with_decryption(FileDecryption::new(retriever.clone()).with_plaintext_files_allowed());
    }
    let read_source = Arc::new(read_source);
    let file = open_options
        .open(read_source.clone())
        .await
        .map_err(VortexError::from)?;

    let resolved_key = tracker.and_then(|retriever| retriever.resolved.get().cloned());
    read_source.start_data_reads(reference)?;

    Ok(Box::new(VortexFile {
        inner: file,
        resolved_key,
        read_source,
        default_window: CoalescingWindowKey::from_ffi(&default_window),
        views_by_window: Mutex::new(HashMap::new()),
        split_lengths: OnceCell::new(),
    }))
}

/// # Safety
/// The C++ fs_holder_ must outlive vxfile_: the read source borrows fswrapper_ptr.
/// Key callback addresses transfer ownership per FfiKeyRetrieverCore::take.
pub(crate) unsafe fn open_file(
    fswrapper_ptr: *mut u8,
    path: &str,
    file_size: u64,
    footer_size: u64,
    cache_initial_read: bool,
    reference: bool,
    key_retriever_ctx: usize,
    key_retrieve_fn: usize,
    key_free_fn: usize,
    key_drop_ctx_fn: usize,
) -> Result<Box<VortexFile>> {
    let retriever = unsafe {
        FfiKeyRetrieverCore::take(
            key_retriever_ctx,
            key_retrieve_fn,
            key_free_fn,
            key_drop_ctx_fn,
        )?
    };
    ensure_not_in_tokio_runtime("VortexFile::open")?;
    VORTEX_RT.block_on(open_file_impl(
        fswrapper_ptr as usize,
        path.to_string(),
        file_size,
        footer_size,
        cache_initial_read,
        reference,
        retriever,
    ))
}

type VortexOpenAsyncCallback =
    unsafe extern "C" fn(ctx: *mut c_void, handle: usize, error_msg: *const std::ffi::c_char);

fn open_callback_error(
    callback: VortexOpenAsyncCallback,
    ctx: *mut c_void,
    message: impl ToString,
) {
    let message = message.to_string();
    let c_message = std::ffi::CString::new(message)
        .unwrap_or_else(|_| std::ffi::CString::new("vortex async open error").unwrap());
    unsafe { callback(ctx, 0, c_message.into_raw()) };
}

/// Asynchronously open a Vortex file on the shared Tokio runtime and invoke
/// callback exactly once with either an owned raw VortexFile handle or an error.
///
/// # Safety
/// * fswrapper_ptr must remain valid until callback and for the full lifetime
///   of the returned VortexFile. C++ fs_holder_ must outlive vxfile_.
/// * Key callback addresses transfer ownership per FfiKeyRetrieverCore::take.
/// * path must point to path_len readable bytes for the duration of this call.
/// * callback and ctx must remain valid until callback is invoked.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vortex_open_file_async(
    fswrapper_ptr: *mut u8,
    path: *const u8,
    path_len: usize,
    file_size: u64,
    footer_size: u64,
    cache_initial_read: bool,
    reference: bool,
    key_retriever_ctx: usize,
    key_retrieve_fn: usize,
    key_free_fn: usize,
    key_drop_ctx_fn: usize,
    callback: VortexOpenAsyncCallback,
    ctx: *mut c_void,
) {
    // Adopt the native key context before any fallible setup. The completion
    // context belongs to the task only after successful submission.
    let submitted = std::panic::catch_unwind(|| -> Result<()> {
        let retriever = unsafe {
            FfiKeyRetrieverCore::take(
                key_retriever_ctx,
                key_retrieve_fn,
                key_free_fn,
                key_drop_ctx_fn,
            )?
        };
        let path = if path_len == 0 {
            String::new()
        } else {
            if path.is_null() {
                bail!("vortex async open received a null path");
            }
            let bytes = unsafe { std::slice::from_raw_parts(path, path_len) };
            std::str::from_utf8(bytes)
                .map_err(|error| anyhow!("invalid UTF-8 path: {error}"))?
                .to_owned()
        };
        let opening = open_file_impl(
            fswrapper_ptr as usize,
            path,
            file_size,
            footer_size,
            cache_initial_read,
            reference,
            retriever,
        );
        let ctx_addr = ctx as usize;
        crate::TOKIO_RT.spawn(async move {
            let result = std::panic::AssertUnwindSafe(opening).catch_unwind().await;
            let ctx = ctx_addr as *mut c_void;
            match result {
                Ok(Ok(file)) => {
                    let handle = Box::into_raw(file) as usize;
                    unsafe { callback(ctx, handle, std::ptr::null()) };
                }
                Ok(Err(error)) => open_callback_error(callback, ctx, error),
                Err(_) => open_callback_error(callback, ctx, "vortex async open panicked"),
            }
        });
        Ok(())
    });
    match submitted {
        Ok(Ok(())) => {}
        Ok(Err(error)) => open_callback_error(callback, ctx, error),
        Err(_) => open_callback_error(callback, ctx, "vortex async open submission panicked"),
    }
}

pub(crate) struct VortexScanBuilder {
    inner: ScanBuilder<ArrayRef>,
    filter: Option<Expression>,
    output_schema: Option<SchemaRef>, // Converted schema for Vortex (FixedSizeList<u8>)
    original_schema: Option<SchemaRef>, // Original schema from user (may contain FixedSizeBinary)
    conversion_plan: Option<VortexSchemaConversion>,
    row_range: Option<Range<u64>>,
    row_ranges: Option<Vec<Range<u64>>>,
    split_row_indices_override: Option<bool>,
    // Number of natural splits in the file's layout. Used by `with_include_by_index`
    // to decide between per-index ranges (sub-segment IO) and merged ranges
    // (segment-level decode sharing) based on the requested index count.
    num_natural_splits: usize,
}

impl VortexScanBuilder {
    pub(crate) fn with_filter(&mut self, filter: Box<Expr>) {
        self.filter = Some(match self.filter.take() {
            Some(existing) => vortex::expr::and(existing, filter.inner),
            None => filter.inner,
        });
    }

    pub(crate) fn with_filter_ref(&mut self, filter: &Expr) {
        self.filter = Some(match self.filter.take() {
            Some(existing) => vortex::expr::and(existing, filter.inner.clone()),
            None => filter.inner.clone(),
        });
    }

    pub(crate) fn with_projection(&mut self, filter: Box<Expr>) {
        take_mut::take(&mut self.inner, |inner| inner.with_projection(filter.inner));
    }

    pub(crate) fn with_projection_ref(&mut self, filter: &Expr) {
        take_mut::take(&mut self.inner, |inner| {
            inner.with_projection(filter.inner.clone())
        });
    }

    pub(crate) fn with_row_indices_projection(&mut self, field_name: &str) {
        take_mut::take(&mut self.inner, |inner| {
            inner.with_projection(vortex::expr::pack(
                [(FieldName::from(field_name), row_idx())],
                Nullability::NonNullable,
            ))
        });
    }

    pub(crate) fn with_split_row_indices(&mut self, split_row_indices: bool) {
        self.split_row_indices_override = Some(split_row_indices);
        take_mut::take(&mut self.inner, |inner| {
            inner.with_split_row_indices(split_row_indices)
        });
    }

    pub(crate) fn with_row_range(&mut self, row_range_start: u64, row_range_end: u64) {
        self.row_range = Some(row_range_start..row_range_end);
        self.row_ranges = None;
    }

    pub(crate) fn with_row_ranges(&mut self, starts: &[u64], ends: &[u64]) {
        assert_eq!(starts.len(), ends.len());
        self.row_range = None;
        self.row_ranges = Some(
            starts
                .iter()
                .zip(ends.iter())
                // Zero-length ranges can be produced after predicate pruning or
                // empty-cell planning. They represent an empty selection and
                // should not reach the Vortex scan/caching layer.
                .filter_map(
                    |(&start, &end)| {
                        if start == end { None } else { Some(start..end) }
                    },
                )
                .collect(),
        );
    }

    pub(crate) fn with_include_by_index(&mut self, include_by_index: &[u64]) {
        self.row_range = None;
        self.row_ranges = None;
        let selection = Selection::IncludeByIndex(Buffer::copy_from(include_by_index));
        // Per-index ranges enable sub-segment IO when indices are sparse, but cause
        // the same segment to be decoded once per requested index. Once the number
        // of indices exceeds the file's natural splits, multiple indices share a
        // segment on average, and merged ranges (via `attempt_split_ranges` /
        // Natural splits) decode each segment at most once. See issue #541.
        let merge_into_ranges = self
            .split_row_indices_override
            .unwrap_or(include_by_index.len() > self.num_natural_splits);
        take_mut::take(&mut self.inner, |inner| {
            inner
                .with_selection(selection)
                // For point queries, increase concurrency so that all natural splits
                // fit within the buffered() window. This ensures all IO requests are
                // visible to the IO driver at once, reducing from ~5 IO rounds to 2.
                // Default is 4 per-thread; with 16 cores this gives buffered(64) which
                // is too small for files with many chunks (e.g. 370 embedding chunks).
                // Setting 128 gives buffered(128*16=2048), covering any realistic file.
                .with_concurrency(128)
                .with_split_row_indices(merge_into_ranges)
        });
    }

    pub(crate) fn with_limit(&mut self, limit: u64) {
        take_mut::take(&mut self.inner, |inner| inner.with_limit(limit));
    }

    pub(crate) unsafe fn with_output_schema(&mut self, output_schema: *mut u8) -> Result<()> {
        let ffi_schema =
            unsafe { FFI_ArrowSchema::from_raw(output_schema as *mut FFI_ArrowSchema) };
        let original_schema = Arc::new(Schema::try_from(&ffi_schema)?);

        let schema_conversion = convert_schema_for_vortex(original_schema.as_ref())?;
        let converted_schema = schema_conversion
            .as_ref()
            .map(|conversion| Arc::new(conversion.schema.clone()))
            .unwrap_or_else(|| original_schema.clone());

        self.output_schema = Some(converted_schema);
        self.original_schema = Some(original_schema);
        self.conversion_plan = schema_conversion;
        Ok(())
    }
}

struct VortexRecordBatchReader {
    iter: Box<dyn Iterator<Item = vortex::error::VortexResult<RecordBatch>> + Send>,
    schema: SchemaRef,
}

impl std::iter::Iterator for VortexRecordBatchReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Err(err) = ensure_not_in_tokio_runtime("VortexRecordBatchReader::next") {
            return Some(Err(ArrowError::ExternalError(err.into())));
        }
        match self.iter.next() {
            Some(result) => Some(result.map_err(|e| ArrowError::ExternalError(Box::new(e)))),
            None => None,
        }
    }
}

impl RecordBatchReader for VortexRecordBatchReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// A wrapper RecordBatchReader that converts FixedSizeList<u8> back to FixedSizeBinary
struct ConvertingRecordBatchReader {
    inner: Box<dyn RecordBatchReader + Send>,
    original_schema: SchemaRef,
    plan: Option<VortexSchemaConversion>,
}

impl std::iter::Iterator for ConvertingRecordBatchReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some(Ok(batch)) => match self.plan.as_ref() {
                Some(plan) => Some(convert_record_batch_from_vortex(
                    &batch,
                    &self.original_schema,
                    plan,
                )),
                None => Some(Ok(batch)),
            },
            Some(Err(e)) => Some(Err(e)),
            None => None,
        }
    }
}

impl RecordBatchReader for ConvertingRecordBatchReader {
    fn schema(&self) -> SchemaRef {
        self.original_schema.clone()
    }
}

/// Simple RecordBatchReader backed by a Vec<RecordBatch> iterator.
struct VecBatchReader {
    schema: SchemaRef,
    batches: std::vec::IntoIter<RecordBatch>,
}

impl std::iter::Iterator for VecBatchReader {
    type Item = std::result::Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.batches.next().map(Ok)
    }
}

impl RecordBatchReader for VecBatchReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

fn array_to_record_batch(
    array: ArrayRef,
    data_type: &DataType,
    original_schema: &Schema,
    plan: Option<&VortexSchemaConversion>,
) -> Result<RecordBatch> {
    // This is a synthetic root field: Arrow arrays do not carry a top-level field name.
    // The Struct child fields in `data_type` retain their original names and metadata.
    let target = Field::new("", data_type.clone(), array.dtype().is_nullable());
    let mut ctx = VORTEX_SESSION.create_execution_ctx();
    let arrow = VORTEX_SESSION
        .arrow()
        .execute_arrow(array, Some(&target), &mut ctx)?;
    let batch = RecordBatch::from(arrow.as_struct().clone());
    match plan {
        Some(plan) => Ok(convert_record_batch_from_vortex(
            &batch,
            original_schema,
            plan,
        )?),
        None => Ok(batch),
    }
}

pub(crate) fn scan_builder_into_raw_handle(builder: Box<VortexScanBuilder>) -> usize {
    Box::into_raw(builder) as usize
}

/// # Safety
///
/// out_stream should be properly aligned according to the Arrow C stream interface and valid for write.
pub(crate) unsafe fn scan_builder_into_stream(
    builder: Box<VortexScanBuilder>,
    out_stream: *mut u8,
) -> Result<()> {
    let VortexScanBuilder {
        mut inner,
        filter,
        output_schema,
        original_schema,
        conversion_plan,
        row_range,
        row_ranges,
        split_row_indices_override: _,
        num_natural_splits: _,
    } = *builder;
    if let Some(filter) = filter {
        inner = inner.with_filter(filter);
    }

    let (vortex_schema, original_schema, plan) =
        match (output_schema, original_schema, conversion_plan) {
            (Some(vs), Some(os), plan) => (vs, os, plan),
            (Some(vs), None, _) => (vs.clone(), vs, None),
            (None, _, _) => {
                let dtype = inner.dtype()?;
                let arrow_schema = Arc::new(VORTEX_SESSION.arrow().to_arrow_schema(&dtype)?);
                (arrow_schema.clone(), arrow_schema, None)
            }
        };

    let data_type = DataType::Struct(vortex_schema.fields().clone());
    let empty_selection = matches!(row_ranges.as_ref(), Some(ranges) if ranges.is_empty())
        || matches!(row_range.as_ref(), Some(range) if range.start == range.end);

    // Convert each split to Arrow inside the scan task. Vortex 0.75 keeps filters lazy in the
    // returned ArrayRef, so converting in RecordBatchReader::next serializes the most expensive
    // part of large takes onto the caller thread. ScanBuilder::map runs on the spawned split task,
    // preserving the scan's parallelism while producing the same Arrow batches.
    let inner = inner.map(move |chunk| {
        // This is a synthetic root field: Arrow arrays do not carry a top-level field name.
        // The Struct child fields in `data_type` retain their original names and metadata.
        let target = Field::new("", data_type.clone(), chunk.dtype().is_nullable());
        let mut ctx = VORTEX_SESSION.create_execution_ctx();
        let arrow = VORTEX_SESSION
            .arrow()
            .execute_arrow(chunk, Some(&target), &mut ctx)?;
        Ok(RecordBatch::from(arrow.as_struct().clone()))
    });

    if !empty_selection {
        ensure_not_in_tokio_runtime("VortexScanBuilder::into_stream")?;
    }
    let iter: Box<dyn Iterator<Item = vortex::error::VortexResult<RecordBatch>> + Send> =
        if empty_selection {
            Box::new(std::iter::empty())
        } else if let Some(row_ranges) = row_ranges {
            let scan = inner.prepare()?;
            let mut iters: Vec<
                Box<dyn Iterator<Item = vortex::error::VortexResult<RecordBatch>> + Send>,
            > = Vec::with_capacity(row_ranges.len());
            for row_range in row_ranges {
                iters.push(Box::new(
                    VORTEX_RT.block_on_stream(scan.execute_stream(Some(row_range))?),
                ));
            }
            Box::new(iters.into_iter().flatten())
        } else {
            let scan = inner.prepare()?;
            Box::new(VORTEX_RT.block_on_stream(scan.execute_stream(row_range)?))
        };
    let reader = VortexRecordBatchReader {
        iter,
        schema: vortex_schema,
    };

    let final_reader: Box<dyn RecordBatchReader + Send> = if plan.is_some() {
        Box::new(ConvertingRecordBatchReader {
            inner: Box::new(reader),
            original_schema,
            plan,
        })
    } else {
        Box::new(reader)
    };

    let stream = FFI_ArrowArrayStream::new(final_reader);
    let out_stream = out_stream as *mut FFI_ArrowArrayStream;
    // # Safety
    // Arrow C stream interface
    unsafe { std::ptr::write(out_stream, stream) };
    Ok(())
}

type VortexAsyncCallback = unsafe extern "C" fn(
    ctx: *mut c_void,
    out_stream: *mut FFI_ArrowArrayStream,
    error_msg: *const std::ffi::c_char,
);

fn callback_error(callback: VortexAsyncCallback, ctx: *mut c_void, message: impl ToString) {
    let message = message.to_string();
    let c_message = std::ffi::CString::new(message)
        .unwrap_or_else(|_| std::ffi::CString::new("vortex async error").unwrap());
    unsafe { callback(ctx, std::ptr::null_mut(), c_message.into_raw()) };
}

/// Free an error string previously allocated by vortex_scan_collect_async.
///
/// # Safety
/// ptr must have been produced by CString::into_raw() inside this crate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vortex_free_error_string(ptr: *mut std::ffi::c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(std::ffi::CString::from_raw(ptr));
        }
    }
}

/// Asynchronously collect all RecordBatches from a VortexScanBuilder and invoke
/// callback exactly once when the scan completes.
///
/// # Safety
/// * handle must have been produced by scan_builder_into_raw_handle.
/// * out_stream must point to writable FFI_ArrowArrayStream storage.
/// * callback must remain valid until invoked.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vortex_scan_collect_async(
    handle: usize,
    out_stream: *mut FFI_ArrowArrayStream,
    callback: VortexAsyncCallback,
    ctx: *mut c_void,
) {
    let builder = unsafe { Box::from_raw(handle as *mut VortexScanBuilder) };
    let VortexScanBuilder {
        mut inner,
        filter,
        output_schema,
        original_schema,
        conversion_plan,
        row_range,
        row_ranges,
        split_row_indices_override: _,
        num_natural_splits: _,
    } = *builder;

    if let Some(filter) = filter {
        inner = inner.with_filter(filter);
    }

    let (vortex_schema, original_schema, plan) =
        match (output_schema, original_schema, conversion_plan) {
            (Some(vs), Some(os), plan) => (vs, os, plan),
            (Some(vs), None, _) => (vs.clone(), vs, None),
            (None, _, _) => match inner.dtype() {
                Ok(dtype) => match VORTEX_SESSION.arrow().to_arrow_schema(&dtype) {
                    Ok(schema) => {
                        let schema = Arc::new(schema);
                        (schema.clone(), schema, None)
                    }
                    Err(e) => {
                        callback_error(callback, ctx, format!("schema error: {e}"));
                        return;
                    }
                },
                Err(e) => {
                    callback_error(callback, ctx, format!("dtype error: {e}"));
                    return;
                }
            },
        };

    let data_type = DataType::Struct(vortex_schema.fields().clone());
    let empty_selection = matches!(row_ranges.as_ref(), Some(ranges) if ranges.is_empty())
        || matches!(row_range.as_ref(), Some(range) if range.start == range.end);

    let send_stream = out_stream as usize;
    let send_ctx = ctx as usize;

    crate::TOKIO_RT.spawn(async move {
        use futures::StreamExt;

        let collect_result = std::panic::AssertUnwindSafe(async move {
            let mut batches: Vec<RecordBatch> = Vec::new();
            if !empty_selection {
                if let Some(row_ranges) = row_ranges {
                    let scan = inner.prepare()?;
                    for row_range in row_ranges {
                        let stream = scan.execute_array_stream(Some(row_range))?;
                        futures::pin_mut!(stream);
                        while let Some(item) = stream.next().await {
                            let array = item?;
                            batches.push(array_to_record_batch(
                                array,
                                &data_type,
                                original_schema.as_ref(),
                                plan.as_ref(),
                            )?);
                        }
                    }
                } else {
                    let scan = inner.prepare()?;
                    let stream = scan.execute_array_stream(row_range)?;
                    futures::pin_mut!(stream);
                    while let Some(item) = stream.next().await {
                        let array = item?;
                        batches.push(array_to_record_batch(
                            array,
                            &data_type,
                            original_schema.as_ref(),
                            plan.as_ref(),
                        )?);
                    }
                }
            }

            let reader: Box<dyn RecordBatchReader + Send> = Box::new(VecBatchReader {
                schema: original_schema,
                batches: batches.into_iter(),
            });
            Ok::<FFI_ArrowArrayStream, anyhow::Error>(FFI_ArrowArrayStream::new(reader))
        })
        .catch_unwind()
        .await;

        match collect_result {
            Ok(Ok(stream)) => {
                let out_stream = send_stream as *mut FFI_ArrowArrayStream;
                let ctx = send_ctx as *mut c_void;
                unsafe { std::ptr::write(out_stream, stream) };
                unsafe { callback(ctx, out_stream, std::ptr::null()) };
            }
            Ok(Err(error)) => callback_error(callback, send_ctx as *mut c_void, error),
            Err(_) => callback_error(
                callback,
                send_ctx as *mut c_void,
                "vortex async scan panicked",
            ),
        }
    });
}

pub fn reset_io_trace_ffi() {
    crate::filesystem_c::reset_io_trace();
}

pub fn print_io_trace_ffi() {
    crate::filesystem_c::print_io_trace();
}

pub fn disable_io_trace_ffi() {
    crate::filesystem_c::disable_io_trace();
}

pub fn reset_row_group_zone_map_pruning_stats_ffi() {
    crate::vortex_layout_strategy_v2::reset_row_group_zone_map_pruning_stats();
}

pub fn row_group_zone_map_pruning_stats_ffi() -> crate::vortex_ffi::RowGroupZoneMapPruningStats {
    let (prune_eval_count, pruned_row_group_count) =
        crate::vortex_layout_strategy_v2::row_group_zone_map_pruning_stats();
    crate::vortex_ffi::RowGroupZoneMapPruningStats {
        prune_eval_count,
        pruned_row_group_count,
    }
}

#[cfg(test)]
mod buffer_codec_tests {
    use super::*;
    use arrow_array::{BinaryArray, Int64Array, StringArray};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_test_bundle(num_rows: usize) -> (Arc<Schema>, Vec<u8>) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("path", DataType::Utf8, false),
            Field::new("file_size", DataType::Int64, false),
            Field::new("footer_bytes", DataType::Binary, false),
        ]));
        let mut writer = open_buffer_writer();
        let split = if num_rows >= 2 {
            num_rows / 2
        } else {
            num_rows
        };
        let ranges = if split < num_rows {
            vec![0..split, split..num_rows]
        } else {
            vec![0..num_rows]
        };
        for range in ranges {
            let paths: Vec<String> = range
                .clone()
                .map(|i| format!("seg/f-{i:02}.parquet"))
                .collect();
            let sizes: Vec<i64> = range.clone().map(|i| 1000 + i as i64).collect();
            let footers: Vec<Vec<u8>> = range
                .map(|i| vec![b'P', b'A', b'R', b'1', i as u8, b'P', b'A', b'R', b'1'])
                .collect();

            let struct_array = StructArray::from(vec![
                (
                    Arc::new(Field::new("path", DataType::Utf8, false)),
                    Arc::new(StringArray::from(paths)) as ArrowArrayRef,
                ),
                (
                    Arc::new(Field::new("file_size", DataType::Int64, false)),
                    Arc::new(Int64Array::from(sizes)) as ArrowArrayRef,
                ),
                (
                    Arc::new(Field::new("footer_bytes", DataType::Binary, false)),
                    Arc::new(BinaryArray::from_iter_values(footers)) as ArrowArrayRef,
                ),
            ]);
            let (mut ffi_array, mut ffi_schema) =
                arrow_array::ffi::to_ffi(&struct_array.into_data()).unwrap();
            unsafe {
                writer
                    .push(
                        (&mut ffi_schema as *mut FFI_ArrowSchema).cast::<u8>(),
                        (&mut ffi_array as *mut FFI_ArrowArray).cast::<u8>(),
                    )
                    .unwrap();
            }
        }
        let bytes = writer.finish().unwrap();
        (schema, bytes)
    }

    #[test]
    fn read_vortex_buffer_catches_layout_row_count_panic_and_releases_schema() {
        let num_rows = 5usize;
        let (schema, valid_bytes) = make_test_bundle(num_rows);
        let file = VORTEX_SESSION
            .open_options()
            .open_buffer(ByteBuffer::copy_from(&valid_bytes))
            .unwrap();
        let footer_start =
            footer_start_from_segments(file.footer().segment_map()).unwrap() as usize;
        let needle = (num_rows as u64).to_le_bytes();
        let replacement = ((num_rows + 1) as u64).to_le_bytes();

        let mut caught_panic_err = None;
        for pos in footer_start..valid_bytes.len().saturating_sub(8 + needle.len()) {
            if valid_bytes[pos..pos + needle.len()] != needle {
                continue;
            }
            let mut mutated = valid_bytes.clone();
            mutated[pos..pos + needle.len()].copy_from_slice(&replacement);

            let mut expected_schema = FFI_ArrowSchema::try_from(schema.as_ref()).unwrap();
            let mut out_stream = FFI_ArrowArrayStream::empty();
            let res = unsafe {
                read_vortex_buffer(
                    &mutated,
                    (&mut expected_schema as *mut FFI_ArrowSchema).cast::<u8>(),
                    (&mut out_stream as *mut FFI_ArrowArrayStream).cast::<u8>(),
                )
            };
            if let Err(err) = res {
                let msg = err.to_string();
                if msg.contains("read_vortex_buffer panicked") && msg.contains("Row count mismatch")
                {
                    assert!(
                        expected_schema.release.is_none(),
                        "expected_schema must be released on panic unwind"
                    );
                    assert!(
                        out_stream.release.is_none(),
                        "out_stream must remain unwritten on error"
                    );
                    caught_panic_err = Some(msg);
                    break;
                }
            }
        }
        assert!(
            caught_panic_err.is_some(),
            "expected to trigger and catch a ChunkedLayout Row count mismatch panic"
        );
    }

    #[test]
    fn read_vortex_buffer_rejects_out_of_bounds_postscript() {
        let (schema, _) = make_test_bundle(1);
        // Valid VTXF EOF with out-of-bounds postscript length (0xFFFF).
        let mut malformed = vec![0u8; 32];
        let eof_start = malformed.len() - 8;
        malformed[eof_start..eof_start + 2].copy_from_slice(&1u16.to_le_bytes());
        malformed[eof_start + 2..eof_start + 4].copy_from_slice(&u16::MAX.to_le_bytes());
        malformed[eof_start + 4..].copy_from_slice(b"VTXF");

        let mut expected_schema = FFI_ArrowSchema::try_from(schema.as_ref()).unwrap();
        let mut out_stream = FFI_ArrowArrayStream::empty();
        let res = unsafe {
            read_vortex_buffer(
                &malformed,
                (&mut expected_schema as *mut FFI_ArrowSchema).cast::<u8>(),
                (&mut out_stream as *mut FFI_ArrowArrayStream).cast::<u8>(),
            )
        };
        assert!(res.is_err());
        assert!(expected_schema.release.is_none());
        assert!(out_stream.release.is_none());
    }

    #[test]
    fn catch_ffi_panic_drops_owned_arrow_structs_on_unwind() {
        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let guard = DropCounter(drops.clone());
        let err = catch_ffi_panic::<()>("VortexBufferWriter::push", move || {
            let _owned = guard;
            panic!("synthetic unwind");
        })
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("VortexBufferWriter::push panicked")
        );
        assert!(err.to_string().contains("synthetic unwind"));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
