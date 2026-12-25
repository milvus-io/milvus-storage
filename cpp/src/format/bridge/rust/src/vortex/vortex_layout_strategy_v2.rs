use std::any::Any;
use std::num::NonZeroUsize;
use std::ops::{BitAnd, Range};
use std::sync::{Arc, Mutex};

use async_stream::try_stream;
use async_trait::async_trait;
use futures::{StreamExt as _, pin_mut};
use vortex::array::ArrayContext;
use vortex::array::arrays::{
    Chunked, ChunkedArray, Constant, Decimal, Dict, Extension, FixedSizeList, List, ListView,
    Masked, Primitive, PrimitiveArray, Struct, StructArray, VarBin, VarBinView,
};
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::decimal::DecimalArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex::array::arrays::list::ListArrayExt;
use vortex::array::arrays::listview::ListViewArrayExt;
use vortex::array::arrays::masked::MaskedArraySlotsExt;
use vortex::array::arrays::primitive::PrimitiveArrayExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::arrays::varbin::VarBinArrayExt;
use vortex::array::stats::{as_stat_bitset_bytes, stats_from_bitset_bytes};
use vortex::array::validity::Validity;
use vortex::array::{
    ArrayRef, ArrayView, Canonical, DeserializeMetadata, ExecutionCtx, IntoArray, MaskFuture,
    SerializeMetadata, VortexSessionExecute,
};
use vortex::buffer::{BitBufferMut, Buffer};
use vortex::dtype::{
    DType, DecimalType, Field, FieldName, FieldNames, FieldPath, FieldPathSet, Nullability, PType,
    StructFields,
};
use vortex::error::{VortexExpect, VortexResult, vortex_bail, vortex_ensure, vortex_err};
use vortex::expr::pruning::{checked_pruning_expr, field_path_stat_field_name};
use vortex::expr::stats::Stat;
use vortex::expr::{Expression, get_item, root};
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::collect::CollectStrategy;
use vortex::layout::layouts::compressed::CompressingStrategy;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::layout::layouts::table::TableStrategy;
use vortex::layout::layouts::zoned::StatsAccumulator;
use vortex::layout::layouts::zoned::zone_map::ZoneMap;
use vortex::layout::segments::{SegmentId, SegmentSinkRef, SegmentSource};
use vortex::layout::sequence::{
    SendableSequentialStream, SequencePointer, SequentialArrayStreamExt, SequentialStreamAdapter,
    SequentialStreamExt,
};
use vortex::layout::{
    IntoLayout, LayoutChildType, LayoutChildren, LayoutEncodingRef, LayoutId, LayoutReader,
    LayoutReaderContext, LayoutReaderRef, LayoutRef, LayoutStrategy, LazyReaderChildren, RowSplits,
    SplitRange, VTable, vtable,
};
use vortex::mask::Mask;
use vortex::session::VortexSession;
use vortex::session::registry::ReadContext;
use vortex_btrblocks::schemes::float::ALPRDScheme;
use vortex_btrblocks::schemes::string::{
    FSSTScheme, NullDominatedSparseScheme, StringConstantScheme, StringDictScheme,
};
use vortex_btrblocks::{BtrBlocksCompressor, BtrBlocksCompressorBuilder, SchemeExt};

use crate::vortex_bridgeimpl::StringZstdScheme;

pub(crate) const LAYOUT_ID: &str = "milvus.v2_zoned_row_group";
const METADATA_VERSION: u16 = 1;
const STATS_VERSION: u16 = 1;
const RG_BOUNDARIES_FIELD: &str = "__rg_boundaries";
const RG_START_FIELD: &str = "__rg_start";
const RG_LEN_FIELD: &str = "__rg_len";

static ROW_GROUP_ZONE_MAP_PRUNE_EVAL_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static ROW_GROUP_ZONE_MAP_PRUNED_ROW_GROUP_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) fn reset_row_group_zone_map_pruning_stats() {
    ROW_GROUP_ZONE_MAP_PRUNE_EVAL_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
    ROW_GROUP_ZONE_MAP_PRUNED_ROW_GROUP_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn row_group_zone_map_pruning_stats() -> (u64, u64) {
    (
        ROW_GROUP_ZONE_MAP_PRUNE_EVAL_COUNT.load(std::sync::atomic::Ordering::Relaxed),
        ROW_GROUP_ZONE_MAP_PRUNED_ROW_GROUP_COUNT.load(std::sync::atomic::Ordering::Relaxed),
    )
}

vtable!(RowGroupZoneMap);

#[derive(Debug)]
pub struct RowGroupZoneMapLayoutEncoding;

#[derive(Clone, Debug)]
pub struct RowGroupZoneMapLayout {
    dtype: DType,
    children: Arc<dyn LayoutChildren>,
    metadata: RowGroupZoneMapMetadata,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct ColumnZoneMetadata {
    pub field_name: FieldName,
    pub present_stats: Arc<[Stat]>,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct RowGroupZoneMapMetadata {
    pub version: u16,
    pub stats_version: u16,
    pub rg_count: u64,
    pub columns: Vec<ColumnZoneMetadata>,
}

impl RowGroupZoneMapMetadata {
    fn new(rg_count: u64, columns: Vec<ColumnZoneMetadata>) -> Self {
        Self {
            version: METADATA_VERSION,
            stats_version: STATS_VERSION,
            rg_count,
            columns,
        }
    }

    fn column(&self, field_name: &FieldName) -> Option<&ColumnZoneMetadata> {
        self.columns
            .iter()
            .find(|column| &column.field_name == field_name)
    }
}

impl DeserializeMetadata for RowGroupZoneMapMetadata {
    type Output = Self;

    fn deserialize(metadata: &[u8]) -> VortexResult<Self::Output> {
        let mut reader = MetadataReader::new(metadata);
        let version = reader.read_u16()?;
        let stats_version = reader.read_u16()?;
        let rg_count = reader.read_u64()?;
        let column_count = reader.read_u32()? as usize;
        let mut columns = Vec::with_capacity(column_count);

        for _ in 0..column_count {
            let field_name = FieldName::from(reader.read_string()?);
            let stat_bytes = reader.read_bytes()?;
            let present_stats = Arc::<[Stat]>::from(stats_from_bitset_bytes(stat_bytes));
            columns.push(ColumnZoneMetadata {
                field_name,
                present_stats,
            });
        }

        vortex_ensure!(
            reader.is_done(),
            "Trailing bytes in {LAYOUT_ID} metadata: {}",
            reader.remaining()
        );

        Ok(Self {
            version,
            stats_version,
            rg_count,
            columns,
        })
    }
}

impl SerializeMetadata for RowGroupZoneMapMetadata {
    fn serialize(self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.version.to_le_bytes());
        bytes.extend_from_slice(&self.stats_version.to_le_bytes());
        bytes.extend_from_slice(&self.rg_count.to_le_bytes());
        bytes.extend_from_slice(&(self.columns.len() as u32).to_le_bytes());
        for column in self.columns {
            write_string(&mut bytes, column.field_name.as_ref());
            let stat_bytes = as_stat_bitset_bytes(&column.present_stats);
            bytes.extend_from_slice(&(stat_bytes.len() as u16).to_le_bytes());
            bytes.extend_from_slice(&stat_bytes);
        }
        bytes
    }
}

struct MetadataReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MetadataReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_u16(&mut self) -> VortexResult<u16> {
        let bytes = self.read_exact(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self) -> VortexResult<u32> {
        let bytes = self.read_exact(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> VortexResult<u64> {
        let bytes = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_string(&mut self) -> VortexResult<String> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| vortex_err!("Invalid UTF-8 in {LAYOUT_ID} metadata: {e}"))
    }

    fn read_bytes(&mut self) -> VortexResult<&'a [u8]> {
        let len = self.read_u16()? as usize;
        self.read_exact(len)
    }

    fn read_exact(&mut self, len: usize) -> VortexResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| vortex_err!("Invalid {LAYOUT_ID} metadata length"))?;
        if end > self.bytes.len() {
            vortex_bail!("Truncated {LAYOUT_ID} metadata");
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn is_done(&self) -> bool {
        self.pos == self.bytes.len()
    }
}

fn write_string(bytes: &mut Vec<u8>, value: &str) {
    let len = u16::try_from(value.len()).vortex_expect("field name too long");
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

impl VTable for RowGroupZoneMap {
    type Layout = RowGroupZoneMapLayout;
    type Encoding = RowGroupZoneMapLayoutEncoding;
    type Metadata = RowGroupZoneMapMetadata;

    fn id(_encoding: &Self::Encoding) -> LayoutId {
        LayoutId::new_static(LAYOUT_ID)
    }

    fn encoding(_layout: &Self::Layout) -> LayoutEncodingRef {
        LayoutEncodingRef::new_ref(RowGroupZoneMapLayoutEncoding.as_ref())
    }

    fn row_count(layout: &Self::Layout) -> u64 {
        layout.children.child_row_count(0)
    }

    fn dtype(layout: &Self::Layout) -> &DType {
        &layout.dtype
    }

    fn metadata(layout: &Self::Layout) -> Self::Metadata {
        layout.metadata.clone()
    }

    fn segment_ids(_layout: &Self::Layout) -> Vec<SegmentId> {
        vec![]
    }

    fn nchildren(_layout: &Self::Layout) -> usize {
        2
    }

    fn child(layout: &Self::Layout, idx: usize) -> VortexResult<LayoutRef> {
        match idx {
            0 => layout.children.child(0, &layout.dtype),
            1 => layout
                .children
                .child(1, &zones_dtype(&layout.dtype, &layout.metadata)?),
            _ => vortex_bail!("Invalid {LAYOUT_ID} child index: {idx}"),
        }
    }

    fn child_type(_layout: &Self::Layout, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            1 => LayoutChildType::Auxiliary("zones".into()),
            _ => vortex::error::vortex_panic!("Invalid {LAYOUT_ID} child index: {idx}"),
        }
    }

    fn new_reader(
        layout: &Self::Layout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(RowGroupZoneMapReader::try_new(
            layout.clone(),
            name,
            segment_source,
            session,
            ctx,
        )?))
    }

    fn build(
        _encoding: &Self::Encoding,
        dtype: &DType,
        _row_count: u64,
        metadata: &RowGroupZoneMapMetadata,
        _segment_ids: Vec<SegmentId>,
        children: &dyn LayoutChildren,
        _ctx: &ReadContext,
    ) -> VortexResult<Self::Layout> {
        vortex_ensure!(
            metadata.version == METADATA_VERSION,
            "Unsupported {LAYOUT_ID} metadata version: {}",
            metadata.version
        );
        vortex_ensure!(
            metadata.stats_version == STATS_VERSION,
            "Unsupported {LAYOUT_ID} stats version: {}",
            metadata.stats_version
        );
        vortex_ensure!(
            children.nchildren() == 2,
            "{LAYOUT_ID} expected 2 children, got {}",
            children.nchildren()
        );

        Ok(RowGroupZoneMapLayout {
            dtype: dtype.clone(),
            children: children.to_arc(),
            metadata: metadata.clone(),
        })
    }
}

impl RowGroupZoneMapLayout {
    fn new(
        data: LayoutRef,
        zones: LayoutRef,
        metadata: RowGroupZoneMapMetadata,
    ) -> VortexResult<Self> {
        let dtype = data.dtype().clone();
        let expected_zones_dtype = zones_dtype(&dtype, &metadata)?;
        if zones.dtype() != &expected_zones_dtype {
            vortex_bail!(
                "Invalid {LAYOUT_ID} zones dtype: expected {}, got {}",
                expected_zones_dtype,
                zones.dtype()
            );
        }

        Ok(Self {
            dtype,
            children: Arc::new(MilvusLayoutChildren(vec![data, zones])),
            metadata,
        })
    }
}

#[derive(Clone)]
struct MilvusLayoutChildren(Vec<LayoutRef>);

impl LayoutChildren for MilvusLayoutChildren {
    fn to_arc(&self) -> Arc<dyn LayoutChildren> {
        Arc::new(self.clone())
    }

    fn child(&self, idx: usize, dtype: &DType) -> VortexResult<LayoutRef> {
        let Some(child) = self.0.get(idx) else {
            vortex_bail!("Child index out of bounds: {} of {}", idx, self.0.len());
        };
        if child.dtype() != dtype {
            vortex_bail!("Child dtype mismatch: {} != {}", child.dtype(), dtype);
        }
        Ok(child.clone())
    }

    fn child_row_count(&self, idx: usize) -> u64 {
        self.0[idx].row_count()
    }

    fn nchildren(&self) -> usize {
        self.0.len()
    }
}

// Vortex has no non-deprecated public API for reconstructing this schema. This custom layout must
// know the zones child dtype before deserializing the child, so it cannot derive the dtype from the
// child itself. Reimplementing the schema here would duplicate Vortex internals and risk silent
// drift, so keep this compatibility call until Vortex exposes a stable public replacement.
//
// TODO: On the next Vortex upgrade, verify that `ZoneMap::dtype_for_stats_table` still matches
// `StatsAccumulator::as_array()` and remains valid for reading `STATS_VERSION == 1` files.
#[allow(
    deprecated,
    reason = "the zones child dtype is required before deserialization and Vortex has no public replacement"
)]
fn zone_map_stats_table_dtype(column_dtype: &DType, present_stats: &[Stat]) -> DType {
    ZoneMap::dtype_for_stats_table(column_dtype, present_stats)
}

fn zones_dtype(dtype: &DType, metadata: &RowGroupZoneMapMetadata) -> VortexResult<DType> {
    let struct_fields = dtype
        .as_struct_fields_opt()
        .ok_or_else(|| vortex_err!("{LAYOUT_ID} data dtype must be a struct"))?;

    let mut names: Vec<FieldName> = Vec::with_capacity(metadata.columns.len() + 1);
    let mut dtypes: Vec<DType> = Vec::with_capacity(metadata.columns.len() + 1);

    for column in &metadata.columns {
        let column_dtype = struct_fields
            .field(&column.field_name)
            .ok_or_else(|| vortex_err!("Missing zonemap column {}", column.field_name))?;
        names.push(column.field_name.clone());
        dtypes.push(zone_map_stats_table_dtype(
            &column_dtype,
            &column.present_stats,
        ));
    }

    names.push(RG_BOUNDARIES_FIELD.into());
    dtypes.push(boundary_dtype());

    Ok(DType::Struct(
        StructFields::new(FieldNames::from(names), dtypes),
        Nullability::NonNullable,
    ))
}

fn boundary_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            FieldNames::from([RG_START_FIELD, RG_LEN_FIELD]),
            vec![
                DType::Primitive(PType::U64, Nullability::NonNullable),
                DType::Primitive(PType::U64, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    )
}

struct RowGroupZoneMapReader {
    layout: RowGroupZoneMapLayout,
    name: Arc<str>,
    session: VortexSession,
    // child[0] is the real data layout; child[1] is the auxiliary zones layout.
    lazy_children: LazyReaderChildren,
}

impl RowGroupZoneMapReader {
    fn try_new(
        layout: RowGroupZoneMapLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<Self> {
        let dtypes = vec![
            layout.dtype.clone(),
            zones_dtype(&layout.dtype, &layout.metadata)?,
        ];
        let names = vec![name.clone(), format!("{}.zones", name).into()];
        let lazy_children = LazyReaderChildren::new(
            layout.children.clone(),
            dtypes,
            names,
            segment_source,
            session.clone(),
            ctx.clone(),
        );

        Ok(Self {
            layout,
            name,
            session: session.clone(),
            lazy_children,
        })
    }

    fn data_child(&self) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(0)
    }

    fn zones_child(&self) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(1)
    }

    fn available_stats(&self) -> FieldPathSet {
        // checked_pruning_expr works in root scope, so expose stats as `col.min`,
        // `col.max`, etc. even though the stored ZoneMap child uses local names.
        FieldPathSet::from_iter(self.layout.metadata.columns.iter().flat_map(|column| {
            column
                .present_stats
                .iter()
                .map(|stat| FieldPath::from_name(column.field_name.clone()).push(stat.name()))
        }))
    }

    fn prune_row_group_ids(
        &self,
        expr: &Expression,
        candidate_row_group_ids: &[u64],
    ) -> VortexResult<Vec<u64>> {
        if candidate_row_group_ids.is_empty() {
            return Ok(Vec::new());
        }

        let Some((predicate, column_name, present_stats, required_stats)) =
            self.pruning_predicate_for_single_column(expr)?
        else {
            return Ok(candidate_row_group_ids.to_vec());
        };

        let column_dtype = self
            .layout
            .dtype
            .as_struct_fields_opt()
            .and_then(|fields| fields.field(&column_name))
            .ok_or_else(|| vortex_err!("Missing zonemap column {column_name}"))?;

        let rg_count = usize::try_from(self.layout.metadata.rg_count)
            .map_err(|_| vortex_err!("Too many row groups for {LAYOUT_ID}"))?;
        let zones_child = self.zones_child()?.clone();
        let session = self.session.clone();
        let zone_expr = get_item(column_name.clone(), root());
        let zone_eval = zones_child.projection_evaluation(
            &(0..self.layout.metadata.rg_count),
            &zone_expr,
            MaskFuture::new_true(rg_count),
        )?;

        let rg_prune_mask = crate::VORTEX_RT.block_on(async move {
            let mut ctx = session.create_execution_ctx();
            let zone_array = zone_eval.await?.execute::<StructArray>(&mut ctx)?;
            Self::validate_stats_table(&column_dtype, &zone_array, &present_stats)?;
            let stats_view =
                Self::build_root_stats_view_for_column(&zone_array, &required_stats)?;
            let rg_prune_mask = stats_view.apply(&predicate)?.execute::<Mask>(&mut ctx)?;
            Ok::<Mask, vortex::error::VortexError>(rg_prune_mask)
        })?;

        let mut kept = Vec::with_capacity(candidate_row_group_ids.len());
        for row_group_id in candidate_row_group_ids {
            let idx = usize::try_from(*row_group_id)
                .map_err(|_| vortex_err!("Row group id overflows usize: {row_group_id}"))?;
            if idx >= rg_prune_mask.len() {
                vortex_bail!(
                    "Row group id {} out of zonemap range {}",
                    row_group_id,
                    rg_prune_mask.len()
                );
            }
            if !rg_prune_mask.value(idx) {
                kept.push(*row_group_id);
            }
        }
        Ok(kept)
    }
}

pub(crate) fn prune_row_groups(
    layout: &LayoutRef,
    segment_source: Arc<dyn SegmentSource>,
    session: &VortexSession,
    expr: &Expression,
    candidate_row_group_ids: &[u64],
) -> VortexResult<Vec<u64>> {
    let layout = crate::vortex_bridgeimpl::unwrap_data_layout(layout)?;
    let Some(layout) = layout.as_opt::<RowGroupZoneMap>() else {
        return Ok(candidate_row_group_ids.to_vec());
    };
    let reader = RowGroupZoneMapReader::try_new(
        layout.clone(),
        "".into(),
        segment_source,
        session,
        &LayoutReaderContext::new(),
    )?;
    reader.prune_row_group_ids(expr, candidate_row_group_ids)
}

pub(crate) async fn read_row_group_zone_maps(
    layout: &LayoutRef,
    segment_source: Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<Option<ArrayRef>> {
    let layout = crate::vortex_bridgeimpl::unwrap_data_layout(layout)?;
    let Some(layout) = layout.as_opt::<RowGroupZoneMap>() else {
        return Ok(None);
    };
    let rg_count = usize::try_from(layout.metadata.rg_count)
        .map_err(|_| vortex_err!("Too many row groups for {LAYOUT_ID}"))?;
    let reader = RowGroupZoneMapReader::try_new(
        layout.clone(),
        LAYOUT_ID.into(),
        segment_source,
        session,
        &LayoutReaderContext::default(),
    )?;
    reader
        .zones_child()?
        .projection_evaluation(
            &(0..layout.metadata.rg_count),
            &root(),
            MaskFuture::new_true(rg_count),
        )?
        .await
        .map(Some)
}

impl LayoutReader for RowGroupZoneMapReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        &self.layout.dtype
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[vortex::dtype::FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.data_child()?
            .register_splits(field_mask, split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        // Always preserve pruning behavior from the data child. RowGroupZoneMap pruning
        // can only further narrow the mask when the filter is safely mappable to one column.
        let data_eval = self
            .data_child()?
            .pruning_evaluation(row_range, expr, mask.clone())?;

        let Some((predicate, column_name, present_stats, required_stats)) =
            self.pruning_predicate_for_single_column(expr)?
        else {
            return Ok(data_eval);
        };

        let column_dtype = self
            .layout
            .dtype
            .as_struct_fields_opt()
            .and_then(|fields| fields.field(&column_name))
            .ok_or_else(|| vortex_err!("Missing zonemap column {column_name}"))?;

        let rg_count = usize::try_from(self.layout.metadata.rg_count)
            .map_err(|_| vortex_err!("Too many row groups for {LAYOUT_ID}"))?;
        let zones_child = self.zones_child()?.clone();
        let session = self.session.clone();
        let zone_expr = get_item(column_name.clone(), root());
        let boundary_expr = get_item(RG_BOUNDARIES_FIELD, root());
        // This first version reads the full selected column ZoneMap and full boundary table.
        // They are small side data compared with row-group payloads, and keeping them whole
        // avoids a second index just to map row ranges back to row-group ids.
        let zone_eval = zones_child.projection_evaluation(
            &(0..self.layout.metadata.rg_count),
            &zone_expr,
            MaskFuture::new_true(rg_count),
        )?;
        let boundary_eval = zones_child.projection_evaluation(
            &(0..self.layout.metadata.rg_count),
            &boundary_expr,
            MaskFuture::new_true(rg_count),
        )?;

        let input_mask = mask.clone();
        let row_range = row_range.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            let mut ctx = session.create_execution_ctx();
            let zone_array = zone_eval.await?.execute::<StructArray>(&mut ctx)?;
            // Validate that the stored per-column stats table still matches Vortex ZoneMap
            // shape before evaluating the root-scope pruning predicate against it.
            Self::validate_stats_table(&column_dtype, &zone_array, &present_stats)?;
            let stats_view =
                Self::build_root_stats_view_for_column(&zone_array, &required_stats)?;
            let rg_prune_mask = stats_view.apply(&predicate)?.execute::<Mask>(&mut ctx)?;
            ROW_GROUP_ZONE_MAP_PRUNE_EVAL_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ROW_GROUP_ZONE_MAP_PRUNED_ROW_GROUP_COUNT.fetch_add(
                rg_prune_mask.true_count() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            let boundaries = boundary_eval.await?.execute::<StructArray>(&mut ctx)?;
            let starts = boundaries
                .unmasked_field_by_name(RG_START_FIELD)?
                .clone()
                .execute::<PrimitiveArray>(&mut ctx)?
                .as_slice::<u64>()
                .to_vec();
            let lens = boundaries
                .unmasked_field_by_name(RG_LEN_FIELD)?
                .clone()
                .execute::<PrimitiveArray>(&mut ctx)?
                .as_slice::<u64>()
                .to_vec();

            // ZoneMap pruning returns one bit per row group, while LayoutReader must return
            // one keep bit per requested row. Boundaries bridge those two granularities.
            let row_keep = Self::expand_rg_prune_mask(&starts, &lens, &rg_prune_mask, &row_range)?;
            let mut stats_mask = input_mask.bitand(&row_keep);
            if !stats_mask.all_false() {
                stats_mask = stats_mask.bitand(&data_eval.await?);
            }
            Ok(stats_mask)
        }))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        self.data_child()?.filter_evaluation(row_range, expr, mask)
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: MaskFuture,
    ) -> VortexResult<vortex::layout::ArrayFuture> {
        self.data_child()?
            .projection_evaluation(row_range, expr, mask)
    }
}

impl RowGroupZoneMapReader {
    /// Build a conservative pruning plan for one column.
    ///
    /// Vortex gives us a root-scope stats predicate. We only use it when all
    /// required stats belong to one top-level field, because the zones layout stores
    /// one independent ZoneMap table per column.
    fn pruning_predicate_for_single_column(
        &self,
        expr: &Expression,
    ) -> VortexResult<
        Option<(
            Expression,
            FieldName,
            Arc<[Stat]>,
            vortex::expr::pruning::RequiredStats,
        )>,
    > {
        let Some((predicate, required_stats)) = checked_pruning_expr(expr, &self.available_stats())
        else {
            return Ok(None);
        };

        let Some(column_name) = Self::pruning_expr_selected_field(&required_stats) else {
            return Ok(None);
        };

        let Some(column) = self.layout.metadata.column(&column_name) else {
            return Ok(None);
        };
        Ok(Some((
            predicate,
            column_name,
            column.present_stats.clone(),
            required_stats,
        )))
    }

    fn pruning_expr_selected_field(
        required_stats: &vortex::expr::pruning::RequiredStats,
    ) -> Option<FieldName> {
        let mut selected: Option<FieldName> = None;
        for field_path in required_stats.map().keys() {
            // The initial implementation supports top-level struct fields only.
            // Anything nested or synthetic stays on the conservative path.
            let [Field::Name(field_name)] = field_path.parts() else {
                return None;
            };
            match &selected {
                Some(selected) if selected != field_name => return None,
                Some(_) => {}
                None => selected = Some(field_name.clone()),
            }
        }
        selected
    }

    fn build_root_stats_view_for_column(
        zone_array: &StructArray,
        required_stats: &vortex::expr::pruning::RequiredStats,
    ) -> VortexResult<ArrayRef> {
        let mut names = Vec::new();
        let mut arrays = Vec::new();

        // checked_pruning_expr builds predicates in root stats scope, e.g. `x_max`.
        // The stored per-column ZoneMap keeps Vortex's local field names, e.g. `max`.
        // Build a cheap in-memory StructArray that renames ArrayRefs without copying data.
        for (field_path, stats) in required_stats.map() {
            for stat in stats {
                names.push(field_path_stat_field_name(field_path, *stat));
                arrays.push(zone_array.unmasked_field_by_name(stat.name())?.clone());
            }
        }

        vortex_ensure!(
            !arrays.is_empty(),
            "No required stats available for {LAYOUT_ID} pruning"
        );

        Ok(StructArray::try_new(
            FieldNames::from(names),
            arrays,
            zone_array.len(),
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn validate_stats_table(
        column_dtype: &DType,
        zone_array: &StructArray,
        present_stats: &[Stat],
    ) -> VortexResult<()> {
        let expected_dtype = zone_map_stats_table_dtype(column_dtype, present_stats);
        vortex_ensure!(
            zone_array.dtype() == &expected_dtype,
            "Array dtype does not match expected zone map dtype: {expected_dtype}"
        );
        Ok(())
    }

    fn expand_rg_prune_mask(
        starts: &[u64],
        lens: &[u64],
        rg_prune_mask: &Mask,
        row_range: &Range<u64>,
    ) -> VortexResult<Mask> {
        // rg_prune_mask uses ZoneMap semantics: true means "skip this row group".
        // The returned mask uses scan semantics: true means "keep this row".
        vortex_ensure!(
            starts.len() == lens.len(),
            "RG boundary start/len length mismatch: {} != {}",
            starts.len(),
            lens.len()
        );
        vortex_ensure!(
            starts.len() == rg_prune_mask.len(),
            "RG prune mask length mismatch: {} != {}",
            starts.len(),
            rg_prune_mask.len()
        );

        let mut out = BitBufferMut::empty();
        for (rg_idx, (&rg_start, &rg_len)) in starts.iter().zip(lens).enumerate() {
            let rg_end = rg_start
                .checked_add(rg_len)
                .ok_or_else(|| vortex_err!("RG boundary overflow"))?;
            let start = rg_start.max(row_range.start);
            let end = rg_end.min(row_range.end);
            if start >= end {
                continue;
            }
            out.append_n(!rg_prune_mask.value(rg_idx), usize::try_from(end - start)?);
        }

        let expected_len = usize::try_from(row_range.end - row_range.start)?;
        vortex_ensure!(
            out.len() == expected_len,
            "Expanded RG mask length mismatch: {} != {}",
            out.len(),
            expected_len
        );
        Ok(Mask::from_buffer(out.freeze()))
    }
}

#[derive(Clone)]
struct RowGroupSplitOptions {
    block_size_minimum: u64,
    canonicalize: bool,
}

const VARBIN_VIEW_BYTES: u64 = 16;
const LOGICAL_SIZE_SAMPLE_LIMIT: usize = 32;

fn estimated_validity_nbytes(array: &ArrayRef, len: usize) -> u64 {
    if array.dtype().is_nullable() {
        (len as u64).div_ceil(8)
    } else {
        0
    }
}

fn saturating_sum(values: impl IntoIterator<Item = u64>) -> u64 {
    values
        .into_iter()
        .fold(0u64, |sum, value| sum.saturating_add(value))
}

fn add_estimated_validity_nbytes(size: u64, array: &ArrayRef, len: usize) -> u64 {
    size.saturating_add(estimated_validity_nbytes(array, len))
}

fn decimal_width(decimal_type: DecimalType) -> u64 {
    match decimal_type {
        DecimalType::I8 => 1,
        DecimalType::I16 => 2,
        DecimalType::I32 => 4,
        DecimalType::I64 => 8,
        DecimalType::I128 => 16,
        DecimalType::I256 => 32,
    }
}

fn primitive_width(array: &ArrayRef) -> Option<u64> {
    if let DType::Primitive(ptype, _) = array.dtype() {
        Some(ptype.byte_width() as u64)
    } else {
        None
    }
}

fn primitive_usize_at(array: &ArrayRef, idx: usize) -> Option<usize> {
    let primitive = array.as_opt::<Primitive>()?;
    match primitive.ptype() {
        PType::U8 => primitive.as_slice::<u8>().get(idx).map(|v| *v as usize),
        PType::U16 => primitive.as_slice::<u16>().get(idx).map(|v| *v as usize),
        PType::U32 => primitive.as_slice::<u32>().get(idx).map(|v| *v as usize),
        PType::U64 => primitive
            .as_slice::<u64>()
            .get(idx)
            .and_then(|v| usize::try_from(*v).ok()),
        PType::I8 => primitive
            .as_slice::<i8>()
            .get(idx)
            .and_then(|v| usize::try_from(*v).ok()),
        PType::I16 => primitive
            .as_slice::<i16>()
            .get(idx)
            .and_then(|v| usize::try_from(*v).ok()),
        PType::I32 => primitive
            .as_slice::<i32>()
            .get(idx)
            .and_then(|v| usize::try_from(*v).ok()),
        PType::I64 => primitive
            .as_slice::<i64>()
            .get(idx)
            .and_then(|v| usize::try_from(*v).ok()),
        PType::F16 | PType::F32 | PType::F64 => None,
    }
}

fn primitive_range_width(array: &ArrayRef, len: usize) -> u64 {
    primitive_width(array)
        .map(|width| width.saturating_mul(len as u64))
        .unwrap_or_else(|| array.nbytes() as u64)
}

fn offset_span(
    offsets: &ArrayRef,
    start_idx: usize,
    end_idx: usize,
) -> Option<std::ops::Range<usize>> {
    let start = primitive_usize_at(offsets, start_idx)?;
    let end = primitive_usize_at(offsets, end_idx)?;
    (start <= end).then_some(start..end)
}

fn sampled_indices(range: std::ops::Range<usize>, max_samples: usize) -> Vec<usize> {
    let len = range.end.saturating_sub(range.start);
    if len == 0 || max_samples == 0 {
        return Vec::new();
    }
    if len <= max_samples {
        return range.collect();
    }
    if max_samples == 1 {
        return vec![range.start];
    }

    let last = len - 1;
    let slots = max_samples - 1;
    let mut indices = Vec::with_capacity(max_samples);
    let mut previous = None;

    for slot in 0..max_samples {
        let offset = slot.saturating_mul(last).div_ceil(slots);
        let idx = range.start + offset;
        if previous != Some(idx) {
            indices.push(idx);
            previous = Some(idx);
        }
    }

    indices
}

fn scale_sampled_bytes(
    sampled_total_bytes: u64,
    sample_count: usize,
    max_sampled_bytes: u64,
    full_count: usize,
) -> u64 {
    if sample_count == 0 || full_count == 0 {
        return 0;
    }

    sampled_total_bytes
        .saturating_mul(full_count as u64)
        .div_ceil(sample_count as u64)
        .max(max_sampled_bytes)
}

fn estimated_varbinview_size_range(
    array: &ArrayRef,
    varbinview: ArrayView<'_, VarBinView>,
    range: std::ops::Range<usize>,
) -> u64 {
    let len = range.end.saturating_sub(range.start);
    let samples = sampled_indices(range, LOGICAL_SIZE_SAMPLE_LIMIT);
    let mut sampled_outlined_bytes = 0u64;
    let mut max_sampled_outlined_bytes = 0u64;

    for view in samples
        .iter()
        .filter_map(|idx| varbinview.views().get(*idx))
        .filter(|view| !view.is_inlined())
    {
        let outlined_bytes = u64::from(view.len());
        sampled_outlined_bytes = sampled_outlined_bytes.saturating_add(outlined_bytes);
        max_sampled_outlined_bytes = max_sampled_outlined_bytes.max(outlined_bytes);
    }

    (len as u64)
        .saturating_mul(VARBIN_VIEW_BYTES)
        .saturating_add(scale_sampled_bytes(
            sampled_outlined_bytes,
            samples.len(),
            max_sampled_outlined_bytes,
            len,
        ))
        .saturating_add(estimated_validity_nbytes(array, len))
}

fn estimated_listview_size_range(
    array: &ArrayRef,
    listview: ArrayView<'_, ListView>,
    range: std::ops::Range<usize>,
) -> u64 {
    let len = range.end.saturating_sub(range.start);
    let offsets = listview.offsets();
    let sizes = listview.sizes();

    if len == 0 {
        return estimated_validity_nbytes(array, len);
    }

    if listview.is_zero_copy_to_list() {
        let start = primitive_usize_at(offsets, range.start);
        let end = range.end.checked_sub(1).and_then(|last_idx| {
            let offset = primitive_usize_at(offsets, last_idx)?;
            let size = primitive_usize_at(sizes, last_idx)?;
            offset.checked_add(size)
        });

        if let (Some(start), Some(end)) = (start, end)
            && start <= end
        {
            return add_estimated_validity_nbytes(
                saturating_sum([
                    primitive_range_width(offsets, len),
                    primitive_range_width(sizes, len),
                    estimated_logical_uncompressed_size_range(
                        listview.elements(),
                        start..end,
                    ),
                ]),
                array,
                len,
            );
        }
    }

    let samples = sampled_indices(range, LOGICAL_SIZE_SAMPLE_LIMIT);
    let mut sampled_element_bytes_total = 0u64;
    let mut max_sampled_element_bytes = 0u64;

    for idx in &samples {
        let Some(offset) = primitive_usize_at(offsets, *idx) else {
            return add_estimated_validity_nbytes(
                saturating_sum([
                    primitive_range_width(offsets, len),
                    primitive_range_width(sizes, len),
                    estimated_logical_uncompressed_size(listview.elements()),
                ]),
                array,
                len,
            );
        };
        let Some(size) = primitive_usize_at(sizes, *idx) else {
            return add_estimated_validity_nbytes(
                saturating_sum([
                    primitive_range_width(offsets, len),
                    primitive_range_width(sizes, len),
                    estimated_logical_uncompressed_size(listview.elements()),
                ]),
                array,
                len,
            );
        };
        let Some(end) = offset.checked_add(size) else {
            return add_estimated_validity_nbytes(
                saturating_sum([
                    primitive_range_width(offsets, len),
                    primitive_range_width(sizes, len),
                    estimated_logical_uncompressed_size(listview.elements()),
                ]),
                array,
                len,
            );
        };

        let sampled_element_bytes =
            estimated_logical_uncompressed_size_range(listview.elements(), offset..end);
        sampled_element_bytes_total =
            sampled_element_bytes_total.saturating_add(sampled_element_bytes);
        max_sampled_element_bytes = max_sampled_element_bytes.max(sampled_element_bytes);
    }

    primitive_range_width(offsets, len)
        .saturating_add(primitive_range_width(sizes, len))
        .saturating_add(scale_sampled_bytes(
            sampled_element_bytes_total,
            samples.len(),
            max_sampled_element_bytes,
            len,
        ))
        .saturating_add(estimated_validity_nbytes(array, len))
}

// Row-group splitting needs a cheap logical size estimate for arrays that may be
// zero-copy slices retaining large backing buffers. This function is restricted
// to read-only metadata/buffer inspection; it must not canonicalize, compact,
// copy, or mutate the input array.
fn estimated_logical_uncompressed_size(array: &ArrayRef) -> u64 {
    estimated_logical_uncompressed_size_range(array, 0..array.len())
}

fn has_range_dependent_logical_size(array: &ArrayRef) -> bool {
    if array.as_opt::<Chunked>().is_some()
        || array.as_opt::<VarBin>().is_some()
        || array.as_opt::<VarBinView>().is_some()
        || array.as_opt::<List>().is_some()
        || array.as_opt::<ListView>().is_some()
    {
        return true;
    }

    if let Some(struct_array) = array.as_opt::<Struct>() {
        return struct_array
            .iter_unmasked_fields()
            .any(has_range_dependent_logical_size);
    }

    if let Some(masked) = array.as_opt::<Masked>() {
        return has_range_dependent_logical_size(masked.child());
    }

    if let Some(fsl) = array.as_opt::<FixedSizeList>() {
        return has_range_dependent_logical_size(fsl.elements());
    }

    if let Some(ext) = array.as_opt::<Extension>() {
        return has_range_dependent_logical_size(ext.storage_array());
    }

    false
}

fn estimated_split_remainder_size(
    original: &ArrayRef,
    remainder: &ArrayRef,
    original_est_bytes: u64,
    original_len: usize,
) -> u64 {
    if has_range_dependent_logical_size(original) {
        estimated_logical_uncompressed_size(remainder)
    } else {
        original_est_bytes.saturating_mul(remainder.len() as u64) / original_len as u64
    }
}

fn estimated_logical_uncompressed_size_range(
    array: &ArrayRef,
    range: std::ops::Range<usize>,
) -> u64 {
    let len = range.end.saturating_sub(range.start);

    match array.dtype() {
        DType::Null => return 0,
        DType::Bool(_) => {
            return add_estimated_validity_nbytes((len as u64).div_ceil(8), array, len);
        }
        DType::Primitive(ptype, _) => {
            return add_estimated_validity_nbytes(
                (len as u64).saturating_mul(ptype.byte_width() as u64),
                array,
                len,
            );
        }
        _ => {}
    }

    if let Some(decimal) = array.as_opt::<Decimal>() {
        return add_estimated_validity_nbytes(
            (len as u64).saturating_mul(decimal_width(decimal.values_type())),
            array,
            len,
        );
    }

    if let Some(constant) = array.as_opt::<Constant>() {
        return add_estimated_validity_nbytes(
            (constant.scalar().approx_nbytes() as u64).saturating_mul(len as u64),
            array,
            len,
        );
    }

    if let Some(chunked) = array.as_opt::<Chunked>() {
        let remaining = range.clone();
        let mut size = 0u64;
        let mut chunk_start = 0usize;
        for chunk in chunked.chunks() {
            let chunk_end = chunk_start.saturating_add(chunk.len());
            let start = remaining.start.max(chunk_start);
            let end = remaining.end.min(chunk_end);
            if start < end {
                size = size.saturating_add(estimated_logical_uncompressed_size_range(
                    &chunk,
                    (start - chunk_start)..(end - chunk_start),
                ));
            }
            if chunk_end >= remaining.end {
                break;
            }
            chunk_start = chunk_end;
        }
        return size;
    }

    if let Some(struct_array) = array.as_opt::<Struct>() {
        let field_bytes = saturating_sum(struct_array.iter_unmasked_fields().map(|field| {
            estimated_logical_uncompressed_size_range(field, range.clone())
        }));
        return add_estimated_validity_nbytes(field_bytes, array, len);
    }

    if let Some(dict) = array.as_opt::<Dict>() {
        if dict.values().is_empty() {
            return estimated_validity_nbytes(array, len);
        }
        let value_bytes = estimated_logical_uncompressed_size(dict.values());
        let avg_value_bytes = value_bytes.div_ceil(dict.values().len() as u64);
        return add_estimated_validity_nbytes(
            avg_value_bytes.saturating_mul(len as u64),
            array,
            len,
        );
    }

    if let Some(masked) = array.as_opt::<Masked>() {
        return add_estimated_validity_nbytes(
            estimated_logical_uncompressed_size_range(masked.child(), range.clone()),
            array,
            len,
        );
    }

    if let Some(varbin) = array.as_opt::<VarBin>() {
        let offsets = varbin.offsets();
        let offset_bytes = primitive_range_width(offsets, len.saturating_add(1));
        let data_bytes = offset_span(offsets, range.start, range.end)
            .map(|span| span.len() as u64)
            .unwrap_or_else(|| varbin.bytes().len() as u64);
        return add_estimated_validity_nbytes(offset_bytes.saturating_add(data_bytes), array, len);
    }

    if let Some(varbinview) = array.as_opt::<VarBinView>() {
        return estimated_varbinview_size_range(array, varbinview, range);
    }

    if let Some(list) = array.as_opt::<List>() {
        let offsets = list.offsets();
        let offset_bytes = primitive_range_width(offsets, len.saturating_add(1));
        let element_bytes = offset_span(offsets, range.start, range.end)
            .map(|span| estimated_logical_uncompressed_size_range(list.elements(), span))
            .unwrap_or_else(|| estimated_logical_uncompressed_size(list.elements()));
        return add_estimated_validity_nbytes(
            offset_bytes.saturating_add(element_bytes),
            array,
            len,
        );
    }

    if let Some(listview) = array.as_opt::<ListView>() {
        return estimated_listview_size_range(array, listview, range);
    }

    if let Some(fsl) = array.as_opt::<FixedSizeList>() {
        let start = range.start.saturating_mul(fsl.list_size() as usize);
        let end = range.end.saturating_mul(fsl.list_size() as usize);
        return add_estimated_validity_nbytes(
            estimated_logical_uncompressed_size_range(fsl.elements(), start..end),
            array,
            len,
        );
    }

    if let Some(ext) = array.as_opt::<Extension>() {
        return estimated_logical_uncompressed_size_range(ext.storage_array(), range);
    }

    array.nbytes() as u64
}

struct RowGroupBuffer {
    data: std::collections::VecDeque<(ArrayRef, u64)>,
    nbytes: u64,
    block_size_minimum: u64,
}

impl RowGroupBuffer {
    fn new(block_size_minimum: u64) -> Self {
        Self {
            data: std::collections::VecDeque::new(),
            nbytes: 0,
            block_size_minimum,
        }
    }

    fn push(&mut self, chunk: ArrayRef) {
        let nbytes = estimated_logical_uncompressed_size(&chunk);
        self.nbytes = self.nbytes.saturating_add(nbytes);
        self.data.push_back((chunk, nbytes));
    }

    fn have_enough(&self) -> bool {
        self.nbytes >= self.block_size_minimum
    }

    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    fn drain_one_group(
        &mut self,
        dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Option<ArrayRef>> {
        if self.data.is_empty() {
            return Ok(None);
        }

        let mut group = Vec::new();
        let mut group_bytes = 0u64;

        while let Some((chunk, est_bytes)) = self.data.pop_front() {
            let chunk_len = chunk.len();
            self.nbytes = self.nbytes.saturating_sub(est_bytes);

            if group_bytes.saturating_add(est_bytes) <= self.block_size_minimum {
                group_bytes = group_bytes.saturating_add(est_bytes);
                group.push(chunk);
                if group_bytes >= self.block_size_minimum {
                    break;
                }
            } else {
                let space_left = self.block_size_minimum - group_bytes;
                let rows_to_take = if est_bytes > 0 {
                    space_left
                        .saturating_mul(chunk_len as u64)
                        .div_ceil(est_bytes) as usize
                } else {
                    chunk_len
                }
                .max(1)
                .min(chunk_len);

                group.push(chunk.slice(0..rows_to_take)?);

                if rows_to_take < chunk_len {
                    let right = chunk.slice(rows_to_take..chunk_len)?;
                    let right_est = estimated_split_remainder_size(
                        &chunk,
                        &right,
                        est_bytes,
                        chunk_len,
                    );
                    self.nbytes = self.nbytes.saturating_add(right_est);
                    self.data.push_front((right, right_est));
                }
                break;
            }
        }

        let chunked = ChunkedArray::try_new(group, dtype.clone())?;
        let mut ctx = session.create_execution_ctx();
        Ok(Some(
            chunked
                .into_array()
                .execute::<Canonical>(&mut ctx)?
                .into_array(),
        ))
    }
}

fn split_stream_into_row_groups<F>(
    stream: SendableSequentialStream,
    options: RowGroupSplitOptions,
    session: VortexSession,
    on_row_group_emitted: F,
) -> SendableSequentialStream
where
    F: Fn(&ArrayRef) -> VortexResult<()> + Send + 'static,
{
    let dtype = stream.dtype().clone();
    let stream = if options.canonicalize {
        let canonicalize_session = session.clone();
        SequentialStreamAdapter::new(
            dtype.clone(),
            stream.map(move |chunk| {
                let (sequence_id, chunk) = chunk?;
                let mut ctx = canonicalize_session.create_execution_ctx();
                VortexResult::Ok((
                    sequence_id,
                    chunk.execute::<Canonical>(&mut ctx)?.into_array(),
                ))
            }),
        )
        .sendable()
    } else {
        stream
    };

    let dtype_clone = dtype.clone();
    let block_size_minimum = options.block_size_minimum;
    let row_group_stream = try_stream! {
        let stream = stream.peekable();
        pin_mut!(stream);
        let mut buffer = RowGroupBuffer::new(block_size_minimum);

        while let Some(chunk) = stream.as_mut().next().await {
            let (sequence_id, chunk) = chunk?;
            let mut sp = sequence_id.descend();

            if !chunk.is_empty() {
                buffer.push(chunk);
            }

            let is_eof = stream.as_mut().peek().await.is_none();
            while buffer.have_enough() || (is_eof && !buffer.is_empty()) {
                if let Some(row_group) = buffer.drain_one_group(&dtype_clone, &session)? {
                    on_row_group_emitted(&row_group)?;
                    yield (sp.advance(), row_group)
                } else {
                    break;
                }
            }
        }
    };

    SequentialStreamAdapter::new(dtype, row_group_stream).sendable()
}

// V2 writer layout-strategy topology.
//
// Stream items are `(SequenceId, ArrayRef)`. Arrows below describe the stream passed to the next
// `LayoutStrategy`; returned `LayoutRef`s flow in the opposite direction. `BtrBlocksCompressor`
// is compressor configuration, not a `LayoutStrategy`.
//
// CORE STREAM TRANSFORMS
//
//   singleton stream:
//     A `SendableSequentialStream` containing exactly one `(SequenceId, ArrayRef)` item.
//
//   [ChunkedLayoutStrategy]:
//     in: stream<chunk>
//     child input: one singleton stream<chunk> per existing input item
//     return: ChunkedLayout<child LayoutRef>, or the only child LayoutRef for one input item
//     role: partition the stream on its existing chunk/row-range axis; it does not slice or merge
//           an ArrayRef and does not choose row-group boundaries
//
//   [TableStrategy]:
//     in: stream<Struct chunk>
//     child inputs: one stream per field, plus a validity stream for a nullable Struct
//     return: StructLayout<field LayoutRef>
//     role: transpose the Struct stream on its field/column axis; each field stream retains one
//           item per input Struct chunk, and nested Struct fields recurse through TableStrategy
//
//   [ChunkedLayoutStrategy] -> [TableStrategy] means chunks/row ranges first, then columns.
//   [TableStrategy] -> [ChunkedLayoutStrategy] means columns first, then chunks/row ranges.
//
// ROOT
//
//   stream<Struct batch>
//   ├── zone maps disabled
//   │   └── [RowGroupSplitStrategy]
//   │       ├── in: stream<Struct batch>
//   │       ├── child input: stream<canonical Struct row group>
//   │       │   └── {DATA} -> data LayoutRef
//   │       └── return: data LayoutRef (no layout node of its own)
//   │
//   └── zone maps enabled
//       └── [RowGroupZoneMapStrategy]
//           ├── in: stream<Struct batch>
//           ├── data child input: stream<canonical Struct row group>
//           │   └── {DATA} -> data LayoutRef
//           ├── zones child input, after {DATA} completes:
//           │   singleton stream<Struct {
//           │     <column>: ZoneMap stats Struct,
//           │     __rg_boundaries: Struct<__rg_start: u64, __rg_len: u64>
//           │   }, rows = row-group count>
//           │   └── {ZONES} -> zones LayoutRef
//           └── return:
//               ├── RowGroupZoneMapLayout<data LayoutRef, zones LayoutRef>
//               └── data LayoutRef when no column has usable ZoneMap statistics
//
// DATA
//
//   stream<canonical Struct row group>
//   └── [ChunkedLayoutStrategy] (outer, row-group level; max concurrent children = 1)
//       ├── child input per row group: singleton stream<Struct row group>
//       │   └── [TableStrategy]
//       │       ├── nullable Struct validity: stream<Bool validity>
//       │       │   └── [CollectStrategy] -> singleton stream<Chunked Bool validity>
//       │       │       └── [CompressingStrategy] (BtrBlocks defaults minus ALP-RD)
//       │       │           └── singleton stream<compressed Bool validity>
//       │       │               └── [FlatLayoutStrategy] (inline array node) -> FlatLayout
//       │       ├── nested Struct field: stream<Struct field>
//       │       │   └── [TableStrategy] recursively -> StructLayout
//       │       ├── non-Struct field: stream<field>
//       │       │   └── [ChunkedLayoutStrategy] (inner, field-chunk level)
//       │       │       ├── child input per chunk: singleton stream<field>
//       │       │       │   └── [PredefinedFlatDataStrategy]
//       │       │       │       ├── FixedSizeList
//       │       │       │       │   └── [FlatLayoutStrategy] (inline array node) -> FlatLayout
//       │       │       │       └── other dtype
//       │       │       │           └── [CompressingStrategy] (BtrBlocks defaults minus ALP-RD)
//       │       │       │               └── singleton stream<compressed field>
//       │       │       │                   └── [FlatLayoutStrategy] (inline array node)
//       │       │       │                       └── FlatLayout
//       │       │       └── return: ChunkedLayout, or its only child LayoutRef for one chunk
//       │       └── return: StructLayout for one row group
//       └── return: ChunkedLayout<StructLayout per row group>, or the only StructLayout
//
// ZONES
//
//   singleton stream<zones Struct, rows = row-group count>
//   └── [TableStrategy]
//       ├── nested ZoneMap or __rg_boundaries Struct: stream<Struct field>
//       │   └── [TableStrategy] recursively -> StructLayout
//       ├── nullable Struct validity, when present: stream<Bool validity>
//       │   └── [CollectStrategy] -> singleton stream<Chunked Bool validity>
//       │       └── [CompressingStrategy] (BtrBlocks defaults)
//       │           └── singleton stream<compressed Bool validity>
//       │               └── [FlatLayoutStrategy] (array node not inlined) -> FlatLayout
//       ├── ZoneMap-stat or boundary leaf: stream<leaf>
//       │   └── [CompressingStrategy] (BtrBlocks defaults)
//       │       └── singleton stream<compressed leaf>
//       │           └── [FlatLayoutStrategy] (array node not inlined) -> FlatLayout
//       └── return: zones StructLayout
//
// LAYOUT RESULTS
//
//   [RowGroupZoneMapStrategy] -> RowGroupZoneMapLayout
//   [ChunkedLayoutStrategy]   -> ChunkedLayout, or its only child LayoutRef for one chunk
//   [TableStrategy]           -> StructLayout
//   [FlatLayoutStrategy]      -> FlatLayout backed by one segment
//
//   [RowGroupSplitStrategy], [CollectStrategy], [CompressingStrategy], and
//   [PredefinedFlatDataStrategy] only transform or route streams and return their child LayoutRef.
//   The stats-enabled root writes DATA to completion before ZONES, so all data segments precede
//   all ZoneMap and row-group-boundary segments.

/// Splits a stream of arrays into byte-size row groups without building ZoneMap side data.
/// This is a stream adapter and returns its child's layout directly.
struct RowGroupSplitStrategy {
    child: Arc<dyn LayoutStrategy>,
    options: RowGroupSplitOptions,
}

impl RowGroupSplitStrategy {
    fn new(child: Arc<dyn LayoutStrategy>, options: RowGroupSplitOptions) -> Self {
        Self { child, options }
    }
}

#[async_trait]
impl LayoutStrategy for RowGroupSplitStrategy {
    async fn write_stream(
        &self,
        ctx: ArrayContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let row_group_stream = split_stream_into_row_groups(
            stream,
            self.options.clone(),
            session.clone(),
            |_: &ArrayRef| Ok(()),
        );

        self.child
            .write_stream(ctx, segment_sink, row_group_stream, eof, session)
            .await
    }

    fn buffered_bytes(&self) -> u64 {
        self.child.buffered_bytes()
    }
}

/// Builds the row-group data layout and its row-group ZoneMap side data. This strategy writes the
/// data child first, writes the zones child second, and returns the custom root layout described
/// in the topology above.
pub struct RowGroupZoneMapStrategy {
    data_child: Arc<dyn LayoutStrategy>,
    zones_child: Arc<dyn LayoutStrategy>,
    row_group_options: RowGroupSplitOptions,
    stats: Arc<[Stat]>,
    max_variable_length_statistics_size: usize,
}

impl RowGroupZoneMapStrategy {
    fn new(
        data_child: Arc<dyn LayoutStrategy>,
        zones_child: Arc<dyn LayoutStrategy>,
        row_group_options: RowGroupSplitOptions,
        stats: Arc<[Stat]>,
        max_variable_length_statistics_size: usize,
    ) -> Self {
        Self {
            data_child,
            zones_child,
            row_group_options,
            stats,
            max_variable_length_statistics_size,
        }
    }
}

struct StatsBuildState {
    column_names: Vec<FieldName>,
    accumulators: Vec<StatsAccumulator>,
    rg_starts: Vec<u64>,
    rg_lens: Vec<u64>,
    next_row: u64,
    stats: Arc<[Stat]>,
    ctx: ExecutionCtx,
}

fn row_group_zone_map_stats(stats: &[Stat]) -> Arc<[Stat]> {
    stats
        .iter()
        .copied()
        .filter(|stat| {
            matches!(
                stat,
                Stat::Min | Stat::Max | Stat::Sum | Stat::NullCount | Stat::NaNCount
            )
        })
        .collect()
}

impl StatsBuildState {
    fn new(
        dtype: &DType,
        stats: Arc<[Stat]>,
        max_variable_length_statistics_size: usize,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let stats = row_group_zone_map_stats(&stats);
        let struct_fields = dtype
            .as_struct_fields_opt()
            .ok_or_else(|| vortex_err!("{LAYOUT_ID} writer requires struct input"))?;
        // The boundaries table is a synthetic child under the zones struct.
        // Reject an input column with the same name so the serialized layout
        // has an unambiguous column-to-zone-map mapping.
        if struct_fields.find(RG_BOUNDARIES_FIELD).is_some() {
            vortex_bail!("Input schema field {RG_BOUNDARIES_FIELD} is reserved by {LAYOUT_ID}");
        }

        // Keep one Vortex StatsAccumulator per input column. Each accumulator
        // produces a standalone Vortex-compatible ZoneMap table whose row
        // count is the number of row groups, rather than building a custom
        // wide stats table across all columns.
        let mut column_names = Vec::with_capacity(struct_fields.nfields());
        let mut accumulators = Vec::with_capacity(struct_fields.nfields());
        for idx in 0..struct_fields.nfields() {
            let field_name = struct_fields
                .field_name(idx)
                .vortex_expect("field index checked")
                .clone();
            let field_dtype = struct_fields
                .field_by_index(idx)
                .vortex_expect("field index checked");
            column_names.push(field_name);
            accumulators.push(StatsAccumulator::new(
                &field_dtype,
                &stats,
                max_variable_length_statistics_size,
            ));
        }

        Ok(Self {
            column_names,
            accumulators,
            rg_starts: Vec::new(),
            rg_lens: Vec::new(),
            next_row: 0,
            stats,
            ctx: session.create_execution_ctx(),
        })
    }

    fn push_row_group(&mut self, row_group: &ArrayRef) -> VortexResult<()> {
        let rg_start = self.next_row;
        let rg_len = row_group.len() as u64;
        self.next_row = self
            .next_row
            .checked_add(rg_len)
            .ok_or_else(|| vortex_err!("row count overflow"))?;

        // This is called by split_stream_into_row_groups before the row group
        // is yielded to the data child strategy. The StructArray clone shares
        // the same field ArrayRefs as row_group, so computing statistics here
        // stores them in each field array's statistics cache.
        //
        // The zone-map accumulator reads those cached values via
        // push_chunk_without_compute, matching Vortex ZonedStrategy's
        // "compute before child write" pattern. Downstream data layout
        // strategies also receive the same field ArrayRefs and can observe the
        // cached field-level stats if they consult array.statistics().
        let Self {
            accumulators,
            stats,
            ctx,
            ..
        } = self;
        let struct_row_group = row_group.clone().execute::<StructArray>(ctx)?;
        for (field, accumulator) in struct_row_group
            .iter_unmasked_fields()
            .zip(accumulators.iter_mut())
        {
            field.statistics().compute_all(stats, ctx)?;
            accumulator.push_chunk_without_compute(field)?;
        }

        self.rg_starts.push(rg_start);
        self.rg_lens.push(rg_len);
        Ok(())
    }

    fn finish(&mut self) -> VortexResult<Option<(StructArray, RowGroupZoneMapMetadata)>> {
        let rg_count = self.rg_starts.len();
        let mut zone_names = Vec::new();
        let mut zone_arrays = Vec::new();
        let mut metadata_columns = Vec::new();

        // Finalize each per-column accumulator independently. Columns whose
        // dtype cannot produce any requested stats simply do not get a ZoneMap
        // child, and are omitted from metadata so pruning treats them as
        // unavailable.
        for (column_name, accumulator) in self.column_names.iter().zip(self.accumulators.iter_mut())
        {
            let Some((zone_array, present_stats)) = accumulator.as_array()? else {
                continue;
            };
            if present_stats.is_empty() {
                continue;
            }
            zone_names.push(column_name.clone());
            zone_arrays.push(zone_array.into_array());
            metadata_columns.push(ColumnZoneMetadata {
                field_name: column_name.clone(),
                present_stats,
            });
        }

        if metadata_columns.is_empty() {
            return Ok(None);
        }

        // Keep row-group boundaries separate from per-column ZoneMap tables.
        // ZoneMap children preserve Vortex's dtype/field semantics, while this
        // synthetic table only maps RG-level pruning masks back to row ranges.
        let boundaries = boundary_array(&self.rg_starts, &self.rg_lens)?;
        zone_names.push(RG_BOUNDARIES_FIELD.into());
        zone_arrays.push(boundaries.into_array());

        // The zones struct has one row per row group. Metadata records only
        // the columns that actually have ZoneMap children plus their
        // present_stats, matching the validation needed by ZoneMap::try_new.
        let zones = StructArray::try_new(
            FieldNames::from(zone_names),
            zone_arrays,
            rg_count,
            Validity::NonNullable,
        )?;
        let metadata = RowGroupZoneMapMetadata::new(rg_count as u64, metadata_columns);
        Ok(Some((zones, metadata)))
    }
}

fn push_stats_state(
    stats_state: &Arc<Mutex<StatsBuildState>>,
    row_group: &ArrayRef,
) -> VortexResult<()> {
    stats_state
        .lock()
        .map_err(|_| vortex_err!("StatsBuildState mutex poisoned"))?
        .push_row_group(row_group)
}

fn boundary_array(starts: &[u64], lens: &[u64]) -> VortexResult<StructArray> {
    vortex_ensure!(
        starts.len() == lens.len(),
        "RG boundary start/len length mismatch: {} != {}",
        starts.len(),
        lens.len()
    );
    let starts = PrimitiveArray::new(Buffer::copy_from(starts), Validity::NonNullable).into_array();
    let lens = PrimitiveArray::new(Buffer::copy_from(lens), Validity::NonNullable).into_array();
    let len = starts.len();
    StructArray::try_new(
        FieldNames::from([RG_START_FIELD, RG_LEN_FIELD]),
        vec![starts, lens],
        len,
        Validity::NonNullable,
    )
}

#[async_trait]
impl LayoutStrategy for RowGroupZoneMapStrategy {
    async fn write_stream(
        &self,
        ctx: ArrayContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let stats_state = Arc::new(Mutex::new(StatsBuildState::new(
            &dtype,
            self.stats.clone(),
            self.max_variable_length_statistics_size,
            session,
        )?));

        let stats_state_for_stream = stats_state.clone();
        let row_group_stream = split_stream_into_row_groups(
            stream,
            self.row_group_options.clone(),
            session.clone(),
            move |row_group| push_stats_state(&stats_state_for_stream, row_group),
        );

        let data_eof = eof.split_off();
        let data_layout = self
            .data_child
            .write_stream(
                ctx.clone(),
                segment_sink.clone(),
                row_group_stream,
                data_eof,
                session,
            )
            .await?;

        let Some((zones_array, metadata)) = stats_state
            .lock()
            .map_err(|_| vortex_err!("StatsBuildState mutex poisoned"))?
            .finish()?
        else {
            return Ok(data_layout);
        };

        let zones_stream = zones_array
            .into_array()
            .to_array_stream()
            .sequenced(eof.split_off());
        let zones_layout = self
            .zones_child
            .write_stream(ctx, segment_sink, zones_stream, eof, session)
            .await?;

        Ok(RowGroupZoneMapLayout::new(data_layout, zones_layout, metadata)?.into_layout())
    }

    fn buffered_bytes(&self) -> u64 {
        self.data_child.buffered_bytes() + self.zones_child.buffered_bytes()
    }
}

pub fn build_row_group_strategy(
    row_group_max_size: u64,
    enable_zone_map: bool,
    stats: Arc<[Stat]>,
    enable_zstd: bool,
) -> Arc<dyn LayoutStrategy> {
    let data_strategy = build_data_strategy(enable_zstd);
    let row_group_options = RowGroupSplitOptions {
        block_size_minimum: row_group_max_size,
        canonicalize: false,
    };

    if enable_zone_map {
        Arc::new(RowGroupZoneMapStrategy::new(
            data_strategy,
            build_zones_strategy(),
            row_group_options,
            stats,
            64,
        ))
    } else {
        Arc::new(RowGroupSplitStrategy::new(data_strategy, row_group_options))
    }
}

#[derive(Clone)]
struct PredefinedFlatDataStrategy {
    flat: FlatLayoutStrategy,
    compressed: CompressingStrategy,
}

impl PredefinedFlatDataStrategy {
    fn new(flat: FlatLayoutStrategy, compressed: CompressingStrategy) -> Self {
        Self { flat, compressed }
    }
}

fn is_predefined_flat_data_dtype(dtype: &DType) -> bool {
    matches!(dtype, DType::FixedSizeList(..))
}

fn scan_optimized_compressor(enable_zstd: bool) -> BtrBlocksCompressor {
    // ALP-RD saves a modest amount of remote IO for vector columns, but decoding it while
    // exporting List<Float32> to Arrow dominates scan/take latency in Vortex 0.75. Plain
    // primitive buffers are larger, yet materially faster for the query path this layout serves.
    if enable_zstd {
        // Opt-in per-value Zstd compression for UTF-8 columns; skipping general UTF-8
        // schemes avoids sampling overhead on large values and ensures single-row chunks
        // still compress with Zstd.
        BtrBlocksCompressorBuilder::default()
            .exclude_schemes([
                ALPRDScheme.id(),
                StringDictScheme.id(),
                FSSTScheme.id(),
                StringConstantScheme.id(),
                NullDominatedSparseScheme.id(),
            ])
            .with_new_scheme(&StringZstdScheme)
            .build()
    } else {
        BtrBlocksCompressorBuilder::default()
            .exclude_schemes([ALPRDScheme.id()])
            .build()
    }
}

#[async_trait]
impl LayoutStrategy for PredefinedFlatDataStrategy {
    async fn write_stream(
        &self,
        ctx: ArrayContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        if is_predefined_flat_data_dtype(stream.dtype()) {
            self.flat
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await
        } else {
            self.compressed
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await
        }
    }

    fn buffered_bytes(&self) -> u64 {
        self.flat.buffered_bytes() + self.compressed.buffered_bytes()
    }
}

fn build_data_strategy(enable_zstd: bool) -> Arc<dyn LayoutStrategy> {
    let flat = FlatLayoutStrategy {
        inline_array_node: true,
        ..Default::default()
    };
    // Unlike the V1 strategy, V2 does not add a global dictionary layer before
    // data compression, so keep integer dictionary encoding enabled here.
    let compress_flat =
        CompressingStrategy::new(flat.clone(), scan_optimized_compressor(enable_zstd));
    let data_child = PredefinedFlatDataStrategy::new(flat, compress_flat.clone());
    let chunked_inner = ChunkedLayoutStrategy::new(data_child);
    let validity = CollectStrategy::new(compress_flat);
    let struct_inner = TableStrategy::new(Arc::new(validity), Arc::new(chunked_inner));
    Arc::new(
        ChunkedLayoutStrategy::new(struct_inner)
            .with_max_concurrent_children(NonZeroUsize::MIN),
    )
}

fn build_zones_strategy() -> Arc<dyn LayoutStrategy> {
    let flat = FlatLayoutStrategy {
        inline_array_node: false,
        ..Default::default()
    };
    let compress_flat = CompressingStrategy::new(flat, BtrBlocksCompressor::default());
    let validity = CollectStrategy::new(compress_flat.clone());
    Arc::new(TableStrategy::new(
        Arc::new(validity),
        Arc::new(compress_flat),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vortex::array::arrays::{ChunkedArray, ConstantArray, FixedSizeListArray, VarBinViewArray};
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::{BitBufferMut, ByteBufferMut};
    use vortex::encodings::zstd::Zstd;
    use vortex::expr::{and, gt_eq, lit, lt};
    use vortex::expr::stats::StatsProvider;
    use vortex::file::{OpenOptionsSessionExt, VortexWriteOptions};

    #[test]
    fn metadata_roundtrip() {
        let metadata = RowGroupZoneMapMetadata::new(
            3,
            vec![ColumnZoneMetadata {
                field_name: "a".into(),
                present_stats: Arc::from([Stat::Max, Stat::Min]),
            }],
        );

        let roundtrip =
            RowGroupZoneMapMetadata::deserialize(&metadata.clone().serialize()).unwrap();
        assert_eq!(roundtrip, metadata);
    }

    #[test]
    fn expand_partial_row_range() {
        let starts = vec![0, 10, 20];
        let lens = vec![10, 10, 10];
        let rg_prune = Mask::from_buffer(BitBufferMut::from_iter([true, false, true]).freeze());
        let expanded =
            RowGroupZoneMapReader::expand_rg_prune_mask(&starts, &lens, &rg_prune, &(5..25))
                .unwrap();

        assert_eq!(expanded.len(), 20);
        for idx in 0..5 {
            assert!(!expanded.value(idx));
        }
        for idx in 5..15 {
            assert!(expanded.value(idx));
        }
        for idx in 15..20 {
            assert!(!expanded.value(idx));
        }
    }

    fn i32_struct_chunk(values: &[i32]) -> VortexResult<ArrayRef> {
        let len = values.len();
        let values =
            PrimitiveArray::new(Buffer::copy_from(values), Validity::NonNullable).into_array();
        Ok(StructArray::try_new(
            FieldNames::from(["x"]),
            vec![values],
            len,
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn fixed_size_list_u8_struct_chunk(rows: usize, list_size: u32) -> VortexResult<ArrayRef> {
        let values = (0..rows * list_size as usize)
            .map(|idx| idx as u8)
            .collect::<Vec<_>>();
        let values =
            PrimitiveArray::new(Buffer::copy_from(values.as_slice()), Validity::NonNullable)
                .into_array();
        let vector =
            FixedSizeListArray::new(values, list_size, Validity::NonNullable, rows).into_array();
        Ok(StructArray::try_new(
            FieldNames::from(["vector"]),
            vec![vector],
            rows,
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn fixed_size_list_i32_struct_chunk(rows: usize, list_size: u32) -> VortexResult<ArrayRef> {
        let values = (0..rows * list_size as usize)
            .map(|idx| idx as i32)
            .collect::<Vec<_>>();
        let values =
            PrimitiveArray::new(Buffer::copy_from(values.as_slice()), Validity::NonNullable)
                .into_array();
        let vector =
            FixedSizeListArray::new(values, list_size, Validity::NonNullable, rows).into_array();
        Ok(StructArray::try_new(
            FieldNames::from(["vector"]),
            vec![vector],
            rows,
            Validity::NonNullable,
        )?
        .into_array())
    }

    #[test]
    fn logical_size_estimate_saturates_struct_overflow() -> VortexResult<()> {
        let len = usize::MAX / 8;
        let left = ConstantArray::new(1u64, len).into_array();
        let right = ConstantArray::new(2u64, len).into_array();
        let array = StructArray::try_new(
            FieldNames::from(["left", "right"]),
            vec![left, right],
            len,
            Validity::NonNullable,
        )?
        .into_array();

        assert_eq!(
            estimated_logical_uncompressed_size(&array),
            u64::MAX
        );
        Ok(())
    }

    #[test]
    fn row_group_buffer_returns_chunked_array_errors() {
        let values =
            PrimitiveArray::new(Buffer::copy_from(&[1i32, 2]), Validity::NonNullable).into_array();
        let mut buffer = RowGroupBuffer::new(1);
        buffer.push(values);

        let wrong_dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
        assert!(
            buffer
                .drain_one_group(&wrong_dtype, &crate::VORTEX_SESSION)
                .is_err()
        );
    }

    #[test]
    fn row_group_zone_map_does_not_compute_uncompressed_size_for_fixed_size_list()
    -> VortexResult<()> {
        let row_group = fixed_size_list_u8_struct_chunk(8, 128)?;
        let stats = Arc::<[Stat]>::from([
            Stat::Min,
            Stat::Max,
            Stat::Sum,
            Stat::NullCount,
            Stat::NaNCount,
            Stat::UncompressedSizeInBytes,
        ]);
        let mut stats_state =
            StatsBuildState::new(row_group.dtype(), stats, 64, &crate::VORTEX_SESSION)?;

        stats_state.push_row_group(&row_group)?;

        let mut ctx = crate::VORTEX_SESSION.create_execution_ctx();
        let struct_row_group = row_group.clone().execute::<StructArray>(&mut ctx)?;
        let vector = struct_row_group.unmasked_field_by_name("vector")?;
        assert!(
            vector
                .statistics()
                .get(Stat::UncompressedSizeInBytes)
                .is_absent(),
            "row-group zonemap stats should not force FixedSizeList uncompressed-size computation"
        );
        let Some((_zones, metadata)) = stats_state.finish()? else {
            panic!("expected fixed-size-list null-count zonemap metadata");
        };
        let vector_metadata = metadata
            .column(&"vector".into())
            .expect("expected vector zonemap metadata");
        assert!(
            !vector_metadata
                .present_stats
                .contains(&Stat::UncompressedSizeInBytes),
            "row-group zonemap metadata should not advertise uncompressed-size stats"
        );
        Ok(())
    }

    #[tokio::test]
    async fn scan_filter_uses_row_group_zone_map_pruning() -> VortexResult<()> {
        reset_row_group_zone_map_pruning_stats();

        let chunks = vec![
            i32_struct_chunk(&(0..10).collect::<Vec<_>>())?,
            i32_struct_chunk(&(100..110).collect::<Vec<_>>())?,
            i32_struct_chunk(&(200..210).collect::<Vec<_>>())?,
        ];
        let dtype = chunks[0].dtype().clone();
        let row_group_max_size = chunks[0].nbytes() as u64;
        let input = ChunkedArray::try_new(chunks, dtype.clone())?.into_array();

        let stats = Arc::<[Stat]>::from([Stat::Min, Stat::Max]);
        let mut buffer = ByteBufferMut::empty();
        VortexWriteOptions::new(crate::VORTEX_SESSION.clone())
            .with_file_statistics(stats.to_vec())
            .with_strategy(build_row_group_strategy(
                row_group_max_size,
                true,
                stats.clone(),
                false,
            ))
            .write(&mut buffer, input.to_array_stream())
            .await?;

        let file = crate::VORTEX_SESSION.open_options().open_buffer(buffer)?;
        let layout = file.footer().layout();
        assert_eq!(layout.encoding_id().as_ref(), LAYOUT_ID);
        assert_eq!(layout.child(1)?.row_count(), 3);

        let filter = and(
            gt_eq(get_item("x", root()), lit(100i32)),
            lt(get_item("x", root()), lit(110i32)),
        );
        let result = file
            .scan()?
            .with_filter(filter)
            .into_array_stream()?
            .read_all()
            .await?;

        assert_eq!(result.len(), 10);
        let mut ctx = crate::VORTEX_SESSION.create_execution_ctx();
        let x = result
            .execute::<StructArray>(&mut ctx)?
            .unmasked_field_by_name("x")?
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        assert_eq!(x.as_slice::<i32>(), &(100..110).collect::<Vec<_>>());

        let (prune_evals, pruned_row_groups) = row_group_zone_map_pruning_stats();
        assert!(
            prune_evals > 0,
            "expected scan filter to evaluate row-group zonemap pruning"
        );
        assert!(
            pruned_row_groups > 0,
            "expected row-group zonemap pruning to drop at least one row group"
        );
        Ok(())
    }

    #[tokio::test]
    async fn data_strategy_does_not_compute_all_stats_for_fixed_size_list_u8() -> VortexResult<()> {
        let input = fixed_size_list_u8_struct_chunk(8, 128)?;
        let mut buffer = ByteBufferMut::empty();

        VortexWriteOptions::new(crate::VORTEX_SESSION.clone())
            .with_file_statistics(vec![])
            .with_strategy(build_data_strategy(false))
            .write(&mut buffer, input.clone().to_array_stream())
            .await?;

        let mut ctx = crate::VORTEX_SESSION.create_execution_ctx();
        let input_struct = input.execute::<StructArray>(&mut ctx)?;
        let vector = input_struct.unmasked_field_by_name("vector")?;
        assert!(
            vector
                .statistics()
                .get(Stat::UncompressedSizeInBytes)
                .is_absent(),
            "FixedSizeList<U8> data writes should avoid the compression path that computes all stats"
        );
        Ok(())
    }

    #[tokio::test]
    async fn data_strategy_does_not_compute_all_stats_for_fixed_size_list_i32() -> VortexResult<()>
    {
        let input = fixed_size_list_i32_struct_chunk(8, 16)?;
        let mut buffer = ByteBufferMut::empty();

        VortexWriteOptions::new(crate::VORTEX_SESSION.clone())
            .with_file_statistics(vec![])
            .with_strategy(build_data_strategy(false))
            .write(&mut buffer, input.clone().to_array_stream())
            .await?;

        let mut ctx = crate::VORTEX_SESSION.create_execution_ctx();
        let input_struct = input.execute::<StructArray>(&mut ctx)?;
        let vector = input_struct.unmasked_field_by_name("vector")?;
        assert!(
            vector
                .statistics()
                .get(Stat::UncompressedSizeInBytes)
                .is_absent(),
            "FixedSizeList<I32> data writes should avoid the compression path that computes all stats"
        );
        Ok(())
    }

    #[test]
    fn single_utf8_value_compresses_and_roundtrips() -> VortexResult<()> {
        let mut ctx = vortex::array::array_session().create_execution_ctx();
        let text = "kernel: connection reset by peer\n".repeat(32768);
        let input = VarBinViewArray::from_iter_str([&text]).into_array();
        let encoded = scan_optimized_compressor(true).compress(&input, &mut ctx)?;
        assert!(encoded.is::<Zstd>());
        assert!(encoded.nbytes() < input.nbytes() / 4);
        let decoded = encoded.execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(decoded.bytes_at(0).as_ref(), text.as_bytes());
        Ok(())
    }

    #[test]
    fn multi_row_utf8_compresses_and_roundtrips() -> VortexResult<()> {
        let mut ctx = vortex::array::array_session().create_execution_ctx();
        let rows: Vec<String> = (0..4)
            .map(|i| {
                format!("2005-11-10 host kernel: diagnostic payload for row {i}\n").repeat(2048)
            })
            .collect();
        let input = VarBinViewArray::from_iter_str(rows.iter().map(String::as_str)).into_array();
        let encoded = scan_optimized_compressor(true).compress(&input, &mut ctx)?;
        assert!(encoded.is::<Zstd>());
        assert!(encoded.nbytes() < input.nbytes() / 4);
        let decoded = encoded.clone().execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(decoded.len(), rows.len());
        for (i, expected) in rows.iter().enumerate() {
            assert_eq!(decoded.bytes_at(i).as_ref(), expected.as_bytes());
        }
        // Verify single-row slice decompresses cleanly with values_per_frame = 1.
        let sliced = encoded.slice(2..3)?.execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(sliced.len(), 1);
        assert_eq!(sliced.bytes_at(0).as_ref(), rows[2].as_bytes());
        Ok(())
    }

    #[test]
    fn repeated_utf8_values_compress_with_zstd() -> VortexResult<()> {
        let mut ctx = vortex::array::array_session().create_execution_ctx();
        let text = "repeated log\n".repeat(8192);
        let input = VarBinViewArray::from_iter_str([&text, &text]).into_array();
        let encoded = scan_optimized_compressor(true).compress(&input, &mut ctx)?;
        assert!(encoded.is::<Zstd>());
        assert!(encoded.nbytes() < input.nbytes() / 4);
        let decoded = encoded.execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded.bytes_at(0).as_ref(), text.as_bytes());
        assert_eq!(decoded.bytes_at(1).as_ref(), text.as_bytes());
        Ok(())
    }

    #[test]
    fn utf8_keeps_input_when_zstd_would_expand() -> VortexResult<()> {
        let mut ctx = vortex::array::array_session().create_execution_ctx();
        for values in [vec!["aZ3pQ8rT1uV6"], vec!["aZ3pQ8rT1uV6", "bY4oP9sU2vW7"]] {
            let input = VarBinViewArray::from_iter_str(values.iter().copied()).into_array();
            let encoded = scan_optimized_compressor(true).compress(&input, &mut ctx)?;
            assert!(!encoded.is::<Zstd>());
            assert!(encoded.nbytes() <= input.nbytes());
            let decoded = encoded.execute::<VarBinViewArray>(&mut ctx)?;
            assert_eq!(decoded.len(), values.len());
            for (i, expected) in values.iter().enumerate() {
                assert_eq!(decoded.bytes_at(i).as_ref(), expected.as_bytes());
            }
        }
        Ok(())
    }

    #[test]
    fn default_utf8_and_binary_keep_constant_encoding() -> VortexResult<()> {
        let mut ctx = vortex::array::array_session().create_execution_ctx();
        let text = "unchanged payload\n".repeat(8192);
        let plain = VarBinViewArray::from_iter_str([&text]).into_array();
        let encoded = scan_optimized_compressor(false).compress(&plain, &mut ctx)?;
        assert!(encoded.is::<Constant>());
        let binary = VarBinViewArray::from_iter_bin([text.as_bytes()]).into_array();
        let encoded = scan_optimized_compressor(true).compress(&binary, &mut ctx)?;
        assert!(encoded.is::<Constant>());
        let decoded = encoded.execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(decoded.bytes_at(0).as_ref(), text.as_bytes());
        Ok(())
    }
}
