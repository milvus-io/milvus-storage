"""
Tests for Transaction class.
Tests basic transaction operations including begin, commit, and manifest operations.
"""

import shutil
import tempfile
from unittest.mock import Mock, patch

import pyarrow as pa
import pytest

from milvus_storage import (
    ColumnGroup,
    ColumnGroupFile,
    ColumnGroups,
    ExternalTable,
    FooterBundleInfo,
    Manifest,
    ManifestFileType,
    Transaction,
    Writer,
    destroy_column_groups,
)
from milvus_storage._ffi import get_library
from milvus_storage.exceptions import InvalidArgumentError, ResourceError
from milvus_storage.transaction import ResolveStrategy


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def sample_schema():
    """Create a sample schema."""
    return pa.schema(
        [
            pa.field("id", pa.int64(), metadata={"PARQUET:field_id": "1"}),
            pa.field("value", pa.float64(), metadata={"PARQUET:field_id": "2"}),
            pa.field("text", pa.string(), metadata={"PARQUET:field_id": "3"}),
        ]
    )


@pytest.fixture
def properties(temp_dir):
    """Create default properties for tests."""
    return {
        "fs.storage_type": "local",
        "fs.root_path": temp_dir,
    }


# ============================================================================
# Basic Transaction Tests
# ============================================================================


def test_transaction_begin_and_close(temp_dir, properties):
    """Test basic transaction begin and close."""
    txn = Transaction(temp_dir, properties=properties)

    assert not txn.is_closed
    assert not txn.is_committed

    txn.close()

    assert txn.is_closed


def test_transaction_context_manager(temp_dir, properties):
    """Test transaction with context manager."""
    with Transaction(temp_dir, properties=properties) as txn:
        assert not txn.is_closed
        assert not txn.is_committed

    assert txn.is_closed


def test_transaction_get_read_version(temp_dir, properties):
    """Test getting read version from transaction."""
    with Transaction(temp_dir, properties=properties) as txn:
        version = txn.get_read_version()
        # For a new dataset, version should be -1 or 0
        assert isinstance(version, int)


def test_transaction_get_manifest(temp_dir, properties):
    """Test getting manifest from transaction."""
    with Transaction(temp_dir, properties=properties) as txn:
        manifest = txn.get_manifest()

        # Manifest should have empty lists for a new dataset
        assert hasattr(manifest, "column_groups")
        assert hasattr(manifest, "delta_logs")
        assert hasattr(manifest, "stats")
        assert isinstance(manifest.column_groups, list)
        assert isinstance(manifest.delta_logs, list)
        assert isinstance(manifest.stats, list)
        assert manifest.summary.file_size == manifest.summary.memory_size == 0
        assert manifest.summary.file_size_missing_mask == 0
        assert manifest.summary.memory_size_missing_mask == 0


def test_transaction_repr(temp_dir, properties):
    """Test transaction string representation."""
    with Transaction(temp_dir, properties=properties) as txn:
        repr_str = repr(txn)
        assert "Transaction" in repr_str
        assert "open" in repr_str

    # After close
    repr_str = repr(txn)
    assert "closed" in repr_str


# ============================================================================
# Transaction with Writer Integration Tests
# ============================================================================


def test_transaction_append_files(temp_dir, sample_schema, properties):
    """Test appending files to transaction."""
    # First write some data
    data = pa.record_batch(
        [
            [1, 2, 3, 4, 5],
            [1.1, 2.2, 3.3, 4.4, 5.5],
            ["a", "b", "c", "d", "e"],
        ],
        schema=sample_schema,
    )

    with Writer(temp_dir, sample_schema, properties=properties) as writer:
        writer.write(data)
        column_groups = writer.close()

    # Now use transaction to append
    with Transaction(temp_dir, properties=properties) as txn:
        txn.append_files(column_groups)
        version = txn.commit()

        assert txn.is_committed
        assert isinstance(version, int)

    # Clean up
    destroy_column_groups(column_groups)


def test_transaction_commit_returns_version(temp_dir, sample_schema, properties):
    """Test that commit returns a version number."""
    data = pa.record_batch(
        [
            [1, 2, 3],
            [1.1, 2.2, 3.3],
            ["x", "y", "z"],
        ],
        schema=sample_schema,
    )

    with Writer(temp_dir, sample_schema, properties=properties) as writer:
        writer.write(data)
        column_groups = writer.close()

    with Transaction(temp_dir, properties=properties) as txn:
        txn.append_files(column_groups)
        version = txn.commit()

        assert isinstance(version, int)
        assert version >= 0

    destroy_column_groups(column_groups)


# ============================================================================
# Transaction Delta Log and Stat Tests
# ============================================================================


def test_transaction_add_delta_log(temp_dir, sample_schema, properties):
    """Test adding delta log to transaction."""
    # Write initial data
    data = pa.record_batch(
        [[1, 2, 3], [1.1, 2.2, 3.3], ["a", "b", "c"]],
        schema=sample_schema,
    )

    with Writer(temp_dir, sample_schema, properties=properties) as writer:
        writer.write(data)
        column_groups = writer.close()

    delta_properties = {"codec": "zstd"}
    with Transaction(temp_dir, properties=properties) as txn:
        txn.append_files(column_groups)
        txn.add_delta_log(
            "delta/log_001.parquet",
            num_entries=10,
            file_size=2**32 + 1,
            memory_size=2**33 + 1,
            properties=delta_properties,
        )
        txn.add_delta_log("delta/log_002.parquet", num_entries=20, file_size=0, memory_size=0)
        version = txn.commit()

        assert isinstance(version, int)

    with Transaction(temp_dir, properties=properties, read_version=version) as txn:
        manifest = txn.get_manifest()
        first, second = manifest.delta_logs
        assert txn.get_manifest_summary() == manifest.summary
        assert manifest.summary.file_size_missing_mask == ManifestFileType.DELTA_LOG
        assert manifest.summary.memory_size_missing_mask == ManifestFileType.DELTA_LOG
        assert first.file_size == 2**32 + 1
        assert first.memory_size == 2**33 + 1
        assert first.properties == delta_properties
        assert second.file_size == second.memory_size == 0
        assert second.properties == {}

    destroy_column_groups(column_groups)


def test_external_table_read_manifest_frees_on_conversion_error(properties):
    with Transaction("segment", properties=properties) as txn:
        txn.add_delta_log("delete.log", 1, 32, 64)
        version = txn.commit()

    path = f"segment/_metadata/manifest-{version}.avro"
    native = Mock(wraps=get_library().lib)
    error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    with patch("milvus_storage.exttable.get_library") as library:
        library.return_value.lib = native
        with patch.object(Manifest, "_from_c", side_effect=error) as convert:
            with pytest.raises(UnicodeDecodeError):
                ExternalTable.read_manifest(path, properties)

    native.loon_manifest_destroy.assert_called_once_with(convert.call_args.args[0])


def test_transaction_add_delta_log_invalid_arguments(temp_dir, properties):
    """Reject negative counts and sizes, and properties that C strings cannot represent."""
    with Transaction(temp_dir, properties=properties) as txn:
        with pytest.raises(InvalidArgumentError):
            txn.add_delta_log("delta/log.parquet", num_entries=-1, file_size=0, memory_size=0)
        with pytest.raises(InvalidArgumentError, match="file_size"):
            txn.add_delta_log("delta/log.parquet", num_entries=1, file_size=-1, memory_size=0)
        with pytest.raises(InvalidArgumentError, match="memory_size"):
            txn.add_delta_log("delta/log.parquet", num_entries=1, file_size=0, memory_size=-1)
        for metadata in ({"a\x00b": "value"}, {"key": "a\x00b"}):
            with pytest.raises(InvalidArgumentError, match="NUL"):
                txn.add_delta_log("delta/log.parquet", 1, 0, 0, properties=metadata)


def test_transaction_update_stat(temp_dir, sample_schema, properties):
    """Test updating stat in transaction."""
    data = pa.record_batch(
        [[1, 2, 3], [1.1, 2.2, 3.3], ["a", "b", "c"]],
        schema=sample_schema,
    )

    with Writer(temp_dir, sample_schema, properties=properties) as writer:
        writer.write(data)
        column_groups = writer.close()

    with Transaction(temp_dir, properties=properties) as txn:
        txn.append_files(column_groups)
        txn.update_stat(
            "bloomfilter",
            ["stats/bloom_001.bin", "stats/bloom_002.bin"],
            file_size=2**32 + 1,
            memory_size=2**33 + 1,
            metadata={"version": "1"},
        )
        version = txn.commit()

        assert isinstance(version, int)

    with Transaction(temp_dir, properties=properties, read_version=version) as txn:
        txn.update_stat("bm25", ["stats/bm25.bin"], file_size=0, memory_size=0)
        version = txn.commit()

    with Transaction(temp_dir, properties=properties, read_version=version) as txn:
        manifest = txn.get_manifest()
        stats = {stat.key: stat for stat in manifest.stats}
        previous = manifest.summary
        assert previous.file_size_missing_mask == ManifestFileType.STATS
        assert previous.memory_size_missing_mask == ManifestFileType.STATS
        assert len(stats["bloomfilter"].files) == 2
        assert stats["bloomfilter"].file_size == 2**32 + 1
        assert stats["bloomfilter"].memory_size == 2**33 + 1
        assert stats["bloomfilter"].metadata == {"version": "1"}
        assert stats["bm25"].file_size == stats["bm25"].memory_size == 0
        txn.update_stat("bloomfilter", ["new.bin"], file_size=128, memory_size=512)
        version = txn.commit()

    with Transaction(temp_dir, properties=properties, read_version=version) as txn:
        manifest = txn.get_manifest()
        stats = {stat.key: stat for stat in manifest.stats}
        assert manifest.summary.file_size == previous.file_size - (2**32 + 1) + 128
        assert manifest.summary.memory_size == previous.memory_size - (2**33 + 1) + 512
        assert len(stats) == 2
        assert len(stats["bloomfilter"].files) == 1
        assert stats["bloomfilter"].file_size == 128
        assert stats["bloomfilter"].memory_size == 512
        assert stats["bloomfilter"].metadata == {}
        assert stats["bm25"].file_size == stats["bm25"].memory_size == 0

    destroy_column_groups(column_groups)


def test_transaction_update_stat_invalid_arguments(temp_dir, properties):
    """Reject empty keys, missing sizes and negative sizes."""
    with Transaction(temp_dir, properties=properties) as txn:
        with pytest.raises(InvalidArgumentError):
            txn.update_stat("", ["file.bin"], file_size=0, memory_size=0)
        with pytest.raises(TypeError):
            txn.update_stat("key", ["file.bin"])
        with pytest.raises(InvalidArgumentError, match="file_size"):
            txn.update_stat("key", ["file.bin"], file_size=-1, memory_size=0)
        with pytest.raises(InvalidArgumentError, match="memory_size"):
            txn.update_stat("key", ["file.bin"], file_size=0, memory_size=-1)


# ============================================================================
# Error Handling Tests
# ============================================================================


def test_transaction_operations_after_close(temp_dir, properties):
    """Test that operations after close raise errors."""
    txn = Transaction(temp_dir, properties=properties)
    txn.close()

    with pytest.raises(ResourceError):
        txn.get_manifest()

    with pytest.raises(ResourceError):
        txn.get_read_version()

    with pytest.raises(ResourceError):
        txn.commit()


def test_transaction_operations_after_commit(temp_dir, sample_schema, properties):
    """Test that operations after commit raise errors."""
    data = pa.record_batch(
        [[1, 2], [1.1, 2.2], ["a", "b"]],
        schema=sample_schema,
    )

    with Writer(temp_dir, sample_schema, properties=properties) as writer:
        writer.write(data)
        column_groups = writer.close()

    txn = Transaction(temp_dir, properties=properties)
    txn.append_files(column_groups)
    txn.commit()

    # After commit, cannot commit again
    with pytest.raises(ResourceError):
        txn.commit()

    # After commit, cannot append more files
    with pytest.raises(ResourceError):
        txn.append_files(column_groups)

    txn.close()
    destroy_column_groups(column_groups)


def test_transaction_double_close(temp_dir, properties):
    """Test that double close is safe."""
    txn = Transaction(temp_dir, properties=properties)
    txn.close()
    # Second close should be safe (no-op)
    txn.close()

    assert txn.is_closed


# ============================================================================
# ResolveStrategy Tests
# ============================================================================


def test_resolve_strategy_constants():
    """Test ResolveStrategy constants are defined."""
    assert hasattr(ResolveStrategy, "FAIL")
    assert hasattr(ResolveStrategy, "OVERWRITE")

    assert ResolveStrategy.FAIL != ResolveStrategy.OVERWRITE


def test_column_groups_footer_bundles_round_trip(temp_dir, properties):
    """Test FooterBundleInfo round-trip through ColumnGroups and Transaction Manifest."""
    bundles = [
        FooterBundleInfo(
            path=f"{temp_dir}/_metadata/footers-z.vortex",
            file_size=2048,
            min_path=f"{temp_dir}/_data/z.parquet",
            max_path=f"{temp_dir}/_data/zz.parquet",
            format_version="1",
            encoding="raw_tail_v1",
        ),
        FooterBundleInfo(
            path=f"{temp_dir}/_metadata/footers-a.vortex",
            file_size=1024,
            min_path=f"{temp_dir}/_data/a.parquet",
            max_path=f"{temp_dir}/_data/m.parquet",
            format_version="1",
            encoding="raw_tail_v1",
        ),
    ]
    cgs = ColumnGroups.from_list(
        [
            ColumnGroup(
                columns=["id", "value"],
                format="parquet",
                files=[ColumnGroupFile(f"{temp_dir}/_data/a.parquet", 0, 10)],
                footer_bundles=bundles,
            )
        ]
    )

    try:
        listed = cgs.to_list()
        assert len(listed) == 1
        assert listed[0].footer_bundles == bundles

        with Transaction(temp_dir, properties=properties) as txn:
            txn.append_files(cgs)
            version = txn.commit()

        with Transaction(temp_dir, properties=properties, read_version=version) as txn:
            manifest = txn.get_manifest()
            assert len(manifest.column_groups) == 1
            restored = manifest.column_groups[0].footer_bundles
            assert restored == [bundles[1], bundles[0]]
    finally:
        destroy_column_groups(cgs)
