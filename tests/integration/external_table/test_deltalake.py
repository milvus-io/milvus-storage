"""Delta snapshot descriptors through Python, FFI and manifest persistence."""

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from milvus_storage import ColumnGroup, ExternalTable, Reader, Transaction
from milvus_storage.exceptions import FFIError
from milvus_storage.manifest import ColumnGroups


@dataclass
class _DeletionVector:
    descriptor: Dict[str, Any]
    rows: Sequence[int]


@dataclass
class _DeltaTable:
    """Small generated fixtures, without a Delta writer runtime or binary files."""

    path: Path
    schema: pa.Schema
    snapshots: Dict[int, Dict[str, pa.Table]] = field(default_factory=dict)
    sizes: Dict[str, int] = field(default_factory=dict)
    deletions: Dict[str, _DeletionVector] = field(default_factory=dict)

    @property
    def uri(self) -> str:
        return self.path.as_uri()

    def file_uri(self, name: str) -> str:
        return (self.path / name).as_uri()

    def write_file(self, name: str, data: bytes) -> None:
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)

    def commit(
        self,
        version: int,
        files: Dict[str, pa.Table],
        removed: Sequence[str] = (),
        deletions: Optional[Dict[str, _DeletionVector]] = None,
    ) -> None:
        assert version not in self.snapshots
        deletions = deletions or {}
        actions = []
        active = self.snapshots.get(version - 1, {}).copy()
        if version == 0:
            types = {pa.int64(): "long", pa.string(): "string", pa.float64(): "double"}
            schema = {
                "type": "struct",
                "fields": [
                    {
                        "name": column.name,
                        "type": types[column.type],
                        "nullable": column.nullable,
                        "metadata": {},
                    }
                    for column in self.schema
                ],
            }
            protocol = {"minReaderVersion": 1, "minWriterVersion": 2}
            if deletions:
                protocol = {
                    "minReaderVersion": 3,
                    "minWriterVersion": 7,
                    "readerFeatures": ["deletionVectors"],
                    "writerFeatures": ["deletionVectors"],
                }
            actions.extend(
                [
                    {"protocol": protocol},
                    {
                        "metaData": {
                            "id": "00000000-0000-0000-0000-000000000001",
                            "format": {"provider": "parquet", "options": {}},
                            "schemaString": json.dumps(schema),
                            "partitionColumns": [],
                            "configuration": {},
                            "createdTime": 0,
                        }
                    },
                ]
            )
        for name in removed:
            uri = self.file_uri(name)
            del active[uri]
            removal = {"path": quote(name), "deletionTimestamp": 0, "dataChange": True}
            if previous := self.deletions.pop(uri, None):
                removal["deletionVector"] = previous.descriptor
            actions.append({"remove": removal})
        for name, data in files.items():
            output = pa.BufferOutputStream()
            pq.write_table(data, output, row_group_size=2)
            payload = output.getvalue().to_pybytes()
            self.write_file(name, payload)
            uri = self.file_uri(name)
            self.sizes[uri] = len(payload)
            # Retain historical files and expectations when a later snapshot removes its Add.
            add = {
                "path": quote(name),
                "partitionValues": {},
                "size": len(payload),
                "modificationTime": 0,
                "dataChange": True,
                "stats": json.dumps({"numRecords": data.num_rows}),
            }
            if deletion := deletions.get(name):
                add["deletionVector"] = deletion.descriptor
                self.deletions[uri] = deletion
                deleted = set(deletion.rows)
                active[uri] = data.take([row for row in range(data.num_rows) if row not in deleted])
            else:
                active[uri] = data
            actions.append({"add": add})
        # Publish the log only after every referenced data/DV object exists.
        self.write_file(
            f"_delta_log/{version:020d}.json",
            "".join(json.dumps(action) + "\n" for action in actions).encode(),
        )
        self.snapshots[version] = active


@pytest.fixture
def delta_table(tmp_path, simple_schema, batch_generator, test_config):
    if not test_config.is_local:
        pytest.skip("Delta persistence fixtures use local storage")
    table = _DeltaTable(tmp_path / "source table", simple_schema)
    table.commit(
        0,
        {
            "part a.parquet": pa.Table.from_batches([batch_generator(5)]),
            "part-b.parquet": pa.Table.from_batches([batch_generator(3, offset=10)]),
        },
    )
    return table


def _file_descriptors(groups: List[ColumnGroup]) -> list:
    return [
        [file.path, file.start_index, file.end_index, file.properties]
        for group in groups
        for file in group.files
    ]


def _import_snapshot(
    table: _DeltaTable,
    target: Union[Path, str],
    properties: Dict[str, str],
    version: int = -1,
) -> List[ColumnGroup]:
    count, manifest_path = ExternalTable.explore(
        columns=table.schema.names,
        format="deltalake-table",
        base_dir=str(target) + "_explore",
        explore_dir=table.uri,
        properties={**properties, "reader.exttable.snapshot_id": str(version)},
    )
    explored = ExternalTable.read_manifest(manifest_path, properties=properties)
    assert len(explored.column_groups) == 1
    group = explored.column_groups[0]
    assert group.format == "deltalake-table"
    assert group.columns == table.schema.names
    assert count == len(group.files) == 2
    descriptors = _file_descriptors(explored.column_groups)

    with ColumnGroups.from_list(explored.column_groups) as groups:
        assert _file_descriptors(groups.to_list()) == descriptors
        with Transaction(str(target), properties) as txn:
            txn.append_files(groups)
            txn.commit()
    with Transaction(str(target), properties) as txn:
        stored = txn.get_manifest()
    assert len(stored.column_groups) == 1
    assert stored.column_groups[0].format == group.format
    assert stored.column_groups[0].columns == group.columns
    assert _file_descriptors(stored.column_groups) == descriptors
    return stored.column_groups


def _expected_data(table: _DeltaTable, groups: List[ColumnGroup], version: int) -> pa.Table:
    files = table.snapshots[version]
    assert {file.path for group in groups for file in group.files} == set(files)
    for group in groups:
        for file in group.files:
            expected = files[file.path]
            assert file.start_index == 0
            assert file.end_index == expected.num_rows
            assert set(file.properties) == {"metadata", "file_size", "fingerprint"}
            assert re.fullmatch(r"v1:[0-9a-f]{64}", file.properties["fingerprint"])
            assert int(file.properties["file_size"]) == table.sizes[file.path]
            assert file.metadata.decode("utf-8") == file.properties["metadata"]
            assert json.loads(file.properties["metadata"]) == {
                "version": 1,
                "table_uri": table.uri + "/",
                "snapshot_version": version,
            }
    # Delta file order is unspecified; persisted manifest order defines row indices.
    return pa.concat_tables([files[file.path] for group in groups for file in group.files])


def _assert_reads(
    target: Union[Path, str],
    schema: pa.Schema,
    properties: Dict[str, str],
    expected: pa.Table,
    columns: Optional[List[str]] = None,
) -> None:
    if columns:
        expected = expected.select(columns)
    with Transaction(str(target), properties) as txn:
        manifest = txn.get_manifest()
    with ColumnGroups.from_list(manifest.column_groups) as groups:
        with Reader(groups, schema, columns=columns, properties=properties) as reader:
            scanned = pa.Table.from_batches(list(reader.scan()))
            assert scanned.equals(expected)
            indices = [0, expected.num_rows // 2, expected.num_rows - 1]
            taken = pa.Table.from_batches(reader.take(indices, parallelism=2))
            assert taken.equals(expected.take(indices))
            with reader.get_chunk_reader(0) as chunks:
                batches = chunks.get_chunks(
                    list(range(chunks.get_number_of_chunks())), parallelism=2
                )
            assert pa.Table.from_batches(batches).equals(expected)


def _advance_snapshot(table: _DeltaTable, batch_generator) -> None:
    table.commit(
        1,
        {
            "replacement-a.parquet": pa.Table.from_batches([batch_generator(4, offset=100)]),
            "replacement-b.parquet": pa.Table.from_batches([batch_generator(6, offset=200)]),
        },
        removed=("part a.parquet", "part-b.parquet"),
    )


@pytest.mark.e2e_smoke
@pytest.mark.parametrize("metadata_cache", [False, True])
def test_deltalake_import_preserves_metadata_and_reads(
    delta_table, tmp_path, default_properties, metadata_cache
):
    properties = {
        **default_properties,
        "fs.root_path": "/",
        "reader.metadata_cache.enable": str(metadata_cache).lower(),
    }
    target = tmp_path / "imported"
    groups = _import_snapshot(delta_table, target, properties)
    expected = _expected_data(delta_table, groups, 0)
    assert expected.num_rows == 8
    _assert_reads(target, delta_table.schema, properties, expected)


def test_deltalake_fingerprint_tracks_corrected_add_size(
    delta_table, tmp_path, default_properties
):
    properties = {**default_properties, "fs.root_path": "/"}
    log = delta_table.path / "_delta_log"
    actions = map(json.loads, (log / f"{0:020d}.json").read_text().splitlines())
    add = next(a["add"] for a in actions if a.get("add", {}).get("path") == "part-b.parquet")
    path = delta_table.file_uri(add["path"])

    def fingerprint(version):
        groups = _import_snapshot(delta_table, tmp_path / str(version), properties, version)
        return next(f.properties["fingerprint"] for f in groups[0].files if f.path == path)

    original = fingerprint(0)
    # Re-log the same immutable file with a different declared size, then correct it.
    for version, delta in [(1, 1), (2, 0)]:
        updated = {"add": {**add, "size": add["size"] + delta}}
        delta_table.write_file(
            f"_delta_log/{version:020d}.json",
            (json.dumps(updated) + "\n").encode(),
        )
    assert fingerprint(2) == original
    assert fingerprint(1) != original


def test_deltalake_fingerprint_tracks_partial_replacement(
    delta_table, tmp_path, default_properties
):
    properties = {**default_properties, "fs.root_path": "/"}

    def fingerprints(name):
        groups = _import_snapshot(delta_table, tmp_path / name, properties)
        return {f.path: f.properties["fingerprint"] for f in groups[0].files}

    before = fingerprints("before")
    retained = delta_table.file_uri("part a.parquet")
    removed = delta_table.file_uri("part-b.parquet")
    delta_table.commit(
        1,
        {"replacement.parquet": delta_table.snapshots[0][removed]},
        removed=("part-b.parquet",),
    )
    after = fingerprints("after")
    assert after[retained] == before[retained]
    assert after[delta_table.file_uri("replacement.parquet")] not in before.values()


@pytest.mark.parametrize("snapshot_id", [-1, 0])
def test_deltalake_import_stays_pinned_after_source_replacement(
    delta_table, tmp_path, default_properties, batch_generator, snapshot_id
):
    properties = {**default_properties, "fs.root_path": "/"}
    old_target = tmp_path / "old_import"
    old_groups = _import_snapshot(delta_table, old_target, properties, snapshot_id)
    old_expected = _expected_data(delta_table, old_groups, 0)
    _assert_reads(old_target, delta_table.schema, properties, old_expected)

    _advance_snapshot(delta_table, batch_generator)
    new_target = tmp_path / "new_import"
    new_groups = _import_snapshot(delta_table, new_target, properties)
    new_expected = _expected_data(delta_table, new_groups, 1)
    assert new_expected.num_rows == 10

    # Latest is only resolved by Explore. The reader keeps the persisted version for -1.
    fallback = {**properties, "reader.exttable.snapshot_id": "-1"}
    _assert_reads(old_target, delta_table.schema, fallback, old_expected)
    # The replacement removed the old files, so an exact override must reject them.
    read_properties = {**properties, "reader.exttable.snapshot_id": "1"}
    with pytest.raises((FFIError, pa.ArrowException), match="not active"):
        _assert_reads(old_target, delta_table.schema, read_properties, old_expected)
    _assert_reads(new_target, delta_table.schema, read_properties, new_expected)
    pinned_groups = _import_snapshot(delta_table, tmp_path / "explicit_zero", properties, 0)
    assert sorted(_file_descriptors(pinned_groups)) == sorted(_file_descriptors(old_groups))


def test_deltalake_persisted_snapshots_reopen_in_new_process(
    delta_table, tmp_path, default_properties, batch_generator
):
    properties = {**default_properties, "fs.root_path": "/"}
    old_target = tmp_path / "old_import"
    old_groups = _import_snapshot(delta_table, old_target, properties, 0)
    _advance_snapshot(delta_table, batch_generator)
    new_target = tmp_path / "new_import"
    new_groups = _import_snapshot(delta_table, new_target, properties)

    child_code = """
import json
import sys
from milvus_storage._ffi import get_library
get_library()
import pyarrow as pa
from milvus_storage import Reader, Transaction
from milvus_storage.manifest import ColumnGroups

expected = json.load(sys.stdin)
schema = pa.schema([
    pa.field(name, pa.type_for_alias(kind), nullable=nullable)
    for name, kind, nullable in expected['schema']
])
with Transaction(expected['target'], expected['properties']) as txn:
    manifest = txn.get_manifest()
assert len(manifest.column_groups) == 1
group = manifest.column_groups[0]
assert group.format == 'deltalake-table'
assert group.columns == schema.names
assert [
    [file.path, file.start_index, file.end_index, file.properties] for file in group.files
] == expected['files']
with ColumnGroups.from_list(manifest.column_groups) as groups:
    with Reader(groups, schema, properties=expected['properties']) as reader:
        actual = pa.Table.from_batches(list(reader.scan()))
assert actual.schema.equals(schema)
assert actual.to_pydict() == expected['data']
"""
    env = os.environ.copy()
    if "GCOV_PREFIX" in env:
        env["GCOV_PREFIX"] += "/delta-child"
    if child_preload := env.get("STORAGE_E2E_CHILD_PRELOAD"):
        env["DYLD_INSERT_LIBRARIES"] = child_preload

    # No parent-process reader is opened: both children must resolve cold snapshots.
    for target, groups, version in (
        (old_target, old_groups, 0),
        (new_target, new_groups, 1),
    ):
        expected = _expected_data(delta_table, groups, version)
        payload = {
            "target": str(target),
            "properties": {**properties, "reader.exttable.snapshot_id": "-1"},
            "schema": [
                (field.name, str(field.type), field.nullable) for field in delta_table.schema
            ],
            "files": _file_descriptors(groups),
            "data": expected.to_pydict(),
        }
        child = subprocess.run(
            [sys.executable, "-c", child_code],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr
