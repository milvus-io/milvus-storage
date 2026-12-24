"""Build pinned V3 fixtures and test the Python logical reader."""

import gc
from types import SimpleNamespace
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import storage_schema_pb2 as pb

import milvus_storage.reader as api
from milvus_storage import (
    ColumnGroup,
    ColumnGroupFile,
    ColumnGroups,
    Reader,
    Transaction,
    Writer,
    open_logical_reader,
)
from milvus_storage.exceptions import FFIError, InvalidArgumentError

SEGMENT = "partition/segment"
URI = "s3://endpoint/bucket/"


def collection_schema():
    schema = pb.CollectionSchema(name="pinned\0schema")
    schema.fields.add(fieldID=100, name="id", data_type=pb.Int64, nullable=True)
    schema.fields.add(fieldID=101, name="name", data_type=pb.VarChar, nullable=True)
    items = schema.struct_array_fields.add(fieldID=102, name="items", nullable=True)
    items.fields.add(
        fieldID=103, name="score", data_type=pb.Array, element_type=pb.Int32, nullable=True
    )
    embedding = items.fields.add(
        fieldID=104,
        name="embedding",
        data_type=pb.ArrayOfVector,
        element_type=pb.FloatVector,
        nullable=True,
    )
    embedding.type_params.add(key="dim", value="2")
    return schema.SerializeToString()


SCHEMA = collection_schema()


def local(root):
    return {
        "fs.storage_type": "local",
        "fs.root_path": str(root),
        "reader.record_batch_max_rows": "2",
    }


def external(root):
    return {
        "extfs.source.storage_type": "local",
        "extfs.source.root_path": str(root),
        "extfs.source.address": "endpoint",
        "extfs.source.bucket_name": "bucket",
    }


def write(path, props, batch, chunk):
    writer = Writer(path, batch.schema, {**props, "writer.format": "parquet"})
    for i in range(0, batch.num_rows, chunk):
        writer.write(batch.slice(i, chunk))
        writer.flush()
    with writer.close() as groups:
        return groups.to_list()


def pin(path, props, groups):
    with Transaction(path, props) as txn:
        with ColumnGroups.from_list(groups) as sources:
            txn.append_files(sources)
        return txn.commit()


def load(path, props, version):
    with Transaction(path, props, read_version=version) as txn:
        return txn.get_manifest().column_groups


def write_id(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("wb") as sink:
        pq.write_table(pa.table({"100": [value]}), sink)


def pin_id_file(base, props, key):
    group = ColumnGroup(["100"], "parquet", [ColumnGroupFile(key, 0, 1)])
    version = pin(base, props, [group])
    snapshot = load(base, props, version)
    assert snapshot[0].files[0].path == key
    return snapshot


def check_id(groups, base, props, expected):
    with open_logical_reader(groups, base, SCHEMA, [100], props) as reader:
        assert reader.read_all().column(0).to_pylist() == [expected]


@pytest.mark.parametrize(
    "host", ["endpoint", "[2001:db8::42]", "[2001:db8::42]:9000", "http:9000", "https:9443"]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_manifest_filesystem(tmp_path, host, reverse):
    root = tmp_path / "external"
    default = tmp_path / "default"
    props = {**local(default), **external(root)}
    # A missing authority can select the other endpoint with the same bucket.
    props.update(
        {
            "extfs.source.address": f"http://{host}",
            "extfs.other.address": "second",
            "extfs.other.bucket_name": "bucket",
            "extfs.other.storage_type": "local",
            "extfs.other.root_path": str(default),
        }
    )
    if reverse:
        props = dict(reversed(props.items()))
    prefix = f"s3://{host}/bucket/"
    path = prefix + SEGMENT
    key = SEGMENT + "/_data/ids.parquet"
    write_id(root / key, 42)
    write_id(default / key, -1)
    # Qualified files retain their filesystem under either manifest root.
    for base, file, expected in [
        (path, key, 42),
        (SEGMENT, key, -1),
        (prefix + "qualified", prefix + key, 42),
        ("qualified", prefix + key, 42),
    ]:
        with ColumnGroups.from_list(pin_id_file(base, props, file)) as groups:
            check_id(groups, base, props, expected)
            assert groups.to_list()[0].files[0].path == file


@pytest.mark.parametrize("prefix", ["p:/", "p:", "s3:/", "s3:", "s3://second/"])
def test_qualified_group_uses_sibling_bucket(tmp_path, prefix):
    root, sibling = tmp_path / "primary", tmp_path / "other"
    props = {
        **local(tmp_path / "default"),
        **external(root),
        "extfs.other.address": "second",
        "extfs.other.bucket_name": "sibling",
        "extfs.other.storage_type": "local",
        "extfs.other.root_path": str(sibling),
    }
    file = prefix + "sibling/x.parquet"
    write_id(sibling / "x.parquet", 42)
    write_id(root / file, 99)
    group = ColumnGroup(["100"], "parquet", [ColumnGroupFile(file, 0, 1)])
    with ColumnGroups.from_list([group]) as groups:
        check_id(groups, URI + SEGMENT, props, 42)
        assert groups.to_list()[0].files[0].path == file


@pytest.mark.parametrize(
    "segment,name,collision",
    [
        (SEGMENT, "ids#v1.parquet", f"{SEGMENT}/_data/ids"),
        (SEGMENT, "ids?v1.parquet", f"{SEGMENT}/_data/ids"),
        (SEGMENT, "ids%2Fv1.parquet", f"{SEGMENT}/_data/ids/v1.parquet"),
        (SEGMENT, "ids%20v1.parquet", f"{SEGMENT}/_data/ids v1.parquet"),
        ("partition/é space", "ids.parquet", "partition/é space/_data/ids"),
        ("p:bucket/seg", "ids.parquet", "seg/_data/ids.parquet"),
    ],
)
def test_external_literal_keys(tmp_path, segment, name, collision):
    props = external(tmp_path)
    path = URI + quote(segment)
    key = f"{segment}/_data/{name}"
    write_id(tmp_path / key, 42)
    write_id(tmp_path / collision, 99)
    with ColumnGroups.from_list(pin_id_file(path, props, key)) as groups:
        check_id(groups, path, props, 42)


def test_nested(tmp_path):
    props = local(tmp_path)
    scores = pb.ScalarField(int_data=pb.IntArray(data=[1, 2])).SerializeToString()
    embeddings = [[bytes([2 * row + i]) * 8 for i in range(2)] for row in range(5)]
    embeddings[1] = None
    embeddings[2] = []
    columns = {
        0: pa.array(range(5)),
        1: pa.array(range(12, 17)),
        100: pa.array(range(40, 45)),
        101: pa.array(["a", None, "", "café", "longer than twelve"]),
        103: pa.array([scores, None, b"", scores, scores]),
        104: pa.array(embeddings, pa.list_(pa.binary(8))),
    }
    files = []
    for i, (field, array) in enumerate(columns.items()):
        schema = pa.schema([pa.field(str(field), array.type, metadata={"source": "physical"})])
        files.extend(write(SEGMENT, props, pa.record_batch([array], schema=schema), 2 + i % 3))
    snapshot = load(SEGMENT, props, pin(SEGMENT, props, files))
    ids = [102, 1, 100, 0, 101]
    members = [pa.field("score", pa.int32(), False), pa.field("embedding", pa.binary(8), False)]
    typ = pa.list_(pa.field("item", pa.struct(members), False))
    with ColumnGroups.from_list(snapshot) as groups:
        with Reader(
            groups, pa.schema([("100", pa.int64())]), columns=["100"], properties=props
        ) as physical:
            with physical.scan() as stream:
                assert stream.read_all().to_pydict() == {"100": list(range(40, 45))}
    for projection in [ids, [102]]:
        with ColumnGroups.from_list(snapshot) as groups:
            reader = open_logical_reader(
                groups, SEGMENT, bytes(bytearray(SCHEMA)), projection.copy(), props
            )
        gc.collect()
        with reader:
            schema = reader.schema
            assert schema.names == list(map(str, projection))
            assert schema.field(0).equals(pa.field("102", typ), check_metadata=True)
            assert schema.metadata is None and all(f.metadata is None for f in schema)
            first = reader.read_next_batch()
            rest = list(reader)
            assert rest
        reader.close()
        table = pa.Table.from_batches([first] + rest, schema=schema)
        table.validate(full=True)
        assert table["102"].to_pylist() == [
            (
                None
                if row is None
                else [{"score": i + 1, "embedding": value} for i, value in enumerate(row)]
            )
            for row in embeddings
        ]
        for field in projection[1:]:
            assert table[str(field)].to_pylist() == columns[field].to_pylist()


@pytest.fixture
def source(tmp_path):
    props = local(tmp_path)
    # Malformed scores fail during the first read, after a successful open.
    batch = pa.record_batch(
        {
            "100": [1, 2, 3],
            "103": [b"\xff"] * 3,
            "104": pa.array([[], [], []], pa.list_(pa.binary(8))),
        }
    )
    with ColumnGroups.from_list(write(SEGMENT, props, batch, 2)) as groups:
        yield groups, props


def test_rejections(source):
    groups, props = source
    metadata = SEGMENT + "/_metadata"
    manifest = metadata + "/manifest-1.avro"
    for base in ["", "/", "///", URI + "///", metadata, metadata + "/", manifest, manifest + "/"]:
        with pytest.raises(FFIError, match="segment"):
            open_logical_reader(groups, base, SCHEMA, [100], props)
    with pytest.raises(InvalidArgumentError):
        open_logical_reader(groups, "segment\0other", SCHEMA, [100], props)
    for ids in [[], [2**63], [True], [1.5]]:
        with pytest.raises(InvalidArgumentError):
            open_logical_reader(groups, SEGMENT, SCHEMA, ids, props)
    for ids in [[100, 100], [103], [101], [(1 << 40) + 100], [999], [-1]]:
        with pytest.raises(FFIError):
            open_logical_reader(groups, SEGMENT, SCHEMA, ids, props)
    for schema in [b"", b"\xff"]:
        with pytest.raises(FFIError):
            open_logical_reader(groups, SEGMENT, schema, [100], props)
    with pytest.raises(FFIError, match="extfs"):
        open_logical_reader(groups, URI + SEGMENT, SCHEMA, [100], props)
    with open_logical_reader(groups, SEGMENT, SCHEMA, [102], props) as reader:
        with pytest.raises(pa.ArrowException):
            reader.read_next_batch()
    with open_logical_reader(groups, SEGMENT + "/", SCHEMA, [100], props) as reader:
        assert reader.read_all().to_pydict() == {"100": [1, 2, 3]}


@pytest.mark.parametrize(
    "mode", ["success", "empty", "cancel", "early", "import_error", "native_error", "schema_error"]
)
def test_stream_transfer(source, monkeypatch, mode):
    groups, props = source
    ffi = api.get_ffi()
    released = []
    schema = pa.schema([("100", pa.int64())])
    empty = pa.record_batch([pa.array([], pa.int64())], schema=schema)
    native_open = api.get_library().lib.loon_logical_reader_open
    addresses = []

    def export(*args):
        stream = args[-1]
        if mode == "empty":
            # Native file readers reject empty file ranges. Supply a valid Arrow
            # stream containing a zero-row batch followed by EOF.
            native = pa.RecordBatchReader.from_batches(schema, [empty])
            native._export_to_c(int(ffi.cast("uintptr_t", stream)))
            result = ffi.new("LoonFFIResult*")[0]
        else:
            result = native_open(*args)
            if result.err_code:
                return result
        original = stream.release
        get_next = stream.get_next

        @ffi.callback("int(struct ArrowArrayStream*, struct ArrowArray*)")
        def next_batch(ptr, out):
            code = get_next(ptr, out)
            if not code and out.release and out.length:
                addresses.append(int(ffi.cast("uintptr_t", out.children[0].buffers[1])))
            return code

        callbacks.append(next_batch)
        stream.get_next = next_batch

        @ffi.callback("void(struct ArrowArrayStream*)")
        def release(ptr):
            released.append(True)
            ptr.release = original
            original(ptr)

        callbacks.append(release)
        stream.release = release
        if mode == "schema_error":

            @ffi.callback("int(struct ArrowArrayStream*, struct ArrowSchema*)")
            def fail_schema(ptr, out):
                return 22

            callbacks.append(fail_schema)
            stream.get_schema = fail_schema
        if mode == "native_error":
            raise FFIError("failed open")
        return result

    # Keep the CFFI callbacks alive until PyArrow releases the moved stream.
    callbacks = []
    monkeypatch.setattr(
        api,
        "get_library",
        lambda: SimpleNamespace(lib=SimpleNamespace(loon_logical_reader_open=export)),
    )
    if mode == "import_error":

        def fail_import(ptr):
            raise ValueError("import")

        monkeypatch.setattr(pa, "RecordBatchReader", SimpleNamespace(_import_from_c=fail_import))
        with pytest.raises(ValueError, match="import"):
            open_logical_reader(groups, SEGMENT, SCHEMA, [100], props)
    elif mode == "schema_error":
        with pytest.raises(pa.ArrowException):
            open_logical_reader(groups, SEGMENT, SCHEMA, [100], props)
    elif mode == "native_error":
        with pytest.raises(FFIError, match="failed open"):
            open_logical_reader(groups, SEGMENT, SCHEMA, [100], props)
    else:
        reader = open_logical_reader(groups, SEGMENT, SCHEMA, [100], props)
        assert not released
        if mode == "cancel":
            with pytest.raises(KeyboardInterrupt), reader:
                raise KeyboardInterrupt
        else:
            with reader:
                if mode == "success":
                    first = reader.read_next_batch()
                    assert first.column(0).buffers()[1].address == addresses[0]
                    assert reader.read_all().num_rows + first.num_rows == 3
                elif mode == "empty":
                    assert reader.read_next_batch().num_rows == 0
                    with pytest.raises(StopIteration):
                        reader.read_next_batch()
                    table = reader.read_all()
                    assert table.num_rows == 0 and table.schema == schema
        reader.close()
        assert released == [True]
        del reader
        gc.collect()
    assert released == [True]
