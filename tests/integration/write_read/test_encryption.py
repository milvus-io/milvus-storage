"""End-to-end Parquet and Vortex encryption through the Python API."""

import base64

import pyarrow as pa
import pytest
from milvus_storage import Reader, Transaction, Writer
from milvus_storage.exceptions import FFIError
from milvus_storage.manifest import ColumnGroups


def _read_ids(reader, method):
    if method == "scan":
        batches = list(reader.scan())
    elif method == "take":
        batches = reader.take([0, 2, 4])
    else:
        with reader.get_chunk_reader(0) as chunk_reader:
            batches = [chunk_reader.get_chunk(0)]
    return [row for batch in batches for row in batch.column("id").to_pylist()]


@pytest.mark.parametrize("method", ["scan", "take", "chunk"])
@pytest.mark.parametrize(
    "backend,key_length,algorithm",
    [
        (backend, length, algorithm)
        for backend in (None, "cpp")
        for length in (16, 24, 32)
        for algorithm in ("AES_GCM_V1", "AES_GCM_CTR_V1")
    ] + [("rust", 16, "AES_GCM_V1"), ("rust", 32, "AES_GCM_V1")],
)
@pytest.mark.e2e_smoke
def test_binary_encryption_key_roundtrip(
    temp_case_path, default_properties, method, backend, key_length, algorithm
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes((i * 17 + 1) % 256 for i in range(key_length))
    properties = dict(default_properties)
    if backend:
        properties["writer.parquet.backend"] = backend
    properties.update(
        {
            "writer.format": "parquet",
            "writer.enc.enable": "true",
            "writer.enc.key": base64.b64encode(key).decode("ascii"),
            "writer.enc.meta": "e2e-key",
            "writer.enc.algorithm": algorithm,
        }
    )
    with Writer(temp_case_path, schema, properties) as writer:
        writer.write(
            pa.record_batch([pa.array(range(5), type=pa.int64())], schema=schema)
        )
        column_groups = writer.close()

    read_backends = [None, "rust"] if (key_length in (16, 32) and algorithm == "AES_GCM_V1") else [None]
    with column_groups:
        for read_backend in read_backends:
            read_props = dict(default_properties)
            if read_backend:
                read_props["reader.parquet.backend"] = read_backend
            with Reader(column_groups, schema, properties=read_props) as reader:
                reader.set_key_retriever(
                    lambda metadata: key if metadata == "e2e-key" else None
                )
                ids = _read_ids(reader, method)
            assert ids == ([0, 2, 4] if method == "take" else list(range(5)))


@pytest.mark.parametrize(
    "key_length,algorithm,reason",
    [(24, "AES_GCM_V1", "24 bytes"),
     (16, "AES_GCM_CTR_V1", "AES_GCM_CTR_V1")],
)
def test_rust_writer_rejects_unsupported_encryption(
    temp_case_path, default_properties, key_length, algorithm, reason
):
    encoded = base64.b64encode(bytes(range(key_length))).decode("ascii")
    props = {
        **default_properties,
        "writer.format": "parquet",
        "writer.parquet.backend": "rust",
        "writer.enc.enable": "true",
        "writer.enc.key": encoded,
        "writer.enc.algorithm": algorithm,
    }
    batch = pa.record_batch({"id": [1]})
    with pytest.raises(FFIError, match=reason) as error:
        with Writer(temp_case_path, batch.schema, props) as writer:
            writer.write(batch)
    assert encoded not in str(error.value)


@pytest.mark.parametrize("cache_enabled", ["true", "false"])
def test_encryption_keys_are_selected_per_file(
    temp_case_path, default_properties, cache_enabled
):
    schema = pa.schema([pa.field("id", pa.int64())])
    keys = {
        "first": bytes([0, 255, 128, 1]) * 4,
        "second": bytes([1, 128, 255, 0]) * 4,
    }
    for part, (metadata, key) in enumerate(keys.items()):
        properties = dict(default_properties)
        properties.update(
            {
                "writer.enc.enable": "true",
                "writer.enc.key": base64.b64encode(key).decode("ascii"),
                "writer.enc.meta": metadata,
            }
        )
        with Writer(temp_case_path, schema, properties) as writer:
            writer.write(
                pa.record_batch(
                    [pa.array(range(part * 5, part * 5 + 5))], schema=schema
                )
            )
            written = writer.close()
        with Transaction(temp_case_path, properties) as txn:
            txn.append_files(written)
            txn.commit()
        written.destroy()

    read_properties = dict(default_properties)
    read_properties["reader.metadata_cache.enable"] = cache_enabled
    with Transaction(temp_case_path, read_properties) as txn:
        manifest = txn.get_manifest()

    seen = []

    def lookup(metadata):
        seen.append(metadata)
        return keys.get(metadata)

    with ColumnGroups.from_list(manifest.column_groups) as groups:
        with Reader(groups, schema, properties=read_properties) as reader:
            reader.set_key_retriever(lookup)
            assert _read_ids(reader, "scan") == list(range(10))
            assert [
                row
                for batch in reader.take([0, 4, 5, 9])
                for row in batch.column("id").to_pylist()
            ] == [0, 4, 5, 9]
    assert set(seen) == set(keys)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D01: key retriever callback drops the original exception",
)
@pytest.mark.parametrize("method", ["scan", "take", "chunk"])
@pytest.mark.e2e_smoke
def test_key_retriever_failure_retains_original_reason(
    temp_case_path, default_properties, method
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes([0, 255, 128, 1]) * 4
    properties = dict(default_properties)
    properties.update(
        {
            "writer.enc.enable": "true",
            "writer.enc.key": base64.b64encode(key).decode("ascii"),
            "writer.enc.meta": "e2e-key",
        }
    )
    with Writer(temp_case_path, schema, properties) as writer:
        writer.write(
            pa.record_batch([pa.array(range(5), type=pa.int64())], schema=schema)
        )
        column_groups = writer.close()

    marker = "kms-e2e-original-cause"

    def failing_retriever(metadata):
        raise RuntimeError(f"{marker}: {metadata}")

    with column_groups, Reader(
        column_groups, schema, properties=default_properties
    ) as reader:
        reader.set_key_retriever(failing_retriever)
        with pytest.raises(FFIError) as failure:
            _read_ids(reader, method)

    error = failure.value
    seen = set()
    messages = []
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        messages.append(str(error))
        error = error.__cause__ or error.__context__
    assert marker in "\n".join(messages)


def _assert_vortex_groups(column_groups):
    groups = column_groups.to_list()
    assert groups and all(group.format == "vortex" for group in groups)


def _write_vortex(
    path, default_properties, schema, arrays, key=None, meta=None, algorithm="AES_GCM_V1", extra=None
):
    props = {**default_properties, "writer.format": "vortex", **(extra or {})}
    if key is not None:
        props.update(
            {
                "writer.enc.enable": "true",
                "writer.enc.key": base64.b64encode(key).decode("ascii"),
                "writer.enc.meta": meta,
                "writer.enc.algorithm": algorithm,
            }
        )
    with Writer(path, schema, props) as writer:
        writer.write(pa.record_batch(arrays, schema=schema))
        return writer.close()


def _commit_vortex_parts(path, default_properties, schema, parts):
    for part, (meta, key, algorithm) in enumerate(parts):
        written = _write_vortex(
            path,
            default_properties,
            schema,
            [pa.array(range(part * 5, part * 5 + 5), type=pa.int64())],
            key=key,
            meta=meta,
            algorithm=algorithm or "AES_GCM_V1",
        )
        _assert_vortex_groups(written)
        with Transaction(path, default_properties) as txn:
            txn.append_files(written)
            txn.commit()
        written.destroy()


@pytest.mark.parametrize("method", ["scan", "take", "chunk"])
@pytest.mark.parametrize("key_length", [16, 24, 32])
@pytest.mark.parametrize("algorithm", ["AES_GCM_V1", "AES_GCM_CTR_V1"])
@pytest.mark.e2e_smoke
def test_vortex_binary_encryption_key_roundtrip(
    temp_case_path, default_properties, method, key_length, algorithm
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes(
        [(i * 19 + 3) % 256 if i not in (0, key_length // 2) else 0 for i in range(key_length)]
    )
    with _write_vortex(
        temp_case_path,
        default_properties,
        schema,
        [pa.array(range(5), type=pa.int64())],
        key=key,
        meta="vortex-e2e-key",
        algorithm=algorithm,
    ) as column_groups:
        _assert_vortex_groups(column_groups)
        seen = []
        with Reader(column_groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(
                lambda m: (seen.append(m), key if m == "vortex-e2e-key" else None)[1]
            )
            ids = _read_ids(reader, method)
        assert seen == ["vortex-e2e-key"]
        assert ids == ([0, 2, 4] if method == "take" else list(range(5)))


@pytest.mark.parametrize("algorithm", ["AES_GCM_V1", "AES_GCM_CTR_V1"])
def test_vortex_encryption_rejections(temp_case_path, default_properties, algorithm):
    schema = pa.schema([pa.field("id", pa.int64())])
    batch = pa.record_batch([pa.array(range(5), type=pa.int64())], schema=schema)

    for bad_key in ("not-valid-base64!", base64.b64encode(bytes(range(15))).decode("ascii")):
        props = {
            **default_properties,
            "writer.format": "vortex",
            "writer.enc.enable": "true",
            "writer.enc.key": bad_key,
            "writer.enc.meta": "vortex-bad-key",
            "writer.enc.algorithm": algorithm,
        }
        with pytest.raises(FFIError, match="writer.enc.key") as error:
            with Writer(temp_case_path, schema, props) as writer:
                writer.write(batch)
        assert bad_key not in str(error.value)

    good_key = bytes((i * 11 + 5) % 256 for i in range(32))
    wrong_key = bytes((i * 7 + 1) % 256 for i in range(32))
    with _write_vortex(
        temp_case_path,
        default_properties,
        schema,
        [pa.array(range(5), type=pa.int64())],
        key=good_key,
        meta="vortex-secret",
        algorithm=algorithm,
    ) as column_groups:
        for retriever, pattern in (
            (None, "(?i)encrypt"),
            (lambda _: None, "(?i)key not found"),
            (lambda _: wrong_key, "(?i)decrypt"),
        ):
            with Reader(column_groups, schema, properties=default_properties) as reader:
                if retriever is not None:
                    reader.set_key_retriever(retriever)
                with pytest.raises(FFIError, match=pattern):
                    _read_ids(reader, "scan")


@pytest.mark.parametrize("cache_enabled", ["true", "false"])
def test_vortex_mixed_plaintext_and_multi_key_parallel_take(
    temp_case_path, default_properties, cache_enabled
):
    schema = pa.schema([pa.field("id", pa.int64())])
    keys = {"k1": bytes([0, 11, 22, 33]) * 4, "k2": bytes([44, 0, 55, 66]) * 8}
    _commit_vortex_parts(
        temp_case_path,
        default_properties,
        schema,
        [(None, None, None), ("k1", keys["k1"], "AES_GCM_V1"), ("k2", keys["k2"], "AES_GCM_CTR_V1")],
    )
    read_props = {**default_properties, "reader.metadata_cache.enable": cache_enabled}
    with Transaction(temp_case_path, read_props) as txn:
        manifest = txn.get_manifest()

    seen = []
    with ColumnGroups.from_list(manifest.column_groups) as groups:
        with Reader(groups, schema, properties=read_props) as reader:
            reader.set_key_retriever(lambda m: (seen.append(m), keys.get(m))[1])
            assert _read_ids(reader, "scan") == list(range(15))
            after_scan = len(seen)
            take_ids = [
                r
                for b in reader.take([0, 4, 5, 9, 10, 14], parallelism=4)
                for r in b.column("id").to_pylist()
            ]
            assert take_ids == [0, 4, 5, 9, 10, 14]
            after_take = len(seen)
            with reader.get_chunk_reader(0) as cr:
                chunk_ids = [
                    r for b in cr.get_chunks([0, 1, 2]) for r in b.column("id").to_pylist()
                ]
            assert chunk_ids == list(range(15))
    assert set(seen) == set(keys)
    assert (after_scan == len(keys) and len(seen) == after_scan) if cache_enabled == "true" else (
        after_take > after_scan and len(seen) > after_take
    )


def test_vortex_schema_based_mixed_format_encryption(temp_case_path, default_properties):
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("val", pa.string())])
    key = bytes((i * 23 + 7) % 256 for i in range(32))
    expected_ids = list(range(6))
    expected_vals = [f"v-{i}" for i in expected_ids]
    with _write_vortex(
        temp_case_path,
        default_properties,
        schema,
        [pa.array(expected_ids, type=pa.int64()), pa.array(expected_vals, type=pa.string())],
        key=key,
        meta="mixed-key",
        extra={
            "writer.policy": "schema_based",
            "writer.split.schema_based.patterns": "id,val",
            "writer.split.schema_based.formats": "parquet,vortex",
        },
    ) as groups:
        assert {tuple(g.columns): g.format for g in groups.to_list()} == {
            ("id",): "parquet",
            ("val",): "vortex",
        }
        for col in ("id", "val"):
            with Reader(groups, schema, columns=[col], properties=default_properties) as reader:
                with pytest.raises(FFIError, match="(?i)encrypt"):
                    list(reader.scan())
        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lambda m: key if m == "mixed-key" else None)
            batches = list(reader.scan())
            assert [r for b in batches for r in b.column("id").to_pylist()] == expected_ids
            assert [r for b in batches for r in b.column("val").to_pylist()] == expected_vals
            take = reader.take([0, 3, 5])
            assert [r for b in take for r in b.column("id").to_pylist()] == [0, 3, 5]
            assert [r for b in take for r in b.column("val").to_pylist()] == ["v-0", "v-3", "v-5"]


@pytest.mark.parametrize("format_version", ["1", "2"])
def test_vortex_format_versions_and_predicate_encryption(
    temp_case_path, default_properties, format_version
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes((i * 29 + 1) % 256 for i in range(16))
    meta = f"vortex-v{format_version}-key"
    with _write_vortex(
        temp_case_path,
        default_properties,
        schema,
        [pa.array(range(6), type=pa.int64())],
        key=key,
        meta=meta,
        extra={"writer.vortex.format_version": format_version},
    ) as groups:
        _assert_vortex_groups(groups)
        seen = []
        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lambda m: (seen.append(m), key if m == meta else None)[1])
            filtered = [
                r for b in reader.scan(predicate="id > 2") for r in b.column("id").to_pylist()
            ]
        assert seen == [meta]
        assert filtered == [3, 4, 5]
