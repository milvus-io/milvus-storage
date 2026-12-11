"""End-to-end Parquet encryption through the Python API."""

import base64
import threading
import time

import pyarrow as pa
import pytest
from milvus_storage import Reader, ThreadPool, Transaction, Writer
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
        properties["parquet.backend"] = backend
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
                read_props["parquet.backend"] = read_backend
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
        "parquet.backend": "rust",
        "writer.enc.enable": "true",
        "writer.enc.key": encoded,
        "writer.enc.algorithm": algorithm,
    }
    batch = pa.record_batch({"id": [1]})
    with pytest.raises(FFIError, match=reason) as error:
        with Writer(temp_case_path, batch.schema, props) as writer:
            writer.write(batch)
    assert encoded not in str(error.value)


def test_parallel_encrypted_groups_share_one_key_callback(
    temp_case_path, simple_schema, batch_generator, default_properties
):
    key = bytes(range(16))
    properties = dict(default_properties)
    properties.update(
        {
            "writer.policy": "schema_based",
            "writer.split.schema_based.patterns": "id|name,value",
            "writer.enc.enable": "true",
            "writer.enc.key": base64.b64encode(key).decode("ascii"),
            "writer.enc.meta": "scan-key",
        }
    )
    batch = batch_generator(10)
    with Writer(temp_case_path, simple_schema, properties) as writer:
        writer.write(batch)
        groups = writer.close()

    active = threading.Lock()
    calls = []
    overlap = threading.Event()

    def lookup(metadata):
        if not active.acquire(blocking=False):
            overlap.set()
            return None
        try:
            calls.append(metadata)
            # Release the GIL while the other column group opens its file.
            time.sleep(0.01)
            return key
        finally:
            active.release()

    read_properties = dict(default_properties)
    read_properties["reader.metadata_cache.enable"] = "false"
    with groups:
        assert len(groups.to_list()) == 2
        owns_pool = not ThreadPool.is_initialized()
        if owns_pool:
            ThreadPool.init(2)
        try:
            with Reader(groups, simple_schema, properties=read_properties) as reader:
                reader.set_key_retriever(lookup)
                for _ in range(2):
                    with reader.scan() as scan:
                        assert scan.read_all().equals(pa.Table.from_batches([batch]))
        finally:
            if owns_pool:
                ThreadPool.release()
    assert not overlap.is_set()
    assert len(calls) >= 4
    assert set(calls) == {"scan-key"}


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
