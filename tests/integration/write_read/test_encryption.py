"""End-to-end Parquet and Vortex encryption through the Python API."""

import base64
import gc
from unittest import mock

import pyarrow as pa
import pytest
from milvus_storage import Properties, Reader, Transaction, Writer
from milvus_storage import reader as reader_module
from milvus_storage import writer as writer_module
from milvus_storage.exceptions import FFIError, InvalidArgumentError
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
    ]
    + [("rust", 16, "AES_GCM_V1"), ("rust", 32, "AES_GCM_V1")],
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
        writer.write(pa.record_batch([pa.array(range(5), type=pa.int64())], schema=schema))
        column_groups = writer.close()

    read_backends = (
        [None, "rust"] if (key_length in (16, 32) and algorithm == "AES_GCM_V1") else [None]
    )
    with column_groups:
        for read_backend in read_backends:
            read_props = dict(default_properties)
            if read_backend:
                read_props["reader.parquet.backend"] = read_backend
            with Reader(column_groups, schema, properties=read_props) as reader:
                reader.set_key_retriever(lambda metadata: key if metadata == "e2e-key" else None)
                ids = _read_ids(reader, method)
            assert ids == ([0, 2, 4] if method == "take" else list(range(5)))


@pytest.mark.parametrize(
    "key_length,algorithm,reason",
    [(24, "AES_GCM_V1", "24 bytes"), (16, "AES_GCM_CTR_V1", "AES_GCM_CTR_V1")],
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
def test_encryption_keys_are_selected_per_file(temp_case_path, default_properties, cache_enabled):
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
            writer.write(pa.record_batch([pa.array(range(part * 5, part * 5 + 5))], schema=schema))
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
                row for batch in reader.take([0, 4, 5, 9]) for row in batch.column("id").to_pylist()
            ] == [0, 4, 5, 9]
    assert set(seen) == set(keys)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D01: key retriever callback drops the original exception",
)
@pytest.mark.parametrize("method", ["scan", "take", "chunk"])
@pytest.mark.e2e_smoke
def test_key_retriever_failure_retains_original_reason(temp_case_path, default_properties, method):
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
        writer.write(pa.record_batch([pa.array(range(5), type=pa.int64())], schema=schema))
        column_groups = writer.close()

    marker = "kms-e2e-original-cause"

    def failing_retriever(metadata):
        raise RuntimeError(f"{marker}: {metadata}")

    with column_groups, Reader(column_groups, schema, properties=default_properties) as reader:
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


@pytest.mark.parametrize("capability", ["missing", "false"])
@pytest.mark.parametrize(
    "formats",
    [
        {"writer.format": "vortex"},
        {
            "writer.format": "parquet",
            "writer.policy": "schema_based",
            "writer.split.schema_based.patterns": "id,value",
            "writer.split.schema_based.formats": "parquet, vortex ",
        },
    ],
)
@pytest.mark.e2e_smoke
def test_vortex_encryption_requires_native_support(default_properties, formats, capability):
    props = {
        **default_properties,
        **formats,
        "writer.enc.enable": "True",
        "writer.enc.key": base64.b64encode(bytes(range(16))).decode("ascii"),
        "writer.enc.meta": "key-id",
    }
    schema = pa.schema([("id", pa.int64()), ("value", pa.string())])
    with mock.patch.object(writer_module, "get_library") as get_library:
        lib = get_library.return_value.lib
        if capability == "missing":
            del lib.loon_writer_supports_vortex_encryption
        else:
            lib.loon_writer_supports_vortex_encryption.return_value = False
        with pytest.raises(FFIError, match="Vortex encryption support"):
            Writer("unused", schema, props)
        lib.loon_writer_new.assert_not_called()


@pytest.mark.parametrize("fmt,enabled", [("vortex", "false"), ("parquet", "true")])
def test_unaffected_writes_allow_missing_vortex_capability(
    temp_case_path, default_properties, fmt, enabled
):
    props = {
        **default_properties,
        "writer.format": fmt,
        "writer.enc.enable": enabled,
    }
    if enabled == "true":
        props["writer.enc.key"] = base64.b64encode(bytes(range(16))).decode("ascii")
        props["writer.enc.meta"] = "key-id"
    lib = mock.Mock(wraps=writer_module.get_library().lib)
    del lib.loon_writer_supports_vortex_encryption
    batch = pa.record_batch({"id": [1]})
    with mock.patch.object(writer_module, "get_library") as get_library:
        get_library.return_value.lib = lib
        with Writer(temp_case_path, batch.schema, props) as writer:
            writer.write(batch)
            writer.close().destroy()


@pytest.mark.parametrize("method", ["scan", "take", "chunk"])
@pytest.mark.parametrize("key_length", [16, 24, 32])
@pytest.mark.e2e_smoke
def test_vortex_binary_encryption_key_roundtrip(
    temp_case_path, default_properties, method, key_length
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes(
        [(i * 19 + 3) % 256 if i not in (0, key_length // 2) else 0 for i in range(key_length)]
    )
    properties = {
        **default_properties,
        "writer.format": "vortex",
        "writer.enc.enable": "true",
        "writer.enc.key": base64.b64encode(key).decode("ascii"),
        "writer.enc.meta": "vortex-e2e-key",
        "writer.enc.algorithm": "AES_GCM_V1",
    }
    with Writer(temp_case_path, schema, properties) as writer:
        writer.write(pa.record_batch([pa.array(range(5), type=pa.int64())], schema=schema))
        column_groups = writer.close()

    seen = []

    def lookup(metadata):
        seen.append(metadata)
        return key if metadata == "vortex-e2e-key" else None

    with column_groups:
        with Reader(column_groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lookup)
            ids = _read_ids(reader, method)
        assert set(seen) == {"vortex-e2e-key"}
        assert ids == ([0, 2, 4] if method == "take" else list(range(5)))


def test_vortex_writer_rejects_ctr_algorithm(temp_case_path, default_properties):
    encoded = base64.b64encode(bytes(range(16))).decode("ascii")
    props = {
        **default_properties,
        "writer.format": "vortex",
        "writer.enc.enable": "true",
        "writer.enc.key": encoded,
        "writer.enc.algorithm": "AES_GCM_CTR_V1",
    }
    batch = pa.record_batch({"id": [1]})
    with pytest.raises(FFIError) as error:
        with Writer(temp_case_path, batch.schema, props) as writer:
            writer.write(batch)
    assert encoded not in str(error.value)


def test_properties_rejects_embedded_nul_bytes(default_properties):
    with pytest.raises(InvalidArgumentError):
        Properties({**default_properties, "writer.enc.meta": "prefix\x00suffix"})


@pytest.mark.parametrize("cache_enabled", ["true", "false"])
def test_vortex_mixed_plaintext_and_multi_key_parallel_take(
    temp_case_path, default_properties, cache_enabled
):
    schema = pa.schema([pa.field("id", pa.int64())])
    keys = {
        "k1": bytes([0, 11, 22, 33]) * 4,
        "k2": bytes([44, 0, 55, 66]) * 8,
    }
    parts = [
        (None, None),
        ("k1", keys["k1"]),
        ("k2", keys["k2"]),
    ]
    for part, (metadata, key) in enumerate(parts):
        props = {**default_properties, "writer.format": "vortex"}
        if key is not None:
            props.update(
                {
                    "writer.enc.enable": "true",
                    "writer.enc.key": base64.b64encode(key).decode("ascii"),
                    "writer.enc.meta": metadata,
                    "writer.enc.algorithm": "AES_GCM_V1",
                }
            )
        with Writer(temp_case_path, schema, props) as writer:
            writer.write(
                pa.record_batch(
                    [pa.array(range(part * 10, part * 10 + 10), type=pa.int64())],
                    schema=schema,
                )
            )
            written = writer.close()
        with Transaction(temp_case_path, props) as txn:
            txn.append_files(written)
            txn.commit()
        written.destroy()

    read_props = {**default_properties, "reader.metadata_cache.enable": cache_enabled}
    with Transaction(temp_case_path, read_props) as txn:
        manifest = txn.get_manifest()

    seen = []

    def lookup(metadata):
        seen.append(metadata)
        return keys.get(metadata)

    with ColumnGroups.from_list(manifest.column_groups) as groups:
        with Reader(groups, schema, properties=read_props) as reader:
            reader.set_key_retriever(lookup)
            assert _read_ids(reader, "scan") == list(range(30))
            taken = reader.take([0, 9, 10, 19, 20, 29], parallelism=4)
            assert [row for batch in taken for row in batch.column("id").to_pylist()] == [
                0,
                9,
                10,
                19,
                20,
                29,
            ]
    assert set(seen) == {"k1", "k2"}


def _write_two_encrypted_vortex_files(temp_case_path, default_properties, schema, key):
    for part in range(2):
        props = {
            **default_properties,
            "writer.format": "vortex",
            "writer.enc.enable": "true",
            "writer.enc.key": base64.b64encode(key).decode("ascii"),
            "writer.enc.meta": f"stream-k-{part}",
            "writer.enc.algorithm": "AES_GCM_V1",
        }
        with Writer(temp_case_path, schema, props) as writer:
            writer.write(
                pa.record_batch(
                    [pa.array(range(part * 4, part * 4 + 4), type=pa.int64())],
                    schema=schema,
                )
            )
            written = writer.close()
        with Transaction(temp_case_path, props) as txn:
            txn.append_files(written)
            txn.commit()
        written.destroy()

    with Transaction(temp_case_path, default_properties) as txn:
        return txn.get_manifest()


@pytest.mark.parametrize("derive_mode", ["cast", "from_stream", "export_to_c"])
def test_scan_native_stream_keepalive_survives_parent_reader_gc(
    temp_case_path, default_properties, derive_mode
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes((i * 7 + 5) % 256 for i in range(32))
    manifest = _write_two_encrypted_vortex_files(temp_case_path, default_properties, schema, key)

    keepalives = getattr(reader_module, "_STREAM_KEEPALIVES", None)
    before_count = len(keepalives) if keepalives is not None else 0

    with ColumnGroups.from_list(manifest.column_groups) as groups:
        reader = Reader(groups, schema, properties=default_properties)
        reader.set_key_retriever(lambda _meta: key)
        rb = reader.scan()

        if derive_mode == "cast":
            derived = rb.cast(pa.schema([pa.field("id", pa.int64())]))
        elif derive_mode == "from_stream":
            derived = pa.RecordBatchReader.from_stream(rb)
        else:
            c_stream = reader._ffi.new("struct ArrowArrayStream*")
            rb._export_to_c(int(reader._ffi.cast("uintptr_t", c_stream)))
            derived = pa.RecordBatchReader._import_from_c(
                int(reader._ffi.cast("uintptr_t", c_stream))
            )

        # Destroy both parent Reader and original RecordBatchReader before reading.
        reader.close()
        del reader
        del rb
        gc.collect()

        rows = [row for batch in derived for row in batch.column("id").to_pylist()]
        assert rows == list(range(8))
        derived.close()
        del derived
        gc.collect()

    if keepalives is not None:
        assert len(keepalives) == before_count


def test_chunk_reader_keepalive_survives_parent_reader_gc(temp_case_path, default_properties):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes((i * 13 + 3) % 256 for i in range(32))
    manifest = _write_two_encrypted_vortex_files(temp_case_path, default_properties, schema, key)

    with ColumnGroups.from_list(manifest.column_groups) as groups:
        reader = Reader(groups, schema, properties=default_properties)
        reader.set_key_retriever(lambda _meta: key)
        chunk_reader = reader.get_chunk_reader(0)

        # The chunk reader must outlive its parent even when it reuses a Vortex handle.
        reader.close()
        del reader
        gc.collect()

        batches = chunk_reader.get_chunks([0, 1])
        rows = [row for batch in batches for row in batch.column("id").to_pylist()]
        assert rows == list(range(8))
        chunk_reader.close()


def test_scan_keepalive_cleans_up_on_early_close_and_import_failure(
    temp_case_path, default_properties
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes((i * 11 + 1) % 256 for i in range(16))
    manifest = _write_two_encrypted_vortex_files(temp_case_path, default_properties, schema, key)
    keepalives = getattr(reader_module, "_STREAM_KEEPALIVES", None)
    before_count = len(keepalives) if keepalives is not None else 0

    with ColumnGroups.from_list(manifest.column_groups) as groups:
        # 1. Explicit early close without consuming batches frees keepalive entry.
        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lambda _meta: key)
            rb = reader.scan()
            if keepalives is not None:
                assert len(keepalives) == before_count + 1
            rb.close()
            del rb
            gc.collect()
            if keepalives is not None:
                assert len(keepalives) == before_count

        # 2. _import_from_c fails BEFORE taking ownership (c_stream.release != NULL).
        class PreMoveFailReader:
            @staticmethod
            def _import_from_c(_addr):
                raise RuntimeError("pre-move import failure")

        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lambda _meta: key)
            with mock.patch.object(pa, "RecordBatchReader", PreMoveFailReader):
                with pytest.raises(RuntimeError, match="pre-move import failure"):
                    reader.scan()
        gc.collect()
        if keepalives is not None:
            assert len(keepalives) == before_count

        # 3. _import_from_c fails AFTER taking ownership (c_stream.release == NULL).
        orig_rbr = pa.RecordBatchReader

        class PostMoveFailReader:
            @staticmethod
            def _import_from_c(addr):
                imported = orig_rbr._import_from_c(addr)
                imported.close()
                raise RuntimeError("post-move import failure")

        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lambda _meta: key)
            with mock.patch.object(pa, "RecordBatchReader", PostMoveFailReader):
                with pytest.raises(RuntimeError, match="post-move import failure"):
                    reader.scan()
        gc.collect()
        if keepalives is not None:
            assert len(keepalives) == before_count
