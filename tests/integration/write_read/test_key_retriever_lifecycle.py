"""Lifecycle, concurrency, and GC tests for Python Reader.set_key_retriever."""

import base64
import gc
import threading
import weakref

import pyarrow as pa
import pytest
from milvus_storage import Reader, Transaction, Writer
from milvus_storage._ffi import get_ffi
from milvus_storage.manifest import ColumnGroups
from milvus_storage.reader import _KEY_RETRIEVER_HANDLES, _KEY_RETRIEVER_HANDLES_LOCK


def _live_handle_count():
    with _KEY_RETRIEVER_HANDLES_LOCK:
        return len(_KEY_RETRIEVER_HANDLES)


def _write_encrypted(path, default_properties, schema, values, key, meta):
    props = {
        **default_properties,
        "writer.format": "vortex",
        "writer.enc.enable": "true",
        "writer.enc.key": base64.b64encode(key).decode("ascii"),
        "writer.enc.meta": meta,
        "writer.enc.algorithm": "AES_GCM_V1",
    }
    with Writer(path, schema, props) as writer:
        writer.write(pa.record_batch([pa.array(values, type=pa.int64())], schema=schema))
        return writer.close()


def _commit_encrypted_parts(path, default_properties, schema, keys):
    for part, (meta, key) in enumerate(keys.items()):
        written = _write_encrypted(
            path, default_properties, schema, range(part * 5, part * 5 + 5), key, meta
        )
        with Transaction(path, default_properties) as txn:
            txn.append_files(written)
            txn.commit()
        written.destroy()


@pytest.mark.parametrize(
    "stream_mode,cache_enabled",
    [("direct", "false"), ("direct", "true"), ("cast", "false"), ("export_to_c", "false")],
)
def test_key_retriever_survives_close_gc_and_replacement(
    temp_case_path, default_properties, stream_mode, cache_enabled
):
    schema = pa.schema([pa.field("id", pa.int64())])
    keys = {"k1": bytes([0, 13, 27, 41]) * 4, "k2": bytes([53, 0, 67, 81]) * 8}
    _commit_encrypted_parts(temp_case_path, default_properties, schema, keys)
    read_props = {**default_properties, "reader.metadata_cache.enable": cache_enabled}
    with Transaction(temp_case_path, read_props) as txn:
        manifest = txn.get_manifest()

    seen1, seen2 = [], []
    lock = threading.Lock()
    cond = threading.Condition()
    in_flight, overlapped = [0], [False]

    class Lookup:
        def __init__(self, target, check_overlap=False):
            self._target, self._check_overlap = target, check_overlap

        def __call__(self, metadata):
            if self._check_overlap:
                with cond:
                    in_flight[0] += 1
                    if in_flight[0] >= 2:
                        overlapped[0] = True
                        cond.notify_all()
                    else:
                        cond.wait(timeout=5.0)
                    in_flight[0] -= 1
            with lock:
                self._target.append(metadata)
            return keys.get(metadata)

    gc.collect()
    baseline = _live_handle_count()
    with ColumnGroups.from_list(manifest.column_groups) as groups:
        cb1 = Lookup(seen1)
        ref1 = weakref.ref(cb1)
        reader = Reader(groups, schema, properties=read_props)
        reader.set_key_retriever(cb1)
        del cb1

        raw_stream = reader.scan()
        if stream_mode == "direct":
            stream = raw_stream
        elif stream_mode == "cast":
            stream = raw_stream.cast(schema)
            del raw_stream
        else:
            ffi = get_ffi()
            c_stream = ffi.new("struct ArrowArrayStream*")
            raw_stream._export_to_c(int(ffi.cast("uintptr_t", c_stream)))
            del raw_stream
            stream = pa.RecordBatchReader._import_from_c(int(ffi.cast("uintptr_t", c_stream)))
        chunk_reader = reader.get_chunk_reader(0)

        # On direct/uncached mode, also verify live replacement + concurrent take overlap.
        if stream_mode == "direct" and cache_enabled == "false":
            cb2 = Lookup(seen2, check_overlap=True)
            ref2 = weakref.ref(cb2)
            reader.set_key_retriever(cb2)
            del cb2
            take_ids = [
                r
                for b in reader.take([0, 4, 5, 9], parallelism=4)
                for r in b.column("id").to_pylist()
            ]
            assert take_ids == [0, 4, 5, 9] and overlapped[0] and set(seen2) == set(keys)
        else:
            ref2 = None

        reader.close()
        del reader
        gc.collect()
        assert ref1() is not None and _live_handle_count() == baseline + 1
        if ref2 is not None:
            assert ref2() is None

        before = len(seen1)
        assert [r for b in stream for r in b.column("id").to_pylist()] == list(range(10))
        if cache_enabled == "false":
            assert len(seen1) > before
        stream.close()
        del stream
        gc.collect()
        assert ref1() is not None

        chunk_ids = [
            r
            for b in chunk_reader.get_chunks([0, 1], parallelism=2)
            for r in b.column("id").to_pylist()
        ]
        assert chunk_ids == list(range(10))
        ffi = get_ffi()
        with _KEY_RETRIEVER_HANDLES_LOCK:
            assert all(ffi.from_handle(h).buffers == {} for h in _KEY_RETRIEVER_HANDLES.values())

        chunk_reader.close()
        del chunk_reader
        gc.collect()
        assert ref1() is None and _live_handle_count() == baseline


def test_key_retriever_cycle_gc_reentrant_close_and_bytes_subclass(
    temp_case_path, default_properties
):
    schema = pa.schema([pa.field("id", pa.int64())])
    key = bytes([0, 9, 18, 27]) * 4
    gc.collect()
    baseline = _live_handle_count()

    with _write_encrypted(
        temp_case_path, default_properties, schema, range(4), key, "edge-key"
    ) as groups:
        # 1) Spoofed bytes subclass __len__ normalized to actual buffer length.
        class LyingBytes(bytes):
            def __len__(self):
                return 32

        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(lambda m: LyingBytes(key) if m == "edge-key" else None)
            assert [r for b in reader.scan() for r in b.column("id").to_pylist()] == list(range(4))

        # 2) Callback capturing its Reader is collected by cycle GC without close().
        class Holder:
            def __init__(self):
                self.reader = Reader(groups, schema, properties=default_properties)

        holder = Holder()
        holder.reader.set_key_retriever(lambda m, h=holder: key if m == "edge-key" else None)
        assert [r for b in holder.reader.scan() for r in b.column("id").to_pylist()] == list(
            range(4)
        )
        href, rref = weakref.ref(holder), weakref.ref(holder.reader)
        del holder
        gc.collect()
        assert href() is None and rref() is None and _live_handle_count() == baseline

        # 3) Reentrant Reader.close() / ChunkReader.close() + gc.collect() during _release_ctx.
        reentered = []
        inner = Reader(groups, schema, properties=default_properties)
        inner.set_key_retriever(lambda m: key if m == "edge-key" else None)
        outer = Reader(groups, schema, properties=default_properties)

        class ReentrantCb:
            def __init__(self, target, other=None):
                self.target, self.other = target, other

            def __call__(self, m):
                return key if m == "edge-key" else None

            def __del__(self):
                reentered.append(self.target._closed)
                self.target.close()
                if self.other is not None:
                    self.other.close()
                gc.collect()

        outer.set_key_retriever(ReentrantCb(outer, inner))
        del inner
        assert [r for b in outer.scan() for r in b.column("id").to_pylist()] == list(range(4))
        outer.close()

        chunk_cb = ReentrantCb(None)
        with Reader(groups, schema, properties=default_properties) as reader:
            reader.set_key_retriever(chunk_cb)
            chunk = reader.get_chunk_reader(0)
            chunk_cb.target = chunk
            del chunk_cb
        assert chunk.get_chunk(0).column("id").to_pylist() == list(range(4))
        chunk.close()
        gc.collect()
        assert reentered == [True, True] and _live_handle_count() == baseline
