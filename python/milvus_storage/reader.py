"""
Reader classes for milvus-storage.
"""

import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa  # type: ignore
    from .manifest import ColumnGroups

from ._ffi import (
    LOON_CHUNK_METADATA_ALL,
    LOON_CHUNK_METADATA_ESTIMATED_MEMORY,
    LOON_CHUNK_METADATA_NUMOFROWS,
    check_result,
    get_ffi,
    get_library,
)
from .exceptions import InvalidArgumentError, ResourceError
from .properties import Properties


class _KeyRetrieverState:
    """Per-registration state owned by native code via LoonKeyRetriever.ctx."""

    __slots__ = ("callback", "lock", "buffers")

    def __init__(self, callback):
        self.callback = callback
        self.lock = threading.Lock()
        self.buffers: Dict[int, Any] = {}


_KEY_RETRIEVER_HANDLES: Dict[int, Any] = {}
_KEY_RETRIEVER_HANDLES_LOCK = threading.RLock()
_KEY_RETRIEVER_CALLBACKS_LOCK = threading.Lock()
_KEY_RETRIEVER_CALLBACKS = None


def _create_key_retriever_callbacks():
    ffi = get_ffi()
    handles = _KEY_RETRIEVER_HANDLES
    handles_lock = _KEY_RETRIEVER_HANDLES_LOCK

    @ffi.callback("int(void*, const uint8_t*, size_t, uint8_t**, size_t*)", error=1)
    def _retrieve_key(ctx, meta_ptr, meta_len, out_key, out_len):
        out_key[0] = ffi.NULL
        out_len[0] = 0
        if ctx == ffi.NULL:
            return 1
        state = None
        buf_addr = None
        try:
            state = ffi.from_handle(ctx)
            metadata = bytes(ffi.buffer(meta_ptr, meta_len)).decode("utf-8") if meta_len > 0 else ""
            result = state.callback(metadata)
            if isinstance(result, str):
                result = result.encode("utf-8")
            if type(result) is bytes:
                result_bytes = result
            elif isinstance(result, (bytes, bytearray, memoryview)):
                result_bytes = memoryview(result).tobytes()
            else:
                return 1
            if not result_bytes:
                return 1
            buf = ffi.new("uint8_t[]", result_bytes)
            buf_addr = int(ffi.cast("uintptr_t", buf))
            with state.lock:
                state.buffers[buf_addr] = buf
            out_key[0] = buf
            out_len[0] = len(result_bytes)
            return 0
        except Exception:
            if state is not None and buf_addr is not None:
                with state.lock:
                    state.buffers.pop(buf_addr, None)
            out_key[0] = ffi.NULL
            out_len[0] = 0
            return 1

    @ffi.callback("void(void*, uint8_t*, size_t)")
    def _free_key(ctx, key_ptr, key_len):
        if ctx == ffi.NULL or key_ptr == ffi.NULL:
            return
        popped = None
        try:
            state = ffi.from_handle(ctx)
            with state.lock:
                popped = state.buffers.pop(int(ffi.cast("uintptr_t", key_ptr)), None)
        except Exception:
            pass
        del popped

    @ffi.callback("void(void*)")
    def _release_ctx(ctx):
        if ctx == ffi.NULL:
            return
        popped = None
        try:
            with handles_lock:
                popped = handles.pop(int(ffi.cast("uintptr_t", ctx)), None)
        except Exception:
            pass
        del popped

    return _retrieve_key, _free_key, _release_ctx


def _get_key_retriever_callbacks():
    global _KEY_RETRIEVER_CALLBACKS
    if _KEY_RETRIEVER_CALLBACKS is None:
        with _KEY_RETRIEVER_CALLBACKS_LOCK:
            if _KEY_RETRIEVER_CALLBACKS is None:
                _KEY_RETRIEVER_CALLBACKS = _create_key_retriever_callbacks()
    return _KEY_RETRIEVER_CALLBACKS


class ChunkMetadataType:
    """
    Chunk metadata type flags.

    Use these flags to specify which metadata to retrieve.
    """

    ESTIMATED_MEMORY = LOON_CHUNK_METADATA_ESTIMATED_MEMORY
    """Estimated memory size per chunk."""

    NUM_OF_ROWS = LOON_CHUNK_METADATA_NUMOFROWS
    """Number of rows per chunk."""

    ALL = LOON_CHUNK_METADATA_ALL
    """All available metadata."""


class ChunkMetadata:
    """
    Metadata for chunks in a column group.

    Contains information about chunks such as estimated memory size
    or number of rows.

    Attributes:
        metadata_type: Type of metadata (from ChunkMetadataType)
        data: List of values for each chunk
        number_of_chunks: Total number of chunks
    """

    def __init__(
        self,
        metadata_type: int,
        data: List[int],
        number_of_chunks: int,
    ):
        self.metadata_type = metadata_type
        self.data = data
        self.number_of_chunks = number_of_chunks

    @property
    def is_estimated_memory(self) -> bool:
        """Check if this contains estimated memory data."""
        return (self.metadata_type & ChunkMetadataType.ESTIMATED_MEMORY) != 0

    @property
    def is_num_of_rows(self) -> bool:
        """Check if this contains number of rows data."""
        return (self.metadata_type & ChunkMetadataType.NUM_OF_ROWS) != 0

    def __repr__(self) -> str:
        type_strs = []
        if self.is_estimated_memory:
            type_strs.append("ESTIMATED_MEMORY")
        if self.is_num_of_rows:
            type_strs.append("NUM_OF_ROWS")
        type_str = "|".join(type_strs) if type_strs else "UNKNOWN"
        return f"ChunkMetadata(type={type_str}, chunks={self.number_of_chunks})"


class ChunkReader:
    """
    Reader for accessing specific chunks within a column group.

    ChunkReaders provide random access to chunks (contiguous groups of rows)
    within a single column group. This is useful for efficient random access
    patterns.

    Example:
        >>> reader = Reader(manifest, schema)
        >>> chunk_reader = reader.get_chunk_reader(column_group_id=0)
        >>> chunk = chunk_reader.get_chunk(5)  # Get 5th chunk
    """

    def __init__(self, handle):
        """
        Initialize ChunkReader (internal use).

        Args:
            handle: C handle to chunk reader
        """
        self._lib = get_library().lib
        self._ffi = get_ffi()
        self._handle = handle
        self._closed = False

    def get_number_of_chunks(self) -> int:
        """
        Get the total number of chunks.

        Returns:
            Total number of chunks in this column group

        Raises:
            ResourceError: If reader is closed
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("ChunkReader is closed")

        num_chunks = self._ffi.new("uint64_t*")
        result = self._lib.loon_get_number_of_chunks(self._handle, num_chunks)
        check_result(result)

        return num_chunks[0]

    def get_chunk_metadatas(
        self, metadata_type: int = ChunkMetadataType.ALL
    ) -> List[ChunkMetadata]:
        """
        Get metadata for all chunks.

        Args:
            metadata_type: Type of metadata to retrieve (from ChunkMetadataType).
                           Can combine flags with |, e.g.,
                           ChunkMetadataType.ESTIMATED_MEMORY | ChunkMetadataType.NUM_OF_ROWS

        Returns:
            List of ChunkMetadata objects

        Raises:
            ResourceError: If reader is closed
            FFIError: If operation fails

        Example:
            >>> # Get only row counts
            >>> metadatas = chunk_reader.get_chunk_metadatas(ChunkMetadataType.NUM_OF_ROWS)
            >>> for meta in metadatas:
            ...     print(f"Chunks: {meta.number_of_chunks}, data: {meta.data}")
        """
        if self._closed:
            raise ResourceError("ChunkReader is closed")

        c_metadatas = self._ffi.new("LoonChunkMetadatas*")
        result = self._lib.loon_get_chunk_metadatas(self._handle, metadata_type, c_metadatas)
        check_result(result)

        # Convert to Python objects
        metadatas = []
        for i in range(c_metadatas.metadatas_size):
            c_meta = c_metadatas.metadatas[i]

            # Extract data array
            data = []
            for j in range(c_meta.number_of_chunks):
                # The union has the same layout for both fields
                data.append(c_meta.data[j].estimated_memsz)

            metadatas.append(
                ChunkMetadata(
                    c_meta.metadata_type,
                    data,
                    c_meta.number_of_chunks,
                )
            )

        # Free C structure
        self._lib.loon_free_chunk_metadatas(c_metadatas)

        return metadatas

    def get_chunk(self, index: int) -> "pa.RecordBatch":
        """
        Retrieve a single chunk by index.

        Args:
            index: Zero-based chunk index

        Returns:
            RecordBatch containing the chunk data

        Raises:
            InvalidArgumentError: If index is negative
            ResourceError: If reader is closed
            FFIError: If read operation fails
        """
        if self._closed:
            raise ResourceError("ChunkReader is closed")

        if index < 0:
            raise InvalidArgumentError(f"Chunk index must be non-negative, got {index}")

        # Allocate Arrow C Data Interface structure using milvus-storage FFI
        c_array = self._ffi.new("struct ArrowArray*")
        c_schema = self._ffi.new("struct ArrowSchema*")
        result = self._lib.loon_get_chunk(self._handle, index, c_array, c_schema)
        check_result(result)

        # Import to PyArrow - need both array and schema pointers
        import pyarrow as pa  # type: ignore

        return pa.RecordBatch._import_from_c(
            int(self._ffi.cast("uintptr_t", c_array)),
            int(self._ffi.cast("uintptr_t", c_schema)),
        )

    def get_chunks(
        self, indices: Union[List[int], np.ndarray], parallelism: int = 1
    ) -> List["pa.RecordBatch"]:
        """
        Retrieve multiple chunks by their indices.

        Args:
            indices: List or array of chunk indices
            parallelism: Number of threads for parallel reading (default: 1)

        Returns:
            List of RecordBatches, one per requested chunk

        Raises:
            InvalidArgumentError: If indices are invalid
            ResourceError: If reader is closed
            FFIError: If read operation fails
        """
        if self._closed:
            raise ResourceError("ChunkReader is closed")

        # Convert to numpy array
        indices_array = np.asarray(indices, dtype=np.int64)
        if indices_array.ndim != 1:
            raise InvalidArgumentError("indices must be 1-dimensional")
        if indices_array.size == 0:
            return []
        indices_array = np.require(indices_array, requirements=["C", "A"])

        # Create C array - use numpy's ctypes interop
        indices_ptr = indices_array.ctypes.data

        arrays_ptr_holder = self._ffi.new("struct ArrowArray**")
        num_arrays = self._ffi.new("size_t*")
        c_out_schema = self._ffi.new("struct ArrowSchema*")

        result = self._lib.loon_get_chunks(
            self._handle,
            self._ffi.cast("int64_t*", indices_ptr),
            len(indices_array),
            parallelism,
            arrays_ptr_holder,
            num_arrays,
            c_out_schema,
        )
        check_result(result)

        # Import arrays to PyArrow using the schema returned by C++
        import pyarrow as pa  # type: ignore

        schema = pa.Schema._import_from_c(int(self._ffi.cast("uintptr_t", c_out_schema)))

        batches = []
        arrays_ptr = arrays_ptr_holder[0]
        for i in range(num_arrays[0]):
            # Get pointer to the i-th ArrowArray in the array
            array_ptr = self._ffi.cast(
                "struct ArrowArray*",
                int(self._ffi.cast("uintptr_t", arrays_ptr))
                + i * self._ffi.sizeof("struct ArrowArray"),
            )
            c_schema = self._ffi.new("struct ArrowSchema*")
            schema._export_to_c(int(self._ffi.cast("uintptr_t", c_schema)))
            batch = pa.RecordBatch._import_from_c(
                int(self._ffi.cast("uintptr_t", array_ptr)),
                int(self._ffi.cast("uintptr_t", c_schema)),
            )
            batches.append(batch)

        # Free C arrays
        self._lib.loon_free_chunk_arrays(arrays_ptr, num_arrays[0])

        return batches

    def get_chunk_indices(self, row_indices: Union[List[int], np.ndarray]) -> np.ndarray:
        """
        Map row indices to their corresponding chunk indices.

        Args:
            row_indices: Global row indices to map

        Returns:
            Array of chunk indices

        Raises:
            ResourceError: If reader is closed
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("ChunkReader is closed")

        # Convert to numpy array
        row_indices_array = np.asarray(row_indices, dtype=np.int64)
        if row_indices_array.ndim != 1:
            raise InvalidArgumentError("row_indices must be 1-dimensional")
        row_indices_array = np.require(row_indices_array, requirements=["C", "A"])
        row_indices_ptr = row_indices_array.ctypes.data

        chunk_indices_ptr = self._ffi.new("int64_t**")
        num_chunks = self._ffi.new("size_t*")

        result = self._lib.loon_get_chunk_indices(
            self._handle,
            self._ffi.cast("int64_t*", row_indices_ptr),
            len(row_indices_array),
            chunk_indices_ptr,
            num_chunks,
        )
        check_result(result)

        # Copy to numpy array
        chunk_indices = np.frombuffer(
            self._ffi.buffer(chunk_indices_ptr[0], num_chunks[0] * self._ffi.sizeof("int64_t")),
            dtype=np.int64,
        ).copy()

        # Free C array
        self._lib.loon_free_chunk_indices(chunk_indices_ptr[0])

        return chunk_indices

    def close(self) -> None:
        """Close the chunk reader and free resources."""
        if not self._closed and self._handle is not None:
            native_handle = self._handle
            self._handle = None
            self._closed = True
            self._lib.loon_chunk_reader_destroy(native_handle)

    def __del__(self):
        """Cleanup on destruction."""
        self.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def open_logical_reader(
    column_groups: "ColumnGroups",
    segment_base_path: str,
    collection_schema: bytes,
    field_ids: Sequence[int],
    properties: Optional[Dict[str, str]] = None,
) -> "pa.RecordBatchReader":
    """Open an ordered projection of one pinned V3 segment as a PyArrow stream.

    Supply the manifest's segment directory and filesystem properties, serialized
    CollectionSchema bytes and unique top-level IDs (parent IDs for structs).
    Inputs may be released after open. Use the returned reader as a context
    manager, including on cancellation. Imported batches outlive the reader.
    """
    ffi = get_ffi()
    native_open = get_library().lib.loon_logical_reader_open

    import pyarrow as pa

    if not isinstance(segment_base_path, str) or "\x00" in segment_base_path:
        raise InvalidArgumentError("Expected a segment directory without NUL bytes")
    if not isinstance(collection_schema, bytes):
        raise InvalidArgumentError("Expected serialized CollectionSchema bytes")
    ids = list(field_ids)
    if not ids or any(isinstance(i, bool) or not isinstance(i, int) for i in ids):
        raise InvalidArgumentError("Expected a nonempty sequence of integer field IDs")
    try:
        selection = ffi.new("int64_t[]", ids)
    except OverflowError as exc:
        raise InvalidArgumentError("Field IDs must fit nonnegative signed int64") from exc

    props = Properties(properties)
    stream = ffi.new("struct ArrowArrayStream*")
    try:
        result = native_open(
            column_groups._get_c_ptr(),
            props._get_c_properties(),
            segment_base_path.encode("utf-8"),
            collection_schema,
            len(collection_schema),
            selection,
            len(ids),
            stream,
        )
        check_result(result)
        return pa.RecordBatchReader._import_from_c(int(ffi.cast("uintptr_t", stream)))
    finally:
        # Arrow clears release when it moves the stream, even on some failures.
        if stream.release != ffi.NULL:
            stream.release(stream)


class Reader:
    """
    Reader for milvus-storage datasets.

    The Reader provides multiple access patterns:
    - Full table scan with optional filtering
    - Random access via row indices
    - Chunk-based access for specific column groups

    Example:
        >>> from milvus_storage import Reader
        >>> import pyarrow as pa
        >>>
        >>> # Create reader
        >>> reader = Reader(column_groups_json, schema)
        >>>
        >>> # Scan entire dataset
        >>> for batch in reader.scan():
        ...     process(batch)
        >>>
        >>> # Random access
        >>> indices = [10, 100, 1000]
        >>> batch = reader.take(indices)
    """

    def __init__(
        self,
        column_groups: "ColumnGroups",
        schema: "pa.Schema",
        columns: Optional[List[str]] = None,
        properties: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize a new Reader.

        Args:
            column_groups: ColumnGroups instance (from Writer.close or ColumnGroups.create)
            schema: PyArrow schema for the dataset
            columns: Optional list of column names to read (default: all)
            properties: Optional configuration properties

        Raises:
            InvalidArgumentError: If arguments are invalid
            FFIError: If reader creation fails
        """
        from .manifest import ColumnGroups

        # Load native library BEFORE importing pyarrow to avoid TLS conflicts
        self._lib = get_library().lib
        self._ffi = get_ffi()
        self._handle = None
        self._closed = False
        self._key_retriever_handle = None

        # Import pyarrow lazily
        import pyarrow as pa  # type: ignore

        if not isinstance(schema, pa.Schema):
            raise InvalidArgumentError(
                f"schema must be a pyarrow.Schema, got {type(schema).__name__}"
            )

        self._schema = schema
        self._columns = columns

        # Get C pointer from ColumnGroups or use raw pointer for backward compatibility
        if isinstance(column_groups, ColumnGroups):
            c_column_groups = column_groups._get_c_ptr()
        else:
            # Legacy: raw C pointer
            c_column_groups = column_groups

        # Create properties
        self._props = Properties(properties) if properties else Properties()

        # Export schema to C using milvus-storage FFI
        c_schema = self._ffi.new("struct ArrowSchema*")
        schema._export_to_c(int(self._ffi.cast("uintptr_t", c_schema)))

        # Prepare columns array
        columns_array, num_columns, _columns_ref = self._prepare_columns_cdata(columns)

        # Create reader
        handle = self._ffi.new("LoonReaderHandle*")
        result = self._lib.loon_reader_new(
            c_column_groups,
            c_schema,
            columns_array,
            num_columns,
            self._props._get_c_properties(),
            handle,
        )
        check_result(result)

        self._handle = handle[0]

    def _prepare_columns_cdata(self, columns: Optional[List[str]] = None):
        """Prepare columns C data for FFI calls.

        Returns:
            Tuple of (columns_array, num_columns, columns_cdata_ref) for passing to C functions.
            Caller must hold columns_cdata_ref in a local variable to prevent GC during FFI call.
        """
        if columns:
            columns_cdata = [self._ffi.new("char[]", c.encode("utf-8")) for c in columns]
            columns_array = self._ffi.new("char*[]", columns_cdata)
            return columns_array, len(columns), columns_cdata
        return self._ffi.NULL, 0, None

    def scan(self, predicate: Optional[str] = None) -> "pa.RecordBatchReader":
        """
        Perform a full table scan with optional filtering.

        Args:
            predicate: Optional filter expression (e.g., "id > 100")

        Returns:
            PyArrow RecordBatchReader for streaming data

        Raises:
            ResourceError: If reader is closed
            FFIError: If scan operation fails

        Example:
            >>> for batch in reader.scan(predicate="age > 18"):
            ...     print(f"Got {len(batch)} rows")
        """
        if self._closed or self._handle is None:
            raise ResourceError("Reader is closed")

        # Allocate Arrow C Data Interface structure using milvus-storage FFI
        c_stream = self._ffi.new("struct ArrowArrayStream*")

        predicate_bytes = predicate.encode("utf-8") if predicate else self._ffi.NULL

        try:
            result = self._lib.loon_get_record_batch_reader(self._handle, predicate_bytes, c_stream)
            check_result(result)

            # Import to PyArrow
            import pyarrow as pa  # type: ignore

            return pa.RecordBatchReader._import_from_c(int(self._ffi.cast("uintptr_t", c_stream)))
        finally:
            if c_stream.release != self._ffi.NULL:
                c_stream.release(c_stream)

    def take(
        self,
        indices: Union[List[int], np.ndarray],
        parallelism: int = 1,
        columns: Optional[List[str]] = None,
    ) -> List["pa.RecordBatch"]:
        """
        Extract specific rows by their global indices.

        Args:
            indices: Row indices to extract (must be unique and sorted)
            parallelism: Number of threads for parallel reading (default: 1)
            columns: Optional per-call column projection override. If provided,
                     overrides the default columns from the constructor.

        Returns:
            List of RecordBatches containing the requested rows

        Raises:
            InvalidArgumentError: If indices are invalid
            ResourceError: If reader is closed
            FFIError: If take operation fails

        Example:
            >>> batches = reader.take([0, 10, 100, 1000], parallelism=4)
            >>> for batch in batches:
            ...     print(batch.num_rows)
        """
        if self._closed or self._handle is None:
            raise ResourceError("Reader is closed")

        # Convert to numpy array first to handle both list and numpy array
        indices_array = np.asarray(indices, dtype=np.int64)

        if indices_array.ndim != 1:
            raise InvalidArgumentError("indices must be 1-dimensional")
        if indices_array.size == 0:
            raise InvalidArgumentError("indices cannot be empty")
        if len(indices_array) > 1 and not np.all(np.diff(indices_array) > 0):
            raise InvalidArgumentError("indices must be unique and sorted in ascending order")
        indices_array = np.require(indices_array, requirements=["C", "A"])

        # Create C array - use numpy's ctypes interop
        indices_ptr = indices_array.ctypes.data

        # Prepare per-call columns
        columns_array, num_columns, _columns_ref = self._prepare_columns_cdata(columns)

        # Allocate output pointers
        arrays_ptr_holder = self._ffi.new("struct ArrowArray**")
        num_arrays = self._ffi.new("size_t*")
        c_out_schema = self._ffi.new("struct ArrowSchema*")

        result = self._lib.loon_take(
            self._handle,
            self._ffi.cast("int64_t*", indices_ptr),
            len(indices_array),
            parallelism,
            columns_array,
            num_columns,
            arrays_ptr_holder,
            num_arrays,
            c_out_schema,
        )
        check_result(result)

        # Import arrays to PyArrow using the schema returned by C++
        import pyarrow as pa  # type: ignore

        schema = pa.Schema._import_from_c(int(self._ffi.cast("uintptr_t", c_out_schema)))

        batches = []
        arrays_ptr = arrays_ptr_holder[0]
        for i in range(num_arrays[0]):
            # Get pointer to the i-th ArrowArray in the array
            array_ptr = self._ffi.cast(
                "struct ArrowArray*",
                int(self._ffi.cast("uintptr_t", arrays_ptr))
                + i * self._ffi.sizeof("struct ArrowArray"),
            )
            c_schema = self._ffi.new("struct ArrowSchema*")
            schema._export_to_c(int(self._ffi.cast("uintptr_t", c_schema)))
            batch = pa.RecordBatch._import_from_c(
                int(self._ffi.cast("uintptr_t", array_ptr)),
                int(self._ffi.cast("uintptr_t", c_schema)),
            )
            batches.append(batch)

        # Free C arrays
        self._lib.loon_free_chunk_arrays(arrays_ptr, num_arrays[0])

        return batches

    def get_chunk_reader(
        self, column_group_id: int, columns: Optional[List[str]] = None
    ) -> ChunkReader:
        """
        Get a chunk reader for a specific column group.

        Args:
            column_group_id: ID of the column group
            columns: Optional per-call column projection override. If provided,
                     overrides the default columns from the constructor.

        Returns:
            ChunkReader for the specified column group

        Raises:
            InvalidArgumentError: If column_group_id is invalid
            ResourceError: If reader is closed
            FFIError: If operation fails
        """
        if self._closed or self._handle is None:
            raise ResourceError("Reader is closed")

        if column_group_id < 0:
            raise InvalidArgumentError(
                f"column_group_id must be non-negative, got {column_group_id}"
            )

        # Prepare per-call columns
        columns_array, num_columns, _columns_ref = self._prepare_columns_cdata(columns)

        chunk_handle = self._ffi.new("LoonChunkReaderHandle*")
        result = self._lib.loon_get_chunk_reader(
            self._handle, column_group_id, columns_array, num_columns, chunk_handle
        )
        check_result(result)

        return ChunkReader(chunk_handle[0])

    def set_key_retriever(self, key_retriever) -> None:
        """
        Set a thread-safe key retriever callback (setup-only; call before reads).

        Args:
            key_retriever: Thread-safe callable taking UTF-8 metadata (str) and
                returning raw AES key bytes (16, 24, or 32 bytes; str is UTF-8
                encoded), or None if unavailable. Finalizers on captured objects
                may run on arbitrary native threads and must not re-enter the
                handle being released.

        Raises:
            ResourceError: If reader is closed
            InvalidArgumentError: If key_retriever is not callable
        """
        if self._closed or self._handle is None:
            raise ResourceError("Reader is closed")

        if not callable(key_retriever):
            raise InvalidArgumentError("key_retriever must be callable")

        retrieve_cb, free_key_cb, release_ctx_cb = _get_key_retriever_callbacks()
        state = _KeyRetrieverState(key_retriever)
        handle = self._ffi.new_handle(state)
        handle_addr = int(self._ffi.cast("uintptr_t", handle))
        c_retriever = self._ffi.new(
            "LoonKeyRetriever*",
            {
                "ctx": handle,
                "retrieve": retrieve_cb,
                "free_key": free_key_cb,
                "release_ctx": release_ctx_cb,
            },
        )

        # Promote any previous registration to the global registry before
        # replacing it in native code so derived streams/chunk readers keep it
        # alive until native invokes _release_ctx. Keeping the active handle on
        # self (not in the global registry) avoids rooting Reader<->callback
        # cycles when callers omit close().
        prev_handle = self._key_retriever_handle
        prev_addr = None
        if prev_handle is not None:
            prev_addr = int(self._ffi.cast("uintptr_t", prev_handle))
            with _KEY_RETRIEVER_HANDLES_LOCK:
                _KEY_RETRIEVER_HANDLES[prev_addr] = prev_handle
            self._key_retriever_handle = None

        result = None
        try:
            result = self._lib.loon_reader_set_keyretriever(self._handle, c_retriever)
            if result.err_code == 0:
                self._key_retriever_handle = handle
                prev_handle = None
            check_result(result)
        except BaseException:
            if result is None:
                # Uncertain whether native code adopted handle; pin it rather
                # than risking a dangling native ctx pointer.
                with _KEY_RETRIEVER_HANDLES_LOCK:
                    _KEY_RETRIEVER_HANDLES[handle_addr] = handle
            elif result.err_code == 0 and self._key_retriever_handle is None:
                self._key_retriever_handle = handle
            elif result.err_code != 0 and prev_handle is not None:
                with _KEY_RETRIEVER_HANDLES_LOCK:
                    reclaimed = _KEY_RETRIEVER_HANDLES.pop(prev_addr, None)
                if reclaimed is not None:
                    self._key_retriever_handle = reclaimed
            raise

    def close(self) -> None:
        """Close the reader and free resources."""
        if not self._closed and self._handle is not None:
            native_handle = self._handle
            self._handle = None
            self._closed = True
            kr_handle = self._key_retriever_handle
            self._key_retriever_handle = None
            if kr_handle is not None:
                kr_addr = int(self._ffi.cast("uintptr_t", kr_handle))
                with _KEY_RETRIEVER_HANDLES_LOCK:
                    _KEY_RETRIEVER_HANDLES[kr_addr] = kr_handle
                del kr_handle
            self._lib.loon_reader_destroy(native_handle)

    def __del__(self):
        """Cleanup on destruction."""
        self.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    @property
    def is_closed(self) -> bool:
        """Check if reader is closed."""
        return self._closed

    @property
    def schema(self) -> "pa.Schema":
        """Get the schema."""
        return self._schema

    def __repr__(self) -> str:
        """String representation."""
        status = "closed" if self._closed else "open"
        return f"Reader(status={status})"
