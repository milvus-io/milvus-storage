"""
Manifest and column group structures for milvus-storage.
"""

from dataclasses import dataclass
from enum import IntFlag
from typing import Dict, List, NamedTuple, Optional

from ._ffi import column_groups_debug_string, get_ffi, get_library


class ColumnGroupFile:
    """
    Represents a file within a column group.

    Attributes:
        path: File path
        start_index: Start row index (inclusive)
        end_index: End row index (exclusive)
        metadata: Optional metadata bytes
        properties: Additional file properties
    """

    def __init__(
        self,
        path: str,
        start_index: int,
        end_index: int,
        metadata: Optional[bytes] = None,
        properties: Optional[Dict[str, str]] = None,
    ):
        self.path = path
        self.start_index = start_index
        self.end_index = end_index
        self.properties = dict(properties) if properties else {}
        if metadata is not None:
            self.metadata = metadata
            self.properties["metadata"] = (
                metadata.decode("utf-8") if isinstance(metadata, bytes) else metadata
            )
        else:
            metadata_value = self.properties.get("metadata")
            self.metadata = metadata_value.encode("utf-8") if metadata_value is not None else None

    def __repr__(self) -> str:
        return (
            f"ColumnGroupFile(path={self.path!r}, "
            f"start_index={self.start_index}, end_index={self.end_index})"
        )


@dataclass
class FooterBundleInfo:
    path: str
    file_size: int
    min_path: str
    max_path: str
    format_version: str = ""
    encoding: str = ""


def _read_footer_bundles(ffi, cg):
    if cg.footer_bundles == ffi.NULL:
        return []
    bundles = []
    for i in range(cg.num_of_footer_bundles):
        b = cg.footer_bundles[i]
        bundles.append(
            FooterBundleInfo(
                ffi.string(b.path).decode() if b.path != ffi.NULL else "",
                b.file_size,
                ffi.string(b.min_path).decode() if b.min_path != ffi.NULL else "",
                ffi.string(b.max_path).decode() if b.max_path != ffi.NULL else "",
                ffi.string(b.format_version).decode() if b.format_version != ffi.NULL else "",
                ffi.string(b.encoding).decode() if b.encoding != ffi.NULL else "",
            )
        )
    return bundles


class ColumnGroup:
    """
    Represents a column group in the manifest.

    A column group contains a subset of columns stored together.

    Attributes:
        columns: List of column names
        format: Storage format (e.g., "parquet", "vortex")
        files: List of files in this column group
    """

    def __init__(
        self,
        columns: List[str],
        format: str,
        files: Optional[List[ColumnGroupFile]] = None,
        footer_bundles: Optional[List[FooterBundleInfo]] = None,
    ):
        self.columns = columns
        self.format = format
        self.files = files or []
        self.footer_bundles = footer_bundles or []

    def __repr__(self) -> str:
        return (
            f"ColumnGroup(columns={self.columns}, "
            f"format={self.format!r}, num_files={len(self.files)})"
        )


class ColumnGroups:
    """
    Wrapper around LoonColumnGroups C pointer.

    This class manages the lifecycle of the underlying C structure and provides
    Pythonic access to column groups data.

    Memory management:
        - When created from C FFI (e.g., Writer.close()), the C library owns the memory
          and loon_column_groups_destroy() must be called to free it.
        - When created from Python (e.g., from_list()), cffi manages the memory
          and no explicit destroy is needed.

    Example:
        >>> # Created by Writer.close() - C owns memory
        >>> with Writer(path, schema, properties=props) as writer:
        ...     writer.write(batch)
        ...     column_groups = writer.close()
        ...
        >>> # Created from Python list - Python/cffi owns memory
        >>> cg = ColumnGroups.from_list([
        ...     ColumnGroup(columns=["id", "vector"], format="parquet", files=[...])
        ... ])
        ...
        >>> # Use with Reader
        >>> with Reader(column_groups, schema, properties=props) as reader:
        ...     for batch in reader.scan():
        ...         print(batch)
    """

    def __init__(self, c_ptr, owned_by_c: bool = True):
        """
        Initialize from a C pointer.

        Args:
            c_ptr: LoonColumnGroups* pointer from C API
            owned_by_c: If True, memory is owned by C and must be freed with
                        loon_column_groups_destroy(). If False, memory is managed
                        by Python/cffi.
        """
        self._ffi = get_ffi()
        self._lib = get_library().lib
        self._ptr = c_ptr
        self._destroyed = False
        self._owned_by_c = owned_by_c
        # Keep references to Python-allocated buffers to prevent GC
        self._python_buffers = []

    @classmethod
    def from_list(cls, column_groups: List[ColumnGroup]) -> "ColumnGroups":
        """
        Create a ColumnGroups from a list of Python ColumnGroup objects.

        The memory is managed by Python/cffi, not by the C library.

        Args:
            column_groups: List of ColumnGroup objects

        Returns:
            ColumnGroups instance with Python-managed memory

        Example:
            >>> cg = ColumnGroups.from_list([
            ...     ColumnGroup(
            ...         columns=["id", "vector"],
            ...         format="parquet",
            ...         files=[
            ...             ColumnGroupFile("/data/file1.parquet", 0, 1000),
            ...             ColumnGroupFile("/data/file2.parquet", 1000, 2000),
            ...         ]
            ...     )
            ... ])
        """
        ffi = get_ffi()

        # Keep all allocated buffers alive
        buffers = []

        # Allocate main structure
        c_cgs = ffi.new("LoonColumnGroups*")
        buffers.append(c_cgs)

        num_cgs = len(column_groups)
        c_cgs.num_of_column_groups = num_cgs

        if num_cgs == 0:
            c_cgs.column_group_array = ffi.NULL
        else:
            # Allocate column group array
            cg_array = ffi.new("LoonColumnGroup[]", num_cgs)
            buffers.append(cg_array)
            c_cgs.column_group_array = cg_array

            for i, cg in enumerate(column_groups):
                c_cg = cg_array[i]

                # Columns
                num_cols = len(cg.columns)
                c_cg.num_of_columns = num_cols
                if num_cols > 0:
                    columns_ptrs = ffi.new("char*[]", num_cols)
                    buffers.append(columns_ptrs)
                    for j, col in enumerate(cg.columns):
                        col_buf = ffi.new("char[]", col.encode("utf-8"))
                        buffers.append(col_buf)
                        columns_ptrs[j] = col_buf
                    c_cg.columns = ffi.cast("const char**", columns_ptrs)
                else:
                    c_cg.columns = ffi.NULL

                # Format
                format_buf = ffi.new("char[]", cg.format.encode("utf-8"))
                buffers.append(format_buf)
                c_cg.format = format_buf

                if cg.footer_bundles:
                    bundles = ffi.new("LoonFooterBundleInfo[]", len(cg.footer_bundles))
                    buffers.append(bundles)
                    c_cg.footer_bundles = bundles
                    c_cg.num_of_footer_bundles = len(cg.footer_bundles)
                    for bundle, src in zip(bundles, cg.footer_bundles):
                        bundle.file_size = src.file_size
                        for field in ("path", "min_path", "max_path", "format_version", "encoding"):
                            buf = ffi.new("char[]", getattr(src, field).encode())
                            buffers.append(buf)
                            setattr(bundle, field, buf)

                # Files
                num_files = len(cg.files)
                c_cg.num_of_files = num_files
                if num_files > 0:
                    files_array = ffi.new("LoonColumnGroupFile[]", num_files)
                    buffers.append(files_array)
                    c_cg.files = files_array

                    for k, f in enumerate(cg.files):
                        c_file = files_array[k]

                        # Path
                        path_buf = ffi.new("char[]", f.path.encode("utf-8"))
                        buffers.append(path_buf)
                        c_file.path = path_buf

                        c_file.start_index = f.start_index
                        c_file.end_index = f.end_index

                        props = dict(f.properties)
                        if f.metadata is not None:
                            meta = f.metadata
                            if isinstance(meta, bytes):
                                meta = meta.decode("utf-8")
                            props["metadata"] = meta
                        else:
                            props.pop("metadata", None)

                        if props:
                            keys = list(props.keys())
                            values = list(props.values())
                            key_bufs = [ffi.new("char[]", k.encode("utf-8")) for k in keys]
                            val_bufs = [ffi.new("char[]", v.encode("utf-8")) for v in values]
                            buffers.extend(key_bufs)
                            buffers.extend(val_bufs)
                            keys_arr = ffi.new("const char*[]", key_bufs)
                            vals_arr = ffi.new("const char*[]", val_bufs)
                            buffers.append(keys_arr)
                            buffers.append(vals_arr)
                            c_file.property_keys = keys_arr
                            c_file.property_values = vals_arr
                            c_file.num_properties = len(props)
                        else:
                            c_file.property_keys = ffi.NULL
                            c_file.property_values = ffi.NULL
                            c_file.num_properties = 0
                else:
                    c_cg.files = ffi.NULL

        # Create instance with owned_by_c=False
        instance = cls(c_cgs, owned_by_c=False)
        instance._python_buffers = buffers
        return instance

    def to_list(self) -> List[ColumnGroup]:
        """
        Convert to a list of Python ColumnGroup objects.

        Returns:
            List of ColumnGroup objects

        Raises:
            ResourceError: If already destroyed
        """
        from .exceptions import ResourceError

        if self._destroyed:
            raise ResourceError("ColumnGroups has been destroyed")

        result = []
        for i in range(self._ptr.num_of_column_groups):
            cg = self._ptr.column_group_array[i]

            # Parse columns
            columns = []
            for j in range(cg.num_of_columns):
                col_name = self._ffi.string(cg.columns[j]).decode("utf-8")
                columns.append(col_name)

            # Parse format
            format_str = self._ffi.string(cg.format).decode("utf-8") if cg.format else ""

            # Parse files
            files = []
            for k in range(cg.num_of_files):
                f = cg.files[k]
                path = self._ffi.string(f.path).decode("utf-8") if f.path else ""

                properties = {}
                for pi in range(f.num_properties):
                    key = self._ffi.string(f.property_keys[pi]).decode("utf-8")
                    value = self._ffi.string(f.property_values[pi]).decode("utf-8")
                    properties[key] = value

                files.append(
                    ColumnGroupFile(path, f.start_index, f.end_index, properties=properties)
                )

            result.append(
                ColumnGroup(columns, format_str, files, _read_footer_bundles(self._ffi, cg))
            )

        return result

    def debug_string(self) -> str:
        """
        Get a debug string representation.

        Returns:
            Debug string with detailed information about the column groups
        """
        if self._destroyed:
            return "ColumnGroups(destroyed)"
        return column_groups_debug_string(self._ptr)

    def destroy(self) -> None:
        """
        Manually destroy the underlying C structure.

        After calling this method, the ColumnGroups object cannot be used.

        Note:
            - If memory is owned by C (from Writer.close() etc.), this calls
              loon_column_groups_destroy() to free the memory.
            - If memory is owned by Python (from from_list()), this just clears
              the references and lets Python/cffi handle cleanup.
        """
        if not self._destroyed and self._ptr is not None:
            if self._owned_by_c:
                self._lib.loon_column_groups_destroy(self._ptr)
            # Clear Python buffer references to allow GC
            self._python_buffers = []
            self._ptr = None
            self._destroyed = True

    def _get_c_ptr(self):
        """
        Get the underlying C pointer.

        For internal use by Reader, Writer, Transaction.

        Returns:
            LoonColumnGroups* pointer

        Raises:
            ResourceError: If already destroyed
        """
        from .exceptions import ResourceError

        if self._destroyed:
            raise ResourceError("ColumnGroups has been destroyed")
        return self._ptr

    @property
    def is_destroyed(self) -> bool:
        """Check if the ColumnGroups has been destroyed."""
        return self._destroyed

    def __len__(self) -> int:
        """Return the number of column groups."""
        if self._destroyed:
            return 0
        return self._ptr.num_of_column_groups

    def __iter__(self):
        """Iterate over column groups as Python objects."""
        return iter(self.to_list())

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - destroy the column groups."""
        self.destroy()

    def __del__(self):
        """Destructor - clean up C resources."""
        try:
            self.destroy()
        except Exception:
            pass

    def __repr__(self) -> str:
        if self._destroyed:
            return "ColumnGroups(destroyed)"
        return f"ColumnGroups(num_of_column_groups={len(self)})"


class DeltaLog:
    """
    Represents a delta log entry.

    Attributes:
        path: Path to the delta log file
        num_entries: Number of entries in the log
        file_size: File size in bytes, or 0 if unknown
        memory_size: Uncompressed size in bytes, or 0 if unknown
        properties: Optional metadata
    """

    def __init__(
        self,
        path: str,
        num_entries: int,
        file_size: int,
        memory_size: int,
        properties: Optional[Dict[str, str]] = None,
    ):
        self.path = path
        self.num_entries = num_entries
        self.file_size = file_size
        self.memory_size = memory_size
        self.properties = properties or {}

    def __repr__(self) -> str:
        return (
            f"DeltaLog(path={self.path!r}, num_entries={self.num_entries}, "
            f"file_size={self.file_size}, memory_size={self.memory_size}, "
            f"properties={self.properties!r})"
        )


class StatEntry:
    """
    Represents a stat entry.

    Attributes:
        key: Stat key (e.g., "pk.delete", "bloomfilter", "bm25")
        files: List of file paths for this stat
        file_size: Total file size in bytes for this key, or 0 if unknown
        memory_size: Total uncompressed size in bytes for this key, or 0 if unknown
        metadata: Dict of key-value metadata pairs
    """

    def __init__(
        self,
        key: str,
        files: List[str],
        file_size: int,
        memory_size: int,
        metadata: Optional[Dict[str, str]] = None,
    ):
        self.key = key
        self.files = files
        self.file_size = file_size
        self.memory_size = memory_size
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return (
            f"StatEntry(key={self.key!r}, "
            f"num_files={len(self.files)}, "
            f"file_size={self.file_size}, memory_size={self.memory_size}, "
            f"num_metadata={len(self.metadata)})"
        )


class ManifestFileType(IntFlag):
    """File types represented in the manifest's missing size masks."""

    COLUMN_GROUP = 1 << 0
    DELTA_LOG = 1 << 1
    STATS = 1 << 2
    INDEX = 1 << 3
    LOB = 1 << 4
    VOE = 1 << 5


class ManifestSummary(NamedTuple):
    """Known byte totals. A set mask bit identifies a type with an incomplete total."""

    file_size: int = 0
    memory_size: int = 0
    file_size_missing_mask: ManifestFileType = ManifestFileType(0)
    memory_size_missing_mask: ManifestFileType = ManifestFileType(0)

    @classmethod
    def _from_c(cls, summary) -> "ManifestSummary":
        return cls(
            summary.file_size,
            summary.memory_size,
            ManifestFileType(summary.file_size_missing_mask),
            ManifestFileType(summary.memory_size_missing_mask),
        )


class Manifest:
    """
    Dataset manifest containing column groups, delta logs, and stats.

    The manifest describes the structure and location of all data in the dataset.

    Attributes:
        column_groups: List of column groups
        delta_logs: List of delta logs
        stats: List of stat entries
        summary: Known byte totals for the entire snapshot
    """

    def __init__(
        self,
        column_groups: Optional[List[ColumnGroup]] = None,
        delta_logs: Optional[List[DeltaLog]] = None,
        stats: Optional[List[StatEntry]] = None,
        summary: ManifestSummary = ManifestSummary(),
    ):
        self.column_groups = column_groups or []
        self.delta_logs = delta_logs or []
        self.stats = stats or []
        self.summary = summary

    @classmethod
    def _from_c(cls, c_manifest, ffi) -> "Manifest":
        """Create Manifest from C structure."""
        # Parse column groups
        column_groups = []
        cg_array = c_manifest.column_groups
        for i in range(cg_array.num_of_column_groups):
            cg = cg_array.column_group_array[i]

            # Parse columns
            columns = []
            for j in range(cg.num_of_columns):
                col_name = ffi.string(cg.columns[j]).decode("utf-8")
                columns.append(col_name)

            # Parse format
            format_str = ffi.string(cg.format).decode("utf-8") if cg.format else ""

            # Parse files
            files = []
            for k in range(cg.num_of_files):
                f = cg.files[k]
                path = ffi.string(f.path).decode("utf-8") if f.path else ""

                properties = {}
                for pi in range(f.num_properties):
                    key = ffi.string(f.property_keys[pi]).decode("utf-8")
                    value = ffi.string(f.property_values[pi]).decode("utf-8")
                    properties[key] = value

                files.append(
                    ColumnGroupFile(path, f.start_index, f.end_index, properties=properties)
                )

            column_groups.append(
                ColumnGroup(columns, format_str, files, _read_footer_bundles(ffi, cg))
            )

        # Parse delta logs
        delta_logs = []
        dl = c_manifest.delta_logs
        for i in range(dl.num_delta_logs):
            path = ffi.string(dl.delta_log_paths[i]).decode("utf-8")
            num_entries = dl.delta_log_num_entries[i]
            properties = {}
            if dl.properties:
                raw_properties = dl.properties[i]
                for j in range(raw_properties.count):
                    entry = raw_properties.properties[j]
                    key = ffi.string(entry.key).decode("utf-8")
                    value = ffi.string(entry.value).decode("utf-8")
                    properties[key] = value
            delta_logs.append(
                DeltaLog(
                    path,
                    num_entries,
                    dl.file_sizes[i],
                    dl.memory_sizes[i],
                    properties,
                )
            )

        # Parse stats
        stats = []
        st = c_manifest.stats
        for i in range(st.num_stats):
            key = ffi.string(st.stat_keys[i]).decode("utf-8")
            files = []
            for j in range(st.stat_file_counts[i]):
                file_path = ffi.string(st.stat_files[i][j]).decode("utf-8")
                files.append(file_path)
            metadata = {}
            if st.stat_metadata_counts and st.stat_metadata_keys and st.stat_metadata_keys[i]:
                for j in range(st.stat_metadata_counts[i]):
                    mk = ffi.string(st.stat_metadata_keys[i][j]).decode("utf-8")
                    mv = ffi.string(st.stat_metadata_values[i][j]).decode("utf-8")
                    metadata[mk] = mv
            stats.append(StatEntry(key, files, st.file_sizes[i], st.memory_sizes[i], metadata))

        return cls(column_groups, delta_logs, stats, ManifestSummary._from_c(c_manifest.summary))

    def __repr__(self) -> str:
        return (
            f"Manifest(column_groups={len(self.column_groups)}, "
            f"delta_logs={len(self.delta_logs)}, stats={len(self.stats)})"
        )


def destroy_column_groups(column_groups) -> None:
    """
    Destroy a column groups structure and free memory.

    .. deprecated::
        Use ColumnGroups.destroy() or context manager instead.

    Args:
        column_groups: ColumnGroups instance or LoonColumnGroups pointer
    """
    if isinstance(column_groups, ColumnGroups):
        column_groups.destroy()
    else:
        # Legacy: raw C pointer
        lib = get_library().lib
        lib.loon_column_groups_destroy(column_groups)
