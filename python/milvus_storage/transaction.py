"""
Transaction classes for milvus-storage.
"""

from typing import Dict, List, Optional

from ._ffi import (
    LOON_TRANSACTION_RESOLVE_FAIL,
    LOON_TRANSACTION_RESOLVE_OVERWRITE,
    check_result,
    get_ffi,
    get_library,
)
from .exceptions import InvalidArgumentError, ResourceError
from .manifest import ColumnGroup, ColumnGroups, Manifest, ManifestSummary
from .properties import Properties


class ResolveStrategy:
    """
    Transaction conflict resolution strategies.

    When committing a transaction, conflicts may occur if another transaction
    has modified the same data. These strategies determine how to resolve conflicts.
    """

    FAIL = LOON_TRANSACTION_RESOLVE_FAIL
    """Fail the transaction on conflict."""

    OVERWRITE = LOON_TRANSACTION_RESOLVE_OVERWRITE
    """Overwrite existing data on conflict."""


class Transaction:
    """
    Transaction for atomic dataset modifications.

    Transactions provide ACID-like guarantees for dataset modifications.
    Changes are only visible after commit.

    Example:
        >>> from milvus_storage import Transaction
        >>>
        >>> with Transaction("/path/to/dataset") as txn:
        ...     manifest = txn.get_manifest()
        ...     # ... modify data ...
        ...     txn.append_files(new_column_groups)
        ...     version = txn.commit()
        ...     print(f"Committed version: {version}")
    """

    def __init__(
        self,
        base_path: str,
        properties: Optional[Dict[str, str]] = None,
        read_version: int = -1,
        resolve_id: int = LOON_TRANSACTION_RESOLVE_FAIL,
        retry_limit: int = 1,
    ):
        """
        Begin a new transaction.

        Args:
            base_path: Base path for the dataset
            properties: Optional configuration properties
            read_version: Version to read (-1 for latest)
            resolve_id: Conflict resolution strategy (see ResolveStrategy)
            retry_limit: Maximum retries on commit conflicts (default: 1)

        Raises:
            InvalidArgumentError: If arguments are invalid
            FFIError: If transaction creation fails
        """
        self._lib = get_library().lib
        self._ffi = get_ffi()
        self._handle = None
        self._closed = False
        self._committed = False
        self._base_path = base_path

        # Create properties
        self._props = Properties(properties) if properties else Properties()

        # Begin transaction
        handle = self._ffi.new("LoonTransactionHandle*")
        result = self._lib.loon_transaction_open(
            base_path.encode("utf-8"),
            self._props._get_c_properties(),
            read_version,
            -1,
            resolve_id,
            retry_limit,
            handle,
        )
        check_result(result)

        self._handle = handle[0]

    def get_manifest(self) -> Manifest:
        """
        Get the current manifest for this transaction.

        Returns:
            Manifest containing column groups, delta logs, and stats

        Raises:
            ResourceError: If transaction is closed
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")

        manifest_ptr = self._ffi.new("LoonManifest**")
        result = self._lib.loon_transaction_get_manifest(self._handle, manifest_ptr)
        check_result(result)

        c_manifest = manifest_ptr[0]
        try:
            return Manifest._from_c(c_manifest, self._ffi)
        finally:
            self._lib.loon_manifest_destroy(c_manifest)

    def get_manifest_summary(self) -> ManifestSummary:
        """Read the snapshot byte totals without copying its file lists."""
        if self._closed:
            raise ResourceError("Transaction is closed")

        summary = self._ffi.new("LoonManifestSummary*")
        check_result(self._lib.loon_transaction_get_manifest_summary(self._handle, summary))
        return ManifestSummary._from_c(summary)

    def get_read_version(self) -> int:
        """
        Get the read version of this transaction.

        Returns:
            Version number that was read

        Raises:
            ResourceError: If transaction is closed
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")

        version = self._ffi.new("int64_t*")
        result = self._lib.loon_transaction_get_read_version(self._handle, version)
        check_result(result)

        return version[0]

    def drop_column(self, column_name: str) -> None:
        """
        Drop a single column from the manifest.

        Removes the column from its column group. If the column group becomes
        empty after removal, the entire column group is removed.
        Automatically drops all indexes on this column.
        Noop if the column doesn't exist.

        Args:
            column_name: Name of the column to drop

        Raises:
            ResourceError: If transaction is closed or committed
            InvalidArgumentError: If column_name is empty
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")
        if not column_name:
            raise InvalidArgumentError("column_name cannot be empty")

        result = self._lib.loon_transaction_drop_column(self._handle, column_name.encode("utf-8"))
        check_result(result)

    def drop_voe_field(self, field_id: int) -> None:
        """Revoke VOE coverage for a field without dropping the column."""
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")

        result = self._lib.loon_transaction_drop_voe_field(self._handle, field_id)
        check_result(result)

    def add_column_group(self, column_group: ColumnGroup) -> None:
        """
        Add a new column group to the transaction.

        Args:
            column_group: ColumnGroup to add

        Raises:
            ResourceError: If transaction is closed or committed
            InvalidArgumentError: If column_group is invalid
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")

        # Reuse the canonical Python-to-C conversion so this path stays in sync
        # with changes to LoonColumnGroupFile's properties-based ABI.
        with ColumnGroups.from_list([column_group]) as column_groups:
            result = self._lib.loon_transaction_add_column_group(
                self._handle, column_groups._get_c_ptr().column_group_array
            )
            check_result(result)

    def append_files(self, column_groups: ColumnGroups) -> None:
        """
        Append files to existing column groups.
        Call drop_voe_field for each affected field with VOE coverage before committing.

        Args:
            column_groups: ColumnGroups instance (from Writer.close or
                           ColumnGroups.create for external files)

        Raises:
            ResourceError: If transaction is closed or committed
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")

        # Get C pointer from ColumnGroups or use raw pointer for backward compatibility
        if isinstance(column_groups, ColumnGroups):
            c_column_groups = column_groups._get_c_ptr()
        else:
            # Legacy: raw C pointer
            c_column_groups = column_groups

        result = self._lib.loon_transaction_append_files(self._handle, c_column_groups)
        check_result(result)

    def add_delta_log(
        self,
        path: str,
        num_entries: int,
        file_size: int,
        memory_size: int,
        properties: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Add a delta log to the transaction.

        Args:
            path: Relative path to the delta log file
            num_entries: Number of entries in the delta log
            file_size: File size in bytes, or 0 if unknown
            memory_size: Uncompressed size in bytes, or 0 if unknown
            properties: Optional metadata

        Raises:
            ResourceError: If transaction is closed or committed
            InvalidArgumentError: If arguments are invalid
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")

        if num_entries < 0:
            raise InvalidArgumentError(f"num_entries must be non-negative, got {num_entries}")
        if file_size < 0:
            raise InvalidArgumentError(f"file_size must be non-negative, got {file_size}")
        if memory_size < 0:
            raise InvalidArgumentError(f"memory_size must be non-negative, got {memory_size}")
        delta_properties = Properties(properties) if properties else None
        result = self._lib.loon_transaction_add_delta_log(
            self._handle,
            path.encode("utf-8"),
            num_entries,
            file_size,
            memory_size,
            delta_properties._get_c_properties() if delta_properties else self._ffi.NULL,
        )
        check_result(result)

    def update_stat(
        self,
        key: str,
        files: List[str],
        file_size: int,
        memory_size: int,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Add or replace one stat entry, preserving other keys.

        Args:
            key: Stat key (e.g., "pk.delete", "bloomfilter", "bm25")
            files: List of file paths for this stat
            file_size: Total file size in bytes for this key, or 0 if unknown
            memory_size: Total uncompressed size in bytes for this key, or 0 if unknown
            metadata: Optional dict of string key-value metadata pairs

        Raises:
            ResourceError: If transaction is closed or committed
            InvalidArgumentError: If arguments are invalid
            FFIError: If operation fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")

        if not key:
            raise InvalidArgumentError("key cannot be empty")
        if file_size < 0:
            raise InvalidArgumentError(f"file_size must be non-negative, got {file_size}")
        if memory_size < 0:
            raise InvalidArgumentError(f"memory_size must be non-negative, got {memory_size}")

        # Build C array for files
        files_c = [self._ffi.new("char[]", f.encode("utf-8")) for f in files]
        files_array = self._ffi.new("char*[]", files_c) if files else self._ffi.NULL

        # Build C arrays for metadata
        if metadata:
            meta_keys_c = [self._ffi.new("char[]", k.encode("utf-8")) for k in metadata.keys()]
            meta_vals_c = [self._ffi.new("char[]", v.encode("utf-8")) for v in metadata.values()]
            meta_keys_array = self._ffi.new("char*[]", meta_keys_c)
            meta_vals_array = self._ffi.new("char*[]", meta_vals_c)
            meta_len = len(metadata)
        else:
            meta_keys_array = self._ffi.NULL
            meta_vals_array = self._ffi.NULL
            meta_len = 0

        result = self._lib.loon_transaction_update_stat(
            self._handle,
            key.encode("utf-8"),
            files_array,
            len(files),
            file_size,
            memory_size,
            meta_keys_array,
            meta_vals_array,
            meta_len,
        )
        check_result(result)

    def commit(self) -> int:
        """
        Commit the transaction.

        Returns:
            Committed version number

        Raises:
            ResourceError: If transaction is closed or already committed
            FFIError: If commit fails
        """
        if self._closed:
            raise ResourceError("Transaction is closed")
        if self._committed:
            raise ResourceError("Transaction is already committed")

        version = self._ffi.new("int64_t*")
        result = self._lib.loon_transaction_commit(self._handle, version, self._ffi.NULL)
        check_result(result)

        self._committed = True
        return version[0]

    def close(self) -> None:
        """Close the transaction and free resources."""
        if not self._closed and self._handle is not None:
            self._lib.loon_transaction_destroy(self._handle)
            self._handle = None
            self._closed = True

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
        """Check if transaction is closed."""
        return self._closed

    @property
    def is_committed(self) -> bool:
        """Check if transaction is committed."""
        return self._committed

    def __repr__(self) -> str:
        """String representation."""
        if self._committed:
            status = "committed"
        elif self._closed:
            status = "closed"
        else:
            status = "open"
        return f"Transaction(path={self._base_path!r}, status={status})"
