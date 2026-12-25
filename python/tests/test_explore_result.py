"""Explore ABI layout, ownership and native round trips."""

from unittest.mock import Mock

import pytest

from milvus_storage import _ffi, exttable


def test_snapshot_presence_and_precision():
    out = _ffi.get_ffi().new("LoonExploreResult*")
    assert not out.has_snapshot_id
    out.has_snapshot_id = True
    for version in (0, 2**53 + 1, 2**63 - 1):
        out.snapshot_id = version
        assert out.has_snapshot_id and out.snapshot_id == version


@pytest.mark.parametrize("raw", [b"plan.avro", b"\xff"])
def test_explore_copies_and_frees_path(monkeypatch, raw):
    ffi = _ffi.get_ffi()
    path = ffi.new("char[]", raw)
    free = Mock()

    def explore(columns, count, fmt, base, directory, props, out):
        out.num_of_files = 2
        out.column_groups_file_path = path
        return ffi.new("LoonFFIResult*")[0]

    lib = Mock(loon_exttable_explore=explore, loon_free_cstr=free)
    monkeypatch.setattr(exttable, "get_library", lambda: Mock(lib=lib))
    args = (["id"], "deltalake", "base", "source")
    if raw == b"\xff":
        with pytest.raises(UnicodeDecodeError):
            exttable.ExternalTable.explore(*args)
    else:
        assert exttable.ExternalTable.explore(*args) == (2, "plan.avro")
    free.assert_called_once_with(path)


def test_header_matches_cffi(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    import pyarrow

    include = Path(__file__).resolve().parents[2] / "cpp" / "include"
    if not include.is_dir() or not shutil.which("cc"):
        pytest.skip("requires source checkout and C compiler")
    source = tmp_path / "layout.c"
    probe = tmp_path / "layout"
    source.write_text(
        r"""
#include <stdio.h>
#include "milvus-storage/ffi_exttable_c.h"
#define FIELD(name) printf(" %zu %zu", offsetof(LoonExploreResult, name), sizeof(out.name))
int main(void) {
    LoonExploreResult out = {0};
    printf("%zu", sizeof(out));
    FIELD(num_of_files);
    FIELD(column_groups_file_path);
    FIELD(snapshot_id);
    FIELD(has_snapshot_id);
    return 0;
}
"""
    )
    subprocess.run(
        ["cc", "-I", include, "-I", pyarrow.get_include(), source, "-o", probe], check=True
    )
    ffi = _ffi.get_ffi()
    fields = ffi.typeof("LoonExploreResult").fields
    assert [name for name, _ in fields] == [
        "num_of_files",
        "column_groups_file_path",
        "snapshot_id",
        "has_snapshot_id",
    ]
    layout = [ffi.sizeof("LoonExploreResult")]
    for name, field in fields:
        layout.extend((ffi.offsetof("LoonExploreResult", name), ffi.sizeof(field.type)))
    assert list(map(int, subprocess.check_output([probe]).split())) == layout


def test_local_explore_round_trip(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    source.mkdir()
    with (source / "file.parquet").open("wb") as output:
        pq.write_table(pa.table({"id": [1, 2]}), output)
    props = {"fs.storage_type": "local", "fs.root_path": str(tmp_path)}
    count, path = exttable.ExternalTable.explore(["id"], "parquet", "plan", "source/", props)
    assert count == 1
    assert (tmp_path / path).is_file()
    manifest = exttable.ExternalTable.read_manifest(path, props)
    assert len(manifest.column_groups[0].files) == count
