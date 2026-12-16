"""
Data type tests.

Verify write/read roundtrip for various Arrow data types.
"""

import math
import random
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from milvus_storage import Reader, Writer


class TestDataTypes:
    """Test data type roundtrips."""

    def _roundtrip(self, path, schema, batch, props):
        """Write a batch and read it back."""
        writer = Writer(path, schema, props)
        writer.write(batch)
        column_groups = writer.close()

        reader = Reader(column_groups, schema, properties=props)
        result = list(reader.scan())
        total_rows = sum(b.num_rows for b in result)
        return result, total_rows

    @pytest.mark.e2e_smoke
    def test_scalar_boundaries_preserve_each_field(self, temp_case_path, default_properties):
        schema = pa.schema(
            [
                pa.field("signed", pa.int32()),
                pa.field("unsigned", pa.uint64()),
                pa.field("float32", pa.float32()),
                pa.field("float64", pa.float64()),
                pa.field("flag", pa.bool_()),
                pa.field("text", pa.string()),
                pa.field("binary", pa.binary()),
            ]
        )
        values = {
            "signed": [-(2**31), -1, 0, 2**31 - 1],
            "unsigned": [0, 2**32, 2**63, 2**64 - 1],
            "float32": [-0.0, float("inf"), float("-inf"), float("nan")],
            "float64": [1.5, -0.0, float("inf"), float("nan")],
            "flag": [True, False, None, True],
            "text": ["中文", "", None, "🎉"],
            "binary": [b"\x00\xff", b"", None, b"abc"],
        }
        batch = pa.RecordBatch.from_pydict(values, schema=schema)
        with Writer(temp_case_path, schema, default_properties) as writer:
            writer.write(batch)
            groups = writer.close()
        with groups, Reader(groups, schema, properties=default_properties) as reader:
            actual = pa.Table.from_batches(list(reader.scan())).to_pydict()

        for name in ("signed", "unsigned", "flag", "text", "binary"):
            assert actual[name] == values[name]
        for name in ("float32", "float64"):
            assert actual[name][:3] == values[name][:3]
            assert math.isnan(actual[name][3])
        assert math.copysign(1.0, actual["float32"][0]) == -1.0
        assert math.copysign(1.0, actual["float64"][1]) == -1.0

    def test_integer_types(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """All integer types (signed and unsigned)."""
        schema = pa.schema(
            [
                pa.field("i8", pa.int8()),
                pa.field("i16", pa.int16()),
                pa.field("i32", pa.int32()),
                pa.field("i64", pa.int64()),
                pa.field("u8", pa.uint8()),
                pa.field("u16", pa.uint16()),
                pa.field("u32", pa.uint32()),
                pa.field("u64", pa.uint64()),
            ]
        )
        batch = pa.RecordBatch.from_pydict(
            {
                "i8": pa.array([-128, 0, 127], type=pa.int8()),
                "i16": pa.array([-32768, 0, 32767], type=pa.int16()),
                "i32": pa.array([-2147483648, 0, 2147483647], type=pa.int32()),
                "i64": pa.array([-(2**63), 0, 2**63 - 1], type=pa.int64()),
                "u8": pa.array([0, 128, 255], type=pa.uint8()),
                "u16": pa.array([0, 32768, 65535], type=pa.uint16()),
                "u32": pa.array([0, 2147483648, 4294967295], type=pa.uint32()),
                "u64": pa.array([0, 2**32, 2**64 - 1], type=pa.uint64()),
            },
            schema=schema,
        )

        result, total = self._roundtrip(
            temp_case_path, schema, batch, default_properties
        )
        assert total == 3

    def test_float_types(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """Float32 and Float64 types."""
        schema = pa.schema(
            [
                pa.field("f32", pa.float32()),
                pa.field("f64", pa.float64()),
            ]
        )
        batch = pa.RecordBatch.from_pydict(
            {
                "f32": pa.array(
                    [0.0, 1.5, -1.5, float("inf"), float("-inf")], type=pa.float32()
                ),
                "f64": pa.array(
                    [0.0, 1.5, -1.5, float("inf"), float("-inf")], type=pa.float64()
                ),
            },
            schema=schema,
        )

        result, total = self._roundtrip(
            temp_case_path, schema, batch, default_properties
        )
        assert total == 5

    def test_boolean_type(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """Boolean type."""
        schema = pa.schema([pa.field("flag", pa.bool_())])
        batch = pa.RecordBatch.from_pydict(
            {
                "flag": [True, False, True, True, False],
            },
            schema=schema,
        )

        result, total = self._roundtrip(
            temp_case_path, schema, batch, default_properties
        )
        assert total == 5

        flags = []
        for b in result:
            flags.extend(b.column("flag").to_pylist())
        assert flags == [True, False, True, True, False]

    def test_string_and_binary_types(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """String and binary types."""
        schema = pa.schema(
            [
                pa.field("text", pa.string()),
                pa.field("data", pa.binary()),
            ]
        )
        batch = pa.RecordBatch.from_pydict(
            {
                "text": ["hello", "", "world", "中文", "🎉"],
                "data": [b"\x00\x01\x02", b"", b"\xff", b"abc", b"\x00"],
            },
            schema=schema,
        )

        result, total = self._roundtrip(
            temp_case_path, schema, batch, default_properties
        )
        assert total == 5

        texts = []
        for b in result:
            texts.extend(b.column("text").to_pylist())
        assert texts == ["hello", "", "world", "中文", "🎉"]

    def test_list_type(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """Variable-length list type."""
        schema = pa.schema(
            [
                pa.field("ids", pa.list_(pa.int32())),
            ]
        )
        batch = pa.RecordBatch.from_pydict(
            {
                "ids": [[1, 2, 3], [], [4], [5, 6]],
            },
            schema=schema,
        )

        result, total = self._roundtrip(
            temp_case_path, schema, batch, default_properties
        )
        assert total == 4

        all_ids = []
        for b in result:
            all_ids.extend(b.column("ids").to_pylist())
        assert all_ids == [[1, 2, 3], [], [4], [5, 6]]

    @pytest.mark.xfail(
        strict=True,
        reason="D14: Parquet fixed_size_list scan exports an invalid Arrow buffer layout",
        raises=pa.ArrowInvalid,
    )
    def test_fixed_size_list_type(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """Fixed-size list type (common for vectors)."""
        dim = 4
        schema = pa.schema(
            [
                pa.field("vector", pa.list_(pa.float32(), dim)),
            ]
        )

        random.seed(123)
        vectors = [[random.random() for _ in range(dim)] for _ in range(10)]
        batch = pa.RecordBatch.from_pydict(
            {
                "vector": vectors,
            },
            schema=schema,
        )

        properties = {**default_properties, "writer.format": "parquet"}
        result, total = self._roundtrip(temp_case_path, schema, batch, properties)
        assert total == 10

    def test_struct_type(
        self,
        temp_case_path: str,
        default_properties,
    ):
        """Struct type."""
        schema = pa.schema(
            [
                pa.field(
                    "meta",
                    pa.struct(
                        [
                            pa.field("key", pa.string()),
                            pa.field("value", pa.int32()),
                        ]
                    ),
                ),
            ]
        )
        batch = pa.RecordBatch.from_pydict(
            {
                "meta": [
                    {"key": "a", "value": 1},
                    {"key": "b", "value": 2},
                    {"key": "c", "value": 3},
                ],
            },
            schema=schema,
        )

        result, total = self._roundtrip(
            temp_case_path, schema, batch, default_properties
        )
        assert total == 3
        assert [value for item in result for value in item.column("meta").to_pylist()] == [
            {"key": "a", "value": 1},
            {"key": "b", "value": 2},
            {"key": "c", "value": 3},
        ]

    def test_wide_table(
        self,
        temp_case_path: str,
        wide_schema: pa.Schema,
        default_properties,
    ):
        """Wide table with 100 float64 columns."""
        num_rows = 200
        data = {
            f"col_{i}": [float(i * num_rows + j) for j in range(num_rows)]
            for i in range(100)
        }
        batch = pa.RecordBatch.from_pydict(data, schema=wide_schema)

        result, total = self._roundtrip(
            temp_case_path, wide_schema, batch, default_properties
        )
        assert total == num_rows

    @pytest.mark.skip(
        reason="Struct + list combo causes segfault in Parquet reader - skipped to prevent crash"
    )
    def test_complex_nested_types(
        self,
        temp_case_path: str,
        complex_schema: pa.Schema,
        default_properties,
    ):
        """Complex nested types (list, struct)."""
        batch = pa.RecordBatch.from_pydict(
            {
                "id": [1, 2, 3],
                "tags": [["a", "b"], ["c"], []],
                "attributes": [
                    {"key": "k1", "value": "v1"},
                    {"key": "k2", "value": "v2"},
                    {"key": "k3", "value": "v3"},
                ],
                "scores": [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]],
            },
            schema=complex_schema,
        )

        result, total = self._roundtrip(
            temp_case_path, complex_schema, batch, default_properties
        )
        assert total == 3


@pytest.mark.parametrize("codec", ["uncompressed", "snappy", "gzip", "lz4", "zstd", "brotli"])
def test_rust_parquet_is_readable_by_pyarrow(temp_case_path, test_config, codec):
    if not test_config.is_local:
        pytest.skip("Reading the physical Parquet file requires local storage")
    fields = [
        ("flag", pa.bool_(), True),
        ("float", pa.float32(), -1.5),
        ("double", pa.float64(), 1.25),
        ("text", pa.string(), "中文"),
        ("binary", pa.binary(), b"\x00\xff"),
        ("fixed", pa.binary(2), b"ab"),
        ("decimal", pa.decimal128(18, 2), Decimal("12.34")),
        ("time", pa.timestamp("us", tz="UTC"), 123456),
        ("list", pa.list_(pa.int32()), [1, 2]),
        ("vector", pa.list_(pa.float32(), 2), [1.0, 2.0]),
        ("struct", pa.struct([("x", pa.string())]), {"x": "nested"}),
        ("map", pa.map_(pa.string(), pa.int32()), [("a", 1)]),
    ]
    for dtype in (pa.int8, pa.int16, pa.int32, pa.int64, pa.uint8, pa.uint16, pa.uint32, pa.uint64):
        fields.append((str(dtype()), dtype(), 42))
    schema = pa.schema([
        pa.field(name, dtype, metadata={"PARQUET:field_id": str(i), "user-field": name})
        for i, (name, dtype, _) in enumerate(fields)
    ])
    batch = pa.record_batch([pa.array([value], type=dtype) for _, dtype, value in fields], schema=schema)
    props = test_config.get_properties(**{
        "writer.parquet.backend": "rust",
        "writer.format": "parquet",
        "writer.policy": "single",
        "writer.compression": codec,
        "writer.compression_level": "-1" if codec == "snappy" else "3",
    })
    with Writer(temp_case_path, schema, props) as writer:
        writer.write(batch)
        groups = writer.close()
    with groups:
        file, = groups.to_list()[0].files
        with open(f"{test_config.root_path}/{file.path}", "rb") as f:
            parquet_file = pq.ParquetFile(f)
            assert parquet_file.read().to_pydict() == batch.to_pydict()
            for expected, actual in zip(schema, parquet_file.schema_arrow):
                assert actual.metadata == expected.metadata
            expected_codec = "ZSTD" if codec == "uncompressed" else codec.upper()
            group = parquet_file.metadata.row_group(0)
            assert group.column(0).compression == expected_codec
            fixed = group.column(schema.get_field_index("fixed"))
            assert fixed.compression == "UNCOMPRESSED"
            assert fixed.statistics is None

        # Verify both C++ and Rust public Readers decode the file identically.
        for read_backend in ("cpp", "rust"):
            read_props = test_config.get_properties(**{"reader.parquet.backend": read_backend})
            try:
                with Reader(groups, schema, properties=read_props) as reader:
                    assert pa.Table.from_batches(list(reader.scan())).to_pydict() == batch.to_pydict(), read_backend
                    assert pa.Table.from_batches(reader.take([0])).to_pydict() == batch.to_pydict(), read_backend
            except pa.ArrowNotImplementedError as exc:
                # Arrow C++ may be compiled without brotli (Conan with_brotli=False).
                if read_backend == "cpp" and codec == "brotli" and "codec 'brotli' not built" in str(exc):
                    continue
                raise


@pytest.mark.parametrize("backend", ["cpp", "rust"])
def test_snappy_compression_level_validation_matches_across_backends(temp_case_path, test_config, backend):
    if not test_config.is_local:
        pytest.skip("Reading the physical Parquet file requires local storage")
    schema = pa.schema([pa.field("id", pa.int64())])
    batch = pa.record_batch([pa.array([1, 2, 3], type=pa.int64())], schema=schema)

    # Omitting writer.compression_level inherits the registry default (3), rejected on both backends.
    default_level_props = test_config.get_properties(**{
        "writer.parquet.backend": backend,
        "writer.format": "parquet",
        "writer.policy": "single",
        "writer.compression": "snappy",
    })
    with pytest.raises(Exception, match="compression level"):
        with Writer(f"{temp_case_path}/{backend}_default_level", schema, default_level_props) as writer:
            writer.write(batch)
            writer.close()

    # Explicitly passing writer.compression_level=-1 succeeds on both backends.
    valid_props = test_config.get_properties(**{
        "writer.parquet.backend": backend,
        "writer.format": "parquet",
        "writer.policy": "single",
        "writer.compression": "snappy",
        "writer.compression_level": "-1",
    })
    with Writer(f"{temp_case_path}/{backend}_minus_one", schema, valid_props) as writer:
        writer.write(batch)
        groups = writer.close()
    with groups:
        file, = groups.to_list()[0].files
        with open(f"{test_config.root_path}/{file.path}", "rb") as f:
            parquet_file = pq.ParquetFile(f)
            assert parquet_file.metadata.row_group(0).column(0).compression == "SNAPPY"
            assert parquet_file.read().to_pydict() == batch.to_pydict()
