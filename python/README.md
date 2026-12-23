# milvus-storage Python Bindings

Python bindings for [milvus-storage](https://github.com/milvus-io/milvus-storage), a high-performance storage engine using Apache Arrow Parquet as the underlying format, optimized for analytical workloads.

## Features

- **High Performance**: Built on Apache Arrow and Parquet for efficient columnar storage
- **Packed Storage**: Groups narrow columns together to reduce file count and control memory usage
- **Cloud Native**: Support for AWS S3, Azure Blob Storage, Google Cloud Storage, and more
- **Zero-Copy**: Efficient data transfer between Python and C++ using Arrow C Data Interface
- **Pythonic API**: Clean, intuitive interface following Python best practices
- **Type Safe**: Full PyArrow integration with schema validation

## Installation

### Prerequisites

- Python 3.8 or later
- C++ compiler (for building from source)
- Conan (for C++ dependencies)

### Install from Source

```bash
# Clone the repository
git clone https://github.com/milvus-io/milvus-storage.git
cd milvus-storage

# Build the C++ library
cd cpp
make python-lib
cd ..

# Install Python package
cd python
pip install -e .
```

## API Reference

### Writer

Create a writer to store data in milvus-storage format.

```python
Writer(path: str, schema: pa.Schema, properties: Optional[Dict[str, str]] = None)
```

**Methods:**
- `write(batch: pa.RecordBatch)` - Write a record batch
- `flush()` - Flush buffered data to storage
- `close() -> str` - Close writer and return manifest JSON

### Reader

Read data from milvus-storage datasets.

```python
Reader(
    manifest: str,
    schema: pa.Schema,
    columns: Optional[List[str]] = None,
    properties: Optional[Dict[str, str]] = None
)
```

**Methods:**
- `scan(predicate: Optional[str] = None) -> pa.RecordBatchReader` - Full table scan
- `take(indices: Union[List[int], np.ndarray], parallelism: int = 1) -> pa.RecordBatch` - Random access *(not yet implemented)*
- `get_chunk_reader(column_group_id: int) -> ChunkReader` - Get chunk reader for column group

### Logical reads from a pinned V3 manifest

Use `open_logical_reader` for a sequential, unfiltered scan. Pass the segment
directory used to open the pinned manifest, its filesystem properties, and the
exact serialized Milvus `CollectionSchema` bytes for that snapshot. For example,
given a pinned version, schema and properties, read struct 102 and timestamp 1
in that order.

```python
from milvus_storage import ColumnGroups, Transaction, open_logical_reader

segment = "partition/segment"
with Transaction(segment, properties, read_version=version) as transaction:
    manifest = transaction.get_manifest()

with ColumnGroups.from_list(manifest.column_groups) as groups:
    reader = open_logical_reader(groups, segment, schema_bytes, [102, 1], properties)

with reader:
    projected_schema = reader.schema
    for batch in reader:
        process(batch)
```

Every projection requires a nonempty directory. Remove the
`/_metadata/manifest-<version>.avro` suffix. Relative segment keys use `fs.*`.
For external segments, use a canonical URI such as
`s3://endpoint/bucket/segment` with matching `extfs.<alias>.*` properties.
The logical reader rejects shorthand segment bases such as
`s3:/bucket/segment` and `s3:bucket/segment`, even when every file is qualified.

Relative group files inherit the segment filesystem. For an external
segment, the reader treats a file path starting with the normalized
segment key followed by `/_data/` as a literal object key, even if it
contains a colon. For example, `p:bucket/seg/_data/ids.parquet` belongs
to segment `s3://endpoint/bucket/p%3Abucket/seg`. To read a file from
another bucket, use its full URI, such as `s3://endpoint/other/ids.parquet`.

Select unique signed 64-bit top-level IDs, including any hidden fields you
need. IDs 0 and 1 select RowID and Timestamp. Select a struct by its parent
ID. Top-level names are decimal IDs. Nested fields retain their short names
and declaration order. TEXT becomes UTF-8. Use the pinned schema to interpret
binary vector bytes. The reader preserves physical row order and leaves
deletes, filtering and vector decoding to the caller.

The call consumes its inputs synchronously. PyArrow owns the returned
`RecordBatchReader`. Close it on early exit or cancellation. Batches and the
schema remain valid after close. A batch with zero rows is valid, and only
iterator exhaustion signals EOF. Opening a logical reader with an older
native library raises `ResourceError`. Existing `Reader` calls remain available.

### Properties

Configuration properties for milvus-storage.

**Common Properties:**

| Property | Description | Default |
|----------|-------------|---------|
| `fs.storage_type` | Storage type (local, s3, azure, etc.) | - |
| `fs.root_path` | Root path for local storage | - |
| `storage.memory.limit` | Memory limit in bytes | - |
| `storage.row_group.max_size` | Max row group size | - |
| `storage.batch.size` | Batch size for reading | 8192 |
| `storage.s3.access_key_id` | AWS access key | - |
| `storage.s3.secret_access_key` | AWS secret key | - |
| `storage.s3.region` | AWS region | - |
| `storage.azure.account_name` | Azure account name | - |
| `storage.azure.account_key` | Azure account key | - |

## Testing

Run `make -C cpp python-lib` from the repository root first. It generates the
[logical reader fixture](../tests/fixtures/logical_reader/README.md) in
`tests/fixtures/logical_reader/`.

Run tests from the Python directory:

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=milvus_storage --cov-report=html
```

## Development

### Building from Source
```bash
# Build C++ library
cd cpp
make python-lib

# Install in development mode
cd ../python
pip install -e ".[dev]"

# Run tests
pytest tests/
```

## Requirements

- Python >= 3.8
- pyarrow >= 10.0.0
- numpy >= 1.20.0

## License

Apache License 2.0. See [LICENSE](../LICENSE) for details.

## Contributing

Contributions are welcome! Please see the main repository for contribution guidelines.

## Support

- GitHub Issues: [milvus-storage issues](https://github.com/milvus-io/milvus-storage/issues)
- Documentation: [GitHub Repository](https://github.com/milvus-io/milvus-storage)