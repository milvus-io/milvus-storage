# Logical reader fixtures

During native configuration, CMake encodes [collection.textproto](collection.textproto) with
the same pinned Milvus protobuf definitions and compiler as the logical reader.
The collection name contains a NUL byte. Both binding suites read `collection.pb`
from this directory. Git ignores the generated file. Debug and Release builds
share it.

Editing the text fixture triggers reconfiguration on the next build. If you
delete the binary, rerun CMake configuration from the repository root with
`cmake -S cpp -B cpp/build/Release` for an existing Release build.

Both suites generate their own physical data in temporary directories.
The [Python tests](../../../python/tests/test_logical_reader.py) use PyArrow
and the Python writer. The [JVM fixture builder](../../../java/src/test/scala/io/milvus/storage/LogicalReaderFixtures.scala)
uses Arrow Java and the JNI writer. Only the collection schema is shared on disk.

Both suites exercise Parquet, Vortex and mixed column groups, different default
and external filesystem roots, partition-specific TEXT LOBs and malformed input.
The writers stagger physical batch boundaries across fields.

For the nested cases use `partition/segment` as the segment key, manifest
version 1 and two rows per reader batch.
The full projection is `[102, 1, 100, 0, 101, 1099511627776, 110, 111]`.
The parent-only projection is `[102]`. Five rows include a null list and an
empty list. The struct members with suffix 0 use fixed-size binary and those
with suffix 1 use variable binary. The first two payload bytes encode the
physical field ID and twice the row number plus the item index. The remaining
bytes are zero. Nullable vectors have a null second item in row zero.
