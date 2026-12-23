# Java and Scala logical reads

Use `MilvusStorageReader.openLogicalReader` for an unfiltered sequential scan
of a pinned V3 segment. It returns an independent `MilvusLogicalReader` and
leaves any physical reader on the same bridge unchanged.

The following Java example assumes the caller has a pinned version, serialized
Milvus `CollectionSchema` bytes, a configured `MilvusStorageProperties` and an
Arrow `BufferAllocator`.

```java
String segment = "partition/segment";
MilvusStorageReader bridge = new MilvusStorageReader();
try (MilvusStorageManifestHandle manifest =
         MilvusStorageManifest.open(segment, properties, version);
     MilvusLogicalReader reader = bridge.openLogicalReader(
         manifest.columnGroupsPtr(), segment, schemaBytes,
         new long[] {102, 1, 100}, properties, allocator)) {
    Schema projected = reader.schema();
    for (;;) {
        try (VectorSchemaRoot batch = reader.readNextBatch()) {
            if (batch == null) break;
            process(projected, batch);
        }
    }
}
```

Scala callers use the same method with `Array[Byte]` and `Array[Long]` and
access `reader.schema`. Use `scala.util.Using` or `finally` to close resources
on cancellation and early return.

- Supply the nonempty segment directory used to open the manifest. Omit
  `/_metadata/manifest-<version>.avro`. Relative segment keys use `fs.*`.
  For external segments, use a canonical URI such as
  `s3://endpoint/bucket/segment` with matching `extfs.<alias>.*` properties.
  The logical reader rejects shorthand segment bases such as
  `s3:/bucket/segment` and `s3:bucket/segment`, even when every file is qualified.
- Relative group files inherit the segment filesystem. For an external
  segment, the reader treats a file path starting with the normalized
  segment key followed by `/_data/` as a literal object key, even if it
  contains a colon. For example, `p:bucket/seg/_data/ids.parquet` belongs
  to segment `s3://endpoint/bucket/p%3Abucket/seg`. To read a file from
  another bucket, use its full URI, such as `s3://endpoint/other/ids.parquet`.
- Request unique top-level field IDs in output order. Use the parent ID for
  an array of structs. IDs 0 and 1 select RowID and Timestamp. Include hidden
  fields needed by the caller. The scan preserves row positions and order.
- Top-level names are decimal IDs. Struct fields retain their short names
  and declaration order. TEXT is UTF-8. Interpret binary vector payloads
  using the pinned schema. Filtering, deletes and vector decoding belong
  to the caller.
- Opening consumes all inputs synchronously. The manifest and properties
  can be released after open. The reader exposes its projected schema before
  reading. Each call returns a separately owned root or null at EOF. A root
  with zero rows is valid. Close each root even if the reader is already
  closed. Keep its allocator alive until all roots and the reader are closed.
- A native read or Arrow import failure closes the reader. Reopen the pinned
  snapshot and resume from the last successfully processed row. Retrying on
  the same reader throws `IllegalStateException`.
- The logical JNI reader exports the projected schema once at open. Before
  exporting each batch, it materializes columns with nonzero offsets on the
  column or any nested child. Arrow Java 14.0.1 and 18.1.0 ignore those
  offsets during C Data import.
  The physical reader still exports its schema with every batch and checks
  top-level offsets only.
- Older JNI or storage libraries without logical support raise
  `UnsupportedOperationException` on logical open.

## Arrow Java import failures

Both physical and logical batches use Arrow Java's C Data importer. In affected
versions, including 14.0.1, 18.1.0, 18.3.0 and 19.0.0, a memory limit or
cancellation can reject a foreign buffer after Arrow takes ownership of the
batch. Arrow can then retain the native batch even after the reader closes.
This can accumulate native memory across repeated failures. Cancellation
after a successful import still allows normal cleanup by closing the root.

See [Arrow Java issue #1239](https://github.com/apache/arrow-java/issues/1239).
Arrow Java 20.0.0 includes the [allocator-limit fix](https://github.com/apache/arrow-java/pull/1240).
Keep the C Data library aligned with the runtime's Arrow vector and memory
libraries. Upgrading only the C Data library can cause linkage errors.

## Regression fixtures

After building JNI and native storage, run the following from the Java directory.

```sh
sbt "testOnly io.milvus.storage.MilvusLogicalReaderTest"
```

The native build generates the [shared collection schema](../tests/fixtures/logical_reader/README.md)
in `tests/fixtures/logical_reader/`.
[LogicalReaderFixtures](src/test/scala/io/milvus/storage/LogicalReaderFixtures.scala)
uses Arrow Java and the JNI writer and transaction APIs to create V3 segments
in a temporary directory. The suite removes the data on teardown.
The Java tests require neither Python nor protoc.
