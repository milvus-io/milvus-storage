package io.milvus.storage

import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.UUID

import scala.jdk.CollectionConverters._
import scala.util.Using

import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.RootAllocator
import org.apache.arrow.vector._
import org.apache.arrow.vector.complex.ListVector
import org.apache.arrow.vector.types.pojo.{ArrowType, Field, FieldType, Schema}

/** Write V3 segments through JNI in the suite's temporary directory. */
private[storage] object LogicalReaderFixtures {
  val segment = "partition/segment"
  val uri = "s3://endpoint/bucket/"
  val largeId = 1L << 40

  def local(path: Path) = Map(
    "fs.storage_type" -> "local", "fs.root_path" -> path.toString, "reader.record_batch_max_rows" -> "2")

  def external(path: Path) = Map(
    "extfs.source.storage_type" -> "local", "extfs.source.root_path" -> path.toString,
    "extfs.source.bucket_name" -> "bucket", "extfs.source.address" -> "endpoint")

  private val int64 = new ArrowType.Int(64, true)
  private val binary = new ArrowType.Binary()
  private val scores = Array[Byte](18, 4, 10, 2, 1, 2) // ScalarField.int_data [1, 2]
  private case class Column(field: Field, rows: Seq[Any])

  private def list(name: String, child: Field): Field =
    new Field(name, FieldType.nullable(new ArrowType.List()), Seq(child).asJava)

  private val nested: Seq[Column] = {
    val arrays = Seq(scores, null, Array.emptyByteArray, scores, scores)
    val tags = Seq(Seq(Seq(3L, null), null), null, Seq.empty, Seq(Seq.empty, Seq(7L)), Seq(Seq.empty, null))
    val scalars = Seq(
      Column(Field.nullable("0", int64), 0L until 5L),
      Column(Field.nullable("1", int64), 12L until 17L),
      Column(Field.nullable("100", int64), 40L until 45L),
      Column(Field.nullable(largeId.toString, int64), 50L until 55L),
      Column(Field.nullable("101", new ArrowType.Utf8()), Seq("a", null, "", "café", "longer than twelve")),
      Column(Field.nullable("103", binary), arrays),
      Column(list("104", list("item", Field.nullable("item", int64))), tags),
      Column(Field.nullable("110", binary), arrays),
      Column(list("111", Field.nullable("item", new ArrowType.Int(32, true))),
        Seq(Seq(1, null), null, Seq.empty, Seq(2), Seq(3))))
    val vectors = for ((width, n) <- Seq(8, 4, 4, 2, 2).zipWithIndex; suffix <- 0 to 1) yield {
      val id = 120 + 2 * n + suffix
      val element = if (suffix == 0) new ArrowType.FixedSizeBinary(width) else binary
      val rows = tags.zipWithIndex.map { case (items, row) =>
        if (items == null) null else items.indices.map { i =>
          if (suffix == 1 && row == 0 && i == 1) null
          else Array(id.toByte, (row * 2 + i).toByte) ++ new Array[Byte](width - 2)
        }
      }
      Column(list(id.toString, Field.nullable("item", element)), rows)
    }
    scalars ++ vectors
  }

  private def put(vector: FieldVector, i: Int, value: Any): Unit = {
    (vector, value) match {
      case (_, null) => vector.setNull(i)
      case (v: BigIntVector, n: Long) => v.setSafe(i, n)
      case (v: IntVector, n: Int) => v.setSafe(i, n)
      case (v: VarCharVector, text: String) => v.setSafe(i, text.getBytes(UTF_8))
      case (v: VarBinaryVector, bytes: Array[Byte]) => v.setSafe(i, bytes)
      case (v: FixedSizeBinaryVector, bytes: Array[Byte]) => v.setSafe(i, bytes)
      case (v: ListVector, children: Seq[_]) =>
        val start = v.startNewValue(i)
        children.zipWithIndex.foreach { case (child, j) => put(v.getDataVector, start + j, child) }
        v.endValue(i, children.size)
    }
  }

  def withProperties[A](settings: Map[String, String])(body: MilvusStorageProperties => A): A = {
    val props = new MilvusStorageProperties()
    try {
      props.create(settings)
      body(props)
    } finally props.free()
  }

  private def write(root: Path, path: String, format: String, column: Column, chunk: Int)
      (consume: Long => Unit)(implicit alloc: RootAllocator): Unit =
    withProperties(local(root) + ("writer.format" -> format)) { props =>
      val writer = new MilvusStorageWriter()
      // The logical schema must discard physical writer metadata.
      val field = column.field
      val physical = new Field(field.getName,
        new FieldType(field.isNullable, field.getType, null, Map("source" -> "physical").asJava),
        field.getChildren)
      val schema = new Schema(Seq(physical).asJava)
      try {
        Using.resource(ArrowSchema.allocateNew(alloc)) { exported =>
          Data.exportSchema(alloc, schema, null, exported)
          writer.create(path, exported.memoryAddress(), props)
        }
        column.rows.grouped(chunk).foreach { rows =>
          Using.resource(VectorSchemaRoot.create(schema, alloc)) { batch =>
            batch.allocateNew()
            rows.zipWithIndex.foreach { case (value, i) => put(batch.getVector(0), i, value) }
            batch.setRowCount(rows.size)
            Using.resource(ArrowArray.allocateNew(alloc)) { array =>
              Data.exportVectorSchemaRoot(alloc, batch, null, array)
              writer.write(array.memoryAddress())
            }
            writer.flush()
          }
        }
        val groups = writer.close()
        try {
          require(MilvusStorageColumnGroups.format(groups, 0) == format)
          consume(groups)
        } finally MilvusStorageColumnGroups.destroy(groups)
      } finally writer.destroy()
    }

  private def pin(settings: Map[String, String], path: String)(body: MilvusStorageTransaction => Unit): Unit =
    withProperties(settings) { props =>
      Using.resource(new MilvusStorageTransaction()) { txn =>
        txn.begin(path, props)
        body(txn)
        require(txn.commit() == 1L)
      }
    }

  private def snapshot(root: Path, path: String, format: String, columns: Seq[Column])
      (implicit alloc: RootAllocator): Unit =
    pin(local(root), path) { txn =>
      columns.zipWithIndex.foreach { case (column, i) =>
        val storage = if (format != "mixed") format else if (i % 2 == 0) "vortex" else "parquet"
        // Stagger the physical batch boundaries across fields.
        write(root, path, storage, column, 2 + i % 3)(txn.addColumnGroups)
      }
    }

  val literalKeys = Seq(
    ("hash", "ids#v1.parquet", "hash/_data/ids"),
    ("query", "ids?v1.parquet", "query/_data/ids"),
    ("percent", "ids%2Fv1.parquet", "percent/_data/ids/v1.parquet"),
    ("space", "ids%20v1.parquet", "space/_data/ids v1.parquet"),
    ("%C3%A9%20space", "ids.parquet", "é space/_data/ids"),
    ("p%3Abucket/seg", "ids.parquet", "seg/_data/ids.parquet"))

  def pinIdFile(settings: Map[String, String], path: String, file: String): Unit = {
    val groups = MilvusStorageColumnGroups.createFromGroups(Array(Array("100")), Array(Array(file)), Array(Array(1L)))
    try pin(settings, path)(_.appendFiles(groups)) finally MilvusStorageColumnGroups.destroy(groups)
  }

  private def roots(root: Path)(implicit alloc: RootAllocator): Unit = {
    val settings = local(root.resolve("default")) ++ external(root.resolve("external"))
    val key = segment + "/_data/ids.parquet"
    for ((name, path, value) <- Seq(("default", segment, -1L), ("external", uri + segment, 42L))) {
      val base = root.resolve(name)
      write(base, segment, "parquet", Column(Field.nullable("100", int64), Seq(value)), 1) { groups =>
        Files.move(base.resolve(MilvusStorageColumnGroups.files(groups, 0).head), base.resolve(key))
      }
      pinIdFile(settings, path, key)
    }
    val base = root.resolve("external")
    for ((encoded, name, collision) <- literalKeys) {
      val dir = java.net.URI.create(encoded).getPath
      val file = s"$dir/_data/$name"
      val other = base.resolve(collision)
      Files.createDirectories(base.resolve(file).getParent)
      Files.createDirectories(other.getParent)
      Files.copy(base.resolve(key), base.resolve(file))
      Files.copy(root.resolve("default").resolve(key), other)
      pinIdFile(settings, uri + encoded, file)
    }
  }

  private def text(root: Path)(implicit alloc: RootAllocator): Unit = {
    val id = UUID.fromString("12345678-1234-1234-1234-123456789abc")
    // LOB tag, three reserved bytes, UUID and a zero row index.
    val ref = ByteBuffer.allocate(24).put(1.toByte).put(new Array[Byte](3))
      .putLong(id.getMostSignificantBits).putLong(id.getLeastSignificantBits).array()
    for (partition <- Seq("one", "two")) {
      val data = Column(Field.notNullable("text_data", new ArrowType.Utf8()), Seq(partition + " 世界"))
      write(root, partition + "/lobs/108", "vortex", data, 1) { groups =>
        val file = root.resolve(MilvusStorageColumnGroups.files(groups, 0).head)
        Files.move(file, file.resolveSibling(id.toString + ".vx"))
      }
      snapshot(root, partition + "/segment", "parquet", Seq(
        Column(Field.nullable("108", binary), Seq("\u0000café".getBytes(UTF_8), null, Array[Byte](0), ref)),
        Column(Field.nullable("109", binary), Seq(Array[Byte](-1, 0), null, Array.emptyByteArray, Array[Byte](-128)))))
    }
  }

  def generate(directory: Path): Unit = Using.resource(new RootAllocator()) { implicit alloc =>
    for (format <- Seq("parquet", "vortex", "mixed"))
      snapshot(directory.resolve(format), segment, format, nested)
    roots(directory.resolve("roots"))
    text(directory.resolve("text"))
    snapshot(directory.resolve("errors"), segment, "parquet", Seq(
      Column(Field.nullable("100", int64), Seq(1L, 2L, 3L)),
      Column(Field.nullable("108", binary), Seq.fill(3)(Array[Byte](0, 120))),
      Column(Field.nullable("110", binary), Seq.fill(3)(Array[Byte](-1))),
      Column(Field.nullable("103", binary), Seq.fill(3)(scores))))
  }
}
