package io.milvus.storage

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}

import scala.jdk.CollectionConverters._
import scala.util.Using

import io.milvus.grpc.CommonProto.KeyValuePair
import io.milvus.grpc.SchemaProto.{CollectionSchema, DataType, FieldSchema, IntArray, ScalarField, StructArrayFieldSchema}
import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.RootAllocator
import org.apache.arrow.vector._
import org.apache.arrow.vector.complex.ListVector
import org.apache.arrow.vector.types.pojo.{ArrowType, Field, FieldType, Schema}

/** Write V3 segments through JNI in the suite's temporary directory. */
private[storage] object LogicalReaderFixtures {
  val segment = "partition/segment"
  val uri = "s3://endpoint/bucket/"
  val schemaBytes: Array[Byte] = {
    def field(id: Long, name: String, kind: DataType) =
      FieldSchema.newBuilder().setFieldID(id).setName(name).setDataType(kind).setNullable(true)

    val items = StructArrayFieldSchema.newBuilder().setFieldID(102).setName("items").setNullable(true)
      .addFields(field(103, "score", DataType.Array).setElementType(DataType.Int32))
      .addFields(field(104, "embedding", DataType.ArrayOfVector).setElementType(DataType.FloatVector)
        .addTypeParams(KeyValuePair.newBuilder().setKey("dim").setValue("2")))
    CollectionSchema.newBuilder().setName("pinned\u0000schema")
      .addFields(field(100, "id", DataType.Int64))
      .addFields(field(101, "name", DataType.VarChar))
      .addStructArrayFields(items).build().toByteArray
  }

  def local(path: Path) = Map(
    "fs.storage_type" -> "local", "fs.root_path" -> path.toString, "reader.record_batch_max_rows" -> "2")

  def external(path: Path) = Map(
    "extfs.source.storage_type" -> "local", "extfs.source.root_path" -> path.toString,
    "extfs.source.bucket_name" -> "bucket", "extfs.source.address" -> "endpoint")

  private val int64 = new ArrowType.Int(64, true)
  private val binary = new ArrowType.Binary()
  private case class Column(field: Field, rows: Seq[Any])
  private val embeddings = new Field("104", FieldType.nullable(new ArrowType.List()),
    Seq(Field.nullable("item", new ArrowType.FixedSizeBinary(8))).asJava)
  private val scores = ScalarField.newBuilder().setIntData(IntArray.newBuilder().addData(1).addData(2)).build().toByteArray
  private val nested = Seq(
    Column(Field.nullable("0", int64), 0L until 5L),
    Column(Field.nullable("1", int64), 12L until 17L),
    Column(Field.nullable("100", int64), 40L until 45L),
    Column(Field.nullable("101", new ArrowType.Utf8()), Seq("a", null, "", "café", "longer than twelve")),
    Column(Field.nullable("103", binary), Seq(scores, null, Array.emptyByteArray, scores, scores)),
    Column(embeddings, Seq(0, 1, 2, 3, 4).map {
      case 1 => null
      case 2 => Seq.empty
      case row => Seq.tabulate(2)(i => Array.fill[Byte](8)((row * 2 + i).toByte))
    }))

  private def put(vector: FieldVector, i: Int, value: Any): Unit = {
    (vector, value) match {
      case (_, null) => vector.setNull(i)
      case (v: BigIntVector, n: Long) => v.setSafe(i, n)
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

  private def write(root: Path, path: String, column: Column, chunk: Int)
      (consume: Long => Unit)(implicit alloc: RootAllocator): Unit =
    withProperties(local(root) + ("writer.format" -> "parquet")) { props =>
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
        try consume(groups) finally MilvusStorageColumnGroups.destroy(groups)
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

  private def snapshot(root: Path, columns: Seq[Column])(implicit alloc: RootAllocator): Unit =
    pin(local(root), segment) { txn =>
      columns.zipWithIndex.foreach { case (column, i) =>
        write(root, segment, column, 2 + i % 3)(txn.addColumnGroups)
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
      write(base, segment, Column(Field.nullable("100", int64), Seq(value)), 1) { groups =>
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

  def generate(directory: Path): Unit = Using.resource(new RootAllocator()) { implicit alloc =>
    snapshot(directory.resolve("nested"), nested)
    roots(directory.resolve("roots"))
    // A malformed score cell fails during the first read, after a successful open.
    snapshot(directory.resolve("errors"), Seq(
      Column(Field.nullable("100", int64), Seq(1L, 2L, 3L)),
      Column(Field.nullable("103", binary), Seq.fill(3)(Array[Byte](-1))),
      Column(embeddings, Seq.fill(3)(Seq.empty))))
  }
}
