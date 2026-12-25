package io.milvus.storage

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.{AbstractMap, AbstractSet, Collections, Iterator => JavaIterator, Map => JavaMap, Set => JavaSet}
import scala.collection.mutable.ArrayBuffer
import scala.jdk.CollectionConverters._

import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.RootAllocator
import org.apache.arrow.vector.{BigIntVector, VarCharVector, VectorSchemaRoot}
import org.apache.arrow.vector.types.pojo.{ArrowType, Field, FieldType, Schema}
import org.apache.avro.file.DataFileReader
import org.apache.avro.generic.{GenericDatumReader, GenericRecord}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

/** JNI ownership and exception regressions. Run with -Xcheck:jni and scan its
 * diagnostics as well as the test result; a warning is a failed native check.
 */
class MilvusStorageJniRegressionTest extends AnyFunSuite with Matchers {
  private def removeTree(path: Path): Unit = {
    val paths = Files.walk(path)
    try paths.iterator().asScala.toVector.reverse.foreach(Files.delete)
    finally paths.close()
  }

  Seq("entrySet", "toArray", "getKey", "getValue").foreach { failurePoint =>
    test(s"properties preserve the exception from $failurePoint and stop calling Java") {
      val expected = new IllegalStateException(s"failure in $failurePoint")
      val calls = ArrayBuffer.empty[String]
      def called(name: String): Unit = {
        calls += name
        if (name == failurePoint) throw expected
      }
      val entry = new AbstractMap.SimpleEntry[String, String]("fs.storage_type", "local") {
        override def getKey: String = { called("getKey"); super.getKey }
        override def getValue: String = { called("getValue"); super.getValue }
      }
      val entries = new AbstractSet[JavaMap.Entry[String, String]] {
        override def size(): Int = 1
        override def iterator(): JavaIterator[JavaMap.Entry[String, String]] =
          Collections.singleton[JavaMap.Entry[String, String]](entry).iterator()
        override def toArray(): Array[AnyRef] = {
          called("toArray")
          Array(entry)
        }
      }
      val map = new AbstractMap[String, String] {
        override def entrySet(): JavaSet[JavaMap.Entry[String, String]] = {
          called("entrySet")
          entries
        }
      }
      val properties = new MilvusStorageProperties()
      try {
        val actual = intercept[IllegalStateException](properties.create(map))
        actual should be theSameInstanceAs expected
        calls.toSeq shouldBe (Seq("entrySet", "toArray", "getKey", "getValue").takeWhile(_ != failurePoint) :+ failurePoint)
        properties.create(Map("fs.storage_type" -> "local"))
      } finally properties.free()
    }
  }

  test("properties reject null strings and remain usable after failure") {
    val properties = new MilvusStorageProperties()
    try {
      intercept[IllegalArgumentException](properties.create(Map("fs.storage_type" -> null)))
      intercept[IllegalArgumentException](properties.create(Map(null.asInstanceOf[String] -> "local")))
      properties.create(Map("fs.storage_type" -> "local"))
      properties.create(Map("fs.storage_type" -> "local"))
    } finally properties.free()
    properties.free()
    properties.isValid shouldBe false
  }

  test("FFI failures retain their native error code") {
    val reader = new MilvusStorageReader()
    val properties = new MilvusStorageProperties()
    try {
      properties.create(Map("fs.storage_type" -> "local"))
      val error = intercept[MilvusStorageException](reader.create(0L, 0L, null, properties))
      error.errorCode() shouldBe 1 // LOON_INVALID_ARGS
      error.getMessage should include("Invalid arguments")
    } finally {
      reader.destroy()
      properties.free()
    }
  }

  private val schema = new Schema(Seq(
    new Field("id", new FieldType(false, new ArrowType.Int(64, true), null), Collections.emptyList[Field]()),
    new Field("name", new FieldType(false, new ArrowType.Utf8(), null), Collections.emptyList[Field]())
  ).asJava)

  test("writer rejects a null path and remains usable after argument failures") {
    val work = Files.createTempDirectory("storage-jni-writer-arguments")
    val allocator = new RootAllocator(Long.MaxValue)
    val properties = new MilvusStorageProperties()
    val writer = new MilvusStorageWriter()
    val writerSchema = ArrowSchema.allocateNew(allocator)
    writerSchema.save(new ArrowSchema.Snapshot())
    try {
      properties.create(Map(
        "fs.storage_type" -> "local",
        "fs.root_path" -> work.toAbsolutePath.toString,
        "writer.policy" -> "single"
      ))
      Data.exportSchema(allocator, schema, null, writerSchema)
      intercept[IllegalArgumentException] {
        writer.create(null, writerSchema.memoryAddress(), properties)
      }
      writer.isValid shouldBe false
      val error = intercept[MilvusStorageException](writer.create("segment", 0L, properties))
      error.errorCode() shouldBe 1 // LOON_INVALID_ARGS
      writer.isValid shouldBe false
      writer.create("segment", writerSchema.memoryAddress(), properties)
      writer.isValid shouldBe true
      intercept[MilvusStorageException](writer.write(0L)).errorCode() shouldBe 1
    } finally {
      writer.destroy()
      try {
        if (writerSchema.snapshot().release != 0L) writerSchema.release()
      } finally writerSchema.close()
      properties.free()
      allocator.close()
      removeTree(work)
    }
  }

  test("addDeltaLog and updateStat validate sizes and preserve UTF-8 metadata") {
    val work = Files.createTempDirectory("storage-jni-delta")
    val properties = new MilvusStorageProperties()
    val transaction = new MilvusStorageTransaction()
    var fs: MilvusStorageFileSystem = null
    try {
      val segment = "segment-📁"
      val deltaDir = s"$segment/_delta"
      val name = "delete-🧪.log"
      val bytes = "42\n".getBytes(UTF_8)
      val deltaProperties = Map("codec" -> "zstd", "标签🗂" -> "删除🧪", "empty" -> "")
      properties.create(Map("fs.storage_type" -> "local", "fs.root_path" -> work.toString))
      fs = new MilvusStorageFileSystem(properties, "")
      fs.createDir(deltaDir, recursive = true)
      val writer = fs.openWriter(s"$deltaDir/$name")
      try writer.write(bytes)
      finally writer.close()
      transaction.begin(segment, properties)
      intercept[IllegalArgumentException](transaction.addDeltaLog("bad.log", 1L, -1L, 0L))
      intercept[IllegalArgumentException](transaction.addDeltaLog("bad.log", 1L, 0L, -1L))
      intercept[IllegalArgumentException](transaction.addDeltaLog("bad.log", 1L, 0L, 0L, Map("key" -> "a\u0000b")))
      intercept[IllegalArgumentException](transaction.addDeltaLog("bad.log", 1L, 0L, 0L, Map("a\u0000b" -> "value")))
      transaction.addDeltaLog(name, 1L, bytes.length.toLong, 6000000000L, deltaProperties)
      transaction.addDeltaLog("marker", 0L, 0L, 0L)
      transaction.addDeltaLog("partial.log", 1L, 0L, 13L)
      val paths = Array("bloom1.bin", "bloom2.bin")
      intercept[IllegalArgumentException](transaction.updateStat("bad", paths, -1L, 0L, Map.empty))
      intercept[IllegalArgumentException](transaction.updateStat("bad", paths, 0L, -1L, Map.empty))
      transaction.updateStat("bloom", paths, 5000000000L, 7000000000L, Map("version" -> "2"))
      val version = transaction.commit()

      val reopened = MilvusStorageManifest.open(segment, properties, version)
      try {
        reopened.readVersion shouldBe version
        reopened.summary shouldBe ManifestSummary(5000000000L + bytes.length, 13000000013L,
          fileSizeMissingMask = ManifestFileType.DELTA_LOG)
      } finally reopened.close()
      val file = work.resolve(s"$segment/_metadata/manifest-$version.avro").toFile
      val reader = new DataFileReader[GenericRecord](file, new GenericDatumReader[GenericRecord]())
      try {
        val manifest = reader.next()
        val summary = manifest.get("summary").asInstanceOf[GenericRecord]
        summary.get("file_size") shouldBe 5000000000L + bytes.length
        summary.get("memory_size") shouldBe 13000000013L
        summary.get("file_size_missing_mask") shouldBe ManifestFileType.DELTA_LOG
        summary.get("memory_size_missing_mask") shouldBe 0
        val stats = manifest.get("stats").asInstanceOf[JavaMap[CharSequence, GenericRecord]].asScala
        stats.keys.map(_.toString).toSet shouldBe Set("bloom")
        val stat = stats.values.head
        stat.get("file_size") shouldBe 5000000000L
        stat.get("memory_size") shouldBe 7000000000L
        val metadata = stat.get("metadata").asInstanceOf[JavaMap[CharSequence, CharSequence]]
        metadata.asScala.map { case (k, v) => k.toString -> v.toString }.toMap shouldBe Map("version" -> "2")
        val logs = manifest.get("delta_logs").asInstanceOf[java.util.List[GenericRecord]]
        logs.size() shouldBe 3
        val storedName = logs.get(0).get("path").toString
        storedName shouldBe name
        val path = s"$deltaDir/$storedName"
        fs.readFileAll(path).sameElements(bytes) shouldBe true
        Files.readAllBytes(work.resolve(path)).sameElements(bytes) shouldBe true
        logs.get(0).get("file_size") shouldBe bytes.length.toLong
        logs.get(0).get("memory_size") shouldBe 6000000000L
        val stored = logs.get(0).get("properties").asInstanceOf[java.util.Map[CharSequence, CharSequence]]
        stored.asScala.map { case (key, value) => key.toString -> value.toString }.toMap shouldBe deltaProperties
        logs.get(1).get("file_size") shouldBe 0L
        logs.get(1).get("memory_size") shouldBe 0L
        logs.get(1).get("properties").asInstanceOf[java.util.Map[_, _]].isEmpty shouldBe true
      } finally reader.close()
    } finally {
      if (fs != null) fs.close()
      transaction.close()
      properties.free()
      removeTree(work)
    }
  }

  test("V2 column group paths round trip as UTF-8") {
    val paths = Array("data.parquet", "数据.parquet", "数据-🧪.parquet")
    val groups = MilvusStorageColumnGroups.createFromGroups(
      Array(Array("100")), Array(paths), Array(Array(10L, 20L, 30L)))
    try MilvusStorageColumnGroups.files(groups, 0).toSeq shouldBe paths.toSeq
    finally MilvusStorageColumnGroups.destroy(groups)
  }

  private def withReader(body: (MilvusStorageReader, RootAllocator, MilvusStorageManifestHandle) => Unit): Unit = {
    val work = Files.createTempDirectory("storage-jni-regression")
    val allocator = new RootAllocator(Long.MaxValue)
    val properties = new MilvusStorageProperties()
    val writer = new MilvusStorageWriter()
    val transaction = new MilvusStorageTransaction()
    val reader = new MilvusStorageReader()
    var groups = 0L
    var manifest: MilvusStorageManifestHandle = null
    try {
      properties.create(Map(
        "fs.storage_type" -> "local",
        "fs.root_path" -> work.toAbsolutePath.toString,
        "writer.policy" -> "single",
        "writer.format" -> "parquet",
        "reader.record_batch_max_rows" -> "8"
      ))
      val writerSchema = ArrowSchema.allocateNew(allocator)
      try {
        Data.exportSchema(allocator, schema, null, writerSchema)
        writer.create("segment", writerSchema.memoryAddress(), properties)
      } finally writerSchema.close()
      val root = VectorSchemaRoot.create(schema, allocator)
      try {
        root.allocateNew()
        val ids = root.getVector("id").asInstanceOf[BigIntVector]
        val names = root.getVector("name").asInstanceOf[VarCharVector]
        (0 until 40).foreach { row =>
          ids.setSafe(row, row.toLong)
          names.setSafe(row, s"row-$row".getBytes(UTF_8))
        }
        root.setRowCount(40)
        val array = ArrowArray.allocateNew(allocator)
        try {
          Data.exportVectorSchemaRoot(allocator, root, null, array)
          writer.write(array.memoryAddress())
        } finally array.close()
      } finally root.close()
      groups = writer.close()
      writer.destroy()
      MilvusStorageColumnGroups.count(groups) shouldBe 1
      MilvusStorageColumnGroups.columns(groups, 0).toSeq shouldBe Seq("id", "name")
      MilvusStorageColumnGroups.fileRowCounts(groups, 0).toSeq shouldBe Seq(40L)
      MilvusStorageColumnGroups.format(groups, 0) shouldBe "parquet"
      val files = MilvusStorageColumnGroups.files(groups, 0).toSeq
      files should have size 1
      files.head should not be empty

      transaction.begin("segment", properties)
      transaction.appendFiles(groups)
      val version = transaction.commit()
      version should be >= 0L
      transaction.destroy()
      MilvusStorageColumnGroups.destroy(groups)
      groups = 0L

      manifest = MilvusStorageManifest.open("segment", properties, version)
      manifest.readVersion shouldBe version
      MilvusStorageColumnGroups.files(manifest.columnGroupsPtr, 0).toSeq shouldBe files
      val readerSchema = ArrowSchema.allocateNew(allocator)
      try {
        Data.exportSchema(allocator, schema, null, readerSchema)
        reader.create(manifest.columnGroupsPtr, readerSchema.memoryAddress(), null, properties)
      } finally readerSchema.close()
      body(reader, allocator, manifest)
    } finally {
      reader.destroy()
      if (manifest != null) manifest.close()
      transaction.destroy()
      writer.destroy()
      MilvusStorageColumnGroups.destroy(groups)
      properties.free()
      allocator.close()
      removeTree(work)
    }
  }

  private def readIds(reader: MilvusStorageReader, handle: Long, allocator: RootAllocator): Seq[Long] = {
    val values = ArrayBuffer.empty[Long]
    var more = true
    while (more) {
      val array = ArrowArray.allocateNew(allocator)
      val batchSchema = ArrowSchema.allocateNew(allocator)
      try {
        more = reader.readNextBatchScala(handle, array.memoryAddress(), batchSchema.memoryAddress())
        if (more) {
          val batch = Data.importVectorSchemaRoot(allocator, array, batchSchema, null)
          try {
            val ids = batch.getVector("id").asInstanceOf[BigIntVector]
            values ++= (0 until batch.getRowCount).map(ids.get)
          } finally batch.close()
        }
      } finally {
        array.close()
        batchSchema.close()
      }
    }
    values.toVector
  }

  test("V3 manifest preserves writer metadata and owns borrowed groups through reader lifetime") {
    withReader { (reader, allocator, manifest) =>
      val groups = manifest.columnGroupsPtr
      MilvusStorageColumnGroups.count(groups) shouldBe 1
      MilvusStorageColumnGroups.columns(groups, 0).toSeq shouldBe Seq("id", "name")
      MilvusStorageColumnGroups.fileRowCounts(groups, 0).toSeq shouldBe Seq(40L)
      MilvusStorageColumnGroups.format(groups, 0) shouldBe "parquet"
      intercept[IndexOutOfBoundsException](MilvusStorageColumnGroups.files(groups, 1))
      val handle = reader.openRecordBatchReaderScala()
      try readIds(reader, handle, allocator) shouldBe (0L until 40L)
      finally reader.destroyRecordBatchReaderScala(handle)
      reader.destroy()
      manifest.close()
      manifest.close()
      intercept[IllegalStateException](manifest.columnGroupsPtr)
    }
  }

  test("batch reads preserve sliced rows and report their actual copies") {
    withReader { (reader, allocator, _) =>
      val handle = reader.openRecordBatchReaderScala()
      try {
        readIds(reader, handle, allocator) shouldBe (0L until 40L)
        val stats = reader.recordBatchReaderStatsScala(handle)
        stats(0) should be > 1L
        stats(1) should be > 0L
        stats(2) should be > 0L
      } finally reader.destroyRecordBatchReaderScala(handle)
    }
  }

  test("owned take survives source reader destruction and supports early close") {
    withReader { (reader, allocator, _) =>
      val early = reader.takeRecordBatchReaderScala(Array(0L, 3L, 39L), 1L, Array("id"))
      reader.destroyRecordBatchReaderScala(early)
      val handle = reader.takeRecordBatchReaderScala(Array(1L, 9L, 32L), 1L, Array("id"))
      reader.destroy()
      try {
        readIds(reader, handle, allocator) shouldBe Seq(1L, 9L, 32L)
        reader.recordBatchReaderStatsScala(handle)(0) should be > 0L
      } finally reader.destroyRecordBatchReaderScala(handle)
    }
  }

  test("invalid take inputs leave the reader usable and legacy take can be released as a whole") {
    withReader { (reader, allocator, _) =>
      Seq(Array.empty[Long], Array(-1L), Array(2L, 1L), Array(2L, 2L)).foreach { rows =>
        intercept[IllegalArgumentException](reader.takeRecordBatchReaderScala(rows, 1L))
      }
      intercept[IllegalArgumentException](reader.takeRecordBatchReaderScala(Array(1L), 0L))
      intercept[IllegalArgumentException](reader.takeRecordBatchReaderScala(Array(1L), 1L, Array(null)))
      val legacy = reader.takeRows(Array(1L, 5L), 1L, Array("id"))
      legacy should not be empty
      reader.freeTakeRowsScala(legacy)
      val handle = reader.takeRecordBatchReaderScala(Array(3L), 1L)
      try readIds(reader, handle, allocator) shouldBe Seq(3L)
      finally reader.destroyRecordBatchReaderScala(handle)
    }
  }
}
