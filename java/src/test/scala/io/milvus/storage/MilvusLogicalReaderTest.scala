package io.milvus.storage

import java.nio.file.{Files, Paths}

import scala.jdk.CollectionConverters._
import scala.util.Using

import org.apache.arrow.c.{ArrowArray, Data}
import org.apache.arrow.memory.{OutOfMemoryException, RootAllocator}
import org.apache.arrow.vector.VectorSchemaRoot
import org.apache.arrow.vector.complex.ListVector
import org.apache.arrow.vector.types.pojo.{ArrowType, Field, Schema}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

class MilvusLogicalReaderTest extends AnyFunSuite with BeforeAndAfterAll {
  import LogicalReaderFixtures._

  private val fixtures = Paths.get("../tests/fixtures/logical_reader")
  private val schema = Files.readAllBytes(fixtures.resolve("collection.pb"))
  private val directory = Files.createTempDirectory("jni-logical")

  override def beforeAll(): Unit = {
    super.beforeAll()
    generate(directory)
  }

  override def afterAll(): Unit = {
    try Using.resource(Files.walk(directory))(_.iterator().asScala.toVector.reverse.foreach(Files.delete))
    finally super.afterAll()
  }

  private def withGroups[A](settings: Map[String, String], path: String)
      (body: (Long, MilvusStorageProperties) => A): A =
    withProperties(settings) { props =>
      Using.resource(MilvusStorageManifest.open(path, props, 1L))(m => body(m.columnGroupsPtr, props))
    }

  private def open(settings: Map[String, String], path: String, ids: Array[Long], alloc: RootAllocator) =
    withGroups(settings, path) { (groups, props) =>
      val bytes = schema.clone()
      val reader = new MilvusStorageReader().openLogicalReader(groups, path, bytes, ids.clone(), props, alloc)
      java.util.Arrays.fill(bytes, 0.toByte)
      reader
    }

  private val vectorTypes = Seq("float" -> 8, "half" -> 4, "bfloat" -> 4, "int8" -> 2, "packed" -> 2)
  private val expectedTags = Seq(Seq("[3,null]", null), null, Seq.empty, Seq("[]", "[7]"), Seq("[]", null))

  private def checkField(field: Field): Unit = {
    assert(field.getMetadata.isEmpty)
    field.getChildren.asScala.foreach(checkField)
  }

  private def checkItems(batch: VectorSchemaRoot, index: Int, row: Int): Unit = {
    val items = batch.getVector("102").asInstanceOf[ListVector].getObject(index)
    if (row == 1) assert(items == null)
    else {
      assert(items.size() == expectedTags(row).size)
      items.asScala.zipWithIndex.foreach { case (value, i) =>
        val item = value.asInstanceOf[java.util.Map[String, Object]]
        assert(item.get("score") == Integer.valueOf(i + 1))
        assert(Option(item.get("tags")).map(_.toString).orNull == expectedTags(row)(i))
        vectorTypes.zipWithIndex.foreach { case ((name, width), n) =>
          for (suffix <- 0 to 1) {
            val bytes = item.get(name + suffix).asInstanceOf[Array[Byte]]
            if (row == 0 && i == 1 && suffix == 1) assert(bytes == null)
            else {
              val expected = Array.fill[Byte](width)(0)
              expected(0) = (120 + 2 * n + suffix).toByte
              expected(1) = (row * 2 + i).toByte
              assert(bytes.sameElements(expected))
            }
          }
        }
      }
    }
  }

  for (format <- Seq("parquet", "vortex", "mixed")) {
    test(s"$format preserves projected schema, nested slices and retained batches") {
      Using.resource(new RootAllocator()) { allocator =>
        val settings = local(directory.resolve(format))
        val full = Array[Long](102, 1, 100, 0, 101, largeId, 110, 111)
        for (ids <- Seq(full, Array[Long](102))) {
          Using.Manager { use =>
            val reader = use(open(settings, segment, ids, allocator))
            val fields = reader.schema.getFields.asScala
            assert(fields.map(_.getName).toSeq == ids.map(_.toString).toSeq)
            assert(reader.schema.getCustomMetadata.isEmpty)
            fields.foreach(checkField)
            val item = fields.head.getChildren.get(0)
            assert(!item.isNullable)
            val members = item.getChildren.asScala
            assert(members.map(_.getName).toSeq ==
              Seq("score", "tags") ++ vectorTypes.flatMap { case (name, _) => Seq(name + "0", name + "1") })
            vectorTypes.zipWithIndex.foreach { case ((_, width), n) =>
              val fixed = members(2 + 2 * n)
              val variable = members(3 + 2 * n)
              assert(!fixed.isNullable && fixed.getType == new ArrowType.FixedSizeBinary(width))
              assert(variable.isNullable && variable.getType == new ArrowType.Binary())
            }
            val batches = Iterator.continually(reader.readNextBatch()).takeWhile(_ != null).map(b => use(b)).toVector
            assert(batches.size > 1)
            assert(reader.readNextBatch() == null)
            assert(reader.stats(1) > 0)
            reader.close()
            intercept[IllegalStateException](reader.readNextBatch())
            var row = 0
            for (batch <- batches; i <- 0 until batch.getRowCount) {
              checkItems(batch, i, row)
              if (ids.length > 1) {
                for ((name, start) <- Seq("1" -> 12, "100" -> 40, "0" -> 0, largeId.toString -> 50))
                  assert(batch.getVector(name).getObject(i) == java.lang.Long.valueOf(start + row))
                def value(name: String) = Option(batch.getVector(name).getObject(i)).map(_.toString).orNull
                assert(value("101") == Seq("a", null, "", "café", "longer than twelve")(row))
                assert(value("110") == Seq("[1,2]", null, "[]", "[1,2]", "[1,2]")(row))
                assert(value("111") == Seq("[1,null]", null, "[]", "[2]", "[3]")(row))
              }
              row += 1
            }
            assert(row == 5)
          }.get
        }
      }
    }
  }

  private def checkId(reader: MilvusLogicalReader, expected: Long): Unit =
    Using.resource(reader) { r =>
      Using.resource(r.readNextBatch()) { batch =>
        assert(batch.getVector(0).getObject(0) == java.lang.Long.valueOf(expected))
      }
    }

  test("relative group files inherit the pinned manifest filesystem") {
    val root = directory.resolve("roots")
    val settings = local(root.resolve("default")) ++ external(root.resolve("external"))
    Using.resource(new RootAllocator()) { alloc =>
      checkId(open(settings, segment, Array(100L), alloc), -1L)
      for (path <- segment +: literalKeys.map(_._1))
        checkId(open(settings, uri + path, Array(100L), alloc), 42L)
    }
  }

  test("qualified group files keep their sibling bucket with shorthand and canonical URIs") {
    val root = directory.resolve("roots")
    val primary = root.resolve("external")
    val sibling = directory.resolve("sibling")
    Files.createDirectories(sibling)
    val key = segment + "/_data/ids.parquet"
    Files.copy(primary.resolve(key), sibling.resolve("x.parquet"))
    val settings = local(root.resolve("default")) ++ external(primary) ++ Map(
      "extfs.other.address" -> "second", "extfs.other.bucket_name" -> "sibling",
      "extfs.other.storage_type" -> "local", "extfs.other.root_path" -> sibling.toString)
    Using.resource(new RootAllocator()) { alloc =>
      withProperties(settings) { props =>
        for (prefix <- Seq("p:/", "p:", "s3:/", "s3:", "s3://second/")) {
          val file = prefix + "sibling/x.parquet"
          val collision = primary.resolve(file)
          Files.createDirectories(collision.getParent)
          Files.copy(root.resolve("default").resolve(key), collision)
          val groups = MilvusStorageColumnGroups.createFromGroups(Array(Array("100")), Array(Array(file)), Array(Array(1L)))
          try {
            val reader = new MilvusStorageReader().openLogicalReader(groups, uri + segment, schema, Array(100L), props, alloc)
            checkId(reader, 42L)
            assert(MilvusStorageColumnGroups.files(groups, 0).head == file)
          } finally MilvusStorageColumnGroups.destroy(groups)
        }
      }
    }
  }

  test("TEXT uses partition-specific LOB files and preserves binary fields") {
    val root = directory.resolve("text")
    Using.resource(new RootAllocator()) { alloc =>
      for ((settings, prefix) <- Seq(external(root) -> uri, local(root) -> "");
           partition <- Seq("one", "two")) {
        Using.resource(open(settings, prefix + partition + "/segment", Array(108L, 109L), alloc)) { reader =>
          assert(reader.schema.getFields.get(0).getType == new ArrowType.Utf8())
          var row = 0
          Iterator.continually(reader.readNextBatch()).takeWhile(_ != null).foreach { batch =>
            Using.resource(batch) { b =>
              for (i <- 0 until b.getRowCount) {
                val text = Option(b.getVector(0).getObject(i)).map(_.toString).orNull
                assert(text == Seq("café", null, "", partition + " 世界")(row))
                val raw = b.getVector(1).getObject(i).asInstanceOf[Array[Byte]]
                assert(java.util.Arrays.equals(raw, Seq(Array[Byte](-1, 0), null, Array.emptyByteArray, Array[Byte](-128))(row)))
                row += 1
              }
            }
          }
          assert(row == 4)
        }
      }
    }
  }

  test("invalid input and read failures leave the same bridge usable") {
    val root = directory.resolve("errors")
    withGroups(local(root), segment) { (groups, props) =>
      Using.resource(new RootAllocator()) { alloc =>
        val bridge = new MilvusStorageReader()
        def open(ids: Array[Long], path: String = segment, bytes: Array[Byte] = schema) =
          bridge.openLogicalReader(groups, path, bytes, ids, props, alloc)
        intercept[IllegalArgumentException](open(Array.emptyLongArray))
        intercept[IllegalArgumentException](open(Array(100L), bytes = Array.emptyByteArray))
        intercept[MilvusStorageException](open(Array(100L), bytes = Array[Byte](-1)))
        for (ids <- Seq(Array(103L), Array(102L), Array(100L, 100L), Array(999L), Array(-1L)))
          intercept[MilvusStorageException](open(ids))
        val metadata = segment + "/_metadata"
        val manifest = metadata + "/manifest-1.avro"
        val invalidPaths = Seq("", "/", "///", uri + "///", metadata, metadata + "/", manifest, manifest + "/")
        for (id <- Seq(100L, 108L); path <- invalidPaths)
          intercept[MilvusStorageException](open(Array(id), path))
        Using.resource(open(Array(110L))) { reader =>
          intercept[MilvusStorageException](reader.readNextBatch())
        }
        Using.resource(open(Array(100L), segment + "/")) { reader =>
          Using.resource(reader.readNextBatch())(batch => assert(batch.getRowCount == 2))
        }
      }
    }
  }

  test("early close, cancellation and failed Arrow import release resources") {
    val settings = local(directory.resolve("mixed"))
    Using.resource(new RootAllocator()) { allocator =>
      val early = open(settings, segment, Array(102L), allocator)
      early.close()
      early.close()
      intercept[java.util.concurrent.CancellationException] {
        Using.resource(open(settings, segment, Array(102L), allocator)) { reader =>
          Using.resource(reader.readNextBatch()) { _ =>
            throw new java.util.concurrent.CancellationException()
          }
        }
      }
      assert(allocator.getAllocatedMemory == 0L)
      // The original slot fits, but Arrow cannot allocate the slot for the move.
      Using.resource(allocator.newChildAllocator("import", 0, 128)) { child =>
        withGroups(settings, segment) { (groups, props) =>
          val reader = new MilvusStorageReader().openLogicalReader(groups, segment, schema, Array(100L), props, child)
          Using.resource(reader) { r =>
            intercept[OutOfMemoryException](r.readNextBatch())
            child.setLimit(1024 * 1024)
            intercept[IllegalStateException](r.readNextBatch())
          }
        }
        assert(child.getAllocatedMemory == 0L)
      }
    }
  }

  test("schema mismatch after the move releases the exported batch exactly once") {
    Using.resource(new RootAllocator()) { alloc =>
      val declared = new Schema(Seq(Field.nullable("100", new ArrowType.Int(64, true))).asJava)
      Using.resource(VectorSchemaRoot.create(declared, alloc)) { source =>
        source.allocateNew()
        source.setRowCount(2)
        val data = source.getVector(0).getDataBuffer
        val refs = data.refCnt()
        val bridge = new MilvusStorageReader() {
          override def logicalReaderReadNext(handle: Long, array: Long): Boolean = {
            Data.exportVectorSchemaRoot(alloc, source, null, ArrowArray.wrap(array))
            assert(data.refCnt() > refs)
            true
          }
          override def logicalReaderDestroy(handle: Long): Unit = ()
        }
        // Arrow checks the child count after taking ownership of the array.
        val mismatch = new Schema(Seq.empty[Field].asJava)
        Using.resource(new MilvusLogicalReader(bridge, 1L, mismatch, alloc)) { reader =>
          intercept[IllegalStateException](reader.readNextBatch())
          assert(data.refCnt() == refs)
        }
        assert(data.refCnt() == refs)
      }
    }
  }

  test("a zero-row batch and an empty stream retain the declared schema") {
    Using.resource(new RootAllocator()) { alloc =>
      val declared = new Schema(Seq(Field.nullable("100", new ArrowType.Int(64, true))).asJava)
      // Physical readers reject zero-length file ranges. Exercise the importer
      // with a real Arrow C Data export followed by the JNI EOF signal.
      val bridge = new MilvusStorageReader() {
        private var emitted = false
        override def logicalReaderReadNext(handle: Long, array: Long): Boolean = {
          if (emitted) return false
          emitted = true
          Using.resource(VectorSchemaRoot.create(declared, alloc)) { empty =>
            empty.allocateNew()
            empty.setRowCount(0)
            Data.exportVectorSchemaRoot(alloc, empty, null, ArrowArray.wrap(array))
          }
          true
        }
        override def logicalReaderDestroy(handle: Long): Unit = ()
      }
      Using.resource(new MilvusLogicalReader(bridge, 1L, declared, alloc)) { reader =>
        Using.resource(reader.readNextBatch()) { batch =>
          assert(batch.getRowCount == 0)
          assert(batch.getSchema == declared)
        }
        assert(reader.readNextBatch() == null)
      }
      Using.resource(new MilvusLogicalReader(bridge, 2L, declared, alloc)) { reader =>
        assert(reader.schema == declared)
        assert(reader.readNextBatch() == null)
      }
    }
  }

  test("relative and qualified files preserve the endpoint regardless of property order") {
    val root = directory.resolve("roots")
    val settings = local(root.resolve("default")) ++ external(root.resolve("external"))
    Using.resource(new RootAllocator()) { alloc =>
      val hosts = Seq("endpoint", "[2001:db8::42]", "[2001:db8::42]:9000", "http:9000", "https:9443")
      // The same key in the other endpoint's bucket contains -1.
      val other = Map("extfs.other.address" -> "second", "extfs.other.bucket_name" -> "bucket",
        "extfs.other.storage_type" -> "local", "extfs.other.root_path" -> root.resolve("default").toString)
      for ((host, i) <- hosts.zipWithIndex; reverse <- Seq(false, true)) {
        val prefix = s"s3://$host/bucket/"
        val entries = settings.updated("extfs.source.address", s"http://$host").toSeq ++ other
        val props = scala.collection.immutable.ListMap.from(if (reverse) entries.reverse else entries)
        checkId(open(props, prefix + segment, Array(100L), alloc), 42L)
        for (path <- Seq(s"qualified-$i-$reverse", s"${prefix}qualified-$i-$reverse")) {
          pinIdFile(props, path, prefix + segment + "/_data/ids.parquet")
          checkId(open(props, path, Array(100L), alloc), 42L)
        }
      }
    }
  }
}
