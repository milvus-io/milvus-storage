package io.milvus.storage

import org.apache.arrow.c.{ArrowArray, Data}
import org.apache.arrow.memory.BufferAllocator
import org.apache.arrow.vector.VectorSchemaRoot
import org.apache.arrow.vector.types.pojo.Schema

object MilvusLogicalReader {
  // Logical opens borrow no state from a physical reader.
  private lazy val bridge = new MilvusStorageReader()

  /** Open a pinned projection. The caller owns the reader and all returned roots. */
  def open(columnGroups: Long, segmentBasePath: String, collectionSchema: Array[Byte],
      fieldIds: Array[Long], properties: MilvusStorageProperties, allocator: BufferAllocator): MilvusLogicalReader =
    bridge.openLogicalReader(columnGroups, segmentBasePath, collectionSchema, fieldIds, properties, allocator)
}

/** An owned logical batch reader. Close each returned root independently. */
final class MilvusLogicalReader private[storage] (
    bridge: MilvusStorageReader,
    private var handle: Long,
    val schema: Schema,
    allocator: BufferAllocator) extends AutoCloseable {

  /** Returns a fresh root, or null at EOF. A zero-row root is a valid batch.
   * Roots remain valid after advancing or closing the reader.
   * A failed native read or import closes the reader to prevent skipped rows.
   */
  def readNextBatch(): VectorSchemaRoot = synchronized {
    if (handle == 0L) throw new IllegalStateException("Logical reader is closed")
    val array = ArrowArray.allocateNew(allocator)
    try {
      if (!bridge.logicalReaderReadNext(handle, array.memoryAddress())) return null
      val root = VectorSchemaRoot.create(schema, allocator)
      try {
        // Arrow closes the wrapper on move. Retain the original slot so we
        // can release the native batch if import fails before that move.
        Data.importIntoVectorSchemaRoot(allocator, ArrowArray.wrap(array.memoryAddress()), root, null)
        root
      } catch {
        case failure: Throwable =>
          root.close()
          throw failure
      }
    } catch {
      case failure: Throwable =>
        close()
        throw failure
    } finally {
      try if (array.snapshot().release != 0L) array.release()
      finally array.close()
    }
  }

  private[storage] def stats: Array[Long] = synchronized {
    if (handle == 0L) throw new IllegalStateException("Logical reader is closed")
    bridge.recordBatchReaderStatsScala(handle)
  }

  override def close(): Unit = synchronized {
    if (handle != 0L) {
      bridge.logicalReaderDestroy(handle)
      handle = 0L
    }
  }
}
