// Copyright 2024 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <arrow/filesystem/filesystem.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <arrow/status.h>

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/format/format_reader.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/lob_column/lob_column_manager.h"
#include "milvus-storage/manifest.h"

namespace milvus_storage::segment {

// configuration for SegmentWriter
struct SegmentWriterConfig {
  // segment base path - this is where manifest and parquet data files are stored
  // e.g., "/data/partitions/segments/seg-001"
  // manifest: {segment_path}/_metadata/manifest-{version}.avro
  // data:     {segment_path}/_data/cg{N}_{uuid}.parquet
  std::string segment_path;

  // TEXT column field IDs and their configurations
  // Each LobColumnConfig has its own lob_base_path ({partition}/lobs/{field_id})
  // The caller (Go layer) is responsible for constructing the full path
  std::map<int64_t, lob_column::LobColumnConfig> lob_columns;

  // storage properties (filesystem config, compression, column group policy, etc.)
  // must include PROPERTY_WRITER_POLICY and PROPERTY_WRITER_FORMAT for ColumnGroupPolicy
  // see writer.h for available policy options:
  //   - LOON_COLUMN_GROUP_POLICY_SINGLE: all columns in one group
  //   - LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED: group by column name patterns
  //   - LOON_COLUMN_GROUP_POLICY_SIZE_BASED: group by column sizes
  std::shared_ptr<const api::Properties> properties = std::make_shared<const api::Properties>();

  // Default key retriever for historical LOB references in rewrite mode.
  KeyRetriever key_retriever = nullptr;
};

// output returned by SegmentWriter::Close()
// contains column groups (parquet metadata) and LOB file info
// the caller is responsible for committing these via Transaction
struct SegmentWriteOutput {
  // column groups containing parquet file metadata
  std::shared_ptr<api::ColumnGroups> column_groups;

  // LOB file metadata for TEXT columns
  std::vector<api::LobFileInfo> lob_files;

  // total number of rows written
  int64_t rows_written = 0;

  // Borrowed TEXT encoder counters, valid until the writer is destroyed.
  std::span<const LoonTextWriteSummary> text_summaries;
};

// legacy result (kept for backward compatibility with callers that manage Transaction externally)
struct SegmentWriterResult {
  // full path to the committed manifest file
  // format: {segment_path}/_metadata/manifest-{version}.avro
  std::string manifest_path;

  // committed version number
  int64_t committed_version = 0;

  // total number of rows written
  int64_t rows_written = 0;
};

// statistics for segment writer
struct SegmentWriterStats {
  int64_t total_rows = 0;             // total number of rows written
  int64_t total_bytes = 0;            // total bytes written (approximate)
  int64_t parquet_files_created = 0;  // number of parquet files created
  int64_t lob_files_created = 0;      // number of LOB files created
};

// SegmentWriter writes complete row data to storage
// - TEXT columns are stored in Vortex LOB files (via LobColumnManager)
// - Regular columns are stored in Parquet files (via PackedRecordBatchWriter)
// - Does NOT manage Transaction — caller is responsible for committing
//
// Usage:
//   auto writer = SegmentWriter::Create(fs, schema, config);
//   writer->Write(batch1);
//   writer->Write(batch2);
//   auto output = writer->Close();  // returns ColumnGroups + LobFileInfo, does NOT commit
//
//   // caller commits via Transaction:
//   auto txn = Transaction::Open(fs, segment_path, read_version, -1, ...);
//   txn->AppendFiles(*output.column_groups);
//   for (auto& lob : output.lob_files) txn->AddLobFile(lob);
//   auto version = txn->Commit();
//
// File layout after Close() + Transaction commit:
//   partition_path/
//   ├── {segment_id}/                          <- segment_path points here
//   │   ├── _metadata/
//   │   │   └── manifest-{version}.avro        <- manifest at segment level
//   │   └── _data/
//   │       └── cg{N}_{uuid}.parquet           <- parquet files for regular columns
//   └── lobs/
//       └── {field_id}/                        <- LobColumnConfig.lob_base_path points here
//           └── _data/
//               └── {uuid}.vx                  <- LOB files for TEXT columns (partition level)
//
// Thread safety: not thread-safe, use one writer per thread
class SegmentWriter {
  public:
  virtual ~SegmentWriter() = default;

  // create a SegmentWriter
  // schema: the original schema with TEXT columns as utf8() type
  // the writer will convert TEXT columns to binary() for storage
  static arrow::Result<std::unique_ptr<SegmentWriter>> Create(std::shared_ptr<arrow::fs::FileSystem> fs,
                                                              const std::shared_ptr<arrow::Schema>& schema,
                                                              const SegmentWriterConfig& config);

  // Write a batch matching GetInputSchema(), replacing LOB values with references.
  // Correct and retry only failures known to come from input prechecks (schema,
  // batch layout, LOB nullability or array validation). Decoding rewrite references
  // and validating the decoded values happen after these checks.
  // Once processing starts, the first failure from Write, Flush or Close persists
  // across all three calls. Call Abort() and start over, including when unsure
  // which stage failed. The status code alone cannot distinguish the stages.
  virtual arrow::Status Write(const std::shared_ptr<arrow::RecordBatch>& batch) = 0;

  // flush all buffered data to storage
  // this does not close the writer or commit the transaction
  // On failure, call Abort() without retrying.
  virtual arrow::Status Flush() = 0;

  // close the writer and return write output
  // returns SegmentWriteOutput containing:
  //   - column_groups: parquet file metadata
  //   - lob_files: LOB file metadata for TEXT columns
  //   - rows_written: total rows written
  //   - text_summaries: encoder counters by TEXT field ID
  // does NOT commit manifest — caller must use Transaction to commit
  // On failure, call Abort() without retrying or committing.
  virtual arrow::Result<SegmentWriteOutput> Close() = 0;

  // Stop writing without committing. Cleanup of uncommitted files is best effort.
  virtual arrow::Status Abort() = 0;

  // get the number of rows written so far
  virtual int64_t WrittenRows() const = 0;

  // get writer statistics
  virtual SegmentWriterStats GetStats() const = 0;

  // get the storage schema (TEXT columns converted to BINARY)
  virtual std::shared_ptr<arrow::Schema> GetStorageSchema() const = 0;

  // get the original schema
  virtual std::shared_ptr<arrow::Schema> GetOriginalSchema() const = 0;

  // Fields in rewrite mode receive binary LOB references instead of logical values.
  virtual std::shared_ptr<arrow::Schema> GetInputSchema() const { return GetOriginalSchema(); }

  // True after a successful Close() or Abort(). A failed writer can still
  // return false, so this cannot establish whether it is safe to retry.
  virtual bool IsClosed() const = 0;

  protected:
  SegmentWriter() = default;
};

}  // namespace milvus_storage::segment
