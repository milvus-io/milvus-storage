// Copyright 2023 Zilliz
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

#include <arrow/record_batch.h>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/properties.h"

namespace milvus_storage::api {

// Open an unfiltered sequential reader for one fixed V3 snapshot.
// Supply its column groups, storage properties, segment base path, serialized Milvus
// CollectionSchema and a nonempty ordered selection of unique top-level IDs.
// Every projection requires the nonempty segment directory from the pinned manifest.
// Use the same path and filesystem properties used to open that manifest.
// Relative segment paths use fs.*. External segments require a canonical URI
// such as s3://endpoint/bucket/segment and matching extfs.* properties.
// Relative group keys inherit the segment filesystem. For external segments,
// the exact normalized <segment-key>/_data/ prefix takes precedence over URI
// parsing. Use a full URI to select a file in another bucket.
// TEXT reads resolve inline and external values to UTF-8 using the sibling
// lobs/<field_id> directories.
// Request a struct array by parent ID. All siblings are read together.
// IDs 0 and 1 select RowID and Timestamp, including when absent from the
// collection schema. Include any hidden columns needed for filtering.
//
// Output fields use decimal IDs and struct members use short names.
// Members follow declaration order. The output schema has no custom metadata.
// Use CollectionSchema for names, vector kinds and dimensions. Vector
// payloads remain binary for connector-side decoding. Sparse vectors are
// supported only as top-level binary columns.
// Batches retain physical row order and positions. The schema bytes and ID
// selection are consumed synchronously and may be released after opening.
//
// The reader owns the physical stream. Batches may outlive Close().
// Intended for trusted Milvus snapshots. The reader binds the schema once
// and relies on SegmentReader for consistent batches and valid Arrow buffers.
// Milvus supplies values matching the declared nullability and vector widths.
// The reader does not enforce write-time limits or cap memory use.
// Diagnostic row numbers start at zero within the stream.
arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> OpenLogicalReader(const std::shared_ptr<ColumnGroups>& groups,
                                                                           std::shared_ptr<const Properties> properties,
                                                                           std::string_view segment_base_path,
                                                                           std::string_view collection_schema,
                                                                           const std::vector<int64_t>& field_ids);
}  // namespace milvus_storage::api
