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

#include <arrow/c/bridge.h>

#include "milvus-storage/ffi_internal/bridge.h"
#include "milvus-storage/ffi_internal/result.h"
#include "milvus-storage/logical_reader.h"

using namespace milvus_storage;
using namespace milvus_storage::api;

LoonFFIResult loon_logical_reader_open(const LoonColumnGroups* column_groups,
                                       const LoonProperties* properties,
                                       const char* segment_base_path,
                                       const char* collection_schema,
                                       size_t schema_size,
                                       const int64_t* field_ids,
                                       size_t num_field_ids,
                                       struct ArrowArrayStream* out_stream) {
  if (out_stream)
    *out_stream = {};
  if (!column_groups || !properties || !segment_base_path || !collection_schema || !schema_size || !field_ids ||
      !num_field_ids || !out_stream) {
    RETURN_ERROR(LOON_INVALID_ARGS,
                 "Expected groups, properties, segment directory, schema bytes, field IDs and output");
  }
  try {
    std::shared_ptr<const Properties> props;
    if (auto error = ConvertFFIProperties(props, properties)) {
      RETURN_ERROR(LOON_INVALID_PROPERTIES, *error);
    }
    auto groups = std::make_shared<ColumnGroups>();
    auto status = column_groups_import(column_groups, groups.get());
    RETURN_ARROW_ERROR_IF(status, LOON_LOGICAL_ERROR, status.ToString());

    auto reader =
        OpenLogicalReader(groups, std::move(props), segment_base_path, std::string_view(collection_schema, schema_size),
                          std::vector<int64_t>(field_ids, field_ids + num_field_ids));
    RETURN_ARROW_ERROR_IF(reader.status(), LOON_ARROW_ERROR, reader.status().ToString());
    // Publish the stream only after Arrow has initialized its private data.
    ArrowArrayStream stream{};
    status = arrow::ExportRecordBatchReader(*reader, &stream);
    RETURN_ARROW_ERROR_IF(status, LOON_ARROW_ERROR, status.ToString());
    *out_stream = stream;
    RETURN_SUCCESS();
  } catch (const std::exception& e) {
    RETURN_EXCEPTION(e.what());
  }
}
