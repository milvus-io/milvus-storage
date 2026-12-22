// Copyright 2026 Zilliz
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

#include "milvus-storage/ffi_c.h"
#include "segment/segment_schema.h"

namespace milvus_storage::segment {

inline arrow::Status ConvertLobColumns(const arrow::Schema& schema,
                                       const LoonLobColumnConfig* columns,
                                       size_t count,
                                       bool for_write,
                                       const std::shared_ptr<const api::Properties>& properties,
                                       std::map<int64_t, lob_column::LobColumnConfig>& output) {
  if (count > 0 && !columns) {
    return arrow::Status::Invalid("lob_columns is required when num_lob_columns > 0");
  }
  for (size_t i = 0; i < count; ++i) {
    const auto& tc = columns[i];
    lob_column::LobColumnConfig config;
    config.field_id = tc.field_id;
    if (tc.lob_base_path) {
      config.lob_base_path = tc.lob_base_path;
    }
    if (for_write) {
      config.inline_threshold = tc.inline_threshold > 0 ? tc.inline_threshold : 256;
      config.max_lob_file_bytes = tc.max_lob_file_bytes > 0 ? tc.max_lob_file_bytes : 64 * 1024 * 1024;
      config.flush_threshold_bytes = tc.flush_threshold_bytes > 0 ? tc.flush_threshold_bytes : 16 * 1024 * 1024;
      config.rewrite_mode = tc.rewrite_mode;
    }
    config.properties = properties;
    if (!output.emplace(tc.field_id, std::move(config)).second) {
      return arrow::Status::Invalid("duplicate LOB field_id: ", tc.field_id);
    }
  }
  ARROW_ASSIGN_OR_RAISE(auto indices, IndexSegmentFields(schema, output));
  for (auto& [id, config] : output) {
    ARROW_ASSIGN_OR_RAISE(config.data_type, GetLobDataType(schema, indices, id));
  }
  return arrow::Status::OK();
}

}  // namespace milvus_storage::segment
