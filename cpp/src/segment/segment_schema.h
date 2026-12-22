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

#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>

#include <charconv>
#include <map>
#include <optional>
#include <unordered_map>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/lob_column/lob_column_manager.h"

namespace milvus_storage::segment {

// Explicit IDs are always validated. Numeric names are a fallback only for
// configured LOB IDs, so ordinary names like "1" and "01" can coexist.
inline arrow::Result<std::optional<int64_t>> TryExtractFieldId(
    const std::shared_ptr<arrow::Field>& field, const std::map<int64_t, lob_column::LobColumnConfig>& lob_columns) {
  const auto& metadata = field->metadata();
  const bool explicit_id = metadata && metadata->Contains(ARROW_FIELD_ID_KEY);
  std::string text;
  if (explicit_id) {
    ARROW_ASSIGN_OR_RAISE(text, metadata->Get(ARROW_FIELD_ID_KEY));
  } else if (lob_columns.empty()) {
    return std::nullopt;
  } else {
    text = field->name();
  }
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
    if (explicit_id) {
      return arrow::Status::Invalid("invalid field_id for field ", field->name());
    }
    return std::nullopt;
  }
  int64_t id;
  const auto* end = text.data() + text.size();
  auto [ptr, ec] = std::from_chars(text.data(), end, id);
  if (ec != std::errc{} || ptr != end) {
    if (explicit_id) {
      return arrow::Status::Invalid("invalid field_id for field ", field->name());
    }
    return std::nullopt;
  }
  if (!explicit_id && !lob_columns.contains(id)) {
    return std::nullopt;
  }
  return id;
}

using FieldIndex = std::unordered_map<int64_t, int>;

inline arrow::Result<FieldIndex> IndexSegmentFields(const arrow::Schema& schema,
                                                    const std::map<int64_t, lob_column::LobColumnConfig>& lob_columns) {
  FieldIndex indices;
  for (int i = 0; i < schema.num_fields(); ++i) {
    ARROW_ASSIGN_OR_RAISE(auto id, TryExtractFieldId(schema.field(i), lob_columns));
    if (id && !indices.emplace(*id, i).second) {
      return arrow::Status::Invalid("duplicate field_id: ", *id);
    }
  }
  return indices;
}

inline arrow::Result<lob_column::LobDataType> GetLobDataType(const arrow::Schema& schema,
                                                             const FieldIndex& indices,
                                                             int64_t id) {
  auto it = indices.find(id);
  if (id < 0 || it == indices.end()) {
    return arrow::Status::Invalid("no matching LOB field for field_id: ", id);
  }
  switch (schema.field(it->second)->type()->id()) {
    case arrow::Type::STRING:
      return lob_column::LobDataType::kText;
    case arrow::Type::BINARY:
      return lob_column::LobDataType::kBinary;
    default:
      return arrow::Status::Invalid("LOB field must have string or binary type for field_id: ", id);
  }
}

// Keyed by the position in the schema, so writes are processed in input order.
using LobColumnIndices = std::map<int, int64_t>;

inline arrow::Result<LobColumnIndices> ValidateLobColumns(
    const arrow::Schema& schema, const std::map<int64_t, lob_column::LobColumnConfig>& lob_columns) {
  ARROW_ASSIGN_OR_RAISE(auto indices, IndexSegmentFields(schema, lob_columns));
  LobColumnIndices columns;
  for (const auto& [id, config] : lob_columns) {
    ARROW_ASSIGN_OR_RAISE(auto type, GetLobDataType(schema, indices, id));
    if (config.field_id != id || config.data_type != type) {
      return arrow::Status::Invalid("LOB configuration does not match schema for field_id: ", id);
    }
    columns.emplace(indices.at(id), id);
  }
  return columns;
}

inline std::shared_ptr<arrow::Field> LobStorageField(const std::shared_ptr<arrow::Field>& field) {
  return arrow::field(field->name(), arrow::binary(), field->nullable(),
                      field->metadata() ? field->metadata()->Copy() : nullptr);
}

}  // namespace milvus_storage::segment
