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

#include "internal.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/segment/segment_reader.h"

#include <filesystem>
#include <unordered_map>

namespace milvus_storage::api::logical {

arrow::Result<BatchStream> LogicalReader::Make(BatchStream reader, Plan plan) {
  if (!reader)
    return Status::Invalid("missing physical stream");
  auto physical = reader->schema();
  auto status = physical ? plan.Bind(*physical) : Status::Invalid("missing physical stream schema");
  if (!status.ok()) {
    (void)reader->Close();
    return status;
  }
  return BatchStream(new LogicalReader(std::move(reader), std::move(plan)));
}

Status LogicalReader::Close() {
  auto reader = std::move(reader_);
  return reader ? reader->Close() : Status::OK();
}

Status LogicalReader::ReadNext(std::shared_ptr<arrow::RecordBatch>* out) {
  out->reset();
  if (!reader_)
    return Status::Invalid("closed logical reader");
  if (!status_.ok() || eof_)
    return status_;

  auto next = reader_->Next();
  if (!next.ok())
    return status_ = next.status();
  auto batch = std::move(*next);
  if (!batch) {
    eof_ = true;
    return Status::OK();
  }

  auto assembled = Assemble(plan_, *batch, row_);
  if (!assembled.ok())
    return status_ = assembled.status();
  *out = std::move(*assembled);
  row_ += batch->num_rows();
  return Status::OK();
}

}  // namespace milvus_storage::api::logical

namespace milvus_storage::api {

arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> OpenLogicalReader(const std::shared_ptr<ColumnGroups>& groups,
                                                                           std::shared_ptr<const Properties> properties,
                                                                           std::string_view segment_base_path,
                                                                           std::string_view collection_schema,
                                                                           const std::vector<int64_t>& field_ids) {
  if (!groups || !properties)
    return arrow::Status::Invalid("missing snapshot or properties");
  std::unordered_map<std::string_view, size_t> counts;
  for (const auto& group : *groups) {
    if (!group)
      return arrow::Status::Invalid("null column group");
    for (const auto& name : group->columns) ++counts[name];
  }
  ARROW_ASSIGN_OR_RAISE(auto plan, logical::Compile(collection_schema, field_ids));
  for (const auto& field : plan.physical->fields()) {
    if (counts[field->name()] != 1)
      return arrow::Status::Invalid("missing or ambiguous source ", field->name());
  }

  const std::string path(segment_base_path);
  segment::SegmentReaderConfig config;
  config.properties = properties;
  if (!plan.text_ids.empty()) {
    ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(path));
    if (uri.key.find_first_not_of('/') == std::string::npos)
      return arrow::Status::Invalid("TEXT projection requires a segment base path");
    const auto lob_root = (std::filesystem::path(uri.key) / kLobPath).lexically_normal();
    for (auto id : plan.text_ids) {
      auto& lob = config.lob_columns[id];
      lob.field_id = id;
      lob.lob_base_path = (lob_root / std::to_string(id)).generic_string();
      lob.properties = properties;
    }
  }
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, path));
  ARROW_ASSIGN_OR_RAISE(auto physical, segment::SegmentReader::Create(fs, groups, plan.physical, {}, config));
  return logical::LogicalReader::Make(std::move(physical), std::move(plan));
}

}  // namespace milvus_storage::api
