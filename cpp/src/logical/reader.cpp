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

#include <arrow/util/uri.h>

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

static bool HasSchemePrefix(std::string_view path) {
  const auto sep = path.find("://");
  return sep != std::string_view::npos && arrow::util::IsValidUriScheme(path.substr(0, sep));
}

static arrow::Result<std::string> StorageUriPrefix(const std::string& path, const StorageUri& uri) {
  // Reuse scheme://authority/bucket/ verbatim. Rebuilding the authority can
  // drop IPv6 brackets or mistake a host like http:9000 for a URL.
  const auto authority_end = path.find('/', uri.scheme.size() + 3);
  if (!HasSchemePrefix(path) || authority_end == std::string::npos)
    return arrow::Status::Invalid("expected scheme://authority/bucket/segment");
  const auto bucket_end = path.find_first_of("/?#", authority_end + 1);
  if (bucket_end == std::string::npos || path[bucket_end] != '/' ||
      arrow::util::UriUnescape(path.substr(authority_end + 1, bucket_end - authority_end - 1)) != uri.bucket_name)
    return arrow::Status::Invalid("expected a bucket followed by a segment path");
  return path.substr(0, bucket_end + 1);
}

// Manifest import already expanded keys relative to the segment. Restore
// only the filesystem identity, without changing the caller's snapshot.
static arrow::Result<std::shared_ptr<ColumnGroups>> ResolveGroupFiles(const std::shared_ptr<ColumnGroups>& groups,
                                                                      const std::string& path,
                                                                      const StorageUri& uri,
                                                                      const std::filesystem::path& segment_key) {
  if (uri.IsRelativeUri())
    return groups;

  ARROW_ASSIGN_OR_RAISE(auto prefix, StorageUriPrefix(path, uri));
  const auto data_prefix = (segment_key / kDataPath).generic_string();
  auto sources = std::make_shared<ColumnGroups>(copy_column_groups(*groups));
  for (const auto& group : *sources) {
    for (auto& file : group->files) {
      if (file.path.empty())
        return arrow::Status::Invalid("empty column group file path");

      // An expanded segment key can contain a literal colon. Elsewhere honor
      // the physical reader's URI forms, including scheme:/bucket/key.
      if (!file.path.starts_with(data_prefix)) {
        ARROW_ASSIGN_OR_RAISE(auto source, StorageUri::Parse(file.path));
        if (source.IsAbsoluteUri())
          continue;
      }
      file.path = prefix + arrow::util::UriEscape(file.path);
    }
  }
  return sources;
}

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
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(path));
  if (uri.key.find_first_not_of('/') == std::string::npos)
    return arrow::Status::Invalid("segment base path is required");

  auto key = std::filesystem::path(uri.key).lexically_normal();
  if (!key.has_filename())
    key = key.parent_path();
  if (key.filename() == kMetadataDir ||
      (key.parent_path().filename() == kMetadataDir && key.filename().string().starts_with(kManifestFileNamePrefix) &&
       key.extension() == kManifestFileNameSuffix))
    return arrow::Status::Invalid("expected segment directory, got manifest metadata path");

  ARROW_ASSIGN_OR_RAISE(auto sources, ResolveGroupFiles(groups, path, uri, key));

  segment::SegmentReaderConfig config;
  config.properties = properties;
  for (auto id : plan.text_ids) {
    auto& lob = config.lob_columns[id];
    lob.field_id = id;
    lob.lob_base_path = (key / kLobPath / std::to_string(id)).lexically_normal().generic_string();
    lob.properties = properties;
  }
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, path));
  ARROW_ASSIGN_OR_RAISE(auto physical, segment::SegmentReader::Create(fs, sources, plan.physical, {}, config));
  return logical::LogicalReader::Make(std::move(physical), std::move(plan));
}

}  // namespace milvus_storage::api
