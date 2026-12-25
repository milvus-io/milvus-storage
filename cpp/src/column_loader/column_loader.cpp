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

#include "milvus-storage/column_loader.h"

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <arrow/util/key_value_metadata.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/extend_status.h"

namespace milvus_storage::api {

namespace column_loader {

using SelectedColumnGroups = std::vector<std::vector<ColumnLoadInfo>>;
using GroupMap = std::unordered_map<std::string_view, size_t>;

static arrow::Result<GroupMap> index_groups(const ColumnGroups& groups) {
  GroupMap index;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!groups[i]) {
      return arrow::Status::Invalid("Missing column group at index ", i);
    }
    for (const auto& name : groups[i]->columns) {
      if (!index.emplace(name, i).second) {
        return arrow::Status::Invalid("Ambiguous manifest column ", name);
      }
    }
  }
  return index;
}

class Loader final : public ColumnLoader {
  public:
  Loader(std::shared_ptr<const Manifest> manifest,
         std::shared_ptr<arrow::Schema> schema,
         std::shared_ptr<const Properties> properties,
         KeyRetriever key_retriever)
      : manifest_(std::move(manifest)),
        schema_(std::move(schema)),
        properties_(std::move(properties)),
        key_retriever_(std::move(key_retriever)) {}

  arrow::Result<ColumnDiff> diff(const std::shared_ptr<const Manifest>& previous) const override {
    if (!manifest_) {
      return arrow::Status::Invalid("Missing target manifest");
    }
    const ColumnGroups empty;
    const auto& before = previous ? previous->columnGroups() : empty;
    const auto& after = manifest_->columnGroups();
    ARROW_ASSIGN_OR_RAISE(auto old, index_groups(before));
    ARROW_ASSIGN_OR_RAISE(auto current, index_groups(after));
    ColumnDiff changes;
    // A group can split or merge across manifests. Compare each old/new pair once.
    std::vector<std::pair<const ColumnGroup*, bool>> comparisons(before.size());
    for (const auto& group : after) {
      for (const auto& name : group->columns) {
        const auto it = old.find(name);
        if (it == old.end()) {
          changes.added.emplace_back(name);
          continue;
        }
        auto& [compared_with, replaced] = comparisons[it->second];
        if (compared_with != group.get()) {
          compared_with = group.get();
          const auto& files = before[it->second]->files;
          replaced =
              !std::equal(files.begin(), files.end(), group->files.begin(), group->files.end(),
                          [](const ColumnGroupFile& a, const ColumnGroupFile& b) {
                            return a.path == b.path && a.start_index == b.start_index && a.end_index == b.end_index;
                          });
        }
        if (replaced) {
          changes.replaced.emplace_back(name);
        }
      }
    }
    for (const auto& group : before) {
      for (const auto& name : group->columns) {
        if (!current.contains(name)) {
          changes.removed.emplace_back(name);
        }
      }
    }
    return changes;
  }

  arrow::Result<milvus::cachinglayer::LoadingResourceUsage> estimate(
      const std::vector<std::string>& needed_columns) const override {
    ARROW_ASSIGN_OR_RAISE(auto selected_groups, select_columns(needed_columns));
    milvus::cachinglayer::LoadingResourceUsage usage{};
    // This estimate currently supports only internal tables, where each path identifies one immutable file.
    // FIXME: For external tables, distinguish splits that share a path and read file footers
    // when the manifest lacks sufficient size hints.
    std::unordered_set<std::string_view> counted;
    for (const auto& group : selected_groups) {
      if (std::all_of(group.begin(), group.end(), [](const auto& column) { return column.lazy_load; })) {
        continue;
      }
      // Only opened metadata is resident. Query payloads, including vector
      // buffers, belong to their individual reads in the uncached path.
      for (const auto& file : manifest_->columnGroups()[group.front().column_group_index]->files) {
        if (!counted.emplace(file.path).second) {
          continue;
        }
        auto bytes = file.Get<int64_t>(kPropertyFooterSize);
        if (bytes <= 0) {
          bytes = file.Get<int64_t>(kPropertyFileSize);
        }
        if (bytes <= 0) {
          return arrow::Status::Invalid("Missing footer and file size for ", file.path);
        }
        if (bytes > std::numeric_limits<int64_t>::max() - usage.resident.memory_bytes) {
          return arrow::Status::CapacityError("Projected metadata size exceeds int64");
        }
        usage.resident.memory_bytes += bytes;
      }
    }
    return usage;
  }

  arrow::Result<LoadedColumns> load(const std::vector<std::string>& needed_columns) const override {
    return load_async(needed_columns, {}).get();
  }

  folly::SemiFuture<arrow::Result<LoadedColumns>> load_async(std::vector<std::string> needed_columns,
                                                             folly::CancellationToken cancellation) const override {
    return folly::makeSemiFuture().deferValue(
        [loader = *this, names = std::move(needed_columns),
         cancellation](folly::Unit) mutable -> folly::SemiFuture<arrow::Result<LoadedColumns>> {
          FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
          FOLLY_ARROW_ASSIGN_OR_RAISE(auto selected_groups, loader.select_columns(names));
          if (selected_groups.empty()) {
            return folly::makeSemiFuture(arrow::Result<LoadedColumns>(LoadedColumns{}));
          }
          auto groups = std::make_shared<ColumnGroups>(loader.manifest_->columnGroups());
          const auto projection = std::make_shared<std::vector<std::string>>(std::move(names));
          std::shared_ptr<Reader> reader = Reader::create(groups, loader.schema_, projection, loader.properties_);
          // Eager accessors can open encrypted footers during creation.
          if (loader.key_retriever_) {
            reader->set_keyretriever(loader.key_retriever_);
          }
          std::vector<folly::SemiFuture<arrow::Result<ColumnAccessor::GroupAccessors>>> opens;
          opens.reserve(selected_groups.size());
          for (const auto& group : selected_groups) {
            opens.emplace_back(ColumnAccessor::create_async(reader, group, loader.properties_, cancellation));
          }
          return folly::collectAll(std::move(opens))
              .deferValue([reader = std::move(reader), selected_groups = std::move(selected_groups),
                           cancellation](auto&& results) mutable -> arrow::Result<LoadedColumns> {
                ARROW_RETURN_NOT_OK(CheckAsyncResults(results));
                ARROW_RETURN_IF_CANCELLED(cancellation);
                LoadedColumns columns;
                for (size_t i = 0; i < results.size(); ++i) {
                  auto& group = selected_groups[i];
                  auto& accessors = *results[i].value();
                  for (size_t j = 0; j < group.size(); ++j) {
                    auto& column = group[j];
                    columns.emplace(column.field_id, LoadedColumn{reader, std::move(column.column_name),
                                                                  column.num_rows, false, std::move(accessors[j])});
                  }
                }
                return columns;
              });
        });
  }

  private:
  arrow::Result<SelectedColumnGroups> select_columns(const std::vector<std::string>& names) const {
    SelectedColumnGroups selected_groups;
    if (names.empty()) {
      return selected_groups;
    }
    if (!manifest_ || !schema_ || !properties_) {
      return arrow::Status::Invalid("Column load requires manifest, schema and properties");
    }
    const auto& groups = manifest_->columnGroups();
    ARROW_ASSIGN_OR_RAISE(auto index, index_groups(groups));
    ARROW_ASSIGN_OR_RAISE(auto lazy_column_group_enabled,
                          GetValue<bool>(properties_, PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED));
    std::unordered_set<int64_t> field_ids;
    // Preserve first-request order when reporting errors from multiple groups.
    std::unordered_map<size_t, size_t> group_positions;
    for (const auto& name : names) {
      const auto field = schema_->GetFieldByName(name);
      if (!field) {
        return arrow::Status::Invalid("Unknown or ambiguous logical column ", name);
      }
      const auto& meta = field->metadata();
      auto value = [&](const std::string& key, const std::string& fallback) -> arrow::Result<std::string> {
        return meta && meta->Contains(key) ? meta->Get(key) : arrow::Result<std::string>(fallback);
      };
      auto flag = [&](const char* key, bool fallback) -> arrow::Result<bool> {
        if (!meta || !meta->Contains(key)) {
          return fallback;
        }
        ARROW_ASSIGN_OR_RAISE(auto str, meta->Get(key));
        const auto [ok, enabled] = convert::convertFunc<bool>(str);
        if (!ok) {
          return arrow::Status::Invalid("Invalid ", key, " for column ", name);
        }
        return enabled;
      };
      ARROW_ASSIGN_OR_RAISE(auto field_id_text, value(ARROW_FIELD_ID_KEY, name));
      const auto [valid, field_id] = convert::convertFunc<int64_t>(field_id_text);
      if (!valid || field_id < 0 || !field_ids.emplace(field_id).second) {
        return arrow::Status::Invalid("Invalid or duplicate field id ", field_id_text);
      }
      const auto it = index.find(name);
      if (it == index.end()) {
        return arrow::Status::Invalid("Missing physical column ", name);
      }
      const auto [position, inserted] = group_positions.try_emplace(it->second, selected_groups.size());
      int64_t num_rows = 0;
      if (inserted) {
        for (const auto& file : groups[it->second]->files) {
          if (file.start_index < 0 || file.end_index <= file.start_index ||
              file.end_index - file.start_index > std::numeric_limits<int64_t>::max() - num_rows) {
            return arrow::Status::Invalid("Invalid row range in ", file.path);
          }
          num_rows += file.end_index - file.start_index;
        }
        selected_groups.emplace_back();
      } else {
        num_rows = selected_groups[position->second].front().num_rows;
      }

      ARROW_ASSIGN_OR_RAISE(auto vector, flag("is_vector", false));
      ARROW_ASSIGN_OR_RAISE(auto has_index, flag("has_index", false));
      ARROW_ASSIGN_OR_RAISE(auto preload, flag("preload", true));
      ARROW_ASSIGN_OR_RAISE(auto allow_lazy, flag("allow_lazy", true));
      const char* const warmup_key = !vector     ? PROPERTY_LOADER_WARMUP_SCALAR_FIELD
                                     : has_index ? PROPERTY_LOADER_WARMUP_VECTOR_FIELD
                                                 : PROPERTY_LOADER_WARMUP_VECTOR_INDEX;
      ARROW_ASSIGN_OR_RAISE(auto default_warmup, GetValue<std::string>(properties_, warmup_key));
      ARROW_ASSIGN_OR_RAISE(auto warmup, value("warmup", default_warmup));
      if (warmup != "disable" && warmup != "sync" && warmup != "async") {
        return arrow::Status::Invalid("Invalid warmup for column ", name);
      }
      // Keep the field contract valid even before local cell materialization
      // is enabled. The uncached reader never advertises an mmap allocation.
      ARROW_RETURN_NOT_OK(flag("mmap", false).status());
      const bool lazy_load = lazy_column_group_enabled && allow_lazy && (!preload || warmup == "disable");
      selected_groups[position->second].push_back(
          {field_id, name, static_cast<int64_t>(it->second), num_rows, lazy_load});
    }
    return selected_groups;
  }

  const std::shared_ptr<const Manifest> manifest_;
  const std::shared_ptr<arrow::Schema> schema_;
  const std::shared_ptr<const Properties> properties_;
  const KeyRetriever key_retriever_;
};

}  // namespace column_loader

std::unique_ptr<ColumnLoader> ColumnLoader::create(const std::shared_ptr<const Manifest>& manifest,
                                                   const std::shared_ptr<arrow::Schema>& schema,
                                                   std::shared_ptr<const Properties> properties,
                                                   KeyRetriever key_retriever) {
  return std::make_unique<column_loader::Loader>(manifest, schema, std::move(properties), std::move(key_retriever));
}

}  // namespace milvus_storage::api
