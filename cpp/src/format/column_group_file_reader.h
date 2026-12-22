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

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <folly/CancellationToken.h>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/format/format_reader_cache.h"

namespace milvus_storage::api {

// One authorization scope per column group. Its tasks share immutable file
// state (including a dataset snapshot or open handle), never a mutable scan.
template <typename ReaderT>
class ColumnGroupFileReader final {
  using Cache = FormatReaderMetadataCache<ReaderT>;
  using Trait = typename ReaderT::MetaTrait;
  using FactoryResult = arrow::Result<std::shared_ptr<FormatReader>>;
  using Result = arrow::Result<std::shared_ptr<ReaderT>>;

  public:
  ColumnGroupFileReader(const std::shared_ptr<ColumnGroup>& group,
                        const std::shared_ptr<arrow::Schema>& schema,
                        const std::shared_ptr<const Properties>& properties,
                        const std::vector<std::string>& columns,
                        const KeyRetriever& key_retriever,
                        const MetadataCache& owner,
                        bool eager,
                        const std::string& predicate = "")
      : group_(group),
        schema_(schema),
        properties_(properties),
        columns_(columns),
        key_retriever_(key_retriever),
        predicate_(predicate) {
    if (owner.for_read(properties_, key_retriever_).enabled()) {
      cache_ = owner.get<ReaderT>();
      return;
    }

    // A shared-cache bypass normally opens the file directly. Only pin a
    // snapshot or a reusable authenticated handle within this column group.
    const bool enabled = GetValueNoError<bool>(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE);
    if constexpr (requires { Trait::needs_snapshot(*group); }) {
      if (Trait::needs_snapshot(*group)) {
        if (!owner.enabled() && enabled) {
          // Pin the dataset alone when the caller disables fragment caching.
          auto local = std::make_shared<Properties>(*properties_);
          (*local)[PROPERTY_READER_METADATA_CACHE_ENABLE] = false;
          properties_ = std::move(local);
        }
        cache_.reset(new Cache(/*reader_local=*/true));
      }
    } else if constexpr (requires { Trait::can_reuse_handle; }) {
      if (key_retriever_ && (eager || (owner.enabled() && enabled))) {
        cache_.reset(new Cache(/*reader_local=*/true));
      }
    }
  }

  Result open(size_t index) const {
    ARROW_RETURN_NOT_OK(check_index(index));
    const auto& file = group_->files[index];
    if (!use_cache(file)) {
      return finish_open(FormatReader::create(schema_, group_->format, file, properties_, columns_, key_retriever_),
                         predicate_);
    }
    return open_cached(file);
  }

  folly::SemiFuture<Result> open_async(size_t index, folly::CancellationToken cancellation) const {
    FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
    FOLLY_ARROW_RETURN_NOT_OK(check_index(index));
    const auto& file = group_->files[index];
    if (!use_cache(file)) {
      return FormatReader::create_async(schema_, group_->format, file, properties_, columns_, key_retriever_)
          .deferValue(
              [predicate = predicate_](FactoryResult&& result) { return finish_open(std::move(result), predicate); });
    }
    if constexpr (FormatReaderWithAsyncMetadata<ReaderT>) {
      return cache_
          ->get_or_open_async(Trait::cache_key(file, properties_),
                              [file, properties = properties_, key_retriever = key_retriever_] {
                                return Trait::load_metadata_async(file, properties, key_retriever);
                              })
          .deferValue([file, schema = schema_, columns = columns_, predicate = predicate_,
                       cancellation](typename Cache::MetadataResult&& result) -> folly::SemiFuture<Result> {
            FOLLY_ARROW_ASSIGN_OR_RAISE(auto metadata, std::move(result));
            FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
            return Trait::create_from_metadata_async(std::move(metadata), file, schema, columns, predicate);
          });
    }
    return folly::makeSemiFuture(open_cached(file));
  }

  private:
  Result open_cached(const ColumnGroupFile& file) const {
    ARROW_ASSIGN_OR_RAISE(auto metadata, cache_->get_or_open(Trait::cache_key(file, properties_), [&] {
      return Trait::load_metadata(file, properties_, key_retriever_);
    }));
    return Trait::create_from_metadata(std::move(metadata), file, schema_, columns_, predicate_);
  }

  bool use_cache(const ColumnGroupFile& file) const {
    if constexpr (requires { Trait::can_reuse_handle; }) {
      return cache_ && (!cache_->reader_local_ || Trait::can_reuse_handle(file));
    }
    return cache_ != nullptr;
  }

  static Result finish_open(FactoryResult result, const std::string& predicate) {
    ARROW_ASSIGN_OR_RAISE(auto reader, std::move(result));
    auto typed = std::dynamic_pointer_cast<ReaderT>(reader);
    if (!typed) {
      return arrow::Status::Invalid("Format factory returned an incompatible reader");
    }
    ARROW_RETURN_NOT_OK(typed->set_predicate(predicate));
    return typed;
  }

  arrow::Status check_index(size_t index) const {
    if (index >= group_->files.size()) {
      return arrow::Status::Invalid("Column group file index out of range: ", index, " >= ", group_->files.size());
    }
    return arrow::Status::OK();
  }

  std::shared_ptr<ColumnGroup> group_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<const Properties> properties_;
  std::vector<std::string> columns_;
  KeyRetriever key_retriever_;
  std::string predicate_;
  std::shared_ptr<Cache> cache_;
};

}  // namespace milvus_storage::api
