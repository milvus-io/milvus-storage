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

#include "footer_bundle_internal.h"

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <parquet/arrow/reader.h>

#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/parquet/folly_arrow_executor.h"

namespace milvus_storage {

struct FooterBundleShard {
  arrow::Status permanent_error = arrow::Status::OK();
  std::mutex mutex;
  std::unordered_map<std::string, FooterBytes> entries;

  arrow::Result<FooterBytes> take(const std::string& path) {
    if (!permanent_error.ok()) {
      return permanent_error;
    }
    std::lock_guard lock(mutex);
    auto entry = entries.extract(path);
    if (entry.empty()) {
      return arrow::Status::KeyError("Footer bundle has no entry for ", path);
    }
    return std::move(entry.mapped());
  }
};

class FooterBundleCache : public detail::SingleFlightCache<std::shared_ptr<FooterBundleShard>> {};

MetadataCache::MetadataCache(bool enabled) : enabled_(enabled) {
  if (enabled) {
    state_->footer_bundles = std::make_shared<FooterBundleCache>();
  }
}

namespace {
using ShardResult = arrow::Result<std::shared_ptr<FooterBundleShard>>;

arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> open_shard_file(
    const api::FooterBundleInfo& bundle, const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, bundle.path));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(bundle.path));
  arrow::fs::FileInfo info(uri.key, arrow::fs::FileType::File);
  info.set_size(bundle.file_size);
  return fs->OpenInputFile(info);
}

ShardResult parse_shard_impl(const std::shared_ptr<arrow::Buffer>& bytes) {
  std::unique_ptr<::parquet::arrow::FileReader> reader;
  ARROW_RETURN_NOT_OK(::parquet::arrow::OpenFile(std::make_shared<arrow::io::BufferReader>(bytes),
                                                 arrow::default_memory_pool(), &reader));
  auto kv = reader->parquet_reader()->metadata()->key_value_metadata();
  if (!kv || kv->Get(footer_bundle::kVersionKey).ValueOr("") != "1" ||
      kv->Get(footer_bundle::kEncodingKey).ValueOr("") != footer_bundle::kEncoding) {
    return arrow::Status::Invalid("Unsupported footer bundle version or encoding");
  }
  std::shared_ptr<arrow::Schema> schema;
  ARROW_RETURN_NOT_OK(reader->GetSchema(&schema));
  if (!schema->Equals(*footer_bundle::schema())) {
    return arrow::Status::Invalid("Unexpected footer bundle schema");
  }
  auto shard = std::make_shared<FooterBundleShard>();
  std::unique_ptr<arrow::RecordBatchReader> batches;
  ARROW_RETURN_NOT_OK(reader->GetRecordBatchReader(&batches));
  for (auto maybe_batch : *batches) {
    ARROW_ASSIGN_OR_RAISE(auto batch, std::move(maybe_batch));
    for (const auto& column : batch->columns()) {
      if (column->null_count()) {
        return arrow::Status::Invalid("Null footer bundle entry");
      }
    }
    const auto& paths = static_cast<const arrow::StringArray&>(*batch->column(0));
    const auto& sizes = static_cast<const arrow::UInt64Array&>(*batch->column(1));
    const auto& tails = static_cast<const arrow::BinaryArray&>(*batch->column(2));
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
      if (!shard->entries.emplace(paths.GetString(i), FooterBytes{sizes.Value(i), tails.GetString(i)}).second) {
        return arrow::Status::Invalid("Duplicate footer bundle path");
      }
    }
  }
  return shard;
}

ShardResult parse_shard(const std::shared_ptr<arrow::Buffer>& bytes, int64_t expected_size) {
  if (!bytes || bytes->size() != expected_size) {
    return arrow::Status::IOError("Short footer bundle read");
  }
  auto result = parse_shard_impl(bytes);
  if (!result.ok() && !result.status().IsOutOfMemory()) {
    // bytes is completely in memory, so any non-OOM parse, decompression, or validation
    // error is permanent. Memoize it on a tombstone shard so subsequent lookups skip this
    // shard in O(1), while real transport/storage errors and short reads remain retryable.
    auto invalid_shard = std::make_shared<FooterBundleShard>();
    invalid_shard->permanent_error = result.status();
    return invalid_shard;
  }
  return result;
}

ShardResult read_shard(const api::FooterBundleInfo& bundle, const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto input, open_shard_file(bundle, properties));
  auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(input.get());
  auto bytes = talon_file ? talon_file->ReadExact(0, bundle.file_size) : input->ReadAt(0, bundle.file_size);
  auto close_status = input->Close();
  ARROW_RETURN_NOT_OK(bytes.status());
  ARROW_RETURN_NOT_OK(close_status);
  return parse_shard(*bytes, bundle.file_size);
}

folly::SemiFuture<ShardResult> read_shard_async(const api::FooterBundleInfo& bundle,
                                                const std::shared_ptr<const api::Properties>& properties) {
  return folly::makeSemiFuture().deferExValue(
      [bundle, properties](folly::Executor::KeepAlive<> executor, folly::Unit) -> folly::SemiFuture<ShardResult> {
        auto arrow_executor_res = parquet::MakeFollyArrowExecutor(std::move(executor));
        if (!arrow_executor_res.ok()) {
          return folly::makeSemiFuture(ShardResult(arrow_executor_res.status()));
        }
        auto arrow_executor = std::move(arrow_executor_res).ValueUnsafe();
        auto input = open_shard_file(bundle, properties);
        if (!input.ok()) {
          return folly::makeSemiFuture(ShardResult(input.status()));
        }
        auto file = std::move(input).ValueUnsafe();
        auto read_future = footer_bundle::read_range_async(file, 0, bundle.file_size, arrow_executor);
        return footer_bundle::bridge_arrow_future(std::move(read_future), std::move(arrow_executor))
            .deferValue([file = std::move(file), expected_size = bundle.file_size](
                            arrow::Result<std::shared_ptr<arrow::Buffer>> bytes) mutable -> ShardResult {
              auto close_status = file->Close();
              ARROW_RETURN_NOT_OK(bytes.status());
              ARROW_RETURN_NOT_OK(close_status);
              return parse_shard(*bytes, expected_size);
            });
      });
}

arrow::Result<std::string> shard_key(const api::FooterBundleInfo& bundle,
                                     const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto config, FilesystemCache::resolve_config(properties, bundle.path));
  return fmt::format("{}:{}:{}", config.GetCacheKey(), bundle.file_size, bundle.path);
}

}  // namespace

std::vector<api::FooterBundleInfo> MetadataCache::matching_bundles(
    const std::vector<api::FooterBundleInfo>& bundles,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties) {
  std::vector<api::FooterBundleInfo> result;
  if (bundles.empty() || !properties || !api::GetValueNoError<bool>(properties, PROPERTY_READER_FOOTER_BUNDLE_ENABLE)) {
    return result;
  }
  for (auto it = bundles.rbegin(); it != bundles.rend(); ++it) {
    if (!it->path.empty() && !it->min_path.empty() && it->min_path <= path && path <= it->max_path &&
        it->file_size > 0 && it->file_size <= footer_bundle::kMaxFullReadBytes) {
      result.push_back(*it);
    }
  }
  return result;
}

arrow::Result<FooterBytes> MetadataCache::take_footer(const api::FooterBundleInfo& bundle,
                                                      const std::string& path,
                                                      const std::shared_ptr<const api::Properties>& properties) const {
  ARROW_ASSIGN_OR_RAISE(auto key, shard_key(bundle, properties));
  ARROW_ASSIGN_OR_RAISE(auto shard,
                        state_->footer_bundles->get_or_open(key, [&] { return read_shard(bundle, properties); }));
  return shard->take(path);
}

folly::SemiFuture<arrow::Result<FooterBytes>> MetadataCache::take_footer_async(
    const api::FooterBundleInfo& bundle,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties) const {
  auto key = shard_key(bundle, properties);
  if (!key.ok()) {
    return folly::makeSemiFuture(arrow::Result<FooterBytes>(key.status()));
  }
  return state_->footer_bundles
      ->get_or_open_async(*key, [bundle, properties] { return read_shard_async(bundle, properties); })
      .deferValue([path](ShardResult shard) -> arrow::Result<FooterBytes> {
        ARROW_RETURN_NOT_OK(shard.status());
        return (*shard)->take(path);
      });
}
}  // namespace milvus_storage
