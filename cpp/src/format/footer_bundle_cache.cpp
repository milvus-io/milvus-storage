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

#include <algorithm>
#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Promise.h>
#include <parquet/arrow/reader.h>

#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "milvus-storage/format/format_reader_cache.h"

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

ShardResult parse_shard_impl(const std::shared_ptr<arrow::Buffer>& bytes, int64_t expected_size) {
  if (!bytes || bytes->size() != expected_size) {
    return arrow::Status::IOError("Short footer bundle read");
  }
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
  auto result = parse_shard_impl(bytes, expected_size);
  if (!result.ok() && result.status().IsInvalid()) {
    // Memoize permanent format/schema/corruption errors so subsequent lookups skip
    // this shard in O(1) without re-downloading it, while transient IO errors remain retryable.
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

template <typename T>
struct AsyncReadCompletion {
  std::shared_ptr<arrow::io::RandomAccessFile> file;
  std::shared_ptr<arrow::ResizableBuffer> buf;
  arrow::Result<T> result;
};

folly::SemiFuture<ShardResult> read_shard_async(const api::FooterBundleInfo& bundle,
                                                const std::shared_ptr<const api::Properties>& properties) {
  return folly::makeSemiFuture().deferExValue(
      [bundle, properties](folly::Executor::KeepAlive<> executor, folly::Unit) -> folly::SemiFuture<ShardResult> {
        if (!executor || dynamic_cast<folly::InlineLikeExecutor*>(executor.get()) != nullptr) {
          return folly::makeSemiFuture(
              ShardResult(arrow::Status::Invalid("Footer bundle async reads require a non-inline Folly executor")));
        }
        auto input = open_shard_file(bundle, properties);
        if (!input.ok()) {
          return folly::makeSemiFuture(ShardResult(input.status()));
        }
        auto file = std::move(input).ValueUnsafe();
        if (auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get())) {
          auto maybe_buf = arrow::AllocateResizableBuffer(bundle.file_size, file->io_context().pool());
          if (!maybe_buf.ok()) {
            (void)file->Close();
            return folly::makeSemiFuture(ShardResult(maybe_buf.status()));
          }
          auto buf = std::shared_ptr<arrow::ResizableBuffer>(std::move(maybe_buf).ValueUnsafe());
          auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(async_file);
          auto read_future = talon_file ? talon_file->ReadExactAtAsync(0, bundle.file_size, buf->mutable_data())
                                        : async_file->ReadAtAsyncInto(0, bundle.file_size, buf->mutable_data());
          using Completion = AsyncReadCompletion<int64_t>;
          folly::Promise<Completion> promise;
          auto future = promise.getSemiFuture();
          read_future.AddCallback([promise = std::move(promise), file = std::move(file), buf = std::move(buf),
                                   executor = std::move(executor)](const arrow::Result<int64_t>& result) mutable {
            auto* exec = executor.get();
            exec->add([promise = std::move(promise), file = std::move(file), buf = std::move(buf), result,
                       keep_alive = std::move(executor)]() mutable {
              promise.setValue(Completion{std::move(file), std::move(buf), std::move(result)});
            });
          });
          return std::move(future).deferValue(
              [expected_size = bundle.file_size](Completion completion) mutable -> ShardResult {
                auto close_status = completion.file->Close();
                ARROW_RETURN_NOT_OK(completion.result.status());
                ARROW_RETURN_NOT_OK(close_status);
                if (*completion.result != expected_size) {
                  return arrow::Status::IOError("Short footer bundle read");
                }
                return parse_shard(completion.buf, expected_size);
              });
        }
        using Completion = AsyncReadCompletion<std::shared_ptr<arrow::Buffer>>;
        folly::Promise<Completion> promise;
        auto future = promise.getSemiFuture();
        auto read_future = file->ReadAsync(file->io_context(), 0, bundle.file_size);
        read_future.AddCallback([promise = std::move(promise), file = std::move(file), executor = std::move(executor)](
                                    const arrow::Result<std::shared_ptr<arrow::Buffer>>& result) mutable {
          auto* exec = executor.get();
          exec->add([promise = std::move(promise), file = std::move(file), result,
                     keep_alive = std::move(executor)]() mutable {
            promise.setValue(Completion{std::move(file), nullptr, std::move(result)});
          });
        });
        return std::move(future).deferValue(
            [expected_size = bundle.file_size](Completion completion) mutable -> ShardResult {
              auto close_status = completion.file->Close();
              ARROW_RETURN_NOT_OK(completion.result.status());
              ARROW_RETURN_NOT_OK(close_status);
              return parse_shard(*completion.result, expected_size);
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
  auto it = std::ranges::upper_bound(bundles, path, {}, &api::FooterBundleInfo::min_path);
  while (it != bundles.begin()) {
    --it;
    if (!it->path.empty() && !it->min_path.empty() && path <= it->max_path && it->file_size > 0 &&
        it->file_size <= footer_bundle::kMaxFullReadBytes) {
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
