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
#include <deque>
#include <filesystem>
#include <optional>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/interfaces.h>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <folly/ScopeGuard.h>
#include <folly/futures/Future.h>
#include <parquet/arrow/writer.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/common/log.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/thread_pool.h"

namespace milvus_storage {
namespace {

struct BundleRowGroup {
  arrow::StringBuilder paths;
  arrow::UInt64Builder sizes;
  arrow::BinaryBuilder tails;
  uint64_t byte_count = 0;
  uint64_t first_path_size = 0;
  uint64_t last_path_size = 0;

  arrow::Status append(const std::string& path, const FooterBytes& footer) {
    if (paths.length() == 0) {
      first_path_size = path.size();
    }
    last_path_size = path.size();
    ARROW_RETURN_NOT_OK(paths.Append(path));
    ARROW_RETURN_NOT_OK(sizes.Append(footer.file_size));
    ARROW_RETURN_NOT_OK(tails.Append(footer.bytes));
    byte_count += footer.bytes.size();
    return arrow::Status::OK();
  }

  arrow::Status flush(::parquet::arrow::FileWriter& writer) {
    auto count = paths.length();
    ARROW_ASSIGN_OR_RAISE(auto path, paths.Finish());
    ARROW_ASSIGN_OR_RAISE(auto size, sizes.Finish());
    ARROW_ASSIGN_OR_RAISE(auto tail, tails.Finish());
    byte_count = 0;
    first_path_size = 0;
    last_path_size = 0;
    return writer.WriteTable(*arrow::Table::Make(footer_bundle::schema(), {path, size, tail}), count);
  }
};

struct BundleWriter {
  std::shared_ptr<arrow::io::OutputStream> sink;
  std::unique_ptr<::parquet::arrow::FileWriter> writer;
  api::FooterBundleInfo info;
  int64_t last_tell = 0;
  uint64_t max_rg_bytes = 0;
  uint64_t num_row_groups = 0;
  uint64_t path_stats_bytes = 0;
  bool finalized = false;

  void abort() noexcept {
    if (sink && !finalized && !sink->closed()) {
      (void)sink->Abort();
    }
    writer.reset();
    sink.reset();
  }

  ~BundleWriter() { abort(); }

  BundleWriter() = default;
  BundleWriter(BundleWriter&& other) noexcept
      : sink(std::move(other.sink)),
        writer(std::move(other.writer)),
        info(std::move(other.info)),
        last_tell(other.last_tell),
        max_rg_bytes(other.max_rg_bytes),
        num_row_groups(other.num_row_groups),
        path_stats_bytes(other.path_stats_bytes),
        finalized(other.finalized) {
    other.finalized = true;
  }
  BundleWriter& operator=(BundleWriter&& other) noexcept {
    if (this != &other) {
      abort();
      sink = std::move(other.sink);
      writer = std::move(other.writer);
      info = std::move(other.info);
      last_tell = other.last_tell;
      max_rg_bytes = other.max_rg_bytes;
      num_row_groups = other.num_row_groups;
      path_stats_bytes = other.path_stats_bytes;
      finalized = other.finalized;
      other.finalized = true;
    }
    return *this;
  }
  BundleWriter(const BundleWriter&) = delete;
  BundleWriter& operator=(const BundleWriter&) = delete;
};

arrow::Result<BundleWriter> open_bundle_writer(const std::string& base_path,
                                               const std::string& first_path,
                                               const std::shared_ptr<const api::Properties>& properties,
                                               const FooterBundleBuildOptions& options) {
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, base_path));
  ARROW_ASSIGN_OR_RAISE(auto base, StorageUri::Parse(base_path));
  auto dir = get_manifest_path(base.key);
  if (IsLocalFileSystem(fs)) {
    ARROW_RETURN_NOT_OK(fs->CreateDir(dir));
  }
  auto uuid = boost::uuids::to_string(boost::uuids::random_generator()());
  auto key = (std::filesystem::path(dir) / ("footers-" + uuid + ".parquet")).string();

  BundleWriter out;
  if (base.IsAbsoluteUri()) {
    base.key = key;
    ARROW_ASSIGN_OR_RAISE(out.info.path, StorageUri::Make(base));
  } else {
    out.info.path = key;
  }
  out.info.min_path = first_path;
  ARROW_ASSIGN_OR_RAISE(out.sink, fs->OpenOutputStream(key));
  auto props = ::parquet::WriterProperties::Builder()
                   .compression(::parquet::Compression::ZSTD)
                   ->compression_level(3)
                   ->disable_dictionary()
                   ->data_pagesize(std::clamp<uint64_t>(options.row_group_bytes, 1024 * 1024, INT64_MAX))
                   ->max_row_group_length(INT64_MAX)
                   ->disable_statistics()
                   ->enable_statistics("path")
                   ->max_statistics_size(SIZE_MAX)
                   ->build();
  ARROW_ASSIGN_OR_RAISE(out.writer, ::parquet::arrow::FileWriter::Open(*footer_bundle::schema(),
                                                                       arrow::default_memory_pool(), out.sink, props));
  ARROW_RETURN_NOT_OK(out.writer->AddKeyValueMetadata(arrow::key_value_metadata(
      {footer_bundle::kVersionKey, footer_bundle::kEncodingKey}, {"1", footer_bundle::kEncoding})));
  ARROW_ASSIGN_OR_RAISE(out.last_tell, out.sink->Tell());
  return out;
}

struct FileEntry {
  std::string path;
  uint64_t file_size = 0;
  uint64_t footer_size = 0;
};

arrow::Status build_group(const std::string& base_path,
                          api::ColumnGroup& group,
                          const std::shared_ptr<const api::Properties>& properties,
                          const FooterBundleBuildOptions& options) {
  // Sort and deduplicate paths, keeping known file sizes for head-skipping and backfilling after writing.
  std::vector<FileEntry> entries;
  entries.reserve(group.files.size());
  for (const auto& file : group.files) {
    entries.push_back({file.path, file.Get<uint64_t>(api::kPropertyFileSize), 0});
  }
  std::ranges::sort(entries, {}, &FileEntry::path);
  size_t unique_count = 0;
  for (auto& entry : entries) {
    if (unique_count > 0 && entries[unique_count - 1].path == entry.path) {
      if (!entries[unique_count - 1].file_size) {
        entries[unique_count - 1].file_size = entry.file_size;
      }
      continue;
    }
    if (unique_count != static_cast<size_t>(&entry - entries.data())) {
      entries[unique_count] = std::move(entry);
    }
    ++unique_count;
  }
  entries.resize(unique_count);

  const auto parallelism = std::min<size_t>(std::max<size_t>(options.parallelism, 1), entries.size());
  std::shared_ptr<folly::Executor> pool;
  std::deque<folly::Future<arrow::Result<FooterBytes>>> window;
  size_t next_launch = 0;

  auto launch = [&](size_t idx) {
    const auto& entry = entries[idx];
    return parquet::ParquetFormatReader::MetaTrait::extract_footer_async(
               entry.path, properties, options.max_single_footer_bytes, entry.file_size)
        .via(pool.get());
  };

  if (parallelism > 1) {
    pool = ThreadPoolHolder::GetThreadPool(parallelism);
    for (; next_launch < parallelism; ++next_launch) {
      window.push_back(launch(next_launch));
    }
  }

  auto drain_window = folly::makeGuard([&]() noexcept {
    while (!window.empty()) {
      auto future = std::move(window.front());
      window.pop_front();
      (void)std::move(future).getTry();
    }
  });

  BundleRowGroup rows;
  std::vector<api::FooterBundleInfo> built_bundles;
  std::string active_bundle_path;
  auto cleanup_built_bundles = folly::makeGuard([&]() noexcept {
    if (built_bundles.empty() && active_bundle_path.empty()) {
      return;
    }
    auto fs_res = FilesystemCache::getInstance().get(properties, base_path);
    if (!fs_res.ok()) {
      return;
    }
    auto& fs = *fs_res;
    auto remove_path = [&](const std::string& path) {
      auto uri_res = StorageUri::Parse(path);
      if (!uri_res.ok()) {
        return;
      }
      auto del_status = fs->DeleteFile(uri_res->key);
      if (!del_status.ok()) {
        LOG_STORAGE_WARNING_ << "Failed to clean up orphan footer bundle " << path << ": " << del_status;
      }
    };
    for (const auto& info : built_bundles) {
      remove_path(info.path);
    }
    if (!active_bundle_path.empty() && IsLocalFileSystem(fs)) {
      remove_path(active_bundle_path);
    }
  });
  std::optional<BundleWriter> bundle;
  auto close_bundle = [&](BundleWriter& current) -> arrow::Result<api::FooterBundleInfo> {
    if (rows.paths.length() > 0) {
      ARROW_RETURN_NOT_OK(rows.flush(*current.writer));
    }
    ARROW_RETURN_NOT_OK(current.writer->Close());
    ARROW_ASSIGN_OR_RAISE(current.info.file_size, current.sink->Tell());
    ARROW_RETURN_NOT_OK(current.sink->Close());
    current.finalized = true;
    active_bundle_path.clear();
    return std::move(current.info);
  };
  for (size_t i = 0; i < entries.size(); ++i) {
    auto& entry = entries[i];
    folly::Try<arrow::Result<FooterBytes>> outcome;
    if (parallelism <= 1) {
      outcome = parquet::ParquetFormatReader::MetaTrait::extract_footer_async(
                    entry.path, properties, options.max_single_footer_bytes, entry.file_size)
                    .getTry();
    } else {
      auto future = std::move(window.front());
      window.pop_front();
      outcome = std::move(future).getTry();
      if (next_launch < entries.size()) {
        window.push_back(launch(next_launch++));
      }
    }
    auto result = outcome.hasException()
                      ? arrow::Result<FooterBytes>(arrow::Status::UnknownError(
                            "Exception extracting parquet footer: ", outcome.exception().what().toStdString()))
                      : std::move(outcome).value();
    if (!result.ok()) {
      LOG_STORAGE_WARNING_ << "Skipping footer for " << entry.path << ": " << result.status();
      continue;
    }
    if (!bundle) {
      ARROW_ASSIGN_OR_RAISE(bundle, open_bundle_writer(base_path, entry.path, properties, options));
      active_bundle_path = bundle->info.path;
    }
    ARROW_RETURN_NOT_OK(rows.append(entry.path, *result));
    entry.file_size = result->file_size;
    entry.footer_size = result->bytes.size();
    bundle->info.max_path = entry.path;
    if (rows.byte_count >= options.row_group_bytes) {
      const uint64_t rg_path_stats = rows.first_path_size + rows.last_path_size;
      ARROW_RETURN_NOT_OK(rows.flush(*bundle->writer));
      if (options.max_shard_bytes > 0) {
        ARROW_ASSIGN_OR_RAISE(auto written, bundle->sink->Tell());
        const uint64_t rg_bytes = written > bundle->last_tell ? static_cast<uint64_t>(written - bundle->last_tell) : 0;
        bundle->last_tell = written;
        bundle->max_rg_bytes = std::max(bundle->max_rg_bytes, rg_bytes);
        ++bundle->num_row_groups;
        bundle->path_stats_bytes += rg_path_stats;
        // Reserve headroom for the outer Parquet footer and the next compressed row group
        // so rolled shards stay within max_shard_bytes (e.g. Talon's 512 KiB SmallReads threshold).
        const uint64_t est_footer_bytes = 4096 + bundle->num_row_groups * 512 + bundle->path_stats_bytes * 2;
        const uint64_t next_rg_budget = bundle->max_rg_bytes + 512 + rg_path_stats * 2;
        if (static_cast<uint64_t>(written) + next_rg_budget + est_footer_bytes >= options.max_shard_bytes) {
          ARROW_ASSIGN_OR_RAISE(auto info, close_bundle(*bundle));
          built_bundles.push_back(std::move(info));
          bundle.reset();
        }
      }
    }
  }
  if (bundle) {
    ARROW_ASSIGN_OR_RAISE(auto info, close_bundle(*bundle));
    built_bundles.push_back(std::move(info));
  }
  if (built_bundles.empty()) {
    return arrow::Status::OK();
  }

  cleanup_built_bundles.dismiss();
  group.footer_bundles = std::move(built_bundles);
  for (auto& file : group.files) {
    auto it = std::ranges::lower_bound(entries, file.path, {}, &FileEntry::path);
    if (it != entries.end() && it->path == file.path && it->footer_size) {
      file.Set(api::kPropertyFileSize, it->file_size);
      file.Set(api::kPropertyFooterSize, it->footer_size);
    }
  }
  return arrow::Status::OK();
}
}  // namespace

arrow::Status FooterBundleBuilder::BuildForColumnGroups(const std::string& base_path,
                                                        api::ColumnGroups& groups,
                                                        const std::shared_ptr<const api::Properties>& properties,
                                                        const FooterBundleBuildOptions& options) {
  if (!properties || base_path.empty()) {
    return arrow::Status::Invalid("Footer bundle requires properties and a non-empty base path");
  }
  for (const auto& group : groups) {
    if (!group) {
      return arrow::Status::Invalid("Missing column group");
    }
  }
  ARROW_ASSIGN_OR_RAISE(auto enabled, api::GetValue<bool>(properties, PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE));
  if (!enabled) {
    return arrow::Status::OK();
  }
  for (auto& group : groups) {
    if (group->format != LOON_FORMAT_PARQUET) {
      continue;
    }
    group->footer_bundles.clear();
    if (!group->files.empty()) {
      if (auto status = build_group(base_path, *group, properties, options); !status.ok()) {
        LOG_STORAGE_WARNING_ << "Skipping footer bundle for " << base_path << ": " << status;
      }
    }
  }
  return arrow::Status::OK();
}
}  // namespace milvus_storage
