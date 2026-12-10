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
#include <filesystem>
#include <optional>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/interfaces.h>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>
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

  arrow::Status append(const std::string& path, const FooterBytes& footer) {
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
    return writer.WriteTable(*arrow::Table::Make(footer_bundle::schema(), {path, size, tail}), count);
  }
};

struct BundleWriter {
  std::shared_ptr<arrow::io::OutputStream> sink;
  std::unique_ptr<::parquet::arrow::FileWriter> writer;
  api::FooterBundleInfo info;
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
  std::vector<arrow::Result<FooterBytes>> results;
  results.reserve(entries.size());
  if (parallelism <= 1) {
    for (const auto& entry : entries) {
      results.push_back(parquet::ParquetFormatReader::MetaTrait::extract_footer_async(
                            entry.path, properties, options.max_single_footer_bytes, entry.file_size)
                            .get());
    }
  } else {
    auto pool = ThreadPoolHolder::GetThreadPool(parallelism);
    std::vector<folly::Future<arrow::Result<FooterBytes>>> futures;
    futures.reserve(entries.size());
    for (const auto& entry : entries) {
      futures.push_back(parquet::ParquetFormatReader::MetaTrait::extract_footer_async(
                            entry.path, properties, options.max_single_footer_bytes, entry.file_size)
                            .via(pool.get()));
    }
    auto outcomes = folly::collectAll(std::move(futures)).get();
    for (auto& outcome : outcomes) {
      results.push_back(outcome.hasException()
                            ? arrow::Result<FooterBytes>(arrow::Status::UnknownError(
                                  "Exception extracting parquet footer: ", outcome.exception().what().toStdString()))
                            : std::move(outcome).value());
    }
  }

  BundleRowGroup rows;
  std::optional<BundleWriter> bundle;
  std::vector<api::FooterBundleInfo> built_bundles;
  auto close_bundle = [&](BundleWriter& current) -> arrow::Result<api::FooterBundleInfo> {
    if (rows.paths.length() > 0) {
      ARROW_RETURN_NOT_OK(rows.flush(*current.writer));
    }
    ARROW_RETURN_NOT_OK(current.writer->Close());
    ARROW_ASSIGN_OR_RAISE(current.info.file_size, current.sink->Tell());
    ARROW_RETURN_NOT_OK(current.sink->Close());
    return std::move(current.info);
  };
  for (size_t i = 0; i < entries.size(); ++i) {
    auto& entry = entries[i];
    auto& result = results[i];
    if (!result.ok()) {
      LOG_STORAGE_WARNING_ << "Skipping footer for " << entry.path << ": " << result.status();
      continue;
    }
    if (!bundle) {
      ARROW_ASSIGN_OR_RAISE(bundle, open_bundle_writer(base_path, entry.path, properties, options));
    }
    ARROW_RETURN_NOT_OK(rows.append(entry.path, *result));
    entry.file_size = result->file_size;
    entry.footer_size = result->bytes.size();
    bundle->info.max_path = entry.path;
    if (rows.byte_count >= options.row_group_bytes) {
      ARROW_RETURN_NOT_OK(rows.flush(*bundle->writer));
      if (options.max_shard_bytes > 0) {
        ARROW_ASSIGN_OR_RAISE(auto written, bundle->sink->Tell());
        if (static_cast<uint64_t>(written) >= options.max_shard_bytes) {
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
  ARROW_ASSIGN_OR_RAISE(auto enabled, api::GetValue<bool>(properties, PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE));
  if (!enabled) {
    return arrow::Status::OK();
  }
  for (auto& group : groups) {
    if (!group) {
      return arrow::Status::Invalid("Missing column group");
    }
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
