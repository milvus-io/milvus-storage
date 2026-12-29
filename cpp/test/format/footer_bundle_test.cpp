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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/io/api.h>
#include <avro/Compiler.hh>
#include <avro/DataFile.hh>
#include <avro/Generic.hh>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/InlineExecutor.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <parquet/encryption/encryption.h>
#include <parquet/statistics.h>

#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/format/footer_bundle.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/manifest.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/transaction/transaction.h"
#include "test_env.h"
#include "vortex/vortex_bridge.h"

namespace milvus_storage::test {
namespace {
using namespace api;
using PR = parquet::ParquetFormatReader;
using PRR = parquet::ParquetRustFormatReader;
static_assert(FormatReaderWithFooterBundle<PR>);
static_assert(FormatReaderWithFooterBundle<PRR>);
using namespace std::chrono_literals;

struct Counts {
  std::atomic<int> gets{0}, heads{0}, plaintext_heads{0}, plaintext_tail_reads{0};
  std::function<void()> on_bundle_read;
};

class CountedInput : public arrow::io::RandomAccessFile {
  public:
  CountedInput(std::shared_ptr<arrow::io::RandomAccessFile> input, Counts& counts, bool bundle, int64_t size)
      : input_(std::move(input)), counts_(counts), bundle_(bundle), size_(size) {}
  arrow::Status Close() override { return input_->Close(); }
  bool closed() const override { return input_->closed(); }
  arrow::Result<int64_t> Tell() const override { return input_->Tell(); }
  arrow::Status Seek(int64_t pos) override { return input_->Seek(pos); }
  arrow::Result<int64_t> GetSize() override {
    if (bundle_)
      ++counts_.heads;
    return input_->GetSize();
  }
  arrow::Result<int64_t> Read(int64_t n, void* out) override { return input_->Read(n, out); }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t n) override { return input_->Read(n); }
  arrow::Result<int64_t> ReadAt(int64_t pos, int64_t n, void* out) override {
    record(pos, n);
    return input_->ReadAt(pos, n, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos, int64_t n) override {
    record(pos, n);
    return input_->ReadAt(pos, n);
  }

  private:
  void record(int64_t pos, int64_t n) {
    if (bundle_) {
      ++counts_.gets;
      EXPECT_EQ(pos, 0);
      EXPECT_EQ(n, size_);
      if (counts_.on_bundle_read)
        counts_.on_bundle_read();
    } else if (pos + n >= size_) {
      ++counts_.plaintext_tail_reads;
    }
  }
  std::shared_ptr<arrow::io::RandomAccessFile> input_;
  Counts& counts_;
  bool bundle_;
  int64_t size_;
};

class CloseFailure : public arrow::io::OutputStream {
  public:
  explicit CloseFailure(std::shared_ptr<arrow::io::OutputStream> sink) : sink_(std::move(sink)) {}
  arrow::Status Close() override {
    ARROW_RETURN_NOT_OK(sink_->Close());
    return arrow::Status::IOError("injected close failure");
  }
  bool closed() const override { return sink_->closed(); }
  arrow::Result<int64_t> Tell() const override { return sink_->Tell(); }
  arrow::Status Write(const void* data, int64_t n) override { return sink_->Write(data, n); }

  private:
  std::shared_ptr<arrow::io::OutputStream> sink_;
};

class CountingFs : public arrow::fs::SubTreeFileSystem {
  public:
  using SubTreeFileSystem::SubTreeFileSystem;
  // Decorate only this fixture's cached local root, before any readers start.
  static std::shared_ptr<CountingFs> install(FileSystemProxy& proxy) {
    auto& underlying = proxy.*(&CountingFs::base_fs_);
    auto counting = std::make_shared<CountingFs>("", underlying);
    underlying = counting;
    return counting;
  }
  std::string type_name() const override { return base_fs()->type_name(); }
  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& path) override {
    if (is_bundle(path)) {
      ++counts.heads;
    } else if (!path.ends_with("encrypted.parquet")) {
      ++counts.plaintext_heads;
    }
    return base_fs()->GetFileInfo(path);
  }
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    ARROW_ASSIGN_OR_RAISE(auto info, GetFileInfo(path));
    return OpenInputFile(info);
  }
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    ARROW_ASSIGN_OR_RAISE(auto input, base_fs()->OpenInputFile(info));
    if (wrap_input) {
      if (auto wrapped = wrap_input(info, input)) {
        return wrapped;
      }
    }
    if (info.path().ends_with("encrypted.parquet"))
      return input;
    return std::make_shared<CountedInput>(input, counts, is_bundle(info.path()), info.size());
  }
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStream(
      const std::string& path, const std::shared_ptr<const arrow::KeyValueMetadata>& kv) override {
    if (fail_open_output && is_bundle(path)) {
      ARROW_RETURN_NOT_OK(fail_open_output(path));
    }
    ARROW_ASSIGN_OR_RAISE(auto sink, base_fs()->OpenOutputStream(path, kv));
    if (wrap_output) {
      if (auto wrapped = wrap_output(path, sink)) {
        return wrapped;
      }
    }
    if (fail_close && is_bundle(path))
      return std::make_shared<CloseFailure>(sink);
    return sink;
  }
  arrow::Status DeleteFile(const std::string& path) override {
    if (is_bundle(path)) {
      std::lock_guard<std::mutex> lock(deleted_mu);
      deleted_bundles.push_back(path);
    }
    return base_fs()->DeleteFile(path);
  }
  static bool is_bundle(const std::string& path) {
    return std::filesystem::path(path).filename().string().starts_with("footers-");
  }
  Counts counts;
  bool fail_close = false;
  std::mutex deleted_mu;
  std::vector<std::string> deleted_bundles;
  std::function<arrow::Status(const std::string&)> fail_open_output;
  std::function<std::shared_ptr<arrow::io::RandomAccessFile>(const arrow::fs::FileInfo&,
                                                             const std::shared_ptr<arrow::io::RandomAccessFile>&)>
      wrap_input;
  std::function<std::shared_ptr<arrow::io::OutputStream>(const std::string&,
                                                         const std::shared_ptr<arrow::io::OutputStream>&)>
      wrap_output;
};

class FooterBundleTest : public ::testing::Test {
  protected:
  void SetUp() override {
    std::filesystem::create_directories(root);
    (*props)[PROPERTY_FS_STORAGE_TYPE] = std::string("local");
    (*props)[PROPERTY_FS_ROOT_PATH] = root.string();
    (*props)[PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE] = true;
    ASSERT_AND_ASSIGN(fs, FilesystemCache::getInstance().get(props));
    counting = CountingFs::install(*fs);
  }
  void TearDown() override {
    ASSERT_STATUS_OK(FilesystemCache::getInstance().evict(props));
    std::filesystem::remove_all(root);
  }
  void add(std::string path, int value, int rows = 1, std::shared_ptr<::parquet::FileEncryptionProperties> enc = {}) {
    std::filesystem::create_directories((root / path).parent_path());
    arrow::Int32Builder builder;
    for (int i = 0; i < rows; ++i) ASSERT_STATUS_OK(builder.Append(value));
    ASSERT_AND_ASSIGN(auto array, builder.Finish());
    auto table = arrow::Table::Make(schema, {array});
    ASSERT_AND_ASSIGN(auto sink, fs->OpenOutputStream(path));
    ::parquet::WriterProperties::Builder writer;
    if (enc)
      writer.encryption(enc);
    ASSERT_STATUS_OK(::parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 1024, writer.build(),
                                                  ::parquet::ArrowWriterProperties::Builder().store_schema()->build()));
    ASSERT_STATUS_OK(sink->Close());
    group->files.push_back({path, 0, rows});
  }
  arrow::Status build(FooterBundleBuildOptions options = {}) {
    return FooterBundleBuilder::BuildForColumnGroups("segment", groups, props, options);
  }
  std::unique_ptr<Reader> reader(bool keyed = false) {
    auto result = Reader::create(std::make_shared<ColumnGroups>(groups), schema,
                                 std::make_shared<std::vector<std::string>>(group->columns), props);
    if (keyed)
      result->set_keyretriever([this](auto&) { return aes_key; });
    return result;
  }
  std::filesystem::path root =
      std::filesystem::temp_directory_path() / boost::uuids::to_string(boost::uuids::random_generator()());
  std::shared_ptr<Properties> props = std::make_shared<Properties>();
  std::shared_ptr<FileSystemProxy> fs;
  std::shared_ptr<CountingFs> counting;
  std::shared_ptr<arrow::Schema> schema = arrow::schema({arrow::field("id", arrow::int32())});
  std::shared_ptr<ColumnGroup> group = std::make_shared<ColumnGroup>(ColumnGroup{{"id"}, "parquet", {}});
  ColumnGroups groups{group};
  const std::string aes_key = "0123456789abcdef";
};

TEST_F(FooterBundleTest, WriteContract) {
  // A long logical bucket exercises path statistics without exceeding local path limits.
  std::string bucket(4300, 'a');
  std::string prefix = "s3://origin/" + bucket + "/";
  (*props)["extfs.source.storage_type"] = std::string("local");
  (*props)["extfs.source.address"] = std::string("origin");
  (*props)["extfs.source.bucket_name"] = bucket;
  (*props)["extfs.source.root_path"] = (root / "external").string();
  add("external/z", 0, 0);
  group->files.back().path = prefix + "z";
  add("external/a", 1);
  group->files.back().path = prefix + "a";
  group->files.push_back(group->files[1]);
  group->files.push_back({"missing", 0, 1});
  std::ofstream(root / "corrupt") << "PAR1bad-data";
  group->files.push_back({"corrupt", 0, 1});
  for (bool plaintext_footer : {false, true}) {
    ::parquet::FileEncryptionProperties::Builder enc(aes_key);
    enc.footer_key_metadata("aes");
    if (plaintext_footer)
      enc.set_plaintext_footer();
    add(plaintext_footer ? "column-encrypted" : "encrypted.parquet", 2, 1, enc.build());
  }
  groups.push_back(std::make_shared<ColumnGroup>(ColumnGroup{{}, "vortex", group->files}));
  groups.push_back(std::make_shared<ColumnGroup>(ColumnGroup{{}, "parquet", {}}));
  group->footer_bundles.push_back({"old", 1, "a", "z"});
  props->erase(PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE);
  ASSERT_STATUS_OK(build());
  EXPECT_EQ(group->footer_bundles.front().path, "old");
  (*props)[PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE] = true;
  ASSERT_STATUS_OK(build({.max_single_footer_bytes = 8}));
  EXPECT_TRUE(group->footer_bundles.empty());
  EXPECT_FALSE(std::filesystem::exists(root / "segment"));
  ASSERT_STATUS_OK(build({.parallelism = 0, .row_group_bytes = 1}));
  ASSERT_EQ(group->footer_bundles.size(), 1);
  EXPECT_TRUE(groups[1]->footer_bundles.empty());
  EXPECT_TRUE(groups[2]->footer_bundles.empty());
  auto b = group->footer_bundles.front();
  EXPECT_TRUE(b.path.ends_with(".vortex")) << b.path;
  EXPECT_EQ(b.min_path, prefix + "a");
  EXPECT_EQ(b.max_path, prefix + "z");
  EXPECT_EQ(b.format_version, "1");
  EXPECT_EQ(b.encoding, "raw_tail_v1");
  EXPECT_EQ(b.file_size, std::filesystem::file_size(root / b.path));
  ASSERT_AND_ASSIGN(auto input, arrow::io::ReadableFile::Open((root / b.path).string()));
  ASSERT_AND_ASSIGN(auto raw_buf, input->Read(b.file_size));
  ASSERT_GE(raw_buf->size(), 8);
  EXPECT_EQ(std::string_view(reinterpret_cast<const char*>(raw_buf->data()), 4), "VTXF");
  auto expected_schema =
      arrow::schema({arrow::field("path", arrow::utf8(), false), arrow::field("file_size", arrow::uint64(), false),
                     arrow::field("footer_bytes", arrow::binary(), false)});
  ArrowSchema c_schema{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*expected_schema, &c_schema));
  ASSERT_AND_ASSIGN(auto c_stream,
                    vortex::ReadVortexBuffer(raw_buf->data(), static_cast<size_t>(raw_buf->size()), c_schema));
  ASSERT_AND_ASSIGN(auto batch_reader, arrow::ImportRecordBatchReader(&c_stream));
  ASSERT_AND_ASSIGN(auto table, batch_reader->ToTable());
  EXPECT_TRUE(table->schema()->Equals(*expected_schema));
  ASSERT_EQ(table->num_rows(), 2);
  for (int i = 0; i < 2; ++i) {
    auto path = i ? b.max_path : b.min_path;
    ASSERT_AND_ASSIGN(auto path_scalar, table->column(0)->GetScalar(i));
    EXPECT_EQ(static_cast<const arrow::StringScalar&>(*path_scalar).value->ToString(), path);
    ASSERT_AND_ASSIGN(auto item, table->column(2)->GetScalar(i));
    auto tail = static_cast<const arrow::BinaryScalar&>(*item).value;
    auto& source = group->files[1 - i];
    auto size = source.Get<uint64_t>(kPropertyFileSize);
    EXPECT_EQ(size, std::filesystem::file_size(root / "external" / path.substr(prefix.size())));
    EXPECT_EQ(source.Get<uint64_t>(kPropertyFooterSize), tail->size());
    ASSERT_AND_ASSIGN(auto data, fs->OpenInputFile("external/" + path.substr(prefix.size())));
    ASSERT_AND_ASSIGN(auto exact, data->ReadAt(size - tail->size(), tail->size()));
    EXPECT_TRUE(exact->Equals(*tail));
  }
  EXPECT_EQ(group->files[1].properties, group->files[2].properties);
  for (size_t i = 3; i < group->files.size(); ++i) EXPECT_TRUE(group->files[i].properties.empty());
}

TEST_F(FooterBundleTest, MultiShardWriteAndRead) {
  add("segment/_data/d", 40);
  add("segment/_data/b", 20);
  add("segment/_data/a", 10);
  add("segment/_data/c", 30);

  // max_shard_bytes == 0 disables rolling and writes a single shard.
  ASSERT_STATUS_OK(build({.row_group_bytes = 1, .max_shard_bytes = 0}));
  ASSERT_EQ(group->footer_bundles.size(), 1);
  EXPECT_EQ(group->footer_bundles[0].min_path, "segment/_data/a");
  EXPECT_EQ(group->footer_bundles[0].max_path, "segment/_data/d");

  // Small max_shard_bytes rolls into strictly disjoint sorted shards.
  ASSERT_STATUS_OK(build({.row_group_bytes = 1, .max_shard_bytes = 1}));
  ASSERT_EQ(group->footer_bundles.size(), 4);
  const std::vector<std::string> expected_paths = {"segment/_data/a", "segment/_data/b", "segment/_data/c",
                                                   "segment/_data/d"};
  for (size_t i = 0; i < expected_paths.size(); ++i) {
    const auto& shard = group->footer_bundles[i];
    EXPECT_EQ(shard.min_path, expected_paths[i]);
    EXPECT_EQ(shard.max_path, expected_paths[i]);
    EXPECT_EQ(shard.file_size, std::filesystem::file_size(root / shard.path));
    if (i > 0) {
      EXPECT_LT(group->footer_bundles[i - 1].max_path, shard.min_path);
    }
  }

  // Round-trip all shards through Manifest v11 and strip file size/footer hints to force cold bundle reads.
  Manifest manifest;
  manifest.columnGroups() = groups;
  const std::string manifest_path = "segment/_metadata/manifest-multi.avro";
  ASSERT_STATUS_OK(Manifest::WriteTo(fs, manifest_path, manifest));
  ASSERT_AND_ASSIGN(auto restored, Manifest::ReadFrom(fs, manifest_path));
  ASSERT_EQ(restored->columnGroups()[0]->footer_bundles.size(), 4);
  for (auto& file : restored->columnGroups()[0]->files) {
    file.properties.clear();
  }
  auto restored_groups = std::make_shared<ColumnGroups>(restored->columnGroups());

  // Point lookup (take) for a single row in file "c" (index 3) loads only the 1 matching shard.
  auto before = counting->counts.gets.load();
  counting->counts.heads = 0;
  counting->counts.plaintext_tail_reads = 0;
  auto lazy_reader = Reader::create(restored_groups, schema, nullptr, props);
  ASSERT_AND_ASSIGN(auto taken, lazy_reader->take({3}));
  EXPECT_EQ(counting->counts.gets.load(), before + 1);
  EXPECT_EQ(counting->counts.heads.load(), 0);
  EXPECT_EQ(counting->counts.plaintext_tail_reads.load(), 0);
  ASSERT_EQ(taken->num_rows(), 1);
  ASSERT_AND_ASSIGN(auto taken_val, taken->column(0)->GetScalar(0));
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*taken_val).value, 30);

  // Full open (sync and async) loads each shard once with zero plaintext tail reads.
  folly::CPUThreadPoolExecutor exec(2);
  for (bool async : {false, true}) {
    before = counting->counts.gets.load();
    counting->counts.heads = 0;
    counting->counts.plaintext_tail_reads = 0;
    auto r = Reader::create(restored_groups, schema, nullptr, props);
    ASSERT_AND_ASSIGN(auto chunk_reader,
                      async ? r->get_chunk_reader_async(0).via(&exec).get() : r->get_chunk_reader(0));
    EXPECT_EQ(counting->counts.gets.load(), before + 4);
    EXPECT_EQ(counting->counts.heads.load(), 0);
    EXPECT_EQ(counting->counts.plaintext_tail_reads.load(), 0);
    ASSERT_EQ(chunk_reader->total_number_of_chunks(), 4);
    std::vector<int32_t> vals;
    for (int64_t i = 0; i < 4; ++i) {
      ASSERT_AND_ASSIGN(auto batch, chunk_reader->get_chunk(i));
      vals.push_back(static_cast<const arrow::Int32Array&>(*batch->column(0)).Value(0));
    }
    EXPECT_EQ(vals, (std::vector<int32_t>{40, 20, 10, 30}));
  }
}

TEST_F(FooterBundleTest, CloseFailureDoesNotPublish) {
  EXPECT_TRUE(FooterBundleBuilder::BuildForColumnGroups("", groups, props).IsInvalid());
  EXPECT_TRUE(FooterBundleBuilder::BuildForColumnGroups("segment", groups, nullptr).IsInvalid());
  add("a", 1);
  group->files[0].properties["existing"] = "keep";
  auto original = group->files[0].properties;
  counting->fail_close = true;
  ASSERT_STATUS_OK(build());
  EXPECT_TRUE(group->footer_bundles.empty());
  EXPECT_EQ(group->files[0].properties, original);
}

TEST_F(FooterBundleTest, MixedEncryptedReaderMatrix) {
  for (int i = 0; i < 20; ++i) add(fmt::format("plain-{:02}", i), i);
  ::parquet::FileEncryptionProperties::Builder enc(aes_key);
  add("encrypted.parquet", 20, 1, enc.footer_key_metadata("aes")->build());
  ASSERT_STATUS_OK(build());
  for (auto& file : group->files) file.properties.clear();  // Exercise the size carried by the bundle.
  auto encrypted = group->files.back();
  for (bool keyed : {false, true}) {
    if (!keyed)
      group->files.pop_back();
    else
      group->files.push_back(encrypted);
    std::vector<int64_t> rows(group->files.size());
    std::iota(rows.begin(), rows.end(), 0);
    for (bool async : {false, true}) {
      for (bool open : {false, true}) {
        auto r = reader(keyed);
        auto before = counting->counts.gets.load();
        counting->counts.plaintext_heads = 0;
        counting->counts.plaintext_tail_reads = 0;
        if (open) {
          ASSERT_AND_ASSIGN(auto chunks,
                            async ? std::move(r->get_chunk_reader_async(0)).get() : r->get_chunk_reader(0));
          EXPECT_EQ(chunks->total_number_of_chunks(), rows.size());
        }
        for (int round = 0; round < 2; ++round) {
          ASSERT_AND_ASSIGN(auto table, async ? std::move(r->take_async(rows, 4)).get() : r->take(rows, 4));
          ASSERT_EQ(table->num_rows(), rows.size());
          for (int i = 0; i < rows.size(); ++i) {
            ASSERT_AND_ASSIGN(auto value, table->column(0)->GetScalar(i));
            EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*value).value, i);
          }
        }
        EXPECT_EQ(counting->counts.gets, before + 1);
        EXPECT_EQ(counting->counts.heads, 0);
        EXPECT_EQ(counting->counts.plaintext_heads, 0);
        EXPECT_EQ(counting->counts.plaintext_tail_reads, 0);
      }
    }
    if (!keyed) {
      group->files.push_back(encrypted);
      EXPECT_FALSE(reader()->get_chunk_reader(0).ok());
      EXPECT_FALSE(std::move(reader()->get_chunk_reader_async(0)).get().ok());
      EXPECT_FALSE(reader()->take({20}).ok());
      EXPECT_FALSE(std::move(reader()->take_async({20})).get().ok());
      group->files.pop_back();
    }
  }
}

TEST_F(FooterBundleTest, CacheAndReaderSwitches) {
  add("a", 7);
  ASSERT_STATUS_OK(build());
  for (auto key : {PROPERTY_READER_METADATA_CACHE_ENABLE, PROPERTY_READER_FOOTER_BUNDLE_ENABLE}) {
    (*props)[key] = false;
    ASSERT_AND_ASSIGN(auto chunks, reader()->get_chunk_reader(0));
    ASSERT_AND_ASSIGN(auto table, std::move(reader()->take_async({0})).get());
    EXPECT_EQ(table->num_rows(), 1);
    EXPECT_EQ(counting->counts.gets, 0);
    EXPECT_EQ(counting->counts.heads, 0);
    props->erase(key);
  }
}

TEST_F(FooterBundleTest, OverlapConsumeAndFallback) {
  add("b", 1);
  ASSERT_STATUS_OK(build());
  auto original = group->footer_bundles.front();
  group->files.clear();
  add("a", 2);
  add("c", 3);
  ASSERT_STATUS_OK(build());
  auto overlap = group->footer_bundles.front();
  original.min_path = "a";
  group->footer_bundles = {original, overlap};
  ColumnGroupFile file{"b", 0, 1};
  MetadataCache cache;
  auto tail_before = counting->counts.plaintext_tail_reads.load();
  ASSERT_AND_ASSIGN(auto hit, std::move(cache.load_metadata_async<PR>(*group, file, props, {})).get());
  EXPECT_EQ(counting->counts.plaintext_tail_reads, tail_before);
  EXPECT_EQ(counting->counts.gets, 2);
  file.properties[kPropertyMetadata] = "different hot key";
  ASSERT_AND_ASSIGN(auto consumed, cache.load_metadata<PR>(*group, file, props, {}));
  EXPECT_GT(counting->counts.plaintext_tail_reads, tail_before);
  EXPECT_EQ(counting->counts.gets, 2);

  for (const auto& fault : {"oversize", "missing", "size-conflict", "corrupt", "version", "encoding"}) {
    SCOPED_TRACE(fault);
    auto bundle = original;
    file.properties.clear();
    if (std::string_view(fault) == "oversize")
      bundle.file_size = 16 * 1024 * 1024 + 1;
    if (std::string_view(fault) == "missing")
      bundle.path += "-missing";
    if (std::string_view(fault) == "version")
      bundle.format_version = "2";
    if (std::string_view(fault) == "encoding")
      bundle.encoding = "raw_tail_v2";
    if (std::string_view(fault) == "corrupt") {
      bundle.path += fault;
      std::ofstream(root / bundle.path) << "corrupt";
      bundle.file_size = 7;
    }
    if (std::string_view(fault) == "size-conflict") {
      auto bundle_schema =
          arrow::schema({arrow::field("path", arrow::utf8(), false), arrow::field("file_size", arrow::uint64(), false),
                         arrow::field("footer_bytes", arrow::binary(), false)});
      ASSERT_AND_ASSIGN(auto input, arrow::io::ReadableFile::Open((root / original.path).string()));
      ASSERT_AND_ASSIGN(auto orig_buf, input->Read(original.file_size));
      ArrowSchema read_schema{};
      ASSERT_STATUS_OK(arrow::ExportSchema(*bundle_schema, &read_schema));
      ASSERT_AND_ASSIGN(auto c_stream,
                        vortex::ReadVortexBuffer(orig_buf->data(), static_cast<size_t>(orig_buf->size()), read_schema));
      ASSERT_AND_ASSIGN(auto reader_stream, arrow::ImportRecordBatchReader(&c_stream));
      ASSERT_AND_ASSIGN(auto table, reader_stream->ToTable());
      ASSERT_AND_ASSIGN(auto combined, table->CombineChunksToBatch());
      auto size = std::filesystem::file_size(root / "b");
      file.Set(kPropertyFileSize, size);
      arrow::UInt64Builder sizes;
      ASSERT_STATUS_OK(sizes.Append(size + 1));
      ASSERT_AND_ASSIGN(auto wrong, sizes.Finish());
      auto modified = arrow::RecordBatch::Make(bundle_schema, 1, {combined->column(0), wrong, combined->column(2)});
      auto writer = vortex::VortexBufferWriter::Open();
      ArrowArray c_array{};
      ArrowSchema c_schema{};
      ASSERT_STATUS_OK(arrow::ExportRecordBatch(*modified, &c_array, &c_schema));
      ASSERT_AND_ASSIGN(auto ignored_bytes, writer.Push(c_schema, c_array));
      (void)ignored_bytes;
      ASSERT_AND_ASSIGN(auto encoded, writer.Finish());
      bundle.path += fault;
      ASSERT_AND_ASSIGN(auto sink, fs->OpenOutputStream(bundle.path));
      ASSERT_STATUS_OK(sink->Write(encoded.data(), static_cast<int64_t>(encoded.size())));
      bundle.file_size = static_cast<int64_t>(encoded.size());
      ASSERT_STATUS_OK(sink->Close());
    }
    group->footer_bundles = {bundle};
    auto before = counting->counts.gets.load();
    for (bool async : {false, true}) {
      MetadataCache fresh;
      auto tails = counting->counts.plaintext_tail_reads.load();
      ASSERT_AND_ASSIGN(auto md, async ? std::move(fresh.load_metadata_async<PR>(*group, file, props, {})).get()
                                       : fresh.load_metadata<PR>(*group, file, props, {}));
      EXPECT_GT(counting->counts.plaintext_tail_reads, tails);
      EXPECT_EQ(md->file_schema->num_fields(), 1);
    }
    if (std::string_view(fault) == "oversize" || std::string_view(fault) == "version" ||
        std::string_view(fault) == "encoding") {
      EXPECT_EQ(counting->counts.gets, before);
    }
  }
}

TEST_F(FooterBundleTest, LargeTailsAndFailedShardRetry) {
  schema = schema->WithMetadata(arrow::key_value_metadata({"padding"}, {std::string(70000, 'x')}));
  add("a", 1);
  add("b", 2);
  ASSERT_STATUS_OK(build({.max_single_footer_bytes = 64 * 1024}));
  ASSERT_TRUE(group->footer_bundles.empty());
  ASSERT_STATUS_OK(build());
  ASSERT_GT(group->files[0].Get<uint64_t>(kPropertyFooterSize), 64 * 1024);
  const auto path = root / group->footer_bundles.at(0).path;
  auto backup = path.string() + ".backup";
  std::filesystem::rename(path, backup);
  MetadataCache cache;
  auto tails = counting->counts.plaintext_tail_reads.load();
  ASSERT_AND_ASSIGN(auto fallback, cache.load_metadata<PR>(*group, group->files[0], props, {}));
  EXPECT_GT(counting->counts.plaintext_tail_reads, tails);
  std::filesystem::rename(backup, path);
  tails = counting->counts.plaintext_tail_reads.load();
  ASSERT_AND_ASSIGN(auto retry, std::move(cache.load_metadata_async<PR>(*group, group->files[1], props, {})).get());
  EXPECT_EQ(counting->counts.plaintext_tail_reads, tails);
  EXPECT_TRUE(retry->file_schema->Equals(*schema, true));
}

TEST_F(FooterBundleTest, SingleThreadAndAbandonment) {
  add("a", 1);
  add("b", 2);
  add("c", 3);
  ASSERT_STATUS_OK(build());
  folly::CPUThreadPoolExecutor executor(1);
  MetadataCache cache;
  auto load = [&](int i) { return cache.load_metadata_async<PR>(*group, group->files[i], props, {}); };
  { auto unstarted = load(0); }
  EXPECT_EQ(counting->counts.gets, 0);
  auto inline_result = load(0).via(&folly::InlineExecutor::instance()).get();
  EXPECT_TRUE(inline_result.status().IsInvalid()) << inline_result.status();
  EXPECT_EQ(counting->counts.gets, 0);
  std::promise<void> entered, release;
  auto gate = release.get_future().share();
  counting->counts.on_bundle_read = [&] {
    if (counting->counts.gets == 1) {
      entered.set_value();
      gate.wait_for(5s);
    }
  };
  auto leader = load(0).via(&executor);
  ASSERT_EQ(entered.get_future().wait_for(5s), std::future_status::ready);
  auto follower = folly::via(&executor, [&] { return cache.load_metadata<PR>(*group, group->files[1], props, {}); });
  auto independent = std::move(follower).get(3s);
  release.set_value();
  ASSERT_TRUE(independent.ok()) << independent.status();
  ASSERT_TRUE(std::move(leader).get(3s).ok());
  EXPECT_EQ(counting->counts.gets, 2);

  MetadataCache retry;
  std::promise<void> unblock;
  auto blocked = unblock.get_future().share();
  counting->counts.on_bundle_read = [blocked] { blocked.wait_for(2s); };
  EXPECT_THROW((void)std::move(retry.load_metadata_async<PR>(*group, group->files[0], props, {})).get(100ms),
               folly::FutureTimeout);
  unblock.set_value();
  ASSERT_AND_ASSIGN(auto md, std::move(retry.load_metadata_async<PR>(*group, group->files[1], props, {})).get(3s));
  // A follower racing abandonment may share that flight's failure and use native metadata.
  EXPECT_EQ(md->file_schema->num_fields(), 1);
  auto tails = counting->counts.plaintext_tail_reads.load();
  ASSERT_AND_ASSIGN(auto next, std::move(retry.load_metadata_async<PR>(*group, group->files[2], props, {})).get(3s));
  EXPECT_EQ(counting->counts.plaintext_tail_reads, tails);
  EXPECT_EQ(next->file_schema->num_fields(), 1);
}

TEST_F(FooterBundleTest, ManifestRoundTripAndV10Resolution) {
  const std::string path = "segment/_metadata/manifest-1.avro";
  group->footer_bundles = {{"segment/_metadata/z", 20, "z", "z", "1", "raw_tail_v1"},
                           {"", 1, "a", "b"},
                           {"bad", 0, "a", "a"},
                           {"bad", 1, "", "a"},
                           {"bad", 1, "a", ""},
                           {"bad", 1, "z", "a"},
                           {"segment/_metadata/a", 10, "a", "c", "1", "raw_tail_v1"},
                           {"segment/_metadata/b", 10, "a", "b", "1", "raw_tail_v1"}};
  Manifest manifest;
  manifest.columnGroups() = groups;
  ASSERT_STATUS_OK(Manifest::WriteTo(fs, path, manifest));
  ASSERT_AND_ASSIGN(auto restored, Manifest::ReadFrom(fs, path));
  EXPECT_EQ(restored->version(), MANIFEST_VERSION);
  const auto& valid = restored->columnGroups()[0]->footer_bundles;
  ASSERT_EQ(valid.size(), 3);
  EXPECT_EQ(valid[0].path, "segment/_metadata/a");
  EXPECT_EQ(valid[0].format_version, "1");
  EXPECT_EQ(valid[0].encoding, "raw_tail_v1");
  EXPECT_EQ(valid[1].path, "segment/_metadata/b");
  EXPECT_EQ(valid[2].path, "segment/_metadata/z");

  auto disk = (root / path).string();
  avro::DataFileReader<avro::GenericDatum> raw(disk.c_str());
  avro::GenericDatum datum(raw.dataSchema());
  ASSERT_TRUE(raw.read(datum));
  auto& cg = datum.value<avro::GenericRecord>().field("column_groups").value<avro::GenericArray>().value()[0];
  auto& bundles = cg.value<avro::GenericRecord>().field("footer_bundles").value<avro::GenericArray>().value();
  EXPECT_EQ(bundles[0].value<avro::GenericRecord>().field("path").value<std::string>(), "a");
  auto json = nlohmann::json::parse(raw.dataSchema().toJson());
  auto& fields = json["fields"][0]["type"]["items"]["fields"];
  fields.erase(fields.end() - 1);
  auto v6 = avro::compileJsonSchemaFromString(json.dump());
  avro::DataFileReader<avro::GenericDatum> old_reader(disk.c_str(), v6);
  avro::GenericDatum old(v6);
  ASSERT_TRUE(old_reader.read(old));
  std::stringstream stream;
  {
    avro::DataFileWriter<avro::GenericDatum> writer(avro::ostreamOutputStream(stream), v6);
    writer.write(old);
    writer.close();
  }
  Manifest upgraded;
  ASSERT_STATUS_OK(upgraded.deserialize(stream));
  ASSERT_EQ(upgraded.columnGroups().size(), 1);
  EXPECT_EQ(upgraded.columnGroups()[0]->format, "parquet");
  EXPECT_TRUE(upgraded.columnGroups()[0]->footer_bundles.empty());
}

TEST_F(FooterBundleTest, AbandonedAsyncReadKeepsFileAliveUntilIoCompletes) {
  struct PauseState {
    std::atomic<int> calls{0};
    std::atomic<bool> closed{false}, destroyed{false};
    std::promise<void> paused, destroyed_done;
    arrow::Future<int64_t> pending_bytes = arrow::Future<int64_t>::Make();
    arrow::Future<std::shared_ptr<arrow::Buffer>> pending_buf = arrow::Future<std::shared_ptr<arrow::Buffer>>::Make();
    uint8_t* out = nullptr;
    int64_t nbytes = 0;
  };

  class PausedInput : public arrow::io::RandomAccessFile {
 public:
    PausedInput(std::shared_ptr<arrow::io::RandomAccessFile> in, std::shared_ptr<PauseState> s)
        : in_(std::move(in)), s_(std::move(s)) {}
    ~PausedInput() override {
      s_->destroyed = true;
      s_->destroyed_done.set_value();
    }
    arrow::Status Close() override {
      s_->closed = true;
      return in_->Close();
    }
    bool closed() const override { return in_->closed(); }
    arrow::Result<int64_t> Tell() const override { return in_->Tell(); }
    arrow::Status Seek(int64_t pos) override { return in_->Seek(pos); }
    arrow::Result<int64_t> GetSize() override { return in_->GetSize(); }
    arrow::Result<int64_t> Read(int64_t n, void* out) override { return in_->Read(n, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t n) override { return in_->Read(n); }
    arrow::Result<int64_t> ReadAt(int64_t pos, int64_t n, void* out) override { return in_->ReadAt(pos, n, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos, int64_t n) override {
      return in_->ReadAt(pos, n);
    }
    arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext&, int64_t, int64_t) override {
      s_->paused.set_value();
      return s_->pending_buf;
    }

 protected:
    std::shared_ptr<arrow::io::RandomAccessFile> in_;
    std::shared_ptr<PauseState> s_;
  };

  class PausedAsyncInput final : public PausedInput, public NonBlockingRandomAccessFile {
 public:
    PausedAsyncInput(std::shared_ptr<arrow::io::RandomAccessFile> in, std::shared_ptr<PauseState> s, int pause_on)
        : PausedInput(std::move(in), std::move(s)), pause_on_(pause_on) {}
    arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(in_->GetSize()); }
    arrow::Future<int64_t> ReadAtAsyncInto(int64_t pos, int64_t nbytes, uint8_t* out) override {
      if (++s_->calls == pause_on_) {
        s_->out = out;
        s_->nbytes = nbytes;
        s_->paused.set_value();
        return s_->pending_bytes;
      }
      return arrow::Future<int64_t>::MakeFinished(in_->ReadAt(pos, nbytes, out));
    }

 private:
    int pause_on_;
  };

  struct ClearWrap {
    std::shared_ptr<CountingFs> fs;
    ~ClearWrap() { fs->wrap_input = nullptr; }
  } clear_wrap{counting};

  auto check_abandoned = [&](auto&& wrap, auto&& run, auto&& finish) {
    auto state = std::make_shared<PauseState>();
    counting->wrap_input = [state, wrap](const arrow::fs::FileInfo& info,
                                         const std::shared_ptr<arrow::io::RandomAccessFile>& in) {
      return wrap(info, in, state);
    };
    EXPECT_THROW(run(), folly::FutureTimeout);
    ASSERT_EQ(state->paused.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_FALSE(state->closed.load());
    EXPECT_FALSE(state->destroyed.load());
    finish(*state);
    EXPECT_EQ(state->destroyed_done.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_FALSE(state->closed.load());
  };

  add("segment/_data/a", 1);
  ASSERT_STATUS_OK(build());
  auto load_bundle = [&] {
    MetadataCache cache;
    (void)std::move(cache.load_metadata_async<PR>(*group, group->files[0], props, {})).get(20ms);
  };
  auto finish_bytes = [](PauseState& s) {
    std::fill_n(s.out, s.nbytes, uint8_t{0});
    s.pending_bytes.MarkFinished(s.nbytes);
  };

  // 1. read_shard_async (NonBlockingRandomAccessFile)
  check_abandoned(
      [](const auto& info, const auto& in, const auto& s) -> std::shared_ptr<arrow::io::RandomAccessFile> {
        return CountingFs::is_bundle(info.path()) ? std::make_shared<PausedAsyncInput>(in, s, 1) : nullptr;
      },
      load_bundle, finish_bytes);

  // 2. extract_footer_async (> 64 KiB second read)
  schema = schema->WithMetadata(arrow::key_value_metadata({"padding"}, {std::string(70000, 'x')}));
  add("segment/_data/big.parquet", 42);
  check_abandoned(
      [](const auto& info, const auto& in, const auto& s) -> std::shared_ptr<arrow::io::RandomAccessFile> {
        return info.path().ends_with("segment/_data/big.parquet") ? std::make_shared<PausedAsyncInput>(in, s, 2)
                                                                  : nullptr;
      },
      [&] {
        (void)std::move(PR::MetaTrait::extract_footer_async("segment/_data/big.parquet", props, 16 * 1024 * 1024))
            .get(20ms);
      },
      [&](PauseState& s) {
        EXPECT_EQ(s.calls.load(), 2);
        finish_bytes(s);
      });

  // 3. read_shard_async (RandomAccessFile::ReadAsync fallback)
  check_abandoned(
      [](const auto& info, const auto& in, const auto& s) -> std::shared_ptr<arrow::io::RandomAccessFile> {
        return CountingFs::is_bundle(info.path()) ? std::make_shared<PausedInput>(in, s) : nullptr;
      },
      load_bundle, [](PauseState& s) { s.pending_buf.MarkFinished(arrow::Status::IOError("simulated read failure")); });
}

TEST_F(FooterBundleTest, BoundedConcurrencyDuringBuild) {
  constexpr int kFiles = 20;
  constexpr size_t kParallelism = 3;
  for (int i = 0; i < kFiles; ++i) {
    add(fmt::format("segment/_data/f-{:02}.parquet", i), i);
  }

  struct ConcurrencyTracker {
    std::atomic<int> in_flight{0};
    std::atomic<int> max_in_flight{0};
  };
  auto tracker = std::make_shared<ConcurrencyTracker>();

  class TrackedInput final : public arrow::io::RandomAccessFile {
 public:
    TrackedInput(std::shared_ptr<arrow::io::RandomAccessFile> in, std::shared_ptr<ConcurrencyTracker> t)
        : in_(std::move(in)), t_(std::move(t)) {}
    arrow::Status Close() override { return in_->Close(); }
    bool closed() const override { return in_->closed(); }
    arrow::Result<int64_t> Tell() const override { return in_->Tell(); }
    arrow::Status Seek(int64_t pos) override { return in_->Seek(pos); }
    arrow::Result<int64_t> GetSize() override { return in_->GetSize(); }
    arrow::Result<int64_t> Read(int64_t n, void* out) override { return in_->Read(n, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t n) override { return in_->Read(n); }
    arrow::Result<int64_t> ReadAt(int64_t pos, int64_t n, void* out) override { return in_->ReadAt(pos, n, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos, int64_t n) override {
      const int cur = t_->in_flight.fetch_add(1) + 1;
      int prev = t_->max_in_flight.load();
      while (cur > prev && !t_->max_in_flight.compare_exchange_weak(prev, cur)) {
      }
      std::this_thread::sleep_for(10ms);
      auto res = in_->ReadAt(pos, n);
      t_->in_flight.fetch_sub(1);
      return res;
    }

 private:
    std::shared_ptr<arrow::io::RandomAccessFile> in_;
    std::shared_ptr<ConcurrencyTracker> t_;
  };

  struct ClearWrap {
    std::shared_ptr<CountingFs> fs;
    ~ClearWrap() { fs->wrap_input = nullptr; }
  } clear_wrap{counting};

  counting->wrap_input =
      [tracker](
          const arrow::fs::FileInfo& info,
          const std::shared_ptr<arrow::io::RandomAccessFile>& in) -> std::shared_ptr<arrow::io::RandomAccessFile> {
    return CountingFs::is_bundle(info.path()) ? nullptr : std::make_shared<TrackedInput>(in, tracker);
  };

  ASSERT_STATUS_OK(build({.parallelism = kParallelism}));
  EXPECT_LE(tracker->max_in_flight.load(), static_cast<int>(kParallelism));
  EXPECT_GE(tracker->max_in_flight.load(), 2);
  ASSERT_EQ(group->footer_bundles.size(), 1);
  EXPECT_EQ(group->footer_bundles[0].min_path, "segment/_data/f-00.parquet");
  EXPECT_EQ(group->footer_bundles[0].max_path, fmt::format("segment/_data/f-{:02}.parquet", kFiles - 1));
}

TEST_F(FooterBundleTest, ShardRollingStaysWithinBudgetAndAbortsOnWriteError) {
  constexpr uint64_t kBudget = 64 * 1024;
  constexpr uint64_t kRowGroupBytes = 12 * 1024;
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  auto random_ascii = [&](size_t n) {
    std::string s(n, '\0');
    for (char& c : s) {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      c = static_cast<char>('!' + ((state * 0x2545F4914F6CDD1DULL) % 90));
    }
    return s;
  };
  for (int i = 0; i < 20; ++i) {
    schema = arrow::schema({arrow::field("id", arrow::int32())},
                           arrow::key_value_metadata({"pad"}, {random_ascii(10 * 1024)}));
    add(fmt::format("segment/_data/p-{:02}.parquet", i), i);
  }
  schema = arrow::schema({arrow::field("id", arrow::int32())});

  ASSERT_STATUS_OK(build({.row_group_bytes = kRowGroupBytes, .max_shard_bytes = kBudget}));
  ASSERT_GT(group->footer_bundles.size(), 1);
  for (size_t i = 0; i < group->footer_bundles.size(); ++i) {
    const auto& shard = group->footer_bundles[i];
    const auto actual_size = std::filesystem::file_size(root / shard.path);
    EXPECT_EQ(static_cast<uint64_t>(shard.file_size), actual_size);
    EXPECT_LE(actual_size, kBudget) << "Shard " << i << " exceeded budget";
    if (i > 0) {
      EXPECT_LT(group->footer_bundles[i - 1].max_path, shard.min_path);
    }
  }

  // Verify sink->Abort() is called when a write fails mid-bundle.
  class WriteFailureStream final : public arrow::io::OutputStream {
 public:
    WriteFailureStream(std::shared_ptr<arrow::io::OutputStream> sink, std::shared_ptr<std::atomic<bool>> aborted)
        : sink_(std::move(sink)), aborted_(std::move(aborted)) {}
    arrow::Status Close() override { return sink_->Close(); }
    arrow::Status Abort() override {
      aborted_->store(true);
      return sink_->Abort();
    }
    bool closed() const override { return sink_->closed(); }
    arrow::Result<int64_t> Tell() const override { return sink_->Tell(); }
    arrow::Status Write(const void* data, int64_t n) override {
      written_ += n;
      if (written_ > 64) {
        return arrow::Status::IOError("injected write failure");
      }
      return sink_->Write(data, n);
    }

 private:
    std::shared_ptr<arrow::io::OutputStream> sink_;
    std::shared_ptr<std::atomic<bool>> aborted_;
    int64_t written_ = 0;
  };

  auto aborted = std::make_shared<std::atomic<bool>>(false);
  struct ClearOut {
    std::shared_ptr<CountingFs> fs;
    ~ClearOut() { fs->wrap_output = nullptr; }
  } clear_out{counting};
  counting->wrap_output =
      [aborted](const std::string& path,
                const std::shared_ptr<arrow::io::OutputStream>& sink) -> std::shared_ptr<arrow::io::OutputStream> {
    return CountingFs::is_bundle(path) ? std::make_shared<WriteFailureStream>(sink, aborted) : nullptr;
  };

  ASSERT_STATUS_OK(build({.row_group_bytes = 1}));
  EXPECT_TRUE(aborted->load());
  EXPECT_TRUE(group->footer_bundles.empty());
}

TEST_F(FooterBundleTest, PermanentInvalidShardIsNegativeCached) {
  for (int i = 0; i < 4; ++i) {
    add(fmt::format("segment/_data/n-{:02}.parquet", i), i + 10);
  }
  ASSERT_STATUS_OK(build());
  ASSERT_EQ(group->footer_bundles.size(), 1);

  // Overwrite the bundle with permanently corrupt bytes and update size so read succeeds and parse returns Invalid.
  const auto bundle_disk = root / group->footer_bundles[0].path;
  {
    std::ofstream out(bundle_disk, std::ios::binary | std::ios::trunc);
    out << "corrupt-parquet-bundle";
  }
  group->footer_bundles[0].file_size = static_cast<int64_t>(std::filesystem::file_size(bundle_disk));

  // Sequential sync open across 4 files downloads the corrupt shard only once (O(1)), not 4 times.
  {
    auto before = counting->counts.gets.load();
    auto r = reader();
    ASSERT_AND_ASSIGN(auto chunks, r->get_chunk_reader(0));
    EXPECT_EQ(chunks->total_number_of_chunks(), 4);
    EXPECT_EQ(counting->counts.gets.load(), before + 1);
    ASSERT_AND_ASSIGN(auto table, r->take({0, 1, 2, 3}));
    EXPECT_EQ(table->num_rows(), 4);
    EXPECT_EQ(counting->counts.gets.load(), before + 1);
  }

  // Fresh async open across 4 files also downloads the corrupt shard only once.
  {
    folly::CPUThreadPoolExecutor exec(2);
    auto before = counting->counts.gets.load();
    auto r = reader();
    ASSERT_AND_ASSIGN(auto chunks, r->get_chunk_reader_async(0).via(&exec).get());
    EXPECT_EQ(chunks->total_number_of_chunks(), 4);
    EXPECT_EQ(counting->counts.gets.load(), before + 1);
  }
}

TEST_F(FooterBundleTest, PreValidatesNullColumnGroupBeforeWriting) {
  add("a.parquet", 1);
  group->footer_bundles.push_back({"keep", 1, "a.parquet", "a.parquet"});
  ColumnGroups mixed = {group, nullptr};

  auto status = FooterBundleBuilder::BuildForColumnGroups("segment", mixed, props);
  EXPECT_TRUE(status.IsInvalid()) << status;
  ASSERT_EQ(group->footer_bundles.size(), 1);
  EXPECT_EQ(group->footer_bundles[0].path, "keep");
  EXPECT_FALSE(std::filesystem::exists(root / "segment"));
}

TEST_F(FooterBundleTest, RejectingExecutorDoesNotTerminate) {
  add("segment/_data/a.parquet", 42);
  ASSERT_STATUS_OK(build());
  ASSERT_EQ(group->footer_bundles.size(), 1);

  class RejectOnceExecutor final : public folly::Executor {
 public:
    void add(folly::Func func) override {
      if (reject_next_.exchange(false, std::memory_order_acq_rel)) {
        throw std::runtime_error("intentional executor rejection");
      }
      executor_.add(std::move(func));
    }
    void reject_next_add() { reject_next_.store(true, std::memory_order_release); }

 private:
    std::atomic<bool> reject_next_{false};
    folly::CPUThreadPoolExecutor executor_{1};
  };

  class TriggerRejectInput : public arrow::io::RandomAccessFile {
 public:
    TriggerRejectInput(std::shared_ptr<arrow::io::RandomAccessFile> in, RejectOnceExecutor* exec)
        : in_(std::move(in)), exec_(exec) {}
    arrow::Status Close() override { return in_->Close(); }
    bool closed() const override { return in_->closed(); }
    arrow::Result<int64_t> Tell() const override { return in_->Tell(); }
    arrow::Status Seek(int64_t pos) override { return in_->Seek(pos); }
    arrow::Result<int64_t> GetSize() override { return in_->GetSize(); }
    arrow::Result<int64_t> Read(int64_t n, void* out) override { return in_->Read(n, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t n) override { return in_->Read(n); }
    arrow::Result<int64_t> ReadAt(int64_t pos, int64_t n, void* out) override { return in_->ReadAt(pos, n, out); }
    arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos, int64_t n) override {
      return in_->ReadAt(pos, n);
    }
    arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext&,
                                                            int64_t pos,
                                                            int64_t nbytes) override {
      auto res = in_->ReadAt(pos, nbytes);
      exec_->reject_next_add();
      return arrow::Future<std::shared_ptr<arrow::Buffer>>::MakeFinished(std::move(res));
    }

 protected:
    std::shared_ptr<arrow::io::RandomAccessFile> in_;
    RejectOnceExecutor* exec_;
  };

  class TriggerRejectNonBlockingInput final : public TriggerRejectInput, public NonBlockingRandomAccessFile {
 public:
    using TriggerRejectInput::TriggerRejectInput;
    arrow::Future<int64_t> GetSizeAsync() override { return arrow::Future<int64_t>::MakeFinished(in_->GetSize()); }
    arrow::Future<int64_t> ReadAtAsyncInto(int64_t pos, int64_t nbytes, uint8_t* out) override {
      auto res = in_->ReadAt(pos, nbytes, out);
      exec_->reject_next_add();
      return arrow::Future<int64_t>::MakeFinished(std::move(res));
    }
  };

  struct ClearWrap {
    std::shared_ptr<CountingFs> fs;
    ~ClearWrap() { fs->wrap_input = nullptr; }
  } clear_wrap{counting};

  for (bool non_blocking : {true, false}) {
    RejectOnceExecutor exec;
    counting->wrap_input =
        [non_blocking, &exec](
            const arrow::fs::FileInfo& info,
            const std::shared_ptr<arrow::io::RandomAccessFile>& in) -> std::shared_ptr<arrow::io::RandomAccessFile> {
      if (!CountingFs::is_bundle(info.path())) {
        return nullptr;
      }
      if (non_blocking) {
        return std::make_shared<TriggerRejectNonBlockingInput>(in, &exec);
      }
      return std::make_shared<TriggerRejectInput>(in, &exec);
    };

    MetadataCache cache;
    auto tails_before = counting->counts.plaintext_tail_reads.load();
    ASSERT_AND_ASSIGN(auto md, cache.load_metadata_async<PR>(*group, group->files[0], props, {}).via(&exec).get());
    EXPECT_EQ(md->file_schema->num_fields(), 1);
    EXPECT_GT(counting->counts.plaintext_tail_reads.load(), tails_before);
  }
}

TEST_F(FooterBundleTest, UnsortedFooterBundlesRouteCorrectly) {
  add("segment/_data/a.parquet", 1);
  add("segment/_data/b.parquet", 2);
  add("segment/_data/c.parquet", 3);
  add("segment/_data/d.parquet", 4);
  ASSERT_STATUS_OK(build({.row_group_bytes = 1, .max_shard_bytes = 1}));
  ASSERT_EQ(group->footer_bundles.size(), 4);
  for (auto& file : group->files) {
    file.properties.clear();
  }

  // Reverse the bundle list to simulate an unsorted caller (e.g. C FFI / Python / AddColumnGroup).
  std::reverse(group->footer_bundles.begin(), group->footer_bundles.end());

  counting->counts.plaintext_tail_reads = 0;
  auto r = reader();
  ASSERT_AND_ASSIGN(auto chunks, r->get_chunk_reader(0));
  EXPECT_EQ(chunks->total_number_of_chunks(), 4);
  EXPECT_EQ(counting->counts.plaintext_tail_reads.load(), 0);

  // Also verify Transaction::AddColumnGroup sorts unsorted footer_bundles without mutating caller input.
  auto tx_res = api::transaction::Transaction::Open(fs, "segment-add-cg");
  ASSERT_STATUS_OK(tx_res.status());
  auto tx = std::move(tx_res).ValueOrDie();
  tx->AddColumnGroup(group);
  ASSERT_AND_ASSIGN(auto ver, tx->Commit());
  EXPECT_EQ(ver, 1);
  // Caller's group was not mutated in place.
  EXPECT_EQ(group->footer_bundles.front().min_path, "segment/_data/d.parquet");
  auto read_tx_res = api::transaction::Transaction::Open(fs, "segment-add-cg", ver);
  ASSERT_STATUS_OK(read_tx_res.status());
  ASSERT_AND_ASSIGN(auto manifest, (*read_tx_res)->GetManifest());
  ASSERT_EQ(manifest->columnGroups().size(), 1);
  const auto& committed = manifest->columnGroups()[0]->footer_bundles;
  ASSERT_EQ(committed.size(), 4);
  EXPECT_EQ(committed.front().min_path, "segment/_data/a.parquet");
  EXPECT_EQ(committed.back().min_path, "segment/_data/d.parquet");
}

TEST_F(FooterBundleTest, CorruptZstdPageIsNegativeCached) {
  for (int i = 0; i < 4; ++i) {
    add(fmt::format("segment/_data/z-{:02}.parquet", i), i + 100);
  }
  ASSERT_STATUS_OK(build());
  ASSERT_EQ(group->footer_bundles.size(), 1);

  // Corrupt compressed ZSTD segment bytes while keeping outer VTXF header and footer intact.
  const auto bundle_disk = root / group->footer_bundles[0].path;
  std::string raw;
  {
    std::ifstream in(bundle_disk, std::ios::binary);
    raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  ASSERT_GT(raw.size(), 64U);
  for (size_t i = 16; i < raw.size() / 2; ++i) {
    raw[i] = static_cast<char>(raw[i] ^ 0xFF);
  }
  {
    std::ofstream out(bundle_disk, std::ios::binary | std::ios::trunc);
    out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
  }

  // ZSTD decompression returns Status::IOError from BufferReader; it must still be negative-cached (O(1) gets).
  auto before = counting->counts.gets.load();
  auto r = reader();
  ASSERT_AND_ASSIGN(auto chunks, r->get_chunk_reader(0));
  EXPECT_EQ(chunks->total_number_of_chunks(), 4);
  EXPECT_EQ(counting->counts.gets.load(), before + 1);
}

TEST_F(FooterBundleTest, PartialMultiShardWriteFailureDeletesOrphans) {
  add("segment/_data/a.parquet", 1);
  add("segment/_data/b.parquet", 2);
  add("segment/_data/c.parquet", 3);

  class FailSecondShardStream final : public arrow::io::OutputStream {
 public:
    explicit FailSecondShardStream(std::shared_ptr<arrow::io::OutputStream> sink) : sink_(std::move(sink)) {}
    arrow::Status Close() override { return sink_->Close(); }
    arrow::Status Abort() override { return sink_->Abort(); }
    bool closed() const override { return sink_->closed(); }
    arrow::Result<int64_t> Tell() const override { return sink_->Tell(); }
    arrow::Status Write(const void* data, int64_t n) override {
      written_ += n;
      if (written_ > 64) {
        return arrow::Status::IOError("injected second-shard write failure");
      }
      return sink_->Write(data, n);
    }

 private:
    std::shared_ptr<arrow::io::OutputStream> sink_;
    int64_t written_ = 0;
  };

  std::atomic<int> opened_shards{0};
  struct ClearOut {
    std::shared_ptr<CountingFs> fs;
    ~ClearOut() { fs->wrap_output = nullptr; }
  } clear_out{counting};
  counting->wrap_output =
      [&opened_shards](
          const std::string& path,
          const std::shared_ptr<arrow::io::OutputStream>& sink) -> std::shared_ptr<arrow::io::OutputStream> {
    if (!CountingFs::is_bundle(path)) {
      return nullptr;
    }
    if (opened_shards.fetch_add(1) == 1) {
      return std::make_shared<FailSecondShardStream>(sink);
    }
    return nullptr;
  };

  ASSERT_STATUS_OK(build({.row_group_bytes = 1, .max_shard_bytes = 1}));
  EXPECT_GE(opened_shards.load(), 2);
  EXPECT_TRUE(group->footer_bundles.empty());
  const auto metadata_dir = root / "segment" / "_metadata";
  int remaining_bundles = 0;
  if (std::filesystem::exists(metadata_dir)) {
    for (const auto& entry : std::filesystem::directory_iterator(metadata_dir)) {
      if (CountingFs::is_bundle(entry.path().string())) {
        ++remaining_bundles;
      }
    }
  }
  EXPECT_EQ(remaining_bundles, 0);
}

TEST_F(FooterBundleTest, OpenWithStatisticsFromBundleDoesNotOpenDataFiles) {
  auto write_values = [&](const std::string& path, const std::vector<int32_t>& values) {
    std::filesystem::create_directories((root / path).parent_path());
    arrow::Int32Builder builder;
    for (int32_t v : values) {
      ASSERT_STATUS_OK(builder.Append(v));
    }
    ASSERT_AND_ASSIGN(auto array, builder.Finish());
    auto table = arrow::Table::Make(schema, {array});
    ASSERT_AND_ASSIGN(auto sink, fs->OpenOutputStream(path));
    ASSERT_STATUS_OK(::parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 1024,
                                                  ::parquet::WriterProperties::Builder().build(),
                                                  ::parquet::ArrowWriterProperties::Builder().store_schema()->build()));
    ASSERT_STATUS_OK(sink->Close());
    group->files.push_back({path, 0, static_cast<int64_t>(values.size())});
  };
  write_values("segment/_data/s1.parquet", {10, 20, 30});
  write_values("segment/_data/s2.parquet", {100, 200});
  ASSERT_STATUS_OK(build());
  for (auto& file : group->files) {
    file.properties.clear();
  }

  (*props)[PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC] = true;

  std::atomic<int> data_file_opens{0};
  struct ClearWrap {
    std::shared_ptr<CountingFs> fs;
    ~ClearWrap() { fs->wrap_input = nullptr; }
  } clear_wrap{counting};
  counting->wrap_input =
      [&data_file_opens](
          const arrow::fs::FileInfo& info,
          const std::shared_ptr<arrow::io::RandomAccessFile>&) -> std::shared_ptr<arrow::io::RandomAccessFile> {
    if (!CountingFs::is_bundle(info.path())) {
      ++data_file_opens;
    }
    return nullptr;
  };

  MetadataCache cache;
  counting->counts.plaintext_tail_reads = 0;
  ASSERT_AND_ASSIGN(auto md0, cache.load_metadata<PR>(*group, group->files[0], props, {}));
  ASSERT_AND_ASSIGN(auto md1, std::move(cache.load_metadata_async<PR>(*group, group->files[1], props, {})).get());
  EXPECT_EQ(data_file_opens.load(), 0);
  EXPECT_EQ(counting->counts.plaintext_tail_reads.load(), 0);

  ASSERT_EQ(md0->row_group_infos.size(), 1);
  ASSERT_NE(md0->row_group_infos[0].column_statistics, nullptr);
  const auto& stat0 = md0->row_group_infos[0].column_statistics->at("id");
  ASSERT_TRUE(stat0.min && stat0.max && stat0.null_count.has_value());
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat0.min).value, 10);
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat0.max).value, 30);
  EXPECT_EQ(*stat0.null_count, 0U);

  ASSERT_EQ(md1->row_group_infos.size(), 1);
  ASSERT_NE(md1->row_group_infos[0].column_statistics, nullptr);
  const auto& stat1 = md1->row_group_infos[0].column_statistics->at("id");
  ASSERT_TRUE(stat1.min && stat1.max && stat1.null_count.has_value());
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat1.min).value, 100);
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat1.max).value, 200);
  EXPECT_EQ(*stat1.null_count, 0U);
}

TEST_F(FooterBundleTest, RustBackendMixedEncryptedReaderMatrix) {
  (*props)[PROPERTY_READER_PARQUET_BACKEND] = std::string("rust");
  for (int i = 0; i < 20; ++i) add(fmt::format("plain-{:02}", i), i);
  ::parquet::FileEncryptionProperties::Builder enc(aes_key);
  add("encrypted.parquet", 20, 1, enc.footer_key_metadata("aes")->build());
  ASSERT_STATUS_OK(build());
  for (auto& file : group->files) file.properties.clear();  // Exercise the file_size carried by the bundle.
  auto encrypted = group->files.back();
  for (bool keyed : {false, true}) {
    if (!keyed)
      group->files.pop_back();
    else
      group->files.push_back(encrypted);
    std::vector<int64_t> rows(group->files.size());
    std::iota(rows.begin(), rows.end(), 0);
    for (bool async : {false, true}) {
      for (bool open : {false, true}) {
        auto r = reader(keyed);
        auto before = counting->counts.gets.load();
        counting->counts.plaintext_heads = 0;
        counting->counts.plaintext_tail_reads = 0;
        if (open) {
          ASSERT_AND_ASSIGN(auto chunks,
                            async ? std::move(r->get_chunk_reader_async(0)).get() : r->get_chunk_reader(0));
          EXPECT_EQ(chunks->total_number_of_chunks(), rows.size());
        }
        for (int round = 0; round < 2; ++round) {
          ASSERT_AND_ASSIGN(auto table, async ? std::move(r->take_async(rows, 4)).get() : r->take(rows, 4));
          ASSERT_EQ(table->num_rows(), rows.size());
          for (int i = 0; i < rows.size(); ++i) {
            ASSERT_AND_ASSIGN(auto value, table->column(0)->GetScalar(i));
            EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*value).value, i);
          }
        }
        EXPECT_EQ(counting->counts.gets, before + 1);
        EXPECT_EQ(counting->counts.heads, 0);
        EXPECT_EQ(counting->counts.plaintext_heads, 0);
        EXPECT_EQ(counting->counts.plaintext_tail_reads, 0);
      }
    }
    if (!keyed) {
      group->files.push_back(encrypted);
      EXPECT_FALSE(reader()->get_chunk_reader(0).ok());
      EXPECT_FALSE(std::move(reader()->get_chunk_reader_async(0)).get().ok());
      EXPECT_FALSE(reader()->take({20}).ok());
      EXPECT_FALSE(std::move(reader()->take_async({20})).get().ok());
      group->files.pop_back();
    }
  }
}

TEST_F(FooterBundleTest, RustBackendStatisticsAndFallback) {
  (*props)[PROPERTY_READER_PARQUET_BACKEND] = std::string("rust");
  auto write_values = [&](const std::string& path, const std::vector<int32_t>& values) {
    std::filesystem::create_directories((root / path).parent_path());
    arrow::Int32Builder builder;
    for (int32_t v : values) {
      ASSERT_STATUS_OK(builder.Append(v));
    }
    ASSERT_AND_ASSIGN(auto array, builder.Finish());
    auto table = arrow::Table::Make(schema, {array});
    ASSERT_AND_ASSIGN(auto sink, fs->OpenOutputStream(path));
    ASSERT_STATUS_OK(::parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 1024,
                                                  ::parquet::WriterProperties::Builder().build(),
                                                  ::parquet::ArrowWriterProperties::Builder().store_schema()->build()));
    ASSERT_STATUS_OK(sink->Close());
    group->files.push_back({path, 0, static_cast<int64_t>(values.size())});
  };
  write_values("segment/_data/r1.parquet", {5, 15, 25});
  write_values("segment/_data/r2.parquet", {50, 150});
  ASSERT_STATUS_OK(build());
  for (auto& file : group->files) {
    file.properties.clear();
  }

  (*props)[PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC] = true;

  std::atomic<int> data_file_opens{0};
  struct ClearWrap {
    std::shared_ptr<CountingFs> fs;
    ~ClearWrap() { fs->wrap_input = nullptr; }
  } clear_wrap{counting};
  counting->wrap_input =
      [&data_file_opens](
          const arrow::fs::FileInfo& info,
          const std::shared_ptr<arrow::io::RandomAccessFile>&) -> std::shared_ptr<arrow::io::RandomAccessFile> {
    if (!CountingFs::is_bundle(info.path())) {
      ++data_file_opens;
    }
    return nullptr;
  };

  MetadataCache cache;
  counting->counts.plaintext_tail_reads = 0;
  ASSERT_AND_ASSIGN(auto md0, cache.load_metadata<PRR>(*group, group->files[0], props, {}));
  ASSERT_AND_ASSIGN(auto md1, std::move(cache.load_metadata_async<PRR>(*group, group->files[1], props, {})).get());
  EXPECT_EQ(data_file_opens.load(), 0);
  EXPECT_EQ(counting->counts.plaintext_tail_reads.load(), 0);

  ASSERT_EQ(md0->row_group_infos.size(), 1);
  ASSERT_NE(md0->row_group_infos[0].column_statistics, nullptr);
  const auto& stat0 = md0->row_group_infos[0].column_statistics->at("id");
  ASSERT_TRUE(stat0.min && stat0.max && stat0.null_count.has_value());
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat0.min).value, 5);
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat0.max).value, 25);
  EXPECT_EQ(*stat0.null_count, 0U);

  ASSERT_EQ(md1->row_group_infos.size(), 1);
  ASSERT_NE(md1->row_group_infos[0].column_statistics, nullptr);
  const auto& stat1 = md1->row_group_infos[0].column_statistics->at("id");
  ASSERT_TRUE(stat1.min && stat1.max && stat1.null_count.has_value());
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat1.min).value, 50);
  EXPECT_EQ(static_cast<const arrow::Int32Scalar&>(*stat1.max).value, 150);
  EXPECT_EQ(*stat1.null_count, 0U);

  // Size mismatch between manifest and bundle triggers fallback to native Rust open.
  counting->wrap_input = nullptr;
  auto conflict_file = group->files[0];
  conflict_file.Set(kPropertyFileSize,
                    static_cast<uint64_t>(std::filesystem::file_size(root / conflict_file.path) + 1));
  // Calling load_metadata_from_footer directly must reject the size mismatch.
  FooterBytes mismatch{std::filesystem::file_size(root / conflict_file.path), "invalid"};
  EXPECT_TRUE(PRR::MetaTrait::load_metadata_from_footer(conflict_file, mismatch, props, {}).status().IsInvalid());

  // Signed plaintext footer (PAR1 with encryption_algorithm + encrypted columns) must be rejected
  // by Rust footer parser so MetadataCache falls back to native key_retriever decryption.
  ::parquet::FileEncryptionProperties::Builder signed_enc(aes_key);
  signed_enc.set_plaintext_footer()->footer_key_metadata("aes");
  add("segment/_data/signed_plain.parquet", 77, 1, signed_enc.build());
  const auto signed_disk = root / "segment/_data/signed_plain.parquet";
  const auto signed_size = std::filesystem::file_size(signed_disk);
  std::string signed_bytes(signed_size, '\0');
  {
    std::ifstream in(signed_disk, std::ios::binary);
    in.read(signed_bytes.data(), static_cast<std::streamsize>(signed_size));
  }
  ASSERT_GE(signed_bytes.size(), 12U);
  uint32_t signed_footer_len = 0;
  std::memcpy(&signed_footer_len, signed_bytes.data() + signed_bytes.size() - 8, sizeof(signed_footer_len));
  const size_t signed_tail_bytes = static_cast<size_t>(signed_footer_len) + 8;
  ASSERT_LT(signed_tail_bytes, signed_bytes.size());
  FooterBytes signed_footer{signed_size, signed_bytes.substr(signed_bytes.size() - signed_tail_bytes)};
  EXPECT_FALSE(PRR::MetaTrait::load_metadata_from_footer(group->files.back(), signed_footer, props, {}).ok());

  // Corrupt Thrift bytes with valid PAR1 trailer must also be rejected cleanly without panicking.
  const auto plain_disk = root / "segment/_data/r1.parquet";
  const auto plain_size = std::filesystem::file_size(plain_disk);
  std::string plain_bytes(plain_size, '\0');
  {
    std::ifstream in(plain_disk, std::ios::binary);
    in.read(plain_bytes.data(), static_cast<std::streamsize>(plain_size));
  }
  uint32_t plain_footer_len = 0;
  std::memcpy(&plain_footer_len, plain_bytes.data() + plain_bytes.size() - 8, sizeof(plain_footer_len));
  const size_t plain_tail_bytes = static_cast<size_t>(plain_footer_len) + 8;
  std::string corrupt_tail = plain_bytes.substr(plain_bytes.size() - plain_tail_bytes);
  corrupt_tail[0] = static_cast<char>(corrupt_tail[0] ^ 0xFF);
  EXPECT_FALSE(
      PRR::MetaTrait::load_metadata_from_footer(group->files[0], FooterBytes{plain_size, corrupt_tail}, props, {})
          .ok());
}

TEST_F(FooterBundleTest, MalformedVortexBundlePanicReturnsErrorAndNegativeCaches) {
  constexpr int kNumFiles = 4;
  for (int i = 0; i < kNumFiles; ++i) {
    add(fmt::format("segment/_data/vp-{:02}.parquet", i), i + 200);
  }
  // Force multiple chunks within one shard so Vortex emits ChunkedLayout nodes in the footer.
  ASSERT_STATUS_OK(build({.row_group_bytes = 1, .max_shard_bytes = 1024 * 1024}));
  ASSERT_EQ(group->footer_bundles.size(), 1);

  const auto bundle_disk = root / group->footer_bundles[0].path;
  std::string raw;
  {
    std::ifstream in(bundle_disk, std::ios::binary);
    raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  ASSERT_GT(raw.size(), 32U);

  auto bundle_schema =
      arrow::schema({arrow::field("path", arrow::utf8(), false), arrow::field("file_size", arrow::uint64(), false),
                     arrow::field("footer_bytes", arrow::binary(), false)});

  // Mutate a ChunkedLayout / child FlatLayout row_count in the Vortex footer flatbuffer so
  // Vortex's ChunkedLayout::new assert_eq!("Row count mismatch") panics inside open_buffer.
  const uint64_t expected_rows = kNumFiles;
  const uint64_t mutated_rows = kNumFiles + 1;
  std::string needle(sizeof(expected_rows), '\0');
  std::string replacement(sizeof(mutated_rows), '\0');
  std::memcpy(needle.data(), &expected_rows, sizeof(expected_rows));
  std::memcpy(replacement.data(), &mutated_rows, sizeof(mutated_rows));

  std::string panicking_bundle;
  std::ostringstream diag;
  for (size_t pos = raw.size() - 8 - needle.size(); pos > 4; --pos) {
    if (std::memcmp(raw.data() + pos, needle.data(), needle.size()) != 0) {
      continue;
    }
    std::string candidate = raw;
    std::memcpy(candidate.data() + pos, replacement.data(), replacement.size());

    ArrowSchema c_schema{};
    ASSERT_STATUS_OK(arrow::ExportSchema(*bundle_schema, &c_schema));
    auto res = vortex::ReadVortexBuffer(reinterpret_cast<const uint8_t*>(candidate.data()), candidate.size(), c_schema);
    diag << "pos=" << pos << " status=" << (res.ok() ? "OK" : res.status().ToString()) << "\n";
    if (!res.ok() && res.status().message().find("read_vortex_buffer panicked") != std::string::npos) {
      panicking_bundle = std::move(candidate);
      break;
    }
    if (res.ok() && res->release) {
      res->release(&*res);
    }
  }
  ASSERT_FALSE(panicking_bundle.empty()) << "Failed to construct a Vortex buffer that triggers ChunkedLayout panic:\n"
                                         << diag.str();

  // Also verify an out-of-bounds postscript with valid VTXF EOF returns an error without aborting.
  {
    std::string oob_postscript(32, '\0');
    const uint16_t version = 1;
    const uint16_t ps_len = 0xFFFF;
    std::memcpy(oob_postscript.data() + 24, &version, sizeof(version));
    std::memcpy(oob_postscript.data() + 26, &ps_len, sizeof(ps_len));
    std::memcpy(oob_postscript.data() + 28, "VTXF", 4);
    ArrowSchema c_schema{};
    ASSERT_STATUS_OK(arrow::ExportSchema(*bundle_schema, &c_schema));
    auto res = vortex::ReadVortexBuffer(reinterpret_cast<const uint8_t*>(oob_postscript.data()), oob_postscript.size(),
                                        c_schema);
    EXPECT_FALSE(res.ok());
  }

  // Write the panic-triggering bundle to disk and verify Reader negative-caches it and falls back cleanly.
  {
    std::ofstream out(bundle_disk, std::ios::binary | std::ios::trunc);
    out.write(panicking_bundle.data(), static_cast<std::streamsize>(panicking_bundle.size()));
  }
  const auto before_gets = counting->counts.gets.load();
  auto r = reader();
  ASSERT_AND_ASSIGN(auto chunks, r->get_chunk_reader(0));
  EXPECT_EQ(chunks->total_number_of_chunks(), kNumFiles);
  EXPECT_EQ(counting->counts.gets.load(), before_gets + 1);
  ASSERT_AND_ASSIGN(auto batch, chunks->get_chunk(0));
  EXPECT_EQ(batch->num_rows(), 1);
}

TEST_F(FooterBundleTest, OpenOutputStreamFailureDoesNotDeleteUncreatedShard) {
  add("segment/_data/o1.parquet", 1);
  add("segment/_data/o2.parquet", 2);
  add("segment/_data/o3.parquet", 3);

  struct ClearFailOpen {
    std::shared_ptr<CountingFs> fs;
    ~ClearFailOpen() { fs->fail_open_output = nullptr; }
  } clear_fail_open{counting};

  // Case 1: first shard fails in OpenOutputStream before creating any file -> zero DeleteFile calls.
  counting->deleted_bundles.clear();
  counting->fail_open_output = [](const std::string&) {
    return arrow::Status::IOError("injected first-shard open failure");
  };
  ASSERT_STATUS_OK(build());
  EXPECT_TRUE(group->footer_bundles.empty());
  EXPECT_TRUE(counting->deleted_bundles.empty());

  // Case 2: multi-shard build where shard 1 succeeds and shard 2 fails in OpenOutputStream ->
  // only shard 1 is deleted, never the uncreated shard 2 path.
  counting->deleted_bundles.clear();
  std::string first_shard_path;
  std::string failed_second_shard_path;
  std::atomic<int> open_attempts{0};
  counting->fail_open_output = [&](const std::string& path) {
    int attempt = open_attempts.fetch_add(1);
    if (attempt == 0) {
      first_shard_path = path;
      return arrow::Status::OK();
    }
    if (attempt == 1) {
      failed_second_shard_path = path;
      return arrow::Status::IOError("injected second-shard open failure");
    }
    return arrow::Status::OK();
  };
  ASSERT_STATUS_OK(build({.row_group_bytes = 1, .max_shard_bytes = 1}));
  EXPECT_GE(open_attempts.load(), 2);
  EXPECT_TRUE(group->footer_bundles.empty());
  EXPECT_FALSE(first_shard_path.empty());
  EXPECT_FALSE(failed_second_shard_path.empty());
  ASSERT_EQ(counting->deleted_bundles.size(), 1U);
  EXPECT_EQ(counting->deleted_bundles[0], first_shard_path);
  EXPECT_NE(counting->deleted_bundles[0], failed_second_shard_path);

  const auto metadata_dir = root / "segment" / "_metadata";
  int remaining_bundles = 0;
  if (std::filesystem::exists(metadata_dir)) {
    for (const auto& entry : std::filesystem::directory_iterator(metadata_dir)) {
      if (CountingFs::is_bundle(entry.path().string())) {
        ++remaining_bundles;
      }
    }
  }
  EXPECT_EQ(remaining_bundles, 0);
}
}  // namespace
}  // namespace milvus_storage::test
