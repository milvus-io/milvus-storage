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

#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <sstream>

#include <arrow/api.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/api.h>
#include <avro/DataFile.hh>
#include <avro/Generic.hh>
#include <avro/Stream.hh>

#include "milvus-storage/column_groups.h"
#include "milvus-storage/common/config.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/manifest.h"
#include "test_env.h"

namespace milvus_storage::test {

using namespace milvus_storage::api;

class ManifestTest : public ::testing::Test {
  protected:
  void SetUp() override {
    Manifest::CleanCache();
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));

    base_path_ = GetTestBasePath("manifest-test");
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));
  }

  void TearDown() override { ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_)); }

  // Helper: write manifest and read it back via WriteTo/ReadFrom
  std::shared_ptr<Manifest> RoundTrip(const Manifest& manifest, size_t version = 1) {
    std::string path = get_manifest_filepath(base_path_, version);
    auto status = Manifest::WriteTo(fs_, path, manifest);
    EXPECT_TRUE(status.ok()) << status.ToString();
    Manifest::CleanCache();
    auto result = Manifest::ReadFrom(fs_, path);
    EXPECT_TRUE(result.ok()) << result.status().ToString();
    return std::move(result).ValueOrDie();
  }

  // Helper: make a column group with specified columns, format, and files
  static std::shared_ptr<ColumnGroup> MakeCG(std::vector<std::string> columns,
                                             const std::string& format,
                                             std::vector<ColumnGroupFile> files) {
    auto cg = std::make_shared<ColumnGroup>();
    cg->columns = std::move(columns);
    cg->format = format;
    cg->files = std::move(files);
    return cg;
  }

  protected:
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  api::Properties properties_;
  std::string base_path_;
};

// ---------- Read-Write Roundtrip Tests ----------

TEST_F(ManifestTest, KnownSizeSkipsMetadataLookup) {
  class SizeOnlyFileSystem final : public arrow::fs::SubTreeFileSystem {
 public:
    explicit SizeOnlyFileSystem(const ArrowFileSystemPtr& fs) : SubTreeFileSystem("", fs) {}
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string&) override {
      return arrow::Status::IOError("Opening without a size would require HEAD");
    }
    arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(
        const arrow::fs::FileInfo& info) override {
      if (info.size() <= 0 || info.type() != arrow::fs::FileType::File) {
        return arrow::Status::Invalid("Expected known manifest size");
      }
      return SubTreeFileSystem::OpenInputFile(info);
    }
  };
  const auto path = get_manifest_filepath(base_path_, 1);
  Manifest manifest({}, {{get_delta_filepath(base_path_, "delete"), DeltaLogType::PRIMARY_KEY, 7, 0, 0}});
  int64_t size = -1;
  ASSERT_STATUS_OK(Manifest::WriteTo(fs_, path, manifest, &size));
  ASSERT_AND_ASSIGN(auto info, fs_->GetFileInfo(path));
  ASSERT_EQ(size, info.size());
  ASSERT_GT(size, 0);

  auto sized_fs = std::make_shared<SizeOnlyFileSystem>(fs_);
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto read, Manifest::ReadFrom(sized_fs, path, size));
  ASSERT_EQ(read->deltaLogs().size(), 1);
  EXPECT_EQ(read->deltaLogs()[0].num_entries, 7);
  Manifest::CleanCache();
  EXPECT_FALSE(Manifest::ReadFrom(sized_fs, path).ok());

  // A failed conditional write must not publish a size.
  size = -1;
  EXPECT_TRUE(Manifest::WriteTo(fs_, path, manifest, &size).IsAlreadyExists());
  EXPECT_EQ(size, -1);
}

TEST_F(ManifestTest, EmptyManifestRoundTrip) {
  Manifest manifest;
  auto read_back = RoundTrip(manifest);
  ASSERT_NE(read_back, nullptr);
  EXPECT_TRUE(read_back->columnGroups().empty());
  EXPECT_TRUE(read_back->deltaLogs().empty());
  EXPECT_TRUE(read_back->stats().empty());
  EXPECT_TRUE(read_back->indexes().empty());
  EXPECT_TRUE(read_back->lobFiles().empty());
  EXPECT_EQ(read_back->summary().file_size_missing_mask, 0);
  EXPECT_EQ(read_back->summary().memory_size_missing_mask, 0);

  manifest.deltaLogs().emplace_back("marker", DeltaLogType::PRIMARY_KEY, 0, 0, 0);
  manifest.stats()["metadata-only"].metadata["version"] = "1";
  manifest.voeGroups().push_back({0, {}, {}});
  ASSERT_AND_ASSIGN(const auto summary, manifest.ComputeSummary());
  EXPECT_EQ(summary.file_size_missing_mask, 0);
  EXPECT_EQ(summary.memory_size_missing_mask, 0);
}

TEST_F(ManifestTest, IndexPathsUnderPrefixRoundTrip) {
  for (const std::string root : {"", "R/", "tenant/root/"}) {
    auto bucket = std::make_shared<arrow::fs::SubTreeFileSystem>(base_path_, fs_);
    const auto segment = root + "insert_log/C/P/S";
    ASSERT_STATUS_OK(bucket->CreateDir(get_manifest_path(segment), true));
    const std::vector<std::string> suffixes = {"plain", "nested/file",       "directory/",
                                               "./dot", "nested/../sibling", "..hidden"};
    Manifest manifest;
    for (const auto& suffix : suffixes) {
      manifest.indexes().push_back(Index{.path = suffix});
    }
    for (int version = 1; version <= 3; ++version) {
      const auto path = get_manifest_filepath(segment, version);
      ASSERT_STATUS_OK(Manifest::WriteTo(bucket, path, manifest));
      Manifest::CleanCache();
      ASSERT_AND_ASSIGN(auto read, Manifest::ReadFrom(bucket, path));
      ASSERT_EQ(read->indexes().size(), suffixes.size());
      for (size_t i = 0; i < suffixes.size(); ++i) {
        EXPECT_EQ(read->indexes()[i].path,
                  (std::filesystem::path(segment) / "_index" / suffixes[i]).lexically_normal().string());
      }
      ASSERT_AND_ASSIGN(auto input, bucket->OpenInputFile(path));
      ASSERT_AND_ASSIGN(auto size, input->GetSize());
      ASSERT_AND_ASSIGN(auto buffer, input->Read(size));
      ASSERT_STATUS_OK(input->Close());
      std::istringstream stream(buffer->ToString());
      Manifest raw;
      ASSERT_STATUS_OK(raw.deserialize(stream));
      ASSERT_EQ(raw.indexes().size(), suffixes.size());
      for (size_t i = 0; i < suffixes.size(); ++i) {
        EXPECT_EQ(raw.indexes()[i].path,
                  version == 1 ? suffixes[i] : std::filesystem::path(suffixes[i]).lexically_normal().string());
      }
      manifest = *read;
    }
  }
}

TEST_F(ManifestTest, WriteToPreservesRelativeIndexPaths) {
  const auto path = get_manifest_filepath(base_path_, 1);
  Manifest manifest({}, {}, {}, {Index{.path = "../index_files/A"}});
  ASSERT_STATUS_OK(Manifest::WriteTo(fs_, path, manifest));
  ASSERT_AND_ASSIGN(auto input, fs_->OpenInputFile(path));
  ASSERT_AND_ASSIGN(auto size, input->GetSize());
  ASSERT_AND_ASSIGN(auto buffer, input->Read(size));
  ASSERT_STATUS_OK(input->Close());
  std::istringstream stream(buffer->ToString());
  Manifest raw;
  ASSERT_STATUS_OK(raw.deserialize(stream));
  ASSERT_EQ(raw.indexes().size(), 1);
  EXPECT_EQ(raw.indexes()[0].path, "../index_files/A");
}

TEST_F(ManifestTest, IndexPathsRebaseWhenStoredManifestIsCopied) {
  Manifest manifest({}, {}, {}, {Index{.path = base_path_ + "/_index/plain"}});
  RoundTrip(manifest);
  const auto new_base = base_path_ + "/new-segment";
  ASSERT_STATUS_OK(fs_->CreateDir(get_manifest_path(new_base), true));
  const auto destination = get_manifest_filepath(new_base, 1);
  ASSERT_STATUS_OK(fs_->CopyFile(get_manifest_filepath(base_path_, 1), destination));
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto moved, Manifest::ReadFrom(fs_, destination));
  EXPECT_EQ(moved->indexes()[0].path, new_base + "/_index/plain");
  ASSERT_STATUS_OK(Manifest::WriteTo(fs_, get_manifest_filepath(new_base, 2), *moved));
}

TEST_F(ManifestTest, VoeFilesBelongToTheCopiedSegment) {
  Manifest original;
  original.voeGroups().push_back({0, {101}, {base_path_ + "/_voe/a", "b.voe"}});
  RoundTrip(original);

  const auto moved_base = base_path_ + "/copy";
  ASSERT_STATUS_OK(fs_->CreateDir(get_manifest_path(moved_base), true));
  const auto destination = get_manifest_filepath(moved_base, 1);
  ASSERT_STATUS_OK(fs_->CopyFile(get_manifest_filepath(base_path_, 1), destination));
  ASSERT_AND_ASSIGN(auto copy, Manifest::ReadFrom(fs_, destination));
  ASSERT_EQ(copy->voeGroups().size(), 1);
  EXPECT_EQ(copy->voeGroups()[0].files, (std::vector<std::string>{moved_base + "/_voe/a", moved_base + "/_voe/b.voe"}));

  original.voeGroups()[0].files = {base_path_ + "/_voe_other/a"};
  EXPECT_TRUE(Manifest::WriteTo(fs_, get_manifest_filepath(base_path_, 2), original).IsInvalid());
}

TEST_F(ManifestTest, LocalAbsoluteIndexPathsRemainSupported) {
  if (IsCloudEnv()) {
    GTEST_SKIP() << "Local absolute paths use a local filesystem";
  }
  auto* subtree = dynamic_cast<arrow::fs::SubTreeFileSystem*>(fs_.get());
  ASSERT_NE(subtree, nullptr);
  auto local = std::make_shared<arrow::fs::LocalFileSystem>();
  const auto segment = (std::filesystem::path(subtree->base_path()) / base_path_ / "absolute").string();
  const auto path = get_manifest_filepath(segment, 1);
  Manifest manifest({}, {}, {}, {Index{.path = segment + "/_index/plain"}});
  ASSERT_STATUS_OK(Manifest::WriteTo(local, path, manifest));
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto read, Manifest::ReadFrom(local, path));
  EXPECT_EQ(read->indexes()[0].path, manifest.indexes()[0].path);
  read->indexes()[0].path = segment + "/index_files/A";
  ASSERT_STATUS_OK(Manifest::WriteTo(local, get_manifest_filepath(segment, 2), *read));
  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto external, Manifest::ReadFrom(local, get_manifest_filepath(segment, 2)));
  EXPECT_EQ(external->indexes()[0].path, segment + "/index_files/A");
}

TEST_F(ManifestTest, VoeFilenamesStayInsideSegment) {
  Manifest manifest;
  manifest.voeGroups().push_back({0, {101}, {"shared"}});
  std::ostringstream output;
  ASSERT_STATUS_OK(manifest.serialize(output));

  auto bytes = output.str();
  const auto pos = bytes.find("shared");
  ASSERT_NE(pos, std::string::npos);
  std::istringstream input(bytes.replace(pos, 3, "../"));
  EXPECT_TRUE(manifest.deserialize(input).IsInvalid());
  EXPECT_TRUE(manifest.voeGroups().empty());
}

TEST_F(ManifestTest, ColumnGroupsRoundTrip) {
  auto cg = MakeCG({"id", "name"}, LOON_FORMAT_PARQUET,
                   {{.path = get_data_filepath(base_path_, "file1.parquet"), .start_index = 0, .end_index = 100}});

  Manifest manifest({cg});
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->columnGroups().size(), 1);
  auto& rcg = read_back->columnGroups()[0];
  EXPECT_EQ(rcg->columns.size(), 2);
  EXPECT_EQ(rcg->columns[0], "id");
  EXPECT_EQ(rcg->columns[1], "name");
  EXPECT_EQ(rcg->format, LOON_FORMAT_PARQUET);
  ASSERT_EQ(rcg->files.size(), 1);
  EXPECT_EQ(rcg->files[0].start_index, 0);
  EXPECT_EQ(rcg->files[0].end_index, 100);
}

TEST_F(ManifestTest, DeltaLogsRoundTrip) {
  const DeltaLog d1{get_delta_filepath(base_path_, "del1.parquet"), DeltaLogType::PRIMARY_KEY, 50, 0, 0};
  DeltaLog d2{get_delta_filepath(base_path_, "del2.parquet"), DeltaLogType::POSITIONAL, 30, 5000000000, 6000000000};
  d2.properties = {{"codec", "zstd"}};
  const DeltaLog d3{get_delta_filepath(base_path_, "del3.parquet"), DeltaLogType::EQUALITY, 10, 512, 1024};

  Manifest manifest({}, {d1, d2, d3});
  ASSERT_AND_ASSIGN(manifest.summary(), manifest.ComputeSummary());
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->deltaLogs().size(), 3);
  EXPECT_EQ(read_back->summary().file_size_missing_mask, DELTA_LOG);
  EXPECT_EQ(read_back->summary().memory_size_missing_mask, DELTA_LOG);
  EXPECT_EQ(read_back->deltaLogs()[0].type, DeltaLogType::PRIMARY_KEY);
  EXPECT_EQ(read_back->deltaLogs()[0].num_entries, 50);
  EXPECT_EQ(read_back->deltaLogs()[0].file_size, 0);
  EXPECT_EQ(read_back->deltaLogs()[0].memory_size, 0);
  EXPECT_TRUE(read_back->deltaLogs()[0].properties.empty());
  EXPECT_EQ(read_back->deltaLogs()[1].type, DeltaLogType::POSITIONAL);
  EXPECT_EQ(read_back->deltaLogs()[1].num_entries, 30);
  EXPECT_EQ(read_back->deltaLogs()[1].file_size, d2.file_size);
  EXPECT_EQ(read_back->deltaLogs()[1].memory_size, d2.memory_size);
  EXPECT_EQ(read_back->deltaLogs()[1].properties, d2.properties);
  EXPECT_EQ(read_back->deltaLogs()[2].type, DeltaLogType::EQUALITY);
  EXPECT_EQ(read_back->deltaLogs()[2].num_entries, 10);
  EXPECT_EQ(read_back->deltaLogs()[2].file_size, d3.file_size);
  EXPECT_EQ(read_back->deltaLogs()[2].memory_size, d3.memory_size);
  EXPECT_EQ(read_back->deltaLogs()[2].properties, d3.properties);

  auto& delta = manifest.deltaLogs()[0];
  for (auto* size : {&delta.file_size, &delta.memory_size}) {
    *size = -1;
    std::ostringstream output;
    EXPECT_TRUE(manifest.serialize(output).IsInvalid());
    EXPECT_TRUE(output.str().empty());
    *size = 0;
  }
}

TEST_F(ManifestTest, StatsRoundTrip) {
  const Statistics stat1{
      {get_stats_filepath(base_path_, "bloom_100.bin"), get_stats_filepath(base_path_, "bloom_101.bin")},
      5000000000,
      6000000000,
      {{"type", "bloom_filter"}, {"fpp", "0.01"}}};
  const Statistics stat2{{get_stats_filepath(base_path_, "bm25_101.bin")}, 0, 0};

  std::map<std::string, Statistics> stats = {{"bloom_filter.100", stat1}, {"bm25.101", stat2}};

  Manifest manifest({}, {}, stats);
  ASSERT_AND_ASSIGN(manifest.summary(), manifest.ComputeSummary());
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->stats().size(), 2);
  EXPECT_EQ(read_back->summary().file_size_missing_mask, STATS);
  EXPECT_EQ(read_back->summary().memory_size_missing_mask, STATS);

  auto& rs1 = read_back->stats().at("bloom_filter.100");
  EXPECT_EQ(rs1.paths.size(), 2);
  EXPECT_EQ(rs1.file_size, stat1.file_size);
  EXPECT_EQ(rs1.memory_size, stat1.memory_size);
  EXPECT_EQ(rs1.metadata.at("type"), "bloom_filter");
  EXPECT_EQ(rs1.metadata.at("fpp"), "0.01");

  auto& rs2 = read_back->stats().at("bm25.101");
  EXPECT_EQ(rs2.paths.size(), 1);
  EXPECT_EQ(rs2.file_size, 0);
  EXPECT_EQ(rs2.memory_size, 0);
  EXPECT_TRUE(rs2.metadata.empty());

  auto& stat = manifest.stats().at("bm25.101");
  for (auto* size : {&stat.file_size, &stat.memory_size}) {
    *size = -1;
    std::ostringstream output;
    EXPECT_TRUE(manifest.serialize(output).IsInvalid());
    EXPECT_TRUE(output.str().empty());
    *size = 0;
  }
}

TEST_F(ManifestTest, IndexesRoundTrip) {
  Index idx1{.column_name = "vector",
             .index_name = "vector_hnsw",
             .index_type = "hnsw",
             .path = get_index_filepath(base_path_, "vec_hnsw"),
             .field_id = 100,
             .index_id = 200,
             .build_id = 300,
             .index_version = 4,
             .num_rows = 1000,
             .serialized_size = 1024,
             .mem_size = 2048,
             .current_index_version = 15,
             .current_scalar_index_version = 7,
             .index_store_path_version = 1,
             .index_file_keys = {"index.bin", "raw_data.bin"},
             .properties = {{"M", "16"}, {"ef_construction", "128"}}};

  Index idx2{.column_name = "id",
             .index_type = "inverted",
             .path = get_index_filepath(base_path_, "id_inverted.idx"),
             .properties = {}};

  Manifest manifest({}, {}, {}, {idx1, idx2});
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->indexes().size(), 2);
  const Index* found_hnsw = read_back->getIndex("vector", "hnsw");
  ASSERT_NE(found_hnsw, nullptr);
  EXPECT_EQ(found_hnsw->index_name, idx1.index_name);
  EXPECT_EQ(found_hnsw->path, idx1.path);
  EXPECT_EQ(found_hnsw->field_id, idx1.field_id);
  EXPECT_EQ(found_hnsw->index_id, idx1.index_id);
  EXPECT_EQ(found_hnsw->build_id, idx1.build_id);
  EXPECT_EQ(found_hnsw->index_version, idx1.index_version);
  EXPECT_EQ(found_hnsw->num_rows, idx1.num_rows);
  EXPECT_EQ(found_hnsw->serialized_size, idx1.serialized_size);
  EXPECT_EQ(found_hnsw->mem_size, idx1.mem_size);
  EXPECT_EQ(found_hnsw->current_index_version, idx1.current_index_version);
  EXPECT_EQ(found_hnsw->current_scalar_index_version, idx1.current_scalar_index_version);
  EXPECT_EQ(found_hnsw->index_store_path_version, idx1.index_store_path_version);
  EXPECT_EQ(found_hnsw->index_file_keys, idx1.index_file_keys);
  EXPECT_EQ(found_hnsw->properties.at("M"), "16");
  EXPECT_EQ(found_hnsw->properties.at("ef_construction"), "128");

  const Index* found_inv = read_back->getIndex("id", "inverted");
  ASSERT_NE(found_inv, nullptr);
  EXPECT_EQ(found_inv->field_id, 0);
  EXPECT_TRUE(found_inv->index_file_keys.empty());
  EXPECT_TRUE(found_inv->properties.empty());
}

TEST_F(ManifestTest, LobFilesRoundTrip) {
  // LOB files live at partition level: base_path/../lobs/{field_id}/_data/
  // After normalization, the absolute path starts with "lobs/" for base_path_ = "manifest-test"
  std::string lob_prefix = std::filesystem::path(base_path_).parent_path().string();
  if (!lob_prefix.empty())
    lob_prefix += "/";
  lob_prefix += "lobs/";

  LobFileInfo lob1{lob_prefix + "101/_data/lob_001.vortex", 101, 1000, 900, 1048576, 2097152};
  LobFileInfo lob2{lob_prefix + "101/_data/lob_002.vortex", 101, 2000, 1800, 2097152, 4194304};
  LobFileInfo lob3{lob_prefix + "102/_data/lob_001.vortex", 102, 500, 450, 524288, 1048576};

  Manifest manifest({}, {}, {}, {}, {lob1, lob2, lob3});
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->lobFiles().size(), 3);

  EXPECT_EQ(read_back->lobFiles()[0].path, lob1.path);
  EXPECT_EQ(read_back->lobFiles()[0].field_id, 101);
  EXPECT_EQ(read_back->lobFiles()[0].total_rows, 1000);
  EXPECT_EQ(read_back->lobFiles()[0].valid_rows, 900);
  EXPECT_EQ(read_back->lobFiles()[0].file_size_bytes, 1048576);

  EXPECT_EQ(read_back->lobFiles()[1].path, lob2.path);
  EXPECT_EQ(read_back->lobFiles()[1].total_rows, 2000);

  EXPECT_EQ(read_back->lobFiles()[2].field_id, 102);
  EXPECT_EQ(read_back->lobFiles()[2].file_size_bytes, 524288);

  // getLobFilesForField filtering
  auto field101 = read_back->getLobFilesForField(101);
  ASSERT_EQ(field101.size(), 2);

  auto field102 = read_back->getLobFilesForField(102);
  ASSERT_EQ(field102.size(), 1);

  EXPECT_TRUE(read_back->getLobFilesForField(999).empty());
}

TEST_F(ManifestTest, FullManifestRoundTrip) {
  // Populate all fields
  auto cg1 =
      MakeCG({"id", "name"}, LOON_FORMAT_PARQUET,
             {{.path = get_data_filepath(base_path_, "cg1_part0.parquet"), .start_index = 0, .end_index = 500},
              {.path = get_data_filepath(base_path_, "cg1_part1.parquet"), .start_index = 500, .end_index = 1000}});
  auto cg2 = MakeCG({"value", "vector"}, LOON_FORMAT_PARQUET,
                    {{.path = get_data_filepath(base_path_, "cg2.parquet"), .start_index = 0, .end_index = 1000}});

  std::vector<DeltaLog> deltas = {{get_delta_filepath(base_path_, "del.parquet"), DeltaLogType::PRIMARY_KEY, 20, 0, 0}};

  Statistics stat;
  stat.paths = {get_stats_filepath(base_path_, "bloom.bin")};
  stat.metadata = {{"version", "1"}};
  std::map<std::string, Statistics> stats = {{"bloom_filter.100", stat}};

  std::vector<Index> indexes = {{.column_name = "vector",
                                 .index_type = "hnsw",
                                 .path = get_index_filepath(base_path_, "vec.idx"),
                                 .properties = {{"M", "16"}}}};

  std::string lob_prefix = std::filesystem::path(base_path_).parent_path().string();
  if (!lob_prefix.empty())
    lob_prefix += "/";
  lob_prefix += "lobs/";
  std::vector<LobFileInfo> lob_files = {{lob_prefix + "100/_data/lob_001.vortex", 100, 500, 480, 65536, 131072}};

  cg1->files[0].Set(kPropertyFileSize, 101);
  cg1->files[0].Set(kPropertyColumnUncompressedSizes, R"({"id":111,"name":222})");
  Manifest manifest({cg1, cg2}, deltas, stats, indexes, lob_files);
  ASSERT_AND_ASSIGN(manifest.summary(), manifest.ComputeSummary());
  auto read_back = RoundTrip(manifest);
  EXPECT_EQ(read_back->summary().file_size, 65536 + 101);
  EXPECT_EQ(read_back->summary().memory_size, 131072 + 333);
  EXPECT_EQ(read_back->summary().file_size_missing_mask, COLUMN_GROUP | DELTA_LOG | STATS | INDEX);
  EXPECT_EQ(read_back->summary().memory_size_missing_mask, COLUMN_GROUP | DELTA_LOG | STATS | INDEX);

  EXPECT_EQ(read_back->columnGroups().size(), 2);
  EXPECT_EQ(read_back->deltaLogs().size(), 1);
  EXPECT_EQ(read_back->stats().size(), 1);
  EXPECT_EQ(read_back->indexes().size(), 1);
  EXPECT_EQ(read_back->lobFiles().size(), 1);

  // Verify multi-file column group
  EXPECT_EQ(read_back->columnGroups()[0]->files.size(), 2);
  EXPECT_EQ(read_back->columnGroups()[0]->files[0].end_index, 500);
  EXPECT_EQ(read_back->columnGroups()[0]->files[1].start_index, 500);

  // Verify LOB file
  EXPECT_EQ(read_back->lobFiles()[0].field_id, 100);
  EXPECT_EQ(read_back->lobFiles()[0].total_rows, 500);
}

TEST_F(ManifestTest, SummaryMergesDuplicateFileMetadata) {
  const auto a = MakeCG(
      {"a"}, LOON_FORMAT_PARQUET,
      {{.path = "shared", .start_index = 0, .end_index = 3}, {.path = "shared", .start_index = 3, .end_index = 6}});
  const auto b = MakeCG({"b"}, LOON_FORMAT_PARQUET, {{.path = "shared", .end_index = 6}});
  a->files[1].Set(kPropertyFileSize, 10);
  b->files[0].Set(kPropertyFileSize, 10);
  Manifest manifest({a, b}, {}, {}, {}, {{"lob", 101, 6, 5, 20, 0}, {"lob", 101, 6, 4, 0, 50}});

  // With no column sizes, still count the file once and validate all its references.
  ASSERT_AND_ASSIGN(const auto missing, manifest.ComputeSummary());
  EXPECT_EQ(missing.file_size, 30);
  EXPECT_EQ(missing.memory_size, 50);
  EXPECT_EQ(missing.file_size_missing_mask, 0);
  EXPECT_EQ(missing.memory_size_missing_mask, COLUMN_GROUP);
  b->files[0].Set(kPropertyFileSize, 11);
  EXPECT_TRUE(manifest.ComputeSummary().status().IsInvalid());
  b->files[0].Set(kPropertyFileSize, 10);

  a->files[0].Set(kPropertyColumnUncompressedSizes, R"({"a":30,"b":40,"dropped":9})");
  a->files[1].Set(kPropertyColumnUncompressedSizes, R"({"a":30})");
  for (int i = 0; i < 2; ++i) {
    ASSERT_AND_ASSIGN(const auto summary, manifest.ComputeSummary());
    EXPECT_EQ(summary.file_size, 30);
    EXPECT_EQ(summary.memory_size, 120);
    EXPECT_EQ(summary.file_size_missing_mask, 0);
    EXPECT_EQ(summary.memory_size_missing_mask, 0);
    std::swap(manifest.columnGroups().front(), manifest.columnGroups().back());
    std::swap(manifest.lobFiles().front(), manifest.lobFiles().back());
  }

  // A shared path cannot hide conflicting measurements or invalid metadata.
  b->files[0].Set(kPropertyColumnUncompressedSizes, R"({"b":41})");
  EXPECT_TRUE(manifest.ComputeSummary().status().IsInvalid());
  b->files[0].Set(kPropertyColumnUncompressedSizes, "bad-json");
  EXPECT_TRUE(manifest.ComputeSummary().status().IsInvalid());
  b->files[0].Set(kPropertyColumnUncompressedSizes, R"({"b":40})");
  manifest.lobFiles()[1].file_size_bytes = 21;
  EXPECT_TRUE(manifest.ComputeSummary().status().IsInvalid());
  manifest.lobFiles()[1].file_size_bytes = 20;
  manifest.lobFiles()[0].total_bytes = 51;
  EXPECT_TRUE(manifest.ComputeSummary().status().IsInvalid());
}

TEST_F(ManifestTest, RejectsInvalidSummarySizes) {
  const auto max = std::numeric_limits<int64_t>::max();
  Manifest manifest({}, {{"delta", DeltaLogType::PRIMARY_KEY, 1, max, max}});
  ASSERT_AND_ASSIGN(const auto valid, manifest.ComputeSummary());
  EXPECT_EQ(valid.file_size, max);
  EXPECT_EQ(valid.memory_size, max);
  for (const auto& stat : {Statistics{{"file"}, 1, 0}, Statistics{{"memory"}, 0, 1}}) {
    manifest.stats()["stat"] = stat;
    EXPECT_TRUE(manifest.ComputeSummary().status().IsInvalid());
  }
  for (const auto& summary : {ManifestSummary{-1, 0}, ManifestSummary{0, -1}, ManifestSummary{0, 0, 1U << 31, 0},
                              ManifestSummary{0, 0, 0, 1U << 31}}) {
    Manifest invalid;
    invalid.summary() = summary;
    std::ostringstream output;
    EXPECT_TRUE(invalid.serialize(output).IsInvalid());
    EXPECT_TRUE(output.str().empty());
  }

  auto cg = MakeCG({"id"}, LOON_FORMAT_PARQUET, {{.path = "data"}});
  for (const auto* sizes : {"bad-json", R"({"id":-1})", R"({"id":null})", R"({"id":9223372036854775808})"}) {
    cg->files[0].Set(kPropertyColumnUncompressedSizes, sizes);
    EXPECT_TRUE(Manifest({cg}).ComputeSummary().status().IsInvalid());
  }
  cg->files[0].properties.clear();
  for (const auto* size : {"bad", "-1", "9223372036854775808"}) {
    cg->files[0].Set(kPropertyFileSize, size);
    EXPECT_TRUE(Manifest({cg}).ComputeSummary().status().IsInvalid());
  }

  std::stringstream source;
  ASSERT_STATUS_OK(Manifest{}.serialize(source));
  avro::DataFileReader<avro::GenericDatum> reader(avro::istreamInputStream(source));
  for (const auto* field : {"file_size_missing_mask", "memory_size_missing_mask"}) {
    avro::GenericDatum datum(reader.dataSchema());
    auto& summary = datum.value<avro::GenericRecord>().field("summary").value<avro::GenericRecord>();
    summary.field(field).value<int32_t>() = -1;
    std::stringstream stream;
    avro::DataFileWriter<avro::GenericDatum> writer(avro::ostreamOutputStream(stream), reader.dataSchema());
    writer.write(datum);
    writer.close();

    Manifest decoded;
    const auto status = decoded.deserialize(stream);
    ASSERT_TRUE(status.IsInvalid()) << status;
    EXPECT_EQ(status.message(), "Manifest summary masks must be nonnegative");
    EXPECT_EQ(decoded.summary().file_size_missing_mask, 0);
    EXPECT_EQ(decoded.summary().memory_size_missing_mask, 0);
  }
}

// ---------- Column Group Policy Tests ----------

TEST_F(ManifestTest, SingleColumnGroupPolicy) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_PARQUET, schema));

  auto groups = policy->get_column_groups();
  ASSERT_EQ(groups.size(), 1);
  EXPECT_EQ(groups[0]->columns.size(), 4);
  EXPECT_EQ(groups[0]->format, LOON_FORMAT_PARQUET);

  // RoundTrip with policy-generated column groups
  Manifest manifest(groups);
  auto read_back = RoundTrip(manifest);
  ASSERT_EQ(read_back->columnGroups().size(), 1);
  EXPECT_EQ(read_back->columnGroups()[0]->columns.size(), 4);
}

TEST_F(ManifestTest, SchemaBasedColumnGroupPolicy) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  // "id|value" in group 1, "name" in group 2, "vector" in group 3
  ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy("id|value,name,vector", LOON_FORMAT_PARQUET, schema));

  auto groups = policy->get_column_groups();
  ASSERT_EQ(groups.size(), 3);

  // Verify each group has the expected columns
  EXPECT_EQ(groups[0]->columns.size(), 2);  // id, value
  EXPECT_EQ(groups[1]->columns.size(), 1);  // name
  EXPECT_EQ(groups[2]->columns.size(), 1);  // vector

  // RoundTrip
  Manifest manifest(groups);
  auto read_back = RoundTrip(manifest);
  ASSERT_EQ(read_back->columnGroups().size(), 3);

  // Verify column names survived roundtrip
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(read_back->columnGroups()[i]->columns.size(), groups[i]->columns.size());
    for (size_t j = 0; j < groups[i]->columns.size(); ++j) {
      EXPECT_EQ(read_back->columnGroups()[i]->columns[j], groups[i]->columns[j]);
    }
  }
}

TEST_F(ManifestTest, SizeBasedColumnGroupPolicy) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  ASSERT_AND_ASSIGN(auto test_batch, CreateTestData(schema));
  // max_avg_column_size = 1, max_columns_in_group = 2 -> should split into multiple groups
  ASSERT_AND_ASSIGN(auto policy, CreateSizeBasePolicy(1, 2, LOON_FORMAT_PARQUET, schema));
  // SizeBasedPolicy requires a sample before get_column_groups()
  ASSERT_STATUS_OK(policy->sample(test_batch));

  auto groups = policy->get_column_groups();
  EXPECT_GT(groups.size(), 1);

  // Every group should have at most 2 columns
  for (const auto& g : groups) {
    EXPECT_LE(g->columns.size(), 2);
    EXPECT_EQ(g->format, LOON_FORMAT_PARQUET);
  }

  // RoundTrip
  Manifest manifest(groups);
  auto read_back = RoundTrip(manifest);
  ASSERT_EQ(read_back->columnGroups().size(), groups.size());
}

// ---------- Hybrid Format Tests ----------

TEST_F(ManifestTest, HybridFormatsInSingleManifest) {
  auto cg_parquet =
      MakeCG({"id", "name"}, LOON_FORMAT_PARQUET,
             {{.path = get_data_filepath(base_path_, "cg_parquet.parquet"), .start_index = 0, .end_index = 100}});

  auto cg_iceberg = MakeCG({"value"}, LOON_FORMAT_ICEBERG_TABLE,
                           {{.path = "s3://bucket/warehouse/table/data/file1.parquet",
                             .start_index = 0,
                             .end_index = 100,
                             .properties = {{api::kPropertyMetadata, std::string({'\x01', '\x02', '\x03'})}}}});

  auto cg_lance = MakeCG({"vector"}, LOON_FORMAT_LANCE_TABLE,
                         {{.path = "s3://bucket/lance/table.lance", .start_index = 0, .end_index = 100}});

  Manifest manifest({cg_parquet, cg_iceberg, cg_lance});
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->columnGroups().size(), 3);
  EXPECT_EQ(read_back->columnGroups()[0]->format, LOON_FORMAT_PARQUET);
  EXPECT_EQ(read_back->columnGroups()[1]->format, LOON_FORMAT_ICEBERG_TABLE);
  EXPECT_EQ(read_back->columnGroups()[2]->format, LOON_FORMAT_LANCE_TABLE);

  // Verify iceberg column group metadata bytes survived roundtrip
  EXPECT_EQ(read_back->columnGroups()[1]->files[0].properties.at(api::kPropertyMetadata),
            std::string({'\x01', '\x02', '\x03'}));

  // Verify external table paths are preserved as-is (absolute URIs)
  EXPECT_EQ(read_back->columnGroups()[1]->files[0].path, "s3://bucket/warehouse/table/data/file1.parquet");
  EXPECT_EQ(read_back->columnGroups()[2]->files[0].path, "s3://bucket/lance/table.lance");
}

TEST_F(ManifestTest, HybridFormatsWithGetColumnGroup) {
  auto cg_parquet = MakeCG({"id"}, LOON_FORMAT_PARQUET,
                           {{.path = get_data_filepath(base_path_, "p.parquet"), .start_index = 0, .end_index = 50}});
  auto cg_iceberg = MakeCG({"name", "value"}, LOON_FORMAT_ICEBERG_TABLE,
                           {{.path = "s3://bucket/iceberg/data.parquet",
                             .start_index = 0,
                             .end_index = 50,
                             .properties = {{api::kPropertyMetadata, std::string(1, '\xAB')}}}});

  Manifest manifest({cg_parquet, cg_iceberg});
  auto read_back = RoundTrip(manifest);

  // getColumnGroup should locate each column in the correct group
  auto id_cg = read_back->getColumnGroup("id");
  ASSERT_NE(id_cg, nullptr);
  EXPECT_EQ(id_cg->format, LOON_FORMAT_PARQUET);

  auto name_cg = read_back->getColumnGroup("name");
  ASSERT_NE(name_cg, nullptr);
  EXPECT_EQ(name_cg->format, LOON_FORMAT_ICEBERG_TABLE);

  auto value_cg = read_back->getColumnGroup("value");
  ASSERT_NE(value_cg, nullptr);
  EXPECT_EQ(value_cg.get(), name_cg.get());  // same column group

  EXPECT_EQ(read_back->getColumnGroup("nonexistent"), nullptr);
}

// ---------- Multiple Files in One Column Group ----------

TEST_F(ManifestTest, MultipleFilesInOneColumnGroup) {
  std::vector<ColumnGroupFile> files;
  files.reserve(5);
  for (int i = 0; i < 5; ++i) {
    files.push_back({.path = get_data_filepath(base_path_, "part_" + std::to_string(i) + ".parquet"),
                     .start_index = i * 1000,
                     .end_index = (i + 1) * 1000});
  }

  auto cg = MakeCG({"id", "name", "value", "vector"}, LOON_FORMAT_PARQUET, files);
  Manifest manifest({cg});
  auto read_back = RoundTrip(manifest);

  ASSERT_EQ(read_back->columnGroups().size(), 1);
  auto& rcg = read_back->columnGroups()[0];
  ASSERT_EQ(rcg->files.size(), 5);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(rcg->files[i].start_index, i * 1000);
    EXPECT_EQ(rcg->files[i].end_index, (i + 1) * 1000);
  }
}

TEST_F(ManifestTest, MultipleFilesWithMetadata) {
  std::string meta1 = {'\x10', '\x20', '\x30'};
  std::string meta2 = {'\xAA', '\xBB'};
  std::string meta3 = {};

  auto cg = MakeCG({"id"}, LOON_FORMAT_ICEBERG_TABLE,
                   {{.path = "s3://bucket/data/part0.parquet",
                     .start_index = 0,
                     .end_index = 500,
                     .properties = {{api::kPropertyMetadata, meta1}}},
                    {.path = "s3://bucket/data/part1.parquet",
                     .start_index = 500,
                     .end_index = 1000,
                     .properties = {{api::kPropertyMetadata, meta2}}},
                    {.path = "s3://bucket/data/part2.parquet", .start_index = 1000, .end_index = 1500}});

  Manifest manifest({cg});
  auto read_back = RoundTrip(manifest);

  auto& rcg = read_back->columnGroups()[0];
  ASSERT_EQ(rcg->files.size(), 3);
  EXPECT_EQ(rcg->files[0].properties.at(api::kPropertyMetadata), meta1);
  EXPECT_EQ(rcg->files[1].properties.at(api::kPropertyMetadata), meta2);
  EXPECT_TRUE(rcg->files[2].properties.find(api::kPropertyMetadata) == rcg->files[2].properties.end());
}

// ---------- Edge Cases ----------

TEST_F(ManifestTest, WriteToExistingPathFails) {
  Manifest manifest;
  std::string path = get_manifest_filepath(base_path_, 1);
  ASSERT_STATUS_OK(Manifest::WriteTo(fs_, path, manifest));

  // Second write to the same path should fail with AlreadyExists
  auto status = Manifest::WriteTo(fs_, path, manifest);
  EXPECT_TRUE(status.IsAlreadyExists()) << status.ToString();
}

TEST_F(ManifestTest, ReadFromCachesResult) {
  auto cg = MakeCG({"id"}, LOON_FORMAT_PARQUET,
                   {{.path = get_data_filepath(base_path_, "cached.parquet"), .start_index = 0, .end_index = 10}});

  Manifest manifest({cg});
  std::string path = get_manifest_filepath(base_path_, 1);
  ASSERT_STATUS_OK(Manifest::WriteTo(fs_, path, manifest));

  Manifest::CleanCache();
  ASSERT_AND_ASSIGN(auto m1, Manifest::ReadFrom(fs_, path));
  ASSERT_AND_ASSIGN(auto m2, Manifest::ReadFrom(fs_, path));
  EXPECT_EQ(m1.get(), m2.get());  // same pointer from cache
}

TEST_F(ManifestTest, ManifestVersion) {
  Manifest manifest;
  EXPECT_EQ(manifest.version(), MANIFEST_VERSION);

  auto read_back = RoundTrip(manifest);
  EXPECT_EQ(read_back->version(), MANIFEST_VERSION);
}

TEST_F(ManifestTest, ColumnGroupsXFormatsXFiles) {
  // A realistic manifest with all 4 supported formats, multiple files per group,
  // plus delta logs, stats, and indexes.
  auto cg_parquet =
      MakeCG({"id"}, LOON_FORMAT_PARQUET,
             {{.path = get_data_filepath(base_path_, "p0.parquet"), .start_index = 0, .end_index = 1000},
              {.path = get_data_filepath(base_path_, "p1.parquet"), .start_index = 1000, .end_index = 2000},
              {.path = get_data_filepath(base_path_, "p2.parquet"), .start_index = 2000, .end_index = 3000}});

  auto cg_vortex =
      MakeCG({"name"}, LOON_FORMAT_VORTEX,
             {{.path = get_data_filepath(base_path_, "v0.vortex"), .start_index = 0, .end_index = 1500},
              {.path = get_data_filepath(base_path_, "v1.vortex"), .start_index = 1500, .end_index = 3000}});

  auto cg_lance = MakeCG({"value"}, LOON_FORMAT_LANCE_TABLE,
                         {{.path = "s3://bucket/lance/table.lance", .start_index = 0, .end_index = 3000}});

  auto cg_iceberg = MakeCG({"vector"}, LOON_FORMAT_ICEBERG_TABLE,
                           {{.path = "s3://bucket/iceberg/data/i0.parquet",
                             .start_index = 0,
                             .end_index = 1500,
                             .properties = {{api::kPropertyMetadata, std::string(1, '\x01')}}},
                            {.path = "s3://bucket/iceberg/data/i1.parquet",
                             .start_index = 1500,
                             .end_index = 3000,
                             .properties = {{api::kPropertyMetadata, std::string(1, '\x02')}}}});

  const DeltaLog delta{get_delta_filepath(base_path_, "del.parquet"), DeltaLogType::POSITIONAL, 100, 0, 0};

  Statistics stat;
  stat.paths = {get_stats_filepath(base_path_, "bloom.bin")};
  stat.metadata = {{"fpp", "0.001"}};

  Index idx{.column_name = "vector",
            .index_type = "hnsw",
            .path = get_index_filepath(base_path_, "vec_hnsw.idx"),
            .properties = {{"M", "32"}, {"ef_construction", "256"}}};

  Manifest manifest({cg_parquet, cg_vortex, cg_lance, cg_iceberg}, {delta}, {{"bloom_filter.100", stat}}, {idx});
  auto read_back = RoundTrip(manifest);

  // All 4 column groups present with correct formats
  ASSERT_EQ(read_back->columnGroups().size(), 4);
  EXPECT_EQ(read_back->columnGroups()[0]->format, LOON_FORMAT_PARQUET);
  EXPECT_EQ(read_back->columnGroups()[0]->files.size(), 3);
  EXPECT_EQ(read_back->columnGroups()[1]->format, LOON_FORMAT_VORTEX);
  EXPECT_EQ(read_back->columnGroups()[1]->files.size(), 2);
  EXPECT_EQ(read_back->columnGroups()[2]->format, LOON_FORMAT_LANCE_TABLE);
  EXPECT_EQ(read_back->columnGroups()[2]->files.size(), 1);
  EXPECT_EQ(read_back->columnGroups()[3]->format, LOON_FORMAT_ICEBERG_TABLE);
  EXPECT_EQ(read_back->columnGroups()[3]->files.size(), 2);
  EXPECT_EQ(read_back->columnGroups()[3]->files[0].properties.at(api::kPropertyMetadata), std::string(1, '\x01'));

  // External table paths preserved as absolute URIs
  EXPECT_EQ(read_back->columnGroups()[2]->files[0].path, "s3://bucket/lance/table.lance");
  EXPECT_EQ(read_back->columnGroups()[3]->files[0].path, "s3://bucket/iceberg/data/i0.parquet");

  // Delta logs
  ASSERT_EQ(read_back->deltaLogs().size(), 1);
  EXPECT_EQ(read_back->deltaLogs()[0].type, DeltaLogType::POSITIONAL);

  // Stats
  ASSERT_EQ(read_back->stats().size(), 1);
  EXPECT_EQ(read_back->stats().at("bloom_filter.100").metadata.at("fpp"), "0.001");

  // Indexes
  ASSERT_EQ(read_back->indexes().size(), 1);
  EXPECT_EQ(read_back->indexes()[0].properties.at("M"), "32");
}

}  // namespace milvus_storage::test
