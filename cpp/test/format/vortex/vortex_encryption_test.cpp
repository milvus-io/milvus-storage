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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/buffer.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/filesystem.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/interfaces.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/synchronization/Baton.h>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/vortex/vortex_footer_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_planner.h"
#include "milvus-storage/format/vortex/vortex_translater.h"
#include "milvus-storage/format/vortex/vortex_types.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/writer.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

constexpr uint64_t kMaxUnauthenticatedFooterBytes = 64ULL * 1024 * 1024;
constexpr uint64_t kEofSize = 8;

std::string MakeBinaryKey(size_t len, uint8_t seed = 0x31) {
  std::string key(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    key[i] = static_cast<char>((seed + i * 29) & 0xff);
  }
  key[0] = '\0';
  key[len / 2] = '\0';
  key[len - 1] = '\0';
  return key;
}

class InMemorySparseRangeFile final : public vortex::VortexRangeFile, public arrow::io::RandomAccessFile {
  public:
  void Resize(uint64_t size) override {
    std::lock_guard<std::mutex> lock(mutex_);
    data_.resize(size);
  }

  uint64_t Size() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return data_.size();
  }

  arrow::Status WriteAt(const uint64_t& offset, const std::shared_ptr<arrow::Buffer>& data) override {
    if (!data) {
      return arrow::Status::Invalid("null buffer");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t end = offset + static_cast<uint64_t>(data->size());
    if (end > data_.size()) {
      data_.resize(end);
    }
    std::memcpy(data_.data() + offset, data->data(), static_cast<size_t>(data->size()));
    write_ranges_.push_back(vortex::ByteRange{offset, static_cast<uint64_t>(data->size())});
    return arrow::Status::OK();
  }

  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) const override {
    if (position < 0 || nbytes < 0) {
      return arrow::Status::Invalid("negative read");
    }
    if (nbytes == 0) {
      return int64_t{0};
    }
    std::memset(out, 0, static_cast<size_t>(nbytes));
    std::lock_guard<std::mutex> lock(mutex_);
    const auto off = static_cast<uint64_t>(position);
    if (off < data_.size()) {
      const auto avail = std::min<uint64_t>(static_cast<uint64_t>(nbytes), data_.size() - off);
      std::memcpy(out, data_.data() + off, static_cast<size_t>(avail));
    }
    return nbytes;
  }

  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    return static_cast<const InMemorySparseRangeFile*>(this)->ReadAt(position, nbytes, out);
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) const override {
    ARROW_ASSIGN_OR_RAISE(auto buf, arrow::AllocateResizableBuffer(nbytes));
    ARROW_RETURN_NOT_OK(ReadAt(position, nbytes, buf->mutable_data()).status());
    return std::shared_ptr<arrow::Buffer>(std::move(buf));
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    return static_cast<const InMemorySparseRangeFile*>(this)->ReadAt(position, nbytes);
  }

  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    ARROW_ASSIGN_OR_RAISE(auto n, ReadAt(pos_, nbytes, out));
    pos_ += n;
    return n;
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(auto buf, ReadAt(pos_, nbytes));
    pos_ += nbytes;
    return buf;
  }

  arrow::Status Close() override {
    closed_ = true;
    return arrow::Status::OK();
  }
  bool closed() const override { return closed_; }
  arrow::Result<int64_t> Tell() const override { return pos_; }
  arrow::Status Seek(int64_t pos) override {
    pos_ = pos;
    return arrow::Status::OK();
  }
  arrow::Result<int64_t> GetSize() override { return static_cast<int64_t>(Size()); }

  void Punch(uint64_t offset, uint64_t length) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (offset >= data_.size() || length == 0) {
      return;
    }
    const auto avail = std::min<uint64_t>(length, data_.size() - offset);
    std::memset(data_.data() + offset, 0, static_cast<size_t>(avail));
  }

  std::vector<vortex::ByteRange> WriteRanges() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return write_ranges_;
  }

  private:
  mutable std::mutex mutex_;
  std::vector<uint8_t> data_;
  std::vector<vortex::ByteRange> write_ranges_;
  int64_t pos_ = 0;
  bool closed_ = false;
};

class InMemorySparseFS final : public arrow::fs::LocalFileSystem, public vortex::VortexRangeFileProvider {
  public:
  arrow::Result<std::shared_ptr<vortex::VortexRangeFile>> GetVortexRangeFile(const std::string& path) const override {
    return EnsureFile(path);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    return std::static_pointer_cast<arrow::io::RandomAccessFile>(EnsureFile(path));
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    return OpenInputFile(info.path());
  }

  std::shared_ptr<InMemorySparseRangeFile> EnsureFile(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& f = files_[path];
    if (!f) {
      f = std::make_shared<InMemorySparseRangeFile>();
    }
    return f;
  }

  private:
  mutable std::mutex mutex_;
  mutable std::unordered_map<std::string, std::shared_ptr<InMemorySparseRangeFile>> files_;
};

// Virtual RandomAccessFile that reports a large logical file size while serving
// a real trailing Postscript + EOF at the end of the file to exercise the 64 MiB
// unauthenticated footer read budget without writing 65 MiB to disk.
class VirtualTailFile final : public arrow::io::RandomAccessFile {
  public:
  VirtualTailFile(uint64_t logical_size, std::vector<uint8_t> tail_bytes)
      : logical_size_(logical_size), tail_bytes_(std::move(tail_bytes)) {}

  arrow::Status Close() override {
    closed_ = true;
    return arrow::Status::OK();
  }
  bool closed() const override { return closed_; }
  arrow::Result<int64_t> Tell() const override { return pos_; }
  arrow::Status Seek(int64_t pos) override {
    pos_ = pos;
    return arrow::Status::OK();
  }
  arrow::Result<int64_t> GetSize() override { return static_cast<int64_t>(logical_size_); }

  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    if (position < 0 || nbytes < 0) {
      return arrow::Status::Invalid("negative read");
    }
    if (nbytes == 0) {
      return int64_t{0};
    }
    total_bytes_read_.fetch_add(static_cast<uint64_t>(nbytes), std::memory_order_relaxed);
    std::memset(out, 0, static_cast<size_t>(nbytes));
    const uint64_t req_start = static_cast<uint64_t>(position);
    const uint64_t req_end = std::min<uint64_t>(logical_size_, req_start + static_cast<uint64_t>(nbytes));
    if (req_end <= req_start) {
      return int64_t{0};
    }
    const uint64_t tail_start = logical_size_ - tail_bytes_.size();
    const uint64_t overlap_start = std::max(req_start, tail_start);
    const uint64_t overlap_end = std::min(req_end, logical_size_);
    if (overlap_end > overlap_start) {
      std::memcpy(static_cast<uint8_t*>(out) + (overlap_start - req_start),
                  tail_bytes_.data() + (overlap_start - tail_start), static_cast<size_t>(overlap_end - overlap_start));
    }
    return static_cast<int64_t>(req_end - req_start);
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(auto buf, arrow::AllocateResizableBuffer(nbytes));
    ARROW_ASSIGN_OR_RAISE(auto got, ReadAt(position, nbytes, buf->mutable_data()));
    ARROW_RETURN_NOT_OK(buf->Resize(got, false));
    return std::shared_ptr<arrow::Buffer>(std::move(buf));
  }

  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    ARROW_ASSIGN_OR_RAISE(auto got, ReadAt(pos_, nbytes, out));
    pos_ += got;
    return got;
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(auto buf, ReadAt(pos_, nbytes));
    pos_ += buf->size();
    return buf;
  }

  uint64_t total_bytes_read() const { return total_bytes_read_.load(std::memory_order_relaxed); }

  private:
  uint64_t logical_size_;
  std::vector<uint8_t> tail_bytes_;
  int64_t pos_ = 0;
  bool closed_ = false;
  std::atomic<uint64_t> total_bytes_read_{0};
};

class SingleVirtualFileFS final : public arrow::fs::FileSystem {
  public:
  SingleVirtualFileFS(std::string path, std::shared_ptr<VirtualTailFile> file)
      : path_(std::move(path)), file_(std::move(file)) {}

  std::string type_name() const override { return "single-virtual-file-fs"; }
  bool Equals(const arrow::fs::FileSystem& other) const override { return this == &other; }

  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& p) override {
    if (p != path_) {
      return arrow::fs::FileInfo(p, arrow::fs::FileType::NotFound);
    }
    arrow::fs::FileInfo info(p, arrow::fs::FileType::File);
    ARROW_ASSIGN_OR_RAISE(auto sz, file_->GetSize());
    info.set_size(sz);
    return info;
  }
  arrow::Result<arrow::fs::FileInfoVector> GetFileInfo(const arrow::fs::FileSelector&) override {
    return arrow::Status::NotImplemented("selector");
  }
  arrow::Status CreateDir(const std::string&, bool) override { return arrow::Status::OK(); }
  arrow::Status DeleteDir(const std::string&) override { return arrow::Status::OK(); }
  arrow::Status DeleteDirContents(const std::string&, bool) override { return arrow::Status::OK(); }
  arrow::Status DeleteRootDirContents() override { return arrow::Status::OK(); }
  arrow::Status DeleteFile(const std::string&) override { return arrow::Status::OK(); }
  arrow::Status Move(const std::string&, const std::string&) override { return arrow::Status::NotImplemented("Move"); }
  arrow::Status CopyFile(const std::string&, const std::string&) override {
    return arrow::Status::NotImplemented("CopyFile");
  }
  arrow::Result<std::shared_ptr<arrow::io::InputStream>> OpenInputStream(const std::string& p) override {
    return OpenInputFile(p);
  }
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& p) override {
    if (p != path_) {
      return arrow::Status::IOError("not found: ", p);
    }
    return file_;
  }
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStream(
      const std::string&, const std::shared_ptr<const arrow::KeyValueMetadata>&) override {
    return arrow::Status::NotImplemented("write");
  }
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenAppendStream(
      const std::string&, const std::shared_ptr<const arrow::KeyValueMetadata>&) override {
    return arrow::Status::NotImplemented("append");
  }

  private:
  std::string path_;
  std::shared_ptr<VirtualTailFile> file_;
};

// Gated filesystem wrapper so open_async() deterministically completes asynchronously on a Tokio worker thread.
class DelayedOpenFS final : public arrow::fs::FileSystem {
  public:
  DelayedOpenFS(std::shared_ptr<arrow::fs::FileSystem> inner,
                std::shared_ptr<folly::Baton<>> started,
                std::shared_ptr<folly::Baton<>> release)
      : inner_(std::move(inner)), started_(std::move(started)), release_(std::move(release)) {}

  std::string type_name() const override { return "delayed-open-fs"; }
  bool Equals(const arrow::fs::FileSystem& other) const override { return this == &other; }
  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& p) override { return inner_->GetFileInfo(p); }
  arrow::Result<arrow::fs::FileInfoVector> GetFileInfo(const arrow::fs::FileSelector& s) override {
    return inner_->GetFileInfo(s);
  }
  arrow::Status CreateDir(const std::string& p, bool r) override { return inner_->CreateDir(p, r); }
  arrow::Status DeleteDir(const std::string& p) override { return inner_->DeleteDir(p); }
  arrow::Status DeleteDirContents(const std::string& p, bool m) override { return inner_->DeleteDirContents(p, m); }
  arrow::Status DeleteRootDirContents() override { return inner_->DeleteRootDirContents(); }
  arrow::Status DeleteFile(const std::string& p) override { return inner_->DeleteFile(p); }
  arrow::Status Move(const std::string& s, const std::string& d) override { return inner_->Move(s, d); }
  arrow::Status CopyFile(const std::string& s, const std::string& d) override { return inner_->CopyFile(s, d); }
  arrow::Result<std::shared_ptr<arrow::io::InputStream>> OpenInputStream(const std::string& p) override {
    return inner_->OpenInputStream(p);
  }
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& p) override {
    if (open_count_.fetch_add(1) == 0) {
      started_->post();
      release_->wait();
    }
    return inner_->OpenInputFile(p);
  }
  int open_count() const { return open_count_.load(); }
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStream(
      const std::string& p, const std::shared_ptr<const arrow::KeyValueMetadata>& m) override {
    return inner_->OpenOutputStream(p, m);
  }
  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenAppendStream(
      const std::string& p, const std::shared_ptr<const arrow::KeyValueMetadata>& m) override {
    return inner_->OpenAppendStream(p, m);
  }

  private:
  std::shared_ptr<arrow::fs::FileSystem> inner_;
  std::shared_ptr<folly::Baton<>> started_;
  std::shared_ptr<folly::Baton<>> release_;
  std::atomic<int> open_count_{0};
};

class VortexEncryptionTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_AND_ASSIGN(dir_, arrow::internal::TemporaryDir::Make("vortex-cmek-test-"));
    root_ = dir_->path().ToString();
    fs_ = std::make_shared<arrow::fs::LocalFileSystem>();
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema({true, true, true, false}));
    ASSERT_AND_ASSIGN(batch_, CreateTestData(schema_, 0, false, 2048, 4, 32, {true, true, true, false}));
  }

  api::Properties MakeEncryptedProps(const std::string& raw_key,
                                     const std::string& raw_meta,
                                     int format_version = 2,
                                     bool enable_stats = true,
                                     const std::string& algorithm = ENCRYPTION_ALGORITHM_AES_GCM_V1) {
    api::Properties props;
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root_.c_str()), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, std::to_string(format_version).c_str()),
              std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, enable_stats ? "true" : "false"),
              std::nullopt);
    props[PROPERTY_WRITER_ENC_ENABLE] = true;
    props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
    props[PROPERTY_WRITER_ENC_META] = raw_meta;
    props[PROPERTY_WRITER_ENC_ALGORITHM] = algorithm;
    return props;
  }

  api::Properties MakePlainProps(int format_version = 2, bool enable_stats = true) {
    api::Properties props;
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root_.c_str()), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, std::to_string(format_version).c_str()),
              std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, enable_stats ? "true" : "false"),
              std::nullopt);
    return props;
  }

  arrow::Result<api::ColumnGroupFile> WriteVortex(const std::string& path,
                                                  const api::Properties& props,
                                                  const std::shared_ptr<arrow::RecordBatch>& rb) {
    ARROW_ASSIGN_OR_RAISE(auto writer, vortex::VortexFileWriter::Open(fs_, rb->schema(), path,
                                                                      std::make_shared<const api::Properties>(props)));
    ARROW_RETURN_NOT_OK(writer->Write(rb));
    ARROW_RETURN_NOT_OK(writer->Flush());
    return writer->Close();
  }

  std::unique_ptr<arrow::internal::TemporaryDir> dir_;
  std::string root_;
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::RecordBatch> batch_;
};

TEST_F(VortexEncryptionTest, KeySizesEmbeddedNulMetadataVersionsAndStatisticsMatrix) {
  for (size_t key_len : {size_t{16}, size_t{24}, size_t{32}}) {
    for (int version : {1, 2}) {
      for (bool enable_stats : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "key_len=" << key_len << " v=" << version << " stats=" << enable_stats);
        const std::string raw_key = MakeBinaryKey(key_len, static_cast<uint8_t>(key_len + version));
        std::string raw_meta = "meta";
        raw_meta.push_back('\0');
        raw_meta += "v" + std::to_string(version);
        raw_meta.push_back('\0');
        raw_meta += "tail";

        auto props = MakeEncryptedProps(raw_key, raw_meta, version, enable_stats);
        if (version == 2) {
          ASSERT_EQ(
              api::SetValue(props, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str()),
              std::nullopt);
        }
        const std::string path = root_ + "/enc_" + std::to_string(key_len) + "_v" + std::to_string(version) + "_" +
                                 (enable_stats ? "s1" : "s0") + ".vx";
        ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, batch_));
        ASSERT_GT(cgfile.Get<uint64_t>(api::kPropertyFileSize), 0u);
        ASSERT_GT(cgfile.Get<uint64_t>(api::kPropertyFooterSize), 0u);

        auto read_props = std::make_shared<const api::Properties>(MakePlainProps(version, enable_stats));
        std::atomic<int> kms_calls{0};
        std::string observed_meta;
        KeyRetriever retriever = [&](const std::string& m) -> std::string {
          kms_calls.fetch_add(1);
          observed_meta = m;
          return raw_key;
        };

        auto reader = std::make_shared<vortex::VortexFormatReader>(
            fs_, schema_, path, read_props, schema_->field_names(), cgfile.Get<uint64_t>(api::kPropertyFileSize),
            cgfile.Get<uint64_t>(api::kPropertyFooterSize), retriever);
        ASSERT_STATUS_OK(reader->open());
        EXPECT_EQ(kms_calls.load(), 1);
        EXPECT_EQ(observed_meta, raw_meta);

        // Read all rows via read_with_range (switches to kLargeCoalescingWindow with 0 extra KMS calls).
        ASSERT_AND_ASSIGN(auto stream, reader->read_with_range(0, static_cast<uint64_t>(batch_->num_rows())));
        ASSERT_AND_ASSIGN(auto table, stream->ToTable());
        ASSERT_AND_ASSIGN(auto combined, table->CombineChunksToBatch());
        EXPECT_TRUE(combined->Equals(*batch_));
        EXPECT_EQ(kms_calls.load(), 1);

        // clone_reader() shares same authorization context with 0 extra KMS calls.
        ASSERT_AND_ASSIGN(auto cloned, reader->clone_reader());
        ASSERT_AND_ASSIGN(auto taken, cloned->take({0, 100, batch_->num_rows() - 1}));
        EXPECT_EQ(taken->num_rows(), 3);
        EXPECT_EQ(kms_calls.load(), 1);

        // V2 multi-rowgroup chunks check (including enable_statistics=false bare ChunkedLayout).
        ASSERT_AND_ASSIGN(auto chunk_metas, reader->get_chunk_metadatas());
        ASSERT_FALSE(chunk_metas.empty());
        ASSERT_AND_ASSIGN(auto first_chunk, reader->get_chunk(0));
        EXPECT_GT(first_chunk->num_rows(), 0);
        EXPECT_EQ(kms_calls.load(), 1);
      }
    }
  }

  // Dedicated V2 enable_statistics=false multi-physical-rowgroup test (>128 KiB -> >=2 groups + GetFieldLayout).
  {
    const std::string raw_key = MakeBinaryKey(16, 0x55);
    auto props = MakeEncryptedProps(raw_key, "multi-rg-nostats", 2, /*enable_stats=*/false);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str()),
              std::nullopt);
    ASSERT_AND_ASSIGN(auto big_batch, CreateTestData(schema_, 0, false, 6000, 4, 48, {true, true, true, false}));
    const std::string path = root_ + "/enc_v2_multi_rg_nostats.vx";
    ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, big_batch));

    KeyRetriever kr = [raw_key](const std::string&) { return raw_key; };
    auto read_props = std::make_shared<const api::Properties>(MakePlainProps(2, /*enable_stats=*/false));
    auto reader = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, read_props, schema_->field_names(),
                                                               cgfile.Get<uint64_t>(api::kPropertyFileSize),
                                                               cgfile.Get<uint64_t>(api::kPropertyFooterSize), kr);
    ASSERT_STATUS_OK(reader->open());
    ASSERT_AND_ASSIGN(auto chunk_metas, reader->get_chunk_metadatas());
    EXPECT_GE(chunk_metas.size(), 2u);

    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("multi_rg.sparse");
    auto fr = std::make_shared<vortex::VortexFooterReader>(sparse_fs, "multi_rg.sparse", path,
                                                           cgfile.Get<uint64_t>(api::kPropertyFileSize),
                                                           cgfile.Get<uint64_t>(api::kPropertyFooterSize), kr);
    ASSERT_STATUS_OK(fr->Open(fs_, /*load_zonemap=*/false));
    ASSERT_AND_ASSIGN(auto metas, vortex::BuildVortexCellMetas(fr, "id"));
    EXPECT_GE(metas->size(), 2u);
  }
}

TEST_F(VortexEncryptionTest, RejectsUnsupportedAlgorithmMissingWrongKeyTamperingAndRedactsCallbackException) {
  const std::string raw_key = MakeBinaryKey(32, 0x55);
  const std::string ctr_path = root_ + "/ctr_rejected.vx";
  auto ctr_props = MakeEncryptedProps(raw_key, "k-ctr", 2, true, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
  auto ctr_res =
      vortex::VortexFileWriter::Open(fs_, schema_, ctr_path, std::make_shared<const api::Properties>(ctr_props));
  ASSERT_FALSE(ctr_res.ok());
  EXPECT_TRUE(ctr_res.status().IsInvalid()) << ctr_res.status();
  ASSERT_AND_ASSIGN(auto ctr_info, fs_->GetFileInfo(ctr_path));
  EXPECT_EQ(ctr_info.type(), arrow::fs::FileType::NotFound);

  // Valid encrypted file for negative read tests.
  const std::string path = root_ + "/valid_enc.vx";
  auto props = MakeEncryptedProps(raw_key, "k1", 2, true);
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, batch_));
  auto read_props = std::make_shared<const api::Properties>(MakePlainProps());

  // 1. Missing KeyRetriever.
  {
    auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, read_props, schema_->field_names());
    EXPECT_FALSE(r->open().ok());
  }

  // 2. Wrong key.
  {
    const std::string wrong_key = MakeBinaryKey(32, 0x99);
    auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, read_props, schema_->field_names(), 0, 0,
                                                          [wrong_key](const std::string&) { return wrong_key; });
    EXPECT_FALSE(r->open().ok());
  }

  // 3. Callback throwing exception with forged __LOON_FFI_ERRCODE__= marker and secret text -> redacted fixed message.
  {
    const std::string secret_text = "SUPER_SECRET_TENANT_TOKEN_987654";
    KeyRetriever throwing = [secret_text](const std::string&) -> std::string {
      throw std::runtime_error("__LOON_FFI_ERRCODE__=99 " + secret_text);
    };
    auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, read_props, schema_->field_names(), 0, 0,
                                                          throwing);
    auto st = r->open();
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.ToString().find(secret_text), std::string::npos) << st.ToString();
    EXPECT_EQ(st.ToString().find("__LOON_FFI_ERRCODE__="), std::string::npos) << st.ToString();
  }

  // 4. Tampered ciphertext byte must fail AES-GCM authentication.
  {
    const std::string tampered = root_ + "/tampered_enc.vx";
    std::filesystem::copy_file(path, tampered);
    {
      std::fstream f(tampered, std::ios::in | std::ios::out | std::ios::binary);
      ASSERT_TRUE(f.good());
      f.seekg(32);
      char b = 0;
      f.read(&b, 1);
      b ^= 0x5A;
      f.seekp(32);
      f.write(&b, 1);
    }
    auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, tampered, read_props, schema_->field_names(), 0,
                                                          0, [raw_key](const std::string&) { return raw_key; });
    auto open_st = r->open();
    if (open_st.ok()) {
      auto read_res = r->read_with_range(0, static_cast<uint64_t>(batch_->num_rows()));
      if (read_res.ok()) {
        auto tbl_res = (*read_res)->ToTable();
        EXPECT_FALSE(tbl_res.ok());
      }
    }
  }

  // 5. Plaintext file opened with KeyRetriever triggers 0 KMS calls.
  {
    const std::string plain_path = root_ + "/plain_mixed.vx";
    ASSERT_AND_ASSIGN(auto plain_cg, WriteVortex(plain_path, MakePlainProps(), batch_));
    std::atomic<int> calls{0};
    auto r = std::make_shared<vortex::VortexFormatReader>(
        fs_, schema_, plain_path, read_props, schema_->field_names(), plain_cg.Get<uint64_t>(api::kPropertyFileSize),
        plain_cg.Get<uint64_t>(api::kPropertyFooterSize), [&](const std::string&) {
          calls.fetch_add(1);
          return raw_key;
        });
    ASSERT_STATUS_OK(r->open());
    EXPECT_EQ(calls.load(), 0);
  }
}

TEST_F(VortexEncryptionTest, ZeroRowEncryptedWriteVsCloseWithoutWrite) {
  const std::string raw_key = MakeBinaryKey(16, 0x12);
  auto props = MakeEncryptedProps(raw_key, "zero-row-meta", 2, true);
  auto read_props = std::make_shared<const api::Properties>(MakePlainProps());

  // 1. Close without Write creates no file.
  {
    const std::string unused = root_ + "/enc_unused.vx";
    ASSERT_AND_ASSIGN(
        auto w, vortex::VortexFileWriter::Open(fs_, schema_, unused, std::make_shared<const api::Properties>(props)));
    ASSERT_AND_ASSIGN(auto cg, w->Close());
    EXPECT_EQ(cg.Get<uint64_t>(api::kPropertyFileSize), 0u);
    EXPECT_EQ(cg.Get<uint64_t>(api::kPropertyFooterSize), 0u);
    ASSERT_AND_ASSIGN(auto info, fs_->GetFileInfo(unused));
    EXPECT_EQ(info.type(), arrow::fs::FileType::NotFound);
  }

  // 2. Write 0-row batch then Close writes a valid encrypted 0-row file.
  {
    const std::string zero_path = root_ + "/enc_zero_rows.vx";
    ASSERT_AND_ASSIGN(auto empty_rb, CreateTestData(schema_, 0, false, 0, 4, 16, {true, true, true, false}));
    ASSERT_AND_ASSIGN(auto cg, WriteVortex(zero_path, props, empty_rb));
    ASSERT_GT(cg.Get<uint64_t>(api::kPropertyFileSize), 0u);
    ASSERT_GT(cg.Get<uint64_t>(api::kPropertyFooterSize), 0u);

    KeyRetriever retriever = [raw_key](const std::string& m) {
      EXPECT_EQ(m, "zero-row-meta");
      return raw_key;
    };
    auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, zero_path, read_props, schema_->field_names(),
                                                          cg.Get<uint64_t>(api::kPropertyFileSize),
                                                          cg.Get<uint64_t>(api::kPropertyFooterSize), retriever);
    ASSERT_STATUS_OK(r->open());
    ASSERT_AND_ASSIGN(auto stream, r->read_with_range(0, 0));
    ASSERT_AND_ASSIGN(auto tbl, stream->ToTable());
    EXPECT_EQ(tbl->num_rows(), 0);
  }
}

TEST_F(VortexEncryptionTest, TokioExecutionBoundariesFourControls) {
  const std::string raw_key = MakeBinaryKey(32, 0x44);
  const std::string path = root_ + "/tokio_boundary.vx";
  auto props = MakeEncryptedProps(raw_key, "tokio-meta", 2, true);
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, batch_));
  auto read_props = std::make_shared<const api::Properties>(MakePlainProps());

  std::atomic<int> kms_calls{0};
  KeyRetriever retriever = [&](const std::string&) {
    kms_calls.fetch_add(1);
    return raw_key;
  };

  // Pre-open a normal reader and create a lazy sync stream on a non-Tokio thread for Control (4).
  auto normal_reader = std::make_shared<vortex::VortexFormatReader>(
      fs_, schema_, path, read_props, schema_->field_names(), cgfile.Get<uint64_t>(api::kPropertyFileSize),
      cgfile.Get<uint64_t>(api::kPropertyFooterSize), retriever);
  ASSERT_STATUS_OK(normal_reader->open());
  ASSERT_AND_ASSIGN(auto lazy_sync_stream,
                    normal_reader->read_with_range(0, static_cast<uint64_t>(batch_->num_rows())));
  const int calls_before_async = kms_calls.load();

  auto started = std::make_shared<folly::Baton<>>();
  auto release = std::make_shared<folly::Baton<>>();
  auto delayed_fs = std::make_shared<DelayedOpenFS>(fs_, started, release);

  auto async_reader = std::make_shared<vortex::VortexFormatReader>(
      delayed_fs, schema_, path, read_props, schema_->field_names(), cgfile.Get<uint64_t>(api::kPropertyFileSize),
      cgfile.Get<uint64_t>(api::kPropertyFooterSize), retriever);

  auto open_future = async_reader->open_async();
  ASSERT_TRUE(started->try_wait_for(std::chrono::seconds(5)));
  ASSERT_FALSE(open_future.isReady());

  folly::CPUThreadPoolExecutor cpu_pool(2);
  arrow::Status control1_status = arrow::Status::UnknownError("not run");
  arrow::Status control3_status = arrow::Status::OK();
  arrow::Status control4_status = arrow::Status::OK();

  // Attach InlineExecutor continuation: executes directly on the Tokio worker thread completing open_async!
  auto chain = std::move(open_future)
                   .via(&folly::InlineExecutor::instance())
                   .thenValue([&](arrow::Status st) -> folly::SemiFuture<arrow::Status> {
                     if (!st.ok()) {
                       return folly::makeSemiFuture(st);
                     }
                     // Control (3): sync get_chunks() called directly on Tokio worker thread -> Status::IOError, no
                     // panic!
                     auto sync_chunks_res = async_reader->get_chunks({0});
                     control3_status = sync_chunks_res.status();

                     // Control (4): lazy sync stream created on normal thread consumed on Tokio thread ->
                     // Status::IOError!
                     std::shared_ptr<arrow::RecordBatch> unused_batch;
                     control4_status = lazy_sync_stream->ReadNext(&unused_batch);

                     // Control (1): clone_reader() + read_with_range_async (triggers large window switch) + take_async
                     // on InlineExecutor / Tokio thread -> succeeds with 0 extra KMS calls and 0 panic!
                     auto cloned_res = async_reader->clone_reader();
                     if (!cloned_res.ok()) {
                       control1_status = cloned_res.status();
                       return folly::makeSemiFuture(control1_status);
                     }
                     auto cloned = std::move(cloned_res).ValueOrDie();
                     return cloned->read_with_range_async(0, static_cast<uint64_t>(batch_->num_rows()))
                         .via(&folly::InlineExecutor::instance())
                         .thenValue([&, cloned](arrow::Result<std::shared_ptr<arrow::RecordBatchReader>> rr)
                                        -> folly::SemiFuture<arrow::Status> {
                           if (!rr.ok()) {
                             control1_status = rr.status();
                             return folly::makeSemiFuture(control1_status);
                           }
                           auto tbl_res = (*rr)->ToTable();
                           if (!tbl_res.ok() || (*tbl_res)->num_rows() != batch_->num_rows()) {
                             control1_status = tbl_res.ok() ? arrow::Status::Invalid("row mismatch") : tbl_res.status();
                             return folly::makeSemiFuture(control1_status);
                           }
                           return cloned->take_async({0, 10, 20})
                               .via(&folly::InlineExecutor::instance())
                               .thenValue([&](arrow::Result<std::shared_ptr<arrow::Table>> tk) {
                                 if (!tk.ok() || (*tk)->num_rows() != 3) {
                                   control1_status = tk.ok() ? arrow::Status::Invalid("take mismatch") : tk.status();
                                 } else {
                                   control1_status = arrow::Status::OK();
                                 }
                                 return control1_status;
                               });
                         });
                   })
                   // Control (2): switch to CPUThreadPoolExecutor and run sync get_chunks() -> succeeds!
                   .via(&cpu_pool)
                   .thenValue([&](arrow::Status st) -> arrow::Status {
                     if (!st.ok()) {
                       return st;
                     }
                     ARROW_ASSIGN_OR_RAISE(auto chunks, async_reader->get_chunks({0}));
                     if (chunks.empty()) {
                       return arrow::Status::Invalid("expected non-empty chunk");
                     }
                     return arrow::Status::OK();
                   });

  release->post();
  ASSERT_STATUS_OK(std::move(chain).get());
  ASSERT_STATUS_OK(control1_status);
  EXPECT_TRUE(control3_status.IsIOError()) << control3_status;
  EXPECT_TRUE(control4_status.IsIOError()) << control4_status;
  // The clone, large-window scan, take and subsequent chunk read share this open and key.
  EXPECT_EQ(delayed_fs->open_count(), 1);
  EXPECT_EQ(kms_calls.load() - calls_before_async, 1);
}

TEST_F(VortexEncryptionTest, WriterRetainsFilesystemForDelayedOpenAndReleasesItOnDestruction) {
  const auto path = root_ + "/delayed.vx";
  auto props = std::make_shared<const api::Properties>(MakeEncryptedProps(MakeBinaryKey(16), "key"));
  std::weak_ptr<arrow::fs::FileSystem> filesystem = fs_;
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs_, schema_, path, props));
  fs_.reset();

  // Only the wrapper held by Rust should own the filesystem before the first write.
  ASSERT_EQ(filesystem.use_count(), 1);
  ASSERT_FALSE(std::filesystem::exists(path));
  ASSERT_STATUS_OK(writer->Write(batch_));
  ASSERT_AND_ASSIGN(auto file, writer->Close());
  writer.reset();
  EXPECT_TRUE(filesystem.expired());
  EXPECT_GT(file.Get<uint64_t>(api::kPropertyFileSize), 0u);
  EXPECT_EQ(std::filesystem::file_size(path), file.Get<uint64_t>(api::kPropertyFileSize));
}

TEST_F(VortexEncryptionTest, FailedFinishAbortsUploadWithoutDeletingPreviousObject) {
  class FailedUpload final : public arrow::io::OutputStream {
 public:
    arrow::Status Write(const void*, int64_t size) override {
      written += size;
      return arrow::Status::OK();
    }
    arrow::Result<int64_t> Tell() const override { return written; }
    arrow::Status Flush() override { return arrow::Status::IOError("injected finish failure"); }
    arrow::Status Abort() override {
      ++aborts;
      return arrow::Status::OK();
    }
    arrow::Status Close() override {
      ++commits;
      return arrow::Status::OK();
    }
    bool closed() const override { return aborts || commits; }
    int64_t written = 0;
    int aborts = 0;
    int commits = 0;
  };
  class UploadFS final : public arrow::fs::LocalFileSystem {
 public:
    std::string type_name() const override { return "test-object-store"; }
    arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStream(
        const std::string&, const std::shared_ptr<const arrow::KeyValueMetadata>&) override {
      return upload;
    }
    std::shared_ptr<FailedUpload> upload = std::make_shared<FailedUpload>();
  };

  const auto path = root_ + "/previous.vx";
  std::ofstream(path) << "previous";
  auto fs = std::make_shared<UploadFS>();
  auto props = std::make_shared<const api::Properties>(MakeEncryptedProps(MakeBinaryKey(16), "key"));
  ASSERT_AND_ASSIGN(auto writer, vortex::VortexFileWriter::Open(fs, schema_, path, props));
  ASSERT_STATUS_OK(writer->Write(batch_));
  EXPECT_FALSE(writer->Close().ok());
  EXPECT_GT(fs->upload->written, 0);
  EXPECT_EQ(fs->upload->aborts, 1);
  EXPECT_EQ(fs->upload->commits, 0);
  EXPECT_TRUE(std::filesystem::exists(path));
}

TEST_F(VortexEncryptionTest, LargePlaintextFooterWithKeyRetriever) {
  const auto path = root_ + "/large-plain.vx";
  ASSERT_AND_ASSIGN(auto file, WriteVortex(path, MakePlainProps(), batch_));
  const auto original_size = file.Get<uint64_t>(api::kPropertyFileSize);
  // Move only the Postscript and EOF, leaving a sparse gap after the footer
  // segments. All absolute offsets in the plaintext file remain valid.
  {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    uint8_t eof[kEofSize];
    stream.seekg(original_size - kEofSize);
    ASSERT_TRUE(stream.read(reinterpret_cast<char*>(eof), kEofSize));
    const auto tail_size = kEofSize + (eof[2] | (eof[3] << 8));
    ASSERT_LE(tail_size, original_size);
    std::vector<char> tail(tail_size);
    stream.seekg(original_size - tail_size);
    ASSERT_TRUE(stream.read(tail.data(), tail.size()));
    stream.seekp(original_size - tail_size + kMaxUnauthenticatedFooterBytes);
    ASSERT_TRUE(stream.write(tail.data(), tail.size()));
  }

  const auto file_size = original_size + kMaxUnauthenticatedFooterBytes;
  std::atomic<int> calls{0};
  KeyRetriever kr = [&](const std::string&) {
    ++calls;
    return std::string{};
  };
  auto props = std::make_shared<const api::Properties>(MakePlainProps());
  for (bool async : {false, true}) {
    auto reader = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, props, schema_->field_names(),
                                                               file_size, 0, kr);
    ASSERT_STATUS_OK(async ? reader->open_async().get() : reader->open());
  }

  auto sparse_fs = std::make_shared<InMemorySparseFS>();
  sparse_fs->EnsureFile("plain.sparse");
  vortex::VortexFooterReader reader(sparse_fs, "plain.sparse", path, file_size, 1, kr);
  ASSERT_STATUS_OK(reader.Open(fs_, /*load_zonemap=*/false));
  EXPECT_EQ(reader.rows(), static_cast<uint64_t>(batch_->num_rows()));
  EXPECT_GT(reader.footer_size() + kEofSize, kMaxUnauthenticatedFooterBytes);
  EXPECT_EQ(calls.load(), 0);
}

TEST_F(VortexEncryptionTest, Unauthenticated64MiBFooterBudgetAndOversizedHintDegradation) {
  const std::string raw_key = MakeBinaryKey(16, 0x77);
  const std::string path = root_ + "/budget_src.vx";
  auto props = MakeEncryptedProps(raw_key, "budget-meta", 2, true);
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, batch_));
  auto read_props = std::make_shared<const api::Properties>(MakePlainProps());

  // 1. Oversized prefetch hint (> 64 MiB - 8B) on valid small encrypted file degrades to 256 KiB probe and succeeds.
  {
    std::atomic<int> calls{0};
    KeyRetriever kr = [&](const std::string&) {
      calls.fetch_add(1);
      return raw_key;
    };
    const uint64_t oversized_hint = kMaxUnauthenticatedFooterBytes + 1024;
    for (bool is_async : {false, true}) {
      auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, read_props, schema_->field_names(),
                                                            cgfile.Get<uint64_t>(api::kPropertyFileSize),
                                                            oversized_hint, kr);
      ASSERT_STATUS_OK(is_async ? r->open_async().get() : r->open());
    }
    EXPECT_EQ(calls.load(), 2);
  }

  // 2. Crafted fake file whose real Postscript points to offsets near byte 4 while logical file_size is 70 MiB
  //    (> 64 MiB footer span): must be rejected by both normal open[_async] (no hint & stale small hint) and
  //    VortexFooterReader, without ever reading > 64 MiB!
  std::ifstream ifs(path, std::ios::binary);
  std::vector<uint8_t> real_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  ASSERT_GT(real_bytes.size(), 16u);
  const uint16_t ps_size = static_cast<uint16_t>(real_bytes[real_bytes.size() - 6]) |
                           (static_cast<uint16_t>(real_bytes[real_bytes.size() - 5]) << 8);
  ASSERT_LE(static_cast<size_t>(ps_size) + kEofSize, real_bytes.size());
  std::vector<uint8_t> ps_and_eof(real_bytes.end() - (ps_size + kEofSize), real_bytes.end());

  const uint64_t fake_file_size = 70ULL * 1024 * 1024;
  const std::string fake_path = "/virtual/oversized_footer.vx";
  KeyRetriever kr = [raw_key](const std::string&) { return raw_key; };

  for (uint64_t hint : {uint64_t{0}, uint64_t{16}}) {
    for (bool is_async : {false, true}) {
      auto vfile = std::make_shared<VirtualTailFile>(fake_file_size, ps_and_eof);
      auto vfs = std::make_shared<SingleVirtualFileFS>(fake_path, vfile);
      auto r = std::make_shared<vortex::VortexFormatReader>(vfs, schema_, fake_path, read_props, schema_->field_names(),
                                                            fake_file_size, hint, kr);
      auto st = is_async ? r->open_async().get() : r->open();
      EXPECT_FALSE(st.ok()) << "hint=" << hint << " async=" << is_async;
      EXPECT_LE(vfile->total_bytes_read(), kMaxUnauthenticatedFooterBytes);
    }
  }

  // Also rejected by sparse VortexFooterReader.
  {
    auto vfile = std::make_shared<VirtualTailFile>(fake_file_size, ps_and_eof);
    auto vfs = std::make_shared<SingleVirtualFileFS>(fake_path, vfile);
    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("oversized.sparse");
    auto footer_reader =
        std::make_shared<vortex::VortexFooterReader>(sparse_fs, "oversized.sparse", fake_path, fake_file_size, 0, kr);
    auto st = footer_reader->Open(vfs, /*load_zonemap=*/false);
    EXPECT_FALSE(st.ok());
    EXPECT_LE(vfile->total_bytes_read(), kMaxUnauthenticatedFooterBytes);
  }
}

TEST_F(VortexEncryptionTest, SparseFooterReaderEncryptedV2EdgeCasesAndSingleKmsCall) {
  const std::string raw_key = MakeBinaryKey(24, 0x22);
  auto props = MakeEncryptedProps(raw_key, "sparse-v2-key", 2, true);
  ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, std::to_string(128 * 1024).c_str()),
            std::nullopt);
  const std::string path = root_ + "/sparse_enc_v2.vx";
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, batch_));
  const uint64_t file_size = cgfile.Get<uint64_t>(api::kPropertyFileSize);
  const uint64_t footer_size = cgfile.Get<uint64_t>(api::kPropertyFooterSize);

  // 1. file_size < 12 rejected.
  for (uint64_t tiny_size : {uint64_t{0}, uint64_t{7}, uint64_t{11}}) {
    const std::string tiny_path = root_ + "/tiny_" + std::to_string(tiny_size) + ".vx";
    {
      std::ofstream ofs(tiny_path, std::ios::binary);
      std::string zeros(tiny_size, '\0');
      ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("tiny.sparse");
    auto fr = std::make_shared<vortex::VortexFooterReader>(sparse_fs, "tiny.sparse", tiny_path, tiny_size, 0,
                                                           [raw_key](const std::string&) { return raw_key; });
    EXPECT_FALSE(fr->Open(fs_, false).ok());
  }

  // 2. Stale tiny hint footer_size = 1 + load_zonemap = true: exactly 1 KMS call, zonemap pruning works!
  {
    std::atomic<int> calls{0};
    KeyRetriever kr = [&](const std::string& m) {
      EXPECT_EQ(m, "sparse-v2-key");
      calls.fetch_add(1);
      return raw_key;
    };
    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("stale.sparse");
    auto fr = std::make_shared<vortex::VortexFooterReader>(sparse_fs, "stale.sparse", path, file_size, 1, kr);
    ASSERT_STATUS_OK(fr->Open(fs_, /*load_zonemap=*/true));
    EXPECT_EQ(calls.load(), 1);
    EXPECT_EQ(fr->rows(), static_cast<uint64_t>(batch_->num_rows()));
    ASSERT_AND_ASSIGN(auto pruned, fr->PruneRowGroups("id >= 1000000", {0}));
    EXPECT_TRUE(pruned.empty());
  }

  // 3. Wrong key on VortexFooterReader fails with strictly 1 KMS call.
  {
    std::atomic<int> calls{0};
    KeyRetriever bad_kr = [&](const std::string&) {
      calls.fetch_add(1);
      return MakeBinaryKey(24, 0x88);
    };
    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("badkey.sparse");
    auto fr =
        std::make_shared<vortex::VortexFooterReader>(sparse_fs, "badkey.sparse", path, file_size, footer_size, bad_kr);
    EXPECT_FALSE(fr->Open(fs_, /*load_zonemap=*/true).ok());
    EXPECT_EQ(calls.load(), 1);
  }

  // 3b. Large valid Postscript (64512B metadata) opens cleanly via VortexFooterReader with 1 KMS call.
  {
    const std::string big_meta(64512, 'P');
    auto big_props = MakeEncryptedProps(raw_key, big_meta, 2, true);
    const std::string big_path = root_ + "/sparse_big_ps.vx";
    ASSERT_AND_ASSIGN(auto big_cg, WriteVortex(big_path, big_props, batch_));
    std::atomic<int> big_calls{0};
    KeyRetriever big_kr = [&](const std::string& m) {
      EXPECT_EQ(m.size(), big_meta.size());
      big_calls.fetch_add(1);
      return raw_key;
    };
    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("bigps.sparse");
    auto fr = std::make_shared<vortex::VortexFooterReader>(sparse_fs, "bigps.sparse", big_path,
                                                           big_cg.Get<uint64_t>(api::kPropertyFileSize), 1, big_kr);
    ASSERT_STATUS_OK(fr->Open(fs_, /*load_zonemap=*/true));
    EXPECT_EQ(big_calls.load(), 1);
    EXPECT_EQ(fr->rows(), static_cast<uint64_t>(batch_->num_rows()));
  }

  // 4. Independent sparse VortexFormatReader with cache_initial_read=false reading encrypted cells materialized
  //    via VortexTranslater, and rejecting filtered scan before ZoneMap materialization.
  {
    KeyRetriever kr = [raw_key](const std::string&) { return raw_key; };
    auto sparse_fs = std::make_shared<InMemorySparseFS>();
    sparse_fs->EnsureFile("enc.sparse");
    // Use minimal hint (1 byte) + load_zonemap=false so ONLY the physical footer (NOT ZoneMaps) is materialized.
    auto fr = std::make_shared<vortex::VortexFooterReader>(sparse_fs, "enc.sparse", path, file_size, 1, kr);
    ASSERT_STATUS_OK(fr->Open(fs_, /*load_zonemap=*/false));
    ASSERT_AND_ASSIGN(auto metas, vortex::BuildVortexCellMetas(fr, "id"));
    ASSERT_FALSE(metas->empty());
    ASSERT_AND_ASSIGN(auto planner, vortex::VortexPlanner::Make(fr, "id", metas));
    ASSERT_AND_ASSIGN(auto plan, planner->PlanForRowRange(0, batch_->num_rows()));
    ASSERT_AND_ASSIGN(auto translater, vortex::VortexTranslater::Make(metas, fs_, path, sparse_fs, "enc.sparse"));

    auto sparse_props = MakePlainProps();
    ASSERT_EQ(api::SetValue(sparse_props, PROPERTY_READER_VORTEX_CACHE_INITIAL_READ, "false"), std::nullopt);
    auto id_schema = arrow::schema({schema_->field(0)});
    auto reader = std::make_shared<vortex::VortexFormatReader>(
        sparse_fs, id_schema, "enc.sparse", std::make_shared<const api::Properties>(sparse_props),
        std::vector<std::string>{"id"}, file_size, fr->footer_size(), kr);
    ASSERT_STATUS_OK(reader->open());

    // Materialize data cells FIRST so unfiltered read succeeds and any filtered failure is strictly due to missing
    // ZoneMaps.
    EXPECT_FALSE(sparse_fs->EnsureFile("enc.sparse")->WriteRanges().empty());
    std::vector<milvus::cachinglayer::cid_t> all_cell_ids(metas->size());
    for (size_t i = 0; i < metas->size(); ++i) all_cell_ids[i] = static_cast<milvus::cachinglayer::cid_t>(i);
    auto loaded = translater->get_cells(nullptr, all_cell_ids);
    EXPECT_EQ(loaded.size(), metas->size());

    ASSERT_AND_ASSIGN(auto arr_stream, reader->read_with_plan(plan.read_plan));
    ASSERT_AND_ASSIGN(auto chunked, arrow::ImportChunkedArray(&arr_stream));
    EXPECT_EQ(chunked->length(), batch_->num_rows());

    // With data materialized but ZoneMaps still unmaterialized, filtered scan using ZoneMaps must fail.
    {
      auto filter_plan = plan.read_plan;
      filter_plan.predicate = "id >= 100";
      filter_plan.apply_predicate = true;
      auto unmat_res = reader->read_with_plan(filter_plan);
      if (unmat_res.ok()) {
        auto imported = arrow::ImportChunkedArray(&(*unmat_res));
        EXPECT_FALSE(imported.ok());
      }
    }
  }
}

TEST_F(VortexEncryptionTest, ConcurrentBoundedBlockingKeyRetrieverOpens) {
  const std::string raw_key = MakeBinaryKey(32, 0x61);
  const std::string path = root_ + "/concurrent_blocking_kms.vx";
  auto props = MakeEncryptedProps(raw_key, "blocking-kms", 2, true);
  ASSERT_AND_ASSIGN(auto cgfile, WriteVortex(path, props, batch_));
  auto read_props = std::make_shared<const api::Properties>(MakePlainProps());

  constexpr int kConcurrency = 8;
  std::atomic<int> calls{0};
  KeyRetriever slow_kr = [&](const std::string&) {
    calls.fetch_add(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    return raw_key;
  };

  folly::CPUThreadPoolExecutor pool(4);
  std::vector<folly::Future<arrow::Status>> futures;
  futures.reserve(kConcurrency);
  for (int i = 0; i < kConcurrency; ++i) {
    auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, read_props, schema_->field_names(),
                                                          cgfile.Get<uint64_t>(api::kPropertyFileSize),
                                                          cgfile.Get<uint64_t>(api::kPropertyFooterSize), slow_kr);
    futures.push_back(r->open_async().via(&pool).thenValue([r](arrow::Status st) -> arrow::Status {
      ARROW_RETURN_NOT_OK(st);
      ARROW_ASSIGN_OR_RAISE(auto tbl, r->take({0, 1}));
      return tbl->num_rows() == 2 ? arrow::Status::OK() : arrow::Status::Invalid("bad take");
    }));
  }
  for (auto& f : futures) {
    ASSERT_STATUS_OK(std::move(f).get());
  }
  EXPECT_EQ(calls.load(), kConcurrency);
}

}  // namespace
}  // namespace milvus_storage::test
