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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/interfaces.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/InlineExecutor.h>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/format/vortex/vortex_footer_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/format/vortex/vortex_planner.h"
#include "milvus-storage/format/vortex/vortex_translater.h"
#include "milvus-storage/format/vortex/vortex_types.h"
#include "milvus-storage/format/vortex/vortex_writer.h"
#include "milvus-storage/lob_column/lob_column_writer.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/segment/segment_writer.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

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

class VortexEncryptionTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_AND_ASSIGN(dir_, arrow::internal::TemporaryDir::Make("vortex-cmek-test-"));
    root_ = dir_->path().ToString();
    fs_ = std::make_shared<arrow::fs::LocalFileSystem>();
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema({true, true, true, false}));
    ASSERT_AND_ASSIGN(batch_, CreateTestData(schema_, 0, false, 2048, 4, 32, {true, true, true, false}));
  }

  api::Properties MakeProps(int version = 2, bool stats = true) {
    api::Properties props;
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root_.c_str()), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_FORMAT_VERSION, std::to_string(version).c_str()),
              std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS, stats ? "true" : "false"), std::nullopt);
    return props;
  }

  api::Properties MakeEncryptedProps(const std::string& raw_key,
                                     const std::string& raw_meta,
                                     int version = 2,
                                     bool stats = true,
                                     const std::string& alg = ENCRYPTION_ALGORITHM_AES_GCM_V1) {
    auto props = MakeProps(version, stats);
    props[PROPERTY_WRITER_ENC_ENABLE] = true;
    props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
    props[PROPERTY_WRITER_ENC_META] = raw_meta;
    props[PROPERTY_WRITER_ENC_ALGORITHM] = alg;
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

TEST_F(VortexEncryptionTest, RoundtripKeysVersionsStatsAndWindows) {
  for (const char* alg : {ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1}) {
    for (const auto& [key_len, version, stats] :
         std::vector<std::tuple<size_t, int, bool>>{{16, 1, false}, {24, 1, true}, {24, 2, false}, {32, 2, true}}) {
      SCOPED_TRACE(std::string(alg) + "_k" + std::to_string(key_len) + "_v" + std::to_string(version));
      const std::string raw_key = MakeBinaryKey(key_len, static_cast<uint8_t>(key_len + version));
      std::string raw_meta("meta\0v", 6);
      raw_meta += std::to_string(version);
      const std::string path = root_ + "/enc_" + alg + "_" + std::to_string(key_len) + "_v" + std::to_string(version) +
                               "_" + (stats ? "1" : "0") + ".vx";
      ASSERT_AND_ASSIGN(auto cg, WriteVortex(path, MakeEncryptedProps(raw_key, raw_meta, version, stats, alg), batch_));

      std::atomic<int> kms_calls{0};
      std::string seen_meta;
      auto reader = std::make_shared<vortex::VortexFormatReader>(
          fs_, schema_, path, std::make_shared<const api::Properties>(MakeProps(version, stats)),
          schema_->field_names(), cg.Get<uint64_t>(api::kPropertyFileSize), cg.Get<uint64_t>(api::kPropertyFooterSize),
          [&](const std::string& m) {
            ++kms_calls;
            seen_meta = m;
            return raw_key;
          });
      ASSERT_STATUS_OK(reader->open());
      EXPECT_EQ(seen_meta, raw_meta);

      ASSERT_AND_ASSIGN(auto stream, reader->read_with_range(0, static_cast<uint64_t>(batch_->num_rows())));
      ASSERT_AND_ASSIGN(auto tbl, stream->ToTable());
      ASSERT_AND_ASSIGN(auto combined, tbl->CombineChunksToBatch());
      EXPECT_TRUE(combined->Equals(*batch_));

      ASSERT_AND_ASSIGN(auto cloned, reader->clone_reader());
      ASSERT_AND_ASSIGN(auto taken, cloned->take({0, 100, batch_->num_rows() - 1}));
      EXPECT_EQ(taken->num_rows(), 3);
      EXPECT_EQ(kms_calls.load(), 1);
    }
  }

  // Empty encryption metadata roundtrip exercises the (null, 0) metadata FFI path.
  const std::string empty_meta_key = MakeBinaryKey(16, 0x29);
  const std::string empty_meta_path = root_ + "/empty_meta.vx";
  ASSERT_AND_ASSIGN(auto empty_meta_cg, WriteVortex(empty_meta_path, MakeEncryptedProps(empty_meta_key, ""), batch_));
  std::string seen_empty_meta = "non-empty";
  auto empty_meta_reader = std::make_shared<vortex::VortexFormatReader>(
      fs_, schema_, empty_meta_path, std::make_shared<const api::Properties>(MakeProps()), schema_->field_names(),
      empty_meta_cg.Get<uint64_t>(api::kPropertyFileSize), empty_meta_cg.Get<uint64_t>(api::kPropertyFooterSize),
      [&](const std::string& m) {
        seen_empty_meta = m;
        return empty_meta_key;
      });
  ASSERT_STATUS_OK(empty_meta_reader->open());
  EXPECT_TRUE(seen_empty_meta.empty());
  ASSERT_AND_ASSIGN(auto empty_meta_stream,
                    empty_meta_reader->read_with_range(0, static_cast<uint64_t>(batch_->num_rows())));
  ASSERT_AND_ASSIGN(auto empty_meta_tbl, empty_meta_stream->ToTable());
  ASSERT_AND_ASSIGN(auto empty_meta_combined, empty_meta_tbl->CombineChunksToBatch());
  EXPECT_TRUE(empty_meta_combined->Equals(*batch_));
}

TEST_F(VortexEncryptionTest, ErrorCasesTamperingAndPlaintextFallback) {
  const std::string raw_key = MakeBinaryKey(32, 0x55);
  auto bad_alg = vortex::VortexFileWriter::Open(
      fs_, schema_, root_ + "/bad_alg.vx",
      std::make_shared<const api::Properties>(MakeEncryptedProps(raw_key, "k", 2, true, "UNSUPPORTED_ALG")));
  EXPECT_TRUE(bad_alg.status().IsInvalid());

  // Oversized encryption metadata (> MAX_POSTSCRIPT_SIZE) is rejected eagerly on Open.
  auto oversized_meta = vortex::VortexFileWriter::Open(
      fs_, schema_, root_ + "/oversized_meta.vx",
      std::make_shared<const api::Properties>(MakeEncryptedProps(raw_key, std::string(65536, 'm'))));
  EXPECT_FALSE(oversized_meta.ok());

  // AES_GCM_CTR_V1 also authenticates metadata/footer: missing, wrong, or tampered footer fails open.
  const std::string ctr_path = root_ + "/ctr_valid.vx";
  ASSERT_AND_ASSIGN(
      auto ctr_cg,
      WriteVortex(ctr_path, MakeEncryptedProps(raw_key, "ctr-k", 2, true, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1),
                  batch_));
  const auto ctr_file_size = ctr_cg.Get<uint64_t>(api::kPropertyFileSize);
  const auto ctr_footer_size = ctr_cg.Get<uint64_t>(api::kPropertyFooterSize);
  auto props = std::make_shared<const api::Properties>(MakeProps());
  EXPECT_FALSE(
      std::make_shared<vortex::VortexFormatReader>(fs_, schema_, ctr_path, props, schema_->field_names())->open().ok());
  EXPECT_FALSE(std::make_shared<vortex::VortexFormatReader>(fs_, schema_, ctr_path, props, schema_->field_names(),
                                                            ctr_file_size, ctr_footer_size,
                                                            [](const std::string&) { return MakeBinaryKey(32, 0x99); })
                   ->open()
                   .ok());

  const std::string ctr_tampered_footer = root_ + "/ctr_tampered_footer.vx";
  std::filesystem::copy_file(ctr_path, ctr_tampered_footer);
  {
    std::fstream f(ctr_tampered_footer, std::ios::in | std::ios::out | std::ios::binary);
    // EOF layout: [version: u16][postscript_len: u16][magic: 4B]. Flip the last byte before Postscript
    // (guaranteed inside the GCM-encrypted footer/metadata, not in ZoneMap or alignment padding).
    f.seekg(static_cast<std::streamoff>(ctr_file_size - 6));
    uint8_t ps_len_bytes[2] = {0, 0};
    f.read(reinterpret_cast<char*>(ps_len_bytes), 2);
    const uint64_t ps_len = static_cast<uint64_t>(ps_len_bytes[0]) | (static_cast<uint64_t>(ps_len_bytes[1]) << 8);
    const auto tamper_offset = ctr_file_size - vortex::VortexEofSize() - ps_len - 1;
    f.seekg(static_cast<std::streamoff>(tamper_offset));
    char b = 0;
    f.read(&b, 1);
    b ^= 0x5A;
    f.seekp(static_cast<std::streamoff>(tamper_offset));
    f.write(&b, 1);
  }
  EXPECT_FALSE(std::make_shared<vortex::VortexFormatReader>(fs_, schema_, ctr_tampered_footer, props,
                                                            schema_->field_names(), ctr_file_size, ctr_footer_size,
                                                            [&](const std::string&) { return raw_key; })
                   ->open()
                   .ok());

  const std::string path = root_ + "/valid.vx";
  ASSERT_AND_ASSIGN(auto cg, WriteVortex(path, MakeEncryptedProps(raw_key, "k1"), batch_));

  EXPECT_FALSE(
      std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, props, schema_->field_names())->open().ok());
  EXPECT_FALSE(std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, props, schema_->field_names(), 0, 0,
                                                            [](const std::string&) { return MakeBinaryKey(32, 0x99); })
                   ->open()
                   .ok());

  // KeyRetriever returning empty string (KEY_NOT_FOUND) or invalid key lengths fails cleanly.
  for (const std::string& bad_returned_key : {std::string(), std::string(15, 'k'), std::string(20, 'k')}) {
    EXPECT_FALSE(std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, props, schema_->field_names(), 0, 0,
                                                              [&](const std::string&) { return bad_returned_key; })
                     ->open()
                     .ok());
  }

  const std::string secret = "SECRET_TOKEN_987654";
  auto st =
      std::make_shared<vortex::VortexFormatReader>(
          fs_, schema_, path, props, schema_->field_names(), 0, 0,
          [&](const std::string&) -> std::string { throw std::runtime_error("__LOON_FFI_ERRCODE__=99 " + secret); })
          ->open();
  ASSERT_FALSE(st.ok());
  EXPECT_EQ(st.ToString().find(secret), std::string::npos);

  // Typed retryable exceptions preserve their retry classification on sync and async opens,
  // even when the diagnostic suffix contains invalid UTF-8 bytes, while still hiding secret text.
  const std::string non_utf8_secret = std::string("\xff\xfe") + secret;
  for (const bool use_async : {false, true}) {
    auto r = std::make_shared<vortex::VortexFormatReader>(
        fs_, schema_, path, props, schema_->field_names(), 0, 0, [&](const std::string&) -> std::string {
          throw milvus::SegcoreError(milvus::StorageTransientError, non_utf8_secret);
        });
    auto transient_st = use_async ? std::move(r->open_async()).get() : r->open();
    ASSERT_FALSE(transient_st.ok());
    EXPECT_EQ(transient_st.ToString().find(secret), std::string::npos);
    auto detail = ExtendStatusDetail::UnwrapStatus(transient_st);
    ASSERT_NE(detail, nullptr);
    EXPECT_TRUE(detail->retryable());
  }

  const std::string tampered = root_ + "/tampered.vx";
  std::filesystem::copy_file(path, tampered);
  {
    std::fstream f(tampered, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(32);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x5A;
    f.seekp(32);
    f.write(&b, 1);
  }
  auto tr = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, tampered, props, schema_->field_names(), 0, 0,
                                                         [&](const std::string&) { return raw_key; });
  bool tampered_failed = !tr->open().ok();
  if (!tampered_failed) {
    auto rr = tr->read_with_range(0, static_cast<uint64_t>(batch_->num_rows()));
    tampered_failed = !rr.ok() || !(*rr)->ToTable().ok();
  }
  EXPECT_TRUE(tampered_failed);

  const std::string plain = root_ + "/plain.vx";
  ASSERT_AND_ASSIGN(auto pcg, WriteVortex(plain, MakeProps(), batch_));
  std::atomic<int> calls{0};
  ASSERT_STATUS_OK(std::make_shared<vortex::VortexFormatReader>(fs_, schema_, plain, props, schema_->field_names(),
                                                                pcg.Get<uint64_t>(api::kPropertyFileSize),
                                                                pcg.Get<uint64_t>(api::kPropertyFooterSize),
                                                                [&](const std::string&) {
                                                                  ++calls;
                                                                  return raw_key;
                                                                })
                       ->open());
  EXPECT_EQ(calls.load(), 0);

  // SegmentWriter and LobColumnWriter reject encrypted writes until their readers support KeyRetriever.
  {
    auto enc_props = MakeEncryptedProps(raw_key, "seg-key");
    ASSERT_EQ(api::SetValue(enc_props, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SINGLE), std::nullopt);
    ASSERT_EQ(api::SetValue(enc_props, PROPERTY_WRITER_FORMAT, LOON_FORMAT_VORTEX), std::nullopt);
    auto shared_enc_props = std::make_shared<const api::Properties>(enc_props);

    segment::SegmentWriterConfig seg_cfg;
    seg_cfg.segment_path = root_ + "/enc_seg";
    seg_cfg.properties = shared_enc_props;
    auto seg_writer = segment::SegmentWriter::Create(fs_, schema_, seg_cfg);
    EXPECT_TRUE(seg_writer.status().IsNotImplemented());

    lob_column::LobColumnConfig lob_cfg;
    lob_cfg.field_id = 100;
    lob_cfg.lob_base_path = root_ + "/enc_lob";
    lob_cfg.properties = shared_enc_props;
    auto lob_writer = lob_column::CreateLobColumnWriter(fs_, lob_cfg);
    EXPECT_TRUE(lob_writer.status().IsNotImplemented());
  }

  // Synchronous Vortex reentry (open and stream ReadNext) from inside a KMS callback must fail cleanly.
  auto preopened_plain =
      std::make_shared<vortex::VortexFormatReader>(fs_, schema_, plain, props, schema_->field_names());
  ASSERT_STATUS_OK(preopened_plain->open());
  ASSERT_AND_ASSIGN(auto preopened_stream,
                    preopened_plain->read_with_range(0, static_cast<uint64_t>(batch_->num_rows())));
  arrow::Status reentry_status = arrow::Status::OK();
  arrow::Status stream_reentry_status = arrow::Status::OK();
  auto reentry_reader = std::make_shared<vortex::VortexFormatReader>(
      fs_, schema_, path, props, schema_->field_names(), cg.Get<uint64_t>(api::kPropertyFileSize),
      cg.Get<uint64_t>(api::kPropertyFooterSize), [&](const std::string&) {
        auto nested = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, plain, props, schema_->field_names());
        reentry_status = nested->open();
        std::shared_ptr<arrow::RecordBatch> batch;
        stream_reentry_status = preopened_stream->ReadNext(&batch);
        return raw_key;
      });
  ASSERT_STATUS_OK(reentry_reader->open());
  EXPECT_FALSE(reentry_status.ok());
  EXPECT_FALSE(stream_reentry_status.ok());
}

TEST_F(VortexEncryptionTest, AsyncOpenAndConcurrentBlockingKms) {
  const std::string raw_key = MakeBinaryKey(32, 0x44);
  auto props = std::make_shared<const api::Properties>(MakeProps());

  for (const char* alg : {ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1}) {
    SCOPED_TRACE(alg);
    const std::string path = root_ + "/async_" + alg + ".vx";
    ASSERT_AND_ASSIGN(auto cg, WriteVortex(path, MakeEncryptedProps(raw_key, "async-meta", 2, true, alg), batch_));
    const auto file_size = cg.Get<uint64_t>(api::kPropertyFileSize);
    const auto footer_size = cg.Get<uint64_t>(api::kPropertyFooterSize);

    std::atomic<int> calls{0};
    auto reader = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, props, schema_->field_names(),
                                                               file_size, footer_size, [&](const std::string&) {
                                                                 ++calls;
                                                                 return raw_key;
                                                               });
    auto chain = reader->open_async()
                     .via(&folly::InlineExecutor::instance())
                     .thenValue([&](arrow::Status st) -> folly::SemiFuture<arrow::Status> {
                       FOLLY_ARROW_RETURN_NOT_OK(st);
                       FOLLY_ARROW_ASSIGN_OR_RAISE(auto cloned, reader->clone_reader());
                       return cloned->read_with_range_async(0, static_cast<uint64_t>(batch_->num_rows()))
                           .via(&folly::InlineExecutor::instance())
                           .thenValue([&, cloned](auto rr) -> folly::SemiFuture<arrow::Status> {
                             FOLLY_ARROW_ASSIGN_OR_RAISE(auto stream, std::move(rr));
                             FOLLY_ARROW_ASSIGN_OR_RAISE(auto tbl, stream->ToTable());
                             EXPECT_EQ(tbl->num_rows(), batch_->num_rows());
                             return cloned->take_async({0, 10, 20})
                                 .via(&folly::InlineExecutor::instance())
                                 .thenValue([](auto tk) {
                                   ARROW_ASSIGN_OR_RAISE(auto t, std::move(tk));
                                   return t->num_rows() == 3 ? arrow::Status::OK() : arrow::Status::Invalid("bad take");
                                 });
                           });
                     });
    ASSERT_STATUS_OK(std::move(chain).get());
    EXPECT_EQ(calls.load(), 1);

    folly::CPUThreadPoolExecutor pool(4);
    const bool expect_parallel_blocking = std::thread::hardware_concurrency() >= 2;
    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int active_calls = 0;
    bool released = false;
    std::atomic<int> slow_calls{0};
    KeyRetriever slow_kr = [&](const std::string&) {
      ++slow_calls;
      if (expect_parallel_blocking) {
        std::unique_lock<std::mutex> lock(barrier_mu);
        ++active_calls;
        if (active_calls >= 2) {
          released = true;
          barrier_cv.notify_all();
        } else {
          EXPECT_TRUE(barrier_cv.wait_for(lock, std::chrono::seconds(5), [&] { return released; }));
        }
      }
      return raw_key;
    };
    std::vector<folly::Future<arrow::Status>> futs;
    for (int i = 0; i < 6; ++i) {
      auto r = std::make_shared<vortex::VortexFormatReader>(fs_, schema_, path, props, schema_->field_names(),
                                                            file_size, footer_size, slow_kr);
      futs.push_back(r->open_async().via(&pool).thenValue([r](arrow::Status st) -> arrow::Status {
        ARROW_RETURN_NOT_OK(st);
        ARROW_ASSIGN_OR_RAISE(auto t, r->take({0, 1}));
        return t->num_rows() == 2 ? arrow::Status::OK() : arrow::Status::Invalid("bad take");
      }));
    }
    for (auto& f : futs) ASSERT_STATUS_OK(std::move(f).get());
    EXPECT_EQ(slow_calls.load(), 6);
  }
}

TEST_F(VortexEncryptionTest, EncryptedV2LoadsZoneMapStatisticsSyncAndAsync) {
  for (const char* alg : {ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1}) {
    const std::string raw_key = MakeBinaryKey(32, 0x77);
    const std::string path = root_ + "/v2_stats_" + alg + ".vx";
    auto write_props = MakeEncryptedProps(raw_key, "stats-meta", /*version=*/2, /*stats=*/true, alg);
    ASSERT_EQ(api::SetValue(write_props, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, "131072"), std::nullopt);
    ASSERT_AND_ASSIGN(auto cg, WriteVortex(path, write_props, batch_));
    const auto file_size = cg.Get<uint64_t>(api::kPropertyFileSize);
    const auto footer_size = cg.Get<uint64_t>(api::kPropertyFooterSize);

    auto read_props = MakeProps(/*version=*/2, /*stats=*/true);
    ASSERT_EQ(api::SetValue(read_props, PROPERTY_READER_ENABLE_OPEN_WITH_STATISTIC, "true"), std::nullopt);
    auto shared_props = std::make_shared<const api::Properties>(read_props);

    for (const bool use_async : {false, true}) {
      SCOPED_TRACE(std::string(alg) + (use_async ? "_async" : "_sync"));
      std::atomic<int> kms_calls{0};
      auto reader = std::make_shared<vortex::VortexFormatReader>(
          fs_, schema_, path, shared_props, schema_->field_names(), file_size, footer_size, [&](const std::string& m) {
            EXPECT_EQ(m, "stats-meta");
            ++kms_calls;
            return raw_key;
          });
      if (use_async) {
        ASSERT_STATUS_OK(std::move(reader->open_async()).get());
      } else {
        ASSERT_STATUS_OK(reader->open());
      }
      EXPECT_EQ(kms_calls.load(), 1);

      ASSERT_AND_ASSIGN(auto metas, reader->get_chunk_metadatas());
      ASSERT_FALSE(metas.empty());
      bool saw_column_stats = false;
      for (const auto& meta : metas) {
        if (meta.column_statistics) {
          auto it = meta.column_statistics->find("id");
          if (it != meta.column_statistics->end()) {
            EXPECT_NE(it->second.min, nullptr);
            EXPECT_NE(it->second.max, nullptr);
            EXPECT_TRUE(it->second.null_count.has_value());
            saw_column_stats = true;
          }
        }
      }
      EXPECT_TRUE(saw_column_stats);
    }
  }
}

class TrackingSparseRangeFile final : public vortex::VortexRangeFile, public arrow::io::RandomAccessFile {
  public:
  void Resize(uint64_t size) override {
    std::lock_guard<std::mutex> lock(mu_);
    data_.resize(size, 0);
  }
  arrow::Status WriteAt(const uint64_t& offset, const std::shared_ptr<arrow::Buffer>& data) override {
    std::lock_guard<std::mutex> lock(mu_);
    const auto len = static_cast<uint64_t>(data->size());
    if (offset + len > data_.size()) {
      data_.resize(offset + len, 0);
    }
    std::memcpy(data_.data() + offset, data->data(), len);
    writes_.push_back({offset, len});
    return arrow::Status::OK();
  }
  void Punch(uint64_t offset, uint64_t length) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (offset < data_.size()) {
      std::memset(data_.data() + offset, 0, std::min<uint64_t>(length, data_.size() - offset));
    }
  }
  uint64_t Size() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return data_.size();
  }
  arrow::Result<int64_t> ReadAt(int64_t pos, int64_t nbytes, void* out) const override {
    std::lock_guard<std::mutex> lock(mu_);
    if (pos < 0 || nbytes < 0)
      return arrow::Status::Invalid("bad read");
    const auto avail = static_cast<uint64_t>(pos) >= data_.size() ? 0 : data_.size() - static_cast<uint64_t>(pos);
    const auto count = std::min<uint64_t>(static_cast<uint64_t>(nbytes), avail);
    if (count > 0)
      std::memcpy(out, data_.data() + pos, count);
    return static_cast<int64_t>(count);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos, int64_t nbytes) const override {
    ARROW_ASSIGN_OR_RAISE(auto buf, arrow::AllocateResizableBuffer(nbytes));
    ARROW_ASSIGN_OR_RAISE(auto n, ReadAt(pos, nbytes, buf->mutable_data()));
    ARROW_RETURN_NOT_OK(buf->Resize(n, false));
    return buf;
  }
  arrow::Result<int64_t> ReadAt(int64_t pos, int64_t nbytes, void* out) override {
    return static_cast<const TrackingSparseRangeFile*>(this)->ReadAt(pos, nbytes, out);
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t pos, int64_t nbytes) override {
    return static_cast<const TrackingSparseRangeFile*>(this)->ReadAt(pos, nbytes);
  }
  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    ARROW_ASSIGN_OR_RAISE(auto n, ReadAt(pos_, nbytes, out));
    pos_ += n;
    return n;
  }
  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(auto buf, ReadAt(pos_, nbytes));
    pos_ += buf->size();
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

  std::vector<vortex::ByteRange> Writes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return writes_;
  }

  private:
  mutable std::mutex mu_;
  std::vector<uint8_t> data_;
  std::vector<vortex::ByteRange> writes_;
  int64_t pos_ = 0;
  bool closed_ = false;
};

class TrackingSparseRangeFS final : public arrow::fs::LocalFileSystem, public vortex::VortexRangeFileProvider {
  public:
  arrow::Result<std::shared_ptr<vortex::VortexRangeFile>> GetVortexRangeFile(const std::string& path) const override {
    return GetFile(path);
  }
  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    return GetFile(path);
  }
  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& path) override {
    auto f = GetFile(path);
    arrow::fs::FileInfo info(path, arrow::fs::FileType::File);
    info.set_size(static_cast<int64_t>(f->Size()));
    return info;
  }
  std::shared_ptr<TrackingSparseRangeFile> GetFile(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto& slot = files_[path];
    if (!slot)
      slot = std::make_shared<TrackingSparseRangeFile>();
    return slot;
  }

  private:
  mutable std::mutex mu_;
  mutable std::unordered_map<std::string, std::shared_ptr<TrackingSparseRangeFile>> files_;
};

TEST_F(VortexEncryptionTest, FooterReaderSparseOpenRefreshAndTranslater) {
  ASSERT_AND_ASSIGN(auto big_batch, CreateTestData(schema_, 0, true, 16384, 4, 64, {true, true, true, false}));
  const std::string raw_key = MakeBinaryKey(24, 0x22);
  const auto eof_size = vortex::VortexEofSize();

  for (const char* alg : {ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1}) {
    SCOPED_TRACE(alg);
    const std::string path = root_ + "/large_footer_test_" + alg + ".vx";
    auto write_props = MakeEncryptedProps(raw_key, "footer-key", /*version=*/2, /*stats=*/true, alg);
    ASSERT_EQ(api::SetValue(write_props, PROPERTY_WRITER_VORTEX_V2_ROW_GROUP_MAX_SIZE, "131072"), std::nullopt);
    ASSERT_AND_ASSIGN(auto cg, WriteVortex(path, write_props, big_batch));
    const auto file_size = cg.Get<uint64_t>(api::kPropertyFileSize);
    const auto footer_size = cg.Get<uint64_t>(api::kPropertyFooterSize);
    ASSERT_GT(file_size, 256u * 1024u);

    // 1. Wrong key with known footer_size: single footer read, single KMS call.
    auto bad_fs = std::make_shared<TrackingSparseRangeFS>();
    std::atomic<int> bad_calls{0};
    vortex::VortexFooterReader bad_fr(bad_fs, "bad.sparse", path, file_size, footer_size, [&](const std::string&) {
      ++bad_calls;
      return MakeBinaryKey(24, 0x88);
    });
    ASSERT_STATUS_NOT_OK(bad_fr.Open(fs_, true));
    EXPECT_EQ(bad_calls.load(), 1);
    ASSERT_EQ(bad_fs->GetFile("bad.sparse")->Writes().size(), 1u);
    EXPECT_EQ(bad_fs->GetFile("bad.sparse")->Writes().front().length, footer_size + eof_size);

    // 2. Missing key retriever: single footer read, zero KMS calls.
    auto missing_fs = std::make_shared<TrackingSparseRangeFS>();
    vortex::VortexFooterReader missing_fr(missing_fs, "missing.sparse", path, file_size, footer_size);
    ASSERT_STATUS_NOT_OK(missing_fr.Open(fs_, true));
    ASSERT_EQ(missing_fs->GetFile("missing.sparse")->Writes().size(), 1u);
    EXPECT_EQ(missing_fs->GetFile("missing.sparse")->Writes().front().length, footer_size + eof_size);

    // 3. Wrong key with unknown footer_size (0): single initial probe (< file_size), single KMS call.
    auto unknown_fs = std::make_shared<TrackingSparseRangeFS>();
    std::atomic<int> unknown_calls{0};
    vortex::VortexFooterReader unknown_fr(unknown_fs, "unknown.sparse", path, file_size, 0, [&](const std::string&) {
      ++unknown_calls;
      return MakeBinaryKey(24, 0x99);
    });
    ASSERT_STATUS_NOT_OK(unknown_fr.Open(fs_, true));
    EXPECT_EQ(unknown_calls.load(), 1);
    ASSERT_EQ(unknown_fs->GetFile("unknown.sparse")->Writes().size(), 1u);
    EXPECT_LT(unknown_fs->GetFile("unknown.sparse")->Writes().front().length, file_size);

    // 4. Tiny footer_size hint (1 byte, shorter than postscript): expands exactly, 1 KMS call.
    auto tiny_fs = std::make_shared<TrackingSparseRangeFS>();
    std::atomic<int> tiny_calls{0};
    vortex::VortexFooterReader tiny_fr(tiny_fs, "tiny.sparse", path, file_size, /*footer_size=*/1,
                                       [&](const std::string& m) {
                                         EXPECT_EQ(m, "footer-key");
                                         ++tiny_calls;
                                         return raw_key;
                                       });
    ASSERT_STATUS_OK(tiny_fr.Open(fs_, false));
    EXPECT_EQ(tiny_calls.load(), 1);
    EXPECT_EQ(tiny_fr.rows(), static_cast<uint64_t>(big_batch->num_rows()));

    // 5. Postscript-only footer_size hint (postscript fits, footer body truncated): exact 1-step expansion, 1 KMS call.
    uint64_t ps_len = 0;
    {
      std::ifstream f(path, std::ios::binary);
      f.seekg(static_cast<std::streamoff>(file_size - 6));
      uint8_t ps_len_bytes[2] = {0, 0};
      f.read(reinterpret_cast<char*>(ps_len_bytes), 2);
      ps_len = static_cast<uint64_t>(ps_len_bytes[0]) | (static_cast<uint64_t>(ps_len_bytes[1]) << 8);
    }
    ASSERT_GT(ps_len, 0u);
    ASSERT_LT(ps_len, footer_size);
    auto mid_fs = std::make_shared<TrackingSparseRangeFS>();
    std::atomic<int> mid_calls{0};
    vortex::VortexFooterReader mid_fr(mid_fs, "mid.sparse", path, file_size, ps_len, [&](const std::string& m) {
      EXPECT_EQ(m, "footer-key");
      ++mid_calls;
      return raw_key;
    });
    ASSERT_STATUS_OK(mid_fr.Open(fs_, false));
    EXPECT_EQ(mid_calls.load(), 1);
    const auto mid_writes = mid_fs->GetFile("mid.sparse")->Writes();
    ASSERT_GE(mid_writes.size(), 2u);
    EXPECT_LE(mid_writes.size(), 3u);
    EXPECT_EQ(mid_writes[0].length, ps_len + eof_size);
    EXPECT_EQ(mid_writes[1].offset + mid_writes[1].length, mid_writes[0].offset);
    EXPECT_EQ(mid_fr.rows(), static_cast<uint64_t>(big_batch->num_rows()));

    // 6. Corrupt magic bytes fails immediately with a single read and zero KMS calls.
    const std::string corrupt_path = root_ + "/corrupt_" + alg + ".vx";
    std::filesystem::copy_file(path, corrupt_path);
    {
      std::fstream f(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
      f.seekp(static_cast<std::streamoff>(file_size - 1));
      char bad = 'X';
      f.write(&bad, 1);
    }
    auto corrupt_fs = std::make_shared<TrackingSparseRangeFS>();
    std::atomic<int> corrupt_calls{0};
    vortex::VortexFooterReader corrupt_fr(corrupt_fs, "corrupt.sparse", corrupt_path, file_size, footer_size,
                                          [&](const std::string&) {
                                            ++corrupt_calls;
                                            return raw_key;
                                          });
    ASSERT_STATUS_NOT_OK(corrupt_fr.Open(fs_, false));
    EXPECT_FALSE(corrupt_fr.opened());
    EXPECT_EQ(corrupt_fr.file_schema(), nullptr);
    EXPECT_EQ(corrupt_calls.load(), 0);
    ASSERT_EQ(corrupt_fs->GetFile("corrupt.sparse")->Writes().size(), 1u);

    // 7. Encrypted V2 LoadZoneMaps refresh + VortexTranslater + read_with_plan end-to-end.
    // Start with a 1-byte hint so LoadFooter expands only to the Footer/Postscript tail without
    // ZoneMaps; LoadZoneMaps then materializes the ZoneMap segments and refreshes the segment
    // cache while reusing the resolved key (still 1 KMS call total).
    auto sparse_fs = std::make_shared<TrackingSparseRangeFS>();
    std::atomic<int> ok_calls{0};
    KeyRetriever kr = [&](const std::string& m) {
      EXPECT_EQ(m, "footer-key");
      ++ok_calls;
      return raw_key;
    };
    auto fr =
        std::make_shared<vortex::VortexFooterReader>(sparse_fs, "ok.sparse", path, file_size, /*footer_size=*/1, kr);
    ASSERT_STATUS_OK(fr->Open(fs_, /*load_zonemaps=*/true));
    EXPECT_EQ(ok_calls.load(), 1);
    auto id_arr = std::static_pointer_cast<arrow::Int64Array>(big_batch->GetColumnByName("id"));
    int64_t max_id = std::numeric_limits<int64_t>::min();
    for (int64_t i = 0; i < id_arr->length(); ++i) {
      if (!id_arr->IsNull(i))
        max_id = std::max(max_id, id_arr->Value(i));
    }
    ASSERT_LT(max_id, std::numeric_limits<int64_t>::max());
    ASSERT_AND_ASSIGN(auto pruned, fr->PruneRowGroups("id > " + std::to_string(max_id), {0}));
    EXPECT_TRUE(pruned.empty());

    // Synchronous PruneRowGroups reentry from inside a KMS callback must fail cleanly instead of panicking.
    arrow::Status prune_reentry_status = arrow::Status::OK();
    auto prune_reentry_reader = std::make_shared<vortex::VortexFormatReader>(
        fs_, schema_, path, std::make_shared<const api::Properties>(MakeProps(/*version=*/2, /*stats=*/true)),
        schema_->field_names(), file_size, footer_size, [&](const std::string&) {
          prune_reentry_status = fr->PruneRowGroups("id > 0", {0}).status();
          return raw_key;
        });
    ASSERT_STATUS_OK(prune_reentry_reader->open());
    EXPECT_FALSE(prune_reentry_status.ok());

    ASSERT_AND_ASSIGN(auto metas, vortex::BuildVortexCellMetas(fr, "id"));
    ASSERT_AND_ASSIGN(auto planner, vortex::VortexPlanner::Make(fr, "id", metas));
    ASSERT_AND_ASSIGN(auto plan, planner->PlanForRowRange(0, big_batch->num_rows()));
    ASSERT_AND_ASSIGN(auto translater, vortex::VortexTranslater::Make(metas, fs_, path, sparse_fs, "ok.sparse"));
    auto sparse_props = MakeProps(/*version=*/2, /*stats=*/true);
    sparse_props[PROPERTY_READER_VORTEX_CACHE_INITIAL_READ] = false;
    auto reader =
        std::make_shared<vortex::VortexFormatReader>(sparse_fs, arrow::schema({schema_->field(0)}), "ok.sparse",
                                                     std::make_shared<const api::Properties>(sparse_props),
                                                     std::vector<std::string>{"id"}, file_size, fr->footer_size(), kr);
    ASSERT_STATUS_OK(reader->open());
    std::vector<milvus::cachinglayer::cid_t> cids(metas->size());
    for (size_t i = 0; i < metas->size(); ++i) cids[i] = static_cast<milvus::cachinglayer::cid_t>(i);
    auto guards = translater->get_cells(nullptr, cids);
    ASSERT_AND_ASSIGN(auto stream, reader->read_with_plan(plan.read_plan));
    ASSERT_AND_ASSIGN(auto chunked, arrow::ImportChunkedArray(&stream));
    ASSERT_EQ(chunked->length(), big_batch->num_rows());
    arrow::ArrayVector decrypted_chunks;
    for (const auto& chunk : chunked->chunks()) {
      ASSERT_AND_ASSIGN(auto rb, arrow::RecordBatch::FromStructArray(chunk));
      decrypted_chunks.push_back(rb->column(0));
    }
    ASSERT_AND_ASSIGN(auto decrypted_ids, arrow::Concatenate(decrypted_chunks));
    EXPECT_TRUE(decrypted_ids->Equals(*big_batch->GetColumnByName("id")));
  }

  // Plaintext file opened through VortexFooterReader with a KeyRetriever makes 0 KMS calls.
  const std::string plain_path = root_ + "/plain_footer.vx";
  ASSERT_AND_ASSIGN(auto plain_cg, WriteVortex(plain_path, MakeProps(), batch_));
  auto plain_fs = std::make_shared<TrackingSparseRangeFS>();
  std::atomic<int> plain_calls{0};
  vortex::VortexFooterReader plain_fr(plain_fs, "plain.sparse", plain_path,
                                      plain_cg.Get<uint64_t>(api::kPropertyFileSize),
                                      plain_cg.Get<uint64_t>(api::kPropertyFooterSize), [&](const std::string&) {
                                        ++plain_calls;
                                        return raw_key;
                                      });
  ASSERT_STATUS_OK(plain_fr.Open(fs_, true));
  EXPECT_EQ(plain_calls.load(), 0);
}

}  // namespace
}  // namespace milvus_storage::test
