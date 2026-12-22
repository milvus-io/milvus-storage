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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <latch>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <arrow/util/key_value_metadata.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <parquet/exception.h>

#include "ffi/segment_config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/lob_column/lob_column_manager.h"
#include "milvus-storage/lob_column/lob_column_reader.h"
#include "milvus-storage/lob_column/lob_column_writer.h"
#include "milvus-storage/lob_column/lob_reference.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/segment/segment_reader.h"
#include "milvus-storage/segment/segment_writer.h"
#include "milvus-storage/transaction/transaction.h"
#include "test_env.h"

namespace milvus_storage::segment {
namespace {

std::string MakeKey(size_t len, uint8_t seed) {
  std::string key(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    key[i] = static_cast<char>((seed + i * 31) & 0xff);
  }
  key[0] = '\0';
  key[len / 2] = '\0';
  return key;
}

class SegmentLobEncryptionTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_AND_ASSIGN(dir_, arrow::internal::TemporaryDir::Make("seg-lob-cmek-test-"));
    root_ = dir_->path().ToString();
    fs_ = std::make_shared<arrow::fs::LocalFileSystem>();
    schema_ = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("content", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
        arrow::field("blob", arrow::binary(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"102"})),
    });
  }

  api::Properties MakeBaseProps(const std::string& format = LOON_FORMAT_VORTEX,
                                const std::string& parquet_backend = "") {
    api::Properties props;
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root_.c_str()), std::nullopt);
    props[PROPERTY_WRITER_POLICY] = std::string(LOON_COLUMN_GROUP_POLICY_SINGLE);
    props[PROPERTY_WRITER_FORMAT] = format;
    if (!parquet_backend.empty()) {
      props[PROPERTY_WRITER_PARQUET_BACKEND] = parquet_backend;
      props[PROPERTY_READER_PARQUET_BACKEND] = parquet_backend;
    }
    return props;
  }

  void ApplyEncryption(api::Properties& props,
                       const std::string& raw_key,
                       const std::string& meta,
                       const std::string& alg = ENCRYPTION_ALGORITHM_AES_GCM_V1) {
    props[PROPERTY_WRITER_ENC_ENABLE] = true;
    props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
    props[PROPERTY_WRITER_ENC_META] = meta;
    props[PROPERTY_WRITER_ENC_ALGORITHM] = alg;
  }

  lob_column::LobColumnConfig MakeLobConfig(int64_t field_id,
                                            lob_column::LobDataType dtype,
                                            const std::string& sub_dir,
                                            std::shared_ptr<const api::Properties> props = nullptr) {
    lob_column::LobColumnConfig cfg;
    cfg.field_id = field_id;
    cfg.data_type = dtype;
    cfg.lob_base_path = root_ + "/" + sub_dir + "/lobs/" + std::to_string(field_id);
    cfg.inline_threshold = 20;
    cfg.max_lob_file_bytes = 1024 * 1024;
    cfg.flush_threshold_bytes = 64 * 1024;
    cfg.properties = std::move(props);
    return cfg;
  }

  arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeTextBinaryBatch(int64_t start_id,
                                                                         int64_t count,
                                                                         const std::string& tag = "v") {
    arrow::Int64Builder id_b;
    arrow::StringBuilder text_b;
    arrow::BinaryBuilder bin_b;
    for (int64_t i = 0; i < count; ++i) {
      ARROW_RETURN_NOT_OK(id_b.Append(start_id + i));
      if (i % 4 == 0) {
        ARROW_RETURN_NOT_OK(text_b.Append("short_" + tag + "_" + std::to_string(i)));
        std::string bval = "bin";
        bval.push_back('\0');
        bval.push_back(static_cast<char>(0xff));
        ARROW_RETURN_NOT_OK(bin_b.Append(bval));
      } else if (i % 4 == 1) {
        ARROW_RETURN_NOT_OK(text_b.AppendNull());
        ARROW_RETURN_NOT_OK(bin_b.AppendNull());
      } else {
        ARROW_RETURN_NOT_OK(text_b.Append(std::string(64, 'A' + static_cast<char>(i % 26)) + "_" + tag));
        std::string large_bin(64, static_cast<char>(0xfe));
        large_bin[0] = '\0';
        large_bin[31] = static_cast<char>(0xff);  // deliberately invalid UTF-8 bytes allowed in BINARY
        ARROW_RETURN_NOT_OK(bin_b.Append(large_bin));
      }
    }
    ARROW_ASSIGN_OR_RAISE(auto ids, id_b.Finish());
    ARROW_ASSIGN_OR_RAISE(auto texts, text_b.Finish());
    ARROW_ASSIGN_OR_RAISE(auto bins, bin_b.Finish());
    return arrow::RecordBatch::Make(schema_, count, {ids, texts, bins});
  }

  arrow::Result<int64_t> CommitSegment(const std::string& seg_path,
                                       const SegmentWriteOutput& out,
                                       const std::shared_ptr<const api::Properties>& props) {
    ARROW_ASSIGN_OR_RAISE(auto txn, api::transaction::Transaction::Open(fs_, seg_path));
    txn->AppendFiles(*out.column_groups);
    for (const auto& lf : out.lob_files) {
      txn->AddLobFile(lf);
    }
    (void)props;
    return txn->Commit();
  }

  std::unique_ptr<arrow::internal::TemporaryDir> dir_;
  std::string root_;
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
};

TEST_F(SegmentLobEncryptionTest, LobColumnDirectFactoryPrechecksAndPostscriptMetadataBoundary) {
  // 1. Direct factory parameter checks.
  auto base_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "direct_precheck");
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(nullptr, base_cfg).ok());
  EXPECT_FALSE(lob_column::CreateLobColumnReader(nullptr, base_cfg).ok());

  auto empty_path_cfg = base_cfg;
  empty_path_cfg.lob_base_path.clear();
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(fs_, empty_path_cfg).ok());
  EXPECT_FALSE(lob_column::CreateLobColumnReader(fs_, empty_path_cfg).ok());

  auto bad_thresh_cfg = base_cfg;
  bad_thresh_cfg.inline_threshold = 0;
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(fs_, bad_thresh_cfg).ok());

  // nullptr properties normalized cleanly to plaintext.
  ASSERT_AND_ASSIGN(auto plain_w, lob_column::CreateLobColumnWriter(fs_, base_cfg));
  ASSERT_STATUS_OK(plain_w->Close().status());
  ASSERT_AND_ASSIGN(auto plain_r, lob_column::CreateLobColumnReader(fs_, base_cfg));
  ASSERT_STATUS_OK(plain_r->Close());

  // 2. Dormant writer.enc.* without writer.enc.enable=true rejected.
  {
    api::Properties dormant = MakeBaseProps();
    dormant[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(MakeKey(16, 1));
    auto cfg =
        MakeLobConfig(101, lob_column::LobDataType::kText, "dormant", std::make_shared<const api::Properties>(dormant));
    auto res = lob_column::CreateLobColumnWriter(fs_, cfg);
    EXPECT_TRUE(res.status().IsInvalid()) << res.status();
  }

  // 3. AES_GCM_CTR_V1 rejected at CreateLobColumnWriter.
  {
    api::Properties ctr = MakeBaseProps();
    ApplyEncryption(ctr, MakeKey(16, 2), "m", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
    auto cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "ctr", std::make_shared<const api::Properties>(ctr));
    auto res = lob_column::CreateLobColumnWriter(fs_, cfg);
    EXPECT_TRUE(res.status().IsInvalid()) << res.status();
  }

  // 4. Exact Postscript metadata boundary (enable_stats=true): 64512B allowed, 65526B rejected at construction
  //    even when only inline values are written (zero .vx files created).
  {
    api::Properties ok_meta_props = MakeBaseProps();
    ok_meta_props[PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS] = true;
    ApplyEncryption(ok_meta_props, MakeKey(16, 3), std::string(64512, 'M'));
    auto ok_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "meta_64512",
                                std::make_shared<const api::Properties>(ok_meta_props));
    ASSERT_AND_ASSIGN(auto w, lob_column::CreateLobColumnWriter(fs_, ok_cfg));
    ASSERT_AND_ASSIGN(auto ref, w->WriteText("tiny"));
    EXPECT_TRUE(lob_column::IsInlineData(ref.data()));
    ASSERT_STATUS_OK(w->Close().status());

    api::Properties too_big_props = MakeBaseProps();
    too_big_props[PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS] = true;
    ApplyEncryption(too_big_props, MakeKey(16, 3), std::string(65526, 'M'));
    auto bad_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "meta_65526",
                                 std::make_shared<const api::Properties>(too_big_props));
    auto bad_res = lob_column::CreateLobColumnWriter(fs_, bad_cfg);
    EXPECT_FALSE(bad_res.ok());
    EXPECT_FALSE(std::filesystem::exists(bad_cfg.lob_base_path));
  }
}

TEST_F(SegmentLobEncryptionTest, LobColumnReaderReferenceValidationSyncDedupConcurrencyAndAsyncLifetime) {
  const std::string key = MakeKey(32, 0x11);
  api::Properties enc = MakeBaseProps();
  ApplyEncryption(enc, key, "lob-k1");
  auto w_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "lob_reader_suite",
                             std::make_shared<const api::Properties>(enc));

  ASSERT_AND_ASSIGN(auto writer, lob_column::CreateLobColumnWriter(fs_, w_cfg));
  const std::vector<std::string> values{
      std::string(64, 'a'),
      "inline_val",
      std::string(80, 'b'),
      std::string(96, 'c'),
  };
  ASSERT_AND_ASSIGN(auto encoded, writer->WriteBatch(values));
  ASSERT_AND_ASSIGN(auto lob_results, writer->Close());
  ASSERT_EQ(lob_results.size(), 1u);

  // Physical .vx file must NOT be readable without key_retriever.
  {
    auto unauth_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "lob_reader_suite",
                                    std::make_shared<const api::Properties>(MakeBaseProps()));
    ASSERT_AND_ASSIGN(auto unauth_reader, lob_column::CreateLobColumnReader(fs_, unauth_cfg));
    EXPECT_FALSE(unauth_reader->ReadData(encoded[0].data(), encoded[0].size()).ok());
  }

  std::atomic<int> kms_calls{0};
  auto r_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "lob_reader_suite",
                             std::make_shared<const api::Properties>(MakeBaseProps()));
  r_cfg.key_retriever = [&](const std::string& m) {
    EXPECT_EQ(m, "lob-k1");
    kms_calls.fetch_add(1);
    return key;
  };
  ASSERT_AND_ASSIGN(auto reader, lob_column::CreateLobColumnReader(fs_, r_cfg));

  // 1. Existing null/empty contracts + new invalid reference rejections.
  EXPECT_TRUE(reader->ReadData(nullptr, 0).status().IsInvalid());
  {
    std::vector<lob_column::EncodedRef> null_batch{{nullptr, 0}};
    ASSERT_AND_ASSIGN(auto res, reader->ReadBatch(null_batch));
    ASSERT_EQ(res.size(), 1u);
    EXPECT_TRUE(res[0].empty());
  }
  {
    uint8_t dummy = 0;
    std::vector<lob_column::EncodedRef> non_null_zero{{&dummy, 0}};
    EXPECT_TRUE(reader->ReadBatchData(non_null_zero).status().IsInvalid());

    uint8_t bad_flag[24]{};
    bad_flag[0] = 0x7f;
    EXPECT_TRUE(reader->ReadData(bad_flag, sizeof(bad_flag)).status().IsInvalid());
    EXPECT_TRUE(reader->ReadBatchData({{bad_flag, sizeof(bad_flag)}}).status().IsInvalid());

    uint8_t short_lob[10]{};
    short_lob[0] = 0x01;
    EXPECT_TRUE(reader->ReadBatchData({{short_lob, sizeof(short_lob)}}).status().IsInvalid());

    uint8_t neg_offset[24]{};
    neg_offset[0] = 0x01;
    int32_t neg = -1;
    std::memcpy(neg_offset + 20, &neg, sizeof(neg));
    EXPECT_TRUE(reader->ReadBatchData({{neg_offset, sizeof(neg_offset)}}).status().IsInvalid());
  }
  auto dec0 = lob_column::DecodeLOBReference(encoded[0].data());
  auto dec2 = lob_column::DecodeLOBReference(encoded[2].data());
  EXPECT_TRUE(reader->TakeData(dec0.file_id, {}).status().IsInvalid());

  // 2. Sync duplicate + out-of-order row_offsets deduplication and backfill (no vortex-mask panic!).
  std::vector<lob_column::EncodedRef> dup_refs{
      {encoded[3].data(), encoded[3].size()}, {encoded[0].data(), encoded[0].size()},
      {encoded[3].data(), encoded[3].size()}, {encoded[1].data(), encoded[1].size()},
      {encoded[0].data(), encoded[0].size()},
  };
  ASSERT_AND_ASSIGN(auto dup_out, reader->ReadBatch(dup_refs));
  EXPECT_EQ(dup_out, (std::vector<std::string>{values[3], values[0], values[3], values[1], values[0]}));

  // Sync ReadArrowArray with duplicate + out-of-order refs.
  arrow::BinaryBuilder ref_b;
  for (const auto& er : dup_refs) {
    ASSERT_STATUS_OK(ref_b.Append(er.data, static_cast<int32_t>(er.size)));
  }
  ASSERT_AND_ASSIGN(auto ref_arr, ref_b.Finish());
  ASSERT_AND_ASSIGN(auto resolved_arr, reader->ReadArrowArray(std::static_pointer_cast<arrow::BinaryArray>(ref_arr)));
  ASSERT_EQ(resolved_arr->length(), 5);
  EXPECT_EQ(resolved_arr->GetString(0), values[3]);
  EXPECT_EQ(resolved_arr->GetString(2), values[3]);
  EXPECT_EQ(resolved_arr->GetString(4), values[0]);

  // Sync TakeData with duplicate + out-of-order indices.
  ASSERT_AND_ASSIGN(auto taken, reader->Take(dec0.file_id, {dec2.row_offset, dec0.row_offset, dec2.row_offset}));
  EXPECT_EQ(taken, (std::vector<std::string>{values[2], values[0], values[2]}));

  // 3. Warm cache hit = 0 extra KMS calls; ClearCache swaps snapshot and forces 1 KMS call on reopen.
  EXPECT_EQ(kms_calls.load(), 1);
  reader->ClearCache();
  ASSERT_AND_ASSIGN(auto after_clear, reader->ReadData(encoded[0].data(), encoded[0].size()));
  EXPECT_EQ(std::string(after_clear.begin(), after_clear.end()), values[0]);
  EXPECT_EQ(kms_calls.load(), 2);

  // 4. Four concurrent cold misses: <= 4 KMS calls, warm hit = 0 calls.
  reader->ClearCache();
  const int before_concurrent = kms_calls.load();
  constexpr int kThreads = 4;
  std::latch start_latch(kThreads);
  std::vector<std::thread> threads;
  std::atomic<int> failures{0};
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&]() {
      start_latch.arrive_and_wait();
      auto res = reader->ReadBatch(dup_refs);
      if (!res.ok() || *res != (std::vector<std::string>{values[3], values[0], values[3], values[1], values[0]})) {
        failures.fetch_add(1);
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(failures.load(), 0);
  const int cold_calls = kms_calls.load() - before_concurrent;
  EXPECT_GE(cold_calls, 1);
  EXPECT_LE(cold_calls, kThreads);
  ASSERT_STATUS_OK(reader->ReadBatch(dup_refs).status());
  EXPECT_EQ(kms_calls.load(), before_concurrent + cold_calls);

  // 5. Async future survives Close() and reader destruction before execution on caller executor.
  reader->ClearCache();
  auto pending = reader->ReadBatchAsync(dup_refs);
  ASSERT_STATUS_OK(reader->Close());
  reader.reset();
  folly::CPUThreadPoolExecutor exec(2);
  ASSERT_AND_ASSIGN(auto async_out, std::move(pending).via(&exec).get());
  EXPECT_EQ(async_out, (std::vector<std::string>{values[3], values[0], values[3], values[1], values[0]}));

  // 6. Failed open (wrong key / exception) does not poison cache.
  {
    std::atomic<bool> should_fail{true};
    auto flaky_cfg = r_cfg;
    flaky_cfg.key_retriever = [&](const std::string&) -> std::string {
      if (should_fail.load()) {
        throw std::runtime_error("transient kms error");
      }
      return key;
    };
    ASSERT_AND_ASSIGN(auto flaky_reader, lob_column::CreateLobColumnReader(fs_, flaky_cfg));
    EXPECT_FALSE(flaky_reader->ReadData(encoded[0].data(), encoded[0].size()).ok());
    should_fail.store(false);
    ASSERT_AND_ASSIGN(auto ok_bytes, flaky_reader->ReadData(encoded[0].data(), encoded[0].size()));
    EXPECT_EQ(std::string(ok_bytes.begin(), ok_bytes.end()), values[0]);
  }
}

TEST_F(SegmentLobEncryptionTest, NumericNamesOnlyMatchConfiguredLobIds) {
  auto schema = arrow::schema({arrow::field("1", arrow::int64(), false), arrow::field("01", arrow::utf8()),
                               arrow::field("002", arrow::binary())});
  auto props = std::make_shared<const api::Properties>(MakeBaseProps());
  ASSERT_AND_ASSIGN(auto input, MakeTextBinaryBatch(0, 4));
  auto batch = arrow::RecordBatch::Make(schema, input->num_rows(), input->columns());
  for (bool with_lob : {false, true}) {
    SegmentWriterConfig writer_cfg;
    const std::string dir = with_lob ? "numeric_lob" : "numeric_plain";
    writer_cfg.segment_path = root_ + "/" + dir;
    writer_cfg.properties = props;
    if (with_lob) {
      writer_cfg.lob_columns[2] = MakeLobConfig(2, lob_column::LobDataType::kBinary, dir, props);
    }
    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema, writer_cfg));
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_AND_ASSIGN(auto out, writer->Close());
    EXPECT_EQ(out.lob_files.empty(), !with_lob);

    SegmentReaderConfig reader_cfg;
    reader_cfg.properties = props;
    reader_cfg.lob_columns = writer_cfg.lob_columns;
    ASSERT_AND_ASSIGN(auto reader, SegmentReader::Create(fs_, out.column_groups, schema, {"01", "002"}, reader_cfg));
    std::shared_ptr<arrow::RecordBatch> rb;
    ASSERT_STATUS_OK(reader->ReadNext(&rb));
    ASSERT_NE(rb, nullptr);
    ASSERT_EQ(rb->num_columns(), 2);
    EXPECT_TRUE(rb->column(0)->Equals(batch->column(1)));
    EXPECT_TRUE(rb->column(1)->Equals(batch->column(2)));

    // Projection must not hide the ambiguity of a configured ID.
    reader_cfg.lob_columns[1] = MakeLobConfig(1, lob_column::LobDataType::kText, dir, props);
    auto ambiguous = SegmentReader::Create(fs_, out.column_groups, schema, {"01"}, reader_cfg);
    ASSERT_TRUE(ambiguous.status().IsInvalid());
    EXPECT_NE(ambiguous.status().message().find("duplicate field_id"), std::string::npos);
  }

  LoonLobColumnConfig column{};
  for (bool for_write : {false, true}) {
    SegmentWriterConfig cfg;
    ASSERT_STATUS_OK(ConvertLobColumns(*schema, nullptr, 0, for_write, props, cfg.lob_columns));
    column.field_id = 2;
    ASSERT_STATUS_OK(ConvertLobColumns(*schema, &column, 1, for_write, props, cfg.lob_columns));
    EXPECT_EQ(cfg.lob_columns.at(2).data_type, lob_column::LobDataType::kBinary);
    cfg.lob_columns.clear();
    column.field_id = 1;
    EXPECT_TRUE(ConvertLobColumns(*schema, &column, 1, for_write, props, cfg.lob_columns).IsInvalid());
  }

  auto mixed = arrow::schema({
      arrow::field("x", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"1"})),
      arrow::field("01", arrow::utf8()),
  });
  SegmentWriterConfig cfg;
  cfg.segment_path = root_ + "/numeric_mixed";
  cfg.properties = props;
  ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, mixed, cfg));
  ASSERT_STATUS_OK(writer->Abort());
  cfg.lob_columns[1] = MakeLobConfig(1, lob_column::LobDataType::kText, "numeric_mixed", props);
  EXPECT_TRUE(SegmentWriter::Create(fs_, mixed, cfg).status().IsInvalid());
}

TEST_F(SegmentLobEncryptionTest, BackendCapabilityMatrixTypeLimitsAndPropertiesNormalization) {
  // 1. Reject LARGE_STRING / LARGE_BINARY and LobDataType mismatch.
  {
    auto large_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("big_txt", arrow::large_utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_large";
    cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_large");
    EXPECT_TRUE(SegmentWriter::Create(fs_, large_schema, cfg).status().IsInvalid());

    auto large_bin_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("big_bin", arrow::large_binary(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kBinary, "seg_large_bin");
    EXPECT_TRUE(SegmentWriter::Create(fs_, large_bin_schema, cfg).status().IsInvalid());

    // Mismatch: STRING schema with LobDataType::kBinary.
    SegmentWriterConfig mismatch_cfg;
    mismatch_cfg.segment_path = root_ + "/seg_mismatch";
    mismatch_cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    mismatch_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kBinary, "seg_mismatch");
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, mismatch_cfg).status().IsInvalid());
  }

  // 2. Duplicate/malformed field_id, negative field_id, map_key != field_id, redundant lob_columns, null properties.
  {
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_bad_cfg";
    cfg.properties = nullptr;
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    auto bad_key_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_bad_cfg");
    bad_key_cfg.field_id = 999;
    cfg.lob_columns[101] = bad_key_cfg;
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    cfg.lob_columns.clear();
    cfg.lob_columns[777] = MakeLobConfig(777, lob_column::LobDataType::kText, "seg_bad_cfg");  // not in schema
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    auto bad_meta_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"12abc"})),
    });
    cfg.lob_columns.clear();
    EXPECT_TRUE(SegmentWriter::Create(fs_, bad_meta_schema, cfg).status().IsInvalid());

    auto dup_id_schema = arrow::schema({
        arrow::field("a", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("b", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
    });
    EXPECT_TRUE(SegmentWriter::Create(fs_, dup_id_schema, cfg).status().IsInvalid());
  }

  // 3. Backend capability matrix at SegmentWriter::Create.
  {
    auto no_lob_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
    });

    // Parquet (cpp & rust) encrypted with empty meta -> rejected!
    for (const std::string& backend : {"cpp", "rust"}) {
      for (size_t klen : {size_t{16}, size_t{24}}) {
        api::Properties p = MakeBaseProps(LOON_FORMAT_PARQUET, backend);
        ApplyEncryption(p, MakeKey(klen, 5), "");
        SegmentWriterConfig cfg;
        cfg.segment_path = root_ + "/seg_pq_empty_meta_" + backend;
        cfg.properties = std::make_shared<const api::Properties>(p);
        EXPECT_TRUE(SegmentWriter::Create(fs_, no_lob_schema, cfg).status().IsInvalid())
            << "backend=" << backend << " klen=" << klen;
      }
    }

    // Pure Vortex encrypted with empty meta -> allowed!
    {
      api::Properties p = MakeBaseProps(LOON_FORMAT_VORTEX);
      ApplyEncryption(p, MakeKey(24, 6), "");
      SegmentWriterConfig cfg;
      cfg.segment_path = root_ + "/seg_vx_empty_meta";
      cfg.properties = std::make_shared<const api::Properties>(p);
      cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_vx_empty_meta");
      ASSERT_AND_ASSIGN(auto w, SegmentWriter::Create(fs_, schema_, cfg));
      ASSERT_STATUS_OK(w->Abort());
    }

    // Rust Parquet with 24B key or CTR -> rejected.
    {
      api::Properties p24 = MakeBaseProps(LOON_FORMAT_PARQUET, "rust");
      ApplyEncryption(p24, MakeKey(24, 7), "m24");
      SegmentWriterConfig cfg;
      cfg.segment_path = root_ + "/seg_rust_24";
      cfg.properties = std::make_shared<const api::Properties>(p24);
      EXPECT_TRUE(SegmentWriter::Create(fs_, no_lob_schema, cfg).status().IsInvalid());

      api::Properties pctr = MakeBaseProps(LOON_FORMAT_PARQUET, "rust");
      ApplyEncryption(pctr, MakeKey(16, 7), "mctr", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
      cfg.properties = std::make_shared<const api::Properties>(pctr);
      EXPECT_TRUE(SegmentWriter::Create(fs_, no_lob_schema, cfg).status().IsInvalid());
    }

    // C++ Parquet CTR + LOB -> rejected (LOB is Vortex, GCM only).
    {
      api::Properties p = MakeBaseProps(LOON_FORMAT_PARQUET, "cpp");
      ApplyEncryption(p, MakeKey(16, 8), "mctr", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
      SegmentWriterConfig cfg;
      cfg.segment_path = root_ + "/seg_cpp_ctr_lob";
      cfg.properties = std::make_shared<const api::Properties>(p);
      cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_cpp_ctr_lob");
      EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());
    }

    // Unknown algorithm -> rejected cleanly (must not hit assert(false)).
    {
      api::Properties p = MakeBaseProps(LOON_FORMAT_PARQUET, "cpp");
      ApplyEncryption(p, MakeKey(16, 9), "m", "UNKNOWN_ALG_V99");
      SegmentWriterConfig cfg;
      cfg.segment_path = root_ + "/seg_unknown_alg";
      cfg.properties = std::make_shared<const api::Properties>(p);
      EXPECT_TRUE(SegmentWriter::Create(fs_, no_lob_schema, cfg).status().IsInvalid());
    }

    // Unsupported format (lance-table / iceberg-table) with encryption -> rejected.
    for (const std::string& unsup_fmt : {LOON_FORMAT_LANCE_TABLE, LOON_FORMAT_ICEBERG_TABLE}) {
      api::Properties p = MakeBaseProps(unsup_fmt);
      ApplyEncryption(p, MakeKey(16, 10), "m");
      SegmentWriterConfig cfg;
      cfg.segment_path = root_ + "/seg_unsup_" + unsup_fmt;
      cfg.properties = std::make_shared<const api::Properties>(p);
      EXPECT_TRUE(SegmentWriter::Create(fs_, no_lob_schema, cfg).status().IsInvalid());
    }

    // size_based and schema_based policies must precheck target formats without calling
    // size_based->get_column_groups().
    {
      api::Properties sb_props = MakeBaseProps(LOON_FORMAT_PARQUET, "cpp");
      sb_props[PROPERTY_WRITER_POLICY] = std::string(LOON_COLUMN_GROUP_POLICY_SIZE_BASED);
      sb_props[PROPERTY_WRITER_SIZE_BASE_MACS] = int64_t{1024};
      sb_props[PROPERTY_WRITER_SIZE_BASE_MCIG] = int64_t{4};
      ApplyEncryption(sb_props, MakeKey(16, 13), "");  // empty meta on Parquet -> rejected cleanly at Create!
      SegmentWriterConfig sb_cfg;
      sb_cfg.segment_path = root_ + "/seg_size_based_bad";
      sb_cfg.properties = std::make_shared<const api::Properties>(sb_props);
      EXPECT_TRUE(SegmentWriter::Create(fs_, no_lob_schema, sb_cfg).status().IsInvalid());

      // schema_based with mixed parquet + vortex groups enforces both Parquet non-empty meta and Vortex AES_GCM_V1.
      api::Properties sc_props = MakeBaseProps(LOON_FORMAT_VORTEX);
      sc_props[PROPERTY_WRITER_POLICY] = std::string(LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED);
      sc_props[PROPERTY_WRITER_SCHEMA_BASE_PATTERNS] = std::vector<std::string>{"id", "content|blob"};
      sc_props[PROPERTY_WRITER_SCHEMA_BASE_FORMATS] = std::vector<std::string>{LOON_FORMAT_PARQUET, LOON_FORMAT_VORTEX};
      ApplyEncryption(sc_props, MakeKey(16, 14), "");  // empty meta disallowed because group 0 is parquet!
      SegmentWriterConfig sc_cfg;
      sc_cfg.segment_path = root_ + "/seg_schema_based_bad";
      sc_cfg.properties = std::make_shared<const api::Properties>(sc_props);
      EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, sc_cfg).status().IsInvalid());
    }

    // Main Vortex Postscript capacity precheck at SegmentWriter::Create (no LOB, and with short-meta LOB).
    {
      api::Properties p_ok = MakeBaseProps(LOON_FORMAT_VORTEX);
      p_ok[PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS] = true;
      ApplyEncryption(p_ok, MakeKey(16, 11), std::string(64512, 'V'));
      SegmentWriterConfig cfg;
      cfg.segment_path = root_ + "/seg_vx_main_64512";
      cfg.properties = std::make_shared<const api::Properties>(p_ok);
      ASSERT_AND_ASSIGN(auto w, SegmentWriter::Create(fs_, no_lob_schema, cfg));
      ASSERT_STATUS_OK(w->Abort());

      api::Properties p_bad = MakeBaseProps(LOON_FORMAT_VORTEX);
      p_bad[PROPERTY_WRITER_VORTEX_ENABLE_STATISTICS] = true;
      ApplyEncryption(p_bad, MakeKey(16, 11), std::string(65526, 'V'));
      cfg.segment_path = root_ + "/seg_vx_main_65526";
      cfg.properties = std::make_shared<const api::Properties>(p_bad);
      EXPECT_FALSE(SegmentWriter::Create(fs_, no_lob_schema, cfg).ok());

      // Even when LOB explicitly configures a valid short metadata, main Vortex oversized metadata fails at Create!
      api::Properties lob_short = MakeBaseProps(LOON_FORMAT_VORTEX);
      ApplyEncryption(lob_short, MakeKey(16, 12), "short");
      cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_vx_main_65526_lob",
                                           std::make_shared<const api::Properties>(lob_short));
      EXPECT_FALSE(SegmentWriter::Create(fs_, schema_, cfg).ok());
    }
  }

  // 4. Dual Properties inheritance & explicit disable/dormant rejection.
  {
    api::Properties main_enc = MakeBaseProps(LOON_FORMAT_VORTEX);
    ApplyEncryption(main_enc, MakeKey(16, 20), "main-m");
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_enc_conflict";
    cfg.properties = std::make_shared<const api::Properties>(main_enc);

    // Explicit enable=false on LOB while main_enc=true -> rejected!
    api::Properties lob_disabled = MakeBaseProps();
    lob_disabled[PROPERTY_WRITER_ENC_ENABLE] = false;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_enc_conflict",
                                         std::make_shared<const api::Properties>(lob_disabled));
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    // Partial meta without enable=true on LOB -> rejected!
    api::Properties lob_partial = MakeBaseProps();
    lob_partial[PROPERTY_WRITER_ENC_META] = std::string("partial-only");
    cfg.lob_columns[101].properties = std::make_shared<const api::Properties>(lob_partial);
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    // main_enc=false with LOB enable=true -> rejected!
    cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    api::Properties lob_on = MakeBaseProps();
    ApplyEncryption(lob_on, MakeKey(16, 21), "lob-on");
    cfg.lob_columns[101].properties = std::make_shared<const api::Properties>(lob_on);
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());
  }
}

TEST_F(SegmentLobEncryptionTest, TypedInheritanceEmbeddedNulAndMultiFormatSegmentRoundtrip) {
  std::string embedded_nul_meta = "seg";
  embedded_nul_meta.push_back('\0');
  embedded_nul_meta += "meta";

  const std::string key = MakeKey(32, 0x33);

  for (const auto& [fmt, backend, meta] : std::vector<std::tuple<std::string, std::string, std::string>>{
           {LOON_FORMAT_VORTEX, "", embedded_nul_meta},
           {LOON_FORMAT_PARQUET, "cpp", "pq-cpp-meta"},
           {LOON_FORMAT_PARQUET, "rust", "pq-rust-meta"},
       }) {
    SCOPED_TRACE(fmt + "_" + backend);
    const std::string seg_name = "roundtrip_" + fmt + "_" + backend;
    api::Properties w_props = MakeBaseProps(fmt, backend);
    ApplyEncryption(w_props, key, meta);

    SegmentWriterConfig w_cfg;
    w_cfg.segment_path = root_ + "/" + seg_name;
    w_cfg.properties = std::make_shared<const api::Properties>(w_props);
    // LOB properties left nullptr -> must inherit bool enable=true + full-length std::string key/meta/alg!
    w_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, seg_name, nullptr);
    w_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, seg_name, nullptr);

    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema_, w_cfg));
    ASSERT_AND_ASSIGN(auto batch, MakeTextBinaryBatch(0, 16, seg_name));
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_STATUS_OK(writer->Flush());
    ASSERT_AND_ASSIGN(auto out, writer->Close());
    ASSERT_FALSE(out.lob_files.empty());
    ASSERT_AND_ASSIGN(auto ver, CommitSegment(w_cfg.segment_path, out, w_cfg.properties));

    // Verify every physical LOB .vx file (both TEXT and BINARY) is encrypted:
    // opening without key_retriever fails, while opening with the right key succeeds.
    {
      ASSERT_GE(out.lob_files.size(), 2u);
      auto plain_read_props = std::make_shared<const api::Properties>(MakeBaseProps(fmt, backend));
      for (const auto& lob_file : out.lob_files) {
        const bool is_text = lob_file.field_id == 101;
        const std::string field_name = is_text ? "text_data" : "binary_data";
        auto lob_schema = arrow::schema({arrow::field(field_name, is_text ? arrow::utf8() : arrow::binary(), false)});
        auto unauth_vx = std::make_shared<vortex::VortexFormatReader>(fs_, lob_schema, lob_file.path, plain_read_props,
                                                                      std::vector<std::string>{field_name});
        EXPECT_FALSE(unauth_vx->open().ok()) << "LOB .vx file should not open without key_retriever: " << lob_file.path;

        auto auth_vx = std::make_shared<vortex::VortexFormatReader>(fs_, lob_schema, lob_file.path, plain_read_props,
                                                                    std::vector<std::string>{field_name}, 0, 0,
                                                                    [key](const std::string&) { return key; });
        ASSERT_STATUS_OK(auth_vx->open());
      }

      // Opening segment without key_retriever must fail.
      ASSERT_AND_ASSIGN(auto txn, api::transaction::Transaction::Open(fs_, w_cfg.segment_path, ver));
      ASSERT_AND_ASSIGN(auto manifest, txn->GetManifest());
      SegmentReaderConfig unauth_seg_cfg;
      unauth_seg_cfg.properties = plain_read_props;
      unauth_seg_cfg.lob_columns = w_cfg.lob_columns;
      EXPECT_FALSE(SegmentReader::Open(fs_, manifest, schema_, {}, unauth_seg_cfg).ok());
    }

    // Read with SegmentReaderConfig::key_retriever across ReadNext, GetStream, Take, GetChunkReader.
    ASSERT_AND_ASSIGN(auto txn, api::transaction::Transaction::Open(fs_, w_cfg.segment_path, ver));
    ASSERT_AND_ASSIGN(auto manifest, txn->GetManifest());
    SegmentReaderConfig r_cfg;
    r_cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(fmt, backend));
    r_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, seg_name, r_cfg.properties);
    r_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, seg_name, r_cfg.properties);
    r_cfg.key_retriever = [key, meta](const std::string& m) {
      EXPECT_EQ(m, meta);
      return key;
    };

    ASSERT_AND_ASSIGN(auto reader, SegmentReader::Open(fs_, manifest, schema_, {}, r_cfg));
    std::shared_ptr<arrow::RecordBatch> rb;
    ASSERT_STATUS_OK(reader->ReadNext(&rb));
    ASSERT_NE(rb, nullptr);
    ASSERT_STATUS_OK(rb->ValidateFull());
    EXPECT_EQ(rb->column(1)->type_id(), arrow::Type::STRING);
    EXPECT_EQ(rb->column(2)->type_id(), arrow::Type::BINARY);
    EXPECT_TRUE(rb->Equals(*batch));
    EXPECT_EQ(reader->GetTotalRows(), batch->num_rows());

    // GetStream (with real predicate for Vortex single-CG).
    const std::string pred = (fmt == LOON_FORMAT_VORTEX) ? "id >= 10" : "";
    ASSERT_AND_ASSIGN(auto stream, reader->GetStream(pred));
    int64_t stream_rows = 0;
    while (true) {
      std::shared_ptr<arrow::RecordBatch> sb;
      ASSERT_STATUS_OK(stream->ReadNext(&sb));
      if (!sb)
        break;
      ASSERT_STATUS_OK(sb->ValidateFull());
      stream_rows += sb->num_rows();
    }
    EXPECT_EQ(stream_rows, (fmt == LOON_FORMAT_VORTEX) ? 6 : batch->num_rows());

    // Take(parallelism=2)
    ASSERT_AND_ASSIGN(auto taken_tbl, reader->Take({0, 5, 15}, 2));
    ASSERT_EQ(taken_tbl->num_rows(), 3);
    ASSERT_STATUS_OK(taken_tbl->ValidateFull());

    // GetChunkReader returns raw binary LOB references.
    ASSERT_AND_ASSIGN(auto cr, reader->GetChunkReader(0));
    ASSERT_AND_ASSIGN(auto raw_chunk, cr->get_chunk(0));
    EXPECT_EQ(raw_chunk->num_rows(), batch->num_rows());
    EXPECT_EQ(raw_chunk->column(1)->type_id(), arrow::Type::BINARY);
  }
}

TEST_F(SegmentLobEncryptionTest, CompactionRewriteKeyRotationUtf8BoundaryAndPoisonStatus) {
  const std::string k1 = MakeKey(16, 0x01);
  const std::string k2 = MakeKey(24, 0x02);
  const std::string k3 = MakeKey(32, 0x03);
  const std::string shared_lob_dir = "compaction_shared";

  // Helper to write a batch of raw LOB references under plaintext, K1, or K2 in the shared lob_base_path.
  auto write_old_refs = [&](int64_t field_id, lob_column::LobDataType dtype, const std::vector<std::string>& vals,
                            const std::string& raw_key,
                            const std::string& meta) -> arrow::Result<std::vector<std::vector<uint8_t>>> {
    api::Properties p = MakeBaseProps(LOON_FORMAT_VORTEX);
    if (!raw_key.empty()) {
      ApplyEncryption(p, raw_key, meta);
    }
    auto cfg = MakeLobConfig(field_id, dtype, shared_lob_dir, std::make_shared<const api::Properties>(p));
    ARROW_ASSIGN_OR_RAISE(auto w, lob_column::CreateLobColumnWriter(fs_, cfg));
    ARROW_ASSIGN_OR_RAISE(auto refs, w->WriteBatch(vals));
    ARROW_RETURN_NOT_OK(w->Close().status());
    return refs;
  };

  const std::vector<std::string> text_vals_plain{std::string(50, 'P'), "plain_inline"};
  const std::vector<std::string> text_vals_k1{std::string(50, 'Q'), "k1_inline"};
  const std::vector<std::string> text_vals_k2{std::string(50, 'R'), "k2_inline"};

  ASSERT_AND_ASSIGN(auto t_plain, write_old_refs(101, lob_column::LobDataType::kText, text_vals_plain, "", ""));
  ASSERT_AND_ASSIGN(auto t_k1, write_old_refs(101, lob_column::LobDataType::kText, text_vals_k1, k1, "k1"));
  ASSERT_AND_ASSIGN(auto t_k2, write_old_refs(101, lob_column::LobDataType::kText, text_vals_k2, k2, "k2"));

  std::string bin_payload(50, static_cast<char>(0xfe));
  bin_payload[0] = '\0';
  bin_payload[10] = static_cast<char>(0xff);
  ASSERT_AND_ASSIGN(
      auto b_k1,
      write_old_refs(102, lob_column::LobDataType::kBinary,
                     {bin_payload, bin_payload, bin_payload, bin_payload, bin_payload, bin_payload}, k1, "k1"));

  // Build compaction writer: column 101 (TEXT) & 102 (BINARY) both in rewrite_mode, writing new output with K3.
  api::Properties k3_props = MakeBaseProps(LOON_FORMAT_VORTEX);
  ApplyEncryption(k3_props, k3, "k3");

  SegmentWriterConfig comp_cfg;
  comp_cfg.segment_path = root_ + "/compacted_k3";
  comp_cfg.properties = std::make_shared<const api::Properties>(k3_props);
  comp_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, shared_lob_dir, nullptr);
  comp_cfg.lob_columns[101].rewrite_mode = true;
  comp_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, shared_lob_dir, nullptr);
  comp_cfg.lob_columns[102].rewrite_mode = true;
  comp_cfg.key_retriever = [&](const std::string& m) -> std::string {
    if (m == "k1")
      return k1;
    if (m == "k2")
      return k2;
    return "";
  };

  ASSERT_AND_ASSIGN(auto comp_writer, SegmentWriter::Create(fs_, schema_, comp_cfg));
  auto input_schema = comp_writer->GetInputSchema();
  ASSERT_EQ(input_schema->field(1)->type()->id(), arrow::Type::BINARY);
  ASSERT_EQ(input_schema->field(2)->type()->id(), arrow::Type::BINARY);

  arrow::Int64Builder id_b;
  arrow::BinaryBuilder t_ref_b;
  arrow::BinaryBuilder b_ref_b;
  std::vector<std::vector<uint8_t>> all_t_refs;
  all_t_refs.insert(all_t_refs.end(), t_plain.begin(), t_plain.end());
  all_t_refs.insert(all_t_refs.end(), t_k1.begin(), t_k1.end());
  all_t_refs.insert(all_t_refs.end(), t_k2.begin(), t_k2.end());
  for (int64_t i = 0; i < 6; ++i) {
    ASSERT_STATUS_OK(id_b.Append(i));
    ASSERT_STATUS_OK(t_ref_b.Append(all_t_refs[i].data(), static_cast<int32_t>(all_t_refs[i].size())));
    ASSERT_STATUS_OK(b_ref_b.Append(b_k1[i].data(), static_cast<int32_t>(b_k1[i].size())));
  }
  ASSERT_AND_ASSIGN(auto ids, id_b.Finish());
  ASSERT_AND_ASSIGN(auto t_refs, t_ref_b.Finish());
  ASSERT_AND_ASSIGN(auto b_refs, b_ref_b.Finish());
  auto comp_batch = arrow::RecordBatch::Make(input_schema, 6, {ids, t_refs, b_refs});

  ASSERT_STATUS_OK(comp_writer->Write(comp_batch));
  ASSERT_AND_ASSIGN(auto comp_out, comp_writer->Close());
  ASSERT_AND_ASSIGN(auto ver, CommitSegment(comp_cfg.segment_path, comp_out, comp_cfg.properties));

  // New compacted segment must be readable using ONLY K3!
  ASSERT_AND_ASSIGN(auto txn, api::transaction::Transaction::Open(fs_, comp_cfg.segment_path, ver));
  ASSERT_AND_ASSIGN(auto manifest, txn->GetManifest());
  SegmentReaderConfig k3_read_cfg;
  k3_read_cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
  k3_read_cfg.lob_columns[101] =
      MakeLobConfig(101, lob_column::LobDataType::kText, shared_lob_dir, k3_read_cfg.properties);
  k3_read_cfg.lob_columns[102] =
      MakeLobConfig(102, lob_column::LobDataType::kBinary, shared_lob_dir, k3_read_cfg.properties);
  k3_read_cfg.key_retriever = [k3](const std::string& m) {
    EXPECT_EQ(m, "k3");
    return m == "k3" ? k3 : "";
  };
  ASSERT_AND_ASSIGN(auto k3_reader, SegmentReader::Open(fs_, manifest, schema_, {}, k3_read_cfg));
  std::shared_ptr<arrow::RecordBatch> out_batch;
  ASSERT_STATUS_OK(k3_reader->ReadNext(&out_batch));
  ASSERT_NE(out_batch, nullptr);
  ASSERT_STATUS_OK(out_batch->ValidateFull());
  auto out_str = std::static_pointer_cast<arrow::StringArray>(out_batch->column(1));
  EXPECT_EQ(out_str->GetString(0), text_vals_plain[0]);
  EXPECT_EQ(out_str->GetString(2), text_vals_k1[0]);
  EXPECT_EQ(out_str->GetString(4), text_vals_k2[0]);

  // Pre-mutation invalid UTF-8 in normal STRING mode is rejected WITHOUT poisoning subsequent valid writes.
  {
    SegmentWriterConfig norm_cfg;
    norm_cfg.segment_path = root_ + "/norm_utf8_check";
    norm_cfg.properties = std::make_shared<const api::Properties>(k3_props);
    norm_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "norm_utf8_check", nullptr);
    norm_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "norm_utf8_check", nullptr);
    ASSERT_AND_ASSIGN(auto nw, SegmentWriter::Create(fs_, schema_, norm_cfg));

    arrow::Int64Builder bad_id;
    arrow::StringBuilder bad_str;
    arrow::BinaryBuilder ok_bin;
    ASSERT_STATUS_OK(bad_id.Append(1));
    std::string invalid_utf8("\xff\xfe\xfd", 3);
    ASSERT_STATUS_OK(bad_str.Append(invalid_utf8));
    ASSERT_STATUS_OK(ok_bin.Append(invalid_utf8));
    ASSERT_AND_ASSIGN(auto bid, bad_id.Finish());
    ASSERT_AND_ASSIGN(auto bstr, bad_str.Finish());
    ASSERT_AND_ASSIGN(auto obin, ok_bin.Finish());
    auto bad_batch = arrow::RecordBatch::Make(schema_, 1, {bid, bstr, obin});
    ASSERT_FALSE(nw->Write(bad_batch).ok());
    EXPECT_FALSE(nw->IsClosed());
    EXPECT_EQ(nw->WrittenRows(), 0);

    ASSERT_AND_ASSIGN(auto good_batch, MakeTextBinaryBatch(0, 4, "after_bad_utf8"));
    ASSERT_STATUS_OK(nw->Write(good_batch));
    ASSERT_AND_ASSIGN(auto recovered, nw->Close());
    EXPECT_EQ(recovered.rows_written, good_batch->num_rows());
    EXPECT_TRUE(nw->IsClosed());
  }

  // Post-decode invalid UTF-8 in rewrite_mode kText column MUST latch poison_status_ and block Close().
  {
    SegmentWriterConfig bad_rw_cfg = comp_cfg;
    bad_rw_cfg.segment_path = root_ + "/compacted_bad_utf8_poison";
    ASSERT_AND_ASSIGN(auto rw, SegmentWriter::Create(fs_, schema_, bad_rw_cfg));

    arrow::Int64Builder bid_b;
    arrow::BinaryBuilder bad_inline_ref_b;
    arrow::BinaryBuilder ok_bin_ref_b;
    ASSERT_STATUS_OK(bid_b.Append(0));
    const uint8_t bad_inline_utf8[] = {0x00, 0xff, 0xfe, 0xfd};
    ASSERT_STATUS_OK(bad_inline_ref_b.Append(bad_inline_utf8, sizeof(bad_inline_utf8)));
    ASSERT_STATUS_OK(ok_bin_ref_b.Append(b_k1[0].data(), static_cast<int32_t>(b_k1[0].size())));
    auto bad_rw_batch = arrow::RecordBatch::Make(
        rw->GetInputSchema(), 1,
        {bid_b.Finish().ValueOrDie(), bad_inline_ref_b.Finish().ValueOrDie(), ok_bin_ref_b.Finish().ValueOrDie()});
    const auto failure = rw->Write(bad_rw_batch);
    ASSERT_FALSE(failure.ok());
    EXPECT_FALSE(rw->IsClosed());
    EXPECT_EQ(rw->Write(comp_batch), failure);
    EXPECT_EQ(rw->Flush(), failure);
    EXPECT_EQ(rw->Close().status(), failure);
    ASSERT_STATUS_OK(rw->Abort());
    EXPECT_TRUE(rw->IsClosed());
  }

  // Post-mutation failure (col 101 rewrite succeeds, col 102 KMS fails) MUST latch poison_status_ and block Close().
  {
    SegmentWriterConfig fail_cfg = comp_cfg;
    fail_cfg.segment_path = root_ + "/compacted_poison";
    fail_cfg.lob_columns[101].key_retriever = [k1, k2](const std::string& m) { return m == "k1" ? k1 : k2; };
    fail_cfg.lob_columns[102].key_retriever = [](const std::string&) -> std::string { return ""; };  // fails col 102!
    ASSERT_AND_ASSIGN(auto pw, SegmentWriter::Create(fs_, schema_, fail_cfg));
    EXPECT_FALSE(pw->Write(comp_batch).ok());
    EXPECT_FALSE(pw->Flush().ok());
    EXPECT_FALSE(pw->Close().ok());
    ASSERT_STATUS_OK(pw->Abort());
  }
}

#ifdef BUILD_WITH_FIU
TEST_F(SegmentLobEncryptionTest, FlushAndCloseFailuresPersistAfterFaultClears) {
  auto props = MakeBaseProps();
  ApplyEncryption(props, MakeKey(16, 0x31), "recovery");
  ASSERT_AND_ASSIGN(auto batch, MakeTextBinaryBatch(0, 4));
  for (bool fail_close : {false, true}) {
    const char* fault_key = fail_close ? FIUKEY_WRITER_CLOSE_FAIL : FIUKEY_WRITER_FLUSH_FAIL;
    SCOPED_TRACE(fault_key);
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/" + fault_key;
    cfg.properties = std::make_shared<const api::Properties>(props);
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, fault_key);
    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema_, cfg));
    ASSERT_STATUS_OK(writer->Write(batch));

    arrow::Status failure;
    {
      ScopedFiuFault fault(fault_key);
      ASSERT_EQ(fault.enable_result(), 0);
      failure = fail_close ? writer->Close().status() : writer->Flush();
    }
    ASSERT_NE(failure.ToString().find(fault_key), std::string::npos) << failure;
    EXPECT_FALSE(writer->IsClosed());
    EXPECT_EQ(writer->Write(batch), failure);
    EXPECT_EQ(writer->Flush(), failure);
    EXPECT_EQ(writer->Close().status(), failure);
    ASSERT_STATUS_OK(writer->Abort());
    EXPECT_TRUE(writer->IsClosed());
  }
}
#endif

TEST_F(SegmentLobEncryptionTest, StreamErrorLatchAndCppParquetExceptionSafety) {
  const std::string key = MakeKey(16, 0x42);

  // 1. C++ Parquet KeyRetriever throwing std::runtime_error converts to sanitized Status (no leak, no deadlock).
  {
    api::Properties pq_props = MakeBaseProps(LOON_FORMAT_PARQUET, "cpp");
    ApplyEncryption(pq_props, key, "pq-exc");
    SegmentWriterConfig w_cfg;
    w_cfg.segment_path = root_ + "/seg_pq_exc";
    w_cfg.properties = std::make_shared<const api::Properties>(pq_props);
    w_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_pq_exc", nullptr);
    w_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_pq_exc", nullptr);
    ASSERT_AND_ASSIGN(auto w, SegmentWriter::Create(fs_, schema_, w_cfg));
    ASSERT_AND_ASSIGN(auto b, MakeTextBinaryBatch(0, 8, "exc"));
    ASSERT_STATUS_OK(w->Write(b));
    ASSERT_AND_ASSIGN(auto out, w->Close());
    ASSERT_AND_ASSIGN(auto ver, CommitSegment(w_cfg.segment_path, out, w_cfg.properties));

    ASSERT_AND_ASSIGN(auto txn, api::transaction::Transaction::Open(fs_, w_cfg.segment_path, ver));
    ASSERT_AND_ASSIGN(auto manifest, txn->GetManifest());
    SegmentReaderConfig r_cfg;
    r_cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_PARQUET, "cpp"));
    r_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_pq_exc", r_cfg.properties);
    r_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_pq_exc", r_cfg.properties);
    r_cfg.key_retriever = [](const std::string&) -> std::string { throw std::runtime_error("user kms boom"); };

    auto open_res = SegmentReader::Open(fs_, manifest, schema_, {}, r_cfg);
    arrow::Status err = open_res.status();
    if (open_res.ok()) {
      std::shared_ptr<arrow::RecordBatch> rb;
      err = (*open_res)->ReadNext(&rb);
    }
    EXPECT_FALSE(err.ok());
    EXPECT_EQ(err.ToString().find("user kms boom"), std::string::npos) << err;

    // C++ Parquet reopens files for chunk reads. Fail only that lookup, so a
    // retry that advances the reader or calls the key retriever again is visible.
    std::atomic<bool> fail_next{false};
    std::atomic<int> calls{0};
    r_cfg.key_retriever = [&](const std::string&) {
      ++calls;
      if (fail_next.exchange(false)) {
        throw ::parquet::ParquetException("sensitive callback detail");
      }
      return key;
    };
    ASSERT_AND_ASSIGN(auto reader, SegmentReader::Open(fs_, manifest, schema_, {"id"}, r_cfg));
    auto check_latch = [&](auto& source) {
      std::shared_ptr<arrow::RecordBatch> rb;
      fail_next = true;
      auto failure = source->ReadNext(&rb);
      ASSERT_FALSE(failure.ok());
      ASSERT_FALSE(fail_next.load());
      EXPECT_EQ(failure.ToString().find("sensitive callback detail"), std::string::npos);
      EXPECT_EQ(rb, nullptr);
      const int lookups = calls.load();
      EXPECT_EQ(source->ReadNext(&rb), failure);
      EXPECT_EQ(calls.load(), lookups);
      EXPECT_EQ(rb, nullptr);
      EXPECT_EQ(reader->GetTotalRows(), 0);
    };
    check_latch(reader);
    ASSERT_AND_ASSIGN(auto stream, reader->GetStream(""));
    check_latch(stream);
  }

  // 2. LOB decryption errors also latch for both sequential and filtered reads.
  {
    api::Properties vx_props = MakeBaseProps(LOON_FORMAT_VORTEX);
    ApplyEncryption(vx_props, key, "latch-k");
    SegmentWriterConfig w_cfg;
    w_cfg.segment_path = root_ + "/seg_stream_latch";
    w_cfg.properties = std::make_shared<const api::Properties>(vx_props);
    w_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_stream_latch", nullptr);
    w_cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_stream_latch", nullptr);
    ASSERT_AND_ASSIGN(auto w, SegmentWriter::Create(fs_, schema_, w_cfg));
    ASSERT_AND_ASSIGN(auto b1, MakeTextBinaryBatch(0, 8, "b1"));
    ASSERT_STATUS_OK(w->Write(b1));
    ASSERT_AND_ASSIGN(auto out, w->Close());
    ASSERT_AND_ASSIGN(auto ver, CommitSegment(w_cfg.segment_path, out, w_cfg.properties));

    ASSERT_AND_ASSIGN(auto txn, api::transaction::Transaction::Open(fs_, w_cfg.segment_path, ver));
    ASSERT_AND_ASSIGN(auto manifest, txn->GetManifest());

    {
      SegmentReaderConfig r_cfg;
      r_cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
      r_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_stream_latch", r_cfg.properties);
      r_cfg.lob_columns[101].key_retriever = [](const std::string&) { return std::string(16, 'X'); };  // wrong LOB key
      r_cfg.lob_columns[102] =
          MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_stream_latch", r_cfg.properties);
      r_cfg.key_retriever = [key](const std::string&) { return key; };  // main table succeeds

      ASSERT_AND_ASSIGN(auto reader, SegmentReader::Open(fs_, manifest, schema_, {}, r_cfg));
      std::shared_ptr<arrow::RecordBatch> rb;
      auto st1 = reader->ReadNext(&rb);
      ASSERT_FALSE(st1.ok());
      EXPECT_EQ(reader->GetTotalRows(), 0);
      auto st2 = reader->ReadNext(&rb);
      ASSERT_FALSE(st2.ok());
      EXPECT_EQ(st2.message(), st1.message());
      EXPECT_EQ(reader->GetTotalRows(), 0);

      // Filtered stream with real predicate also latches LOB error cleanly.
      ASSERT_AND_ASSIGN(auto fstream, reader->GetStream("id >= 0"));
      auto fst1 = fstream->ReadNext(&rb);
      ASSERT_FALSE(fst1.ok());
      auto fst2 = fstream->ReadNext(&rb);
      ASSERT_FALSE(fst2.ok());
      EXPECT_EQ(fst2.message(), fst1.message());
    }
  }
}

TEST_F(SegmentLobEncryptionTest, RegexFailurePoisonsWriterAndNumericOverflowColumnNameIsAllowed) {
  // 1. Encrypted schema_based SegmentWriter::Create returns Status::Invalid on malformed regex.
  {
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    ApplyEncryption(props, MakeKey(16, 0x31), "regex-meta");
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "["), std::nullopt);
    auto shared_props = std::make_shared<const api::Properties>(props);

    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_bad_regex_enc";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_bad_regex_enc", shared_props);
    cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_bad_regex_enc", shared_props);

    auto res = SegmentWriter::Create(fs_, schema_, cfg);
    ASSERT_FALSE(res.ok());
    EXPECT_TRUE(res.status().IsInvalid()) << res.status();
  }

  // 2. Plaintext schema_based writer throwing std::regex_error mid-Write latches poison_status_
  //    so Close() cannot succeed with orphaned LOB files.
  {
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "["), std::nullopt);
    auto shared_props = std::make_shared<const api::Properties>(props);

    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_bad_regex_plain";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_bad_regex_plain", shared_props);
    cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_bad_regex_plain", shared_props);

    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema_, cfg));
    ASSERT_AND_ASSIGN(auto batch, MakeTextBinaryBatch(0, 4, "regex"));
    auto write_st = writer->Write(batch);
    ASSERT_FALSE(write_st.ok());
    auto close_res = writer->Close();
    ASSERT_FALSE(close_res.ok());
    EXPECT_EQ(close_res.status().message(), write_st.message());
    ASSERT_STATUS_OK(writer->Abort());
  }

  // 3. A non-metadata column whose numeric name overflows int64_t is ignored as non-ID,
  //    whereas an explicit PARQUET:field_id overflow is still rejected.
  {
    auto overflow_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("99999999999999999999", arrow::int64(), false),
        arrow::field("text_col", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    auto shared_props = std::make_shared<const api::Properties>(props);
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_overflow_col_name";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_overflow_col_name", shared_props);

    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, overflow_schema, cfg));
    arrow::Int64Builder id_b;
    arrow::Int64Builder big_b;
    arrow::StringBuilder txt_b;
    ASSERT_STATUS_OK(id_b.Append(1));
    ASSERT_STATUS_OK(big_b.Append(42));
    ASSERT_STATUS_OK(txt_b.Append("hello"));
    std::shared_ptr<arrow::Array> id_a, big_a, txt_a;
    ASSERT_STATUS_OK(id_b.Finish(&id_a));
    ASSERT_STATUS_OK(big_b.Finish(&big_a));
    ASSERT_STATUS_OK(txt_b.Finish(&txt_a));
    auto batch = arrow::RecordBatch::Make(overflow_schema, 1, {id_a, big_a, txt_a});
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_AND_ASSIGN(auto out, writer->Close());
    EXPECT_EQ(out.rows_written, 1);

    SegmentReaderConfig r_cfg;
    r_cfg.properties = shared_props;
    r_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_overflow_col_name", shared_props);
    ASSERT_AND_ASSIGN(auto reader, SegmentReader::Create(fs_, out.column_groups, overflow_schema, {}, r_cfg));
    std::shared_ptr<arrow::RecordBatch> rb;
    ASSERT_STATUS_OK(reader->ReadNext(&rb));
    ASSERT_NE(rb, nullptr);
    EXPECT_EQ(rb->num_rows(), 1);

    auto explicit_overflow_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("bad", arrow::int64(), false,
                     arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"99999999999999999999"})),
    });
    SegmentWriterConfig bad_cfg;
    bad_cfg.segment_path = root_ + "/seg_explicit_overflow";
    bad_cfg.properties = shared_props;
    auto bad_res = SegmentWriter::Create(fs_, explicit_overflow_schema, bad_cfg);
    ASSERT_FALSE(bad_res.ok());
    EXPECT_TRUE(bad_res.status().IsInvalid()) << bad_res.status();
  }

  // 4. Non-nullable LOB column containing nulls is rejected before mutating LOB writers.
  {
    auto non_null_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("content", arrow::utf8(), /*nullable=*/false,
                     arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    auto shared_props = std::make_shared<const api::Properties>(props);
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_nonnull_lob_null";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_nonnull_lob_null", shared_props);
    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, non_null_schema, cfg));

    arrow::Int64Builder id_b;
    arrow::StringBuilder txt_b;
    ASSERT_STATUS_OK(id_b.Append(1));
    ASSERT_STATUS_OK(txt_b.AppendNull());
    std::shared_ptr<arrow::Array> id_a, txt_a;
    ASSERT_STATUS_OK(id_b.Finish(&id_a));
    ASSERT_STATUS_OK(txt_b.Finish(&txt_a));
    auto bad_batch = arrow::RecordBatch::Make(non_null_schema, 1, {id_a, txt_a});
    auto st = writer->Write(bad_batch);
    ASSERT_FALSE(st.ok());
    EXPECT_TRUE(st.IsInvalid()) << st;
    ASSERT_STATUS_OK(writer->Abort());
  }

  // 5. Direct api::Reader PackedRecordBatchReader latches KMS reopen failure across single- and multi-CG reads.
  {
    const std::string key = MakeKey(16, 0x77);
    auto multi_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("val", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    auto props = MakeBaseProps(LOON_FORMAT_PARQUET, "cpp");
    ApplyEncryption(props, key, "packed-latch");
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "id,val"), std::nullopt);
    auto shared_props = std::make_shared<const api::Properties>(props);
    ASSERT_AND_ASSIGN(auto policy, api::ColumnGroupPolicy::create_column_group_policy(shared_props, multi_schema));
    auto w = api::Writer::create(root_ + "/packed_multi_cg", multi_schema, std::move(policy), shared_props);
    arrow::Int64Builder id_b, val_b;
    for (int64_t i = 0; i < 4; ++i) {
      ASSERT_STATUS_OK(id_b.Append(i));
      ASSERT_STATUS_OK(val_b.Append(i * 10));
    }
    auto batch = arrow::RecordBatch::Make(multi_schema, 4, {id_b.Finish().ValueOrDie(), val_b.Finish().ValueOrDie()});
    ASSERT_STATUS_OK(w->write(batch));
    ASSERT_AND_ASSIGN(auto cgs, w->close());
    ASSERT_EQ(cgs->size(), 2u);

    auto read_props = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_PARQUET, "cpp"));
    // Fail the first chunk reopen for one group and the second for two
    // groups, after CG0 already queued data. All later lookups would succeed.
    for (auto columns : {std::vector<std::string>{"id"}, std::vector<std::string>{"id", "val"}}) {
      std::atomic<int> calls{0};
      std::atomic<int> fail_at{-1};
      auto r = api::Reader::create(cgs, multi_schema, std::make_shared<std::vector<std::string>>(columns), read_props);
      r->set_keyretriever([&](const std::string&) { return ++calls == fail_at.load() ? std::string{} : key; });
      ASSERT_AND_ASSIGN(auto stream, r->get_record_batch_reader());
      fail_at = calls.load() + static_cast<int>(columns.size());
      std::shared_ptr<arrow::RecordBatch> rb;
      auto failure = stream->ReadNext(&rb);
      ASSERT_FALSE(failure.ok());
      ASSERT_EQ(calls.load(), fail_at.load());
      EXPECT_EQ(rb, nullptr);
      EXPECT_EQ(stream->ReadNext(&rb), failure);
      EXPECT_EQ(calls.load(), fail_at.load());
      EXPECT_EQ(rb, nullptr);
    }
  }
}

}  // namespace
}  // namespace milvus_storage::segment
