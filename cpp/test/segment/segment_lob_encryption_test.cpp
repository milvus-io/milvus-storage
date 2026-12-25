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

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/c/bridge.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <arrow/util/key_value_metadata.h>
#include <folly/executors/CPUThreadPoolExecutor.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/lob_column/lob_column_manager.h"
#include "milvus-storage/lob_column/lob_column_reader.h"
#include "milvus-storage/lob_column/lob_column_writer.h"
#include "milvus-storage/segment/segment_reader.h"
#include "milvus-storage/segment/segment_writer.h"
#include "milvus-storage/transaction/transaction.h"
#include "test_env.h"

namespace milvus_storage::segment {
namespace {

std::string MakeBinaryKey(size_t len, uint8_t seed) {
  std::string key(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    key[i] = static_cast<char>((seed + i * 31) & 0xff);
  }
  key[0] = '\0';
  key[len / 2] = '\0';
  key[len - 1] = '\0';
  return key;
}

std::string ReadWholeFile(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  EXPECT_TRUE(ifs.is_open()) << path;
  return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

void AssertFFISuccess(LoonFFIResult result) {
  const bool ok = loon_ffi_is_success(&result);
  const std::string msg = result.message ? result.message : "";
  loon_ffi_free_result(&result);
  ASSERT_TRUE(ok) << msg;
}

class SegmentLobEncryptionTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_AND_ASSIGN(dir_, arrow::internal::TemporaryDir::Make("seg-lob-cmek-"));
    root_ = dir_->path().ToString();
    fs_ = std::make_shared<arrow::fs::LocalFileSystem>();

    schema_ = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("content", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
        arrow::field("payload", arrow::binary(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"102"})),
    });
  }

  api::Properties MakeBaseProps() {
    api::Properties props;
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root_.c_str()), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
    return props;
  }

  api::Properties MakeEncryptedProps(const std::string& raw_key,
                                     const std::string& meta,
                                     const std::string& alg = ENCRYPTION_ALGORITHM_AES_GCM_V1) {
    auto props = MakeBaseProps();
    props[PROPERTY_WRITER_ENC_ENABLE] = true;
    props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
    props[PROPERTY_WRITER_ENC_META] = meta;
    props[PROPERTY_WRITER_ENC_ALGORITHM] = alg;
    return props;
  }

  std::shared_ptr<arrow::RecordBatch> MakeBatch(const std::vector<int64_t>& ids,
                                                const std::vector<std::optional<std::string>>& texts,
                                                const std::vector<std::optional<std::string>>& binaries) {
    arrow::Int64Builder id_b;
    arrow::StringBuilder text_b;
    arrow::BinaryBuilder bin_b;
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_TRUE(id_b.Append(ids[i]).ok());
      if (texts[i].has_value()) {
        EXPECT_TRUE(text_b.Append(*texts[i]).ok());
      } else {
        EXPECT_TRUE(text_b.AppendNull().ok());
      }
      if (binaries[i].has_value()) {
        EXPECT_TRUE(bin_b.Append(*binaries[i]).ok());
      } else {
        EXPECT_TRUE(bin_b.AppendNull().ok());
      }
    }
    return arrow::RecordBatch::Make(
        schema_, static_cast<int64_t>(ids.size()),
        {id_b.Finish().ValueOrDie(), text_b.Finish().ValueOrDie(), bin_b.Finish().ValueOrDie()});
  }

  int64_t CommitSegment(const std::string& segment_path, const SegmentWriteOutput& output) {
    auto txn_res = api::transaction::Transaction::Open(fs_, segment_path);
    EXPECT_TRUE(txn_res.ok()) << txn_res.status().ToString();
    auto txn = std::move(txn_res).ValueOrDie();
    txn->AppendFiles(*output.column_groups);
    for (const auto& lob : output.lob_files) {
      txn->AddLobFile(lob);
    }
    auto ver_res = txn->Commit();
    EXPECT_TRUE(ver_res.ok()) << ver_res.status().ToString();
    return ver_res.ValueOrDie();
  }

  std::shared_ptr<api::Manifest> LoadManifest(const std::string& segment_path, int64_t version) {
    auto txn_res =
        api::transaction::Transaction::Open(fs_, segment_path, version, -1, api::transaction::FailResolver, 1);
    EXPECT_TRUE(txn_res.ok()) << txn_res.status().ToString();
    auto manifest_res = txn_res.ValueOrDie()->GetManifest();
    EXPECT_TRUE(manifest_res.ok()) << manifest_res.status().ToString();
    return manifest_res.ValueOrDie();
  }

  std::unique_ptr<arrow::internal::TemporaryDir> dir_;
  std::string root_;
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
};

TEST_F(SegmentLobEncryptionTest, LobColumnEncryptionRoundtripSyncAndAsync) {
  for (const auto data_type : {lob_column::LobDataType::kText, lob_column::LobDataType::kBinary}) {
    for (const char* alg : {ENCRYPTION_ALGORITHM_AES_GCM_V1, ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1}) {
      for (const size_t key_len : {16, 24, 32}) {
        SCOPED_TRACE(std::string(alg) + "_" + std::to_string(key_len));
        const auto raw_key = MakeBinaryKey(key_len, static_cast<uint8_t>(0x11 + key_len));
        const std::string meta = std::string("lob\0meta", 8);

        lob_column::LobColumnConfig cfg;
        cfg.data_type = data_type;
        cfg.field_id = data_type == lob_column::LobDataType::kText ? 101 : 102;
        cfg.lob_base_path =
            root_ + "/lob_" + std::string(alg) + "_" + std::to_string(key_len) + "_" + std::to_string(cfg.field_id);
        cfg.inline_threshold = 16;
        cfg.flush_threshold_bytes = 64;
        cfg.max_lob_file_bytes = 128;
        cfg.properties = std::make_shared<const api::Properties>(MakeEncryptedProps(raw_key, meta, alg));

        ASSERT_AND_ASSIGN(auto manager, lob_column::LobColumnManager::Create(fs_, cfg));
        ASSERT_AND_ASSIGN(auto writer, manager->CreateWriter());

        const std::string sentinel = "SECRET_LOB_PAYLOAD_NEVER_PLAINTEXT_";
        std::vector<std::string> values = {
            "tiny",
            sentinel + std::string(80, 'A'),
            data_type == lob_column::LobDataType::kBinary
                ? (sentinel + std::string("\0\x01\xfe\xff", 4) + std::string(90, 'B'))
                : (sentinel + std::string(90, 'B')),
            "short",
            sentinel + std::string(100, 'C'),
        };

        std::vector<std::vector<uint8_t>> encoded_refs;
        encoded_refs.reserve(values.size());
        for (const auto& v : values) {
          ASSERT_AND_ASSIGN(auto ref, writer->WriteData(reinterpret_cast<const uint8_t*>(v.data()), v.size()));
          encoded_refs.push_back(std::move(ref));
        }
        ASSERT_AND_ASSIGN(auto files, writer->Close());
        ASSERT_GE(files.size(), 1u);

        // Verify external LOB files on disk do not contain plaintext payload.
        for (const auto& f : files) {
          const auto disk_bytes = ReadWholeFile(f.path);
          EXPECT_EQ(disk_bytes.find(sentinel), std::string::npos) << f.path;
        }

        // Reading without key_retriever must fail for external LOB refs.
        {
          auto no_key_cfg = cfg;
          no_key_cfg.key_retriever = nullptr;
          ASSERT_AND_ASSIGN(auto reader, lob_column::CreateLobColumnReader(fs_, no_key_cfg));
          EXPECT_FALSE(reader->ReadData(encoded_refs[1].data(), encoded_refs[1].size()).ok());
        }

        // Reading with wrong key must fail.
        {
          auto bad_key_cfg = cfg;
          bad_key_cfg.key_retriever = [key_len](const std::string&) { return MakeBinaryKey(key_len, 0x99); };
          ASSERT_AND_ASSIGN(auto reader, lob_column::CreateLobColumnReader(fs_, bad_key_cfg));
          EXPECT_FALSE(reader->ReadData(encoded_refs[1].data(), encoded_refs[1].size()).ok());
        }

        // Reading with correct key_retriever succeeds across sync and async APIs.
        std::atomic<int> kms_calls{0};
        auto read_cfg = cfg;
        read_cfg.key_retriever = [&](const std::string& m) {
          EXPECT_EQ(m, meta);
          ++kms_calls;
          return raw_key;
        };
        ASSERT_AND_ASSIGN(auto reader, lob_column::CreateLobColumnReader(fs_, read_cfg));

        std::vector<lob_column::EncodedRef> ref_views;
        ref_views.reserve(encoded_refs.size());
        for (const auto& r : encoded_refs) {
          ref_views.push_back({r.data(), r.size()});
        }

        // ReadData
        for (size_t i = 0; i < values.size(); ++i) {
          ASSERT_AND_ASSIGN(auto got, reader->ReadData(encoded_refs[i].data(), encoded_refs[i].size()));
          EXPECT_EQ(std::string(reinterpret_cast<const char*>(got.data()), got.size()), values[i]);
        }

        // ReadBatchData
        ASSERT_AND_ASSIGN(auto batch_got, reader->ReadBatchData(ref_views));
        ASSERT_EQ(batch_got.size(), values.size());
        for (size_t i = 0; i < values.size(); ++i) {
          EXPECT_EQ(std::string(reinterpret_cast<const char*>(batch_got[i].data()), batch_got[i].size()), values[i]);
        }

        // TakeData on first external LOB ref
        auto decoded_ref = lob_column::DecodeLOBReference(encoded_refs[1].data());
        ASSERT_AND_ASSIGN(auto take_got, reader->TakeData(decoded_ref.file_id, {decoded_ref.row_offset}));
        ASSERT_EQ(take_got.size(), 1u);
        EXPECT_EQ(std::string(reinterpret_cast<const char*>(take_got[0].data()), take_got[0].size()), values[1]);

        // ReadBatchAsync and ReadBatchViewsAsync with cold open after ClearCache + Close/destruction.
        EXPECT_GT(kms_calls.load(), 0);
        kms_calls = 0;
        reader->ClearCache();
        folly::CPUThreadPoolExecutor exec(2);
        auto fut_strings = reader->ReadBatchAsync(ref_views);
        auto fut_views = reader->ReadBatchViewsAsync(ref_views);
        ASSERT_STATUS_OK(reader->Close());
        reader.reset();

        ASSERT_AND_ASSIGN(auto async_strings, std::move(fut_strings).via(&exec).get());
        EXPECT_EQ(async_strings, values);

        ASSERT_AND_ASSIGN(auto async_views, std::move(fut_views).via(&exec).get());
        ASSERT_EQ(async_views.values.size(), values.size());
        for (size_t i = 0; i < values.size(); ++i) {
          EXPECT_EQ(std::string(async_views.values[i]), values[i]);
        }
        EXPECT_GT(kms_calls.load(), 0);
      }
    }
  }

  // Upfront validation rejects invalid encryption config even before any LOB file is opened.
  lob_column::LobColumnConfig bad_cfg;
  bad_cfg.lob_base_path = root_ + "/lob_invalid";
  bad_cfg.field_id = 101;
  auto bad_props = MakeBaseProps();
  bad_props[PROPERTY_WRITER_ENC_ENABLE] = true;
  bad_props[PROPERTY_WRITER_ENC_KEY] = std::string("not-valid-base64!");
  bad_cfg.properties = std::make_shared<const api::Properties>(bad_props);
  auto bad_writer = lob_column::CreateLobColumnWriter(fs_, bad_cfg);
  EXPECT_FALSE(bad_writer.ok());
  EXPECT_EQ(bad_writer.status().message().find("not-valid-base64!"), std::string::npos);

  auto oversized_meta_props = MakeEncryptedProps(MakeBinaryKey(32, 0x12), std::string(65526, 'm'));
  bad_cfg.properties = std::make_shared<const api::Properties>(oversized_meta_props);
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(fs_, bad_cfg).ok());
}

TEST_F(SegmentLobEncryptionTest, SegmentEncryptionInheritanceFormatsAndValidation) {
  struct FormatCase {
    std::string name;
    std::string policy;
    std::string format;
    std::string parquet_backend;
    std::string alg;
    size_t key_len;
  };
  const std::vector<FormatCase> cases = {
      {"parquet_cpp_gcm", LOON_COLUMN_GROUP_POLICY_SINGLE, LOON_FORMAT_PARQUET, "cpp", ENCRYPTION_ALGORITHM_AES_GCM_V1,
       24},
      {"parquet_cpp_ctr", LOON_COLUMN_GROUP_POLICY_SINGLE, LOON_FORMAT_PARQUET, "cpp",
       ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1, 32},
      {"parquet_rust_gcm", LOON_COLUMN_GROUP_POLICY_SINGLE, LOON_FORMAT_PARQUET, "rust",
       ENCRYPTION_ALGORITHM_AES_GCM_V1, 32},
      {"vortex_gcm", LOON_COLUMN_GROUP_POLICY_SINGLE, LOON_FORMAT_VORTEX, "cpp", ENCRYPTION_ALGORITHM_AES_GCM_V1, 16},
      {"vortex_ctr", LOON_COLUMN_GROUP_POLICY_SINGLE, LOON_FORMAT_VORTEX, "cpp", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1,
       24},
      {"schema_based_mixed", LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED, LOON_FORMAT_PARQUET, "cpp",
       ENCRYPTION_ALGORITHM_AES_GCM_V1, 32},
  };

  const std::string text_sentinel = "ENCRYPTED_SEGMENT_TEXT_SECRET_";
  const std::string bin_sentinel = "ENCRYPTED_SEGMENT_BIN_SECRET_";
  auto batch =
      MakeBatch({1, 2, 3, 4},
                {"inline1", text_sentinel + std::string(64, 'x'), std::nullopt, text_sentinel + std::string(80, 'y')},
                {std::string("b\0i", 3), bin_sentinel + std::string("\0\xff", 2) + std::string(64, 'z'),
                 bin_sentinel + std::string(70, 'w'), std::nullopt});

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    const auto raw_key = MakeBinaryKey(tc.key_len, 0x42);
    const std::string meta = "seg-meta-" + tc.name;

    auto writer_props = MakeEncryptedProps(raw_key, meta, tc.alg);
    writer_props[PROPERTY_WRITER_POLICY] = tc.policy;
    writer_props[PROPERTY_WRITER_FORMAT] = tc.format;
    writer_props[PROPERTY_WRITER_PARQUET_BACKEND] = tc.parquet_backend;
    if (tc.policy == LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED) {
      ASSERT_EQ(api::SetValue(writer_props, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "id|content,payload"), std::nullopt);
      ASSERT_EQ(api::SetValue(writer_props, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "parquet,vortex"), std::nullopt);
    }

    SegmentWriterConfig wcfg;
    wcfg.segment_path = root_ + "/seg_" + tc.name;
    wcfg.properties = std::make_shared<const api::Properties>(writer_props);

    // Deliberately omit writer.enc.* on LOB configs so SegmentWriter must inherit them.
    lob_column::LobColumnConfig text_lob;
    text_lob.data_type = lob_column::LobDataType::kText;
    text_lob.field_id = 101;
    text_lob.lob_base_path = root_ + "/lobs_" + tc.name + "/101";
    text_lob.inline_threshold = 16;
    text_lob.properties = std::make_shared<const api::Properties>(MakeBaseProps());
    wcfg.lob_columns[101] = text_lob;

    lob_column::LobColumnConfig bin_lob;
    bin_lob.data_type = lob_column::LobDataType::kBinary;
    bin_lob.field_id = 102;
    bin_lob.lob_base_path = root_ + "/lobs_" + tc.name + "/102";
    bin_lob.inline_threshold = 16;
    bin_lob.properties = nullptr;  // Also exercise null LOB properties normalization + inheritance.
    wcfg.lob_columns[102] = bin_lob;

    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema_, wcfg));
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_AND_ASSIGN(auto output, writer->Close());
    ASSERT_GE(output.lob_files.size(), 2u);
    if (tc.policy == LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED) {
      ASSERT_NE(output.column_groups, nullptr);
      bool has_parquet = false;
      bool has_vortex = false;
      for (const auto& cg : *output.column_groups) {
        has_parquet = has_parquet || cg->format == LOON_FORMAT_PARQUET;
        has_vortex = has_vortex || cg->format == LOON_FORMAT_VORTEX;
      }
      EXPECT_TRUE(has_parquet);
      EXPECT_TRUE(has_vortex);
    }

    // Ensure LOB files inherited encryption and contain no plaintext secrets.
    for (const auto& lf : output.lob_files) {
      const auto bytes = ReadWholeFile(lf.path);
      EXPECT_EQ(bytes.find(text_sentinel), std::string::npos);
      EXPECT_EQ(bytes.find(bin_sentinel), std::string::npos);
    }

    const int64_t version = CommitSegment(wcfg.segment_path, output);
    auto manifest = LoadManifest(wcfg.segment_path, version);

    SegmentReaderConfig rcfg;
    rcfg.lob_columns = wcfg.lob_columns;
    auto read_props = MakeBaseProps();
    read_props[PROPERTY_READER_PARQUET_BACKEND] = tc.parquet_backend;
    rcfg.properties = std::make_shared<const api::Properties>(read_props);

    // Opening without key_retriever must fail.
    EXPECT_FALSE(SegmentReader::Open(fs_, manifest, schema_, {}, rcfg).ok());

    // Opening with wrong key must fail.
    {
      auto bad_rcfg = rcfg;
      bad_rcfg.key_retriever = [&](const std::string&) { return MakeBinaryKey(tc.key_len, 0xaa); };
      EXPECT_FALSE(SegmentReader::Open(fs_, manifest, schema_, {}, bad_rcfg).ok());
    }

    // Opening with shared key_retriever succeeds across ReadNext, Take, GetStream, GetChunkReader,
    // with both metadata cache disabled and enabled (production default).
    for (const bool cache_enabled : {false, true}) {
      SCOPED_TRACE(cache_enabled ? "metadata_cache_on" : "metadata_cache_off");
      auto iter_props = read_props;
      ASSERT_EQ(api::SetValue(iter_props, PROPERTY_READER_METADATA_CACHE_ENABLE, cache_enabled ? "true" : "false"),
                std::nullopt);
      auto iter_rcfg = rcfg;
      iter_rcfg.properties = std::make_shared<const api::Properties>(iter_props);

      std::atomic<int> calls{0};
      iter_rcfg.key_retriever = [&](const std::string& m) {
        EXPECT_EQ(m, meta);
        ++calls;
        return raw_key;
      };
      ASSERT_AND_ASSIGN(auto reader, SegmentReader::Open(fs_, manifest, schema_, {}, iter_rcfg));

      // ReadNext
      std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
      while (true) {
        std::shared_ptr<arrow::RecordBatch> rb;
        ASSERT_STATUS_OK(reader->ReadNext(&rb));
        if (!rb)
          break;
        batches.push_back(rb);
      }
      ASSERT_AND_ASSIGN(auto got_table, arrow::Table::FromRecordBatches(batches));
      ASSERT_AND_ASSIGN(auto got_combined, got_table->CombineChunksToBatch());
      EXPECT_TRUE(got_combined->Equals(*batch));

      // Take
      ASSERT_AND_ASSIGN(auto taken, reader->Take({0, 1, 3}));
      ASSERT_EQ(taken->num_rows(), 3);
      ASSERT_AND_ASSIGN(auto taken_batch, taken->CombineChunksToBatch());
      auto id_arr = std::static_pointer_cast<arrow::Int64Array>(taken_batch->column(0));
      auto txt_arr = std::static_pointer_cast<arrow::StringArray>(taken_batch->column(1));
      EXPECT_EQ(id_arr->Value(0), 1);
      EXPECT_EQ(id_arr->Value(1), 2);
      EXPECT_EQ(id_arr->Value(2), 4);
      EXPECT_EQ(txt_arr->GetString(0), "inline1");
      EXPECT_EQ(txt_arr->GetString(1), text_sentinel + std::string(64, 'x'));
      EXPECT_EQ(txt_arr->GetString(2), text_sentinel + std::string(80, 'y'));

      // GetStream
      ASSERT_AND_ASSIGN(auto stream, reader->GetStream());
      std::vector<std::shared_ptr<arrow::RecordBatch>> stream_batches;
      while (true) {
        std::shared_ptr<arrow::RecordBatch> srb;
        ASSERT_STATUS_OK(stream->ReadNext(&srb));
        if (!srb)
          break;
        stream_batches.push_back(srb);
      }
      ASSERT_AND_ASSIGN(auto stream_table, arrow::Table::FromRecordBatches(stream_batches));
      ASSERT_AND_ASSIGN(auto stream_combined, stream_table->CombineChunksToBatch());
      EXPECT_TRUE(stream_combined->Equals(*batch));

      // GetChunkReader (raw encrypted main table chunks)
      ASSERT_AND_ASSIGN(auto chunk_reader, reader->GetChunkReader(0));
      ASSERT_GT(chunk_reader->total_number_of_chunks(), 0u);
      ASSERT_AND_ASSIGN(auto chunk0, chunk_reader->get_chunk(0));
      EXPECT_GT(chunk0->num_rows(), 0);
      EXPECT_GT(calls.load(), 0);
    }

    // Per-LOB key_retriever override takes precedence over SegmentReaderConfig::key_retriever.
    if (tc.name == "vortex_gcm") {
      std::atomic<int> lob101_calls{0};
      auto override_rcfg = rcfg;
      override_rcfg.key_retriever = [&](const std::string& m) {
        EXPECT_EQ(m, meta);
        return raw_key;
      };
      override_rcfg.lob_columns[101].key_retriever = [&](const std::string& m) {
        EXPECT_EQ(m, meta);
        ++lob101_calls;
        return raw_key;
      };
      ASSERT_AND_ASSIGN(auto reader, SegmentReader::Open(fs_, manifest, schema_, {}, override_rcfg));
      std::shared_ptr<arrow::RecordBatch> rb;
      ASSERT_STATUS_OK(reader->ReadNext(&rb));
      ASSERT_NE(rb, nullptr);
      EXPECT_TRUE(rb->Equals(*batch));
      EXPECT_GT(lob101_calls.load(), 0);
    }
  }

  // Inconsistent LOB encryption settings must be rejected.
  {
    const auto raw_key = MakeBinaryKey(32, 0x55);
    const auto other_key = MakeBinaryKey(32, 0x66);
    auto enc_props = MakeEncryptedProps(raw_key, "enc-meta", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
    enc_props[PROPERTY_WRITER_POLICY] = LOON_COLUMN_GROUP_POLICY_SINGLE;
    enc_props[PROPERTY_WRITER_FORMAT] = LOON_FORMAT_PARQUET;

    // Segment encrypted, LOB explicitly disabled -> reject.
    SegmentWriterConfig wcfg;
    wcfg.segment_path = root_ + "/seg_inconsistent_1";
    wcfg.properties = std::make_shared<const api::Properties>(enc_props);
    auto disabled_lob_props = MakeBaseProps();
    disabled_lob_props[PROPERTY_WRITER_ENC_ENABLE] = false;
    lob_column::LobColumnConfig lob;
    lob.field_id = 101;
    lob.lob_base_path = root_ + "/lob_inconsistent_1";
    lob.properties = std::make_shared<const api::Properties>(disabled_lob_props);
    wcfg.lob_columns[101] = lob;
    EXPECT_FALSE(SegmentWriter::Create(fs_, schema_, wcfg).ok());

    // Segment encrypted, LOB supplies key without enable=true -> reject.
    auto key_only_props = MakeBaseProps();
    key_only_props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
    wcfg.lob_columns[101].properties = std::make_shared<const api::Properties>(key_only_props);
    EXPECT_FALSE(SegmentWriter::Create(fs_, schema_, wcfg).ok());

    // Segment encrypted (CTR), LOB explicitly sets enable=true with mismatched algorithm -> reject.
    auto diff_alg_props = MakeEncryptedProps(raw_key, "enc-meta", ENCRYPTION_ALGORITHM_AES_GCM_V1);
    wcfg.lob_columns[101].properties = std::make_shared<const api::Properties>(diff_alg_props);
    EXPECT_FALSE(SegmentWriter::Create(fs_, schema_, wcfg).ok());

    // Segment encrypted, LOB explicitly sets enable=true with different key -> reject (without leaking key).
    auto diff_key_props = MakeEncryptedProps(other_key, "enc-meta", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
    wcfg.lob_columns[101].properties = std::make_shared<const api::Properties>(diff_key_props);
    auto diff_key_res = SegmentWriter::Create(fs_, schema_, wcfg);
    EXPECT_FALSE(diff_key_res.ok());
    EXPECT_EQ(diff_key_res.status().message().find(arrow::util::base64_encode(other_key)), std::string::npos);

    // Segment encrypted, LOB explicitly sets enable=true with different meta -> reject.
    auto diff_meta_props = MakeEncryptedProps(raw_key, "other-meta", ENCRYPTION_ALGORITHM_AES_GCM_CTR_V1);
    wcfg.lob_columns[101].properties = std::make_shared<const api::Properties>(diff_meta_props);
    EXPECT_FALSE(SegmentWriter::Create(fs_, schema_, wcfg).ok());

    // Segment plaintext, LOB explicitly encrypted -> reject.
    auto plain_props = MakeBaseProps();
    plain_props[PROPERTY_WRITER_POLICY] = LOON_COLUMN_GROUP_POLICY_SINGLE;
    plain_props[PROPERTY_WRITER_FORMAT] = LOON_FORMAT_PARQUET;
    wcfg.segment_path = root_ + "/seg_inconsistent_2";
    wcfg.properties = std::make_shared<const api::Properties>(plain_props);
    wcfg.lob_columns[101].properties = std::make_shared<const api::Properties>(enc_props);
    EXPECT_FALSE(SegmentWriter::Create(fs_, schema_, wcfg).ok());
  }
}

TEST_F(SegmentLobEncryptionTest, CompactionRewriteKeyRotationAndPlaintextMigration) {
  const auto key1 = MakeBinaryKey(32, 0x21);
  const auto key2 = MakeBinaryKey(32, 0x73);
  const std::string meta1 = "key-v1";
  const std::string meta2 = "key-v2";

  const std::string secret = "REWRITE_ROTATION_SECRET_";
  auto batch = MakeBatch({10, 20, 30}, {"short", secret + std::string(80, 'R'), std::nullopt},
                         {"bin", secret + std::string("\0\x7f", 2) + std::string(80, 'B'), std::nullopt});

  struct RewriteCase {
    std::string tag;
    bool start_plaintext;
    bool end_plaintext;
  };
  const std::vector<RewriteCase> rewrite_cases = {
      {"rotate", false, false},
      {"plaintext_to_encrypted", true, false},
      {"encrypted_to_plaintext", false, true},
  };

  for (const auto& rc : rewrite_cases) {
    SCOPED_TRACE(rc.tag);
    const std::string seg1_path = root_ + "/seg1_" + rc.tag;
    const std::string seg2_path = root_ + "/seg2_" + rc.tag;
    const std::string lob101_path = root_ + "/lobs_" + rc.tag + "/101";
    const std::string lob102_path = root_ + "/lobs_" + rc.tag + "/102";

    auto props1 = rc.start_plaintext ? MakeBaseProps() : MakeEncryptedProps(key1, meta1);
    props1[PROPERTY_WRITER_POLICY] = LOON_COLUMN_GROUP_POLICY_SINGLE;
    props1[PROPERTY_WRITER_FORMAT] = LOON_FORMAT_PARQUET;

    SegmentWriterConfig wcfg1;
    wcfg1.segment_path = seg1_path;
    wcfg1.properties = std::make_shared<const api::Properties>(props1);
    wcfg1.lob_columns[101] = {lob_column::LobDataType::kText, lob101_path, 101, 16};
    wcfg1.lob_columns[102] = {lob_column::LobDataType::kBinary, lob102_path, 102, 16};

    ASSERT_AND_ASSIGN(auto w1, SegmentWriter::Create(fs_, schema_, wcfg1));
    ASSERT_STATUS_OK(w1->Write(batch));
    ASSERT_AND_ASSIGN(auto out1, w1->Close());
    const int64_t ver1 = CommitSegment(seg1_path, out1);
    auto manifest1 = LoadManifest(seg1_path, ver1);

    // Read raw chunks (unresolved LOB references) from segment 1.
    SegmentReaderConfig rcfg1;
    rcfg1.lob_columns = wcfg1.lob_columns;
    rcfg1.properties = std::make_shared<const api::Properties>(MakeBaseProps());
    if (!rc.start_plaintext) {
      rcfg1.key_retriever = [&](const std::string& m) { return m == meta1 ? key1 : std::string{}; };
    }
    ASSERT_AND_ASSIGN(auto r1, SegmentReader::Open(fs_, manifest1, schema_, {}, rcfg1));
    ASSERT_AND_ASSIGN(auto cg_reader, r1->GetChunkReader(0));
    ASSERT_EQ(cg_reader->total_number_of_chunks(), 1u);
    ASSERT_AND_ASSIGN(auto raw_chunk, cg_reader->get_chunk(0));

    // Rewrite segment 1 into segment 2 (key rotation, plaintext->encrypted, or encrypted->plaintext).
    auto props2 = rc.end_plaintext ? MakeBaseProps() : MakeEncryptedProps(key2, meta2);
    props2[PROPERTY_WRITER_POLICY] = LOON_COLUMN_GROUP_POLICY_SINGLE;
    props2[PROPERTY_WRITER_FORMAT] = LOON_FORMAT_PARQUET;

    SegmentWriterConfig wcfg2;
    wcfg2.segment_path = seg2_path;
    wcfg2.properties = std::make_shared<const api::Properties>(props2);
    wcfg2.lob_columns[101] = {lob_column::LobDataType::kText, lob101_path, 101, 16};
    wcfg2.lob_columns[101].rewrite_mode = true;
    wcfg2.lob_columns[102] = {lob_column::LobDataType::kBinary, lob102_path, 102, 16};
    wcfg2.lob_columns[102].rewrite_mode = true;
    if (!rc.start_plaintext) {
      // Negative: missing or wrong key_retriever fails cleanly in rewrite_mode.
      {
        auto no_key_cfg = wcfg2;
        no_key_cfg.segment_path = seg2_path + "_no_key";
        ASSERT_AND_ASSIGN(auto w_fail, SegmentWriter::Create(fs_, schema_, no_key_cfg));
        EXPECT_FALSE(w_fail->Write(raw_chunk).ok());
        ASSERT_STATUS_OK(w_fail->Abort());
      }
      {
        auto wrong_key_cfg = wcfg2;
        wrong_key_cfg.segment_path = seg2_path + "_wrong_key";
        wrong_key_cfg.key_retriever = [&](const std::string&) { return MakeBinaryKey(32, 0xee); };
        ASSERT_AND_ASSIGN(auto w_fail, SegmentWriter::Create(fs_, schema_, wrong_key_cfg));
        EXPECT_FALSE(w_fail->Write(raw_chunk).ok());
        ASSERT_STATUS_OK(w_fail->Abort());
      }
      // Per-LOB key_retriever override takes precedence over SegmentWriterConfig::key_retriever.
      if (rc.tag == "rotate") {
        std::atomic<int> lob_override_calls{0};
        auto override_cfg = wcfg2;
        override_cfg.segment_path = seg2_path + "_override";
        override_cfg.key_retriever = [&](const std::string&) { return MakeBinaryKey(32, 0xee); };
        auto lob_retriever = [&](const std::string& m) {
          ++lob_override_calls;
          return m == meta1 ? key1 : std::string{};
        };
        override_cfg.lob_columns[101].key_retriever = lob_retriever;
        override_cfg.lob_columns[102].key_retriever = lob_retriever;
        ASSERT_AND_ASSIGN(auto w_override, SegmentWriter::Create(fs_, schema_, override_cfg));
        ASSERT_STATUS_OK(w_override->Write(raw_chunk));
        ASSERT_AND_ASSIGN(auto out_override, w_override->Close());
        EXPECT_GE(out_override.lob_files.size(), 2u);
        EXPECT_GT(lob_override_calls.load(), 0);
      }

      wcfg2.key_retriever = [&](const std::string& m) { return m == meta1 ? key1 : std::string{}; };
    }

    ASSERT_AND_ASSIGN(auto w2, SegmentWriter::Create(fs_, schema_, wcfg2));
    ASSERT_STATUS_OK(w2->Write(raw_chunk));
    ASSERT_AND_ASSIGN(auto out2, w2->Close());
    ASSERT_GE(out2.lob_files.size(), 2u);
    if (!rc.end_plaintext) {
      for (const auto& lf : out2.lob_files) {
        EXPECT_EQ(ReadWholeFile(lf.path).find(secret), std::string::npos);
      }
    }

    const int64_t ver2 = CommitSegment(seg2_path, out2);
    auto manifest2 = LoadManifest(seg2_path, ver2);

    // Read segment 2 with ONLY key2 available (or no key_retriever when migrated to plaintext).
    SegmentReaderConfig rcfg2;
    rcfg2.lob_columns = wcfg2.lob_columns;
    rcfg2.properties = std::make_shared<const api::Properties>(MakeBaseProps());
    if (!rc.end_plaintext) {
      rcfg2.key_retriever = [&](const std::string& m) { return m == meta2 ? key2 : std::string{}; };
    }

    ASSERT_AND_ASSIGN(auto r2, SegmentReader::Open(fs_, manifest2, schema_, {}, rcfg2));
    std::shared_ptr<arrow::RecordBatch> got;
    ASSERT_STATUS_OK(r2->ReadNext(&got));
    ASSERT_NE(got, nullptr);
    EXPECT_TRUE(got->Equals(*batch));
  }
}

namespace {
struct FFITestKeyRetrieverCtx {
  std::unordered_map<std::string, std::string> keys;
  std::atomic<int> retrieve_calls{0}, free_calls{0}, release_calls{0};

  LoonKeyRetriever Desc() {
    return {
        this,
        [](void* p, const uint8_t* m, size_t n, uint8_t** k, size_t* l) -> int {
          auto* c = static_cast<FFITestKeyRetrieverCtx*>(p);
          ++c->retrieve_calls;
          auto it = m ? c->keys.find(std::string(reinterpret_cast<const char*>(m), n)) : c->keys.end();
          if (it == c->keys.end())
            return 1;
          auto* buf = new uint8_t[it->second.size()];
          if (!it->second.empty())
            std::memcpy(buf, it->second.data(), it->second.size());
          *k = buf;
          *l = it->second.size();
          return 0;
        },
        [](void* p, uint8_t* k, size_t) {
          delete[] k;
          ++static_cast<FFITestKeyRetrieverCtx*>(p)->free_calls;
        },
        [](void* p) { ++static_cast<FFITestKeyRetrieverCtx*>(p)->release_calls; },
    };
  }
};
}  // namespace

TEST_F(SegmentLobEncryptionTest, FFISegmentEncryptionAndRewriteKeyRotation) {
  const auto text_schema = arrow::schema({
      arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
      arrow::field("content", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
  });

  arrow::Int64Builder id_b;
  arrow::StringBuilder txt_b;
  const std::string secret = "FFI_SEGMENT_LOB_SECRET_";
  ASSERT_STATUS_OK(id_b.AppendValues({1, 2, 3}));
  ASSERT_STATUS_OK(txt_b.Append("inline"));
  ASSERT_STATUS_OK(txt_b.Append(secret + std::string(64, 'F')));
  ASSERT_STATUS_OK(txt_b.AppendNull());
  auto batch = arrow::RecordBatch::Make(text_schema, 3, {id_b.Finish().ValueOrDie(), txt_b.Finish().ValueOrDie()});

  const std::string raw_key1 = MakeBinaryKey(32, 0x31);
  const std::string raw_key2 = MakeBinaryKey(32, 0x82);
  const std::string enc_key1 = arrow::util::base64_encode(raw_key1);
  const std::string enc_key2 = arrow::util::base64_encode(raw_key2);
  const std::string seg1_rel = "ffi_seg1";
  const std::string seg2_rel = "ffi_seg2";
  const std::string lob_dir = "ffi_lobs/101";

  auto make_ffi_props = [&](const std::string* enc_key, const char* meta, const char* fmt = "parquet",
                            const char* cache_enable = "true") {
    LoonProperties pp{};
    std::vector<const char*> keys = {
        "fs.storage_type", "fs.root_path", "writer.policy", "writer.format", "reader.metadata_cache.enable",
    };
    std::vector<const char*> vals = {"local", root_.c_str(), "single", fmt, cache_enable};
    if (enc_key && meta) {
      keys.insert(keys.end(), {"writer.enc.enable", "writer.enc.key", "writer.enc.meta", "writer.enc.algorithm"});
      vals.insert(vals.end(), {"true", enc_key->c_str(), meta, ENCRYPTION_ALGORITHM_AES_GCM_V1});
    }
    AssertFFISuccess(loon_properties_create(keys.data(), vals.data(), keys.size(), &pp));
    return pp;
  };

  auto commit_ffi = [&](const char* seg_path, LoonProperties* pp, LoonSegmentWriteOutput* out) -> int64_t {
    LoonTransactionHandle txn = 0;
    AssertFFISuccess(loon_transaction_open(seg_path, pp, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &txn));
    AssertFFISuccess(loon_transaction_append_files(txn, out->column_groups));
    for (size_t i = 0; i < out->num_lob_files; ++i) {
      AssertFFISuccess(loon_transaction_add_lob_file(txn, &out->lob_files[i]));
    }
    int64_t ver = 0;
    int64_t msize = 0;
    AssertFFISuccess(loon_transaction_commit(txn, &ver, &msize));
    loon_transaction_destroy(txn);
    return ver;
  };

  LoonProperties wpp1 = make_ffi_props(&enc_key1, "ffi-k1", "vortex", "true");
  LoonProperties wpp2 = make_ffi_props(&enc_key2, "ffi-k2", "parquet", "true");
  LoonProperties rpp = make_ffi_props(nullptr, nullptr, "parquet", "true");

  // 1. Write encrypted segment 1 via loon_segment_writer_new.
  LoonLobColumnConfig lob_cfg{};
  lob_cfg.lob_base_path = lob_dir.c_str();
  lob_cfg.field_id = 101;
  lob_cfg.inline_threshold = 16;
  lob_cfg.max_lob_file_bytes = 1024 * 1024;
  lob_cfg.flush_threshold_bytes = 64 * 1024;
  lob_cfg.rewrite_mode = false;

  LoonSegmentWriterConfig wcfg1{};
  wcfg1.segment_path = seg1_rel.c_str();
  wcfg1.lob_columns = &lob_cfg;
  wcfg1.num_lob_columns = 1;

  ArrowSchema c_schema{};
  ArrowArray c_array{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &c_schema));
  ASSERT_STATUS_OK(arrow::ExportRecordBatch(*batch, &c_array));

  LoonSegmentWriterHandle writer1 = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_writer_new(&c_schema, &wcfg1, &wpp1, &writer1)));
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_writer_write(writer1, &c_array)));
  LoonSegmentWriteOutput out1{};
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_writer_close(writer1, &out1)));
  ASSERT_EQ(out1.num_lob_files, 1u);
  EXPECT_EQ(ReadWholeFile(root_ + "/" + out1.lob_files[0].path).find(secret), std::string::npos);

  const int64_t ver1 = commit_ffi(seg1_rel.c_str(), &wpp1, &out1);
  loon_column_groups_destroy(out1.column_groups);
  loon_segment_write_output_free(&out1);
  loon_segment_writer_destroy(writer1);

  // 2. Open segment 1 without key retriever must fail.
  LoonSegmentReaderConfig rcfg{};
  rcfg.lob_columns = &lob_cfg;
  rcfg.num_lob_columns = 1;
  {
    ArrowSchema rs{};
    ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &rs));
    LoonSegmentReaderHandle bad_reader = 0;
    auto res = loon_segment_reader_open(seg1_rel.c_str(), ver1, -1, &rs, nullptr, 0, &rcfg, &rpp, &bad_reader);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);
  }

  // 3. Open segment 1 with key retriever, verify stream + take + filtered stream + chunk reader.
  FFITestKeyRetrieverCtx ctx1{{{"ffi-k1", raw_key1}}};
  const auto kr1 = ctx1.Desc();

  ArrowSchema rs1{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &rs1));
  LoonSegmentReaderHandle reader1 = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_reader_open_with_keyretriever(
      seg1_rel.c_str(), ver1, -1, &rs1, nullptr, 0, &rcfg, &rpp, &kr1, &reader1)));

  {
    ArrowArrayStream stream{};
    ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_reader_get_stream(reader1, &stream)));
    ASSERT_AND_ASSIGN(auto rbr, arrow::ImportRecordBatchReader(&stream));
    std::shared_ptr<arrow::RecordBatch> got;
    ASSERT_STATUS_OK(rbr->ReadNext(&got));
    ASSERT_NE(got, nullptr);
    EXPECT_TRUE(got->Equals(*batch));
  }
  {
    int64_t indices[] = {0, 1};
    ArrowArrayStream take_stream{};
    ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_reader_take(reader1, indices, 2, 1, &take_stream)));
    ASSERT_AND_ASSIGN(auto rbr, arrow::ImportRecordBatchReader(&take_stream));
    std::shared_ptr<arrow::RecordBatch> got;
    ASSERT_STATUS_OK(rbr->ReadNext(&got));
    ASSERT_NE(got, nullptr);
    EXPECT_EQ(got->num_rows(), 2);
    EXPECT_EQ(std::static_pointer_cast<arrow::StringArray>(got->column(1))->GetString(0), "inline");
    EXPECT_EQ(std::static_pointer_cast<arrow::StringArray>(got->column(1))->GetString(1),
              secret + std::string(64, 'F'));
  }

  // 4. Rewrite segment 1 -> segment 2 with key rotation via loon_segment_writer_new_with_keyretriever.
  LoonChunkReaderHandle chunk_reader = 0;
  ASSERT_NO_FATAL_FAILURE(
      AssertFFISuccess(loon_segment_reader_get_chunk_reader(reader1, 0, nullptr, 0, &chunk_reader)));
  ArrowArray raw_chunk{};
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_get_chunk(chunk_reader, 0, &raw_chunk, nullptr)));

  LoonLobColumnConfig rewrite_lob_cfg = lob_cfg;
  rewrite_lob_cfg.rewrite_mode = true;
  LoonSegmentWriterConfig wcfg2{};
  wcfg2.segment_path = seg2_rel.c_str();
  wcfg2.lob_columns = &rewrite_lob_cfg;
  wcfg2.num_lob_columns = 1;

  FFITestKeyRetrieverCtx write_ctx2{{{"ffi-k1", raw_key1}}};
  const auto write_kr2 = write_ctx2.Desc();

  ArrowSchema ws2{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &ws2));
  LoonSegmentWriterHandle writer2 = 0;
  ASSERT_NO_FATAL_FAILURE(
      AssertFFISuccess(loon_segment_writer_new_with_keyretriever(&ws2, &wcfg2, &wpp2, &write_kr2, &writer2)));
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_writer_write(writer2, &raw_chunk)));
  LoonSegmentWriteOutput out2{};
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_writer_close(writer2, &out2)));
  ASSERT_EQ(out2.num_lob_files, 1u);
  EXPECT_EQ(ReadWholeFile(root_ + "/" + out2.lob_files[0].path).find(secret), std::string::npos);

  const int64_t ver2 = commit_ffi(seg2_rel.c_str(), &wpp2, &out2);
  loon_column_groups_destroy(out2.column_groups);
  loon_segment_write_output_free(&out2);
  loon_segment_writer_destroy(writer2);
  EXPECT_EQ(write_ctx2.release_calls.load(), 1);
  EXPECT_EQ(write_ctx2.free_calls.load(), write_ctx2.retrieve_calls.load());
  loon_chunk_reader_destroy(chunk_reader);
  loon_segment_reader_destroy(reader1);
  EXPECT_EQ(ctx1.release_calls.load(), 1);
  EXPECT_EQ(ctx1.free_calls.load(), ctx1.retrieve_calls.load());

  // 5. Read compacted segment 2 with ONLY key2 available (key1 retired).
  FFITestKeyRetrieverCtx ctx2{{{"ffi-k2", raw_key2}}};
  const auto kr2 = ctx2.Desc();
  ArrowSchema rs2{};
  ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &rs2));
  LoonSegmentReaderHandle reader2 = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_reader_open_with_keyretriever(
      seg2_rel.c_str(), ver2, -1, &rs2, nullptr, 0, &rcfg, &rpp, &kr2, &reader2)));
  {
    ArrowArrayStream stream{};
    ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_segment_reader_get_filtered_stream(reader2, nullptr, &stream)));
    ASSERT_AND_ASSIGN(auto rbr, arrow::ImportRecordBatchReader(&stream));
    std::shared_ptr<arrow::RecordBatch> got;
    ASSERT_STATUS_OK(rbr->ReadNext(&got));
    ASSERT_NE(got, nullptr);
    EXPECT_TRUE(got->Equals(*batch));
  }
  EXPECT_GT(ctx2.retrieve_calls.load(), 0);
  loon_segment_reader_destroy(reader2);
  EXPECT_EQ(ctx2.release_calls.load(), 1);
  EXPECT_EQ(ctx2.free_calls.load(), ctx2.retrieve_calls.load());

  // Invalid argument and failure ownership checks on the C FFI entry points.
  {
    auto res = loon_segment_writer_new_with_keyretriever(nullptr, nullptr, nullptr, nullptr, nullptr);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);
    res = loon_segment_reader_open_with_keyretriever(nullptr, -1, -1, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                                                     nullptr);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);

    // Pre-guard validation (retrieve == nullptr) leaves schema unconsumed and skips release_ctx.
    FFITestKeyRetrieverCtx fail_ctx;
    LoonKeyRetriever null_retrieve = fail_ctx.Desc();
    null_retrieve.retrieve = nullptr;
    ArrowSchema ws_bad{};
    ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &ws_bad));
    LoonSegmentWriterHandle bad_writer = 0;
    res = loon_segment_writer_new_with_keyretriever(&ws_bad, &wcfg2, &wpp2, &null_retrieve, &bad_writer);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);
    EXPECT_NE(ws_bad.release, nullptr);
    if (ws_bad.release)
      ws_bad.release(&ws_bad);
    EXPECT_EQ(fail_ctx.release_calls.load(), 0);

    // Post-guard SegmentWriter::Create failure (missing writer.policy) disarms release_ctx.
    const char* bad_keys[] = {"fs.storage_type", "fs.root_path"};
    const char* bad_vals[] = {"local", root_.c_str()};
    LoonProperties bad_wpp{};
    ASSERT_NO_FATAL_FAILURE(AssertFFISuccess(loon_properties_create(bad_keys, bad_vals, 2, &bad_wpp)));
    const auto fail_kr = fail_ctx.Desc();
    ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &ws_bad));
    res = loon_segment_writer_new_with_keyretriever(&ws_bad, &wcfg2, &bad_wpp, &fail_kr, &bad_writer);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);
    EXPECT_EQ(ws_bad.release, nullptr);
    if (bad_writer != 0)
      loon_segment_writer_destroy(bad_writer);
    EXPECT_EQ(fail_ctx.release_calls.load(), 0);
    loon_properties_free(&bad_wpp);

    // Post-guard SegmentReader::Open failure (wrong key) disarms release_ctx.
    FFITestKeyRetrieverCtx wrong_ctx{{{"ffi-k2", raw_key1}}};
    const auto wrong_kr = wrong_ctx.Desc();
    ArrowSchema rs_bad{};
    ASSERT_STATUS_OK(arrow::ExportSchema(*text_schema, &rs_bad));
    LoonSegmentReaderHandle bad_reader = 0;
    res = loon_segment_reader_open_with_keyretriever(seg2_rel.c_str(), ver2, -1, &rs_bad, nullptr, 0, &rcfg, &rpp,
                                                     &wrong_kr, &bad_reader);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);
    if (bad_reader != 0)
      loon_segment_reader_destroy(bad_reader);
    EXPECT_GT(wrong_ctx.retrieve_calls.load(), 0);
    EXPECT_EQ(wrong_ctx.free_calls.load(), wrong_ctx.retrieve_calls.load());
    EXPECT_EQ(wrong_ctx.release_calls.load(), 0);
  }

  loon_properties_free(&wpp1);
  loon_properties_free(&wpp2);
  loon_properties_free(&rpp);
}

}  // namespace
}  // namespace milvus_storage::segment
