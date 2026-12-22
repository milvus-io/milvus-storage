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
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <arrow/util/key_value_metadata.h>

#include "milvus-storage/common/constants.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_internal/ffi_error_code.h"

namespace {

std::unordered_map<std::string, std::string> g_b64_keys;
std::atomic<int> g_c_kms_calls{0};
thread_local std::string g_last_returned_b64;

const char* TestSegmentCKeyRetriever(const char* metadata) {
  g_c_kms_calls.fetch_add(1);
  if (!metadata) {
    return nullptr;
  }
  auto it = g_b64_keys.find(metadata);
  if (it == g_b64_keys.end()) {
    return nullptr;
  }
  g_last_returned_b64 = it->second;
  return g_last_returned_b64.c_str();
}

void AssertFfiOk(LoonFFIResult rc) {
  const bool ok = loon_ffi_is_success(&rc);
  const std::string msg = rc.message ? rc.message : "";
  loon_ffi_free_result(&rc);
  ASSERT_TRUE(ok) << msg;
}

std::string MakeRawKey(size_t len, uint8_t seed) {
  std::string key(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    key[i] = static_cast<char>((seed + i * 23) & 0xff);
  }
  key[0] = '\0';
  key[len / 2] = '\0';
  return key;
}

struct TrackingArrayRelease {
  void (*orig_release)(struct ArrowArray*) = nullptr;
  void* orig_private = nullptr;
  std::atomic<int>* release_count = nullptr;
};

void TrackedRelease(struct ArrowArray* arr) {
  auto* tracker = static_cast<TrackingArrayRelease*>(arr->private_data);
  arr->private_data = tracker->orig_private;
  arr->release = tracker->orig_release;
  tracker->release_count->fetch_add(1);
  if (arr->release) {
    arr->release(arr);
  }
  delete tracker;
}

}  // namespace

TEST(FFISegmentEncryptionTest, DerivedStreamsSurviveIndependentParentDestroyWithVortexPredicateAndMixedLobs) {
  auto dir_res = arrow::internal::TemporaryDir::Make("ffi-seg-enc-stream-");
  ASSERT_TRUE(dir_res.ok()) << dir_res.status();
  const std::string root = (*dir_res)->path().ToString();

  const std::string k1 = MakeRawKey(32, 0x15);
  const std::string k1_b64 = arrow::util::base64_encode(k1);
  g_b64_keys.clear();
  g_b64_keys["ffi-seg-k1"] = k1_b64;
  g_c_kms_calls.store(0);

  auto schema = arrow::schema({
      arrow::field("id", arrow::int64(), false,
                   arrow::key_value_metadata({milvus_storage::ARROW_FIELD_ID_KEY}, {"100"})),
      arrow::field("text_col", arrow::utf8(), true,
                   arrow::key_value_metadata({milvus_storage::ARROW_FIELD_ID_KEY}, {"101"})),
      arrow::field("bin_col", arrow::binary(), true,
                   arrow::key_value_metadata({milvus_storage::ARROW_FIELD_ID_KEY}, {"102"})),
  });

  LoonProperties w_props{};
  LoonProperties r_props{};
  const char* w_keys[] = {"fs.storage_type",   "fs.root_path",   "writer.policy",   "writer.format",
                          "writer.enc.enable", "writer.enc.key", "writer.enc.meta", "writer.enc.algorithm"};
  const char* w_vals[] = {"local", root.c_str(),   "single",     "vortex",
                          "true",  k1_b64.c_str(), "ffi-seg-k1", "AES_GCM_V1"};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_properties_create(w_keys, w_vals, 8, &w_props)));
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_properties_create(w_keys, w_vals, 4, &r_props)));

  const std::string seg_path = "seg_ffi_enc";
  const std::string lob_text_path = "lobs/101";
  const std::string lob_bin_path = "lobs/102";

  // 1. Duplicate field_id in LoonLobColumnConfig array -> LOON_INVALID_ARGS.
  {
    LoonLobColumnConfig dup_lobs[2]{};
    dup_lobs[0].field_id = 101;
    dup_lobs[0].lob_base_path = lob_text_path.c_str();
    dup_lobs[0].inline_threshold = 16;
    dup_lobs[0].max_lob_file_bytes = 1024 * 1024;
    dup_lobs[0].flush_threshold_bytes = 64 * 1024;
    dup_lobs[1] = dup_lobs[0];

    LoonSegmentWriterConfig bad_wcfg{};
    bad_wcfg.segment_path = seg_path.c_str();
    bad_wcfg.lob_columns = dup_lobs;
    bad_wcfg.num_lob_columns = 2;

    ArrowSchema c_schema{};
    ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
    LoonSegmentWriterHandle bad_wh = 0;
    auto rc =
        loon_segment_writer_new_with_keyretriever(&c_schema, &bad_wcfg, &w_props, TestSegmentCKeyRetriever, &bad_wh);
    EXPECT_FALSE(loon_ffi_is_success(&rc));
    EXPECT_EQ(rc.err_code, LOON_INVALID_ARGS);
    loon_ffi_free_result(&rc);
    if (c_schema.release)
      c_schema.release(&c_schema);
  }

  // 2. Write encrypted single-CG Vortex segment with mixed TEXT + BINARY LOB columns.
  LoonLobColumnConfig lob_cfgs[2]{};
  lob_cfgs[0].field_id = 101;
  lob_cfgs[0].lob_base_path = lob_text_path.c_str();
  lob_cfgs[0].inline_threshold = 16;
  lob_cfgs[0].max_lob_file_bytes = 1024 * 1024;
  lob_cfgs[0].flush_threshold_bytes = 64 * 1024;
  lob_cfgs[1].field_id = 102;
  lob_cfgs[1].lob_base_path = lob_bin_path.c_str();
  lob_cfgs[1].inline_threshold = 16;
  lob_cfgs[1].max_lob_file_bytes = 1024 * 1024;
  lob_cfgs[1].flush_threshold_bytes = 64 * 1024;

  LoonSegmentWriterConfig w_cfg{};
  w_cfg.segment_path = seg_path.c_str();
  w_cfg.lob_columns = lob_cfgs;
  w_cfg.num_lob_columns = 2;

  ArrowSchema c_schema{};
  ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
  LoonSegmentWriterHandle wh = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(
      loon_segment_writer_new_with_keyretriever(&c_schema, &w_cfg, &w_props, TestSegmentCKeyRetriever, &wh)));
  if (c_schema.release)
    c_schema.release(&c_schema);

  arrow::Int64Builder id_b;
  arrow::StringBuilder text_b;
  arrow::BinaryBuilder bin_b;
  for (int64_t i = 0; i < 10; ++i) {
    ASSERT_TRUE(id_b.Append(i).ok());
    ASSERT_TRUE(text_b.Append(i % 2 == 0 ? ("short_" + std::to_string(i)) : std::string(48, 'T')).ok());
    std::string bval(i % 2 == 0 ? 4 : 48, static_cast<char>(0xff));
    bval[0] = '\0';
    ASSERT_TRUE(bin_b.Append(bval).ok());
  }
  auto ids = id_b.Finish().ValueOrDie();
  auto texts = text_b.Finish().ValueOrDie();
  auto bins = bin_b.Finish().ValueOrDie();
  auto batch = arrow::RecordBatch::Make(schema, 10, {ids, texts, bins});

  ArrowArray c_arr{};
  ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &c_arr).ok());
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_write(wh, &c_arr)));

  LoonSegmentWriteOutput out{};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_close(wh, &out)));

  // Writing to a closed writer must still release a non-null ArrowArray* per C FFI ownership contract!
  {
    ArrowArray closed_arr{};
    ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &closed_arr).ok());
    std::atomic<int> released{0};
    auto* tracker = new TrackingArrayRelease{closed_arr.release, closed_arr.private_data, &released};
    closed_arr.release = TrackedRelease;
    closed_arr.private_data = tracker;
    auto rc = loon_segment_writer_write(wh, &closed_arr);
    EXPECT_FALSE(loon_ffi_is_success(&rc));
    loon_ffi_free_result(&rc);
    EXPECT_EQ(released.load(), 1);
  }

  // Commit manifest to obtain real manifest_size.
  LoonTransactionHandle txn = 0;
  int64_t version = 0;
  int64_t manifest_size = -1;
  ASSERT_NO_FATAL_FAILURE(
      AssertFfiOk(loon_transaction_open(seg_path.c_str(), &r_props, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &txn)));
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_append_files(txn, out.column_groups)));
  for (size_t i = 0; i < out.num_lob_files; ++i) {
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_add_lob_file(txn, &out.lob_files[i])));
  }
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_commit(txn, &version, &manifest_size)));
  ASSERT_GT(manifest_size, 0);
  loon_transaction_destroy(txn);
  loon_segment_writer_destroy(wh);
  loon_segment_write_output_free(&out);
  loon_column_groups_destroy(out.column_groups);

  // 3. Test ordinary stream & filtered stream on TWO INDEPENDENT LoonSegmentReaderHandle instances,
  //    destroying each parent handle BEFORE consuming the exported stream!
  LoonSegmentReaderConfig r_cfg{};
  r_cfg.lob_columns = lob_cfgs;
  r_cfg.num_lob_columns = 2;

  // 3a. Ordinary stream on parent handle #1.
  {
    LoonSegmentReaderHandle rh1 = 0;
    ArrowSchema rs1{};
    ASSERT_TRUE(arrow::ExportSchema(*schema, &rs1).ok());
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_reader_open_with_keyretriever(
        seg_path.c_str(), version, manifest_size, &rs1, nullptr, 0, &r_cfg, &r_props, TestSegmentCKeyRetriever, &rh1)));
    if (rs1.release)
      rs1.release(&rs1);

    ArrowArrayStream stream1{};
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_reader_get_stream(rh1, &stream1)));
    // Destroy parent handle BEFORE reading from stream1!
    loon_segment_reader_destroy(rh1);

    auto imported = arrow::ImportRecordBatchReader(&stream1);
    ASSERT_TRUE(imported.ok()) << imported.status();
    int64_t total = 0;
    std::shared_ptr<arrow::RecordBatch> rb;
    while (true) {
      ASSERT_TRUE((*imported)->ReadNext(&rb).ok());
      if (!rb)
        break;
      ASSERT_TRUE(rb->ValidateFull().ok());
      EXPECT_EQ(rb->column(1)->type_id(), arrow::Type::STRING);
      EXPECT_EQ(rb->column(2)->type_id(), arrow::Type::BINARY);
      total += rb->num_rows();
    }
    EXPECT_EQ(total, 10);
  }

  // 3b. Filtered stream with real non-LOB predicate on single-CG Vortex on independent parent handle #2.
  {
    LoonSegmentReaderHandle rh2 = 0;
    ArrowSchema rs2{};
    ASSERT_TRUE(arrow::ExportSchema(*schema, &rs2).ok());
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_reader_open_with_keyretriever(
        seg_path.c_str(), version, manifest_size, &rs2, nullptr, 0, &r_cfg, &r_props, TestSegmentCKeyRetriever, &rh2)));
    if (rs2.release)
      rs2.release(&rs2);

    ArrowArrayStream stream2{};
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_reader_get_filtered_stream(rh2, "id >= 7", &stream2)));
    // Destroy parent handle #2 BEFORE reading from stream2!
    loon_segment_reader_destroy(rh2);

    auto imported = arrow::ImportRecordBatchReader(&stream2);
    ASSERT_TRUE(imported.ok()) << imported.status();
    int64_t total = 0;
    std::shared_ptr<arrow::RecordBatch> rb;
    while (true) {
      ASSERT_TRUE((*imported)->ReadNext(&rb).ok());
      if (!rb)
        break;
      ASSERT_TRUE(rb->ValidateFull().ok());
      EXPECT_EQ(rb->column(1)->type_id(), arrow::Type::STRING);
      EXPECT_EQ(rb->column(2)->type_id(), arrow::Type::BINARY);
      total += rb->num_rows();
    }
    EXPECT_EQ(total, 3);
  }

  loon_properties_free(&w_props);
  loon_properties_free(&r_props);
}

TEST(FFISegmentEncryptionTest, CompactionPartialRewriteKeyRotationAndPoisonedArrayRelease) {
  auto dir_res = arrow::internal::TemporaryDir::Make("ffi-seg-enc-rewrite-");
  ASSERT_TRUE(dir_res.ok()) << dir_res.status();
  const std::string root = (*dir_res)->path().ToString();

  const std::string k1_b64 = arrow::util::base64_encode(MakeRawKey(16, 0x31));
  const std::string k2_b64 = arrow::util::base64_encode(MakeRawKey(24, 0x32));
  const std::string k3_b64 = arrow::util::base64_encode(MakeRawKey(32, 0x33));
  g_b64_keys.clear();
  g_b64_keys["rot-k1"] = k1_b64;
  g_b64_keys["rot-k2"] = k2_b64;
  g_b64_keys["rot-k3"] = k3_b64;

  // Schema with 2 LOB columns: col 101 (TEXT, rewritten), col 102 (BINARY, normal non-rewrite).
  auto schema = arrow::schema({
      arrow::field("id", arrow::int64(), false,
                   arrow::key_value_metadata({milvus_storage::ARROW_FIELD_ID_KEY}, {"100"})),
      arrow::field("text_col", arrow::utf8(), true,
                   arrow::key_value_metadata({milvus_storage::ARROW_FIELD_ID_KEY}, {"101"})),
      arrow::field("bin_col", arrow::binary(), true,
                   arrow::key_value_metadata({milvus_storage::ARROW_FIELD_ID_KEY}, {"102"})),
  });

  const std::string src_seg = "src_seg_k1";
  const std::string dst_seg = "dst_seg_k3";
  const std::string lob_text_path = "shared_lobs/101";
  const std::string lob_bin_path = "shared_lobs/102";

  LoonProperties k1_props{};
  LoonProperties k3_props{};
  LoonProperties rd_props{};
  const char* enc_keys[] = {"fs.storage_type",   "fs.root_path",   "writer.policy",   "writer.format",
                            "writer.enc.enable", "writer.enc.key", "writer.enc.meta", "writer.enc.algorithm"};
  const char* k1_vals[] = {"local", root.c_str(), "single", "vortex", "true", k1_b64.c_str(), "rot-k1", "AES_GCM_V1"};
  const char* k3_vals[] = {"local", root.c_str(), "single", "vortex", "true", k3_b64.c_str(), "rot-k3", "AES_GCM_V1"};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_properties_create(enc_keys, k1_vals, 8, &k1_props)));
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_properties_create(enc_keys, k3_vals, 8, &k3_props)));
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_properties_create(enc_keys, k3_vals, 4, &rd_props)));

  // Step 1: Write source segment under K1.
  LoonLobColumnConfig src_lobs[2]{};
  src_lobs[0].field_id = 101;
  src_lobs[0].lob_base_path = lob_text_path.c_str();
  src_lobs[0].inline_threshold = 16;
  src_lobs[0].max_lob_file_bytes = 1024 * 1024;
  src_lobs[0].flush_threshold_bytes = 64 * 1024;
  src_lobs[1].field_id = 102;
  src_lobs[1].lob_base_path = lob_bin_path.c_str();
  src_lobs[1].inline_threshold = 16;
  src_lobs[1].max_lob_file_bytes = 1024 * 1024;
  src_lobs[1].flush_threshold_bytes = 64 * 1024;

  LoonSegmentWriterConfig src_wcfg{};
  src_wcfg.segment_path = src_seg.c_str();
  src_wcfg.lob_columns = src_lobs;
  src_wcfg.num_lob_columns = 2;

  ArrowSchema c_schema{};
  ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
  LoonSegmentWriterHandle src_wh = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_new(&c_schema, &src_wcfg, &k1_props, &src_wh)));
  if (c_schema.release)
    c_schema.release(&c_schema);

  arrow::Int64Builder id_b;
  arrow::StringBuilder text_b;
  arrow::BinaryBuilder bin_b;
  for (int64_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(id_b.Append(i).ok());
    ASSERT_TRUE(text_b.Append(i % 2 == 0 ? "inline_k1" : std::string(40, 'A' + static_cast<char>(i))).ok());
    std::string raw_bin(32, static_cast<char>(0xfe));
    raw_bin[0] = '\0';
    ASSERT_TRUE(bin_b.Append(raw_bin).ok());
  }
  auto src_batch = arrow::RecordBatch::Make(
      schema, 4, {id_b.Finish().ValueOrDie(), text_b.Finish().ValueOrDie(), bin_b.Finish().ValueOrDie()});
  ArrowArray src_arr{};
  ASSERT_TRUE(arrow::ExportRecordBatch(*src_batch, &src_arr).ok());
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_write(src_wh, &src_arr)));
  LoonSegmentWriteOutput src_out{};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_close(src_wh, &src_out)));

  LoonTransactionHandle src_txn = 0;
  int64_t src_ver = 0;
  int64_t src_msize = -1;
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(
      loon_transaction_open(src_seg.c_str(), &rd_props, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &src_txn)));
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_append_files(src_txn, src_out.column_groups)));
  for (size_t i = 0; i < src_out.num_lob_files; ++i) {
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_add_lob_file(src_txn, &src_out.lob_files[i])));
  }
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_commit(src_txn, &src_ver, &src_msize)));
  loon_transaction_destroy(src_txn);
  loon_segment_writer_destroy(src_wh);
  loon_segment_write_output_free(&src_out);
  loon_column_groups_destroy(src_out.column_groups);

  // Step 2: Read raw LOB references from source segment via GetChunkReader (col 101 is binary LOB references).
  LoonSegmentReaderConfig src_rcfg{};
  src_rcfg.lob_columns = src_lobs;
  src_rcfg.num_lob_columns = 2;
  LoonSegmentReaderHandle src_rh = 0;
  ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
  ASSERT_NO_FATAL_FAILURE(
      AssertFfiOk(loon_segment_reader_open_with_keyretriever(src_seg.c_str(), src_ver, src_msize, &c_schema, nullptr, 0,
                                                             &src_rcfg, &rd_props, TestSegmentCKeyRetriever, &src_rh)));
  if (c_schema.release)
    c_schema.release(&c_schema);

  LoonChunkReaderHandle cr = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_reader_get_chunk_reader(src_rh, 0, nullptr, 0, &cr)));
  ArrowArray raw_chunk_arr{};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_get_chunk(cr, 0, &raw_chunk_arr, nullptr)));
  loon_chunk_reader_destroy(cr);
  loon_segment_reader_destroy(src_rh);

  auto storage_schema = arrow::schema({
      schema->field(0),
      arrow::field("text_col", arrow::binary(), true, schema->field(1)->metadata()->Copy()),
      arrow::field("bin_col", arrow::binary(), true, schema->field(2)->metadata()->Copy()),
  });
  auto raw_batch = arrow::ImportRecordBatch(&raw_chunk_arr, storage_schema).ValueOrDie();

  // Build mixed input batch matching GetInputSchema(): col 101 is binary LOB refs (rewrite_mode=true),
  // col 102 is raw binary payload (rewrite_mode=false).
  auto rewrite_batch =
      arrow::RecordBatch::Make(storage_schema, 4, {raw_batch->column(0), raw_batch->column(1), src_batch->column(2)});

  // Step 3: Rewrite into destination segment under K3 via loon_segment_writer_new_with_keyretriever.
  LoonLobColumnConfig dst_lobs[2] = {src_lobs[0], src_lobs[1]};
  dst_lobs[0].rewrite_mode = true;
  dst_lobs[1].rewrite_mode = false;
  LoonSegmentWriterConfig dst_wcfg{};
  dst_wcfg.segment_path = dst_seg.c_str();
  dst_wcfg.lob_columns = dst_lobs;
  dst_wcfg.num_lob_columns = 2;

  ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
  LoonSegmentWriterHandle dst_wh = 0;
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(
      loon_segment_writer_new_with_keyretriever(&c_schema, &dst_wcfg, &k3_props, TestSegmentCKeyRetriever, &dst_wh)));
  if (c_schema.release)
    c_schema.release(&c_schema);

  ArrowArray rw_arr{};
  ASSERT_TRUE(arrow::ExportRecordBatch(*rewrite_batch, &rw_arr).ok());
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_write(dst_wh, &rw_arr)));
  LoonSegmentWriteOutput dst_out{};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_close(dst_wh, &dst_out)));

  LoonTransactionHandle dst_txn = 0;
  int64_t dst_ver = 0;
  int64_t dst_msize = -1;
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(
      loon_transaction_open(dst_seg.c_str(), &rd_props, -1, -1, LOON_TRANSACTION_RESOLVE_FAIL, 1, &dst_txn)));
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_append_files(dst_txn, dst_out.column_groups)));
  for (size_t i = 0; i < dst_out.num_lob_files; ++i) {
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_add_lob_file(dst_txn, &dst_out.lob_files[i])));
  }
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_transaction_commit(dst_txn, &dst_ver, &dst_msize)));
  loon_transaction_destroy(dst_txn);
  loon_segment_writer_destroy(dst_wh);
  loon_segment_write_output_free(&dst_out);
  loon_column_groups_destroy(dst_out.column_groups);

  // Step 4: Remove K1 from g_b64_keys; destination segment MUST be completely readable with ONLY K3!
  g_b64_keys.erase("rot-k1");
  LoonSegmentReaderHandle dst_rh = 0;
  ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
  ASSERT_NO_FATAL_FAILURE(
      AssertFfiOk(loon_segment_reader_open_with_keyretriever(dst_seg.c_str(), dst_ver, dst_msize, &c_schema, nullptr, 0,
                                                             &src_rcfg, &rd_props, TestSegmentCKeyRetriever, &dst_rh)));
  if (c_schema.release)
    c_schema.release(&c_schema);

  ArrowArrayStream dst_stream{};
  ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_reader_get_stream(dst_rh, &dst_stream)));
  loon_segment_reader_destroy(dst_rh);
  auto dst_reader = arrow::ImportRecordBatchReader(&dst_stream).ValueOrDie();
  std::shared_ptr<arrow::RecordBatch> actual;
  ASSERT_TRUE(dst_reader->ReadNext(&actual).ok());
  ASSERT_NE(actual, nullptr);
  ASSERT_TRUE(actual->ValidateFull().ok());
  EXPECT_TRUE(actual->Equals(*src_batch));

  // Step 5: Verify poisoned writer (KMS failure during rewrite) releases subsequent ArrowArray* cleanly!
  {
    ASSERT_TRUE(arrow::ExportSchema(*schema, &c_schema).ok());
    LoonSegmentWriterHandle poison_wh = 0;
    LoonSegmentWriterConfig poison_wcfg = dst_wcfg;
    const std::string poison_seg = "poison_seg_ffi";
    poison_wcfg.segment_path = poison_seg.c_str();
    // rot-k1 was erased from g_b64_keys, so rewriting K1 refs fails KMS!
    ASSERT_NO_FATAL_FAILURE(AssertFfiOk(loon_segment_writer_new_with_keyretriever(
        &c_schema, &poison_wcfg, &k3_props, TestSegmentCKeyRetriever, &poison_wh)));
    if (c_schema.release)
      c_schema.release(&c_schema);

    ArrowArray fail_arr{};
    ASSERT_TRUE(arrow::ExportRecordBatch(*rewrite_batch, &fail_arr).ok());
    auto fail_rc = loon_segment_writer_write(poison_wh, &fail_arr);
    EXPECT_FALSE(loon_ffi_is_success(&fail_rc));
    loon_ffi_free_result(&fail_rc);

    // Next write to already-poisoned writer must fail AND release input ArrowArray*!
    ArrowArray second_arr{};
    ASSERT_TRUE(arrow::ExportRecordBatch(*rewrite_batch, &second_arr).ok());
    std::atomic<int> released{0};
    auto* tracker = new TrackingArrayRelease{second_arr.release, second_arr.private_data, &released};
    second_arr.release = TrackedRelease;
    second_arr.private_data = tracker;
    auto second_rc = loon_segment_writer_write(poison_wh, &second_arr);
    EXPECT_FALSE(loon_ffi_is_success(&second_rc));
    loon_ffi_free_result(&second_rc);
    EXPECT_EQ(released.load(), 1);

    LoonSegmentWriteOutput bad_out{};
    auto close_rc = loon_segment_writer_close(poison_wh, &bad_out);
    EXPECT_FALSE(loon_ffi_is_success(&close_rc));
    loon_ffi_free_result(&close_rc);
    loon_segment_writer_destroy(poison_wh);
  }

  loon_properties_free(&k1_props);
  loon_properties_free(&k3_props);
  loon_properties_free(&rd_props);
}
