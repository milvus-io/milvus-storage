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
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>
#include <arrow/c/bridge.h>
#include <arrow/type.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/record_batch.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <parquet/column_reader.h>
#include <parquet/encryption/encryption.h>
#include <parquet/exception.h>
#include <parquet/file_reader.h>
#include <parquet/metadata.h>

#include "ffi/key_retriever.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/ffi_internal/ffi_error_code.h"

namespace {
struct WriterResources {
  LoonProperties props{};
  LoonProperties read_props{};
  ArrowSchema schema{};
  ArrowArray array{};
  LoonWriterHandle writer = 0;
  LoonColumnGroups* groups = nullptr;
  ~WriterResources() {
    loon_column_groups_destroy(groups);
    loon_writer_destroy(writer);
    if (array.release)
      array.release(&array);
    if (schema.release)
      schema.release(&schema);
    loon_properties_free(&props);
    loon_properties_free(&read_props);
  }
};

struct ReaderResources {
  ArrowSchema schema{};
  ArrowArrayStream stream{};
  LoonReaderHandle reader = 0;
  ~ReaderResources() {
    if (stream.release)
      stream.release(&stream);
    loon_reader_destroy(reader);
    if (schema.release)
      schema.release(&schema);
  }
};

std::optional<std::string> callback_key;
std::atomic<int> callback_calls{0};

int RetrieveRawKey(void* /*ctx*/, const uint8_t* meta, size_t meta_len, uint8_t** out_key, size_t* out_len) {
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(meta), meta_len), "key-id");
  ++callback_calls;
  if (!callback_key) {
    return 1;
  }
  auto* buf = new uint8_t[callback_key->size()];
  if (!callback_key->empty()) {
    std::memcpy(buf, callback_key->data(), callback_key->size());
  }
  *out_key = buf;
  *out_len = callback_key->size();
  return 0;
}

void FreeRawKey(void* /*ctx*/, uint8_t* key, size_t /*len*/) { delete[] key; }

LoonKeyRetriever MakeTestKeyRetriever() {
  LoonKeyRetriever desc{};
  desc.retrieve = RetrieveRawKey;
  desc.free_key = FreeRawKey;
  return desc;
}

void AssertSuccess(LoonFFIResult result) {
  const bool success = loon_ffi_is_success(&result);
  const std::string message = result.message ? result.message : "";
  loon_ffi_free_result(&result);
  ASSERT_TRUE(success) << message;
}
}  // namespace

class FFIParquetWriterBackend : public ::testing::TestWithParam<const char*> {};
INSTANTIATE_TEST_SUITE_P(Backend, FFIParquetWriterBackend, ::testing::Values("", "cpp", "rust"));

TEST_P(FFIParquetWriterBackend, Base64KeyWritesParquetReadableWithOriginalBinaryKey) {
  const std::string backend = GetParam();
  for (size_t key_size : {16, 24, 32}) {
    if (backend == "rust" && key_size == 24)
      continue;
    std::vector<size_t> nul_offsets{0, key_size / 2, key_size - 1};
    if (key_size == 32) {
      nul_offsets.push_back(24);
    }
    for (size_t offset : nul_offsets) {
      SCOPED_TRACE(key_size);
      SCOPED_TRACE(offset);
      std::string key(key_size, '\xff');
      key[offset] = '\0';
      const auto encoded = arrow::util::base64_encode(key);
      auto dir_result = arrow::internal::TemporaryDir::Make("loon-binary-key-");
      ASSERT_TRUE(dir_result.ok()) << dir_result.status();
      auto dir = std::move(dir_result).ValueOrDie();
      const auto root = dir->path().ToString();
      WriterResources r;
      const char* names[] = {"fs.storage_type",
                             "fs.root_path",
                             "writer.policy",
                             "writer.format",
                             "writer.enc.enable",
                             "writer.enc.key",
                             "writer.enc.meta",
                             "reader.metadata_cache.enable",
                             loon_properties_writer_parquet_backend};
      const char* values[] = {"local",         root.c_str(), "single", "parquet",      "true",
                              encoded.c_str(), "key-id",     "false",  backend.c_str()};
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, backend.empty() ? 8 : 9, &r.props)));

      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, 8, &r.read_props)));

      const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
      arrow::Int64Builder builder;
      ASSERT_TRUE(builder.AppendValues({0, 17, 511}).ok());
      auto array_result = builder.Finish();
      ASSERT_TRUE(array_result.ok());
      auto batch = arrow::RecordBatch::Make(schema, 3, {array_result.ValueOrDie()});
      ASSERT_TRUE(arrow::ExportSchema(*schema, &r.schema).ok());
      ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &r.array).ok());
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &r.schema, &r.props, &r.writer)));
      ASSERT_NE(r.writer, 0);
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_write(r.writer, &r.array)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_close(r.writer, nullptr, nullptr, 0, &r.groups)));
      ASSERT_NE(r.groups, nullptr);
      ASSERT_EQ(r.groups->num_of_column_groups, 1);
      const auto& group = r.groups->column_group_array[0];
      ASSERT_EQ(group.num_of_files, 1);

      // Bypass Loon and its Base64 decoder when reading: the original binary
      // key must decrypt both the footer and the actual column values.
      parquet::ReaderProperties reader_props;
      reader_props.file_decryption_properties(parquet::FileDecryptionProperties::Builder().footer_key(key)->build());
      auto reader = parquet::ParquetFileReader::OpenFile(root + group.files[0].path, false, reader_props);
      ASSERT_EQ(reader->metadata()->num_rows(), 3);
      auto column = std::static_pointer_cast<parquet::Int64Reader>(reader->RowGroup(0)->Column(0));
      int64_t actual[3]{};
      int64_t count = 0;
      ASSERT_EQ(column->ReadBatch(3, nullptr, nullptr, actual, &count), 3);
      ASSERT_EQ(count, 3);
      EXPECT_EQ(std::vector<int64_t>(actual, actual + 3), (std::vector<int64_t>{0, 17, 511}));

      // Exercise the public C reader too: its callback returns raw key bytes
      // directly (no Base64), matching the independent Parquet reader above.
      ReaderResources rr;
      ASSERT_TRUE(arrow::ExportSchema(*schema, &rr.schema).ok());
      ASSERT_NO_FATAL_FAILURE(
          AssertSuccess(loon_reader_new(r.groups, &rr.schema, nullptr, 0, &r.read_props, &rr.reader)));
      callback_key = key;
      callback_calls = 0;
      const auto desc = MakeTestKeyRetriever();
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_reader_set_keyretriever(rr.reader, &desc)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_get_record_batch_reader(rr.reader, nullptr, &rr.stream)));
      auto stream_result = arrow::ImportRecordBatchReader(&rr.stream);
      ASSERT_TRUE(stream_result.ok()) << stream_result.status();
      auto batch_reader = std::move(stream_result).ValueOrDie();
      std::shared_ptr<arrow::RecordBatch> actual_batch;
      ASSERT_TRUE(batch_reader->ReadNext(&actual_batch).ok());
      ASSERT_NE(actual_batch, nullptr);
      EXPECT_TRUE(actual_batch->Equals(*batch));
      EXPECT_GT(callback_calls.load(), 0);
      ASSERT_TRUE(batch_reader->ReadNext(&actual_batch).ok());
      EXPECT_EQ(actual_batch, nullptr);

      if (key_size == 32 && offset == 24) {
        const std::vector<std::optional<std::string>> invalid_keys{
            std::nullopt,           "", "invalid-aes-key!", std::string(15, '\x01'), std::string(33, '\x01'),
            std::string(32, '\x42')};
        for (size_t i = 0; i < invalid_keys.size(); ++i) {
          SCOPED_TRACE(i);
          ReaderResources invalid_reader;
          ASSERT_TRUE(arrow::ExportSchema(*schema, &invalid_reader.schema).ok());
          ASSERT_NO_FATAL_FAILURE(AssertSuccess(
              loon_reader_new(r.groups, &invalid_reader.schema, nullptr, 0, &r.read_props, &invalid_reader.reader)));
          callback_key = invalid_keys[i];
          callback_calls = 0;
          ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_reader_set_keyretriever(invalid_reader.reader, &desc)));
          auto result = loon_get_record_batch_reader(invalid_reader.reader, nullptr, &invalid_reader.stream);
          EXPECT_FALSE(loon_ffi_is_success(&result));
          EXPECT_GT(callback_calls.load(), 0);
          if (!loon_ffi_is_success(&result) && callback_key && !callback_key->empty()) {
            EXPECT_EQ(std::string(loon_ffi_get_errmsg(&result)).find(*callback_key), std::string::npos);
          }
          loon_ffi_free_result(&result);
        }
      }

      // These prefixes are valid AES lengths, which let the old C-string
      // truncation bug silently write data with the wrong key.
      if (key_size == 32 && (offset == 16 || offset == 24)) {
        parquet::ReaderProperties truncated_key_props;
        truncated_key_props.file_decryption_properties(
            parquet::FileDecryptionProperties::Builder().footer_key(key.substr(0, offset))->build());
        EXPECT_THROW(parquet::ParquetFileReader::OpenFile(root + group.files[0].path, false, truncated_key_props),
                     parquet::ParquetException);
      }
    }
  }
}

TEST(FFIWriterEncryption, RejectsMalformedOrInvalidLengthBase64Key) {
  // Includes input whose valid prefix decodes to an AES key: accepting that
  // prefix would silently write with a different key than the supplied text.
  const char* invalid_keys[] = {"",
                                "not-base64!",
                                "YQ==",
                                "Zm9vdGVyX2tleV8xNkJfXw==trailing",
                                "Zm9vdGVyX2tleV8xNkJfXw",
                                "Zm9vdGVyX2tleV8xNkJfXx=="};
  for (size_t i = 0; i < sizeof(invalid_keys) / sizeof(invalid_keys[0]); ++i) {
    SCOPED_TRACE(i);
    auto dir_result = arrow::internal::TemporaryDir::Make("loon-invalid-key-");
    ASSERT_TRUE(dir_result.ok()) << dir_result.status();
    auto dir = std::move(dir_result).ValueOrDie();
    const auto root = dir->path().ToString();
    WriterResources r;
    const char* keys[] = {"fs.storage_type", "fs.root_path",      "writer.policy",
                          "writer.format",   "writer.enc.enable", "writer.enc.key"};
    const char* values[] = {"local", root.c_str(), "single", "parquet", "true", invalid_keys[i]};
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(keys, values, 6, &r.props)));

    const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
    arrow::Int64Builder builder;
    ASSERT_TRUE(builder.Append(7).ok());
    auto array_result = builder.Finish();
    ASSERT_TRUE(array_result.ok());
    auto batch = arrow::RecordBatch::Make(schema, 1, {array_result.ValueOrDie()});
    ASSERT_TRUE(arrow::ExportSchema(*schema, &r.schema).ok());
    ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &r.array).ok());
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &r.schema, &r.props, &r.writer)));

    // Keys are checked where the Parquet writer consumes them, which may be
    // deferred until close by the writer's buffering policy.
    auto result = loon_writer_write(r.writer, &r.array);
    if (loon_ffi_is_success(&result)) {
      loon_ffi_free_result(&result);
      result = loon_writer_close(r.writer, nullptr, nullptr, 0, &r.groups);
    }
    EXPECT_EQ(result.err_code, LOON_ARROW_ERROR);
    if (!loon_ffi_is_success(&result)) {
      EXPECT_NE(std::string(loon_ffi_get_errmsg(&result)).find("writer.enc.key"), std::string::npos);
      if (invalid_keys[i][0] != '\0') {
        EXPECT_EQ(std::string(loon_ffi_get_errmsg(&result)).find(invalid_keys[i]), std::string::npos);
      }
    }
    loon_ffi_free_result(&result);
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
      EXPECT_NE(entry.path().extension(), ".parquet");
    }
  }
}

TEST(FFIVortexEncryption, Base64KeyRoundtripAndRejections) {
  const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  arrow::Int64Builder builder;
  ASSERT_TRUE(builder.AppendValues({10, 20, 30}).ok());
  auto batch = arrow::RecordBatch::Make(schema, 3, {builder.Finish().ValueOrDie()});

  for (const char* alg : {"AES_GCM_V1", "AES_GCM_CTR_V1"}) {
    for (size_t key_size : {16, 24, 32}) {
      std::string key(key_size, '\xee');
      key[0] = '\0';
      key[key_size / 2] = '\0';
      const auto encoded = arrow::util::base64_encode(key);
      auto dir = arrow::internal::TemporaryDir::Make("loon-vortex-key-").ValueOrDie();
      const auto root = dir->path().ToString();

      WriterResources r;
      const char* names[] = {"fs.storage_type",   "fs.root_path",   "writer.policy",   "writer.format",
                             "writer.enc.enable", "writer.enc.key", "writer.enc.meta", "writer.enc.algorithm"};
      const char* values[] = {"local", root.c_str(), "single", "vortex", "true", encoded.c_str(), "key-id", alg};
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, 8, &r.props)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, 4, &r.read_props)));
      ASSERT_TRUE(arrow::ExportSchema(*schema, &r.schema).ok());
      ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &r.array).ok());
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &r.schema, &r.props, &r.writer)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_write(r.writer, &r.array)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_close(r.writer, nullptr, nullptr, 0, &r.groups)));

      ReaderResources rr;
      ASSERT_TRUE(arrow::ExportSchema(*schema, &rr.schema).ok());
      ASSERT_NO_FATAL_FAILURE(
          AssertSuccess(loon_reader_new(r.groups, &rr.schema, nullptr, 0, &r.read_props, &rr.reader)));
      callback_key = key;
      callback_calls = 0;
      const auto desc = MakeTestKeyRetriever();
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_reader_set_keyretriever(rr.reader, &desc)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_get_record_batch_reader(rr.reader, nullptr, &rr.stream)));
      auto reader = arrow::ImportRecordBatchReader(&rr.stream).ValueOrDie();
      std::shared_ptr<arrow::RecordBatch> actual;
      ASSERT_TRUE(reader->ReadNext(&actual).ok());
      EXPECT_TRUE(actual && actual->Equals(*batch));
      EXPECT_GT(callback_calls.load(), 0);

      if (key_size == 32) {
        ReaderResources bad;
        ASSERT_TRUE(arrow::ExportSchema(*schema, &bad.schema).ok());
        ASSERT_NO_FATAL_FAILURE(
            AssertSuccess(loon_reader_new(r.groups, &bad.schema, nullptr, 0, &r.read_props, &bad.reader)));
        auto res = loon_get_record_batch_reader(bad.reader, nullptr, &bad.stream);
        EXPECT_FALSE(loon_ffi_is_success(&res));
        loon_ffi_free_result(&res);
      }
    }
  }

  for (const auto& [bad_key, alg] : std::vector<std::pair<const char*, const char*>>{
           {"not-base64!", "AES_GCM_V1"}, {"not-base64!", "AES_GCM_CTR_V1"}}) {
    auto dir = arrow::internal::TemporaryDir::Make("loon-vortex-invalid-").ValueOrDie();
    const auto root = dir->path().ToString();
    WriterResources r;
    const char* keys[] = {"fs.storage_type",   "fs.root_path",   "writer.policy",       "writer.format",
                          "writer.enc.enable", "writer.enc.key", "writer.enc.algorithm"};
    const char* values[] = {"local", root.c_str(), "single", "vortex", "true", bad_key, alg};
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(keys, values, 7, &r.props)));
    ASSERT_TRUE(arrow::ExportSchema(*schema, &r.schema).ok());
    ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &r.array).ok());
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &r.schema, &r.props, &r.writer)));
    auto res = loon_writer_write(r.writer, &r.array);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    EXPECT_EQ(std::string(loon_ffi_get_errmsg(&res)).find(bad_key), std::string::npos);
    loon_ffi_free_result(&res);
  }
}

TEST(FFIKeyRetriever, ConcurrentLockFreeBinaryMetaAndOwnership) {
  constexpr int kThreads = 4;
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    int in_flight = 0, max_in_flight = 0;
    bool all_overlapped = false;
    std::atomic<bool> timed_out{false}, meta_mismatch{false};
    std::atomic<int> retrieve_ok{0}, retrieve_miss{0}, free_calls{0}, release_calls{0};
  } state;

  LoonKeyRetriever desc{
      &state,
      [](void* raw_ctx, const uint8_t* meta, size_t meta_len, uint8_t** out_key, size_t* out_len) -> int {
        auto* s = static_cast<State*>(raw_ctx);
        if (meta_len == 4 && meta[0] == 'm' && meta[1] == '\0' && meta[2] == 'k') {
          {
            std::unique_lock<std::mutex> lock(s->mu);
            s->max_in_flight = std::max(s->max_in_flight, ++s->in_flight);
            if (s->in_flight == kThreads) {
              s->all_overlapped = true;
              s->cv.notify_all();
            } else if (!s->cv.wait_for(lock, std::chrono::seconds(5), [&] { return s->all_overlapped; })) {
              s->timed_out = true;
            }
            --s->in_flight;
          }
          auto* buf = new uint8_t[32];
          std::fill(buf, buf + 32, meta[3]);
          buf[0] = buf[16] = 0;
          *out_key = buf;
          *out_len = 32;
          ++s->retrieve_ok;
          return 0;
        }
        if (std::string_view(reinterpret_cast<const char*>(meta), meta_len) == "none") {
          ++s->retrieve_miss;
          return 1;
        }
        s->meta_mismatch = true;
        return 1;
      },
      [](void* raw_ctx, uint8_t* key, size_t len) {
        EXPECT_EQ(len, 32U);
        delete[] key;
        ++static_cast<State*>(raw_ctx)->free_calls;
      },
      [](void* raw_ctx) { ++static_cast<State*>(raw_ctx)->release_calls; },
  };

  {
    auto reg = milvus_storage::WrapCKeyRetriever(desc);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
      threads.emplace_back([reg, i] {
        std::string meta("m\0k", 3);
        meta.push_back(static_cast<char>('A' + i));
        std::string expected(32, static_cast<char>('A' + i));
        expected[0] = expected[16] = '\0';
        EXPECT_EQ(reg(meta), expected);
      });
    }
    for (auto& t : threads) t.join();
    EXPECT_FALSE(state.timed_out.load());
    EXPECT_EQ(state.max_in_flight, kThreads);
    EXPECT_EQ(reg("none"), "");
    EXPECT_EQ(state.release_calls.load(), 0);
  }
  EXPECT_FALSE(state.meta_mismatch.load());
  EXPECT_EQ(state.retrieve_ok.load(), kThreads);
  EXPECT_EQ(state.retrieve_miss.load(), 1);
  EXPECT_EQ(state.free_calls.load(), kThreads);
  EXPECT_EQ(state.release_calls.load(), 1);
}

TEST(FFIKeyRetriever, ReaderRoundtripSurvivesParentDestroyAndValidation) {
  const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
  arrow::Int64Builder builder;
  ASSERT_TRUE(builder.AppendValues({100, 200, 300}).ok());
  auto batch = arrow::RecordBatch::Make(schema, 3, {builder.Finish().ValueOrDie()});

  std::string raw_key(32, '\xab');
  raw_key[0] = raw_key[15] = '\0';
  const auto encoded = arrow::util::base64_encode(raw_key);
  auto dir = arrow::internal::TemporaryDir::Make("loon-kr-").ValueOrDie();
  const auto root = dir->path().ToString();

  WriterResources wr;
  const char* names[] = {"fs.storage_type",   "fs.root_path",   "writer.policy",   "writer.format",
                         "writer.enc.enable", "writer.enc.key", "writer.enc.meta", "writer.enc.algorithm"};
  const char* values[] = {"local", root.c_str(), "single", "vortex", "true", encoded.c_str(), "kr-meta", "AES_GCM_V1"};
  ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, 8, &wr.props)));
  const char* rnames[] = {"fs.storage_type", "fs.root_path", "reader.metadata_cache.enable"};
  const char* rvalues[] = {"local", root.c_str(), "false"};
  ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(rnames, rvalues, 3, &wr.read_props)));
  ASSERT_TRUE(arrow::ExportSchema(*schema, &wr.schema).ok());
  ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &wr.array).ok());
  ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &wr.schema, &wr.props, &wr.writer)));
  ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_write(wr.writer, &wr.array)));
  ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_close(wr.writer, nullptr, nullptr, 0, &wr.groups)));

  struct Ctx {
    std::string key;
    std::atomic<int> retrieve_calls{0}, free_calls{0}, release_calls{0};
    LoonKeyRetriever Desc() {
      return {
          this,
          [](void* p, const uint8_t* m, size_t n, uint8_t** k, size_t* l) -> int {
            auto* c = static_cast<Ctx*>(p);
            ++c->retrieve_calls;
            if (std::string_view(reinterpret_cast<const char*>(m), n) != "kr-meta")
              return 1;
            auto* buf = new uint8_t[c->key.size()];
            std::memcpy(buf, c->key.data(), c->key.size());
            *k = buf;
            *l = c->key.size();
            return 0;
          },
          [](void* p, uint8_t* k, size_t) {
            delete[] k;
            ++static_cast<Ctx*>(p)->free_calls;
          },
          [](void* p) { ++static_cast<Ctx*>(p)->release_calls; },
      };
    }
  };

  // Invalid args fail without calling release_ctx; NULL clears & releases ctx.
  {
    Ctx ctx{raw_key};
    auto desc = ctx.Desc();
    auto res = loon_reader_set_keyretriever(0, &desc);
    EXPECT_EQ(res.err_code, LOON_INVALID_ARGS);
    loon_ffi_free_result(&res);

    ReaderResources rr;
    ASSERT_TRUE(arrow::ExportSchema(*schema, &rr.schema).ok());
    ASSERT_NO_FATAL_FAILURE(
        AssertSuccess(loon_reader_new(wr.groups, &rr.schema, nullptr, 0, &wr.read_props, &rr.reader)));
    LoonKeyRetriever null_retrieve = desc;
    null_retrieve.retrieve = nullptr;
    res = loon_reader_set_keyretriever(rr.reader, &null_retrieve);
    EXPECT_EQ(res.err_code, LOON_INVALID_ARGS);
    loon_ffi_free_result(&res);
    EXPECT_EQ(ctx.release_calls.load(), 0);

    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_reader_set_keyretriever(rr.reader, &desc)));
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_reader_set_keyretriever(rr.reader, nullptr)));
    EXPECT_EQ(ctx.release_calls.load(), 1);
    res = loon_get_record_batch_reader(rr.reader, nullptr, &rr.stream);
    EXPECT_FALSE(loon_ffi_is_success(&res));
    loon_ffi_free_result(&res);
  }

  // Derived stream and chunk reader keep ctx alive after parent destroy.
  {
    Ctx ctx{raw_key};
    auto desc = ctx.Desc();
    ArrowSchema read_schema{};
    ASSERT_TRUE(arrow::ExportSchema(*schema, &read_schema).ok());
    LoonReaderHandle reader_handle = 0;
    ASSERT_NO_FATAL_FAILURE(
        AssertSuccess(loon_reader_new(wr.groups, &read_schema, nullptr, 0, &wr.read_props, &reader_handle)));
    if (read_schema.release)
      read_schema.release(&read_schema);
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_reader_set_keyretriever(reader_handle, &desc)));

    ArrowArrayStream stream{};
    LoonChunkReaderHandle chunk_reader = 0;
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_get_record_batch_reader(reader_handle, nullptr, &stream)));
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_get_chunk_reader(reader_handle, 0, nullptr, 0, &chunk_reader)));
    loon_reader_destroy(reader_handle);
    EXPECT_EQ(ctx.release_calls.load(), 0);

    {
      auto rb_reader = arrow::ImportRecordBatchReader(&stream).ValueOrDie();
      std::shared_ptr<arrow::RecordBatch> actual;
      ASSERT_TRUE(rb_reader->ReadNext(&actual).ok());
      ASSERT_TRUE(actual && actual->Equals(*batch));
    }
    EXPECT_EQ(ctx.release_calls.load(), 0);

    ArrowArray chunk_array{};
    ArrowSchema chunk_schema{};
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_get_chunk(chunk_reader, 0, &chunk_array, &chunk_schema)));
    EXPECT_TRUE(arrow::ImportRecordBatch(&chunk_array, &chunk_schema).ValueOrDie()->Equals(*batch));
    loon_chunk_reader_destroy(chunk_reader);
    EXPECT_EQ(ctx.release_calls.load(), 1);
    EXPECT_GT(ctx.retrieve_calls.load(), 0);
    EXPECT_EQ(ctx.free_calls.load(), ctx.retrieve_calls.load());
  }
}
