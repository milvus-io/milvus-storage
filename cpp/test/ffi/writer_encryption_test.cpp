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
#include <filesystem>
#include <optional>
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

const char* RetrieveEncodedKey(const char* metadata) {
  EXPECT_STREQ(metadata, "key-id");
  ++callback_calls;
  return callback_key ? callback_key->c_str() : nullptr;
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

      // Exercise the public C reader too: its callback returns Base64 text,
      // while the independent Parquet reader above receives raw key bytes.
      ReaderResources rr;
      ASSERT_TRUE(arrow::ExportSchema(*schema, &rr.schema).ok());
      ASSERT_NO_FATAL_FAILURE(
          AssertSuccess(loon_reader_new(r.groups, &rr.schema, nullptr, 0, &r.read_props, &rr.reader)));
      callback_key = encoded;
      callback_calls = 0;
      loon_reader_set_keyretriever(rr.reader, RetrieveEncodedKey);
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
            std::nullopt, "", "not-base64!", "YQ==", encoded + "trailing", encoded.substr(0, encoded.size() - 1)};
        for (size_t i = 0; i < invalid_keys.size(); ++i) {
          SCOPED_TRACE(i);
          ReaderResources invalid_reader;
          ASSERT_TRUE(arrow::ExportSchema(*schema, &invalid_reader.schema).ok());
          ASSERT_NO_FATAL_FAILURE(AssertSuccess(
              loon_reader_new(r.groups, &invalid_reader.schema, nullptr, 0, &r.read_props, &invalid_reader.reader)));
          callback_key = invalid_keys[i];
          callback_calls = 0;
          loon_reader_set_keyretriever(invalid_reader.reader, RetrieveEncodedKey);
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
  ASSERT_TRUE(loon_writer_supports_vortex_encryption());
  for (size_t key_size : {16, 24, 32}) {
    std::vector<size_t> nul_offsets{0, key_size / 2, key_size - 1};
    if (key_size == 32) {
      nul_offsets.push_back(24);
    }
    for (size_t offset : nul_offsets) {
      SCOPED_TRACE(key_size);
      SCOPED_TRACE(offset);
      std::string key(key_size, '\xee');
      key[offset] = '\0';
      const auto encoded = arrow::util::base64_encode(key);
      auto dir_result = arrow::internal::TemporaryDir::Make("loon-vortex-binary-key-");
      ASSERT_TRUE(dir_result.ok()) << dir_result.status();
      auto dir = std::move(dir_result).ValueOrDie();
      const auto root = dir->path().ToString();

      WriterResources r;
      const char* names[] = {"fs.storage_type", "fs.root_path",         "writer.policy",
                             "writer.format",   "writer.enc.enable",    "writer.enc.key",
                             "writer.enc.meta", "writer.enc.algorithm", "reader.metadata_cache.enable"};
      const char* values[] = {"local",         root.c_str(), "single",     "vortex", "true",
                              encoded.c_str(), "key-id",     "AES_GCM_V1", "true"};
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, 9, &r.props)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(names, values, 4, &r.read_props)));

      const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
      arrow::Int64Builder builder;
      ASSERT_TRUE(builder.AppendValues({10, 20, 30}).ok());
      auto array_result = builder.Finish();
      ASSERT_TRUE(array_result.ok());
      auto batch = arrow::RecordBatch::Make(schema, 3, {array_result.ValueOrDie()});
      ASSERT_TRUE(arrow::ExportSchema(*schema, &r.schema).ok());
      ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &r.array).ok());

      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &r.schema, &r.props, &r.writer)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_write(r.writer, &r.array)));
      ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_close(r.writer, nullptr, nullptr, 0, &r.groups)));
      ASSERT_NE(r.groups, nullptr);
      ASSERT_EQ(r.groups->num_of_column_groups, 1);

      // Valid C callback decrypts Vortex cleanly.
      ReaderResources rr;
      ASSERT_TRUE(arrow::ExportSchema(*schema, &rr.schema).ok());
      ASSERT_NO_FATAL_FAILURE(
          AssertSuccess(loon_reader_new(r.groups, &rr.schema, nullptr, 0, &r.read_props, &rr.reader)));
      callback_key = encoded;
      callback_calls = 0;
      loon_reader_set_keyretriever(rr.reader, RetrieveEncodedKey);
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

      // Missing key retriever must fail.
      {
        ReaderResources no_key_reader;
        ASSERT_TRUE(arrow::ExportSchema(*schema, &no_key_reader.schema).ok());
        ASSERT_NO_FATAL_FAILURE(AssertSuccess(
            loon_reader_new(r.groups, &no_key_reader.schema, nullptr, 0, &r.read_props, &no_key_reader.reader)));
        auto res = loon_get_record_batch_reader(no_key_reader.reader, nullptr, &no_key_reader.stream);
        EXPECT_FALSE(loon_ffi_is_success(&res));
        loon_ffi_free_result(&res);
      }

      // Invalid/NULL callback keys must fail without leaking key material.
      if (key_size == 32 && offset == 24) {
        const std::vector<std::optional<std::string>> invalid_keys{
            std::nullopt, "", "not-base64!", "YQ==", encoded + "trailing", encoded.substr(0, encoded.size() - 1)};
        for (size_t i = 0; i < invalid_keys.size(); ++i) {
          SCOPED_TRACE(i);
          ReaderResources invalid_reader;
          ASSERT_TRUE(arrow::ExportSchema(*schema, &invalid_reader.schema).ok());
          ASSERT_NO_FATAL_FAILURE(AssertSuccess(
              loon_reader_new(r.groups, &invalid_reader.schema, nullptr, 0, &r.read_props, &invalid_reader.reader)));
          callback_key = invalid_keys[i];
          callback_calls = 0;
          loon_reader_set_keyretriever(invalid_reader.reader, RetrieveEncodedKey);
          auto res = loon_get_record_batch_reader(invalid_reader.reader, nullptr, &invalid_reader.stream);
          EXPECT_FALSE(loon_ffi_is_success(&res));
          EXPECT_GT(callback_calls.load(), 0);
          if (!loon_ffi_is_success(&res) && callback_key && !callback_key->empty()) {
            EXPECT_EQ(std::string(loon_ffi_get_errmsg(&res)).find(*callback_key), std::string::npos);
          }
          loon_ffi_free_result(&res);
        }
      }
    }
  }
}

TEST(FFIVortexEncryption, RejectsMalformedKeyAndCtrWithoutCreatingFiles) {
  struct Case {
    const char* key;
    const char* alg;
  };
  const Case cases[] = {
      {"", "AES_GCM_V1"},
      {"not-base64!", "AES_GCM_V1"},
      {"YQ==", "AES_GCM_V1"},
      {"Zm9vdGVyX2tleV8xNkJfXw==trailing", "AES_GCM_V1"},
      {"Zm9vdGVyX2tleV8xNkJfXw==", "AES_GCM_CTR_V1"},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    SCOPED_TRACE(i);
    auto dir_result = arrow::internal::TemporaryDir::Make("loon-vortex-invalid-");
    ASSERT_TRUE(dir_result.ok()) << dir_result.status();
    auto dir = std::move(dir_result).ValueOrDie();
    const auto root = dir->path().ToString();

    WriterResources r;
    const char* keys[] = {"fs.storage_type",   "fs.root_path",   "writer.policy",       "writer.format",
                          "writer.enc.enable", "writer.enc.key", "writer.enc.algorithm"};
    const char* values[] = {"local", root.c_str(), "single", "vortex", "true", cases[i].key, cases[i].alg};
    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_properties_create(keys, values, 7, &r.props)));

    const auto schema = arrow::schema({arrow::field("id", arrow::int64(), false)});
    arrow::Int64Builder builder;
    ASSERT_TRUE(builder.Append(7).ok());
    auto array_result = builder.Finish();
    ASSERT_TRUE(array_result.ok());
    auto batch = arrow::RecordBatch::Make(schema, 1, {array_result.ValueOrDie()});
    ASSERT_TRUE(arrow::ExportSchema(*schema, &r.schema).ok());
    ASSERT_TRUE(arrow::ExportRecordBatch(*batch, &r.array).ok());

    ASSERT_NO_FATAL_FAILURE(AssertSuccess(loon_writer_new("data", &r.schema, &r.props, &r.writer)));
    auto result = loon_writer_write(r.writer, &r.array);
    if (loon_ffi_is_success(&result)) {
      loon_ffi_free_result(&result);
      result = loon_writer_close(r.writer, nullptr, nullptr, 0, &r.groups);
    }
    EXPECT_FALSE(loon_ffi_is_success(&result));
    if (!loon_ffi_is_success(&result) && cases[i].key[0] != '\0') {
      EXPECT_EQ(std::string(loon_ffi_get_errmsg(&result)).find(cases[i].key), std::string::npos);
    }
    loon_ffi_free_result(&result);
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
      EXPECT_NE(entry.path().extension(), ".vortex");
      EXPECT_NE(entry.path().extension(), ".vx");
    }
  }
}
