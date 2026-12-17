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

#include "milvus-storage/ffi_c.h"
#include "milvus-storage/format/parquet/parquet_format.h"

namespace milvus_storage::test {

using parquet::Backend;

TEST(ParquetBackendTest, DefaultsAndIndependentSelections) {
  auto props = std::make_shared<api::Properties>();
  EXPECT_EQ(parquet::GetReaderBackend(props).ValueOrDie(), Backend::Cpp);
  EXPECT_EQ(parquet::GetWriterBackend(props).ValueOrDie(), Backend::Cpp);
  EXPECT_EQ(parquet::BackendCacheKeySuffix(props), ";backend=cpp");

  for (const std::string reader : {"cpp", "rust"}) {
    for (const std::string writer : {"cpp", "rust"}) {
      SCOPED_TRACE(reader + "/" + writer);
      ASSERT_FALSE(api::SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, reader.c_str()));
      ASSERT_FALSE(api::SetValue(*props, PROPERTY_WRITER_PARQUET_BACKEND, writer.c_str()));
      EXPECT_EQ(parquet::GetReaderBackend(props).ValueOrDie(), reader == "rust" ? Backend::Rust : Backend::Cpp);
      EXPECT_EQ(parquet::GetWriterBackend(props).ValueOrDie(), writer == "rust" ? Backend::Rust : Backend::Cpp);
      EXPECT_EQ(parquet::BackendCacheKeySuffix(props), ";backend=" + reader);
    }
  }
}

TEST(ParquetBackendTest, OmittedDirectionKeepsCppDefault) {
  auto props = std::make_shared<api::Properties>();
  ASSERT_FALSE(api::SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, "rust"));
  EXPECT_EQ(parquet::GetWriterBackend(props).ValueOrDie(), Backend::Cpp);
  props->clear();
  ASSERT_FALSE(api::SetValue(*props, PROPERTY_WRITER_PARQUET_BACKEND, "rust"));
  EXPECT_EQ(parquet::GetReaderBackend(props).ValueOrDie(), Backend::Cpp);
  EXPECT_EQ(parquet::BackendCacheKeySuffix(props), ";backend=cpp");
}

TEST(ParquetBackendTest, RejectInvalidSettingsBeforeCacheLookup) {
  auto props = std::make_shared<api::Properties>();
  EXPECT_TRUE(api::SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, "auto"));
  EXPECT_TRUE(api::SetValue(*props, PROPERTY_WRITER_PARQUET_BACKEND, "auto"));
  EXPECT_TRUE(api::SetValue(*props, PROPERTY_READER_PARQUET_BACKEND, "unknown"));
  // Native callers can populate the map directly, bypassing SetValue.
  (*props)[PROPERTY_WRITER_PARQUET_BACKEND] = std::string("auto");
  EXPECT_TRUE(parquet::GetWriterBackend(props).status().IsInvalid());
  EXPECT_EQ(parquet::GetReaderBackend(props).ValueOrDie(), Backend::Cpp);
  (*props)[PROPERTY_READER_PARQUET_BACKEND] = int32_t{42};
  EXPECT_TRUE(parquet::GetReaderBackend(props).status().IsInvalid());
  EXPECT_EQ(parquet::BackendCacheKeySuffix(props), ";backend=invalid");
  (*props)[PROPERTY_READER_PARQUET_BACKEND] = std::string("auto");
  EXPECT_TRUE(parquet::GetReaderBackend(props).status().IsInvalid());
  EXPECT_EQ(parquet::BackendCacheKeySuffix(props), ";backend=invalid");
}

TEST(ParquetBackendTest, FlatPropertiesRequireConcreteBackends) {
  EXPECT_STREQ(loon_properties_reader_parquet_backend, "reader.parquet.backend");
  EXPECT_STREQ(loon_properties_writer_parquet_backend, "writer.parquet.backend");
  const char* keys[] = {loon_properties_reader_parquet_backend, loon_properties_writer_parquet_backend};
  const char* values[] = {"rust", "cpp"};
  LoonProperties flat{};
  auto result = loon_properties_create(keys, values, 2, &flat);
  ASSERT_TRUE(loon_ffi_is_success(&result));
  loon_ffi_free_result(&result);
  std::shared_ptr<const api::Properties> props;
  const auto error = api::ConvertFFIProperties(props, &flat);
  loon_properties_free(&flat);
  ASSERT_FALSE(error) << *error;
  EXPECT_EQ(parquet::GetReaderBackend(props).ValueOrDie(), Backend::Rust);
  EXPECT_EQ(parquet::GetWriterBackend(props).ValueOrDie(), Backend::Cpp);

  const auto previous = props;
  for (auto key : keys) {
    const char* invalid = "auto";
    result = loon_properties_create(&key, &invalid, 1, &flat);
    ASSERT_TRUE(loon_ffi_is_success(&result));
    loon_ffi_free_result(&result);
    EXPECT_TRUE(api::ConvertFFIProperties(props, &flat));
    loon_properties_free(&flat);
    EXPECT_EQ(props, previous);
  }
}

}  // namespace milvus_storage::test
