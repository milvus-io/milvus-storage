

#include <memory>
#include <gtest/gtest.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/filesystem/fs.h"
#include "test_env.h"
#include <string>
#include <cstdint>
#include <optional>

using namespace milvus_storage::api;
class APIPropertiesTest : public ::testing::Test {};

namespace milvus_storage::test {

TEST_F(APIPropertiesTest, TestEnvironmentSelectsCrtMode) {
  const auto mode = GetEnvVar("TEST_ENV_S3_USE_CRT").ValueOr("true");
  api::Properties properties;
  const auto status = InitTestProperties(properties);
  if (mode != "true" && mode != "false") {
    EXPECT_TRUE(status.IsInvalid()) << status.ToString();
    return;
  }
  ASSERT_STATUS_OK(status);
  ASSERT_AND_ASSIGN(auto config, GetFileSystemConfig(std::make_shared<const api::Properties>(properties)));
  EXPECT_EQ(config.s3_use_crt, mode == "true");
}

TEST_F(APIPropertiesTest, TestEnvironmentSelectsParquetBackends) {
  const auto reader = GetEnvVar(ENV_VAR_PARQUET_READ_BACKEND).ValueOr("");
  const auto writer = GetEnvVar(ENV_VAR_PARQUET_WRITE_BACKEND).ValueOr("");
  auto properties = std::make_shared<api::Properties>();
  const auto status = InitTestProperties(*properties);
  if ((!reader.empty() && reader != "cpp" && reader != "rust") ||
      (!writer.empty() && writer != "cpp" && writer != "rust")) {
    EXPECT_TRUE(status.IsInvalid()) << status.ToString();
    return;
  }
  ASSERT_STATUS_OK(status);
  EXPECT_EQ(GetValueNoError<std::string>(properties, PROPERTY_READER_PARQUET_BACKEND), reader.empty() ? "cpp" : reader);
  EXPECT_EQ(GetValueNoError<std::string>(properties, PROPERTY_WRITER_PARQUET_BACKEND), writer.empty() ? "cpp" : writer);
}

TEST_F(APIPropertiesTest, basic) {
  milvus_storage::api::Properties pp{};

  // Test get default value
  EXPECT_EQ(ArrowFileSystemConfig{}.request_timeout_ms, 10000);
  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp), PROPERTY_FS_REQUEST_TIMEOUT_MS),
            10000);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_COMPRESSION),
            "zstd");
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_FORMAT),
            LOON_FORMAT_PARQUET);
  EXPECT_EQ(GetValueNoError<int32_t>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_COMPRESSION_LEVEL),
            3);
  EXPECT_EQ(GetValueNoError<int32_t>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_BUFFER_SIZE),
            32 * 1024 * 1024);
  EXPECT_TRUE(GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_ENABLE_DICTIONARY));

  // Test set & get properties
  EXPECT_EQ(SetValue(pp, PROPERTY_WRITER_COMPRESSION, "gzip"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_WRITER_FORMAT, LOON_FORMAT_VORTEX), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_WRITER_COMPRESSION_LEVEL, "3"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_WRITER_BUFFER_SIZE, "67108864"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_WRITER_ENABLE_DICTIONARY, "false"), std::nullopt);

  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_COMPRESSION),
            "gzip");
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_FORMAT),
            LOON_FORMAT_VORTEX);
  EXPECT_EQ(GetValueNoError<int32_t>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_COMPRESSION_LEVEL),
            3);
  EXPECT_EQ(GetValueNoError<int32_t>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_BUFFER_SIZE),
            64 * 1024 * 1024);
  EXPECT_FALSE(GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_ENABLE_DICTIONARY));

  EXPECT_STREQ(loon_properties_writer_format, PROPERTY_WRITER_FORMAT);
}

TEST_F(APIPropertiesTest, ColumnLoaderProperties) {
  const auto defaults = std::make_shared<const Properties>();
  EXPECT_TRUE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_ASYNC_READ_ENABLED));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_LAZY_COLUMN_GROUP_ENABLED));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_ENABLED));
  EXPECT_TRUE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_POPULATE));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_WRITEBACK));
  EXPECT_FALSE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_SCALAR_FIELD));
  EXPECT_TRUE(GetValueNoError<bool>(defaults, PROPERTY_LOADER_MMAP_VECTOR_FIELD));
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP), "sync");
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP_SCALAR_FIELD), "sync");
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP_VECTOR_FIELD), "disable");
  EXPECT_EQ(GetValueNoError<std::string>(defaults, PROPERTY_LOADER_WARMUP_VECTOR_INDEX), "sync");
  EXPECT_EQ(GetValueNoError<uint64_t>(defaults, PROPERTY_LOADER_CELL_TARGET_SIZE), 4ULL << 20);
  EXPECT_EQ(GetValueNoError<uint64_t>(defaults, PROPERTY_LOADER_READ_WINDOW_SIZE), 16ULL << 20);

  Properties values;
  EXPECT_EQ(SetValue(values, PROPERTY_LOADER_WARMUP, "async"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_WARMUP_VECTOR_FIELD, "later"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_MMAP_POPULATE, "later"), std::nullopt);
  EXPECT_NE(SetValue(values, PROPERTY_LOADER_READ_WINDOW_SIZE, "bad-size"), std::nullopt);
}

TEST_F(APIPropertiesTest, SinglePolicyFallsBackToWriterFormat) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  milvus_storage::api::Properties pp{};
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SINGLE), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_FORMAT, LOON_FORMAT_VORTEX), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy,
                    ColumnGroupPolicy::create_column_group_policy(std::make_shared<const api::Properties>(pp), schema));
  auto groups = policy->get_column_groups();

  ASSERT_EQ(groups.size(), 1);
  EXPECT_EQ(groups[0]->format, LOON_FORMAT_VORTEX);
}

TEST_F(APIPropertiesTest, SchemaBasedFormatsOverrideWriterFormatAndUnmatchedFallsBack) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  milvus_storage::api::Properties pp{};
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_FORMAT, LOON_FORMAT_PARQUET), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "id|value,vector"), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "vortex,parquet"), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy,
                    ColumnGroupPolicy::create_column_group_policy(std::make_shared<const api::Properties>(pp), schema));
  auto groups = policy->get_column_groups();

  ASSERT_EQ(groups.size(), 3);
  EXPECT_EQ(groups[0]->columns, (std::vector<std::string>{"id", "value"}));
  EXPECT_EQ(groups[0]->format, LOON_FORMAT_VORTEX);
  EXPECT_EQ(groups[1]->columns, (std::vector<std::string>{"vector"}));
  EXPECT_EQ(groups[1]->format, LOON_FORMAT_PARQUET);
  EXPECT_EQ(groups[2]->columns, (std::vector<std::string>{"name"}));
  EXPECT_EQ(groups[2]->format, LOON_FORMAT_PARQUET);
}

TEST_F(APIPropertiesTest, SchemaBasedFallsBackToWriterFormatWhenFormatsEmpty) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  milvus_storage::api::Properties pp{};
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_FORMAT, LOON_FORMAT_VORTEX), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "id|value,vector"), std::nullopt);

  ASSERT_AND_ASSIGN(auto policy,
                    ColumnGroupPolicy::create_column_group_policy(std::make_shared<const api::Properties>(pp), schema));
  auto groups = policy->get_column_groups();

  ASSERT_EQ(groups.size(), 3);
  for (const auto& group : groups) {
    EXPECT_EQ(group->format, LOON_FORMAT_VORTEX);
  }
}

TEST_F(APIPropertiesTest, SchemaBasedFormatsLengthMismatchFails) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema());
  milvus_storage::api::Properties pp{};
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_FORMAT, LOON_FORMAT_PARQUET), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "id|value,vector"), std::nullopt);
  ASSERT_EQ(SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "vortex"), std::nullopt);

  auto policy = ColumnGroupPolicy::create_column_group_policy(std::make_shared<const api::Properties>(pp), schema);
  ASSERT_STATUS_NOT_OK(policy.status());
}

TEST_F(APIPropertiesTest, SchemaBasedInvalidFormatFailsValidation) {
  milvus_storage::api::Properties pp{};
  auto err = SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "vortex,unsupported-format");
  ASSERT_NE(err, std::nullopt);
  EXPECT_NE(err->find("unsupported-format"), std::string::npos) << *err;

  ::LoonProperty kvp[] = {
      {const_cast<char*>(PROPERTY_WRITER_SCHEMA_BASE_FORMATS), const_cast<char*>("unsupported-format")}};
  ::LoonProperties ffi_props{kvp, 1};
  std::shared_ptr<const Properties> converted;
  err = ConvertFFIProperties(converted, &ffi_props);
  ASSERT_NE(err, std::nullopt);
  EXPECT_NE(err->find("unsupported-format"), std::string::npos) << *err;

  err = SetValue(pp, PROPERTY_WRITER_SCHEMA_BASE_FORMATS, "vortex,");
  ASSERT_NE(err, std::nullopt);
  EXPECT_NE(err->find("not in allowed set"), std::string::npos) << *err;
}

TEST_F(APIPropertiesTest, parquet_reader_prebuffer_properties) {
  milvus_storage::api::Properties pp{};

  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp),
                                     PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT),
            0);
  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp),
                                     PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT),
            0);

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "16384"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "67108864"), std::nullopt);

  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp),
                                     PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT),
            16384);
  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp),
                                     PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT),
            64LL * 1024 * 1024);

  EXPECT_NE(SetValue(pp, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "-1"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "0"), std::nullopt);

  EXPECT_STREQ(loon_properties_reader_parquet_prebuffer_hole_size_limit,
               PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT);
  EXPECT_STREQ(loon_properties_reader_parquet_prebuffer_range_size_limit,
               PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT);

  // Unset keeps Arrow's lazy cache; false requests every range of a read call at once.
  EXPECT_TRUE(
      GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_PARQUET_PREBUFFER_LAZY));
  EXPECT_EQ(SetValue(pp, PROPERTY_READER_PARQUET_PREBUFFER_LAZY, "false"), std::nullopt);
  EXPECT_FALSE(
      GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_PARQUET_PREBUFFER_LAZY));
  EXPECT_NE(SetValue(pp, PROPERTY_READER_PARQUET_PREBUFFER_LAZY, "sometimes"), std::nullopt);
  EXPECT_STREQ(loon_properties_reader_parquet_prebuffer_lazy, PROPERTY_READER_PARQUET_PREBUFFER_LAZY);
}

TEST_F(APIPropertiesTest, vortex_split_row_indices_mode) {
  milvus_storage::api::Properties pp{};

  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES),
            "auto");

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES, "true"), std::nullopt);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES),
            "true");

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES, "false"), std::nullopt);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES),
            "false");

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES, "auto"), std::nullopt);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES),
            "auto");

  EXPECT_NE(SetValue(pp, PROPERTY_READER_VORTEX_SPLIT_ROW_INDICES, "invalid"), std::nullopt);
}

TEST_F(APIPropertiesTest, paimon_scan_mode) {
  milvus_storage::api::Properties pp{};

  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_PAIMON_SCAN_MODE),
            "auto");

  for (const auto* mode : {"auto", "direct-file", "data-split"}) {
    EXPECT_EQ(SetValue(pp, PROPERTY_PAIMON_SCAN_MODE, mode), std::nullopt);
    EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_PAIMON_SCAN_MODE),
              mode);
  }

  EXPECT_NE(SetValue(pp, PROPERTY_PAIMON_SCAN_MODE, "invalid"), std::nullopt);
  EXPECT_STREQ(loon_properties_paimon_scan_mode, PROPERTY_PAIMON_SCAN_MODE);
}

TEST_F(APIPropertiesTest, reader_exttable_snapshot_id) {
  milvus_storage::api::Properties pp{};

  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_EXTTABLE_SNAPSHOT_ID),
            -1);
  EXPECT_EQ(SetValue(pp, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID, "42"), std::nullopt);
  EXPECT_EQ(GetValueNoError<int64_t>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_EXTTABLE_SNAPSHOT_ID),
            42);
  EXPECT_NE(SetValue(pp, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID, "-2"), std::nullopt);
  EXPECT_STREQ(loon_properties_reader_exttable_snapshot_id, PROPERTY_READER_EXTTABLE_SNAPSHOT_ID);
}

TEST_F(APIPropertiesTest, reader_metadata_cache_enable_property) {
  milvus_storage::api::Properties pp{};

  EXPECT_TRUE(
      GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_METADATA_CACHE_ENABLE));

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_METADATA_CACHE_ENABLE, "false"), std::nullopt);
  EXPECT_FALSE(
      GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_METADATA_CACHE_ENABLE));

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  EXPECT_TRUE(
      GetValueNoError<bool>(std::make_shared<const api::Properties>(pp), PROPERTY_READER_METADATA_CACHE_ENABLE));

  EXPECT_STREQ(loon_properties_reader_metadata_cache_enable, PROPERTY_READER_METADATA_CACHE_ENABLE);
}

TEST_F(APIPropertiesTest, lance_io_parallelism_property) {
  milvus_storage::api::Properties pp{};

  EXPECT_EQ(GetValueNoError<uint32_t>(std::make_shared<const api::Properties>(pp), PROPERTY_FS_LANCE_IO_PARALLELISM),
            64u);

  for (const char* value : {"0", "1", "64", "256"}) {
    EXPECT_EQ(SetValue(pp, PROPERTY_FS_LANCE_IO_PARALLELISM, value), std::nullopt);
  }
  EXPECT_EQ(GetValueNoError<uint32_t>(std::make_shared<const api::Properties>(pp), PROPERTY_FS_LANCE_IO_PARALLELISM),
            256u);

  for (const char* value : {"257", "-1", "invalid"}) {
    EXPECT_NE(SetValue(pp, PROPERTY_FS_LANCE_IO_PARALLELISM, value), std::nullopt);
  }

  ArrowFileSystemConfig fs_config;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(pp), fs_config));
  EXPECT_EQ(fs_config.lance_io_parallelism, 256u);

  EXPECT_STREQ(loon_properties_fs_lance_io_parallelism, PROPERTY_FS_LANCE_IO_PARALLELISM);
}

TEST_F(APIPropertiesTest, iops_rate_properties) {
  milvus_storage::api::Properties pp{};

  ArrowFileSystemConfig default_config;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(pp), default_config));
  EXPECT_EQ(default_config.iops_initial_rate, 2000u);
  EXPECT_EQ(default_config.iops_max_rate, 5000u);

  EXPECT_EQ(SetValue(pp, PROPERTY_FS_IOPS_INITIAL_RATE, "4000"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_FS_IOPS_MAX_RATE, "5000"), std::nullopt);

  ArrowFileSystemConfig configured;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(pp), configured));
  EXPECT_EQ(configured.iops_initial_rate, 4000u);
  EXPECT_EQ(configured.iops_max_rate, 5000u);

  EXPECT_NE(SetValue(pp, PROPERTY_FS_IOPS_INITIAL_RATE, "0"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_FS_IOPS_MAX_RATE, "0"), std::nullopt);
  ArrowFileSystemConfig unlimited;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(pp), unlimited));
  EXPECT_EQ(unlimited.iops_initial_rate, 4000u);
  EXPECT_EQ(unlimited.iops_max_rate, 0u);
  EXPECT_NE(SetValue(pp, PROPERTY_FS_IOPS_INITIAL_RATE, "-1"), std::nullopt);
  EXPECT_NE(SetValue(pp, PROPERTY_FS_IOPS_MAX_RATE, "-1"), std::nullopt);

  EXPECT_EQ(SetValue(pp, PROPERTY_FS_IOPS_INITIAL_RATE, "6000"), std::nullopt);
  EXPECT_EQ(SetValue(pp, PROPERTY_FS_IOPS_MAX_RATE, "5000"), std::nullopt);
  ArrowFileSystemConfig capped;
  ASSERT_STATUS_OK(
      ArrowFileSystemConfig::create_file_system_config(std::make_shared<const api::Properties>(pp), capped));
  EXPECT_EQ(capped.iops_initial_rate, 5000u);
  EXPECT_EQ(capped.iops_max_rate, 5000u);

  EXPECT_STREQ(loon_properties_fs_iops_initial_rate, PROPERTY_FS_IOPS_INITIAL_RATE);
  EXPECT_STREQ(loon_properties_fs_iops_max_rate, PROPERTY_FS_IOPS_MAX_RATE);
}

TEST_F(APIPropertiesTest, async_task_split_strategy) {
  milvus_storage::api::Properties pp{};

  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY),
            "parallelism");

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, "none"), std::nullopt);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY),
            "none");

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, "all"), std::nullopt);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY),
            "all");

  EXPECT_EQ(SetValue(pp, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, "parallelism"), std::nullopt);
  EXPECT_EQ(GetValueNoError<std::string>(std::make_shared<const api::Properties>(pp),
                                         PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY),
            "parallelism");

  EXPECT_NE(SetValue(pp, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, "invalid"), std::nullopt);
  EXPECT_STREQ(loon_properties_reader_async_task_split_strategy, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY);
}

TEST_F(APIPropertiesTest, get_invalid_key) {
  milvus_storage::api::Properties pp{};

  // Unknown keys
  EXPECT_FALSE(GetValue<int32_t>(std::make_shared<const api::Properties>(pp), "nonexistent.key").ok());

  // set a new key without defined
  EXPECT_NE(SetValue(pp, "testkey1", "testval1", false), std::nullopt);

  // register a new key and get it as different type
  EXPECT_EQ(SetValue(pp, "testkey1", "testval1", true), std::nullopt);
  auto testkey1_result = GetValue<int32_t>(std::make_shared<const api::Properties>(pp), "testkey1");  // invalid type
  EXPECT_FALSE(testkey1_result.ok());

  // get a predefined key as different type
  auto buffer_size_result =
      GetValue<std::string>(std::make_shared<const api::Properties>(pp), PROPERTY_WRITER_BUFFER_SIZE);  // invalid type
  EXPECT_FALSE(buffer_size_result.ok());
}

TEST_F(APIPropertiesTest, test_ffi_convert) {
  std::shared_ptr<const Properties> pp;

  ASSERT_EQ(ConvertFFIProperties(pp, nullptr), std::nullopt);
  ASSERT_NE(pp, nullptr);
  EXPECT_EQ(GetValueNoError<std::string>(pp, PROPERTY_WRITER_COMPRESSION), "zstd");

  // Test FFI properties conversion
  {
    ::LoonProperties ffi_props;
    ffi_props.count = 3;
    ::LoonProperty kvp[3];
    kvp[0].key = const_cast<char*>(PROPERTY_WRITER_COMPRESSION);
    kvp[0].value = const_cast<char*>("gzip");
    kvp[1].key = const_cast<char*>(PROPERTY_WRITER_COMPRESSION_LEVEL);
    kvp[1].value = const_cast<char*>("4");
    kvp[2].key = const_cast<char*>("custom.key");
    kvp[2].value = const_cast<char*>("custom_value");
    ffi_props.properties = kvp;

    EXPECT_EQ(ConvertFFIProperties(pp, &ffi_props), std::nullopt);

    EXPECT_EQ(GetValueNoError<std::string>(pp, PROPERTY_WRITER_COMPRESSION), "gzip");
    EXPECT_EQ(GetValueNoError<int32_t>(pp, PROPERTY_WRITER_COMPRESSION_LEVEL), 4);
    EXPECT_EQ(GetValueNoError<std::string>(pp, "custom.key"), "custom_value");
  }

  // Test FFI properties with invalid type
  {
    ::LoonProperties ffi_props;
    ffi_props.count = 2;
    ::LoonProperty kvp[2];
    // first is valid
    kvp[0].key = const_cast<char*>(PROPERTY_WRITER_BUFFER_SIZE);
    kvp[0].value = const_cast<char*>("3");
    // second is invalid int
    kvp[1].key = const_cast<char*>(PROPERTY_WRITER_COMPRESSION_LEVEL);
    kvp[1].value = const_cast<char*>("invalid_int");
    ffi_props.properties = kvp;

    const auto before_invalid_conversion = pp;
    auto opt = ConvertFFIProperties(pp, &ffi_props);
    EXPECT_NE(opt, std::nullopt);
    // Invalid input must not publish a partially parsed configuration.
    EXPECT_EQ(pp, before_invalid_conversion);

    // invalid bool
    kvp[1].key = const_cast<char*>(PROPERTY_FS_USE_SSL);
    kvp[1].value = const_cast<char*>("invalid_int");

    opt = ConvertFFIProperties(pp, &ffi_props);
    EXPECT_NE(opt, std::nullopt);

    // invalid int32
    kvp[1].key = const_cast<char*>(PROPERTY_WRITER_BUFFER_SIZE);
    kvp[1].value = const_cast<char*>("214748364700");  // overflow int32

    opt = ConvertFFIProperties(pp, &ffi_props);
    EXPECT_NE(opt, std::nullopt);

    // valid int32
    kvp[1].key = const_cast<char*>(PROPERTY_WRITER_BUFFER_SIZE);
    kvp[1].value = const_cast<char*>("2147483647");  // won't overflow int32

    opt = ConvertFFIProperties(pp, &ffi_props);
    ASSERT_EQ(opt, std::nullopt);
    EXPECT_NE(pp, before_invalid_conversion);
    EXPECT_EQ(GetValueNoError<int32_t>(before_invalid_conversion, PROPERTY_WRITER_BUFFER_SIZE), 32 * 1024 * 1024);
    EXPECT_EQ(GetValueNoError<int32_t>(pp, PROPERTY_WRITER_BUFFER_SIZE), 2147483647);
    EXPECT_EQ(GetValueNoError<std::string>(pp, "custom.key"), "custom_value");
  }

  // Test FFI properties with invalid enum value
  {
    ::LoonProperties ffi_props;
    ffi_props.count = 1;
    ::LoonProperty kvp[1];
    kvp[0].key = const_cast<char*>(PROPERTY_WRITER_COMPRESSION);
    kvp[0].value = const_cast<char*>("unknown_compression");
    ffi_props.properties = kvp;

    auto opt = ConvertFFIProperties(pp, &ffi_props);
    EXPECT_NE(opt, std::nullopt);
  }
}

TEST_F(APIPropertiesTest, invalid_cloud_provider_error) {
  const char* invalid_provider = "unknown-cloud-provider";
  milvus_storage::api::Properties pp{};
  std::shared_ptr<const Properties> converted;
  ::LoonProperty kvp[] = {{const_cast<char*>(loon_properties_fs_cloud_provider), const_cast<char*>(invalid_provider)}};
  ::LoonProperties ffi_props{kvp, 1};

  for (const auto& err :
       {SetValue(pp, PROPERTY_FS_CLOUD_PROVIDER, invalid_provider), ConvertFFIProperties(converted, &ffi_props)}) {
    ASSERT_NE(err, std::nullopt);
    for (const auto* expected :
         {"value 'unknown-cloud-provider'", "not in allowed set", kCloudProviderAWS, kCloudProviderGCP,
          kCloudProviderAliyun, kCloudProviderAzure, kCloudProviderTencent, kCloudProviderHuawei}) {
      EXPECT_NE(err->find(expected), std::string::npos) << *err;
    }
  }
}

}  // namespace milvus_storage::test
