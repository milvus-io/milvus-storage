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
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <arrow/api.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Promise.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/column_group_lazy_reader.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/deltalake/deltalake_format_reader.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "milvus-storage/format/paimon/paimon_format_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/writer.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

template <typename ReaderT>
typename FormatReaderMetadataCache<ReaderT>::MetadataPtr MakeNonCacheableMetadata(const std::string& key) {
  using Metadata = typename FormatReaderMetadataCache<ReaderT>::Trait::Metadata;
  auto meta = std::make_shared<Metadata>();
  meta->cache_key = key;
  meta->path = "/tmp/" + key;
  meta->cacheable = false;
  return meta;
}

template <typename ReaderT>
void VerifyAllThreePublicationBoundariesRejectNonCacheable() {
  using CacheT = FormatReaderMetadataCache<ReaderT>;
  using MetadataPtr = typename CacheT::MetadataPtr;

  // 1. Direct add() boundary.
  {
    auto cache = CacheT::Make();
    const std::string key = "non-cacheable-add";
    auto st = cache->add(key, MakeNonCacheableMetadata<ReaderT>(key));
    EXPECT_TRUE(st.IsInvalid()) << st;
    EXPECT_FALSE(cache->get(key).has_value());
  }

  // 2. Sync singleflight leader + blocked follower boundary (complete_load).
  {
    auto cache = CacheT::Make();
    const std::string key = "non-cacheable-sync-sf";
    std::mutex mu;
    std::condition_variable cv;
    bool leader_in = false;
    bool follower_started = false;
    bool release = false;

    auto release_leader = [&]() {
      {
        std::lock_guard<std::mutex> lk(mu);
        release = true;
      }
      cv.notify_all();
    };
    struct ScopeRelease {
      std::function<void()> fn;
      ~ScopeRelease() { fn(); }
    } release_guard{release_leader};

    auto leader_fut = std::async(std::launch::async, [&]() -> arrow::Result<MetadataPtr> {
      return cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> {
        std::unique_lock<std::mutex> lk(mu);
        leader_in = true;
        cv.notify_all();
        cv.wait(lk, [&]() { return release; });
        return MakeNonCacheableMetadata<ReaderT>(key);
      });
    });

    {
      std::unique_lock<std::mutex> lk(mu);
      EXPECT_TRUE(cv.wait_for(lk, std::chrono::seconds(5), [&]() { return leader_in; }));
    }

    auto follower_fut = std::async(std::launch::async, [&]() -> arrow::Result<MetadataPtr> {
      {
        std::lock_guard<std::mutex> lk(mu);
        follower_started = true;
      }
      cv.notify_all();
      return cache->get_or_open(
          key, [&]() -> arrow::Result<MetadataPtr> { return arrow::Status::UnknownError("follower must not load"); });
    });

    {
      std::unique_lock<std::mutex> lk(mu);
      EXPECT_TRUE(cv.wait_for(lk, std::chrono::seconds(5), [&]() { return follower_started; }));
    }
    // Wait briefly until follower enters wait on in_flight_loads_ before releasing leader.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    release_leader();

    auto leader_res = leader_fut.get();
    auto follower_res = follower_fut.get();
    EXPECT_TRUE(leader_res.status().IsInvalid()) << leader_res.status();
    EXPECT_TRUE(follower_res.status().IsInvalid()) << follower_res.status();
    EXPECT_FALSE(cache->get(key).has_value());
  }

  // 3. Async singleflight leader + async follower + sync bypass of async leader boundary.
  {
    auto cache = CacheT::Make();
    const std::string key = "non-cacheable-async-and-bypass";
    folly::Promise<arrow::Result<MetadataPtr>> async_promise;

    // Attach InlineExecutor immediately so the deferred async leader registers in_flight_loads_.
    auto leader_future = cache->get_or_open_async(key, [&]() { return async_promise.getSemiFuture(); })
                             .via(&folly::InlineExecutor::instance());
    ASSERT_FALSE(leader_future.isReady());

    auto follower_future = cache
                               ->get_or_open_async(key,
                                                   [&]() -> folly::SemiFuture<arrow::Result<MetadataPtr>> {
                                                     return folly::makeSemiFuture<arrow::Result<MetadataPtr>>(
                                                         arrow::Status::UnknownError("async follower must not load"));
                                                   })
                               .via(&folly::InlineExecutor::instance());
    ASSERT_FALSE(follower_future.isReady());

    // While async leader is in-flight, sync get_or_open takes the independent sync-bypass path.
    auto bypass_res =
        cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> { return MakeNonCacheableMetadata<ReaderT>(key); });
    EXPECT_TRUE(bypass_res.status().IsInvalid()) << bypass_res.status();
    EXPECT_FALSE(cache->get(key).has_value());

    // Now complete async leader with non-cacheable metadata.
    async_promise.setValue(MakeNonCacheableMetadata<ReaderT>(key));
    auto leader_res = std::move(leader_future).get();
    auto follower_res = std::move(follower_future).get();
    EXPECT_TRUE(leader_res.status().IsInvalid()) << leader_res.status();
    EXPECT_TRUE(follower_res.status().IsInvalid()) << follower_res.status();
    EXPECT_FALSE(cache->get(key).has_value());
  }
}

TEST(FormatReaderCacheEncryptionTest, AllSevenInstantiationsRejectNonCacheableAtAllThreeBoundaries) {
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<vortex::VortexFormatReader>());
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<parquet::ParquetFormatReader>());
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<parquet::ParquetRustFormatReader>());
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<lance::LanceTableReader>());
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<paimon::PaimonFormatReader>());
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<iceberg::IcebergFormatReader>());
  ASSERT_NO_FATAL_FAILURE(VerifyAllThreePublicationBoundariesRejectNonCacheable<deltalake::DeltaLakeFormatReader>());
}

TEST(FormatReaderCacheEncryptionTest, ReadAdmissionRequiresBothCacheFlagsAndNoCredentials) {
  const MetadataCache cache;
  api::Properties props;
  auto admitted = [&](const MetadataCache& owner) {
    return owner.for_read(std::make_shared<const api::Properties>(props), nullptr).enabled();
  };
  props[PROPERTY_READER_METADATA_CACHE_ENABLE] = false;
  EXPECT_FALSE(admitted(cache));
  props[PROPERTY_READER_METADATA_CACHE_ENABLE] = true;
  EXPECT_FALSE(admitted(MetadataCache(false)));
  props[PROPERTY_WRITER_ENC_KEY] = std::string{};
  EXPECT_TRUE(admitted(cache));
  props[PROPERTY_WRITER_ENC_KEY] = false;  // Malformed writer key.
  EXPECT_FALSE(admitted(cache));
}

TEST(FormatReaderCacheEncryptionTest, SharedPropertiesWithWriterKeyBypassColdAndWarmCacheAcrossFormats) {
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("cache-enc-isolation-"));
  const std::string root = dir->path().ToString();
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, 64, 4, 24, {true, true, true, false}));

  api::Properties plain_props;
  ASSERT_EQ(api::SetValue(plain_props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(plain_props, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  ASSERT_EQ(api::SetValue(plain_props, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  auto plain_props_ptr = std::make_shared<const api::Properties>(plain_props);

  // Properties carrying a writer.enc.key (e.g. caller reuses writer Properties for reading).
  api::Properties props_with_key = plain_props;
  const std::string raw_key(16, 'k');
  props_with_key[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
  auto props_with_key_ptr = std::make_shared<const api::Properties>(props_with_key);

  for (const std::string& format : {LOON_FORMAT_VORTEX, LOON_FORMAT_PARQUET, LOON_FORMAT_LANCE_TABLE}) {
    SCOPED_TRACE(format);
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
    auto writer = api::Writer::create(root + "/" + format, schema, std::move(policy), plain_props_ptr);
    ASSERT_STATUS_OK(writer->write(batch));
    ASSERT_AND_ASSIGN(auto cgs, writer->close());
    ASSERT_EQ(cgs->size(), 1u);
    const auto& cg = (*cgs)[0];
    const auto& file = cg->files[0];

    // 1. Cold MetadataCache + props_with_key: must bypass cache cleanly and NOT populate cache!
    {
      MetadataCache cold_cache(true);
      ASSERT_AND_ASSIGN(
          auto r1, api::ColumnGroupReader::create(schema, cg, {"id"}, props_with_key_ptr, nullptr, "", cold_cache));
      ASSERT_AND_ASSIGN(auto c1, r1->get_chunk(0));
      EXPECT_EQ(c1->num_rows(), batch->num_rows());

      ASSERT_AND_ASSIGN(
          auto r2,
          api::ColumnGroupReader::create_async(schema, cg, {"id"}, props_with_key_ptr, nullptr, "", cold_cache).get());
      ASSERT_AND_ASSIGN(auto c2, r2->get_chunk(0));
      EXPECT_EQ(c2->num_rows(), batch->num_rows());

      ASSERT_AND_ASSIGN(
          auto lazy, api::ColumnGroupLazyReader::create(schema, cg, props_with_key_ptr, {"id"}, nullptr, cold_cache));
      ASSERT_AND_ASSIGN(auto tbl, lazy->take({0, 1}, 1));
      EXPECT_EQ(tbl->num_rows(), 2);

      if (format == LOON_FORMAT_VORTEX) {
        EXPECT_FALSE(cold_cache.get<vortex::VortexFormatReader>()
                         ->get(vortex::VortexFormatReader::MetaTrait::cache_key(file, props_with_key_ptr))
                         .has_value());
      } else if (format == LOON_FORMAT_PARQUET) {
        EXPECT_FALSE(cold_cache.get<parquet::ParquetFormatReader>()
                         ->get(parquet::ParquetFormatReader::MetaTrait::cache_key(file, props_with_key_ptr))
                         .has_value());
      } else if (format == LOON_FORMAT_LANCE_TABLE) {
        EXPECT_FALSE(cold_cache.get<lance::LanceTableReader>()
                         ->get(lance::LanceTableReader::MetaTrait::cache_key(file, props_with_key_ptr))
                         .has_value());
        // Also verify LanceTableReader sync & async MetaTrait produce cacheable == false with writer.enc.key.
        ASSERT_AND_ASSIGN(auto sync_meta,
                          lance::LanceTableReader::MetaTrait::load_metadata(file, props_with_key_ptr, nullptr));
        EXPECT_FALSE(sync_meta->cacheable);
        folly::CPUThreadPoolExecutor exec(1);
        ASSERT_AND_ASSIGN(auto async_meta,
                          lance::LanceTableReader::MetaTrait::load_metadata_async(file, props_with_key_ptr, nullptr)
                              .via(&exec)
                              .get());
        EXPECT_FALSE(async_meta->cacheable);
      }
    }

    // 2. Warm MetadataCache populated by clean plain_props, then read with props_with_key ->
    //    verify cache IS populated and bypass_r does NOT retain the cached metadata/payload handle.
    {
      MetadataCache warm_cache(true);
      ASSERT_AND_ASSIGN(auto warm_r,
                        api::ColumnGroupReader::create(schema, cg, {"id"}, plain_props_ptr, nullptr, "", warm_cache));
      ASSERT_AND_ASSIGN(auto warm_chunk, warm_r->get_chunk(0));
      EXPECT_EQ(warm_chunk->num_rows(), batch->num_rows());
      warm_r.reset();

      // Confirm warm cache entry exists and record its baseline payload refcount before bypass_r is created.
      long base_use_count = 0;
      if (format == LOON_FORMAT_VORTEX) {
        auto cached =
            warm_cache.get<vortex::VortexFormatReader>()->get(vortex::VortexFormatReader::MetaTrait::cache_key(file));
        ASSERT_TRUE(cached.has_value());
        base_use_count = (*cached)->payload.vxfile.use_count();
      } else if (format == LOON_FORMAT_PARQUET) {
        auto cached = warm_cache.get<parquet::ParquetFormatReader>()->get(
            parquet::ParquetFormatReader::MetaTrait::cache_key(file, plain_props_ptr));
        ASSERT_TRUE(cached.has_value());
        base_use_count = (*cached)->payload.parquet_metadata.use_count();
      } else if (format == LOON_FORMAT_LANCE_TABLE) {
        auto cached = warm_cache.get<lance::LanceTableReader>()->get(
            lance::LanceTableReader::MetaTrait::cache_key(file, plain_props_ptr));
        ASSERT_TRUE(cached.has_value());
        base_use_count = (*cached)->payload.fragment_metadata_cache.use_count();
      }

      ASSERT_AND_ASSIGN(auto bypass_r, api::ColumnGroupReader::create(schema, cg, {"id"}, props_with_key_ptr, nullptr,
                                                                      "", warm_cache));
      if (format == LOON_FORMAT_VORTEX) {
        auto cached =
            warm_cache.get<vortex::VortexFormatReader>()->get(vortex::VortexFormatReader::MetaTrait::cache_key(file));
        ASSERT_TRUE(cached.has_value());
        EXPECT_EQ((*cached)->payload.vxfile.use_count(), base_use_count);
      } else if (format == LOON_FORMAT_PARQUET) {
        auto cached = warm_cache.get<parquet::ParquetFormatReader>()->get(
            parquet::ParquetFormatReader::MetaTrait::cache_key(file, plain_props_ptr));
        ASSERT_TRUE(cached.has_value());
        EXPECT_EQ((*cached)->payload.parquet_metadata.use_count(), base_use_count);
      } else if (format == LOON_FORMAT_LANCE_TABLE) {
        auto cached = warm_cache.get<lance::LanceTableReader>()->get(
            lance::LanceTableReader::MetaTrait::cache_key(file, plain_props_ptr));
        ASSERT_TRUE(cached.has_value());
        EXPECT_EQ((*cached)->payload.fragment_metadata_cache.use_count(), base_use_count);
      }
      ASSERT_AND_ASSIGN(auto bypass_chunk, bypass_r->get_chunk(0));
      EXPECT_EQ(bypass_chunk->num_rows(), batch->num_rows());
    }
  }
}

void VerifyEncryptedVortexReuse(bool wrap_in_paimon, bool cache_enabled = true) {
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("vortex-reader-reuse-"));
  const std::string root = dir->path().ToString();
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, 64, 4, 24, {true, true, true, false}));
  api::Properties props;
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  const std::string key(16, 'v');
  auto writer_props = props;
  writer_props[PROPERTY_WRITER_ENC_ENABLE] = true;
  writer_props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(key);
  writer_props[PROPERTY_WRITER_ENC_META] = std::string("reader-reuse");
  writer_props[PROPERTY_WRITER_ENC_ALGORITHM] = std::string(ENCRYPTION_ALGORITHM_AES_GCM_V1);
  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_VORTEX, schema));
  auto writer = api::Writer::create(root + "/data", schema, std::move(policy),
                                    std::make_shared<const api::Properties>(writer_props));
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1u);
  const auto& cg = cgs->front();
  ASSERT_EQ(cg->files.size(), 1u);

  if (wrap_in_paimon) {
    cg->format = LOON_FORMAT_PAIMON_TABLE;
    cg->files.front().properties[api::kPropertyMetadata] =
        R"({"version":1,"read_path":"direct-file","record_count":64,"data_format":"vortex","deletion_file":null})";
  }

  // Force one logical chunk per packed-reader refill, even with prefetch enabled.
  props[PROPERTY_READER_METADATA_CACHE_ENABLE] = cache_enabled;
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "8"), std::nullopt);
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_RECORD_BATCH_MAX_SIZE, "1"), std::nullopt);
  auto read_props = std::make_shared<const api::Properties>(props);
  std::atomic<int> calls{0};
  KeyRetriever retrieve = [&](const std::string& metadata) {
    EXPECT_EQ(metadata, "reader-reuse");
    ++calls;
    return key;
  };
  auto columns = std::make_shared<std::vector<std::string>>(std::vector<std::string>{"id"});
  auto packed = api::Reader::create(cgs, schema, columns, read_props);
  packed->set_keyretriever(retrieve);
  ASSERT_AND_ASSIGN(auto stream, packed->get_record_batch_reader());
  ASSERT_AND_ASSIGN(auto batches, stream->ToRecordBatches());
  ASSERT_EQ(batches.size(), 8u);
  auto check_chunk = [&](const std::shared_ptr<arrow::RecordBatch>& chunk, int64_t index) {
    ASSERT_EQ(chunk->num_columns(), 1);
    EXPECT_TRUE(chunk->column(0)->Equals(batch->column(0)->Slice(index * 8, 8)));
  };
  for (size_t i = 0; i < batches.size(); ++i) {
    check_chunk(batches[i], i);
  }
  EXPECT_EQ(calls.load(), 1);

  MetadataCache cache(true);
  ASSERT_AND_ASSIGN(auto reader,
                    api::ColumnGroupReader::create_async(schema, cg, *columns, read_props, retrieve, "", cache).get());
  ASSERT_EQ(reader->total_number_of_chunks(), 8u);
  EXPECT_EQ(calls.load(), 2);
  // Non-contiguous chunks force separate tasks even on a large thread pool.
  const std::vector<int64_t> indices{0, 2, 4, 6};
  ASSERT_AND_ASSIGN(auto chunks, reader->get_chunks(indices, 2));
  ASSERT_EQ(chunks.size(), indices.size());
  for (size_t i = 0; i < chunks.size(); ++i) {
    check_chunk(chunks[i], indices[i]);
  }
  auto tasks =
      api::ChunkTask::Build(indices, [&](int64_t i) -> const api::ChunkInfo& { return reader->get_chunk_info(i); });
  ASSERT_EQ(tasks.size(), indices.size());
  folly::CPUThreadPoolExecutor executor(2);
  auto first = reader->get_chunks_async(tasks[0]).via(&executor);
  auto second = reader->get_chunks_async(tasks[1]).via(&executor);
  ASSERT_AND_ASSIGN(auto first_chunks, std::move(first).get());
  ASSERT_AND_ASSIGN(auto second_chunks, std::move(second).get());
  ASSERT_EQ(first_chunks.size(), 1u);
  ASSERT_EQ(second_chunks.size(), 1u);
  check_chunk(first_chunks.front(), indices[0]);
  check_chunk(second_chunks.front(), indices[1]);
  EXPECT_EQ(calls.load(), 2);

  // Lazy reads may only reuse a handle with caching enabled. With caching
  // disabled, use one task per take to count fresh opens deterministically.
  ASSERT_AND_ASSIGN(auto lazy, api::ColumnGroupLazyReader::create(schema, cg, read_props, *columns, retrieve, cache));
  ASSERT_AND_ASSIGN(auto taken, lazy->take({0, 16, 32, 48}, cache_enabled ? 2 : 1));
  ASSERT_EQ(taken->num_rows(), 4);
  EXPECT_EQ(calls.load(), 3);
  ASSERT_AND_ASSIGN(auto first_row, lazy->take({0}));
  EXPECT_TRUE(first_row->column(0)->chunk(0)->Equals(batch->column(0)->Slice(0, 1)));
  EXPECT_EQ(calls.load(), cache_enabled ? 3 : 4);
  ASSERT_AND_ASSIGN(auto last, lazy->take_async({.file_index = 0, .file_offsets = {63}}).get());
  EXPECT_TRUE(last->column(0)->chunk(0)->Equals(batch->column(0)->Slice(63, 1)));
  EXPECT_EQ(calls.load(), cache_enabled ? 3 : 5);

  // A second caller must authenticate independently while the first reader is live.
  using Vortex = vortex::VortexFormatReader;
  EXPECT_FALSE(cache.get<Vortex>()->get(Vortex::MetaTrait::cache_key(cg->files.front(), read_props)).has_value());
  if (wrap_in_paimon) {
    using Paimon = paimon::PaimonFormatReader;
    EXPECT_FALSE(cache.get<Paimon>()->get(Paimon::MetaTrait::cache_key(cg->files.front(), read_props)).has_value());
  }
  std::atomic<int> other_calls{0};
  auto denied = api::ColumnGroupReader::create(
      schema, cg, *columns, read_props,
      [&](const std::string&) {
        ++other_calls;
        return std::string(16, 'x');
      },
      "", cache);
  EXPECT_FALSE(denied.ok());
  EXPECT_EQ(other_calls.load(), 1);
}

TEST(FormatReaderCacheEncryptionTest, EncryptedVortexReusesOneOpenPerReaderAcrossRefillsAndTasks) {
  VerifyEncryptedVortexReuse(false);
}

TEST(FormatReaderCacheEncryptionTest, PaimonDirectVortexReusesOneOpenPerReaderAcrossRefillsAndTasks) {
  VerifyEncryptedVortexReuse(true);
}

TEST(FormatReaderCacheEncryptionTest, CacheOffReusesEagerVortexButReopensForEachLazyTake) {
  VerifyEncryptedVortexReuse(false, false);
  VerifyEncryptedVortexReuse(true, false);
}

TEST(FormatReaderCacheEncryptionTest, NewOperationsReauthorizeAndOldReadersKeepTheirRegistration) {
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("reader-registration-"));
  const auto root = dir->path().ToString();
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, 64, 4, 24, {true, true, true, false}));
  api::Properties props;
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  const std::string key(16, 'v');
  for (const std::string backend : {"vortex", "cpp", "rust"}) {
    SCOPED_TRACE(backend);
    const std::string format = backend == "vortex" ? LOON_FORMAT_VORTEX : LOON_FORMAT_PARQUET;
    auto writer_props = props;
    writer_props[PROPERTY_WRITER_ENC_ENABLE] = true;
    writer_props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(key);
    writer_props[PROPERTY_WRITER_ENC_META] = std::string("reader-registration");
    writer_props[PROPERTY_WRITER_ENC_ALGORITHM] = std::string(ENCRYPTION_ALGORITHM_AES_GCM_V1);
    ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema));
    auto writer = api::Writer::create(root + "/" + backend, schema, std::move(policy),
                                      std::make_shared<const api::Properties>(writer_props));
    ASSERT_STATUS_OK(writer->write(batch));
    ASSERT_AND_ASSIGN(auto groups, writer->close());
    if (format == LOON_FORMAT_PARQUET) {
      props[PROPERTY_READER_PARQUET_BACKEND] = backend;
    }
    for (bool enabled : {false, true}) {
      SCOPED_TRACE(enabled);
      props[PROPERTY_READER_METADATA_CACHE_ENABLE] = enabled;
      auto owner = api::Reader::create(groups, schema, nullptr, std::make_shared<const api::Properties>(props));
      std::atomic<bool> allow{true};
      std::atomic<int> allowed{0};
      std::atomic<int> denied{0};
      owner->set_keyretriever([&](const std::string&) {
        if (!allow.load()) {
          ++denied;
          return std::string{};
        }
        ++allowed;
        return key;
      });
      // A cold open must not decrypt a footer once for metadata and again
      // for the task reader. Each new public operation authorizes once.
      ASSERT_AND_ASSIGN(auto old, owner->get_chunk_reader(0));
      EXPECT_EQ(allowed.load(), 1);
      ASSERT_AND_ASSIGN(auto async_reader, owner->get_chunk_reader_async(0).get());
      EXPECT_EQ(allowed.load(), 2);
      ASSERT_AND_ASSIGN(auto taken, owner->take({0}));
      EXPECT_EQ(allowed.load(), 3);
      ASSERT_AND_ASSIGN(auto async_taken, owner->take_async({0}).get());
      EXPECT_EQ(allowed.load(), 4);
      EXPECT_TRUE(taken->Equals(*async_taken));

      allow = false;
      EXPECT_FALSE(owner->get_record_batch_reader().ok());
      EXPECT_FALSE(owner->get_chunk_reader_async(0).get().ok());
      EXPECT_FALSE(owner->take({0}).ok());
      EXPECT_FALSE(owner->take_async({0}).get().ok());
      EXPECT_GE(denied.load(), 4);

      allow = true;
      auto started = owner->get_chunk_reader_async(0);
      owner->set_keyretriever([](const std::string&) { return std::string{}; });
      EXPECT_FALSE(owner->get_chunk_reader(0).ok());
      ASSERT_AND_ASSIGN(auto previous, std::move(started).get());
      for (auto* reader : {old.get(), async_reader.get(), previous.get()}) {
        ASSERT_AND_ASSIGN(auto chunks, reader->get_chunks_async({0}).get());
        ASSERT_EQ(chunks.size(), 1u);
        EXPECT_TRUE(chunks.front()->Equals(*batch));
      }
    }
  }
}

TEST(FormatReaderCacheEncryptionTest, EncryptedVortexMetadataIsNonCacheableAndSingleKmsInChain) {
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("vortex-meta-noncacheable-"));
  const std::string root = dir->path().ToString();
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, 64, 4, 24, {true, true, true, false}));

  const std::string raw_key(16, 'v');
  api::Properties enc_props;
  ASSERT_EQ(api::SetValue(enc_props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(enc_props, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  enc_props[PROPERTY_WRITER_ENC_ENABLE] = true;
  enc_props[PROPERTY_WRITER_ENC_KEY] = arrow::util::base64_encode(raw_key);
  enc_props[PROPERTY_WRITER_ENC_META] = std::string("vortex-meta-id");
  enc_props[PROPERTY_WRITER_ENC_ALGORITHM] = std::string(ENCRYPTION_ALGORITHM_AES_GCM_V1);

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_VORTEX, schema));
  auto writer = api::Writer::create(root + "/enc_vx", schema, std::move(policy),
                                    std::make_shared<const api::Properties>(enc_props));
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  const auto& file = (*cgs)[0]->files[0];

  api::Properties read_props;
  ASSERT_EQ(api::SetValue(read_props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(read_props, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  ASSERT_EQ(api::SetValue(read_props, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
  auto read_props_ptr = std::make_shared<const api::Properties>(read_props);

  std::atomic<int> kms_calls{0};
  KeyRetriever kr = [&](const std::string&) {
    kms_calls.fetch_add(1);
    return raw_key;
  };

  // Same-chain load_metadata -> create_from_metadata: 1 KMS call total, and metadata->cacheable == false!
  ASSERT_AND_ASSIGN(auto meta, vortex::VortexFormatReader::MetaTrait::load_metadata(file, read_props_ptr, kr));
  EXPECT_FALSE(meta->cacheable);
  EXPECT_EQ(kms_calls.load(), 1);
  ASSERT_AND_ASSIGN(auto reader, vortex::VortexFormatReader::MetaTrait::create_from_metadata(
                                     meta, file, schema, schema->field_names(), ""));
  ASSERT_AND_ASSIGN(auto chunk, reader->get_chunk(0));
  EXPECT_EQ(chunk->num_rows(), batch->num_rows());
  ASSERT_STATUS_OK(reader->set_predicate("id < 8"));
  ASSERT_AND_ASSIGN(auto clone, reader->clone_reader());
  ASSERT_NE(reader.get(), clone.get());
  ASSERT_AND_ASSIGN(auto inherited, clone->get_chunk(0));
  EXPECT_EQ(inherited->num_rows(), 8);
  ASSERT_STATUS_OK(clone->set_predicate("id >= 16"));
  ASSERT_AND_ASSIGN(auto changed, clone->get_chunk(0));
  ASSERT_AND_ASSIGN(auto original, reader->get_chunk(0));
  EXPECT_EQ(changed->num_rows(), 48);
  EXPECT_EQ(original->num_rows(), 8);
  EXPECT_EQ(kms_calls.load(), 1);

  // Attempting to publish this metadata into FormatReaderMetadataCache must be rejected.
  auto cache = FormatReaderMetadataCache<vortex::VortexFormatReader>::Make();
  auto add_st = cache->add(vortex::VortexFormatReader::MetaTrait::cache_key(file, read_props_ptr), meta);
  EXPECT_TRUE(add_st.IsInvalid()) << add_st;
  EXPECT_FALSE(cache->get(vortex::VortexFormatReader::MetaTrait::cache_key(file, read_props_ptr)).has_value());

  // Each callback-only reader must open independently, even while the others are live.
  const auto& cg = (*cgs)[0];
  MetadataCache shared_cache(true);
  const auto calls_before = kms_calls.load();
  ASSERT_AND_ASSIGN(auto auth_cg,
                    api::ColumnGroupReader::create(schema, cg, {"id"}, read_props_ptr, kr, "", shared_cache));
  ASSERT_AND_ASSIGN(auto auth_chunk, auth_cg->get_chunk(0));
  EXPECT_EQ(auth_chunk->num_rows(), batch->num_rows());
  ASSERT_AND_ASSIGN(
      auto async_cg,
      api::ColumnGroupReader::create_async(schema, cg, {"id"}, read_props_ptr, kr, "", shared_cache).get());
  ASSERT_AND_ASSIGN(auto async_chunk, async_cg->get_chunk(0));
  EXPECT_EQ(async_chunk->num_rows(), batch->num_rows());
  ASSERT_AND_ASSIGN(auto lazy,
                    api::ColumnGroupLazyReader::create(schema, cg, read_props_ptr, {"id"}, kr, shared_cache));
  ASSERT_AND_ASSIGN(auto rows, lazy->take({0, 1}, 1));
  EXPECT_EQ(rows->num_rows(), 2);
  EXPECT_EQ(kms_calls.load() - calls_before, 3);
  using Vortex = vortex::VortexFormatReader;
  EXPECT_FALSE(shared_cache.get<Vortex>()->get(Vortex::MetaTrait::cache_key(file, read_props_ptr)).has_value());

  std::atomic<int> refusals{0};
  KeyRetriever refuse = [&](const std::string&) {
    ++refusals;
    return std::string{};
  };
  EXPECT_FALSE(api::ColumnGroupReader::create(schema, cg, {"id"}, read_props_ptr, refuse, "", shared_cache).ok());
  EXPECT_FALSE(
      api::ColumnGroupReader::create_async(schema, cg, {"id"}, read_props_ptr, refuse, "", shared_cache).get().ok());
  ASSERT_AND_ASSIGN(auto denied_lazy,
                    api::ColumnGroupLazyReader::create(schema, cg, read_props_ptr, {"id"}, refuse, shared_cache));
  EXPECT_FALSE(denied_lazy->take({0}, 1).ok());
  EXPECT_EQ(refusals.load(), 3);

  auto unauth_cg = api::ColumnGroupReader::create(schema, cg, {"id"}, read_props_ptr, nullptr, "", shared_cache);
  EXPECT_FALSE(unauth_cg.ok());

  // A keyed reader cannot join the caller's outstanding same-file load.
  using Cache = FormatReaderMetadataCache<Vortex>;
  folly::Promise<Cache::MetadataResult> pending;
  auto flight = shared_cache.get<Vortex>()
                    ->get_or_open_async(Vortex::MetaTrait::cache_key(file), [&] { return pending.getSemiFuture(); })
                    .via(&folly::InlineExecutor::instance());
  auto private_open = api::ColumnGroupReader::create_async(schema, cg, {"id"}, read_props_ptr, kr, "", shared_cache)
                          .via(&folly::InlineExecutor::instance());
  pending.setValue(arrow::Status::IOError("unrelated load"));
  EXPECT_FALSE(std::move(flight).get().ok());
  EXPECT_TRUE(std::move(private_open).get().ok());

  // Paimon direct-file wrapping an encrypted Vortex file: single KMS call across load_metadata -> create_from_metadata
  // AND propagates child_metadata->cacheable == false to block cache publication!
  {
    api::ColumnGroupFile paimon_file = file;
    const std::string paimon_meta_json = R"({"version":1,"read_path":"direct-file","record_count":)" +
                                         std::to_string(batch->num_rows()) +
                                         R"(,"data_format":"vortex","deletion_file":null})";
    paimon_file.properties[api::kPropertyMetadata] = paimon_meta_json;

    std::atomic<int> paimon_kms_calls{0};
    KeyRetriever paimon_kr = [&](const std::string&) {
      paimon_kms_calls.fetch_add(1);
      return raw_key;
    };
    ASSERT_AND_ASSIGN(auto paimon_meta,
                      paimon::PaimonFormatReader::MetaTrait::load_metadata(paimon_file, read_props_ptr, paimon_kr));
    EXPECT_FALSE(paimon_meta->cacheable);
    EXPECT_EQ(paimon_kms_calls.load(), 1);
    ASSERT_AND_ASSIGN(auto paimon_reader, paimon::PaimonFormatReader::MetaTrait::create_from_metadata(
                                              paimon_meta, paimon_file, schema, schema->field_names(), ""));
    ASSERT_AND_ASSIGN(auto paimon_chunk, paimon_reader->get_chunk(0));
    EXPECT_EQ(paimon_chunk->num_rows(), batch->num_rows());
    EXPECT_EQ(paimon_kms_calls.load(), 1);

    auto paimon_cache = FormatReaderMetadataCache<paimon::PaimonFormatReader>::Make();
    EXPECT_TRUE(
        paimon_cache->add(paimon::PaimonFormatReader::MetaTrait::cache_key(paimon_file, read_props_ptr), paimon_meta)
            .IsInvalid());
  }
}

}  // namespace
}  // namespace milvus_storage::test
