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

TEST(FormatReaderCacheEncryptionTest, NewOperationsReauthorizeAndOldReadersKeepTheirRegistration) {
  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("reader-registration-"));
  const auto root = dir->path().ToString();
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema, 0, false, 64, 4, 24, {true, true, true, false}));
  api::Properties props;
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  const std::string key(16, 'v');
  for (const std::string backend : {"cpp", "rust"}) {
    SCOPED_TRACE(backend);
    const std::string format = LOON_FORMAT_PARQUET;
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
    props[PROPERTY_READER_PARQUET_BACKEND] = backend;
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

}  // namespace
}  // namespace milvus_storage::test
