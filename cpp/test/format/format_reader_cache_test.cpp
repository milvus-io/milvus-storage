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

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/io/file.h>
#include <arrow/util/io_util.h>
#include <arrow/util/uri.h>
#include <folly/OperationCancelled.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include "milvus-storage/common/config.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system_producer.h"
#include "milvus-storage/format/column_group_lazy_reader.h"
#include "milvus-storage/format/column_group_reader.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/format/format_reader_cache.h"
#include "milvus-storage/format/deltalake/deltalake_format_reader.h"
#include "milvus-storage/format/iceberg/iceberg_common.h"
#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "milvus-storage/format/lance/lance_common.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "milvus-storage/format/paimon/paimon_format_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/reader.h"
#include "milvus-storage/thread_pool.h"
#include "milvus-storage/writer.h"
#include "iceberg/iceberg_bridge.h"
#include "lance/lance_bridge.h"
#include "paimon/paimon_bridge.h"
#include "parquet/parquet_bridge.h"
#include "deltalake/deltalake_bridge.h"
#include "test_env.h"

namespace milvus_storage::test {
namespace {

using TestMetadataCaches = FormatReaderMetadataCaches<parquet::ParquetFormatReader,
                                                      vortex::VortexFormatReader,
                                                      lance::LanceTableReader,
                                                      iceberg::IcebergFormatReader,
                                                      paimon::PaimonFormatReader,
                                                      deltalake::DeltaLakeFormatReader>;

using ParquetMetadataCache = FormatReaderMetadataCache<parquet::ParquetFormatReader>;
static_assert(!std::is_default_constructible_v<ParquetMetadataCache>);
static_assert(std::same_as<decltype(ParquetMetadataCache::Make()), std::shared_ptr<ParquetMetadataCache>>);

template <typename CacheT>
typename CacheT::MetadataPtr MakeMetadata(std::string cache_key) {
  using Metadata = typename CacheT::Trait::Metadata;

  auto metadata = std::make_shared<Metadata>();
  metadata->cache_key = cache_key;
  metadata->path = "/tmp/" + cache_key;
  typename CacheT::MetadataPtr ptr = metadata;
  return ptr;
}

template <typename Visitor>
arrow::Status VisitMetadataCacheForFormat(const std::string& format, Visitor&& visitor) {
  MetadataCache cache;
  return cache.dispatch(
      format, [&](const auto& typed_cache) -> arrow::Status { return std::forward<Visitor>(visitor)(typed_cache); });
}

template <typename Visitor>
arrow::Status VisitFormatReaderMetadataCachesForFormat(const std::string& format,
                                                       const TestMetadataCaches& caches,
                                                       Visitor&& visitor) {
  if (format == LOON_FORMAT_PARQUET) {
    return std::forward<Visitor>(visitor)(caches.get<parquet::ParquetFormatReader>());
  }
  if (format == LOON_FORMAT_VORTEX) {
    return std::forward<Visitor>(visitor)(caches.get<vortex::VortexFormatReader>());
  }
  if (format == LOON_FORMAT_LANCE_TABLE) {
    return std::forward<Visitor>(visitor)(caches.get<lance::LanceTableReader>());
  }
  if (format == LOON_FORMAT_ICEBERG_TABLE) {
    return std::forward<Visitor>(visitor)(caches.get<iceberg::IcebergFormatReader>());
  }
  if (format == LOON_FORMAT_PAIMON_TABLE) {
    return std::forward<Visitor>(visitor)(caches.get<paimon::PaimonFormatReader>());
  }
  if (format == LOON_FORMAT_DELTALAKE_TABLE) {
    return std::forward<Visitor>(visitor)(caches.get<deltalake::DeltaLakeFormatReader>());
  }
  return arrow::Status::Invalid("Unknown column group format: ", format);
}

arrow::Status ValidateChunkRead(const std::vector<std::shared_ptr<arrow::RecordBatch>>& chunks,
                                const std::vector<std::string>& expected_columns,
                                int64_t expected_rows,
                                const std::shared_ptr<arrow::RecordBatch>& expected_values = nullptr) {
  int64_t actual_rows = 0;
  for (const auto& chunk : chunks) {
    if (!chunk) {
      return arrow::Status::Invalid("chunk reader returned a null record batch");
    }
    if (chunk->num_columns() != static_cast<int>(expected_columns.size())) {
      return arrow::Status::Invalid("unexpected column count: ", chunk->num_columns(), " != ", expected_columns.size());
    }
    if (expected_values && chunk->num_rows() > expected_values->num_rows() - actual_rows) {
      return arrow::Status::Invalid("chunk reader returned more rows than the expected values");
    }
    for (int column_index = 0; column_index < chunk->num_columns(); ++column_index) {
      const auto& expected_name = expected_columns[column_index];
      const auto& actual_name = chunk->schema()->field(column_index)->name();
      if (actual_name != expected_name) {
        return arrow::Status::Invalid("unexpected column name at index ", column_index, ": ", actual_name,
                                      " != ", expected_name);
      }
      if (expected_values) {
        const auto values = expected_values->GetColumnByName(expected_name);
        if (!values || !chunk->column(column_index)->Equals(values->Slice(actual_rows, chunk->num_rows()))) {
          return arrow::Status::Invalid("unexpected values for column ", expected_name, " at row ", actual_rows);
        }
      }
    }
    actual_rows += chunk->num_rows();
  }

  if (actual_rows != expected_rows) {
    return arrow::Status::Invalid("unexpected row count: ", actual_rows, " != ", expected_rows);
  }
  return arrow::Status::OK();
}

arrow::Status ReadProjectedChunks(api::Reader* reader,
                                  const std::vector<std::string>& projected_columns,
                                  int64_t expected_rows,
                                  size_t parallelism,
                                  const std::shared_ptr<arrow::RecordBatch>& expected_values = nullptr) {
  auto needed_columns = std::make_shared<std::vector<std::string>>(projected_columns);
  ARROW_ASSIGN_OR_RAISE(auto chunk_reader, reader->get_chunk_reader(0, needed_columns));

  const auto total_chunks = chunk_reader->total_number_of_chunks();
  if (total_chunks == 0) {
    return arrow::Status::Invalid("chunk reader unexpectedly has no chunks");
  }

  std::vector<int64_t> chunk_indices(total_chunks);
  std::iota(chunk_indices.begin(), chunk_indices.end(), 0);

  ARROW_ASSIGN_OR_RAISE(auto chunks, chunk_reader->get_chunks(chunk_indices, parallelism));
  if (chunks.size() != chunk_indices.size()) {
    return arrow::Status::Invalid("unexpected chunk count: ", chunks.size(), " != ", chunk_indices.size());
  }

  return ValidateChunkRead(chunks, projected_columns, expected_rows, expected_values);
}

struct DeltaCacheFixture {
  std::shared_ptr<api::ColumnGroup> column_group;
  std::shared_ptr<arrow::RecordBatch> expected_values;
};

// Generate a local Delta table rather than using Writer::create: Delta is read-only.
// Each file has its own DV object so the I/O assertion does not depend on whether
// raw bytes from a shared DV container are cached in a future implementation.
arrow::Result<DeltaCacheFixture> WriteDeltaCacheFixture(const std::string& table_path,
                                                        const std::shared_ptr<const api::Properties>& properties,
                                                        int file_count,
                                                        int64_t rows_per_file) {
  using Json = nlohmann::json;
  ARROW_ASSIGN_OR_RAISE(auto schema, CreateTestSchema({true, true, true, false}));
  std::filesystem::create_directories(table_path + "/_delta_log");
  Json fields = Json::array();
  const std::vector<std::string> types{"long", "string", "double"};
  for (int i = 0; i < schema->num_fields(); ++i) {
    fields.push_back(Json{
        {"name", schema->field(i)->name()}, {"type", types[i]}, {"nullable", false}, {"metadata", Json::object()}});
  }
  const auto features = Json::array({"deletionVectors"});
  std::vector<Json> actions{Json{{"protocol",
                                  {{"minReaderVersion", 3},
                                   {"minWriterVersion", 7},
                                   {"readerFeatures", features},
                                   {"writerFeatures", features}}}},
                            Json{{"metaData",
                                  {{"id", "00000000-0000-0000-0000-000000000003"},
                                   {"format", {{"provider", "parquet"}, {"options", Json::object()}}},
                                   {"schemaString", Json{{"type", "struct"}, {"fields", fields}}.dump()},
                                   {"partitionColumns", Json::array()},
                                   {"configuration", Json::object()},
                                   {"createdTime", 0}}}}};
  std::unordered_map<std::string, std::shared_ptr<arrow::RecordBatch>> live_batches;
  for (int file_index = 0; file_index < file_count; ++file_index) {
    const auto name = "part-" + std::to_string(file_index) + ".parquet";
    const auto path = table_path + "/" + name;
    ARROW_ASSIGN_OR_RAISE(auto batch, CreateTestData(schema, file_index * rows_per_file, false, rows_per_file, 4, 50,
                                                     {true, true, true, false}));
    ARROW_ASSIGN_OR_RAISE(auto data, arrow::Table::FromRecordBatches({batch}));
    ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::FileOutputStream::Open(path));
    ARROW_RETURN_NOT_OK(::parquet::arrow::WriteTable(*data, arrow::default_memory_pool(), sink, 32));
    ARROW_RETURN_NOT_OK(sink->Close());

    std::vector<uint64_t> deleted;
    arrow::Int64Builder live;
    for (int64_t row = 0; row < rows_per_file; ++row) {
      // Equal cardinalities but different masks expose cross-file DV cache mixups.
      if (row % 16 == (file_index + 1) % 16) {
        deleted.push_back(row);
      } else {
        ARROW_RETURN_NOT_OK(live.Append(row));
      }
    }
    auto dv = deltalake::ffi::delta_test_deletion_vector({deleted.data(), deleted.size()});
    const auto dv_path = table_path + "/dv-" + std::to_string(file_index) + ".bin";
    ARROW_ASSIGN_OR_RAISE(auto dv_sink, arrow::io::FileOutputStream::Open(dv_path));
    ARROW_RETURN_NOT_OK(dv_sink->Write(dv.bytes.data(), dv.bytes.size()));
    ARROW_RETURN_NOT_OK(dv_sink->Close());
    ARROW_ASSIGN_OR_RAISE(auto dv_uri, arrow::util::UriFromAbsolutePath(dv_path));
    actions.push_back(Json{{"add",
                            {{"path", name},
                             {"partitionValues", Json::object()},
                             {"size", std::filesystem::file_size(path)},
                             {"modificationTime", 0},
                             {"dataChange", true},
                             {"stats", Json{{"numRecords", rows_per_file}}.dump()},
                             {"deletionVector",
                              {{"storageType", "p"},
                               {"pathOrInlineDv", dv_uri},
                               {"offset", dv.offset},
                               {"sizeInBytes", dv.size},
                               {"cardinality", dv.cardinality}}}}}});
    ARROW_ASSIGN_OR_RAISE(auto indices, live.Finish());
    ARROW_ASSIGN_OR_RAISE(auto expected, arrow::compute::Take(arrow::Datum(batch), arrow::Datum(indices)));
    ARROW_ASSIGN_OR_RAISE(auto uri, arrow::util::UriFromAbsolutePath(path));
    live_batches.emplace(std::move(uri), expected.record_batch());
  }
  std::ofstream output(table_path + "/_delta_log/00000000000000000000.json");
  for (const auto& action : actions) output << action.dump() << '\n';
  output.close();
  if (!output.good())
    return arrow::Status::IOError("Cannot write Delta cache fixture log");
  ARROW_ASSIGN_OR_RAISE(auto* format, Format::get(LOON_FORMAT_DELTALAKE_TABLE));
  ARROW_ASSIGN_OR_RAISE(auto files, format->explore(table_path, properties));
  std::vector<std::shared_ptr<arrow::RecordBatch>> expected;
  for (const auto& file : files) {
    const auto found = live_batches.find(file.path);
    if (found == live_batches.end())
      return arrow::Status::Invalid("Unexpected Delta fixture file: ", file.path);
    expected.push_back(found->second);
    live_batches.erase(found);
  }
  if (!live_batches.empty())
    return arrow::Status::Invalid("Delta exploration omitted fixture files");
  // Exploration need not preserve write order; manifest order defines logical indices.
  ARROW_ASSIGN_OR_RAISE(auto values, arrow::ConcatenateRecordBatches(expected, arrow::default_memory_pool()));
  return DeltaCacheFixture{std::make_shared<api::ColumnGroup>(
                               api::ColumnGroup{schema->field_names(), LOON_FORMAT_DELTALAKE_TABLE, std::move(files)}),
                           std::move(values)};
}

TEST(DeltaCacheValueValidationTest, ChecksEachProjectedColumnInsteadOfOnlyCounts) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto expected, CreateTestData(schema, 0, false, 3, 4, 50, {true, true, true, false}));
  ASSERT_AND_ASSIGN(auto wrong_mask, CreateTestData(schema, 1, false, 3, 4, 50, {true, true, true, false}));
  for (int i = 0; i < schema->num_fields(); ++i) {
    const std::vector<std::string> columns{schema->field(i)->name()};
    ASSERT_AND_ASSIGN(auto correct, expected->SelectColumns({i}));
    ASSERT_AND_ASSIGN(auto wrong, wrong_mask->SelectColumns({i}));
    EXPECT_TRUE(ValidateChunkRead({correct}, columns, 3, expected).ok());
    EXPECT_FALSE(ValidateChunkRead({wrong}, columns, 3, expected).ok());
  }
}

TEST(DeltaCacheValueValidationTest, ChecksOrderAcrossChunkBoundaries) {
  ASSERT_AND_ASSIGN(auto schema, CreateTestSchema({true, true, true, false}));
  ASSERT_AND_ASSIGN(auto expected, CreateTestData(schema, 0, false, 3, 4, 50, {true, true, true, false}));
  const auto names = schema->field_names();
  EXPECT_TRUE(ValidateChunkRead({expected->Slice(0, 1), expected->Slice(1)}, names, 3, expected).ok());
  EXPECT_FALSE(ValidateChunkRead({expected->Slice(1), expected->Slice(0, 1)}, names, 3, expected).ok());
  EXPECT_FALSE(ValidateChunkRead({expected, expected}, names, 6, expected).ok());
}

std::vector<std::string> StressProjection(int thread_index, int64_t iteration) {
  switch ((thread_index + iteration) % 3) {
    case 0:
      return {"id"};
    case 1:
      return {"value"};
    default:
      return {"id", "name", "value"};
  }
}

template <typename CacheT>
arrow::Status RunThrowingLoaderNotifiesWaitersAndAllowsRetry(const std::shared_ptr<CacheT>& cache) {
  using MetadataPtr = typename CacheT::MetadataPtr;
  const std::string key = "throwing-loader-retry";
  auto metadata = MakeMetadata<CacheT>(key);

  std::mutex mutex;
  std::condition_variable cv;
  bool loader_entered = false;
  bool waiter_started = false;
  bool release_loader = false;

  std::promise<arrow::Result<MetadataPtr>> first_promise;
  auto first_call = first_promise.get_future();
  std::thread first_thread([&, promise = std::move(first_promise)]() mutable {
    promise.set_value(cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> {
      std::unique_lock<std::mutex> lock(mutex);
      loader_entered = true;
      cv.notify_all();
      cv.wait(lock, [&]() { return release_loader; });
      throw std::runtime_error("metadata loader exploded");
    }));
  });

  {
    std::unique_lock<std::mutex> lock(mutex);
    if (!cv.wait_for(lock, std::chrono::seconds(5), [&]() { return loader_entered; })) {
      release_loader = true;
      cv.notify_all();
      first_thread.join();
      return arrow::Status::Invalid("timed out waiting for first metadata loader");
    }
  }

  std::promise<arrow::Result<MetadataPtr>> waiter_promise;
  auto waiter_call = waiter_promise.get_future();
  std::thread waiter_thread([&, promise = std::move(waiter_promise)]() mutable {
    {
      std::lock_guard<std::mutex> lock(mutex);
      waiter_started = true;
    }
    cv.notify_all();
    promise.set_value(cache->get_or_open(
        key, [&]() -> arrow::Result<MetadataPtr> { return arrow::Status::Invalid("waiter must not run loader"); }));
  });

  {
    std::unique_lock<std::mutex> lock(mutex);
    if (!cv.wait_for(lock, std::chrono::seconds(5), [&]() { return waiter_started; })) {
      release_loader = true;
      cv.notify_all();
      first_thread.join();
      waiter_thread.join();
      return arrow::Status::Invalid("timed out waiting for metadata cache waiter");
    }
    release_loader = true;
  }
  cv.notify_all();

  first_thread.join();
  waiter_thread.join();

  auto first_result = first_call.get();
  auto waiter_result = waiter_call.get();
  if (first_result.ok()) {
    return arrow::Status::Invalid("throwing metadata loader unexpectedly succeeded");
  }
  if (waiter_result.ok()) {
    return arrow::Status::Invalid("waiter unexpectedly succeeded after throwing metadata loader");
  }
  if (cache->get(key).has_value()) {
    return arrow::Status::Invalid("throwing metadata loader poisoned cache entry");
  }

  ARROW_ASSIGN_OR_RAISE(auto retried,
                        cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> { return metadata; }));
  if (retried.get() != metadata.get()) {
    return arrow::Status::Invalid("retried metadata pointer mismatch");
  }
  return arrow::Status::OK();
}

template <typename CacheT>
arrow::Status RunSingleflightsConcurrentSameKey(const std::shared_ptr<CacheT>& cache) {
  using MetadataPtr = typename CacheT::MetadataPtr;
  const std::string key = "concurrent-singleflight";
  auto metadata = MakeMetadata<CacheT>(key);
  constexpr int kThreadCount = 8;

  std::atomic<int> loader_calls{0};
  std::atomic<int> calls_started{0};
  int threads_ready = 0;
  bool start = false;
  bool loader_entered = false;
  bool release_loader = false;
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<arrow::Status> statuses(kThreadCount);
  std::vector<MetadataPtr> results(kThreadCount);
  std::vector<std::thread> threads;
  threads.reserve(kThreadCount);

  for (int i = 0; i < kThreadCount; ++i) {
    threads.emplace_back([&, i]() {
      {
        std::unique_lock<std::mutex> lock(mutex);
        ++threads_ready;
        cv.notify_all();
        cv.wait(lock, [&]() { return start; });
      }

      ++calls_started;
      cv.notify_all();

      auto result = cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> {
        ++loader_calls;
        std::unique_lock<std::mutex> lock(mutex);
        loader_entered = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_loader; });
        return metadata;
      });

      statuses[i] = result.status();
      if (result.ok()) {
        results[i] = result.ValueOrDie();
      }
    });
  }

  {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&]() { return threads_ready == kThreadCount; });
    start = true;
    cv.notify_all();
    if (!cv.wait_for(lock, std::chrono::seconds(5),
                     [&]() { return loader_entered && calls_started.load() == kThreadCount; })) {
      release_loader = true;
      cv.notify_all();
      lock.unlock();
      for (auto& thread : threads) {
        thread.join();
      }
      return arrow::Status::Invalid("timed out waiting for concurrent metadata cache callers");
    }
    release_loader = true;
  }
  cv.notify_all();

  for (auto& thread : threads) {
    thread.join();
  }

  if (loader_calls.load() != 1) {
    return arrow::Status::Invalid("expected one metadata loader call, got ", loader_calls.load());
  }
  for (int i = 0; i < kThreadCount; ++i) {
    if (!statuses[i].ok()) {
      return arrow::Status::Invalid("metadata cache caller ", i, " failed: ", statuses[i].ToString());
    }
    if (results[i].get() != metadata.get()) {
      return arrow::Status::Invalid("metadata cache caller ", i, " got unexpected metadata pointer");
    }
  }
  return arrow::Status::OK();
}

template <typename CacheT>
arrow::Status RunAsyncDefersLookupAndLoaderUntilConsumed(const std::shared_ptr<CacheT>& cache) {
  using MetadataPtr = typename CacheT::MetadataPtr;
  const std::string key = "async-deferred-load";
  auto loader_metadata = MakeMetadata<CacheT>(key + "-loader");
  auto cached_metadata = MakeMetadata<CacheT>(key + "-cached");
  int loader_calls = 0;

  auto future = cache->get_or_open_async(key, [&]() -> folly::SemiFuture<arrow::Result<MetadataPtr>> {
    ++loader_calls;
    return folly::makeSemiFuture(arrow::Result<MetadataPtr>(loader_metadata));
  });

  if (loader_calls != 0) {
    return arrow::Status::Invalid("async metadata loader ran before future consumption");
  }
  ARROW_RETURN_NOT_OK(cache->add(key, cached_metadata));

  auto result = std::move(future).get();
  if (!result.ok()) {
    return result.status();
  }
  if (loader_calls != 0) {
    return arrow::Status::Invalid("async metadata loader ignored cache entry added before future consumption");
  }
  if (result.ValueOrDie().get() != cached_metadata.get()) {
    return arrow::Status::Invalid("async metadata lookup did not observe cache entry added before consumption");
  }
  return arrow::Status::OK();
}

template <typename CacheT>
arrow::Status RunAsyncFutureKeepsCacheAliveUntilCompletion() {
  using MetadataPtr = typename CacheT::MetadataPtr;
  const std::string key = "async-cache-lifetime";
  auto metadata = MakeMetadata<CacheT>(key);
  auto cache = CacheT::Make();
  std::weak_ptr<CacheT> weak_cache = cache;

  {
    auto future = cache->get_or_open_async(key, [metadata]() -> folly::SemiFuture<arrow::Result<MetadataPtr>> {
      return folly::makeSemiFuture(arrow::Result<MetadataPtr>(metadata));
    });
    cache.reset();

    if (weak_cache.expired()) {
      return arrow::Status::Invalid("async metadata future did not keep cache alive before consumption");
    }

    ARROW_ASSIGN_OR_RAISE(auto loaded_metadata, std::move(future).get());
    if (loaded_metadata.get() != metadata.get()) {
      return arrow::Status::Invalid("async metadata future returned unexpected metadata");
    }
  }

  if (!weak_cache.expired()) {
    return arrow::Status::Invalid("async metadata future retained cache after completion");
  }
  return arrow::Status::OK();
}

template <typename CacheT>
arrow::Status RunSyncLeaderSharesInFlightWithAsyncWaiter(const std::shared_ptr<CacheT>& cache) {
  using MetadataPtr = typename CacheT::MetadataPtr;
  const std::string key = "sync-leader-async-waiter";
  auto metadata = MakeMetadata<CacheT>(key);

  std::mutex mutex;
  std::condition_variable cv;
  bool loader_entered = false;
  bool release_loader = false;
  int sync_loader_calls = 0;
  int async_loader_calls = 0;

  std::promise<arrow::Result<MetadataPtr>> sync_result_promise;
  auto sync_result_future = sync_result_promise.get_future();
  std::thread sync_thread([&, promise = std::move(sync_result_promise)]() mutable {
    promise.set_value(cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> {
      ++sync_loader_calls;
      std::unique_lock<std::mutex> lock(mutex);
      loader_entered = true;
      cv.notify_all();
      cv.wait(lock, [&]() { return release_loader; });
      return metadata;
    }));
  });

  {
    std::unique_lock<std::mutex> lock(mutex);
    if (!cv.wait_for(lock, std::chrono::seconds(5), [&]() { return loader_entered; })) {
      release_loader = true;
      cv.notify_all();
      lock.unlock();
      sync_thread.join();
      return arrow::Status::Invalid("timed out waiting for synchronous metadata loader");
    }
  }

  auto async_result_future =
      std::move(cache->get_or_open_async(key, [&]() -> folly::SemiFuture<arrow::Result<MetadataPtr>> {
        ++async_loader_calls;
        return folly::makeSemiFuture(
            arrow::Result<MetadataPtr>(arrow::Status::Invalid("async waiter must not run loader")));
      })).toUnsafeFuture();
  if (async_result_future.isReady()) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      release_loader = true;
    }
    cv.notify_all();
    sync_thread.join();
    return arrow::Status::Invalid("async metadata waiter completed before synchronous leader");
  }

  {
    std::lock_guard<std::mutex> lock(mutex);
    release_loader = true;
  }
  cv.notify_all();
  sync_thread.join();

  auto sync_result = sync_result_future.get();
  auto async_result = std::move(async_result_future).get();
  if (!sync_result.ok()) {
    return sync_result.status();
  }
  if (!async_result.ok()) {
    return async_result.status();
  }
  if (sync_loader_calls != 1 || async_loader_calls != 0) {
    return arrow::Status::Invalid("sync/async singleflight ran unexpected loaders: sync=", sync_loader_calls,
                                  ", async=", async_loader_calls);
  }
  if (sync_result.ValueOrDie().get() != metadata.get() || async_result.ValueOrDie().get() != metadata.get()) {
    return arrow::Status::Invalid("sync leader and async waiter received different metadata");
  }
  return arrow::Status::OK();
}

template <typename CacheT>
arrow::Status RunAsyncLeaderDoesNotBlockSyncFollower(const std::shared_ptr<CacheT>& cache) {
  using MetadataPtr = typename CacheT::MetadataPtr;
  const std::string key = "async-leader-sync-waiter";
  auto async_metadata = MakeMetadata<CacheT>(key + "-async");
  auto sync_metadata = MakeMetadata<CacheT>(key + "-sync");
  auto loader_promise = std::make_shared<folly::Promise<arrow::Result<MetadataPtr>>>();
  int async_loader_calls = 0;
  int sync_loader_calls = 0;

  auto async_result_future =
      std::move(cache->get_or_open_async(key, [&]() -> folly::SemiFuture<arrow::Result<MetadataPtr>> {
        ++async_loader_calls;
        return loader_promise->getSemiFuture();
      })).toUnsafeFuture();
  if (async_loader_calls != 1 || async_result_future.isReady()) {
    return arrow::Status::Invalid("async metadata leader did not start as expected");
  }

  std::promise<arrow::Result<MetadataPtr>> sync_result_promise;
  auto sync_result_future = sync_result_promise.get_future();
  std::thread sync_thread([&, promise = std::move(sync_result_promise)]() mutable {
    promise.set_value(cache->get_or_open(key, [&]() -> arrow::Result<MetadataPtr> {
      ++sync_loader_calls;
      return sync_metadata;
    }));
  });

  // A synchronous caller must not block behind an async leader: the async
  // completion may require the same executor thread currently running the sync call.
  if (sync_result_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    loader_promise->setValue(arrow::Result<MetadataPtr>(async_metadata));
    sync_thread.join();
    (void)std::move(async_result_future).get();
    return arrow::Status::Invalid("sync metadata follower blocked behind async leader");
  }

  sync_thread.join();
  auto sync_result = sync_result_future.get();
  if (!sync_result.ok()) {
    return sync_result.status();
  }

  loader_promise->setValue(arrow::Result<MetadataPtr>(async_metadata));
  auto async_result = std::move(async_result_future).get();
  if (!async_result.ok()) {
    return async_result.status();
  }

  if (async_loader_calls != 1 || sync_loader_calls != 1) {
    return arrow::Status::Invalid("async leader and sync follower ran unexpected loaders: async=", async_loader_calls,
                                  ", sync=", sync_loader_calls);
  }
  if (sync_result.ValueOrDie().get() != sync_metadata.get() || async_result.ValueOrDie().get() != sync_metadata.get()) {
    return arrow::Status::Invalid("async leader and sync follower did not converge on cached sync metadata");
  }
  return arrow::Status::OK();
}

template <typename CacheT>
arrow::Status RunAsyncLeaderTimeoutNotifiesWaitersAndAllowsRetry(const std::shared_ptr<CacheT>& cache) {
  using MetadataResult = typename CacheT::MetadataResult;
  const std::string key = "async-leader-timeout";
  auto metadata = MakeMetadata<CacheT>(key);
  folly::Promise<MetadataResult> loader_promise;
  std::optional<folly::Future<MetadataResult>> follower;
  int loader_calls = 0;

  auto leader = cache->get_or_open_async(key, [&]() -> folly::SemiFuture<MetadataResult> {
    ++loader_calls;
    // Subscribe while the leader is loading, before its timed wait detaches.
    follower.emplace(std::move(cache->get_or_open_async(key, [&]() -> folly::SemiFuture<MetadataResult> {
                       ++loader_calls;
                       return folly::makeSemiFuture(MetadataResult(arrow::Status::Invalid("follower ran loader")));
                     })).toUnsafeFuture());
    return loader_promise.getSemiFuture();
  });
  try {
    (void)std::move(leader).get(std::chrono::milliseconds(5));
    return arrow::Status::Invalid("pending metadata leader unexpectedly completed before timeout");
  } catch (const folly::FutureTimeout&) {
  }

  // Resolving the loader after timeout destroys the abandoned continuation.
  // Its singleflight must be completed even though the leader no longer waits.
  loader_promise.setValue(MetadataResult(metadata));
  try {
    auto follower_result = std::move(*follower).get(std::chrono::seconds(1));
    if (!follower_result.status().IsCancelled()) {
      return arrow::Status::Invalid("abandoned metadata leader did not cancel its follower: ",
                                    follower_result.status().ToString());
    }
  } catch (const folly::FutureTimeout&) {
    return arrow::Status::Invalid("abandoned metadata leader stranded its follower");
  }
  if (cache->get(key).has_value()) {
    return arrow::Status::Invalid("abandoned metadata leader populated cache");
  }

  ARROW_ASSIGN_OR_RAISE(auto retried,
                        std::move(cache->get_or_open_async(key, [&]() -> folly::SemiFuture<MetadataResult> {
                          ++loader_calls;
                          return folly::makeSemiFuture(MetadataResult(metadata));
                        })).get(std::chrono::seconds(1)));
  if (loader_calls != 2 || retried.get() != metadata.get()) {
    return arrow::Status::Invalid("metadata retry after timeout did not run a fresh loader");
  }
  return arrow::Status::OK();
}

}  // namespace

class FormatReaderMetadataCacheParamTest : public ::testing::TestWithParam<std::string> {};

class FormatReaderMetadataCacheIOTest : public ::testing::TestWithParam<std::string> {
  protected:
  void SetUp() override {
    if (IsCloudEnv()) {
      GTEST_SKIP() << "Exact footer I/O assertions use local files";
    }
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_EQ(api::SetValue(properties_, PROPERTY_FS_ROOT_PATH, "/"), std::nullopt);
    ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "true"), std::nullopt);
    ASSERT_EQ(api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "32"), std::nullopt);
    ASSERT_AND_ASSIGN(fs_config_, GetFileSystemConfig(std::make_shared<const api::Properties>(properties_)));
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));
    ASSERT_AND_ASSIGN(schema_, CreateTestSchema({true, true, true, false}));
    base_path_ = (std::filesystem::temp_directory_path() /
                  ("milvus-storage-cache-io-" + GetParam() + "-" +
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                     .string();
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));
    ThreadPoolHolder::WithSingleton(4);
  }

  void TearDown() override {
    if (fs_) {
      ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
      ThreadPoolHolder::Release();
    }
  }

  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::string base_path_;
  api::Properties properties_;
  ArrowFileSystemConfig fs_config_;
};

class FormatReaderMetadataCacheStressTest : public ::testing::TestWithParam<std::string> {
  protected:
  void SetUp() override {
    ASSERT_STATUS_OK(InitTestProperties(properties_));
    ASSERT_AND_ASSIGN(fs_config_, GetFileSystemConfig(std::make_shared<const api::Properties>(properties_)));
    if (fs_config_.storage_type == "local") {
      // The native Iceberg test writer canonicalizes every recorded file URI.
      // Bind the reader to the same root, including /tmp symlinks on macOS.
      std::error_code error;
      const auto root = std::filesystem::weakly_canonical(fs_config_.root_path, error);
      ASSERT_FALSE(error) << error.message();
      fs_config_.root_path = root.string();
      ASSERT_EQ(api::SetValue(properties_, PROPERTY_FS_ROOT_PATH, fs_config_.root_path.c_str()), std::nullopt);
    }
    ASSERT_AND_ASSIGN(fs_, GetFileSystem(std::make_shared<const api::Properties>(properties_)));
    ASSERT_STATUS_OK(MirrorDefaultExternalFilesystemConfig());

    base_path_ = GetTestBasePath("format-reader-cache-stress-" + GetParam());
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ASSERT_STATUS_OK(CreateTestDir(fs_, base_path_));

    api::SetValue(properties_, PROPERTY_READER_METADATA_CACHE_ENABLE, "true");
    api::SetValue(properties_, PROPERTY_READER_LOGICAL_CHUNK_ROWS, "32");
    api::SetValue(properties_, PROPERTY_WRITER_FILE_ROLLING_SIZE, "1");

    ThreadPoolHolder::WithSingleton(kReadParallelism);
  }

  void TearDown() override {
    ASSERT_STATUS_OK(DeleteTestDir(fs_, base_path_));
    ThreadPoolHolder::Release();
  }

  arrow::Result<std::shared_ptr<api::ColumnGroups>> WriteStressData(const std::string& format) {
    ARROW_ASSIGN_OR_RAISE(auto schema, CreateTestSchema({true, true, true, false}));
    schema_ = schema;

    if (format == LOON_FORMAT_ICEBERG_TABLE) {
      return WriteIcebergStressData();
    }
    if (format == LOON_FORMAT_DELTALAKE_TABLE) {
      const auto path = (LocalRootPath() / base_path_ / "delta").string();
      ARROW_ASSIGN_OR_RAISE(
          auto fixture, WriteDeltaCacheFixture(path, std::make_shared<const api::Properties>(properties_), kBatchCount,
                                               kRowsPerBatch));
      delta_expected_ = std::move(fixture.expected_values);
      schema_ = delta_expected_->schema();
      return std::make_shared<api::ColumnGroups>(api::ColumnGroups{std::move(fixture.column_group)});
    }

    ARROW_ASSIGN_OR_RAISE(auto policy, CreateSinglePolicy(format, schema_));
    auto writer = api::Writer::create(base_path_, schema_, std::move(policy),
                                      std::make_shared<const api::Properties>(properties_));
    if (!writer) {
      return arrow::Status::Invalid("Writer::create returned null");
    }

    for (int batch_index = 0; batch_index < kBatchCount; ++batch_index) {
      ARROW_ASSIGN_OR_RAISE(auto batch, CreateTestData(schema_, batch_index * kRowsPerBatch, false, kRowsPerBatch));
      ARROW_RETURN_NOT_OK(writer->write(batch));
      if (batch_index + 1 < kBatchCount) {
        ARROW_RETURN_NOT_OK(writer->flush());
      }
    }

    return writer->close();
  }

  arrow::Status MirrorDefaultExternalFilesystemConfig() {
    if (fs_config_.storage_type != "remote") {
      return arrow::Status::OK();
    }

    auto set_extfs = [this](const std::string& key, const std::string& value) -> arrow::Status {
      auto error = api::SetValue(properties_, ("extfs.default." + key).c_str(), value.c_str());
      if (error) {
        return arrow::Status::Invalid(*error);
      }
      return arrow::Status::OK();
    };

    ARROW_RETURN_NOT_OK(set_extfs("storage_type", fs_config_.storage_type));
    ARROW_RETURN_NOT_OK(set_extfs("cloud_provider", fs_config_.cloud_provider));
    ARROW_RETURN_NOT_OK(set_extfs("address", fs_config_.address));
    ARROW_RETURN_NOT_OK(set_extfs("bucket_name", fs_config_.bucket_name));
    ARROW_RETURN_NOT_OK(set_extfs("region", fs_config_.region));
    ARROW_RETURN_NOT_OK(set_extfs("root_path", fs_config_.root_path));
    ARROW_RETURN_NOT_OK(set_extfs("use_ssl", fs_config_.use_ssl ? "true" : "false"));
    ARROW_RETURN_NOT_OK(set_extfs("use_iam", fs_config_.use_iam ? "true" : "false"));
    if (!fs_config_.access_key_id.empty()) {
      ARROW_RETURN_NOT_OK(set_extfs("access_key_id", fs_config_.access_key_id));
    }
    if (!fs_config_.access_key_value.empty()) {
      ARROW_RETURN_NOT_OK(set_extfs("access_key_value", fs_config_.access_key_value));
    }
    if (!fs_config_.role_arn.empty()) {
      ARROW_RETURN_NOT_OK(set_extfs("role_arn", fs_config_.role_arn));
    }
    if (!fs_config_.session_name.empty()) {
      ARROW_RETURN_NOT_OK(set_extfs("session_name", fs_config_.session_name));
    }
    if (!fs_config_.external_id.empty()) {
      ARROW_RETURN_NOT_OK(set_extfs("external_id", fs_config_.external_id));
    }
    if (fs_config_.load_frequency > 0) {
      ARROW_RETURN_NOT_OK(set_extfs("load_frequency", std::to_string(fs_config_.load_frequency)));
    }
    if (!fs_config_.gcp_target_service_account.empty()) {
      ARROW_RETURN_NOT_OK(set_extfs("gcp_target_service_account", fs_config_.gcp_target_service_account));
    }
    return arrow::Status::OK();
  }

  arrow::Result<std::shared_ptr<api::ColumnGroups>> WriteIcebergStressData() const {
    ARROW_ASSIGN_OR_RAISE(auto table_uri, MakeIcebergTableUri(base_path_ + "/iceberg"));

    ARROW_ASSIGN_OR_RAISE(auto storage_options, iceberg::ToWriterOptions(fs_config_));
    ARROW_ASSIGN_OR_RAISE(auto table_info,
                          iceberg::CreateTestTable(table_uri, kExpectedRows, false, {}, storage_options));
    ARROW_ASSIGN_OR_RAISE(auto file_infos, iceberg::PlanFiles(table_info.metadata_location, table_info.snapshot_id, fs_,
                                                              iceberg::ToReaderOptions(fs_config_)));

    if (file_infos.empty()) {
      return arrow::Status::Invalid("Iceberg PlanFiles returned no files");
    }

    auto column_group = std::make_shared<api::ColumnGroup>();
    column_group->columns = {"id", "name", "value"};
    column_group->format = LOON_FORMAT_ICEBERG_TABLE;
    for (const auto& file_info : file_infos) {
      std::unordered_map<std::string, std::string> file_properties;
      if (!file_info.delete_metadata_json.empty()) {
        file_properties[api::kPropertyMetadata] =
            fs_config_.storage_type == "local"
                ? std::string(file_info.delete_metadata_json.begin(), file_info.delete_metadata_json.end())
                : iceberg::ConvertDeleteMetadataPaths(file_info.delete_metadata_json, fs_config_.address);
      }

      auto data_file_path = file_info.data_file_path;
      if (fs_config_.storage_type == "local") {
        data_file_path = LocalReadablePath(data_file_path);
      } else {
        data_file_path = iceberg::ToMilvusUri(data_file_path, fs_config_.address);
      }
      column_group->files.emplace_back(api::ColumnGroupFile{
          std::move(data_file_path), 0, static_cast<int64_t>(file_info.record_count), std::move(file_properties)});
    }

    auto column_groups = std::make_shared<api::ColumnGroups>();
    column_groups->emplace_back(std::move(column_group));
    return column_groups;
  }

  arrow::Result<std::string> MakeIcebergTableUri(const std::string& relative_path) const {
    if (fs_config_.storage_type == "local") {
      return AbsoluteLocalPath(relative_path);
    }
    if (fs_config_.bucket_name.empty()) {
      return arrow::Status::Invalid("BUCKET_NAME env var must be set for remote Iceberg stress test");
    }

    if (fs_config_.cloud_provider == kCloudProviderAzure) {
      return "abfss://" + fs_config_.bucket_name + "/" + relative_path;
    }
    if (fs_config_.cloud_provider == kCloudProviderGCP) {
      return "gs://" + fs_config_.bucket_name + "/" + relative_path;
    }
    if (fs_config_.cloud_provider == kCloudProviderAliyun) {
      return "oss://" + fs_config_.bucket_name + "/" + relative_path;
    }
    if (fs_config_.cloud_provider == kCloudProviderTencent) {
      return "cos://" + fs_config_.bucket_name + "/" + relative_path;
    }
    return "s3://" + fs_config_.bucket_name + "/" + relative_path;
  }

  std::string AbsoluteLocalPath(const std::string& relative_path) const {
    return (LocalRootPath() / relative_path).lexically_normal().string();
  }

  std::filesystem::path LocalRootPath() const {
    std::filesystem::path root(fs_config_.root_path);
    if (root.is_relative()) {
      root = std::filesystem::absolute(root);
    }
    std::error_code error;
    auto canonical_root = std::filesystem::weakly_canonical(root, error);
    return error ? root.lexically_normal() : canonical_root;
  }

  std::string LocalReadablePath(const std::string& path) const {
    auto root = LocalRootPath().string();
    std::filesystem::path local_path(path);
    std::error_code error;
    auto canonical_path = std::filesystem::weakly_canonical(local_path, error);
    auto normalized_path = (error ? local_path.lexically_normal() : canonical_path).string();
    auto prefix = root + "/";
    if (normalized_path.rfind(prefix, 0) == 0) {
      return normalized_path.substr(prefix.size());
    }
    return normalized_path;
  }

  arrow::Result<std::vector<int64_t>> RunConcurrentReadStress(api::Reader* reader) const {
    if (!reader) {
      return arrow::Status::Invalid("Cannot run stress read with null reader");
    }

    int threads_ready = 0;
    bool start = false;
    std::chrono::steady_clock::time_point deadline;
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<arrow::Status> statuses(kThreadCount, arrow::Status::OK());
    std::vector<int64_t> iterations(kThreadCount, 0);
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);
    const auto expected_rows = delta_expected_ ? delta_expected_->num_rows() : kExpectedRows;

    for (int thread_index = 0; thread_index < kThreadCount; ++thread_index) {
      threads.emplace_back([&, thread_index]() {
        {
          std::unique_lock<std::mutex> lock(mutex);
          ++threads_ready;
          cv.notify_all();
          cv.wait(lock, [&]() { return start; });
        }

        int64_t iteration = 0;
        do {
          auto status = ReadProjectedChunks(reader, StressProjection(thread_index, iteration), expected_rows,
                                            kReadParallelism, delta_expected_);
          if (!status.ok()) {
            statuses[thread_index] = std::move(status);
            break;
          }
          ++iteration;
        } while (std::chrono::steady_clock::now() < deadline);
        iterations[thread_index] = iteration;
      });
    }

    {
      std::unique_lock<std::mutex> lock(mutex);
      cv.wait(lock, [&]() { return threads_ready == kThreadCount; });
      deadline = std::chrono::steady_clock::now() + kStressDuration;
      start = true;
    }
    cv.notify_all();

    for (auto& thread : threads) {
      thread.join();
    }

    for (int thread_index = 0; thread_index < kThreadCount; ++thread_index) {
      if (!statuses[thread_index].ok()) {
        return arrow::Status::Invalid("stress thread ", thread_index, " failed after ", iterations[thread_index],
                                      " iterations: ", statuses[thread_index].ToString());
      }
      if (iterations[thread_index] <= 0) {
        return arrow::Status::Invalid("stress thread ", thread_index, " completed no read iterations");
      }
    }

    return iterations;
  }

  static constexpr int kBatchCount = 4;
  static constexpr int64_t kRowsPerBatch = 128;
  static constexpr int64_t kExpectedRows = kBatchCount * kRowsPerBatch;
  static constexpr int kThreadCount = 8;
  static constexpr auto kStressDuration = std::chrono::seconds(30);
  static constexpr size_t kReadParallelism = 4;

  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
  std::shared_ptr<arrow::RecordBatch> delta_expected_;
  std::string base_path_;
  api::Properties properties_;
  ArrowFileSystemConfig fs_config_;
};

TEST_P(FormatReaderMetadataCacheParamTest, TypedCachesAreStableAndSharedAcrossCopies) {
  const MetadataCache default_cache;
  EXPECT_TRUE(default_cache.enabled());
  TestMetadataCaches caches;
  const auto caches_copy = caches;
  ASSERT_STATUS_OK(VisitFormatReaderMetadataCachesForFormat(GetParam(), caches, [&](const auto& typed_cache) {
    using CacheT = std::decay_t<decltype(*typed_cache)>;
    using ReaderT = typename CacheT::ReaderType;
    if (!typed_cache) {
      return arrow::Status::Invalid("format reader metadata caches returned null typed cache");
    }
    EXPECT_EQ(typed_cache.get(), caches.get<ReaderT>().get());
    EXPECT_EQ(typed_cache.get(), caches_copy.get<ReaderT>().get());

    for (const bool enabled : {false, true}) {
      SCOPED_TRACE(enabled ? "enabled" : "disabled");
      MetadataCache original(enabled);
      const auto copy = original;
      EXPECT_EQ(original.enabled(), enabled);
      EXPECT_EQ(copy.enabled(), enabled);
      const auto original_cache = original.get<ReaderT>();
      const auto copied_cache = copy.get<ReaderT>();
      if (!original_cache || !copied_cache) {
        return arrow::Status::Invalid("metadata cache or its copy returned null typed cache");
      }
      ARROW_ASSIGN_OR_RAISE(
          auto dispatched,
          original.dispatch(GetParam(), [](const auto& cache) -> arrow::Result<const void*> { return cache.get(); }));
      EXPECT_EQ(dispatched, original_cache.get());
      EXPECT_EQ(original_cache.get(), copied_cache.get());

      const std::string key = "shared-cache-copy";
      const auto metadata = MakeMetadata<CacheT>(key);
      ARROW_RETURN_NOT_OK(original_cache->add(key, metadata));
      const auto cached = copied_cache->get(key);
      EXPECT_TRUE(cached.has_value());
      if (cached) {
        EXPECT_EQ(cached->get(), metadata.get());
      }
    }
    return arrow::Status::OK();
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, GetOrOpenCachesLoaderResult) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    const std::string key = "metadata-cache-hit";
    auto metadata = MakeMetadata<CacheT>(key);
    int loader_calls = 0;

    ARROW_ASSIGN_OR_RAISE(auto first_metadata,
                          cache->get_or_open(key, [&]() -> arrow::Result<typename CacheT::MetadataPtr> {
                            ++loader_calls;
                            return metadata;
                          }));
    ARROW_ASSIGN_OR_RAISE(auto second_metadata,
                          cache->get_or_open(key, [&]() -> arrow::Result<typename CacheT::MetadataPtr> {
                            ++loader_calls;
                            return MakeMetadata<CacheT>("unexpected");
                          }));

    EXPECT_EQ(loader_calls, 1);
    EXPECT_EQ(first_metadata.get(), metadata.get());
    EXPECT_EQ(second_metadata.get(), metadata.get());
    return arrow::Status::OK();
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, AddRejectsNullMetadataAndLeavesKeyAbsent) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    const std::string key = "null-add";
    typename CacheT::MetadataPtr null_metadata;

    auto status = cache->add(key, null_metadata);

    EXPECT_TRUE(status.IsInvalid()) << status.ToString();
    EXPECT_FALSE(cache->get(key).has_value());
    return arrow::Status::OK();
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, FailedLoadsDoNotPoisonCacheAndAllowRetry) {
  enum class Failure { kStatus, kNullMetadata, kThrownException, kExceptionalFuture, kOutOfMemory, kCancelled };
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    using MetadataResult = typename CacheT::MetadataResult;
    for (const bool asynchronous : {false, true}) {
      for (const auto failure : {Failure::kStatus, Failure::kNullMetadata, Failure::kThrownException,
                                 Failure::kExceptionalFuture, Failure::kOutOfMemory, Failure::kCancelled}) {
        if (!asynchronous && failure == Failure::kExceptionalFuture) {
          continue;
        }
        SCOPED_TRACE(::testing::Message() << "async=" << asynchronous << ", failure=" << static_cast<int>(failure));
        const auto key = std::to_string(asynchronous) + "-failure-" + std::to_string(static_cast<int>(failure));
        const auto metadata = MakeMetadata<CacheT>(key);
        int loader_calls = 0;
        auto fail = [&]() -> MetadataResult {
          ++loader_calls;
          if (failure == Failure::kStatus) {
            return arrow::Status::Invalid("original metadata loader failure");
          }
          if (failure == Failure::kNullMetadata) {
            return typename CacheT::MetadataPtr{};
          }
          if (failure == Failure::kOutOfMemory) {
            throw std::bad_alloc();
          }
          if (failure == Failure::kCancelled) {
            throw folly::OperationCancelled();
          }
          throw std::runtime_error("original metadata loader failure");
        };
        const auto failed = [&]() -> MetadataResult {
          if (!asynchronous) {
            return cache->get_or_open(key, fail);
          }
          return cache
              ->get_or_open_async(key,
                                  [&]() -> folly::SemiFuture<MetadataResult> {
                                    if (failure == Failure::kExceptionalFuture || failure == Failure::kCancelled) {
                                      return folly::makeSemiFuture().deferValue([&](folly::Unit) { return fail(); });
                                    }
                                    return folly::makeSemiFuture(fail());
                                  })
              .get();
        }();
        if (failure == Failure::kStatus || failure == Failure::kNullMetadata) {
          EXPECT_TRUE(failed.status().IsInvalid()) << failed.status().ToString();
        } else if (failure == Failure::kOutOfMemory) {
          EXPECT_TRUE(failed.status().IsOutOfMemory()) << failed.status();
        } else if (failure == Failure::kCancelled) {
          EXPECT_TRUE(failed.status().IsCancelled()) << failed.status();
        } else {
          EXPECT_TRUE(failed.status().IsUnknownError()) << failed.status().ToString();
          EXPECT_EQ(ToSegcoreError(failed.status()).get_error_code(), milvus::UnexpectedError);
        }
        if (failure == Failure::kStatus || failure == Failure::kThrownException ||
            failure == Failure::kExceptionalFuture) {
          EXPECT_NE(failed.status().message().find("original metadata loader failure"), std::string::npos);
        }
        EXPECT_FALSE(cache->get(key).has_value());
        auto retry = [&]() -> MetadataResult {
          ++loader_calls;
          return metadata;
        };
        ARROW_ASSIGN_OR_RAISE(
            auto retried,
            asynchronous
                ? std::move(cache->get_or_open_async(key, [&]() { return folly::makeSemiFuture(retry()); })).get()
                : cache->get_or_open(key, retry));
        EXPECT_EQ(loader_calls, 2);
        EXPECT_EQ(retried.get(), metadata.get());
        const auto cached = cache->get(key);
        EXPECT_TRUE(cached.has_value());
        if (cached) {
          EXPECT_EQ(cached->get(), metadata.get());
        }
      }
    }
    return arrow::Status::OK();
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, GetOrOpenThrowingLoaderNotifiesWaitersAndAllowsRetry) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    return RunThrowingLoaderNotifiesWaitersAndAllowsRetry<CacheT>(cache);
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, GetOrOpenSingleflightsConcurrentSameKey) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    return RunSingleflightsConcurrentSameKey<CacheT>(cache);
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, GetOrOpenAsyncDefersLookupAndLoaderUntilConsumed) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    return RunAsyncDefersLookupAndLoaderUntilConsumed<CacheT>(cache);
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, GetOrOpenAsyncKeepsCacheAliveUntilFutureCompletes) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    return RunAsyncFutureKeepsCacheAliveUntilCompletion<CacheT>();
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, SyncLeaderSharesInFlightWithAsyncWaiter) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    return RunSyncLeaderSharesInFlightWithAsyncWaiter<CacheT>(cache);
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, AsyncLeaderDoesNotBlockSyncFollower) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    return RunAsyncLeaderDoesNotBlockSyncFollower<CacheT>(cache);
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, InvalidAsyncFuturePreservesErrorForWaitersAndAllowsRetry) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) -> arrow::Status {
    using CacheT = std::decay_t<decltype(*cache)>;
    using MetadataResult = typename CacheT::MetadataResult;
    const std::string key = "invalid-async-future";
    const auto metadata = MakeMetadata<CacheT>(key);
    std::optional<folly::Future<MetadataResult>> follower;
    auto leader = cache->get_or_open_async(key, [&]() -> folly::SemiFuture<MetadataResult> {
      follower.emplace(std::move(cache->get_or_open_async(key, [&]() {
                         return folly::makeSemiFuture(MetadataResult(metadata));
                       })).toUnsafeFuture());
      return folly::SemiFuture<MetadataResult>::makeEmpty();
    });

    const auto leader_result = std::move(leader).get(std::chrono::seconds(1));
    EXPECT_TRUE(leader_result.status().IsUnknownError()) << leader_result.status().ToString();
    EXPECT_EQ(ToSegcoreError(leader_result.status()).get_error_code(), milvus::FollyOtherException);
    EXPECT_NE(leader_result.status().message().find(folly::FutureInvalid().what()), std::string::npos);
    if (!follower) {
      return arrow::Status::Invalid("invalid future loader did not subscribe its follower");
    }
    const auto follower_result = std::move(*follower).get(std::chrono::seconds(1));
    EXPECT_EQ(follower_result.status().ToString(), leader_result.status().ToString());
    EXPECT_EQ(ToSegcoreError(follower_result.status()).get_error_code(), milvus::FollyOtherException);
    EXPECT_FALSE(cache->get(key).has_value());

    ARROW_ASSIGN_OR_RAISE(auto retried, std::move(cache->get_or_open_async(key, [&]() {
                                          return folly::makeSemiFuture(MetadataResult(metadata));
                                        })).get(std::chrono::seconds(1)));
    EXPECT_EQ(retried.get(), metadata.get());
    return arrow::Status::OK();
  }));
}

TEST_P(FormatReaderMetadataCacheParamTest, AsyncLeaderTimeoutNotifiesWaitersAndAllowsRetry) {
  ASSERT_STATUS_OK(VisitMetadataCacheForFormat(GetParam(), [](const auto& cache) {
    using CacheT = typename std::decay_t<decltype(cache)>::element_type;
    return RunAsyncLeaderTimeoutNotifiesWaitersAndAllowsRetry<CacheT>(cache);
  }));
}

class InvalidMetadataCacheFormatTest : public ::testing::TestWithParam<std::string> {};

TEST_P(InvalidMetadataCacheFormatTest, DispatchRejectsUnknownFormat) {
  MetadataCache cache;

  auto unknown_result = cache.dispatch(
      GetParam(), [](const auto& typed_cache) -> arrow::Result<const void*> { return typed_cache.get(); });
  EXPECT_TRUE(unknown_result.status().IsInvalid()) << unknown_result.status().ToString();
}

INSTANTIATE_TEST_SUITE_P(InvalidFormats,
                         InvalidMetadataCacheFormatTest,
                         ::testing::Values("", "unknown-format", "Parquet"));

INSTANTIATE_TEST_SUITE_P(Formats,
                         FormatReaderMetadataCacheParamTest,
                         ::testing::Values(LOON_FORMAT_PARQUET,
                                           LOON_FORMAT_VORTEX,
                                           LOON_FORMAT_LANCE_TABLE,
                                           LOON_FORMAT_ICEBERG_TABLE,
                                           LOON_FORMAT_PAIMON_TABLE,
                                           LOON_FORMAT_DELTALAKE_TABLE));

TEST_P(FormatReaderMetadataCacheIOTest, ProjectedReadersLoadEachFileFooterOnce) {
  constexpr int kFiles = 2;
  constexpr int64_t kRowsPerFile = 16;
  const auto format = GetParam();
  int64_t expected_rows = kFiles * (kRowsPerFile - (format == LOON_FORMAT_LANCE_TABLE ? 1 : 0));
  auto column_group = std::make_shared<api::ColumnGroup>();
  column_group->columns = schema_->field_names();
  column_group->format = format;
  const auto lance_dataset_path = base_path_ + "/dataset";
  std::shared_ptr<arrow::RecordBatch> delta_expected;
  deltalake::DeltaLakeFormatReader::MetaTrait::MetadataPtr warm_delta;
  if (format == LOON_FORMAT_DELTALAKE_TABLE) {
    ASSERT_AND_ASSIGN(auto fixture, WriteDeltaCacheFixture(base_path_ + "/delta",
                                                           std::make_shared<const api::Properties>(properties_), kFiles,
                                                           kRowsPerFile));
    column_group = std::move(fixture.column_group);
    delta_expected = std::move(fixture.expected_values);
    expected_rows = delta_expected->num_rows();
    // Retain a separate owner's snapshot so log replay is outside the
    // measurement. The measured Reader loads all of its own footers and DVs.
    ASSERT_EQ(column_group->files.size(), kFiles);
    ASSERT_AND_ASSIGN(warm_delta,
                      deltalake::DeltaLakeFormatReader::MetaTrait::load_metadata(
                          column_group->files[0], std::make_shared<const api::Properties>(properties_), nullptr));
  }
  for (int file_index = 0; format != LOON_FORMAT_DELTALAKE_TABLE && file_index < kFiles; ++file_index) {
    const auto path =
        format == LOON_FORMAT_LANCE_TABLE ? lance_dataset_path : base_path_ + "/file-" + std::to_string(file_index);
    if (format == LOON_FORMAT_LANCE_TABLE) {
      ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, file_index * kRowsPerFile, false, kRowsPerFile, 4, 50,
                                                   {true, true, true, false}));
      ASSERT_AND_ASSIGN(auto batch_reader, arrow::RecordBatchReader::Make({batch}, schema_));
      ArrowArrayStream stream{};
      ASSERT_STATUS_OK(arrow::ExportRecordBatchReader(batch_reader, &stream));
      ASSERT_AND_ASSIGN(auto uri, lance::BuildLanceBaseUri(fs_config_, path));
      ASSERT_AND_ASSIGN(auto write_options, lance::ToWriterOptions(fs_config_));
      ASSERT_AND_ASSIGN(auto fragment_ids, lance::BlockingDataset::WriteDataset(uri, &stream, write_options,
                                                                                lance::LanceDataStorageFormat::V2_1,
                                                                                /*enable_stable_row_ids=*/true));
      ASSERT_EQ(fragment_ids.size(), 1);
    } else if (format == LOON_FORMAT_ICEBERG_TABLE) {
      ASSERT_AND_ASSIGN(auto table, iceberg::CreateTestTable(path, kRowsPerFile, false, {}));
      ASSERT_AND_ASSIGN(auto files, iceberg::PlanFiles(table.metadata_location, table.snapshot_id, fs_,
                                                       iceberg::ToReaderOptions(fs_config_)));
      ASSERT_EQ(files.size(), 1);
      column_group->files.emplace_back(
          api::ColumnGroupFile{files[0].data_file_path, 0, static_cast<int64_t>(files[0].record_count), {}});
    } else if (format == LOON_FORMAT_PAIMON_TABLE) {
      ASSERT_STATUS_OK(paimon::CreateTestTableInfo(path, kRowsPerFile, "append").status());
      ASSERT_AND_ASSIGN(auto* format_impl, Format::get(format));
      ASSERT_AND_ASSIGN(auto files, format_impl->explore(path, std::make_shared<const api::Properties>(properties_)));
      ASSERT_EQ(files.size(), 1);
      column_group->files.push_back(std::move(files[0]));
    } else {
      ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(format, schema_));
      auto writer =
          api::Writer::create(path, schema_, std::move(policy), std::make_shared<const api::Properties>(properties_));
      ASSERT_NE(writer, nullptr);
      ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, file_index * kRowsPerFile, false, kRowsPerFile));
      ASSERT_STATUS_OK(writer->write(batch));
      ASSERT_AND_ASSIGN(auto files, writer->close());
      ASSERT_EQ(files->size(), 1);
      ASSERT_EQ((*files)[0]->files.size(), 1);
      column_group->files.push_back((*files)[0]->files[0]);
    }
  }
  if (format == LOON_FORMAT_LANCE_TABLE) {
    ASSERT_AND_ASSIGN(auto uri, lance::BuildLanceBaseUri(fs_config_, lance_dataset_path));
    ASSERT_AND_ASSIGN(auto write_options, lance::ToWriterOptions(fs_config_));
    ASSERT_STATUS_OK(
        lance::BlockingDataset::DeleteRows(uri, "id % " + std::to_string(kRowsPerFile) + " = 0", write_options));
    ASSERT_STATUS_OK(lance::ExternalizeRowIdsForTesting(uri));
    // Discover after publishing deletions and external row IDs so both fragments
    // are pinned to the same snapshot.
    ASSERT_AND_ASSIGN(auto* format_impl, Format::get(format));
    ASSERT_AND_ASSIGN(column_group->files,
                      format_impl->explore(lance_dataset_path, std::make_shared<const api::Properties>(properties_)));
  }
  ASSERT_GE(column_group->columns.size(), 2);
  ASSERT_EQ(column_group->files.size(), kFiles);
  ASSERT_NE(column_group->files[0].path, column_group->files[1].path);
  if (format == LOON_FORMAT_LANCE_TABLE) {
    ASSERT_AND_ASSIGN(auto first_fragment, lance::ParseLanceUri(column_group->files[0].path));
    ASSERT_AND_ASSIGN(auto second_fragment, lance::ParseLanceUri(column_group->files[1].path));
    ASSERT_EQ(first_fragment.first, second_fragment.first);
    ASSERT_NE(first_fragment.second, second_fragment.second);
    const auto& first_properties = column_group->files[0].properties;
    const auto& second_properties = column_group->files[1].properties;
    const auto first_version = first_properties.find(lance::kDatasetVersionProperty);
    const auto second_version = second_properties.find(lance::kDatasetVersionProperty);
    ASSERT_NE(first_version, first_properties.end());
    ASSERT_NE(second_version, second_properties.end());
    EXPECT_EQ(first_version->second, second_version->second);
    EXPECT_NE(first_version->second, "0");
  }
  auto column_groups = std::make_shared<api::ColumnGroups>();
  column_groups->push_back(std::move(column_group));
  auto reader =
      api::Reader::create(column_groups, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);
  auto observable = std::dynamic_pointer_cast<Observable>(fs_);
  ASSERT_NE(observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);

  // get_chunk_reader completes open before returning. No data batches are requested here.
  metrics->Reset();
  auto first_columns = std::make_shared<std::vector<std::string>>(std::vector<std::string>{schema_->field(0)->name()});
  ASSERT_AND_ASSIGN(auto first, reader->get_chunk_reader(0, first_columns));
  // Lance reads one shared manifest, then one footer, deletion file, and external
  // row-ID sequence per fragment. Delta shares only the warmed snapshot;
  // each file in this metadata owner reads one footer and its own small DV.
  const int expected_reads = format == LOON_FORMAT_LANCE_TABLE       ? 1 + 3 * kFiles
                             : format == LOON_FORMAT_DELTALAKE_TABLE ? 2 * kFiles
                                                                     : kFiles;
  EXPECT_EQ(metrics->GetReadCount(), expected_reads);
  EXPECT_GT(metrics->GetReadBytes(), 0);
  warm_delta.reset();  // From here the public Reader/cache must retain the snapshot.
  first.reset();

  // Reopening the same column on this Reader must also reuse its footer cache.
  metrics->Reset();
  ASSERT_AND_ASSIGN(auto cached_first, reader->get_chunk_reader(0, first_columns));
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetGetFileInfoCount(), 0);
  cached_first.reset();

  const auto columns = schema_->field_names();
  auto remaining_columns = std::make_shared<std::vector<std::string>>(columns.begin() + 1, columns.end());
  metrics->Reset();
  ASSERT_AND_ASSIGN(auto remaining, reader->get_chunk_reader(0, remaining_columns));
  EXPECT_EQ(metrics->GetReadCount(), 0);
  EXPECT_EQ(metrics->GetReadBytes(), 0);
  EXPECT_EQ(metrics->GetGetFileInfoCount(), 0);
  ASSERT_AND_ASSIGN(auto chunk_rows, remaining->get_chunk_rows());
  EXPECT_EQ(std::accumulate(chunk_rows.begin(), chunk_rows.end(), uint64_t{0}), expected_rows);
  ASSERT_STATUS_OK(ReadProjectedChunks(reader.get(), *first_columns, expected_rows, 1, delta_expected));
  ASSERT_STATUS_OK(ReadProjectedChunks(reader.get(), *remaining_columns, expected_rows, 1, delta_expected));
  if (delta_expected) {
    reader.reset();
    std::vector<int64_t> indices(remaining->total_number_of_chunks());
    std::iota(indices.begin(), indices.end(), 0);
    ASSERT_AND_ASSIGN(auto chunks, remaining->get_chunks(indices, 1));
    ASSERT_STATUS_OK(ValidateChunkRead(chunks, *remaining_columns, expected_rows, delta_expected));
  }
}

INSTANTIATE_TEST_SUITE_P(Formats,
                         FormatReaderMetadataCacheIOTest,
                         ::testing::Values(LOON_FORMAT_PARQUET,
                                           LOON_FORMAT_VORTEX,
                                           LOON_FORMAT_LANCE_TABLE,
                                           LOON_FORMAT_ICEBERG_TABLE,
                                           LOON_FORMAT_PAIMON_TABLE,
                                           LOON_FORMAT_DELTALAKE_TABLE));

TEST_P(FormatReaderMetadataCacheStressTest, ConcurrentReaderCacheOpenAndRead) {
  const auto format = GetParam();
  if (format == LOON_FORMAT_DELTALAKE_TABLE && fs_config_.storage_type != "local") {
    GTEST_SKIP() << "Delta cache stress uses local fixtures; remote validation is a separate stage";
  }
  const auto* use_azurite = std::getenv("USE_AZURITE");
  if (format == LOON_FORMAT_ICEBERG_TABLE && fs_config_.cloud_provider == kCloudProviderAzure && use_azurite &&
      std::string(use_azurite) == "true") {
    GTEST_SKIP() << "Iceberg test table creation does not support Azurite endpoint normalization";
  }

  ASSERT_AND_ASSIGN(auto cgs, WriteStressData(format));
  ASSERT_EQ(cgs->size(), 1);
  ASSERT_NE((*cgs)[0], nullptr);
  ASSERT_FALSE((*cgs)[0]->files.empty());

  auto reader = api::Reader::create(cgs, schema_, nullptr, std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(reader, nullptr);

  ASSERT_AND_ASSIGN(auto iterations, RunConcurrentReadStress(reader.get()));
  EXPECT_EQ(iterations.size(), static_cast<size_t>(kThreadCount));
}

INSTANTIATE_TEST_SUITE_P(Formats,
                         FormatReaderMetadataCacheStressTest,
                         ::testing::Values(LOON_FORMAT_PARQUET,
                                           LOON_FORMAT_VORTEX,
                                           LOON_FORMAT_LANCE_TABLE,
                                           LOON_FORMAT_ICEBERG_TABLE,
                                           LOON_FORMAT_DELTALAKE_TABLE));

class RemoteTypedFileSystem final : public FileSystemProxy {
  public:
  RemoteTypedFileSystem(const std::string& base_path, ArrowFileSystemPtr base_fs)
      : FileSystemProxy(base_path, std::move(base_fs)) {}

  std::string type_name() const override { return kCloudProviderAWS; }
};

TEST(ParquetCacheOptionsTest, ResolveDefaultsByFilesystemAndTalonMode) {
  constexpr int64_t kArrowHole = 8LL * 1024;
  constexpr int64_t kRemoteHole = 8LL * 1024 * 1024;
  constexpr int64_t kArrowRange = 32LL * 1024 * 1024;

  auto local_fs = std::make_shared<arrow::fs::LocalFileSystem>();
  auto remote_fs = std::make_shared<RemoteTypedFileSystem>("test-bucket", local_fs);
  auto make_talon_fs = [&](TalonMode mode, bool open_only) -> arrow::Result<ArrowFileSystemPtr> {
    ArrowFileSystemConfig cfg;
    cfg.storage_type = "remote";
    cfg.cloud_provider = kCloudProviderAWS;
    cfg.bucket_name = "test-bucket";
    cfg.talon_coordinator = "127.0.0.1:0";
    cfg.talon_mode = mode;
    cfg.talon_open_only = open_only;
    ARROW_ASSIGN_OR_RAISE(auto talon_fs, TalonFileSystemProducer(cfg, local_fs).Make());
    return std::make_shared<RemoteTypedFileSystem>(cfg.bucket_name, std::move(talon_fs));
  };
  ASSERT_AND_ASSIGN(auto talon_full_fs, make_talon_fs(TalonMode::Full, false));
  ASSERT_AND_ASSIGN(auto talon_open_only_fs, make_talon_fs(TalonMode::Full, true));
  ASSERT_AND_ASSIGN(auto talon_small_reads_fs, make_talon_fs(TalonMode::SmallReads, false));

  auto resolve = [](const api::Properties& props, const arrow::fs::FileSystem* fs = nullptr) {
    return parquet::ResolveRustParquetCacheOptions(std::make_shared<const api::Properties>(props), fs);
  };
  auto expect_rust = [&](const char* label, const arrow::fs::FileSystem* fs, int64_t expected_hole,
                         int64_t expected_range = 0, api::Properties props = {}) {
    SCOPED_TRACE(label);
    ASSERT_AND_ASSIGN(auto opts, resolve(props, fs));
    EXPECT_EQ(opts.hole_size_limit, expected_hole);
    EXPECT_EQ(opts.range_size_limit, expected_range > 0 ? expected_range : kArrowRange);
    EXPECT_TRUE(opts.lazy);
  };

  // Shared C++ ResolveParquetCacheOptions always keeps Arrow's 8 KiB default.
  ASSERT_AND_ASSIGN(auto cpp_opts, parquet::ResolveParquetCacheOptions(std::make_shared<const api::Properties>()));
  EXPECT_EQ(cpp_opts.hole_size_limit, kArrowHole);
  EXPECT_EQ(cpp_opts.range_size_limit, kArrowRange);
  EXPECT_TRUE(cpp_opts.lazy);

  expect_rust("local", local_fs.get(), kArrowHole);
  expect_rust("remote_non_talon", remote_fs.get(), kRemoteHole);
  expect_rust("talon_full", talon_full_fs.get(), kArrowHole);
  expect_rust("talon_open_only", talon_open_only_fs.get(), kRemoteHole);
  expect_rust("talon_small_reads", talon_small_reads_fs.get(), kRemoteHole);
  expect_rust("null_fs", nullptr, kArrowHole);

  // Actual fs wins over top-level fs.talon.* properties (e.g. extfs without Talon).
  api::Properties props;
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_TALON_MODE, "1"), std::nullopt);
  ASSERT_EQ(api::SetValue(props, PROPERTY_FS_TALON_OPEN_ONLY, "false"), std::nullopt);
  expect_rust("extfs_overrides_top_level_talon", remote_fs.get(), kRemoteHole, kArrowRange, props);

  // Explicit hole_size_limit overrides defaults in both modes.
  props = {};
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "8192"), std::nullopt);
  expect_rust("explicit_hole_remote", remote_fs.get(), 8192, kArrowRange, props);
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, "65536"), std::nullopt);
  expect_rust("explicit_hole_talon_full", talon_full_fs.get(), 65536, kArrowRange, props);

  // Explicit smaller range_size_limit caps remote non-Talon default at range_size_limit / 4 (floor 8 KiB).
  props = {};
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "1048576"), std::nullopt);
  expect_rust("range_1mib", remote_fs.get(), 262144, 1048576, props);
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "16384"), std::nullopt);
  expect_rust("range_16kib", remote_fs.get(), kArrowHole, 16384, props);
  ASSERT_EQ(api::SetValue(props, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "4096"), std::nullopt);
  EXPECT_FALSE(resolve(props, remote_fs.get()).ok());
}

TEST_P(FormatReaderMetadataCacheIOTest, RustParquetTakePrunesPagesAndSharesOffsetIndex) {
  if (GetParam() != LOON_FORMAT_PARQUET || fs_config_.storage_type != "local") {
    GTEST_SKIP() << "Test local parquet only.";
  }

  ASSERT_AND_ASSIGN(auto dir, arrow::internal::TemporaryDir::Make("loon-rust-take-talon-"));
  const auto root = dir->path().ToString();
  api::Properties root_properties;
  ASSERT_EQ(api::SetValue(root_properties, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
  ASSERT_EQ(api::SetValue(root_properties, PROPERTY_FS_ROOT_PATH, root.c_str()), std::nullopt);
  ASSERT_AND_ASSIGN(auto root_fs, GetFileSystem(std::make_shared<const api::Properties>(root_properties)));
  auto root_observable = std::dynamic_pointer_cast<Observable>(root_fs);
  ASSERT_NE(root_observable, nullptr);
  ASSERT_AND_ASSIGN(auto metrics, root_observable->GetMetrics(kOriginMetricsSource));
  ASSERT_NE(metrics, nullptr);

  constexpr int kRows = 512;
  auto vector_type = arrow::fixed_size_binary(3072);
  auto schema = arrow::schema({arrow::field("vector", vector_type), arrow::field("tag", arrow::utf8())});
  arrow::FixedSizeBinaryBuilder vectors(vector_type);
  arrow::StringBuilder tags;
  for (int i = 0; i < kRows; ++i) {
    std::string bytes(3072, 'x');
    std::memcpy(bytes.data(), &i, sizeof(i));
    ASSERT_STATUS_OK(vectors.Append(bytes));
    ASSERT_STATUS_OK(tags.Append(std::to_string(i % 7)));
  }
  ASSERT_AND_ASSIGN(auto values, vectors.Finish());
  ASSERT_AND_ASSIGN(auto labels, tags.Finish());
  auto batch = arrow::RecordBatch::Make(schema, kRows, {values, labels});
  ASSERT_AND_ASSIGN(auto projected, batch->SelectColumns({1, 0}));
  const std::vector<int64_t> rows{19, 490};
  ASSERT_AND_ASSIGN(auto expected,
                    arrow::Table::FromRecordBatches({projected->Slice(rows[0], 1), projected->Slice(rows[1], 1)}));

  ArrowFileSystemConfig talon_config;
  talon_config.storage_type = "remote";
  talon_config.cloud_provider = kCloudProviderAWS;
  talon_config.bucket_name = "test-bucket";
  talon_config.talon_coordinator = "127.0.0.1:0";

  api::Properties reader_properties = root_properties;
  const auto bucket_root = root + "/" + talon_config.bucket_name;
  ASSERT_EQ(api::SetValue(reader_properties, PROPERTY_FS_ROOT_PATH, bucket_root.c_str()), std::nullopt);
  ASSERT_EQ(api::SetValue(reader_properties, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);
  auto base_props = std::make_shared<const api::Properties>(reader_properties);
  ASSERT_AND_ASSIGN(auto bucket_fs, GetFileSystem(base_props));
  ASSERT_STATUS_OK(bucket_fs->CreateDir("data"));

  struct Case {
    const char* name;
    bool remote;
    TalonMode talon_mode;
    bool open_only;
    bool indexed;
    int64_t explicit_hole_size_limit;
    bool expect_split_pages;
  };
  const std::vector<Case> cases{
      {"local_indexed", false, TalonMode::Disabled, false, true, 0, true},
      {"remote_non_talon_indexed", true, TalonMode::Disabled, false, true, 0, false},
      {"remote_non_talon_explicit_small_hole_indexed", true, TalonMode::Disabled, false, true, 8192, true},
      {"talon_open_only_indexed", true, TalonMode::Full, true, true, 0, false},
      {"talon_full_unindexed", true, TalonMode::Full, false, false, 0, false},
      {"talon_full_indexed", true, TalonMode::Full, false, true, 0, true},
      {"talon_small_reads_indexed", true, TalonMode::SmallReads, false, true, 0, false},
  };

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    const std::string key = std::string("data/") + tc.name + ".parquet";
    ::parquet::WriterProperties::Builder options;
    options.disable_dictionary("vector")->write_batch_size(8)->data_pagesize(8192);
    if (tc.indexed) {
      options.enable_write_page_index();
    } else {
      options.disable_write_page_index();
    }
    ASSERT_AND_ASSIGN(auto sink, bucket_fs->OpenOutputStream(key));
    ASSERT_AND_ASSIGN(auto writer,
                      ::parquet::arrow::FileWriter::Open(*schema, arrow::default_memory_pool(), sink, options.build()));
    ASSERT_STATUS_OK(writer->WriteRecordBatch(*batch));
    ASSERT_STATUS_OK(writer->Close());
    ASSERT_STATUS_OK(sink->Close());
    ASSERT_AND_ASSIGN(auto info, bucket_fs->GetFileInfo(key));
    const auto file_size = static_cast<uint64_t>(info.size());

    api::Properties case_properties = reader_properties;
    if (tc.explicit_hole_size_limit > 0) {
      ASSERT_EQ(api::SetValue(case_properties, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT,
                              std::to_string(tc.explicit_hole_size_limit).c_str()),
                std::nullopt);
    }
    auto props = std::make_shared<const api::Properties>(std::move(case_properties));

    ArrowFileSystemPtr read_fs;
    if (!tc.remote) {
      read_fs = std::make_shared<FileSystemProxy>(talon_config.bucket_name, root_fs);
    } else if (tc.talon_mode == TalonMode::Disabled) {
      read_fs = std::make_shared<RemoteTypedFileSystem>(talon_config.bucket_name, root_fs);
    } else {
      talon_config.talon_mode = tc.talon_mode;
      talon_config.talon_open_only = tc.open_only;
      ASSERT_AND_ASSIGN(auto talon_fs, TalonFileSystemProducer(talon_config, root_fs).Make());
      read_fs = std::make_shared<RemoteTypedFileSystem>(talon_config.bucket_name, std::move(talon_fs));
    }

    using Reader = parquet::ParquetRustFormatReader;
    std::vector<std::shared_ptr<FormatReader>> readers;
    metrics->Reset();
    auto primary =
        std::make_shared<Reader>(read_fs, key, props, std::vector<std::string>{"tag", "vector"}, nullptr, file_size);
    ASSERT_STATUS_OK(primary->open());
    readers.push_back(primary);
    for (int i = 1; i < 4; ++i) {
      ASSERT_AND_ASSIGN(auto cloned, primary->clone_reader());
      readers.push_back(std::move(cloned));
    }
    EXPECT_EQ(metrics->GetReadCount(), 1);

    metrics->Reset();
    ASSERT_AND_ASSIGN(auto full, readers[0]->get_chunk(0));
    ASSERT_TRUE(full->Equals(*projected));
    const auto full_bytes = metrics->GetReadBytes();
    ASSERT_GE(full_bytes, kRows * 3072);

    metrics->Reset();
    std::vector<folly::Future<arrow::Result<std::shared_ptr<arrow::Table>>>> pending;
    for (const auto& reader : readers) {
      pending.push_back(reader->take_async(rows).toUnsafeFuture());
    }
    for (auto& future : pending) {
      ASSERT_AND_ASSIGN(auto result, std::move(future).get());
      EXPECT_TRUE(result->Equals(*expected));
    }
    const auto cold_reads = metrics->GetReadCount();
    const auto cold_bytes = metrics->GetReadBytes();

    metrics->Reset();
    ASSERT_AND_ASSIGN(auto result, readers[0]->take(rows));
    EXPECT_TRUE(result->Equals(*expected));
    const auto warm_reads = metrics->GetReadCount();
    const auto warm_bytes = metrics->GetReadBytes();
    EXPECT_EQ(cold_reads, readers.size() * warm_reads + (tc.indexed ? 1 : 0));
    if (tc.expect_split_pages) {
      RecordProperty(std::string(tc.name) + "_full_read_bytes", std::to_string(full_bytes));
      RecordProperty(std::string(tc.name) + "_take_read_bytes", std::to_string(warm_bytes));
      EXPECT_GT(warm_reads, 1);
      EXPECT_LT(warm_bytes, full_bytes / 8);
      EXPECT_LT(cold_bytes, readers.size() * full_bytes / 8);
    } else if (tc.indexed) {
      // 8 MiB hole_size_limit coalesces the ~1.4 MiB gap between rows 19 and 490 into one range read.
      EXPECT_EQ(warm_reads, 1);
      EXPECT_GT(warm_bytes, full_bytes / 2);
      EXPECT_LE(warm_bytes, full_bytes);
    } else {
      EXPECT_EQ(warm_bytes, full_bytes);
    }
  }
}

TEST_P(FormatReaderMetadataCacheIOTest, ParquetMetadataCacheIsolatesCppAndRustBackends) {
  if (GetParam() != LOON_FORMAT_PARQUET || fs_config_.storage_type != "local") {
    GTEST_SKIP() << "Parquet local cache isolation test runs once.";
  }

  ASSERT_AND_ASSIGN(auto policy, CreateSinglePolicy(LOON_FORMAT_PARQUET, schema_));
  auto writer = api::Writer::create(base_path_ + "/parquet_backend_cache", schema_, std::move(policy),
                                    std::make_shared<const api::Properties>(properties_));
  ASSERT_NE(writer, nullptr);
  ASSERT_AND_ASSIGN(auto batch, CreateTestData(schema_, 0, false, 64));
  ASSERT_STATUS_OK(writer->write(batch));
  ASSERT_AND_ASSIGN(auto cgs, writer->close());
  ASSERT_EQ(cgs->size(), 1u);
  const auto& file = (*cgs)[0]->files[0];

  auto default_props = std::make_shared<api::Properties>(properties_);
  default_props->erase(PROPERTY_READER_PARQUET_BACKEND);
  auto cpp_props = std::make_shared<api::Properties>(*default_props);
  ASSERT_EQ(api::SetValue(*cpp_props, PROPERTY_READER_PARQUET_BACKEND, "cpp"), std::nullopt);
  ASSERT_EQ(api::SetValue(*cpp_props, PROPERTY_WRITER_PARQUET_BACKEND, "cpp"), std::nullopt);
  auto rust_props = std::make_shared<api::Properties>(*cpp_props);
  ASSERT_EQ(api::SetValue(*rust_props, PROPERTY_READER_PARQUET_BACKEND, "rust"), std::nullopt);

  // C++ and Rust Parquet readers are distinct types with separate typed caches
  // inside MetadataCache (`get<ParquetFormatReader>()` vs `get<ParquetRustFormatReader>()`).
  using CppTrait = parquet::ParquetFormatReader::MetaTrait;
  using RustTrait = parquet::ParquetRustFormatReader::MetaTrait;
  EXPECT_EQ(CppTrait::cache_key(file), CppTrait::cache_key(file, default_props));
  EXPECT_EQ(CppTrait::cache_key(file, default_props), CppTrait::cache_key(file, cpp_props));
  EXPECT_NE(CppTrait::cache_key(file, cpp_props), RustTrait::cache_key(file, rust_props));

  MetadataCache shared_cache(true);

  // 1. Explicit C++ reads reuse the default C++ entry.
  ASSERT_AND_ASSIGN(auto cg_def, api::ColumnGroupReader::create(schema_, (*cgs)[0], {"id"}, default_props, nullptr, "",
                                                                shared_cache));
  ASSERT_AND_ASSIGN(auto cg_cpp,
                    api::ColumnGroupReader::create(schema_, (*cgs)[0], {"name"}, cpp_props, nullptr, "", shared_cache));
  auto cpp_entry = shared_cache.get<parquet::ParquetFormatReader>()->get(CppTrait::cache_key(file, cpp_props));
  ASSERT_TRUE(cpp_entry.has_value());
  EXPECT_NE((*cpp_entry)->payload.parquet_metadata, nullptr);
  EXPECT_FALSE(
      shared_cache.get<parquet::ParquetRustFormatReader>()->get(RustTrait::cache_key(file, rust_props)).has_value());

  // 2. Rust reads of the same file use the Rust cache.
  ASSERT_AND_ASSIGN(auto cg_rust, api::ColumnGroupReader::create(schema_, (*cgs)[0], {"id", "name"}, rust_props,
                                                                 nullptr, "", shared_cache));
  auto rust_entry = shared_cache.get<parquet::ParquetRustFormatReader>()->get(RustTrait::cache_key(file, rust_props));
  ASSERT_TRUE(rust_entry.has_value());
  EXPECT_NE((*rust_entry)->payload.rust_metadata, nullptr);
  EXPECT_NE(static_cast<const void*>(cpp_entry->get()), static_cast<const void*>(rust_entry->get()));

  // 3. Alternating & concurrent sync/async ColumnGroupReader + ColumnGroupLazyReader reuse per-backend entries.
  std::vector<std::thread> threads;
  std::atomic<int> failures{0};
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t]() {
      const auto props = (t % 2 == 0) ? cpp_props : rust_props;
      auto r_res =
          api::ColumnGroupReader::create_async(schema_, (*cgs)[0], {"id", "value"}, props, nullptr, "", shared_cache)
              .get();
      if (!r_res.ok()) {
        ++failures;
        return;
      }
      auto chunk_res = (*r_res)->get_chunk(0);
      if (!chunk_res.ok() || (*chunk_res)->num_rows() <= 0) {
        ++failures;
        return;
      }
      auto lazy_res = api::ColumnGroupLazyReader::create(schema_, (*cgs)[0], props, {"id"}, nullptr, shared_cache);
      if (!lazy_res.ok()) {
        ++failures;
        return;
      }
      auto take_res = (*lazy_res)->take({0, 1}, 1);
      if (!take_res.ok() || (*take_res)->num_rows() != 2) {
        ++failures;
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(failures.load(), 0);

  // 4. An invalid reader.parquet.backend (non-string or unknown string) in Properties must
  // fail identically on both a cold cache and a warm cache before touching any cache entry.
  auto invalid_props = std::make_shared<api::Properties>(*default_props);
  (*invalid_props)[PROPERTY_READER_PARQUET_BACKEND] = int32_t{42};
  EXPECT_EQ(parquet::BackendCacheKeySuffix(invalid_props), ";backend=invalid");

  MetadataCache cold_cache(true);
  auto cold_res = api::ColumnGroupReader::create(schema_, (*cgs)[0], {"id"}, invalid_props, nullptr, "", cold_cache);
  EXPECT_FALSE(cold_res.ok());
  auto warm_res = api::ColumnGroupReader::create(schema_, (*cgs)[0], {"id"}, invalid_props, nullptr, "", shared_cache);
  EXPECT_FALSE(warm_res.ok());
  auto warm_async_res =
      api::ColumnGroupReader::create_async(schema_, (*cgs)[0], {"id"}, invalid_props, nullptr, "", shared_cache).get();
  EXPECT_FALSE(warm_async_res.ok());
  auto warm_lazy_res =
      api::ColumnGroupLazyReader::create(schema_, (*cgs)[0], invalid_props, {"id"}, nullptr, shared_cache);
  EXPECT_FALSE(warm_lazy_res.ok());

  // Both entries remain distinct and unchanged (same MetadataPtr addresses).
  auto cpp_after = shared_cache.get<parquet::ParquetFormatReader>()->get(CppTrait::cache_key(file, cpp_props));
  auto rust_after = shared_cache.get<parquet::ParquetRustFormatReader>()->get(RustTrait::cache_key(file, rust_props));
  ASSERT_TRUE(cpp_after.has_value());
  ASSERT_TRUE(rust_after.has_value());
  EXPECT_EQ(cpp_after->get(), cpp_entry->get());
  EXPECT_EQ(rust_after->get(), rust_entry->get());
}

}  // namespace milvus_storage::test
