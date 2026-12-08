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

#include "tracing/runtime.h"

#include "milvus-storage/format/format_reader_cache.h"

#include <exception>
#include <utility>

#include <folly/ScopeGuard.h>
#include <folly/Try.h>
#include <glog/raw_logging.h>

#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "milvus-storage/format/deltalake/deltalake_format_reader.h"
#include "milvus-storage/format/paimon/paimon_format_reader.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"

namespace milvus_storage {
namespace {
std::shared_ptr<tracing::OperationTrace> MetadataLoadTrace(
    const std::shared_ptr<tracing::MetadataTraceBatch>& batch) noexcept {
  if (!batch)
    return nullptr;
  try {
    auto load = std::make_shared<tracing::OperationTrace>("storage.metadata.load", true);
    if (!load->NeedsCompletion())
      return nullptr;
    load->DeferMetadata(batch);
    load->Start();
    return load;
  } catch (const std::exception& error) {
    tracing::RecordFailure(tracing::TraceFailure::Metadata, &error);
    return nullptr;
  } catch (...) {
    tracing::RecordFailure(tracing::TraceFailure::Metadata);
    return nullptr;
  }
}
void FinishLookup(const tracing::OperationTrace& lookup,
                  const char* outcome,
                  tracing::TraceTime start,
                  tracing::TraceTime end,
                  const std::shared_ptr<tracing::MetadataTraceBatch>& batch = nullptr) noexcept {
  lookup.DeferMetadata(batch);
  lookup.StartAt(start);
  lookup.Attribute("storage.cache", outcome);
  lookup.FinishAt(arrow::Status::OK(), end);
}

void FinishWait(const arrow::Status& status,
                tracing::TraceTime start,
                const std::shared_ptr<tracing::MetadataTraceBatch>& batch,
                const std::shared_ptr<tracing::OperationTrace>& load) noexcept {
  const auto end = std::chrono::steady_clock::now();
  tracing::OperationTrace wait("storage.metadata.wait", true);
  wait.DeferMetadata(batch);
  if (load)
    wait.LinkTo(*load);
  wait.StartAt(start);
  wait.FinishAt(status, end);
}
}  // namespace

MetadataCache::MetadataCache(bool enabled) : enabled_(enabled) {}

template <typename ReaderT>
std::optional<typename FormatReaderMetadataCache<ReaderT>::MetadataPtr> FormatReaderMetadataCache<ReaderT>::get(
    const std::string& key) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    return std::nullopt;
  }
  return it->second.metadata;
}

template <typename ReaderT>
arrow::Status FormatReaderMetadataCache<ReaderT>::add(
    std::string key, typename FormatReaderMetadataCache<ReaderT>::MetadataPtr metadata) {
  if (!metadata) {
    return arrow::Status::Invalid("Cannot add null format reader metadata to cache");
  }

  std::lock_guard<std::mutex> lock(mutex_);
  entries_[std::move(key)] = Entry{std::move(metadata)};
  return arrow::Status::OK();
}

template <typename ReaderT>
arrow::Result<typename FormatReaderMetadataCache<ReaderT>::MetadataPtr> FormatReaderMetadataCache<ReaderT>::get_or_open(
    const std::string& key, const typename FormatReaderMetadataCache<ReaderT>::MetadataLoader& load_fn) {
  const auto lookup_start = std::chrono::steady_clock::now();
  tracing::OperationTrace lookup("storage.metadata.lookup", true);
  std::shared_ptr<InFlightLoad> flight;
  std::shared_ptr<tracing::MetadataTraceBatch> traces;
  MetadataPtr cached;
  bool leader = false;
  bool wait_for_sync = false;
  tracing::TraceTime lookup_end;
  {
    std::lock_guard lock(mutex_);
    auto entry = entries_.find(key);
    if (entry != entries_.end()) {
      cached = entry->second.metadata;
    } else {
      auto active = in_flight_loads_.find(key);
      if (active == in_flight_loads_.end()) {
        flight = std::make_shared<InFlightLoad>(InFlightLoad::kSync);
        in_flight_loads_.emplace(key, flight);
        leader = true;
      } else {
        flight = active->second;
        wait_for_sync = flight->leader_type == InFlightLoad::kSync;
      }
      if (leader || wait_for_sync) {
        if (!flight->traces && lookup.NeedsCompletion())
          flight->traces = tracing::MakeMetadataTraceBatch();
        traces = flight->traces;
      }
    }
    lookup_end = std::chrono::steady_clock::now();
  }

  if (cached) {
    FinishLookup(lookup, "hit", lookup_start, lookup_end);
    return cached;
  }
  // A synchronous caller must be able to progress independently of an
  // async leader that might need this caller's executor to finish.
  if (!leader && !wait_for_sync && lookup.NeedsCompletion())
    traces = tracing::MakeMetadataTraceBatch();
  if (traces)
    FinishLookup(lookup, leader ? "miss" : "in_flight", lookup_start, lookup_end, traces);

  if (wait_for_sync) {
    MetadataResult result;
    {
      std::unique_lock lock(mutex_);
      flight->cv.wait(lock, [&flight] { return flight->done; });
      result = flight->status.ok() ? MetadataResult(flight->metadata) : MetadataResult(flight->status);
    }
    if (traces)
      FinishWait(result.status(), lookup_end, traces, flight->trace);
    return result;
  }

  auto load = MetadataLoadTrace(traces);
  if (!load) {
    lookup.BeginReadObservation();
    lookup.EndReadObservation(0, 0, false);
  }
  if (leader)
    flight->trace = load;
  auto result = [&]() -> MetadataResult {
    tracing::ContextScope load_scope(load ? load->context() : nullptr, true);
    try {
      auto value = load_fn();
      if (value.ok() && !*value)
        return arrow::Status::Invalid("Format reader metadata loader returned null metadata");
      return value;
    } catch (const std::exception& e) {
      return arrow::Status::UnknownError("Exception while loading format reader metadata: ", e.what());
    } catch (...) {
      return arrow::Status::UnknownError("Unknown exception while loading format reader metadata");
    }
  }();

  if (leader)
    return complete_load(key, flight, std::move(result));

  if (result.ok()) {
    std::lock_guard lock(mutex_);
    auto it = entries_.try_emplace(key, Entry{*result}).first;
    result = it->second.metadata;
  }
  if (load)
    load->Finish(result.status());
  tracing::PublishMetadataTraces(traces, load.get());
  return result;
}

template <typename ReaderT>
folly::SemiFuture<typename FormatReaderMetadataCache<ReaderT>::MetadataResult>
FormatReaderMetadataCache<ReaderT>::get_or_open_async(
    const std::string& key, const typename FormatReaderMetadataCache<ReaderT>::AsyncMetadataLoader& load_fn) {
  // Keep the cache alive for the whole deferred operation. Lookup and loading do
  // not start until the returned SemiFuture is consumed.
  auto self = this->shared_from_this();

  return folly::makeSemiFuture().deferValue([self = std::move(self), key, load_fn,
                                               context = tracing::Capture()](folly::Unit)
                                              -> folly::SemiFuture<MetadataResult> {
    tracing::ContextScope lookup_scope(context, true);
    tracing::StartCurrent();
    const auto lookup_start = std::chrono::steady_clock::now();
    tracing::OperationTrace lookup("storage.metadata.lookup", true);
    std::shared_ptr<InFlightLoad> in_flight_load;
    std::shared_ptr<tracing::MetadataTraceBatch> traces;
    MetadataPtr cached;
    bool leader = false;
    tracing::TraceTime lookup_end;
    {
      std::lock_guard lock(self->mutex_);
      auto entry = self->entries_.find(key);
      if (entry != self->entries_.end()) {
        cached = entry->second.metadata;
      } else {
        auto active = self->in_flight_loads_.find(key);
        if (active == self->in_flight_loads_.end()) {
          in_flight_load = std::make_shared<InFlightLoad>();
          self->in_flight_loads_.emplace(key, in_flight_load);
          leader = true;
        } else {
          in_flight_load = active->second;
        }
        if (!in_flight_load->traces && lookup.NeedsCompletion())
          in_flight_load->traces = tracing::MakeMetadataTraceBatch();
        traces = in_flight_load->traces;
      }
      lookup_end = std::chrono::steady_clock::now();
    }

    if (cached) {
      FinishLookup(lookup, "hit", lookup_start, lookup_end);
      return folly::makeSemiFuture(MetadataResult(std::move(cached)));
    }

    if (!leader) {
      auto future = in_flight_load->async_result.getSemiFuture();
      if (!lookup.NeedsCompletion() || !traces)
        return future;
      return std::move(future).deferValue(tracing::Bind(
          [in_flight_load, traces, lookup, lookup_start, lookup_end](MetadataResult result) {
            FinishLookup(lookup, "in_flight", lookup_start, lookup_end, traces);
            FinishWait(result.status(), lookup_end, traces, in_flight_load->trace);
            return result;
          }));
    }

    if (traces)
      FinishLookup(lookup, "miss", lookup_start, lookup_end, traces);
    in_flight_load->trace = MetadataLoadTrace(traces);
    if (!in_flight_load->trace) {
      lookup.BeginReadObservation();
      lookup.EndReadObservation(0, 0, false);
    }
    tracing::ContextScope load_scope(in_flight_load->trace ? in_flight_load->trace->context() : nullptr, true);
    // Start the async loader outside mutex_. Its continuation normalizes and
    // publishes the result through the same path used by the synchronous leader.
    try {
      auto load_future = load_fn();
      // Timed SemiFuture waits can discard their deferred continuation. Release
      // its flight and notify followers even when that continuation never runs.
      auto cleanup = folly::makeGuard([self, key, in_flight_load]() noexcept {
        if (!in_flight_load->continuation_attached.load(std::memory_order_acquire)) {
          return;
        }
        auto cleaned = folly::makeTryWith([&] {
          return self->complete_load(key, in_flight_load,
                                     arrow::Status::Cancelled("Async format reader metadata load was abandoned"));
        });
        if (cleaned.hasException()) {
          const auto* error = cleaned.exception().get_exception();
          RAW_LOG(ERROR, "Failed to abandon format reader metadata load: %s",
                  error ? error->what() : "unknown exception");
        }
      });
      auto pending = std::move(load_future)
                         .defer([self, key, in_flight_load, cleanup = std::move(cleanup)](
                                    folly::Try<MetadataResult>&& load_try) mutable -> MetadataResult {
                           MetadataResult result = [&]() -> MetadataResult {
                             if (load_try.hasException()) {
                               auto message = load_try.exception().what();
                               return arrow::Status::UnknownError(
                                   "Exception while asynchronously loading format reader metadata: ",
                                   std::string(message.data(), message.size()));
                             }
                             return std::move(load_try).value();
                           }();
                           auto completed = self->complete_load(key, in_flight_load, std::move(result));
                           cleanup.dismiss();
                           return completed;
                         });
      // Attachment failures belong to the catch below, not to cancellation.
      in_flight_load->continuation_attached.store(true, std::memory_order_release);
      return pending;
    } catch (const std::exception& e) {
      return folly::makeSemiFuture(self->complete_load(
          key, in_flight_load,
          arrow::Status::UnknownError("Exception while asynchronously loading format reader metadata: ", e.what())));
    } catch (...) {
      return folly::makeSemiFuture(self->complete_load(
          key, in_flight_load,
          arrow::Status::UnknownError("Unknown exception while asynchronously loading format reader metadata")));
    }
  });
}

template <typename ReaderT>
typename FormatReaderMetadataCache<ReaderT>::MetadataResult FormatReaderMetadataCache<ReaderT>::complete_load(
    const std::string& key,
    const std::shared_ptr<InFlightLoad>& in_flight_load,
    typename FormatReaderMetadataCache<ReaderT>::MetadataResult load_result) {
  // Normalize a successful-but-null loader result into an error before exposing
  // it to the cache or any waiter.
  auto status = load_result.status();
  MetadataPtr metadata;
  if (load_result.ok()) {
    metadata = std::move(load_result).ValueOrDie();
    if (!metadata) {
      status = arrow::Status::Invalid("Format reader metadata loader returned null metadata");
    }
  }

  const auto load_end = std::chrono::steady_clock::now();
  std::shared_ptr<tracing::MetadataTraceBatch> traces;
  {
    std::lock_guard<std::mutex> lock(mutex_);

    // A discarded continuation and a submission failure can both attempt to
    // clean up the same flight. Only its first completion may fulfill waiters.
    if (in_flight_load->done) {
      if (!in_flight_load->status.ok()) {
        return in_flight_load->status;
      }
      return in_flight_load->metadata;
    }

    // Atomically publish successful metadata and mark this singleflight as done.
    // A successful leader adopts an entry populated first by another successful
    // path. A failed leader still completes its own waiters with that failure.
    if (status.ok()) {
      auto cached = entries_.find(key);
      if (cached != entries_.end()) {
        metadata = cached->second.metadata;
      } else {
        try {
          entries_.emplace(key, Entry{metadata});
        } catch (const std::exception& e) {
          status = arrow::Status::UnknownError("Failed to cache format reader metadata: ", e.what());
          metadata.reset();
        } catch (...) {
          status = arrow::Status::UnknownError("Unknown exception while caching format reader metadata");
          metadata.reset();
        }
      }
    }

    in_flight_load->status = status;
    in_flight_load->metadata = metadata;
    in_flight_load->done = true;
    traces = in_flight_load->traces;

    // Erase only this flight: a newer retry for the same key must not be removed
    // by a stale completion.
    auto in_flight_it = in_flight_loads_.find(key);
    if (in_flight_it != in_flight_loads_.end() && in_flight_it->second == in_flight_load) {
      in_flight_loads_.erase(in_flight_it);
    }
  }

  if (in_flight_load->trace)
    in_flight_load->trace->FinishAt(status, load_end);

  // Notify blocking synchronous waiters only after releasing mutex_.
  in_flight_load->cv.notify_all();

  // Fulfill the shared result consumed by every asynchronous follower.
  if (status.ok()) {
    in_flight_load->async_result.setValue(MetadataResult(metadata));
  } else {
    in_flight_load->async_result.setValue(MetadataResult(status));
  }

  tracing::PublishMetadataTraces(traces, in_flight_load->trace.get());

  if (!status.ok()) {
    return status;
  }
  return metadata;
}

template class FormatReaderMetadataCache<parquet::ParquetFormatReader>;
template class FormatReaderMetadataCache<parquet::ParquetRustFormatReader>;
template class FormatReaderMetadataCache<vortex::VortexFormatReader>;
template class FormatReaderMetadataCache<lance::LanceTableReader>;
template class FormatReaderMetadataCache<iceberg::IcebergFormatReader>;
template class FormatReaderMetadataCache<paimon::PaimonFormatReader>;
template class FormatReaderMetadataCache<deltalake::DeltaLakeFormatReader>;

}  // namespace milvus_storage
