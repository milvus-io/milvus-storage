// Copyright 2026 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "milvus-storage/filesystem/talon/talon_file_system.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include <arrow/buffer.h>
#include <arrow/io/interfaces.h>
#include <arrow/memory_pool.h>
#include <arrow/status.h>
#include <arrow/util/future.h>
#include <arrow/util/key_value_metadata.h>
#include <boost/algorithm/string/predicate.hpp>
#include <boost/algorithm/string/trim.hpp>
#include <folly/Try.h>

#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/s3/s3_filesystem.h"
#include "milvus-storage/filesystem/util_internal.h"
#include "talon/talon_bridge.h"
#include "tracing/filesystem.h"

namespace milvus_storage::talon {
namespace {

constexpr std::size_t kObjectStatCacheCapacity = 4096;

extern "C" void talon_dispatch(void (*callback)(void*), void* context);

using TalonTask = std::function<void()>;

struct TalonFileSystemState {
  TalonFileSystemState(ArrowFileSystemConfig config,
                       std::shared_ptr<TalonClient> client,
                       const arrow::io::IOContext& io_context)
      : config(std::move(config)), client(std::move(client)), io_context(io_context) {}

  const ArrowFileSystemConfig config;
  const std::shared_ptr<TalonClient> client;
  const arrow::io::IOContext io_context;
  const std::shared_ptr<FilesystemMetrics> metrics = std::make_shared<FilesystemMetrics>();
  // Shared by open files so pending initialization can fill the bounded cache
  // even after the filesystem wrapper is released. Objects remain TTL-free.
  LRUCache<std::string, TalonObjectStat> object_stats{kObjectStatCacheCapacity};
};

class TalonInputFileImpl final : public internal::TalonInputFile, public tracing::ObservedReadProducer {
  using Reader = std::shared_ptr<TalonObjectReader>;
  using Metadata = std::shared_ptr<const arrow::KeyValueMetadata>;

  public:
  TalonInputFileImpl(std::shared_ptr<TalonFileSystemState> filesystem,
                     std::shared_ptr<arrow::io::RandomAccessFile> origin_file,
                     std::string key,
                     Reader reader)
      : state_(std::make_shared<ReaderState>(
            std::move(filesystem), std::move(origin_file), std::move(key), std::move(reader))),
        pool_(state_->filesystem->io_context.pool()) {}

  bool ControlTalon(bool enable) override {
    if (!state_->filesystem->config.talon_open_only) {
      return true;
    }
    talon_enabled_.store(enable, std::memory_order_release);
    auto* origin = state_->origin_file.get();
    return enable || tracing::GetReadIntoProducer(origin) != nullptr ||
           dynamic_cast<NonBlockingRandomAccessFile*>(origin) != nullptr;
  }

  arrow::Result<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadata() override {
    if (closed_) {
      return arrow::Status::Invalid("Operation on closed Talon input file");
    }
    return state_->origin_file->ReadMetadata();
  }

  arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>> ReadMetadataAsync(
      const arrow::io::IOContext& io_context) override {
    if (closed_) {
      return arrow::Future<std::shared_ptr<const arrow::KeyValueMetadata>>::MakeFinished(
          arrow::Status::Invalid("Operation on closed Talon input file"));
    }
    return state_->origin_file->ReadMetadataAsync(io_context);
  }

  arrow::Result<int64_t> GetSize() override { return GetSizeAsync().result(); }

  arrow::Future<int64_t> GetSizeAsync() override {
    return EnsureReaderAsync().Then([](const Reader& reader) { return reader->KnownSize(); });
  }

  arrow::Future<int64_t> ReadAtAsyncInto(int64_t position, int64_t nbytes, uint8_t* out) override {
    return ReadIntoObserved(position, nbytes, out, false, {});
  }

  arrow::Future<int64_t> ReadExactAtAsync(int64_t position, int64_t nbytes, uint8_t* out) override {
    return ReadIntoObserved(position, nbytes, out, true, {});
  }

  arrow::Future<int64_t> ReadIntoObserved(
      int64_t position, int64_t nbytes, uint8_t* out, bool exact, tracing::ReadTrace trace) override {
    return ReadInto(position, nbytes, out, exact, {}, std::move(trace));
  }

  void SubmitReadInto(int64_t position,
                      int64_t nbytes,
                      uint8_t* out,
                      bool exact,
                      arrow::Future<int64_t> completion,
                      tracing::ReadTrace trace) override {
    (void)ReadInto(position, nbytes, out, exact, std::move(completion), std::move(trace));
  }

  private:
  arrow::Future<int64_t> ReadInto(int64_t position,
                                  int64_t nbytes,
                                  uint8_t* out,
                                  bool exact,
                                  arrow::Future<int64_t> completion,
                                  tracing::ReadTrace trace) {
    auto done = [&](arrow::Result<int64_t> result) {
      if (completion.is_valid()) {
        CompleteRead(completion, trace, std::move(result));
        return completion;
      }
      trace.Finish(result);
      return arrow::Future<int64_t>::MakeFinished(std::move(result));
    };
    auto size = GetReadSize(position, nbytes);
    if (!size.ok())
      return done(std::move(size).status());
    if (*size == 0)
      return done(0);
    if (!out)
      return done(arrow::Status::Invalid("Talon read destination is null"));
    const bool use_talon = ShouldUseTalon(nbytes);
    const auto& origin = state_->origin_file;
    if (!completion.is_valid()) {
      if (!use_talon && !tracing::GetReadIntoProducer(origin.get())) {
        if (auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(origin.get())) {
          return trace.Observe(native->ReadAtAsyncInto(position, *size, out));
        }
      }
      completion = arrow::Future<int64_t>::Make();
    }
    if (!use_talon) {
      SubmitOriginRead(origin, position, *size, out, completion, std::move(trace));
      return completion;
    }

    EnsureReaderAsync().AddCallback(
        tracing::Bind([position, nbytes = *size, out, exact = exact && ShouldUseExactRead(nbytes), state = state_,
                       completion, trace](const arrow::Result<Reader>& ready) mutable {
          arrow::Status status;
          try {
            status = ReadSizeAfterInitialization(ready, position, nbytes);
            if (status.ok() && nbytes != 0)
              return SubmitTalonRead(*ready, state, position, nbytes, out, exact, completion, trace);
          } catch (const std::exception& error) {
            status = AsyncError("Talon read submission", error);
          }
          if (!status.ok())
            return PublishReadError(completion, trace, std::move(status));
          CompleteRead(completion, trace, 0);
        }));
    return completion;
  }

  public:
  arrow::Result<int64_t> ReadAt(int64_t position, int64_t nbytes, void* out) override {
    const auto read = ReadAtAsyncInto(position, nbytes, reinterpret_cast<uint8_t*>(out));
    const auto& result = read.result();
    if (result.ok())
      return *result;
    try {
      auto status = result.status();
      return arrow::Result<int64_t>(std::move(status));
    } catch (const std::bad_alloc&) {
      return arrow::Status::OutOfMemory("Copying Talon read status");
    }
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAt(int64_t position, int64_t nbytes) override {
    return ReadAtBuffer(position, nbytes, /*should_exact_read=*/false);
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadExact(int64_t position, int64_t nbytes) override {
    return ReadAtBuffer(position, nbytes, /*should_exact_read=*/true);
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> ReadAtBuffer(int64_t position, int64_t nbytes, bool should_exact_read) {
    const int64_t requested_bytes = nbytes;
    ARROW_ASSIGN_OR_RAISE(nbytes, GetReadSize(position, nbytes));
    if (!ShouldUseTalon(requested_bytes)) {
      return state_->origin_file->ReadAt(position, nbytes);
    }
    // A lazy open may not have a size yet. The synchronous API can wait for
    // initialization before clamping and allocating on the calling thread.
    const auto reader_future = EnsureReaderAsync();
    ARROW_ASSIGN_OR_RAISE(const auto reader, reader_future.result());
    ARROW_ASSIGN_OR_RAISE(nbytes, GetReadSize(position, nbytes, reader->KnownSize()));
    ARROW_ASSIGN_OR_RAISE(auto buffer, arrow::AllocateResizableBuffer(nbytes, pool_));
    auto read_future = arrow::Future<int64_t>::Make();
    if (nbytes == 0) {
      read_future.MarkFinished(0);
    } else {
      SubmitTalonRead(reader, state_, position, nbytes, buffer->mutable_data(),
                      should_exact_read && ShouldUseExactRead(requested_bytes), read_future, {});
    }
    ARROW_ASSIGN_OR_RAISE(const int64_t bytes_read, read_future.result());
    ARROW_RETURN_NOT_OK(buffer->Resize(bytes_read));
    return std::shared_ptr<arrow::Buffer>(std::move(buffer));
  }

  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsync(const arrow::io::IOContext& io_context,
                                                          int64_t position,
                                                          int64_t nbytes) override {
    return ReadAsyncObserved(io_context, position, nbytes, {});
  }

  arrow::Future<std::shared_ptr<arrow::Buffer>> ReadAsyncObserved(const arrow::io::IOContext& io_context,
                                                                  int64_t position,
                                                                  int64_t nbytes,
                                                                  tracing::ReadTrace trace) override {
    using BufferResult = arrow::Result<std::shared_ptr<arrow::Buffer>>;
    auto done = [trace](BufferResult result) {
      trace.Finish(result);
      return arrow::Future<std::shared_ptr<arrow::Buffer>>::MakeFinished(std::move(result));
    };
    auto size = GetReadSize(position, nbytes);
    if (!size.ok())
      return done(std::move(size).status());
    const bool use_talon = ShouldUseTalon(nbytes);
    nbytes = *size;
    if (nbytes == 0)
      return done(std::make_shared<arrow::Buffer>(nullptr, 0));
    if (!use_talon) {
      auto* const origin = state_->origin_file.get();
      if (auto* producer = dynamic_cast<tracing::ObservedReadProducer*>(origin))
        return producer->ReadAsyncObserved(io_context, position, nbytes, std::move(trace));
      return trace.Observe(origin->ReadAsync(io_context, position, nbytes));
    }
    auto completion = arrow::Future<std::shared_ptr<arrow::Buffer>>::Make();
    EnsureReaderAsync().AddCallback(tracing::Bind([position, nbytes, pool = io_context.pool(), state = state_,
                                                   completion, trace](const arrow::Result<Reader>& ready) mutable {
      std::shared_ptr<arrow::Buffer> empty;
      arrow::Status status;
      try {
        status = [&]() -> arrow::Status {
          ARROW_RETURN_NOT_OK(ReadSizeAfterInitialization(ready, position, nbytes));
          ARROW_ASSIGN_OR_RAISE(auto buffer, arrow::AllocateResizableBuffer(nbytes, pool));
          if (nbytes == 0) {
            empty = std::move(buffer);
            return arrow::Status::OK();
          }
          auto* out = buffer->mutable_data();
          auto read = arrow::Future<int64_t>::Make();
          read.AddCallback(
              [buffer = std::move(buffer), nbytes, completion, trace](const arrow::Result<int64_t>& bytes) mutable {
                BufferResult result = [&]() -> BufferResult {
                  ARROW_ASSIGN_OR_RAISE(auto count, bytes);
                  if (count > nbytes)
                    return arrow::Status::IOError("Talon returned more bytes than requested");
                  ARROW_RETURN_NOT_OK(buffer->Resize(count));
                  return std::move(buffer);
                }();
                trace.Finish(result);
                PublishRead(completion, std::move(result));
              });
          SubmitTalonRead(*ready, state, position, nbytes, out, false, std::move(read), {});
          return arrow::Status::OK();
        }();
      } catch (const std::exception& error) {
        status = AsyncError("Talon read submission", error);
      }
      if (!status.ok())
        return PublishReadError(completion, trace, std::move(status));
      if (empty) {
        trace.Finish(status, 0);
        PublishRead(completion, std::move(empty));
      }
    }));
    return completion;
  }

  arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    ARROW_ASSIGN_OR_RAISE(const int64_t bytes_read, ReadAt(pos_, nbytes, out));
    pos_ += bytes_read;
    return bytes_read;
  }

  arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
    ARROW_ASSIGN_OR_RAISE(auto buffer, ReadAt(pos_, nbytes));
    pos_ += buffer->size();
    return buffer;
  }

  arrow::Status Seek(int64_t position) override {
    if (position < 0) {
      return arrow::Status::Invalid("Cannot seek to negative position");
    }
    if (closed_) {
      return arrow::Status::Invalid("Operation on closed Talon input file");
    }
    const int64_t known_size = state_->known_size.load(std::memory_order_acquire);
    if (known_size >= 0 && position > known_size) {
      return arrow::Status::IOError("Cannot seek past end of Talon input file");
    }
    pos_ = position;
    return arrow::Status::OK();
  }

  arrow::Result<int64_t> Tell() const override {
    if (closed_) {
      return arrow::Status::Invalid("Operation on closed Talon input file");
    }
    return pos_;
  }

  // Matches the lifecycle contract used by Arrow's S3 and Azure input files:
  // Close() is not safe to call concurrently with another operation on this
  // file. Pending size initialization retains its origin file until completion.
  // Data reads must keep this file open and alive until their futures finish:
  // a failed Talon read may still need to retry through the origin file.
  arrow::Status Close() override {
    if (closed_) {
      return arrow::Status::OK();
    }
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      if (!state_->reader.is_valid() || state_->reader.is_finished()) {
        ARROW_RETURN_NOT_OK(state_->origin_file->Close());
      }
    }
    state_.reset();
    closed_ = true;
    return arrow::Status::OK();
  }

  bool closed() const override { return closed_; }

  private:
  bool ShouldUseTalon(const int64_t requested_bytes) const {
    if (!talon_enabled_.load(std::memory_order_acquire)) {
      return false;
    }
    const auto& config = state_->filesystem->config;
    // Decide before EOF clamping so warming metadata cannot change routing.
    return config.talon_mode == TalonMode::Full ||
           (config.talon_mode == TalonMode::SmallReads && requested_bytes <= config.talon_small_read_threshold);
  }

  bool ShouldUseExactRead(int64_t requested_bytes) const {
    // Once Talon routing is selected, exact intent applies only in open-only mode.
    // Compare the original length so EOF clamping cannot change the opcode.
    // Requests at the SDK's inclusive limit still use ordinary Talon reads.
    return state_->filesystem->config.talon_open_only &&
           static_cast<uint64_t>(requested_bytes) < TalonMaxExactReadBytes();
  }

  struct ReaderState;

  static arrow::Status AsyncError(const char* operation, const std::exception& error) {
    try {
      return arrow::Status::IOError(operation, ": ", error.what());
    } catch (const std::bad_alloc&) {
      return arrow::Status::OutOfMemory(operation);
    }
  }

  template <typename T, typename Value>
  static void PublishRead(arrow::Future<T>& completion, Value&& result) {
    auto delivered = folly::makeTryWith([&] { completion.MarkFinished(std::forward<Value>(result)); });
    // A consumer exception after publication does not change the result.
    if (!completion.is_finished())
      delivered.value();
  }

  template <typename T>
  static void PublishReadError(arrow::Future<T>& completion, const tracing::ReadTrace& trace, arrow::Status status) {
    trace.Finish(status, 0);
    PublishRead(completion, std::move(status));
  }

  static void CompleteRead(arrow::Future<int64_t> completion,
                           const tracing::ReadTrace& trace,
                           arrow::Result<int64_t> result) {
    trace.Finish(result);
    PublishRead(completion, std::move(result));
  }

  struct OriginReadDelivery {
    arrow::Future<int64_t> completion;
    tracing::ReadTrace trace;
    arrow::Status talon_error;
    // Construct the fallback before the origin can borrow the destination.
    arrow::Status copy_error = arrow::Status::OutOfMemory("Copying Talon origin read status");

    void operator()(const arrow::Result<int64_t>& result) {
      if (result.ok())
        return CompleteRead(completion, trace, *result);
      arrow::Status status;
      try {
        FIU_DO_ON(FIUKEY_TALON_LEGACY_STATUS_COPY_FAIL,
                  std::rethrow_exception(std::make_exception_ptr(std::bad_alloc{})));
        status = result.status();
      } catch (const std::bad_alloc&) {
        return PublishReadError(completion, trace, std::move(copy_error));
      }
      if (!talon_error.ok()) {
        try {
          status = status.WithMessage("Talon failed: ", talon_error.ToString(),
                                      "; origin filesystem fallback failed: ", status.message());
        } catch (...) {
          // Keep the original status if the optional diagnostic cannot be built.
        }
      }
      PublishReadError(completion, trace, std::move(status));
    }
  };

  static void DeliverLegacyRead(arrow::Future<int64_t> read,
                                std::shared_ptr<OriginReadDelivery> deliver,
                                std::shared_ptr<arrow::io::RandomAccessFile> origin) noexcept {
    auto complete = [deliver = std::move(deliver), origin = std::move(origin)](const arrow::Result<int64_t>& result) {
      (void)origin;  // Retain the origin through delivery.
      (*deliver)(result);
    };
    auto attach = [&] {
      return folly::makeTryWith([&] {
        return read.TryAddCallback([&] {
          FIU_DO_ON(FIUKEY_TALON_LEGACY_CALLBACK_FAIL,
                    std::rethrow_exception(std::make_exception_ptr(std::bad_alloc{})));
          return complete;
        });
      });
    };
    auto attached = attach();
    if (attached.hasException())
      attached = attach();
    if (!attached.hasException() && attached.value())
      return;
    if (!attached.hasException() || read.is_finished()) {
      complete(read.result());
      return;
    }

    // Arrow's wait needs no observer allocation. A one-shot waiter is independent
    // of both the origin producer and a synchronous caller occupying a pool slot.
    // Failure to create the waiter after both registrations fail is fatal. The
    // caller cannot reclaim a destination that the origin still owns.
    std::thread([read = std::move(read), complete = std::move(complete)] { complete(read.result()); }).detach();
  }

  static void SubmitOriginRead(const std::shared_ptr<arrow::io::RandomAccessFile>& origin,
                               int64_t position,
                               int64_t length,
                               uint8_t* out,
                               arrow::Future<int64_t> completion,
                               tracing::ReadTrace trace,
                               const arrow::Status& talon_error = arrow::Status::OK()) {
    auto* producer = tracing::GetReadIntoProducer(origin.get());
    if (producer && talon_error.ok())
      return producer->SubmitReadInto(position, length, out, false, std::move(completion), std::move(trace));

    arrow::Status diagnostic;
    try {
      diagnostic = talon_error;
    } catch (const std::bad_alloc&) {
      // The retry does not depend on preserving the initial Talon diagnostic.
    }
    OriginReadDelivery deliver{std::move(completion), std::move(trace), std::move(diagnostic)};
    if (producer) {
      auto read = arrow::Future<int64_t>::Make();
      read.AddCallback(std::move(deliver));
      return producer->SubmitReadInto(position, length, out, false, std::move(read));
    }
    if (auto* native = dynamic_cast<NonBlockingRandomAccessFile*>(origin.get())) {
      auto pending = std::make_shared<OriginReadDelivery>(std::move(deliver));
      auto read = native->ReadAtAsyncInto(position, length, out);
      return DeliverLegacyRead(std::move(read), std::move(pending), origin);
    }
    deliver(origin->ReadAt(position, length, out));
  }

  static void SubmitTalonRead(const Reader& reader,
                              const std::shared_ptr<ReaderState>& state,
                              int64_t position,
                              int64_t length,
                              uint8_t* out,
                              bool exact,
                              arrow::Future<int64_t> completion,
                              tracing::ReadTrace trace) {
    auto talon = arrow::Future<int64_t>::Make();
    talon.AddCallback(
        tracing::Bind([state, position, length, out, completion, trace](const arrow::Result<int64_t>& talon_result) {
          const auto& metrics = state->filesystem->metrics;
          if (talon_result.ok()) {
            metrics->IncrementReadBytes(*talon_result);
            return CompleteRead(completion, trace, *talon_result);
          }
          // A failed Talon read may have written a prefix. Retry the whole range.
          metrics->IncrementFailedCount();
          try {
            SubmitOriginRead(state->origin_file, position, length, out, completion, trace, talon_result.status());
          } catch (const std::exception& error) {
            CompleteRead(completion, trace, arrow::Status::IOError("Talon origin fallback submission: ", error.what()));
          }
        }));
    FIU_RETURN_ON(FIUKEY_TALON_READ_ADMISSION_FAIL,
                  CompleteRead(completion, trace, arrow::Status::IOError("Talon read submission: injected fault")));
    state->filesystem->metrics->IncrementReadCount();
    reader->SubmitRead(position, length, out, exact, std::move(talon));
  }

  arrow::Result<int64_t> GetReadSize(const int64_t position, const int64_t nbytes) const {
    if (closed_) {
      return arrow::Status::Invalid("Operation on closed Talon input file");
    }
    return GetReadSize(position, nbytes, state_->known_size.load(std::memory_order_acquire));
  }

  static arrow::Result<int64_t> GetReadSize(int64_t position, int64_t nbytes, int64_t known_size) {
    ARROW_RETURN_NOT_OK(ClampReadSize(position, known_size, nbytes));
    return nbytes;
  }

  static arrow::Status ReadSizeAfterInitialization(const arrow::Result<Reader>& ready,
                                                   int64_t position,
                                                   int64_t& nbytes) {
    if (!ready.ok())
      return ready.status();
    return ClampReadSize(position, (*ready)->KnownSize(), nbytes);
  }

  static arrow::Status ClampReadSize(int64_t position, int64_t known_size, int64_t& nbytes) {
    if (position < 0) {
      return arrow::Status::Invalid("Cannot read from negative position");
    }
    if (nbytes < 0) {
      return arrow::Status::Invalid("Cannot read a negative number of bytes");
    }
    // Match S3's EOF handling before allocating a buffer. Only consult cached
    // metadata so an unknown size never introduces a blocking stat here.
    if (known_size >= 0) {
      if (position > known_size) {
        FIU_RETURN_ON(FIUKEY_TALON_READ_SIZE_STATUS_FAIL,
                      arrow::Status::IOError("Talon read submission: injected validation fault"));
        return arrow::Status::IOError("Cannot read past end of file");
      }
      nbytes = std::min(nbytes, known_size - position);
    }
    return arrow::Status::OK();
  }

  struct ReaderState {
    ReaderState(std::shared_ptr<TalonFileSystemState> filesystem,
                std::shared_ptr<arrow::io::RandomAccessFile> origin_file,
                std::string key,
                Reader initial_reader)
        : filesystem(std::move(filesystem)),
          origin_file(std::move(origin_file)),
          key(std::move(key)),
          known_size(initial_reader == nullptr ? -1 : initial_reader->KnownSize()),
          reader(initial_reader == nullptr ? arrow::Future<Reader>()
                                           : arrow::Future<Reader>::MakeFinished(std::move(initial_reader))) {}

    ~ReaderState() {
      if (!origin_file->closed()) {
        (void)origin_file->Close();
      }
    }

    const std::shared_ptr<TalonFileSystemState> filesystem;
    const std::shared_ptr<arrow::io::RandomAccessFile> origin_file;
    const std::string key;
    std::atomic<int64_t> known_size;
    std::mutex mutex;
    arrow::Future<Reader> reader;
  };

  static void FinishInitialization(const std::shared_ptr<ReaderState>& state,
                                   const arrow::Result<Metadata>& metadata_result) noexcept {
    // Completion can synchronously trigger a retry that replaces state->reader.
    // Keep this attempt's Future alive independently of the state member.
    auto ready = state->reader;
    Reader shared_reader;
    arrow::Status status;
    try {
      status = [&]() -> arrow::Status {
        ARROW_ASSIGN_OR_RAISE(const auto metadata, metadata_result);
        const auto& filesystem = *state->filesystem;
        const std::string path = filesystem.config.bucket_name + "/" + state->key;
        if (metadata == nullptr || !metadata->Contains("ETag")) {
          return arrow::Status::IOError("Missing ETag metadata for Talon object: ", path);
        }
        ARROW_ASSIGN_OR_RAISE(auto version, metadata->Get("ETag"));
        // Talon's versioned cache and If-Match use the unquoted origin ETag.
        boost::trim_if(version, boost::is_any_of("\""));
        if (boost::all(version, boost::is_any_of(" \t\r\n"))) {
          return arrow::Status::IOError("Empty ETag metadata for Talon object: ", path);
        }
        // The provider caches its size with metadata in the same HEAD.
        ARROW_ASSIGN_OR_RAISE(const auto size, state->origin_file->GetSize());
        if (size < 0) {
          return arrow::Status::IOError("Invalid size for Talon object: ", path, ": ", size);
        }
        const TalonObjectStat stat{static_cast<uint64_t>(size), std::move(version)};
        ARROW_ASSIGN_OR_RAISE(
            auto reader, filesystem.client->OpenObject(filesystem.config.cloud_provider, filesystem.config.bucket_name,
                                                       state->key, stat));
        shared_reader = std::make_shared<TalonObjectReader>(std::move(reader));
        state->filesystem->object_stats.put(state->key, stat);
        state->known_size.store(size, std::memory_order_release);
        return arrow::Status::OK();
      }();
    } catch (const std::exception& error) {
      status = AsyncError("Failed to initialize Talon reader", error);
    }
    // Never complete under the state lock: continuations can retry an error
    // or submit another read immediately. The result owns no ReaderState.
    if (!status.ok())
      return PublishRead(ready, std::move(status));
    PublishRead(ready, std::move(shared_reader));
  }

  static void StartInitialization(std::shared_ptr<ReaderState> state) noexcept {
    try {
      // TODO(jiaqizho): In small_reads mode, a preceding large origin GET may have cached
      // the object size without metadata. Reuse that size without I/O and open
      // an unchecked Talon reader instead of issuing HEAD solely for the ETag.
      auto metadata = state->origin_file->ReadMetadataAsync(state->filesystem->io_context);
      // The runtime task reads the completed Future directly. Copying an
      // Arrow error Result here would allocate inside its noexcept copy.
      auto finish = std::make_unique<TalonTask>([state, metadata] { FinishInitialization(state, metadata.result()); });
      metadata.AddCallback([finish = std::move(finish)](const arrow::Result<Metadata>&) mutable {
        // Reclaim the task and its captured state on the runtime thread.
        talon_dispatch(
            [](void* context) {
              std::unique_ptr<TalonTask> task(static_cast<TalonTask*>(context));
              (*task)();
            },
            finish.release());
      });
    } catch (const std::exception& error) {
      auto ready = state->reader;
      auto status = AsyncError("Failed to read Talon metadata", error);
      PublishRead(ready, std::move(status));
    }
  }

  arrow::Future<Reader> EnsureReaderAsync() {
    if (closed_) {
      return arrow::Future<Reader>::MakeFinished(arrow::Status::Invalid("Operation on closed Talon input file"));
    }
    arrow::Future<Reader> ready;
    std::unique_ptr<TalonTask> start;
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      if (state_->reader.is_valid() && (!state_->reader.is_finished() || state_->reader.result().ok())) {
        return state_->reader;
      }
      ready = arrow::Future<Reader>::Make();
      start = std::make_unique<TalonTask>([state = state_] { StartInitialization(state); });
      state_->reader = ready;
    }
    // This first dispatch runs on the submitting thread, before any HEAD, so
    // lazy Tokio runtime construction can never happen on a CRT callback.
    talon_dispatch(
        [](void* context) {
          std::unique_ptr<TalonTask> task(static_cast<TalonTask*>(context));
          (*task)();
        },
        start.release());
    return ready;
  }

  std::shared_ptr<ReaderState> state_;
  // Each read captures the file-local routing policy. Both routes reuse the
  // existing origin handle for direct reads or Talon fallback.
  std::atomic<bool> talon_enabled_{true};
  arrow::MemoryPool* const pool_;
  int64_t pos_ = 0;
  bool closed_ = false;
};

class TalonFileSystem final : public arrow::fs::FileSystem,
                              public UploadConditional,
                              public UploadSizable,
                              public Observable {
  public:
  TalonFileSystem(ArrowFileSystemConfig config, ArrowFileSystemPtr origin_fs, std::shared_ptr<TalonClient> client)
      : arrow::fs::FileSystem(origin_fs->io_context()),
        origin_fs_(std::move(origin_fs)),
        state_(std::make_shared<TalonFileSystemState>(std::move(config), std::move(client), io_context())) {}

  std::string type_name() const override { return origin_fs_->type_name(); }

  arrow::Result<std::string> NormalizePath(std::string path) override {
    return origin_fs_->NormalizePath(std::move(path));
  }

  arrow::Result<std::string> PathFromUri(const std::string& uri) const override { return origin_fs_->PathFromUri(uri); }

  arrow::Result<std::string> MakeUri(std::string path) const override { return origin_fs_->MakeUri(std::move(path)); }

  bool Equals(const arrow::fs::FileSystem& other) const override {
    if (this == &other) {
      return true;
    }
    const auto* talon = dynamic_cast<const TalonFileSystem*>(&other);
    return talon != nullptr && state_->config.bucket_name == talon->state_->config.bucket_name &&
           state_->config.cloud_provider == talon->state_->config.cloud_provider &&
           state_->config.talon_mode == talon->state_->config.talon_mode &&
           state_->config.talon_open_only == talon->state_->config.talon_open_only &&
           (state_->config.talon_mode != TalonMode::SmallReads ||
            state_->config.talon_small_read_threshold == talon->state_->config.talon_small_read_threshold) &&
           state_->config.talon_coordinator == talon->state_->config.talon_coordinator &&
           state_->config.talon_namespace == talon->state_->config.talon_namespace &&
           state_->config.talon_block_size == talon->state_->config.talon_block_size &&
           state_->config.talon_max_idle_per_addr == talon->state_->config.talon_max_idle_per_addr &&
           ((state_->config.credential_endpoint.empty() && talon->state_->config.credential_endpoint.empty() &&
             !ShouldTalonUseCredentialBroker(state_->config) &&
             !ShouldTalonUseCredentialBroker(talon->state_->config)) ||
            state_->config.GetCacheKey() == talon->state_->config.GetCacheKey()) &&
           origin_fs_->Equals(*talon->origin_fs_);
  }

  arrow::Result<arrow::fs::FileInfo> GetFileInfo(const std::string& path) override {
    return origin_fs_->GetFileInfo(path);
  }

  arrow::Result<arrow::fs::FileInfoVector> GetFileInfo(const arrow::fs::FileSelector& selector) override {
    return origin_fs_->GetFileInfo(selector);
  }

  arrow::fs::FileInfoGenerator GetFileInfoGenerator(const arrow::fs::FileSelector& selector) override {
    return origin_fs_->GetFileInfoGenerator(selector);
  }

  arrow::Status CreateDir(const std::string& path, bool recursive) override {
    return origin_fs_->CreateDir(path, recursive);
  }

  arrow::Status DeleteDir(const std::string& path) override { return origin_fs_->DeleteDir(path); }

  arrow::Status DeleteDirContents(const std::string& path, bool missing_dir_ok) override {
    return origin_fs_->DeleteDirContents(path, missing_dir_ok);
  }

  arrow::Status DeleteRootDirContents() override { return origin_fs_->DeleteRootDirContents(); }

  arrow::Status DeleteFile(const std::string& path) override { return origin_fs_->DeleteFile(path); }

  arrow::Status Move(const std::string& src, const std::string& dest) override { return origin_fs_->Move(src, dest); }

  arrow::Status CopyFile(const std::string& src, const std::string& dest) override {
    return origin_fs_->CopyFile(src, dest);
  }

  arrow::Result<std::shared_ptr<arrow::io::InputStream>> OpenInputStream(const std::string& path) override {
    ARROW_ASSIGN_OR_RAISE(auto file, OpenTalon(path));
    return std::static_pointer_cast<arrow::io::InputStream>(std::move(file));
  }

  arrow::Result<std::shared_ptr<arrow::io::InputStream>> OpenInputStream(const arrow::fs::FileInfo& info) override {
    ARROW_ASSIGN_OR_RAISE(auto file, OpenInputFile(info));
    return std::static_pointer_cast<arrow::io::InputStream>(std::move(file));
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const std::string& path) override {
    return OpenTalon(path);
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenInputFile(const arrow::fs::FileInfo& info) override {
    // Reject a known non-file before resolving its object metadata.
    if (info.type() == arrow::fs::FileType::NotFound) {
      return arrow::fs::internal::PathNotFound(info.path());
    }
    if (info.type() != arrow::fs::FileType::File && info.type() != arrow::fs::FileType::Unknown) {
      return arrow::fs::internal::NotAFile(info.path());
    }
    return OpenTalon(info.path(), info.size());
  }

  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStream(
      const std::string& path, const std::shared_ptr<const arrow::KeyValueMetadata>& metadata) override {
    return origin_fs_->OpenOutputStream(path, metadata);
  }

  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenAppendStream(
      const std::string& path, const std::shared_ptr<const arrow::KeyValueMetadata>& metadata) override {
    return origin_fs_->OpenAppendStream(path, metadata);
  }

  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenConditionalOutputStream(
      const std::string& path, std::shared_ptr<arrow::KeyValueMetadata> metadata) override {
    const auto conditional = std::dynamic_pointer_cast<UploadConditional>(origin_fs_);
    if (conditional == nullptr) {
      return arrow::Status::NotImplemented("Talon cannot forward conditional output stream for path '", path,
                                           "': origin filesystem type '", origin_fs_->type_name(),
                                           "' does not implement UploadConditional");
    }
    return conditional->OpenConditionalOutputStream(path, std::move(metadata));
  }

  arrow::Result<std::shared_ptr<arrow::io::OutputStream>> OpenOutputStreamWithUploadSize(
      const std::string& path,
      const std::shared_ptr<const arrow::KeyValueMetadata>& metadata,
      int64_t part_size) override {
    const auto sizable = std::dynamic_pointer_cast<UploadSizable>(origin_fs_);
    if (sizable == nullptr) {
      return arrow::Status::NotImplemented("Talon cannot forward sized output stream for path '", path,
                                           "' with part size ", part_size, ": origin filesystem type '",
                                           origin_fs_->type_name(), "' does not implement UploadSizable");
    }
    return sizable->OpenOutputStreamWithUploadSize(path, metadata, part_size);
  }

  arrow::Result<std::unordered_map<std::string, std::shared_ptr<FilesystemMetrics>>> GetMetricsSources()
      const override {
    const auto observable = std::dynamic_pointer_cast<Observable>(origin_fs_);
    std::unordered_map<std::string, std::shared_ptr<FilesystemMetrics>> sources;
    if (observable != nullptr) {
      ARROW_ASSIGN_OR_RAISE(sources, observable->GetMetricsSources());
    }
    sources.emplace(kTalonMetricsSource, state_->metrics);
    return sources;
  }

  private:
  arrow::Result<std::string> ObjectKey(const std::string& path) const {
    const std::string prefix = state_->config.bucket_name + "/";
    if (!path.starts_with(prefix)) {
      return arrow::Status::Invalid("Talon path does not belong to configured bucket ", state_->config.bucket_name,
                                    ": ", path);
    }
    const std::string key = path.substr(prefix.size());
    if (key.empty()) {
      return arrow::Status::Invalid("Talon object key must be non-empty");
    }
    return key;
  }

  arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> OpenTalon(const std::string& path,
                                                                        const int64_t size = -1) {
    ARROW_ASSIGN_OR_RAISE(const auto key, ObjectKey(path));
    // Storage objects are immutable. A supplied size avoids HEAD and uses
    // Talon's unchecked version; only unknown sizes need cached origin metadata.
    const auto initial_stat = size >= 0
                                  ? std::optional<TalonObjectStat>(TalonObjectStat{static_cast<uint64_t>(size), ""})
                                  : state_->object_stats.get(key);
    arrow::fs::FileInfo info(path, arrow::fs::FileType::File);
    if (initial_stat.has_value()) {
      // Also keep origin fallback reads from issuing another HEAD for size.
      info.set_size(static_cast<int64_t>(initial_stat->size));
    }
    ARROW_ASSIGN_OR_RAISE(auto origin_file, origin_fs_->OpenInputFile(info));
    std::shared_ptr<TalonObjectReader> reader;
    if (initial_stat.has_value()) {
      ARROW_ASSIGN_OR_RAISE(
          auto initial_reader,
          state_->client->OpenObject(state_->config.cloud_provider, state_->config.bucket_name, key, initial_stat));
      reader = std::make_shared<TalonObjectReader>(std::move(initial_reader));
    }
    return std::make_shared<TalonInputFileImpl>(state_, std::move(origin_file), key, std::move(reader));
  }

  const ArrowFileSystemPtr origin_fs_;
  const std::shared_ptr<TalonFileSystemState> state_;
};

}  // namespace

namespace internal {

bool ControlTalonForFile(arrow::io::RandomAccessFile* file, bool enable) {
  if (auto* talon_file = dynamic_cast<TalonInputFile*>(file)) {
    return talon_file->ControlTalon(enable);
  }
  return dynamic_cast<NonBlockingRandomAccessFile*>(file) != nullptr;
}

arrow::Result<ArrowFileSystemPtr> MakeTalonFileSystem(const ArrowFileSystemConfig& config,
                                                      ArrowFileSystemPtr origin_fs,
                                                      std::string bucket) {
  auto talon_config = config;
  // Readers use the producer's normalized bucket rather than the original spelling.
  talon_config.bucket_name = std::move(bucket);
  // The native S3 filesystem can resolve its signing region from the SDK
  // environment or profile. Reuse it for Talon when fs.region is unset.
  if (const auto* s3 = config.region.empty() ? dynamic_cast<const S3FileSystem*>(origin_fs.get()) : nullptr) {
    talon_config.region = s3->region();
  }
  ARROW_ASSIGN_OR_RAISE(auto client, TalonClient::Make(talon_config));
  return std::make_shared<TalonFileSystem>(std::move(talon_config), std::move(origin_fs), std::move(client));
}

}  // namespace internal

}  // namespace milvus_storage::talon
