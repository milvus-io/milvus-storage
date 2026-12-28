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

#pragma once

#include <exception>
#include <memory>
#include <new>
#include <utility>

#include <arrow/buffer.h>
#include <arrow/io/interfaces.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/type.h>
#include <arrow/util/future.h>
#include <arrow/util/thread_pool.h>
#include <folly/futures/Future.h>
#include <folly/futures/Promise.h>

#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "milvus-storage/format/footer_bundle.h"

namespace milvus_storage::footer_bundle {

inline constexpr char kVersionKey[] = "milvus.footer_bundle.format_version";
inline constexpr char kEncodingKey[] = "milvus.footer_bundle.encoding";
inline constexpr char kEncoding[] = "raw_tail_v1";
inline constexpr int64_t kMaxFullReadBytes = 16 * 1024 * 1024;

inline std::shared_ptr<arrow::Schema> schema() {
  return arrow::schema({arrow::field("path", arrow::utf8(), false), arrow::field("file_size", arrow::uint64(), false),
                        arrow::field("footer_bytes", arrow::binary(), false)});
}

template <typename ArrowFuture, typename T = typename ArrowFuture::SyncType>
inline folly::SemiFuture<T> bridge_arrow_future(
    ArrowFuture arrow_future, std::shared_ptr<arrow::internal::Executor> executor_keep_alive = nullptr) {
  // Arrow defines SyncType as Status for Future<> and Result<V> for Future<V>.
  // The optional executor is retained only for callers whose Arrow work uses
  // a short-lived adapter; it does not affect continuation scheduling here.
  folly::Promise<T> promise;
  auto semi_future = promise.getSemiFuture();
  arrow_future.AddCallback(
      [promise = std::move(promise), executor_keep_alive = std::move(executor_keep_alive)](const T& result) mutable {
        (void)executor_keep_alive;
        promise.setValue(result);
      });
  return semi_future;
}

// Arrow 17's TransferAlways drops Executor::Spawn failures after a DCHECK.
// Keep provider callbacks limited to enqueueing and propagate rejection through
// the transferred Future instead of letting exceptions escape noexcept callbacks.
template <typename ArrowFuture, typename T = typename ArrowFuture::SyncType>
inline ArrowFuture transfer_arrow_future(ArrowFuture arrow_future,
                                         const std::shared_ptr<arrow::internal::Executor>& executor) {
  auto transferred = ArrowFuture::Make();
  try {
    arrow_future.AddCallback([transferred, executor](const T& result) mutable {
      arrow::Status spawn_status;
      try {
        spawn_status =
            executor->Spawn([transferred, result]() mutable { transferred.MarkFinished(std::move(result)); });
      } catch (const std::bad_alloc& e) {
        transferred.MarkFinished(arrow::Status::OutOfMemory("Failed to transfer Arrow future: ", e.what()));
        return;
      } catch (const std::exception& e) {
        transferred.MarkFinished(arrow::Status::UnknownError("Failed to transfer Arrow future: ", e.what()));
        return;
      } catch (...) {
        transferred.MarkFinished(arrow::Status::UnknownError("Unknown exception while transferring Arrow future"));
        return;
      }
      if (!spawn_status.ok()) {
        transferred.MarkFinished(std::move(spawn_status));
      }
    });
  } catch (const std::bad_alloc& e) {
    transferred.MarkFinished(arrow::Status::OutOfMemory("Failed to register Arrow future transfer: ", e.what()));
  } catch (const std::exception& e) {
    transferred.MarkFinished(arrow::Status::UnknownError("Failed to register Arrow future transfer: ", e.what()));
  } catch (...) {
    transferred.MarkFinished(arrow::Status::UnknownError("Unknown exception while registering Arrow future transfer"));
  }
  return transferred;
}

inline arrow::Future<std::shared_ptr<arrow::Buffer>> read_range_async(
    const std::shared_ptr<arrow::io::RandomAccessFile>& file,
    const int64_t position,
    const int64_t nbytes,
    const std::shared_ptr<arrow::internal::Executor>& executor) {
  if (position < 0 || nbytes < 0) {
    return arrow::Future<std::shared_ptr<arrow::Buffer>>::MakeFinished(
        arrow::Status::Invalid("Invalid async read range: position=", position, ", size=", nbytes));
  }

  if (auto* async_file = dynamic_cast<milvus_storage::NonBlockingRandomAccessFile*>(file.get())) {
    ARROW_ASSIGN_OR_RAISE(auto buffer, arrow::AllocateResizableBuffer(nbytes, file->io_context().pool()));
    auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(async_file);
    auto read_future = talon_file ? talon_file->ReadExactAtAsync(position, nbytes, buffer->mutable_data())
                                  : async_file->ReadAtAsyncInto(position, nbytes, buffer->mutable_data());
    auto finish_read = [file, buffer = std::move(buffer),
                        nbytes](int64_t bytes_read) mutable -> arrow::Result<std::shared_ptr<arrow::Buffer>> {
      if (bytes_read < 0 || bytes_read > nbytes) {
        return arrow::Status::IOError("Invalid async read result: requested ", nbytes, " bytes but received ",
                                      bytes_read);
      }
      ARROW_RETURN_NOT_OK(buffer->Resize(bytes_read));
      return std::shared_ptr<arrow::Buffer>(std::move(buffer));
    };
    if (!executor) {
      // Only synchronous open waits here. Keep CPU work off the CRT callback.
      ARROW_ASSIGN_OR_RAISE(auto bytes_read, read_future.result());
      return finish_read(bytes_read);
    }
    return transfer_arrow_future(std::move(read_future), executor).Then(std::move(finish_read));
  }

  if (!executor) {
    return file->ReadAt(position, nbytes);
  }
  return transfer_arrow_future(file->ReadAsync(file->io_context(), position, nbytes), executor)
      .Then([file](std::shared_ptr<arrow::Buffer> buffer) -> arrow::Result<std::shared_ptr<arrow::Buffer>> {
        return buffer;
      });
}

}  // namespace milvus_storage::footer_bundle
