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

#include "milvus-storage/format/column_group_lazy_reader.h"

#include <algorithm>
#include <future>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <arrow/array.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <arrow/table.h>
#include <arrow/table_builder.h>
#include <arrow/type.h>
#include <arrow/type_fwd.h>
#include <fmt/format.h>
#include <folly/ScopeGuard.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/lrucache.h"
#include "milvus-storage/common/macro.h"  // for UNLIKELY
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/format/iceberg/iceberg_format_reader.h"
#include "milvus-storage/format/deltalake/deltalake_format_reader.h"
#include "milvus-storage/format/lance/lance_table_reader.h"
#include "column_group_file_reader.h"
#include "milvus-storage/format/paimon/paimon_format_reader.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"

namespace milvus_storage::api {

template <typename ReaderT>
class ColumnGroupLazyReaderImpl : public ColumnGroupLazyReader {
  public:
  ColumnGroupLazyReaderImpl(const std::shared_ptr<arrow::Schema>& schema,
                            const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
                            const std::shared_ptr<const milvus_storage::api::Properties>& properties,
                            const std::vector<std::string>& needed_columns,
                            const std::function<std::string(const std::string&)>& key_retriever,
                            const milvus_storage::MetadataCache& cache);

  ~ColumnGroupLazyReaderImpl() override = default;

  arrow::Result<std::shared_ptr<arrow::Table>> take(const std::vector<int64_t>& row_indices,
                                                    size_t parallelism = 1) override;
  folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> take_async(TakeTask&& task) override;

  private:
  arrow::Result<std::shared_ptr<arrow::Table>> take_files_impl(std::span<const TakeTask> tasks);
  arrow::Result<std::shared_ptr<arrow::Table>> take_impl(const std::vector<int64_t>& row_indices, size_t parallelism);
  folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> take_async_impl(TakeTask&& task,
                                                                                  const tracing::OperationTrace& trace);

  arrow::Result<std::shared_ptr<arrow::Table>> take_files(std::span<const TakeTask> tasks);
  std::shared_ptr<ColumnGroup> column_group_;
  ColumnGroupFileReader<ReaderT> files_;
};

template <typename ReaderT>
arrow::Result<std::shared_ptr<arrow::Table>> ColumnGroupLazyReaderImpl<ReaderT>::take_files(
    std::span<const TakeTask> tasks) {
  return tracing::Run("storage.read_task", [&]() { return take_files_impl(tasks); }, false,
                      {.operation = "take_rows_from_files", .format = column_group_->format.c_str()});
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<arrow::Table>> ColumnGroupLazyReaderImpl<ReaderT>::take_files_impl(
    std::span<const TakeTask> tasks) {
  std::vector<std::shared_ptr<arrow::Table>> tables;
  for (const auto& task : tasks) {
    ARROW_ASSIGN_OR_RAISE(auto reader, files_.open(task.file_index));
    ARROW_ASSIGN_OR_RAISE(auto table, reader->take(task.file_offsets));
    tables.emplace_back(std::move(table));
  }
  if (tables.size() == 1) {
    return tables.front();
  }
  return arrow::ConcatenateTables(tables);
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<arrow::Table>> ColumnGroupLazyReaderImpl<ReaderT>::take(
    const std::vector<int64_t>& row_indices, size_t parallelism) {
  return tracing::Run("storage.read", [&]() { return take_impl(row_indices, parallelism); }, false,
                      {.operation = "take"});
}

template <typename ReaderT>
arrow::Result<std::shared_ptr<arrow::Table>> ColumnGroupLazyReaderImpl<ReaderT>::take_impl(
    const std::vector<int64_t>& row_indices, size_t parallelism) {
  FIU_RETURN_ON(FIUKEY_TAKE_ROWS_FAIL,
                arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_TAKE_ROWS_FAIL)));

  auto pool = parallelism > 1 ? ThreadPoolHolder::GetThreadPool(parallelism) : nullptr;
  const size_t workers = pool ? pool->numThreads() : 1;
  const size_t rows_per_batch =
      workers > 1 && row_indices.size() >= workers ? 1 + (row_indices.size() - 1) / workers : 0;
  ARROW_ASSIGN_OR_RAISE(auto tasks, TakeTask::Build({column_group_}, row_indices, rows_per_batch));
  if (rows_per_batch == 0) {
    return take_files(tasks);
  }

  std::vector<std::future<arrow::Result<std::shared_ptr<arrow::Table>>>> futures;
  // Workers borrow the plan and reader. Drain outstanding work even if a read fails.
  auto drain = folly::makeGuard([&]() noexcept {
    for (auto& future : futures) {
      if (future.valid()) {
        future.wait();
      }
    }
  });
  for (size_t first = 0; first < tasks.size();) {
    const size_t batch_number = tasks[first].original_position / rows_per_batch;
    size_t end = first + 1;
    while (end < tasks.size() && tasks[end].original_position / rows_per_batch == batch_number) {
      ++end;
    }
    auto batch = std::span<const TakeTask>(tasks).subspan(first, end - first);
    first = end;
    std::packaged_task<arrow::Result<std::shared_ptr<arrow::Table>>()> work(
        tracing::Bind([this, batch]() { return take_files(batch); }));
    futures.emplace_back(work.get_future());
    pool->add(std::move(work));
  }

  std::vector<std::shared_ptr<arrow::Table>> result_tables;
  for (auto& future : futures) {
    ARROW_ASSIGN_OR_RAISE(auto table, future.get());
    result_tables.emplace_back(std::move(table));
  }
  return arrow::ConcatenateTables(result_tables);
}

template <typename ReaderT>
folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> ColumnGroupLazyReaderImpl<ReaderT>::take_async(
    TakeTask&& task) {
  return tracing::RunAsync(
      "storage.read_task",
      [&](const tracing::OperationTrace& trace) { return take_async_impl(std::move(task), trace); }, "take_async",
      column_group_->format.c_str());
}

template <typename ReaderT>
folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> ColumnGroupLazyReaderImpl<ReaderT>::take_async_impl(
    TakeTask&& task, const tracing::OperationTrace& trace) {
  FOLLY_ARROW_RETURN_IF_CANCELLED(task.cancellation);
  FIU_RETURN_ON(FIUKEY_TAKE_ROWS_FAIL,
                folly::makeSemiFuture(arrow::Result<std::shared_ptr<arrow::Table>>(
                    arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_TAKE_ROWS_FAIL)))));

  // Open one independent reader for this file-scoped task; no mutable format
  // reader is shared with another in-flight take.
  return files_.open_async(task.file_index, task.cancellation)
      .defer(tracing::CompleteAsync(
          trace,
          [trace, rows_in_file = std::move(task.file_offsets),
           cancellation = task.cancellation](arrow::Result<std::shared_ptr<ReaderT>>&& reader_result)
              -> folly::SemiFuture<arrow::Result<std::shared_ptr<arrow::Table>>> {
            FOLLY_ARROW_ASSIGN_OR_RAISE(auto reader, std::move(reader_result));
            FOLLY_ARROW_RETURN_IF_CANCELLED(cancellation);
            return reader->take_async(rows_in_file)
                .defer(tracing::CompleteAsync(trace,
                                              [reader = std::move(reader), cancellation](
                                                  arrow::Result<std::shared_ptr<arrow::Table>>&& table_result)
                                                  -> arrow::Result<std::shared_ptr<arrow::Table>> {
                                                // Lifetime-only capture: backend state must outlive the async take.
                                                (void)reader;
                                                ARROW_RETURN_NOT_OK(table_result.status());
                                                ARROW_RETURN_IF_CANCELLED(cancellation);
                                                return std::move(table_result);
                                              }));
          }));
}

template <typename ReaderT>
ColumnGroupLazyReaderImpl<ReaderT>::ColumnGroupLazyReaderImpl(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::vector<std::string>& needed_columns,
    const std::function<std::string(const std::string&)>& key_retriever,
    const milvus_storage::MetadataCache& cache)
    : column_group_(column_group),
      files_(column_group, schema, properties, needed_columns, key_retriever, cache, /*eager=*/false) {}

arrow::Result<std::unique_ptr<ColumnGroupLazyReader>> ColumnGroupLazyReader::create(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::shared_ptr<milvus_storage::api::ColumnGroup>& column_group,
    const std::shared_ptr<const milvus_storage::api::Properties>& properties,
    const std::vector<std::string>& needed_columns,
    const std::function<std::string(const std::string&)>& key_retriever,
    const milvus_storage::MetadataCache& cache) {
  if (!column_group) {
    return arrow::Status::Invalid("Column group cannot be null");
  }

  std::shared_ptr<arrow::Schema> out_schema;
  std::vector<std::string> filtered_columns;
  for (const auto& col_name : needed_columns) {
    if (std::find(column_group->columns.begin(), column_group->columns.end(), col_name) !=
        column_group->columns.end()) {
      filtered_columns.emplace_back(col_name);
    }
  }

  if (schema) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto& col_name : filtered_columns) {
      auto field = schema->GetFieldByName(col_name);
      assert(field);
      fields.emplace_back(field);
    }
    out_schema = std::make_shared<arrow::Schema>(fields);
  }
  // When schema is nullptr, out_schema stays nullptr;
  // the RecordBatches returned by the format reader will carry the file schema.

  return cache.dispatch(
      column_group->format,
      [&](auto typed_cache) -> arrow::Result<std::unique_ptr<ColumnGroupLazyReader>> {
        if (!typed_cache) {
          return arrow::Status::Invalid("Format reader metadata cache is null");
        }

        using TypedCache = typename decltype(typed_cache)::element_type;
        using ReaderT = typename TypedCache::ReaderType;
        return std::make_unique<ColumnGroupLazyReaderImpl<ReaderT>>(out_schema, column_group, properties,
                                                                    filtered_columns, key_retriever, cache);
      },
      properties);
}

}  // namespace milvus_storage::api
