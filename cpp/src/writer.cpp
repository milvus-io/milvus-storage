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

#include "milvus-storage/writer.h"

#include <cstdint>
#include <future>
#include <iostream>
#include <regex>
#include <sstream>
#include <memory>
#include <queue>
#include <algorithm>

#include <arrow/io/file.h>
#include <arrow/util/key_value_metadata.h>
#include <arrow/util/thread_pool.h>
#include <arrow/array.h>
#include <arrow/type.h>
#include <arrow/compute/api.h>
#include <parquet/properties.h>
#include <fmt/format.h>
#include <folly/ScopeGuard.h>

#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/common/config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/metadata.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/common/log.h"
#include "milvus-storage/format/column_group_writer.h"
#include "tracing/runtime.h"

namespace milvus_storage::api {

// ==================== Column Group Policy Implementations ====================

/**
 * @brief Simple column group policy that puts all columns in a single group
 *
 * This policy is suitable for datasets where all columns are typically accessed together,
 * or for small datasets where the overhead of multiple files isn't justified.
 */
class SingleColumnGroupPolicy : public ColumnGroupPolicy {
  public:
  explicit SingleColumnGroupPolicy(std::shared_ptr<arrow::Schema> schema,
                                   const std::string& default_format = LOON_FORMAT_PARQUET)
      : ColumnGroupPolicy(std::move(schema), default_format) {}

  [[nodiscard]] bool requires_sample() const override;

  arrow::Status sample(const std::shared_ptr<arrow::RecordBatch>& batch) override;

  [[nodiscard]] std::vector<std::shared_ptr<ColumnGroup>> get_column_groups() const override;
};

/**
 * @brief Column group policy that creates column groups based on the schema
 *
 * This policy creates column groups based on the schema.
 */
class SchemaBasedColumnGroupPolicy : public ColumnGroupPolicy {
  public:
  explicit SchemaBasedColumnGroupPolicy(std::shared_ptr<arrow::Schema> schema,
                                        const std::vector<std::string>& column_name_patterns,
                                        const std::vector<std::string>& column_name_formats,
                                        const std::string& default_format = LOON_FORMAT_PARQUET)
      : ColumnGroupPolicy(std::move(schema), default_format),
        column_name_patterns_(column_name_patterns),
        column_name_formats_(column_name_formats) {}

  [[nodiscard]] bool requires_sample() const override;

  arrow::Status sample(const std::shared_ptr<arrow::RecordBatch>& batch) override;

  [[nodiscard]] std::vector<std::shared_ptr<ColumnGroup>> get_column_groups() const override;

  private:
  std::vector<std::string> column_name_patterns_;
  std::vector<std::string> column_name_formats_;
};

/**
 * @brief Column group policy that creates column groups based on the size of the columns
 *
 * This policy creates column groups based on the size of the columns.
 */
class SizeBasedColumnGroupPolicy : public ColumnGroupPolicy {
  public:
  explicit SizeBasedColumnGroupPolicy(std::shared_ptr<arrow::Schema> schema,
                                      int64_t max_avg_column_size,
                                      int64_t max_columns_in_group,
                                      const std::string& default_format = LOON_FORMAT_PARQUET)
      : ColumnGroupPolicy(std::move(schema), default_format),
        max_avg_column_size_(max_avg_column_size),
        max_columns_in_group_(max_columns_in_group) {}

  [[nodiscard]] bool requires_sample() const override { return true; }

  arrow::Status sample(const std::shared_ptr<arrow::RecordBatch>& batch) override;

  [[nodiscard]] std::vector<std::shared_ptr<ColumnGroup>> get_column_groups() const override;

  private:
  int64_t max_avg_column_size_;
  int64_t max_columns_in_group_;
  mutable std::vector<int64_t> column_sizes_;  // Cached column sizes from sampling
};

ColumnGroupPolicy::ColumnGroupPolicy(std::shared_ptr<arrow::Schema> schema, const std::string& default_format)
    : schema_(std::move(schema)), default_format_(default_format) {}

arrow::Result<std::unique_ptr<ColumnGroupPolicy>> ColumnGroupPolicy::create_column_group_policy(
    const std::shared_ptr<const Properties>& properties_map, const std::shared_ptr<arrow::Schema>& schema) {
  ARROW_ASSIGN_OR_RAISE(auto policy_name, GetValue<std::string>(properties_map, PROPERTY_WRITER_POLICY));
  ARROW_ASSIGN_OR_RAISE(auto fallback_format, GetValue<std::string>(properties_map, PROPERTY_WRITER_FORMAT));

  if (policy_name == LOON_COLUMN_GROUP_POLICY_SINGLE) {
    return std::make_unique<SingleColumnGroupPolicy>(schema, fallback_format);
  } else if (policy_name == LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED) {
    ARROW_ASSIGN_OR_RAISE(auto patterns,
                          GetValue<std::vector<std::string>>(properties_map, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS));
    ARROW_ASSIGN_OR_RAISE(auto formats,
                          GetValue<std::vector<std::string>>(properties_map, PROPERTY_WRITER_SCHEMA_BASE_FORMATS));
    if (!formats.empty() && formats.size() != patterns.size()) {
      return arrow::Status::Invalid(
          fmt::format("Schema-based writer formats size must match patterns size. "
                      "[patterns_size={}, formats_size={}]",
                      patterns.size(), formats.size()));
    }
    return std::make_unique<SchemaBasedColumnGroupPolicy>(schema, std::move(patterns), std::move(formats),
                                                          fallback_format);
  } else if (policy_name == LOON_COLUMN_GROUP_POLICY_SIZE_BASED) {
    ARROW_ASSIGN_OR_RAISE(auto max_avg_column_size, GetValue<int64_t>(properties_map, PROPERTY_WRITER_SIZE_BASE_MACS));
    ARROW_ASSIGN_OR_RAISE(auto max_columns_in_group, GetValue<int64_t>(properties_map, PROPERTY_WRITER_SIZE_BASE_MCIG));
    return std::move(std::make_unique<SizeBasedColumnGroupPolicy>(schema, max_avg_column_size, max_columns_in_group,
                                                                  fallback_format));
  }

  return arrow::Status::Invalid(fmt::format("Unknown column group policy: {}, Valid policies are: [{}, {}, {}]",
                                            policy_name,                            // NOLINT
                                            LOON_COLUMN_GROUP_POLICY_SINGLE,        // NOLINT
                                            LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED,  // NOLINT
                                            LOON_COLUMN_GROUP_POLICY_SIZE_BASED));
}

bool SingleColumnGroupPolicy::requires_sample() const { return false; }

arrow::Status SingleColumnGroupPolicy::sample(const std::shared_ptr<arrow::RecordBatch>& batch) {
  return arrow::Status::OK();  // No sampling needed
}

std::vector<std::shared_ptr<ColumnGroup>> SingleColumnGroupPolicy::get_column_groups() const {
  auto column_group = std::make_shared<ColumnGroup>();
  column_group->columns.reserve(schema_->num_fields());
  for (int i = 0; i < schema_->num_fields(); ++i) {
    column_group->columns.push_back(schema_->field(i)->name());
  }
  column_group->format = default_format_;
  return {column_group};
}

bool SchemaBasedColumnGroupPolicy::requires_sample() const { return false; }

arrow::Status SchemaBasedColumnGroupPolicy::sample(const std::shared_ptr<arrow::RecordBatch>& batch) {
  return arrow::Status::OK();  // No sampling needed
}

std::vector<std::shared_ptr<ColumnGroup>> SchemaBasedColumnGroupPolicy::get_column_groups() const {
  std::vector<std::shared_ptr<ColumnGroup>> column_groups;
  column_groups.resize(column_name_patterns_.size() + 1);

  for (size_t i = 0; i < schema_->num_fields(); ++i) {
    const std::string& field_name = schema_->field(i)->name();
    bool matched = false;

    // Try to match against each config's patterns
    for (size_t j = 0; j < column_name_patterns_.size(); ++j) {
      const auto& pattern = column_name_patterns_[j];
      if (std::regex_match(field_name, std::regex(pattern))) {
        if (column_groups[j] == nullptr) {
          // create a new column group builder
          column_groups[j] = std::make_shared<ColumnGroup>();
          column_groups[j]->format = column_name_formats_.empty() ? default_format_ : column_name_formats_[j];
        }
        column_groups[j]->columns.push_back(field_name);
        matched = true;
        break;
      }
    }

    // If no pattern matched, add to the default group
    if (!matched) {
      if (column_groups[column_name_patterns_.size()] == nullptr) {
        // create a new column group builder for unmatched columns
        column_groups[column_name_patterns_.size()] = std::make_shared<ColumnGroup>();
        column_groups[column_name_patterns_.size()]->format = default_format_;
      }
      column_groups[column_name_patterns_.size()]->columns.push_back(field_name);
    }
  }

  // remove null column groups
  column_groups.erase(std::remove(column_groups.begin(), column_groups.end(), nullptr), column_groups.end());
  return column_groups;
}

arrow::Status SizeBasedColumnGroupPolicy::sample(const std::shared_ptr<arrow::RecordBatch>& batch) {
  if (!batch) {
    return arrow::Status::Invalid("Sample batch cannot be null for SizeBasedColumnGroupPolicy");
  }
  if (batch->num_rows() == 0) {
    return arrow::Status::Invalid("Sample batch cannot be empty (0 rows) for SizeBasedColumnGroupPolicy");
  }

  // Calculate average column sizes based on the sample
  column_sizes_.clear();
  column_sizes_.reserve(schema_->num_fields());

  for (int i = 0; i < schema_->num_fields(); ++i) {
    auto column = batch->column(i);
    int64_t column_size = GetArrowArrayMemorySize(column);
    int64_t avg_size = batch->num_rows() > 0 ? column_size / batch->num_rows() : 0;
    column_sizes_.push_back(avg_size);
  }

  return arrow::Status::OK();
}

ColumnGroups SizeBasedColumnGroupPolicy::get_column_groups() const {
  ColumnGroups column_groups;
  std::vector<std::string> current_group_columns;
  int current_group_id = 0;

  for (int i = 0; i < schema_->num_fields(); ++i) {
    // group all columns if the column size is less than max_avg_column_size_, else create a new group
    if (column_sizes_[i] < max_avg_column_size_ && current_group_columns.size() < max_columns_in_group_) {
      current_group_columns.push_back(schema_->field(i)->name());
    } else {
      // Create a new column group with current columns
      auto column_group = std::make_shared<ColumnGroup>();
      column_group->format = default_format_;
      column_group->columns = current_group_columns;
      column_groups.push_back(column_group);
      current_group_columns.clear();
      current_group_columns.push_back(schema_->field(i)->name());
    }
  }

  // Add the last group if it has columns
  if (!current_group_columns.empty()) {
    auto column_group = std::make_shared<ColumnGroup>();
    column_group->format = default_format_;
    column_group->columns = current_group_columns;
    column_groups.push_back(column_group);
  }

  return column_groups;
}

// ==================== WriterImpl Implementation ====================

/**
 * @brief Concrete implementation of the Writer interface
 *
 * This class provides the actual implementation for writing data to milvus
 * storage datasets using manifest-based metadata. It supports efficient batch
 * writing, column grouping policies, compression, encryption, and automatic
 * manifest generation.
 */
class WriterImpl : public Writer {
  public:
  /**
   * @brief Constructs a WriterImpl instance for a milvus storage dataset
   *
   * Initializes the writer with filesystem access, target location, schema,
   * column grouping policy, and write configuration. The writer prepares
   * column group writers based on the policy and begins accepting data.
   *
   * @param base_path Base directory path where column group files will be written
   * @param schema Arrow schema defining the logical structure of the data
   * @param column_group_policy Policy for organizing columns into groups
   * @param properties Write configuration properties including compression and encryption
   */
  WriterImpl(std::string base_path,
             std::shared_ptr<arrow::Schema> schema,
             std::unique_ptr<ColumnGroupPolicy> column_group_policy,
             std::shared_ptr<const Properties> properties)
      : base_path_(std::move(base_path)),
        schema_(std::move(schema)),
        column_group_policy_(std::move(column_group_policy)),
        properties_(std::move(properties)),
        cgs_(std::make_shared<ColumnGroups>()),
        buffer_size_(GetValueNoError<int32_t>(properties_, PROPERTY_WRITER_BUFFER_SIZE)) {}

  /**
   * @brief Gets the schema of the dataset being written
   *
   * @return Shared pointer to the Arrow schema
   */
  [[nodiscard]] std::shared_ptr<arrow::Schema> schema() const override { return schema_; }

  /**
   * @brief Writes a record batch to the dataset
   *
   * Distributes the batch data across appropriate column groups based on the
   * configured column group policy. Data is buffered and written to storage
   * when buffers reach their limits or flush() is called.
   *
   * @param batch Arrow RecordBatch containing the data to write
   * @return Status indicating success or error condition
   *
   * @note The batch schema must be compatible with the writer's schema.
   *       All batches written to the same writer should have consistent schemas.
   */
  arrow::Status write(const std::shared_ptr<arrow::RecordBatch>& batch) override {
    FIU_RETURN_ON(FIUKEY_WRITER_WRITE_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_WRITER_WRITE_FAIL)));

    if (closed_) {
      return arrow::Status::Invalid(fmt::format("Cannot write to closed writer. [base_path={}, schema={}]",
                                                base_path_,  // NOLINT
                                                schema_->ToString(true)));
    }

    if (!batch) {
      return arrow::Status::OK();
    }

    // Initialize column group writers if not already done
    if (!initialized_) {
      ARROW_RETURN_NOT_OK(initialize_column_group_writers(batch));
      initialized_ = true;
    }

    ARROW_RETURN_NOT_OK(distribute_batch(batch));

    return arrow::Status::OK();
  }

  /**
   * @brief Forces buffered data to be written to storage
   *
   * Flushes all pending data in column group writers to their respective
   * storage files. This ensures data durability but may impact performance
   * if called too frequently.
   *
   * @return Status indicating success or error condition
   *
   * @note This does not close the writers; additional batches can still be written
   *       after flushing.
   */
  arrow::Status flush() override {
    FIU_RETURN_ON(FIUKEY_WRITER_FLUSH_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_WRITER_FLUSH_FAIL)));

    if (closed_) {
      return arrow::Status::Invalid(fmt::format("Cannot flush closed writer. [base_path={}, schema={}]",
                                                base_path_,  // NOLINT
                                                schema_->ToString(true)));
    }

    // Flush all column group writers
    for (size_t i = 0; i < column_group_writers_.size(); ++i) {
      ARROW_RETURN_NOT_OK(flush_group(i));
    }

    return arrow::Status::OK();
  }

  /**
   * @brief Finalizes the dataset and returns the column groups
   *
   * Closes all column group writers, finalizes storage files, and constructs
   * a column groups containing metadata about the written dataset. After calling
   * close(), no additional data can be written to this writer instance.
   *
   * @return Result containing the dataset column groups, or error status
   *
   * @note This method should be called exactly once per writer instance.
   *       Subsequent calls will return an error.
   */
  arrow::Result<std::shared_ptr<ColumnGroups>> close(const std::vector<std::string_view>& config_keys = {},
                                                     const std::vector<std::string_view>& config_values = {}) override {
    FIU_RETURN_ON(FIUKEY_WRITER_CLOSE_FAIL,
                  arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_WRITER_CLOSE_FAIL)));

    if (closed_) {
      return arrow::Status::Invalid(fmt::format("Writer already closed. [base_path={}, schema={}]",
                                                base_path_,  // NOLINT
                                                schema_->ToString(true)));
    }
    assert(config_keys.size() == config_values.size());

    if (column_group_writers_.size() > column_groups_.size()) {
      return arrow::Status::Invalid(
          fmt::format("Internal error: More column group writers than column groups. [base_path={}, schema={}, "
                      "writers={}, groups={}]",
                      base_path_,  // NOLINT
                      schema_->ToString(true), column_group_writers_.size(), column_groups_.size()));
    }

    closed_ = true;
    ARROW_ASSIGN_OR_RAISE(auto completed, close_column_groups());
    if (column_group_writers_.size() < column_groups_.size()) {
      LOG_STORAGE_WARNING_ << fmt::format(
          "Current writer have not been inited success. just return a emptu column groups."
          "[base_path={}, schema={}, writers={}, groups={}]",
          base_path_,  // NOLINT
          schema_->ToString(true), column_group_writers_.size(), column_groups_.size());
      return cgs_;
    }

    for (size_t i = 0; i < completed.size(); ++i) {
      column_groups_[i]->files = std::move(completed[i]);
      cgs_->emplace_back(column_groups_[i]);
    }
    return cgs_;
  }

  private:
  // ==================== Internal Data Members ====================
  bool closed_{false};       ///< Whether the writer has been closed
  bool initialized_{false};  ///< Whether the writer has been initialized

  std::string base_path_;                                   ///< Base directory for column group files
  std::shared_ptr<arrow::Schema> schema_;                   ///< Logical schema of the dataset
  std::unique_ptr<ColumnGroupPolicy> column_group_policy_;  ///< Policy for organizing columns
  std::shared_ptr<const Properties> properties_;            ///< Write configuration properties

  std::shared_ptr<ColumnGroups> cgs_;                                     ///< Dataset column groups being built
  std::vector<std::shared_ptr<ColumnGroup>> column_groups_;               ///< Column groups metadata
  std::vector<std::unique_ptr<ColumnGroupWriter>> column_group_writers_;  ///< Writers for each column group

  // Memory management components (similar to packed implementation)
  size_t current_memory_usage_{0};          ///< Current memory usage for buffered data
  size_t buffer_size_;                      ///< Maximum buffer size before flushing
  std::vector<size_t> group_memory_usage_;  ///< Buffered input bytes per column group

  // ==================== Internal Helper Methods ====================

  arrow::Result<std::vector<std::vector<ColumnGroupFile>>> close_column_groups() {
    using Files = std::vector<ColumnGroupFile>;
    const auto count = column_group_writers_.size();
    std::vector<Files> completed(count);
    if (count == 1) {
      ARROW_ASSIGN_OR_RAISE(completed.front(), column_group_writers_.front()->Close());
      return completed;
    }

    auto* pool = count == 0 ? nullptr : arrow::internal::GetCpuThreadPool();
    // A pool worker must not block waiting for work queued to its own pool.
    const bool parallel = pool && !pool->OwnsThisThread();

    std::vector<std::future<arrow::Result<Files>>> futures;
    futures.reserve(count);
    // Workers borrow the writers. Drain them on submission errors and failed closes.
    auto drain = folly::makeGuard([&]() noexcept {
      for (auto& future : futures) {
        if (future.valid()) {
          future.wait();
        }
      }
    });
    for (const auto& writer : column_group_writers_) {
      std::packaged_task<arrow::Result<Files>()> task(tracing::Bind([group = writer.get()] { return group->Close(); }));
      auto future = task.get_future();
      if (parallel) {
        ARROW_RETURN_NOT_OK(pool->Spawn(std::move(task)));
      } else {
        task();
      }
      futures.emplace_back(std::move(future));
    }
    for (size_t i = 0; i < count; ++i) {
      ARROW_ASSIGN_OR_RAISE(completed[i], futures[i].get());
    }
    return completed;
  }

  /**
   * @brief Initializes column group writers based on the policy
   *
   * @return Status indicating success or error condition
   */
  arrow::Status initialize_column_group_writers(const std::shared_ptr<arrow::RecordBatch>& batch) {
    // If policy requires sampling and this is the first batch, provide sample
    if (column_group_policy_->requires_sample()) {
      ARROW_RETURN_NOT_OK(column_group_policy_->sample(batch));
    }

    // Get column groups from policy
    column_groups_ = column_group_policy_->get_column_groups();

    if (column_groups_.empty()) {
      return arrow::Status::Invalid(
          fmt::format("Column group policy returned no column groups. [schema_fields={}, schema={}]",
                      schema_->num_fields(), schema_->ToString(true)));
    }

    column_group_writers_.reserve(column_groups_.size());
    for (size_t i = 0; i < column_groups_.size(); ++i) {
      const auto& column_group = column_groups_[i];

      // Create schema for this column group
      std::vector<std::shared_ptr<arrow::Field>> fields;

      for (const auto& column_name : column_group->columns) {
        auto field = schema_->GetFieldByName(column_name);
        if (!field) {
          return arrow::Status::Invalid(fmt::format("Column [col_name={}] not found in schema, schema details: {}",
                                                    column_name,  // NOLINT
                                                    schema_->ToString(true)));
        }
        fields.emplace_back(field);
      }

      auto column_group_schema = std::make_shared<arrow::Schema>(fields);

      // Create column group writer
      ARROW_ASSIGN_OR_RAISE(auto writer,
                            ColumnGroupWriter::create(base_path_, i, column_group, column_group_schema, properties_));

      column_group_writers_.emplace_back(std::move(writer));
      group_memory_usage_.push_back(0);
      FIU_RETURN_ON(
          FIUKEY_WRITER_INIT_COLUMN_GROUP_WRITERS_FAIL,
          arrow::Status::IOError(fmt::format("Injected fault: {}", FIUKEY_WRITER_INIT_COLUMN_GROUP_WRITERS_FAIL)));
    }
    assert(column_group_writers_.size() == column_groups_.size());

    return arrow::Status::OK();
  }

  /**
   * @brief Distributes a record batch to appropriate column group writers
   *
   * @param batch The batch to distribute
   * @return Status indicating success or error condition
   */
  arrow::Status distribute_batch(const std::shared_ptr<arrow::RecordBatch>& batch) {
    if (column_groups_.empty()) {
      return arrow::Status::Invalid("Fail to distribute record batchs, no column groups initialized");
    }

    // Prefer the largest group, not the highest group index. Try each group at
    // most once: incomplete row groups can retain all their input after Flush().
    // Oversized batches and retained tails can exceed the target buffer size.
    size_t next_batch_size = GetRecordBatchMemorySize(batch);
    if (current_memory_usage_ + next_batch_size >= buffer_size_) {
      std::priority_queue<std::pair<size_t, size_t>> candidates;  // (bytes, group_id)
      for (size_t i = 0; i < group_memory_usage_.size(); ++i) {
        if (group_memory_usage_[i] > 0) {
          candidates.emplace(group_memory_usage_[i], i);
        }
      }
      while (current_memory_usage_ + next_batch_size >= buffer_size_ && !candidates.empty()) {
        auto group_id = candidates.top().second;
        candidates.pop();
        ARROW_RETURN_NOT_OK(flush_group(group_id));
      }
    }

    // Split the batch data directly based on column groups and write to each
    for (size_t i = 0; i < column_groups_.size(); ++i) {
      const auto& column_group = column_groups_[i];
      // Create a batch with only the columns for this group
      std::vector<std::shared_ptr<arrow::Array>> arrays;
      std::vector<std::shared_ptr<arrow::Field>> fields;

      for (const auto& column_name : column_group->columns) {
        int field_index = schema_->GetFieldIndex(column_name);
        if (field_index >= 0 && field_index < batch->num_columns()) {
          arrays.push_back(batch->column(field_index));
          fields.push_back(schema_->field(field_index));
        }
      }

      if (!arrays.empty()) {
        auto group_schema = arrow::schema(fields);
        auto group_batch = arrow::RecordBatch::Make(group_schema, batch->num_rows(), arrays);

        // Calculate memory usage for this group's data
        size_t group_memory = GetRecordBatchMemorySize(group_batch);

        // Write data to the column group writer
        if (i >= column_group_writers_.size()) {
          return arrow::Status::Invalid(
              fmt::format("Logical error, current column group index out of range. [index={}, size={}]", i,  // NOLINT
                          column_group_writers_.size()));
        }

        ARROW_RETURN_NOT_OK(column_group_writers_[i]->Write(group_batch));
        current_memory_usage_ += group_memory;
        group_memory_usage_[i] += group_memory;
      }
    }

    return arrow::Status::OK();
  }

  /**
   * @brief Flush a group and retain accounting for input buffers still cached.
   */
  arrow::Status flush_group(size_t group_id) {
    auto& writer = column_group_writers_[group_id];
    ARROW_RETURN_NOT_OK(writer->Flush());
    current_memory_usage_ -= group_memory_usage_[group_id];
    group_memory_usage_[group_id] = writer->GetRetainedBufferSize();
    current_memory_usage_ += group_memory_usage_[group_id];
    return arrow::Status::OK();
  }
};

// ==================== Factory Function Implementation ====================

std::unique_ptr<Writer> Writer::create(std::string base_path,
                                       std::shared_ptr<arrow::Schema> schema,
                                       std::unique_ptr<ColumnGroupPolicy> column_group_policy,
                                       std::shared_ptr<const Properties> properties) {
  assert(properties);
  return std::make_unique<WriterImpl>(std::move(base_path), std::move(schema), std::move(column_group_policy),
                                      std::move(properties));
}

}  // namespace milvus_storage::api
