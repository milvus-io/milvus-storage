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

#include "milvus-storage/logical_reader.h"

#include <arrow/api.h>

namespace milvus_storage::api::logical {

using Field = std::shared_ptr<arrow::Field>;
using Array = std::shared_ptr<arrow::Array>;
using arrow::Status;
using arrow::Type;

enum class Encoding { Pass, NativeList, ScalarField };

struct Source {
  Field value;
  std::string id;
  Encoding encoding;
  int index = -1;
};

struct Column {
  Field field;
  std::vector<Source> sources;

  bool IsStructArray() const {
    const auto& type = field->type();
    return type->id() == Type::LIST && type->field(0)->type()->id() == Type::STRUCT;
  }
};

struct Plan {
  std::shared_ptr<arrow::Schema> output;
  std::vector<Column> columns;
  std::vector<int64_t> text_ids;
  std::shared_ptr<arrow::Schema> physical;

  Status Bind(const arrow::Schema& input);
};

arrow::Result<Plan> Compile(std::string_view collection_schema, const std::vector<int64_t>& field_ids);

using List = std::shared_ptr<arrow::ListArray>;

arrow::Result<List> DecodeScalar(const Source&, const arrow::BinaryArray&, int64_t first_row);

arrow::Result<std::shared_ptr<arrow::RecordBatch>> Assemble(const Plan&, const arrow::RecordBatch&, int64_t first_row);

using BatchStream = std::shared_ptr<arrow::RecordBatchReader>;

class LogicalReader final : public arrow::RecordBatchReader {
  public:
  // Take ownership of an aligned, unfiltered stream. Close it on binding failure.
  static arrow::Result<BatchStream> Make(BatchStream reader, Plan plan);

  ~LogicalReader() override { (void)Close(); }

  std::shared_ptr<arrow::Schema> schema() const override { return plan_.output; }

  Status Close() override;

  Status ReadNext(std::shared_ptr<arrow::RecordBatch>* out) override;

  private:
  LogicalReader(BatchStream reader, Plan plan) : reader_(std::move(reader)), plan_(std::move(plan)) {}

  BatchStream reader_;
  const Plan plan_;
  int64_t row_ = 0;
  arrow::Status status_;
  bool eof_ = false;
};

}  // namespace milvus_storage::api::logical
