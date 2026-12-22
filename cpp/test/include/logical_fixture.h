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

#include "logical/internal.h"
#include "logical_schema_fixture.h"

#include <arrow/api.h>
#include <gtest/gtest.h>

namespace milvus_storage::api {
namespace {

using namespace arrow;
using A = std::shared_ptr<Array>;
using MD = std::unordered_map<std::string, std::string>;

auto standalone(const pb::FieldSchema& field) {
  pb::CollectionSchema schema;
  *schema.add_fields() = field;
  return schema;
}

Result<logical::BatchStream> scan(const pb::CollectionSchema& collection,
                                  std::vector<std::string> names,
                                  ArrayVector arrays) {
  FieldVector fields;
  for (size_t i = 0; i < names.size(); i++) fields.push_back(field(names[i], arrays[i]->type()));
  auto batch = RecordBatch::Make(schema(fields), arrays[0]->length(), arrays);
  int64_t id = collection.struct_array_fields_size() ? collection.struct_array_fields(0).fieldid()
                                                     : collection.fields(0).fieldid();
  ARROW_ASSIGN_OR_RAISE(auto plan, logical::Compile(collection.SerializeAsString(), {id}));
  ARROW_ASSIGN_OR_RAISE(auto physical, RecordBatchReader::Make({batch}));
  return logical::LogicalReader::Make(std::move(physical), std::move(plan));
}

A lists(A values, std::vector<int32_t> offsets, std::vector<bool> valid = {}, bool nullable = true) {
  Int32Builder b;
  EXPECT_TRUE(b.AppendValues(offsets).ok());
  BooleanBuilder m;
  if (valid.empty())
    valid.resize(offsets.size() - 1, true);
  if (!valid.empty())
    EXPECT_TRUE(m.AppendValues(valid).ok());
  return std::make_shared<ListArray>(list(field("item", values->type(), nullable)), valid.size(),
                                     b.Finish().ValueOrDie()->data()->buffers[1], values,
                                     m.Finish().ValueOrDie()->data()->buffers[1]);
}

A ints(std::vector<int64_t> values, std::vector<uint8_t> validity = {}) {
  Int64Builder b;
  if (!values.empty())
    EXPECT_TRUE(b.AppendValues(values.data(), values.size(), validity.empty() ? nullptr : validity.data()).ok());
  return b.Finish().ValueOrDie();
}

A binary(std::vector<std::string> cells, std::vector<uint8_t> valid = {}) {
  BinaryBuilder builder;
  for (size_t i = 0; i < cells.size(); i++) {
    EXPECT_TRUE((valid.empty() || valid[i] ? builder.Append(cells[i]) : builder.AppendNull()).ok());
  }
  return builder.Finish().ValueOrDie();
}

auto scalar(pb::DataType type) { return standalone(arrayField(103, "scores", type)); }
const std::string scores = "\x12\x04\x0a\x02\x01\x02";
}  // namespace
}  // namespace milvus_storage::api
