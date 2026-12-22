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

#include "internal.h"
#include "storage_schema.pb.h"

#include <type_traits>

namespace milvus_storage::api::logical {
namespace {

using wire::schema::ScalarField;

template <typename Builder, typename Message>
Status AppendValues(const Message& values, arrow::ArrayBuilder* out) {
  if (!values.unknown_fields().empty())
    return Status::Invalid("unsupported array encoding");
  int n = values.data_size();
  if (out->length() > INT32_MAX - n)
    return Status::CapacityError("scalar list offset overflow");
  auto* builder = static_cast<Builder*>(out);
  ARROW_RETURN_NOT_OK(builder->Reserve(n));
  for (const auto& value : values.data()) {
    if constexpr (std::is_same_v<Builder, arrow::Int8Builder>) {
      if (value < INT8_MIN || value > INT8_MAX)
        return Status::Invalid("Int8 overflow");
    } else if constexpr (std::is_same_v<Builder, arrow::Int16Builder>) {
      if (value < INT16_MIN || value > INT16_MAX)
        return Status::Invalid("Int16 overflow");
    } else if constexpr (std::is_same_v<Builder, arrow::StringBuilder>) {
      // The generated proto3 parser already validates string UTF-8.
      auto size = static_cast<int64_t>(value.size());
      if (size > INT32_MAX - builder->value_data_length())
        return Status::CapacityError("VarChar offset overflow");
    }
    ARROW_RETURN_NOT_OK(builder->Append(value));
  }
  return Status::OK();
}

Status AppendCell(std::string_view cell, const Source& source, arrow::ArrayBuilder* out) {
  if (cell.empty())
    return Status::OK();
  if (cell.size() > static_cast<size_t>(INT_MAX))
    return Status::CapacityError("ScalarField exceeds protobuf size range");

  ScalarField field;
  if (!field.ParseFromArray(cell.data(), static_cast<int>(cell.size())) || !field.unknown_fields().empty() ||
      field.valid_data_size() != 0)
    return Status::Invalid("corrupt or unsupported ScalarField");

  switch (source.value->type()->id()) {
    case Type::BOOL:
      if (field.has_bool_data())
        return AppendValues<arrow::BooleanBuilder>(field.bool_data(), out);
      break;
    case Type::INT8:
      if (field.has_int_data())
        return AppendValues<arrow::Int8Builder>(field.int_data(), out);
      break;
    case Type::INT16:
      if (field.has_int_data())
        return AppendValues<arrow::Int16Builder>(field.int_data(), out);
      break;
    case Type::INT32:
      if (field.has_int_data())
        return AppendValues<arrow::Int32Builder>(field.int_data(), out);
      break;
    case Type::INT64:
      if (field.has_long_data())
        return AppendValues<arrow::Int64Builder>(field.long_data(), out);
      break;
    case Type::FLOAT:
      if (field.has_float_data())
        return AppendValues<arrow::FloatBuilder>(field.float_data(), out);
      break;
    case Type::DOUBLE:
      if (field.has_double_data())
        return AppendValues<arrow::DoubleBuilder>(field.double_data(), out);
      break;
    case Type::STRING:
      if (field.has_string_data())
        return AppendValues<arrow::StringBuilder>(field.string_data(), out);
      break;
    default:
      break;
  }
  return Status::Invalid("invalid ScalarField arm");
}

}  // namespace

arrow::Result<List> DecodeScalar(const Source& s, const arrow::BinaryArray& input, int64_t first_row) {
  ARROW_ASSIGN_OR_RAISE(auto builder, arrow::MakeBuilder(arrow::list(s.value)));
  auto& lists = static_cast<arrow::ListBuilder&>(*builder);
  for (int64_t i = 0; i < input.length(); i++) {
    ARROW_RETURN_NOT_OK(lists.Append(input.IsValid(i)));
    if (input.IsNull(i))
      continue;
    auto status = AppendCell(input.GetView(i), s, lists.value_builder());
    if (!status.ok())
      return status.WithMessage("child ", s.id, " row ", first_row + i, " ", status.message());
  }
  ARROW_ASSIGN_OR_RAISE(auto a, lists.Finish());
  return std::static_pointer_cast<arrow::ListArray>(a);
}

}  // namespace milvus_storage::api::logical
