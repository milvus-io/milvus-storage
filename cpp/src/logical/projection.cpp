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

#include <charconv>
#include <unordered_map>
#include <unordered_set>

namespace milvus_storage::api::logical {
namespace {

namespace pb = wire::schema;
using DataType = std::shared_ptr<arrow::DataType>;

arrow::Result<DataType> ScalarType(pb::DataType type) {
  switch (type) {
    case pb::Bool:
      return arrow::boolean();
    case pb::Int8:
      return arrow::int8();
    case pb::Int16:
      return arrow::int16();
    case pb::Int32:
      return arrow::int32();
    case pb::Int64:
      return arrow::int64();
    case pb::Float:
      return arrow::float32();
    case pb::Double:
      return arrow::float64();
    case pb::String:
    case pb::VarChar:
      return arrow::utf8();
    default:
      return Status::Invalid("unsupported scalar type ", static_cast<int>(type));
  }
}

arrow::Result<DataType> VectorType(const pb::FieldSchema& f, bool member) {
  int64_t width = 0;
  for (const auto& param : f.type_params()) {
    if (param.key() != "dim")
      continue;
    // Milvus accepts a leading plus sign, which from_chars does not consume.
    std::string_view value = param.value();
    if (value.starts_with('+'))
      value.remove_prefix(1);
    int32_t dim;
    const auto end = value.data() + value.size();
    auto [ptr, ec] = std::from_chars(value.data(), end, dim);
    if (width || ec != std::errc{} || ptr != end || dim <= 0)
      return Status::Invalid("invalid or duplicate vector dimension");
    width = dim;
  }
  if (!width)
    return Status::Invalid("missing vector dimension");
  switch (member ? f.element_type() : f.data_type()) {
    case pb::FloatVector:
      width *= 4;
      break;
    case pb::Float16Vector:
    case pb::BFloat16Vector:
      width *= 2;
      break;
    case pb::BinaryVector:
      width = (width + 7) / 8;
      break;
    case pb::Int8Vector:
      break;
    default:
      return Status::Invalid("unsupported vector kind");
  }
  if (width > INT32_MAX)
    return Status::Invalid("vector width overflow");
  return (member ? f.element_nullable() : f.nullable()) ? arrow::binary()
                                                        : arrow::fixed_size_binary(static_cast<int>(width));
}

arrow::Result<DataType> ArrayValue(const pb::FieldSchema& f, Source& s) {
  if (f.element_type() == pb::Array) {
    const auto& root = f.type_schema();
    const auto& inner = root.array_element();
    const auto& leaf = inner.array_element();
    if (!leaf.has_leaf_type() || root.nullable() != f.nullable() || inner.nullable() != f.element_nullable())
      return Status::Invalid("expected matching Array<Array<T>> type_schema");
    ARROW_ASSIGN_OR_RAISE(auto type, ScalarType(leaf.leaf_type()));
    s.encoding = Encoding::NativeList;
    return arrow::list(arrow::field("item", type, leaf.nullable()));
  }
  if (f.has_type_schema())
    return Status::Invalid("unexpected type_schema");
  ARROW_ASSIGN_OR_RAISE(auto type, ScalarType(f.element_type()));
  s.encoding = f.element_nullable() ? Encoding::NativeList : Encoding::ScalarField;
  return type;
}

arrow::Result<DataType> PassType(const pb::FieldSchema& f) {
  switch (f.data_type()) {
    case pb::Timestamptz:
      return arrow::int64();
    case pb::Text:
      return arrow::utf8();
    case pb::JSON:
    case pb::Geometry:
    case pb::SparseFloatVector:
      return arrow::binary();
    case pb::FloatVector:
    case pb::Float16Vector:
    case pb::BFloat16Vector:
    case pb::Int8Vector:
    case pb::BinaryVector:
      return VectorType(f, false);
    default:
      return ScalarType(f.data_type());
  }
}

Status AddSource(const pb::FieldSchema& f, Column& c, const std::string& member_name = {}) {
  const bool member = !member_name.empty();
  Source s;
  s.id = std::to_string(f.fieldid());
  DataType type;
  if (f.data_type() == pb::Array) {
    ARROW_ASSIGN_OR_RAISE(type, ArrayValue(f, s));
  } else if (f.data_type() == pb::ArrayOfVector) {
    if (!member || f.has_type_schema())
      return Status::Invalid("invalid ArrayOfVector");
    s.encoding = Encoding::NativeList;
    ARROW_ASSIGN_OR_RAISE(type, VectorType(f, true));
  } else {
    if (member || f.has_type_schema() || f.element_nullable())
      return Status::Invalid("invalid field shape");
    s.encoding = Encoding::Pass;
    ARROW_ASSIGN_OR_RAISE(type, PassType(f));
  }
  if (member) {
    s.value = arrow::field(member_name, type, f.element_nullable());
  } else if (s.encoding == Encoding::Pass) {
    c.field = s.value = arrow::field(s.id, type, f.nullable());
  } else {
    s.value = arrow::field("item", type, f.element_nullable());
    c.field = arrow::field(s.id, arrow::list(s.value), f.nullable());
  }
  c.sources.push_back(std::move(s));
  return Status::OK();
}

Status StructColumn(const pb::StructArrayFieldSchema& parent, Column& c) {
  if (parent.fields().empty())
    return Status::Invalid("empty struct array");
  arrow::FieldVector members;
  std::unordered_set<std::string> names;
  auto prefix = parent.name() + "[";
  for (const auto& f : parent.fields()) {
    auto name = f.name();
    if (name.starts_with(prefix) && name.ends_with(']'))
      name = name.substr(prefix.size(), name.size() - prefix.size() - 1);
    if (name.empty() || name.find_first_of("[]") != std::string::npos || !names.insert(name).second ||
        f.nullable() != parent.nullable())
      return Status::Invalid("invalid struct member ", f.fieldid());
    auto status = AddSource(f, c, name);
    if (!status.ok())
      return status.WithMessage("child ", f.fieldid(), " ", status.message());
    members.push_back(c.sources.back().value);
  }
  c.field = arrow::field(std::to_string(parent.fieldid()),
                         arrow::list(arrow::field("item", arrow::struct_(members), false)), parent.nullable());
  return Status::OK();
}

bool MatchesPhysicalType(const arrow::Field& expected, const arrow::Field& input) {
  if (input.nullable() != expected.nullable() && expected.name() != "0" && expected.name() != "1")
    return false;
  if (input.type()->Equals(expected.type()))
    return true;
  // Go ListOf marks required vector items nullable. Trust the collection schema for item nullability.
  return expected.type()->id() == Type::LIST && input.type()->id() == Type::LIST &&
         expected.type()->field(0)->type()->id() == Type::FIXED_SIZE_BINARY &&
         input.type()->field(0)->type()->Equals(expected.type()->field(0)->type());
}

}  // namespace

arrow::Result<Plan> Compile(std::string_view collection_schema, const std::vector<int64_t>& field_ids) {
  if (field_ids.empty())
    return Status::Invalid("empty projection");
  pb::CollectionSchema schema;
  if (collection_schema.empty() || collection_schema.size() > INT_MAX ||
      !schema.ParseFromArray(collection_schema.data(), static_cast<int>(collection_schema.size())) ||
      (schema.fields().empty() && schema.struct_array_fields().empty()))
    return Status::Invalid("invalid CollectionSchema");

  std::unordered_set<int64_t> ids;
  std::unordered_map<int64_t, const pb::FieldSchema*> fields;
  std::unordered_map<int64_t, const pb::StructArrayFieldSchema*> parents;
  for (const auto& f : schema.fields()) {
    if (f.fieldid() < 0 || !ids.insert(f.fieldid()).second || (f.fieldid() <= 1 && f.data_type() != pb::Int64))
      return Status::Invalid("invalid or duplicate field ID ", f.fieldid());
    fields.emplace(f.fieldid(), &f);
  }
  for (const auto& p : schema.struct_array_fields()) {
    if (p.fieldid() <= 1 || !ids.insert(p.fieldid()).second || p.name().empty())
      return Status::Invalid("invalid or duplicate struct ID ", p.fieldid());
    parents.emplace(p.fieldid(), &p);
    for (const auto& f : p.fields())
      if (f.fieldid() <= 1 || !ids.insert(f.fieldid()).second)
        return Status::Invalid("invalid or duplicate member ID ", f.fieldid());
  }

  Plan plan;
  arrow::FieldVector output, physical;
  std::unordered_set<int64_t> requested;
  for (auto id : field_ids) {
    if (id < 0 || !requested.insert(id).second)
      return Status::Invalid("invalid or duplicate projection ID ", id);
    Column c;
    Status status;
    if (auto it = parents.find(id); it != parents.end()) {
      status = StructColumn(*it->second, c);
    } else if (auto field = fields.find(id); field != fields.end()) {
      status = AddSource(*field->second, c);
      if (field->second->data_type() == pb::Text)
        plan.text_ids.push_back(id);
    } else if (id == 0 || id == 1) {
      pb::FieldSchema system;
      system.set_fieldid(id);
      system.set_data_type(pb::Int64);
      status = AddSource(system, c);
    } else {
      return Status::Invalid("unknown top-level field ID ", id);
    }
    if (!status.ok())
      return status.WithMessage("parent ", id, " ", status.message());
    for (const auto& s : c.sources) {
      auto type = s.value->type();
      if (s.encoding == Encoding::ScalarField)
        type = arrow::binary();
      else if (s.encoding == Encoding::NativeList)
        type = arrow::list(arrow::field("item", type, s.value->nullable() || type->id() == Type::FIXED_SIZE_BINARY));
      physical.push_back(arrow::field(s.id, type, c.field->nullable()));
    }
    output.push_back(c.field);
    plan.columns.push_back(std::move(c));
  }
  plan.physical = arrow::schema(std::move(physical));
  plan.output = arrow::schema(std::move(output));
  return plan;
}

Status Plan::Bind(const arrow::Schema& input) {
  if (input.num_fields() != physical->num_fields())
    return Status::Invalid("unexpected physical projection");
  int projected = 0;
  for (auto& c : columns)
    for (auto& s : c.sources) {
      s.index = input.GetFieldIndex(s.id);
      if (s.index < 0)
        return Status::Invalid("missing or ambiguous ", s.id);
      if (!MatchesPhysicalType(*physical->field(projected++), *input.field(s.index)))
        return Status::Invalid("physical type mismatch parent ", c.field->name(), " child ", s.id);
    }
  return Status::OK();
}

}  // namespace milvus_storage::api::logical
