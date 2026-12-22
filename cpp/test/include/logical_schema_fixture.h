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

#include "storage_schema.pb.h"

namespace milvus_storage::api {
namespace {

namespace pb = wire::schema;

template <typename T>
void param(T* target, std::string key, std::string value) {
  auto* p = target->add_type_params();
  p->set_key(std::move(key));
  p->set_value(std::move(value));
}

inline pb::FieldSchema arrayField(
    int64_t id, std::string name, pb::DataType type, bool nullable = false, int capacity = 8) {
  pb::FieldSchema f;
  f.set_fieldid(id);
  f.set_name(std::move(name));
  f.set_data_type(pb::Array);
  f.set_element_type(type);
  f.set_nullable(true);
  f.set_element_nullable(nullable);
  param(&f, "max_capacity", std::to_string(capacity));
  if (type == pb::VarChar)
    param(&f, "max_length", "2");
  return f;
}

inline pb::FieldSchema vectorField(pb::DataType kind, std::string dim, bool required = false) {
  auto f = arrayField(105, "embedding", kind, !required);
  f.set_data_type(pb::ArrayOfVector);
  param(&f, "dim", std::move(dim));
  return f;
}

inline pb::FieldSchema nested(int capacity = 4, int id = 104) {
  auto f = arrayField(id, "items[tags]", pb::Array, true);
  f.clear_type_params();
  auto* root = f.mutable_type_schema();
  root->set_nullable(true);
  param(root, "max_capacity", "8");
  auto* inner = root->mutable_array_element();
  inner->set_nullable(true);
  param(inner, "max_capacity", std::to_string(capacity));
  auto* leaf = inner->mutable_array_element();
  leaf->set_leaf_type(pb::Int64);
  leaf->set_nullable(true);
  return f;
}

inline pb::CollectionSchema parent(std::initializer_list<pb::FieldSchema> fields) {
  pb::CollectionSchema schema;
  auto* p = schema.add_struct_array_fields();
  p->set_name("items");
  p->set_fieldid(102);
  p->set_nullable(true);
  for (const auto& f : fields) *p->add_fields() = f;
  return schema;
}

inline void addId(pb::CollectionSchema& schema) {
  auto* f = schema.add_fields();
  f->set_name("id");
  f->set_fieldid(100);
  f->set_data_type(pb::Int64);
  f->set_nullable(true);
}

}  // namespace
}  // namespace milvus_storage::api
