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

#include <tuple>
#include <random>
#include <future>

#include <arrow/c/bridge.h>

#include "include/logical_fixture.h"

namespace milvus_storage::api {
namespace {

TEST(LogicalReader, FirstUnicodeCell) {
  // Run separately in a fresh process so no Arrow string array has been validated.
  using namespace std::string_literals;
  const auto text = "é\0"s;
  pb::ScalarField cell;
  cell.mutable_string_data()->add_data(text);
  auto stream = scan(scalar(pb::VarChar), {"103"}, {binary({cell.SerializeAsString()})}).ValueOrDie();
  auto result = stream->Next();
  ASSERT_TRUE(result.ok()) << result.status();
  ASSERT_NE(*result, nullptr);
  const auto& list = static_cast<const ListArray&>(*(*result)->column(0));
  ASSERT_EQ(list.values()->length(), 1);
  EXPECT_EQ(static_cast<const StringArray&>(*list.values()).GetView(0), text);
}

TEST(LogicalReader, EmptyStructWithoutOffsets) {
  auto desc = parent({arrayField(103, "score", pb::Int64, true)});
  auto values = ints({});
  auto empty = std::make_shared<ListArray>(list(int64()), 0, nullptr, values);
  ASSERT_TRUE(empty->ValidateFull().ok());
  auto input = schema({field("103", empty->type())});
  auto batches = RecordBatchReader::Make(
                     {RecordBatch::Make(input, 0, {empty}), RecordBatch::Make(input, 1, {lists(ints({7}), {0, 1})})})
                     .ValueOrDie();
  auto plan = logical::Compile(desc.SerializeAsString(), {102}).ValueOrDie();
  auto reader = logical::LogicalReader::Make(batches, std::move(plan)).ValueOrDie();
  auto first = reader->Next().ValueOrDie();
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->num_rows(), 0);
  EXPECT_TRUE(first->ValidateFull().ok());
  auto second = reader->Next().ValueOrDie();
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->num_rows(), 1);
  EXPECT_TRUE(second->ValidateFull().ok());
  EXPECT_EQ(reader->Next().ValueOrDie(), nullptr);
}

TEST(LogicalReader, NestedMetadataAtArrowBoundary) {
  auto inner = lists(ints({7}), {0, 1});
  auto data = inner->data()->Copy();
  data->type = list(field("element", int64(), true, key_value_metadata({"writer"}, {"test"})));
  auto input = lists(MakeArray(data), {0, 1});
  ASSERT_TRUE(input->type()->field(0)->type()->field(0)->HasMetadata());
  for (bool member : {false, true}) {
    auto desc = member ? parent({nested()}) : standalone(nested());
    auto reader = scan(desc, {"104"}, {input}).ValueOrDie();
    auto batch = reader->Next().ValueOrDie();
    ArrowArray array{};
    ArrowSchema exported{};
    ASSERT_TRUE(ExportRecordBatch(*batch, &array, &exported).ok());
    auto imported = ImportRecordBatch(&array, &exported).ValueOrDie();
    ASSERT_TRUE(imported->ValidateFull().ok());
    EXPECT_TRUE(imported->schema()->Equals(*reader->schema(), true));
    auto values = static_cast<const ListArray&>(*imported->column(0)).values();
    if (member)
      values = static_cast<const StructArray&>(*values).field(0);
    EXPECT_FALSE(values->type()->field(0)->HasMetadata());
    EXPECT_TRUE(values->Equals(inner));
  }
}

TEST(LogicalReader, SparsePassthroughWithStruct) {
  auto desc = parent({arrayField(103, "score", pb::Int32)});
  auto* sparse = desc.add_fields();
  sparse->set_fieldid(110);
  sparse->set_name("sparse");
  sparse->set_data_type(pb::SparseFloatVector);
  sparse->set_nullable(true);
  auto plan = logical::Compile(desc.SerializeAsString(), {110, 102}).ValueOrDie();
  auto bytes = binary({std::string(8, '\0')});
  auto input = RecordBatch::Make(plan.physical, 1, {bytes, binary({scores})});
  auto reader =
      logical::LogicalReader::Make(RecordBatchReader::Make({input}).ValueOrDie(), std::move(plan)).ValueOrDie();
  auto batch = reader->Next().ValueOrDie();
  EXPECT_EQ(batch->column(0), bytes);
  EXPECT_TRUE(batch->ValidateFull().ok());
}

TEST(LogicalReader, PhysicalTypeErrorIdentifiesChild) {
  auto desc = parent({arrayField(103, "score", pb::Int32)});
  auto plan = logical::Compile(desc.SerializeAsString(), {102}).ValueOrDie();
  auto status = plan.Bind(*schema({field("103", int64())}));
  ASSERT_TRUE(status.IsInvalid());
  EXPECT_NE(status.message().find("parent 102 child 103"), std::string::npos);
}

TEST(LogicalReader, Projection) {
  auto collection =
      parent({arrayField(103, "items[score]", pb::Int32), nested(), vectorField(pb::Float16Vector, "768", true)});
  addId(collection);
  auto physical = schema({field("0", int64(), false), field("1", int64(), false), field("100", int64()),
                          field("103", arrow::binary()), field("104", list(list(int64()))),
                          field("105", list(fixed_size_binary(1536)))});
  auto plan = logical::Compile(collection.SerializeAsString(), {102, 1, 100, 0}).ValueOrDie();
  auto projected = schema({physical->field(3), physical->field(4), physical->field(5), physical->field(1),
                           physical->field(2), physical->field(0)});
  EXPECT_TRUE(plan.physical->Equals(*projected));
  auto input = RecordBatchReader::Make({}, physical).ValueOrDie();
  auto reader = logical::LogicalReader::Make(std::move(input), std::move(plan)).ValueOrDie();
  auto out = reader->schema();
  EXPECT_EQ(out->field_names(), (std::vector<std::string>{"102", "1", "100", "0"}));
  auto items = struct_({field("score", int32(), false), field("tags", list(int64())),
                        field("embedding", fixed_size_binary(1536), false)});
  auto expected = schema({field("102", list(field("item", items, false))), field("1", int64(), false),
                          field("100", int64()), field("0", int64(), false)});
  EXPECT_TRUE(out->Equals(*expected, /*check_metadata=*/true));
  EXPECT_EQ(reader->Next().ValueOrDie(), nullptr);
}

TEST(LogicalReader, InvalidBindings) {
  auto a = arrayField(103, "a", pb::Int32);
  auto bytes = parent({a}).SerializeAsString();
  for (auto ids : std::vector<std::vector<int64_t>>{{}, {102, 102}, {103}, {999}, {-1}})
    EXPECT_FALSE(logical::Compile(bytes, ids).ok());
  EXPECT_FALSE(logical::Compile("bad", {102}).ok());
  auto bad = [&](const pb::CollectionSchema& c) { EXPECT_FALSE(logical::Compile(c.SerializeAsString(), {102}).ok()); };
  bad(parent({a, a}));
  bad(parent({a, arrayField(104, "items[a]", pb::Int64)}));
  bad(parent({vectorField(pb::SparseFloatVector, "1")}));
  auto wrong = a;
  wrong.set_nullable(false);
  bad(parent({wrong}));
  auto malformed = nested();
  malformed.mutable_type_schema()->mutable_array_element()->set_nullable(false);
  bad(parent({malformed}));
  auto collision = parent({a});
  *collision.add_fields() = a;
  bad(collision);
  auto huge = parent({vectorField(pb::FloatVector, "2147483647")});
  EXPECT_FALSE(logical::Compile(huge.SerializeAsString(), {102}).ok());
  auto mismatch = schema({field("103", arrow::binary(), true, key_value_metadata({"PARQUET:field_id"}, {"104"}))});
  auto plan = logical::Compile(bytes, {102}).ValueOrDie();
  EXPECT_TRUE(plan.Bind(*mismatch).ok());
}

TEST(LogicalReader, NestedStringsIgnoreWriterLimits) {
  auto tags = nested();
  auto* leaf = tags.mutable_type_schema()->mutable_array_element()->mutable_array_element();
  leaf->set_leaf_type(pb::VarChar);
  param(leaf, "max_length", "3");
  auto c = parent({tags});
  param(c.mutable_struct_array_fields(0), "max_capacity", "8");
  auto read = [&](std::string value) {
    StringBuilder strings;
    EXPECT_TRUE(strings.Append(value).ok());
    return scan(c, {"104"}, {lists(lists(strings.Finish().ValueOrDie(), {0, 1}), {0, 1})}).ValueOrDie()->Next();
  };
  EXPECT_TRUE(read("abc").ok());
  EXPECT_TRUE(read("abcd").ok());
}

TEST(LogicalReader, TopLevelVectorPassthrough) {
  pb::CollectionSchema c;
  auto* f = c.add_fields();
  f->set_fieldid(110);
  f->set_name("v");
  f->set_data_type(pb::FloatVector);
  f->set_nullable(true);
  param(f, "dim", "2");
  auto data = binary({"abcdefgh"});
  auto batch = scan(c, {"110"}, {data}).ValueOrDie()->Next().ValueOrDie();
  EXPECT_EQ(batch->column(0), data);
  auto opaque = binary({"short"});
  EXPECT_EQ(scan(c, {"110"}, {opaque}).ValueOrDie()->Next().ValueOrDie()->column(0), opaque);
  EXPECT_FALSE(batch->schema()->field(0)->HasMetadata());
}

TEST(LogicalReader, Narrowing) {
  auto values = [](pb::DataType type, std::string bytes) {
    return scan(scalar(type), {"103"}, {binary({bytes})}).ValueOrDie()->Next();
  };
  auto a = values(pb::Int8, "\x12\x0d\x0a\x0b\x80\xff\xff\xff\xff\xff\xff\xff\xff\x01\x7f").ValueOrDie();
  auto b = values(pb::Int16, "\x12\x0f\x0a\x0d\x80\x80\xfe\xff\xff\xff\xff\xff\xff\x01\xff\xff\x01").ValueOrDie();
  auto& small = static_cast<Int8Array&>(*static_cast<ListArray&>(*a->column(0)).values());
  auto& medium = static_cast<Int16Array&>(*static_cast<ListArray&>(*b->column(0)).values());
  ASSERT_EQ(small.length(), 2);
  ASSERT_EQ(medium.length(), 2);
  EXPECT_EQ(small.Value(0), INT8_MIN);
  EXPECT_EQ(small.Value(1), INT8_MAX);
  EXPECT_EQ(medium.Value(0), INT16_MIN);
  EXPECT_EQ(medium.Value(1), INT16_MAX);
  EXPECT_FALSE(values(pb::Int16, "\x12\x05\x0a\x03\x80\x80\x02").ok());
  EXPECT_FALSE(values(pb::Int8, "\x12\x0c\x0a\x0a\xff\xfe\xff\xff\xff\xff\xff\xff\xff\x01").ok());
}

TEST(LogicalReader, Native) {
  auto out = parent({arrayField(103, "score", pb::Int64, true), nested()});
  auto scores = lists(ints({8, 9, 1, 0}, {1, 1, 1, 0}), {0, 1, 2, 2, 4}, {true, false, true, true})->Slice(1);
  auto tags = lists(lists(ints({2, 0}, {1, 0}), {0, 2, 2}, {true, false}), {0, 0, 0, 2}, {false, true, true});
  auto reader = scan(out, {"104", "103"}, {tags, scores}).ValueOrDie();
  auto b = reader->Next().ValueOrDie();
  ASSERT_TRUE(b->ValidateFull().ok());
  auto& l = static_cast<const ListArray&>(*b->column(0));
  EXPECT_TRUE(l.IsNull(0));
  EXPECT_EQ(l.value_length(1), 0);
  auto& items = static_cast<const StructArray&>(*l.values());
  EXPECT_EQ(items.length(), 2);
  EXPECT_TRUE(items.IsValid(1));
  EXPECT_TRUE(items.field(0)->Equals(ints({1, 0}, {1, 0})));
  EXPECT_TRUE(items.field(1)->Equals(static_cast<ListArray&>(*tags).values()));
  EXPECT_FALSE(scan(out, {"104", "103"}, {tags, lists(ints({}), {0, 0, 0, 0})}).ValueOrDie()->Next().ok());
}

TEST(LogicalReader, ScalarWriterCells) {
  // Serialized using the complete pinned schema with Python protobuf.
  using namespace std::string_literals;
  for (auto& [type, cell] : std::vector<std::pair<pb::DataType, std::string>>{
           {pb::Bool, "\x0a\x04\x0a\x02\x01\x00"s},
           {pb::Int8, scores},
           {pb::Int16, scores},
           {pb::Int32, scores},
           {pb::Int64, "\x1a\x0d\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01\x2a"},
           {pb::Float, "\x22\x06\x0a\x04\x00\x00\xc0\x3f"s},
           {pb::Double, "\x2a\x0a\x0a\x08\x00\x00\x00\x00\x00\x00\xf8\x3f"s},
           {pb::VarChar, "\x32\x04\x0a\x02\xc3\xa9"}}) {
    auto b = scan(scalar(type), {"103"}, {binary({"x", cell, "", ""}, {1, 1, 1, 0})->Slice(1)})
                 .ValueOrDie()
                 ->Next()
                 .ValueOrDie();
    ASSERT_TRUE(b->ValidateFull().ok());
    auto& l = static_cast<ListArray&>(*b->column(0));
    std::vector<std::string> expected;
    switch (type) {
      case pb::Bool:
        expected = {"true", "false"};
        break;
      case pb::Int64:
        expected = {"-1", "42"};
        break;
      case pb::Float:
      case pb::Double:
        expected = {"1.5"};
        break;
      case pb::VarChar:
        expected = {"é"};
        break;
      default:
        expected = {"1", "2"};
        break;
    }
    ASSERT_EQ(l.value_length(0), expected.size());
    for (size_t i = 0; i < expected.size(); i++)
      EXPECT_EQ(l.values()->GetScalar(i).ValueOrDie()->ToString(), expected[i]);
    EXPECT_TRUE(l.IsValid(1));
    EXPECT_EQ(l.value_length(1), 0);
    EXPECT_TRUE(l.IsNull(2));
  }
}

TEST(LogicalReader, ScalarWireCompatibility) {
  using namespace std::string_literals;
  auto out = scalar(pb::Int32);
  // Milvus writers can encode an empty array as an empty IntArray arm.
  auto stream = scan(out, {"103"}, {binary({"\x12\x00"s, "", scores})}).ValueOrDie();
  auto batch = stream->Next().ValueOrDie();
  ASSERT_TRUE(batch->ValidateFull().ok());
  auto& lists = static_cast<const ListArray&>(*batch->column(0));
  EXPECT_EQ(lists.null_count(), 0);
  EXPECT_EQ(lists.value_length(0), 0);
  EXPECT_EQ(lists.value_length(1), 0);
  EXPECT_EQ(lists.value_length(2), 2);

  // Protobuf merges repeated messages and keeps the last distinct oneof arm.
  auto merged = scan(out, {"103"}, {binary({scores + scores, "\x0a\x00"s + scores})}).ValueOrDie();
  auto result = merged->Next().ValueOrDie();
  ASSERT_TRUE(result->ValidateFull().ok());
  auto& arrays = static_cast<const ListArray&>(*result->column(0));
  EXPECT_EQ(arrays.value_length(0), 4);
  EXPECT_EQ(arrays.value_length(1), 2);
  auto& values = static_cast<const Int32Array&>(*arrays.values());
  ASSERT_EQ(values.length(), 6);
  for (int i = 0; i < 6; ++i) EXPECT_EQ(values.Value(i), 1 + i % 2);

  // Unknown fields, an incompatible final arm and element validity still fail.
  for (const auto& cell :
       {"\x12\x02\x10\x01"s, scores + "\x0a\x00"s, scores + "\x8a\x01\x01\x01"s, scores + "\xf8\x07\x01"s}) {
    auto invalid = scan(out, {"103"}, {binary({cell})}).ValueOrDie();
    EXPECT_TRUE(invalid->Next().status().IsInvalid());
  }
}

TEST(LogicalReader, LargeScalarCell) {
  auto field = arrayField(103, "values", pb::VarChar);
  field.clear_type_params();
  pb::ScalarField cell;
  for (int i = 0; i < 257; ++i) cell.mutable_string_data()->add_data(std::string(65535, 'x'));
  auto bytes = cell.SerializeAsString();
  ASSERT_GT(bytes.size(), 16U << 20);
  auto batch = scan(standalone(field), {"103"}, {binary({bytes})}).ValueOrDie()->Next().ValueOrDie();
  ASSERT_TRUE(batch->ValidateFull().ok());
  auto& values = static_cast<const ListArray&>(*batch->column(0));
  EXPECT_EQ(values.value_length(0), 257);
  EXPECT_EQ(static_cast<const StringArray&>(*values.values()).value_length(256), 65535);
}

TEST(LogicalReader, MalformedScalar) {
  for (std::string cell :
       {"\x12", "\x12\x03\x0a\x02\x01", "\x12\x04\x0a\x02\x80\x01", "\x8a\x01\x01\x01", "\x0a\x02\x0a\x01"}) {
    auto result = scan(scalar(pb::Int8), {"103"}, {binary({"", cell})}).ValueOrDie()->Next();
    EXPECT_FALSE(result.ok());
    EXPECT_NE(result.status().ToString().find("103 row 1"), std::string::npos);
  }
}

TEST(LogicalReader, DecimalVectorDimensions) {
  for (auto dim : {"8", "0008", "+8", "+0008"}) {
    SCOPED_TRACE(dim);
    pb::FieldSchema field;
    field.set_fieldid(110);
    field.set_name("vector");
    field.set_data_type(pb::FloatVector);
    param(&field, "dim", dim);
    auto desc = parent({vectorField(pb::FloatVector, dim, true)});
    *desc.add_fields() = field;
    for (auto id : {110, 102}) {
      SCOPED_TRACE(id);
      auto plan = logical::Compile(desc.SerializeAsString(), {id});
      EXPECT_TRUE(plan.ok()) << plan.status();
      if (plan.ok()) {
        auto type = plan->physical->field(0)->type();
        if (id == 102)
          type = type->field(0)->type();
        EXPECT_TRUE(type->Equals(fixed_size_binary(32)));
      }
    }
  }
}

TEST(LogicalReader, VectorDimensions) {
  auto large = parent({vectorField(pb::FloatVector, "32769")});
  auto bytes = std::string(32769 * 4, 'x');
  EXPECT_TRUE(scan(large, {"105"}, {lists(binary({bytes}), {0, 1})}).ValueOrDie()->Next().ok());
  for (auto dim : {"", "+", "++8", "-1", "0", "+0", " 8", "8x", "+8x", "2147483648", "9223372036854775808"}) {
    EXPECT_FALSE(scan(parent({vectorField(pb::FloatVector, dim)}), {"105"}, {lists(binary({"abc"}), {0, 1})}).ok());
  }
  for (auto bytes : {"123", "12345"}) {
    auto payload = binary({bytes});
    auto result = scan(parent({vectorField(pb::FloatVector, "1")}), {"105"}, {lists(payload, {0, 1})})
                      .ValueOrDie()
                      ->Next()
                      .ValueOrDie();
    auto& items = static_cast<const StructArray&>(*static_cast<const ListArray&>(*result->column(0)).values());
    EXPECT_TRUE(items.field(0)->Equals(payload));
  }
}

TEST(LogicalReader, Stream) {
  auto out = scalar(pb::Int32);
  auto input = schema({field("103", arrow::binary())});
  auto b = RecordBatch::Make(input, 1, {binary({scores})});
  auto plan = logical::Compile(out.SerializeAsString(), {103}).ValueOrDie();
  auto physical = RecordBatchReader::Make({b->Slice(0, 0), b}).ValueOrDie();
  auto reader = logical::LogicalReader::Make(std::move(physical), std::move(plan)).ValueOrDie();
  EXPECT_TRUE(reader->schema()->field(0)->type()->Equals(list(field("item", int32(), false))));
  EXPECT_EQ(reader->Next().ValueOrDie()->num_rows(), 0);
  auto retained = reader->Next().ValueOrDie();
  EXPECT_EQ(reader->Next().ValueOrDie(), nullptr);
  EXPECT_TRUE(reader->Close().ok());
  reader.reset();
  EXPECT_TRUE(retained->ValidateFull().ok());
  auto& values = static_cast<Int32Array&>(*static_cast<ListArray&>(*retained->column(0)).values());
  ASSERT_EQ(values.length(), 2);
  EXPECT_EQ(values.Value(0), 1);
  EXPECT_EQ(values.Value(1), 2);
}

TEST(LogicalReader, MixedVectors) {
  using namespace std::string_literals;
  struct Example {
    pb::DataType kind;
    std::string dim, bytes;
  };
  for (auto& e : std::vector<Example>{{pb::FloatVector, "2", "\0\0\x80\x3f\0\0\0\xc0"s},
                                      {pb::Float16Vector, "2", "\0\x3c\0\xc0"s},
                                      {pb::BFloat16Vector, "2", "\x80\x3f\0\xc0"s},
                                      {pb::Int8Vector, "2", "\x80\x7f"},
                                      {pb::BinaryVector, "9", "\x55\xff"}}) {
    SCOPED_TRACE(e.kind);
    auto vec = vectorField(e.kind, e.dim);
    auto desc = parent({arrayField(103, "score", pb::Int32), nested(), vec});
    auto vectors =
        lists(binary({"bad", "bad", e.bytes, ""}, {1, 1, 1, 0}), {0, 1, 2, 2, 4}, {true, false, true, true})->Slice(1);
    auto tags = lists(lists(ints({7, 0}, {1, 0}), {0, 2, 2}, {true, false}), {0, 0, 0, 2}, {false, true, true});
    auto cells = binary({"bad", "", "", scores}, {1, 0, 1, 1})->Slice(1);
    auto lreader = scan(desc, {"105", "104", "103"}, {vectors, tags, cells}).ValueOrDie();
    auto batch = lreader->Next().ValueOrDie();
    ASSERT_TRUE(batch->ValidateFull().ok());
    EXPECT_TRUE(batch->schema()->Equals(*lreader->schema(), true));
    auto& l = static_cast<ListArray&>(*batch->column(0));
    EXPECT_TRUE(l.IsNull(0));
    EXPECT_TRUE(l.IsValid(1));
    EXPECT_EQ(l.value_length(1), 0);
    auto& items = static_cast<StructArray&>(*l.values());
    EXPECT_EQ(static_cast<Int32Array&>(*items.field(0)).Value(0), 1);
    EXPECT_TRUE(items.field(1)->Equals(static_cast<ListArray&>(*tags).values()));
    auto v = items.field(2);
    EXPECT_TRUE(v->IsNull(1));
    ASSERT_EQ(v->type_id(), Type::BINARY);
    EXPECT_EQ(static_cast<BinaryArray&>(*v).GetView(0), e.bytes);
    for (auto [malformed, row] :
         {std::pair{binary({"", "", ""}, {0, 1, 1}), 2}, std::pair{binary({"", "", scores}), 0}}) {
      auto stream = scan(desc, {"103", "104", "105"}, {malformed, tags, vectors}).ValueOrDie();
      std::shared_ptr<RecordBatch> partial = batch;
      auto status = stream->ReadNext(&partial);
      EXPECT_FALSE(status.ok());
      EXPECT_EQ(partial, nullptr);
      EXPECT_NE(status.message().find("parent 102 child 104 row " + std::to_string(row)), std::string::npos) << status;
      EXPECT_FALSE(stream->Next().ok());
    }
  }
}

TEST(LogicalReader, VectorBufferSharing) {
  auto desc = parent({vectorField(pb::Float16Vector, "2")});
  auto data = binary({"skip", "abcd", "", "efgh"}, {1, 1, 0, 1});
  auto vectors = lists(data, {0, 1, 3, 3, 4}, {true, true, false, true})->Slice(1);
  auto reader = scan(desc, {"105"}, {vectors}).ValueOrDie();
  auto batch = reader->Next().ValueOrDie();
  ASSERT_TRUE(reader->Close().ok());
  ASSERT_TRUE(batch->ValidateFull().ok());
  auto& items = static_cast<StructArray&>(*static_cast<ListArray&>(*batch->column(0)).values());
  auto child = items.field(0);
  EXPECT_TRUE(child->Equals(data->Slice(1)));
  EXPECT_EQ(child->data()->buffers, data->data()->buffers);
  EXPECT_EQ(child->offset(), 1);

  // Values hidden by a null parent must be skipped.
  auto hidden = lists(binary({"abcd", "hidden", "efgh"}), {0, 1, 2, 3}, {true, false, true});
  auto copied = scan(desc, {"105"}, {hidden}).ValueOrDie()->Next().ValueOrDie();
  ASSERT_TRUE(copied->ValidateFull().ok());
  auto& visible = static_cast<StructArray&>(*static_cast<ListArray&>(*copied->column(0)).values());
  EXPECT_TRUE(visible.field(0)->Equals(binary({"abcd", "efgh"})));
}

TEST(LogicalReader, CollectionSchemaDeterminesVectorType) {
  for (auto [kind, width] : std::vector<std::pair<pb::DataType, int>>{{pb::BinaryVector, 1},
                                                                      {pb::FloatVector, 8},
                                                                      {pb::Float16Vector, 4},
                                                                      {pb::BFloat16Vector, 4},
                                                                      {pb::Int8Vector, 2}}) {
    SCOPED_TRACE(kind);
    for (bool required : {false, true}) {
      auto out = parent({vectorField(kind, "2", required)});
      auto plan = logical::Compile(out.SerializeAsString(), {102}).ValueOrDie();
      auto child = required ? fixed_size_binary(width) : arrow::binary();
      EXPECT_TRUE(plan.physical->field(0)->type()->Equals(list(child)));
    }
  }
}

TEST(LogicalReader, RequiredVectorWithNullableArrowChild) {
  // arrow.ListOf in Milvus publishes nullable items for required fixed-size vectors.
  FixedSizeBinaryBuilder builder(fixed_size_binary(2));
  ASSERT_TRUE(builder.Append("ab").ok());
  ASSERT_TRUE(builder.AppendNull().ok());
  auto a = lists(builder.Finish().ValueOrDie(), {0, 1, 2});
  auto out = parent({vectorField(pb::Int8Vector, "2", true)});
  auto reader = scan(out, {"105"}, {a->Slice(0, 1)});
  ASSERT_TRUE(reader.ok()) << reader.status();
  auto result = (*reader)->Next().ValueOrDie();
  ASSERT_TRUE(result->ValidateFull().ok());
  auto& items = static_cast<StructArray&>(*static_cast<ListArray&>(*result->column(0)).values());
  EXPECT_FALSE(items.type()->field(0)->nullable());
  ASSERT_EQ(items.field(0)->type_id(), Type::FIXED_SIZE_BINARY);
  EXPECT_EQ(static_cast<FixedSizeBinaryArray&>(*items.field(0)).GetView(0), "ab");
  EXPECT_EQ(items.field(0)->data()->buffers, static_cast<ListArray&>(*a).values()->data()->buffers);
  EXPECT_FALSE(scan(out, {"105"}, {lists(binary({"ab"}), {0, 1})}).ok());
  EXPECT_FALSE(scan(parent({vectorField(pb::Int8Vector, "2")}), {"105"}, {a}).ok());
}

TEST(LogicalReader, RequiredHalf) {
  auto out = parent({vectorField(pb::Float16Vector, "6", true)});
  const uint8_t bytes[] = {1, 0, 0xff, 0x7b, 0, 0x80, 0, 0x7c, 0, 0xfc, 1, 0x7e};
  FixedSizeBinaryBuilder b(fixed_size_binary(12));
  ASSERT_TRUE(b.Append(bytes).ok());
  ASSERT_TRUE(b.AppendNull().ok());
  auto input = lists(b.Finish().ValueOrDie(), {0, 1, 2}, {}, false);
  auto a = scan(out, {"105"}, {input->Slice(0, 1)}).ValueOrDie()->Next().ValueOrDie();
  ASSERT_TRUE(a->ValidateFull().ok());
  auto& items = static_cast<StructArray&>(*static_cast<ListArray&>(*a->column(0)).values());
  ASSERT_EQ(items.field(0)->type_id(), Type::FIXED_SIZE_BINARY);
  EXPECT_TRUE(items.field(0)->Equals(static_cast<ListArray&>(*input).values()->Slice(0, 1)));
  EXPECT_FALSE(scan(parent({vectorField(pb::Float16Vector, "7", true)}), {"105"}, {input}).ok());
  auto hidden = lists(static_cast<ListArray&>(*input).values(), {0, 1, 2}, {true, false});
  auto compact = scan(out, {"105"}, {hidden}).ValueOrDie()->Next().ValueOrDie();
  ASSERT_TRUE(compact->ValidateFull().ok());
  EXPECT_EQ(compact->column(0)->null_bitmap(), hidden->null_bitmap());
  auto& result = static_cast<StructArray&>(*static_cast<ListArray&>(*compact->column(0)).values());
  EXPECT_TRUE(result.field(0)->Equals(items.field(0)));
}

TEST(LogicalReader, RandomSlices) {
  std::mt19937 rng(007);
  auto out = parent({arrayField(103, "score", pb::Int64, true), arrayField(104, "other", pb::Int64, true)});
  for (int test = 0; test < 300; test++) {
    int n = rng() % 33;
    std::vector<bool> valid;
    std::vector<int32_t> offsets{0};
    for (int i = 0; i < n; i++) {
      valid.push_back(rng() % 3 != 0);
      offsets.push_back(offsets.back() + (valid.back() ? rng() % 9 : 0));
    }
    ArrayVector columns, expected;
    for (int k = 0; k < 2; k++) {
      int skip = rng() % 13;
      std::vector<bool> mask(skip, true);
      std::vector<int32_t> physical(skip + 1, 0);
      std::vector<int64_t> data, ref;
      std::vector<uint8_t> bits, refbits;
      for (int i = 0; i < n; i++) {
        auto length = valid[i] ? offsets[i + 1] - offsets[i] : int(rng() % 5);
        mask.push_back(valid[i]);
        physical.push_back(physical.back() + length);
        for (int j = 0; j < length; j++) {
          data.push_back(rng());
          bits.push_back(rng() % 2);
          if (valid[i]) {
            ref.push_back(data.back());
            refbits.push_back(bits.back());
          }
        }
      }
      columns.push_back(lists(ints(data, bits), physical, mask)->Slice(skip));
      expected.push_back(ints(ref, refbits));
    }
    auto b = scan(out, {"104", "103"}, columns).ValueOrDie()->Next().ValueOrDie();
    ASSERT_TRUE(b->ValidateFull().ok());
    auto& l = static_cast<ListArray&>(*b->column(0));
    for (int i = 0; i < n; i++) {
      ASSERT_EQ(l.IsValid(i), valid[i]);
      ASSERT_EQ(l.value_offset(i), offsets[i]);
      ASSERT_EQ(l.value_length(i), offsets[i + 1] - offsets[i]);
    }
    auto& items = static_cast<StructArray&>(*l.values());
    ASSERT_EQ(items.null_count(), 0);
    for (int k = 0; k < 2; k++) ASSERT_TRUE(items.field(k)->Equals(expected[1 - k]));
  }
}

TEST(LogicalReader, StandaloneListSharing) {
  auto desc = standalone(arrayField(103, "a", pb::Int64, true));
  auto list = lists(ints({1, 2, 3, 4}), {0, 1, 3, 3, 4}, {true, true, false, true})->Slice(1);
  auto reader = scan(desc, {"103"}, {list}).ValueOrDie();
  auto batch = reader->Next().ValueOrDie();
  ASSERT_TRUE(reader->Close().ok());
  ASSERT_TRUE(batch->ValidateFull().ok());
  EXPECT_EQ(batch->column(0), list);

  // A physical item label and writer metadata must not leak into output.
  auto data = list->data()->Copy();
  data->type = arrow::list(field("element", int64(), true, key_value_metadata({"writer"}, {"test"})));
  auto physical = MakeArray(data);
  auto output = scan(desc, {"103"}, {physical}).ValueOrDie()->Next().ValueOrDie();
  ASSERT_TRUE(output->ValidateFull().ok());
  EXPECT_TRUE(output->column(0)->type()->Equals(list->type(), true));
  EXPECT_TRUE(output->column(0)->Equals(list));
  EXPECT_EQ(output->column(0)->data()->buffers, list->data()->buffers);
  EXPECT_EQ(output->column(0)->offset(), 1);
}

TEST(LogicalReader, StandaloneNestedList) {
  auto tags = nested();
  tags.mutable_type_schema()->mutable_array_element()->mutable_array_element()->set_nullable(false);
  auto desc = standalone(tags);
  auto values = lists(ints({0, 1, 2}, {0, 1, 1}), {0, 1, 3}, {}, false);
  auto read = [&](A a) { return scan(desc, {"104"}, {a}).ValueOrDie()->Next(); };
  auto visible = lists(values, {0, 1, 2});
  auto sliced = visible->Slice(1);
  EXPECT_EQ(read(sliced).ValueOrDie()->column(0), sliced);
  auto hidden = lists(values, {0, 0, 1, 2}, {true, false, true})->Slice(1);
  auto batch = read(hidden).ValueOrDie();
  ASSERT_TRUE(batch->ValidateFull().ok());
  const auto& output = static_cast<const ListArray&>(*batch->column(0));
  EXPECT_TRUE(output.IsNull(0));
  EXPECT_EQ(batch->column(0), hidden);
  EXPECT_EQ(output.value_length(0), 1);
  EXPECT_TRUE(output.value_slice(1)->Equals(values->Slice(1)));
}

TEST(LogicalReader, StandaloneAndOffsets) {
  auto desc = standalone(arrayField(103, "a", pb::Int64, true, 2));
  auto a = lists(ints({7, 8, 9}, {1, 0, 1}), {0, 2, 3}, {true, false});
  auto result = scan(desc, {"103"}, {a}).ValueOrDie()->Next().ValueOrDie();
  EXPECT_TRUE(result->ValidateFull().ok());
  EXPECT_EQ(result->column(0), a);
  EXPECT_TRUE(result->column(0)->IsNull(1));
  auto plan = logical::Compile(desc.SerializeAsString(), {103}).ValueOrDie();
  auto batch = RecordBatch::Make(schema({field("103", a->type())}), a->length(), {a});
  ASSERT_TRUE(plan.Bind(*batch->schema()).ok());
  EXPECT_FALSE(logical::Assemble(plan, *batch, INT64_MAX).ok());
  auto inner = lists(lists(ints({1, 2, 3}), {0, 3}), {0, 1});
  auto logical = parent({nested(2, 103)});
  EXPECT_TRUE(scan(logical, {"103"}, {inner}).ValueOrDie()->Next().ok());
}

TEST(LogicalReader, ConcurrentAndInvalidCells) {
  auto out = scalar(pb::Int8);
  std::vector<std::future<bool>> scans;
  for (int i = 0; i < 8; i++)
    scans.push_back(std::async(std::launch::async, [out] {
      for (int j = 0; j < 20; j++) {
        auto b = scan(out, {"103"}, {binary({scores})}).ValueOrDie()->Next();
        if (!b.ok() || !(*b)->ValidateFull().ok())
          return false;
      }
      return true;
    }));
  for (auto& result : scans) EXPECT_TRUE(result.get());
  EXPECT_FALSE(scan(scalar(pb::VarChar), {"103"}, {binary({"\x32\x04\x0a\x02\xc0\xff"})}).ValueOrDie()->Next().ok());
  auto merged = scores + scores + scores + scores + scores;
  auto batch = scan(out, {"103"}, {binary({merged})}).ValueOrDie()->Next().ValueOrDie();
  EXPECT_EQ(static_cast<const ListArray&>(*batch->column(0)).value_length(0), 10);
}

class TestStream final : public RecordBatchReader {
  public:
  std::shared_ptr<Schema> schema() const override { return physical; }

  std::shared_ptr<Schema> physical = arrow::schema({field("103", arrow::binary())});

  Status ReadNext(std::shared_ptr<RecordBatch>* batch) override {
    ++reads;
    if (cancel)
      return Status::Cancelled("test");
    *batch = RecordBatch::Make(physical, 1, {binary({"\xff"})});
    return Status::OK();
  }

  Status Close() override {
    ++closed;
    return Status::OK();
  }
  int reads = 0;

  bool cancel = false;
  int closed = 0;
};

TEST(LogicalReader, CloseOnInvalidSchema) {
  auto plan = logical::Compile(scalar(pb::Int32).SerializeAsString(), {103}).ValueOrDie();
  EXPECT_TRUE(logical::LogicalReader::Make(nullptr, plan).status().IsInvalid());
  auto stream = std::make_shared<TestStream>();
  for (auto physical : {std::shared_ptr<Schema>{}, schema({field("103", int64())})}) {
    stream->physical = physical;
    stream->closed = 0;
    auto result = logical::LogicalReader::Make(stream, plan);
    EXPECT_TRUE(result.status().IsInvalid());
    EXPECT_EQ(stream->closed, 1);
  }
}

TEST(LogicalReader, FailureAndClose) {
  auto plan = logical::Compile(scalar(pb::Int32).SerializeAsString(), {103}).ValueOrDie();
  auto stream = std::make_shared<TestStream>();
  for (int mode = 0; mode < 3; mode++) {
    stream->cancel = mode == 1;
    auto reader = logical::LogicalReader::Make(stream, plan).ValueOrDie();
    if (mode != 2) {
      const auto reads = stream->reads;
      auto status = reader->Next().status();
      EXPECT_TRUE(mode == 0 ? status.IsInvalid() : status.IsCancelled());
      auto output = RecordBatch::Make(stream->schema(), 1, {binary({scores})});
      EXPECT_EQ(reader->ReadNext(&output), status);
      EXPECT_EQ(output, nullptr);
      EXPECT_EQ(stream->reads, reads + 1);
    }
    EXPECT_TRUE(reader->Close().ok());
    EXPECT_TRUE(reader->Close().ok());
    EXPECT_EQ(stream->closed, mode + 1);
  }
  auto physical = RecordBatchReader::Make({}, stream->schema()).ValueOrDie();
  auto empty = logical::LogicalReader::Make(std::move(physical), std::move(plan)).ValueOrDie();
  EXPECT_TRUE(empty->schema()->field(0)->type()->Equals(list(field("item", int32(), false))));
  EXPECT_EQ(empty->Next().ValueOrDie(), nullptr);
  auto output = RecordBatch::Make(stream->schema(), 1, {binary({scores})});
  EXPECT_TRUE(empty->ReadNext(&output).ok());
  EXPECT_EQ(output, nullptr);
}

}  // namespace
}  // namespace milvus_storage::api
