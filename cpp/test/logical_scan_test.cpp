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

#include "include/logical_fixture.h"
#include "milvus-storage/ffi_c.h"
#include "milvus-storage/format/format.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/logical_reader.h"
#include "milvus-storage/lob_column/lob_column_writer.h"
#include "milvus-storage/reader.h"

#include <arrow/c/bridge.h>
#include <arrow/io/file.h>
#include <arrow/util/io_util.h>
#include <filesystem>
#include <parquet/arrow/writer.h>

namespace milvus_storage::api {
namespace {

void CheckSplitGroups(const std::string& format, const std::string& sibling_format) {
  auto dir = arrow::internal::TemporaryDir::Make("logical-").ValueOrDie();
  auto props = std::make_shared<Properties>();
  ASSERT_FALSE(SetValue(*props, PROPERTY_FS_STORAGE_TYPE, "local"));
  ASSERT_FALSE(SetValue(*props, PROPERTY_FS_ROOT_PATH, dir->path().ToString().c_str()));
  auto groups = std::make_shared<ColumnGroups>();
  auto write = [&](std::string name, A array, int chunk, MD metadata = {}) {
    auto g = std::make_shared<ColumnGroup>();
    g->columns = {name};
    g->format = name == "105" || name == "107" ? sibling_format : format;
    auto file = name + "." + g->format;
    auto layout = schema({field(name, array->type(), true, key_value_metadata(metadata))});
    if (g->format == LOON_FORMAT_VORTEX) {
      auto fs = FilesystemCache::getInstance().get(props).ValueOrDie();
      auto writer = Format::get(g->format).ValueOrDie()->create_writer(fs, layout, file, "", props).ValueOrDie();
      auto batch = RecordBatch::Make(layout, array->length(), {array});
      for (int64_t i = 0; i < batch->num_rows(); i += chunk) {
        auto status = writer->Write(batch->Slice(i, chunk));
        ASSERT_TRUE(status.ok()) << status;
      }
      g->files.push_back(writer->Close().ValueOrDie());
    } else {
      auto sink = io::FileOutputStream::Open(dir->path().ToString() + file).ValueOrDie();
      auto table = Table::Make(layout, {array});
      auto options = ::parquet::ArrowWriterProperties::Builder().store_schema()->build();
      ASSERT_TRUE(::parquet::arrow::WriteTable(*table, default_memory_pool(), sink, chunk,
                                               ::parquet::default_writer_properties(), options)
                      .ok());
      ASSERT_TRUE(sink->Close().ok());
      g->files.push_back({file, 0, array->length(), {}});
    }
    groups->push_back(g);
  };
  auto pk = ints({40, 41, 42, 43, 44});
  auto ts = ints({12, 14, 16, 18, 20});
  auto tags = lists(lists(ints({3, 0, 7}, {1, 0, 1}), {0, 2, 2, 2, 3, 3, 3}, {true, false, true, true, true, false}),
                    {0, 2, 2, 2, 4, 6}, {true, false, true, true, true});
  auto cells = binary({scores, "", "", scores, scores}, {1, 0, 1, 1, 1});
  auto vectors = lists(binary({"ab", "", "cd", "ef", "gh", "ij"}, {1, 0, 1, 1, 1, 1}), {0, 2, 2, 2, 4, 6},
                       {true, false, true, true, true});
  StringBuilder labels;
  ASSERT_TRUE(labels.AppendValues({"a", "b", "c", "d", "a longer label"}).ok());
  auto strings = labels.Finish().ValueOrDie();
  write("107", strings, 2);
  write("104", tags, 2);
  write("100", pk, 3);
  write("105", vectors, 4, {{"elementType", "105"}, {"dim", "2"}});
  write("1", ts, 2);
  write("103", cells, 3);
  // A required member has nullable fixed-size Arrow items in Milvus.
  FixedSizeBinaryBuilder fixed(fixed_size_binary(4));
  const uint8_t pair[] = {0, 0x3c, 0, 0xc0};
  for (int i = 0; i < 6; ++i) ASSERT_TRUE(fixed.Append(pair).ok());
  write("106", lists(fixed.Finish().ValueOrDie(), {0, 2, 2, 2, 4, 6}, {true, false, true, true, true}), 2,
        {{"elementType", "102"}, {"dim", "2"}});
  auto collection = parent({arrayField(103, "score", pb::Int32), nested(), vectorField(pb::Int8Vector, "2")});
  addId(collection);
  auto* label = collection.add_fields();
  label->set_name("label");
  label->set_fieldid(107);
  label->set_data_type(pb::VarChar);
  label->set_nullable(true);
  auto* text = collection.add_fields();
  text->set_name("description");
  text->set_fieldid(108);
  text->set_data_type(pb::Text);
  text->set_nullable(true);
  auto fs = FilesystemCache::getInstance().get(props).ValueOrDie();
  lob_column::LobColumnConfig config;
  config.field_id = 108;
  config.lob_base_path = "partition/lobs/108";
  config.inline_threshold = 16;
  config.properties = props;
  auto writer = lob_column::CreateLobColumnWriter(fs, config).ValueOrDie();
  StringBuilder descriptions;
  ASSERT_TRUE(descriptions.Append("café").ok());
  ASSERT_TRUE(descriptions.AppendNull().ok());
  ASSERT_TRUE(descriptions.Append("").ok());
  ASSERT_TRUE(descriptions.Append(std::string(70000, 'x')).ok());
  ASSERT_TRUE(descriptions.Append("second external value").ok());
  auto expected = descriptions.Finish().ValueOrDie();
  auto refs = writer->WriteArrowArray(std::static_pointer_cast<BinaryArray>(expected)).ValueOrDie();
  auto files = writer->Close().ValueOrDie();
  ASSERT_EQ(files.size(), 1);
  write("108", refs, 2);

  auto serialized = collection.SerializeAsString();
  for (auto path : {"", "/", "///"}) {
    for (auto id : {107, 108}) {
      auto missing = OpenLogicalReader(groups, props, path, serialized, {id});
      ASSERT_TRUE(missing.status().IsInvalid());
      EXPECT_NE(missing.status().message().find("segment base path"), std::string::npos);
    }
  }
  const auto segment = format == LOON_FORMAT_PARQUET ? "partition/segment" : "partition/segment//";
  auto without_text = OpenLogicalReader(groups, props, segment, serialized, {107});
  ASSERT_TRUE(without_text.ok()) << without_text.status();
  EXPECT_TRUE((*without_text)->Next().ValueOrDie()->column(0)->type()->Equals(utf8()));
  auto names = std::make_shared<std::vector<std::string>>(
      std::initializer_list<std::string>{"100", "1", "103", "104", "105", "107", "108"});
  auto metrics = fs->GetMetrics(kOriginMetricsSource).ValueOrDie();
  auto before = metrics->GetReadCount();
  auto physical = Reader::create(groups, nullptr, names, props)->get_record_batch_reader();
  ASSERT_TRUE(physical.ok()) << physical.status();
  auto after = metrics->GetReadCount();
  auto stream = OpenLogicalReader(groups, props, segment, serialized, {100, 1, 102, 107, 108});
  ASSERT_TRUE(stream.ok()) << stream.status();
  // Compare metadata I/O before either stream consumes any rows.
  ASSERT_GT(after, before);
  EXPECT_EQ(metrics->GetReadCount() - after, after - before);
  ASSERT_EQ((*stream)->schema()->field_names(), (std::vector<std::string>{"100", "1", "102", "107", "108"}));
  EXPECT_FALSE((*stream)->schema()->field(4)->HasMetadata());
  int64_t pos = 0;
  for (;;) {
    auto flat = (*physical)->Next();
    ASSERT_TRUE(flat.ok()) << flat.status();
    auto result = (*stream)->Next();
    ASSERT_TRUE(result.ok()) << result.status();
    auto batch = *result;
    ASSERT_EQ(bool(batch), bool(*flat));
    if (!batch)
      break;
    ASSERT_TRUE(batch->ValidateFull().ok());
    auto members = batch->schema()->field(2)->type()->field(0)->type();
    EXPECT_FALSE(members->field(2)->HasMetadata());
    auto n = batch->num_rows();
    EXPECT_EQ((*flat)->num_rows(), n);
    for (int k = 0; k < 2; k++) EXPECT_TRUE(batch->column(k)->Equals((*flat)->column(k)));
    EXPECT_TRUE(batch->column(0)->Equals(pk->Slice(pos, n)));
    EXPECT_TRUE(batch->column(1)->Equals(ts->Slice(pos, n)));
    EXPECT_TRUE(batch->column(3)->Equals(strings->Slice(pos, n)));
    EXPECT_FALSE(batch->schema()->field(4)->HasMetadata());
    ASSERT_EQ(batch->column(4)->type_id(), Type::STRING);
    EXPECT_TRUE(batch->column(4)->Equals(expected->Slice(pos, n)));
    if (format == LOON_FORMAT_PARQUET)
      EXPECT_TRUE((*flat)->column(2)->Equals(cells->Slice(pos, n)));
    auto& outer = static_cast<ListArray&>(*batch->column(2));
    for (int64_t i = 0; i < n; i++) {
      auto row = pos + i;
      EXPECT_EQ(outer.IsNull(i), row == 1);
      EXPECT_EQ(outer.value_length(i), row == 1 || row == 2 ? 0 : 2);
      if (outer.value_length(i)) {
        auto items = std::static_pointer_cast<StructArray>(outer.value_slice(i));
        EXPECT_EQ(static_cast<Int32Array&>(*items->field(0)).Value(1), 2);
        EXPECT_TRUE(items->field(1)->Equals(static_cast<ListArray&>(*tags).value_slice(row)));
        EXPECT_TRUE(items->field(2)->Equals(static_cast<ListArray&>(*vectors).value_slice(row)));
      }
    }
    pos += n;
  }
  EXPECT_EQ(pos, 5);

  auto projection = [&](pb::DataType kind) {
    auto half = vectorField(kind, "2", true);
    half.set_fieldid(106);
    return parent({half}).SerializeAsString();
  };
  auto required = OpenLogicalReader(groups, props, segment, projection(pb::Float16Vector), {102});
  ASSERT_TRUE(required.ok()) << required.status();
  auto first = (*required)->Next().ValueOrDie();
  ASSERT_TRUE(first->ValidateFull().ok());
  auto& items = static_cast<StructArray&>(*static_cast<ListArray&>(*first->column(0)).values());
  ASSERT_EQ(items.field(0)->type_id(), Type::FIXED_SIZE_BINARY);
  EXPECT_EQ(static_cast<FixedSizeBinaryArray&>(*items.field(0)).GetView(0),
            std::string_view(reinterpret_cast<const char*>(pair), sizeof(pair)));
  // Equal-width encodings are interpreted by the connector using CollectionSchema.
  auto alternate = OpenLogicalReader(groups, props, segment, projection(pb::BFloat16Vector), {102});
  ASSERT_TRUE(alternate.ok()) << alternate.status();
  auto batch = (*alternate)->Next();
  ASSERT_TRUE(batch.ok()) << batch.status();
  ASSERT_NE(*batch, nullptr);
  EXPECT_TRUE((*batch)->Equals(*first));
}

TEST(LogicalReader, MissingOrAmbiguousSource) {
  auto groups = std::make_shared<ColumnGroups>();
  auto props = std::make_shared<Properties>();
  auto bytes = parent({arrayField(103, "score", pb::Int32)}).SerializeAsString();
  for (auto count : {0, 2}) {
    auto group = std::make_shared<ColumnGroup>();
    group->columns = {"103"};
    groups->assign(count, group);
    auto result = OpenLogicalReader(groups, props, "partition/segment", bytes, {102});
    ASSERT_TRUE(result.status().IsInvalid());
    EXPECT_NE(result.status().message().find("missing or ambiguous source 103"), std::string::npos);
  }
}

TEST(LogicalReader, NullColumnGroup) {
  auto groups = std::make_shared<ColumnGroups>();
  groups->push_back(nullptr);
  auto result = OpenLogicalReader(groups, std::make_shared<Properties>(), "partition/segment", "", {});
  ASSERT_FALSE(result.ok());
  EXPECT_NE(result.status().message().find("null column group"), std::string::npos);
}

void WriteIds(const std::filesystem::path& path, std::vector<int64_t> ids) {
  std::filesystem::create_directories(path.parent_path());
  auto sink = io::FileOutputStream::Open(path.string()).ValueOrDie();
  auto table = Table::Make(schema({field("100", int64())}), {ints(ids)});
  ASSERT_TRUE(::parquet::arrow::WriteTable(*table, default_memory_pool(), sink, table->num_rows()).ok());
  ASSERT_TRUE(sink->Close().ok());
}

TEST(LogicalReader, ExternalGroupFiles) {
  auto root = arrow::internal::TemporaryDir::Make("external-").ValueOrDie();
  auto local = arrow::internal::TemporaryDir::Make("local-").ValueOrDie();
  auto props = std::make_shared<Properties>();
  (*props)[PROPERTY_FS_STORAGE_TYPE] = std::string("local");
  (*props)[PROPERTY_FS_ROOT_PATH] = local->path().ToString();
  (*props)["extfs.source.storage_type"] = std::string("local");
  (*props)["extfs.source.root_path"] = root->path().ToString();
  (*props)["extfs.source.address"] = std::string("endpoint");
  (*props)["extfs.source.bucket_name"] = std::string("bucket");

  const std::string key = "p:bucket/seg/_data/ids#v1.parquet";
  // Reading from the default root or treating '#' as a fragment must not silently return another row.
  WriteIds(root->path().ToString() + key, {42});
  WriteIds(local->path().ToString() + key, {99});
  WriteIds(root->path().ToString() + "p:bucket/seg/_data/ids", {77});

  pb::CollectionSchema collection;
  addId(collection);
  auto group = std::make_shared<ColumnGroup>();
  group->columns = {"100"};
  group->format = LOON_FORMAT_PARQUET;
  auto groups = std::make_shared<ColumnGroups>(1, group);
  auto check = [&](const std::string& file) {
    SCOPED_TRACE(file);
    group->files = {{file, 0, 1, {}}};
    auto reader =
        OpenLogicalReader(groups, props, "s3://endpoint/bucket/p%3Abucket/seg/", collection.SerializeAsString(), {100});
    ASSERT_TRUE(reader.ok()) << reader.status();
    EXPECT_EQ(group->files[0].path, file);
    auto batch = (*reader)->Next().ValueOrDie();
    ASSERT_NE(batch, nullptr);
    EXPECT_TRUE(batch->column(0)->Equals(ints({42})));
  };
  check(key);
  check("s3://endpoint/bucket/p%3Abucket/seg/_data/ids%23v1.parquet");
}

TEST(LogicalReader, CStreamOutlivesInputs) {
  auto dir = arrow::internal::TemporaryDir::Make("logical-").ValueOrDie();
  ArrowArrayStream stream{};
  {
    auto root = dir->path().ToString();
    WriteIds(root + "ids.parquet", {40, 42});
    const char* keys[] = {PROPERTY_FS_STORAGE_TYPE, PROPERTY_FS_ROOT_PATH};
    const char* values[] = {"local", root.c_str()};
    LoonProperties props{};
    auto result = loon_properties_create(keys, values, 2, &props);
    ASSERT_TRUE(loon_ffi_is_success(&result)) << loon_ffi_get_errmsg(&result);
    const char* columns[] = {"100"};
    LoonColumnGroupFile file{"ids.parquet", 0, 2, nullptr, nullptr, 0};
    LoonColumnGroup group{columns, 1, LOON_FORMAT_PARQUET, &file, 1};
    LoonColumnGroups groups{&group, 1};
    pb::CollectionSchema collection;
    collection.set_name("a\0b", 3);
    addId(collection);
    auto bytes = collection.SerializeAsString();
    int64_t id = 100;
    result = loon_logical_reader_open(&groups, &props, "seg", bytes.data(), bytes.size(), &id, 1, &stream);
    loon_properties_free(&props);
    EXPECT_TRUE(loon_ffi_is_success(&result)) << loon_ffi_get_errmsg(&result);
    loon_ffi_free_result(&result);
  }
  ASSERT_NE(stream.release, nullptr);
  auto reader = ImportRecordBatchReader(&stream).ValueOrDie();
  EXPECT_EQ(stream.release, nullptr);
  EXPECT_EQ(reader->schema()->field_names(), std::vector<std::string>{"100"});
  auto batch = reader->Next().ValueOrDie();
  ASSERT_NE(batch, nullptr);
  EXPECT_TRUE(batch->column(0)->Equals(ints({40, 42})));
  EXPECT_EQ(reader->Next().ValueOrDie(), nullptr);
}

TEST(LogicalReader, COpenFailureClearsStream) {
  pb::CollectionSchema collection;
  addId(collection);
  auto bytes = collection.SerializeAsString();
  const char* columns[] = {"100"};
  LoonColumnGroup group{columns, 1, LOON_FORMAT_PARQUET, nullptr, 0};
  LoonColumnGroups groups{&group, 1};
  LoonProperties props{};
  int64_t id = 100;
  auto check = [&](const char* path, int code, const char* message) {
    ArrowArrayStream stream{};
    stream.release = [](ArrowArrayStream*) {};
    auto result = loon_logical_reader_open(&groups, &props, path, bytes.data(), bytes.size(), &id, 1, &stream);
    EXPECT_EQ(result.err_code, code);
    EXPECT_EQ(stream.release, nullptr);
    const char* error = loon_ffi_get_errmsg(&result);
    EXPECT_TRUE(error && std::string_view(error).find(message) != std::string_view::npos) << error;
    loon_ffi_free_result(&result);
  };
  check(nullptr, loon_errcode_invalid_args, "Expected groups");
  check("", loon_errcode_arrow, "segment base path");
  check("seg/_metadata/", loon_errcode_arrow, "expected segment directory");
  check("seg/_metadata/manifest-1.avro", loon_errcode_arrow, "expected segment directory");
  check("s3:/bucket/seg", loon_errcode_arrow, "scheme://authority");
  check("s3://endpoint/bucket%2Fseg", loon_errcode_arrow, "expected a bucket");
  LoonColumnGroupFile file{"", 0, 1, nullptr, nullptr, 0};
  group.files = &file;
  group.num_of_files = 1;
  check("s3://endpoint/bucket/seg", loon_errcode_arrow, "empty column group file path");
  groups.column_group_array = nullptr;
  check("seg", loon_errcode_logical, "column_group_array");
  groups.column_group_array = &group;
  char key[] = PROPERTY_FS_STORAGE_TYPE;
  char value[] = "invalid";
  LoonProperty invalid{key, value};
  props = {&invalid, 1};
  check("seg", loon_errcode_invalid_properties, "invalid");
}

TEST(LogicalReader, SplitParquet) { CheckSplitGroups(LOON_FORMAT_PARQUET, LOON_FORMAT_PARQUET); }

TEST(LogicalReader, SplitVortex) { CheckSplitGroups(LOON_FORMAT_VORTEX, LOON_FORMAT_VORTEX); }

TEST(LogicalReader, MixedFormats) { CheckSplitGroups(LOON_FORMAT_PARQUET, LOON_FORMAT_VORTEX); }

}  // namespace
}  // namespace milvus_storage::api
