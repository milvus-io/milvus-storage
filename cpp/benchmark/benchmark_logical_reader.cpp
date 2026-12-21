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

#include <benchmark/benchmark.h>

#include "milvus-storage/logical_reader.h"
#include "milvus-storage/reader.h"

#include <arrow/io/file.h>
#include <arrow/util/io_util.h>
#include <parquet/arrow/writer.h>

#include "../src/logical/internal.h"
#include "logical_schema_fixture.h"

namespace milvus_storage::api {
namespace {

using namespace arrow;

constexpr int kRows = 4096;

struct Fixture {
  std::shared_ptr<RecordBatch> full, batch;
  std::string collection;

  explicit Fixture(int skip) {
    auto n = kRows + skip;
    auto check = [](Status status) {
      if (!status.ok())
        status.Abort();
    };
    Int64Builder ids;
    BinaryBuilder scores;
    ListBuilder tags(default_memory_pool(), std::make_shared<Int64Builder>());
    ListBuilder vectors(default_memory_pool(), std::make_shared<BinaryBuilder>());
    for (int row = 0; row < n; row++) {
      check(ids.Append(row));
      check(scores.Append("\x12\x04\x0a\x02\x01\x02"));
      check(tags.Append());
      check(vectors.Append());
      for (int j = 0; j < 2; j++) {
        check(static_cast<Int64Builder*>(tags.value_builder())->Append(j));
        check(static_cast<BinaryBuilder*>(vectors.value_builder())->Append("abcdefgh"));
      }
    }
    auto physical = schema(
        {field("100", int64()), field("103", binary()), field("104", tags.type()), field("105", vectors.type())});
    full = RecordBatch::Make(physical, n,
                             {ids.Finish().ValueOrDie(), scores.Finish().ValueOrDie(), tags.Finish().ValueOrDie(),
                              vectors.Finish().ValueOrDie()});
    batch = full->Slice(skip);
    auto schema = parent({arrayField(103, "score", pb::Int32), arrayField(104, "tag", pb::Int64, true),
                          vectorField(pb::Int8Vector, "8")});
    addId(schema);
    collection = schema.SerializeAsString();
  }
};

// Isolate reconstruction after alignment. Apply the same downstream
// selection to both streams. The reader must decode even discarded rows.
void BM_LogicalStream(benchmark::State& state) {
  bool logical = state.range(0);
  Fixture fixture(state.range(1));
  int discard = state.range(2);
  for (auto _ : state) {
    auto stream = RecordBatchReader::Make({fixture.batch}).ValueOrDie();
    if (logical) {
      auto plan = logical::Compile(fixture.collection, {100, 102}).ValueOrDie();
      stream = logical::LogicalReader::Make(std::move(stream), std::move(plan)).ValueOrDie();
    }
    auto batch = stream->Next().ValueOrDie();
    const auto& ids = static_cast<const Int64Array&>(*batch->column(0));
    int64_t sum = 0;
    for (int i = 0; i < kRows; i++)
      if (i % 100 >= discard)
        sum += ids.Value(i);
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * kRows);
  // Only the two Int32 scores are decoded. Tags, vector bytes and PK are shared.
  state.counters["payload_written_B"] = logical ? kRows * 8 : 0;
}

BENCHMARK(BM_LogicalStream)->ArgsProduct({{0, 1}, {0, 7}, {5, 95}})->ArgNames({"logical", "slice", "discard_pct"});

// Time real sequential opens, reads and EOF on locally cached files.
// The four groups have different row-group boundaries. The manifest
// selects a suffix so the same number of rows is read in both cases.
void BM_LogicalParquet(benchmark::State& state) {
  bool logical = state.range(0);
  auto skip = state.range(1);
  Fixture fixture(skip);
  auto dir = arrow::internal::TemporaryDir::Make("logical-benchmark-").ValueOrDie();
  auto props = std::make_shared<Properties>();
  if (SetValue(*props, PROPERTY_FS_STORAGE_TYPE, "local") ||
      SetValue(*props, PROPERTY_FS_ROOT_PATH, dir->path().ToString().c_str())) {
    state.SkipWithError("local filesystem setup failed");
    return;
  }
  auto groups = std::make_shared<ColumnGroups>();
  for (int i = 0; i < fixture.full->num_columns(); i++) {
    auto field = fixture.full->schema()->field(i);
    auto name = field->name();
    auto path = name + ".parquet";
    auto sink = io::FileOutputStream::Open(dir->path().ToString() + path).ValueOrDie();
    auto table = Table::Make(schema({field}), {fixture.full->column(i)});
    if (!::parquet::arrow::WriteTable(*table, default_memory_pool(), sink, 512 + i * 127).ok() || !sink->Close().ok()) {
      state.SkipWithError("fixture write failed");
      return;
    }
    auto g = std::make_shared<ColumnGroup>();
    g->columns = {name};
    g->format = "parquet";
    g->files.push_back({path, skip, kRows + skip, {}});
    groups->push_back(g);
  }
  for (auto _ : state) {
    auto stream = (logical ? OpenLogicalReader(groups, props, ".", fixture.collection, {100, 102})
                           : Reader::create(groups, fixture.full->schema(), nullptr, props)->get_record_batch_reader())
                      .ValueOrDie();
    int pos = 0;
    int64_t sum = 0;
    while (auto batch = stream->Next().ValueOrDie()) {
      auto& ids = static_cast<const Int64Array&>(*batch->column(0));
      for (int64_t i = 0; i < batch->num_rows(); i++, pos++)
        if (pos % 100 >= state.range(2))
          sum += ids.Value(i);
    }
    if (pos != kRows) {
      state.SkipWithError("row count mismatch");
      break;
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * kRows);
}

BENCHMARK(BM_LogicalParquet)
    ->UseRealTime()
    ->ArgsProduct({{0, 1}, {0, 7}, {5, 95}})
    ->ArgNames({"logical", "slice", "discard_pct"});

void BM_ScalarDecode(benchmark::State& state) {
  Fixture fixture(state.range(0));
  auto plan = logical::Compile(fixture.collection, {100, 102}).ValueOrDie();
  const auto& input = static_cast<const BinaryArray&>(*fixture.batch->column(1));
  for (auto _ : state) {
    auto scores = logical::DecodeScalar(plan.columns[1].sources[0], input, 0).ValueOrDie();
    benchmark::DoNotOptimize(scores);
  }
  state.SetItemsProcessed(state.iterations() * kRows);
  state.counters["payload_written_B"] = kRows * 8;
}

BENCHMARK(BM_ScalarDecode)->Arg(0)->Arg(7);

}  // namespace
}  // namespace milvus_storage::api
