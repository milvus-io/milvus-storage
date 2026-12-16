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

#include <gtest/gtest.h>

#include <arrow/status.h>

#include <memory>
#include <string>
#include <vector>

#include "format/async_read.h"
#include "milvus-storage/common/arrow_util.h"
#include "milvus-storage/format/async_tasks.h"
#include "milvus-storage/format/column_group_reader.h"

namespace milvus_storage::test {

using namespace milvus_storage::api;

namespace {

arrow::Result<int> maybe_int(bool ok) {
  if (!ok) {
    return arrow::Status::Invalid("bad int");
  }
  return 41;
}

folly::SemiFuture<arrow::Result<int>> return_not_ok_future(bool ok) {
  FOLLY_ARROW_RETURN_NOT_OK(ok ? arrow::Status::OK() : arrow::Status::Invalid("bad status"));
  return folly::makeSemiFuture(arrow::Result<int>(42));
}

folly::SemiFuture<arrow::Result<int>> assign_or_raise_future(bool ok) {
  FOLLY_ARROW_ASSIGN_OR_RAISE(auto value, maybe_int(ok));
  return folly::makeSemiFuture(arrow::Result<int>(value + 1));
}

}  // namespace

TEST(AsyncTasksTest, FollyArrowReturnNotOkPropagatesStatusToSemiFutureResult) {
  auto result = std::move(return_not_ok_future(false)).get();

  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().ToString().find("bad status") != std::string::npos);
}

TEST(AsyncTasksTest, FollyArrowAssignOrRaisePropagatesResultStatusToSemiFutureResult) {
  auto result = std::move(assign_or_raise_future(false)).get();

  ASSERT_FALSE(result.ok());
  EXPECT_TRUE(result.status().ToString().find("bad int") != std::string::npos);
}

TEST(AsyncTasksTest, FollyArrowAssignOrRaiseExposesAssignedValueOnSuccess) {
  auto result = std::move(assign_or_raise_future(true)).get();

  ASSERT_TRUE(result.ok()) << result.status().ToString();
  EXPECT_EQ(result.ValueUnsafe(), 42);
}

TEST(AsyncTasksTest, OpenPreservesReadErrorsAcrossCancelledFilesAndGroups) {
  using api::internal::CollectReadStatus;
  using api::internal::UnwrapReadResult;
  const auto cancelled = arrow::Status::Cancelled("cancelled open");
  std::vector<folly::Try<arrow::Result<int>>> files;
  files.emplace_back(folly::make_exception_wrapper<::parquet::ParquetStatusException>(cancelled));
  auto first = UnwrapReadResult(CollectReadStatus(files));
  ASSERT_TRUE(first.IsCancelled());

  const auto failure = MakeExtendError(ExtendStatusCode::StorageTransientNetwork, "network failure");
  files.emplace_back(arrow::Result<int>(failure));
  auto second = UnwrapReadResult(CollectReadStatus(files));
  std::vector<folly::Try<arrow::Result<int>>> groups;
  groups.emplace_back(arrow::Result<int>(first));
  groups.emplace_back(arrow::Result<int>(second));
  EXPECT_EQ(ToSegcoreErrorCode(UnwrapReadResult(CollectReadStatus(groups))), milvus::StorageTransientError);
}

TEST(AsyncTasksTest, ChunkTaskBuildGroupsByFileAndMergesContiguousRanges) {
  std::vector<ChunkInfo> chunk_infos = {
      {.file_index = 0, .row_offset_in_file = 0, .number_of_rows = 10},
      {.file_index = 0, .row_offset_in_file = 10, .number_of_rows = 10},
      {.file_index = 1, .row_offset_in_file = 0, .number_of_rows = 7},
      {.file_index = 0, .row_offset_in_file = 30, .number_of_rows = 5},
  };
  auto get_chunk_info = [&chunk_infos](size_t, int64_t chunk_index) -> const ChunkInfo& {
    return chunk_infos[chunk_index];
  };

  auto tasks = ChunkTask::Build({{0, 1, 2, 3}}, get_chunk_info);

  ASSERT_EQ(tasks.size(), 3);
  EXPECT_EQ(tasks[0].file_index, 0);
  EXPECT_EQ(tasks[0].chunk_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(tasks[0].range_start, 0);
  EXPECT_EQ(tasks[0].range_end, 20);

  EXPECT_EQ(tasks[1].file_index, 0);
  EXPECT_EQ(tasks[1].chunk_indices, (std::vector<int64_t>{3}));
  EXPECT_EQ(tasks[1].range_start, 30);
  EXPECT_EQ(tasks[1].range_end, 35);

  EXPECT_EQ(tasks[2].file_index, 1);
  EXPECT_EQ(tasks[2].chunk_indices, (std::vector<int64_t>{2}));
  EXPECT_EQ(tasks[2].range_start, 0);
  EXPECT_EQ(tasks[2].range_end, 7);
}

TEST(AsyncTasksTest, ChunkTasksSplitAcrossReadersUsingTheirOwnMetadata) {
  std::vector<std::vector<ChunkInfo>> infos(3);
  for (size_t i : {0, 2}) {
    const size_t rows = i == 0 ? 10 : 7;
    for (size_t j = 0; j < 8; ++j) {
      infos[i].push_back(
          {.file_index = 0, .row_offset_in_file = j * rows, .number_of_rows = rows, .read_size = i == 0 ? 2 : 4});
    }
  }
  auto lookup = [&](size_t reader, int64_t index) -> const ChunkInfo& { return infos.at(reader).at(index); };
  const ChunkTask::SplitTraits traits{lookup};
  auto single = ChunkTask::Build({{}, {}, {0, 1, 2, 3, 4, 5, 6, 7}}, lookup);
  ASSERT_EQ(single.size(), 1);
  SplitAsyncTasks(single, 4, traits, AsyncTaskSplitStrategy::kSplitToParallelism);
  ASSERT_EQ(single.size(), 4);
  for (const auto& task : single) {
    EXPECT_EQ(task.reader_index, 2);
    ASSERT_EQ(task.chunk_indices.size(), 2);
    EXPECT_EQ(task.range_start, task.chunk_indices.front() * 7);
    EXPECT_EQ(task.range_end, task.range_start + 14);
  }

  // Both groups use file 0 and identical chunk indices but different row and byte sizes.
  const auto natural = ChunkTask::Build({{0, 1, 2, 3}, {}, {0, 1, 2, 3}}, lookup);
  ASSERT_EQ(natural.size(), 2);
  auto tasks = natural;
  SplitAsyncTasks(tasks, 4, traits, AsyncTaskSplitStrategy::kSplitToParallelism);
  ASSERT_EQ(tasks.size(), 4);
  for (const auto& task : tasks) {
    EXPECT_EQ(task.chunk_indices.size(), 2);
    EXPECT_EQ(task.range_end - task.range_start, task.reader_index == 0 ? 20 : 14);
  }

  tasks = natural;
  SplitAsyncTasks(tasks, 4, traits, AsyncTaskSplitStrategy::kSplitByBytes, 8);
  ASSERT_EQ(tasks.size(), 3);
  EXPECT_EQ(tasks[0].reader_index, 0);
  EXPECT_EQ(tasks[0].range_end, 40);
  EXPECT_EQ(tasks[1].reader_index, 2);
  EXPECT_EQ(tasks[1].range_end, 14);
  EXPECT_EQ(tasks[2].reader_index, 2);
  EXPECT_EQ(tasks[2].range_start, 14);
  EXPECT_EQ(tasks[2].range_end, 28);
}

TEST(AsyncTasksTest, TakeTaskBuildGroupsRowsByColumnGroupAndFile) {
  auto group = std::make_shared<ColumnGroup>();
  group->files = {
      {.path = "file0", .start_index = 10, .end_index = 13},
      {.path = "file1", .start_index = 20, .end_index = 25},
  };

  auto result = TakeTask::Build({group}, {0, 2, 3, 6});
  ASSERT_TRUE(result.ok()) << result.status().ToString();

  const auto& tasks = result.ValueUnsafe();
  ASSERT_EQ(tasks.size(), 2);

  EXPECT_EQ(tasks[0].reader_index, 0);
  EXPECT_EQ(tasks[0].file_index, 0);
  EXPECT_EQ(tasks[0].row_indices, (std::vector<int64_t>{0, 2}));
  EXPECT_EQ(tasks[0].original_positions, (std::vector<size_t>{0, 1}));

  EXPECT_EQ(tasks[1].reader_index, 0);
  EXPECT_EQ(tasks[1].file_index, 1);
  EXPECT_EQ(tasks[1].row_indices, (std::vector<int64_t>{3, 6}));
  EXPECT_EQ(tasks[1].original_positions, (std::vector<size_t>{2, 3}));
}

TEST(AsyncTasksTest, TakeTaskBuildRejectsInvalidRows) {
  auto group = std::make_shared<ColumnGroup>();
  group->files = {
      {.path = "file0", .start_index = 0, .end_index = 2},
  };

  EXPECT_FALSE(TakeTask::Build({group}, {-1}).ok());
  EXPECT_FALSE(TakeTask::Build({group}, {1, 1}).ok());
  EXPECT_FALSE(TakeTask::Build({group}, {2}).ok());
}

TEST(AsyncTasksTest, TakeTaskBuildAddsReaderIndex) {
  auto group0 = std::make_shared<ColumnGroup>();
  group0->files = {
      {.path = "group0-file0", .start_index = 0, .end_index = 2},
      {.path = "group0-file1", .start_index = 0, .end_index = 2},
  };

  auto group1 = std::make_shared<ColumnGroup>();
  group1->files = {
      {.path = "group1-file0", .start_index = 0, .end_index = 4},
  };

  auto result = TakeTask::Build({group0, group1}, {0, 2, 3});
  ASSERT_TRUE(result.ok()) << result.status().ToString();

  const auto& tasks = result.ValueUnsafe();
  ASSERT_EQ(tasks.size(), 3);

  EXPECT_EQ(tasks[0].reader_index, 0);
  EXPECT_EQ(tasks[0].file_index, 0);
  EXPECT_EQ(tasks[0].row_indices, (std::vector<int64_t>{0}));
  EXPECT_EQ(tasks[0].original_positions, (std::vector<size_t>{0}));

  EXPECT_EQ(tasks[1].reader_index, 0);
  EXPECT_EQ(tasks[1].file_index, 1);
  EXPECT_EQ(tasks[1].row_indices, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(tasks[1].original_positions, (std::vector<size_t>{1, 2}));

  EXPECT_EQ(tasks[2].reader_index, 1);
  EXPECT_EQ(tasks[2].file_index, 0);
  EXPECT_EQ(tasks[2].row_indices, (std::vector<int64_t>{0, 2, 3}));
  EXPECT_EQ(tasks[2].original_positions, (std::vector<size_t>{0, 1, 2}));
}

TEST(AsyncTasksTest, ChunkTaskNestedSplitTraitsSplitsChunkRange) {
  std::vector<ChunkInfo> chunk_infos = {
      {.file_index = 0, .row_offset_in_file = 0, .number_of_rows = 10},
      {.file_index = 0, .row_offset_in_file = 10, .number_of_rows = 10},
      {.file_index = 0, .row_offset_in_file = 20, .number_of_rows = 10},
      {.file_index = 0, .row_offset_in_file = 30, .number_of_rows = 10},
  };
  auto get_chunk_info = [&chunk_infos](size_t, int64_t chunk_index) -> const ChunkInfo& {
    return chunk_infos[chunk_index];
  };
  ChunkTask task{
      .file_index = 0,
      .chunk_indices = {0, 1, 2, 3},
      .range_start = 0,
      .range_end = 40,
  };

  ChunkTask::SplitTraits traits{get_chunk_info};
  auto right = traits.split(task);

  EXPECT_EQ(task.chunk_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(task.range_start, 0);
  EXPECT_EQ(task.range_end, 20);
  EXPECT_EQ(right.chunk_indices, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(right.range_start, 20);
  EXPECT_EQ(right.range_end, 40);
}

TEST(AsyncTasksTest, TakeTaskNestedSplitTraitsSplitsRowsAndPositionsTogether) {
  TakeTask task{
      .reader_index = 3,
      .file_index = 5,
      .row_indices = {0, 1, 2, 3},
      .original_positions = {10, 11, 12, 13},
  };

  TakeTask::SplitTraits traits;
  EXPECT_EQ(traits.size(task), 4);
  EXPECT_TRUE(traits.can_split(task));
  auto right = traits.split(task);

  EXPECT_EQ(task.reader_index, 3);
  EXPECT_EQ(task.file_index, 5);
  EXPECT_EQ(task.row_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(task.original_positions, (std::vector<size_t>{10, 11}));

  EXPECT_EQ(right.reader_index, 3);
  EXPECT_EQ(right.file_index, 5);
  EXPECT_EQ(right.row_indices, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(right.original_positions, (std::vector<size_t>{12, 13}));
}

TEST(AsyncTasksTest, SplitToParallelismPreservesLargestFirstOrder) {
  std::vector<TakeTask> tasks = {{
      .reader_index = 0,
      .file_index = 0,
      .row_indices = {0, 1, 2, 3, 4, 5, 6, 7},
      .original_positions = {10, 11, 12, 13, 14, 15, 16, 17},
  }};

  SplitAsyncTasks(tasks, 3, TakeTask::SplitTraits{}, AsyncTaskSplitStrategy::kSplitToParallelism);

  ASSERT_EQ(tasks.size(), 3);
  EXPECT_EQ(tasks[0].row_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(tasks[1].row_indices, (std::vector<int64_t>{4, 5, 6, 7}));
  EXPECT_EQ(tasks[2].row_indices, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(tasks[0].original_positions, (std::vector<size_t>{10, 11}));
  EXPECT_EQ(tasks[1].original_positions, (std::vector<size_t>{14, 15, 16, 17}));
  EXPECT_EQ(tasks[2].original_positions, (std::vector<size_t>{12, 13}));
}

TEST(AsyncTasksTest, SplitAllCreatesOneTaskPerLogicalItem) {
  std::vector<TakeTask> tasks = {{
      .reader_index = 3,
      .file_index = 5,
      .row_indices = {0, 1, 2, 3, 4, 5, 6, 7},
      .original_positions = {10, 11, 12, 13, 14, 15, 16, 17},
  }};

  SplitAsyncTasks(tasks, 1, TakeTask::SplitTraits{}, AsyncTaskSplitStrategy::kSplitAll);

  ASSERT_EQ(tasks.size(), 8);
  std::vector<bool> seen(8, false);
  for (const auto& task : tasks) {
    ASSERT_EQ(task.row_indices.size(), 1);
    ASSERT_EQ(task.original_positions.size(), 1);
    ASSERT_GE(task.row_indices[0], 0);
    ASSERT_LT(task.row_indices[0], static_cast<int64_t>(seen.size()));
    EXPECT_EQ(task.original_positions[0], static_cast<size_t>(task.row_indices[0] + 10));
    EXPECT_FALSE(seen[task.row_indices[0]]);
    seen[task.row_indices[0]] = true;
  }
  for (bool item_seen : seen) {
    EXPECT_TRUE(item_seen);
  }
}

TEST(AsyncTasksTest, SplitByBytesPacksWholeChunksWithinNaturalRanges) {
  std::vector<ChunkInfo> infos = {
      {.file_index = 0, .row_offset_in_file = 0, .number_of_rows = 10, .read_size = 3},
      {.file_index = 0, .row_offset_in_file = 10, .number_of_rows = 10, .read_size = 5},
      {.file_index = 0, .row_offset_in_file = 20, .number_of_rows = 10, .read_size = 9},
      {.file_index = 0, .row_offset_in_file = 30, .number_of_rows = 10, .read_size = 2},
      {.file_index = 0, .row_offset_in_file = 40, .number_of_rows = 10, .read_size = 4},
      {.file_index = 0, .row_offset_in_file = 60, .number_of_rows = 10, .read_size = 1},
      {.file_index = 1, .row_offset_in_file = 0, .number_of_rows = 10, .read_size = 1},
  };
  auto lookup = [&infos](size_t, int64_t i) -> const ChunkInfo& { return infos[i]; };
  auto tasks = ChunkTask::Build({{0, 1, 2, 3, 4, 5, 6}}, lookup);
  SplitAsyncTasks(tasks, 1, ChunkTask::SplitTraits{lookup}, AsyncTaskSplitStrategy::kSplitByBytes, 8);
  ASSERT_EQ(tasks.size(), 5);
  EXPECT_EQ(tasks[0].chunk_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(tasks[0].range_start, 0);
  EXPECT_EQ(tasks[0].range_end, 20);
  EXPECT_EQ(tasks[1].chunk_indices, (std::vector<int64_t>{2}));
  EXPECT_EQ(tasks[1].range_start, 20);
  EXPECT_EQ(tasks[1].range_end, 30);
  EXPECT_EQ(tasks[2].chunk_indices, (std::vector<int64_t>{3, 4}));
  EXPECT_EQ(tasks[2].range_start, 30);
  EXPECT_EQ(tasks[2].range_end, 50);
  EXPECT_EQ(tasks[3].chunk_indices, (std::vector<int64_t>{5}));
  EXPECT_EQ(tasks[3].range_start, 60);
  EXPECT_EQ(tasks[4].file_index, 1);
}

TEST(AsyncTasksTest, SplitByBytesFallsBackWhenStoredSizesAreUnavailable) {
  std::vector<ChunkInfo> infos = {
      {.row_offset_in_file = 0, .number_of_rows = 10, .read_size = 4},
      {.row_offset_in_file = 10, .number_of_rows = 10},
      {.row_offset_in_file = 20, .number_of_rows = 10, .read_size = 4},
      {.row_offset_in_file = 30, .number_of_rows = 10, .read_size = 4},
  };
  auto lookup = [&infos](size_t, int64_t i) -> const ChunkInfo& { return infos[i]; };
  auto tasks = ChunkTask::Build({{0, 1, 2, 3}}, lookup);
  SplitAsyncTasks(tasks, 2, ChunkTask::SplitTraits{lookup}, AsyncTaskSplitStrategy::kSplitByBytes, 1);
  ASSERT_EQ(tasks.size(), 2);
  EXPECT_EQ(tasks[0].chunk_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(tasks[1].chunk_indices, (std::vector<int64_t>{2, 3}));
}

TEST(AsyncTasksTest, SplitByBytesHandlesZeroAndMaximumStoredSizes) {
  std::vector<ChunkInfo> infos = {
      {.row_offset_in_file = 0, .number_of_rows = 1, .read_size = 0},
      {.row_offset_in_file = 1, .number_of_rows = 1, .read_size = UINT64_MAX},
      {.row_offset_in_file = 2, .number_of_rows = 1, .read_size = 1},
  };
  auto lookup = [&infos](size_t, int64_t i) -> const ChunkInfo& { return infos[i]; };
  auto tasks = ChunkTask::Build({{0, 1, 2}}, lookup);
  SplitAsyncTasks(tasks, 1, ChunkTask::SplitTraits{lookup}, AsyncTaskSplitStrategy::kSplitByBytes, UINT64_MAX);
  ASSERT_EQ(tasks.size(), 2);
  EXPECT_EQ(tasks[0].chunk_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(tasks[1].chunk_indices, (std::vector<int64_t>{2}));
  tasks.clear();
  SplitAsyncTasks(tasks, 1, ChunkTask::SplitTraits{lookup}, AsyncTaskSplitStrategy::kSplitByBytes, 8);
  EXPECT_TRUE(tasks.empty());
}

TEST(AsyncTasksTest, SplitByBytesUsesParallelismForTakeTasks) {
  std::vector<TakeTask> tasks = {
      {.reader_index = 0, .file_index = 0, .row_indices = {0, 1, 2, 3}, .original_positions = {0, 1, 2, 3}}};
  SplitAsyncTasks(tasks, 2, TakeTask::SplitTraits{}, AsyncTaskSplitStrategy::kSplitByBytes, 1);
  ASSERT_EQ(tasks.size(), 2);
  EXPECT_EQ(tasks[0].row_indices, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(tasks[1].original_positions, (std::vector<size_t>{2, 3}));
}

TEST(AsyncTasksTest, BytesPropertiesKeepParallelismDefaultAndRejectZeroSize) {
  Properties properties;
  ASSERT_TRUE(GetValue<std::string>(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY).ok());
  EXPECT_EQ(GetAsyncTaskSplitStrategy(properties), AsyncTaskSplitStrategy::kSplitToParallelism);
  EXPECT_EQ(GetValueNoError<uint64_t>(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES), 8388608);
  EXPECT_EQ(SetValue(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_STRATEGY, "bytes"), std::nullopt);
  EXPECT_EQ(GetAsyncTaskSplitStrategy(properties), AsyncTaskSplitStrategy::kSplitByBytes);
  EXPECT_NE(SetValue(properties, PROPERTY_READER_ASYNC_TASK_SPLIT_SIZE_BYTES, "0"), std::nullopt);
}

}  // namespace milvus_storage::test
