// Copyright 2026 Zilliz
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

#include "benchmark_data_loader.h"
#include "test_env.h"

#include <gtest/gtest.h>

namespace milvus_storage::benchmark {

TEST(BenchmarkDataLoaderTest, SyntheticInputRepeatsAcrossLoadsAndInstances) {
  const SyntheticDataConfig config{64, 8, 16, true};
  SyntheticDataLoader first(config);
  SyntheticDataLoader second(config);
  ASSERT_STATUS_OK(first.Load());
  const auto data = first.GetTable();
  ASSERT_STATUS_OK(data->ValidateFull());
  ASSERT_EQ(data->num_rows(), 64);
  ASSERT_EQ(data->num_columns(), 4);
  EXPECT_FALSE(data->Slice(0, 1)->Equals(*data->Slice(1, 1)));
  ASSERT_STATUS_OK(second.Load());
  EXPECT_TRUE(data->Equals(*second.GetTable()));
  ASSERT_STATUS_OK(first.Load());
  EXPECT_TRUE(data->Equals(*first.GetTable()));
}

}  // namespace milvus_storage::benchmark
