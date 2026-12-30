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

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <arrow/filesystem/filesystem.h>
#include <arrow/result.h>

#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/format/vortex/vortex_types.h"
#include "cachinglayer/Translator.h"
#include "common/LoadSchedulingPriority.h"

namespace milvus_storage::vortex {

class VortexCellGuard {
  public:
  VortexCellGuard(VortexCellMetasPtr cell_metas, uint64_t cell_id, std::shared_ptr<VortexRangeFile> range_file);

  VortexCellGuard(const VortexCellGuard&) = delete;
  VortexCellGuard& operator=(const VortexCellGuard&) = delete;
  VortexCellGuard(VortexCellGuard&&) = delete;
  VortexCellGuard& operator=(VortexCellGuard&&) = delete;

  ~VortexCellGuard();

  const VortexCellMeta& meta() const { return (*cell_metas_)[cell_id_]; }

  uint64_t pinned_bytes() const { return pinned_bytes_; }

  milvus::cachinglayer::ResourceUsage CellByteSize() const;

  private:
  friend class VortexTranslator;

  VortexCellMetasPtr cell_metas_;
  uint64_t cell_id_ = 0;
  std::shared_ptr<VortexRangeFile> range_file_;
  uint64_t pinned_bytes_ = 0;
};

class VortexTranslator : public milvus::cachinglayer::Translator<VortexCellGuard> {
  public:
  struct AsyncLoadOptions {
    int64_t read_window_bytes = 0;
    milvus::LoadSchedulingPriority priority = milvus::LoadSchedulingPriority::High;
    bool use_local_io_pool = false;
  };

  using CellResults = std::vector<std::pair<milvus::cachinglayer::cid_t, std::unique_ptr<VortexCellGuard>>>;

  static arrow::Result<std::unique_ptr<VortexTranslator>> Make(
      VortexCellMetasPtr cell_metas,
      std::shared_ptr<arrow::fs::FileSystem> source_fs,
      std::string source_path,
      std::shared_ptr<arrow::fs::FileSystem> sparse_fs,
      std::string sparse_path,
      CacheWarmupPolicy cache_warmup_policy = CacheWarmupPolicy::CacheWarmupPolicy_Disable,
      std::optional<AsyncLoadOptions> async_load = std::nullopt);

  VortexTranslator(const VortexTranslator&) = delete;
  VortexTranslator& operator=(const VortexTranslator&) = delete;

  size_t num_cells() const override { return cell_metas_ ? cell_metas_->size() : 0; }

  milvus::cachinglayer::cid_t cell_id_of(milvus::cachinglayer::uid_t uid) const override;

  milvus::cachinglayer::LoadingResourceUsage estimated_loading_usage(
      const std::vector<milvus::cachinglayer::cid_t>& cids) const override;

  const std::string& key() const override { return key_; }

  milvus::cachinglayer::Meta* meta() override { return &meta_; }

  int64_t cells_storage_bytes(const std::vector<milvus::cachinglayer::cid_t>& cids) const override;

  CellResults get_cells(milvus::OpContext* ctx, const std::vector<milvus::cachinglayer::cid_t>& cids) override;

  folly::coro::Task<CellResults> get_cells_async(milvus::OpContext* ctx,
                                                 const std::vector<milvus::cachinglayer::cid_t>& cids) override {
    return LoadCells(ctx, cids);
  }

  private:
  VortexTranslator(VortexCellMetasPtr cell_metas,
                   std::shared_ptr<arrow::io::RandomAccessFile> input_file,
                   std::shared_ptr<VortexRangeFile> range_file,
                   std::string key,
                   CacheWarmupPolicy cache_warmup_policy,
                   std::optional<AsyncLoadOptions> async_load);

  folly::coro::Task<CellResults> LoadCells(const milvus::OpContext* ctx,
                                           const std::vector<milvus::cachinglayer::cid_t>& cids) const;

  VortexCellMetasPtr cell_metas_;
  std::shared_ptr<arrow::io::RandomAccessFile> input_file_;
  NonBlockingRandomAccessFile* async_file_ = nullptr;  // Borrowed from input_file_.
  std::optional<AsyncLoadOptions> async_load_;
  std::shared_ptr<VortexRangeFile> range_file_;
  std::string key_;
  milvus::cachinglayer::Meta meta_;
};

}  // namespace milvus_storage::vortex
