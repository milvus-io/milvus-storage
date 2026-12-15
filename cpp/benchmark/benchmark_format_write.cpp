// Copyright 2024 Zilliz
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

#include "benchmark_format_common.h"

#include <arrow/filesystem/filesystem.h>
#include "milvus-storage/filesystem/observable.h"

namespace milvus_storage::benchmark {

using namespace milvus_storage::api;

//=============================================================================
// Write Performance Benchmark
//=============================================================================

class FormatWriteBenchmark : public FormatBenchFixtureBase<> {
  public:
  void SetUp(::benchmark::State& st) override {
    FormatBenchFixtureBase<>::SetUp(st);

    // Get schema from data loader
    schema_ = GetLoaderSchema();

    // Pre-load all batches for write benchmarks (measure pure write performance)
    batches_.clear();
    total_bytes_ = 0;
    total_rows_ = 0;
    auto reader_result = GetLoaderBatchReader();
    if (!reader_result.ok()) {
      st.SkipWithError(("Failed to get batch reader: " + reader_result.status().ToString()).c_str());
      return;
    }
    auto batch_reader = *reader_result;

    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
      auto status = batch_reader->ReadNext(&batch);
      if (!status.ok()) {
        st.SkipWithError(("Failed to read batch: " + status.ToString()).c_str());
        return;
      }
      if (!batch) {
        break;
      }
      batches_.push_back(batch);
      total_bytes_ += CalculateRawDataSize(batch);
      total_rows_ += batch->num_rows();
    }
  }

  void TearDown(::benchmark::State& st) override {
    // Clear pre-loaded batches to release memory
    batches_.clear();
    batches_.shrink_to_fit();
    schema_.reset();
    FormatBenchFixtureBase<>::TearDown(st);
  }

  protected:
  std::shared_ptr<arrow::Schema> schema_;
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches_;
  int64_t total_bytes_ = 0;
  int64_t total_rows_ = 0;
};

// Write comparison benchmark across formats
// Args: [format_idx, data_config_idx, memory_config_idx]
BENCHMARK_DEFINE_F(FormatWriteBenchmark, WriteComparison)(::benchmark::State& st) {
  auto format_idx = static_cast<size_t>(st.range(0));
  // data_config_idx is ignored - we use data from loader
  auto memory_config_idx = static_cast<size_t>(st.range(2));

  std::string format = GetFormatByIndex(format_idx);
  if (!CheckFormatAvailable(st, format)) {
    return;
  }

  MemoryConfig memory_config = MemoryConfig::FromIndex(memory_config_idx);

  // Configure memory settings
  ConfigureMemory(memory_config);

  // Track total bytes and rows for throughput calculation
  int64_t total_bytes_written = 0;
  int64_t total_rows_written = 0;
  int64_t last_file_size = 0;
  int64_t last_footer_size = 0;
  std::shared_ptr<FilesystemMetrics> origin_metrics;
  if (auto observable = std::dynamic_pointer_cast<Observable>(fs_)) {
    if (auto res = observable->GetMetrics(kOriginMetricsSource); res.ok()) {
      origin_metrics = *res;
      origin_metrics->Reset();
    }
  }

  for (auto _ : st) {
    std::string path = GetUniquePath(format);

    // Create policy using schema-based patterns from loader
    std::string patterns = GetSchemaBasePatterns();
    BENCH_ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_), st);

    auto writer = Writer::create(path, schema_, std::move(policy), properties_);
    BENCH_ASSERT_NOT_NULL(writer, st);

    // Write all pre-loaded batches
    for (const auto& batch : batches_) {
      BENCH_ASSERT_STATUS_OK(writer->write(batch), st);
    }

    // Close and get column groups
    BENCH_ASSERT_AND_ASSIGN(auto cgs, writer->close(), st);

    int64_t iter_file_size = 0;
    int64_t iter_footer_size = 0;
    for (const auto& cg : *cgs) {
      for (const auto& f : cg->files) {
        iter_file_size += static_cast<int64_t>(f.Get<uint64_t>(kPropertyFileSize));
        iter_footer_size += static_cast<int64_t>(f.Get<uint64_t>(kPropertyFooterSize));
      }
    }
    last_file_size = iter_file_size;
    last_footer_size = iter_footer_size;
    total_bytes_written += total_bytes_;
    total_rows_written += total_rows_;
  }

  // Report metrics
  ReportThroughput(st, total_bytes_written, total_rows_written);
  if (last_file_size > 0) {
    ReportSize(st, "file_size", last_file_size, ::benchmark::Counter::kDefaults);
  }
  if (last_footer_size > 0) {
    ReportSize(st, "footer_size", last_footer_size, ::benchmark::Counter::kDefaults);
  }
  if (origin_metrics) {
    st.counters["write_ops"] = ::benchmark::Counter(static_cast<double>(origin_metrics->GetWriteCount()),
                                                    ::benchmark::Counter::kAvgIterations);
    ReportSize(st, "io_write_bytes", origin_metrics->GetWriteBytes(), ::benchmark::Counter::kAvgIterations);
  }

  // Add labels for better output readability
  st.SetLabel(format + "/" + GetDataDescription());
}

// Register write benchmark with all combinations
BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->ArgsProduct({
        {0, 1},     // Format: parquet(0), vortex(1)
        {0, 1, 2},  // DataConfig: Small(0), Medium(1), Large(2)
        {1}         // MemoryConfig: Default(1) only for basic tests
    })
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

// Extended write benchmark with all memory configurations (for detailed analysis)
BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->Name("FormatWriteBenchmark/WriteComparisonExtended")
    ->ArgsProduct({
        {0, 1},    // Format: parquet(0), vortex(1)
        {0},       // DataConfig: Small(0) only
        {0, 1, 2}  // MemoryConfig: Low(0), Default(1), High(2)
    })
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

// High-dimensional vector write benchmark
BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->Name("FormatWriteBenchmark/WriteHighDim")
    ->ArgsProduct({
        {0, 1},  // Format: parquet(0), vortex(1)
        {3},     // DataConfig: HighDim(3)
        {1}      // MemoryConfig: Default(1)
    })
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

// Long string write benchmark
BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->Name("FormatWriteBenchmark/WriteLongString")
    ->ArgsProduct({
        {0, 1},  // Format: parquet(0), vortex(1)
        {4},     // DataConfig: LongString(4)
        {1}      // MemoryConfig: Default(1)
    })
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

static double DurationMillis(const std::chrono::steady_clock::time_point& start,
                             const std::chrono::steady_clock::time_point& end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

static int64_t CountColumnGroupFiles(const std::shared_ptr<api::ColumnGroups>& cgs) {
  int64_t files = 0;
  for (const auto& cg : *cgs) {
    files += static_cast<int64_t>(cg->files.size());
  }
  return files;
}

static double BytesToMiB(int64_t bytes) { return static_cast<double>(bytes) / 1024.0 / 1024.0; }

// Split the same loaded data into many record batches and time writer->write()
// separately from writer->close(). This mirrors Milvus sort compaction's
// storage.Sort(...)->rw.Write(record) phase and the later srw.Close() phase.
BENCHMARK_DEFINE_F(FormatWriteBenchmark, StageBreakdown)(::benchmark::State& st) {
  auto format_idx = static_cast<size_t>(st.range(0));
  auto writer_buffer_mib = static_cast<int64_t>(st.range(1));
  auto rows_per_record = static_cast<int64_t>(st.range(2));
  auto repeat_count = static_cast<int64_t>(st.range(3));

  std::string format = GetFormatByIndex(format_idx);
  if (!CheckFormatAvailable(st, format)) {
    return;
  }
  if (rows_per_record <= 0) {
    st.SkipWithError("rows_per_record must be positive");
    return;
  }
  if (repeat_count <= 0) {
    st.SkipWithError("repeat_count must be positive");
    return;
  }

  const int64_t writer_buffer_bytes = writer_buffer_mib * 1024 * 1024;
  auto properties = *properties_;
  api::SetValue(properties, PROPERTY_WRITER_BUFFER_SIZE, std::to_string(writer_buffer_bytes).c_str());
  properties_ = std::make_shared<const api::Properties>(std::move(properties));

  int64_t input_rows = 0;
  int64_t input_bytes = 0;
  for (const auto& batch : batches_) {
    input_rows += batch->num_rows();
    input_bytes += CalculateRawDataSize(batch);
  }

  double total_write_ms = 0.0;
  double total_close_ms = 0.0;
  int64_t total_files = 0;
  int64_t total_write_calls = 0;

  for (auto _ : st) {
    std::string path = GetUniquePath("stage_" + format);
    BENCH_ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(GetSchemaBasePatterns(), format, schema_), st);

    auto writer = Writer::create(path, schema_, std::move(policy), properties_);
    BENCH_ASSERT_NOT_NULL(writer, st);

    int64_t write_calls = 0;
    const auto write_start = std::chrono::steady_clock::now();
    for (int64_t repeat = 0; repeat < repeat_count; ++repeat) {
      for (const auto& batch : batches_) {
        for (int64_t offset = 0; offset < batch->num_rows(); offset += rows_per_record) {
          auto rows = std::min(rows_per_record, batch->num_rows() - offset);
          BENCH_ASSERT_STATUS_OK(writer->write(batch->Slice(offset, rows)), st);
          ++write_calls;
        }
      }
    }
    const auto write_end = std::chrono::steady_clock::now();

    BENCH_ASSERT_AND_ASSIGN(auto cgs, writer->close(), st);
    const auto close_end = std::chrono::steady_clock::now();

    total_write_ms += DurationMillis(write_start, write_end);
    total_close_ms += DurationMillis(write_end, close_end);
    total_files += CountColumnGroupFiles(cgs);
    total_write_calls += write_calls;
    ::benchmark::DoNotOptimize(cgs);
  }

  const double iterations = static_cast<double>(st.iterations());
  const int64_t logical_bytes_per_iteration = input_bytes * repeat_count;
  const int64_t logical_rows_per_iteration = input_rows * repeat_count;
  const double logical_mib_total = BytesToMiB(logical_bytes_per_iteration) * iterations;
  const double total_ms = total_write_ms + total_close_ms;
  const double write_calls_per_iteration = static_cast<double>(total_write_calls) / iterations;

  st.counters["write_ms"] = ::benchmark::Counter(total_write_ms, ::benchmark::Counter::kAvgIterations);
  st.counters["close_ms"] = ::benchmark::Counter(total_close_ms, ::benchmark::Counter::kAvgIterations);
  st.counters["write_mib_per_s"] = ::benchmark::Counter(
      total_write_ms > 0.0 ? logical_mib_total / (total_write_ms / 1000.0) : 0.0, ::benchmark::Counter::kDefaults);
  st.counters["close_mib_per_s"] = ::benchmark::Counter(
      total_close_ms > 0.0 ? logical_mib_total / (total_close_ms / 1000.0) : 0.0, ::benchmark::Counter::kDefaults);
  st.counters["total_mib_per_s"] = ::benchmark::Counter(total_ms > 0.0 ? logical_mib_total / (total_ms / 1000.0) : 0.0,
                                                        ::benchmark::Counter::kDefaults);
  st.counters["close_over_write"] = ::benchmark::Counter(total_write_ms > 0.0 ? total_close_ms / total_write_ms : 0.0,
                                                         ::benchmark::Counter::kDefaults);
  st.counters["rows"] =
      ::benchmark::Counter(static_cast<double>(logical_rows_per_iteration), ::benchmark::Counter::kDefaults);
  st.counters["write_calls"] = ::benchmark::Counter(write_calls_per_iteration, ::benchmark::Counter::kDefaults);
  st.counters["files"] =
      ::benchmark::Counter(static_cast<double>(total_files) / iterations, ::benchmark::Counter::kDefaults);
  ReportSize(st, "raw_size", logical_bytes_per_iteration, ::benchmark::Counter::kDefaults);
  if (write_calls_per_iteration > 0.0) {
    ReportSize(st, "bytes_per_write", static_cast<int64_t>(logical_bytes_per_iteration / write_calls_per_iteration),
               ::benchmark::Counter::kDefaults);
  }

  st.SetLabel(format + "/buffer=" + std::to_string(writer_buffer_mib) +
              "MiB/record_rows=" + std::to_string(rows_per_record) + "/repeat=" + std::to_string(repeat_count));
}

constexpr int64_t kStageBreakdownWriterBufferMiB = 4;
constexpr int64_t kStageBreakdownRowsPerWrite = 1024;
constexpr int64_t kStageBreakdownRepeatCount = 50;

BENCHMARK_REGISTER_F(FormatWriteBenchmark, StageBreakdown)
    ->Name("WriterPipeline/StageBreakdown")
    ->ArgsProduct({
        {0, 1},                            // Format: parquet(0), vortex(1)
        {kStageBreakdownWriterBufferMiB},  // Writer buffer MiB; small enough to force in-write flushes
        {kStageBreakdownRowsPerWrite},     // Rows per writer->write call
        {kStageBreakdownRepeatCount},      // About 1.1 GiB logical input with the default synthetic loader
    })
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime()
    ->Iterations(3);

//=============================================================================
// File Size / Compression Analysis Benchmark
//=============================================================================

// Helper function to calculate total file size from column groups
static arrow::Result<int64_t> CalculateFileSize(const std::shared_ptr<arrow::fs::FileSystem>& fs,
                                                const std::shared_ptr<api::ColumnGroups>& cgs) {
  int64_t total_size = 0;
  for (const auto& cg : *cgs) {
    for (const auto& file : cg->files) {
      ARROW_ASSIGN_OR_RAISE(auto file_info, fs->GetFileInfo(file.path));
      total_size += file_info.size();
    }
  }
  return total_size;
}

// This benchmark measures file size and compression ratio
// The compression ratio is calculated by comparing file size against raw data size from loader
// Args: [format_idx, data_config_idx]
BENCHMARK_DEFINE_F(FormatWriteBenchmark, CompressionAnalysis)(::benchmark::State& st) {
  auto format_idx = static_cast<size_t>(st.range(0));
  // data_config_idx is ignored - we use data from loader

  std::string format = GetFormatByIndex(format_idx);
  if (!CheckFormatAvailable(st, format)) {
    return;
  }

  std::string patterns = GetSchemaBasePatterns();

  // Baseline is raw data size from loader (calculated in SetUp via CalculateRawDataSize)
  int64_t baseline_size = total_bytes_;

  // Write files with the target format and measure
  int64_t total_file_size = 0;
  int64_t iteration_count = 0;

  for (auto _ : st) {
    std::string path = GetUniquePath(format);

    // Create policy and writer with target format (uses default zstd compression for parquet)
    BENCH_ASSERT_AND_ASSIGN(auto policy, CreateSchemaBasePolicy(patterns, format, schema_), st);
    auto writer = Writer::create(path, schema_, std::move(policy), properties_);
    BENCH_ASSERT_NOT_NULL(writer, st);

    // Write all pre-loaded batches
    for (const auto& batch : batches_) {
      BENCH_ASSERT_STATUS_OK(writer->write(batch), st);
    }

    // Close and get column groups
    BENCH_ASSERT_AND_ASSIGN(auto cgs, writer->close(), st);

    // Calculate file size
    BENCH_ASSERT_AND_ASSIGN(auto file_size, CalculateFileSize(fs_, cgs), st);

    total_file_size += file_size;
    iteration_count++;
  }

  // Report compression metrics
  if (iteration_count > 0) {
    int64_t avg_file_size = total_file_size / iteration_count;

    // Compression ratio = file_size / raw_data_size
    // Values < 1.0 indicate good compression
    ReportCompressionRatio(st, baseline_size, avg_file_size);

    ReportSize(st, "file_size", avg_file_size);
    ReportSize(st, "baseline_size", baseline_size);
  }

  st.SetLabel(format + "/" + GetDataDescription());
}

BENCHMARK_REGISTER_F(FormatWriteBenchmark, CompressionAnalysis)
    ->ArgsProduct({
        {0, 1},          // Format: parquet(0), vortex(1)
        {0, 1, 2, 3, 4}  // All DataConfigs
    })
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime()
    ->Iterations(3);  // Few iterations since we're measuring file size

//=============================================================================
// Typical Benchmarks
// Run with: --benchmark_filter="Typical/"
//=============================================================================

BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->Name("Typical/FormatWrite_Parquet")
    ->Args({0, 1, 1})  // Parquet + Medium + Default
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->Name("Typical/FormatWrite_Vortex")
    ->Args({1, 1, 1})  // Vortex + Medium + Default
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

BENCHMARK_REGISTER_F(FormatWriteBenchmark, CompressionAnalysis)
    ->Name("Typical/Compression_Parquet")
    ->Args({0, 1})  // Parquet + Medium
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime()
    ->Iterations(3);

BENCHMARK_REGISTER_F(FormatWriteBenchmark, CompressionAnalysis)
    ->Name("Typical/Compression_Vortex")
    ->Args({1, 1})  // Vortex + Medium
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime()
    ->Iterations(3);

//=============================================================================
// Parquet Backend Comparison Benchmarks
// Run with: --benchmark_filter="ParquetBackendBench/"
// Exclude with: --benchmark_filter="-ParquetBackendBench/"
//=============================================================================

BENCHMARK_REGISTER_F(FormatWriteBenchmark, WriteComparison)
    ->Name("ParquetBackendBench/WriteComparison")
    ->Args({0, 0, 1})  // Parquet + Small + Default
    ->Unit(::benchmark::kMillisecond)
    ->UseRealTime();

}  // namespace milvus_storage::benchmark
