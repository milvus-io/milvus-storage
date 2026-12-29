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

#include "benchmark_format_common.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <unistd.h>

#include <arrow/filesystem/localfs.h>
#include <arrow/io/file.h>
#include <arrow/util/io_util.h>
#include <fmt/format.h>
#include <folly/File.h>
#include <folly/ScopeGuard.h>
#include <folly/Subprocess.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/hash/FnvHash.h>
#include <parquet/arrow/writer.h>
#include <parquet/encryption/encryption.h>

#include "format/parquet/parquet_common.h"
#include "milvus-storage/common/layout.h"
#include "milvus-storage/filesystem/observable.h"
#include "milvus-storage/format/parquet/parquet_format.h"
#include "milvus-storage/format/parquet/parquet_format_reader.h"
#include "milvus-storage/format/parquet/parquet_rust_format_reader.h"

namespace milvus_storage::benchmark {
namespace {

using ::benchmark::Counter;
using ::benchmark::State;
using ::parquet::Compression;
using TablePtr = std::shared_ptr<arrow::Table>;
using Indices = std::vector<int64_t>;

constexpr uint32_t kSeed = 42;
constexpr int kVectorBytes = 3072;
constexpr char kKey[] = "0123456789abcdef0123456789abcdef";
constexpr char kKeyMetadata[] = "bench-aes256-key";

struct Column {
  std::string name;
  std::shared_ptr<arrow::DataType> type;
  int text_bytes = 0;
  bool dictionary = false;
};

struct Layout {
  const char* filename;
  int groups;
  int rows_per_group;
  std::vector<Column> columns;
  bool page_index = true;
  int page_size = ::parquet::kDefaultDataPageSize;
  int write_batch = ::parquet::DEFAULT_WRITE_BATCH_SIZE;
  Compression::type compression = Compression::ZSTD;
  bool encrypted = false;

  int64_t rows() const { return static_cast<int64_t>(groups) * rows_per_group; }
};

const Column kId{"id", arrow::int64()};
const Column kScore{"score", arrow::float64()};
const Column kPayload{"payload", arrow::utf8(), 96};
const Column kVector{"vec", arrow::fixed_size_binary(kVectorBytes)};

const Layout kT1{"t1.parquet", 2, 250000, {kId, {"cat", arrow::utf8(), 16, true}, kPayload, kScore}};
const Layout kT2{"t2.parquet",
                 2,
                 25000,
                 {kId, kVector},
                 true,
                 ::parquet::kDefaultDataPageSize,
                 ::parquet::DEFAULT_WRITE_BATCH_SIZE,
                 Compression::UNCOMPRESSED};
// write_batch=128 (~384 KiB per check) lets Arrow flush ~1.1 MiB vector pages rather than 3 MiB batches.
const Layout kT2Page1MWB128{
    "t2_1m_wb128.parquet",    2, 25000, {kId, kVector}, true, ::parquet::kDefaultDataPageSize, 128,
    Compression::UNCOMPRESSED};
const Layout kT2Page64K{"t2_64k.parquet", 2, 25000, {kId, kVector}, true, 64 * 1024, 16, Compression::UNCOMPRESSED};
const Layout kT3a{"t3a.parquet", 16, 16384, {kId, {"name", arrow::utf8(), 64}, {"val", arrow::float64()}}, false};
const Layout kT3b{"t3b.parquet",
                  32,
                  340,
                  {kVector},
                  false,
                  ::parquet::kDefaultDataPageSize,
                  ::parquet::DEFAULT_WRITE_BATCH_SIZE,
                  Compression::UNCOMPRESSED};
const Layout kT3bWithIndex{"t3b_idx.parquet",
                           32,
                           340,
                           {kVector},
                           true,
                           ::parquet::kDefaultDataPageSize,
                           ::parquet::DEFAULT_WRITE_BATCH_SIZE,
                           Compression::UNCOMPRESSED};
const Layout kT4a{"t4a.parquet",
                  1,
                  250000,
                  {kId, {"v1", arrow::int32()}, {"v2", arrow::float64()}, {"tag", arrow::utf8(), 16, true}}};
const Layout kT5 = [] {
  Layout layout{"t5.parquet", 4, 25000, {}};
  for (int i = 0; i < 80; ++i) {
    const auto type = i % 3 == 0 ? arrow::int64() : (i % 3 == 1 ? arrow::utf8() : arrow::float64());
    layout.columns.push_back({"c" + std::to_string(i), type, i % 3 == 1 ? 32 : 0});
  }
  return layout;
}();
const Layout kT6{"t6.parquet", 4, 4096, {kId, kScore, {"tag", arrow::utf8(), 16}}, true, 16 * 1024 * 1024};
const Layout kT7{"t7.parquet",
                 1,
                 25000,
                 {kId, kPayload, kVector},
                 true,
                 ::parquet::kDefaultDataPageSize,
                 ::parquet::DEFAULT_WRITE_BATCH_SIZE,
                 Compression::ZSTD,
                 true};
const Layout kT8b{"t8b.parquet",
                  2,
                  25000,
                  {kId, kVector},
                  false,
                  ::parquet::kDefaultDataPageSize,
                  ::parquet::DEFAULT_WRITE_BATCH_SIZE,
                  Compression::UNCOMPRESSED};

std::shared_ptr<arrow::Schema> MakeSchema(std::span<const Column> columns) {
  arrow::FieldVector fields;
  for (const auto& column : columns) {
    fields.push_back(arrow::field(column.name, column.type, false));
  }
  return arrow::schema(std::move(fields));
}

uint64_t SplitMix64(uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// Seeding by physical row and column makes sparse verification independent of the writer's batch boundaries.
arrow::Result<std::shared_ptr<arrow::Array>> MakeColumn(const Column& col, int ordinal, const Indices& indices) {
  ARROW_ASSIGN_OR_RAISE(auto builder, arrow::MakeBuilder(col.type));
  ARROW_RETURN_NOT_OK(builder->Reserve(indices.size()));
  std::string text(col.text_bytes, ' ');
  if (col.text_bytes) {
    ARROW_RETURN_NOT_OK(static_cast<arrow::StringBuilder&>(*builder).ReserveData(indices.size() * col.text_bytes));
  }

  for (const int64_t row : indices) {
    const auto seed = kSeed + 257 * (col.dictionary ? row % 256 : row) + ordinal;
    switch (col.type->id()) {
      case arrow::Type::INT64:
        static_cast<arrow::Int64Builder&>(*builder).UnsafeAppend(static_cast<int64_t>(SplitMix64(seed)));
        break;
      case arrow::Type::INT32:
        static_cast<arrow::Int32Builder&>(*builder).UnsafeAppend(static_cast<int32_t>(SplitMix64(seed)));
        break;
      case arrow::Type::DOUBLE:
        static_cast<arrow::DoubleBuilder&>(*builder).UnsafeAppend(static_cast<double>(SplitMix64(seed) >> 11) *
                                                                  0x1p-53);
        break;
      case arrow::Type::STRING: {
        std::minstd_rand rng(seed);
        for (auto& ch : text) {
          ch = "0123456789abcdef"[rng() & 15];
        }
        static_cast<arrow::StringBuilder&>(*builder).UnsafeAppend(text);
        break;
      }
      case arrow::Type::FIXED_SIZE_BINARY: {
        std::minstd_rand rng(seed);
        std::array<float, kVectorBytes / sizeof(float)> vec;
        for (auto& component : vec) {
          component = static_cast<float>(rng()) / static_cast<float>(std::minstd_rand::modulus);
        }
        static_cast<arrow::FixedSizeBinaryBuilder&>(*builder).UnsafeAppend(
            reinterpret_cast<const uint8_t*>(vec.data()));
        break;
      }
      default:
        return arrow::Status::Invalid("Unsupported corpus type: ", col.type->ToString());
    }
  }
  return builder->Finish();
}

arrow::Status Verify(const TablePtr& table, std::span<const Column> projection, const Indices& indices) {
  arrow::ArrayVector columns;
  for (size_t i = 0; i < projection.size(); ++i) {
    ARROW_ASSIGN_OR_RAISE(auto array, MakeColumn(projection[i], i, indices));
    columns.push_back(std::move(array));
  }
  auto expected = arrow::Table::Make(MakeSchema(projection), std::move(columns));
  if (!table->Equals(*expected, /*check_metadata=*/true)) {
    return arrow::Status::Invalid("take returned unexpected schema or row values");
  }
  return arrow::Status::OK();
}

arrow::Status WriteCorpusFile(const Layout& layout, const std::filesystem::path& path) {
  ::parquet::WriterProperties::Builder props;
  props.max_row_group_length(layout.rows_per_group)
      ->data_pagesize(layout.page_size)
      ->write_batch_size(layout.write_batch);
  props.disable_dictionary()->compression(layout.compression);
  if (layout.page_index) {
    props.enable_write_page_index();
  } else {
    props.disable_write_page_index();
  }
  for (const auto& col : layout.columns) {
    if (col.dictionary) {
      props.enable_dictionary(col.name);
    }
    if (col.type->id() == arrow::Type::FIXED_SIZE_BINARY) {
      props.compression(col.name, Compression::UNCOMPRESSED);
    } else if (layout.compression == Compression::ZSTD) {
      props.compression_level(col.name, 3);
    }
  }
  if (layout.encrypted) {
    api::Properties enc;
    api::SetValue(enc, PROPERTY_WRITER_ENC_ENABLE, "true");
    api::SetValue(enc, PROPERTY_WRITER_ENC_KEY, "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=");
    api::SetValue(enc, PROPERTY_WRITER_ENC_META, kKeyMetadata);
    api::SetValue(enc, PROPERTY_WRITER_ENC_ALGORITHM, ENCRYPTION_ALGORITHM_AES_GCM_V1);
    ARROW_ASSIGN_OR_RAISE(auto encrypted, parquet::internal::convert_write_properties(
                                              std::make_shared<const api::Properties>(std::move(enc))));
    props.encryption(encrypted->file_encryption_properties()->DeepClone());
  }

  ARROW_ASSIGN_OR_RAISE(auto sink, arrow::io::FileOutputStream::Open(path.string()));
  ARROW_ASSIGN_OR_RAISE(
      auto writer, ::parquet::arrow::FileWriter::Open(*MakeSchema(layout.columns), arrow::default_memory_pool(), sink,
                                                      props.build()));
  for (int group = 0; group < layout.groups; ++group) {
    ARROW_RETURN_NOT_OK(writer->NewRowGroup(layout.rows_per_group));
    auto indices = GenerateSequentialIndices(layout.rows_per_group, group * layout.rows_per_group);
    for (size_t i = 0; i < layout.columns.size(); ++i) {
      ARROW_ASSIGN_OR_RAISE(auto array, MakeColumn(layout.columns[i], i, indices));
      ARROW_RETURN_NOT_OK(writer->WriteColumnChunk(*array));
    }
  }
  ARROW_RETURN_NOT_OK(writer->Close());
  return sink->Close();
}

std::string CorpusFilename(const Layout& layout) {
  // Bump the version when the data generator or writer changes independently of the layout.
  auto identity =
      fmt::format("v1|{}|{}|{}|{}|{}|{}|{}|{}", kSeed, layout.groups, layout.rows_per_group, layout.page_index,
                  layout.page_size, layout.write_batch, static_cast<int>(layout.compression), layout.encrypted);
  for (const auto& col : layout.columns) {
    identity += fmt::format("|{:?}|{:?}|{}|{}", col.name, col.type->ToString(), col.text_bytes, col.dictionary);
  }
  return fmt::format("{}_{:016x}.parquet", std::filesystem::path(layout.filename).stem().string(),
                     folly::hash::fnva64(identity));
}

arrow::Status EnsureCorpusFile(const Layout& layout, const std::filesystem::path& dir) {
  const auto path = dir / CorpusFilename(layout);
  if (std::filesystem::exists(path)) {
    return arrow::Status::OK();
  }
  std::filesystem::create_directories(dir);
  // Concurrent first runs must publish just one ciphertext (GCM generates fresh nonces).
  folly::File directory(dir.c_str());
  std::lock_guard lock(directory);
  if (!std::filesystem::exists(path)) {
    const auto temp = path.string() + ".tmp";
    auto cleanup = folly::makeGuard([&] {
      std::error_code ec;
      std::filesystem::remove(temp, ec);
    });
    ARROW_RETURN_NOT_OK(WriteCorpusFile(layout, temp));
    std::filesystem::rename(temp, path);
  }
  return arrow::Status::OK();
}

struct IOStats {
  int64_t talon_bytes = 0;
  int64_t talon_ops = 0;
  int64_t talon_failed = 0;
  int64_t origin_bytes = 0;
  int64_t origin_ops = 0;
  bool has_talon = false;

  void Add(const IOStats& other) {
    talon_bytes += other.talon_bytes;
    talon_ops += other.talon_ops;
    talon_failed += other.talon_failed;
    origin_bytes += other.origin_bytes;
    origin_ops += other.origin_ops;
    has_talon = has_talon || other.has_talon;
  }
};

struct Source {
  api::ColumnGroupFile file;
  std::shared_ptr<const api::Properties> props;
  std::shared_ptr<FilesystemMetrics> origin_metrics;
  std::shared_ptr<FilesystemMetrics> talon_metrics;
  std::span<const Column> projection;
  KeyRetriever key;
  parquet::Backend backend;

  void ResetMetrics() const {
    origin_metrics->Reset();
    if (talon_metrics) {
      talon_metrics->Reset();
    }
  }

  IOStats ReadStats() const {
    IOStats stats;
    stats.origin_bytes = origin_metrics->GetReadBytes();
    stats.origin_ops = origin_metrics->GetReadCount();
    if (talon_metrics) {
      stats.has_talon = true;
      stats.talon_bytes = talon_metrics->GetReadBytes();
      stats.talon_ops = talon_metrics->GetReadCount();
      stats.talon_failed = talon_metrics->GetFailedCount();
    }
    return stats;
  }

  template <typename Reader>
  arrow::Result<std::shared_ptr<FormatReader>> OpenReader() const {
    auto schema = MakeSchema(projection);
    ARROW_ASSIGN_OR_RAISE(auto metadata, FormatReader::load_metadata<Reader>(file, props, key));
    return FormatReader::create_from_metadata<Reader>(std::move(metadata), file, schema, schema->field_names(), "");
  }

  arrow::Result<std::shared_ptr<FormatReader>> Open() const {
    if (backend == parquet::Backend::Rust) {
      return OpenReader<parquet::ParquetRustFormatReader>();
    }
    return OpenReader<parquet::ParquetFormatReader>();
  }
};

arrow::Result<Source> Prepare(const Layout& layout, const std::filesystem::path& dir) {
  api::Properties properties;
  ARROW_RETURN_NOT_OK(InitTestProperties(properties));
  const auto hole_limit = GetEnvVar("PARQUET_TAKE_HOLE_SIZE_LIMIT").ValueOr("0");
  if (const auto err = api::SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_HOLE_SIZE_LIMIT, hole_limit.c_str());
      err) {
    return arrow::Status::Invalid(*err);
  }
  api::SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_RANGE_SIZE_LIMIT, "0");
  api::SetValue(properties, PROPERTY_READER_PARQUET_PREBUFFER_LAZY, "true");
  for (const auto& [env, key] : std::array<std::pair<const char*, const char*>, 6>{{
           {"PARQUET_TAKE_CREDENTIAL_ENDPOINT", PROPERTY_FS_CREDENTIAL_ENDPOINT},
           {"PARQUET_TAKE_USE_VIRTUAL_HOST", PROPERTY_FS_USE_VIRTUAL_HOST},
           {"PARQUET_TAKE_LOAD_FREQUENCY", PROPERTY_FS_LOAD_FREQUENCY},
           {"PARQUET_TAKE_TALON_NAMESPACE", PROPERTY_FS_TALON_NAMESPACE},
           {"PARQUET_TAKE_TALON_OPEN_ONLY", PROPERTY_FS_TALON_OPEN_ONLY},
           {"PARQUET_TAKE_TALON_MODE", PROPERTY_FS_TALON_MODE},
       }}) {
    if (const auto value = GetEnvVar(env); value.ok() && !value->empty()) {
      if (const auto err = api::SetValue(properties, key, value->c_str()); err) {
        return arrow::Status::Invalid(env, ": ", *err);
      }
    }
  }

  const bool remote = IsCloudEnv();
  if (!remote) {
    api::SetValue(properties, PROPERTY_FS_ROOT_PATH, dir.c_str());
  }
  auto props = std::make_shared<const api::Properties>(std::move(properties));
  ARROW_ASSIGN_OR_RAISE(auto fs, GetFileSystem(props));
  const auto filename = CorpusFilename(layout);
  std::string path = filename;
  int64_t file_size = 0;
  if (remote) {
    const auto prefix = dir.relative_path();
    path = (prefix / filename).string();
    // Move is unconditional. Prepare immutable keys once per shared prefix or isolate with PARQUET_TAKE_BENCH_DIR.
    folly::File directory(dir.c_str());
    std::lock_guard lock(directory);
    ARROW_ASSIGN_OR_RAISE(auto info, fs->GetFileInfo(path));
    if (info.type() == arrow::fs::FileType::NotFound) {
      ARROW_RETURN_NOT_OK(fs->CreateDir(prefix.string()));
      auto local = std::make_shared<arrow::fs::LocalFileSystem>();
      const auto temp = (prefix / get_data_filename(0, "tmp")).string();
      auto cleanup = folly::makeGuard([&] { (void)fs->DeleteFile(temp); });
      ARROW_RETURN_NOT_OK(arrow::fs::CopyFiles({{local, (dir / filename).string()}}, {{fs, temp}}));
      ARROW_RETURN_NOT_OK(fs->Move(temp, path));
      cleanup.dismiss();
      ARROW_ASSIGN_OR_RAISE(info, fs->GetFileInfo(path));
    }
    file_size = info.size();
  } else {
    file_size = static_cast<int64_t>(std::filesystem::file_size(dir / filename));
  }
  auto observable = std::dynamic_pointer_cast<Observable>(fs);
  if (!observable) {
    return arrow::Status::Invalid("Parquet benchmark filesystem does not expose metrics");
  }
  ARROW_ASSIGN_OR_RAISE(auto origin_metrics, observable->GetMetrics(kOriginMetricsSource));
  if (!origin_metrics) {
    return arrow::Status::Invalid("Missing origin filesystem metrics");
  }
  std::shared_ptr<FilesystemMetrics> talon_metrics;
  if (IsTalonEnv()) {
    ARROW_ASSIGN_OR_RAISE(talon_metrics, observable->GetMetrics(kTalonMetricsSource));
    if (!talon_metrics) {
      return arrow::Status::Invalid("Missing Talon filesystem metrics");
    }
  }
  ARROW_ASSIGN_OR_RAISE(auto backend, parquet::GetReaderBackend(props));
  KeyRetriever key;
  if (layout.encrypted) {
    key = [](const std::string& meta) -> std::string { return meta == kKeyMetadata ? kKey : ""; };
  }
  auto projection = std::span<const Column>(layout.columns);
  if (&layout == &kT5) {
    projection = projection.first(2);
  }
  std::unordered_map<std::string, std::string> file_props;
  if (file_size > 0 && GetEnvVar("PARQUET_TAKE_OMIT_FILE_SIZE").ValueOr("0") != "1") {
    file_props[api::kPropertyFileSize] = std::to_string(file_size);
  }
  return Source{{path, 0, layout.rows(), std::move(file_props)},
                std::move(props),
                std::move(origin_metrics),
                std::move(talon_metrics),
                projection,
                std::move(key),
                backend};
}

enum class Pattern { Random, Alt50, Block50, Rand80 };

Indices SelectRows(const Layout& layout, Pattern pattern, int64_t count) {
  // Both dense vector selections use just the first row group of the shared T2 file.
  const auto rows = pattern == Pattern::Random ? layout.rows() : layout.rows_per_group;
  if (pattern == Pattern::Alt50) {
    auto indices = GenerateSequentialIndices(count);
    for (auto& row : indices) {
      row *= 2;
    }
    return indices;
  }
  if (pattern == Pattern::Block50) {
    constexpr int block = 4096;
    Indices indices;
    indices.reserve(count);
    const auto full_blocks = rows / block;
    for (auto b : GenerateRandomIndices((count + block - 1) / block, full_blocks)) {
      const auto take = std::min<int64_t>(block, count - static_cast<int64_t>(indices.size()));
      for (int i = 0; i < take; ++i) {
        indices.push_back(b * block + i);
      }
    }
    return indices;
  }
  return GenerateRandomIndices(count, rows);
}

void Report(State& st, const IOStats& stats, int64_t rows_per_iteration, double divisor = 0.0) {
  auto avg = [&](int64_t value) {
    return divisor > 0.0 ? Counter(static_cast<double>(value) / divisor) : Counter(value, Counter::kAvgIterations);
  };
  st.counters["io_read_bytes"] = avg(stats.talon_bytes + stats.origin_bytes);
  st.counters["read_ops"] = avg(stats.talon_ops + stats.origin_ops);
  if (rows_per_iteration > 0) {
    st.counters["rows_per_sec"] = Counter(st.iterations() * rows_per_iteration, Counter::kIsRate);
  }
  if (stats.has_talon) {
    st.counters["talon_read_bytes"] = avg(stats.talon_bytes);
    st.counters["talon_read_ops"] = avg(stats.talon_ops);
    st.counters["talon_failed_ops"] = avg(stats.talon_failed);
    st.counters["origin_read_bytes"] = avg(stats.origin_bytes);
    st.counters["origin_read_ops"] = avg(stats.origin_ops);
  }
}

bool SkipWarmup() { return GetEnvVar("PARQUET_TAKE_SKIP_WARMUP").ValueOr("0") == "1"; }

arrow::Status CheckRows(TablePtr& table, const Indices& indices) {
  ::benchmark::DoNotOptimize(table);
  if (table->num_rows() != static_cast<int64_t>(indices.size())) {
    return arrow::Status::Invalid("take returned the wrong row count");
  }
  return arrow::Status::OK();
}

template <typename Take>
arrow::Status MeasureWarm(State& st, const Source& source, const Indices& indices, Take take) {
  const bool skip_warmup = SkipWarmup();
  if (!skip_warmup) {
    ARROW_ASSIGN_OR_RAISE(auto table, take());
    ARROW_RETURN_NOT_OK(Verify(table, source.projection, indices));
  }
  TablePtr last_table;
  source.ResetMetrics();
  for (auto _ : st) {
    ARROW_ASSIGN_OR_RAISE(auto table, take());
    ARROW_RETURN_NOT_OK(CheckRows(table, indices));
    if (skip_warmup) {
      last_table = std::move(table);
    }
  }
  Report(st, source.ReadStats(), indices.size());
  if (skip_warmup && last_table) {
    ARROW_RETURN_NOT_OK(Verify(last_table, source.projection, indices));
  }
  return arrow::Status::OK();
}

arrow::Status MeasureCold(State& st, const Source& source, const Indices& indices) {
  const bool skip_warmup = SkipWarmup();
  if (!skip_warmup) {
    ARROW_ASSIGN_OR_RAISE(auto reader, source.Open());
    ARROW_ASSIGN_OR_RAISE(auto table, reader->take(indices));
    ARROW_RETURN_NOT_OK(Verify(table, source.projection, indices));
  }
  IOStats total;
  TablePtr last_table;
  for (auto _ : st) {
    st.PauseTiming();
    {
      ARROW_ASSIGN_OR_RAISE(auto reader, source.Open());
      source.ResetMetrics();
      st.ResumeTiming();
      ARROW_ASSIGN_OR_RAISE(auto table, reader->take(indices));
      ARROW_RETURN_NOT_OK(CheckRows(table, indices));
      st.PauseTiming();
      total.Add(source.ReadStats());
      if (skip_warmup) {
        last_table = std::move(table);
      }
    }
    st.ResumeTiming();
  }
  Report(st, total, indices.size());
  if (skip_warmup && last_table) {
    ARROW_RETURN_NOT_OK(Verify(last_table, source.projection, indices));
  }
  return arrow::Status::OK();
}

int64_t CurrentRSS() {
#if defined(__linux__)
  // Arrow 17's GetCurrentRSS reads statm's first (virtual size) field on Linux.
  int64_t total, resident;
  if (std::ifstream("/proc/self/statm") >> total >> resident) {
    return resident * sysconf(_SC_PAGESIZE);
  }
  return 0;
#else
  return arrow::internal::GetCurrentRSS();
#endif
}

arrow::Status MeasureRetained(State& st, const Source& source) {
  constexpr int kTakes = 16;
  constexpr int kRows = 100;
  std::array<Indices, kTakes> selections;
  std::array<TablePtr, kTakes> tables;
  for (int i = 0; i < kTakes; ++i) {
    selections[i] = GenerateRandomIndices(kRows, source.file.end_index, kSeed + i);
  }
  ARROW_ASSIGN_OR_RAISE(auto reader, source.Open());
  source.ResetMetrics();
  const auto before = CurrentRSS();
  for (auto _ : st) {
    for (int i = 0; i < kTakes; ++i) {
      ARROW_ASSIGN_OR_RAISE(tables[i], reader->take(selections[i]));
      ARROW_RETURN_NOT_OK(CheckRows(tables[i], selections[i]));
    }
  }
  const auto delta = std::max<int64_t>(0, CurrentRSS() - before);
  const auto peak = GetMaxRSS();
  st.counters["live_rss_delta"] = delta;
  st.counters["peak_rss"] = peak;
  Report(st, source.ReadStats(), kTakes * kRows);
  // GetTableMemorySize sums exposed Arrow buffer lengths for 16 sequential sync takes. Rust tests check spare capacity.
  int64_t exposed_table_bytes = 0;
  for (int i = 0; i < kTakes; ++i) {
    exposed_table_bytes += GetTableMemorySize(tables[i]);
    ARROW_RETURN_NOT_OK(Verify(tables[i], source.projection, selections[i]));
  }
  st.counters["exposed_table_bytes"] = exposed_table_bytes;
  return arrow::Status::OK();
}

enum class Mode { Warm, Async, Cold, Retained, Concurrent };

arrow::Status MeasureConcurrent(State& st, const Source& source, int64_t row_count, int concurrency) {
  std::vector<Indices> selections(concurrency);
  for (int i = 0; i < concurrency; ++i) {
    selections[i] = GenerateRandomIndices(row_count, source.file.end_index, kSeed + i);
  }
  ARROW_ASSIGN_OR_RAISE(auto base_reader, source.Open());
  if (!SkipWarmup()) {
    for (int i = 0; i < concurrency; ++i) {
      ARROW_ASSIGN_OR_RAISE(auto warm, base_reader->take(selections[i]));
      ARROW_RETURN_NOT_OK(Verify(warm, source.projection, selections[i]));
    }
  }
  std::vector<std::shared_ptr<FormatReader>> readers(concurrency);
  for (int i = 0; i < concurrency; ++i) {
    ARROW_ASSIGN_OR_RAISE(readers[i], base_reader->clone_reader());
  }
  folly::CPUThreadPoolExecutor exec(concurrency);
  std::vector<double> latencies_us;
  source.ResetMetrics();
  for (auto _ : st) {
    using Clock = std::chrono::steady_clock;
    std::vector<folly::Future<arrow::Result<std::pair<TablePtr, double>>>> futures;
    futures.reserve(concurrency);
    for (int i = 0; i < concurrency; ++i) {
      const auto start = Clock::now();
      futures.push_back(
          readers[i]
              ->take_async(selections[i])
              .via(&exec)
              .thenValue([start](arrow::Result<TablePtr> res) -> arrow::Result<std::pair<TablePtr, double>> {
                ARROW_ASSIGN_OR_RAISE(auto table, std::move(res));
                const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                return std::make_pair(std::move(table), elapsed);
              }));
    }
    for (int i = 0; i < concurrency; ++i) {
      ARROW_ASSIGN_OR_RAISE(auto done, std::move(futures[i]).get());
      ARROW_RETURN_NOT_OK(CheckRows(done.first, selections[i]));
      latencies_us.push_back(done.second);
    }
  }
  const int64_t total_queries = st.iterations() * concurrency;
  st.counters["qps"] = Counter(static_cast<double>(total_queries), Counter::kIsRate);
  Report(st, source.ReadStats(), 0, static_cast<double>(total_queries));
  if (!latencies_us.empty()) {
    std::sort(latencies_us.begin(), latencies_us.end());
    auto pct = [&](double p) {
      const size_t idx =
          std::min(latencies_us.size() - 1, static_cast<size_t>(p * static_cast<double>(latencies_us.size() - 1)));
      return latencies_us[idx];
    };
    st.counters["p50_us"] = Counter(pct(0.50));
    st.counters["p99_us"] = Counter(pct(0.99));
  }
  return arrow::Status::OK();
}

// ru_maxrss is a process high-water mark. On first use, keep the corpus writer's allocations in a child.
arrow::Status PrepareRetainedCorpus(State& st, const Layout& layout, const std::filesystem::path& dir) {
  constexpr char kPrepareOnly[] = "PARQUET_TAKE_BENCH_PREPARE_ONLY";
  const auto filename = CorpusFilename(layout);
  if (GetEnvVar(kPrepareOnly).ValueOr("") == filename) {
    ARROW_RETURN_NOT_OK(EnsureCorpusFile(layout, dir));
    st.SkipWithMessage("Corpus prepared");
  } else if (!std::filesystem::exists(dir / filename)) {
    folly::Subprocess writer(
        {"/usr/bin/env", std::string(kPrepareOnly) + "=" + filename,
         ::benchmark::BenchmarkReporter::Context::executable_name, "--benchmark_filter=^" + st.name() + "/",
         "--benchmark_out=", "--benchmark_repetitions=1"},
        folly::Subprocess::Options().pipeStdout().pipeStderr());
    auto [out, err] = writer.communicate();
    auto result = writer.wait();
    if (!result.succeeded() || !std::filesystem::exists(dir / filename)) {
      return arrow::Status::IOError("Could not prepare ", filename, " (", result.str(), "): ", out, err);
    }
  }
  return arrow::Status::OK();
}

arrow::Status Run(State& st, const Layout& layout, Mode mode, Pattern pattern, int concurrency = 1) {
  std::filesystem::path dir = GetEnvVar("PARQUET_TAKE_BENCH_DIR").ValueOr("/tmp/parquet_take_corpus");
  if (mode == Mode::Retained) {
    ARROW_RETURN_NOT_OK(PrepareRetainedCorpus(st, layout, dir));
    if (st.skipped()) {
      return arrow::Status::OK();
    }
  } else {
    ARROW_RETURN_NOT_OK(EnsureCorpusFile(layout, dir));
  }
  ARROW_ASSIGN_OR_RAISE(auto source, Prepare(layout, dir));
  if (mode == Mode::Retained) {
    return MeasureRetained(st, source);
  }
  if (mode == Mode::Concurrent) {
    return MeasureConcurrent(st, source, st.range(0), concurrency);
  }
  auto indices = SelectRows(layout, pattern, st.range(0));
  if (mode == Mode::Cold) {
    return MeasureCold(st, source, indices);
  }

  ARROW_ASSIGN_OR_RAISE(auto reader, source.Open());
  if (mode == Mode::Async) {
    folly::CPUThreadPoolExecutor exec(4);
    return MeasureWarm(st, source, indices, [&] { return reader->take_async(indices).via(&exec).get(); });
  }
  return MeasureWarm(st, source, indices, [&] { return reader->take(indices); });
}

auto Register(const char* name,
              const Layout& layout,
              Mode mode = Mode::Warm,
              Pattern pattern = Pattern::Random,
              int concurrency = 1) {
  return ::benchmark::RegisterBenchmark(std::string("ParquetTakeBench/") + name,
                                        [&layout, mode, pattern, concurrency](State& st) {
                                          try {
                                            const auto status = Run(st, layout, mode, pattern, concurrency);
                                            BENCH_ASSERT_STATUS_OK(status, st);
                                          } catch (const std::exception& e) {
                                            st.SkipWithError(e.what());
                                          }
                                        })
      ->Unit(::benchmark::kMicrosecond)
      ->UseRealTime();
}

const bool registered = [] {
  Register("T1_Sync", kT1)->Arg(10)->Arg(100)->Arg(1000);
  Register("T1_Async", kT1, Mode::Async)->Arg(10)->Arg(100)->Arg(1000);
  Register("T2_Sync", kT2)->Arg(10)->Arg(100)->Arg(500);
  Register("T2_Page1M_WB128", kT2Page1MWB128)->Arg(10)->Arg(100)->Arg(500);
  Register("T2_Page64K", kT2Page64K)->Arg(10)->Arg(100)->Arg(500);
  Register("T2_Conc8", kT2, Mode::Concurrent, Pattern::Random, 8)->Arg(10)->Arg(100);
  Register("T2_Page1M_WB128_Conc8", kT2Page1MWB128, Mode::Concurrent, Pattern::Random, 8)->Arg(100);
  Register("T2_Page64K_Conc8", kT2Page64K, Mode::Concurrent, Pattern::Random, 8)->Arg(100)->Arg(500);
  Register("T2_Page64K_Conc16", kT2Page64K, Mode::Concurrent, Pattern::Random, 16)->Arg(100);
  Register("T3a_NoIndex", kT3a)->Arg(100)->Arg(1000);
  Register("T3b_NoIndex", kT3b)->Arg(100)->Arg(1000);
  Register("T3b_WithIndex", kT3bWithIndex)->Arg(100);
  Register("T4a_Alt50", kT4a, Mode::Warm, Pattern::Alt50)->Arg(125000);
  Register("T4a_Block50", kT4a, Mode::Warm, Pattern::Block50)->Arg(125000);
  Register("T4a_Rand80", kT4a, Mode::Warm, Pattern::Rand80)->Arg(200000);
  Register("T4b_Alt50", kT2, Mode::Warm, Pattern::Alt50)->Arg(12500);
  Register("T4b_Rand80", kT2, Mode::Warm, Pattern::Rand80)->Arg(20000);
  Register("T5_Cold", kT5, Mode::Cold)->Arg(10);
  Register("T5_Warm", kT5)->Arg(10);
  Register("T6_Cold", kT6, Mode::Cold)->Arg(10);
  Register("T6_Warm", kT6)->Arg(10);
  Register("T7_Sync", kT7)->Arg(10)->Arg(100);
  Register("T7_Async", kT7, Mode::Async)->Arg(100);
  Register("T8a_WithIndex", kT2, Mode::Retained)->Iterations(1);
  Register("T8b_NoIndex", kT8b, Mode::Retained)->Iterations(1);
  return true;
}();

}  // namespace
}  // namespace milvus_storage::benchmark
