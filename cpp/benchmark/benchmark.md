# Milvus Storage Benchmark

Benchmark suite for testing Milvus Storage read/write performance.

## Build

```bash
cd cpp
make build
```

The benchmark executable is located at `build/Release/benchmark/benchmark`.

## Run

```bash
# Run all benchmarks
./build/Release/benchmark/benchmark

# List the daily cases without connecting to storage
./build/Release/benchmark/benchmark --benchmark_filter='^Typical/' --benchmark_list_tests

# Multiple patterns (use | separator)
./build/Release/benchmark/benchmark --benchmark_filter="MilvusStorage_Read|MilvusStorage_Take"

# Exclude patterns (use - prefix)
./build/Release/benchmark/benchmark --benchmark_filter="-Typical/"

# Run Parquet dual-backend comparison benchmarks (select reader via TEST_ENV_PARQUET_READ_BACKEND=cpp|rust;
# pin shared read corpus writer via TEST_ENV_PARQUET_WRITE_BACKEND=cpp|rust)
TEST_ENV_PARQUET_READ_BACKEND=cpp TEST_ENV_PARQUET_WRITE_BACKEND=cpp \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/"
TEST_ENV_PARQUET_WRITE_BACKEND=rust \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/Write"
TEST_ENV_PARQUET_READ_BACKEND=rust TEST_ENV_PARQUET_WRITE_BACKEND=cpp \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/(Read|Crt)"

# Exclude Parquet dual-backend comparison benchmarks
./build/Release/benchmark/benchmark --benchmark_filter="-ParquetBackendBench/"
```

See [docs/parquet-backend-benchmark-plan.md](../../docs/parquet-backend-benchmark-plan.md) for acceptance gates, matrix design, and remote CRT instructions.

## Benchmark Files

### benchmark_format_read.cpp
**Format Layer Read Performance**

Tests read performance for different storage formats (Parquet, Vortex):

| Benchmark | Description | Args |
|-----------|-------------|------|
| `ReadFullScan` | Full table scan, read all rows and columns | format, num_threads, memory_config |
| `ReadProjection` | Column projection, read subset of columns | format, num_columns, num_threads, memory_config |
| `ReadTake` | Random access by indices | format, take_count, distribution, num_threads, memory_config |
| `TakeRouting` | Build the file routing plan for selected rows | files, selected rows, last-file distribution flag |

**Format index**: 0=Parquet, 1=Vortex

Run `./build/Release/benchmark/benchmark --benchmark_filter=TakeRouting` from `cpp`.
The benchmark measures CPU time to build a routing plan. Each file exposes 2,048 rows
starting at physical offset 19. The request selects evenly spaced rows or rows in the
last file. To compare revisions, use the same benchmark source and build settings on both.

For logical row `r`, its file number is `r / 2048` (integer division). The original
planner visits `1 + r / 2048` files for each row. The forward pass visits that many
files once for the last selected row and maps each selected row once.

### benchmark_format_write.cpp
**Format Layer Write Performance**

| Benchmark | Description | Args |
|-----------|-------------|------|
| `WriteComparison` | Write performance comparison | format, data_config, memory_config |
| `CompressionAnalysis` | Compression ratio analysis | format, data_config |

**Data config index**: 0=Small(rK rows), 1=Medium(40K rows), 2=Large(409K rows), 3=HighDim, 4=LongString

### benchmark_storage_layer.cpp
**Storage Layer End-to-End Performance (with Transaction)**

Compares MilvusStorage (Parquet/Vortex + Transaction) vs Lance Native:

| Benchmark | Description | Args |
|-----------|-------------|------|
| `MilvusStorage_WriteCommit` | Write + transaction commit | format_type, data_config |
| `MilvusStorage_WriteOnly` | Write only (no transaction) | format_type, data_config |
| `MilvusStorage_OpenRead` | Open transaction + read | format_type, data_config, num_threads |
| `MilvusStorage_Take` | Open transaction + take | format_type, take_count, num_threads |
| `MilvusStorage_MultiReader` | Multi-reader concurrency test | format_type, num_readers, thread_pool_size |
| `LanceNative_WriteCommit` | Lance write | data_config |
| `LanceNative_OpenRead` | Lance read | data_config, num_threads |
| `LanceNative_Take` | Lance take | take_count, num_threads |
| `LanceNative_MultiReader` | Lance multi-reader concurrency | num_readers, thread_pool_size |

**Format type index**: 0=Parquet, 1=Vortex, 2=Mixed(Parquet+Vortex)

**Note**: Lance benchmarks require `BUILD_LANCE_BRIDGE` enabled at compile time.

**TODO**: Lance S3 storage requires separate configuration (not using MilvusStorage's filesystem layer).

### benchmark_v2_v3.cpp
**V2 vs V3 API Performance Comparison**

Compares low-level Packed API (V2) vs high-level Reader/Writer API (V3):

| Benchmark | Description | Args |
|-----------|-------------|------|
| `V2_PackedRecordBatchReader` | Low-level PackedRecordBatchReader | data_config |
| `V2_PackedRecordBatchWriter` | Low-level PackedRecordBatchWriter | data_config |
| `V3_RecordBatchReader` | High-level Reader API (get_record_batch_reader) | data_config |
| `V3_ChunkReader` | High-level Reader API (get_chunk_reader) | data_config |
| `V3_Writer` | High-level Writer API | data_config |

### benchmark_footer_size.cpp
**Parquet Footer Size Analysis**

Measures Parquet file footer size and its percentage of total file size:

| Benchmark | Description | Args |
|-----------|-------------|------|
| `MeasureFooterSize` | Footer size measurement | num_rows, vector_dim, string_length |

Output metrics: `footer_size_bytes`, `file_size_bytes`, `footer_percentage`

### benchmark_wr.cpp
**Basic Read/Write Performance**

Simple read/write performance tests for quick validation:

| Benchmark | Description | Args |
|-----------|-------------|------|
| `WriteDefaultConfig` | Default config write | loop_times |
| `WriteSingleColumnConfig` | Single column write | loop_times, column_idx |
| `ReadFullScanDefaultConfig` | Default config full scan | loop_times |
| `ReadFullScanSingleColumnConfig` | Single column full scan | loop_times, column_idx |
| `WriteRead768dimVector` | 768-dim vector large file test | target_size, target_dim |

## Typical Benchmarks

Run this command from the repository root in Jenkins or locally.

```bash
cpp/scripts/nightly-benchmark.sh
```

The agent needs the [C++ build environment](../../README.md), Python 3 and
an existing MinIO test bucket. Supply `TEST_ENV_ADDRESS`, `TEST_ENV_BUCKET_NAME`,
`TEST_ENV_ACCESS_KEY`, `TEST_ENV_SECRET_KEY` and `TEST_ENV_REGION` through the
job environment. The defaults match the local test server on port 9000,
bucket `test-bucket` and region `us-east-1`. Set `TEST_ENV_USE_SSL=true` for HTTPS.
Jenkins manages MinIO and CPU placement. Each fixture creates and deletes its
own directory under `format_benchmark/`.

The script builds Release with tests and ASAN disabled. It requests FIU, JNI
and Python bindings off and records the actual values in `system-info.txt`
because a reused CMake cache can retain earlier settings.
The script discovers `^Typical/` cases once with `--benchmark_list_tests`
and saves the list in `registrations.txt`. Add or remove cases in C++ only.
An empty or duplicate registration list fails the job. Each of the three
rounds runs the non-RSS cases together and each `OpenManyFormatReadersRSS_*`
case in its own process. Each process must return its assigned cases exactly
once, with valid timings and no errors or skips. For workloads that emit
`expected_rows`, the script also validates rows per iteration and throughput.
The script ignores `CUSTOM_SEGMENT_PATH` and uses repeatable synthetic inputs.

### Jenkins artifacts

Archive `benchmark-results/` from the repository root, including on failure.
Each round produces one log and one JSON file with the first process's
context and all records in registration order. The directory also contains
build and system information, the registration list and summaries showing
median latency, throughput and reader memory. Real-time CV is the sample
standard deviation divided by the mean. A CV above 10% produces a warning.

`summary.feishu.json` contains `commit`, `build`, `status` and plain-text `lines`.
The first line summarizes the run. On success, the remaining lines show the
baseline commit when available and the full name, median latency, signed
change and CV of each case. A failed run produces a short notice. The sender
checks the build and commit and supplies its own recipients and links.

The first successful run saves `last-success.json`. A reused workspace compares
the next run with this file. For a clean workspace, set `BENCHMARK_BASELINE`
to the absolute path of a previous successful `summary.json` outside the output
directory. Only matching cases are compared. New cases have no previous time,
and retired cases do not block a run. Positive latency changes indicate a
slowdown. Failed runs leave the last successful baseline intact.
HTML and Feishu mark changes under 1% in magnitude with ⚪, decreases of at
least 1% with 🟢 and increases of at least 1% with 🔴. Cases without a baseline
show `—` in HTML and `无基线` in Feishu.

### Daily cases

The following workloads currently run for both Parquet and Vortex.

| Case under `Typical/` | Workload per format | Cases per format |
|---|---|---:|
| `MilvusStorage_Write` | Write and commit a transaction | 1 |
| `MilvusStorage_Read` | Open and scan with a 1- or 8-thread pool | 2 |
| `MilvusStorage_Take` | Take 1,000 random rows with one thread | 1 |
| `ReadProjection` | Read one column with an 8-thread pool | 1 |
| `MilvusStorage_MultiReader` | 16 concurrent readers sharing an 8-thread pool | 1 |
| `OpenManyFormatReadersRSS` | Open 10,000 readers sharing one metadata object | 1 |
| `CrtReader/ConcurrentOpenRead` | 16 readers, one chunk each, CRT off and on | 2 |
| `CrtReader/ConcurrentOpenTake` | 16 readers, three rows each, CRT off and on | 2 |

Compare `real_time` for latency and `rss_reader_delta` for reader memory.
Run a fresh process for each memory sample. With `--benchmark_repetitions`,
the allocator can reuse memory from earlier repetitions and reduce the
observed RSS increase. `peak_memory` is the process-wide high-water mark.

The CRT cases require remote storage. Their names encode `format` (0 for
Parquet, 1 for Vortex) and `crt` (0 for off, 1 for on). Both modes use the
same synchronous Reader calls and time the read after opening and warming
up the readers. For local files, run the following subset from `cpp/`.

```bash
TEST_ENV_STORAGE_TYPE=local ./build/Release/benchmark/benchmark \
  --benchmark_filter='^Typical/(MilvusStorage_|ReadProjection_|OpenManyFormatReadersRSS_)'
```

Run V2/V3 and Lance Native comparisons separately with
`--benchmark_filter='^(V2V3BenchFixture/|StorageLayerFixture/LanceNative_)'`.
