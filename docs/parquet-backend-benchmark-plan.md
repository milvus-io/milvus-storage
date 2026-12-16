# Parquet Dual-Backend Performance Benchmark Plan

## 1. Goal and Acceptance Gates

This document defines the benchmark methodology, workload matrix, and baseline results for comparing Rust and C++ readers and writers independently on V3 Parquet workloads.

Before switching the default backend, every compared workload must meet these gates:

| Dimension | Pass Gate (`rust` vs `cpp` median) | Follow-Up Action if Violated |
|---|---|---|
| Correctness | 0 failed iterations, 0 `error_occurred`, exact row-count match | Mark run `inconclusive` and fix before re-measuring |
| Wall-clock latency | No worse than `+5%` outside run-to-run spread | Profile with `sample` or `perf` and document or fix limiter |
| I/O amplification (`read_ops`, `write_ops`, `io_read_bytes`) | Equal or fewer origin operations on identical files | Inspect `PrebufferedReader` coalescing or footer prefetch path |
| Process peak RSS (`ru_maxrss`, fresh process per case) | No worse than `+10%` on write, equal or lower on read | Profile allocator arenas and intermediate buffers |
| Storage footprint (`file_size`, `footer_size`) | `file_size` within `+2%`, `footer_size` bounded without page indexes | Inspect writer properties and metadata payload |

**Noise-floor rule:** When the gap between `cpp` and `rust` medians is smaller than the larger side's min-to-max spread across interleaved trials, classify the result as `no measurable difference`.

---

## 2. Methodology and Workload Matrix

### 2.1 Controlled Variables

- **Build:** Single Release binary (`cpp/build/Release/benchmark/benchmark`), compiled with `-O3`, Rust `--release`, `WITH_ASAN=OFF`, `WITH_BENCHMARK=ON`.
- **Corpus:** Default synthetic dataset of 40,960 rows (`id: int64`, `name: utf8` 1 to 128 B, `value: float64`, `vector: fixed_size_binary(512)` 128-dim float32) split into scalar and vector column groups (`id,name,value;vector`). Set `CUSTOM_SEGMENT_PATH` to run against a real Milvus segment.
- **File isolation:** Read benchmarks set `TEST_ENV_PARQUET_WRITE_BACKEND=cpp` by default so both readers scan byte-identical files. Run a second pass with `TEST_ENV_PARQUET_WRITE_BACKEND=rust` to check cross-written layouts.
- **Process and scheduling isolation:** Launch one fresh process per case per trial (for clean `ru_maxrss`) and interleave backends (`cpp`, `rust`, `cpp`, `rust`, ...) across at least 5 trials.

### 2.2 Workload Suite

| Category | Benchmark Filter | Coverage | Key Counters |
|---|---|---|---|
| Write (mixed FSB + scalar) | `ParquetBackendBench/WriteComparison` | V3 `Writer` throughput, IOPS, file and footer size | `real_time`, `throughput`, `file_size`, `footer_size`, `write_ops`, `peak_memory` |
| Write (high-dim ZSTD levels) | `CompressionBench/Write/(0\|1)/iterations:3` | 100k rows, 768-dim uncompressed FSB + ZSTD-3/5 text | `real_time`, `file_MiB` |
| Write (footer overhead) | `FooterSizeFixture/MeasureFooterSize/10000/768/128/iterations:1` | Multi-row-group footer size and ratio | `footer_size`, `file_size`, `footer_percentage` |
| Read (sync full scan) | `ParquetBackendBench/ReadFullScan_(1T\|4T)` | `PackedRecordBatchReader` 1T and 4T scan | `real_time`, `throughput`, `read_ops`, `io_read_bytes`, `peak_memory` |
| Read (column projection) | `ParquetBackendBench/ReadProjection_(2col\|4col)_1T` | 2-col scalar and 4-col full projection | `real_time`, `throughput`, `read_ops`, `io_read_bytes`, `peak_memory` |
| Read (sync random take) | `ParquetBackendBench/ReadTake_(100\|1000)_1T` | Random row `take` (100 and 1000 rows, 1T) | `real_time`, `read_ops`, `io_read_bytes`, `peak_memory` |
| Read (async take + cache) | `ParquetBackendBench/ReadTakeAsync_100_4T_Cache(Off\|On)` | `take_async` (`FollyArrowExecutor` vs `TOKIO_RT`), metadata cache off/on | `real_time`, `read_ops`, `io_read_bytes`, `peak_memory` |
| Read (encrypted AES-256-GCM) | `ParquetBackendBench/ReadEncrypted_AES256_1T` | Full scan with 32-byte `AES_GCM_V1` key retriever | `real_time`, `throughput`, `read_ops`, `peak_memory` |
| Read (remote S3 CRT) | `ParquetBackendBench/CrtConcurrentOpen(Take\|Read)_512R` | High-concurrency S3 CRT async path (`TEST_ENV_STORAGE_TYPE=remote`) | `wall_ms`, `open_wall_ms`, `read_wall_ms`, `peak_threads` |

### 2.3 Running the Suite

Run the named `ParquetBackendBench/` cases directly through the compiled Google Benchmark binary (from `cpp/`), switching readers via `TEST_ENV_PARQUET_READ_BACKEND` and selecting writers via `TEST_ENV_PARQUET_WRITE_BACKEND`:

```bash
# Compare C++ and Rust reads on C++ files and run the C++ write baseline
TEST_ENV_PARQUET_READ_BACKEND=cpp TEST_ENV_PARQUET_WRITE_BACKEND=cpp \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/" --benchmark_min_time=0.3s

TEST_ENV_PARQUET_WRITE_BACKEND=rust \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/Write" --benchmark_min_time=0.3s
TEST_ENV_PARQUET_READ_BACKEND=rust TEST_ENV_PARQUET_WRITE_BACKEND=cpp \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/(Read|Crt)" --benchmark_min_time=0.3s

# Run local-only cases (exclude remote S3 CRT cases)
TEST_ENV_PARQUET_READ_BACKEND=rust TEST_ENV_PARQUET_WRITE_BACKEND=cpp \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/Read" --benchmark_min_time=0.3s

# Run remote S3 CRT cases (requires TEST_ENV_STORAGE_TYPE=remote and cloud env vars)
TEST_ENV_PARQUET_READ_BACKEND=rust TEST_ENV_PARQUET_WRITE_BACKEND=cpp \
  ./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/Crt" --benchmark_min_time=1x

# Exclude ParquetBackendBench cases when running other suites
./build/Release/benchmark/benchmark --benchmark_filter="-ParquetBackendBench/"
```

For clean per-case `ru_maxrss` and noise-floor comparisons, run each case in a fresh process interleaved across `cpp` and `rust` with `--benchmark_out=<file>.json --benchmark_out_format=json`.

---

## 3. Baseline Results

All baselines below were collected on macOS arm64 (10 cores, Release build, `TEST_ENV_PARQUET_WRITE_BACKEND=cpp`, 5 interleaved fresh-process trials per backend, 0 errors).

### 3.1 Local Storage: Write Throughput and File/Footer Footprint (`--benchmark_min_time=0.3s`)

| Case | `cpp` median [min-max] | `rust` median [min-max] | Delta | Peak RSS (`cpp` -> `rust`) | I/O ops | File / Footer Size (`cpp` -> `rust`) | Verdict |
|---|---:|---:|---:|---|---|---|---|
| WriteComparison (40k, 128d FSB) | 12.43 ms [11.70-13.04] | 9.61 ms [9.42-17.73] | -22.7% | 85.0 -> 88.3 MB (+4%) | 3.0 -> 3.0 | 22.94 -> 22.90 MB (-0.14%); footer 5.52 -> 5.97 KB (+8.10%) | no measurable difference |
| CompressionBench zstd3 (100k, 768d) | 113.13 ms [111.24-123.51] | 107.20 ms [104.65-111.71] | -5.2% | — | — | 318.86 -> 317.85 MB (-0.32%) | no measurable difference |
| CompressionBench zstd5 (100k, 768d) | 119.77 ms [118.49-121.60] | 118.05 ms [112.20-119.27] | -1.4% | — | — | 318.86 -> 317.85 MB (-0.32%) | no measurable difference |
| FooterSize (10k, 768d) | 15.26 ms [14.58-16.32] | 14.53 ms [13.82-15.83] | -4.8% | — | — | 30.45 -> 30.40 MB (-0.15%); footer 18.28 -> 14.22 KB (-22.20%) | no measurable difference |

Across all 4 write workloads, Rust produces slightly smaller files (`-0.14%` to `-0.32%`), keeps `footer_size` bounded (22% smaller on multi-row-group string/vector files due to `parquet-rs`'s 64 B statistics truncation), and matches or improves write latency within `+4%` peak RSS.

### 3.2 Local Storage: End-to-End Read and Write (`ParquetBackendBench/(Write|Read)`, `--benchmark_min_time=0.3s`)

| Case | `cpp` median [min-max] | `rust` median [min-max] | Delta | Peak RSS (`cpp` -> `rust`) | I/O ops | Verdict |
|---|---:|---:|---:|---|---|---|
| WriteComparison (40k, 128d FSB) | 14.41 ms [13.56-17.01] | 13.00 ms [12.54-13.47] | -9.8% | 83.0 -> 88.2 MB (+6%) | 3.0 -> 3.0 | no measurable difference |
| ReadFullScan 1T | 8.49 ms [8.32-9.69] | 6.51 ms [6.43-7.05] | -23.3% | 185.4 -> 135.3 MB (-27%) | 6.0 -> 6.0 | faster |
| ReadFullScan 4T | 7.30 ms [6.88-7.85] | 5.63 ms [5.56-5.90] | -22.9% | 175.4 -> 130.3 MB (-26%) | 9.0 -> 9.0 | faster |
| ReadProjection 2 cols 1T | 3.59 ms [3.56-3.62] | 3.34 ms [3.32-3.34] | -7.0% | 93.7 -> 89.1 MB (-5%) | 4.0 -> 4.0 | faster |
| ReadProjection 4 cols 1T | 8.76 ms [7.96-9.95] | 6.55 ms [6.38-6.97] | -25.2% | 183.4 -> 133.5 MB (-27%) | 6.0 -> 6.0 | faster |
| ReadTake 100 random 1T | 8.08 ms [7.80-9.26] | 6.52 ms [6.17-10.46] | -19.3% | 183.2 -> 131.3 MB (-28%) | 6.0 -> 6.0 | no measurable difference |
| ReadTake 1000 random 1T | 8.73 ms [8.30-9.25] | 6.37 ms [6.35-7.54] | -27.0% | 184.1 -> 133.0 MB (-28%) | 6.0 -> 6.0 | faster |
| ReadTakeAsync 100 4T cache_off | 3.98 ms [3.92-4.35] | 3.38 ms [3.21-3.63] | -15.1% | 134.2 -> 142.0 MB (+6%) | 8.0 -> 8.0 | faster |
| ReadTakeAsync 100 4T cache_on | 4.18 ms [4.01-4.39] | 3.40 ms [3.26-3.49] | -18.8% | 135.1 -> 139.9 MB (+4%) | 7.0 -> 7.0 | faster |
| ReadEncrypted AES256 1T | 11.32 ms [11.16-11.56] | 10.02 ms [9.95-10.07] | -11.4% | 185.3 -> 139.3 MB (-25%) | 21.0 -> 21.0 | faster |

Gate-by-gate assessment on local storage:
- **Correctness, wall-clock latency, and I/O ops:** 10/10 cases pass. Rust reads are 7.0% to 27.0% faster, origin I/O counts match identically on every cell, and metadata caching (`cache_on`) eliminates 1 footer read per iteration (`8.0` -> `7.0`) on both backends.
- **Peak RSS:** 8/10 cases pass (`WriteComparison` `+4%` to `+6%` within the `+10%` write gate; full scan, projection, sync take, and encrypted scan `-5%` to `-28%`). The two `ReadTakeAsync` cells are `+6%` (`134.2` -> `142.0 MB`) and `+4%` (`135.1` -> `139.9 MB`), exceeding the `<= 0%` read RSS target due to fixed Tokio worker thread stacks/arenas in the small 40k-row corpus. Re-verify `ReadTakeAsync` RSS on production-scale segments (Section 4) before changing defaults.
- **Storage footprint:** 4/4 write workloads in Section 3.1 pass (`-0.14%` to `-0.32%` file size; bounded footer size).

### 3.3 Remote Object Storage (S3 CRT, `s3_use_crt=true`)

**Low-RTT latency and byte-level parity (Aliyun OSS Hangzhou, 30 trials):**

| Case | `cpp` median [min-max] | `rust` median [min-max] | Delta | I/O ops | `io_read_bytes` (`cpp` -> `rust`) |
|---|---:|---:|---:|---|---|
| ReadFullScan 4T | 6554.52 ms [3962.37-9206.61] | 6963.71 ms [4325.13-9377.74] | +6.2% | 9.0 -> 9.0 | 22.936 MB -> 22.936 MB |
| ReadTakeAsync 100 4T cache_off | 3439.39 ms [2825.53-5197.21] | 3399.80 ms [2776.20-3781.58] | -1.2% | 8.0 -> 8.0 | 23.261 MB -> 23.261 MB |
| ReadEncrypted AES256 1T | 3858.30 ms [3411.66-4702.25] | 3777.21 ms [3323.49-4126.68] | -2.1% | 21.0 -> 21.0 | 23.517 MB -> 22.955 MB |

**Full 7-case I/O and RSS check (AWS S3 `us-west-2`, 70 trials over public WAN):**

| Case | `cpp` median [min-max] | `rust` median [min-max] | Peak RSS (`cpp` -> `rust`) | S3 I/O ops | Verdict |
|---|---:|---:|---|---|---|
| WriteComparison (40k, 128d FSB) | 6516.25 ms [6421.38-8632.06] | 7347.27 ms [6404.04-21780.98] | 113.7 -> 117.4 MB (+3%) | 5.0 -> 5.0 | no measurable difference |
| ReadFullScan 4T | 7899.48 ms [6048.17-12879.89] | 15629.47 ms [8407.49-73825.02] | 178.3 -> 168.4 MB (-6%) | 9.0 -> 9.0 | no measurable difference |
| ReadProjection 2 cols 1T | 2338.39 ms [2130.52-10266.72] | 2268.27 ms [2064.34-2747.30] | 127.2 -> 122.5 MB (-4%) | 4.0 -> 4.0 | no measurable difference |
| ReadTake 100 random 1T | 8929.10 ms [6758.63-16157.95] | 8436.26 ms [6974.89-20462.27] | 217.5 -> 165.8 MB (-24%) | 6.0 -> 6.0 | no measurable difference |
| ReadTakeAsync 100 4T cache_off | 5148.38 ms [4593.95-6196.05] | 7615.94 ms [5318.14-8789.19] | 169.0 -> 171.4 MB (+1%) | 8.0 -> 8.0 | no measurable difference |
| ReadTakeAsync 100 4T cache_on | 8974.19 ms [6552.78-16607.42] | 9899.32 ms [5118.52-46258.40] | 165.2 -> 172.2 MB (+4%) | 7.0 -> 7.0 | no measurable difference |
| ReadEncrypted AES256 1T | 10383.32 ms [9540.69-28976.79] | 13788.34 ms [9557.47-22068.30] | 220.9 -> 172.6 MB (-22%) | 21.0 -> 21.0 | no measurable difference |

Summary on object storage:
- **Zero I/O amplification:** Origin operation counts match identically across every case (`5`, `9`, `4`, `6`, `8`, `7`, `21`), and `io_read_bytes` is identical or lower on Rust.
- **Memory advantage carries over:** Peak RSS stays 22% to 24% lower on `ReadTake` and `ReadEncrypted`, and within `+1%` to `+4%` on write and async take.
- **Latency parity:** Cross-Pacific AWS S3 wall time is dominated by public WAN jitter; on low-RTT Aliyun OSS CRT, medians converge to `-2.1%` to `+6.2%` with overlapping ranges.

---

## 4. Remaining Checks Before Changing the Default Backend

Run the following on a Linux host inside the same cloud region / VPC as object storage before flipping the default from `cpp` to `rust`:

1. **In-region S3/OSS full suite:** Re-run `--benchmark_filter="ParquetBackendBench/"` (including `CrtConcurrentOpenTake_512R` and `CrtConcurrentOpenRead_512R`) with low-jitter VPC network latency.
2. **Production-scale segments:** Point `CUSTOM_SEGMENT_PATH` at real Milvus segments (100k to 1M rows, 768-dim vectors, nullable strings) and run `--benchmark_filter="ParquetBackendBench/"` with both `TEST_ENV_PARQUET_WRITE_BACKEND=cpp` and `rust`.
