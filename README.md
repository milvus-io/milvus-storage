# Milvus Storage

A high-performance columnar storage engine built on Apache Arrow, designed for vector databases and analytical workloads.

[![C++ CI](https://github.com/milvus-io/milvus-storage/actions/workflows/cpp-ci.yml/badge.svg)](https://github.com/milvus-io/milvus-storage/actions/workflows/cpp-ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## Architecture

```
┌───────────────────────────────────────────────────────────────┬─────────────┐
│                       Application Layer                       │ Filesystem  │
│                   (Python / Java / Rust / C++)                │ FFI (C ABI) │
└───────────────────────────────────────────────────────────────┴──────┬──────┘
                                      │                                │
                                      ▼                                │
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FFI Layer (extern "C")                              │
│                    (Cross-language bindings via C ABI)                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │                                │
                          ┌───────────┴───────────┐                    │
                          ▼                       ▼                    │
┌─────────────────────────────────────┐ ┌─────────────────────────────────────┐
│            Writer API               │ │            Reader API               │
│  ┌───────────────────────────────┐  │ │  ┌───────────────────────────────┐  │
│  │    Column Group Policy        │  │ │  │   RecordBatchReader (Scan)    │  │
│  │  (Single/Schema/Size Based)   │  │ │  │   ChunkReader (Random Access) │  │
│  └───────────────────────────────┘  │ │  │   Take (Row Indices)          │  │
└─────────────────────────────────────┘ └─────────────────────────────────────┘
                          │                       │                    │
                          └───────────┬───────────┘                    │
                                      ▼                                │
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Transaction Layer                                 │
│         (Manifest Versioning / Conflict Resolution / Delta Logs)            │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │                                │
                          ┌───────────┴───────────┐                    │
                          ▼                       ▼                    │
┌─────────────────────────────────────┐ ┌─────────────────────────────────────┐
│       Column Group Writer           │ │        Column Group Reader          │
│  ┌───────────────────────────────┐  │ │  ┌───────────────────────────────┐  │
│  │  Buffer Management            │  │ │  │  Chunk Management             │  │
│  │  Row Group Sizing             │  │ │  │  Column Projection            │  │
│  │  File Rolling                 │  │ │  │  Predicate Pushdown           │  │
│  └───────────────────────────────┘  │ │  └───────────────────────────────┘  │
└─────────────────────────────────────┘ └─────────────────────────────────────┘
                          │                       │                    │
                          └───────────┬───────────┘                    │
                                      ▼                                │
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Format Layer                                     │
│    ┌─────────────┐      ┌─────────────┐      ┌───────────────────────────┐ │
│    │   Parquet   │      │   Vortex    │      │  Read-Only Table Formats  │ │
│    └─────────────┘      └─────────────┘      └───────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │                                │
                                      ▼                                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Filesystem Layer                                   │
│  ┌─────┐ ┌──────┐ ┌─────┐ ┌──────┐ ┌───────┐ ┌────────┐ ┌────────┐ ┌─────┐  │
│  │Local│ │AWS S3│ │ GCS │ │Azure │ │Aliyun │ │Tencent │ │ Huawei │ │ TOS │  │
│  └─────┘ └──────┘ └─────┘ └──────┘ └───────┘ └────────┘ └────────┘ └─────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Features

- **Column Group Storage** - Organize columns into groups for optimal I/O and compression
- **Multi-Format Support** - Parquet (primary) and Vortex, with read-only table support for Lance, Iceberg, Paimon, and Delta Lake
- **Transaction Support** - ACID-like semantics with manifest versioning and conflict resolution
- **Cloud Native** - Built-in support for major cloud storage providers
- **Multi-Language SDKs** - Python, Java/Scala, Rust, and C++ bindings
- **Encryption & Compression** - Data-at-rest encryption and configurable compression

## Cloud Storage Support

| Provider | Status |
|----------|--------|
| AWS S3 | Supported (including S3-compatible: MinIO, Cloudflare R2, [RustFS](https://github.com/rustfs/rustfs)) |
| Google Cloud Storage | Supported |
| Azure Blob Storage | Supported |
| Aliyun OSS | Supported |
| Tencent COS | Supported |
| Huawei Cloud OBS | Supported |
| Volcengine TOS | Supported |

Set `fs.storage_type=remote` and configure `fs.cloud_provider`, `fs.address`, `fs.bucket_name`, and provider-specific settings such as `fs.region`. Use `fs.use_ssl=true` for HTTPS. An external source uses `extfs.<name>.*` with the same property suffixes. The `scheme://endpoint/bucket/key` URI selects the source by endpoint and bucket, and `fs.*` selects the filesystem where exploration writes its manifest.

- **Access Keys and IAM** - Authenticate directly with static access keys or the runtime's cloud identity.
- **Cross-Account Access** - Access storage in another account or project through native role assumption or service account impersonation.
- **Credential Broker** - A broker provides short-lived credentials using its own cloud identity or a configured target identity.

### Remote I/O

The S3 filesystem uses the AWS Common Runtime (CRT) by default for asynchronous object reads and supported uploads. CRT fetches the byte ranges requested by readers and handles parallel part transfers and retries for multipart uploads. GCS uploads use the S3 SDK.

### Talon

Talon routes remote reads through a shared block cache so readers can reuse data fetched from object storage. If a Talon read fails, Storage can retry it against the origin.

To enable Talon on a remote filesystem, set `fs.talon.coordinator` to the coordinator's `host:port` address and set `fs.talon.mode=1` for full read routing. Use `fs.talon.mode=2` to route only small read requests through Talon.

## Language SDKs

| Language | Status | Notes |
|----------|--------|-------|
| C++ | Primary | Core implementation |
| Python | Supported | FFI bindings with PyArrow integration |
| Java/Scala | Supported | JNI bindings |

## Development

### Prerequisites

- CMake >= 3.20.0
- C++20 compiler (GCC 10+, Clang 10+, Apple Clang 12+)
- Conan >= 2.0
- Rust 1.95.0 (`rustup toolchain install 1.95.0 --profile minimal`)


### Manifest compatibility

Use matching C/C++ headers and libraries. Rebuild clients when upgrading.
Manifest v8 adds optional VOE groups under `_voe/`. A v7 writer drops these
groups on rewrite, so readers need to support fallback to column data.
Data updates leave VOE groups unchanged. Writers that change covered data
must explicitly drop or replace the affected VOE fields in the same transaction.

### Build from Source (C++)

```bash
git clone https://github.com/milvus-io/milvus-storage.git
cd milvus-storage/cpp

# Initialize Conan default profile (required for Conan 2.x)
conan profile detect --force

# Setup Conan remote artifactory
conan remote add default-conan-local2 https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local2

# Build
make build

# Test
make test

# Test with MinIO, RustFS, and Azurite
make test-all

# Run benchmarks
./build/Release/benchmark/benchmark --benchmark_filter="Typical/"
```

### Integration Tests (Python)

```bash
# Build C++ library for Python FFI
cd cpp && make python-lib && cd ..

# Install Python FFI package
cd python && pip install -e ".[dev]" && cd ..

# Install test dependencies
pip install -r tests/requirements.txt

# Run integration tests
(cd tests && pytest integration/ -v)

# Run stress tests (quick validation)
(cd tests && pytest stress/ --stress-scale=0.01 -v)
```

See [docs/integration-test-design.md](docs/integration-test-design.md) for test design details.

#### Build Options

| Option | Description |
|--------|-------------|
| `BUILD_TYPE=Debug/Release` | Build type |
| `RUSTUP_TOOLCHAIN` | Rust toolchain for the C++ build, defaults to `1.95.0` |
| `USE_JNI=True` | Java JNI bindings |
| `USE_PYTHON_BINDING=True` | Python bindings |
| `WITH_COMPILER=<c>` | Compiler toolchain override for the whole build, e.g. `gcc-15` or `clang-19` |

`make build` enables ASan by default. Set `USE_ASAN=False` when building Python or Java bindings. The `python-lib` and `java-lib` targets disable ASan automatically.

##### Building with a different compiler

`make build` builds with whatever compiler `conan profile detect` finds by default. To build the whole project with a specific compiler, install it and select it once with `WITH_COMPILER`:

```bash
make WITH_COMPILER=gcc-15
make WITH_COMPILER=clang-19
```

When switching between compilers, run `make clean` first so the existing `build/` object files (built by the previous toolchain) do not mix with the new one.

`WITH_COMPILER` accepts `gcc-<major>` on Linux and `clang-<major>` on Linux (`llvm@<major>` via Homebrew on macOS). `cpp/scripts/select_compiler.sh` resolves it into the Conan compiler settings and CMake compiler executables, so both the dependency graph and the C++ core compile with the requested toolchain. It is a no-op when unset, preserving the default toolchain. The compiler matrix exercised by the manual C++ compatibility build workflow covers gcc 11-16 and clang 15, 16, 17, 19, 21, 22, 23, plus clang 18 on macOS (the CI default); that workflow selects compilers through its own profile mechanism rather than `WITH_COMPILER`.

## Quick Start

See [python/tests/test_write_read.py](python/tests/test_write_read.py) for Python usage examples.

For comprehensive integration tests, see [tests/integration/](tests/integration/).

For benchmarks, see [cpp/benchmark/benchmark.md](cpp/benchmark/benchmark.md) and [docs/multi-format-benchmark-design.md](docs/multi-format-benchmark-design.md).

### External Tables

Use `ExternalTable.explore` to write a manifest referencing existing files or table fragments. Read it with `ExternalTable.read_manifest` using the same filesystem properties. Once the file row ranges are ready, convert `manifest.column_groups` with `ColumnGroups.from_list()` and pass the result, a PyArrow schema, and the filesystem properties to `Reader` to access the data in place.

| Format | API Value | Source |
|--------|-----------|--------|
| Parquet | `parquet` | Directory of data files |
| Vortex | `vortex` | Directory of data files |
| Lance | `lance-table` | Dataset root |
| Apache Iceberg | `iceberg-table` | Table metadata JSON file |
| Apache Paimon | `paimon-table` | Table root |
| Delta Lake | `deltalake-table` | Table root containing `_delta_log` |

Set `reader.exttable.snapshot_id` during exploration to select a Lance, Iceberg, Paimon, or Delta Lake snapshot. The default `-1` selects the current snapshot. Delta Lake version `0` selects the first commit. See the [Delta Lake reader details](cpp/src/format/deltalake/README.md).

For reads, omit the key or use `-1` to keep the manifest selection. Lance zero also preserves it. Positive Lance versions and all nonnegative Delta versions override the recorded version for that read. Set an override only after verifying that the stored files can be reused in that snapshot. Keep reader properties separate from Explore inputs. Iceberg and Paimon keep their physical plans.

For Parquet and Vortex, use `ExternalTable.get_file_info` to resolve row counts and set each file's row range before reading. See [external table integration examples](tests/integration/external_table/).

### Code Style

```bash
make fix-format
make fix-tidy
```

## Contributing

Contributions are welcome. Please ensure code follows the project style and tests pass.

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
