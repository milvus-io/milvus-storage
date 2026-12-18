# Parquet 迁移至 Rust（Phase 1）实施方案

## 1. 背景与目标

当前 `milvus-storage` 的多格式存储架构中，Vortex 与 Lance 均已通过统一的 Rust Bridge（`cpp/src/format/bridge/rust/`）接入，共享同一套 `TOKIO_RT` 异步运行时与 `loon_filesystem_*` C-FFI 文件系统层，而 Parquet 仍依赖 C++ Arrow `libparquet`（17.0.0）。

Phase 1 为 V3 Format 层增加可选的 Rust Parquet 后端（`parquet-rs` 59.x，当前 `Cargo.lock` 锁定为 `59.3.2`）。同一构建同时提供 C++ 和 Rust 实现，由每个 reader 或 writer 的运行时属性选择。

### 1.1 后端选择与兼容范围

V3 读写分别使用 `reader.parquet.backend` 和 `writer.parquet.backend`。两项都只接受 `cpp` 和 `rust`，默认均为 `cpp`。调用方在创建读写实例前确定各自的后端。同一份 Properties 可同时供读写使用，后端选择无需写入文件或 manifest。

| 场景 | 默认或显式 `cpp` | 显式 `rust` |
|---|---|---|
| 明文读写 | 现有 C++ 路径 | Rust 路径；配置了 key retriever 也可读明文 |
| 加密写入 | 支持 `AES_GCM_V1`、`AES_GCM_CTR_V1` 和 16、24、32 字节密钥 | 支持 `AES_GCM_V1` 和 16、32 字节密钥；在创建输出流前报告不支持的算法或长度 |
| 加密读取 | 保留上述算法与密钥长度的历史文件读取能力 | 按文件加密元数据校验算法，按 key retriever 返回的原始字节校验密钥长度（支持 16、32 字节 `AES_GCM_V1`）。CTR 和 24 字节密钥分别返回明确错误，不自动切换到 C++ |
| 异步读取 | 现有 Arrow/Folly 执行路径，保留 `FollyArrowExecutor` | 在共享 `TOKIO_RT` 上执行 open / range / take，通过回调完成 `folly::Promise` |

选择范围包括 V3 `ParquetFormat`（分派至 `ParquetFileWriter` / `ParquetRustFileWriter` 与 `ParquetFormatReader` / `ParquetRustFormatReader`）、Iceberg 的 Parquet 数据文件及 positional delete 文件、DeltaLake 和 Paimon 中实际使用 Parquet 的分支。V2 packed writer 的 `WriterProperties` 重载、`FileRowGroupReader`、`PreparedParquetFile`、`PackedFileMetadata` 继续使用 C++。Phase 1 构建保留 `arrow/*:parquet = True`。

## 2. 总体架构

```mermaid
flowchart LR
    W["V3 writer / Properties"] --> WB{"writer.parquet.backend"}
    WB -->|cpp 默认| CW["C++ Parquet writer"]
    WB -->|rust| RW["Rust Parquet writer"]
    V2["V2 packed writer"] --> CW
    Ext["Iceberg / DeltaLake / Paimon 的 Parquet 文件"] --> RB
    R["V3 Parquet reader"] --> RB{"reader.parquet.backend"}
    RB -->|cpp 默认| CR["C++ reader / Arrow + Folly"]
    RB -->|rust| RR["Rust reader / Tokio"]
    RW --> FS["现有 C++ filesystem / loon_filesystem_*"]
    RR --> FS
```

读端在元数据缓存查询前解析后端，缓存命中、异步调用和 clone 均沿用所选实现。写端在创建输出流前完成选择与加密校验。Rust 复用 Vortex / Lance 的 filesystem bridge，分片写入与未知文件大小的处理见 §3。Rust 写端将 `"lz4"` 映射为落盘编码 `Compression::LZ4_RAW` 以兼容 C++，读端兼容 `LZ4` 与 `LZ4_RAW`。

---

## 3. 分步骤详细设计与改动清单

### Step 1：后端配置、Filesystem C-FFI 与加密校验边界

> **设计原则**：新增 C-FFI 函数仅供内部 Rust Bridge 静态链接调用（仿照现有 `loon_filesystem_reader_control_talon` 模式），不修改公开 `ffi_exports*.map` C ABI。

#### 1.1 新增内部 `extern "C"` 接口（2 个）

涉及文件：
- `cpp/src/ffi/filesystem_c.cpp`
- `cpp/src/format/bridge/rust/src/filesystem/filesystem_c.rs`

```cpp
// 1. 从已打开的 RandomAccessFile 句柄同步获取文件大小（复用已打开文件句柄）
extern "C" LoonFFIResult loon_filesystem_reader_get_size(
    FileSystemReaderHandle handle,
    uint64_t* out_size);

// 2. 从已打开的 RandomAccessFile 句柄异步获取文件大小
//    若底层实现了 NonBlockingRandomAccessFile，调用 GetSizeAsync() 并回调返回；
//    否则返回 LOON_NOT_SUPPORT，由 Rust 侧回退 spawn_blocking(loon_filesystem_reader_get_size)
typedef void (*LoonFileSystemGetSizeAsyncCallback)(
    void* user_data, LoonFFIResult result, uint64_t file_size);

extern "C" LoonFFIResult loon_filesystem_reader_get_size_async(
    FileSystemReaderHandle handle,
    LoonFileSystemGetSizeAsyncCallback callback,
    void* user_data);
```

实现要点：
- 写端直接复用现有 `loon_filesystem_open_writer`（分片上传大小统一通过 `fs.multi_part_upload_size` 在文件系统配置层处理）；本地父目录创建（`IsLocalFileSystem` → `CreateDir`）由共享内部工具 `parquet_common.{h,cpp}` 提供，`ParquetFileWriter` 与 `ParquetRustFileWriter` 均复用。
- `loon_filesystem_reader_get_size_async` 的闭包在调用 Rust 回调前释放自己的 `std::shared_ptr<RandomAccessFile>`。等待回调结果的 Tokio 任务在此期间持有 `Arc<ReaderHandle>`，因此 CRT 回调线程不会释放最后一个 reader 引用。
- `loon_filesystem_writer_write` 在 `size == 0` 时返回 `LOON_INVALID_ARGS`，`filesystem_c::FilesystemWriter::write` 对空切片直接返回 `Ok(0)`。

#### 1.2 属性注册与加密校验边界

- 在 `properties.h`、`properties.cpp` 中注册 `reader.parquet.backend` 和 `writer.parquet.backend`，沿用现有 Properties / FFI 键值入口。在 V3 创建路径统一解析，向后端传递确定的选择。
- 公共 `PROPERTY_WRITER_ENC_ALGORITHM` 枚举保留两种算法。`DecodeBase64EncryptionKey` 继续校验标准 padded Base64，解码后接受 16、24、32 字节。FFI reader 的 key retriever 也使用该解码函数。公共属性及 `ffi_c.h` 文档分别列出两个后端的支持范围。
- Rust writer 在启用加密时校验算法和解码后的密钥长度。Rust reader 从文件读取算法并校验每次回调取得的原始密钥。报错指明后端以及不支持的算法或长度，不输出密钥内容。明文读取无需取密钥。

---

### Step 2：Rust Parquet Bridge 实现

#### 2.1 Cargo 依赖更新

修改 `cpp/src/format/bridge/rust/Cargo.toml`（复用 `Cargo.lock` 中 `delta_kernel` 已锁定的 59.3.2，原生支持 AES-128 & AES-256）：
```toml
parquet = { version = "59.0.0", features = ["arrow", "async", "encryption"] }
parquet-arrow-array = { package = "arrow-array", version = "59.0.0", features = ["ffi"] }
parquet-arrow-schema = { package = "arrow-schema", version = "59.0.0" }
```

#### 2.2 模块文件布局（`cpp/src/format/bridge/rust/`）

```text
cpp/src/format/bridge/rust/
├── include/parquet/
│   └── parquet_bridge.h          # 新增：C++ 薄封装 + extern "C" 异步与 KeyRetriever 声明
└── src/
    ├── lib.rs                    # 修改：注册 parquet 模块 + cxx::bridge parquet_ffi
    └── parquet/
        ├── parquet_bridge.cpp    # 新增：CXX 桥接实现
        ├── parquet_io.rs         # 新增：AsyncFileReader + PrebufferConfig + coalesce_ranges
        ├── parquet_encryption.rs # 新增：二进制安全 KeyRetriever C 回调
        ├── parquet_writer_impl.rs# 新增：RustParquetWriter 封装
        └── parquet_reader_impl.rs# 新增：RustParquetMetadata / RustParquetReader / PrebufferedReader
```

> `cpp/src/format/bridge/rust/CMakeLists.txt` 使用 `file(GLOB_RECURSE CPP_SOURCE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")`，新增 `src/parquet/parquet_bridge.cpp` 会自动编入 `prsbridge`；`lib.rs` 已在 `corrosion_add_cxxbridge` 中，无需修改 `CMakeLists.txt`。

#### 2.3 `parquet_io.rs` 核心设计

1. **`PrebufferConfig` 与 Range Coalescing**：
   - 默认值单一归属 C++ `ResolveParquetCacheOptions(properties)`（基于 Arrow `default_arrow_reader_properties().cache_options()` 解析 `0` 哨兵为 8 KiB / 32 MiB 并校验 `range > hole`），Rust `PrebufferConfig::new(hole, range, lazy)` 直接接收并校验正数 `range > hole`。
   - `coalesce_ranges` 对请求区间排序并合并相邻间隔 `<= hole_limit` 且总长 `<= range_limit` 的区间：
     - `lazy == false`（eager）：`PrebufferedReader::prepare` 在解码前即通过 `try_join_all` 并发预取全部跨 row group 合并后的 range；
     - `lazy == true`（默认）：`PrebufferedReader::prepare` 仅做跨 row group 合并规划不发起 I/O，解码到每个 row group 时在 `get_byte_ranges` 内对该 row group 缺失的合并 range 通过 `try_join_all` 并发发起读取（对齐 Arrow C++ `ReadRangeCache::LazyImpl::WaitFor`），并缓存跨 row group 合并后的 buffer 供后续 row group 零 I/O 复用；
     - 通过 `Bytes::slice` 零拷贝按原始顺序还原返回 `Vec<Bytes>`。

2. **`FilesystemParquetReader`（实现 `parquet::arrow::async_reader::AsyncFileReader`）**：
   - 底层异步字节读取直接复用 `crate::filesystem_object_store::read_object_store_async_via_ffi`，仅在不支持原生异步或 `loon_filesystem_reader_get_size_async` 返回 `LOON_NOT_SUPPORT` 时回退 `TOKIO_RT.spawn_blocking`；获取文件大小时直接提交 `loon_filesystem_reader_get_size_async` 回调而不额外包裹 `spawn_blocking`。
   - `disable_talon_before_open` 打开时，取得文件句柄后、获取文件大小或读取 footer 前即调用 `loon_filesystem_reader_control_talon(reader, false)`，并使用返回的异步读取能力。普通数据文件沿用 footer 读完后切换的时机。
   - **Single-IO Footer 读取状态机**：
     1. 若 `file_size == 0`，先异步获取文件大小（优先 `loon_filesystem_reader_get_size_async`，不支持时回退 `TOKIO_RT.spawn_blocking(loon_filesystem_reader_get_size)`）。
     2. 校验 `file_size >= 8`，否则返回非法 Parquet 文件错误。
     3. 计算首读窗口 `read_len`：
        - 若 `footer_size >= 8 && footer_size <= file_size`，`read_len = footer_size`；
        - 否则 `read_len = file_size.min(64 * 1024)`（对齐 Arrow 默认 64 KiB 尾部预读）。
     4. 一次异步读取 `[file_size - read_len, file_size)` 得到 `suffix`，检查末尾 4 字节魔数：
        - **`PAR1`**：解析 4 字节 `metadata_len`：
          - 校验 `metadata_len + 8 <= file_size`（防止溢出）；
          - 若 `metadata_len + 8 <= suffix.len()` → 直接在内存解码，**仅 1 次 GET I/O**；
          - 若 `metadata_len + 8 > suffix.len()` → 仅补读缺失的前半段 `[file_size - 8 - metadata_len, file_size - suffix.len())` 并拼接解析（共 **2 次 GET I/O**）；
          - 若解析后无加密元数据，即使配置了 `key_retriever` 也直接明文打开（保留 `plaintext_files_allowed` 语义）；若为 plaintext-footer 加密文件则附带 `FileDecryptionProperties` 解码。
        - **`PARE`**：加密 footer 模式。未配置 `key_retriever` 直接报错；配置了 `key_retriever` 时通过 `ParquetMetaDataReader::new().with_decryption_properties(...)` 解密解析；对两种 footer 形式都按加密元数据识别并拒绝 `AES_GCM_CTR_V1`，保留可诊断的错误。
        - 其他魔数 → 返回无效 Parquet 文件错误。
     5. **Footer 解析完成后立即调用 `disable_talon()`**：调用 `loon_filesystem_reader_control_talon(reader, false)` 并刷新 `supports_async`，保证后续 data 阶段遵循 `fs.talon.open_only`。
     6. 按调用方的 column / offset index 策略加载 Page Index。footer 和 Page Index 使用同一个 `ParquetMetaDataReader`，共享解密属性和元数据选项。
   - **历史 Footer 兼容边界（`parquet-rs` 59 上游限制）**：
     - 含非 UTF-8 二进制 KV metadata value 的 C++ 历史文件会被 `parquet-rs` Thrift UTF-8 校验拒绝；
     - 0-based `i16` row-group ordinal 最多容纳 32,768 个 row group（最大合法 ordinal 为 32,767），第 32,769 个 row group 起在 `parquet-rs` 59 中会触发 `i16` 溢出（写端在大规模切分时同样受此上限约束）。
     - 读取这类文件时使用 `reader.parquet.backend=cpp`。如需写入超出上述限制的文件，使用 `writer.parquet.backend=cpp`。

3. **`filesystem_c::FilesystemWriter`（实现 `std::io::Write`）**：
   - 构造时通过 `filesystem_c::FilesystemWriter::open(fs, path)` 直接调用 `loon_filesystem_open_writer` 打开输出流，供 `ArrowWriter<FilesystemWriter>` 直接使用。原始 writer 句柄和打开、写入、刷新、关闭、释放的 Rust FFI 声明均封装在 `filesystem_c` 模块内。
   - `write` 按底层写入成功返回的字节数原子累加 `bytes_written()`。`flush()` 和 `close()` 分别委托给底层的刷新和关闭操作。
   - 第一次显式关闭调用原生 `close` 并释放句柄。重复关闭返回第一次关闭的结果。只有显式关闭成功才返回可提交的文件元数据。中途放弃时，`FilesystemWriter::drop` 会 best-effort 调用底层 `Abort()` 后再释放句柄，在不支持或中止失败的存储后端上目标路径仍可能留下未被 manifest 引用的未完成文件。

#### 2.4 `parquet_encryption.rs` 核心设计

- 二进制安全 `KeyRetriever` C 回调（支持包含 `\0` 的原始密钥）：
  ```cpp
  enum ParquetKeyStatus : int32_t {
      kKeyOk = 0, kKeyFailed = 1, kKeyTimedOut = 2, kKeyPermissionDenied = 3, kKeyNotFound = 4
  };
  using ParquetKeyRetrieverFn = int32_t (*)(
      void* ctx,
      const uint8_t* key_meta, size_t key_meta_len,
      uint8_t** out_key, size_t* out_key_len);
  using ParquetKeyFreeFn = void (*)(uint8_t* key, size_t key_len);
  using ParquetKeyCtxDropFn = void (*)(void* ctx);
  ```
- `CKeyRetriever`（实现 `parquet::encryption::decrypt::KeyRetriever + Send + Sync`）：
  - 空 metadata 使用 `(nullptr, 0)`。回调返回固定状态码，Rust 将超时、权限不足和密钥不存在映射为固定错误消息。其他失败、未知状态码及成功但密钥指针为空均返回通用取钥失败。每次回调结束后调用一次 `free(key, key_len)`，允许空指针。
  - 校验密钥长度必须为 `16` 或 `32` 字节，否则返回明确错误（错误信息中绝不包含密钥原文）。

#### 2.5 `parquet_writer_impl.rs` 核心设计

- `ParquetWriterConfig`：`compression`、`compression_level`、`enable_dictionary`、`dictionary_page_size_limit`（默认 64 KiB）、`enc_enable`、`enc_algorithm`、`enc_key`、`enc_meta`。
- Schema 导入时完整保留 `PARQUET:field_id`、`ARROW:schema` 等全部 field / schema metadata。
- `WriterProperties` 配置：
  - 禁用自动行数及字节数上限（由 C++ 外层显式控制 row group 边界）；
  - `set_dictionary_page_size_limit(config.dictionary_page_size_limit)`；
  - 文件级压缩使用 C++ writer 解析后的 codec 和级别。`"lz4"` 写为 `Compression::LZ4_RAW`（`parquet-rs` 不带 LZ4 level 参数），显式 `"uncompressed"` 沿用 C++ 的 ZSTD 3 回退。逐列覆盖优先于文件级配置；
  - 逐列规则：
    - 顶层 `DataType::FixedSizeBinary(_)` → `Compression::UNCOMPRESSED` + `EnabledStatistics::None`；
    - 顶层 `DataType::Binary` → `EnabledStatistics::None`；
  - 统计与索引：`EnabledStatistics::Chunk`、`set_offset_index_disabled(true)`；两项上游默认参数与 Arrow C++ 17 存在细微差异（`parquet-rs` 默认 `statistics_truncate_length = Some(64)`、`data_page_row_count_limit = 20_000`）；对 Parquet 规范无直接逻辑类型的 `Timestamp(Second)`、`Time32(Second)`、`Date64`，按 `parquet-rs` 原生方式写入（通过 `ARROW:schema` 保留类型），不做 C++ 侧的毫秒 / `Date32` 强转。注意 Arrow C++ 17 默认 reader 读取这类 Rust 写入列时会按整数类型（`int64` / `int32`）解码，直接通过 Storage API 写入这些类型并用默认 C++ reader 读取时需留意该差异；
  - 加密配置：启用时构建 `FileEncryptionProperties::builder(enc_key)`（仅在 `enc_meta` 非空时调用 `.with_footer_key_metadata(enc_meta)`；统一加密，`AES_GCM_V1`，16B/32B）。
- 写入与关闭流程：
  - `write_batch(in_schema, in_array)`：通过 Arrow C Data Interface 导入 `RecordBatch` 写入 `ArrowWriter::write`；
  - `flush_row_group()`：调用 `ArrowWriter::flush()` 生成精确的一个物理 row group；
  - `append_kv_metadata(key, value)`：写入 footer KV metadata（Rust 写端要求 key/value 为合法 UTF-8，且 `ARROW:schema` 为 `parquet-rs` 自动生成的 Arrow schema 元数据保留）；
  - `tell()`：返回 Parquet 已写出的逻辑字节数，包含尚在输出缓冲区的字节；
  - `close()`：完成最后一个 row group 后记录逻辑位置，调用 `writer.finish()` 写出 footer 并刷新输出缓冲区，再取底层累计字节数作为文件大小。两者之差为 footer 大小（关闭 Page Index 写入）。底层流关闭成功后返回两个大小。

#### 2.6 `parquet_reader_impl.rs` 核心设计

- **`RustParquetMetadata`**（不可变 `Arc<ArrowReaderMetadata>`，供 C++ `RustParquetMetadataHandle` 及 `FormatReaderMetadataCache` 跨 reader 共享）：
  - 提供 `cache_size()`（`ParquetMetaData::memory_size()`）、`export_schema()`、`get_kv_metadata()`、`num_row_groups()`、`num_leaf_columns()`、`row_group_stats()`、`row_group_compressed_size(rg_idx, leaf_col_indices)`、`row_group_uncompressed_sizes(rg_idx)`、`clone_metadata()`。
- **`RustParquetReader`**（文件级无状态句柄，仅持有可克隆的 `FilesystemParquetReader` 与 `Arc<ArrowReaderMetadata>`）：
  - 打开接口：`open_parquet_reader`（同步）、`open_parquet_reader_async`（异步）、`open_parquet_reader_with_metadata`（明文缓存命中 / `clone_reader` 零 footer I/O 复用，打开后立即关闭 Talon）。
  - 统一读原语：`read_row_groups`（同步）与 `read_row_groups_async`（异步），共用 `read_row_groups_impl`。每次请求临时构造 `PrebufferedReader` 与 `ParquetRecordBatchStreamBuilder`，强制 `.with_batch_size(usize::MAX)`，确保每个 row group 产出完整单个 `RecordBatch`（满足 `ColumnGroupReaderImpl::read_chunks_from_files` 要求单个 chunk 不跨 batch 的约束），解码后经 Arrow C Stream 返回给 C++。行号区间切片（`read_with_range` / `read_with_range_async`）与按行抽样（`take` / `take_async`）均在 C++ `ParquetRustFormatReader` 中基于该原语完成。
  - **投影列序重排**：`resolve_projection_by_root_indices` 使用 `ProjectionMask::roots(...)` 解析顶层投影列（含嵌套 Struct/List/Map 叶列），并计算 `output_permutation`。当请求列乱序或重复时通过零拷贝 `reorder_batch` 还原为调用方 `needed_columns` 顺序；若已是严格递增文件顺序则跳过重排。
  - **同步/异步安全边界**：同步入口 `block_on_parquet` 拒绝从 Tokio worker 线程内重入调用；异步入口 `spawn_parquet_async` 用 `AssertUnwindSafe(...).catch_unwind()` 捕获 panic 并通过 C 回调完成 `folly::Promise`。

---

### Step 3：V3 写端独立拆分与后端选择

将 C++ 与 Rust Parquet 写端解耦为独立的 `FormatWriter` 实现：
- `parquet_writer.{h,cpp}` 中的 `ParquetFileWriter` 保持纯 C++ 实现（无 Rust bridge 状态），保留两个 `ParquetFileWriter::Make` 签名以兼容 V2 packed 路径。
- 新增 `parquet_rust_writer.{h,cpp}` 中的 `ParquetRustFileWriter`（头文件仅前向声明 `RustWriterBridge`），按 Step 2.5 配置打开 Rust writer，并用 `WriteBatch` / `FlushRowGroup` 保持物理 row group 边界，关闭时用返回的 `{file_size, footer_size}` 构建 `api::ColumnGroupFile`。
- 两者共用 `cpp/src/format/parquet/parquet_common.{h,cpp}` 中的属性转换、codec 校验、本地父目录创建与 `cached_batches_` / `DEFAULT_MAX_ROW_GROUP_SIZE` 行组切分辅助逻辑。
- `ParquetFormat::make_writer` 根据 `parquet::GetWriterBackend(properties)` 分派至 `ParquetRustFileWriter::Make` 或 `ParquetFileWriter::Make`。

### Step 4：V3 读端独立拆分与元数据缓存

将 C++ 与 Rust Parquet 读端解耦为独立的 `FormatReader` 实现：
- `parquet_format_reader.{h,cpp}` 中的 `ParquetFormatReader` 保持纯 C++ 实现（无 Rust 状态），`MetaTrait::Payload` 仅持有 `::parquet::FileMetaData`。
- 新增 `parquet_rust_format_reader.{h,cpp}` 中的 `ParquetRustFormatReader`（头文件仅前向声明 `RustParquetMetadataHandle` / `RustReaderBridge`），满足 `FormatReaderWithAsyncMetadata<ParquetRustFormatReader>`，`MetaTrait::Payload` 仅持有 `RustParquetMetadataHandle`。同步与异步 open、chunk / range / take、列投影、统计信息 / Bloom Filter、row group 大小查询及 clone 均独立实现，共用 `parquet_common.{h,cpp}` 中的行组元信息反序列化、叶列索引展开、区间切片与 `ParquetChunkBloomFilter` 等无状态辅助逻辑。两个类均支持 `disable_talon_before_open`。
- `ParquetFormat::make_reader`（返回 `arrow::Result<std::shared_ptr<FormatReader>>`）与 `MetadataCache::dispatch(..., properties)` 在创建 reader 或访问缓存前校验并按 `parquet::GetReaderBackend(properties)` 分派至 `ParquetRustFormatReader` 或 `ParquetFormatReader`。由于两者为不同 C++ 类型，`MetadataCache::get<ParquetFormatReader>()` 与 `MetadataCache::get<ParquetRustFormatReader>()` 按类型天然隔离；非法 `reader.parquet.backend` 值在访问缓存前即返回 `Status::Invalid`。
- Iceberg、DeltaLake、Paimon 外层缓存为单一类型，继续通过 `BackendCacheKeySuffix(properties)` 隔离两个后端的外层缓存键，并在各自 `MetaTrait::Payload` 中以 `std::variant` 分别持有 `ParquetFormatReader::MetaTrait::MetadataPtr` 或 `ParquetRustFormatReader::MetaTrait::MetadataPtr`。

### Step 5：外部表接入与执行模型文档

Iceberg 将底层 reader 抽象为 `std::shared_ptr<FormatReader>`，并在数据文件、`MetaTrait` 与 `ReadPositionalDeleteFile()` 中统一按 `parquet::GetReaderBackend(properties)` 分派至 `ParquetRustFormatReader` 或 `ParquetFormatReader`（positional delete 文件设置 `disable_talon_before_open = true`，投影 `file_path`、`pos` 并执行路径过滤与行号删除）。DeltaLake 和 Paimon 的 Parquet 分支同样持有 `std::shared_ptr<FormatReader>`，并在 `load_metadata`、`create_from_metadata` 与 `clone_reader` 中保持同一后端分派。

更新 `docs/async-read-design.md`，分别说明 C++ 的 Arrow/Folly 调度和 Rust 的 Tokio 调度。C++ 后端继续使用 `FollyArrowExecutor` 及其现有测试。

---

## 4. PR 与 review 里程碑

每个里程碑实现并完成本阶段验证后暂停 review，获确认后进入下一阶段。实施中遇到未确定的设计问题时先暂停讨论。

| 里程碑 | 交付范围 | 独立验收 |
|---|---|---|
| **PR 1 配置与 Rust I/O 基础** | 注册 backend，保留公共加密校验，补齐两个内部 filesystem 接口，启用 Cargo features，实现 Rust I/O 和加密辅助模块。在对应 Rust 入口交付前，显式请求该入口返回未实现错误 | 属性测试覆盖缺省、四种读写组合和非法值；默认 C++ 加密用例继续通过；Rust 单测覆盖 range 合并、footer hint、计数写入、算法及密钥长度；C++ 编译和现有 UT 通过 |
| **PR 2 V3 writer** | 接入 Rust writer，保留默认 C++ writer 和 V2 packed 路径，逐后端验证 writer 配置 | 运行 file writer、FFI、API 和 Python 写读测试。默认和显式 C++ 保留原加密组合；Rust 写入支持的文件可由 C++ 读取；分别验证 Rust 写 CTR 和 24 字节密钥在打开流前失败 |
| **PR 3 reader 与外部表** | 接入 Rust 同步/异步 reader，隔离元数据缓存，将选择贯穿外部表与 Iceberg positional deletes | 运行 format reader、cache、column groups、外部表及 Python E2E。验证历史加密文件、双向互操作、跨后端缓存隔离与两套执行器语义，详见 §5 |
| **PR 4 文档、CI 与性能对比** | 完成双后端配置与异步文档，在同一构建显式切换后端对比性能 | Linux / macOS、Python wheel、JNI 及全量 CI 通过；按后端归档 §5 的 benchmark 结果，复核默认 C++ 回归 |

### 4.1 性能基线摘要

完整测试方法、验收门禁与分环境原始数据统一维护在 [parquet-backend-benchmark-plan.md](parquet-backend-benchmark-plan.md)（运行方式：`./build/Release/benchmark/benchmark --benchmark_filter="ParquetBackendBench/"`，排除方式：`--benchmark_filter="-ParquetBackendBench/"`）。

- **本地存储（macOS arm64，5 轮独立进程交替运行）**：Rust 读性能整体快 7.0% 到 27.0%，写耗时在噪声范围内（-9.8%），所有场景源端 I/O 次数完全一致（延迟、写 RSS 与 I/O 门禁全部通过）；峰值读 RSS 在全列 / 多列 / 加密读低 25% 到 28%，`ReadTakeAsync`（4T）略高于 C++（+6% / +4%，详见 benchmark 文档分项评估）。
- **远程对象存储（S3 CRT，阿里云 OSS 杭州与 AWS S3 `us-west-2`）**：所有场景源端 I/O 次数与 C++ 完全一致，`io_read_bytes` 持平或更小，低 RTT 阿里云 OSS 上 3 项关键读场景延迟基本持平（-2.1% 到 +6.2%）。

---

## 5. 测试与验收方案

### 5.1 已有用例与双后端覆盖

- `cpp/test/ffi/writer_encryption_test.cpp` 和 `tests/integration/write_read/test_encryption.py` 保留 C++ 原有成功用例，包括含 NUL 的二进制密钥、24 字节密钥和 CTR。覆盖省略 backend 与显式 `cpp`，在 Rust 实现接入后加上 Rust 专属的正反例。
- `cpp/test/format/format_reader_test.cpp` 保留 C++ 的 caller executor 解码、InlineExecutor 拒绝、open continuation、executor rejection 及异步 metadata 加载测试。Rust 单独验证 Tokio 上的 open / 解码、future 错误传播及调用方通过 `.via(&executor)` 调度 continuation。
- 在 `format_reader_cache_test.cpp` 让同一文件共享缓存并交替及并发使用两个后端，通过实际 metadata 类型或加载次数验证每个后端各自加载、同后端可复用。覆盖 sync / async、lazy、clone 和包含 Parquet metadata 的外部表缓存。

### 5.2 必须新增的专项测试

1. **Rust 单元测试（`cargo test`）**：
   - `coalesce_ranges`：验证 `hole_size_limit` / `range_size_limit` 合并、拆分、溢出与 `range_size_limit <= hole_size_limit` 报错；
   - `Single-IO footer`：精准 hint（1 次 I/O）、偏小 hint（2 次 I/O）、无 hint（64 KiB 预读）、畸形/溢出 `footer_length`；
   - 投影列序重排：逆序投影、嵌套 `Struct` / `List` / `Map` 叶列展开、不存在列名报错；
   - `LZ4` 压缩往返，以及 `FixedSizeBinary` 无压缩 + 无统计信息、`Binary` 无统计信息验证。
2. **C++ ↔ Rust 双向互操作与加密测试**：
   - Rust 写 → C++ `::parquet::ParquetFileReader` 读 & C++ 写 → Rust `ParquetRustFormatReader` 读：覆盖全数据类型、全压缩格式（`uncompressed` / `snappy` / `gzip` / `lz4` / `zstd` / `brotli`）、`PARQUET:field_id` / `ARROW:schema` 保留、0 行空文件；
   - `AES_GCM_V1` + 16B / 32B（含 `\0` 二进制密钥）读写往返及 C++/Rust 互通；
   - `key_retriever != nullptr` 读取明文 Parquet 文件成功（`plaintext_files_allowed`）；
   - 分别用 C++ 生成两份兼容性样本：`AES_GCM_V1` + 24B、`AES_GCM_CTR_V1` + 16B。对同一文件用默认或显式 C++ 读取均成功；用 Rust 读取分别得到长度错误和算法错误。读端覆盖 plaintext footer 和 encrypted footer，不依赖 writer 属性判定文件算法。
   - 对上述两种配置分别创建 Rust 加密 writer，验证报错时未创建输出对象。所有错误均不包含密钥原文。
3. **非功能与性能回归**：
   - **Talon `open_only`**：验证普通文件在 footer 阶段走 Talon、data 阶段关闭 Talon。Iceberg positional delete 文件的 footer 和数据字节读取均走 origin，未知文件大小沿用现有 `GetSizeAsync` 语义。
   - **S3 CRT 异步 I/O**：验证 `ParquetFooterFastPathUsesCrtReadAtAsyncInto`、`ParquetOpenAsyncGetsMissingFileSizeAsynchronously`、`ParquetByteTasksProgressWhileEarlierReadsArePending` 全通过；
   - **外部表回归**：`deltalake_*`、`iceberg_*`（含 positional delete）、`paimon_*` 测试全通过；
   - **Benchmark 基线对比**：在相同数据和存储配置下，对比 `cpp`、`rust` 及迁移前 C++ 基线。运行 `benchmark_format_read`、`benchmark_format_write`、`benchmark_crt_reader`、`benchmark_compression_levels`、`benchmark_footer_size` ，记录吞吐、IOPS 与内存峰值。

---

## 6. 风险与应对

| 风险点 | 影响 | 缓解措施 |
|---|---|---|
| `ColumnGroupReaderImpl` 要求单个 chunk 不跨 `RecordBatch` | 若 `parquet-rs` 按默认 1024 行切 batch 会触发 `Invalid slice of record batchs` | 所有读 builder 强制设置 `.with_batch_size(usize::MAX)`，确保每个 row group 产出完整单个 `RecordBatch` |
| `PARQUET:field_id` 或 `ExtensionType` 跨 C Data Interface 丢失 | Schema evolution 或下游类型断言失败 | 导出 Schema 时不剥离 metadata（区别于 Vortex）；在 PR 2 / PR 3 中补充显式元数据往返断言 |
| `parquet-rs` `ProjectionMask` 输出列顺序固定为文件 Schema 顺序 | 与调用方 `needed_columns` 顺序不一致导致列错位 | Rust 桥接层记录 `output_permutation`，对输出 `RecordBatch` 零拷贝 `reorder_batch` 重排列序 |
| Linux manylinux / JNI Docker 构建下 `ring` 链接或符号可见性冲突 | Python wheel / JNI fat jar 构建失败 | PR 1 阶段即验证 `WITH_PYTHON_BINDING=ON` 与 `WITH_JNI=ON` 构建产物 |

---

## 7. 后续 Phase 2 展望（不在本次实施范围内）

Phase 1 交付双后端，默认 C++ 继续承担历史加密文件兼容与 V2 packed 读写。若后续计划退役 C++，需另行评审历史 CTR / AES-192 文件的读取或迁移方案、V2 packed 依赖与默认值切换。届时再评估移除 C++ Parquet reader / writer、`FollyArrowExecutor` 和构建中的 `libparquet` 依赖。
