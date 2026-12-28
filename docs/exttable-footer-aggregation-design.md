# 外部表 Footer 聚合设计规范（v2：Format / MetadataCache 原生方案）

**状态**：设计评审中（Manifest v11 / 原始 `footer_bytes` 聚合 / `MetaTrait` + `MetadataCache` 原生集成）
**范围**：`milvus-storage`（基线 `953f0b5f`）与 `milvus-io/milvus`（基线 `master@636119a`），关联 `docs/parquet-rust-migration-plan.md`

---

## 1. 背景、问题与设计原则

### 1.1 问题
对象存储上的外部表（裸 Parquet、Iceberg、Delta Lake、Paimon）常包含数百至数万个数据文件。QueryNode / IndexNode 冷打开外部 Segment 时，每个文件通常触发 1 次 `HEAD` 与 1 到 2 次尾部 `GET`，千文件即产生 2,000 到 3,000 次 RPC，推高尾延迟与请求费用。

### 1.2 核心方案：Segment 级原始 Footer Bytes 聚合
DataNode 为外部 Segment 写持久化 Segment Manifest 时，将同 `ColumnGroup` 引用的外部数据文件**原始末尾 Footer 字节**聚合写入外层 Parquet 容器 `{SegmentManifestBasePath}/_metadata/footers-{uuid}.parquet`（主存储 `fs.*`），并在 Manifest v11 的 `ColumnGroup.footer_bundles` 中登记分片描述符 `{path, file_size, min_path, max_path}`。

### 1.3 架构原则（原生分层，零跨层污染）
1. **职责归位，绝不越界**：
   - **`FileSystem` 层（0 改动）**：只负责纯字节读写，不引入任何 footer 代理或缓存语义。
   - **数据结构与任务层（0 运行态字段污染）**：`ColumnGroupFile` 与 `TakeTask` 不添加任何 `prefetched_footer` 运行态成员；`reader.cpp` 无需做跨组预取透传。
   - **格式层（`Format` / `MetaTrait`）**：Footer 编解码是文件格式原生职责。每种支持 bundle 的格式只需提供两个纯能力：写端提取原始 `footer_bytes`，读端 `MetaTrait::load_metadata_from_footer(...)` 纯内存构造标准 `MetadataPtr`（不侵入 `open()` / `open_async()` 状态机）。
   - **元数据缓存层（`MetadataCache`）**：唯一编排中心。统一负责「查热缓存 -> miss 时按需懒加载 bundle（singleflight 1 次 GET，取走即移出）-> 调 `MetaTrait::load_metadata_from_footer` -> 未命中/失败自动回退原生 `MetaTrait::load_metadata{,_async}` -> 写入热缓存」。
2. **容器格式彻底通用**：容器只存 3 列 `(path, file_size, footer_bytes)`，其中 `footer_bytes` 统一定义为文件末尾 `[file_size - N, file_size)` 的原始字节拷贝，不绑定 Thrift，天然面向多格式扩展。
3. **聚合落点选在 Segment Manifest 阶段**：
   - DataCoord `exploreExternalFiles` 使用临时目录并在终态由 `cleanupExploreTempForJob` 整前缀清理，持久化 bundle 必须落入 `SegmentManifestBasePath/_metadata/`；
   - DataNode `organizeSegments` 对未变更老 Segment 保留 `keptSegmentIDs` 零触碰不重建包，Segment Drop 后随 DataCoord GC `RemoveWithPrefix` 自动回收；
   - 不改动现有裸 Parquet Explore 阶段的行数探测语义。

### 1.4 端到端数据流

```mermaid
sequenceDiagram
    participant DN as DataNode (PR 2)
    participant B as FooterBundleBuilder
    participant EXT as 外部存储 (extfs.*)
    participant FS as 主存储 (fs.*)
    participant CGR as ColumnGroupReader / LazyReader
    participant MC as MetadataCache (per-Reader)
    participant MT as FormatReader::MetaTrait

    DN->>B: loon_exttable_build_footer_bundle(base_path, cgs, props)
    B->>EXT: 按文件格式提取原始末尾 footer_bytes (并发窗口尾读)
    EXT-->>B: [file_size - N, file_size) 原始字节
    B->>FS: 写 _metadata/footers-{uuid}.parquet 并 Close()
    B-->>DN: 返回更新后的 ColumnGroups (含 footer_bundles)
    DN->>FS: Commit Manifest v11

    CGR->>MC: load_metadata / load_metadata_async(column_group, file, props, kr)
    MC->>MC: 1. 查 FormatReaderMetadataCache 热缓存
    Note over MC: 命中热缓存则直接返回 (0 I/O)
    MC->>FS: 2. miss 且命中 footer_bundles 区间 -> Singleflight 0 HEAD + 1 GET 读 bundle
    FS-->>MC: 整包拆入 FooterBundleShard，按 file.path 取出并立即移除 (消费即移出)
    MC->>MT: 3. load_metadata_from_footer(file, FooterBytes, props, kr) (纯内存 0 I/O)
    MT-->>MC: 标准 MetadataPtr (或失败时回退原生 load_metadata{,_async})
    MC-->>CGR: 写入热缓存并返回 MetadataPtr
    CGR->>MT: create_from_metadata(metadata, ...) (0 HEAD, 0 Footer GET)
```

---

## 2. 格式支持范围与扩展模型

通过 C++20 Concept `FormatReaderWithFooterBundle<ReaderT>` 自动识别支持 `MetaTrait::load_metadata_from_footer` 的格式，框架本身与具体格式解耦：

| ColumnGroup 格式 | PR 1 写端（提取 `footer_bytes`） | PR 1 读端（`load_metadata_from_footer`） | 备注 |
|---|---|---|---|
| `parquet` | **一期启用**：尾读末 64 KiB，校验 `"PAR1"`（跳过 `"PARE"`），拷贝精确末 `len + 8` 字节；发布后回填 `kPropertyFileSize` / `kPropertyFooterSize` | **一期启用**：纯内存解码并校验非加密明文 `FileMetaData` -> `FromParquetSchema` + `row_group_infos` 构造标准 `MetadataPtr`（不调 `OpenInputFile`） | 首个落地格式，完整跑通写/读/缓存/FFI 闭环 |
| `iceberg-table` / `deltalake-table` / `paimon-table` (`direct-file`+`parquet`) | 后续按同接口插拔（跳过建包；接入时不改写 `file.properties` 以保护 `FragmentIdentity` 哈希） | 后续按同接口插拔（各自实现 `MetaTrait::load_metadata_from_footer` 透传给内层 `ParquetFormatReader`） | 容器、Manifest v11、`MetadataCache` 均无需改动 |
| `vortex` / `paimon-table` (`vortex`) | 后续按同接口插拔（提取末 `footer_size + 8` 字节） | 后续按同接口插拔（实现 `VortexFormatReader::MetaTrait::load_metadata_from_footer`） | 容器、Manifest v11、`MetadataCache` 均无需改动 |
| `lance-table` / `paimon-table` (`data-split`) / `milvus-table` | 跳过建包 | 不适用，走原生路径 | Lance 已有 `_versions/*.manifest` 聚合；Paimon `data-split` 为多文件 LSM Split |

**前提约束**：延续 Milvus 外部对象不可变契约；原地覆盖同路径同大小文件的目录禁止开启 `segment.footer_bundle.enable`。

---

## 3. CPU 解码基准与选型依据

在 `parquet 59.3.2`（`--release`，单核，5 列投影，含 `List`/`Struct`/`Decimal128`/`Timestamp` 与完整列统计）下实测内存字节构造可用 Reader 的 CPU 耗时：

| 路径（内存字节 -> 5 列投影可用 Reader） | 20 列 × 2 RG | 100 列 × 2 RG | 500 列 × 10 RG |
|---|---|---|---|
| 单文件原始体积（Thrift / FBS 全统计） | `9.12 / 7.61 KiB` | `42.79 / 35.89 KiB` | `733.3 / 885.3 KiB` |
| **Thrift + 缓存 ArrowSchema（本方案基准）** | **`17.10 µs`** | **`71.31 µs`** | **`1,164.15 µs`** |
| FBS 全列物化（含 Verifier / 跳过 Verifier） | `13.00 / 8.40 µs` | `52.86 / 33.75 µs` | `945.27 / 478.20 µs` |
| FBS 仅解投影 5 列（含统计 / 无统计） | `3.39 / 2.99 µs` | `3.50 / 2.90 µs` | `7.60 / 5.78 µs` |
| **命中 `ArrowReaderMetadata` 热缓存** | **`1.96 µs`** | **`3.04 µs`** | **`7.42 µs`** |
| 1,000 文件冷解（单核纯解 / 含容器扫描 p50） | `17.1 / 25.0 ms` | `71.3 / 105.0 ms` | `1,164 ms / -` |

Zstd level 3 外层容器可将 1,000 × 100 列原始尾部字节（`43,478 KiB`）压缩至 `7,702.7 KiB`（**5.6x** 压缩率）。20 到 100 列千文件冷解单核仅 `17` 到 `71 ms`（8 核 `< 10 ms`），远小于消除 1,000 次 S3 RPC 带来的秒级收益；存原始尾部字节同时原生兼容 C++ `libparquet`、Rust `parquet-rs` 与未来其它列存格式。

---

## 4. 存储契约：Manifest v11 与 Parquet 容器

### 4.1 Manifest v11（Avro Schema 演进与路径归一化）

升级 `MANIFEST_VERSION = 11`（`cpp/include/milvus-storage/manifest.h`），在 `api::ColumnGroup` 新增 `footer_bundles`（不改动 `ColumnGroupFile`）：

```cpp
struct FooterBundleInfo {
  std::string path;       // 内存态为完整路径；落盘为 _metadata/ 下相对文件名
  int64_t file_size = 0;  // 压缩后 bundle 字节数，供读端 0 HEAD 打开
  std::string min_path;   // 分片内按 UTF-8 字节序最小的 ColumnGroupFile.path 原文
  std::string max_path;   // 分片内按 UTF-8 字节序最大的 ColumnGroupFile.path 原文
};
```

对应 `MANIFEST_SCHEMA_JSON`（`cpp/src/manifest.cpp`）中 `ColumnGroup` 新增字段：

```json
{
  "name": "footer_bundles",
  "type": {
    "type": "array",
    "items": {
      "type": "record",
      "name": "FooterBundleInfo",
      "fields": [
        {"name": "path", "type": "string"},
        {"name": "file_size", "type": "long", "default": 0},
        {"name": "min_path", "type": "string", "default": ""},
        {"name": "max_path", "type": "string", "default": ""}
      ]
    }
  },
  "default": []
}
```

**Avro 兼容性要点**：
1. **使用 `array` 而非 `["null", FooterBundleInfo]`**：Avro 采用无 tag 位置编码，Schema Resolution 要求读端 `array` 必须匹配写端 `array`，从 union `["null", T]` 改为 `array<T>` 在 Avro 中**不兼容**。定义成 `array` + `"default": []`，天然支持多分片滚动（默认 `512 KiB`）与 `AppendFiles` 合并。
2. **v10 <-> v11 双向兼容**：新代码读 v10 及更早版本或 Legacy `MILV` 自动补 `[]`；旧代码读 v11 自动忽略未知字段。
3. **路径归一化与脏条目过滤**：`Manifest::toRelativePaths` 与 `ToAbsolutePaths` 共用 `normalize_footer_bundles`，丢弃空路径、`file_size <= 0` 或空/倒置区间条目，按 `kMetadataPath`（`_metadata/`）执行相对/绝对路径转换，并按 `min_path` 稳定排序。
4. **事务与双 FS 隔离**：`Transaction::get_latest_version` 忽略 `footers-` 前缀；`applyUpdates` 处理 `AppendFiles` 时深拷贝并合并重排 `footer_bundles`；外部数据文件走 `FilesystemCache::get(properties, file.path)`，bundle 读写按 `base_path` / `bundle.path` 路由（普通路径走主存储 `fs.*`，绝对 URI 匹配 `extfs.*`）。

### 4.2 Parquet 容器 Schema 与写端流程

容器文件位于 `{base_path}/_metadata/footers-{uuid}.parquet`，**精简为 3 列**（全部非空 `nullable = false`）：

| 列序 | 列名 | Arrow / Parquet 类型 | 统计配置 | 说明 |
|---|---|---|---|---|
| 0 | `path` | `Utf8` / `BYTE_ARRAY (STRING)` | 仅本列开 Chunk 统计，禁用截断 | `ColumnGroupFile.path` 原文，按 UTF-8 字节序去重升序；RG `[min, max]` 供二期裁剪 |
| 1 | `file_size` | `UInt64` / `INT64 (UINT_64)` | 关闭 | 外部数据文件物理总字节数，供读端免 `HEAD` 与一致性校验 |
| 2 | `footer_bytes` | `Binary` / `BYTE_ARRAY` | 关闭 | 目标文件末尾 `[file_size - N, file_size)` 原始字节拷贝（Parquet 为 `[thrift][4B len]["PAR1"]`，长度即 `footer_size`） |

文件级 KV 元数据：
- `milvus.footer_bundle.format_version = "1"`
- `milvus.footer_bundle.encoding = "raw_tail_v1"`

**写端 `FooterBundleBuilder` 流程**（`cpp/src/format/footer_bundle_builder.cpp`）：
1. 检查 `PROPERTY_SEGMENT_FOOTER_BUNDLE_ENABLE`；为 `false` 直接返回 `OK`。
2. 遍历每个 `ColumnGroup`，清空其 `footer_bundles`，按组独立构建：
   - 按 `file.path` 原文去重升序排序（保留完整 URI，不剥离 scheme/bucket）；
   - 0 文件组跳过不写文件；合法 0 行文件正常入包；
   - 按 `options.parallelism`（默认 8，走 `ThreadPoolHolder::GetThreadPool(parallelism)`；`<= 1` 时串行）通过大小为 `parallelism` 的滑动窗口有界并发调用格式对应的非阻塞异步尾字节提取器并按排序顺序流式写入（Parquet `extract_footer_async` 尾读 `min(size, 64 KiB)` -> 检查末尾 4B 为 `"PAR1"` 且 `0 < len <= size - 12`、`len + 8 <= options.max_single_footer_bytes` -> 切片或精确补读 `len + 8` 字节，并通过 `parse_plaintext_footer` 校验明文无加密元数据、跳过加密文件；任一单文件失败记 Warning 跳过，不影响同组其它文件）；
   - 专用 `::parquet::arrow::FileWriter` 写主存储 `fs.*`：`ZSTD` level 3、`disable_dictionary()`、`data_pagesize(max(options.row_group_bytes, 1 MiB))`、仅 `path` 开统计并设 `max_statistics_size(SIZE_MAX)`，累计未压缩 `footer_bytes` 每达 `options.row_group_bytes` 切 RG（每 RG 至少 1 行）；当 `options.max_shard_bytes > 0` 且每次 flush 后已写入压缩字节加上外层 footer 及下一个 RG 预算达到 `options.max_shard_bytes` 时关闭当前 shard 并滚动开启新 shard（按 `path` 严格有序互不重叠，保证滚动分片落盘不超过 `max_shard_bytes`）；写入失败时调用 `sink->Abort()` 避免 multipart 泄漏；写本地 FS 前确保 `_metadata/` 目录存在；
   - 仅当组内全部 shard 的 `writer->Close()` 与 `sink->Close()` 成功时，将所有 `{path, size, min_path, max_path}` 写入 `group.footer_bundles`，并回填 `kPropertyFileSize` 与 `kPropertyFooterSize`。

---

## 5. 公开 API、配置面与 C FFI

### 5.1 公开 C++ API（去 Parquet 化）
头文件：`cpp/include/milvus-storage/format/footer_bundle.h`（命名空间 `milvus_storage`）：

```cpp
namespace milvus_storage {

inline constexpr size_t kDefaultFooterBundleParallelism = 8;
inline constexpr uint64_t kDefaultFooterBundleRowGroupBytes = 256 * 1024;
inline constexpr uint64_t kDefaultFooterBundleMaxShardBytes = 512 * 1024;
inline constexpr uint64_t kMaxSingleFooterBytes = 32 * 1024 * 1024;

struct FooterBytes {
  uint64_t file_size = 0;
  std::string bytes;  // Exact trailing slice [file_size - bytes.size(), file_size)
};

struct FooterBundleBuildOptions {
  size_t parallelism = kDefaultFooterBundleParallelism;
  uint64_t row_group_bytes = kDefaultFooterBundleRowGroupBytes;
  uint64_t max_shard_bytes = kDefaultFooterBundleMaxShardBytes;
  uint64_t max_single_footer_bytes = kMaxSingleFooterBytes;
};

class FooterBundleBuilder {
  public:
  static arrow::Status BuildForColumnGroups(
      const std::string& base_path,
      api::ColumnGroups& groups,
      const std::shared_ptr<const api::Properties>& properties,
      const FooterBundleBuildOptions& options = {});
};

}  // namespace milvus_storage
```

### 5.2 公开 Properties（仅 2 个开关）与 C FFI（严格 3 新增符号）

| Property Key | 类型 | 默认值 | C 导出符号 | 说明 |
|---|---|---|---|---|
| `segment.footer_bundle.enable` | `BOOL` | `false` | `loon_properties_segment_footer_bundle_enable` | 新建外部 Segment 写 Manifest 时启用 Footer 聚合 |
| `reader.footer_bundle.enable` | `BOOL` | `true` | `loon_properties_reader_footer_bundle_enable` | 读端总开关（运维 kill-switch），设 `false` 强制 0 IO 回退原生读 |

- **C ABI**：`LoonFooterBundleInfo { path, file_size, min_path, max_path }` 追加至 `LoonColumnGroup` 末尾（零初始化兼容）；导出 `loon_exttable_build_footer_bundle(base_path, in_cgs, properties, out_cgs)`，入口置 `*out_cgs = NULL`，失败不改写 `in_cgs`；`cpp/ffi_exports.map` 与 `cpp/ffi_exports_mac.map` 对称新增严格 3 个符号。
- **Python 绑定**：`python/milvus_storage/_ffi.py`、`manifest.py`、`__init__.py` 同步映射 `FooterBundleInfo` 与 `ColumnGroup.footer_bundles`。

---

## 6. 读端架构：`MetadataCache` 编排 + `MetaTrait` 消费

### 6.1 唯一加载时机：首次 `MetadataCache` Miss 懒加载
`ColumnGroupReaderImpl<ReaderT>` 与 `ColumnGroupLazyReaderImpl<ReaderT>` 不再自己调 `Select` / `Prefetch` / `consume`，而是直接调用 `MetadataCache` 的统一入口：
- 同步：`cache_.load_metadata<ReaderT>(*column_group_, file, properties_, key_retriever_)`
- 异步：`cache_.load_metadata_async<ReaderT>(*column_group_, file, properties_, key_retriever_)`

执行顺序（全部收口在 `MetadataCache` 内部）：
1. **查第 1 层热缓存**（`FormatReaderMetadataCache<ReaderT>`）：命中直接返回 `MetadataPtr`（**0 I/O**）。
2. **热缓存 miss -> 进入 singleflight loader**：
   - 检查三项条件：`reader.footer_bundle.enable == true`、`FormatReaderWithFooterBundle<ReaderT>` 满足、`route(file.path, column_group.footer_bundles)` 命中且 `0 < bundle.file_size <= 16 MiB`。
   - 满足时，向挂载在 `MetadataCache::State` 内的 `FooterBundleCache` 懒取该文件的 `FooterBytes`：
     - 若该分片未加载，通过防死锁 singleflight 发 **0 `HEAD` + 1 次 `ReadAt(0, bundle.file_size)`** 读入 `FooterBundleShard`（同组并发打开的其余文件全部自动合并到同 1 次请求）；
     - 命中后取出 `FooterBytes` 并**立即从 `FooterBundleShard` 中删除该条**（消费即移出，避免原始字节与解码后 `Metadata` 在内存双份留存）。
   - 调用 `ReaderT::MetaTrait::load_metadata_from_footer(file, footer_bytes, properties, key_retriever)` 纯内存构造 `MetadataPtr`。
   - 若成功，写入 `FormatReaderMetadataCache<ReaderT>` 并返回；
   - 若未命中区间、读包失败、文件不在包内、size 冲突、校验损坏或为加密文件，记 Warning 并**自动回退调原生 `ReaderT::MetaTrait::load_metadata{,_async}`**。
3. **其它格式**：未实现 `FormatReaderWithFooterBundle<ReaderT>` 的格式直接走原生 `MetaTrait::load_metadata{,_async}`，零额外分支；未来接入 Iceberg / Delta Lake / Paimon / Vortex 只需各自补 `MetaTrait::load_metadata_from_footer`。
4. **关缓存模式（`reader.metadata_cache.enable == false`）**：元数据缓存关闭时，同步跳过 bundle 直接走原生 `FormatReader::create{,_async}`，保持“关闭缓存 = 直读底层”的清晰语义。

### 6.2 分片路由与防死锁 Singleflight
- **分片路由**：逆序扫描 `bundles` 并匹配 `!min_path.empty() && min_path <= path && path <= max_path`，不依赖调用方预排序，同时保留 `AppendFiles` 重叠区间的新分片优先语义并防御脏区间；`> 16 MiB` 大包 0 IO 跳过（预留 Phase 2 RG 裁剪）。
- **双层 `MetadataCache::State`（零全局缓存）**：
  - 第 1 层 `caches`：各格式已解码热元数据 `FormatReaderMetadataCache<ReaderT>`（`load_metadata_async` 先查热缓存短路，热命中零扫描零分配）；
  - 第 2 层 `footer_bundles`：`FooterBundleCache`，按 `(fs_key, bundle_path, bundle_size)` 索引已加载的 `FooterBundleShard` 与 in-flight 表，随 Segment `Reader` 析构彻底释放。
- **防死锁 Singleflight 与负缓存**：与 `FormatReaderMetadataCache` 保持同一套无死锁策略（sync follower 只等待 sync leader，遇 async leader 独立加载；async follower 可合并 sync/async leader；异步加载惰性启动，丢弃/取消时清理 in-flight 防 follower 挂起）。对完整读入内存后的永久性解析/解压/校验失败（非 `OutOfMemory`），将错误记入空 tombstone `FooterBundleShard::permanent_error` 负缓存，后续同分片查询 `O(1)` 跳过并回退原生读；瞬时 I/O 错误、短读与 `OutOfMemory` 不缓存，保持可重试。

### 6.3 `ParquetFormatReader::MetaTrait::load_metadata_from_footer` 与 `key_retriever` 复用
- **纯内存构造 `MetadataPtr`（不触碰 `open()` / `open_async()`）**：
  1. 校验 `footer.file_size` 合法且与 `file.Get<uint64_t>(kPropertyFileSize)` 一致（若后者非 0）；
  2. 校验 `footer.bytes.size() >= 8`、末尾 4B 为 `"PAR1"`、前 4B LE 长度等于 `footer.bytes.size() - 8`；
  3. 反序列化 `::parquet::FileMetaData` 并校验无 `encryption_algorithm`、无任何列块 `crypto_metadata`（加密文件返回失败，由 `MetadataCache` 回退原生 `key_retriever` 解密路径）；
  4. 调用 `::parquet::arrow::FromParquetSchema` 与现有 `build_row_group_infos` 构造 `file_schema` 与 `row_group_infos`；
  5. 组装标准 `Metadata`（`payload.fs`、`payload.parquet_metadata`、`payload.file_size = footer.file_size`，且因已确认纯明文，直接将 `payload.key_retriever` 置空 `{}`），返回入热缓存。
- **`create_from_metadata` 零尾读复用（含 QueryNode `CipherPlugin`）**：
  - 由于明文元数据在 `payload` 中已清空 `key_retriever`，`create_from_metadata` 与 `clone_reader` 无需额外标记字段即可直接注入 `parquet_metadata` 并以 `FileInfo(path, file_size)` 打开（**0 `HEAD`、0 Footer `GET`**）；
  - 加密文件在 `parse_plaintext_footer` 校验失败后回退原生路径，保留 `key_retriever` 严格走原生解密。

### 6.4 Best-Effort 降级边界矩阵

| 场景 / 异常 | 处理行为 |
|---|---|
| `segment.footer_bundle.enable == false` / 非 `"parquet"` / 0 文件组 | 跳过建包，写端产物不变 |
| 单文件加密（`"PARE"` 或明文列加密）、超 `max_single_footer_bytes` 或尾读失败 | 记 Warning 跳过该文件，同组其余文件正常入包 |
| Bundle 写或 `Close()` 失败 | 不写 `footer_bundles`，不改 `file.properties` |
| `reader.footer_bundle.enable == false` / `reader.metadata_cache.enable == false` / 旧版本 Manifest / 区间外 / 超 `16 MiB` | 0 IO 跳过 bundle，走原生单文件读 |
| Bundle 缺失、读失败、短读或 `OutOfMemory` | 记 Warning 回退原生读；不缓存失败，后续可重试 |
| Bundle 内容损坏（含 ZSTD/Thrift 解码失败）、KV 版本/编码不匹配、列类型或 null/重复校验失败 | 记 Warning 并负缓存 tombstone 分片，后续查询 `O(1)` 跳过并回退原生读 |
| 单文件未命中、`file_size` 冲突、尾部校验/解码失败或含加密元数据 | 记 Warning，移除该条并仅该文件回退原生读 |

---

## 7. 三阶段 PR 交付与验证计划

| 阶段 | 仓库与依赖 | 核心交付 |
|---|---|---|
| **PR 1** | `milvus-storage` | Manifest v11 + `ColumnGroup.footer_bundles` 与路径归一化；2 公开开关与 3 导出符号；通用 `format/footer_bundle.h`（公开 `FooterBytes` / `FooterBundleBuildOptions` / `FooterBundleBuilder`）；3 列 `(path, file_size, footer_bytes)` 容器；`MetadataCache` 懒加载与防死锁 Singleflight；`ParquetFormatReader::MetaTrait::load_metadata_from_footer` 与 `key_retriever` 明文复用；C++ / C FFI / Python 绑定与单测。 |
| **PR 2** | `milvus`（依赖 PR 1） | 升级 `CMakeLists.txt` pin 并透传 2 开关；DataNode `CreateSegmentManifestWithBasePathAndExtfs` 调用建包（并发信号量上限 `64`、非嵌套 `acquireManifestFFI`、提交失败 best-effort 删除 bundle）；`ExecuteFunctionsForSegment` / `openInputReader` 透传外部源配置；增量 Refresh 与 GC 集成测试。 |
| **PR 3** | `milvus-storage`（依赖 PR 1 及 Rust 迁移） | 按同一 `FooterBytes` 契约插拔 Iceberg / Delta Lake / Paimon / Vortex 及 Rust `parquet_reader_impl.rs`；`> 16 MiB` 大包按容器 RG `[min_path, max_path]` 裁剪；跨端测试与对象存储压测。 |

**PR 1 核心验证清单**：
- **Manifest v11 与事务**：v10/v11 Avro OCF 双向读写、非法条目过滤与路径归一化、`AppendFiles` 深拷贝合并重排。
- **写端不变式**：默认开关、非 `parquet` 组跳过、`FooterBundleBuildOptions` 注入生效、3 列容器与长前缀统计、去重排序、0 文件/0 行、加密/坏文件跳过、`Close()` 失败不发布。
- **读端与并发 E2E**：20 明文 + 1 真实 AES 加密文件遍历 sync/async × open/take × `key_retriever`、单分片严格 **1 GET / 0 HEAD**、消费即移出、多轮 `take` 1 GET、关缓存 0 bundle I/O、跨独立 `Reader` 隔离、单线程防死锁、取消安全、坏包/缺失/size 冲突全降级。
- **C FFI 与回归**：`ffi_external_test.c` 全链路、双平台严格 3 新增符号、Manifest / Properties / ColumnGroups / Bridge 全套回归通过。
