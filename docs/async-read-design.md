# Async Read Design (Current Implementation)

## Status and Scope

This document preserves the original problem and proposal context, then describes
the current async read implementation and its remaining limitations.

Reference points:

- Original proposal: `d6e6c8a0281674238ce71b7065043f9eb48bc14f`
- Implementation baseline reviewed here: `cefa09c215212eb1fed02e2c2ce0cd66973a1200`
  plus the current working tree

The async surface covers random reads:

- `ChunkReader::get_chunks_async()`
- `Reader::get_chunk_reader_async()`
- `Reader::take_async()`
- `ColumnGroupReader::create_async()` and `get_chunks_async(ChunkTask)`
- `ColumnGroupLazyReader::take_async(TakeTask&&)`
- `FormatReader` async-shaped methods

The following APIs remain synchronous for callers:

- `Reader::create()`
- `Reader::get_record_batch_reader()`
- `PackedRecordBatchReader` full scans

Random-read callers select the executor when consuming a future. Packed
scans submit work across column groups and wait for each round before
returning rows. A scan can use the caller’s executor or the configured reader pool.

## Problem

At proposal time, the design started with a direct observation:

> The current read path serializes I/O across column groups (CGs):

```text
load_internal() / ReaderImpl::take()
  └─ for each CG (serial, sync barrier between CGs):
       └─ get_chunks() / take()
            └─ split into N tasks → thread pool → wait all
                 └─ read_chunks_from_files() / take_rows_from_files()
                      └─ FormatReader::read_with_range() / take() (blocking I/O)
```

Each column group made its own task split, submitted work through a
`ThreadPoolHolder`-managed Folly executor, and waited for all of that work before
the next column group could start. The executor provided parallelism inside one
column group, but the outer column-group loop remained serial.

This exposed two core problems:

1. **Column groups could not overlap.** A take spanning multiple column groups
   introduced a synchronous barrier after every group, even when later groups
   could have started independent I/O.
2. **Task planning lacked the full read context.** `split_chunks()` and
   `split_row_indices()` divided item arrays locally. They could split work from
   the same file without first establishing file-aware natural task boundaries,
   increasing repeated opens, row-group reads, and decode work.

## Solution: Centralized Task Planning + Async Execution

The original proposal established the core direction: plan work centrally, pass
async operations through the column-group and format layers, and aggregate the
results after fan-out. Several mechanisms changed while the implementation was
refined:

| Original proposal mechanism | Current implementation |
|---|---|
| Column-group `get_natural_tasks()` APIs | `ChunkTask::Build()` and `TakeTask::Build()` in `async_tasks.*` |
| Split toward `ThreadPoolHolder::numThreads()` | Split once per request or scan round using the configured policy and split target |
| Storage submits work with `folly::via()` | Packed scans use the supplied executor or the configured reader pool. |
| Clone an already-open `FormatReader` per task | Open an independent task reader, reusing cached immutable metadata when enabled |

The executor change is a later design decision, not part of the original Problem
statement. Parquet generator work inherits the executor from the consumed Folly
chain. Vortex scan orchestration and collection run on its shared Tokio runtime,
while physical I/O follows the filesystem backend.

The implemented solution has four parts.

1. **Build tasks before format execution.** The readers use
   `ChunkTask::Build()` or `TakeTask::Build()` to create file-aware natural tasks.
   Async take and packed scans build a single list across groups.
2. **Separate natural task construction from optional splitting.** Nested
   `SplitTraits` describe how each task type is bisected, while
   `SplitAsyncTasks()` applies the configured `none`, `parallelism`, `all`, or `bytes`
   policy.
3. **Pass one planned task through each lower layer.** Column-group readers execute
   `ChunkTask` or `TakeTask`; they no longer expose a separate
   `get_natural_tasks()` interface or make async-path parallelism decisions.
4. **Let the format own native execution.** The format layer returns
   `SemiFuture`s to the consuming reader. Parquet generator work inherits
   the executor from the consumed Folly chain, Vortex scan orchestration and
   collection run on the shared Tokio runtime, and formats without native async
   support use the synchronous ready-future fallback.

### Architecture

```text
ChunkReaderImpl::get_chunks_async()
  requested chunks
      |
      v
  sort, deduplicate, validate
      |
      v
  ChunkTask::Build()
  one column group -> file x contiguous-range tasks
      |
      v
  SplitAsyncTasks(strategy, target = parallelism)
      |
      v
  ColumnGroupReader::get_chunks_async(task) for every task
      |
      v
  collectAll -> group ordered ranges -> restore request order and duplicates
```

```text
ReaderImpl::take_async()
  requested rows + required column groups
      |
      v
  TakeTask::Build()
  +-------------------+-------------------+-------------------+
  | CG0 / file 0      | CG0 / file 2      | CG1 / file 0      | ...
  | rows + positions  | rows + positions  | rows + positions  |
  +-------------------+-------------------+-------------------+
      |
      v
  SplitAsyncTasks(strategy, target = parallelism)
      |
      v
  for each task
      |
  format-specific reader acquisition
      +-- metadata cache hit: synchronous create_from_metadata()
      +-- Parquet cold/no-cache: Arrow async open (C++) or Tokio open (Rust)
      +-- Vortex cold/no-cache: deferred loader wrapping a native Tokio open
      `-- Lance/Iceberg: synchronous fallback
      |
  format-specific read
      +-- Parquet: Arrow generator on caller Folly executor
      +-- Vortex: Tokio scan/collection; filesystem-owned physical I/O
      `-- Lance/Iceberg: inline synchronous fallback
      |
  folly::collectAll()
      |
  group by CG -> reorder by task input range
      |
  build final table
```

There is deliberately no storage-level executor box in this diagram. On the
task-based async path, `parallelism` is the task-splitting target, not a
thread-pool size. Creating all task futures also does not mean that every backend
submitted work to Folly; the backend-specific execution model determines where
the task runs.

### Why It Works

- **Cross-column-group fan-out.** Async take and packed scans
  submit work for all participating groups before waiting. A task can reuse
  immutable metadata, but it still needs its own stateful format reader.
  Formats with synchronous fallbacks may block during reader creation.
- **No nested async storage scheduling:** a planned async storage task is executed
  directly by one column-group reader and one format reader. Lower async layers do
  not create another storage task split.
- **File-aware locality:** chunk natural tasks merge only physically contiguous
  ranges in one file. Take natural tasks keep all requested rows for one
  column-group file together before optional splitting.
- **Explicit granularity trade-off:** `none` keeps natural locality, `all` fully
  fragments work, and the default policy splits only until the requested task
  target is reached when possible.
- **Executor ownership:** async callers select the Folly
  executor used by Parquet generator work. Vortex scan orchestration and
  collection use Tokio, while its physical reads use the filesystem backend.
- **Stable result semantics:** chunk indices and take rows are reconstructed in the
  caller-requested order after asynchronous fan-in.

## Public API Behavior

The base public interfaces provide compatibility defaults:

```cpp
ChunkReader::get_chunks_async(...)
  -> folly::makeSemiFuture(get_chunks(...))

Reader::get_chunk_reader_async(...)
  -> folly::makeSemiFuture(get_chunk_reader(...))

Reader::take_async(...)
  -> folly::makeSemiFuture(take(...))
```

These defaults execute the synchronous call immediately and return a ready
`SemiFuture`. They preserve compatibility for other implementations; they do not
make a synchronous implementation non-blocking.

`ReaderImpl` and `ChunkReaderImpl` provide concrete async overrides. Their async
chunk and take reads use the task-based implementation described below;
chunk-reader creation uses the async-shaped open chain.

Synchronous reads use the following paths.

- `ChunkReaderImpl::get_chunks()` validates indices before acquiring a pool.
  Serial reads reuse a file handle across gaps on the calling thread.
  Parallel synchronous reads keep the existing contiguous blocks, split by
  the storage pool's worker count. Each worker runs the same synchronous range
  reader as a serial call. Async task-splitting properties apply only to
  task-based async reads.
- `ReaderImpl::take()` always calls `take_tables_sync()` and visits the required
  column groups serially. Within each column group,
  `ColumnGroupLazyReader::take()` reads directly for `parallelism <= 1` or uses
  `ThreadPoolHolder` to read batches of planned file offsets for `parallelism > 1`.
- For non-empty input, `ChunkReaderImpl::get_chunks_async()` and
  `ReaderImpl::take_async()` use the centralized task path even when
  `parallelism == 1`. Empty-input and validation failures can return a ready
  future before task construction.

## Async Call Paths

### Chunk Reader Creation

```text
ReaderImpl::get_chunk_reader_async()
  -> construct ChunkReaderImpl
  -> ChunkReaderImpl::open_async()
  -> ColumnGroupReader::create_async()
  -> ColumnGroupReaderImpl::open_async()
  -> open_reader_for_file_async() for each file
       -> cache enabled: deferred get_or_open_async()
            -> on miss: load immutable metadata
            -> create an independent reader from metadata
       -> cache disabled: deferred FormatReader::create_async()
```

A format that only provides synchronous open methods runs them when the
executor consumes the task. Building the task list does not wait for one
file to open before submitting the next.

### Chunk Reads

```text
ChunkReaderImpl::get_chunks_async(chunk_indices, parallelism)
  -> sort and deduplicate indices for execution
  -> validate chunk bounds
  -> ChunkTask::Build(...)
  -> SplitAsyncTasks(...)
  -> ColumnGroupReader::get_chunks_async(task) for every task
  -> folly::collectAll(...)
  -> append task results in chunk order
  -> restore the caller's original order and duplicates
```

A random read builds tasks for one reader. A packed scan builds the same
file-local tasks for each projected group and splits the combined list once.

### Take Reads

```text
ReaderImpl::take_async(row_indices, parallelism, needed_columns)
  -> resolve projected columns and required column groups
  -> create one ColumnGroupLazyReader per required column group
  -> TakeTask::Build(column_groups, row_indices)
  -> SplitAsyncTasks(...)
  -> ColumnGroupLazyReader::take_async(std::move(task)) for every task
  -> folly::collectAll(...)
  -> concatenate results per column group
  -> reorder each column group by task input range
  -> align projected columns and build the final table
```

Tasks from all required column groups are placed in one list before execution.
This allows file reads from different column groups to overlap when the backend
and the selected executor support it.

## Task Model

Task definitions and builders live in:

- `cpp/include/milvus-storage/format/async_tasks.h`
- `cpp/src/format/async_tasks.cpp`

The column-group layer receives either a `ChunkTask` or a `TakeTask`.

### ChunkTask

```cpp
struct ChunkTask {
  size_t file_index;
  std::vector<int64_t> chunk_indices;
  uint64_t range_start;
  uint64_t range_end;
  folly::CancellationToken cancellation;

  class SplitTraits;

  static std::vector<ChunkTask> Build(...);
};
```

`range_start` and `range_end` form a half-open file row range `[start, end)`.

`ChunkTask::Build()`:

1. Groups the requested chunks of a single reader by file.
2. Preserves the sorted chunk order within each file.
3. Merges adjacent chunks only when their physical row ranges are exactly
   contiguous.
4. Starts a new task when there is a gap, even if both ranges are in the same
   file.

The high-level caller sorts, deduplicates, and validates chunk indices before
calling `Build()`. The final aggregation restores the original order and duplicate
requests.

`ChunkTask::SplitTraits` bisects a task by chunk count. It preserves the file
index and uses `ChunkInfo` to keep each range contiguous.

### GroupedChunkTask

File and chunk indices are local to a reader. Packed scans pair each task
with its reader index for planning and dispatch. A split uses that reader's
metadata and keeps both halves in the same group. Each reader receives only
its own `ChunkTask`.

Byte splitting builds a temporary list for the whole round. If any chunk
lacks `read_size`, the splitter discards that list and applies the parallelism
policy to the original file ranges across all groups.

### TakeTask

```cpp
struct TakeTask {
  size_t reader_index;
  uint32_t file_index;
  std::vector<int64_t> file_offsets;
  size_t original_position;

  class SplitTraits;

  static arrow::Result<std::vector<TakeTask>> Build(...);
};
```

`reader_index` identifies the selected column-group lazy reader. `file_offsets` holds physical row offsets
in the selected file. `original_position` identifies the first requested row in this task.
Each following offset corresponds to the next position in the request.

`TakeTask::Build()` performs planning in this order:

1. Validate that row indices are non-negative, strictly increasing, and unique.
2. Iterate required column groups (`reader_index`).
3. Within each column group, map rows to manifest files.
4. Create one natural task for each `(reader_index, file_index)` pair.

This means take planning first separates column groups, then files, and only then
splits rows inside a file task.

`TakeTask::SplitTraits` bisects `file_offsets` by item count. The right half starts
at the original input position plus the number of rows in the left half. Both halves retain the same
`reader_index` and `file_index`.

A take task guarantees same-file membership, not contiguous I/O. Sparse rows can
touch multiple row groups, and splitting a file task can make two tasks read the
same row group or open the same file independently.

## Split Policies

The property `reader.async.task_split_strategy` selects one of four strategies:

| Value | Behavior |
|---|---|
| `parallelism` | Default. Split the largest splittable task until task count reaches the requested `parallelism`. |
| `none` | Keep the natural tasks unchanged. |
| `all` | Keep splitting until every task contains one chunk or one row. |
| `bytes` | Group chunks by projected stored bytes. Fall back to `parallelism` when sizes are unknown or for take tasks. |

Missing or unrecognized property values select the default `parallelism` policy.
The async callers normalize `parallelism` to at least 1 before splitting.

Important semantics:

- Natural tasks are never merged. The final task count can already be greater
  than `parallelism`.
- The default policy can stop below `parallelism` when no task can be split.
- `all` ignores the requested target count.
- All resulting task futures are created before `collectAll()` waits for them.
  There is no scheduler-side concurrency cap or backpressure queue here.
- `SplitAsyncTasks()` mutates its input vector in place. Current callers pass a
  newly built local vector, so the mutation is contained within planning.

The splitter uses task-specific nested `SplitTraits` and compile-time policy
classes. An `AsyncTaskSplitTraits` concept checks the required `size`, `can_split`,
and `split` operations. Runtime strategy selection dispatches to the instantiated
template policies through a fixed function table.

### Locality Trade-off

For chunk reads, natural tasks maximize continuous range I/O, and every split
preserves continuity.

For take reads, `none` maximizes same-file grouping, while `all` maximizes task
count and can increase repeated file opens, row-group reads, and decode work. The
default `parallelism` policy is the middle ground: retain natural file grouping
unless more task granularity was explicitly requested.

## Column-Group Execution Boundary

The task-based async column-group interfaces execute tasks but do not plan them:

```cpp
ColumnGroupReader::get_chunks_async(const ChunkTask& task)
ColumnGroupLazyReader::take_async(TakeTask&& task)
```

Synchronous chunk reads and async chunk tasks share `ChunkTask::Build()`,
which identifies contiguous ranges within a file. Both use the same row
counts to slice each range back into logical chunks. Synchronous random
reads call `read_with_range()` directly on the caller or the selected Storage
pool worker. Each async task opens its own format reader and calls the
corresponding async method.

This independent-reader model avoids concurrent mutation of a shared
`FormatReader`. The async task path does not currently call `clone_reader()`.

Chunk tasks share immutable metadata through the deferred cache lookup.
A cache hit skips the loader, but each task still reconstructs its own
stateful reader. With the cache disabled, each task opens its own file.

The public `ChunkReader` API has no predicate argument and constructs its
column-group reader with an empty predicate, so its async chunk path does not
encounter filtered row counts. Predicate handling belongs to the full-scan
`PackedRecordBatchReader` path and has narrower semantics:

- Predicates are ignored when a scan requires more than one column group because
  cross-group row alignment is not implemented.
- Predicate support is format-specific. The base implementation is a no-op;
  Vortex implements predicate parsing and pushdown, while Parquet currently does
  not.
- For a single-group predicate scan, `PackedRecordBatchReader` calls
  `ColumnGroupReader::get_chunk()` one chunk at a time and avoids the batched
  slicing path. Both lower-level batched methods,
  `ColumnGroupReader::get_chunks()` and `get_chunks_async(ChunkTask)`, still slice
  using pre-filter chunk sizes and are not safe with a non-empty predicate.

## FormatReader Contract

`FormatReader` defines:

```cpp
open_async()
create_async(...)
read_with_range_async(...)
take_async(...)
```

The compatibility defaults for `open_async()`, `read_with_range_async()`, and
`take_async()` execute the synchronous operation immediately and return a ready
`SemiFuture`. `FormatReader::create_async()` is different: it dispatches to
`Format::create_reader_async()`. The base `Format` implementation is synchronous,
while `PlainFormat` defers filesystem resolution, reader construction, and
`open_async()` until the future is consumed.

The format wrappers do not select `ThreadPoolHolder`, call `folly::via()`, or
choose a storage-owned Folly executor. A backend override may still submit work
to its own runtime, as Vortex does with Tokio. Execution follows the selected
format implementation and the consumed Folly chain.

For cache-disabled reader creation, current `Format::create_reader_async()`
behavior is:

| Format | Cache-disabled factory/open | Range/take |
|---|---|---|
| Parquet (`cpp`, default) | Deferred `PlainFormat` factory; `open_async()` uses native Arrow async open on caller executor | Native async Arrow generator path on caller Folly executor (`FollyArrowExecutor`) |
| Parquet (`rust`) | Deferred `PlainFormat` factory; `open_async()` lazily submits native Tokio open | Native async Rust/Tokio prebuffered scan and collection path |
| Vortex | Deferred `PlainFormat` factory; `open_async()` submits the native file open to Tokio | Native async Rust/Tokio scan and collection path |
| Lance | Synchronous `Format` fallback | Synchronous compatibility default |
| Iceberg | Synchronous `Format` fallback | Synchronous compatibility default |

With the cache enabled, chunk reads use the format's async metadata
methods when available. For a synchronous format, the cache miss leader
loads metadata on its executor and each task reopens its reader there.

Skipping the metadata load and `FormatReader::open_async()` does not mean that no
backend object is opened. Vortex reuses the cached `VortexFile` directly. Parquet
opens a file handle and constructs a new Arrow `FileReader`; that work can block,
and readers configured with a key retriever may need to load their footer again
because Parquet metadata is not cached in that configuration. Lance and Iceberg
can also synchronously open their stateful backend readers from cached metadata.

The lazy reader used for take has its own acquisition path. A synchronous
fallback there can still block while the task list is being built.

## Parquet Execution Model

Parquet supports two selectable V3 backends via `reader.parquet.backend` (`cpp` by default or `rust`). Both preserve lazy `SemiFuture` startup and cache-key isolation, but they use distinct async execution models.

### C++ Backend (`reader.parquet.backend=cpp`, default)

The C++ Parquet backend defers generator startup until its `SemiFuture` is consumed:

```text
ParquetFormatReader::{read_with_range_async,take_async}
  -> folly::makeSemiFuture().deferExValue(...)
  -> receive folly::Executor::KeepAlive from the future chain
  -> MakeFollyArrowExecutor(keep_alive)
  -> FileReader::GetRecordBatchGenerator(..., arrow_executor)
  -> arrow::CollectAsyncGenerator(...)
  -> bridge Arrow Future to Folly Promise
```

`FollyArrowExecutor` adapts `folly::Executor` to
`arrow::internal::Executor`:

- Arrow task submission calls `executor_->add(...)`.
- The adapter reports capacity 1 by default. Parallelism primarily comes from
  multiple storage tasks and the caller's executor, rather than unrestricted
  per-task Arrow fan-out.
- Arrow `StopToken` is checked before enqueue and before execution.
- Submission exceptions are converted to Arrow errors.
- The stored `folly::Executor::KeepAlive<>` retains the underlying executor while
  Arrow work is outstanding when that executor supports Folly keep-alive
  ref-counting. Executors without that support provide a dummy keep-alive token
  and do not gain the stronger lifetime guarantee.
- `bridge_arrow_future()` retains the adapter until the Arrow future completes.

Async random reads and packed scans can run on the caller’s Folly executor.

- If the consumer attaches `.via(pool)` before consuming the returned future,
  Parquet decode/materialization tasks use that executor. Folly preserves the
  nested deferred executors through `collectAll()`.
- If the consumer calls `.get()` directly, Folly's wait executor drives the
  deferred work on the waiting thread.
- `folly::InlineExecutor` is rejected on the C++ backend because re-entrant
  inline Arrow generator callbacks can deadlock or starve progress.

For async callers, `parallelism=N` alone does not create N Folly worker threads. Under the
default policy it asks the splitter to reach N task units when possible; the final
count can still be below N when tasks are indivisible or above N when the natural
task count already exceeds N. CPU parallelism requires a multi-thread executor
supplied by the caller. Consuming the async future directly with `.get()` does not
provide that multi-thread executor.

The C++ backend enables Arrow pre-buffering. For CRT-backed S3 files, network I/O
is driven by CRT async requests; the Folly adapter is used for Arrow generator work
such as decode/materialization, not for the CRT network event loop. Other
filesystems use their own Arrow/file implementation behavior.

The C++ async generator path does not use `arrow::internal::GetCpuThreadPool()`.

### Rust Backend (`reader.parquet.backend=rust`)

When `reader.parquet.backend=rust` is configured, `ParquetFormatReader` delegates async
open and row-group reads to the Rust bridge (`RustReaderBridge`), using the same
process-wide Tokio runtime (`TOKIO_RT`) shared with Vortex:

```text
ParquetFormatReader::{open_async,read_with_range_async,take_async}
  -> folly::makeSemiFuture().deferValue(...)   (preserves lazy startup)
  -> RustReaderBridge::{OpenAsync,ReadRowGroupsAsync}
  -> TOKIO_RT.spawn(AssertUnwindSafe(async open / prebuffered read).catch_unwind())
  -> C callback imports Arrow stream / reader handle and fulfills Folly Promise
```

Key differences from the C++ backend:

- **Tokio-driven execution**: Footer open, byte-range coalescing, and Arrow batch
  decoding run on `TOKIO_RT` rather than on the caller's Folly executor. Attaching
  `.via(&executor)` schedules downstream Folly continuations on the caller
  executor, and `folly::InlineExecutor` is supported because Tokio owns the async
  read task.
- **Physical I/O**: `FilesystemParquetReader` inspects filesystem capabilities. For
  CRT/native-async readers it calls `loon_filesystem_reader_read_at_async` and
  `loon_filesystem_reader_get_size_async` without blocking Tokio worker threads;
  otherwise it offloads synchronous `ReadAt`/`GetSize` to Tokio's blocking pool
  (sized by `ConfigureStorageRuntime(cpu_threads, io_threads)`).
- **Pre-buffering and batch boundaries**: `PrebufferedReader` plans coalesced
  column-chunk byte spans across all requested row groups (honoring
  `hole_size_limit` and `range_size_limit`). With `lazy == false`, all planned
  spans are fetched concurrently up front; with `lazy == true` (default), spans
  are fetched on demand per row group with all missing spans for that call
  issued concurrently, while retaining cross-row-group coalesced buffers for
  subsequent row groups. Decoding sets `batch_size = usize::MAX` so each row
  group decodes into a single `RecordBatch` for
  `SliceChunks()`.
- **Talon `open_only`**: Regular Parquet files route footer reads through Talon
  during open and disable Talon on the reader handle immediately after footer
  parsing (or immediately upon `OpenWithMetadata` cache hits). Iceberg positional
  delete files pass `disable_talon_before_open = true` so both footer and data
  bypass Talon.
- **Encryption scope**: The Rust backend supports `AES_GCM_V1` with 16-byte and
  32-byte keys (including binary keys with embedded NUL bytes) across encrypted
  and signed plaintext footers, plus `plaintext_files_allowed`. Historical
  `AES-192` (24-byte) and `AES_GCM_CTR_V1` files are rejected explicitly without
  leaking key material and remain supported by the default C++ backend.

## Vortex Execution Model

Vortex uses a Folly promise only as the C++ result bridge:

```text
VortexFormatReader::{read_with_range_async,take_async}
  -> build Vortex scan and C callback context
  -> vortex_scan_collect_async(...)
  -> Rust takes ownership of the scan builder
  -> TOKIO_RT.spawn(async scan and collection)
  -> Rust invokes the C callback
  -> callback imports Arrow data and fulfills the Folly promise
```

`TOKIO_RT` is the shared process-wide Tokio runtime used by the Rust bridge.
`VORTEX_RT` is only a Vortex runtime adapter backed by the same Tokio handle; it is
not a second runtime.

Vortex scan and materialization do not inherit a caller-supplied Folly executor.
Attaching `.via()` can control later Folly continuations, but it does not move the
Rust scan or collection onto that Folly executor. A successful scan callback, and
failures produced after the Tokio task has been spawned, are invoked from that
Tokio task. Setup failures detected before `TOKIO_RT.spawn()` may invoke the C
callback synchronously on the calling thread, so the callback itself does not
have an unconditional Tokio-thread guarantee.

The range-read builder uses the same 8 MiB maximum coalescing window as the
synchronous path. The first range read can synchronously create and cache an
alternate Vortex view because the file was initially opened with the default
1 MiB window. This opens another filesystem reader handle but reuses the loaded
footer without issuing footer or data reads while the view is created. Scan
orchestration and collection then run on Tokio. Physical reads follow the
filesystem backend: a CRT-capable async reader uses CRT requests and callbacks;
otherwise Vortex offloads synchronous `ReadAt()` calls to the Tokio blocking
pool.

The current Vortex async range implementation collects all batches before
fulfilling the future, then exposes them through an Arrow reader. It is async with
respect to completion, but it is not a progressively available streaming result.

## Runtime Configuration

`ConfigureStorageRuntime(cpu_threads, io_threads)` configures process-wide runtime
resources before first Rust runtime use:

- Arrow CPU pool capacity: `cpu_threads`
- Arrow I/O pool capacity: `io_threads`
- Tokio worker threads: `cpu_threads`
- Tokio maximum blocking-thread limit: `io_threads`

If the Rust runtime is not explicitly configured, both Tokio limits default to
`std::thread::available_parallelism()`, falling back to 32 if that query fails.

This configuration does not create or select a Folly executor for async reads.
Parquet's explicit `FollyArrowExecutor` bypasses the global Arrow CPU pool for its
async generator tasks. Vortex scan orchestration and collection run on Tokio;
physical I/O remains owned by the selected filesystem backend.

## Open and Metadata Loading

`FormatReader::create_async()` dispatches to `Format::create_reader_async()`; it
does not call `FormatReader::create()` directly. `PlainFormat` defers filesystem
resolution, reader construction, and `open_async()` until future consumption.
This is the cache-disabled path used to create a fresh format reader.

For chunk reads the deferred lookup shares a cache miss across tasks
with the same key. Followers wait on the shared result without blocking
a worker. After the lookup each task applies its own projection and predicate.

For C++ Parquet, `open_async()` starts an Arrow future chain on the
caller's executor. For an unencrypted file with usable footer and file
sizes, it first reads the footer range asynchronously. If the metadata
cannot be reused, `ParquetFileReader::OpenAsync()` reads it during open.
The Rust backend submits its open to Tokio. Filesystem calls and reader
construction can still involve synchronous work.

On a Vortex cache miss or cache-disabled path, filesystem lookup and URI parsing
run in the consumed Folly continuation. `open_async()` then submits the native
file open to the shared Tokio runtime, and immutable metadata is snapshotted after
that open succeeds. On a cache hit, `create_from_metadata()` reuses the cached
`VortexFile` and does not submit another Tokio open.

Parquet cache hits also bypass `open_async()`, and synchronous
`create_from_metadata()` constructs a new backend reader matching the cached
entry:

- Metadata cache keys include an explicit backend suffix (`;backend=cpp` for
  omitted or `"cpp"`, `;backend=rust` for `"rust"`) in `ParquetFormatReader` and
  Parquet-backed external tables (`IcebergFormatReader`, `DeltaLakeFormatReader`,
  `PaimonFormatReader`). Default and explicit `"cpp"` share one entry, while
  `"rust"` caches its own `RustParquetMetadataHandle` (`Arc<ArrowReaderMetadata>`)
  independently of Arrow C++'s `::parquet::FileMetaData`.
- When no key retriever is configured, cached footer metadata is reused with zero
  footer I/O (C++ constructs a `::parquet::arrow::FileReader` from cached
  `FileMetaData`; Rust calls `RustReaderBridge::OpenWithMetadata(...)` and
  immediately disables Talon for `open_only`).
- When a key retriever is configured, footer metadata is intentionally not cached
  on either backend, so reader construction re-opens and re-verifies the footer.

## Packed Scans and Executor Ownership

`get_record_batch_reader(predicate, executor, parallelism)` accepts a
Folly keep-alive and a split target. The scan uses the supplied executor
for group opens and all `ReadNext()` rounds. Callers wait for each
operation, so the executor must be able to make progress while they wait.

`ReaderImpl::get_record_batch_reader()` selects the executor and split
target at scan creation. When the caller omits the executor, the configured
Storage reader pool supplies both values. With no pool or a single worker,
the calling thread drives the deferred work with a split target of one.
The packed reader retains only the selected executor token and split target.
Both cases use the same grouped plan.

Destroy all scans before stopping their executor or releasing the Storage
reader pool. Pool resizing changes execution capacity; the split target of
an existing scan stays fixed.

### Shared read plan

When a group needs more rows, the scan selects chunks in row-offset order
using one memory estimate across all groups. It charges the full estimated
chunk size even for a partial projection. Each empty group with remaining
data needs at least one chunk to make progress, so the batch target can
be exceeded. Splitting partitions the selected ranges without adding data.

For example, consider four files, one per group, each contributing eight
contiguous chunks. With a caller executor and a split target of eight, the
default policy splits each range in half and submits eight tasks together.
The executor determines how many can run at once.

The scan validates the results before advancing any queue or cursor. A
failed round can be retried from the same positions. Single-group predicate
scans read chunks in order on the same executor. The batched slicing path
uses unfiltered row counts and therefore cannot process these results.

## Result Ordering

Async chunk tasks are sorted by group and first chunk before submission. `collectAll()`
preserves submission order. Random reads restore the requested order and
duplicates after collecting the sorted unique chunks.

Take planning groups rows by column group and file, and splitting appends new tasks
to the task list. Completion order therefore cannot be used as output order.
Each task carries its first input position and the offsets for its rows. After `collectAll()`,
each column group's tables are concatenated and reordered with
`CopySelectedRows()` before columns are combined into the final table.

## Error Handling and Lifetime

`FOLLY_ARROW_RETURN_NOT_OK` and `FOLLY_ARROW_ASSIGN_OR_RAISE` in
`common/arrow_util.h` adapt Arrow errors to functions returning
`folly::SemiFuture<arrow::Result<T>>`. `FollyArrowErrorFuture` performs the
result-type conversion without repeating the concrete `T` at every return site.

High-level fan-in uses `folly::collectAll()`:

- It waits for every task, even when one task has already failed.
- File opens, group opens and reads report failures ahead of cancellation.
  Async chunk and take reads preserve exceptions raised by read tasks.
- File opens, synchronous reads and the metadata cache pass Arrow statuses
  through, including the status and detail in a `ParquetStatusException`.
  Callbacks that need to report a specific failure should supply a status
  with a safe message.
- When converting exceptions to Arrow, the read path reports allocation
  failure and cancellation separately. Other exceptions identify the failed
  operation without including exception text that may contain key material.
- Parallel file opens can invoke the same key retriever concurrently. The
  callback must support concurrent calls. A C callback's returned string must
  remain valid until the corresponding adapter call has decoded it.
- Reader and format-reader lifetimes are extended by captures in the relevant
  continuations or callback contexts.

There is no end-to-end cancellation bridge from the public Folly future:

- Parquet honors Arrow stop tokens for individual executor tasks, but public
  Folly cancellation is not connected to those tokens.
- Vortex discards the Tokio `JoinHandle`; dropping the Folly future does not
  cancel the Rust scan.

## Current Limitations

1. Even with asynchronous file opens, some backends perform synchronous
   filesystem or reader construction work. Cache hits can still require
   reopening a file handle.
2. Lance and Iceberg do not have native async range/take implementations.
3. On the task-based async APIs, `parallelism` is only a task-count target; it
   does not guarantee CPU concurrency or cap the number of in-flight backend
   operations. Synchronous random reads retain their separate thread-pool semantics.
4. `SplitAll` can create large future lists and repeat file or row-group work.
5. Vortex async range reads collect the complete result before completing.
6. The public async path has no end-to-end cancellation propagation.
7. Full scans wait for each round before returning a batch to the caller.
8. The public random-read APIs do not expose predicates. Full-scan predicate
   pushdown is limited to one column group and formats that implement it
   (currently Vortex). The lower-level batched synchronous and async chunk methods
   are not safe with a non-empty predicate because they slice using pre-filter
   chunk sizes.

## Test Coverage

Relevant tests include:

- `cpp/test/format/async_tasks_test.cpp`: task builders, validation, nested split
  traits, and async Arrow error macros
- `cpp/test/format/column_groups_wr_test.cpp`: task-level chunk and take execution
- `cpp/test/api_writer_reader_test.cpp` covers public async APIs, executor
  selection, scan lifetime and row alignment with both executor sources.
- `cpp/test/common/fiu_test.cpp` checks retry after a failed packed read
  with queued rows in another group.
- `cpp/test/format/parquet/folly_arrow_executor_test.cpp`: Folly-to-Arrow executor
  routing, `TransferAlways`, and direct `.get()` behavior
- `cpp/test/format/format_reader_test.cpp`: Parquet (C++ & Rust)/Vortex async open
  behavior, deferred `PlainFormat` creation, async metadata loading, C++ Parquet
  executor routing, Rust Parquet Tokio sync/async/projection/encryption/Talon
  `open_only` coverage, and synchronous creation of the Vortex large-window cached
  view
- `cpp/test/format/format_reader_cache_test.cpp`: deferred cache loading,
  same-key singleflight, sync/async interaction, cross-backend (`cpp` vs `rust`)
  cache isolation, lifetime, and failure retry
- `cpp/test/format/vortex/vortex_basic_test.cpp`: Tokio scan panic propagated
  through the async callback
- `cpp/test/format/vortex/vortex_v2_test.cpp`: async row-index validation before
  the Vortex FFI handoff

The current tests do not directly cover every split policy's final task count,
backpressure/concurrency limits, successful Vortex scan callback thread behavior,
the physical request shape produced by the 8 MiB Vortex coalescing window, a real
CRT event-loop footer read, or end-to-end cancellation.
