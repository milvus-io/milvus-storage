# OpenTelemetry for Storage reads

Milvus Storage can add its read operations to a trace created by its C++ host.
The host supplies an OpenTelemetry tracer provider and attaches the incoming
parent to the execution flow that submits Storage work. The host controls
sampling, processors, exporters, and provider shutdown.

## Host integration

Include `milvus-storage/tracing.h` and link against Storage and the matching
OpenTelemetry C++ SDK. The host configures the provider and attaches the
upstream span context around the call that submits a Storage read.

```cpp
namespace tracing = milvus_storage::tracing;

auto configured = tracing::SetTracerProvider(provider);
if (configured != tracing::TraceConfigResult::kOk) {
  // Record the configuration failure in application diagnostics.
}

{
  auto attachment = tracing::AttachParent(tracing::TraceParent(upstream_span_context));
  auto pending = reader->get_chunk_reader_async(0);
  // Storage captures this parent when composing its asynchronous work.
  auto opened = std::move(pending).via(executor).get();
  // Handle the Storage result normally.
}
```

`TraceParent` also accepts raw trace and span ID bytes, flags, tracestate, and
the remote bit. The attachment affects Storage propagation for its lifetime.
Destroy it in stack order on the same execution flow. An invalid parent masks
an enclosing Storage parent. Attach before composing an async read. The
attachment can end before the work runs on the caller's executor.

`SetTraceOptions({.io_spans = false})` suppresses physical I/O spans for
subsequent admissions. Reader and format spans stay enabled. Both configuration
setters return `TraceConfigResult` and preserve the previous setting when
configuration fails. `GetTraceFailures()` is a process-wide monotonic count of
failed optional tracing work. Storage returns the original read result when
tracing setup or observation fails.

## Span coverage and propagation

| Layer | Examples |
| --- | --- |
| Reader | Open, read, and per-file worker tasks |
| Format | Reader open and reads, including Parquet, Iceberg, Vortex, and Paimon |
| Physical I/O | Filesystem read and HEAD, S3 SDK and CRT GET and HEAD, and Talon and Rust filesystem reads |

Read spans can carry the backend, requested and returned byte counts, and the
offset. Errors carry the Arrow or Storage error classification and Storage
retryability when available. Span error attributes omit raw messages, paths,
and credentials.

Storage propagates its own context through Folly request data, the
Folly-to-Arrow executor adapter, and Rust task and poll boundaries. A shared
metadata payload carries no caller context. Vortex attributes footer and
private ZoneMap I/O to its format open. The temporary attribution ends when
that stage exits, before the reader can share the opened file and its drivers.

Each metadata lookup records a `storage.cache.lookup` event with `cache.hit` and
`cache.role` on the caller's enclosing span. Roles include `hit`, `leader`,
`follower`, and `independent` for a synchronous load that bypasses an active
async flight. The loader's physical I/O belongs to the request that started it.

## Completion and host shutdown

Storage starts spans when it admits an operation and ends them on the
operation's completion path. Native producers end spans before publishing
their results. A deferred operation captures its parent when composed and can
produce an unobserved span if the future is discarded before execution.

Use a non-blocking, non-reentrant processor such as `BatchSpanProcessor`.
`SimpleSpanProcessor` with an exporter that blocks is unsupported.
Processors must not reenter Storage from `OnStart` or `OnEnd`. Folly
`RequestContext` watchers must return normally without reentering Storage.

`SetTracerProvider(nullptr)` stops new span admissions. A replacement
applies to new spans, including children started after replacement.
Previously admitted spans keep the provider they started with through
completion. The host must retain each provider until its outstanding
Storage work and callbacks have quiesced, even after replacing it. Once
work has drained, the host flushes and shuts down the provider. Clear the
provider and quiesce calls, executor work, and native callbacks before
unloading the Storage library.

## Installed packages

The default Conan Storage target, the legacy `storage::libstorage`
component, and `libstorage.pc` carry the build requirements for the same
tracing-enabled library. Use a matching OpenTelemetry C++ version, STL ABI
setting, and compiler standard across the application and library. The
installed consumer smoke test in `cpp/scripts/test_installed_tracing.sh`
checks a host sampler and processor against a real Reader operation across
the installed shared-library boundary.
