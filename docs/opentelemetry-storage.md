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
| Reader | Open, read, worker tasks, and result assembly |
| Format | Reader open and reads, including Parquet, Iceberg, Vortex, and Paimon |
| Physical I/O | Filesystem read and HEAD, S3 CRT backend GET and HEAD, and Talon and Rust filesystem reads |

Read spans can carry the backend, requested and returned byte counts, and the
offset. Errors carry the Arrow or Storage error classification and Storage
retryability when available. Span error attributes omit raw messages, paths,
and credentials.

Storage propagates its own context through Folly request data, the
Folly-to-Arrow executor adapter, and Rust task and poll boundaries. A shared
metadata payload carries no caller context. Vortex attributes footer and
private ZoneMap I/O to its format open. The temporary attribution ends when
that stage exits, before the reader can share the opened file and its drivers.

Metadata singleflight records `cache.hit` and `cache.role` on the caller's
enclosing span once the cache result is visible. Async follower attributes
are recorded before handing the result to each follower's future.
Roles include `hit`, `leader`, `follower`, and `independent` for a synchronous
load that bypasses an active async flight. Loader I/O can still have spans.
Their SDK hooks run on the tracing worker so a hook can reenter the cache
without holding up the loader.

## Native completion and shutdown

Storage owns the completion worker. Native producers record the end time and
result classification before publishing the business completion. The worker
ends the span using that timestamp and releases its SDK ownership off the
producer thread. Deferred operations also finish there because a continuation
can run inline on a native producer thread. Observation of an accepted read
continues after the consumer drops its future. Abandoned producer records settle
independently of context snapshots captured for propagation.

`SetTracerProvider(nullptr)` stops new span admissions. Replacing a provider
uses the new provider for subsequent admissions, including new children of an
already admitted parent. Previously admitted spans retain their original
provider through completion. Reset and replacement return without waiting for
a processor or exporter. The worker retires Storage's SDK references once
their operations have finished.

Keep the application's provider and processors available for the spans it
wants to collect during shutdown. The host owns any explicit SDK flush or
shutdown. Quiesce Storage calls, executor work, and native callbacks before
unloading the Storage library. Its runtime seals and joins the tracing worker
during teardown.

## Installed packages

The default Conan Storage target, the legacy `storage::libstorage`
component, and `libstorage.pc` carry the build requirements for the same
tracing-enabled library. Use a matching OpenTelemetry C++ version, STL ABI
setting, and compiler standard across the application and library. The
installed consumer smoke test in `cpp/scripts/test_installed_tracing.sh`
checks a host sampler and processor against a real Reader operation across
the installed shared-library boundary.
