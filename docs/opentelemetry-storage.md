# OpenTelemetry for Storage reads

The C++ host supplies a tracer provider and attaches an upstream context before
submitting a Storage read. For filesystem spans, configure the provider with
I/O spans enabled (the default) before creating readers or otherwise creating
or caching filesystems. The host controls sampling, export, and shutdown.

```cpp
#include <milvus-storage/tracing.h>

namespace tracing = milvus_storage::tracing;

auto configured = tracing::SetTracerProvider(provider);
if (configured == tracing::TraceConfigResult::kOk) {
  auto parent = tracing::AttachParent(tracing::TraceParent(upstream_span_context));
  auto pending = reader->take_async(row_indices, parallelism);
  auto result = std::move(pending).via(executor).get();
}
```

Attach the parent when composing asynchronous work. Attachments restore the
previous context in stack order on the same execution flow. An invalid parent
masks an enclosing Storage parent. Without a provider or a valid attached
parent, Storage emits no spans.

`storage.read` measures packed scan batch reads, chunk reads, and row takes
through their results, including assembly and early errors. When the entry
dispatches column-group work, `storage.read_task` spans sit below it, sometimes
under an additional synchronous column-group `storage.read`. A single-chunk
read uses its column-group `storage.read` directly. Reads of already buffered
scan batches may finish without a task.

Storage filesystem decorators produce spans for file opens, metadata and size
operations, and reads. A `storage.fs.read` is a child of the task that submits
it, including when tasks share a file handle. Filesystem read spans carry the
backend, requested and returned bytes, and offsets where available. Errors
carry a status classification and omit diagnostic messages.
`SetTraceOptions({.io_spans = false})` suppresses new filesystem spans on
existing decorators and skips decoration for new filesystems. Re-enabling
I/O spans resumes tracing on decorated filesystems. Existing undecorated
filesystems, including cached entries, need to be recreated to emit spans.
`GetTraceFailures()` counts optional tracing failures.

Folly request data, the Folly-to-Arrow adapter, and Rust tasks carry per-call
context. Shared metadata, file handles, and Vortex segment drivers are
caller-neutral. Vortex footer I/O can inherit the opener through the C
filesystem API. Segment reads driven by the shared Vortex queue have no
request context. Talon file reads use the original file handle because Talon
control requires its concrete identity. Its filesystem opens and stats can
still produce spans.

Talon SDK stat, read, load, and batch load capture the current Storage parent
and provider before submission to Tokio. Shared clients and readers keep no
request trace state. Each read retains its own parent while waiting for shared
file metadata. The host provider samples SDK spans under the
`milvus-storage` scope, and Talon uses the resulting span IDs and sampling
flags in RPCs. An unsampled upstream parent can propagate without recording.
Without a provider or a valid parent, the request has no Talon trace. Background
membership discovery remains independent of the caller.

Set `TALON_TELEMETRY_V2_ENDPOINTS` to a comma-separated list of endpoints
that support Talon v2, or `*` when all endpoints support it. Talon reads this
setting at the first traced request. The allowlist controls wire propagation
independently of local recording. Existing namespace and credential broker
protocol requirements still apply.

Use a nonblocking, nonreentrant processor such as `BatchSpanProcessor`, and
have Folly request-context watchers return normally without reentering
Storage. Pending async filesystem reads, metadata, and size operations use
the Arrow callback time as the span end time and hand span finalization off to
an existing Arrow pool when available.
`SetTracerProvider(nullptr)` stops new spans. Submitted Talon requests retain
their provider snapshot through completion. Keep a previous provider alive
until its outstanding work and callbacks finish, then flush and shut it down.

The Rust bridge and the Talon SDK share the upstream `talon-telemetry` crate
in request-scoped mode. Recording requests share one filtered subscriber.
The bridge scopes the provider snapshot to each future's polls and drop.
The host provider times and exports the spans, including cancelled RPCs.

Conan targets `storage::storage` and `storage::libstorage` and the
`libstorage.pc` package carry the selected OpenTelemetry STL ABI. Build the
application against the matching SDK and C++ standard. The installed consumer
smoke test opens and reads a local file through the installed library.
