# OpenTelemetry for Storage reads

The C++ host supplies a tracer provider and attaches an upstream context before
submitting a Storage read. The host controls sampling, export, and shutdown.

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

`storage.read` measures scan batch reads, chunk reads, and row takes through
their results, including assembly and early errors. When the entry dispatches
column-group work, `storage.read_task` spans sit below the entry span, sometimes
under an additional synchronous column-group `storage.read`. A single-chunk
read uses its column-group `storage.read` directly. Reads of already buffered
scan batches may finish without a task.

Storage filesystem decorators produce spans for file opens, metadata and size
operations, and reads. A `storage.fs.read` inherits the submitting task's parent
context even when tasks share a file handle. Filesystem read spans carry the
backend, requested and returned bytes, and offsets where available. Errors
carry a status classification and omit diagnostic messages.
`SetTraceOptions({.io_spans = false})` suppresses filesystem spans.
`GetTraceFailures()` counts optional tracing failures.

Folly request data, the Folly-to-Arrow adapter, and Rust tasks carry per-call
context. Shared metadata, file handles, and Vortex segment drivers are
caller-neutral. Vortex footer I/O can inherit the opener through the C
filesystem API. Segment reads driven by the shared Vortex queue have no
request context. Talon file reads use the original file handle because Talon
control requires its concrete identity. Its filesystem opens and stats can
still produce spans.

Use a nonblocking, nonreentrant processor such as `BatchSpanProcessor`, and
have Folly request-context watchers return normally without reentering
Storage. Async filesystem spans finish in Arrow completion callbacks.
`SetTracerProvider(nullptr)` stops new spans. Keep a previous provider alive
until its outstanding work and callbacks finish, then flush and shut it down.

Conan targets `storage::storage` and `storage::libstorage` and the
`libstorage.pc` package carry the selected OpenTelemetry STL ABI. Build the
application against the matching SDK and C++ standard. The installed consumer
smoke test opens and reads a local file through the installed library.
