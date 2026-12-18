// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0
//! Talon SDK spans use the Storage request's C++ tracer. There is no Rust
//! exporter, global subscriber, or second host initialization API.
use super::ffi;
use opentelemetry::trace::{
    SpanBuilder, SpanContext, SpanId, SpanKind, Status, TraceContextExt, TraceFlags, TraceId,
    Tracer, noop::NoopSpan,
};
use opentelemetry::{Context, KeyValue, Value};
use std::future::Future;
use std::sync::{LazyLock, OnceLock};
use talon::{RequestOptions, TraceContext, TraceParent};
use tracing::instrument::WithSubscriber;
use tracing_opentelemetry::{OtelData, PreSampledTracer};
use tracing_subscriber::{Layer, layer::SubscriberExt};

// These C++ snapshots are immutable, retain their tracer, and expose only
// thread-safe OTel span operations. No thread-local attachment crosses Rust.
unsafe impl Send for ffi::TalonTrace {}
unsafe impl Sync for ffi::TalonTrace {}
unsafe impl Send for ffi::TalonSpan {}
unsafe impl Sync for ffi::TalonSpan {}

fn initialize_storage_talon_tracing() -> bool {
    static INITIALIZED: OnceLock<bool> = OnceLock::new();
    *INITIALIZED.get_or_init(|| {
        // Protocol capability is a deployment setting, never learned by retrying
        // a failed v2 RPC as v1. SDK recording itself follows Storage's provider.
        let v2_endpoints = std::env::var("TALON_TELEMETRY_V2_ENDPOINTS")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        talon_telemetry::configure(talon_telemetry::Config {
            mode: talon_telemetry::Mode::RequestScoped,
            max_spans_per_request: 4096,
            v2_endpoints,
            ..Default::default()
        })
        .is_ok()
    })
}

// Register the filtered subscriber once. The tracer snapshot is request-scoped.
static DISPATCH: LazyLock<tracing::Dispatch> = LazyLock::new(|| {
    tracing::Dispatch::new(
        tracing_subscriber::registry().with(
            tracing_opentelemetry::layer()
                .with_tracer(StorageTracer)
                .with_location(false)
                .with_threads(false)
                .with_tracked_inactivity(false)
                .with_filter(tracing_subscriber::filter::filter_fn(|m| {
                    m.target() == "talon_telemetry"
                })),
        ),
    )
});

tokio::task_local! {
    static REQUEST_TRACE: cxx::SharedPtr<ffi::TalonTrace>;
}

pub(super) struct RequestTrace {
    operation: talon_telemetry::Operation,
    snapshot: Option<cxx::SharedPtr<ffi::TalonTrace>>,
}
impl RequestTrace {
    pub fn capture() -> Self {
        let trace = ffi::capture_talon_trace();
        let parent = trace
            .as_ref()
            .filter(|_| initialize_storage_talon_tracing())
            .and_then(|trace| ffi::talon_trace_parent(trace).ok())
            .and_then(|carrier| {
                TraceContext::from_otel(&Context::new().with_remote_span_context(context(&carrier)))
            });
        let record = parent.as_ref().is_some_and(TraceContext::sampled);
        Self {
            operation: talon_telemetry::Operation::request(parent, record),
            snapshot: record.then_some(trace),
        }
    }
    pub fn options<'a>(&'a self, options: RequestOptions<'a>) -> RequestOptions<'a> {
        options.with_parent(
            self.operation
                .carrier()
                .map_or(TraceParent::Root, TraceParent::Explicit),
        )
    }
    pub async fn run<F: Future>(&self, future: F) -> F::Output {
        let future = self.operation.scope(future);
        match &self.snapshot {
            // Tokio reinstalls the snapshot both on poll and when dropping a
            // pending future. with_subscriber alone only covers poll.
            Some(snapshot) => {
                REQUEST_TRACE
                    .scope(snapshot.clone(), future.with_subscriber(DISPATCH.clone()))
                    .await
            }
            None => future.await,
        }
    }
}

fn context(c: &ffi::TraceCarrier) -> SpanContext {
    SpanContext::new(
        TraceId::from_bytes(c.trace_id),
        SpanId::from_bytes(c.span_id),
        TraceFlags::new(c.flags),
        c.remote,
        c.state.parse().unwrap_or_default(),
    )
}
fn carrier(c: &SpanContext) -> ffi::TraceCarrier {
    ffi::TraceCarrier {
        trace_id: c.trace_id().to_bytes(),
        span_id: c.span_id().to_bytes(),
        flags: c.trace_flags().to_u8(),
        remote: c.is_remote(),
        state: c.trace_state().header(),
    }
}
fn attributes(values: &[KeyValue]) -> Vec<ffi::SpanAttribute> {
    values
        .iter()
        .filter_map(|kv| {
            let mut value = ffi::SpanAttribute {
                key: kv.key.to_string(),
                kind: 0,
                boolean: false,
                integer: 0,
                floating: 0.0,
                text: String::new(),
            };
            match &kv.value {
                Value::Bool(v) => value.boolean = *v,
                Value::I64(v) => {
                    value.kind = 1;
                    value.integer = *v;
                }
                Value::F64(v) => {
                    value.kind = 2;
                    value.floating = *v;
                }
                Value::String(v) => {
                    value.kind = 3;
                    value.text = v.to_string();
                }
                // Talon's bounded recording API emits scalar attributes only.
                _ => return None,
            }
            Some(value)
        })
        .collect()
}

struct StorageTracer;
#[derive(Clone)]
struct StartedSpan {
    span: cxx::SharedPtr<ffi::TalonSpan>,
    context: SpanContext,
}
impl StorageTracer {
    fn start(&self, builder: &SpanBuilder, parent: &Context) -> StartedSpan {
        let native = REQUEST_TRACE
            .try_with(|trace| {
                ffi::start_talon_span(
                    trace,
                    &builder.name,
                    u8::from(builder.span_kind == Some(SpanKind::Client)),
                    &carrier(parent.span().span_context()),
                    &attributes(builder.attributes.as_deref().unwrap_or_default()),
                )
            })
            .unwrap_or_else(|_| cxx::SharedPtr::null());
        let sc = native
            .as_ref()
            .and_then(|span| ffi::talon_span_context(span).ok())
            .map(|c| context(&c))
            .unwrap_or_else(|| parent.span().span_context().clone());
        StartedSpan {
            span: native,
            context: sc,
        }
    }
    fn cached<'a>(&self, builder: &SpanBuilder, parent: &'a Context) -> Option<&'a StartedSpan> {
        parent
            .get::<StartedSpan>()
            .filter(|s| Some(s.context.span_id()) == builder.span_id)
    }
}
impl PreSampledTracer for StorageTracer {
    fn sampled_context(&self, data: &mut OtelData) -> Context {
        let started = self
            .cached(&data.builder, &data.parent_cx)
            .cloned()
            .unwrap_or_else(|| self.start(&data.builder, &data.parent_cx));
        data.builder.span_id = Some(started.context.span_id());
        data.builder.trace_id = Some(started.context.trace_id());
        let sc = started.context.clone();
        data.parent_cx = data.parent_cx.with_value(started);
        data.parent_cx.with_remote_span_context(sc)
    }
    // C++ assigns IDs and samples when sampled_context starts the actual span.
    fn new_trace_id(&self) -> TraceId {
        TraceId::INVALID
    }
    fn new_span_id(&self) -> SpanId {
        SpanId::INVALID
    }
}
impl Tracer for StorageTracer {
    type Span = NoopSpan;
    fn build_with_context(&self, builder: SpanBuilder, parent: &Context) -> Self::Span {
        // Talon calls span.context() at creation to get its wire ID. Close
        // only that native span, which keeps its original tracer through drop.
        if let Some(span) = self.cached(&builder, parent).and_then(|s| s.span.as_ref()) {
            let status = match builder.status {
                Status::Unset => 0,
                Status::Ok => 1,
                Status::Error { .. } => 2,
            };
            ffi::finish_talon_span(
                span,
                &builder.name,
                status,
                &attributes(builder.attributes.as_deref().unwrap_or_default()),
            );
        }
        // C++ has ended the span and sampled_context supplied its identity.
        NoopSpan::DEFAULT
    }
}

#[test]
fn overlapping_requests_share_dispatch_and_scope_snapshot_through_drop() {
    use futures::FutureExt;
    use tracing_subscriber::Registry;

    fn sampled() -> RequestTrace {
        let parent = TraceContext::from_w3c(
            "00-01010101010101010101010101010101-0101010101010101-01",
            None,
        );
        RequestTrace {
            operation: talon_telemetry::Operation::request(parent, true),
            // Only task-local presence matters here. The native tests exercise
            // real providers and verify the exported spans.
            snapshot: Some(cxx::SharedPtr::null()),
        }
    }
    fn registry() -> *const Registry {
        tracing::dispatcher::get_default(|d| {
            std::ptr::from_ref(d.downcast_ref::<Registry>().unwrap())
        })
    }
    struct OnCancel;
    impl Drop for OnCancel {
        fn drop(&mut self) {
            assert!(REQUEST_TRACE.try_with(|_| ()).is_ok());
        }
    }

    let first = sampled();
    let mut first_registry = None;
    let mut pending = Box::pin(first.run(async {
        let _guard = OnCancel;
        first_registry = Some(registry());
        std::future::pending::<()>().await;
    }));
    assert!(pending.as_mut().now_or_never().is_none());
    assert!(REQUEST_TRACE.try_with(|_| ()).is_err());
    let second = sampled().run(async { registry() }).now_or_never().unwrap();
    drop(pending);
    assert_eq!(first_registry, Some(second));
    assert!(REQUEST_TRACE.try_with(|_| ()).is_err());
}
