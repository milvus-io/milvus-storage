// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0

use crate::rust_runtime_ffi::TraceContext;
pub(crate) use crate::rust_runtime_ffi::capture_trace_context as capture;
use futures::future::BoxFuture;
use std::ffi::c_void;
use std::future::Future;
use std::mem::MaybeUninit;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, LazyLock};
use vortex::io::runtime::{AbortHandleRef, Executor, Handle};

// C++ owns immutable context snapshots. shared_ptr Clone/Drop performs the
// retain/release; no OTel provider or ABI value crosses into Rust.
unsafe impl Send for TraceContext {}
unsafe impl Sync for TraceContext {}

unsafe extern "C" {
    fn loon_storage_with_trace_context(
        context: *const c_void,
        call: extern "C" fn(*mut c_void),
        state: *mut c_void,
    );
}

fn with_context<F: FnOnce() -> R, R>(context: &cxx::SharedPtr<TraceContext>, task: F) -> R {
    struct Call<F, R> {
        task: Option<F>,
        result: MaybeUninit<std::thread::Result<R>>,
    }

    extern "C" fn run<F: FnOnce() -> R, R>(state: *mut c_void) {
        // The C++ scope synchronously invokes this once with the live Call.
        let state = unsafe { &mut *state.cast::<Call<F, R>>() };
        let result = panic::catch_unwind(AssertUnwindSafe(|| (state.task.take().unwrap())()));
        state.result.write(result);
    }

    let mut state = Call { task: Some(task), result: MaybeUninit::uninit() };
    // The snapshot and call state remain live until the C++ scope restores the
    // previous context. Propagate a panic only after that restoration.
    unsafe {
        loon_storage_with_trace_context(context.as_ptr().cast(), run::<F, R>, (&mut state as *mut Call<F, R>).cast());
        match state.result.assume_init() {
            Ok(result) => result,
            Err(payload) => panic::resume_unwind(payload),
        }
    }
}

pub(crate) fn instrument<F: Future>(future: F) -> impl Future<Output = F::Output> {
    instrument_with(capture(), future)
}

pub(crate) fn neutral<F: Future>(future: F) -> impl Future<Output = F::Output> {
    instrument_with(cxx::SharedPtr::null(), future)
}

pub(crate) fn instrument_with<F: Future>(
    context: cxx::SharedPtr<TraceContext>,
    future: F,
) -> impl Future<Output = F::Output> {
    async move {
        // Pin inside the wrapper's state rather than adding a heap allocation
        // for every future, including futures with tracing disabled.
        futures::pin_mut!(future);
        futures::future::poll_fn(move |cx| {
            // The guard is local to each poll, including Pending/unwinding.
            // Empty snapshots still mask an unrelated worker-thread parent.
            with_context(&context, || future.as_mut().poll(cx))
        })
        .await
    }
}
pub(crate) fn bind<F, R>(task: F) -> impl FnOnce() -> R + Send
where
    F: FnOnce() -> R + Send,
{
    let context = capture();
    move || with_context(&context, task)
}

// Match Vortex's Tokio scheduling and profiling labels, submitting the tracing
// wrapper directly to Tokio so an already boxed Vortex task is not boxed again.
// Empty snapshots still attach on every poll/task to mask foreign parents.
struct TracedExecutor(tokio::runtime::Handle);
impl Executor for TracedExecutor {
    fn spawn(&self, future: BoxFuture<'static, ()>) -> AbortHandleRef {
        let future = instrument(future);
        #[cfg(unix)]
        let future = {
            use custom_labels::asynchronous::Label;
            future.with_current_labels()
        };
        Box::new(self.0.spawn(future).abort_handle())
    }
    fn spawn_cpu(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
        let task = bind(task);
        let future = async move { task() };
        #[cfg(unix)]
        let future = {
            use custom_labels::asynchronous::Label;
            future.with_current_labels()
        };
        Box::new(self.0.spawn(future).abort_handle())
    }
    fn spawn_blocking_io(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
        let task = bind(task);
        #[cfg(unix)]
        let task = {
            let mut labels = custom_labels::Labelset::clone_from_current();
            move || labels.enter(task)
        };
        Box::new(self.0.spawn_blocking(task).abort_handle())
    }
}
static VORTEX_EXECUTOR: LazyLock<Arc<dyn Executor>> =
    LazyLock::new(|| Arc::new(TracedExecutor(crate::TOKIO_RT.handle().clone())));

pub(crate) fn vortex_task_handle() -> Handle {
    Handle::new(Arc::downgrade(&VORTEX_EXECUTOR))
}
