// Copyright 2026 Zilliz
// SPDX-License-Identifier: Apache-2.0

use crate::rust_runtime_ffi::TraceContext;
use crate::rust_runtime_ffi::capture_trace_context;
use std::ffi::c_void;
use std::future::Future;
use std::mem::MaybeUninit;
use std::panic::{self, AssertUnwindSafe};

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

    let mut state = Call {
        task: Some(task),
        result: MaybeUninit::uninit(),
    };
    // The snapshot and call state remain live until the C++ scope restores the
    // previous context. Propagate a panic only after that restoration.
    unsafe {
        loon_storage_with_trace_context(
            context.as_ptr().cast(),
            run::<F, R>,
            (&mut state as *mut Call<F, R>).cast(),
        );
        match state.result.assume_init() {
            Ok(result) => result,
            Err(payload) => panic::resume_unwind(payload),
        }
    }
}

pub(crate) fn instrument<F: Future>(future: F) -> impl Future<Output = F::Output> {
    let context = capture_trace_context();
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
    let context = capture_trace_context();
    move || with_context(&context, task)
}
