// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

use std::ffi::c_void;
use std::ptr;

pub(crate) const KEY_OK: i32 = 0;
#[allow(dead_code)]
pub(crate) const KEY_TIMED_OUT: i32 = 2;
#[allow(dead_code)]
pub(crate) const KEY_PERMISSION_DENIED: i32 = 3;
pub(crate) const KEY_NOT_FOUND: i32 = 4;

type KeyRetrieveFn = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    *mut *mut u8,
    *mut usize,
    *mut *mut u8,
    *mut usize,
) -> i32;
type KeyFreeFn = unsafe extern "C" fn(*mut u8, usize);
type KeyContextDropFn = unsafe extern "C" fn(*mut c_void);

/// Owns one native callback context across all asynchronous uses.
pub(crate) struct FfiKeyRetrieverCore {
    context: *mut c_void,
    retrieve_fn: KeyRetrieveFn,
    free_fn: KeyFreeFn,
    drop_context_fn: KeyContextDropFn,
}

// Safety: construction requires thread-safe, non-unwinding native callbacks.
unsafe impl Send for FfiKeyRetrieverCore {}
unsafe impl Sync for FfiKeyRetrieverCore {}

impl Drop for FfiKeyRetrieverCore {
    fn drop(&mut self) {
        unsafe { (self.drop_context_fn)(self.context) }
    }
}

struct NativeBuffer {
    ptr: *mut u8,
    len: usize,
    free: KeyFreeFn,
}

impl NativeBuffer {
    fn new(free: KeyFreeFn) -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            free,
        }
    }

    fn bytes(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            // Safety: the callback owns the allocation until our Drop calls free.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for NativeBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.free)(self.ptr, self.len) }
        }
    }
}

impl FfiKeyRetrieverCore {
    /// # Safety
    /// Each nonzero callback address must point to a function with the matching
    /// signature and ABI that meets the requirements of `new`. The opaque data
    /// pointer `context` must be valid for the supplied callbacks. For a non-null
    /// context, the caller must provide a valid `drop_context_fn` and transfer
    /// ownership of the context even if the callback table is incomplete.
    pub(crate) unsafe fn take(
        context: usize,
        retrieve_fn: usize,
        free_fn: usize,
        drop_context_fn: usize,
    ) -> anyhow::Result<Option<Self>> {
        let context = context as *mut c_void;
        // Option<extern "C" fn> represents a null function pointer as None.
        let retrieve: Option<KeyRetrieveFn> = unsafe { std::mem::transmute(retrieve_fn) };
        let free: Option<KeyFreeFn> = unsafe { std::mem::transmute(free_fn) };
        let drop_ctx: Option<KeyContextDropFn> = unsafe { std::mem::transmute(drop_context_fn) };
        match (retrieve, free, drop_ctx) {
            (None, None, None) if context.is_null() => Ok(None),
            (Some(retrieve), Some(free), Some(drop_ctx)) => Ok(Some(unsafe {
                Self::new(context, retrieve, free, drop_ctx)
            })),
            _ => {
                if !context.is_null()
                    && let Some(drop_ctx) = drop_ctx
                {
                    unsafe { drop_ctx(context) };
                }
                anyhow::bail!("incomplete key retriever callbacks");
            }
        }
    }

    /// # Safety
    /// Transfers ownership of `context` to this retriever. All callbacks must be
    /// thread-safe and must not unwind across FFI. Empty metadata is passed as
    /// `(null, 0)`. Returned non-null buffers must contain their reported number
    /// of readable bytes. The free callback is invoked exactly once for each
    /// non-null buffer on success or error and never for null pointers.
    pub(crate) unsafe fn new(
        context: *mut c_void,
        retrieve_fn: KeyRetrieveFn,
        free_fn: KeyFreeFn,
        drop_context_fn: KeyContextDropFn,
    ) -> Self {
        Self {
            context,
            retrieve_fn,
            free_fn,
            drop_context_fn,
        }
    }

    /// Convert the borrowed key or error before freeing the native buffers,
    /// including on conversion failure or unwind.
    pub(crate) fn retrieve_with<T>(
        &self,
        metadata: &[u8],
        convert: impl FnOnce(Result<&[u8], (i32, &[u8])>) -> T,
    ) -> T {
        let mut key = NativeBuffer::new(self.free_fn);
        let mut err = NativeBuffer::new(self.free_fn);
        let metadata_ptr = if metadata.is_empty() {
            ptr::null()
        } else {
            metadata.as_ptr()
        };
        let status = unsafe {
            (self.retrieve_fn)(
                self.context,
                metadata_ptr,
                metadata.len(),
                &mut key.ptr,
                &mut key.len,
                &mut err.ptr,
                &mut err.len,
            )
        };
        if status == KEY_OK && !key.ptr.is_null() {
            convert(Ok(key.bytes()))
        } else {
            convert(Err((status, err.bytes())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn retrieve_with_frees_each_non_null_buffer_once() {
        use std::cell::Cell;

        static KEY: u8 = 1;
        static ERROR: u8 = 2;
        thread_local! {
            static FREES: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
        }

        unsafe extern "C" fn retrieve(
            ctx: *mut c_void,
            _: *const u8,
            _: usize,
            key: *mut *mut u8,
            key_len: *mut usize,
            err: *mut *mut u8,
            err_len: *mut usize,
        ) -> i32 {
            let (status, has_key, has_err) = unsafe { *ctx.cast::<(i32, bool, bool)>() };
            unsafe {
                if has_key {
                    *key = ptr::from_ref(&KEY).cast_mut();
                    *key_len = 1;
                }
                if has_err {
                    *err = ptr::from_ref(&ERROR).cast_mut();
                    *err_len = 1;
                }
            }
            status
        }

        unsafe extern "C" fn record_free(buf: *mut u8, _: usize) {
            let (keys, errors, other) = FREES.get();
            FREES.set(if buf == ptr::from_ref(&KEY).cast_mut() {
                (keys + 1, errors, other)
            } else if buf == ptr::from_ref(&ERROR).cast_mut() {
                (keys, errors + 1, other)
            } else {
                (keys, errors, other + 1)
            });
        }

        unsafe extern "C" fn noop(_: *mut c_void) {}

        for case @ (status, has_key, has_err) in [
            (KEY_OK, true, false),
            (KEY_NOT_FOUND, false, true),
            (KEY_NOT_FOUND, false, false),
            (KEY_OK, true, true),
            (KEY_NOT_FOUND, true, true),
        ] {
            // The case outlives the retriever and both buffers are static.
            let ctx = ptr::from_ref(&case).cast_mut().cast();
            let core = unsafe { FfiKeyRetrieverCore::new(ctx, retrieve, record_free, noop) };
            let success = core.retrieve_with(&[], |result| result.is_ok());
            assert_eq!(success, status == KEY_OK);
            assert_eq!(FREES.take(), (has_key as usize, has_err as usize, 0));
        }
    }

    #[test]
    fn incomplete_callbacks_drop_the_context_once() {
        unsafe extern "C" fn record_drop(context: *mut c_void) {
            let calls = unsafe { &*context.cast::<AtomicUsize>() };
            calls.fetch_add(1, Ordering::Relaxed);
        }

        let calls = AtomicUsize::new(0);
        let context = ptr::from_ref(&calls) as usize;
        let drop_ctx = record_drop as *const () as usize;
        assert!(
            unsafe { FfiKeyRetrieverCore::take(0, 0, 0, 0) }
                .unwrap()
                .is_none()
        );
        assert!(unsafe { FfiKeyRetrieverCore::take(context, 0, 0, drop_ctx) }.is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }
}
