// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

use crate::key_retriever_ffi::{
    FfiKeyRetrieverCore, KEY_NOT_FOUND, KEY_PERMISSION_DENIED, KEY_TIMED_OUT,
};
use parquet::encryption::decrypt::{FileDecryptionProperties, KeyRetriever};
use parquet::errors::{ParquetError, Result};
use std::io::{self, Write};
use std::sync::Arc;

fn validate_key_length(length: usize) -> Result<()> {
    if matches!(length, 16 | 32) {
        Ok(())
    } else {
        Err(ParquetError::General(format!(
            "Rust Parquet requires a 16 or 32 byte AES key, received {length} bytes"
        )))
    }
}

pub(crate) fn validate_writer_encryption(algorithm: &str, key: &[u8]) -> Result<()> {
    if algorithm != "AES_GCM_V1" {
        return Err(ParquetError::General(format!(
            "Rust Parquet does not support encryption algorithm {algorithm}"
        )));
    }
    validate_key_length(key.len())
}

/// Returns decryption properties for `ParquetMetaDataReader`.
///
/// Always passes a `FileDecryptionProperties` instance even when the caller did
/// not provide one: `parquet-rs` only invokes the `KeyRetriever` if the footer
/// actually carries encryption metadata, so plaintext files remain readable while
/// encrypted files (including signed plaintext footers) fail with a clear error.
pub(crate) fn build_reader_decryption_properties(
    properties: Option<&Arc<FileDecryptionProperties>>,
) -> Result<Arc<FileDecryptionProperties>> {
    struct MissingKeyRetriever;
    impl KeyRetriever for MissingKeyRetriever {
        fn retrieve_key(&self, _: &[u8]) -> Result<Vec<u8>> {
            Err(ParquetError::General(
                "encrypted Parquet file requires a key retriever".into(),
            ))
        }
    }
    match properties {
        Some(existing) => Ok(existing.clone()),
        None => FileDecryptionProperties::with_key_retriever(Arc::new(MissingKeyRetriever)).build(),
    }
}

impl KeyRetriever for FfiKeyRetrieverCore {
    fn retrieve_key(&self, key_metadata: &[u8]) -> Result<Vec<u8>> {
        self.retrieve_with(key_metadata, |result| match result {
            Ok(key) => validate_key_length(key.len())
                .inspect_err(|error| {
                    let _ = writeln!(io::stderr(), "Warning: {error}");
                })
                .map(|()| key.to_vec()),
            Err((status, diagnostic)) => {
                let reason = match status {
                    KEY_TIMED_OUT => "Rust Parquet key retrieval timed out",
                    KEY_PERMISSION_DENIED => "Rust Parquet key retrieval permission denied",
                    KEY_NOT_FOUND => "Rust Parquet key not found",
                    _ => "Rust Parquet key retrieval failed",
                };
                // parquet-rs may suppress column-key errors. Keep key material and
                // arbitrary callback diagnostics out of the log.
                let _ = writeln!(io::stderr(), "Warning: {reason} (callback status {status})");
                let detail = String::from_utf8_lossy(diagnostic);
                let message = match detail.trim() {
                    "" => reason.to_owned(),
                    detail => format!("{reason}: {detail}"),
                };
                Err(ParquetError::General(message))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key_retriever_ffi::KEY_OK;
    use std::ffi::c_void;
    use std::ptr;

    unsafe extern "C" fn test_retrieve(
        _ctx: *mut c_void,
        metadata: *const u8,
        metadata_len: usize,
        key: *mut *mut u8,
        len: *mut usize,
        _err: *mut *mut u8,
        _err_len: *mut usize,
    ) -> i32 {
        if metadata_len == 0 {
            return KEY_NOT_FOUND;
        }
        let bytes = unsafe { std::slice::from_raw_parts(metadata, metadata_len) }
            .to_vec()
            .into_boxed_slice();
        unsafe {
            *len = bytes.len();
            *key = Box::into_raw(bytes) as *mut u8;
        }
        KEY_OK
    }

    unsafe extern "C" fn test_free(key: *mut u8, len: usize) {
        if !key.is_null() {
            unsafe { drop(Box::from_raw(ptr::slice_from_raw_parts_mut(key, len))) };
        }
    }

    unsafe extern "C" fn test_drop(_ctx: *mut c_void) {}

    #[test]
    fn retriever_preserves_binary_keys_and_rejects_aes192() {
        let retriever = unsafe {
            FfiKeyRetrieverCore::new(ptr::null_mut(), test_retrieve, test_free, test_drop)
        };
        for len in [16, 32] {
            let mut key = vec![0xff; len];
            key[len / 2] = 0;
            assert_eq!(retriever.retrieve_key(&key).unwrap(), key);
        }
        let error = retriever
            .retrieve_key(b"secret-key-xxxxxxxxxxxxx")
            .unwrap_err()
            .to_string();
        assert!(error.contains("24 bytes"));
        assert!(!error.contains("secret-key"));
    }

    #[test]
    fn retriever_passes_null_for_empty_metadata_and_reports_native_status() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct State {
            status: i32,
            saw_null_metadata: AtomicBool,
        }
        unsafe extern "C" fn report_status(
            ctx: *mut c_void,
            metadata: *const u8,
            size: usize,
            _: *mut *mut u8,
            _: *mut usize,
            _: *mut *mut u8,
            _: *mut usize,
        ) -> i32 {
            let state = unsafe { &*ctx.cast::<State>() };
            state
                .saw_null_metadata
                .store(metadata.is_null() && size == 0, Ordering::Relaxed);
            state.status
        }
        for (status, message) in [
            (KEY_TIMED_OUT, "timed out"),
            (KEY_PERMISSION_DENIED, "permission denied"),
            (KEY_NOT_FOUND, "key not found"),
            (1, "key retrieval failed"),
            (99, "key retrieval failed"),
            (KEY_OK, "key retrieval failed"), // success without a key
        ] {
            let mut state = State {
                status,
                saw_null_metadata: AtomicBool::new(false),
            };
            let retriever = unsafe {
                FfiKeyRetrieverCore::new(
                    ptr::from_mut(&mut state).cast(),
                    report_status,
                    test_free,
                    test_drop,
                )
            };
            let error = retriever.retrieve_key(&[]).unwrap_err();
            assert!(state.saw_null_metadata.load(Ordering::Relaxed));
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn retriever_forwards_native_error_detail() {
        unsafe extern "C" fn fail_with_detail(
            ctx: *mut c_void,
            _: *const u8,
            _: usize,
            _: *mut *mut u8,
            _: *mut usize,
            err: *mut *mut u8,
            err_len: *mut usize,
        ) -> i32 {
            let detail = unsafe { &*ctx.cast::<&str>() };
            let bytes = detail.as_bytes().to_vec().into_boxed_slice();
            unsafe {
                *err_len = bytes.len();
                *err = Box::into_raw(bytes) as *mut u8;
            }
            1
        }

        let mut detail = "file encryption zone 17 does not match bound keyset zone 29";
        let retriever = unsafe {
            FfiKeyRetrieverCore::new(
                ptr::from_mut(&mut detail).cast(),
                fail_with_detail,
                test_free,
                test_drop,
            )
        };
        let error = retriever.retrieve_key(b"meta").unwrap_err().to_string();
        assert!(
            error.contains("Rust Parquet key retrieval failed"),
            "{error}"
        );
        assert!(
            error.contains("file encryption zone 17 does not match bound keyset zone 29"),
            "{error}"
        );

        let mut blank = "   ";
        let blank_retriever = unsafe {
            FfiKeyRetrieverCore::new(
                ptr::from_mut(&mut blank).cast(),
                fail_with_detail,
                test_free,
                test_drop,
            )
        };
        let blank_error = blank_retriever
            .retrieve_key(b"meta")
            .unwrap_err()
            .to_string();
        assert!(
            blank_error.ends_with("Rust Parquet key retrieval failed"),
            "{blank_error}"
        );
    }

    #[test]
    fn supported_writer_keys_and_algorithms() {
        for length in [16, 32] {
            validate_writer_encryption("AES_GCM_V1", &vec![0; length]).unwrap();
        }
        for length in [0, 1, 24, 33] {
            let err = validate_writer_encryption("AES_GCM_V1", &vec![b'x'; length]).unwrap_err();
            assert!(
                err.to_string()
                    .contains(&format!("received {length} bytes"))
            );
        }
        assert!(
            validate_writer_encryption("AES_GCM_CTR_V1", &[0; 16])
                .unwrap_err()
                .to_string()
                .contains("AES_GCM_CTR_V1")
        );
    }
}
