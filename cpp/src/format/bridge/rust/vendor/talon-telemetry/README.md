# Talon telemetry compatibility patch

Source: `milvus-io/talon` at `c275f27f7b791da63144994da59d9754346fe107`, matching the Storage Talon client and transport revision.

This crate backports the request-local suppression change and regression test from [milvus-io/talon#594](https://github.com/milvus-io/talon/pull/594), commit `89caf4a69a3292981c50dc4b26dbbd65a3432778`. Storage additionally uses `Mode::RequestScoped` to admit telemetry only while polling a request with an eligible parent. The request scope can allow propagation alone when the parent is unsampled or the host supplies no completion queue. Outside that scope, standalone SDK work such as membership discovery stays neutral.

The upstream source is otherwise unchanged. Workspace-inherited package and dependency settings are made explicit in Cargo.toml. The Git-source patch in the bridge manifest ensures the client, transport and Storage adapter share this one telemetry crate and its process configuration.

Remove this directory and the Cargo patch when the pinned Talon revision supports both suppression and explicit request admission. Keep the propagation and suppression integration tests.
