# Rustls in Milvus Storage FIPS builds

`MILVUS_FIPS_ENABLED=ON` selects AWS-LC FIPS for clients using the bridge's
default Rustls provider on native x86-64 or arm64 Linux GNU builds. Both build
modes use the same Cargo manifest, lockfile and dependency sources, including
the existing Lance and Vortex revisions. The flag preserves the existing
format and Talon features.

For a standalone build, run `MILVUS_FIPS_ENABLED=ON make -C cpp build` in
the Linux Storage build environment. In addition to the usual dependencies,
the module build uses Go, libclang for bindgen, and GNU binutils.

## Rustls initialization

Before starting the shared Tokio runtime or constructing a Talon client, the
bridge checks the linked AWS-LC module's version (4.0.0) and FIPS mode. It
installs the upstream Rustls FIPS provider as the process default for that copy
of Rustls. A previously installed default provider causes initialization to
fail. The bridge also checks a default `ClientConfig` with `fips()`, which
includes the TLS 1.2 Extended Master Secret requirement.
[Rustls FIPS configuration](https://docs.rs/rustls/0.23.46/rustls/manual/_06_fips/index.html)

## Which connections use this setting?

- A Rustls client that uses the installed default inherits the FIPS provider.
  For example, the locked reqwest 0.13 Rustls client uses that default.
- Lance dataset reads use the Storage filesystem supplied by the caller.
  Native writes and deletes construct a Lance store. In this dependency graph,
  Paimon enables reqwest 0.12's default TLS feature. On Linux, the default
  object_store 0.13 HTTP client therefore uses native TLS/OpenSSL. In a Linux
  loopback test, its S3 client accepted static-RSA-only and CBC-only TLS 1.2
  peers with the Milvus OpenSSL FIPS configuration active. The client sets
  its own cipher list. This path needs a transport change before a deployment
  can require the Milvus ECDHE/AES-GCM TLS 1.2 policy across Storage.
- An explicitly constructed connector selects its own provider. Cloud request
  signing, credential services and separate Talon server processes need
  verification on their respective paths. The lockfile can include Ring,
  ordinary AWS-LC and native TLS. The TLS build flag does not establish which
  backend a third-party client uses for a particular connection.

## Native module and release verification

The builder verifies the source digest and builds the AWS-LC revision listed in
section 11.1 of the security policy for CMVP certificate #5596. The upstream
`aws-lc-fips-sys` binding uses its system-library interface. Storage retains
the original module archive and gives the consumer archive private link names.
This keeps Rust FIPS calls distinct from the OpenSSL calls in the same shared
library. The post-link check verifies that symbol boundary.
[AWS-LC security policy](https://csrc.nist.gov/CSRC/media/projects/cryptographic-module-validation-program/documents/security-policies/140sp5596.pdf#page=85)

Section 11.1 illustrates the static linkage check with a global
`T awslc_version_string` in the application. Storage instead verifies a local
`t milvus_storage_fips_awslc_version_string` in its shared library. Confirm
that this consumer link procedure and the deployment environment meet the
module policy before making a validation claim. Exercise the deployed data
and credential clients with both trusted and untrusted TLS peers and check
native OpenSSL in the same process.
