#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 || -e "$1" ]]; then
    printf 'Usage: %s <new-output-directory> <bindgen> <nm> <objcopy>\n' "$0" >&2
    exit 2
fi
output="$(realpath -m "$1")"
bindgen=$2
nm_tool=$3
objcopy_tool=$4
parent="$(dirname "$output")"
mkdir -p "$parent"
workspace="$(mktemp -d "$parent/awslc-fips-build.XXXXXX")"
trap 'rm -rf "$workspace"' EXIT

commit=1276fc7d9cd0f509000294e9657914c3a23e65d2
source_sha256=33b5443d2213bfca45071b300daeb45decf13e3b46f726890b48d6267968f049
sys_crate=aws-lc-fips-sys-0.14.2
sys_crate_sha256=03367707e92796b190a4207d4d39b0a4271d574503d2969c2b0cfbf5c87658ee
symbol_prefix=milvus_storage_fips_

# Optional local cache mirrors must contain the same verified inputs.
if [[ -n "${AWS_LC_FIPS_SOURCE_ARCHIVE:-}" ]]; then
    cp "$AWS_LC_FIPS_SOURCE_ARCHIVE" "$workspace/aws-source.zip"
else
    curl --fail --location --retry 3 "https://codeload.github.com/aws/aws-lc/zip/$commit" \
        --output "$workspace/aws-source.zip"
fi
if [[ -n "${AWS_LC_FIPS_SYS_CRATE_ARCHIVE:-}" ]]; then
    cp "$AWS_LC_FIPS_SYS_CRATE_ARCHIVE" "$workspace/sys.crate"
else
    curl --fail --location --retry 3 "https://static.crates.io/crates/aws-lc-fips-sys/$sys_crate.crate" \
        --output "$workspace/sys.crate"
fi
printf '%s  %s\n' "$source_sha256" "$workspace/aws-source.zip" \
    "$sys_crate_sha256" "$workspace/sys.crate" | sha256sum --check
unzip -q "$workspace/aws-source.zip" -d "$workspace"
tar -xf "$workspace/sys.crate" -C "$workspace" "$sys_crate/include/rust_wrapper.h"

# NIST CMVP #5596 security policy §11.1.
# Use an out-of-tree build and leave the source and flags intact.
source_dir="$workspace/aws-lc-$commit"
build_dir="$workspace/build"
output_dir="$workspace/output"
env -u CFLAGS -u CPPFLAGS -u CXXFLAGS -u LDFLAGS cmake \
    -S "$source_dir" -B "$build_dir" -DFIPS=1 -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$build_dir" --parallel "${AWS_LC_FIPS_BUILD_JOBS:-4}"
test "$("$build_dir/tool/bssl" isfips)" = 1
test "$("$build_dir/tool/bssl" version)" = 4.0.0
validated_dir="$output_dir/validated"
cmake --install "$build_dir" --prefix "$validated_dir"
for library in lib64/libcrypto.a lib/libcrypto.a; do
    if [[ -f "$validated_dir/$library" ]]; then
        ln -s "$library" "$validated_dir/libcrypto.a"
        break
    fi
done
test -r "$validated_dir/libcrypto.a"

# Keep the verified archive intact. Give its consumer copy distinct ELF
# symbol names so OpenSSL callers cannot resolve against AWS-LC during linking.
symbols="$workspace/awslc-symbols.txt"
"$nm_tool" --just-symbols --extern-only --defined-only "$validated_dir/libcrypto.a" |
    awk -v prefix="$symbol_prefix" 'NF == 1 && $1 !~ /:$/ { print $1, prefix $1 }' |
    LC_ALL=C sort -u > "$symbols"
grep -qx "FIPS_mode ${symbol_prefix}FIPS_mode" "$symbols"
grep -qx "BORINGSSL_integrity_test ${symbol_prefix}BORINGSSL_integrity_test" "$symbols"

mkdir -p "$output_dir/lib"
"$objcopy_tool" --redefine-syms="$symbols" \
    "$validated_dir/libcrypto.a" "$output_dir/lib/libcrypto-awslc.a"

# The sys crate compiles a C link probe and startup check. Its consumer-only
# wrapper supplies the two link names while including the original header.
include_dir="$output_dir/include/openssl"
mkdir -p "$include_dir"
for header in "$validated_dir"/include/openssl/*; do
    name=${header##*/}
    if [[ "$name" != crypto.h ]]; then
        ln -s "../../validated/include/openssl/$name" "$include_dir/$name"
    fi
done
cat > "$include_dir/crypto.h" <<EOF
#ifndef MILVUS_STORAGE_AWS_LC_FIPS_CRYPTO_H
#define MILVUS_STORAGE_AWS_LC_FIPS_CRYPTO_H
#define FIPS_mode ${symbol_prefix}FIPS_mode
#define BORINGSSL_integrity_test ${symbol_prefix}BORINGSSL_integrity_test
#include "../../validated/include/openssl/crypto.h"
#endif
EOF

test "$("$bindgen" --version)" = 'bindgen 0.72.1'
"$bindgen" \
    --prefix-link-name "$symbol_prefix" \
    --allowlist-file '.*/openssl(/[^/]+)+\.h' \
    --allowlist-file '.*/rust_wrapper\.h' \
    --rustified-enum point_conversion_form_t \
    --default-macro-constant-type signed \
    --with-derive-default --with-derive-partialeq --with-derive-eq \
    --rust-target 1.70 --formatter rustfmt --output "$output_dir/aws-bindings.rs" \
    "$workspace/$sys_crate/include/rust_wrapper.h" -- -I"$validated_dir/include"

# Package only after the source check, FIPS check and binding generation pass.
mv -T -- "$output_dir" "$output"
printf 'AWS-LC FIPS 4.0.0 installed under %s\n' "$output"
