#!/usr/bin/env bash
set -eo pipefail

build=$(realpath "${1:?usage: test_installed_tracing.sh path/to/Release}")
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../test/tracing/installed_consumer" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/storage-tracing-install.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

source "$build/generators/conanrun.sh"
set -u
# Stage the package outside both source and build trees, including any
# absolute install destinations in embedded dependencies.
DESTDIR="$scratch/install" cmake --install "$build"
storage_pc=$(find "$scratch/install" -name libstorage.pc -print -quit)
test -n "$storage_pc"
export PKG_CONFIG_PATH="$(dirname "$storage_pc")${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$(pkg-config --variable=libdir libstorage):$build/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
pkg-config --cflags --libs libstorage

consumer_options=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$build/generators")
# Link the sanitizer runtime into the executable when Storage is instrumented.
if grep -Eiq '^WITH_ASAN:[^=]+=(on|true|1)$' "$build/CMakeCache.txt"; then
    consumer_options+=(-DCMAKE_CXX_FLAGS=-fsanitize=address)
fi
cmake -S "$source_dir" -B "$scratch/consumer" "${consumer_options[@]}"
cmake --build "$scratch/consumer"
"$scratch/consumer/storage_tracing_consumer"
