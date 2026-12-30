#!/usr/bin/env bash
# Copyright 2026 Zilliz
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Source this script (do not execute it) to resolve WITH_COMPILER into the
# compiler toolchain environment for the whole build. When WITH_COMPILER is
# set (e.g. gcc-15, clang-19), it exports CC, CXX and CONAN_EXTRA so both the
# conan dependency graph (conan install) and the C++ core build (conan build)
# compile with the requested compiler instead of the system default:
#
#   make WITH_COMPILER=gcc-15
#   make WITH_COMPILER=clang-19
#
# Supported forms: gcc-<major>, clang-<major>.
#
# The compiler binaries must be installed and reachable under their versioned
# names (gcc-N/g++-N, clang-N/clang++-N on Linux; llvm@N via Homebrew on
# macOS). CONAN_EXTRA pins the compiler in Conan settings (-s) and hands the
# exact executables to the CMake toolchain via tools.build:compiler_executables
# (-c), so cmake uses the requested compiler rather than the first gcc/clang
# on PATH. When WITH_COMPILER is unset this script is a no-op.

if [[ -z "${WITH_COMPILER:-}" ]]; then
    # Drop any CONAN_EXTRA inherited from the caller environment so a stale
    # compiler selection from an earlier source cannot leak into conan settings.
    unset CONAN_EXTRA
    return 0
fi

case "${WITH_COMPILER}" in
    gcc-*) WITH_COMPILER_TYPE="gcc" ;;
    clang-*) WITH_COMPILER_TYPE="clang" ;;
    *)
        echo "ERROR: WITH_COMPILER must be of the form gcc-<version> or clang-<version>, got '${WITH_COMPILER}'" >&2
        return 1
        ;;
esac
WITH_COMPILER_VERSION="${WITH_COMPILER#${WITH_COMPILER_TYPE}-}"
if [[ ! "${WITH_COMPILER_VERSION}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: WITH_COMPILER version must be numeric, got '${WITH_COMPILER_VERSION}'" >&2
    return 1
fi

resolve_tool() {
    local name="$1"
    local path
    path="$(command -v "${name}" 2>/dev/null || true)"
    if [[ -z "${path}" && -x "/usr/bin/${name}" ]]; then
        path="/usr/bin/${name}"
    fi
    printf '%s' "${path}"
}

# Keep the JSON value free of spaces so it survives shell word-splitting after
# the Makefile expands ${CONAN_EXTRA}; quotes are not re-interpreted then.
case "${WITH_COMPILER_TYPE}" in
    gcc)
        if [[ "$(uname -s)" == "Darwin" ]]; then
            echo "ERROR: WITH_COMPILER=gcc is not supported on macOS: the C++ build requires the Homebrew LLVM/clang toolchain; use WITH_COMPILER=clang-<version>." >&2
            return 1
        fi
        CC="$(resolve_tool "gcc-${WITH_COMPILER_VERSION}")"
        CXX="$(resolve_tool "g++-${WITH_COMPILER_VERSION}")"
        CONAN_EXTRA="-s compiler=gcc -s compiler.version=${WITH_COMPILER_VERSION} -s compiler.libcxx=libstdc++11 -c tools.build:compiler_executables={\"c\":\"gcc-${WITH_COMPILER_VERSION}\",\"cpp\":\"g++-${WITH_COMPILER_VERSION}\"}"
        ;;
    clang)
        if [[ "$(uname -s)" == "Darwin" ]]; then
            llvm_prefix="$(brew --prefix "llvm@${WITH_COMPILER_VERSION}" 2>/dev/null || true)"
            if [[ -z "${llvm_prefix}" ]]; then
                echo "ERROR: WITH_COMPILER=clang-${WITH_COMPILER_VERSION} requires llvm@${WITH_COMPILER_VERSION} (brew install llvm@${WITH_COMPILER_VERSION})" >&2
                return 1
            fi
            CC="${llvm_prefix}/bin/clang"
            CXX="${llvm_prefix}/bin/clang++"
            CONAN_EXTRA="-s compiler=clang -s compiler.version=${WITH_COMPILER_VERSION} -s compiler.libcxx=libc++ -c tools.build:compiler_executables={\"c\":\"${CC}\",\"cpp\":\"${CXX}\"}"
        else
            CC="$(resolve_tool "clang-${WITH_COMPILER_VERSION}")"
            CXX="$(resolve_tool "clang++-${WITH_COMPILER_VERSION}")"
            CONAN_EXTRA="-s compiler=clang -s compiler.version=${WITH_COMPILER_VERSION} -s compiler.libcxx=libstdc++11 -c tools.build:compiler_executables={\"c\":\"clang-${WITH_COMPILER_VERSION}\",\"cpp\":\"clang++-${WITH_COMPILER_VERSION}\"}"
        fi
        ;;
esac

if [[ -z "${CC}" || -z "${CXX}" ]]; then
    echo "ERROR: WITH_COMPILER=${WITH_COMPILER}: ${WITH_COMPILER_TYPE}-${WITH_COMPILER_VERSION} compiler binaries not found on PATH (looked for ${WITH_COMPILER_TYPE}-${WITH_COMPILER_VERSION})" >&2
    return 1
fi
if [[ ! -x "${CC}" || ! -x "${CXX}" ]]; then
    echo "ERROR: WITH_COMPILER=${WITH_COMPILER}: '${CC}' / '${CXX}' not executable" >&2
    return 1
fi

export CC CXX CONAN_EXTRA
echo "WITH_COMPILER=${WITH_COMPILER}: CC=${CC} CXX=${CXX}"
echo "CONAN_EXTRA=${CONAN_EXTRA}"
return 0
