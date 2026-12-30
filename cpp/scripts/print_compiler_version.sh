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

# Report the compiler the build actually used, so callers can confirm a
# WITH_COMPILER/CONAN_PROFILE/update-alternatives override took effect.
# Conan's toolchain sets the compiler as a plain variable
# (set(CMAKE_CXX_COMPILER "g++-15")) rather than a CMake cache FILEPATH entry,
# so check the generated toolchain first, then the cache, then PATH.
# Usage: print_compiler_version.sh [build_type]   (default: Release)

build_type="${1:-Release}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "${script_dir}")"
toolchain_file="${repo_root}/build/${build_type}/generators/conan_toolchain.cmake"
cache_file="${repo_root}/build/${build_type}/CMakeCache.txt"
cxx_compiler=""
if [ -f "${toolchain_file}" ]; then
    cxx_compiler="$(sed -n 's/^set(CMAKE_CXX_COMPILER "\(.*\)")/\1/p' "${toolchain_file}" | head -n1)"
fi
if [ -z "${cxx_compiler}" ] && [ -f "${cache_file}" ]; then
    cxx_compiler="$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "${cache_file}" | head -n1)"
fi
if [ -z "${cxx_compiler}" ]; then
    cxx_compiler="${CXX:-$(command -v c++ 2>/dev/null || true)}"
fi
if [ -n "${cxx_compiler}" ] && command -v "${cxx_compiler}" >/dev/null 2>&1; then
    echo "Build succeeded with compiler: ${cxx_compiler} ($("${cxx_compiler}" --version 2>/dev/null | head -n1))"
else
    echo "Build succeeded (could not determine compiler version)"
fi
