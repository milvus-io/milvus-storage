#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
results="${PWD%/*}/benchmark-results"
mkdir -p "$results"
# A failed build must not publish an earlier job's samples or report.
rm -f "$results"/{summary.json,summary.html,summary.feishu.json,registrations.txt,system-info.txt,run-{1,2,3}.{json,log}}

if [[ -f "$HOME/.venv-conan2/bin/activate" ]]; then
    source "$HOME/.venv-conan2/bin/activate"
fi

BUILD_TYPE=Release WITH_BENCHMARK=True WITH_UT=False WITH_FIU=False USE_ASAN=False \
    USE_JNI=False USE_PYTHON_BINDING=False make build 2>&1 | tee "$results/build.log"

cache=build/Release/CMakeCache.txt
{
    git rev-parse HEAD
    uname -a
    if command -v lscpu >/dev/null; then lscpu; fi
    grep -E '^(CMAKE_BUILD_TYPE|WITH_(BENCHMARK|UT|FIU|ASAN|JNI|PYTHON_BINDING)):' "$cache"
} > "$results/system-info.txt"
for setting in CMAKE_BUILD_TYPE:STRING=Release WITH_BENCHMARK:BOOL=ON WITH_UT:BOOL=OFF WITH_ASAN:BOOL=OFF; do
    if ! grep -Fxq "$setting" "$cache"; then
        echo "Expected $setting in $cache" >&2
        exit 1
    fi
done

# The job supplies the MinIO endpoint and credentials via the existing test environment.
export TEST_ENV_STORAGE_TYPE=remote
export TEST_ENV_ADDRESS="${TEST_ENV_ADDRESS:-http://127.0.0.1:9000}"
export TEST_ENV_REGION="${TEST_ENV_REGION:-us-east-1}"
unset CUSTOM_SEGMENT_PATH
export LD_LIBRARY_PATH="$PWD/build/Release/libs:$PWD/build/Release${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 benchmark/nightly.py "$results"
