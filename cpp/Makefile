.PHONY: build deps clean test test-all test-cloud-storage \
	python-lib java-lib package \
	fix-format check-format fix-tidy check-tidy \
	check-error-ratchet update-error-ratchet \
	aws gcp azure aliyun tencent huawei

# select_compiler.sh is sourced by the conan recipes and uses bash syntax, so
# run all recipes with bash instead of the default /bin/sh (dash on Debian/Ubuntu).
SHELL := /bin/bash

TEST_THREADS ?= 4
ifneq ($(TIDY_THREADS),)
	TIDY_THREAD_PARAMETER := -j ${TIDY_THREADS}
endif

# Build options (override via env: USE_ASAN=False make build)
use_asan := $(or $(USE_ASAN),True)
with_ut := $(or $(WITH_UT),True)
with_tools := $(or $(WITH_TOOLS),False)
with_fiu := $(or $(WITH_FIU),True)
with_benchmark := $(or $(WITH_BENCHMARK),True)
build_type := $(or $(BUILD_TYPE),Release)
use_jni := $(or $(USE_JNI),False)
use_python_binding := $(or $(USE_PYTHON_BINDING),False)

# Optional compiler toolchain override for the whole build, e.g.
#   make WITH_COMPILER=gcc-15
#   make WITH_COMPILER=clang-19
# cpp/scripts/select_compiler.sh (sourced by the conan recipes below) resolves
# WITH_COMPILER into CC/CXX/CONAN_EXTRA, so both the conan dependency graph
# (conan install) and the C++ core (conan build) compile with the requested
# compiler instead of the system default. It is a no-op when WITH_COMPILER is
# unset.
WITH_COMPILER ?=

libcxx_setting = -s:h compiler.cppstd=20 -s:b compiler.cppstd=20
uname_s := $(shell uname -s)
ifeq ($(uname_s),Darwin)
	libcxx_setting = -s:h compiler.libcxx=libc++ -s:h compiler.cppstd=20 -s:b compiler.libcxx=libc++ -s:b compiler.cppstd=20
	# Ensure enough Mach-O header padding so Conan's fix_apple_shared_install_name
	# (install_name_tool) can rewrite rpaths in dependency binaries like openssl.
	export LDFLAGS := $(LDFLAGS) -headerpad_max_install_names
endif

# Common conan flags. arrow is pinned by recipe revision in conanfile.py, so
# --build=missing is enough: a matching binary from the cache/remote is reused
# instead of force-rebuilding arrow from source in every job.
# $${CONAN_EXTRA} is expanded by the recipe shell, which sources
# cpp/scripts/select_compiler.sh first; it pins the compiler settings when
# WITH_COMPILER is set and is empty otherwise.
CONAN_SETTINGS = ${libcxx_setting} -s:h build_type=${build_type} -s:b build_type=${build_type} $${CONAN_EXTRA}
CONAN_BASE = conan install .. --build=missing ${CONAN_SETTINGS}

# Resolve/install Conan dependencies only, without building the project. Used by
# the lint job to materialize the package include dirs referenced by the build
# job's compile database when the restored cache is not an exact primary-key hit.
deps:
	@WITH_COMPILER="$(WITH_COMPILER)" source $(CURDIR)/scripts/select_compiler.sh && \
	mkdir -p build && cd build && \
	${CONAN_BASE} \
	-o "&:with_ut=${with_ut}" -o "&:with_tools=${with_tools}" -o "&:with_benchmark=${with_benchmark}" -o "&:with_asan=${use_asan}" \
	-o "&:with_jni=${use_jni}" -o "&:with_python_binding=${use_python_binding}" -o "&:with_fiu=${with_fiu}"

build: deps
	# Example building debug mode: BUILD_TYPE=Debug WITH_UT=False make
	# Example building with fault injection: WITH_FIU=True make
	@echo "with_ut: ${with_ut}"
	@echo "with_tools: ${with_tools}"
	@echo "with_benchmark: ${with_benchmark}"
	@echo "use_asan: ${use_asan}"
	@echo "build_type: ${build_type}"
	@echo "use_jni: ${use_jni}"
	@echo "use_python_binding: ${use_python_binding}"
	@echo "with_fiu: ${with_fiu}"

	@WITH_COMPILER="$(WITH_COMPILER)" source $(CURDIR)/scripts/select_compiler.sh && \
	cd build && \
	conan build .. ${CONAN_SETTINGS} \
	-o "&:with_ut=${with_ut}" -o "&:with_tools=${with_tools}" -o "&:with_benchmark=${with_benchmark}" -o "&:with_asan=${use_asan}" \
	-o "&:with_jni=${use_jni}" -o "&:with_python_binding=${use_python_binding}" -o "&:with_fiu=${with_fiu}"
	@$(CURDIR)/scripts/print_compiler_version.sh ${build_type}

package: build
	mkdir -p build && cd build && \
	conan export .. --user=milvus --channel=dev

python-lib:
	@echo "Building library for Python bindings with hidden symbols..."
	@echo "with_fiu: ${with_fiu}"
	@WITH_COMPILER="$(WITH_COMPILER)" source $(CURDIR)/scripts/select_compiler.sh && \
	mkdir -p build && cd build && \
	${CONAN_BASE} \
	-o "&:with_ut=False" -o "&:with_benchmark=False" -o "&:with_asan=False" -o "&:with_jni=False" -o "&:with_jemalloc=False" \
	-o "&:with_python_binding=True" -o "&:with_fiu=${with_fiu}" \
	-o "&:with_tools=${with_tools}" && \
	conan build .. ${CONAN_SETTINGS} \
	-o "&:with_ut=False" -o "&:with_benchmark=False" -o "&:with_asan=False" -o "&:with_jni=False" -o "&:with_jemalloc=False" \
	-o "&:with_python_binding=True" -o "&:with_fiu=${with_fiu}" \
	-o "&:with_tools=${with_tools}"
	@$(CURDIR)/scripts/print_compiler_version.sh ${build_type}

java-lib:
	@echo "Building library for Java/Scala dependencies..."
	@WITH_COMPILER="$(WITH_COMPILER)" source $(CURDIR)/scripts/select_compiler.sh && \
	mkdir -p build && cd build && \
	${CONAN_BASE} \
	-o "&:with_ut=False" -o "&:with_benchmark=False" -o "&:with_asan=False" -o "&:with_jni=True" -o "&:with_jemalloc=False" \
	-o "&:with_python_binding=False" -o "&:with_fiu=${with_fiu}" && \
	conan build .. ${CONAN_SETTINGS} \
	-o "&:with_ut=False" -o "&:with_benchmark=False" -o "&:with_asan=False" -o "&:with_jni=True" -o "&:with_jemalloc=False" \
	-o "&:with_python_binding=False" -o "&:with_fiu=${with_fiu}"
	@$(CURDIR)/scripts/print_compiler_version.sh ${build_type}

clean:
	rm -rf build

test: build
	cd build/${build_type}/test && ./milvus_test && ./Test_FFI
	./build/${build_type}/test/aliyun_credentials/aliyun_credentials_test
	@if [ -x build/${build_type}/test/TalonTracingTest ]; then build/${build_type}/test/TalonTracingTest; fi

test-all: build
	./build/${build_type}/test/aliyun_credentials/aliyun_credentials_test
	# running milvus_test and Test_FFI without minio
	./build/${build_type}/test/milvus_test && ./build/${build_type}/test/Test_FFI
	@if [ -x build/${build_type}/test/TalonTracingTest ]; then build/${build_type}/test/TalonTracingTest; fi

	# use the sub-shell to split the diffent cloud env
	# running milvus_test with minio
	./scripts/setup_minio.sh
	(source ./scripts/minio_env.sh && ./build/${build_type}/test/milvus_test)
	(source ./scripts/minio_env.sh && ./build/${build_type}/test/Test_FFI)

	# running milvus_test and Test_FFI with RustFS
	bash ./scripts/setup_rustfs.sh
	(source ./scripts/rustfs_env.sh && ./build/${build_type}/test/milvus_test)
	(source ./scripts/rustfs_env.sh && ./build/${build_type}/test/Test_FFI)

	# running milvus_test with azurite
	./scripts/setup_azurite.sh
	(source ./scripts/azurite_env.sh && ./build/${build_type}/test/milvus_test)
	(source ./scripts/azurite_env.sh && ./build/${build_type}/test/Test_FFI)

# Test cloud storage with all providers or a specific one
# Usage: make test-cloud-storage     # Test all cloud providers
#        make test-cloud-storage aws  # Test AWS only
#        make test-cloud-storage gcp  # Test GCP only
# Available providers: aws, gcp, azure, aliyun, tencent, huawei
test-cloud-storage: build
	@if [ -n "$(filter aws gcp azure aliyun tencent huawei, $(MAKECMDGOALS))" ]; then \
		PROVIDER=$(filter aws gcp azure aliyun tencent huawei, $(MAKECMDGOALS)); \
		echo "Testing specific cloud provider: $$PROVIDER"; \
		bash test/packed/run_cloud_test.sh $$PROVIDER; \
	else \
		echo "Testing all cloud providers"; \
		bash test/packed/run_cloud_test.sh; \
	fi

# Individual cloud provider targets
aws gcp azure aliyun tencent huawei: test-cloud-storage

# Source directories for formatting
FORMAT_DIRS := ./src ./include ./test ./benchmark
FORMAT_FIND = $(foreach dir,$(FORMAT_DIRS),\
	find $(dir) -type f \( ! -name "*.pb.h" \) \( -iname "*.c" -o -iname "*.h" -o -iname "*.cpp" \))

fix-format:
	@set -e; for dir in $(FORMAT_DIRS); do \
		find $$dir -type f \( ! -name "*.pb.h" \) \( -iname "*.c" -o -iname "*.h" -o -iname "*.cpp" \) -exec clang-format -i {} +; \
	done

check-format:
	@set -e; for dir in $(FORMAT_DIRS); do \
		find $$dir -type f \( ! -name "*.pb.h" \) \( -iname "*.c" -o -iname "*.h" -o -iname "*.cpp" \) -exec clang-format --dry-run --Werror {} +; \
	done

check-error-ratchet:
	@bash scripts/error_handling_ratchet.sh check

update-error-ratchet:
	@bash scripts/error_handling_ratchet.sh update

check-tidy:
	python3 ./scripts/run-clang-tidy.py -p build/${build_type} ${TIDY_FILES}

fix-tidy:
	python3 ./scripts/run-clang-tidy.py -fix -p build/${build_type}
