find_package(benchmark REQUIRED)

# Apply the address-sanitizer flags here: the main CMakeLists.txt WITH_ASAN
# block runs after add_subdirectory(benchmark), so this subdirectory would
# otherwise snapshot CMAKE_CXX_FLAGS without -fsanitize=address. The benchmark
# executable links ASan-instrumented objects (storage_logical_proto is an
# OBJECT library folded into libmilvus-storage.so), so without the flag the
# link fails with undefined references to __asan_* under clang, which links
# the ASan runtime statically (gcc masks it via DT_NEEDED libasan.so.8).
if (WITH_ASAN)
  set(CMAKE_CXX_FLAGS
    "-fno-stack-protector -fno-omit-frame-pointer -fno-var-tracking -g -fsanitize=address ${CMAKE_CXX_FLAGS}"
  )
  set(CMAKE_C_FLAGS
    "-fno-stack-protector -fno-omit-frame-pointer -fno-var-tracking -g -fsanitize=address ${CMAKE_C_FLAGS}"
  )
endif()

# Core benchmark sources (always included)
set(BENCHMARK_SOURCES
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_main.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_logical_reader.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_wr.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_footer_size.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_compression_levels.cpp
)

# Format Layer benchmarks (format availability checked at runtime)
list(APPEND BENCHMARK_SOURCES
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_format_write.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_format_read.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_parquet_take.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_predicate.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_v2_v3.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_crt_reader.cpp
)

# Storage Layer benchmark
list(APPEND BENCHMARK_SOURCES
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_storage_layer.cpp
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_talon_reader.cpp
)

# Data loader for configurable data sources (synthetic or Milvus segment)
list(APPEND BENCHMARK_SOURCES
  ${PROJECT_SOURCE_DIR}/benchmark/benchmark_data_loader.cpp
)

# Include test helper implementation used by benchmarks
list(APPEND BENCHMARK_SOURCES "${PROJECT_SOURCE_DIR}/test/test_env.cpp")

add_executable(
  benchmark
  ${BENCHMARK_SOURCES}
)

target_link_libraries(
  benchmark milvus-storage storage_logical_proto benchmark::benchmark
)

# Include directories for benchmark headers and test helpers
target_include_directories(benchmark PUBLIC
  ${PROJECT_SOURCE_DIR}/benchmark
  ${PROJECT_SOURCE_DIR}/test/include
)
