cmake_minimum_required(VERSION 3.20)
project(storage_tracing_consumer LANGUAGES CXX)

find_package(PkgConfig REQUIRED)
pkg_check_modules(STORAGE REQUIRED IMPORTED_TARGET libstorage)
pkg_get_variable(STORAGE_CXX_STANDARD libstorage cxx_standard)
find_package(Arrow CONFIG REQUIRED)
find_package(opentelemetry-cpp CONFIG REQUIRED)

add_executable(storage_tracing_consumer consumer.cc)
target_compile_features(storage_tracing_consumer PRIVATE cxx_std_${STORAGE_CXX_STANDARD})
target_link_libraries(storage_tracing_consumer PRIVATE
    PkgConfig::STORAGE arrow::arrow opentelemetry-cpp::opentelemetry_trace)
