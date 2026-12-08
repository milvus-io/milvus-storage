cmake_minimum_required(VERSION 3.20)
project(storage_tracing_consumer LANGUAGES CXX)

option(STORAGE_CONAN_PACKAGE "Use the Conan-generated Storage package target" OFF)
if(STORAGE_CONAN_PACKAGE)
    find_package(storage CONFIG REQUIRED)
    set(STORAGE_TARGET storage::storage)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(STORAGE REQUIRED IMPORTED_TARGET libstorage)
    pkg_get_variable(STORAGE_CXX_STANDARD libstorage cxx_standard)
    find_package(Arrow CONFIG REQUIRED)
    find_package(folly CONFIG REQUIRED)
    set(STORAGE_TARGET PkgConfig::STORAGE arrow::arrow Folly::folly)
endif()
find_package(opentelemetry-cpp CONFIG REQUIRED)

add_executable(storage_tracing_consumer consumer.cc)
if(NOT STORAGE_CONAN_PACKAGE)
    target_compile_features(storage_tracing_consumer PRIVATE cxx_std_${STORAGE_CXX_STANDARD})
endif()
target_link_libraries(storage_tracing_consumer PRIVATE
    ${STORAGE_TARGET} opentelemetry-cpp::opentelemetry_trace)

if(STORAGE_CONAN_PACKAGE)
    add_executable(storage_tracing_legacy_consumer consumer.cc)
    target_link_libraries(storage_tracing_legacy_consumer PRIVATE
        storage::libstorage opentelemetry-cpp::opentelemetry_trace)
endif()
