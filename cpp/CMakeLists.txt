cmake_minimum_required(VERSION 3.20.0)

project(milvus-storage VERSION 0.1.0)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(WITH_UT "Build the testing tree." OFF)
option(WITH_TOOLS "Build command-line fixture tools." OFF)
option(WITH_ASAN "Build with address sanitizer." OFF)
option(WITH_BENCHMARK "Build with micro benchmark." ON)
option(WITH_JNI "Build with JNI library." OFF)
option(WITH_PYTHON_BINDING "Build for Python bindings with hidden symbols." OFF)
option(WITH_FIU "Build with fault injection support (libfiu)." OFF)
option(ARROW_WITH_JEMALLOC "Build with jemalloc." OFF)

include(GNUInstallDirs)

find_package(Boost REQUIRED)
find_package(fmt REQUIRED)
find_package(folly REQUIRED)
find_package(glog REQUIRED)
find_package(prometheus-cpp REQUIRED)
find_package(Arrow REQUIRED)
# Support both Conan (lowercase) and system (mixed-case) variable names
if(NOT Arrow_INCLUDE_DIRS AND arrow_INCLUDE_DIRS)
  set(Arrow_INCLUDE_DIRS ${arrow_INCLUDE_DIRS})
endif()
include_directories(${Arrow_INCLUDE_DIRS})

# CONFIG mode: use Conan CMakeDeps-generated Azure config instead of
# Arrow's bundled FindAzure.cmake module, which doesn't propagate
# include directories from Conan's package cache.
find_package(Azure REQUIRED CONFIG)
find_package(Protobuf REQUIRED CONFIG)
find_package(nlohmann_json REQUIRED CONFIG)
find_package(opentelemetry-cpp REQUIRED)
# The Conan component omits the STL ABI definition used by its own SDK.
if(NOT STORAGE_OTEL_STL_VERSION MATCHES "^20(14|17|20|23)$")
  message(FATAL_ERROR "Set STORAGE_OTEL_STL_VERSION to the STL ABI of the selected OpenTelemetry SDK (normally set by Conan)")
endif()
if(STORAGE_OTEL_STL_VERSION GREATER_EQUAL 2023)
  set(CMAKE_CXX_STANDARD 23)
endif()
target_compile_definitions(opentelemetry-cpp::opentelemetry_common INTERFACE
    OPENTELEMETRY_STL_VERSION=${STORAGE_OTEL_STL_VERSION})
target_compile_features(opentelemetry-cpp::opentelemetry_common INTERFACE cxx_std_${CMAKE_CXX_STANDARD})
find_package(google-cloud-cpp REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(CURL REQUIRED)
find_package(AWSSDK REQUIRED CONFIG)
find_package(aws-c-io REQUIRED CONFIG)
find_package(aws-c-http REQUIRED CONFIG)
find_package(aws-c-s3 REQUIRED CONFIG)
include(cmake/libmilvus-common.cmake)
find_package(libavrocpp QUIET)
if(NOT libavrocpp_FOUND)
  find_package(avro-cpp REQUIRED)
endif()

if(TARGET libavrocpp::libavrocpp)
  set(AVRO_TARGET libavrocpp::libavrocpp)
elseif(TARGET avro-cpp::avrocpp)
  set(AVRO_TARGET avro-cpp::avrocpp)
else()
  set(AVRO_TARGET avro-cpp::avrocpp_s)
endif()

# Configure the SDK header overlay before dependent targets and subdirectories.
include(ExtendS3CrtClient.cmake)

# Rust bridge for Vortex and Lance formats (always built)
set(RUST_BRIDGE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/src/format/bridge/rust)
set(CORROSION_FEATURES talon)
add_subdirectory(${RUST_BRIDGE_PATH})

list(APPEND LINK_LIBS prsbridge)
list(APPEND INCLUDE_PATHS ${RUST_BRIDGE_PATH}/include/)

list(APPEND LINK_LIBS milvus-common)
message(STATUS "milvus-common found; enabling Vortex cache translator")

if(NOT CURL_INCLUDE_DIRS)
  find_path(CURL_INCLUDE_DIRS
    NAMES curl/curl.h
    HINTS ${libcurl_PACKAGE_FOLDER_RELEASE}
    PATH_SUFFIXES include
  )
endif()

file(GLOB_RECURSE ALL_SRC_FILES
    src/*.cpp
    src/*.cc
)
list(FILTER ALL_SRC_FILES EXCLUDE REGEX ".*/src/format/bridge/.*\\.(cpp|cc)$")
list(FILTER ALL_SRC_FILES EXCLUDE REGEX ".*/src/jni/.*\\.cpp$")

add_library(milvus-storage SHARED ${ALL_SRC_FILES})
include(cmake/logical-proto.cmake)

list(APPEND LINK_LIBS
  arrow::arrow
  Boost::boost
  protobuf::protobuf
  nlohmann_json::nlohmann_json
  AWS::aws-sdk-cpp-identity-management
  AWS::aws-c-io
  AWS::aws-c-http
  AWS::aws-c-s3
  AWS::aws-sdk-cpp-s3-crt
  google-cloud-cpp::storage
  ${AVRO_TARGET}
  Folly::folly
  fmt::fmt
  azure-sdk-for-cpp::azure-sdk-for-cpp
  glog::glog
  OpenSSL::Crypto
  CURL::libcurl
  prometheus-cpp::core
  opentelemetry-cpp::opentelemetry_common
  opentelemetry-cpp::opentelemetry_proto
)

list(APPEND INCLUDE_PATHS ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(CURL_INCLUDE_DIRS)
  list(APPEND INCLUDE_PATHS ${CURL_INCLUDE_DIRS})
endif()

# Fault injection support using libfiu
if (WITH_FIU)
  # no conan package for libfiu
  include(FetchContent)
  FetchContent_Declare(
    libfiu
    GIT_REPOSITORY https://github.com/albertito/libfiu.git
    GIT_TAG        1.1
  )
  FetchContent_GetProperties(libfiu)
  if(NOT libfiu_POPULATED)
    FetchContent_Populate(libfiu)
  endif()

  # Build libfiu as a static library (must be outside the POPULATED check)
  set(FIU_SOURCE_DIR ${libfiu_SOURCE_DIR}/libfiu)
  file(GLOB FIU_SOURCES ${FIU_SOURCE_DIR}/*.c)
  add_library(fiu STATIC ${FIU_SOURCES})
  target_include_directories(fiu PUBLIC ${FIU_SOURCE_DIR})
  target_compile_definitions(fiu
    PRIVATE DUMMY_BACKTRACE
    PUBLIC FIU_ENABLE=1
  )

  add_definitions(-DBUILD_WITH_FIU)
  list(APPEND LINK_LIBS fiu)
  list(APPEND INCLUDE_PATHS ${FIU_SOURCE_DIR})

  message(STATUS "Fault injection enabled with libfiu")
endif()


target_link_libraries(milvus-storage PUBLIC ${LINK_LIBS})
if(NOT APPLE)
  # The Conan Folly shared library leaves its AIO symbols unresolved. Keep
  # libaio as a runtime dependency even for callers that only use the C API.
  target_link_libraries(milvus-storage PRIVATE "-Wl,--push-state,--no-as-needed" aio "-Wl,--pop-state")
endif()
target_include_directories(milvus-storage PUBLIC ${INCLUDE_PATHS})
target_compile_options(milvus-storage PRIVATE -fPIC)
target_compile_definitions(milvus-storage PRIVATE MILVUS_STORAGE_VERSION="${PROJECT_VERSION}")

# On macOS, folly's static archive dead-strips IOThreadPoolExecutor.cpp,
# losing the FLAGS_folly_iothreadpoolexecutor_max_read_at_once definition.
# Force-load the archive to prevent this. Only needed for static libraries;
# shared libraries export all symbols and don't have this problem.
if(APPLE)
  get_target_property(_folly_type Folly::folly TYPE)
  if(_folly_type STREQUAL "STATIC_LIBRARY")
    target_link_options(milvus-storage PRIVATE
      -Wl,-force_load,$<TARGET_FILE:Folly::folly>
    )
  endif()
endif()

# Set RPATH to look for dependencies in the same directory ($ORIGIN)
if (NOT APPLE)
  set_target_properties(milvus-storage PROPERTIES
    BUILD_RPATH "$ORIGIN;$ORIGIN/libs"
    INSTALL_RPATH "$ORIGIN"
  )
endif()

# JNI bindings: use lazy binding to avoid TLS allocation issues
if (WITH_JNI AND NOT APPLE)
  target_link_options(milvus-storage PRIVATE
    -Wl,-z,lazy
  )
endif()

# The fixture tool links the C++ API from this library; keep those symbols
# available in test builds while preserving the release Python ABI boundary.
if (WITH_PYTHON_BINDING AND NOT WITH_TOOLS)
  target_compile_options(milvus-storage PRIVATE -fvisibility=hidden)
  if (APPLE)
    # macOS: use -exported_symbols_list to export only FFI symbols
    target_link_options(milvus-storage PRIVATE
      -Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/ffi_exports_mac.map
    )
  else()
    # Linux: use version script to export only FFI symbols
    target_link_options(milvus-storage PRIVATE
      -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/ffi_exports.map
    )
  endif()
endif()

if (WITH_UT)
  # Enable code coverage instrumentation when ut is enabled
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fprofile-arcs -ftest-coverage")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --coverage")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} --coverage")

  add_definitions(-DBUILD_GTEST)
  add_subdirectory(test)
endif()

if (WITH_UT OR WITH_TOOLS)
  add_subdirectory(tools)
endif()

if (WITH_BENCHMARK)
  add_subdirectory(benchmark)
endif()

if (WITH_JNI)
  if(NOT DEFINED ENV{JAVA_HOME})
    message(FATAL_ERROR "JNI enabled but JAVA_HOME not set")
  endif()

  set(JAVA_HOME $ENV{JAVA_HOME})
  set(JAVA_INCLUDE_PATH "${JAVA_HOME}/include")
  if (APPLE)
    set(JAVA_INCLUDE_PATH2 "${JAVA_HOME}/include/darwin")
  else()
    set(JAVA_INCLUDE_PATH2 "${JAVA_HOME}/include/linux")
  endif()

  file(GLOB JNI_SRC_FILES src/jni/*.cpp)
  add_library(milvus-storage-jni SHARED ${JNI_SRC_FILES})

  target_include_directories(milvus-storage-jni PRIVATE
    ${JAVA_INCLUDE_PATH}
    ${JAVA_INCLUDE_PATH2}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  target_link_libraries(milvus-storage-jni PRIVATE
    milvus-storage
    ${LINK_LIBS}
  )

  add_dependencies(milvus-storage-jni milvus-storage)

  # Set RPATH to look for dependencies in the same directory ($ORIGIN)
  if(NOT APPLE)
    set_target_properties(milvus-storage-jni PROPERTIES
      BUILD_RPATH "$ORIGIN"
      INSTALL_RPATH "$ORIGIN"
    )
  endif()

  # link options and copy libraries
  if(NOT APPLE)
    target_link_options(milvus-storage-jni PRIVATE
      -Wl,--no-as-needed
      -Wl,-z,lazy
    )

    # java/ beside cpp/. CMAKE_SOURCE_DIR is the top-level project's source
    # directory, which is not cpp/ when this project is added as a subproject.
    set(JAVA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../java/)
    add_custom_command(TARGET milvus-storage-jni POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:milvus-storage-jni> ${JAVA_DIR}
      COMMAND ${CMAKE_COMMAND}
        -DTARGET_FILE=$<TARGET_FILE:milvus-storage>
        -DJNI_FILE=$<TARGET_FILE:milvus-storage-jni>
        -DOUTPUT_DIR=${CMAKE_BINARY_DIR}/lib
        -DCONAN_LIB_DIRS="${CMAKE_PREFIX_PATH}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CopyDependencies.cmake
      COMMENT "Copying libraries and dependencies to ${CMAKE_BINARY_DIR}/lib"
    )
  endif()
endif()

if (WITH_ASAN)
  set(CMAKE_CXX_FLAGS
    "-fno-stack-protector -fno-omit-frame-pointer -fno-var-tracking -g -fsanitize=address ${CMAKE_CXX_FLAGS}"
  )
endif()

function(add_pkg_config module)
  set(pc_install_dir "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig")
  file(RELATIVE_PATH STORAGE_PC_PREFIX "${pc_install_dir}" "${CMAKE_INSTALL_PREFIX}")
  file(RELATIVE_PATH STORAGE_PC_INCLUDEDIR "${pc_install_dir}" "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/${module}.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/${module}.pc
    @ONLY
  )
  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/${module}.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig/"
  )
endfunction()

add_pkg_config(libstorage)

configure_file(cmake/StorageTracingFeatures.cmake.in StorageTracingFeatures.cmake @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/StorageTracingFeatures.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/storage")

install(TARGETS milvus-storage
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/milvus-storage"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

set(CMAKE_INCLUDE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/include)
