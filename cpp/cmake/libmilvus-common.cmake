set( MILVUS_COMMON_VERSION 60f998e4494ad1630ef5ce58a06cc26565ed5bc1 )
set( GIT_REPOSITORY "https://github.com/zilliztech/milvus-common.git" )

message(STATUS "milvus-common repo: ${GIT_REPOSITORY}")
message(STATUS "milvus-common version: ${MILVUS_COMMON_VERSION}")
message(STATUS "Building milvus-common-${MILVUS_COMMON_VERSION} from source")

include( FetchContent )

FetchContent_Declare(
        milvus-common
        GIT_REPOSITORY  ${GIT_REPOSITORY}
        GIT_TAG         ${MILVUS_COMMON_VERSION}
        SOURCE_DIR      ${CMAKE_CURRENT_BINARY_DIR}/milvus-common-src
        BINARY_DIR      ${CMAKE_CURRENT_BINARY_DIR}/milvus-common-build )

FetchContent_MakeAvailable( milvus-common )

# Executables need the tracer's gRPC dependencies at link time. Keep the
# exporter off shared library link lines so it cannot supply Abseil symbols.
set(_grpc_exporter opentelemetry-cpp::opentelemetry_exporter_otlp_grpc)
get_target_property(_common_deps milvus-common INTERFACE_LINK_LIBRARIES)
if(_grpc_exporter IN_LIST _common_deps)
    list(REMOVE_ITEM _common_deps ${_grpc_exporter})
    list(APPEND _common_deps "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${_grpc_exporter}>")
    set_property(TARGET milvus-common PROPERTY INTERFACE_LINK_LIBRARIES "${_common_deps}")
endif()

# The pinned embedded library hardcodes CXX17 in both its build and interface.
# Its tracing code calls the same SDK as Storage, so use the SDK target's ABI.
foreach(_property COMPILE_DEFINITIONS INTERFACE_COMPILE_DEFINITIONS)
    get_target_property(_definitions milvus-common ${_property})
    list(FILTER _definitions EXCLUDE REGEX "^OPENTELEMETRY_STL_VERSION=")
    set_property(TARGET milvus-common PROPERTY ${_property} "${_definitions}")
endforeach()

# milvus-common's own CMakeLists never declares nlohmann_json even though
# src/common/Tracer.cpp #includes it unconditionally; without this declaration
# the source build resolves nlohmann/json.hpp from whatever system header is
# present instead of the pinned nlohmann_json in the Conan graph. Link it here
# so the embedded build compiles against the pinned package.
target_link_libraries(milvus-common PUBLIC nlohmann_json::nlohmann_json)

# libatomic is a separate library only on Linux (needed for 64-bit atomics on
# some architectures with GCC). On macOS, atomic operations are part of the
# standard library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(milvus-common PUBLIC atomic)
endif()

set( MILVUS_COMMON_INCLUDE_DIR ${milvus-common_SOURCE_DIR}/include CACHE INTERNAL "Path to milvus-common include directory" )

if(STORAGE_OTEL_STL_VERSION GREATER_EQUAL 2020)
    # std::span's fixed-extent pointer/size constructor is explicit. Generate
    # compatible copies for this pin without changing the fetched checkout.
    set(_otel_overlay "${CMAKE_CURRENT_BINARY_DIR}/milvus-common-otel")
    foreach(_file include/common/Tracer.h src/common/Tracer.cpp)
        set(_source "${milvus-common_SOURCE_DIR}/${_file}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_source}")
        file(READ "${_source}" _contents)
        foreach(_id TraceId SpanId)
            string(REGEX REPLACE "${_id}\\(\\{([^,]+), ([A-Za-z0-9_:]+::kSize)\\}\\)"
                "${_id}(opentelemetry::nostd::span<const uint8_t, \\2>(\\1, \\2))" _contents "${_contents}")
        endforeach()
        file(CONFIGURE OUTPUT "${_otel_overlay}/${_file}" CONTENT "${_contents}" @ONLY)
    endforeach()
    get_target_property(_common_sources milvus-common SOURCES)
    list(REMOVE_ITEM _common_sources "${milvus-common_SOURCE_DIR}/src/common/Tracer.cpp")
    set_property(TARGET milvus-common PROPERTY SOURCES "${_common_sources}")
    target_sources(milvus-common PRIVATE "${_otel_overlay}/src/common/Tracer.cpp")
    target_include_directories(milvus-common BEFORE PUBLIC "${_otel_overlay}/include")
    install(FILES "${_otel_overlay}/include/common/Tracer.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/common")
endif()

# The source-built target does not carry interface include directories (its own
# CMakeLists uses directory-level include_directories), but every consumer of
# the target needs them to resolve milvus-common's public headers. Dependency
# header paths (fmt, glog, ...) keep flowing through the target's PUBLIC
# linkage, matching what the Conan config exposed via transitive_headers.
target_include_directories(milvus-common INTERFACE ${MILVUS_COMMON_INCLUDE_DIR})

# milvus-common is no longer a Conan dependency, so the recipe's generate() can
# no longer copy its shared library into build/<type>/libs. The unittest job
# (LD_LIBRARY_PATH), the fat-jar packaging and the JNI RUNPATH check all source
# that directory, so keep a copy there. The milvus-common target is created in
# the FetchContent subdirectory, so a directory-scoped POST_BUILD command would
# fail here; a stamped custom command depending on the target does the copy.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/libs")
set( MILVUS_COMMON_LIBS_COPY_STAMP "${CMAKE_BINARY_DIR}/milvus-common-libs-copy.stamp" )
add_custom_command(
    OUTPUT "${MILVUS_COMMON_LIBS_COPY_STAMP}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:milvus-common> "${CMAKE_BINARY_DIR}/libs/"
    COMMAND ${CMAKE_COMMAND} -E touch "${MILVUS_COMMON_LIBS_COPY_STAMP}"
    DEPENDS milvus-common
    VERBATIM )
add_custom_target(milvus-common-libs-copy ALL
    DEPENDS "${MILVUS_COMMON_LIBS_COPY_STAMP}" )

include_directories(SYSTEM ${MILVUS_COMMON_INCLUDE_DIR})
