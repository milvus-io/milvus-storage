# Build-only input. For an offline build set FETCHCONTENT_SOURCE_DIR_STORAGE_MILVUS_PROTO
# to a checkout of the pinned milvus-proto revision.
include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
set(storage_proto_revision 73d37649a25856b5fe484b91ef16e01fc2832442)
FetchContent_Declare(storage_milvus_proto
  URL "https://codeload.github.com/milvus-io/milvus-proto/tar.gz/${storage_proto_revision}"
  URL_HASH SHA256=9351d4250efc97e3347f45bf01a4178c0d164dbf796d87e8c157030d428804a9
  SOURCE_SUBDIR proto)
FetchContent_MakeAvailable(storage_milvus_proto)

# Milvus itself links the canonical generated messages. Give these copies
# distinct file and package names and use lite messages without reflection.
# The unused MessageOptions extension in common.proto would still claim
# tag 1001 on the global options type even with a private package name.
set(wire_dir "${CMAKE_CURRENT_BINARY_DIR}/logical-proto")
file(MAKE_DIRECTORY "${wire_dir}")
foreach(name IN ITEMS common schema)
  set(input "${storage_milvus_proto_SOURCE_DIR}/proto/${name}.proto")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
  file(READ "${input}" proto)
  string(REPLACE "package milvus.proto.${name};"
    "package milvus_storage.wire.${name};\noption optimize_for = LITE_RUNTIME;" proto "${proto}")
  string(REPLACE "import \"common.proto\";" "import \"storage_common.proto\";" proto "${proto}")
  string(REPLACE "import \"google/protobuf/descriptor.proto\";" "" proto "${proto}")
  string(REGEX REPLACE "extend google[.]protobuf[.]MessageOptions *[{][^}]*[}]" "" proto "${proto}")
  if(NOT proto MATCHES "package milvus_storage[.]wire[.]${name};" OR
     proto MATCHES "extend google[.]protobuf[.]MessageOptions" OR
     (name STREQUAL "schema" AND NOT proto MATCHES "import \"storage_common[.]proto\";"))
    message(FATAL_ERROR "Failed to isolate Milvus ${name}.proto for the logical reader")
  endif()
  file(CONFIGURE OUTPUT "${wire_dir}/storage_${name}.proto" CONTENT "${proto}" @ONLY)
endforeach()

add_custom_command(
  OUTPUT "${wire_dir}/storage_common.pb.cc" "${wire_dir}/storage_common.pb.h"
         "${wire_dir}/storage_schema.pb.cc" "${wire_dir}/storage_schema.pb.h"
  COMMAND protobuf::protoc --proto_path=. --cpp_out=. storage_common.proto storage_schema.proto
  WORKING_DIRECTORY "${wire_dir}"
  DEPENDS protobuf::protoc "${wire_dir}/storage_common.proto" "${wire_dir}/storage_schema.proto"
  VERBATIM)

add_library(storage_logical_proto OBJECT
  "${wire_dir}/storage_common.pb.cc" "${wire_dir}/storage_schema.pb.cc")
set_target_properties(storage_logical_proto PROPERTIES
  POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(storage_logical_proto PRIVATE protobuf::protobuf)
target_link_libraries(milvus-storage PRIVATE storage_logical_proto)
target_include_directories(storage_logical_proto INTERFACE "${wire_dir}")

# The shared binding fixtures are absent from standalone Conan source packages.
set(fixture_dir "${CMAKE_CURRENT_LIST_DIR}/../../tests/fixtures/logical_reader")
if(EXISTS "${fixture_dir}/collection.textproto")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fixture_dir}/collection.textproto")
  execute_process(
    COMMAND "${Protobuf_PROTOC_EXECUTABLE}" --proto_path=.
            --encode=milvus_storage.wire.schema.CollectionSchema storage_schema.proto
    WORKING_DIRECTORY "${wire_dir}"
    INPUT_FILE "${fixture_dir}/collection.textproto"
    OUTPUT_FILE "${wire_dir}/collection.pb.tmp"
    COMMAND_ERROR_IS_FATAL ANY)
  file(RENAME "${wire_dir}/collection.pb.tmp" "${fixture_dir}/collection.pb")
endif()
