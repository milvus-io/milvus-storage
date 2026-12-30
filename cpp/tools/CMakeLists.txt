add_executable(loon loon.cpp)

# Apply the address-sanitizer flags here: the main CMakeLists.txt WITH_ASAN
# block runs after add_subdirectory(tools), so this subdirectory would
# otherwise snapshot CMAKE_CXX_FLAGS without -fsanitize=address. The loon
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

set_target_properties(loon PROPERTIES CXX_STANDARD 20)

if (NOT APPLE)
  target_link_options(loon PRIVATE "LINKER:--disable-new-dtags")
endif()

target_link_libraries(loon PRIVATE milvus-storage)
