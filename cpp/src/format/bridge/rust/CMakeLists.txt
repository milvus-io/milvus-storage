if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)
FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG v0.5
)
FetchContent_MakeAvailable(Corrosion)

if (MILVUS_FIPS_ENABLED)
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_CROSSCOMPILING OR
        NOT _CORROSION_RUST_CARGO_TARGET MATCHES "^(x86_64|aarch64)-unknown-linux-gnu$")
        message(FATAL_ERROR "The AWS-LC FIPS build requires native Linux GNU on x86-64 or arm64")
    endif()
    include(fips/FipsRust.cmake)
    list(APPEND CORROSION_FEATURES fips)
    set(storage_cargo_lock LOCKED)
endif()

corrosion_import_crate(
    MANIFEST_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    FEATURES ${CORROSION_FEATURES}
    CRATES rust-bridge
    ${storage_cargo_lock}
)

corrosion_set_env_vars(rust_bridge
    "RUSTFLAGS=-C force-frame-pointers=yes"
)

if (MILVUS_FIPS_ENABLED)
    link_storage_rust_fips()
endif()

# corrosion_add_cxxbridge can only import a single static library;
# otherwise, `rlib` will conflict.
corrosion_add_cxxbridge(rust-bridge
    CRATE rust_bridge
    FILES lib.rs talon/talon_bridge.rs)

target_include_directories(rust-bridge PUBLIC ${Arrow_INCLUDE_DIRS}
    ${CMAKE_CURRENT_BINARY_DIR}/corrosion_generated/cxxbridge/rust-bridge/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include
)

file(GLOB_RECURSE CPP_SOURCE_FILE CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

add_library(prsbridge STATIC ${CPP_SOURCE_FILE})

if (WITH_UT)
    target_compile_definitions(prsbridge PRIVATE BUILD_GTEST)
endif()

target_include_directories(prsbridge PUBLIC ${Arrow_INCLUDE_DIRS}
    ${CMAKE_CURRENT_BINARY_DIR}/corrosion_generated/cxxbridge/rust-bridge/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(prsbridge PUBLIC rust-bridge PRIVATE milvus-common nlohmann_json::nlohmann_json)
