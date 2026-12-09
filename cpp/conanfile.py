required_conan_version = ">=2.0"

from conan.tools.microsoft import is_msvc, msvc_runtime_flag
from conan.tools.build import check_min_cppstd
from conan.tools.scm import Version
from conan import ConanFile
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.files import copy
from conan.errors import ConanInvalidConfiguration
import os


class StorageConan(ConanFile):
    name = "milvus-storage"
    description = "empty"
    topics = ("vector", "cloud", "ann")
    url = "https://github.com/milvus-io/milvus-storage"
    homepage = "https://github.com/milvus-io/milvus-storage"
    license = "Apache-2.0"
    version = "0.1.0"

    settings = "os", "arch", "compiler", "build_type"
    options = {
        "shared": [True, False],
        "fPIC": [True, False],
        "with_asan": [True, False],
        "with_profiler": [True, False],
        "with_ut": [True, False],
        "with_tools": [True, False],
        "with_benchmark": [True, False],
        "with_jemalloc": [True, False],
        "with_jni": [True, False],
        "with_python_binding": [True, False],
        "with_fiu": [True, False],
    }
    default_options = {
        "shared": True,
        "fPIC": False,
        "with_asan": False,
        "with_profiler": False,
        "with_ut": True,
        "with_tools": False,
        "with_benchmark": True,
        "with_jemalloc": True,
        "with_jni": False,
        "with_python_binding": False,
        "with_fiu": False,
        "folly/*:shared": True,
        "glog/*:with_gflags": True,
        "glog/*:shared": True,
        "gflags/*:shared": True,
        # milvus-common's thread_pool.cc expects the OpenMP build of OpenBLAS
        # (openblas_set_num_threads); keep the threading model it pins.
        "openblas/*:use_openmp": True,
        "openssl/*:shared": True,
        "protobuf/*:shared": True,
        "grpc/*:shared": True,
        "grpc/*:secure": True,
        "aws-sdk-cpp/*:config": True,
        "aws-sdk-cpp/*:shared": True,
        "aws-sdk-cpp/*:s3-crt": True,
        "aws-sdk-cpp/*:text-to-speech": False,
        "aws-sdk-cpp/*:transfer": False,
        # Force aws-c-* / s2n to be shared so all aws-cpp-sdk subdir .so files
        # dynamically link a SINGLE libaws-c-common.so. Otherwise (with the
        # default static aws-c-common), every aws-cpp-sdk-* .so embeds its own
        # private copy of aws_default_allocator with hidden visibility, and
        # Aws::InitAPI (which lives in aws-cpp-sdk-core) only initializes
        # core's copy. S3Client ctor in libaws-cpp-sdk-s3.so then aborts inside
        # aws_mem_acquire because s3's private allocator is still NULL. See
        # docs/aws-sdk-cpp-multi-copy-bug.md for the full root-cause analysis.
        "aws-c-*/*:shared": True,
        "aws-checksums/*:shared": True,
        "aws-crt-cpp/*:shared": True,
        "s2n/*:shared": True,
        # Arrow embeds jemalloc and is loaded into an already running JVM.
        "jemalloc/*:enable_cxx": False,
        "jemalloc/*:enable_initial_exec_tls": False,
        "arrow/*:with_s3": True,
        "arrow/*:filesystem_layer": True,
        "arrow/*:dataset_modules": True,
        "arrow/*:parquet": True,
        "arrow/*:with_re2": True,
        "arrow/*:with_zstd": True,
        "arrow/*:with_boost": True,
        "arrow/*:with_thrift": True,
        "arrow/*:encryption": True,
        "arrow/*:with_openssl": True,
        "arrow/*:with_snappy": True,
        "arrow/*:with_lz4": True,
        "boost/*:without_test": True,
        "boost/*:without_stacktrace": True,
        "fmt/*:header_only": False,
        "prometheus-cpp/*:with_pull": False,
        "opentelemetry-cpp/*:shared": False,
        "opentelemetry-cpp/*:with_stl": True,
        # xz_utils must be shared because glog (shared) depends on liblzma.
        # If xz_utils is static, auditwheel bundles glog.so but liblzma symbols
        # are missing, causing "undefined symbol: lzma_index_uncompressed_size".
        "xz_utils/*:shared": True,
    }
    exports_sources = (
        "src/*",
        "include/*",
        "thirdparty/*",
        "test/*",
        "tools/*",
        "benchmark/*",
        "CMakeLists.txt",
        "ExtendS3CrtClient.cmake",
        "cmake/*",
        "conanfile.py",
        "ffi_exports*.map",
    )

    @property
    def _minimum_cpp_standard(self):
        return 20

    @property
    def _minimum_compilers_version(self):
        return {
            "gcc": "10",
            "Visual Studio": "16",
            "clang": "10",
            "apple-clang": "12",
        }

    def config_options(self):
        if self.settings.os == "Windows":
            self.options.rm_safe("fPIC")

    def configure(self):
        if self.options.shared:
            self.options.rm_safe("fPIC")
        if self.settings.arch not in ("x86_64", "x86"):
            self.options["folly"].rm_safe("use_sse4_2")
        if self.settings.os == "Macos":
            # Macos M1 cannot use jemalloc
            self.options["arrow"].with_jemalloc = False
        else:
            self.options["arrow"].with_jemalloc = self.options.with_jemalloc
        # macOS cannot build opentelemetry-cpp with shared=True.
        if self.settings.os == "Linux":
            self.options["opentelemetry-cpp"].shared = True
        self.options["arrow"].with_azure = True
        if self.options.with_jni and self.settings.os != "Macos":
            self.options["arrow"].shared = True
            self.options["arrow"].acero = True
            self.options["boost"].shared = True
            self.options["protobuf"].shared = True
            self.options["folly"].shared = True
            self.options["aws-sdk-cpp"].shared = True
            self.options["libavrocpp"].shared = True
            self.options["openssl"].shared = True
            self.options["libcurl"].shared = True
            self.options["zlib"].shared = True
            self.options["zstd"].shared = True
            self.options["glog"].shared = True
            self.options["gflags"].shared = True

    def requirements(self):
        # Native requests use HTTP and future APIs directly; shared SDK
        # libraries do not expose these transitive link dependencies.
        self.requires("aws-c-io/1.1.1#2dd777871cf93ce4f35ba714a1ba87ef")
        self.requires("aws-c-http/1.1.1#4ebd9cad4c949ed136f95419ce0ceee3")
        self.requires("aws-c-s3/1.5.1#41f018ea69dd13668a2ffe76d0731742")
        self.requires("xz_utils/5.4.5#fc4e36861e0a47ecd4a40a00e6d29ac8")
        self.requires("glog/0.7.1#a306e61d7b8311db8cb148ad62c48030")
        self.requires("zstd/1.5.5#70dc5eb8ea16708fc946fbac884c507e")
        self.requires("fmt/11.2.0#eb98daa559c7c59d591f4720dde4cd5c", force=True)
        self.requires("prometheus-cpp/1.2.4#0918d66c13f97acb7809759f9de49b3f")
        self.requires("gflags/2.2.2#7671803f1dc19354cc90bd32874dcfda")
        self.requires("boost/1.83.0#4e8a94ac1b88312af95eded83cd81ca8", force=True)
        self.requires("arrow/17.0.0@milvus/dev-2.6#c743ea7a6f2420ba5811b2be3df59892", transitive_headers=True)
        self.requires("openssl/3.3.2#9f9f130d58e7c13e76bb8a559f0a6a8b", force=True, override=True)
        self.requires("zlib/1.3.1#8045430172a5f8d56ba001b14561b4ea")
        self.requires("libcurl/8.10.1#a3113369c86086b0e84231844e7ed0a9", force=True, override=True)
        self.requires("folly/2026.04.20.00@milvus/dev#06852bea5b6449f0c4eb0df002b5779c")
        self.requires("libavrocpp/1.12.1.1@milvus/dev#b4854183542196740ec9a004fdfff7ec")
        self.requires("google-cloud-cpp/2.28.0@milvus/dev#468918b43cec43624531a0340398cf43")
        self.requires(
            "opentelemetry-cpp/1.23.0@milvus/dev#11bc565ec6e82910ae8f7471da756720",
            transitive_headers=True,
            package_id_mode="full_package_mode",
        )
        # azure-sdk-for-cpp is a transitive dep of Arrow, but must be declared
        # as a direct dep so CMakeDeps generates standalone cmake config files.
        # Without this, find_package(Azure) can't find include directories.
        self.requires("azure-sdk-for-cpp/1.16.4@milvus/dev#7c95e3df67cfea28b3cf6dbd60fbf137", force=True)
        self.requires("aws-sdk-cpp/1.11.921@milvus/dev#0b229410d5498d3bacc19ccf57334b30", force=True)
        # Keep the SDK and native CRT consumers on the same dependency graph.
        self.requires("aws-crt-cpp/0.44.3#43f6408847655d35224320f4774bfcb9")
        # Force override transitive deps to align with milvus-common
        self.requires("protobuf/5.27.0@milvus/dev#42f031a96d21c230a6e05bcac4bdd633", force=True)
        self.requires("grpc/1.67.1@milvus/dev#efeaa484b59bffaa579004d5e82ec4fd", force=True, override=True)
        self.requires("abseil/20250127.0#481edcc75deb0efb16500f511f0f0a1c", force=True, override=True)
        self.requires("nlohmann_json/3.11.3#ffb9e9236619f1c883e36662f944345d", force=True)
        self.requires("snappy/1.2.1#b940695c64ccbff63c1aabd4b1eee3f3", force=True, override=True)
        self.requires("lz4/1.9.4#7f0b5851453198536c14354ee30ca9ae", force=True, override=True)
        if self.options.with_benchmark:
            # don't use 1.7.0 which have core when `--help`.
            self.requires("benchmark/1.8.3")
        if self.options.with_ut:
            self.requires("gtest/1.15.0")
        if self.settings.os != "Macos":
            self.requires("libunwind/1.8.1#748a981ace010b80163a08867b732e71")
        if self.settings.os == "Linux":
            # Required by the milvus-common source build (thread_pool.cc is
            # guarded by __linux__ there); not used by milvus-storage itself.
            self.requires("openblas/0.3.30")

    def validate(self):
        if self.settings.compiler.get_safe("cppstd"):
            check_min_cppstd(self, self._minimum_cpp_standard)
        min_version = self._minimum_compilers_version.get(str(self.settings.compiler))
        if not min_version:
            self.output.warn(
                "{} recipe lacks information about the {} compiler support.".format(
                    self.name, self.settings.compiler
                )
            )
        else:
            if Version(self.settings.compiler.version) < min_version:
                raise ConanInvalidConfiguration(
                    "{} requires C++{} support. The current compiler {} {} does not support it.".format(
                        self.name,
                        self._minimum_cpp_standard,
                        self.settings.compiler,
                        self.settings.compiler.version,
                    )
                )

    def layout(self):
        cmake_layout(self)

    def _otel_stl_version(self):
        # Match the pinned OTel recipe's WITH_STL mapping using the selected
        # dependency's settings (which can differ from Storage's own settings).
        otel = self.dependencies["opentelemetry-cpp"]
        if not otel.options.with_stl:
            raise ConanInvalidConfiguration("Storage's embedded milvus-common requires OpenTelemetry WITH_STL")
        cppstd = str(otel.settings.get_safe("compiler.cppstd") or "")
        return {"14": 2014, "17": 2017, "20": 2020, "23": 2023}.get(cppstd.replace("gnu", ""), 2017)

    def generate(self):
        tc = CMakeToolchain(self)
        tc.cache_variables["STORAGE_OTEL_STL_VERSION"] = self._otel_stl_version()
        tc.variables["CMAKE_POSITION_INDEPENDENT_CODE"] = self.options.get_safe(
            "fPIC", True
        )
        # Relocatable shared lib on Macos
        tc.cache_variables["CMAKE_POLICY_DEFAULT_CMP0042"] = "NEW"
        # Honor BUILD_SHARED_LIBS from conan_toolchain (see https://github.com/conan-io/conan/issues/11840)
        tc.cache_variables["CMAKE_POLICY_DEFAULT_CMP0077"] = "NEW"
        # CMake 4.x: use upper-case <PACKAGENAME>_ROOT variables in find_package
        tc.cache_variables["CMAKE_POLICY_DEFAULT_CMP0144"] = "NEW"
        # Use the same default Rust toolchain as CI before Corrosion resolves rustc and cargo.
        tc.cache_variables["Rust_TOOLCHAIN"] = os.environ.get("RUSTUP_TOOLCHAIN") or "1.95.0"

        cppstd = self.settings.compiler.get_safe("cppstd")
        if cppstd:
            cxx_std_value = "gnu++{}".format(cppstd[3:]) if cppstd.startswith("gnu") else "c++{}".format(cppstd)
        else:
            cxx_std_value = "c++{}".format(self._minimum_cpp_standard)
        tc.variables["CXX_STD"] = cxx_std_value
        if is_msvc(self):
            tc.variables["MSVC_LANGUAGE_VERSION"] = cxx_std_value
            tc.variables["MSVC_ENABLE_ALL_WARNINGS"] = False
            tc.variables["MSVC_USE_STATIC_RUNTIME"] = "MT" in msvc_runtime_flag(self)
        # These options are switched in a reused build directory, so they must
        # override values cached by a prior configure.
        tc.cache_variables["WITH_ASAN"] = self.options.with_asan
        tc.variables["WITH_PROFILER"] = self.options.with_profiler
        tc.cache_variables["WITH_UT"] = self.options.with_ut
        tc.cache_variables["WITH_TOOLS"] = self.options.with_tools
        tc.cache_variables["WITH_BENCHMARK"] = self.options.with_benchmark
        tc.variables["ARROW_WITH_JEMALLOC"] = self.options.with_jemalloc
        tc.variables["WITH_JNI"] = self.options.with_jni
        tc.variables["WITH_PYTHON_BINDING"] = self.options.with_python_binding
        tc.variables["WITH_FIU"] = self.options.with_fiu

        # Set JAVA_HOME for JNI compilation
        if self.options.with_jni:
            java_home = os.environ.get("JAVA_HOME")
            if java_home:
                tc.variables["JAVA_HOME"] = java_home
                self.output.info(f"Using JAVA_HOME: {java_home}")
            else:
                self.output.warn("JNI enabled but JAVA_HOME not set")

        tc.generate()

        deps = CMakeDeps(self)
        deps.generate()

        # Copy all dependency shared libraries into build/<build_type>/libs.
        # Only needed for GitHub CI: the unittest job runs on a separate runner
        # without Conan cache, so it relies on these libs being uploaded as artifacts.
        dest_dir = os.path.join(self.build_folder, "libs")
        os.makedirs(dest_dir, exist_ok=True)
        for dep in self.dependencies.values():
            dep_cpp = dep.cpp_info
            if dep_cpp.libdirs:
                for libdir in dep_cpp.libdirs:
                    copy(self, "*.so*", src=libdir, dst=dest_dir)
                    copy(self, "*.dylib*", src=libdir, dst=dest_dir)
                    copy(self, "*.dll", src=libdir, dst=dest_dir)

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        # milvus-common is embedded via FetchContent (cpp/cmake/libmilvus-common.cmake),
        # so its install rules (install(TARGETS milvus-common) + install(DIRECTORY include/))
        # are honored here alongside the storage install rules. The published storage
        # package therefore ships libmilvus-common.so and milvus-common's headers in
        # addition to libmilvus-storage.so. This is an explicit, intended packaging
        # change: consumers such as the Milvus server that already provide their own
        # milvus-common package must not ALSO install this one, or two copies of
        # libmilvus-common.so can end up on the runtime path and silently load the
        # wrong one once the pins diverge. If this embedding becomes undesirable,
        # guard milvus-common's install rules instead of relying on the subproject's.
        cmake = CMake(self)
        cmake.install()
        copy(self, "*_c.h", src=self.source_folder, dst=os.path.join(self.package_folder, "include"))

    def package_info(self):
        otel_stl_version = self._otel_stl_version()
        self.cpp_info.set_property("cmake_file_name", "storage")
        self.cpp_info.set_property("cmake_target_name", "storage::storage")
        self.cpp_info.set_property("pkg_config_name", "libstorage")
        self.cpp_info.set_property("cmake_build_modules", ["lib/cmake/storage/StorageTracingFeatures.cmake"])

        component = self.cpp_info.components["libstorage"]
        component.set_property("cmake_target_name", "storage::libstorage")
        component.set_property("pkg_config_name", "libstorage")
        component.set_property("pkg_config_custom_content", {
            "cxx_standard": "23" if otel_stl_version >= 2023 else str(self._minimum_cpp_standard)
        })
        component.libs = ["milvus-storage"]
        component.defines = [
            "HAVE_CPP_STDLIB", "OPENTELEMETRY_STL_VERSION={}".format(otel_stl_version)
        ]
        # Keep the package target's dependency surface when restoring the
        # legacy component. Conan validates coverage of every direct host
        # requirement, including the optional test and benchmark dependencies.
        component.requires = [
            "{0}::{0}".format(require.ref.name)
            for require, _ in self.dependencies.direct_host.items()
            if require.visible and not require.override
        ]

        if self.options.with_jni:
            self.cpp_info.builddirs = ["build"]
