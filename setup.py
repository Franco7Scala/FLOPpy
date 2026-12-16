import os
import shutil
import subprocess
import sys
import sysconfig
import warnings

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

NATIVE_ROOT = "src/floppy/backends/torch_impl/hooks/native"


def _configure_linux_compiler_env() -> None:
    """
    On Linux distributions built with clang in sysconfig (e.g. python-build-standalone / uv),
    switch CC/CXX/LDSHARED/LDCXXSHARED to gcc/g++ when available, because Linux PyTorch
    wheels require g++ and clang++ is often absent.
    """
    if not sys.platform.startswith("linux"):
        return
    if shutil.which("gcc") is None or shutil.which("g++") is None:
        return

    def _needs_gcc_override(var_name: str) -> tuple[bool, list[str]]:
        if var_name in os.environ:
            return False, []
        raw = str(sysconfig.get_config_var(var_name) or "").strip()
        tokens = raw.split()
        if not tokens:
            return True, []
        compiler_bin = tokens[0]
        if "clang" in os.path.basename(compiler_bin) or shutil.which(compiler_bin) is None:
            return True, tokens[1:]
        return False, []

    if _needs_gcc_override("CC")[0]:
        os.environ["CC"] = "gcc"
    if _needs_gcc_override("CXX")[0]:
        os.environ["CXX"] = "g++"

    override_ld, ld_rest = _needs_gcc_override("LDSHARED")
    if override_ld:
        flags = " ".join(ld_rest) if ld_rest else "-pthread -shared"
        os.environ["LDSHARED"] = f"gcc {flags}".strip()

    override_ldcxx, ldcxx_rest = _needs_gcc_override("LDCXXSHARED")
    if override_ldcxx:
        flags = " ".join(ldcxx_rest) if ldcxx_rest else "-pthread -shared"
        os.environ["LDCXXSHARED"] = f"g++ {flags}".strip()


_configure_linux_compiler_env()


class FloppyBuildExtension(BuildExtension):
    """Cross-platform BuildExtension supporting MSVC (Windows), GCC/Clang (Linux), and Clang (macOS)."""

    def _handle_native_build_failure(self, exc: Exception) -> None:
        if os.environ.get("FLOPPY_REQUIRE_NATIVE", "0") == "1":
            raise exc

        warnings.warn(f"Failed to compile native C++ extension ({exc}); installing with pure-Python fallback.", RuntimeWarning, stacklevel=2)
        self.extensions = []
        if hasattr(self, "distribution") and self.distribution is not None:
            self.distribution.ext_modules = []

    def run(self):
        try:
            _configure_linux_compiler_env()
            super().run()

        except Exception as exc:
            self._handle_native_build_failure(exc)

    def build_extensions(self):
        try:
            compiler_type = getattr(self.compiler, "compiler_type", None)
            for ext in self.extensions:
                if compiler_type == "msvc":
                    cxx_flags = ["/O2", "/EHsc", "/Zc:__cplusplus"]
                    ext.define_macros = list(ext.define_macros or []) + [("NOMINMAX", None), ("WIN32_LEAN_AND_MEAN", None)]

                else:
                    cxx_flags = ["-O3"]
                    if sys.platform == "darwin" and not os.path.exists("/Library/Developer/CommandLineTools/usr/include/c++/v1/cstddef"):
                        try:
                            sdk_path = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
                            sdk_cxx = os.path.join(sdk_path, "usr", "include", "c++/v1")
                            if os.path.exists(os.path.join(sdk_cxx, "cstddef")):
                                cxx_flags.extend(["-isystem", sdk_cxx])

                        except Exception:
                            pass

                if isinstance(ext.extra_compile_args, dict):
                    existing = list(ext.extra_compile_args.get("cxx", []))
                    ext.extra_compile_args["cxx"] = existing + cxx_flags

                else:
                    ext.extra_compile_args = list(ext.extra_compile_args or []) + cxx_flags

            super().build_extensions()

        except Exception as exc:
            self._handle_native_build_failure(exc)


ext_modules = [
    CppExtension(
        name="floppy.backends.torch_impl.hooks._native_counter",
        sources=[
            f"{NATIVE_ROOT}/bindings.cpp",
            f"{NATIVE_ROOT}/native_counter.cpp",
            f"{NATIVE_ROOT}/operator_registry.cpp",
            f"{NATIVE_ROOT}/dtype_utils.cpp",
            f"{NATIVE_ROOT}/diagnostics.cpp",
            f"{NATIVE_ROOT}/operators/attention_ops.cpp",
            f"{NATIVE_ROOT}/operators/convolution_ops.cpp",
            f"{NATIVE_ROOT}/operators/elementwise_ops.cpp",
            f"{NATIVE_ROOT}/operators/embedding_ops.cpp",
            f"{NATIVE_ROOT}/operators/indexing_ops.cpp",
            f"{NATIVE_ROOT}/operators/linear_ops.cpp",
            f"{NATIVE_ROOT}/operators/loss_ops.cpp",
            f"{NATIVE_ROOT}/operators/memory_ops.cpp",
            f"{NATIVE_ROOT}/operators/normalization_ops.cpp",
            f"{NATIVE_ROOT}/operators/optimizer_ops.cpp",
            f"{NATIVE_ROOT}/operators/pooling_ops.cpp",
            f"{NATIVE_ROOT}/operators/recurrent_ops.cpp",
            f"{NATIVE_ROOT}/operators/sorting_ops.cpp",
            f"{NATIVE_ROOT}/operators/upsampling_ops.cpp",
        ],
    ),
]

setup(ext_modules=ext_modules, cmdclass={"build_ext": FloppyBuildExtension})
