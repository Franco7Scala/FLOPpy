from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path
from typing import Any

import torch

from ._python_fallback_counter import PythonFallbackCounter

_NATIVE_RELATIVE_SOURCES = (
    "bindings.cpp",
    "native_counter.cpp",
    "operator_registry.cpp",
    "dtype_utils.cpp",
    "diagnostics.cpp",
    "operators/attention_ops.cpp",
    "operators/convolution_ops.cpp",
    "operators/elementwise_ops.cpp",
    "operators/embedding_ops.cpp",
    "operators/indexing_ops.cpp",
    "operators/linear_ops.cpp",
    "operators/loss_ops.cpp",
    "operators/memory_ops.cpp",
    "operators/normalization_ops.cpp",
    "operators/optimizer_ops.cpp",
    "operators/pooling_ops.cpp",
    "operators/recurrent_ops.cpp",
    "operators/sorting_ops.cpp",
    "operators/upsampling_ops.cpp",
)


def _get_jit_extra_cflags() -> list[str]:
    is_release_torch = not bool(getattr(getattr(torch, "version", None), "debug", False))

    if sys.platform == "win32":
        cflags = ["/O2", "/EHsc", "/Zc:__cplusplus", "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN"]
        if is_release_torch:
            cflags.append("/DNDEBUG")
        return cflags

    cflags = ["-O3"]
    if is_release_torch:
        cflags.append("-DNDEBUG")

    if sys.platform == "darwin" and not os.path.exists(
        "/Library/Developer/CommandLineTools/usr/include/c++/v1/cstddef"
    ):
        try:
            sdk_path = subprocess.check_output(
                ["xcrun", "--show-sdk-path"], text=True
            ).strip()
            sdk_cxx = os.path.join(sdk_path, "usr", "include", "c++/v1")
            if os.path.exists(os.path.join(sdk_cxx, "cstddef")):
                cflags.extend(["-isystem", sdk_cxx])

        except Exception:
            pass

    return cflags


def _ensure_ninja_on_path() -> None:
    if shutil.which("ninja") is not None:
        return

    candidate_dirs = [str(Path(sys.executable).resolve().parent)]
    try:
        import ninja

        if getattr(ninja, "BIN_DIR", None):
            candidate_dirs.insert(0, str(ninja.BIN_DIR))

    except Exception:
        pass

    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    for candidate in candidate_dirs:
        if candidate and os.path.isdir(candidate) and candidate not in path_parts:
            path_parts.insert(0, candidate)
    os.environ["PATH"] = os.pathsep.join(path_parts)


def _configure_linux_compiler_env() -> None:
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


def _load_jit_native_counter() -> type[Any] | None:
    if os.environ.get("FLOPPY_DISABLE_JIT", "0") == "1":
        return None

    native_dir = Path(__file__).resolve().parent / "native"
    source_paths = [native_dir / rel for rel in _NATIVE_RELATIVE_SOURCES]
    if not all(path.is_file() for path in source_paths):
        return None

    _ensure_ninja_on_path()
    _configure_linux_compiler_env()

    py_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    abi_tag = "rel" if not bool(getattr(getattr(torch, "version", None), "debug", False)) else "dbg"
    raw_name = f"_floppy_native_jit_py{py_tag}_torch{torch.__version__}_{abi_tag}"
    module_name = re.sub(r"[^0-9a-zA-Z_]", "_", raw_name)

    try:
        from torch.utils.cpp_extension import load as jit_load

        module = jit_load(
            name=module_name,
            sources=[str(path) for path in source_paths],
            extra_cflags=_get_jit_extra_cflags(),
            extra_include_paths=[str(native_dir), str(native_dir / "operators")],
            verbose=False,
        )
        return getattr(module, "NativeCounter", None)

    except Exception:
        return None


def _resolve_counter_backend() -> tuple[type[Any], str]:
    forced = os.environ.get("FLOPPY_FORCE_BACKEND", "").strip().lower()

    if forced in ("", "native_aot"):
        try:
            from ._native_counter import NativeCounter as AotNativeCounter
            return AotNativeCounter, "native_aot"

        except Exception as aot_exc:
            if forced == "native_aot":
                raise RuntimeError(
                    f"FLOPPY_FORCE_BACKEND=native_aot failed: {aot_exc}"
                ) from aot_exc

    elif forced == "native_jit":
        jit_cls = _load_jit_native_counter()
        if jit_cls is None:
            raise RuntimeError("FLOPPY_FORCE_BACKEND=native_jit failed to build/load.")

        return jit_cls, "native_jit"

    elif forced == "python_fallback":
        return PythonFallbackCounter, "python_fallback"

    jit_cls = _load_jit_native_counter()
    if jit_cls is not None:
        return jit_cls, "native_jit"

    warnings.warn(
        "FLOPpy native C++ extension could not be loaded or compiled; "
        "falling back to pure-Python TorchDispatchMode counter (higher runtime overhead).",
        RuntimeWarning,
        stacklevel=2,
    )
    return PythonFallbackCounter, "python_fallback"


_COUNTER_CLS, BACKEND_MODE = _resolve_counter_backend()


class UniversalFlopCounter:
    """
    Python interface for the FLOP, BOP, and memory traffic counter.

    Automatically resolves the fastest available backend:
    1) Precompiled C++ extension (`native_aot`),
    2) Cached PyTorch C++ JIT extension (`native_jit`), or
    3) Pure-Python TorchDispatchMode fallback (`python_fallback`).
    """

    def __init__(self, *, collect_diagnostics: bool = False) -> None:
        self._native = _COUNTER_CLS(collect_diagnostics=collect_diagnostics)

    @property
    def backend_mode(self) -> str:
        return BACKEND_MODE

    def start(self) -> UniversalFlopCounter:
        """Start native ATen operator interception."""
        self._native.start()
        return self

    def stop(self) -> UniversalFlopCounter:
        """Stop native ATen operator interception."""
        self._native.stop()
        return self

    def reset(self) -> UniversalFlopCounter:
        """Reset all native counters and diagnostic data."""
        self._native.reset()
        return self

    def restart(self) -> UniversalFlopCounter:
        """Reset counters and start native ATen operator interception."""
        self._native.restart()
        return self

    def stop_and_consume(self) -> tuple[int, int, int]:
        """Stop interception and return (flops, bops, memory_bytes)."""
        return self._native.stop_and_consume()

    def pause(self) -> UniversalFlopCounter:
        """Temporarily suspend counting without removing the callback."""
        self._native.pause()
        return self

    def resume(self) -> UniversalFlopCounter:
        """Resume counting after a pause."""
        self._native.resume()
        return self

    def add_flops(self, value: int) -> UniversalFlopCounter:
        """Add a manual FLOP contribution."""
        numeric_value = int(value)

        if numeric_value < 0:
            raise ValueError("FLOP contribution cannot be negative.")

        self._native.add_flops(numeric_value)
        return self

    def add_bops(self, value: int) -> UniversalFlopCounter:
        """Add a manual BOP contribution."""
        numeric_value = int(value)

        if numeric_value < 0:
            raise ValueError("BOP contribution cannot be negative.")

        self._native.add_bops(numeric_value)
        return self

    def add_memory_bytes(self, value: int) -> UniversalFlopCounter:
        """Add a manual memory traffic contribution (in bytes)."""
        numeric_value = int(value)

        if numeric_value < 0:
            raise ValueError("Memory byte contribution cannot be negative.")

        self._native.add_memory_bytes(numeric_value)
        return self

    @property
    def flops(self) -> int:
        return int(self._native.total_flops)

    @property
    def bops(self) -> int:
        return int(self._native.total_bops)

    @property
    def memory_bytes(self) -> int:
        return int(self._native.total_memory_bytes)

    @property
    def collect_diagnostics(self) -> bool:
        return bool(self._native.collect_diagnostics)

    @collect_diagnostics.setter
    def collect_diagnostics(self, value: bool) -> None:
        self._native.collect_diagnostics = bool(value)

    @property
    def active(self) -> bool:
        return bool(self._native.active)

    @property
    def paused(self) -> bool:
        return bool(self._native.paused)

    @paused.setter
    def paused(self, value: bool) -> None:
        if bool(value):
            self.pause()
        else:
            self.resume()

    @property
    def event_count(self) -> int:
        return int(self._native.event_count)

    @property
    def operator_flops(self) -> dict[str, int]:
        return {
            str(name): int(value)
            for name, value in self._native.operator_flops.items()
        }

    @property
    def operator_bops(self) -> dict[str, int]:
        return {
            str(name): int(value)
            for name, value in self._native.operator_bops.items()
        }

    @property
    def operator_memory_bytes(self) -> dict[str, int]:
        return {
            str(name): int(value)
            for name, value in self._native.operator_memory_bytes.items()
        }

    @property
    def operator_errors(self) -> dict[str, str]:
        return {
            str(name): str(value)
            for name, value in self._native.operator_errors.items()
        }

    def __enter__(self) -> UniversalFlopCounter:
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> bool:
        self.stop()
        return False
