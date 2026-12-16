"""Discovery helpers for optional external benchmark binaries and Python kernel plugins."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sysconfig
from collections.abc import Iterator
from pathlib import Path

_EXTRA_SEARCH_DIRS = (
    "/opt/nccl-tests/build",
    "/opt/rccl-tests/build",
    "/usr/local/cuda/bin",
    "/usr/local/cuda/gds/tools",
    "/usr/local/cuda/extras/demo_suite",
    "/opt/rocm/bin",
    "/usr/local/bin",
)

_EXTERNAL_BINARIES = (
    "fio",
    "ib_write_bw",
    "ib_write_lat",
    "ib_send_bw",
    "ib_send_lat",
    "all_reduce_perf",
    "reduce_scatter_perf",
    "all_gather_perf",
    "alltoall_perf",
    "sendrecv_perf",
    "nvbandwidth",
    "TransferBench",
    "gdsio",
    "cutlass_profiler",
    "hipblaslt-bench",
    "numactl",
)

_OPTIONAL_PYTHON_PLUGINS: tuple[tuple[str, str], ...] = (
    ("liger_kernel", "liger-kernel"),
    ("torchao", "torchao"),
    ("flash_attn", "flash-attn"),
    ("flashinfer", "flashinfer-python"),
    ("aiter", "aiter"),
    ("vllm", "vllm"),
    ("sglang", "sglang"),
)


def _external_binaries(name: str) -> Iterator[str]:
    """Yield executables in PATH order, followed by standard HPC/GPU directories."""
    for directory in dict.fromkeys((*os.get_exec_path(), *_EXTRA_SEARCH_DIRS)):
        if path := shutil.which(name, path=directory or os.curdir):
            yield path


def find_external_binary(name: str) -> str | None:
    return next(_external_binaries(name), None)


def discover_external_tools() -> dict[str, str | None]:
    """Return resolved executable paths (or `None`) for external benchmark tools."""
    discovered = {tool: find_external_binary(tool) for tool in _EXTERNAL_BINARIES}
    for mod_name, dist_name in _OPTIONAL_PYTHON_PLUGINS:
        ver = _detect_plugin_version(mod_name, dist_name)
        if ver is not None:
            discovered[f"py:{dist_name}"] = ver
    return discovered


def detect_optional_python_plugins() -> dict[str, str | None]:
    """Detect optional Python acceleration/serving packages without importing heavy modules."""
    return {
        dist_name: _detect_plugin_version(mod_name, dist_name)
        for mod_name, dist_name in _OPTIONAL_PYTHON_PLUGINS
    }


def module_available(module_name: str) -> bool:
    """A dotted spec such as cuda.core raises ImportError if its parent is absent."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _detect_plugin_version(module_name: str, dist_name: str) -> str | None:
    if not module_available(module_name):
        return None
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def _select_ptxas(bundled: str, targets: set[str]) -> str:
    """Respect an explicit assembler and prefer Triton's own when it supports all targets."""
    override = os.environ.get("TRITON_PTXAS_PATH")
    candidates = [override] if override else [bundled, *_external_binaries("ptxas")]
    for path in dict.fromkeys(candidates):
        try:
            for target in targets:
                subprocess.run(
                    [path, f"--gpu-name={target}", "--version"],
                    check=True,
                    capture_output=True,
                    timeout=5,
                )
        except (OSError, subprocess.SubprocessError):
            continue
        if path != bundled:
            os.environ["TRITON_PTXAS_PATH"] = path
        return path
    raise RuntimeError(f"Set TRITON_PTXAS_PATH to a ptxas supporting {', '.join(sorted(targets))}.")


def prepare_triton() -> str | None:
    """Check GPU JIT prerequisites before launching any timed work or local ranks."""
    import torch

    if not torch.cuda.is_available():
        return None

    import triton

    compiler = os.environ.get("CC") or shutil.which("clang") or "gcc"
    check = subprocess.run(
        [compiler, "-E", "-x", "c", "-I" + sysconfig.get_path("include"), "-"],
        check=False,
        input=b"#include <Python.h>\n",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=10,
    )
    if check.returncode:
        raise RuntimeError(
            "Triton requires a C compiler and Python development headers. "
            "Use uv-managed Python or install matching Python headers. "
            + check.stderr.decode(errors="replace").strip()
        )
    if torch.version.hip:
        return None
    bundled = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
    caps = {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
    targets = {f"sm_{major}{minor}" + ("a" if major >= 9 else "") for major, minor in caps}
    return _select_ptxas(str(bundled), targets)
