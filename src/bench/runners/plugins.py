"""Discovery helpers for optional external benchmark binaries and Python kernel plugins."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
from pathlib import Path

_EXTRA_SEARCH_DIRS = (
    "/opt/nccl-tests/build",
    "/opt/rccl-tests/build",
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


def find_external_binary(name: str) -> str | None:
    """Locate an executable binary on `PATH` or standard HPC/GPU container paths."""
    found = shutil.which(name)
    if found:
        return found
    for d in _EXTRA_SEARCH_DIRS:
        candidate = Path(d) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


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
