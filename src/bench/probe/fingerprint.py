"""Confounding-environment fingerprinter capturing BIOS, OS, kernel, fabric, and software state."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from bench.core.models import BackendName, EnvironmentFingerprint, GpuSpec
from bench.runners.plugins import discover_external_tools

_ENV_CAPTURE_PREFIXES = (
    "NCCL_",
    "RCCL_",
    "CUDA_",
    "HIP_",
    "HSA_",
    "ROCR_",
    "UCX_",
    "FI_",
    "OMP_",
    "MKL_",
    "PYTORCH_",
    "TORCH_",
    "TRITON_",
    "HF_HUB_",
    "TRANSFORMERS_",
    "BENCH_",
)
_SECRET_SUBSTRINGS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "AUTH", "CREDENTIAL")


def _read_text(path: str | Path) -> str | None:
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace").strip()
        return raw if raw else None
    except OSError:
        return None


def _extract_bracketed_option(raw: str | None) -> str | None:
    if not raw:
        return None
    match = re.search(r"\[([^\]]+)\]", raw)
    return match.group(1) if match else raw


def _read_os_release() -> str:
    content = _read_text("/etc/os-release")
    if content:
        for line in content.splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    return f"{platform.system()} {platform.release()}"


def _parse_iommu_mode(cmdline: str | None) -> str | None:
    if not cmdline:
        return None
    tokens = [tok for tok in cmdline.split() if "iommu" in tok.lower()]
    if tokens:
        return " ".join(tokens)
    if Path("/sys/kernel/iommu_groups").is_dir():
        try:
            has_groups = any(Path("/sys/kernel/iommu_groups").iterdir())
            return "active_default" if has_groups else "disabled"
        except OSError:
            pass
    return None


def _read_numa_distance_matrix() -> list[list[int]]:
    node_root = Path("/sys/devices/system/node")
    if not node_root.is_dir():
        return []
    node_dirs = sorted(
        (p for p in node_root.iterdir() if p.is_dir() and re.fullmatch(r"node\d+", p.name)),
        key=lambda p: int(p.name[4:]),
    )
    matrix: list[list[int]] = []
    for nd in node_dirs:
        dist_txt = _read_text(nd / "distance")
        if not dist_txt:
            continue
        try:
            matrix.append([int(x) for x in dist_txt.split()])
        except ValueError:
            return []
    return matrix


def _infer_nps_mode(sockets: int, numa_nodes: int, cpu_vendor: str) -> str | None:
    if sockets <= 0 or numa_nodes <= 0:
        return None
    if "amd" in cpu_vendor.lower() and numa_nodes >= sockets:
        per_socket = numa_nodes // sockets
        if per_socket in (1, 2, 4):
            return f"NPS{per_socket}"
    return None


def _detect_pcie_acs_bridges() -> list[str]:
    lspci = shutil.which("lspci")
    if not lspci:
        return []
    try:
        proc = subprocess.run(
            [lspci, "-vv"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []

    enabled_bridges: list[str] = []
    current_bdf: str | None = None
    for line in proc.stdout.splitlines():
        if line and not line[0].isspace():
            current_bdf = line.split()[0]
        elif current_bdf and "ACSCtl:" in line and "SrcValid+" in line:
            enabled_bridges.append(current_bdf)
    return sorted(set(enabled_bridges))


def _read_memlock_ulimit() -> int | None:
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == resource.RLIM_INFINITY or soft < 0:
            return -1
        return int(soft)
    except (OSError, ValueError):
        return None


def _read_loaded_modules() -> set[str]:
    raw = _read_text("/proc/modules")
    if not raw:
        return set()
    mods: set[str] = set()
    for line in raw.splitlines():
        parts = line.split()
        if parts:
            mods.add(parts[0].lower())
    return mods


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_state(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    git_bin = shutil.which("git")
    if not git_bin:
        return None, None
    work_dir = cwd or Path.cwd()
    try:
        sha_proc = subprocess.run(
            [git_bin, "-C", str(work_dir), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if sha_proc.returncode != 0:
            return None, None
        sha = sha_proc.stdout.strip() or None
        status_proc = subprocess.run(
            [git_bin, "-C", str(work_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return sha, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _capture_safe_env() -> dict[str, str]:
    captured: dict[str, str] = {}
    for key, val in sorted(os.environ.items()):
        upper = key.upper()
        if not upper.startswith(_ENV_CAPTURE_PREFIXES):
            continue
        if any(secret in upper for secret in _SECRET_SUBSTRINGS):
            continue
        captured[key] = val
    return captured


def _infer_p2p_fabric_type(backend: BackendName, gpus: Sequence[GpuSpec]) -> str:
    if not gpus:
        return "none"
    if len(gpus) == 1:
        return "single_gpu"
    if backend == "cuda":
        try:
            import pynvml

            nvml_err = getattr(pynvml, "NVMLError", RuntimeError)
            pynvml.nvmlInit()
            if not gpus[0].uuid:
                return "pcie_or_nvlink"
            try:
                h0 = pynvml.nvmlDeviceGetHandleByUUID(gpus[0].uuid)
            except nvml_err:
                return "pcie_or_nvlink"
            for link in range(18):
                try:
                    if pynvml.nvmlDeviceGetNvLinkState(h0, link):
                        return "nvlink"
                except (nvml_err, OSError, RuntimeError, ValueError):
                    break
        except (ImportError, OSError, RuntimeError, AttributeError):
            return "pcie_or_nvlink"
        return "pcie_or_nvlink"
    if backend == "rocm":
        return "xgmi_or_pcie"
    return "unknown"


def collect_environment_fingerprint(
    *,
    backend: BackendName,
    gpus: Sequence[GpuSpec],
    cpu_vendor: str,
    sockets: int,
    numa_nodes: int,
    gpu_driver_version: str | None = None,
    runtime_toolkit_version: str | None = None,
) -> EnvironmentFingerprint:
    """Capture a complete hardware, BIOS, OS, fabric, and software environment fingerprint."""
    cmdline = _read_text("/proc/cmdline")
    numa_bal_raw = _read_text("/proc/sys/kernel/numa_balancing")
    numa_balancing = int(numa_bal_raw) if (numa_bal_raw and numa_bal_raw.isdigit()) else None

    loaded_mods = _read_loaded_modules()
    gdr_loaded: bool | None = None
    gds_loaded: bool | None = None
    if loaded_mods:
        gdr_loaded = any(
            m in loaded_mods for m in ("nvidia_peermem", "nv_peer_mem", "amdgpu")
        ) and ("ib_uverbs" in loaded_mods or "mlx5_ib" in loaded_mods)
        gds_loaded = "nvidia_fs" in loaded_mods

    torch_ver: str | None = None
    try:
        import torch

        torch_ver = torch.__version__
        if runtime_toolkit_version is None:
            if backend == "cuda" and torch.version.cuda:
                runtime_toolkit_version = f"cuda-{torch.version.cuda}"
            elif backend == "rocm" and getattr(torch.version, "hip", None):
                runtime_toolkit_version = f"rocm-{torch.version.hip}"
    except (ImportError, OSError, RuntimeError, AttributeError):
        torch_ver = _pkg_version("torch")

    git_sha, git_dirty = _git_state()

    return EnvironmentFingerprint(
        hostname=socket.gethostname(),
        os_release=_read_os_release(),
        kernel_version=platform.release(),
        kernel_cmdline=cmdline,
        bios_vendor=_read_text("/sys/class/dmi/id/bios_vendor"),
        bios_version=_read_text("/sys/class/dmi/id/bios_version"),
        nps_mode=_infer_nps_mode(sockets, numa_nodes, cpu_vendor),
        iommu_mode=_parse_iommu_mode(cmdline),
        pcie_acs_enabled_bridges=_detect_pcie_acs_bridges(),
        cpu_governor=_read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        numa_balancing=numa_balancing,
        thp_enabled=_extract_bracketed_option(
            _read_text("/sys/kernel/mm/transparent_hugepage/enabled")
        ),
        thp_defrag=_extract_bracketed_option(
            _read_text("/sys/kernel/mm/transparent_hugepage/defrag")
        ),
        memlock_ulimit_bytes=_read_memlock_ulimit(),
        numa_distance_matrix=_read_numa_distance_matrix(),
        gpu_driver_version=gpu_driver_version,
        runtime_toolkit_version=runtime_toolkit_version,
        p2p_fabric_type=_infer_p2p_fabric_type(backend, gpus),
        gdr_module_loaded=gdr_loaded,
        gds_module_loaded=gds_loaded,
        python_version=platform.python_version() or sys.version.split()[0],
        torch_version=torch_ver,
        triton_version=_pkg_version("triton") or _pkg_version("pytorch-triton-rocm"),
        liger_version=_pkg_version("liger-kernel"),
        torchao_version=_pkg_version("torchao"),
        external_tools=discover_external_tools(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        captured_env=_capture_safe_env(),
    )
