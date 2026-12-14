"""Hardware-agnostic L0 dynamic discovery for CPU, GPUs (CUDA/ROCm/Mock), Mounts, and NICs."""

from __future__ import annotations

import os
import platform
import re
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cpuinfo
import psutil

from bench.config import BenchmarkConfig, ModelSpec, load_model_spec
from bench.core.models import (
    Anomaly,
    BackendName,
    CpuSpec,
    GpuSpec,
    L0ProbeResult,
    MountSpec,
    NicSpec,
)
from bench.probe.fingerprint import collect_environment_fingerprint
from bench.probe.isa_table import (
    derive_cpu_theoretical_specs,
    derive_gpu_theoretical_specs,
    get_supported_dtypes_for_hardware,
)

_RAM_FSTYPES = {"tmpfs", "ramfs", "rootfs"}
_NETWORK_FSTYPES = {
    "nfs",
    "nfs4",
    "lustre",
    "weka",
    "wekafs",
    "gpfs",
    "ceph",
    "3fs",
    "beegfs",
    "glusterfs",
    "cifs",
    "smb",
    "fuse.sshfs",
    "fuse.lustre",
    "fuse.weka",
}
_PSEUDO_FSTYPES = {
    "proc",
    "sysfs",
    "devtmpfs",
    "devpts",
    "cgroup",
    "cgroup2",
    "pstore",
    "bpf",
    "autofs",
    "mqueue",
    "hugetlbfs",
    "debugfs",
    "tracefs",
    "securityfs",
    "configfs",
    "fusectl",
    "efivarfs",
    "squashfs",
    "nsfs",
    "binfmt_misc",
    "rpc_pipefs",
    "iso9660",
}


def _parse_size_str_to_bytes(raw: str | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    txt = str(raw).strip().upper()
    match = re.fullmatch(r"(\d+)\s*([KMG]?B?)?", txt)
    if not match:
        return None
    val = int(match.group(1))
    unit = match.group(2) or ""
    if unit.startswith("K"):
        return val * 1024
    if unit.startswith("M"):
        return val * 1024 * 1024
    if unit.startswith("G"):
        return val * 1024 * 1024 * 1024
    return val if val > 0 else None


def _read_sysfs_cpu_caches() -> tuple[int | None, int | None, int | None]:
    """Read exact L1d (per-core), L2 (per-core), and total system L3 cache bytes from Linux sysfs."""
    cpu_root = Path("/sys/devices/system/cpu")
    if not cpu_root.is_dir():
        return None, None, None

    l1d_per_core: int | None = None
    l2_per_core: int | None = None
    l3_seen_groups: dict[str, int] = {}

    cpu_dirs = sorted(
        (p for p in cpu_root.iterdir() if p.is_dir() and re.fullmatch(r"cpu\d+", p.name)),
        key=lambda p: int(p.name[3:]),
    )
    for cdir in cpu_dirs:
        cache_dir = cdir / "cache"
        if not cache_dir.is_dir():
            continue
        for idx_dir in cache_dir.iterdir():
            if not idx_dir.is_dir() or not idx_dir.name.startswith("index"):
                continue
            try:
                level = int((idx_dir / "level").read_text(encoding="utf-8").strip())
                ctype = (idx_dir / "type").read_text(encoding="utf-8").strip().lower()
                size_b = _parse_size_str_to_bytes(
                    (idx_dir / "size").read_text(encoding="utf-8").strip()
                )
                shared = (idx_dir / "shared_cpu_list").read_text(encoding="utf-8").strip()
            except (OSError, ValueError):
                continue
            if not size_b:
                continue
            if level == 1 and "data" in ctype and l1d_per_core is None:
                l1d_per_core = size_b
            elif level == 2 and l2_per_core is None:
                l2_per_core = size_b
            elif level == 3 and shared not in l3_seen_groups:
                l3_seen_groups[shared] = size_b

    l3_total = sum(l3_seen_groups.values()) if l3_seen_groups else None
    return l1d_per_core, l2_per_core, l3_total


def _count_sockets_and_numa() -> tuple[int, int]:
    sockets_seen: set[str] = set()
    cpu_root = Path("/sys/devices/system/cpu")
    if cpu_root.is_dir():
        for cdir in cpu_root.iterdir():
            if cdir.is_dir() and re.fullmatch(r"cpu\d+", cdir.name):
                pkg_file = cdir / "topology" / "physical_package_id"
                try:
                    sockets_seen.add(pkg_file.read_text(encoding="utf-8").strip())
                except OSError:
                    pass
    sockets = max(1, len(sockets_seen))

    node_root = Path("/sys/devices/system/node")
    numa_nodes = 1
    if node_root.is_dir():
        nodes = [p for p in node_root.iterdir() if p.is_dir() and re.fullmatch(r"node\d+", p.name)]
        if nodes:
            numa_nodes = len(nodes)
    return sockets, numa_nodes


def discover_cpu() -> CpuSpec:
    """Discover host CPU topology, cache hierarchy, frequencies, ISA flags, and derived ceilings."""
    info = cpuinfo.get_cpu_info()
    vendor = str(info.get("vendor_id_raw") or info.get("vendor_id") or "unknown")
    brand = str(info.get("brand_raw") or platform.processor() or "Unknown CPU")
    arch = str(info.get("arch_string_raw") or platform.machine() or "unknown")

    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    sockets, numa_nodes = _count_sockets_and_numa()

    freq = psutil.cpu_freq()
    base_mhz: float | None = None
    max_mhz: float | None = None
    if freq is not None:
        if freq.current and freq.current > 0:
            base_mhz = round(float(freq.current), 1)
        if freq.max and freq.max > 0:
            max_mhz = round(float(freq.max), 1)
    hz_advertised = info.get("hz_advertised")
    if base_mhz is None and isinstance(hz_advertised, (list, tuple)) and len(hz_advertised) >= 1:
        hz_val = float(hz_advertised[0])
        if hz_val > 0:
            base_mhz = round(hz_val / 1e6, 1)
    if max_mhz is None:
        max_sys = Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
        try:
            khz = int(max_sys.read_text(encoding="utf-8").strip())
            if khz > 0:
                max_mhz = round(khz / 1000.0, 1)
        except (OSError, ValueError):
            max_mhz = base_mhz

    l1d_b, l2_b, l3_b = _read_sysfs_cpu_caches()
    if l1d_b is None:
        l1d_b = _parse_size_str_to_bytes(info.get("l1_data_cache_size"))
    if l2_b is None:
        l2_b = _parse_size_str_to_bytes(info.get("l2_cache_size"))
    if l3_b is None:
        l3_b = _parse_size_str_to_bytes(info.get("l3_cache_size"))

    vm = psutil.virtual_memory()
    flags = sorted({str(f) for f in (info.get("flags") or []) if f})

    mem_bw_gbps, dense_tflops = derive_cpu_theoretical_specs(
        vendor=vendor,
        brand=brand,
        arch=arch,
        sockets=sockets,
        physical_cores=physical,
        max_boost_clock_mhz=max_mhz,
        base_clock_mhz=base_mhz,
        isa_flags=flags,
    )

    return CpuSpec(
        vendor=vendor,
        brand=brand,
        arch=arch,
        sockets=sockets,
        physical_cores=physical,
        logical_cpus=logical,
        numa_nodes=numa_nodes,
        base_clock_mhz=base_mhz,
        max_boost_clock_mhz=max_mhz,
        l1d_cache_bytes=l1d_b,
        l2_cache_bytes=l2_b,
        l3_cache_bytes=l3_b,
        total_ram_bytes=int(vm.total),
        free_ram_bytes=int(vm.available),
        isa_flags=flags,
        derived_mem_bw_spec_gbps=mem_bw_gbps,
        derived_dense_tflops_spec=dense_tflops,
    )


def _pcie_numa_node(pci_bus_id: str | None) -> int | None:
    if not pci_bus_id:
        return None
    parts = pci_bus_id.lower().split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        # Normalize 00000000:01:00.0 -> 0000:01:00.0
        bdf = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}"
    else:
        bdf = pci_bus_id.lower()
    sys_path = Path(f"/sys/bus/pci/devices/{bdf}/numa_node")
    try:
        val = int(sys_path.read_text(encoding="utf-8").strip())
        return max(val, 0)
    except (OSError, ValueError):
        return None


def discover_gpus(
    *,
    mock_gpus: int | None = None,
) -> tuple[BackendName, list[GpuSpec], str | None]:
    """Discover all GPUs across CUDA/NVML, ROCm/AMDSMI, or synthetic mock topologies."""
    if mock_gpus is not None:
        if mock_gpus <= 0:
            return "cpu", [], None
        specs: list[GpuSpec] = []
        for idx in range(mock_gpus):
            mem_bw, tflops = derive_gpu_theoretical_specs(
                vendor="nvidia",
                name="NVIDIA HGX B300 (Mock)",
                arch_code="sm_103",
                sm_or_cu_count=148,
                max_sm_clock_mhz=1980,
                mem_bus_width_bits=8192,
                max_mem_clock_mhz=3906,
            )
            specs.append(
                GpuSpec(
                    index=idx,
                    vendor="nvidia",
                    name="NVIDIA HGX B300 (Mock)",
                    uuid=f"GPU-MOCK-{idx:04d}",
                    pci_bus_id=f"0000:{(idx + 1) * 0x10:02x}:00.0",
                    numa_node=0 if idx < (mock_gpus // 2 or 1) else 1,
                    arch_code="sm_103",
                    compute_capability="10.3",
                    reported_sm_cu_count=148,
                    active_sm_cu_count=148,
                    l2_or_llc_bytes=126 * 1024 * 1024,
                    vram_total_bytes=288 * (1024**3),
                    vram_free_bytes=276 * (1024**3),
                    mem_bus_width_bits=8192,
                    max_sm_clock_mhz=1980,
                    max_mem_clock_mhz=3906,
                    power_limit_watts=1100.0,
                    default_tdp_watts=1100.0,
                    pcie_current_gen=5,
                    pcie_current_width=16,
                    pcie_max_gen=6,
                    pcie_max_width=16,
                    vbios_version="98.00.MOCK.01",
                    ecc_enabled=True,
                    derived_mem_bw_spec_gbps=mem_bw,
                    derived_dense_tflops_spec=tflops,
                )
            )
        return "cuda", specs, "mock-driver"

    torch_mod: Any = None
    torch_has_gpu = False
    is_rocm_torch = False
    try:
        import torch

        torch_mod = torch
        torch_has_gpu = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
        is_rocm_torch = bool(getattr(torch.version, "hip", None))
    except (ImportError, OSError, RuntimeError, AttributeError):
        torch_mod = None

    if is_rocm_torch:
        gpus, drv = _discover_rocm_gpus(torch_mod)
        if gpus:
            return "rocm", gpus, drv

    cuda_gpus, cuda_drv = _discover_cuda_gpus(torch_mod if torch_has_gpu else None)
    if cuda_gpus:
        return "cuda", cuda_gpus, cuda_drv

    rocm_gpus, rocm_drv = _discover_rocm_gpus(torch_mod if torch_has_gpu else None)
    if rocm_gpus:
        return "rocm", rocm_gpus, rocm_drv

    return "cpu", [], None


def _discover_cuda_gpus(torch_mod: Any) -> tuple[list[GpuSpec], str | None]:
    nvml_ok = False
    pynvml: Any = None
    driver_ver: str | None = None
    nvml_count = 0
    nvml_errs: tuple[type[BaseException], ...] = (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        ValueError,
    )
    try:
        import pynvml as _pynvml

        nvml_exc = getattr(_pynvml, "NVMLError", None)
        if isinstance(nvml_exc, type) and issubclass(nvml_exc, BaseException):
            nvml_errs = (nvml_exc, *nvml_errs)
        _pynvml.nvmlInit()
        pynvml = _pynvml
        nvml_ok = True
        raw_drv = pynvml.nvmlSystemGetDriverVersion()
        driver_ver = raw_drv.decode("utf-8") if isinstance(raw_drv, bytes) else str(raw_drv)
        nvml_count = int(pynvml.nvmlDeviceGetCount())
    except nvml_errs:
        nvml_ok = False

    torch_count = int(torch_mod.cuda.device_count()) if torch_mod is not None else 0
    count = max(torch_count, nvml_count)
    if count == 0:
        return [], driver_ver

    def _nvml_try(fn: Any, *args: Any) -> Any:
        try:
            res = fn(*args)
            return res.decode("utf-8") if isinstance(res, bytes) else res
        except nvml_errs:
            return None

    specs: list[GpuSpec] = []
    for idx in range(count):
        props = (
            torch_mod.cuda.get_device_properties(idx)
            if (torch_mod is not None and idx < torch_count)
            else None
        )
        handle = (
            _nvml_try(pynvml.nvmlDeviceGetHandleByIndex, idx)
            if (nvml_ok and idx < nvml_count)
            else None
        )

        name = (
            props.name
            if props is not None
            else str(_nvml_try(pynvml.nvmlDeviceGetName, handle) or f"NVIDIA GPU {idx}")
        )
        major: int | None = int(props.major) if props is not None else None
        minor: int | None = int(props.minor) if props is not None else None
        if (major is None or minor is None) and handle is not None:
            cc = _nvml_try(pynvml.nvmlDeviceGetCudaComputeCapability, handle)
            if isinstance(cc, tuple) and len(cc) == 2:
                major, minor = int(cc[0]), int(cc[1])

        arch_code = f"sm_{major}{minor}" if (major is not None and minor is not None) else "unknown"
        comp_cap = f"{major}.{minor}" if (major is not None and minor is not None) else None
        sm_count = int(props.multi_processor_count) if props is not None else 0
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0) if props is not None else 0

        vram_total = int(props.total_memory) if props is not None else 0
        vram_free = vram_total
        if torch_mod is not None and idx < torch_count:
            try:
                free_b, total_b = torch_mod.cuda.mem_get_info(idx)
                vram_free = int(free_b)
                vram_total = int(total_b)
            except (RuntimeError, OSError, ValueError):
                vram_free = vram_total

        uuid: str | None = None
        pci_bus_id: str | None = None
        bus_width: int | None = None
        max_sm_clk: int | None = None
        max_mem_clk: int | None = None
        pwr_limit_w: float | None = None
        default_tdp_w: float | None = None
        pcie_cur_gen: int | None = None
        pcie_cur_w: int | None = None
        pcie_max_gen: int | None = None
        pcie_max_w: int | None = None
        vbios: str | None = None
        ecc_enabled: bool | None = None
        ecc_vol = 0
        ecc_agg = 0

        if handle is not None:
            uuid = _nvml_try(pynvml.nvmlDeviceGetUUID, handle)
            pci_info = _nvml_try(pynvml.nvmlDeviceGetPciInfo, handle)
            if pci_info is not None:
                raw_bdf = getattr(pci_info, "busId", None)
                pci_bus_id = (
                    raw_bdf.decode("utf-8")
                    if isinstance(raw_bdf, bytes)
                    else (str(raw_bdf) if raw_bdf else None)
                )
            mem_info = _nvml_try(pynvml.nvmlDeviceGetMemoryInfo, handle)
            if mem_info is not None and vram_total == 0:
                vram_total = int(mem_info.total)
                vram_free = int(mem_info.free)
            bw = _nvml_try(pynvml.nvmlDeviceGetMemoryBusWidth, handle)
            bus_width = int(bw) if bw is not None else None
            sc = _nvml_try(pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_SM)
            max_sm_clk = int(sc) if sc is not None else None
            mc = _nvml_try(pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_MEM)
            max_mem_clk = int(mc) if mc is not None else None
            pl = _nvml_try(pynvml.nvmlDeviceGetPowerManagementLimit, handle)
            pwr_limit_w = round(float(pl) / 1000.0, 1) if pl is not None else None
            dl = _nvml_try(pynvml.nvmlDeviceGetPowerManagementDefaultLimit, handle)
            default_tdp_w = round(float(dl) / 1000.0, 1) if dl is not None else None
            cg = _nvml_try(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
            pcie_cur_gen = int(cg) if cg is not None else None
            cw = _nvml_try(pynvml.nvmlDeviceGetCurrPcieLinkWidth, handle)
            pcie_cur_w = int(cw) if cw is not None else None
            mg = _nvml_try(pynvml.nvmlDeviceGetMaxPcieLinkGeneration, handle)
            pcie_max_gen = int(mg) if mg is not None else None
            mw = _nvml_try(pynvml.nvmlDeviceGetMaxPcieLinkWidth, handle)
            pcie_max_w = int(mw) if mw is not None else None
            vb = _nvml_try(pynvml.nvmlDeviceGetVbiosVersion, handle)
            vbios = str(vb) if vb else None
            ecc_mode = _nvml_try(pynvml.nvmlDeviceGetEccMode, handle)
            if isinstance(ecc_mode, tuple) and ecc_mode:
                ecc_enabled = bool(ecc_mode[0])
            ev = _nvml_try(
                pynvml.nvmlDeviceGetTotalEccErrors,
                handle,
                pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                pynvml.NVML_VOLATILE_ECC,
            )
            if isinstance(ev, int):
                ecc_vol = ev
            ea = _nvml_try(
                pynvml.nvmlDeviceGetTotalEccErrors,
                handle,
                pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                pynvml.NVML_AGGREGATE_ECC,
            )
            if isinstance(ea, int):
                ecc_agg = ea

        mem_bw_spec, dense_tflops_spec = derive_gpu_theoretical_specs(
            vendor="nvidia",
            name=name,
            arch_code=arch_code,
            sm_or_cu_count=sm_count,
            max_sm_clock_mhz=max_sm_clk,
            mem_bus_width_bits=bus_width,
            max_mem_clock_mhz=max_mem_clk,
        )

        specs.append(
            GpuSpec(
                index=idx,
                vendor="nvidia",
                name=name,
                uuid=uuid,
                pci_bus_id=pci_bus_id,
                numa_node=_pcie_numa_node(pci_bus_id),
                arch_code=arch_code,
                compute_capability=comp_cap,
                reported_sm_cu_count=sm_count,
                l2_or_llc_bytes=l2_bytes,
                vram_total_bytes=vram_total,
                vram_free_bytes=vram_free,
                mem_bus_width_bits=bus_width,
                max_sm_clock_mhz=max_sm_clk,
                max_mem_clock_mhz=max_mem_clk,
                power_limit_watts=pwr_limit_w,
                default_tdp_watts=default_tdp_w,
                pcie_current_gen=pcie_cur_gen,
                pcie_current_width=pcie_cur_w,
                pcie_max_gen=pcie_max_gen,
                pcie_max_width=pcie_max_w,
                vbios_version=vbios,
                ecc_enabled=ecc_enabled,
                ecc_volatile_uncorrected=ecc_vol,
                ecc_aggregate_uncorrected=ecc_agg,
                derived_mem_bw_spec_gbps=mem_bw_spec,
                derived_dense_tflops_spec=dense_tflops_spec,
            )
        )
    return specs, driver_ver


def _discover_rocm_gpus(torch_mod: Any) -> tuple[list[GpuSpec], str | None]:
    amdsmi: Any = None
    handles: list[Any] = []
    driver_ver: str | None = None
    amd_errs: tuple[type[BaseException], ...] = (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        ValueError,
    )
    try:
        import amdsmi as _amdsmi

        amd_exc = getattr(_amdsmi, "AmdSmiException", None)
        if isinstance(amd_exc, type) and issubclass(amd_exc, BaseException):
            amd_errs = (amd_exc, *amd_errs)
        _amdsmi.amdsmi_init()
        amdsmi = _amdsmi
        handles = list(amdsmi.amdsmi_get_processor_handles())
        drv_info = amdsmi.amdsmi_get_gpu_driver_info(handles[0]) if handles else None
        if isinstance(drv_info, dict):
            driver_ver = str(drv_info.get("driver_version") or "") or None
    except amd_errs:
        handles = []

    def _amd_try(fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except amd_errs:
            return None

    torch_count = (
        int(torch_mod.cuda.device_count())
        if (torch_mod is not None and getattr(torch_mod.version, "hip", None))
        else 0
    )
    count = max(torch_count, len(handles))
    if count == 0:
        return [], driver_ver

    specs: list[GpuSpec] = []
    for idx in range(count):
        props = (
            torch_mod.cuda.get_device_properties(idx)
            if (torch_mod is not None and idx < torch_count)
            else None
        )
        handle = handles[idx] if idx < len(handles) else None

        name = props.name if props is not None else f"AMD Instinct GPU {idx}"
        gcn_arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0] if props else ""
        arch_code = gcn_arch or "unknown"
        cu_count = int(props.multi_processor_count) if props is not None else 0
        llc_bytes = int(getattr(props, "L2_cache_size", 0) or 0) if props is not None else 0
        if "mi355" in name.lower() or "mi350" in name.lower() or "mi300" in name.lower():
            # Include 256 MiB Infinity Cache (MALL) when PyTorch reports per-XCD L2 only
            llc_bytes = max(llc_bytes, 256 * 1024 * 1024)

        vram_total = int(props.total_memory) if props is not None else 0
        vram_free = vram_total
        if torch_mod is not None and idx < torch_count:
            try:
                free_b, total_b = torch_mod.cuda.mem_get_info(idx)
                vram_free = int(free_b)
                vram_total = int(total_b)
            except (RuntimeError, OSError, ValueError):
                vram_free = vram_total

        uuid: str | None = None
        pci_bdf: str | None = None
        vbios: str | None = None
        part_mode: str | None = None
        pwr_cap_w: float | None = None

        if handle is not None and amdsmi is not None:
            asic = _amd_try(amdsmi.amdsmi_get_gpu_asic_info, handle)
            if isinstance(asic, dict) and asic.get("market_name") and props is None:
                name = str(asic["market_name"])
            raw_uuid = _amd_try(amdsmi.amdsmi_get_gpu_device_uuid, handle)
            uuid = str(raw_uuid) if raw_uuid is not None else None
            raw_bdf = _amd_try(amdsmi.amdsmi_get_gpu_bdf_id, handle)
            pci_bdf = str(raw_bdf) if raw_bdf is not None else None
            vb = _amd_try(amdsmi.amdsmi_get_gpu_vbios_info, handle)
            if isinstance(vb, dict) and vb.get("version"):
                vbios = str(vb["version"])
            cp = _amd_try(amdsmi.amdsmi_get_gpu_compute_partition, handle)
            mp = _amd_try(amdsmi.amdsmi_get_gpu_memory_partition, handle)
            if cp is not None and mp is not None:
                part_mode = f"{cp}/{mp}"
            pinfo = _amd_try(amdsmi.amdsmi_get_power_info, handle)
            if isinstance(pinfo, dict) and pinfo.get("power_limit") is not None:
                pwr_cap_w = round(float(pinfo["power_limit"]) / 1e6, 1)

        mem_bw_spec, dense_tflops_spec = derive_gpu_theoretical_specs(
            vendor="amd",
            name=name,
            arch_code=arch_code,
            sm_or_cu_count=cu_count,
            max_sm_clock_mhz=None,
            mem_bus_width_bits=None,
            max_mem_clock_mhz=None,
        )

        specs.append(
            GpuSpec(
                index=idx,
                vendor="amd",
                name=name,
                uuid=uuid,
                pci_bus_id=pci_bdf,
                numa_node=_pcie_numa_node(pci_bdf),
                arch_code=arch_code,
                reported_sm_cu_count=cu_count,
                l2_or_llc_bytes=llc_bytes,
                vram_total_bytes=vram_total,
                vram_free_bytes=vram_free,
                power_limit_watts=pwr_cap_w,
                vbios_version=vbios,
                partition_mode=part_mode,
                derived_mem_bw_spec_gbps=mem_bw_spec,
                derived_dense_tflops_spec=dense_tflops_spec,
            )
        )
    return specs, driver_ver


def discover_mounts(
    mounts_cfg: Sequence[str] | Literal["auto"] = "auto",
) -> list[MountSpec]:
    """Discover writable filesystem mountpoints for Cold vs. Warm I/O benchmarking."""
    parts = psutil.disk_partitions(all=True)
    part_by_mount = {p.mountpoint: p for p in parts}

    def _resolve_mount_info(target: Path) -> tuple[str, str]:
        best_mp = ""
        best_dev = "unknown"
        best_fs = "unknown"
        target_str = str(target)
        for mp, p in part_by_mount.items():
            if (
                target_str == mp or target_str.startswith(mp.rstrip("/") + "/") or mp == "/"
            ) and len(mp) > len(best_mp):
                best_mp = mp
                best_dev = p.device or "unknown"
                best_fs = p.fstype or "unknown"
        return best_dev, best_fs

    candidates: list[Path] = []
    if mounts_cfg != "auto":
        for raw in mounts_cfg:
            p = Path(raw).expanduser().resolve()
            if p.is_dir():
                candidates.append(p)
    else:
        seen_devs: set[int] = set()
        # Prioritize current workspace persistent disk first, then root, /tmp, and data/parallel-FS mounts
        priority_paths = [Path.cwd().resolve(), Path("/"), Path("/tmp")]
        for part in parts:
            fstype_l = (part.fstype or "").lower()
            if fstype_l in _PSEUDO_FSTYPES or fstype_l in {"9p", "drvfs", "vboxsf", "hgfs"}:
                continue
            mp_path = Path(part.mountpoint)
            if mp_path.name.startswith(("snap", "loop")) or "/snap/" in part.mountpoint:
                continue
            if part.mountpoint.startswith(("/boot", "/run", "/sys", "/proc", "/dev", "/mnt/wsl")):
                continue
            priority_paths.append(mp_path)

        for cand in priority_paths:
            if not cand.is_dir():
                continue
            try:
                st = cand.stat()
            except OSError:
                continue
            if st.st_dev in seen_devs:
                continue
            if not os.access(cand, os.W_OK | os.X_OK):
                continue
            seen_devs.add(st.st_dev)
            candidates.append(cand)

    results: list[MountSpec] = []
    seen_paths: set[str] = set()
    for path in candidates:
        p_str = str(path)
        if p_str in seen_paths:
            continue
        seen_paths.add(p_str)
        try:
            usage = shutil.disk_usage(path)
        except OSError:
            continue
        if usage.total <= 0:
            continue
        writable = os.access(path, os.W_OK | os.X_OK)
        if mounts_cfg == "auto" and (not writable or usage.free < 64 * 1024 * 1024):
            continue
        dev, fstype = _resolve_mount_info(path)
        fstype_l = fstype.lower()
        results.append(
            MountSpec(
                mountpoint=p_str,
                device=dev,
                fstype=fstype,
                total_bytes=int(usage.total),
                free_bytes=int(usage.free),
                is_ram_backed=fstype_l in _RAM_FSTYPES,
                is_network_fs=fstype_l in _NETWORK_FSTYPES or fstype_l.startswith("fuse."),
                writable=writable,
            )
        )
    return results


def discover_nics() -> list[NicSpec]:
    """Discover RDMA InfiniBand / RoCEv2 HCAs and active high-speed Ethernet interfaces."""
    nics: list[NicSpec] = []
    ib_root = Path("/sys/class/infiniband")
    ib_by_netdev: dict[str, str] = {}

    if ib_root.is_dir():
        for hca_dir in sorted(ib_root.iterdir(), key=lambda p: p.name):
            if not hca_dir.is_dir():
                continue
            ib_name = hca_dir.name
            fw = _safe_read(hca_dir / "fw_ver")
            board = _safe_read(hca_dir / "board_id")
            port_dir = hca_dir / "ports" / "1"
            link_layer = _safe_read(port_dir / "link_layer") or "InfiniBand"
            state_raw = _safe_read(port_dir / "state") or "unknown"
            state = state_raw.split(":", 1)[-1].strip() if ":" in state_raw else state_raw
            rate_raw = _safe_read(port_dir / "rate")
            rate_gbps: float | None = None
            if rate_raw:
                m = re.search(r"(\d+(?:\.\d+)?)", rate_raw)
                if m:
                    rate_gbps = float(m.group(1))
            dev_link = hca_dir / "device"
            pci_bdf = dev_link.resolve().name if dev_link.exists() else None
            net_dir = dev_link / "net"
            net_name = ib_name
            mtu: int | None = None
            if net_dir.is_dir():
                ndevs = sorted(p.name for p in net_dir.iterdir())
                if ndevs:
                    net_name = ndevs[0]
                    ib_by_netdev[net_name] = ib_name
                    mtu_raw = _safe_read(Path("/sys/class/net") / net_name / "mtu")
                    mtu = int(mtu_raw) if (mtu_raw and mtu_raw.isdigit()) else None

            nics.append(
                NicSpec(
                    name=net_name,
                    ib_dev=ib_name,
                    model=board,
                    link_layer=link_layer,
                    state=state,
                    active_rate_gbps=rate_gbps,
                    mtu=mtu,
                    numa_node=_pcie_numa_node(pci_bdf),
                    pcie_bus_id=pci_bdf,
                    gdr_supported=Path("/sys/kernel/mm/memory_peers").exists()
                    or Path("/sys/module/nvidia_peermem").exists()
                    or Path("/sys/module/amdgpu").exists(),
                    firmware_version=fw,
                )
            )

    net_root = Path("/sys/class/net")
    if net_root.is_dir():
        for ndir in sorted(net_root.iterdir(), key=lambda p: p.name):
            name = ndir.name
            if name == "lo" or name.startswith(("docker", "veth", "br-", "virbr", "cali")):
                continue
            if name in ib_by_netdev:
                continue
            state = _safe_read(ndir / "operstate") or "unknown"
            mtu_raw = _safe_read(ndir / "mtu")
            mtu = int(mtu_raw) if (mtu_raw and mtu_raw.isdigit()) else None
            speed_raw = _safe_read(ndir / "speed")
            rate_gbps = None
            if speed_raw and speed_raw.lstrip("-").isdigit():
                mbps = int(speed_raw)
                if mbps > 0:
                    rate_gbps = round(mbps / 1000.0, 2)
            dev_link = ndir / "device"
            pci_bdf = dev_link.resolve().name if dev_link.exists() else None
            nics.append(
                NicSpec(
                    name=name,
                    link_layer="Ethernet",
                    state=state,
                    active_rate_gbps=rate_gbps,
                    mtu=mtu,
                    numa_node=_pcie_numa_node(pci_bdf),
                    pcie_bus_id=pci_bdf,
                )
            )
    return nics


def _safe_read(path: Path) -> str | None:
    try:
        txt = path.read_text(encoding="utf-8", errors="replace").strip()
        return txt if txt else None
    except OSError:
        return None


def _evaluate_l0_anomalies(
    cpu: CpuSpec,
    gpus: Sequence[GpuSpec],
    nics: Sequence[NicSpec],
    fp: Any,
) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    is_wsl = "microsoft" in fp.kernel_version.lower() or "wsl" in fp.kernel_version.lower()

    if fp.cpu_governor and fp.cpu_governor.lower() not in ("performance", "schedutil"):
        anomalies.append(
            Anomaly(
                code="CPU_GOVERNOR_SUBOPTIMAL",
                severity="warning",
                target="cpu",
                detail=f"CPU scaling governor is '{fp.cpu_governor}' rather than 'performance'.",
                remediation="Set governor to 'performance' (cpupower frequency-set -g performance) to eliminate kernel launch and dispatch jitter.",
            )
        )

    if fp.numa_balancing == 1 and cpu.numa_nodes > 1:
        anomalies.append(
            Anomaly(
                code="KERNEL_NUMA_BALANCING_ENABLED",
                severity="warning",
                target="os.kernel",
                detail="Automatic kernel.numa_balancing=1 is active on a multi-NUMA host.",
                remediation="Disable periodic page-migration stalls during LLM training via 'sysctl -w kernel.numa_balancing=0'.",
            )
        )

    if fp.pcie_acs_enabled_bridges and len(gpus) >= 2:
        anomalies.append(
            Anomaly(
                code="PCIE_ACS_ENABLED",
                severity="warning",
                target="pcie.topology",
                detail=f"PCIe Access Control Services (SrcValid+) enabled on bridges: {', '.join(fp.pcie_acs_enabled_bridges[:6])}.",
                remediation="Disable PCIe ACS on GPU/NIC switches in BIOS or via setpci so P2P and GPUDirect RDMA bypass the CPU root complex.",
            )
        )

    for gpu in gpus:
        if gpu.ecc_volatile_uncorrected > 0 or gpu.ecc_aggregate_uncorrected > 0:
            anomalies.append(
                Anomaly(
                    code="GPU_ECC_UNCORRECTED",
                    severity="critical",
                    target=f"gpu:{gpu.index}",
                    detail=(
                        f"GPU {gpu.index} ({gpu.name}) reports uncorrected ECC errors "
                        f"(volatile={gpu.ecc_volatile_uncorrected}, aggregate={gpu.ecc_aggregate_uncorrected})."
                    ),
                    remediation="Reset/retire affected HBM pages and run hardware diagnostics before trusting numerical training runs.",
                )
            )
        if (
            not is_wsl
            and gpu.pcie_current_width is not None
            and gpu.pcie_max_width is not None
            and gpu.pcie_current_width < gpu.pcie_max_width
        ):
            anomalies.append(
                Anomaly(
                    code="PCIE_WIDTH_DEGRADED",
                    severity="warning",
                    target=f"gpu:{gpu.index}",
                    detail=(
                        f"GPU {gpu.index} negotiated PCIe x{gpu.pcie_current_width} "
                        f"below capable x{gpu.pcie_max_width}."
                    ),
                    remediation="Inspect riser/slot seating and PCIe bifurcation settings; degraded width throttles H2D/D2H and GDR throughput.",
                )
            )

    has_rdma = any(n.ib_dev is not None for n in nics)
    if (
        has_rdma
        and fp.memlock_ulimit_bytes is not None
        and 0 <= fp.memlock_ulimit_bytes < 64 * 1024 * 1024
    ):
        anomalies.append(
            Anomaly(
                code="LOW_MEMLOCK_ULIMIT",
                severity="warning",
                target="os.ulimit",
                detail=f"RLIMIT_MEMLOCK is limited to {fp.memlock_ulimit_bytes} bytes while RDMA HCAs are present.",
                remediation="Set 'memlock unlimited' in /etc/security/limits.conf so NCCL/RCCL and verbs can pin RDMA buffers.",
            )
        )

    return anomalies


def _discover_hardware(
    cfg: BenchmarkConfig,
    *,
    mock_gpus: int | None = None,
) -> tuple[L0ProbeResult, list[Anomaly]]:
    """Collect hardware and environment data before resolving the workload."""
    cfg.enforce_offline_env()
    cpu = discover_cpu()
    backend, gpus, driver_ver = discover_gpus(mock_gpus=mock_gpus)
    mounts = discover_mounts(cfg.stages.l1_micro.filesystem.mounts)
    nics = discover_nics()

    fingerprint = collect_environment_fingerprint(
        backend=backend,
        gpus=gpus,
        cpu_vendor=cpu.vendor,
        sockets=cpu.sockets,
        numa_nodes=cpu.numa_nodes,
        gpu_driver_version=driver_ver,
    )

    anomalies = _evaluate_l0_anomalies(cpu, gpus, nics, fingerprint)
    result = L0ProbeResult(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        backend=backend,
        cpu=cpu,
        gpus=gpus,
        mounts=mounts,
        nics=nics,
        fingerprint=fingerprint,
    )
    return result, anomalies


def probe_and_resolve(
    cfg: BenchmarkConfig, model_spec: ModelSpec, *, mock_gpus: int | None = None
) -> tuple[L0ProbeResult, BenchmarkConfig, list[Anomaly]]:
    """Resolve the workload once using the same L0 snapshot for preview and execution."""
    l0, anomalies = _discover_hardware(cfg, mock_gpus=mock_gpus)
    resolved, l0.autoscale_notes = cfg.autoscale_for_hardware(
        free_vram_bytes=min((gpu.vram_free_bytes for gpu in l0.gpus), default=None),
        free_ram_bytes=l0.cpu.free_ram_bytes,
        gpu_count=len(l0.gpus),
        model_spec=model_spec,
        supported_dtypes=get_supported_dtypes_for_hardware(l0.backend, l0.gpus, l0.cpu),
    )
    return l0, resolved, anomalies


def run_l0_probe(
    cfg: BenchmarkConfig, *, mock_gpus: int | None = None
) -> tuple[L0ProbeResult, list[Anomaly]]:
    """Preview the hardware and any workload adjustments without running benchmarks."""
    l0, _, anomalies = probe_and_resolve(cfg, load_model_spec(cfg.model_id), mock_gpus=mock_gpus)
    return l0, anomalies
