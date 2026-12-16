"""Extensible ISA operations-per-clock tables for hardware-agnostic L0 ceiling derivation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bench.core.models import BackendName, CpuSpec, GpuSpec


@dataclass(frozen=True)
class KnownGpuCeiling:
    """Known flagship dense per-GPU baseline ceilings (never 2:4 sparse)."""

    canonical_sms_or_cus: int
    mem_bw_gbps: float
    dense_tflops: dict[str, float]


# Exact dense per-GPU specs for common datacenter & workstation GPUs.
# Scaled linearly if MIG / compute-partition mode exposes a slice of SMs/CUs.
_KNOWN_GPU_SUBSTRINGS: tuple[tuple[str, KnownGpuCeiling], ...] = (
    (
        "gb300",
        KnownGpuCeiling(
            canonical_sms_or_cus=160,
            mem_bw_gbps=8000.0,
            dense_tflops={
                "fp64": 1.35,
                "fp32": 80.0,
                "tf32": 1250.0,
                "bf16": 2500.0,
                "fp16": 2500.0,
                "fp8_e4m3": 5000.0,
                "fp8_e5m2": 5000.0,
                "nvfp4": 15000.0,
            },
        ),
    ),
    (
        "b300",
        KnownGpuCeiling(
            canonical_sms_or_cus=148,
            mem_bw_gbps=8000.0,
            dense_tflops={
                "fp64": 1.25,
                "fp32": 75.0,
                "tf32": 1125.0,
                "bf16": 2250.0,
                "fp16": 2250.0,
                "fp8_e4m3": 4500.0,
                "fp8_e5m2": 4500.0,
                "nvfp4": 13500.0,
            },
        ),
    ),
    (
        "b200",
        KnownGpuCeiling(
            canonical_sms_or_cus=148,
            mem_bw_gbps=8000.0,
            dense_tflops={
                "fp64": 37.0,
                "fp32": 75.0,
                "tf32": 1125.0,
                "bf16": 2250.0,
                "fp16": 2250.0,
                "fp8_e4m3": 4500.0,
                "fp8_e5m2": 4500.0,
                "nvfp4": 9000.0,
            },
        ),
    ),
    (
        "h200",
        KnownGpuCeiling(
            canonical_sms_or_cus=132,
            mem_bw_gbps=4800.0,
            dense_tflops={
                "fp64": 67.0,
                "fp32": 67.0,
                "tf32": 494.5,
                "bf16": 989.5,
                "fp16": 989.5,
                "fp8_e4m3": 1979.0,
                "fp8_e5m2": 1979.0,
            },
        ),
    ),
    (
        "h100",
        KnownGpuCeiling(
            canonical_sms_or_cus=132,
            mem_bw_gbps=3350.0,
            dense_tflops={
                "fp64": 67.0,
                "fp32": 67.0,
                "tf32": 494.5,
                "bf16": 989.5,
                "fp16": 989.5,
                "fp8_e4m3": 1979.0,
                "fp8_e5m2": 1979.0,
            },
        ),
    ),
    (
        "a100",
        KnownGpuCeiling(
            canonical_sms_or_cus=108,
            mem_bw_gbps=2039.0,
            dense_tflops={
                "fp64": 19.5,
                "fp32": 19.5,
                "tf32": 156.0,
                "bf16": 312.0,
                "fp16": 312.0,
            },
        ),
    ),
    (
        "rtx 5090",
        KnownGpuCeiling(
            canonical_sms_or_cus=170,
            mem_bw_gbps=1792.0,
            dense_tflops={
                "fp64": 1.64,
                "fp32": 104.8,
                "tf32": 209.5,
                "bf16": 419.0,
                "fp16": 419.0,
                "fp8_e4m3": 838.0,
                "fp8_e5m2": 838.0,
                "nvfp4": 1676.0,
            },
        ),
    ),
    (
        "rtx 5080",
        KnownGpuCeiling(
            canonical_sms_or_cus=84,
            mem_bw_gbps=960.0,
            dense_tflops={
                "fp64": 0.88,
                "fp32": 56.3,
                "tf32": 112.6,
                "bf16": 225.1,
                "fp16": 225.1,
                "fp8_e4m3": 450.2,
                "fp8_e5m2": 450.2,
                "nvfp4": 900.4,
            },
        ),
    ),
    (
        "rtx 4090",
        KnownGpuCeiling(
            canonical_sms_or_cus=128,
            mem_bw_gbps=1008.0,
            dense_tflops={
                "fp64": 1.29,
                "fp32": 82.6,
                "tf32": 82.6,
                "bf16": 165.2,
                "fp16": 165.2,
                "fp8_e4m3": 330.3,
                "fp8_e5m2": 330.3,
            },
        ),
    ),
    (
        "mi355x",
        KnownGpuCeiling(
            canonical_sms_or_cus=256,
            mem_bw_gbps=8000.0,
            dense_tflops={
                "fp64": 78.6,
                "fp32": 157.3,
                "bf16": 2516.6,
                "fp16": 2516.6,
                "fp8_e4m3": 5033.2,
                "fp8_e5m2": 5033.2,
                "mxfp8": 5033.2,
                "mxfp4": 10066.3,
            },
        ),
    ),
    (
        "mi350x",
        KnownGpuCeiling(
            canonical_sms_or_cus=256,
            mem_bw_gbps=8000.0,
            dense_tflops={
                "fp64": 72.1,
                "fp32": 144.2,
                "bf16": 2307.0,
                "fp16": 2307.0,
                "fp8_e4m3": 4614.0,
                "fp8_e5m2": 4614.0,
                "mxfp8": 4614.0,
                "mxfp4": 9228.0,
            },
        ),
    ),
    (
        "mi325x",
        KnownGpuCeiling(
            canonical_sms_or_cus=304,
            mem_bw_gbps=6000.0,
            dense_tflops={
                "fp64": 163.4,
                "fp32": 163.4,
                "bf16": 1307.4,
                "fp16": 1307.4,
                "fp8_e4m3": 2614.9,
                "fp8_e5m2": 2614.9,
            },
        ),
    ),
    (
        "mi300x",
        KnownGpuCeiling(
            canonical_sms_or_cus=304,
            mem_bw_gbps=5300.0,
            dense_tflops={
                "fp64": 163.4,
                "fp32": 163.4,
                "bf16": 1307.4,
                "fp16": 1307.4,
                "fp8_e4m3": 2614.9,
                "fp8_e5m2": 2614.9,
            },
        ),
    ),
)

# Dense FLOPs per clock per SM/CU (2 FLOPs per FMA) for generic architecture fallback.
_ARCH_DENSE_FLOPS_PER_CLK_PER_UNIT: dict[str, dict[str, float]] = {
    "sm_80": {"fp64": 128.0, "fp32": 128.0, "tf32": 1024.0, "bf16": 2048.0, "fp16": 2048.0},
    "sm_86": {"fp64": 4.0, "fp32": 256.0, "tf32": 512.0, "bf16": 1024.0, "fp16": 1024.0},
    "sm_89": {
        "fp64": 4.0,
        "fp32": 256.0,
        "tf32": 512.0,
        "bf16": 1024.0,
        "fp16": 1024.0,
        "fp8_e4m3": 2048.0,
        "fp8_e5m2": 2048.0,
    },
    "sm_90": {
        "fp64": 256.0,
        "fp32": 256.0,
        "tf32": 2048.0,
        "bf16": 4096.0,
        "fp16": 4096.0,
        "fp8_e4m3": 8192.0,
        "fp8_e5m2": 8192.0,
    },
    "sm_100": {
        "fp64": 128.0,
        "fp32": 256.0,
        "tf32": 4096.0,
        "bf16": 8192.0,
        "fp16": 8192.0,
        "fp8_e4m3": 16384.0,
        "fp8_e5m2": 16384.0,
        "nvfp4": 32768.0,
    },
    "sm_103": {
        "fp64": 4.0,
        "fp32": 256.0,
        "tf32": 4096.0,
        "bf16": 8192.0,
        "fp16": 8192.0,
        "fp8_e4m3": 16384.0,
        "fp8_e5m2": 16384.0,
        "nvfp4": 49152.0,
    },
    "sm_120": {
        "fp64": 4.0,
        "fp32": 256.0,
        "tf32": 512.0,
        "bf16": 1024.0,
        "fp16": 1024.0,
        "fp8_e4m3": 2048.0,
        "fp8_e5m2": 2048.0,
        "nvfp4": 4096.0,
    },
    "gfx90a": {"fp64": 256.0, "fp32": 256.0, "bf16": 1024.0, "fp16": 1024.0},
    "gfx942": {
        "fp64": 256.0,
        "fp32": 256.0,
        "bf16": 2048.0,
        "fp16": 2048.0,
        "fp8_e4m3": 4096.0,
        "fp8_e5m2": 4096.0,
    },
    "gfx950": {
        "fp64": 128.0,
        "fp32": 256.0,
        "bf16": 4096.0,
        "fp16": 4096.0,
        "fp8_e4m3": 8192.0,
        "fp8_e5m2": 8192.0,
        "mxfp8": 8192.0,
        "mxfp4": 16384.0,
    },
}


def derive_gpu_theoretical_specs(
    *,
    vendor: str,
    name: str,
    arch_code: str,
    sm_or_cu_count: int,
    max_sm_clock_mhz: int | None,
    mem_bus_width_bits: int | None,
    max_mem_clock_mhz: int | None,
) -> tuple[float | None, dict[str, float]]:
    """Derive dense theoretical peak memory bandwidth (GB/s) and TFLOPS for any GPU."""
    lowered_name = name.lower()
    for token, ref in _KNOWN_GPU_SUBSTRINGS:
        if token in lowered_name:
            scale = (
                sm_or_cu_count / ref.canonical_sms_or_cus
                if (sm_or_cu_count > 0 and ref.canonical_sms_or_cus > 0)
                else 1.0
            )
            scaled_tflops = {k: round(v * scale, 2) for k, v in ref.dense_tflops.items()}
            mem_bw = round(ref.mem_bw_gbps * min(scale, 1.0), 1)
            return mem_bw, scaled_tflops

    mem_bw_gbps = _compute_pin_bw_gbps(mem_bus_width_bits, max_mem_clock_mhz)
    tflops = dense_tflops_at_clock(vendor, arch_code, sm_or_cu_count, max_sm_clock_mhz)
    return (round(mem_bw_gbps, 1) if mem_bw_gbps is not None else None), tflops


def dense_tflops_at_clock(
    vendor: str, arch_code: str, sm_or_cu_count: int, clock_mhz: float | None
) -> dict[str, float]:
    """Architecture throughput estimate independent of the SKU datasheet rating."""
    if not clock_mhz or clock_mhz <= 0 or sm_or_cu_count <= 0:
        return {}
    ops = _ARCH_DENSE_FLOPS_PER_CLK_PER_UNIT.get(_normalize_arch_key(arch_code, vendor), {})
    return {
        dtype: round(sm_or_cu_count * flops * clock_mhz / 1e6, 2) for dtype, flops in ops.items()
    }


def _compute_pin_bw_gbps(
    mem_bus_width_bits: int | None,
    max_mem_clock_mhz: int | None,
) -> float | None:
    if not mem_bus_width_bits or not max_mem_clock_mhz:
        return None
    if mem_bus_width_bits <= 0 or max_mem_clock_mhz <= 0:
        return None
    # NVML / AMDSMI report memory clock at half effective DDR/GDDR/HBM data rate.
    return (mem_bus_width_bits / 8.0) * (2.0 * max_mem_clock_mhz) / 1000.0


def _normalize_arch_key(arch_code: str, vendor: str) -> str:
    code = arch_code.lower()
    if vendor == "nvidia":
        code = code.removesuffix("a")
    if code in _ARCH_DENSE_FLOPS_PER_CLK_PER_UNIT:
        return code
    if code.startswith("sm_10"):
        return "sm_100"
    if code.startswith("sm_12"):
        return "sm_120"
    if code.startswith("sm_9"):
        return "sm_90"
    if code.startswith("sm_8"):
        return "sm_86"
    if code.startswith("gfx95"):
        return "gfx950"
    if code.startswith("gfx94"):
        return "gfx942"
    return code


def derive_cpu_theoretical_specs(
    *,
    vendor: str,
    brand: str,
    arch: str,
    sockets: int,
    physical_cores: int,
    max_boost_clock_mhz: float | None,
    base_clock_mhz: float | None,
    isa_flags: Sequence[str],
) -> tuple[float | None, dict[str, float]]:
    """Derive theoretical CPU memory bandwidth (when known) and dense SIMD TFLOPS."""
    flags = {f.lower() for f in isa_flags}
    lowered_brand = brand.lower()
    clk_mhz = max_boost_clock_mhz or base_clock_mhz
    tflops: dict[str, float] = {}

    if physical_cores > 0 and clk_mhz and clk_mhz > 0:
        clk_ghz = clk_mhz / 1000.0
        # Determine FP64/FP32/BF16 FLOPs per clock per physical core
        if "avx512f" in flags:
            # Zen 4 implements 256b double-pumped AVX-512 (1x 512b FMA/clk);
            # Zen 5 (Turin / Granite Ridge) and Intel Xeon Scalable implement dual 512b FMA/clk.
            is_zen4 = (
                "amd" in vendor.lower()
                and any(tok in lowered_brand for tok in ("epyc 9", "ryzen 7", "ryzen 9 79"))
                and not any(
                    tok in lowered_brand
                    for tok in ("9575", "9755", "9655", "9950", "9900", "zen 5")
                )
                and "avx512_vp2intersect" not in flags
            )
            pipes_512 = 1.0 if is_zen4 else 2.0
            fp64_ops = 16.0 * pipes_512
            fp32_ops = 32.0 * pipes_512
            bf16_ops = (64.0 * pipes_512) if "avx512_bf16" in flags else fp32_ops
        elif "avx2" in flags and "fma" in flags:
            fp64_ops = 16.0
            fp32_ops = 32.0
            bf16_ops = 32.0
        elif arch.lower() in ("aarch64", "arm64"):
            # Neoverse V2 (Grace) / modern ARM64: 4x 128-bit SIMD pipes
            fp64_ops = 8.0
            fp32_ops = 16.0
            bf16_ops = 32.0 if ("bf16" in flags or "svebf16" in flags) else 16.0
        else:
            fp64_ops = 4.0
            fp32_ops = 8.0
            bf16_ops = 8.0

        tflops = {
            "fp64": round(physical_cores * fp64_ops * clk_ghz / 1000.0, 2),
            "fp32": round(physical_cores * fp32_ops * clk_ghz / 1000.0, 2),
            "bf16": round(physical_cores * bf16_ops * clk_ghz / 1000.0, 2),
        }

    mem_bw_gbps: float | None = None
    sock = max(sockets, 1)
    if "epyc 9" in lowered_brand:
        # EPYC 9005 Turin (e.g. 9575F, 9755, 9655): 12-ch DDR5-6400 = 614.4 GB/s/socket
        # EPYC 9004 Genoa (e.g. 9654, 9554): 12-ch DDR5-4800 = 460.8 GB/s/socket
        if any(
            lowered_brand.find(f"9{d}") != -1
            and lowered_brand[lowered_brand.find(f"9{d}") + 3 : lowered_brand.find(f"9{d}") + 4]
            == "5"
            for d in "0123456789"
        ):
            mem_bw_gbps = round(614.4 * sock, 1)
        else:
            mem_bw_gbps = round(460.8 * sock, 1)
    elif "ryzen 9 99" in lowered_brand:
        # Dual-channel DDR5-5600 JEDEC baseline (89.6 GB/s)
        mem_bw_gbps = 89.6
    elif "grace" in lowered_brand:
        mem_bw_gbps = round(512.0 * sock, 1)

    return mem_bw_gbps, tflops


def get_supported_dtypes_for_gpu(arch_code: str, vendor: str) -> set[str]:
    """Return hardware-native compute dtypes for a given GPU architecture code."""
    key = _normalize_arch_key(arch_code, vendor)
    base = {"fp64", "fp32"}
    if vendor == "nvidia":
        base.add("tf32")
    ops = _ARCH_DENSE_FLOPS_PER_CLK_PER_UNIT.get(key, {})
    # Blackwell also supports MX formats without a separate peak in the table.
    if "nvfp4" in ops:
        base.update({"mxfp8", "mxfp4"})
    return base | set(ops)


def get_supported_dtypes_for_hardware(
    backend: BackendName,
    gpus: Sequence[GpuSpec],
    cpu: CpuSpec,
) -> set[str]:
    """Return the intersection of hardware-supported dtypes across active compute devices."""
    if backend in ("cuda", "rocm") and gpus:
        common = get_supported_dtypes_for_gpu(gpus[0].arch_code, gpus[0].vendor)
        for gpu in gpus[1:]:
            common &= get_supported_dtypes_for_gpu(gpu.arch_code, gpu.vendor)
        return common or {"fp32", "bf16"}
    cpu_set = {"fp64", "fp32", "bf16"}
    return cpu_set | set(cpu.derived_dense_tflops_spec.keys())
