"""GPU empirical ceiling microbenchmarks: Tier-3 NVRTC/HIPRTC microprobes, Tier-2 Triton BabelStream/LLC, and Tier-1 multi-shape MAMF & TFLOPS/Watt."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from itertools import combinations
from typing import Any

import numpy as np
import torch

from bench.config import load_model_spec
from bench.config.schemas import DTYPE_EFFECTIVE_BYTES, BenchmarkConfig, StatisticalRigorConfig
from bench.core.models import (
    Anomaly,
    GemmSample,
    GemmSweep,
    GpuMicroDeviceResult,
    GpuMicroResult,
    L0ProbeResult,
)
from bench.core.timer import benchmark_callable
from bench.kernels.rtc_loader import run_tier3_gpu_probes
from bench.kernels.triton_ops import (
    run_triton_babelstream,
    run_triton_llc_bandwidth,
    run_triton_sm_clock_probe,
)
from bench.probe.telemetry import TelemetrySampler, nvml_handle

_GPU_SUITE_ERRS = (ImportError, AttributeError, RuntimeError, ValueError, TypeError, OSError)


class _GpuEnergyTracker:
    """Read GPU energy (mJ), power (W) and SM/GFX clock (MHz) via NVML / AMDSMI."""

    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self._nvml_handle: Any = None
        self._pynvml: Any = None
        self._nvml_err_cls: type[BaseException] = RuntimeError
        self._amdsmi: Any = None
        self._amdsmi_handle: Any = None
        self._amd_err_cls: type[BaseException] = RuntimeError

        if torch.version.hip is None:
            try:
                import pynvml

                self._nvml_err_cls = getattr(pynvml, "NVMLError", RuntimeError)
                pynvml.nvmlInit()
                self._pynvml = pynvml
                self._nvml_handle = nvml_handle(pynvml, device_index)
            except (*_GPU_SUITE_ERRS, self._nvml_err_cls):
                self._nvml_handle = None
        else:
            try:
                import amdsmi

                self._amd_err_cls = getattr(amdsmi, "AmdSmiException", RuntimeError)
                amdsmi.amdsmi_init()
                handles = amdsmi.amdsmi_get_processor_handles()
                if device_index < len(handles):
                    self._amdsmi = amdsmi
                    self._amdsmi_handle = handles[device_index]
            except (*_GPU_SUITE_ERRS, self._amd_err_cls):
                self._amdsmi_handle = None

    def read_energy_mj(self) -> int | None:
        if self._nvml_handle is not None:
            try:
                return int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle))
            except (*_GPU_SUITE_ERRS, self._nvml_err_cls):
                return None
        return None

    def read_power_watts(self) -> float | None:
        if self._nvml_handle is not None:
            try:
                mw = self._pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
                return float(mw) / 1000.0 if mw > 0 else None
            except (*_GPU_SUITE_ERRS, self._nvml_err_cls):
                return None
        if self._amdsmi_handle is not None:
            try:
                info = self._amdsmi.amdsmi_get_power_info(self._amdsmi_handle)
                for key in ("average_socket_power", "current_socket_power", "socket_power"):
                    # Unsupported fields can be "N/A" or unsigned integer sentinels.
                    val = info.get(key)
                    if isinstance(val, (int, float)) and 0 < val < 0xFFFF:
                        return float(val)
            except (*_GPU_SUITE_ERRS, self._amd_err_cls):
                return None
        return None

    def read_sm_clock_mhz(self) -> float | None:
        if self._nvml_handle is not None:
            try:
                clk = self._pynvml.nvmlDeviceGetClockInfo(
                    self._nvml_handle, self._pynvml.NVML_CLOCK_SM
                )
                return float(clk) if clk > 0 else None
            except (*_GPU_SUITE_ERRS, self._nvml_err_cls):
                return None
        if self._amdsmi_handle is not None:
            try:
                # get_clk_freq's "current" is a frequency-table index, not MHz.
                info = self._amdsmi.amdsmi_get_clock_info(
                    self._amdsmi_handle, self._amdsmi.AmdSmiClkType.GFX
                )
                clk = info.get("clk")
                return float(clk) if isinstance(clk, (int, float)) and 0 < clk < 0xFFFF else None
            except (*_GPU_SUITE_ERRS, self._amd_err_cls):
                return None
        return None


_WEIGHT_WIDTH = 8192
_M_VALUES = (2048, 4096, 8192, 12288, 16384)
_GRID = _M_VALUES[0]
_PLATEAU_TOLERANCE = 0.03


def _target_m(
    dtype: str, n: int, k: int, tflops: float, bandwidth_gbps: float, launch_us: float | None
) -> int | None:
    """Solve 2MNK / (b·NK + M·(b·K + out·N)) >= P/BW with fixed weights.

    The weight read is amortized across M rows; activation and output bytes are not.
    A nonpositive denominator means no M reaches the measured compute ridge.
    """
    if bandwidth_gbps <= 0:
        return None
    b = DTYPE_EFFECTIVE_BYTES[dtype]
    ridge = tflops * 1000 / bandwidth_gbps
    remaining = 2 * n * k - ridge * (b * k + max(2.0, b) * n)
    if remaining <= 0:
        return None
    m_ridge = ridge * b * n * k / remaining
    m_launch = tflops * 1e6 * (launch_us or 0.0) * 20 / (2 * n * k)
    return math.ceil(max(m_ridge, m_launch) / _GRID) * _GRID


def _measure_sweep(
    dtype: str,
    measure: Callable[[int, int, int], GemmSample | None],
    *,
    budget_bytes: int,
    bandwidth_gbps: float,
    launch_us: float | None,
    stats: StatisticalRigorConfig,
    controls: tuple[tuple[int, int, int], ...] = (),
) -> GemmSweep:
    # More tokens change M, not the weight matrix. Use the first point as
    # calibration so even a time-limited run measures the same projection.
    n = k = _WEIGHT_WIDTH
    sweep = GemmSweep(fixed_nk=(n, k), stop_reason="size_limit")
    max_ms = 2 * stats.min_measure_ms / stats.min_measure_iters
    for m in _M_VALUES:
        # Budget FP64-sized operands even for packed types to allow for conversion.
        if 8 * (m * k + n * k + m * n) > budget_bytes:
            sweep.stop_reason = "memory_limit"
            break
        if sweep.samples and 2 * m * n * k / (sweep.samples[-1].tflops * 1e9) > max_ms:
            sweep.stop_reason = "time_limit"
            break
        point = measure(m, n, k)
        if point is None or point.timing.p50_ms <= 0:
            sweep.stop_reason = "unavailable"
            break
        sweep.samples.append(point)
        best = max(sweep.samples, key=lambda p: p.tflops)
        sweep.target_m = _target_m(dtype, n, k, best.tflops, bandwidth_gbps, launch_us)
        if (
            len(sweep.samples) >= 3
            and sweep.target_m is not None
            and m >= sweep.target_m
            and best.timing.meets_requirements(stats)
            and all(
                p.tflops >= best.tflops * (1 - _PLATEAU_TOLERANCE)
                and p.timing.meets_requirements(stats)
                for p in sweep.samples[-3:]
            )
        ):
            sweep.stop_reason = "plateau"
            break
    # Controls can set the observed maximum but cannot establish a fixed-weight plateau.
    if sweep.samples and sweep.stop_reason != "unavailable":
        reference = max(p.tflops for p in sweep.samples)
        for m, n, k in controls:
            if 8 * (m * k + n * k + m * n) > budget_bytes:
                continue
            if 2 * m * n * k / (reference * 1e9) > max_ms:
                continue
            control = measure(m, n, k)
            if control is not None and control.timing.p50_ms > 0:
                sweep.samples.append(control)
    return sweep


def gpu_measurement_findings(gpu: GpuMicroResult, stats: StatisticalRigorConfig) -> list[Anomaly]:
    findings = []
    for dtype, sweep in gpu.mamf_sweeps.items():
        # Compare like shapes, without requiring vendor telemetry. A clock
        # snapshot is context for a drop, not a test of what caused it.
        reliable = [p for p in sweep.samples if p.timing.meets_requirements(stats)]
        for small, large in combinations(reliable, 2):
            if small.shape[0] >= large.shape[0] or large.tflops > 0.8 * small.tflops:
                continue
            if small.shape[1:] == large.shape[1:] == sweep.fixed_nk:
                series = f"M sweep (N={small.shape[1]}, K={small.shape[2]})"
            elif len(set(small.shape)) == len(set(large.shape)) == 1:
                series = "square GEMM"
            else:
                continue
            clocks = ""
            if small.sm_clock_mhz and large.sm_clock_mhz:
                clocks = (
                    f" SM clock readings {small.sm_clock_mhz:.0f} and {large.sm_clock_mhz:.0f} MHz."
                )
            findings.append(
                Anomaly(
                    code="GEMM_SHAPE_DROP",
                    severity="info",
                    target=f"l1.gpu.mamf_sweeps.{dtype}",
                    detail=f"{dtype} {series}: {small.shape[0]} to {large.shape[0]}, "
                    f"{small.tflops:.1f} to {large.tflops:.1f} TFLOP/s.{clocks}",
                    remediation="Repeat both shapes and compare kernel profiles and timing CV.",
                )
            )
            break
        if sweep.stop_reason == "plateau":
            continue
        findings.append(
            Anomaly(
                code="GEMM_PLATEAU_UNCONFIRMED",
                severity="info",
                target=f"l1.gpu.mamf_tflops.{dtype}",
                detail=f"{dtype}: {len(sweep.samples)} measurements, stopped at {sweep.stop_reason}. "
                "Any reported maximum is observed, not a confirmed plateau.",
                remediation="Inspect the shape sweep, measured duration and CV before comparing ceilings.",
            )
        )
    if gpu.hbm_triad_timing and not gpu.hbm_triad_timing.meets_requirements(stats):
        findings.append(
            Anomaly(
                code="HBM_TIMING_UNCONVERGED",
                severity="info",
                target="l1.gpu.hbm_triad_gbps",
                detail="Triad did not meet the requested sampling duration, count or CV.",
                remediation="Repeat on an idle GPU with a larger sampling budget.",
            )
        )
    return findings


def _build_matmul_runner(
    dtype_name: str,
    m: int,
    n: int,
    k: int,
    device: torch.device,
) -> Callable[[], Any] | None:
    """Construct a pre-allocated zero-quantization-overhead GEMM callable for `dtype_name`, or `None` if unsupported."""
    try:
        if dtype_name == "fp64":
            a = torch.randn(m, k, device=device, dtype=torch.float64)
            b = torch.randn(k, n, device=device, dtype=torch.float64)
            out = torch.empty(m, n, device=device, dtype=torch.float64)
            _ = torch.mm(a, b, out=out)
            return lambda: torch.mm(a, b, out=out)

        if dtype_name in ("fp32", "tf32"):
            allow_tf32 = dtype_name == "tf32"
            a = torch.randn(m, k, device=device, dtype=torch.float32)
            b = torch.randn(k, n, device=device, dtype=torch.float32)
            out = torch.empty(m, n, device=device, dtype=torch.float32)

            def _run_fp32_or_tf32() -> Any:
                prev = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = allow_tf32
                try:
                    return torch.mm(a, b, out=out)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev

            _run_fp32_or_tf32()
            return _run_fp32_or_tf32

        if dtype_name == "bf16":
            if not torch.cuda.is_bf16_supported():
                return None
            a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            b = torch.randn(n, k, device=device, dtype=torch.bfloat16).t()
            out = torch.empty(m, n, device=device, dtype=torch.bfloat16)
            _ = torch.mm(a, b, out=out)
            return lambda: torch.mm(a, b, out=out)

        if dtype_name == "fp16":
            a = torch.randn(m, k, device=device, dtype=torch.float16)
            b = torch.randn(n, k, device=device, dtype=torch.float16).t()
            out = torch.empty(m, n, device=device, dtype=torch.float16)
            _ = torch.mm(a, b, out=out)
            return lambda: torch.mm(a, b, out=out)

        if dtype_name in ("fp8_e4m3", "fp8_e5m2"):
            fp8_dt = torch.float8_e4m3fn if dtype_name == "fp8_e4m3" else torch.float8_e5m2
            # On ROCm MI300X (gfx942), fnuz variants may be required when standard OCP fp8 raises.
            a_bf = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            b_bf = torch.randn(n, k, device=device, dtype=torch.bfloat16)
            sa = torch.ones((1,), device=device, dtype=torch.float32)
            sb = torch.ones((1,), device=device, dtype=torch.float32)
            try:
                a_q = a_bf.to(fp8_dt)
                b_q_col = b_bf.to(fp8_dt).t()
                _ = torch._scaled_mm(a_q, b_q_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
                return lambda: torch._scaled_mm(
                    a_q, b_q_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16
                )
            except _GPU_SUITE_ERRS:
                fnuz_dt = (
                    getattr(torch, "float8_e4m3fnuz", None)
                    if dtype_name == "fp8_e4m3"
                    else getattr(torch, "float8_e5m2fnuz", None)
                )
                if fnuz_dt is None:
                    return None
                a_qf = a_bf.to(fnuz_dt)
                b_qf_col = b_bf.to(fnuz_dt).t()
                _ = torch._scaled_mm(
                    a_qf, b_qf_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16
                )
                return lambda: torch._scaled_mm(
                    a_qf, b_qf_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16
                )

        if dtype_name == "nvfp4":
            if torch.version.hip is not None:
                return None
            major, _ = torch.cuda.get_device_capability(device)
            if major < 10 or not hasattr(torch, "float4_e2m1fn_x2"):
                return None
            from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

            a_bf = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            b_bf = torch.randn(n, k, device=device, dtype=torch.bfloat16)
            qa = NVFP4Tensor.to_nvfp4(a_bf, is_swizzled_scales=True)
            qb = NVFP4Tensor.to_nvfp4(b_bf, is_swizzled_scales=True)
            a_fp4 = qa.qdata.view(torch.float4_e2m1fn_x2)
            b_fp4_col = qb.qdata.view(torch.float4_e2m1fn_x2).t()
            sa_blk = qa.scale.view(torch.float8_e4m3fn)
            sb_blk = qb.scale.view(torch.float8_e4m3fn)
            del a_bf, b_bf
            _ = torch._scaled_mm(a_fp4, b_fp4_col, sa_blk, sb_blk, out_dtype=torch.bfloat16)
            return lambda: torch._scaled_mm(
                a_fp4, b_fp4_col, sa_blk, sb_blk, out_dtype=torch.bfloat16
            )

        if dtype_name in ("mxfp8", "mxfp4"):
            from torchao.prototype.mx_formats.mx_tensor import MXTensor

            elem_dt = (
                torch.float8_e4m3fn
                if dtype_name == "mxfp8"
                else getattr(torch, "float4_e2m1fn_x2", None)
            )
            if elem_dt is None or not hasattr(torch, "float8_e8m0fnu"):
                return None
            a_bf = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            b_bf = torch.randn(n, k, device=device, dtype=torch.bfloat16)
            qa = MXTensor.to_mx(a_bf, elem_dt, is_swizzled_scales=True)
            qb = MXTensor.to_mx(b_bf, elem_dt, is_swizzled_scales=True)
            a_lp = qa.qdata.view(elem_dt)
            b_lp_col = qb.qdata.view(elem_dt).t()
            sa_e8 = qa.scale.view(torch.float8_e8m0fnu)
            sb_e8 = qb.scale.view(torch.float8_e8m0fnu)
            del a_bf, b_bf
            _ = torch._scaled_mm(a_lp, b_lp_col, sa_e8, sb_e8, out_dtype=torch.bfloat16)
            return lambda: torch._scaled_mm(a_lp, b_lp_col, sa_e8, sb_e8, out_dtype=torch.bfloat16)
    except (*_GPU_SUITE_ERRS, NotImplementedError, AssertionError):
        return None
    return None


def _snapshot_mean(before: float | None, after: float | None) -> float | None:
    if before is None:
        return after
    if after is None:
        return before
    return (before + after) / 2


def _sweep_device_mamf(
    *,
    device: torch.device,
    dtypes: tuple[str, ...],
    budget_bytes: int,
    bandwidth_gbps: float,
    launch_us: float | None,
    stats: StatisticalRigorConfig,
    energy: _GpuEnergyTracker,
    controls: tuple[tuple[int, int, int], ...],
    sampler: TelemetrySampler | None = None,
) -> tuple[dict[str, GemmSweep], dict[str, float], float | None]:
    """Measure hot throughput, with telemetry outside the GPU event pairs.

    Clock samples cover the benchmark including warmup. Sparse telemetry
    falls back to boundary snapshots, which never set a clock-based reference.
    Power uses the energy delta over that wall interval or boundary snapshots.
    """
    sweeps: dict[str, GemmSweep] = {}
    mamf_stats = stats.model_copy(update={"flush_llc_cache": False})

    def measure(m: int, n: int, k: int) -> GemmSample | None:
        fn = _build_matmul_runner(dt, m, n, k, device)
        if fn is None:
            return None
        p_pre = energy.read_power_watts()
        e0 = energy.read_energy_mj()
        clk_pre = energy.read_sm_clock_mhz()
        start = time.monotonic()
        timing = benchmark_callable(fn, stats=mamf_stats, device=device, batch_repeats=True)
        end = time.monotonic()
        clk_post = energy.read_sm_clock_mhz()
        elapsed = end - start
        e1 = energy.read_energy_mj()
        if e0 is not None and e1 is not None and e1 > e0 and elapsed > 0.05:
            watts: float | None = (e1 - e0) / (1000.0 * elapsed)
        else:
            watts = _snapshot_mean(p_pre, energy.read_power_watts())
        clocks = sampler.window_clocks(device.index or 0, start, end) if sampler else []
        return GemmSample(
            shape=(m, n, k),
            timing=timing,
            clock_samples=len(clocks),
            sm_clock_mhz=float(np.median(clocks))
            if len(clocks) >= 2
            else _snapshot_mean(clk_pre, clk_post),
            power_watts=watts,
        )

    with torch.cuda.device(device):
        for dt in dtypes:
            sweeps[dt] = _measure_sweep(
                dt,
                measure,
                budget_bytes=budget_bytes,
                bandwidth_gbps=bandwidth_gbps,
                launch_us=launch_us,
                stats=mamf_stats,
                controls=controls,
            )

    tflops_per_watt: dict[str, float] = {}
    power_samples: list[float] = []
    for dt, best in _best_points(sweeps).items():
        power = best.power_watts
        if power is not None and power > 5.0:
            power_samples.append(power)
            tflops_per_watt[dt] = round(best.tflops / power, 4)
    mean_watts = (
        round(float(np.mean(power_samples)), 1) if power_samples else energy.read_power_watts()
    )
    return sweeps, tflops_per_watt, mean_watts


def _best_points(sweeps: dict[str, GemmSweep]) -> dict[str, GemmSample]:
    return {dt: max(s.samples, key=lambda p: p.tflops) for dt, s in sweeps.items() if s.samples}


def _measure_gpu_launch_latencies_us(device: torch.device) -> tuple[float | None, float | None]:
    """Measure GPU empty/1-element kernel launch overhead (eager vs CUDAGraph) in microseconds."""
    try:
        with torch.cuda.device(device):
            x = torch.ones(1, dtype=torch.float32, device=device)
            y = torch.ones(1, dtype=torch.float32, device=device)
            out = torch.empty(1, dtype=torch.float32, device=device)
            for _ in range(50):
                torch.add(x, y, out=out)
            torch.cuda.synchronize(device)

            iters = 1000
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                torch.add(x, y, out=out)
            torch.cuda.synchronize(device)
            eager_us = ((time.perf_counter_ns() - t0) / 1000.0) / iters

            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for _ in range(5):
                    torch.add(x, y, out=out)
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                torch.add(x, y, out=out)
            torch.cuda.synchronize(device)

            t0 = time.perf_counter_ns()
            for _ in range(iters):
                g.replay()
            torch.cuda.synchronize(device)
            graph_us = ((time.perf_counter_ns() - t0) / 1000.0) / iters
            return round(eager_us, 3), round(graph_us, 3)
    except _GPU_SUITE_ERRS:
        return None, None


def run_gpu_microbench(
    cfg: BenchmarkConfig, l0: L0ProbeResult, sampler: TelemetrySampler | None = None
) -> GpuMicroResult | None:
    """Execute Tier-1 (MAMF), Tier-2 (Triton BabelStream/LLC), and Tier-3 (NVRTC/HIPRTC) GPU microbenchmarks."""
    if not l0.gpus or not torch.cuda.is_available():
        return None

    n_visible = min(len(l0.gpus), torch.cuda.device_count())
    if n_visible <= 0:
        return None

    # Ensure primary baseline dtypes (bf16, fp32/tf32) are probed alongside configured low-precision dtypes.
    baseline = ("bf16", "tf32", "fp32") if l0.backend == "cuda" else ("bf16", "fp32")
    dtypes_tuple = tuple(dict.fromkeys((*cfg.workload.dtypes, *baseline)))

    dev0 = torch.device("cuda:0")
    llc0 = l0.gpus[0].l2_or_llc_bytes
    energy0 = _GpuEnergyTracker(0)

    # 1. Tier-3 NVRTC / HIPRTC microarchitectural probes on primary GPU 0
    t3 = run_tier3_gpu_probes(0)
    active_sm0 = t3.active_sm_cu_verified
    load_clk0 = t3.load_clock_mhz

    # Fallback to Tier-2 Triton inline PTX probe or NVML/AMDSMI telemetry if Tier-3 was skipped
    if active_sm0 is None or load_clk0 is None:
        triton_sm, triton_clk = run_triton_sm_clock_probe(dev0)
        if active_sm0 is None:
            active_sm0 = triton_sm
        if load_clk0 is None:
            load_clk0 = triton_clk

    # 2. Tier-2 Triton BabelStream HBM & on-package L2/MALL bandwidth on GPU 0
    babel0 = run_triton_babelstream(
        device=dev0,
        stats=cfg.workload.stats,
        detected_llc_bytes=llc0,
    )
    llc_bw0 = run_triton_llc_bandwidth(
        device=dev0,
        stats=cfg.workload.stats,
        detected_llc_bytes=llc0,
    )

    # 3. Tier-1 Multi-shape MAMF & TFLOPS/Watt sweep on GPU 0
    free0, _ = torch.cuda.mem_get_info(dev0)
    eager_us, graph_us = _measure_gpu_launch_latencies_us(dev0)
    projections = load_model_spec(cfg.model_id).training_gemms
    controls = tuple(
        dict.fromkeys(
            [
                (4096, 4096, 4096),
                (12288, 12288, 12288),
                *(
                    (4096, n, k)
                    for name, (k, n) in projections.items()
                    if name != "lm_head"
                    and (n, k) != (_WEIGHT_WIDTH, _WEIGHT_WIDTH)
                    and n % 128 == k % 128 == 0
                ),
            ]
        )
    )
    sweeps, tf_per_w0, mean_w0 = _sweep_device_mamf(
        device=dev0,
        dtypes=dtypes_tuple,
        budget_bytes=int(free0 * cfg.workload.vram_budget_fraction),
        bandwidth_gbps=babel0.triad_gbps,
        launch_us=eager_us,
        stats=cfg.workload.stats,
        energy=energy0,
        sampler=sampler,
        controls=controls,
    )
    best0 = _best_points(sweeps)
    mamf0 = {dt: round(p.tflops, 2) for dt, p in best0.items()}
    if load_clk0 is None:
        load_clk0 = energy0.read_sm_clock_mhz()

    per_gpu_results: list[GpuMicroDeviceResult] = [
        GpuMicroDeviceResult(
            device_index=0,
            active_sm_cu_verified=active_sm0,
            load_clock_mhz=load_clk0,
            hbm_triad_gbps=round(babel0.triad_gbps, 2),
            mamf_tflops=mamf0,
            mean_power_watts=mean_w0,
        )
    ]

    # 4. Multi-GPU uniformity census across remaining GPUs (1 .. N-1)
    peer_dtypes = tuple(dt for dt in ("bf16", "fp8_e4m3", "fp32") if dt in mamf0)[:2] or ("fp32",)
    for idx in range(1, n_visible):
        devi = torch.device(f"cuda:{idx}")
        llci = l0.gpus[idx].l2_or_llc_bytes
        energyi = _GpuEnergyTracker(idx)
        sm_i, clk_i = run_triton_sm_clock_probe(devi)
        babel_i = run_triton_babelstream(
            device=devi,
            stats=cfg.workload.stats,
            detected_llc_bytes=llci,
        )
        free_i, _ = torch.cuda.mem_get_info(devi)
        peer_sweeps, _, mean_w_i = _sweep_device_mamf(
            device=devi,
            dtypes=peer_dtypes,
            budget_bytes=int(free_i * cfg.workload.vram_budget_fraction),
            bandwidth_gbps=babel_i.triad_gbps,
            launch_us=None,
            stats=cfg.workload.stats,
            energy=energyi,
            sampler=sampler,
            controls=controls,
        )
        mamf_i = {dt: round(p.tflops, 2) for dt, p in _best_points(peer_sweeps).items()}
        if clk_i is None:
            clk_i = energyi.read_sm_clock_mhz()
        per_gpu_results.append(
            GpuMicroDeviceResult(
                device_index=idx,
                active_sm_cu_verified=sm_i,
                load_clock_mhz=clk_i,
                hbm_triad_gbps=round(babel_i.triad_gbps, 2),
                mamf_tflops=mamf_i,
                mean_power_watts=mean_w_i,
            )
        )

    spread_pct: float | None = None
    if len(per_gpu_results) >= 2:
        triads = [r.hbm_triad_gbps for r in per_gpu_results if r.hbm_triad_gbps > 0]
        if len(triads) >= 2:
            med = float(np.median(triads))
            if med > 0:
                spread_pct = round(((max(triads) - min(triads)) / med) * 100.0, 2)

    torch.cuda.empty_cache()

    return GpuMicroResult(
        active_sm_cu_verified=active_sm0,
        load_clock_mhz=round(load_clk0, 1) if load_clk0 is not None else None,
        ipc_or_issue_rate=t3.ipc_or_issue_rate,
        pipeline_latency_cycles=t3.pipeline_latency_cycles,
        cache_latency_ladder_ns=t3.cache_latency_ladder_ns,
        hbm_copy_gbps=round(babel0.copy_gbps, 2),
        hbm_scale_gbps=round(babel0.scale_gbps, 2),
        hbm_add_gbps=round(babel0.add_gbps, 2),
        hbm_triad_gbps=round(babel0.triad_gbps, 2),
        llc_bandwidth_gbps=round(llc_bw0, 2) if llc_bw0 is not None else None,
        mamf_tflops=mamf0,
        mamf_tflops_per_watt=tf_per_w0,
        mamf_best_shapes={dt: "x".join(map(str, p.shape)) for dt, p in best0.items()},
        mamf_sweeps=sweeps,
        hbm_triad_timing=babel0.triad_timing,
        hbm_array_bytes=babel0.array_bytes,
        eager_launch_latency_us=eager_us,
        graph_launch_latency_us=graph_us,
        tier3_status=t3.tier3_status,
        per_gpu=per_gpu_results,
        per_gpu_spread_pct=spread_pct,
    )
