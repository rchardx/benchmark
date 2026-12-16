"""Sustained coupled Tensor + HBM power-virus burn: clock droop, thermal ceiling, ECC delta, and bitwise SDC sentinel."""

from __future__ import annotations

import contextlib
import time
from typing import Any

import numpy as np
import torch

from bench.config.schemas import BenchmarkConfig
from bench.core.models import Anomaly, L0ProbeResult, StabilityResult
from bench.kernels.triton_ops import run_triton_power_virus_step, run_triton_sm_clock_probe
from bench.probe.telemetry import nvml_handle

_STAB_ERRS = (ImportError, AttributeError, RuntimeError, ValueError, TypeError, OSError)


class _DeviceStabilitySensor:
    """Lightweight NVML / AMDSMI telemetry reader for clock, power, temperature, and ECC counters."""

    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self._pynvml: Any = None
        self._nvml_h: Any = None
        self._nvml_err: type[BaseException] = RuntimeError
        self._amdsmi: Any = None
        self._amd_h: Any = None
        self._amd_err: type[BaseException] = RuntimeError

        if torch.version.hip is None:
            try:
                import pynvml

                self._nvml_err = getattr(pynvml, "NVMLError", RuntimeError)
                pynvml.nvmlInit()
                self._pynvml = pynvml
                self._nvml_h = nvml_handle(pynvml, device_index)
            except (*_STAB_ERRS, self._nvml_err):
                self._nvml_h = None
        else:
            try:
                import amdsmi

                self._amd_err = getattr(amdsmi, "AmdSmiException", RuntimeError)
                amdsmi.amdsmi_init()
                handles = amdsmi.amdsmi_get_processor_handles()
                if device_index < len(handles):
                    self._amdsmi = amdsmi
                    self._amd_h = handles[device_index]
            except (*_STAB_ERRS, self._amd_err):
                self._amd_h = None

    def sample(self) -> tuple[float | None, float | None, float | None, float | None]:
        """Return `(sm_clock_mhz, power_watts, gpu_temp_c, mem_temp_c)`."""
        clk: float | None = None
        pwr: float | None = None
        temp: float | None = None
        mtemp: float | None = None

        if self._nvml_h is not None:
            p = self._pynvml
            errs = (*_STAB_ERRS, self._nvml_err)
            with contextlib.suppress(*errs):
                c = p.nvmlDeviceGetClockInfo(self._nvml_h, p.NVML_CLOCK_SM)
                clk = float(c) if c > 0 else None
            with contextlib.suppress(*errs):
                mw = p.nvmlDeviceGetPowerUsage(self._nvml_h)
                pwr = float(mw) / 1000.0 if mw > 0 else None
            with contextlib.suppress(*errs):
                t = p.nvmlDeviceGetTemperature(self._nvml_h, p.NVML_TEMPERATURE_GPU)
                temp = float(t)
        elif self._amd_h is not None:
            a = self._amdsmi
            aerrs = (*_STAB_ERRS, self._amd_err)
            with contextlib.suppress(*aerrs):
                # get_clk_freq's "current" is a frequency-table index, not MHz.
                cinfo = a.amdsmi_get_clock_info(self._amd_h, a.AmdSmiClkType.GFX)
                c = cinfo.get("clk")
                if isinstance(c, (int, float)) and 0 < c < 0xFFFF:
                    clk = float(c)
            with contextlib.suppress(*aerrs):
                pinfo = a.amdsmi_get_power_info(self._amd_h)
                if isinstance(pinfo, dict):
                    for k in ("average_socket_power", "current_socket_power", "socket_power"):
                        if pinfo.get(k):
                            pwr = float(pinfo[k])
                            break
            with contextlib.suppress(*aerrs):
                t = a.amdsmi_get_temp_metric(
                    self._amd_h,
                    a.AmdSmiTemperatureType.JUNCTION,
                    a.AmdSmiTemperatureMetric.CURRENT,
                )
                temp = float(t)
            with contextlib.suppress(*aerrs):
                mt = a.amdsmi_get_temp_metric(
                    self._amd_h,
                    a.AmdSmiTemperatureType.HBM_0,
                    a.AmdSmiTemperatureMetric.CURRENT,
                )
                mtemp = float(mt)

        return clk, pwr, temp, mtemp

    def read_ecc_counts(self) -> tuple[int, int]:
        """Return `(volatile_corrected, volatile_uncorrected)` ECC totals."""
        if self._nvml_h is not None:
            p = self._pynvml
            errs = (*_STAB_ERRS, self._nvml_err)
            corr = 0
            uncorr = 0
            with contextlib.suppress(*errs):
                corr = int(
                    p.nvmlDeviceGetTotalEccErrors(
                        self._nvml_h,
                        p.NVML_MEMORY_ERROR_TYPE_CORRECTED,
                        p.NVML_VOLATILE_ECC,
                    )
                )
            with contextlib.suppress(*errs):
                uncorr = int(
                    p.nvmlDeviceGetTotalEccErrors(
                        self._nvml_h,
                        p.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                        p.NVML_VOLATILE_ECC,
                    )
                )
            return corr, uncorr
        return 0, 0


def run_stability_microbench(
    cfg: BenchmarkConfig,
    l0: L0ProbeResult,
) -> tuple[StabilityResult | None, list[Anomaly]]:
    """Run sustained coupled Tensor + HBM burn to detect clock droop, thermal throttling, ECC deltas, and SDC."""
    stab_cfg = cfg.stages.l1_micro.stability
    if not stab_cfg.enabled or not l0.gpus or not torch.cuda.is_available():
        return None, []

    n_gpus = min(len(l0.gpus), torch.cuda.device_count())
    if n_gpus <= 0:
        return None, []

    duration_s = float(stab_cfg.burn_duration_seconds)
    sensors = [_DeviceStabilitySensor(i) for i in range(n_gpus)]
    ecc_start = [s.read_ecc_counts() for s in sensors]

    # Pre-allocate coupled Tensor Core GEMM + Triton HBM streaming buffers per GPU.
    gemm_a: list[torch.Tensor] = []
    gemm_b: list[torch.Tensor] = []
    gemm_out: list[torch.Tensor] = []
    gemm_ref: list[torch.Tensor] = []
    pv_a: list[torch.Tensor] = []
    pv_b: list[torch.Tensor] = []
    pv_in: list[torch.Tensor] = []
    pv_out: list[torch.Tensor] = []
    pv_ref: list[torch.Tensor] = []

    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for i in range(n_gpus):
        dev = torch.device(f"cuda:{i}")
        free_b, _ = torch.cuda.mem_get_info(dev)
        dim = 4096 if free_b >= 6 * (1024**3) else 2048
        n_stream = min(16 * 1024 * 1024, max(1024 * 1024, int((free_b * 0.04) // 4)))
        n_stream = (n_stream // 4096) * 4096

        g = torch.Generator(device=dev)
        g.manual_seed(cfg.workload.seed + i)
        a = torch.randn((dim, dim), generator=g, device=dev, dtype=dt) * 0.05
        b = torch.randn((dim, dim), generator=g, device=dev, dtype=dt) * 0.05
        out = torch.mm(a, b)
        ref = out.clone()

        pa = torch.randn((64, 64), generator=g, device=dev, dtype=dt) * 0.1
        pb = torch.randn((64, 64), generator=g, device=dev, dtype=dt) * 0.1
        sin = torch.randn((n_stream,), generator=g, device=dev, dtype=torch.float32)
        sout = torch.empty((n_stream,), device=dev, dtype=torch.float32)
        with torch.cuda.device(dev):
            _ = run_triton_power_virus_step(pa, pb, sin, sout, dot_repeats=32)
        pref = sout.clone()

        gemm_a.append(a)
        gemm_b.append(b)
        gemm_out.append(out)
        gemm_ref.append(ref)
        pv_a.append(pa)
        pv_b.append(pb)
        pv_in.append(sin)
        pv_out.append(sout)
        pv_ref.append(pref)

    for i in range(n_gpus):
        torch.cuda.synchronize(i)

    step_events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(n_gpus)
    ]
    total_flops = 0.0
    power_readings: list[float] = []
    temp_readings: list[float] = []
    mtemp_readings: list[float] = []
    initial_clk: float | None = None
    final_clk: float | None = None
    checksum_ok = True
    per_gpu_ms = [0.0] * n_gpus

    t_start = time.perf_counter()
    last_sample_t = 0.0
    step_idx = 0

    while True:
        now = time.perf_counter() - t_start
        if now >= duration_s and step_idx >= 2:
            break

        # Enqueue the entire step on every GPU before waiting on any of them.
        for i, (start, end) in enumerate(step_events):
            with torch.cuda.device(i):
                start.record()
                for _ in range(4):
                    torch.mm(gemm_a[i], gemm_b[i], out=gemm_out[i])
                pv_flops = run_triton_power_virus_step(
                    pv_a[i], pv_b[i], pv_in[i], pv_out[i], dot_repeats=32
                )
                end.record()
            dim_i = gemm_a[i].shape[0]
            total_flops += (4.0 * 2.0 * float(dim_i) ** 3) + pv_flops

        for i, (start, end) in enumerate(step_events):
            end.synchronize()
            per_gpu_ms[i] += start.elapsed_time(end)

        step_idx += 1
        elapsed = time.perf_counter() - t_start

        if elapsed - last_sample_t >= 0.15 or initial_clk is None:
            last_sample_t = elapsed
            clk0, _pwr0, _tmp0, _mtmp0 = sensors[0].sample()
            if clk0 is None:
                _, clk0 = run_triton_sm_clock_probe(torch.device("cuda:0"))
            if initial_clk is None and elapsed >= min(0.20, duration_s * 0.25) and clk0 is not None:
                initial_clk = clk0
            if clk0 is not None:
                final_clk = clk0

            for s in sensors:
                _, pwr, tmp, mtmp = s.sample()
                if pwr is not None and pwr > 0:
                    power_readings.append(pwr)
                if tmp is not None and tmp > 0:
                    temp_readings.append(tmp)
                if mtmp is not None and mtmp > 0:
                    mtemp_readings.append(mtmp)

        # Periodic Silent Data Corruption (SDC) sentinel verification
        if step_idx % 25 == 0:
            for i in range(n_gpus):
                if not torch.equal(gemm_out[i], gemm_ref[i]) or not torch.allclose(
                    pv_out[i], pv_ref[i], rtol=1e-4, atol=1e-4
                ):
                    checksum_ok = False

    total_time_s = max(1e-6, time.perf_counter() - t_start)

    # Final bitwise & Frobenius checksum check across all GPUs
    for i in range(n_gpus):
        if not torch.equal(gemm_out[i], gemm_ref[i]) or not torch.allclose(
            pv_out[i], pv_ref[i], rtol=1e-4, atol=1e-4
        ):
            checksum_ok = False

    if initial_clk is None and final_clk is not None:
        initial_clk = final_clk

    droop_pct: float | None = None
    if initial_clk is not None and final_clk is not None and initial_clk > 0.0:
        droop_pct = round(max(0.0, ((initial_clk - final_clk) / initial_clk) * 100.0), 2)

    ecc_end = [s.read_ecc_counts() for s in sensors]
    new_corr = sum(max(0, ecc_end[i][0] - ecc_start[i][0]) for i in range(n_gpus))
    new_uncorr = sum(max(0, ecc_end[i][1] - ecc_start[i][1]) for i in range(n_gpus))

    straggler_ratio: float | None = None
    if n_gpus >= 2 and all(t > 0 for t in per_gpu_ms):
        straggler_ratio = round(max(per_gpu_ms) / float(np.median(per_gpu_ms)), 3)
    elif n_gpus == 1:
        straggler_ratio = 1.0

    sustained_tf = round((total_flops / total_time_s) * 1.0e-12 / n_gpus, 2)
    mean_pwr = round(float(np.mean(power_readings)), 1) if power_readings else None
    max_pwr = round(float(np.max(power_readings)), 1) if power_readings else None
    max_t = round(float(np.max(temp_readings)), 1) if temp_readings else None
    max_mt = round(float(np.max(mtemp_readings)), 1) if mtemp_readings else None

    anomalies: list[Anomaly] = []
    if not checksum_ok:
        anomalies.append(
            Anomaly(
                code="GPU_SDC_CHECKSUM_MISMATCH",
                severity="critical",
                target="gpu:stability",
                detail="Deterministic GEMM / power-virus output diverged from reference checksum during sustained burn.",
                remediation="Inspect GPU voltage/thermal margins and run vendor diagnostic stress tests immediately.",
            )
        )
    if new_uncorr > 0:
        anomalies.append(
            Anomaly(
                code="GPU_ECC_UNCORRECTED_ERROR",
                severity="critical",
                target="gpu:ecc",
                detail=f"Detected {new_uncorr} new uncorrected double-bit ECC errors during sustained burn.",
                remediation="Drain node and check retired HBM rows/pages via nvidia-smi -q or amd-smi.",
            )
        )
    if droop_pct is not None and droop_pct > stab_cfg.max_clock_droop_pct:
        anomalies.append(
            Anomaly(
                code="GPU_THERMAL_CLOCK_DROOP",
                severity="warning",
                target="gpu:clock",
                detail=(
                    f"SM/XCD clock drooped by {droop_pct:.2f}% ({initial_clk:.0f} -> {final_clk:.0f} MHz), "
                    f"exceeding {stab_cfg.max_clock_droop_pct:.2f}% threshold."
                ),
                remediation="Check cold-plate coolant flow, fan curves, HBM temperature, or configured power cap.",
            )
        )
    if straggler_ratio is not None and straggler_ratio > 1.15:
        anomalies.append(
            Anomaly(
                code="GPU_MULTI_RANK_STRAGGLER",
                severity="warning",
                target="gpu:straggler",
                detail=f"Slowest GPU took {straggler_ratio:.3f}x median GPU step duration during burn.",
                remediation="Inspect per-GPU thermal throttling, IRQ pinning, and NUMA/CPU governor settings.",
            )
        )

    del gemm_a, gemm_b, gemm_out, gemm_ref, pv_a, pv_b, pv_in, pv_out, pv_ref
    torch.cuda.empty_cache()

    return (
        StabilityResult(
            duration_seconds=round(total_time_s, 2),
            initial_clock_mhz=round(initial_clk, 1) if initial_clk is not None else None,
            final_clock_mhz=round(final_clk, 1) if final_clk is not None else None,
            clock_droop_pct=droop_pct,
            sustained_tflops=sustained_tf,
            mean_power_watts=mean_pwr,
            max_power_watts=max_pwr,
            max_temp_c=max_t,
            max_mem_temp_c=max_mt,
            ecc_new_corrected=new_corr,
            ecc_new_uncorrected=new_uncorr,
            checksum_passed=checksum_ok,
            straggler_max_over_median=straggler_ratio,
        ),
        anomalies,
    )
