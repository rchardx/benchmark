"""Background out-of-band hardware telemetry sampler (NVML, AMDSMI, and psutil)."""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import psutil

from bench.core.models import BackendName, HostCpuUsage, TelemetrySample


def nvml_handle(pynvml: Any, device_index: int) -> Any:
    """Resolve a runtime ordinal even when CUDA_VISIBLE_DEVICES reorders the GPUs."""
    import torch

    identifier = torch.cuda.get_device_properties(device_index).uuid
    return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{identifier}")


def _call_optional(
    err_types: tuple[type[BaseException], ...],
    fn: Callable[..., Any],
    *args: Any,
) -> Any:
    try:
        return fn(*args)
    except err_types:
        return None


class TelemetrySampler:
    """Non-blocking background daemon sampling GPU clocks/power/thermals/ECC and CPU utilization."""

    def __init__(
        self,
        sampling_hz: int = 20,
        *,
        backend: BackendName | None = None,
        max_samples: int = 200_000,
    ) -> None:
        self.sampling_hz = max(1, min(int(sampling_hz), 200))
        self.interval_s = 1.0 / self.sampling_hz
        self.max_samples = max_samples
        self._backend = backend
        self._stage = "idle"
        self._lock = threading.Lock()
        self._samples: list[TelemetrySample] = []
        self._cpu_counts: dict[str, Counter[float]] = defaultdict(Counter)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def set_stage(self, stage: str) -> None:
        """Tag subsequent telemetry samples with the currently executing stage name."""
        with self._lock:
            self._stage = stage

    @property
    def samples(self) -> list[TelemetrySample]:
        """Return a thread-safe snapshot list of collected telemetry samples."""
        with self._lock:
            return list(self._samples)

    def start(self) -> None:
        """Start the background telemetry sampling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._t0 = time.monotonic()
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(
            target=self._run_loop,
            name="bench-telemetry-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> list[TelemetrySample]:
        """Stop background sampling and return all captured `TelemetrySample` entries."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.samples

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def window_clocks(self, device_index: int, start: float, end: float) -> list[float]:
        """Return device clock readings with tick starts in a monotonic time window."""
        clocks = []
        with self._lock:
            for sample in reversed(self._samples):
                tick = self._t0 + sample.timestamp_s
                if tick < start:
                    break
                if tick <= end and sample.device_index == device_index and sample.sm_clock_mhz:
                    clocks.append(sample.sm_clock_mhz)
        return clocks

    def mean_power_watts(
        self,
        *,
        device_index: int = 0,
        stage: str | None = None,
    ) -> float | None:
        """Compute mean GPU power draw in Watts for a given device (and optional stage filter)."""
        vals = [
            s.power_watts
            for s in self.samples
            if s.device_index == device_index
            and s.power_watts is not None
            and (stage is None or s.stage == stage)
        ]
        return (sum(vals) / len(vals)) if vals else None

    @property
    def stage_cpu_usage(self) -> dict[str, HostCpuUsage]:
        with self._lock:
            return {s: HostCpuUsage.from_counts(c) for s, c in self._cpu_counts.items()}

    def _append_batch(self, batch: list[TelemetrySample]) -> None:
        if not batch:
            return
        with self._lock:
            # psutil reports tenths of a percent once per tick, shared by all GPUs.
            # Keep the full-run histogram even after the raw trace fills up.
            tick = batch[0]
            if tick.cpu_util_pct is not None:
                self._cpu_counts[tick.stage][tick.cpu_util_pct] += 1
            remaining = self.max_samples - len(self._samples)
            if remaining > 0:
                self._samples.extend(batch[:remaining])

    def _run_loop(self) -> None:
        nvml_handles: list[Any] = []
        pynvml_mod: Any = None
        nvml_errs: tuple[type[BaseException], ...] = (
            ImportError,
            OSError,
            RuntimeError,
            AttributeError,
            ValueError,
        )
        amdsmi_handles: list[Any] = []
        amdsmi_mod: Any = None
        amdsmi_errs: tuple[type[BaseException], ...] = (
            ImportError,
            OSError,
            RuntimeError,
            AttributeError,
            ValueError,
        )

        if self._backend in (None, "cuda"):
            try:
                import pynvml

                nvml_exc = getattr(pynvml, "NVMLError", None)
                if isinstance(nvml_exc, type) and issubclass(nvml_exc, BaseException):
                    nvml_errs = (nvml_exc, *nvml_errs)
                pynvml.nvmlInit()
                import torch

                nvml_handles = [nvml_handle(pynvml, i) for i in range(torch.cuda.device_count())]
                pynvml_mod = pynvml
            except nvml_errs:
                nvml_handles = []

        if not nvml_handles and self._backend in (None, "rocm"):
            try:
                import amdsmi
                import torch

                amd_exc = getattr(amdsmi, "AmdSmiException", None)
                if isinstance(amd_exc, type) and issubclass(amd_exc, BaseException):
                    amdsmi_errs = (amd_exc, *amdsmi_errs)
                amdsmi_handles = [
                    torch.cuda._get_amdsmi_handler(i) for i in range(torch.cuda.device_count())
                ]
                amdsmi_mod = amdsmi
            except amdsmi_errs:
                amdsmi_handles = []

        while not self._stop_event.is_set():
            tick_start = time.monotonic()
            rel_t = round(tick_start - self._t0, 4)
            with self._lock:
                stage = self._stage
            cpu_pct = float(psutil.cpu_percent(interval=None))

            batch: list[TelemetrySample] = []
            if nvml_handles and pynvml_mod is not None:
                for idx, h in enumerate(nvml_handles):
                    batch.append(
                        _sample_nvml_device(pynvml_mod, nvml_errs, h, idx, rel_t, stage, cpu_pct)
                    )
            elif amdsmi_handles and amdsmi_mod is not None:
                for idx, h in enumerate(amdsmi_handles):
                    batch.append(
                        _sample_amdsmi_device(
                            amdsmi_mod, amdsmi_errs, h, idx, rel_t, stage, cpu_pct
                        )
                    )
            else:
                batch.append(
                    TelemetrySample(
                        timestamp_s=rel_t,
                        device_index=-1,
                        stage=stage,
                        cpu_util_pct=cpu_pct,
                    )
                )

            self._append_batch(batch)
            elapsed = time.monotonic() - tick_start
            wait_s = max(0.001, self.interval_s - elapsed)
            self._stop_event.wait(wait_s)


def _sample_nvml_device(
    pynvml: Any,
    err_types: tuple[type[BaseException], ...],
    handle: Any,
    idx: int,
    rel_t: float,
    stage: str,
    cpu_pct: float,
) -> TelemetrySample:
    sm_clk = _call_optional(err_types, pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM)
    mem_clk = _call_optional(
        err_types, pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_MEM
    )
    pwr_mw = _call_optional(err_types, pynvml.nvmlDeviceGetPowerUsage, handle)
    temp_c = _call_optional(
        err_types, pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU
    )
    util = _call_optional(err_types, pynvml.nvmlDeviceGetUtilizationRates, handle)
    throttle = _call_optional(err_types, pynvml.nvmlDeviceGetCurrentClocksThrottleReasons, handle)
    ecc_unc = _call_optional(
        err_types,
        pynvml.nvmlDeviceGetTotalEccErrors,
        handle,
        pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
        pynvml.NVML_VOLATILE_ECC,
    )

    return TelemetrySample(
        timestamp_s=rel_t,
        device_index=idx,
        stage=stage,
        sm_clock_mhz=float(sm_clk) if sm_clk is not None else None,
        mem_clock_mhz=float(mem_clk) if mem_clk is not None else None,
        power_watts=round(float(pwr_mw) / 1000.0, 2) if pwr_mw is not None else None,
        temp_c=float(temp_c) if temp_c is not None else None,
        util_pct=float(util.gpu) if util is not None else None,
        throttle_reasons=int(throttle) if throttle is not None else None,
        ecc_uncorrected=int(ecc_unc) if isinstance(ecc_unc, int) else 0,
        cpu_util_pct=cpu_pct,
    )


def _sample_amdsmi_device(
    amdsmi: Any,
    err_types: tuple[type[BaseException], ...],
    handle: Any,
    idx: int,
    rel_t: float,
    stage: str,
    cpu_pct: float,
) -> TelemetrySample:
    pwr_info = _call_optional(err_types, amdsmi.amdsmi_get_power_info, handle)
    power_w: float | None = None
    if isinstance(pwr_info, dict):
        raw_p = pwr_info.get("average_socket_power") or pwr_info.get("current_socket_power")
        if raw_p is not None and str(raw_p).replace(".", "", 1).isdigit():
            power_w = float(raw_p)

    act = _call_optional(err_types, amdsmi.amdsmi_get_gpu_activity, handle)
    util_pct = (
        float(act["gfx_activity"])
        if (isinstance(act, dict) and act.get("gfx_activity") is not None)
        else None
    )

    clk = _call_optional(err_types, amdsmi.amdsmi_get_clock_info, handle, amdsmi.AmdSmiClkType.GFX)
    sm_clk = float(clk["clk"]) if (isinstance(clk, dict) and clk.get("clk") is not None) else None

    mclk = _call_optional(err_types, amdsmi.amdsmi_get_clock_info, handle, amdsmi.AmdSmiClkType.MEM)
    mem_clk = (
        float(mclk["clk"]) if (isinstance(mclk, dict) and mclk.get("clk") is not None) else None
    )

    t_val = _call_optional(
        err_types,
        amdsmi.amdsmi_get_temp_metric,
        handle,
        amdsmi.AmdSmiTemperatureType.JUNCTION,
        amdsmi.AmdSmiTemperatureMetric.CURRENT,
    )
    mt_val = _call_optional(
        err_types,
        amdsmi.amdsmi_get_temp_metric,
        handle,
        amdsmi.AmdSmiTemperatureType.HBM_0,
        amdsmi.AmdSmiTemperatureMetric.CURRENT,
    )

    return TelemetrySample(
        timestamp_s=rel_t,
        device_index=idx,
        stage=stage,
        sm_clock_mhz=sm_clk,
        mem_clock_mhz=mem_clk,
        power_watts=power_w,
        temp_c=float(t_val) if t_val is not None else None,
        mem_temp_c=float(mt_val) if mt_val is not None else None,
        util_pct=util_pct,
        cpu_util_pct=cpu_pct,
    )
