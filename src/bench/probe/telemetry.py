"""Device readings shared by benchmark snapshots and background telemetry."""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any, Self

import psutil

from bench.core.models import BackendName, HostCpuUsage, TelemetrySample


def nvml_handle(pynvml: Any, device_index: int) -> Any:
    """Resolve a runtime ordinal even when CUDA_VISIBLE_DEVICES reorders the GPUs."""
    import torch

    identifier = torch.cuda.get_device_properties(device_index).uuid
    return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{identifier}")


def _positive_reading(value: object) -> float | None:
    """Clocks in MHz and power in watts exclude zero, N/A and unsigned sentinels."""
    return float(value) if isinstance(value, (int, float)) and 0 < value < 0xFFFF else None


class DeviceSensor:
    """Read only the counters requested by a measurement, in runtime device order."""

    def __init__(self, device_index: int) -> None:
        import torch

        self.index = device_index
        self._nvml: Any = None
        self._amd: Any = None
        self._errors: tuple[type[Exception], ...] = (
            ImportError,
            OSError,
            RuntimeError,
            AttributeError,
            TypeError,
            ValueError,
            IndexError,
        )
        try:
            if torch.version.hip is None:
                import pynvml

                self._errors += (pynvml.NVMLError,)
                pynvml.nvmlInit()
                self._handle = nvml_handle(pynvml, device_index)
                self._nvml = pynvml
            else:
                import amdsmi

                self._errors += (amdsmi.AmdSmiException,)
                self._handle = torch.cuda._get_amdsmi_handler(device_index)
                self._amd = amdsmi
        except self._errors:
            # A missing management API must not disable measurements on this GPU.
            pass

    @classmethod
    def visible(cls) -> list[Self]:
        """Only trace initialized sensors, retaining the original runtime ordinals."""
        import torch

        sensors = (cls(i) for i in range(torch.cuda.device_count()))
        return [s for s in sensors if s._nvml is not None or s._amd is not None]

    def _read[T](self, read: Callable[[], T]) -> T | None:
        try:
            return read()
        except self._errors:
            return None

    def read_energy_mj(self) -> int | None:
        if self._nvml is None:
            return None
        return self._read(lambda: int(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)))

    def read_power_watts(self) -> float | None:
        if p := self._nvml:
            return self._read(
                lambda: _positive_reading(p.nvmlDeviceGetPowerUsage(self._handle) / 1000)
            )
        if a := self._amd:
            info = self._read(lambda: a.amdsmi_get_power_info(self._handle))
            if isinstance(info, dict):
                for key in ("average_socket_power", "current_socket_power", "socket_power"):
                    watts = _positive_reading(info.get(key))
                    if watts is not None:
                        return watts
        return None

    def _clock_mhz(self, *, memory: bool) -> float | None:
        def read() -> object:
            if p := self._nvml:
                kind = p.NVML_CLOCK_MEM if memory else p.NVML_CLOCK_SM
                return p.nvmlDeviceGetClockInfo(self._handle, kind)
            if a := self._amd:
                # get_clk_freq's current value is a table index, not MHz.
                kind = a.AmdSmiClkType.MEM if memory else a.AmdSmiClkType.GFX
                return a.amdsmi_get_clock_info(self._handle, kind).get("clk")
            return None

        return _positive_reading(self._read(read))

    def read_sm_clock_mhz(self) -> float | None:
        return self._clock_mhz(memory=False)

    def read_temperatures(self) -> tuple[float | None, float | None]:
        """Return GPU and memory temperatures in degrees Celsius."""
        if p := self._nvml:
            return self._read(
                lambda: float(p.nvmlDeviceGetTemperature(self._handle, p.NVML_TEMPERATURE_GPU))
            ), None
        if a := self._amd:

            def temperature(kind: Any) -> float:
                return float(
                    a.amdsmi_get_temp_metric(self._handle, kind, a.AmdSmiTemperatureMetric.CURRENT)
                )

            return self._read(lambda: temperature(a.AmdSmiTemperatureType.JUNCTION)), self._read(
                lambda: temperature(a.AmdSmiTemperatureType.HBM_0)
            )
        return None, None

    def _ecc(self, *, corrected: bool) -> int:
        p = self._nvml
        if p is None:
            return 0
        count = self._read(
            lambda: p.nvmlDeviceGetTotalEccErrors(
                self._handle,
                p.NVML_MEMORY_ERROR_TYPE_CORRECTED
                if corrected
                else p.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                p.NVML_VOLATILE_ECC,
            )
        )
        return count if isinstance(count, int) else 0

    def read_ecc_counts(self) -> tuple[int, int]:
        """Return corrected and uncorrected volatile ECC totals."""
        return self._ecc(corrected=True), self._ecc(corrected=False)

    def sample(self, timestamp_s: float, stage: str, cpu_pct: float) -> TelemetrySample:
        util = throttle = None
        if p := self._nvml:
            util = self._read(lambda: float(p.nvmlDeviceGetUtilizationRates(self._handle).gpu))
            throttle = self._read(
                lambda: int(p.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle))
            )
        elif a := self._amd:
            util = self._read(
                lambda: float(a.amdsmi_get_gpu_activity(self._handle).get("gfx_activity"))
            )
        gpu_temp, mem_temp = self.read_temperatures()
        return TelemetrySample(
            timestamp_s=timestamp_s,
            stage=stage,
            device_index=self.index,
            cpu_util_pct=cpu_pct,
            sm_clock_mhz=self.read_sm_clock_mhz(),
            mem_clock_mhz=self._clock_mhz(memory=True),
            power_watts=self.read_power_watts(),
            temp_c=gpu_temp,
            mem_temp_c=mem_temp,
            util_pct=util,
            throttle_reasons=throttle,
            ecc_uncorrected=self._ecc(corrected=False),
        )


class TelemetrySampler:
    """Collect one host reading per tick and a bounded trace of device readings."""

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
        with self._lock:
            self._stage = stage

    @property
    def samples(self) -> list[TelemetrySample]:
        with self._lock:
            return list(self._samples)

    @property
    def stage_cpu_usage(self) -> dict[str, HostCpuUsage]:
        with self._lock:
            return {s: HostCpuUsage.from_counts(c) for s, c in self._cpu_counts.items()}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="bench-telemetry-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> list[TelemetrySample]:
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
        vals = [
            s.power_watts
            for s in self.samples
            if s.device_index == device_index
            and s.power_watts is not None
            and (stage is None or s.stage == stage)
        ]
        return (sum(vals) / len(vals)) if vals else None

    def _record_tick(
        self, timestamp_s: float, cpu_pct: float, sensors: Sequence[DeviceSensor]
    ) -> None:
        with self._lock:
            stage = self._stage
            # psutil reports tenths of a percent once per tick, independent of GPU count.
            self._cpu_counts[stage][cpu_pct] += 1
            remaining = self.max_samples - len(self._samples)
        if remaining <= 0:
            return
        # Never hold the stage lock across driver calls.
        batch = [sensor.sample(timestamp_s, stage, cpu_pct) for sensor in sensors[:remaining]]
        if not batch:
            batch = [TelemetrySample(timestamp_s=timestamp_s, stage=stage, cpu_util_pct=cpu_pct)]
        with self._lock:
            self._samples.extend(batch)

    def _run_loop(self) -> None:
        sensors = [] if self._backend == "cpu" else DeviceSensor.visible()
        # psutil tracks the previous reading per thread.
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            start = time.monotonic()
            self._record_tick(
                round(start - self._t0, 4), psutil.cpu_percent(interval=None), sensors
            )
            elapsed = time.monotonic() - start
            self._stop_event.wait(max(0.001, self.interval_s - elapsed))
