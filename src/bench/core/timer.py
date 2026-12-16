"""Adaptive CV benchmark timer with MALL/L2-safe >=1 GiB cold-cache eviction."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from bench.config.schemas import StatisticalRigorConfig
from bench.core.models import TimingSummary


def compute_cold_cache_buffer_bytes(
    *,
    min_buffer_mb: int = 1024,
    llc_multiplier: float = 4.0,
    detected_llc_bytes: int = 0,
    free_mem_bytes: int | None = None,
    max_free_fraction: float = 0.20,
) -> int:
    """Compute cold-cache eviction buffer size overcoming MI355X 256 MiB MALL & B300 126 MiB L2.

    Triton's built-in `get_empty_cache_for_benchmark()` allocates only `int(256e6)` (`244.14 MiB`),
    which under-flushes a `256 MiB` Infinity Cache (MALL). We default to `max(1024 MiB, 4 * LLC)`,
    safely capped to `max_free_fraction * free_mem_bytes` on smaller 8-16 GB devices.
    """
    desired = max(
        int(min_buffer_mb) * 1024 * 1024, int(llc_multiplier * max(detected_llc_bytes, 0))
    )
    if free_mem_bytes is not None and free_mem_bytes > 0:
        cap = max(16 * 1024 * 1024, int(free_mem_bytes * max_free_fraction))
        return min(desired, cap)
    return desired


class CacheFlusher:
    """Reusable GPU (L2/MALL) or CPU (L3) cache eviction buffer excluded from timed brackets."""

    def __init__(
        self,
        *,
        device: str | Any = "cpu",
        min_buffer_mb: int = 1024,
        llc_multiplier: float = 4.0,
        detected_llc_bytes: int = 0,
    ) -> None:
        self.device_str = str(device)
        self.is_gpu = self.device_str.startswith("cuda")
        self._gpu_buf: Any = None
        self._cpu_buf: np.ndarray | None = None
        self.buffer_bytes: int = 0

        if self.is_gpu:
            import torch

            if torch.cuda.is_available():
                dev = torch.device(self.device_str)
                free_b, _ = torch.cuda.mem_get_info(dev)
                self.buffer_bytes = compute_cold_cache_buffer_bytes(
                    min_buffer_mb=min_buffer_mb,
                    llc_multiplier=llc_multiplier,
                    detected_llc_bytes=detected_llc_bytes,
                    free_mem_bytes=free_b,
                )
                n_int32 = max(1, self.buffer_bytes // 4)
                self._gpu_buf = torch.empty(n_int32, dtype=torch.int32, device=dev)
                return
            self.is_gpu = False

        # CPU cache flush buffer (cap at 256 MiB so Python/NumPy warmup stays snappy)
        cpu_desired = compute_cold_cache_buffer_bytes(
            min_buffer_mb=min(min_buffer_mb, 128),
            llc_multiplier=2.0,
            detected_llc_bytes=detected_llc_bytes,
        )
        self.buffer_bytes = min(cpu_desired, 256 * 1024 * 1024)
        self._cpu_buf = np.zeros(self.buffer_bytes, dtype=np.uint8)
        self._step = 0

    def flush(self) -> None:
        """Evict LLC lines prior to recording start timestamp."""
        if self.is_gpu and self._gpu_buf is not None:
            self._gpu_buf.zero_()
        elif self._cpu_buf is not None:
            self._step = (self._step + 1) & 0xFF
            # Touch one byte per 64-byte cache line across the entire buffer
            self._cpu_buf[::64] = self._step


class RotatingBufferPool:
    """`>= 1 GiB` rotating tensor ring buffer for cold-cache L2 `opbench` & CUDAGraph loops."""

    def __init__(
        self,
        prototype: Any,
        *,
        min_pool_bytes: int = 1024 * 1024 * 1024,
        max_free_fraction: float = 0.35,
    ) -> None:
        import torch

        if not isinstance(prototype, torch.Tensor):
            raise TypeError("RotatingBufferPool requires a torch.Tensor prototype")
        elem_bytes = max(1, prototype.numel() * prototype.element_size())
        budget_bytes = min_pool_bytes
        if prototype.is_cuda and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(prototype.device)
            budget_bytes = min(min_pool_bytes, max(elem_bytes, int(free_b * max_free_fraction)))
        count = max(1, min(64, math.ceil(budget_bytes / elem_bytes)))
        self.buffers = [prototype.clone() for _ in range(count)]
        self._idx = 0

    def __len__(self) -> int:
        return len(self.buffers)

    def next(self) -> Any:
        buf = self.buffers[self._idx]
        self._idx = (self._idx + 1) % len(self.buffers)
        return buf


def _should_stop_early(
    samples_ms: list[float],
    stats: StatisticalRigorConfig,
    total_measured_ms: float,
) -> bool:
    """Check the sample and duration floors before applying the CV stopping rule."""
    if len(samples_ms) < stats.min_measure_iters or total_measured_ms < stats.min_measure_ms:
        return False
    if not stats.adaptive_cv_stop or len(samples_ms) >= stats.max_measure_iters:
        return True
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean = float(np.mean(arr))
    if mean <= 0.0:
        return True
    std = float(np.std(arr, ddof=1))
    return std / mean * 100.0 <= stats.target_cv_pct


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    stats: StatisticalRigorConfig | None = None,
    device: str | Any = "cpu",
    detected_llc_bytes: int = 0,
    use_cudagraph: bool = False,
    flusher: CacheFlusher | None = None,
    sync_fn: Callable[[], None] | None = None,
    batch_repeats: bool = False,
) -> TimingSummary:
    """Measure `fn()` using GPU events, graph replay, or the CPU nanosecond timer.

    Opt into `batch_repeats` only for repeatable hot-cache GPU kernels. Each
    event sample then measures multiple calls but reports per-call latency.
    """
    cfg = stats or StatisticalRigorConfig()
    dev_str = str(device)
    dev = None
    if dev_str.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            dev = torch.device(dev_str)

    if dev is not None and use_cudagraph:
        return _bench_gpu_cudagraph(fn, cfg=cfg, dev=dev, batch_repeats=batch_repeats)
    if cfg.flush_llc_cache and flusher is None:
        flusher = CacheFlusher(
            device=dev if dev is not None else "cpu",
            min_buffer_mb=cfg.min_cold_cache_buffer_mb,
            llc_multiplier=cfg.cold_cache_llc_multiplier,
            detected_llc_bytes=detected_llc_bytes,
        )
    if dev is None:
        return _bench_cpu(fn, cfg=cfg, flusher=flusher, sync_fn=sync_fn)
    return _bench_gpu_events(fn, cfg=cfg, dev=dev, flusher=flusher, batch_repeats=batch_repeats)


def _bench_gpu_cudagraph(
    fn: Callable[[], Any],
    *,
    cfg: StatisticalRigorConfig,
    dev: Any,
    batch_repeats: bool,
) -> TimingSummary:
    """Use the same calibrated event accounting for graph and eager replays."""
    import torch

    with torch.cuda.device(dev):
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(max(3, cfg.warmup_iters)):
                fn()
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()

        return _bench_gpu_events(
            graph.replay, cfg=cfg, dev=dev, flusher=None, batch_repeats=batch_repeats
        )


def _bench_gpu_events(
    fn: Callable[[], Any],
    *,
    cfg: StatisticalRigorConfig,
    dev: Any,
    flusher: CacheFlusher | None,
    batch_repeats: bool,
) -> TimingSummary:
    import torch

    with torch.cuda.device(dev):

        def warmup() -> int:
            torch.cuda.synchronize(dev)
            # Time completed warmup work, not how quickly Python queues launches.
            # Avoid enqueuing seconds of work while the GPU is still on its first batch.
            warmup_done = 0
            t_warm_start = time.perf_counter()
            while warmup_done < cfg.warmup_iters or (
                (time.perf_counter() - t_warm_start) * 1000 < cfg.min_warmup_ms
            ):
                remaining = cfg.warmup_iters - warmup_done
                count = min(8, remaining) if remaining > 0 else 8
                # Keep the warmup traffic and clock regime consistent with measured work.
                for _ in range(count):
                    if flusher is not None:
                        flusher.flush()
                    fn()
                warmup_done += count
                torch.cuda.synchronize(dev)
            return warmup_done

        # Reuse completed event pairs across calibration, batches and trials.
        events: list[tuple[Any, Any]] = []

        def time_batch(count: int, repeats: int) -> list[float]:
            while len(events) < count:
                events.append(
                    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                )
            batch = events[:count]
            for start, end in batch:
                if flusher is not None:
                    flusher.flush()
                start.record()
                for _ in range(repeats):
                    fn()
                end.record()
            torch.cuda.synchronize(dev)
            return [start.elapsed_time(end) for start, end in batch]

        warmup_done = warmup()
        repeats = 1
        if batch_repeats and flusher is None:
            # Calibrate once after JIT, targeting at most 20 ms or 256 calls per event pair.
            pilot_calls = 3
            call_ms = time_batch(1, pilot_calls)[0] / pilot_calls
            warmup_done += pilot_calls
            target_ms = min(20.0, cfg.min_measure_ms / cfg.min_measure_iters)
            repeats = math.ceil(target_ms / max(call_ms, target_ms / 256))

        # Always check the ordinary cap before allowing larger duration-only batches.
        phases = [(cfg.max_measure_iters, min(8, cfg.min_measure_iters))]
        if flusher is not None and cfg.max_cold_gpu_iters is not None:
            phases.append((cfg.max_cold_gpu_iters, 128))

        def measure() -> list[float]:
            samples_ms: list[float] = []
            total_ms = 0.0
            for limit, batch_size in phases:
                while len(samples_ms) < limit:
                    count = min(batch_size, limit - len(samples_ms))
                    for dt in time_batch(count, repeats):
                        samples_ms.append(dt / repeats)
                        total_ms += dt
                    if _should_stop_early(samples_ms, cfg, total_ms):
                        return samples_ms
            return samples_ms

        samples = measure()
        summary = TimingSummary.from_samples_ms(samples, warmup_iters=warmup_done)
        if flusher is not None and cfg.repeat_noisy_cold_gpu and summary.cv_pct > cfg.target_cv_pct:
            warmup_done += warmup()
            second = measure()
            medians = (summary.p50_ms, float(np.median(second)))
            summary = TimingSummary.from_samples_ms(samples + second, warmup_iters=warmup_done)
            return summary.model_copy(update={"cold_trial_p50_ms": medians})
        return summary.model_copy(update={"repeats_per_sample": repeats})


def _bench_cpu(
    fn: Callable[[], Any],
    *,
    cfg: StatisticalRigorConfig,
    flusher: CacheFlusher | None,
    sync_fn: Callable[[], None] | None,
) -> TimingSummary:
    warmup_done = 0
    t_warm_start = time.perf_counter()
    while warmup_done < cfg.warmup_iters or (
        (time.perf_counter() - t_warm_start) * 1000.0 < cfg.min_warmup_ms
    ):
        fn()
        if sync_fn is not None:
            sync_fn()
        warmup_done += 1

    samples_ms: list[float] = []
    total_ms = 0.0
    while len(samples_ms) < cfg.max_measure_iters:
        if flusher is not None:
            flusher.flush()
        t0 = time.perf_counter_ns()
        fn()
        if sync_fn is not None:
            sync_fn()
        t1 = time.perf_counter_ns()
        dt_ms = (t1 - t0) / 1_000_000.0
        samples_ms.append(dt_ms)
        total_ms += dt_ms
        if _should_stop_early(samples_ms, cfg, total_ms):
            break
    return TimingSummary.from_samples_ms(samples_ms, warmup_iters=warmup_done)
