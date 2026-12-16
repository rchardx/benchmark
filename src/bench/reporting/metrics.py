"""Shared measurement conventions and labels for benchmark reports."""

from __future__ import annotations

from bench.core.models import (
    CollectivePointRow,
    CpuSpec,
    L1MicroResult,
    OpBenchRow,
    TelemetrySample,
    TimingSummary,
    TrainRow,
    stage_cpu_usage,
)


def format_metric(value: float | None, spec: str, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


def cpu_triad_gbps(l1: L1MicroResult | None) -> float | None:
    """Older runs recorded zero bandwidth when the CPU benchmark was disabled."""
    if l1 is None:
        return None
    return l1.cpu.stream_triad_gbps or None


def host_cpu_usage(samples: list[TelemetrySample]) -> str:
    return (
        " · ".join(f"{stage} {pct:.1f}%" for stage, (_, pct) in stage_cpu_usage(samples).items())
        or "n/a"
    )


def cpu_peak_label(cpu: CpuSpec) -> str:
    peak = format_metric(cpu.derived_mem_bw_spec_gbps, ".1f", " GB/s")
    if cpu.memory_rate_extrapolated:
        peak += " (estimated)"
    if cpu.memory_channels and cpu.memory_rate_mts:
        peak += f" · {cpu.memory_channels} × {cpu.memory_rate_mts} MT/s"
    return peak


def training_phases(row: TrainRow) -> str:
    p = row.phases
    if p is None:
        return "n/a"
    return f"{p.forward_ms:.2f} / {p.backward_ms:.2f} / {p.optimizer_ms:.2f}"


def percent_of_peak(measured: float | None, peak: float | None) -> float | None:
    if measured is None or peak is None or peak <= 0:
        return None
    return measured / peak * 100


def size_label(size_bytes: int) -> str:
    if size_bytes >= 500_000_000:
        return f"{size_bytes / 1e9:.2f} GB"
    if size_bytes >= 1024**2:
        return f"{size_bytes / 1024**2:.0f} MiB"
    return f"{size_bytes / 1024:.0f} KiB"


def collective_latency(row: CollectivePointRow) -> str:
    """External tools report a time without a sample distribution."""
    if row.tool_time_us is not None:
        return f"{row.tool_time_us:.2f} us ({row.backend_runner})"
    return format_metric(row.latency_p50_us, ".2f", " us (p50)")


def operator_latency(timing: TimingSummary) -> str:
    """Keep microsecond-scale differences visible alongside millisecond operators."""
    latency = " / ".join(
        f"{ms * 1000:,.2f}" for ms in (timing.p50_ms, timing.p99_ms, timing.max_ms)
    )
    spread = timing.cold_p50_spread_pct
    return latency if spread is None else f"{latency} (p50 spread {spread:.2f}%)"


def operator_throughput(op: OpBenchRow) -> str:
    value, unit = op.throughput
    return f"{value:.2f} {unit}" if unit == "TFLOPS" else f"{value:.1f} {unit}"
