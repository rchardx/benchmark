"""Shared measurement conventions and labels for benchmark reports."""

from __future__ import annotations

from bench.core.models import CollectivePointRow, L1MicroResult, OpBenchRow, TimingSummary


def format_metric(value: float | None, spec: str, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


def cpu_triad_gbps(l1: L1MicroResult | None) -> float | None:
    """Older runs recorded zero bandwidth when the CPU benchmark was disabled."""
    if l1 is None:
        return None
    return l1.cpu.stream_triad_gbps or None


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
    return " / ".join(f"{ms * 1000:,.2f}" for ms in (timing.p50_ms, timing.p99_ms, timing.max_ms))


def operator_throughput(op: OpBenchRow) -> str:
    value, unit = op.throughput
    return f"{value:.2f} {unit}" if unit == "TFLOPS" else f"{value:.1f} {unit}"
