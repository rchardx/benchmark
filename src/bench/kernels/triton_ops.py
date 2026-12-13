"""Tier-2 vendor-portable Triton GPU microkernels: BabelStream, LLC bandwidth, SM/clock probe, and coupled power-virus."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from bench.config.schemas import StatisticalRigorConfig
from bench.core.models import TimingSummary
from bench.core.timer import benchmark_callable


@dataclass(frozen=True)
class BabelStreamRates:
    copy_gbps: float
    scale_gbps: float
    add_gbps: float
    triad_gbps: float
    array_bytes: int
    triad_timing: TimingSummary


def run_triton_babelstream(
    *,
    device: torch.device,
    stats: StatisticalRigorConfig,
    detected_llc_bytes: int = 0,
    target_array_bytes: int | None = None,
) -> BabelStreamRates:
    """Measure cold-HBM BabelStream Copy/Scale/Add/Triad bandwidth in GB/s."""
    import triton

    from bench.kernels._triton_kernels import (
        _babel_add_kernel,
        _babel_copy_kernel,
        _babel_scale_kernel,
        _babel_triad_kernel,
    )

    free_b, _ = torch.cuda.mem_get_info(device)
    if target_array_bytes is None:
        # Each of the 3 arrays uses target_array_bytes; cap total at ~25% of free VRAM (up to 1 GiB/array = 3 GiB total).
        per_array_cap = min(1024 * 1024 * 1024, max(64 * 1024 * 1024, int(free_b * 0.08)))
        min_llc_bust = max(256 * 1024 * 1024, detected_llc_bytes * 4)
        target_array_bytes = min(
            max(per_array_cap, min_llc_bust), max(32 * 1024 * 1024, int(free_b * 0.22))
        )

    n_elems = max(1024 * 1024, (target_array_bytes // 4 // 1024) * 1024)
    actual_bytes = n_elems * 4

    a = torch.ones(n_elems, dtype=torch.float32, device=device)
    b = torch.full((n_elems,), 2.0, dtype=torch.float32, device=device)
    c = torch.full((n_elems,), 0.5, dtype=torch.float32, device=device)

    block_size = 1024
    grid = (triton.cdiv(n_elems, block_size),)
    # Array buffers already exceed 4x LLC; avoid extra CacheFlusher pass inside BabelStream
    # so we don't triple memory traffic between timed events.
    no_flush_stats = stats.model_copy(update={"flush_llc_cache": False})

    t_copy = benchmark_callable(
        lambda: _babel_copy_kernel[grid](a, c, n_elems, BLOCK_SIZE=block_size, num_warps=8),
        stats=no_flush_stats,
        batch_repeats=True,
        device=device,
    )
    t_scale = benchmark_callable(
        lambda: _babel_scale_kernel[grid](c, b, 3.0, n_elems, BLOCK_SIZE=block_size, num_warps=8),
        stats=no_flush_stats,
        batch_repeats=True,
        device=device,
    )
    t_add = benchmark_callable(
        lambda: _babel_add_kernel[grid](a, b, c, n_elems, BLOCK_SIZE=block_size, num_warps=8),
        stats=no_flush_stats,
        batch_repeats=True,
        device=device,
    )
    t_triad = benchmark_callable(
        lambda: _babel_triad_kernel[grid](
            b, c, a, 3.0, n_elems, BLOCK_SIZE=block_size, num_warps=8
        ),
        stats=no_flush_stats,
        batch_repeats=True,
        device=device,
    )

    two_arr_gb = (2.0 * actual_bytes) * 1.0e-9
    three_arr_gb = (3.0 * actual_bytes) * 1.0e-9

    def _gbps(gb: float, ms: float) -> float:
        return gb / (ms * 1.0e-3) if ms > 0.0 else 0.0

    return BabelStreamRates(
        copy_gbps=_gbps(two_arr_gb, t_copy.p50_ms),
        scale_gbps=_gbps(two_arr_gb, t_scale.p50_ms),
        add_gbps=_gbps(three_arr_gb, t_add.p50_ms),
        triad_gbps=_gbps(three_arr_gb, t_triad.p50_ms),
        array_bytes=actual_bytes,
        triad_timing=t_triad,
    )


def run_triton_llc_bandwidth(
    *,
    device: torch.device,
    stats: StatisticalRigorConfig,
    detected_llc_bytes: int = 0,
) -> float | None:
    """Measure warm L2 / Infinity Cache (MALL) on-package read bandwidth in GB/s."""
    from bench.kernels._triton_kernels import _llc_resident_read_kernel

    props = torch.cuda.get_device_properties(device)
    llc_bytes = detected_llc_bytes or getattr(props, "L2_cache_size", 0) or (32 * 1024 * 1024)
    # Size working set at ~50% of detected L2/MALL (clamped to [4 MiB, 64 MiB]) so it stays 100% LLC-resident.
    working_bytes = max(4 * 1024 * 1024, min(64 * 1024 * 1024, int(llc_bytes * 0.5)))
    n_elems = (working_bytes // 4 // 1024) * 1024
    buf = torch.ones(n_elems, dtype=torch.float32, device=device)
    n_sms = max(1, props.multi_processor_count)
    grid_progs = n_sms * 4
    sink = torch.zeros(grid_progs, dtype=torch.float32, device=device)
    repeat_iters = 16
    block_size = 1024

    warm_stats = stats.model_copy(
        update={
            "flush_llc_cache": False,
            "warmup_iters": min(stats.warmup_iters, 10),
            "min_warmup_ms": min(stats.min_warmup_ms, 40.0),
            "min_measure_iters": min(stats.min_measure_iters, 15),
            "min_measure_ms": min(stats.min_measure_ms, 80.0),
        }
    )
    timing = benchmark_callable(
        lambda: _llc_resident_read_kernel[(grid_progs,)](
            buf,
            sink,
            n_elems,
            REPEAT_ITERS=repeat_iters,
            BLOCK_SIZE=block_size,
            num_warps=8,
        ),
        stats=warm_stats,
        batch_repeats=True,
        device=device,
    )
    if timing.p50_ms <= 0.0:
        return None
    total_gb = (float(n_elems * 4) * repeat_iters) * 1.0e-9
    return total_gb / (timing.p50_ms * 1.0e-3)


def run_triton_sm_clock_probe(device: torch.device) -> tuple[int | None, float | None]:
    """Tier-2 Triton inline-PTX fallback for active SM count & load clock (MHz) on CUDA."""
    if torch.version.cuda is None:
        return None, None

    import triton

    from bench.kernels._triton_kernels import _cuda_sm_clock_probe_kernel

    try:
        props = torch.cuda.get_device_properties(device)
        n_blocks = max(64, props.multi_processor_count * 8)
        sm_out = torch.full((n_blocks,), -1, dtype=torch.int32, device=device)
        mhz_out = torch.zeros((n_blocks,), dtype=torch.float32, device=device)
        with torch.cuda.device(device):
            # Warmup once to compile and ramp GPU clock, then sample.
            _cuda_sm_clock_probe_kernel[(n_blocks,)](sm_out, mhz_out, SPIN_ITERS=4096, num_warps=1)
            _cuda_sm_clock_probe_kernel[(n_blocks,)](sm_out, mhz_out, SPIN_ITERS=16384, num_warps=1)
            torch.cuda.synchronize(device)
        valid_sms = sm_out[sm_out >= 0]
        active_count = int(torch.unique(valid_sms).numel()) if valid_sms.numel() > 0 else None
        valid_mhz = mhz_out[mhz_out > 100.0]
        median_mhz = float(valid_mhz.median().item()) if valid_mhz.numel() > 0 else None
        return active_count, median_mhz
    except (
        ImportError,
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        triton.compiler.errors.CompilationError,
    ):
        return None, None


def run_triton_power_virus_step(
    a_tile: torch.Tensor,
    b_tile: torch.Tensor,
    stream_in: torch.Tensor,
    stream_out: torch.Tensor,
    *,
    dot_repeats: int = 32,
) -> float:
    """Launch one coupled Tensor-Core (`tl.dot`) + HBM-streaming power-virus step; returns FLOPs executed."""
    import triton

    from bench.kernels._triton_kernels import _power_virus_kernel

    block_m = 64
    block_n = 64
    block_k = 64
    n_stream = int(stream_in.numel())
    grid_progs = triton.cdiv(n_stream, block_m * block_n)
    _power_virus_kernel[(grid_progs,)](
        a_tile,
        b_tile,
        stream_in,
        stream_out,
        n_stream,
        K_DIM=block_k,
        DOT_REPEATS=dot_repeats,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    # Each CTA performs dot_repeats of (2 * 64 * 64 * 64) Tensor Core FLOPs + 4096-elem HBM read/write.
    flops_per_cta = float(dot_repeats) * 2.0 * block_m * block_n * block_k
    return float(grid_progs) * flops_per_cta
