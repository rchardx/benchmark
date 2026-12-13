"""Tier-2 vendor-portable Triton GPU microkernels: BabelStream, LLC bandwidth, SM/clock probe, and coupled power-virus."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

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


@triton.jit
def _babel_copy_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    val = tl.load(src_ptr + offs, mask=mask, eviction_policy="evict_first")
    tl.store(dst_ptr + offs, val, mask=mask, cache_modifier=".cs")


@triton.jit
def _babel_scale_kernel(
    src_ptr,
    dst_ptr,
    scalar,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    val = tl.load(src_ptr + offs, mask=mask, eviction_policy="evict_first")
    tl.store(dst_ptr + offs, val * scalar, mask=mask, cache_modifier=".cs")


@triton.jit
def _babel_add_kernel(
    a_ptr,
    b_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    va = tl.load(a_ptr + offs, mask=mask, eviction_policy="evict_first")
    vb = tl.load(b_ptr + offs, mask=mask, eviction_policy="evict_first")
    tl.store(dst_ptr + offs, va + vb, mask=mask, cache_modifier=".cs")


@triton.jit
def _babel_triad_kernel(
    b_ptr,
    c_ptr,
    a_ptr,
    scalar,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vb = tl.load(b_ptr + offs, mask=mask, eviction_policy="evict_first")
    vc = tl.load(c_ptr + offs, mask=mask, eviction_policy="evict_first")
    tl.store(a_ptr + offs, vb + scalar * vc, mask=mask, cache_modifier=".cs")


@triton.jit
def _llc_resident_read_kernel(
    buf_ptr,
    sink_ptr,
    n_elements,
    REPEAT_ITERS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    stride = num_progs * BLOCK_SIZE
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for _ in range(REPEAT_ITERS):
        base_idx = pid * BLOCK_SIZE
        while base_idx < n_elements:
            offs = base_idx + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            acc += tl.load(buf_ptr + offs, mask=mask, other=0.0, cache_modifier=".ca")
            base_idx += stride

    # Conditional store prevents dead-code elimination without polluting write bandwidth.
    reduced = tl.sum(acc, axis=0)
    if reduced > 1.0e34:
        tl.store(sink_ptr + pid, reduced)


@triton.jit
def _cuda_sm_clock_probe_kernel(
    sm_out_ptr,
    mhz_out_ptr,
    SPIN_ITERS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    lanes = tl.arange(0, 32)
    seed = pid + lanes

    smid = tl.inline_asm_elementwise(
        asm="mov.u32 $0, %smid;",
        constraints="=r,r",
        args=[seed],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    t0 = tl.inline_asm_elementwise(
        asm="mov.u64 $0, %globaltimer;",
        constraints="=l,r",
        args=[smid],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )
    c0 = tl.inline_asm_elementwise(
        asm="mov.u64 $0, %clock64;",
        constraints="=l,l",
        args=[t0],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )

    acc = tl.cast(seed, tl.float32) * 0.0001 + 1.0001
    for _ in range(SPIN_ITERS):
        acc = acc * 1.00001 + 0.00001
        acc = acc * 0.99999 + 0.00001

    c1 = tl.inline_asm_elementwise(
        asm="mov.u64 $0, %clock64;",
        constraints="=l,f",
        args=[acc],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )
    t1 = tl.inline_asm_elementwise(
        asm="mov.u64 $0, %globaltimer;",
        constraints="=l,l",
        args=[c1],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )

    lane0 = lanes == 0
    tl.store(sm_out_ptr + pid + lanes, smid, mask=lane0)
    dt_ns = tl.maximum(t1 - t0, 1)
    dc = tl.maximum(c1 - c0, 0)
    guard = tl.where(acc > 1.0e30, 0.0001, 0.0)
    mhz = (tl.cast(dc, tl.float32) * 1000.0 / tl.cast(dt_ns, tl.float32)) + guard
    tl.store(mhz_out_ptr + pid + lanes, mhz, mask=lane0)


@triton.jit
def _power_virus_kernel(
    a_ptr,
    b_ptr,
    stream_in_ptr,
    stream_out_ptr,
    n_stream,
    K_DIM: tl.constexpr,
    DOT_REPEATS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Simultaneously stress Tensor/Matrix Cores (tl.dot) and HBM3e/GDDR7 memory PHYs."""
    pid = tl.program_id(axis=0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_tile_ptrs = a_ptr + (offs_m[:, None] * K_DIM + offs_k[None, :])
    b_tile_ptrs = b_ptr + (offs_k[:, None] * BLOCK_N + offs_n[None, :])
    a_tile = tl.load(a_tile_ptrs)
    b_tile = tl.load(b_tile_ptrs)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(DOT_REPEATS):
        acc = tl.dot(a_tile, b_tile, acc)

    # Stream through large HBM array simultaneously and fold deterministic dot checksum in.
    flat_offs = pid * (BLOCK_M * BLOCK_N) + tl.arange(0, BLOCK_M * BLOCK_N)
    mask = flat_offs < n_stream
    hbm_val = tl.load(
        stream_in_ptr + flat_offs, mask=mask, other=0.0, eviction_policy="evict_first"
    )
    flat_acc = tl.reshape(acc, (BLOCK_M * BLOCK_N,))
    out_val = hbm_val * 0.5 + flat_acc * (1.0 / (DOT_REPEATS * BLOCK_K))
    tl.store(stream_out_ptr + flat_offs, out_val, mask=mask)


def run_triton_babelstream(
    *,
    device: torch.device,
    stats: StatisticalRigorConfig,
    detected_llc_bytes: int = 0,
    target_array_bytes: int | None = None,
) -> BabelStreamRates:
    """Measure cold-HBM BabelStream Copy/Scale/Add/Triad bandwidth in GB/s."""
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
    if torch.version.hip is not None:
        return None, None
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
