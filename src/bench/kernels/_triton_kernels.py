"""GPU-only JIT definitions, loaded when a Triton benchmark runs."""

from __future__ import annotations

import triton
import triton.language as tl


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
    # Unroll the fixed recurrence to avoid a loop-carried MMA barrier on Blackwell.
    for _ in tl.static_range(DOT_REPEATS):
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
