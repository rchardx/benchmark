"""Level 2 (L2) isolated canonical Qwen3-1.7B operator and GEMM-collective overlap benchmarks."""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from bench.config.schemas import (
    DTYPE_EFFECTIVE_BYTES,
    BenchmarkConfig,
    ModelSpec,
    StatisticalRigorConfig,
)
from bench.core.models import (
    DDP_BUCKET_BYTES,
    FSDP_LAYER_BYTES,
    Anomaly,
    AttentionShape,
    CommOverlapRow,
    GemmShape,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    LossShape,
    MLPShape,
    OpBenchRow,
    OpCategory,
    OpShape,
    OptimizerShape,
    TimingSummary,
    TokenShape,
    measured_ceilings,
)
from bench.core.timer import CacheFlusher, RotatingBufferPool, benchmark_callable
from bench.microbench.network.suite import run_local_ranks


def make_adamw(cfg: BenchmarkConfig, parameters: Iterable[torch.Tensor]) -> torch.optim.AdamW:
    """Use the same optimizer implementation for isolated and end-to-end updates."""
    impl = cfg.workload.adamw_impl
    return torch.optim.AdamW(parameters, lr=1e-4, fused=impl == "fused", foreach=impl == "foreach")


def prepare_liger_ops() -> None:
    """Resolve optional implementations before allocating benchmark tensors.

    Liger's lazy discovery logs import exceptions. A buffered log handler can
    keep their tracebacks and the entire first forward pass alive across stages.
    """
    try:
        from liger_kernel.backends import all_impls
    except ImportError:
        # Older Liger releases do not use lazy implementation discovery.
        return
    for op in ("cross_entropy", "fused_linear_cross_entropy", "rope"):
        all_impls(op)


def _free_device_bytes(device: torch.device, l0: L0ProbeResult) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(device)
        return int(free_b)
    return int(l0.cpu.free_ram_bytes)


def _is_dtype_supported(dtype: str, device: torch.device) -> bool:
    """Empirically probe whether `dtype` executes natively on `device`."""
    try:
        if dtype == "fp32":
            a = torch.ones((16, 16), device=device, dtype=torch.float32)
            _ = a @ a
            return True
        if dtype == "fp64":
            a = torch.ones((16, 16), device=device, dtype=torch.float64)
            _ = a @ a
            return True
        if dtype == "tf32":
            if device.type != "cuda" or not torch.cuda.is_available():
                return False
            major, _ = torch.cuda.get_device_capability(device)
            return major >= 8
        if dtype == "bf16":
            if device.type == "cuda" and not torch.cuda.is_bf16_supported():
                return False
            a = torch.ones((16, 16), device=device, dtype=torch.bfloat16)
            _ = a @ a
            return True
        if dtype == "fp16":
            a = torch.ones((16, 16), device=device, dtype=torch.float16)
            _ = a @ a
            return True
        if dtype in {"fp8_e4m3", "fp8_e5m2"}:
            if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
                return False
            fp8_dt = torch.float8_e4m3fn if dtype == "fp8_e4m3" else torch.float8_e5m2
            x = torch.ones((32, 32), device=device, dtype=torch.bfloat16).to(fp8_dt)
            w = torch.ones((32, 32), device=device, dtype=torch.bfloat16).to(fp8_dt).t()
            sa = torch.ones((1, 1), device=device, dtype=torch.float32)
            sb = torch.ones((1, 1), device=device, dtype=torch.float32)
            _ = torch._scaled_mm(x, w, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            return True
        if dtype == "nvfp4":
            if (
                device.type != "cuda"
                or not hasattr(torch, "_scaled_mm")
                or not hasattr(torch, "float4_e2m1fn_x2")
            ):
                return False
            a_u8 = torch.zeros((128, 64), device=device, dtype=torch.uint8).view(
                torch.float4_e2m1fn_x2
            )
            b_u8 = (
                torch.zeros((128, 64), device=device, dtype=torch.uint8)
                .view(torch.float4_e2m1fn_x2)
                .t()
            )
            sa = torch.ones((128, 8), device=device, dtype=torch.float8_e4m3fn)
            sb = torch.ones((128, 8), device=device, dtype=torch.float8_e4m3fn)
            _ = torch._scaled_mm(a_u8, b_u8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            return True
        return False
    except (RuntimeError, NotImplementedError, TypeError, ValueError, AttributeError):
        return False


def _make_op_row(
    *,
    op_name: str,
    category: OpCategory,
    shape: OpShape,
    dtype: str,
    epilogue_dtype: str | None,
    cold_cache: bool,
    flops: float,
    bytes_accessed: float,
    timing: TimingSummary,
    mamf_tflops: float | None,
    emp_bw_gbps: float | None,
    backend_kernel: str,
) -> OpBenchRow:
    p50_s = max(timing.p50_ms * 1e-3, 1e-12)
    achieved_tflops = (flops / p50_s) / 1e12
    achieved_gbps = (bytes_accessed / p50_s) / 1e9
    ai = flops / max(bytes_accessed, 1.0)

    comp_ms: float | None = None
    mem_ms: float | None = None
    if mamf_tflops is not None and mamf_tflops > 0.0:
        comp_ms = (flops / (mamf_tflops * 1e12)) * 1e3
    if emp_bw_gbps is not None and emp_bw_gbps > 0.0:
        mem_ms = (bytes_accessed / (emp_bw_gbps * 1e9)) * 1e3

    l1_bound_ms: float | None = None
    eff_pct: float | None = None
    if category in {"norm_act_rope", "optimizer"} and mem_ms is not None:
        l1_bound_ms = max(mem_ms, comp_ms or 0.0)
    elif comp_ms is not None and mem_ms is not None:
        l1_bound_ms = max(comp_ms, mem_ms)
    elif mem_ms is not None and flops <= bytes_accessed * 4.0:
        l1_bound_ms = mem_ms

    if l1_bound_ms is not None and timing.p50_ms > 0.0:
        eff_pct = (l1_bound_ms / timing.p50_ms) * 100.0

    return OpBenchRow(
        op_name=op_name,
        category=category,
        shape=shape,
        dtype=dtype,
        epilogue_dtype=epilogue_dtype,
        cold_cache=cold_cache,
        flops=flops,
        bytes_accessed=bytes_accessed,
        arithmetic_intensity=ai,
        timing=timing,
        achieved_tflops=achieved_tflops,
        achieved_gbps=achieved_gbps,
        l1_bound_time_ms=l1_bound_ms,
        kernel_efficiency_pct=eff_pct,
        backend_kernel=backend_kernel,
    )


def _benchmark_gemms(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    device: torch.device,
    detected_llc_bytes: int,
    free_bytes: int,
    supported_dtypes: list[str],
    l1: L1MicroResult | None,
    flusher: CacheFlusher | None,
) -> tuple[list[OpBenchRow], list[Anomaly]]:
    rows: list[OpBenchRow] = []
    anomalies: list[Anomaly] = []
    nvfp4_anomaly_emitted = False

    training = model_spec.training_gemms
    gemm_specs = dict(training)
    stats_cfg = cfg.workload.stats
    min_pool_bytes = (
        stats_cfg.min_cold_cache_buffer_mb * 1024**2 if stats_cfg.flush_llc_cache else 0
    )

    stage = cfg.stages.l4_llm
    inference_sizes: set[int] = set()
    if stage.enabled and stage.run_inference and device.type == "cuda":
        inference_sizes.update(p.batch_size for p in stage.infer_decode_points)
        inference_sizes.update(p.batch_size * p.seq_len for p in stage.infer_prefill_points)
        gemm_specs.update({name: (k, n) for name, k, n, _ in model_spec.inference_projections})

    for dtype in supported_dtypes:
        mamf_tf, emp_bw = measured_ceilings(l1, gpu=device.type == "cuda", dtype=dtype)
        b_in = DTYPE_EFFECTIVE_BYTES[dtype]
        b_w = DTYPE_EFFECTIVE_BYTES[dtype]
        epilogue_dt = "fp64" if dtype == "fp64" else model_spec.base_dtype(dtype)
        b_out = DTYPE_EFFECTIVE_BYTES[epilogue_dt]

        inference_rows = sorted({model_spec.inference_gemm_rows(dtype, m) for m in inference_sizes})
        for op_name, (k_dim, n_dim) in gemm_specs.items():
            if dtype == "nvfp4" and (k_dim % 32 != 0 or n_dim % 16 != 0):
                continue

            if (
                dtype == "nvfp4"
                and epilogue_dt == "bf16"
                and op_name == "attn_out"
                and not nvfp4_anomaly_emitted
                and mamf_tf is not None
                and emp_bw is not None
            ):
                nvfp4_ref_ridge = mamf_tf * 1000 / emp_bw
                ai_inf = (2.0 * n_dim * k_dim) / (b_in * k_dim + b_out * n_dim)
                if ai_inf < nvfp4_ref_ridge:
                    anomalies.append(
                        Anomaly(
                            code="NVFP4_EPILOGUE_BOUND",
                            severity="info",
                            target=f"l2_opbench.{op_name}.nvfp4",
                            detail=(
                                f"Unfused BF16 epilogue (2.0 B) caps {op_name} ({k_dim}x{n_dim}) "
                                f"asymptotic AI at {ai_inf:.1f} FLOP/B below NVFP4 ridge "
                                f"{nvfp4_ref_ridge:.1f} FLOP/B."
                            ),
                            remediation=(
                                "Fuse residual/RMSNorm and quantize epilogue output directly to "
                                "NVFP4 (0.5625 B/elem) or retain activations in L2 cache."
                            ),
                        )
                    )
                    nvfp4_anomaly_emitted = True

            # Cap token counts safely to memory budget (especially for 151,936-wide lm_head)
            max_op_bytes = int(free_bytes * 0.28)
            tested_ms: set[int] = set()
            inference = op_name not in training
            sizes = inference_rows if inference else cfg.stages.l2_opbench.token_counts
            for raw_m in sizes:
                est_io_bytes = int(raw_m * (k_dim * 2 + n_dim * b_out) + k_dim * n_dim * 2)
                if est_io_bytes > max_op_bytes:
                    if inference:
                        continue  # A resized M cannot calibrate the requested shape.
                    safe_m = max(
                        128,
                        (
                            (max_op_bytes - int(k_dim * n_dim * 2))
                            // max(1, int(k_dim * 2 + n_dim * b_out))
                        )
                        // 128
                        * 128,
                    )
                    m_dim = min(raw_m, safe_m)
                else:
                    m_dim = raw_m
                if m_dim in tested_ms or m_dim <= 0:
                    continue
                tested_ms.add(m_dim)

                flops = 2.0 * m_dim * n_dim * k_dim
                bytes_accessed = b_in * m_dim * k_dim + b_w * k_dim * n_dim + b_out * m_dim * n_dim

                try:
                    timing, backend_name = _time_single_gemm(
                        m_dim=m_dim,
                        k_dim=k_dim,
                        n_dim=n_dim,
                        dtype=dtype,
                        device=device,
                        stats_cfg=stats_cfg,
                        detected_llc_bytes=detected_llc_bytes,
                        min_pool_bytes=min_pool_bytes,
                        flusher=flusher,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    continue

                rows.append(
                    _make_op_row(
                        op_name=op_name,
                        category="gemm",
                        shape=GemmShape(M=m_dim, K=k_dim, N=n_dim),
                        dtype=dtype,
                        epilogue_dtype=epilogue_dt,
                        cold_cache=stats_cfg.flush_llc_cache,
                        flops=flops,
                        bytes_accessed=bytes_accessed,
                        timing=timing,
                        mamf_tflops=mamf_tf,
                        emp_bw_gbps=emp_bw,
                        backend_kernel=backend_name,
                    )
                )
        if mamf_tf is not None:
            fastest = max((r.achieved_tflops for r in rows if r.dtype == dtype), default=0.0)
            if fastest > mamf_tf * (1 + stats_cfg.target_cv_pct / 100):
                anomalies.append(
                    Anomaly(
                        code="GEMM_EXCEEDS_L1",
                        severity="warning",
                        target=f"l2_opbench.{dtype}",
                        detail=f"{dtype} operator reached {fastest:.2f} TFLOP/s vs L1 {mamf_tf:.2f}.",
                        remediation="Recheck the L1 shape sweep and timing before interpreting utilization.",
                    )
                )
    return rows, anomalies


def _time_single_gemm(
    *,
    m_dim: int,
    k_dim: int,
    n_dim: int,
    dtype: str,
    device: torch.device,
    stats_cfg: StatisticalRigorConfig,
    detected_llc_bytes: int,
    min_pool_bytes: int,
    flusher: CacheFlusher | None,
) -> tuple[TimingSummary, str]:
    if dtype in {"bf16", "fp16", "fp32", "fp64", "tf32"}:
        torch_dt = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
            "fp64": torch.float64,
            "tf32": torch.float32,
        }[dtype]
        x = torch.randn((m_dim, k_dim), device=device, dtype=torch_dt)
        w_proto = torch.randn((n_dim, k_dim), device=device, dtype=torch_dt)
        pool = RotatingBufferPool(w_proto, min_pool_bytes=min_pool_bytes, max_free_fraction=0.22)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = dtype == "tf32"
        try:

            def _run_standard() -> Any:
                w = pool.next()
                return F.linear(x, w)

            summary = benchmark_callable(
                _run_standard,
                stats=stats_cfg,
                device=device,
                detected_llc_bytes=detected_llc_bytes,
                flusher=flusher,
            )
        finally:
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        backend = (
            "aten::linear(cuBLASLt/hipBLASLt)" if device.type == "cuda" else "aten::linear(CPU)"
        )
        del x, w_proto, pool
        return summary, backend

    if dtype in {"fp8_e4m3", "fp8_e5m2"}:
        fp8_dt = torch.float8_e4m3fn if dtype == "fp8_e4m3" else torch.float8_e5m2
        x_fp8 = torch.randn((m_dim, k_dim), device=device, dtype=torch.bfloat16).to(fp8_dt)
        w_proto_row = torch.randn((n_dim, k_dim), device=device, dtype=torch.bfloat16).to(fp8_dt)
        pool = RotatingBufferPool(
            w_proto_row, min_pool_bytes=min_pool_bytes, max_free_fraction=0.22
        )
        sa = torch.ones((1, 1), device=device, dtype=torch.float32)
        sb = torch.ones((1, 1), device=device, dtype=torch.float32)

        def _run_fp8() -> Any:
            w_col = pool.next().t()
            return torch._scaled_mm(x_fp8, w_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)

        summary = benchmark_callable(
            _run_fp8,
            stats=stats_cfg,
            device=device,
            detected_llc_bytes=detected_llc_bytes,
            flusher=flusher,
        )
        del x_fp8, w_proto_row, pool
        return summary, "torch._scaled_mm(fp8->bf16)"

    if dtype == "nvfp4":
        x_u8 = torch.randint(0, 255, (m_dim, k_dim // 2), device=device, dtype=torch.uint8)
        w_u8_proto = torch.randint(0, 255, (n_dim, k_dim // 2), device=device, dtype=torch.uint8)
        pool = RotatingBufferPool(w_u8_proto, min_pool_bytes=min_pool_bytes, max_free_fraction=0.22)

        # Prepacked GEMM: only scale tiles need padding, never the token count.
        # All-one scales are invariant under the 128 x 4 tile permutation.
        def unit_scales(rows: int) -> torch.Tensor:
            tiles = ((rows + 127) // 128) * ((k_dim + 63) // 64)
            return torch.ones(tiles * 512, device=device, dtype=torch.float8_e4m3fn)

        sa, sb = unit_scales(m_dim), unit_scales(n_dim)
        x_fp4 = x_u8.view(torch.float4_e2m1fn_x2)

        def _run_nvfp4() -> Any:
            w_fp4_col = pool.next().view(torch.float4_e2m1fn_x2).t()
            return torch._scaled_mm(
                x_fp4, w_fp4_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16
            )

        summary = benchmark_callable(
            _run_nvfp4,
            stats=stats_cfg,
            device=device,
            detected_llc_bytes=detected_llc_bytes,
            flusher=flusher,
        )
        del x_u8, w_u8_proto, pool
        return summary, "torch._scaled_mm(nvfp4->bf16)"

    raise ValueError(f"Unsupported GEMM dtype: {dtype}")


def _benchmark_sdpa(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    device: torch.device,
    detected_llc_bytes: int,
    free_bytes: int,
    primary_dtype: str,
    l1: L1MicroResult | None,
    flusher: CacheFlusher | None,
) -> list[OpBenchRow]:
    rows: list[OpBenchRow] = []
    a = model_spec.arch
    n_q = a.num_attention_heads
    n_kv = a.num_key_value_heads
    d_h = a.head_dim

    attn_dt_name = primary_dtype if primary_dtype in {"bf16", "fp16", "fp32"} else "bf16"
    if not _is_dtype_supported(attn_dt_name, device):
        attn_dt_name = "fp32"
    torch_dt = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[attn_dt_name]
    b_elem = DTYPE_EFFECTIVE_BYTES[attn_dt_name]
    mamf_tf, emp_bw = measured_ceilings(l1, gpu=device.type == "cuda", dtype=attn_dt_name)
    stats_cfg = cfg.workload.stats

    for seq_len in cfg.stages.l2_opbench.seq_lengths:
        if device.type == "cpu" and seq_len > 2048:
            continue
        batch = 1 if seq_len >= 8192 else max(1, min(4, 8192 // max(seq_len, 1)))
        # Verify Q/K/V/O + backward buffers fit comfortably in memory budget
        qkv_bytes = int(batch * seq_len * d_h * (2 * n_q + 2 * n_kv) * b_elem * 4)
        if qkv_bytes > int(free_bytes * 0.35):
            continue

        shape = AttentionShape(B=batch, S=seq_len, Hq=n_q, Hkv=n_kv, D=d_h)
        q = torch.randn((batch, n_q, seq_len, d_h), device=device, dtype=torch_dt)
        k = torch.randn((batch, n_kv, seq_len, d_h), device=device, dtype=torch_dt)
        v = torch.randn((batch, n_kv, seq_len, d_h), device=device, dtype=torch_dt)

        fwd_fn = partial(
            F.scaled_dot_product_attention,
            q,
            k,
            v,
            is_causal=True,
            enable_gqa=True,
        )

        try:
            fwd_timing = benchmark_callable(
                fwd_fn,
                stats=stats_cfg,
                device=device,
                detected_llc_bytes=detected_llc_bytes,
                flusher=flusher,
            )
            fwd_flops = 2.0 * batch * n_q * d_h * float(seq_len) * float(seq_len)
            fwd_bytes = 2.0 * b_elem * batch * seq_len * d_h * (n_q + n_kv)
            rows.append(
                _make_op_row(
                    op_name="sdpa_causal_fwd",
                    category="attention",
                    shape=shape,
                    dtype=attn_dt_name,
                    epilogue_dtype=attn_dt_name,
                    cold_cache=stats_cfg.flush_llc_cache,
                    flops=fwd_flops,
                    bytes_accessed=fwd_bytes,
                    timing=fwd_timing,
                    mamf_tflops=mamf_tf,
                    emp_bw_gbps=emp_bw,
                    backend_kernel="aten::scaled_dot_product_attention(GQA,causal)",
                )
            )

            q_b = q.detach().clone().requires_grad_(True)
            k_b = k.detach().clone().requires_grad_(True)
            v_b = v.detach().clone().requires_grad_(True)
            dout = torch.randn_like(q_b)

            def _sdpa_bwd_step(
                qt: torch.Tensor,
                kt: torch.Tensor,
                vt: torch.Tensor,
                grad_o: torch.Tensor,
            ) -> None:
                qt.grad = None
                kt.grad = None
                vt.grad = None
                out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=True)
                out.backward(grad_o)

            bwd_timing = benchmark_callable(
                partial(_sdpa_bwd_step, q_b, k_b, v_b, dout),
                stats=stats_cfg,
                device=device,
                detected_llc_bytes=detected_llc_bytes,
                flusher=flusher,
            )
            bwd_flops = 6.0 * batch * n_q * d_h * float(seq_len) * float(seq_len)
            bwd_bytes = 5.0 * b_elem * batch * seq_len * d_h * (n_q + n_kv)
            rows.append(
                _make_op_row(
                    op_name="sdpa_causal_fwdbwd",
                    category="attention",
                    shape=shape,
                    dtype=attn_dt_name,
                    epilogue_dtype=attn_dt_name,
                    cold_cache=stats_cfg.flush_llc_cache,
                    flops=bwd_flops,
                    bytes_accessed=bwd_bytes,
                    timing=bwd_timing,
                    mamf_tflops=mamf_tf,
                    emp_bw_gbps=emp_bw,
                    backend_kernel="aten::scaled_dot_product_attention_fwdbwd(GQA,causal)",
                )
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return rows


def _apply_rotary_aten(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    q_out = (q * cos) + (_rotate_half(q) * sin)
    k_out = (k * cos) + (_rotate_half(k) * sin)
    return q_out, k_out


def _benchmark_non_matmul_ops(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    device: torch.device,
    detected_llc_bytes: int,
    free_bytes: int,
    primary_dtype: str,
    l1: L1MicroResult | None,
    flusher: CacheFlusher | None,
) -> list[OpBenchRow]:
    rows: list[OpBenchRow] = []
    a = model_spec.arch
    op_dt_name = primary_dtype if primary_dtype in {"bf16", "fp16", "fp32"} else "bf16"
    if not _is_dtype_supported(op_dt_name, device):
        op_dt_name = "fp32"
    torch_dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[op_dt_name]
    b_elem = DTYPE_EFFECTIVE_BYTES[op_dt_name]
    mamf_tf, emp_bw = measured_ceilings(l1, gpu=device.type == "cuda", dtype=op_dt_name)
    stats_cfg = cfg.workload.stats

    # Pick representative token count safely within budget
    rep_tokens = sorted(cfg.stages.l2_opbench.token_counts)[
        len(cfg.stages.l2_opbench.token_counts) // 2
    ]
    max_tok_for_mem = max(256, int((free_bytes * 0.15) // max(1, int(a.intermediate_size * 12))))
    m_tok = min(rep_tokens, max_tok_for_mem)

    use_liger = bool(cfg.workload.use_liger_kernel and device.type == "cuda")
    liger_rms_cls: Any = None
    liger_swiglu_cls: Any = None
    liger_flce_cls: Any = None
    liger_ce_cls: Any = None
    liger_rope_fn: Any = None
    if use_liger:
        try:
            from liger_kernel.ops.rope import LigerRopeFunction
            from liger_kernel.transformers import (
                LigerCrossEntropyLoss,
                LigerFusedLinearCrossEntropyLoss,
                LigerRMSNorm,
                LigerSwiGLUMLP,
            )

            liger_rms_cls = LigerRMSNorm
            liger_swiglu_cls = LigerSwiGLUMLP
            liger_flce_cls = LigerFusedLinearCrossEntropyLoss
            liger_ce_cls = LigerCrossEntropyLoss
            liger_rope_fn = LigerRopeFunction
        except ImportError:
            use_liger = False

    # 1. RMSNorm
    if liger_rms_cls is not None:
        rms_mod = liger_rms_cls(a.hidden_size, eps=a.rms_norm_eps, in_place=False).to(
            device=device, dtype=torch_dt
        )
        rms_backend = "liger_kernel::LigerRMSNorm"
    else:
        rms_mod = torch.nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps).to(
            device=device, dtype=torch_dt
        )
        rms_backend = "torch.nn.RMSNorm"
    x_rms = torch.randn((m_tok, a.hidden_size), device=device, dtype=torch_dt)
    rms_timing = benchmark_callable(
        partial(rms_mod, x_rms),
        stats=stats_cfg,
        device=device,
        detected_llc_bytes=detected_llc_bytes,
        flusher=flusher,
    )
    rows.append(
        _make_op_row(
            op_name="rmsnorm",
            category="norm_act_rope",
            shape=TokenShape(M=m_tok, D=a.hidden_size),
            dtype=op_dt_name,
            epilogue_dtype=op_dt_name,
            cold_cache=stats_cfg.flush_llc_cache,
            flops=4.0 * m_tok * a.hidden_size,
            bytes_accessed=2.0 * b_elem * m_tok * a.hidden_size + b_elem * a.hidden_size,
            timing=rms_timing,
            mamf_tflops=mamf_tf,
            emp_bw_gbps=emp_bw,
            backend_kernel=rms_backend,
        )
    )

    # 2. QK-Norm + RoPE (Qwen3 per-head RMSNorm on Q and K followed by rotary embedding)
    seq_rope = min(m_tok, 2048) if m_tok >= 2048 else m_tok
    batch_rope = max(1, m_tok // max(seq_rope, 1))
    m_rope = batch_rope * seq_rope
    if liger_rms_cls is not None:
        q_norm = liger_rms_cls(a.head_dim, eps=a.rms_norm_eps, in_place=False).to(
            device=device, dtype=torch_dt
        )
        k_norm = liger_rms_cls(a.head_dim, eps=a.rms_norm_eps, in_place=False).to(
            device=device, dtype=torch_dt
        )
    else:
        q_norm = torch.nn.RMSNorm(a.head_dim, eps=a.rms_norm_eps).to(device=device, dtype=torch_dt)
        k_norm = torch.nn.RMSNorm(a.head_dim, eps=a.rms_norm_eps).to(device=device, dtype=torch_dt)

    q_t = torch.randn(
        (batch_rope, a.num_attention_heads, seq_rope, a.head_dim), device=device, dtype=torch_dt
    )
    k_t = torch.randn(
        (batch_rope, a.num_key_value_heads, seq_rope, a.head_dim), device=device, dtype=torch_dt
    )
    cos = torch.ones((1, seq_rope, a.head_dim), device=device, dtype=torch_dt)
    sin = torch.zeros((1, seq_rope, a.head_dim), device=device, dtype=torch_dt)
    cos_4d = cos.unsqueeze(1)
    sin_4d = sin.unsqueeze(1)

    if liger_rope_fn is not None:
        qk_backend = "liger_kernel::LigerRMSNorm+LigerRopeFunction"

        def _liger_qk_rope(
            qn_mod: Any,
            kn_mod: Any,
            qt: torch.Tensor,
            kt: torch.Tensor,
            c_t: torch.Tensor,
            s_t: torch.Tensor,
            rope_op: Any,
        ) -> Any:
            return rope_op.apply(qn_mod(qt), kn_mod(kt), c_t, s_t)

        qk_fn: Callable[[], Any] = partial(
            _liger_qk_rope, q_norm, k_norm, q_t, k_t, cos, sin, liger_rope_fn
        )
    else:
        qk_backend = "aten::RMSNorm+RoPE"

        def _aten_qk_rope(
            qn_mod: Any,
            kn_mod: Any,
            qt: torch.Tensor,
            kt: torch.Tensor,
            c4: torch.Tensor,
            s4: torch.Tensor,
        ) -> Any:
            return _apply_rotary_aten(qn_mod(qt), kn_mod(kt), c4, s4)

        qk_fn = partial(_aten_qk_rope, q_norm, k_norm, q_t, k_t, cos_4d, sin_4d)

    qk_timing = benchmark_callable(
        qk_fn,
        stats=stats_cfg,
        device=device,
        detected_llc_bytes=detected_llc_bytes,
        flusher=flusher,
    )
    qk_elems = m_rope * a.head_dim * (a.num_attention_heads + a.num_key_value_heads)
    rows.append(
        _make_op_row(
            op_name="qk_norm_rope",
            category="norm_act_rope",
            shape=AttentionShape(
                B=batch_rope,
                S=seq_rope,
                Hq=a.num_attention_heads,
                Hkv=a.num_key_value_heads,
                D=a.head_dim,
            ),
            dtype=op_dt_name,
            epilogue_dtype=op_dt_name,
            cold_cache=stats_cfg.flush_llc_cache,
            flops=10.0 * qk_elems,
            bytes_accessed=4.0 * b_elem * qk_elems,
            timing=qk_timing,
            mamf_tflops=mamf_tf,
            emp_bw_gbps=emp_bw,
            backend_kernel=qk_backend,
        )
    )

    # 3. LigerSwiGLUMLP (or ATen SwiGLU MLP fallback)
    m_mlp = min(m_tok, 4096)
    x_mlp = torch.randn((1, m_mlp, a.hidden_size), device=device, dtype=torch_dt)
    if liger_swiglu_cls is not None:
        hf_cfg = model_spec.to_hf_config()
        mlp_mod: Any = liger_swiglu_cls(hf_cfg).to(device=device, dtype=torch_dt).eval()
        mlp_backend = "liger_kernel::LigerSwiGLUMLP"
    else:
        gate_w = torch.randn((a.intermediate_size, a.hidden_size), device=device, dtype=torch_dt)
        up_w = torch.randn((a.intermediate_size, a.hidden_size), device=device, dtype=torch_dt)
        down_w = torch.randn((a.hidden_size, a.intermediate_size), device=device, dtype=torch_dt)

        def _aten_mlp(
            gw: torch.Tensor, uw: torch.Tensor, dw: torch.Tensor, inp: torch.Tensor
        ) -> torch.Tensor:
            return F.linear(F.silu(F.linear(inp, gw)) * F.linear(inp, uw), dw)

        mlp_mod = partial(_aten_mlp, gate_w, up_w, down_w)
        mlp_backend = "aten::SwiGLUMLP"

    with torch.no_grad():
        swiglu_timing = benchmark_callable(
            partial(mlp_mod, x_mlp),
            stats=stats_cfg,
            device=device,
            detected_llc_bytes=detected_llc_bytes,
            flusher=flusher,
        )
    swiglu_flops = (
        6.0 * m_mlp * a.hidden_size * a.intermediate_size + 4.0 * m_mlp * a.intermediate_size
    )
    swiglu_bytes = b_elem * (
        3.0 * a.hidden_size * a.intermediate_size
        + 2.0 * m_mlp * a.hidden_size
        + 3.0 * m_mlp * a.intermediate_size
    )
    rows.append(
        _make_op_row(
            op_name="swiglu_mlp",
            category="norm_act_rope",
            shape=MLPShape(M=m_mlp, D=a.hidden_size, Dff=a.intermediate_size),
            dtype=op_dt_name,
            epilogue_dtype=op_dt_name,
            cold_cache=stats_cfg.flush_llc_cache,
            flops=swiglu_flops,
            bytes_accessed=swiglu_bytes,
            timing=swiglu_timing,
            mamf_tflops=mamf_tf,
            emp_bw_gbps=emp_bw,
            backend_kernel=mlp_backend,
        )
    )

    # 4. Linear + Cross-Entropy (fwd + bwd, 128-aligned M; FLCE for M >= 8192, LigerCE for M < 8192)
    raw_ce_tok = max(
        128,
        min(
            m_tok,
            16384 if liger_flce_cls is not None else 1024,
            int((free_bytes * 0.12) // max(1, a.vocab_size * 4)),
        ),
    )
    max_ce_tok = max(128, (raw_ce_tok // 128) * 128)
    h_ce = torch.randn(
        (max_ce_tok, a.hidden_size), device=device, dtype=torch_dt, requires_grad=True
    )
    w_ce = torch.randn(
        (a.vocab_size, a.hidden_size), device=device, dtype=torch_dt, requires_grad=True
    )
    target_ce = torch.randint(0, a.vocab_size, (max_ce_tok,), device=device, dtype=torch.long)

    if liger_flce_cls is not None and max_ce_tok >= 8192:
        flce_mod = liger_flce_cls()
        ce_backend = "liger_kernel::LigerFusedLinearCrossEntropyLoss"

        def _liger_flce_step(
            loss_mod: Any, ht: torch.Tensor, wt: torch.Tensor, tgt: torch.Tensor
        ) -> None:
            ht.grad = None
            wt.grad = None
            loss = loss_mod(wt, ht, tgt)
            loss.backward()

        ce_fn: Callable[[], None] = partial(_liger_flce_step, flce_mod, h_ce, w_ce, target_ce)
        ce_bytes = (
            b_elem * (2.0 * max_ce_tok * a.hidden_size + 2.0 * a.vocab_size * a.hidden_size)
            + 8.0 * max_ce_tok
        )
    elif liger_ce_cls is not None:
        ce_mod = liger_ce_cls()
        ce_backend = "aten::linear+liger_kernel::LigerCrossEntropyLoss"

        def _liger_ce_step(
            loss_mod: Any, ht: torch.Tensor, wt: torch.Tensor, tgt: torch.Tensor
        ) -> None:
            ht.grad = None
            wt.grad = None
            logits = F.linear(ht, wt)
            loss = loss_mod(logits, tgt)
            loss.backward()

        ce_fn = partial(_liger_ce_step, ce_mod, h_ce, w_ce, target_ce)
        ce_bytes = (
            b_elem
            * (
                2.0 * max_ce_tok * a.hidden_size
                + 2.0 * a.vocab_size * a.hidden_size
                + 3.0 * max_ce_tok * a.vocab_size
            )
            + 8.0 * max_ce_tok
        )
    else:
        ce_backend = "aten::chunked_linear_cross_entropy"

        def _aten_ce_step(
            ht: torch.Tensor, wt: torch.Tensor, tgt: torch.Tensor, n_tok: int
        ) -> None:
            ht.grad = None
            wt.grad = None
            chunk = 256
            total_loss = torch.zeros((), device=ht.device, dtype=torch.float32)
            n_chunks = math.ceil(n_tok / chunk)
            for start in range(0, n_tok, chunk):
                end = min(n_tok, start + chunk)
                logits = F.linear(ht[start:end], wt).float()
                total_loss = total_loss + F.cross_entropy(logits, tgt[start:end]) / n_chunks
            total_loss.backward()

        ce_fn = partial(_aten_ce_step, h_ce, w_ce, target_ce, max_ce_tok)
        ce_bytes = (
            b_elem * (2.0 * max_ce_tok * a.hidden_size + 2.0 * a.vocab_size * a.hidden_size)
            + 8.0 * max_ce_tok * a.vocab_size
        )

    ce_timing = benchmark_callable(
        ce_fn,
        stats=stats_cfg,
        device=device,
        detected_llc_bytes=detected_llc_bytes,
        flusher=flusher,
    )
    rows.append(
        _make_op_row(
            op_name="fused_linear_cross_entropy",
            category="loss",
            shape=LossShape(M=max_ce_tok, D=a.hidden_size, V=a.vocab_size),
            dtype=op_dt_name,
            epilogue_dtype="fp32",
            cold_cache=stats_cfg.flush_llc_cache,
            flops=6.0 * max_ce_tok * a.hidden_size * a.vocab_size,
            bytes_accessed=ce_bytes,
            timing=ce_timing,
            mamf_tflops=mamf_tf,
            emp_bw_gbps=emp_bw,
            backend_kernel=ce_backend,
        )
    )

    # 5. Fused AdamW Optimizer Step
    max_opt_params = min(
        model_spec.per_layer_linear_params,
        max(65536, int((free_bytes * 0.12) // 24)),
    )
    opt_dt = torch_dt
    opt_param = torch.nn.Parameter(torch.randn((max_opt_params,), device=device, dtype=opt_dt))
    opt_param.grad = torch.randn((max_opt_params,), device=device, dtype=opt_dt)
    adamw = make_adamw(cfg, [opt_param])
    # Materialize state tensors outside timed region
    adamw.step()

    opt_timing = benchmark_callable(
        adamw.step,
        stats=stats_cfg,
        device=device,
        detected_llc_bytes=detected_llc_bytes,
        flusher=flusher,
    )
    opt_bytes = model_spec.adamw_bytes_per_param(op_dt_name) * max_opt_params
    rows.append(
        _make_op_row(
            op_name="adamw_step",
            category="optimizer",
            shape=OptimizerShape(N_params=max_opt_params),
            dtype=op_dt_name,
            epilogue_dtype=op_dt_name,
            cold_cache=stats_cfg.flush_llc_cache,
            flops=12.0 * max_opt_params,
            bytes_accessed=opt_bytes,
            timing=opt_timing,
            mamf_tflops=mamf_tf,
            emp_bw_gbps=emp_bw,
            backend_kernel=f"torch.optim.AdamW({cfg.workload.adamw_impl})",
        )
    )
    del opt_param, adamw
    return rows


def measure_stream_overlap(
    gemm_fn: Callable[[], Any],
    comm_fn: Callable[[], Any],
    *,
    device: str | torch.device = "cpu",
    ranks: int | None = None,
    label: str = "gemm_x_collective",
    gemm_shape: GemmShape | None = None,
    collective: str = "all_reduce",
    msg_size_bytes: int = DDP_BUCKET_BYTES,
    warmup_iters: int = 5,
    measure_iters: int = 20,
) -> CommOverlapRow:
    """Measure solo GEMM, solo communication, and concurrent stream overlap efficiency & contention."""
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        comp_stream = torch.cuda.Stream(device=dev)
        comm_stream = torch.cuda.Stream(device=dev)

        def _time_on_streams(mode: str) -> float:
            torch.cuda.synchronize(dev)
            for _ in range(warmup_iters):
                if mode in {"gemm", "both"}:
                    with torch.cuda.stream(comp_stream):
                        gemm_fn()
                if mode in {"comm", "both"}:
                    with torch.cuda.stream(comm_stream):
                        comm_fn()
                comp_stream.synchronize()
                comm_stream.synchronize()

            samples: list[float] = []
            for _ in range(measure_iters):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_comp = torch.cuda.Event(enable_timing=True)
                end_comm = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(dev)
                start_ev.record(torch.cuda.current_stream(dev))
                comp_stream.wait_event(start_ev)
                comm_stream.wait_event(start_ev)
                if mode in {"gemm", "both"}:
                    with torch.cuda.stream(comp_stream):
                        gemm_fn()
                end_comp.record(comp_stream)
                if mode in {"comm", "both"}:
                    with torch.cuda.stream(comm_stream):
                        comm_fn()
                end_comm.record(comm_stream)
                comp_stream.synchronize()
                comm_stream.synchronize()
                dt = max(
                    float(start_ev.elapsed_time(end_comp)),
                    float(start_ev.elapsed_time(end_comm)),
                )
                samples.append(dt)
            if ranks is not None:
                # Each sample is bounded by the slowest rank, as in L1 and L4.
                times = torch.tensor(samples, device=dev, dtype=torch.float64)
                dist.all_reduce(times, op=dist.ReduceOp.MAX)
                samples = times.tolist()
            return TimingSummary.from_samples_ms(samples).p50_ms

        gemm_ms = _time_on_streams("gemm")
        comm_ms = _time_on_streams("comm")
        conc_ms = _time_on_streams("both")
    else:
        for _ in range(warmup_iters):
            gemm_fn()
            comm_fn()

        gemm_samples: list[float] = []
        comm_samples: list[float] = []
        conc_samples: list[float] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(measure_iters):
                t0 = time.perf_counter_ns()
                gemm_fn()
                gemm_samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)

                t0 = time.perf_counter_ns()
                comm_fn()
                comm_samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)

                t0 = time.perf_counter_ns()
                f1 = pool.submit(gemm_fn)
                f2 = pool.submit(comm_fn)
                f1.result()
                f2.result()
                conc_samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        gemm_ms = TimingSummary.from_samples_ms(gemm_samples).p50_ms
        comm_ms = TimingSummary.from_samples_ms(comm_samples).p50_ms
        conc_ms = TimingSummary.from_samples_ms(conc_samples).p50_ms

    serial_ms = gemm_ms + comm_ms
    min_solo = max(min(gemm_ms, comm_ms), 1e-9)
    overlap_eff = max(0.0, min(100.0, ((serial_ms - conc_ms) / min_solo) * 100.0))
    # Incomplete overlap already accounts for time up to the serial baseline.
    contention_pct = max(0.0, conc_ms - serial_ms) / max(comm_ms, 1e-9) * 100.0

    return CommOverlapRow(
        ranks=ranks,
        label=label,
        gemm_shape=gemm_shape,
        collective=collective,
        msg_size_bytes=msg_size_bytes,
        gemm_alone_ms=gemm_ms,
        comm_alone_ms=comm_ms,
        serial_sum_ms=serial_ms,
        concurrent_ms=conc_ms,
        overlap_efficiency_pct=overlap_eff,
        sm_contention_slowdown_pct=contention_pct,
    )


def _measure_overlaps(
    device: torch.device, *, cfg: BenchmarkConfig, model_spec: ModelSpec
) -> list[CommOverlapRow]:
    """Measure the configured BF16 payloads on the local rank's device."""
    world_size = dist.get_world_size()
    a = model_spec.arch
    m = 8192
    x = torch.randn((m, a.hidden_size), device=device, dtype=torch.bfloat16)
    w = torch.randn((a.intermediate_size, a.hidden_size), device=device, dtype=torch.bfloat16)
    gemm = partial(F.linear, x, w)
    results = []
    for size in cfg.stages.l2_opbench.overlap_msg_sizes_bytes:
        # The FSDP layer needs both directions. Other sizes probe AllReduce.
        elems = size // torch.bfloat16.itemsize
        if size == FSDP_LAYER_BYTES:
            elems -= elems % world_size
            buf = torch.zeros(elems, device=device, dtype=torch.bfloat16)
            shard = torch.zeros(elems // world_size, device=device, dtype=torch.bfloat16)
            operations = {
                "all_gather": partial(dist.all_gather_into_tensor, buf, shard),
                "reduce_scatter": partial(dist.reduce_scatter_tensor, shard, buf),
            }
        else:
            buf = torch.zeros(elems, device=device, dtype=torch.bfloat16)
            operations = {"all_reduce": partial(dist.all_reduce, buf)}

        for name, operation in operations.items():
            results.append(
                measure_stream_overlap(
                    gemm,
                    operation,
                    device=device,
                    ranks=world_size,
                    label=f"{name}_{buf.nbytes}B",
                    gemm_shape=GemmShape(M=m, K=a.hidden_size, N=a.intermediate_size),
                    collective=name,
                    msg_size_bytes=buf.nbytes,
                    warmup_iters=min(5, cfg.workload.stats.warmup_iters),
                    measure_iters=min(20, cfg.workload.stats.min_measure_iters),
                )
            )
    return results


def _benchmark_multi_gpu_overlaps(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    device: torch.device,
    l0: L0ProbeResult,
) -> list[CommOverlapRow]:
    stage = cfg.stages.l2_opbench
    if not stage.run_comm_overlap or not stage.overlap_msg_sizes_bytes or device.type != "cuda":
        return []
    if not dist.is_available() or not dist.is_nccl_available():
        return []
    world_size = min(len(l0.gpus), torch.cuda.device_count())
    if world_size < 2:
        return []
    measure = partial(_measure_overlaps, cfg=cfg, model_spec=model_spec)
    if dist.is_initialized():
        if dist.get_backend() != "nccl" or dist.get_world_size() != world_size:
            return []
        return measure(torch.device("cuda", torch.cuda.current_device()))
    return run_local_ranks(
        measure, world_size=world_size, backend="nccl", extra_env=cfg.execution.inject_comm_env
    )


def run_l2_opbench(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None = None,
) -> tuple[L2OpResult, list[Anomaly]]:
    """Execute L2 isolated Qwen3-1.7B operator benchmarks and GEMM-collective overlap checks."""
    if not cfg.stages.l2_opbench.enabled:
        return L2OpResult(model_id=model_spec.model_id), []

    cfg.enforce_offline_env()
    use_gpu = bool(l0.gpus and torch.cuda.is_available())
    if use_gpu and cfg.workload.use_liger_kernel:
        prepare_liger_ops()
    device = torch.device("cuda:0" if use_gpu else "cpu")
    detected_llc = int(l0.gpus[0].l2_or_llc_bytes) if use_gpu else int(l0.cpu.l3_cache_bytes or 0)
    free_bytes = _free_device_bytes(device, l0)

    supported_dtypes: list[str] = [
        str(dt) for dt in cfg.workload.dtypes if _is_dtype_supported(dt, device)
    ]
    if not supported_dtypes:
        fallback_dt = "bf16" if _is_dtype_supported("bf16", device) else "fp32"
        supported_dtypes = [fallback_dt]

    flusher: CacheFlusher | None = None
    if cfg.workload.stats.flush_llc_cache:
        flusher = CacheFlusher(
            device=device,
            min_buffer_mb=cfg.workload.stats.min_cold_cache_buffer_mb,
            llc_multiplier=cfg.workload.stats.cold_cache_llc_multiplier,
            detected_llc_bytes=detected_llc,
        )

    gemm_rows, anomalies = _benchmark_gemms(
        cfg=cfg,
        model_spec=model_spec,
        device=device,
        detected_llc_bytes=detected_llc,
        free_bytes=free_bytes,
        supported_dtypes=supported_dtypes,
        l1=l1,
        flusher=flusher,
    )

    primary_dt = supported_dtypes[0]
    attn_rows = _benchmark_sdpa(
        cfg=cfg,
        model_spec=model_spec,
        device=device,
        detected_llc_bytes=detected_llc,
        free_bytes=free_bytes,
        primary_dtype=primary_dt,
        l1=l1,
        flusher=flusher,
    )
    non_matmul_rows = _benchmark_non_matmul_ops(
        cfg=cfg,
        model_spec=model_spec,
        device=device,
        detected_llc_bytes=detected_llc,
        free_bytes=free_bytes,
        primary_dtype=primary_dt,
        l1=l1,
        flusher=flusher,
    )
    del flusher
    if use_gpu:
        gc.collect()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()

    overlap_rows = _benchmark_multi_gpu_overlaps(
        cfg=cfg,
        model_spec=model_spec,
        device=device,
        l0=l0,
    )

    ops = [*gemm_rows, *attn_rows, *non_matmul_rows]
    stats = cfg.workload.stats
    failed = [r for r in ops if not r.timing.meets_requirements(stats)]
    if failed:
        spreads = [s for r in failed if (s := r.timing.cold_p50_spread_pct) is not None]
        repeat_detail = ""
        if spreads:
            close = sum(s <= stats.target_cv_pct for s in spreads)
            repeat_detail = (
                f"{close}/{len(spreads)} repeated operators had p50 spread "
                f"within {stats.target_cv_pct:g}%. "
            )
        short = sum(r.timing.measured_ms < stats.min_measure_ms for r in failed)
        noisy = sum(r.timing.cv_pct > stats.target_cv_pct for r in failed)
        anomalies.append(
            Anomaly(
                code="L2_TIMING_UNCONVERGED",
                severity="info",
                target="l2_opbench.ops",
                detail=(
                    f"{len(failed)}/{len(ops)} operators missed sampling requirements; "
                    f"{short} below {stats.min_measure_ms:g} ms, {noisy} above {stats.target_cv_pct:g}% CV. "
                    f"{repeat_detail}Operator-based predictions are estimates."
                ),
                remediation=(
                    "Raise max_cold_gpu_iters for short cold GPU trials. For high CV compare p50, p99 "
                    "and max across independent runs; a longer trial need not reduce variability."
                ),
            )
        )

    return (
        L2OpResult(
            model_id=model_spec.model_id,
            ops=ops,
            comm_overlaps=overlap_rows,
        ),
        anomalies,
    )
