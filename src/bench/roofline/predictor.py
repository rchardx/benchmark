"""Level 3 (L3) Empirical Roofline engine, bottom-up L1/L2 predictor, and 6-bucket waterfall."""

from __future__ import annotations

import re
from typing import Literal

from bench.config.schemas import (
    DTYPE_EFFECTIVE_BYTES,
    BenchmarkConfig,
    InferDecodePointSpec,
    InferPrefillPointSpec,
    ModelSpec,
)
from bench.core.models import (
    DDP_BUCKET_BYTES,
    FSDP_LAYER_BYTES,
    Anomaly,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L3RooflineResult,
    L4LLMResult,
    OpBenchRow,
    PredictedWorkloadPoint,
    RidgePoint,
    WaterfallBuckets,
    estimate_dp_communication,
    inference_key,
    measured_ceilings,
)

_M_RE = re.compile(r"M=(\d+)")
_B_RE = re.compile(r"B=(\d+)")
_S_RE = re.compile(r"S=(\d+)")
_NP_RE = re.compile(r"N_params=(\d+)")


def _parse_int(pattern: re.Pattern[str], text: str, default: int = 1) -> int:
    m = pattern.search(text)
    return int(m.group(1)) if m else default


def _build_ridge_points(
    l0: L0ProbeResult,
    l1: L1MicroResult | None,
) -> tuple[dict[str, RidgePoint], float, float]:
    """Use the same L1 measurements as L2 and L4; an L2 outlier is not a new L1."""
    gpu = bool(l0.gpus)
    if l1 is None or (gpu and l1.gpu is None):
        return {}, 0.0, 0.0
    spec = l0.gpus[0] if gpu else l0.cpu
    if gpu:
        assert l1.gpu is not None
        dtypes = l1.gpu.mamf_tflops
        eager_us = l1.gpu.eager_launch_latency_us or 0.0
        graph_us = l1.gpu.graph_launch_latency_us or 0.0
    else:
        dtypes = l1.cpu.compute_tflops
        eager_us = l1.cpu.eager_dispatch_latency_us or 0.0
        graph_us = l1.cpu.graph_launch_latency_us or 0.0

    spec_bw = spec.derived_mem_bw_spec_gbps
    by_dtype: dict[str, RidgePoint] = {}
    for dt in dtypes:
        tf, bw = measured_ceilings(l1, gpu=gpu, dtype=dt)
        if tf is None or bw is None:
            continue
        spec_tf = spec.derived_dense_tflops_spec.get(dt)
        by_dtype[dt] = RidgePoint(
            dtype=dt,
            spec_peak_tflops=spec_tf,
            spec_bw_gbps=spec_bw,
            spec_ridge_flop_per_byte=spec_tf * 1000 / spec_bw if spec_tf and spec_bw else None,
            empirical_mamf_tflops=tf,
            empirical_bw_gbps=bw,
            empirical_ridge_flop_per_byte=tf * 1000 / bw,
        )
    return by_dtype, eager_us * 1e-3, graph_us * 1e-3


def _closest_op_row(
    ops: list[OpBenchRow],
    *,
    op_name: str,
    dtype: str | None = None,
    target_m: int | None = None,
    target_s: int | None = None,
) -> OpBenchRow | None:
    candidates = [r for r in ops if r.op_name == op_name and (dtype is None or r.dtype == dtype)]
    if not candidates:
        return None
    if target_m is not None:
        return min(
            candidates,
            key=lambda r: abs(_parse_int(_M_RE, r.shape_desc, target_m) - target_m),
        )
    if target_s is not None:
        return min(
            candidates,
            key=lambda r: abs(_parse_int(_S_RE, r.shape_desc, target_s) - target_s),
        )
    return candidates[0]


def _spec_floor_ms(rp: RidgePoint, flops: float, traffic: float) -> float | None:
    if not rp.spec_peak_tflops or not rp.spec_bw_gbps:
        return None
    return max(flops / (rp.spec_peak_tflops * 1e9), traffic / (rp.spec_bw_gbps * 1e6))


def _estimate_train_l2_components_ms(
    *,
    model_spec: ModelSpec,
    dtype: str,
    micro_batch_size: int,
    seq_len: int,
    grad_accum_steps: int,
    rp: RidgePoint,
    l2: L2OpResult | None,
) -> tuple[float | None, float, float, float]:
    """Return L0 and L1 roofline floors, efficiency estimate and modeled operator sum."""
    a = model_spec.arch
    num_layers = a.num_hidden_layers
    m_micro = micro_batch_size * seq_len
    total_tokens = m_micro * grad_accum_steps
    w_step = total_tokens * model_spec.train_flops_per_token(seq_len)
    q_step_min = model_spec.train_step_bytes(dtype, grad_accum_steps)
    l0_ideal_ms = _spec_floor_ms(rp, w_step, q_step_min)
    base_dtype = model_spec.base_dtype(dtype)
    comp_floor_ms = (w_step / (rp.empirical_mamf_tflops * 1e12)) * 1e3
    mem_floor_ms = (q_step_min / (rp.empirical_bw_gbps * 1e9)) * 1e3
    l1_floor_ms = max(comp_floor_ms, mem_floor_ms)

    ops = l2.ops if l2 is not None else []
    gemm_effs = [
        float(r.kernel_efficiency_pct) / 100.0
        for r in ops
        if r.category == "gemm"
        and not r.op_name.startswith("infer_")
        and r.dtype == dtype
        and r.kernel_efficiency_pct is not None
        and r.kernel_efficiency_pct > 0.0
    ]
    eta_sat = min(0.98, max(gemm_effs)) if gemm_effs else 0.88
    eta_sat = max(0.35, eta_sat)
    l2_sat_ms = l1_floor_ms / eta_sat

    if not ops:
        # Analytical wave + non-matmul factor when L2 stage was skipped
        wave_factor = 1.04 if m_micro >= 16384 else (1.10 if m_micro >= 4096 else 1.22)
        return l0_ideal_ms, l1_floor_ms, l2_sat_ms, max(l2_sat_ms * wave_factor, l1_floor_ms)

    # 1. Layer linear GEMMs (fwd + dX + dW = 3x forward GEMM work)
    layer_gemm_fwd_ms = 0.0
    q_dim = a.num_attention_heads * a.head_dim
    kv_dim = a.num_key_value_heads * a.head_dim
    layer_shapes = [
        ("qkv_proj", a.hidden_size, q_dim + 2 * kv_dim),
        ("attn_out", q_dim, a.hidden_size),
        ("mlp_gate_up", a.hidden_size, 2 * a.intermediate_size),
        ("mlp_down", a.intermediate_size, a.hidden_size),
    ]
    for gname, k_dim, n_dim in layer_shapes:
        row = _closest_op_row(ops, op_name=gname, dtype=dtype, target_m=m_micro)
        if row is not None:
            m_ref = max(1, _parse_int(_M_RE, row.shape_desc, m_micro))
            # Blend fixed weight-load floor and linear M compute scaling
            w_load_ms = (k_dim * n_dim * DTYPE_EFFECTIVE_BYTES[dtype]) / (
                rp.empirical_bw_gbps * 1e6
            )
            dyn_ms = max(0.0, row.timing.p50_ms - w_load_ms) * (m_micro / m_ref)
            layer_gemm_fwd_ms += w_load_ms + dyn_ms
        else:
            g_flops = 2.0 * m_micro * k_dim * n_dim
            layer_gemm_fwd_ms += (g_flops / (rp.empirical_mamf_tflops * eta_sat * 1e12)) * 1e3

    all_layers_gemm_micro_ms = num_layers * 3.0 * layer_gemm_fwd_ms

    # 2. Causal GQA SDPA fwd+bwd across L layers
    attn_row = _closest_op_row(
        ops, op_name="sdpa_causal_fwdbwd", dtype=base_dtype, target_s=seq_len
    )
    if attn_row is not None:
        b_ref = max(1, _parse_int(_B_RE, attn_row.shape_desc, 1))
        s_ref = max(1, _parse_int(_S_RE, attn_row.shape_desc, seq_len))
        attn_single_ms = (
            attn_row.timing.p50_ms * (micro_batch_size / b_ref) * ((seq_len / s_ref) ** 2)
        )
        all_layers_attn_micro_ms = num_layers * attn_single_ms
    else:
        attn_flops = (
            6.0 * num_layers * micro_batch_size * a.num_attention_heads * a.head_dim * (seq_len**2)
        )
        all_layers_attn_micro_ms = (attn_flops / (rp.empirical_mamf_tflops * 0.80 * 1e12)) * 1e3

    # 3. Non-matmul norms, QK-Norm+RoPE, and SwiGLU activation bandwidth
    rms_row = _closest_op_row(ops, op_name="rmsnorm", dtype=base_dtype, target_m=m_micro)
    if rms_row is not None:
        m_rms_ref = max(1, _parse_int(_M_RE, rms_row.shape_desc, m_micro))
        rms_micro_ms = (2 * num_layers + 1) * 2.5 * rms_row.timing.p50_ms * (m_micro / m_rms_ref)
    else:
        rms_bytes = (2 * num_layers + 1) * 5.0 * 2.0 * m_micro * a.hidden_size
        rms_micro_ms = (rms_bytes / (rp.empirical_bw_gbps * 0.80 * 1e9)) * 1e3

    qk_row = _closest_op_row(ops, op_name="qk_norm_rope", dtype=base_dtype)
    if qk_row is not None:
        b_qk = max(1, _parse_int(_B_RE, qk_row.shape_desc, 1))
        s_qk = max(1, _parse_int(_S_RE, qk_row.shape_desc, seq_len))
        m_qk_ref = max(1, b_qk * s_qk)
        qk_micro_ms = num_layers * 2.2 * qk_row.timing.p50_ms * (m_micro / m_qk_ref)
    else:
        qk_bytes = (
            num_layers
            * 8.0
            * 2.0
            * m_micro
            * a.head_dim
            * (a.num_attention_heads + a.num_key_value_heads)
        )
        qk_micro_ms = (qk_bytes / (rp.empirical_bw_gbps * 0.80 * 1e9)) * 1e3

    swiglu_act_bytes = num_layers * 6.0 * 2.0 * m_micro * a.intermediate_size
    swiglu_act_micro_ms = (swiglu_act_bytes / (rp.empirical_bw_gbps * 0.82 * 1e9)) * 1e3

    # 4. LM Head + Fused Cross-Entropy fwd+bwd
    ce_row = _closest_op_row(
        ops, op_name="fused_linear_cross_entropy", dtype=base_dtype, target_m=m_micro
    )
    if ce_row is not None:
        m_ce_ref = max(1, _parse_int(_M_RE, ce_row.shape_desc, m_micro))
        ce_micro_ms = ce_row.timing.p50_ms * (m_micro / m_ce_ref)
    else:
        ce_flops = 6.0 * m_micro * a.hidden_size * a.vocab_size
        ce_micro_ms = (ce_flops / (rp.empirical_mamf_tflops * 0.78 * 1e12)) * 1e3

    # 5. AdamW Optimizer step (executed once per grad_accum_steps)
    opt_row = _closest_op_row(ops, op_name="adamw_step", dtype=base_dtype)
    if opt_row is not None:
        n_ref = max(1, _parse_int(_NP_RE, opt_row.shape_desc, model_spec.per_layer_linear_params))
        opt_step_ms = opt_row.timing.p50_ms * (model_spec.total_params / n_ref)
    else:
        opt_step_ms = (model_spec.adamw_bytes_per_param(dtype) * model_spec.total_params) / (
            rp.empirical_bw_gbps * 0.82 * 1e6
        )

    micro_sum_ms = (
        all_layers_gemm_micro_ms
        + all_layers_attn_micro_ms
        + rms_micro_ms
        + qk_micro_ms
        + swiglu_act_micro_ms
        + ce_micro_ms
    )
    raw_l2_sum_ms = grad_accum_steps * micro_sum_ms + opt_step_ms
    l2_op_sum_ms = max(l1_floor_ms, raw_l2_sum_ms)
    l2_sat_clamped = min(max(l1_floor_ms, l2_sat_ms), l2_op_sum_ms)
    return l0_ideal_ms, l1_floor_ms, l2_sat_clamped, l2_op_sum_ms


def _estimate_exposed_comm_ms(
    *,
    model_spec: ModelSpec,
    dtype: str,
    parallel_mode: Literal["single_gpu", "ddp", "fsdp2"],
    world_size: int,
    grad_accum_steps: int,
    num_layers: int,
    l1: L1MicroResult | None,
    l2: L2OpResult | None,
) -> float | None:
    if world_size <= 1 or parallel_mode == "single_gpu":
        return 0.0

    _, collective_ms = estimate_dp_communication(
        model_spec=model_spec,
        dtype=dtype,
        parallel_mode=parallel_mode,
        world_size=world_size,
        grad_accum_steps=grad_accum_steps,
        l1=l1,
    )
    if collective_ms is None:
        return None

    # A different collective, payload or rank count cannot calibrate this step.
    # Older rows lack a rank count and may have timed peer copies.
    overlaps = {
        (r.collective.replace("_", "").lower(), r.msg_size_bytes): r
        for r in (l2.comm_overlaps if l2 else [])
        if r.ranks == world_size and model_spec.base_dtype(dtype) == "bf16"
    }
    exposed_ms = 0.0
    for name, duration in collective_ms.items():
        if name == "allreduce":
            size = DDP_BUCKET_BYTES
            weights = model_spec.weight_bytes(model_spec.base_dtype(dtype))
            first = duration * min(1.0, size / weights)
        else:
            size = FSDP_LAYER_BYTES
            # The first of two gathers per layer is exposed on each micro-step.
            first = duration / (2 * num_layers) if name == "allgather" else 0.0
        row = overlaps.get((name, size))
        overlap = row.overlap_efficiency_pct / 100 if row else 0.85
        contention = row.sm_contention_slowdown_pct / 100 if row else 0.035
        exposed_ms += first + (duration - first) * (1 - overlap + contention)
    return exposed_ms


def _predict_inference(
    spec: ModelSpec,
    point: InferPrefillPointSpec | InferDecodePointSpec,
    rp: RidgePoint,
    base: RidgePoint,
    *,
    logits_to_keep: int,
    graph: bool,
    launch_ms: float,
    ops: list[OpBenchRow],
) -> PredictedWorkloadPoint:
    """Model sequential projections, attention and output head at their own precision."""
    a = spec.arch
    batch = point.batch_size
    layers = a.num_hidden_layers
    kv_dtype = spec.base_dtype(rp.dtype)
    packed = DTYPE_EFFECTIVE_BYTES[rp.dtype] < 2
    elem = DTYPE_EFFECTIVE_BYTES[kv_dtype]
    if isinstance(point, InferDecodePointSpec):
        rows = head_rows = batch
        phase: Literal["decode", "prefill"] = "decode"
        work, reads = spec.decode_work_per_request(point.context_len, point.gen_tokens, kv_dtype)
        flops = work * batch
        kv_bytes = batch * reads
        key = inference_key(
            phase, batch, point.context_len, kv_dtype, gen_tokens=point.gen_tokens, graph=graph
        )
    else:
        phase = "prefill"
        rows = batch * point.seq_len
        head_rows = batch * min(logits_to_keep, point.seq_len)
        flops = rows * spec.fwd_flops_per_token(point.seq_len, logits_to_keep=logits_to_keep)
        kv_bytes = rows * spec.kv_cache_bytes_per_token(kv_dtype)
        key = inference_key(phase, batch, point.seq_len, kv_dtype, logits_to_keep=logits_to_keep)

    proj_params = layers * spec.per_layer_linear_params
    proj_flops = 2 * rows * proj_params
    proj_weights = proj_params * DTYPE_EFFECTIVE_BYTES[rp.dtype]
    # Attention and lm_head are not FP4/FP8 matrix multiplications.
    head_flops = 2 * head_rows * spec.embedding_params
    head_weights = spec.embedding_params * elem
    attn_flops = flops - proj_flops - head_flops
    segments = (
        (rp, proj_flops, proj_weights),
        (base, attn_flops, kv_bytes),
        (base, head_flops, head_weights),
    )
    floors = [_spec_floor_ms(rate, f, b) for rate, f, b in segments]
    ideal = None if None in floors else sum(v for v in floors if v is not None)
    comp = [f / (rate.empirical_mamf_tflops * 1e9) for rate, f, _ in segments]
    mem = [b / (rate.empirical_bw_gbps * 1e6) for rate, _, b in segments]
    proj_ms, attn_ms, head_ms = [max(c, m) for c, m in zip(comp, mem, strict=True)]
    floor = proj_ms + attn_ms + head_ms

    # Match each unfused projection at its physical M, including FP8 padding.
    # Never extrapolate a saturated GEMM to a one-token matrix-vector product.
    m = spec.inference_gemm_rows(rp.dtype, rows)
    projections = {
        (op.op_name, op.shape_desc): op.timing.p50_ms for op in ops if op.dtype == rp.dtype
    }
    measured = 0.0
    uses_l2 = False
    for name, k, n, count in spec.inference_projections:
        latency = projections.get((name, f"M={m},K={k},N={n}"))
        if latency is None:
            break
        measured += count * latency
    else:
        uses_l2 = True
        proj_ms = max(proj_ms, layers * measured)

    # Logical intermediate traffic, not observed DRAM transactions. Account
    # for two norms, two residual adds and one gated activation per block.
    bw = base.empirical_bw_gbps * 1e6
    intermediate = rows * layers * elem * (10 * a.hidden_size + 3 * a.intermediate_size)
    if packed:
        # Q/K/V, O, gate/up and down each pack their activation at runtime.
        inputs = sum(k * count for _, k, _, count in spec.inference_projections)
        intermediate += rows * layers * inputs * (elem + DTYPE_EFFECTIVE_BYTES[rp.dtype])
    operator_ms = proj_ms + attn_ms + head_ms + intermediate / bw
    # One graph replay, or seven projections, attention, two norms, RoPE,
    # gating and two residuals per layer plus the optional input conversions.
    launches = 1 if graph else (14 + 7 * int(packed)) * layers + 3
    dispatch_ms = launches * launch_ms
    return PredictedWorkloadPoint(
        workload_type=phase,
        key=key,
        dtype=rp.dtype,
        l0_ideal_ms=ideal,
        l1_floor_ms=floor,
        predicted_ms=max(operator_ms, dispatch_ms),
        uses_l2_projections=uses_l2,
        dominant_bound="launch"
        if dispatch_ms > operator_ms
        else ("compute" if sum(comp) >= sum(mem) + intermediate / bw else "memory_bw"),
    )


def _predict_workloads(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None,
    l2: L2OpResult | None,
    by_dtype: dict[str, RidgePoint],
    eager_launch_ms: float,
    graph_launch_ms: float,
) -> list[PredictedWorkloadPoint]:
    predictions: list[PredictedWorkloadPoint] = []
    a = model_spec.arch
    num_layers = a.num_hidden_layers
    is_gpu = bool(l0.gpus)
    world_size = max(1, len(l0.gpus))
    active_dtypes = [dt for dt in cfg.workload.dtypes if dt in by_dtype]

    # 1. Training predictions (for BF16 / FP8 training-capable dtypes)
    train_dtypes: list[str] = [
        dt for dt in active_dtypes if dt in {"bf16", "fp16", "fp32", "fp8_e4m3"}
    ]
    n_train_kernels_micro = 12 * num_layers + 16
    for dt in train_dtypes:
        rp = by_dtype[dt]
        for pt in cfg.stages.l4_llm.train_points:
            l0_ideal, l1_floor, _, l2_sum = _estimate_train_l2_components_ms(
                model_spec=model_spec,
                dtype=dt,
                micro_batch_size=pt.micro_batch_size,
                seq_len=pt.seq_len,
                grad_accum_steps=pt.grad_accum_steps,
                rp=rp,
                l2=l2,
            )
            total_toks = pt.micro_batch_size * pt.seq_len * pt.grad_accum_steps
            w_step = total_toks * model_spec.train_flops_per_token(pt.seq_len)
            launch_floor = pt.grad_accum_steps * n_train_kernels_micro * eager_launch_ms
            b4_launch = max(0.0, launch_floor - l2_sum) + launch_floor * 0.15
            for mode in cfg.stages.l4_llm.dp_modes:
                if mode != "single_gpu" and world_size < 2:
                    continue
                eff_ws = 1 if mode == "single_gpu" else world_size
                b5_comm = _estimate_exposed_comm_ms(
                    model_spec=model_spec,
                    dtype=dt,
                    parallel_mode=mode,
                    world_size=eff_ws,
                    grad_accum_steps=pt.grad_accum_steps,
                    num_layers=num_layers,
                    l1=l1,
                    l2=l2,
                )
                if b5_comm is None:
                    continue
                pred_ms = l2_sum + b4_launch + b5_comm
                comp_only = (w_step / (rp.empirical_mamf_tflops * 1e12)) * 1e3
                dominant: Literal["compute", "memory_bw", "comm", "launch"] = "compute"
                if b5_comm > 0.35 * pred_ms:
                    dominant = "comm"
                elif launch_floor >= l2_sum:
                    dominant = "launch"
                elif comp_only < 0.85 * l1_floor:
                    dominant = "memory_bw"

                predictions.append(
                    PredictedWorkloadPoint(
                        workload_type="train",
                        key=f"{mode}_b{pt.micro_batch_size}_s{pt.seq_len}_ga{pt.grad_accum_steps}",
                        dtype=dt,
                        l0_ideal_ms=l0_ideal,
                        l1_floor_ms=l1_floor,
                        predicted_ms=pred_ms,
                        dominant_bound=dominant,
                    )
                )

    stage = cfg.stages.l4_llm
    points: tuple[InferPrefillPointSpec | InferDecodePointSpec, ...] = (
        *stage.infer_prefill_points,
        *stage.infer_decode_points,
    )
    for dt in active_dtypes:
        base = (
            by_dtype.get(model_spec.base_dtype(dt))
            if DTYPE_EFFECTIVE_BYTES[dt] < 2
            else by_dtype[dt]
        )
        if base is None:
            continue
        for point in points:
            graph = isinstance(point, InferDecodePointSpec) and stage.use_cuda_graphs and is_gpu
            predictions.append(
                _predict_inference(
                    model_spec,
                    point,
                    by_dtype[dt],
                    base,
                    logits_to_keep=stage.logits_to_keep,
                    graph=graph,
                    launch_ms=graph_launch_ms if graph else eager_launch_ms,
                    ops=l2.ops if l2 is not None else [],
                )
            )
    return predictions


def _build_waterfalls(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l1: L1MicroResult | None,
    l2: L2OpResult | None,
    l4: L4LLMResult,
    by_dtype: dict[str, RidgePoint],
    eager_launch_ms: float,
) -> tuple[dict[str, WaterfallBuckets], list[Anomaly]]:
    waterfalls: dict[str, WaterfallBuckets] = {}
    anomalies: list[Anomaly] = []
    num_layers = model_spec.arch.num_hidden_layers
    n_train_kernels_micro = 12 * num_layers + 16

    for row in l4.train_rows:
        if row.dtype not in by_dtype:
            continue
        rp = by_dtype[row.dtype]
        l0_ideal_ms, l1_floor_ms, l2_sat_ms, l2_op_sum_ms = _estimate_train_l2_components_ms(
            model_spec=model_spec,
            dtype=row.dtype,
            micro_batch_size=row.micro_batch_size,
            seq_len=row.seq_len,
            grad_accum_steps=row.grad_accum_steps,
            rp=rp,
            l2=l2,
        )

        # Keep signed deltas: an apparent spec exceedance merits inspection.
        b1_droop_ms = l1_floor_ms - l0_ideal_ms if l0_ideal_ms is not None else 0.0
        b2_kernel_ms = max(0.0, l2_sat_ms - l1_floor_ms)
        b3_wave_ms = max(0.0, l2_op_sum_ms - l2_sat_ms)

        launch_floor_ms = row.grad_accum_steps * n_train_kernels_micro * eager_launch_ms
        b4_launch_ms = max(0.0, launch_floor_ms - l2_op_sum_ms) + launch_floor_ms * 0.15

        b5_comm_ms = _estimate_exposed_comm_ms(
            model_spec=model_spec,
            dtype=row.dtype,
            parallel_mode=row.parallel_mode,
            world_size=row.world_size,
            grad_accum_steps=row.grad_accum_steps,
            num_layers=num_layers,
            l1=l1,
            l2=l2,
        )
        if b5_comm_ms is None:
            continue

        l3_pred_ms = l2_op_sum_ms + b4_launch_ms + b5_comm_ms
        l4_meas_ms = float(row.timing.p50_ms)
        b6_residual_ms = l4_meas_ms - l3_pred_ms
        residual_pct = (b6_residual_ms / max(l4_meas_ms, 1e-9)) * 100.0

        key = row.regime_key
        waterfalls[key] = WaterfallBuckets(
            l0_ideal_ms=l0_ideal_ms,
            l1_empirical_floor_ms=l1_floor_ms,
            b1_thermal_clock_droop_ms=b1_droop_ms,
            b2_kernel_maturity_ms=b2_kernel_ms,
            b3_wave_epilogue_quant_ms=b3_wave_ms,
            b4_cpu_framework_launch_ms=b4_launch_ms,
            b5_exposed_comm_contention_ms=b5_comm_ms,
            b6_mem_sync_residual_ms=b6_residual_ms,
            l2_op_sum_ms=l2_op_sum_ms,
            l3_predicted_ms=l3_pred_ms,
            l4_measured_ms=l4_meas_ms,
            l3_to_l4_residual_pct=residual_pct,
        )

        if abs(residual_pct) > 15.0:
            anomalies.append(
                Anomaly(
                    code="ROOFLINE_RESIDUAL_HIGH",
                    severity="warning",
                    target=f"l3_roofline.waterfalls.{key}",
                    detail=(
                        f"L3->L4 prediction residual is {residual_pct:+.1f}% "
                        f"(predicted {l3_pred_ms:.2f} ms vs measured {l4_meas_ms:.2f} ms), "
                        "exceeding +/-15.0% closed-loop threshold."
                    ),
                    remediation=(
                        "Repeat the unconverged step on an idle device before attributing the gap."
                        if not row.timing.meets_requirements(cfg.workload.stats)
                        else "Compare execution paths, model assumptions and operator timings with a step profile."
                    ),
                )
            )
    return waterfalls, anomalies


def run_l3_roofline(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None = None,
    l2: L2OpResult | None = None,
    l4: L4LLMResult | None = None,
) -> tuple[L3RooflineResult, list[Anomaly]]:
    """Build L3 Empirical Roofline ridge points, workload predictions, and L0->L4 waterfalls."""
    if not cfg.stages.l3_roofline.enabled:
        return L3RooflineResult(), []

    by_dtype, eager_launch_ms, graph_launch_ms = _build_ridge_points(l0, l1)
    predictions = _predict_workloads(
        cfg=cfg,
        model_spec=model_spec,
        l0=l0,
        l1=l1,
        l2=l2,
        by_dtype=by_dtype,
        eager_launch_ms=eager_launch_ms,
        graph_launch_ms=graph_launch_ms,
    )

    waterfalls: dict[str, WaterfallBuckets] = {}
    anomalies: list[Anomaly] = []
    if l4 is not None and cfg.stages.l3_roofline.compute_waterfall and l4.train_rows:
        waterfalls, anomalies = _build_waterfalls(
            cfg=cfg,
            model_spec=model_spec,
            l1=l1,
            l2=l2,
            l4=l4,
            by_dtype=by_dtype,
            eager_launch_ms=eager_launch_ms,
        )

    result = L3RooflineResult(
        ridge_points=list(by_dtype.values()), predictions=predictions, waterfalls=waterfalls
    )
    if l4 is not None:
        for phase in ("prefill", "decode"):
            errors = []
            for row in l4.infer_rows:
                if row.phase != phase or not row.timing.meets_requirements(cfg.workload.stats):
                    continue
                prediction = result.match_inference(row)
                if prediction is not None and row.timing.p50_ms > 0:
                    errors.append((prediction.error_pct(row.timing.p50_ms), prediction))
            if not errors:
                continue
            gap, worst = max(errors, key=lambda item: abs(item[0]))
            if abs(gap) > 15:
                anomalies.append(
                    Anomaly(
                        code="INFERENCE_RESIDUAL_HIGH",
                        severity="warning",
                        target=f"l3_roofline.{phase}",
                        detail=(
                            f"Largest signed error among {len(errors)} matched {phase} points "
                            f"meeting L4 timing criteria: {gap:+.1f}% ({worst.dtype}, {worst.key})."
                        ),
                        remediation=(
                            "Inspect projection shape coverage, L1/L2 timing quality and runtime conversion overhead. "
                            "Do not substitute this estimate for measured latency."
                        ),
                    )
                )
    return result, anomalies
