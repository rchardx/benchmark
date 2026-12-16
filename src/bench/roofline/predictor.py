"""Level 3 (L3) Empirical Roofline engine, bottom-up L1/L2 predictor, and 6-bucket waterfall."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from bench.config.schemas import (
    DTYPE_EFFECTIVE_BYTES,
    BenchmarkConfig,
    InferDecodePointSpec,
    InferPrefillPointSpec,
    ModelSpec,
    StatisticalRigorConfig,
    TrainPointSpec,
)
from bench.core.models import (
    DDP_BUCKET_BYTES,
    FSDP_LAYER_BYTES,
    Anomaly,
    AttentionShape,
    GemmShape,
    InferencePoint,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L3RooflineResult,
    L4LLMResult,
    LossShape,
    OpBenchRow,
    OptimizerShape,
    PredictedWorkloadPoint,
    RidgePoint,
    TimingSummary,
    TokenShape,
    TrainRow,
    WaterfallBuckets,
    estimate_dp_communication,
    measured_ceilings,
    unique_by,
)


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


def _training_samples(
    ops: list[OpBenchRow], spec: ModelSpec, rp: RidgePoint, batch: int, seq_len: int
) -> tuple[dict[str, float], float]:
    """Scale the nearest compatible L2 timings and estimate saturated GEMM efficiency."""
    a = spec.arch
    gemms = spec.training_gemms
    base_dtype = spec.base_dtype(rp.dtype)
    tokens = batch * seq_len
    closest: dict[str, tuple[int, float]] = {}
    efficiencies = []
    for row in ops:
        name, shape = row.op_name, row.shape
        ms = row.timing.p50_ms
        if isinstance(shape, GemmShape):
            if row.dtype != rp.dtype or gemms.get(name) != (shape.K, shape.N):
                continue
            if row.kernel_efficiency_pct is not None and row.kernel_efficiency_pct > 0:
                efficiencies.append(row.kernel_efficiency_pct / 100)
            # Loading the weights costs the same at every token count.
            load_ms = (
                shape.K * shape.N * DTYPE_EFFECTIVE_BYTES[rp.dtype] / (rp.empirical_bw_gbps * 1e6)
            )
            ms = load_ms + max(0.0, ms - load_ms) * (tokens / shape.M)
            distance = abs(tokens - shape.M)
        elif row.dtype != base_dtype:
            continue
        elif isinstance(shape, AttentionShape) and name in {"sdpa_causal_fwdbwd", "qk_norm_rope"}:
            if (shape.Hq, shape.Hkv, shape.D) != (
                a.num_attention_heads,
                a.num_key_value_heads,
                a.head_dim,
            ):
                continue
            if name == "sdpa_causal_fwdbwd":
                ms *= (batch / shape.B) * (seq_len / shape.S) ** 2
            else:
                ms *= tokens / (shape.B * shape.S)
            distance = abs(seq_len - shape.S)
        elif isinstance(shape, TokenShape) and shape.D == a.hidden_size:
            if name == "fused_linear_cross_entropy":
                if not isinstance(shape, LossShape) or shape.V != a.vocab_size:
                    continue
            elif name != "rmsnorm" or type(shape) is not TokenShape:
                continue
            ms *= tokens / shape.M
            distance = abs(tokens - shape.M)
        elif isinstance(shape, OptimizerShape) and name == "adamw_step":
            ms *= spec.total_params / shape.N_params
            distance = abs(spec.total_params - shape.N_params)
        else:
            continue
        if name not in closest or distance < closest[name][0]:
            closest[name] = distance, ms

    eta = max(efficiencies, default=0.88)
    return {name: ms for name, (_, ms) in closest.items()}, min(0.98, max(0.35, eta))


def _spec_floor_ms(rp: RidgePoint, flops: float, traffic: float) -> float | None:
    if not rp.spec_peak_tflops or not rp.spec_bw_gbps:
        return None
    return max(flops / (rp.spec_peak_tflops * 1e9), traffic / (rp.spec_bw_gbps * 1e6))


@dataclass(frozen=True)
class _TrainingEstimate:
    """Per-device costs shared by fixed predictions and measured training regimes."""

    ideal_ms: float | None
    floor_ms: float
    saturated_ms: float
    operators_ms: float
    compute_ms: float
    launch_floor_ms: float

    @property
    def launch_ms(self) -> float:
        return max(0.0, self.launch_floor_ms - self.operators_ms) + self.launch_floor_ms * 0.15

    def predicted_ms(self, exposed_comm_ms: float) -> float:
        return self.operators_ms + self.launch_ms + exposed_comm_ms


def _estimate_training(
    model_spec: ModelSpec,
    point: TrainPointSpec | TrainRow,
    rp: RidgePoint,
    l2: L2OpResult | None,
    eager_launch_ms: float,
) -> _TrainingEstimate:
    a = model_spec.arch
    num_layers = a.num_hidden_layers
    dtype = rp.dtype
    micro_batch_size, seq_len = point.micro_batch_size, point.seq_len
    grad_accum_steps = point.grad_accum_steps
    launch_floor_ms = grad_accum_steps * (12 * num_layers + 16) * eager_launch_ms
    m_micro = micro_batch_size * seq_len
    total_tokens = m_micro * grad_accum_steps
    w_step = total_tokens * model_spec.train_flops_per_token(seq_len)
    q_step_min = model_spec.train_step_bytes(dtype, grad_accum_steps)
    l0_ideal_ms = _spec_floor_ms(rp, w_step, q_step_min)
    comp_floor_ms = (w_step / (rp.empirical_mamf_tflops * 1e12)) * 1e3
    mem_floor_ms = (q_step_min / (rp.empirical_bw_gbps * 1e9)) * 1e3
    l1_floor_ms = max(comp_floor_ms, mem_floor_ms)

    timings, eta_sat = _training_samples(
        l2.ops if l2 else [], model_spec, rp, micro_batch_size, seq_len
    )
    l2_sat_ms = l1_floor_ms / eta_sat

    if not timings:
        # Analytical wave and non-matmul factor when no L2 samples match.
        wave_factor = 1.04 if m_micro >= 16384 else (1.10 if m_micro >= 4096 else 1.22)
        return _TrainingEstimate(
            l0_ideal_ms,
            l1_floor_ms,
            l2_sat_ms,
            l2_sat_ms * wave_factor,
            comp_floor_ms,
            launch_floor_ms,
        )

    # 1. Layer linear GEMMs (fwd + dX + dW = 3x forward GEMM work)
    layer_gemm_fwd_ms = 0.0
    for gname, (k_dim, n_dim) in model_spec.training_gemms.items():
        if gname == "lm_head":
            continue  # Counted once in fused cross-entropy below.
        if gname in timings:
            layer_gemm_fwd_ms += timings[gname]
        else:
            g_flops = 2.0 * m_micro * k_dim * n_dim
            layer_gemm_fwd_ms += (g_flops / (rp.empirical_mamf_tflops * eta_sat * 1e12)) * 1e3

    all_layers_gemm_micro_ms = num_layers * 3.0 * layer_gemm_fwd_ms

    # 2. Causal GQA SDPA fwd+bwd across L layers
    if "sdpa_causal_fwdbwd" in timings:
        all_layers_attn_micro_ms = num_layers * timings["sdpa_causal_fwdbwd"]
    else:
        attn_flops = (
            6.0 * num_layers * micro_batch_size * a.num_attention_heads * a.head_dim * (seq_len**2)
        )
        all_layers_attn_micro_ms = (attn_flops / (rp.empirical_mamf_tflops * 0.80 * 1e12)) * 1e3

    # 3. Non-matmul norms, QK-Norm+RoPE, and SwiGLU activation bandwidth
    if "rmsnorm" in timings:
        rms_micro_ms = (2 * num_layers + 1) * 2.5 * timings["rmsnorm"]
    else:
        rms_bytes = (2 * num_layers + 1) * 5.0 * 2.0 * m_micro * a.hidden_size
        rms_micro_ms = (rms_bytes / (rp.empirical_bw_gbps * 0.80 * 1e9)) * 1e3

    if "qk_norm_rope" in timings:
        qk_micro_ms = num_layers * 2.2 * timings["qk_norm_rope"]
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
    ce_micro_ms = timings.get("fused_linear_cross_entropy")
    if ce_micro_ms is None:
        ce_flops = 6.0 * m_micro * a.hidden_size * a.vocab_size
        ce_micro_ms = (ce_flops / (rp.empirical_mamf_tflops * 0.78 * 1e12)) * 1e3

    # 5. AdamW Optimizer step (executed once per grad_accum_steps)
    opt_step_ms = timings.get("adamw_step")
    if opt_step_ms is None:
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
    return _TrainingEstimate(
        l0_ideal_ms, l1_floor_ms, l2_sat_clamped, l2_op_sum_ms, comp_floor_ms, launch_floor_ms
    )


def _estimate_exposed_comm_ms(
    *,
    model_spec: ModelSpec,
    dtype: str,
    parallel_mode: Literal["single_gpu", "ddp", "fsdp2"],
    world_size: int,
    grad_accum_steps: int,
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
            first = (
                duration / (2 * model_spec.arch.num_hidden_layers) if name == "allgather" else 0.0
            )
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
    projections: dict[tuple[str, GemmShape], TimingSummary],
    stats: StatisticalRigorConfig,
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
        work, reads = spec.decode_work_per_request(point.context_len, point.gen_tokens, kv_dtype)
        flops = work * batch
        kv_bytes = batch * reads
        workload = InferencePoint(
            phase="decode",
            batch=batch,
            length=point.context_len,
            kv_dtype=kv_dtype,
            gen_tokens=point.gen_tokens,
            graph=graph,
        )
    else:
        rows = batch * point.seq_len
        head_rows = batch * min(logits_to_keep, point.seq_len)
        flops = rows * spec.fwd_flops_per_token(point.seq_len, logits_to_keep=logits_to_keep)
        kv_bytes = rows * spec.kv_cache_bytes_per_token(kv_dtype)
        workload = InferencePoint(
            phase="prefill",
            graph=graph,
            batch=batch,
            length=point.seq_len,
            kv_dtype=kv_dtype,
            logits_to_keep=logits_to_keep,
        )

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
    measured = 0.0
    converged = True
    uses_l2 = False
    for name, k, n, count in spec.inference_projections:
        latency = projections.get((name, GemmShape(M=m, K=k, N=n)))
        if latency is None:
            break
        measured += count * latency.p50_ms
        converged = converged and latency.meets_requirements(stats)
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
        workload_type=workload.phase,
        key=workload.key,
        dtype=rp.dtype,
        l0_ideal_ms=ideal,
        l1_floor_ms=floor,
        predicted_ms=max(operator_ms, dispatch_ms),
        uses_l2_projections=uses_l2,
        l2_projections_converged=converged if uses_l2 else None,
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
    is_gpu = bool(l0.gpus)
    world_size = max(1, len(l0.gpus))
    active_dtypes = [dt for dt in cfg.workload.dtypes if dt in by_dtype]

    # 1. Training predictions (for BF16 / FP8 training-capable dtypes)
    train_dtypes: list[str] = [
        dt for dt in active_dtypes if dt in {"bf16", "fp16", "fp32", "fp8_e4m3"}
    ]
    for dt in train_dtypes:
        rp = by_dtype[dt]
        for pt in cfg.stages.l4_llm.train_points:
            estimate = _estimate_training(model_spec, pt, rp, l2, eager_launch_ms)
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
                    l1=l1,
                    l2=l2,
                )
                if b5_comm is None:
                    continue
                pred_ms = estimate.predicted_ms(b5_comm)
                dominant: Literal["compute", "memory_bw", "comm", "launch"] = "compute"
                if b5_comm > 0.35 * pred_ms:
                    dominant = "comm"
                elif estimate.launch_floor_ms >= estimate.operators_ms:
                    dominant = "launch"
                elif estimate.compute_ms < 0.85 * estimate.floor_ms:
                    dominant = "memory_bw"

                predictions.append(
                    PredictedWorkloadPoint(
                        workload_type="train",
                        key=f"{mode}_b{pt.micro_batch_size}_s{pt.seq_len}_ga{pt.grad_accum_steps}",
                        dtype=dt,
                        l0_ideal_ms=estimate.ideal_ms,
                        l1_floor_ms=estimate.floor_ms,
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
        matched = unique_by(
            (op for op in (l2.ops if l2 else []) if op.dtype == dt),
            lambda op: (op.op_name, op.shape),
        )
        projections = {
            (name, shape): op.timing
            for (name, shape), op in matched.items()
            if isinstance(shape, GemmShape)
        }
        for point in points:
            graph = stage.use_cuda_graphs and is_gpu
            predictions.append(
                _predict_inference(
                    model_spec,
                    point,
                    by_dtype[dt],
                    base,
                    logits_to_keep=stage.logits_to_keep,
                    graph=graph,
                    launch_ms=graph_launch_ms if graph else eager_launch_ms,
                    projections=projections,
                    stats=cfg.workload.stats,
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

    for key, row in l4.waterfall_rows.items():
        if row.dtype not in by_dtype:
            continue
        b5_comm_ms = _estimate_exposed_comm_ms(
            model_spec=model_spec,
            dtype=row.dtype,
            parallel_mode=row.parallel_mode,
            world_size=row.world_size,
            grad_accum_steps=row.grad_accum_steps,
            l1=l1,
            l2=l2,
        )
        if b5_comm_ms is None:
            continue

        estimate = _estimate_training(model_spec, row, by_dtype[row.dtype], l2, eager_launch_ms)
        l3_pred_ms = estimate.predicted_ms(b5_comm_ms)
        l4_meas_ms = float(row.timing.p50_ms)
        b6_residual_ms = l4_meas_ms - l3_pred_ms
        residual_pct = (b6_residual_ms / max(l4_meas_ms, 1e-9)) * 100.0

        waterfalls[key] = WaterfallBuckets(
            l0_ideal_ms=estimate.ideal_ms,
            l1_empirical_floor_ms=estimate.floor_ms,
            # Keep signed deltas: an apparent spec exceedance merits inspection.
            b1_thermal_clock_droop_ms=(
                estimate.floor_ms - estimate.ideal_ms if estimate.ideal_ms is not None else 0.0
            ),
            b2_kernel_maturity_ms=estimate.saturated_ms - estimate.floor_ms,
            b3_wave_epilogue_quant_ms=estimate.operators_ms - estimate.saturated_ms,
            b4_cpu_framework_launch_ms=estimate.launch_ms,
            b5_exposed_comm_contention_ms=b5_comm_ms,
            b6_mem_sync_residual_ms=b6_residual_ms,
            l2_op_sum_ms=estimate.operators_ms,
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
