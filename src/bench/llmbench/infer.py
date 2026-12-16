"""Level 4 (L4) synthetic Qwen3 prefill (`logits_to_keep=1`) and `StaticCache` CUDAGraph decode."""

from __future__ import annotations

import gc
import inspect
import time
from functools import partial
from typing import Any

import torch

from bench.config.schemas import (
    BenchmarkConfig,
    InferDecodePointSpec,
    InferPrefillPointSpec,
    ModelSpec,
)
from bench.core.models import (
    Anomaly,
    InferRow,
    L0ProbeResult,
    L1MicroResult,
    TimingSummary,
    measured_ceilings,
)
from bench.core.timer import _should_stop_early, benchmark_callable
from bench.llmbench.batches import run_batches
from bench.llmbench.synthetic_qwen import (
    build_synthetic_causal_lm,
    generate_zipfian_tokens,
    quantize_model_for_inference,
)
from bench.opbench.suite import _is_dtype_supported


def _cache_kwarg_name(model: Any) -> str:
    """Support both Transformers v5 (`cache=`) and Transformers v4 (`past_key_values=`) cleanly."""
    sig = inspect.signature(model.forward)
    if "cache" in sig.parameters:
        return "cache"
    return "past_key_values"


def _reset_static_cache_cursor(static_cache: Any, cursor: int) -> None:
    """Rewind Transformers v5 `StaticLayer.cumulative_length` in-place before each burst."""
    layers = getattr(static_cache, "layers", None)
    if layers is not None:
        for layer in layers:
            cum_len = getattr(layer, "cumulative_length", None)
            if isinstance(cum_len, torch.Tensor):
                cum_len.fill_(cursor)


def _execute_prefill_forward(
    model: Any,
    prompt_ids: torch.Tensor,
    logits_to_keep: int,
) -> Any:
    with torch.no_grad():
        out = model(input_ids=prompt_ids, use_cache=True, logits_to_keep=logits_to_keep)
        return torch.argmax(out.logits[:, -1:, :], dim=-1)


def _benchmark_decode_point(
    *,
    model: Any,
    hf_cfg: Any,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    dec_pt: InferDecodePointSpec,
    dtype: str,
    kv_dtype: str,
    device: torch.device,
    emp_bw_gbps: float | None,
) -> InferRow:
    from transformers import StaticCache

    batch = dec_pt.batch_size
    ctx_len = dec_pt.context_len
    gen_tokens = dec_pt.gen_tokens
    max_cache_len = ctx_len + gen_tokens + 16
    logits_to_keep = cfg.stages.l4_llm.logits_to_keep
    cache_kw = _cache_kwarg_name(model)

    static_cache = StaticCache(config=hf_cfg, max_cache_len=max_cache_len)
    prompt_ids = generate_zipfian_tokens(
        batch,
        ctx_len,
        model_spec.arch.vocab_size,
        seed=cfg.workload.seed + batch * 17 + ctx_len,
        device=device,
    )
    prefill_pos = torch.arange(0, ctx_len, device=device, dtype=torch.long)

    with torch.no_grad():
        pf_kwargs: dict[str, Any] = {
            "input_ids": prompt_ids,
            cache_kw: static_cache,
            "cache_position": prefill_pos,
            "position_ids": prefill_pos.unsqueeze(0).expand(batch, -1),
            "use_cache": True,
            "logits_to_keep": logits_to_keep,
        }
        pf_out = model(**pf_kwargs)
        next_tok = torch.argmax(pf_out.logits[:, -1:, :], dim=-1).to(dtype=torch.long)
    first_tok = next_tok.clone()
    del pf_out, pf_kwargs, prompt_ids, prefill_pos

    dec_pos = torch.tensor([ctx_len], device=device, dtype=torch.long)
    dec_pos_2d = torch.full((batch, 1), ctx_len, device=device, dtype=torch.long)
    graph_captured = False
    per_token_samples_ms: list[float] = []

    stats = cfg.workload.stats
    # Keep each sample burst comparable: always replay a whole generation window.
    # Changing the batch search policy must not change fixed-point timing.
    max_bursts = max(1, stats.max_measure_iters // gen_tokens)

    def enough_samples() -> bool:
        return _should_stop_early(per_token_samples_ms, stats, sum(per_token_samples_ms))

    def rewind() -> None:
        _reset_static_cache_cursor(static_cache, ctx_len)
        next_tok.copy_(first_tok)

    if cfg.stages.l4_llm.use_cuda_graphs and device.type == "cuda":
        try:
            _reset_static_cache_cursor(static_cache, ctx_len)
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream), torch.no_grad():
                for w_idx in range(3):
                    pos_val = ctx_len + (w_idx % gen_tokens)
                    dec_pos.fill_(pos_val)
                    dec_pos_2d.fill_(pos_val)
                    dec_kwargs: dict[str, Any] = {
                        "input_ids": next_tok,
                        cache_kw: static_cache,
                        "cache_position": dec_pos,
                        "position_ids": dec_pos_2d,
                        "use_cache": True,
                        "logits_to_keep": 1,
                    }
                    _ = model(**dec_kwargs)
            torch.cuda.current_stream(device).wait_stream(capture_stream)
            torch.cuda.synchronize(device)

            _reset_static_cache_cursor(static_cache, ctx_len)
            dec_pos.fill_(ctx_len)
            dec_pos_2d.fill_(ctx_len)
            dec_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dec_graph, stream=capture_stream), torch.no_grad():
                dec_kwargs = {
                    "input_ids": next_tok,
                    cache_kw: static_cache,
                    "cache_position": dec_pos,
                    "position_ids": dec_pos_2d,
                    "use_cache": True,
                    "logits_to_keep": 1,
                }
                dec_out = model(**dec_kwargs)
                next_tok.copy_(torch.argmax(dec_out.logits[:, -1:, :], dim=-1))

            graph_captured = True

            # Warmup burst (rewinding StaticCache cursor first so indices stay < max_cache_len)
            _reset_static_cache_cursor(static_cache, ctx_len)
            for step in range(min(8, gen_tokens)):
                pos_val = ctx_len + step
                dec_pos.fill_(pos_val)
                dec_pos_2d.fill_(pos_val)
                dec_graph.replay()
            torch.cuda.synchronize(device)

            # Timed per-token replay bursts
            for _ in range(max_bursts):
                rewind()
                events = [
                    (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    for _ in range(gen_tokens)
                ]
                for step, (ev0, ev1) in enumerate(events):
                    pos_val = ctx_len + step
                    dec_pos.fill_(pos_val)
                    dec_pos_2d.fill_(pos_val)
                    ev0.record()
                    dec_graph.replay()
                    ev1.record()
                torch.cuda.synchronize(device)
                for ev0, ev1 in events:
                    per_token_samples_ms.append(float(ev0.elapsed_time(ev1)))
                if enough_samples():
                    break
            del dec_graph
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError, ValueError, AttributeError):
            graph_captured = False
            per_token_samples_ms.clear()

    if not graph_captured:
        with torch.no_grad():
            _reset_static_cache_cursor(static_cache, ctx_len)
            for step in range(min(3, cfg.workload.stats.warmup_iters)):
                pos_val = ctx_len + (step % gen_tokens)
                dec_pos.fill_(pos_val)
                dec_pos_2d.fill_(pos_val)
                dec_kwargs = {
                    "input_ids": next_tok,
                    cache_kw: static_cache,
                    "cache_position": dec_pos,
                    "position_ids": dec_pos_2d,
                    "use_cache": True,
                    "logits_to_keep": 1,
                }
                _ = model(**dec_kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            # CPU and GPU both measure whole windows: reported generation length
            # also determines mean KV traffic and the L3 comparison key.
            for step in range(max_bursts * gen_tokens):
                if step % gen_tokens == 0:
                    if step and enough_samples():
                        break
                    rewind()
                pos_val = ctx_len + (step % gen_tokens)
                dec_pos.fill_(pos_val)
                dec_pos_2d.fill_(pos_val)
                dec_kwargs = {
                    "input_ids": next_tok,
                    cache_kw: static_cache,
                    "cache_position": dec_pos,
                    "position_ids": dec_pos_2d,
                    "use_cache": True,
                    "logits_to_keep": 1,
                }
                if device.type == "cuda":
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    dec_out = model(**dec_kwargs)
                    next_tok.copy_(torch.argmax(dec_out.logits[:, -1:, :], dim=-1))
                    ev1.record()
                    torch.cuda.synchronize(device)
                    per_token_samples_ms.append(float(ev0.elapsed_time(ev1)))
                else:
                    t0 = time.perf_counter_ns()
                    dec_out = model(**dec_kwargs)
                    next_tok.copy_(torch.argmax(dec_out.logits[:, -1:, :], dim=-1))
                    t1 = time.perf_counter_ns()
                    per_token_samples_ms.append((t1 - t0) / 1_000_000.0)

    timing = TimingSummary.from_samples_ms(
        per_token_samples_ms,
        warmup_iters=min(8, gen_tokens) if graph_captured else min(3, stats.warmup_iters),
    )
    tpot_s = max(timing.p50_ms * 1e-3, 1e-12)

    tok_s_user = 1.0 / tpot_s
    tok_s_gpu = batch / tpot_s

    weights_bytes = float(model_spec.weight_bytes(dtype))
    kv_per_tok = float(model_spec.kv_cache_bytes_per_token(kv_dtype))
    _, kv_reads = model_spec.decode_work_per_request(ctx_len, gen_tokens, kv_dtype)
    kv_total_bytes = batch * (ctx_len + gen_tokens) * kv_per_tok
    bytes_read_per_step = weights_bytes + batch * kv_reads
    achieved_bw_gbps = (bytes_read_per_step / tpot_s) / 1e9
    emp_bwu_pct = achieved_bw_gbps * 100 / emp_bw_gbps if emp_bw_gbps else None

    return InferRow(
        model_id=model_spec.model_id,
        phase="decode",
        dtype=dtype,
        kv_dtype=kv_dtype,
        tp_degree=1,
        batch_size=batch,
        seq_or_context_len=ctx_len,
        gen_tokens=gen_tokens,
        kv_cache_gb_per_gpu=kv_total_bytes / 1e9,
        model_weights_gb_per_gpu=weights_bytes / 1e9,
        cuda_graph_enabled=graph_captured,
        logits_to_keep=1,
        timing=timing,
        tokens_per_sec_per_gpu=tok_s_gpu,
        tokens_per_sec_per_user=tok_s_user,
        tokens_per_sec_node=tok_s_gpu,
        empirical_mfu_pct=None,
        empirical_bwu_pct=emp_bwu_pct,
    )


def run_l4_inference(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None = None,
) -> tuple[list[InferRow], list[Anomaly]]:
    """Run L4 synthetic Qwen3-1.7B prefill (`logits_to_keep=1`) and `StaticCache` decode matrix."""
    if not cfg.stages.l4_llm.enabled or not cfg.stages.l4_llm.run_inference:
        return [], []

    cfg.enforce_offline_env()
    use_gpu = bool(l0.gpus and torch.cuda.is_available())
    device = torch.device("cuda:0" if use_gpu else "cpu")

    supported_dtypes = [
        dt
        for dt in cfg.workload.dtypes
        if dt in {"fp32", "tf32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2", "nvfp4"}
        and _is_dtype_supported(dt, device)
    ]
    if not supported_dtypes:
        supported_dtypes = ["bf16" if _is_dtype_supported("bf16", device) else "fp32"]

    infer_rows: list[InferRow] = []
    anomalies: list[Anomaly] = []
    for dtype in supported_dtypes:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            if use_gpu:
                torch.backends.cuda.matmul.allow_tf32 = dtype == "tf32"
            infer_rows.extend(_run_inference_dtype(cfg, model_spec, device, dtype, l1, anomalies))
        finally:
            if use_gpu:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if use_gpu:
            gc.collect()
            torch.cuda.empty_cache()
    return infer_rows, anomalies


def _run_inference_dtype(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    device: torch.device,
    dtype: str,
    l1: L1MicroResult | None,
    anomalies: list[Anomaly],
) -> list[InferRow]:
    infer_rows: list[InferRow] = []
    use_gpu = device.type == "cuda"
    logits_to_keep = cfg.stages.l4_llm.logits_to_keep
    kv_dt_name = model_spec.base_dtype(dtype)
    base_torch_dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        kv_dt_name
    ]

    model, _ = build_synthetic_causal_lm(
        cfg,
        model_spec,
        device=device,
        dtype=base_torch_dt,
        for_training=False,
    )
    model.eval()
    if dtype in {"fp8_e4m3", "fp8_e5m2", "nvfp4"}:
        quantize_model_for_inference(model, dtype)
        if use_gpu:
            torch.cuda.empty_cache()

    hf_cfg = model.config
    emp_tf, emp_bw = measured_ceilings(l1, gpu=use_gpu, dtype=dtype)
    weights_gb = model_spec.weight_bytes(dtype) / 1e9
    kv_per_tok = model_spec.kv_cache_bytes_per_token(kv_dt_name)
    pf_stats = cfg.workload.stats.model_copy(update={"flush_llc_cache": False})

    # 1. Prefill points (with logits_to_keep=1)
    def prefill(pf_pt: InferPrefillPointSpec, extra: bool) -> InferRow | None:
        prompt_ids = generate_zipfian_tokens(
            pf_pt.batch_size,
            pf_pt.seq_len,
            model_spec.arch.vocab_size,
            seed=cfg.workload.seed + pf_pt.batch_size * 13 + pf_pt.seq_len,
            device=device,
        )
        pf_fn = partial(_execute_prefill_forward, model, prompt_ids, logits_to_keep)

        graph = use_gpu and cfg.stages.l4_llm.use_cuda_graphs
        try:
            try:
                pf_timing = benchmark_callable(
                    pf_fn,
                    stats=pf_stats,
                    device=device,
                    use_cudagraph=graph,
                )
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                if not graph:
                    raise
                graph = False
                anomalies.append(
                    Anomaly(
                        code="L4_PREFILL_GRAPH_UNAVAILABLE",
                        severity="info",
                        target=f"l4_llm.prefill.{dtype}.b{pf_pt.batch_size}_s{pf_pt.seq_len}",
                        detail=f"Graph capture or replay failed. Running eager prefill. {exc}",
                        remediation="Check graph support for the selected model and precision.",
                    )
                )
                pf_timing = benchmark_callable(pf_fn, stats=pf_stats, device=device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            anomalies.append(
                Anomaly(
                    code="L4_PREFILL_POINT_OOM_SKIPPED",
                    severity="info",
                    target=f"l4_llm.prefill.{dtype}.b{pf_pt.batch_size}_s{pf_pt.seq_len}",
                    detail=(
                        f"Skipped prefill point (B={pf_pt.batch_size}, S={pf_pt.seq_len}) "
                        f"in {dtype} due to VRAM ceiling."
                    ),
                    remediation="Reduce prefill batch_size or seq_len.",
                )
            )
            return None

        pf_toks = pf_pt.batch_size * pf_pt.seq_len
        pf_s = max(pf_timing.p50_ms * 1e-3, 1e-12)
        pf_tok_s_gpu = pf_toks / pf_s
        pf_tok_s_user = pf_pt.seq_len / pf_s
        pf_flops = pf_toks * model_spec.fwd_flops_per_token(
            pf_pt.seq_len, logits_to_keep=logits_to_keep
        )
        pf_ach_tf = (pf_flops / pf_s) / 1e12
        pf_emp_mfu = pf_ach_tf * 100 / emp_tf if emp_tf else None

        return InferRow(
            model_id=model_spec.model_id,
            phase="prefill",
            dtype=dtype,
            kv_dtype=kv_dt_name,
            tp_degree=1,
            batch_size=pf_pt.batch_size,
            seq_or_context_len=pf_pt.seq_len,
            gen_tokens=1,
            kv_cache_gb_per_gpu=(pf_toks * kv_per_tok) / 1e9,
            model_weights_gb_per_gpu=weights_gb,
            cuda_graph_enabled=graph,
            logits_to_keep=logits_to_keep,
            timing=pf_timing,
            tokens_per_sec_per_gpu=pf_tok_s_gpu,
            tokens_per_sec_per_user=pf_tok_s_user,
            tokens_per_sec_node=pf_tok_s_gpu,
            empirical_mfu_pct=pf_emp_mfu,
            empirical_bwu_pct=None,
        )

    infer_rows.extend(
        run_batches(
            cfg.stages.l4_llm.infer_prefill_points,
            prefill,
            cfg=cfg,
            spec=model_spec,
            dtype=dtype,
            device=device,
            l1=l1,
        )
    )

    # 2. Decode points (StaticCache + explicit cache_position + CUDAGraph)
    def decode(dec_pt: InferDecodePointSpec, extra: bool) -> InferRow | None:
        try:
            return _benchmark_decode_point(
                model=model,
                hf_cfg=hf_cfg,
                cfg=cfg,
                model_spec=model_spec,
                dec_pt=dec_pt,
                dtype=dtype,
                kv_dtype=kv_dt_name,
                device=device,
                emp_bw_gbps=emp_bw,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            anomalies.append(
                Anomaly(
                    code="L4_DECODE_POINT_OOM_SKIPPED",
                    severity="info",
                    target=f"l4_llm.decode.{dtype}.b{dec_pt.batch_size}_ctx{dec_pt.context_len}",
                    detail=(
                        f"Skipped decode point (B={dec_pt.batch_size}, "
                        f"ctx={dec_pt.context_len}) in {dtype} due to VRAM ceiling."
                    ),
                    remediation="Use FP8/NVFP4 weights or reduce decode batch_size.",
                )
            )

            return None

    infer_rows.extend(
        run_batches(
            cfg.stages.l4_llm.infer_decode_points,
            decode,
            cfg=cfg,
            spec=model_spec,
            dtype=dtype,
            device=device,
            l1=l1,
        )
    )
    return infer_rows
