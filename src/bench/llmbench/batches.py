"""Bounded single-device batch search after the comparable preset measurements."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import torch

from bench.config.schemas import (
    BenchmarkConfig,
    InferDecodePointSpec,
    InferPrefillPointSpec,
    ModelSpec,
    StatisticalRigorConfig,
    TrainPointSpec,
)
from bench.core.models import BatchSearch, InferRow, L1MicroResult, TrainRow, measured_ceilings

type Point = TrainPointSpec | InferPrefillPointSpec | InferDecodePointSpec
type Row = TrainRow | InferRow


def _batch(point: Point) -> int:
    return point.micro_batch_size if isinstance(point, TrainPointSpec) else point.batch_size


def _with_batch[P: Point](point: P, batch: int) -> P:
    field = "micro_batch_size" if isinstance(point, TrainPointSpec) else "batch_size"
    return cast(P, point.model_copy(update={field: batch}))


def _length(point: Point) -> int:
    return point.context_len if isinstance(point, InferDecodePointSpec) else point.seq_len


def _target_batch(
    point: Point, spec: ModelSpec, dtype: str, l1: L1MicroResult | None
) -> int | None:
    """Estimate a useful batch from L1; this never establishes saturation by itself."""
    tf, bw = measured_ceilings(l1, gpu=True, dtype=dtype)
    if tf is None or bw is None:
        return None
    ridge = 1000 * tf / bw  # FLOPs / byte
    weights = spec.weight_bytes(dtype)
    length = _length(point)
    if isinstance(point, TrainPointSpec):
        # One optimizer update (GA=1); include optimizer state traffic in the floor.
        work = length * spec.train_flops_per_token(length)
        return max(1, math.ceil(spec.train_step_bytes(dtype, 1) * ridge / work))
    if isinstance(point, InferPrefillPointSpec):
        work = length * spec.fwd_flops_per_token(length, logits_to_keep=1)
        return max(1, math.ceil(weights * ridge / work))

    # Decode moves weights once per batch but reads a separate KV history per request.
    # Aim for the compute crossover or 90% of KV-limited throughput, whichever comes first.
    work, kv = spec.decode_work_per_request(length, point.gen_tokens, spec.base_dtype(dtype))
    return max(1, math.ceil(weights / max(work / ridge - kv, kv / 9)))


def _plateau(rows: list[Row], stats: StatisticalRigorConfig) -> bool:
    if len(rows) < 3:
        return False
    best = max(rows, key=lambda row: row.tokens_per_sec_per_gpu)
    return best.timing.meets_requirements(stats) and all(
        row.tokens_per_sec_per_gpu >= 0.97 * best.tokens_per_sec_per_gpu
        and row.timing.meets_requirements(stats)
        for row in rows[-3:]
    )


def _execution(row: Row) -> tuple[bool, ...]:
    if isinstance(row, TrainRow):
        return row.checkpointed, row.compiled, row.fp8_linear_compiled, row.liger_enabled
    return (row.cuda_graph_enabled,)


def run_batches[P: Point, R: Row](
    points: tuple[P, ...],
    measure: Callable[[P, bool], R | None],
    *,
    cfg: BenchmarkConfig,
    spec: ModelSpec,
    dtype: str,
    device: torch.device,
    l1: L1MicroResult | None,
) -> list[R]:
    """Run all requested points first, then grow one fixed-context series per phase.

    No distributed rank makes an independent search decision. Additional trials use
    the same model and runner, and cannot change the preset or DP reference matrix.
    """
    enabled = cfg.stages.l4_llm.adaptive_batch and device.type == "cuda"
    rows: list[R] = []
    if device.type != "cuda" or not points:
        for point in points:
            result = measure(point, False)
            if result is not None:
                rows.append(result)
        return rows

    # Snapshot the resident model before any optimizer state or KV allocation.
    resident = torch.cuda.memory_allocated(device)
    free, _ = torch.cuda.mem_get_info(device)
    budget = int((free + torch.cuda.memory_reserved(device)) * cfg.workload.vram_budget_fraction)

    def run(point: P, extra: bool) -> R | None:
        torch.cuda.reset_peak_memory_stats(device)
        row = measure(point, extra)
        if row is not None:
            row.adaptive = extra
            row.peak_allocated_bytes = torch.cuda.max_memory_allocated(device)
            rows.append(row)
        return row

    fixed = [(point, run(point, False)) for point in points]
    if not enabled:
        return rows
    eligible: list[P] = [
        p for p in points if not isinstance(p, TrainPointSpec) or p.grad_accum_steps == 1
    ]
    if not eligible:
        return rows
    anchor: P = max(eligible, key=lambda p: (_batch(p), _length(p)))
    series: dict[int, Row] = {}
    series_oom = False
    for point, row in fixed:
        if _with_batch(point, _batch(anchor)) != anchor:
            continue
        if row is None:
            series_oom = True
        else:
            series[_batch(point)] = row
    if not series:
        return rows
    target = _target_batch(anchor, spec, dtype, l1)
    stats = cfg.workload.stats
    limit = (
        min(512, 2**21 // anchor.context_len)
        if isinstance(anchor, InferDecodePointSpec)
        else 131072 // _length(anchor)
    )
    last = series[max(series)]
    outcome = BatchSearch(
        target_batch=target, tested_batches=sorted(series), stop_reason="trial_limit"
    )
    # Four doublings let a small decode preset reach B128. Keep training
    # bounded by its higher activation and optimizer footprint.
    max_extra = cfg.stages.l4_llm.adaptive_extra_trials or (
        4 if isinstance(anchor, InferDecodePointSpec) else 3
    )
    for trial in range(max_extra + 1):
        b = max(series)
        if series_oom:
            outcome.stop_reason = "out_of_memory"
            break
        if target is None:
            outcome.stop_reason = "missing_baseline"
            break
        if any(_execution(r) != _execution(last) for r in series.values()):
            outcome.stop_reason = "execution_changed"
            break
        ordered = [series[i] for i in sorted(series)]
        if b >= target and _plateau(ordered, stats):
            outcome.stop_reason = "plateau"
            break
        if last.tokens_per_sec_per_gpu < 0.9 * max(r.tokens_per_sec_per_gpu for r in ordered):
            outcome.stop_reason = "throughput_drop"
            break
        if b >= limit:
            outcome.stop_reason = "batch_limit"
            break
        if trial == max_extra:
            break
        assert last.peak_allocated_bytes is not None
        dynamic = max(1, last.peak_allocated_bytes - resident)
        free, _ = torch.cuda.mem_get_info(device)
        budget = min(
            budget,
            int((free + torch.cuda.memory_reserved(device)) * cfg.workload.vram_budget_fraction),
        )
        memory_limit = b * (budget - resident) // dynamic
        # Up to 2x per trial. Near the estimated knee take smaller verification steps.
        growth = 2 * b if cfg.suite == "quick" else max(math.ceil(1.5 * b), min(target, 2 * b))
        candidate = min(limit, memory_limit, growth)
        if candidate < math.ceil(b * 1.25):
            outcome.stop_reason = "batch_limit" if limit <= memory_limit else "memory_limit"
            break
        # Avoid adding a minute of projected work for a single trial.
        calls = stats.warmup_iters + stats.min_measure_iters
        if isinstance(anchor, InferDecodePointSpec):
            calls = max(calls, anchor.gen_tokens)
        if last.timing.p50_ms * candidate / b * calls > 60_000:
            outcome.stop_reason = "time_limit"
            break
        try:
            extra = run(_with_batch(anchor, candidate), True)
        except torch.cuda.OutOfMemoryError:
            # Include input construction, not just the timed forward/backward.
            extra = None
        if extra is None:
            torch.cuda.empty_cache()
            outcome.stop_reason = "out_of_memory"
            break
        series[candidate] = last = extra
        outcome.tested_batches.append(candidate)
    last.batch_search = outcome
    return rows
