"""Physical invariants for single-device batch scaling, without GPU allocations."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from bench.config import load_benchmark_config, load_model_spec
from bench.config.schemas import InferDecodePointSpec, InferPrefillPointSpec, TrainPointSpec
from bench.core.models import (
    CpuMicroResult,
    GpuMicroResult,
    InferRow,
    L1MicroResult,
    L4LLMResult,
    TimingSummary,
    TrainRow,
)
from bench.llmbench.batches import _target_batch, run_batches
from bench.llmbench.suite import _timing_findings


def _l1() -> L1MicroResult:
    return L1MicroResult(
        cpu=CpuMicroResult(stream_triad_gbps=0),
        gpu=GpuMicroResult(hbm_triad_gbps=8000, mamf_tflops={"bf16": 2000}),
    )


@pytest.fixture
def memory(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    state = {"peak": 6, "free": 128}
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 4 * 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 4 * 1024**3)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda dev: (state["free"] * 1024**3, 132 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: state["peak"] * 1024**3)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return state


def test_targets_respect_fixed_context_and_measured_dtype() -> None:
    spec = load_model_spec()
    l1 = _l1()
    short = _target_batch(InferDecodePointSpec(context_len=1024), spec, "bf16", l1)
    long = _target_batch(InferDecodePointSpec(context_len=8192), spec, "bf16", l1)
    assert short is not None and long is not None and short > long
    assert _target_batch(InferPrefillPointSpec(), spec, "bf16", l1) == 1
    assert _target_batch(TrainPointSpec(), spec, "fp8_e4m3", l1) is None


@pytest.mark.parametrize("skip_ga4", [False, True])
def test_training_sweep_preserves_fixed_points_and_never_scales_ga(
    memory: dict[str, int], skip_ga4: bool
) -> None:
    cfg = load_benchmark_config(suite="standard")
    points = tuple(
        TrainPointSpec(micro_batch_size=b, seq_len=s, grad_accum_steps=ga)
        for b, s, ga in [(1, 2048, 1), (2, 4096, 1), (2, 4096, 4), (4, 4096, 1)]
    )
    calls = []

    def measure(p: TrainPointSpec, extra: bool) -> TrainRow | None:
        calls.append((p, extra))
        if skip_ga4 and p.grad_accum_steps == 4:
            # An unrelated OOM must not poison the GA=1 search.
            return None
        tokens = p.micro_batch_size * p.seq_len * p.grad_accum_steps
        memory["peak"] = 4 + p.micro_batch_size
        step_ms = 20.0 * p.micro_batch_size * p.grad_accum_steps
        rate = tokens * 1000 / step_ms
        return TrainRow(
            dtype="bf16",
            **p.model_dump(),
            tokens_per_step_per_gpu=tokens,
            global_tokens_per_step=tokens,
            flops_per_step_per_gpu=10e9 * step_ms,
            timing=TimingSummary.from_samples_ms([step_ms] * 30),
            time_per_micro_step_ms=step_ms / p.grad_accum_steps,
            tokens_per_sec_per_gpu=rate,
            tokens_per_sec_node=rate,
            achieved_tflops_per_gpu=10,
        )

    rows = run_batches(
        points,
        measure,
        cfg=cfg,
        spec=load_model_spec(),
        dtype="bf16",
        device=torch.device("cuda"),
        l1=_l1(),
    )
    assert calls[: len(points)] == [(p, False) for p in points]
    assert calls[len(points) :] == [(TrainPointSpec(micro_batch_size=6, seq_len=4096), True)]
    assert rows[-1].adaptive and rows[-1].peak_allocated_bytes == 10 * 1024**3
    search = rows[-1].batch_search
    assert search is not None and search.tested_batches == [2, 4, 6]
    assert search.stop_reason == "plateau"
    result = L4LLMResult(train_rows=rows)
    assert not _timing_findings(result, cfg.workload.stats)
    rows[-1].timing = TimingSummary.from_samples_ms([100, 200] * 20)
    (finding,) = _timing_findings(result, cfg.workload.stats)
    assert finding.severity == "warning" and rows[-1].regime_key in finding.detail


def _decode_series(
    *,
    suite: str = "standard",
    batch: int = 64,
    overrides: tuple[str, ...] = (),
    latency_ms: Callable[[int], float] = lambda _: 20.0,
    jitter: float = 0,
    graph_on_growth: bool = True,
    fail_on_growth: bool = False,
    l1: L1MicroResult | None,
) -> list[InferRow]:
    cfg = load_benchmark_config(suite=suite, dot_overrides=overrides)
    anchor = InferDecodePointSpec(batch_size=batch, context_len=4096)

    def measure(point: InferDecodePointSpec, extra: bool) -> InferRow:
        assert (point.context_len, point.gen_tokens) == (4096, 32)
        if fail_on_growth and extra:
            raise torch.cuda.OutOfMemoryError
        ms = latency_ms(point.batch_size)
        timing = TimingSummary.from_samples_ms([ms * (1 - jitter), ms * (1 + jitter)] * 15)
        per_user = 1000 / timing.p50_ms
        rate = point.batch_size * per_user
        return InferRow(
            phase="decode",
            dtype="bf16",
            kv_dtype="bf16",
            batch_size=point.batch_size,
            seq_or_context_len=point.context_len,
            gen_tokens=point.gen_tokens,
            kv_cache_gb_per_gpu=1,
            model_weights_gb_per_gpu=3.4,
            timing=timing,
            cuda_graph_enabled=not extra or graph_on_growth,
            tokens_per_sec_per_gpu=rate,
            tokens_per_sec_per_user=per_user,
            tokens_per_sec_node=rate,
        )

    rows = run_batches(
        (anchor,),
        measure,
        cfg=cfg,
        spec=load_model_spec(),
        dtype="bf16",
        device=torch.device("cuda"),
        l1=l1,
    )
    assert not rows[0].adaptive and all(row.adaptive for row in rows[1:])
    assert all(row.batch_search is None for row in rows[:-1])
    search = rows[-1].batch_search
    assert search and search.tested_batches == [row.batch_size for row in rows]
    assert all(
        a < b <= 2 * a
        for a, b in zip(search.tested_batches, search.tested_batches[1:], strict=False)
    )
    return rows


@pytest.mark.usefixtures("memory")
@pytest.mark.parametrize(
    ("suite", "overrides", "batches", "reason"),
    [
        ("quick", (), [8, 16, 32, 64, 128], "trial_limit"),
        (
            "quick",
            ("stages.l4_llm.adaptive_extra_trials=7",),
            [8, 16, 32, 64, 128, 256, 512],
            "batch_limit",
        ),
        ("standard", (), [8, 16, 32, 64, 96], "trial_limit"),
    ],
)
def test_decode_growth_is_bounded_by_trials_and_context(
    suite: str, overrides: tuple[str, ...], batches: list[int], reason: str
) -> None:
    rows = _decode_series(suite=suite, batch=8, overrides=overrides, l1=_l1())
    assert [r.batch_size for r in rows] == batches
    search = rows[-1].batch_search
    assert search and search.stop_reason == reason


@pytest.mark.usefixtures("memory")
@pytest.mark.parametrize(
    ("ms_per_request", "jitter", "graph", "reason", "count"),
    [
        (0.25, 0, True, "plateau", 3),
        (0.25, 0.1, True, "trial_limit", 5),
        (0.001, 0, True, "trial_limit", 5),
        (0.25, 0, False, "execution_changed", 2),
    ],
)
def test_flat_decode_requires_stable_comparable_measurements(
    ms_per_request: float, jitter: float, graph: bool, reason: str, count: int
) -> None:
    rows = _decode_series(
        latency_ms=lambda b: b * ms_per_request, jitter=jitter, graph_on_growth=graph, l1=_l1()
    )
    assert len(rows) == count
    assert all(
        r.tokens_per_sec_per_gpu == pytest.approx(rows[0].tokens_per_sec_per_gpu) for r in rows
    )
    search = rows[-1].batch_search
    assert search and search.stop_reason == reason


@pytest.mark.usefixtures("memory")
def test_declining_throughput_retains_the_last_measurement() -> None:
    rows = _decode_series(latency_ms=lambda b: b * b / 128, l1=_l1())
    first, last = rows
    assert first.tokens_per_sec_per_gpu > last.tokens_per_sec_per_gpu
    assert last.batch_search and last.batch_search.stop_reason == "throughput_drop"


@pytest.mark.parametrize(
    ("free_gib", "has_baseline", "batch", "ms", "oom", "reason"),
    [
        (2, True, 64, 20, False, "memory_limit"),
        (128, False, 64, 20, False, "missing_baseline"),
        (128, True, 64, 3000, False, "time_limit"),
        (128, True, 64, 20, True, "out_of_memory"),
        (128, True, 512, 20, False, "batch_limit"),
    ],
)
def test_decode_limits_preserve_the_fixed_workload(
    memory: dict[str, int],
    free_gib: int,
    has_baseline: bool,
    batch: int,
    ms: float,
    oom: bool,
    reason: str,
) -> None:
    memory["free"] = free_gib
    (row,) = _decode_series(
        batch=batch, latency_ms=lambda _: ms, fail_on_growth=oom, l1=_l1() if has_baseline else None
    )
    assert row.batch_search and row.batch_search.stop_reason == reason
