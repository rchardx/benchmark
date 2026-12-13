"""Physical invariants for single-device batch scaling, without GPU allocations."""

from __future__ import annotations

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
    assert not load_benchmark_config(suite="quick").stages.l4_llm.adaptive_batch
    assert load_benchmark_config(suite="standard").stages.l4_llm.adaptive_batch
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
        return TrainRow(
            dtype="bf16",
            **p.model_dump(),
            tokens_per_step_per_gpu=tokens,
            global_tokens_per_step=tokens,
            flops_per_step_per_gpu=1e12,
            timing=TimingSummary.from_samples_ms([20.0 * p.micro_batch_size] * 30),
            time_per_micro_step_ms=20,
            tokens_per_sec_per_gpu=204800,
            tokens_per_sec_node=204800,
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


@pytest.mark.parametrize(
    ("case", "reason", "count"),
    [
        ("memory", "memory_limit", 1),
        ("missing", "missing_baseline", 1),
        ("slow", "time_limit", 1),
        ("oom", "out_of_memory", 1),
        ("graph", "execution_changed", 2),
        ("drop", "throughput_drop", 2),
        ("growing", "trial_limit", 4),
        ("noisy", "trial_limit", 4),
        ("short", "trial_limit", 4),
        ("cap", "batch_limit", 1),
    ],
)
def test_decode_limits_and_inconclusive_evidence(
    memory: dict[str, int], case: str, reason: str, count: int
) -> None:
    cfg = load_benchmark_config(suite="standard")
    anchor = InferDecodePointSpec(batch_size=512 if case == "cap" else 64, context_len=4096)

    def measure(p: InferDecodePointSpec, extra: bool) -> InferRow:
        assert (p.context_len, p.gen_tokens) == (4096, 32)
        if case == "oom" and extra:
            raise torch.cuda.OutOfMemoryError
        if case == "memory":
            memory["free"] = 2
        tok_s = 1000.0
        if case == "drop" and extra:
            tok_s *= 0.5
        if case == "growing":
            tok_s *= p.batch_size
        timing = TimingSummary.from_samples_ms([20.0] * 30)
        if case == "slow":
            timing = TimingSummary.from_samples_ms([3000.0] * 30)
        if case == "noisy":
            timing.cv_pct = 10
        if case == "short":
            timing = TimingSummary.from_samples_ms([0.1] * 30)
        return InferRow(
            phase="decode",
            dtype="bf16",
            kv_dtype="bf16",
            batch_size=p.batch_size,
            seq_or_context_len=p.context_len,
            gen_tokens=32,
            kv_cache_gb_per_gpu=1,
            model_weights_gb_per_gpu=3.4,
            timing=timing,
            cuda_graph_enabled=not (case == "graph" and extra),
            tokens_per_sec_per_gpu=tok_s,
            tokens_per_sec_per_user=tok_s / p.batch_size,
            tokens_per_sec_node=tok_s,
        )

    rows = run_batches(
        (anchor,),
        measure,
        cfg=cfg,
        spec=load_model_spec(),
        dtype="bf16",
        device=torch.device("cuda"),
        l1=None if case == "missing" else _l1(),
    )
    assert len(rows) == count
    assert not rows[0].adaptive and all(r.adaptive for r in rows[1:])
    search = rows[-1].batch_search
    assert search is not None and search.stop_reason == reason
    assert search.tested_batches == [r.batch_size for r in rows]
    assert all(
        a < b <= 2 * a
        for a, b in zip(search.tested_batches, search.tested_batches[1:], strict=False)
    )
