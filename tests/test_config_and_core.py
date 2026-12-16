"""Configuration, resource isolation, timing and result contracts."""

from __future__ import annotations

import os
import signal
import tempfile
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from itertools import repeat
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from bench.config import (
    BenchmarkConfig,
    StatisticalRigorConfig,
    list_reference_cards,
    list_suites,
    load_benchmark_config,
    load_model_spec,
    load_reference_card,
    load_suite_preset,
)
from bench.core import (
    AgentDigest,
    Anomaly,
    BenchmarkRunBundle,
    CpuMicroResult,
    CpuSpec,
    EnvironmentFingerprint,
    ExitCode,
    L0ProbeResult,
    L1MicroResult,
    RotatingBufferPool,
    RunManifest,
    ScratchManager,
    TimingSummary,
    benchmark_callable,
    compute_cold_cache_buffer_bytes,
)


def test_qwen3_1_7b_model_spec_and_offline_hf_config() -> None:
    spec = load_model_spec("qwen3_1_7b")
    assert spec.model_id == "qwen3_1_7b"
    assert spec.total_params == 1_720_574_976
    assert sum(count for _, _, _, count in spec.inference_projections) == 7
    assert spec.inference_gemm_rows("fp8_e4m3", 1) == 16
    assert spec.inference_gemm_rows("fp8_e4m3", 16) == 16
    assert spec.inference_gemm_rows("nvfp4", 1) == 1
    assert spec.linear_params == 1_720_451_072
    assert spec.non_embedding_params == 1_409_410_048
    assert spec.adamw_bytes_per_param("fp32") == 28
    assert spec.adamw_bytes_per_param("fp8_e4m3") == spec.adamw_bytes_per_param("bf16") == 14
    assert spec.train_step_bytes("bf16", 2) == 26 * spec.total_params
    assert spec.weight_bytes("fp32") == 4 * spec.total_params
    projections = spec.linear_params - spec.embedding_params
    assert spec.weight_bytes("fp8_e4m3") == 2 * spec.total_params - projections
    assert spec.weight_bytes("nvfp4") == 2 * spec.total_params - 1.4375 * projections
    assert spec.kv_cache_bytes_per_token("bf16") == 114_688
    assert spec.kv_cache_bytes_per_token("fp8_e4m3") == 57_344
    work, kv = spec.decode_work_per_request(1024, 16, "bf16")
    assert kv == 1032.5 * 114_688
    assert work == 2 * spec.linear_params + 4 * 28 * 16 * 128 * 1032.5
    assert pytest.approx(spec.train_flops_per_token(4096) / 1e9, rel=1e-4) == 11.7320

    # Prefill with logits_to_keep=1 saves lm_head FLOPs over full-seq logits
    pf_keep1 = spec.fwd_flops_per_token(8192, logits_to_keep=1)
    pf_full = spec.fwd_flops_per_token(8192, logits_to_keep=None)
    assert pf_keep1 < pf_full

    hf_cfg = spec.to_hf_config()
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert hf_cfg.hidden_size == 2048
    assert hf_cfg.num_hidden_layers == 28
    assert hf_cfg.num_key_value_heads == 8


def test_all_shipped_suites_and_reference_cards_validate() -> None:
    suites = list_suites()
    assert set(suites) == {"burn-in", "micro-only", "quick", "standard"}
    for sid in suites:
        preset = load_suite_preset(sid)
        assert preset.suite_id == sid
        cfg = load_benchmark_config(suite=sid)
        assert cfg.suite == sid
        assert len(cfg.config_sha256()) == 64

    # Check suite aliases
    assert load_suite_preset("quick-health").suite_id == "quick"
    assert load_suite_preset("standard-acceptance").suite_id == "standard"
    assert load_suite_preset("full-acceptance").suite_id == "burn-in"

    refs = list_reference_cards()
    assert set(refs) == {"amd_epyc_9575f", "amd_mi355x", "nvidia_b300_sxm", "nvidia_h200_sxm"}
    for rid in refs:
        card = load_reference_card(rid)
        assert card.ref_id == rid
        assert card.memory_bw_gbps > 0


def test_config_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENCH_RUN_NAME", "ambient")
    path = tmp_path / "config.toml"
    path.write_text('suite = "quick"')
    env = {"BENCH_SUITE": "micro-only"}
    micro = load_benchmark_config(suite="micro-only", environ={})
    assert micro.run_name == "auto"
    assert load_benchmark_config(config_path=path, environ=env) == micro
    standard = load_benchmark_config(environ={})
    for suite in ("standard", "auto"):
        assert load_benchmark_config(suite=suite, config_path=path, environ={}) == standard
        assert load_benchmark_config(suite=suite, environ=env) == standard
    assert load_benchmark_config(dot_overrides=["suite=micro-full"], environ={}) == micro

    cfg = load_benchmark_config(
        config_path=path,
        fs_mounts=["/tmp"],
        dot_overrides=["workload.dtypes=[bf16]", "workload.stats.target_cv_pct=0.75"],
        environ={
            "BENCH_WORKLOAD__SEED": "999",
            "BENCH_WORKLOAD__STATS__TARGET_CV_PCT": "3.0",
            "BENCH_workload": "{seed: 1}",
        },
    )
    assert cfg.suite == "quick"
    assert cfg.workload.seed == 999
    assert cfg.workload.stats.target_cv_pct == 0.75
    assert cfg.workload.dtypes == ("bf16",)
    assert cfg.stages.l1_micro.filesystem.mounts == ("/tmp",)
    with pytest.raises(ValueError, match="execution.device_ids"):
        load_benchmark_config(dot_overrides=["execution.device_ids=[0]"])


def test_autoscale_for_small_gpu_cpu_and_multi_gpu_cluster() -> None:
    std_cfg = load_benchmark_config(suite="standard")
    spec = load_model_spec("qwen3_1_7b")

    # 1. Single 16 GB GPU (like RTX 5080)
    scaled_16g, notes_16g = std_cfg.autoscale_for_hardware(
        free_vram_bytes=15 * 1024**3,
        free_ram_bytes=28 * 1024**3,
        gpu_count=1,
        model_spec=spec,
        supported_dtypes={"fp32", "tf32", "bf16", "fp16", "fp8_e4m3"},
    )
    assert scaled_16g.stages.l4_llm.dp_modes == ("single_gpu",)
    assert not scaled_16g.stages.l1_micro.run_collectives
    assert "nvfp4" not in scaled_16g.workload.dtypes
    assert [
        (p.micro_batch_size, p.seq_len, p.grad_accum_steps)
        for p in scaled_16g.stages.l4_llm.train_points
    ] == [(1, 256, 1)]
    assert len(scaled_16g.stages.l4_llm.infer_decode_points) >= 1
    assert notes_16g

    # 2. CPU-only host
    scaled_cpu, _ = std_cfg.autoscale_for_hardware(
        free_vram_bytes=None,
        free_ram_bytes=16 * 1024**3,
        gpu_count=0,
        model_spec=spec,
    )
    assert not scaled_cpu.stages.l1_micro.run_gpu
    assert not scaled_cpu.stages.l4_llm.use_cuda_graphs
    assert scaled_cpu.stages.l4_llm.dp_modes == ("single_gpu",)

    # 3. 8x 288 GB GPU cluster node preserves full DP8 DDP/FSDP2 and B=256 decode sweep
    scaled_8x288g, _ = std_cfg.autoscale_for_hardware(
        free_vram_bytes=270 * 1024**3,
        free_ram_bytes=1024 * 1024**3,
        gpu_count=8,
        model_spec=spec,
    )
    assert set(scaled_8x288g.stages.l4_llm.dp_modes) == {"single_gpu", "ddp", "fsdp2"}
    assert len(scaled_8x288g.stages.l4_llm.train_points) == len(std_cfg.stages.l4_llm.train_points)
    assert len(scaled_8x288g.stages.l4_llm.infer_decode_points) == len(
        std_cfg.stages.l4_llm.infer_decode_points
    )


def test_scratch_manager_isolates_mounts_on_interruption(tmp_path: Path) -> None:
    with ScratchManager("same") as scratch, scratch.mount(tmp_path) as outer:
        (outer / "keep").write_bytes(b"data")
        with (
            pytest.raises(KeyboardInterrupt),
            ScratchManager("same") as other,
            other.mount(tmp_path) as inner,
        ):
            (inner / "partial").touch()
            raise KeyboardInterrupt
        assert other.verify_clean() == (True, 0)

        mkdtemp = tempfile.mkdtemp

        def interrupted_create(*, prefix: str, dir: Path) -> str:
            path = mkdtemp(prefix=prefix, dir=dir)
            signal.raise_signal(signal.SIGINT)
            return path

        with (
            patch("tempfile.mkdtemp", interrupted_create),
            pytest.raises(KeyboardInterrupt),
            scratch.mount(tmp_path),
        ):
            pytest.fail("Interrupted acquisition must not start the workload")
        assert scratch.verify_clean() == (False, 4)
    assert scratch.verify_clean() == (True, 0)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("cache_mib", "free_mib", "expected_mib"),
    [(126, None, 1024), (256, None, 1024), (512, None, 2048), (256, 1000, 200)],
)
def test_eviction_buffer_respects_llc_and_available_memory(
    cache_mib: int, free_mib: int | None, expected_mib: int
) -> None:
    mib = 1024**2
    assert (
        compute_cold_cache_buffer_bytes(
            detected_llc_bytes=cache_mib * mib,
            free_mem_bytes=free_mib * mib if free_mib else None,
        )
        == expected_mib * mib
    )


@pytest.fixture
def timing_budget() -> StatisticalRigorConfig:
    return StatisticalRigorConfig(
        warmup_iters=2,
        min_warmup_ms=0,
        min_measure_iters=4,
        max_measure_iters=9,
        min_measure_ms=16,
        min_cold_cache_buffer_mb=16,
        repeat_noisy_cold_gpu=True,
    )


def test_cpu_latency_distribution(timing_budget: StatisticalRigorConfig) -> None:
    summary = benchmark_callable(lambda: sum(range(2000)), stats=timing_budget)
    assert timing_budget.min_measure_iters <= summary.iters <= timing_budget.max_measure_iters
    assert 0 < summary.min_ms <= summary.p50_ms <= summary.p99_ms <= summary.max_ms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A GPU is required")
def test_device_events_and_graph_replay(timing_budget: StatisticalRigorConfig) -> None:
    a, b = torch.randn(2, 512, 512, device="cuda", dtype=torch.bfloat16)
    pool = RotatingBufferPool(b, min_pool_bytes=8 * 1024**2)
    assert len(pool) >= 2
    cold = benchmark_callable(
        lambda: torch.matmul(a, pool.next()), stats=timing_budget, device="cuda:0"
    )
    graph = benchmark_callable(
        lambda: torch.matmul(a, b), stats=timing_budget, device="cuda:0", use_cudagraph=True
    )
    for summary in (cold, graph):
        assert summary.iters >= timing_budget.min_measure_iters
        assert summary.p50_ms > 0 and summary.repeats_per_sample == 1


type EventTimer = Callable[[StatisticalRigorConfig, Iterator[float], bool], TimingSummary]


@pytest.fixture
def event_timer(monkeypatch: pytest.MonkeyPatch) -> EventTimer:
    """Advance a simulated device clock on each launch, including warmups and eviction."""
    now = 0.0

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            self.timestamp = now

        def elapsed_time(self, end: Event) -> float:
            return end.timestamp - self.timestamp

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    def measure(
        stats: StatisticalRigorConfig, durations: Iterator[float], batch: bool
    ) -> TimingSummary:
        calls = evictions = 0

        def flush() -> None:
            nonlocal evictions, now
            evictions += 1
            now += 100

        def launch() -> None:
            nonlocal calls, now
            calls += 1
            assert evictions == (calls if stats.flush_llc_cache else 0)
            now += next(durations)

        result = benchmark_callable(
            launch,
            stats=stats,
            device="cuda",
            flusher=Mock(flush=flush) if stats.flush_llc_cache else None,
            batch_repeats=batch,
        )
        assert calls == result.warmup_iters + result.iters * result.repeats_per_sample
        return result

    return measure


@pytest.mark.parametrize(
    ("mode", "call_ms", "cold_limit", "repeats", "samples"),
    [
        ("batched", 8.0, 128, 1, 4),
        ("batched", 0.125, 128, 32, 4),
        ("batched", 1 / 128, 128, 256, 8),
        ("batched", 0.001, 128, 256, 9),
        ("single", 0.125, 128, 1, 9),
        ("cold", 8.0, 128, 1, 4),
        ("cold", 0.125, None, 1, 9),
        ("cold", 0.125, 64, 1, 64),
        ("cold", 0.125, 128, 1, 128),
    ],
)
def test_event_budget_counts_samples_and_timed_calls_only(
    event_timer: EventTimer,
    timing_budget: StatisticalRigorConfig,
    mode: str,
    call_ms: float,
    cold_limit: int | None,
    repeats: int,
    samples: int,
) -> None:
    stats = timing_budget.model_copy(
        update={"flush_llc_cache": mode == "cold", "max_cold_gpu_iters": cold_limit}
    )
    # Even with batching requested, a cold call needs its own eviction and event pair.
    result = event_timer(stats, repeat(call_ms), mode != "single")
    measured_ms = samples * repeats * call_ms
    assert result.iters == samples
    assert result.repeats_per_sample == repeats
    assert result.min_ms == pytest.approx(call_ms)
    assert result.p50_ms == pytest.approx(call_ms)
    assert result.max_ms == pytest.approx(call_ms)
    assert result.measured_ms == pytest.approx(measured_ms)
    assert result.meets_requirements(stats) == (measured_ms >= stats.min_measure_ms)
    assert result.cold_trial_p50_ms is None


@pytest.mark.parametrize(
    ("policy", "first_count", "second"),
    [
        pytest.param({"flush_llc_cache": False}, 9, [], id="hot-no-retry"),
        pytest.param({"repeat_noisy_cold_gpu": False}, 9, [], id="cold-no-retry"),
        pytest.param({"adaptive_cv_stop": False}, 4, [5.0] * 4, id="fixed-budget"),
        pytest.param({}, 9, [5.0] * 4, id="stable-retry"),
        pytest.param({}, 9, [20.0] + [5.0] * 8, id="noisy-retry"),
    ],
)
def test_cv_budget_and_pooled_trial_distribution(
    event_timer: EventTimer,
    timing_budget: StatisticalRigorConfig,
    policy: dict[str, bool],
    first_count: int,
    second: list[float],
) -> None:
    stats = timing_budget.model_copy(update={"max_cold_gpu_iters": 128, **policy})
    # Duration is met immediately. Noise can consume the ordinary budget, not the extension.
    warmup = [500.0] * stats.warmup_iters
    first = [20.0] + [4.0] * (first_count - 1)
    calls = warmup + first + (warmup + second if second else [])
    result = event_timer(stats, iter(calls), False)
    expected = TimingSummary.from_samples_ms(
        first + second, warmup_iters=len(warmup) * (2 if second else 1)
    )
    if second:
        expected = expected.model_copy(update={"cold_trial_p50_ms": (4.0, 5.0)})
        assert result.cold_p50_spread_pct == pytest.approx(200 / 9)
    else:
        assert result.cold_p50_spread_pct is None
    assert result == expected
    assert not result.meets_requirements(stats)


def test_core_result_bundle_roundtrip() -> None:
    fp = EnvironmentFingerprint(
        hostname="test-node",
        os_release="Ubuntu",
        kernel_version="6.18",
        python_version="3.12",
    )
    l0 = L0ProbeResult(
        timestamp_utc="2026-12-13T00:00:00Z",
        backend="cpu",
        cpu=CpuSpec(
            vendor="AuthenticAMD",
            brand="Test CPU",
            arch="x86_64",
            physical_cores=16,
            logical_cpus=32,
            total_ram_bytes=32 * 1024**3,
            free_ram_bytes=24 * 1024**3,
        ),
        fingerprint=fp,
    )
    l1 = L1MicroResult(cpu=CpuMicroResult(stream_triad_gbps=65.4))
    anomaly = Anomaly(
        code="GOV_POWERSAVE",
        severity="warning",
        target="cpu",
        detail="CPU governor is powersave",
        remediation="Set cpupower frequency-set -g performance",
    )
    cfg = BenchmarkConfig()
    manifest = RunManifest(
        run_id="test_run_01",
        created_at_utc="2026-12-13T00:00:00Z",
        config_sha256=cfg.config_sha256(),
        resolved_config=cfg.model_dump(mode="json"),
        fingerprint=fp,
    )
    digest = AgentDigest(
        run_id="test_run_01",
        status="completed_with_warnings",
        exit_code=int(ExitCode.COMPLETED_WITH_WARNINGS),
        duration_seconds=1.2,
        scratch_cleaned=True,
        residual_scratch_bytes=0,
        discovered_hardware={"cpu": "Test CPU"},
        headline_kpis={"stream_triad_gbps": 65.4},
        anomalies=[anomaly],
    )
    bundle = BenchmarkRunBundle(
        manifest=manifest,
        l0=l0,
        l1=l1,
        anomalies=[anomaly],
        digest=digest,
    )
    raw_json = bundle.model_dump_json()
    reloaded = BenchmarkRunBundle.model_validate_json(raw_json)
    assert reloaded.digest.exit_code == 2
    assert reloaded.l1 is not None and reloaded.l1.cpu.stream_triad_gbps == 65.4
    assert TimingSummary.from_samples_ms([1.0, 2.0, 3.0]).p50_ms == 2.0
