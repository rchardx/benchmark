"""Unit tests for Wave-1 configuration, YAML presets, core models, timer, and scratch manager."""

from __future__ import annotations

import os
import signal
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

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


def test_timer_and_cold_cache_sizing() -> None:
    # Verify MI355X 256 MiB MALL -> >= 1024 MiB cold-cache eviction buffer
    mall_256m = 256 * 1024 * 1024
    buf_bytes = compute_cold_cache_buffer_bytes(
        min_buffer_mb=1024, llc_multiplier=4.0, detected_llc_bytes=mall_256m
    )
    assert buf_bytes >= 1024 * 1024 * 1024

    stats = StatisticalRigorConfig(
        warmup_iters=2,
        min_warmup_ms=5.0,
        min_measure_iters=5,
        max_measure_iters=15,
        min_measure_ms=10.0,
        target_cv_pct=5.0,
        flush_llc_cache=True,
        min_cold_cache_buffer_mb=16,
    )
    acc = 0

    def _work() -> None:
        nonlocal acc
        acc += sum(range(2000))

    summary_cpu = benchmark_callable(_work, stats=stats, device="cpu")
    assert summary_cpu.iters >= 5
    assert summary_cpu.p50_ms > 0.0
    assert summary_cpu.min_ms <= summary_cpu.p50_ms <= summary_cpu.max_ms

    import torch

    if torch.cuda.is_available():
        a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        pool = RotatingBufferPool(b, min_pool_bytes=8 * 1024 * 1024)
        assert len(pool) >= 2
        summary_gpu = benchmark_callable(
            lambda: torch.matmul(a, pool.next()), stats=stats, device="cuda:0"
        )
        assert summary_gpu.iters >= 5
        assert summary_gpu.p50_ms > 0.0
        summary_graph = benchmark_callable(
            lambda: torch.matmul(a, b),
            stats=stats,
            device="cuda:0",
            use_cudagraph=True,
        )
        assert summary_graph.p50_ms > 0.0


@pytest.mark.parametrize(
    ("call_ms", "batch_repeats", "cold", "repeats", "samples"),
    [
        (0.125, True, False, 32, 4),  # short kernel: 4 ms per event pair
        (8.0, True, False, 1, 4),  # slow kernel: still require four samples
        (1 / 128, True, False, 256, 8),  # repeat cap: collect more samples for duration
        (0.001, True, False, 256, 9),  # stop at the sample cap even below duration
        (0.125, False, False, 1, 9),  # stateful callers do not opt in
        (0.125, True, True, 1, 9),  # never reuse warmed data between evictions
    ],
)
def test_gpu_event_sampling(
    monkeypatch: pytest.MonkeyPatch,
    call_ms: float,
    batch_repeats: bool,
    cold: bool,
    repeats: int,
    samples: int,
) -> None:
    """Model GPU time by counting launches; no GPU or wall-clock sleeps required."""
    import torch

    calls = 0

    def work() -> None:
        nonlocal calls
        calls += 1

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            self.timestamp = calls

        def elapsed_time(self, end: Event) -> float:
            return (end.timestamp - self.timestamp) * call_ms

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    stats = StatisticalRigorConfig(
        warmup_iters=2,
        min_warmup_ms=0,
        min_measure_iters=4,
        max_measure_iters=9,
        min_measure_ms=16,
        adaptive_cv_stop=batch_repeats,
        flush_llc_cache=cold,
    )
    flusher = Mock() if cold else None
    summary = benchmark_callable(
        work, stats=stats, device="cuda", flusher=flusher, batch_repeats=batch_repeats
    )
    assert summary.iters == samples
    assert summary.repeats_per_sample == repeats
    assert summary.p50_ms == pytest.approx(call_ms)
    assert summary.measured_ms == pytest.approx(samples * repeats * call_ms)
    assert calls == summary.warmup_iters + samples * repeats
    if flusher is not None:
        assert flusher.flush.call_count == samples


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
