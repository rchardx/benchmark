"""Optimizer steps, gradient accumulation and data parallel measurements."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal
from unittest.mock import Mock, patch

import pytest
import torch

from bench.config.schemas import (
    BenchmarkConfig,
    ExecutionTopologyConfig,
    L4StageConfig,
    ModelSpec,
    StatisticalRigorConfig,
    SuiteStagesConfig,
    TrainPointSpec,
    WorkloadConfig,
)
from bench.core.models import (
    Anomaly,
    CollectivePointRow,
    CollectivesResult,
    CpuMicroResult,
    L0ProbeResult,
    L1MicroResult,
    TimingSummary,
    TrainRow,
)
from bench.llmbench import (
    run_distributed_dp_benchmark,
    train,
)
from bench.probe.auto_discover import discover_gpus


@pytest.mark.parametrize("impl", ["single", "foreach", "fused"])
def test_adamw_implementation_updates_parameters(
    impl: Literal["single", "foreach", "fused"],
) -> None:
    weight = torch.nn.Parameter(torch.full((16,), 1.0))
    optimizer = train.make_adamw(
        BenchmarkConfig(workload=WorkloadConfig(adamw_impl=impl)), [weight]
    )
    assert optimizer.defaults["fused"] == (impl == "fused")
    assert optimizer.defaults["foreach"] == (impl == "foreach")
    weight.grad = torch.ones_like(weight)
    optimizer.step()
    assert (weight < 1.0).all()


def test_training_phases_sum_microbatches_before_taking_step_medians() -> None:
    model = torch.nn.Linear(1, 1)
    step = train._TrainStep(
        model, train.make_adamw(BenchmarkConfig(), model.parameters()), torch.zeros(1), 2
    )
    step.stamps = [
        [int(n * 1e6) for n in times]
        for times in [
            [0, 100, 200, 300, 400, 500],
            [0, 1, 3, 6, 10, 15],
            [0, 3, 8, 9, 10, 17],
        ]
    ]
    phases = step.phases(2)
    assert (phases.forward_ms, phases.backward_ms, phases.optimizer_ms) == (4, 6, 6)


@pytest.fixture
def reference_step(cpu_l0: L0ProbeResult, tiny_qwen: ModelSpec) -> TrainRow:
    return train._build_train_row(
        model_spec=tiny_qwen,
        dtype="fp32",
        parallel_mode="single_gpu",
        world_size=1,
        pt=TrainPointSpec(micro_batch_size=2, seq_len=128),
        timing=TimingSummary.from_samples_ms([8.0]),
        device=torch.device("cpu"),
        l0=cpu_l0,
        l1=None,
        liger_enabled=False,
        compiled=False,
    )


def test_step_baselines_require_unique_comparable_measurements(reference_step: TrainRow) -> None:
    for flag in ("adaptive", "compiled", "checkpointed"):
        excluded = reference_step.model_copy(update={flag: True})
        assert not train._step_baselines([excluded])
    assert not train._step_baselines([reference_step, reference_step.model_copy()])


@pytest.mark.parametrize(
    ("visible", "sweep", "report_single", "sizes"),
    [(8, False, True, [8]), (8, True, True, [2, 4, 8]), (6, True, False, [2, 4, 6])],
)
def test_dp_scaling_across_rank_counts(
    monkeypatch: pytest.MonkeyPatch,
    cpu_l0: L0ProbeResult,
    tiny_qwen: ModelSpec,
    reference_step: TrainRow,
    visible: int,
    sweep: bool,
    report_single: bool,
    sizes: list[int],
) -> None:
    point = TrainPointSpec(
        micro_batch_size=reference_step.micro_batch_size, seq_len=reference_step.seq_len
    )
    stage = L4StageConfig(
        train_points=(point,),
        dp_modes=("single_gpu", "ddp", "fsdp2") if report_single else ("ddp", "fsdp2"),
        sweep_dp_sizes=sweep,
    )
    cfg = BenchmarkConfig(
        workload=WorkloadConfig(dtypes=("fp32", "fp16")),
        stages=SuiteStagesConfig(l4_llm=stage),
    )
    cpu_l0.backend, cpu_l0.gpus, _ = discover_gpus(mock_gpus=visible)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    # FP16 has no comparable single-device result at this shape.
    measured: list[str] = []

    def single(*, dtype: str, **kwargs: Any) -> tuple[list[TrainRow], list[Anomaly]]:
        measured.append(dtype)
        return ([reference_step] if dtype == reference_step.dtype else []), []

    monkeypatch.setattr(train, "_run_single_device_training_for_dtype", single)

    # Model slowest-rank measurements on either side of the single-device latency.
    def spawn(fn: object, *, args: tuple[Any, ...], **kwargs: Any) -> None:
        records = [
            {
                "mode": mode,
                "pt": point.model_dump(),
                "timing": TimingSummary.from_samples_ms([ms]).model_dump(),
                "phases": {"forward_ms": 2, "backward_ms": ms - 3, "optimizer_ms": 1},
                "liger_enabled": False,
            }
            for mode, ms in (("ddp", 10.0), ("fsdp2", 6.0))
        ]
        Path(args[-1]).write_text(json.dumps(records), encoding="utf-8")

    monkeypatch.setattr(train.mp, "spawn", spawn)
    # Only two-rank DDP has a matching collective, with 10 ms isolated latency.
    weight_bytes = tiny_qwen.weight_bytes("fp32")
    ar = CollectivePointRow(
        collective="AllReduce",
        ranks=2,
        size_bytes=weight_bytes,
        algbw_gbps=weight_bytes / 1e7,
        busbw_gbps=weight_bytes / 1e7,
        latency_p50_us=10000.0,
    )
    l1 = L1MicroResult(cpu=CpuMicroResult(), collectives=CollectivesResult(rows=[ar]))
    rows, _ = train.run_l4_training(cfg, tiny_qwen, cpu_l0, l1)
    assert sorted(measured) == sorted(cfg.workload.dtypes)
    assert [r for r in rows if r.world_size == 1] == ([reference_step] if report_single else [])
    distributed = [r for r in rows if r.world_size > 1]
    assert sorted((r.dtype, r.parallel_mode, r.world_size) for r in distributed) == sorted(
        (dt, mode, size)
        for dt in cfg.workload.dtypes
        for mode in ("ddp", "fsdp2")
        for size in sizes
    )
    for row in distributed:
        if row.dtype != reference_step.dtype:
            assert row.weak_scaling_efficiency_pct is None
            assert row.exposed_comm_ms is None and row.comm_overlap_pct is None
            continue
        baseline_ms = reference_step.timing.p50_ms
        assert row.weak_scaling_efficiency_pct == pytest.approx(
            100 * baseline_ms / row.timing.p50_ms
        )
        assert row.exposed_comm_ms == pytest.approx(max(0, row.timing.p50_ms - baseline_ms))
        if row.parallel_mode == "ddp" and row.world_size == 2:
            assert row.comm_overlap_pct == pytest.approx(80)
        else:
            assert row.comm_overlap_pct is None


@pytest.mark.parametrize("local_success", [True, False])
def test_dp_fp8_conversion_failure_on_any_rank_skips_before_wrapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, local_success: bool, tiny_qwen: ModelSpec
) -> None:
    def peer_failed(ready: torch.Tensor, *, op: object) -> None:
        assert op == train.dist.ReduceOp.MIN and ready.item() == int(local_success)
        ready.zero_()

    cfg = BenchmarkConfig(
        execution=ExecutionTopologyConfig(inject_comm_env={"NCCL_P2P_DISABLE": "1"})
    )

    def init(**kwargs: object) -> None:
        assert os.environ["NCCL_P2P_DISABLE"] == "1"

    monkeypatch.setattr(train.dist, "init_process_group", init)
    monkeypatch.setattr(train.dist, "destroy_process_group", Mock())
    monkeypatch.setattr(train.dist, "all_reduce", peer_failed)
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(train, "_resolve_train_torch_dtype", Mock(return_value=torch.bfloat16))
    monkeypatch.setattr(train, "build_synthetic_causal_lm", Mock(return_value=(Mock(), False)))
    convert = Mock(return_value=local_success)
    monkeypatch.setattr(train, "_apply_optional_fp8_training", convert)
    result = tmp_path / "results.json"
    with patch.dict(os.environ):
        train._dp_worker_entry(
            0,
            2,
            12345,
            "gloo",
            cfg.model_dump(),
            tiny_qwen.model_dump(),
            ("ddp", "fsdp2"),
            "fp8_e4m3",
            str(result),
        )
    assert convert.call_count == 2
    assert json.loads(result.read_text(encoding="utf-8")) == []


def test_multi_rank_gloo_ddp_and_fsdp2_weak_scaling_math(
    cpu_l0: L0ProbeResult, tiny_qwen: ModelSpec
) -> None:
    """Verify 2-rank gloo DDP (`no_sync()` ga=1 vs ga=4) and FSDP2 weak-scaling on tiny Qwen3."""
    tiny_spec = tiny_qwen
    l0 = cpu_l0
    l1 = L1MicroResult(cpu=CpuMicroResult(stream_triad_gbps=55.0, compute_tflops={"fp32": 1.5}))
    cfg = BenchmarkConfig(
        workload=WorkloadConfig(
            dtypes=("fp32",),
            stats=StatisticalRigorConfig(
                warmup_iters=1,
                min_warmup_ms=0.0,
                min_measure_iters=3,
                max_measure_iters=4,
                min_measure_ms=10.0,
                flush_llc_cache=False,
            ),
            use_liger_kernel=False,
        ),
        stages=SuiteStagesConfig(
            l4_llm=L4StageConfig(
                train_points=(
                    TrainPointSpec(micro_batch_size=2, seq_len=128, grad_accum_steps=1),
                    TrainPointSpec(micro_batch_size=2, seq_len=128, grad_accum_steps=4),
                ),
            )
        ),
    )

    dp_rows = run_distributed_dp_benchmark(
        cfg,
        tiny_spec,
        l0,
        l1,
        world_size=2,
        backend="gloo",
        modes=("ddp", "fsdp2"),
        dtype="fp32",
    )
    assert len(dp_rows) == 4

    by_key = {(r.parallel_mode, r.grad_accum_steps): r for r in dp_rows}
    ddp_ga1 = by_key[("ddp", 1)]
    ddp_ga4 = by_key[("ddp", 4)]
    fsdp_ga1 = by_key[("fsdp2", 1)]
    fsdp_ga4 = by_key[("fsdp2", 4)]

    # DDP with `no_sync()` sends 1 AllReduce per optimizer step regardless of grad_accum_steps
    w_fp32_gb = tiny_spec.weight_bytes("fp32") / 1e9
    expected_ddp_bus_gb = 2.0 * (1.0 / 2.0) * w_fp32_gb
    assert ddp_ga1.comm_bus_volume_gb_per_step == pytest.approx(expected_ddp_bus_gb)
    assert ddp_ga4.comm_bus_volume_gb_per_step == pytest.approx(expected_ddp_bus_gb)

    # FSDP2 sends (2 * ga + 1) * ((N - 1) / N) * W per step
    assert fsdp_ga1.comm_bus_volume_gb_per_step == pytest.approx(3.0 * 0.5 * w_fp32_gb)
    assert fsdp_ga4.comm_bus_volume_gb_per_step == pytest.approx(9.0 * 0.5 * w_fp32_gb)

    for row in dp_rows:
        assert row.world_size == 2
        assert row.global_tokens_per_step == 2 * row.tokens_per_step_per_gpu
        assert row.tokens_per_sec_node == pytest.approx(2.0 * row.tokens_per_sec_per_gpu)
        assert row.weak_scaling_efficiency_pct is not None
        assert row.weak_scaling_efficiency_pct > 0.0
        assert row.exposed_comm_ms is not None and row.exposed_comm_ms >= 0.0
        assert row.comm_overlap_pct is None  # CPU STREAM bandwidth is not collective bandwidth.
        assert row.empirical_mfu_pct == pytest.approx(row.achieved_tflops_per_gpu / 1.5 * 100.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 projections require a GPU")
@pytest.mark.usefixtures("gpu_toolchain")
def test_compiled_fp8_linear_preserves_outputs_and_gradients_across_batches() -> None:
    if torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Requires CUDA FP8 GEMM support")
    pytest.importorskip("torchao.float8")
    torch.manual_seed(10)
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    )
    assert train._apply_optional_fp8_training(model, "fp8_e4m3")
    weight = next(model.parameters())
    inputs = [
        torch.randn((b, s, 128), device="cuda", dtype=weight.dtype, requires_grad=True)
        for b, s in ((1, 64), (2, 128))
    ]

    def evaluate(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = model(x)
        return (out.detach(), *torch.autograd.grad(out, (x, weight), torch.ones_like(out)))

    expected = [evaluate(x) for x in inputs]
    train._compile_fp8_linears(model)
    for x, ref in zip(inputs, expected, strict=True):
        torch.testing.assert_close(evaluate(x), ref)
