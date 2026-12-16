"""Operator compatibility, roofline closure and inference measurements."""

from __future__ import annotations

import os
import time
from functools import partial
from typing import Any, Literal
from unittest.mock import Mock, patch

import pytest
import torch

from bench.config import load_benchmark_config, load_model_spec
from bench.config.schemas import (
    BenchmarkConfig,
    ExecutionTopologyConfig,
    InferPrefillPointSpec,
    L2StageConfig,
    L4StageConfig,
    ModelSpec,
    StatisticalRigorConfig,
    SuiteStagesConfig,
    TrainPointSpec,
    WorkloadConfig,
)
from bench.core.models import (
    CollectivePointRow,
    CollectivesResult,
    CommOverlapRow,
    CpuMicroResult,
    GemmShape,
    GpuMicroResult,
    InferRow,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L4LLMResult,
    LossShape,
    MLPShape,
    OpBenchRow,
    OpShape,
    OptimizerShape,
    TimingSummary,
    TokenShape,
    TrainRow,
    measured_ceilings,
)
from bench.llmbench import (
    infer,
)
from bench.microbench.network.suite import run_local_ranks
from bench.opbench import measure_stream_overlap, run_l2_opbench
from bench.opbench import suite as opbench
from bench.probe.auto_discover import discover_gpus
from bench.roofline import run_l3_roofline
from bench.roofline.predictor import _estimate_exposed_comm_ms


def _fast_stats(*, flush_llc: bool = True, min_cold_mb: int = 32) -> StatisticalRigorConfig:
    return StatisticalRigorConfig(
        warmup_iters=2,
        min_warmup_ms=5.0,
        min_measure_iters=4,
        max_measure_iters=8,
        min_measure_ms=10.0,
        adaptive_cv_stop=True,
        target_cv_pct=2.0,
        flush_llc_cache=flush_llc,
        min_cold_cache_buffer_mb=min_cold_mb,
        cold_cache_llc_multiplier=1.5,
    )


def test_l2_opbench_cpu_graceful_dtype_filtering_and_stream_overlap(
    cpu_l0: L0ProbeResult, tiny_qwen: ModelSpec
) -> None:
    """CPU-only hosts must skip FP8/NVFP4 cleanly and run all L2 operator categories."""
    l0 = cpu_l0
    l1 = L1MicroResult(
        cpu=CpuMicroResult(
            stream_triad_gbps=60.0,
            compute_tflops={"bf16": 2.0, "fp32": 1.5},
            eager_dispatch_latency_us=3.0,
        )
    )
    spec = tiny_qwen
    cfg = BenchmarkConfig(
        workload=WorkloadConfig(
            dtypes=("bf16", "fp8_e4m3", "nvfp4"),
            stats=_fast_stats(flush_llc=False),
            use_liger_kernel=False,
        ),
        stages=SuiteStagesConfig(
            l2_opbench=L2StageConfig(
                enabled=True,
                token_counts=(256,),
                seq_lengths=(256,),
                run_comm_overlap=False,
            )
        ),
    )

    l2_res, anomalies = run_l2_opbench(cfg, spec, l0, l1)
    # A live CPU may outperform the fixture's L1 ceiling; only those GEMMs should warn.
    cv_margin = 1 + cfg.workload.stats.target_cv_pct / 100
    expected_warnings = {
        ("GEMM_EXCEEDS_L1", f"l2_opbench.{r.dtype}")
        for r in l2_res.ops
        if r.category == "gemm" and r.achieved_tflops > l1.cpu.compute_tflops[r.dtype] * cv_margin
    }
    assert {(a.code, a.target) for a in anomalies if a.severity == "warning"} == expected_warnings
    assert any(a.code == "L2_TIMING_UNCONVERGED" for a in anomalies) == any(
        not op.timing.meets_requirements(cfg.workload.stats) for op in l2_res.ops
    )
    optimizer = next(op for op in l2_res.ops if op.op_name == "adamw_step")
    assert optimizer.dtype == "bf16" and isinstance(optimizer.shape, OptimizerShape)
    assert optimizer.bytes_accessed == 14 * optimizer.shape.N_params
    categories = {r.category for r in l2_res.ops}
    assert categories == {"gemm", "attention", "norm_act_rope", "loss", "optimizer"}
    assert all(r.dtype in {"bf16", "fp32"} for r in l2_res.ops)
    assert all(r.timing.p50_ms > 0.0 for r in l2_res.ops)

    a = torch.randn((256, 256))
    b = torch.randn((256, 256))
    ov = measure_stream_overlap(lambda: a @ b, lambda: a + b, warmup_iters=1, measure_iters=4)
    assert ov.serial_sum_ms == pytest.approx(ov.gemm_alone_ms + ov.comm_alone_ms)
    assert 0.0 <= ov.overlap_efficiency_pct <= 100.0
    assert ov.sm_contention_slowdown_pct >= 0.0


def test_configured_overlap_uses_a_real_process_group(
    monkeypatch: pytest.MonkeyPatch, cpu_l0: L0ProbeResult, tiny_qwen: ModelSpec
) -> None:
    cfg = BenchmarkConfig(
        execution=ExecutionTopologyConfig(inject_comm_env={"GLOO_SOCKET_IFNAME": "lo"}),
        workload=WorkloadConfig(stats=_fast_stats()),
        stages=SuiteStagesConfig(
            l2_opbench=L2StageConfig(overlap_msg_sizes_bytes=(4096, 96 * 1024**2, 16384))
        ),
    )
    l0 = cpu_l0
    l0.backend, l0.gpus, _ = discover_gpus(mock_gpus=2)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: False)
    run = partial(
        opbench._benchmark_multi_gpu_overlaps,
        cfg=cfg,
        model_spec=tiny_qwen,
        l0=l0,
        device=torch.device("cuda:0"),
    )
    assert run() == []

    # Use the same local launcher with two real Gloo ranks on CPU.
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "missing_interface")

    def launch(
        measure: Any, *, world_size: int, backend: str, extra_env: dict[str, str]
    ) -> list[CommOverlapRow]:
        assert world_size == 2 and backend == "nccl"
        return run_local_ranks(measure, world_size=world_size, backend="gloo", extra_env=extra_env)

    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: True)
    monkeypatch.setattr(opbench, "run_local_ranks", launch)
    rows = run()
    assert os.environ["GLOO_SOCKET_IFNAME"] == "missing_interface"
    assert [(r.collective, r.ranks, r.msg_size_bytes) for r in rows] == [
        ("all_reduce", 2, 4096),
        ("all_gather", 2, 96 * 1024**2),
        ("reduce_scatter", 2, 96 * 1024**2),
        ("all_reduce", 2, 16384),
    ]
    assert all(r.comm_alone_ms > 0 and r.gemm_alone_ms > 0 for r in rows)


@pytest.fixture
def cpu_ceiling() -> L1MicroResult:
    return L1MicroResult(cpu=CpuMicroResult(stream_triad_gbps=80, compute_tflops={"bf16": 12}))


def _operator(name: str, shape: OpShape) -> OpBenchRow:
    return OpBenchRow(
        op_name=name,
        shape=shape,
        dtype="bf16",
        category="gemm" if isinstance(shape, GemmShape) else "norm_act_rope",
        flops=1e12,
        bytes_accessed=1e9,
        arithmetic_intensity=1000,
        timing=TimingSummary.from_samples_ms([62.5]),
        achieved_tflops=16,
        achieved_gbps=16,
        kernel_efficiency_pct=130,
    )


def test_roofline_does_not_promote_faster_operators_or_invent_missing_ceilings(
    cpu_l0: L0ProbeResult,
    cpu_ceiling: L1MicroResult,
) -> None:
    cfg = load_benchmark_config(suite="quick")
    l0 = cpu_l0
    l0.cpu.derived_dense_tflops_spec = {"bf16": 20.0, "fp32": 10.0}
    l0.cpu.derived_mem_bw_spec_gbps = 100.0
    l1 = cpu_ceiling
    spec = load_model_spec()
    op = _operator("qkv_proj", GemmShape(M=4096, K=2048, N=4096))
    legacy = op.model_dump(exclude={"shape"})
    assert OpBenchRow.model_validate({**legacy, "shape_desc": "N=4096,M=4096,K=2048"}) == op
    l2 = L2OpResult(ops=[op])
    assert measured_ceilings(l1, gpu=True, dtype="bf16") == (None, None)
    assert measured_ceilings(l1, gpu=False, dtype="fp32") == (None, 80)
    result, _ = run_l3_roofline(cfg, spec, l0, l1, l2)
    assert [(r.dtype, r.empirical_mamf_tflops) for r in result.ridge_points] == [("bf16", 12)]
    missing, _ = run_l3_roofline(cfg, spec, l0, None, l2)
    assert not missing.ridge_points and not missing.predictions


def test_training_uses_only_compatible_timings_and_efficiencies(
    cpu_l0: L0ProbeResult, cpu_ceiling: L1MicroResult
) -> None:
    cfg = load_benchmark_config(suite="quick")
    spec = load_model_spec()
    l0 = cpu_l0
    l1 = cpu_ceiling
    d = spec.arch.hidden_size
    incompatible = [
        _operator("qkv_proj", GemmShape(M=4096, K=d, N=1)),
        _operator("rmsnorm", LossShape(M=4096, D=d, V=32)),
        _operator("rmsnorm", MLPShape(M=4096, D=d, Dff=64)),
    ]
    baseline = run_l3_roofline(cfg, spec, l0, l1)
    assert run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=incompatible)) == baseline
    valid = _operator("rmsnorm", TokenShape(M=4096, D=d))
    clean = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=[valid]))
    assert clean != baseline
    mixed = L2OpResult(ops=[*incompatible, valid])
    assert run_l3_roofline(cfg, spec, l0, l1, mixed) == clean


def test_decode_requires_every_physical_projection(
    cpu_l0: L0ProbeResult, cpu_ceiling: L1MicroResult
) -> None:
    cfg = load_benchmark_config(suite="quick")
    spec = load_model_spec()
    l0 = cpu_l0
    l1 = cpu_ceiling
    m = cfg.stages.l4_llm.infer_decode_points[0].batch_size
    ops = [
        _operator(name, GemmShape(N=n, M=m, K=k)) for name, k, n, _ in spec.inference_projections
    ]
    result, _ = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=ops))
    (prediction,) = [
        p for p in result.predictions if p.workload_type == "decode" and p.uses_l2_projections
    ]
    assert prediction.l2_projections_converged is False
    for op in ops:
        op.timing = TimingSummary.from_samples_ms([62.5] * 20)
    stable, _ = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=ops))
    (matched,) = [p for p in stable.predictions if p.key == prediction.key]
    assert (
        matched.l2_projections_converged is True and matched.predicted_ms == prediction.predicted_ms
    )
    duplicate = L2OpResult(ops=[*ops, ops[0]])
    assert run_l3_roofline(cfg, spec, l0, l1, duplicate) == run_l3_roofline(cfg, spec, l0, l1)
    name, k, n, _ = spec.inference_projections[0]
    ops[0] = _operator(name, GemmShape(N=n + 1, M=m, K=k))
    partial = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=ops))
    assert partial == run_l3_roofline(cfg, spec, l0, l1)


def test_overlap_calibration_matches_operation_payload_and_ranks() -> None:
    spec = ModelSpec()
    l1 = L1MicroResult(
        cpu=CpuMicroResult(),
        collectives=CollectivesResult(
            rows=[
                CollectivePointRow(
                    collective=name,
                    size_bytes=26214400,
                    ranks=8,
                    algbw_gbps=50,
                    busbw_gbps=100,
                    latency_p50_us=250,
                )
                for name in ("AllReduce", "AllGather", "ReduceScatter")
            ]
        ),
    )

    def predict(mode: Literal["ddp", "fsdp2"], *rows: CommOverlapRow, dtype: str = "bf16") -> float:
        ms = _estimate_exposed_comm_ms(
            model_spec=spec,
            dtype=dtype,
            parallel_mode=mode,
            world_size=8,
            grad_accum_steps=1,
            l1=l1,
            l2=L2OpResult(comm_overlaps=list(rows)),
        )
        assert ms is not None
        return ms

    def sample(concurrent_us: int) -> CommOverlapRow:
        # Solo GEMM and communication each take 1 ms.
        ticks = [0, 1000, 1000, 2000, 2000, 2000 + concurrent_us]
        with patch.object(time, "perf_counter_ns", side_effect=[t * 1000 for t in ticks]):
            return measure_stream_overlap(
                lambda: None, lambda: None, ranks=8, warmup_iters=0, measure_iters=1
            )

    isolated = spec.weight_bytes("bf16") * 2 * 7 / 8 / 100e6
    first = isolated * (25 * 1024**2) / spec.weight_bytes("bf16")
    ar = sample(2000)
    assert predict("ddp", ar) == pytest.approx(isolated)
    assert predict("ddp", sample(1000)) == pytest.approx(first)
    assert predict("ddp", sample(1500)) == pytest.approx(first + (isolated - first) / 2)
    assert predict("ddp", sample(2500)) == pytest.approx(first + (isolated - first) * 1.5)
    rs = ar.model_copy(update={"collective": "reduce_scatter", "msg_size_bytes": 96 * 1024**2})
    ag = rs.model_copy(update={"collective": "all_gather"})
    assert predict("ddp", ar) > predict("ddp")
    assert predict("ddp", ar, dtype="fp32") == predict("ddp", dtype="fp32")
    assert predict(
        "ddp",
        rs,
        ag,
        ar.model_copy(update={"ranks": None}),
        ar.model_copy(update={"ranks": 4}),
        ar.model_copy(update={"msg_size_bytes": 4096}),
    ) == predict("ddp")
    assert predict("fsdp2", ar) == predict("fsdp2")
    assert predict("fsdp2", ag, rs) > predict("fsdp2", ag) > predict("fsdp2", rs) > predict("fsdp2")


@pytest.fixture
def gpu_ceiling(cpu_l0: L0ProbeResult) -> tuple[L0ProbeResult, L1MicroResult]:
    cpu_l0.backend, cpu_l0.gpus, _ = discover_gpus(mock_gpus=8)
    l1 = L1MicroResult(
        cpu=CpuMicroResult(stream_triad_gbps=460.0, compute_tflops={"bf16": 30.0}),
        gpu=GpuMicroResult(
            hbm_triad_gbps=6960.0,
            mamf_tflops={"bf16": 1935.0, "fp8_e4m3": 3735.0, "nvfp4": 10260.0},
            eager_launch_latency_us=4.5,
            graph_launch_latency_us=0.9,
        ),
        collectives=CollectivesResult(
            rows=[
                CollectivePointRow(
                    collective=collective,
                    size_bytes=26214400,
                    ranks=8,
                    algbw_gbps=368.0,
                    busbw_gbps=644.0,
                    latency_p50_us=71.2,
                )
                for collective in ("AllGather", "ReduceScatter")
            ]
        ),
    )

    return cpu_l0, l1


def test_inference_requires_base_precision_and_compares_only_fixed_converged_rows(
    gpu_ceiling: tuple[L0ProbeResult, L1MicroResult],
) -> None:
    l0, l1 = gpu_ceiling
    cfg, spec = BenchmarkConfig(), load_model_spec()
    l3_ok, _ = run_l3_roofline(cfg, spec, l0, l1)
    assert len(l3_ok.ridge_points) == 3
    assert any(p.workload_type == "prefill" for p in l3_ok.predictions)
    decode = next(
        p for p in l3_ok.predictions if p.workload_type == "decode" and p.dtype == "nvfp4"
    )
    assert decode.uses_l2_projections is False
    assert decode.predicted_ms >= decode.l1_floor_ms
    # Packed projections alone are insufficient: the attention and output
    # head need a measured BF16 baseline, not the faster FP4 rate.
    assert l1.gpu is not None
    packed_only = l1.model_copy(
        update={"gpu": l1.gpu.model_copy(update={"mamf_tflops": {"nvfp4": 10260.0}})}
    )
    partial, _ = run_l3_roofline(cfg, spec, l0, packed_only, None, None)
    assert not partial.predictions

    dec = cfg.stages.l4_llm.infer_decode_points[0]
    observed = InferRow(
        phase="decode",
        dtype="nvfp4",
        kv_dtype="bf16",
        batch_size=dec.batch_size,
        seq_or_context_len=dec.context_len,
        gen_tokens=dec.gen_tokens,
        cuda_graph_enabled=cfg.stages.l4_llm.use_cuda_graphs,
        kv_cache_gb_per_gpu=1,
        model_weights_gb_per_gpu=1,
        timing=TimingSummary.from_samples_ms([100.0] * 100),
        tokens_per_sec_per_gpu=10,
        tokens_per_sec_per_user=10,
        tokens_per_sec_node=10,
    )
    for row, expected in (
        (observed, True),
        (observed.model_copy(update={"adaptive": True}), False),
        (observed.model_copy(update={"timing": TimingSummary.from_samples_ms([100.0])}), False),
    ):
        _, findings = run_l3_roofline(cfg, spec, l0, l1, None, L4LLMResult(infer_rows=[row]))
        assert any(a.code == "INFERENCE_RESIDUAL_HIGH" for a in findings) == expected


def test_training_breakdown_closes_at_the_measured_step_for_matching_ranks(
    gpu_ceiling: tuple[L0ProbeResult, L1MicroResult],
) -> None:
    l0, l1 = gpu_ceiling
    cfg, spec = BenchmarkConfig(), load_model_spec()
    toks = 16 * 4096
    flops = toks * spec.train_flops_per_token(4096)

    # Case 1: Healthy closed-loop residual (< 15%)
    healthy_l4 = L4LLMResult(
        model_id=spec.model_id,
        train_rows=[
            TrainRow(
                model_id=spec.model_id,
                dtype="bf16",
                parallel_mode="fsdp2",
                world_size=8,
                micro_batch_size=16,
                seq_len=4096,
                grad_accum_steps=1,
                tokens_per_step_per_gpu=toks,
                global_tokens_per_step=toks * 8,
                flops_per_step_per_gpu=flops,
                comm_bus_volume_gb_per_step=9.033,
                timing=TimingSummary.from_samples_ms([485.0, 486.0, 487.0]),
                time_per_micro_step_ms=486.0,
                tokens_per_sec_per_gpu=toks / 0.486,
                tokens_per_sec_node=(toks * 8) / 0.486,
                achieved_tflops_per_gpu=(flops / 0.486) / 1e12,
                empirical_mfu_pct=81.7,
                spec_mfu_pct=70.3,
            )
        ],
    )
    l3_ok, anoms_ok = run_l3_roofline(cfg, spec, l0, l1, None, healthy_l4)
    no_comm, _ = run_l3_roofline(
        cfg, spec, l0, l1.model_copy(update={"collectives": None}), None, healthy_l4
    )
    assert not no_comm.waterfalls  # no invented communication rate
    assert anoms_ok == []

    wf = l3_ok.waterfalls["fsdp2_bf16_b16_s4096_ga1"]
    full = healthy_l4.train_rows[0]
    subset = full.model_copy(update={"world_size": 4, "global_tokens_per_step": toks * 4})
    sweep = L4LLMResult(train_rows=[subset, full])
    scaled, _ = run_l3_roofline(cfg, spec, l0, l1, None, sweep)
    # The 8-rank measurements cannot establish 4-rank communication costs.
    assert scaled.match_waterfalls(sweep) == {f"{full.regime_key}_w8": (wf, full)}
    assert not scaled.match_waterfalls(L4LLMResult(train_rows=[full, full]))
    assert wf.l0_ideal_ms is not None
    assert wf.l0_ideal_ms + wf.b1_thermal_clock_droop_ms == pytest.approx(wf.l1_empirical_floor_ms)
    assert (
        wf.l1_empirical_floor_ms + wf.b2_kernel_maturity_ms + wf.b3_wave_epilogue_quant_ms
        == pytest.approx(wf.l2_op_sum_ms)
    )
    assert (
        wf.l2_op_sum_ms + wf.b4_cpu_framework_launch_ms + wf.b5_exposed_comm_contention_ms
        == pytest.approx(wf.l3_predicted_ms)
    )
    assert wf.l3_predicted_ms + wf.b6_mem_sync_residual_ms == pytest.approx(wf.l4_measured_ms)

    # Case 2: Pathological stall (> 15% residual) triggers ROOFLINE_RESIDUAL_HIGH
    stalled_row = healthy_l4.train_rows[0].model_copy(
        update={"timing": TimingSummary.from_samples_ms([750.0, 755.0, 752.0])}
    )
    l3_bad, anoms_bad = run_l3_roofline(
        cfg, spec, l0, l1, None, L4LLMResult(train_rows=[stalled_row])
    )
    assert any(a.code == "ROOFLINE_RESIDUAL_HIGH" for a in anoms_bad)
    wf_bad = l3_bad.waterfalls["fsdp2_bf16_b16_s4096_ga1"]
    assert abs(wf_bad.l3_to_l4_residual_pct) > 15.0
    # A small single-device step is bandwidth-bound. Both views must use the
    # same optimizer traffic and preserve the sign if a spec rate is exceeded.
    pt = TrainPointSpec(micro_batch_size=1, seq_len=128)
    tiny_cfg = BenchmarkConfig(stages=SuiteStagesConfig(l4_llm=L4StageConfig(train_points=(pt,))))
    small = stalled_row.model_copy(
        update={
            "parallel_mode": "single_gpu",
            "world_size": 1,
            "micro_batch_size": 1,
            "seq_len": 128,
            "tokens_per_step_per_gpu": 128,
            "global_tokens_per_step": 128,
            "flops_per_step_per_gpu": 128 * spec.train_flops_per_token(128),
        }
    )
    l0.gpus[0].derived_mem_bw_spec_gbps = 6000
    result, _ = run_l3_roofline(tiny_cfg, spec, l0, l1, None, L4LLMResult(train_rows=[small]))
    pred = next(p for p in result.predictions if p.dtype == "bf16" and p.workload_type == "train")
    wf = result.waterfalls[small.regime_key]
    assert (
        wf.l0_ideal_ms == pred.l0_ideal_ms == pytest.approx(spec.train_step_bytes("bf16", 1) / 6e9)
    )
    assert wf.b1_thermal_clock_droop_ms < 0
    assert wf.l3_predicted_ms == pred.predicted_ms


@pytest.mark.parametrize("graph", [True, False])
def test_prefill_times_the_first_token_without_extrapolating_idle_devices(
    monkeypatch: pytest.MonkeyPatch, graph: bool, cpu_l0: L0ProbeResult, tiny_qwen: ModelSpec
) -> None:
    cfg = BenchmarkConfig(
        workload=WorkloadConfig(dtypes=("bf16",)),
        stages=SuiteStagesConfig(
            l4_llm=L4StageConfig(
                infer_prefill_points=(InferPrefillPointSpec(batch_size=1, seq_len=128),),
                infer_decode_points=(),
            )
        ),
    )
    l0 = cpu_l0
    l0.backend, l0.gpus, _ = discover_gpus(mock_gpus=8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for name in (
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "reset_peak_memory_stats",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 100))
    monkeypatch.setattr(infer, "_is_dtype_supported", lambda *args: True)
    model = Mock()
    model.return_value.logits = torch.tensor([[[0.0, 2.0, 1.0]]])
    prompt = torch.zeros((1, 128), dtype=torch.long)
    monkeypatch.setattr(infer, "build_synthetic_causal_lm", Mock(return_value=(model, False)))
    monkeypatch.setattr(infer, "generate_zipfian_tokens", Mock(return_value=prompt))

    def measure(fn: Any, **kwargs: Any) -> TimingSummary:
        if not graph and kwargs.get("use_cudagraph"):
            raise RuntimeError("capture unavailable")
        assert bool(kwargs.get("use_cudagraph")) == graph
        assert fn().item() == 1
        model.assert_called_once_with(input_ids=prompt, use_cache=True, logits_to_keep=1)
        return TimingSummary.from_samples_ms([10.0])

    monkeypatch.setattr(infer, "benchmark_callable", measure)
    rows, findings = infer.run_l4_inference(cfg, tiny_qwen, l0)
    (row,) = rows
    assert row.cuda_graph_enabled == graph
    assert [a.code for a in findings] == ([] if graph else ["L4_PREFILL_GRAPH_UNAVAILABLE"])
    assert row.dp_replicas == row.world_size == 1
    assert row.tokens_per_sec_node == row.tokens_per_sec_per_gpu == 12800
    assert row.empirical_mfu_pct is None
