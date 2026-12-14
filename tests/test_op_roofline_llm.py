"""Comprehensive tests for Wave 2 Track C: L2 opbench, L3 roofline/waterfall, and L4 Qwen3 LLM."""

from __future__ import annotations

import json
import os
import time
from functools import partial
from pathlib import Path
from typing import Any, Literal
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from bench.config.schemas import (
    BenchmarkConfig,
    ExecutionTopologyConfig,
    InferDecodePointSpec,
    InferPrefillPointSpec,
    L2StageConfig,
    L3StageConfig,
    L4StageConfig,
    ModelArchSpec,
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
    CpuSpec,
    EnvironmentFingerprint,
    GpuMicroResult,
    GpuSpec,
    InferRow,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L4LLMResult,
    TimingSummary,
    TrainRow,
)
from bench.llmbench import (
    build_synthetic_causal_lm,
    generate_zipfian_tokens,
    infer,
    run_distributed_dp_benchmark,
    run_l4_llmbench,
    train,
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


def _tiny_qwen_spec() -> ModelSpec:
    return ModelSpec(
        model_id="tiny_qwen3",
        display_name="Tiny Synthetic Qwen3 (2L, d=256)",
        hf_model_type="qwen3",
        arch=ModelArchSpec(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=1024,
            tie_word_embeddings=True,
            use_qk_norm=True,
        ),
    )


def _mock_fingerprint() -> EnvironmentFingerprint:
    return EnvironmentFingerprint(
        hostname="test-host",
        os_release="Ubuntu 26.04",
        kernel_version="6.18.0",
        python_version="3.12.14",
        torch_version=torch.__version__,
    )


def _cpu_only_l0() -> L0ProbeResult:
    return L0ProbeResult(
        timestamp_utc="2026-12-13T07:00:00Z",
        backend="cpu",
        cpu=CpuSpec(
            vendor="AuthenticAMD",
            brand="AMD Test CPU",
            arch="x86_64",
            physical_cores=16,
            logical_cpus=32,
            l3_cache_bytes=32 * 1024 * 1024,
            total_ram_bytes=32 * 1024**3,
            free_ram_bytes=24 * 1024**3,
            derived_mem_bw_spec_gbps=90.0,
            derived_dense_tflops_spec={"fp32": 2.0, "bf16": 4.0},
        ),
        gpus=[],
        fingerprint=_mock_fingerprint(),
    )


def _live_gpu_l0_and_l1() -> tuple[L0ProbeResult, L1MicroResult]:
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)

    # Measure empirical RTX 5080 / active GPU MAMF (BF16, FP8, NVFP4) & GDDR7/HBM Triad BW quickly
    n_bw = 32 * 1024 * 1024
    a_bw = torch.ones(n_bw, device=dev, dtype=torch.float32)
    b_bw = torch.ones(n_bw, device=dev, dtype=torch.float32)
    c_bw = torch.empty_like(a_bw)
    for _ in range(3):
        torch.add(a_bw, b_bw, alpha=2.0, out=c_bw)
    torch.cuda.synchronize(dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(10):
        torch.add(a_bw, b_bw, alpha=2.0, out=c_bw)
    ev1.record()
    torch.cuda.synchronize(dev)
    triad_ms = float(ev0.elapsed_time(ev1)) / 10.0
    triad_gbps = (3.0 * n_bw * 4.0) / (triad_ms * 1e-3) / 1e9
    del a_bw, b_bw, c_bw

    m_mm = 4096
    x_bf16 = torch.randn((m_mm, m_mm), device=dev, dtype=torch.bfloat16)
    w_bf16 = torch.randn((m_mm, m_mm), device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        _ = F.linear(x_bf16, w_bf16)
    torch.cuda.synchronize(dev)
    ev0.record()
    for _ in range(8):
        _ = F.linear(x_bf16, w_bf16)
    ev1.record()
    torch.cuda.synchronize(dev)
    bf16_ms = float(ev0.elapsed_time(ev1)) / 8.0
    bf16_tflops = (2.0 * (m_mm**3)) / (bf16_ms * 1e-3) / 1e12

    mamf_map: dict[str, float] = {"bf16": bf16_tflops}

    # Probe FP8 MAMF if supported
    try:
        x_fp8 = x_bf16.to(torch.float8_e4m3fn)
        w_fp8 = w_bf16.to(torch.float8_e4m3fn).t()
        sa = torch.ones((1, 1), device=dev, dtype=torch.float32)
        sb = torch.ones((1, 1), device=dev, dtype=torch.float32)
        for _ in range(3):
            _ = torch._scaled_mm(x_fp8, w_fp8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        ev0.record()
        for _ in range(8):
            _ = torch._scaled_mm(x_fp8, w_fp8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        ev1.record()
        torch.cuda.synchronize(dev)
        fp8_ms = float(ev0.elapsed_time(ev1)) / 8.0
        mamf_map["fp8_e4m3"] = (2.0 * (m_mm**3)) / (fp8_ms * 1e-3) / 1e12
        del x_fp8, w_fp8
    except (RuntimeError, TypeError, ValueError, AttributeError):
        mamf_map.pop("fp8_e4m3", None)

    # Probe NVFP4 MAMF if supported
    try:
        a_u8 = torch.randint(0, 255, (m_mm, m_mm // 2), device=dev, dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b_u8 = (
            torch.randint(0, 255, (m_mm, m_mm // 2), device=dev, dtype=torch.uint8)
            .view(torch.float4_e2m1fn_x2)
            .t()
        )
        sa4 = torch.ones((m_mm, m_mm // 16), device=dev, dtype=torch.float8_e4m3fn)
        sb4 = torch.ones((m_mm, m_mm // 16), device=dev, dtype=torch.float8_e4m3fn)
        for _ in range(3):
            _ = torch._scaled_mm(a_u8, b_u8, scale_a=sa4, scale_b=sb4, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        ev0.record()
        for _ in range(8):
            _ = torch._scaled_mm(a_u8, b_u8, scale_a=sa4, scale_b=sb4, out_dtype=torch.bfloat16)
        ev1.record()
        torch.cuda.synchronize(dev)
        fp4_ms = float(ev0.elapsed_time(ev1)) / 8.0
        mamf_map["nvfp4"] = (2.0 * (m_mm**3)) / (fp4_ms * 1e-3) / 1e12
        del a_u8, b_u8, sa4, sb4
    except (RuntimeError, TypeError, ValueError, AttributeError):
        mamf_map.pop("nvfp4", None)

    del x_bf16, w_bf16
    torch.cuda.empty_cache()

    l2_bytes = int(getattr(props, "L2_cache_size", 64 * 1024 * 1024))
    spec_tflops = {k: v * 1.15 for k, v in mamf_map.items()}
    l0 = L0ProbeResult(
        timestamp_utc="2026-12-13T07:00:00Z",
        backend="cuda",
        cpu=_cpu_only_l0().cpu,
        gpus=[
            GpuSpec(
                index=0,
                vendor="nvidia",
                name=props.name,
                compute_capability=f"{props.major}.{props.minor}",
                reported_sm_cu_count=props.multi_processor_count,
                l2_or_llc_bytes=l2_bytes,
                vram_total_bytes=int(total_b),
                vram_free_bytes=int(free_b),
                derived_mem_bw_spec_gbps=triad_gbps * 1.12,
                derived_dense_tflops_spec=spec_tflops,
            )
        ],
        fingerprint=_mock_fingerprint(),
    )
    l1 = L1MicroResult(
        cpu=CpuMicroResult(stream_triad_gbps=65.0, compute_tflops={"fp32": 1.2}),
        gpu=GpuMicroResult(
            active_sm_cu_verified=props.multi_processor_count,
            hbm_triad_gbps=triad_gbps,
            mamf_tflops=mamf_map,
            eager_launch_latency_us=5.0,
            graph_launch_latency_us=1.0,
        ),
    )
    return l0, l1


def test_l2_opbench_cpu_graceful_dtype_filtering_and_stream_overlap() -> None:
    """CPU-only hosts must skip FP8/NVFP4 cleanly and run all L2 operator categories."""
    l0 = _cpu_only_l0()
    l1 = L1MicroResult(
        cpu=CpuMicroResult(
            stream_triad_gbps=60.0,
            compute_tflops={"bf16": 2.0, "fp32": 1.5},
            eager_dispatch_latency_us=3.0,
        )
    )
    spec = _tiny_qwen_spec()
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
    assert optimizer.dtype == "bf16"
    assert optimizer.bytes_accessed == 14 * int(optimizer.shape_desc.split("=")[1])
    categories = {r.category for r in l2_res.ops}
    assert categories == {"gemm", "attention", "norm_act_rope", "loss", "optimizer"}
    assert all(r.dtype in {"bf16", "fp32"} for r in l2_res.ops)
    assert all(r.timing.p50_ms > 0.0 for r in l2_res.ops)

    # Unit-test measure_stream_overlap helper on CPU
    a = torch.randn((256, 256))
    b = torch.randn((256, 256))
    ov = measure_stream_overlap(
        lambda: a @ b,
        lambda: a + b,
        device="cpu",
        warmup_iters=1,
        measure_iters=4,
    )
    assert ov.serial_sum_ms == pytest.approx(ov.gemm_alone_ms + ov.comm_alone_ms)
    assert 0.0 <= ov.overlap_efficiency_pct <= 100.0
    assert ov.sm_contention_slowdown_pct >= 0.0


def test_configured_overlap_uses_a_real_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = BenchmarkConfig(
        execution=ExecutionTopologyConfig(inject_comm_env={"GLOO_SOCKET_IFNAME": "lo"}),
        workload=WorkloadConfig(stats=_fast_stats()),
        stages=SuiteStagesConfig(
            l2_opbench=L2StageConfig(overlap_msg_sizes_bytes=(4096, 96 * 1024**2, 16384))
        ),
    )
    l0 = _cpu_only_l0()
    l0.backend, l0.gpus, _ = discover_gpus(mock_gpus=2)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: False)
    run = partial(
        opbench._benchmark_multi_gpu_overlaps,
        cfg=cfg,
        model_spec=_tiny_qwen_spec(),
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
            num_layers=spec.arch.num_hidden_layers,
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


def test_l3_roofline_waterfall_exact_closure_and_residual_anomaly() -> None:
    """Waterfall buckets must telescope identically from L0 -> L1 -> L2 -> L3 -> L4."""
    spec = ModelSpec()
    l0 = L0ProbeResult(
        timestamp_utc="2026-12-13T07:00:00Z",
        backend="cuda",
        cpu=_cpu_only_l0().cpu,
        gpus=[
            GpuSpec(
                index=0,
                vendor="nvidia",
                name="NVIDIA HGX B300 (Mock)",
                arch_code="sm_103",
                reported_sm_cu_count=148,
                l2_or_llc_bytes=126 * 1024 * 1024,
                vram_total_bytes=288 * 1024**3,
                vram_free_bytes=268 * 1024**3,
                derived_mem_bw_spec_gbps=8000.0,
                derived_dense_tflops_spec={
                    "bf16": 2250.0,
                    "fp8_e4m3": 4500.0,
                    "nvfp4": 13500.0,
                },
            )
        ],
        fingerprint=_mock_fingerprint(),
    )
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

    cfg = BenchmarkConfig(stages=SuiteStagesConfig(l3_roofline=L3StageConfig(enabled=True)))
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
    assert anoms_ok == []

    wf = l3_ok.waterfalls["fsdp2_bf16_b16_s4096_ga1"]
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


def test_prefill_times_the_first_token_without_extrapolating_idle_devices(
    monkeypatch: pytest.MonkeyPatch,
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
    l0 = _cpu_only_l0()
    l0.gpus = [Mock(spec=GpuSpec) for _ in range(8)]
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
        assert fn().item() == 1
        model.assert_called_once_with(input_ids=prompt, use_cache=True, logits_to_keep=1)
        return TimingSummary.from_samples_ms([10.0])

    monkeypatch.setattr(infer, "benchmark_callable", measure)
    rows, _ = infer.run_l4_inference(cfg, _tiny_qwen_spec(), l0)
    (row,) = rows
    assert row.dp_replicas == row.world_size == 1
    assert row.tokens_per_sec_node == row.tokens_per_sec_per_gpu == 12800
    assert row.empirical_mfu_pct is None


def test_dp_compares_only_matching_eager_optimizer_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    points = tuple(
        TrainPointSpec(micro_batch_size=2, seq_len=128, grad_accum_steps=ga) for ga in (1, 4, 8)
    )
    cfg = BenchmarkConfig(stages=SuiteStagesConfig(l4_llm=L4StageConfig(train_points=points)))
    spec = _tiny_qwen_spec()
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(train, "build_synthetic_causal_lm", Mock(return_value=(model, False)))
    step_ms = iter((12.0, 8.0, 9.0))

    def measure(*args: Any, **kwargs: Any) -> TimingSummary:
        ms = next(step_ms)
        # Checkpointing may be enabled mid-sweep after an OOM retry.
        monkeypatch.setattr(model, "is_gradient_checkpointing", ms == 9.0, raising=False)
        return TimingSummary.from_samples_ms([ms])

    def spawn(fn: object, *, args: tuple[Any, ...], **kwargs: Any) -> None:
        records = [
            {
                "mode": mode,
                "pt": pt.model_dump(),
                "timing": TimingSummary.from_samples_ms([10.0]).model_dump(),
                "liger_enabled": False,
            }
            for mode in ("ddp", "fsdp2")
            for pt in points
        ]
        Path(args[-1]).write_text(json.dumps(records), encoding="utf-8")

    monkeypatch.setattr(train, "benchmark_callable", measure)
    monkeypatch.setattr(train.mp, "spawn", spawn)
    # One exact AllReduce measurement gives 10 ms isolated communication at two ranks.
    ar = CollectivePointRow(
        collective="AllReduce",
        ranks=2,
        size_bytes=spec.weight_bytes("fp32"),
        algbw_gbps=spec.weight_bytes("fp32") / 1e7,
        busbw_gbps=spec.weight_bytes("fp32") / 1e7,
        latency_p50_us=10000.0,
    )
    l1 = L1MicroResult(
        cpu=CpuMicroResult(stream_triad_gbps=55.0, compute_tflops={"bf16": 4.0}),
        collectives=CollectivesResult(
            rows=[ar, ar.model_copy(update={"ranks": 8, "busbw_gbps": 500.0})]
        ),
    )
    rows = run_distributed_dp_benchmark(cfg, spec, _cpu_only_l0(), l1, dtype="fp32")
    assert len(rows) == 6
    for row in rows:
        assert row.empirical_mfu_pct is None and row.spec_mfu_pct is not None
        if row.grad_accum_steps == 8:
            assert row.weak_scaling_efficiency_pct is None
            assert row.exposed_comm_ms is None and row.comm_overlap_pct is None
            continue
        # A slow single-device reference should be visible, not clipped to 100%.
        expected_ms = {1: 12.0, 4: 8.0}[row.grad_accum_steps]
        assert row.weak_scaling_efficiency_pct == pytest.approx(expected_ms * 10)
        assert row.exposed_comm_ms == pytest.approx(max(0, 10 - expected_ms))
        if row.parallel_mode == "ddp":
            assert row.comm_overlap_pct == pytest.approx(min(100, expected_ms * 10))
        else:
            assert row.comm_overlap_pct is None


@pytest.mark.parametrize("local_success", [True, False])
def test_dp_fp8_conversion_failure_on_any_rank_skips_before_wrapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, local_success: bool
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
            _tiny_qwen_spec().model_dump(),
            ("ddp", "fsdp2"),
            "fp8_e4m3",
            str(result),
        )
    assert convert.call_count == 2
    assert json.loads(result.read_text(encoding="utf-8")) == []


def test_multi_rank_gloo_ddp_and_fsdp2_weak_scaling_math() -> None:
    """Verify 2-rank gloo DDP (`no_sync()` ga=1 vs ga=4) and FSDP2 weak-scaling on tiny Qwen3."""
    tiny_spec = _tiny_qwen_spec()
    l0 = _cpu_only_l0()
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Live GPU benchmark requires CUDA")
def test_live_gpu_qwen3_1_7b_l2_l3_l4_closed_loop_and_static_cache_cudagraph() -> None:
    """Run live offline Qwen3-1.7B (1.721B params) L2 -> L3 -> L4 on GPU + verify no CPU leakage."""
    l0, l1 = _live_gpu_l0_and_l1()
    qwen_spec = ModelSpec()
    assert qwen_spec.total_params == 1_720_574_976

    cfg = BenchmarkConfig(
        workload=WorkloadConfig(
            dtypes=("bf16", "fp8_e4m3", "nvfp4"),
            stats=_fast_stats(flush_llc=True, min_cold_mb=64),
            use_liger_kernel=True,
        ),
        stages=SuiteStagesConfig(
            l2_opbench=L2StageConfig(
                enabled=True,
                token_counts=(2048,),
                seq_lengths=(2048,),
                run_comm_overlap=False,
            ),
            l3_roofline=L3StageConfig(enabled=True, compute_waterfall=True),
            l4_llm=L4StageConfig(
                enabled=True,
                run_training=True,
                run_inference=True,
                dp_modes=("single_gpu",),
                train_points=(TrainPointSpec(micro_batch_size=1, seq_len=256, grad_accum_steps=1),),
                infer_prefill_points=(InferPrefillPointSpec(batch_size=1, seq_len=1024),),
                infer_decode_points=(
                    InferDecodePointSpec(batch_size=1, context_len=512, gen_tokens=16),
                    InferDecodePointSpec(batch_size=16, context_len=512, gen_tokens=16),
                ),
                use_cuda_graphs=True,
                logits_to_keep=1,
            ),
        ),
    )

    # 1. Verify air-gapped env and CUDA stream overlap helper
    def _check_gpu_overlap() -> None:
        x_ov = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
        w_ov = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
        buf_ov = torch.randn((4 * 1024 * 1024,), device="cuda", dtype=torch.bfloat16)
        ov_gpu = measure_stream_overlap(
            partial(F.linear, x_ov, w_ov),
            partial(torch.mul, buf_ov, 1.0001),
            device="cuda:0",
            warmup_iters=2,
            measure_iters=6,
        )
        assert 0.0 <= ov_gpu.overlap_efficiency_pct <= 100.0

    _check_gpu_overlap()
    torch.cuda.empty_cache()

    # 2. Run L2 opbench on live GPU (including BF16, FP8, and NVFP4 if supported)
    l2_res, l2_anoms = run_l2_opbench(cfg, qwen_spec, l0, l1)
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    op_names = {r.op_name for r in l2_res.ops}
    assert {
        "qkv_proj",
        "attn_out",
        "mlp_gate_up",
        "mlp_down",
        "lm_head",
        "sdpa_causal_fwd",
        "sdpa_causal_fwdbwd",
        "rmsnorm",
        "qk_norm_rope",
        "swiglu_mlp",
        "fused_linear_cross_entropy",
        "adamw_step",
    }.issubset(op_names)
    assert l1.gpu is not None
    if any(r.dtype == "nvfp4" for r in l2_res.ops):
        emp_fp4 = l1.gpu.mamf_tflops.get("nvfp4", 0.0)
        emp_bw = l1.gpu.hbm_triad_gbps
        actual_fp4_ridge = (emp_fp4 * 1000.0) / max(emp_bw, 1.0)
        if actual_fp4_ridge < 1598.4:
            # e.g. RTX 5080 (~890 FLOP/B < 1598.4 FLOP/B): must NOT false-trigger B300 epilogue bound
            assert not any(a.code == "NVFP4_EPILOGUE_BOUND" for a in l2_anoms)
        else:
            assert any(a.code == "NVFP4_EPILOGUE_BOUND" for a in l2_anoms)

        # Also verify a high-ridge B300-class NVFP4 ceiling (>1598.4 FLOP/B) DOES emit the anomaly
        b300_like_l1 = l1.model_copy(
            update={
                "gpu": l1.gpu.model_copy(
                    update={
                        "mamf_tflops": {**l1.gpu.mamf_tflops, "nvfp4": 10260.0},
                        "hbm_triad_gbps": 6000.0,
                    }
                )
            }
        )
        nvfp4_only_cfg = cfg.model_copy(
            update={
                "workload": cfg.workload.model_copy(update={"dtypes": ("nvfp4",)}),
                "stages": cfg.stages.model_copy(
                    update={
                        "l2_opbench": L2StageConfig(
                            token_counts=(256,), seq_lengths=(256,), run_comm_overlap=False
                        )
                    }
                ),
            }
        )
        _, b300_anoms = run_l2_opbench(nvfp4_only_cfg, qwen_spec, l0, b300_like_l1)
        assert any(a.code == "NVFP4_EPILOGUE_BOUND" for a in b300_anoms)

    # L2 buffers must be gone even when pytest retains backend-discovery logs.
    assert torch.cuda.memory_allocated() < 256 * 1024**2

    # 3. Run L4 Qwen3-1.7B training + prefill/decode inference on live GPU
    t0 = time.perf_counter()
    l4_res, _ = run_l4_llmbench(cfg, qwen_spec, l0, l1)
    elapsed_s = time.perf_counter() - t0
    assert len(l4_res.train_rows) >= 1
    bf16_train = next(r for r in l4_res.train_rows if r.dtype == "bf16")
    assert bf16_train.liger_enabled is True
    assert bf16_train.peak_allocated_bytes is not None and bf16_train.peak_allocated_bytes > 0
    assert bf16_train.tokens_per_joule is None and bf16_train.mean_power_watts is None
    assert bf16_train.empirical_mfu_pct is not None and bf16_train.empirical_mfu_pct > 10.0
    assert bf16_train.tokens_per_sec_per_gpu > 1000.0

    prefills = [r for r in l4_res.infer_rows if r.phase == "prefill"]
    decodes = [r for r in l4_res.infer_rows if r.phase == "decode"]
    assert len(prefills) >= 1
    assert len(decodes) >= 2
    bf16_pf = next(r for r in prefills if r.dtype == "bf16")
    bf16_dec_b1 = next(r for r in decodes if r.dtype == "bf16" and r.batch_size == 1)
    bf16_dec_b16 = next(r for r in decodes if r.dtype == "bf16" and r.batch_size == 16)
    assert bf16_pf.empirical_mfu_pct is not None
    assert bf16_dec_b1.cuda_graph_enabled is True
    assert bf16_dec_b1.tpot_p50_ms is not None and bf16_dec_b1.tpot_p50_ms > 0.0
    assert bf16_dec_b1.empirical_bwu_pct is not None and bf16_dec_b1.empirical_bwu_pct > 15.0
    assert bf16_dec_b16.tokens_per_sec_per_gpu > bf16_dec_b1.tokens_per_sec_per_gpu

    # 4. Run L3 closed-loop roofline + waterfall against live L2 + L4 results
    l3_res, _ = run_l3_roofline(cfg, qwen_spec, l0, l1, l2_res, l4_res)
    wf_key = "single_gpu_bf16_b1_s256_ga1"
    fixed_bf16 = [i for i in l4_res.infer_rows if i.dtype == "bf16" and not i.adaptive]
    assert {i.phase for i in fixed_bf16} == {"prefill", "decode"}
    for i in fixed_bf16:
        prediction = l3_res.match_inference(i)
        assert prediction is not None and prediction.uses_l2_projections
        assert prediction.predicted_ms >= prediction.l1_floor_ms
    assert wf_key in l3_res.waterfalls
    wf = l3_res.waterfalls[wf_key]
    assert wf.l3_predicted_ms + wf.b6_mem_sync_residual_ms == pytest.approx(wf.l4_measured_ms)

    print(
        f"\n[LIVE GPU Qwen3-1.7B ({l0.gpus[0].name})] L1 BF16 MAMF={l1.gpu.mamf_tflops['bf16']:.1f} TF, "
        f"BW={l1.gpu.hbm_triad_gbps:.1f} GB/s | "
        f"Train(B=1,S=256)={bf16_train.tokens_per_sec_per_gpu:.0f} tok/s "
        f"(Emp-MFU={bf16_train.empirical_mfu_pct:.1f}%) | "
        f"Prefill(S=1024) TTFT={bf16_pf.ttft_p50_ms:.2f} ms "
        f"(Emp-MFU={bf16_pf.empirical_mfu_pct:.1f}%) | "
        f"Decode(B=1,ctx=512,CUDAGraph) TPOT={bf16_dec_b1.tpot_p50_ms:.2f} ms "
        f"({bf16_dec_b1.tokens_per_sec_per_user:.0f} tok/s/user, Emp-BWU={bf16_dec_b1.empirical_bwu_pct:.1f}%) | "
        f"Decode(B=16,ctx=512) TPOT={bf16_dec_b16.tpot_p50_ms:.2f} ms "
        f"({bf16_dec_b16.tokens_per_sec_per_gpu:.0f} tok/s/GPU) | "
        f"L4 suite elapsed={elapsed_s:.1f}s"
    )

    # 5. Confirm subsequent CPU model build in the same process does NOT leak Triton patches
    tiny = _tiny_qwen_spec()
    cpu_cfg = BenchmarkConfig(workload=WorkloadConfig(use_liger_kernel=False))
    cpu_model, cpu_liger = build_synthetic_causal_lm(
        cpu_cfg, tiny, device="cpu", dtype=torch.float32, for_training=True
    )
    assert cpu_liger is False
    cpu_toks = generate_zipfian_tokens(2, 16, tiny.arch.vocab_size, device="cpu")
    cpu_loss = cpu_model(input_ids=cpu_toks, labels=cpu_toks).loss
    cpu_loss.backward()
    assert float(cpu_loss.detach()) > 0.0
