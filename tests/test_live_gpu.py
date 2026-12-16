"""Offline integration tests sharing the production L0 and L1 measurements."""

from __future__ import annotations

import os
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from bench.config import load_benchmark_config, load_model_spec
from bench.config.schemas import (
    BenchmarkConfig,
    InferDecodePointSpec,
    InferPrefillPointSpec,
    L2StageConfig,
    L3StageConfig,
    L4StageConfig,
    ModelSpec,
    StatisticalRigorConfig,
    SuiteStagesConfig,
    TrainPointSpec,
    WorkloadConfig,
)
from bench.core.models import (
    Anomaly,
    CpuMicroResult,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L4LLMResult,
)
from bench.kernels import (
    run_tier3_gpu_probes,
    run_triton_power_virus_step,
    run_triton_sm_clock_probe,
)
from bench.llmbench import (
    build_synthetic_causal_lm,
    generate_zipfian_tokens,
    run_l4_llmbench,
)
from bench.microbench import (
    run_gpu_microbench,
    run_interconnect_microbench,
    run_stability_microbench,
)
from bench.opbench import measure_stream_overlap, run_l2_opbench
from bench.probe import probe_and_resolve
from bench.roofline import run_l3_roofline

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="A GPU is required")


type StageInputs = tuple[BenchmarkConfig, ModelSpec, L0ProbeResult, L1MicroResult]
type L2Measurements = tuple[L2OpResult, list[Anomaly]]
type L4Measurements = tuple[L4LLMResult, list[Anomaly]]


@pytest.fixture(scope="module")
def gpu_measurements(gpu_toolchain: None) -> StageInputs:
    """Use one visible GPU and carry its measured ceilings into the operator and Qwen tests."""
    cfg = load_benchmark_config(
        suite="quick",
        dot_overrides=(
            "workload.dtypes=[bf16,fp8_e4m3,nvfp4]",
            "workload.stats.min_warmup_ms=25",
            "workload.stats.min_measure_ms=60",
            "stages.l1_micro.stability.burn_duration_seconds=2.0",
        ),
    )

    spec = load_model_spec(cfg.model_id)
    l0, cfg, _ = probe_and_resolve(cfg, spec)
    l0.gpus = l0.gpus[:1]
    gpu = run_gpu_microbench(cfg, l0)
    assert gpu is not None
    return cfg, spec, l0, L1MicroResult(cpu=CpuMicroResult(), gpu=gpu)


@pytest.mark.usefixtures("gpu_toolchain")
def test_gpu_clocks_and_cache_hierarchy() -> None:
    # Verify Tier-3 NVRTC/HIPRTC probe directly
    t3 = run_tier3_gpu_probes(0)
    if torch.version.hip is None:
        assert t3.tier3_status == "nvrtc_ok"
        assert t3.active_sm_cu_verified is not None and t3.active_sm_cu_verified > 0
        assert t3.load_clock_mhz is not None and t3.load_clock_mhz > 300.0
        assert t3.pipeline_latency_cycles.get("fp32_fma", 0.0) > 1.0
        assert t3.pipeline_latency_cycles.get("sfu_ex2", 0.0) > 1.0
        assert "16KB_L1" in t3.cache_latency_ladder_ns
        if "128MB_HBM" in t3.cache_latency_ladder_ns:
            assert t3.cache_latency_ladder_ns["128MB_HBM"] > t3.cache_latency_ladder_ns["16KB_L1"]

    # Also verify Tier-2 Triton inline-PTX fallback probe
    triton_sm, triton_clk = run_triton_sm_clock_probe(torch.device("cuda:0"))
    if torch.version.hip is None:
        assert triton_sm is not None and triton_sm > 0
        assert triton_clk is not None and triton_clk > 300.0


def test_gpu_compute_and_bandwidth_ceilings(gpu_measurements: StageInputs) -> None:
    _, _, _, l1 = gpu_measurements
    gpu_res = l1.gpu
    assert gpu_res is not None
    assert gpu_res.hbm_triad_gbps > 50.0
    assert (
        gpu_res.llc_bandwidth_gbps is not None
        and gpu_res.llc_bandwidth_gbps > gpu_res.hbm_triad_gbps
    )
    assert gpu_res.mamf_tflops.get("bf16", 0.0) > 10.0
    assert gpu_res.hbm_triad_timing is not None
    points = gpu_res.mamf_sweeps["bf16"].samples
    assert gpu_res.mamf_tflops["bf16"] == round(max(p.tflops for p in points), 2)
    assert {p.shape for p in points} >= {(2048, 8192, 8192), (4096, 2048, 6144), (4096, 4096, 4096)}
    assert len(gpu_res.per_gpu) >= 1


def test_transfer_and_stability(gpu_measurements: StageInputs) -> None:
    cfg, _, l0, _ = gpu_measurements
    ic_res = run_interconnect_microbench(cfg, l0)
    assert ic_res is not None
    assert ic_res.host_to_device_pinned_gbps > 2.0
    assert ic_res.device_to_host_pinned_gbps > 2.0
    assert ic_res.bidir_h2d_d2h_gbps is not None and ic_res.bidir_h2d_d2h_gbps > 2.0
    assert len(ic_res.numa_gpu_affinity_gbps) >= 1

    # Cross-check the compiled recurrence independently of the stability sentinel.
    a, b = [torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    x = torch.randn(8192, device="cuda")
    out = torch.empty_like(x)
    flops = run_triton_power_virus_step(a, b, x, out)
    expected = 0.5 * x + (a.float() @ b.float()).flatten().repeat(2) / 64
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4)
    assert flops == 2 * 32 * 2 * 64**3

    # 2-second coupled Tensor + HBM power-virus stability & bitwise SDC burn
    stab_res, stab_anoms = run_stability_microbench(cfg, l0)
    assert stab_res is not None
    assert stab_res.duration_seconds >= 1.8
    assert stab_res.sustained_tflops is not None and stab_res.sustained_tflops > 5.0
    assert stab_res.checksum_passed is True
    assert not any(a.severity == "critical" for a in stab_anoms)


def test_overlap_efficiency_is_bounded() -> None:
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


@pytest.fixture(scope="module")
def qwen_inputs(gpu_measurements: StageInputs) -> StageInputs:
    baseline, spec, l0, l1 = gpu_measurements
    assert spec.total_params == 1_720_574_976
    cfg = BenchmarkConfig(
        model_id=spec.model_id,
        workload=WorkloadConfig(
            dtypes=baseline.workload.dtypes,
            stats=StatisticalRigorConfig(
                warmup_iters=2,
                min_warmup_ms=5,
                min_measure_iters=4,
                max_measure_iters=8,
                min_measure_ms=10,
                target_cv_pct=2,
                min_cold_cache_buffer_mb=64,
                cold_cache_llc_multiplier=1.5,
            ),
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

    return cfg, spec, l0, l1


@pytest.fixture(scope="module")
def qwen_l2(qwen_inputs: StageInputs) -> L2Measurements:
    allocated = torch.cuda.memory_allocated()
    measurements = run_l2_opbench(*qwen_inputs)
    # Even when pytest retains backend-discovery logs, L2 must release its buffers before L4.
    assert torch.cuda.memory_allocated() - allocated < 256 * 1024**2
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    return measurements


@pytest.fixture(scope="module")
def qwen_l4(qwen_inputs: StageInputs) -> L4Measurements:
    return run_l4_llmbench(*qwen_inputs)


def test_qwen_l2_operators_and_nvfp4_ridge(
    qwen_inputs: StageInputs, qwen_l2: L2Measurements
) -> None:
    _, spec, _, l1 = qwen_inputs
    l2, anomalies = qwen_l2
    op_names = {r.op_name for r in l2.ops}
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
    if any(r.dtype == "nvfp4" for r in l2.ops):
        assert l1.gpu is not None
        ridge = 1000 * l1.gpu.mamf_tflops.get("nvfp4", 0.0) / l1.gpu.hbm_triad_gbps
        # At large M, each extra row reads packed inputs + scales and writes BF16 outputs.
        k, n = spec.training_gemms["attn_out"]
        max_intensity = 2 * k * n / ((0.5 + 1 / 16) * k + 2 * n)
        bound = any(a.code == "NVFP4_EPILOGUE_BOUND" for a in anomalies)
        assert bound == (ridge > max_intensity)


def test_qwen_training_step_and_mfu(qwen_inputs: StageInputs, qwen_l4: L4Measurements) -> None:
    cfg, spec, _, l1 = qwen_inputs
    l4, _ = qwen_l4
    (row,) = (r for r in l4.train_rows if r.dtype == "bf16")
    assert row.liger_enabled and row.adamw_impl == "single"
    assert row.phases is not None
    assert min(row.phases.forward_ms, row.phases.backward_ms, row.phases.optimizer_ms) > 0
    assert row.peak_allocated_bytes is not None and row.peak_allocated_bytes > 0
    assert row.tokens_per_joule is None and row.mean_power_watts is None

    # The measured step includes every micro-batch and one optimizer update.
    (point,) = cfg.stages.l4_llm.train_points
    tokens = point.micro_batch_size * point.seq_len * point.grad_accum_steps
    assert row.timing.p50_ms > 0
    rate = tokens * 1000 / row.timing.p50_ms
    tflops = rate * spec.train_flops_per_token(point.seq_len) / 1e12
    assert row.tokens_per_sec_per_gpu == pytest.approx(rate)
    assert row.achieved_tflops_per_gpu == pytest.approx(tflops)
    assert l1.gpu is not None
    assert row.empirical_mfu_pct == pytest.approx(100 * tflops / l1.gpu.mamf_tflops["bf16"])


def test_qwen_fp8_training_compiles_or_exceeds_vram(
    qwen_inputs: StageInputs, qwen_l4: L4Measurements
) -> None:
    cfg, _, _, _ = qwen_inputs
    if "fp8_e4m3" not in cfg.workload.dtypes:
        pytest.skip("FP8 training is not supported on this GPU")
    l4, anomalies = qwen_l4
    fp8 = [r for r in l4.train_rows if r.dtype == "fp8_e4m3"]
    if fp8:
        assert all(r.fp8_linear_compiled for r in fp8)
    else:
        assert any(
            a.code == "L4_TRAIN_VRAM_BUDGET_SKIPPED" and a.target == "l4_llm.train.fp8_e4m3"
            for a in anomalies
        )


def test_qwen_prefill_mfu_and_decode_bandwidth(
    qwen_inputs: StageInputs, qwen_l4: L4Measurements
) -> None:
    cfg, spec, _, l1 = qwen_inputs
    assert l1.gpu is not None
    l4, _ = qwen_l4
    bf16 = [r for r in l4.infer_rows if r.dtype == "bf16" and not r.adaptive]
    (prefill,) = (r for r in bf16 if r.phase == "prefill")
    assert prefill.cuda_graph_enabled and prefill.timing.p50_ms > 0
    stage = cfg.stages.l4_llm
    (pf,) = stage.infer_prefill_points
    tokens_s = pf.batch_size * pf.seq_len * 1000 / prefill.timing.p50_ms
    tflops = tokens_s * spec.fwd_flops_per_token(pf.seq_len, stage.logits_to_keep) / 1e12
    assert prefill.tokens_per_sec_per_gpu == pytest.approx(tokens_s)
    assert prefill.empirical_mfu_pct == pytest.approx(100 * tflops / l1.gpu.mamf_tflops["bf16"])

    # A decode step reads the weights once, but each request has its own KV cache.
    decode = {r.batch_size: r for r in bf16 if r.phase == "decode"}
    assert decode[1].cuda_graph_enabled
    for point in stage.infer_decode_points:
        row = decode[point.batch_size]
        assert row.timing.p50_ms > 0
        rate = 1000 / row.timing.p50_ms
        _, kv_reads = spec.decode_work_per_request(point.context_len, point.gen_tokens, "bf16")
        traffic = spec.weight_bytes("bf16") + point.batch_size * kv_reads
        assert row.tokens_per_sec_per_gpu == pytest.approx(point.batch_size * rate)
        assert row.empirical_bwu_pct == pytest.approx(
            100 * traffic * rate / 1e9 / l1.gpu.hbm_triad_gbps
        )
    assert decode[16].tokens_per_sec_per_gpu > decode[1].tokens_per_sec_per_gpu


def test_qwen_roofline_closes_against_l4(
    qwen_inputs: StageInputs, qwen_l2: L2Measurements, qwen_l4: L4Measurements
) -> None:
    l2, _ = qwen_l2
    l4, _ = qwen_l4
    l3, _ = run_l3_roofline(*qwen_inputs, l2=l2, l4=l4)
    fixed_bf16 = [r for r in l4.infer_rows if r.dtype == "bf16" and not r.adaptive]
    assert {r.phase for r in fixed_bf16} == {"prefill", "decode"}
    for row in fixed_bf16:
        prediction = l3.match_inference(row)
        assert prediction is not None and prediction.uses_l2_projections
        assert prediction.predicted_ms >= prediction.l1_floor_ms
    train = l4.waterfall_rows["single_gpu_bf16_b1_s256_ga1"]
    wf = l3.waterfalls[train.regime_key]
    assert wf.l4_measured_ms == pytest.approx(train.timing.p50_ms)
    assert wf.l3_predicted_ms + wf.b6_mem_sync_residual_ms == pytest.approx(wf.l4_measured_ms)


@pytest.mark.usefixtures("qwen_l4")
def test_cpu_model_after_qwen_runs_without_gpu_patches(tiny_qwen: ModelSpec) -> None:
    cpu_cfg = BenchmarkConfig(workload=WorkloadConfig(use_liger_kernel=False))
    cpu_model, cpu_liger = build_synthetic_causal_lm(
        cpu_cfg, tiny_qwen, device="cpu", dtype=torch.float32, for_training=True
    )
    assert cpu_liger is False
    cpu_toks = generate_zipfian_tokens(2, 16, tiny_qwen.arch.vocab_size, device="cpu")
    cpu_loss = cpu_model(input_ids=cpu_toks, labels=cpu_toks).loss
    cpu_loss.backward()
    assert float(cpu_loss.detach()) > 0.0
