"""Tests for the orchestrator, offline reports, artifact export, comparison, and CLI."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import bench.cli.main as cli_main
from bench import llmbench, opbench, roofline
from bench.config import (
    BenchmarkConfig,
    load_benchmark_config,
    load_model_spec,
    load_reference_card,
)
from bench.core import orchestrator
from bench.core.models import (
    Anomaly,
    BatchSearch,
    BenchmarkRunBundle,
    CollectivePointRow,
    CollectivesResult,
    CommOverlapRow,
    CpuMicroResult,
    CpuSpec,
    EnvironmentFingerprint,
    ExitCode,
    FilesystemMountResult,
    GemmSample,
    GemmShape,
    GemmSweep,
    GpuMicroResult,
    GpuSpec,
    InferRow,
    InterconnectP2PResult,
    L0ProbeResult,
    L2OpResult,
    L3RooflineResult,
    L4LLMResult,
    MLPShape,
    MountSpec,
    NicSpec,
    OpBenchRow,
    PredictedWorkloadPoint,
    RidgePoint,
    StabilityResult,
    TelemetrySample,
    TimingSummary,
    TokenShape,
    TrainingPhases,
    TrainRow,
    WaterfallBuckets,
)
from bench.core.orchestrator import execute_benchmark_run
from bench.microbench import suite as microbench
from bench.probe import TelemetrySampler, auto_discover, run_l0_probe
from bench.reporting import (
    MAX_AGENT_DIGEST_BYTES,
    compare_run_to_reference,
    compare_runs,
    export_run_bundle,
    load_run_bundle,
    render_comparison_terminal,
    render_probe_summary,
    render_run_dashboard,
)
from bench.reporting.html_report import build_filesystem_figure
from bench.reporting.metrics import percent_of_peak


def _sample_timing(p50: float) -> TimingSummary:
    return TimingSummary.from_samples_ms([p50 * 0.99, p50, p50, p50 * 1.02], warmup_iters=5)


def _trace_sensor(index: int) -> Mock:
    sensor = Mock()
    sensor.sample.side_effect = lambda t, stage, cpu: TelemetrySample(
        timestamp_s=t,
        device_index=index,
        stage=stage,
        cpu_util_pct=cpu,
        sm_clock_mhz=1980.0 - 10 * t,
        power_watts=1042.0,
        temp_c=61.0 + 2 * t,
        mem_temp_c=65.0 + 2 * t,
        util_pct=96.0,
    )
    return sensor


def _mock_dp8(
    monkeypatch: pytest.MonkeyPatch, tmp_mount: Path, *, with_warning: bool = False
) -> None:
    def _l0(_cfg: BenchmarkConfig, *, mock_gpus: int | None) -> tuple[L0ProbeResult, list[Anomaly]]:
        gpus = [
            GpuSpec(
                index=i,
                vendor="nvidia",
                name="NVIDIA HGX B300",
                pci_bus_id=f"0000:{0x10 + i:02x}:00.0",
                numa_node=0 if i < 4 else 1,
                arch_code="sm_103a",
                compute_capability="10.3",
                reported_sm_cu_count=148,
                active_sm_cu_count=148,
                l2_or_llc_bytes=126 * 1024 * 1024,
                vram_total_bytes=288_000_000_000,
                vram_free_bytes=275_000_000_000,
                power_limit_watts=1100.0,
                pcie_current_gen=5,
                pcie_current_width=16,
                pcie_max_gen=6,
                pcie_max_width=16,
                derived_mem_bw_spec_gbps=8000.0,
                derived_dense_tflops_spec={"bf16": 2250.0, "fp8_e4m3": 4500.0, "nvfp4": 13500.0},
            )
            for i in range(8)
        ]
        fp = EnvironmentFingerprint(
            hostname="gpu-node-07",
            os_release="Ubuntu 24.04",
            kernel_version="6.8.0-51-generic",
            nps_mode="NPS1",
            cpu_governor="performance",
            numa_balancing=0,
            thp_enabled="madvise",
            gpu_driver_version="575.51.02",
            runtime_toolkit_version="12.8",
            p2p_fabric_type="nvlink_5_nvswitch",
            python_version="3.12.14",
            torch_version="2.9.1+cu128",
            triton_version="3.5.1",
            liger_version="0.8.6",
            torchao_version="0.17.0+cu128",
        )
        l0 = L0ProbeResult(
            timestamp_utc="2026-12-13T15:30:00Z",
            backend="cuda",
            cpu=CpuSpec(
                vendor="AuthenticAMD",
                brand="AMD EPYC 9575F 64-Core Processor",
                arch="x86_64",
                sockets=2,
                physical_cores=128,
                logical_cpus=256,
                numa_nodes=2,
                total_ram_bytes=1536 * 1024**3,
                free_ram_bytes=1400 * 1024**3,
                derived_mem_bw_spec_gbps=1228.8,
                derived_dense_tflops_spec={"fp32": 36.86, "bf16": 73.72},
            ),
            gpus=gpus,
            mounts=[
                MountSpec(
                    mountpoint=str(tmp_mount),
                    device="/dev/nvme0n1p1",
                    fstype="xfs",
                    total_bytes=2000 * 1024**3,
                    free_bytes=1500 * 1024**3,
                )
            ],
            nics=[
                NicSpec(
                    name="mlx5_0",
                    ib_dev="mlx5_0",
                    link_layer="InfiniBand",
                    active_rate_gbps=800.0,
                    mtu=4096,
                )
            ],
            fingerprint=fp,
        )
        return l0, []

    class _FakeSampler(TelemetrySampler):
        def start(self) -> None:
            pass

        def set_stage(self, stage: str) -> None:
            super().set_stage(stage)
            self._record_tick(0.1 * len(self.samples), 18.0, [_trace_sensor(0)])

    def _cpu(_cfg: BenchmarkConfig, _l0: L0ProbeResult) -> CpuMicroResult:
        return CpuMicroResult(
            stream_triad_gbps=984.6,
            cache_latency_ladder_ns={
                "16KB_L1": 1.1,
                "256KB_L2": 3.4,
                "32MB_L3": 14.2,
                "256MB_DRAM": 78.4,
            },
            compute_tflops={"bf16": 61.4, "fp32": 31.2},
            eager_dispatch_latency_us=3.4,
            graph_launch_latency_us=0.42,
            bpe_tokenizer_mtok_per_s=94.2,
        )

    def _gpu(
        _cfg: BenchmarkConfig, _l0: L0ProbeResult, _sampler: TelemetrySampler | None = None
    ) -> GpuMicroResult:
        return GpuMicroResult(
            active_sm_cu_verified=148,
            load_clock_mhz=1965.0,
            cache_latency_ladder_ns={"16KB_L1": 14.9, "4MB_L2": 186.4, "256MB_HBM": 311.3},
            hbm_triad_gbps=6960.0,
            mamf_tflops={"bf16": 1935.0, "fp8_e4m3": 3735.0, "nvfp4": 10260.0},
            tier3_status="nvrtc_ok",
        )

    def _ic(_cfg: BenchmarkConfig, _l0: L0ProbeResult) -> InterconnectP2PResult:
        p2p_bi = [[0.0 if i == j else 1562.0 for j in range(8)] for i in range(8)]
        p2p_uni = [[0.0 if i == j else 812.4 for j in range(8)] for i in range(8)]
        p2p_lat = [[0.0 if i == j else 1.35 for j in range(8)] for i in range(8)]
        return InterconnectP2PResult(
            host_to_device_pinned_gbps=55.4,
            device_to_host_pinned_gbps=54.8,
            bidir_h2d_d2h_gbps=98.2,
            fabric_type="nvlink_5_nvswitch",
            p2p_unidir_matrix_gbps=p2p_uni,
            p2p_bidir_matrix_gbps=p2p_bi,
            p2p_latency_matrix_us=p2p_lat,
            p2p_unidir_median_gbps=812.4,
            p2p_bidir_median_gbps=1562.0,
            p2p_symmetry_ratio=0.989,
            gdr_verified=True,
        )

    def _coll(_cfg: BenchmarkConfig, _l0: L0ProbeResult) -> CollectivesResult:
        return CollectivesResult(
            rows=[
                CollectivePointRow(
                    collective="AllReduce",
                    size_bytes=26_214_400,
                    label="PyTorch DDP Default Bucket",
                    ranks=8,
                    algbw_gbps=368.0,
                    busbw_gbps=644.0,
                    latency_p50_us=71.23,
                    jitter_p99_over_p50=1.05,
                ),
                CollectivePointRow(
                    collective="AllReduce",
                    size_bytes=3_441_150_000,
                    label="Full Qwen3-1.7B BF16 Grads",
                    ranks=8,
                    algbw_gbps=452.0,
                    busbw_gbps=791.0,
                    tool_time_us=7613.0,
                    backend_runner="nccl-tests",
                ),
                CollectivePointRow(
                    collective="AllToAll",
                    size_bytes=67_108_864,
                    label="Bisection Stress",
                    ranks=8,
                    algbw_gbps=469.2,
                    busbw_gbps=410.6,
                    latency_p50_us=143.03,
                    jitter_p99_over_p50=1.06,
                ),
            ]
        )

    def _fs(fs_cfg, mounts, scratch):  # type: ignore[no-untyped-def]
        _ = fs_cfg
        with scratch.mount(mounts[0].mountpoint) as root:
            (root / "io_test.bin").write_bytes(b"z" * 4096)
        rows = [
            FilesystemMountResult(
                mountpoint=mounts[0].mountpoint,
                fstype="xfs",
                engine="native_buffered",
                scratch_bytes_tested=256 * 1024**2,
                seq_read_4m_warm_gbps=46.80,
                seq_write_4m_buffered_fsync_gbps=9.60,
                meta_create_files_per_s=38_400.0,
                meta_stat_files_per_s=92_000.0,
                meta_read_files_per_s=64_000.0,
                meta_unlink_files_per_s=51_200.0,
            ),
            FilesystemMountResult(
                mountpoint="/mnt/shared_nfs",
                fstype="nfs4",
                engine="native_odirect",
                scratch_bytes_tested=256 * 1024**2,
                seq_read_4m_cold_gbps=1.18,
                seq_read_4m_warm_gbps=38.40,
                warm_over_cold_read_ratio=32.54,
                seq_write_4m_odirect_gbps=0.62,
                seq_write_4m_buffered_fsync_gbps=0.58,
                rand_read_4k_cold_iops=14_200.0,
                rand_read_4k_cold_p50_us=920.0,
                meta_create_files_per_s=420.0,
                meta_stat_files_per_s=1100.0,
                meta_read_files_per_s=780.0,
                meta_unlink_files_per_s=610.0,
            ),
        ]
        anoms = (
            [
                Anomaly(
                    code="STORAGE_CACHE_ILLUSION",
                    severity="warning",
                    target="/mnt/shared_nfs",
                    detail="Warm page-cache read (38.40 GB/s) is 32.5x cold O_DIRECT (1.18 GB/s).",
                    remediation="Stage checkpoints to local NVMe and flush asynchronously.",
                )
            ]
            if with_warning
            else []
        )
        return rows, anoms

    def _stab(_cfg: BenchmarkConfig, _l0: L0ProbeResult) -> tuple[StabilityResult, list[Anomaly]]:
        return (
            StabilityResult(
                duration_seconds=5.0,
                initial_clock_mhz=1980.0,
                final_clock_mhz=1945.0,
                clock_droop_pct=-1.77,
                mean_power_watts=1088.0,
                max_temp_c=64.0,
            ),
            [],
        )

    def _l2(_cfg, _spec, _l0, _l1):  # type: ignore[no-untyped-def]
        return (
            L2OpResult(
                ops=[
                    OpBenchRow(
                        op_name="mlp_gate_up",
                        shape=GemmShape(M=32768, K=2048, N=12288),
                        dtype="bf16",
                        flops=1.649e12,
                        bytes_accessed=1.01e9,
                        arithmetic_intensity=1632.0,
                        timing=_sample_timing(0.91).model_copy(
                            update={"cold_trial_p50_ms": (0.9, 0.92)}
                        ),
                        achieved_tflops=1812.0,
                        achieved_gbps=1110.0,
                        kernel_efficiency_pct=93.6,
                    ),
                    OpBenchRow(
                        op_name="swiglu_mlp",
                        category="norm_act_rope",
                        shape=MLPShape(M=4096, D=2048, Dff=6144),
                        dtype="bf16",
                        flops=6.18e11,
                        bytes_accessed=5.20e8,
                        arithmetic_intensity=1189.5,
                        timing=_sample_timing(0.36),
                        achieved_tflops=1716.7,
                        achieved_gbps=1444.4,
                        kernel_efficiency_pct=88.7,
                    ),
                    OpBenchRow(
                        op_name="rmsnorm",
                        category="norm_act_rope",
                        shape=TokenShape(M=4096, D=2048),
                        dtype="bf16",
                        flops=4.19e7,
                        bytes_accessed=3.36e7,
                        arithmetic_intensity=1.25,
                        timing=_sample_timing(0.005),
                        achieved_tflops=8.38,
                        achieved_gbps=6720.0,
                        kernel_efficiency_pct=96.5,
                    ),
                ],
                comm_overlaps=[
                    CommOverlapRow(
                        label="GEMM(0.440ms) + 25MiB DDP AR",
                        gemm_shape=GemmShape(M=32768, K=2048, N=6144),
                        collective="AllReduce",
                        msg_size_bytes=26_214_400,
                        gemm_alone_ms=0.440,
                        comm_alone_ms=0.0712,
                        serial_sum_ms=0.5112,
                        concurrent_ms=0.451,
                        overlap_efficiency_pct=84.55,
                        sm_contention_slowdown_pct=2.50,
                    )
                ],
            ),
            [],
        )

    def _l4(_cfg, _spec, _l0, _l1):  # type: ignore[no-untyped-def]
        return (
            L4LLMResult(
                train_rows=[
                    TrainRow(
                        dtype="bf16",
                        parallel_mode="single_gpu",
                        checkpointed=True,
                        phases=TrainingPhases(forward_ms=140, backward_ms=300, optimizer_ms=32),
                        world_size=1,
                        micro_batch_size=16,
                        seq_len=4096,
                        grad_accum_steps=1,
                        tokens_per_step_per_gpu=65536,
                        global_tokens_per_step=65536,
                        flops_per_step_per_gpu=768.87e12,
                        timing=_sample_timing(472.0),
                        time_per_micro_step_ms=472.0,
                        tokens_per_sec_per_gpu=138847.5,
                        tokens_per_sec_node=138847.5,
                        achieved_tflops_per_gpu=1628.9,
                        empirical_mfu_pct=84.18,
                        spec_mfu_pct=72.40,
                        weak_scaling_efficiency_pct=100.0,
                    ),
                    TrainRow(
                        dtype="bf16",
                        parallel_mode="ddp",
                        world_size=8,
                        micro_batch_size=16,
                        seq_len=4096,
                        grad_accum_steps=1,
                        tokens_per_step_per_gpu=65536,
                        global_tokens_per_step=524288,
                        flops_per_step_per_gpu=768.87e12,
                        comm_bus_volume_gb_per_step=6.022,
                        timing=_sample_timing(478.5),
                        time_per_micro_step_ms=478.5,
                        tokens_per_sec_per_gpu=136961.3,
                        tokens_per_sec_node=1095690.7,
                        achieved_tflops_per_gpu=1606.8,
                        empirical_mfu_pct=83.04,
                        spec_mfu_pct=71.41,
                        weak_scaling_efficiency_pct=98.64,
                        exposed_comm_ms=6.50,
                        comm_overlap_pct=77.5,
                    ),
                    TrainRow(
                        dtype="bf16",
                        parallel_mode="fsdp2",
                        world_size=8,
                        micro_batch_size=8,
                        seq_len=4096,
                        grad_accum_steps=2,
                        tokens_per_step_per_gpu=65536,
                        global_tokens_per_step=524288,
                        flops_per_step_per_gpu=768.87e12,
                        comm_bus_volume_gb_per_step=9.033,
                        timing=_sample_timing(498.0),
                        time_per_micro_step_ms=249.0,
                        tokens_per_sec_per_gpu=131598.4,
                        tokens_per_sec_node=1052787.1,
                        achieved_tflops_per_gpu=1543.9,
                        empirical_mfu_pct=79.79,
                        spec_mfu_pct=68.62,
                        weak_scaling_efficiency_pct=94.78,
                        exposed_comm_ms=26.0,
                        tokens_per_joule=126.29,
                    ),
                ],
                infer_rows=[
                    InferRow(
                        phase="prefill",
                        dtype="bf16",
                        kv_dtype="bf16",
                        world_size=8,
                        dp_replicas=8,
                        batch_size=1,
                        seq_or_context_len=8192,
                        kv_cache_gb_per_gpu=0.94,
                        model_weights_gb_per_gpu=3.44,
                        timing=_sample_timing(22.34),
                        tokens_per_sec_per_gpu=366642.0,
                        tokens_per_sec_per_user=366642.0,
                        tokens_per_sec_node=2933136.0,
                        empirical_mfu_pct=83.0,
                    ),
                    InferRow(
                        phase="decode",
                        dtype="nvfp4",
                        kv_dtype="fp8_e4m3",
                        world_size=8,
                        dp_replicas=8,
                        batch_size=256,
                        seq_or_context_len=4096,
                        gen_tokens=32,
                        kv_cache_gb_per_gpu=60.13,
                        model_weights_gb_per_gpu=0.97,
                        cuda_graph_enabled=True,
                        timing=_sample_timing(9.975),
                        tokens_per_sec_per_gpu=25663.0,
                        tokens_per_sec_per_user=100.25,
                        tokens_per_sec_node=205304.3,
                        empirical_bwu_pct=88.0,
                    ),
                ],
            ),
            [],
        )

    def _l3(_cfg, _spec, _l0, _l1, _l2, l4):  # type: ignore[no-untyped-def]
        key = "fsdp2_bf16_b8_s4096_ga2"
        waterfalls = {}
        if l4 is not None:
            waterfalls[key] = WaterfallBuckets(
                l0_ideal_ms=341.72,
                l1_empirical_floor_ms=397.35,
                b1_thermal_clock_droop_ms=55.63,
                b2_kernel_maturity_ms=49.85,
                b3_wave_epilogue_quant_ms=14.80,
                b5_exposed_comm_contention_ms=24.50,
                b4_cpu_framework_launch_ms=7.80,
                b6_mem_sync_residual_ms=3.70,
                l2_op_sum_ms=462.00,
                l3_predicted_ms=486.50,
                l4_measured_ms=498.00,
                l3_to_l4_residual_pct=2.31,
            )
        return (
            L3RooflineResult(
                ridge_points=[
                    RidgePoint(
                        dtype="bf16",
                        spec_peak_tflops=2250.0,
                        spec_bw_gbps=8000.0,
                        spec_ridge_flop_per_byte=281.25,
                        empirical_mamf_tflops=1935.0,
                        empirical_bw_gbps=6960.0,
                        empirical_ridge_flop_per_byte=278.02,
                    )
                ],
                predictions=[
                    PredictedWorkloadPoint(
                        workload_type="train",
                        key=key,
                        dtype="bf16",
                        l0_ideal_ms=341.72,
                        l1_floor_ms=397.35,
                        predicted_ms=486.50,
                        dominant_bound="compute",
                    )
                ],
                waterfalls=waterfalls,
            ),
            [],
        )

    monkeypatch.setattr(auto_discover, "_discover_hardware", _l0)
    monkeypatch.setattr(orchestrator, "TelemetrySampler", _FakeSampler)
    monkeypatch.setattr(microbench, "run_cpu_microbench", _cpu)
    monkeypatch.setattr(microbench, "run_gpu_microbench", _gpu)
    monkeypatch.setattr(microbench, "run_interconnect_microbench", _ic)
    monkeypatch.setattr(microbench, "run_collectives_microbench", _coll)
    monkeypatch.setattr(microbench, "run_filesystem_benchmarks", _fs)
    monkeypatch.setattr(microbench, "run_stability_microbench", _stab)
    monkeypatch.setattr(opbench, "run_l2_opbench", _l2)
    monkeypatch.setattr(roofline, "run_l3_roofline", _l3)
    monkeypatch.setattr(llmbench, "run_l4_llmbench", _l4)


@pytest.mark.parametrize(("devices", "cap"), [(0, 10), (1, 10), (8, 79)])
def test_host_load_uses_all_ticks_independent_of_trace_size(devices: int, cap: int) -> None:
    sampler = TelemetrySampler(max_samples=cap)
    sensors = [_trace_sensor(i) for i in range(devices)]
    for stage, readings in (
        ("L1_micro", [98] * 10),
        ("L2_opbench", [97] * 9),
        ("L4_llmbench", [70, 90] * 5),
    ):
        sampler.set_stage(stage)
        for t, usage in enumerate(readings):
            sampler._record_tick(t, usage, sensors)
    assert len(sampler.samples) == cap
    assert sum(s.sample.call_count for s in sensors) == (cap if devices else 0)
    assert {s.stage for s in sampler.samples} == {"L1_micro"}
    cpu = sampler.stage_cpu_usage
    assert cpu["L2_opbench"].ticks == 9 and cpu["L2_opbench"].median_pct == 97
    (finding,) = orchestrator._host_load_findings(cpu)
    assert finding.code == "HIGH_HOST_CPU_USAGE" and finding.target == "L4_llmbench"
    assert "80.0% over 10 ticks" in finding.detail


type Export = tuple[BenchmarkRunBundle, Path]


@pytest.fixture(scope="module")
def dp8_export(tmp_path_factory: pytest.TempPathFactory) -> Export:
    root = tmp_path_factory.mktemp("reports")
    mount = root / "mount_nvme"
    mount.mkdir()
    cfg = load_benchmark_config(suite="quick", output_dir=root / "runs")
    with pytest.MonkeyPatch.context() as patcher:
        _mock_dp8(patcher, mount, with_warning=True)
        return execute_benchmark_run(cfg, json_mode=True)


def test_run_artifacts_and_cleanup(dp8_export: Export) -> None:
    bundle, run_dir = dp8_export
    mount_dir = Path(bundle.l0.mounts[0].mountpoint)
    out_dir = run_dir.parent
    assert bundle.digest.exit_code == int(ExitCode.COMPLETED_WITH_WARNINGS)
    assert bundle.digest.scratch_cleaned is True
    assert bundle.digest.residual_scratch_bytes == 0
    assert not list(mount_dir.glob(".bench_scratch_*"))

    # Verify all 8 canonical artifacts exist and runs/latest symlink resolves
    expected_files = (
        "summary.md",
        "report.html",
        "agent_digest.json",
        "results.json",
        "manifest.json",
        "metrics.parquet",
        "telemetry.parquet",
        "events.jsonl",
    )
    for fname in expected_files:
        assert (run_dir / fname).is_file(), f"Missing artifact {fname}"
    assert (out_dir / "latest").is_symlink()
    assert (out_dir / "latest").resolve() == run_dir.resolve()

    # Verify agent_digest.json < 4 KB budget
    digest_bytes = (run_dir / "agent_digest.json").read_bytes()
    assert len(digest_bytes) < MAX_AGENT_DIGEST_BYTES


def test_text_reports_cover_scaling_storage_and_warnings(dp8_export: Export) -> None:
    bundle, run_dir = dp8_export
    md_text = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "DP8 DDP" in md_text and "DP8 FSDP2" in md_text
    assert "p99 n/a" in md_text
    assert "32.5x" in md_text
    assert "STORAGE_CACHE_ILLUSION" in md_text
    # Enforce English-only (zero CJK characters in generated Markdown)
    assert not re.search(r"[\u4e00-\u9fff]", md_text)

    term_text = render_run_dashboard(bundle, run_dir=run_dir)
    assert "1B. Inter-GPU Communication Matrix" in term_text
    assert "2. Filesystem Speed Matrix" in term_text
    assert "3A. Qwen3-1.7B Single-GPU vs. DP=N Training" in term_text
    assert "4. Step-Time Breakdown (L0 -> L4)" in term_text
    assert "Loss Waterfall" not in term_text and "self-base" not in term_text


def test_offline_html_navigation_and_headlines(dp8_export: Export) -> None:
    _, run_dir = dp8_export
    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html_text
    assert '<script src="http' not in html_text.lower()
    assert '<link href="http' not in html_text.lower()
    assert "markers+text" not in html_text
    # The 498 ms FSDP2 step has two 249 ms micro-steps; the closest micro-step is DDP.
    assert '<div class="pill-v">79.8%</div>' in html_text
    cards = html_text.split('<div class="kpi-grid">')[1].split("<nav>")[0]
    assert cards.count('class="kpi-card"') == 8
    assert "1,095,691 tok/s (node)" in cards and "DP8 DDP" in cards
    for tab_id in ("tab-summary", "tab-roofline", "tab-steptime", "tab-fabric", "tab-workloads"):
        assert f'id="{tab_id}"' in html_text
    for tbl_id in (
        "tbl-l0-fingerprint",
        "tbl-l1-ceilings",
        "tbl-latency-ladder",
        "tbl-l4-headline",
        "tbl-ridge-points",
        "tbl-l2-ops",
        "tbl-l2-overlap",
        "tbl-step-time-0",
        "tbl-interconnect",
        "tbl-collectives",
        "tbl-filesystem",
        "tbl-train-dist",
        "tbl-infer-dist",
    ):
        assert html_text.count(f'id="{tbl_id}"') == 1
    for subplot_title in (
        "GPU Clock Frequency (MHz)",
        "GPU Power Draw (W)",
        "Compute Utilization (%)",
    ):
        assert subplot_title in html_text
    assert "GPU Temperature (°C)" in html_text or r"GPU Temperature (\u00b0C)" in html_text
    assert '"yaxis4"' in html_text
    assert "Training Throughput and Empirical-MFU by Regime" in html_text
    assert "Training regime (mode, dtype, B, S, GA, batch selection)" in html_text
    assert "GPU memory temp" in html_text and "256MB_VRAM" in html_text


def test_operator_units_timings_and_glossary(dp8_export: Export) -> None:
    bundle, run_dir = dp8_export
    md_text = (run_dir / "summary.md").read_text()
    html_text = (run_dir / "report.html").read_text()
    assert bundle.l2 is not None and load_run_bundle(run_dir).l2 == bundle.l2
    gemm, activation, norm = bundle.l2.ops
    timing = gemm.timing
    # GEMM always reports compute; other operators switch at 16 FLOP/byte.
    for op, intensity, expected in (
        (gemm, 1.0, (1812.0, "TFLOPS")),
        (activation, 16.0, (1716.7, "TFLOPS")),
        (norm, 15.99, (6720.0, "GB/s")),
    ):
        assert op.model_copy(update={"arithmetic_intensity": intensity}).throughput == expected
    for report in (md_text, html_text):
        assert "Where Does Training Step Time Go?" in report and "Loss Waterfall" not in report
        assert "1716.70 TFLOPS" in report and "6720.0 GB/s" in report
        assert "7613.00 us (nccl-tests)" in report
        assert "p50 / p99 / max (µs)" in report and "Samples / timed ms" in report
        assert (
            f"{timing.p50_ms * 1000:,.2f} / {timing.p99_ms * 1000:,.2f} / {timing.max_ms * 1000:,.2f}"
            in report
        )
        assert "p50 spread 2.20%" in report
        assert "Report glossary" in report
        assert "Median host CPU usage by stage" in report and "L4_llmbench 18.0%" in report
        assert "L0 identifies hardware" in report and "L1 measures hardware ceilings" in report
        assert "L2 times isolated operators" in report and "L3 models the roofline" in report
        assert "L4 measures end-to-end training and inference" in report
        assert "CPU STREAM and GPU BabelStream" in report
        assert "two reads and one write" in report
        assert "logical bytes" in report and "hardware counters" in report
        assert "HBM BabelStream" not in report and "Tensor+HBM" not in report
        assert "B / S / GA" in report and "ga2 means two micro-steps" in report
        assert "Training throughput x-axis" in report
        assert "not independently measured causes" in report
        assert "Activation checkpointing" in report
        assert "984.6 GB/s" in report and "6960.0 GB/s" in report


def test_training_and_inference_timings(dp8_export: Export) -> None:
    bundle, run_dir = dp8_export
    md_text = (run_dir / "summary.md").read_text()
    html_text = (run_dir / "report.html").read_text()
    assert bundle.l4 is not None
    train = bundle.l4.train_rows[0]
    cv = f"{train.timing.cv_pct:.2f}%"
    assert f"fixed | yes | 472.00 ms | 140.00 / 300.00 / 32.00 | {cv} |" in md_text
    assert "fixed | no | 478.50 ms" in md_text
    assert f"<td>yes</td><td>472.00 ms / micro-step</td><td>{cv}</td>" in html_text
    assert "<td>fixed</td><td>140.00 / 300.00 / 32.00</td><td>yes</td>" in html_text
    for ir in bundle.l4.infer_rows:
        row = next(line for line in md_text.splitlines() if line.startswith(f"| `{ir.phase}`"))
        assert f"ms | {ir.timing.cv_pct:.2f}% |" in row
        assert f"<td>{ir.timing.p99_ms:.3f}</td><td>{ir.timing.cv_pct:.2f}%</td>" in html_text


def test_single_device_reexport_preserves_missing_and_zero_measurements(
    dp8_export: Export, tmp_path: Path
) -> None:
    bundle, run_dir = dp8_export
    assert bundle.l1 is not None and bundle.l4 is not None
    train = bundle.l4.train_rows[0]
    single = bundle.model_copy()
    single.manifest = bundle.manifest.model_copy(update={"run_id": "single_gpu_ux"})
    single.l0 = bundle.l0.model_copy(update={"gpus": bundle.l0.gpus[:1]})
    single.l4 = bundle.l4.model_copy(update={"train_rows": [train]})
    single.l1 = bundle.l1.model_copy()
    single.l1.cpu = CpuMicroResult(stream_triad_gbps=0.0)
    buffered, direct = bundle.l1.filesystems
    single.l1.filesystems = [
        buffered,
        direct.model_copy(update={"seq_read_4m_cold_gbps": 0.0, "warm_over_cold_read_ratio": None}),
    ]
    single.l1.collectives = None
    single.l1.interconnect = InterconnectP2PResult(
        host_to_device_pinned_gbps=55, device_to_host_pinned_gbps=54
    )
    # Older bundles duplicated latency fields; only timing survives re-export.
    legacy = json.loads((run_dir / "results.json").read_bytes())["l4"]
    obsolete = {"ttft_p50_ms": 1, "ttft_p99_ms": 2, "tpot_p50_ms": 3, "tpot_p99_ms": 4}
    for record in legacy["infer_rows"]:
        record.update(obsolete)
    single.l4.infer_rows = L4LLMResult.model_validate(legacy).infer_rows
    single_dir = export_run_bundle(single, tmp_path)
    exported = json.loads((single_dir / "results.json").read_bytes())["l4"]
    assert exported["infer_rows"] == bundle.l4.model_dump(mode="json")["infer_rows"]
    digest = json.loads((single_dir / "agent_digest.json").read_bytes())
    assert digest["run_id"] == single.manifest.run_id
    assert digest["discovered_hardware"]["gpu_count"] == 1
    assert digest["headline_kpis"]["qwen3_train_peak"]["mode"] == "single_gpu"
    assert bundle.digest.discovered_hardware["gpu_count"] == 8
    assert bundle.digest.artifacts["results_json"] == str(run_dir / "results.json")
    single_html = (single_dir / "report.html").read_text(encoding="utf-8")
    assert "Cross-Stage Hardware Efficiency (% of Ceiling)" in single_html
    single_metrics = pq.read_table(single_dir / "metrics.parquet").to_pylist()
    assert not any(r["category"] == "cpu_memory" for r in single_metrics)
    cold_rates = [
        r["throughput"] for r in single_metrics if r["category"] == "filesystem_cold_read"
    ]
    assert cold_rates == [None, 0.0]
    figure = build_filesystem_figure(single)
    assert figure is not None
    cold_trace = next(t for t in figure.data if t.name == "Seq read 4M cold (O_DIRECT)")
    assert list(cold_trace.y) == cold_rates
    assert list(cold_trace.text) == ["n/a", "0.00"]
    assert "native_buffered</td><td>n/a</td>" in single_html
    assert "native_odirect</td><td>0.00 GB/s</td>" in single_html
    assert "GPU BabelStream Triad (vs. L0 spec BW)" in single_html
    assert "CPU STREAM Triad (vs. L0 spec BW)" not in single_html
    assert 'CPU STREAM Triad</div><div class="kpi-value">n/a</div>' in single_html
    assert "STREAM Triad</td><td>1228.8 GB/s</td><td>n/a</td><td>n/a</td>" in single_html
    single_md = (single_dir / "summary.md").read_text(encoding="utf-8")
    assert "| System STREAM Triad | 1228.8 GB/s | **n/a** |" in single_md
    assert "| `xfs` | **n/a** |" in single_md
    assert "| `nfs4` | **0.00 GB/s** |" in single_md
    assert "Memory Hierarchy Pointer-Chasing Latency Ladder" in single_html
    assert "Requires >= 2 GPUs" not in single_html
    assert 'class="pill mfu"' not in single_html  # No row matches the FSDP2 waterfall.


def test_parquet_matches_per_stage_measurements(dp8_export: Export) -> None:
    bundle, run_dir = dp8_export
    mount_dir = bundle.l0.mounts[0].mountpoint
    metrics = pq.read_table(run_dir / "metrics.parquet").to_pylist()
    telem_tbl = pq.read_table(run_dir / "telemetry.parquet")
    times = {
        r["name"]: (r["p50_ms"], r["tool_time_ms"])
        for r in metrics
        if r["category"] == "collective"
    }
    assert times["AllReduce_3441150000"] == (None, 7.613)
    assert times["AllReduce_26214400"] == (pytest.approx(0.07123), None)
    cold = {r["name"]: r["throughput"] for r in metrics if r["category"] == "filesystem_cold_read"}
    assert cold == {str(mount_dir): None, "/mnt/shared_nfs": 1.18}
    assert [(r["throughput"], r["unit"]) for r in metrics if r["stage"] == "L2"] == [
        (1812.0, "TFLOPS"),
        (1716.7, "TFLOPS"),
        (6720.0, "GB/s"),
    ]
    assert bundle.l2 is not None and bundle.l4 is not None
    operators = [r for r in metrics if r["stage"] == "L2"]
    for record, op in zip(operators, bundle.l2.ops, strict=True):
        assert record["cold_p50_spread_pct"] == op.timing.cold_p50_spread_pct
        assert record["samples"] == op.timing.iters
        assert record["measured_ms"] == op.timing.measured_ms
    training = [r for r in metrics if r["category"].startswith("train_")]
    for record, step in zip(training, bundle.l4.train_rows, strict=True):
        assert record["world_size"] == step.world_size
        assert record["weak_scaling_efficiency_pct"] == step.weak_scaling_efficiency_pct
        if step.phases:
            assert step.phases.model_dump().items() <= record.items()
    assert telem_tbl["stage"].to_pylist() == [
        "L1_micro",
        "L1_filesystem",
        "L1_stability",
        "L2_opbench",
        "L4_llmbench",
        "L3_roofline",
    ]


def test_efficiency_requires_a_positive_ceiling_but_allows_zero_measurements() -> None:
    assert percent_of_peak(None, 100) is None
    assert percent_of_peak(0, 100) == 0
    assert percent_of_peak(10, 0) is None
    assert percent_of_peak(10, None) is None


def test_batch_search_preserves_presets_and_reports_observed_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_benchmark_config(suite="quick", output_dir=tmp_path / "runs")
    _mock_dp8(monkeypatch, tmp_path)
    l0, _ = run_l0_probe(cfg)
    l4, _ = llmbench.run_l4_llmbench(cfg, load_model_spec(), l0, None)
    gpu = microbench.run_gpu_microbench(cfg, l0)
    assert gpu is not None
    gpu.mamf_sweeps["nvfp4"] = GemmSweep(
        samples=[
            GemmSample(
                shape=(16384, 8192, 8192),
                timing=_sample_timing(3.0),
                sm_clock_mhz=2577,
                clock_samples=3,
            )
        ],
        fixed_nk=(8192, 8192),
        target_m=4096,
        stop_reason="size_limit",
    )
    monkeypatch.setattr(microbench, "run_gpu_microbench", lambda *_: gpu)
    l4.train_rows = l4.train_rows[:1]
    l4.train_rows[0].batch_search = BatchSearch(
        target_batch=None, tested_batches=[16], stop_reason="missing_baseline"
    )
    prefill, decode = l4.infer_rows
    prefill.world_size = prefill.dp_replicas = 1
    prefill.tokens_per_sec_node = prefill.tokens_per_sec_per_gpu
    # The larger single-GPU decode wins per GPU but loses to DP8 on the node.
    for row, batch in ((prefill, 2), (decode, 384)):
        extra = row.model_copy()
        extra.world_size = extra.dp_replicas = 1
        extra.batch_size = batch
        extra.adaptive = True
        extra.tokens_per_sec_node = extra.tokens_per_sec_per_gpu = row.tokens_per_sec_per_gpu * 1.2
        extra.batch_search = BatchSearch(
            target_batch=batch * 2,
            tested_batches=[row.batch_size, batch],
            stop_reason="memory_limit",
        )
        extra.timing = _sample_timing(37.23 if extra.phase == "prefill" else 12.47)
        l4.infer_rows.append(extra)
    monkeypatch.setattr(llmbench, "run_l4_llmbench", lambda *_: (l4, []))
    prediction = PredictedWorkloadPoint(
        workload_type="prefill",
        dtype=prefill.dtype,
        key="prefill_b1_s8192_kvbf16_gen1_keep1_eager",
        l1_floor_ms=10,
        predicted_ms=17.872,
        uses_l2_projections=True,
        l2_projections_converged=False,
        dominant_bound="compute",
    )
    l3 = L3RooflineResult(predictions=[prediction])
    assert l3.match_inference(prefill) is prediction
    duplicate = l3.model_copy(update={"predictions": [prediction, prediction.model_copy()]})
    assert duplicate.match_inference(prefill) is None
    for change in (
        {"adaptive": True},
        {"cuda_graph_enabled": True},
        {"logits_to_keep": 4},
        {"gen_tokens": 2},
        {"dtype": "fp32"},
        {"kv_dtype": "fp32"},
        {"batch_size": 2},
        {"seq_or_context_len": 2048},
        {"world_size": 8},
        {"dp_replicas": 8},
        {"tp_degree": 2},
    ):
        assert l3.match_inference(prefill.model_copy(update=change)) is None
    monkeypatch.setattr(roofline, "run_l3_roofline", lambda *_: (l3, []))
    bundle, run_dir = execute_benchmark_run(cfg, json_mode=True)

    html = (run_dir / "report.html").read_text(encoding="utf-8")
    for text in ((run_dir / "summary.md").read_text(encoding="utf-8"), html):
        assert "fixed N,K" in text and "16384 × 8192 × 8192" in text
        assert text.count("17.87 ms / +20.0% (L2 timing target missed)") == 1
        assert "364.0" in text and "2577 (3)" in text and "size_limit" in text
        assert f"{148 * 49152 * 2577 / 1e6:.2f}" in text
        assert "fixed · stop: missing_baseline; est. target B=n/a; tested B=16" in text
        assert (
            "adaptive · graph replay · stop: memory_limit; est. target B=768; tested B=256,384"
            in text
        )
    terminal = render_run_dashboard(bundle)
    assert "missing_baseline" in terminal and "memory_limit" in terminal
    assert "adaptive" in terminal and "256,384" in terminal

    raw = (run_dir / "agent_digest.json").read_bytes()
    assert len(raw) < MAX_AGENT_DIGEST_BYTES
    kpis = json.loads(raw)["headline_kpis"]
    assert kpis["qwen3_train_peak"]["adaptive"] is False
    infer = kpis["qwen3_infer"]
    assert infer["prefill_ttft_ms"] == prefill.timing.p50_ms and not infer["prefill_adaptive"]
    assert infer["decode_batch_size"] == decode.batch_size and not infer["decode_adaptive"]
    assert infer["decode_tpot_ms"] == decode.timing.p50_ms
    cards = html.split('<div class="kpi-grid">')[1].split("<nav>")[0]
    assert "22.340 ms" in cards and "37.230 ms" not in cards
    assert "9.975 ms" in cards and "B=256" in cards
    summary = html.split('id="tbl-l4-headline"')[1].split("</table>")[0]
    assert "NVFP4 B=256" in summary and "TPOT 9.975 ms" in summary
    assert infer["decode_peak_scope"] == "best_observed"
    metrics = pq.read_table(run_dir / "metrics.parquet").to_pylist()
    assert [r["adaptive"] for r in metrics if r["category"] == "infer_decode"] == [False, True]
    fixed, adaptive = [r for r in metrics if r["category"] == "infer_prefill"]
    assert fixed["predicted_ms"] == prediction.predicted_ms
    assert fixed["prediction_error_pct"] == pytest.approx(20.0)
    assert fixed["kv_dtype"] == prefill.kv_dtype
    assert fixed["l2_projections_converged"] is False
    assert adaptive["l2_projections_converged"] is None
    assert adaptive["predicted_ms"] is adaptive["prediction_error_pct"] is None


def test_training_export_without_measured_ceilings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_benchmark_config(
        suite="quick",
        output_dir=tmp_path / "runs",
        dot_overrides=("stages.l1_micro.enabled=false", "stages.l2_opbench.enabled=false"),
    )
    _mock_dp8(monkeypatch, tmp_path)
    row = TrainRow(
        dtype="bf16",
        parallel_mode="ddp",
        world_size=8,
        micro_batch_size=1,
        seq_len=4096,
        tokens_per_step_per_gpu=4096,
        global_tokens_per_step=32768,
        flops_per_step_per_gpu=45e12,
        timing=_sample_timing(40.0),
        time_per_micro_step_ms=40.0,
        tokens_per_sec_per_gpu=102400.0,
        tokens_per_sec_node=819200.0,
        achieved_tflops_per_gpu=1125.0,
        spec_mfu_pct=50.0,
    )
    monkeypatch.setattr(llmbench, "run_l4_llmbench", lambda *_: (L4LLMResult(train_rows=[row]), []))
    monkeypatch.setattr(roofline, "run_l3_roofline", lambda *_: (L3RooflineResult(), []))
    bundle, run_dir = execute_benchmark_run(cfg, json_mode=True)

    assert bundle.l1 is None
    digest = json.loads((run_dir / "agent_digest.json").read_bytes())
    peak = digest["headline_kpis"]["qwen3_train_peak"]
    assert peak["emp_mfu_pct"] is None and peak["weak_scale_pct"] is None
    metrics = pq.read_table(run_dir / "metrics.parquet").to_pylist()
    assert len(metrics) == 1 and metrics[0]["efficiency_pct"] is None
    assert metrics[0]["throughput"] == row.tokens_per_sec_node
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| **n/a** | 50.0% | **n/a** | n/a |" in md
    assert "Empirical Ridge" not in md
    assert "n/a (50.0%)" in render_run_dashboard(bundle)
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Emp-MFU n/a" in html
    assert "Training Throughput by Regime" in html
    assert "No Ridge Points" in html
    assert "No step-time breakdown is available." in html
    assert '<div class="kpi-sub">No GPU</div>' not in html


def test_agent_digest_size_cap_under_anomaly_flood(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_dp8(monkeypatch, tmp_path)
    cfg = load_benchmark_config(suite="micro-only", output_dir=tmp_path / "runs")
    many_anomalies = [
        Anomaly(
            code=f"WARN_{i:02d}",
            severity="warning",
            target=f"/mnt/filesystem_target_{i}",
            detail="Very long diagnostic detail string " * 6,
            remediation="Very long actionable remediation text " * 6,
        )
        for i in range(30)
    ]
    monkeypatch.setattr(
        roofline, "run_l3_roofline", lambda *_: (L3RooflineResult(), many_anomalies)
    )
    bundle, run_dir = execute_benchmark_run(cfg, json_mode=True)
    assert len((run_dir / "agent_digest.json").read_bytes()) < MAX_AGENT_DIGEST_BYTES
    assert load_run_bundle(run_dir).anomalies == many_anomalies
    assert bundle.l4 is None
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events if e["stage"] == "L3_roofline"] == [
        "stage_start",
        "stage_complete",
    ]


def test_compare_runs_env_drift_and_reference_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_dir = tmp_path / "m"
    mount_dir.mkdir()
    out_dir = tmp_path / "runs"
    cfg = load_benchmark_config(suite="quick", output_dir=out_dir, run_name="run_a")
    _mock_dp8(monkeypatch, mount_dir, with_warning=True)
    bundle_a, dir_a = execute_benchmark_run(cfg, json_mode=True)

    bundle_b = load_run_bundle(dir_a)
    assert bundle_b.l1 is not None and bundle_b.l4 is not None
    bundle_b.manifest.run_id = "run_b_powersave"
    bundle_b.l0.fingerprint.cpu_governor = "powersave"
    bundle_b.manifest.fingerprint = bundle_b.l0.fingerprint
    bundle_b.l1.cpu.stream_triad_gbps = 810.0
    bundle_b.l4.infer_rows.reverse()
    comp = compare_runs(bundle_a, bundle_b)
    l4_metrics = [m for m in comp.metrics if m.metric.startswith("L4 ")]
    assert len(l4_metrics) == 5 and all(m.delta_pct == 0 for m in l4_metrics)

    assert sum(m.metric.startswith("L1 FS ") for m in comp.metrics) == 3
    fs_cfg = bundle_b.manifest.resolved_config["stages"]["l1_micro"]["filesystem"]
    fs_cfg["seq_block_size_kb"] //= 2
    assert not any(m.metric.startswith("L1 FS ") for m in compare_runs(bundle_a, bundle_b).metrics)
    fs_cfg["seq_block_size_kb"] *= 2
    buffered, direct = bundle_b.l1.filesystems
    bundle_b.l1.filesystems.append(buffered.model_copy())
    direct.engine = "native_buffered"

    single, ddp, fsdp = bundle_b.l4.train_rows
    single.checkpointed = False
    ddp.model_id = "tiny_qwen3"
    bundle_b.l4.train_rows.append(fsdp.model_copy())
    decode, prefill = bundle_b.l4.infer_rows
    decode.adaptive = True
    prefill.world_size = prefill.dp_replicas = 1
    unmatched = compare_runs(bundle_a, bundle_b)
    assert not any(m.metric.startswith(("L4 ", "L1 FS ")) for m in unmatched.metrics)

    # Re-exporting a legacy waterfall must not attribute it to either duplicate.
    replay = export_run_bundle(bundle_b, out_dir)
    assert "No step-time breakdown is available." in (replay / "report.html").read_text()
    assert "Where Does Training Step Time Go?" not in (replay / "summary.md").read_text()
    assert "4. Step-Time Breakdown" not in render_run_dashboard(bundle_b, run_dir=replay)
    assert "waterfall_l4_ms" not in bundle_b.digest.headline_kpis
    metrics = pq.read_table(replay / "metrics.parquet").to_pylist()
    duplicates = [r for r in metrics if r["category"] == "train_fsdp2"]
    assert len(duplicates) == 2
    assert all(r["predicted_ms"] is r["prediction_error_pct"] is None for r in duplicates)

    assert comp.has_env_drift is True
    assert any(d.field == "cpu_governor" for d in comp.env_drifts)
    assert next(m.value_b for m in comp.metrics if "STREAM Triad" in m.metric) == 810.0
    rendered = render_comparison_terminal(comp)
    assert "cpu_governor" in rendered

    ref_b300 = load_reference_card("nvidia_b300_sxm")
    ref_comp = compare_run_to_reference(bundle_a, ref_b300)
    assert ref_comp.mode == "run_vs_ref"
    mamf_row = next(m for m in ref_comp.metrics if "BF16 MAMF" in m.metric)
    assert pytest.approx(mamf_row.ratio_a_over_b, rel=1e-3) == 1935.0 / 2250.0


def test_gpu_jit_failure_blocks_before_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    def missing_headers() -> None:
        raise RuntimeError("missing Python.h")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(cli_main, "prepare_triton", missing_headers)
    for args, field in [(["doctor"], "jit_error"), (["run", "--suite", "quick"], "error")]:
        result = CliRunner().invoke(cli_main.app, [*args, "--json"])
        assert result.exit_code == ExitCode.PREFLIGHT_BLOCKED
        assert json.loads(result.stdout)[field] == "missing Python.h"


def test_typer_cli_commands_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    mount_dir = tmp_path / "m"
    mount_dir.mkdir()
    out_dir = tmp_path / "runs"

    # 1. doctor & version
    res_ver = runner.invoke(cli_main.app, ["--version"])
    assert res_ver.exit_code == 0
    assert "bench 0.1.0" in res_ver.stdout

    # Exercise the CPU-only package layout even on a CUDA development machine.
    with monkeypatch.context() as cpu:
        cpu.setitem(sys.modules, "cuda", None)
        cpu.delitem(sys.modules, "cuda.core", raising=False)
        res_doc = runner.invoke(cli_main.app, ["doctor", "--json"])
    assert res_doc.exit_code == 0
    doc_json = json.loads(res_doc.stdout)
    assert doc_json["ready"] is True
    assert doc_json["optional_packages"]["cuda.core"] is False

    # 2. Healthy run -> exit code 0
    _mock_dp8(monkeypatch, mount_dir, with_warning=False)
    res_probe_ok = runner.invoke(cli_main.app, ["probe", "--json"])
    assert res_probe_ok.exit_code == int(ExitCode.HEALTHY)
    probe_data = json.loads(res_probe_ok.stdout)
    assert probe_data["l0"]["backend"] == "cuda"
    assert "gpu-node-07" in render_probe_summary(L0ProbeResult.model_validate(probe_data["l0"]))

    config = tmp_path / "config.toml"
    config.write_text(
        'suite = "quick"\nrun_name = "healthy_node"\n'
        f'output_dir = "{out_dir}"\nreference_card = "nvidia_b300_sxm"\n'
    )
    res_run_ok = runner.invoke(cli_main.app, ["run", "-c", str(config), "--yes", "--json"])
    assert res_run_ok.exit_code == int(ExitCode.HEALTHY)
    run_ok_json = json.loads(res_run_ok.stdout)
    assert run_ok_json["scratch_cleaned"] is True
    assert "reference_comparison" in run_ok_json
    healthy_dir = Path(run_ok_json["run_dir"])
    assert healthy_dir.parent == out_dir and "healthy_node" in healthy_dir.name

    # 3. Warning run -> exit code 2
    _mock_dp8(monkeypatch, mount_dir, with_warning=True)
    res_run_warn = runner.invoke(
        cli_main.app,
        [
            "run",
            "--suite",
            "quick",
            "--output-dir",
            str(out_dir),
            "--run-name",
            "warn_node",
            "--yes",
            "--json",
        ],
    )
    assert res_run_warn.exit_code == int(ExitCode.COMPLETED_WITH_WARNINGS)
    warn_dir = Path(json.loads(res_run_warn.stdout)["run_dir"])

    # 4. Bad suite -> exit code 3 (PREFLIGHT_BLOCKED)
    res_bad = runner.invoke(cli_main.app, ["run", "--suite", "no_such_suite", "--json"])
    assert res_bad.exit_code == int(ExitCode.PREFLIGHT_BLOCKED)

    # 5. report & compare commands
    regen_dir = tmp_path / "regen"
    res_rep = runner.invoke(
        cli_main.app, ["report", str(healthy_dir), "--out", str(regen_dir), "--json"]
    )
    assert res_rep.exit_code == 0
    assert (regen_dir / "summary.md").is_file()
    assert (regen_dir / "report.html").is_file()

    res_cmp_ref = runner.invoke(
        cli_main.app, ["compare", str(healthy_dir), "--ref", "nvidia_b300_sxm", "--json"]
    )
    assert res_cmp_ref.exit_code == 0

    res_cmp_runs = runner.invoke(
        cli_main.app, ["compare", str(healthy_dir), str(warn_dir), "--json"]
    )
    assert res_cmp_runs.exit_code == 0
