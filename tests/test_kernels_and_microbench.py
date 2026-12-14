"""Unit and live-hardware verification tests for Tier 1-3 kernels and L1 microbenchmark suites."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import psutil
import pytest
import torch

from bench.config import load_benchmark_config, load_model_spec
from bench.config.schemas import StatisticalRigorConfig
from bench.core.models import (
    CollectivesResult,
    CpuMicroResult,
    CpuSpec,
    EnvironmentFingerprint,
    GemmSample,
    GemmShape,
    GemmSweep,
    GpuMicroResult,
    GpuSpec,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    OpBenchRow,
    TimingSummary,
    measured_ceilings,
)
from bench.kernels import rtc_loader, run_tier3_gpu_probes, run_triton_sm_clock_probe
from bench.microbench import (
    compute_collective_busbw_gbps,
    label_for_collective_size,
    run_collectives_microbench,
    run_cpu_microbench,
    run_gpu_microbench,
    run_in_process_collectives_test,
    run_interconnect_microbench,
    run_stability_microbench,
)
from bench.microbench.cpu.suite import _estimate_core_clocks
from bench.microbench.gpu import suite as gpu_suite
from bench.microbench.gpu.suite import _measure_sweep, _target_m, gpu_measurement_findings
from bench.microbench.network import suite as network
from bench.microbench.stability.suite import _DeviceStabilitySensor
from bench.probe.auto_discover import discover_gpus
from bench.roofline import run_l3_roofline
from bench.runners import nccl_rccl_runner, perftest_runner


def _make_local_l0_fixture(*, include_gpus: bool = True) -> L0ProbeResult:
    vm = psutil.virtual_memory()
    phys = psutil.cpu_count(logical=False) or 4
    logical = psutil.cpu_count(logical=True) or phys
    cpu = CpuSpec(
        vendor="AMD",
        brand="Local Host CPU",
        arch="x86_64",
        sockets=1,
        physical_cores=phys,
        logical_cpus=logical,
        numa_nodes=1,
        l3_cache_bytes=64 * 1024 * 1024,
        total_ram_bytes=int(vm.total),
        free_ram_bytes=int(vm.available),
    )

    gpus: list[GpuSpec] = []
    backend: str = "cpu"
    if include_gpus and torch.cuda.is_available():
        backend = "rocm" if torch.version.hip is not None else "cuda"
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpus.append(
            GpuSpec(
                index=0,
                vendor="amd" if backend == "rocm" else "nvidia",
                name=props.name,
                arch_code=f"sm_{props.major}{props.minor}" if backend == "cuda" else "gfx",
                compute_capability=f"{props.major}.{props.minor}",
                reported_sm_cu_count=int(props.multi_processor_count),
                l2_or_llc_bytes=int(getattr(props, "L2_cache_size", 32 * 1024 * 1024)),
                vram_total_bytes=int(total_b),
                vram_free_bytes=int(free_b),
            )
        )

    fp = EnvironmentFingerprint(
        hostname="localhost",
        os_release="Linux",
        kernel_version="6.x",
        python_version="3.12",
        torch_version=torch.__version__,
    )
    return L0ProbeResult(
        timestamp_utc=datetime.now(UTC).isoformat(),
        backend=backend,  # type: ignore[arg-type]
        cpu=cpu,
        gpus=gpus,
        fingerprint=fp,
    )


def test_cpu_clocks_require_separate_load_measurements() -> None:
    assert _estimate_core_clocks(None, 8, 100) == (None, None)
    assert _estimate_core_clocks(lambda threads, iters: 0.0, 8, 100) == (None, None)
    rates = {(1, 100): 4.125, (8, 100): 3.625}
    assert _estimate_core_clocks(lambda n, iters: rates[n, iters], 8, 100) == (4.125, 3.625)


def test_cpu_microbench_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify `_find_csrc_dir` resolves installed-wheel `bench/_csrc` ahead of repo `csrc/`
    resolved_csrc = rtc_loader._find_csrc_dir()
    assert resolved_csrc is not None and (resolved_csrc / "cpu_probe.cpp").is_file()

    fake_pkg = tmp_path / "site-packages" / "bench"
    fake_wheel_csrc = fake_pkg / "_csrc"
    fake_kernels = fake_pkg / "kernels"
    fake_wheel_csrc.mkdir(parents=True)
    fake_kernels.mkdir(parents=True)
    monkeypatch.setattr(rtc_loader, "__file__", str(fake_kernels / "rtc_loader.py"))
    assert rtc_loader._find_csrc_dir() == fake_wheel_csrc
    monkeypatch.undo()

    cfg = load_benchmark_config(
        suite="quick",
        dot_overrides=("workload.stats.min_measure_ms=40", "workload.stats.min_warmup_ms=20"),
    )
    l0 = _make_local_l0_fixture(include_gpus=torch.cuda.is_available())
    res = run_cpu_microbench(cfg, l0)

    assert res.stream_triad_gbps is not None and res.stream_triad_gbps > 5.0
    assert res.stream_copy_gbps is not None and res.stream_copy_gbps > 5.0
    assert res.single_core_ghz is not None and 0.5 < res.single_core_ghz < 10.0
    assert res.all_core_sustained_ghz is not None and 0.5 < res.all_core_sustained_ghz < 10.0
    assert "16KB_L1" in res.cache_latency_ladder_ns
    assert "32MB_L3_LLC" in res.cache_latency_ladder_ns
    # Monotonic hierarchy sanity: DRAM or LLC latency exceeds L1 data cache latency
    if "256MB_DRAM" in res.cache_latency_ladder_ns:
        assert res.cache_latency_ladder_ns["256MB_DRAM"] > res.cache_latency_ladder_ns["16KB_L1"]
    assert res.compute_tflops.get("fp32", 0.0) > 0.05
    assert res.bpe_tokenizer_mtok_per_s is not None and res.bpe_tokenizer_mtok_per_s > 0.5
    assert res.eager_dispatch_latency_us is not None and res.eager_dispatch_latency_us > 0.0


def _gemm_sample(m: int, n: int, k: int, tflops: float) -> GemmSample:
    ms = 2 * m * n * k / (1e9 * tflops)
    # Sufficient repetitions per independent timing sample even for sub-ms calls.
    timing = TimingSummary.from_samples_ms([ms] * 40).model_copy(
        update={"repeats_per_sample": max(1, int(10 / ms) + 1)}
    )
    return GemmSample(shape=(m, n, k), timing=timing)


def test_gemm_telemetry_brackets_hot_timing_and_stays_with_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = Mock()
    calls.energy.read_sm_clock_mhz.side_effect = [1800, 2000, None, 2200, None, None, None, None]
    calls.energy.read_energy_mj.side_effect = [0, 50000, None, None, None, None, None, None]
    calls.energy.read_power_watts.side_effect = [100, 200, 300, None, None, None, None]
    calls.time.perf_counter.side_effect = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
    calls.benchmark.side_effect = [
        _gemm_sample(m, 8192, 8192, tf).timing
        for m, tf in [(2048, 1000), (4096, 1200), (8192, 1050), (12288, 800)]
    ]
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(gpu_suite, "_build_matmul_runner", Mock())
    monkeypatch.setattr(gpu_suite, "time", calls.time)
    monkeypatch.setattr(gpu_suite, "benchmark_callable", calls.benchmark)
    sweeps, efficiency, mean_watts = gpu_suite._sweep_device_mamf(
        device=torch.device("cuda:0"),
        dtypes=("bf16",),
        budget_bytes=8 * (8192**2 + 2 * 12288 * 8192),
        bandwidth_gbps=8000,
        launch_us=None,
        stats=StatisticalRigorConfig(),
        energy=calls.energy,
    )
    events = [call[0] for call in calls.mock_calls]
    for i, event in enumerate(events):
        if event == "benchmark":
            assert events[i - 1] == events[i + 1] == "energy.read_sm_clock_mhz"
    for call in calls.benchmark.call_args_list:
        assert call.kwargs["batch_repeats"] and not call.kwargs["stats"].flush_llc_cache
    assert [(p.sm_clock_mhz, p.power_watts) for p in sweeps["bf16"].samples] == [
        (1900, 100),  # 50 J over 0.5 seconds
        (2200, 250),  # power snapshots for the fastest (rectangular) shape
        (None, None),
        (None, None),
    ]
    assert mean_watts == 250
    assert efficiency == {"bf16": 4.8}


def test_amd_clock_is_mhz_not_frequency_index(monkeypatch: pytest.MonkeyPatch) -> None:
    amd = Mock()
    amd.amdsmi_get_processor_handles.return_value = [object()]
    amd.amdsmi_get_clk_freq.return_value = {"current": 2}
    amd.amdsmi_get_power_info.return_value = {
        "average_socket_power": "N/A",
        "current_socket_power": 350,
    }
    monkeypatch.setitem(sys.modules, "amdsmi", amd)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    energy = gpu_suite._GpuEnergyTracker(0)
    sensor = _DeviceStabilitySensor(0)
    for clk, expected in [(2300, 2300), (0, None), ("N/A", None), (0xFFFFFFFF, None)]:
        amd.amdsmi_get_clock_info.return_value = {"clk": clk}
        assert energy.read_sm_clock_mhz() == expected
        assert sensor.sample()[0] == expected
    assert energy.read_power_watts() == 350
    amd.amdsmi_get_power_info.return_value = {"average_socket_power": 0xFFFFFFFF}
    assert energy.read_power_watts() is None
    amd.amdsmi_get_clk_freq.assert_not_called()


def test_gemm_plateau_requires_convergence_and_multiple_larger_shapes() -> None:
    stats = StatisticalRigorConfig()
    bf16 = _target_m("bf16", 8192, 8192, 2000, 8000, 5)
    nvfp4 = _target_m("nvfp4", 8192, 8192, 11000, 8000, 5)
    assert bf16 is not None and nvfp4 is not None and bf16 < nvfp4
    # A narrow projection may remain bandwidth-bound even as M grows to infinity.
    assert _target_m("nvfp4", 2048, 2048, 13500, 8000, 5) is None
    sweep = _measure_sweep(
        "nvfp4",
        lambda m, n, k: _gemm_sample(m, n, k, 11000),
        budget_bytes=200 * 1024**3,
        bandwidth_gbps=8000,
        launch_us=5,
        stats=stats,
    )
    series = sweep.samples
    assert sweep.stop_reason == "plateau"
    assert sweep.fixed_nk == (8192, 8192)
    # Three flat samples are insufficient before the launch-amortization target.
    assert sweep.target_m == nvfp4 and 8192 < nvfp4 <= 12288
    assert [p.shape for p in series] == [(m, 8192, 8192) for m in (2048, 4096, 8192, 12288)]
    assert all(p.tflops == pytest.approx(11000) for p in series)
    assert all(p.timing.measured_ms >= stats.min_measure_ms for p in series)


@pytest.mark.parametrize(
    "fault", ["insufficient_time", "noise", "growth", "drop", "rectangular_peak"]
)
def test_unconfirmed_gemm_at_size_limit(fault: str) -> None:
    stats = StatisticalRigorConfig()

    def measure(m: int, n: int, k: int) -> GemmSample:
        tf = 2000.0
        if fault == "growth":
            tf *= m / 4096
        if (fault == "drop" and m == 4096) or (fault == "rectangular_peak" and m != n):
            tf *= 1.2
        point = _gemm_sample(m, n, k, tf)
        if fault == "noise":
            point.timing.cv_pct = 5.0
        if fault == "insufficient_time":
            point.timing.repeats_per_sample = 1
        return point

    sweep = _measure_sweep(
        "bf16",
        measure,
        budget_bytes=200 * 1024**3,
        bandwidth_gbps=8000,
        launch_us=5,
        stats=stats,
    )
    assert sweep.stop_reason == "size_limit", fault
    assert [p.shape for p in sweep.samples] == [
        (m, 8192, 8192) for m in (2048, 4096, 8192, 12288, 16384)
    ]
    gpu = GpuMicroResult(hbm_triad_gbps=8000, mamf_sweeps={"bf16": sweep})
    assert gpu_measurement_findings(gpu, stats)[0].code == "GEMM_PLATEAU_UNCONFIRMED"


@pytest.mark.parametrize(
    ("budget", "tf", "expected"),
    [
        (1, 2000, "memory_limit"),
        (8 * (8192**2 + 2 * 4096 * 8192), 2000, "memory_limit"),
        (32 * 1024**3, 2, "time_limit"),
        (32 * 1024**3, 0, "unavailable"),
    ],
)
def test_gemm_memory_and_time_limits_do_not_claim_saturation(
    budget: int, tf: int, expected: str
) -> None:
    stats = StatisticalRigorConfig()
    sweep = _measure_sweep(
        "bf16",
        lambda m, n, k: _gemm_sample(m, n, k, tf) if tf else None,
        budget_bytes=budget,
        bandwidth_gbps=8000,
        launch_us=None,
        stats=stats,
    )
    assert sweep.stop_reason == expected
    assert sweep.fixed_nk == (8192, 8192)
    assert all(
        8 * (m * k + n * k + m * n) <= budget for m, n, k in (p.shape for p in sweep.samples)
    )
    if budget == 8 * (8192**2 + 2 * 4096 * 8192):
        assert [p.shape[0] for p in sweep.samples] == [2048, 4096]


@pytest.mark.parametrize(
    ("tflops", "clock", "noisy", "expected"),
    [
        (800, 1950, False, True),
        (810, 1950, False, False),
        (750, 2200, False, True),
        (750, None, False, True),
        (750, 1950, True, False),
    ],
)
@pytest.mark.parametrize("fixed", [True, False])
def test_gemm_shape_drop_requires_reliable_comparable_shapes(
    fixed: bool, tflops: float, clock: float | None, noisy: bool, expected: bool
) -> None:
    stats = StatisticalRigorConfig()
    small = _gemm_sample(4096, 4096, 4096, 1000)
    rectangle = _gemm_sample(4096, 6144, 2048, 1500)
    nk = (4096, 4096) if fixed else (6144, 6144)
    large = _gemm_sample(6144, *nk, tflops)
    small.sm_clock_mhz = rectangle.sm_clock_mhz = 2000
    large.sm_clock_mhz = clock
    if noisy:
        large.timing.cv_pct = 5.0
    sweep = GemmSweep(
        samples=[small, rectangle, large],
        fixed_nk=nk if fixed else None,
        stop_reason="memory_limit",
    )
    gpu = GpuMicroResult(hbm_triad_gbps=8000, mamf_sweeps={"bf16": sweep})
    drops = [a for a in gpu_measurement_findings(gpu, stats) if a.code == "GEMM_SHAPE_DROP"]
    assert len(drops) == int(expected)
    if expected:
        assert drops[0].severity == "info"
        assert "4096 to 6144" in drops[0].detail
        assert ("MHz" in drops[0].detail) == (clock is not None)
        assert ("M sweep" in drops[0].detail) == fixed


def _legacy_op(name: str, label: str) -> OpBenchRow:
    return OpBenchRow.model_validate(
        {
            "op_name": name,
            "shape_desc": label,
            "dtype": "bf16",
            "flops": 1e12,
            "bytes_accessed": 1e9,
            "arithmetic_intensity": 1000,
            "timing": TimingSummary.from_samples_ms([62.5]),
            "achieved_tflops": 16,
            "achieved_gbps": 16,
            "kernel_efficiency_pct": 130,
        }
    )


def test_roofline_does_not_promote_faster_operators_or_invent_missing_ceilings() -> None:
    cfg = load_benchmark_config(suite="quick")
    l0 = _make_local_l0_fixture(include_gpus=False)
    l0.cpu.derived_dense_tflops_spec = {"bf16": 20.0, "fp32": 10.0}
    l0.cpu.derived_mem_bw_spec_gbps = 100.0
    l1 = L1MicroResult(cpu=CpuMicroResult(stream_triad_gbps=80, compute_tflops={"bf16": 12}))
    spec = load_model_spec()
    op = _legacy_op("qkv_proj", "N=4096,M=4096,K=2048")
    assert op.shape == GemmShape(M=4096, K=2048, N=4096)
    l2 = L2OpResult(ops=[op])
    assert measured_ceilings(l1, gpu=True, dtype="bf16") == (None, None)
    assert measured_ceilings(l1, gpu=False, dtype="fp32") == (None, 80)
    result, _ = run_l3_roofline(cfg, spec, l0, l1, l2)
    assert [(r.dtype, r.empirical_mamf_tflops) for r in result.ridge_points] == [("bf16", 12)]
    missing, _ = run_l3_roofline(cfg, spec, l0, None, l2)
    assert not missing.ridge_points and not missing.predictions


def test_training_uses_only_compatible_timings_and_efficiencies() -> None:
    cfg = load_benchmark_config(suite="quick")
    spec = load_model_spec()
    l0 = _make_local_l0_fixture(include_gpus=False)
    l1 = L1MicroResult(cpu=CpuMicroResult(stream_triad_gbps=80, compute_tflops={"bf16": 12}))
    d = spec.arch.hidden_size
    incompatible = [
        _legacy_op("qkv_proj", f"M=4096,K={d},N=1"),
        _legacy_op("rmsnorm", f"M=4096,D={d},V=32"),
        _legacy_op("rmsnorm", f"M=4096,D={d},Dff=64"),
    ]
    baseline = run_l3_roofline(cfg, spec, l0, l1)
    assert run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=incompatible)) == baseline
    valid = _legacy_op("rmsnorm", f"D={d},M=4096")
    clean = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=[valid]))
    assert clean != baseline
    mixed = L2OpResult(ops=[*incompatible, valid])
    assert run_l3_roofline(cfg, spec, l0, l1, mixed) == clean


def test_decode_requires_every_physical_projection() -> None:
    cfg = load_benchmark_config(suite="quick")
    spec = load_model_spec()
    l0 = _make_local_l0_fixture(include_gpus=False)
    l1 = L1MicroResult(cpu=CpuMicroResult(stream_triad_gbps=80, compute_tflops={"bf16": 12}))
    m = cfg.stages.l4_llm.infer_decode_points[0].batch_size
    ops = [_legacy_op(name, f"N={n},M={m},K={k}") for name, k, n, _ in spec.inference_projections]
    result, _ = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=ops))
    assert any(p.uses_l2_projections for p in result.predictions if p.workload_type == "decode")
    name, k, n, _ = spec.inference_projections[0]
    ops[0] = _legacy_op(name, f"N={n + 1},M={m},K={k}")
    partial = run_l3_roofline(cfg, spec, l0, l1, L2OpResult(ops=ops))
    assert partial == run_l3_roofline(cfg, spec, l0, l1)


def test_gpu_microbench_returns_none_when_no_gpus() -> None:
    cfg = load_benchmark_config(suite="quick")
    l0_cpu = _make_local_l0_fixture(include_gpus=False)
    assert run_gpu_microbench(cfg, l0_cpu) is None
    assert run_interconnect_microbench(cfg, l0_cpu) is None
    stab, anoms = run_stability_microbench(cfg, l0_cpu)
    assert stab is None
    assert anoms == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_live_gpu_tier1_tier2_tier3_and_interconnect_and_stability() -> None:
    cfg = load_benchmark_config(
        suite="quick",
        dot_overrides=(
            "workload.dtypes=[bf16,fp8_e4m3,nvfp4]",
            "workload.stats.min_warmup_ms=25",
            "workload.stats.min_measure_ms=60",
            "stages.l1_micro.stability.burn_duration_seconds=2.0",
        ),
    )
    l0 = _make_local_l0_fixture(include_gpus=True)

    # 1. Verify Tier-3 NVRTC/HIPRTC probe directly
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

    # 2. Full L1 GPU microbench (Triton BabelStream Triad + LLC BW + MAMF across BF16/FP8/NVFP4)
    gpu_res = run_gpu_microbench(cfg, l0)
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
    assert all(p.shape[0] <= 16384 and p.shape[1:] == (8192, 8192) for p in points)
    assert len(gpu_res.per_gpu) >= 1

    # 3. PCIe H2D / D2H / bidirectional duplex interconnect microbench
    ic_res = run_interconnect_microbench(cfg, l0)
    assert ic_res is not None
    assert ic_res.host_to_device_pinned_gbps > 2.0
    assert ic_res.device_to_host_pinned_gbps > 2.0
    assert ic_res.bidir_h2d_d2h_gbps is not None and ic_res.bidir_h2d_d2h_gbps > 2.0
    assert len(ic_res.numa_gpu_affinity_gbps) >= 1

    # 4. 2-second coupled Tensor + HBM power-virus stability & bitwise SDC burn
    stab_res, stab_anoms = run_stability_microbench(cfg, l0)
    assert stab_res is not None
    assert stab_res.duration_seconds >= 1.8
    assert stab_res.sustained_tflops is not None and stab_res.sustained_tflops > 5.0
    assert stab_res.checksum_passed is True
    assert not any(a.severity == "critical" for a in stab_anoms)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("complete", [True, False])
def test_collective_grid_and_independent_rdma_loopback(
    backend: str,
    complete: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_benchmark_config(
        suite="quick",
        dot_overrides=[
            "stages.l1_micro.collective_sizes_bytes=[4096,26214400,4294967296]",
            "execution.inject_comm_env.NCCL_DEBUG=WARN",
        ],
    )
    l0 = _make_local_l0_fixture(include_gpus=False)
    l0.backend = "cuda" if backend == "cuda" else "rocm"
    _, l0.gpus, _ = discover_gpus(mock_gpus=2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2**30, 2**30))
    monkeypatch.setattr(nccl_rccl_runner, "find_external_binary", lambda name: name)
    monkeypatch.setattr(perftest_runner, "find_external_binary", lambda name: name)

    def nccl(
        cmd: list[str], *, env: dict[str, str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert env["NCCL_DEBUG"] == "WARN" and env["PATH"] == os.environ["PATH"]
        assert cmd[cmd.index("-g") + 1] == "2"
        size = int(cmd[cmd.index("-b") + 1])
        assert size in (4096, 26214400)
        assert cmd[cmd.index("-e") + 1] == str(size)
        if not complete and cmd[0] == "reduce_scatter_perf" and size == 26214400:
            return subprocess.CompletedProcess(cmd, 0, stdout="no measurement")
        stdout = f"{size} {size // 2} bf16 sum -1 71.2 368.1 644.3 0"
        if cmd[0] == "alltoall_perf":
            stdout += " 80.1 320.0 560.0 N/A"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout)

    monkeypatch.setattr(nccl_rccl_runner.subprocess, "run", nccl)

    def perftest(binary: str, args: list[str], **kwargs: object) -> dict[str, float]:
        if binary == "ib_write_lat":
            return {"lat_p50_us": 1.25}
        gpu = f"--use_{backend}=0" in args
        return {"bw_gbps": 81.0 if gpu else 77.0}

    monkeypatch.setattr(perftest_runner, "_exec_server_client_pair", perftest)
    fallback = Mock(return_value=CollectivesResult(incast_p99_over_p50=1.2))
    monkeypatch.setattr(network, "run_in_process_collectives_test", fallback)
    result = run_collectives_microbench(cfg, l0)
    assert result is not None
    assert result.rdma_p2p_host_bw_gbps == 77.0
    assert result.rdma_p2p_gdr_bw_gbps == 81.0
    assert result.rdma_p2p_lat_us == 1.25
    if complete:
        fallback.assert_not_called()
        assert all(r.tool_time_us == 71.2 for r in result.rows)
        assert {(r.collective, r.size_bytes) for r in result.rows} == {
            (op, size) for op in network.COLLECTIVE_NAMES for size in (4096, 26214400)
        }
        assert {r.backend_runner for r in result.rows} == {
            "nccl-tests" if backend == "cuda" else "rccl-tests"
        }
    else:
        fallback.assert_called_once()
        assert fallback.call_args.kwargs["extra_env"] == {"NCCL_DEBUG": "WARN"}
        assert fallback.call_args.kwargs["sizes_bytes"] == [4096, 26214400]
        assert result.rows == [] and result.incast_p99_over_p50 == 1.2


def test_four_rank_gloo_collectives_busbw_and_labels() -> None:
    # Verify closed-form busbw normalization and Qwen3-1.7B spotlight labels
    assert pytest.approx(compute_collective_busbw_gbps("AllReduce", 100.0, 4), rel=1e-6) == 150.0
    assert pytest.approx(compute_collective_busbw_gbps("ReduceScatter", 100.0, 4), rel=1e-6) == 75.0
    assert pytest.approx(compute_collective_busbw_gbps("AllGather", 100.0, 4), rel=1e-6) == 75.0
    assert pytest.approx(compute_collective_busbw_gbps("AllToAll", 100.0, 4), rel=1e-6) == 75.0

    assert label_for_collective_size is nccl_rccl_runner.label_for_collective_size
    assert label_for_collective_size(3_441_150_000) is not None
    assert label_for_collective_size(4 * 1024**3) is None
    assert label_for_collective_size(4096) is None

    # Single-GPU skip check on `run_collectives_microbench`
    cfg = load_benchmark_config(suite="quick")
    l0_single = _make_local_l0_fixture(include_gpus=False)
    assert run_collectives_microbench(cfg, l0_single) is None

    # Live 4-rank spawned `gloo` collective benchmark verifying DP=4 AllReduce/RS/AG/AllToAll
    coll_res = run_in_process_collectives_test(
        world_size=4,
        backend="gloo",
        sizes_bytes=(4096, 26_214_400),
        warmup_iters=2,
        measure_iters=6,
    )
    assert len(coll_res.rows) == 8  # 2 sizes * 4 collectives
    by_key = {(r.collective, r.size_bytes): r for r in coll_res.rows}

    ar_25m = by_key[("AllReduce", 26_214_400)]
    assert ar_25m.ranks == 4
    assert ar_25m.label == label_for_collective_size(ar_25m.size_bytes)
    assert ar_25m.algbw_gbps > 0.05
    assert pytest.approx(ar_25m.busbw_gbps, rel=1e-2) == ar_25m.algbw_gbps * 1.5
    assert ar_25m.jitter_p99_over_p50 is not None and ar_25m.jitter_p99_over_p50 >= 1.0

    rs_25m = by_key[("ReduceScatter", 26_214_400)]
    assert pytest.approx(rs_25m.busbw_gbps, rel=1e-2) == rs_25m.algbw_gbps * 0.75
    assert coll_res.incast_p99_over_p50 is not None and coll_res.incast_p99_over_p50 >= 1.0
