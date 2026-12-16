"""L1 CPU bandwidth, GEMM sweeps and local collective measurements."""

import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from bench.config import load_benchmark_config
from bench.config.schemas import StatisticalRigorConfig
from bench.core.models import (
    CollectivesResult,
    GemmSample,
    GemmSweep,
    GpuMicroResult,
    L0ProbeResult,
    TimingSummary,
)
from bench.kernels import (
    rtc_loader,
)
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
from bench.microbench.cpu import suite as cpu
from bench.microbench.gpu import suite as gpu_suite
from bench.microbench.gpu.suite import _measure_sweep, _target_m, gpu_measurement_findings
from bench.microbench.network import suite as network
from bench.microbench.stability.suite import _DeviceStabilitySensor
from bench.probe import run_l0_probe
from bench.probe.auto_discover import discover_gpus
from bench.runners import nccl_rccl_runner, perftest_runner


def test_stream_selects_only_available_physical_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        "/node0/cpulist": "0-1,4-5",
        "/node1/cpulist": "2-3,6-7",
        **{
            f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list": f"{i % 4},{i % 4 + 4}"
            for i in range(8)
        },
    }
    monkeypatch.setattr(cpu.glob, "glob", lambda glob: ["/node0/cpulist", "/node1/cpulist"])
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda pid: {1, 2, 4, 5, 6}, raising=False)
    monkeypatch.setattr(Path, "read_text", lambda p, **kwargs: files[str(p)])
    assert cpu._discover_numa_cpulists(8) == {"numa_0": [1, 4], "numa_1": [2]}


def test_cpu_clocks_require_separate_load_measurements() -> None:
    assert cpu._estimate_core_clocks(None, 8, 100) == (None, None)
    assert cpu._estimate_core_clocks(lambda threads, iters: 0.0, 8, 100) == (None, None)
    rates = {(1, 100): 4.125, (8, 100): 3.625}
    assert cpu._estimate_core_clocks(lambda n, iters: rates[n, iters], 8, 100) == (4.125, 3.625)


def test_native_probes_prefer_wheel_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_live_cpu_microbench() -> None:
    cfg = load_benchmark_config(
        suite="quick",
        dot_overrides=("workload.stats.min_measure_ms=40", "workload.stats.min_warmup_ms=20"),
    )
    l0, _ = run_l0_probe(cfg)
    res = run_cpu_microbench(cfg, l0)

    assert res.stream_array_bytes and res.stream_array_bytes % 64 == 0
    assert res.stream_threads and res.stream_threads > 0
    if res.native_c_extension_used:
        nodes = cpu._discover_numa_cpulists(l0.cpu.logical_cpus)
        cores = sum(map(len, nodes.values()))
        assert res.stream_threads <= min(cores, int(os.environ.get("OMP_THREAD_LIMIT", cores)))
        assert res.per_numa_triad_gbps.keys() == nodes.keys()
    assert res.stream_triad_gbps is not None and res.stream_triad_gbps > 5.0
    assert res.stream_copy_gbps is not None and res.stream_copy_gbps > 5.0
    assert res.stream_scale_gbps and res.stream_scale_gbps > 0
    assert res.stream_add_gbps and res.stream_add_gbps > 0
    assert all(rate > 0 for rate in res.per_numa_triad_gbps.values())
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


def _gemm_sample(
    m: int, n: int, k: int, tflops: float, *, jitter: float = 0, batch_ms: float = 10
) -> GemmSample:
    """Generate a distribution with the specified median rate and event batch duration."""
    ms = 2 * m * n * k / (1e9 * tflops)
    timing = TimingSummary.from_samples_ms([ms * (1 - jitter), ms * (1 + jitter)] * 20)
    timing.repeats_per_sample = max(1, int(batch_ms / ms) + 1)
    return GemmSample(shape=(m, n, k), timing=timing)


def test_gemm_telemetry_brackets_hot_timing_and_stays_with_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = Mock()
    calls.energy.read_sm_clock_mhz.side_effect = [1800, 2000, None, 2200, None, None, None, None]
    calls.energy.read_energy_mj.side_effect = [0, 50000, None, None, None, None, None, None]
    calls.energy.read_power_watts.side_effect = [100, 200, 300, None, None, None, None]
    calls.sampler.window_clocks.side_effect = [[1700, 2100, 2000], [2100], [], []]
    calls.time.monotonic.side_effect = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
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
        sampler=calls.sampler,
        controls=(),
    )
    events = [call[0] for call in calls.mock_calls]
    for i, event in enumerate(events):
        if event == "benchmark":
            assert events[i - 1] == events[i + 1] == "time.monotonic"
            assert events[i - 2] == events[i + 2] == "energy.read_sm_clock_mhz"
    assert [p.clock_samples for p in sweeps["bf16"].samples] == [3, 1, 0, 0]
    for call in calls.benchmark.call_args_list:
        assert call.kwargs["batch_repeats"] and not call.kwargs["stats"].flush_llc_cache
    assert [(p.sm_clock_mhz, p.power_watts) for p in sweeps["bf16"].samples] == [
        (2000, 100),  # 50 J over 0.5 seconds
        (2200, 250),  # power snapshots for the fastest (rectangular) shape
        (None, None),
        (None, None),
    ]
    assert mean_watts == 250
    assert efficiency == {"bf16": 4.8}


@pytest.mark.parametrize(("index", "watts"), [(0, 350), (1, 250)])
def test_rocm_sensors_use_visible_hip_order_and_mhz(
    monkeypatch: pytest.MonkeyPatch, index: int, watts: int
) -> None:
    amd = Mock()
    amd.amdsmi_get_processor_handles.return_value = ["a", "hidden", "b"]
    amd.amdsmi_get_clk_freq.return_value = {"current": 2}
    amd.amdsmi_get_temp_metric.return_value = 60
    power = {"a": 250, "hidden": 450, "b": 350}
    amd.amdsmi_get_power_info.side_effect = lambda h: {"average_socket_power": power[h]}
    monkeypatch.setitem(sys.modules, "amdsmi", amd)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.cuda, "_get_amdsmi_handler", lambda i: ("b", "a")[i], raising=False)
    energy = gpu_suite._GpuEnergyTracker(index)
    sensor = _DeviceStabilitySensor(index)
    assert energy.read_power_watts() == watts
    for clk, expected in [(2300, 2300), (0, None), ("N/A", None), (0xFFFFFFFF, None)]:
        amd.amdsmi_get_clock_info.return_value = {"clk": clk}
        assert energy.read_sm_clock_mhz() == expected
        assert sensor.sample()[:2] == (expected, watts)
    amd.amdsmi_get_power_info.side_effect = None
    amd.amdsmi_get_power_info.return_value = {
        "average_socket_power": "N/A",
        "current_socket_power": 350,
    }
    assert energy.read_power_watts() == 350
    amd.amdsmi_get_power_info.return_value = {"average_socket_power": 0xFFFFFFFF}
    assert energy.read_power_watts() is None
    amd.amdsmi_get_clk_freq.assert_not_called()


def test_projection_controls_can_win_without_changing_the_plateau() -> None:
    sweep = _measure_sweep(
        "bf16",
        lambda m, n, k: _gemm_sample(m, n, k, 2000 if n == 8192 else 2400),
        budget_bytes=8 * 1024**3,
        bandwidth_gbps=8000,
        launch_us=5,
        stats=StatisticalRigorConfig(),
        controls=((4096, 2048, 6144), (16384, 65536, 65536)),
    )
    assert sweep.stop_reason == "plateau"
    assert [p.shape for p in sweep.samples] == [
        (2048, 8192, 8192),
        (4096, 8192, 8192),
        (8192, 8192, 8192),
        (4096, 2048, 6144),
    ]
    assert max(p.tflops for p in sweep.samples) == pytest.approx(2400)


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
    ("rates", "jitter", "batch_ms"),
    [
        pytest.param([2000] * 5, 0, 0, id="short"),
        pytest.param([2000] * 5, 0.05, 10, id="noisy"),
        pytest.param([1000, 2000, 4000, 6000, 8000], 0, 10, id="rising"),
        pytest.param([2000, 2400, 2000, 2000, 2000], 0, 10, id="early-peak"),
        pytest.param([2400, 2400, 2000, 2400, 2400], 0, 10, id="square-dip"),
    ],
)
def test_gemm_saturation_requires_three_converged_rates_near_the_peak(
    rates: list[int], jitter: float, batch_ms: float
) -> None:
    stats = StatisticalRigorConfig()
    throughputs = iter(rates)

    def measure(m: int, n: int, k: int) -> GemmSample:
        return _gemm_sample(m, n, k, next(throughputs), jitter=jitter, batch_ms=batch_ms)

    sweep = _measure_sweep(
        "bf16",
        measure,
        budget_bytes=200 * 1024**3,
        bandwidth_gbps=8000,
        launch_us=5,
        stats=stats,
    )
    assert sweep.stop_reason == "size_limit"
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
    large = _gemm_sample(6144, *nk, tflops, jitter=0.05 if noisy else 0)
    small.sm_clock_mhz = rectangle.sm_clock_mhz = 2000
    large.sm_clock_mhz = clock
    sweep = GemmSweep(
        # Square controls follow the fixed-weight sweep, regardless of M.
        samples=[small, rectangle, large] if fixed else [rectangle, large, small],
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


def test_gpu_microbench_returns_none_when_no_gpus(cpu_l0: L0ProbeResult) -> None:
    cfg = load_benchmark_config(suite="quick")
    assert run_collectives_microbench(cfg, cpu_l0) is None
    assert run_gpu_microbench(cfg, cpu_l0) is None
    assert run_interconnect_microbench(cfg, cpu_l0) is None
    stab, anoms = run_stability_microbench(cfg, cpu_l0)
    assert stab is None
    assert anoms == []


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("complete", [True, False])
def test_collective_grid_and_independent_rdma_loopback(
    backend: str, complete: bool, monkeypatch: pytest.MonkeyPatch, cpu_l0: L0ProbeResult
) -> None:
    cfg = load_benchmark_config(
        suite="quick",
        dot_overrides=[
            "stages.l1_micro.collective_sizes_bytes=[4096,26214400,4294967296]",
            "execution.inject_comm_env.NCCL_DEBUG=WARN",
        ],
    )
    l0 = cpu_l0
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
