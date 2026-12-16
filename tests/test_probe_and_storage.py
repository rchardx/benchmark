"""Unit and live hardware tests for `bench.probe`, `bench.runners`, and `bench.microbench.storage`."""

from __future__ import annotations

import errno
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from bench.config import FilesystemBenchConfig, load_benchmark_config, load_model_spec
from bench.core import FilesystemMountResult, MountSpec, ScratchManager
from bench.microbench.storage import run_filesystem_benchmarks
from bench.microbench.storage.filesystem import _evaluate_storage_anomalies
from bench.probe import (
    TelemetrySampler,
    derive_cpu_theoretical_specs,
    derive_gpu_theoretical_specs,
    discover_gpus,
    discover_mounts,
    get_supported_dtypes_for_gpu,
    probe_and_resolve,
    run_l0_probe,
)
from bench.probe.telemetry import DeviceSensor
from bench.runners import (
    discover_external_tools,
    parse_fio_json,
    parse_nccl_tests_stdout,
    parse_perftest_stdout,
    plugins,
)


@patch.dict(os.environ)
def test_triton_assembler_must_cover_all_visible_architectures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def assembler(name: str, unsupported: str) -> Path:
        path = tmp_path / name / "ptxas"
        path.parent.mkdir()
        path.write_text(f'#!/bin/sh\ntest "$1" != "--gpu-name={unsupported}"\n')
        path.chmod(0o755)
        return path

    bundled = assembler("bundled", "sm_103a")
    legacy = assembler("legacy", "sm_103a")
    modern = assembler("modern", "sm_70")
    toolkit = assembler("toolkit", "sm_50")
    os.environ["PATH"] = os.pathsep.join(map(str, (legacy.parent, modern.parent)))
    monkeypatch.setattr(plugins, "_EXTRA_SEARCH_DIRS", (str(toolkit.parent),))
    env = "TRITON_PTXAS_PATH"
    os.environ.pop(env, None)

    assert plugins._select_ptxas(str(bundled), {"sm_90a"}) == str(bundled)
    assert env not in os.environ
    assert plugins._select_ptxas(str(bundled), {"sm_103a"}) == str(modern)
    assert os.environ[env] == str(modern)

    # An explicit assembler must cover the entire fleet. Automatic selection can continue.
    targets = {"sm_70", "sm_103a"}
    with pytest.raises(RuntimeError, match="sm_70"):
        plugins._select_ptxas(str(bundled), targets)
    del os.environ[env]
    assert plugins._select_ptxas(str(bundled), targets) == str(toolkit)


def test_live_l0_probe_and_telemetry_on_host() -> None:
    cfg = load_benchmark_config(suite="quick")
    l0, anomalies = run_l0_probe(cfg)

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert l0.cpu.physical_cores >= 1
    assert l0.cpu.logical_cpus >= l0.cpu.physical_cores
    assert l0.cpu.total_ram_bytes > 0
    assert l0.cpu.l3_cache_bytes is not None and l0.cpu.l3_cache_bytes >= 1024 * 1024
    assert l0.cpu.derived_dense_tflops_spec.get("fp32", 0.0) > 0.0
    assert l0.fingerprint.python_version.startswith("3.12")
    assert isinstance(anomalies, list)
    assert len(l0.mounts) >= 1

    if torch.cuda.is_available():
        assert l0.backend in ("cuda", "rocm")
        assert len(l0.gpus) >= 1
        g0 = l0.gpus[0]
        assert g0.reported_sm_cu_count > 0
        assert g0.vram_total_bytes > 0
        assert g0.l2_or_llc_bytes > 0
        assert g0.derived_mem_bw_spec_gbps is not None and g0.derived_mem_bw_spec_gbps > 100.0
        assert g0.derived_dense_tflops_spec.get("bf16", 0.0) > 10.0

    start = time.monotonic()
    with TelemetrySampler(sampling_hz=25, backend=l0.backend) as sampler:
        sampler.set_stage("l1_gpu")
        time.sleep(0.16)
    samples = sampler.samples
    clocks = sampler.window_clocks(0, start, time.monotonic())
    assert sorted(clocks) == sorted(
        s.sm_clock_mhz for s in samples if s.device_index == 0 and s.sm_clock_mhz
    )
    assert not sampler.window_clocks(0, start - 1, start - 0.1)
    assert len(samples) >= 2
    assert any(s.stage == "l1_gpu" for s in samples)
    if torch.cuda.is_available():
        assert any(s.device_index == 0 for s in samples)


@pytest.mark.parametrize(
    ("sockets", "channels", "dimms", "reported", "estimated"),
    [
        (1, 4, 1, 4, False),
        (2, 8, 1, 16, False),
        (2, 8, 2, 32, False),
        (2, 8, 2, 16, True),
        (2, 8, 2, 15, None),
    ],
)
def test_xeon_bandwidth_depends_on_channels_and_configured_rates(
    sockets: int, channels: int, dimms: int, reported: int, estimated: bool | None
) -> None:
    from bench.probe.auto_discover import _xeon_memory_layout

    slots = [(s, ch, d) for s in range(sockets) for ch in range(channels) for d in range(dimms)]
    labels = [f"CPU_SrcID#{s}_MC#{ch}_Chan#0_DIMM#{d}" for s, ch, d in slots]
    properties = "\n".join(
        f"MEMORY_DEVICE_{index}_{field}"
        for index, (socket, ch, dimm) in enumerate(slots[:reported])
        for field in (
            "CONFIGURED_SPEED_MTS=5200",
            "SPEED_MTS=6400",
            "DATA_WIDTH=64",
            f"BANK_LOCATOR=P{socket}_Node0_Channel{ch}_Dimm{dimm}",
        )
    )
    layout = _xeon_memory_layout(properties, labels, sockets)
    expected = None if estimated is None else (sockets * channels, 5200, estimated)
    assert layout == expected
    assert _xeon_memory_layout(properties.replace("5200", "4800", 1), labels, sockets) is None
    assert (
        _xeon_memory_layout(
            properties.replace("CONFIGURED_SPEED_MTS", "SPEED_MTS"), labels, sockets
        )
        is None
    )
    if estimated:
        # Partial rates require symmetric population and one complete socket.
        assert _xeon_memory_layout(properties, labels[:-1], sockets) is None
        assert _xeon_memory_layout(properties.replace("P0_", "P1_", 1), labels, sockets) is None


def test_blackwell_cluster_retains_mx_only_requests() -> None:
    cfg = load_benchmark_config(suite="standard", dot_overrides=["workload.dtypes=[mxfp8,mxfp4]"])
    l0_8gpu, resolved, _ = probe_and_resolve(cfg, load_model_spec(cfg.model_id), mock_gpus=8)
    assert resolved.workload.dtypes == ("mxfp8", "mxfp4")
    assert l0_8gpu.backend == "cuda"
    assert len(l0_8gpu.gpus) == 8
    assert l0_8gpu.gpus[0].arch_code == "sm_103"
    assert l0_8gpu.gpus[0].derived_mem_bw_spec_gbps == 8000.0
    assert l0_8gpu.gpus[0].derived_dense_tflops_spec["bf16"] == 2250.0
    assert l0_8gpu.gpus[0].derived_dense_tflops_spec["nvfp4"] == 13500.0
    assert not any("Single GPU detected" in n for n in l0_8gpu.autoscale_notes)


@pytest.mark.parametrize("hopper_index", [0, 1])
@pytest.mark.parametrize(("free_mib", "buffer_mib"), [(1000, 100), (0, 16)])
def test_resolution_uses_common_dtypes_and_least_free_vram(
    hopper_index: int, free_mib: int, buffer_mib: int
) -> None:
    cfg = load_benchmark_config(
        suite="standard",
        dot_overrides=[
            "workload.dtypes=[mxfp8,fp8_e4m3,nvfp4,bf16,mxfp4]",
            "workload.vram_budget_fraction=0.5",
            "workload.stats.min_cold_cache_buffer_mb=512",
        ],
    )
    backend, gpus, driver = discover_gpus(mock_gpus=2)
    gpus[hopper_index] = gpus[hopper_index].model_copy(
        update={"name": "NVIDIA H100", "arch_code": "sm_90", "vram_free_bytes": free_mib * 1024**2}
    )
    with patch("bench.probe.auto_discover.discover_gpus", return_value=(backend, gpus, driver)):
        _, resolved, _ = probe_and_resolve(cfg, load_model_spec(cfg.model_id))
    assert resolved.workload.dtypes == ("fp8_e4m3", "bf16")
    assert resolved.workload.stats.min_cold_cache_buffer_mb == buffer_mib


@pytest.mark.parametrize(("available", "count"), [(True, 1), (False, 0), (False, 1), (True, 0)])
def test_cuda_visibility_follows_runtime_not_nvml(available: bool, count: int) -> None:
    uuid = "12345678-1234-5678-90ab-123456789abc"
    props = SimpleNamespace(
        name="NVIDIA H100",
        uuid=uuid,
        major=9,
        minor=0,
        multi_processor_count=132,
        total_memory=80 * 1024**3,
    )
    nvml = MagicMock(NVMLError=RuntimeError)
    nvml.nvmlDeviceGetCount.return_value = 2
    nvml.nvmlDeviceGetHandleByIndex.side_effect = ["hidden", "visible"]
    nvml.nvmlDeviceGetHandleByUUID.return_value = "visible"
    nvml.nvmlDeviceGetUUID.return_value = f"GPU-{uuid}"
    nvml.nvmlDeviceGetPowerManagementLimit.side_effect = {"hidden": 300000, "visible": 700000}.get
    nvml.nvmlDeviceGetPowerUsage.side_effect = {"hidden": 100000, "visible": 325500}.get
    nvml.nvmlDeviceGetClockInfo.return_value = 1950
    nvml.nvmlDeviceGetTotalEnergyConsumption.return_value = 91000
    nvml.nvmlDeviceGetTemperature.side_effect = RuntimeError("unsupported")
    with (
        patch.dict("sys.modules", pynvml=nvml),
        patch.object(torch.version, "hip", None, create=True),
        patch.object(torch.cuda, "is_available", return_value=available),
        patch.object(torch.cuda, "device_count", return_value=count),
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(torch.cuda, "mem_get_info", return_value=(0, props.total_memory)),
    ):
        backend, gpus, _ = discover_gpus()
        if not available or not count:
            assert backend == "cpu" and not gpus
            return
        assert backend == "cuda"
        (gpu,) = gpus
        assert (gpu.index, gpu.vram_free_bytes, gpu.power_limit_watts) == (0, 0, 700.0)
        sensor = DeviceSensor(gpu.index)
        sample = sensor.sample(0.1, "L1_micro", 25)
        assert sample.device_index == gpu.index and sample.temp_c is None
        assert sample.power_watts == sensor.read_power_watts() == 325.5
        assert sample.sm_clock_mhz == sensor.read_sm_clock_mhz() == 1950
        assert sensor.read_energy_mj() == 91000
        nvml.nvmlDeviceGetHandleByIndex.assert_not_called()


@pytest.mark.parametrize("readable", [(0, 1), (1,), ()])
def test_rocm_discovery_and_telemetry_follow_visible_hip_order(readable: tuple[int, ...]) -> None:
    props = SimpleNamespace(
        name="AMD Instinct MI250", gcnArchName="gfx90a:xnack-", multi_processor_count=104
    )
    smi = MagicMock(AmdSmiException=RuntimeError)
    smi.amdsmi_get_processor_handles.return_value = ["a", "hidden", "b"]
    smi.amdsmi_get_gpu_device_uuid.side_effect = lambda h: f"uuid-{h}"
    power = {"a": 250, "hidden": 450, "b": 350}
    smi.amdsmi_get_power_info.side_effect = lambda h: {
        "average_socket_power": "N/A",
        "current_socket_power": power[h],
    }
    smi.amdsmi_get_clock_info.return_value = {"clk": 2300}
    smi.amdsmi_get_temp_metric.return_value = 60
    sampler = TelemetrySampler(backend="rocm")
    with (
        patch.dict("sys.modules", amdsmi=smi),
        patch.object(torch.version, "hip", "6.4", create=True),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(torch.cuda, "mem_get_info", return_value=(0, 64 * 1024**3)),
        patch.object(torch.cuda, "_get_amdsmi_handler", create=True) as resolve,
    ):
        resolve.side_effect = lambda i: ("b", "a")[i]
        backend, gpus, _ = discover_gpus()
        # Losing sensor access after discovery must not renumber the remaining GPUs.
        resolve.side_effect = [
            h if i in readable else RuntimeError("unavailable") for i, h in enumerate(("b", "a"))
        ]
        sensors = DeviceSensor.visible()
        sampler._record_tick(0.1, 25, sensors)
    assert (backend, gpus[0].arch_code, gpus[0].vram_free_bytes) == ("rocm", "gfx90a", 0)
    assert [(g.index, g.uuid) for g in gpus] == [(0, "uuid-b"), (1, "uuid-a")]
    if not readable:
        (host,) = sampler.samples
        assert host.device_index == -1 and host.cpu_util_pct == 25
        return
    assert [(s.device_index, s.power_watts) for s in sampler.samples] == [
        (i, (350, 250)[i]) for i in readable
    ]
    for sensor, sample in zip(sensors, sampler.samples, strict=True):
        assert sample.sm_clock_mhz == sensor.read_sm_clock_mhz() == 2300
        assert sample.power_watts == sensor.read_power_watts()
        assert (sample.temp_c, sample.mem_temp_c) == sensor.read_temperatures() == (60, 60)
        assert sensor.read_energy_mj() is None
    smi.amdsmi_get_clk_freq.assert_not_called()

    # Missing and unsupported counters never become clock or efficiency measurements.
    smi.amdsmi_get_power_info.side_effect = None
    for value in (0, "N/A", 0xFFFFFFFF, None):
        smi.amdsmi_get_power_info.return_value = {"average_socket_power": value}
        smi.amdsmi_get_clock_info.return_value = {"clk": value}
        sample = sensors[0].sample(0.2, "L1_micro", 25)
        assert sample.sm_clock_mhz is sample.mem_clock_mhz is sample.power_watts is None
        assert sample.temp_c == 60


def test_cpu_only_resolution_disables_gpu_stages() -> None:
    cfg = load_benchmark_config(suite="standard", dot_overrides=["stages.l1_micro.run_gpu=false"])
    l0_cpu, resolved, _ = probe_and_resolve(cfg, load_model_spec(cfg.model_id), mock_gpus=0)
    micro = resolved.stages.l1_micro
    assert not (
        micro.run_gpu or micro.run_interconnect or micro.run_collectives or micro.stability.enabled
    )
    assert l0_cpu.backend == "cpu"
    assert l0_cpu.gpus == []
    assert any("No GPU detected" in n for n in l0_cpu.autoscale_notes)


def test_amd_gpu_and_cpu_isa_derivation() -> None:
    assert get_supported_dtypes_for_gpu("gfx90a", "amd") == {"fp64", "fp32", "bf16", "fp16"}
    mi_bw, mi_tf = derive_gpu_theoretical_specs(
        vendor="amd",
        name="AMD Instinct MI355X",
        arch_code="gfx950",
        sm_or_cu_count=256,
        max_sm_clock_mhz=2400,
        mem_bus_width_bits=8192,
        max_mem_clock_mhz=None,
    )
    assert mi_bw == 8000.0
    assert mi_tf["fp64"] == 78.6
    assert mi_tf["bf16"] == 2516.6
    assert mi_tf["mxfp4"] == 10066.3

    epyc_bw, epyc_tf = derive_cpu_theoretical_specs(
        vendor="AuthenticAMD",
        brand="AMD EPYC 9575F 64-Core Processor",
        arch="x86_64",
        sockets=2,
        physical_cores=64,
        max_boost_clock_mhz=4500.0,
        base_clock_mhz=3300.0,
        isa_flags=["avx2", "fma", "avx512f", "avx512_bf16", "avx512_vp2intersect"],
    )
    assert epyc_bw == 1228.8
    assert epyc_tf["fp64"] == 9.22
    assert epyc_tf["fp32"] == 18.43
    assert epyc_tf["bf16"] == 36.86


def test_external_runner_output_parsers() -> None:
    tools = discover_external_tools()
    assert "fio" in tools and "all_reduce_perf" in tools

    sample_fio = "fio: note: some warning line before json\n" + json.dumps(
        {
            "jobs": [
                {
                    "jobname": "seq_read_cold",
                    "read": {
                        "bw_bytes": 6_450_000_000,
                        "iops": 1538.2,
                        "clat_ns": {"percentile": {"50.000000": 612_000, "99.000000": 1_420_000}},
                    },
                    "write": {"bw_bytes": 0, "iops": 0},
                }
            ]
        }
    )
    fio_parsed = parse_fio_json(sample_fio)
    assert fio_parsed["seq_read_cold"]["read_bw_gbps"] == 6.45
    assert fio_parsed["seq_read_cold"]["read_p50_us"] == 612.0
    assert fio_parsed["seq_read_cold"]["read_p99_us"] == 1420.0

    sample_nccl = """
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
    26214400      13107200     bf16     sum      -1    71.20  368.18  644.31      0    71.10  368.70  645.22      0
  3441150000    1720575000     bf16     sum      -1  7610.00  452.19  791.33      0  7605.00  452.48  791.85      0
"""
    nccl_rows = parse_nccl_tests_stdout(sample_nccl, collective="AllReduce", ranks=8)
    assert len(nccl_rows) == 2
    assert nccl_rows[0].size_bytes == 26_214_400
    assert nccl_rows[0].busbw_gbps == 645.22
    assert nccl_rows[0].tool_time_us == 71.1 and nccl_rows[0].latency_p50_us is None
    assert nccl_rows[0].label is not None and "DDP" in nccl_rows[0].label
    assert nccl_rows[1].label is not None and "Qwen3-1.7B" in nccl_rows[1].label

    for invalid in (
        "71.2 368 644 1",
        "71.2 nan 644 0",
        "71.2 368 0 0",
        "71.2 368 644 N/A",
        "71.2 368 644 1 71.1 368 645 N/A",
        "71.2 368 644 0 71.1 368 645 1",
    ):
        assert not parse_nccl_tests_stdout(
            f"4096 2048 bf16 sum -1 {invalid}", collective="AllReduce", ranks=2
        )

    sample_ib_bw = """
---------------------------------------------------------------------------------------
 #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]
 4194304    200            764.20             758.40               0.022602
---------------------------------------------------------------------------------------
"""
    assert parse_perftest_stdout(sample_ib_bw)["bw_gbps"] == 94.8

    sample_ib_lat = """
 #bytes #iterations    t_min[usec]    t_max[usec]  t_typical[usec]    t_avg[usec]    t_stdev[usec]   99% percentile[usec]
 2       500            1.72           8.40         1.85               1.91           0.22            2.44
"""
    lat_parsed = parse_perftest_stdout(sample_ib_lat)
    assert lat_parsed["lat_p50_us"] == 1.85
    assert lat_parsed["lat_p99_us"] == 2.44


def test_auto_mounts_skip_unreadable_directories_and_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = tmp_path / "blocked"
    regular = tmp_path / "file"
    regular.touch()
    parts = [
        SimpleNamespace(mountpoint=str(p), fstype="ext4", device="test") for p in (blocked, regular)
    ]
    original = Path.stat
    visited = []

    def stat_path(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if path == blocked:
            visited.append(path)
            raise PermissionError(path)
        return original(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat_path)
    monkeypatch.setattr("psutil.disk_partitions", lambda all: parts)
    mounts = discover_mounts()
    assert visited == [blocked]
    assert not {str(blocked), str(regular)}.intersection(m.mountpoint for m in mounts)


def test_filesystem_budget_and_cleanup_per_mount(tmp_path: Path) -> None:
    mib = 1024**2
    free = {str(tmp_path / str(size)): size * mib for size in (8, 40, 48, 56, 64, 512)}
    for path in free:
        Path(path).mkdir()
    mounts = discover_mounts(list(free))
    cfg = FilesystemBenchConfig(
        seq_file_size_mb=16, rand_file_size_mb=16, metadata_file_count=1000, prefer_fio=False
    )

    def space(path: str) -> SimpleNamespace:
        unit = 65536 if free[path] == 40 * mib else 4096
        return SimpleNamespace(f_frsize=unit, f_bavail=free[path] // unit)

    fsync = os.fsync
    failures = iter((errno.ENOSPC, errno.EDQUOT))

    def sync(fd: int) -> None:
        if code := next(failures, None):
            raise OSError(code, os.strerror(code))
        fsync(fd)

    with (
        ScratchManager() as scratch,
        patch("os.statvfs", space),
        patch("os.fsync", sync),
    ):
        results, anomalies = run_filesystem_benchmarks(cfg, mounts, scratch)
        assert scratch.verify_clean() == (True, 0)
    assert all(not list(d.iterdir()) for d in tmp_path.iterdir())
    assert [a.target for a in anomalies if a.code == "STORAGE_INSUFFICIENT_SPACE"] == [
        f"fs:{mount.mountpoint}" for mount in mounts[:4]
    ]
    small, res = results
    assert 0 < small.scratch_bytes_tested <= free[small.mountpoint] * cfg.max_free_disk_fraction
    assert res.scratch_bytes_tested == 32 * mib
    assert res.engine in ("native_odirect", "native_buffered", "native_ramfs")
    assert res.seq_read_4m_warm_gbps > 0.0
    assert res.seq_write_4m_buffered_fsync_gbps > 0.0
    assert res.meta_create_files_per_s > 0.0
    assert res.meta_stat_files_per_s > 0.0
    assert res.meta_read_files_per_s > 0.0
    assert res.meta_unlink_files_per_s > 0.0
    if not res.is_ram_backed:
        assert res.seq_read_4m_cold_gbps is not None and res.seq_read_4m_cold_gbps > 0.0
        assert res.warm_over_cold_read_ratio is not None and res.warm_over_cold_read_ratio > 0.0
        assert res.rand_read_4k_cold_iops is not None and res.rand_read_4k_cold_iops > 0.0
        assert res.rand_read_4k_cold_p50_us is not None and res.rand_read_4k_cold_p50_us > 0.0
        assert (
            res.rand_read_4k_cold_p99_us is not None
            and res.rand_read_4k_cold_p99_us >= res.rand_read_4k_cold_p50_us
        )


def test_storage_anomaly_rules() -> None:
    fake = FilesystemMountResult(
        mountpoint="/mnt/slow-nfs",
        fstype="nfs4",
        engine="native_odirect",
        is_ram_backed=False,
        scratch_bytes_tested=33554432,
        seq_read_4m_cold_gbps=0.30,
        seq_read_4m_warm_gbps=9.60,
        warm_over_cold_read_ratio=32.0,
        seq_write_4m_buffered_no_fsync_gbps=4.0,
        seq_write_4m_buffered_fsync_gbps=0.25,
        seq_write_4m_odirect_gbps=0.28,
        writeback_cliff_detected=True,
        meta_create_files_per_s=420.0,
        meta_stat_files_per_s=1500.0,
        meta_read_files_per_s=800.0,
        meta_unlink_files_per_s=600.0,
    )
    codes = {a.code for a in _evaluate_storage_anomalies(fake)}
    assert "STORAGE_CACHE_ILLUSION" in codes
    assert "STORAGE_METADATA_SLOW" in codes

    ram_mount = MountSpec(
        mountpoint="/dev/shm",
        device="tmpfs",
        fstype="tmpfs",
        total_bytes=8 * 1024**3,
        free_bytes=7 * 1024**3,
        is_ram_backed=True,
        writable=True,
    )
    assert ram_mount.is_ram_backed is True
