"""Intra-node interconnect microbenchmarks: pinned PCIe H2D/D2H/duplex, NUMA-GPU affinity, and N x N P2P mesh."""

from __future__ import annotations

import contextlib
import glob
import os
import threading
from pathlib import Path

import numpy as np
import torch

from bench.config.schemas import BenchmarkConfig
from bench.core.models import InterconnectP2PResult, L0ProbeResult


def _parse_cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for chunk in text.strip().split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(chunk))
    return cpus


def _discover_numa_cpus() -> list[list[int]]:
    nodes: list[list[int]] = []
    for p in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")):
        try:
            cpus = _parse_cpulist(Path(p).read_text(encoding="utf-8"))
            if cpus:
                nodes.append(cpus)
        except OSError:
            continue
    if not nodes:
        nodes.append([0])
    return nodes


def _measure_h2d_d2h_duplex(
    device: torch.device,
    buf_bytes: int,
    iters: int,
) -> tuple[float, float, float]:
    """Measure pinned Host->Device, Device->Host, and simultaneous full-duplex H2D+D2H bandwidth in GB/s."""
    n_elems = max(1024, buf_bytes // 4)
    actual_gb = float(n_elems * 4) * 1.0e-9

    with torch.cuda.device(device):
        host_src = torch.ones(n_elems, dtype=torch.float32, pin_memory=True)
        host_dst = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
        gpu_a = torch.empty(n_elems, dtype=torch.float32, device=device)
        gpu_b = torch.ones(n_elems, dtype=torch.float32, device=device)

        s_h2d = torch.cuda.Stream(device=device)
        s_d2h = torch.cuda.Stream(device=device)

        # Warmup all DMA engines
        with torch.cuda.stream(s_h2d):
            for _ in range(3):
                gpu_a.copy_(host_src, non_blocking=True)
        with torch.cuda.stream(s_d2h):
            for _ in range(3):
                host_dst.copy_(gpu_b, non_blocking=True)
        torch.cuda.synchronize(device)

        # 1. Unidirectional H2D
        h2d_samples: list[float] = []
        for _ in range(iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s_h2d):
                ev0.record(s_h2d)
                gpu_a.copy_(host_src, non_blocking=True)
                ev1.record(s_h2d)
            s_h2d.synchronize()
            ms = float(ev0.elapsed_time(ev1))
            if ms > 0.0:
                h2d_samples.append(actual_gb / (ms * 1.0e-3))

        # 2. Unidirectional D2H
        d2h_samples: list[float] = []
        for _ in range(iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s_d2h):
                ev0.record(s_d2h)
                host_dst.copy_(gpu_b, non_blocking=True)
                ev1.record(s_d2h)
            s_d2h.synchronize()
            ms = float(ev0.elapsed_time(ev1))
            if ms > 0.0:
                d2h_samples.append(actual_gb / (ms * 1.0e-3))

        # 3. Simultaneous bidirectional H2D + D2H across dual DMA copy engines
        bidir_samples: list[float] = []
        for _ in range(iters):
            torch.cuda.synchronize(device)
            ev_h0 = torch.cuda.Event(enable_timing=True)
            ev_h1 = torch.cuda.Event(enable_timing=True)
            ev_d1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s_h2d):
                ev_h0.record(s_h2d)
                gpu_a.copy_(host_src, non_blocking=True)
                ev_h1.record(s_h2d)
            with torch.cuda.stream(s_d2h):
                host_dst.copy_(gpu_b, non_blocking=True)
                ev_d1.record(s_d2h)
            torch.cuda.synchronize(device)
            ms = max(float(ev_h0.elapsed_time(ev_h1)), float(ev_h0.elapsed_time(ev_d1)))
            if ms > 0.0:
                bidir_samples.append((2.0 * actual_gb) / (ms * 1.0e-3))

    h2d = float(np.median(h2d_samples)) if h2d_samples else 0.0
    d2h = float(np.median(d2h_samples)) if d2h_samples else 0.0
    bidir = float(np.median(bidir_samples)) if bidir_samples else 0.0
    return round(h2d, 2), round(d2h, 2), round(bidir, 2)


def _measure_numa_gpu_affinity(
    numa_cpus: list[list[int]],
    n_gpus: int,
    buf_bytes: int,
) -> list[list[float]]:
    """Measure pinned H2D bandwidth (`GB/s`) for every `(NUMA_node, GPU_j)` pair."""
    n_elems = max(1024, buf_bytes // 4)
    actual_gb = float(n_elems * 4) * 1.0e-9
    matrix: list[list[float]] = []

    for cpu_list in numa_cpus:
        row = [0.0] * n_gpus

        def _worker(cpus: list[int] = cpu_list, target_row: list[float] = row) -> None:
            if hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, {cpus[0]})
                except OSError:
                    pass
            pinned = torch.ones(n_elems, dtype=torch.float32, pin_memory=True)
            for g in range(n_gpus):
                dev = torch.device(f"cuda:{g}")
                with torch.cuda.device(dev):
                    dst = torch.empty(n_elems, dtype=torch.float32, device=dev)
                    s = torch.cuda.Stream(device=dev)
                    with torch.cuda.stream(s):
                        dst.copy_(pinned, non_blocking=True)
                    s.synchronize()
                    samples: list[float] = []
                    for _ in range(5):
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        with torch.cuda.stream(s):
                            ev0.record(s)
                            dst.copy_(pinned, non_blocking=True)
                            ev1.record(s)
                        s.synchronize()
                        ms = float(ev0.elapsed_time(ev1))
                        if ms > 0.0:
                            samples.append(actual_gb / (ms * 1.0e-3))
                    target_row[g] = round(float(np.median(samples)), 2) if samples else 0.0

        th = threading.Thread(target=_worker)
        th.start()
        th.join()
        matrix.append(row)
    return matrix


def _measure_p2p_mesh(
    n_gpus: int,
    buf_bytes: int,
    iters: int,
    hinted_fabric: str | None,
) -> tuple[
    str,
    list[list[float]],
    list[list[float]],
    list[list[float]],
    float | None,
    float | None,
    float | None,
]:
    """Measure full N x N GPU-to-GPU P2P unidirectional BW, bidirectional BW, and 4-byte latency."""
    n_elems = max(1024, buf_bytes // 4)
    actual_gb = float(n_elems * 4) * 1.0e-9

    unidir = [[0.0 for _ in range(n_gpus)] for _ in range(n_gpus)]
    bidir = [[0.0 for _ in range(n_gpus)] for _ in range(n_gpus)]
    lat_us = [[0.0 for _ in range(n_gpus)] for _ in range(n_gpus)]

    any_direct_peer = False
    bufs_src = [torch.ones(n_elems, dtype=torch.float32, device=f"cuda:{i}") for i in range(n_gpus)]
    bufs_dst = [
        torch.empty(n_elems, dtype=torch.float32, device=f"cuda:{i}") for i in range(n_gpus)
    ]
    tiny_src = [torch.ones(1, dtype=torch.float32, device=f"cuda:{i}") for i in range(n_gpus)]
    tiny_dst = [torch.empty(1, dtype=torch.float32, device=f"cuda:{i}") for i in range(n_gpus)]
    streams = [torch.cuda.Stream(device=f"cuda:{i}") for i in range(n_gpus)]

    for i in range(n_gpus):
        for j in range(n_gpus):
            if i == j:
                continue
            with contextlib.suppress(RuntimeError, ValueError):
                if torch.cuda.can_device_access_peer(i, j):
                    any_direct_peer = True

            # Unidirectional i -> j
            with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                for _ in range(2):
                    bufs_dst[j].copy_(bufs_src[i], non_blocking=True)
            streams[i].synchronize()

            u_samples: list[float] = []
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                    ev0.record(streams[i])
                    bufs_dst[j].copy_(bufs_src[i], non_blocking=True)
                    ev1.record(streams[i])
                streams[i].synchronize()
                ms = float(ev0.elapsed_time(ev1))
                if ms > 0.0:
                    u_samples.append(actual_gb / (ms * 1.0e-3))
            unidir[i][j] = round(float(np.median(u_samples)), 2) if u_samples else 0.0

            # 4-byte P2P latency (us)
            with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                for _ in range(10):
                    tiny_dst[j].copy_(tiny_src[i], non_blocking=True)
                streams[i].synchronize()
                ev_l0 = torch.cuda.Event(enable_timing=True)
                ev_l1 = torch.cuda.Event(enable_timing=True)
                n_lat = 50
                ev_l0.record(streams[i])
                for _ in range(n_lat):
                    tiny_dst[j].copy_(tiny_src[i], non_blocking=True)
                ev_l1.record(streams[i])
                streams[i].synchronize()
                lat_us[i][j] = round((float(ev_l0.elapsed_time(ev_l1)) * 1000.0) / n_lat, 2)

    # Simultaneous bidirectional i <-> j for i < j
    for i in range(n_gpus):
        for j in range(i + 1, n_gpus):
            b_samples: list[float] = []
            for _ in range(iters):
                torch.cuda.synchronize(i)
                torch.cuda.synchronize(j)
                ev_i0 = torch.cuda.Event(enable_timing=True)
                ev_i1 = torch.cuda.Event(enable_timing=True)
                ev_j0 = torch.cuda.Event(enable_timing=True)
                ev_j1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                    ev_i0.record(streams[i])
                    bufs_dst[j].copy_(bufs_src[i], non_blocking=True)
                    ev_i1.record(streams[i])
                with torch.cuda.device(j), torch.cuda.stream(streams[j]):
                    ev_j0.record(streams[j])
                    bufs_dst[i].copy_(bufs_src[j], non_blocking=True)
                    ev_j1.record(streams[j])
                streams[i].synchronize()
                streams[j].synchronize()
                ms = max(float(ev_i0.elapsed_time(ev_i1)), float(ev_j0.elapsed_time(ev_j1)))
                if ms > 0.0:
                    b_samples.append((2.0 * actual_gb) / (ms * 1.0e-3))
            bw = round(float(np.median(b_samples)), 2) if b_samples else 0.0
            bidir[i][j] = bw
            bidir[j][i] = bw

    off_u = [
        unidir[i][j] for i in range(n_gpus) for j in range(n_gpus) if i != j and unidir[i][j] > 0
    ]
    off_b = [
        bidir[i][j] for i in range(n_gpus) for j in range(n_gpus) if i != j and bidir[i][j] > 0
    ]
    med_u = round(float(np.median(off_u)), 2) if off_u else None
    med_b = round(float(np.median(off_b)), 2) if off_b else None
    sym = round(min(off_u) / max(off_u), 3) if (off_u and max(off_u) > 0) else None

    if hinted_fabric and hinted_fabric not in ("unknown", "none", "single_gpu"):
        fabric = hinted_fabric
    elif med_u is not None and med_u > 130.0 and torch.version.hip is None:
        fabric = "nvlink"
    elif med_u is not None and med_u > 70.0 and torch.version.hip is not None:
        fabric = "xgmi"
    elif any_direct_peer:
        fabric = "pcie_p2p"
    else:
        fabric = "host_staged"

    return fabric, unidir, bidir, lat_us, med_u, med_b, sym


def run_interconnect_microbench(
    cfg: BenchmarkConfig,
    l0: L0ProbeResult,
) -> InterconnectP2PResult | None:
    """Execute PCIe H2D/D2H/duplex, NUMA-GPU affinity, and multi-GPU P2P mesh microbenchmarks."""
    if not l0.gpus or not torch.cuda.is_available():
        return None

    n_gpus = min(len(l0.gpus), torch.cuda.device_count())
    if n_gpus <= 0:
        return None

    is_quick = cfg.suite in ("quick", "quick-health") or cfg.workload.stats.min_measure_ms <= 150.0
    dev0 = torch.device("cuda:0")
    free_vram, _ = torch.cuda.mem_get_info(dev0)
    free_ram = max(256 * 1024 * 1024, l0.cpu.free_ram_bytes)

    target_bytes = 64 * 1024 * 1024 if is_quick else 256 * 1024 * 1024
    buf_bytes = min(target_bytes, int(free_vram * 0.08), int(free_ram * 0.08))
    buf_bytes = max(8 * 1024 * 1024, buf_bytes)
    iters = 8 if is_quick else 16

    h2d_gbps, d2h_gbps, bidir_gbps = _measure_h2d_d2h_duplex(dev0, buf_bytes, iters)
    numa_cpus = _discover_numa_cpus()
    affinity_matrix = _measure_numa_gpu_affinity(
        numa_cpus, n_gpus, min(buf_bytes, 64 * 1024 * 1024)
    )

    gdr_ok = l0.fingerprint.gdr_module_loaded
    gds_ok = l0.fingerprint.gds_module_loaded

    if n_gpus < 2:
        return InterconnectP2PResult(
            host_to_device_pinned_gbps=h2d_gbps,
            device_to_host_pinned_gbps=d2h_gbps,
            bidir_h2d_d2h_gbps=bidir_gbps,
            numa_gpu_affinity_gbps=affinity_matrix,
            fabric_type="single_gpu",
            gdr_verified=gdr_ok,
            gds_verified=gds_ok,
        )

    fabric, u_mat, b_mat, l_mat, med_u, med_b, sym = _measure_p2p_mesh(
        n_gpus=n_gpus,
        buf_bytes=buf_bytes,
        iters=iters,
        hinted_fabric=l0.fingerprint.p2p_fabric_type,
    )
    return InterconnectP2PResult(
        host_to_device_pinned_gbps=h2d_gbps,
        device_to_host_pinned_gbps=d2h_gbps,
        bidir_h2d_d2h_gbps=bidir_gbps,
        numa_gpu_affinity_gbps=affinity_matrix,
        fabric_type=fabric,
        p2p_unidir_matrix_gbps=u_mat,
        p2p_bidir_matrix_gbps=b_mat,
        p2p_latency_matrix_us=l_mat,
        p2p_unidir_median_gbps=med_u,
        p2p_bidir_median_gbps=med_b,
        p2p_symmetry_ratio=sym,
        gdr_verified=gdr_ok,
        gds_verified=gds_ok,
    )
