"""Collective communication (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`) and RDMA microbenchmarks."""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bench.config.schemas import BenchmarkConfig
from bench.core.models import CollectivePointRow, CollectivesResult, L0ProbeResult
from bench.runners import label_for_collective_size, run_nccl_rccl_test, run_perftest_loopback

COLLECTIVE_NAMES: tuple[str, ...] = ("AllReduce", "ReduceScatter", "AllGather", "AllToAll")


def compute_collective_busbw_gbps(collective: str, algbw_gbps: float, ranks: int) -> float:
    """Normalize algorithmic bandwidth (`S / t`) to physical bus bandwidth (`nccl-tests` standard)."""
    if ranks <= 1:
        return 0.0
    norm = collective.lower().replace("_", "")
    factor = (2.0 * (ranks - 1) / ranks) if norm == "allreduce" else ((ranks - 1) / ranks)
    return algbw_gbps * factor


def _find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _local_worker(
    rank: int,
    world_size: int,
    backend: str,
    port: int,
    measure: Callable[[torch.device], Any],
    result_queue: Any,
    extra_env: dict[str, str] | None,
) -> None:
    if extra_env:
        os.environ.update(extra_env)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        result = measure(device)
    finally:
        dist.destroy_process_group()
    if rank == 0:
        result_queue.put(result)


def run_local_ranks[T](
    measure: Callable[[torch.device], T],
    *,
    world_size: int,
    backend: str,
    extra_env: dict[str, str] | None = None,
) -> T:
    """Run one local process per device and return the rank-zero measurement."""
    if world_size < 2:
        raise ValueError("world_size must be >= 2 for collective communication benchmarks")
    queue = mp.get_context("spawn").SimpleQueue()
    processes = mp.spawn(
        _local_worker,
        args=(world_size, backend, _find_free_tcp_port(), measure, queue, extra_env),
        nprocs=world_size,
        join=False,
    )
    # Drain the pipe before joining rank zero, even for a large custom sweep.
    # join also propagates worker failures while we wait for the result.
    while queue.empty() and not processes.join(timeout=0.1):
        pass
    result = queue.get()
    while not processes.join():
        pass
    return result


def _measure_collectives(
    dev: torch.device,
    *,
    sizes_bytes: Sequence[int],
    warmup_iters: int,
    measure_iters: int,
) -> list[CollectivePointRow]:
    world_size = dist.get_world_size()
    use_cuda = dev.type == "cuda"
    dtype = torch.float32
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elem_size = dtype.itemsize
    rows_data: list[CollectivePointRow] = []
    for req_bytes in sizes_bytes:
        # Align element count to world_size so ReduceScatter / AllGather / AllToAll divide cleanly.
        min_chunk = world_size * elem_size
        aligned_bytes = max(min_chunk, ((req_bytes + min_chunk - 1) // min_chunk) * min_chunk)
        n_elems = aligned_bytes // elem_size
        shard_elems = n_elems // world_size

        full_buf = torch.ones(n_elems, dtype=dtype, device=dev)
        shard_buf = torch.ones(shard_elems, dtype=dtype, device=dev)
        output = torch.empty_like(full_buf)
        operations: dict[str, Callable[[], object]] = {
            "AllReduce": partial(dist.all_reduce, full_buf),
            "ReduceScatter": partial(dist.reduce_scatter_tensor, shard_buf, full_buf),
            "AllGather": partial(dist.all_gather_into_tensor, full_buf, shard_buf),
            "AllToAll": partial(dist.all_to_all_single, output, full_buf),
        }

        for coll_name, operation in operations.items():
            dist.barrier()
            for _ in range(warmup_iters):
                operation()
            if use_cuda:
                torch.cuda.synchronize(dev)
            dist.barrier()

            samples_us: list[float] = []
            for _ in range(measure_iters):
                if use_cuda:
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter_ns()
                operation()
                if use_cuda:
                    torch.cuda.synchronize(dev)
                dt_us = (time.perf_counter_ns() - t0) / 1000.0
                samples_us.append(dt_us)

            # Reduce per-iteration max time across ranks so slower straggler rank sets step duration.
            t_tensor = torch.tensor(samples_us, dtype=torch.float64, device=dev)
            dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
            if dist.get_rank() == 0:
                arr_us = t_tensor.cpu().numpy()
                p50_us, p95_us, p99_us = (float(x) for x in np.percentile(arr_us, [50, 95, 99]))
                p50_s = max(1.0e-9, p50_us * 1.0e-6)
                algbw = (float(aligned_bytes) * 1.0e-9) / p50_s
                busbw = compute_collective_busbw_gbps(coll_name, algbw, world_size)
                jitter = (p99_us / p50_us) if p50_us > 0.0 else 1.0
                rows_data.append(
                    CollectivePointRow(
                        collective=coll_name,
                        size_bytes=aligned_bytes,
                        label=label_for_collective_size(aligned_bytes),
                        ranks=world_size,
                        algbw_gbps=round(algbw, 3),
                        busbw_gbps=round(busbw, 3),
                        latency_p50_us=round(p50_us, 2),
                        latency_p95_us=round(p95_us, 2),
                        latency_p99_us=round(p99_us, 2),
                        jitter_p99_over_p50=round(jitter, 3),
                        backend_runner=f"torch.distributed:{dist.get_backend()}",
                    )
                )

        del operations, operation, full_buf, shard_buf, output
    return rows_data


def run_in_process_collectives_test(
    *,
    world_size: int = 4,
    backend: str = "gloo",
    sizes_bytes: Sequence[int] = (4096, 65536, 1048576),
    warmup_iters: int = 3,
    measure_iters: int = 12,
    extra_env: dict[str, str] | None = None,
) -> CollectivesResult:
    """Spawn `world_size` local ranks to benchmark `AllReduce`, `ReduceScatter`, `AllGather`, and `AllToAll`."""
    rows = run_local_ranks(
        partial(
            _measure_collectives,
            sizes_bytes=sizes_bytes,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
        ),
        world_size=world_size,
        backend=backend,
        extra_env=extra_env,
    )
    a2a_jitters = [
        r.jitter_p99_over_p50
        for r in rows
        if r.collective == "AllToAll" and r.jitter_p99_over_p50 is not None
    ]
    incast_jitter = round(max(a2a_jitters), 3) if a2a_jitters else None
    return CollectivesResult(rows=rows, incast_p99_over_p50=incast_jitter)


def run_collectives_microbench(
    cfg: BenchmarkConfig,
    l0: L0ProbeResult,
) -> CollectivesResult | None:
    """Execute L1 multi-GPU collective communication sweep (`4 KiB -> 4 GiB`) across all visible GPUs."""
    if not cfg.stages.l1_micro.run_collectives:
        return None
    n_gpus = min(len(l0.gpus), torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if n_gpus < 2:
        return None

    is_quick = cfg.suite in ("quick", "quick-health") or cfg.workload.stats.min_measure_ms <= 150.0
    min_free_vram = min(
        (torch.cuda.mem_get_info(i)[0] for i in range(n_gpus)),
        default=4 * (1024**3),
    )
    # Cap maximum single collective buffer at 25% of smallest free GPU VRAM to prevent OOM.
    max_safe_bytes = int(min_free_vram * 0.25)
    safe_sizes = [
        int(s) for s in cfg.stages.l1_micro.collective_sizes_bytes if int(s) <= max_safe_bytes
    ]
    if not safe_sizes:
        return None

    # Keep one complete measurement grid from a single implementation.
    rows: list[CollectivePointRow] = []
    for name in COLLECTIVE_NAMES:
        points = run_nccl_rccl_test(
            name,
            sizes_bytes=safe_sizes,
            ngpus=n_gpus,
            backend=l0.backend,
            extra_env=cfg.execution.inject_comm_env,
        )
        if not points:
            result = run_in_process_collectives_test(
                world_size=n_gpus,
                backend="nccl",
                sizes_bytes=safe_sizes,
                extra_env=cfg.execution.inject_comm_env,
                warmup_iters=4 if is_quick else 8,
                measure_iters=12 if is_quick else 25,
            )
            break
        rows.extend(points)
    else:
        result = CollectivesResult(rows=rows)

    host = run_perftest_loopback(backend=l0.backend)
    if host is not None:
        result.rdma_p2p_host_bw_gbps = host["bw_gbps"]
        result.rdma_p2p_lat_us = host["lat_us"]
        gpu = run_perftest_loopback(backend=l0.backend, use_gpu_index=0)
        if gpu is not None:
            result.rdma_p2p_gdr_bw_gbps = gpu["bw_gbps"]
    return result
