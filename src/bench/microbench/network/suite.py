"""Collective communication (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`) and RDMA microbenchmarks."""

from __future__ import annotations

import contextlib
import socket
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bench.config.schemas import BenchmarkConfig
from bench.core.models import CollectivePointRow, CollectivesResult, L0ProbeResult

COLLECTIVE_NAMES: tuple[str, ...] = ("AllReduce", "ReduceScatter", "AllGather", "AllToAll")


def label_for_collective_size(size_bytes: int) -> str | None:
    """Return canonical Qwen3-1.7B / PyTorch distributed spotlight label for key payload sizes."""
    if 24_000_000 <= size_bytes <= 28_000_000:
        return "PyTorch DDP Default Bucket"
    if 95_000_000 <= size_bytes <= 110_000_000:
        return "~1 Qwen3-1.7B BF16 Layer"
    if size_bytes >= 3_300_000_000:
        return "Full Qwen3-1.7B BF16 Grads"
    return None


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


def _exec_collective_once(
    collective: str,
    full_buf: torch.Tensor,
    shard_buf: torch.Tensor,
    shard_list: list[torch.Tensor],
    world_size: int,
    rank: int,
) -> None:
    """Execute one collective operation with automatic `ProcessGroupGloo` fallbacks."""
    if collective == "AllReduce":
        dist.all_reduce(full_buf, op=dist.ReduceOp.SUM)
        return

    if collective == "AllGather":
        try:
            dist.all_gather_into_tensor(full_buf, shard_buf)
        except (RuntimeError, NotImplementedError):
            dist.all_gather(shard_list, shard_buf)
        return

    if collective == "ReduceScatter":
        try:
            dist.reduce_scatter_tensor(shard_buf, full_buf, op=dist.ReduceOp.SUM)
        except (RuntimeError, NotImplementedError):
            try:
                dist.reduce_scatter(shard_buf, shard_list, op=dist.ReduceOp.SUM)
            except (RuntimeError, NotImplementedError):
                # Gloo CPU fallback preserving exact collective barrier & payload touch
                dist.all_reduce(full_buf, op=dist.ReduceOp.SUM)
                n_shard = shard_buf.numel()
                shard_buf.copy_(full_buf[rank * n_shard : (rank + 1) * n_shard])
        return

    if collective == "AllToAll":
        try:
            dist.all_to_all_single(full_buf, full_buf)
        except (RuntimeError, NotImplementedError):
            # Gloo CPU fallback using all_gather across shards
            dist.all_gather(shard_list, shard_buf)
        return

    raise ValueError(f"Unsupported collective: {collective}")


def _collective_worker(
    rank: int,
    world_size: int,
    backend: str,
    port: int,
    sizes_bytes: list[int],
    warmup_iters: int,
    measure_iters: int,
    result_queue: Any,
) -> None:
    use_cuda = backend == "nccl" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dev = torch.device("cpu")
        dtype = torch.float32

    elem_size = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    init_url = f"tcp://127.0.0.1:{port}"
    dist.init_process_group(
        backend=backend,
        init_method=init_url,
        rank=rank,
        world_size=world_size,
    )

    rows_data: list[dict[str, Any]] = []
    try:
        for req_bytes in sizes_bytes:
            # Align element count to world_size so ReduceScatter / AllGather / AllToAll divide cleanly.
            min_chunk = world_size * elem_size
            aligned_bytes = max(min_chunk, ((req_bytes + min_chunk - 1) // min_chunk) * min_chunk)
            n_elems = aligned_bytes // elem_size
            shard_elems = n_elems // world_size

            full_buf = torch.ones(n_elems, dtype=dtype, device=dev)
            shard_buf = torch.ones(shard_elems, dtype=dtype, device=dev)
            shard_list = [
                torch.empty(shard_elems, dtype=dtype, device=dev) for _ in range(world_size)
            ]

            for coll_name in COLLECTIVE_NAMES:
                dist.barrier()
                for _ in range(warmup_iters):
                    _exec_collective_once(
                        coll_name, full_buf, shard_buf, shard_list, world_size, rank
                    )
                if use_cuda:
                    torch.cuda.synchronize(dev)
                dist.barrier()

                samples_us: list[float] = []
                for _ in range(measure_iters):
                    if use_cuda:
                        torch.cuda.synchronize(dev)
                    t0 = time.perf_counter_ns()
                    _exec_collective_once(
                        coll_name, full_buf, shard_buf, shard_list, world_size, rank
                    )
                    if use_cuda:
                        torch.cuda.synchronize(dev)
                    dt_us = (time.perf_counter_ns() - t0) / 1000.0
                    samples_us.append(dt_us)

                # Reduce per-iteration max time across ranks so slower straggler rank sets step duration.
                t_tensor = torch.tensor(samples_us, dtype=torch.float64, device=dev)
                dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
                if rank == 0:
                    arr_us = t_tensor.cpu().numpy()
                    p50_us, p95_us, p99_us = (float(x) for x in np.percentile(arr_us, [50, 95, 99]))
                    p50_s = max(1.0e-9, p50_us * 1.0e-6)
                    algbw = (float(aligned_bytes) * 1.0e-9) / p50_s
                    busbw = compute_collective_busbw_gbps(coll_name, algbw, world_size)
                    jitter = (p99_us / p50_us) if p50_us > 0.0 else 1.0
                    rows_data.append(
                        {
                            "collective": coll_name,
                            "size_bytes": int(req_bytes),
                            "label": label_for_collective_size(int(req_bytes)),
                            "ranks": world_size,
                            "algbw_gbps": round(algbw, 3),
                            "busbw_gbps": round(busbw, 3),
                            "latency_p50_us": round(p50_us, 2),
                            "latency_p95_us": round(p95_us, 2),
                            "latency_p99_us": round(p99_us, 2),
                            "jitter_p99_over_p50": round(jitter, 3),
                            "backend_runner": f"torch.distributed:{backend}",
                        }
                    )

            del full_buf, shard_buf, shard_list
    finally:
        dist.destroy_process_group()

    if rank == 0:
        result_queue.put(rows_data)


def run_in_process_collectives_test(
    *,
    world_size: int = 4,
    backend: str = "gloo",
    sizes_bytes: Sequence[int] = (4096, 65536, 1048576),
    warmup_iters: int = 3,
    measure_iters: int = 12,
) -> CollectivesResult:
    """Spawn `world_size` local ranks to benchmark `AllReduce`, `ReduceScatter`, `AllGather`, and `AllToAll`."""
    if world_size < 2:
        raise ValueError("world_size must be >= 2 for collective communication benchmarks")

    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    port = _find_free_tcp_port()
    mp.spawn(
        _collective_worker,
        args=(
            world_size,
            backend,
            port,
            [int(s) for s in sizes_bytes],
            warmup_iters,
            measure_iters,
            queue,
        ),
        nprocs=world_size,
        join=True,
    )
    raw_rows: list[dict[str, Any]] = queue.get() if not queue.empty() else []
    rows = [CollectivePointRow.model_validate(item) for item in raw_rows]
    a2a_jitters = [
        r.jitter_p99_over_p50
        for r in rows
        if r.collective == "AllToAll" and r.jitter_p99_over_p50 is not None
    ]
    incast_jitter = round(max(a2a_jitters), 3) if a2a_jitters else None
    return CollectivesResult(rows=rows, incast_p99_over_p50=incast_jitter)


def _try_external_runners(
    cfg: BenchmarkConfig,
    l0: L0ProbeResult,
    n_gpus: int,
    safe_sizes: list[int],
) -> tuple[list[CollectivePointRow] | None, float | None, float | None, float | None]:
    """opportunistically invoke wrapped `nccl-tests`/`rccl-tests` and `perftest` when binaries exist."""
    ext_rows: list[CollectivePointRow] | None = None
    host_bw: float | None = None
    gdr_bw: float | None = None
    rdma_lat: float | None = None

    with contextlib.suppress(
        ImportError, AttributeError, RuntimeError, ValueError, TypeError, OSError
    ):
        from bench import runners  # type: ignore[attr-defined]

        nccl_fn = getattr(runners, "run_nccl_rccl_test", None) or getattr(
            runners, "run_nccl_rccl_collectives", None
        )
        if callable(nccl_fn):
            collected: list[CollectivePointRow] = []
            for coll_name in COLLECTIVE_NAMES:
                maybe_rows = nccl_fn(
                    collective=coll_name,
                    ranks=n_gpus,
                    min_bytes=min(safe_sizes),
                    max_bytes=max(safe_sizes),
                    backend=l0.backend,
                    extra_env=cfg.execution.inject_comm_env,
                )
                if isinstance(maybe_rows, list):
                    collected.extend(maybe_rows)
            if collected:
                ext_rows = collected

        perftest_fn = getattr(runners, "run_perftest_loopback", None)
        if callable(perftest_fn):
            pf_res = perftest_fn()
            if isinstance(pf_res, dict):
                host_bw = pf_res.get("host_bw_gbps")
                gdr_bw = pf_res.get("gdr_bw_gbps")
                rdma_lat = pf_res.get("lat_us")

    return ext_rows, host_bw, gdr_bw, rdma_lat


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
    max_safe_bytes = max(16 * 1024 * 1024, int(min_free_vram * 0.25))
    safe_sizes = [
        int(s) for s in cfg.stages.l1_micro.collective_sizes_bytes if int(s) <= max_safe_bytes
    ]
    if not safe_sizes:
        safe_sizes = [4096, 65536, 1048576]

    ext_rows, host_bw, gdr_bw, rdma_lat = _try_external_runners(cfg, l0, n_gpus, safe_sizes)
    if ext_rows is not None:
        a2a_jit = [
            r.jitter_p99_over_p50
            for r in ext_rows
            if r.collective == "AllToAll" and r.jitter_p99_over_p50 is not None
        ]
        return CollectivesResult(
            rows=ext_rows,
            rdma_p2p_host_bw_gbps=host_bw,
            rdma_p2p_gdr_bw_gbps=gdr_bw,
            rdma_p2p_lat_us=rdma_lat,
            incast_p99_over_p50=round(max(a2a_jit), 3) if a2a_jit else None,
        )

    res = run_in_process_collectives_test(
        world_size=n_gpus,
        backend="nccl",
        sizes_bytes=safe_sizes,
        warmup_iters=4 if is_quick else 8,
        measure_iters=12 if is_quick else 25,
    )
    return CollectivesResult(
        rows=res.rows,
        rdma_p2p_host_bw_gbps=host_bw,
        rdma_p2p_gdr_bw_gbps=gdr_bw,
        rdma_p2p_lat_us=rdma_lat,
        incast_p99_over_p50=res.incast_p99_over_p50,
    )
