"""CPU empirical ceiling microbenchmarks: core boost/sustained GHz, NUMA STREAM, cache latency ladder, SIMD FLOPS, dispatch, and BPE tokenization."""

from __future__ import annotations

import glob
import os
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median

import numpy as np
import torch

from bench.config.schemas import BenchmarkConfig
from bench.core.models import CpuMicroResult, L0ProbeResult
from bench.kernels.rtc_loader import load_cpu_probe_extension

_CPU_SUITE_ERRS = (ImportError, AttributeError, RuntimeError, ValueError, TypeError, OSError)


def _parse_linux_cpulist(cpulist_str: str) -> list[int]:
    cpus: list[int] = []
    for part in cpulist_str.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _discover_numa_cpulists(fallback_logical: int) -> dict[str, list[int]]:
    nodes: dict[str, list[int]] = {}
    for path_str in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")):
        try:
            node_name = Path(path_str).parent.name.replace("node", "numa_")
            cpus = _parse_linux_cpulist(Path(path_str).read_text(encoding="utf-8"))
            if cpus:
                nodes[node_name] = cpus
        except OSError:
            continue
    if not nodes:
        nodes["numa_0"] = list(range(max(1, fallback_logical)))
    allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    physical: dict[str, list[int]] = {}
    seen: set[str] = set()
    for node, cpus in nodes.items():
        for cpu in cpus:
            if allowed is not None and cpu not in allowed:
                continue
            try:
                siblings = (
                    Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                    .read_text()
                    .strip()
                )
            except OSError:
                siblings = str(cpu)
            if siblings not in seen:
                seen.add(siblings)
                physical.setdefault(node, []).append(cpu)
    return physical or {"numa_0": sorted(allowed or {0})}


def _fallback_stream_torch(n_elems: int, iters: int) -> tuple[float, float, float, float]:
    """Pure PyTorch multi-threaded CPU STREAM fallback when `g++` is unavailable."""
    a = torch.ones(n_elems, dtype=torch.float64)
    b = torch.full((n_elems,), 2.0, dtype=torch.float64)
    c = torch.zeros(n_elems, dtype=torch.float64)
    bytes_one = n_elems * 8
    two_gb = (2.0 * bytes_one) * 1.0e-9
    three_gb = (3.0 * bytes_one) * 1.0e-9

    copy_times: list[float] = []
    scale_times: list[float] = []
    add_times: list[float] = []
    triad_times: list[float] = []
    for k in range(max(2, iters + 1)):
        t0 = time.perf_counter()
        c.copy_(a)
        dt_copy = time.perf_counter() - t0

        t0 = time.perf_counter()
        torch.mul(c, 3.0, out=b)
        dt_scale = time.perf_counter() - t0

        t0 = time.perf_counter()
        torch.add(a, b, out=c)
        dt_add = time.perf_counter() - t0

        t0 = time.perf_counter()
        torch.add(b, c, alpha=3.0, out=a)
        dt_triad = time.perf_counter() - t0

        if k > 0:
            copy_times.append(dt_copy)
            scale_times.append(dt_scale)
            add_times.append(dt_add)
            triad_times.append(dt_triad)

    return (
        two_gb / median(copy_times),
        two_gb / median(scale_times),
        three_gb / median(add_times),
        three_gb / median(triad_times),
    )


def _fallback_pointer_chase_numpy(working_set_bytes: int, steps: int = 32768) -> float:
    """Pure Python/NumPy pointer-chase fallback (subtracts scalar Python loop overhead)."""
    stride = 16  # 16 uint32 = 64-byte cache line
    n_lines = max(64, working_set_bytes // 64)
    rng = np.random.default_rng(20260101 ^ n_lines)
    order = rng.permutation(n_lines).astype(np.int64)
    nxt = np.empty(n_lines, dtype=np.int64)
    nxt[order[:-1]] = order[1:]
    nxt[order[-1]] = order[0]
    buf = np.zeros(n_lines * stride, dtype=np.int64)
    buf[np.arange(n_lines, dtype=np.int64) * stride] = nxt * stride
    lst = buf.tolist()

    idx = 0
    for _ in range(min(n_lines, 16384)):
        idx = lst[idx]
    t0 = time.perf_counter_ns()
    for _ in range(steps):
        idx = lst[idx]
    dt_ns = time.perf_counter_ns() - t0
    if idx < 0:
        return 0.0
    return dt_ns / float(steps)


def _measure_cpu_matmul_tflops(physical_cores: int, quick: bool) -> dict[str, float]:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, physical_cores))
    results: dict[str, float] = {}
    dim = 1536 if quick else 2560
    iters = 4 if quick else 8
    try:
        for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            try:
                a = torch.randn(dim, dim, dtype=dt)
                b = torch.randn(dim, dim, dtype=dt)
                # Warmup
                _ = torch.mm(a, b)
                best_s = 1e30
                for _ in range(iters):
                    t0 = time.perf_counter()
                    _ = torch.mm(a, b)
                    best_s = min(best_s, time.perf_counter() - t0)
                flops = 2.0 * dim * dim * dim
                if best_s > 0.0:
                    results[name] = round((flops / best_s) * 1.0e-12, 3)
            except _CPU_SUITE_ERRS:
                results.pop(name, None)
    finally:
        torch.set_num_threads(prev_threads)
    return results


def _measure_dispatch_and_graph_launch_us() -> tuple[float | None, float | None]:
    """Measure single-thread PyTorch eager dispatch latency vs CUDAGraph launch overhead in microseconds."""
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        x = torch.ones(1, dtype=torch.float32, device=dev)
        y = torch.ones(1, dtype=torch.float32, device=dev)
        out = torch.empty(1, dtype=torch.float32, device=dev)
        for _ in range(50):
            torch.add(x, y, out=out)
        torch.cuda.synchronize(dev)

        n_launches = 1000
        t0 = time.perf_counter_ns()
        for _ in range(n_launches):
            torch.add(x, y, out=out)
        torch.cuda.synchronize(dev)
        eager_us = ((time.perf_counter_ns() - t0) / 1000.0) / n_launches

        graph_us: float | None = None
        try:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for _ in range(5):
                    torch.add(x, y, out=out)
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                torch.add(x, y, out=out)
            torch.cuda.synchronize(dev)

            t0 = time.perf_counter_ns()
            for _ in range(n_launches):
                g.replay()
            torch.cuda.synchronize(dev)
            graph_us = ((time.perf_counter_ns() - t0) / 1000.0) / n_launches
        except _CPU_SUITE_ERRS:
            graph_us = None

        return round(eager_us, 3), (round(graph_us, 3) if graph_us is not None else None)

    # CPU-only ATen eager dispatch latency fallback
    x_cpu = torch.ones(1, dtype=torch.float32)
    y_cpu = torch.ones(1, dtype=torch.float32)
    out_cpu = torch.empty(1, dtype=torch.float32)
    for _ in range(50):
        torch.add(x_cpu, y_cpu, out=out_cpu)
    n_cpu = 2000
    t0 = time.perf_counter_ns()
    for _ in range(n_cpu):
        torch.add(x_cpu, y_cpu, out=out_cpu)
    eager_cpu_us = ((time.perf_counter_ns() - t0) / 1000.0) / n_cpu
    return round(eager_cpu_us, 3), None


def _measure_bpe_tokenizer_mtok_per_s() -> float | None:
    """Benchmark 100% air-gapped in-memory Rust BPE tokenization throughput (`Mtok/s`)."""
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel

        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        base_chars = list(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _,.:;-/()"
        )
        vocab: dict[str, int] = {"<unk>": 0}
        for ch in base_chars:
            if ch not in vocab:
                vocab[ch] = len(vocab)

        merges: list[tuple[str, str]] = []
        common_pairs = [
            ("t", "h"),
            ("i", "n"),
            ("e", "r"),
            ("a", "n"),
            ("r", "e"),
            ("o", "n"),
            ("a", "t"),
            ("e", "n"),
            ("th", "e"),
            ("in", "g"),
            ("t", "o"),
            ("o", "r"),
            ("e", "s"),
            ("t", "i"),
            ("ti", "on"),
            ("m", "o"),
            ("d", "e"),
            ("l", "a"),
        ]
        # Only add valid pairs whose constituents exist in vocab
        for left, right in common_pairs:
            if left in vocab and right in vocab and (left + right) not in vocab:
                merges.append((left, right))
                vocab[left + right] = len(vocab)

        tokenizer = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

        line = (
            "The transformer attention operator and matrix multiplication benchmark "
            "evaluates sustained roofline efficiency on modern data center silicon. "
        ) * 16
        batch = [line] * 128
        # Warmup
        warm = tokenizer.encode_batch(batch[:16])
        if not warm:
            return None

        best_mtok = 0.0
        for _ in range(3):
            t0 = time.perf_counter()
            encoded = tokenizer.encode_batch(batch)
            dt = time.perf_counter() - t0
            total_toks = sum(len(item.ids) for item in encoded)
            if dt > 0.0:
                best_mtok = max(best_mtok, (total_toks / dt) * 1.0e-6)
        return round(best_mtok, 3) if best_mtok > 0.0 else None
    except _CPU_SUITE_ERRS:
        return None


def _measure_dataloader_pinned_h2d_gbps() -> float | None:
    """Measure pinned host-memory ring-buffer H2D ingestion bandwidth (`DataLoader(pin_memory=True)` path)."""
    if not torch.cuda.is_available():
        return None
    try:
        dev = torch.device("cuda:0")
        free_vram, _ = torch.cuda.mem_get_info(dev)
        buf_bytes = min(64 * 1024 * 1024, max(8 * 1024 * 1024, int(free_vram * 0.02)))
        n_int64 = buf_bytes // 8
        ring = [
            torch.randint(0, 32000, (n_int64,), dtype=torch.int64, pin_memory=True)
            for _ in range(4)
        ]
        gpu_dst = [torch.empty(n_int64, dtype=torch.int64, device=dev) for _ in range(4)]
        stream = torch.cuda.Stream(device=dev)

        with torch.cuda.stream(stream):
            for i in range(4):
                gpu_dst[i].copy_(ring[i], non_blocking=True)
        torch.cuda.synchronize(dev)

        n_batches = 12
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            start_ev.record(stream)
            for k in range(n_batches):
                slot = k & 3
                gpu_dst[slot].copy_(ring[slot], non_blocking=True)
            end_ev.record(stream)
        torch.cuda.synchronize(dev)
        ms = float(start_ev.elapsed_time(end_ev))
        if ms <= 0.0:
            return None
        total_gb = (float(n_int64 * 8) * n_batches) * 1.0e-9
        return round(total_gb / (ms * 1.0e-3), 2)
    except _CPU_SUITE_ERRS:
        return None


def _estimate_core_clocks(
    measure: Callable[[int, int], float] | None, cores: int, iterations: int
) -> tuple[float | None, float | None]:
    """Estimate two load regimes; a single OS clock snapshot cannot substitute for either."""
    if measure is None:
        return None, None

    def estimate(threads: int) -> float | None:
        ghz = measure(threads, iterations)
        return round(ghz, 3) if ghz > 0 else None

    return estimate(1), estimate(cores)


def run_cpu_microbench(cfg: BenchmarkConfig, l0: L0ProbeResult) -> CpuMicroResult:
    """Execute the L1 CPU empirical hardware ceiling microbenchmark suite."""
    phys_cores = max(1, l0.cpu.physical_cores)
    logical_cpus = max(phys_cores, l0.cpu.logical_cpus)
    is_quick = cfg.quick_microbench

    cpu_ext = load_cpu_probe_extension()

    # 1. Effective clock estimates under single-thread and multi-thread load.
    single_ghz, all_core_ghz = _estimate_core_clocks(
        cpu_ext.measure_cpu_freq_ghz if cpu_ext is not None else None,
        phys_cores,
        15_000_000 if is_quick else 30_000_000,
    )

    # 2. Aim for 4.5 times aggregate LLC across the three FP64 arrays.
    l3_bytes = l0.cpu.l3_cache_bytes or (32 * 1024 * 1024)
    free_ram = max(256 * 1024 * 1024, l0.cpu.free_ram_bytes)
    desired_arr_bytes = max(64 * 1024 * 1024, int(l3_bytes * 1.5))
    arr_bytes = min(desired_arr_bytes, 2 * 1024**3, int(free_ram * 0.08))
    n_doubles = max(1024 * 1024, (arr_bytes // 8 // 64) * 64)
    stream_iters = 5 if is_quick else 9

    numa_map = _discover_numa_cpulists(logical_cpus)
    per_numa_triad: dict[str, float] = {}

    cores = [cpu for cpus in numa_map.values() for cpu in cpus]
    if cpu_ext is not None:
        rates, stream_threads = cpu_ext.run_stream_benchmark(
            n_doubles, stream_iters, len(cores), cores
        )
        copy_gbps, scale_gbps, add_gbps, triad_gbps = rates
        if len(numa_map) == 1:
            only_key = next(iter(numa_map))
            per_numa_triad[only_key] = round(triad_gbps, 2)
        else:
            per_node_elems = max(1024 * 1024, n_doubles // len(numa_map))
            for node_key, cpu_list in numa_map.items():
                nrates, _ = cpu_ext.run_stream_benchmark(
                    per_node_elems, stream_iters, len(cpu_list), cpu_list
                )
                per_numa_triad[node_key] = round(nrates[3], 2)
    else:
        stream_threads = torch.get_num_threads()
        copy_gbps, scale_gbps, add_gbps, triad_gbps = _fallback_stream_torch(
            n_doubles, stream_iters
        )
        per_numa_triad["numa_0"] = round(triad_gbps, 2)

    # 3. Sattolo pointer-chasing cache & DRAM latency ladder (ns)
    max_ladder_bytes = min(256 * 1024 * 1024, max(32 * 1024 * 1024, int(free_ram * 0.08)))
    ladder_points = [
        ("16KB_L1", 16 * 1024, 500_000),
        ("256KB_L2", 256 * 1024, 400_000),
        ("4MB_L3", 4 * 1024 * 1024, 250_000),
        ("32MB_L3_LLC", 32 * 1024 * 1024, 150_000),
        ("256MB_DRAM", 256 * 1024 * 1024, 80_000 if is_quick else 150_000),
    ]
    ladder_ns: dict[str, float] = {}
    for label, size_b, steps in ladder_points:
        if size_b > max_ladder_bytes:
            continue
        if cpu_ext is not None:
            ns = float(cpu_ext.measure_pointer_chase_ns(size_b, steps))
        else:
            ns = _fallback_pointer_chase_numpy(size_b, steps=min(steps, 16384))
        ladder_ns[label] = round(ns, 2)

    # 4. Multi-core FP32 & BF16 compute ceiling (TFLOPS)
    compute_tflops = _measure_cpu_matmul_tflops(phys_cores, quick=is_quick)

    # 5. Single-thread kernel dispatch latency, Rust BPE tokenizer, and pinned DataLoader H2D
    eager_us, graph_us = _measure_dispatch_and_graph_launch_us()
    bpe_mtok = _measure_bpe_tokenizer_mtok_per_s()
    dl_h2d_gbps = _measure_dataloader_pinned_h2d_gbps()

    return CpuMicroResult(
        single_core_ghz=single_ghz,
        all_core_sustained_ghz=all_core_ghz,
        stream_copy_gbps=round(copy_gbps, 2),
        stream_scale_gbps=round(scale_gbps, 2),
        stream_add_gbps=round(add_gbps, 2),
        stream_array_bytes=n_doubles * 8,
        stream_threads=stream_threads,
        stream_triad_gbps=round(triad_gbps, 2),
        per_numa_triad_gbps=per_numa_triad,
        cache_latency_ladder_ns=ladder_ns,
        compute_tflops=compute_tflops,
        eager_dispatch_latency_us=eager_us,
        graph_launch_latency_us=graph_us,
        bpe_tokenizer_mtok_per_s=bpe_mtok,
        dataloader_h2d_gbps=dl_h2d_gbps,
        native_c_extension_used=cpu_ext is not None,
    )
