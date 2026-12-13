"""Wrapper and tabular stdout parser for `nccl-tests` (NVIDIA) and `rccl-tests` (AMD)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

from bench.core.models import BackendName, CollectivePointRow
from bench.runners.plugins import find_external_binary

_COLLECTIVE_BIN_MAP: dict[str, str] = {
    "allreduce": "all_reduce_perf",
    "all_reduce": "all_reduce_perf",
    "reducescatter": "reduce_scatter_perf",
    "reduce_scatter": "reduce_scatter_perf",
    "allgather": "all_gather_perf",
    "all_gather": "all_gather_perf",
    "alltoall": "alltoall_perf",
    "all_to_all": "alltoall_perf",
    "sendrecv": "sendrecv_perf",
}

SPOTLIGHT_COLLECTIVE_LABELS: dict[int, str] = {
    26_214_400: "PyTorch DDP Default Bucket (25 MiB)",
    100_663_296: "1 Qwen3-1.7B BF16 Layer (96 MiB)",
    104_857_600: "~1 Qwen3-1.7B BF16 Layer (100 MiB)",
    3_441_150_000: "Full Qwen3-1.7B BF16 Grads (3.44 GB)",
}


def find_collective_binary(
    collective: str = "AllReduce",
    backend: BackendName = "cuda",
) -> str | None:
    """Locate `all_reduce_perf` / `reduce_scatter_perf` / `all_gather_perf` / `alltoall_perf`."""
    _ = backend
    bin_name = _COLLECTIVE_BIN_MAP.get(collective.lower().replace("-", "_"))
    if not bin_name:
        return None
    return find_external_binary(bin_name)


def label_for_collective_size(size_bytes: int) -> str | None:
    """Return an LLM-workload spotlight annotation if `size_bytes` matches a canonical checkpoint."""
    if size_bytes in SPOTLIGHT_COLLECTIVE_LABELS:
        return SPOTLIGHT_COLLECTIVE_LABELS[size_bytes]
    for target, label in SPOTLIGHT_COLLECTIVE_LABELS.items():
        if abs(size_bytes - target) / target <= 0.03:
            return label
    return None


def parse_nccl_tests_stdout(
    stdout: str,
    *,
    collective: str,
    ranks: int,
    runner_name: str = "nccl-tests",
) -> list[CollectivePointRow]:
    """Parse standard `nccl-tests` / `rccl-tests` tabular output into `CollectivePointRow` entries."""
    rows: list[CollectivePointRow] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8 or not parts[0].isdigit():
            continue
        try:
            size_b = int(parts[0])
            # Standard columns after header:
            # 0:size 1:count 2:type 3:redop 4:root 5:oop_time_us 6:oop_algbw 7:oop_busbw 8:oop_wrong
            # 9:ip_time_us 10:ip_algbw 11:ip_busbw [12:ip_wrong]
            # Note: some collectives (e.g. all_gather / alltoall) omit `root` or `redop` -> check from tail/numeric positions!
            if (
                len(parts) >= 12
                and _is_float(parts[-4])
                and _is_float(parts[-3])
                and _is_float(parts[-2])
            ):
                ip_time_us = float(parts[-4])
                ip_algbw = float(parts[-3])
                ip_busbw = float(parts[-2])
                oop_time_us = float(parts[-8]) if _is_float(parts[-8]) else ip_time_us
                oop_algbw = float(parts[-7]) if _is_float(parts[-7]) else ip_algbw
                oop_busbw = float(parts[-6]) if _is_float(parts[-6]) else ip_busbw
                time_us = ip_time_us if ip_algbw > 0 else oop_time_us
                algbw = ip_algbw if ip_algbw > 0 else oop_algbw
                busbw = ip_busbw if ip_algbw > 0 else oop_busbw
            else:
                # Single mode output (-c 0 or -z): last 4 tokens are time_us, algbw, busbw, #wrong
                time_us = float(parts[-4])
                algbw = float(parts[-3])
                busbw = float(parts[-2])
        except (ValueError, IndexError):
            continue

        rows.append(
            CollectivePointRow(
                collective=collective,
                size_bytes=size_b,
                label=label_for_collective_size(size_b),
                ranks=ranks,
                algbw_gbps=round(algbw, 3),
                busbw_gbps=round(busbw, 3),
                latency_p50_us=round(time_us, 2),
                backend_runner=runner_name,
            )
        )
    return rows


def _is_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def run_nccl_rccl_test(
    collective: str,
    *,
    sizes_bytes: Sequence[int],
    ngpus: int,
    backend: BackendName = "cuda",
    dtype: str = "bfloat16",
    iters: int = 40,
    warmup: int = 10,
    timeout_s: float = 180.0,
) -> list[CollectivePointRow] | None:
    """Invoke `nccl-tests` / `rccl-tests` binary if installed; return `None` when absent."""
    if ngpus < 2 or not sizes_bytes:
        return None
    binary = find_collective_binary(collective, backend)
    if not binary:
        return None

    runner_name = "rccl-tests" if backend == "rocm" else "nccl-tests"
    min_b = max(4, min(sizes_bytes))
    max_b = max(sizes_bytes)
    cmd = [
        binary,
        "-b",
        str(min_b),
        "-e",
        str(max_b),
        "-f",
        "2",
        "-g",
        str(ngpus),
        "-d",
        dtype,
        "-n",
        str(iters),
        "-w",
        str(warmup),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    rows = parse_nccl_tests_stdout(
        proc.stdout,
        collective=collective,
        ranks=ngpus,
        runner_name=runner_name,
    )
    return rows or None
