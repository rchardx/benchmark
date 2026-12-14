"""Wrapper and tabular stdout parser for `nccl-tests` (NVIDIA) and `rccl-tests` (AMD)."""

from __future__ import annotations

import math
import os
import subprocess
from collections.abc import Mapping, Sequence

from bench.core.models import DDP_BUCKET_BYTES, FSDP_LAYER_BYTES, BackendName, CollectivePointRow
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
    DDP_BUCKET_BYTES: "PyTorch DDP Default Bucket (25 MiB)",
    FSDP_LAYER_BYTES: "1 Qwen3-1.7B BF16 Layer (96 MiB)",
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
            # Each mode ends with time, algbw, busbw and the validation error count.
            # AllToAll cannot validate in-place; use the checked out-of-place mode.
            if len(parts) >= 12 and int(parts[-5]) != 0:
                continue
            if len(parts) >= 12 and parts[-1] == "N/A":
                parts = parts[:-4]
            if int(parts[-1]) != 0:
                continue
            time_us, algbw, busbw = map(float, parts[-4:-1])
            if len(parts) >= 12 and algbw == 0:
                time_us, algbw, busbw = map(float, parts[-8:-5])
        except ValueError:
            continue
        if not all(math.isfinite(v) and v > 0 for v in (time_us, algbw, busbw)):
            continue

        rows.append(
            CollectivePointRow(
                collective=collective,
                size_bytes=size_b,
                label=label_for_collective_size(size_b),
                ranks=ranks,
                algbw_gbps=round(algbw, 3),
                busbw_gbps=round(busbw, 3),
                tool_time_us=round(time_us, 2),
                backend_runner=runner_name,
            )
        )
    return rows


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
    extra_env: Mapping[str, str] | None = None,
) -> list[CollectivePointRow] | None:
    """Invoke `nccl-tests` / `rccl-tests` binary if installed; return `None` when absent."""
    if ngpus < 2 or not sizes_bytes:
        return None
    binary = find_collective_binary(collective, backend)
    if not binary:
        return None

    runner_name = "rccl-tests" if backend == "rocm" else "nccl-tests"
    # A geometric sweep skips the DDP bucket and other non-power-of-two payloads.
    rows: list[CollectivePointRow] = []
    for size in sizes_bytes:
        cmd = [
            binary,
            "-b",
            str(size),
            "-e",
            str(size),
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
                env={**os.environ, **extra_env} if extra_env else None,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        points = parse_nccl_tests_stdout(
            proc.stdout, collective=collective, ranks=ngpus, runner_name=runner_name
        )
        if len(points) != 1 or points[0].size_bytes != size:
            return None
        rows.extend(points)
    return rows
