"""Wrapper and stdout parser for Linux RDMA `perftest` (`ib_write_bw`, `ib_write_lat`, `ib_send_lat`)."""

from __future__ import annotations

import socket
import subprocess
import time
from typing import TypedDict

from bench.core.models import BackendName
from bench.runners.plugins import find_external_binary


def find_perftest_binary(tool: str = "ib_write_bw") -> str | None:
    """Locate a Linux RDMA `perftest` binary (`ib_write_bw`, `ib_write_lat`, `ib_send_lat`)."""
    return find_external_binary(tool)


def parse_perftest_stdout(stdout: str) -> dict[str, float]:
    """Parse `ib_*_bw` or `ib_*_lat` tabular stdout into `bw_gbps` or `lat_p50_us`/`lat_p99_us`."""
    is_gbps_unit = False
    is_lat_table = False
    metrics: dict[str, float] = {}

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "BW average[Gb/sec]" in line or "BW peak[Gb/sec]" in line:
            is_gbps_unit = True
            continue
        if "t_typical[usec]" in line or "t_avg[usec]" in line:
            is_lat_table = True
            continue
        if line.startswith(("#", "-")):
            continue
        parts = line.split()
        if len(parts) < 5 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        try:
            if is_lat_table or len(parts) >= 7:
                # #bytes #iterations t_min t_max t_typical t_avg t_stdev [99% 99.9%]
                t_typ = float(parts[4])
                t_avg = float(parts[5])
                metrics["lat_p50_us"] = round(t_typ, 3)
                metrics["lat_avg_us"] = round(t_avg, 3)
                if len(parts) >= 8:
                    metrics["lat_p99_us"] = round(float(parts[7]), 3)
            else:
                # #bytes #iterations BW_peak BW_avg MsgRate
                bw_avg = float(parts[3])
                # Gb/sec -> GB/s divides by 8; MB/sec (10^6 B/s or MiB/s) -> GB/s divides by 1000
                bw_gbps = (bw_avg / 8.0) if is_gbps_unit else (bw_avg / 1000.0)
                metrics["bw_gbps"] = round(bw_gbps, 3)
        except ValueError:
            continue
    return metrics


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LoopbackResult(TypedDict):
    bw_gbps: float
    lat_us: float | None


def run_perftest_loopback(
    *,
    ib_dev: str | None = None,
    use_gpu_index: int | None = None,
    backend: BackendName = "cuda",
    size_bytes: int = 4 * 1024 * 1024,
    timeout_s: float = 30.0,
) -> LoopbackResult | None:
    """Run local RDMA verbs loopback `ib_write_bw` + `ib_write_lat` if `perftest` and an HCA exist."""
    bw_bin = find_perftest_binary("ib_write_bw")
    lat_bin = find_perftest_binary("ib_write_lat")
    if not bw_bin:
        return None

    common_flags: list[str] = []
    if ib_dev:
        common_flags.extend(["-d", ib_dev])
    if use_gpu_index is not None:
        if backend == "cuda":
            common_flags.extend([f"--use_cuda={use_gpu_index}"])
        elif backend == "rocm":
            common_flags.extend([f"--use_rocm={use_gpu_index}"])

    bw_val = _exec_server_client_pair(
        bw_bin,
        [*common_flags, "-s", str(size_bytes), "-n", "200", "--report_gbits"],
        timeout_s=timeout_s,
    )
    if bw_val is None or "bw_gbps" not in bw_val:
        return None

    lat_p50: float | None = None
    if lat_bin:
        lat_res = _exec_server_client_pair(
            lat_bin,
            [*common_flags, "-s", "2", "-n", "500"],
            timeout_s=timeout_s,
        )
        if lat_res:
            lat_p50 = lat_res.get("lat_p50_us")

    return {
        "bw_gbps": bw_val["bw_gbps"],
        "lat_us": lat_p50,
    }


def _exec_server_client_pair(
    binary: str,
    flags: list[str],
    *,
    timeout_s: float,
) -> dict[str, float] | None:
    port = _pick_free_tcp_port()
    base = [binary, "-p", str(port), *flags]
    srv: subprocess.Popen[str] | None = None
    try:
        srv = subprocess.Popen(
            base,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.25)
        if srv.poll() is not None:
            return None
        cli = subprocess.run(
            [*base, "127.0.0.1"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if cli.returncode != 0 or srv.wait(timeout=5.0) != 0:
            return None
        return parse_perftest_stdout(cli.stdout) or None
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        if srv is not None and srv.poll() is None:
            srv.kill()
            srv.wait(timeout=2.0)
