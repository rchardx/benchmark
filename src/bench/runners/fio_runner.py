"""Wrapper and JSON output parser for `fio` (including optional `libcufile`/`libhipfile` GDS)."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from bench.config.schemas import FilesystemBenchConfig
from bench.core.models import FilesystemMountResult, MountSpec
from bench.core.scratch import ScratchManager
from bench.runners.plugins import find_external_binary


def find_fio_binary() -> str | None:
    """Return the path to `fio` if installed, else `None`."""
    return find_external_binary("fio")


def probe_fio_ioengines(fio_bin: str | None = None) -> set[str]:
    """Query `fio --enghelp` to discover compiled I/O engines (`io_uring`, `libaio`, `libcufile`, `libhipfile`)."""
    binary = fio_bin or find_fio_binary()
    if not binary:
        return set()
    try:
        proc = subprocess.run(
            [binary, "--enghelp"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    engines: set[str] = set()
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("available"):
            continue
        tok = stripped.split()[0]
        if tok.isidentifier() or "-" in tok:
            engines.add(tok)
    return engines


def parse_fio_json(raw_output: str) -> dict[str, dict[str, float | None]]:
    """Parse `fio --output-format=json` stdout into normalized per-job GB/s, IOPS, and latency metrics."""
    start = raw_output.find("{")
    if start == -1:
        raise ValueError("No JSON object found in fio output")
    payload = json.loads(raw_output[start:])
    jobs = payload.get("jobs", [])
    parsed: dict[str, dict[str, float | None]] = {}

    for job in jobs:
        name = str(job.get("jobname", "job"))
        rd = job.get("read", {}) or {}
        wr = job.get("write", {}) or {}
        parsed[name] = {
            "read_bw_gbps": float(rd.get("bw_bytes", 0.0)) / 1e9,
            "write_bw_gbps": float(wr.get("bw_bytes", 0.0)) / 1e9,
            "read_iops": float(rd.get("iops", 0.0)),
            "write_iops": float(wr.get("iops", 0.0)),
            "read_p50_us": _extract_clat_percentile_us(rd, "50.000000"),
            "read_p99_us": _extract_clat_percentile_us(rd, "99.000000"),
            "write_p50_us": _extract_clat_percentile_us(wr, "50.000000"),
            "write_p99_us": _extract_clat_percentile_us(wr, "99.000000"),
        }
    return parsed


def _extract_clat_percentile_us(direction_dict: dict[str, Any], key: str) -> float | None:
    clat = direction_dict.get("clat_ns") or {}
    pct = clat.get("percentile") or {}
    val = pct.get(key)
    if val is None:
        return None
    return round(float(val) / 1000.0, 2)


def run_fio_mount_suite(
    fs_cfg: FilesystemBenchConfig,
    mount: MountSpec,
    scratch: ScratchManager,
    *,
    seq_bytes: int,
    rand_bytes: int,
    meta_metrics: dict[str, float],
) -> FilesystemMountResult | None:
    """Run Cold (`direct=1`) vs. Warm (`direct=0`) `fio` jobs on `mount` if `fio` is available."""
    fio_bin = find_fio_binary()
    if not fio_bin or not fs_cfg.prefer_fio or mount.is_ram_backed:
        return None

    engines = probe_fio_ioengines(fio_bin)
    ioengine = (
        "io_uring" if "io_uring" in engines else ("libaio" if "libaio" in engines else "psync")
    )
    iodepth = "16" if ioengine in ("io_uring", "libaio") else "1"

    seq_file = scratch.allocate_file_path(
        mount.mountpoint,
        "fio_seq.bin",
        expected_bytes=seq_bytes,
        max_free_fraction=fs_cfg.max_free_disk_fraction,
    )
    rand_file = scratch.allocate_file_path(
        mount.mountpoint,
        "fio_rand.bin",
        expected_bytes=rand_bytes,
        max_free_fraction=fs_cfg.max_free_disk_fraction,
    )
    seq_bs_kb = max(64, fs_cfg.seq_block_size_kb)

    def _run_fio_args(extra_args: list[str]) -> dict[str, dict[str, float | None]] | None:
        cmd = [fio_bin, "--output-format=json", *extra_args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180.0,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return parse_fio_json(proc.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    try:
        # 1. O_DIRECT sequential write + cold O_DIRECT sequential read
        direct_seq = _run_fio_args(
            [
                f"--ioengine={ioengine}",
                f"--iodepth={iodepth}",
                "--direct=1",
                f"--bs={seq_bs_kb}k",
                f"--size={seq_bytes}",
                f"--filename={seq_file}",
                "--name=seq_write_odirect",
                "--rw=write",
                "--stonewall",
                "--name=seq_read_cold",
                "--rw=read",
            ]
        )
        if direct_seq is None:
            return None

        # 2. Buffered write (no fsync vs end_fsync) + warm cached read
        buffered_no_fsync = _run_fio_args(
            [
                "--ioengine=psync",
                "--direct=0",
                "--end_fsync=0",
                f"--bs={seq_bs_kb}k",
                f"--size={seq_bytes}",
                f"--filename={seq_file}",
                "--name=seq_write_nofsync",
                "--rw=write",
            ]
        )
        buffered_fsync = _run_fio_args(
            [
                "--ioengine=psync",
                "--direct=0",
                "--end_fsync=1",
                f"--bs={seq_bs_kb}k",
                f"--size={seq_bytes}",
                f"--filename={seq_file}",
                "--name=seq_write_fsync",
                "--rw=write",
                "--stonewall",
                "--name=seq_read_warm",
                "--rw=read",
            ]
        )
        if buffered_fsync is None:
            return None

        # 3. Random 4K/64K O_DIRECT & warm IOPS
        rand_jobs = _run_fio_args(
            [
                f"--ioengine={ioengine}",
                f"--iodepth={iodepth}",
                f"--size={rand_bytes}",
                f"--filename={rand_file}",
                "--time_based=1",
                "--runtime=2",
                "--name=rand_write_4k_odirect",
                "--direct=1",
                "--bs=4k",
                "--rw=randwrite",
                "--stonewall",
                "--name=rand_read_4k_cold",
                "--direct=1",
                "--bs=4k",
                "--rw=randread",
                "--stonewall",
                "--name=rand_read_64k_cold",
                "--direct=1",
                "--bs=64k",
                "--rw=randread",
                "--stonewall",
                "--name=rand_read_4k_warm",
                "--direct=0",
                "--bs=4k",
                "--rw=randread",
            ]
        )
        if rand_jobs is None:
            return None

        gds_gbps: float | None = None
        if fs_cfg.test_gds and ("libcufile" in engines or "libhipfile" in engines):
            gds_engine = "libcufile" if "libcufile" in engines else "libhipfile"
            gds_res = _run_fio_args(
                [
                    f"--ioengine={gds_engine}",
                    "--direct=1",
                    f"--bs={seq_bs_kb}k",
                    f"--size={seq_bytes}",
                    f"--filename={seq_file}",
                    "--gpu_dev_ids=0",
                    "--name=gds_read",
                    "--rw=read",
                ]
            )
            if gds_res and "gds_read" in gds_res:
                val = gds_res["gds_read"].get("read_bw_gbps")
                if val and val > 0:
                    gds_gbps = round(val, 3)

        cold_rd = float(direct_seq["seq_read_cold"]["read_bw_gbps"] or 0.0)
        warm_rd = float(buffered_fsync["seq_read_warm"]["read_bw_gbps"] or 0.0)
        odir_wr = float(direct_seq["seq_write_odirect"]["write_bw_gbps"] or 0.0)
        fsync_wr = float(buffered_fsync["seq_write_fsync"]["write_bw_gbps"] or 0.0)
        nofsync_wr = (
            float(buffered_no_fsync["seq_write_nofsync"]["write_bw_gbps"] or 0.0)
            if buffered_no_fsync
            else None
        )
        ratio = round(warm_rd / cold_rd, 2) if cold_rd > 1e-6 else None
        cliff = bool(nofsync_wr and fsync_wr > 0 and (nofsync_wr / fsync_wr) >= 4.0)

        return FilesystemMountResult(
            mountpoint=mount.mountpoint,
            fstype=mount.fstype,
            engine="fio",
            is_ram_backed=mount.is_ram_backed,
            scratch_bytes_tested=seq_bytes + rand_bytes,
            seq_read_4m_cold_gbps=round(cold_rd, 3),
            seq_read_4m_warm_gbps=round(warm_rd, 3),
            warm_over_cold_read_ratio=ratio,
            seq_write_4m_buffered_no_fsync_gbps=round(nofsync_wr, 3) if nofsync_wr else None,
            seq_write_4m_buffered_fsync_gbps=round(fsync_wr, 3),
            seq_write_4m_odirect_gbps=round(odir_wr, 3),
            writeback_cliff_detected=cliff,
            rand_read_4k_cold_iops=round(
                float(rand_jobs["rand_read_4k_cold"]["read_iops"] or 0.0), 1
            ),
            rand_read_4k_cold_p50_us=rand_jobs["rand_read_4k_cold"]["read_p50_us"],
            rand_read_4k_cold_p99_us=rand_jobs["rand_read_4k_cold"]["read_p99_us"],
            rand_read_4k_warm_iops=round(
                float(rand_jobs["rand_read_4k_warm"]["read_iops"] or 0.0), 1
            ),
            rand_write_4k_odirect_iops=round(
                float(rand_jobs["rand_write_4k_odirect"]["write_iops"] or 0.0), 1
            ),
            rand_read_64k_cold_iops=round(
                float(rand_jobs["rand_read_64k_cold"]["read_iops"] or 0.0), 1
            ),
            meta_create_files_per_s=meta_metrics["create"],
            meta_stat_files_per_s=meta_metrics["stat"],
            meta_read_files_per_s=meta_metrics["read"],
            meta_unlink_files_per_s=meta_metrics["unlink"],
            gds_read_gbps=gds_gbps,
        )
    finally:
        for fp in (seq_file, rand_file):
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
