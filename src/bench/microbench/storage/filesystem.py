"""Cold (`O_DIRECT`) vs. Warm (Page-Cache) filesystem benchmark suite with zero-residual cleanup."""

from __future__ import annotations

import errno
import io
import mmap
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from bench.config.schemas import FilesystemBenchConfig
from bench.core.models import Anomaly, FilesystemMountResult, MountSpec
from bench.core.scratch import ScratchManager
from bench.runners.fio_runner import run_fio_mount_suite

_ALIGN_BYTES = 4096
_RAND_CHUNK = 64 * 1024
_META_PAYLOAD = b"bench-meta-4k-".ljust(4096, b"x")


def _alloc_aligned_mmap(
    size_bytes: int, *, fill_pattern: bool = False, seed: int = 2026
) -> mmap.mmap:
    mm = mmap.mmap(-1, size_bytes)
    if fill_pattern:
        # Fill with non-zero pseudo-random bytes so sparse/zero-dedup filesystems never cheat I/O.
        rng = np.random.default_rng(seed)
        chunk = rng.integers(1, 255, size=min(size_bytes, 1024 * 1024), dtype=np.uint8).tobytes()
        offset = 0
        while offset < size_bytes:
            step = min(len(chunk), size_bytes - offset)
            mm[offset : offset + step] = chunk[:step]
            offset += step
    return mm


def _advise_dontneed(fd: int, length: int = 0) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if callable(fadvise) and dontneed is not None:
        try:
            fadvise(fd, 0, length, dontneed)
        except OSError:
            pass


def _probe_odirect_support(probe_path: Path) -> bool:
    o_direct = getattr(os, "O_DIRECT", 0)
    if o_direct == 0:
        return False
    mm = _alloc_aligned_mmap(_ALIGN_BYTES, fill_pattern=True)
    fd = -1
    try:
        fd = os.open(probe_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC | o_direct, 0o600)
        written = os.write(fd, mm)
        if written != _ALIGN_BYTES:
            return False
        os.lseek(fd, 0, os.SEEK_SET)
        with io.FileIO(fd, mode="rb", closefd=False) as rio:
            read_b = rio.readinto(mm)
        return read_b == _ALIGN_BYTES
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        mm.close()
        try:
            probe_path.unlink(missing_ok=True)
        except OSError:
            pass


def _pread_into_aligned(fd: int, mm_view: memoryview, offset: int) -> int:
    preadv = getattr(os, "preadv", None)
    if callable(preadv):
        return int(preadv(fd, [mm_view], offset))
    os.lseek(fd, offset, os.SEEK_SET)
    with io.FileIO(fd, mode="rb", closefd=False) as rio:
        n = rio.readinto(mm_view)
        return int(n or 0)


def _pwrite_from_aligned(fd: int, mm_view: memoryview, offset: int) -> int:
    pwritev = getattr(os, "pwritev", None)
    if callable(pwritev):
        return int(pwritev(fd, [mm_view], offset))
    os.lseek(fd, offset, os.SEEK_SET)
    return int(os.write(fd, mm_view))


def _run_metadata_storm(meta_dir: Path, count: int) -> dict[str, float]:
    meta_dir.mkdir()
    paths = [meta_dir / f"f_{i:05d}.dat" for i in range(count)]

    t0 = time.perf_counter()
    for p in paths:
        fd = os.open(p, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            os.write(fd, _META_PAYLOAD)
        finally:
            os.close(fd)
    t_create = max(1e-9, time.perf_counter() - t0)

    t0 = time.perf_counter()
    for p in paths:
        os.stat(p)
    t_stat = max(1e-9, time.perf_counter() - t0)

    t0 = time.perf_counter()
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.read(fd, 4096)
        finally:
            os.close(fd)
    t_read = max(1e-9, time.perf_counter() - t0)

    t0 = time.perf_counter()
    for p in paths:
        os.unlink(p)
    t_unlink = max(1e-9, time.perf_counter() - t0)

    return {
        "create": round(count / t_create, 1),
        "stat": round(count / t_stat, 1),
        "read": round(count / t_read, 1),
        "unlink": round(count / t_unlink, 1),
    }


def _compute_safe_scratch_sizes(fs_cfg: FilesystemBenchConfig, mountpoint: str) -> tuple[int, int]:
    """Reserve 15% for overhead and budget each phase in filesystem allocation units."""
    stats = os.statvfs(mountpoint)
    unit = stats.f_frsize or stats.f_bsize
    budget = int(stats.f_bavail * fs_cfg.max_free_disk_fraction * 0.85)

    def units(size: int) -> int:
        return (size + unit - 1) // unit

    block = fs_cfg.seq_block_size_kb * 1024
    minimum = units(block) + units(_RAND_CHUNK)
    metadata = fs_cfg.metadata_file_count * units(len(_META_PAYLOAD))
    if budget < max(minimum, metadata):
        free_mib = stats.f_bavail * unit / 1024**2
        raise OSError(
            errno.ENOSPC,
            f"The {fs_cfg.max_free_disk_fraction:.1%} allowance on {free_mib:.1f} MiB free "
            "cannot fit the minimum I/O or metadata workload with overhead.",
        )

    seq = fs_cfg.seq_file_size_mb * 1024**2
    rand = fs_cfg.rand_file_size_mb * 1024**2
    if units(seq) + units(rand) > budget:
        share = min(budget - units(_RAND_CHUNK), budget * seq // (seq + rand))
        seq = min(seq, max(units(block), share) * unit)
        rand = min(rand, (budget - units(seq)) * unit)
    return seq // block * block, rand // _RAND_CHUNK * _RAND_CHUNK


def _run_native_mount_suite(
    fs_cfg: FilesystemBenchConfig,
    mount: MountSpec,
    root: Path,
    *,
    seq_bytes: int,
    rand_bytes: int,
    meta_metrics: dict[str, float],
) -> FilesystemMountResult:
    probe_file = root / "odirect_probe.bin"
    odirect_ok = (not mount.is_ram_backed) and _probe_odirect_support(probe_file)
    o_direct_flag = getattr(os, "O_DIRECT", 0) if odirect_ok else 0

    engine: Literal["native_odirect", "native_buffered", "native_ramfs"] = (
        "native_ramfs"
        if mount.is_ram_backed
        else ("native_odirect" if odirect_ok else "native_buffered")
    )

    seq_path = root / "seq_io.bin"
    rand_path = root / "rand_io.bin"
    block_bytes = fs_cfg.seq_block_size_kb * 1024
    num_seq_blocks = seq_bytes // block_bytes

    with (
        _alloc_aligned_mmap(block_bytes, fill_pattern=True, seed=202601) as seq_mm,
        _alloc_aligned_mmap(block_bytes) as read_mm,
        _alloc_aligned_mmap(_RAND_CHUNK, fill_pattern=True, seed=202602) as rand_mm,
        memoryview(seq_mm) as seq_view,
        memoryview(read_mm) as read_view,
        memoryview(rand_mm) as view_64k,
        view_64k[:4096] as view_4k,
    ):
        # 1. Buffered sequential write: pre-fsync vs total including fsync (writeback cliff check)
        fd = os.open(seq_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            t0 = time.perf_counter()
            for _ in range(num_seq_blocks):
                os.write(fd, seq_view)
            t_no_fsync = max(1e-9, time.perf_counter() - t0)
            os.fsync(fd)
            t_with_fsync = max(1e-9, time.perf_counter() - t0)
        finally:
            os.close(fd)

        buf_nofsync_gbps = (seq_bytes / 1e9) / t_no_fsync
        buf_fsync_gbps = (seq_bytes / 1e9) / t_with_fsync
        cliff = (not mount.is_ram_backed) and (buf_nofsync_gbps / max(buf_fsync_gbps, 1e-6) >= 4.0)

        # 2. Warm page-cache sequential read (prime page cache once, then measure warm read)
        fd = os.open(seq_path, os.O_RDONLY)
        try:
            with io.FileIO(fd, mode="rb", closefd=False) as rio:
                while rio.readinto(read_view):
                    pass
                os.lseek(fd, 0, os.SEEK_SET)
                t0 = time.perf_counter()
                for _ in range(num_seq_blocks):
                    rio.readinto(read_view)
                t_warm_read = max(1e-9, time.perf_counter() - t0)
        finally:
            os.close(fd)
        warm_read_gbps = (seq_bytes / 1e9) / t_warm_read

        # 3. True uncached O_DIRECT sequential write & cold sequential read
        odir_write_gbps: float | None = None
        cold_read_gbps: float | None = None
        if not mount.is_ram_backed:
            if odirect_ok:
                fd = os.open(
                    seq_path,
                    os.O_CREAT | os.O_WRONLY | os.O_TRUNC | o_direct_flag,
                    0o600,
                )
                try:
                    t0 = time.perf_counter()
                    for _ in range(num_seq_blocks):
                        os.write(fd, seq_view)
                    os.fsync(fd)
                    t_odir_wr = max(1e-9, time.perf_counter() - t0)
                    _advise_dontneed(fd, seq_bytes)
                finally:
                    os.close(fd)
                odir_write_gbps = (seq_bytes / 1e9) / t_odir_wr

                fd = os.open(seq_path, os.O_RDONLY | o_direct_flag)
                try:
                    _advise_dontneed(fd, seq_bytes)
                    with io.FileIO(fd, mode="rb", closefd=False) as rio:
                        t0 = time.perf_counter()
                        for _ in range(num_seq_blocks):
                            rio.readinto(read_view)
                        t_cold_rd = max(1e-9, time.perf_counter() - t0)
                finally:
                    os.close(fd)
                cold_read_gbps = (seq_bytes / 1e9) / t_cold_rd
            else:
                # Best-effort fadvise DONTNEED cold read fallback when filesystem rejects O_DIRECT
                fd = os.open(seq_path, os.O_RDONLY)
                try:
                    _advise_dontneed(fd, seq_bytes)
                    with io.FileIO(fd, mode="rb", closefd=False) as rio:
                        t0 = time.perf_counter()
                        for _ in range(num_seq_blocks):
                            rio.readinto(read_view)
                        t_cold_rd = max(1e-9, time.perf_counter() - t0)
                finally:
                    os.close(fd)
                cold_read_gbps = (seq_bytes / 1e9) / t_cold_rd

        seq_path.unlink(missing_ok=True)

        # 4. Random 4 KiB & 64 KiB IOPS + Latency (Cold O_DIRECT vs Warm Page-Cache)
        num_rand_chunks = rand_bytes // _RAND_CHUNK
        fd = os.open(rand_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            for _ in range(num_rand_chunks):
                os.write(fd, view_64k)
            os.fsync(fd)
        finally:
            os.close(fd)

        rng = np.random.default_rng(202603)
        max_4k_slots = rand_bytes // 4096
        sample_ops = min(512, max_4k_slots)
        offsets_4k = (rng.choice(max_4k_slots, size=sample_ops, replace=False) * 4096).tolist()

        # Warm 4K random read (file just written & resident in page cache)
        fd = os.open(rand_path, os.O_RDONLY)
        try:
            t0 = time.perf_counter()
            for off in offsets_4k:
                _pread_into_aligned(fd, view_4k, int(off))
            t_warm_4k = max(1e-9, time.perf_counter() - t0)
        finally:
            os.close(fd)
        rand_4k_warm_iops = round(sample_ops / t_warm_4k, 1)

        rand_4k_cold_iops: float | None = None
        rand_4k_p50_us: float | None = None
        rand_4k_p99_us: float | None = None
        rand_4k_write_iops: float | None = None
        rand_64k_cold_iops: float | None = None

        if not mount.is_ram_backed:
            rd_flags = os.O_RDONLY | (o_direct_flag if odirect_ok else 0)
            fd = os.open(rand_path, rd_flags)
            try:
                _advise_dontneed(fd, rand_bytes)
                lat_us_samples: list[float] = []
                t_total_start = time.perf_counter()
                for off in offsets_4k:
                    ts = time.perf_counter_ns()
                    _pread_into_aligned(fd, view_4k, int(off))
                    lat_us_samples.append((time.perf_counter_ns() - ts) / 1000.0)
                t_cold_4k = max(1e-9, time.perf_counter() - t_total_start)
                rand_4k_cold_iops = round(sample_ops / t_cold_4k, 1)
                arr_us = np.asarray(lat_us_samples, dtype=np.float64)
                rand_4k_p50_us = round(float(np.percentile(arr_us, 50)), 2)
                rand_4k_p99_us = round(float(np.percentile(arr_us, 99)), 2)

                if 64 in fs_cfg.rand_block_sizes_kb:
                    ops_64k = min(256, num_rand_chunks)
                    offs_64k = (
                        rng.choice(num_rand_chunks, size=ops_64k, replace=False) * _RAND_CHUNK
                    ).tolist()
                    _advise_dontneed(fd, rand_bytes)
                    t0 = time.perf_counter()
                    for off in offs_64k:
                        _pread_into_aligned(fd, view_64k, int(off))
                    t_cold_64k = max(1e-9, time.perf_counter() - t0)
                    rand_64k_cold_iops = round(ops_64k / t_cold_64k, 1)
            finally:
                os.close(fd)

            if odirect_ok:
                wr_ops = min(256, sample_ops)
                fd = os.open(rand_path, os.O_RDWR | o_direct_flag)
                try:
                    t0 = time.perf_counter()
                    for off in offsets_4k[:wr_ops]:
                        _pwrite_from_aligned(fd, view_4k, int(off))
                    os.fsync(fd)
                    t_wr_4k = max(1e-9, time.perf_counter() - t0)
                    rand_4k_write_iops = round(wr_ops / t_wr_4k, 1)
                finally:
                    os.close(fd)

        ratio = (
            round(warm_read_gbps / cold_read_gbps, 2)
            if (cold_read_gbps is not None and cold_read_gbps > 1e-6)
            else None
        )

        return FilesystemMountResult(
            mountpoint=mount.mountpoint,
            fstype=mount.fstype,
            engine=engine,
            is_ram_backed=mount.is_ram_backed,
            scratch_bytes_tested=seq_bytes + rand_bytes,
            seq_read_4m_cold_gbps=round(cold_read_gbps, 3) if cold_read_gbps is not None else None,
            seq_read_4m_warm_gbps=round(warm_read_gbps, 3),
            warm_over_cold_read_ratio=ratio,
            seq_write_4m_buffered_no_fsync_gbps=round(buf_nofsync_gbps, 3),
            seq_write_4m_buffered_fsync_gbps=round(buf_fsync_gbps, 3),
            seq_write_4m_odirect_gbps=(
                round(odir_write_gbps, 3) if odir_write_gbps is not None else None
            ),
            writeback_cliff_detected=cliff,
            rand_read_4k_cold_iops=rand_4k_cold_iops,
            rand_read_4k_cold_p50_us=rand_4k_p50_us,
            rand_read_4k_cold_p99_us=rand_4k_p99_us,
            rand_read_4k_warm_iops=rand_4k_warm_iops,
            rand_write_4k_odirect_iops=rand_4k_write_iops,
            rand_read_64k_cold_iops=rand_64k_cold_iops,
            meta_create_files_per_s=meta_metrics["create"],
            meta_stat_files_per_s=meta_metrics["stat"],
            meta_read_files_per_s=meta_metrics["read"],
            meta_unlink_files_per_s=meta_metrics["unlink"],
            gds_read_gbps=None,
        )


def run_filesystem_benchmarks(
    fs_cfg: FilesystemBenchConfig,
    mounts: Sequence[MountSpec],
    scratch: ScratchManager,
) -> tuple[list[FilesystemMountResult], list[Anomaly]]:
    """Benchmark Cold (`O_DIRECT`) vs. Warm (Page-Cache) I/O and metadata across `mounts`."""
    if not fs_cfg.enabled or not mounts:
        return [], []

    results: list[FilesystemMountResult] = []
    anomalies: list[Anomaly] = []

    for mount in mounts:
        if not mount.writable:
            continue
        try:
            seq_bytes, rand_bytes = _compute_safe_scratch_sizes(fs_cfg, mount.mountpoint)
            with scratch.mount(mount.mountpoint) as root:
                meta_metrics = _run_metadata_storm(root / "meta_storm", fs_cfg.metadata_file_count)
                res = run_fio_mount_suite(
                    fs_cfg,
                    mount,
                    root,
                    seq_bytes=seq_bytes,
                    rand_bytes=rand_bytes,
                    meta_metrics=meta_metrics,
                )
                if res is None:
                    res = _run_native_mount_suite(
                        fs_cfg,
                        mount,
                        root,
                        seq_bytes=seq_bytes,
                        rand_bytes=rand_bytes,
                        meta_metrics=meta_metrics,
                    )
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            anomalies.append(
                Anomaly(
                    code="STORAGE_INSUFFICIENT_SPACE",
                    severity="warning",
                    target=f"fs:{mount.mountpoint}",
                    detail=f"Skipped '{mount.mountpoint}': {exc.strerror}",
                    remediation="Free space, check quotas or reduce the storage workload.",
                )
            )
            continue
        results.append(res)
        anomalies.extend(_evaluate_storage_anomalies(res))

    return results, anomalies


def _evaluate_storage_anomalies(res: FilesystemMountResult) -> list[Anomaly]:
    findings: list[Anomaly] = []
    target = f"fs:{res.mountpoint}"

    if res.is_ram_backed:
        findings.append(
            Anomaly(
                code="STORAGE_RAMFS_MOUNT",
                severity="info",
                target=target,
                detail=f"Mount '{res.mountpoint}' ({res.fstype}) is RAM-backed; writes consume host DRAM rather than persistent NVMe.",
                remediation="Point checkpoint and dataset directories to a persistent local NVMe or parallel filesystem mount.",
            )
        )
    elif res.warm_over_cold_read_ratio is not None and res.warm_over_cold_read_ratio >= 10.0:
        findings.append(
            Anomaly(
                code="STORAGE_CACHE_ILLUSION",
                severity="warning",
                target=target,
                detail=(
                    f"Warm page-cache read ({res.seq_read_4m_warm_gbps:.2f} GB/s) exceeds true cold "
                    f"uncached read ({res.seq_read_4m_cold_gbps or 0.0:.2f} GB/s) by "
                    f"{res.warm_over_cold_read_ratio:.1f}x on '{res.mountpoint}'."
                ),
                remediation=(
                    "Do not trust warm buffered I/O tests on this mount; cold dataset streaming and "
                    "checkpoint loads will throttle at the uncached O_DIRECT rate."
                ),
            )
        )

    if res.meta_create_files_per_s < 1000.0:
        findings.append(
            Anomaly(
                code="STORAGE_METADATA_SLOW",
                severity="warning",
                target=target,
                detail=(
                    f"Small-file creation rate on '{res.mountpoint}' ({res.fstype}) is only "
                    f"{res.meta_create_files_per_s:.0f} files/s (< 1,000 files/s threshold)."
                ),
                remediation=(
                    "Pack shards into contiguous WebDataset/Parquet/SafeTensors archives and avoid "
                    "per-rank unsharded checkpoint directory storms on this filesystem."
                ),
            )
        )

    return findings
