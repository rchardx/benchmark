"""Guaranteed-cleanup temporary scratch directory manager across filesystem mountpoints."""

from __future__ import annotations

import atexit
import os
import re
import shutil
import signal
import threading
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, Self


def _sanitize_token(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())
    return cleaned[:48] or "run"


def _compute_tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        root_p = Path(root)
        for name in files:
            try:
                total += (root_p / name).lstat().st_size
            except OSError:
                pass
    return total


class ScratchManager:
    """Manages `.bench_scratch_<run_id>_<pid>` directories with zero-residual cleanup guarantees.

    Registers `atexit` and optional `SIGINT`/`SIGTERM` traps (when constructed on the main thread)
    so temporary I/O benchmark files are unconditionally unlinked on normal exit, exception, or Ctrl-C.
    """

    def __init__(
        self,
        run_id: str = "default",
        *,
        install_signal_handlers: bool = True,
    ) -> None:
        self.run_id = _sanitize_token(run_id)
        self.pid = os.getpid()
        self.dir_name = f".bench_scratch_{self.run_id}_{self.pid}"
        self._lock = threading.Lock()
        self._tracked_roots: set[Path] = set()
        self._prev_handlers: dict[int, Any] = {}
        self._signals_installed = False

        atexit.register(self.cleanup)
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            self._install_signals()

    def _install_signals(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev = signal.getsignal(sig)
                self._prev_handlers[sig] = prev
                signal.signal(sig, self._make_signal_handler(sig))
                self._signals_installed = True
            except (ValueError, OSError):
                pass

    def _restore_signals(self) -> None:
        if not self._signals_installed:
            return
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()
        self._signals_installed = False

    def _make_signal_handler(self, sig: int) -> Any:
        def _handler(signum: int, frame: FrameType | None) -> None:
            self.cleanup()
            prev = self._prev_handlers.get(sig)
            self._restore_signals()
            if callable(prev):
                prev(signum, frame)
            elif sig == signal.SIGINT:
                raise KeyboardInterrupt
            else:
                raise SystemExit(128 + signum)

        return _handler

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.cleanup()
        self._restore_signals()

    @property
    def tracked_roots(self) -> list[Path]:
        with self._lock:
            return sorted(self._tracked_roots)

    @staticmethod
    def free_bytes(mount_or_dir: Path | str) -> int:
        """Return currently available free bytes on `mount_or_dir`."""
        return int(shutil.disk_usage(Path(mount_or_dir)).free)

    def ensure_scratch_root(self, mount_or_dir: Path | str) -> Path:
        """Create and register `<mount>/.bench_scratch_<run_id>_<pid>/`."""
        base = Path(mount_or_dir).resolve()
        if not base.is_dir():
            raise FileNotFoundError(f"Target mount/directory does not exist: {base}")
        root = base / self.dir_name
        with self._lock:
            root.mkdir(parents=True, exist_ok=True)
            self._tracked_roots.add(root)
        return root

    def allocate_subdir(self, mount_or_dir: Path | str, name: str) -> Path:
        """Create a subdirectory inside the tracked scratch root on `mount_or_dir`."""
        root = self.ensure_scratch_root(mount_or_dir)
        sub = root / _sanitize_token(name)
        sub.mkdir(parents=True, exist_ok=True)
        return sub

    def allocate_file_path(
        self,
        mount_or_dir: Path | str,
        filename: str,
        *,
        expected_bytes: int = 0,
        max_free_fraction: float = 0.25,
    ) -> Path:
        """Reserve a scratch file path after verifying sufficient free disk capacity."""
        root = self.ensure_scratch_root(mount_or_dir)
        if expected_bytes > 0:
            avail = self.free_bytes(root)
            limit = int(avail * max_free_fraction)
            if expected_bytes > limit:
                raise OSError(
                    f"Refusing to allocate {expected_bytes / (1024**2):.1f} MiB scratch file on {mount_or_dir}: "
                    f"exceeds {max_free_fraction * 100:.0f}% of free space ({avail / (1024**2):.1f} MiB free)."
                )
        return root / _sanitize_token(filename)

    def cleanup(self) -> int:
        """Unconditionally remove all tracked scratch directories. Safe and idempotent."""
        with self._lock:
            roots = list(self._tracked_roots)
        removed = 0
        for root in roots:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
                if not root.exists():
                    removed += 1
        return removed

    def verify_clean(self) -> tuple[bool, int]:
        """Return `(scratch_cleaned, residual_bytes)` across all tracked scratch roots."""
        with self._lock:
            roots = list(self._tracked_roots)
        residual = sum(_compute_tree_bytes(r) for r in roots if r.exists())
        any_exists = any(r.exists() for r in roots)
        return (not any_exists and residual == 0), residual
