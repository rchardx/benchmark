"""Guaranteed-cleanup temporary scratch directory manager across filesystem mountpoints."""

from __future__ import annotations

import atexit
import os
import re
import shutil
import signal
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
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
    """Own a private directory per mount operation and retry failed cleanup at exit."""

    def __init__(
        self,
        run_id: str = "default",
        *,
        install_signal_handlers: bool = True,
    ) -> None:
        self._prefix = f".bench_scratch_{_sanitize_token(run_id)}_"
        self._roots: set[Path] = set()
        self._install_signal_handlers = install_signal_handlers
        self._prev_handlers: dict[int, Any] = {}
        self._deferred: list[tuple[int, FrameType | None]] | None = None

    def __enter__(self) -> Self:
        atexit.register(self.cleanup)
        if self._install_signal_handlers and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._prev_handlers[sig] = signal.signal(sig, self._interrupt)
        return self

    def _interrupt(self, signum: int, frame: FrameType | None) -> None:
        # Unwind open files and subprocesses before removing their directory.
        if self._deferred is not None:
            self._deferred.append((signum, frame))
            return
        prev = self._prev_handlers[signum]
        if callable(prev):
            prev(signum, frame)
        elif signum == signal.SIGINT:
            raise KeyboardInterrupt
        else:
            raise SystemExit(128 + signum)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()
        self.cleanup()
        if not self._roots:
            atexit.unregister(self.cleanup)

    @contextmanager
    def mount(self, mountpoint: Path | str) -> Iterator[Path]:
        """Release only this operation's scratch files before moving to the next mount."""
        # A signal can arrive inside mkdtemp, before it returns the path we own.
        pending: list[tuple[int, FrameType | None]] = []
        root = None
        try:
            try:
                self._deferred = pending
                root = Path(tempfile.mkdtemp(prefix=self._prefix, dir=mountpoint))
                self._roots.add(root)
            finally:
                self._deferred = None
                for signum, frame in pending:
                    self._interrupt(signum, frame)
            yield root
        finally:
            if root is not None:
                self._remove(root)

    def _remove(self, root: Path) -> None:
        try:
            shutil.rmtree(root)
        except FileNotFoundError:
            pass
        except OSError:
            return  # Keep this root for retry and residual reporting.
        self._roots.discard(root)

    def cleanup(self) -> None:
        """Retry cleanup of any remaining scratch directories."""
        for root in self._roots.copy():
            self._remove(root)

    def verify_clean(self) -> tuple[bool, int]:
        """Return (scratch_cleaned, residual_bytes) across outstanding roots."""
        return not self._roots, sum(_compute_tree_bytes(root) for root in self._roots)
