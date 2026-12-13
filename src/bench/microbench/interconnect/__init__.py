"""Level 1 intra-node PCIe, NUMA affinity, and NVLink/xGMI P2P mesh microbenchmarks."""

from __future__ import annotations

from bench.microbench.interconnect.suite import run_interconnect_microbench

__all__ = ["run_interconnect_microbench"]
