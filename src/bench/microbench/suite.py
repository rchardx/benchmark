"""Level 1 hardware measurements for the workload resolved by L0."""

from __future__ import annotations

from bench.config import BenchmarkConfig
from bench.core.models import Anomaly, CpuMicroResult, L0ProbeResult, L1MicroResult
from bench.core.scratch import ScratchManager
from bench.microbench.cpu import run_cpu_microbench
from bench.microbench.gpu.suite import gpu_measurement_findings, run_gpu_microbench
from bench.microbench.interconnect import run_interconnect_microbench
from bench.microbench.network import run_collectives_microbench
from bench.microbench.stability import run_stability_microbench
from bench.microbench.storage import run_filesystem_benchmarks
from bench.probe import TelemetrySampler


def run_l1_microbench(
    cfg: BenchmarkConfig, l0: L0ProbeResult, scratch: ScratchManager, sampler: TelemetrySampler
) -> tuple[L1MicroResult, list[Anomaly]]:
    """Run enabled L1 measurements in order, collecting their hardware findings."""
    stage = cfg.stages.l1_micro
    anomalies: list[Anomaly] = []
    result = L1MicroResult(cpu=run_cpu_microbench(cfg, l0) if stage.run_cpu else CpuMicroResult())
    if stage.run_gpu:
        result.gpu = run_gpu_microbench(cfg, l0, sampler)
        if result.gpu is not None:
            anomalies.extend(gpu_measurement_findings(result.gpu, cfg.workload.stats))
    if stage.run_interconnect:
        result.interconnect = run_interconnect_microbench(cfg, l0)
    if stage.run_collectives:
        result.collectives = run_collectives_microbench(cfg, l0)

    mounts = [mount for mount in l0.mounts if mount.writable]
    if stage.filesystem.enabled and mounts:
        sampler.set_stage("L1_filesystem")
        result.filesystems, findings = run_filesystem_benchmarks(stage.filesystem, mounts, scratch)
        anomalies.extend(findings)
    if stage.stability.enabled:
        sampler.set_stage("L1_stability")
        result.stability, findings = run_stability_microbench(cfg, l0)
        anomalies.extend(findings)
    return result, anomalies
