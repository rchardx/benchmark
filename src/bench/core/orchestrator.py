"""Closed-loop L0 -> L4 benchmark execution orchestrator."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console

from bench.config import BenchmarkConfig, FilesystemBenchConfig, ModelSpec, load_model_spec
from bench.core.models import (
    Anomaly,
    BenchmarkRunBundle,
    CollectivesResult,
    CpuMicroResult,
    ExitCode,
    FilesystemMountResult,
    GpuMicroResult,
    InterconnectP2PResult,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L3RooflineResult,
    L4LLMResult,
    MountSpec,
    RunManifest,
    RunStatus,
    StabilityResult,
    TelemetrySample,
)
from bench.core.scratch import ScratchManager
from bench.reporting.exporter import export_run_bundle, make_agent_digest
from bench.reporting.terminal import render_run_dashboard


def _sanitize_host(hostname: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", hostname.strip())
    return cleaned[:32] or "host"


def _infer_supported_dtypes(l0: L0ProbeResult) -> set[str]:
    """Infer hardware-supported benchmark dtypes from L0 device discovery."""
    if not l0.gpus or l0.backend == "cpu":
        return {"fp64", "fp32", "bf16"}

    g0 = l0.gpus[0]
    supported = {"fp64", "fp32", "tf32", "bf16", "fp16"}
    arch = g0.arch_code.lower()
    cc_tuple = (0, 0)
    if g0.compute_capability:
        parts = g0.compute_capability.split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            cc_tuple = (int(parts[0]), int(parts[1]))

    if g0.vendor == "nvidia":
        if cc_tuple >= (8, 9) or any(
            tag in arch for tag in ("sm_89", "sm_90", "sm_100", "sm_103", "sm_120")
        ):
            supported.update({"fp8_e4m3", "fp8_e5m2"})
        if cc_tuple >= (10, 0) or any(tag in arch for tag in ("sm_100", "sm_103", "sm_120")):
            supported.update({"nvfp4", "mxfp8", "mxfp4"})
    elif g0.vendor == "amd":
        supported.discard("tf32")
        if any(tag in arch for tag in ("gfx942", "gfx950")):
            supported.update({"fp8_e4m3", "fp8_e5m2"})
        if "gfx950" in arch:
            supported.update({"mxfp8", "mxfp4"})
    return supported


def _unpack_with_anomalies(res: Any) -> tuple[Any, list[Anomaly]]:
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], list):
        return res[0], list(res[1])
    return res, []


def _dedupe_anomalies(items: Sequence[Anomaly]) -> list[Anomaly]:
    seen: set[tuple[str, str, str]] = set()
    out: list[Anomaly] = []
    for a in items:
        key = (a.code, a.target, a.detail)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


@dataclass
class StageRunners:
    """Injectable stage runner hooks (defaults lazily import Wave-2 modules at runtime)."""

    run_l0_probe: Callable[[BenchmarkConfig], tuple[L0ProbeResult, list[Anomaly]]] | None = None
    telemetry_factory: Callable[[int], Any] | None = None
    run_cpu_microbench: Callable[[BenchmarkConfig, L0ProbeResult], CpuMicroResult] | None = None
    run_gpu_microbench: Callable[[BenchmarkConfig, L0ProbeResult], GpuMicroResult | None] | None = (
        None
    )
    run_interconnect_microbench: (
        Callable[[BenchmarkConfig, L0ProbeResult], InterconnectP2PResult | None] | None
    ) = None
    run_collectives_microbench: (
        Callable[[BenchmarkConfig, L0ProbeResult], CollectivesResult | None] | None
    ) = None
    run_filesystem_benchmarks: (
        Callable[
            [FilesystemBenchConfig, Sequence[MountSpec], ScratchManager],
            tuple[list[FilesystemMountResult], list[Anomaly]],
        ]
        | None
    ) = None
    run_stability_microbench: (
        Callable[[BenchmarkConfig, L0ProbeResult], tuple[StabilityResult | None, list[Anomaly]]]
        | None
    ) = None
    run_l2_opbench: (
        Callable[
            [BenchmarkConfig, ModelSpec, L0ProbeResult, L1MicroResult | None],
            tuple[L2OpResult, list[Anomaly]],
        ]
        | None
    ) = None
    run_l3_roofline: (
        Callable[
            [
                BenchmarkConfig,
                ModelSpec,
                L0ProbeResult,
                L1MicroResult | None,
                L2OpResult | None,
                L4LLMResult | None,
            ],
            tuple[L3RooflineResult, list[Anomaly]],
        ]
        | None
    ) = None
    run_l4_llmbench: (
        Callable[
            [BenchmarkConfig, ModelSpec, L0ProbeResult, L1MicroResult | None],
            tuple[L4LLMResult, list[Anomaly]],
        ]
        | None
    ) = None


def _resolve_default_runners(overrides: StageRunners | None) -> StageRunners:
    r = overrides or StageRunners()

    def _l0(cfg: BenchmarkConfig) -> tuple[L0ProbeResult, list[Anomaly]]:
        from bench.probe import run_l0_probe

        return run_l0_probe(cfg)

    def _telem(hz: int) -> Any:
        try:
            from bench.probe import TelemetrySampler

            return TelemetrySampler(sampling_hz=hz)
        except ImportError:
            return None

    def _cpu(cfg: BenchmarkConfig, l0: L0ProbeResult) -> CpuMicroResult:
        from bench.microbench import run_cpu_microbench

        return run_cpu_microbench(cfg, l0)

    def _gpu(cfg: BenchmarkConfig, l0: L0ProbeResult) -> GpuMicroResult | None:
        from bench.microbench import run_gpu_microbench

        return run_gpu_microbench(cfg, l0)

    def _ic(cfg: BenchmarkConfig, l0: L0ProbeResult) -> InterconnectP2PResult | None:
        from bench.microbench import run_interconnect_microbench

        return run_interconnect_microbench(cfg, l0)

    def _coll(cfg: BenchmarkConfig, l0: L0ProbeResult) -> CollectivesResult | None:
        from bench.microbench import run_collectives_microbench

        return run_collectives_microbench(cfg, l0)

    def _fs(
        fs_cfg: FilesystemBenchConfig,
        mounts: Sequence[MountSpec],
        scratch: ScratchManager,
    ) -> tuple[list[FilesystemMountResult], list[Anomaly]]:
        from bench.microbench.storage import run_filesystem_benchmarks

        return run_filesystem_benchmarks(fs_cfg, mounts, scratch)

    def _stab(
        cfg: BenchmarkConfig, l0: L0ProbeResult
    ) -> tuple[StabilityResult | None, list[Anomaly]]:
        from bench.microbench import run_stability_microbench

        return run_stability_microbench(cfg, l0)

    def _l2(
        cfg: BenchmarkConfig,
        spec: ModelSpec,
        l0: L0ProbeResult,
        l1: L1MicroResult | None,
    ) -> tuple[L2OpResult, list[Anomaly]]:
        from bench.opbench import run_l2_opbench

        return run_l2_opbench(cfg, spec, l0, l1)

    def _l3(
        cfg: BenchmarkConfig,
        spec: ModelSpec,
        l0: L0ProbeResult,
        l1: L1MicroResult | None,
        l2: L2OpResult | None,
        l4: L4LLMResult | None,
    ) -> tuple[L3RooflineResult, list[Anomaly]]:
        from bench.roofline import run_l3_roofline

        return run_l3_roofline(cfg, spec, l0, l1, l2, l4)

    def _l4(
        cfg: BenchmarkConfig,
        spec: ModelSpec,
        l0: L0ProbeResult,
        l1: L1MicroResult | None,
    ) -> tuple[L4LLMResult, list[Anomaly]]:
        from bench.llmbench import run_l4_llmbench

        return run_l4_llmbench(cfg, spec, l0, l1)

    return StageRunners(
        run_l0_probe=r.run_l0_probe or _l0,
        telemetry_factory=r.telemetry_factory or _telem,
        run_cpu_microbench=r.run_cpu_microbench or _cpu,
        run_gpu_microbench=r.run_gpu_microbench or _gpu,
        run_interconnect_microbench=r.run_interconnect_microbench or _ic,
        run_collectives_microbench=r.run_collectives_microbench or _coll,
        run_filesystem_benchmarks=r.run_filesystem_benchmarks or _fs,
        run_stability_microbench=r.run_stability_microbench or _stab,
        run_l2_opbench=r.run_l2_opbench or _l2,
        run_l3_roofline=r.run_l3_roofline or _l3,
        run_l4_llmbench=r.run_l4_llmbench or _l4,
    )


def _set_sampler_stage(sampler: Any, stage: str) -> None:
    if sampler is not None and hasattr(sampler, "set_stage"):
        sampler.set_stage(stage)


def _start_sampler(sampler: Any) -> None:
    if sampler is not None and hasattr(sampler, "start"):
        sampler.start()


def _stop_sampler(sampler: Any) -> list[TelemetrySample]:
    if sampler is None:
        return []
    raw: Any = None
    if hasattr(sampler, "stop"):
        raw = sampler.stop()
    if raw is None and hasattr(sampler, "get_samples"):
        raw = sampler.get_samples()
    if raw is None and hasattr(sampler, "samples"):
        raw = sampler.samples
    if isinstance(raw, list):
        return [s for s in raw if isinstance(s, TelemetrySample)]
    return []


def execute_benchmark_run(
    cfg: BenchmarkConfig,
    *,
    console: Console | None = None,
    json_mode: bool = False,
    runners: StageRunners | None = None,
) -> tuple[BenchmarkRunBundle, Path]:
    """Execute the full closed-loop L0 -> L4 benchmark pipeline and export all artifacts."""
    t_run_start = time.perf_counter()
    cfg.enforce_offline_env()
    hooks = _resolve_default_runners(runners)
    assert hooks.run_l0_probe is not None
    assert hooks.telemetry_factory is not None
    assert hooks.run_cpu_microbench is not None
    assert hooks.run_gpu_microbench is not None
    assert hooks.run_interconnect_microbench is not None
    assert hooks.run_collectives_microbench is not None
    assert hooks.run_filesystem_benchmarks is not None
    assert hooks.run_stability_microbench is not None
    assert hooks.run_l2_opbench is not None
    assert hooks.run_l3_roofline is not None
    assert hooks.run_l4_llmbench is not None

    model_spec = load_model_spec(cfg.model_id)
    events: list[dict[str, Any]] = []
    anomalies: list[Anomaly] = []

    def _log_event(stage: str, event: str, **extra: Any) -> None:
        events.append(
            {
                "ts_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "elapsed_s": round(time.perf_counter() - t_run_start, 3),
                "stage": stage,
                "event": event,
                **extra,
            }
        )
        if not json_mode and console is not None and event == "stage_start":
            console.print(f"[bold blue]>>[/bold blue] Running stage [bold]{stage}[/bold]...")

    # 1. L0 Probe & Hardware-Budget Autoscaling
    _log_event("L0_probe", "stage_start")
    l0, l0_anoms = _unpack_with_anomalies(hooks.run_l0_probe(cfg))
    anomalies.extend(l0_anoms)

    free_vram = min((g.vram_free_bytes for g in l0.gpus), default=None) if l0.gpus else None
    writable_mounts = [m for m in l0.mounts if m.writable]
    free_disk_map = {m.mountpoint: m.free_bytes for m in writable_mounts}
    supported_dtypes = _infer_supported_dtypes(l0)

    resolved_cfg, autoscale_notes = cfg.autoscale_for_hardware(
        free_vram_bytes=free_vram,
        free_ram_bytes=l0.cpu.free_ram_bytes,
        free_disk_bytes_by_mount=free_disk_map or None,
        gpu_count=len(l0.gpus),
        model_spec=model_spec,
        supported_dtypes=supported_dtypes,
    )
    l0.autoscale_notes = autoscale_notes
    _log_event(
        "L0_probe", "stage_complete", gpu_count=len(l0.gpus), autoscale_notes=len(autoscale_notes)
    )

    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    cfg_sha = resolved_cfg.config_sha256()
    name_part = (
        _sanitize_host(l0.fingerprint.hostname)
        if resolved_cfg.run_name == "auto"
        else _sanitize_host(resolved_cfg.run_name)
    )
    run_id = f"{ts_tag}_{name_part}_{resolved_cfg.suite}_{cfg_sha[:6]}"

    l1_res: L1MicroResult | None = None
    l2_res: L2OpResult | None = None
    l3_res: L3RooflineResult | None = None
    l4_res: L4LLMResult | None = None
    telemetry_samples: list[TelemetrySample] = []

    sampler = hooks.telemetry_factory(resolved_cfg.workload.telemetry_sampling_hz)
    with ScratchManager(run_id) as scratch:
        _start_sampler(sampler)
        try:
            # 2. L1 Empirical Hardware Ceilings
            if resolved_cfg.stages.l1_micro.enabled:
                l1_cfg = resolved_cfg.stages.l1_micro
                _set_sampler_stage(sampler, "L1_micro")
                _log_event("L1_micro", "stage_start")

                cpu_res = (
                    hooks.run_cpu_microbench(resolved_cfg, l0)
                    if l1_cfg.run_cpu
                    else CpuMicroResult()
                )
                gpu_res = (
                    hooks.run_gpu_microbench(resolved_cfg, l0)
                    if (l1_cfg.run_gpu and l0.gpus)
                    else None
                )
                if gpu_res is not None:
                    from bench.microbench.gpu.suite import gpu_measurement_findings

                    anomalies.extend(gpu_measurement_findings(gpu_res, resolved_cfg.workload.stats))
                ic_res = (
                    hooks.run_interconnect_microbench(resolved_cfg, l0)
                    if (l1_cfg.run_interconnect and l0.gpus)
                    else None
                )
                coll_res = (
                    hooks.run_collectives_microbench(resolved_cfg, l0)
                    if (l1_cfg.run_collectives and len(l0.gpus) >= 2)
                    else None
                )

                fs_results: list[FilesystemMountResult] = []
                if l1_cfg.filesystem.enabled and writable_mounts:
                    _set_sampler_stage(sampler, "L1_filesystem")
                    fs_results, fs_anoms = _unpack_with_anomalies(
                        hooks.run_filesystem_benchmarks(l1_cfg.filesystem, writable_mounts, scratch)
                    )
                    anomalies.extend(fs_anoms)
                    # Reclaim disk space immediately after storage tests finish
                    scratch.cleanup()

                stab_res: StabilityResult | None = None
                if l1_cfg.stability.enabled and l0.gpus:
                    _set_sampler_stage(sampler, "L1_stability")
                    stab_res, stab_anoms = _unpack_with_anomalies(
                        hooks.run_stability_microbench(resolved_cfg, l0)
                    )
                    anomalies.extend(stab_anoms)

                l1_res = L1MicroResult(
                    cpu=cpu_res,
                    gpu=gpu_res,
                    interconnect=ic_res,
                    collectives=coll_res,
                    filesystems=fs_results,
                    stability=stab_res,
                )
                _log_event("L1_micro", "stage_complete")

            # 3. L2 Isolated Qwen3-1.7B Operator Suite
            if resolved_cfg.stages.l2_opbench.enabled:
                _set_sampler_stage(sampler, "L2_opbench")
                _log_event("L2_opbench", "stage_start")
                l2_res, l2_anoms = _unpack_with_anomalies(
                    hooks.run_l2_opbench(resolved_cfg, model_spec, l0, l1_res)
                )
                anomalies.extend(l2_anoms)
                _log_event("L2_opbench", "stage_complete", op_count=len(l2_res.ops))

            # 4. L3 Analytical Roofline (Initial Pre-L4 Prediction)
            if resolved_cfg.stages.l3_roofline.enabled:
                _set_sampler_stage(sampler, "L3_roofline_init")
                _log_event("L3_roofline", "stage_start", phase="initial")
                l3_res, l3_anoms = _unpack_with_anomalies(
                    hooks.run_l3_roofline(resolved_cfg, model_spec, l0, l1_res, l2_res, None)
                )
                anomalies.extend(l3_anoms)

            # 5. L4 End-to-End Qwen3-1.7B Training (1-GPU vs DP=N) & Inference
            if resolved_cfg.stages.l4_llm.enabled:
                _set_sampler_stage(sampler, "L4_llmbench")
                _log_event("L4_llmbench", "stage_start")
                l4_res, l4_anoms = _unpack_with_anomalies(
                    hooks.run_l4_llmbench(resolved_cfg, model_spec, l0, l1_res)
                )
                anomalies.extend(l4_anoms)
                _log_event(
                    "L4_llmbench",
                    "stage_complete",
                    train_rows=len(l4_res.train_rows),
                    infer_rows=len(l4_res.infer_rows),
                )

                # Finalize L3 Closed-Loop 6-Bucket Waterfall Attribution against L4 measurements
                if resolved_cfg.stages.l3_roofline.enabled:
                    _set_sampler_stage(sampler, "L3_roofline_final")
                    l3_res, l3_final_anoms = _unpack_with_anomalies(
                        hooks.run_l3_roofline(resolved_cfg, model_spec, l0, l1_res, l2_res, l4_res)
                    )
                    anomalies.extend(l3_final_anoms)
                    _log_event("L3_roofline", "stage_complete", phase="closed_loop")
        finally:
            telemetry_samples = _stop_sampler(sampler)
            scratch.cleanup()

    scratch_cleaned, residual_bytes = scratch.verify_clean()
    if not scratch_cleaned:
        anomalies.append(
            Anomaly(
                code="SCRATCH_RESIDUAL",
                severity="warning",
                target="scratch",
                detail=f"{residual_bytes} residual scratch bytes remained after cleanup.",
                remediation="Inspect filesystem permissions on target scratch mountpoints.",
            )
        )

    deduped_anomalies = _dedupe_anomalies(anomalies)
    has_warn_or_crit = any(a.severity in {"warning", "critical"} for a in deduped_anomalies)
    exit_code = int(ExitCode.COMPLETED_WITH_WARNINGS if has_warn_or_crit else ExitCode.HEALTHY)
    status: RunStatus = "completed_with_warnings" if has_warn_or_crit else "healthy"
    duration_s = time.perf_counter() - t_run_start

    created_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = RunManifest(
        run_id=run_id,
        created_at_utc=created_utc,
        config_sha256=cfg_sha,
        resolved_config=resolved_cfg.model_dump(mode="json"),
        fingerprint=l0.fingerprint,
        preflight_warnings=autoscale_notes,
    )
    digest = make_agent_digest(
        run_id=run_id,
        status=status,
        exit_code=exit_code,
        duration_seconds=duration_s,
        scratch_cleaned=scratch_cleaned,
        residual_scratch_bytes=residual_bytes,
        l0=l0,
        l1=l1_res,
        l2=l2_res,
        l3=l3_res,
        l4=l4_res,
        anomalies=deduped_anomalies,
    )
    bundle = BenchmarkRunBundle(
        manifest=manifest,
        l0=l0,
        l1=l1_res,
        l2=l2_res,
        l3=l3_res,
        l4=l4_res,
        telemetry=telemetry_samples,
        anomalies=deduped_anomalies,
        digest=digest,
    )

    _log_event(
        "reporting",
        "export_bundle",
        scratch_cleaned=scratch_cleaned,
        residual_scratch_bytes=residual_bytes,
        exit_code=exit_code,
    )
    run_dir = export_run_bundle(bundle, resolved_cfg.output_dir, events=events)

    if not json_mode and console is not None:
        render_run_dashboard(bundle, run_dir=run_dir, console=console)

    return bundle, run_dir
