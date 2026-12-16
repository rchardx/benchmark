"""Closed-loop L0 -> L4 benchmark execution orchestrator."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console

from bench.config import BenchmarkConfig, load_model_spec
from bench.core.models import (
    AgentDigest,
    Anomaly,
    BenchmarkRunBundle,
    ExitCode,
    HostCpuUsage,
    RunManifest,
    RunStatus,
)
from bench.core.scratch import ScratchManager
from bench.probe import TelemetrySampler, probe_and_resolve
from bench.reporting.exporter import export_run_bundle
from bench.reporting.terminal import render_run_dashboard


def _sanitize_host(hostname: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", hostname.strip())
    return cleaned[:32] or "host"


def _dedupe_anomalies(items: Sequence[Anomaly]) -> list[Anomaly]:
    seen: set[tuple[str, str, str]] = set()
    out: list[Anomaly] = []
    for a in items:
        key = (a.code, a.target, a.detail)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


def _host_load_findings(usage: dict[str, HostCpuUsage]) -> list[Anomaly]:
    return [
        Anomaly(
            code="HIGH_HOST_CPU_USAGE",
            severity="warning",
            target=stage,
            detail=(
                f"Median host CPU usage was {cpu.median_pct:.1f}% over {cpu.ticks} ticks during {stage}. "
                "CPU contention may affect GPU dispatch and synchronization."
            ),
            remediation="Repeat on an idle host before attributing a slowdown to the GPU.",
        )
        for stage, cpu in usage.items()
        if stage in {"L2_opbench", "L4_llmbench"} and cpu.ticks >= 10 and cpu.median_pct >= 80
    ]


def execute_benchmark_run(
    cfg: BenchmarkConfig,
    *,
    console: Console | None = None,
    json_mode: bool = False,
) -> tuple[BenchmarkRunBundle, Path]:
    """Run enabled measurements, compute predictions and export the benchmark bundle."""
    t_run_start = time.perf_counter()
    model_spec = load_model_spec(cfg.model_id)
    events: list[dict[str, Any]] = []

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

    _log_event("L0_probe", "stage_start")
    l0, cfg, anomalies = probe_and_resolve(cfg, model_spec)
    _log_event(
        "L0_probe",
        "stage_complete",
        gpu_count=len(l0.gpus),
        autoscale_notes=len(l0.autoscale_notes),
    )

    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    cfg_sha = cfg.config_sha256()
    name_part = _sanitize_host(l0.fingerprint.hostname if cfg.run_name == "auto" else cfg.run_name)
    run_id = f"{ts_tag}_{name_part}_{cfg.suite}_{cfg_sha[:6]}"

    l1 = l2 = l3 = l4 = None
    sampler = TelemetrySampler(sampling_hz=cfg.workload.telemetry_sampling_hz, backend=l0.backend)

    def _start_stage(name: str, **extra: Any) -> None:
        sampler.set_stage(name)
        _log_event(name, "stage_start", **extra)

    with ScratchManager(run_id) as scratch, sampler:
        if cfg.stages.l1_micro.enabled:
            from bench.microbench import run_l1_microbench

            _start_stage("L1_micro")
            l1, findings = run_l1_microbench(cfg, l0, scratch, sampler)
            anomalies.extend(findings)
            _log_event("L1_micro", "stage_complete")

        if cfg.stages.l2_opbench.enabled:
            from bench.opbench import run_l2_opbench

            _start_stage("L2_opbench")
            l2, findings = run_l2_opbench(cfg, model_spec, l0, l1)
            anomalies.extend(findings)
            _log_event("L2_opbench", "stage_complete", op_count=len(l2.ops))

        if cfg.stages.l4_llm.enabled:
            from bench.llmbench import run_l4_llmbench

            _start_stage("L4_llmbench")
            l4, findings = run_l4_llmbench(cfg, model_spec, l0, l1)
            anomalies.extend(findings)
            _log_event(
                "L4_llmbench",
                "stage_complete",
                train_rows=len(l4.train_rows),
                infer_rows=len(l4.infer_rows),
            )

        # L4 consumes the measurements directly. L3 can predict and compare in one pass.
        if cfg.stages.l3_roofline.enabled:
            from bench.roofline import run_l3_roofline

            phase = "closed_loop" if l4 is not None else "prediction"
            _start_stage("L3_roofline", phase=phase)
            l3, findings = run_l3_roofline(cfg, model_spec, l0, l1, l2, l4)
            anomalies.extend(findings)
            _log_event("L3_roofline", "stage_complete", phase=phase)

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

    usage = sampler.stage_cpu_usage
    if l0.gpus:
        anomalies.extend(_host_load_findings(usage))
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
        resolved_config=cfg.model_dump(mode="json"),
        fingerprint=l0.fingerprint,
        preflight_warnings=l0.autoscale_notes,
    )
    bundle = BenchmarkRunBundle(
        manifest=manifest,
        l0=l0,
        l1=l1,
        l2=l2,
        l3=l3,
        l4=l4,
        telemetry=sampler.samples,
        stage_cpu_usage=usage,
        anomalies=deduped_anomalies,
        digest=AgentDigest(
            run_id=run_id,
            status=status,
            exit_code=exit_code,
            duration_seconds=round(duration_s, 3),
            scratch_cleaned=scratch_cleaned,
            residual_scratch_bytes=residual_bytes,
        ),
    )

    _log_event(
        "reporting",
        "export_bundle",
        scratch_cleaned=scratch_cleaned,
        residual_scratch_bytes=residual_bytes,
        exit_code=exit_code,
    )
    run_dir = export_run_bundle(bundle, cfg.output_dir, events=events)

    if not json_mode and console is not None:
        render_run_dashboard(bundle, run_dir=run_dir, console=console)

    return bundle, run_dir
