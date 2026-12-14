"""Artifact bundle exporter (`summary.md`, `report.html`, JSONs, Parquet, `runs/latest`)."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from bench.core.models import (
    AgentDigest,
    Anomaly,
    BenchmarkRunBundle,
    L0ProbeResult,
    L1MicroResult,
    L2OpResult,
    L3RooflineResult,
    L4LLMResult,
    RunStatus,
    TelemetrySample,
    TimingSummary,
)
from bench.reporting.html_report import generate_html_report
from bench.reporting.markdown_report import generate_markdown_report

MAX_AGENT_DIGEST_BYTES = 4096


def build_headline_kpis(
    *,
    l1: L1MicroResult | None,
    l2: L2OpResult | None,
    l3: L3RooflineResult | None,
    l4: L4LLMResult | None,
) -> dict[str, Any]:
    """Extract compact, high-signal KPIs across L1->L4 for `agent_digest.json`."""
    kpis: dict[str, Any] = {}
    if l1 is not None:
        if l1.cpu.stream_triad_gbps:
            kpis["cpu_stream_triad_gbps"] = round(l1.cpu.stream_triad_gbps, 2)
        if l1.gpu is not None:
            kpis["gpu_hbm_triad_gbps"] = round(l1.gpu.hbm_triad_gbps, 2)
            kpis["gpu_mamf_tflops"] = {k: round(v, 2) for k, v in l1.gpu.mamf_tflops.items()}
        if l1.interconnect is not None:
            ic_summary: dict[str, Any] = {
                "fabric": l1.interconnect.fabric_type,
                "h2d_gbps": round(l1.interconnect.host_to_device_pinned_gbps, 2),
                "d2h_gbps": round(l1.interconnect.device_to_host_pinned_gbps, 2),
            }
            if l1.interconnect.p2p_bidir_median_gbps is not None:
                ic_summary["p2p_bidir_gbps"] = round(l1.interconnect.p2p_bidir_median_gbps, 2)
            kpis["interconnect"] = ic_summary
        if l1.collectives is not None and l1.collectives.rows:
            kpis["collectives_busbw_gbps"] = {
                f"{r.collective}_{r.size_bytes}": round(r.busbw_gbps, 2)
                for r in l1.collectives.rows[:5]
            }
        if l1.filesystems:
            kpis["storage_cold_vs_warm_read_gbps"] = {
                fs.mountpoint: {
                    "cold": round(fs.seq_read_4m_cold_gbps, 2)
                    if fs.seq_read_4m_cold_gbps is not None
                    else None,
                    "warm": round(fs.seq_read_4m_warm_gbps, 2),
                    "fsync_write": round(fs.seq_write_4m_buffered_fsync_gbps, 2),
                    "meta_create_fps": round(fs.meta_create_files_per_s, 0),
                }
                for fs in l1.filesystems[:4]
            }
    if l2 is not None and l2.comm_overlaps:
        kpis["l2_overlap_pct"] = {
            ov.label[:28]: round(ov.overlap_efficiency_pct, 1) for ov in l2.comm_overlaps[:3]
        }
    if l4 is not None:
        if l4.train_rows:
            best_tr = max(l4.train_rows, key=lambda r: r.tokens_per_sec_node)
            # Legacy "peak" keys denote the best observation, not proof of saturation.
            kpis["qwen3_train_peak"] = {
                "scope": "best_observed",
                "micro_batch_size": best_tr.micro_batch_size,
                "seq_len": best_tr.seq_len,
                "grad_accum_steps": best_tr.grad_accum_steps,
                "checkpointed": best_tr.checkpointed,
                "cv_pct": round(best_tr.timing.cv_pct, 2),
                "adaptive": best_tr.adaptive,
                "mode": best_tr.parallel_mode,
                "world_size": best_tr.world_size,
                "dtype": best_tr.dtype,
                "tok_s_gpu": round(best_tr.tokens_per_sec_per_gpu, 1),
                "tok_s_node": round(best_tr.tokens_per_sec_node, 1),
                "emp_mfu_pct": round(best_tr.empirical_mfu_pct, 2)
                if best_tr.empirical_mfu_pct is not None
                else None,
                "weak_scale_pct": round(best_tr.weak_scaling_efficiency_pct, 2)
                if best_tr.weak_scaling_efficiency_pct is not None
                else None,
            }
        if l4.infer_rows:
            prefills = [r for r in l4.infer_rows if r.phase == "prefill" and not r.adaptive]
            decodes = [r for r in l4.infer_rows if r.phase == "decode"]
            infer_kpi: dict[str, Any] = {}
            if prefills:
                pf = max(prefills, key=lambda r: (r.seq_or_context_len, r.batch_size))
                infer_kpi["prefill_batch_size"] = pf.batch_size
                infer_kpi["prefill_dtype"] = pf.dtype
                infer_kpi["prefill_seq_len"] = pf.seq_or_context_len
                infer_kpi["prefill_adaptive"] = pf.adaptive
                infer_kpi["prefill_ttft_ms"] = round(pf.ttft_p50_ms or pf.timing.p50_ms, 2)
            if decodes:
                best_dec = max(decodes, key=lambda r: r.tokens_per_sec_node)
                infer_kpi["decode_peak_scope"] = "best_observed"
                infer_kpi["decode_batch_size"] = best_dec.batch_size
                infer_kpi["decode_dtype"] = best_dec.dtype
                infer_kpi["decode_context"] = best_dec.seq_or_context_len
                infer_kpi["decode_cv_pct"] = round(best_dec.timing.cv_pct, 2)
                infer_kpi["decode_adaptive"] = best_dec.adaptive
                infer_kpi["decode_peak_node_tok_s"] = round(best_dec.tokens_per_sec_node, 1)
                infer_kpi["decode_tpot_ms"] = round(
                    best_dec.tpot_p50_ms or best_dec.timing.p50_ms, 3
                )
                if best_dec.empirical_bwu_pct is not None:
                    infer_kpi["decode_emp_bwu_pct"] = round(best_dec.empirical_bwu_pct, 1)
            kpis["qwen3_infer"] = infer_kpi
    if l3 is not None and l3.waterfalls:
        _, wf = next(iter(l3.waterfalls.items()))
        kpis["waterfall_l4_ms"] = round(wf.l4_measured_ms, 2)
        kpis["waterfall_l3_residual_pct"] = round(wf.l3_to_l4_residual_pct, 2)
    return kpis


def build_discovered_hardware_summary(l0: L0ProbeResult) -> dict[str, Any]:
    hw: dict[str, Any] = {
        "backend": l0.backend,
        "cpu": l0.cpu.brand,
        "sockets": l0.cpu.sockets,
        "cores": l0.cpu.physical_cores,
        "gpu_count": len(l0.gpus),
    }
    if l0.gpus:
        g0 = l0.gpus[0]
        hw["gpu_model"] = g0.name
        hw["gpu_arch"] = g0.arch_code
        hw["sm_or_cu"] = g0.active_sm_cu_count or g0.reported_sm_cu_count
        hw["vram_gb"] = round(g0.vram_total_bytes / 1e9, 1)
    return hw


def _serialize_compact_agent_digest(digest: AgentDigest) -> str:
    """Serialize `AgentDigest` while strictly enforcing `< 4096` bytes for LLM context windows."""
    candidate = digest
    raw = json.dumps(candidate.model_dump(mode="json"), indent=2)
    if len(raw.encode("utf-8")) < MAX_AGENT_DIGEST_BYTES:
        return raw

    # Trim anomaly strings and count if unusually large while preserving full data in results.json
    trimmed_anomalies = [
        Anomaly(
            code=a.code,
            severity=a.severity,
            target=a.target[:40],
            detail=a.detail[:110],
            remediation=a.remediation[:110],
        )
        for a in sorted(
            digest.anomalies, key=lambda a: ("critical", "warning", "info").index(a.severity)
        )[:5]
    ]
    candidate = digest.model_copy(update={"anomalies": trimmed_anomalies})
    raw = json.dumps(candidate.model_dump(mode="json"), separators=(",", ":"))
    if len(raw.encode("utf-8")) < MAX_AGENT_DIGEST_BYTES:
        return raw

    minimal = candidate.model_copy(update={"anomalies": trimmed_anomalies[:2]})
    return json.dumps(minimal.model_dump(mode="json"), separators=(",", ":"))


def _timing_columns(timing: TimingSummary) -> dict[str, float | int]:
    return {
        "samples": timing.iters,
        "measured_ms": timing.measured_ms,
        "p50_ms": timing.p50_ms,
        "p99_ms": timing.p99_ms,
        "max_ms": timing.max_ms,
        "cv_pct": timing.cv_pct,
    }


def _write_metrics_parquet(bundle: BenchmarkRunBundle, path: Path) -> None:
    rows: list[dict[str, Any]] = []
    run_id = bundle.manifest.run_id

    if bundle.l1 is not None:
        if bundle.l1.cpu.stream_triad_gbps:
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L1",
                    "category": "cpu_memory",
                    "name": "stream_triad",
                    "dtype": "fp64",
                    "throughput": bundle.l1.cpu.stream_triad_gbps,
                    "unit": "GB/s",
                }
            )
        if bundle.l1.gpu is not None:
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L1",
                    "category": "gpu_memory",
                    "name": "hbm_triad",
                    "dtype": "fp32",
                    "p50_ms": None,
                    "p99_ms": None,
                    "throughput": float(bundle.l1.gpu.hbm_triad_gbps),
                    "unit": "GB/s",
                    "efficiency_pct": None,
                }
            )
            for dt, tf in bundle.l1.gpu.mamf_tflops.items():
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "L1",
                        "category": "gpu_mamf",
                        "name": f"mamf_{dt}",
                        "dtype": dt,
                        "p50_ms": None,
                        "p99_ms": None,
                        "throughput": float(tf),
                        "unit": "TFLOPS",
                        "efficiency_pct": None,
                    }
                )
        if bundle.l1.collectives is not None:
            for cr in bundle.l1.collectives.rows:
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "L1",
                        "category": "collective",
                        "name": f"{cr.collective}_{cr.size_bytes}",
                        "dtype": "bf16",
                        "tool_time_ms": cr.tool_time_us / 1000
                        if cr.tool_time_us is not None
                        else None,
                        "p50_ms": cr.latency_p50_us / 1000
                        if cr.latency_p50_us is not None
                        else None,
                        "p99_ms": float(cr.latency_p99_us) / 1000.0
                        if cr.latency_p99_us is not None
                        else None,
                        "throughput": float(cr.busbw_gbps),
                        "unit": "GB/s",
                        "efficiency_pct": None,
                    }
                )
        for fs in bundle.l1.filesystems:
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L1",
                    "category": "filesystem_cold_read",
                    "name": fs.mountpoint,
                    "dtype": fs.fstype,
                    "p50_ms": None,
                    "p99_ms": None,
                    "throughput": float(fs.seq_read_4m_cold_gbps or 0.0),
                    "unit": "GB/s",
                    "efficiency_pct": None,
                }
            )
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L1",
                    "category": "filesystem_warm_read",
                    "name": fs.mountpoint,
                    "dtype": fs.fstype,
                    "p50_ms": None,
                    "p99_ms": None,
                    "throughput": float(fs.seq_read_4m_warm_gbps),
                    "unit": "GB/s",
                    "efficiency_pct": None,
                }
            )

    if bundle.l2 is not None:
        for op in bundle.l2.ops:
            show_tflops = (
                op.category in {"gemm", "attention", "loss"} or op.arithmetic_intensity >= 16.0
            )
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L2",
                    "category": op.category,
                    "name": f"{op.op_name}[{op.shape_desc}]",
                    "dtype": op.dtype,
                    **_timing_columns(op.timing),
                    "throughput": float(op.achieved_tflops if show_tflops else op.achieved_gbps),
                    "unit": "TFLOPS" if show_tflops else "GB/s",
                    "efficiency_pct": float(op.kernel_efficiency_pct)
                    if op.kernel_efficiency_pct is not None
                    else None,
                }
            )

    if bundle.l4 is not None:
        for tr in bundle.l4.train_rows:
            wf = bundle.l3.waterfalls.get(tr.regime_key) if bundle.l3 else None
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L4",
                    "category": f"train_{tr.parallel_mode}",
                    "name": f"B{tr.micro_batch_size}_S{tr.seq_len}_ga{tr.grad_accum_steps}_w{tr.world_size}",
                    "dtype": tr.dtype,
                    "adaptive": tr.adaptive,
                    "checkpointed": tr.checkpointed,
                    **_timing_columns(tr.timing),
                    "predicted_ms": wf.l3_predicted_ms if wf else None,
                    "prediction_error_pct": wf.l3_to_l4_residual_pct if wf else None,
                    "peak_allocated_bytes": tr.peak_allocated_bytes,
                    "throughput": float(tr.tokens_per_sec_node),
                    "unit": "tok/s",
                    "efficiency_pct": tr.empirical_mfu_pct,
                }
            )
        for ir in bundle.l4.infer_rows:
            prediction = bundle.l3.match_inference(ir) if bundle.l3 else None
            eff = ir.empirical_mfu_pct if ir.phase == "prefill" else ir.empirical_bwu_pct
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "L4",
                    "category": f"infer_{ir.phase}",
                    "name": f"B{ir.batch_size}_S{ir.seq_or_context_len}",
                    "dtype": ir.dtype,
                    "adaptive": ir.adaptive,
                    **_timing_columns(ir.timing),
                    "predicted_ms": prediction.predicted_ms if prediction else None,
                    "prediction_error_pct": (
                        prediction.error_pct(ir.timing.p50_ms)
                        if prediction and ir.timing.p50_ms > 0
                        else None
                    ),
                    "uses_l2_projections": prediction.uses_l2_projections if prediction else None,
                    "cuda_graph_enabled": ir.cuda_graph_enabled,
                    "gen_tokens": ir.gen_tokens,
                    "logits_to_keep": ir.logits_to_keep,
                    "kv_dtype": ir.kv_dtype,
                    "peak_allocated_bytes": ir.peak_allocated_bytes,
                    "throughput": float(ir.tokens_per_sec_node),
                    "unit": "tok/s",
                    "efficiency_pct": float(eff) if eff is not None else None,
                }
            )

    schema = pa.schema(
        [
            ("run_id", pa.string()),
            ("stage", pa.string()),
            ("category", pa.string()),
            ("name", pa.string()),
            ("dtype", pa.string()),
            ("tool_time_ms", pa.float64()),
            ("p50_ms", pa.float64()),
            ("p99_ms", pa.float64()),
            ("throughput", pa.float64()),
            ("unit", pa.string()),
            ("efficiency_pct", pa.float64()),
            ("adaptive", pa.bool_()),
            ("checkpointed", pa.bool_()),
            ("predicted_ms", pa.float64()),
            ("prediction_error_pct", pa.float64()),
            ("uses_l2_projections", pa.bool_()),
            ("cuda_graph_enabled", pa.bool_()),
            ("gen_tokens", pa.int64()),
            ("logits_to_keep", pa.int64()),
            ("kv_dtype", pa.string()),
            ("cv_pct", pa.float64()),
            ("samples", pa.int64()),
            ("measured_ms", pa.float64()),
            ("max_ms", pa.float64()),
            ("peak_allocated_bytes", pa.int64()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)


def _write_telemetry_parquet(samples: Sequence[TelemetrySample], path: Path) -> None:
    schema = pa.schema(
        [
            ("timestamp_s", pa.float64()),
            ("device_index", pa.int32()),
            ("stage", pa.string()),
            ("sm_clock_mhz", pa.float64()),
            ("mem_clock_mhz", pa.float64()),
            ("power_watts", pa.float64()),
            ("temp_c", pa.float64()),
            ("mem_temp_c", pa.float64()),
            ("util_pct", pa.float64()),
            ("throttle_reasons", pa.int64()),
            ("ecc_uncorrected", pa.int32()),
            ("cpu_util_pct", pa.float64()),
        ]
    )
    pylist = [s.model_dump(mode="python") for s in samples]
    table = pa.Table.from_pylist(pylist, schema=schema)
    pq.write_table(table, path)


def _update_latest_symlink(output_dir: Path, run_dir: Path) -> None:
    latest = output_dir / "latest"
    tmp_link = output_dir / f".latest_tmp_{os.getpid()}"
    try:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(run_dir.name)
        os.replace(tmp_link, latest)
    except OSError:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink(missing_ok=True)


def export_run_bundle(
    bundle: BenchmarkRunBundle,
    output_dir: Path | str,
    *,
    events: Sequence[dict[str, Any]] = (),
) -> Path:
    """Write all 8 canonical run artifacts into `output_dir / run_id` and update `runs/latest`."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / bundle.manifest.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    artifact_map = {
        "summary_md": str(run_dir / "summary.md"),
        "report_html": str(run_dir / "report.html"),
        "agent_digest_json": str(run_dir / "agent_digest.json"),
        "results_json": str(run_dir / "results.json"),
        "manifest_json": str(run_dir / "manifest.json"),
        "metrics_parquet": str(run_dir / "metrics.parquet"),
        "telemetry_parquet": str(run_dir / "telemetry.parquet"),
    }
    bundle.digest.artifacts = artifact_map

    (run_dir / "summary.md").write_text(generate_markdown_report(bundle), encoding="utf-8")
    (run_dir / "report.html").write_text(generate_html_report(bundle), encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(bundle.manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "results.json").write_text(
        json.dumps(bundle.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "agent_digest.json").write_text(
        _serialize_compact_agent_digest(bundle.digest) + "\n",
        encoding="utf-8",
    )

    _write_metrics_parquet(bundle, run_dir / "metrics.parquet")
    _write_telemetry_parquet(bundle.telemetry, run_dir / "telemetry.parquet")

    events_lines = [json.dumps(ev, sort_keys=True) for ev in events]
    if not events_lines:
        events_lines.append(
            json.dumps(
                {
                    "event": "bundle_exported",
                    "run_id": bundle.manifest.run_id,
                    "status": bundle.digest.status,
                    "scratch_cleaned": bundle.digest.scratch_cleaned,
                    "residual_scratch_bytes": bundle.digest.residual_scratch_bytes,
                },
                sort_keys=True,
            )
        )
    (run_dir / "events.jsonl").write_text("\n".join(events_lines) + "\n", encoding="utf-8")

    _update_latest_symlink(out_root, run_dir)
    return run_dir


def make_agent_digest(
    *,
    run_id: str,
    status: RunStatus,
    exit_code: int,
    duration_seconds: float,
    scratch_cleaned: bool,
    residual_scratch_bytes: int,
    l0: L0ProbeResult,
    l1: L1MicroResult | None,
    l2: L2OpResult | None,
    l3: L3RooflineResult | None,
    l4: L4LLMResult | None,
    anomalies: list[Anomaly],
) -> AgentDigest:
    """Assemble a canonical `AgentDigest` from completed stage outputs."""
    return AgentDigest(
        run_id=run_id,
        status=status,
        exit_code=exit_code,
        duration_seconds=round(duration_seconds, 3),
        scratch_cleaned=scratch_cleaned,
        residual_scratch_bytes=residual_scratch_bytes,
        discovered_hardware=build_discovered_hardware_summary(l0),
        headline_kpis=build_headline_kpis(l1=l1, l2=l2, l3=l3, l4=l4),
        anomalies=anomalies,
    )
