"""Run-vs-Run and Run-vs-Reference-Catalog comparison engine (`bench compare`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from io import StringIO
from pathlib import Path
from typing import Literal

from pydantic import Field
from rich.console import Console
from rich.table import Table

from bench.config.schemas import ReferenceCardSpec
from bench.core.models import (
    BenchmarkRunBundle,
    L1MicroResult,
    L4LLMResult,
    ResultModel,
    TrainRow,
    training_step,
    unique_by,
)
from bench.reporting.metrics import cpu_triad_gbps


class MetricDiffRow(ResultModel):
    metric: str
    unit: str
    value_a: float
    value_b: float
    ratio_a_over_b: float
    delta_pct: float


class EnvDriftItem(ResultModel):
    field: str
    value_a: str
    value_b: str


class ComparisonResult(ResultModel):
    mode: Literal["run_vs_run", "run_vs_ref"]
    label_a: str
    label_b: str
    has_env_drift: bool = False
    env_drifts: list[EnvDriftItem] = Field(default_factory=list)
    metrics: list[MetricDiffRow] = Field(default_factory=list)


def load_run_bundle(path_or_dir: Path | str) -> BenchmarkRunBundle:
    """Load `BenchmarkRunBundle` from a run directory (`runs/<id>/`) or `results.json` file."""
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "results.json"
    if not p.is_file():
        raise FileNotFoundError(f"Benchmark results.json not found at {p}")
    return BenchmarkRunBundle.model_validate_json(p.read_text(encoding="utf-8"))


def _add_diff(
    rows: list[MetricDiffRow],
    metric: str,
    unit: str,
    val_a: float | None,
    val_b: float | None,
) -> None:
    if val_a is None or val_b is None or val_b == 0.0:
        return
    ratio = val_a / val_b
    delta_pct = (ratio - 1.0) * 100.0
    rows.append(
        MetricDiffRow(
            metric=metric,
            unit=unit,
            value_a=round(val_a, 3),
            value_b=round(val_b, 3),
            ratio_a_over_b=round(ratio, 4),
            delta_pct=round(delta_pct, 2),
        )
    )


def _matched[T, K](a: list[T], b: list[T], key: Callable[[T], K]) -> Iterator[tuple[T, T]]:
    """Pair unique observations in target order before formatting their labels."""
    baseline = unique_by(b, key)
    for k, row in unique_by(a, key).items():
        if k in baseline:
            yield row, baseline[k]


def _compare_l1(rows: list[MetricDiffRow], a: L1MicroResult, b: L1MicroResult) -> None:
    _add_diff(rows, "L1 CPU STREAM Triad", "GB/s", cpu_triad_gbps(a), cpu_triad_gbps(b))
    for dt, tf in a.cpu.compute_tflops.items():
        _add_diff(rows, f"L1 CPU Matmul ({dt.upper()})", "TFLOPS", tf, b.cpu.compute_tflops.get(dt))
    if a.gpu and b.gpu:
        _add_diff(
            rows, "L1 GPU BabelStream Triad", "GB/s", a.gpu.hbm_triad_gbps, b.gpu.hbm_triad_gbps
        )
        for dt, tf in a.gpu.mamf_tflops.items():
            label = f"L1 GPU MAMF ({dt.upper()}, best observed)"
            _add_diff(rows, label, "TFLOPS", tf, b.gpu.mamf_tflops.get(dt))
        for dt, sweep in a.gpu.mamf_sweeps.items():
            other = b.gpu.mamf_sweeps.get(dt)
            if other is None:
                continue
            for sample, ref in _matched(sweep.samples, other.samples, lambda r: r.shape):
                m, n, k = sample.shape
                _add_diff(
                    rows, f"L1 GPU {dt.upper()} M{m} N{n} K{k}", "TFLOPS", sample.tflops, ref.tflops
                )
    if a.interconnect and b.interconnect:
        x, y = a.interconnect, b.interconnect
        for label, va, vb in (
            ("PCIe Pinned H2D", x.host_to_device_pinned_gbps, y.host_to_device_pinned_gbps),
            ("PCIe Pinned D2H", x.device_to_host_pinned_gbps, y.device_to_host_pinned_gbps),
            ("Inter-GPU P2P Bidir", x.p2p_bidir_median_gbps, y.p2p_bidir_median_gbps),
        ):
            _add_diff(rows, f"L1 {label}", "GB/s", va, vb)
    if a.collectives and b.collectives:
        for cr, base in _matched(
            a.collectives.rows, b.collectives.rows, lambda r: (r.collective, r.ranks, r.size_bytes)
        ):
            label = f"L1 {cr.collective} ({cr.ranks} ranks, {cr.size_bytes} B) busbw"
            _add_diff(rows, label, "GB/s", cr.busbw_gbps, base.busbw_gbps)


def _sequential_io(run: BenchmarkRunBundle) -> tuple[int, int] | None:
    stages = run.manifest.resolved_config.get("stages", {})
    fs = stages.get("l1_micro", {}).get("filesystem", {})
    if "seq_block_size_kb" not in fs or "seq_file_size_mb" not in fs:
        return None
    return fs["seq_block_size_kb"], fs["seq_file_size_mb"]


def _compare_filesystems(rows: list[MetricDiffRow], a: L1MicroResult, b: L1MicroResult) -> None:
    for fs, base_fs in _matched(
        a.filesystems, b.filesystems, lambda r: (r.mountpoint, r.engine, r.scratch_bytes_tested)
    ):
        _add_diff(
            rows,
            f"L1 FS Cold Read ({fs.mountpoint})",
            "GB/s",
            fs.seq_read_4m_cold_gbps,
            base_fs.seq_read_4m_cold_gbps,
        )
        _add_diff(
            rows,
            f"L1 FS Write+fsync ({fs.mountpoint})",
            "GB/s",
            fs.seq_write_4m_buffered_fsync_gbps,
            base_fs.seq_write_4m_buffered_fsync_gbps,
        )


def _training_label(row: TrainRow) -> str:
    flags = " ".join(
        name
        for name, enabled in (
            ("compiled", row.compiled),
            ("compiled FP8 linear", row.fp8_linear_compiled),
            ("checkpointed", row.checkpointed),
            ("liger", row.liger_enabled),
            ("adaptive", row.adaptive),
        )
        if enabled
    )
    return f"L4 Train {row.regime_key} world={row.world_size} {flags}".rstrip()


def _compare_l4(rows: list[MetricDiffRow], a: L4LLMResult, b: L4LLMResult) -> None:
    if a.model_id != b.model_id:
        return
    for tr, train_base in _matched(
        a.train_rows,
        b.train_rows,
        lambda r: (
            r.model_id,
            training_step(r.dtype, r),
            r.parallel_mode,
            r.world_size,
            r.compiled,
            r.fp8_linear_compiled,
            r.adamw_impl,
            r.checkpointed,
            r.liger_enabled,
            r.adaptive,
        ),
    ):
        _add_diff(
            rows,
            _training_label(tr),
            "tok/s/GPU",
            tr.tokens_per_sec_per_gpu,
            train_base.tokens_per_sec_per_gpu,
        )
    for ir, infer_base in _matched(
        a.infer_rows,
        b.infer_rows,
        lambda r: (r.model_id, r.dtype, r.point, r.parallelism, r.adaptive),
    ):
        label = (
            f"L4 Infer {ir.phase} {ir.dtype.upper()} B{ir.batch_size}xS{ir.seq_or_context_len}"
            f" KV={ir.kv_dtype} gen={ir.gen_tokens} keep={ir.logits_to_keep} TP={ir.tp_degree}"
            f" {'graph' if ir.cuda_graph_enabled else 'eager'} {'adaptive' if ir.adaptive else 'fixed'}"
        )
        if ir.world_size != 1 or ir.dp_replicas != 1:
            label += f" world={ir.world_size} DP={ir.dp_replicas}"
        _add_diff(
            rows, label, "tok/s/GPU", ir.tokens_per_sec_per_gpu, infer_base.tokens_per_sec_per_gpu
        )


def compare_runs(run_a: BenchmarkRunBundle, run_b: BenchmarkRunBundle) -> ComparisonResult:
    """Compare two `BenchmarkRunBundle` artifacts across both confounding env state and KPIs."""
    fp_a = run_a.l0.fingerprint
    fp_b = run_b.l0.fingerprint
    env_checks = [
        ("backend", run_a.l0.backend, run_b.l0.backend),
        ("cpu_brand", run_a.l0.cpu.brand, run_b.l0.cpu.brand),
        ("gpu_count", str(len(run_a.l0.gpus)), str(len(run_b.l0.gpus))),
        (
            "gpu_model",
            run_a.l0.gpus[0].name if run_a.l0.gpus else "none",
            run_b.l0.gpus[0].name if run_b.l0.gpus else "none",
        ),
        ("kernel_version", fp_a.kernel_version, fp_b.kernel_version),
        ("cpu_governor", fp_a.cpu_governor or "n/a", fp_b.cpu_governor or "n/a"),
        ("nps_mode", fp_a.nps_mode or "n/a", fp_b.nps_mode or "n/a"),
        ("numa_balancing", str(fp_a.numa_balancing), str(fp_b.numa_balancing)),
        ("thp_enabled", fp_a.thp_enabled or "n/a", fp_b.thp_enabled or "n/a"),
        ("gpu_driver_version", fp_a.gpu_driver_version or "n/a", fp_b.gpu_driver_version or "n/a"),
        ("torch_version", fp_a.torch_version or "n/a", fp_b.torch_version or "n/a"),
        ("triton_version", fp_a.triton_version or "n/a", fp_b.triton_version or "n/a"),
    ]
    drifts = [EnvDriftItem(field=k, value_a=va, value_b=vb) for k, va, vb in env_checks if va != vb]

    rows: list[MetricDiffRow] = []
    if run_a.l1 and run_b.l1:
        _compare_l1(rows, run_a.l1, run_b.l1)
        if (io := _sequential_io(run_a)) and io == _sequential_io(run_b):
            _compare_filesystems(rows, run_a.l1, run_b.l1)
    if run_a.l4 and run_b.l4:
        _compare_l4(rows, run_a.l4, run_b.l4)

    return ComparisonResult(
        mode="run_vs_run",
        label_a=run_a.manifest.run_id,
        label_b=run_b.manifest.run_id,
        has_env_drift=bool(drifts),
        env_drifts=drifts,
        metrics=rows,
    )


def compare_run_to_reference(run: BenchmarkRunBundle, ref: ReferenceCardSpec) -> ComparisonResult:
    """Overlay an empirical `BenchmarkRunBundle` against an optional `ReferenceCardSpec`."""
    rows: list[MetricDiffRow] = []
    if ref.device_kind == "gpu":
        if run.l0.gpus:
            g0 = run.l0.gpus[0]
            _add_diff(
                rows,
                "Active SM / CU Count",
                "units",
                float(g0.active_sm_cu_count or g0.reported_sm_cu_count),
                float(ref.sm_or_cu_count),
            )
            _add_diff(
                rows,
                "VRAM Capacity (per GPU)",
                "GB",
                g0.vram_total_bytes / 1e9,
                ref.memory_capacity_gb,
            )
        if run.l1 is not None and run.l1.gpu is not None:
            _add_diff(
                rows,
                "GPU BabelStream Triad vs. Ref Spec BW",
                "GB/s",
                run.l1.gpu.hbm_triad_gbps,
                ref.memory_bw_gbps,
            )
            for dt, emp_tf in run.l1.gpu.mamf_tflops.items():
                if dt in ref.dense_tflops:
                    _add_diff(
                        rows,
                        f"GPU {dt.upper()} MAMF vs. Ref Dense Peak",
                        "TFLOPS",
                        emp_tf,
                        ref.dense_tflops[dt],
                    )
        if (
            run.l1 is not None
            and run.l1.interconnect is not None
            and run.l1.interconnect.p2p_bidir_median_gbps is not None
            and ref.scale_up_bidir_bw_gbps
        ):
            _add_diff(
                rows,
                "Inter-GPU P2P Bidir vs. Ref Fabric Peak",
                "GB/s",
                run.l1.interconnect.p2p_bidir_median_gbps,
                ref.scale_up_bidir_bw_gbps,
            )
        if run.l4 is not None:
            for tr in run.l4.train_rows:
                if tr.dtype in ref.dense_tflops:
                    _add_diff(
                        rows,
                        f"{_training_label(tr)} vs. Ref Dense Peak",
                        "TFLOPS",
                        tr.achieved_tflops_per_gpu,
                        ref.dense_tflops[tr.dtype],
                    )
    else:
        # CPU reference card comparison (normalize per-socket reference by socket count)
        sock = max(1, run.l0.cpu.sockets)
        _add_diff(
            rows,
            "Physical CPU Cores",
            "cores",
            float(run.l0.cpu.physical_cores),
            float(ref.sm_or_cu_count * sock),
        )
        if run.l1 is not None:
            _add_diff(
                rows,
                "CPU STREAM Triad vs. Ref DDR Peak",
                "GB/s",
                cpu_triad_gbps(run.l1),
                ref.memory_bw_gbps * sock,
            )
            for dt, emp_tf in run.l1.cpu.compute_tflops.items():
                if dt in ref.dense_tflops:
                    _add_diff(
                        rows,
                        f"CPU {dt.upper()} Matmul vs. Ref Peak",
                        "TFLOPS",
                        emp_tf,
                        ref.dense_tflops[dt] * sock,
                    )

    return ComparisonResult(
        mode="run_vs_ref",
        label_a=run.manifest.run_id,
        label_b=f"ref:{ref.ref_id} ({ref.display_name})",
        has_env_drift=False,
        env_drifts=[],
        metrics=rows,
    )


def render_comparison_terminal(
    comp: ComparisonResult,
    *,
    console: Console | None = None,
) -> str:
    """Render a Rich comparison table for `bench compare`."""
    buf = StringIO()
    rec = Console(file=buf, width=112, force_terminal=False, color_system=None)
    targets = [rec] + ([console] if console is not None else [])

    if comp.env_drifts:
        drift_tbl = Table(
            title=f"Environment Fingerprint Drift ({len(comp.env_drifts)} differences)",
            expand=False,
        )
        drift_tbl.add_column("Field")
        drift_tbl.add_column(f"A: {comp.label_a}")
        drift_tbl.add_column(f"B: {comp.label_b}")
        for d in comp.env_drifts:
            drift_tbl.add_row(d.field, d.value_a, d.value_b)
        for c in targets:
            c.print(drift_tbl)

    tbl = Table(title=f"Benchmark Comparison: {comp.label_a} vs. {comp.label_b}", expand=False)
    tbl.add_column("Metric")
    tbl.add_column("A (Target)", justify="right")
    tbl.add_column("B (Baseline / Ref)", justify="right")
    tbl.add_column("A / B Ratio", justify="right")
    tbl.add_column("Delta %", justify="right")
    for m in comp.metrics:
        tbl.add_row(
            m.metric,
            f"{m.value_a:,.2f} {m.unit}",
            f"{m.value_b:,.2f} {m.unit}",
            f"{m.ratio_a_over_b:.3f}x",
            f"{m.delta_pct:+.2f}%",
        )
    for c in targets:
        c.print(tbl)
    return buf.getvalue()
