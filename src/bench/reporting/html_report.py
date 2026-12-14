"""Single-file 100% offline interactive HTML dashboard (`report.html`).

Every tab pairs interactive Plotly charts with complete HTML data tables so the report carries
the same information as `summary.md` and `results.json` without requiring hover interaction.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from bench.config import ModelSpec, load_model_spec
from bench.core.models import (
    BenchmarkRunBundle,
    FilesystemMountResult,
    InferRow,
    L1MicroResult,
    OpBenchRow,
    TrainRow,
    WaterfallBuckets,
)
from bench.reporting.markdown_report import (
    GEMM_HEADERS,
    GEMM_NOTE,
    REPORT_GLOSSARY,
    STEP_TIME_NOTE,
    batch_kind,
    batch_label,
    collective_latency,
    cpu_triad_gbps,
    gemm_rows,
    inference_prediction,
    operator_latency,
)
from bench.reporting.step_time import match_train_row, step_time_components

DTYPE_COLORS: dict[str, str] = {
    "bf16": "#2563eb",
    "fp16": "#0891b2",
    "fp8_e4m3": "#16a34a",
    "fp8_e5m2": "#65a30d",
    "mxfp8": "#ca8a04",
    "nvfp4": "#dc2626",
    "mxfp4": "#db2777",
    "tf32": "#9333ea",
    "fp32": "#ea580c",
    "fp64": "#475569",
}
FALLBACK_COLOR = "#64748b"

# Operator category -> (legend label, marker symbol).
CATEGORY_STYLE: dict[str, tuple[str, str]] = {
    "gemm": ("GEMM", "circle"),
    "attention": ("Attention", "diamond"),
    "norm_act_rope": ("Norm/Act/Loss/Optim", "square"),
    "loss": ("Norm/Act/Loss/Optim", "square"),
    "optimizer": ("Norm/Act/Loss/Optim", "square"),
}

PLOT_CONFIG = {"displaylogo": False, "responsive": True}
_LADDER_RE = re.compile(r"^(\d+(?:\.\d+)?)(KB|MB|GB)", re.IGNORECASE)
_LADDER_UNITS = {"KB": 1024, "MB": 1024**2, "GB": 1024**3}


class _Raw(str):
    """Trusted HTML fragment that is inserted into table cells without escaping."""


def _color(dtype: str) -> str:
    return DTYPE_COLORS.get(dtype, FALLBACK_COLOR)


def _fmt(val: float | None, spec: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:{spec}}{suffix}"


def _pct(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return num / den * 100.0


def _pct_bar(pct: float | None) -> _Raw:
    """Inline efficiency bar; the bar is clamped to 100% while the label shows the real value."""
    if pct is None:
        return _Raw("n/a")
    width = max(0.0, min(100.0, pct))
    color = "#16a34a" if pct >= 80.0 else ("#d97706" if pct >= 50.0 else "#dc2626")
    return _Raw(
        f'<div class="pbar"><span style="width:{width:.1f}%;background:{color}"></span></div>'
        f'<span class="pval">{pct:.1f}%</span>'
    )


def _table(table_id: str, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(
            f"<td>{c if isinstance(c, _Raw) else html.escape(str(c))}</td>" for c in row
        )
        body_rows.append(f"<tr>{cells}</tr>")
    body = "".join(body_rows) or f'<tr><td colspan="{len(headers)}">No data</td></tr>'
    return (
        f'<div class="tbl-wrap"><table id="{table_id}" class="tbl">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _section(title: str, body: str) -> str:
    return f'<div class="card"><h3>{html.escape(title)}</h3>{body}</div>'


def _fig_div(fig: go.Figure) -> str:
    return str(fig.to_html(full_html=False, include_plotlyjs=False, config=PLOT_CONFIG))


def _size_label(size_bytes: int) -> str:
    if size_bytes >= 500_000_000:
        return f"{size_bytes / 1e9:.2f} GB"
    if size_bytes >= 1024**2:
        return f"{size_bytes / 1024**2:.0f} MiB"
    return f"{size_bytes / 1024:.0f} KiB"


def _op_shows_tflops(op: OpBenchRow) -> bool:
    return op.category in {"gemm", "attention", "loss"} or op.arithmetic_intensity >= 16.0


def _op_throughput(op: OpBenchRow) -> str:
    if _op_shows_tflops(op):
        return f"{op.achieved_tflops:.2f} TFLOPS"
    return f"{op.achieved_gbps:.1f} GB/s"


def _model_spec(bundle: BenchmarkRunBundle) -> ModelSpec:
    return load_model_spec(str(bundle.manifest.resolved_config.get("model_id", "qwen3_1_7b")))


def infer_roofline_point(row: InferRow, spec: ModelSpec) -> tuple[float, float]:
    """Return `(arithmetic_intensity, achieved_tflops)` for an L4 prefill or decode step."""
    kv_tok = spec.kv_cache_bytes_per_token(row.kv_dtype)
    weights = spec.weight_bytes(row.dtype)
    if row.phase == "prefill":
        toks = row.batch_size * row.seq_or_context_len
        flops = toks * spec.fwd_flops_per_token(
            row.seq_or_context_len, logits_to_keep=row.logits_to_keep
        )
        bytes_moved: float = weights + toks * kv_tok
        t_ms = row.ttft_p50_ms or row.timing.p50_ms
    else:
        work, kv_reads = spec.decode_work_per_request(
            row.seq_or_context_len, row.gen_tokens, row.kv_dtype
        )
        flops = row.batch_size * work
        bytes_moved = weights + row.batch_size * kv_reads
        t_ms = row.tpot_p50_ms or row.timing.p50_ms
    return flops / bytes_moved, flops / (t_ms * 1e-3) / 1e12


def _infer_eff(row: InferRow) -> tuple[str, float | None]:
    if row.phase == "prefill":
        return "Emp-MFU", row.empirical_mfu_pct
    return "Emp-BWU", row.empirical_bwu_pct


def _train_label(row: TrainRow) -> str:
    mode = (
        "1-GPU"
        if row.parallel_mode == "single_gpu"
        else f"DP{row.world_size} {row.parallel_mode.upper()}"
    )
    return f"{mode} {row.dtype.upper()} B{row.micro_batch_size}·S{row.seq_len}·ga{row.grad_accum_steps} ({batch_kind(row)})"


def _parse_ladder(ladder: dict[str, float]) -> list[tuple[int, float, str]]:
    points = []
    for key, ns in ladder.items():
        m = _LADDER_RE.match(key)
        if m:
            size = int(float(m.group(1)) * _LADDER_UNITS[m.group(2).upper()])
            # The probe's HBM suffix denotes a large working set, not a detected memory type.
            points.append((size, ns, re.sub(r"_HBM.*$", "_VRAM", key)))
    return sorted(points)


def _primary_fs(fss: Sequence[FilesystemMountResult]) -> FilesystemMountResult | None:
    for fs in fss:
        if fs.seq_read_4m_cold_gbps is not None and not fs.is_ram_backed:
            return fs
    return fss[0] if fss else None


# ============================================================================
# Figures
# ============================================================================


def build_roofline_figure(bundle: BenchmarkRunBundle) -> go.Figure:
    """Log-log roofline with marker-only L2 operator points and L4 prefill/decode stars."""
    fig = go.Figure()
    ridges = bundle.l3.ridge_points if bundle.l3 is not None else []
    ops = bundle.l2.ops if bundle.l2 is not None else []
    spec = _model_spec(bundle)
    infer_rows = bundle.l4.infer_rows if bundle.l4 is not None else []
    infer_pts = [(r, *infer_roofline_point(r, spec)) for r in infer_rows]

    ai_vals = [op.arithmetic_intensity for op in ops if op.arithmetic_intensity > 0]
    ai_vals += [p[1] for p in infer_pts] + [rp.empirical_ridge_flop_per_byte for rp in ridges]
    tf_vals = [op.achieved_tflops for op in ops if op.achieved_tflops > 0]
    tf_vals += [p[2] for p in infer_pts]
    tf_vals += [rp.spec_peak_tflops or rp.empirical_mamf_tflops for rp in ridges]
    x_min = 10 ** math.floor(math.log10(min(ai_vals) / 2.0)) if ai_vals else 0.1
    x_max = 10 ** math.ceil(math.log10(max(ai_vals) * 3.0)) if ai_vals else 1e4
    y_min = 10 ** math.floor(math.log10(min(tf_vals) / 2.0)) if tf_vals else 0.1
    y_max = max(tf_vals) * 2.5 if tf_vals else 1e4
    ai_grid = np.logspace(math.log10(x_min), math.log10(x_max), 240)

    annotations = []
    for rp in ridges:
        color = _color(rp.dtype)
        dt = rp.dtype.upper()
        emp_y = np.minimum(rp.empirical_mamf_tflops, rp.empirical_bw_gbps * ai_grid / 1000.0)
        fig.add_trace(
            go.Scatter(
                x=ai_grid.tolist(),
                y=emp_y.tolist(),
                mode="lines",
                name=f"{dt} L1 measured ceiling",
                legendgroup=rp.dtype,
                line={"color": color, "width": 3},
                hovertemplate=f"{dt} L1 ceiling<br>AI %{{x:.1f}} FLOP/B<br>%{{y:.1f}} TFLOPS<extra></extra>",
            )
        )
        if rp.spec_peak_tflops and rp.spec_bw_gbps:
            spec_y = np.minimum(rp.spec_peak_tflops, rp.spec_bw_gbps * ai_grid / 1000.0)
            fig.add_trace(
                go.Scatter(
                    x=ai_grid.tolist(),
                    y=spec_y.tolist(),
                    mode="lines",
                    name=f"{dt} L0 datasheet ceiling",
                    legendgroup=rp.dtype,
                    line={"color": color, "width": 1.2, "dash": "dash"},
                    hovertemplate=f"{dt} L0 datasheet<br>AI %{{x:.1f}} FLOP/B<br>%{{y:.1f}} TFLOPS<extra></extra>",
                )
            )
        # Vertical dotted ridge line at the empirical AI* (drawn as a trace in data coordinates).
        fig.add_trace(
            go.Scatter(
                x=[rp.empirical_ridge_flop_per_byte, rp.empirical_ridge_flop_per_byte],
                y=[y_min, rp.empirical_mamf_tflops],
                mode="lines",
                legendgroup=rp.dtype,
                showlegend=False,
                hoverinfo="skip",
                line={"color": color, "width": 1, "dash": "dot"},
            )
        )
        # Log axes take annotation coordinates in log10 units.
        annotations.append(
            {
                "x": math.log10(x_max),
                "y": math.log10(rp.empirical_mamf_tflops),
                "xref": "x",
                "yref": "y",
                "xanchor": "right",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 10, "color": color},
                "text": f"{dt} L1 {rp.empirical_mamf_tflops:.0f} TF · AI*={rp.empirical_ridge_flop_per_byte:.0f}",
            }
        )

    groups: dict[tuple[str, str], list[OpBenchRow]] = {}
    for op in ops:
        groups.setdefault((op.dtype, op.category), []).append(op)
    merged: dict[tuple[str, str, str], list[OpBenchRow]] = {}
    for (dtype, category), members in groups.items():
        cat_label, symbol = CATEGORY_STYLE.get(category, (category, "square"))
        merged.setdefault((dtype, cat_label, symbol), []).extend(members)
    for (dtype, cat_label, symbol), members in merged.items():
        customdata = [
            [
                op.op_name,
                CATEGORY_STYLE.get(op.category, (op.category, ""))[0],
                op.dtype,
                op.shape_desc,
                op.arithmetic_intensity,
                op.achieved_tflops,
                op.achieved_gbps,
                op.timing.p50_ms,
                op.timing.p99_ms,
                _fmt(op.kernel_efficiency_pct, ".1f", "%"),
            ]
            for op in members
        ]
        fig.add_trace(
            go.Scatter(
                x=[max(op.arithmetic_intensity, x_min) for op in members],
                y=[max(op.achieved_tflops, y_min) for op in members],
                mode="markers",
                name=f"L2 {dtype.upper()} · {cat_label}",
                legendgroup=dtype,
                marker={
                    "size": 11 if symbol == "diamond" else 10,
                    "symbol": symbol,
                    "color": _color(dtype),
                    "line": {"color": "white", "width": 1.2},
                },
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Category: %{customdata[1]}<br>"
                    "Dtype: %{customdata[2]}<br>Shape: %{customdata[3]}<br>"
                    "AI: %{customdata[4]:.1f} FLOP/B<br>"
                    "Achieved: %{customdata[5]:.2f} TFLOPS · %{customdata[6]:.1f} GB/s<br>"
                    "p50 / p99: %{customdata[7]:.3f} / %{customdata[8]:.3f} ms<br>"
                    "Of L1 empirical bound: %{customdata[9]}<extra></extra>"
                ),
            )
        )

    star_groups: dict[tuple[str, str], list[tuple[InferRow, float, float]]] = {}
    for pt in infer_pts:
        star_groups.setdefault((pt[0].phase, pt[0].dtype), []).append(pt)
    for (phase, dtype), pts in star_groups.items():
        customdata = []
        for row, ai, tf in pts:
            eff_name, eff = _infer_eff(row)
            lat = row.ttft_p50_ms if phase == "prefill" else row.tpot_p50_ms
            customdata.append(
                [
                    f"{phase.capitalize()} B={row.batch_size} S={row.seq_or_context_len} ({batch_kind(row)})",
                    row.dtype,
                    ai,
                    tf,
                    lat or row.timing.p50_ms,
                    f"{eff_name} {_fmt(eff, '.1f', '%')}",
                ]
            )
        fig.add_trace(
            go.Scatter(
                x=[p[1] for p in pts],
                y=[p[2] for p in pts],
                mode="markers",
                name=f"L4 {phase.capitalize()} {dtype.upper()}",
                legendgroup=dtype,
                marker={
                    "size": 14,
                    "symbol": "star",
                    "color": _color(dtype),
                    "line": {"color": "white", "width": 1.2},
                },
                customdata=customdata,
                hovertemplate=(
                    "<b>L4 %{customdata[0]}</b><br>Dtype: %{customdata[1]}<br>"
                    "AI: %{customdata[2]:.1f} FLOP/B<br>Achieved: %{customdata[3]:.2f} TFLOPS<br>"
                    "Latency p50: %{customdata[4]:.2f} ms<br>%{customdata[5]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Empirical Roofline: Qwen3-1.7B Operators vs. Measured (L1) and Datasheet (L0) Ceilings"
        if ridges
        else "Qwen3-1.7B Throughput vs. Arithmetic Intensity (No Ridge Points)",
        xaxis={
            "title": "Arithmetic Intensity (FLOP / Byte)",
            "type": "log",
            "range": [math.log10(x_min), math.log10(x_max)],
        },
        yaxis={
            "title": "Throughput (TFLOPS)",
            "type": "log",
            "range": [math.log10(y_min), math.log10(y_max)],
        },
        annotations=annotations,
        hovermode="closest",
        legend={"font": {"size": 11}, "groupclick": "toggleitem"},
        template="plotly_white",
        height=620,
    )
    return fig


def build_step_time_figure(wf: WaterfallBuckets) -> go.Figure:
    """Self-explanatory step-time waterfall from the datasheet floor to the measured L4 step."""
    comps = step_time_components(wf)
    tot = max(wf.l4_measured_ms, 1e-9)
    measures, ys, texts = [], [], []
    running = 0.0
    peak, trough = 0.0, 0.0
    for comp in comps:
        share = comp.ms / tot * 100.0
        if comp.kind == "base":
            measures.append("absolute")
            ys.append(comp.ms)
            texts.append(f"{comp.ms:.1f} ms ({share:.1f}%)")
            running = comp.ms
        elif comp.kind == "delta":
            measures.append("relative")
            ys.append(comp.ms)
            texts.append(f"{comp.ms:+.1f} ms ({share:+.1f}%)")
            running += comp.ms
        else:
            measures.append("total")
            ys.append(0.0)
            texts.append(f"{comp.ms:.1f} ms (100.0%)")
            running = comp.ms
        peak = max(peak, running)
        trough = min(trough, running)
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=[c.label for c in comps],
            y=ys,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            connector={"line": {"color": "#94a3b8"}},
            increasing={"marker": {"color": "#ef4444"}},
            decreasing={"marker": {"color": "#22c55e"}},
            totals={"marker": {"color": "#2563eb"}},
            hovertemplate="%{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Where Does Training Step Time Go? (Theoretical Floor → Actual Step Latency)",
        yaxis={"title": "Step Time (ms)", "range": [trough * 1.2, peak * 1.2]},
        xaxis={"tickangle": -15},
        showlegend=False,
        template="plotly_white",
        height=540,
    )
    return fig


def build_training_figure(bundle: BenchmarkRunBundle) -> go.Figure:
    """Compare regimes, or show cross-stage efficiencies for a single measured MFU."""
    rows = bundle.l4.train_rows if bundle.l4 is not None else []
    mfu = [r.empirical_mfu_pct for r in rows]
    has_mfu = any(v is not None for v in mfu)
    if rows and (len(rows) >= 2 or not has_mfu):
        fig = make_subplots(specs=[[{"secondary_y": has_mfu}]])
        labels = [_train_label(r) for r in rows]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=[r.tokens_per_sec_per_gpu for r in rows],
                name="Tok/s/GPU",
                width=0.42,
                marker_color=[_color(r.dtype) for r in rows],
                text=[f"{r.tokens_per_sec_per_gpu:,.0f}" for r in rows],
                textposition="outside",
                cliponaxis=False,
            ),
            secondary_y=False,
        )
        title = "Qwen3-1.7B Training Throughput"
        if has_mfu:
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=mfu,
                    name="Empirical-MFU (%)",
                    mode="lines+markers",
                    marker={"size": 10, "color": "#0f172a"},
                    line={"color": "#0f172a", "dash": "dot"},
                ),
                secondary_y=True,
            )
            top = max(100.0, max(v for v in mfu if v is not None) * 1.1)
            fig.update_yaxes(title_text="Empirical-MFU (%)", range=[0, top], secondary_y=True)
            title += " and Empirical-MFU"
        peak = max(r.tokens_per_sec_per_gpu for r in rows)
        fig.update_yaxes(title_text="Tokens / sec / GPU", range=[0, peak * 1.2], secondary_y=False)
        fig.update_layout(
            title=f"{title} by Regime",
            xaxis_title="Training regime (mode, dtype, B, S, GA, batch selection)",
            template="plotly_white",
            height=440,
            legend={"orientation": "h", "yref": "container", "y": 0},
        )
        return fig

    entries: list[tuple[str, float]] = []
    l0, l1 = bundle.l0, bundle.l1
    if l1 is not None:
        if l1.gpu is not None and l0.gpus:
            v = _pct(l1.gpu.hbm_triad_gbps, l0.gpus[0].derived_mem_bw_spec_gbps)
            if v is not None:
                entries.append(("GPU BabelStream Triad (vs. L0 spec BW)", v))
        v = _pct(cpu_triad_gbps(l1), l0.cpu.derived_mem_bw_spec_gbps)
        if v is not None:
            entries.append(("CPU STREAM Triad (vs. L0 spec BW)", v))
    if bundle.l2 is not None:
        gemm_eff = [
            op.kernel_efficiency_pct
            for op in bundle.l2.ops
            if op.category == "gemm" and op.kernel_efficiency_pct is not None
        ]
        if gemm_eff:
            entries.append(("Best L2 GEMM (vs. L1 ceiling)", max(gemm_eff)))
    if mfu and mfu[0] is not None:
        entries.append(("L4 Training Empirical-MFU", mfu[0]))
    if bundle.l4 is not None:
        pf = [
            r.empirical_mfu_pct
            for r in bundle.l4.infer_rows
            if r.phase == "prefill" and r.empirical_mfu_pct is not None
        ]
        dc = [
            r.empirical_bwu_pct
            for r in bundle.l4.infer_rows
            if r.phase == "decode" and r.empirical_bwu_pct is not None
        ]
        if pf:
            entries.append(("L4 Prefill Empirical-MFU (best)", max(pf)))
        if dc:
            entries.append(("L4 Decode Empirical-BWU (best)", max(dc)))
    fig = go.Figure(
        go.Bar(
            x=[e[1] for e in entries],
            y=[e[0] for e in entries],
            orientation="h",
            marker_color=[
                "#16a34a" if e[1] >= 80 else ("#d97706" if e[1] >= 50 else "#dc2626")
                for e in entries
            ],
            text=[f"{e[1]:.1f}%" for e in entries],
            textposition="outside",
            cliponaxis=False,
        )
    )
    top = max([100.0] + [e[1] for e in entries]) * 1.12
    fig.update_layout(
        title="Cross-Stage Hardware Efficiency (% of Ceiling)",
        xaxis={"title": "% of ceiling", "range": [0, top]},
        yaxis={"autorange": "reversed"},
        template="plotly_white",
        height=max(320, 70 + 48 * len(entries)),
        margin={"l": 260},
    )
    return fig


def build_decode_pareto_figure(bundle: BenchmarkRunBundle) -> go.Figure:
    rows = [r for r in (bundle.l4.infer_rows if bundle.l4 else []) if r.phase == "decode"]
    fig = go.Figure()
    by_dt: dict[str, list[InferRow]] = {}
    for r in rows:
        by_dt.setdefault(r.dtype, []).append(r)
    for dt, members in by_dt.items():
        members = sorted(members, key=lambda r: r.tpot_p50_ms or r.timing.p50_ms)
        fig.add_trace(
            go.Scatter(
                x=[r.tpot_p50_ms or r.timing.p50_ms for r in members],
                y=[r.tokens_per_sec_node for r in members],
                mode="lines+markers",
                name=f"Decode {dt.upper()}",
                marker={"size": 10, "color": _color(dt)},
                line={"color": _color(dt)},
                customdata=[
                    [
                        r.batch_size,
                        r.seq_or_context_len,
                        _fmt(r.empirical_bwu_pct, ".1f", "%"),
                        batch_kind(r),
                    ]
                    for r in members
                ],
                hovertemplate=(
                    "B=%{customdata[0]} · ctx=%{customdata[1]} (%{customdata[3]})<br>TPOT %{x:.2f} ms<br>"
                    "%{y:,.0f} tok/s (node)<br>Emp-BWU %{customdata[2]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title="Qwen3-1.7B Decode Latency (TPOT) vs. Node Throughput",
        xaxis={"title": "TPOT p50 (ms / token)"},
        yaxis={"title": "Node decode throughput (tok/s)"},
        template="plotly_white",
        height=420,
    )
    return fig


def build_telemetry_figure(bundle: BenchmarkRunBundle) -> go.Figure:
    """Four synchronized telemetry panels so each signal keeps its own readable scale."""
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            "GPU Clock Frequency (MHz)",
            "GPU Power Draw (W)",
            "GPU Temperature (°C)",
            "Compute Utilization (%)",
        ),
    )
    devices = sorted({s.device_index for s in bundle.telemetry})
    gpu_devices = [d for d in devices if d >= 0]
    dev = gpu_devices[0] if gpu_devices else (devices[0] if devices else -1)
    samples = [s for s in bundle.telemetry if s.device_index == dev]
    xs = [s.timestamp_s for s in samples]

    def _series(values: list[float | None]) -> bool:
        return any(v is not None for v in values)

    clock = [s.sm_clock_mhz for s in samples]
    power = [s.power_watts for s in samples]
    temp = [s.temp_c for s in samples]
    mem_temp = [s.mem_temp_c for s in samples]
    util = [s.util_pct for s in samples]
    cpu_util = [s.cpu_util_pct for s in samples]
    if _series(clock):
        fig.add_trace(
            go.Scatter(
                x=xs, y=clock, mode="lines", name="SM/GFX clock (MHz)", line={"color": "#2563eb"}
            ),
            row=1,
            col=1,
        )
    if _series(power):
        fig.add_trace(
            go.Scatter(x=xs, y=power, mode="lines", name="Power (W)", line={"color": "#ea580c"}),
            row=2,
            col=1,
        )
    if _series(temp):
        fig.add_trace(
            go.Scatter(x=xs, y=temp, mode="lines", name="GPU temp (°C)", line={"color": "#dc2626"}),
            row=3,
            col=1,
        )
    if _series(mem_temp):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=mem_temp,
                mode="lines",
                name="GPU memory temp (°C)",
                line={"color": "#9333ea"},
            ),
            row=3,
            col=1,
        )
    if _series(util):
        fig.add_trace(
            go.Scatter(x=xs, y=util, mode="lines", name="GPU util (%)", line={"color": "#16a34a"}),
            row=4,
            col=1,
        )
    if _series(cpu_util):
        fig.add_trace(
            go.Scatter(
                x=xs, y=cpu_util, mode="lines", name="CPU util (%)", line={"color": "#64748b"}
            ),
            row=4,
            col=1,
        )

    if bundle.l0.gpus and bundle.l0.gpus[0].power_limit_watts and _series(power):
        cap = bundle.l0.gpus[0].power_limit_watts
        fig.add_hline(
            y=cap,
            line_dash="dash",
            line_color="#ea580c",
            row=2,
            col=1,
            annotation_text=f"Power cap {cap:.0f} W",
            annotation_position="top left",
        )

    prev_stage = None
    for s in samples:
        if s.stage != prev_stage and s.stage != "idle":
            fig.add_vline(x=s.timestamp_s, line_dash="dot", line_color="#94a3b8", line_width=1)
            fig.add_annotation(
                x=s.timestamp_s,
                y=1.0,
                xref="x",
                yref="paper",
                yanchor="bottom",
                xanchor="left",
                textangle=-25,
                showarrow=False,
                font={"size": 9, "color": "#475569"},
                text=s.stage,
            )
        prev_stage = s.stage

    if not samples:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            text="No telemetry samples recorded",
        )
    fig.update_yaxes(rangemode="normal", row=1, col=1)
    fig.update_yaxes(range=[0, 105], row=4, col=1)
    fig.update_xaxes(title_text="Elapsed Time (s)", row=4, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        template="plotly_white",
        margin={"t": 90},
        legend={"orientation": "h", "y": -0.12},
    )
    return fig


def build_memory_ladder_figure(l1: L1MicroResult | None) -> go.Figure | None:
    """Pointer-chasing latency vs. working-set size for CPU and GPU memory hierarchies."""
    if l1 is None:
        return None
    series = [("CPU", l1.cpu.cache_latency_ladder_ns, "#ea580c")]
    if l1.gpu is not None:
        series.append(("GPU", l1.gpu.cache_latency_ladder_ns, "#2563eb"))
    fig = go.Figure()
    for name, ladder, color in series:
        pts = _parse_ladder(ladder)
        if not pts:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p[0] / 1024 for p in pts],
                y=[p[1] for p in pts],
                mode="lines+markers",
                name=f"{name} pointer-chase",
                marker={"size": 9, "color": color},
                line={"color": color},
                customdata=[p[2] for p in pts],
                hovertemplate=f"{name} %{{customdata}}<br>%{{y:.2f}} ns<extra></extra>",
            )
        )
    if not fig.data:
        return None
    fig.update_layout(
        title="Memory Hierarchy Pointer-Chasing Latency Ladder",
        xaxis={"title": "Working set (KiB, log scale)", "type": "log"},
        yaxis={"title": "Load-to-use latency (ns, log scale)", "type": "log"},
        template="plotly_white",
        height=420,
    )
    return fig


def build_fabric_figure(bundle: BenchmarkRunBundle) -> go.Figure | None:
    l1 = bundle.l1
    if l1 is None or l1.interconnect is None:
        return None
    ic = l1.interconnect
    fig = go.Figure()
    if ic.p2p_bidir_matrix_gbps:
        n = len(ic.p2p_bidir_matrix_gbps)
        labels = [f"GPU {i}" for i in range(n)]
        fig.add_trace(
            go.Heatmap(
                z=ic.p2p_bidir_matrix_gbps,
                x=labels,
                y=labels,
                colorscale="Blues",
                colorbar={"title": "GB/s"},
                hovertemplate="%{y} ↔ %{x}: %{z:.1f} GB/s<extra></extra>",
            )
        )
        fig.update_layout(title=f"Inter-GPU {n}x{n} Bidirectional P2P Bandwidth ({ic.fabric_type})")
    else:
        vals = [
            ic.host_to_device_pinned_gbps,
            ic.device_to_host_pinned_gbps,
            ic.bidir_h2d_d2h_gbps or 0.0,
        ]
        fig.add_trace(
            go.Bar(
                x=["Pinned H2D", "Pinned D2H", "Bidirectional H2D+D2H"],
                y=vals,
                width=0.45,
                marker_color="#2563eb",
                text=[f"{v:.1f} GB/s" for v in vals],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(
            title="Host ↔ GPU Pinned PCIe Bandwidth",
            yaxis={"title": "GB/s", "range": [0, max(vals) * 1.2]},
        )
    fig.update_layout(template="plotly_white", height=400)
    return fig


def build_collectives_figure(bundle: BenchmarkRunBundle) -> go.Figure | None:
    l1 = bundle.l1
    if l1 is None or l1.collectives is None or not l1.collectives.rows:
        return None
    fig = go.Figure()
    by_coll: dict[str, list[tuple[int, float]]] = {}
    for r in l1.collectives.rows:
        by_coll.setdefault(r.collective, []).append((r.size_bytes, r.busbw_gbps))
    for cname, pts in by_coll.items():
        pts.sort()
        fig.add_trace(
            go.Scatter(
                x=[p[0] / 1024**2 for p in pts],
                y=[p[1] for p in pts],
                mode="lines+markers",
                name=cname,
            )
        )
    for x_mib, lbl in (
        (25.0, "25 MiB DDP bucket"),
        (96.0, "96 MiB FSDP layer"),
        (3281.7, "3.44 GB grads"),
    ):
        fig.add_vline(x=x_mib, line_dash="dot", line_color="#94a3b8", annotation_text=lbl)
    fig.update_layout(
        title="Inter-GPU Collective Bus Bandwidth vs. Message Size",
        xaxis={"title": "Message size (MiB, log scale)", "type": "log"},
        yaxis={"title": "Bus bandwidth (GB/s)"},
        template="plotly_white",
        height=420,
    )
    return fig


def build_filesystem_figure(bundle: BenchmarkRunBundle) -> go.Figure | None:
    l1 = bundle.l1
    if l1 is None or not l1.filesystems:
        return None
    fss = l1.filesystems
    mounts = [f"{fs.mountpoint} ({fs.fstype})" for fs in fss]
    fig = go.Figure()
    series = (
        ("Seq read 4M cold (O_DIRECT)", [fs.seq_read_4m_cold_gbps for fs in fss], "#1d4ed8"),
        ("Seq read 4M warm (page cache)", [fs.seq_read_4m_warm_gbps for fs in fss], "#93c5fd"),
        ("Seq write 4M O_DIRECT", [fs.seq_write_4m_odirect_gbps for fs in fss], "#15803d"),
        ("Seq write 4M + fsync", [fs.seq_write_4m_buffered_fsync_gbps for fs in fss], "#86efac"),
    )
    for name, vals, color in series:
        fig.add_trace(
            go.Bar(
                name=name,
                x=mounts,
                y=[v or 0.0 for v in vals],
                marker_color=color,
                text=[_fmt(v, ".2f") for v in vals],
                textposition="outside",
                cliponaxis=False,
            )
        )
    fig.update_layout(
        title="Filesystem Cold (O_DIRECT) vs. Warm (Page Cache) Sequential Throughput",
        barmode="group",
        yaxis={"title": "GB/s"},
        template="plotly_white",
        height=440,
    )
    return fig


# ============================================================================
# Tables and page sections
# ============================================================================


def _kpi_cards(bundle: BenchmarkRunBundle) -> str:
    l0, l1, l4 = bundle.l0, bundle.l1, bundle.l4
    cards: list[tuple[str, str, str]] = []

    cpu_bw = cpu_triad_gbps(l1)
    if cpu_bw is not None:
        cards.append(
            (
                "CPU STREAM Triad",
                f"{cpu_bw:.1f} GB/s",
                f"{_fmt(_pct(cpu_bw, l0.cpu.derived_mem_bw_spec_gbps), '.0f', '%')} of L0 spec",
            )
        )
    else:
        cards.append(("CPU STREAM Triad", "n/a", "L1 not run" if l1 is None else "Not measured"))

    if l1 is not None and l1.gpu is not None:
        spec_bw = l0.gpus[0].derived_mem_bw_spec_gbps if l0.gpus else None
        cards.append(
            (
                "GPU BabelStream Triad",
                f"{l1.gpu.hbm_triad_gbps:.0f} GB/s",
                f"{_fmt(_pct(l1.gpu.hbm_triad_gbps, spec_bw), '.0f', '%')} of L0 spec",
            )
        )
        mamf = l1.gpu.mamf_tflops
        main_dt = "bf16" if "bf16" in mamf else next(iter(mamf), None)
        others = " · ".join(
            f"{k.upper()} {v:.0f}"
            for k, v in mamf.items()
            if k != main_dt and k in {"fp8_e4m3", "nvfp4", "mxfp4", "fp16"}
        )
        cards.append(
            (
                f"GPU MAMF ({main_dt.upper() if main_dt else 'n/a'})",
                f"{mamf[main_dt]:.0f} TFLOPS" if main_dt else "n/a",
                others or ("Single dtype measured" if main_dt else "Not measured"),
            )
        )
    else:
        reason = "Not measured" if l0.gpus else "No GPU"
        cards.append(("GPU BabelStream Triad", "n/a", reason))
        cards.append(("GPU MAMF", "n/a", reason))

    if l1 is not None and l1.interconnect is not None:
        ic = l1.interconnect
        if ic.p2p_bidir_median_gbps is not None:
            cards.append(
                ("Inter-GPU P2P (bidir)", f"{ic.p2p_bidir_median_gbps:.0f} GB/s", ic.fabric_type)
            )
        else:
            cards.append(
                (
                    "Host ↔ GPU PCIe",
                    f"{ic.host_to_device_pinned_gbps:.1f} / {ic.device_to_host_pinned_gbps:.1f} GB/s",
                    "Pinned H2D / D2H",
                )
            )
    else:
        cards.append(("Interconnect", "n/a", "Not measured"))

    fs = _primary_fs(l1.filesystems) if l1 is not None else None
    if fs is not None:
        cards.append(
            (
                f"Filesystem {fs.mountpoint}",
                f"{_fmt(fs.seq_read_4m_cold_gbps, '.2f')} / {fs.seq_read_4m_warm_gbps:.2f} GB/s",
                f"Cold / warm 4M read ({fs.fstype})",
            )
        )
    else:
        cards.append(("Filesystem", "n/a", "Not measured"))

    train = l4.train_rows if l4 is not None else []
    if train:
        best = max(train, key=lambda r: r.tokens_per_sec_per_gpu)
        cards.append(
            (
                "Qwen3-1.7B Training",
                f"{best.tokens_per_sec_per_gpu:,.0f} tok/s/GPU",
                f"Emp-MFU {_fmt(best.empirical_mfu_pct, '.1f', '%')} · {_train_label(best)}",
            )
        )
    else:
        cards.append(("Qwen3-1.7B Training", "n/a", "L4 training not run"))

    infer = l4.infer_rows if l4 is not None else []
    for phase, title in (("prefill", "Prefill TTFT"), ("decode", "Decode TPOT")):
        rows = [r for r in infer if r.phase == phase]
        if not rows:
            cards.append((title, "n/a", "Not run"))
            continue
        pref = [r for r in rows if r.dtype == "bf16"] or rows
        pick = max(pref, key=lambda r: (r.seq_or_context_len, r.batch_size))
        lat = (pick.ttft_p50_ms if phase == "prefill" else pick.tpot_p50_ms) or pick.timing.p50_ms
        eff_name, eff = _infer_eff(pick)
        cards.append(
            (
                title,
                f"{lat:.2f} ms",
                f"{eff_name} {_fmt(eff, '.1f', '%')} · {pick.dtype.upper()} B={pick.batch_size} S={pick.seq_or_context_len} ({batch_kind(pick)})",
            )
        )

    items = "".join(
        f'<div class="kpi-card"><div class="kpi-title">{html.escape(t)}</div>'
        f'<div class="kpi-value">{html.escape(v)}</div><div class="kpi-sub">{html.escape(s)}</div></div>'
        for t, v, s in cards
    )
    return f'<div class="kpi-grid">{items}</div>'


def _findings_html(bundle: BenchmarkRunBundle) -> str:
    if not bundle.anomalies:
        return '<div class="callout ok"><strong>Healthy:</strong> zero hardware, interconnect, filesystem, or runtime anomalies detected.</div>'
    items = "".join(
        f'<div class="callout {html.escape(a.severity)}"><strong>[{html.escape(a.severity.upper())}] '
        f"{html.escape(a.code)}</strong> (<code>{html.escape(a.target)}</code>) {html.escape(a.detail)}"
        f"<br><em>Remediation:</em> {html.escape(a.remediation)}</div>"
        for a in bundle.anomalies
    )
    return items


def _fingerprint_table(bundle: BenchmarkRunBundle) -> str:
    l0 = bundle.l0
    fp, cpu = l0.fingerprint, l0.cpu
    rows: list[list[object]] = [
        ["Host and OS", f"{fp.hostname} · {fp.os_release} · kernel {fp.kernel_version}"],
        [
            "CPU",
            f"{cpu.sockets}x {cpu.brand} ({cpu.physical_cores}C/{cpu.logical_cpus}T, NUMA nodes {cpu.numa_nodes})",
        ],
        [
            "Host memory",
            f"{cpu.total_ram_bytes / 1024**3:.1f} GiB total · {cpu.free_ram_bytes / 1024**3:.1f} GiB free",
        ],
        [
            "BIOS and NUMA",
            f"BIOS {fp.bios_vendor or 'n/a'} {fp.bios_version or ''} · NPS {fp.nps_mode or 'n/a'} · ACS bridges {len(fp.pcie_acs_enabled_bridges)}",
        ],
        [
            "CPU policy",
            f"governor {fp.cpu_governor or 'n/a'} · numa_balancing {fp.numa_balancing if fp.numa_balancing is not None else 'n/a'} · THP {fp.thp_enabled or 'n/a'}",
        ],
        [
            "GPU driver and runtime",
            f"driver {fp.gpu_driver_version or 'n/a'} · toolkit {fp.runtime_toolkit_version or 'n/a'} · fabric {fp.p2p_fabric_type or 'n/a'}",
        ],
        [
            "Software",
            f"Python {fp.python_version} · PyTorch {fp.torch_version or 'n/a'} · Triton {fp.triton_version or 'n/a'} · Liger {fp.liger_version or 'n/a'} · TorchAO {fp.torchao_version or 'n/a'}",
        ],
    ]
    for g in l0.gpus:
        pcie_cur = (
            f"Gen{g.pcie_current_gen}x{g.pcie_current_width}" if g.pcie_current_gen else "n/a"
        )
        pcie_max = f"Gen{g.pcie_max_gen}x{g.pcie_max_width}" if g.pcie_max_gen else "n/a"
        rows.append(
            [
                f"GPU {g.index}",
                (
                    f"{g.name} ({g.arch_code}) · {g.active_sm_cu_count or g.reported_sm_cu_count} SM/CUs · "
                    f"{g.vram_total_bytes / 1e9:.1f} GB · LLC {g.l2_or_llc_bytes / 1024**2:.0f} MiB · "
                    f"PCIe {pcie_cur} (capable {pcie_max}) · power cap {_fmt(g.power_limit_watts, '.0f', ' W')} · "
                    f"ECC uncorrected {g.ecc_volatile_uncorrected}"
                ),
            ]
        )
    for note in l0.autoscale_notes:
        rows.append(["Autoscale", note])
    return _table("tbl-l0-fingerprint", ["Category", "Captured State"], rows)


def _ceilings_table(bundle: BenchmarkRunBundle) -> str:
    l0, l1 = bundle.l0, bundle.l1
    if l1 is None:
        return _table(
            "tbl-l1-ceilings",
            ["Subsystem", "Metric", "L0 Dynamic Peak", "L1 Measured", "Efficiency"],
            [],
        )
    cpu = l0.cpu
    cpu_bw = cpu_triad_gbps(l1)
    rows: list[list[object]] = [
        [
            "CPU",
            "STREAM Triad",
            _fmt(cpu.derived_mem_bw_spec_gbps, ".1f", " GB/s"),
            _fmt(cpu_bw, ".1f", " GB/s"),
            _pct_bar(_pct(cpu_bw, cpu.derived_mem_bw_spec_gbps)),
        ],
    ]
    for dt, tf in sorted(l1.cpu.compute_tflops.items()):
        spec = cpu.derived_dense_tflops_spec.get(dt)
        rows.append(
            [
                "CPU",
                f"{dt.upper()} matmul",
                _fmt(spec, ".2f", " TFLOPS"),
                f"{tf:.2f} TFLOPS",
                _pct_bar(_pct(tf, spec)),
            ]
        )
    if l1.cpu.single_core_ghz is not None:
        rows.append(
            [
                "CPU",
                "Estimated single-core / all-core clock",
                _fmt(
                    cpu.max_boost_clock_mhz / 1000 if cpu.max_boost_clock_mhz else None,
                    ".2f",
                    " GHz",
                ),
                f"{l1.cpu.single_core_ghz:.2f} / {_fmt(l1.cpu.all_core_sustained_ghz, '.2f')} GHz",
                "n/a",
            ]
        )
    if l1.cpu.eager_dispatch_latency_us is not None:
        rows.append(
            [
                "CPU",
                "GPU launch latency (eager / graph)",
                "n/a",
                f"{l1.cpu.eager_dispatch_latency_us:.2f} / {_fmt(l1.cpu.graph_launch_latency_us, '.2f')} µs",
                "n/a",
            ]
        )
    if l1.cpu.bpe_tokenizer_mtok_per_s is not None:
        rows.append(
            [
                "CPU",
                "Synthetic BPE tokenizer",
                "n/a",
                f"{l1.cpu.bpe_tokenizer_mtok_per_s:.1f} Mtok/s",
                "n/a",
            ]
        )
    if l1.gpu is not None:
        g0 = l0.gpus[0] if l0.gpus else None
        spec_bw = g0.derived_mem_bw_spec_gbps if g0 else None
        rows.append(
            [
                "GPU",
                "BabelStream Triad",
                _fmt(spec_bw, ".1f", " GB/s"),
                f"{l1.gpu.hbm_triad_gbps:.1f} GB/s",
                _pct_bar(_pct(l1.gpu.hbm_triad_gbps, spec_bw)),
            ]
        )
        if l1.gpu.llc_bandwidth_gbps is not None:
            rows.append(
                ["GPU", "LLC-resident read", "n/a", f"{l1.gpu.llc_bandwidth_gbps:.0f} GB/s", "n/a"]
            )
        for dt, tf in l1.gpu.mamf_tflops.items():
            spec = g0.derived_dense_tflops_spec.get(dt) if g0 else None
            per_w = l1.gpu.mamf_tflops_per_watt.get(dt)
            extra = f" ({per_w:.2f} TFLOPS/W)" if per_w else ""
            rows.append(
                [
                    "GPU",
                    f"{dt.upper()} dense MAMF",
                    _fmt(spec, ".1f", " TFLOPS"),
                    f"{tf:.1f} TFLOPS{extra}",
                    _pct_bar(_pct(tf, spec)),
                ]
            )
        if l1.gpu.active_sm_cu_verified is not None:
            rows.append(
                [
                    "GPU",
                    "Active SM/CU (verified) · load clock",
                    str(g0.reported_sm_cu_count if g0 else "n/a"),
                    f"{l1.gpu.active_sm_cu_verified} · {_fmt(l1.gpu.load_clock_mhz, '.0f', ' MHz')}",
                    "n/a",
                ]
            )
    if l1.interconnect is not None:
        ic = l1.interconnect
        rows.append(
            [
                "Interconnect",
                "Pinned H2D / D2H",
                "n/a",
                f"{ic.host_to_device_pinned_gbps:.1f} / {ic.device_to_host_pinned_gbps:.1f} GB/s",
                "n/a",
            ]
        )
    if l1.stability is not None:
        st = l1.stability
        rows.append(
            [
                "Stability",
                f"{st.duration_seconds:.0f}s coupled Tensor+memory burn",
                "≤3.5% droop, 0 ECC",
                f"droop {_fmt(st.clock_droop_pct, '+.2f', '%')} · max {_fmt(st.max_temp_c, '.0f', ' °C')} · peak {_fmt(st.max_power_watts, '.0f', ' W')} · ECC {st.ecc_new_uncorrected}",
                "PASS" if st.ecc_new_uncorrected == 0 and st.checksum_passed else "WARN",
            ]
        )
    return _table(
        "tbl-l1-ceilings",
        ["Subsystem", "Metric", "L0 Dynamic Peak", "L1 Measured", "Efficiency"],
        rows,
    )


def _latency_table(l1: L1MicroResult | None) -> str:
    rows: list[list[object]] = []
    if l1 is not None:
        for p in _parse_ladder(l1.cpu.cache_latency_ladder_ns):
            rows.append(["CPU", p[2], f"{p[1]:.2f} ns"])
        if l1.gpu is not None:
            for p in _parse_ladder(l1.gpu.cache_latency_ladder_ns):
                rows.append(["GPU", p[2], f"{p[1]:.2f} ns"])
            for k, v in l1.gpu.pipeline_latency_cycles.items():
                rows.append(["GPU pipeline", k, f"{v:.2f} cycles"])
    return _table("tbl-latency-ladder", ["Device", "Working Set / Level", "Latency"], rows)


def _l4_headline_table(bundle: BenchmarkRunBundle) -> str:
    rows: list[list[object]] = []
    if bundle.l4 is not None:
        for r in bundle.l4.train_rows:
            rows.append(
                [
                    "Training",
                    _train_label(r),
                    "yes" if r.checkpointed else "no",
                    f"{r.time_per_micro_step_ms:.2f} ms / micro-step",
                    f"{r.timing.cv_pct:.2f}%",
                    f"{r.tokens_per_sec_per_gpu:,.0f} tok/s/GPU",
                    _pct_bar(r.empirical_mfu_pct),
                ]
            )
        best: dict[tuple[str, str], InferRow] = {}
        for ir in bundle.l4.infer_rows:
            key = (ir.phase, ir.dtype)
            if key not in best or ir.tokens_per_sec_node > best[key].tokens_per_sec_node:
                best[key] = ir
        for (phase, _), ir in best.items():
            lat = (ir.ttft_p50_ms if phase == "prefill" else ir.tpot_p50_ms) or ir.timing.p50_ms
            _, eff = _infer_eff(ir)
            rows.append(
                [
                    phase.capitalize(),
                    f"{ir.dtype.upper()} B={ir.batch_size} S={ir.seq_or_context_len} ({batch_kind(ir)})",
                    "n/a",
                    f"{'TTFT' if phase == 'prefill' else 'TPOT'} {lat:.2f} ms",
                    f"{ir.timing.cv_pct:.2f}%",
                    f"{ir.tokens_per_sec_node:,.0f} tok/s (node)",
                    _pct_bar(eff),
                ]
            )
    return _table(
        "tbl-l4-headline",
        [
            "Workload",
            "Regime",
            "Activation checkpointing",
            "Latency",
            "CV",
            "Throughput",
            "Empirical Efficiency",
        ],
        rows,
    )


def _ops_table(bundle: BenchmarkRunBundle) -> str:
    rows: list[list[object]] = []
    if bundle.l2 is not None:
        for op in bundle.l2.ops:
            rows.append(
                [
                    op.op_name,
                    CATEGORY_STYLE.get(op.category, (op.category, ""))[0],
                    op.shape_desc,
                    op.dtype,
                    f"{op.arithmetic_intensity:.1f}",
                    operator_latency(op.timing),
                    f"{op.timing.cv_pct:.2f}%",
                    f"{op.timing.iters} / {op.timing.measured_ms:.2f}",
                    _op_throughput(op),
                    _pct_bar(op.kernel_efficiency_pct),
                ]
            )
    return _table(
        "tbl-l2-ops",
        [
            "Operator",
            "Category",
            "Shape",
            "Dtype",
            "AI (FLOP/B)",
            "p50 / p99 / max (µs)",
            "CV",
            "Samples / timed ms",
            "Throughput",
            "L1 Empirical Efficiency",
        ],
        rows,
    )


def _overlap_table(bundle: BenchmarkRunBundle) -> str:
    if bundle.l2 is None or not bundle.l2.comm_overlaps:
        return ""
    rows: list[list[object]] = [
        [
            ov.label,
            ov.collective,
            _size_label(ov.msg_size_bytes),
            f"{ov.gemm_alone_ms:.3f}",
            f"{ov.comm_alone_ms:.3f}",
            f"{ov.concurrent_ms:.3f}",
            _pct_bar(ov.overlap_efficiency_pct),
            f"+{ov.sm_contention_slowdown_pct:.2f}%",
        ]
        for ov in bundle.l2.comm_overlaps
    ]
    return _section(
        "Compute × Inter-GPU Collective Overlap",
        _table(
            "tbl-l2-overlap",
            [
                "Case",
                "Collective",
                "Message",
                "GEMM Alone (ms)",
                "Comm Alone (ms)",
                "Concurrent (ms)",
                "Overlap Efficiency",
                "SM Contention",
            ],
            rows,
        ),
    )


def _ridge_table(bundle: BenchmarkRunBundle) -> str:
    rows: list[list[object]] = []
    if bundle.l3 is not None:
        for rp in bundle.l3.ridge_points:
            rows.append(
                [
                    rp.dtype,
                    _fmt(rp.spec_peak_tflops, ".1f", " TFLOPS"),
                    f"{rp.empirical_mamf_tflops:.1f} TFLOPS",
                    _fmt(rp.spec_bw_gbps, ".1f", " GB/s"),
                    f"{rp.empirical_bw_gbps:.1f} GB/s",
                    _fmt(rp.spec_ridge_flop_per_byte, ".1f"),
                    f"{rp.empirical_ridge_flop_per_byte:.1f}",
                ]
            )
    return _table(
        "tbl-ridge-points",
        [
            "Dtype",
            "L0 Peak",
            "L1 MAMF",
            "L0 BW",
            "L1 BW",
            "L0 Ridge (FLOP/B)",
            "L1 Ridge AI* (FLOP/B)",
        ],
        rows,
    )


def _step_time_section(bundle: BenchmarkRunBundle) -> str:
    banner = (
        '<div class="explainer"><strong>How to read this tab.</strong> '
        f"{html.escape(STEP_TIME_NOTE)} Red bars add time; green bars subtract it. "
        "<em>Spec-MFU</em> compares achieved FLOPS with the datasheet peak; "
        "<em>Empirical-MFU</em> compares them with the L1 measured matmul ceiling.</div>"
    )
    if bundle.l3 is None or not bundle.l3.waterfalls:
        return banner + '<div class="callout info">No step-time breakdown is available.</div>'
    train_rows = bundle.l4.train_rows if bundle.l4 is not None else []
    keys = list(bundle.l3.waterfalls)
    selector = ""
    if len(keys) > 1:
        opts = "".join(f'<option value="{i}">{html.escape(k)}</option>' for i, k in enumerate(keys))
        selector = f'<label class="regime-select">Training regime: <select onchange="showRegime(this.value)">{opts}</select></label>'
    blocks = []
    for i, key in enumerate(keys):
        wf = bundle.l3.waterfalls[key]
        tr = match_train_row(key, train_rows)
        pills = [
            ("L0 Datasheet Peak Floor", _fmt(wf.l0_ideal_ms, ".1f", " ms")),
            ("L1 Measured Hardware Floor", f"{wf.l1_empirical_floor_ms:.1f} ms"),
            (
                "L3 White-Box Prediction",
                f"{wf.l3_predicted_ms:.1f} ms (error {wf.l3_to_l4_residual_pct:+.1f}%)",
            ),
            ("L4 Actual Step Time", f"{wf.l4_measured_ms:.1f} ms"),
        ]
        pill_html = '<span class="arrow">→</span>'.join(
            f'<div class="pill"><div class="pill-t">{html.escape(t)}</div><div class="pill-v">{html.escape(v)}</div></div>'
            for t, v in pills
        )
        mfu_html = ""
        if tr is not None:
            mfu_html = (
                f'<div class="pill mfu"><div class="pill-t">Spec-MFU (vs. datasheet)</div><div class="pill-v">{_fmt(tr.spec_mfu_pct, ".1f", "%")}</div></div>'
                f'<div class="pill mfu"><div class="pill-t">Empirical-MFU (vs. real hardware)</div><div class="pill-v">{_fmt(tr.empirical_mfu_pct, ".1f", "%")}</div></div>'
            )
        tot = max(wf.l4_measured_ms, 1e-9)
        comp_rows: list[list[object]] = []
        for comp in step_time_components(wf):
            ms_txt = f"{comp.ms:+.2f}" if comp.kind == "delta" else f"{comp.ms:.2f}"
            comp_rows.append(
                [comp.label, ms_txt, f"{comp.ms / tot * 100:.1f}%", comp.meaning, comp.tuning]
            )
        table = _table(
            f"tbl-step-time-{i}",
            ["Component", "Time (ms)", "Share of L4", "Interpretation", "What to Check"],
            comp_rows,
        )
        style = "" if i == 0 else ' style="display:none"'
        blocks.append(
            f'<div class="regime" data-regime="{i}"{style}><div class="pill-strip">{pill_html}{mfu_html}</div>'
            f'<div class="card">{_fig_div(build_step_time_figure(wf))}</div>'
            f"{_section(f'Step-Time Breakdown and Tuning Guide ({key})', table)}</div>"
        )
    return banner + selector + "".join(blocks)


def _fabric_tables(bundle: BenchmarkRunBundle) -> str:
    l1 = bundle.l1
    if l1 is None:
        return ""
    parts = []
    if l1.interconnect is not None:
        ic = l1.interconnect
        rows: list[list[object]] = [
            ["Fabric type", ic.fabric_type],
            ["Pinned H2D", f"{ic.host_to_device_pinned_gbps:.2f} GB/s"],
            ["Pinned D2H", f"{ic.device_to_host_pinned_gbps:.2f} GB/s"],
            ["Bidirectional H2D+D2H", _fmt(ic.bidir_h2d_d2h_gbps, ".2f", " GB/s")],
            [
                "P2P unidir / bidir median",
                f"{_fmt(ic.p2p_unidir_median_gbps, '.1f')} / {_fmt(ic.p2p_bidir_median_gbps, '.1f')} GB/s",
            ],
            [
                "P2P symmetry (min / median)",
                _fmt(
                    (ic.p2p_symmetry_ratio or 0.0) * 100 if ic.p2p_symmetry_ratio else None,
                    ".1f",
                    "%",
                ),
            ],
            ["GPUDirect RDMA / Storage verified", f"{ic.gdr_verified} / {ic.gds_verified}"],
        ]
        parts.append(
            _section("Interconnect", _table("tbl-interconnect", ["Metric", "Value"], rows))
        )
    if l1.collectives is not None and l1.collectives.rows:
        rows = [
            [
                r.collective,
                _size_label(r.size_bytes),
                r.label or "-",
                r.ranks,
                collective_latency(r),
                f"{r.algbw_gbps:.1f} GB/s",
                f"{r.busbw_gbps:.1f} GB/s",
                _fmt(r.jitter_p99_over_p50, ".2f", "x"),
                r.backend_runner,
            ]
            for r in l1.collectives.rows
        ]
        parts.append(
            _section(
                "Collectives",
                _table(
                    "tbl-collectives",
                    [
                        "Collective",
                        "Size",
                        "Role",
                        "Ranks",
                        "Latency",
                        "algbw",
                        "busbw",
                        "p99/p50",
                        "Runner",
                    ],
                    rows,
                ),
            )
        )
    if l1.filesystems:
        rows = [
            [
                fs.mountpoint,
                fs.fstype,
                fs.engine,
                _fmt(fs.seq_read_4m_cold_gbps, ".2f", " GB/s"),
                f"{fs.seq_read_4m_warm_gbps:.2f} GB/s",
                _fmt(fs.warm_over_cold_read_ratio, ".1f", "x"),
                _fmt(fs.seq_write_4m_odirect_gbps, ".2f", " GB/s"),
                _fmt(fs.seq_write_4m_buffered_no_fsync_gbps, ".2f", " GB/s"),
                f"{fs.seq_write_4m_buffered_fsync_gbps:.2f} GB/s",
                f"{_fmt(fs.rand_read_4k_cold_iops, ',.0f')} ({_fmt(fs.rand_read_4k_cold_p50_us, '.0f')} / {_fmt(fs.rand_read_4k_cold_p99_us, '.0f')} µs)",
                _fmt(fs.rand_read_4k_warm_iops, ",.0f"),
                _fmt(fs.rand_write_4k_odirect_iops, ",.0f"),
                _fmt(fs.rand_read_64k_cold_iops, ",.0f"),
                f"{fs.meta_create_files_per_s:,.0f} / {fs.meta_stat_files_per_s:,.0f} / {fs.meta_read_files_per_s:,.0f} / {fs.meta_unlink_files_per_s:,.0f}",
            ]
            for fs in l1.filesystems
        ]
        parts.append(
            _section(
                "Filesystem Cold vs. Warm",
                _table(
                    "tbl-filesystem",
                    [
                        "Mount",
                        "FS",
                        "Engine",
                        "Seq Read Cold",
                        "Seq Read Warm",
                        "Warm/Cold",
                        "Write O_DIRECT",
                        "Write Buffered",
                        "Write + fsync",
                        "4K Rand Read Cold IOPS (p50 / p99)",
                        "4K Rand Read Warm IOPS",
                        "4K Rand Write IOPS",
                        "64K Rand Read Cold IOPS",
                        "Metadata create / stat / read / unlink (files/s)",
                    ],
                    rows,
                ),
            )
        )
    return "".join(parts)


def _workload_tables(bundle: BenchmarkRunBundle) -> str:
    if bundle.l4 is None:
        return ""
    train_rows = [
        [
            "1-GPU"
            if r.parallel_mode == "single_gpu"
            else f"DP{r.world_size} {r.parallel_mode.upper()}",
            r.dtype,
            f"{r.micro_batch_size} / {r.seq_len} / {r.grad_accum_steps}",
            batch_label(r),
            "yes" if r.checkpointed else "no",
            f"{r.timing.p50_ms:.2f}",
            f"{r.timing.p95_ms:.2f}",
            f"{r.timing.p99_ms:.2f}",
            f"{r.timing.cv_pct:.2f}%",
            f"{r.tokens_per_sec_per_gpu:,.0f}",
            f"{r.tokens_per_sec_node:,.0f}",
            _pct_bar(r.empirical_mfu_pct),
            _fmt(r.spec_mfu_pct, ".1f", "%"),
            _fmt(r.weak_scaling_efficiency_pct, ".1f", "%"),
            _fmt(r.exposed_comm_ms, ".2f", " ms"),
            _fmt(r.tokens_per_joule, ".1f"),
        ]
        for r in bundle.l4.train_rows
    ]
    infer_rows = []
    for r in bundle.l4.infer_rows:
        lat = r.ttft_p50_ms if r.phase == "prefill" else r.tpot_p50_ms
        eff_name, eff = _infer_eff(r)
        infer_rows.append(
            [
                r.phase,
                f"{r.dtype} ({r.kv_dtype})",
                f"{r.batch_size} / {r.seq_or_context_len}",
                batch_label(r),
                "yes" if r.cuda_graph_enabled else "no",
                f"{r.timing.p50_ms:.3f}",
                f"{r.timing.p95_ms:.3f}",
                f"{r.timing.p99_ms:.3f}",
                f"{r.timing.cv_pct:.2f}%",
                f"{'TTFT' if r.phase == 'prefill' else 'TPOT'} {_fmt(lat, '.2f', ' ms')}",
                f"{r.tokens_per_sec_per_gpu:,.0f}",
                f"{r.tokens_per_sec_per_user:,.1f}",
                inference_prediction(bundle.l3, r),
                f"{r.tokens_per_sec_node:,.0f}",
                _Raw(f"{eff_name} {_pct_bar(eff)}"),
            ]
        )
    return _section(
        "Training Distribution (1-GPU / DP=N)",
        _table(
            "tbl-train-dist",
            [
                "Mode",
                "Dtype",
                "B / S / GA",
                "Batch search",
                "Activation checkpointing",
                "p50 (ms)",
                "p95 (ms)",
                "p99 (ms)",
                "CV",
                "Tok/s/GPU",
                "Node Tok/s",
                "Empirical-MFU",
                "Spec-MFU",
                "Weak Scaling",
                "Exposed Comm",
                "Tok/J",
            ],
            train_rows,
        ),
    ) + _section(
        "Inference Distribution (Prefill / Decode)",
        _table(
            "tbl-infer-dist",
            [
                "Phase",
                "Dtype (KV)",
                "B / S",
                "Batch search",
                "Graph",
                "p50 (ms)",
                "p95 (ms)",
                "p99 (ms)",
                "CV",
                "Latency",
                "Tok/s/GPU",
                "Tok/s/User",
                "L3 / Error",
                "Node Tok/s",
                "Efficiency",
            ],
            infer_rows,
        ),
    )


_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
header { background: #0f172a; color: #f8fafc; padding: 18px 28px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
.chips span { background: #1e293b; padding: 5px 10px; border-radius: 6px; font-size: 13px; margin: 0 8px 6px 0; display: inline-block; }
.badge { color: #fff; font-weight: 700; padding: 6px 12px; border-radius: 6px; font-size: 13px; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; padding: 18px 28px 6px; max-width: 1480px; margin: 0 auto; }
.kpi-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; }
.kpi-title { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: .03em; }
.kpi-value { font-size: 22px; font-weight: 700; margin: 4px 0; }
.kpi-sub { font-size: 12px; color: #475569; }
nav { background: #e2e8f0; padding: 10px 28px; display: flex; gap: 10px; flex-wrap: wrap; position: sticky; top: 0; z-index: 10; }
nav button { border: none; background: #cbd5e1; color: #0f172a; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
nav button.active { background: #2563eb; color: #fff; }
main { padding: 20px 28px; max-width: 1480px; margin: 0 auto; }
.tab { display: none; } .tab.active { display: block; }
.card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 18px; }
.card h3 { margin: 0 0 10px; font-size: 16px; }
.tbl-wrap { overflow-x: auto; }
.tbl { border-collapse: collapse; width: 100%; font-size: 13px; }
.tbl th { background: #f1f5f9; text-align: left; padding: 7px 9px; position: sticky; top: 0; white-space: nowrap; }
.tbl td { padding: 6px 9px; border-top: 1px solid #e2e8f0; vertical-align: top; }
.tbl tbody tr:nth-child(even) { background: #f8fafc; }
.pbar { display: inline-block; width: 90px; height: 8px; background: #e2e8f0; border-radius: 4px; vertical-align: middle; margin-right: 6px; overflow: hidden; }
.pbar span { display: block; height: 100%; }
.pval { font-variant-numeric: tabular-nums; }
.callout { border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; border: 1px solid; }
.callout.ok { background: #f0fdf4; border-color: #86efac; }
.callout.info { background: #eff6ff; border-color: #93c5fd; }
.callout.warning { background: #fffbeb; border-color: #f59e0b; }
.callout.critical { background: #fef2f2; border-color: #f87171; }
.explainer { background: #eff6ff; border: 1px solid #93c5fd; border-radius: 10px; padding: 12px 16px; margin-bottom: 14px; line-height: 1.5; }
.pill-strip { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 14px; }
.pill { background: #fff; border: 1px solid #cbd5e1; border-radius: 999px; padding: 6px 14px; }
.pill.mfu { border-color: #2563eb; }
.pill-t { font-size: 11px; color: #64748b; } .pill-v { font-weight: 700; }
.arrow { color: #94a3b8; font-weight: 700; }
.regime-select { display: block; margin-bottom: 12px; font-weight: 600; }
"""

_JS = """
function resizePlots(root) {
  if (window.Plotly) { root.querySelectorAll('.js-plotly-plot').forEach(p => window.Plotly.Plots.resize(p)); }
}
function showTab(tabId, btn) {
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(el => el.classList.remove('active'));
  const target = document.getElementById(tabId);
  target.classList.add('active');
  btn.classList.add('active');
  resizePlots(target);
}
function showRegime(idx) {
  document.querySelectorAll('.regime').forEach(el => { el.style.display = (el.dataset.regime === String(idx)) ? 'block' : 'none'; });
  resizePlots(document.getElementById('tab-steptime'));
}
"""


def generate_html_report(bundle: BenchmarkRunBundle) -> str:
    """Generate the single-file offline dashboard embedding local `plotly.min.js` exactly once."""
    dg = bundle.digest
    fp = bundle.l0.fingerprint
    cpu = bundle.l0.cpu
    gpu_chip = (
        f"{len(bundle.l0.gpus)}x {bundle.l0.gpus[0].name} ({bundle.l0.gpus[0].arch_code})"
        if bundle.l0.gpus
        else "CPU-only"
    )
    badge_bg = "#16a34a" if dg.exit_code == 0 else "#d97706"

    glossary = "".join(
        f"<p><strong>{html.escape(term)}:</strong> {html.escape(meaning)}</p>"
        for term, meaning in REPORT_GLOSSARY.items()
    )
    summary_tab = (
        _section("Actionable Findings", _findings_html(bundle))
        + _section(
            "L0 Environment and Confounding-Variable Fingerprint", _fingerprint_table(bundle)
        )
        + _section("L1 Hardware Ceilings (Measured vs. L0 Dynamic Peak)", _ceilings_table(bundle))
        + _section("L1 Memory Hierarchy Latency Scorecard", _latency_table(bundle.l1))
        + _section("L4 Qwen3-1.7B Headline Results", _l4_headline_table(bundle))
    )
    samples = gemm_rows(bundle.l1)
    sweep_table = (
        _section(
            "L1 GEMM Shape Sweep", f"<p>{GEMM_NOTE}</p>" + _table("tbl-gemm", GEMM_HEADERS, samples)
        )
        if samples
        else ""
    )
    roofline_tab = (
        f'<div class="card">{_fig_div(build_roofline_figure(bundle))}</div>'
        + _section("Ridge Points (L0 Datasheet vs. L1 Measured)", _ridge_table(bundle))
        + sweep_table
        + _section("L2 Qwen3-1.7B Operators", _ops_table(bundle))
        + _overlap_table(bundle)
    )
    fabric_parts = [
        fig
        for fig in (
            build_fabric_figure(bundle),
            build_collectives_figure(bundle),
            build_memory_ladder_figure(bundle.l1),
            build_filesystem_figure(bundle),
        )
        if fig is not None
    ]
    fabric_tab = "".join(
        f'<div class="card">{_fig_div(f)}</div>' for f in fabric_parts
    ) + _fabric_tables(bundle)
    workloads_tab = (
        f'<div class="card">{_fig_div(build_training_figure(bundle))}</div>'
        + f'<div class="card">{_fig_div(build_decode_pareto_figure(bundle))}</div>'
        + _workload_tables(bundle)
        + f'<div class="card">{_fig_div(build_telemetry_figure(bundle))}</div>'
    )

    tabs = (
        ("tab-summary", "1. Executive Summary", summary_tab),
        ("tab-roofline", "2. Empirical Roofline & L2 Ops", roofline_tab),
        ("tab-steptime", "3. Step-Time Breakdown (L0→L4)", _step_time_section(bundle)),
        ("tab-fabric", "4. Interconnect, Memory Ladder & Filesystem", fabric_tab),
        ("tab-workloads", "5. Qwen3-1.7B Workloads & Telemetry", workloads_tab),
    )
    nav = "".join(
        f'<button class="{"active" if i == 0 else ""}" onclick="showTab(\'{tid}\', this)">{html.escape(label)}</button>'
        for i, (tid, label, _) in enumerate(tabs)
    )
    sections = "".join(
        f'<section id="{tid}" class="tab{" active" if i == 0 else ""}">{body}</section>'
        for i, (tid, _, body) in enumerate(tabs)
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>bench Report · {html.escape(bundle.manifest.run_id)}</title>
  <script>{get_plotlyjs()}</script>
  <style>{_CSS}</style>
</head>
<body>
  <header>
    <div>
      <h2 style="margin:0 0 8px 0;">bench · Closed-Loop L0 → L4 Report</h2>
      <div class="chips">
        <span>Run: {html.escape(bundle.manifest.run_id)}</span>
        <span>Host: {html.escape(fp.hostname)}</span>
        <span>CPU: {cpu.sockets}x {html.escape(cpu.brand)} ({cpu.physical_cores}C)</span>
        <span>GPUs: {html.escape(gpu_chip)}</span>
        <span>Model: Qwen3-1.7B (offline synthetic)</span>
      </div>
    </div>
    <div class="badge" style="background:{badge_bg}">{html.escape(dg.status.upper())} (Exit {dg.exit_code})</div>
  </header>
  {_kpi_cards(bundle)}
  <nav>{nav}</nav>
  <main>
    <details class="explainer"><summary>Report glossary: L0–L4, Triad, B / S / GA, CV and training chart</summary>{glossary}</details>
    {sections}
  </main>
  <script>{_JS}</script>
</body>
</html>
"""
