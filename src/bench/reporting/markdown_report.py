"""GitHub-Flavored Markdown report generator (`summary.md`, compact markdownlint style)."""

from __future__ import annotations

from bench.config.schemas import DTYPE_EFFECTIVE_BYTES
from bench.core.models import (
    BatchRow,
    BenchmarkRunBundle,
    InferRow,
    L3RooflineResult,
    TrainRow,
)
from bench.probe.isa_table import dense_tflops_at_clock
from bench.reporting.metrics import (
    collective_latency,
    cpu_peak_label,
    cpu_triad_gbps,
    host_cpu_usage,
    operator_latency,
    operator_throughput,
    size_label,
    training_phases,
)
from bench.reporting.metrics import format_metric as _fmt
from bench.reporting.step_time import step_time_components

REPORT_GLOSSARY = {
    "Benchmark stages": (
        "L0 identifies hardware, software and theoretical peaks. L1 measures hardware ceilings. "
        "L2 times isolated operators and communication overlap. L3 models the roofline and "
        "predicts step time. L4 measures end-to-end training and inference."
    ),
    "Triad bandwidth": (
        "CPU STREAM and GPU BabelStream compute a[i] = b[i] + 3 × c[i]. Each element costs "
        "two reads and one write (24 bytes for CPU FP64, 12 for GPU FP32). We calculate GB/s "
        "from logical bytes and elapsed time, not physical traffic from hardware counters."
    ),
    "Measured training phases": (
        "Forward includes gradient reset. Forward and backward sum all micro-batches per update. "
        "Values are separate medians on rank 0 in ms. Distributed step latency uses the slowest "
        "rank per update. Phase medians need not sum to the reported step median."
    ),
    "B / S / GA": (
        "B is the batch size per device (micro-batch in training). S is the sequence or context "
        "length in tokens. GA is the number of gradient accumulation steps: ga2 means two "
        "micro-steps per optimizer update. B8·S4096·ga2 processes 8 × 4096 × 2 = 65,536 tokens "
        "per GPU per update."
    ),
    "Timing and memory": (
        "CV is the coefficient of variation (standard deviation divided by mean time). "
        "CV includes every sample. A rare slow call can raise CV while barely changing p99. "
        "More samples extend timed duration but need not reduce CV. "
        "L1 CPU clocks are estimates from dependent register adds assuming one cycle per add, "
        "not hardware counter readings. "
        "Activation checkpointing trades extra computation for lower training memory use."
    ),
    "Prediction error": (
        "Signed error = (L4 median − L3 estimate) / L4 median. A positive value means execution "
        "was slower than predicted. Inference comparisons require the same fixed batch, context, "
        "precision, output settings and execution path. L2 inference rows time prepacked "
        "projection GEMMs at the physical M (FP8 rounds up to 16). Matching shapes do not "
        "guarantee convergence: check L2 durations and L4 CV before interpreting a gap."
    ),
    "Training throughput x-axis": (
        "Each label is one training configuration, not a point in time: parallel mode, dtype, "
        "B, S, GA and batch selection (fixed or adaptive). Bars show tokens/s/GPU; the line, "
        "when present, shows empirical MFU on the right axis. The cross-stage chart instead "
        "shows efficiency as a percentage of each ceiling on its x-axis."
    ),
}


STEP_TIME_NOTE = (
    "The breakdown starts at the ideal step time from the L0 peak or, if unavailable, "
    "the L1 measured ceiling. Signed estimates and a residual reconcile that baseline with "
    "the measured L4 step. They are not independently measured causes of latency."
)


def inference_prediction(l3: L3RooflineResult | None, row: InferRow) -> str:
    prediction = l3.match_inference(row) if l3 else None
    if prediction is None or row.timing.p50_ms <= 0:
        return "n/a"
    error_pct = prediction.error_pct(row.timing.p50_ms)
    note = ""
    if prediction.uses_l2_projections is False:
        note = " (no L2 shape coverage)"
    elif prediction.l2_projections_converged is False:
        note = " (L2 timing target missed)"
    return f"{prediction.predicted_ms:.2f} ms / {error_pct:+.1f}%{note}"


def batch_kind(row: BatchRow) -> str:
    return "adaptive" if row.adaptive else "fixed"


def batch_label(row: BatchRow) -> str:
    """Shared L4 table label, including searches that stopped on a preset."""
    label = batch_kind(row)
    if isinstance(row, InferRow):
        label += " · graph replay" if row.cuda_graph_enabled else " · eager"
    elif isinstance(row, TrainRow):
        if row.adamw_impl:
            label += f" · AdamW {row.adamw_impl}"
        if row.fp8_linear_compiled:
            label += " · compiled FP8 linear"
        elif row.compiled:
            label += " · compiled model"
    search = row.batch_search
    if search is None:
        return label
    target = search.target_batch if search.target_batch is not None else "n/a"
    tested = ",".join(map(str, search.tested_batches))
    return f"{label} · stop: {search.stop_reason}; est. target B={target}; tested B={tested}"


GEMM_HEADERS = (
    "Dtype",
    "Series",
    "M × N × K",
    "MiB",
    "TFLOP/s",
    "Fastest sample TFLOP/s",
    "CV",
    "Timed ms",
    "MHz (ticks)",
    "Clock estimate TFLOP/s",
    "W",
    "Sweep stop",
)
GEMM_NOTE = (
    "M is the token count; N and K are the output and input widths. MiB counts logical inputs, "
    "scales and output. The clock estimate multiplies reported units, FLOPs per cycle and "
    "median MHz during the trial including warmup. With fewer than two ticks, MHz uses "
    "boundary snapshots and the estimate is unavailable. "
    "The highest median throughput sets MAMF. The fastest sample can average several calls. "
    "Only the fixed-N,K series tests for a plateau."
)


def gemm_rows(bundle: BenchmarkRunBundle) -> list[list[str]]:
    rows: list[list[str]] = []
    l1 = bundle.l1
    if l1 is None or l1.gpu is None:
        return rows
    gpu = bundle.l0.gpus[0] if bundle.l0.gpus else None
    for dtype, sweep in l1.gpu.mamf_sweeps.items():
        b = DTYPE_EFFECTIVE_BYTES[dtype]
        for sample in sweep.samples:
            m, n, k = sample.shape
            estimate = None
            if gpu and sample.clock_samples >= 2:
                estimate = dense_tflops_at_clock(
                    gpu.vendor, gpu.arch_code, gpu.reported_sm_cu_count, sample.sm_clock_mhz
                ).get(dtype)
            footprint = (m * k + n * k) * b + m * n * max(2.0, b)
            rows.append(
                [
                    dtype,
                    "fixed N,K" if (n, k) == sweep.fixed_nk else "control",
                    f"{m} × {n} × {k}",
                    f"{footprint / 2**20:.1f}",
                    f"{sample.tflops:.2f}",
                    _fmt(sample.fastest_sample_tflops, ".2f"),
                    f"{sample.timing.cv_pct:.2f}%",
                    f"{sample.timing.measured_ms:.1f}",
                    f"{_fmt(sample.sm_clock_mhz, '.0f')} ({sample.clock_samples})",
                    _fmt(estimate, ".2f"),
                    _fmt(sample.power_watts, ".0f"),
                    sweep.stop_reason if (n, k) == sweep.fixed_nk else "—",
                ]
            )
    return rows


def generate_markdown_report(bundle: BenchmarkRunBundle) -> str:
    """Generate a complete, markdownlint-compliant (`MD060: compact`) Markdown report."""
    l0 = bundle.l0
    fp = l0.fingerprint
    cpu = l0.cpu
    dg = bundle.digest

    gpu_desc = (
        f"{len(l0.gpus)}x {l0.gpus[0].name} (`{l0.gpus[0].arch_code}`, "
        f"{l0.gpus[0].active_sm_cu_count or l0.gpus[0].reported_sm_cu_count} SM/CUs, "
        f"{l0.gpus[0].vram_total_bytes / 1e9:.1f} GB VRAM)"
        if l0.gpus
        else "CPU-only (0 GPUs)"
    )

    lines: list[str] = [
        f"# Benchmark Report: `{bundle.manifest.run_id}`",
        "",
        f"- **Status**: `{dg.status.upper()}` (`exit_code = {dg.exit_code}`, `scratch_cleaned = {str(dg.scratch_cleaned).lower()}`, `residual_scratch_bytes = {dg.residual_scratch_bytes}`)",
        "- **Canonical Model**: `Qwen3-1.7B` (`100% Offline Synthetic Weights`)",
        f"- **Topology**: `{cpu.sockets}x {cpu.brand} ({cpu.physical_cores}C/{cpu.logical_cpus}T)` + `{gpu_desc}`",
        f"- **Config SHA-256**: `{bundle.manifest.config_sha256}`",
        "",
        "## Report glossary",
        "",
        *(f"- **{term}**: {meaning}" for term, meaning in REPORT_GLOSSARY.items()),
        "",
        "## 1. Environment and Confounding-Variable Fingerprint (L0)",
        "",
        "| Category | Captured State |",
        "| --- | --- |",
        f"| Host and OS | `{fp.hostname}` · `{fp.os_release}` · kernel `{fp.kernel_version}` |",
        f"| BIOS and NUMA | BIOS `{fp.bios_vendor or 'n/a'} {fp.bios_version or ''}` · NPS `{fp.nps_mode or 'n/a'}` · NUMA nodes `{cpu.numa_nodes}` · ACS bridges `{len(fp.pcie_acs_enabled_bridges)}` |",
        f"| CPU Policy | governor `{fp.cpu_governor or 'n/a'}` · `numa_balancing={fp.numa_balancing if fp.numa_balancing is not None else 'n/a'}` · THP `{fp.thp_enabled or 'n/a'}` |",
        f"| Median host CPU usage by stage | {host_cpu_usage(bundle.stage_cpu_usage)} |",
        f"| GPU Driver and Runtime | driver `{fp.gpu_driver_version or 'n/a'}` · toolkit `{fp.runtime_toolkit_version or 'n/a'}` · fabric `{fp.p2p_fabric_type or 'n/a'}` |",
        f"| Python and Libraries | Python `{fp.python_version}` · PyTorch `{fp.torch_version or 'n/a'}` · Triton `{fp.triton_version or 'n/a'}` · Liger `{fp.liger_version or 'n/a'}` · TorchAO `{fp.torchao_version or 'n/a'}` |",
    ]

    if l0.gpus:
        g0 = l0.gpus[0]
        pcie_cur = (
            f"Gen{g0.pcie_current_gen}x{g0.pcie_current_width}" if g0.pcie_current_gen else "n/a"
        )
        pcie_max = f"Gen{g0.pcie_max_gen}x{g0.pcie_max_width}" if g0.pcie_max_gen else "n/a"
        lines.append(
            f"| GPU 0 Hardware State | PCIe negotiated `{pcie_cur}` (capable `{pcie_max}`) · power cap `{_fmt(g0.power_limit_watts, '.0f', ' W')}` · ECC uncorrected `{g0.ecc_volatile_uncorrected}` |"
        )

    if bundle.l1 is not None:
        l1 = bundle.l1
        lines.extend(
            [
                "",
                "## 2. Empirical Hardware Ceilings (L1 Self-Baseline)",
                "",
                "| Subsystem | Metric | L0 Spec | L1 Measured |",
                "| --- | --- | --- | --- |",
                f"| CPU Memory | System STREAM Triad | {cpu_peak_label(cpu)} | **{_fmt(cpu_triad_gbps(l1), '.1f', ' GB/s')}** |",
            ]
        )
        for dt, tf in sorted(l1.cpu.compute_tflops.items()):
            lines.append(
                f"| CPU Compute | `{dt.upper()}` Matmul | {_fmt(cpu.derived_dense_tflops_spec.get(dt), '.2f', ' TFLOPS')} | **{tf:.2f} TFLOPS** |"
            )
        if l1.cpu.bpe_tokenizer_mtok_per_s is not None:
            lines.append(
                f"| CPU Host Feed | Synthetic Rust BPE Tokenizer | n/a | **{l1.cpu.bpe_tokenizer_mtok_per_s:.1f} Mtok/s** |"
            )

        if l1.gpu is not None:
            gpu0 = l0.gpus[0] if l0.gpus else None
            lines.append(
                f"| GPU Memory | BabelStream Triad | {_fmt(gpu0.derived_mem_bw_spec_gbps if gpu0 else None, '.1f', ' GB/s')} | **{l1.gpu.hbm_triad_gbps:.1f} GB/s** |"
            )
            for dt, tf in l1.gpu.mamf_tflops.items():
                spec_tf = gpu0.derived_dense_tflops_spec.get(dt) if gpu0 else None
                lines.append(
                    f"| GPU Compute | `{dt.upper()}` Dense MAMF | {_fmt(spec_tf, '.1f', ' TFLOPS')} | **{tf:.1f} TFLOPS** |"
                )

        if l1.interconnect is not None:
            ic = l1.interconnect
            lines.append(
                f"| Host-GPU PCIe | Pinned H2D / D2H | PCIe | **{ic.host_to_device_pinned_gbps:.1f} / {ic.device_to_host_pinned_gbps:.1f} GB/s** |"
            )
            if ic.p2p_bidir_median_gbps is not None:
                lines.append(
                    f"| Inter-GPU P2P | `{len(l0.gpus)}x{len(l0.gpus)}` Unidir / Bidir Median (`{ic.fabric_type}`) | Mesh | **{_fmt(ic.p2p_unidir_median_gbps, '.1f')} / {ic.p2p_bidir_median_gbps:.1f} GB/s** (symmetry `{_fmt(ic.p2p_symmetry_ratio, '.1%')}`) |"
                )

        if l1.stability is not None:
            st = l1.stability
            lines.append(
                f"| Thermal and ECC | `{st.duration_seconds:.0f}s` Coupled Tensor+Memory Burn | `<=3.5%` droop | droop **{_fmt(st.clock_droop_pct, '+.2f', '%')}** · max temp `{_fmt(st.max_temp_c, '.1f', ' C')}` · ECC `{st.ecc_new_uncorrected}` |"
            )

        if samples := gemm_rows(bundle):
            lines.extend(
                [
                    "",
                    "### GEMM Shape Sweep",
                    "",
                    GEMM_NOTE,
                    "",
                    "| " + " | ".join(GEMM_HEADERS) + " |",
                    "| " + " | ".join(["---"] * len(GEMM_HEADERS)) + " |",
                ]
            )
            lines.extend("| " + " | ".join(row) + " |" for row in samples)

        if l1.collectives is not None and l1.collectives.rows:
            lines.extend(
                [
                    "",
                    "### Inter-GPU Collective Communication Curve",
                    "",
                    "| Collective | Payload Size | Role | Latency | algbw | busbw | p99/p50 |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for r in l1.collectives.rows:
                lines.append(
                    f"| `{r.collective}` | `{size_label(r.size_bytes)}` | {r.label or '-'} | `{collective_latency(r)}` | {r.algbw_gbps:.1f} GB/s | **{r.busbw_gbps:.1f} GB/s** | {_fmt(r.jitter_p99_over_p50, '.2f', 'x')} |"
                )

        if l1.filesystems:
            lines.extend(
                [
                    "",
                    "## 3. Filesystem Cold (O_DIRECT) vs. Warm (Page-Cache) Benchmark",
                    "",
                    "| Mountpoint | FS Type | Seq Read 4M Cold | Seq Read 4M Warm | Warm/Cold | Seq Write O_DIRECT | Write + fsync | Rand 4K Read Cold | Metadata Create / Unlink |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for fs in l1.filesystems:
                iops_col = (
                    f"{fs.rand_read_4k_cold_iops / 1000:.1f}k IOPS (`p99 {_fmt(fs.rand_read_4k_cold_p99_us, '.0f', ' us')}`)"
                    if fs.rand_read_4k_cold_iops is not None
                    else "n/a"
                )
                lines.append(
                    f"| `{fs.mountpoint}` | `{fs.fstype}` | **{_fmt(fs.seq_read_4m_cold_gbps, '.2f', ' GB/s')}** | {fs.seq_read_4m_warm_gbps:.2f} GB/s | `{_fmt(fs.warm_over_cold_read_ratio, '.1f', 'x')}` | **{_fmt(fs.seq_write_4m_odirect_gbps, '.2f', ' GB/s')}** | **{fs.seq_write_4m_buffered_fsync_gbps:.2f} GB/s** | {iops_col} | **{fs.meta_create_files_per_s:,.0f} / {fs.meta_unlink_files_per_s:,.0f} f/s** |"
                )

    if bundle.l2 is not None and (bundle.l2.ops or bundle.l2.comm_overlaps):
        lines.extend(
            [
                "",
                "## 4. Isolated Qwen3-1.7B Operators and Compute-Comm Overlap (L2)",
            ]
        )
        if bundle.l2.ops:
            lines.extend(
                [
                    "",
                    "| Operator | Shape | Dtype | AI (FLOP/B) | p50 / p99 / max (µs) | CV | Samples / timed ms | Throughput | L1 Kernel Eff |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for op in bundle.l2.ops:
                lines.append(
                    f"| `{op.op_name}` | `{op.shape_desc}` | `{op.dtype}` | {op.arithmetic_intensity:.1f} | {operator_latency(op.timing)} | {op.timing.cv_pct:.2f}% | {op.timing.iters} / {op.timing.measured_ms:.2f} | **{operator_throughput(op)}** | {_fmt(op.kernel_efficiency_pct, '.1f', '%')} |"
                )
        if bundle.l2.comm_overlaps:
            lines.extend(
                [
                    "",
                    "### Concurrent GEMM x Inter-GPU Collective Overlap",
                    "",
                    "| Overlap Case | GEMM Alone | Comm Alone | Concurrent | Overlap Efficiency | SM Contention |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for ov in bundle.l2.comm_overlaps:
                lines.append(
                    f"| {ov.label} | {ov.gemm_alone_ms:.3f} ms | {ov.comm_alone_ms:.3f} ms | **{ov.concurrent_ms:.3f} ms** | **{ov.overlap_efficiency_pct:.1f}%** | `+{ov.sm_contention_slowdown_pct:.2f}%` |"
                )

    if bundle.l4 is not None and (bundle.l4.train_rows or bundle.l4.infer_rows):
        lines.extend(
            [
                "",
                "## 5. Canonical Qwen3-1.7B End-to-End Training and Inference (L4)",
            ]
        )
        if bundle.l4.train_rows:
            lines.extend(
                [
                    "",
                    "### Training: Single-GPU vs. DP=N Data-Parallel Scaling",
                    "",
                    "| Parallel Mode | Dtype | Shape (B, S, GA) | Activation checkpointing | Time / Micro-Step | Forward / Backward / AdamW (ms per step) | Step CV | Tok/s/GPU | Node Tok/s | Empirical-MFU | Spec-MFU | Weak-Scaling | Exposed Comm |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for tr in bundle.l4.train_rows:
                pm = (
                    "1-GPU"
                    if tr.parallel_mode == "single_gpu"
                    else f"DP{tr.world_size} {tr.parallel_mode.upper()}"
                )
                ws = _fmt(tr.weak_scaling_efficiency_pct, ".1f", "%")
                ec = _fmt(tr.exposed_comm_ms, "+.2f" if tr.world_size > 1 else ".2f", " ms")
                lines.append(
                    f"| `{pm}` | `{tr.dtype}` | `({tr.micro_batch_size}, {tr.seq_len}, {tr.grad_accum_steps})` {batch_label(tr)} | {'yes' if tr.checkpointed else 'no'} | {tr.time_per_micro_step_ms:.2f} ms | {training_phases(tr)} | {tr.timing.cv_pct:.2f}% | **{tr.tokens_per_sec_per_gpu:,.1f}** | **{tr.tokens_per_sec_node:,.1f}** | **{_fmt(tr.empirical_mfu_pct, '.1f', '%')}** | {_fmt(tr.spec_mfu_pct, '.1f', '%')} | **{ws}** | {ec} |"
                )
        if bundle.l4.infer_rows:
            lines.extend(
                [
                    "",
                    "### Inference: Prefill (TTFT) and Decode (TPOT)",
                    "",
                    "| Phase | Dtype (KV) | Batch x Context | TTFT / TPOT (p50 / p99) | CV | L3 / Error | Tok/s/GPU | Node Tok/s | Empirical Efficiency |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for ir in bundle.l4.infer_rows:
                name, eff = ir.empirical_efficiency
                lines.append(
                    f"| `{ir.phase}` | `{ir.dtype}` (`{ir.kv_dtype}`) | `B={ir.batch_size}, S={ir.seq_or_context_len}` {batch_label(ir)} | **{ir.timing.p50_ms:.2f}** / {ir.timing.p99_ms:.2f} ms | {ir.timing.cv_pct:.2f}% | {inference_prediction(bundle.l3, ir)} | **{ir.tokens_per_sec_per_gpu:,.1f}** | **{ir.tokens_per_sec_node:,.1f}** | **{_fmt(eff, '.1f', '%')}** {name} |"
                )

    waterfalls = bundle.l3.match_waterfalls(bundle.l4) if bundle.l3 else {}
    if bundle.l3 is not None and (bundle.l3.ridge_points or waterfalls):
        lines.extend(
            [
                "",
                "## 6. Empirical Roofline and Step-Time Breakdown (L0 → L4)",
            ]
        )
        if bundle.l3.ridge_points:
            lines.extend(
                [
                    "",
                    "| Dtype | Empirical MAMF | Empirical BW | Empirical Ridge (AI*) | L0 Spec Ridge |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for rp in bundle.l3.ridge_points:
                lines.append(
                    f"| `{rp.dtype}` | {rp.empirical_mamf_tflops:.1f} TFLOPS | {rp.empirical_bw_gbps:.1f} GB/s | **{rp.empirical_ridge_flop_per_byte:.1f} FLOP/B** | {_fmt(rp.spec_ridge_flop_per_byte, '.1f', ' FLOP/B')} |"
                )
        if waterfalls:
            lines.extend(["", STEP_TIME_NOTE])
        for wf_key, (wf, _) in waterfalls.items():
            tot = max(wf.l4_measured_ms, 1e-6)
            lines.extend(
                [
                    "",
                    f"### Where Does Training Step Time Go? (`{wf_key}`)",
                    "",
                    (
                        f"L3 white-box prediction: `{wf.l3_predicted_ms:.2f} ms` "
                        f"(signed prediction error: `{wf.l3_to_l4_residual_pct:+.2f}%`)."
                    ),
                    "",
                    "| Component | Time (ms) | Share of L4 | What It Means |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for comp in step_time_components(wf):
                ms_txt = f"{comp.ms:+.2f}" if comp.kind == "delta" else f"{comp.ms:.2f}"
                if comp.kind == "total":
                    lines.append(
                        f"| **{comp.label}** | **{ms_txt}** | **100.0%** | {comp.meaning} |"
                    )
                else:
                    lines.append(
                        f"| {comp.label} | {ms_txt} | {comp.ms / tot * 100:.1f}% | {comp.meaning} |"
                    )

    lines.extend(["", "## 7. Actionable Findings and Remediations", ""])
    if not bundle.anomalies:
        lines.append(
            "- **HEALTHY**: Zero hardware, interconnect, filesystem, or runtime anomalies detected."
        )
    else:
        for a in bundle.anomalies:
            lines.append(
                f"- **`[{a.severity.upper()}] {a.code}`** (`{a.target}`): {a.detail} **Remediation**: {a.remediation}"
            )

    lines.append("")
    return "\n".join(lines)
