"""Rich terminal dashboard renderer for L0 probe and L0->L4 benchmark runs."""

from __future__ import annotations

from collections.abc import Sequence
from io import StringIO
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from bench.core.models import Anomaly, BenchmarkRunBundle, L0ProbeResult
from bench.reporting.markdown_report import batch_label
from bench.reporting.metrics import (
    collective_latency,
    cpu_peak_label,
    cpu_triad_gbps,
    percent_of_peak,
    size_label,
    training_phases,
)
from bench.reporting.metrics import format_metric as _fmt
from bench.reporting.step_time import step_time_components


def _bar(fraction: float, width: int = 28) -> str:
    clamped = max(0.0, min(1.0, fraction))
    filled = round(clamped * width)
    return "█" * filled + "░" * (width - filled)


def render_probe_summary(
    l0: L0ProbeResult,
    anomalies: Sequence[Anomaly] = (),
    *,
    console: Console | None = None,
) -> str:
    """Render L0 hardware discovery, mounts, NICs, and environment fingerprint summary."""
    buf = StringIO()
    rec_console = Console(file=buf, width=108, force_terminal=False, color_system=None)
    targets = [rec_console] + ([console] if console is not None else [])

    fp = l0.fingerprint
    cpu = l0.cpu
    gpu_summary = (
        f"{len(l0.gpus)}x {l0.gpus[0].name} ({l0.gpus[0].arch_code}, "
        f"SM/CUs={l0.gpus[0].active_sm_cu_count or l0.gpus[0].reported_sm_cu_count}, "
        f"VRAM={l0.gpus[0].vram_total_bytes / (1024**3):.1f} GiB, "
        f"LLC={l0.gpus[0].l2_or_llc_bytes / (1024**2):.1f} MiB)"
        if l0.gpus
        else "None (CPU-only mode)"
    )

    header_lines = [
        f"Host      : {fp.hostname} · {fp.os_release} (kernel {fp.kernel_version}) · Backend={l0.backend}",
        f"CPU       : {cpu.sockets}x {cpu.brand} ({cpu.physical_cores}C/{cpu.logical_cpus}T, NUMA={cpu.numa_nodes}, gov={fp.cpu_governor or 'n/a'})",
        f"GPUs      : {gpu_summary}",
        f"Software  : Python {fp.python_version} · PyTorch {fp.torch_version or 'n/a'} · Triton {fp.triton_version or 'n/a'} · Driver {fp.gpu_driver_version or 'n/a'}",
    ]
    panel = Panel(
        "\n".join(header_lines),
        title="bench probe · Dynamic Hardware & Environment Discovery",
        expand=False,
    )

    mount_tbl = Table(title="Discovered Writable Mountpoints", expand=False)
    mount_tbl.add_column("Mountpoint")
    mount_tbl.add_column("FS Type")
    mount_tbl.add_column("Device")
    mount_tbl.add_column("Free / Total GiB", justify="right")
    mount_tbl.add_column("Traits")
    for m in l0.mounts:
        traits = []
        if m.is_ram_backed:
            traits.append("RAM-backed")
        if m.is_network_fs:
            traits.append("Network-FS")
        if not traits:
            traits.append("Local-Block")
        mount_tbl.add_row(
            m.mountpoint,
            m.fstype,
            m.device,
            f"{m.free_bytes / (1024**3):.1f} / {m.total_bytes / (1024**3):.1f}",
            ", ".join(traits),
        )

    for c in targets:
        c.print(panel)
        if l0.mounts:
            c.print(mount_tbl)
        if anomalies:
            c.print(f"\nPreflight Findings ({len(anomalies)}):")
            for idx, a in enumerate(anomalies, 1):
                c.print(
                    f"  {idx}. [{a.severity.upper()}:{a.code}] ({a.target}) {a.detail} -> {a.remediation}"
                )

    return buf.getvalue()


def render_run_dashboard(
    bundle: BenchmarkRunBundle,
    *,
    run_dir: Path | None = None,
    console: Console | None = None,
) -> str:
    """Render the complete L0->L4 terminal acceptance dashboard."""
    buf = StringIO()
    rec_console = Console(file=buf, width=114, force_terminal=False, color_system=None)
    targets = [rec_console] + ([console] if console is not None else [])

    l0 = bundle.l0
    fp = l0.fingerprint
    cpu = l0.cpu
    dg = bundle.digest

    gpu_line = (
        f"{len(l0.gpus)}x {l0.gpus[0].name} ({l0.gpus[0].arch_code}, "
        f"{l0.gpus[0].active_sm_cu_count or l0.gpus[0].reported_sm_cu_count} active SM/CUs, "
        f"{l0.gpus[0].vram_total_bytes / 1e9:.1f} GB VRAM, "
        f"{l0.gpus[0].l2_or_llc_bytes / (1024**2):.0f} MiB LLC)"
        if l0.gpus
        else "CPU-only host (0 GPUs)"
    )
    nic_line = (
        f"Fabric={fp.p2p_fabric_type or 'host'} · NICs={len(l0.nics)} "
        f"({l0.nics[0].name} {l0.nics[0].active_rate_gbps or 'n/a'}G)"
        if l0.nics
        else f"Fabric={fp.p2p_fabric_type or 'single-node'}"
    )
    header_text = "\n".join(
        [
            f"Run ID   : {bundle.manifest.run_id}   Exit Code : {dg.exit_code} ({dg.status})",
            f"Host     : {fp.hostname} · {fp.os_release} ({fp.kernel_version}) · {cpu.sockets}x {cpu.brand} ({cpu.physical_cores}C/{cpu.logical_cpus}T, gov={fp.cpu_governor or 'n/a'})",
            f"GPUs     : {gpu_line}",
            f"Network  : {nic_line}",
            f"LLM Mode : Qwen3-1.7B (1.721B, d=2048, 16Q:8KV) · 100% Offline Synthetic · Residual Scratch: {dg.residual_scratch_bytes} B",
        ]
    )

    renderables: list[object] = [
        Panel(header_text, title="bench · Autonomous LLM Infrastructure Acceptance", expand=False)
    ]

    # [1A] CPU & GPU Hardware Ceilings
    if bundle.l1 is not None:
        l1 = bundle.l1
        t1a = Table(
            title="1A. Empirical Hardware Ceiling Scorecard (L0 Spec vs. L1 Measured)",
            expand=False,
        )
        t1a.add_column("Subsystem")
        t1a.add_column("Metric")
        t1a.add_column("L0 Spec", justify="right")
        t1a.add_column("L1 Measured", justify="right")
        t1a.add_column("Efficiency", justify="right")

        cpu_bw_spec = cpu.derived_mem_bw_spec_gbps
        bandwidth = cpu_triad_gbps(l1)
        t1a.add_row(
            f"CPU ({cpu.physical_cores}C)",
            "System Memory STREAM Triad",
            cpu_peak_label(cpu),
            _fmt(bandwidth, ".1f", " GB/s"),
            _fmt(percent_of_peak(bandwidth, cpu_bw_spec), ".1f", "%"),
        )
        for dt, tf in sorted(l1.cpu.compute_tflops.items()):
            c_spec = cpu.derived_dense_tflops_spec.get(dt)
            t1a.add_row(
                f"CPU ({cpu.physical_cores}C)",
                f"CPU {dt.upper()} Matmul",
                _fmt(c_spec, ".2f", " TFLOPS"),
                f"{tf:.2f} TFLOPS",
                _fmt(percent_of_peak(tf, c_spec), ".1f", "%"),
            )

        if l1.gpu is not None:
            g0 = l0.gpus[0] if l0.gpus else None
            for dt, tf in l1.gpu.mamf_tflops.items():
                g_spec = g0.derived_dense_tflops_spec.get(dt) if g0 else None
                t1a.add_row(
                    "GPU Compute",
                    f"{dt.upper()} Dense MAMF (per GPU)",
                    _fmt(g_spec, ".1f", " TFLOPS"),
                    f"{tf:.1f} TFLOPS",
                    _fmt(percent_of_peak(tf, g_spec), ".1f", "%"),
                )
            hbm_spec = g0.derived_mem_bw_spec_gbps if g0 else None
            t1a.add_row(
                "GPU Memory",
                "BabelStream Triad",
                _fmt(hbm_spec, ".1f", " GB/s"),
                f"{l1.gpu.hbm_triad_gbps:.1f} GB/s",
                _fmt(percent_of_peak(l1.gpu.hbm_triad_gbps, hbm_spec), ".1f", "%"),
            )

        if l1.interconnect is not None:
            ic = l1.interconnect
            t1a.add_row(
                "Host<->GPU PCIe",
                "Pinned H2D / D2H",
                "PCIe link",
                f"{ic.host_to_device_pinned_gbps:.1f} / {ic.device_to_host_pinned_gbps:.1f} GB/s",
                ic.fabric_type,
            )

        if l1.stability is not None:
            st = l1.stability
            droop_str = _fmt(st.clock_droop_pct, "+.2f", "%")
            t1a.add_row(
                "Thermal / ECC",
                f"{st.duration_seconds:.0f}s Power-Virus Burn",
                "0 ECC / <=3.5% droop",
                f"droop {droop_str} · ECC {st.ecc_new_uncorrected}",
                "PASS" if st.ecc_new_uncorrected == 0 and st.checksum_passed else "WARN",
            )
        renderables.append(t1a)

        # [1B] Inter-GPU Communication & L2 Overlap
        has_p2p = l1.interconnect is not None and l1.interconnect.p2p_bidir_median_gbps is not None
        has_coll = l1.collectives is not None and bool(l1.collectives.rows)
        has_ovlp = bundle.l2 is not None and bool(bundle.l2.comm_overlaps)
        if has_p2p or has_coll or has_ovlp:
            t1b = Table(
                title=f"1B. Inter-GPU Communication Matrix & Compute-Comm Overlap (N={max(1, len(l0.gpus))} GPUs)",
                expand=False,
            )
            t1b.add_column("Probe / Collective Operating Point")
            t1b.add_column("Latency", justify="right")
            t1b.add_column("algbw", justify="right")
            t1b.add_column("busbw / Overlap", justify="right")
            t1b.add_column("Min/med or p99/p50", justify="right")

            if has_p2p and l1.interconnect is not None:
                ic = l1.interconnect
                p2p_lat = (
                    f"{ic.p2p_latency_matrix_us[0][1]:.2f} us"
                    if len(ic.p2p_latency_matrix_us) >= 2 and len(ic.p2p_latency_matrix_us[0]) >= 2
                    else "n/a"
                )
                t1b.add_row(
                    f"P2P {len(l0.gpus)}x{len(l0.gpus)} Mesh Unidir / Bidir ({ic.fabric_type})",
                    p2p_lat,
                    _fmt(ic.p2p_unidir_median_gbps, ".1f", " GB/s"),
                    _fmt(ic.p2p_bidir_median_gbps, ".1f", " GB/s"),
                    _fmt(ic.p2p_symmetry_ratio, ".1%"),
                )
            if has_coll and l1.collectives is not None:
                for r in l1.collectives.rows:
                    lbl = f" ({r.label})" if r.label else ""
                    t1b.add_row(
                        f"{r.collective} · {size_label(r.size_bytes)}{lbl}",
                        collective_latency(r),
                        f"{r.algbw_gbps:.1f} GB/s",
                        f"{r.busbw_gbps:.1f} GB/s",
                        _fmt(r.jitter_p99_over_p50, ".2f", "x"),
                    )
            if has_ovlp and bundle.l2 is not None:
                for ov in bundle.l2.comm_overlaps:
                    t1b.add_row(
                        f"L2 Overlap: {ov.label}",
                        f"{ov.concurrent_ms * 1000:.1f} us",
                        f"gemm {ov.gemm_alone_ms:.3f}ms",
                        f"ovlp {ov.overlap_efficiency_pct:.1f}%",
                        f"SM +{ov.sm_contention_slowdown_pct:.2f}%",
                    )
            renderables.append(t1b)

        # [2] Filesystem Cold vs Warm Matrix
        if l1.filesystems:
            t2 = Table(
                title="2. Filesystem Speed Matrix (Cold Uncached O_DIRECT vs. Warm Page-Cache · Auto-Cleaned)",
                expand=False,
            )
            t2.add_column("Mountpoint (FS)")
            t2.add_column("4M Seq Read (Cold / Warm)", justify="right")
            t2.add_column("4M Write (O_DIRECT / fsync)", justify="right")
            t2.add_column("4K Rand R IOPS (p99)", justify="right")
            t2.add_column("Meta Create / Unlink", justify="right")
            for fs in l1.filesystems:
                cold_r = _fmt(fs.seq_read_4m_cold_gbps, ".2f")
                ratio = (
                    f" ({fs.warm_over_cold_read_ratio:.1f}x)"
                    if fs.warm_over_cold_read_ratio is not None
                    else ""
                )
                odir_w = _fmt(fs.seq_write_4m_odirect_gbps, ".2f")
                iops_s = (
                    f"{fs.rand_read_4k_cold_iops / 1000:.1f}k ({_fmt(fs.rand_read_4k_cold_p99_us, '.0f', ' us')})"
                    if fs.rand_read_4k_cold_iops is not None
                    else "n/a"
                )
                t2.add_row(
                    f"{fs.mountpoint} ({fs.fstype})",
                    f"{cold_r} / {fs.seq_read_4m_warm_gbps:.2f} GB/s{ratio}",
                    f"{odir_w} / {fs.seq_write_4m_buffered_fsync_gbps:.2f} GB/s",
                    iops_s,
                    f"{fs.meta_create_files_per_s:,.0f} / {fs.meta_unlink_files_per_s:,.0f} f/s",
                )
            renderables.append(t2)

    # [3A] & [3B] L4 Qwen3-1.7B Training (1-GPU vs DP=N) & Inference
    if bundle.l4 is not None:
        if bundle.l4.train_rows:
            t3a = Table(
                title="3A. Qwen3-1.7B Single-GPU vs. DP=N Training (100% Offline Synthetic)",
                expand=False,
            )
            t3a.add_column("Mode & Shape", min_width=18)
            t3a.add_column("Time / u-Step", justify="right")
            t3a.add_column("Fwd / Bwd / AdamW (ms/step)", justify="right")
            t3a.add_column("Tok/s/GPU", justify="right")
            t3a.add_column("Node Tok/s", justify="right")
            t3a.add_column("Emp-MFU (L0)", justify="right")
            t3a.add_column("Weak-Scale", justify="right")
            t3a.add_column("Exposed Comm", justify="right")
            for tr in bundle.l4.train_rows:
                mode_lbl = (
                    f"1-GPU {tr.dtype.upper()}"
                    if tr.parallel_mode == "single_gpu"
                    else f"DP{tr.world_size} {tr.parallel_mode.upper()} {tr.dtype.upper()}"
                )
                shape_lbl = f"(B_u={tr.micro_batch_size}, S={tr.seq_len}, ga={tr.grad_accum_steps})"
                l0_s = f" ({tr.spec_mfu_pct:.1f}%)" if tr.spec_mfu_pct is not None else ""
                t3a.add_row(
                    f"{mode_lbl} {shape_lbl}\n{batch_label(tr)}",
                    f"{tr.time_per_micro_step_ms:.2f} ms",
                    training_phases(tr),
                    f"{tr.tokens_per_sec_per_gpu:,.0f}",
                    f"{tr.tokens_per_sec_node:,.0f}",
                    _fmt(tr.empirical_mfu_pct, ".1f", "%") + l0_s,
                    _fmt(tr.weak_scaling_efficiency_pct, ".1f", "%"),
                    _fmt(tr.exposed_comm_ms, "+.2f" if tr.world_size > 1 else ".2f", " ms"),
                )
            renderables.append(t3a)

        if bundle.l4.infer_rows:
            t3b = Table(
                title="3B. Qwen3-1.7B Inference Matrix (Prefill TTFT & Decode TPOT)", expand=False
            )
            t3b.add_column("Phase & Precision")
            t3b.add_column("Batch x Context", justify="right", min_width=18)
            t3b.add_column("TTFT / TPOT (p50 / p99)", justify="right")
            t3b.add_column("Tok/s/GPU", justify="right")
            t3b.add_column("Node Tok/s", justify="right")
            t3b.add_column("Empirical Eff", justify="right")
            for ir in bundle.l4.infer_rows:
                name, eff = ir.empirical_efficiency
                t3b.add_row(
                    f"{ir.phase.capitalize()} · {ir.dtype.upper()}",
                    f"B={ir.batch_size}, S={ir.seq_or_context_len}\n{batch_label(ir)}",
                    f"{ir.latency_metric} {ir.timing.p50_ms:.2f} / {ir.timing.p99_ms:.2f} ms",
                    f"{ir.tokens_per_sec_per_gpu:,.0f}",
                    f"{ir.tokens_per_sec_node:,.0f}",
                    _fmt(eff, ".1f", f"% {name}"),
                )
            renderables.append(t3b)

    # [4] L0 -> L4 Step-Time Breakdown
    if bundle.l3 and (waterfalls := bundle.l3.match_waterfalls(bundle.l4)):
        wf_key, (wf, _) = next(iter(waterfalls.items()))
        tot = max(wf.l4_measured_ms, 1e-6)
        t4 = Table(title=f"4. Step-Time Breakdown (L0 -> L4) ({wf_key})", expand=False)
        t4.add_column("Component")
        t4.add_column("Share Bar")
        t4.add_column("Time (ms)", justify="right")
        t4.add_column("Share", justify="right")
        for comp in step_time_components(wf):
            ms_txt = f"{comp.ms:+.2f} ms" if comp.kind == "delta" else f"{comp.ms:.2f} ms"
            t4.add_row(comp.label, _bar(abs(comp.ms) / tot), ms_txt, f"{comp.ms / tot * 100:.1f}%")
        renderables.append(t4)

    for c in targets:
        for item in renderables:
            c.print(item)
        if bundle.anomalies:
            c.print(Text(f"\nACTIONABLE FINDINGS ({len(bundle.anomalies)}):"))
            for idx, a in enumerate(bundle.anomalies, 1):
                c.print(f"  {idx}. [{a.code}] ({a.severity.upper()} · {a.target}) {a.detail}")
                c.print(f"     Remediation: {a.remediation}")
        else:
            c.print(Text("\nHEALTHY: Zero hardware, fabric, or filesystem anomalies detected."))
        if run_dir is not None:
            c.print(
                f"Artifacts saved to {run_dir} (summary.md, report.html, agent_digest.json) · "
                f"Temp scratch cleaned ({dg.residual_scratch_bytes} B remaining)."
            )

    return buf.getvalue()
