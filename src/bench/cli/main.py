"""Agent-native and human-friendly Typer CLI (`bench probe|doctor|run|report|compare`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console

from bench import __version__
from bench.config import (
    enforce_offline_env,
    list_reference_cards,
    list_suites,
    load_benchmark_config,
    load_model_spec,
    load_reference_card,
)
from bench.core.models import ExitCode
from bench.core.orchestrator import execute_benchmark_run
from bench.probe import run_l0_probe
from bench.reporting import (
    compare_run_to_reference,
    compare_runs,
    generate_html_report,
    generate_markdown_report,
    load_run_bundle,
    render_comparison_terminal,
    render_probe_summary,
    render_run_dashboard,
)
from bench.runners.plugins import find_external_binary, module_available, prepare_triton

app = typer.Typer(
    name="bench",
    help="Hardware-agnostic L0->L4 LLM Training & Inference Benchmark Framework.",
    no_args_is_help=True,
    add_completion=False,
)


def _parse_mounts_arg(fs_mounts: str | None) -> tuple[str, ...] | Literal["auto"] | None:
    if fs_mounts is None:
        return None
    cleaned = fs_mounts.strip()
    if not cleaned or cleaned.lower() == "auto":
        return "auto"
    parts = tuple(p.strip() for p in cleaned.split(",") if p.strip())
    return parts or "auto"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"bench {__version__}")
        raise typer.Exit(0)


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show bench version and exit.",
        ),
    ] = False,
) -> None:
    """Closed-Loop L0->L4 LLM Infrastructure Benchmark CLI."""


@app.command("probe")
def probe_cmd(
    fs_mounts: Annotated[
        str | None,
        typer.Option("--fs-mounts", help="Target mountpoints ('auto' or comma-separated paths)."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional YAML/TOML configuration file."),
    ] = None,
    overrides: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Dot-notation config overrides (key.subkey=val)."),
    ] = None,
    json_mode: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-parseable JSON to stdout."),
    ] = False,
) -> None:
    """Discover CPU, GPUs, PCIe/NVLink/xGMI topology, mounts, NICs, and confounding OS/env settings."""
    err_console = Console(stderr=True)
    out_console = Console()
    try:
        cfg = load_benchmark_config(
            config_path=config_path,
            dot_overrides=overrides or (),
            fs_mounts=_parse_mounts_arg(fs_mounts),
        )
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        if json_mode:
            typer.echo(
                json.dumps({"error": str(exc), "exit_code": int(ExitCode.PREFLIGHT_BLOCKED)})
            )
        else:
            err_console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(int(ExitCode.PREFLIGHT_BLOCKED)) from exc

    try:
        l0, anomalies = run_l0_probe(cfg)
    except Exception as exc:
        if json_mode:
            typer.echo(
                json.dumps({"error": str(exc), "exit_code": int(ExitCode.PREFLIGHT_BLOCKED)})
            )
        else:
            err_console.print(f"[bold red]Hardware probe failed:[/bold red] {exc}")
        raise typer.Exit(int(ExitCode.PREFLIGHT_BLOCKED)) from exc

    has_warn = any(a.severity in {"warning", "critical"} for a in anomalies)
    code = int(ExitCode.COMPLETED_WITH_WARNINGS if has_warn else ExitCode.HEALTHY)

    if json_mode:
        payload = {
            "exit_code": code,
            "l0": l0.model_dump(mode="json"),
            "anomalies": [a.model_dump(mode="json") for a in anomalies],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        render_probe_summary(l0, anomalies, console=out_console)

    raise typer.Exit(code)


@app.command("doctor")
def doctor_cmd(
    json_mode: Annotated[
        bool,
        typer.Option("--json", help="Emit structured readiness check as JSON."),
    ] = False,
) -> None:
    """Verify offline readiness, Python/PyTorch/Triton packages, external tools, and YAML schemas."""
    offline_vars = enforce_offline_env()
    suites = list_suites()
    refs = list_reference_cards()
    model_spec = load_model_spec("qwen3_1_7b")

    torch_info: dict[str, Any] = {"installed": False, "cuda_available": False, "device_count": 0}
    if module_available("torch"):
        import torch

        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "rocm_hip": getattr(torch.version, "hip", None),
        }

    optional_pkgs = {
        pkg: module_available(pkg)
        for pkg in ("triton", "liger_kernel", "torchao", "cuda.core", "pynvml", "amdsmi")
    }
    external_bins = {
        tool: find_external_binary(tool)
        for tool in ("g++", "nvcc", "hipcc", "fio", "ib_write_bw", "all_reduce_perf", "numactl")
    }

    jit_error = None
    if torch_info["cuda_available"]:
        try:
            external_bins["ptxas"] = prepare_triton()
        except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            jit_error = str(exc)

    ready = jit_error is None and (
        bool(torch_info["installed"]) and bool(suites) and model_spec.total_params == 1_720_574_976
    )
    code = int(ExitCode.HEALTHY if ready else ExitCode.PREFLIGHT_BLOCKED)
    report = {
        "ready": ready,
        "jit_error": jit_error,
        "exit_code": code,
        "python": sys.version.split()[0],
        "offline_env": offline_vars,
        "torch": torch_info,
        "optional_packages": optional_pkgs,
        "external_binaries": external_bins,
        "validated_suites": suites,
        "reference_cards": refs,
        "canonical_model": model_spec.model_id,
    }
    if json_mode:
        typer.echo(json.dumps(report, indent=2))
    else:
        console = Console()
        console.print(f"[bold]bench doctor[/bold] · ready={ready} · Python {report['python']}")
        if jit_error:
            console.print(jit_error, markup=False)
        console.print(f"  PyTorch          : {torch_info}")
        console.print(f"  Optional Modules : {optional_pkgs}")
        console.print(f"  External Tools   : { {k: bool(v) for k, v in external_bins.items()} }")
        console.print(f"  Validated Suites : {suites} · Ref Cards: {refs}")
    raise typer.Exit(code)


@app.command("run")
def run_cmd(
    suite: Annotated[
        str | None,
        typer.Option(
            "--suite",
            "-s",
            help="Suite preset ('quick', 'standard', 'micro-only', 'burn-in', or 'auto').",
        ),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional YAML/TOML configuration file."),
    ] = None,
    overrides: Annotated[
        list[str] | None,
        typer.Option(
            "--override", "-o", help="Dot-notation config overrides (e.g. workload.dtypes=[bf16])."
        ),
    ] = None,
    fs_mounts: Annotated[
        str | None,
        typer.Option("--fs-mounts", help="Target mountpoints ('auto' or comma-separated paths)."),
    ] = None,
    ref: Annotated[
        str | None,
        typer.Option(
            "--ref", help="Optional reference card ID from configs/reference_catalog/ to overlay."
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Root directory for immutable run output bundles."),
    ] = None,
    run_name: Annotated[
        str | None,
        typer.Option("--run-name", help="Custom run identifier tag ('auto' uses hostname)."),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Non-interactive autonomous execution mode."),
    ] = False,
    json_mode: Annotated[
        bool,
        typer.Option("--json", help="Emit compact AgentDigest JSON to stdout."),
    ] = False,
) -> None:
    """Execute the closed-loop L0->L4 benchmark suite with guaranteed scratch cleanup."""
    _ = yes  # Non-interactive execution is always safe; flag accepted for agent ergonomics.
    err_console = Console(stderr=True)
    out_console = Console()

    try:
        cfg = load_benchmark_config(
            suite=suite,
            config_path=config_path,
            dot_overrides=overrides or (),
            fs_mounts=_parse_mounts_arg(fs_mounts),
            reference_card=ref,
            output_dir=output_dir,
            run_name=run_name,
        )
        ref_card = load_reference_card(cfg.reference_card) if cfg.reference_card else None
        l1 = cfg.stages.l1_micro
        if (
            (l1.enabled and (l1.run_gpu or l1.stability.enabled))
            or cfg.stages.l2_opbench.enabled
            or cfg.stages.l4_llm.enabled
        ):
            prepare_triton()
    except (
        ImportError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        if json_mode:
            typer.echo(
                json.dumps({"error": str(exc), "exit_code": int(ExitCode.PREFLIGHT_BLOCKED)})
            )
        else:
            err_console.print(f"[bold red]Preflight error:[/bold red] {exc}")
        raise typer.Exit(int(ExitCode.PREFLIGHT_BLOCKED)) from exc

    try:
        bundle, run_dir = execute_benchmark_run(
            cfg,
            console=None if json_mode else out_console,
            json_mode=json_mode,
        )
    except Exception as exc:
        if json_mode:
            typer.echo(json.dumps({"error": str(exc), "exit_code": int(ExitCode.RUNTIME_FAILED)}))
        else:
            err_console.print(f"[bold red]Benchmark execution failed:[/bold red] {exc}")
        raise typer.Exit(int(ExitCode.RUNTIME_FAILED)) from exc

    comp_payload: dict[str, Any] | None = None
    if ref_card is not None:
        comp = compare_run_to_reference(bundle, ref_card)
        comp_payload = comp.model_dump(mode="json")
        if not json_mode:
            render_comparison_terminal(comp, console=out_console)

    if json_mode:
        out_data = bundle.digest.model_dump(mode="json")
        out_data["run_dir"] = str(run_dir)
        if comp_payload is not None:
            out_data["reference_comparison"] = comp_payload
        typer.echo(json.dumps(out_data, indent=2))

    raise typer.Exit(bundle.digest.exit_code)


@app.command("report")
def report_cmd(
    run_path: Annotated[
        Path,
        typer.Argument(help="Run directory (e.g. runs/latest) or path to results.json."),
    ],
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Destination directory for regenerated reports (defaults to run directory).",
        ),
    ] = None,
    fmt: Annotated[
        str,
        typer.Option("--format", help="Comma-separated formats: html,md,terminal (or 'all')."),
    ] = "all",
    json_mode: Annotated[
        bool,
        typer.Option("--json", help="Emit regenerated artifact paths as JSON."),
    ] = False,
) -> None:
    """Regenerate `summary.md`, offline `report.html`, and terminal summary from a saved run."""
    err_console = Console(stderr=True)
    try:
        bundle = load_run_bundle(run_path)
    except (FileNotFoundError, ValidationError) as exc:
        if json_mode:
            typer.echo(
                json.dumps({"error": str(exc), "exit_code": int(ExitCode.PREFLIGHT_BLOCKED)})
            )
        else:
            err_console.print(f"[bold red]Failed to load run bundle:[/bold red] {exc}")
        raise typer.Exit(int(ExitCode.PREFLIGHT_BLOCKED)) from exc

    base_dir = out_dir or (run_path if run_path.is_dir() else run_path.parent)
    base_dir.mkdir(parents=True, exist_ok=True)
    formats = {f.strip().lower() for f in fmt.split(",") if f.strip()}
    if "all" in formats:
        formats = {"html", "md", "terminal"}

    written: dict[str, str] = {}
    if "md" in formats:
        md_p = base_dir / "summary.md"
        md_p.write_text(generate_markdown_report(bundle), encoding="utf-8")
        written["summary_md"] = str(md_p)
    if "html" in formats:
        html_p = base_dir / "report.html"
        html_p.write_text(generate_html_report(bundle), encoding="utf-8")
        written["report_html"] = str(html_p)

    if json_mode:
        typer.echo(json.dumps({"run_id": bundle.manifest.run_id, "written": written}, indent=2))
    elif "terminal" in formats:
        render_run_dashboard(bundle, run_dir=base_dir, console=Console())

    raise typer.Exit(int(ExitCode.HEALTHY))


@app.command("compare")
def compare_cmd(
    run_a: Annotated[
        Path,
        typer.Argument(help="Target run directory or results.json."),
    ],
    run_b: Annotated[
        Path | None,
        typer.Argument(help="Optional baseline run directory or results.json."),
    ] = None,
    ref: Annotated[
        str | None,
        typer.Option(
            "--ref", help="Optional reference catalog ID (e.g. nvidia_b300_sxm, amd_mi355x)."
        ),
    ] = None,
    fail_on_env_drift: Annotated[
        bool,
        typer.Option(
            "--fail-on-env-drift", help="Exit with code 2 when environment fingerprints differ."
        ),
    ] = False,
    json_mode: Annotated[
        bool,
        typer.Option("--json", help="Emit structured comparison payload as JSON."),
    ] = False,
) -> None:
    """Compare two benchmark runs or compare a run against a reference catalog card."""
    err_console = Console(stderr=True)
    if (run_b is None and ref is None) or (run_b is not None and ref is not None):
        msg = "Provide exactly one comparison baseline: either <run_b> positional path OR --ref <card_id>."
        if json_mode:
            typer.echo(json.dumps({"error": msg, "exit_code": int(ExitCode.PREFLIGHT_BLOCKED)}))
        else:
            err_console.print(f"[bold red]{msg}[/bold red]")
        raise typer.Exit(int(ExitCode.PREFLIGHT_BLOCKED))

    try:
        bundle_a = load_run_bundle(run_a)
        if ref is not None:
            ref_card = load_reference_card(ref)
            comp = compare_run_to_reference(bundle_a, ref_card)
        else:
            assert run_b is not None
            bundle_b = load_run_bundle(run_b)
            comp = compare_runs(bundle_a, bundle_b)
    except (FileNotFoundError, ValidationError) as exc:
        if json_mode:
            typer.echo(
                json.dumps({"error": str(exc), "exit_code": int(ExitCode.PREFLIGHT_BLOCKED)})
            )
        else:
            err_console.print(f"[bold red]Comparison load error:[/bold red] {exc}")
        raise typer.Exit(int(ExitCode.PREFLIGHT_BLOCKED)) from exc

    code = int(
        ExitCode.COMPLETED_WITH_WARNINGS
        if (fail_on_env_drift and comp.has_env_drift)
        else ExitCode.HEALTHY
    )
    if json_mode:
        payload = comp.model_dump(mode="json")
        payload["exit_code"] = code
        typer.echo(json.dumps(payload, indent=2))
    else:
        render_comparison_terminal(comp, console=Console())

    raise typer.Exit(code)
