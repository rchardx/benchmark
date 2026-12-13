"""Public reporting, artifact export, and run-comparison APIs."""

from __future__ import annotations

from bench.reporting.compare import (
    ComparisonResult,
    EnvDriftItem,
    MetricDiffRow,
    compare_run_to_reference,
    compare_runs,
    load_run_bundle,
    render_comparison_terminal,
)
from bench.reporting.exporter import (
    MAX_AGENT_DIGEST_BYTES,
    build_discovered_hardware_summary,
    build_headline_kpis,
    export_run_bundle,
    make_agent_digest,
)
from bench.reporting.html_report import generate_html_report
from bench.reporting.markdown_report import generate_markdown_report
from bench.reporting.terminal import render_probe_summary, render_run_dashboard

__all__ = [
    "MAX_AGENT_DIGEST_BYTES",
    "ComparisonResult",
    "EnvDriftItem",
    "MetricDiffRow",
    "build_discovered_hardware_summary",
    "build_headline_kpis",
    "compare_run_to_reference",
    "compare_runs",
    "export_run_bundle",
    "generate_html_report",
    "generate_markdown_report",
    "load_run_bundle",
    "make_agent_digest",
    "render_comparison_terminal",
    "render_probe_summary",
    "render_run_dashboard",
]
