"""Level 4 (L4) combined training and inference benchmark stage entry point."""

from __future__ import annotations

from bench.config.schemas import BenchmarkConfig, ModelSpec, StatisticalRigorConfig
from bench.core.models import Anomaly, L0ProbeResult, L1MicroResult, L4LLMResult, TrainRow
from bench.llmbench.infer import run_l4_inference
from bench.llmbench.train import run_l4_training
from bench.opbench.suite import prepare_liger_ops


def _timing_findings(result: L4LLMResult, stats: StatisticalRigorConfig) -> list[Anomaly]:
    """Summarize failed sampling criteria without filtering measured results."""
    findings = []
    for phase in ("train", "prefill", "decode"):
        rows = (
            result.train_rows
            if phase == "train"
            else [r for r in result.infer_rows if r.phase == phase]
        )
        failed = [r for r in rows if not r.timing.meets_requirements(stats)]
        if not failed:
            continue
        worst = max(failed, key=lambda r: r.timing.cv_pct)
        timing = worst.timing
        label = (
            f"{worst.regime_key} world={worst.world_size}"
            if isinstance(worst, TrainRow)
            else f"{worst.dtype} B={worst.batch_size} S={worst.seq_or_context_len}"
        )
        findings.append(
            Anomaly(
                code="L4_TIMING_UNCONVERGED",
                severity="warning" if timing.cv_pct > 10 else "info",
                target=f"l4_llm.{phase}",
                detail=(
                    f"{len(failed)}/{len(rows)} {phase} points missed sampling requirements. "
                    f"Highest CV: {label}, {timing.cv_pct:.2f}% over {timing.iters} samples "
                    f"({timing.measured_ms:.1f} ms); requested CV <= {stats.target_cv_pct:g}%, "
                    f">= {stats.min_measure_iters} samples and >= {stats.min_measure_ms:g} ms."
                ),
                remediation="Check device contention and peak memory. Repeat before comparing throughput or interpreting prediction errors.",
            )
        )
    return findings


def run_l4_llmbench(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None = None,
) -> tuple[L4LLMResult, list[Anomaly]]:
    """Execute L4 canonical synthetic Qwen3-1.7B end-to-end training and inference benchmarks."""
    if not cfg.stages.l4_llm.enabled:
        return L4LLMResult(model_id=model_spec.model_id), []

    cfg.enforce_offline_env()
    if l0.gpus and cfg.workload.use_liger_kernel:
        prepare_liger_ops()
    train_rows, train_anoms = run_l4_training(cfg, model_spec, l0, l1)
    infer_rows, infer_anoms = run_l4_inference(cfg, model_spec, l0, l1)

    result = L4LLMResult(model_id=model_spec.model_id, train_rows=train_rows, infer_rows=infer_rows)
    return result, [*train_anoms, *infer_anoms, *_timing_findings(result, cfg.workload.stats)]
