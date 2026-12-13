"""Single source of truth for the L0 -> L4 step-time breakdown shared by all report views."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bench.core.models import TrainRow, WaterfallBuckets


@dataclass(frozen=True)
class StepTimeComponent:
    """One bar of the step-time breakdown with its plain-English meaning and tuning levers."""

    label: str
    ms: float
    kind: str  # "base", "delta", or "total"
    meaning: str
    tuning: str


BASE_L0_LABEL = "L0 Datasheet Ideal"
BASE_L1_LABEL = "L1 Measured Hardware Floor"
TOTAL_LABEL = "= L4 Measured Step"

# (WaterfallBuckets field, label, physical meaning, what tunes it), in display order.
STEP_TIME_BUCKETS: tuple[tuple[str, str, str, str], ...] = (
    (
        "b1_thermal_clock_droop_ms",
        "+ Spec-to-empirical gap",
        "Difference between the specification and L1 compute/bandwidth floors. This does not isolate throttling.",
        "Check L1 convergence, clocks and the accuracy of the hardware specification.",
    ),
    (
        "b2_kernel_maturity_ms",
        "+ GEMM efficiency estimate",
        "Modeled cost above the L1 floor, scaled by the best matching L2 GEMM efficiency or an analytical estimate.",
        "Compare same-precision GEMMs with L1 at representative shapes.",
    ),
    (
        "b3_wave_epilogue_quant_ms",
        "+ Remaining modeled operator cost",
        "Remainder of the operator model, including attention, optimizer and shape effects. Not a direct measurement of tile waste.",
        "Check the L2 shapes, kernel paths and extrapolations.",
    ),
    (
        "b4_cpu_framework_launch_ms",
        "+ Estimated launch overhead",
        "Approximation from launch latency and estimated kernel count; omitted when latency is unknown.",
        "Compare a profile of eager execution with graph replay or compilation.",
    ),
    (
        "b5_exposed_comm_contention_ms",
        "+ Estimated DP communication",
        "Modeled collective time after estimated overlap and contention, not a trace of the training step.",
        "Compare isolated collective rates with concurrent compute and communication.",
    ),
    (
        "b6_mem_sync_residual_ms",
        "+ Unexplained prediction error",
        "Measured L4 median minus L3 prediction. A negative value means the model overpredicted time; neither sign identifies a cause.",
        "Check timing variation, checkpointing and memory pressure before profiling the step.",
    ),
)


def step_time_components(wf: WaterfallBuckets) -> list[StepTimeComponent]:
    """Return ordered breakdown bars: base floor, signed deltas, then the measured L4 total."""
    if wf.l0_ideal_ms is not None:
        out = [
            StepTimeComponent(
                BASE_L0_LABEL,
                wf.l0_ideal_ms,
                "base",
                "Larger of the modeled compute and memory times at specification rates.",
                "Check the specification and the modeled work and traffic.",
            )
        ]
        buckets = STEP_TIME_BUCKETS
    else:
        out = [
            StepTimeComponent(
                BASE_L1_LABEL,
                wf.l1_empirical_floor_ms,
                "base",
                "Larger of the modeled compute and memory times at L1 rates.",
                "Check the L1 measurements and the modeled work and traffic.",
            )
        ]
        buckets = STEP_TIME_BUCKETS[1:]
    for field, label, meaning, tuning in buckets:
        out.append(StepTimeComponent(label, float(getattr(wf, field)), "delta", meaning, tuning))
    out.append(
        StepTimeComponent(
            TOTAL_LABEL,
            wf.l4_measured_ms,
            "total",
            "Median end-to-end optimizer step measured on the real Qwen3-1.7B training loop.",
            "Sum of all components above.",
        )
    )
    return out


def match_train_row(key: str, rows: Sequence[TrainRow]) -> TrainRow | None:
    """Return the L4 training row for this exact waterfall regime."""
    return next((row for row in rows if row.regime_key == key), None)
