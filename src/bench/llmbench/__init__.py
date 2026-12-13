"""Level 4 (L4) 100% offline synthetic Qwen3-1.7B end-to-end training and inference suite."""

from __future__ import annotations

from bench.llmbench.infer import run_l4_inference
from bench.llmbench.suite import run_l4_llmbench
from bench.llmbench.synthetic_qwen import (
    build_synthetic_causal_lm,
    generate_zipfian_tokens,
    init_variance_calibrated_weights,
)
from bench.llmbench.train import run_distributed_dp_benchmark, run_l4_training

__all__ = [
    "build_synthetic_causal_lm",
    "generate_zipfian_tokens",
    "init_variance_calibrated_weights",
    "run_distributed_dp_benchmark",
    "run_l4_inference",
    "run_l4_llmbench",
    "run_l4_training",
]
