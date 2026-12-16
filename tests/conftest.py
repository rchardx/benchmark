"""Shared offline model, CPU environment and GPU toolchain fixtures."""

import pytest
import torch

from bench.config.schemas import ModelArchSpec, ModelSpec
from bench.core.models import CpuSpec, EnvironmentFingerprint, L0ProbeResult
from bench.runners.plugins import prepare_triton


@pytest.fixture(scope="session")
def gpu_toolchain() -> None:
    prepare_triton()


@pytest.fixture
def tiny_qwen() -> ModelSpec:
    return ModelSpec(
        model_id="tiny_qwen3",
        display_name="Tiny Synthetic Qwen3 (2L, d=256)",
        hf_model_type="qwen3",
        arch=ModelArchSpec(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=1024,
            tie_word_embeddings=True,
            use_qk_norm=True,
        ),
    )


@pytest.fixture
def cpu_l0() -> L0ProbeResult:
    return L0ProbeResult(
        timestamp_utc="2026-12-13T07:00:00Z",
        backend="cpu",
        cpu=CpuSpec(
            vendor="AuthenticAMD",
            brand="AMD Test CPU",
            arch="x86_64",
            physical_cores=16,
            logical_cpus=32,
            l3_cache_bytes=32 * 1024 * 1024,
            total_ram_bytes=32 * 1024**3,
            free_ram_bytes=24 * 1024**3,
            derived_mem_bw_spec_gbps=90.0,
            derived_dense_tflops_spec={"fp32": 2.0, "bf16": 4.0},
        ),
        gpus=[],
        fingerprint=EnvironmentFingerprint(
            hostname="test-host",
            os_release="Ubuntu 26.04",
            kernel_version="6.18.0",
            python_version="3.12.14",
            torch_version=torch.__version__,
        ),
    )
