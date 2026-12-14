"""Typed Pydantic v2 configuration schemas, preset loaders, and hardware autoscaling."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

DTypeName = Literal[
    "fp64",
    "fp32",
    "tf32",
    "bf16",
    "fp16",
    "fp8_e4m3",
    "fp8_e5m2",
    "mxfp8",
    "nvfp4",
    "mxfp4",
]

# Effective memory footprint bytes per element (including microscaling block-scale overhead):
# NVFP4: 0.5 B payload + 1 B E4M3 scale per 16 elements = 0.5625 B/elem
# MXFP4: 0.5 B payload + 1 B E8M0 scale per 32 elements = 0.53125 B/elem
# MXFP8: 1.0 B payload + 1 B E8M0 scale per 32 elements = 1.03125 B/elem
DTYPE_EFFECTIVE_BYTES: dict[str, float] = {
    "fp64": 8.0,
    "fp32": 4.0,
    "tf32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
    "mxfp8": 1.03125,
    "nvfp4": 0.5625,
    "mxfp4": 0.53125,
}


def enforce_offline_env() -> dict[str, str]:
    """Export environment variables enforcing 100% offline air-gapped execution."""
    applied = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "true",
    }
    for key, val in applied.items():
        os.environ[key] = val
    return applied


class StrictModel(BaseModel):
    """Immutable base model forbidding unknown fields to catch config typos immediately."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelArchSpec(StrictModel):
    """Generic Transformer architecture hyperparameters (defaulting to Qwen3-1.7B)."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1.0e-6
    rope_theta: float = 1000000.0
    hidden_act: str = "silu"
    attention_bias: bool = False
    max_position_embeddings: int = 40960
    use_qk_norm: bool = True


class ModelSpec(StrictModel):
    """Canonical LLM specification with closed-form parameter, byte, and FLOP formulas."""

    model_id: str = "qwen3_1_7b"
    display_name: str = "Qwen3-1.7B (Canonical Synthetic Benchmark)"
    hf_model_type: str = "qwen3"
    arch: ModelArchSpec = ModelArchSpec()

    @property
    def per_layer_linear_params(self) -> int:
        a = self.arch
        params = sum(k * n * count for _, k, n, count in self.inference_projections)
        if a.attention_bias:
            params += a.head_dim * (a.num_attention_heads + 2 * a.num_key_value_heads)
        return params

    @property
    def per_layer_norm_params(self) -> int:
        a = self.arch
        qk_norm = 2 * a.head_dim if a.use_qk_norm else 0
        return 2 * a.hidden_size + qk_norm

    @property
    def embedding_params(self) -> int:
        return self.arch.vocab_size * self.arch.hidden_size

    @property
    def linear_params(self) -> int:
        """Total GEMM-active parameters (including lm_head projection; embed lookup = 0 FLOPs)."""
        return self.arch.num_hidden_layers * self.per_layer_linear_params + self.embedding_params

    @property
    def total_params(self) -> int:
        """Exact unique parameter count matching HuggingFace state_dict."""
        a = self.arch
        emb_mult = 1 if a.tie_word_embeddings else 2
        return (
            a.num_hidden_layers * (self.per_layer_linear_params + self.per_layer_norm_params)
            + emb_mult * self.embedding_params
            + a.hidden_size
        )

    @property
    def non_embedding_params(self) -> int:
        return self.total_params - self.embedding_params

    @property
    def inference_projections(self) -> tuple[tuple[str, int, int, int], ...]:
        """Unfused Qwen projection families: name, K, N, calls per layer."""
        a = self.arch
        q, kv = a.head_dim * a.num_attention_heads, a.head_dim * a.num_key_value_heads
        return (
            ("infer_q", a.hidden_size, q, 1),
            ("infer_kv", a.hidden_size, kv, 2),
            ("infer_o", q, a.hidden_size, 1),
            ("infer_gate_up", a.hidden_size, a.intermediate_size, 2),
            ("infer_down", a.intermediate_size, a.hidden_size, 1),
        )

    @staticmethod
    def inference_gemm_rows(dtype: str, tokens: int) -> int:
        """Physical M of the inference projection, including FP8 alignment."""
        return (tokens + 15) // 16 * 16 if dtype.startswith("fp8") else tokens

    def weight_bytes(self, dtype: str = "bf16") -> int:
        """Logical weights, with only decoder projections packed at sub-16-bit precision."""
        elem = DTYPE_EFFECTIVE_BYTES[dtype]
        projections = self.arch.num_hidden_layers * self.per_layer_linear_params
        # Embeddings, lm_head and norms stay in the model's base dtype.
        return round(projections * elem + (self.total_params - projections) * max(2.0, elem))

    def kv_cache_bytes_per_token(self, kv_dtype: str = "bf16") -> int:
        """Exact GQA KV-cache bytes per token across all decoder layers."""
        a = self.arch
        b_elem = DTYPE_EFFECTIVE_BYTES.get(kv_dtype, 2.0)
        return round(2 * a.num_hidden_layers * a.num_key_value_heads * a.head_dim * b_elem)

    def fwd_flops_per_token(self, seq_len: int, logits_to_keep: int | None = None) -> float:
        """Causal Transformer forward FLOPs/token (supports `logits_to_keep=1` prefill mode)."""
        a = self.arch
        backbone_linear = a.num_hidden_layers * self.per_layer_linear_params
        if logits_to_keep is None or logits_to_keep >= seq_len:
            lm_head_flops_per_tok = 2.0 * self.embedding_params
        else:
            lm_head_flops_per_tok = 2.0 * self.embedding_params * (logits_to_keep / max(seq_len, 1))
        attn_flops_per_tok = (
            2.0 * a.num_hidden_layers * a.num_attention_heads * a.head_dim * seq_len
        )
        return 2.0 * backbone_linear + lm_head_flops_per_tok + attn_flops_per_tok

    @staticmethod
    def base_dtype(dtype: str) -> str:
        """Storage precision for unquantized layers, KV and optimizer state."""
        if dtype in {"fp32", "tf32"}:
            return "fp32"
        return "fp16" if dtype == "fp16" else "bf16"

    @staticmethod
    def adamw_bytes_per_param(dtype: str) -> int:
        """AdamW reads a gradient and reads/writes parameters and both moments."""
        return 7 * int(DTYPE_EFFECTIVE_BYTES[ModelSpec.base_dtype(dtype)])

    def train_step_bytes(self, dtype: str, grad_accum_steps: int) -> int:
        """Modeled projection/gradient traffic per micro-step and one optimizer update."""
        return (
            3 * grad_accum_steps * self.weight_bytes(dtype)
            + self.adamw_bytes_per_param(dtype) * self.total_params
        )

    def decode_work_per_request(
        self, context_len: int, gen_tokens: int, kv_dtype: str
    ) -> tuple[float, float]:
        """Mean FLOPs and logical KV reads per decode step, excluding shared weights.

        Each query attends to the full prefix plus itself. Unlike prefill there is
        no triangular discount. Actual memory transactions depend on the kernel.
        """
        a = self.arch
        positions = context_len + (gen_tokens + 1) / 2
        attention = 4 * a.num_hidden_layers * a.num_attention_heads * a.head_dim * positions
        return 2 * self.linear_params + attention, positions * self.kv_cache_bytes_per_token(
            kv_dtype
        )

    def train_flops_per_token(self, seq_len: int) -> float:
        """Standard MFU training FLOPs/token (1x fwd + 2x bwd, recomputation excluded)."""
        return 3.0 * self.fwd_flops_per_token(seq_len, logits_to_keep=None)

    def to_hf_config(self) -> Any:
        """Construct a HuggingFace PretrainedConfig purely in-memory with zero network calls."""
        enforce_offline_env()
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        cfg_cls = CONFIG_MAPPING[self.hf_model_type]
        kwargs = self.arch.model_dump()
        # `use_qk_norm` is implicit on Qwen3Config; pass only fields accepted or extra kwargs cleanly.
        kwargs.pop("use_qk_norm", None)
        return cfg_cls(**kwargs)


class StatisticalRigorConfig(StrictModel):
    """Timing warmup, adaptive CV stopping rule, percentiles, and cold-LLC eviction parameters."""

    warmup_iters: int = Field(default=20, ge=1)
    min_warmup_ms: float = Field(default=150.0, ge=0.0)
    min_measure_iters: int = Field(default=30, ge=3)
    max_measure_iters: int = Field(default=300, ge=3)
    min_measure_ms: float = Field(default=350.0, ge=10.0)
    adaptive_cv_stop: bool = True
    target_cv_pct: float = Field(default=1.0, gt=0.0, le=25.0)
    percentiles: tuple[int, ...] = (50, 90, 95, 99)
    flush_llc_cache: bool = True
    min_cold_cache_buffer_mb: int = Field(default=1024, ge=16)
    cold_cache_llc_multiplier: float = Field(default=4.0, ge=1.0)

    @model_validator(mode="after")
    def _check_iter_bounds(self) -> StatisticalRigorConfig:
        if self.min_measure_iters > self.max_measure_iters:
            raise ValueError("min_measure_iters cannot exceed max_measure_iters")
        return self


class FilesystemBenchConfig(StrictModel):
    """Self-contained Cold (O_DIRECT) vs. Warm (Page-Cache/mmap) filesystem benchmark settings."""

    enabled: bool = True
    mounts: tuple[str, ...] | Literal["auto"] = "auto"
    seq_file_size_mb: int = Field(default=2048, ge=16)
    seq_block_size_kb: int = Field(default=4096, ge=64)
    rand_file_size_mb: int = Field(default=512, ge=16)
    rand_block_sizes_kb: tuple[int, ...] = (4, 64)
    metadata_file_count: int = Field(default=1000, ge=10)
    max_free_disk_fraction: float = Field(default=0.15, gt=0.01, le=0.50)
    prefer_fio: bool = True
    test_gds: bool = True


class StabilityBenchConfig(StrictModel):
    """Coupled Tensor + HBM power-virus sustained thermal/clock-droop burn settings."""

    enabled: bool = True
    burn_duration_seconds: float = Field(default=60.0, ge=1.0)
    max_clock_droop_pct: float = Field(default=3.5, gt=0.0)


class L0StageConfig(StrictModel):
    enabled: bool = True


class L1StageConfig(StrictModel):
    enabled: bool = True
    run_cpu: bool = True
    run_gpu: bool = True
    run_interconnect: bool = True
    run_collectives: bool = True
    collective_sizes_bytes: tuple[Annotated[int, Field(gt=0)], ...] = (
        4096,
        65536,
        1048576,
        26214400,
        104857600,
        536870912,
        3441150000,
    )
    filesystem: FilesystemBenchConfig = FilesystemBenchConfig()
    stability: StabilityBenchConfig = StabilityBenchConfig()


class L2StageConfig(StrictModel):
    enabled: bool = True
    token_counts: tuple[int, ...] = (2048, 8192, 32768)
    seq_lengths: tuple[int, ...] = (2048, 4096, 8192, 32768)
    run_comm_overlap: bool = True
    overlap_msg_sizes_bytes: tuple[Annotated[int, Field(gt=0, multiple_of=2)], ...] = (
        26214400,
        100663296,
        104857600,
    )


class L3StageConfig(StrictModel):
    enabled: bool = True
    compute_waterfall: bool = True


class TrainPointSpec(StrictModel):
    micro_batch_size: int = Field(default=4, ge=1)
    seq_len: int = Field(default=4096, ge=128)
    grad_accum_steps: int = Field(default=1, ge=1)


class InferPrefillPointSpec(StrictModel):
    batch_size: int = Field(default=1, ge=1)
    seq_len: int = Field(default=2048, ge=64)


class InferDecodePointSpec(StrictModel):
    batch_size: int = Field(default=1, ge=1)
    context_len: int = Field(default=1024, ge=64)
    gen_tokens: int = Field(default=32, ge=4)


class L4StageConfig(StrictModel):
    enabled: bool = True
    adaptive_batch: bool = False
    run_training: bool = True
    run_inference: bool = True
    dp_modes: tuple[Literal["single_gpu", "ddp", "fsdp2"], ...] = ("single_gpu", "ddp", "fsdp2")
    train_points: tuple[TrainPointSpec, ...] = (
        TrainPointSpec(micro_batch_size=1, seq_len=2048, grad_accum_steps=1),
        TrainPointSpec(micro_batch_size=4, seq_len=4096, grad_accum_steps=1),
        TrainPointSpec(micro_batch_size=4, seq_len=4096, grad_accum_steps=4),
        TrainPointSpec(micro_batch_size=16, seq_len=4096, grad_accum_steps=1),
    )
    infer_prefill_points: tuple[InferPrefillPointSpec, ...] = (
        InferPrefillPointSpec(batch_size=1, seq_len=2048),
        InferPrefillPointSpec(batch_size=1, seq_len=8192),
    )
    infer_decode_points: tuple[InferDecodePointSpec, ...] = (
        InferDecodePointSpec(batch_size=1, context_len=1024, gen_tokens=32),
        InferDecodePointSpec(batch_size=16, context_len=4096, gen_tokens=32),
        InferDecodePointSpec(batch_size=64, context_len=4096, gen_tokens=32),
    )
    use_cuda_graphs: bool = True
    logits_to_keep: int = Field(default=1, ge=1)


class SuiteStagesConfig(StrictModel):
    l0_probe: L0StageConfig = L0StageConfig()
    l1_micro: L1StageConfig = L1StageConfig()
    l2_opbench: L2StageConfig = L2StageConfig()
    l3_roofline: L3StageConfig = L3StageConfig()
    l4_llm: L4StageConfig = L4StageConfig()


class SuitePreset(StrictModel):
    """Declarative benchmark suite preset loaded from configs/suites/*.yaml."""

    suite_id: str
    description: str = ""
    stats_overrides: dict[str, Any] = Field(default_factory=dict)
    stages: SuiteStagesConfig = SuiteStagesConfig()


class WorkloadConfig(StrictModel):
    """100% offline synthetic workload, precision, telemetry, and memory-budget settings."""

    dtypes: tuple[DTypeName, ...] = ("bf16", "fp8_e4m3", "nvfp4")
    stats: StatisticalRigorConfig = StatisticalRigorConfig()
    seed: int = 20260101
    deterministic_algorithms: bool = False
    use_liger_kernel: bool = True
    use_torch_compile: bool = False
    lock_gpu_clocks_mhz: int | None = None
    telemetry_sampling_hz: int = Field(default=20, ge=1, le=200)
    offline_airgapped: bool = True
    vram_budget_fraction: float = Field(default=0.80, gt=0.10, le=0.95)
    ram_budget_fraction: float = Field(default=0.75, gt=0.10, le=0.95)


class ExecutionTopologyConfig(StrictModel):
    """Single-GPU, intra-node DP=N, and multi-node launcher & NUMA/RDMA controls."""

    scale: Literal["auto", "single_gpu", "single_node", "multi_node"] = "auto"
    launcher: Literal["local", "torchrun", "srun", "mpirun"] = "local"
    nnodes: int = Field(default=1, ge=1)
    nproc_per_node: int | Literal["auto"] = "auto"
    device_ids: tuple[int, ...] | Literal["auto"] = "auto"
    numa_binding: Literal["auto_gpu_local", "none"] = "auto_gpu_local"
    ib_hca_list: tuple[str, ...] | None = None
    ib_gid_index: int | None = None
    inject_comm_env: dict[str, str] = Field(default_factory=dict)


class ReferenceCardSpec(StrictModel):
    """Optional reference comparison card (`configs/reference_catalog/*.yaml`)."""

    ref_id: str
    display_name: str
    device_kind: Literal["gpu", "cpu"]
    vendor: str
    arch: str
    sm_or_cu_count: int
    physical_sm_or_cu_count: int | None = None
    llc_cache_mb: float | None = None
    memory_capacity_gb: float
    memory_bw_gbps: float
    scale_up_interconnect_type: str | None = None
    scale_up_unidir_bw_gbps: float | None = None
    scale_up_bidir_bw_gbps: float | None = None
    pcie_max_gen: int | None = None
    pcie_max_width: int | None = None
    tdp_watts: float | None = None
    dense_tflops: dict[str, float] = Field(default_factory=dict)
    sparse_2_4_tflops: dict[str, float] = Field(default_factory=dict)
    notes: str = ""


class BenchmarkConfig(BaseSettings):
    """Top-level immutable benchmark configuration (`CliSettingsSource` disabled for Typer)."""

    model_config = SettingsConfigDict(
        env_prefix="BENCH_",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )

    run_name: str = "auto"
    output_dir: Path = Path("./runs")
    suite: str = "standard"
    model_id: str = "qwen3_1_7b"
    reference_card: str | None = None
    workload: WorkloadConfig = WorkloadConfig()
    execution: ExecutionTopologyConfig = ExecutionTopologyConfig()
    stages: SuiteStagesConfig = SuiteStagesConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Intentionally exclude CliSettingsSource so Typer owns subcommands and `-o` overrides.
        # init_settings carries resolved YAML/TOML + CLI `-o` dot-overrides; env_settings applies
        # BENCH__* environment variables when fields were not explicitly overridden via init.
        return (init_settings, env_settings)

    def enforce_offline_env(self) -> dict[str, str]:
        """Apply offline air-gapped environment guards when `workload.offline_airgapped` is True."""
        if self.workload.offline_airgapped:
            return enforce_offline_env()
        return {}

    def config_sha256(self) -> str:
        """Compute canonical SHA-256 fingerprint of the frozen resolved configuration."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def autoscale_for_hardware(
        self,
        *,
        free_vram_bytes: int | None,
        free_ram_bytes: int,
        free_disk_bytes_by_mount: dict[str, int] | None = None,
        gpu_count: int = 0,
        model_spec: ModelSpec | None = None,
        supported_dtypes: set[str] | None = None,
    ) -> tuple[BenchmarkConfig, list[str]]:
        """Return a hardware-budget-safe copy of `BenchmarkConfig` + audit notes.

        Never drops all points: guarantees at least one valid minimal train/prefill/decode
        operating point fits within `vram_budget_fraction * free_vram_bytes` (or host RAM on CPU).
        """
        notes: list[str] = []
        spec = model_spec or ModelSpec()
        data = self.model_dump(mode="python")

        # 1. Dtype filtering if hardware reports supported dtypes
        if supported_dtypes is not None:
            filtered_dtypes = tuple(dt for dt in self.workload.dtypes if dt in supported_dtypes)
            if not filtered_dtypes:
                filtered_dtypes = ("fp32",) if "fp32" in supported_dtypes else ("bf16",)
            if filtered_dtypes != self.workload.dtypes:
                notes.append(
                    f"Filtered dtypes from {list(self.workload.dtypes)} to {list(filtered_dtypes)} for target hardware."
                )
                data["workload"]["dtypes"] = filtered_dtypes

        # 2. GPU / Multi-GPU stage adjustments
        if gpu_count == 0:
            if data["stages"]["l1_micro"]["run_gpu"]:
                data["stages"]["l1_micro"]["run_gpu"] = False
                data["stages"]["l1_micro"]["run_interconnect"] = False
                data["stages"]["l1_micro"]["run_collectives"] = False
                data["stages"]["l1_micro"]["stability"]["enabled"] = False
                notes.append(
                    "No GPU detected: disabled GPU/Interconnect/Collective L1 probes (running CPU + FS + CPU-LLM)."
                )
            data["stages"]["l4_llm"]["use_cuda_graphs"] = False
            data["stages"]["l4_llm"]["dp_modes"] = ("single_gpu",)
            data["stages"]["l2_opbench"]["run_comm_overlap"] = False
        elif gpu_count == 1:
            if data["stages"]["l1_micro"]["run_collectives"]:
                data["stages"]["l1_micro"]["run_collectives"] = False
                notes.append(
                    "Single GPU detected: skipped multi-GPU collectives and P2P mesh; running Host<->GPU PCIe."
                )
            data["stages"]["l2_opbench"]["run_comm_overlap"] = False
            orig_modes = data["stages"]["l4_llm"]["dp_modes"]
            if any(m != "single_gpu" for m in orig_modes):
                data["stages"]["l4_llm"]["dp_modes"] = ("single_gpu",)
                notes.append("Single GPU detected: restricted L4 dp_modes to ('single_gpu',).")

        # 3. Memory budget autoscaling for cold-cache buffer, L2 token counts, and L4 LLM points
        active_mem_bytes = (
            int(free_vram_bytes * self.workload.vram_budget_fraction)
            if (gpu_count > 0 and free_vram_bytes is not None and free_vram_bytes > 0)
            else int(free_ram_bytes * self.workload.ram_budget_fraction)
        )
        # Cap cold-cache flush buffer to at most 20% of available memory budget (min 16 MiB)
        max_flush_mb = max(16, int((active_mem_bytes * 0.20) // (1024 * 1024)))
        if data["workload"]["stats"]["min_cold_cache_buffer_mb"] > max_flush_mb:
            old_mb = data["workload"]["stats"]["min_cold_cache_buffer_mb"]
            data["workload"]["stats"]["min_cold_cache_buffer_mb"] = max_flush_mb
            notes.append(
                f"Scaled min_cold_cache_buffer_mb {old_mb} -> {max_flush_mb} MiB to fit memory budget."
            )

        # Estimate training memory: BF16 weights + grads + fp32 master/AdamW (~16 B/param; ~10 B/param w/ bf16 optim or 1-GPU)
        # Plus activations (~24 * B * S * d bytes with FlashAttention/SDPA + Liger chunked CE!)
        base_train_state_bytes = int(spec.total_params * (12.0 if gpu_count <= 1 else 14.0))
        d_model = spec.arch.hidden_size
        kept_train = []
        for pt in self.stages.l4_llm.train_points:
            act_bytes = int(28 * pt.micro_batch_size * pt.seq_len * d_model)
            if base_train_state_bytes + act_bytes <= active_mem_bytes:
                kept_train.append(pt.model_dump())
        if not kept_train:
            # Keep only the smallest smoke test on constrained devices. In
            # particular, GA>1 keeps gradients live during the next forward.
            # The training runner checks physical headroom before allocation.
            kept_train = [TrainPointSpec(micro_batch_size=1, seq_len=256).model_dump()]
            notes.append(
                f"No preset training point fit the {active_mem_bytes / 1e9:.1f} GB estimate; "
                "using a minimal smoke test (B=1, S=256, GA=1), subject to the physical memory check."
            )
        elif len(kept_train) < len(self.stages.l4_llm.train_points):
            notes.append(
                f"Filtered L4 train_points from {len(self.stages.l4_llm.train_points)} to {len(kept_train)} points to fit {active_mem_bytes / 1e9:.1f} GB budget."
            )
        data["stages"]["l4_llm"]["train_points"] = tuple(kept_train)

        # Estimate inference memory: BF16 weights + KV cache + workspace
        base = "fp32" if {"fp32", "tf32"}.intersection(data["workload"]["dtypes"]) else "bf16"
        infer_weight_bytes = spec.weight_bytes(base)
        kv_per_tok = spec.kv_cache_bytes_per_token(base)

        kept_prefill = []
        for pf_pt in self.stages.l4_llm.infer_prefill_points:
            toks = pf_pt.batch_size * pf_pt.seq_len
            need = infer_weight_bytes + toks * kv_per_tok + int(16 * toks * d_model)
            if need <= active_mem_bytes:
                kept_prefill.append(pf_pt.model_dump())
        if not kept_prefill:
            kept_prefill = [{"batch_size": 1, "seq_len": 512}]
            notes.append("Autoscaled L4 infer_prefill_points to minimal (B=1, S=512).")
        elif len(kept_prefill) < len(self.stages.l4_llm.infer_prefill_points):
            notes.append(
                f"Filtered L4 infer_prefill_points from {len(self.stages.l4_llm.infer_prefill_points)} to {len(kept_prefill)} points."
            )
        data["stages"]["l4_llm"]["infer_prefill_points"] = tuple(kept_prefill)

        kept_decode = []
        for dec_pt in self.stages.l4_llm.infer_decode_points:
            total_ctx = dec_pt.context_len + dec_pt.gen_tokens + 16
            need = (
                infer_weight_bytes
                + dec_pt.batch_size * total_ctx * kv_per_tok
                # StaticCache is populated by a full prompt forward before decode.
                + 16 * dec_pt.batch_size * dec_pt.context_len * d_model
            )
            if need <= active_mem_bytes:
                kept_decode.append(dec_pt.model_dump())
        if not kept_decode:
            kept_decode = [{"batch_size": 1, "context_len": 512, "gen_tokens": 16}]
            notes.append("Autoscaled L4 infer_decode_points to minimal (B=1, S_ctx=512, gen=16).")
        elif len(kept_decode) < len(self.stages.l4_llm.infer_decode_points):
            notes.append(
                f"Filtered L4 infer_decode_points from {len(self.stages.l4_llm.infer_decode_points)} to {len(kept_decode)} points."
            )
        data["stages"]["l4_llm"]["infer_decode_points"] = tuple(kept_decode)

        # Also cap L2 opbench token_counts & seq_lengths to memory budget
        kept_tok_counts = tuple(
            m
            for m in self.stages.l2_opbench.token_counts
            if int(m * spec.arch.intermediate_size * 8) <= active_mem_bytes * 0.45
        ) or (1024,)
        kept_seq_lens = tuple(
            s
            for s in self.stages.l2_opbench.seq_lengths
            if int(s * d_model * 16) <= active_mem_bytes * 0.45
        ) or (1024,)
        data["stages"]["l2_opbench"]["token_counts"] = kept_tok_counts
        data["stages"]["l2_opbench"]["seq_lengths"] = kept_seq_lens

        # 4. Filesystem scratch size budget scaling across discovered mounts
        if free_disk_bytes_by_mount:
            min_free_disk = min(free_disk_bytes_by_mount.values())
            max_allowed_mb = max(
                16,
                int(
                    (min_free_disk * self.stages.l1_micro.filesystem.max_free_disk_fraction)
                    // (1024 * 1024)
                ),
            )
            # Reserve room for seq file + rand file simultaneously (~1.3x seq_file)
            seq_cap_mb = max(16, int(max_allowed_mb * 0.75))
            rand_cap_mb = max(16, int(max_allowed_mb * 0.25))
            fs_cfg = data["stages"]["l1_micro"]["filesystem"]
            if fs_cfg["seq_file_size_mb"] > seq_cap_mb:
                old_seq = fs_cfg["seq_file_size_mb"]
                fs_cfg["seq_file_size_mb"] = seq_cap_mb
                notes.append(
                    f"Scaled filesystem seq_file_size_mb {old_seq} -> {seq_cap_mb} MiB to stay <= {fs_cfg['max_free_disk_fraction'] * 100:.0f}% free disk."
                )
            if fs_cfg["rand_file_size_mb"] > rand_cap_mb:
                old_rand = fs_cfg["rand_file_size_mb"]
                fs_cfg["rand_file_size_mb"] = rand_cap_mb
                notes.append(
                    f"Scaled filesystem rand_file_size_mb {old_rand} -> {rand_cap_mb} MiB to stay within free disk budget."
                )

        return BenchmarkConfig.model_validate(data), notes
