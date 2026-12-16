"""Shared Pydantic v2 result contracts across all L0->L4 stages and output artifacts."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from enum import IntEnum
from itertools import accumulate
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)

if TYPE_CHECKING:
    from bench.config.schemas import ModelSpec, StatisticalRigorConfig, TrainPointSpec

Severity = Literal["info", "warning", "critical"]
RunStatus = Literal["healthy", "completed_with_warnings", "preflight_blocked", "failed"]
BackendName = Literal["cuda", "rocm", "cpu"]


class ExitCode(IntEnum):
    """Deterministic CLI process exit codes for autonomous AI agents and CI."""

    HEALTHY = 0
    COMPLETED_WITH_WARNINGS = 2
    PREFLIGHT_BLOCKED = 3
    RUNTIME_FAILED = 4


class ResultModel(BaseModel):
    """Typed result contract forbidding unknown fields while allowing stage assembly."""

    model_config = ConfigDict(extra="forbid")


def unique_by[T, K](rows: Iterable[T], key: Callable[[T], K]) -> dict[K, T]:
    """Keep only points with an unambiguous match, independent of measurement order."""
    groups: dict[K, list[T]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {k: group[0] for k, group in groups.items() if len(group) == 1}


class TimingSummary(ResultModel):
    """Statistical distribution summary for any timed kernel, collective, I/O, or LLM step."""

    mean_ms: float
    std_ms: float
    cv_pct: float
    min_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    iters: int
    warmup_iters: int = 0
    repeats_per_sample: int = Field(default=1, ge=1)
    straggler_ratio: float | None = None

    cold_trial_p50_ms: tuple[float, float] | None = None

    @property
    def cold_p50_spread_pct(self) -> float | None:
        """Absolute difference relative to the midpoint of two cold trials."""
        if self.cold_trial_p50_ms is None:
            return None
        a, b = self.cold_trial_p50_ms
        return 200 * abs(a - b) / (a + b) if a + b else None

    @property
    def measured_ms(self) -> float:
        """Total timed work, excluding warmup and inter-sample cache eviction."""
        return self.mean_ms * self.iters * self.repeats_per_sample

    def meets_requirements(self, stats: StatisticalRigorConfig) -> bool:
        """A trial limit can stop collection without establishing convergence."""
        return (
            self.iters >= stats.min_measure_iters
            and self.measured_ms >= stats.min_measure_ms
            and self.cv_pct <= stats.target_cv_pct
        )

    @classmethod
    def from_samples_ms(
        cls,
        samples_ms: Sequence[float],
        *,
        warmup_iters: int = 0,
        straggler_ratio: float | None = None,
    ) -> TimingSummary:
        """Construct a `TimingSummary` from raw iteration durations in milliseconds."""
        if not samples_ms:
            raise ValueError("Cannot build TimingSummary from empty sample sequence")
        arr = np.asarray(samples_ms, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        cv_pct = (std / mean * 100.0) if mean > 0.0 else 0.0
        p50, p90, p95, p99 = (float(x) for x in np.percentile(arr, [50, 90, 95, 99]))
        return cls(
            mean_ms=mean,
            std_ms=std,
            cv_pct=cv_pct,
            min_ms=float(np.min(arr)),
            p50_ms=p50,
            p90_ms=p90,
            p95_ms=p95,
            p99_ms=p99,
            max_ms=float(np.max(arr)),
            iters=int(arr.size),
            warmup_iters=warmup_iters,
            straggler_ratio=straggler_ratio,
        )


# ============================================================================
# Level 0 (L0): Dynamic Hardware Discovery, Environment Fingerprint & Telemetry
# ============================================================================


class CpuSpec(ResultModel):
    vendor: str
    brand: str
    arch: str
    sockets: int = 1
    physical_cores: int
    logical_cpus: int
    numa_nodes: int = 1
    base_clock_mhz: float | None = None
    max_boost_clock_mhz: float | None = None
    l1d_cache_bytes: int | None = None
    l2_cache_bytes: int | None = None
    l3_cache_bytes: int | None = None
    total_ram_bytes: int
    free_ram_bytes: int
    isa_flags: list[str] = Field(default_factory=list)
    memory_channels: int | None = None
    memory_rate_mts: int | None = None
    memory_rate_extrapolated: bool = False
    derived_mem_bw_spec_gbps: float | None = None
    derived_dense_tflops_spec: dict[str, float] = Field(default_factory=dict)


class GpuSpec(ResultModel):
    index: int
    vendor: Literal["nvidia", "amd", "unknown"] = "unknown"
    name: str
    uuid: str | None = None
    pci_bus_id: str | None = None
    numa_node: int | None = None
    arch_code: str = "unknown"
    compute_capability: str | None = None
    reported_sm_cu_count: int
    active_sm_cu_count: int | None = None
    l2_or_llc_bytes: int = 0
    vram_total_bytes: int
    vram_free_bytes: int
    mem_bus_width_bits: int | None = None
    max_sm_clock_mhz: int | None = None
    max_mem_clock_mhz: int | None = None
    power_limit_watts: float | None = None
    default_tdp_watts: float | None = None
    pcie_current_gen: int | None = None
    pcie_current_width: int | None = None
    pcie_max_gen: int | None = None
    pcie_max_width: int | None = None
    vbios_version: str | None = None
    partition_mode: str | None = None
    ecc_enabled: bool | None = None
    ecc_volatile_uncorrected: int = 0
    ecc_aggregate_uncorrected: int = 0
    derived_mem_bw_spec_gbps: float | None = None
    derived_dense_tflops_spec: dict[str, float] = Field(default_factory=dict)


class MountSpec(ResultModel):
    mountpoint: str
    device: str
    fstype: str
    total_bytes: int
    free_bytes: int
    is_ram_backed: bool = False
    is_network_fs: bool = False
    writable: bool = True


class NicSpec(ResultModel):
    name: str
    ib_dev: str | None = None
    model: str | None = None
    link_layer: str = "Ethernet"
    state: str = "unknown"
    active_rate_gbps: float | None = None
    mtu: int | None = None
    numa_node: int | None = None
    pcie_bus_id: str | None = None
    gdr_supported: bool | None = None
    firmware_version: str | None = None


class EnvironmentFingerprint(ResultModel):
    hostname: str
    os_release: str
    kernel_version: str
    kernel_cmdline: str | None = None
    bios_vendor: str | None = None
    bios_version: str | None = None
    nps_mode: str | None = None
    iommu_mode: str | None = None
    pcie_acs_enabled_bridges: list[str] = Field(default_factory=list)
    cpu_governor: str | None = None
    numa_balancing: int | None = None
    thp_enabled: str | None = None
    thp_defrag: str | None = None
    memlock_ulimit_bytes: int | None = None
    numa_distance_matrix: list[list[int]] = Field(default_factory=list)
    gpu_driver_version: str | None = None
    runtime_toolkit_version: str | None = None
    p2p_fabric_type: str | None = None
    gdr_module_loaded: bool | None = None
    gds_module_loaded: bool | None = None
    python_version: str
    torch_version: str | None = None
    triton_version: str | None = None
    liger_version: str | None = None
    torchao_version: str | None = None
    external_tools: dict[str, str | None] = Field(default_factory=dict)
    git_sha: str | None = None
    git_dirty: bool | None = None
    captured_env: dict[str, str] = Field(default_factory=dict)


class TelemetrySample(ResultModel):
    timestamp_s: float
    device_index: int = -1
    stage: str = "idle"
    sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    power_watts: float | None = None
    temp_c: float | None = None
    mem_temp_c: float | None = None
    util_pct: float | None = None
    throttle_reasons: int | None = None
    ecc_uncorrected: int = 0
    cpu_util_pct: float | None = None


class HostCpuUsage(ResultModel):
    ticks: int
    median_pct: float

    @classmethod
    def from_counts(cls, counts: Counter[float]) -> HostCpuUsage:
        """Select the middle two ranks without expanding the per-stage histogram."""
        values = sorted(counts)
        cumulative = list(accumulate(counts[v] for v in values))
        ticks = cumulative[-1]
        lo = values[bisect_right(cumulative, (ticks - 1) // 2)]
        hi = values[bisect_right(cumulative, ticks // 2)]
        return cls(ticks=ticks, median_pct=(lo + hi) / 2)


class L0ProbeResult(ResultModel):
    timestamp_utc: str
    backend: BackendName
    cpu: CpuSpec
    gpus: list[GpuSpec] = Field(default_factory=list)
    mounts: list[MountSpec] = Field(default_factory=list)
    nics: list[NicSpec] = Field(default_factory=list)
    fingerprint: EnvironmentFingerprint
    autoscale_notes: list[str] = Field(default_factory=list)


# ============================================================================
# Level 1 (L1): Empirical Hardware Ceiling Microbenchmarks
# ============================================================================


class CpuMicroResult(ResultModel):
    single_core_ghz: float | None = None
    all_core_sustained_ghz: float | None = None
    stream_array_bytes: int | None = None
    stream_threads: int | None = None
    stream_copy_gbps: float | None = None
    stream_scale_gbps: float | None = None
    stream_add_gbps: float | None = None
    stream_triad_gbps: float | None = None
    per_numa_triad_gbps: dict[str, float] = Field(default_factory=dict)
    cache_latency_ladder_ns: dict[str, float] = Field(default_factory=dict)
    compute_tflops: dict[str, float] = Field(default_factory=dict)
    eager_dispatch_latency_us: float | None = None
    graph_launch_latency_us: float | None = None
    bpe_tokenizer_mtok_per_s: float | None = None
    dataloader_h2d_gbps: float | None = None
    native_c_extension_used: bool = False


class GemmSample(ResultModel):
    shape: tuple[int, int, int]
    timing: TimingSummary
    clock_samples: int = Field(default=0, ge=0)
    sm_clock_mhz: float | None = None
    power_watts: float | None = None

    @property
    def tflops(self) -> float:
        m, n, k = self.shape
        return 2 * m * n * k / (self.timing.p50_ms * 1e9)

    @property
    def fastest_sample_tflops(self) -> float | None:
        if self.timing.min_ms <= 0:
            return None
        return self.tflops * self.timing.p50_ms / self.timing.min_ms


class GemmSweep(ResultModel):
    fixed_nk: tuple[int, int] | None = None
    target_m: int | None = None
    samples: list[GemmSample] = Field(default_factory=list)
    stop_reason: Literal["plateau", "size_limit", "memory_limit", "time_limit", "unavailable"]


class GpuMicroDeviceResult(ResultModel):
    device_index: int
    active_sm_cu_verified: int | None = None
    load_clock_mhz: float | None = None
    hbm_triad_gbps: float
    mamf_tflops: dict[str, float] = Field(default_factory=dict)
    mean_power_watts: float | None = None


class GpuMicroResult(ResultModel):
    active_sm_cu_verified: int | None = None
    load_clock_mhz: float | None = None
    ipc_or_issue_rate: dict[str, float] = Field(default_factory=dict)
    pipeline_latency_cycles: dict[str, float] = Field(default_factory=dict)
    cache_latency_ladder_ns: dict[str, float] = Field(default_factory=dict)
    hbm_copy_gbps: float | None = None
    hbm_scale_gbps: float | None = None
    hbm_add_gbps: float | None = None
    hbm_triad_gbps: float
    llc_bandwidth_gbps: float | None = None
    mamf_tflops: dict[str, float] = Field(default_factory=dict)
    mamf_tflops_per_watt: dict[str, float] = Field(default_factory=dict)
    mamf_best_shapes: dict[str, str] = Field(default_factory=dict)
    mamf_sweeps: dict[str, GemmSweep] = Field(default_factory=dict)
    hbm_triad_timing: TimingSummary | None = None
    hbm_array_bytes: int | None = None
    eager_launch_latency_us: float | None = None
    graph_launch_latency_us: float | None = None
    tier3_status: str = "not_run"
    per_gpu: list[GpuMicroDeviceResult] = Field(default_factory=list)
    per_gpu_spread_pct: float | None = None


class InterconnectP2PResult(ResultModel):
    host_to_device_pinned_gbps: float
    device_to_host_pinned_gbps: float
    bidir_h2d_d2h_gbps: float | None = None
    numa_gpu_affinity_gbps: list[list[float]] = Field(default_factory=list)
    fabric_type: str = "single_gpu"
    p2p_unidir_matrix_gbps: list[list[float]] = Field(default_factory=list)
    p2p_bidir_matrix_gbps: list[list[float]] = Field(default_factory=list)
    p2p_latency_matrix_us: list[list[float]] = Field(default_factory=list)
    p2p_unidir_median_gbps: float | None = None
    p2p_bidir_median_gbps: float | None = None
    p2p_symmetry_ratio: float | None = None
    gdr_verified: bool | None = None
    gds_verified: bool | None = None


class CollectivePointRow(ResultModel):
    collective: str
    size_bytes: int
    label: str | None = None
    ranks: int
    algbw_gbps: float
    busbw_gbps: float
    tool_time_us: float | None = None
    latency_p50_us: float | None = None
    latency_p95_us: float | None = None
    latency_p99_us: float | None = None
    jitter_p99_over_p50: float | None = None
    backend_runner: str = "torch.distributed"


class CollectivesResult(ResultModel):
    rows: list[CollectivePointRow] = Field(default_factory=list)
    rdma_p2p_host_bw_gbps: float | None = None
    rdma_p2p_gdr_bw_gbps: float | None = None
    rdma_p2p_lat_us: float | None = None
    incast_p99_over_p50: float | None = None


class FilesystemMountResult(ResultModel):
    mountpoint: str
    fstype: str
    engine: Literal["fio", "native_odirect", "native_buffered", "native_ramfs"] = "native_odirect"
    is_ram_backed: bool = False
    scratch_bytes_tested: int
    seq_read_4m_cold_gbps: float | None = None
    seq_read_4m_warm_gbps: float
    warm_over_cold_read_ratio: float | None = None
    seq_write_4m_buffered_no_fsync_gbps: float | None = None
    seq_write_4m_buffered_fsync_gbps: float
    seq_write_4m_odirect_gbps: float | None = None
    writeback_cliff_detected: bool = False
    rand_read_4k_cold_iops: float | None = None
    rand_read_4k_cold_p50_us: float | None = None
    rand_read_4k_cold_p99_us: float | None = None
    rand_read_4k_warm_iops: float | None = None
    rand_write_4k_odirect_iops: float | None = None
    rand_read_64k_cold_iops: float | None = None
    meta_create_files_per_s: float
    meta_stat_files_per_s: float
    meta_read_files_per_s: float
    meta_unlink_files_per_s: float
    gds_read_gbps: float | None = None


class StabilityResult(ResultModel):
    duration_seconds: float
    initial_clock_mhz: float | None = None
    final_clock_mhz: float | None = None
    clock_droop_pct: float | None = None
    sustained_tflops: float | None = None
    mean_power_watts: float | None = None
    max_power_watts: float | None = None
    max_temp_c: float | None = None
    max_mem_temp_c: float | None = None
    ecc_new_corrected: int = 0
    ecc_new_uncorrected: int = 0
    checksum_passed: bool = True
    straggler_max_over_median: float | None = None


class L1MicroResult(ResultModel):
    cpu: CpuMicroResult
    gpu: GpuMicroResult | None = None
    interconnect: InterconnectP2PResult | None = None
    collectives: CollectivesResult | None = None
    filesystems: list[FilesystemMountResult] = Field(default_factory=list)
    stability: StabilityResult | None = None


DDP_BUCKET_BYTES = 25 * 1024**2
FSDP_LAYER_BYTES = 96 * 1024**2


def estimate_dp_communication(
    *,
    model_spec: ModelSpec,
    dtype: str,
    parallel_mode: Literal["single_gpu", "ddp", "fsdp2"],
    world_size: int,
    grad_accum_steps: int,
    l1: L1MicroResult | None,
) -> tuple[float, dict[str, float] | None]:
    """Return bus volume (GB) and isolated ms per collective when all were measured."""
    if world_size <= 1 or parallel_mode == "single_gpu":
        return 0.0, None
    comm_dtype = "bf16" if dtype == "fp8_e4m3" else dtype
    ring_gb = model_spec.weight_bytes(comm_dtype) * (world_size - 1) / world_size / 1e9
    # AllReduce moves two ring volumes; FSDP2 gathers twice per micro-step and syncs once.
    transfers = (
        {"allreduce": 2}
        if parallel_mode == "ddp"
        else {"allgather": 2 * grad_accum_steps, "reducescatter": 1}
    )
    volume_gb = ring_gb * sum(transfers.values())
    if l1 is None or l1.collectives is None:
        return volume_gb, None
    isolated_ms: dict[str, float] = {}
    for collective, passes in transfers.items():
        busbw = max(
            (
                row.busbw_gbps
                for row in l1.collectives.rows
                if row.ranks == world_size
                and row.collective.lower().replace("_", "") == collective
                and row.busbw_gbps > 0
            ),
            default=None,
        )
        if busbw is None:
            return volume_gb, None
        isolated_ms[collective] = ring_gb * passes / busbw * 1e3
    return volume_gb, isolated_ms


def measured_ceilings(
    l1: L1MicroResult | None, *, gpu: bool, dtype: str
) -> tuple[float | None, float | None]:
    """Return only same-device, same-precision L1 measurements (TFLOP/s, GB/s)."""
    if l1 is None:
        return None, None
    if gpu:
        if l1.gpu is None:
            return None, None
        compute = l1.gpu.mamf_tflops.get(dtype)
        bandwidth: float | None = l1.gpu.hbm_triad_gbps
    else:
        compute = l1.cpu.compute_tflops.get(dtype)
        bandwidth = l1.cpu.stream_triad_gbps
    return (
        compute if compute is not None and compute > 0 else None,
        bandwidth if bandwidth is not None and bandwidth > 0 else None,
    )


# ============================================================================
# Level 2 (L2): Isolated Canonical LLM Operator & Compute-Comm Overlap Suite
# ============================================================================


class GemmShape(ResultModel, frozen=True):
    M: PositiveInt
    K: PositiveInt
    N: PositiveInt


class AttentionShape(ResultModel, frozen=True):
    B: PositiveInt
    S: PositiveInt
    Hq: PositiveInt
    Hkv: PositiveInt
    D: PositiveInt


class TokenShape(ResultModel, frozen=True):
    M: PositiveInt
    D: PositiveInt


class MLPShape(TokenShape):
    Dff: PositiveInt


class LossShape(TokenShape):
    V: PositiveInt


class OptimizerShape(ResultModel, frozen=True):
    N_params: PositiveInt


OpCategory = Literal["gemm", "attention", "norm_act_rope", "loss", "optimizer"]
OpShape = GemmShape | AttentionShape | TokenShape | MLPShape | LossShape | OptimizerShape


def _read_legacy_shape(value: Any) -> Any:
    """Decode dimension labels emitted by older results.json bundles at the input boundary."""
    if isinstance(value, str):
        return dict(part.strip().split("=", 1) for part in value.split(","))
    return value


class OpBenchRow(ResultModel):
    op_name: str
    category: OpCategory = "gemm"
    shape: Annotated[OpShape, BeforeValidator(_read_legacy_shape)] = Field(
        validation_alias=AliasChoices("shape", "shape_desc")
    )
    dtype: str
    epilogue_dtype: str | None = None
    cold_cache: bool = True
    flops: float
    bytes_accessed: float
    arithmetic_intensity: float
    timing: TimingSummary
    achieved_tflops: float
    achieved_gbps: float
    l1_bound_time_ms: float | None = None
    kernel_efficiency_pct: float | None = None
    backend_kernel: str | None = None

    @property
    def throughput(self) -> tuple[float, Literal["TFLOPS", "GB/s"]]:
        """Primary rate for operator tables and columnar exports."""
        if self.category in {"gemm", "attention", "loss"} or self.arithmetic_intensity >= 16.0:
            return self.achieved_tflops, "TFLOPS"
        return self.achieved_gbps, "GB/s"

    @property
    def shape_desc(self) -> str:
        return ",".join(f"{key}={value}" for key, value in self.shape.model_dump().items())


class CommOverlapRow(ResultModel):
    ranks: int | None = None
    label: str
    gemm_shape: Annotated[GemmShape | None, BeforeValidator(_read_legacy_shape)] = None
    collective: str
    msg_size_bytes: int
    gemm_alone_ms: float
    comm_alone_ms: float
    serial_sum_ms: float
    concurrent_ms: float
    overlap_efficiency_pct: float
    sm_contention_slowdown_pct: float


class L2OpResult(ResultModel):
    model_id: str = "qwen3_1_7b"
    ops: list[OpBenchRow] = Field(default_factory=list)
    comm_overlaps: list[CommOverlapRow] = Field(default_factory=list)


# ============================================================================
# Level 3 (L3): Analytical Empirical Roofline, Predictor & 6-Bucket Waterfall
# ============================================================================


class RidgePoint(ResultModel):
    dtype: str
    spec_peak_tflops: float | None = None
    spec_bw_gbps: float | None = None
    spec_ridge_flop_per_byte: float | None = None
    empirical_mamf_tflops: float
    empirical_bw_gbps: float
    empirical_ridge_flop_per_byte: float


class WaterfallBuckets(ResultModel):
    """Closed-loop L0 -> L1 -> L2 -> L3 -> L4 step-time decomposition (in milliseconds)."""

    l0_ideal_ms: float | None = None
    l1_empirical_floor_ms: float
    b1_thermal_clock_droop_ms: float = 0.0
    b2_kernel_maturity_ms: float = 0.0
    b3_wave_epilogue_quant_ms: float = 0.0
    b4_cpu_framework_launch_ms: float = 0.0
    b5_exposed_comm_contention_ms: float = 0.0
    b6_mem_sync_residual_ms: float = 0.0
    l2_op_sum_ms: float
    l3_predicted_ms: float
    l4_measured_ms: float
    l3_to_l4_residual_pct: float


class PredictedWorkloadPoint(ResultModel):
    workload_type: Literal["train", "prefill", "decode"]
    key: str
    dtype: str
    l0_ideal_ms: float | None = None
    l1_floor_ms: float
    predicted_ms: float
    dominant_bound: Literal["compute", "memory_bw", "comm", "launch"]
    uses_l2_projections: bool | None = None
    l2_projections_converged: bool | None = None

    def error_pct(self, measured_ms: float) -> float:
        return 100 * (measured_ms - self.predicted_ms) / measured_ms


InferencePhase = Literal["prefill", "decode"]


class InferencePoint(ResultModel, frozen=True):
    """Inference settings shared by L3 predictions and L4 measurements."""

    phase: InferencePhase
    batch: int
    length: int
    kv_dtype: str
    gen_tokens: int = 1
    logits_to_keep: int = 1
    graph: bool = False

    @property
    def key(self) -> str:
        """Stable key in stored L3 predictions."""
        mode = "graph" if self.graph else "eager"
        return (
            f"{self.phase}_b{self.batch}_s{self.length}_kv{self.kv_dtype}"
            f"_gen{self.gen_tokens}_keep{self.logits_to_keep}_{mode}"
        )


class L3RooflineResult(ResultModel):
    ridge_points: list[RidgePoint] = Field(default_factory=list)
    predictions: list[PredictedWorkloadPoint] = Field(default_factory=list)
    waterfalls: dict[str, WaterfallBuckets] = Field(default_factory=dict)

    def match_waterfalls(
        self, l4: L4LLMResult | None
    ) -> dict[str, tuple[WaterfallBuckets, TrainRow]]:
        """Join stored breakdowns only to unambiguous measurements, including on re-export."""
        rows = l4.waterfall_rows if l4 else {}
        return {key: (wf, rows[key]) for key, wf in self.waterfalls.items() if key in rows}

    def match_inference(self, row: InferRow) -> PredictedWorkloadPoint | None:
        if row.adaptive or row.parallelism != (1, 1, 1):
            return None
        key = row.point.key
        matches = [
            p
            for p in self.predictions
            if p.workload_type == row.phase and p.dtype == row.dtype and p.key == key
        ]
        return matches[0] if len(matches) == 1 else None


# ============================================================================
# Level 4 (L4): Canonical Qwen3-1.7B End-to-End Training (1-GPU / DP=N) & Infer
# ============================================================================


class BatchSearch(ResultModel):
    """Outcome on the last successful point of a fixed-context batch sweep."""

    target_batch: int | None
    tested_batches: list[int]
    stop_reason: Literal[
        "plateau",
        "missing_baseline",
        "memory_limit",
        "time_limit",
        "batch_limit",
        "trial_limit",
        "out_of_memory",
        "execution_changed",
        "throughput_drop",
    ]


class BatchRow(ResultModel):
    adaptive: bool = False
    peak_allocated_bytes: int | None = None
    batch_search: BatchSearch | None = None


type TrainingStep = tuple[str, int, int, int]


def training_step(dtype: str, point: TrainPointSpec | TrainRow) -> TrainingStep:
    """Per-device work for both weak scaling and cross-run comparisons."""
    return dtype, point.micro_batch_size, point.seq_len, point.grad_accum_steps


class TrainingPhases(ResultModel):
    """Per-step medians on rank zero, accumulated across all micro-batches."""

    forward_ms: float
    backward_ms: float
    optimizer_ms: float


class TrainRow(BatchRow):
    phases: TrainingPhases | None = None
    adamw_impl: Literal["single", "foreach", "fused"] | None = None
    checkpointed: bool = False
    model_id: str = "qwen3_1_7b"
    dtype: str
    parallel_mode: Literal["single_gpu", "ddp", "fsdp2"] = "single_gpu"
    world_size: int = 1
    micro_batch_size: int
    seq_len: int
    grad_accum_steps: int = 1
    tokens_per_step_per_gpu: int
    global_tokens_per_step: int
    flops_per_step_per_gpu: float
    comm_bus_volume_gb_per_step: float = 0.0
    timing: TimingSummary
    time_per_micro_step_ms: float
    tokens_per_sec_per_gpu: float
    tokens_per_sec_node: float
    achieved_tflops_per_gpu: float
    empirical_mfu_pct: float | None = None
    spec_mfu_pct: float | None = None
    weak_scaling_efficiency_pct: float | None = None
    exposed_comm_ms: float | None = None
    comm_overlap_pct: float | None = None
    mean_power_watts: float | None = None
    tokens_per_joule: float | None = None
    liger_enabled: bool = False
    compiled: bool = False
    fp8_linear_compiled: bool = False

    @property
    def regime_key(self) -> str:
        return (
            f"{self.parallel_mode}_{self.dtype}_b{self.micro_batch_size}"
            f"_s{self.seq_len}_ga{self.grad_accum_steps}"
        )


class InferRow(BatchRow):
    model_id: str = "qwen3_1_7b"
    phase: InferencePhase
    dtype: str
    kv_dtype: str
    world_size: int = 1
    dp_replicas: int = 1
    tp_degree: int = 1
    batch_size: int
    seq_or_context_len: int
    gen_tokens: int = 1
    kv_cache_gb_per_gpu: float
    model_weights_gb_per_gpu: float
    cuda_graph_enabled: bool = False
    logits_to_keep: int = 1
    timing: TimingSummary
    tokens_per_sec_per_gpu: float
    tokens_per_sec_per_user: float
    tokens_per_sec_node: float
    empirical_mfu_pct: float | None = None
    empirical_bwu_pct: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _read_legacy_timing(cls, data: Any) -> Any:
        """Older bundles also stored copies of the phase's timing percentiles."""
        if isinstance(data, dict):
            legacy = {"ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p99_ms"}
            return {key: value for key, value in data.items() if key not in legacy}
        return data

    @property
    def point(self) -> InferencePoint:
        return InferencePoint(
            phase=self.phase,
            batch=self.batch_size,
            length=self.seq_or_context_len,
            kv_dtype=self.kv_dtype,
            gen_tokens=self.gen_tokens,
            logits_to_keep=self.logits_to_keep,
            graph=self.cuda_graph_enabled,
        )

    @property
    def parallelism(self) -> tuple[int, int, int]:
        return self.world_size, self.dp_replicas, self.tp_degree

    @property
    def latency_metric(self) -> str:
        return "TTFT" if self.phase == "prefill" else "TPOT"

    @property
    def empirical_efficiency(self) -> tuple[str, float | None]:
        if self.phase == "prefill":
            return "Emp-MFU", self.empirical_mfu_pct
        return "Emp-BWU", self.empirical_bwu_pct


class L4LLMResult(ResultModel):
    model_id: str = "qwen3_1_7b"
    train_rows: list[TrainRow] = Field(default_factory=list)
    infer_rows: list[InferRow] = Field(default_factory=list)

    @property
    def waterfall_rows(self) -> dict[str, TrainRow]:
        """A stored waterfall can describe only one measurement per training regime."""
        sizes: dict[str, set[int]] = defaultdict(set)
        for row in self.train_rows:
            sizes[row.regime_key].add(row.world_size)
        return unique_by(
            self.train_rows,
            lambda row: (
                f"{row.regime_key}_w{row.world_size}"
                if len(sizes[row.regime_key]) > 1
                else row.regime_key
            ),
        )

    @property
    def best_training(self) -> TrainRow | None:
        """Best observed node throughput across measured training regimes."""
        return max(self.train_rows, key=lambda row: row.tokens_per_sec_node, default=None)

    def headline_inference(
        self, phase: InferencePhase, dtype: str | None = None
    ) -> InferRow | None:
        """Select the longest fixed prefill or the highest observed node decode rate."""
        rows = (
            row
            for row in self.infer_rows
            if row.phase == phase and (dtype is None or row.dtype == dtype)
        )
        if phase == "prefill":
            return max(
                (row for row in rows if not row.adaptive),
                key=lambda row: (row.seq_or_context_len, row.batch_size),
                default=None,
            )
        return max(rows, key=lambda row: row.tokens_per_sec_node, default=None)


# ============================================================================
# Diagnostics, Immutable Manifest, Agent Digest & Full Run Bundle
# ============================================================================


class Anomaly(ResultModel):
    code: str
    severity: Severity
    target: str
    detail: str
    remediation: str


class RunManifest(ResultModel):
    schema_version: str = "1.0.0"
    run_id: str
    created_at_utc: str
    config_sha256: str
    resolved_config: dict[str, Any]
    fingerprint: EnvironmentFingerprint
    preflight_warnings: list[str] = Field(default_factory=list)


class AgentDigest(ResultModel):
    """Token-efficient (<4 KB) executive summary tailored for AI coding agents and CI."""

    schema_version: str = "1.0.0"
    run_id: str
    status: RunStatus
    exit_code: int
    duration_seconds: float
    scratch_cleaned: bool
    residual_scratch_bytes: int
    discovered_hardware: dict[str, Any] = Field(default_factory=dict)
    headline_kpis: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[Anomaly] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class BenchmarkRunBundle(ResultModel):
    """Complete serializable L0->L4 artifact bundle (`results.json`)."""

    manifest: RunManifest
    l0: L0ProbeResult
    l1: L1MicroResult | None = None
    l2: L2OpResult | None = None
    l3: L3RooflineResult | None = None
    l4: L4LLMResult | None = None
    telemetry: list[TelemetrySample] = Field(default_factory=list)
    stage_cpu_usage: dict[str, HostCpuUsage] = Field(default_factory=dict)
    anomalies: list[Anomaly] = Field(default_factory=list)
    digest: AgentDigest
