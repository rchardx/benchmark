"""Level 4 (L4) end-to-end synthetic Qwen3 training benchmark (1-GPU, DDP, and FSDP2)."""

from __future__ import annotations

import gc
import json
import os
import socket
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from statistics import median
from types import MethodType
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from bench.config.schemas import BenchmarkConfig, ModelSpec, TrainPointSpec
from bench.core.models import (
    DDP_BUCKET_BYTES,
    Anomaly,
    L0ProbeResult,
    L1MicroResult,
    TimingSummary,
    TrainingPhases,
    TrainingStep,
    TrainRow,
    estimate_dp_communication,
    measured_ceilings,
    training_step,
    unique_by,
)
from bench.core.timer import _should_stop_early, benchmark_callable
from bench.llmbench.batches import run_batches
from bench.llmbench.synthetic_qwen import (
    build_synthetic_causal_lm,
    generate_zipfian_tokens,
)
from bench.opbench.suite import make_adamw

type _StepBaselines = dict[TrainingStep, float]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_train_torch_dtype(dtype: str, device: torch.device) -> torch.dtype | None:
    if dtype == "fp32":
        return torch.float32
    if dtype == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            return None
        return torch.bfloat16
    if dtype == "fp16":
        return torch.float16
    if dtype == "fp8_e4m3":
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8:
            return None
        return torch.bfloat16
    return None


def _apply_optional_fp8_training(model: nn.Module, dtype: str) -> bool:
    if dtype != "fp8_e4m3":
        return True
    try:
        from torchao.float8 import convert_to_float8_training

        convert_to_float8_training(
            model,
            module_filter_fn=lambda mod, fqn: (
                fqn != "lm_head"
                and isinstance(mod, nn.Linear)
                and mod.in_features % 16 == 0
                and mod.out_features % 16 == 0
            ),
        )
        return True
    except (ImportError, RuntimeError, TypeError, ValueError, AttributeError):
        return False


def _compile_fp8_linears(model: nn.Module) -> None:
    """Share a dynamic token dimension across batch and sequence changes."""
    from torchao.float8.float8_linear import Float8Linear

    compiled = torch.compile(Float8Linear.forward, dynamic=True)

    def forward(layer: Any, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        return compiled(layer, flat).reshape(*x.shape[:-1], layer.out_features)

    for layer in model.modules():
        if isinstance(layer, Float8Linear):
            layer.forward = MethodType(forward, layer)


def _checkpointing(model: nn.Module) -> bool:
    if hasattr(model, "is_activation_checkpointing"):
        return bool(model.is_activation_checkpointing)
    return bool(getattr(model, "is_gradient_checkpointing", False))


def _build_train_row(
    *,
    model_spec: ModelSpec,
    dtype: str,
    parallel_mode: Literal["single_gpu", "ddp", "fsdp2"],
    world_size: int,
    pt: TrainPointSpec,
    timing: TimingSummary,
    device: torch.device,
    l0: L0ProbeResult,
    l1: L1MicroResult | None,
    liger_enabled: bool,
    compiled: bool,
    single_gpu_step_ms: float | None = None,
) -> TrainRow:
    gpu = device.type == "cuda"
    emp_mamf_tflops, _ = measured_ceilings(l1, gpu=gpu, dtype=dtype)
    hardware = l0.gpus[0] if gpu else l0.cpu
    spec_tflops = hardware.derived_dense_tflops_spec.get(dtype)
    toks_per_gpu = pt.micro_batch_size * pt.seq_len * pt.grad_accum_steps
    global_toks = toks_per_gpu * world_size
    flops_per_gpu = float(toks_per_gpu) * model_spec.train_flops_per_token(pt.seq_len)

    step_s = max(timing.p50_ms * 1e-3, 1e-12)
    micro_ms = timing.p50_ms / float(pt.grad_accum_steps)
    tok_s_gpu = toks_per_gpu / step_s
    tok_s_node = tok_s_gpu * world_size
    ach_tflops_gpu = (flops_per_gpu / step_s) / 1e12
    emp_mfu = (ach_tflops_gpu / emp_mamf_tflops) * 100.0 if emp_mamf_tflops is not None else None
    spec_mfu = (
        (ach_tflops_gpu / spec_tflops) * 100.0
        if (spec_tflops is not None and spec_tflops > 0.0)
        else None
    )

    comm_vol_gb, collective_ms = estimate_dp_communication(
        l1=l1,
        model_spec=model_spec,
        dtype=dtype,
        parallel_mode=parallel_mode,
        world_size=world_size,
        grad_accum_steps=pt.grad_accum_steps,
    )

    isolated_comm_ms = sum(collective_ms.values()) if collective_ms else None
    weak_scale_pct: float | None = None
    exposed_comm_ms: float | None = None
    comm_overlap_pct: float | None = None
    if parallel_mode == "single_gpu" or world_size == 1:
        weak_scale_pct = 100.0
        exposed_comm_ms = 0.0
    elif single_gpu_step_ms is not None and single_gpu_step_ms > 0.0:
        weak_scale_pct = 100.0 * single_gpu_step_ms / timing.p50_ms
        exposed_comm_ms = max(0.0, timing.p50_ms - single_gpu_step_ms)
        if isolated_comm_ms is not None and isolated_comm_ms > 0.0:
            comm_overlap_pct = max(
                0.0, min(100.0, (1.0 - exposed_comm_ms / isolated_comm_ms) * 100.0)
            )

    # L1 power comes from different workloads; it cannot establish training energy.
    return TrainRow(
        model_id=model_spec.model_id,
        dtype=dtype,
        parallel_mode=parallel_mode,
        world_size=world_size,
        micro_batch_size=pt.micro_batch_size,
        seq_len=pt.seq_len,
        grad_accum_steps=pt.grad_accum_steps,
        tokens_per_step_per_gpu=toks_per_gpu,
        global_tokens_per_step=global_toks,
        flops_per_step_per_gpu=flops_per_gpu,
        comm_bus_volume_gb_per_step=comm_vol_gb,
        timing=timing,
        time_per_micro_step_ms=micro_ms,
        tokens_per_sec_per_gpu=tok_s_gpu,
        tokens_per_sec_node=tok_s_node,
        achieved_tflops_per_gpu=ach_tflops_gpu,
        empirical_mfu_pct=emp_mfu,
        spec_mfu_pct=spec_mfu,
        weak_scaling_efficiency_pct=weak_scale_pct,
        exposed_comm_ms=exposed_comm_ms,
        comm_overlap_pct=comm_overlap_pct,
        liger_enabled=liger_enabled,
        compiled=compiled,
    )


@dataclass
class _TrainStep:
    model: Any
    optimizer: torch.optim.Optimizer
    tokens: torch.Tensor
    accumulation: int
    mode: Literal["single_gpu", "ddp", "fsdp2"] = "single_gpu"
    stamps: list[list[Any]] = field(default_factory=list)

    def _stamp(self) -> Any:
        if self.tokens.is_cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter_ns()

    def __call__(self) -> None:
        marks = [self._stamp()]
        self.optimizer.zero_grad(set_to_none=True)
        for micro in range(self.accumulation):
            last = micro + 1 == self.accumulation
            if self.mode == "fsdp2":
                self.model.set_requires_gradient_sync(last)
            with self.model.no_sync() if self.mode == "ddp" and not last else nullcontext():
                loss = (
                    self.model(input_ids=self.tokens, labels=self.tokens, use_cache=False).loss
                    / self.accumulation
                )
                marks.append(self._stamp())
                loss.backward()
                marks.append(self._stamp())
        self.optimizer.step()
        marks.append(self._stamp())
        self.stamps.append(marks)

    def phases(self, iters: int) -> TrainingPhases:
        # Read only after the outer timer synchronizes. Discard warmups and
        # sum each phase within an optimizer step before taking its median.
        samples = []
        for marks in self.stamps[-iters:]:
            intervals = [
                float(a.elapsed_time(b)) if self.tokens.is_cuda else (b - a) / 1e6
                for a, b in pairwise(marks)
            ]
            samples.append((sum(intervals[:-1:2]), sum(intervals[1::2]), intervals[-1]))
        fwd, bwd, opt = (median(values) for values in zip(*samples, strict=True))
        return TrainingPhases(forward_ms=fwd, backward_ms=bwd, optimizer_ms=opt)


def _run_single_device_training_for_dtype(
    *,
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    dtype: str,
    torch_dt: torch.dtype,
    device: torch.device,
    l0: L0ProbeResult,
    l1: L1MicroResult | None,
) -> tuple[list[TrainRow], list[Anomaly]]:
    anomalies: list[Anomaly] = []

    if device.type == "cuda" and torch.cuda.is_available():
        gc.collect()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        free_vram, total_vram = torch.cuda.mem_get_info(device)
        bytes_per_param = (
            10.5 if dtype == "fp8_e4m3" else (16.0 if torch_dt == torch.float32 else 8.0)
        )
        min_act_bytes = min(
            12 * pt.micro_batch_size * pt.seq_len * model_spec.arch.hidden_size
            for pt in cfg.stages.l4_llm.train_points
        )
        required_bytes = int(model_spec.total_params * bytes_per_param) + min_act_bytes
        if required_bytes > min(free_vram, int(total_vram * 0.92)):
            anomalies.append(
                Anomaly(
                    code="L4_TRAIN_VRAM_BUDGET_SKIPPED",
                    severity="info",
                    target=f"l4_llm.train.{dtype}",
                    detail=(
                        f"Skipped L4 {dtype} full-model training ({required_bytes / 1e9:.1f} GB "
                        f"estimated minimum vs {free_vram / 1e9:.1f} GB free and "
                        f"{total_vram / 1e9:.1f} GB physical VRAM)."
                    ),
                    remediation="Free device memory, use a larger GPU or benchmark sharded training.",
                )
            )
            return [], anomalies

    model, liger_enabled = build_synthetic_causal_lm(
        cfg,
        model_spec,
        device=device,
        dtype=torch_dt,
        for_training=True,
    )
    if not _apply_optional_fp8_training(model, dtype):
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return (
            [],
            [
                Anomaly(
                    code="L4_TRAIN_DTYPE_UNAVAILABLE",
                    severity="info",
                    target=f"l4_llm.train.{dtype}",
                    detail=f"Training conversion for {dtype} was unavailable; no throughput was recorded.",
                    remediation="Verify the TorchAO and PyTorch versions and device support.",
                )
            ],
        )

    model.train()
    if device.type == "cuda" and torch.cuda.is_available():
        _, total_vram_ckpt = torch.cuda.mem_get_info(device)
        max_toks = max(
            (p.micro_batch_size * p.seq_len for p in cfg.stages.l4_llm.train_points),
            default=0,
        )
        # On 16 GiB WSL2 GPUs, WDDM spills >15.6 GB allocations over PCIe without raising OOM;
        # proactively enable activation checkpointing when M >= 1024 on tight VRAM budgets.
        if total_vram_ckpt < int(model_spec.total_params * 11.5) and max_toks >= 1024:
            ckpt_init = getattr(model, "gradient_checkpointing_enable", None)
            if callable(ckpt_init):
                if hasattr(model, "config"):
                    model.config.use_cache = False
                ckpt_init()

    compiled = False
    exec_model: Any = model
    if cfg.workload.use_torch_compile and device.type == "cuda":
        try:
            exec_model = torch.compile(model)
            compiled = True
        except (RuntimeError, TypeError, ValueError):
            exec_model = model
            compiled = False

    fp8_linear_compiled = dtype == "fp8_e4m3" and cfg.workload.compile_fp8_linear and not compiled
    if fp8_linear_compiled:
        _compile_fp8_linears(model)
    optimizer = make_adamw(cfg, model.parameters())
    train_stats = cfg.workload.stats.model_copy(update={"flush_llc_cache": False})

    def measure(pt: TrainPointSpec, extra: bool) -> TrainRow | None:
        tokens = generate_zipfian_tokens(
            pt.micro_batch_size,
            pt.seq_len,
            model_spec.arch.vocab_size,
            seed=cfg.workload.seed + pt.micro_batch_size * 31 + pt.seq_len,
            device=device,
        )
        step_fn = _TrainStep(exec_model, optimizer, tokens, pt.grad_accum_steps)

        def time_step() -> TimingSummary:
            return benchmark_callable(step_fn, stats=train_stats, device=device)

        try:
            try:
                timing = time_step()
            except torch.cuda.OutOfMemoryError:
                # A search point may not switch the execution path to fit.
                if extra or _checkpointing(model):
                    raise
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                if hasattr(model, "config"):
                    model.config.use_cache = False
                model.gradient_checkpointing_enable()
                timing = time_step()
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            anomalies.append(
                Anomaly(
                    code="L4_TRAIN_POINT_OOM_SKIPPED",
                    severity="info",
                    target=f"l4_llm.train.{dtype}.b{pt.micro_batch_size}_s{pt.seq_len}",
                    detail=f"Skipped B={pt.micro_batch_size}, S={pt.seq_len}, GA={pt.grad_accum_steps} due to VRAM ceiling.",
                    remediation="Reduce the micro-batch or sequence length.",
                )
            )
            return None

        row = _build_train_row(
            model_spec=model_spec,
            dtype=dtype,
            parallel_mode="single_gpu",
            world_size=1,
            pt=pt,
            timing=timing,
            device=device,
            l0=l0,
            l1=l1,
            liger_enabled=liger_enabled,
            compiled=compiled,
        )
        row.checkpointed = _checkpointing(model)
        row.phases = step_fn.phases(timing.iters)
        row.fp8_linear_compiled = fp8_linear_compiled
        row.adamw_impl = cfg.workload.adamw_impl

        return row

    rows = run_batches(
        cfg.stages.l4_llm.train_points,
        measure,
        cfg=cfg,
        spec=model_spec,
        dtype=dtype,
        device=device,
        l1=l1,
    )
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows, anomalies


def _step_baselines(rows: list[TrainRow]) -> _StepBaselines:
    """Match distributed steps to unambiguous fixed single-device measurements."""
    fixed = (r for r in rows if not r.adaptive and not r.compiled and not r.checkpointed)
    unique = unique_by(fixed, lambda r: training_step(r.dtype, r))
    return {key: row.timing.p50_ms for key, row in unique.items()}


def _wrap_fsdp2(model: nn.Module, world_size: int) -> nn.Module:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dev_type = next(model.parameters()).device.type
    mesh = init_device_mesh(dev_type, (world_size,))
    base = getattr(model, getattr(model, "base_model_prefix", "model"), None)
    if base is not None and hasattr(base, "layers"):
        for layer in base.layers:
            fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _dp_worker_entry(
    rank: int,
    world_size: int,
    master_port: int,
    backend: str,
    cfg_dump: dict[str, Any],
    spec_dump: dict[str, Any],
    modes: tuple[Literal["ddp", "fsdp2"], ...],
    dtype: str,
    result_file: str,
) -> None:
    cfg = BenchmarkConfig.model_validate(cfg_dump)
    os.environ.update(cfg.execution.inject_comm_env)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    use_cuda = backend == "nccl"
    device = torch.device(f"cuda:{rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    else:
        torch.set_num_threads(1)
    dist.init_process_group(
        backend=backend, rank=rank, world_size=world_size, device_id=device if use_cuda else None
    )

    try:
        model_spec = ModelSpec.model_validate(spec_dump)
        torch_dt = _resolve_train_torch_dtype(dtype, device)
        train_stats = cfg.workload.stats.model_copy(update={"flush_llc_cache": False})
        worker_records: list[dict[str, Any]] = []

        for mode in modes:
            if torch_dt is None:
                base_model, liger_enabled = None, False
            else:
                base_model, liger_enabled = build_synthetic_causal_lm(
                    cfg,
                    model_spec,
                    device=device,
                    dtype=torch_dt,
                    for_training=True,
                )
            # All ranks must agree before any enters the DDP/FSDP constructor's collectives.
            ready = base_model is not None and _apply_optional_fp8_training(base_model, dtype)
            all_ready = torch.tensor(int(ready), device=device)
            dist.all_reduce(all_ready, op=dist.ReduceOp.MIN)
            if not all_ready.item():
                del base_model
                continue
            assert base_model is not None
            base_model.train()

            if dtype == "fp8_e4m3" and cfg.workload.compile_fp8_linear and mode == "ddp":
                _compile_fp8_linears(base_model)
            dp_model: Any
            if mode == "ddp":
                ddp_kwargs: dict[str, Any] = {"bucket_cap_mb": DDP_BUCKET_BYTES // 1024**2}
                if use_cuda:
                    ddp_kwargs["device_ids"] = [rank]
                dp_model = nn.parallel.DistributedDataParallel(base_model, **ddp_kwargs)
            else:
                dp_model = _wrap_fsdp2(base_model, world_size=world_size)

            optimizer = make_adamw(cfg, dp_model.parameters())

            for pt in cfg.stages.l4_llm.train_points:
                tokens = generate_zipfian_tokens(
                    pt.micro_batch_size,
                    pt.seq_len,
                    model_spec.arch.vocab_size,
                    seed=cfg.workload.seed + rank * 997 + pt.seq_len,
                    device=device,
                )
                step_fn = _TrainStep(dp_model, optimizer, tokens, pt.grad_accum_steps, mode)

                dist.barrier()
                for _ in range(train_stats.warmup_iters):
                    step_fn()
                if use_cuda:
                    torch.cuda.synchronize(device)
                dist.barrier()

                samples_ms: list[float] = []
                for _ in range(train_stats.max_measure_iters):
                    if use_cuda:
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        step_fn()
                        ev1.record()
                        torch.cuda.synchronize(device)
                        local_ms = float(ev0.elapsed_time(ev1))
                    else:
                        t0 = time.perf_counter_ns()
                        step_fn()
                        local_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

                    t_tensor = torch.tensor([local_ms], device=device, dtype=torch.float64)
                    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
                    samples_ms.append(float(t_tensor.item()))
                    # Every rank observes the same vector of slowest-rank durations.
                    if _should_stop_early(samples_ms, train_stats, sum(samples_ms)):
                        break

                if rank == 0:
                    summary = TimingSummary.from_samples_ms(
                        samples_ms, warmup_iters=train_stats.warmup_iters
                    )
                    worker_records.append(
                        {
                            "mode": mode,
                            "pt": pt.model_dump(),
                            "timing": summary.model_dump(),
                            "liger_enabled": liger_enabled,
                            "phases": step_fn.phases(summary.iters).model_dump(),
                        }
                    )

            optimizer.zero_grad(set_to_none=True)
            # The step owns the previous model and optimizer across mode changes.
            del step_fn, optimizer, dp_model, base_model
            if use_cuda:
                gc.collect()
                torch.cuda.empty_cache()

        if rank == 0:
            Path(result_file).write_text(json.dumps(worker_records), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _dp_reference_config(cfg: BenchmarkConfig) -> BenchmarkConfig:
    """Measure only fixed single-device steps when the caller requested DP alone."""
    return cfg.model_copy(
        update={
            "workload": cfg.workload.model_copy(update={"use_torch_compile": False}),
            "stages": cfg.stages.model_copy(
                update={"l4_llm": cfg.stages.l4_llm.model_copy(update={"adaptive_batch": False})}
            ),
        }
    )


def run_distributed_dp_benchmark(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None = None,
    *,
    world_size: int = 2,
    backend: Literal["nccl", "gloo"] = "gloo",
    modes: tuple[Literal["ddp", "fsdp2"], ...] = ("ddp", "fsdp2"),
    dtype: str = "fp32",
    single_gpu_baselines: _StepBaselines | None = None,
) -> list[TrainRow]:
    """Benchmark DDP/FSDP2 against eager, non-checkpointed single-device optimizer steps.

    Baselines are p50 step milliseconds keyed by (dtype, B, S, GA). Only None requests
    a fresh reference run; missing points have no scaling or overlap estimate.
    """
    use_cuda = backend == "nccl" and torch.cuda.is_available()
    ref_device = torch.device("cuda:0" if use_cuda else "cpu")
    torch_dt = _resolve_train_torch_dtype(dtype, ref_device)
    if torch_dt is None:
        return []

    baselines = single_gpu_baselines
    if baselines is None:
        reference_rows, _ = _run_single_device_training_for_dtype(
            cfg=_dp_reference_config(cfg),
            model_spec=model_spec,
            dtype=dtype,
            torch_dt=torch_dt,
            device=ref_device,
            l0=l0,
            l1=l1,
        )
        baselines = _step_baselines(reference_rows)

    port = _find_free_port()
    with tempfile.NamedTemporaryFile(prefix="bench_dp_", suffix=".json", delete=False) as tmp:
        result_path = Path(tmp.name)

    try:
        mp.spawn(
            _dp_worker_entry,
            args=(
                world_size,
                port,
                backend,
                cfg.model_dump(mode="json"),
                model_spec.model_dump(mode="json"),
                modes,
                dtype,
                str(result_path),
            ),
            nprocs=world_size,
            join=True,
        )
        raw_records = json.loads(result_path.read_text(encoding="utf-8"))
    finally:
        result_path.unlink(missing_ok=True)

    dp_rows: list[TrainRow] = []
    for rec in raw_records:
        pt = TrainPointSpec.model_validate(rec["pt"])
        timing = TimingSummary.model_validate(rec["timing"])
        mode: Literal["ddp", "fsdp2"] = rec["mode"]
        row = _build_train_row(
            model_spec=model_spec,
            dtype=dtype,
            parallel_mode=mode,
            world_size=world_size,
            pt=pt,
            timing=timing,
            device=ref_device,
            l0=l0,
            l1=l1,
            liger_enabled=bool(rec["liger_enabled"]),
            compiled=False,
            single_gpu_step_ms=None
            if mode == "fsdp2" and dtype == "fp8_e4m3" and cfg.workload.compile_fp8_linear
            else baselines.get(training_step(dtype, pt)),
        )
        row.fp8_linear_compiled = (
            mode == "ddp" and dtype == "fp8_e4m3" and cfg.workload.compile_fp8_linear
        )
        row.phases = TrainingPhases.model_validate(rec["phases"])
        row.adamw_impl = cfg.workload.adamw_impl
        dp_rows.append(row)
    return dp_rows


def run_l4_training(
    cfg: BenchmarkConfig,
    model_spec: ModelSpec,
    l0: L0ProbeResult,
    l1: L1MicroResult | None = None,
) -> tuple[list[TrainRow], list[Anomaly]]:
    """Run L4 synthetic Qwen3-1.7B training across configured dtypes and `1-GPU` / `DP=N` modes."""
    if (
        not cfg.stages.l4_llm.enabled
        or not cfg.stages.l4_llm.run_training
        or not cfg.stages.l4_llm.train_points
    ):
        return [], []

    cfg.enforce_offline_env()
    use_gpu = bool(l0.gpus and torch.cuda.is_available())
    device = torch.device("cuda:0" if use_gpu else "cpu")

    train_dtypes: list[tuple[str, torch.dtype]] = []
    for dt in cfg.workload.dtypes:
        tdt = _resolve_train_torch_dtype(dt, device)
        if tdt is not None:
            train_dtypes.append((dt, tdt))
    if not train_dtypes:
        fallback_dt = "bf16" if (use_gpu and torch.cuda.is_bf16_supported()) else "fp32"
        train_dtypes = [(fallback_dt, torch.bfloat16 if fallback_dt == "bf16" else torch.float32)]

    all_rows: list[TrainRow] = []
    all_anomalies: list[Anomaly] = []
    dp_modes_requested: tuple[Literal["ddp", "fsdp2"], ...] = tuple(
        m
        for m in cfg.stages.l4_llm.dp_modes
        if m in {"ddp", "fsdp2"}  # type: ignore[misc]
    )
    visible_gpus = min(len(l0.gpus), torch.cuda.device_count()) if use_gpu else 0

    sizes = [visible_gpus]
    if cfg.stages.l4_llm.sweep_dp_sizes:
        sizes = [2**i for i in range(1, visible_gpus.bit_length()) if 2**i < visible_gpus] + sizes

    report_single = "single_gpu" in cfg.stages.l4_llm.dp_modes or visible_gpus < 2
    run_dp = bool(dp_modes_requested) and visible_gpus >= 2 and not dist.is_initialized()
    if not report_single and not run_dp:
        return [], []

    single_cfg = cfg if report_single else _dp_reference_config(cfg)
    for dt_name, torch_dt in train_dtypes:
        reference_rows, anoms = _run_single_device_training_for_dtype(
            cfg=single_cfg,
            model_spec=model_spec,
            dtype=dt_name,
            torch_dt=torch_dt,
            device=device,
            l0=l0,
            l1=l1,
        )
        if report_single:
            all_rows.extend(reference_rows)
            all_anomalies.extend(anoms)
        if use_gpu:
            gc.collect()
            torch.cuda.empty_cache()

        if run_dp:
            baselines = _step_baselines(reference_rows)
            for size in sizes:
                dp_rows = run_distributed_dp_benchmark(
                    cfg,
                    model_spec,
                    l0,
                    l1,
                    world_size=size,
                    backend="nccl",
                    modes=dp_modes_requested,
                    dtype=dt_name,
                    single_gpu_baselines=baselines,
                )
                all_rows.extend(dp_rows)

    return all_rows, all_anomalies
