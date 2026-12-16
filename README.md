# bench — Hardware Benchmarking for LLM Training and Inference

[![CI](https://img.shields.io/github/actions/workflow/status/rchardx/benchmark/ci.yml?branch=main&style=flat-square&label=CI&logo=githubactions&logoColor=white)](https://github.com/rchardx/benchmark/actions/workflows/ci.yml?query=branch%3Amain)
[![Python](https://img.shields.io/badge/python-%3E%3D3.12-3776ab?style=flat-square&logo=python&logoColor=white)](#quickstart)
[![License](https://img.shields.io/github/license/rchardx/benchmark?style=flat-square&label=License&color=0969da)](LICENSE)

`bench` is a **hardware-agnostic, 100% offline/air-gapped** benchmarking framework that evaluates target servers and clusters for **LLM training and inference** across **CPU, GPU (NVIDIA CUDA and AMD ROCm), Inter-GPU Interconnect (`NVLink` / `xGMI` / `PCIe`), RDMA/Ethernet Collectives, and Filesystems (`Cold O_DIRECT` vs. `Warm Page-Cache`)**.

Instead of relying on vendor whitepaper FLOPS or black-box end-to-end scripts, `bench` establishes a **5-Level Closed-Loop Evidence Chain**:

1. **`L0` — Dynamic Hardware and Environment Fingerprint**: Discovers CPU/NUMA/NPS, active GPU SM/CU count, L2/LLC cache size, negotiated vs. capable PCIe width/gen, NVLink/xGMI topology, writable mounts, RDMA NICs, governor/THP/ACS state, and software versions with **zero hardcoded hardware YAML profiles**.
2. **`L1` — Empirical Hardware Ceilings (`microbench/`)**: Reports best observed `MAMF` (matrix multiplication throughput across `BF16`/`FP8`/`FP4`), CPU STREAM and GPU BabelStream Triad bandwidth, pointer-chasing cache/memory latency ladders, `N × N` Inter-GPU P2P and `4 KiB → 4 GiB` Collectives (`25 MiB` DDP bucket, `100 MiB` 1-layer FSDP2, `3.44 GB` full `Qwen3-1.7B` gradient), **Cold `O_DIRECT` vs. Warm Page-Cache Filesystem speed** (using auto-cleaned temporary scratch), and sustained thermal/clock-droop stability.
3. **`L2` — Isolated `Qwen3-1.7B` Operator Suite (`opbench/`)**: Measures cold-cache GEMMs, causal GQA SDPA/FlashAttention, fused `RMSNorm`/`QK-Norm`/`RoPE`/`SwiGLU`/`FusedLinearCrossEntropy` (`Liger-Kernel`), and concurrent **`GEMM × Inter-GPU Collective` overlap** (overlap efficiency and SM/CU contention).
4. **`L3` — White-Box Analytical Roofline and Predictor (`roofline/`)**: Computes Empirical Roofline ridge points (`AI* = P_MAMF / BW_HBM_emp`) and predicts end-to-end training step time, prefill `TTFT`, and decode `TPOT` bottom-up from `L1` and `L2`.
5. **`L4` — Canonical `Qwen3-1.7B` End-to-End Training and Inference (`llmbench/`)**: Runs **100% offline deterministic synthetic weights and Zipfian tokens** (`HF_HUB_OFFLINE=1`, zero network downloads or checkpoint files required), contrasting **`1-GPU` vs. `DP=N` (`DP8` `DDP` and `FSDP2`, `grad_accum=1` vs. `4`)** weak-scaling efficiency, `Empirical-MFU`, and graph-captured decode `TPOT`/`Empirical-BWU`. The training breakdown reconciles model estimates with measurements, not six independently measured causes.

## Interpreting GPU measurements

- STREAM Triad computes `a[i] = b[i] + 3 × c[i]`. The two reads and one
  write count as 24 bytes per CPU FP64 element or 12 per GPU FP32 element.
  GB/s measures logical traffic divided by time, not physical DRAM counters.
  Both use post-warmup median times. On Linux, native STREAM requests one
  OpenMP worker per available physical core and pins the same team for
  first touch and all four operations. `l1.cpu.stream_threads` records the
  actual team size, which OpenMP may limit.
  Each array targets 1.5 times the aggregate L3 size within RAM limits.
  On Xeon, L0 counts populated 64-bit channels from Intel EDAC and reads
  configured memory rates from udev. Symmetric sockets with only partial
  rate data carry an estimated peak. Missing or conflicting rates leave
  the peak unavailable.
- L1 varies token rows M from 2,048 to 16,384 at fixed N = K = 8,192.
  The best observed rate, Triad bandwidth and launch latency determine
  a target M. A plateau requires reaching that target and three consecutive
  points within 3% of the best, with adequate duration and low variation.
  Square and model projection controls vary N and K within the same
  memory and time limits. Only the fixed series establishes a plateau.
  MAMF uses the highest median throughput across all tested shapes.
  The fastest sample is shown separately and can average several calls.
  With at least two clock readings during a trial (including warmup),
  the report estimates throughput from median MHz, reported SM/CU count
  and architecture FLOPs per cycle. This estimate leaves the L0 specification
  and measured MAMF unchanged. See `l1.gpu.mamf_sweeps` in `results.json`.
- Quick, standard and burn-in retain all fixed points before growing the
  single-GPU batch. Training and prefill allow three extra trials per
  precision, decode allows four. Quick doubles the batch when budgets
  permit. Training holds gradient accumulation at one. Context, precision
  and execution path must match for a plateau. Growth stops on memory,
  time, trial or shape limits, execution changes or a throughput drop.
  Use `-o stages.l4_llm.adaptive_batch=false` for fixed points only or
  `-o stages.l4_llm.adaptive_extra_trials=6` to allow six extra trials
  per precision and phase within the same safety limits.
- Distributed training uses fixed points on all visible GPUs by default.
  With `-o stages.l4_llm.sweep_dp_sizes=true` it also measures powers of
  two from two GPUs up to the visible count. The first ranks participate
  at each size. All sizes share one set of single-GPU baselines per
  precision, even when only distributed modes are requested.
  L3 communication estimates require matching rank counts.
- Hot GPU samples can contain multiple kernel calls. Latencies are per call;
  timed work in milliseconds is `mean_ms × iters × repeats_per_sample`. L2 operators
  can challenge, but never silently replace, the L1 reference. CV is the
  sample standard deviation divided by the mean. Check the sample count,
  duration and CV together: exhausting a trial limit is not convergence.
  Cold GPU trials evict the cache before every warmup and measured operation.
  Trials that reach `max_measure_iters` before `min_measure_ms` may
  continue up to `workload.stats.max_cold_gpu_iters` when set. Each extra
  operation has its own event pair. Eviction time is excluded, and the
  reported CV still uses the individual latencies. Quick enables
  `workload.stats.repeat_noisy_cold_gpu` to repeat a cold GPU trial once
  when CV exceeds the target. Both trials have the same per-trial budget
  and warmup. Statistics pool every latency. The reported p50 spread is the
  absolute difference between trial medians divided by their midpoint.
- GPU runs warn about possible host contention when median CPU usage
  reaches 80% over at least ten telemetry ticks during L2 or L4.
  CPU usage includes the benchmark itself. Stage medians include all ticks,
  even after the raw telemetry trace reaches its 200,000-record limit.
- L1 uses NCCL/RCCL test binaries when they cover all four collectives at
  every requested size that fits the memory budget. Otherwise PyTorch runs
  the full sweep. External tools supply `tool_time_us` (`tool_time_ms` in
  Parquet). PyTorch computes latency percentiles from the slowest rank in
  each iteration. `execution.inject_comm_env` applies to external collective
  tools and local L1, L2 and L4 ranks. RDMA measurements are local loopback tests.
- L2 measures BF16 GEMM overlap using a real process group across local GPUs.
  The 96 MiB FSDP2 point measures AllGather and ReduceScatter separately.
  Other sizes measure AllReduce. L3 matches the operation, rank count and
  payload (25 MiB for DDP, 96 MiB for FSDP2) for BF16 communication.
  Only time beyond the serial sum counts as contention, expressed as a
  percentage of isolated communication time. L3 applies overlap and contention
  only to transfers eligible for overlap. Without a matching L2 point it
  assumes 85% overlap and 3.5% contention. Without the required L1
  collective bandwidth it omits that distributed prediction.
- B is the micro-batch per device, S the sequence length, and GA the number
  of micro-steps per optimizer update. For example, B=2, S=2048 and GA=2
  process 8,192 tokens per GPU per update. If no training preset fits, only
  a B=1, S=256, GA=1 smoke test is considered, subject to a physical memory
  check. A smoke test is not evidence of peak training throughput.
- L2 and L4 share `workload.adamw_impl`. The default `single` uses
  PyTorch's single-tensor AdamW. Select `foreach` or `fused` for comparison.
  In L4, `phases` contains rank-zero medians for forward (including gradient
  reset), backward and AdamW. Micro-batches are summed per step. The
  distributed step timer uses the slowest rank in each iteration.
  Independent phase medians can differ from total step latency.
- FP8 training uses TorchAO with dynamic activation and weight scaling.
  Single-device and DDP runs compile the FP8 linear projections with a
  shared token dimension. Set `-o workload.compile_fp8_linear=false` for
  eager projections. Full-model compilation takes precedence on one device.
  FSDP2 uses eager projections and needs an eager baseline for weak scaling.
- GPU prefill and decode use CUDA Graph replay by default. Timings exclude
  graph construction. Prefill includes the first token selection. Set
  `-o stages.l4_llm.use_cuda_graphs=false` to time eager execution.
- Low-precision inference packs decoder projections, not embeddings, the
  output head or the KV cache. NVFP4 uses signed E2M1 pairs and one E4M3
  scale per 16 values, without tensor-wide calibration. L4 includes activation
  packing; L1 and L2 GEMM time prepacked inputs. Synthetic throughput does
  not establish numerical quality on a trained model.
- L3 uses the larger of compute and memory times for each roofline floor.
  Operator scaling, launch costs and overlap are estimates. The signed
  residual is measured time minus prediction. L3 predictions apply to fixed,
  single-replica inference when context, batch, precision, generation length,
  output settings and graph execution match. Attention and the output head
  use the base precision. L2 measures unfused projection shapes for fixed
  GPU inference points, including FP8 row padding. When any shape is missing,
  L3 uses an optimistic model that cannot resolve device-side launch gaps
  or poor tile utilization. Shape coverage does not imply timing convergence.
  The largest absolute error above 15% among matched, statistically converged
  L4 points triggers a warning per inference phase. Check variability, execution
  path and memory pressure before assigning a cause. Training energy is
  unavailable without power measured during that workload.
- Empirical efficiency requires a matching measurement. Missing baselines are
  unavailable, not a fraction of vendor peak. Training compares the same dtype,
  micro-batch, sequence length and accumulation count. Inference runs one replica:
  node throughput is not scaled by the number of idle GPUs. TTFT includes cache
  construction and greedy token selection, not tokenization or serving overhead.

For two runs, `bench compare` pairs measurements by workload and skips points
that occur more than once in either run. Filesystem comparisons require the same
mountpoint, I/O engine, tested scratch size and configured sequential file and
block sizes. L4 requires the same model, precision,
batch, sequence length, parallelism and execution settings. Fixed and adaptive
batches are compared separately. Inference also matches KV precision, generation
length, retained logits and graph execution.

## AI Agent Autonomous Benchmark Guide

> **User Prompt**: Tell your coding agent (Claude Code, Antigravity, Codex, Cursor):
> *"Read `README.md` in `/path/to/benchmark` and autonomously benchmark this machine, then present the results."*

### Agent Execution Protocol

Follow these 4 phases sequentially without asking for human confirmation:

1. **Detect Hardware and Bootstrap Environment (Never Clobber Container PyTorch)**:
   - If running inside a GPU container where `python3 -c "import torch"` already succeeds:

     ```bash
     uv venv --system-site-packages .venv && source .venv/bin/activate
     # NVIDIA GPU container (nvidia-smi present):
     uv pip install --no-build-isolation -e . nvidia-ml-py cuda-python cuda-core liger-kernel ninja setuptools
     # AMD ROCm container (amd-smi or /dev/kfd present):
     uv pip install --no-build-isolation -e . amdsmi ninja setuptools && uv pip install --no-deps "liger-kernel>=0.5.9"
     ```

   - Else on bare-metal, VM, or WSL2 (install `uv` if missing, use Python 3.12):

     ```bash
     uv python install 3.12
     # NVIDIA GPU detected (nvidia-smi):
     uv sync --managed-python --extra cuda
     # AMD ROCm GPU detected (amd-smi or /dev/kfd):
     uv sync --extra rocm && uv pip install --no-deps "liger-kernel>=0.5.9"
     # CPU-only host:
     uv sync --extra cpu
     ```

2. **Non-Destructive Preflight and Mountpoint Discovery**:

   GPU runs require a C compiler and Python development headers for Triton.
   The managed Python distribution includes the headers. On NVIDIA systems,
   `bench doctor` and `bench run` check assembler support for all visible GPUs.
   If Triton's bundled `ptxas` lacks a target, they look for a compatible
   toolkit assembler on `PATH` or in the CUDA installation. An explicit
   `TRITON_PTXAS_PATH` takes precedence.

   ```bash
   uv run bench doctor --json
   uv run bench probe --fs-mounts auto --json
   ```

   Inspect discovered CPUs, GPUs, NICs, writable filesystem mountpoints (local NVMe, `/tmp`, NFS/Lustre/WEKA/GPFS), and preflight warnings (for example `powersave` governor, degraded PCIe link width, or small `tmpfs`).

3. **Execute Autonomous Benchmark Suite**:
   - Run the standard single-node acceptance suite (~10–15 min, auto-scales to `<=80%` free VRAM and `<=15%` free disk, 100% offline synthetic `Qwen3-1.7B` weights, auto-cleans all scratch files):

     ```bash
     uv run bench run --suite standard --fs-mounts auto --yes --json
     ```

   - Use `--suite quick` for an end-to-end check, `--suite micro-only` for `L0 + L1` hardware ceilings only, or `--suite burn-in` (~45–60 min) when a 30-min sustained thermal burn-in is requested.
   - **Exit Codes**: `0` = Healthy; `2` = Completed with hardware/filesystem/env warnings (results are valid and saved—inspect `anomalies[]`); `3` = Preflight/dependency block; `4` = Runtime failure (scratch still cleaned).

4. **Verify Zero Leftover State and Summarize**:
   - Read `runs/latest/agent_digest.json` (confirm `"scratch_cleaned": true` and `"residual_scratch_bytes": 0`) and `runs/latest/summary.md`.
   - Report to the user:
     1. Hardware and environment fingerprint (CPU, GPUs, interconnect, mounts, driver/PyTorch stack),
     2. Subsystem ceilings (CPU STREAM/AVX, GPU MAMF and memory BW, Inter-GPU `N × N` P2P and Collectives, Filesystem **Cold `O_DIRECT` vs. Warm Page-Cache** speed and metadata `files/s`),
     3. `Qwen3-1.7B` training (`1-GPU` vs. `DP=N` weak-scaling, `Tok/s/GPU`, `Empirical-MFU`) and inference (`TTFT`, `TPOT`, `Empirical-BWU`),
     4. `L0 → L4` step-time breakdown and actionable anomalies,
     5. Paths to `runs/latest/summary.md` and offline interactive `runs/latest/report.html`.

## Quickstart

```bash
# 1. Inspect hardware, topology, mounts, and confounding OS/BIOS/NCCL settings
uv run bench probe --fs-mounts auto

# 2. Verify L0 through L4. Multi-GPU runs and cold-cache sampling can take several minutes.
uv run bench run --suite quick --yes

# 3. Standard node acceptance with custom mountpoints and dot-notation overrides
uv run bench run --suite standard --fs-mounts /,/tmp \
  -o workload.dtypes=[bf16,fp8_e4m3] \
  -o workload.stats.target_cv_pct=0.5

# 4. Compare two runs or overlay an optional reference card from configs/reference_catalog/
uv run bench compare runs/<run_a>/ runs/<run_b>/ --fail-on-env-drift
uv run bench compare runs/latest/ --ref nvidia_b300_sxm

# 5. Regenerate Markdown and offline interactive HTML reports from an existing run directory
uv run bench report runs/latest/
```

## Configuration

`bench run` and `bench probe` resolve settings in increasing order of priority.
Schema defaults come first, followed by the selected suite, a YAML or TOML
`--config` file, `BENCH_*` environment variables, explicit flags, and finally
`-o` overrides. The winning `suite` selects both stages and timing defaults.
Omitting the suite or selecting `auto` defaults to `standard`.

```bash
BENCH_SUITE=micro-only BENCH_WORKLOAD__STATS__TARGET_CV_PCT=0.75 \
  uv run bench run -o workload.seed=42 --yes
```

L0 discovery always runs. Select visible GPUs before starting the process.
Both `bench probe` and `bench run` use the dtypes shared by all visible GPUs
and the smallest free VRAM budget among them.

Use `execution.inject_comm_env` for environment variables passed to local
distributed workers and collective tools. In Python, use
`load_benchmark_config()` to resolve configuration sources.
`BenchmarkConfig` validates only the values passed to it.

### Filesystem scratch space

Each writable mount uses its own free space at the start of its L1 test.
The sequential and random file sizes are upper bounds. Together they use
at most 85% of the configured `max_free_disk_fraction` allowance, leaving
room for filesystem overhead. Each file is budgeted in filesystem allocation
units. Metadata files use the same budget in a separate phase. If the minimum
workload cannot fit or the mount runs out of space or quota, the run records
`STORAGE_INSUFFICIENT_SPACE` and continues with the next mount.

`scratch_bytes_tested` reports the combined sizes of the two data files.
Each mount gets a private scratch directory that is removed after its test.

## Output Artifact Bundle

| Artifact | Purpose |
| --- | --- |
| `summary.md` | Complete human- and Git-friendly Markdown report across `L0 → L4` |
| `report.html` | Single-file **100% offline interactive Plotly** dashboard (Empirical Roofline, 6-Bucket Waterfall, `N × N` P2P Heatmap, Cold-vs-Warm FS, `DP=N` Scaling, Decode Pareto) |
| `agent_digest.json` | Compact (`<4 KB`) executive KPI digest, anomaly list, and cleanup verification for AI agents and CI |
| `results.json` | Full typed `BenchmarkRunBundle` JSON payload (`p50`/`p95`/`p99` distributions) |
| `manifest.json` | Frozen resolved config (`config_sha256`) and full BIOS/OS/driver/PCIe/env fingerprint |
| `metrics.parquet` | Columnar operator, collective, and LLM timing records (`pyarrow`) |
| `telemetry.parquet` | Background clock, power, utilization, and temperature time-series (`pyarrow`) |
| `events.jsonl` | Structured stage execution timeline and cleanup audit log |

Enabled measurements run in order from L1 to L2 to L4. L3 runs once after
measurement. Its `L3_roofline` events record the phase as `prediction` when L4
is disabled or `closed_loop` when comparing predictions with L4 measurements.

Tables show unavailable rates as `n/a`. When a filesystem only supports
buffered reads, `metrics.parquet` keeps the cold-read row with null throughput.
Efficiency requires a measurement and a positive baseline. Reports treat
zero CPU STREAM Triad bandwidth as missing for compatibility with older runs
that recorded zero when the CPU benchmark was disabled.

L2 tables and Parquet report TFLOPS for GEMM, attention, loss and other
operators with arithmetic intensity of at least 16 FLOP/byte. Other rows
use GB/s. Both rates remain available in `results.json`.

The HTML cards and agent digest select training and decode rows by the
highest observed **node** throughput. Decode TPOT comes from that same row.
Prefill TTFT uses the longest fixed sequence, then the largest fixed batch
at that length. The HTML summary applies the same inference rules within
each precision. The workload tables include all measured points.

In `results.json`, read the percentiles in `l4.infer_rows[].timing` as TTFT
for prefill and TPOT for decode. For example, `timing.p50_ms` is the median
in milliseconds.

In `results.json`, `l2.ops[].shape` holds named positive dimensions. For example,
`{"M": 4096, "K": 2048, "N": 12288}` describes a GEMM. Reports derive their
labels from these values. L3 scales training GEMMs across token counts only
when the operation, precision, K and N match. Inference also requires an
exact match on the physical M. Overlap rows use the same dimensions in
`gemm_shape` when the caller supplies them.
