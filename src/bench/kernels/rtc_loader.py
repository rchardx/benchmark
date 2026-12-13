"""Tier-3 runtime kernel compilers & loaders: NVRTC (`cuda.core`), HIPRTC, and C++ OpenMP extension."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

_PROBE_ERRS = (ImportError, AttributeError, RuntimeError, ValueError, TypeError, OSError)
_CPU_EXT_CACHE: Any = False
_CUDA_NVRTC_LOADED: bool = False
_GPU_MODULE_CACHE: dict[tuple[int, str], tuple[str, Any, Any]] = {}


@dataclass
class Tier3GpuProbeResult:
    tier3_status: str = "fallback_skipped"
    active_sm_cu_verified: int | None = None
    load_clock_mhz: float | None = None
    pipeline_latency_cycles: dict[str, float] = field(default_factory=dict)
    ipc_or_issue_rate: dict[str, float] = field(default_factory=dict)
    cache_latency_ladder_ns: dict[str, float] = field(default_factory=dict)


def _find_csrc_dir() -> Path | None:
    """Locate bundled `bench/_csrc/` (installed wheel) or repository `csrc/` directory."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "_csrc",
        here.parents[3] / "csrc",
        Path.cwd() / "csrc",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


class _CtypesCpuProbeAdapter:
    """Thin ctypes wrapper matching the pybind11 `cpu_probe` module API."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._lib.bench_measure_cpu_freq_ghz.argtypes = [ctypes.c_int, ctypes.c_int64]
        self._lib.bench_measure_cpu_freq_ghz.restype = ctypes.c_double
        self._lib.bench_run_stream_benchmark.argtypes = [
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.bench_run_stream_benchmark.restype = None
        self._lib.bench_measure_pointer_chase_ns.argtypes = [ctypes.c_int64, ctypes.c_int64]
        self._lib.bench_measure_pointer_chase_ns.restype = ctypes.c_double

    def measure_cpu_freq_ghz(self, num_threads: int, loop_iters: int) -> float:
        return float(self._lib.bench_measure_cpu_freq_ghz(int(num_threads), int(loop_iters)))

    def run_stream_benchmark(
        self,
        n_elems: int,
        iters: int,
        num_threads: int,
        allowed_cpus: list[int],
    ) -> list[float]:
        out = (ctypes.c_double * 4)()
        if allowed_cpus:
            cpu_arr = (ctypes.c_int * len(allowed_cpus))(*[int(c) for c in allowed_cpus])
            self._lib.bench_run_stream_benchmark(
                int(n_elems), int(iters), int(num_threads), cpu_arr, len(allowed_cpus), out
            )
        else:
            self._lib.bench_run_stream_benchmark(
                int(n_elems), int(iters), int(num_threads), None, 0, out
            )
        return [float(out[i]) for i in range(4)]

    def measure_pointer_chase_ns(self, working_set_bytes: int, steps: int) -> float:
        return float(self._lib.bench_measure_pointer_chase_ns(int(working_set_bytes), int(steps)))


def load_cpu_probe_extension() -> Any | None:
    """Compile and cache `csrc/cpu_probe.cpp` in `~/.cache/bench/` (<0.3s C++ shared lib or cpp_extension)."""
    global _CPU_EXT_CACHE
    if _CPU_EXT_CACHE is not False:
        return _CPU_EXT_CACHE

    csrc = _find_csrc_dir()
    src_path = (csrc / "cpu_probe.cpp") if csrc is not None else None
    if src_path is None or not src_path.is_file():
        _CPU_EXT_CACHE = None
        return None

    try:
        import shutil
        import subprocess

        cxx = shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            _CPU_EXT_CACHE = None
            return None

        src_bytes = src_path.read_bytes()
        digest = hashlib.sha256(src_bytes).hexdigest()[:12]
        build_dir = Path.home() / ".cache" / "bench"
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / f"libbench_cpu_probe_{digest}.so"

        if not so_path.is_file():
            tmp_so = build_dir / f"libbench_cpu_probe_{digest}.{os.getpid()}.so"
            flag_sets = [
                ["-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp", "-march=native"],
                ["-O3", "-std=c++17", "-shared", "-fPIC"],
            ]
            built = False
            for flags in flag_sets:
                proc = subprocess.run(
                    [cxx, *flags, str(src_path), "-o", str(tmp_so)],
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
                if proc.returncode == 0 and tmp_so.is_file():
                    tmp_so.replace(so_path)
                    built = True
                    break
            if not built:
                _CPU_EXT_CACHE = None
                return None

        lib = ctypes.CDLL(str(so_path))
        adapter = _CtypesCpuProbeAdapter(lib)
        _CPU_EXT_CACHE = adapter
        return adapter
    except _PROBE_ERRS:
        _CPU_EXT_CACHE = None

    return None


def _preload_bundled_nvrtc() -> None:
    """Preload PyTorch wheel's bundled `libnvrtc*.so*` so `cuda.core` works without `/usr/local/cuda`."""
    global _CUDA_NVRTC_LOADED
    if _CUDA_NVRTC_LOADED:
        return
    try:
        import nvidia.cuda_nvrtc as nvrtc_pkg

        lib_dir = os.path.join(os.path.dirname(nvrtc_pkg.__file__), "lib")
        # Load builtins first so libnvrtc resolves symbols cleanly on bare WSL2 / container hosts.
        libs = sorted(glob.glob(os.path.join(lib_dir, "libnvrtc-builtins*.so*"))) + sorted(
            glob.glob(os.path.join(lib_dir, "libnvrtc.so*"))
        )
        for lib_path in libs:
            try:
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
    except ImportError:
        pass
    _CUDA_NVRTC_LOADED = True


def build_gpu_sattolo_buffer(
    working_set_bytes: int,
    *,
    device: torch.device,
    stride_uint32: int = 32,
    seed: int = 20260101,
) -> tuple[torch.Tensor, int]:
    """Construct a vectorized single-cycle Hamiltonian pointer-chase buffer (`128 B` cache-line stride)."""
    line_bytes = stride_uint32 * 4
    n_lines = max(32, working_set_bytes // line_bytes)
    n_uint32 = n_lines * stride_uint32

    rng = np.random.default_rng(seed ^ n_lines)
    order = rng.permutation(n_lines).astype(np.uint32)
    next_line = np.empty(n_lines, dtype=np.uint32)
    next_line[order[:-1]] = order[1:]
    next_line[order[-1]] = order[0]

    host_buf = np.zeros(n_uint32, dtype=np.uint32)
    host_buf[np.arange(n_lines, dtype=np.uint32) * np.uint32(stride_uint32)] = (
        next_line * np.uint32(stride_uint32)
    )
    # Reinterpret as int64/int32 View if needed; PyTorch uint32 tensor holds exact bit pattern for CUDA unsigned int*.
    gpu_buf = torch.from_numpy(host_buf).to(device=device, non_blocking=False)
    return gpu_buf, n_lines


def _compile_cuda_nvrtc(device_index: int) -> tuple[str, Any, Any] | None:
    """Compile `csrc/cuda_microkernels.cu` in-memory via `cuda.core` NVRTC."""
    major, minor = torch.cuda.get_device_capability(device_index)
    arch_tag = f"{major}{minor}"
    cache_key = (device_index, f"cuda_{arch_tag}")
    if cache_key in _GPU_MODULE_CACHE:
        return _GPU_MODULE_CACHE[cache_key]

    csrc = _find_csrc_dir()
    cu_path = (csrc / "cuda_microkernels.cu") if csrc is not None else None
    if cu_path is None or not cu_path.is_file():
        return None

    _preload_bundled_nvrtc()
    try:
        from cuda.core import CUDAError, Device, NVRTCError, Program, ProgramOptions

        dev = Device(device_index)
        dev.set_current()
        src = cu_path.read_text(encoding="utf-8")
        kernel_names = (
            "probe_active_sms_and_clock",
            "probe_pipeline_latency",
            "probe_issue_throughput",
            "probe_pointer_chase_latency",
        )

        # Attempt direct SASS cubin compilation first, then PTX fallback for newer minor arches.
        mod = None
        compile_errs = (*_PROBE_ERRS, CUDAError, NVRTCError)
        for target_type, arch_opt in (
            ("cubin", f"sm_{arch_tag}"),
            ("ptx", f"compute_{arch_tag}"),
            ("ptx", f"compute_{major}0"),
        ):
            try:
                opts = ProgramOptions(std="c++17", arch=arch_opt)
                prog = Program(src, code_type="c++", options=opts)
                cand = prog.compile(target_type, name_expressions=kernel_names)
                _ = cand.get_kernel("probe_active_sms_and_clock")
                mod = cand
                break
            except compile_errs:
                mod = None

        if mod is None:
            return None

        entry = ("nvrtc_ok", dev, mod)
        _GPU_MODULE_CACHE[cache_key] = entry
        return entry
    except _PROBE_ERRS:
        return None


def _run_cuda_nvrtc_probes(device_index: int) -> Tier3GpuProbeResult | None:
    compiled = _compile_cuda_nvrtc(device_index)
    if compiled is None:
        return None

    status, dev, mod = compiled
    from cuda.core import LaunchConfig, launch

    torch_dev = torch.device(f"cuda:{device_index}")
    with torch.cuda.device(torch_dev):
        dev.set_current()
        stream = dev.create_stream()
        props = torch.cuda.get_device_properties(torch_dev)

        # 1. Active SM census + load clock under sustained FMA spin
        k_sm = mod.get_kernel("probe_active_sms_and_clock")
        n_blocks = max(64, props.multi_processor_count * 8)
        sm_ids = torch.full((n_blocks,), -1, dtype=torch.int32, device=torch_dev)
        clk_mhz = torch.zeros((n_blocks,), dtype=torch.float32, device=torch_dev)
        # Warmup launch to ramp GPU boost clock
        launch(
            stream,
            LaunchConfig(grid=n_blocks, block=256),
            k_sm,
            sm_ids.data_ptr(),
            clk_mhz.data_ptr(),
            4096,
        )
        launch(
            stream,
            LaunchConfig(grid=n_blocks, block=256),
            k_sm,
            sm_ids.data_ptr(),
            clk_mhz.data_ptr(),
            20000,
        )
        stream.sync()

        valid_sms = sm_ids[sm_ids >= 0]
        active_sms = int(torch.unique(valid_sms).numel()) if valid_sms.numel() > 0 else None
        valid_clks = clk_mhz[clk_mhz > 100.0]
        median_clk = float(valid_clks.median().item()) if valid_clks.numel() > 0 else None

        # 2. 1-thread dependent pipeline latency (FP32 FMA, INT32 MAD, SFU ex2)
        k_lat = mod.get_kernel("probe_pipeline_latency")
        lat_out = torch.zeros(4, dtype=torch.float32, device=torch_dev)
        launch(stream, LaunchConfig(grid=1, block=32), k_lat, lat_out.data_ptr(), 4096)
        stream.sync()
        lat_vals = lat_out.cpu().tolist()
        pipeline_lat = {
            "fp32_fma": round(float(lat_vals[0]), 2),
            "int32_mad": round(float(lat_vals[1]), 2),
            "sfu_ex2": round(float(lat_vals[2]), 2),
        }

        # 3. Full-SM multi-warp issue rate (thread-instructions / clock / SM)
        k_ipc = mod.get_kernel("probe_issue_throughput")
        ipc_out = torch.zeros(4, dtype=torch.float32, device=torch_dev)
        launch(stream, LaunchConfig(grid=1, block=512), k_ipc, ipc_out.data_ptr(), 4096)
        stream.sync()
        ipc_vals = ipc_out.cpu().tolist()
        ipc_rates = {
            "fp32_fma_inst_per_clk_sm": round(float(ipc_vals[0]), 2),
            "sfu_ex2_inst_per_clk_sm": round(float(ipc_vals[1]), 2),
        }

        # 4. Sattolo pointer-chasing latency ladder across L1 -> L2 -> HBM/GDDR
        k_chase = mod.get_kernel("probe_pointer_chase_latency")
        free_b, _ = torch.cuda.mem_get_info(torch_dev)
        max_chase_bytes = max(32 * 1024 * 1024, min(256 * 1024 * 1024, int(free_b * 0.12)))
        ladder_specs = [
            ("16KB_L1", 16 * 1024, 65536),
            ("256KB_L1_L2", 256 * 1024, 65536),
            ("4MB_L2", 4 * 1024 * 1024, 65536),
            ("32MB_L2_LLC", 32 * 1024 * 1024, 32768),
            ("128MB_HBM", 128 * 1024 * 1024, 16384),
            ("256MB_HBM", 256 * 1024 * 1024, 16384),
        ]
        chase_out = torch.zeros(2, dtype=torch.float32, device=torch_dev)
        ladder_ns: dict[str, float] = {}
        for label, size_b, steps in ladder_specs:
            if size_b > max_chase_bytes:
                continue
            chase_buf, n_lines = build_gpu_sattolo_buffer(size_b, device=torch_dev)
            launch(
                stream,
                LaunchConfig(grid=1, block=32),
                k_chase,
                chase_buf.data_ptr(),
                chase_out.data_ptr(),
                int(n_lines),
                int(steps),
            )
            stream.sync()
            ns_val = float(chase_out[0].item())
            ladder_ns[label] = round(ns_val, 2)
            del chase_buf

        return Tier3GpuProbeResult(
            tier3_status=status,
            active_sm_cu_verified=active_sms,
            load_clock_mhz=round(median_clk, 1) if median_clk is not None else None,
            pipeline_latency_cycles=pipeline_lat,
            ipc_or_issue_rate=ipc_rates,
            cache_latency_ladder_ns=ladder_ns,
        )


def _run_rocm_hiprtc_probes(device_index: int) -> Tier3GpuProbeResult | None:
    """Compile and run `csrc/hip_microkernels.hip` via `libhiprtc.so` + `libamdhip64.so` on ROCm."""
    csrc = _find_csrc_dir()
    hip_path = (csrc / "hip_microkernels.hip") if csrc is not None else None
    if hip_path is None or not hip_path.is_file():
        return None

    try:
        hiprtc = ctypes.CDLL("libhiprtc.so", mode=ctypes.RTLD_GLOBAL)
        amdhip = ctypes.CDLL("libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return None

    try:
        torch_dev = torch.device(f"cuda:{device_index}")
        props = torch.cuda.get_device_properties(torch_dev)
        gcn_arch = getattr(props, "gcnArchName", "gfx942").split(":")[0]
        src_bytes = hip_path.read_bytes()

        prog = ctypes.c_void_p()
        rc = hiprtc.hiprtcCreateProgram(
            ctypes.byref(prog),
            src_bytes,
            b"hip_microkernels.hip",
            0,
            None,
            None,
        )
        if rc != 0:
            return None

        arch_flag = f"--offload-arch={gcn_arch}".encode()
        opts = (ctypes.c_char_p * 2)(arch_flag, b"-O3")
        rc = hiprtc.hiprtcCompileProgram(prog, 2, opts)
        if rc != 0:
            hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
            return None

        code_size = ctypes.c_size_t()
        hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_size))
        code_buf = (ctypes.c_char * code_size.value)()
        hiprtc.hiprtcGetCode(prog, code_buf)
        hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))

        with torch.cuda.device(torch_dev):
            hip_mod = ctypes.c_void_p()
            if amdhip.hipModuleLoadData(ctypes.byref(hip_mod), code_buf) != 0:
                return None

            def _launch_hip(
                fn_name: bytes,
                grid_x: int,
                block_x: int,
                arg_structs: list[Any],
            ) -> None:
                func = ctypes.c_void_p()
                if amdhip.hipModuleGetFunction(ctypes.byref(func), hip_mod, fn_name) != 0:
                    raise RuntimeError(f"hipModuleGetFunction failed for {fn_name!r}")
                ptr_arr = (ctypes.c_void_p * len(arg_structs))(
                    *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in arg_structs]
                )
                err = amdhip.hipModuleLaunchKernel(
                    func,
                    grid_x,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    ctypes.c_void_p(torch.cuda.current_stream(torch_dev).cuda_stream),
                    ptr_arr,
                    None,
                )
                if err != 0:
                    raise RuntimeError(f"hipModuleLaunchKernel error {err}")
                torch.cuda.synchronize(torch_dev)

            import time

            n_blocks = max(64, props.multi_processor_count * 8)
            cu_ids = torch.full((n_blocks,), -1, dtype=torch.int32, device=torch_dev)
            clk_cyc = torch.zeros((n_blocks,), dtype=torch.float32, device=torch_dev)
            t0 = time.perf_counter()
            _launch_hip(
                b"probe_active_sms_and_clock",
                n_blocks,
                256,
                [
                    ctypes.c_uint64(cu_ids.data_ptr()),
                    ctypes.c_uint64(clk_cyc.data_ptr()),
                    ctypes.c_int32(32768),
                ],
            )
            dt_s = max(1e-6, time.perf_counter() - t0)
            valid_cus = cu_ids[cu_ids >= 0]
            active_cus = int(torch.unique(valid_cus).numel()) if valid_cus.numel() > 0 else None
            est_mhz = float(clk_cyc.median().item()) / (dt_s * 1.0e6)

            lat_out = torch.zeros(4, dtype=torch.float32, device=torch_dev)
            _launch_hip(
                b"probe_pipeline_latency",
                1,
                64,
                [ctypes.c_uint64(lat_out.data_ptr()), ctypes.c_int32(4096)],
            )
            lvals = lat_out.cpu().tolist()

            ipc_out = torch.zeros(4, dtype=torch.float32, device=torch_dev)
            _launch_hip(
                b"probe_issue_throughput",
                1,
                512,
                [ctypes.c_uint64(ipc_out.data_ptr()), ctypes.c_int32(4096)],
            )
            ivals = ipc_out.cpu().tolist()

            free_b, _ = torch.cuda.mem_get_info(torch_dev)
            max_chase = max(32 * 1024 * 1024, min(512 * 1024 * 1024, int(free_b * 0.12)))
            chase_out = torch.zeros(2, dtype=torch.float32, device=torch_dev)
            clk_ghz = max(1.0, (est_mhz if 500.0 <= est_mhz <= 3500.0 else 2100.0) / 1000.0)
            ladder_ns: dict[str, float] = {}
            for label, size_b, steps in [
                ("16KB_L1", 16 * 1024, 65536),
                ("2MB_XCD_L2", 2 * 1024 * 1024, 65536),
                ("64MB_MALL", 64 * 1024 * 1024, 32768),
                ("192MB_MALL", 192 * 1024 * 1024, 16384),
                ("512MB_HBM3e", 512 * 1024 * 1024, 16384),
            ]:
                if size_b > max_chase:
                    continue
                chase_buf, n_lines = build_gpu_sattolo_buffer(size_b, device=torch_dev)
                _launch_hip(
                    b"probe_pointer_chase_latency",
                    1,
                    64,
                    [
                        ctypes.c_uint64(chase_buf.data_ptr()),
                        ctypes.c_uint64(chase_out.data_ptr()),
                        ctypes.c_uint32(n_lines),
                        ctypes.c_int32(steps),
                    ],
                )
                cyc = float(chase_out[1].item())
                ladder_ns[label] = round(cyc / clk_ghz, 2)
                del chase_buf

            amdhip.hipModuleUnload(hip_mod)
            return Tier3GpuProbeResult(
                tier3_status="hiprtc_ok",
                active_sm_cu_verified=active_cus,
                load_clock_mhz=round(est_mhz, 1) if 300.0 <= est_mhz <= 4000.0 else None,
                pipeline_latency_cycles={
                    "fp32_fma": round(float(lvals[0]), 2),
                    "int32_mad": round(float(lvals[1]), 2),
                    "sfu_exp2": round(float(lvals[2]), 2),
                },
                ipc_or_issue_rate={
                    "fp32_fma_inst_per_clk_cu": round(float(ivals[0]), 2),
                    "sfu_exp2_inst_per_clk_cu": round(float(ivals[1]), 2),
                },
                cache_latency_ladder_ns=ladder_ns,
            )
    except _PROBE_ERRS:
        return None


def run_tier3_gpu_probes(device_index: int = 0) -> Tier3GpuProbeResult:
    """Execute Tier-3 NVRTC (CUDA) or HIPRTC (ROCm) microprobes with graceful fallback."""
    if not torch.cuda.is_available():
        return Tier3GpuProbeResult(tier3_status="fallback_skipped")

    if torch.version.hip is not None:
        rocm_res = _run_rocm_hiprtc_probes(device_index)
        if rocm_res is not None:
            return rocm_res
        return Tier3GpuProbeResult(tier3_status="fallback_skipped")

    cuda_res = _run_cuda_nvrtc_probes(device_index)
    if cuda_res is not None:
        return cuda_res
    return Tier3GpuProbeResult(tier3_status="fallback_skipped")
