// Native C++17 CPU microbenchmark probes: hardware clock estimation, OpenMP STREAM
// (with non-temporal AVX-512 streaming stores when available), and Sattolo single-cycle
// pointer-chasing cache/DRAM latency ladder.
//
// Supports both C-ABI shared-library loading (<0.3s g++ build with zero PyTorch header overhead)
// and optional PyTorch pybind11 cpp_extension builds when TORCH_EXTENSION_NAME is defined.

#ifdef TORCH_EXTENSION_NAME
#include <torch/extension.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

struct ScopedCpuPin {
#if defined(__linux__)
    cpu_set_t prev_mask{};
    bool had_prev{false};

    explicit ScopedCpuPin(int cpu_id) {
        if (cpu_id < 0) {
            return;
        }
        CPU_ZERO(&prev_mask);
        if (sched_getaffinity(0, sizeof(prev_mask), &prev_mask) == 0) {
            had_prev = true;
        }
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu_id, &mask);
        sched_setaffinity(0, sizeof(mask), &mask);
    }

    ~ScopedCpuPin() {
        if (had_prev) {
            sched_setaffinity(0, sizeof(prev_mask), &prev_mask);
        }
    }
#else
    explicit ScopedCpuPin(int cpu_id) { (void)cpu_id; }
#endif
};

inline void pin_current_thread_to_cpu(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0) {
        return;
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu_id, &mask);
    sched_setaffinity(0, sizeof(mask), &mask);
#else
    (void)cpu_id;
#endif
}

// Execute a strict 1-cycle-per-add dependent integer chain to measure actual core frequency in GHz.
double run_dependent_add_chain_ghz(int64_t loop_iters, int pin_cpu) {
    ScopedCpuPin pin_guard(pin_cpu);
    volatile uint64_t sink = 0;
    uint64_t acc = 1;

    for (int64_t i = 0; i < loop_iters / 4; ++i) {
#if defined(__x86_64__) || defined(_M_X64)
        asm volatile(
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            : "+r"(acc));
#elif defined(__aarch64__)
        asm volatile(
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            : "+r"(acc));
#else
        acc += 1;
        asm volatile("" : "+r"(acc));
#endif
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < loop_iters; ++i) {
#if defined(__x86_64__) || defined(_M_X64)
        asm volatile(
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            "add $1, %0\n\t"
            : "+r"(acc));
#elif defined(__aarch64__)
        asm volatile(
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            : "+r"(acc));
#else
        acc += 1;
        asm volatile("" : "+r"(acc));
#endif
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink = acc;
    (void)sink;

    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
    const double total_cycles = static_cast<double>(loop_iters) * 8.0;
#else
    const double total_cycles = static_cast<double>(loop_iters);
#endif
    return (ns > 0.0) ? (total_cycles / ns) : 0.0;
}

double measure_cpu_freq_ghz(int num_threads, int64_t loop_iters) {
    if (num_threads <= 1) {
        return run_dependent_add_chain_ghz(loop_iters, 0);
    }
    std::vector<double> per_thread_ghz(static_cast<size_t>(num_threads), 0.0);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_threads));
    const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());

    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([t, loop_iters, hw_threads, &per_thread_ghz]() {
            const int target_cpu = static_cast<int>(static_cast<unsigned int>(t) % hw_threads);
            per_thread_ghz[static_cast<size_t>(t)] =
                run_dependent_add_chain_ghz(loop_iters, target_cpu);
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    double sum = 0.0;
    for (double v : per_thread_ghz) {
        sum += v;
    }
    return sum / static_cast<double>(num_threads);
}

std::vector<double> run_stream_benchmark(
    int64_t n_elems,
    int iters,
    int num_threads,
    const std::vector<int>& allowed_cpus) {
    if (n_elems < 1024) {
        n_elems = 1024;
    }
    n_elems = (n_elems / 64) * 64;
    const size_t bytes = static_cast<size_t>(n_elems) * sizeof(double);

    void* raw_a = nullptr;
    void* raw_b = nullptr;
    void* raw_c = nullptr;
    if (posix_memalign(&raw_a, 64, bytes) != 0 || posix_memalign(&raw_b, 64, bytes) != 0 ||
        posix_memalign(&raw_c, 64, bytes) != 0) {
        std::free(raw_a);
        std::free(raw_b);
        std::free(raw_c);
        return {0.0, 0.0, 0.0, 0.0};
    }

    auto* a = static_cast<double*>(raw_a);
    auto* b = static_cast<double*>(raw_b);
    auto* c = static_cast<double*>(raw_c);

#if defined(__linux__)
    cpu_set_t saved_full_mask{};
    const bool has_saved_mask =
        (sched_getaffinity(0, sizeof(saved_full_mask), &saved_full_mask) == 0);
#endif

#ifdef _OPENMP
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#endif

#pragma omp parallel
    {
#ifdef _OPENMP
        if (!allowed_cpus.empty()) {
            const int tid = omp_get_thread_num();
            const int cpu = allowed_cpus[static_cast<size_t>(tid) % allowed_cpus.size()];
            pin_current_thread_to_cpu(cpu);
        }
#endif
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n_elems; ++i) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 0.0;
        }
    }

    const double scalar = 3.0;
    double best_copy_s = 1e30;
    double best_scale_s = 1e30;
    double best_add_s = 1e30;
    double best_triad_s = 1e30;

    const int total_runs = std::max(2, iters + 1);
    for (int k = 0; k < total_runs; ++k) {
        auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n_elems; i += 8) {
#if defined(__AVX512F__)
            __m512d va = _mm512_load_pd(a + i);
            _mm512_stream_pd(c + i, va);
#else
            for (int64_t j = 0; j < 8; ++j) {
                c[i + j] = a[i + j];
            }
#endif
        }
#if defined(__AVX512F__)
        _mm_sfence();
#endif
        auto t1 = std::chrono::steady_clock::now();
        if (k > 0) {
            best_copy_s = std::min(best_copy_s, std::chrono::duration<double>(t1 - t0).count());
        }

        t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n_elems; i += 8) {
#if defined(__AVX512F__)
            __m512d vc = _mm512_load_pd(c + i);
            __m512d vs = _mm512_set1_pd(scalar);
            _mm512_stream_pd(b + i, _mm512_mul_pd(vs, vc));
#else
            for (int64_t j = 0; j < 8; ++j) {
                b[i + j] = scalar * c[i + j];
            }
#endif
        }
#if defined(__AVX512F__)
        _mm_sfence();
#endif
        t1 = std::chrono::steady_clock::now();
        if (k > 0) {
            best_scale_s = std::min(best_scale_s, std::chrono::duration<double>(t1 - t0).count());
        }

        t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n_elems; i += 8) {
#if defined(__AVX512F__)
            __m512d va = _mm512_load_pd(a + i);
            __m512d vb = _mm512_load_pd(b + i);
            _mm512_stream_pd(c + i, _mm512_add_pd(va, vb));
#else
            for (int64_t j = 0; j < 8; ++j) {
                c[i + j] = a[i + j] + b[i + j];
            }
#endif
        }
#if defined(__AVX512F__)
        _mm_sfence();
#endif
        t1 = std::chrono::steady_clock::now();
        if (k > 0) {
            best_add_s = std::min(best_add_s, std::chrono::duration<double>(t1 - t0).count());
        }

        t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n_elems; i += 8) {
#if defined(__AVX512F__)
            __m512d vb = _mm512_load_pd(b + i);
            __m512d vc = _mm512_load_pd(c + i);
            __m512d vs = _mm512_set1_pd(scalar);
            _mm512_stream_pd(a + i, _mm512_fmadd_pd(vs, vc, vb));
#else
            for (int64_t j = 0; j < 8; ++j) {
                a[i + j] = b[i + j] + scalar * c[i + j];
            }
#endif
        }
#if defined(__AVX512F__)
        _mm_sfence();
#endif
        t1 = std::chrono::steady_clock::now();
        if (k > 0) {
            best_triad_s = std::min(best_triad_s, std::chrono::duration<double>(t1 - t0).count());
        }
    }

    volatile double guard = a[0] + b[n_elems / 2] + c[n_elems - 1];
    (void)guard;

#if defined(__linux__) && defined(_OPENMP)
    if (!allowed_cpus.empty() && has_saved_mask) {
#pragma omp parallel
        {
            sched_setaffinity(0, sizeof(saved_full_mask), &saved_full_mask);
        }
    }
#endif

    std::free(raw_a);
    std::free(raw_b);
    std::free(raw_c);

    const double two_arr_gb = (2.0 * static_cast<double>(bytes)) * 1.0e-9;
    const double three_arr_gb = (3.0 * static_cast<double>(bytes)) * 1.0e-9;

    return {
        (best_copy_s > 0.0) ? (two_arr_gb / best_copy_s) : 0.0,
        (best_scale_s > 0.0) ? (two_arr_gb / best_scale_s) : 0.0,
        (best_add_s > 0.0) ? (three_arr_gb / best_add_s) : 0.0,
        (best_triad_s > 0.0) ? (three_arr_gb / best_triad_s) : 0.0,
    };
}

struct alignas(64) CacheLineNode {
    uint32_t next;
    uint32_t pad[15];
};

double measure_pointer_chase_ns(int64_t working_set_bytes, int64_t steps) {
    ScopedCpuPin pin_guard(0);
    const size_t n_nodes =
        std::max<size_t>(64, static_cast<size_t>(working_set_bytes) / sizeof(CacheLineNode));
    void* raw = nullptr;
    if (posix_memalign(&raw, 4096, n_nodes * sizeof(CacheLineNode)) != 0) {
        return 0.0;
    }
    auto* nodes = static_cast<CacheLineNode*>(raw);

    std::vector<uint32_t> perm(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) {
        perm[i] = static_cast<uint32_t>(i);
    }
    std::mt19937_64 rng(20260101ULL ^ static_cast<uint64_t>(n_nodes));
    for (size_t i = n_nodes - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> dist(0, i - 1);
        const size_t j = dist(rng);
        std::swap(perm[i], perm[j]);
    }
    for (size_t i = 0; i < n_nodes; ++i) {
        nodes[i].next = perm[i];
    }

    uint32_t idx = 0;
    const size_t warmup_steps = std::min<size_t>(n_nodes * 2, 1000000);
    for (size_t i = 0; i < warmup_steps; ++i) {
        idx = nodes[idx].next;
    }

    const int64_t unrolled_iters = std::max<int64_t>(1, steps / 16);
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < unrolled_iters; ++i) {
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
    }
    const auto t1 = std::chrono::steady_clock::now();

    volatile uint32_t sink = idx;
    (void)sink;
    std::free(raw);

    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns / static_cast<double>(unrolled_iters * 16);
}

}  // namespace

extern "C" {

double bench_measure_cpu_freq_ghz(int num_threads, int64_t loop_iters) {
    return measure_cpu_freq_ghz(num_threads, loop_iters);
}

void bench_run_stream_benchmark(
    int64_t n_elems,
    int iters,
    int num_threads,
    const int* allowed_cpus,
    int num_allowed_cpus,
    double* out_rates4) {
    std::vector<int> cpus;
    if (allowed_cpus != nullptr && num_allowed_cpus > 0) {
        cpus.assign(allowed_cpus, allowed_cpus + num_allowed_cpus);
    }
    std::vector<double> rates = run_stream_benchmark(n_elems, iters, num_threads, cpus);
    for (size_t i = 0; i < 4; ++i) {
        out_rates4[i] = (i < rates.size()) ? rates[i] : 0.0;
    }
}

double bench_measure_pointer_chase_ns(int64_t working_set_bytes, int64_t steps) {
    return measure_pointer_chase_ns(working_set_bytes, steps);
}

}  // extern "C"

#ifdef TORCH_EXTENSION_NAME
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Native C++17/OpenMP CPU microbenchmark extension for bench";
    m.def("measure_cpu_freq_ghz", &measure_cpu_freq_ghz, "Measure active core frequency in GHz");
    m.def("run_stream_benchmark", &run_stream_benchmark, "Run OpenMP STREAM Copy/Scale/Add/Triad");
    m.def(
        "measure_pointer_chase_ns",
        &measure_pointer_chase_ns,
        "Measure Sattolo pointer-chasing memory latency in nanoseconds");
}
#endif
