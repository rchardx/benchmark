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
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <utility>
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
        if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) {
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

// Estimate GHz from a serial register-add chain, assuming one cycle per add.
// Repeated immediate increments can be folded, so their rate need not track
// the core clock. Keep the addend in a distinct register for the entire chain.
double run_dependent_add_chain_ghz(int64_t loop_iters, int pin_cpu) {
#if defined(__x86_64__) || defined(__aarch64__)
    ScopedCpuPin pin_guard(pin_cpu);
    constexpr int adds_per_iteration = 8;
    const uint64_t addend = 1;
    uint64_t acc = 0;
    auto run_chain = [&](int64_t iterations) {
        for (int64_t i = 0; i < iterations; ++i) {
            asm volatile(
                ".rept %c2\n\t"
#if defined(__x86_64__)
                "addq %1, %0\n\t"
#else
                "add %0, %0, %1\n\t"
#endif
                ".endr\n\t"
                : "+&r"(acc)
                : "r"(addend), "i"(adds_per_iteration)
                : "cc");
        }
    };

    run_chain(loop_iters / 4);
    const auto t0 = std::chrono::steady_clock::now();
    run_chain(loop_iters);
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns > 0.0 ? static_cast<double>(loop_iters) * adds_per_iteration / ns : 0.0;
#else
    return 0.0;  // No calibrated instruction chain for this architecture.
#endif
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

std::pair<std::array<double, 4>, int> run_stream_benchmark(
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
        return {};
    }

    auto* a = static_cast<double*>(raw_a);
    auto* b = static_cast<double*>(raw_b);
    auto* c = static_cast<double*>(raw_c);

    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    const int runs = std::max(1, iters);
    std::vector<double> times[4];
    const double scalar = 3.0;
    int team_size = 1;
    // Keep first touch and all four operations on the same pinned team.
#pragma omp parallel num_threads(num_threads)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        if (tid == 0) {
            team_size = omp_get_num_threads();
        }
        ScopedCpuPin pin(allowed_cpus.empty() ? -1 : allowed_cpus[tid % allowed_cpus.size()]);
#endif
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n_elems; i += 8) {
            for (int j = 0; j < 8; ++j) {
                a[i + j] = 1.0;
                b[i + j] = 2.0;
                c[i + j] = 0.0;
            }
        }

        auto measure = [&](int pass, int op, auto kernel) {
#pragma omp single
            { start = Clock::now(); }
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < n_elems; i += 8) {
                kernel(i);
            }
#if defined(__AVX512F__)
            _mm_sfence();
#endif
#pragma omp barrier
#pragma omp single
            {
                if (pass > 0) {
                    times[op].push_back(std::chrono::duration<double>(Clock::now() - start).count());
                }
            }
        };
        for (int k = 0; k <= runs; ++k) {
            measure(k, 0, [&](int64_t i) {
#if defined(__AVX512F__)
                __m512d va = _mm512_load_pd(a + i);
                _mm512_stream_pd(c + i, va);
#else
                for (int64_t j = 0; j < 8; ++j) {
                    c[i + j] = a[i + j];
                }
#endif
            });
            measure(k, 1, [&](int64_t i) {
#if defined(__AVX512F__)
                __m512d vc = _mm512_load_pd(c + i);
                __m512d vs = _mm512_set1_pd(scalar);
                _mm512_stream_pd(b + i, _mm512_mul_pd(vs, vc));
#else
                for (int64_t j = 0; j < 8; ++j) {
                    b[i + j] = scalar * c[i + j];
                }
#endif
            });
            measure(k, 2, [&](int64_t i) {
#if defined(__AVX512F__)
                __m512d va = _mm512_load_pd(a + i);
                __m512d vb = _mm512_load_pd(b + i);
                _mm512_stream_pd(c + i, _mm512_add_pd(va, vb));
#else
                for (int64_t j = 0; j < 8; ++j) {
                    c[i + j] = a[i + j] + b[i + j];
                }
#endif
            });
            measure(k, 3, [&](int64_t i) {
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
            });
        }
    }
    volatile double guard = a[0] + b[n_elems / 2] + c[n_elems - 1];
    (void)guard;

    std::free(raw_a);
    std::free(raw_b);
    std::free(raw_c);

    std::array<double, 4> rates;
    for (int op = 0; op < 4; ++op) {
        auto& samples = times[op];
        std::sort(samples.begin(), samples.end());
        const double median = (samples[(runs - 1) / 2] + samples[runs / 2]) / 2.0;
        const double gb = (op < 2 ? 2.0 : 3.0) * static_cast<double>(bytes) * 1e-9;
        rates[op] = median > 0.0 ? gb / median : 0.0;
    }
    return {rates, team_size};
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

int bench_run_stream_benchmark(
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
    const auto [rates, team_size] = run_stream_benchmark(n_elems, iters, num_threads, cpus);
    std::copy(rates.begin(), rates.end(), out_rates4);
    return team_size;
}

double bench_measure_pointer_chase_ns(int64_t working_set_bytes, int64_t steps) {
    return measure_pointer_chase_ns(working_set_bytes, steps);
}

}  // extern "C"

#ifdef TORCH_EXTENSION_NAME
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Native C++17/OpenMP CPU microbenchmark extension for bench";
    m.def("measure_cpu_freq_ghz", &measure_cpu_freq_ghz, "Estimate core frequency from dependent register adds");
    m.def("run_stream_benchmark", &run_stream_benchmark, "Run OpenMP STREAM Copy/Scale/Add/Triad");
    m.def(
        "measure_pointer_chase_ns",
        &measure_pointer_chase_ns,
        "Measure Sattolo pointer-chasing memory latency in nanoseconds");
}
#endif
