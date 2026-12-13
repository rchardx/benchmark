// Standalone NVRTC-compatible CUDA C++ / inline PTX Tier-3 microarchitecture probes:
// 1. Active SM census (%smid) & real-time load clock (%clock64 / %globaltimer)
// 2. 1-thread dependent pipeline latency (cycles) & multi-chain issue rate (ops/cycle/SM)
//    across FP32 FMA, INT32 MAD, and SFU transcendental (ex2.approx.ftz.f32)
// 3. Cache-line-strided Sattolo pointer-chasing latency ladder (L1 -> L2 -> HBM/GDDR)
//
// Zero external header includes and register-bound float operands so cuda.core.Program
// compiles directly to SASS cubin on nvcc-less hosts via bundled libnvrtc.so.

extern "C" __global__ void probe_active_sms_and_clock(
    int* sm_ids,
    float* clock_mhz,
    int spin_iters) {
    unsigned int smid = 0;
    unsigned long long t0 = 0;
    unsigned long long c0 = 0;
    unsigned long long c1 = 0;
    unsigned long long t1 = 0;

    const float mul_p = 1.00001f;
    const float mul_m = 0.99999f;
    const float add_c = 0.00001f;

    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));

    float acc = static_cast<float>(threadIdx.x) * 0.0001f + 1.0001f;
    for (int i = 0; i < spin_iters; ++i) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(acc) : "f"(mul_p), "f"(add_c));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(acc) : "f"(mul_m), "f"(add_c));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(acc) : "f"(mul_p), "f"(add_c));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(acc) : "f"(mul_m), "f"(add_c));
    }

    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));

    if (threadIdx.x == 0) {
        sm_ids[blockIdx.x] = static_cast<int>(smid);
        unsigned long long dt_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        unsigned long long dc = (c1 > c0) ? (c1 - c0) : 0ULL;
        float guard = (acc > 1.0e30f) ? 0.0001f : 0.0f;
        clock_mhz[blockIdx.x] =
            (static_cast<float>(dc) * 1000.0f / static_cast<float>(dt_ns)) + guard;
    }
}

extern "C" __global__ void probe_pipeline_latency(
    float* out_lat_cycles,
    int iters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    const float mul_p = 1.00001f;
    const float mul_m = 0.99999f;
    const float add_c = 0.00001f;
    const float neg_one = -1.0f;

    // 1. FP32 FMA dependent chain latency
    float f0 = 1.0001f;
    unsigned long long c0 = 0;
    unsigned long long c1 = 0;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "fma.rn.f32 %0, %0, %1, %3;\n\t"
            "fma.rn.f32 %0, %0, %2, %3;\n\t"
            "fma.rn.f32 %0, %0, %1, %3;\n\t"
            "fma.rn.f32 %0, %0, %2, %3;\n\t"
            "fma.rn.f32 %0, %0, %1, %3;\n\t"
            "fma.rn.f32 %0, %0, %2, %3;\n\t"
            "fma.rn.f32 %0, %0, %1, %3;\n\t"
            "fma.rn.f32 %0, %0, %2, %3;\n\t"
            : "+f"(f0)
            : "f"(mul_p), "f"(mul_m), "f"(add_c));
    }
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    float guard_f = (f0 > 1.0e30f) ? 1.0e-6f : 0.0f;
    out_lat_cycles[0] =
        static_cast<float>(c1 - c0) / static_cast<float>(iters * 8) + guard_f;

    // 2. INT32 MAD dependent chain latency
    int i0 = 3;
    int mul_k = 5;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            "mad.lo.s32 %0, %0, %1, 1;\n\t"
            : "+r"(i0)
            : "r"(mul_k));
    }
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    float guard_i = (i0 == 0x7fffffff) ? 1.0e-6f : 0.0f;
    out_lat_cycles[1] =
        static_cast<float>(c1 - c0) / static_cast<float>(iters * 8) + guard_i;

    // 3. SFU Transcendental (ex2.approx.ftz.f32) dependent chain latency
    float s0 = 0.25f;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "ex2.approx.ftz.f32 %0, %0;\n\t"
            "add.ftz.f32 %0, %0, %1;\n\t"
            "ex2.approx.ftz.f32 %0, %0;\n\t"
            "add.ftz.f32 %0, %0, %1;\n\t"
            "ex2.approx.ftz.f32 %0, %0;\n\t"
            "add.ftz.f32 %0, %0, %1;\n\t"
            "ex2.approx.ftz.f32 %0, %0;\n\t"
            "add.ftz.f32 %0, %0, %1;\n\t"
            : "+f"(s0)
            : "f"(neg_one));
    }
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    float total_pair_lat = static_cast<float>(c1 - c0) / static_cast<float>(iters * 4);
    float sfu_lat = total_pair_lat - out_lat_cycles[0];
    if (sfu_lat < 1.0f) {
        sfu_lat = total_pair_lat * 0.5f;
    }
    float guard_s = (s0 > 1.0e30f) ? 1.0e-6f : 0.0f;
    out_lat_cycles[2] = sfu_lat + guard_s;
}

extern "C" __global__ void probe_issue_throughput(
    float* out_ops_per_clk_per_sm,
    int iters) {
    if (blockIdx.x != 0) {
        return;
    }
    const float mul_p = 1.00001f;
    const float add_c = 0.00001f;
    const float base = static_cast<float>(threadIdx.x) * 1.0e-5f;
    float a0 = 1.0f + base;
    float a1 = 1.1f + base;
    float a2 = 1.2f + base;
    float a3 = 1.3f + base;
    float a4 = 1.4f + base;
    float a5 = 1.5f + base;
    float a6 = 1.6f + base;
    float a7 = 1.7f + base;

    __syncthreads();
    unsigned long long c0 = 0;
    unsigned long long c1 = 0;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "fma.rn.f32 %0, %0, %8, %9;\n\t"
            "fma.rn.f32 %1, %1, %8, %9;\n\t"
            "fma.rn.f32 %2, %2, %8, %9;\n\t"
            "fma.rn.f32 %3, %3, %8, %9;\n\t"
            "fma.rn.f32 %4, %4, %8, %9;\n\t"
            "fma.rn.f32 %5, %5, %8, %9;\n\t"
            "fma.rn.f32 %6, %6, %8, %9;\n\t"
            "fma.rn.f32 %7, %7, %8, %9;\n\t"
            : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3),
              "+f"(a4), "+f"(a5), "+f"(a6), "+f"(a7)
            : "f"(mul_p), "f"(add_c));
    }
    __syncthreads();
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));

    float s0 = 0.1f + base;
    float s1 = 0.2f + base;
    float s2 = 0.3f + base;
    float s3 = 0.4f + base;
    unsigned long long sc0 = 0;
    unsigned long long sc1 = 0;
    __syncthreads();
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(sc0));
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "ex2.approx.ftz.f32 %0, %0;\n\t"
            "ex2.approx.ftz.f32 %1, %1;\n\t"
            "ex2.approx.ftz.f32 %2, %2;\n\t"
            "ex2.approx.ftz.f32 %3, %3;\n\t"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3));
    }
    __syncthreads();
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(sc1));

    float sum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + s0 + s1 + s2 + s3;
    if (sum > 1.0e35f) {
        out_ops_per_clk_per_sm[2] = sum;
    }
    if (threadIdx.x == 0) {
        float total_fma_insts =
            static_cast<float>(blockDim.x) * static_cast<float>(iters) * 8.0f;
        float fma_clks = static_cast<float>((c1 > c0) ? (c1 - c0) : 1ULL);
        out_ops_per_clk_per_sm[0] = total_fma_insts / fma_clks;

        float total_sfu_insts =
            static_cast<float>(blockDim.x) * static_cast<float>(iters) * 4.0f;
        float sfu_clks = static_cast<float>((sc1 > sc0) ? (sc1 - sc0) : 1ULL);
        out_ops_per_clk_per_sm[1] = total_sfu_insts / sfu_clks;
    }
}

extern "C" __global__ void probe_pointer_chase_latency(
    const unsigned int* chase_buf,
    float* out_ns_and_cycles,
    unsigned int n_elems,
    int steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    unsigned int idx = 0;
    unsigned int warm_iters = (n_elems < 262144u) ? (n_elems * 2u) : 262144u;
    for (unsigned int i = 0; i < warm_iters; ++i) {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
    }

    int unrolled = (steps > 16) ? (steps / 16) : 1;
    unsigned long long t0 = 0;
    unsigned long long t1 = 0;
    unsigned long long c0 = 0;
    unsigned long long c1 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    for (int i = 0; i < unrolled; ++i) {
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(chase_buf + idx));
    }
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));

    float total_loads = static_cast<float>(unrolled * 16);
    float guard = (idx == 0xffffffffu) ? 1.0e-5f : 0.0f;
    out_ns_and_cycles[0] = static_cast<float>(t1 - t0) / total_loads + guard;
    out_ns_and_cycles[1] = static_cast<float>(c1 - c0) / total_loads + guard;
}
