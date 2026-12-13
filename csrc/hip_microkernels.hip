// Standalone HIPRTC-compatible HIP C++ / inline AMDGCN Tier-3 microarchitecture probes
// for AMD CDNA 3 / CDNA 4 (MI300X gfx942, MI355X gfx950):
// 1. Active XCD + CU census (HW_REG_XCC_ID & HW_REG_HW_ID) & load clock probe
// 2. 1-thread dependent pipeline latency (cycles) & multi-wave issue throughput
// 3. Sattolo pointer-chasing latency ladder (L1 -> XCD L2 -> 256 MiB Infinity Cache MALL -> HBM3e)

extern "C" __global__ void probe_active_sms_and_clock(
    int* cu_ids,
    float* clock_mhz,
    int spin_iters) {
    unsigned int hw_id = 0;
    unsigned int xcc_id = 0;
#if defined(__AMDGCN__)
    // HW_REG_HW_ID = 4; HW_REG_XCC_ID = 20 on gfx942 / gfx950
    hw_id = __builtin_amdgcn_s_getreg((31 << 11) | (0 << 6) | 4);
#if defined(__gfx942__) || defined(__gfx950__)
    xcc_id = __builtin_amdgcn_s_getreg((31 << 11) | (0 << 6) | 20);
#endif
#endif
    // Compose unique physical CU identifier across XCDs, Shader Engines, and CU slots.
    unsigned int cu_slot = (hw_id >> 8) & 0xfu;
    unsigned int se_slot = (hw_id >> 13) & 0x7u;
    unsigned int unique_cu = (xcc_id << 7) | (se_slot << 4) | cu_slot;

    unsigned long long c0 = clock64();
    float acc = static_cast<float>(threadIdx.x) * 0.0001f + 1.0001f;
    for (int i = 0; i < spin_iters; ++i) {
        acc = __fmaf_rn(acc, 1.00001f, 0.00001f);
        acc = __fmaf_rn(acc, 0.99999f, 0.00001f);
        acc = __fmaf_rn(acc, 1.00001f, 0.00001f);
        acc = __fmaf_rn(acc, 0.99999f, 0.00001f);
    }
    unsigned long long c1 = clock64();

    if (threadIdx.x == 0) {
        cu_ids[blockIdx.x] = static_cast<int>(unique_cu);
        float guard = (acc > 1.0e30f) ? 0.0001f : 0.0f;
        // Host driver normalizes cycle delta against elapsed wall-clock if RTC scale varies.
        clock_mhz[blockIdx.x] = static_cast<float>(c1 - c0) + guard;
    }
}

extern "C" __global__ void probe_pipeline_latency(
    float* out_lat_cycles,
    int iters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    // 1. FP32 FMA dependent chain
    float f0 = 1.0001f;
    unsigned long long c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        f0 = __fmaf_rn(f0, 1.00001f, 0.00001f);
        f0 = __fmaf_rn(f0, 0.99999f, 0.00001f);
        f0 = __fmaf_rn(f0, 1.00001f, 0.00001f);
        f0 = __fmaf_rn(f0, 0.99999f, 0.00001f);
        f0 = __fmaf_rn(f0, 1.00001f, 0.00001f);
        f0 = __fmaf_rn(f0, 0.99999f, 0.00001f);
        f0 = __fmaf_rn(f0, 1.00001f, 0.00001f);
        f0 = __fmaf_rn(f0, 0.99999f, 0.00001f);
    }
    unsigned long long c1 = clock64();
    out_lat_cycles[0] =
        static_cast<float>(c1 - c0) / static_cast<float>(iters * 8) + ((f0 > 1e30f) ? 1e-6f : 0.0f);

    // 2. INT32 MAD dependent chain
    volatile int mul_k = 5;
    int i0 = 3;
    int k = mul_k;
    c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
        i0 = i0 * k + 1;
    }
    c1 = clock64();
    out_lat_cycles[1] =
        static_cast<float>(c1 - c0) / static_cast<float>(iters * 8) + ((i0 == 0x7fffffff) ? 1e-6f : 0.0f);

    // 3. SFU exp2f dependent chain
    float s0 = 0.25f;
    c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        s0 = exp2f(s0) - 1.0f;
        s0 = exp2f(s0) - 1.0f;
        s0 = exp2f(s0) - 1.0f;
        s0 = exp2f(s0) - 1.0f;
    }
    c1 = clock64();
    float pair_lat = static_cast<float>(c1 - c0) / static_cast<float>(iters * 4);
    float sfu_lat = pair_lat - out_lat_cycles[0];
    out_lat_cycles[2] = ((sfu_lat > 1.0f) ? sfu_lat : (pair_lat * 0.5f)) + ((s0 > 1e30f) ? 1e-6f : 0.0f);
}

extern "C" __global__ void probe_issue_throughput(
    float* out_ops_per_clk_per_cu,
    int iters) {
    if (blockIdx.x != 0) {
        return;
    }
    const float base = static_cast<float>(threadIdx.x) * 1.0e-5f;
    float a0 = 1.0f + base, a1 = 1.1f + base, a2 = 1.2f + base, a3 = 1.3f + base;
    float a4 = 1.4f + base, a5 = 1.5f + base, a6 = 1.6f + base, a7 = 1.7f + base;

    __syncthreads();
    unsigned long long c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        a0 = __fmaf_rn(a0, 1.00001f, 0.00001f);
        a1 = __fmaf_rn(a1, 1.00001f, 0.00001f);
        a2 = __fmaf_rn(a2, 1.00001f, 0.00001f);
        a3 = __fmaf_rn(a3, 1.00001f, 0.00001f);
        a4 = __fmaf_rn(a4, 1.00001f, 0.00001f);
        a5 = __fmaf_rn(a5, 1.00001f, 0.00001f);
        a6 = __fmaf_rn(a6, 1.00001f, 0.00001f);
        a7 = __fmaf_rn(a7, 1.00001f, 0.00001f);
    }
    __syncthreads();
    unsigned long long c1 = clock64();

    float s0 = 0.1f + base, s1 = 0.2f + base, s2 = 0.3f + base, s3 = 0.4f + base;
    __syncthreads();
    unsigned long long sc0 = clock64();
    for (int i = 0; i < iters; ++i) {
        s0 = exp2f(s0);
        s1 = exp2f(s1);
        s2 = exp2f(s2);
        s3 = exp2f(s3);
    }
    __syncthreads();
    unsigned long long sc1 = clock64();

    float sum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + s0 + s1 + s2 + s3;
    if (sum > 1.0e35f) {
        out_ops_per_clk_per_cu[2] = sum;
    }
    if (threadIdx.x == 0) {
        float fma_clks = static_cast<float>((c1 > c0) ? (c1 - c0) : 1ULL);
        float sfu_clks = static_cast<float>((sc1 > sc0) ? (sc1 - sc0) : 1ULL);
        out_ops_per_clk_per_cu[0] =
            (static_cast<float>(blockDim.x) * static_cast<float>(iters) * 8.0f) / fma_clks;
        out_ops_per_clk_per_cu[1] =
            (static_cast<float>(blockDim.x) * static_cast<float>(iters) * 4.0f) / sfu_clks;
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
        idx = chase_buf[idx];
    }

    int unrolled = (steps > 16) ? (steps / 16) : 1;
    unsigned long long c0 = clock64();
    for (int i = 0; i < unrolled; ++i) {
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
        idx = chase_buf[idx];
    }
    unsigned long long c1 = clock64();

    float total_loads = static_cast<float>(unrolled * 16);
    float guard = (idx == 0xffffffffu) ? 1.0e-5f : 0.0f;
    // Slot 0 converted to ns on host using measured load_clock_mhz; Slot 1 stores raw cycles.
    out_ns_and_cycles[0] = 0.0f + guard;
    out_ns_and_cycles[1] = static_cast<float>(c1 - c0) / total_loads + guard;
}
