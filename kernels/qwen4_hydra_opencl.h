#pragma once

static const char* QWEN4_HYDRA_CL_PART1 = R"CL(
// ============================================================================
// HYDRA v7.3 — Batched B<=4 Split-SoA RDNA1 Wave32 + MTP blk.40 Kernels
// ============================================================================

inline float rd_f16(__global const uchar* p) {
    return vload_half(0, (__global const half*)p);
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -60.0f, 60.0f)));
}

inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(clamp(x, -60.0f, 20.0f)));
}

inline float wave32_reduce(volatile __local float* r, int lane, float val) {
    r[lane] = val;
    if (lane < 16) r[lane] += r[lane + 16];
    if (lane < 8)  r[lane] += r[lane + 8];
    if (lane < 4)  r[lane] += r[lane + 4];
    if (lane < 2)  r[lane] += r[lane + 2];
    return r[0] + r[1];
}

// ----------------------------------------------------------------------------
// 1. Split-SoA Q8_0 GEMV (B==1, Large M > 512): 32 rows/WG, 256B char8 burst
// ----------------------------------------------------------------------------
__kernel void gemv_q8_soa_w32(
    __global const uchar* W_buf,
    const ulong d_byte_off,
    __global const float* x,
    __global float* y,
    const int M,
    const int K,
    const float out_scale,
    const int add_to_y,
    __local float* x_lds)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int row0 = get_group_id(0) * 32 + wave * 4;

    const int K4 = K >> 2;
    __global const float4* x4 = (__global const float4*)x;
    __local float4* xl4 = (__local float4*)x_lds;
    for (int i = lid; i < K4; i += 256) xl4[i] = x4[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (row0 >= M) return;

    const int n_blocks = K >> 5;
    const int blk_lane = lane >> 2;
    const int sub_lane = lane & 3;

    __global const char8* qs_base = (__global const char8*)W_buf;
    __global const half*  ds_base = (__global const half*)(W_buf + d_byte_off);

    const ulong row_q8 = (ulong)(K >> 3);
    const ulong row_nb = (ulong)n_blocks;

    const bool h1 = (row0 + 1 < M);
    const bool h2 = (row0 + 2 < M);
    const bool h3 = (row0 + 3 < M);

    __global const char8* q0 = qs_base + (ulong)(row0 + 0) * row_q8;
    __global const char8* q1 = h1 ? (q0 + row_q8) : q0;
    __global const char8* q2 = h2 ? (q0 + 2ul * row_q8) : q0;
    __global const char8* q3 = h3 ? (q0 + 3ul * row_q8) : q0;

    __global const half* d0 = ds_base + (ulong)(row0 + 0) * row_nb;
    __global const half* d1 = h1 ? (d0 + row_nb) : d0;
    __global const half* d2 = h2 ? (d0 + 2ul * row_nb) : d0;
    __global const half* d3 = h3 ? (d0 + 3ul * row_nb) : d0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int b = blk_lane; b < n_blocks; b += 8) {
        int qidx = (b << 2) + sub_lane;
        int xidx = qidx << 1;
        float4 xv0 = xl4[xidx];
        float4 xv1 = xl4[xidx + 1];

        char8 c0 = q0[qidx];
        a0 = fma(vload_half(b, d0), dot(convert_float4(c0.lo), xv0) + dot(convert_float4(c0.hi), xv1), a0);
        if (h1) { char8 c1 = q1[qidx]; a1 = fma(vload_half(b, d1), dot(convert_float4(c1.lo), xv0) + dot(convert_float4(c1.hi), xv1), a1); }
        if (h2) { char8 c2 = q2[qidx]; a2 = fma(vload_half(b, d2), dot(convert_float4(c2.lo), xv0) + dot(convert_float4(c2.hi), xv1), a2); }
        if (h3) { char8 c3 = q3[qidx]; a3 = fma(vload_half(b, d3), dot(convert_float4(c3.lo), xv0) + dot(convert_float4(c3.hi), xv1), a3); }
    }

    __local float red[8][32];
    float s0 = wave32_reduce(red[wave], lane, a0);
    if (lane == 0) { if (add_to_y) y[row0 + 0] += s0 * out_scale; else y[row0 + 0] = s0 * out_scale; }
    if (h1) { float s1 = wave32_reduce(red[wave], lane, a1); if (lane == 0) { if (add_to_y) y[row0 + 1] += s1 * out_scale; else y[row0 + 1] = s1 * out_scale; } }
    if (h2) { float s2 = wave32_reduce(red[wave], lane, a2); if (lane == 0) { if (add_to_y) y[row0 + 2] += s2 * out_scale; else y[row0 + 2] = s2 * out_scale; } }
    if (h3) { float s3 = wave32_reduce(red[wave], lane, a3); if (lane == 0) { if (add_to_y) y[row0 + 3] += s3 * out_scale; else y[row0 + 3] = s3 * out_scale; } }
}

// 1b. Split-SoA Q8_0 GEMV (Small M <= 512, B == 1): 4 rows/WG, 0 LDS
__kernel void gemv_q8_soa_small(
    __global const uchar* W_buf,
    const ulong d_byte_off,
    __global const float* x,
    __global float* y,
    const int M,
    const int K,
    const float out_scale,
    const int add_to_y)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int row  = get_group_id(0) * 4 + wave;
    if (row >= M) return;

    const int n_blocks = K >> 5;
    const int blk_lane = lane >> 2;
    const int sub_lane = lane & 3;

    __global const char8* q0 = ((__global const char8*)W_buf) + (ulong)row * (ulong)(K >> 3);
    __global const half*  d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * (ulong)n_blocks;
    __global const float4* x4 = (__global const float4*)x;

    float a0 = 0.0f;
    for (int b = blk_lane; b < n_blocks; b += 8) {
        int qidx = (b << 2) + sub_lane;
        int xidx = qidx << 1;
        char8 c0 = q0[qidx];
        a0 = fma(vload_half(b, d0), dot(convert_float4(c0.lo), x4[xidx]) + dot(convert_float4(c0.hi), x4[xidx + 1]), a0);
    }

    __local float red[4][32];
    float s0 = wave32_reduce(red[wave], lane, a0);
    if (lane == 0) {
        if (add_to_y) y[row] += s0 * out_scale;
        else          y[row] = s0 * out_scale;
    }
}

// 1c. Split-SoA Q8_0 BATCHED GEMM with LDS X-Caching (B=1..4, B*K <= 8192):
//     16 rows/WG (2 rows/wave), loads X[B,K] into LDS once, reads W once in char8!
//     Identical FMA order for B=1..4 -> 0.000000 ULP diff (100% BIT-EXACT speculative verification!)
__kernel void gemm_q8_soa_batch_lds(
    __global const uchar* W_buf,
    const ulong d_byte_off,
    __global const float* X,
    __global float* Y,
    const int M,
    const int K,
    const int B,
    const float out_scale,
    const int add_to_y,
    __local float* x_lds)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int row0 = get_group_id(0) * 16 + wave * 2;

    const int K4  = K >> 2;
    const int BK4 = B * K4;
    __global const float4* X4 = (__global const float4*)X;
    __local float4* xl4 = (__local float4*)x_lds;
    for (int i = lid; i < BK4; i += 256) xl4[i] = X4[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (row0 >= M) return;
    const bool h1 = (row0 + 1 < M);

    const int n_blocks = K >> 5;
    const int blk_lane = lane >> 2;
    const int sub_lane = lane & 3;
    const ulong row_q8 = (ulong)(K >> 3);
    const ulong row_nb = (ulong)n_blocks;

    __global const char8* q0 = ((__global const char8*)W_buf) + (ulong)row0 * row_q8;
    __global const char8* q1 = h1 ? (q0 + row_q8) : q0;
    __global const half*  d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row0 * row_nb;
    __global const half*  d1 = h1 ? (d0 + row_nb) : d0;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    for (int b = blk_lane; b < n_blocks; b += 8) {
        int qidx = (b << 2) + sub_lane;
        int xidx = qidx << 1;

        float4 x0_0 = xl4[xidx], x0_1 = xl4[xidx + 1];
        char8 c0 = q0[qidx];
        float s0 = vload_half(b, d0);
        float4 w0l = convert_float4(c0.lo), w0h = convert_float4(c0.hi);
        a0_0 = fma(s0, dot(w0l, x0_0) + dot(w0h, x0_1), a0_0);

        char8 c1; float s1; float4 w1l, w1h;
        if (h1) {
            c1 = q1[qidx]; s1 = vload_half(b, d1);
            w1l = convert_float4(c1.lo); w1h = convert_float4(c1.hi);
            a1_0 = fma(s1, dot(w1l, x0_0) + dot(w1h, x0_1), a1_0);
        }
        if (B > 1) {
            float4 x1_0 = xl4[1 * K4 + xidx], x1_1 = xl4[1 * K4 + xidx + 1];
            a0_1 = fma(s0, dot(w0l, x1_0) + dot(w0h, x1_1), a0_1);
            if (h1) a1_1 = fma(s1, dot(w1l, x1_0) + dot(w1h, x1_1), a1_1);
        }
        if (B > 2) {
            float4 x2_0 = xl4[2 * K4 + xidx], x2_1 = xl4[2 * K4 + xidx + 1];
            a0_2 = fma(s0, dot(w0l, x2_0) + dot(w0h, x2_1), a0_2);
            if (h1) a1_2 = fma(s1, dot(w1l, x2_0) + dot(w1h, x2_1), a1_2);
        }
        if (B > 3) {
            float4 x3_0 = xl4[3 * K4 + xidx], x3_1 = xl4[3 * K4 + xidx + 1];
            a0_3 = fma(s0, dot(w0l, x3_0) + dot(w0h, x3_1), a0_3);
            if (h1) a1_3 = fma(s1, dot(w1l, x3_0) + dot(w1h, x3_1), a1_3);
        }
    }

    __local float red[8][32];
    float r0 = wave32_reduce(red[wave], lane, a0_0);
    if (lane == 0) { if (add_to_y) Y[0 * M + row0] += r0 * out_scale; else Y[0 * M + row0] = r0 * out_scale; }
    if (B > 1) { float r = wave32_reduce(red[wave], lane, a0_1); if (lane == 0) { if (add_to_y) Y[1 * M + row0] += r * out_scale; else Y[1 * M + row0] = r * out_scale; } }
    if (B > 2) { float r = wave32_reduce(red[wave], lane, a0_2); if (lane == 0) { if (add_to_y) Y[2 * M + row0] += r * out_scale; else Y[2 * M + row0] = r * out_scale; } }
    if (B > 3) { float r = wave32_reduce(red[wave], lane, a0_3); if (lane == 0) { if (add_to_y) Y[3 * M + row0] += r * out_scale; else Y[3 * M + row0] = r * out_scale; } }
    if (h1) {
        float r = wave32_reduce(red[wave], lane, a1_0);
        if (lane == 0) { if (add_to_y) Y[0 * M + row0 + 1] += r * out_scale; else Y[0 * M + row0 + 1] = r * out_scale; }
        if (B > 1) { float rv = wave32_reduce(red[wave], lane, a1_1); if (lane == 0) { if (add_to_y) Y[1 * M + row0 + 1] += rv * out_scale; else Y[1 * M + row0 + 1] = rv * out_scale; } }
        if (B > 2) { float rv = wave32_reduce(red[wave], lane, a1_2); if (lane == 0) { if (add_to_y) Y[2 * M + row0 + 1] += rv * out_scale; else Y[2 * M + row0 + 1] = rv * out_scale; } }
        if (B > 3) { float rv = wave32_reduce(red[wave], lane, a1_3); if (lane == 0) { if (add_to_y) Y[3 * M + row0 + 1] += rv * out_scale; else Y[3 * M + row0 + 1] = rv * out_scale; } }
    }
}

// 1d. Split-SoA Q8_0 BATCHED GEMM (B in 1..4, Large B*K > 8192): streams X from L2 cache!
__kernel void gemm_q8_soa_batch(
    __global const uchar* W_buf,
    const ulong d_byte_off,
    __global const float* X,
    __global float* Y,
    const int M,
    const int K,
    const int B,
    const float out_scale,
    const int add_to_y)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int row  = get_group_id(0) * 8 + wave;
    if (row >= M) return;

    const int n_blocks = K >> 5;
    const int blk_lane = lane >> 2;
    const int sub_lane = lane & 3;
    const int K4 = K >> 2;

    __global const char8* q0 = ((__global const char8*)W_buf) + (ulong)row * (ulong)(K >> 3);
    __global const half*  d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * (ulong)n_blocks;
    __global const float4* X4 = (__global const float4*)X;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int b = blk_lane; b < n_blocks; b += 8) {
        int qidx = (b << 2) + sub_lane;
        int xidx = qidx << 1;
        char8 c0 = q0[qidx];
        float sc = vload_half(b, d0);
        float4 wlo = convert_float4(c0.lo);
        float4 whi = convert_float4(c0.hi);

        acc0 = fma(sc, dot(wlo, X4[0 * K4 + xidx]) + dot(whi, X4[0 * K4 + xidx + 1]), acc0);
        if (B > 1) acc1 = fma(sc, dot(wlo, X4[1 * K4 + xidx]) + dot(whi, X4[1 * K4 + xidx + 1]), acc1);
        if (B > 2) acc2 = fma(sc, dot(wlo, X4[2 * K4 + xidx]) + dot(whi, X4[2 * K4 + xidx + 1]), acc2);
        if (B > 3) acc3 = fma(sc, dot(wlo, X4[3 * K4 + xidx]) + dot(whi, X4[3 * K4 + xidx + 1]), acc3);
    }

    __local float red[8][32];
    float s0 = wave32_reduce(red[wave], lane, acc0);
    if (lane == 0) { if (add_to_y) Y[0 * M + row] += s0 * out_scale; else Y[0 * M + row] = s0 * out_scale; }
    if (B > 1) { float s1 = wave32_reduce(red[wave], lane, acc1); if (lane == 0) { if (add_to_y) Y[1 * M + row] += s1 * out_scale; else Y[1 * M + row] = s1 * out_scale; } }
    if (B > 2) { float s2 = wave32_reduce(red[wave], lane, acc2); if (lane == 0) { if (add_to_y) Y[2 * M + row] += s2 * out_scale; else Y[2 * M + row] = s2 * out_scale; } }
    if (B > 3) { float s3 = wave32_reduce(red[wave], lane, acc3); if (lane == 0) { if (add_to_y) Y[3 * M + row] += s3 * out_scale; else Y[3 * M + row] = s3 * out_scale; } }
}

// ----------------------------------------------------------------------------
// 2. F32 GEMV + Repair-LoRA F16 Batch + Fast GPU Argmax (for MTP 4-byte readback!)
// ----------------------------------------------------------------------------
__kernel void gemv_f32_batch(
    __global const float* W,
    __global const float* X,
    __global float* Y,
    const int M,
    const int K,
    const int B)
{
    const int lid = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int g_row = get_group_id(0) * 8 + wave;
    if (g_row >= B * M) return;
    const int u = g_row / M;
    const int row = g_row - u * M;
    __global const float* wp = W + (ulong)row * (ulong)K;
    __global const float* xp = X + (ulong)u * (ulong)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) acc = fma(wp[k], xp[k], acc);
    __local float red[8][32];
    float s = wave32_reduce(red[wave], lane, acc);
    if (lane == 0) Y[g_row] = s;
}

__kernel void lora_f16_add_batch(
    __global const half* B_f16,
    __global const float* a_out,
    __global float* logits,
    const int V,
    const int rank,
    const int B,
    const float scale)
{
    const int r = get_global_id(0);
    if (r >= V) return;
    __global const half* bp = B_f16 + (ulong)r * (ulong)rank;
    float bvals[8];
    for (int i = 0; i < rank; ++i) bvals[i] = vload_half(i, bp);
    for (int u = 0; u < B; ++u) {
        float acc = 0.0f;
        for (int i = 0; i < rank; ++i) acc = fma(bvals[i], a_out[u * rank + i], acc);
        logits[(ulong)u * (ulong)V + (ulong)r] += scale * acc;
    }
}

// 2-stage GPU argmax: stage 1 reduces 248320 -> 256 partial (val, idx) pairs, stage 2 -> 1 int
__kernel void argmax_stage1(
    __global const float* logits,
    __global float* part_val,
    __global int* part_idx,
    const int V)
{
    const int gid = get_group_id(0);
    const int lid = get_local_id(0);
    const int n_wg = get_num_groups(0);
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = gid * 256 + lid; i < V; i += n_wg * 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __local float lv[256];
    __local int   li[256];
    lv[lid] = best_v; li[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s && lv[lid + s] > lv[lid]) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { part_val[gid] = lv[0]; part_idx[gid] = li[0]; }
}

__kernel void argmax_stage2(
    __global const float* part_val,
    __global const int* part_idx,
    __global int* out_idx,
    const int n_parts)
{
    const int lid = get_local_id(0);
    float best_v = (lid < n_parts) ? part_val[lid] : -1e30f;
    int   best_i = (lid < n_parts) ? part_idx[lid] : 0;
    __local float lv[256];
    __local int   li[256];
    lv[lid] = best_v; li[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s && lv[lid + s] > lv[lid]) { lv[lid] = lv[lid + s]; li[lid] = li[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_idx[0] = li[0];
}

)CL";

static const char* QWEN4_HYDRA_CL_PART2 = R"CL(
// ----------------------------------------------------------------------------
// 3. K-Quant Device Helpers + Coalesced Multi-Token Tier-1 VRAM MoE Kernels!
// ----------------------------------------------------------------------------
inline void decode_k_scales_all(__global const uchar* sc, float d, float dmin, float s[8], float m[8]) {
    uchar s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
    uchar s4 = sc[4], s5 = sc[5], s6 = sc[6], s7 = sc[7];
    uchar s8 = sc[8], s9 = sc[9], s10 = sc[10], s11 = sc[11];
    s[0] = d * (float)(s0 & 63);  m[0] = dmin * (float)(s4 & 63);
    s[1] = d * (float)(s1 & 63);  m[1] = dmin * (float)(s5 & 63);
    s[2] = d * (float)(s2 & 63);  m[2] = dmin * (float)(s6 & 63);
    s[3] = d * (float)(s3 & 63);  m[3] = dmin * (float)(s7 & 63);
    s[4] = d * (float)((s8  & 15) | ((s0 >> 6) << 4)); m[4] = dmin * (float)((s8  >> 4) | ((s4 >> 6) << 4));
    s[5] = d * (float)((s9  & 15) | ((s1 >> 6) << 4)); m[5] = dmin * (float)((s9  >> 4) | ((s5 >> 6) << 4));
    s[6] = d * (float)((s10 & 15) | ((s2 >> 6) << 4)); m[6] = dmin * (float)((s10 >> 4) | ((s6 >> 6) << 4));
    s[7] = d * (float)((s11 & 15) | ((s3 >> 6) << 4)); m[7] = dmin * (float)((s11 >> 4) | ((s7 >> 6) << 4));
}

inline float dot_row_q4_k_g(__global const uchar* row_ptr, __global const float* x, int K, int lane) {
    const int n_sb = K >> 8;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        __global const uchar* bp = row_ptr + (ulong)sb * 144ul;
        float sc[8], mn[8];
        decode_k_scales_all(bp + 4, rd_f16(bp), rd_f16(bp + 2), sc, mn);
        __global const uchar* qs = bp + 16;
        int base = sb << 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uchar q = qs[(j << 5) + lane];
            acc = fma(fma((float)(q & 0x0F), sc[2 * j],     -mn[2 * j]),     x[base + (j << 6) + lane],      acc);
            acc = fma(fma((float)(q >> 4),   sc[2 * j + 1], -mn[2 * j + 1]), x[base + (j << 6) + 32 + lane], acc);
        }
    }
    return acc;
}

inline float dot_row_q5_k_g(__global const uchar* row_ptr, __global const float* x, int K, int lane) {
    const int n_sb = K >> 8;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        __global const uchar* bp = row_ptr + (ulong)sb * 176ul;
        float sc[8], mn[8];
        decode_k_scales_all(bp + 4, rd_f16(bp), rd_f16(bp + 2), sc, mn);
        uchar hm = bp[16 + lane];
        __global const uchar* qs = bp + 48;
        int base = sb << 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uchar q = qs[(j << 5) + lane];
            float h0 = ((hm >> (2 * j))     & 1) ? 16.0f : 0.0f;
            float h1 = ((hm >> (2 * j + 1)) & 1) ? 16.0f : 0.0f;
            acc = fma(fma((float)(q & 0x0F) + h0, sc[2 * j],     -mn[2 * j]),     x[base + (j << 6) + lane],      acc);
            acc = fma(fma((float)(q >> 4)   + h1, sc[2 * j + 1], -mn[2 * j + 1]), x[base + (j << 6) + 32 + lane], acc);
        }
    }
    return acc;
}

inline float dot_row_q6_k_g(__global const uchar* row_ptr, __global const float* x, int K, int lane) {
    const int n_sb = K >> 8;
    float acc = 0.0f;
    const int is_idx = lane >> 4;
    for (int sb = 0; sb < n_sb; ++sb) {
        __global const uchar* bp = row_ptr + (ulong)sb * 210ul;
        __global const uchar* ql = bp;
        __global const uchar* qh = bp + 128;
        __global const char*  sc = (__global const char*)(bp + 192);
        float d = rd_f16(bp + 208);
        int base = sb << 8;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            uchar ql0 = ql[n * 64 + lane];
            uchar ql1 = ql[n * 64 + lane + 32];
            uchar qhv = qh[n * 32 + lane];
            int q1 = (int)((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
            int sb_off = base + n * 128 + lane;
            int sc_off = n * 8 + is_idx;
            acc = fma(d * (float)sc[sc_off + 0] * (float)q1, x[sb_off + 0],  acc);
            acc = fma(d * (float)sc[sc_off + 2] * (float)q2, x[sb_off + 32], acc);
            acc = fma(d * (float)sc[sc_off + 4] * (float)q3, x[sb_off + 64], acc);
            acc = fma(d * (float)sc[sc_off + 6] * (float)q4, x[sb_off + 96], acc);
        }
    }
    return acc;
}

// Batched Tier-1 VRAM MoE: handles up to 32 (token_u, slot, weight) jobs in 2 kernel launches!
__kernel void moe_vram_gate_up_batch(
    __global const uchar* pool,
    const ulong pool_stride,
    const ulong up_rel_off,
    __global const int* t1_slots,
    __global const int* t1_toks,
    const int n_t1,
    __global const float* ffn_in_batch, // [B, D]
    __global float* h_mid_batch,        // [n_t1, inter]
    const int inter,
    const int D,
    const int pool_type)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int g_row = get_group_id(0) * 8 + wave;
    if (g_row >= n_t1 * inter) return;

    const int e_idx = g_row / inter;
    const int row   = g_row - e_idx * inter;
    const int tok_u = t1_toks[e_idx];
    const ulong slot_off = (ulong)t1_slots[e_idx] * pool_stride;
    const ulong row_bytes = (pool_type == 0) ? ((ulong)(D >> 8) * 144ul) : ((ulong)(D >> 8) * 176ul);
    __global const uchar* gp = pool + slot_off + (ulong)row * row_bytes;
    __global const uchar* up = pool + slot_off + up_rel_off + (ulong)row * row_bytes;
    __global const float* xp = ffn_in_batch + (ulong)tok_u * (ulong)D;

    float ga, ua;
    if (pool_type == 0) { ga = dot_row_q4_k_g(gp, xp, D, lane); ua = dot_row_q4_k_g(up, xp, D, lane); }
    else                { ga = dot_row_q5_k_g(gp, xp, D, lane); ua = dot_row_q5_k_g(up, xp, D, lane); }

    __local float rg[8][32];
    __local float ru[8][32];
    float gv = wave32_reduce(rg[wave], lane, ga);
    float uv = wave32_reduce(ru[wave], lane, ua);
    if (lane == 0) h_mid_batch[g_row] = silu_f(gv) * uv;
}

__kernel void moe_vram_down_batch(
    __global const uchar* pool,
    const ulong pool_stride,
    const ulong down_rel_off,
    __global const int* t1_slots,
    __global const int* t1_toks,
    __global const float* t1_weights,
    const int n_t1,
    __global const float* h_mid_batch,
    __global float* moe_out_batch,      // [B, D]
    const int D,
    const int inter,
    const int B,
    const int pool_type)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int row  = get_group_id(0) * 8 + wave;
    if (row >= D) return;

    const ulong row_bytes = (pool_type == 0) ? ((ulong)(inter >> 8) * 176ul) : ((ulong)(inter >> 8) * 210ul);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int j = 0; j < n_t1; ++j) {
        const ulong d_off = (ulong)t1_slots[j] * pool_stride + down_rel_off + (ulong)row * row_bytes;
        __global const uchar* dp = pool + d_off;
        __global const float* hj = h_mid_batch + (ulong)j * (ulong)inter;
        float dv = (pool_type == 0) ? dot_row_q5_k_g(dp, hj, inter, lane)
                                    : dot_row_q6_k_g(dp, hj, inter, lane);
        float v = t1_weights[j] * dv;
        int u = t1_toks[j];
        if (u == 0) acc0 += v;
        else if (u == 1) acc1 += v;
        else if (u == 2) acc2 += v;
        else acc3 += v;
    }

    __local float red[8][32];
    float s0 = wave32_reduce(red[wave], lane, acc0);
    if (lane == 0) moe_out_batch[0 * D + row] += s0;
    if (B > 1) { float s1 = wave32_reduce(red[wave], lane, acc1); if (lane == 0) moe_out_batch[1 * D + row] += s1; }
    if (B > 2) { float s2 = wave32_reduce(red[wave], lane, acc2); if (lane == 0) moe_out_batch[2 * D + row] += s2; }
    if (B > 3) { float s3 = wave32_reduce(red[wave], lane, acc3); if (lane == 0) moe_out_batch[3 * D + row] += s3; }
}
)CL";

static const char* QWEN4_HYDRA_CL_PART3 = R"CL(
// ----------------------------------------------------------------------------
// 6. Batched Hyper-Connections & MTP Entry Kernels (B <= 4)
// ----------------------------------------------------------------------------
__kernel void hc_init_repeat_batch(
    __global const float* emb,   // [B, D]
    __global float* res_hc,      // [B, 4, D]
    const int D,
    const int B)
{
    const int gid = get_global_id(0);
    if (gid >= B * D) return;
    const int u = gid / D;
    const int i = gid - u * D;
    float v = emb[gid];
    const int base = u * 4 * D;
    res_hc[base + 0 * D + i] = v;
    res_hc[base + 1 * D + i] = v;
    res_hc[base + 2 * D + i] = v;
    res_hc[base + 3 * D + i] = v;
}

// B * 4 workgroups, 256 threads/WG
__kernel void hc_grouped_rmsnorm_batch(
    __global const float* x,      // [B, 4, D]
    __global const float* w_norm, // [4, D]
    __global float* xn,           // [B, 4, D]
    const int D,
    const float eps)
{
    const int wg  = get_group_id(0);
    const int u   = wg >> 2;
    const int s   = wg & 3;
    const int lid = get_local_id(0);
    const int x_off = (u * 4 + s) * D;
    const int w_off = s * D;

    float ss = 0.0f;
    for (int i = lid; i < D; i += 256) { float v = x[x_off + i]; ss = fma(v, v, ss); }
    __local float red[256];
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) red[lid] += red[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(red[0] / (float)D + eps);
    for (int i = lid; i < D; i += 256) {
        xn[x_off + i] = x[x_off + i] * inv * w_norm[w_off + i];
    }
}

// SiLU on first 256 elements of each token's down_M slice (lo[0..255], leaves inject[256..259] untouched!)
__kernel void hc_lo_silu_batch(__global float* lo_inj, const int down_M, const int B) {
    const int gid = get_global_id(0);
    if (gid >= B * 256) return;
    const int u = gid >> 8;
    const int i = gid & 255;
    int idx = u * down_M + i;
    lo_inj[idx] = silu_f(lo_inj[idx]);
}

// Copy lo[0..255] packed from [B, 260] -> [B, 256] for batched w_up GEMM
__kernel void hc_pack_lo_batch(__global const float* lo_inj, __global float* lo_pack, const int down_M, const int B) {
    const int gid = get_global_id(0);
    if (gid >= B * 256) return;
    const int u = gid >> 8;
    const int i = gid & 255;
    lo_pack[gid] = silu_f(lo_inj[u * down_M + i]);
}

__kernel void hc_gate_mean_batch(
    __global const float* xn,    // [B, 4, D]
    __global const float* gate,  // [B, 4, D]
    __global float* mixed,       // [B, D]
    const int D,
    const int B)
{
    const int gid = get_global_id(0);
    if (gid >= B * D) return;
    const int u = gid / D;
    const int i = gid - u * D;
    const int base = u * 4 * D;
    float s = 0.0f;
    for (int c = 0; c < 4; ++c) {
        int idx = base + c * D + i;
        s = fma(xn[idx], sigmoid_f(gate[idx]), s);
    }
    mixed[gid] = 0.25f * s;
}

__kernel void hc_combine_add_batch(
    __global float* res_hc,         // [B, 4, D]
    __global const float* block_out,// [B, D]
    __global const float* lo_inj,   // [B, 260]
    const int D,
    const int B)
{
    const int gid = get_global_id(0);
    const int hc_dim = 4 * D;
    if (gid >= B * hc_dim) return;
    const int u = gid / hc_dim;
    const int rem = gid - u * hc_dim;
    const int c = rem / D;
    const int d = rem - c * D;
    float w = 2.0f * sigmoid_f(lo_inj[u * 260 + 256 + c]);
    res_hc[gid] += w * block_out[u * D + d];
}

// MTP entry: full 8192-dim RMSNorm on h_trunk + 2048-dim RMSNorm on emb -> concat [4, 4096]
// 1 WG (256 threads) for hnorm + 1 WG (256 threads) for enorm -> 2 WGs total!
__kernel void mtp_prep_eh(
    __global const float* emb,      // [2048]
    __global const float* h_trunk,  // [8192]
    __global const float* w_enorm,  // [2048]
    __global const float* w_hnorm,  // [8192]
    __global float* eh_in,          // [4, 4096] where each stream s has [e_norm(2048) | h_norm_s(2048)]
    const float eps)
{
    const int wg  = get_group_id(0); // 0 = e_norm, 1 = h_norm
    const int lid = get_local_id(0);
    __local float red[256];
    if (wg == 0) {
        float ss = 0.0f;
        for (int i = lid; i < 2048; i += 256) { float v = emb[i]; ss = fma(v, v, ss); }
        red[lid] = ss; barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 128; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
        float inv = rsqrt(red[0] / 2048.0f + eps);
        for (int i = lid; i < 2048; i += 256) {
            float en = emb[i] * inv * w_enorm[i];
            eh_in[0 * 4096 + i] = en;
            eh_in[1 * 4096 + i] = en;
            eh_in[2 * 4096 + i] = en;
            eh_in[3 * 4096 + i] = en;
        }
    } else {
        float ss = 0.0f;
        for (int i = lid; i < 8192; i += 256) { float v = h_trunk[i]; ss = fma(v, v, ss); }
        red[lid] = ss; barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 128; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
        float inv = rsqrt(red[0] / 8192.0f + eps);
        for (int i = lid; i < 8192; i += 256) {
            int s = i >> 11;
            int d = i & 2047;
            eh_in[s * 4096 + 2048 + d] = h_trunk[i] * inv * w_hnorm[i];
        }
    }
}

// ----------------------------------------------------------------------------
// 7. PLE Layer-1 Gate + Dilated Conv1D (Batched with per-step snapshot!)
// ----------------------------------------------------------------------------
__kernel void ple_gate_value_batch(
    __global const float* kn,        // [B, 4, D]
    __global const float* qn,        // [B, 4, D]
    __global const float* ple_val,   // [B, D]
    __global float* gated_ple,       // [B, 4, D]
    const int D)
{
    const int wg  = get_group_id(0); // B * 4 WGs
    const int u   = wg >> 2;
    const int c   = wg & 3;
    const int lid = get_local_id(0);
    const int off = (u * 4 + c) * D;
    float ss = 0.0f;
    for (int i = lid; i < D; i += 256) ss = fma(kn[off + i], qn[off + i], ss);
    __local float red[256];
    red[lid] = ss; barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) red[lid] += red[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float s = red[0] / sqrt((float)D);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = sigmoid_f(sgn * sqrt(fmax(fabs(s), 1e-6f)));
    for (int i = lid; i < D; i += 256) gated_ple[off + i] = ple_val[u * D + i] * g;
}

// Sequential over u = 0..B-1 inside 1 kernel (8192 threads), saving snapshot after each u!
__kernel void ple_conv_inject_batch(
    __global float* res_hc,          // [B, 8192]
    __global const float* gated_ple, // [B, 8192]
    __global const float* normed,    // [B, 8192]
    __global float* hist,            // [9, 8192]
    __global float* hist_snaps,      // [4, 9, 8192]
    __global const float* w_conv,    // [8192, 4]
    const int hc_dim,
    const int B)
{
    const int i = get_global_id(0);
    if (i >= hc_dim) return;
    float h[9];
    for (int t = 0; t < 9; ++t) h[t] = hist[t * hc_dim + i];
    __global const float* w = w_conv + (ulong)i * 4ul;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (int u = 0; u < B; ++u) {
        int off = u * hc_dim + i;
        float cur = normed[off];
        float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        for (int t = 0; t < 8; ++t) h[t] = h[t + 1];
        h[8] = cur;
        res_hc[off] += gated_ple[off] + silu_f(y);
        if (B > 1) {
            for (int t = 0; t < 9; ++t) hist_snaps[(u * 9 + t) * hc_dim + i] = h[t];
        }
    }
    for (int t = 0; t < 9; ++t) hist[t * hc_dim + i] = h[t];
}

)CL";

static const char* QWEN4_HYDRA_CL_PART4 = R"CL(
// ----------------------------------------------------------------------------
// 8. Gated DeltaNet Batched Kernels + Exact Snapshot & Rollback Replay!
// ----------------------------------------------------------------------------
__kernel void gdn_conv1d_silu_batch(
    __global const float* qkvz,      // [B, 12288]
    __global float* conv_state,      // [3, 8192]
    __global float* conv_snaps,      // [4, 3, 8192]
    __global const float* w_conv,    // [8192, 4]
    __global float* conv_out,        // [B, 8192]
    const int channels,
    const int B)
{
    const int i = get_global_id(0);
    if (i >= channels) return;
    float c0 = conv_state[0 * channels + i];
    float c1 = conv_state[1 * channels + i];
    float c2 = conv_state[2 * channels + i];
    __global const float* w = w_conv + (ulong)i * 4ul;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (int u = 0; u < B; ++u) {
        float c3 = qkvz[u * 12288 + i];
        float y = w0 * c0 + w1 * c1 + w2 * c2 + w3 * c3;
        c0 = c1; c1 = c2; c2 = c3;
        conv_out[u * channels + i] = silu_f(y);
        if (B > 1) {
            conv_snaps[(u * 3 + 0) * channels + i] = c0;
            conv_snaps[(u * 3 + 1) * channels + i] = c1;
            conv_snaps[(u * 3 + 2) * channels + i] = c2;
        }
    }
    conv_state[0 * channels + i] = c0;
    conv_state[1 * channels + i] = c1;
    conv_state[2 * channels + i] = c2;
}

// B * 32 WGs, 128 threads/WG: L2 normalize q[16,128] & k[16,128] for each u in 0..B-1
__kernel void gdn_qk_l2_norm_batch(
    __global float* conv_out, // [B, 8192]
    const float eps)
{
    const int wg = get_group_id(0);
    const int u  = wg >> 5;
    const int h  = wg & 31;
    const int i  = get_local_id(0);
    const int idx = u * 8192 + h * 128 + i;
    float v = conv_out[idx];
    __local float red[128];
    red[i] = v * v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) { if (i < s) red[i] += red[i + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    conv_out[idx] = v * rsqrt(red[0] + eps);
}

// 32 WGs x 128 threads: runs B sequential DeltaNet updates in 1 launch (saving pre-batch state into ssm_bak when save_bak!=0!)
__kernel void gdn_recurrent_step_batch(
    __global const float* conv_out,   // [B, 8192]
    __global const float* qkvz,       // [B, 12288]
    __global const float* ba,         // [B, 64]
    __global const float* dt_bias,    // [32]
    __global const float* ssm_a,      // [32]
    __global const float* ssm_norm,   // [128]
    __global float* ssm_state,        // [32, 128, 128]
    __global float* ssm_bak,          // [32, 128, 128] (backup before batch!)
    __global float* out_normed,       // [B, 4096]
    const int B,
    const int save_bak,
    const float eps)
{
    const int hv = get_group_id(0);
    const int j  = get_local_id(0);
    const int hk = hv & 15;

    __global float4* s_row4 = (__global float4*)(ssm_state + ((ulong)hv * 128ul + (ulong)j) * 128ul);
    __global float4* b_row4 = (__global float4*)(ssm_bak   + ((ulong)hv * 128ul + (ulong)j) * 128ul);

    // Load row into private registers (32 float4 = 128 floats -> stays in VGPRs across all B steps! ZERO repeat GDDR6 traffic!)
    float4 sr[32];
    for (int i = 0; i < 32; ++i) {
        float4 sv = s_row4[i];
        sr[i] = sv;
        if (save_bak) b_row4[i] = sv;
    }

    __local float q_s[128];
    __local float k_s[128];
    __local float red[128];
    __local const float4* k4 = (__local const float4*)k_s;
    __local const float4* q4 = (__local const float4*)q_s;
    const float nw = ssm_norm[j];
    const float dt_h = dt_bias[hv];
    const float sa_h = ssm_a[hv];

    for (int u = 0; u < B; ++u) {
        const int co_off = u * 8192;
        q_s[j] = conv_out[co_off + hk * 128 + j];
        k_s[j] = conv_out[co_off + 2048 + hk * 128 + j];
        barrier(CLK_LOCAL_MEM_FENCE);

        const float beta  = sigmoid_f(ba[u * 64 + hv]);
        const float gate  = softplus_f(ba[u * 64 + 32 + hv] + dt_h) * sa_h;
        const float decay = exp(gate);
        const float v_j   = conv_out[co_off + 4096 + hv * 128 + j];

        float v_pred = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sr[i] *= decay;
            v_pred += dot(sr[i], k4[i]);
        }
        const float delta = (v_j - v_pred) * beta;
        float out_j = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sr[i] = fma((float4)(delta), k4[i], sr[i]);
            out_j += dot(sr[i], q4[i]);
        }
        out_j *= 0.08838834764831845f;

        red[j] = out_j * out_j;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = 64; st > 0; st >>= 1) { if (j < st) red[j] += red[j + st]; barrier(CLK_LOCAL_MEM_FENCE); }
        float inv = rsqrt(red[0] * (1.0f / 128.0f) + eps);
        float z_j = qkvz[u * 12288 + 8192 + hv * 128 + j];
        out_normed[u * 4096 + hv * 128 + j] = (out_j * inv * nw) * sigmoid_f(z_j);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 32; ++i) s_row4[i] = sr[i];
}

// Exact DeltaNet rollback replay: copies ssm_bak -> ssm_state and replays only n_acc steps!
__kernel void gdn_rollback_replay(
    __global const float* conv_out,   // [B, 8192]
    __global const float* ba,         // [B, 64]
    __global const float* dt_bias,    // [32]
    __global const float* ssm_a,      // [32]
    __global const float* ssm_bak,    // [32, 128, 128]
    __global float* ssm_state,        // [32, 128, 128]
    const int n_acc)
{
    const int hv = get_group_id(0);
    const int j  = get_local_id(0);
    const int hk = hv & 15;

    __global const float4* b_row4 = (__global const float4*)(ssm_bak   + ((ulong)hv * 128ul + (ulong)j) * 128ul);
    __global float4*       s_row4 = (__global float4*)(ssm_state + ((ulong)hv * 128ul + (ulong)j) * 128ul);
    float4 sr[32];
    for (int i = 0; i < 32; ++i) sr[i] = b_row4[i];

    __local float k_s[128];
    __local const float4* k4 = (__local const float4*)k_s;
    const float dt_h = dt_bias[hv];
    const float sa_h = ssm_a[hv];

    for (int u = 0; u < n_acc; ++u) {
        const int co_off = u * 8192;
        k_s[j] = conv_out[co_off + 2048 + hk * 128 + j];
        barrier(CLK_LOCAL_MEM_FENCE);

        const float beta  = sigmoid_f(ba[u * 64 + hv]);
        const float decay = exp(softplus_f(ba[u * 64 + 32 + hv] + dt_h) * sa_h);
        const float v_j   = conv_out[co_off + 4096 + hv * 128 + j];

        float v_pred = 0.0f;
        for (int i = 0; i < 32; ++i) { sr[i] *= decay; v_pred += dot(sr[i], k4[i]); }
        const float delta = (v_j - v_pred) * beta;
        for (int i = 0; i < 32; ++i) sr[i] = fma((float4)(delta), k4[i], sr[i]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 32; ++i) s_row4[i] = sr[i];
}

// ----------------------------------------------------------------------------
// 9. Batched Full GQA Kernels (B <= 4, causal per u!)
// ----------------------------------------------------------------------------
// B * 18 WGs, 256 threads/WG
__kernel void gqa_qknorm_imrope_kvwrite_batch(
    __global const float* q_full,     // [B, 8192]
    __global const float* k_raw,      // [B, 512]
    __global const float* v_raw,      // [B, 512]
    __global const float* q_norm_w,   // [256]
    __global const float* k_norm_w,   // [256]
    __global float* q_out,            // [B, 4096]
    __global float* k_cache,          // [max_ctx, 512]
    __global float* v_cache,          // [max_ctx, 512]
    const int start_pos,
    const float eps)
{
    const int wg_all = get_group_id(0);
    const int u  = wg_all / 18;
    const int wg = wg_all - u * 18;
    const int i  = get_local_id(0);
    const bool is_k = (wg >= 16);
    const int h = is_k ? (wg - 16) : wg;
    const int pos = start_pos + u;

    float v = is_k ? k_raw[u * 512 + h * 256 + i] : q_full[u * 8192 + h * 512 + i];
    __local float buf[256];
    __local float red[256];
    buf[i] = v; red[i] = v * v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) { if (i < st) red[i] += red[i + st]; barrier(CLK_LOCAL_MEM_FENCE); }
    float inv = rsqrt(red[0] * (1.0f / 256.0f) + eps);
    buf[i] = buf[i] * inv * (is_k ? k_norm_w[i] : q_norm_w[i]);
    barrier(CLK_LOCAL_MEM_FENCE);

    float out_v = buf[i];
    if (i < 64) {
        int pair = (i < 32) ? i : (i - 32);
        float freq = (float)pos * pow(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cos(freq), s = sin(freq);
        float x0 = buf[pair], x1 = buf[pair + 32];
        out_v = (i < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_k) {
        k_cache[(ulong)pos * 512ul + (ulong)h * 256ul + (ulong)i] = out_v;
        v_cache[(ulong)pos * 512ul + (ulong)h * 256ul + (ulong)i] = v_raw[u * 512 + h * 256 + i];
    } else {
        q_out[u * 4096 + h * 256 + i] = out_v;
    }
}

// B * 16 WGs, 256 threads/WG
__kernel void gqa_attn_sigmoid_gate_batch(
    __global const float* q_out,      // [B, 4096]
    __global const float* q_full,     // [B, 8192]
    __global const float* k_cache,
    __global const float* v_cache,
    __global float* attn_out,         // [B, 4096]
    const int start_pos)
{
    const int wg  = get_group_id(0);
    const int u   = wg >> 4;
    const int hq  = wg & 15;
    const int hkv = hq >> 3;
    const int i   = get_local_id(0);
    const float q_i = q_out[u * 4096 + hq * 256 + i];
    const int seq_len = start_pos + u + 1;
    const float scale = 0.0625f;

    __local float red[256];
    float m_max = -1e30f, l_sum = 0.0f, acc_v = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const ulong kv_off = (ulong)t * 512ul + (ulong)hkv * 256ul;
        red[i] = q_i * k_cache[kv_off + (ulong)i];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = 128; st > 0; st >>= 1) { if (i < st) red[i] += red[i + st]; barrier(CLK_LOCAL_MEM_FENCE); }
        float score = red[0] * scale;
        float m_new = fmax(m_max, score);
        float alpha = exp(m_max - m_new);
        float p     = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        acc_v = acc_v * alpha + p * v_cache[kv_off + (ulong)i];
        m_max = m_new;
    }

    float val = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
    float g = sigmoid_f(q_full[u * 8192 + hq * 512 + 256 + i]);
    attn_out[u * 4096 + hq * 256 + i] = val * g;
}

// ----------------------------------------------------------------------------
// 10. Batched Shared Expert + Vector Helpers
// ----------------------------------------------------------------------------
__kernel void swiglu_mul(__global float* gate, __global const float* up, const int n) {
    const int i = get_global_id(0);
    if (i < n) gate[i] = silu_f(gate[i]) * up[i];
}

// B WGs, 256 threads/WG
__kernel void shexp_gate_add_batch(
    __global const float* w_gate,     // [D]
    __global const float* ffn_in,     // [B, D]
    __global const float* shexp_out,  // [B, D]
    __global float* moe_out,          // [B, D]
    const int D)
{
    const int u   = get_group_id(0);
    const int lid = get_local_id(0);
    const int off = u * D;
    float ss = 0.0f;
    for (int i = lid; i < D; i += 256) ss = fma(w_gate[i], ffn_in[off + i], ss);
    __local float red[256];
    red[lid] = ss; barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) { if (lid < st) red[lid] += red[lid + st]; barrier(CLK_LOCAL_MEM_FENCE); }
    float sg = sigmoid_f(red[0]);
    for (int i = lid; i < D; i += 256) moe_out[off + i] += sg * shexp_out[off + i];
}

__kernel void vec_add_inplace(__global float* dst, __global const float* src, const int n) {
    const int i = get_global_id(0);
    if (i < n) dst[i] += src[i];
}

__kernel void vec_zero(__global float* dst, const int n) {
    const int i = get_global_id(0);
    if (i < n) dst[i] = 0.0f;
}
)CL";
