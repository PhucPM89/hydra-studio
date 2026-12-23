#pragma once

// ============================================================================
// HYDRA v10 — ZERO-BUBBLE GPU-DISPATCHED 35B MoE ENGINE (RDNA1 Wave32)
//   PART5A: 32-WG/tok Q8 Router GEMV + GPU Top-8 & T1-Meta Builder (Zero CPU Wait!)
//           + FWHT(2048) & Fused Sum-Unrotate
//   PART5B: GPU-Indirect VQ512 Gate+Up + 1-Pass TopK + 6-Neuron LDS-Burst Sparse W_down
//   PART6:  Split-SoA Q4_0 Batched GEMM (LDS up to 48KB for B=3!) + 1WG/Row + Fused HC
// ============================================================================

static const char* QWEN4_HYDRA_CL_V8_PART5 = R"CL(
// ----------------------------------------------------------------------------
// 10a. Parallel 32-WG/tok Q8_0 Router GEMV (Saturates ALL 22 CUs -> ~0.25 ms/40L!)
//      Launch: (B * 32) WGs x 256 threads (8 waves/WG, 1 wave = 1 expert row!)
// ----------------------------------------------------------------------------
__kernel void router_gemv_q8_32wg(
    __global const uchar* W_buf,
    const ulong d_byte_off,
    __global const float* X,      // [B, 2048]
    __global float* out_logits)   // [B, 256]
{
    const int gid  = get_group_id(0);
    const int u    = gid >> 5;
    const int wg_r = gid & 31;    // 0..31 -> rows wg_r*8 .. wg_r*8+7
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int row  = wg_r * 8 + wave;

    __local float x_lds[2048];
    __global const float4* X4 = (__global const float4*)(X + (ulong)u * 2048ul);
    __local float4* xl4 = (__local float4*)x_lds;
    for (int i = lid; i < 512; i += 256) xl4[i] = X4[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk_lane = lane >> 2; // 0..7
    const int sub_lane = lane & 3;  // 0..3
    __global const char8* q0 = ((__global const char8*)W_buf) + (ulong)row * 256ul;
    __global const half*  d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * 64ul;

    float acc = 0.0f;
    for (int b = blk_lane; b < 64; b += 8) {
        int qidx = (b << 2) + sub_lane;
        int xidx = qidx << 1;
        char8 c = q0[qidx];
        float sc = vload_half(b, d0);
        acc = fma(sc, dot(convert_float4(c.lo), xl4[xidx]) + dot(convert_float4(c.hi), xl4[xidx + 1]), acc);
    }
    __local float red[8][32];
    float v = wave32_reduce(red[wave], lane, acc);
    if (lane == 0) out_logits[u * 256 + row] = v;
}

// ----------------------------------------------------------------------------
// 10b. GPU Top-8 + Tier-Aware Pruning + Direct GPU-Side T1 Meta Builder!
//      Launch: 1 WG x 256 threads!
//      Builds BOTH:
//        1) out_packed[64] for CPU (kept top_e[0..31] or -1 if pruned, renormalized top_w[32..63])
//        2) meta[418] DIRECTLY IN VRAM for ZERO-BUBBLE T1_MoE launch (no CPU wait!):
//             meta[  0.. 31]: t1_slots
//             meta[ 32.. 63]: t1_toks
//             meta[ 64.. 95]: t1_weights (as_int)
//             meta[ 96..127]: u_slots
//             meta[128..159]: u_ntoks
//             meta[160..287]: u_toks[32*4]
//             meta[288..415]: u_out_idx[32*4]
//             meta[416]: n_t1
//             meta[417]: n_u_t1
// ----------------------------------------------------------------------------
__kernel void router_top8_build_t1_meta(
    __global const float* logits,     // [B, 256]
    __global const int* slot_table,   // [256] for current layer (-1 if not in T1, else vram_slot)
    __global int* out_packed,         // [64] ints for CPU
    __global int* meta,               // [418] ints for GPU T1_MoE!
    const int B,
    const float tail_thresh)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;

    __local float l_log[256];
    __local float w_val[8][32];
    __local int   w_idx[8][32];
    __local float w_max[8];
    __local int   w_midx[8];

    __local int   all_e[32];
    __local float all_w[32];

    for (int u = 0; u < B; ++u) {
        float my_v = logits[u * 256 + lid];

        // 1) Wave32 Max Reduction (0 barriers inside wave, 1 barrier across 8 waves!)
        volatile __local float* rv = w_val[wave];
        rv[lane] = my_v;
        if (lane < 16) rv[lane] = fmax(rv[lane], rv[lane + 16]);
        if (lane < 8)  rv[lane] = fmax(rv[lane], rv[lane + 8]);
        if (lane < 4)  rv[lane] = fmax(rv[lane], rv[lane + 4]);
        if (lane < 2)  rv[lane] = fmax(rv[lane], rv[lane + 2]);
        if (lane == 0) w_max[wave] = fmax(rv[0], rv[1]);
        barrier(CLK_LOCAL_MEM_FENCE);
        float rmax = fmax(fmax(fmax(w_max[0], w_max[1]), fmax(w_max[2], w_max[3])),
                          fmax(fmax(w_max[4], w_max[5]), fmax(w_max[6], w_max[7])));

        // 2) Wave32 Softmax Sum (1 barrier!)
        float p = exp(my_v - rmax);
        float ws = wave32_reduce(w_val[wave], lane, p);
        if (lane == 0) w_max[wave] = ws;
        barrier(CLK_LOCAL_MEM_FENCE);
        float rsum = (w_max[0] + w_max[1] + w_max[2] + w_max[3]) +
                     (w_max[4] + w_max[5] + w_max[6] + w_max[7]);
        l_log[lid] = p / rsum;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3) 8x Wave32 Top-1 Argmax (1 barrier/pass instead of 9 barriers/pass = 9x fewer barriers!)
        volatile __local int* ri = w_idx[wave];
        for (int k = 0; k < 8; ++k) {
            rv[lane] = l_log[lid];
            ri[lane] = lid;
            if (lane < 16) { float b = rv[lane+16]; int bi = ri[lane+16]; if (b > rv[lane] || (b == rv[lane] && bi < ri[lane])) { rv[lane]=b; ri[lane]=bi; } }
            if (lane < 8)  { float b = rv[lane+8];  int bi = ri[lane+8];  if (b > rv[lane] || (b == rv[lane] && bi < ri[lane])) { rv[lane]=b; ri[lane]=bi; } }
            if (lane < 4)  { float b = rv[lane+4];  int bi = ri[lane+4];  if (b > rv[lane] || (b == rv[lane] && bi < ri[lane])) { rv[lane]=b; ri[lane]=bi; } }
            if (lane < 2)  { float b = rv[lane+2];  int bi = ri[lane+2];  if (b > rv[lane] || (b == rv[lane] && bi < ri[lane])) { rv[lane]=b; ri[lane]=bi; } }
            if (lane == 0) {
                float a = rv[0], b = rv[1]; int ai = ri[0], bi = ri[1];
                if (b > a || (b == a && bi < ai)) { w_max[wave] = b; w_midx[wave] = bi; }
                else                              { w_max[wave] = a; w_midx[wave] = ai; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid == 0) {
                float bv = w_max[0]; int bi = w_midx[0];
                for (int w = 1; w < 8; ++w) {
                    float v = w_max[w]; int wi = w_midx[w];
                    if (v > bv || (v == bv && wi < bi)) { bv = v; bi = wi; }
                }
                all_e[u * 8 + k] = bi;
                all_w[u * 8 + k] = bv;
                l_log[bi] = -1e30f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // Thread 0 applies Tier-Aware Pruning, writes out_packed + builds deduplicated GPU T1 meta in < 1 us!
    if (lid == 0) {
        int n_t1 = 0, n_u = 0;
        int u_slots[32], u_ntoks[32];

        for (int u = 0; u < B; ++u) {
            float raw_sum = 0.0f;
            for (int k = 0; k < 8; ++k) raw_sum += all_w[u * 8 + k];
            float inv_raw = (raw_sum > 0.0f) ? (1.0f / raw_sum) : 1.0f;

            int   ke[8], ks[8];
            float kw[8], kept_sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                int e = all_e[u * 8 + k];
                float w = all_w[u * 8 + k] * inv_raw;
                int sl = slot_table[e];
                if ((tail_thresh >= 0.99f && sl < 0) || (tail_thresh > 0.0f && k >= 4 && sl < 0 && w < tail_thresh)) {
                    ke[k] = -1; ks[k] = -1; kw[k] = 0.0f;
                } else {
                    ke[k] = e; ks[k] = sl; kw[k] = w; kept_sum += w;
                }
            }
            float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
            for (int k = 0; k < 8; ++k) {
                int i = u * 8 + k;
                float wn = kw[k] * inv_kept;
                out_packed[i]      = ke[k];
                out_packed[32 + i] = as_int(wn);
                if (ke[k] >= 0 && ks[k] >= 0) {
                    int idx = n_t1++;
                    meta[0  + idx] = ks[k];
                    meta[32 + idx] = u;
                    meta[64 + idx] = as_int(wn);
                    int fnd = -1;
                    for (int j = 0; j < n_u; ++j) { if (u_slots[j] == ks[k]) { fnd = j; break; } }
                    if (fnd >= 0) {
                        int m = u_ntoks[fnd]++;
                        meta[128 + fnd]         = u_ntoks[fnd];
                        meta[160 + fnd * 4 + m] = u;
                        meta[288 + fnd * 4 + m] = idx;
                    } else {
                        u_slots[n_u] = ks[k];
                        u_ntoks[n_u] = 1;
                        meta[96  + n_u]         = ks[k];
                        meta[128 + n_u]         = 1;
                        meta[160 + n_u * 4 + 0] = u;
                        meta[288 + n_u * 4 + 0] = idx;
                        n_u++;
                    }
                }
            }
        }
        meta[416] = n_t1;
        meta[417] = n_u;
    }
}

// ----------------------------------------------------------------------------
// 11. Orthonormal FWHT(2048) + Rademacher Sign-Flip in 8 KB LDS (mode=0: Forward)
// ----------------------------------------------------------------------------
__kernel void fwht_2048_sign_batch(
    __global const float* src,
    __global float* dst,
    __global const char* hsigns,
    const int mode)
{
    const int u   = get_group_id(0);
    const int lid = get_local_id(0);
    const int off = u * 2048;

    __local float buf[2048];
    for (int i = lid; i < 2048; i += 256) {
        float v = src[off + i];
        if (mode == 0) v *= (float)hsigns[i];
        buf[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int h = 1; h < 2048; h <<= 1) {
        const int step = h << 1;
        for (int t = 0; t < 4; ++t) {
            int p   = lid + t * 256;
            int blk = p / h;
            int j   = p - blk * h;
            int i0  = blk * step + j;
            int i1  = i0 + h;
            float a = buf[i0];
            float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv = 0.02209708691207961f;
    for (int i = lid; i < 2048; i += 256) {
        float v = buf[i] * inv;
        if (mode == 0) dst[off + i]  = v;
        else           dst[off + i] += v * (float)hsigns[i];
    }
}

// ----------------------------------------------------------------------------
// 11b. GPU-Indirect Fused Reduce-Partials + FWHT(2048) Unrotate + Add to d_moe_out
// ----------------------------------------------------------------------------
__kernel void fwht_2048_unrotate_sum_batch(
    __global const float* rot_parts, // [n_t1, 2048]
    __global const int* meta,        // meta[32..63] = toks, meta[416] = n_t1
    __global float* dst,             // [B, 2048]
    __global const char* hsigns)
{
    const int n_t1 = meta[416];
    if (n_t1 <= 0) return;

    const int u   = get_group_id(0);
    const int lid = get_local_id(0);

    __local int l_toks[32];
    if (lid < n_t1) l_toks[lid] = meta[32 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    __local float buf[2048];
    for (int i = lid; i < 2048; i += 256) {
        float s = 0.0f;
        for (int j = 0; j < n_t1; ++j) {
            if (l_toks[j] == u) s += rot_parts[(ulong)j * 2048ul + (ulong)i];
        }
        buf[i] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int h = 1; h < 2048; h <<= 1) {
        const int step = h << 1;
        for (int t = 0; t < 4; ++t) {
            int p   = lid + t * 256;
            int blk = p / h;
            int j   = p - blk * h;
            int i0  = blk * step + j;
            int i1  = i0 + h;
            float a = buf[i0];
            float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv = 0.02209708691207961f;
    const int off = u * 2048;
    for (int i = lid; i < 2048; i += 256) {
        dst[off + i] += (buf[i] * inv) * (float)hsigns[i];
    }
}
)CL";

static const char* QWEN4_HYDRA_CL_V8_PART5B = R"CL(
// ----------------------------------------------------------------------------
// 12. GPU-Indirect Deduplicated Multi-Token VQ512 Gate+Up (Low-VGPR 1-Row/Wave!)
// ----------------------------------------------------------------------------
__kernel void moe_v8_gate_up_batch(
    __global const uchar* pool,
    __global const uchar* cb512,
    __global const int* meta,
    __global const float* x_rot_batch,
    __global float* h_mid_batch)
{
    const int n_u_t1 = meta[417];
    const int wg_row0 = get_group_id(0) * 8;
    if (wg_row0 >= n_u_t1 * 512) return;

    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;

    __local float cb_f32[4096];
    for (int i = lid; i < 4096; i += 256) cb_f32[i] = (float)cb512[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int g_row = wg_row0 + wave;
    if (g_row >= n_u_t1 * 512) return;

    const int u_idx = g_row >> 9;
    const int row   = g_row & 511;
    const int nt    = meta[128 + u_idx];
    const int t0    = meta[160 + u_idx * 4 + 0];
    const int t1    = (nt > 1) ? meta[160 + u_idx * 4 + 1] : t0;
    const int t2    = (nt > 2) ? meta[160 + u_idx * 4 + 2] : t0;
    const int t3    = (nt > 3) ? meta[160 + u_idx * 4 + 3] : t0;

    const ulong slot_off = (ulong)meta[96 + u_idx] * 860160ul;
    __global const uchar* gp = pool + slot_off + (ulong)row * 560ul;
    __global const uchar* up = gp + 286720ul;

    __global const float4* xp0 = (__global const float4*)(x_rot_batch + (ulong)t0 * 2048ul);
    __global const float4* xp1 = (__global const float4*)(x_rot_batch + (ulong)t1 * 2048ul);
    __global const float4* xp2 = (__global const float4*)(x_rot_batch + (ulong)t2 * 2048ul);
    __global const float4* xp3 = (__global const float4*)(x_rot_batch + (ulong)t3 * 2048ul);
    __local const float4* cb4  = (__local const float4*)cb_f32;

    const int hi_byte = lane >> 3;
    const int hi_bit  = lane & 7;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;

    for (int b = 0; b < 8; ++b) {
        __global const uchar* gb = gp + b * 70;
        __global const uchar* ub = up + b * 70;
        const int x4i = b * 64 + lane * 2;

        float dg = vload_half(0, (__global const half*)gb) * 0.03125f;
        uint  sg = (uint)gb[2 + lane];
        int   ig = (int)gb[34 + lane] | (((gb[66 + hi_byte] >> hi_bit) & 1) << 8);
        uint4 mgl = (uint4)((sg & 1u) << 31, (sg & 2u) << 30, (sg & 4u) << 29, (sg & 8u) << 28);
        uint4 mgh = (uint4)((sg & 16u) << 27, (sg & 32u) << 26, (sg & 64u) << 25, (sg & 128u) << 24);
        float4 wgl = as_float4(as_uint4(cb4[ig * 2 + 0]) ^ mgl);
        float4 wgh = as_float4(as_uint4(cb4[ig * 2 + 1]) ^ mgh);

        float du = vload_half(0, (__global const half*)ub) * 0.03125f;
        uint  su = (uint)ub[2 + lane];
        int   iu = (int)ub[34 + lane] | (((ub[66 + hi_byte] >> hi_bit) & 1) << 8);
        uint4 mul = (uint4)((su & 1u) << 31, (su & 2u) << 30, (su & 4u) << 29, (su & 8u) << 28);
        uint4 muh = (uint4)((su & 16u) << 27, (su & 32u) << 26, (su & 64u) << 25, (su & 128u) << 24);
        float4 wul = as_float4(as_uint4(cb4[iu * 2 + 0]) ^ mul);
        float4 wuh = as_float4(as_uint4(cb4[iu * 2 + 1]) ^ muh);

        float4 x0l = xp0[x4i + 0], x0h = xp0[x4i + 1];
        ga0 = fma(dg, dot(wgl, x0l) + dot(wgh, x0h), ga0);
        ua0 = fma(du, dot(wul, x0l) + dot(wuh, x0h), ua0);

        if (nt > 1) {
            float4 x1l = xp1[x4i + 0], x1h = xp1[x4i + 1];
            ga1 = fma(dg, dot(wgl, x1l) + dot(wgh, x1h), ga1);
            ua1 = fma(du, dot(wul, x1l) + dot(wuh, x1h), ua1);
        }
        if (nt > 2) {
            float4 x2l = xp2[x4i + 0], x2h = xp2[x4i + 1];
            ga2 = fma(dg, dot(wgl, x2l) + dot(wgh, x2h), ga2);
            ua2 = fma(du, dot(wul, x2l) + dot(wuh, x2h), ua2);
        }
        if (nt > 3) {
            float4 x3l = xp3[x4i + 0], x3h = xp3[x4i + 1];
            ga3 = fma(dg, dot(wgl, x3l) + dot(wgh, x3h), ga3);
            ua3 = fma(du, dot(wul, x3l) + dot(wuh, x3h), ua3);
        }
    }

    __local float rg[8][32];
    __local float ru[8][32];
    float gv0 = wave32_reduce(rg[wave], lane, ga0);
    float uv0 = wave32_reduce(ru[wave], lane, ua0);
    if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 0] * 512 + row] = silu_f(gv0) * uv0;
    if (nt > 1) {
        float gv1 = wave32_reduce(rg[wave], lane, ga1);
        float uv1 = wave32_reduce(ru[wave], lane, ua1);
        if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 1] * 512 + row] = silu_f(gv1) * uv1;
    }
    if (nt > 2) {
        float gv2 = wave32_reduce(rg[wave], lane, ga2);
        float uv2 = wave32_reduce(ru[wave], lane, ua2);
        if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 2] * 512 + row] = silu_f(gv2) * uv2;
    }
    if (nt > 3) {
        float gv3 = wave32_reduce(rg[wave], lane, ga3);
        float uv3 = wave32_reduce(ru[wave], lane, ua3);
        if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 3] * 512 + row] = silu_f(gv3) * uv3;
    }
}

// ----------------------------------------------------------------------------
// 12b. Top-2 Logit Margin Argmax for Adaptive MTP (100% Bit-Exact Lossless!)
//      Returns out[0] = top1_id, out[1] = as_int(top1_val - top2_val) (8B readback!)
// ----------------------------------------------------------------------------
__kernel void argmax_top2_stage1(
    __global const float* logits,
    __global float* part_v1,
    __global int*   part_i1,
    __global float* part_v2,
    const int V)
{
    const int gid  = get_group_id(0);
    const int lid  = get_local_id(0);
    const int n_wg = get_num_groups(0);
    float b1 = -1e30f, b2 = -1e30f;
    int   i1 = 0;
    for (int i = gid * 256 + lid; i < V; i += n_wg * 256) {
        float v = logits[i];
        if (v > b1)      { b2 = b1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; }
    }
    __local float lv1[256], lv2[256];
    __local int   li1[256];
    lv1[lid] = b1; li1[lid] = i1; lv2[lid] = b2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float av1 = lv1[lid], av2 = lv2[lid]; int ai1 = li1[lid];
            float bv1 = lv1[lid + s], bv2 = lv2[lid + s]; int bi1 = li1[lid + s];
            if (bv1 > av1) {
                lv1[lid] = bv1; li1[lid] = bi1;
                lv2[lid] = fmax(av1, bv2);
            } else {
                lv2[lid] = fmax(av2, bv1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { part_v1[gid] = lv1[0]; part_i1[gid] = li1[0]; part_v2[gid] = lv2[0]; }
}

__kernel void argmax_top2_stage2(
    __global const float* part_v1,
    __global const int*   part_i1,
    __global const float* part_v2,
    __global int* out_pair,
    const int n_parts)
{
    const int lid = get_local_id(0);
    __local float lv1[256], lv2[256];
    __local int   li1[256];
    lv1[lid] = (lid < n_parts) ? part_v1[lid] : -1e30f;
    li1[lid] = (lid < n_parts) ? part_i1[lid] : 0;
    lv2[lid] = (lid < n_parts) ? part_v2[lid] : -1e30f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float av1 = lv1[lid], av2 = lv2[lid]; int ai1 = li1[lid];
            float bv1 = lv1[lid + s], bv2 = lv2[lid + s]; int bi1 = li1[lid + s];
            if (bv1 > av1) {
                lv1[lid] = bv1; li1[lid] = bi1;
                lv2[lid] = fmax(av1, bv2);
            } else {
                lv2[lid] = fmax(av2, bv1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_pair[0] = li1[0];
        out_pair[1] = as_int(lv1[0] - lv2[0]);
    }
}

// ----------------------------------------------------------------------------
// 13. GPU-Indirect 1-Pass Adaptive Threshold Active Neuron Compaction
// ----------------------------------------------------------------------------
__kernel void moe_v8_topk_select(
    __global const float* h_mid_batch,
    __global const int* meta,
    __global int* act_idx,
    __global float* act_val,
    __global int* act_cnt,
    const int sparse_k)
{
    const int e = get_group_id(0);
    if (e >= meta[416]) return;

    const int lid  = get_local_id(0);
    const int base = e * 512;
    const float ew = as_float(meta[64 + e]);

    float v0 = h_mid_batch[base + lid];
    float v1 = h_mid_batch[base + lid + 256];

    if (sparse_k >= 512) {
        act_idx[base + lid]       = lid;
        act_val[base + lid]       = v0 * ew;
        act_idx[base + lid + 256] = lid + 256;
        act_val[base + lid + 256] = v1 * ew;
        if (lid == 0) act_cnt[e] = 512;
        return;
    }

    __local float red[256];
    __local int   cnt_s;
    float a0 = fabs(v0), a1 = fabs(v1);
    red[lid] = a0 + a1;
    if (lid == 0) cnt_s = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float mean_abs = red[0] * (1.0f / 512.0f);
    float ratio = (sparse_k <= 200) ? 0.85f : 0.58f;
    float thresh = mean_abs * ratio;

    if (a0 >= thresh) {
        int pos = atomic_inc(&cnt_s);
        act_idx[base + pos] = lid;
        act_val[base + pos] = v0 * ew;
    }
    if (a1 >= thresh) {
        int pos = atomic_inc(&cnt_s);
        act_idx[base + pos] = lid + 256;
        act_val[base + pos] = v1 * ew;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) act_cnt[e] = cnt_s;
}

// ----------------------------------------------------------------------------
// 14. GPU-Indirect 6-Neuron LDS-Burst Sparse W_down (2x FEWER BARRIERS!)
// ----------------------------------------------------------------------------
__kernel void moe_v8_down_sparse_batch(
    __global const uchar* pool,
    __global const uchar* cb512,
    __global const int* meta,
    __global const int* act_idx,
    __global const float* act_val,
    __global const int* act_cnt,
    __global float* moe_rot_parts)
{
    const int gid = get_group_id(0);
    const int j   = gid >> 3;
    if (j >= meta[416]) return;

    const int b   = gid & 7;
    const int lid = get_local_id(0);

    __local float cb_f32[4096];
    for (int i = lid; i < 4096; i += 256) cb_f32[i] = (float)cb512[i];

    const int cnt   = act_cnt[j];
    const int abase = j * 512;
    __local int   s_idx[512];
    __local float s_val[512];
    for (int a = lid; a < cnt; a += 256) {
        s_idx[a] = act_idx[abase + a];
        s_val[a] = act_val[abase + a];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const ulong exp_down = (ulong)meta[j] * 860160ul + 573440ul + (ulong)b * 70ul;
    const int g       = lid >> 3;
    const int k       = lid & 7;
    const int hi_byte = g >> 3;
    const int hi_bit  = g & 7;
    const uint k_shl  = (uint)(31 - k);
    const uint k_mask = 1u << k;

    const int b_ni  = (lid < 70) ? 0 : ((lid < 140) ? 1 : 2);
    const int b_off = lid - b_ni * 70;

    // 6-neuron burst = 420 bytes (only 2 coalesced loads/thread -> 2x FEWER BARRIERS!)
    __local uchar blk_lds[6][72];
    float acc = 0.0f;

    for (int a0 = 0; a0 < cnt; a0 += 6) {
        const int n_cur = min(6, cnt - a0);
        if (lid < 210) {
            if (b_ni < n_cur) {
                int r0 = s_idx[a0 + b_ni];
                blk_lds[b_ni][b_off] = pool[exp_down + (ulong)r0 * 560ul + (ulong)b_off];
            }
            if (b_ni + 3 < n_cur) {
                int r1 = s_idx[a0 + b_ni + 3];
                blk_lds[b_ni + 3][b_off] = pool[exp_down + (ulong)r1 * 560ul + (ulong)b_off];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int t = 0; t < 6; ++t) {
            if (t < n_cur) {
                __local const uchar* bp = blk_lds[t];
                float d  = vload_half(0, (__local const half*)bp) * 0.03125f;
                uint sb  = (uint)bp[2 + g];
                int idx  = (int)bp[34 + g] | (((bp[66 + hi_byte] >> hi_bit) & 1) << 8);
                uint sgn = (sb & k_mask) << k_shl;
                float wv = as_float(as_uint(cb_f32[(idx << 3) + k]) ^ sgn);
                acc      = fma(s_val[a0 + t] * d, wv, acc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    moe_rot_parts[(ulong)j * 2048ul + (ulong)(b * 256 + lid)] = acc;
}
)CL";

static const char* QWEN4_HYDRA_CL_V12_PART8 = R"CL(
// ----------------------------------------------------------------------------
// 14b. HYDRA v12 (3.25 bpw = Sign8+VQ512 + 1-Bit Residual Sign, 104 B/block)
//      Fuses (d*cb + +-r) ONCE into wgl/wgh -> 0 extra ops per token in batch!
// ----------------------------------------------------------------------------
__kernel void moe_v12_gate_up_batch(
    __global const uchar* pool,
    __global const uchar* cb512,
    __global const int* meta,
    __global const float* x_rot_batch,
    __global float* h_mid_batch)
{
    const int n_u_t1 = meta[417];
    const int wg_row0 = get_group_id(0) * 8;
    if (wg_row0 >= n_u_t1 * 512) return;

    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;

    __local float cb_f32[4096];
    for (int i = lid; i < 4096; i += 256) cb_f32[i] = (float)cb512[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int g_row = wg_row0 + wave;
    if (g_row >= n_u_t1 * 512) return;

    const int u_idx = g_row >> 9;
    const int row   = g_row & 511;
    const int nt    = meta[128 + u_idx];
    const int t0    = meta[160 + u_idx * 4 + 0];
    const int t1    = (nt > 1) ? meta[160 + u_idx * 4 + 1] : t0;
    const int t2    = (nt > 2) ? meta[160 + u_idx * 4 + 2] : t0;
    const int t3    = (nt > 3) ? meta[160 + u_idx * 4 + 3] : t0;

    const ulong slot_off = (ulong)meta[96 + u_idx] * 1277952ul;
    __global const uchar* gp = pool + slot_off + (ulong)row * 832ul;
    __global const uchar* up = gp + 425984ul;

    __global const float4* xp0 = (__global const float4*)(x_rot_batch + (ulong)t0 * 2048ul);
    __global const float4* xp1 = (__global const float4*)(x_rot_batch + (ulong)t1 * 2048ul);
    __global const float4* xp2 = (__global const float4*)(x_rot_batch + (ulong)t2 * 2048ul);
    __global const float4* xp3 = (__global const float4*)(x_rot_batch + (ulong)t3 * 2048ul);
    __local const float4* cb4  = (__local const float4*)cb_f32;

    const int hi_byte = lane >> 3;
    const int hi_bit  = lane & 7;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;

    for (int b = 0; b < 8; ++b) {
        __global const uchar* gb = gp + b * 104;
        __global const uchar* ub = up + b * 104;
        const int x4i = b * 64 + lane * 2;

        float dg  = vload_half(0, (__global const half*)gb) * 0.03125f;
        float rg  = vload_half(1, (__global const half*)gb);
        uint  sg  = (uint)gb[4 + lane];
        int   ig  = (int)gb[36 + lane] | (((gb[68 + hi_byte] >> hi_bit) & 1) << 8);
        uint  rsg = (uint)gb[72 + lane];
        uint4 mgl  = (uint4)((sg  & 1u) << 31, (sg  & 2u) << 30, (sg  & 4u) << 29, (sg  & 8u) << 28);
        uint4 mgh  = (uint4)((sg  & 16u) << 27, (sg & 32u) << 26, (sg & 64u) << 25, (sg & 128u) << 24);
        uint4 mrgl = (uint4)((rsg & 1u) << 31, (rsg & 2u) << 30, (rsg & 4u) << 29, (rsg & 8u) << 28);
        uint4 mrgh = (uint4)((rsg & 16u) << 27, (rsg & 32u) << 26, (rsg & 64u) << 25, (rsg & 128u) << 24);
        uint4 rg_u = as_uint4((float4)(rg));
        float4 wgl = fma(as_float4(as_uint4(cb4[ig * 2 + 0]) ^ mgl), (float4)(dg), as_float4(rg_u ^ mrgl));
        float4 wgh = fma(as_float4(as_uint4(cb4[ig * 2 + 1]) ^ mgh), (float4)(dg), as_float4(rg_u ^ mrgh));

        float du  = vload_half(0, (__global const half*)ub) * 0.03125f;
        float ru_ = vload_half(1, (__global const half*)ub);
        uint  su  = (uint)ub[4 + lane];
        int   iu  = (int)ub[36 + lane] | (((ub[68 + hi_byte] >> hi_bit) & 1) << 8);
        uint  rsu = (uint)ub[72 + lane];
        uint4 mul  = (uint4)((su  & 1u) << 31, (su  & 2u) << 30, (su  & 4u) << 29, (su  & 8u) << 28);
        uint4 muh  = (uint4)((su  & 16u) << 27, (su & 32u) << 26, (su & 64u) << 25, (su & 128u) << 24);
        uint4 mrul = (uint4)((rsu & 1u) << 31, (rsu & 2u) << 30, (rsu & 4u) << 29, (rsu & 8u) << 28);
        uint4 mruh = (uint4)((rsu & 16u) << 27, (rsu & 32u) << 26, (rsu & 64u) << 25, (rsu & 128u) << 24);
        uint4 ru_u = as_uint4((float4)(ru_));
        float4 wul = fma(as_float4(as_uint4(cb4[iu * 2 + 0]) ^ mul), (float4)(du), as_float4(ru_u ^ mrul));
        float4 wuh = fma(as_float4(as_uint4(cb4[iu * 2 + 1]) ^ muh), (float4)(du), as_float4(ru_u ^ mruh));

        float4 x0l = xp0[x4i + 0], x0h = xp0[x4i + 1];
        ga0 += dot(wgl, x0l) + dot(wgh, x0h);
        ua0 += dot(wul, x0l) + dot(wuh, x0h);

        if (nt > 1) {
            float4 x1l = xp1[x4i + 0], x1h = xp1[x4i + 1];
            ga1 += dot(wgl, x1l) + dot(wgh, x1h);
            ua1 += dot(wul, x1l) + dot(wuh, x1h);
        }
        if (nt > 2) {
            float4 x2l = xp2[x4i + 0], x2h = xp2[x4i + 1];
            ga2 += dot(wgl, x2l) + dot(wgh, x2h);
            ua2 += dot(wul, x2l) + dot(wuh, x2h);
        }
        if (nt > 3) {
            float4 x3l = xp3[x4i + 0], x3h = xp3[x4i + 1];
            ga3 += dot(wgl, x3l) + dot(wgh, x3h);
            ua3 += dot(wul, x3l) + dot(wuh, x3h);
        }
    }

    __local float rg[8][32];
    __local float ru[8][32];
    float gv0 = wave32_reduce(rg[wave], lane, ga0);
    float uv0 = wave32_reduce(ru[wave], lane, ua0);
    if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 0] * 512 + row] = silu_f(gv0) * uv0;
    if (nt > 1) {
        float gv1 = wave32_reduce(rg[wave], lane, ga1);
        float uv1 = wave32_reduce(ru[wave], lane, ua1);
        if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 1] * 512 + row] = silu_f(gv1) * uv1;
    }
    if (nt > 2) {
        float gv2 = wave32_reduce(rg[wave], lane, ga2);
        float uv2 = wave32_reduce(ru[wave], lane, ua2);
        if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 2] * 512 + row] = silu_f(gv2) * uv2;
    }
    if (nt > 3) {
        float gv3 = wave32_reduce(rg[wave], lane, ga3);
        float uv3 = wave32_reduce(ru[wave], lane, ua3);
        if (lane == 0) h_mid_batch[meta[288 + u_idx * 4 + 3] * 512 + row] = silu_f(gv3) * uv3;
    }
}

// ----------------------------------------------------------------------------
// 14c. HYDRA v12 4-Neuron LDS-Burst Sparse W_down (416 B burst = 2 loads/thread!)
// ----------------------------------------------------------------------------
__kernel void moe_v12_down_sparse_batch(
    __global const uchar* pool,
    __global const uchar* cb512,
    __global const int* meta,
    __global const int* act_idx,
    __global const float* act_val,
    __global const int* act_cnt,
    __global float* moe_rot_parts)
{
    const int gid = get_group_id(0);
    const int j   = gid >> 3;
    if (j >= meta[416]) return;

    const int b   = gid & 7;
    const int lid = get_local_id(0);

    __local float cb_f32[4096];
    for (int i = lid; i < 4096; i += 256) cb_f32[i] = (float)cb512[i];

    const int cnt   = act_cnt[j];
    const int abase = j * 512;
    __local int   s_idx[512];
    __local float s_val[512];
    for (int a = lid; a < cnt; a += 256) {
        s_idx[a] = act_idx[abase + a];
        s_val[a] = act_val[abase + a];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const ulong exp_down = (ulong)meta[j] * 1277952ul + 851968ul + (ulong)b * 104ul;
    const int g       = lid >> 3;
    const int k       = lid & 7;
    const int hi_byte = g >> 3;
    const int hi_bit  = g & 7;
    const uint k_shl  = (uint)(31 - k);
    const uint k_mask = 1u << k;

    const int b_ni  = (lid < 104) ? 0 : 1;
    const int b_off = lid - b_ni * 104;

    __local uchar blk_lds[4][104];
    float acc = 0.0f;

    for (int a0 = 0; a0 < cnt; a0 += 4) {
        const int n_cur = min(4, cnt - a0);
        if (lid < 208) {
            if (b_ni < n_cur) {
                int r0 = s_idx[a0 + b_ni];
                blk_lds[b_ni][b_off] = pool[exp_down + (ulong)r0 * 832ul + (ulong)b_off];
            }
            if (b_ni + 2 < n_cur) {
                int r1 = s_idx[a0 + b_ni + 2];
                blk_lds[b_ni + 2][b_off] = pool[exp_down + (ulong)r1 * 832ul + (ulong)b_off];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_cur) {
                __local const uchar* bp = blk_lds[t];
                float d  = vload_half(0, (__local const half*)bp) * 0.03125f;
                float r  = vload_half(1, (__local const half*)bp);
                uint sb  = (uint)bp[4 + g];
                int idx  = (int)bp[36 + g] | (((bp[68 + hi_byte] >> hi_bit) & 1) << 8);
                uint rsb = (uint)bp[72 + g];
                float wv = fma(as_float(as_uint(cb_f32[(idx << 3) + k]) ^ ((sb & k_mask) << k_shl)), d,
                               as_float(as_uint(r) ^ ((rsb & k_mask) << k_shl)));
                acc      = fma(s_val[a0 + t], wv, acc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    moe_rot_parts[(ulong)j * 2048ul + (ulong)(b * 256 + lid)] = acc;
}
)CL";

static const char* QWEN4_HYDRA_CL_V8_PART6 = R"CL(
// ----------------------------------------------------------------------------
// 15. Split-SoA Q4_0 Batched GEMM with Tiled 32KB-Safe LDS X-Caching (ANY B<=4, ANY K!)
//     Tiles K in 2048-float chunks -> B*2048*4 <= 32 KB (100% fits RDNA1 32KB LDS for B=3,4!)
// ----------------------------------------------------------------------------
__kernel void gemm_q4_soa_batch_lds(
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
    const bool h0  = (row0 < M);
    const bool h1  = (row0 + 1 < M);

    const int K4       = K >> 2;
    const int n_blocks = K >> 5;
    const int blk_lane = lane >> 2;
    const int sub_lane = lane & 3;
    const ulong row_q4 = (ulong)(K >> 3);
    const ulong row_nb = (ulong)n_blocks;

    __global const float4* X4 = (__global const float4*)X;
    __local float4* xl4       = (__local float4*)x_lds;
    __global const uchar4* q0 = h0 ? (((__global const uchar4*)W_buf) + (ulong)row0 * row_q4) : ((__global const uchar4*)W_buf);
    __global const uchar4* q1 = h1 ? (q0 + row_q4) : q0;
    __global const half*   d0 = h0 ? (((__global const half*)(W_buf + d_byte_off)) + (ulong)row0 * row_nb) : ((__global const half*)(W_buf + d_byte_off));
    __global const half*   d1 = h1 ? (d0 + row_nb) : d0;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const float4 v8 = (float4)(8.0f);

    // Tile K in chunks of tile_k = min(K, 2048) (<= 512 float4/token -> <= 32KB LDS even at B=4, K=4096!)
    const int tile_k  = (K > 2048 && B > 2) ? 2048 : K;
    const int tile_k4 = tile_k >> 2;
    const int tile_nb = tile_k >> 5;

    for (int k0_b = 0; k0_b < n_blocks; k0_b += tile_nb) {
        const int k0_4 = k0_b << 3;
        for (int u = 0; u < B; ++u) {
            for (int i = lid; i < tile_k4; i += 256) {
                xl4[u * tile_k4 + i] = X4[u * K4 + k0_4 + i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (h0) {
            for (int lb = blk_lane; lb < tile_nb; lb += 8) {
                int b     = k0_b + lb;
                int qidx  = (b << 2) + sub_lane;
                int xlo_i = (lb << 3) + sub_lane;
                int xhi_i = xlo_i + 4;

                float4 x0_l = xl4[xlo_i], x0_h = xl4[xhi_i];
                uchar4 c0 = q0[qidx];
                float  s0 = vload_half(b, d0);
                float4 w0l = convert_float4(c0 & (uchar4)0x0F) - v8;
                float4 w0h = convert_float4(c0 >> 4)           - v8;
                a0_0 = fma(s0, dot(w0l, x0_l) + dot(w0h, x0_h), a0_0);

                float s1; float4 w1l, w1h;
                if (h1) {
                    uchar4 c1 = q1[qidx]; s1 = vload_half(b, d1);
                    w1l = convert_float4(c1 & (uchar4)0x0F) - v8;
                    w1h = convert_float4(c1 >> 4)           - v8;
                    a1_0 = fma(s1, dot(w1l, x0_l) + dot(w1h, x0_h), a1_0);
                }
                if (B > 1) {
                    float4 x1_l = xl4[1 * tile_k4 + xlo_i], x1_h = xl4[1 * tile_k4 + xhi_i];
                    a0_1 = fma(s0, dot(w0l, x1_l) + dot(w0h, x1_h), a0_1);
                    if (h1) a1_1 = fma(s1, dot(w1l, x1_l) + dot(w1h, x1_h), a1_1);
                }
                if (B > 2) {
                    float4 x2_l = xl4[2 * tile_k4 + xlo_i], x2_h = xl4[2 * tile_k4 + xhi_i];
                    a0_2 = fma(s0, dot(w0l, x2_l) + dot(w0h, x2_h), a0_2);
                    if (h1) a1_2 = fma(s1, dot(w1l, x2_l) + dot(w1h, x2_h), a1_2);
                }
                if (B > 3) {
                    float4 x3_l = xl4[3 * tile_k4 + xlo_i], x3_h = xl4[3 * tile_k4 + xhi_i];
                    a0_3 = fma(s0, dot(w0l, x3_l) + dot(w0h, x3_h), a0_3);
                    if (h1) a1_3 = fma(s1, dot(w1l, x3_l) + dot(w1h, x3_h), a1_3);
                }
            }
        }
        if (k0_b + tile_nb < n_blocks) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (!h0) return;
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

// ----------------------------------------------------------------------------
// 16a. ULTRA-FAST 1-Barrier Wave32 1-WG-Per-Row (256 threads) Q4_0 Batched GEMM!
//      Replaces 8*B tree-reduction barriers with 1 SINGLE barrier across all B tokens!
// ----------------------------------------------------------------------------
__kernel void gemm_q4_soa_1wg_row(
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
    const int row = get_group_id(0);
    if (row >= M) return;
    const int lid      = get_local_id(0);
    const int wave     = lid >> 5;
    const int lane     = lid & 31;
    const int n_blocks = K >> 5;
    const int blk_lane = lid >> 2;
    const int sub_lane = lid & 3;
    const int K4       = K >> 2;

    __global const uchar4* q0 = ((__global const uchar4*)W_buf) + (ulong)row * (ulong)(K >> 3);
    __global const half*   d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * (ulong)n_blocks;
    __global const float4* X4 = (__global const float4*)X;
    const float4 v8 = (float4)(8.0f);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = blk_lane; b < n_blocks; b += 64) {
        int qidx  = (b << 2) + sub_lane;
        int xlo_i = (b << 3) + sub_lane;
        int xhi_i = xlo_i + 4;
        uchar4 c0 = q0[qidx];
        float  sc = vload_half(b, d0);
        float4 wl = convert_float4(c0 & (uchar4)0x0F) - v8;
        float4 wh = convert_float4(c0 >> 4)           - v8;

        acc0 = fma(sc, dot(wl, X4[0 * K4 + xlo_i]) + dot(wh, X4[0 * K4 + xhi_i]), acc0);
        if (B > 1) acc1 = fma(sc, dot(wl, X4[1 * K4 + xlo_i]) + dot(wh, X4[1 * K4 + xhi_i]), acc1);
        if (B > 2) acc2 = fma(sc, dot(wl, X4[2 * K4 + xlo_i]) + dot(wh, X4[2 * K4 + xhi_i]), acc2);
        if (B > 3) acc3 = fma(sc, dot(wl, X4[3 * K4 + xlo_i]) + dot(wh, X4[3 * K4 + xhi_i]), acc3);
    }

    __local float wred[8][32];
    __local float wsum[4][8];
    float s0 = wave32_reduce(wred[wave], lane, acc0);
    if (lane == 0) wsum[0][wave] = s0;
    if (B > 1) { float s1 = wave32_reduce(wred[wave], lane, acc1); if (lane == 0) wsum[1][wave] = s1; }
    if (B > 2) { float s2 = wave32_reduce(wred[wave], lane, acc2); if (lane == 0) wsum[2][wave] = s2; }
    if (B > 3) { float s3 = wave32_reduce(wred[wave], lane, acc3); if (lane == 0) wsum[3][wave] = s3; }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < B) {
        float tot = (wsum[lid][0] + wsum[lid][1] + wsum[lid][2] + wsum[lid][3]) +
                    (wsum[lid][4] + wsum[lid][5] + wsum[lid][6] + wsum[lid][7]);
        if (add_to_y) Y[lid * M + row] += tot * out_scale;
        else          Y[lid * M + row]  = tot * out_scale;
    }
}

// ----------------------------------------------------------------------------
// 16b. Split-SoA Q4_0 Batched GEMM fallback (Large B*K > 12288 and M > 512)
// ----------------------------------------------------------------------------
__kernel void gemm_q4_soa_batch(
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
    const int row  = get_group_id(0) * 4 + wave;
    if (row >= M) return;

    const int n_blocks = K >> 5;
    const int blk_lane = lane >> 2;
    const int sub_lane = lane & 3;
    const int K4 = K >> 2;

    __global const uchar4* q0 = ((__global const uchar4*)W_buf) + (ulong)row * (ulong)(K >> 3);
    __global const half*   d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * (ulong)n_blocks;
    __global const float4* X4 = (__global const float4*)X;
    const float4 v8 = (float4)(8.0f);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = blk_lane; b < n_blocks; b += 8) {
        int qidx  = (b << 2) + sub_lane;
        int xlo_i = (b << 3) + sub_lane;
        int xhi_i = xlo_i + 4;
        uchar4 c0 = q0[qidx];
        float  sc = vload_half(b, d0);
        float4 wl = convert_float4(c0 & (uchar4)0x0F) - v8;
        float4 wh = convert_float4(c0 >> 4)           - v8;

        acc0 = fma(sc, dot(wl, X4[0 * K4 + xlo_i]) + dot(wh, X4[0 * K4 + xhi_i]), acc0);
        if (B > 1) acc1 = fma(sc, dot(wl, X4[1 * K4 + xlo_i]) + dot(wh, X4[1 * K4 + xhi_i]), acc1);
        if (B > 2) acc2 = fma(sc, dot(wl, X4[2 * K4 + xlo_i]) + dot(wh, X4[2 * K4 + xhi_i]), acc2);
        if (B > 3) acc3 = fma(sc, dot(wl, X4[3 * K4 + xlo_i]) + dot(wh, X4[3 * K4 + xhi_i]), acc3);
    }

    __local float red[4][32];
    float s0 = wave32_reduce(red[wave], lane, acc0);
    if (lane == 0) { if (add_to_y) Y[0 * M + row] += s0 * out_scale; else Y[0 * M + row] = s0 * out_scale; }
    if (B > 1) { float s1 = wave32_reduce(red[wave], lane, acc1); if (lane == 0) { if (add_to_y) Y[1 * M + row] += s1 * out_scale; else Y[1 * M + row] = s1 * out_scale; } }
    if (B > 2) { float s2 = wave32_reduce(red[wave], lane, acc2); if (lane == 0) { if (add_to_y) Y[2 * M + row] += s2 * out_scale; else Y[2 * M + row] = s2 * out_scale; } }
    if (B > 3) { float s3 = wave32_reduce(red[wave], lane, acc3); if (lane == 0) { if (add_to_y) Y[3 * M + row] += s3 * out_scale; else Y[3 * M + row] = s3 * out_scale; } }
}

// ----------------------------------------------------------------------------
// 17. FUSED HC-UP + SILU(LO) + SIGMOID-GATE + STREAM-MEAN (Replaces 3 kernels!)
// ----------------------------------------------------------------------------
__kernel void hc_up_gate_mean_q4_fused(
    __global const uchar* W_up_q4,
    const ulong d_byte_off,
    __global const float* lo_inj,
    __global const float* xn,
    __global float* mixed,
    const int down_M,
    const int B)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int d    = get_group_id(0) * 8 + wave;

    __local float lo_lds[4][256];
    for (int u = 0; u < B; ++u) {
        lo_lds[u][lid] = silu_f(lo_inj[u * down_M + lid]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d >= 2048) return;

    const int b        = lane >> 2;
    const int sub_lane = lane & 3;
    const int qidx     = lane;
    const int xlo_i    = (b << 3) + sub_lane;
    const int xhi_i    = xlo_i + 4;
    const float4 v8    = (float4)(8.0f);

    __global const uchar4* qs_base = (__global const uchar4*)W_up_q4;
    __global const half*   ds_base = (__global const half*)(W_up_q4 + d_byte_off);
    __local float red[8][32];

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int s = 0; s < 4; ++s) {
        int row = s * 2048 + d;
        uchar4 c  = qs_base[(ulong)row * 32ul + (ulong)qidx];
        float  sc = vload_half(b, ds_base + (ulong)row * 8ul);
        float4 wl = convert_float4(c & (uchar4)0x0F) - v8;
        float4 wh = convert_float4(c >> 4)           - v8;

        __local const float4* l0 = (__local const float4*)lo_lds[0];
        float g0 = wave32_reduce(red[wave], lane, sc * (dot(wl, l0[xlo_i]) + dot(wh, l0[xhi_i])));
        if (lane == 0) m0 = fma(xn[(0 * 4 + s) * 2048 + d], sigmoid_f(g0), m0);

        if (B > 1) {
            __local const float4* l1 = (__local const float4*)lo_lds[1];
            float g1 = wave32_reduce(red[wave], lane, sc * (dot(wl, l1[xlo_i]) + dot(wh, l1[xhi_i])));
            if (lane == 0) m1 = fma(xn[(1 * 4 + s) * 2048 + d], sigmoid_f(g1), m1);
        }
        if (B > 2) {
            __local const float4* l2 = (__local const float4*)lo_lds[2];
            float g2 = wave32_reduce(red[wave], lane, sc * (dot(wl, l2[xlo_i]) + dot(wh, l2[xhi_i])));
            if (lane == 0) m2 = fma(xn[(2 * 4 + s) * 2048 + d], sigmoid_f(g2), m2);
        }
        if (B > 3) {
            __local const float4* l3 = (__local const float4*)lo_lds[3];
            float g3 = wave32_reduce(red[wave], lane, sc * (dot(wl, l3[xlo_i]) + dot(wh, l3[xhi_i])));
            if (lane == 0) m3 = fma(xn[(3 * 4 + s) * 2048 + d], sigmoid_f(g3), m3);
        }
    }

    if (lane == 0) {
        mixed[0 * 2048 + d] = 0.25f * m0;
        if (B > 1) mixed[1 * 2048 + d] = 0.25f * m1;
        if (B > 2) mixed[2 * 2048 + d] = 0.25f * m2;
        if (B > 3) mixed[3 * 2048 + d] = 0.25f * m3;
    }
}
)CL";

static const char* QWEN4_HYDRA_CL_V8_PART7 = R"CL(
// ----------------------------------------------------------------------------
// 18. FP16 GQA KV-Cache Kernels (2x Context Window = 8192 in SAME VRAM + 2x BW!)
// ----------------------------------------------------------------------------
__kernel void gqa_qknorm_imrope_kvwrite_batch_f16(
    __global const float* q_full,
    __global const float* k_raw,
    __global const float* v_raw,
    __global const float* q_norm_w,
    __global const float* k_norm_w,
    __global float* q_out,
    __global half* k_cache,
    __global half* v_cache,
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
        ulong idx = (ulong)pos * 512ul + (ulong)h * 256ul + (ulong)i;
        vstore_half(out_v, idx, k_cache);
        vstore_half(v_raw[u * 512 + h * 256 + i], idx, v_cache);
    } else {
        q_out[u * 4096 + h * 256 + i] = out_v;
    }
}

__kernel void gqa_attn_sigmoid_gate_batch_f16(
    __global const float* q_out,
    __global const float* q_full,
    __global const half* k_cache,
    __global const half* v_cache,
    __global float* attn_out,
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
        red[i] = q_i * vload_half(kv_off + (ulong)i, k_cache);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = 128; st > 0; st >>= 1) { if (i < st) red[i] += red[i + st]; barrier(CLK_LOCAL_MEM_FENCE); }
        float score = red[0] * scale;
        float m_new = fmax(m_max, score);
        float alpha = exp(m_max - m_new);
        float p     = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        acc_v = acc_v * alpha + p * vload_half(kv_off + (ulong)i, v_cache);
        m_max = m_new;
    }

    float val = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
    float g = sigmoid_f(q_full[u * 8192 + hq * 512 + 256 + i]);
    attn_out[u * 4096 + hq * 256 + i] = val * g;
}

// ----------------------------------------------------------------------------
// 19. HYDRA v13 Q8-Key / Q4-Value Quantized GQA KV-Cache (32K Context in 3.09 GiB VRAM!)
//     K layout per token: 544 B = char k_q[2][256] (512B) + half k_s[2][8] (32B)
//     V layout per token: 288 B = uchar v_q[2][128] (256B, nibbles) + half v_s[2][8] (32B)
//     1-Barrier Double-Buffered Wave32 Flash-GQA (~8x fewer barriers + 2.46x less BW!)
// ----------------------------------------------------------------------------
__kernel void gqa_qknorm_imrope_kvwrite_batch_q84(
    __global const float* q_full,
    __global const float* k_raw,
    __global const float* v_raw,
    __global const float* q_norm_w,
    __global const float* k_norm_w,
    __global float* q_out,
    __global uchar* k_cache,
    __global uchar* v_cache,
    const int start_pos,
    const float eps)
{
    const int wg_all = get_group_id(0);
    const int u  = wg_all / 18;
    const int wg = wg_all - u * 18;
    const int i  = get_local_id(0);
    const int wave = i >> 5;
    const int lane = i & 31;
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

    if (!is_k) {
        q_out[u * 4096 + h * 256 + i] = out_v;
        return;
    }

    // 1) Quantize K head (256 floats -> 8 groups x 32) to symmetric Q8_0 (544 B/tok)
    volatile __local float rmax[8][32];
    volatile __local float* rm = rmax[wave];
    rm[lane] = fabs(out_v);
    if (lane < 16) rm[lane] = fmax(rm[lane], rm[lane + 16]);
    if (lane < 8)  rm[lane] = fmax(rm[lane], rm[lane + 8]);
    if (lane < 4)  rm[lane] = fmax(rm[lane], rm[lane + 4]);
    if (lane < 2)  rm[lane] = fmax(rm[lane], rm[lane + 2]);
    if (lane == 0) rm[0] = fmax(rm[0], rm[1]);
    float amax_k = rm[0];
    float sk = (amax_k > 0.0f) ? (amax_k * (1.0f / 127.0f)) : 0.0f;
    float ik = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
    int qk = clamp((int)rint(out_v * ik), -127, 127);

    const ulong k_base = (ulong)pos * 544ul;
    k_cache[k_base + (ulong)(h * 256 + i)] = (uchar)(char)qk;
    if (lane == 0) vstore_half(sk, h * 8 + wave, (__global half*)(k_cache + k_base + 512ul));

    // 2) Quantize V head (256 floats -> 8 groups x 32) to symmetric Q4_0 (288 B/tok)
    float vv = v_raw[u * 512 + h * 256 + i];
    rm[lane] = fabs(vv);
    if (lane < 16) rm[lane] = fmax(rm[lane], rm[lane + 16]);
    if (lane < 8)  rm[lane] = fmax(rm[lane], rm[lane + 8]);
    if (lane < 4)  rm[lane] = fmax(rm[lane], rm[lane + 4]);
    if (lane < 2)  rm[lane] = fmax(rm[lane], rm[lane + 2]);
    if (lane == 0) rm[0] = fmax(rm[0], rm[1]);
    float amax_v = rm[0];
    float sv = (amax_v > 0.0f) ? (amax_v * (1.0f / 7.0f)) : 0.0f;
    float iv = (amax_v > 0.0f) ? (7.0f / amax_v) : 0.0f;
    int qv = clamp((int)rint(vv * iv) + 8, 1, 15);

    __local uchar qv_lds[8][32];
    qv_lds[wave][lane] = (uchar)qv;
    barrier(CLK_LOCAL_MEM_FENCE);

    const ulong v_base = (ulong)pos * 288ul;
    if (lane < 16) {
        v_cache[v_base + (ulong)(h * 128 + wave * 16 + lane)] = (uchar)(qv_lds[wave][lane] | (qv_lds[wave][lane + 16] << 4));
    }
    if (lane == 0) vstore_half(sv, h * 8 + wave, (__global half*)(v_cache + v_base + 256ul));
}

__kernel void gqa_attn_sigmoid_gate_batch_q84(
    __global const float* q_out,
    __global const float* q_full,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* attn_out,
    const int start_pos)
{
    const int wg  = get_group_id(0);
    const int u   = wg >> 4;
    const int hq  = wg & 15;
    const int hkv = hq >> 3;
    const int i   = get_local_id(0);
    const int wave = i >> 5;
    const int lane = i & 31;
    const float q_i = q_out[u * 4096 + hq * 256 + i];
    const int seq_len = start_pos + u + 1;
    const float scale = 0.0625f;
    const int s_idx = hkv * 8 + wave;
    const int k_off_i = hkv * 256 + i;
    const int v_off_i = hkv * 128 + wave * 16 + (lane & 15);
    const bool v_hi = (lane >= 16);

    __local float red[8][32];
    __local float wsum[2][8];
    float m_max = -1e30f, l_sum = 0.0f, acc_v = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const ulong k_base = (ulong)t * 544ul;
        float sk = vload_half(s_idx, (__global const half*)(k_cache + k_base + 512ul));
        float ki = (float)((char)k_cache[k_base + (ulong)k_off_i]) * sk;

        float ws = wave32_reduce(red[wave], lane, q_i * ki);
        const int db = t & 1;
        if (lane == 0) wsum[db][wave] = ws;
        barrier(CLK_LOCAL_MEM_FENCE);

        float score = ((wsum[db][0] + wsum[db][1] + wsum[db][2] + wsum[db][3]) +
                       (wsum[db][4] + wsum[db][5] + wsum[db][6] + wsum[db][7])) * scale;
        float m_new = fmax(m_max, score);
        float alpha = exp(m_max - m_new);
        float p     = exp(score - m_new);
        l_sum = l_sum * alpha + p;

        const ulong v_base = (ulong)t * 288ul;
        float sv = vload_half(s_idx, (__global const half*)(v_cache + v_base + 256ul));
        uchar vp = v_cache[v_base + (ulong)v_off_i];
        int qv = v_hi ? (int)(vp >> 4) : (int)(vp & 0x0Fu);
        acc_v = fma(p, (float)(qv - 8) * sv, acc_v * alpha);
        m_max = m_new;
    }

    float val = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
    float g = sigmoid_f(q_full[u * 8192 + hq * 512 + 256 + i]);
    attn_out[u * 4096 + hq * 256 + i] = val * g;
}
)CL";

static const char* QWEN4_HYDRA_CL_V14_PART9 = R"CL(
// ----------------------------------------------------------------------------
// 20. HYDRA v14: Split-K GQA-Grouped FlashDecoding (Q8-K / Q4-V)
//     - 1 WG processes ALL 8 query heads sharing 1 KV head simultaneously (8x less KV BW!)
//     - Splits sequence axis t into n_splits (up to 32) -> 64+ WGs saturate all 22 RDNA1 CUs!
//     - 32x fewer serial barriers + exact FlashDecoding LSE merge in Stage 2 (cos > 0.99999!)
// ----------------------------------------------------------------------------
__kernel void gqa_flash_splitk_stage1_q84(
    __global const float* q_out,     // [B, 16, 256]
    __global const uchar* k_cache,   // [max_ctx, 544]
    __global const uchar* v_cache,   // [max_ctx, 288]
    __global float* part_o,          // [B, 16, n_splits, 256]
    __global float* part_ml,         // [B, 16, n_splits, 2] -> (m_max, l_sum)
    const int start_pos,
    const int n_splits)
{
    const int gid  = get_group_id(0);
    const int stride_u = 2 * n_splits;
    const int u    = gid / stride_u;
    const int rem  = gid - u * stride_u;
    const int hkv  = rem / n_splits;
    const int sp   = rem - hkv * n_splits;

    const int i    = get_local_id(0);
    const int wave = i >> 5;
    const int lane = i & 31;

    const int seq_len = start_pos + u + 1;
    const int chunk   = (seq_len + n_splits - 1) / n_splits;
    const int t0      = sp * chunk;
    const int t1      = min(seq_len, t0 + chunk);

    const int hq0 = hkv * 8;
    const ulong q_base = (ulong)u * 4096ul + (ulong)hq0 * 256ul + (ulong)i;

    if (t0 >= t1) {
        for (int qg = 0; qg < 8; ++qg) {
            const int hq = hq0 + qg;
            const ulong o_off = ((ulong)(u * 16 + hq) * (ulong)n_splits + (ulong)sp) * 256ul + (ulong)i;
            part_o[o_off] = 0.0f;
            if (i == 0) {
                const ulong ml_off = ((ulong)(u * 16 + hq) * (ulong)n_splits + (ulong)sp) * 2ul;
                part_ml[ml_off + 0] = -1e30f;
                part_ml[ml_off + 1] = 0.0f;
            }
        }
        return;
    }

    float q0 = q_out[q_base + 0ul * 256ul];
    float q1 = q_out[q_base + 1ul * 256ul];
    float q2 = q_out[q_base + 2ul * 256ul];
    float q3 = q_out[q_base + 3ul * 256ul];
    float q4 = q_out[q_base + 4ul * 256ul];
    float q5 = q_out[q_base + 5ul * 256ul];
    float q6 = q_out[q_base + 6ul * 256ul];
    float q7 = q_out[q_base + 7ul * 256ul];

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f, m4 = -1e30f, m5 = -1e30f, m6 = -1e30f, m7 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f,   l4 = 0.0f,   l5 = 0.0f,   l6 = 0.0f,   l7 = 0.0f;
    float a0 = 0.0f,   a1 = 0.0f,   a2 = 0.0f,   a3 = 0.0f,   a4 = 0.0f,   a5 = 0.0f,   a6 = 0.0f,   a7 = 0.0f;

    const float scale  = 0.0625f;
    const int s_idx    = hkv * 8 + wave;
    const int k_off_i  = hkv * 256 + i;
    const int v_off_i  = hkv * 128 + wave * 16 + (lane & 15);
    const bool v_hi    = (lane >= 16);

    __local float red[8][32];
    __local float wsum[2][8][8];

    for (int t = t0; t < t1; ++t) {
        const ulong k_base = (ulong)t * 544ul;
        float sk = vload_half(s_idx, (__global const half*)(k_cache + k_base + 512ul));
        float ki = (float)((char)k_cache[k_base + (ulong)k_off_i]) * sk;

        const int db = (t - t0) & 1;
        float ws0 = wave32_reduce(red[wave], lane, q0 * ki); if (lane == 0) wsum[db][0][wave] = ws0;
        float ws1 = wave32_reduce(red[wave], lane, q1 * ki); if (lane == 0) wsum[db][1][wave] = ws1;
        float ws2 = wave32_reduce(red[wave], lane, q2 * ki); if (lane == 0) wsum[db][2][wave] = ws2;
        float ws3 = wave32_reduce(red[wave], lane, q3 * ki); if (lane == 0) wsum[db][3][wave] = ws3;
        float ws4 = wave32_reduce(red[wave], lane, q4 * ki); if (lane == 0) wsum[db][4][wave] = ws4;
        float ws5 = wave32_reduce(red[wave], lane, q5 * ki); if (lane == 0) wsum[db][5][wave] = ws5;
        float ws6 = wave32_reduce(red[wave], lane, q6 * ki); if (lane == 0) wsum[db][6][wave] = ws6;
        float ws7 = wave32_reduce(red[wave], lane, q7 * ki); if (lane == 0) wsum[db][7][wave] = ws7;
        barrier(CLK_LOCAL_MEM_FENCE);

        const ulong v_base = (ulong)t * 288ul;
        float sv = vload_half(s_idx, (__global const half*)(v_cache + v_base + 256ul));
        uchar vp = v_cache[v_base + (ulong)v_off_i];
        float vi = (float)((v_hi ? (int)(vp >> 4) : (int)(vp & 0x0Fu)) - 8) * sv;

        #define UPD_HEAD(idx, mv, lv, av) { \
            float sc = ((wsum[db][idx][0] + wsum[db][idx][1] + wsum[db][idx][2] + wsum[db][idx][3]) + \
                        (wsum[db][idx][4] + wsum[db][idx][5] + wsum[db][idx][6] + wsum[db][idx][7])) * scale; \
            float mn = fmax(mv, sc); float al = exp(mv - mn); float pv = exp(sc - mn); \
            lv = lv * al + pv; av = fma(pv, vi, av * al); mv = mn; \
        }
        UPD_HEAD(0, m0, l0, a0);
        UPD_HEAD(1, m1, l1, a1);
        UPD_HEAD(2, m2, l2, a2);
        UPD_HEAD(3, m3, l3, a3);
        UPD_HEAD(4, m4, l4, a4);
        UPD_HEAD(5, m5, l5, a5);
        UPD_HEAD(6, m6, l6, a6);
        UPD_HEAD(7, m7, l7, a7);
        #undef UPD_HEAD
    }

    #define STORE_HEAD(idx, mv, lv, av) { \
        const int hq = hq0 + idx; \
        const ulong o_off = ((ulong)(u * 16 + hq) * (ulong)n_splits + (ulong)sp) * 256ul + (ulong)i; \
        part_o[o_off] = av; \
        if (i == 0) { \
            const ulong ml_off = ((ulong)(u * 16 + hq) * (ulong)n_splits + (ulong)sp) * 2ul; \
            part_ml[ml_off + 0] = mv; \
            part_ml[ml_off + 1] = lv; \
        } \
    }
    STORE_HEAD(0, m0, l0, a0);
    STORE_HEAD(1, m1, l1, a1);
    STORE_HEAD(2, m2, l2, a2);
    STORE_HEAD(3, m3, l3, a3);
    STORE_HEAD(4, m4, l4, a4);
    STORE_HEAD(5, m5, l5, a5);
    STORE_HEAD(6, m6, l6, a6);
    STORE_HEAD(7, m7, l7, a7);
    #undef STORE_HEAD
}

__kernel void gqa_flash_splitk_stage2_q84(
    __global const float* part_o,    // [B, 16, n_splits, 256]
    __global const float* part_ml,   // [B, 16, n_splits, 2]
    __global const float* q_full,    // [B, 8192]
    __global float* attn_out,        // [B, 4096]
    const int n_splits)
{
    const int wg = get_group_id(0);
    const int u  = wg >> 4;
    const int hq = wg & 15;
    const int i  = get_local_id(0);

    const ulong base_ml = (ulong)(u * 16 + hq) * (ulong)n_splits * 2ul;
    const ulong base_o  = (ulong)(u * 16 + hq) * (ulong)n_splits * 256ul + (ulong)i;

    float m_tot = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_tot = fmax(m_tot, part_ml[base_ml + (ulong)sp * 2ul]);
    }
    float l_tot = 0.0f, o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ms = part_ml[base_ml + (ulong)sp * 2ul + 0ul];
        float ls = part_ml[base_ml + (ulong)sp * 2ul + 1ul];
        if (ls > 0.0f) {
            float w = exp(ms - m_tot);
            l_tot += ls * w;
            o_tot = fma(w, part_o[base_o + (ulong)sp * 256ul], o_tot);
        }
    }
    float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    float g = sigmoid_f(q_full[u * 8192 + hq * 512 + 256 + i]);
    attn_out[u * 4096 + hq * 256 + i] = val * g;
}
)CL";

static const char* QWEN4_HYDRA_CL_V15_PART10 = R"CL(
// ----------------------------------------------------------------------------
// 21. HYDRA v15: Macro-Batched Prefill Kernels (B <= 16, ZERO VGPR Spill!)
//     Uses explicit scalar accumulators a0..a7 (NO dynamic array indexing!)
//     so AMD LLVM keeps 100% in VGPRs -> 0 bytes scratch spill!
// ----------------------------------------------------------------------------
__kernel void gemm_q4_soa_prefill(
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
    const int K4       = K >> 2;

    __global const uchar4* q0 = ((__global const uchar4*)W_buf) + (ulong)row * (ulong)(K >> 3);
    __global const half*   d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * (ulong)n_blocks;
    __global const float4* X4 = (__global const float4*)X;
    const float4 v8 = (float4)(8.0f);

    __local float red[8][32];

    for (int u0 = 0; u0 < B; u0 += 8) {
        const int tb = min(8, B - u0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int b = blk_lane; b < n_blocks; b += 8) {
            int qidx  = (b << 2) + sub_lane;
            int xlo_i = (b << 3) + sub_lane;
            int xhi_i = xlo_i + 4;
            uchar4 c0 = q0[qidx];
            float  sc = vload_half(b, d0);
            float4 wl = convert_float4(c0 & (uchar4)0x0F) - v8;
            float4 wh = convert_float4(c0 >> 4)           - v8;

            a0 = fma(sc, dot(wl, X4[(u0 + 0) * K4 + xlo_i]) + dot(wh, X4[(u0 + 0) * K4 + xhi_i]), a0);
            if (tb > 1) a1 = fma(sc, dot(wl, X4[(u0 + 1) * K4 + xlo_i]) + dot(wh, X4[(u0 + 1) * K4 + xhi_i]), a1);
            if (tb > 2) a2 = fma(sc, dot(wl, X4[(u0 + 2) * K4 + xlo_i]) + dot(wh, X4[(u0 + 2) * K4 + xhi_i]), a2);
            if (tb > 3) a3 = fma(sc, dot(wl, X4[(u0 + 3) * K4 + xlo_i]) + dot(wh, X4[(u0 + 3) * K4 + xhi_i]), a3);
            if (tb > 4) a4 = fma(sc, dot(wl, X4[(u0 + 4) * K4 + xlo_i]) + dot(wh, X4[(u0 + 4) * K4 + xhi_i]), a4);
            if (tb > 5) a5 = fma(sc, dot(wl, X4[(u0 + 5) * K4 + xlo_i]) + dot(wh, X4[(u0 + 5) * K4 + xhi_i]), a5);
            if (tb > 6) a6 = fma(sc, dot(wl, X4[(u0 + 6) * K4 + xlo_i]) + dot(wh, X4[(u0 + 6) * K4 + xhi_i]), a6);
            if (tb > 7) a7 = fma(sc, dot(wl, X4[(u0 + 7) * K4 + xlo_i]) + dot(wh, X4[(u0 + 7) * K4 + xhi_i]), a7);
        }

        #define STORE_A(k, av) if (tb > (k)) { \
            float s = wave32_reduce(red[wave], lane, (av)); \
            if (lane == 0) { int yi = (u0 + (k)) * M + row; if (add_to_y) Y[yi] += s * out_scale; else Y[yi] = s * out_scale; } \
        }
        STORE_A(0, a0); STORE_A(1, a1); STORE_A(2, a2); STORE_A(3, a3);
        STORE_A(4, a4); STORE_A(5, a5); STORE_A(6, a6); STORE_A(7, a7);
        #undef STORE_A
    }
}

__kernel void gemm_q8_soa_prefill(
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
    const int K4       = K >> 2;

    __global const char8*  q0 = ((__global const char8*)W_buf) + (ulong)row * (ulong)(K >> 3);
    __global const half*   d0 = ((__global const half*)(W_buf + d_byte_off)) + (ulong)row * (ulong)n_blocks;
    __global const float4* X4 = (__global const float4*)X;

    __local float red[8][32];

    for (int u0 = 0; u0 < B; u0 += 8) {
        const int tb = min(8, B - u0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int b = blk_lane; b < n_blocks; b += 8) {
            int qidx = (b << 2) + sub_lane;
            int xidx = qidx << 1;
            char8  c0 = q0[qidx];
            float  sc = vload_half(b, d0);
            float4 w0 = convert_float4(c0.lo);
            float4 w1 = convert_float4(c0.hi);

            a0 = fma(sc, dot(w0, X4[(u0 + 0) * K4 + xidx]) + dot(w1, X4[(u0 + 0) * K4 + xidx + 1]), a0);
            if (tb > 1) a1 = fma(sc, dot(w0, X4[(u0 + 1) * K4 + xidx]) + dot(w1, X4[(u0 + 1) * K4 + xidx + 1]), a1);
            if (tb > 2) a2 = fma(sc, dot(w0, X4[(u0 + 2) * K4 + xidx]) + dot(w1, X4[(u0 + 2) * K4 + xidx + 1]), a2);
            if (tb > 3) a3 = fma(sc, dot(w0, X4[(u0 + 3) * K4 + xidx]) + dot(w1, X4[(u0 + 3) * K4 + xidx + 1]), a3);
            if (tb > 4) a4 = fma(sc, dot(w0, X4[(u0 + 4) * K4 + xidx]) + dot(w1, X4[(u0 + 4) * K4 + xidx + 1]), a4);
            if (tb > 5) a5 = fma(sc, dot(w0, X4[(u0 + 5) * K4 + xidx]) + dot(w1, X4[(u0 + 5) * K4 + xidx + 1]), a5);
            if (tb > 6) a6 = fma(sc, dot(w0, X4[(u0 + 6) * K4 + xidx]) + dot(w1, X4[(u0 + 6) * K4 + xidx + 1]), a6);
            if (tb > 7) a7 = fma(sc, dot(w0, X4[(u0 + 7) * K4 + xidx]) + dot(w1, X4[(u0 + 7) * K4 + xidx + 1]), a7);
        }

        #define STORE_A(k, av) if (tb > (k)) { \
            float s = wave32_reduce(red[wave], lane, (av)); \
            if (lane == 0) { int yi = (u0 + (k)) * M + row; if (add_to_y) Y[yi] += s * out_scale; else Y[yi] = s * out_scale; } \
        }
        STORE_A(0, a0); STORE_A(1, a1); STORE_A(2, a2); STORE_A(3, a3);
        STORE_A(4, a4); STORE_A(5, a5); STORE_A(6, a6); STORE_A(7, a7);
        #undef STORE_A
    }
}

__kernel void hc_up_gate_mean_q4_fused_prefill(
    __global const uchar* W_up_q4,
    const ulong d_byte_off,
    __global const float* lo_inj,
    __global const float* xn,
    __global float* mixed,
    const int down_M,
    const int B)
{
    const int lid  = get_local_id(0);
    const int wave = lid >> 5;
    const int lane = lid & 31;
    const int d    = get_group_id(0) * 8 + wave;

    const int b        = lane >> 2;
    const int sub_lane = lane & 3;
    const int qidx     = lane;
    const int xlo_i    = (b << 3) + sub_lane;
    const int xhi_i    = xlo_i + 4;
    const float4 v8    = (float4)(8.0f);

    __global const uchar4* qs_base = (__global const uchar4*)W_up_q4;
    __global const half*   ds_base = (__global const half*)(W_up_q4 + d_byte_off);
    __local float lo_lds[8][256];
    __local float red[8][32];

    for (int u0 = 0; u0 < B; u0 += 8) {
        const int tb = min(8, B - u0);
        for (int u = 0; u < tb; ++u) {
            lo_lds[u][lid] = silu_f(lo_inj[(u0 + u) * down_M + lid]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (d < 2048) {
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;

            for (int s = 0; s < 4; ++s) {
                int row = s * 2048 + d;
                uchar4 c  = qs_base[(ulong)row * 32ul + (ulong)qidx];
                float  sc = vload_half(b, ds_base + (ulong)row * 8ul);
                float4 wl = convert_float4(c & (uchar4)0x0F) - v8;
                float4 wh = convert_float4(c >> 4)           - v8;

                #define DO_U(k, mv) if (tb > (k)) { \
                    __local const float4* lu = (__local const float4*)lo_lds[(k)]; \
                    float gu = wave32_reduce(red[wave], lane, sc * (dot(wl, lu[xlo_i]) + dot(wh, lu[xhi_i]))); \
                    if (lane == 0) mv = fma(xn[((u0 + (k)) * 4 + s) * 2048 + d], sigmoid_f(gu), mv); \
                }
                DO_U(0, m0); DO_U(1, m1); DO_U(2, m2); DO_U(3, m3);
                DO_U(4, m4); DO_U(5, m5); DO_U(6, m6); DO_U(7, m7);
                #undef DO_U
            }
            if (lane == 0) {
                mixed[(u0 + 0) * 2048 + d] = 0.25f * m0;
                if (tb > 1) mixed[(u0 + 1) * 2048 + d] = 0.25f * m1;
                if (tb > 2) mixed[(u0 + 2) * 2048 + d] = 0.25f * m2;
                if (tb > 3) mixed[(u0 + 3) * 2048 + d] = 0.25f * m3;
                if (tb > 4) mixed[(u0 + 4) * 2048 + d] = 0.25f * m4;
                if (tb > 5) mixed[(u0 + 5) * 2048 + d] = 0.25f * m5;
                if (tb > 6) mixed[(u0 + 6) * 2048 + d] = 0.25f * m6;
                if (tb > 7) mixed[(u0 + 7) * 2048 + d] = 0.25f * m7;
            }
        }
        if (u0 + 8 < B) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void ple_conv_inject_prefill(
    __global float* res_hc,
    __global const float* gated_ple,
    __global const float* normed,
    __global float* hist,
    __global const float* w_conv,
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
    }
    for (int t = 0; t < 9; ++t) hist[t * hc_dim + i] = h[t];
}

__kernel void gdn_conv1d_silu_prefill(
    __global const float* qkvz,
    __global float* conv_state,
    __global const float* w_conv,
    __global float* conv_out,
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
    }
    conv_state[0 * channels + i] = c0;
    conv_state[1 * channels + i] = c1;
    conv_state[2 * channels + i] = c2;
}
)CL";
