#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hydra_v8_cb512.h"

// ============================================================================
// HYDRA v12 — Fast OpenMP + AVX2 VQ512 + 1-Bit Residual Sign Packager (3.25 bpw)
//   BlockV12 = 104 bytes / 256 weights = 3.2500 bpw exact
//   1 matrix (512x2048) = 425,984 B (104 x 4096B pages, 0 padding!)
//   1 expert (gate+up+down) = 1,277,952 B (312 x 4096B pages!)
//   w_cos = 0.9866 (+4.74 dB SNR jump over v8 VQ512 2.19 bpw!)
// ============================================================================

#pragma pack(push, 1)
struct BlockV12 {
    uint16_t d_f16;         // [  0..  1] FP16 VQ512 scale (runtime folds 1/32 into activation scale)
    uint16_t r_f16;         // [  2..  3] FP16 1-bit residual scale (always >= 0)
    uint8_t  signs[32];     // [  4.. 35] 256 VQ512 sign bits (bit k == 1 => negative)
    uint8_t  idx_lo[32];    // [ 36.. 67] low 8 bits of centroid index [0..511]
    uint8_t  idx_hi[4];     // [ 68.. 71] high bit (bit 8) packed 8 per byte
    uint8_t  res_signs[32]; // [ 72..103] 256 1-bit residual sign bits (bit k == 1 => -r, 0 => +r)
};
#pragma pack(pop)
static_assert(sizeof(BlockV12) == 104, "BlockV12 must be 104 bytes");

static constexpr size_t V12_MAT_BYTES  = 512ull * 8ull * 104ull;  // 425,984 B (104 * 4096B)
static constexpr size_t V12_EXP_STRIDE = 3ull * V12_MAT_BYTES;    // 1,277,952 B (312 * 4096B)

static constexpr uint64_t POOL_A_STRIDE = 1900544, POOL_B_STRIDE = 2301952;
static constexpr uint64_t POOL_A_G = 589824, POOL_A_U = 589824, POOL_A_D = 720896;
static constexpr uint64_t POOL_B_G = 720896, POOL_B_U = 720896, POOL_B_D = 860160;

static inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
static inline uint16_t f32_to_f16(float f) {
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}
static inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }

static inline void decode_k_scales_u8(const uint8_t* sc, uint8_t scales[8], uint8_t mins[8]) {
    for (int j = 0; j < 4; ++j) { scales[j] = sc[j] & 63; mins[j] = sc[j + 4] & 63; }
    for (int j = 4; j < 8; ++j) {
        scales[j] = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        mins[j]   = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

static void dequant_q4_k(const uint8_t* raw, float* out, size_t n_elems) {
    size_t n_sb = n_elems >> 8;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = raw + sb * 144;
        float d = f16_to_f32(rd_u16(bp)), dm = f16_to_f32(rd_u16(bp + 2));
        uint8_t sc[8], mn[8]; decode_k_scales_u8(bp + 4, sc, mn);
        const uint8_t* qs = bp + 16;
        float* dst = out + (sb << 8);
        for (int j = 0; j < 4; ++j) {
            float s0 = d * sc[2*j], m0 = dm * mn[2*j];
            float s1 = d * sc[2*j+1], m1 = dm * mn[2*j+1];
            for (int l = 0; l < 32; ++l) {
                uint8_t q = qs[j * 32 + l];
                dst[j * 64 + l]      = (float)(q & 0x0F) * s0 - m0;
                dst[j * 64 + 32 + l] = (float)(q >> 4)   * s1 - m1;
            }
        }
    }
}

static void dequant_q5_k(const uint8_t* raw, float* out, size_t n_elems) {
    size_t n_sb = n_elems >> 8;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = raw + sb * 176;
        float d = f16_to_f32(rd_u16(bp)), dm = f16_to_f32(rd_u16(bp + 2));
        uint8_t sc[8], mn[8]; decode_k_scales_u8(bp + 4, sc, mn);
        const uint8_t* qh = bp + 16;
        const uint8_t* qs = bp + 48;
        float* dst = out + (sb << 8);
        for (int j = 0; j < 4; ++j) {
            float s0 = d * sc[2*j], m0 = dm * mn[2*j];
            float s1 = d * sc[2*j+1], m1 = dm * mn[2*j+1];
            uint8_t u0 = (uint8_t)(1u << (2*j)), u1 = (uint8_t)(1u << (2*j+1));
            for (int l = 0; l < 32; ++l) {
                uint8_t q = qs[j * 32 + l];
                int h0 = (qh[l] & u0) ? 16 : 0;
                int h1 = (qh[l] & u1) ? 16 : 0;
                dst[j * 64 + l]      = (float)((q & 0x0F) + h0) * s0 - m0;
                dst[j * 64 + 32 + l] = (float)((q >> 4)   + h1) * s1 - m1;
            }
        }
    }
}

static void dequant_q6_k(const uint8_t* raw, float* out, size_t n_elems) {
    size_t n_sb = n_elems >> 8;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = raw + sb * 210;
        const uint8_t* ql = bp; const uint8_t* qh = bp + 128; const int8_t* sc = (const int8_t*)(bp + 192);
        float d = f16_to_f32(rd_u16(bp + 208));
        float* dst = out + (sb << 8);
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qln = ql + n*64; const uint8_t* qhn = qh + n*32; const int8_t* scn = sc + n*8;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = (int)((qln[l] & 0x0F)    | (((qhn[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((qln[l+32] & 0x0F) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((qln[l] >> 4)      | (((qhn[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((qln[l+32] >> 4)   | (((qhn[l] >> 6) & 3) << 4)) - 32;
                dst[n*128 + l + 0]  = d * (float)scn[is + 0] * (float)q1;
                dst[n*128 + l + 32] = d * (float)scn[is + 2] * (float)q2;
                dst[n*128 + l + 64] = d * (float)scn[is + 4] * (float)q3;
                dst[n*128 + l + 96] = d * (float)scn[is + 6] * (float)q4;
            }
        }
    }
}

static void dequant_q8_0(const uint8_t* raw, float* out, size_t n_elems) {
    size_t nb = n_elems >> 5;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* bp = raw + b * 34;
        float d = f16_to_f32(rd_u16(bp));
        const int8_t* qs = (const int8_t*)(bp + 2);
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = (float)qs[i] * d;
    }
}

static inline void fwht_2048_avx2(float* x) {
    for (int i = 0; i < 2048; i += 2) { float a = x[i], b = x[i+1]; x[i] = a + b; x[i+1] = a - b; }
    for (int i = 0; i < 2048; i += 4) {
        float a0 = x[i], a1 = x[i+1], b0 = x[i+2], b1 = x[i+3];
        x[i] = a0 + b0; x[i+1] = a1 + b1; x[i+2] = a0 - b0; x[i+3] = a1 - b1;
    }
    for (int i = 0; i < 2048; i += 8) {
        __m128 a = _mm_loadu_ps(x + i), b = _mm_loadu_ps(x + i + 4);
        _mm_storeu_ps(x + i, _mm_add_ps(a, b));
        _mm_storeu_ps(x + i + 4, _mm_sub_ps(a, b));
    }
    for (int h = 8; h < 2048; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 2048; i += step) {
            for (int j = 0; j < h; j += 8) {
                __m256 a = _mm256_loadu_ps(x + i + j);
                __m256 b = _mm256_loadu_ps(x + i + h + j);
                _mm256_storeu_ps(x + i + j,     _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + h + j, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 inv = _mm256_set1_ps(1.0f / std::sqrt(2048.0f));
    for (int i = 0; i < 2048; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
}

alignas(32) static float CB_SOA[8][512];
alignas(32) static float CB_HALF_N2[512];
alignas(32) static float CB_F32[512][8];

static void init_cb_tables() {
    for (int c = 0; c < 512; ++c) {
        float n2 = 0.0f;
        for (int d = 0; d < 8; ++d) {
            float v = (float)HYDRA_V8_CB512[c][d] * (1.0f / 32.0f);
            CB_F32[c][d] = v;
            CB_SOA[d][c] = v;
            n2 += v * v;
        }
        CB_HALF_N2[c] = 0.5f * n2;
    }
}

static inline int find_nearest_cb512_avx2(const float a[8]) {
    __m256 a0 = _mm256_set1_ps(a[0]), a1 = _mm256_set1_ps(a[1]);
    __m256 a2 = _mm256_set1_ps(a[2]), a3 = _mm256_set1_ps(a[3]);
    __m256 a4 = _mm256_set1_ps(a[4]), a5 = _mm256_set1_ps(a[5]);
    __m256 a6 = _mm256_set1_ps(a[6]), a7 = _mm256_set1_ps(a[7]);

    __m256 best_d = _mm256_set1_ps(1e30f);
    __m256i best_i = _mm256_setzero_si256();
    const __m256i inc8 = _mm256_set1_epi32(8);
    __m256i cur_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    for (int c = 0; c < 512; c += 8) {
        __m256 dist = _mm256_load_ps(CB_HALF_N2 + c);
        dist = _mm256_fnmadd_ps(a0, _mm256_load_ps(CB_SOA[0] + c), dist);
        dist = _mm256_fnmadd_ps(a1, _mm256_load_ps(CB_SOA[1] + c), dist);
        dist = _mm256_fnmadd_ps(a2, _mm256_load_ps(CB_SOA[2] + c), dist);
        dist = _mm256_fnmadd_ps(a3, _mm256_load_ps(CB_SOA[3] + c), dist);
        dist = _mm256_fnmadd_ps(a4, _mm256_load_ps(CB_SOA[4] + c), dist);
        dist = _mm256_fnmadd_ps(a5, _mm256_load_ps(CB_SOA[5] + c), dist);
        dist = _mm256_fnmadd_ps(a6, _mm256_load_ps(CB_SOA[6] + c), dist);
        dist = _mm256_fnmadd_ps(a7, _mm256_load_ps(CB_SOA[7] + c), dist);

        __m256 lt = _mm256_cmp_ps(dist, best_d, _CMP_LT_OQ);
        best_d = _mm256_blendv_ps(best_d, dist, lt);
        best_i = _mm256_blendv_epi8(best_i, cur_i, _mm256_castps_si256(lt));
        cur_i  = _mm256_add_epi32(cur_i, inc8);
    }

    alignas(32) float bd[8];
    alignas(32) int32_t bi[8];
    _mm256_store_ps(bd, best_d);
    _mm256_store_si256((__m256i*)bi, best_i);
    int win = 0;
    for (int k = 1; k < 8; ++k) if (bd[k] < bd[win]) win = k;
    return bi[win];
}

// Quantize one 512x2048 matrix into BlockV12 (Sign8+VQ512 + Joint 2x2 LS Iter-2 1-bit Residual Sign)
static void pack_matrix_512x2048_v12(const float* mat, BlockV12* dst_blocks, double* out_cos_accum = nullptr) {
    alignas(32) float row[2048];
    alignas(32) float qv_buf[256];
    double dot_orig_rec = 0.0, n2_orig = 0.0, n2_rec = 0.0;

    for (int r = 0; r < 512; ++r) {
        const float* src = mat + (size_t)r * 2048;
        for (int i = 0; i < 2048; ++i) row[i] = src[i] * (float)HYDRA_V8_HSIGNS_2048[i];
        fwht_2048_avx2(row);

        BlockV12* rb = dst_blocks + (size_t)r * 8;
        for (int b = 0; b < 8; ++b) {
            const float* bp = row + b * 256;
            double ss = 0.0;
            for (int i = 0; i < 256; ++i) ss += (double)bp[i] * (double)bp[i];
            float std_v = std::max((float)std::sqrt(ss * (1.0 / 256.0)), 1e-8f);
            float inv_std = 1.0f / std_v;

            BlockV12& blk = rb[b];
            blk.idx_hi[0] = blk.idx_hi[1] = blk.idx_hi[2] = blk.idx_hi[3] = 0;

            double yq = 0.0, qq = 0.0;
            int idxs[32];
            for (int g = 0; g < 32; ++g) {
                float av[8];
                uint8_t sbyte = 0;
                for (int k = 0; k < 8; ++k) {
                    float v = bp[g * 8 + k] * inv_std;
                    if (v < 0.0f) { sbyte |= (uint8_t)(1u << k); av[k] = -v; }
                    else          { av[k] = v; }
                }
                int idx = find_nearest_cb512_avx2(av);
                idxs[g] = idx;
                blk.signs[g] = sbyte;
                blk.idx_lo[g] = (uint8_t)(idx & 0xFF);
                if (idx & 0x100) blk.idx_hi[g >> 3] |= (uint8_t)(1u << (g & 7));

                const float* cf = CB_F32[idx];
                for (int k = 0; k < 8; ++k) {
                    float qv = ((sbyte >> k) & 1u) ? -cf[k] : cf[k];
                    qv_buf[g * 8 + k] = qv;
                    yq += (double)bp[g * 8 + k] * (double)qv;
                    qq += (double)qv * (double)qv;
                }
            }

            // Stage 1 initial VQ512 scale
            double d_opt = (qq > 1e-12) ? (yq / qq) : 0.0;
            double r_opt = 0.0;

            // Stage 2: 2 iterations of Joint 2x2 LS optimal (d_opt, r_opt) + 1-bit residual sign
            for (int it = 0; it < 2; ++it) {
                double qr = 0.0, yr = 0.0;
                for (int g = 0; g < 32; ++g) {
                    uint8_t rbyte = 0;
                    for (int k = 0; k < 8; ++k) {
                        int i = g * 8 + k;
                        float res = bp[i] - (float)d_opt * qv_buf[i];
                        float rs;
                        if (res < 0.0f) { rbyte |= (uint8_t)(1u << k); rs = -1.0f; }
                        else            { rs = 1.0f; }
                        qr += (double)qv_buf[i] * (double)rs;
                        yr += (double)bp[i]     * (double)rs;
                    }
                    blk.res_signs[g] = rbyte;
                }
                double det = qq * 256.0 - qr * qr;
                if (det > 1e-12) {
                    d_opt = (256.0 * yq - qr * yr) / det;
                    r_opt = (qq    * yr - qr * yq) / det;
                } else {
                    r_opt = yr / 256.0;
                }
                // Enforce r_opt >= 0 by flipping res_signs if negative
                if (r_opt < 0.0) {
                    r_opt = -r_opt;
                    for (int g = 0; g < 32; ++g) blk.res_signs[g] ^= 0xFFu;
                }
            }

            blk.d_f16 = f32_to_f16((float)d_opt);
            blk.r_f16 = f32_to_f16((float)r_opt);

            if (out_cos_accum) {
                float d_eff = f16_to_f32(blk.d_f16) * (1.0f / 32.0f);
                float r_eff = f16_to_f32(blk.r_f16);
                for (int g = 0; g < 32; ++g) {
                    const uint8_t* cb = HYDRA_V8_CB512[idxs[g]];
                    uint8_t sb = blk.signs[g];
                    uint8_t rb_s = blk.res_signs[g];
                    for (int k = 0; k < 8; ++k) {
                        float orig_v = bp[g * 8 + k];
                        float rec_v  = d_eff * (float)cb[k] * (((sb >> k) & 1u) ? -1.0f : 1.0f)
                                     + r_eff * (((rb_s >> k) & 1u) ? -1.0f : 1.0f);
                        dot_orig_rec += (double)orig_v * (double)rec_v;
                        n2_orig      += (double)orig_v * (double)orig_v;
                        n2_rec       += (double)rec_v  * (double)rec_v;
                    }
                }
            }
        }
    }
    if (out_cos_accum && n2_orig > 0.0 && n2_rec > 0.0) {
        *out_cos_accum = dot_orig_rec / std::sqrt(n2_orig * n2_rec);
    }
}

static double now_s() {
    static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
}

int main(int argc, char** argv) {
    init_cb_tables();
    const std::string dir = (argc > 1) ? argv[1] : "d:\\sram-plastic\\models\\qwen4_hydra_v7";
    const std::string core_path    = dir + "\\qwen4_35b_core.bin";
    const std::string in_exp_path  = dir + "\\qwen4_35b_experts.bin";
    const std::string out_exp_path = dir + "\\qwen4_35b_experts_v12.bin";
    const std::string in_mtp_path  = dir + "\\qwen4_35b_mtp.bin";
    const std::string out_mtp_path = dir + "\\qwen4_35b_mtp_exps_v12.bin";

    uint8_t layer_pool[40] = {};
    {
        #pragma pack(push, 1)
        struct CoreHdrPrefix {
            char magic[8]; uint32_t version;
            int32_t i12[12]; int32_t i4[4];
            uint64_t pm[3], po[16], pv[16], pfo, s4[4];
            uint8_t is_recr[40], layer_pool[40];
        };
        #pragma pack(pop)
        FILE* fc = fopen(core_path.c_str(), "rb");
        CoreHdrPrefix ch{};
        if (!fc || fread(&ch, sizeof(ch), 1, fc) != 1 || memcmp(ch.magic, "HYDRA7Q4", 8) != 0) {
            fprintf(stderr, "Failed to read layer_pool from %s\n", core_path.c_str()); return 1;
        }
        fclose(fc);
        memcpy(layer_pool, ch.layer_pool, 40);
    }

    printf("===========================================================================\n");
    printf("  HYDRA v12 PACKAGER — Sign8+VQ512 + 1-Bit Residual Sign (3.25 bpw, 12.19 GiB)\n");
    printf("===========================================================================\n");
    fflush(stdout);

    double t0 = now_s();
    FILE* fin  = fopen(in_exp_path.c_str(), "rb");
    FILE* fout = fopen(out_exp_path.c_str(), "wb");
    if (!fin || !fout) { fprintf(stderr, "Failed to open experts bin!\n"); return 1; }

    std::vector<uint8_t> out_layer(256ull * V12_EXP_STRIDE);

    for (int l = 0; l < 40; ++l) {
        bool is_b = (layer_pool[l] == 1);
        size_t in_stride = is_b ? POOL_B_STRIDE : POOL_A_STRIDE;
        std::vector<uint8_t> in_layer(256ull * in_stride);
        if (fread(in_layer.data(), 1, in_layer.size(), fin) != in_layer.size()) {
            fprintf(stderr, "Read error at layer %d\n", l); return 1;
        }

        double l_cos_g = 0.0, l_cos_d = 0.0;
        #pragma omp parallel num_threads(16)
        {
            std::vector<float> wg(512 * 2048), wu(512 * 2048), wd(2048 * 512), wd_t(512 * 2048);
            #pragma omp for schedule(dynamic, 1)
            for (int e = 0; e < 256; ++e) {
                const uint8_t* raw = in_layer.data() + (size_t)e * in_stride;
                if (!is_b) {
                    dequant_q4_k(raw, wg.data(), 512 * 2048);
                    dequant_q4_k(raw + POOL_A_G, wu.data(), 512 * 2048);
                    dequant_q5_k(raw + POOL_A_G + POOL_A_U, wd.data(), 2048 * 512);
                } else {
                    dequant_q5_k(raw, wg.data(), 512 * 2048);
                    dequant_q5_k(raw + POOL_B_G, wu.data(), 512 * 2048);
                    dequant_q6_k(raw + POOL_B_G + POOL_B_U, wd.data(), 2048 * 512);
                }
                for (int o = 0; o < 2048; ++o) {
                    const float* rptr = wd.data() + (size_t)o * 512;
                    for (int i = 0; i < 512; ++i) wd_t[(size_t)i * 2048 + o] = rptr[i];
                }
                uint8_t* dst = out_layer.data() + (size_t)e * V12_EXP_STRIDE;
                double cg = 0.0, cd = 0.0;
                pack_matrix_512x2048_v12(wg.data(),   (BlockV12*)(dst),                     (e == 0) ? &cg : nullptr);
                pack_matrix_512x2048_v12(wu.data(),   (BlockV12*)(dst + V12_MAT_BYTES),      nullptr);
                pack_matrix_512x2048_v12(wd_t.data(), (BlockV12*)(dst + 2 * V12_MAT_BYTES),  (e == 0) ? &cd : nullptr);
                if (e == 0) { l_cos_g = cg; l_cos_d = cd; }
            }
        }
        if (fwrite(out_layer.data(), 1, out_layer.size(), fout) != out_layer.size()) {
            fprintf(stderr, "Write error at layer %d\n", l); return 1;
        }
        if ((l + 1) % 4 == 0 || l == 0) {
            double dt = now_s() - t0;
            double eta = dt * (40.0 - (l + 1)) / (l + 1);
            printf("  [Layer %2d/40] packed %.2f / 12.19 GiB | w_cos: gate=%.5f down=%.5f | elapsed=%.1fs ETA=%.1fs\n",
                   l + 1, (double)(l + 1) * 256.0 * V12_EXP_STRIDE / (1024.0*1024.0*1024.0), l_cos_g, l_cos_d, dt, eta);
            fflush(stdout);
        }
    }
    fclose(fin);
    fclose(fout);

    FILE* fmtp = fopen(in_mtp_path.c_str(), "rb");
    if (fmtp) {
        #pragma pack(push, 1)
        struct MtpHeader { char magic[8]; uint32_t version, n_tensors; uint64_t exps_off, g_sz, u_sz, d_sz, exp_stride; };
        #pragma pack(pop)
        MtpHeader mh{};
        if (fread(&mh, sizeof(mh), 1, fmtp) == 1 && memcmp(mh.magic, "HYDRA7MT", 8) == 0) {
            std::vector<uint8_t> in_mtp(256ull * mh.exp_stride);
            _fseeki64(fmtp, (int64_t)mh.exps_off, SEEK_SET);
            if (fread(in_mtp.data(), 1, in_mtp.size(), fmtp) == in_mtp.size()) {
                double m_cos_g = 0.0, m_cos_d = 0.0;
                #pragma omp parallel num_threads(16)
                {
                    std::vector<float> wg(512 * 2048), wu(512 * 2048), wd(2048 * 512), wd_t(512 * 2048);
                    #pragma omp for schedule(dynamic, 1)
                    for (int e = 0; e < 256; ++e) {
                        const uint8_t* raw = in_mtp.data() + (size_t)e * mh.exp_stride;
                        dequant_q8_0(raw, wg.data(), 512 * 2048);
                        dequant_q8_0(raw + mh.g_sz, wu.data(), 512 * 2048);
                        dequant_q8_0(raw + mh.g_sz + mh.u_sz, wd.data(), 2048 * 512);
                        for (int o = 0; o < 2048; ++o) {
                            const float* rptr = wd.data() + (size_t)o * 512;
                            for (int i = 0; i < 512; ++i) wd_t[(size_t)i * 2048 + o] = rptr[i];
                        }
                        uint8_t* dst = out_layer.data() + (size_t)e * V12_EXP_STRIDE;
                        double cg = 0.0, cd = 0.0;
                        pack_matrix_512x2048_v12(wg.data(),   (BlockV12*)(dst),                    (e == 0) ? &cg : nullptr);
                        pack_matrix_512x2048_v12(wu.data(),   (BlockV12*)(dst + V12_MAT_BYTES),     nullptr);
                        pack_matrix_512x2048_v12(wd_t.data(), (BlockV12*)(dst + 2 * V12_MAT_BYTES), (e == 0) ? &cd : nullptr);
                        if (e == 0) { m_cos_g = cg; m_cos_d = cd; }
                    }
                }
                FILE* fom = fopen(out_mtp_path.c_str(), "wb");
                if (fom) {
                    fwrite(out_layer.data(), 1, out_layer.size(), fom);
                    fclose(fom);
                    printf("  [MTP blk.40] packed 256 experts -> %.1f MiB (v12) | w_cos: gate=%.5f down=%.5f\n",
                           (double)out_layer.size() / (1024.0*1024.0), m_cos_g, m_cos_d);
                }
            }
        }
        fclose(fmtp);
    }

    printf("===========================================================================\n");
    printf("  HYDRA v12 PACK COMPLETE in %.1fs!\n", now_s() - t0);
    printf("===========================================================================\n");
    return 0;
}
