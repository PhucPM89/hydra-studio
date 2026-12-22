#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

static void rms_norm_avx2(const float* __restrict x, const float* __restrict w, float* __restrict out, int n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(vx, vx, acc);
    }
    float inv_rms = 1.0f / std::sqrt(hsum256_ps(acc) / static_cast<float>(n) + eps);
    __m256 v_inv = _mm256_set1_ps(inv_rms);
    for (int i = 0; i < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw));
    }
}

EXPORT void quantize_embed_q8(
    const float* __restrict emb_fp32,
    int8_t* __restrict emb_q8,
    float* __restrict emb_scales,
    int V,
    int D
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < V; ++r) {
        const float* src = emb_fp32 + static_cast<size_t>(r) * D;
        int8_t* dst = emb_q8 + static_cast<size_t>(r) * D;
        float amax = 1e-8f;
        for (int j = 0; j < D; ++j) {
            float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = 127.0f / amax;
        emb_scales[r] = d;
        for (int j = 0; j < D; ++j) {
            int v = static_cast<int>(std::lrintf(src[j] * id));
            dst[j] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
}

EXPORT void quantize_matrix_q4_0(
    const float* __restrict W_fp32,
    uint8_t* __restrict q_data,
    float* __restrict scales,
    int M,
    int K
) {
    const int nb_k = K / 32;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* row = W_fp32 + static_cast<size_t>(i) * K;
        uint8_t* q_row = q_data + static_cast<size_t>(i) * nb_k * 16;
        float* s_row = scales + static_cast<size_t>(i) * nb_k;

        for (int b = 0; b < nb_k; ++b) {
            const float* blk = row + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(blk[j]);
                if (a > amax) amax = a;
            }
            float d = amax / 7.0f;
            float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            s_row[b] = d;

            uint8_t* dst = q_row + b * 16;
            for (int j = 0; j < 16; ++j) {
                int q0 = static_cast<int>(std::lrintf(blk[j] * id));
                int q1 = static_cast<int>(std::lrintf(blk[j + 16] * id));
                q0 = std::max(-8, std::min(7, q0)) + 8;
                q1 = std::max(-8, std::min(7, q1)) + 8;
                dst[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
}

static inline void quantize_vec_q8_0(const float* __restrict x_fp32, int8_t* __restrict xq, float* __restrict xs, int K) {
    const int nb_k = K / 32;
    for (int b = 0; b < nb_k; ++b) {
        const float* blk = x_fp32 + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(blk[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        xs[b] = d;
        int8_t* dst = xq + b * 32;
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::lrintf(blk[j] * id));
            dst[j] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
}

template <int B_cnt>
static void matmul_q4_0_batch_tmpl(
    const uint8_t* __restrict q_data,
    const float* __restrict w_scales,
    const int8_t* __restrict xq_batch,
    const float* __restrict xs_batch,
    const float* __restrict bias,
    float* __restrict y_batch,
    int M,
    int K
) {
    const int nb_k = K / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const uint8_t* q_row = q_data + static_cast<size_t>(i) * nb_k * 16;
        const float* s_row = w_scales + static_cast<size_t>(i) * nb_k;

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (int b = 0; b < nb_k; ++b) {
            __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row + b * 16));
            __m128i lo = _mm_and_si128(packed, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
            __m256i w_i8 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
            __m256i aw = _mm256_sign_epi8(w_i8, w_i8);
            const float sw = s_row[b];

            {
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_batch + b * 32));
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x0, w_i8)), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sw * xs_batch[b]), acc0);
            }
            if constexpr (B_cnt >= 2) {
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_batch + K + b * 32));
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x1, w_i8)), ones16);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sw * xs_batch[nb_k + b]), acc1);
            }
            if constexpr (B_cnt >= 3) {
                __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_batch + 2 * K + b * 32));
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x2, w_i8)), ones16);
                acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sw * xs_batch[2 * nb_k + b]), acc2);
            }
            if constexpr (B_cnt >= 4) {
                __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_batch + 3 * K + b * 32));
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x3, w_i8)), ones16);
                acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sw * xs_batch[3 * nb_k + b]), acc3);
            }
        }

        const float bi = (bias != nullptr) ? bias[i] : 0.0f;
        y_batch[i] = hsum256_ps(acc0) + bi;
        if constexpr (B_cnt >= 2) y_batch[M + i] = hsum256_ps(acc1) + bi;
        if constexpr (B_cnt >= 3) y_batch[2 * M + i] = hsum256_ps(acc2) + bi;
        if constexpr (B_cnt >= 4) y_batch[3 * M + i] = hsum256_ps(acc3) + bi;
    }
}

static void matmul_q4_0_batch_avx2(
    const uint8_t* __restrict q_data,
    const float* __restrict w_scales,
    const int8_t* __restrict xq_batch,
    const float* __restrict xs_batch,
    const float* __restrict bias,
    float* __restrict y_batch,
    int B_cnt,
    int M,
    int K
) {
    if (B_cnt == 1) matmul_q4_0_batch_tmpl<1>(q_data, w_scales, xq_batch, xs_batch, bias, y_batch, M, K);
    else if (B_cnt == 4) matmul_q4_0_batch_tmpl<4>(q_data, w_scales, xq_batch, xs_batch, bias, y_batch, M, K);
    else if (B_cnt == 2) matmul_q4_0_batch_tmpl<2>(q_data, w_scales, xq_batch, xs_batch, bias, y_batch, M, K);
    else matmul_q4_0_batch_tmpl<3>(q_data, w_scales, xq_batch, xs_batch, bias, y_batch, M, K);
}

EXPORT void quantize_matrix_t158(
    const float* __restrict W_fp32,
    uint8_t* __restrict W_packed,
    float* __restrict out_gamma,
    int M,
    int K
) {
    double sum_abs = 0.0;
    const size_t total = static_cast<size_t>(M) * K;
    #pragma omp parallel for reduction(+:sum_abs) schedule(static)
    for (int64_t idx = 0; idx < static_cast<int64_t>(total); ++idx) {
        sum_abs += std::fabs(W_fp32[idx]);
    }
    float gamma = static_cast<float>(sum_abs / static_cast<double>(total));
    if (gamma < 1e-6f) gamma = 1e-6f;
    *out_gamma = gamma;
    const float inv_g = 1.0f / gamma;

    const int nb_m = M / 32;
    const int nb_k = K / 4;
    #pragma omp parallel for schedule(static)
    for (int bm = 0; bm < nb_m; ++bm) {
        for (int bk = 0; bk < nb_k; ++bk) {
            uint8_t* dst = W_packed + (static_cast<size_t>(bm) * nb_k + bk) * 32;
            const int k0 = bk * 4;
            for (int r = 0; r < 32; ++r) {
                const float* row = W_fp32 + static_cast<size_t>(bm * 32 + r) * K + k0;
                int w0 = std::max(-1, std::min(1, static_cast<int>(std::lrintf(row[0] * inv_g))));
                int w1 = std::max(-1, std::min(1, static_cast<int>(std::lrintf(row[1] * inv_g))));
                int w2 = std::max(-1, std::min(1, static_cast<int>(std::lrintf(row[2] * inv_g))));
                int w3 = std::max(-1, std::min(1, static_cast<int>(std::lrintf(row[3] * inv_g))));
                uint8_t lo = static_cast<uint8_t>((w0 + 1) * 3 + (w1 + 1));
                uint8_t hi = static_cast<uint8_t>((w2 + 1) * 3 + (w3 + 1));
                dst[r] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

static inline void build_tmac_luts(const float* __restrict x_fp32, int8_t* __restrict luts, int K, float& out_sx) {
    float max_abs = 1e-6f;
    for (int j = 0; j < K; ++j) {
        float a = std::fabs(x_fp32[j]);
        if (a > max_abs) max_abs = a;
    }
    const float inv_sx = 63.0f / max_abs;
    out_sx = max_abs / 63.0f;

    const int n_pairs = K / 2;
    for (int p = 0; p < n_pairs; ++p) {
        int x0 = std::max(-63, std::min(63, static_cast<int>(std::lrintf(x_fp32[2 * p] * inv_sx))));
        int x1 = std::max(-63, std::min(63, static_cast<int>(std::lrintf(x_fp32[2 * p + 1] * inv_sx))));
        int8_t* lut = luts + p * 16;
        lut[0] = static_cast<int8_t>(-x0 - x1);
        lut[1] = static_cast<int8_t>(-x0);
        lut[2] = static_cast<int8_t>(-x0 + x1);
        lut[3] = static_cast<int8_t>(-x1);
        lut[4] = 0;
        lut[5] = static_cast<int8_t>(+x1);
        lut[6] = static_cast<int8_t>(+x0 - x1);
        lut[7] = static_cast<int8_t>(+x0);
        lut[8] = static_cast<int8_t>(+x0 + x1);
        lut[9] = lut[10] = lut[11] = lut[12] = lut[13] = lut[14] = lut[15] = 0;
    }
}

static void matmul_t158_single_avx2(
    const uint8_t* __restrict W_packed,
    const int8_t* __restrict luts,
    float total_scale,
    const float* __restrict bias,
    float* __restrict y_out,
    int M,
    int K
) {
    const int nb_m = M / 32;
    const int nb_k = K / 4;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    #pragma omp parallel for schedule(static)
    for (int bm = 0; bm < nb_m; ++bm) {
        const uint8_t* w_block = W_packed + static_cast<size_t>(bm) * nb_k * 32;
        __m256i acc32_0 = _mm256_setzero_si256();
        __m256i acc32_1 = _mm256_setzero_si256();
        __m256i acc32_2 = _mm256_setzero_si256();
        __m256i acc32_3 = _mm256_setzero_si256();

        for (int bk_outer = 0; bk_outer < nb_k; bk_outer += 64) {
            const int bk_end = std::min(bk_outer + 64, nb_k);
            __m256i acc16_lo = _mm256_setzero_si256();
            __m256i acc16_hi = _mm256_setzero_si256();

            for (int bk = bk_outer; bk < bk_end; ++bk) {
                __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_block + bk * 32));
                __m256i idx_lo = _mm256_and_si256(packed, mask_lo);
                __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo);
                __m256i lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(luts + (2 * bk) * 16)));
                __m256i lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(luts + (2 * bk + 1) * 16)));
                __m256i r0 = _mm256_shuffle_epi8(lut0, idx_lo);
                __m256i r1 = _mm256_shuffle_epi8(lut1, idx_hi);
                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(r0)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r1))));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(r0, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r1, 1))));
            }
            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));
        }

        const __m256 vscale = _mm256_set1_ps(total_scale);
        float* dst = y_out + bm * 32;
        __m256 y0 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_0), vscale);
        __m256 y1 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_1), vscale);
        __m256 y2 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_2), vscale);
        __m256 y3 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_3), vscale);
        if (bias != nullptr) {
            y0 = _mm256_add_ps(y0, _mm256_loadu_ps(bias + bm * 32 +  0));
            y1 = _mm256_add_ps(y1, _mm256_loadu_ps(bias + bm * 32 +  8));
            y2 = _mm256_add_ps(y2, _mm256_loadu_ps(bias + bm * 32 + 16));
            y3 = _mm256_add_ps(y3, _mm256_loadu_ps(bias + bm * 32 + 24));
        }
        _mm256_storeu_ps(dst +  0, y0);
        _mm256_storeu_ps(dst +  8, y1);
        _mm256_storeu_ps(dst + 16, y2);
        _mm256_storeu_ps(dst + 24, y3);
    }
}

static void matmul_t158_batch_avx2(
    const uint8_t* __restrict W_packed,
    const int8_t* __restrict luts_batch,
    const float* __restrict sx_batch,
    float gamma,
    const float* __restrict bias,
    float* __restrict y_batch,
    int B_cnt,
    int M,
    int K
) {
    if (B_cnt == 1) {
        matmul_t158_single_avx2(W_packed, luts_batch, gamma * sx_batch[0], bias, y_batch, M, K);
        return;
    }
    const int nb_m = M / 32;
    const int nb_k = K / 4;
    const int lut_stride = (K / 2) * 16;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    #pragma omp parallel for schedule(static)
    for (int bm = 0; bm < nb_m; ++bm) {
        const uint8_t* w_block = W_packed + static_cast<size_t>(bm) * nb_k * 32;
        __m256i acc32[4][4];
        for (int u = 0; u < B_cnt; ++u) {
            acc32[u][0] = _mm256_setzero_si256();
            acc32[u][1] = _mm256_setzero_si256();
            acc32[u][2] = _mm256_setzero_si256();
            acc32[u][3] = _mm256_setzero_si256();
        }

        for (int bk_outer = 0; bk_outer < nb_k; bk_outer += 64) {
            const int bk_end = std::min(bk_outer + 64, nb_k);
            __m256i acc16_lo[4], acc16_hi[4];
            for (int u = 0; u < B_cnt; ++u) {
                acc16_lo[u] = _mm256_setzero_si256();
                acc16_hi[u] = _mm256_setzero_si256();
            }

            for (int bk = bk_outer; bk < bk_end; ++bk) {

                __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_block + bk * 32));
                __m256i idx_lo = _mm256_and_si256(packed, mask_lo);
                __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo);

                for (int u = 0; u < B_cnt; ++u) {
                    const int8_t* lt = luts_batch + static_cast<size_t>(u) * lut_stride;
                    __m256i lut0 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lt + (2 * bk) * 16))
                    );
                    __m256i lut1 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lt + (2 * bk + 1) * 16))
                    );
                    __m256i r0 = _mm256_shuffle_epi8(lut0, idx_lo);
                    __m256i r1 = _mm256_shuffle_epi8(lut1, idx_hi);

                    acc16_lo[u] = _mm256_add_epi16(
                        acc16_lo[u],
                        _mm256_add_epi16(
                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r0)),
                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r1))
                        )
                    );
                    acc16_hi[u] = _mm256_add_epi16(
                        acc16_hi[u],
                        _mm256_add_epi16(
                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r0, 1)),
                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r1, 1))
                        )
                    );
                }
            }
            for (int u = 0; u < B_cnt; ++u) {
                acc32[u][0] = _mm256_add_epi32(acc32[u][0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo[u])));
                acc32[u][1] = _mm256_add_epi32(acc32[u][1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo[u], 1)));
                acc32[u][2] = _mm256_add_epi32(acc32[u][2], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi[u])));
                acc32[u][3] = _mm256_add_epi32(acc32[u][3], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi[u], 1)));
            }
        }

        for (int u = 0; u < B_cnt; ++u) {
            const __m256 vscale = _mm256_set1_ps(gamma * sx_batch[u]);
            float* dst = y_batch + u * M + bm * 32;
            __m256 y0 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][0]), vscale);
            __m256 y1 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][1]), vscale);
            __m256 y2 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][2]), vscale);
            __m256 y3 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][3]), vscale);
            if (bias != nullptr) {
                y0 = _mm256_add_ps(y0, _mm256_loadu_ps(bias + bm * 32 +  0));
                y1 = _mm256_add_ps(y1, _mm256_loadu_ps(bias + bm * 32 +  8));
                y2 = _mm256_add_ps(y2, _mm256_loadu_ps(bias + bm * 32 + 16));
                y3 = _mm256_add_ps(y3, _mm256_loadu_ps(bias + bm * 32 + 24));
            }
            _mm256_storeu_ps(dst +  0, y0);
            _mm256_storeu_ps(dst +  8, y1);
            _mm256_storeu_ps(dst + 16, y2);
            _mm256_storeu_ps(dst + 24, y3);
        }
    }
}

struct Q4Matrix {
    std::vector<uint8_t> q;
    std::vector<float> s;
};

struct T158Matrix {
    std::vector<uint8_t> packed;
    float gamma = 1.0f;
};

struct QwenLayerWeights {
    std::vector<float> norm1, norm2;
    std::vector<float> bq, bk, bv;
    Q4Matrix q4_q, q4_k, q4_v, q4_o, q4_gate, q4_up, q4_down;
    T158Matrix t_q, t_k, t_v, t_o, t_gate, t_up, t_down;
};

struct QwenEngine {
    int mode = 0;
    int L = 28;
    int D = 1536;
    int H_q = 12;
    int H_kv = 2;
    int dh = 128;
    int FFN = 8960;
    int V_full = 151936;
    int V_pruned = 0;
    int max_ctx = 2048;
    float eps = 1e-6f;
    float rope_theta = 1000000.0f;

    std::vector<int8_t> embed_q8;
    std::vector<float> embed_scales;
    std::vector<float> final_norm;
    Q4Matrix lm_head_q4;
    std::vector<QwenLayerWeights> layers;

    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
    std::vector<float> k_cache;
    std::vector<float> v_cache;

    std::vector<float> x, xn, q, k, v, attn_out, proj_out, gate, up, act;
    std::vector<float> att_scores;
    std::vector<int8_t> xq_buf;
    std::vector<float> xs_buf;
    std::vector<int8_t> lut_buf;
    float sx_batch[4];
};

static inline void apply_rope_qwen2(float* vec, int n_heads, int dh, const float* cos_p, const float* sin_p) {
    const int half = dh / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + h * dh;
        for (int i = 0; i < half; ++i) {
            float x1 = vh[i];
            float x2 = vh[i + half];
            float c = cos_p[i];
            float s = sin_p[i];
            vh[i]        = x1 * c - x2 * s;
            vh[i + half] = x2 * c + x1 * s;
        }
    }
}

static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (nbytes > 0 && std::fread(dst, 1, nbytes, f) != nbytes) {
        std::fprintf(stderr, "[QwenEngine v2] Lỗi đọc file nhị phân!\n");
    }
}

static void read_q4(FILE* f, Q4Matrix& m, int rows, int cols) {
    m.q.resize(static_cast<size_t>(rows) * (cols / 32) * 16);
    m.s.resize(static_cast<size_t>(rows) * (cols / 32));
    read_exact(f, m.q.data(), m.q.size());
    read_exact(f, m.s.data(), m.s.size() * sizeof(float));
}

static void read_t158(FILE* f, T158Matrix& m, int rows, int cols) {
    m.packed.resize(static_cast<size_t>(rows / 32) * (cols / 4) * 32);
    read_exact(f, &m.gamma, sizeof(float));
    read_exact(f, m.packed.data(), m.packed.size());
}

EXPORT void* qwen_engine_load(const char* bin_path, int max_ctx) {
    FILE* f = std::fopen(bin_path, "rb");
    if (!f) return nullptr;

    auto* eng = new QwenEngine();
    int32_t header[10];
    read_exact(f, header, sizeof(header));
    if (header[0] != 0x51574E33) {
        std::fprintf(stderr, "[QwenEngine v2] Sai định dạng file (cần v2 QWN3)!\n");
        std::fclose(f);
        delete eng;
        return nullptr;
    }
    eng->mode     = header[1];
    eng->L        = header[2];
    eng->D        = header[3];
    eng->H_q      = header[4];
    eng->H_kv     = header[5];
    eng->dh       = header[6];
    eng->FFN      = header[7];
    eng->V_full   = header[8];
    eng->V_pruned = header[9];
    eng->max_ctx  = max_ctx;

    eng->embed_q8.resize(static_cast<size_t>(eng->V_full) * eng->D);
    eng->embed_scales.resize(eng->V_full);
    read_exact(f, eng->embed_q8.data(), eng->embed_q8.size());
    read_exact(f, eng->embed_scales.data(), eng->embed_scales.size() * sizeof(float));

    eng->final_norm.resize(eng->D);
    read_exact(f, eng->final_norm.data(), eng->D * sizeof(float));
    read_q4(f, eng->lm_head_q4, eng->V_pruned, eng->D);

    const int kv_dim = eng->H_kv * eng->dh;
    eng->layers.resize(eng->L);
    for (int l = 0; l < eng->L; ++l) {
        auto& lw = eng->layers[l];
        lw.norm1.resize(eng->D);
        lw.norm2.resize(eng->D);
        lw.bq.resize(eng->D);
        lw.bk.resize(kv_dim);
        lw.bv.resize(kv_dim);
        read_exact(f, lw.norm1.data(), eng->D * sizeof(float));
        read_exact(f, lw.norm2.data(), eng->D * sizeof(float));
        read_exact(f, lw.bq.data(), eng->D * sizeof(float));
        read_exact(f, lw.bk.data(), kv_dim * sizeof(float));
        read_exact(f, lw.bv.data(), kv_dim * sizeof(float));

        if (eng->mode == 0) {
            read_q4(f, lw.q4_q,    eng->D,   eng->D);
            read_q4(f, lw.q4_k,    kv_dim,   eng->D);
            read_q4(f, lw.q4_v,    kv_dim,   eng->D);
            read_q4(f, lw.q4_o,    eng->D,   eng->D);
            read_q4(f, lw.q4_gate, eng->FFN, eng->D);
            read_q4(f, lw.q4_up,   eng->FFN, eng->D);
            read_q4(f, lw.q4_down, eng->D,   eng->FFN);
        } else {
            read_t158(f, lw.t_q,    eng->D,   eng->D);
            read_t158(f, lw.t_k,    kv_dim,   eng->D);
            read_t158(f, lw.t_v,    kv_dim,   eng->D);
            read_t158(f, lw.t_o,    eng->D,   eng->D);
            read_t158(f, lw.t_gate, eng->FFN, eng->D);
            read_t158(f, lw.t_up,   eng->FFN, eng->D);
            read_t158(f, lw.t_down, eng->D,   eng->FFN);
        }
    }
    std::fclose(f);

    const int half = eng->dh / 2;
    eng->rope_cos.resize(static_cast<size_t>(max_ctx) * half);
    eng->rope_sin.resize(static_cast<size_t>(max_ctx) * half);
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            double freq = 1.0 / std::pow(static_cast<double>(eng->rope_theta), (2.0 * i) / static_cast<double>(eng->dh));
            double ang = static_cast<double>(p) * freq;
            eng->rope_cos[p * half + i] = static_cast<float>(std::cos(ang));
            eng->rope_sin[p * half + i] = static_cast<float>(std::sin(ang));
        }
    }

    const size_t kv_total = static_cast<size_t>(eng->L) * max_ctx * kv_dim;
    eng->k_cache.assign(kv_total, 0.0f);
    eng->v_cache.assign(kv_total, 0.0f);

    const int max_dim = std::max(eng->D, eng->FFN);
    eng->x.resize(4 * eng->D);
    eng->xn.resize(4 * eng->D);
    eng->q.resize(4 * eng->D);
    eng->k.resize(4 * kv_dim);
    eng->v.resize(4 * kv_dim);
    eng->attn_out.resize(4 * eng->D);
    eng->proj_out.resize(4 * eng->D);
    eng->gate.resize(4 * eng->FFN);
    eng->up.resize(4 * eng->FFN);
    eng->act.resize(4 * eng->FFN);
    eng->att_scores.resize(static_cast<size_t>(eng->H_q) * max_ctx);
    eng->xq_buf.resize(4 * max_dim);
    eng->xs_buf.resize(4 * (max_dim / 32));
    eng->lut_buf.resize(4 * (max_dim / 2) * 16);

    return static_cast<void*>(eng);
}

EXPORT void qwen_engine_free(void* handle) {
    delete static_cast<QwenEngine*>(handle);
}

static void forward_micro_batch(
    QwenEngine* eng,
    const int32_t* token_ids,
    int B_cnt,
    int start_pos,
    int compute_last_logits,
    float* __restrict logits_out
) {
    const int D = eng->D;
    const int FFN = eng->FFN;
    const int H_q = eng->H_q;
    const int H_kv = eng->H_kv;
    const int dh = eng->dh;
    const int kv_dim = H_kv * dh;
    const int kv_group = H_q / H_kv;
    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
    const int lut_stride_d = (D / 2) * 16;
    const int lut_stride_ff = (FFN / 2) * 16;

    for (int u = 0; u < B_cnt; ++u) {
        const int tid = token_ids[u];
        const int8_t* erow = eng->embed_q8.data() + static_cast<size_t>(tid) * D;
        const float sc = eng->embed_scales[tid];
        float* xu = eng->x.data() + u * D;
        for (int i = 0; i < D; ++i) xu[i] = static_cast<float>(erow[i]) * sc;
    }

    for (int l = 0; l < eng->L; ++l) {
        const auto& lw = eng->layers[l];

        for (int u = 0; u < B_cnt; ++u) {
            rms_norm_avx2(eng->x.data() + u * D, lw.norm1.data(), eng->xn.data() + u * D, D, eng->eps);
        }

        if (eng->mode == 0) {
            for (int u = 0; u < B_cnt; ++u) {
                quantize_vec_q8_0(eng->xn.data() + u * D, eng->xq_buf.data() + u * D, eng->xs_buf.data() + u * (D / 32), D);
            }
            matmul_q4_0_batch_avx2(lw.q4_q.q.data(), lw.q4_q.s.data(), eng->xq_buf.data(), eng->xs_buf.data(), lw.bq.data(), eng->q.data(), B_cnt, D, D);
            matmul_q4_0_batch_avx2(lw.q4_k.q.data(), lw.q4_k.s.data(), eng->xq_buf.data(), eng->xs_buf.data(), lw.bk.data(), eng->k.data(), B_cnt, kv_dim, D);
            matmul_q4_0_batch_avx2(lw.q4_v.q.data(), lw.q4_v.s.data(), eng->xq_buf.data(), eng->xs_buf.data(), lw.bv.data(), eng->v.data(), B_cnt, kv_dim, D);
        } else {
            for (int u = 0; u < B_cnt; ++u) {
                build_tmac_luts(eng->xn.data() + u * D, eng->lut_buf.data() + u * lut_stride_d, D, eng->sx_batch[u]);
            }
            matmul_t158_batch_avx2(lw.t_q.packed.data(), eng->lut_buf.data(), eng->sx_batch, lw.t_q.gamma, lw.bq.data(), eng->q.data(), B_cnt, D, D);
            matmul_t158_batch_avx2(lw.t_k.packed.data(), eng->lut_buf.data(), eng->sx_batch, lw.t_k.gamma, lw.bk.data(), eng->k.data(), B_cnt, kv_dim, D);
            matmul_t158_batch_avx2(lw.t_v.packed.data(), eng->lut_buf.data(), eng->sx_batch, lw.t_v.gamma, lw.bv.data(), eng->v.data(), B_cnt, kv_dim, D);
        }

        float* kc_layer = eng->k_cache.data() + static_cast<size_t>(l) * eng->max_ctx * kv_dim;
        float* vc_layer = eng->v_cache.data() + static_cast<size_t>(l) * eng->max_ctx * kv_dim;

        for (int u = 0; u < B_cnt; ++u) {
            const int pos = start_pos + u;
            const float* cos_p = eng->rope_cos.data() + static_cast<size_t>(pos) * (dh / 2);
            const float* sin_p = eng->rope_sin.data() + static_cast<size_t>(pos) * (dh / 2);
            float* qu = eng->q.data() + u * D;
            float* ku = eng->k.data() + u * kv_dim;
            float* vu = eng->v.data() + u * kv_dim;

            apply_rope_qwen2(qu, H_q, dh, cos_p, sin_p);
            apply_rope_qwen2(ku, H_kv, dh, cos_p, sin_p);
            std::memcpy(kc_layer + static_cast<size_t>(pos) * kv_dim, ku, kv_dim * sizeof(float));
            std::memcpy(vc_layer + static_cast<size_t>(pos) * kv_dim, vu, kv_dim * sizeof(float));

            float* attn_u = eng->attn_out.data() + u * D;
            #pragma omp parallel for schedule(static)
            for (int h = 0; h < H_q; ++h) {
                const float* qh = qu + h * dh;
                const int kvh = h / kv_group;
                float* scores = eng->att_scores.data() + static_cast<size_t>(h) * eng->max_ctx;

                float max_s = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = kc_layer + static_cast<size_t>(t) * kv_dim + kvh * dh;
                    __m256 dacc = _mm256_setzero_ps();
                    for (int j = 0; j < dh; j += 8) {
                        dacc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + j), _mm256_loadu_ps(kh + j), dacc);
                    }
                    float s = hsum256_ps(dacc) * inv_sqrt_dh;
                    scores[t] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_exp = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    float e = std::exp(scores[t] - max_s);
                    scores[t] = e;
                    sum_exp += e;
                }
                float inv_sum = 1.0f / sum_exp;
                float* oh = attn_u + h * dh;
                std::memset(oh, 0, dh * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    __m256 vw = _mm256_set1_ps(scores[t] * inv_sum);
                    const float* vh = vc_layer + static_cast<size_t>(t) * kv_dim + kvh * dh;
                    for (int j = 0; j < dh; j += 8) {
                        __m256 cur = _mm256_loadu_ps(oh + j);
                        _mm256_storeu_ps(oh + j, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + j), cur));
                    }
                }
            }
        }

        if (eng->mode == 0) {
            for (int u = 0; u < B_cnt; ++u) {
                quantize_vec_q8_0(eng->attn_out.data() + u * D, eng->xq_buf.data() + u * D, eng->xs_buf.data() + u * (D / 32), D);
            }
            matmul_q4_0_batch_avx2(lw.q4_o.q.data(), lw.q4_o.s.data(), eng->xq_buf.data(), eng->xs_buf.data(), nullptr, eng->proj_out.data(), B_cnt, D, D);
        } else {
            for (int u = 0; u < B_cnt; ++u) {
                build_tmac_luts(eng->attn_out.data() + u * D, eng->lut_buf.data() + u * lut_stride_d, D, eng->sx_batch[u]);
            }
            matmul_t158_batch_avx2(lw.t_o.packed.data(), eng->lut_buf.data(), eng->sx_batch, lw.t_o.gamma, nullptr, eng->proj_out.data(), B_cnt, D, D);
        }
        for (int i = 0; i < B_cnt * D; ++i) eng->x[i] += eng->proj_out[i];

        for (int u = 0; u < B_cnt; ++u) {
            rms_norm_avx2(eng->x.data() + u * D, lw.norm2.data(), eng->xn.data() + u * D, D, eng->eps);
        }
        if (eng->mode == 0) {
            for (int u = 0; u < B_cnt; ++u) {
                quantize_vec_q8_0(eng->xn.data() + u * D, eng->xq_buf.data() + u * D, eng->xs_buf.data() + u * (D / 32), D);
            }
            matmul_q4_0_batch_avx2(lw.q4_gate.q.data(), lw.q4_gate.s.data(), eng->xq_buf.data(), eng->xs_buf.data(), nullptr, eng->gate.data(), B_cnt, FFN, D);
            matmul_q4_0_batch_avx2(lw.q4_up.q.data(),   lw.q4_up.s.data(),   eng->xq_buf.data(), eng->xs_buf.data(), nullptr, eng->up.data(),   B_cnt, FFN, D);
        } else {
            for (int u = 0; u < B_cnt; ++u) {
                build_tmac_luts(eng->xn.data() + u * D, eng->lut_buf.data() + u * lut_stride_d, D, eng->sx_batch[u]);
            }
            matmul_t158_batch_avx2(lw.t_gate.packed.data(), eng->lut_buf.data(), eng->sx_batch, lw.t_gate.gamma, nullptr, eng->gate.data(), B_cnt, FFN, D);
            matmul_t158_batch_avx2(lw.t_up.packed.data(),   eng->lut_buf.data(), eng->sx_batch, lw.t_up.gamma,   nullptr, eng->up.data(),   B_cnt, FFN, D);
        }

        for (int i = 0; i < B_cnt * FFN; ++i) {
            float g = eng->gate[i];
            eng->act[i] = (g / (1.0f + std::exp(-g))) * eng->up[i];
        }

        if (eng->mode == 0) {
            for (int u = 0; u < B_cnt; ++u) {
                quantize_vec_q8_0(eng->act.data() + u * FFN, eng->xq_buf.data() + u * FFN, eng->xs_buf.data() + u * (FFN / 32), FFN);
            }
            matmul_q4_0_batch_avx2(lw.q4_down.q.data(), lw.q4_down.s.data(), eng->xq_buf.data(), eng->xs_buf.data(), nullptr, eng->proj_out.data(), B_cnt, D, FFN);
        } else {
            for (int u = 0; u < B_cnt; ++u) {
                build_tmac_luts(eng->act.data() + u * FFN, eng->lut_buf.data() + u * lut_stride_ff, FFN, eng->sx_batch[u]);
            }
            matmul_t158_batch_avx2(lw.t_down.packed.data(), eng->lut_buf.data(), eng->sx_batch, lw.t_down.gamma, nullptr, eng->proj_out.data(), B_cnt, D, FFN);
        }
        for (int i = 0; i < B_cnt * D; ++i) eng->x[i] += eng->proj_out[i];
    }

    if (compute_last_logits && logits_out != nullptr) {
        const float* x_last = eng->x.data() + (B_cnt - 1) * D;
        rms_norm_avx2(x_last, eng->final_norm.data(), eng->xn.data(), D, eng->eps);
        quantize_vec_q8_0(eng->xn.data(), eng->xq_buf.data(), eng->xs_buf.data(), D);
        matmul_q4_0_batch_avx2(
            eng->lm_head_q4.q.data(),
            eng->lm_head_q4.s.data(),
            eng->xq_buf.data(),
            eng->xs_buf.data(),
            nullptr,
            logits_out,
            1,
            eng->V_pruned,
            D
        );
    }
}

EXPORT void qwen_engine_forward_token(
    void* handle,
    int token_id,
    int pos,
    int compute_logits,
    float* __restrict logits_out
) {
    int32_t tid = static_cast<int32_t>(token_id);
    forward_micro_batch(static_cast<QwenEngine*>(handle), &tid, 1, pos, compute_logits, logits_out);
}

EXPORT void qwen_engine_prefill_tokens(
    void* handle,
    const int32_t* __restrict token_ids,
    int n_tokens,
    int start_pos,
    float* __restrict logits_out
) {
    auto* eng = static_cast<QwenEngine*>(handle);
    for (int off = 0; off < n_tokens; off += 4) {
        const int cnt = std::min(4, n_tokens - off);
        const int is_last = (off + cnt >= n_tokens) ? 1 : 0;
        forward_micro_batch(eng, token_ids + off, cnt, start_pos + off, is_last, is_last ? logits_out : nullptr);
    }
}
