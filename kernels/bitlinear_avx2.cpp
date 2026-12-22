#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

EXPORT void pack_ternary_tmac(
    const int8_t* __restrict W_q,
    uint8_t* __restrict W_packed,
    int M,
    int K
) {
    const int nb_m = M / 32;
    const int nb_k = K / 4;

    #pragma omp parallel for schedule(static)
    for (int bm = 0; bm < nb_m; ++bm) {
        for (int bk = 0; bk < nb_k; ++bk) {
            uint8_t* dst = W_packed + (static_cast<size_t>(bm) * nb_k + bk) * 32;
            const int k0 = bk * 4;
            for (int r = 0; r < 32; ++r) {
                const int8_t* row = W_q + static_cast<size_t>(bm * 32 + r) * K + k0;

                uint8_t lo = static_cast<uint8_t>((row[0] + 1) * 3 + (row[1] + 1));

                uint8_t hi = static_cast<uint8_t>((row[2] + 1) * 3 + (row[3] + 1));
                dst[r] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

EXPORT void bitlinear_gemv_scalar(
    const int8_t* __restrict W_q,
    const float* __restrict x_fp32,
    float* __restrict y_out,
    float gamma,
    int M,
    int K
) {

    float max_abs = 1e-6f;
    for (int j = 0; j < K; ++j) {
        float a = std::fabs(x_fp32[j]);
        if (a > max_abs) max_abs = a;
    }
    const float inv_sx = 63.0f / max_abs;
    const float total_scale = gamma * (max_abs / 63.0f);

    std::vector<int8_t> xq(K);
    for (int j = 0; j < K; ++j) {
        int v = static_cast<int>(std::lrintf(x_fp32[j] * inv_sx));
        xq[j] = static_cast<int8_t>(std::max(-63, std::min(63, v)));
    }

    for (int i = 0; i < M; ++i) {
        const int8_t* row = W_q + static_cast<size_t>(i) * K;
        int32_t acc = 0;
        for (int j = 0; j < K; ++j) {

            if (row[j] == 1) acc += xq[j];
            else if (row[j] == -1) acc -= xq[j];
        }
        y_out[i] = static_cast<float>(acc) * total_scale;
    }
}

static inline void build_tmac_luts(
    const float* __restrict x_fp32,
    int8_t* __restrict luts,
    int K,
    float& out_sx
) {

    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int j = 0;
    for (; j + 7 < K; j += 8) {
        __m256 vx = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x_fp32 + j));
        vmax = _mm256_max_ps(vmax, vx);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float max_abs = 1e-6f;
    for (int t = 0; t < 8; ++t) if (tmp[t] > max_abs) max_abs = tmp[t];
    for (; j < K; ++j) {
        float a = std::fabs(x_fp32[j]);
        if (a > max_abs) max_abs = a;
    }

    const float inv_sx = 63.0f / max_abs;
    out_sx = max_abs / 63.0f;

    const int n_pairs = K / 2;
    for (int p = 0; p < n_pairs; ++p) {
        int x0 = static_cast<int>(std::lrintf(x_fp32[2 * p] * inv_sx));
        int x1 = static_cast<int>(std::lrintf(x_fp32[2 * p + 1] * inv_sx));
        x0 = std::max(-63, std::min(63, x0));
        x1 = std::max(-63, std::min(63, x1));

        int8_t* lut = luts + p * 16;

        lut[0] = static_cast<int8_t>(-x0 - x1);
        lut[1] = static_cast<int8_t>(-x0     );
        lut[2] = static_cast<int8_t>(-x0 + x1);
        lut[3] = static_cast<int8_t>(    - x1);
        lut[4] = static_cast<int8_t>(  0     );
        lut[5] = static_cast<int8_t>(    + x1);
        lut[6] = static_cast<int8_t>(+x0 - x1);
        lut[7] = static_cast<int8_t>(+x0     );
        lut[8] = static_cast<int8_t>(+x0 + x1);

        lut[9] = lut[10] = lut[11] = lut[12] = lut[13] = lut[14] = lut[15] = 0;
    }
}

static void bitlinear_gemv_tmac_with_lut(
    const uint8_t* __restrict W_packed,
    const int8_t* __restrict luts,
    float* __restrict y_out,
    float total_scale,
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

                __m256i packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_block + bk * 32)
                );

                __m256i idx_lo = _mm256_and_si256(packed, mask_lo);
                __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo);

                __m256i lut0 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(luts + (2 * bk) * 16))
                );
                __m256i lut1 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(luts + (2 * bk + 1) * 16))
                );

                __m256i r0 = _mm256_shuffle_epi8(lut0, idx_lo);
                __m256i r1 = _mm256_shuffle_epi8(lut1, idx_hi);

                __m256i r0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r0));
                __m256i r0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r0, 1));
                __m256i r1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r1));
                __m256i r1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r1, 1));

                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_add_epi16(r0_lo, r1_lo));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_add_epi16(r0_hi, r1_hi));
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));
        }

        const __m256 vscale = _mm256_set1_ps(total_scale);
        float* dst = y_out + bm * 32;
        _mm256_storeu_ps(dst +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_0), vscale));
        _mm256_storeu_ps(dst +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_1), vscale));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_2), vscale));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32_3), vscale));
    }
}

EXPORT void bitlinear_gemv_tmac_avx2(
    const uint8_t* __restrict W_packed,
    const float* __restrict x_fp32,
    float* __restrict y_out,
    float gamma,
    int M,
    int K
) {
    alignas(32) int8_t stack_luts[32768];
    std::vector<int8_t> heap_luts;
    int8_t* luts = stack_luts;
    const size_t lut_bytes = static_cast<size_t>(K / 2) * 16;
    if (lut_bytes > sizeof(stack_luts)) {
        heap_luts.resize(lut_bytes);
        luts = heap_luts.data();
    }

    float sx = 1.0f;
    build_tmac_luts(x_fp32, luts, K, sx);
    bitlinear_gemv_tmac_with_lut(W_packed, luts, y_out, gamma * sx, M, K);
}

EXPORT void run_bit_moe_layers_avx2(
    const uint8_t* __restrict W_qkvg_all,
    const uint8_t* __restrict W_out_all,
    const uint8_t* __restrict W_exp_gu_all,
    const uint8_t* __restrict W_exp_dn_all,
    const int32_t* __restrict active_ids,
    float* __restrict x_buf,
    float* __restrict qkvg_buf,
    float* __restrict mid_buf,
    float* __restrict act_buf,
    float* __restrict tmp_out,
    int L,
    int D,
    int DFF,
    int E_total,
    int K_active
) {
    alignas(32) int8_t luts_d[32768];
    alignas(32) int8_t luts_ff[32768];

    const size_t sz_qkvg   = static_cast<size_t>(4 * D / 32) * (D / 4) * 32;
    const size_t sz_out    = static_cast<size_t>(D / 32) * (D / 4) * 32;
    const size_t sz_exp_gu = static_cast<size_t>(2 * DFF / 32) * (D / 4) * 32;
    const size_t sz_exp_dn = static_cast<size_t>(D / 32) * (DFF / 4) * 32;

    const float gamma = 0.05f;

    for (int l = 0; l < L; ++l) {

        float sx = 1.0f;
        build_tmac_luts(x_buf, luts_d, D, sx);
        bitlinear_gemv_tmac_with_lut(W_qkvg_all + l * sz_qkvg, luts_d, qkvg_buf, gamma * sx, 4 * D, D);

        build_tmac_luts(qkvg_buf, luts_d, D, sx);
        bitlinear_gemv_tmac_with_lut(W_out_all + l * sz_out, luts_d, tmp_out, gamma * sx, D, D);
        for (int i = 0; i < D; ++i) x_buf[i] += tmp_out[i];

        build_tmac_luts(x_buf, luts_d, D, sx);
        const size_t layer_exp_base_gu = static_cast<size_t>(l) * E_total * sz_exp_gu;
        const size_t layer_exp_base_dn = static_cast<size_t>(l) * E_total * sz_exp_dn;

        for (int k_idx = 0; k_idx < K_active; ++k_idx) {
            int eid = active_ids[l * K_active + k_idx];

            bitlinear_gemv_tmac_with_lut(
                W_exp_gu_all + layer_exp_base_gu + static_cast<size_t>(eid) * sz_exp_gu,
                luts_d, mid_buf, gamma * sx, 2 * DFF, D
            );

            for (int i = 0; i < DFF; ++i) {
                float g = mid_buf[i];
                float sig = 1.0f / (1.0f + std::exp(-g));
                act_buf[i] = (g * sig) * mid_buf[DFF + i];
            }

            float sx_ff = 1.0f;
            build_tmac_luts(act_buf, luts_ff, DFF, sx_ff);
            bitlinear_gemv_tmac_with_lut(
                W_exp_dn_all + layer_exp_base_dn + static_cast<size_t>(eid) * sz_exp_dn,
                luts_ff, tmp_out, gamma * sx_ff, D, DFF
            );
            for (int i = 0; i < D; ++i) x_buf[i] += tmp_out[i] * (1.0f / static_cast<float>(K_active));
        }
    }
}

EXPORT void bitlinear_gemm_prefill_avx2(
    const uint8_t* __restrict W_packed,
    const float* __restrict X_fp32,
    float* __restrict Y_out,
    float gamma,
    int T,
    int M,
    int K
) {
    const int nb_m = M / 32;
    const int nb_k = K / 4;
    const int lut_stride = (K / 2) * 16;

    std::vector<int8_t> all_luts(static_cast<size_t>(T) * lut_stride);
    std::vector<float> all_scales(T);

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        float sx = 1.0f;
        build_tmac_luts(X_fp32 + static_cast<size_t>(t) * K,
                        all_luts.data() + static_cast<size_t>(t) * lut_stride,
                        K, sx);
        all_scales[t] = gamma * sx;
    }

    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    #pragma omp parallel for schedule(static)
    for (int bm = 0; bm < nb_m; ++bm) {
        const uint8_t* w_block = W_packed + static_cast<size_t>(bm) * nb_k * 32;

        for (int t0 = 0; t0 < T; t0 += 4) {
            const int t_cnt = std::min(4, T - t0);

            __m256i acc32[4][4];
            for (int u = 0; u < t_cnt; ++u) {
                acc32[u][0] = _mm256_setzero_si256();
                acc32[u][1] = _mm256_setzero_si256();
                acc32[u][2] = _mm256_setzero_si256();
                acc32[u][3] = _mm256_setzero_si256();
            }

            for (int bk_outer = 0; bk_outer < nb_k; bk_outer += 64) {
                const int bk_end = std::min(bk_outer + 64, nb_k);
                __m256i acc16_lo[4], acc16_hi[4];
                for (int u = 0; u < t_cnt; ++u) {
                    acc16_lo[u] = _mm256_setzero_si256();
                    acc16_hi[u] = _mm256_setzero_si256();
                }

                for (int bk = bk_outer; bk < bk_end; ++bk) {

                    __m256i packed = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(w_block + bk * 32)
                    );
                    __m256i idx_lo = _mm256_and_si256(packed, mask_lo);
                    __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo);

                    for (int u = 0; u < t_cnt; ++u) {
                        const int8_t* lt = all_luts.data() + static_cast<size_t>(t0 + u) * lut_stride;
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

                for (int u = 0; u < t_cnt; ++u) {
                    acc32[u][0] = _mm256_add_epi32(acc32[u][0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo[u])));
                    acc32[u][1] = _mm256_add_epi32(acc32[u][1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo[u], 1)));
                    acc32[u][2] = _mm256_add_epi32(acc32[u][2], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi[u])));
                    acc32[u][3] = _mm256_add_epi32(acc32[u][3], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi[u], 1)));
                }
            }

            for (int u = 0; u < t_cnt; ++u) {
                const __m256 vscale = _mm256_set1_ps(all_scales[t0 + u]);
                float* dst = Y_out + static_cast<size_t>(t0 + u) * M + bm * 32;
                _mm256_storeu_ps(dst +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][0]), vscale));
                _mm256_storeu_ps(dst +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][1]), vscale));
                _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][2]), vscale));
                _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(acc32[u][3]), vscale));
            }
        }
    }
}
