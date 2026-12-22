#include <immintrin.h>
#include <cmath>
#include <cstdint>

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

EXPORT void plastic_step_scalar(
    const float* __restrict q_raw,
    const float* __restrict k_raw,
    const float* __restrict v_in,
    const float* __restrict alpha_in,
    const float* __restrict eta_in,
    const float* __restrict norm_w,
    float* __restrict W_state,
    float* __restrict out_buf,
    int H,
    int dh
) {
    float q_norm[256];
    float k_norm[256];
    float pred[256];

    for (int h = 0; h < H; ++h) {
        const float* qh = q_raw + h * dh;
        const float* kh = k_raw + h * dh;
        const float* vh = v_in  + h * dh;
        float* Wh       = W_state + h * dh * dh;
        float* oh       = out_buf + h * dh;
        float alpha = alpha_in[h];
        float eta   = eta_in[h];

        float qsq = 0.0f, ksq = 0.0f;
        for (int j = 0; j < dh; ++j) {
            qsq += qh[j] * qh[j];
            ksq += kh[j] * kh[j];
        }
        float inv_q = 1.0f / std::sqrt(qsq + 1e-12f);
        float inv_k = 1.0f / std::sqrt(ksq + 1e-12f);
        for (int j = 0; j < dh; ++j) {
            q_norm[j] = qh[j] * inv_q;
            k_norm[j] = kh[j] * inv_k;
        }

        for (int i = 0; i < dh; ++i) {
            float s = 0.0f;
            const float* row = Wh + i * dh;
            for (int j = 0; j < dh; ++j) s += row[j] * k_norm[j];
            pred[i] = alpha * s;
        }

        for (int i = 0; i < dh; ++i) {
            float u_i = (vh[i] - pred[i]) * eta;
            float* row = Wh + i * dh;
            for (int j = 0; j < dh; ++j) {
                row[j] = alpha * row[j] + u_i * k_norm[j];
            }
        }

        float osq = 0.0f;
        for (int i = 0; i < dh; ++i) {
            float s = 0.0f;
            const float* row = Wh + i * dh;
            for (int j = 0; j < dh; ++j) s += row[j] * q_norm[j];
            oh[i] = s;
            osq += s * s;
        }
        float inv_rms = 1.0f / std::sqrt(osq / static_cast<float>(dh) + 1e-6f);
        for (int i = 0; i < dh; ++i) {
            oh[i] = oh[i] * inv_rms * norm_w[i];
        }
    }
}

static inline void plastic_step_avx2_inner(
    const float* __restrict q_raw,
    const float* __restrict k_raw,
    const float* __restrict v_in,
    const float* __restrict alpha_in,
    const float* __restrict eta_in,
    const float* __restrict norm_w,
    float* __restrict W_state,
    float* __restrict out_buf,
    int H,
    int dh
) {

    alignas(32) float q_norm[128];
    alignas(32) float k_norm[128];

    for (int h = 0; h < H; ++h) {
        const float* qh = q_raw + h * dh;
        const float* kh = k_raw + h * dh;
        const float* vh = v_in  + h * dh;
        float* Wh       = W_state + h * dh * dh;
        float* oh       = out_buf + h * dh;

        const float alpha = alpha_in[h];
        const float eta   = eta_in[h];
        const __m256 v_alpha = _mm256_set1_ps(alpha);

        __m256 acc_q = _mm256_setzero_ps();
        __m256 acc_k = _mm256_setzero_ps();
        for (int j = 0; j < dh; j += 8) {
            __m256 vq = _mm256_loadu_ps(qh + j);
            __m256 vk = _mm256_loadu_ps(kh + j);
            acc_q = _mm256_fmadd_ps(vq, vq, acc_q);
            acc_k = _mm256_fmadd_ps(vk, vk, acc_k);
        }
        float inv_q = 1.0f / std::sqrt(hsum256_ps(acc_q) + 1e-12f);
        float inv_k = 1.0f / std::sqrt(hsum256_ps(acc_k) + 1e-12f);
        __m256 v_inv_q = _mm256_set1_ps(inv_q);
        __m256 v_inv_k = _mm256_set1_ps(inv_k);

        for (int j = 0; j < dh; j += 8) {
            _mm256_store_ps(q_norm + j, _mm256_mul_ps(_mm256_loadu_ps(qh + j), v_inv_q));
            _mm256_store_ps(k_norm + j, _mm256_mul_ps(_mm256_loadu_ps(kh + j), v_inv_k));
        }

        float osq = 0.0f;

        if (dh == 64) {
            for (int i = 0; i < 64; ++i) {
                float* row = Wh + i * 64;

                __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(row +  0), v_alpha);
                __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(row +  8), v_alpha);
                __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(row + 16), v_alpha);
                __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(row + 24), v_alpha);
                __m256 r4 = _mm256_mul_ps(_mm256_loadu_ps(row + 32), v_alpha);
                __m256 r5 = _mm256_mul_ps(_mm256_loadu_ps(row + 40), v_alpha);
                __m256 r6 = _mm256_mul_ps(_mm256_loadu_ps(row + 48), v_alpha);
                __m256 r7 = _mm256_mul_ps(_mm256_loadu_ps(row + 56), v_alpha);

                __m256 p0 = _mm256_mul_ps(r0, _mm256_load_ps(k_norm +  0));
                __m256 p1 = _mm256_mul_ps(r1, _mm256_load_ps(k_norm +  8));
                __m256 p2 = _mm256_mul_ps(r2, _mm256_load_ps(k_norm + 16));
                __m256 p3 = _mm256_mul_ps(r3, _mm256_load_ps(k_norm + 24));
                p0 = _mm256_fmadd_ps(r4, _mm256_load_ps(k_norm + 32), p0);
                p1 = _mm256_fmadd_ps(r5, _mm256_load_ps(k_norm + 40), p1);
                p2 = _mm256_fmadd_ps(r6, _mm256_load_ps(k_norm + 48), p2);
                p3 = _mm256_fmadd_ps(r7, _mm256_load_ps(k_norm + 56), p3);
                float pred_i = hsum256_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)));

                __m256 vu = _mm256_set1_ps((vh[i] - pred_i) * eta);

                r0 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm +  0), r0);
                r1 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm +  8), r1);
                r2 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + 16), r2);
                r3 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + 24), r3);
                r4 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + 32), r4);
                r5 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + 40), r5);
                r6 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + 48), r6);
                r7 = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + 56), r7);

                _mm256_storeu_ps(row +  0, r0);
                _mm256_storeu_ps(row +  8, r1);
                _mm256_storeu_ps(row + 16, r2);
                _mm256_storeu_ps(row + 24, r3);
                _mm256_storeu_ps(row + 32, r4);
                _mm256_storeu_ps(row + 40, r5);
                _mm256_storeu_ps(row + 48, r6);
                _mm256_storeu_ps(row + 56, r7);

                __m256 o0 = _mm256_mul_ps(r0, _mm256_load_ps(q_norm +  0));
                __m256 o1 = _mm256_mul_ps(r1, _mm256_load_ps(q_norm +  8));
                __m256 o2 = _mm256_mul_ps(r2, _mm256_load_ps(q_norm + 16));
                __m256 o3 = _mm256_mul_ps(r3, _mm256_load_ps(q_norm + 24));
                o0 = _mm256_fmadd_ps(r4, _mm256_load_ps(q_norm + 32), o0);
                o1 = _mm256_fmadd_ps(r5, _mm256_load_ps(q_norm + 40), o1);
                o2 = _mm256_fmadd_ps(r6, _mm256_load_ps(q_norm + 48), o2);
                o3 = _mm256_fmadd_ps(r7, _mm256_load_ps(q_norm + 56), o3);
                float oi = hsum256_ps(_mm256_add_ps(_mm256_add_ps(o0, o1), _mm256_add_ps(o2, o3)));
                oh[i] = oi;
                osq += oi * oi;
            }
        } else if (dh == 32) {

            __m256 k0 = _mm256_load_ps(k_norm +  0);
            __m256 k1 = _mm256_load_ps(k_norm +  8);
            __m256 k2 = _mm256_load_ps(k_norm + 16);
            __m256 k3 = _mm256_load_ps(k_norm + 24);
            __m256 q0 = _mm256_load_ps(q_norm +  0);
            __m256 q1 = _mm256_load_ps(q_norm +  8);
            __m256 q2 = _mm256_load_ps(q_norm + 16);
            __m256 q3 = _mm256_load_ps(q_norm + 24);

            for (int i = 0; i < 32; ++i) {
                float* row = Wh + i * 32;
                __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(row +  0), v_alpha);
                __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(row +  8), v_alpha);
                __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(row + 16), v_alpha);
                __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(row + 24), v_alpha);

                __m256 p01 = _mm256_fmadd_ps(r0, k0, _mm256_mul_ps(r1, k1));
                __m256 p23 = _mm256_fmadd_ps(r2, k2, _mm256_mul_ps(r3, k3));
                float pred_i = hsum256_ps(_mm256_add_ps(p01, p23));

                __m256 vu = _mm256_set1_ps((vh[i] - pred_i) * eta);
                r0 = _mm256_fmadd_ps(vu, k0, r0);
                r1 = _mm256_fmadd_ps(vu, k1, r1);
                r2 = _mm256_fmadd_ps(vu, k2, r2);
                r3 = _mm256_fmadd_ps(vu, k3, r3);

                _mm256_storeu_ps(row +  0, r0);
                _mm256_storeu_ps(row +  8, r1);
                _mm256_storeu_ps(row + 16, r2);
                _mm256_storeu_ps(row + 24, r3);

                __m256 o01 = _mm256_fmadd_ps(r0, q0, _mm256_mul_ps(r1, q1));
                __m256 o23 = _mm256_fmadd_ps(r2, q2, _mm256_mul_ps(r3, q3));
                float oi = hsum256_ps(_mm256_add_ps(o01, o23));
                oh[i] = oi;
                osq += oi * oi;
            }
        } else {

            for (int i = 0; i < dh; ++i) {
                float* row = Wh + i * dh;
                __m256 pacc = _mm256_setzero_ps();
                for (int j = 0; j < dh; j += 8) {
                    __m256 r = _mm256_mul_ps(_mm256_loadu_ps(row + j), v_alpha);
                    pacc = _mm256_fmadd_ps(r, _mm256_load_ps(k_norm + j), pacc);
                }
                __m256 vu = _mm256_set1_ps((vh[i] - hsum256_ps(pacc)) * eta);
                __m256 oacc = _mm256_setzero_ps();
                for (int j = 0; j < dh; j += 8) {
                    __m256 r = _mm256_fmadd_ps(vu, _mm256_load_ps(k_norm + j),
                                               _mm256_mul_ps(_mm256_loadu_ps(row + j), v_alpha));
                    _mm256_storeu_ps(row + j, r);
                    oacc = _mm256_fmadd_ps(r, _mm256_load_ps(q_norm + j), oacc);
                }
                float oi = hsum256_ps(oacc);
                oh[i] = oi;
                osq += oi * oi;
            }
        }

        __m256 v_inv_rms = _mm256_set1_ps(1.0f / std::sqrt(osq / static_cast<float>(dh) + 1e-6f));
        for (int i = 0; i < dh; i += 8) {
            __m256 vo = _mm256_loadu_ps(oh + i);
            __m256 vw = _mm256_loadu_ps(norm_w + i);
            _mm256_storeu_ps(oh + i, _mm256_mul_ps(_mm256_mul_ps(vo, v_inv_rms), vw));
        }
    }
}

EXPORT void plastic_step_avx2(
    const float* __restrict q_raw,
    const float* __restrict k_raw,
    const float* __restrict v_in,
    const float* __restrict alpha_in,
    const float* __restrict eta_in,
    const float* __restrict norm_w,
    float* __restrict W_state,
    float* __restrict out_buf,
    int H,
    int dh
) {
    plastic_step_avx2_inner(q_raw, k_raw, v_in, alpha_in, eta_in, norm_w, W_state, out_buf, H, dh);
}

EXPORT void plastic_scan_avx2(
    const float* __restrict q_seq,
    const float* __restrict k_seq,
    const float* __restrict v_seq,
    const float* __restrict alpha_seq,
    const float* __restrict eta_seq,
    const float* __restrict norm_w,
    float* __restrict W_state,
    float* __restrict out_seq,
    int T,
    int H,
    int dh
) {
    const int D = H * dh;
    for (int t = 0; t < T; ++t) {
        plastic_step_avx2_inner(
            q_seq + t * D,
            k_seq + t * D,
            v_seq + t * D,
            alpha_seq + t * H,
            eta_seq + t * H,
            norm_w,
            W_state,
            out_seq + t * D,
            H,
            dh
        );
    }
}
