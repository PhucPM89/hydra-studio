#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <malloc.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define EXPORT extern "C" __declspec(dllexport)

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_EVENT_COMMAND_EXECUTION_STATUS 0x11D3
#define CL_COMPLETE 0

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef void* cl_platform_id;
typedef void* cl_device_id;
typedef void* cl_context;
typedef void* cl_command_queue;
typedef void* cl_mem;
typedef void* cl_program;
typedef void* cl_kernel;
typedef void* cl_event;

typedef cl_int (__stdcall *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (__stdcall *pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (__stdcall *pfn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_context (__stdcall *pfn_clCreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
typedef cl_command_queue (__stdcall *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
typedef cl_mem (__stdcall *pfn_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
typedef cl_int (__stdcall *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (__stdcall *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_program (__stdcall *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (__stdcall *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (__stdcall *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_kernel (__stdcall *pfn_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (__stdcall *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_int (__stdcall *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (__stdcall *pfn_clFlush)(cl_command_queue);
typedef cl_int (__stdcall *pfn_clFinish)(cl_command_queue);
typedef cl_int (__stdcall *pfn_clWaitForEvents)(cl_uint, const cl_event*);
typedef cl_int (__stdcall *pfn_clGetEventInfo)(cl_event, cl_uint, size_t, void*, size_t*);
typedef cl_int (__stdcall *pfn_clReleaseEvent)(cl_event);
typedef cl_int (__stdcall *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (__stdcall *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (__stdcall *pfn_clReleaseProgram)(cl_program);
typedef cl_int (__stdcall *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (__stdcall *pfn_clReleaseContext)(cl_context);

struct CLApi {
    HMODULE mod = nullptr;
    pfn_clGetPlatformIDs GetPlatformIDs = nullptr;
    pfn_clGetDeviceIDs GetDeviceIDs = nullptr;
    pfn_clGetDeviceInfo GetDeviceInfo = nullptr;
    pfn_clCreateContext CreateContext = nullptr;
    pfn_clCreateCommandQueue CreateCommandQueue = nullptr;
    pfn_clCreateBuffer CreateBuffer = nullptr;
    pfn_clEnqueueWriteBuffer EnqueueWriteBuffer = nullptr;
    pfn_clEnqueueReadBuffer EnqueueReadBuffer = nullptr;
    pfn_clCreateProgramWithSource CreateProgramWithSource = nullptr;
    pfn_clBuildProgram BuildProgram = nullptr;
    pfn_clGetProgramBuildInfo GetProgramBuildInfo = nullptr;
    pfn_clCreateKernel CreateKernel = nullptr;
    pfn_clSetKernelArg SetKernelArg = nullptr;
    pfn_clEnqueueNDRangeKernel EnqueueNDRangeKernel = nullptr;
    pfn_clFlush Flush = nullptr;
    pfn_clFinish Finish = nullptr;
    pfn_clWaitForEvents WaitForEvents = nullptr;
    pfn_clGetEventInfo GetEventInfo = nullptr;
    pfn_clReleaseEvent ReleaseEvent = nullptr;
    pfn_clReleaseMemObject ReleaseMemObject = nullptr;
    pfn_clReleaseKernel ReleaseKernel = nullptr;
    pfn_clReleaseProgram ReleaseProgram = nullptr;
    pfn_clReleaseCommandQueue ReleaseCommandQueue = nullptr;
    pfn_clReleaseContext ReleaseContext = nullptr;

    bool init() {
        mod = LoadLibraryA("OpenCL.dll");
        if (!mod) return false;
        GetPlatformIDs = (pfn_clGetPlatformIDs)GetProcAddress(mod, "clGetPlatformIDs");
        GetDeviceIDs = (pfn_clGetDeviceIDs)GetProcAddress(mod, "clGetDeviceIDs");
        GetDeviceInfo = (pfn_clGetDeviceInfo)GetProcAddress(mod, "clGetDeviceInfo");
        CreateContext = (pfn_clCreateContext)GetProcAddress(mod, "clCreateContext");
        CreateCommandQueue = (pfn_clCreateCommandQueue)GetProcAddress(mod, "clCreateCommandQueue");
        CreateBuffer = (pfn_clCreateBuffer)GetProcAddress(mod, "clCreateBuffer");
        EnqueueWriteBuffer = (pfn_clEnqueueWriteBuffer)GetProcAddress(mod, "clEnqueueWriteBuffer");
        EnqueueReadBuffer = (pfn_clEnqueueReadBuffer)GetProcAddress(mod, "clEnqueueReadBuffer");
        CreateProgramWithSource = (pfn_clCreateProgramWithSource)GetProcAddress(mod, "clCreateProgramWithSource");
        BuildProgram = (pfn_clBuildProgram)GetProcAddress(mod, "clBuildProgram");
        GetProgramBuildInfo = (pfn_clGetProgramBuildInfo)GetProcAddress(mod, "clGetProgramBuildInfo");
        CreateKernel = (pfn_clCreateKernel)GetProcAddress(mod, "clCreateKernel");
        SetKernelArg = (pfn_clSetKernelArg)GetProcAddress(mod, "clSetKernelArg");
        EnqueueNDRangeKernel = (pfn_clEnqueueNDRangeKernel)GetProcAddress(mod, "clEnqueueNDRangeKernel");
        Flush = (pfn_clFlush)GetProcAddress(mod, "clFlush");
        Finish = (pfn_clFinish)GetProcAddress(mod, "clFinish");
        WaitForEvents = (pfn_clWaitForEvents)GetProcAddress(mod, "clWaitForEvents");
        GetEventInfo = (pfn_clGetEventInfo)GetProcAddress(mod, "clGetEventInfo");
        ReleaseEvent = (pfn_clReleaseEvent)GetProcAddress(mod, "clReleaseEvent");
        ReleaseMemObject = (pfn_clReleaseMemObject)GetProcAddress(mod, "clReleaseMemObject");
        ReleaseKernel = (pfn_clReleaseKernel)GetProcAddress(mod, "clReleaseKernel");
        ReleaseProgram = (pfn_clReleaseProgram)GetProcAddress(mod, "clReleaseProgram");
        ReleaseCommandQueue = (pfn_clReleaseCommandQueue)GetProcAddress(mod, "clReleaseCommandQueue");
        ReleaseContext = (pfn_clReleaseContext)GetProcAddress(mod, "clReleaseContext");
        return GetPlatformIDs && CreateContext && BuildProgram && EnqueueNDRangeKernel;
    }
};

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static float FP16_LUT[65536];
static bool FP16_LUT_READY = false;

static void init_fp16_lut() {
    if (FP16_LUT_READY) return;
    for (int i = 0; i < 65536; ++i) FP16_LUT[i] = fp16_to_fp32((uint16_t)i);
    FP16_LUT_READY = true;
}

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

static inline void quantize_vec_q8_0(const float* __restrict x, int8_t* __restrict xq, float* __restrict xs, int K) {
    const int nb_k = K / 32;
    for (int b = 0; b < nb_k; ++b) {
        const float* blk = x + b * 32;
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
            int v = (int)std::lrintf(blk[j] * id);
            dst[j] = (int8_t)std::max(-127, std::min(127, v));
        }
    }
}

EXPORT void quantize_matrix_q4_fp16s(
    const float* __restrict W_fp32,
    uint8_t* __restrict q_data,
    uint16_t* __restrict scales_fp16,
    int M,
    int K
) {
    const int nb_k = K / 32;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* row = W_fp32 + (size_t)i * K;
        uint8_t* q_row = q_data + (size_t)i * nb_k * 16;
        uint16_t* s_row = scales_fp16 + (size_t)i * nb_k;
        for (int b = 0; b < nb_k; ++b) {
            const float* blk = row + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(blk[j]);
                if (a > amax) amax = a;
            }
            float d = amax / 7.0f;
            uint16_t h = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(h);
            float id = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;
            s_row[b] = h;
            uint8_t* dst = q_row + b * 16;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int)std::lrintf(blk[j] * id);
                int q1 = (int)std::lrintf(blk[j + 16] * id);
                q0 = std::max(-8, std::min(7, q0)) + 8;
                q1 = std::max(-8, std::min(7, q1)) + 8;
                dst[j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
}

EXPORT void convert_matrix_q4_to_q3(
    const uint8_t* __restrict q4_data,
    const uint16_t* __restrict s4_fp16,
    uint8_t* __restrict q3_data,
    uint16_t* __restrict s3_fp16,
    int M,
    int K
) {
    init_fp16_lut();
    const int nb_k = K / 32;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const uint8_t* src_q = q4_data + (size_t)i * nb_k * 16;
        const uint16_t* src_s = s4_fp16 + (size_t)i * nb_k;
        uint8_t* dst_q = q3_data + (size_t)i * nb_k * 12;
        uint16_t* dst_s = s3_fp16 + (size_t)i * nb_k;
        float blk[32];
        for (int b = 0; b < nb_k; ++b) {
            float sc4 = FP16_LUT[src_s[b]];
            const uint8_t* pq = src_q + b * 16;
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float v0 = (float)((int)(pq[j] & 0x0Fu) - 8) * sc4;
                float v1 = (float)((int)((pq[j] >> 4) & 0x0Fu) - 8) * sc4;
                blk[j] = v0;
                blk[j + 16] = v1;
                float a0 = std::fabs(v0), a1 = std::fabs(v1);
                if (a0 > amax) amax = a0;
                if (a1 > amax) amax = a1;
            }
            float d3 = amax / 3.0f;
            uint16_t h3 = fp32_to_fp16(d3);
            float d3_eff = FP16_LUT[h3];
            float inv_d3 = (d3_eff > 1e-12f) ? (1.0f / d3_eff) : 0.0f;
            dst_s[b] = h3;

            uint8_t* q2 = dst_q + b * 12;
            uint32_t qh = 0;
            for (int j = 0; j < 8; ++j) q2[j] = 0;
            for (int j = 0; j < 32; ++j) {
                int qi = (int)std::lrintf(blk[j] * inv_d3);
                qi = std::max(-4, std::min(3, qi)) + 4;
                q2[j >> 2] |= (uint8_t)((qi & 3) << ((j & 3) * 2));
                if (qi & 4) qh |= (1u << j);
            }
            std::memcpy(q2 + 8, &qh, 4);
        }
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
        const float* src = emb_fp32 + (size_t)r * D;
        int8_t* dst = emb_q8 + (size_t)r * D;
        float amax = 1e-8f;
        for (int j = 0; j < D; ++j) {
            float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = 127.0f / amax;
        emb_scales[r] = d;
        for (int j = 0; j < D; ++j) {
            int v = (int)std::lrintf(src[j] * id);
            dst[j] = (int8_t)std::max(-127, std::min(127, v));
        }
    }
}

static inline __m256i unpack_q3_block_i8(const uint8_t* blk12) {
    uint64_t q2_64;
    uint32_t qh;
    std::memcpy(&q2_64, blk12, 8);
    std::memcpy(&qh, blk12 + 8, 4);

    __m128i b64 = _mm_cvtsi64_si128((long long)q2_64);
    __m256i b256 = _mm256_broadcastq_epi64(b64);
    const __m256i shuf_q2 = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7
    );
    __m256i rep = _mm256_shuffle_epi8(b256, shuf_q2);
    const __m256i m0 = _mm256_set1_epi32(0x00000003);
    const __m256i m1 = _mm256_set1_epi32(0x00000C00);
    const __m256i m2 = _mm256_set1_epi32(0x00300000);
    const __m256i m3 = _mm256_set1_epi32(0xC0000000);
    __m256i p0 = _mm256_and_si256(rep, m0);
    __m256i p1 = _mm256_srli_epi32(_mm256_and_si256(rep, m1), 2);
    __m256i p2 = _mm256_srli_epi32(_mm256_and_si256(rep, m2), 4);
    __m256i p3 = _mm256_srli_epi32(_mm256_and_si256(rep, m3), 6);
    __m256i lo2 = _mm256_or_si256(_mm256_or_si256(p0, p1), _mm256_or_si256(p2, p3));

    __m256i qh_v = _mm256_set1_epi32((int)qh);
    const __m256i shuf_h = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bit_mask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128
    );
    __m256i hb = _mm256_and_si256(_mm256_shuffle_epi8(qh_v, shuf_h), bit_mask);
    __m256i hi4 = _mm256_and_si256(_mm256_cmpeq_epi8(hb, bit_mask), _mm256_set1_epi8(4));

    __m256i q3 = _mm256_or_si256(lo2, hi4);
    return _mm256_sub_epi8(q3, _mm256_set1_epi8(4));
}

static inline float fp16_hw(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static void expert_gate_up_silu_avx2_q4(
    const uint8_t* __restrict gq,
    const uint16_t* __restrict gs,
    const uint8_t* __restrict uq,
    const uint16_t* __restrict us,
    const int8_t* __restrict xq,
    const float* __restrict xs,
    float* __restrict act_out,
    int inter,
    int D,
    int n_threads
) {
    const int nb_k = D / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < inter; ++i) {
        const uint8_t* g_row = gq + (size_t)i * nb_k * 16;
        const uint16_t* gs_row = gs + (size_t)i * nb_k;
        const uint8_t* u_row = uq + (size_t)i * nb_k * 16;
        const uint16_t* us_row = us + (size_t)i * nb_k;
        __m256 acc_g = _mm256_setzero_ps();
        __m256 acc_u = _mm256_setzero_ps();
        for (int b = 0; b < nb_k; ++b) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
            const float xsb = xs[b];
            __m128i pg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_row + b * 16));
            __m256i wg = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pg, 4), mask_lo), _mm_and_si128(pg, mask_lo)), eight);
            __m256i p32g = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wg, wg), _mm256_sign_epi8(x0, wg)), ones16);
            acc_g = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32g), _mm256_set1_ps(fp16_hw(gs_row[b]) * xsb), acc_g);

            __m128i pu = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_row + b * 16));
            __m256i wu = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pu, 4), mask_lo), _mm_and_si128(pu, mask_lo)), eight);
            __m256i p32u = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wu, wu), _mm256_sign_epi8(x0, wu)), ones16);
            acc_u = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32u), _mm256_set1_ps(fp16_hw(us_row[b]) * xsb), acc_u);
        }
        float gv = hsum256_ps(acc_g);
        float uv = hsum256_ps(acc_u);
        act_out[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
}

static void matmul_down_accum_avx2_q4(
    const uint8_t* __restrict q_data,
    const uint16_t* __restrict s_fp16,
    const int8_t* __restrict xq,
    const float* __restrict xs,
    float* __restrict y_out,
    int M,
    int K,
    float scale_add,
    int n_threads
) {
    const int nb_k = K / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < M; i += 2) {
        const uint8_t* q0 = q_data + (size_t)i * nb_k * 16;
        const uint16_t* s0 = s_fp16 + (size_t)i * nb_k;
        const bool has1 = (i + 1 < M);
        const uint8_t* q1 = has1 ? (q_data + (size_t)(i + 1) * nb_k * 16) : q0;
        const uint16_t* s1 = has1 ? (s_fp16 + (size_t)(i + 1) * nb_k) : s0;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int b = 0; b < nb_k; ++b) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
            const float xsb = xs[b];
            __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + b * 16));
            __m256i w0 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), _mm_and_si128(p0, mask_lo)), eight);
            __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0)), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(fp16_hw(s0[b]) * xsb), acc0);
            if (has1) {
                __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + b * 16));
                __m256i w1 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo), _mm_and_si128(p1, mask_lo)), eight);
                __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x0, w1)), ones16);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(fp16_hw(s1[b]) * xsb), acc1);
            }
        }
        y_out[i] += hsum256_ps(acc0) * scale_add;
        if (has1) y_out[i + 1] += hsum256_ps(acc1) * scale_add;
    }
}

static void run_cpu_experts_multi_q4(
    const uint8_t* __restrict ram_pool,
    uint64_t expert_stride,
    uint64_t gate_s_off,
    uint64_t up_q_off,
    uint64_t up_s_off,
    uint64_t down_q_off,
    uint64_t down_s_off,
    const int* rslots,
    const float* weights,
    int n_exp,
    const int8_t* __restrict xq_d,
    const float* __restrict xs_d,
    float* __restrict act_multi,
    int8_t* __restrict xq_i_multi,
    float* __restrict xs_i_multi,
    float* __restrict y_out,
    int inter,
    int D,
    int n_threads
) {
    if (n_exp <= 0) return;
    const int nb_d = D / 32;
    const int nb_i = inter / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int idx = 0; idx < n_exp * (inter / 2); ++idx) {
            int e = idx / (inter / 2);
            int i = (idx % (inter / 2)) * 2;
            const uint8_t* base = ram_pool + (size_t)rslots[e] * expert_stride;
            const uint8_t* g_r0 = base + (size_t)i * nb_d * 16;
            const uint16_t* gs_r0 = reinterpret_cast<const uint16_t*>(base + gate_s_off) + (size_t)i * nb_d;
            const uint8_t* u_r0 = base + up_q_off + (size_t)i * nb_d * 16;
            const uint16_t* us_r0 = reinterpret_cast<const uint16_t*>(base + up_s_off) + (size_t)i * nb_d;
            const uint8_t* g_r1 = g_r0 + (size_t)nb_d * 16;
            const uint16_t* gs_r1 = gs_r0 + nb_d;
            const uint8_t* u_r1 = u_r0 + (size_t)nb_d * 16;
            const uint16_t* us_r1 = us_r0 + nb_d;

            __m256 ag0 = _mm256_setzero_ps();
            __m256 au0 = _mm256_setzero_ps();
            __m256 ag1 = _mm256_setzero_ps();
            __m256 au1 = _mm256_setzero_ps();
            for (int b = 0; b < nb_d; ++b) {
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_d + b * 32));
                const float xsb = xs_d[b];

                __m128i pg0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_r0 + b * 16));
                __m256i wg0 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pg0, 4), mask_lo), _mm_and_si128(pg0, mask_lo)), eight);
                __m256i d_g0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wg0, wg0), _mm256_sign_epi8(x0, wg0)), ones16);
                ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d_g0), _mm256_set1_ps(fp16_hw(gs_r0[b]) * xsb), ag0);

                __m128i pu0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_r0 + b * 16));
                __m256i wu0 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pu0, 4), mask_lo), _mm_and_si128(pu0, mask_lo)), eight);
                __m256i d_u0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wu0, wu0), _mm256_sign_epi8(x0, wu0)), ones16);
                au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d_u0), _mm256_set1_ps(fp16_hw(us_r0[b]) * xsb), au0);

                __m128i pg1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_r1 + b * 16));
                __m256i wg1 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pg1, 4), mask_lo), _mm_and_si128(pg1, mask_lo)), eight);
                __m256i d_g1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wg1, wg1), _mm256_sign_epi8(x0, wg1)), ones16);
                ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d_g1), _mm256_set1_ps(fp16_hw(gs_r1[b]) * xsb), ag1);

                __m128i pu1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_r1 + b * 16));
                __m256i wu1 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pu1, 4), mask_lo), _mm_and_si128(pu1, mask_lo)), eight);
                __m256i d_u1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wu1, wu1), _mm256_sign_epi8(x0, wu1)), ones16);
                au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d_u1), _mm256_set1_ps(fp16_hw(us_r1[b]) * xsb), au1);
            }
            float gv0 = hsum256_ps(ag0);
            float uv0 = hsum256_ps(au0);
            act_multi[(size_t)e * inter + i] = (gv0 / (1.0f + std::exp(-gv0))) * uv0;
            float gv1 = hsum256_ps(ag1);
            float uv1 = hsum256_ps(au1);
            act_multi[(size_t)e * inter + i + 1] = (gv1 / (1.0f + std::exp(-gv1))) * uv1;
        }

        #pragma omp for schedule(static)
        for (int e = 0; e < n_exp; ++e) {
            quantize_vec_q8_0(
                act_multi + (size_t)e * inter,
                xq_i_multi + (size_t)e * inter,
                xs_i_multi + (size_t)e * nb_i,
                inter
            );
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < D; i += 2) {
            const bool has1 = (i + 1 < D);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* base = ram_pool + (size_t)rslots[e] * expert_stride;
                const uint8_t* q0 = base + down_q_off + (size_t)i * nb_i * 16;
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base + down_s_off) + (size_t)i * nb_i;
                const uint8_t* q1 = has1 ? (base + down_q_off + (size_t)(i + 1) * nb_i * 16) : q0;
                const uint16_t* s1 = has1 ? (reinterpret_cast<const uint16_t*>(base + down_s_off) + (size_t)(i + 1) * nb_i) : s0;
                const int8_t* xqe = xq_i_multi + (size_t)e * inter;
                const float* xse = xs_i_multi + (size_t)e * nb_i;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int b = 0; b < nb_i; ++b) {
                    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqe + b * 32));
                    const float xsb = xse[b];
                    __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + b * 16));
                    __m256i w0 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), _mm_and_si128(p0, mask_lo)), eight);
                    __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0)), ones16);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(fp16_hw(s0[b]) * xsb), acc0);
                    if (has1) {
                        __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + b * 16));
                        __m256i w1 = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo), _mm_and_si128(p1, mask_lo)), eight);
                        __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x0, w1)), ones16);
                        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(fp16_hw(s1[b]) * xsb), acc1);
                    }
                }
                sum0 += hsum256_ps(acc0) * weights[e];
                if (has1) sum1 += hsum256_ps(acc1) * weights[e];
            }
            y_out[i] += sum0;
            if (has1) y_out[i + 1] += sum1;
        }
    }
}

static void expert_gate_up_silu_avx2_q3(
    const uint8_t* __restrict gq,
    const uint16_t* __restrict gs,
    const uint8_t* __restrict uq,
    const uint16_t* __restrict us,
    const int8_t* __restrict xq,
    const float* __restrict xs,
    float* __restrict act_out,
    int inter,
    int D,
    int n_threads
) {
    const int nb_k = D / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < inter; ++i) {
        const uint8_t* g_row = gq + (size_t)i * nb_k * 12;
        const uint16_t* gs_row = gs + (size_t)i * nb_k;
        const uint8_t* u_row = uq + (size_t)i * nb_k * 12;
        const uint16_t* us_row = us + (size_t)i * nb_k;
        __m256 acc_g = _mm256_setzero_ps();
        __m256 acc_u = _mm256_setzero_ps();
        for (int b = 0; b < nb_k; ++b) {
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
            const float xsb = xs[b];
            __m256i wg = unpack_q3_block_i8(g_row + b * 12);
            __m256i p32g = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wg, wg), _mm256_sign_epi8(x0, wg)), ones16);
            acc_g = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32g), _mm256_set1_ps(FP16_LUT[gs_row[b]] * xsb), acc_g);

            __m256i wu = unpack_q3_block_i8(u_row + b * 12);
            __m256i p32u = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wu, wu), _mm256_sign_epi8(x0, wu)), ones16);
            acc_u = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32u), _mm256_set1_ps(FP16_LUT[us_row[b]] * xsb), acc_u);
        }
        float gv = hsum256_ps(acc_g);
        float uv = hsum256_ps(acc_u);
        act_out[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
}

static void matmul_down_accum_avx2_q3(
    const uint8_t* __restrict q_data,
    const uint16_t* __restrict s_fp16,
    const int8_t* __restrict xq,
    const float* __restrict xs,
    float* __restrict y_out,
    int M,
    int K,
    float scale_add,
    int n_threads
) {
    const int nb_k = K / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < M; ++i) {
        const uint8_t* q_row = q_data + (size_t)i * nb_k * 12;
        const uint16_t* s_row = s_fp16 + (size_t)i * nb_k;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb_k; ++b) {
            __m256i w_i8 = unpack_q3_block_i8(q_row + b * 12);
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w_i8, w_i8), _mm256_sign_epi8(x0, w_i8)), ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(FP16_LUT[s_row[b]] * xs[b]), acc);
        }
        y_out[i] += hsum256_ps(acc) * scale_add;
    }
}

static const char* HYDRA_OCL_SRC_1 = R"CLC(
inline float dot_q4_word_u(uint word, float4 xlo, float4 xhi) {
    float4 wlo = (float4)(
        (float)(word & 0xFu),
        (float)((word >> 8) & 0xFu),
        (float)((word >> 16) & 0xFu),
        (float)((word >> 24) & 0xFu)
    );
    float4 whi = (float4)(
        (float)((word >> 4) & 0xFu),
        (float)((word >> 12) & 0xFu),
        (float)((word >> 20) & 0xFu),
        (float)((word >> 28) & 0xFu)
    );
    return dot(wlo, xlo) + dot(whi, xhi);
}

inline float dot_q4_word(uint word, float4 xlo, float4 xhi) {
    float4 wlo = (float4)(
        (float)((int)(word & 0xFu) - 8),
        (float)((int)((word >> 8) & 0xFu) - 8),
        (float)((int)((word >> 16) & 0xFu) - 8),
        (float)((int)((word >> 24) & 0xFu) - 8)
    );
    float4 whi = (float4)(
        (float)((int)((word >> 4) & 0xFu) - 8),
        (float)((int)((word >> 12) & 0xFu) - 8),
        (float)((int)((word >> 20) & 0xFu) - 8),
        (float)((int)((word >> 28) & 0xFu) - 8)
    );
    return dot(wlo, xlo) + dot(whi, xhi);
}

inline float eval_q4_reg(uint4 p, float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7) {
    float s = dot_q4_word(p.x, x0, x4);
    s += dot_q4_word(p.y, x1, x5);
    s += dot_q4_word(p.z, x2, x6);
    s += dot_q4_word(p.w, x3, x7);
    return s;
}

inline float dot_q3_byte(uchar q2b, uint qh4, float4 xv) {
    float4 w = (float4)(
        (float)((int)(((q2b >> 0) & 3u) | (((qh4 >> 0) & 1u) << 2)) - 4),
        (float)((int)(((q2b >> 2) & 3u) | (((qh4 >> 1) & 1u) << 2)) - 4),
        (float)((int)(((q2b >> 4) & 3u) | (((qh4 >> 2) & 1u) << 2)) - 4),
        (float)((int)(((q2b >> 6) & 3u) | (((qh4 >> 3) & 1u) << 2)) - 4)
    );
    return dot(w, xv);
}

inline float eval_q3_reg(__global const uint* blk3, float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7) {
    uint w0 = blk3[0];
    uint w1 = blk3[1];
    uint qh = blk3[2];
    float s = dot_q3_byte((uchar)(w0 & 0xFFu), qh >> 0, x0);
    s += dot_q3_byte((uchar)((w0 >> 8) & 0xFFu), qh >> 4, x1);
    s += dot_q3_byte((uchar)((w0 >> 16) & 0xFFu), qh >> 8, x2);
    s += dot_q3_byte((uchar)((w0 >> 24) & 0xFFu), qh >> 12, x3);
    s += dot_q3_byte((uchar)(w1 & 0xFFu), qh >> 16, x4);
    s += dot_q3_byte((uchar)((w1 >> 8) & 0xFFu), qh >> 20, x5);
    s += dot_q3_byte((uchar)((w1 >> 16) & 0xFFu), qh >> 24, x6);
    s += dot_q3_byte((uchar)((w1 >> 24) & 0xFFu), qh >> 28, x7);
    return s;
}

__kernel void rms_norm_batch(
    __global const float* x,
    __global const float* w,
    __global float* out,
    int D,
    float eps
) {
    int b = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    __global const float* xb = x + (size_t)b * D;
    __global float* ob = out + (size_t)b * D;
    float sum = 0.0f;
    for (int i = lid; i < D; i += lsz) {
        float v = xb[i];
        sum += v * v;
    }
    __local float sbuf[256];
    sbuf[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) sbuf[lid] += sbuf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_rms = rsqrt(sbuf[0] / (float)D + eps);
    for (int i = lid; i < D; i += lsz) {
        ob[i] = xb[i] * inv_rms * w[i];
    }
}

__kernel void q4h_gemv_4row(
    __global const uint4* W_q,
    __global const half* W_s,
    __global const float4* X,
    __global float* Y,
    int M,
    int nb_k,
    int x_slot,
    int add_residual
) {
    int lid = get_local_id(0);
    int lane = lid & 31;
    int sub = lid >> 5;
    int r0 = (get_group_id(0) * 4 + sub) * 4;
    int K4 = nb_k << 3;
    __global const float4* X_in = X + (size_t)x_slot * K4;

    __local float4 x_lds[1024];
    __local float x_s8[128];
    for (int i = lid; i < K4; i += 128) x_lds[i] = X_in[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < nb_k) {
        int bo = lid << 3;
        float4 s = x_lds[bo] + x_lds[bo + 1] + x_lds[bo + 2] + x_lds[bo + 3]
                 + x_lds[bo + 4] + x_lds[bo + 5] + x_lds[bo + 6] + x_lds[bo + 7];
        x_s8[lid] = 8.0f * (s.x + s.y + s.z + s.w);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (r0 < M) {
        int r1 = min(r0 + 1, M - 1);
        int r2 = min(r0 + 2, M - 1);
        int r3 = min(r0 + 3, M - 1);
        size_t b0 = (size_t)r0 * nb_k;
        size_t b1 = (size_t)r1 * nb_k;
        size_t b2 = (size_t)r2 * nb_k;
        size_t b3 = (size_t)r3 * nb_k;
        for (int b = lane; b < nb_k; b += 32) {
            int bo = b << 3;
            float s8 = x_s8[b];
            uint4 p0 = W_q[b0 + b];
            uint4 p1 = W_q[b1 + b];
            uint4 p2 = W_q[b2 + b];
            uint4 p3 = W_q[b3 + b];
            float4 xl = x_lds[bo + 0], xh = x_lds[bo + 4];
            float d0 = dot_q4_word_u(p0.x, xl, xh);
            float d1 = dot_q4_word_u(p1.x, xl, xh);
            float d2 = dot_q4_word_u(p2.x, xl, xh);
            float d3 = dot_q4_word_u(p3.x, xl, xh);
            xl = x_lds[bo + 1]; xh = x_lds[bo + 5];
            d0 += dot_q4_word_u(p0.y, xl, xh);
            d1 += dot_q4_word_u(p1.y, xl, xh);
            d2 += dot_q4_word_u(p2.y, xl, xh);
            d3 += dot_q4_word_u(p3.y, xl, xh);
            xl = x_lds[bo + 2]; xh = x_lds[bo + 6];
            d0 += dot_q4_word_u(p0.z, xl, xh);
            d1 += dot_q4_word_u(p1.z, xl, xh);
            d2 += dot_q4_word_u(p2.z, xl, xh);
            d3 += dot_q4_word_u(p3.z, xl, xh);
            xl = x_lds[bo + 3]; xh = x_lds[bo + 7];
            d0 += dot_q4_word_u(p0.w, xl, xh);
            d1 += dot_q4_word_u(p1.w, xl, xh);
            d2 += dot_q4_word_u(p2.w, xl, xh);
            d3 += dot_q4_word_u(p3.w, xl, xh);
            a0 += (d0 - s8) * vload_half(b0 + b, W_s);
            a1 += (d1 - s8) * vload_half(b1 + b, W_s);
            a2 += (d2 - s8) * vload_half(b2 + b, W_s);
            a3 += (d3 - s8) * vload_half(b3 + b, W_s);
        }
    }

    __local float s0[4][32], s1[4][32], s2[4][32], s3[4][32];
    s0[sub][lane] = a0; s1[sub][lane] = a1; s2[sub][lane] = a2; s3[sub][lane] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            s0[sub][lane] += s0[sub][lane + s];
            s1[sub][lane] += s1[sub][lane + s];
            s2[sub][lane] += s2[sub][lane + s];
            s3[sub][lane] += s3[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0 && r0 < M) {
        if (add_residual) {
            Y[r0] += s0[sub][0];
            if (r0 + 1 < M) Y[r0 + 1] += s1[sub][0];
            if (r0 + 2 < M) Y[r0 + 2] += s2[sub][0];
            if (r0 + 3 < M) Y[r0 + 3] += s3[sub][0];
        } else {
            Y[r0] = s0[sub][0];
            if (r0 + 1 < M) Y[r0 + 1] = s1[sub][0];
            if (r0 + 2 < M) Y[r0 + 2] = s2[sub][0];
            if (r0 + 3 < M) Y[r0 + 3] = s3[sub][0];
        }
    }
}

__kernel void q4h_gemm_batch(
    __global const uint4* W_q,
    __global const half* W_s,
    __global const float4* X,
    __global float* Y,
    int M,
    int nb_k,
    int B_cnt,
    int add_residual
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int sub = lid >> 4;
    int row = get_group_id(0) * 8 + sub;
    int K4 = nb_k << 3;

    float a[16];
    for (int u = 0; u < 16; ++u) a[u] = 0.0f;

    if (row < M) {
        size_t base = (size_t)row * nb_k;
        for (int b = lane; b < nb_k; b += 16) {
            uint4 p = W_q[base + b];
            float sc = vload_half(base + b, W_s);
            int boff = b << 3;
            for (int u = 0; u < B_cnt; ++u) {
                __global const float4* xu = X + (size_t)u * K4 + boff;
                a[u] += eval_q4_reg(p, xu[0], xu[1], xu[2], xu[3], xu[4], xu[5], xu[6], xu[7]) * sc;
            }
        }
    }

    __local float sr[8][16];
    for (int u = 0; u < B_cnt; ++u) {
        sr[sub][lane] = a[u];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 8; s > 0; s >>= 1) {
            if (lane < s) sr[sub][lane] += sr[sub][lane + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && row < M) {
            if (add_residual) Y[(size_t)u * M + row] += sr[sub][0];
            else Y[(size_t)u * M + row] = sr[sub][0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void fp32_router_batch(
    __global const float4* W,
    __global const float4* X,
    __global float* Y,
    int E,
    int D4,
    int B_cnt
) {
    int e = get_group_id(0);
    int u = get_group_id(1);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    if (e >= E || u >= B_cnt) return;
    __global const float4* wrow = W + (size_t)e * D4;
    __global const float4* xu = X + (size_t)u * D4;
    float acc = 0.0f;
    for (int i = lid; i < D4; i += lsz) acc += dot(wrow[i], xu[i]);
    __local float sb[128];
    sb[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) sb[lid] += sb[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Y[(size_t)u * E + e] = sb[0];
}

__kernel void fp32_router_dual_pack(
    __global const float4* W0,
    __global const float4* W1,
    __global const float4* W2,
    __global const float4* X,
    __global float* sync_out,
    int E,
    int D4,
    int n_lookahead
) {
    int e = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    if (e >= E) return;

    int copy_groups = (D4 + lsz - 1) / lsz;
    if (e < copy_groups) {
        int idx4 = e * lsz + lid;
        if (idx4 < D4) ((__global float4*)sync_out)[idx4] = X[idx4];
    }

    __global const float4* w0 = W0 + (size_t)e * D4;
    __global const float4* w1 = W1 + (size_t)e * D4;
    __global const float4* w2 = W2 + (size_t)e * D4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    for (int i = lid; i < D4; i += lsz) {
        float4 xv = X[i];
        acc0 += dot(w0[i], xv);
        if (n_lookahead >= 1) acc1 += dot(w1[i], xv);
        if (n_lookahead >= 2) acc2 += dot(w2[i], xv);
    }
    __local float sb0[128];
    __local float sb1[128];
    __local float sb2[128];
    sb0[lid] = acc0;
    if (n_lookahead >= 1) sb1[lid] = acc1;
    if (n_lookahead >= 2) sb2[lid] = acc2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            sb0[lid] += sb0[lid + s];
            if (n_lookahead >= 1) sb1[lid] += sb1[lid + s];
            if (n_lookahead >= 2) sb2[lid] += sb2[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        int D = D4 << 2;
        sync_out[D + e] = sb0[0];
        if (n_lookahead >= 1) sync_out[D + E + e] = sb1[0];
        if (n_lookahead >= 2) sync_out[D + 2 * E + e] = sb2[0];
    }
}

__kernel void qk_norm_rope_cache_batch(
    __global float* QKV,
    __global const float* q_norm_w,
    __global const float* k_norm_w,
    __global float* k_cache,
    __global float* v_cache,
    __global const float* rope_cos,
    __global const float* rope_sin,
    int H_q,
    int H_kv,
    int dh,
    int q_dim,
    int kv_dim,
    int max_ctx,
    int layer_idx,
    int start_pos,
    float eps
) {
    int h = get_group_id(0);
    int u = get_group_id(1);
    int lid = get_local_id(0);
    int half_dh = dh >> 1;
    int pos = start_pos + u;
    int qkv_dim = q_dim + (kv_dim << 1);
    __local float buf[128];
    __local float red[128];

    if (h < H_q) {
        __global float* qh = QKV + (size_t)u * qkv_dim + h * dh;
        float v = (lid < dh) ? qh[lid] : 0.0f;
        red[lid] = v * v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 64; s > 0; s >>= 1) {
            if (lid < s) red[lid] += red[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv_rms = rsqrt(red[0] / (float)dh + eps);
        if (lid < dh) buf[lid] = v * inv_rms * q_norm_w[lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < half_dh) {
            float c = rope_cos[(size_t)pos * half_dh + lid];
            float s = rope_sin[(size_t)pos * half_dh + lid];
            float x1 = buf[lid];
            float x2 = buf[lid + half_dh];
            qh[lid] = x1 * c - x2 * s;
            qh[lid + half_dh] = x2 * c + x1 * s;
        }
    } else {
        int kh_idx = h - H_q;
        if (kh_idx >= H_kv) return;
        __global float* kh = QKV + (size_t)u * qkv_dim + q_dim + kh_idx * dh;
        __global const float* vh = QKV + (size_t)u * qkv_dim + q_dim + kv_dim + kh_idx * dh;
        float v = (lid < dh) ? kh[lid] : 0.0f;
        red[lid] = v * v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 64; s > 0; s >>= 1) {
            if (lid < s) red[lid] += red[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv_rms = rsqrt(red[0] / (float)dh + eps);
        if (lid < dh) buf[lid] = v * inv_rms * k_norm_w[lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        size_t cache_off = ((size_t)layer_idx * max_ctx + pos) * kv_dim + kh_idx * dh;
        if (lid < half_dh) {
            float c = rope_cos[(size_t)pos * half_dh + lid];
            float s = rope_sin[(size_t)pos * half_dh + lid];
            float x1 = buf[lid];
            float x2 = buf[lid + half_dh];
            k_cache[cache_off + lid] = x1 * c - x2 * s;
            k_cache[cache_off + lid + half_dh] = x2 * c + x1 * s;
            v_cache[cache_off + lid] = vh[lid];
            v_cache[cache_off + lid + half_dh] = vh[lid + half_dh];
        }
    }
}

__kernel void gqa_attention_batch(
    __global const float* QKV,
    __global const float* k_cache,
    __global const float* v_cache,
    __global float* attn_out,
    int H_q,
    int H_kv,
    int dh,
    int q_dim,
    int kv_dim,
    int max_ctx,
    int layer_idx,
    int start_pos
) {
    int h = get_group_id(0);
    int u = get_group_id(1);
    int lid = get_local_id(0);
    int pos = start_pos + u;
    int kv_group = H_q / H_kv;
    int kvh = h / kv_group;
    float inv_sqrt_dh = rsqrt((float)dh);
    int qkv_dim = q_dim + (kv_dim << 1);
    __global const float* qh = QKV + (size_t)u * qkv_dim + h * dh;
    size_t lbase = (size_t)layer_idx * max_ctx * kv_dim;

    __local float q_loc[128];
    __local float red[128];
    if (lid < dh) q_loc[lid] = qh[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    float out_acc = 0.0f;
    float m_run = 0.0f;
    float l_run = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        size_t koff = lbase + (size_t)t * kv_dim + kvh * dh;
        float prod = (lid < dh) ? (q_loc[lid] * k_cache[koff + lid]) : 0.0f;
        red[lid] = prod;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 64; s > 0; s >>= 1) {
            if (lid < s) red[lid] += red[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float score = red[0] * inv_sqrt_dh;
        if (t == 0) {
            m_run = score;
            l_run = 1.0f;
            if (lid < dh) out_acc = v_cache[koff + lid];
        } else {
            float m_new = fmax(m_run, score);
            float alpha = exp(m_run - m_new);
            float beta = exp(score - m_new);
            l_run = l_run * alpha + beta;
            if (lid < dh) out_acc = out_acc * alpha + beta * v_cache[koff + lid];
            m_run = m_new;
        }
    }
    if (lid < dh) attn_out[(size_t)u * q_dim + h * dh + lid] = out_acc / l_run;
}

)CLC";

static const char* HYDRA_OCL_SRC_2 = R"CLC(
__kernel void moe_vram_gate_up_silu_q4(
    __global const uchar* vram_pool,
    __global const int* slot_ids,
    __global const float4* X,
    __global float* act_buf,
    int n_active,
    int moe_inter,
    int nb_d,
    int x_slot,
    ulong expert_stride,
    ulong up_q_off,
    ulong gate_s_off,
    ulong up_s_off
) {
    int lid = get_local_id(0);
    int lane = lid & 31;
    int sub = lid >> 5;
    int r0 = (get_group_id(0) * 4 + sub) * 2;
    int k_idx = get_group_id(1);
    if (k_idx >= n_active) return;

    int D4 = nb_d << 3;
    __global const float4* X_in = X + (size_t)x_slot * D4;
    __local float4 x_lds[512];
    __local float x_s8[64];
    for (int i = lid; i < D4; i += 128) x_lds[i] = X_in[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < nb_d) {
        int bo = lid << 3;
        float4 s = x_lds[bo] + x_lds[bo + 1] + x_lds[bo + 2] + x_lds[bo + 3]
                 + x_lds[bo + 4] + x_lds[bo + 5] + x_lds[bo + 6] + x_lds[bo + 7];
        x_s8[lid] = 8.0f * (s.x + s.y + s.z + s.w);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int slot = slot_ids[x_slot * 16 + k_idx];
    __global const uchar* base = vram_pool + (ulong)slot * expert_stride;
    __global const uint4* Wg_q = (__global const uint4*)base;
    __global const half* Wg_s = (__global const half*)(base + gate_s_off);
    __global const uint4* Wu_q = (__global const uint4*)(base + up_q_off);
    __global const half* Wu_s = (__global const half*)(base + up_s_off);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (r0 < moe_inter) {
        int r1 = min(r0 + 1, moe_inter - 1);
        size_t b0 = (size_t)r0 * nb_d;
        size_t b1 = (size_t)r1 * nb_d;
        for (int b = lane; b < nb_d; b += 32) {
            int bo = b << 3;
            float s8 = x_s8[b];
            uint4 pg0 = Wg_q[b0 + b], pu0 = Wu_q[b0 + b];
            uint4 pg1 = Wg_q[b1 + b], pu1 = Wu_q[b1 + b];
            float4 xl = x_lds[bo + 0], xh = x_lds[bo + 4];
            float dg0 = dot_q4_word_u(pg0.x, xl, xh);
            float du0 = dot_q4_word_u(pu0.x, xl, xh);
            float dg1 = dot_q4_word_u(pg1.x, xl, xh);
            float du1 = dot_q4_word_u(pu1.x, xl, xh);
            xl = x_lds[bo + 1]; xh = x_lds[bo + 5];
            dg0 += dot_q4_word_u(pg0.y, xl, xh);
            du0 += dot_q4_word_u(pu0.y, xl, xh);
            dg1 += dot_q4_word_u(pg1.y, xl, xh);
            du1 += dot_q4_word_u(pu1.y, xl, xh);
            xl = x_lds[bo + 2]; xh = x_lds[bo + 6];
            dg0 += dot_q4_word_u(pg0.z, xl, xh);
            du0 += dot_q4_word_u(pu0.z, xl, xh);
            dg1 += dot_q4_word_u(pg1.z, xl, xh);
            du1 += dot_q4_word_u(pu1.z, xl, xh);
            xl = x_lds[bo + 3]; xh = x_lds[bo + 7];
            dg0 += dot_q4_word_u(pg0.w, xl, xh);
            du0 += dot_q4_word_u(pu0.w, xl, xh);
            dg1 += dot_q4_word_u(pg1.w, xl, xh);
            du1 += dot_q4_word_u(pu1.w, xl, xh);
            ag0 += (dg0 - s8) * vload_half(b0 + b, Wg_s);
            au0 += (du0 - s8) * vload_half(b0 + b, Wu_s);
            ag1 += (dg1 - s8) * vload_half(b1 + b, Wg_s);
            au1 += (du1 - s8) * vload_half(b1 + b, Wu_s);
        }
    }
    __local float sg0[4][32], su0[4][32], sg1[4][32], su1[4][32];
    sg0[sub][lane] = ag0; su0[sub][lane] = au0; sg1[sub][lane] = ag1; su1[sub][lane] = au1;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            sg0[sub][lane] += sg0[sub][lane + s]; su0[sub][lane] += su0[sub][lane + s];
            sg1[sub][lane] += sg1[sub][lane + s]; su1[sub][lane] += su1[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && r0 < moe_inter) {
        float g0 = sg0[sub][0];
        act_buf[(size_t)k_idx * moe_inter + r0] = (g0 / (1.0f + exp(-g0))) * su0[sub][0];
        if (r0 + 1 < moe_inter) {
            float g1 = sg1[sub][0];
            act_buf[(size_t)k_idx * moe_inter + r0 + 1] = (g1 / (1.0f + exp(-g1))) * su1[sub][0];
        }
    }
}

__kernel void moe_vram_down_accum_q4(
    __global const uchar* vram_pool,
    __global const int* slot_ids,
    __global const float* weights,
    __global const float4* act_buf,
    __global float* X_out,
    int n_active,
    int D,
    int nb_inter,
    int x_slot,
    ulong expert_stride,
    ulong down_q_off,
    ulong down_s_off
) {
    int lid = get_local_id(0);
    int lane = lid & 7;
    int sub = lid >> 3;
    int r0 = (get_group_id(0) * 16 + sub) * 2;
    int inter4 = nb_inter << 3;
    __global float* X_dst = X_out + (size_t)x_slot * D;

    __local float4 a_lds[192];
    __local float a_s8[24];
    float t0 = 0.0f, t1 = 0.0f;
    int r1 = min(r0 + 1, D - 1);
    size_t b0 = (size_t)r0 * nb_inter;
    size_t b1 = (size_t)r1 * nb_inter;

    for (int k_idx = 0; k_idx < n_active; ++k_idx) {
        __global const float4* ak = act_buf + (size_t)k_idx * inter4;
        for (int i = lid; i < inter4; i += 128) a_lds[i] = ak[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < nb_inter) {
            int bo = lid << 3;
            float4 s = a_lds[bo] + a_lds[bo + 1] + a_lds[bo + 2] + a_lds[bo + 3]
                     + a_lds[bo + 4] + a_lds[bo + 5] + a_lds[bo + 6] + a_lds[bo + 7];
            a_s8[lid] = 8.0f * (s.x + s.y + s.z + s.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (r0 < D) {
            int slot = slot_ids[x_slot * 16 + k_idx];
            float w = weights[x_slot * 16 + k_idx];
            __global const uchar* base = vram_pool + (ulong)slot * expert_stride;
            __global const uint4* Wd_q = (__global const uint4*)(base + down_q_off);
            __global const half* Wd_s = (__global const half*)(base + down_s_off);
            float a0 = 0.0f, a1 = 0.0f;
            for (int b = lane; b < nb_inter; b += 8) {
                int bo = b << 3;
                float s8 = a_s8[b];
                uint4 p0 = Wd_q[b0 + b];
                uint4 p1 = Wd_q[b1 + b];
                float4 xl = a_lds[bo + 0], xh = a_lds[bo + 4];
                float d0 = dot_q4_word_u(p0.x, xl, xh);
                float d1 = dot_q4_word_u(p1.x, xl, xh);
                xl = a_lds[bo + 1]; xh = a_lds[bo + 5];
                d0 += dot_q4_word_u(p0.y, xl, xh);
                d1 += dot_q4_word_u(p1.y, xl, xh);
                xl = a_lds[bo + 2]; xh = a_lds[bo + 6];
                d0 += dot_q4_word_u(p0.z, xl, xh);
                d1 += dot_q4_word_u(p1.z, xl, xh);
                xl = a_lds[bo + 3]; xh = a_lds[bo + 7];
                d0 += dot_q4_word_u(p0.w, xl, xh);
                d1 += dot_q4_word_u(p1.w, xl, xh);
                a0 += (d0 - s8) * vload_half(b0 + b, Wd_s);
                a1 += (d1 - s8) * vload_half(b1 + b, Wd_s);
            }
            t0 += a0 * w;
            t1 += a1 * w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float s0[16][8], s1[16][8];
    s0[sub][lane] = t0; s1[sub][lane] = t1;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 4; s > 0; s >>= 1) {
        if (lane < s) {
            s0[sub][lane] += s0[sub][lane + s];
            s1[sub][lane] += s1[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && r0 < D) {
        X_dst[r0] += s0[sub][0];
        if (r0 + 1 < D) X_dst[r0 + 1] += s1[sub][0];
    }
}

__kernel void moe_vram_gate_up_silu_q3(
    __global const uchar* vram_pool,
    __global const int* slot_ids,
    __global const float4* X,
    __global float* act_buf,
    int n_active,
    int moe_inter,
    int nb_d,
    int x_slot,
    ulong expert_stride,
    ulong up_q_off,
    ulong gate_s_off,
    ulong up_s_off
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int sub = lid >> 4;
    int r0 = (get_group_id(0) * 8 + sub) * 2;
    int k_idx = get_group_id(1);
    if (k_idx >= n_active) return;

    int slot = slot_ids[x_slot * 16 + k_idx];
    __global const float4* X_in = X + (size_t)x_slot * (nb_d << 3);
    __global const uchar* base = vram_pool + (ulong)slot * expert_stride;
    __global const uint* Wg_q = (__global const uint*)base;
    __global const half* Wg_s = (__global const half*)(base + gate_s_off);
    __global const uint* Wu_q = (__global const uint*)(base + up_q_off);
    __global const half* Wu_s = (__global const half*)(base + up_s_off);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (r0 < moe_inter) {
        int r1 = min(r0 + 1, moe_inter - 1);
        size_t b0 = (size_t)r0 * nb_d;
        size_t b1 = (size_t)r1 * nb_d;
        for (int b = lane; b < nb_d; b += 16) {
            __global const float4* xb = X_in + (b << 3);
            float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
            float4 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
            ag0 += eval_q3_reg(Wg_q + (b0 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b0 + b, Wg_s);
            au0 += eval_q3_reg(Wu_q + (b0 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b0 + b, Wu_s);
            ag1 += eval_q3_reg(Wg_q + (b1 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b1 + b, Wg_s);
            au1 += eval_q3_reg(Wu_q + (b1 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b1 + b, Wu_s);
        }
    }
    __local float sg0[8][16], su0[8][16], sg1[8][16], su1[8][16];
    sg0[sub][lane] = ag0; su0[sub][lane] = au0; sg1[sub][lane] = ag1; su1[sub][lane] = au1;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 8; s > 0; s >>= 1) {
        if (lane < s) {
            sg0[sub][lane] += sg0[sub][lane + s]; su0[sub][lane] += su0[sub][lane + s];
            sg1[sub][lane] += sg1[sub][lane + s]; su1[sub][lane] += su1[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && r0 < moe_inter) {
        float g0 = sg0[sub][0];
        act_buf[(size_t)k_idx * moe_inter + r0] = (g0 / (1.0f + exp(-g0))) * su0[sub][0];
        if (r0 + 1 < moe_inter) {
            float g1 = sg1[sub][0];
            act_buf[(size_t)k_idx * moe_inter + r0 + 1] = (g1 / (1.0f + exp(-g1))) * su1[sub][0];
        }
    }
}

__kernel void moe_vram_down_accum_q3(
    __global const uchar* vram_pool,
    __global const int* slot_ids,
    __global const float* weights,
    __global const float4* act_buf,
    __global float* X_out,
    int n_active,
    int D,
    int nb_inter,
    int x_slot,
    ulong expert_stride,
    ulong down_q_off,
    ulong down_s_off
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int sub = lid >> 4;
    int r0 = (get_group_id(0) * 8 + sub) * 4;
    int inter4 = nb_inter << 3;
    __global float* X_dst = X_out + (size_t)x_slot * D;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if (r0 < D) {
        int r1 = min(r0 + 1, D - 1), r2 = min(r0 + 2, D - 1), r3 = min(r0 + 3, D - 1);
        size_t b0 = (size_t)r0 * nb_inter, b1 = (size_t)r1 * nb_inter, b2 = (size_t)r2 * nb_inter, b3 = (size_t)r3 * nb_inter;
        for (int k_idx = 0; k_idx < n_active; ++k_idx) {
            int slot = slot_ids[x_slot * 16 + k_idx];
            float w = weights[x_slot * 16 + k_idx];
            __global const uchar* base = vram_pool + (ulong)slot * expert_stride;
            __global const uint* Wd_q = (__global const uint*)(base + down_q_off);
            __global const half* Wd_s = (__global const half*)(base + down_s_off);
            __global const float4* ak = act_buf + (size_t)k_idx * inter4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int b = lane; b < nb_inter; b += 16) {
                __global const float4* xb = ak + (b << 3);
                float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                float4 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
                a0 += eval_q3_reg(Wd_q + (b0 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b0 + b, Wd_s);
                a1 += eval_q3_reg(Wd_q + (b1 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b1 + b, Wd_s);
                a2 += eval_q3_reg(Wd_q + (b2 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b2 + b, Wd_s);
                a3 += eval_q3_reg(Wd_q + (b3 + b) * 3, x0, x1, x2, x3, x4, x5, x6, x7) * vload_half(b3 + b, Wd_s);
            }
            t0 += a0 * w; t1 += a1 * w; t2 += a2 * w; t3 += a3 * w;
        }
    }
    __local float s0[8][16], s1[8][16], s2[8][16], s3[8][16];
    s0[sub][lane] = t0; s1[sub][lane] = t1; s2[sub][lane] = t2; s3[sub][lane] = t3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 8; s > 0; s >>= 1) {
        if (lane < s) {
            s0[sub][lane] += s0[sub][lane + s]; s1[sub][lane] += s1[sub][lane + s];
            s2[sub][lane] += s2[sub][lane + s]; s3[sub][lane] += s3[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && r0 < D) {
        X_dst[r0] += s0[sub][0];
        if (r0 + 1 < D) X_dst[r0 + 1] += s1[sub][0];
        if (r0 + 2 < D) X_dst[r0 + 2] += s2[sub][0];
        if (r0 + 3 < D) X_dst[r0 + 3] += s3[sub][0];
    }
}

__kernel void vec_add_inplace(__global float* dst, __global const float* delta, int N) {
    int i = get_global_id(0);
    if (i < N) dst[i] += delta[i];
}
)CLC";

struct GpuQ4H {
    cl_mem q = nullptr;
    cl_mem s = nullptr;
};

struct HydraLayer {
    cl_mem norm1 = nullptr, norm2 = nullptr;
    cl_mem q_norm = nullptr, k_norm = nullptr;
    cl_mem router_w = nullptr;
    GpuQ4H qkv, o;
};

struct HydraStats {
    uint64_t tier1_vram_hits;
    uint64_t tier2_ram_hits;
    uint64_t tier3_nvme_misses;
    uint64_t promotions;
    uint64_t vram_bytes;
    uint64_t ram_bytes;
};

struct AsyncIoJob {
    int gid = -1;
    int rslot = -1;
    uint8_t* dst = nullptr;
};

struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t sz = 0;

    void resize(size_t n) {
        release();
        if (n > 0) {
            size_t padded = ((n + 4095) / 4096) * 4096;
            ptr = static_cast<uint8_t*>(_aligned_malloc(padded, 4096));
            sz = ptr ? n : 0;
        }
    }
    void release() {
        if (ptr) {
            _aligned_free(ptr);
            ptr = nullptr;
        }
        sz = 0;
    }
    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }
    size_t size() const { return sz; }
    ~AlignedBuffer() { release(); }
};

struct PendingPromo {
    int gid = -1;
    int vslot = -1;
    int old_gid = -1;
    int rslot = -1;
    cl_event ev = nullptr;
};

static constexpr int MAX_PREFILL_B = 16;

struct HydraEngine {
    CLApi cl;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_command_queue dma_queue = nullptr;
    cl_program prog = nullptr;

    cl_kernel k_rms = nullptr;
    cl_kernel k_q4h = nullptr;
    cl_kernel k_q4h_batch = nullptr;
    cl_kernel k_router = nullptr;
    cl_kernel k_router_dual = nullptr;
    cl_kernel k_qkn_rope = nullptr;
    cl_kernel k_gqa = nullptr;
    cl_kernel k_moe_gu = nullptr;
    cl_kernel k_moe_dn = nullptr;
    cl_kernel k_add = nullptr;

    int L = 48, D = 2048, H_q = 32, H_kv = 4, dh = 128, E = 128, topK = 8, moe_inter = 768, V = 151936;
    int norm_topk_prob = 1;
    int max_ctx = 2048;
    int cpu_threads = 10;
    int exp_is_q3 = 0;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;

    uint64_t gate_q_bytes = 0, gate_s_bytes = 0;
    uint64_t up_q_off = 0, gate_s_off = 0, up_s_off = 0, down_q_off = 0, down_s_off = 0;
    uint64_t expert_stride = 0;

    std::vector<int8_t> embed_q8;
    std::vector<float> embed_scales;
    cl_mem d_final_norm = nullptr;
    GpuQ4H d_lm_head;
    std::vector<HydraLayer> layers;

    cl_mem d_rope_cos = nullptr, d_rope_sin = nullptr;
    cl_mem d_k_cache = nullptr, d_v_cache = nullptr;
    cl_mem d_x = nullptr, d_xn = nullptr, d_qkv = nullptr;
    cl_mem d_attn_out = nullptr, d_router_out = nullptr, d_sync_out = nullptr, d_logits = nullptr;
    cl_mem d_moe_act = nullptr, d_gpu_slots = nullptr, d_gpu_weights = nullptr, d_cpu_delta = nullptr;

    int vram_slots = 0;
    int ram_slots = 0;
    cl_mem d_vram_pool = nullptr;
    AlignedBuffer h_ram_pool;
    std::vector<uint8_t> h_promo_buf[2];
    PendingPromo pending_promos[2];
    int promo_toggle = 0;
    static constexpr int N_IO_THREADS = 4;
    HANDLE h_exp_files[N_IO_THREADS] = {
        INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE
    };

    std::vector<int32_t> gid_vram_slot;
    std::vector<int32_t> gid_ram_slot;
    std::vector<int32_t> vram_slot_gid;
    std::vector<int32_t> ram_slot_gid;
    std::vector<uint32_t> gid_hits;
    std::vector<uint64_t> gid_last_step;
    std::vector<uint8_t> vram_slot_busy;
    std::vector<int32_t> slot_pin_layer;
    std::vector<uint8_t> slot_was_prefetch;
    uint64_t step_counter = 0;

    std::vector<float> h_xn, h_router, h_sync_out, h_cpu_delta, h_act;
    std::vector<int8_t> h_xq_d, h_xq_i;
    std::vector<float> h_xs_d, h_xs_i;
    std::vector<float> h_layer_trace;
    std::vector<int32_t> h_topk_trace;
    int capture_layers = 0;
    int active_topk = 0;
    int no_nvme_draft = 0;
    int prefetch_top_m = 8;
    int prefetch_max_layer = 2;
    int prefetch_d2_top_m = 4;
    int prefetch_d2_max = 1;
    uint64_t prefetch_issued = 0;
    uint64_t prefetch_hits = 0;
    float cold_tail_skip = 0.0f;
    double prof_attn_ms = 0.0, prof_cpu_ms = 0.0, prof_io_wait_ms = 0.0, prof_promo_ms = 0.0, prof_lm_ms = 0.0;
    double prof_route_ms = 0.0, prof_gpu_moe_enq_ms = 0.0, prof_add_enq_ms = 0.0;

    std::vector<std::pair<float, int>> scratch_r0, scratch_r1, scratch_r2;

    std::thread io_threads[N_IO_THREADS];
    std::mutex io_mtx;
    std::condition_variable io_cv_start;
    std::condition_variable io_cv_done;
    std::deque<AsyncIoJob> io_q;
    std::unique_ptr<std::atomic<uint8_t>[]> slot_inflight;
    int slot_inflight_n = 0;
    int io_pending_jobs = 0;
    bool io_stop = false;

    HydraStats stats = {};

    void start_io_worker() {
        for (int wi = 0; wi < N_IO_THREADS; ++wi) {
            io_threads[wi] = std::thread([this, wi]() {
                HANDLE hf = h_exp_files[wi];
                while (true) {
                    AsyncIoJob jb;
                    {
                        std::unique_lock<std::mutex> lk(io_mtx);
                        io_cv_start.wait(lk, [this]() { return !io_q.empty() || io_stop; });
                        if (io_stop && io_q.empty()) break;
                        jb = io_q.front();
                        io_q.pop_front();
                    }
                    uint64_t off = (uint64_t)jb.gid * expert_stride;
                    OVERLAPPED ov = {};
                    ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
                    ov.OffsetHigh = (DWORD)(off >> 32);
                    DWORD nread = 0;
                    ReadFile(hf, jb.dst, (DWORD)expert_stride, &nread, &ov);
                    if (jb.rslot >= 0 && jb.rslot < slot_inflight_n) {
                        slot_inflight[jb.rslot].store(0, std::memory_order_release);
                    }
                    {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        io_pending_jobs--;
                    }
                    io_cv_done.notify_all();
                }
            });
        }
    }

    void enqueue_io_job(int gid, int rslot, uint8_t* dst, bool urgent) {
        if (rslot >= 0 && rslot < slot_inflight_n) {
            slot_inflight[rslot].store(1, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            if (urgent) io_q.push_front({gid, rslot, dst});
            else io_q.push_back({gid, rslot, dst});
            io_pending_jobs++;
        }
        io_cv_start.notify_one();
    }

    inline bool is_slot_inflight(int rslot) const {
        return (rslot >= 0 && rslot < slot_inflight_n) ? (slot_inflight[rslot].load(std::memory_order_acquire) != 0) : false;
    }

    void wait_slot_ready(int rslot) {
        if (!is_slot_inflight(rslot)) return;
        std::unique_lock<std::mutex> lk(io_mtx);
        io_cv_done.wait(lk, [this, rslot]() { return slot_inflight[rslot].load(std::memory_order_acquire) == 0; });
    }

    void wait_all_io() {
        std::unique_lock<std::mutex> lk(io_mtx);
        io_cv_done.wait(lk, [this]() { return io_pending_jobs == 0; });
    }

    void submit_io_batch(const std::vector<AsyncIoJob>& jobs) {
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            for (const auto& jb : jobs) {
                if (jb.rslot >= 0 && jb.rslot < slot_inflight_n) {
                    slot_inflight[jb.rslot].store(1, std::memory_order_release);
                }
                io_q.push_back(jb);
                io_pending_jobs++;
            }
        }
        io_cv_start.notify_all();
    }

    void wait_io_batch() {
        wait_all_io();
    }

    cl_mem upload(const void* data, size_t bytes, cl_mem_flags flags = CL_MEM_READ_ONLY) {
        cl_int err = 0;
        cl_mem m = cl.CreateBuffer(ctx, flags | CL_MEM_COPY_HOST_PTR, bytes, const_cast<void*>(data), &err);
        if (err == CL_SUCCESS) stats.vram_bytes += bytes;
        return m;
    }

    cl_mem alloc(size_t bytes, cl_mem_flags flags = CL_MEM_READ_WRITE) {
        cl_int err = 0;
        cl_mem m = cl.CreateBuffer(ctx, flags, bytes, nullptr, &err);
        if (err == CL_SUCCESS) stats.vram_bytes += bytes;
        return m;
    }

    void release_q4h(GpuQ4H& g) {
        if (g.q) cl.ReleaseMemObject(g.q);
        if (g.s) cl.ReleaseMemObject(g.s);
        g.q = g.s = nullptr;
    }

    ~HydraEngine() {
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_stop = true;
        }
        io_cv_start.notify_all();
        for (int wi = 0; wi < N_IO_THREADS; ++wi) {
            if (io_threads[wi].joinable()) io_threads[wi].join();
        }
        for (int i = 0; i < 2; ++i) {
            if (pending_promos[i].ev && cl.ReleaseEvent) cl.ReleaseEvent(pending_promos[i].ev);
        }
        for (int wi = 0; wi < N_IO_THREADS; ++wi) {
            if (h_exp_files[wi] != INVALID_HANDLE_VALUE) CloseHandle(h_exp_files[wi]);
        }
        if (!cl.ReleaseMemObject) return;
        for (auto& lw : layers) {
            if (lw.norm1) cl.ReleaseMemObject(lw.norm1);
            if (lw.norm2) cl.ReleaseMemObject(lw.norm2);
            if (lw.q_norm) cl.ReleaseMemObject(lw.q_norm);
            if (lw.k_norm) cl.ReleaseMemObject(lw.k_norm);
            if (lw.router_w) cl.ReleaseMemObject(lw.router_w);
            release_q4h(lw.qkv); release_q4h(lw.o);
        }
        release_q4h(d_lm_head);
        cl_mem bufs[] = {
            d_final_norm, d_rope_cos, d_rope_sin, d_k_cache, d_v_cache,
            d_x, d_xn, d_qkv, d_attn_out, d_router_out, d_sync_out, d_logits,
            d_moe_act, d_gpu_slots, d_gpu_weights, d_cpu_delta, d_vram_pool
        };
        for (auto b : bufs) if (b) cl.ReleaseMemObject(b);
        cl_kernel ks[] = {k_rms, k_q4h, k_q4h_batch, k_router, k_router_dual, k_qkn_rope, k_gqa, k_moe_gu, k_moe_dn, k_add};
        for (auto k : ks) if (k) cl.ReleaseKernel(k);
        if (prog) cl.ReleaseProgram(prog);
        if (dma_queue) cl.ReleaseCommandQueue(dma_queue);
        if (queue) cl.ReleaseCommandQueue(queue);
        if (ctx) cl.ReleaseContext(ctx);
    }
};

static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (nbytes > 0 && std::fread(dst, 1, nbytes, f) != nbytes) {
        std::fprintf(stderr, "[HydraMoE] Binary read error\n");
    }
}

static GpuQ4H read_and_upload_q4h(HydraEngine* eng, FILE* f, int rows, int cols) {
    size_t q_bytes = (size_t)rows * (cols / 32) * 16;
    size_t s_bytes = (size_t)rows * (cols / 32) * sizeof(uint16_t);
    std::vector<uint8_t> q(q_bytes);
    std::vector<uint16_t> s(s_bytes / sizeof(uint16_t));
    read_exact(f, q.data(), q_bytes);
    read_exact(f, s.data(), s_bytes);
    GpuQ4H g;
    g.q = eng->upload(q.data(), q_bytes);
    g.s = eng->upload(s.data(), s_bytes);
    return g;
}

static GpuQ4H read_and_upload_qkv_q4h(HydraEngine* eng, FILE* f, int q_dim, int kv_dim, int cols) {
    size_t nb = (size_t)(cols / 32);
    size_t qq_b = (size_t)q_dim * nb * 16;
    size_t qs_b = (size_t)q_dim * nb * sizeof(uint16_t);
    size_t kvq_b = (size_t)kv_dim * nb * 16;
    size_t kvs_b = (size_t)kv_dim * nb * sizeof(uint16_t);
    std::vector<uint8_t> q_all(qq_b + 2 * kvq_b);
    std::vector<uint8_t> s_all(qs_b + 2 * kvs_b);
    read_exact(f, q_all.data(), qq_b);
    read_exact(f, s_all.data(), qs_b);
    read_exact(f, q_all.data() + qq_b, kvq_b);
    read_exact(f, s_all.data() + qs_b, kvs_b);
    read_exact(f, q_all.data() + qq_b + kvq_b, kvq_b);
    read_exact(f, s_all.data() + qs_b + kvs_b, kvs_b);
    GpuQ4H g;
    g.q = eng->upload(q_all.data(), q_all.size());
    g.s = eng->upload(s_all.data(), s_all.size());
    return g;
}

static int allocate_ram_slot_protected(HydraEngine* eng, int gid, const int* protected_slots, int n_prot, int cur_layer = -100) {
    int pick = -1;
    uint64_t best_score = UINT64_MAX;
    for (int s = 0; s < eng->ram_slots; ++s) {
        bool is_prot = false;
        for (int p = 0; p < n_prot; ++p) {
            if (protected_slots[p] == s) { is_prot = true; break; }
        }
        if (is_prot) continue;
        if (eng->is_slot_inflight(s)) continue;
        if (cur_layer >= 0 && eng->slot_pin_layer[s] >= cur_layer && eng->slot_pin_layer[s] <= cur_layer + 2) continue;
        int cur_gid = eng->ram_slot_gid[s];
        if (cur_gid < 0) { pick = s; break; }
        uint64_t sc = ((uint64_t)eng->gid_hits[cur_gid] << 32) | (eng->gid_last_step[cur_gid] & 0xFFFFFFFFu);
        if (sc < best_score) { best_score = sc; pick = s; }
    }
    if (pick < 0) {
        eng->wait_all_io();
        for (int s = 0; s < eng->ram_slots; ++s) {
            bool is_prot = false;
            for (int p = 0; p < n_prot; ++p) {
                if (protected_slots[p] == s) { is_prot = true; break; }
            }
            if (!is_prot) { pick = s; break; }
        }
    }
    int old_gid = eng->ram_slot_gid[pick];
    if (old_gid >= 0) eng->gid_ram_slot[old_gid] = -1;
    eng->ram_slot_gid[pick] = gid;
    eng->gid_ram_slot[gid] = pick;
    eng->slot_pin_layer[pick] = -1;
    eng->slot_was_prefetch[pick] = 0;
    return pick;
}

static void poll_pending_promos(HydraEngine* eng, bool force_wait) {
    for (int i = 0; i < 2; ++i) {
        auto& pp = eng->pending_promos[i];
        if (!pp.ev) continue;
        bool done = false;
        if (force_wait) {
            eng->cl.WaitForEvents(1, &pp.ev);
            done = true;
        } else if (eng->cl.GetEventInfo) {
            cl_int status = -1;
            if (eng->cl.GetEventInfo(pp.ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr) == CL_SUCCESS && status == CL_COMPLETE) {
                done = true;
            }
        }
        if (done) {
            eng->cl.ReleaseEvent(pp.ev);
            pp.ev = nullptr;
            eng->vram_slot_gid[pp.vslot] = pp.gid;
            eng->gid_vram_slot[pp.gid] = pp.vslot;
            eng->vram_slot_busy[pp.vslot] = 0;
            if (pp.rslot >= 0 && eng->ram_slot_gid[pp.rslot] == pp.gid && !eng->is_slot_inflight(pp.rslot)) {
                eng->ram_slot_gid[pp.rslot] = -1;
                eng->gid_ram_slot[pp.gid] = -1;
            }
            pp.gid = pp.vslot = pp.old_gid = pp.rslot = -1;
        }
    }
}

static bool maybe_promote_exclusive_to_vram(HydraEngine* eng, int gid, int rslot, int cur_layer) {
    if (eng->vram_slots <= 0 || eng->gid_vram_slot[gid] >= 0) return false;
    poll_pending_promos(eng, false);
    int tb = -1;
    for (int i = 0; i < 2; ++i) {
        if (!eng->pending_promos[i].ev) { tb = i; break; }
    }
    if (tb < 0) return false;
    for (int i = 0; i < 2; ++i) {
        if (eng->pending_promos[i].gid == gid) return false;
    }

    int pick = -1;
    uint64_t min_score = UINT64_MAX;
    for (int s = 0; s < eng->vram_slots; ++s) {
        if (eng->vram_slot_busy[s]) continue;
        int cur_gid = eng->vram_slot_gid[s];
        if (cur_gid < 0) { pick = s; min_score = 0; break; }
        if (cur_gid / eng->E == cur_layer) continue;
        uint64_t sc = ((uint64_t)eng->gid_hits[cur_gid] << 32) | (eng->gid_last_step[cur_gid] & 0xFFFFFFFFu);
        if (sc < min_score) { min_score = sc; pick = s; }
    }
    if (pick >= 0 && (eng->vram_slot_gid[pick] < 0 || eng->gid_hits[gid] > eng->gid_hits[eng->vram_slot_gid[pick]] + 3)) {
        int old_gid = eng->vram_slot_gid[pick];
        if (old_gid >= 0) eng->gid_vram_slot[old_gid] = -1;
        eng->vram_slot_gid[pick] = -1;
        eng->vram_slot_busy[pick] = 1;

        const uint8_t* src = eng->h_ram_pool.data() + (size_t)rslot * eng->expert_stride;
        std::memcpy(eng->h_promo_buf[tb].data(), src, (size_t)eng->expert_stride);

        auto& pp = eng->pending_promos[tb];
        pp.gid = gid;
        pp.vslot = pick;
        pp.old_gid = old_gid;
        pp.rslot = rslot;

        cl_command_queue q_dst = eng->dma_queue ? eng->dma_queue : eng->queue;
        eng->cl.EnqueueWriteBuffer(
            q_dst,
            eng->d_vram_pool,
            0,
            (size_t)pick * eng->expert_stride,
            (size_t)eng->expert_stride,
            eng->h_promo_buf[tb].data(),
            0,
            nullptr,
            &pp.ev
        );
        eng->cl.Flush(q_dst);
        eng->stats.promotions++;
        return true;
    }
    return false;
}

EXPORT void* hydra_load(
    const char* core_path,
    const char* experts_path,
    int max_ctx,
    int vram_slots,
    int ram_slots,
    int cpu_threads
) {
    FILE* f = std::fopen(core_path, "rb");
    if (!f) return nullptr;

    auto* eng = new HydraEngine();
    init_fp16_lut();
    if (!eng->cl.init()) {
        std::fclose(f);
        delete eng;
        return nullptr;
    }

    cl_uint nplat = 0;
    eng->cl.GetPlatformIDs(0, nullptr, &nplat);
    std::vector<cl_platform_id> plats(nplat);
    eng->cl.GetPlatformIDs(nplat, plats.data(), nullptr);
    for (auto p : plats) {
        cl_uint ndev = 0;
        if (eng->cl.GetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
        std::vector<cl_device_id> devs(ndev);
        eng->cl.GetDeviceIDs(p, CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr);
        for (auto d : devs) {
            cl_uint unified = 1;
            eng->cl.GetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
            if (unified == 0) eng->dev = d;
        }
    }
    if (!eng->dev) {
        std::fclose(f);
        delete eng;
        return nullptr;
    }

    cl_int err = 0;
    eng->ctx = eng->cl.CreateContext(nullptr, 1, &eng->dev, nullptr, nullptr, &err);
    eng->queue = eng->cl.CreateCommandQueue(eng->ctx, eng->dev, 0, &err);
    eng->dma_queue = eng->cl.CreateCommandQueue(eng->ctx, eng->dev, 0, &err);

    const char* srcs[2] = { HYDRA_OCL_SRC_1, HYDRA_OCL_SRC_2 };
    size_t slens[2] = { std::strlen(HYDRA_OCL_SRC_1), std::strlen(HYDRA_OCL_SRC_2) };
    eng->prog = eng->cl.CreateProgramWithSource(eng->ctx, 2, srcs, slens, &err);
    err = eng->cl.BuildProgram(eng->prog, 1, &eng->dev, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t lsz = 0;
        eng->cl.GetProgramBuildInfo(eng->prog, eng->dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
        std::string log(lsz, '\0');
        eng->cl.GetProgramBuildInfo(eng->prog, eng->dev, CL_PROGRAM_BUILD_LOG, lsz, log.data(), nullptr);
        std::fprintf(stderr, "[HydraMoE] Build error (%d):\n%s\n", err, log.c_str());
        std::fclose(f);
        delete eng;
        return nullptr;
    }

    int32_t hdr[16];
    read_exact(f, hdr, sizeof(hdr));
    if (hdr[0] != 0x3142334D) {
        std::fprintf(stderr, "[HydraMoE] Invalid M3B1 magic\n");
        std::fclose(f);
        delete eng;
        return nullptr;
    }
    eng->L = hdr[1];
    eng->D = hdr[2];
    eng->H_q = hdr[3];
    eng->H_kv = hdr[4];
    eng->dh = hdr[5];
    eng->E = hdr[6];
    eng->topK = hdr[7];
    eng->moe_inter = hdr[8];
    eng->V = hdr[9];
    eng->norm_topk_prob = hdr[10];
    eng->rope_theta = (float)hdr[11];
    eng->max_ctx = max_ctx;
    eng->cpu_threads = std::max(1, cpu_threads);

    for (int wi = 0; wi < HydraEngine::N_IO_THREADS; ++wi) {
        eng->h_exp_files[wi] = CreateFileA(
            experts_path,
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
            nullptr
        );
        if (eng->h_exp_files[wi] == INVALID_HANDLE_VALUE) {
            eng->h_exp_files[wi] = CreateFileA(
                experts_path,
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
                nullptr
            );
        }
        if (eng->h_exp_files[wi] == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "[HydraMoE] Cannot open experts file: %s\n", experts_path);
            std::fclose(f);
            delete eng;
            return nullptr;
        }
    }

    LARGE_INTEGER exp_fsize = {};
    GetFileSizeEx(eng->h_exp_files[0], &exp_fsize);
    uint64_t q4_raw = 2 * ((uint64_t)eng->moe_inter * (eng->D / 32) * 18) + (uint64_t)eng->D * (eng->moe_inter / 32) * 18;
    uint64_t q4_stride = ((q4_raw + 4095) / 4096) * 4096;
    uint64_t q3_raw = 2 * ((uint64_t)eng->moe_inter * (eng->D / 32) * 14) + (uint64_t)eng->D * (eng->moe_inter / 32) * 14;
    uint64_t q3_stride = ((q3_raw + 4095) / 4096) * 4096;
    if ((uint64_t)exp_fsize.QuadPart == (uint64_t)eng->L * eng->E * q3_stride) {
        eng->exp_is_q3 = 1;
    } else {
        eng->exp_is_q3 = 0;
    }

    eng->k_rms = eng->cl.CreateKernel(eng->prog, "rms_norm_batch", &err);
    eng->k_q4h = eng->cl.CreateKernel(eng->prog, "q4h_gemv_4row", &err);
    eng->k_q4h_batch = eng->cl.CreateKernel(eng->prog, "q4h_gemm_batch", &err);
    eng->k_router = eng->cl.CreateKernel(eng->prog, "fp32_router_batch", &err);
    eng->k_router_dual = eng->cl.CreateKernel(eng->prog, "fp32_router_dual_pack", &err);
    eng->k_qkn_rope = eng->cl.CreateKernel(eng->prog, "qk_norm_rope_cache_batch", &err);
    eng->k_gqa = eng->cl.CreateKernel(eng->prog, "gqa_attention_batch", &err);
    eng->k_moe_gu = eng->cl.CreateKernel(eng->prog, eng->exp_is_q3 ? "moe_vram_gate_up_silu_q3" : "moe_vram_gate_up_silu_q4", &err);
    eng->k_moe_dn = eng->cl.CreateKernel(eng->prog, eng->exp_is_q3 ? "moe_vram_down_accum_q3" : "moe_vram_down_accum_q4", &err);
    eng->k_add = eng->cl.CreateKernel(eng->prog, "vec_add_inplace", &err);

    eng->embed_q8.resize((size_t)eng->V * eng->D);
    eng->embed_scales.resize(eng->V);
    read_exact(f, eng->embed_q8.data(), eng->embed_q8.size());
    read_exact(f, eng->embed_scales.data(), eng->embed_scales.size() * sizeof(float));
    eng->stats.ram_bytes += eng->embed_q8.size() + eng->embed_scales.size() * sizeof(float);

    {
        std::vector<float> fn(eng->D);
        read_exact(f, fn.data(), eng->D * sizeof(float));
        eng->d_final_norm = eng->upload(fn.data(), eng->D * sizeof(float));
        eng->d_lm_head = read_and_upload_q4h(eng, f, eng->V, eng->D);
    }

    const int q_dim = eng->H_q * eng->dh;
    const int kv_dim = eng->H_kv * eng->dh;
    eng->layers.resize(eng->L);
    std::vector<float> tmp_d(eng->D), tmp_dh(eng->dh), tmp_r((size_t)eng->E * eng->D);
    for (int l = 0; l < eng->L; ++l) {
        auto& lw = eng->layers[l];
        read_exact(f, tmp_d.data(), eng->D * sizeof(float));
        lw.norm1 = eng->upload(tmp_d.data(), eng->D * sizeof(float));
        read_exact(f, tmp_d.data(), eng->D * sizeof(float));
        lw.norm2 = eng->upload(tmp_d.data(), eng->D * sizeof(float));
        read_exact(f, tmp_dh.data(), eng->dh * sizeof(float));
        lw.q_norm = eng->upload(tmp_dh.data(), eng->dh * sizeof(float));
        read_exact(f, tmp_dh.data(), eng->dh * sizeof(float));
        lw.k_norm = eng->upload(tmp_dh.data(), eng->dh * sizeof(float));
        read_exact(f, tmp_r.data(), tmp_r.size() * sizeof(float));
        lw.router_w = eng->upload(tmp_r.data(), tmp_r.size() * sizeof(float));

        lw.qkv = read_and_upload_qkv_q4h(eng, f, q_dim, kv_dim, eng->D);
        lw.o = read_and_upload_q4h(eng, f, eng->D, q_dim);
    }
    std::fclose(f);

    const int half = eng->dh / 2;
    std::vector<float> rcos((size_t)max_ctx * half), rsin((size_t)max_ctx * half);
    for (int p = 0; p < max_ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            double freq = 1.0 / std::pow((double)eng->rope_theta, (2.0 * i) / (double)eng->dh);
            double ang = (double)p * freq;
            rcos[(size_t)p * half + i] = (float)std::cos(ang);
            rsin[(size_t)p * half + i] = (float)std::sin(ang);
        }
    }
    eng->d_rope_cos = eng->upload(rcos.data(), rcos.size() * sizeof(float));
    eng->d_rope_sin = eng->upload(rsin.data(), rsin.size() * sizeof(float));

    size_t kv_bytes = (size_t)eng->L * max_ctx * kv_dim * sizeof(float);
    eng->d_k_cache = eng->alloc(kv_bytes);
    eng->d_v_cache = eng->alloc(kv_bytes);

    const int qkv_dim = q_dim + 2 * kv_dim;
    eng->d_x = eng->alloc((size_t)MAX_PREFILL_B * eng->D * sizeof(float));
    eng->d_xn = eng->alloc((size_t)MAX_PREFILL_B * eng->D * sizeof(float));
    eng->d_qkv = eng->alloc((size_t)MAX_PREFILL_B * qkv_dim * sizeof(float));
    eng->d_attn_out = eng->alloc((size_t)MAX_PREFILL_B * q_dim * sizeof(float));
    eng->d_router_out = eng->alloc((size_t)MAX_PREFILL_B * eng->E * sizeof(float));
    eng->d_sync_out = eng->alloc((size_t)(eng->D + 3 * eng->E) * sizeof(float));
    eng->d_logits = eng->alloc((size_t)6 * eng->V * sizeof(float));
    eng->d_moe_act = eng->alloc((size_t)eng->topK * eng->moe_inter * sizeof(float));
    eng->d_gpu_slots = eng->alloc((size_t)MAX_PREFILL_B * 16 * sizeof(int32_t));
    eng->d_gpu_weights = eng->alloc((size_t)MAX_PREFILL_B * 16 * sizeof(float));
    eng->d_cpu_delta = eng->alloc((size_t)MAX_PREFILL_B * eng->D * sizeof(float));

    uint64_t q_bpb = eng->exp_is_q3 ? 12 : 16;
    eng->gate_q_bytes = (uint64_t)eng->moe_inter * (eng->D / 32) * q_bpb;
    eng->gate_s_bytes = (uint64_t)eng->moe_inter * (eng->D / 32) * sizeof(uint16_t);
    uint64_t down_q_bytes = (uint64_t)eng->D * (eng->moe_inter / 32) * q_bpb;
    uint64_t down_s_bytes = (uint64_t)eng->D * (eng->moe_inter / 32) * sizeof(uint16_t);
    eng->gate_s_off = eng->gate_q_bytes;
    eng->up_q_off = eng->gate_s_off + eng->gate_s_bytes;
    eng->up_s_off = eng->up_q_off + eng->gate_q_bytes;
    eng->down_q_off = eng->up_s_off + eng->gate_s_bytes;
    eng->down_s_off = eng->down_q_off + down_q_bytes;
    uint64_t raw_exp = eng->down_s_off + down_s_bytes;
    eng->expert_stride = ((raw_exp + 4095) / 4096) * 4096;

    int total_experts = eng->L * eng->E;
    eng->vram_slots = std::min(std::max(0, vram_slots), total_experts);
    eng->ram_slots = std::min(std::max(eng->topK * 4, ram_slots), total_experts);

    if (eng->vram_slots > 0) {
        eng->d_vram_pool = eng->alloc((size_t)eng->vram_slots * eng->expert_stride);
    }
    eng->h_ram_pool.resize((size_t)eng->ram_slots * eng->expert_stride);
    eng->h_promo_buf[0].resize((size_t)eng->expert_stride);
    eng->h_promo_buf[1].resize((size_t)eng->expert_stride);
    eng->stats.ram_bytes += eng->h_ram_pool.size() + 2 * eng->expert_stride;

    eng->gid_vram_slot.assign(total_experts, -1);
    eng->gid_ram_slot.assign(total_experts, -1);
    eng->vram_slot_gid.assign(eng->vram_slots, -1);
    eng->ram_slot_gid.assign(eng->ram_slots, -1);
    eng->gid_hits.assign(total_experts, 0);
    eng->gid_last_step.assign(total_experts, 0);
    eng->vram_slot_busy.assign(eng->vram_slots, 0);
    eng->slot_inflight_n = eng->ram_slots;
    eng->slot_inflight.reset(new std::atomic<uint8_t>[eng->ram_slots]);
    for (int s = 0; s < eng->ram_slots; ++s) eng->slot_inflight[s].store(0, std::memory_order_relaxed);
    eng->slot_pin_layer.assign(eng->ram_slots, -1);
    eng->slot_was_prefetch.assign(eng->ram_slots, 0);

    eng->h_xn.resize((size_t)MAX_PREFILL_B * eng->D);
    eng->h_router.resize((size_t)MAX_PREFILL_B * eng->E);
    eng->h_sync_out.resize((size_t)(eng->D + 3 * eng->E));
    eng->scratch_r0.resize(eng->E);
    eng->scratch_r1.resize(eng->E);
    eng->scratch_r2.resize(eng->E);
    eng->h_cpu_delta.resize((size_t)MAX_PREFILL_B * eng->D);
    eng->h_act.resize((size_t)eng->topK * eng->moe_inter);
    eng->h_xq_d.resize((size_t)MAX_PREFILL_B * eng->D);
    eng->h_xs_d.resize((size_t)MAX_PREFILL_B * (eng->D / 32));
    eng->h_xq_i.resize((size_t)eng->topK * eng->moe_inter);
    eng->h_xs_i.resize((size_t)eng->topK * (eng->moe_inter / 32));
    eng->h_layer_trace.resize((size_t)eng->L * eng->D);
    eng->h_topk_trace.assign((size_t)eng->L * eng->topK, -1);

    eng->start_io_worker();
    eng->cl.Finish(eng->queue);
    return (void*)eng;
}

EXPORT void hydra_free(void* handle) {
    delete static_cast<HydraEngine*>(handle);
}

EXPORT void hydra_get_stats(void* handle, HydraStats* out_stats) {
    if (!handle || !out_stats) return;
    *out_stats = static_cast<HydraEngine*>(handle)->stats;
}

EXPORT void hydra_reset_stats(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    eng->stats.tier1_vram_hits = 0;
    eng->stats.tier2_ram_hits = 0;
    eng->stats.tier3_nvme_misses = 0;
    eng->stats.promotions = 0;
    eng->prof_attn_ms = eng->prof_cpu_ms = eng->prof_io_wait_ms = eng->prof_promo_ms = eng->prof_lm_ms = 0.0;
    eng->prof_route_ms = eng->prof_gpu_moe_enq_ms = eng->prof_add_enq_ms = 0.0;
    eng->prefetch_issued = 0;
    eng->prefetch_hits = 0;
}

EXPORT void hydra_get_profile(void* handle, double* out5) {
    if (!handle || !out5) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    out5[0] = eng->prof_attn_ms;
    out5[1] = eng->prof_cpu_ms;
    out5[2] = eng->prof_io_wait_ms;
    out5[3] = eng->prof_promo_ms;
    out5[4] = eng->prof_lm_ms;
}

EXPORT void hydra_get_profile_ext(void* handle, double* out8) {
    if (!handle || !out8) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    out8[0] = eng->prof_attn_ms;
    out8[1] = eng->prof_cpu_ms;
    out8[2] = eng->prof_io_wait_ms;
    out8[3] = eng->prof_promo_ms;
    out8[4] = eng->prof_lm_ms;
    out8[5] = eng->prof_route_ms;
    out8[6] = eng->prof_gpu_moe_enq_ms;
    out8[7] = eng->prof_add_enq_ms;
}

EXPORT void hydra_set_capture_layers(void* handle, int enable) {
    if (handle) static_cast<HydraEngine*>(handle)->capture_layers = enable;
}

EXPORT void hydra_get_layer_trace(void* handle, float* out_ld) {
    if (!handle || !out_ld) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    std::memcpy(out_ld, eng->h_layer_trace.data(), eng->h_layer_trace.size() * sizeof(float));
}

EXPORT void hydra_get_topk_trace(void* handle, int32_t* out_lk) {
    if (!handle || !out_lk) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    std::memcpy(out_lk, eng->h_topk_trace.data(), eng->h_topk_trace.size() * sizeof(int32_t));
}

EXPORT void hydra_get_router_weights(void* handle, int layer_idx, float* out_ed) {
    if (!handle || !out_ed) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    if (layer_idx < 0 || layer_idx >= eng->L) return;
    eng->cl.EnqueueReadBuffer(
        eng->queue,
        eng->layers[layer_idx].router_w,
        1,
        0,
        (size_t)eng->E * eng->D * sizeof(float),
        out_ed,
        0,
        nullptr,
        nullptr
    );
}

EXPORT void hydra_set_draft_mode(void* handle, int active_topk, int no_nvme_draft) {
    if (!handle) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    eng->active_topk = active_topk;
    eng->no_nvme_draft = no_nvme_draft;
}

EXPORT void hydra_set_prefetch(void* handle, int top_m, int max_per_layer) {
    if (!handle) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    eng->prefetch_top_m = top_m;
    eng->prefetch_max_layer = max_per_layer;
}

EXPORT void hydra_set_prefetch_d2(void* handle, int top_m, int max_per_layer) {
    if (!handle) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    eng->prefetch_d2_top_m = top_m;
    eng->prefetch_d2_max = max_per_layer;
}

EXPORT void hydra_get_prefetch_stats(void* handle, uint64_t* out2) {
    if (!handle || !out2) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    out2[0] = eng->prefetch_issued;
    out2[1] = eng->prefetch_hits;
}

static void launch_q4h_1(HydraEngine* eng, const GpuQ4H& W, cl_mem X, cl_mem Y, int M, int K, int x_slot, int add_res);

EXPORT void hydra_profile_gpu_breakdown(void* handle, int token_id, int pos, double* out7) {
    if (!handle || !out7) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    for (int i = 0; i < 7; ++i) out7[i] = 0.0;
    const int D = eng->D;
    const int q_dim = eng->H_q * eng->dh;
    const int kv_dim = eng->H_kv * eng->dh;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int E = eng->E;
    const int D4 = D / 4;
    const int nb_d = D / 32;
    const int nb_i = eng->moe_inter / 32;
    size_t g_rms = 256, l_rms = 256;
    size_t g_qkn[2] = { (size_t)(eng->H_q + eng->H_kv) * 128, 1 };
    size_t l_qkn[2] = { 128, 1 };
    size_t g_gqa[2] = { (size_t)eng->H_q * 128, 1 };
    size_t l_gqa[2] = { 128, 1 };
    size_t g_rtr_dual = (size_t)E * 128, l_rtr_dual = 128;

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    double inv_ms = 1000.0 / (double)freq.QuadPart;

    {
        const int8_t* erow = eng->embed_q8.data() + (size_t)token_id * D;
        const float sc = eng->embed_scales[token_id];
        for (int i = 0; i < D; ++i) eng->h_xn[i] = (float)erow[i] * sc;
        eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_x, 1, 0, (size_t)D * sizeof(float), eng->h_xn.data(), 0, nullptr, nullptr);
    }

    int dummy_slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float dummy_w[8] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.0f, 0.0f, 0.0f};
    int n_gpu = std::min(5, eng->vram_slots);
    if (n_gpu > 0) {
        eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_gpu_slots, 1, 0, (size_t)n_gpu * sizeof(int32_t), dummy_slots, 0, nullptr, nullptr);
        eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_gpu_weights, 1, 0, (size_t)n_gpu * sizeof(float), dummy_w, 0, nullptr, nullptr);
    }

    for (int l = 0; l < eng->L; ++l) {
        const auto& lw = eng->layers[l];
        QueryPerformanceCounter(&t0);
        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm1);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);
        launch_q4h_1(eng, lw.qkv, eng->d_xn, eng->d_qkv, qkv_dim, D, 0, 0);
        eng->cl.Finish(eng->queue);
        QueryPerformanceCounter(&t1);
        out7[0] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;

        QueryPerformanceCounter(&t0);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 0, sizeof(cl_mem), &eng->d_qkv);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 1, sizeof(cl_mem), &lw.q_norm);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 2, sizeof(cl_mem), &lw.k_norm);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 3, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 4, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 5, sizeof(cl_mem), &eng->d_rope_cos);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 6, sizeof(cl_mem), &eng->d_rope_sin);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 7, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 8, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 9, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 10, sizeof(int), &q_dim);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 11, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 12, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 13, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 14, sizeof(int), &pos);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 15, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_qkn_rope, 2, nullptr, g_qkn, l_qkn, 0, nullptr, nullptr);
        eng->cl.Finish(eng->queue);
        QueryPerformanceCounter(&t1);
        out7[1] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;

        QueryPerformanceCounter(&t0);
        eng->cl.SetKernelArg(eng->k_gqa, 0, sizeof(cl_mem), &eng->d_qkv);
        eng->cl.SetKernelArg(eng->k_gqa, 1, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 2, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 3, sizeof(cl_mem), &eng->d_attn_out);
        eng->cl.SetKernelArg(eng->k_gqa, 4, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_gqa, 5, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_gqa, 6, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_gqa, 7, sizeof(int), &q_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 8, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 9, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_gqa, 10, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_gqa, 11, sizeof(int), &pos);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_gqa, 2, nullptr, g_gqa, l_gqa, 0, nullptr, nullptr);
        eng->cl.Finish(eng->queue);
        QueryPerformanceCounter(&t1);
        out7[2] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;

        QueryPerformanceCounter(&t0);
        launch_q4h_1(eng, lw.o, eng->d_attn_out, eng->d_x, D, q_dim, 0, 1);
        eng->cl.Finish(eng->queue);
        QueryPerformanceCounter(&t1);
        out7[3] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;

        QueryPerformanceCounter(&t0);
        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm2);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);
        int n_la = (l + 2 < eng->L) ? 2 : ((l + 1 < eng->L) ? 1 : 0);
        cl_mem w1 = (n_la >= 1) ? eng->layers[l + 1].router_w : lw.router_w;
        cl_mem w2 = (n_la >= 2) ? eng->layers[l + 2].router_w : lw.router_w;
        eng->cl.SetKernelArg(eng->k_router_dual, 0, sizeof(cl_mem), &lw.router_w);
        eng->cl.SetKernelArg(eng->k_router_dual, 1, sizeof(cl_mem), &w1);
        eng->cl.SetKernelArg(eng->k_router_dual, 2, sizeof(cl_mem), &w2);
        eng->cl.SetKernelArg(eng->k_router_dual, 3, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_router_dual, 4, sizeof(cl_mem), &eng->d_sync_out);
        eng->cl.SetKernelArg(eng->k_router_dual, 5, sizeof(int), &E);
        eng->cl.SetKernelArg(eng->k_router_dual, 6, sizeof(int), &D4);
        eng->cl.SetKernelArg(eng->k_router_dual, 7, sizeof(int), &n_la);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_router_dual, 1, nullptr, &g_rtr_dual, &l_rtr_dual, 0, nullptr, nullptr);
        eng->cl.Finish(eng->queue);
        QueryPerformanceCounter(&t1);
        out7[4] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;

        QueryPerformanceCounter(&t0);
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_sync_out, 1, 0, (size_t)(D + (1 + n_la) * E) * sizeof(float), eng->h_sync_out.data(), 0, nullptr, nullptr);
        QueryPerformanceCounter(&t1);
        out7[5] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;

        if (n_gpu > 0) {
            int zero_slot = 0;
            size_t g_gu[2] = { (((size_t)eng->moe_inter + (eng->exp_is_q3 ? 15 : 7)) / (eng->exp_is_q3 ? 16 : 8)) * 128, (size_t)n_gpu };
            size_t l_gu[2] = { 128, 1 };
            size_t g_dn = (((size_t)D + 31) / 32) * 128, l_dn = 128;
            QueryPerformanceCounter(&t0);
            eng->cl.SetKernelArg(eng->k_moe_gu, 0, sizeof(cl_mem), &eng->d_vram_pool);
            eng->cl.SetKernelArg(eng->k_moe_gu, 1, sizeof(cl_mem), &eng->d_gpu_slots);
            eng->cl.SetKernelArg(eng->k_moe_gu, 2, sizeof(cl_mem), &eng->d_xn);
            eng->cl.SetKernelArg(eng->k_moe_gu, 3, sizeof(cl_mem), &eng->d_moe_act);
            eng->cl.SetKernelArg(eng->k_moe_gu, 4, sizeof(int), &n_gpu);
            eng->cl.SetKernelArg(eng->k_moe_gu, 5, sizeof(int), &eng->moe_inter);
            eng->cl.SetKernelArg(eng->k_moe_gu, 6, sizeof(int), &nb_d);
            eng->cl.SetKernelArg(eng->k_moe_gu, 7, sizeof(int), &zero_slot);
            eng->cl.SetKernelArg(eng->k_moe_gu, 8, sizeof(uint64_t), &eng->expert_stride);
            eng->cl.SetKernelArg(eng->k_moe_gu, 9, sizeof(uint64_t), &eng->up_q_off);
            eng->cl.SetKernelArg(eng->k_moe_gu, 10, sizeof(uint64_t), &eng->gate_s_off);
            eng->cl.SetKernelArg(eng->k_moe_gu, 11, sizeof(uint64_t), &eng->up_s_off);
            eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_moe_gu, 2, nullptr, g_gu, l_gu, 0, nullptr, nullptr);
            eng->cl.SetKernelArg(eng->k_moe_dn, 0, sizeof(cl_mem), &eng->d_vram_pool);
            eng->cl.SetKernelArg(eng->k_moe_dn, 1, sizeof(cl_mem), &eng->d_gpu_slots);
            eng->cl.SetKernelArg(eng->k_moe_dn, 2, sizeof(cl_mem), &eng->d_gpu_weights);
            eng->cl.SetKernelArg(eng->k_moe_dn, 3, sizeof(cl_mem), &eng->d_moe_act);
            eng->cl.SetKernelArg(eng->k_moe_dn, 4, sizeof(cl_mem), &eng->d_x);
            eng->cl.SetKernelArg(eng->k_moe_dn, 5, sizeof(int), &n_gpu);
            eng->cl.SetKernelArg(eng->k_moe_dn, 6, sizeof(int), &D);
            eng->cl.SetKernelArg(eng->k_moe_dn, 7, sizeof(int), &nb_i);
            eng->cl.SetKernelArg(eng->k_moe_dn, 8, sizeof(int), &zero_slot);
            eng->cl.SetKernelArg(eng->k_moe_dn, 9, sizeof(uint64_t), &eng->expert_stride);
            eng->cl.SetKernelArg(eng->k_moe_dn, 10, sizeof(uint64_t), &eng->down_q_off);
            eng->cl.SetKernelArg(eng->k_moe_dn, 11, sizeof(uint64_t), &eng->down_s_off);
            eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_moe_dn, 1, nullptr, &g_dn, &l_dn, 0, nullptr, nullptr);
            eng->cl.Finish(eng->queue);
            QueryPerformanceCounter(&t1);
            out7[6] += (double)(t1.QuadPart - t0.QuadPart) * inv_ms;
        }
    }
}

static void launch_q4h_1(HydraEngine* eng, const GpuQ4H& W, cl_mem X, cl_mem Y, int M, int K, int x_slot, int add_res) {
    int nb_k = K / 32;
    size_t lsz = 128;
    size_t gsz = (((size_t)M + 15) / 16) * lsz;
    eng->cl.SetKernelArg(eng->k_q4h, 0, sizeof(cl_mem), &W.q);
    eng->cl.SetKernelArg(eng->k_q4h, 1, sizeof(cl_mem), &W.s);
    eng->cl.SetKernelArg(eng->k_q4h, 2, sizeof(cl_mem), &X);
    eng->cl.SetKernelArg(eng->k_q4h, 3, sizeof(cl_mem), &Y);
    eng->cl.SetKernelArg(eng->k_q4h, 4, sizeof(int), &M);
    eng->cl.SetKernelArg(eng->k_q4h, 5, sizeof(int), &nb_k);
    eng->cl.SetKernelArg(eng->k_q4h, 6, sizeof(int), &x_slot);
    eng->cl.SetKernelArg(eng->k_q4h, 7, sizeof(int), &add_res);
    eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_q4h, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
}

static void launch_q4h_batch(HydraEngine* eng, const GpuQ4H& W, cl_mem X, cl_mem Y, int M, int K, int B_cnt, int add_res) {
    if (B_cnt == 1) {
        launch_q4h_1(eng, W, X, Y, M, K, 0, add_res);
        return;
    }
    int nb_k = K / 32;
    size_t lsz = 128;
    size_t gsz = (((size_t)M + 7) / 8) * lsz;
    eng->cl.SetKernelArg(eng->k_q4h_batch, 0, sizeof(cl_mem), &W.q);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 1, sizeof(cl_mem), &W.s);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 2, sizeof(cl_mem), &X);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 3, sizeof(cl_mem), &Y);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 4, sizeof(int), &M);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 5, sizeof(int), &nb_k);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 6, sizeof(int), &B_cnt);
    eng->cl.SetKernelArg(eng->k_q4h_batch, 7, sizeof(int), &add_res);
    eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_q4h_batch, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
}

static void run_cpu_expert_fused(HydraEngine* eng, int rslot, int u_tok, float weight) {
    const int D = eng->D;
    const int inter = eng->moe_inter;
    const uint8_t* base = eng->h_ram_pool.data() + (size_t)rslot * eng->expert_stride;
    const uint8_t* gq = base;
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(base + eng->gate_s_off);
    const uint8_t* uq = base + eng->up_q_off;
    const uint16_t* us = reinterpret_cast<const uint16_t*>(base + eng->up_s_off);
    const uint8_t* dq = base + eng->down_q_off;
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(base + eng->down_s_off);

    const int8_t* xq = eng->h_xq_d.data() + (size_t)u_tok * D;
    const float* xs = eng->h_xs_d.data() + (size_t)u_tok * (D / 32);
    float* y_out = eng->h_cpu_delta.data() + (size_t)u_tok * D;

    if (eng->exp_is_q3) {
        expert_gate_up_silu_avx2_q3(gq, gs, uq, us, xq, xs, eng->h_act.data(), inter, D, eng->cpu_threads);
        quantize_vec_q8_0(eng->h_act.data(), eng->h_xq_i.data(), eng->h_xs_i.data(), inter);
        matmul_down_accum_avx2_q3(dq, ds, eng->h_xq_i.data(), eng->h_xs_i.data(), y_out, D, inter, weight, eng->cpu_threads);
    } else {
        expert_gate_up_silu_avx2_q4(gq, gs, uq, us, xq, xs, eng->h_act.data(), inter, D, eng->cpu_threads);
        quantize_vec_q8_0(eng->h_act.data(), eng->h_xq_i.data(), eng->h_xs_i.data(), inter);
        matmul_down_accum_avx2_q4(dq, ds, eng->h_xq_i.data(), eng->h_xs_i.data(), y_out, D, inter, weight, eng->cpu_threads);
    }
}

EXPORT void hydra_forward_token(
    void* handle,
    int token_id,
    int pos,
    int compute_logits,
    float* logits_out
) {
    auto* eng = static_cast<HydraEngine*>(handle);
    const int D = eng->D;
    const int q_dim = eng->H_q * eng->dh;
    const int kv_dim = eng->H_kv * eng->dh;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int E = eng->E;
    const int topK = eng->topK;
    const int inter = eng->moe_inter;
    const int D4 = D / 4;
    const int nb_d = D / 32;
    const int nb_i = inter / 32;

    {
        const int8_t* erow = eng->embed_q8.data() + (size_t)token_id * D;
        const float sc = eng->embed_scales[token_id];
        for (int i = 0; i < D; ++i) eng->h_xn[i] = (float)erow[i] * sc;
        eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_x, 0, 0, (size_t)D * sizeof(float), eng->h_xn.data(), 0, nullptr, nullptr);
    }

    size_t g_rms = 256, l_rms = 256;
    size_t g_qkn[2] = { (size_t)(eng->H_q + eng->H_kv) * 128, 1 };
    size_t l_qkn[2] = { 128, 1 };
    size_t g_gqa[2] = { (size_t)eng->H_q * 128, 1 };
    size_t l_gqa[2] = { 128, 1 };
    size_t g_rtr_dual = (size_t)E * 128;
    size_t l_rtr_dual = 128;
    size_t g_add = ((size_t)D + 255) / 256 * 256, l_add = 256;

    auto& r_pairs = eng->scratch_r0;
    auto& r_next_pairs = eng->scratch_r1;
    auto& r_next2_pairs = eng->scratch_r2;
    int gpu_slots[16];
    float gpu_weights[16];
    int ram_ready_slots[16], ram_ready_gids[16];
    float ram_ready_weights[16];
    int ram_wait_slots[16], ram_wait_gids[16];
    float ram_wait_weights[16];
    int prot_slots[28];

    LARGE_INTEGER qpc_freq, t_a, t_b;
    QueryPerformanceFrequency(&qpc_freq);
    double inv_ms = 1000.0 / (double)qpc_freq.QuadPart;

    const bool use_pf1 = (eng->prefetch_top_m > 0 && eng->prefetch_max_layer > 0 && !eng->no_nvme_draft);
    const bool use_pf2 = (use_pf1 && eng->prefetch_d2_top_m > 0 && eng->prefetch_d2_max > 0);

    for (int l = 0; l < eng->L; ++l) {
        const auto& lw = eng->layers[l];
        poll_pending_promos(eng, false);
        QueryPerformanceCounter(&t_a);

        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm1);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4h_1(eng, lw.qkv, eng->d_xn, eng->d_qkv, qkv_dim, D, 0, 0);

        eng->cl.SetKernelArg(eng->k_qkn_rope, 0, sizeof(cl_mem), &eng->d_qkv);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 1, sizeof(cl_mem), &lw.q_norm);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 2, sizeof(cl_mem), &lw.k_norm);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 3, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 4, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 5, sizeof(cl_mem), &eng->d_rope_cos);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 6, sizeof(cl_mem), &eng->d_rope_sin);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 7, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 8, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 9, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 10, sizeof(int), &q_dim);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 11, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 12, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 13, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 14, sizeof(int), &pos);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 15, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_qkn_rope, 2, nullptr, g_qkn, l_qkn, 0, nullptr, nullptr);

        eng->cl.SetKernelArg(eng->k_gqa, 0, sizeof(cl_mem), &eng->d_qkv);
        eng->cl.SetKernelArg(eng->k_gqa, 1, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 2, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 3, sizeof(cl_mem), &eng->d_attn_out);
        eng->cl.SetKernelArg(eng->k_gqa, 4, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_gqa, 5, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_gqa, 6, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_gqa, 7, sizeof(int), &q_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 8, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 9, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_gqa, 10, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_gqa, 11, sizeof(int), &pos);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_gqa, 2, nullptr, g_gqa, l_gqa, 0, nullptr, nullptr);

        launch_q4h_1(eng, lw.o, eng->d_attn_out, eng->d_x, D, q_dim, 0, 1);

        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm2);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        int n_la = 0;
        if (use_pf1 && l + 1 < eng->L) n_la = 1;
        if (use_pf2 && l + 2 < eng->L) n_la = 2;
        cl_mem w_n1 = (n_la >= 1) ? eng->layers[l + 1].router_w : lw.router_w;
        cl_mem w_n2 = (n_la >= 2) ? eng->layers[l + 2].router_w : lw.router_w;
        eng->cl.SetKernelArg(eng->k_router_dual, 0, sizeof(cl_mem), &lw.router_w);
        eng->cl.SetKernelArg(eng->k_router_dual, 1, sizeof(cl_mem), &w_n1);
        eng->cl.SetKernelArg(eng->k_router_dual, 2, sizeof(cl_mem), &w_n2);
        eng->cl.SetKernelArg(eng->k_router_dual, 3, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_router_dual, 4, sizeof(cl_mem), &eng->d_sync_out);
        eng->cl.SetKernelArg(eng->k_router_dual, 5, sizeof(int), &E);
        eng->cl.SetKernelArg(eng->k_router_dual, 6, sizeof(int), &D4);
        eng->cl.SetKernelArg(eng->k_router_dual, 7, sizeof(int), &n_la);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_router_dual, 1, nullptr, &g_rtr_dual, &l_rtr_dual, 0, nullptr, nullptr);

        size_t sync_floats = (size_t)D + (size_t)(1 + n_la) * E;
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_sync_out, 1, 0, sync_floats * sizeof(float), eng->h_sync_out.data(), 0, nullptr, nullptr);
        QueryPerformanceCounter(&t_b);
        eng->prof_attn_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;

        const float* cur_xn = eng->h_sync_out.data();
        const float* cur_rtr = eng->h_sync_out.data() + D;
        const float* nxt_rtr = eng->h_sync_out.data() + D + E;
        const float* nxt2_rtr = eng->h_sync_out.data() + D + 2 * E;

        if (eng->capture_layers) {
            std::memcpy(eng->h_layer_trace.data() + (size_t)l * D, cur_xn, (size_t)D * sizeof(float));
        }

        QueryPerformanceCounter(&t_a);
        float rmax = cur_rtr[0];
        for (int e = 1; e < E; ++e) if (cur_rtr[e] > rmax) rmax = cur_rtr[e];
        float rsum = 0.0f;
        for (int e = 0; e < E; ++e) {
            float ex = std::exp(cur_rtr[e] - rmax);
            r_pairs[e] = {ex, e};
            rsum += ex;
        }
        std::partial_sort(r_pairs.begin(), r_pairs.begin() + topK, r_pairs.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        float top_sum = 0.0f;
        for (int k = 0; k < topK; ++k) {
            r_pairs[k].first /= rsum;
            top_sum += r_pairs[k].first;
            if (eng->capture_layers) eng->h_topk_trace[(size_t)l * topK + k] = r_pairs[k].second;
        }
        if (eng->norm_topk_prob && top_sum > 1e-12f) {
            for (int k = 0; k < topK; ++k) r_pairs[k].first /= top_sum;
        }

        int use_k = (eng->active_topk > 0 && eng->active_topk < topK) ? eng->active_topk : topK;
        int n_gpu = 0, n_ready = 0, n_wait = 0, n_prot = 0;
        int miss_gids_tmp[16];
        float miss_w_tmp[16];
        int n_miss_new = 0;
        float kept_wsum = 0.0f;
        eng->step_counter++;

        for (int k = 0; k < use_k; ++k) {
            int e = r_pairs[k].second;
            float w = r_pairs[k].first;
            int gid = l * E + e;
            int vslot = eng->gid_vram_slot[gid];
            if (vslot >= 0) {
                eng->gid_hits[gid]++;
                eng->gid_last_step[gid] = eng->step_counter;
                eng->stats.tier1_vram_hits++;
                gpu_slots[n_gpu] = vslot;
                gpu_weights[n_gpu] = w;
                kept_wsum += w;
                n_gpu++;
            } else {
                int rslot = eng->gid_ram_slot[gid];
                if (rslot >= 0) {
                    eng->gid_hits[gid]++;
                    eng->gid_last_step[gid] = eng->step_counter;
                    if (eng->slot_was_prefetch[rslot]) {
                        eng->prefetch_hits++;
                        eng->slot_was_prefetch[rslot] = 0;
                    }
                    eng->slot_pin_layer[rslot] = l;
                    prot_slots[n_prot++] = rslot;
                    if (eng->is_slot_inflight(rslot)) {
                        eng->stats.tier3_nvme_misses++;
                        ram_wait_slots[n_wait] = rslot;
                        ram_wait_gids[n_wait] = gid;
                        ram_wait_weights[n_wait] = w;
                        n_wait++;
                    } else {
                        eng->stats.tier2_ram_hits++;
                        ram_ready_slots[n_ready] = rslot;
                        ram_ready_gids[n_ready] = gid;
                        ram_ready_weights[n_ready] = w;
                        n_ready++;
                    }
                    kept_wsum += w;
                } else {
                    if (eng->no_nvme_draft && (n_gpu + n_ready + n_wait) > 0) {
                        continue;
                    }
                    if (eng->cold_tail_skip > 0.0f && k >= 4 && w < eng->cold_tail_skip && (n_gpu + n_ready + n_wait + n_miss_new) >= 4) {
                        continue;
                    }
                    eng->gid_hits[gid]++;
                    eng->gid_last_step[gid] = eng->step_counter;
                    eng->stats.tier3_nvme_misses++;
                    miss_gids_tmp[n_miss_new] = gid;
                    miss_w_tmp[n_miss_new] = w;
                    kept_wsum += w;
                    n_miss_new++;
                }
            }
        }
        if (eng->no_nvme_draft && (n_gpu + n_ready + n_wait) == 0) {
            for (int k = use_k; k < topK; ++k) {
                int e = r_pairs[k].second;
                float w = r_pairs[k].first;
                int gid = l * E + e;
                int vslot = eng->gid_vram_slot[gid];
                if (vslot >= 0) {
                    gpu_slots[n_gpu] = vslot;
                    gpu_weights[n_gpu] = w;
                    kept_wsum += w;
                    n_gpu++;
                    break;
                }
                int rslot = eng->gid_ram_slot[gid];
                if (rslot >= 0 && !eng->is_slot_inflight(rslot)) {
                    ram_ready_slots[n_ready] = rslot;
                    ram_ready_gids[n_ready] = gid;
                    ram_ready_weights[n_ready] = w;
                    prot_slots[n_prot++] = rslot;
                    kept_wsum += w;
                    n_ready++;
                    break;
                }
            }
        }
        if (kept_wsum > 1e-12f && kept_wsum < 0.9999f) {
            float inv_k = 1.0f / kept_wsum;
            for (int i = 0; i < n_gpu; ++i) gpu_weights[i] *= inv_k;
            for (int i = 0; i < n_ready; ++i) ram_ready_weights[i] *= inv_k;
            for (int i = 0; i < n_wait; ++i) ram_wait_weights[i] *= inv_k;
            for (int i = 0; i < n_miss_new; ++i) miss_w_tmp[i] *= inv_k;
        }

        for (int m = 0; m < n_miss_new; ++m) {
            int gid = miss_gids_tmp[m];
            int rslot = allocate_ram_slot_protected(eng, gid, prot_slots, n_prot, l);
            eng->slot_pin_layer[rslot] = l;
            prot_slots[n_prot++] = rslot;
            ram_wait_slots[n_wait] = rslot;
            ram_wait_gids[n_wait] = gid;
            ram_wait_weights[n_wait] = miss_w_tmp[m];
            n_wait++;
            eng->enqueue_io_job(gid, rslot, eng->h_ram_pool.data() + (size_t)rslot * eng->expert_stride, true);
        }

        if (n_la >= 1) {
            int top_m = std::min(E, eng->prefetch_top_m);
            for (int e = 0; e < E; ++e) r_next_pairs[e] = {nxt_rtr[e], e};
            std::partial_sort(r_next_pairs.begin(), r_next_pairs.begin() + top_m, r_next_pairs.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            int issued_now = 0;
            for (int k = 0; k < top_m && issued_now < eng->prefetch_max_layer; ++k) {
                int gid_n = (l + 1) * E + r_next_pairs[k].second;
                if (eng->gid_vram_slot[gid_n] >= 0 || eng->gid_ram_slot[gid_n] >= 0) continue;
                int rslot_n = allocate_ram_slot_protected(eng, gid_n, prot_slots, n_prot, l);
                eng->slot_pin_layer[rslot_n] = l + 1;
                eng->slot_was_prefetch[rslot_n] = 1;
                prot_slots[n_prot++] = rslot_n;
                eng->enqueue_io_job(gid_n, rslot_n, eng->h_ram_pool.data() + (size_t)rslot_n * eng->expert_stride, false);
                eng->prefetch_issued++;
                issued_now++;
            }
        }
        if (n_la >= 2) {
            int top_m2 = std::min(E, eng->prefetch_d2_top_m);
            for (int e = 0; e < E; ++e) r_next2_pairs[e] = {nxt2_rtr[e], e};
            std::partial_sort(r_next2_pairs.begin(), r_next2_pairs.begin() + top_m2, r_next2_pairs.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            int issued2 = 0;
            for (int k = 0; k < top_m2 && issued2 < eng->prefetch_d2_max; ++k) {
                int gid_n2 = (l + 2) * E + r_next2_pairs[k].second;
                if (eng->gid_vram_slot[gid_n2] >= 0 || eng->gid_ram_slot[gid_n2] >= 0) continue;
                int rslot_n2 = allocate_ram_slot_protected(eng, gid_n2, prot_slots, n_prot, l);
                eng->slot_pin_layer[rslot_n2] = l + 2;
                eng->slot_was_prefetch[rslot_n2] = 1;
                prot_slots[n_prot++] = rslot_n2;
                eng->enqueue_io_job(gid_n2, rslot_n2, eng->h_ram_pool.data() + (size_t)rslot_n2 * eng->expert_stride, false);
                eng->prefetch_issued++;
                issued2++;
            }
        }
        QueryPerformanceCounter(&t_b);
        eng->prof_route_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;

        if (n_gpu > 0) {
            QueryPerformanceCounter(&t_a);
            int zero_slot = 0;
            eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_gpu_slots, 0, 0, (size_t)n_gpu * sizeof(int32_t), gpu_slots, 0, nullptr, nullptr);
            eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_gpu_weights, 0, 0, (size_t)n_gpu * sizeof(float), gpu_weights, 0, nullptr, nullptr);

            size_t g_gu[2] = { (((size_t)inter + (eng->exp_is_q3 ? 15 : 7)) / (eng->exp_is_q3 ? 16 : 8)) * 128, (size_t)n_gpu };
            size_t l_gu[2] = { 128, 1 };
            eng->cl.SetKernelArg(eng->k_moe_gu, 0, sizeof(cl_mem), &eng->d_vram_pool);
            eng->cl.SetKernelArg(eng->k_moe_gu, 1, sizeof(cl_mem), &eng->d_gpu_slots);
            eng->cl.SetKernelArg(eng->k_moe_gu, 2, sizeof(cl_mem), &eng->d_xn);
            eng->cl.SetKernelArg(eng->k_moe_gu, 3, sizeof(cl_mem), &eng->d_moe_act);
            eng->cl.SetKernelArg(eng->k_moe_gu, 4, sizeof(int), &n_gpu);
            eng->cl.SetKernelArg(eng->k_moe_gu, 5, sizeof(int), &inter);
            eng->cl.SetKernelArg(eng->k_moe_gu, 6, sizeof(int), &nb_d);
            eng->cl.SetKernelArg(eng->k_moe_gu, 7, sizeof(int), &zero_slot);
            eng->cl.SetKernelArg(eng->k_moe_gu, 8, sizeof(uint64_t), &eng->expert_stride);
            eng->cl.SetKernelArg(eng->k_moe_gu, 9, sizeof(uint64_t), &eng->up_q_off);
            eng->cl.SetKernelArg(eng->k_moe_gu, 10, sizeof(uint64_t), &eng->gate_s_off);
            eng->cl.SetKernelArg(eng->k_moe_gu, 11, sizeof(uint64_t), &eng->up_s_off);
            eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_moe_gu, 2, nullptr, g_gu, l_gu, 0, nullptr, nullptr);

            size_t g_dn = (((size_t)D + 31) / 32) * 128;
            size_t l_dn = 128;
            eng->cl.SetKernelArg(eng->k_moe_dn, 0, sizeof(cl_mem), &eng->d_vram_pool);
            eng->cl.SetKernelArg(eng->k_moe_dn, 1, sizeof(cl_mem), &eng->d_gpu_slots);
            eng->cl.SetKernelArg(eng->k_moe_dn, 2, sizeof(cl_mem), &eng->d_gpu_weights);
            eng->cl.SetKernelArg(eng->k_moe_dn, 3, sizeof(cl_mem), &eng->d_moe_act);
            eng->cl.SetKernelArg(eng->k_moe_dn, 4, sizeof(cl_mem), &eng->d_x);
            eng->cl.SetKernelArg(eng->k_moe_dn, 5, sizeof(int), &n_gpu);
            eng->cl.SetKernelArg(eng->k_moe_dn, 6, sizeof(int), &D);
            eng->cl.SetKernelArg(eng->k_moe_dn, 7, sizeof(int), &nb_i);
            eng->cl.SetKernelArg(eng->k_moe_dn, 8, sizeof(int), &zero_slot);
            eng->cl.SetKernelArg(eng->k_moe_dn, 9, sizeof(uint64_t), &eng->expert_stride);
            eng->cl.SetKernelArg(eng->k_moe_dn, 10, sizeof(uint64_t), &eng->down_q_off);
            eng->cl.SetKernelArg(eng->k_moe_dn, 11, sizeof(uint64_t), &eng->down_s_off);
            eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_moe_dn, 1, nullptr, &g_dn, &l_dn, 0, nullptr, nullptr);
            eng->cl.Flush(eng->queue);
            QueryPerformanceCounter(&t_b);
            eng->prof_gpu_moe_enq_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;
        }

        if (n_ready > 0 || n_wait > 0) {
            QueryPerformanceCounter(&t_a);
            std::memset(eng->h_cpu_delta.data(), 0, (size_t)D * sizeof(float));
            quantize_vec_q8_0(cur_xn, eng->h_xq_d.data(), eng->h_xs_d.data(), D);

            if (n_ready > 0) {
                if (!eng->exp_is_q3) {
                    run_cpu_experts_multi_q4(
                        eng->h_ram_pool.data(), eng->expert_stride,
                        eng->gate_s_off, eng->up_q_off, eng->up_s_off, eng->down_q_off, eng->down_s_off,
                        ram_ready_slots, ram_ready_weights, n_ready,
                        eng->h_xq_d.data(), eng->h_xs_d.data(),
                        eng->h_act.data(), eng->h_xq_i.data(), eng->h_xs_i.data(),
                        eng->h_cpu_delta.data(), inter, D, eng->cpu_threads
                    );
                } else {
                    for (int r = 0; r < n_ready; ++r) {
                        run_cpu_expert_fused(eng, ram_ready_slots[r], 0, ram_ready_weights[r]);
                    }
                }
            }
            QueryPerformanceCounter(&t_b);
            eng->prof_cpu_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;

            if (n_wait > 0) {
                QueryPerformanceCounter(&t_a);
                for (int w = 0; w < n_wait; ++w) {
                    eng->wait_slot_ready(ram_wait_slots[w]);
                }
                QueryPerformanceCounter(&t_b);
                eng->prof_io_wait_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;

                QueryPerformanceCounter(&t_a);
                if (!eng->exp_is_q3) {
                    run_cpu_experts_multi_q4(
                        eng->h_ram_pool.data(), eng->expert_stride,
                        eng->gate_s_off, eng->up_q_off, eng->up_s_off, eng->down_q_off, eng->down_s_off,
                        ram_wait_slots, ram_wait_weights, n_wait,
                        eng->h_xq_d.data(), eng->h_xs_d.data(),
                        eng->h_act.data(), eng->h_xq_i.data(), eng->h_xs_i.data(),
                        eng->h_cpu_delta.data(), inter, D, eng->cpu_threads
                    );
                } else {
                    for (int w = 0; w < n_wait; ++w) {
                        run_cpu_expert_fused(eng, ram_wait_slots[w], 0, ram_wait_weights[w]);
                    }
                }
                QueryPerformanceCounter(&t_b);
                eng->prof_cpu_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;
            }

            QueryPerformanceCounter(&t_a);
            eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_cpu_delta, 0, 0, (size_t)D * sizeof(float), eng->h_cpu_delta.data(), 0, nullptr, nullptr);
            eng->cl.SetKernelArg(eng->k_add, 0, sizeof(cl_mem), &eng->d_x);
            eng->cl.SetKernelArg(eng->k_add, 1, sizeof(cl_mem), &eng->d_cpu_delta);
            eng->cl.SetKernelArg(eng->k_add, 2, sizeof(int), &D);
            eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_add, 1, nullptr, &g_add, &l_add, 0, nullptr, nullptr);
            QueryPerformanceCounter(&t_b);
            eng->prof_add_enq_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;

            QueryPerformanceCounter(&t_a);
            int promoted = 0;
            for (int r = 0; r < n_ready && promoted < 1; ++r) {
                if (maybe_promote_exclusive_to_vram(eng, ram_ready_gids[r], ram_ready_slots[r], l)) promoted++;
            }
            for (int w = 0; w < n_wait && promoted < 1; ++w) {
                if (maybe_promote_exclusive_to_vram(eng, ram_wait_gids[w], ram_wait_slots[w], l)) promoted++;
            }
            QueryPerformanceCounter(&t_b);
            eng->prof_promo_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;
        }
    }

    if (compute_logits && logits_out) {
        QueryPerformanceCounter(&t_a);
        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &eng->d_final_norm);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4h_1(eng, eng->d_lm_head, eng->d_xn, eng->d_logits, eng->V, D, 0, 0);
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_logits, 1, 0, (size_t)eng->V * sizeof(float), logits_out, 0, nullptr, nullptr);
        QueryPerformanceCounter(&t_b);
        eng->prof_lm_ms += (double)(t_b.QuadPart - t_a.QuadPart) * inv_ms;
    } else {
        eng->cl.Finish(eng->queue);
    }
}

static void prefill_micro_batch(
    HydraEngine* eng,
    const int32_t* token_ids,
    int B_cnt,
    int start_pos,
    int compute_last_logits,
    float* logits_out
) {
    if (B_cnt == 1) {
        hydra_forward_token(eng, token_ids[0], start_pos, compute_last_logits, logits_out);
        return;
    }
    eng->wait_all_io();
    poll_pending_promos(eng, true);
    const int D = eng->D;
    const int q_dim = eng->H_q * eng->dh;
    const int kv_dim = eng->H_kv * eng->dh;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int E = eng->E;
    const int topK = eng->topK;
    const int inter = eng->moe_inter;
    const int D4 = D / 4;
    const int nb_d = D / 32;
    const int nb_i = inter / 32;

    for (int u = 0; u < B_cnt; ++u) {
        int tid = token_ids[u];
        const int8_t* erow = eng->embed_q8.data() + (size_t)tid * D;
        const float sc = eng->embed_scales[tid];
        float* xu = eng->h_xn.data() + (size_t)u * D;
        for (int i = 0; i < D; ++i) xu[i] = (float)erow[i] * sc;
    }
    eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_x, 0, 0, (size_t)B_cnt * D * sizeof(float), eng->h_xn.data(), 0, nullptr, nullptr);

    size_t g_rms = (size_t)B_cnt * 256, l_rms = 256;
    size_t g_qkn[2] = { (size_t)(eng->H_q + eng->H_kv) * 128, (size_t)B_cnt };
    size_t l_qkn[2] = { 128, 1 };
    size_t g_gqa[2] = { (size_t)eng->H_q * 128, (size_t)B_cnt };
    size_t l_gqa[2] = { 128, 1 };
    size_t g_rtr[2] = { (size_t)E * 128, (size_t)B_cnt };
    size_t l_rtr[2] = { 128, 1 };
    int total_bd = B_cnt * D;
    size_t g_add = ((size_t)total_bd + 255) / 256 * 256, l_add = 256;

    std::vector<std::pair<float, int>> r_pairs(E);
    std::vector<std::vector<std::pair<int, float>>> exp_tokens(E);

    for (int l = 0; l < eng->L; ++l) {
        const auto& lw = eng->layers[l];

        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm1);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4h_batch(eng, lw.qkv, eng->d_xn, eng->d_qkv, qkv_dim, D, B_cnt, 0);

        eng->cl.SetKernelArg(eng->k_qkn_rope, 0, sizeof(cl_mem), &eng->d_qkv);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 1, sizeof(cl_mem), &lw.q_norm);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 2, sizeof(cl_mem), &lw.k_norm);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 3, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 4, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 5, sizeof(cl_mem), &eng->d_rope_cos);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 6, sizeof(cl_mem), &eng->d_rope_sin);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 7, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 8, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 9, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 10, sizeof(int), &q_dim);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 11, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 12, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 13, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 14, sizeof(int), &start_pos);
        eng->cl.SetKernelArg(eng->k_qkn_rope, 15, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_qkn_rope, 2, nullptr, g_qkn, l_qkn, 0, nullptr, nullptr);

        eng->cl.SetKernelArg(eng->k_gqa, 0, sizeof(cl_mem), &eng->d_qkv);
        eng->cl.SetKernelArg(eng->k_gqa, 1, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 2, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 3, sizeof(cl_mem), &eng->d_attn_out);
        eng->cl.SetKernelArg(eng->k_gqa, 4, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_gqa, 5, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_gqa, 6, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_gqa, 7, sizeof(int), &q_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 8, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 9, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_gqa, 10, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_gqa, 11, sizeof(int), &start_pos);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_gqa, 2, nullptr, g_gqa, l_gqa, 0, nullptr, nullptr);

        launch_q4h_batch(eng, lw.o, eng->d_attn_out, eng->d_x, D, q_dim, B_cnt, 1);

        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm2);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        eng->cl.SetKernelArg(eng->k_router, 0, sizeof(cl_mem), &lw.router_w);
        eng->cl.SetKernelArg(eng->k_router, 1, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_router, 2, sizeof(cl_mem), &eng->d_router_out);
        eng->cl.SetKernelArg(eng->k_router, 3, sizeof(int), &E);
        eng->cl.SetKernelArg(eng->k_router, 4, sizeof(int), &D4);
        eng->cl.SetKernelArg(eng->k_router, 5, sizeof(int), &B_cnt);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_router, 2, nullptr, g_rtr, l_rtr, 0, nullptr, nullptr);

        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_xn, 0, 0, (size_t)B_cnt * D * sizeof(float), eng->h_xn.data(), 0, nullptr, nullptr);
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_router_out, 1, 0, (size_t)B_cnt * E * sizeof(float), eng->h_router.data(), 0, nullptr, nullptr);

        for (int e = 0; e < E; ++e) exp_tokens[e].clear();
        for (int u = 0; u < B_cnt; ++u) {
            const float* ru = eng->h_router.data() + (size_t)u * E;
            float rmax = ru[0];
            for (int e = 1; e < E; ++e) if (ru[e] > rmax) rmax = ru[e];
            float rsum = 0.0f;
            for (int e = 0; e < E; ++e) {
                float ex = std::exp(ru[e] - rmax);
                r_pairs[e] = {ex, e};
                rsum += ex;
            }
            std::partial_sort(r_pairs.begin(), r_pairs.begin() + topK, r_pairs.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            float top_sum = 0.0f;
            for (int k = 0; k < topK; ++k) {
                r_pairs[k].first /= rsum;
                top_sum += r_pairs[k].first;
            }
            if (eng->norm_topk_prob && top_sum > 1e-12f) {
                for (int k = 0; k < topK; ++k) r_pairs[k].first /= top_sum;
            }
            for (int k = 0; k < topK; ++k) {
                exp_tokens[r_pairs[k].second].push_back({u, r_pairs[k].first});
            }
        }

        std::memset(eng->h_cpu_delta.data(), 0, (size_t)B_cnt * D * sizeof(float));
        for (int u = 0; u < B_cnt; ++u) {
            quantize_vec_q8_0(
                eng->h_xn.data() + (size_t)u * D,
                eng->h_xq_d.data() + (size_t)u * D,
                eng->h_xs_d.data() + (size_t)u * (D / 32),
                D
            );
        }

        std::vector<int> vram_es, ram_es, miss_es;
        std::vector<int> prot;
        eng->step_counter++;
        for (int e = 0; e < E; ++e) {
            if (exp_tokens[e].empty()) continue;
            int gid = l * E + e;
            eng->gid_hits[gid] += (uint32_t)exp_tokens[e].size();
            eng->gid_last_step[gid] = eng->step_counter;
            if (eng->gid_vram_slot[gid] >= 0) {
                eng->stats.tier1_vram_hits += exp_tokens[e].size();
                vram_es.push_back(e);
            } else if (eng->gid_ram_slot[gid] >= 0) {
                eng->stats.tier2_ram_hits += exp_tokens[e].size();
                ram_es.push_back(e);
                prot.push_back(eng->gid_ram_slot[gid]);
            } else {
                eng->stats.tier3_nvme_misses++;
                miss_es.push_back(e);
            }
        }

        if (!vram_es.empty()) {
            int32_t gs_all[MAX_PREFILL_B * 16];
            float gw_all[MAX_PREFILL_B * 16];
            int ng_u[MAX_PREFILL_B];
            bool any_gpu = false;
            for (int u = 0; u < B_cnt; ++u) {
                int ng = 0;
                for (int e : vram_es) {
                    for (const auto& pr : exp_tokens[e]) {
                        if (pr.first == u) {
                            gs_all[u * 16 + ng] = eng->gid_vram_slot[l * E + e];
                            gw_all[u * 16 + ng] = pr.second;
                            ng++;
                        }
                    }
                }
                ng_u[u] = ng;
                if (ng > 0) any_gpu = true;
            }
            if (any_gpu) {
                eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_gpu_slots, 0, 0, (size_t)B_cnt * 16 * sizeof(int32_t), gs_all, 0, nullptr, nullptr);
                eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_gpu_weights, 0, 0, (size_t)B_cnt * 16 * sizeof(float), gw_all, 0, nullptr, nullptr);
                for (int u = 0; u < B_cnt; ++u) {
                    int ng = ng_u[u];
                    if (ng == 0) continue;
                    size_t g_gu[2] = { (((size_t)inter + (eng->exp_is_q3 ? 15 : 7)) / (eng->exp_is_q3 ? 16 : 8)) * 128, (size_t)ng };
                    size_t l_gu[2] = { 128, 1 };
                    eng->cl.SetKernelArg(eng->k_moe_gu, 0, sizeof(cl_mem), &eng->d_vram_pool);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 1, sizeof(cl_mem), &eng->d_gpu_slots);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 2, sizeof(cl_mem), &eng->d_xn);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 3, sizeof(cl_mem), &eng->d_moe_act);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 4, sizeof(int), &ng);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 5, sizeof(int), &inter);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 6, sizeof(int), &nb_d);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 7, sizeof(int), &u);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 8, sizeof(uint64_t), &eng->expert_stride);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 9, sizeof(uint64_t), &eng->up_q_off);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 10, sizeof(uint64_t), &eng->gate_s_off);
                    eng->cl.SetKernelArg(eng->k_moe_gu, 11, sizeof(uint64_t), &eng->up_s_off);
                    eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_moe_gu, 2, nullptr, g_gu, l_gu, 0, nullptr, nullptr);

                    size_t g_dn = (((size_t)D + 31) / 32) * 128;
                    size_t l_dn = 128;
                    eng->cl.SetKernelArg(eng->k_moe_dn, 0, sizeof(cl_mem), &eng->d_vram_pool);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 1, sizeof(cl_mem), &eng->d_gpu_slots);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 2, sizeof(cl_mem), &eng->d_gpu_weights);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 3, sizeof(cl_mem), &eng->d_moe_act);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 4, sizeof(cl_mem), &eng->d_x);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 5, sizeof(int), &ng);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 6, sizeof(int), &D);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 7, sizeof(int), &nb_i);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 8, sizeof(int), &u);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 9, sizeof(uint64_t), &eng->expert_stride);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 10, sizeof(uint64_t), &eng->down_q_off);
                    eng->cl.SetKernelArg(eng->k_moe_dn, 11, sizeof(uint64_t), &eng->down_s_off);
                    eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_moe_dn, 1, nullptr, &g_dn, &l_dn, 0, nullptr, nullptr);
                }
                eng->cl.Flush(eng->queue);
            }
        }

        std::vector<int> miss_slots_v;
        if (!miss_es.empty()) {
            std::vector<AsyncIoJob> jobs;
            jobs.reserve(miss_es.size());
            miss_slots_v.reserve(miss_es.size());
            for (int e : miss_es) {
                int gid = l * E + e;
                int rslot = allocate_ram_slot_protected(eng, gid, prot.data(), (int)prot.size(), l);
                prot.push_back(rslot);
                miss_slots_v.push_back(rslot);
                jobs.push_back({gid, rslot, eng->h_ram_pool.data() + (size_t)rslot * eng->expert_stride});
            }
            eng->submit_io_batch(jobs);
        }

        for (int e : ram_es) {
            int rslot = eng->gid_ram_slot[l * E + e];
            for (const auto& pr : exp_tokens[e]) {
                run_cpu_expert_fused(eng, rslot, pr.first, pr.second);
            }
        }

        if (!miss_es.empty()) {
            eng->wait_io_batch();
            for (size_t mi = 0; mi < miss_es.size(); ++mi) {
                int e = miss_es[mi];
                int rslot = miss_slots_v[mi];
                for (const auto& pr : exp_tokens[e]) {
                    run_cpu_expert_fused(eng, rslot, pr.first, pr.second);
                }
            }
        }

        eng->cl.EnqueueWriteBuffer(eng->queue, eng->d_cpu_delta, 0, 0, (size_t)B_cnt * D * sizeof(float), eng->h_cpu_delta.data(), 0, nullptr, nullptr);
        eng->cl.SetKernelArg(eng->k_add, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_add, 1, sizeof(cl_mem), &eng->d_cpu_delta);
        eng->cl.SetKernelArg(eng->k_add, 2, sizeof(int), &total_bd);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_add, 1, nullptr, &g_add, &l_add, 0, nullptr, nullptr);
    }

    if (compute_last_logits == 2 && logits_out && B_cnt <= 6) {
        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &eng->d_final_norm);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4h_batch(eng, eng->d_lm_head, eng->d_xn, eng->d_logits, eng->V, D, B_cnt, 0);
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_logits, 1, 0, (size_t)B_cnt * eng->V * sizeof(float), logits_out, 0, nullptr, nullptr);
    } else if (compute_last_logits == 1 && logits_out) {
        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &eng->d_final_norm);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4h_1(eng, eng->d_lm_head, eng->d_xn, eng->d_logits, eng->V, D, B_cnt - 1, 0);
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_logits, 1, 0, (size_t)eng->V * sizeof(float), logits_out, 0, nullptr, nullptr);
    } else {
        eng->cl.Finish(eng->queue);
    }
}

EXPORT void hydra_verify_batch(
    void* handle,
    const int32_t* token_ids,
    int B_cnt,
    int start_pos,
    float* logits_out_bv
) {
    if (!handle || !token_ids || !logits_out_bv || B_cnt <= 0 || B_cnt > 6) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    if (B_cnt == 1) {
        hydra_forward_token(eng, token_ids[0], start_pos, 1, logits_out_bv);
        return;
    }
    prefill_micro_batch(eng, token_ids, B_cnt, start_pos, 2, logits_out_bv);
}

EXPORT void hydra_prefill_tokens(
    void* handle,
    const int32_t* token_ids,
    int n_tokens,
    int start_pos,
    float* logits_out
) {
    auto* eng = static_cast<HydraEngine*>(handle);
    for (int off = 0; off < n_tokens; off += MAX_PREFILL_B) {
        int cnt = std::min(MAX_PREFILL_B, n_tokens - off);
        int is_last = (off + cnt >= n_tokens && logits_out != nullptr) ? 1 : 0;
        prefill_micro_batch(eng, token_ids + off, cnt, start_pos + off, is_last, is_last ? logits_out : nullptr);
    }
}

EXPORT void hydra_set_zero_lag_mode(int enable) {
    SetPriorityClass(GetCurrentProcess(), enable ? BELOW_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS);
}

EXPORT void hydra_read_hidden(void* handle, float* out_d) {
    if (!handle || !out_d) return;
    auto* eng = static_cast<HydraEngine*>(handle);
    eng->cl.EnqueueReadBuffer(eng->queue, eng->d_x, 1, 0, (size_t)eng->D * sizeof(float), out_d, 0, nullptr, nullptr);
}

EXPORT void hydra_set_cold_tail_skip(void* handle, float thresh) {
    if (handle) static_cast<HydraEngine*>(handle)->cold_tail_skip = thresh;
}

EXPORT int hydra_save_hot_cache(void* handle, const char* path) {
    if (!handle || !path) return 0;
    auto* eng = static_cast<HydraEngine*>(handle);
    int total = eng->L * eng->E;
    std::vector<std::pair<uint32_t, int32_t>> ranked;
    ranked.reserve(total);
    for (int g = 0; g < total; ++g) {
        if (eng->gid_hits[g] > 0) ranked.push_back({eng->gid_hits[g], g});
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    int n_v = std::min((int)ranked.size(), eng->vram_slots);
    int n_r = std::min((int)ranked.size() - n_v, eng->ram_slots);
    FILE* f = std::fopen(path, "wb");
    if (!f) return 0;
    int32_t hdr[2] = {n_v, n_r};
    std::fwrite(hdr, sizeof(int32_t), 2, f);
    for (int i = 0; i < n_v + n_r; ++i) {
        int32_t rec[2] = {ranked[i].second, (int32_t)ranked[i].first};
        std::fwrite(rec, sizeof(int32_t), 2, f);
    }
    std::fclose(f);
    return n_v + n_r;
}

EXPORT int hydra_prewarm_hot_cache(void* handle, const char* path) {
    if (!handle || !path) return 0;
    auto* eng = static_cast<HydraEngine*>(handle);
    FILE* f = std::fopen(path, "rb");
    if (!f) return 0;
    int32_t hdr[2] = {0, 0};
    if (std::fread(hdr, sizeof(int32_t), 2, f) != 2) {
        std::fclose(f);
        return 0;
    }
    int n_v = std::min((int)hdr[0], eng->vram_slots);
    int n_r = std::min((int)hdr[1], eng->ram_slots);
    std::vector<int32_t> raw((size_t)(hdr[0] + hdr[1]) * 2);
    std::fread(raw.data(), sizeof(int32_t), raw.size(), f);
    std::fclose(f);

    const int v_chunk = 32;
    AlignedBuffer tmp_v;
    tmp_v.resize((size_t)std::min(n_v, v_chunk) * eng->expert_stride);
    for (int base = 0; base < n_v; base += v_chunk) {
        int cnt = std::min(v_chunk, n_v - base);
        std::vector<AsyncIoJob> vjobs;
        vjobs.reserve(cnt);
        for (int j = 0; j < cnt; ++j) {
            int i = base + j;
            int g = raw[i * 2];
            uint32_t hc = (uint32_t)std::max(4, std::min(12, raw[i * 2 + 1] / 3));
            eng->vram_slot_gid[i] = g;
            eng->gid_vram_slot[g] = i;
            eng->gid_hits[g] = hc;
            vjobs.push_back({g, -1, tmp_v.data() + (size_t)j * eng->expert_stride});
        }
        eng->submit_io_batch(vjobs);
        eng->wait_io_batch();
        eng->cl.EnqueueWriteBuffer(
            eng->queue,
            eng->d_vram_pool,
            1,
            (size_t)base * eng->expert_stride,
            (size_t)cnt * eng->expert_stride,
            tmp_v.data(),
            0,
            nullptr,
            nullptr
        );
    }
    tmp_v.release();

    std::vector<AsyncIoJob> rjobs;
    for (int i = 0; i < n_r; ++i) {
        int idx = hdr[0] + i;
        int g = raw[idx * 2];
        if (eng->gid_vram_slot[g] >= 0) continue;
        uint32_t hc = (uint32_t)std::max(1, std::min(6, raw[idx * 2 + 1] / 3));
        eng->ram_slot_gid[i] = g;
        eng->gid_ram_slot[g] = i;
        eng->gid_hits[g] = hc;
        rjobs.push_back({g, i, eng->h_ram_pool.data() + (size_t)i * eng->expert_stride});
    }
    if (!rjobs.empty()) {
        eng->submit_io_batch(rjobs);
        eng->wait_io_batch();
    }
    return n_v + n_r;
}
