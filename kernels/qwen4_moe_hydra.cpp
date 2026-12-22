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
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "qwen4_hydra_opencl.h"

#define EXPORT extern "C" __declspec(dllexport)

// ============================================================================
// Zero-SDK Dynamic OpenCL 1.2 Loader
// ============================================================================
#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_KERNEL_FUNCTION_NAME 0x1190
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
typedef cl_int (__stdcall *pfn_clEnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*);
typedef cl_program (__stdcall *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (__stdcall *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (__stdcall *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_kernel (__stdcall *pfn_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (__stdcall *pfn_clGetKernelInfo)(cl_kernel, cl_uint, size_t, void*, size_t*);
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
    pfn_clEnqueueCopyBuffer EnqueueCopyBuffer = nullptr;
    pfn_clCreateProgramWithSource CreateProgramWithSource = nullptr;
    pfn_clBuildProgram BuildProgram = nullptr;
    pfn_clGetProgramBuildInfo GetProgramBuildInfo = nullptr;
    pfn_clCreateKernel CreateKernel = nullptr;
    pfn_clGetKernelInfo GetKernelInfo = nullptr;
    pfn_clSetKernelArg raw_SetKernelArg = nullptr;
    pfn_clEnqueueNDRangeKernel raw_EnqueueNDRangeKernel = nullptr;
    std::atomic<int> err_count{0};

    cl_int SetKernelArg(cl_kernel k, cl_uint idx, size_t sz, const void* val) {
        cl_int r = raw_SetKernelArg(k, idx, sz, val);
        if (r != CL_SUCCESS && err_count.fetch_add(1) < 30) {
            char kn[64] = {}; if (GetKernelInfo) GetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof(kn), kn, nullptr);
            fprintf(stderr, "[CL_ERR] SetKernelArg(%s, arg=%u, sz=%zu) -> %d\n", kn, idx, sz, r);
        }
        return r;
    }
    cl_int EnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint wd, const size_t* go, const size_t* gs, const size_t* ls, cl_uint nw, const cl_event* wl, cl_event* ev) {
        cl_int r = raw_EnqueueNDRangeKernel(q, k, wd, go, gs, ls, nw, wl, ev);
        if (r != CL_SUCCESS && err_count.fetch_add(1) < 30) {
            char kn[64] = {}; if (GetKernelInfo) GetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof(kn), kn, nullptr);
            fprintf(stderr, "[CL_ERR] EnqueueNDRange(%s, g=%zu, l=%zu) -> %d\n", kn, gs ? *gs : 0, ls ? *ls : 0, r);
        }
        return r;
    }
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
#define LOAD_CL(x) x = (pfn_cl##x)GetProcAddress(mod, "cl" #x); if (!x) return false
        LOAD_CL(GetPlatformIDs); LOAD_CL(GetDeviceIDs); LOAD_CL(GetDeviceInfo);
        LOAD_CL(CreateContext); LOAD_CL(CreateCommandQueue); LOAD_CL(CreateBuffer);
        LOAD_CL(EnqueueWriteBuffer); LOAD_CL(EnqueueReadBuffer); LOAD_CL(EnqueueCopyBuffer);
        LOAD_CL(CreateProgramWithSource); LOAD_CL(BuildProgram); LOAD_CL(GetProgramBuildInfo);
        LOAD_CL(CreateKernel); LOAD_CL(GetKernelInfo);
        raw_SetKernelArg = (pfn_clSetKernelArg)GetProcAddress(mod, "clSetKernelArg"); if (!raw_SetKernelArg) return false;
        raw_EnqueueNDRangeKernel = (pfn_clEnqueueNDRangeKernel)GetProcAddress(mod, "clEnqueueNDRangeKernel"); if (!raw_EnqueueNDRangeKernel) return false;
        LOAD_CL(Flush); LOAD_CL(Finish); LOAD_CL(WaitForEvents); LOAD_CL(GetEventInfo);
        LOAD_CL(ReleaseEvent); LOAD_CL(ReleaseMemObject); LOAD_CL(ReleaseKernel);
        LOAD_CL(ReleaseProgram); LOAD_CL(ReleaseCommandQueue); LOAD_CL(ReleaseContext);
#undef LOAD_CL
        return true;
    }
};

// ============================================================================
// Zen 3 Hardware F16C + Pure Integer AVX2 VPMADDUBSW (Q8_K x Q4_K / Q5_K / Q6_K / Q8_0)
// ============================================================================
static inline float f16_to_f32_hw(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
static inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    s = _mm_add_ss(s, _mm_movehl_ps(sh, s));
    return _mm_cvtss_f32(s);
}
static inline int32_t hsum256_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
static inline int32_t hsum128_epi32(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float s = hsum256_ps(acc0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline void dequant_q8_0_row(const uint8_t* raw, float* out, int K) {
    int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = raw + b * 34;
        __m256 vd = _mm256_set1_ps(f16_to_f32_hw(rd_u16(bp)));
        const int8_t* qs = (const int8_t*)(bp + 2);
        for (int g = 0; g < 32; g += 8) {
            __m128i b8 = _mm_loadl_epi64((const __m128i*)(qs + g));
            _mm256_storeu_ps(out + b * 32 + g, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)), vd));
        }
    }
}

static inline void dequant_q5_0_row(const uint8_t* raw, float* out, int K) {
    int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = raw + b * 22;
        float d = f16_to_f32_hw(rd_u16(bp));
        uint32_t qh; memcpy(&qh, bp + 2, 4);
        const uint8_t* qs = bp + 6;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            int v0 = (int)((q & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
            int v1 = (int)((q >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            out[b * 32 + j]      = (float)v0 * d;
            out[b * 32 + j + 16] = (float)v1 * d;
        }
    }
}

struct alignas(32) BlockQ8K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};

static inline void quantize_row_q8_k(const float* x, BlockQ8K* y, int K) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const float* xp = x + (b << 8);
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) { float av = fabsf(xp[i]); if (av > amax) amax = av; }
        if (amax == 0.0f) { y[b].d = 0.0f; memset(y[b].qs, 0, 256); memset(y[b].bsums, 0, sizeof(y[b].bsums)); continue; }
        const float iscale = 127.0f / amax;
        y[b].d = amax / 127.0f;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) {
                int idx = (g << 4) + i;
                int v = std::max(-127, std::min(127, (int)lrintf(xp[idx] * iscale)));
                y[b].qs[idx] = (int8_t)v;
                sum += v;
            }
            y[b].bsums[g] = (int16_t)sum;
        }
    }
}

static inline void decode_k_scales_u8(const uint8_t* sc, uint8_t scales[8], uint8_t mins[8]) {
    for (int j = 0; j < 4; ++j) { scales[j] = sc[j] & 63; mins[j] = sc[j + 4] & 63; }
    for (int j = 4; j < 8; ++j) {
        scales[j] = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        mins[j]   = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

static inline float dot_q8_0_q8_k_avx2(const uint8_t* row, const BlockQ8K* y, int K) {
    const int n_sb = K >> 8;
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float dy = y[sb].d;
        for (int blk = 0; blk < 8; ++blk) {
            const uint8_t* bp = row + (sb * 8 + blk) * 34;
            float d = f16_to_f32_hw(rd_u16(bp)) * dy;
            __m256i w = _mm256_loadu_si256((const __m256i*)(bp + 2));
            __m256i x = _mm256_load_si256((const __m256i*)(y[sb].qs + blk * 32));
            __m256i aw = _mm256_sign_epi8(w, w);
            __m256i sx = _mm256_sign_epi8(x, w);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
            sumf += d * (float)hsum256_epi32(p32);
        }
    }
    return sumf;
}

static inline float dot_q4_k_q8_k_avx2(const uint8_t* row, const BlockQ8K* y, int K) {
    const int n_sb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = row + sb * 144;
        const float d_all = f16_to_f32_hw(rd_u16(bp)) * y[sb].d;
        const float dmin_all = f16_to_f32_hw(rd_u16(bp + 2)) * y[sb].d;
        uint8_t sc[8], mn[8]; decode_k_scales_u8(bp + 4, sc, mn);
        const uint8_t* qs = bp + 16; const int8_t* q8 = y[sb].qs; const int16_t* bs = y[sb].bsums;
        int32_t sum_pos = 0, sum_min = 0;
        for (int j = 0; j < 4; ++j) {
            __m256i q = _mm256_loadu_si256((const __m256i*)(qs + (j << 5)));
            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(q, m4), _mm256_load_si256((const __m256i*)(q8 + (j << 6)))), ones);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), _mm256_load_si256((const __m256i*)(q8 + (j << 6) + 32))), ones);
            sum_pos += (int32_t)sc[2*j] * hsum256_epi32(p0) + (int32_t)sc[2*j+1] * hsum256_epi32(p1);
            sum_min += (int32_t)mn[2*j] * ((int32_t)bs[4*j] + (int32_t)bs[4*j+1]) + (int32_t)mn[2*j+1] * ((int32_t)bs[4*j+2] + (int32_t)bs[4*j+3]);
        }
        sumf += d_all * (float)sum_pos - dmin_all * (float)sum_min;
    }
    return sumf;
}

static inline float dot_q5_k_q8_k_avx2(const uint8_t* row, const BlockQ8K* y, int K) {
    const int n_sb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16), ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = row + sb * 176;
        const float d_all = f16_to_f32_hw(rd_u16(bp)) * y[sb].d;
        const float dmin_all = f16_to_f32_hw(rd_u16(bp + 2)) * y[sb].d;
        uint8_t sc[8], mn[8]; decode_k_scales_u8(bp + 4, sc, mn);
        __m256i qh = _mm256_loadu_si256((const __m256i*)(bp + 16));
        const uint8_t* qs = bp + 48; const int8_t* q8 = y[sb].qs; const int16_t* bs = y[sb].bsums;
        int32_t sum_pos = 0, sum_min = 0;
        for (int j = 0; j < 4; ++j) {
            __m256i q = _mm256_loadu_si256((const __m256i*)(qs + (j << 5)));
            __m256i u0 = _mm256_set1_epi8((char)(1u << (2 * j))), u1 = _mm256_set1_epi8((char)(1u << (2 * j + 1)));
            __m256i qlo = _mm256_or_si256(_mm256_and_si256(q, m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, u0), u0), v16));
            __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, u1), u1), v16));
            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_load_si256((const __m256i*)(q8 + (j << 6)))), ones);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_load_si256((const __m256i*)(q8 + (j << 6) + 32))), ones);
            sum_pos += (int32_t)sc[2*j] * hsum256_epi32(p0) + (int32_t)sc[2*j+1] * hsum256_epi32(p1);
            sum_min += (int32_t)mn[2*j] * ((int32_t)bs[4*j] + (int32_t)bs[4*j+1]) + (int32_t)mn[2*j+1] * ((int32_t)bs[4*j+2] + (int32_t)bs[4*j+3]);
        }
        sumf += d_all * (float)sum_pos - dmin_all * (float)sum_min;
    }
    return sumf;
}

static inline float dot_q6_k_q8_k_avx2(const uint8_t* row, const BlockQ8K* y, int K) {
    const int n_sb = K >> 8;
    const __m128i m4 = _mm_set1_epi8(0x0F), m2 = _mm_set1_epi8(0x03), ones = _mm_set1_epi16(1);
    float sumf = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = row + sb * 210;
        const uint8_t* ql = bp; const uint8_t* qh = bp + 128; const int8_t* sc = (const int8_t*)(bp + 192);
        const float d_all = f16_to_f32_hw(rd_u16(bp + 208)) * y[sb].d;
        const int8_t* q8 = y[sb].qs; const int16_t* bs = y[sb].bsums;
        int32_t isum = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_n = ql + n*64; const uint8_t* qh_n = qh + n*32;
            const int8_t* sc_n = sc + n*8; const int8_t* y_n = q8 + n*128; const int16_t* bs_n = bs + n*8;
            for (int is = 0; is < 2; ++is) {
                int off = is * 16;
                __m128i l0 = _mm_loadu_si128((const __m128i*)(ql_n + off));
                __m128i l1 = _mm_loadu_si128((const __m128i*)(ql_n + off + 32));
                __m128i h  = _mm_loadu_si128((const __m128i*)(qh_n + off));
                __m128i q1 = _mm_or_si128(_mm_and_si128(l0, m4), _mm_slli_epi16(_mm_and_si128(h, m2), 4));
                __m128i q2 = _mm_or_si128(_mm_and_si128(l1, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m2), 4));
                __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m2), 4));
                __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m2), 4));
                int32_t d1 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q1, _mm_load_si128((const __m128i*)(y_n + off))),      ones)) - 32 * (int32_t)bs_n[is + 0];
                int32_t d2 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q2, _mm_load_si128((const __m128i*)(y_n + off + 32))), ones)) - 32 * (int32_t)bs_n[is + 2];
                int32_t d3 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q3, _mm_load_si128((const __m128i*)(y_n + off + 64))), ones)) - 32 * (int32_t)bs_n[is + 4];
                int32_t d4 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q4, _mm_load_si128((const __m128i*)(y_n + off + 96))), ones)) - 32 * (int32_t)bs_n[is + 6];
                isum += (int32_t)sc_n[is+0]*d1 + (int32_t)sc_n[is+2]*d2 + (int32_t)sc_n[is+4]*d3 + (int32_t)sc_n[is+6]*d4;
            }
        }
        sumf += d_all * (float)isum;
    }
    return sumf;
}

// Fused multi-token AVX2 K-Quant kernels: decode each 256-weight superblock ONCE for up to 4 tokens!
static inline void dot_q4_k_q8_k_avx2_multi(const uint8_t* row, const BlockQ8K* const* ys, int M_tok, int K, float* out) {
    if (M_tok == 1) { out[0] = dot_q4_k_q8_k_avx2(row, ys[0], K); return; }
    const int n_sb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = row + sb * 144;
        const float d_w = f16_to_f32_hw(rd_u16(bp));
        const float dm_w = f16_to_f32_hw(rd_u16(bp + 2));
        uint8_t sc[8], mn[8]; decode_k_scales_u8(bp + 4, sc, mn);
        const uint8_t* qs = bp + 16;
        int32_t sp[4] = {0,0,0,0}, sm[4] = {0,0,0,0};
        for (int j = 0; j < 4; ++j) {
            __m256i q = _mm256_loadu_si256((const __m256i*)(qs + (j << 5)));
            __m256i qlo = _mm256_and_si256(q, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            int32_t sc0 = sc[2*j], sc1 = sc[2*j+1], mn0 = mn[2*j], mn1 = mn[2*j+1];
            for (int m = 0; m < M_tok; ++m) {
                const int8_t* q8 = ys[m][sb].qs;
                const int16_t* bs = ys[m][sb].bsums;
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_load_si256((const __m256i*)(q8 + (j << 6)))), ones);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_load_si256((const __m256i*)(q8 + (j << 6) + 32))), ones);
                sp[m] += sc0 * hsum256_epi32(p0) + sc1 * hsum256_epi32(p1);
                sm[m] += mn0 * ((int32_t)bs[4*j] + (int32_t)bs[4*j+1]) + mn1 * ((int32_t)bs[4*j+2] + (int32_t)bs[4*j+3]);
            }
        }
        for (int m = 0; m < M_tok; ++m) {
            float dy = ys[m][sb].d;
            sumf[m] += (d_w * dy) * (float)sp[m] - (dm_w * dy) * (float)sm[m];
        }
    }
    for (int m = 0; m < M_tok; ++m) out[m] = sumf[m];
}

static inline void dot_q5_k_q8_k_avx2_multi(const uint8_t* row, const BlockQ8K* const* ys, int M_tok, int K, float* out) {
    if (M_tok == 1) { out[0] = dot_q5_k_q8_k_avx2(row, ys[0], K); return; }
    const int n_sb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16), ones = _mm256_set1_epi16(1);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = row + sb * 176;
        const float d_w = f16_to_f32_hw(rd_u16(bp));
        const float dm_w = f16_to_f32_hw(rd_u16(bp + 2));
        uint8_t sc[8], mn[8]; decode_k_scales_u8(bp + 4, sc, mn);
        __m256i qh = _mm256_loadu_si256((const __m256i*)(bp + 16));
        const uint8_t* qs = bp + 48;
        int32_t sp[4] = {0,0,0,0}, sm[4] = {0,0,0,0};
        for (int j = 0; j < 4; ++j) {
            __m256i q = _mm256_loadu_si256((const __m256i*)(qs + (j << 5)));
            __m256i u0 = _mm256_set1_epi8((char)(1u << (2 * j))), u1 = _mm256_set1_epi8((char)(1u << (2 * j + 1)));
            __m256i qlo = _mm256_or_si256(_mm256_and_si256(q, m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, u0), u0), v16));
            __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, u1), u1), v16));
            int32_t sc0 = sc[2*j], sc1 = sc[2*j+1], mn0 = mn[2*j], mn1 = mn[2*j+1];
            for (int m = 0; m < M_tok; ++m) {
                const int8_t* q8 = ys[m][sb].qs;
                const int16_t* bs = ys[m][sb].bsums;
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_load_si256((const __m256i*)(q8 + (j << 6)))), ones);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_load_si256((const __m256i*)(q8 + (j << 6) + 32))), ones);
                sp[m] += sc0 * hsum256_epi32(p0) + sc1 * hsum256_epi32(p1);
                sm[m] += mn0 * ((int32_t)bs[4*j] + (int32_t)bs[4*j+1]) + mn1 * ((int32_t)bs[4*j+2] + (int32_t)bs[4*j+3]);
            }
        }
        for (int m = 0; m < M_tok; ++m) {
            float dy = ys[m][sb].d;
            sumf[m] += (d_w * dy) * (float)sp[m] - (dm_w * dy) * (float)sm[m];
        }
    }
    for (int m = 0; m < M_tok; ++m) out[m] = sumf[m];
}

static inline void dot_q6_k_q8_k_avx2_multi(const uint8_t* row, const BlockQ8K* const* ys, int M_tok, int K, float* out) {
    if (M_tok == 1) { out[0] = dot_q6_k_q8_k_avx2(row, ys[0], K); return; }
    const int n_sb = K >> 8;
    const __m128i m4 = _mm_set1_epi8(0x0F), m2 = _mm_set1_epi8(0x03), ones = _mm_set1_epi16(1);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = row + sb * 210;
        const uint8_t* ql = bp; const uint8_t* qh = bp + 128; const int8_t* sc = (const int8_t*)(bp + 192);
        const float d_w = f16_to_f32_hw(rd_u16(bp + 208));
        int32_t isum[4] = {0,0,0,0};
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_n = ql + n*64; const uint8_t* qh_n = qh + n*32; const int8_t* sc_n = sc + n*8;
            for (int is = 0; is < 2; ++is) {
                int off = is * 16;
                __m128i l0 = _mm_loadu_si128((const __m128i*)(ql_n + off));
                __m128i l1 = _mm_loadu_si128((const __m128i*)(ql_n + off + 32));
                __m128i h  = _mm_loadu_si128((const __m128i*)(qh_n + off));
                __m128i q1 = _mm_or_si128(_mm_and_si128(l0, m4), _mm_slli_epi16(_mm_and_si128(h, m2), 4));
                __m128i q2 = _mm_or_si128(_mm_and_si128(l1, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m2), 4));
                __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m2), 4));
                __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m2), 4));
                int32_t s0 = sc_n[is+0], s2 = sc_n[is+2], s4 = sc_n[is+4], s6 = sc_n[is+6];
                for (int m = 0; m < M_tok; ++m) {
                    const int8_t* y_n = ys[m][sb].qs + n*128; const int16_t* bs_n = ys[m][sb].bsums + n*8;
                    int32_t d1 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q1, _mm_load_si128((const __m128i*)(y_n + off))),      ones)) - 32 * (int32_t)bs_n[is + 0];
                    int32_t d2 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q2, _mm_load_si128((const __m128i*)(y_n + off + 32))), ones)) - 32 * (int32_t)bs_n[is + 2];
                    int32_t d3 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q3, _mm_load_si128((const __m128i*)(y_n + off + 64))), ones)) - 32 * (int32_t)bs_n[is + 4];
                    int32_t d4 = hsum128_epi32(_mm_madd_epi16(_mm_maddubs_epi16(q4, _mm_load_si128((const __m128i*)(y_n + off + 96))), ones)) - 32 * (int32_t)bs_n[is + 6];
                    isum[m] += s0*d1 + s2*d2 + s4*d3 + s6*d4;
                }
            }
        }
        for (int m = 0; m < M_tok; ++m) sumf[m] += (d_w * ys[m][sb].d) * (float)isum[m];
    }
    for (int m = 0; m < M_tok; ++m) out[m] = sumf[m];
}

// ============================================================================
// Binary Format Structures & Engine State
// ============================================================================
#pragma pack(push, 1)
struct CoreHeader {
    char     magic[8];
    uint32_t version;
    int32_t  L, D, hc, hc_lr, H_q, H_kv, dh, E, topK, inter, shexp_inter, V;
    int32_t  rope_dim, rope_theta, ple_eos, n_tensors;
    uint64_t ple_mults[3];
    uint64_t ple_offs[16];
    uint64_t ple_vocs[16];
    uint64_t ple_file_offset;
    uint64_t pool_a_stride, pool_b_stride, exp_total_bytes, lora_alpha;
    uint8_t  is_recr[40];
    uint8_t  layer_pool[40];
    uint64_t layer_exp_base[40];
};
struct MtpHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_tensors;
    uint64_t exps_off, g_sz, u_sz, d_sz, exp_stride;
};
struct DirEntry {
    char     name[64];
    uint64_t offset, nbytes;
    uint32_t ggml_type, ndims, d0, d1;
};
#pragma pack(pop)

struct Hydra7Stats {
    uint64_t tier1_vram_hits, tier2_ram_hits, tier3_nvme_misses, prefetch_hits, promotions;
    uint64_t vram_bytes, ram_bytes;
    double   gpu_ms, cpu_ms, nvme_wait_ms, ple_ms;
};

struct Q8SoA { cl_mem buf = nullptr; cl_ulong d_off = 0; };

static constexpr uint64_t POOL_A_GATE_SZ = 589824, POOL_A_UP_SZ = 589824, POOL_A_DOWN_SZ = 720896;
static constexpr uint64_t POOL_B_GATE_SZ = 720896, POOL_B_UP_SZ = 720896, POOL_B_DOWN_SZ = 860160;
static constexpr int NUM_IO_WORKERS = 4;
static constexpr int MAX_B = 4;

struct LayerGPU {
    bool is_recr = false;
    int  pool_type = 0;

    Q8SoA  ple_key, ple_value;
    cl_mem ple_norm_key = nullptr, ple_norm_query = nullptr, ple_norm_conv = nullptr, ple_conv1d = nullptr;

    cl_mem hc_attn_norm = nullptr;
    Q8SoA  hc_attn_down_inject, hc_attn_up;

    Q8SoA  attn_qkv_gate, ssm_beta_alpha, ssm_out;
    cl_mem ssm_dt = nullptr, ssm_a = nullptr, ssm_conv1d = nullptr, ssm_norm = nullptr;
    cl_mem d_conv_state = nullptr, d_conv_snaps = nullptr;
    cl_mem d_ssm_state = nullptr, d_ssm_bak = nullptr;
    cl_mem d_conv_out_bak = nullptr, d_ba_bak = nullptr; // Saved per-batch for exact DeltaNet rollback!

    Q8SoA  attn_q, attn_k, attn_v, attn_output;
    cl_mem attn_q_norm = nullptr, attn_k_norm = nullptr;
    cl_mem d_k_cache = nullptr, d_v_cache = nullptr;

    cl_mem hc_ffn_norm = nullptr;
    Q8SoA  hc_ffn_down_inject, hc_ffn_up;
    Q8SoA  shexp_gate, shexp_up, shexp_down;
    cl_mem shexp_gate_inp = nullptr;

    std::vector<float> router_host;
};

struct MtpBlock {
    bool loaded = false;
    MtpHeader hdr{};
    cl_mem enorm = nullptr, hnorm = nullptr;
    Q8SoA  eh_proj;
    cl_mem hc_attn_norm = nullptr; Q8SoA hc_attn_down_inject, hc_attn_up;
    Q8SoA  attn_q, attn_k, attn_v, attn_output;
    cl_mem attn_q_norm = nullptr, attn_k_norm = nullptr;
    cl_mem d_k_cache = nullptr, d_v_cache = nullptr;
    cl_mem hc_ffn_norm = nullptr; Q8SoA hc_ffn_down_inject, hc_ffn_up;
    Q8SoA  shexp_gate, shexp_up, shexp_down; cl_mem shexp_gate_inp = nullptr;
    cl_mem hc_head_norm = nullptr; Q8SoA hc_head_down, hc_head_up;
    std::vector<float>   router_host;
    std::vector<uint8_t> exps_ram; // All 256 Q8_0 experts resident in RAM (~816 MiB, 0 NVMe misses!)
    cl_mem d_eh_in = nullptr, d_mtp_hc = nullptr, d_last_trunk_hc = nullptr;
    cl_mem d_argmax_val = nullptr, d_argmax_idx = nullptr, d_argmax_out = nullptr;
    int kv_len = 0; // next MTP KV position to fill
};

struct Hydra7Engine {
    CoreHeader hdr{};
    int max_ctx = 2048, threads = 8, prefetch_d1 = 4, prefetch_d2 = 0;
    int last_batch_B = 1;

    CLApi cl;
    cl_device_id device = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q_comp = nullptr, q_dma = nullptr;
    cl_program prog = nullptr;

    cl_kernel k_gemv_q8 = nullptr, k_gemv_q8_small = nullptr, k_gemm_q8_b = nullptr, k_gemm_q8_b_lds = nullptr;
    cl_kernel k_gemv_f32_b = nullptr, k_lora_add_b = nullptr, k_argm1 = nullptr, k_argm2 = nullptr;
    cl_kernel k_moe_gu = nullptr, k_moe_down = nullptr;
    cl_kernel k_hc_init_b = nullptr, k_hc_norm_b = nullptr, k_hc_pack_lo = nullptr, k_hc_gm_b = nullptr, k_hc_comb_b = nullptr;
    cl_kernel k_mtp_prep = nullptr;
    cl_kernel k_ple_gv_b = nullptr, k_ple_conv_b = nullptr;
    cl_kernel k_gdn_conv_b = nullptr, k_gdn_l2_b = nullptr, k_gdn_step_b = nullptr, k_gdn_replay = nullptr;
    cl_kernel k_gqa_qk_b = nullptr, k_gqa_attn_b = nullptr;
    cl_kernel k_swiglu = nullptr, k_shexp_add_b = nullptr, k_vadd = nullptr, k_vzero = nullptr;

    std::vector<uint8_t> tok_embd_q8;
    Q8SoA  d_output, d_out_hc_down, d_out_hc_up;
    cl_mem d_out_hc_norm = nullptr, d_lora_a = nullptr, d_lora_b = nullptr;
    float  lora_scale = 1.0f;
    int    lora_rank  = 8;

    LayerGPU layers[40];
    MtpBlock mtp;
    cl_mem d_ple_conv_hist = nullptr, d_ple_conv_snaps = nullptr;

    // Batched (MAX_B=4) GPU Scratch Buffers
    cl_mem d_emb = nullptr, d_res_hc = nullptr, d_xn = nullptr, d_lo_inj = nullptr, d_lo_pack = nullptr, d_hc_gate = nullptr;
    cl_mem d_cur = nullptr, d_qkvz = nullptr, d_ba = nullptr, d_conv_out = nullptr, d_attn_mid = nullptr, d_block_out = nullptr;
    cl_mem d_q_full = nullptr, d_k_raw = nullptr, d_v_raw = nullptr, d_q_out = nullptr;
    cl_mem d_ple_emb = nullptr, d_ple_key = nullptr, d_ple_val = nullptr, d_ple_kn = nullptr, d_ple_qn = nullptr, d_ple_gated = nullptr;
    cl_mem d_moe_out = nullptr, d_cpu_moe = nullptr, d_h_mid_batch = nullptr, d_t1_slots = nullptr, d_t1_toks = nullptr, d_t1_weights = nullptr;
    int   h_t1_slots[MAX_B * 8], h_t1_toks[MAX_B * 8];
    float h_t1_weights[MAX_B * 8];
    std::atomic<int> cur_exec_layer{0};
    cl_mem d_shexp_g = nullptr, d_shexp_u = nullptr, d_shexp_out = nullptr;
    cl_mem d_logits = nullptr, d_lora_mid = nullptr;

    // Persistent 4-Thread PLE Worker Pool (handles B <= 4 tokens = up to 64 rows!)
    HANDLE h_ple_io[4];
    uint8_t* ple_io_bufs[4];
    std::thread ple_workers[4];
    std::mutex ple_mtx;
    std::condition_variable ple_cv_start, ple_cv_done;
    bool ple_stop = false;
    uint64_t ple_epoch = 0;
    int ple_done_cnt = 4;
    int ple_batch_B = 1;
    int64_t ple_target_rows[MAX_B * 16];
    alignas(32) float h_ple_emb_async[MAX_B * 2048];
    std::vector<int32_t> tok_history;

    // Dual-Pool Exclusive 3-Tier Expert Cache
    int vram_cap[2] = {260, 85}, ram_cap[2] = {2600, 860};
    uint64_t pool_stride[2] = {0, 0};
    cl_mem   d_vram_pool[2] = {nullptr, nullptr};
    uint8_t* h_ram_pool[2]  = {nullptr, nullptr};

    static constexpr int N_EXPS_TOTAL = 40 * 256;
    uint8_t  exp_tier[N_EXPS_TOTAL];
    int32_t  exp_slot[N_EXPS_TOTAL];
    uint32_t exp_freq[N_EXPS_TOTAL];
    uint64_t exp_ts[N_EXPS_TOTAL];
    std::vector<int32_t> vram_owner[2], ram_owner[2];
    uint64_t global_tick = 1;

    struct PendingDMA { bool active = false; cl_event ev = nullptr; int gid = -1, pool = 0, vslot = -1, rslot = -1; } pending_dma;

    HANDLE h_exp_io[NUM_IO_WORKERS];
    std::thread io_threads[NUM_IO_WORKERS];
    std::mutex cache_mtx;
    std::condition_variable io_cv, done_cv;
    bool io_stop = false;
    std::deque<int> q_urgent, q_prefetch;
    uint8_t exp_inflight[N_EXPS_TOTAL];

    Hydra7Stats stats{};
    uint64_t total_vram_bytes = 0, total_ram_bytes = 0;

    static inline double now_ms() {
        static LARGE_INTEGER freq = []() { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
        LARGE_INTEGER c; QueryPerformanceCounter(&c);
        return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
    }

    cl_mem alloc_gpu(size_t bytes, const void* init_data = nullptr) {
        cl_int err = 0;
        cl_mem m = cl.CreateBuffer(ctx, CL_MEM_READ_WRITE | (init_data ? CL_MEM_COPY_HOST_PTR : 0), bytes, const_cast<void*>(init_data), &err);
        if (err != CL_SUCCESS || !m) { fprintf(stderr, "[Hydra7.3] clCreateBuffer failed (%zu B, err=%d)\n", bytes, err); return nullptr; }
        total_vram_bytes += bytes;
        return m;
    }

    Q8SoA upload_q8_soa(const uint8_t* raw, uint32_t K, uint32_t M) {
        size_t n_blocks = (size_t)M * (size_t)(K / 32);
        size_t qs_bytes = (size_t)M * (size_t)K;
        size_t d_off    = ((qs_bytes + 127) / 128) * 128;
        size_t tot_sz   = ((d_off + n_blocks * 2 + 127) / 128) * 128;
        std::vector<uint8_t> soa(tot_sz, 0);
        uint8_t*  qdst = soa.data();
        uint16_t* ddst = (uint16_t*)(soa.data() + d_off);
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* bp = raw + b * 34;
            memcpy(&ddst[b], bp, 2);
            memcpy(qdst + b * 32, bp + 2, 32);
        }
        return { alloc_gpu(tot_sz, soa.data()), (cl_ulong)d_off };
    }

    uint64_t exp_file_offset(int gid) const {
        int l = gid >> 8, e = gid & 255;
        return hdr.layer_exp_base[l] + (uint64_t)e * pool_stride[hdr.layer_pool[l]];
    }

    int alloc_ram_slot_locked(int p, int avoid_layer) {
        int cap = ram_cap[p], best = -1;
        uint64_t best_score = UINT64_MAX;
        for (int s = 0; s < cap; ++s) {
            int owner = ram_owner[p][s];
            if (owner < 0) return s;
            if (pending_dma.active && pending_dma.pool == p && pending_dma.rslot == s) continue;
            if (exp_inflight[owner]) continue;
            if (avoid_layer >= 0) {
                int ol = owner >> 8;
                if (ol == avoid_layer || ol == cur_exec_layer.load(std::memory_order_relaxed) ||
                    ol == cur_exec_layer.load(std::memory_order_relaxed) + 1) continue;
            }
            uint64_t score = ((uint64_t)exp_freq[owner] << 32) | (exp_ts[owner] & 0xFFFFFFFFull);
            if (score < best_score) { best_score = score; best = s; }
        }
        if (best < 0) best = 0;
        int old_gid = ram_owner[p][best];
        if (old_gid >= 0) { exp_tier[old_gid] = 0; exp_slot[old_gid] = -1; ram_owner[p][best] = -1; }
        return best;
    }

    void poll_dma_locked() {
        if (!pending_dma.active) return;
        cl_int status = -1;
        cl.GetEventInfo(pending_dma.ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr);
        if (status == CL_COMPLETE) {
            cl.ReleaseEvent(pending_dma.ev);
            int gid = pending_dma.gid, p = pending_dma.pool, vs = pending_dma.vslot, rs = pending_dma.rslot;
            int old_v = vram_owner[p][vs];
            if (old_v >= 0 && old_v != gid) { exp_tier[old_v] = 0; exp_slot[old_v] = -1; }
            if (rs >= 0 && ram_owner[p][rs] == gid) ram_owner[p][rs] = -1;
            vram_owner[p][vs] = gid; exp_tier[gid] = 1; exp_slot[gid] = vs;
            stats.promotions++;
            pending_dma.active = false; pending_dma.ev = nullptr;
        }
    }

    void maybe_promote_async_locked(int gid) {
        poll_dma_locked();
        if (pending_dma.active || exp_tier[gid] != 2) return;
        int p = hdr.layer_pool[gid >> 8];
        if (vram_cap[p] <= 0) return;
        int best = -1; uint32_t min_f = UINT32_MAX; uint64_t min_t = UINT64_MAX;
        for (int s = 0; s < vram_cap[p]; ++s) {
            int o = vram_owner[p][s];
            if (o < 0) { best = s; min_f = 0; break; }
            if (exp_freq[o] < min_f || (exp_freq[o] == min_f && exp_ts[o] < min_t)) { min_f = exp_freq[o]; min_t = exp_ts[o]; best = s; }
        }
        if (best < 0 || (vram_owner[p][best] >= 0 && exp_freq[gid] <= min_f + 2)) return;
        int rs = exp_slot[gid];
        cl_event ev = nullptr;
        if (cl.EnqueueWriteBuffer(q_dma, d_vram_pool[p], 0, (size_t)((uint64_t)best * pool_stride[p]),
                (size_t)pool_stride[p], h_ram_pool[p] + (uint64_t)rs * pool_stride[p], 0, nullptr, &ev) == CL_SUCCESS && ev) {
            cl.Flush(q_dma);
            pending_dma = {true, ev, gid, p, best, rs};
        }
    }

    void ple_worker_loop(int wid) {
        HANDLE hp = h_ple_io[wid]; uint8_t* buf = ple_io_bufs[wid]; uint64_t my_epoch = 0;
        while (true) {
            int cur_B = 1;
            {
                std::unique_lock<std::mutex> lk(ple_mtx);
                ple_cv_start.wait(lk, [&] { return ple_stop || ple_epoch != my_epoch; });
                if (ple_stop) break;
                my_epoch = ple_epoch;
                cur_B = ple_batch_B;
            }
            for (int u = 0; u < cur_B; ++u) {
                for (int h = wid * 4; h < wid * 4 + 4; ++h) {
                    uint64_t byte_pos = hdr.ple_file_offset + (uint64_t)ple_target_rows[u * 16 + h] * 88ull;
                    uint64_t sec_pos  = byte_pos & ~4095ull;
                    uint64_t inner    = byte_pos - sec_pos;
                    DWORD rd_sz = (inner + 88 <= 4096) ? 4096 : 8192;
                    LARGE_INTEGER li; li.QuadPart = (LONGLONG)sec_pos;
                    SetFilePointerEx(hp, li, nullptr, FILE_BEGIN);
                    DWORD got = 0;
                    ReadFile(hp, buf, rd_sz, &got, nullptr);
                    dequant_q5_0_row(buf + inner, h_ple_emb_async + u * 2048 + h * 128, 128);
                }
            }
            { std::lock_guard<std::mutex> lk(ple_mtx); if (++ple_done_cnt == 4) ple_cv_done.notify_one(); }
        }
    }

    void kick_ple_prefetch_batch(const int32_t* tids, int B, int start_pos) {
        for (int u = 0; u < B; ++u) {
            int pos = start_pos + u;
            int64_t ctx_tok[3] = {tids[u], hdr.ple_eos, hdr.ple_eos};
            bool cut = false;
            for (int s = 1; s <= 2; ++s) {
                int32_t pt = (cut || pos - s < 0 || pos - s >= (int)tok_history.size()) ? -1 : tok_history[pos - s];
                cut = cut || pt < 0 || pt == hdr.ple_eos;
                ctx_tok[s] = cut ? hdr.ple_eos : pt;
            }
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixed = (uint64_t)ctx_tok[0] * hdr.ple_mults[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx_tok[j] * hdr.ple_mults[j];
                int base_h = (n - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    int hi = base_h + g;
                    ple_target_rows[u * 16 + hi] = (int64_t)(mixed % hdr.ple_vocs[hi] + hdr.ple_offs[hi]);
                }
            }
        }
        { std::lock_guard<std::mutex> lk(ple_mtx); ple_batch_B = B; ple_done_cnt = 0; ple_epoch++; }
        ple_cv_start.notify_all();
    }

    void wait_ple_prefetch() {
        std::unique_lock<std::mutex> lk(ple_mtx);
        ple_cv_done.wait(lk, [&] { return ple_done_cnt == 4; });
    }

    void io_worker_loop(int wid) {
        HANDLE h = h_exp_io[wid];
        uint8_t* tmp_buf = (uint8_t*)_aligned_malloc((size_t)std::max(pool_stride[0], pool_stride[1]), 4096);
        while (true) {
            int gid = -1;
            {
                std::unique_lock<std::mutex> lk(cache_mtx);
                io_cv.wait(lk, [&] { return io_stop || !q_urgent.empty() || !q_prefetch.empty(); });
                if (io_stop) break;
                if (!q_urgent.empty())        { gid = q_urgent.front();   q_urgent.pop_front(); }
                else if (!q_prefetch.empty()) { gid = q_prefetch.front(); q_prefetch.pop_front(); }
                if (gid < 0) continue;
                if (exp_tier[gid] != 0) { exp_inflight[gid] = 0; done_cv.notify_all(); continue; }
            }
            int p = hdr.layer_pool[gid >> 8];
            DWORD sz = (DWORD)pool_stride[p];
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)exp_file_offset(gid);
            SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
            DWORD got = 0; ReadFile(h, tmp_buf, sz, &got, nullptr);
            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                if (exp_tier[gid] == 0 && got == sz) {
                    int rs = alloc_ram_slot_locked(p, gid >> 8);
                    memcpy(h_ram_pool[p] + (uint64_t)rs * pool_stride[p], tmp_buf, sz);
                    ram_owner[p][rs] = gid; exp_tier[gid] = 2; exp_slot[gid] = rs; exp_ts[gid] = ++global_tick;
                }
                exp_inflight[gid] = 0;
            }
            done_cv.notify_all();
        }
        _aligned_free(tmp_buf);
    }

    void enqueue_nvme_locked(int gid, bool urgent) {
        if (exp_tier[gid] != 0 || exp_inflight[gid]) return;
        exp_inflight[gid] = 1;
        if (urgent) q_urgent.push_back(gid); else q_prefetch.push_back(gid);
    }

    // Unified Q8_0 SoA GEMM (B=1..4): identical FMA order for B=1 and B=2..4 -> 0.000000 BIT-EXACT!
    void run_gemm_q8(const Q8SoA& W, cl_mem X, cl_mem Y, int M, int K, int B, float scale = 1.0f, int add = 0) {
        if (M > 512 && B * K <= 8192) {
            cl.SetKernelArg(k_gemm_q8_b_lds, 0, sizeof(cl_mem), &W.buf);
            cl.SetKernelArg(k_gemm_q8_b_lds, 1, sizeof(cl_ulong), &W.d_off);
            cl.SetKernelArg(k_gemm_q8_b_lds, 2, sizeof(cl_mem), &X);
            cl.SetKernelArg(k_gemm_q8_b_lds, 3, sizeof(cl_mem), &Y);
            cl.SetKernelArg(k_gemm_q8_b_lds, 4, sizeof(int), &M);
            cl.SetKernelArg(k_gemm_q8_b_lds, 5, sizeof(int), &K);
            cl.SetKernelArg(k_gemm_q8_b_lds, 6, sizeof(int), &B);
            cl.SetKernelArg(k_gemm_q8_b_lds, 7, sizeof(float), &scale);
            cl.SetKernelArg(k_gemm_q8_b_lds, 8, sizeof(int), &add);
            cl.SetKernelArg(k_gemm_q8_b_lds, 9, (size_t)(B * K) * sizeof(float), nullptr);
            size_t lsz = 256, gsz = ((size_t)(M + 15) / 16) * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_gemm_q8_b_lds, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            return;
        }
        cl.SetKernelArg(k_gemm_q8_b, 0, sizeof(cl_mem), &W.buf);
        cl.SetKernelArg(k_gemm_q8_b, 1, sizeof(cl_ulong), &W.d_off);
        cl.SetKernelArg(k_gemm_q8_b, 2, sizeof(cl_mem), &X);
        cl.SetKernelArg(k_gemm_q8_b, 3, sizeof(cl_mem), &Y);
        cl.SetKernelArg(k_gemm_q8_b, 4, sizeof(int), &M);
        cl.SetKernelArg(k_gemm_q8_b, 5, sizeof(int), &K);
        cl.SetKernelArg(k_gemm_q8_b, 6, sizeof(int), &B);
        cl.SetKernelArg(k_gemm_q8_b, 7, sizeof(float), &scale);
        cl.SetKernelArg(k_gemm_q8_b, 8, sizeof(int), &add);
        size_t lsz = 256, gsz = ((size_t)(M + 7) / 8) * 256;
        cl.EnqueueNDRangeKernel(q_comp, k_gemm_q8_b, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }

    void run_hc_mix_on(cl_mem res_buf, cl_mem w_norm, const Q8SoA& w_down_inj, const Q8SoA& w_up, int down_M, cl_mem out_mixed, int B) {
        int D = 2048; float eps = 1e-6f;
        size_t lsz = 256;
        size_t g_norm = (size_t)(B * 4) * 256;
        cl.SetKernelArg(k_hc_norm_b, 0, sizeof(cl_mem), &res_buf);
        cl.SetKernelArg(k_hc_norm_b, 1, sizeof(cl_mem), &w_norm);
        cl.SetKernelArg(k_hc_norm_b, 2, sizeof(cl_mem), &d_xn);
        cl.SetKernelArg(k_hc_norm_b, 3, sizeof(int), &D);
        cl.SetKernelArg(k_hc_norm_b, 4, sizeof(float), &eps);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_norm_b, 1, nullptr, &g_norm, &lsz, 0, nullptr, nullptr);

        run_gemm_q8(w_down_inj, d_xn, d_lo_inj, down_M, 8192, B, 0.25f, 0);

        // Pack & SiLU lo[0..255] per token into d_lo_pack[B, 256] (leaving inject[256..259] untouched in d_lo_inj!)
        size_t g_lo = (size_t)B * 256;
        cl.SetKernelArg(k_hc_pack_lo, 0, sizeof(cl_mem), &d_lo_inj);
        cl.SetKernelArg(k_hc_pack_lo, 1, sizeof(cl_mem), &d_lo_pack);
        cl.SetKernelArg(k_hc_pack_lo, 2, sizeof(int), &down_M);
        cl.SetKernelArg(k_hc_pack_lo, 3, sizeof(int), &B);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_pack_lo, 1, nullptr, &g_lo, &lsz, 0, nullptr, nullptr);

        run_gemm_q8(w_up, d_lo_pack, d_hc_gate, 8192, 256, B, 1.0f, 0);

        size_t g_gm = (size_t)B * 2048;
        cl.SetKernelArg(k_hc_gm_b, 0, sizeof(cl_mem), &d_xn);
        cl.SetKernelArg(k_hc_gm_b, 1, sizeof(cl_mem), &d_hc_gate);
        cl.SetKernelArg(k_hc_gm_b, 2, sizeof(cl_mem), &out_mixed);
        cl.SetKernelArg(k_hc_gm_b, 3, sizeof(int), &D);
        cl.SetKernelArg(k_hc_gm_b, 4, sizeof(int), &B);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_gm_b, 1, nullptr, &g_gm, &lsz, 0, nullptr, nullptr);
    }

    void run_lm_head_and_lora(cl_mem cur_buf, cl_mem logits_buf, int B) {
        int D = 2048; size_t l256 = 256;
        run_gemm_q8(d_output, cur_buf, logits_buf, hdr.V, 2048, B, 1.0f, 0);
        if (d_lora_a && d_lora_b) {
            int r = lora_rank;
            cl.SetKernelArg(k_gemv_f32_b, 0, sizeof(cl_mem), &d_lora_a);
            cl.SetKernelArg(k_gemv_f32_b, 1, sizeof(cl_mem), &cur_buf);
            cl.SetKernelArg(k_gemv_f32_b, 2, sizeof(cl_mem), &d_lora_mid);
            cl.SetKernelArg(k_gemv_f32_b, 3, sizeof(int), &r);
            cl.SetKernelArg(k_gemv_f32_b, 4, sizeof(int), &D);
            cl.SetKernelArg(k_gemv_f32_b, 5, sizeof(int), &B);
            size_t g_lr = ((size_t)(B * r + 7) / 8) * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_gemv_f32_b, 1, nullptr, &g_lr, &l256, 0, nullptr, nullptr);

            cl.SetKernelArg(k_lora_add_b, 0, sizeof(cl_mem), &d_lora_b);
            cl.SetKernelArg(k_lora_add_b, 1, sizeof(cl_mem), &d_lora_mid);
            cl.SetKernelArg(k_lora_add_b, 2, sizeof(cl_mem), &logits_buf);
            cl.SetKernelArg(k_lora_add_b, 3, sizeof(int), &hdr.V);
            cl.SetKernelArg(k_lora_add_b, 4, sizeof(int), &r);
            cl.SetKernelArg(k_lora_add_b, 5, sizeof(int), &B);
            cl.SetKernelArg(k_lora_add_b, 6, sizeof(float), &lora_scale);
            size_t g_v = ((size_t)(hdr.V + 255) / 256) * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_lora_add_b, 1, nullptr, &g_v, &l256, 0, nullptr, nullptr);
        }
    }

    // ========================================================================
    // Unified Batched Forward Pass (B = 1..4) with Cross-Token Expert Coalescing
    // ========================================================================
    void forward_batch(const int32_t* tids, int B, int start_pos, int compute_logits, float* out_logits, int save_rollback) {
        if (B < 1) return;
        if (B > MAX_B) B = MAX_B;
        last_batch_B = B;

        if ((int)tok_history.size() < start_pos + B) tok_history.resize(start_pos + B, hdr.ple_eos);
        for (int u = 0; u < B; ++u) tok_history[start_pos + u] = tids[u];

        kick_ple_prefetch_batch(tids, B, start_pos);

        alignas(32) float h_emb[MAX_B * 2048];
        const size_t emb_row_bytes = (size_t)(hdr.D / 32) * 34;
        for (int u = 0; u < B; ++u) {
            dequant_q8_0_row(tok_embd_q8.data() + (size_t)tids[u] * emb_row_bytes, h_emb + u * 2048, hdr.D);
        }
        cl.EnqueueWriteBuffer(q_comp, d_emb, 0, 0, (size_t)B * 2048 * sizeof(float), h_emb, 0, nullptr, nullptr);

        int D = 2048; size_t l256 = 256;
        size_t g_bd = (size_t)B * 2048, g_bhc = (size_t)B * 8192;
        cl.SetKernelArg(k_hc_init_b, 0, sizeof(cl_mem), &d_emb);
        cl.SetKernelArg(k_hc_init_b, 1, sizeof(cl_mem), &d_res_hc);
        cl.SetKernelArg(k_hc_init_b, 2, sizeof(int), &D);
        cl.SetKernelArg(k_hc_init_b, 3, sizeof(int), &B);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_init_b, 1, nullptr, &g_bd, &l256, 0, nullptr, nullptr);

        alignas(32) float h_ffn_in[MAX_B * 2048];
        alignas(32) float h_cpu_moe[MAX_B * 2048];
        alignas(32) float r_logits[256], r_probs[256], next_logits[256];
        BlockQ8K ffn_q8k[MAX_B][8];
        alignas(32) float h_mid_cpu[MAX_B * 8][512];
        BlockQ8K mid_q8k[MAX_B * 8][2];

        for (int l = 0; l < hdr.L; ++l) {
            cur_exec_layer.store(l, std::memory_order_relaxed);
            LayerGPU& ly = layers[l];

            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                while (!q_prefetch.empty() && (q_prefetch.front() >> 8) <= l) {
                    int stale = q_prefetch.front(); q_prefetch.pop_front(); exp_inflight[stale] = 0;
                }
            }

            if (l == 1) {
                double tp0 = now_ms();
                wait_ple_prefetch();
                stats.ple_ms += (now_ms() - tp0);
                cl.EnqueueWriteBuffer(q_comp, d_ple_emb, 0, 0, (size_t)B * 2048 * sizeof(float), h_ple_emb_async, 0, nullptr, nullptr);
                run_gemm_q8(ly.ple_key,   d_ple_emb, d_ple_key, 8192, 2048, B, 1.0f, 0);
                run_gemm_q8(ly.ple_value, d_ple_emb, d_ple_val, 2048, 2048, B, 1.0f, 0);

                float eps = 1e-6f; size_t g_4b = (size_t)(B * 4) * 256;
                cl.SetKernelArg(k_hc_norm_b, 0, sizeof(cl_mem), &d_ple_key);
                cl.SetKernelArg(k_hc_norm_b, 1, sizeof(cl_mem), &ly.ple_norm_key);
                cl.SetKernelArg(k_hc_norm_b, 2, sizeof(cl_mem), &d_ple_kn);
                cl.SetKernelArg(k_hc_norm_b, 3, sizeof(int), &D);
                cl.SetKernelArg(k_hc_norm_b, 4, sizeof(float), &eps);
                cl.EnqueueNDRangeKernel(q_comp, k_hc_norm_b, 1, nullptr, &g_4b, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_hc_norm_b, 0, sizeof(cl_mem), &d_res_hc);
                cl.SetKernelArg(k_hc_norm_b, 1, sizeof(cl_mem), &ly.ple_norm_query);
                cl.SetKernelArg(k_hc_norm_b, 2, sizeof(cl_mem), &d_ple_qn);
                cl.EnqueueNDRangeKernel(q_comp, k_hc_norm_b, 1, nullptr, &g_4b, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_ple_gv_b, 0, sizeof(cl_mem), &d_ple_kn);
                cl.SetKernelArg(k_ple_gv_b, 1, sizeof(cl_mem), &d_ple_qn);
                cl.SetKernelArg(k_ple_gv_b, 2, sizeof(cl_mem), &d_ple_val);
                cl.SetKernelArg(k_ple_gv_b, 3, sizeof(cl_mem), &d_ple_gated);
                cl.SetKernelArg(k_ple_gv_b, 4, sizeof(int), &D);
                cl.EnqueueNDRangeKernel(q_comp, k_ple_gv_b, 1, nullptr, &g_4b, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_hc_norm_b, 0, sizeof(cl_mem), &d_ple_gated);
                cl.SetKernelArg(k_hc_norm_b, 1, sizeof(cl_mem), &ly.ple_norm_conv);
                cl.SetKernelArg(k_hc_norm_b, 2, sizeof(cl_mem), &d_xn);
                cl.EnqueueNDRangeKernel(q_comp, k_hc_norm_b, 1, nullptr, &g_4b, &l256, 0, nullptr, nullptr);

                int hc_dim = 8192; size_t g8192 = 8192;
                cl.SetKernelArg(k_ple_conv_b, 0, sizeof(cl_mem), &d_res_hc);
                cl.SetKernelArg(k_ple_conv_b, 1, sizeof(cl_mem), &d_ple_gated);
                cl.SetKernelArg(k_ple_conv_b, 2, sizeof(cl_mem), &d_xn);
                cl.SetKernelArg(k_ple_conv_b, 3, sizeof(cl_mem), &d_ple_conv_hist);
                cl.SetKernelArg(k_ple_conv_b, 4, sizeof(cl_mem), &d_ple_conv_snaps);
                cl.SetKernelArg(k_ple_conv_b, 5, sizeof(cl_mem), &ly.ple_conv1d);
                cl.SetKernelArg(k_ple_conv_b, 6, sizeof(int), &hc_dim);
                cl.SetKernelArg(k_ple_conv_b, 7, sizeof(int), &B);
                cl.EnqueueNDRangeKernel(q_comp, k_ple_conv_b, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);
            }

            double tg0 = now_ms();
            run_hc_mix_on(d_res_hc, ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_up, 260, d_cur, B);

            if (ly.is_recr) {
                run_gemm_q8(ly.attn_qkv_gate, d_cur, d_qkvz, 12288, 2048, B, 1.0f, 0);
                run_gemm_q8(ly.ssm_beta_alpha, d_cur, d_ba, 64, 2048, B, 1.0f, 0);

                int ch = 8192; size_t g8192 = 8192;
                cl.SetKernelArg(k_gdn_conv_b, 0, sizeof(cl_mem), &d_qkvz);
                cl.SetKernelArg(k_gdn_conv_b, 1, sizeof(cl_mem), &ly.d_conv_state);
                cl.SetKernelArg(k_gdn_conv_b, 2, sizeof(cl_mem), &ly.d_conv_snaps);
                cl.SetKernelArg(k_gdn_conv_b, 3, sizeof(cl_mem), &ly.ssm_conv1d);
                cl.SetKernelArg(k_gdn_conv_b, 4, sizeof(cl_mem), &d_conv_out);
                cl.SetKernelArg(k_gdn_conv_b, 5, sizeof(int), &ch);
                cl.SetKernelArg(k_gdn_conv_b, 6, sizeof(int), &B);
                cl.EnqueueNDRangeKernel(q_comp, k_gdn_conv_b, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);

                float eps = 1e-6f; size_t l128 = 128, g_l2 = (size_t)(B * 32) * 128, g32 = 32 * 128;
                cl.SetKernelArg(k_gdn_l2_b, 0, sizeof(cl_mem), &d_conv_out);
                cl.SetKernelArg(k_gdn_l2_b, 1, sizeof(float), &eps);
                cl.EnqueueNDRangeKernel(q_comp, k_gdn_l2_b, 1, nullptr, &g_l2, &l128, 0, nullptr, nullptr);

                int sbak = (save_rollback && B > 1) ? 1 : 0;
                if (sbak) {
                    cl.EnqueueCopyBuffer(q_comp, d_conv_out, ly.d_conv_out_bak, 0, 0, (size_t)B * 8192 * 4, 0, nullptr, nullptr);
                    cl.EnqueueCopyBuffer(q_comp, d_ba,       ly.d_ba_bak,       0, 0, (size_t)B * 64 * 4,   0, nullptr, nullptr);
                }

                cl.SetKernelArg(k_gdn_step_b, 0, sizeof(cl_mem), &d_conv_out);
                cl.SetKernelArg(k_gdn_step_b, 1, sizeof(cl_mem), &d_qkvz);
                cl.SetKernelArg(k_gdn_step_b, 2, sizeof(cl_mem), &d_ba);
                cl.SetKernelArg(k_gdn_step_b, 3, sizeof(cl_mem), &ly.ssm_dt);
                cl.SetKernelArg(k_gdn_step_b, 4, sizeof(cl_mem), &ly.ssm_a);
                cl.SetKernelArg(k_gdn_step_b, 5, sizeof(cl_mem), &ly.ssm_norm);
                cl.SetKernelArg(k_gdn_step_b, 6, sizeof(cl_mem), &ly.d_ssm_state);
                cl.SetKernelArg(k_gdn_step_b, 7, sizeof(cl_mem), &ly.d_ssm_bak);
                cl.SetKernelArg(k_gdn_step_b, 8, sizeof(cl_mem), &d_attn_mid);
                cl.SetKernelArg(k_gdn_step_b, 9, sizeof(int), &B);
                cl.SetKernelArg(k_gdn_step_b, 10, sizeof(int), &sbak);
                cl.SetKernelArg(k_gdn_step_b, 11, sizeof(float), &eps);
                cl.EnqueueNDRangeKernel(q_comp, k_gdn_step_b, 1, nullptr, &g32, &l128, 0, nullptr, nullptr);

                run_gemm_q8(ly.ssm_out, d_attn_mid, d_block_out, 2048, 4096, B, 1.0f, 0);
            } else {
                run_gemm_q8(ly.attn_q, d_cur, d_q_full, 8192, 2048, B, 1.0f, 0);
                run_gemm_q8(ly.attn_k, d_cur, d_k_raw,  512,  2048, B, 1.0f, 0);
                run_gemm_q8(ly.attn_v, d_cur, d_v_raw,  512,  2048, B, 1.0f, 0);

                float eps = 1e-6f; size_t g_qk = (size_t)(B * 18) * 256, g_at = (size_t)(B * 16) * 256;
                cl.SetKernelArg(k_gqa_qk_b, 0, sizeof(cl_mem), &d_q_full);
                cl.SetKernelArg(k_gqa_qk_b, 1, sizeof(cl_mem), &d_k_raw);
                cl.SetKernelArg(k_gqa_qk_b, 2, sizeof(cl_mem), &d_v_raw);
                cl.SetKernelArg(k_gqa_qk_b, 3, sizeof(cl_mem), &ly.attn_q_norm);
                cl.SetKernelArg(k_gqa_qk_b, 4, sizeof(cl_mem), &ly.attn_k_norm);
                cl.SetKernelArg(k_gqa_qk_b, 5, sizeof(cl_mem), &d_q_out);
                cl.SetKernelArg(k_gqa_qk_b, 6, sizeof(cl_mem), &ly.d_k_cache);
                cl.SetKernelArg(k_gqa_qk_b, 7, sizeof(cl_mem), &ly.d_v_cache);
                cl.SetKernelArg(k_gqa_qk_b, 8, sizeof(int), &start_pos);
                cl.SetKernelArg(k_gqa_qk_b, 9, sizeof(float), &eps);
                cl.EnqueueNDRangeKernel(q_comp, k_gqa_qk_b, 1, nullptr, &g_qk, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_gqa_attn_b, 0, sizeof(cl_mem), &d_q_out);
                cl.SetKernelArg(k_gqa_attn_b, 1, sizeof(cl_mem), &d_q_full);
                cl.SetKernelArg(k_gqa_attn_b, 2, sizeof(cl_mem), &ly.d_k_cache);
                cl.SetKernelArg(k_gqa_attn_b, 3, sizeof(cl_mem), &ly.d_v_cache);
                cl.SetKernelArg(k_gqa_attn_b, 4, sizeof(cl_mem), &d_attn_mid);
                cl.SetKernelArg(k_gqa_attn_b, 5, sizeof(int), &start_pos);
                cl.EnqueueNDRangeKernel(q_comp, k_gqa_attn_b, 1, nullptr, &g_at, &l256, 0, nullptr, nullptr);

                run_gemm_q8(ly.attn_output, d_attn_mid, d_block_out, 2048, 4096, B, 1.0f, 0);
            }

            cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &d_res_hc);
            cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_block_out);
            cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
            cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
            cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &B);
            cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g_bhc, &l256, 0, nullptr, nullptr);

            run_hc_mix_on(d_res_hc, ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_up, 260, d_cur, B);
            cl.EnqueueReadBuffer(q_comp, d_cur, 1, 0, (size_t)B * 2048 * sizeof(float), h_ffn_in, 0, nullptr, nullptr);
            stats.gpu_ms += (now_ms() - tg0);

            // Kick Batched Shared Expert on GPU asynchronously
            int bd_n = B * D;
            cl.SetKernelArg(k_vzero, 0, sizeof(cl_mem), &d_moe_out);
            cl.SetKernelArg(k_vzero, 1, sizeof(int), &bd_n);
            cl.EnqueueNDRangeKernel(q_comp, k_vzero, 1, nullptr, &g_bd, &l256, 0, nullptr, nullptr);

            run_gemm_q8(ly.shexp_gate, d_cur, d_shexp_g, 512, 2048, B, 1.0f, 0);
            run_gemm_q8(ly.shexp_up,   d_cur, d_shexp_u, 512, 2048, B, 1.0f, 0);
            int bn512 = B * 512; size_t g_b512 = (size_t)bn512;
            cl.SetKernelArg(k_swiglu, 0, sizeof(cl_mem), &d_shexp_g);
            cl.SetKernelArg(k_swiglu, 1, sizeof(cl_mem), &d_shexp_u);
            cl.SetKernelArg(k_swiglu, 2, sizeof(int), &bn512);
            cl.EnqueueNDRangeKernel(q_comp, k_swiglu, 1, nullptr, &g_b512, &l256, 0, nullptr, nullptr);
            run_gemm_q8(ly.shexp_down, d_shexp_g, d_shexp_out, 2048, 512, B, 1.0f, 0);

            size_t g_b256 = (size_t)B * 256;
            cl.SetKernelArg(k_shexp_add_b, 0, sizeof(cl_mem), &ly.shexp_gate_inp);
            cl.SetKernelArg(k_shexp_add_b, 1, sizeof(cl_mem), &d_cur);
            cl.SetKernelArg(k_shexp_add_b, 2, sizeof(cl_mem), &d_shexp_out);
            cl.SetKernelArg(k_shexp_add_b, 3, sizeof(cl_mem), &d_moe_out);
            cl.SetKernelArg(k_shexp_add_b, 4, sizeof(int), &D);
            cl.EnqueueNDRangeKernel(q_comp, k_shexp_add_b, 1, nullptr, &g_b256, &l256, 0, nullptr, nullptr);

            // Route all B tokens + CROSS-TOKEN EXPERT COALESCING!
            int n_t1 = 0;

            struct CoalescedCPUJob {
                int gid; int rslot;
                int n_toks;
                int toks[MAX_B];
                float ws[MAX_B];
            };
            CoalescedCPUJob t2_jobs[MAX_B * 8]; int n_t2 = 0;
            CoalescedCPUJob t3_wait[MAX_B * 8]; int n_t3w = 0;

            int p = ly.pool_type;
            uint64_t up_rel   = (p == 0) ? POOL_A_GATE_SZ : POOL_B_GATE_SZ;
            uint64_t down_rel = (p == 0) ? (POOL_A_GATE_SZ + POOL_A_UP_SZ) : (POOL_B_GATE_SZ + POOL_B_UP_SZ);
            int inter = 512;

            // Route all B tokens first
            int   top_e[MAX_B][8];
            float top_w[MAX_B][8];
            const float* rw = ly.router_host.data();
            for (int u = 0; u < B; ++u) {
                const float* xu = h_ffn_in + u * 2048;
                float rmax = -1e30f;
                for (int e = 0; e < 256; ++e) { float v = dot_f32_avx2(rw + (size_t)e * 2048, xu, 2048); r_logits[e] = v; if (v > rmax) rmax = v; }
                float rsum = 0.0f;
                for (int e = 0; e < 256; ++e) { r_probs[e] = expf(r_logits[e] - rmax); rsum += r_probs[e]; }
                float inv_r = 1.0f / rsum;
                for (int e = 0; e < 256; ++e) r_probs[e] *= inv_r;
                int idx_arr[256]; for (int e = 0; e < 256; ++e) idx_arr[e] = e;
                std::partial_sort(idx_arr, idx_arr + 8, idx_arr + 256, [&](int a, int b) { return r_probs[a] > r_probs[b]; });
                float wsum = 0.0f;
                for (int k = 0; k < 8; ++k) { top_e[u][k] = idx_arr[k]; top_w[u][k] = r_probs[idx_arr[k]]; wsum += top_w[u][k]; }
                float inv_w = 1.0f / wsum;
                for (int k = 0; k < 8; ++k) top_w[u][k] *= inv_w;
            }

            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                poll_dma_locked();
                for (int u = 0; u < B; ++u) {
                    for (int k = 0; k < 8; ++k) {
                        int gid = l * 256 + top_e[u][k];
                        float w = top_w[u][k];
                        exp_freq[gid]++; exp_ts[gid] = ++global_tick;
                        if (exp_tier[gid] == 1) {
                            stats.tier1_vram_hits++;
                            h_t1_slots[n_t1] = exp_slot[gid]; h_t1_toks[n_t1] = u; h_t1_weights[n_t1] = w; n_t1++;
                        } else if (exp_tier[gid] == 2) {
                            stats.tier2_ram_hits++;
                            int found = -1;
                            for (int j = 0; j < n_t2; ++j) if (t2_jobs[j].gid == gid) { found = j; break; }
                            if (found >= 0) {
                                int m = t2_jobs[found].n_toks++;
                                t2_jobs[found].toks[m] = u; t2_jobs[found].ws[m] = w;
                            } else {
                                t2_jobs[n_t2] = {gid, exp_slot[gid], 1, {u,0,0,0}, {w,0,0,0}};
                                n_t2++;
                                maybe_promote_async_locked(gid);
                            }
                        } else {
                            stats.tier3_nvme_misses++;
                            int found = -1;
                            for (int j = 0; j < n_t3w; ++j) if (t3_wait[j].gid == gid) { found = j; break; }
                            if (found >= 0) {
                                int m = t3_wait[found].n_toks++;
                                t3_wait[found].toks[m] = u; t3_wait[found].ws[m] = w;
                            } else {
                                enqueue_nvme_locked(gid, true);
                                t3_wait[n_t3w] = {gid, -1, 1, {u,0,0,0}, {w,0,0,0}};
                                n_t3w++;
                            }
                        }
                    }
                }
            }
            if (n_t3w > 0) io_cv.notify_all();

            if (n_t1 > 0) {
                cl.EnqueueWriteBuffer(q_comp, d_t1_slots,   0, 0, (size_t)n_t1 * sizeof(int),   h_t1_slots,   0, nullptr, nullptr);
                cl.EnqueueWriteBuffer(q_comp, d_t1_toks,    0, 0, (size_t)n_t1 * sizeof(int),   h_t1_toks,    0, nullptr, nullptr);
                cl.EnqueueWriteBuffer(q_comp, d_t1_weights, 0, 0, (size_t)n_t1 * sizeof(float), h_t1_weights, 0, nullptr, nullptr);
                cl_ulong p_stride = (cl_ulong)pool_stride[p], u_off = (cl_ulong)up_rel, d_off = (cl_ulong)down_rel;

                cl.SetKernelArg(k_moe_gu, 0, sizeof(cl_mem), &d_vram_pool[p]);
                cl.SetKernelArg(k_moe_gu, 1, sizeof(cl_ulong), &p_stride);
                cl.SetKernelArg(k_moe_gu, 2, sizeof(cl_ulong), &u_off);
                cl.SetKernelArg(k_moe_gu, 3, sizeof(cl_mem), &d_t1_slots);
                cl.SetKernelArg(k_moe_gu, 4, sizeof(cl_mem), &d_t1_toks);
                cl.SetKernelArg(k_moe_gu, 5, sizeof(int), &n_t1);
                cl.SetKernelArg(k_moe_gu, 6, sizeof(cl_mem), &d_cur);
                cl.SetKernelArg(k_moe_gu, 7, sizeof(cl_mem), &d_h_mid_batch);
                cl.SetKernelArg(k_moe_gu, 8, sizeof(int), &inter);
                cl.SetKernelArg(k_moe_gu, 9, sizeof(int), &D);
                cl.SetKernelArg(k_moe_gu, 10, sizeof(int), &p);
                size_t g_gu = ((size_t)(n_t1 * inter + 7) / 8) * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_moe_gu, 1, nullptr, &g_gu, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_moe_down, 0, sizeof(cl_mem), &d_vram_pool[p]);
                cl.SetKernelArg(k_moe_down, 1, sizeof(cl_ulong), &p_stride);
                cl.SetKernelArg(k_moe_down, 2, sizeof(cl_ulong), &d_off);
                cl.SetKernelArg(k_moe_down, 3, sizeof(cl_mem), &d_t1_slots);
                cl.SetKernelArg(k_moe_down, 4, sizeof(cl_mem), &d_t1_toks);
                cl.SetKernelArg(k_moe_down, 5, sizeof(cl_mem), &d_t1_weights);
                cl.SetKernelArg(k_moe_down, 6, sizeof(int), &n_t1);
                cl.SetKernelArg(k_moe_down, 7, sizeof(cl_mem), &d_h_mid_batch);
                cl.SetKernelArg(k_moe_down, 8, sizeof(cl_mem), &d_moe_out);
                cl.SetKernelArg(k_moe_down, 9, sizeof(int), &D);
                cl.SetKernelArg(k_moe_down, 10, sizeof(int), &inter);
                cl.SetKernelArg(k_moe_down, 11, sizeof(int), &B);
                cl.SetKernelArg(k_moe_down, 12, sizeof(int), &p);
                size_t g_dn = (2048 / 8) * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_moe_down, 1, nullptr, &g_dn, &l256, 0, nullptr, nullptr);
            }
            cl.Flush(q_comp);

            // Full-Batch Cross-Layer Speculative Lookahead Prefetch (d=1 & d=2 across ALL B tokens!)
            if ((prefetch_d1 > 0 && l + 1 < hdr.L) || (prefetch_d2 > 0 && l + 2 < hdr.L)) {
                int cand_gids[MAX_B * 12]; int n_cand = 0;
                if (prefetch_d1 > 0 && l + 1 < hdr.L) {
                    const float* nrw = layers[l + 1].router_host.data();
                    for (int u = 0; u < B; ++u) {
                        const float* xu = h_ffn_in + u * 2048;
                        for (int e = 0; e < 256; ++e) next_logits[e] = dot_f32_avx2(nrw + (size_t)e * 2048, xu, 2048);
                        int pidx[256]; for (int e = 0; e < 256; ++e) pidx[e] = e;
                        std::partial_sort(pidx, pidx + prefetch_d1, pidx + 256, [&](int a, int b) { return next_logits[a] > next_logits[b]; });
                        for (int k = 0; k < prefetch_d1; ++k) cand_gids[n_cand++] = (l + 1) * 256 + pidx[k];
                    }
                }
                if (prefetch_d2 > 0 && l + 2 < hdr.L) {
                    const float* nrw2 = layers[l + 2].router_host.data();
                    for (int u = 0; u < B; ++u) {
                        const float* xu = h_ffn_in + u * 2048;
                        for (int e = 0; e < 256; ++e) next_logits[e] = dot_f32_avx2(nrw2 + (size_t)e * 2048, xu, 2048);
                        int pidx[256]; for (int e = 0; e < 256; ++e) pidx[e] = e;
                        std::partial_sort(pidx, pidx + prefetch_d2, pidx + 256, [&](int a, int b) { return next_logits[a] > next_logits[b]; });
                        for (int k = 0; k < prefetch_d2; ++k) cand_gids[n_cand++] = (l + 2) * 256 + pidx[k];
                    }
                }
                int max_q = std::max(6, 4 * B);
                std::lock_guard<std::mutex> lk(cache_mtx);
                int pushed = 0;
                for (int c = 0; c < n_cand && (int)q_prefetch.size() < max_q; ++c) {
                    int ngid = cand_gids[c];
                    if (exp_tier[ngid] == 0 && !exp_inflight[ngid]) { enqueue_nvme_locked(ngid, false); pushed++; }
                }
                if (pushed > 0) io_cv.notify_all();
            }

            // Coalesced Fused-Multi-Token Zen 3 AVX2 Q8_K CPU Execution
            memset(h_cpu_moe, 0, (size_t)B * 2048 * sizeof(float));
            bool ffn_q_done = false;
            auto run_coalesced_cpu = [&](const CoalescedCPUJob* jobs, int nj) {
                if (nj <= 0) return;
                double tc0 = now_ms();
                if (!ffn_q_done) {
                    for (int u = 0; u < B; ++u) quantize_row_q8_k(h_ffn_in + u * 2048, ffn_q8k[u], 2048);
                    ffn_q_done = true;
                }
                const uint8_t* pool_base = h_ram_pool[p];
                const size_t gu_row_b = (p == 0) ? ((2048 / 256) * 144) : ((2048 / 256) * 176);
                const size_t dn_row_b = (p == 0) ? ((512 / 256) * 176)  : ((512 / 256) * 210);

                int mid_off[MAX_B * 8]; int tot_mids = 0;
                for (int j = 0; j < nj; ++j) { mid_off[j] = tot_mids; tot_mids += jobs[j].n_toks; }

                #pragma omp parallel num_threads(threads)
                {
                    // Phase 1: Fused multi-token gate+up (decodes each 256-weight superblock ONCE for all tokens!)
                    #pragma omp for schedule(static)
                    for (int idx = 0; idx < nj * 512; ++idx) {
                        int j = idx >> 9, r = idx & 511;
                        const uint8_t* ep = pool_base + (uint64_t)jobs[j].rslot * pool_stride[p];
                        const uint8_t* gp = ep + (size_t)r * gu_row_b;
                        const uint8_t* up = ep + up_rel + (size_t)r * gu_row_b;
                        int nt = jobs[j].n_toks;
                        const BlockQ8K* ys[MAX_B];
                        for (int m = 0; m < nt; ++m) ys[m] = ffn_q8k[jobs[j].toks[m]];
                        float gv[MAX_B], uv[MAX_B];
                        if (p == 0) {
                            dot_q4_k_q8_k_avx2_multi(gp, ys, nt, 2048, gv);
                            dot_q4_k_q8_k_avx2_multi(up, ys, nt, 2048, uv);
                        } else {
                            dot_q5_k_q8_k_avx2_multi(gp, ys, nt, 2048, gv);
                            dot_q5_k_q8_k_avx2_multi(up, ys, nt, 2048, uv);
                        }
                        for (int m = 0; m < nt; ++m) {
                            h_mid_cpu[mid_off[j] + m][r] = (gv[m] / (1.0f + expf(-gv[m]))) * uv[m];
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < tot_mids; ++t) {
                        quantize_row_q8_k(h_mid_cpu[t], mid_q8k[t], 512);
                    }
                    // Phase 2: Fused multi-token down projection
                    #pragma omp for schedule(static)
                    for (int r = 0; r < 2048; ++r) {
                        float acc[MAX_B];
                        for (int u = 0; u < B; ++u) acc[u] = h_cpu_moe[u * 2048 + r];
                        for (int j = 0; j < nj; ++j) {
                            const uint8_t* ep = pool_base + (uint64_t)jobs[j].rslot * pool_stride[p];
                            const uint8_t* dp = ep + down_rel + (size_t)r * dn_row_b;
                            int nt = jobs[j].n_toks;
                            const BlockQ8K* ys[MAX_B];
                            for (int m = 0; m < nt; ++m) ys[m] = mid_q8k[mid_off[j] + m];
                            float dv[MAX_B];
                            if (p == 0) dot_q5_k_q8_k_avx2_multi(dp, ys, nt, 512, dv);
                            else        dot_q6_k_q8_k_avx2_multi(dp, ys, nt, 512, dv);
                            for (int m = 0; m < nt; ++m) acc[jobs[j].toks[m]] += jobs[j].ws[m] * dv[m];
                        }
                        for (int u = 0; u < B; ++u) h_cpu_moe[u * 2048 + r] = acc[u];
                    }
                }
                stats.cpu_ms += (now_ms() - tc0);
            };

            run_coalesced_cpu(t2_jobs, n_t2);

            // Incremental T3 NVMe drain: process newly-arrived experts immediately while others still read!
            if (n_t3w > 0) {
                bool t3_done[MAX_B * 8] = {};
                int rem = n_t3w;
                while (rem > 0) {
                    CoalescedCPUJob batch_ready[MAX_B * 8]; int n_br = 0;
                    double tw0 = now_ms();
                    {
                        std::unique_lock<std::mutex> lk(cache_mtx);
                        auto collect_ready = [&]() -> bool {
                            bool any = false;
                            for (int i = 0; i < n_t3w; ++i) {
                                if (t3_done[i]) continue;
                                int gid = t3_wait[i].gid;
                                if (exp_tier[gid] == 2 || !exp_inflight[gid]) {
                                    t3_done[i] = true; rem--; any = true;
                                    if (exp_tier[gid] == 2) {
                                        t3_wait[i].rslot = exp_slot[gid];
                                        batch_ready[n_br++] = t3_wait[i];
                                        maybe_promote_async_locked(gid);
                                    }
                                }
                            }
                            return any;
                        };
                        if (!collect_ready()) {
                            done_cv.wait(lk, [&] { return collect_ready(); });
                        }
                    }
                    stats.nvme_wait_ms += (now_ms() - tw0);
                    if (n_br > 0) run_coalesced_cpu(batch_ready, n_br);
                }
            }

            if (n_t2 + n_t3w > 0) {
                cl.EnqueueWriteBuffer(q_comp, d_cpu_moe, 0, 0, (size_t)B * 2048 * sizeof(float), h_cpu_moe, 0, nullptr, nullptr);
                cl.SetKernelArg(k_vadd, 0, sizeof(cl_mem), &d_moe_out);
                cl.SetKernelArg(k_vadd, 1, sizeof(cl_mem), &d_cpu_moe);
                cl.SetKernelArg(k_vadd, 2, sizeof(int), &bd_n);
                cl.EnqueueNDRangeKernel(q_comp, k_vadd, 1, nullptr, &g_bd, &l256, 0, nullptr, nullptr);
            }

            cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &d_res_hc);
            cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_moe_out);
            cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
            cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
            cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &B);
            cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g_bhc, &l256, 0, nullptr, nullptr);
        }

        // Save trunk res_hc for MTP if B == 1 (for B > 1, commit_batch selects res_hc[n_acc - 1])
        if (mtp.loaded && B == 1) {
            cl.EnqueueCopyBuffer(q_comp, d_res_hc, mtp.d_last_trunk_hc, 0, 0, 8192 * sizeof(float), 0, nullptr, nullptr);
        }

        double tlm0 = now_ms();
        if (compute_logits && out_logits) {
            run_hc_mix_on(d_res_hc, d_out_hc_norm, d_out_hc_down, d_out_hc_up, 256, d_cur, B);
            run_lm_head_and_lora(d_cur, d_logits, B);
            cl.EnqueueReadBuffer(q_comp, d_logits, 1, 0, (size_t)B * (size_t)hdr.V * sizeof(float), out_logits, 0, nullptr, nullptr);
        } else {
            cl.Finish(q_comp);
        }
        stats.gpu_ms += (now_ms() - tlm0);
    }

    // ========================================================================
    // Exact BIT-EXACT State Commit / Rollback after Batched Verify
    // ========================================================================
    void commit_batch(int n_acc, int start_pos) {
        if (n_acc < 1) n_acc = 1;
        if (n_acc > last_batch_B) n_acc = last_batch_B;

        // Always update MTP's last trunk hidden state to res_hc[n_acc - 1]!
        if (mtp.loaded) {
            cl.EnqueueCopyBuffer(q_comp, d_res_hc, mtp.d_last_trunk_hc,
                (size_t)(n_acc - 1) * 8192 * sizeof(float), 0, 8192 * sizeof(float), 0, nullptr, nullptr);
        }

        // Rollback PLE conv + 30 DeltaNet layers ONLY if n_acc < last_batch_B!
        if (n_acc < last_batch_B) {
            cl.EnqueueCopyBuffer(q_comp, d_ple_conv_snaps, d_ple_conv_hist,
                (size_t)(n_acc - 1) * 9 * 8192 * sizeof(float), 0, 9 * 8192 * sizeof(float), 0, nullptr, nullptr);

            size_t l128 = 128, g32 = 32 * 128;
            for (int l = 0; l < hdr.L; ++l) {
                if (!layers[l].is_recr) continue;
                LayerGPU& ly = layers[l];
                cl.EnqueueCopyBuffer(q_comp, ly.d_conv_snaps, ly.d_conv_state,
                    (size_t)(n_acc - 1) * 3 * 8192 * sizeof(float), 0, 3 * 8192 * sizeof(float), 0, nullptr, nullptr);
                cl.SetKernelArg(k_gdn_replay, 0, sizeof(cl_mem), &ly.d_conv_out_bak);
                cl.SetKernelArg(k_gdn_replay, 1, sizeof(cl_mem), &ly.d_ba_bak);
                cl.SetKernelArg(k_gdn_replay, 2, sizeof(cl_mem), &ly.ssm_dt);
                cl.SetKernelArg(k_gdn_replay, 3, sizeof(cl_mem), &ly.ssm_a);
                cl.SetKernelArg(k_gdn_replay, 4, sizeof(cl_mem), &ly.d_ssm_bak);
                cl.SetKernelArg(k_gdn_replay, 5, sizeof(cl_mem), &ly.d_ssm_state);
                cl.SetKernelArg(k_gdn_replay, 6, sizeof(int), &n_acc);
                cl.EnqueueNDRangeKernel(q_comp, k_gdn_replay, 1, nullptr, &g32, &l128, 0, nullptr, nullptr);
            }
        }

        // Keep MTP KV cache aligned for positions start_pos .. start_pos + n_acc - 2 (attention-only, ~0.2ms!)
        if (mtp.loaded && n_acc > 1) {
            for (int u = 0; u < n_acc - 1; ++u) {
                int32_t next_tid = tok_history[start_pos + u + 1];
                run_mtp_step_internal(next_tid, d_res_hc, (size_t)u * 8192 * sizeof(float), start_pos + u, false, nullptr);
            }
        }
        cl.Finish(q_comp);
    }

    // ========================================================================
    // MTP blk.40 Step & Auto-Regressive Multi-Token Drafting (K = 1..3)
    // ========================================================================
    int32_t run_mtp_step_internal(int32_t cur_tid, cl_mem h_src_buf, size_t h_src_byte_off, int mtp_pos, bool predict_token, cl_mem h_out_buf) {
        int D = 2048; float eps = 1e-6f; size_t l256 = 256, g2048 = 2048, g8192 = 8192;

        // 1. Dequant cur_tid embedding -> d_emb
        alignas(32) float h_emb[2048];
        dequant_q8_0_row(tok_embd_q8.data() + (size_t)cur_tid * ((size_t)(hdr.D / 32) * 34), h_emb, hdr.D);
        cl.EnqueueWriteBuffer(q_comp, d_emb, 0, 0, 2048 * sizeof(float), h_emb, 0, nullptr, nullptr);

        // Copy h_src slice into d_xn (8192 floats) if offset != 0
        cl_mem h_in = h_src_buf;
        if (h_src_byte_off != 0) {
            cl.EnqueueCopyBuffer(q_comp, h_src_buf, d_xn, h_src_byte_off, 0, 8192 * sizeof(float), 0, nullptr, nullptr);
            h_in = d_xn;
        }

        // 2. eh_in [4, 4096] = [enorm(e) ; hnorm(h)_s], then eh_proj [2048, 4096] x 4 streams -> mtp.d_mtp_hc [4, 2048]!
        size_t g2w = 2 * 256;
        cl.SetKernelArg(k_mtp_prep, 0, sizeof(cl_mem), &d_emb);
        cl.SetKernelArg(k_mtp_prep, 1, sizeof(cl_mem), &h_in);
        cl.SetKernelArg(k_mtp_prep, 2, sizeof(cl_mem), &mtp.enorm);
        cl.SetKernelArg(k_mtp_prep, 3, sizeof(cl_mem), &mtp.hnorm);
        cl.SetKernelArg(k_mtp_prep, 4, sizeof(cl_mem), &mtp.d_eh_in);
        cl.SetKernelArg(k_mtp_prep, 5, sizeof(float), &eps);
        cl.EnqueueNDRangeKernel(q_comp, k_mtp_prep, 1, nullptr, &g2w, &l256, 0, nullptr, nullptr);

        // 4 streams batched via gemm_q8_soa_batch(B=4)!
        run_gemm_q8(mtp.eh_proj, mtp.d_eh_in, mtp.d_mtp_hc, 2048, 4096, 4, 1.0f, 0);

        // 3. Pre-Attn HC + Full GQA at mtp_pos
        run_hc_mix_on(mtp.d_mtp_hc, mtp.hc_attn_norm, mtp.hc_attn_down_inject, mtp.hc_attn_up, 260, d_cur, 1);
        run_gemm_q8(mtp.attn_q, d_cur, d_q_full, 8192, 2048, 1, 1.0f, 0);
        run_gemm_q8(mtp.attn_k, d_cur, d_k_raw,  512,  2048, 1, 1.0f, 0);
        run_gemm_q8(mtp.attn_v, d_cur, d_v_raw,  512,  2048, 1, 1.0f, 0);

        size_t g18 = 18 * 256, g16 = 16 * 256;
        cl.SetKernelArg(k_gqa_qk_b, 0, sizeof(cl_mem), &d_q_full);
        cl.SetKernelArg(k_gqa_qk_b, 1, sizeof(cl_mem), &d_k_raw);
        cl.SetKernelArg(k_gqa_qk_b, 2, sizeof(cl_mem), &d_v_raw);
        cl.SetKernelArg(k_gqa_qk_b, 3, sizeof(cl_mem), &mtp.attn_q_norm);
        cl.SetKernelArg(k_gqa_qk_b, 4, sizeof(cl_mem), &mtp.attn_k_norm);
        cl.SetKernelArg(k_gqa_qk_b, 5, sizeof(cl_mem), &d_q_out);
        cl.SetKernelArg(k_gqa_qk_b, 6, sizeof(cl_mem), &mtp.d_k_cache);
        cl.SetKernelArg(k_gqa_qk_b, 7, sizeof(cl_mem), &mtp.d_v_cache);
        cl.SetKernelArg(k_gqa_qk_b, 8, sizeof(int), &mtp_pos);
        cl.SetKernelArg(k_gqa_qk_b, 9, sizeof(float), &eps);
        cl.EnqueueNDRangeKernel(q_comp, k_gqa_qk_b, 1, nullptr, &g18, &l256, 0, nullptr, nullptr);

        if (!predict_token) {
            return 0; // Only needed to populate mtp_k_cache[mtp_pos] / mtp_v_cache[mtp_pos]!
        }

        cl.SetKernelArg(k_gqa_attn_b, 0, sizeof(cl_mem), &d_q_out);
        cl.SetKernelArg(k_gqa_attn_b, 1, sizeof(cl_mem), &d_q_full);
        cl.SetKernelArg(k_gqa_attn_b, 2, sizeof(cl_mem), &mtp.d_k_cache);
        cl.SetKernelArg(k_gqa_attn_b, 3, sizeof(cl_mem), &mtp.d_v_cache);
        cl.SetKernelArg(k_gqa_attn_b, 4, sizeof(cl_mem), &d_attn_mid);
        cl.SetKernelArg(k_gqa_attn_b, 5, sizeof(int), &mtp_pos);
        cl.EnqueueNDRangeKernel(q_comp, k_gqa_attn_b, 1, nullptr, &g16, &l256, 0, nullptr, nullptr);

        run_gemm_q8(mtp.attn_output, d_attn_mid, d_block_out, 2048, 4096, 1, 1.0f, 0);

        int one = 1;
        cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &mtp.d_mtp_hc);
        cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_block_out);
        cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
        cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
        cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &one);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);

        // 4. Pre-FFN HC + Shared Expert on GPU + 8 RAM Q8_0 Experts on CPU (100% RAM = ~1.2 ms!)
        alignas(32) float h_fin[2048], h_moe[2048], r_log[256], r_pr[256], h_mid[8][512];
        BlockQ8K q8_fin[8], q8_mid[8][2];

        run_hc_mix_on(mtp.d_mtp_hc, mtp.hc_ffn_norm, mtp.hc_ffn_down_inject, mtp.hc_ffn_up, 260, d_cur, 1);
        cl.EnqueueReadBuffer(q_comp, d_cur, 1, 0, 2048 * sizeof(float), h_fin, 0, nullptr, nullptr);

        cl.SetKernelArg(k_vzero, 0, sizeof(cl_mem), &d_moe_out);
        cl.SetKernelArg(k_vzero, 1, sizeof(int), &D);
        cl.EnqueueNDRangeKernel(q_comp, k_vzero, 1, nullptr, &g2048, &l256, 0, nullptr, nullptr);
        run_gemm_q8(mtp.shexp_gate, d_cur, d_shexp_g, 512, 2048, 1, 1.0f, 0);
        run_gemm_q8(mtp.shexp_up,   d_cur, d_shexp_u, 512, 2048, 1, 1.0f, 0);
        int n512 = 512; size_t g512 = 512;
        cl.SetKernelArg(k_swiglu, 0, sizeof(cl_mem), &d_shexp_g);
        cl.SetKernelArg(k_swiglu, 1, sizeof(cl_mem), &d_shexp_u);
        cl.SetKernelArg(k_swiglu, 2, sizeof(int), &n512);
        cl.EnqueueNDRangeKernel(q_comp, k_swiglu, 1, nullptr, &g512, &l256, 0, nullptr, nullptr);
        run_gemm_q8(mtp.shexp_down, d_shexp_g, d_shexp_out, 2048, 512, 1, 1.0f, 0);
        cl.SetKernelArg(k_shexp_add_b, 0, sizeof(cl_mem), &mtp.shexp_gate_inp);
        cl.SetKernelArg(k_shexp_add_b, 1, sizeof(cl_mem), &d_cur);
        cl.SetKernelArg(k_shexp_add_b, 2, sizeof(cl_mem), &d_shexp_out);
        cl.SetKernelArg(k_shexp_add_b, 3, sizeof(cl_mem), &d_moe_out);
        cl.SetKernelArg(k_shexp_add_b, 4, sizeof(int), &D);
        cl.EnqueueNDRangeKernel(q_comp, k_shexp_add_b, 1, nullptr, &l256, &l256, 0, nullptr, nullptr);
        cl.Flush(q_comp);

        const float* rw = mtp.router_host.data();
        float rmax = -1e30f;
        for (int e = 0; e < 256; ++e) { float v = dot_f32_avx2(rw + (size_t)e * 2048, h_fin, 2048); r_log[e] = v; if (v > rmax) rmax = v; }
        float rsum = 0.0f;
        for (int e = 0; e < 256; ++e) { r_pr[e] = expf(r_log[e] - rmax); rsum += r_pr[e]; }
        int idx[256]; for (int e = 0; e < 256; ++e) idx[e] = e;
        std::partial_sort(idx, idx + 8, idx + 256, [&](int a, int b) { return r_pr[a] > r_pr[b]; });
        int te[8]; float tw[8], wsum = 0.0f;
        for (int k = 0; k < 8; ++k) { te[k] = idx[k]; tw[k] = r_pr[idx[k]] / rsum; wsum += tw[k]; }
        for (int k = 0; k < 8; ++k) tw[k] /= wsum;

        quantize_row_q8_k(h_fin, q8_fin, 2048);
        const uint8_t* eb = mtp.exps_ram.data();
        const size_t gu_rb = (2048 / 32) * 34, dn_rb = (512 / 32) * 34;
        const uint64_t up_off = mtp.hdr.g_sz, dn_off = mtp.hdr.g_sz + mtp.hdr.u_sz;

        #pragma omp parallel num_threads(threads)
        {
            #pragma omp for schedule(static)
            for (int ii = 0; ii < 8 * 512; ++ii) {
                int j = ii >> 9, r = ii & 511;
                const uint8_t* ep = eb + (uint64_t)te[j] * mtp.hdr.exp_stride;
                float gv = dot_q8_0_q8_k_avx2(ep + (size_t)r * gu_rb, q8_fin, 2048);
                float uv = dot_q8_0_q8_k_avx2(ep + up_off + (size_t)r * gu_rb, q8_fin, 2048);
                h_mid[j][r] = (gv / (1.0f + expf(-gv))) * uv;
            }
            #pragma omp single
            { for (int j = 0; j < 8; ++j) quantize_row_q8_k(h_mid[j], q8_mid[j], 512); }
            #pragma omp for schedule(static)
            for (int r = 0; r < 2048; ++r) {
                float acc = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t* ep = eb + (uint64_t)te[j] * mtp.hdr.exp_stride;
                    acc += tw[j] * dot_q8_0_q8_k_avx2(ep + dn_off + (size_t)r * dn_rb, q8_mid[j], 512);
                }
                h_moe[r] = acc;
            }
        }

        cl.EnqueueWriteBuffer(q_comp, d_cpu_moe, 0, 0, 2048 * sizeof(float), h_moe, 0, nullptr, nullptr);
        cl.SetKernelArg(k_vadd, 0, sizeof(cl_mem), &d_moe_out);
        cl.SetKernelArg(k_vadd, 1, sizeof(cl_mem), &d_cpu_moe);
        cl.SetKernelArg(k_vadd, 2, sizeof(int), &D);
        cl.EnqueueNDRangeKernel(q_comp, k_vadd, 1, nullptr, &g2048, &l256, 0, nullptr, nullptr);

        cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &mtp.d_mtp_hc);
        cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_moe_out);
        cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
        cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
        cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &one);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);

        if (h_out_buf && h_out_buf != mtp.d_mtp_hc) {
            cl.EnqueueCopyBuffer(q_comp, mtp.d_mtp_hc, h_out_buf, 0, 0, 8192 * sizeof(float), 0, nullptr, nullptr);
        }

        // 5. MTP HC Head + Shared LM-Head + Repair-LoRA + Fast GPU 4-byte Argmax!
        run_hc_mix_on(mtp.d_mtp_hc, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, 256, d_cur, 1);
        run_lm_head_and_lora(d_cur, d_logits, 1);

        int n_parts = 256; size_t g_am1 = 256 * 256;
        cl.SetKernelArg(k_argm1, 0, sizeof(cl_mem), &d_logits);
        cl.SetKernelArg(k_argm1, 1, sizeof(cl_mem), &mtp.d_argmax_val);
        cl.SetKernelArg(k_argm1, 2, sizeof(cl_mem), &mtp.d_argmax_idx);
        cl.SetKernelArg(k_argm1, 3, sizeof(int), &hdr.V);
        cl.EnqueueNDRangeKernel(q_comp, k_argm1, 1, nullptr, &g_am1, &l256, 0, nullptr, nullptr);

        cl.SetKernelArg(k_argm2, 0, sizeof(cl_mem), &mtp.d_argmax_val);
        cl.SetKernelArg(k_argm2, 1, sizeof(cl_mem), &mtp.d_argmax_idx);
        cl.SetKernelArg(k_argm2, 2, sizeof(cl_mem), &mtp.d_argmax_out);
        cl.SetKernelArg(k_argm2, 3, sizeof(int), &n_parts);
        cl.EnqueueNDRangeKernel(q_comp, k_argm2, 1, nullptr, &l256, &l256, 0, nullptr, nullptr);

        int32_t winner = 0;
        cl.EnqueueReadBuffer(q_comp, mtp.d_argmax_out, 1, 0, sizeof(int32_t), &winner, 0, nullptr, nullptr);
        return winner;
    }

    int mtp_draft(int32_t cur_tid, int mtp_start_pos, int n_draft, int32_t* out_drafts) {
        if (!mtp.loaded || n_draft <= 0) return 0;
        if (n_draft > 3) n_draft = 3;
        int32_t tok = cur_tid;
        cl_mem h_cur = mtp.d_last_trunk_hc;
        for (int k = 0; k < n_draft; ++k) {
            if (mtp_start_pos + k >= max_ctx - 2) return k;
            tok = run_mtp_step_internal(tok, h_cur, 0, mtp_start_pos + k, true, mtp.d_mtp_hc);
            out_drafts[k] = tok;
            h_cur = mtp.d_mtp_hc; // Next chained draft step reads MTP's own residual as h!
        }
        return n_draft;
    }

    bool load_mtp(const char* mtp_path) {
        FILE* f = fopen(mtp_path, "rb");
        if (!f) { fprintf(stderr, "[Hydra7.3] Cannot open MTP %s\n", mtp_path); return false; }
        if (fread(&mtp.hdr, sizeof(MtpHeader), 1, f) != 1 || memcmp(mtp.hdr.magic, "HYDRA7MT", 8) != 0) {
            fclose(f); return false;
        }
        fseek(f, 4096, SEEK_SET);
        std::vector<DirEntry> dirs(mtp.hdr.n_tensors);
        fread(dirs.data(), sizeof(DirEntry), mtp.hdr.n_tensors, f);
        std::unordered_map<std::string, DirEntry> dm;
        for (const auto& d : dirs) dm[std::string(d.name)] = d;

        std::vector<uint8_t> rbuf;
        auto rd = [&](const std::string& nm) -> const DirEntry& {
            const DirEntry& de = dm.at(nm);
            rbuf.resize((size_t)de.nbytes);
            _fseeki64(f, (int64_t)de.offset, SEEK_SET);
            fread(rbuf.data(), 1, (size_t)de.nbytes, f);
            return de;
        };
        auto up_raw = [&](const std::string& nm) -> cl_mem { const DirEntry& de = rd(nm); return alloc_gpu((size_t)de.nbytes, rbuf.data()); };
        auto up_q8  = [&](const std::string& nm) -> Q8SoA  { const DirEntry& de = rd(nm); return upload_q8_soa(rbuf.data(), de.d0, de.d1); };

        mtp.enorm               = up_raw("nextn.enorm.weight");
        mtp.hnorm               = up_raw("nextn.hnorm.weight");
        mtp.eh_proj             = up_q8 ("nextn.eh_proj.weight");
        mtp.hc_attn_norm        = up_raw("hc_attn_norm.weight");
        mtp.hc_attn_down_inject = up_q8 ("hc_attn_down_inject.weight");
        mtp.hc_attn_up          = up_q8 ("hc_attn_up.weight");
        mtp.attn_q              = up_q8 ("attn_q.weight");
        mtp.attn_q_norm         = up_raw("attn_q_norm.weight");
        mtp.attn_k              = up_q8 ("attn_k.weight");
        mtp.attn_k_norm         = up_raw("attn_k_norm.weight");
        mtp.attn_v              = up_q8 ("attn_v.weight");
        mtp.attn_output         = up_q8 ("attn_output.weight");
        mtp.hc_ffn_norm         = up_raw("hc_ffn_norm.weight");
        mtp.hc_ffn_down_inject  = up_q8 ("hc_ffn_down_inject.weight");
        mtp.hc_ffn_up           = up_q8 ("hc_ffn_up.weight");
        mtp.shexp_gate          = up_q8 ("ffn_gate_shexp.weight");
        mtp.shexp_up            = up_q8 ("ffn_up_shexp.weight");
        mtp.shexp_down          = up_q8 ("ffn_down_shexp.weight");
        mtp.shexp_gate_inp      = up_raw("ffn_gate_inp_shexp.weight");
        mtp.hc_head_norm        = up_raw("nextn.hc_head_norm.weight");
        mtp.hc_head_down        = up_q8 ("nextn.hc_head_down.weight");
        mtp.hc_head_up          = up_q8 ("nextn.hc_head_up.weight");

        const DirEntry& rde = rd("ffn_gate_inp.weight");
        mtp.router_host.resize((size_t)rde.nbytes / 4);
        memcpy(mtp.router_host.data(), rbuf.data(), (size_t)rde.nbytes);
        total_ram_bytes += rde.nbytes;

        // Load all 256 Q8_0 MTP experts into RAM (~816 MiB -> 0 NVMe misses!)
        size_t exps_sz = 256ull * (size_t)mtp.hdr.exp_stride;
        mtp.exps_ram.resize(exps_sz);
        _fseeki64(f, (int64_t)mtp.hdr.exps_off, SEEK_SET);
        fread(mtp.exps_ram.data(), 1, exps_sz, f);
        total_ram_bytes += exps_sz;
        fclose(f);

        mtp.d_k_cache       = alloc_gpu((size_t)max_ctx * 512 * sizeof(float));
        mtp.d_v_cache       = alloc_gpu((size_t)max_ctx * 512 * sizeof(float));
        mtp.d_eh_in         = alloc_gpu(4 * 4096 * sizeof(float));
        mtp.d_mtp_hc        = alloc_gpu(8192 * sizeof(float));
        mtp.d_last_trunk_hc = alloc_gpu(8192 * sizeof(float));
        mtp.d_argmax_val    = alloc_gpu(256 * sizeof(float));
        mtp.d_argmax_idx    = alloc_gpu(256 * sizeof(int32_t));
        mtp.d_argmax_out    = alloc_gpu(sizeof(int32_t));
        mtp.loaded = true;
        fprintf(stderr, "[Hydra7.3] MTP blk.40 loaded! Total VRAM=%.2f GiB | Total RAM=%.2f GiB\n",
                (double)total_vram_bytes / (1024.0*1024.0*1024.0), (double)total_ram_bytes / (1024.0*1024.0*1024.0));
        return true;
    }

    void reset_state() {
        tok_history.clear();
        mtp.kv_len = 0;
        std::vector<float> z_conv(3 * 8192, 0.0f), z_ssm(32 * 128 * 128, 0.0f), z_ple(9 * 8192, 0.0f);
        cl.EnqueueWriteBuffer(q_comp, d_ple_conv_hist, 0, 0, z_ple.size() * 4, z_ple.data(), 0, nullptr, nullptr);
        for (int l = 0; l < hdr.L; ++l) {
            if (layers[l].is_recr) {
                cl.EnqueueWriteBuffer(q_comp, layers[l].d_conv_state, 0, 0, z_conv.size() * 4, z_conv.data(), 0, nullptr, nullptr);
                cl.EnqueueWriteBuffer(q_comp, layers[l].d_ssm_state,  0, 0, z_ssm.size() * 4,  z_ssm.data(),  0, nullptr, nullptr);
            }
        }
        cl.Finish(q_comp);
    }

    ~Hydra7Engine() {
        { std::lock_guard<std::mutex> lk(ple_mtx); ple_stop = true; }
        ple_cv_start.notify_all();
        for (int w = 0; w < 4; ++w) {
            if (ple_workers[w].joinable()) ple_workers[w].join();
            if (h_ple_io[w] != INVALID_HANDLE_VALUE) CloseHandle(h_ple_io[w]);
            if (ple_io_bufs[w]) _aligned_free(ple_io_bufs[w]);
        }
        { std::lock_guard<std::mutex> lk(cache_mtx); io_stop = true; }
        io_cv.notify_all();
        for (int w = 0; w < NUM_IO_WORKERS; ++w) {
            if (io_threads[w].joinable()) io_threads[w].join();
            if (h_exp_io[w] != INVALID_HANDLE_VALUE) CloseHandle(h_exp_io[w]);
        }
        if (pending_dma.active && pending_dma.ev) { cl.WaitForEvents(1, &pending_dma.ev); cl.ReleaseEvent(pending_dma.ev); }
        for (int p = 0; p < 2; ++p) {
            if (h_ram_pool[p]) _aligned_free(h_ram_pool[p]);
            if (d_vram_pool[p]) cl.ReleaseMemObject(d_vram_pool[p]);
        }
        if (q_comp) cl.ReleaseCommandQueue(q_comp);
        if (q_dma)  cl.ReleaseCommandQueue(q_dma);
        if (prog)   cl.ReleaseProgram(prog);
        if (ctx)    cl.ReleaseContext(ctx);
    }
};

// ============================================================================
// C ABI Exports
// ============================================================================
EXPORT void* hydra7_load(
    const char* core_path, const char* experts_path, const char* ple_path,
    int max_ctx, int vram_a, int vram_b, int ram_a, int ram_b, int threads)
{
    auto* eng = new Hydra7Engine();
    eng->max_ctx = max_ctx; eng->threads = std::max(1, threads);
    eng->vram_cap[0] = std::max(0, vram_a); eng->vram_cap[1] = std::max(0, vram_b);
    eng->ram_cap[0]  = std::max(16, ram_a); eng->ram_cap[1]  = std::max(16, ram_b);
    for (int w = 0; w < NUM_IO_WORKERS; ++w) eng->h_exp_io[w] = INVALID_HANDLE_VALUE;
    for (int w = 0; w < 4; ++w) { eng->h_ple_io[w] = INVALID_HANDLE_VALUE; eng->ple_io_bufs[w] = nullptr; }
    memset(eng->exp_tier, 0, sizeof(eng->exp_tier));
    for (int i = 0; i < Hydra7Engine::N_EXPS_TOTAL; ++i) eng->exp_slot[i] = -1;
    memset(eng->exp_freq, 0, sizeof(eng->exp_freq));
    memset(eng->exp_ts, 0, sizeof(eng->exp_ts));
    memset(eng->exp_inflight, 0, sizeof(eng->exp_inflight));

    FILE* fc = fopen(core_path, "rb");
    if (!fc) { delete eng; return nullptr; }
    if (fread(&eng->hdr, sizeof(CoreHeader), 1, fc) != 1 || memcmp(eng->hdr.magic, "HYDRA7Q4", 8) != 0) { fclose(fc); delete eng; return nullptr; }
    eng->pool_stride[0] = eng->hdr.pool_a_stride; eng->pool_stride[1] = eng->hdr.pool_b_stride;
    fseek(fc, 8192, SEEK_SET);
    std::vector<DirEntry> dirs(eng->hdr.n_tensors);
    fread(dirs.data(), sizeof(DirEntry), eng->hdr.n_tensors, fc);
    std::unordered_map<std::string, DirEntry> dir_map;
    for (const auto& d : dirs) dir_map[std::string(d.name)] = d;

    if (!eng->cl.init()) { fclose(fc); delete eng; return nullptr; }
    cl_uint n_plat = 0; eng->cl.GetPlatformIDs(0, nullptr, &n_plat);
    std::vector<cl_platform_id> plats(n_plat); eng->cl.GetPlatformIDs(n_plat, plats.data(), nullptr);
    cl_device_id chosen = nullptr;
    for (auto pl : plats) {
        cl_uint nd = 0;
        if (eng->cl.GetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        std::vector<cl_device_id> devs(nd); eng->cl.GetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, nd, devs.data(), nullptr);
        for (auto dv : devs) {
            cl_uint unified = 1; eng->cl.GetDeviceInfo(dv, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
            if (unified == 0) { chosen = dv; break; }
        }
        if (chosen) break;
    }
    if (!chosen) { fclose(fc); delete eng; return nullptr; }
    eng->device = chosen;
    char dname[128] = {}; cl_ulong gmem = 0;
    eng->cl.GetDeviceInfo(chosen, CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
    eng->cl.GetDeviceInfo(chosen, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
    fprintf(stderr, "[Hydra7.3] Selected Dedicated GPU: %s (%.2f GiB VRAM, Vega 8 = 0%%)\n", dname, (double)gmem / (1024.0*1024.0*1024.0));

    cl_int err = 0;
    eng->ctx    = eng->cl.CreateContext(nullptr, 1, &chosen, nullptr, nullptr, &err);
    eng->q_comp = eng->cl.CreateCommandQueue(eng->ctx, chosen, 0, &err);
    eng->q_dma  = eng->cl.CreateCommandQueue(eng->ctx, chosen, 0, &err);

    const char* srcs[4] = { QWEN4_HYDRA_CL_PART1, QWEN4_HYDRA_CL_PART2, QWEN4_HYDRA_CL_PART3, QWEN4_HYDRA_CL_PART4 };
    size_t slens[4] = { strlen(srcs[0]), strlen(srcs[1]), strlen(srcs[2]), strlen(srcs[3]) };
    eng->prog = eng->cl.CreateProgramWithSource(eng->ctx, 4, srcs, slens, &err);
    err = eng->cl.BuildProgram(eng->prog, 1, &chosen, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0; eng->cl.GetProgramBuildInfo(eng->prog, chosen, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string blog(log_sz, '\0'); eng->cl.GetProgramBuildInfo(eng->prog, chosen, CL_PROGRAM_BUILD_LOG, log_sz, blog.data(), nullptr);
        fprintf(stderr, "OpenCL build FAILED (%d):\n%s\n", err, blog.c_str());
        fclose(fc); delete eng; return nullptr;
    }

#define MK_K(var, name) eng->var = eng->cl.CreateKernel(eng->prog, name, &err); if (err != CL_SUCCESS) { fprintf(stderr, "Kernel %s failed %d\n", name, err); fclose(fc); delete eng; return nullptr; }
    MK_K(k_gemv_q8,       "gemv_q8_soa_w32");
    MK_K(k_gemv_q8_small, "gemv_q8_soa_small");
    MK_K(k_gemm_q8_b,     "gemm_q8_soa_batch");
    MK_K(k_gemm_q8_b_lds, "gemm_q8_soa_batch_lds");
    MK_K(k_gemv_f32_b,    "gemv_f32_batch");
    MK_K(k_lora_add_b,    "lora_f16_add_batch");
    MK_K(k_argm1,         "argmax_stage1");
    MK_K(k_argm2,         "argmax_stage2");
    MK_K(k_moe_gu,        "moe_vram_gate_up_batch");
    MK_K(k_moe_down,      "moe_vram_down_batch");
    MK_K(k_hc_init_b,     "hc_init_repeat_batch");
    MK_K(k_hc_norm_b,     "hc_grouped_rmsnorm_batch");
    MK_K(k_hc_pack_lo,    "hc_pack_lo_batch");
    MK_K(k_hc_gm_b,       "hc_gate_mean_batch");
    MK_K(k_hc_comb_b,     "hc_combine_add_batch");
    MK_K(k_mtp_prep,      "mtp_prep_eh");
    MK_K(k_ple_gv_b,      "ple_gate_value_batch");
    MK_K(k_ple_conv_b,    "ple_conv_inject_batch");
    MK_K(k_gdn_conv_b,    "gdn_conv1d_silu_batch");
    MK_K(k_gdn_l2_b,      "gdn_qk_l2_norm_batch");
    MK_K(k_gdn_step_b,    "gdn_recurrent_step_batch");
    MK_K(k_gdn_replay,    "gdn_rollback_replay");
    MK_K(k_gqa_qk_b,      "gqa_qknorm_imrope_kvwrite_batch");
    MK_K(k_gqa_attn_b,    "gqa_attn_sigmoid_gate_batch");
    MK_K(k_swiglu,        "swiglu_mul");
    MK_K(k_shexp_add_b,   "shexp_gate_add_batch");
    MK_K(k_vadd,          "vec_add_inplace");
    MK_K(k_vzero,         "vec_zero");
#undef MK_K

    std::vector<uint8_t> rbuf;
    auto read_entry = [&](const std::string& name) -> const DirEntry& {
        const DirEntry& de = dir_map.at(name);
        rbuf.resize((size_t)de.nbytes);
        _fseeki64(fc, (int64_t)de.offset, SEEK_SET);
        fread(rbuf.data(), 1, (size_t)de.nbytes, fc);
        return de;
    };
    auto upload_raw = [&](const std::string& nm) -> cl_mem { const DirEntry& de = read_entry(nm); return eng->alloc_gpu((size_t)de.nbytes, rbuf.data()); };
    auto upload_q8  = [&](const std::string& nm) -> Q8SoA  { const DirEntry& de = read_entry(nm); return eng->upload_q8_soa(rbuf.data(), de.d0, de.d1); };
    auto upload_bf16_as_f32 = [&](const std::string& nm) -> cl_mem {
        const DirEntry& de = read_entry(nm); size_t n = (size_t)de.nbytes / 2; std::vector<float> f32(n);
        const uint16_t* u16 = (const uint16_t*)rbuf.data();
        for (size_t i = 0; i < n; ++i) { uint32_t v = (uint32_t)u16[i] << 16; memcpy(&f32[i], &v, 4); }
        return eng->alloc_gpu(n * 4, f32.data());
    };
    auto upload_f16_as_f32 = [&](const std::string& nm) -> cl_mem {
        const DirEntry& de = read_entry(nm); size_t n = (size_t)de.nbytes / 2; std::vector<float> f32(n);
        const uint16_t* u16 = (const uint16_t*)rbuf.data();
        for (size_t i = 0; i < n; ++i) f32[i] = f16_to_f32_hw(u16[i]);
        return eng->alloc_gpu(n * 4, f32.data());
    };

    { const DirEntry& de = read_entry("token_embd.weight"); eng->tok_embd_q8 = rbuf; eng->total_ram_bytes += de.nbytes; }
    eng->d_output      = upload_q8 ("output.weight");
    eng->d_out_hc_norm = upload_raw("output_hc_norm.weight");
    eng->d_out_hc_down = upload_q8 ("output_hc_down.weight");
    eng->d_out_hc_up   = upload_q8 ("output_hc_up.weight");
    if (dir_map.count("output.weight.lora_a") && dir_map.count("output.weight.lora_b")) {
        eng->d_lora_a   = upload_f16_as_f32("output.weight.lora_a");
        eng->d_lora_b   = upload_raw("output.weight.lora_b");
        eng->lora_rank  = (int)dir_map["output.weight.lora_a"].d1;
        eng->lora_scale = (float)eng->hdr.lora_alpha / (float)eng->lora_rank;
    }

    for (int l = 0; l < eng->hdr.L; ++l) {
        LayerGPU& ly = eng->layers[l];
        ly.is_recr = eng->hdr.is_recr[l] != 0; ly.pool_type = eng->hdr.layer_pool[l];
        std::string p = "blk." + std::to_string(l) + ".";
        if (l == 1) {
            ly.ple_key = upload_q8(p + "ple_key.weight"); ly.ple_value = upload_q8(p + "ple_value.weight");
            ly.ple_norm_key = upload_raw(p + "ple_norm_key.weight"); ly.ple_norm_query = upload_raw(p + "ple_norm_query.weight");
            ly.ple_norm_conv = upload_raw(p + "ple_norm_conv.weight"); ly.ple_conv1d = upload_bf16_as_f32(p + "ple_conv1d.weight");
        }
        ly.hc_attn_norm = upload_raw(p + "hc_attn_norm.weight");
        ly.hc_attn_down_inject = upload_q8(p + "hc_attn_down_inject.weight");
        ly.hc_attn_up = upload_q8(p + "hc_attn_up.weight");
        if (ly.is_recr) {
            ly.attn_qkv_gate = upload_q8(p + "attn_qkv_gate.weight"); ly.ssm_beta_alpha = upload_q8(p + "ssm_beta_alpha.weight");
            ly.ssm_dt = upload_raw(p + "ssm_dt.bias"); ly.ssm_a = upload_raw(p + "ssm_a");
            ly.ssm_conv1d = upload_raw(p + "ssm_conv1d.weight"); ly.ssm_norm = upload_raw(p + "ssm_norm.weight");
            ly.ssm_out = upload_q8(p + "ssm_out.weight");
            ly.d_conv_state   = eng->alloc_gpu(3 * 8192 * 4);
            ly.d_conv_snaps   = eng->alloc_gpu(MAX_B * 3 * 8192 * 4);
            ly.d_ssm_state    = eng->alloc_gpu(32 * 128 * 128 * 4);
            ly.d_ssm_bak      = eng->alloc_gpu(32 * 128 * 128 * 4);
            ly.d_conv_out_bak = eng->alloc_gpu(MAX_B * 8192 * 4);
            ly.d_ba_bak       = eng->alloc_gpu(MAX_B * 64 * 4);
        } else {
            ly.attn_q = upload_q8(p + "attn_q.weight"); ly.attn_q_norm = upload_raw(p + "attn_q_norm.weight");
            ly.attn_k = upload_q8(p + "attn_k.weight"); ly.attn_k_norm = upload_raw(p + "attn_k_norm.weight");
            ly.attn_v = upload_q8(p + "attn_v.weight"); ly.attn_output = upload_q8(p + "attn_output.weight");
            ly.d_k_cache = eng->alloc_gpu((size_t)max_ctx * 512 * 4);
            ly.d_v_cache = eng->alloc_gpu((size_t)max_ctx * 512 * 4);
        }
        ly.hc_ffn_norm = upload_raw(p + "hc_ffn_norm.weight");
        ly.hc_ffn_down_inject = upload_q8(p + "hc_ffn_down_inject.weight");
        ly.hc_ffn_up = upload_q8(p + "hc_ffn_up.weight");
        ly.shexp_gate = upload_q8(p + "ffn_gate_shexp.weight"); ly.shexp_up = upload_q8(p + "ffn_up_shexp.weight");
        ly.shexp_down = upload_q8(p + "ffn_down_shexp.weight"); ly.shexp_gate_inp = upload_raw(p + "ffn_gate_inp_shexp.weight");
        const DirEntry& rde = read_entry(p + "ffn_gate_inp.weight");
        ly.router_host.resize((size_t)rde.nbytes / 4); memcpy(ly.router_host.data(), rbuf.data(), (size_t)rde.nbytes);
        eng->total_ram_bytes += rde.nbytes;
    }
    fclose(fc);

    eng->d_ple_conv_hist  = eng->alloc_gpu(9 * 8192 * 4);
    eng->d_ple_conv_snaps = eng->alloc_gpu(MAX_B * 9 * 8192 * 4);
    eng->d_emb         = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_res_hc      = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_xn          = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_lo_inj      = eng->alloc_gpu(MAX_B * 260 * 4);
    eng->d_lo_pack     = eng->alloc_gpu(MAX_B * 256 * 4);
    eng->d_hc_gate     = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_cur         = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_qkvz        = eng->alloc_gpu(MAX_B * 12288 * 4);
    eng->d_ba          = eng->alloc_gpu(MAX_B * 64 * 4);
    eng->d_conv_out    = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_attn_mid    = eng->alloc_gpu(MAX_B * 4096 * 4);
    eng->d_block_out   = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_q_full      = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_k_raw       = eng->alloc_gpu(MAX_B * 512 * 4);
    eng->d_v_raw       = eng->alloc_gpu(MAX_B * 512 * 4);
    eng->d_q_out       = eng->alloc_gpu(MAX_B * 4096 * 4);
    eng->d_ple_emb     = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_ple_key     = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_ple_val     = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_ple_kn      = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_ple_qn      = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_ple_gated   = eng->alloc_gpu(MAX_B * 8192 * 4);
    eng->d_moe_out     = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_cpu_moe     = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_h_mid_batch = eng->alloc_gpu(MAX_B * 8 * 512 * 4);
    eng->d_t1_slots    = eng->alloc_gpu(MAX_B * 8 * sizeof(int));
    eng->d_t1_toks     = eng->alloc_gpu(MAX_B * 8 * sizeof(int));
    eng->d_t1_weights  = eng->alloc_gpu(MAX_B * 8 * sizeof(float));
    eng->d_shexp_g     = eng->alloc_gpu(MAX_B * 512 * 4);
    eng->d_shexp_u     = eng->alloc_gpu(MAX_B * 512 * 4);
    eng->d_shexp_out   = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_logits      = eng->alloc_gpu((size_t)MAX_B * (size_t)eng->hdr.V * 4);
    eng->d_lora_mid    = eng->alloc_gpu(MAX_B * 64 * 4);

    for (int p = 0; p < 2; ++p) {
        if (eng->vram_cap[p] > 0) {
            eng->d_vram_pool[p] = eng->alloc_gpu((size_t)eng->vram_cap[p] * (size_t)eng->pool_stride[p]);
            eng->vram_owner[p].assign(eng->vram_cap[p], -1);
        }
        size_t rb = (size_t)eng->ram_cap[p] * (size_t)eng->pool_stride[p];
        eng->h_ram_pool[p] = (uint8_t*)_aligned_malloc(rb, 4096);
        eng->ram_owner[p].assign(eng->ram_cap[p], -1);
        eng->total_ram_bytes += rb;
    }

    for (int w = 0; w < 4; ++w) {
        eng->ple_io_bufs[w] = (uint8_t*)_aligned_malloc(8192, 4096);
        eng->h_ple_io[w] = CreateFileA(ple_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (eng->h_ple_io[w] == INVALID_HANDLE_VALUE) { delete eng; return nullptr; }
        eng->ple_workers[w] = std::thread(&Hydra7Engine::ple_worker_loop, eng, w);
    }
    for (int w = 0; w < NUM_IO_WORKERS; ++w) {
        eng->h_exp_io[w] = CreateFileA(experts_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (eng->h_exp_io[w] == INVALID_HANDLE_VALUE) { delete eng; return nullptr; }
        eng->io_threads[w] = std::thread(&Hydra7Engine::io_worker_loop, eng, w);
    }

    eng->reset_state();
    eng->stats.vram_bytes = eng->total_vram_bytes; eng->stats.ram_bytes = eng->total_ram_bytes;
    fprintf(stderr, "[Hydra7.3] Ready! VRAM=%.2f GiB (T1=%d+%d) | RAM=%.2f GiB (T2=%d+%d)\n",
            (double)eng->total_vram_bytes / (1024.0*1024.0*1024.0), eng->vram_cap[0], eng->vram_cap[1],
            (double)eng->total_ram_bytes  / (1024.0*1024.0*1024.0), eng->ram_cap[0],  eng->ram_cap[1]);
    return eng;
}

EXPORT int hydra7_load_mtp(void* h, const char* mtp_path) {
    return ((Hydra7Engine*)h)->load_mtp(mtp_path) ? 1 : 0;
}
EXPORT void hydra7_free(void* h) { if (h) delete (Hydra7Engine*)h; }
EXPORT void hydra7_reset_state(void* h) { if (h) ((Hydra7Engine*)h)->reset_state(); }

EXPORT void hydra7_forward_token(void* h, int32_t tid, int pos, int compute_logits, float* out_logits) {
    ((Hydra7Engine*)h)->forward_batch(&tid, 1, pos, compute_logits, out_logits, 0);
}

// Batched 4-token prefill (2.5x-3x faster TTFT + automatically keeps MTP KV cache aligned!)
EXPORT void hydra7_prefill_tokens(void* h, const int32_t* tids, int n_toks, int start_pos, float* out_logits) {
    auto* eng = (Hydra7Engine*)h;
    int i = 0;
    while (i < n_toks) {
        int B = std::min(MAX_B, n_toks - i);
        bool is_last = (i + B == n_toks);
        std::vector<float> tmp_logits;
        float* ptr = nullptr;
        if (is_last && out_logits) {
            if (B == 1) ptr = out_logits;
            else { tmp_logits.resize((size_t)B * (size_t)eng->hdr.V); ptr = tmp_logits.data(); }
        }
        eng->forward_batch(tids + i, B, start_pos + i, is_last ? 1 : 0, ptr, 0);
        if (eng->mtp.loaded) {
            // Keep MTP KV cache aligned for every prefill position p < start_pos + n_toks - 1
            for (int u = 0; u < B; ++u) {
                int p = start_pos + i + u;
                if (i + u + 1 < n_toks) {
                    eng->run_mtp_step_internal(tids[i + u + 1], eng->d_res_hc, (size_t)u * 8192 * sizeof(float), p, false, nullptr);
                } else {
                    // Save final trunk res_hc for the first decode step's MTP draft!
                    eng->cl.EnqueueCopyBuffer(eng->q_comp, eng->d_res_hc, eng->mtp.d_last_trunk_hc,
                        (size_t)u * 8192 * sizeof(float), 0, 8192 * sizeof(float), 0, nullptr, nullptr);
                }
            }
            eng->cl.Finish(eng->q_comp);
        }
        if (is_last && out_logits && B > 1) {
            memcpy(out_logits, tmp_logits.data() + (size_t)(B - 1) * (size_t)eng->hdr.V, (size_t)eng->hdr.V * sizeof(float));
        }
        i += B;
    }
}

EXPORT int hydra7_mtp_draft(void* h, int32_t cur_tid, int mtp_start_pos, int n_draft, int32_t* out_drafts) {
    return ((Hydra7Engine*)h)->mtp_draft(cur_tid, mtp_start_pos, n_draft, out_drafts);
}

EXPORT void hydra7_verify_batch(void* h, const int32_t* tids, int B, int start_pos, float* out_logits_batch) {
    ((Hydra7Engine*)h)->forward_batch(tids, B, start_pos, 1, out_logits_batch, 1);
}

EXPORT void hydra7_commit_batch(void* h, int n_acc, int start_pos) {
    ((Hydra7Engine*)h)->commit_batch(n_acc, start_pos);
}

EXPORT void hydra7_get_stats(void* h, Hydra7Stats* out) {
    auto* eng = (Hydra7Engine*)h;
    eng->stats.vram_bytes = eng->total_vram_bytes; eng->stats.ram_bytes = eng->total_ram_bytes;
    *out = eng->stats;
}
EXPORT void hydra7_reset_stats(void* h) {
    auto* eng = (Hydra7Engine*)h;
    uint64_t vb = eng->stats.vram_bytes, rb = eng->stats.ram_bytes;
    memset(&eng->stats, 0, sizeof(Hydra7Stats));
    eng->stats.vram_bytes = vb; eng->stats.ram_bytes = rb;
}
EXPORT void hydra7_set_prefetch(void* h, int d1_k, int d2_k) {
    auto* eng = (Hydra7Engine*)h; eng->prefetch_d1 = d1_k; eng->prefetch_d2 = d2_k;
}
EXPORT int hydra7_save_hot_cache(void* h, const char* path) {
    auto* eng = (Hydra7Engine*)h;
    FILE* f = fopen(path, "wb"); if (!f) return 0;
    std::lock_guard<std::mutex> lk(eng->cache_mtx);
    fwrite(eng->exp_freq, sizeof(uint32_t), Hydra7Engine::N_EXPS_TOTAL, f);
    fclose(f); return Hydra7Engine::N_EXPS_TOTAL;
}
EXPORT int hydra7_prewarm_hot_cache(void* h, const char* path) {
    auto* eng = (Hydra7Engine*)h;
    FILE* f = fopen(path, "rb"); if (!f) return 0;
    uint32_t freqs[Hydra7Engine::N_EXPS_TOTAL];
    if (fread(freqs, sizeof(uint32_t), Hydra7Engine::N_EXPS_TOTAL, f) != Hydra7Engine::N_EXPS_TOTAL) { fclose(f); return 0; }
    fclose(f);
    int loaded = 0;
    uint8_t* tmp = (uint8_t*)_aligned_malloc((size_t)std::max(eng->pool_stride[0], eng->pool_stride[1]), 4096);
    HANDLE h_rd = eng->h_exp_io[0];
    for (int p = 0; p < 2; ++p) {
        std::vector<int> gids;
        for (int g = 0; g < Hydra7Engine::N_EXPS_TOTAL; ++g)
            if (eng->hdr.layer_pool[g >> 8] == p && freqs[g] > 0) gids.push_back(g);
        std::sort(gids.begin(), gids.end(), [&](int a, int b) { return freqs[a] > freqs[b]; });
        int n_v = std::min((int)gids.size(), eng->vram_cap[p]);
        int n_r = std::min((int)gids.size() - n_v, eng->ram_cap[p]);
        DWORD sz = (DWORD)eng->pool_stride[p];
        for (int i = 0; i < n_v + n_r; ++i) {
            int gid = gids[i];
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)eng->exp_file_offset(gid);
            SetFilePointerEx(h_rd, li, nullptr, FILE_BEGIN);
            DWORD got = 0;
            if (!ReadFile(h_rd, tmp, sz, &got, nullptr) || got != sz) continue;
            eng->exp_freq[gid] = freqs[gid]; eng->exp_ts[gid] = ++eng->global_tick;
            if (i < n_v) {
                eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->d_vram_pool[p], 1, (size_t)((uint64_t)i * sz), sz, tmp, 0, nullptr, nullptr);
                eng->vram_owner[p][i] = gid; eng->exp_tier[gid] = 1; eng->exp_slot[gid] = i;
            } else {
                int rs = i - n_v;
                memcpy(eng->h_ram_pool[p] + (uint64_t)rs * sz, tmp, sz);
                eng->ram_owner[p][rs] = gid; eng->exp_tier[gid] = 2; eng->exp_slot[gid] = rs;
            }
            loaded++;
        }
    }
    _aligned_free(tmp);
    return loaded;
}
