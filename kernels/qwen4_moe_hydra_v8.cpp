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
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hydra_v8_cb512.h"
#include "qwen4_hydra_opencl.h"
#include "qwen4_hydra_v8_opencl.h"

#define EXPORT extern "C" __declspec(dllexport)

// ============================================================================
// HYDRA v8 — Zero-SDK OpenCL RDNA1 + Zen 3 AVX2 VQ512 (4KB LUT, 2.18 bpw)
//            + Output-Rotated 50% Dynamic Sparse W_down + Aging 2Q Unified Cache
// ============================================================================
#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_ALLOC_HOST_PTR (1 << 4)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_MAP_READ (1 << 0)
#define CL_MAP_WRITE (1 << 1)
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_KERNEL_FUNCTION_NAME 0x1190
#define CL_EVENT_COMMAND_EXECUTION_STATUS 0x11D3
#define CL_COMPLETE 0
#define CL_QUEUE_PROFILING_ENABLE (1 << 1)
#define CL_PROFILING_COMMAND_START 0x1282
#define CL_PROFILING_COMMAND_END   0x1283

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
typedef void*  (__stdcall *pfn_clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_bitfield, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*);
typedef cl_int (__stdcall *pfn_clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*);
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
typedef cl_int (__stdcall *pfn_clGetEventProfilingInfo)(cl_event, cl_uint, size_t, void*, size_t*);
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
    pfn_clEnqueueMapBuffer EnqueueMapBuffer = nullptr;
    pfn_clEnqueueUnmapMemObject EnqueueUnmapMemObject = nullptr;
    pfn_clCreateProgramWithSource CreateProgramWithSource = nullptr;
    pfn_clBuildProgram BuildProgram = nullptr;
    pfn_clGetProgramBuildInfo GetProgramBuildInfo = nullptr;
    pfn_clCreateKernel CreateKernel = nullptr;
    pfn_clGetKernelInfo GetKernelInfo = nullptr;
    pfn_clSetKernelArg raw_SetKernelArg = nullptr;
    pfn_clEnqueueNDRangeKernel raw_EnqueueNDRangeKernel = nullptr;
    pfn_clFlush Flush = nullptr;
    pfn_clFinish Finish = nullptr;
    pfn_clWaitForEvents WaitForEvents = nullptr;
    pfn_clGetEventInfo GetEventInfo = nullptr;
    pfn_clGetEventProfilingInfo GetEventProfilingInfo = nullptr;
    pfn_clReleaseEvent ReleaseEvent = nullptr;
    pfn_clReleaseMemObject ReleaseMemObject = nullptr;
    pfn_clReleaseKernel ReleaseKernel = nullptr;
    pfn_clReleaseProgram ReleaseProgram = nullptr;
    pfn_clReleaseCommandQueue ReleaseCommandQueue = nullptr;
    pfn_clReleaseContext ReleaseContext = nullptr;
    std::atomic<int> err_count{0};
    bool hw_prof = false;
    struct ProfEv { cl_event ev; const char* name; };
    std::vector<ProfEv> prof_evs;
    void record_ev(cl_kernel k, cl_event ev) {
        if (!ev) return;
        static thread_local std::unordered_map<cl_kernel, std::string> knames;
        auto it = knames.find(k);
        if (it == knames.end()) {
            char kn[64] = {}; if (GetKernelInfo) GetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof(kn), kn, nullptr);
            it = knames.emplace(k, std::string(kn)).first;
        }
        prof_evs.push_back({ev, it->second.c_str()});
    }
    void dump_prof(const char* tag) {
        if (!hw_prof || prof_evs.empty()) return;
        std::unordered_map<std::string, std::pair<double, int>> agg;
        double tot = 0.0;
        for (auto& pe : prof_evs) {
            cl_ulong t0 = 0, t1 = 0;
            GetEventProfilingInfo(pe.ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
            GetEventProfilingInfo(pe.ev, CL_PROFILING_COMMAND_END,   sizeof(t1), &t1, nullptr);
            double ms = (t1 > t0) ? (double)(t1 - t0) * 1e-6 : 0.0;
            agg[pe.name].first += ms; agg[pe.name].second += 1; tot += ms;
            ReleaseEvent(pe.ev);
        }
        prof_evs.clear();
        std::vector<std::pair<double, std::string>> rows;
        for (auto& kv : agg) rows.push_back({kv.second.first, kv.first});
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b){ return a.first > b.first; });
        fprintf(stderr, "\n=== [HW_PROF %s] PURE GPU EXEC = %.2f ms ===\n", tag, tot);
        for (auto& r : rows) {
            auto& st = agg[r.second];
            fprintf(stderr, "  %-30s %6.2f ms (%3d calls, %5.1f us/call)\n", r.second.c_str(), st.first, st.second, st.first*1000.0/st.second);
        }
    }

    cl_int SetKernelArg(cl_kernel k, cl_uint idx, size_t sz, const void* val) {
        cl_int r = raw_SetKernelArg(k, idx, sz, val);
        if (r != CL_SUCCESS && err_count.fetch_add(1) < 20) {
            char kn[64] = {}; if (GetKernelInfo) GetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof(kn), kn, nullptr);
            fprintf(stderr, "[CL_ERR] SetKernelArg(%s, arg=%u) -> %d\n", kn, idx, r);
        }
        return r;
    }
    cl_int EnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint wd, const size_t* go, const size_t* gs, const size_t* ls, cl_uint nw, const cl_event* wl, cl_event* ev) {
        cl_event pev = nullptr;
        cl_event* out_ev = (hw_prof && !ev) ? &pev : ev;
        cl_int r = raw_EnqueueNDRangeKernel(q, k, wd, go, gs, ls, nw, wl, out_ev);
        if (hw_prof && !ev && pev) record_ev(k, pev);
        if (r != CL_SUCCESS && err_count.fetch_add(1) < 20) {
            char kn[64] = {}; if (GetKernelInfo) GetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof(kn), kn, nullptr);
            fprintf(stderr, "[CL_ERR] EnqueueNDRange(%s, g=%zu, l=%zu) -> %d\n", kn, gs ? *gs : 0, ls ? *ls : 0, r);
        }
        return r;
    }

    bool init() {
        mod = LoadLibraryA("OpenCL.dll");
        if (!mod) return false;
#define LOAD_CL(x) x = (pfn_cl##x)GetProcAddress(mod, "cl" #x); if (!x) return false
        LOAD_CL(GetPlatformIDs); LOAD_CL(GetDeviceIDs); LOAD_CL(GetDeviceInfo);
        LOAD_CL(CreateContext); LOAD_CL(CreateCommandQueue); LOAD_CL(CreateBuffer);
        LOAD_CL(EnqueueWriteBuffer); LOAD_CL(EnqueueReadBuffer); LOAD_CL(EnqueueCopyBuffer);
        LOAD_CL(EnqueueMapBuffer); LOAD_CL(EnqueueUnmapMemObject);
        LOAD_CL(CreateProgramWithSource); LOAD_CL(BuildProgram); LOAD_CL(GetProgramBuildInfo);
        LOAD_CL(CreateKernel); LOAD_CL(GetKernelInfo);
        raw_SetKernelArg = (pfn_clSetKernelArg)GetProcAddress(mod, "clSetKernelArg"); if (!raw_SetKernelArg) return false;
        raw_EnqueueNDRangeKernel = (pfn_clEnqueueNDRangeKernel)GetProcAddress(mod, "clEnqueueNDRangeKernel"); if (!raw_EnqueueNDRangeKernel) return false;
        LOAD_CL(Flush); LOAD_CL(Finish); LOAD_CL(WaitForEvents); LOAD_CL(GetEventInfo); LOAD_CL(GetEventProfilingInfo);
        LOAD_CL(ReleaseEvent); LOAD_CL(ReleaseMemObject); LOAD_CL(ReleaseKernel);
        LOAD_CL(ReleaseProgram); LOAD_CL(ReleaseCommandQueue); LOAD_CL(ReleaseContext);
#undef LOAD_CL
        return true;
    }
};

// ============================================================================
// Zen 3 AVX2 Primitives: FWHT(2048), Sign8+VQ512 VPMADDUBSW, Sparse Down-Proj
// ============================================================================
static inline float f16_to_f32_hw(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
static inline uint16_t f32_to_f16_hw(float f) {
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}
static inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd_u32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd_u64(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }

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
    const __m256 inv = _mm256_set1_ps(0.02209708691207961f);
    for (int i = 0; i < 2048; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
}

struct alignas(32) BlockQ8Rot {
    float  d_div32; // (amax / 127.0f) * (1.0f / 32.0f) -> folds CB512's 1/32 factor for FREE!
    int8_t qs[256];
};

static inline void rotate_and_quantize_q8_2048(const float* x_in, BlockQ8Rot y[8]) {
    alignas(32) float xr[2048];
    for (int i = 0; i < 2048; ++i) xr[i] = x_in[i] * (float)HYDRA_V8_HSIGNS_2048[i];
    fwht_2048_avx2(xr);
    for (int b = 0; b < 8; ++b) {
        const float* xp = xr + (b << 8);
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) { float av = fabsf(xp[i]); if (av > amax) amax = av; }
        if (amax == 0.0f) { y[b].d_div32 = 0.0f; memset(y[b].qs, 0, 256); continue; }
        const float iscale = 127.0f / amax;
        y[b].d_div32 = (amax / 127.0f) * (1.0f / 32.0f);
        for (int i = 0; i < 256; ++i) {
            int v = std::max(-127, std::min(127, (int)lrintf(xp[i] * iscale)));
            y[b].qs[i] = (int8_t)v;
        }
    }
}

// Expand 32 packed sign bits (bit==1 => negative) into 32 int8 lanes: -1 (neg) or +1 (pos)
static inline __m256i expand_sign32_pm1(uint32_t s32) {
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitm = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)s32), shuf);
    __m256i is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(b, bitm), bitm);
    return _mm256_or_si256(is_neg, _mm256_set1_epi8(1));
}

// Load 4 x 8D magnitude vectors from L1-resident 4 KB HYDRA_V8_CB512 using direct XMM loads (ZERO GPR->XMM stalls!)
static inline __m256i load_cb512_x4(const uint8_t* idx_lo4, uint32_t hi4) {
    int i0 = (int)idx_lo4[0] | (int)((hi4 & 1u) << 8);
    int i1 = (int)idx_lo4[1] | (int)((hi4 & 2u) << 7);
    int i2 = (int)idx_lo4[2] | (int)((hi4 & 4u) << 6);
    int i3 = (int)idx_lo4[3] | (int)((hi4 & 8u) << 5);
    __m128i lo = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i*)HYDRA_V8_CB512[i0]),
        _mm_loadl_epi64((const __m128i*)HYDRA_V8_CB512[i1]));
    __m128i hi = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i*)HYDRA_V8_CB512[i2]),
        _mm_loadl_epi64((const __m128i*)HYDRA_V8_CB512[i3]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Fused Multi-Token AVX2 VPMADDUBSW for Sign8+VQ512 (1 row = 8 x 70 B = 560 B)
static inline void dot_v8_q8_avx2_multi(const uint8_t* row560, const BlockQ8Rot* const* ys, int M_tok, float* out) {
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < 8; ++b) {
        const uint8_t* bp = row560 + b * 70;
        const float d_w = f16_to_f32_hw(rd_u16(bp));
        const uint8_t* signs  = bp + 2;
        const uint8_t* idx_lo = bp + 34;
        const uint32_t hi32   = rd_u32(bp + 66);

        __m256i acc[4];
        for (int m = 0; m < M_tok; ++m) acc[m] = _mm256_setzero_si256();

        for (int g4 = 0; g4 < 8; ++g4) {
            __m256i mag = load_cb512_x4(idx_lo + g4 * 4, (hi32 >> (g4 * 4)) & 0xFu);
            __m256i sgn = expand_sign32_pm1(rd_u32(signs + g4 * 4));
            int xoff = g4 * 32;
            for (int m = 0; m < M_tok; ++m) {
                __m256i x = _mm256_load_si256((const __m256i*)(ys[m][b].qs + xoff));
                __m256i sx = _mm256_sign_epi8(x, sgn);
                acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(_mm256_maddubs_epi16(mag, sx), ones));
            }
        }
        for (int m = 0; m < M_tok; ++m) {
            sumf[m] += (d_w * ys[m][b].d_div32) * (float)hsum256_epi32(acc[m]);
        }
    }
    for (int m = 0; m < M_tok; ++m) out[m] = sumf[m];
}

// Coalesced Multi-Token Sparse Output-Rotated W_down: decodes bp70 ONCE for all active tokens m=0..M_tok-1!
static inline void accum_v8_down_block_avx2_multi(
    const uint8_t* bp70, const float* hv_div32s, float* const* y_blks, int M_tok)
{
    const float d_w = f16_to_f32_hw(rd_u16(bp70));
    __m256 vsc[4];
    for (int m = 0; m < M_tok; ++m) vsc[m] = _mm256_set1_ps(hv_div32s[m] * d_w);
    const uint8_t* signs  = bp70 + 2;
    const uint8_t* idx_lo = bp70 + 34;
    const uint32_t hi32   = rd_u32(bp70 + 66);

    for (int g4 = 0; g4 < 8; ++g4) {
        __m256i mag = load_cb512_x4(idx_lo + g4 * 4, (hi32 >> (g4 * 4)) & 0xFu);
        __m256i sgn = expand_sign32_pm1(rd_u32(signs + g4 * 4));
        __m256i wi8 = _mm256_sign_epi8(mag, sgn);
        __m128i lo16 = _mm256_castsi256_si128(wi8);
        __m128i hi16 = _mm256_extracti128_si256(wi8, 1);

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8)));

        int off = g4 * 32;
        for (int m = 0; m < M_tok; ++m) {
            float* yp = y_blks[m] + off;
            __m256 sc = vsc[m];
            _mm256_store_ps(yp +  0, _mm256_fmadd_ps(sc, f0, _mm256_load_ps(yp +  0)));
            _mm256_store_ps(yp +  8, _mm256_fmadd_ps(sc, f1, _mm256_load_ps(yp +  8)));
            _mm256_store_ps(yp + 16, _mm256_fmadd_ps(sc, f2, _mm256_load_ps(yp + 16)));
            _mm256_store_ps(yp + 24, _mm256_fmadd_ps(sc, f3, _mm256_load_ps(yp + 24)));
        }
    }
}

// ============================================================================
// HYDRA v12 (3.25 bpw = Sign8+VQ512 + 1-Bit Residual Sign, 104 B/block, 832 B/row)
// ============================================================================
static inline void dot_v12_q8_avx2_multi(const uint8_t* row832, const BlockQ8Rot* const* ys, int M_tok, float* out) {
    const __m256i ones    = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < 8; ++b) {
        const uint8_t* bp = row832 + b * 104;
        const float d_w = f16_to_f32_hw(rd_u16(bp));
        const float r_w = f16_to_f32_hw(rd_u16(bp + 2)) * 32.0f;
        const uint8_t* signs     = bp + 4;
        const uint8_t* idx_lo    = bp + 36;
        const uint32_t hi32      = rd_u32(bp + 68);
        const uint8_t* res_signs = bp + 72;

        __m256i acc[4], racc[4];
        for (int m = 0; m < M_tok; ++m) { acc[m] = _mm256_setzero_si256(); racc[m] = _mm256_setzero_si256(); }

        for (int g4 = 0; g4 < 8; ++g4) {
            __m256i mag  = load_cb512_x4(idx_lo + g4 * 4, (hi32 >> (g4 * 4)) & 0xFu);
            __m256i sgn  = expand_sign32_pm1(rd_u32(signs + g4 * 4));
            __m256i rsgn = expand_sign32_pm1(rd_u32(res_signs + g4 * 4));
            int xoff = g4 * 32;
            for (int m = 0; m < M_tok; ++m) {
                __m256i x  = _mm256_load_si256((const __m256i*)(ys[m][b].qs + xoff));
                __m256i sx = _mm256_sign_epi8(x, sgn);
                __m256i rx = _mm256_sign_epi8(x, rsgn);
                acc[m]  = _mm256_add_epi32(acc[m],  _mm256_madd_epi16(_mm256_maddubs_epi16(mag, sx), ones));
                racc[m] = _mm256_add_epi32(racc[m], _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, rx), ones));
            }
        }
        for (int m = 0; m < M_tok; ++m) {
            sumf[m] += ys[m][b].d_div32 * (d_w * (float)hsum256_epi32(acc[m]) + r_w * (float)hsum256_epi32(racc[m]));
        }
    }
    for (int m = 0; m < M_tok; ++m) out[m] = sumf[m];
}

static inline void accum_v12_down_block_avx2_multi(
    const uint8_t* bp104, const float* hv_div32s, float* const* y_blks, int M_tok)
{
    const __m256 vd = _mm256_set1_ps(f16_to_f32_hw(rd_u16(bp104)) * (1.0f / 32.0f));
    const __m256 vr = _mm256_set1_ps(f16_to_f32_hw(rd_u16(bp104 + 2)));
    __m256 vhv[4];
    for (int m = 0; m < M_tok; ++m) vhv[m] = _mm256_set1_ps(hv_div32s[m] * 32.0f);
    const uint8_t* signs     = bp104 + 4;
    const uint8_t* idx_lo    = bp104 + 36;
    const uint32_t hi32      = rd_u32(bp104 + 68);
    const uint8_t* res_signs = bp104 + 72;

    for (int g4 = 0; g4 < 8; ++g4) {
        __m256i mag  = load_cb512_x4(idx_lo + g4 * 4, (hi32 >> (g4 * 4)) & 0xFu);
        __m256i sgn  = expand_sign32_pm1(rd_u32(signs + g4 * 4));
        __m256i wi8  = _mm256_sign_epi8(mag, sgn);
        __m256i rsgn = expand_sign32_pm1(rd_u32(res_signs + g4 * 4));

        __m128i lo16  = _mm256_castsi256_si128(wi8);
        __m128i hi16  = _mm256_extracti128_si256(wi8, 1);
        __m128i rlo16 = _mm256_castsi256_si128(rsgn);
        __m128i rhi16 = _mm256_extracti128_si256(rsgn, 1);

        __m256 f0 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)),                    _mm256_mul_ps(vr, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rlo16))));
        __m256 f1 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), _mm256_mul_ps(vr, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(rlo16, 8)))));
        __m256 f2 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)),                    _mm256_mul_ps(vr, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rhi16))));
        __m256 f3 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), _mm256_mul_ps(vr, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(rhi16, 8)))));

        int off = g4 * 32;
        for (int m = 0; m < M_tok; ++m) {
            float* yp = y_blks[m] + off;
            __m256 sc = vhv[m];
            _mm256_store_ps(yp +  0, _mm256_fmadd_ps(sc, f0, _mm256_load_ps(yp +  0)));
            _mm256_store_ps(yp +  8, _mm256_fmadd_ps(sc, f1, _mm256_load_ps(yp +  8)));
            _mm256_store_ps(yp + 16, _mm256_fmadd_ps(sc, f2, _mm256_load_ps(yp + 16)));
            _mm256_store_ps(yp + 24, _mm256_fmadd_ps(sc, f3, _mm256_load_ps(yp + 24)));
        }
    }
}

// Lock-Free Hybrid Spin-Wait 8-Core Thread Pool (0.3 us wake latency across all 40 layers, 0% idle CPU!)
struct SpinPool {
    int n_threads = 8;
    std::thread workers[15];
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done_cnt{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    std::mutex sleep_mtx;
    std::condition_variable sleep_cv;
    std::function<void(int tid, int nt)> task;

    void start(int nt) {
        n_threads = std::max(1, std::min(16, nt));
        for (int t = 1; t < n_threads; ++t) {
            workers[t - 1] = std::thread([this, t]() {
                uint64_t my_ep = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t cur = epoch.load(std::memory_order_acquire);
                    if (cur == my_ep) {
                        bool woke = false;
                        for (int sp = 0; sp < 400; ++sp) {
                            _mm_pause();
                            cur = epoch.load(std::memory_order_acquire);
                            if (cur != my_ep || stop.load(std::memory_order_relaxed)) { woke = true; break; }
                        }
                        if (!woke) {
                            sleepers.fetch_add(1, std::memory_order_relaxed);
                            std::unique_lock<std::mutex> lk(sleep_mtx);
                            sleep_cv.wait(lk, [&]() { return stop.load(std::memory_order_relaxed) || epoch.load(std::memory_order_acquire) != my_ep; });
                            sleepers.fetch_sub(1, std::memory_order_relaxed);
                        }
                        if (stop.load(std::memory_order_relaxed)) break;
                        cur = epoch.load(std::memory_order_acquire);
                    }
                    my_ep = cur;
                    task(t, n_threads);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    template<typename Fn>
    void run(Fn&& fn) {
        if (n_threads <= 1) { fn(0, 1); return; }
        task = std::forward<Fn>(fn);
        done_cnt.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        if (sleepers.load(std::memory_order_relaxed) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
        task(0, n_threads);
        while (done_cnt.load(std::memory_order_acquire) < n_threads - 1) _mm_pause();
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(sleep_mtx); }
        sleep_cv.notify_all();
        for (int t = 1; t < n_threads; ++t) if (workers[t - 1].joinable()) workers[t - 1].join();
    }
};

// ============================================================================
// Binary Format Structures & HYDRA v8 Engine State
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

struct Q8SoA { cl_mem buf = nullptr; cl_ulong d_off = 0; bool is_q4 = false; };

static constexpr uint64_t V8_MAT_BYTES   = 286720ull;  // 512 * 8 * 70 B
static constexpr uint64_t V8_EXP_STRIDE  = 860160ull;  // 3 * 286720 B = 210 * 4096 B (exact!)
static constexpr uint64_t V12_MAT_BYTES  = 425984ull;  // 512 * 8 * 104 B = 104 * 4096 B (exact!)
static constexpr uint64_t V12_EXP_STRIDE = 1277952ull; // 3 * 425984 B = 312 * 4096 B (exact!)
static constexpr int NUM_IO_WORKERS = 4;
static constexpr int MAX_B = 4;
static constexpr int MAX_PB = 16;

struct LayerGPU {
    bool is_recr = false;
    Q8SoA  ple_key, ple_value;
    cl_mem ple_norm_key = nullptr, ple_norm_query = nullptr, ple_norm_conv = nullptr, ple_conv1d = nullptr;
    cl_mem hc_attn_norm = nullptr;
    Q8SoA  hc_attn_down_inject, hc_attn_up;
    Q8SoA  attn_qkv_gate, ssm_beta_alpha, ssm_out;
    cl_mem ssm_dt = nullptr, ssm_a = nullptr, ssm_conv1d = nullptr, ssm_norm = nullptr;
    cl_mem d_conv_state = nullptr, d_conv_snaps = nullptr;
    cl_mem d_ssm_state = nullptr, d_ssm_bak = nullptr;
    cl_mem d_conv_out_bak = nullptr, d_ba_bak = nullptr;
    Q8SoA  attn_q, attn_k, attn_v, attn_output;
    cl_mem attn_q_norm = nullptr, attn_k_norm = nullptr;
    cl_mem d_k_cache = nullptr, d_v_cache = nullptr;
    cl_mem hc_ffn_norm = nullptr;
    Q8SoA  hc_ffn_down_inject, hc_ffn_up;
    Q8SoA  shexp_gate, shexp_up, shexp_down;
    cl_mem shexp_gate_inp = nullptr;
    Q8SoA  router_q8;
    cl_mem d_slot_table = nullptr; // [256] int32 in VRAM (-1 if not T1, else vram_slot)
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
    Q8SoA  router_q8;
    std::vector<float>   router_host;
    std::vector<uint8_t> exps_v8_ram; // 256 V8 experts = 210 MiB (saves 606 MiB RAM!)
    cl_mem d_eh_in = nullptr, d_mtp_hc = nullptr, d_last_trunk_hc = nullptr;
    cl_mem d_argmax_val = nullptr, d_argmax_val2 = nullptr, d_argmax_idx = nullptr, d_argmax_out = nullptr;
};

struct Hydra8Engine {
    CoreHeader hdr{};
    int max_ctx = 2048, threads = 8, prefetch_d1 = 0, prefetch_d2 = 0;
    int sparse_k = 256; // 50% dynamic neuron skipping on W_down (default 256/512; set 512 for dense!)
    float tail_thresh = 0.0f; // Tier-Aware Entropy-Gated Pruning: drop T2/T3 tail (k>=4) if w_k < tail_thresh
    int zero_sync = 0; // HYDRA v11: Prefill-Adaptive Zero-Sync 40-Layer GPU Stream!
    int last_batch_B = 1;
    uint64_t decode_steps = 0;

    CLApi cl;
    cl_device_id device = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q_comp = nullptr, q_dma = nullptr;
    cl_program prog = nullptr;

    cl_kernel k_gemm_q8_b = nullptr, k_gemm_q8_b_lds = nullptr;
    cl_kernel k_gemm_q4_b = nullptr, k_gemm_q4_b_lds = nullptr, k_gemm_q4_1wg = nullptr, k_hc_up_fused = nullptr;
    cl_kernel k_gemm_q4_p = nullptr, k_gemm_q8_p = nullptr, k_hc_up_fused_p = nullptr, k_ple_conv_p = nullptr, k_gdn_conv_p = nullptr;
    cl_mem d_t1_cur_rot = nullptr, d_t1_moe_tmp = nullptr, d_t1_rlog = nullptr;
    int prefill_b = 16;
    cl_kernel k_gemv_f32_b = nullptr, k_lora_add_b = nullptr, k_argm1 = nullptr, k_argm2 = nullptr;
    cl_kernel k_router_gemv = nullptr, k_router_build = nullptr;
    cl_kernel k_fwht_b = nullptr, k_fwht_unrot_sum = nullptr, k_v8_gu = nullptr, k_v8_topk = nullptr, k_v8_down = nullptr;
    cl_kernel k_hc_init_b = nullptr, k_hc_norm_b = nullptr, k_hc_pack_lo = nullptr, k_hc_gm_b = nullptr, k_hc_comb_b = nullptr;
    cl_kernel k_mtp_prep = nullptr;
    cl_kernel k_ple_gv_b = nullptr, k_ple_conv_b = nullptr;
    cl_kernel k_gdn_conv_b = nullptr, k_gdn_l2_b = nullptr, k_gdn_step_b = nullptr, k_gdn_replay = nullptr;
    cl_kernel k_gqa_qk_b = nullptr, k_gqa_attn_b = nullptr, k_gqa_split1 = nullptr, k_gqa_split2 = nullptr;
    cl_kernel k_swiglu = nullptr, k_shexp_add_b = nullptr, k_vadd = nullptr, k_vzero = nullptr;

    std::vector<uint8_t> tok_embd_q8;
    Q8SoA  d_output, d_out_hc_down, d_out_hc_up;
    cl_mem d_out_hc_norm = nullptr, d_lora_a = nullptr, d_lora_b = nullptr;
    cl_mem d_cb512 = nullptr, d_hsigns = nullptr;
    float  lora_scale = 1.0f;
    int    lora_rank  = 8;

    LayerGPU layers[40];
    MtpBlock mtp;
    cl_mem d_ple_conv_hist = nullptr, d_ple_conv_snaps = nullptr;

    // Batched (MAX_B=4) GPU Scratch Buffers
    cl_mem d_emb = nullptr, d_res_hc = nullptr, d_xn = nullptr, d_lo_inj = nullptr, d_lo_pack = nullptr, d_hc_gate = nullptr;
    cl_mem d_cur = nullptr, d_cur_rot = nullptr, d_qkvz = nullptr, d_ba = nullptr, d_conv_out = nullptr, d_attn_mid = nullptr, d_block_out = nullptr;
    cl_mem d_q_full = nullptr, d_k_raw = nullptr, d_v_raw = nullptr, d_q_out = nullptr;
    cl_mem d_gqa_part_o = nullptr, d_gqa_part_ml = nullptr;
    bool   use_flash_gqa = true;
    cl_mem d_ple_emb = nullptr, d_ple_key = nullptr, d_ple_val = nullptr, d_ple_kn = nullptr, d_ple_qn = nullptr, d_ple_gated = nullptr;
    cl_mem d_moe_out = nullptr, d_moe_rot = nullptr, d_moe_rot_parts = nullptr, d_cpu_moe = nullptr, d_h_mid_batch = nullptr;
    cl_mem d_router_logits = nullptr, d_router_out = nullptr, d_t1_meta = nullptr, d_mtp_slots_neg1 = nullptr;
    cl_mem d_t1_act_idx = nullptr, d_t1_act_val = nullptr, d_t1_act_cnt = nullptr;
    cl_mem d_shexp_g = nullptr, d_shexp_u = nullptr, d_shexp_out = nullptr;
    cl_mem d_logits = nullptr, d_lora_mid = nullptr;

    // Lock-Free Spin-Wait 8-Core Zen 3 Pool (replaces MSVC OpenMP for 0.3 us layer wake!)
    SpinPool cpu_pool;

    int32_t h_t1_meta[416];
    int32_t h_router_out[96];
    std::atomic<int> cur_exec_layer{0};

    // Persistent 4-Thread PLE Worker Pool
    HANDLE h_ple_io[4];
    uint8_t* ple_io_bufs[4];
    std::thread ple_workers[4];
    std::mutex ple_mtx;
    std::condition_variable ple_cv_start, ple_cv_done;
    bool ple_stop = false;
    uint64_t ple_epoch = 0;
    int ple_done_cnt = 4, ple_batch_B = 1;
    int64_t ple_target_rows[MAX_PB * 16];
    alignas(32) float h_ple_emb_async[MAX_PB * 2048];
    std::vector<int32_t> tok_history;

    // UNIFIED SINGLE-POOL Exclusive 3-Tier Cache (auto-detects v8 860,160 B or v12 1,277,952 B!)
    bool     is_v12     = false;
    bool     kv_q84     = true;  // Q8-Key (544B/tok) + Q4-Val (288B/tok) -> 32K ctx in 3.09 GiB VRAM!
    size_t   k_tok_bytes = 544;
    size_t   v_tok_bytes = 288;
    uint64_t exp_stride = V8_EXP_STRIDE;
    uint64_t mat_bytes  = V8_MAT_BYTES;
    size_t   row_bytes  = 560;
    size_t   blk_bytes  = 70;
    int vram_cap = 760, ram_cap = 6600;
    cl_mem   d_vram_pool = nullptr;
    uint8_t* h_ram_pool  = nullptr;

    static constexpr int N_EXPS_TOTAL = 40 * 256;
    uint8_t  exp_tier[N_EXPS_TOTAL];
    int32_t  exp_slot[N_EXPS_TOTAL];
    uint32_t exp_freq[N_EXPS_TOTAL];
    uint64_t exp_ts[N_EXPS_TOTAL];
    std::vector<int32_t> vram_owner, ram_owner;
    uint64_t global_tick = 1;

    struct PendingDMA { bool active = false; cl_event ev = nullptr; int gid = -1, vslot = -1, rslot = -1; } pending_dma;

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
        if (err != CL_SUCCESS || !m) { fprintf(stderr, "[Hydra8] clCreateBuffer failed (%zu B, err=%d)\n", bytes, err); return nullptr; }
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
        return { alloc_gpu(tot_sz, soa.data()), (cl_ulong)d_off, false };
    }

    // On-the-fly Q8_0 -> 128B-aligned Split-SoA Q4_0 (frees +840 MiB VRAM + 2x faster GDDR6!)
    Q8SoA upload_q4_soa(const uint8_t* raw, uint32_t K, uint32_t M) {
        size_t n_blocks = (size_t)M * (size_t)(K / 32);
        size_t qs_bytes = (size_t)M * (size_t)(K / 2);
        size_t d_off    = ((qs_bytes + 127) / 128) * 128;
        size_t tot_sz   = ((d_off + n_blocks * 2 + 127) / 128) * 128;
        std::vector<uint8_t> soa(tot_sz, 0);
        uint8_t*  qdst = soa.data();
        uint16_t* ddst = (uint16_t*)(soa.data() + d_off);
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t b = 0; b < (int64_t)n_blocks; ++b) {
            const uint8_t* bp = raw + (size_t)b * 34;
            float d8 = f16_to_f32_hw(rd_u16(bp));
            const int8_t* qs = (const int8_t*)(bp + 2);
            int amax = 0;
            for (int i = 0; i < 32; ++i) { int av = std::abs((int)qs[i]); if (av > amax) amax = av; }
            float d4 = (amax > 0) ? (d8 * (float)amax / 7.0f) : 0.0f;
            float inv = (amax > 0) ? (7.0f / (float)amax) : 0.0f;
            ddst[b] = f32_to_f16_hw(d4);
            uint8_t* out = qdst + (size_t)b * 16;
            for (int j = 0; j < 16; ++j) {
                int lo = std::max(0, std::min(15, (int)lrintf((float)qs[j] * inv) + 8));
                int hi = std::max(0, std::min(15, (int)lrintf((float)qs[j + 16] * inv) + 8));
                out[j] = (uint8_t)(lo | (hi << 4));
            }
        }
        return { alloc_gpu(tot_sz, soa.data()), (cl_ulong)d_off, true };
    }

    // Quantize F32 router [M=256, K=2048] -> Split-SoA Q8_0 (21.25 MiB total for all 40 layers!)
    Q8SoA upload_f32_as_q8_soa(const float* src, uint32_t K, uint32_t M) {
        size_t n_blocks = (size_t)M * (size_t)(K / 32);
        size_t qs_bytes = (size_t)M * (size_t)K;
        size_t d_off    = ((qs_bytes + 127) / 128) * 128;
        size_t tot_sz   = ((d_off + n_blocks * 2 + 127) / 128) * 128;
        std::vector<uint8_t> soa(tot_sz, 0);
        int8_t*   qdst = (int8_t*)soa.data();
        uint16_t* ddst = (uint16_t*)(soa.data() + d_off);
        for (size_t b = 0; b < n_blocks; ++b) {
            const float* xp = src + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { float av = fabsf(xp[i]); if (av > amax) amax = av; }
            float d = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            ddst[b] = f32_to_f16_hw(d);
            int8_t* out = qdst + b * 32;
            for (int i = 0; i < 32; ++i) out[i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(xp[i] * inv)));
        }
        return { alloc_gpu(tot_sz, soa.data()), (cl_ulong)d_off, false };
    }

    inline uint64_t exp_file_offset(int gid) const { return (uint64_t)gid * exp_stride; }

    int alloc_ram_slot_locked(int avoid_layer) {
        int best = -1;
        uint64_t best_score = UINT64_MAX;
        int cur_l = cur_exec_layer.load(std::memory_order_relaxed);
        for (int s = 0; s < ram_cap; ++s) {
            int owner = ram_owner[s];
            if (owner < 0) return s;
            if (pending_dma.active && pending_dma.rslot == s) continue;
            if (exp_inflight[owner]) continue;
            int ol = owner >> 8;
            if (avoid_layer >= 0 && (ol == avoid_layer || ol == cur_l || ol == cur_l + 1)) continue;
            uint64_t score = ((uint64_t)exp_freq[owner] << 32) | (exp_ts[owner] & 0xFFFFFFFFull);
            if (score < best_score) { best_score = score; best = s; }
        }
        if (best < 0) best = 0;
        int old_gid = ram_owner[best];
        if (old_gid >= 0) { exp_tier[old_gid] = 0; exp_slot[old_gid] = -1; ram_owner[best] = -1; }
        return best;
    }

    void sync_all_slot_tables_gpu() {
        int32_t tbl[256];
        for (int l = 0; l < hdr.L; ++l) {
            for (int e = 0; e < 256; ++e) {
                int gid = l * 256 + e;
                tbl[e] = (exp_tier[gid] == 1) ? exp_slot[gid] : -1;
            }
            cl.EnqueueWriteBuffer(q_comp, layers[l].d_slot_table, 1, 0, sizeof(tbl), tbl, 0, nullptr, nullptr);
        }
        cl.Finish(q_comp);
    }

    void poll_dma_locked() {
        if (!pending_dma.active) return;
        cl_int status = -1;
        cl.GetEventInfo(pending_dma.ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr);
        if (status == CL_COMPLETE) {
            cl.ReleaseEvent(pending_dma.ev);
            int gid = pending_dma.gid, vs = pending_dma.vslot, rs = pending_dma.rslot;
            int old_v = vram_owner[vs];
            if (old_v >= 0 && old_v != gid) {
                exp_tier[old_v] = 0; exp_slot[old_v] = -1;
                int32_t neg1 = -1;
                cl.EnqueueWriteBuffer(q_comp, layers[old_v >> 8].d_slot_table, 1, (size_t)(old_v & 255) * 4, 4, &neg1, 0, nullptr, nullptr);
            }
            if (rs >= 0 && ram_owner[rs] == gid) ram_owner[rs] = -1;
            vram_owner[vs] = gid; exp_tier[gid] = 1; exp_slot[gid] = vs;
            int32_t vs32 = vs;
            cl.EnqueueWriteBuffer(q_comp, layers[gid >> 8].d_slot_table, 1, (size_t)(gid & 255) * 4, 4, &vs32, 0, nullptr, nullptr);
            stats.promotions++;
            pending_dma.active = false; pending_dma.ev = nullptr;
        }
    }

    void maybe_promote_async_locked(int gid) {
        poll_dma_locked();
        if (pending_dma.active || exp_tier[gid] != 2 || vram_cap <= 0) return;
        int best = -1; uint32_t min_f = UINT32_MAX; uint64_t min_t = UINT64_MAX;
        for (int s = 0; s < vram_cap; ++s) {
            int o = vram_owner[s];
            if (o < 0) { best = s; min_f = 0; break; }
            if (exp_freq[o] < min_f || (exp_freq[o] == min_f && exp_ts[o] < min_t)) { min_f = exp_freq[o]; min_t = exp_ts[o]; best = s; }
        }
        if (best < 0 || (vram_owner[best] >= 0 && exp_freq[gid] <= min_f + 2)) return;
        int rs = exp_slot[gid];
        cl_event ev = nullptr;
        if (cl.EnqueueWriteBuffer(q_dma, d_vram_pool, 0, (size_t)((uint64_t)best * exp_stride),
                (size_t)exp_stride, h_ram_pool + (uint64_t)rs * exp_stride, 0, nullptr, &ev) == CL_SUCCESS && ev) {
            cl.Flush(q_dma);
            pending_dma = {true, ev, gid, best, rs};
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
                my_epoch = ple_epoch; cur_B = ple_batch_B;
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
        uint8_t* tmp_buf = (uint8_t*)_aligned_malloc((size_t)exp_stride, 4096);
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
            DWORD sz = (DWORD)exp_stride;
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)exp_file_offset(gid);
            SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
            DWORD got = 0; ReadFile(h, tmp_buf, sz, &got, nullptr);
            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                if (exp_tier[gid] == 0 && got == sz) {
                    int rs = alloc_ram_slot_locked(gid >> 8);
                    memcpy(h_ram_pool + (uint64_t)rs * exp_stride, tmp_buf, sz);
                    ram_owner[rs] = gid; exp_tier[gid] = 2; exp_slot[gid] = rs; exp_ts[gid] = ++global_tick;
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

    void run_gemm_q8(const Q8SoA& W, cl_mem X, cl_mem Y, int M, int K, int B, float scale = 1.0f, int add = 0) {
        if (W.is_q4) {
            if (B > MAX_B) {
                cl.SetKernelArg(k_gemm_q4_p, 0, sizeof(cl_mem), &W.buf);
                cl.SetKernelArg(k_gemm_q4_p, 1, sizeof(cl_ulong), &W.d_off);
                cl.SetKernelArg(k_gemm_q4_p, 2, sizeof(cl_mem), &X);
                cl.SetKernelArg(k_gemm_q4_p, 3, sizeof(cl_mem), &Y);
                cl.SetKernelArg(k_gemm_q4_p, 4, sizeof(int), &M);
                cl.SetKernelArg(k_gemm_q4_p, 5, sizeof(int), &K);
                cl.SetKernelArg(k_gemm_q4_p, 6, sizeof(int), &B);
                cl.SetKernelArg(k_gemm_q4_p, 7, sizeof(float), &scale);
                cl.SetKernelArg(k_gemm_q4_p, 8, sizeof(int), &add);
                size_t lsz = 256, gsz = ((size_t)(M + 7) / 8) * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_gemm_q4_p, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                return;
            }
            if (M <= 512 && K >= 2048) {
                cl.SetKernelArg(k_gemm_q4_1wg, 0, sizeof(cl_mem), &W.buf);
                cl.SetKernelArg(k_gemm_q4_1wg, 1, sizeof(cl_ulong), &W.d_off);
                cl.SetKernelArg(k_gemm_q4_1wg, 2, sizeof(cl_mem), &X);
                cl.SetKernelArg(k_gemm_q4_1wg, 3, sizeof(cl_mem), &Y);
                cl.SetKernelArg(k_gemm_q4_1wg, 4, sizeof(int), &M);
                cl.SetKernelArg(k_gemm_q4_1wg, 5, sizeof(int), &K);
                cl.SetKernelArg(k_gemm_q4_1wg, 6, sizeof(int), &B);
                cl.SetKernelArg(k_gemm_q4_1wg, 7, sizeof(float), &scale);
                cl.SetKernelArg(k_gemm_q4_1wg, 8, sizeof(int), &add);
                size_t lsz = 256, gsz = (size_t)M * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_gemm_q4_1wg, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                return;
            }
            if (M > 512) {
                int tile_k = (K > 2048 && B > 2) ? 2048 : K;
                if (B * tile_k <= 8192) {
                    cl.SetKernelArg(k_gemm_q4_b_lds, 0, sizeof(cl_mem), &W.buf);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 1, sizeof(cl_ulong), &W.d_off);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 2, sizeof(cl_mem), &X);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 3, sizeof(cl_mem), &Y);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 4, sizeof(int), &M);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 5, sizeof(int), &K);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 6, sizeof(int), &B);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 7, sizeof(float), &scale);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 8, sizeof(int), &add);
                    cl.SetKernelArg(k_gemm_q4_b_lds, 9, (size_t)(B * tile_k) * sizeof(float), nullptr);
                    size_t lsz = 256, gsz = ((size_t)(M + 15) / 16) * 256;
                    cl.EnqueueNDRangeKernel(q_comp, k_gemm_q4_b_lds, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
                    return;
                }
            }
            cl.SetKernelArg(k_gemm_q4_b, 0, sizeof(cl_mem), &W.buf);
            cl.SetKernelArg(k_gemm_q4_b, 1, sizeof(cl_ulong), &W.d_off);
            cl.SetKernelArg(k_gemm_q4_b, 2, sizeof(cl_mem), &X);
            cl.SetKernelArg(k_gemm_q4_b, 3, sizeof(cl_mem), &Y);
            cl.SetKernelArg(k_gemm_q4_b, 4, sizeof(int), &M);
            cl.SetKernelArg(k_gemm_q4_b, 5, sizeof(int), &K);
            cl.SetKernelArg(k_gemm_q4_b, 6, sizeof(int), &B);
            cl.SetKernelArg(k_gemm_q4_b, 7, sizeof(float), &scale);
            cl.SetKernelArg(k_gemm_q4_b, 8, sizeof(int), &add);
            size_t lsz = 128, gsz = ((size_t)(M + 3) / 4) * 128;
            cl.EnqueueNDRangeKernel(q_comp, k_gemm_q4_b, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            return;
        }
        if (B > MAX_B) {
            cl.SetKernelArg(k_gemm_q8_p, 0, sizeof(cl_mem), &W.buf);
            cl.SetKernelArg(k_gemm_q8_p, 1, sizeof(cl_ulong), &W.d_off);
            cl.SetKernelArg(k_gemm_q8_p, 2, sizeof(cl_mem), &X);
            cl.SetKernelArg(k_gemm_q8_p, 3, sizeof(cl_mem), &Y);
            cl.SetKernelArg(k_gemm_q8_p, 4, sizeof(int), &M);
            cl.SetKernelArg(k_gemm_q8_p, 5, sizeof(int), &K);
            cl.SetKernelArg(k_gemm_q8_p, 6, sizeof(int), &B);
            cl.SetKernelArg(k_gemm_q8_p, 7, sizeof(float), &scale);
            cl.SetKernelArg(k_gemm_q8_p, 8, sizeof(int), &add);
            size_t lsz = 256, gsz = ((size_t)(M + 7) / 8) * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_gemm_q8_p, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
            return;
        }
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
        int D = 2048; float eps = 1e-6f; size_t lsz = 256;
        size_t g_norm = (size_t)(B * 4) * 256;
        cl.SetKernelArg(k_hc_norm_b, 0, sizeof(cl_mem), &res_buf);
        cl.SetKernelArg(k_hc_norm_b, 1, sizeof(cl_mem), &w_norm);
        cl.SetKernelArg(k_hc_norm_b, 2, sizeof(cl_mem), &d_xn);
        cl.SetKernelArg(k_hc_norm_b, 3, sizeof(int), &D);
        cl.SetKernelArg(k_hc_norm_b, 4, sizeof(float), &eps);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_norm_b, 1, nullptr, &g_norm, &lsz, 0, nullptr, nullptr);

        run_gemm_q8(w_down_inj, d_xn, d_lo_inj, down_M, 8192, B, 0.25f, 0);

        if (w_up.is_q4) {
            cl_kernel ku = (B > MAX_B) ? k_hc_up_fused_p : k_hc_up_fused;
            size_t g_fu = (2048 / 8) * 256;
            cl.SetKernelArg(ku, 0, sizeof(cl_mem), &w_up.buf);
            cl.SetKernelArg(ku, 1, sizeof(cl_ulong), &w_up.d_off);
            cl.SetKernelArg(ku, 2, sizeof(cl_mem), &d_lo_inj);
            cl.SetKernelArg(ku, 3, sizeof(cl_mem), &d_xn);
            cl.SetKernelArg(ku, 4, sizeof(cl_mem), &out_mixed);
            cl.SetKernelArg(ku, 5, sizeof(int), &down_M);
            cl.SetKernelArg(ku, 6, sizeof(int), &B);
            cl.EnqueueNDRangeKernel(q_comp, ku, 1, nullptr, &g_fu, &lsz, 0, nullptr, nullptr);
            return;
        }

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

    // Prefill-Adaptive T1 Promotion: promotes recently activated T2 experts from the user's prompt into T1 VRAM (~15 ms)!
    int adapt_t1_after_prefill(uint64_t since_tick, int max_promos = 128) {
        if (vram_cap <= 0 || max_promos <= 0) return 0;
        std::vector<int> cands;
        {
            std::lock_guard<std::mutex> lk(cache_mtx);
            poll_dma_locked();
            if (pending_dma.active && pending_dma.ev) {
                cl.WaitForEvents(1, &pending_dma.ev);
                poll_dma_locked();
            }
            for (int g = 0; g < N_EXPS_TOTAL; ++g) {
                if (exp_tier[g] == 2 && exp_ts[g] > since_tick) cands.push_back(g);
            }
            if (cands.empty()) return 0;
            std::sort(cands.begin(), cands.end(), [&](int a, int b) {
                if (exp_freq[a] != exp_freq[b]) return exp_freq[a] > exp_freq[b];
                return exp_ts[a] > exp_ts[b];
            });
            if ((int)cands.size() > max_promos) cands.resize(max_promos);

            // Pick coldest T1 slots NOT touched during this prefill
            std::vector<int> vslots;
            vslots.reserve(vram_cap);
            for (int s = 0; s < vram_cap; ++s) {
                int o = vram_owner[s];
                if (o < 0 || exp_ts[o] <= since_tick) vslots.push_back(s);
            }
            std::sort(vslots.begin(), vslots.end(), [&](int sa, int sb) {
                int oa = vram_owner[sa], ob = vram_owner[sb];
                if (oa < 0) return true;
                if (ob < 0) return false;
                if (exp_freq[oa] != exp_freq[ob]) return exp_freq[oa] < exp_freq[ob];
                return exp_ts[oa] < exp_ts[ob];
            });
            int n_do = std::min((int)cands.size(), (int)vslots.size());
            for (int i = 0; i < n_do; ++i) {
                int gid = cands[i], vs = vslots[i], rs = exp_slot[gid];
                int old_v = vram_owner[vs];
                if (old_v >= 0) { exp_tier[old_v] = 0; exp_slot[old_v] = -1; }
                cl.EnqueueWriteBuffer(q_comp, d_vram_pool, 0,
                    (size_t)vs * (size_t)exp_stride, (size_t)exp_stride,
                    h_ram_pool + (uint64_t)rs * exp_stride, 0, nullptr, nullptr);
                ram_owner[rs] = -1;
                vram_owner[vs] = gid; exp_tier[gid] = 1; exp_slot[gid] = vs;
                stats.promotions++;
            }
            cl.Finish(q_comp);
            sync_all_slot_tables_gpu();
            return n_do;
        }
    }

    // ========================================================================
    // Unified Batched Forward Pass (B = 1..4) — HYDRA v11 Zero-Sync / Hybrid MoE
    // ========================================================================
    void forward_batch(const int32_t* tids, int B, int start_pos, int compute_logits, float* out_logits, int save_rollback, bool force_exact_tier = false) {
        if (B < 1) return;
        if (B > MAX_B) B = MAX_B;
        last_batch_B = B;

        // Aging 2Q Frequency Decay every 64 steps + Race-Free GPU Slot-Table Sync at Step Boundary!
        {
            std::lock_guard<std::mutex> lk(cache_mtx);
            poll_dma_locked();
            if (++decode_steps % 64 == 0) {
                for (int g = 0; g < N_EXPS_TOTAL; ++g) exp_freq[g] >>= 1;
            }
        }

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
        alignas(32) float y_rot_cpu[MAX_B * 2048];
        alignas(32) float r_logits[256], r_probs[256], next_logits[256];
        BlockQ8Rot ffn_q8rot[MAX_B][8];
        alignas(32) float h_mid_cpu[MAX_B * 8][512];
        int act_idx_cpu[MAX_B * 8][512];

        const bool use_zs = (zero_sync != 0 && !force_exact_tier);
        const float eff_tail_th = use_zs ? 1.0f : tail_thresh;
        const bool do_prof = (getenv("HYDRA_PROF") != nullptr) && (compute_logits != 0);
        double p_hc = 0, p_gdn = 0, p_gqa = 0, p_shexp = 0, p_t1 = 0, p_cpu = 0, p_lm = 0, p_comb = 0;
        double c_readback = 0, c_router = 0, c_t1_enq = 0, c_gu = 0, c_topk = 0, c_down = 0;
        auto mark_gpu = [&](double& acc, double& t) {
            if (do_prof) { cl.Finish(q_comp); double n = now_ms(); acc += (n - t); t = n; }
        };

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
            double tp = tg0;
            run_hc_mix_on(d_res_hc, ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_up, 260, d_cur, B);
            mark_gpu(p_hc, tp);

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
                mark_gpu(p_gdn, tp);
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

                if (kv_q84 && use_flash_gqa && B <= 4 && (start_pos + B) >= 1024) {
                    int n_sp = std::min(32, std::max(1, (start_pos + B + 255) / 256));
                    size_t g_sp1 = (size_t)(B * 2 * n_sp) * 256;
                    cl.SetKernelArg(k_gqa_split1, 0, sizeof(cl_mem), &d_q_out);
                    cl.SetKernelArg(k_gqa_split1, 1, sizeof(cl_mem), &ly.d_k_cache);
                    cl.SetKernelArg(k_gqa_split1, 2, sizeof(cl_mem), &ly.d_v_cache);
                    cl.SetKernelArg(k_gqa_split1, 3, sizeof(cl_mem), &d_gqa_part_o);
                    cl.SetKernelArg(k_gqa_split1, 4, sizeof(cl_mem), &d_gqa_part_ml);
                    cl.SetKernelArg(k_gqa_split1, 5, sizeof(int), &start_pos);
                    cl.SetKernelArg(k_gqa_split1, 6, sizeof(int), &n_sp);
                    cl.EnqueueNDRangeKernel(q_comp, k_gqa_split1, 1, nullptr, &g_sp1, &l256, 0, nullptr, nullptr);

                    cl.SetKernelArg(k_gqa_split2, 0, sizeof(cl_mem), &d_gqa_part_o);
                    cl.SetKernelArg(k_gqa_split2, 1, sizeof(cl_mem), &d_gqa_part_ml);
                    cl.SetKernelArg(k_gqa_split2, 2, sizeof(cl_mem), &d_q_full);
                    cl.SetKernelArg(k_gqa_split2, 3, sizeof(cl_mem), &d_attn_mid);
                    cl.SetKernelArg(k_gqa_split2, 4, sizeof(int), &n_sp);
                    cl.EnqueueNDRangeKernel(q_comp, k_gqa_split2, 1, nullptr, &g_at, &l256, 0, nullptr, nullptr);
                } else {
                    cl.SetKernelArg(k_gqa_attn_b, 0, sizeof(cl_mem), &d_q_out);
                    cl.SetKernelArg(k_gqa_attn_b, 1, sizeof(cl_mem), &d_q_full);
                    cl.SetKernelArg(k_gqa_attn_b, 2, sizeof(cl_mem), &ly.d_k_cache);
                    cl.SetKernelArg(k_gqa_attn_b, 3, sizeof(cl_mem), &ly.d_v_cache);
                    cl.SetKernelArg(k_gqa_attn_b, 4, sizeof(cl_mem), &d_attn_mid);
                    cl.SetKernelArg(k_gqa_attn_b, 5, sizeof(int), &start_pos);
                    cl.EnqueueNDRangeKernel(q_comp, k_gqa_attn_b, 1, nullptr, &g_at, &l256, 0, nullptr, nullptr);
                }

                run_gemm_q8(ly.attn_output, d_attn_mid, d_block_out, 2048, 4096, B, 1.0f, 0);
                mark_gpu(p_gqa, tp);
            }

            cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &d_res_hc);
            cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_block_out);
            cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
            cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
            cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &B);
            cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g_bhc, &l256, 0, nullptr, nullptr);
            mark_gpu(p_comb, tp);

            run_hc_mix_on(d_res_hc, ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_up, 260, d_cur, B);

            // ZERO-BUBBLE PIPELINE:
            // 1) 32-WG/tok Q8 Router GEMV (~0.25 ms total across 40L!)
            size_t g_rg = (size_t)(B * 32) * 256;
            cl.SetKernelArg(k_router_gemv, 0, sizeof(cl_mem), &ly.router_q8.buf);
            cl.SetKernelArg(k_router_gemv, 1, sizeof(cl_ulong), &ly.router_q8.d_off);
            cl.SetKernelArg(k_router_gemv, 2, sizeof(cl_mem), &d_cur);
            cl.SetKernelArg(k_router_gemv, 3, sizeof(cl_mem), &d_router_logits);
            cl.EnqueueNDRangeKernel(q_comp, k_router_gemv, 1, nullptr, &g_rg, &l256, 0, nullptr, nullptr);

            // 2) GPU Top-8 + Tier-Aware Pruning + Direct GPU-Side T1 Meta Builder (NO CPU wait!)
            cl.SetKernelArg(k_router_build, 0, sizeof(cl_mem), &d_router_logits);
            cl.SetKernelArg(k_router_build, 1, sizeof(cl_mem), &ly.d_slot_table);
            cl.SetKernelArg(k_router_build, 2, sizeof(cl_mem), &d_router_out);
            cl.SetKernelArg(k_router_build, 3, sizeof(cl_mem), &d_t1_meta);
            cl.SetKernelArg(k_router_build, 4, sizeof(int), &B);
            cl.SetKernelArg(k_router_build, 5, sizeof(float), &eff_tail_th);
            cl.EnqueueNDRangeKernel(q_comp, k_router_build, 1, nullptr, &l256, &l256, 0, nullptr, nullptr);

            // 3) Enqueue NON-BLOCKING readback ONLY when not in Zero-Sync GPU Stream mode!
            cl_event rb_ev = nullptr;
            if (!use_zs) {
                cl.EnqueueReadBuffer(q_comp, d_cur, 0, 0, (size_t)B * 2048 * sizeof(float), h_ffn_in, 0, nullptr, nullptr);
                cl.EnqueueReadBuffer(q_comp, d_router_out, 0, 0, 64 * sizeof(int32_t), h_router_out, 0, nullptr, &rb_ev);
                cl.Flush(q_comp);
            }

            // 4) IMMEDIATELY enqueue Shared Expert + FWHT + GPU-Indirect T1_MoE BEFORE waiting for CPU!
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

            int mode0 = 0;
            cl.SetKernelArg(k_fwht_b, 0, sizeof(cl_mem), &d_cur);
            cl.SetKernelArg(k_fwht_b, 1, sizeof(cl_mem), &d_cur_rot);
            cl.SetKernelArg(k_fwht_b, 2, sizeof(cl_mem), &d_hsigns);
            cl.SetKernelArg(k_fwht_b, 3, sizeof(int), &mode0);
            cl.EnqueueNDRangeKernel(q_comp, k_fwht_b, 1, nullptr, &g_b256, &l256, 0, nullptr, nullptr);

            const int n_max = B * 8;
            cl.SetKernelArg(k_v8_gu, 0, sizeof(cl_mem), &d_vram_pool);
            cl.SetKernelArg(k_v8_gu, 1, sizeof(cl_mem), &d_cb512);
            cl.SetKernelArg(k_v8_gu, 2, sizeof(cl_mem), &d_t1_meta);
            cl.SetKernelArg(k_v8_gu, 3, sizeof(cl_mem), &d_cur_rot);
            cl.SetKernelArg(k_v8_gu, 4, sizeof(cl_mem), &d_h_mid_batch);
            size_t g_gu = (size_t)(n_max * 64) * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_v8_gu, 1, nullptr, &g_gu, &l256, 0, nullptr, nullptr);

            cl.SetKernelArg(k_v8_topk, 0, sizeof(cl_mem), &d_h_mid_batch);
            cl.SetKernelArg(k_v8_topk, 1, sizeof(cl_mem), &d_t1_meta);
            cl.SetKernelArg(k_v8_topk, 2, sizeof(cl_mem), &d_t1_act_idx);
            cl.SetKernelArg(k_v8_topk, 3, sizeof(cl_mem), &d_t1_act_val);
            cl.SetKernelArg(k_v8_topk, 4, sizeof(cl_mem), &d_t1_act_cnt);
            cl.SetKernelArg(k_v8_topk, 5, sizeof(int), &sparse_k);
            size_t g_tk = (size_t)n_max * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_v8_topk, 1, nullptr, &g_tk, &l256, 0, nullptr, nullptr);

            cl.SetKernelArg(k_v8_down, 0, sizeof(cl_mem), &d_vram_pool);
            cl.SetKernelArg(k_v8_down, 1, sizeof(cl_mem), &d_cb512);
            cl.SetKernelArg(k_v8_down, 2, sizeof(cl_mem), &d_t1_meta);
            cl.SetKernelArg(k_v8_down, 3, sizeof(cl_mem), &d_t1_act_idx);
            cl.SetKernelArg(k_v8_down, 4, sizeof(cl_mem), &d_t1_act_val);
            cl.SetKernelArg(k_v8_down, 5, sizeof(cl_mem), &d_t1_act_cnt);
            cl.SetKernelArg(k_v8_down, 6, sizeof(cl_mem), &d_moe_rot_parts);
            size_t g_dn = (size_t)n_max * 8 * 256;
            cl.EnqueueNDRangeKernel(q_comp, k_v8_down, 1, nullptr, &g_dn, &l256, 0, nullptr, nullptr);

            cl.SetKernelArg(k_fwht_unrot_sum, 0, sizeof(cl_mem), &d_moe_rot_parts);
            cl.SetKernelArg(k_fwht_unrot_sum, 1, sizeof(cl_mem), &d_t1_meta);
            cl.SetKernelArg(k_fwht_unrot_sum, 2, sizeof(cl_mem), &d_moe_out);
            cl.SetKernelArg(k_fwht_unrot_sum, 3, sizeof(cl_mem), &d_hsigns);
            cl.EnqueueNDRangeKernel(q_comp, k_fwht_unrot_sum, 1, nullptr, &g_b256, &l256, 0, nullptr, nullptr);

            if (use_zs) {
                // ZERO-SYNC FAST PATH: ZERO CPU wait, ZERO readback, ZERO T2 upload -> unbroken 40-layer GPU stream!
                stats.tier1_vram_hits += (uint64_t)(B * 8);
                cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &d_res_hc);
                cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_moe_out);
                cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
                cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
                cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &B);
                cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g_bhc, &l256, 0, nullptr, nullptr);
                continue;
            }
            cl.Flush(q_comp);

            // 5) Wait ONLY for router readback event (GPU is ALREADY executing Shexp + T1_MoE in parallel!)
            double trb0 = now_ms();
            if (rb_ev) { cl.WaitForEvents(1, &rb_ev); cl.ReleaseEvent(rb_ev); }
            c_readback += (now_ms() - trb0);
            stats.gpu_ms += (now_ms() - tg0);

            // 6) Partition kept experts: T1 already running on GPU; collect ONLY T2/T3 for SpinPool!
            struct CoalescedCPUJob { int gid, rslot, n_toks; int toks[MAX_B]; float ws[MAX_B]; };
            CoalescedCPUJob t2_jobs[MAX_B * 8]; int n_t2 = 0;
            CoalescedCPUJob t3_wait[MAX_B * 8]; int n_t3w = 0;

            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                for (int u = 0; u < B; ++u) {
                    for (int k = 0; k < 8; ++k) {
                        int i = u * 8 + k;
                        int e = h_router_out[i];
                        if (e < 0) continue; // pruned by Tier-Aware Entropy Gate on GPU!
                        int gid = l * 256 + e;
                        float w; memcpy(&w, &h_router_out[32 + i], 4);
                        exp_freq[gid]++; exp_ts[gid] = ++global_tick;
                        if (exp_tier[gid] == 1) {
                            stats.tier1_vram_hits++;
                        } else if (exp_tier[gid] == 2) {
                            stats.tier2_ram_hits++;
                            int fnd = -1;
                            for (int j = 0; j < n_t2; ++j) if (t2_jobs[j].gid == gid) { fnd = j; break; }
                            if (fnd >= 0) {
                                int m = t2_jobs[fnd].n_toks++;
                                t2_jobs[fnd].toks[m] = u; t2_jobs[fnd].ws[m] = w;
                            } else {
                                t2_jobs[n_t2++] = {gid, exp_slot[gid], 1, {u,0,0,0}, {w,0,0,0}};
                                maybe_promote_async_locked(gid);
                            }
                        } else {
                            stats.tier3_nvme_misses++;
                            int fnd = -1;
                            for (int j = 0; j < n_t3w; ++j) if (t3_wait[j].gid == gid) { fnd = j; break; }
                            if (fnd >= 0) {
                                int m = t3_wait[fnd].n_toks++;
                                t3_wait[fnd].toks[m] = u; t3_wait[fnd].ws[m] = w;
                            } else {
                                enqueue_nvme_locked(gid, true);
                                t3_wait[n_t3w++] = {gid, -1, 1, {u,0,0,0}, {w,0,0,0}};
                            }
                        }
                    }
                }
            }
            if (n_t3w > 0) io_cv.notify_all();

            // Tier-2/3 on Lock-Free Spin-Wait 8-Core Zen 3 Pool (ZERO OpenMP sleep stalls, Coalesced Multi-Token W_down!)
            memset(y_rot_cpu, 0, (size_t)B * 2048 * sizeof(float));
            bool ffn_rot_done = false;
            const int sk = sparse_k;
            const float thresh_ratio = (sk <= 200) ? 0.85f : 0.58f;

            auto run_v8_cpu = [&](const CoalescedCPUJob* jobs, int nj) {
                if (nj <= 0) return;
                double tc0 = now_ms();
                if (!ffn_rot_done) {
                    for (int u = 0; u < B; ++u) rotate_and_quantize_q8_2048(h_ffn_in + u * 2048, ffn_q8rot[u]);
                    ffn_rot_done = true;
                }
                const uint8_t* pool_base = h_ram_pool;
                int mid_off[MAX_B * 8]; int tot_mids = 0;
                for (int j = 0; j < nj; ++j) { mid_off[j] = tot_mids; tot_mids += jobs[j].n_toks; }

                // Phase 1: Parallel VQ512 Gate+Up across 8 spinning physical cores
                double t_p1 = now_ms();
                const int tot_rows = nj * 512;
                cpu_pool.run([&](int tid, int nt_p) {
                    int i0 = (tot_rows * tid) / nt_p;
                    int i1 = (tot_rows * (tid + 1)) / nt_p;
                    for (int idx = i0; idx < i1; ++idx) {
                        int j = idx >> 9, r = idx & 511;
                        const uint8_t* ep = pool_base + (uint64_t)jobs[j].rslot * exp_stride;
                        const uint8_t* gp = ep + (size_t)r * row_bytes;
                        const uint8_t* up = ep + mat_bytes + (size_t)r * row_bytes;
                        int nt = jobs[j].n_toks;
                        const BlockQ8Rot* ys[MAX_B];
                        for (int m = 0; m < nt; ++m) ys[m] = ffn_q8rot[jobs[j].toks[m]];
                        float gv[MAX_B], uv[MAX_B];
                        if (is_v12) {
                            dot_v12_q8_avx2_multi(gp, ys, nt, gv);
                            dot_v12_q8_avx2_multi(up, ys, nt, uv);
                        } else {
                            dot_v8_q8_avx2_multi(gp, ys, nt, gv);
                            dot_v8_q8_avx2_multi(up, ys, nt, uv);
                        }
                        for (int m = 0; m < nt; ++m) {
                            h_mid_cpu[mid_off[j] + m][r] = (gv[m] / (1.0f + expf(-gv[m]))) * uv[m];
                        }
                    }
                });
                double t_p2 = now_ms(); c_gu += (t_p2 - t_p1);

                // Phase 1.5: Ultra-fast 1-pass mean(|h|) threshold per job -> coalesced active neuron list!
                int act_cnt_j[MAX_B * 8];
                uint8_t act_mask_j[MAX_B * 8][512];
                for (int j = 0; j < nj; ++j) {
                    int nt = jobs[j].n_toks;
                    float th[MAX_B];
                    for (int m = 0; m < nt; ++m) {
                        if (sk >= 512) { th[m] = -1.0f; continue; }
                        const float* hm = h_mid_cpu[mid_off[j] + m];
                        __m256 vsum = _mm256_setzero_ps();
                        const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                        for (int r = 0; r < 512; r += 8) vsum = _mm256_add_ps(vsum, _mm256_and_ps(_mm256_load_ps(hm + r), absm));
                        th[m] = (hsum256_ps(vsum) * (1.0f / 512.0f)) * thresh_ratio;
                    }
                    int ac = 0;
                    int* aidx = act_idx_cpu[j];
                    for (int r = 0; r < 512; ++r) {
                        uint8_t mask = 0;
                        for (int m = 0; m < nt; ++m) {
                            if (fabsf(h_mid_cpu[mid_off[j] + m][r]) >= th[m]) mask |= (uint8_t)(1u << m);
                        }
                        if (mask) { aidx[ac] = r; act_mask_j[j][ac] = mask; ac++; }
                    }
                    act_cnt_j[j] = ac;
                }
                double t_p3 = now_ms(); c_topk += (t_p3 - t_p2);

                // Phase 2: Lock-Free 8-Core Coalesced Multi-Token Output-Rotated Sparse W_down!
                cpu_pool.run([&](int tid, int nt_p) {
                    for (int b = tid; b < 8; b += nt_p) {
                        for (int j = 0; j < nj; ++j) {
                            const uint8_t* ep_down = pool_base + (uint64_t)jobs[j].rslot * exp_stride + 2 * mat_bytes + (size_t)b * blk_bytes;
                            const int nt = jobs[j].n_toks;
                            const int ac = act_cnt_j[j];
                            const int* aidx = act_idx_cpu[j];
                            const uint8_t* amask = act_mask_j[j];
                            float ew_d32[MAX_B];
                            float* y_base[MAX_B];
                            for (int m = 0; m < nt; ++m) {
                                ew_d32[m] = jobs[j].ws[m] * (1.0f / 32.0f);
                                y_base[m] = y_rot_cpu + jobs[j].toks[m] * 2048 + b * 256;
                            }
                            for (int a = 0; a < ac; ++a) {
                                int r = aidx[a];
                                uint8_t msk = amask[a];
                                float hvs[MAX_B]; float* yps[MAX_B]; int mc = 0;
                                for (int m = 0; m < nt; ++m) {
                                    if (msk & (1u << m)) {
                                        hvs[mc] = h_mid_cpu[mid_off[j] + m][r] * ew_d32[m];
                                        yps[mc] = y_base[m];
                                        mc++;
                                    }
                                }
                                if (is_v12) accum_v12_down_block_avx2_multi(ep_down + (size_t)r * row_bytes, hvs, yps, mc);
                                else        accum_v8_down_block_avx2_multi (ep_down + (size_t)r * row_bytes, hvs, yps, mc);
                            }
                        }
                    }
                });
                c_down += (now_ms() - t_p3);
                stats.cpu_ms += (now_ms() - tc0);
            };

            run_v8_cpu(t2_jobs, n_t2);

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
                        if (!collect_ready()) done_cv.wait(lk, [&] { return collect_ready(); });
                    }
                    stats.nvme_wait_ms += (now_ms() - tw0);
                    if (n_br > 0) run_v8_cpu(batch_ready, n_br);
                }
            }

            if (n_t2 + n_t3w > 0) {
                for (int u = 0; u < B; ++u) {
                    float* yu = y_rot_cpu + u * 2048;
                    fwht_2048_avx2(yu);
                    for (int i = 0; i < 2048; ++i) yu[i] *= (float)HYDRA_V8_HSIGNS_2048[i];
                }
                cl.EnqueueWriteBuffer(q_comp, d_cpu_moe, 0, 0, (size_t)B * 2048 * sizeof(float), y_rot_cpu, 0, nullptr, nullptr);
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

        if (mtp.loaded && B == 1) {
            cl.EnqueueCopyBuffer(q_comp, d_res_hc, mtp.d_last_trunk_hc, 0, 0, 8192 * sizeof(float), 0, nullptr, nullptr);
        }

        double tlm0 = now_ms();
        if (compute_logits && out_logits) {
            run_hc_mix_on(d_res_hc, d_out_hc_norm, d_out_hc_down, d_out_hc_up, 256, d_cur, B);
            run_lm_head_and_lora(d_cur, d_logits, B);
            cl.EnqueueReadBuffer(q_comp, d_logits, 1, 0, (size_t)B * (size_t)hdr.V * sizeof(float), out_logits, 0, nullptr, nullptr);
            p_lm = now_ms() - tlm0;
        } else {
            cl.Finish(q_comp);
        }
        stats.gpu_ms += (now_ms() - tlm0);
        if (cl.hw_prof) {
            cl.Finish(q_comp);
            if (compute_logits) {
                char tag[64]; snprintf(tag, sizeof(tag), "B=%d", B);
                cl.dump_prof(tag);
                fprintf(stderr, "  [HOST B=%d] ReadbackWait=%.2fms | Router=%.2fms | T1_Enq=%.2fms | CPU_GU=%.2fms | CPU_TopK=%.2fms | CPU_Down=%.2fms | LM_Wait=%.2fms\n",
                        B, c_readback, c_router, c_t1_enq, c_gu, c_topk, c_down, p_lm);
            } else {
                for (auto& pe : cl.prof_evs) cl.ReleaseEvent(pe.ev);
                cl.prof_evs.clear();
            }
        }
        if (do_prof) {
            fprintf(stderr, "[PROF B=%d] HC=%.1fms GDN=%.1fms GQA=%.1fms Shexp=%.1fms T1_MoE=%.1fms LM=%.1fms Comb=%.1fms | SUM_GPU=%.1fms\n",
                    B, p_hc, p_gdn, p_gqa, p_shexp, p_t1, p_lm, p_comb, p_hc+p_gdn+p_gqa+p_shexp+p_t1+p_lm+p_comb);
        }
    }

    // ========================================================================
    // HYDRA v15: Macro-Batched Prefill (B <= 16)
    // - 4x fewer GDDR6 core weight reads (Q4/Q8 prefill tile_b=16)
    // - 16-token T2+T3 MoE coalescing + 4-handle parallel NVMe saturation
    // - Zero extra snapshot VRAM (uses snap-free conv kernels)
    // - Exact T1+T2+T3 routing & 4-token GPU T1 sub-slices (bit-exact!)
    // ========================================================================
    void forward_prefill_batch(const int32_t* tids, int B, int start_pos, int compute_logits, float* out_logits) {
        if (B < 1) return;
        if (B > MAX_PB) B = MAX_PB;
        last_batch_B = B;

        {
            std::lock_guard<std::mutex> lk(cache_mtx);
            poll_dma_locked();
            if (++decode_steps % 64 == 0) {
                for (int g = 0; g < N_EXPS_TOTAL; ++g) exp_freq[g] >>= 1;
            }
        }

        if ((int)tok_history.size() < start_pos + B) tok_history.resize(start_pos + B, hdr.ple_eos);
        for (int u = 0; u < B; ++u) tok_history[start_pos + u] = tids[u];

        kick_ple_prefetch_batch(tids, B, start_pos);

        std::vector<float> h_emb((size_t)B * 2048);
        const size_t emb_row_bytes = (size_t)(hdr.D / 32) * 34;
        for (int u = 0; u < B; ++u) {
            dequant_q8_0_row(tok_embd_q8.data() + (size_t)tids[u] * emb_row_bytes, h_emb.data() + (size_t)u * 2048, hdr.D);
        }
        cl.EnqueueWriteBuffer(q_comp, d_emb, 0, 0, (size_t)B * 2048 * sizeof(float), h_emb.data(), 0, nullptr, nullptr);

        int D = 2048; size_t l256 = 256;
        size_t g_bd = (size_t)B * 2048, g_bhc = (size_t)B * 8192;
        cl.SetKernelArg(k_hc_init_b, 0, sizeof(cl_mem), &d_emb);
        cl.SetKernelArg(k_hc_init_b, 1, sizeof(cl_mem), &d_res_hc);
        cl.SetKernelArg(k_hc_init_b, 2, sizeof(int), &D);
        cl.SetKernelArg(k_hc_init_b, 3, sizeof(int), &B);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_init_b, 1, nullptr, &g_bd, &l256, 0, nullptr, nullptr);

        std::vector<float> h_ffn_in((size_t)B * 2048);
        std::vector<float> y_rot_cpu((size_t)B * 2048);
        std::vector<float> h_rlog((size_t)B * 256);
        std::vector<BlockQ8Rot> ffn_q8rot((size_t)B * 8);
        std::vector<float> h_mid_cpu((size_t)B * 8 * 512);
        std::vector<int>   act_idx_cpu((size_t)B * 8 * 512);
        std::vector<int>   act_cnt_j((size_t)B * 8);
        std::vector<uint16_t> act_mask_j((size_t)B * 8 * 512);

        const int sk = sparse_k;
        const float thresh_ratio = (sk <= 200) ? 0.85f : 0.58f;
        const bool do_prof = (getenv("HYDRA_PROF") != nullptr) && (compute_logits != 0);
        double p_hc = 0, p_gdn = 0, p_gqa = 0, p_shexp = 0, p_t1 = 0, p_lm = 0, p_comb = 0;
        auto mark_gpu = [&](double& acc, double& t) {
            if (do_prof) { cl.Finish(q_comp); double n = now_ms(); acc += (n - t); t = n; }
        };

        struct PrefillJob { int gid, rslot, n_toks; int toks[MAX_PB]; float ws[MAX_PB]; };
        std::vector<PrefillJob> t2_jobs; t2_jobs.reserve(MAX_PB * 8);
        std::vector<PrefillJob> t3_wait; t3_wait.reserve(MAX_PB * 8);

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
                cl.SetKernelArg(k_ple_conv_p, 0, sizeof(cl_mem), &d_res_hc);
                cl.SetKernelArg(k_ple_conv_p, 1, sizeof(cl_mem), &d_ple_gated);
                cl.SetKernelArg(k_ple_conv_p, 2, sizeof(cl_mem), &d_xn);
                cl.SetKernelArg(k_ple_conv_p, 3, sizeof(cl_mem), &d_ple_conv_hist);
                cl.SetKernelArg(k_ple_conv_p, 4, sizeof(cl_mem), &ly.ple_conv1d);
                cl.SetKernelArg(k_ple_conv_p, 5, sizeof(int), &hc_dim);
                cl.SetKernelArg(k_ple_conv_p, 6, sizeof(int), &B);
                cl.EnqueueNDRangeKernel(q_comp, k_ple_conv_p, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);
            }

            double tg0 = now_ms();
            double tp = tg0;
            run_hc_mix_on(d_res_hc, ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_up, 260, d_cur, B);
            mark_gpu(p_hc, tp);

            if (ly.is_recr) {
                run_gemm_q8(ly.attn_qkv_gate, d_cur, d_qkvz, 12288, 2048, B, 1.0f, 0);
                run_gemm_q8(ly.ssm_beta_alpha, d_cur, d_ba, 64, 2048, B, 1.0f, 0);

                int ch = 8192; size_t g8192 = 8192;
                cl.SetKernelArg(k_gdn_conv_p, 0, sizeof(cl_mem), &d_qkvz);
                cl.SetKernelArg(k_gdn_conv_p, 1, sizeof(cl_mem), &ly.d_conv_state);
                cl.SetKernelArg(k_gdn_conv_p, 2, sizeof(cl_mem), &ly.ssm_conv1d);
                cl.SetKernelArg(k_gdn_conv_p, 3, sizeof(cl_mem), &d_conv_out);
                cl.SetKernelArg(k_gdn_conv_p, 4, sizeof(int), &ch);
                cl.SetKernelArg(k_gdn_conv_p, 5, sizeof(int), &B);
                cl.EnqueueNDRangeKernel(q_comp, k_gdn_conv_p, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);

                float eps = 1e-6f; size_t l128 = 128, g_l2 = (size_t)(B * 32) * 128, g32 = 32 * 128;
                cl.SetKernelArg(k_gdn_l2_b, 0, sizeof(cl_mem), &d_conv_out);
                cl.SetKernelArg(k_gdn_l2_b, 1, sizeof(float), &eps);
                cl.EnqueueNDRangeKernel(q_comp, k_gdn_l2_b, 1, nullptr, &g_l2, &l128, 0, nullptr, nullptr);

                int sbak = 0;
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
                mark_gpu(p_gdn, tp);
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
                mark_gpu(p_gqa, tp);
            }

            cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &d_res_hc);
            cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_block_out);
            cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
            cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
            cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &B);
            cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g_bhc, &l256, 0, nullptr, nullptr);
            mark_gpu(p_comb, tp);

            run_hc_mix_on(d_res_hc, ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_up, 260, d_cur, B);

            // Router GEMV across all B tokens
            size_t g_rg = (size_t)(B * 32) * 256;
            cl.SetKernelArg(k_router_gemv, 0, sizeof(cl_mem), &ly.router_q8.buf);
            cl.SetKernelArg(k_router_gemv, 1, sizeof(cl_ulong), &ly.router_q8.d_off);
            cl.SetKernelArg(k_router_gemv, 2, sizeof(cl_mem), &d_cur);
            cl.SetKernelArg(k_router_gemv, 3, sizeof(cl_mem), &d_router_logits);
            cl.EnqueueNDRangeKernel(q_comp, k_router_gemv, 1, nullptr, &g_rg, &l256, 0, nullptr, nullptr);

            // Non-blocking readback of d_cur + d_router_logits while GPU runs Shexp + FWHT + T1 slices!
            cl_event rb_ev = nullptr;
            cl.EnqueueReadBuffer(q_comp, d_cur, 0, 0, (size_t)B * 2048 * sizeof(float), h_ffn_in.data(), 0, nullptr, nullptr);
            cl.EnqueueReadBuffer(q_comp, d_router_logits, 0, 0, (size_t)B * 256 * sizeof(float), h_rlog.data(), 0, nullptr, &rb_ev);
            cl.Flush(q_comp);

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
            mark_gpu(p_shexp, tp);

            int mode0 = 0;
            cl.SetKernelArg(k_fwht_b, 0, sizeof(cl_mem), &d_cur);
            cl.SetKernelArg(k_fwht_b, 1, sizeof(cl_mem), &d_cur_rot);
            cl.SetKernelArg(k_fwht_b, 2, sizeof(cl_mem), &d_hsigns);
            cl.SetKernelArg(k_fwht_b, 3, sizeof(int), &mode0);
            cl.EnqueueNDRangeKernel(q_comp, k_fwht_b, 1, nullptr, &g_b256, &l256, 0, nullptr, nullptr);

            // Run T1 MoE on GPU in 4-token sub-slices (reuses exact existing v8/v12 kernels!)
            float zero_th = 0.0f;
            for (int sub = 0; sub < B; sub += MAX_B) {
                int sb = std::min(MAX_B, B - sub);
                size_t sb_r_bytes = (size_t)sb * 256 * sizeof(float);
                size_t sb_d_bytes = (size_t)sb * 2048 * sizeof(float);
                cl.EnqueueCopyBuffer(q_comp, d_router_logits, d_t1_rlog, (size_t)sub * 256 * sizeof(float), 0, sb_r_bytes, 0, nullptr, nullptr);
                cl.EnqueueCopyBuffer(q_comp, d_cur_rot, d_t1_cur_rot, (size_t)sub * 2048 * sizeof(float), 0, sb_d_bytes, 0, nullptr, nullptr);
                cl.EnqueueCopyBuffer(q_comp, d_moe_out, d_t1_moe_tmp, (size_t)sub * 2048 * sizeof(float), 0, sb_d_bytes, 0, nullptr, nullptr);

                cl.SetKernelArg(k_router_build, 0, sizeof(cl_mem), &d_t1_rlog);
                cl.SetKernelArg(k_router_build, 1, sizeof(cl_mem), &ly.d_slot_table);
                cl.SetKernelArg(k_router_build, 2, sizeof(cl_mem), &d_router_out);
                cl.SetKernelArg(k_router_build, 3, sizeof(cl_mem), &d_t1_meta);
                cl.SetKernelArg(k_router_build, 4, sizeof(int), &sb);
                cl.SetKernelArg(k_router_build, 5, sizeof(float), &zero_th);
                cl.EnqueueNDRangeKernel(q_comp, k_router_build, 1, nullptr, &l256, &l256, 0, nullptr, nullptr);

                int n_max = sb * 8;
                cl.SetKernelArg(k_v8_gu, 0, sizeof(cl_mem), &d_vram_pool);
                cl.SetKernelArg(k_v8_gu, 1, sizeof(cl_mem), &d_cb512);
                cl.SetKernelArg(k_v8_gu, 2, sizeof(cl_mem), &d_t1_meta);
                cl.SetKernelArg(k_v8_gu, 3, sizeof(cl_mem), &d_t1_cur_rot);
                cl.SetKernelArg(k_v8_gu, 4, sizeof(cl_mem), &d_h_mid_batch);
                size_t g_gu = (size_t)(n_max * 64) * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_v8_gu, 1, nullptr, &g_gu, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_v8_topk, 0, sizeof(cl_mem), &d_h_mid_batch);
                cl.SetKernelArg(k_v8_topk, 1, sizeof(cl_mem), &d_t1_meta);
                cl.SetKernelArg(k_v8_topk, 2, sizeof(cl_mem), &d_t1_act_idx);
                cl.SetKernelArg(k_v8_topk, 3, sizeof(cl_mem), &d_t1_act_val);
                cl.SetKernelArg(k_v8_topk, 4, sizeof(cl_mem), &d_t1_act_cnt);
                cl.SetKernelArg(k_v8_topk, 5, sizeof(int), &sparse_k);
                size_t g_tk = (size_t)n_max * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_v8_topk, 1, nullptr, &g_tk, &l256, 0, nullptr, nullptr);

                cl.SetKernelArg(k_v8_down, 0, sizeof(cl_mem), &d_vram_pool);
                cl.SetKernelArg(k_v8_down, 1, sizeof(cl_mem), &d_cb512);
                cl.SetKernelArg(k_v8_down, 2, sizeof(cl_mem), &d_t1_meta);
                cl.SetKernelArg(k_v8_down, 3, sizeof(cl_mem), &d_t1_act_idx);
                cl.SetKernelArg(k_v8_down, 4, sizeof(cl_mem), &d_t1_act_val);
                cl.SetKernelArg(k_v8_down, 5, sizeof(cl_mem), &d_t1_act_cnt);
                cl.SetKernelArg(k_v8_down, 6, sizeof(cl_mem), &d_moe_rot_parts);
                size_t g_dn = (size_t)n_max * 8 * 256;
                cl.EnqueueNDRangeKernel(q_comp, k_v8_down, 1, nullptr, &g_dn, &l256, 0, nullptr, nullptr);

                size_t g_sb256 = (size_t)sb * 256;
                cl.SetKernelArg(k_fwht_unrot_sum, 0, sizeof(cl_mem), &d_moe_rot_parts);
                cl.SetKernelArg(k_fwht_unrot_sum, 1, sizeof(cl_mem), &d_t1_meta);
                cl.SetKernelArg(k_fwht_unrot_sum, 2, sizeof(cl_mem), &d_t1_moe_tmp);
                cl.SetKernelArg(k_fwht_unrot_sum, 3, sizeof(cl_mem), &d_hsigns);
                cl.EnqueueNDRangeKernel(q_comp, k_fwht_unrot_sum, 1, nullptr, &g_sb256, &l256, 0, nullptr, nullptr);
                cl.EnqueueCopyBuffer(q_comp, d_t1_moe_tmp, d_moe_out, 0, (size_t)sub * 2048 * sizeof(float), sb_d_bytes, 0, nullptr, nullptr);
            }
            mark_gpu(p_t1, tp);
            cl.Flush(q_comp);

            if (rb_ev) { cl.WaitForEvents(1, &rb_ev); cl.ReleaseEvent(rb_ev); }
            stats.gpu_ms += (now_ms() - tg0);

            // CPU Top-8 Softmax + 16-token coalesced T2/T3 dispatch (saturates ALL 4 NVMe handles!)
            t2_jobs.clear();
            t3_wait.clear();
            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                for (int u = 0; u < B; ++u) {
                    const float* rl = h_rlog.data() + (size_t)u * 256;
                    float mx = rl[0];
                    for (int e = 1; e < 256; ++e) if (rl[e] > mx) mx = rl[e];
                    float probs[256]; float sm = 0.0f;
                    for (int e = 0; e < 256; ++e) { float p = expf(rl[e] - mx); probs[e] = p; sm += p; }
                    float inv_sm = 1.0f / sm;
                    for (int e = 0; e < 256; ++e) probs[e] *= inv_sm;

                    int top_e[8]; float top_w[8]; float wsum = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        int bi = 0; float bv = -1.0f;
                        for (int e = 0; e < 256; ++e) {
                            if (probs[e] > bv) { bv = probs[e]; bi = e; }
                        }
                        top_e[k] = bi; top_w[k] = bv; wsum += bv;
                        probs[bi] = -1.0f;
                    }
                    float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
                    for (int k = 0; k < 8; ++k) {
                        int gid = l * 256 + top_e[k];
                        float w = top_w[k] * inv_w;
                        exp_freq[gid]++; exp_ts[gid] = ++global_tick;
                        if (exp_tier[gid] == 1) {
                            stats.tier1_vram_hits++;
                        } else if (exp_tier[gid] == 2) {
                            stats.tier2_ram_hits++;
                            int fnd = -1;
                            for (int j = 0; j < (int)t2_jobs.size(); ++j) if (t2_jobs[j].gid == gid) { fnd = j; break; }
                            if (fnd >= 0) {
                                int m = t2_jobs[fnd].n_toks++;
                                t2_jobs[fnd].toks[m] = u; t2_jobs[fnd].ws[m] = w;
                            } else {
                                PrefillJob pj{}; pj.gid = gid; pj.rslot = exp_slot[gid]; pj.n_toks = 1;
                                pj.toks[0] = u; pj.ws[0] = w;
                                t2_jobs.push_back(pj);
                                maybe_promote_async_locked(gid);
                            }
                        } else {
                            stats.tier3_nvme_misses++;
                            int fnd = -1;
                            for (int j = 0; j < (int)t3_wait.size(); ++j) if (t3_wait[j].gid == gid) { fnd = j; break; }
                            if (fnd >= 0) {
                                int m = t3_wait[fnd].n_toks++;
                                t3_wait[fnd].toks[m] = u; t3_wait[fnd].ws[m] = w;
                            } else {
                                enqueue_nvme_locked(gid, true);
                                PrefillJob pj{}; pj.gid = gid; pj.rslot = -1; pj.n_toks = 1;
                                pj.toks[0] = u; pj.ws[0] = w;
                                t3_wait.push_back(pj);
                            }
                        }
                    }
                }
            }
            if (!t3_wait.empty()) io_cv.notify_all();

            std::fill(y_rot_cpu.begin(), y_rot_cpu.end(), 0.0f);
            bool ffn_rot_done = false;

            auto run_prefill_cpu = [&](const PrefillJob* jobs, int nj) {
                if (nj <= 0) return;
                double tc0 = now_ms();
                if (!ffn_rot_done) {
                    for (int u = 0; u < B; ++u) rotate_and_quantize_q8_2048(h_ffn_in.data() + (size_t)u * 2048, ffn_q8rot.data() + (size_t)u * 8);
                    ffn_rot_done = true;
                }
                const uint8_t* pool_base = h_ram_pool;
                std::vector<int> mid_off((size_t)nj); int tot_mids = 0;
                for (int j = 0; j < nj; ++j) { mid_off[j] = tot_mids; tot_mids += jobs[j].n_toks; }

                const int tot_rows = nj * 512;
                cpu_pool.run([&](int tid, int nt_p) {
                    int i0 = (tot_rows * tid) / nt_p;
                    int i1 = (tot_rows * (tid + 1)) / nt_p;
                    for (int idx = i0; idx < i1; ++idx) {
                        int j = idx >> 9, r = idx & 511;
                        const uint8_t* ep = pool_base + (uint64_t)jobs[j].rslot * exp_stride;
                        const uint8_t* gp = ep + (size_t)r * row_bytes;
                        const uint8_t* up = ep + mat_bytes + (size_t)r * row_bytes;
                        int nt = jobs[j].n_toks;
                        for (int m0 = 0; m0 < nt; m0 += 4) {
                            int mc = std::min(4, nt - m0);
                            const BlockQ8Rot* ys[4];
                            for (int m = 0; m < mc; ++m) ys[m] = ffn_q8rot.data() + (size_t)jobs[j].toks[m0 + m] * 8;
                            float gv[4], uv[4];
                            if (is_v12) { dot_v12_q8_avx2_multi(gp, ys, mc, gv); dot_v12_q8_avx2_multi(up, ys, mc, uv); }
                            else        { dot_v8_q8_avx2_multi (gp, ys, mc, gv); dot_v8_q8_avx2_multi (up, ys, mc, uv); }
                            for (int m = 0; m < mc; ++m) {
                                h_mid_cpu[(size_t)(mid_off[j] + m0 + m) * 512 + r] = (gv[m] / (1.0f + expf(-gv[m]))) * uv[m];
                            }
                        }
                    }
                });

                for (int j = 0; j < nj; ++j) {
                    int nt = jobs[j].n_toks;
                    float th[MAX_PB];
                    for (int m = 0; m < nt; ++m) {
                        if (sk >= 512) { th[m] = -1.0f; continue; }
                        const float* hm = h_mid_cpu.data() + (size_t)(mid_off[j] + m) * 512;
                        __m256 vsum = _mm256_setzero_ps();
                        const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                        for (int r = 0; r < 512; r += 8) vsum = _mm256_add_ps(vsum, _mm256_and_ps(_mm256_loadu_ps(hm + r), absm));
                        th[m] = (hsum256_ps(vsum) * (1.0f / 512.0f)) * thresh_ratio;
                    }
                    int ac = 0;
                    int* aidx = act_idx_cpu.data() + (size_t)j * 512;
                    uint16_t* amsk = act_mask_j.data() + (size_t)j * 512;
                    for (int r = 0; r < 512; ++r) {
                        uint16_t mask = 0;
                        for (int m = 0; m < nt; ++m) {
                            if (fabsf(h_mid_cpu[(size_t)(mid_off[j] + m) * 512 + r]) >= th[m]) mask |= (uint16_t)(1u << m);
                        }
                        if (mask) { aidx[ac] = r; amsk[ac] = mask; ac++; }
                    }
                    act_cnt_j[j] = ac;
                }

                cpu_pool.run([&](int tid, int nt_p) {
                    for (int b = tid; b < 8; b += nt_p) {
                        for (int j = 0; j < nj; ++j) {
                            const uint8_t* ep_down = pool_base + (uint64_t)jobs[j].rslot * exp_stride + 2 * mat_bytes + (size_t)b * blk_bytes;
                            const int nt = jobs[j].n_toks;
                            const int ac = act_cnt_j[j];
                            const int* aidx = act_idx_cpu.data() + (size_t)j * 512;
                            const uint16_t* amsk = act_mask_j.data() + (size_t)j * 512;
                            for (int a = 0; a < ac; ++a) {
                                int r = aidx[a];
                                uint16_t msk = amsk[a];
                                const uint8_t* rp = ep_down + (size_t)r * row_bytes;
                                float hvs[4]; float* yps[4]; int mc = 0;
                                for (int m = 0; m < nt; ++m) {
                                    if (msk & (uint16_t)(1u << m)) {
                                        hvs[mc] = h_mid_cpu[(size_t)(mid_off[j] + m) * 512 + r] * (jobs[j].ws[m] * (1.0f / 32.0f));
                                        yps[mc] = y_rot_cpu.data() + (size_t)jobs[j].toks[m] * 2048 + b * 256;
                                        mc++;
                                        if (mc == 4) {
                                            if (is_v12) accum_v12_down_block_avx2_multi(rp, hvs, yps, 4);
                                            else        accum_v8_down_block_avx2_multi (rp, hvs, yps, 4);
                                            mc = 0;
                                        }
                                    }
                                }
                                if (mc > 0) {
                                    if (is_v12) accum_v12_down_block_avx2_multi(rp, hvs, yps, mc);
                                    else        accum_v8_down_block_avx2_multi (rp, hvs, yps, mc);
                                }
                            }
                        }
                    }
                });
                stats.cpu_ms += (now_ms() - tc0);
            };

            run_prefill_cpu(t2_jobs.data(), (int)t2_jobs.size());

            if (!t3_wait.empty()) {
                std::vector<uint8_t> t3_done(t3_wait.size(), 0);
                int rem = (int)t3_wait.size();
                std::vector<PrefillJob> batch_ready; batch_ready.reserve(t3_wait.size());
                while (rem > 0) {
                    batch_ready.clear();
                    double tw0 = now_ms();
                    {
                        std::unique_lock<std::mutex> lk(cache_mtx);
                        auto collect_ready = [&]() -> bool {
                            bool any = false;
                            for (size_t i = 0; i < t3_wait.size(); ++i) {
                                if (t3_done[i]) continue;
                                int gid = t3_wait[i].gid;
                                if (exp_tier[gid] == 2 || !exp_inflight[gid]) {
                                    t3_done[i] = 1; rem--; any = true;
                                    if (exp_tier[gid] == 2) {
                                        t3_wait[i].rslot = exp_slot[gid];
                                        batch_ready.push_back(t3_wait[i]);
                                        maybe_promote_async_locked(gid);
                                    }
                                }
                            }
                            return any;
                        };
                        if (!collect_ready()) done_cv.wait(lk, [&] { return collect_ready(); });
                    }
                    stats.nvme_wait_ms += (now_ms() - tw0);
                    if (!batch_ready.empty()) run_prefill_cpu(batch_ready.data(), (int)batch_ready.size());
                }
            }

            if (!t2_jobs.empty() || !t3_wait.empty()) {
                for (int u = 0; u < B; ++u) {
                    float* yu = y_rot_cpu.data() + (size_t)u * 2048;
                    fwht_2048_avx2(yu);
                    for (int i = 0; i < 2048; ++i) yu[i] *= (float)HYDRA_V8_HSIGNS_2048[i];
                }
                cl.EnqueueWriteBuffer(q_comp, d_cpu_moe, 0, 0, (size_t)B * 2048 * sizeof(float), y_rot_cpu.data(), 0, nullptr, nullptr);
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

        double tlm0 = now_ms();
        if (compute_logits && out_logits) {
            cl.EnqueueCopyBuffer(q_comp, d_res_hc, d_t1_cur_rot, (size_t)(B - 1) * 8192 * sizeof(float), 0, 8192 * sizeof(float), 0, nullptr, nullptr);
            run_hc_mix_on(d_t1_cur_rot, d_out_hc_norm, d_out_hc_down, d_out_hc_up, 256, d_cur, 1);
            run_lm_head_and_lora(d_cur, d_logits, 1);
            cl.EnqueueReadBuffer(q_comp, d_logits, 1, 0, (size_t)hdr.V * sizeof(float), out_logits, 0, nullptr, nullptr);
            p_lm = now_ms() - tlm0;
        } else {
            cl.Finish(q_comp);
        }
        stats.gpu_ms += (now_ms() - tlm0);
        if (do_prof) {
            fprintf(stderr, "[PROF PB=%d] HC=%.1fms GDN=%.1fms GQA=%.1fms Shexp=%.1fms T1_MoE=%.1fms LM=%.1fms Comb=%.1fms | SUM_GPU=%.1fms\n",
                    B, p_hc, p_gdn, p_gqa, p_shexp, p_t1, p_lm, p_comb, p_hc+p_gdn+p_gqa+p_shexp+p_t1+p_lm+p_comb);
        }
    }

    // Exact State Commit / Rollback after Batched Verify
    void commit_batch(int n_acc, int start_pos) {
        if (n_acc < 1) n_acc = 1;
        if (n_acc > last_batch_B) n_acc = last_batch_B;
        if (mtp.loaded) {
            cl.EnqueueCopyBuffer(q_comp, d_res_hc, mtp.d_last_trunk_hc,
                (size_t)(n_acc - 1) * 8192 * sizeof(float), 0, 8192 * sizeof(float), 0, nullptr, nullptr);
        }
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
        if (mtp.loaded && n_acc > 1) {
            for (int u = 0; u < n_acc - 1; ++u) {
                int32_t next_tid = tok_history[start_pos + u + 1];
                run_mtp_step_internal(next_tid, d_res_hc, (size_t)u * 8192 * sizeof(float), start_pos + u, false, nullptr);
            }
        }
        cl.Finish(q_comp);
    }

    // MTP blk.40 Step using ultra-fast 210 MiB V8 Experts!
    int32_t run_mtp_step_internal(int32_t cur_tid, cl_mem h_src_buf, size_t h_src_byte_off, int mtp_pos, bool predict_token, cl_mem h_out_buf, float* out_margin = nullptr) {
        int D = 2048; float eps = 1e-6f; size_t l256 = 256, g2048 = 2048, g8192 = 8192;
        alignas(32) float h_emb[2048];
        dequant_q8_0_row(tok_embd_q8.data() + (size_t)cur_tid * ((size_t)(hdr.D / 32) * 34), h_emb, hdr.D);
        cl.EnqueueWriteBuffer(q_comp, d_emb, 0, 0, 2048 * sizeof(float), h_emb, 0, nullptr, nullptr);

        cl_mem h_in = h_src_buf;
        if (h_src_byte_off != 0) {
            cl.EnqueueCopyBuffer(q_comp, h_src_buf, d_xn, h_src_byte_off, 0, 8192 * sizeof(float), 0, nullptr, nullptr);
            h_in = d_xn;
        }
        size_t g2w = 2 * 256;
        cl.SetKernelArg(k_mtp_prep, 0, sizeof(cl_mem), &d_emb);
        cl.SetKernelArg(k_mtp_prep, 1, sizeof(cl_mem), &h_in);
        cl.SetKernelArg(k_mtp_prep, 2, sizeof(cl_mem), &mtp.enorm);
        cl.SetKernelArg(k_mtp_prep, 3, sizeof(cl_mem), &mtp.hnorm);
        cl.SetKernelArg(k_mtp_prep, 4, sizeof(cl_mem), &mtp.d_eh_in);
        cl.SetKernelArg(k_mtp_prep, 5, sizeof(float), &eps);
        cl.EnqueueNDRangeKernel(q_comp, k_mtp_prep, 1, nullptr, &g2w, &l256, 0, nullptr, nullptr);

        run_gemm_q8(mtp.eh_proj, mtp.d_eh_in, mtp.d_mtp_hc, 2048, 4096, 4, 1.0f, 0);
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
        if (!predict_token) return 0;

        if (kv_q84 && use_flash_gqa && (mtp_pos + 1) >= 1024) {
            int n_sp = std::min(32, std::max(1, (mtp_pos + 256) / 256));
            size_t g_sp1 = (size_t)(2 * n_sp) * 256;
            cl.SetKernelArg(k_gqa_split1, 0, sizeof(cl_mem), &d_q_out);
            cl.SetKernelArg(k_gqa_split1, 1, sizeof(cl_mem), &mtp.d_k_cache);
            cl.SetKernelArg(k_gqa_split1, 2, sizeof(cl_mem), &mtp.d_v_cache);
            cl.SetKernelArg(k_gqa_split1, 3, sizeof(cl_mem), &d_gqa_part_o);
            cl.SetKernelArg(k_gqa_split1, 4, sizeof(cl_mem), &d_gqa_part_ml);
            cl.SetKernelArg(k_gqa_split1, 5, sizeof(int), &mtp_pos);
            cl.SetKernelArg(k_gqa_split1, 6, sizeof(int), &n_sp);
            cl.EnqueueNDRangeKernel(q_comp, k_gqa_split1, 1, nullptr, &g_sp1, &l256, 0, nullptr, nullptr);

            cl.SetKernelArg(k_gqa_split2, 0, sizeof(cl_mem), &d_gqa_part_o);
            cl.SetKernelArg(k_gqa_split2, 1, sizeof(cl_mem), &d_gqa_part_ml);
            cl.SetKernelArg(k_gqa_split2, 2, sizeof(cl_mem), &d_q_full);
            cl.SetKernelArg(k_gqa_split2, 3, sizeof(cl_mem), &d_attn_mid);
            cl.SetKernelArg(k_gqa_split2, 4, sizeof(int), &n_sp);
            cl.EnqueueNDRangeKernel(q_comp, k_gqa_split2, 1, nullptr, &g16, &l256, 0, nullptr, nullptr);
        } else {
            cl.SetKernelArg(k_gqa_attn_b, 0, sizeof(cl_mem), &d_q_out);
            cl.SetKernelArg(k_gqa_attn_b, 1, sizeof(cl_mem), &d_q_full);
            cl.SetKernelArg(k_gqa_attn_b, 2, sizeof(cl_mem), &mtp.d_k_cache);
            cl.SetKernelArg(k_gqa_attn_b, 3, sizeof(cl_mem), &mtp.d_v_cache);
            cl.SetKernelArg(k_gqa_attn_b, 4, sizeof(cl_mem), &d_attn_mid);
            cl.SetKernelArg(k_gqa_attn_b, 5, sizeof(int), &mtp_pos);
            cl.EnqueueNDRangeKernel(q_comp, k_gqa_attn_b, 1, nullptr, &g16, &l256, 0, nullptr, nullptr);
        }

        run_gemm_q8(mtp.attn_output, d_attn_mid, d_block_out, 2048, 4096, 1, 1.0f, 0);
        int one = 1;
        cl.SetKernelArg(k_hc_comb_b, 0, sizeof(cl_mem), &mtp.d_mtp_hc);
        cl.SetKernelArg(k_hc_comb_b, 1, sizeof(cl_mem), &d_block_out);
        cl.SetKernelArg(k_hc_comb_b, 2, sizeof(cl_mem), &d_lo_inj);
        cl.SetKernelArg(k_hc_comb_b, 3, sizeof(int), &D);
        cl.SetKernelArg(k_hc_comb_b, 4, sizeof(int), &one);
        cl.EnqueueNDRangeKernel(q_comp, k_hc_comb_b, 1, nullptr, &g8192, &l256, 0, nullptr, nullptr);

        // Fast MTP blk.40 MoE: GPU Q8 Router + Lock-Free Spin-Wait 8-Core Zen 3 AVX2 (88-94% acc, ~3ms!)
        alignas(32) float h_fin[2048], y_rot[2048], h_mid[8][512];
        int aidx[8][512], acnt[8];
        BlockQ8Rot q8_fin[8];

        run_hc_mix_on(mtp.d_mtp_hc, mtp.hc_ffn_norm, mtp.hc_ffn_down_inject, mtp.hc_ffn_up, 260, d_cur, 1);

        int b1 = 1; float zero_th = 0.0f; size_t g_rg1 = 32 * 256;
        cl.SetKernelArg(k_router_gemv, 0, sizeof(cl_mem), &mtp.router_q8.buf);
        cl.SetKernelArg(k_router_gemv, 1, sizeof(cl_ulong), &mtp.router_q8.d_off);
        cl.SetKernelArg(k_router_gemv, 2, sizeof(cl_mem), &d_cur);
        cl.SetKernelArg(k_router_gemv, 3, sizeof(cl_mem), &d_router_logits);
        cl.EnqueueNDRangeKernel(q_comp, k_router_gemv, 1, nullptr, &g_rg1, &l256, 0, nullptr, nullptr);

        cl.SetKernelArg(k_router_build, 0, sizeof(cl_mem), &d_router_logits);
        cl.SetKernelArg(k_router_build, 1, sizeof(cl_mem), &d_mtp_slots_neg1);
        cl.SetKernelArg(k_router_build, 2, sizeof(cl_mem), &d_router_out);
        cl.SetKernelArg(k_router_build, 3, sizeof(cl_mem), &d_t1_meta);
        cl.SetKernelArg(k_router_build, 4, sizeof(int), &b1);
        cl.SetKernelArg(k_router_build, 5, sizeof(float), &zero_th);
        cl.EnqueueNDRangeKernel(q_comp, k_router_build, 1, nullptr, &l256, &l256, 0, nullptr, nullptr);

        cl_event mtp_rb_ev = nullptr;
        cl.EnqueueReadBuffer(q_comp, d_cur, 0, 0, 2048 * sizeof(float), h_fin, 0, nullptr, nullptr);
        cl.EnqueueReadBuffer(q_comp, d_router_out, 0, 0, 64 * sizeof(int32_t), h_router_out, 0, nullptr, &mtp_rb_ev);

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
        if (mtp_rb_ev) { cl.WaitForEvents(1, &mtp_rb_ev); cl.ReleaseEvent(mtp_rb_ev); }

        int te[8]; float tw[8];
        for (int k = 0; k < 8; ++k) { te[k] = h_router_out[k]; memcpy(&tw[k], &h_router_out[32 + k], 4); }
        rotate_and_quantize_q8_2048(h_fin, q8_fin);
        memset(y_rot, 0, sizeof(y_rot));
        const uint8_t* eb = mtp.exps_v8_ram.data();
        // Exact Top-256 on MTP blk.40 (1 layer only -> +0.2ms, preserves 88-94% MTP-1 acceptance!)
        const int sk = std::max(256, sparse_k);
        cpu_pool.run([&](int tid, int nt_p) {
            int i0 = (4096 * tid) / nt_p, i1 = (4096 * (tid + 1)) / nt_p;
            for (int ii = i0; ii < i1; ++ii) {
                int j = ii >> 9, r = ii & 511;
                const uint8_t* ep = eb + (uint64_t)te[j] * exp_stride;
                const BlockQ8Rot* ys[1] = { q8_fin };
                float gv[1], uv[1];
                if (is_v12) {
                    dot_v12_q8_avx2_multi(ep + (size_t)r * row_bytes, ys, 1, gv);
                    dot_v12_q8_avx2_multi(ep + mat_bytes + (size_t)r * row_bytes, ys, 1, uv);
                } else {
                    dot_v8_q8_avx2_multi(ep + (size_t)r * row_bytes, ys, 1, gv);
                    dot_v8_q8_avx2_multi(ep + mat_bytes + (size_t)r * row_bytes, ys, 1, uv);
                }
                h_mid[j][r] = (gv[0] / (1.0f + expf(-gv[0]))) * uv[0];
            }
        });
        for (int j = 0; j < 8; ++j) {
            for (int r = 0; r < 512; ++r) aidx[j][r] = r;
            if (sk < 512) {
                const float* hm = h_mid[j];
                std::nth_element(aidx[j], aidx[j] + sk, aidx[j] + 512, [&](int a, int b) { return fabsf(hm[a]) > fabsf(hm[b]); });
            }
            acnt[j] = sk;
        }
        cpu_pool.run([&](int tid, int nt_p) {
            for (int b = tid; b < 8; b += nt_p) {
                float* y_blk = y_rot + b * 256;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t* ep_d = eb + (uint64_t)te[j] * exp_stride + 2 * mat_bytes + (size_t)b * blk_bytes;
                    float ew_div32 = tw[j] * (1.0f / 32.0f);
                    int ac = acnt[j];
                    for (int a = 0; a < ac; ++a) {
                        int r = aidx[j][a];
                        float hv = h_mid[j][r] * ew_div32;
                        if (is_v12) accum_v12_down_block_avx2_multi(ep_d + (size_t)r * row_bytes, &hv, &y_blk, 1);
                        else        accum_v8_down_block_avx2_multi (ep_d + (size_t)r * row_bytes, &hv, &y_blk, 1);
                    }
                }
            }
        });
        fwht_2048_avx2(y_rot);
        for (int i = 0; i < 2048; ++i) y_rot[i] *= (float)HYDRA_V8_HSIGNS_2048[i];

        cl.EnqueueWriteBuffer(q_comp, d_cpu_moe, 0, 0, 2048 * sizeof(float), y_rot, 0, nullptr, nullptr);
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

        run_hc_mix_on(mtp.d_mtp_hc, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, 256, d_cur, 1);
        run_lm_head_and_lora(d_cur, d_logits, 1);

        int n_parts = 256; size_t g_am1 = 256 * 256;
        cl.SetKernelArg(k_argm1, 0, sizeof(cl_mem), &d_logits);
        cl.SetKernelArg(k_argm1, 1, sizeof(cl_mem), &mtp.d_argmax_val);
        cl.SetKernelArg(k_argm1, 2, sizeof(cl_mem), &mtp.d_argmax_idx);
        cl.SetKernelArg(k_argm1, 3, sizeof(cl_mem), &mtp.d_argmax_val2);
        cl.SetKernelArg(k_argm1, 4, sizeof(int), &hdr.V);
        cl.EnqueueNDRangeKernel(q_comp, k_argm1, 1, nullptr, &g_am1, &l256, 0, nullptr, nullptr);

        cl.SetKernelArg(k_argm2, 0, sizeof(cl_mem), &mtp.d_argmax_val);
        cl.SetKernelArg(k_argm2, 1, sizeof(cl_mem), &mtp.d_argmax_idx);
        cl.SetKernelArg(k_argm2, 2, sizeof(cl_mem), &mtp.d_argmax_val2);
        cl.SetKernelArg(k_argm2, 3, sizeof(cl_mem), &mtp.d_argmax_out);
        cl.SetKernelArg(k_argm2, 4, sizeof(int), &n_parts);
        cl.EnqueueNDRangeKernel(q_comp, k_argm2, 1, nullptr, &l256, &l256, 0, nullptr, nullptr);

        int32_t res_pair[2] = {0, 0};
        cl.EnqueueReadBuffer(q_comp, mtp.d_argmax_out, 1, 0, 2 * sizeof(int32_t), res_pair, 0, nullptr, nullptr);
        if (out_margin) memcpy(out_margin, &res_pair[1], sizeof(float));
        return res_pair[0];
    }

    int mtp_draft(int32_t cur_tid, int mtp_start_pos, int n_draft, int32_t* out_drafts) {
        if (!mtp.loaded || n_draft <= 0) return 0;
        if (n_draft > 3) n_draft = 3;
        int32_t tok = cur_tid;
        cl_mem h_cur = mtp.d_last_trunk_hc;
        for (int k = 0; k < n_draft; ++k) {
            if (mtp_start_pos + k >= max_ctx - 2) return k;
            tok = run_mtp_step_internal(tok, h_cur, 0, mtp_start_pos + k, true, mtp.d_mtp_hc, nullptr);
            out_drafts[k] = tok;
            h_cur = mtp.d_mtp_hc;
        }
        return n_draft;
    }

    // Logit-Margin-Gated Adaptive MTP: always drafts tok #1, extends to k=2,3 ONLY when confidence margin >= thresh!
    int mtp_draft_adaptive(int32_t cur_tid, int mtp_start_pos, int max_draft, float margin_thresh, int32_t* out_drafts) {
        if (!mtp.loaded || max_draft <= 0) return 0;
        if (max_draft > 3) max_draft = 3;
        int32_t tok = cur_tid;
        cl_mem h_cur = mtp.d_last_trunk_hc;
        int got = 0;
        for (int k = 0; k < max_draft; ++k) {
            if (mtp_start_pos + k >= max_ctx - 2) break;
            float margin = 0.0f;
            tok = run_mtp_step_internal(tok, h_cur, 0, mtp_start_pos + k, true, mtp.d_mtp_hc, &margin);
            out_drafts[got++] = tok;
            h_cur = mtp.d_mtp_hc;
            if (margin < margin_thresh) break;
        }
        return got;
    }

    bool load_mtp(const char* mtp_path) {
        FILE* f = fopen(mtp_path, "rb");
        if (!f) { fprintf(stderr, "[Hydra8] Cannot open MTP %s\n", mtp_path); return false; }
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

        // Keep MTP blk.40 Core in exact Q8_0 (only +24 MiB VRAM) to preserve 88-94% MTP-1 acceptance!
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
        mtp.router_q8 = upload_f32_as_q8_soa((const float*)rbuf.data(), rde.d0, rde.d1);
        fclose(f);

        // Load compact MTP experts (v12 312 MiB or v8 210 MiB matching active engine format!)
        std::string sp(mtp_path);
        size_t sl = sp.find_last_of("\\/");
        std::string mtp_exps_fn = is_v12 ? "qwen4_35b_mtp_exps_v12.bin" : "qwen4_35b_mtp_exps_v8.bin";
        std::string v8_mtp_exps = (sl != std::string::npos ? sp.substr(0, sl + 1) : "") + mtp_exps_fn;
        FILE* fm = fopen(v8_mtp_exps.c_str(), "rb");
        if (!fm) { fprintf(stderr, "[Hydra] Missing %s\n", v8_mtp_exps.c_str()); return false; }
        size_t exps_sz = 256ull * (size_t)exp_stride;
        mtp.exps_v8_ram.resize(exps_sz);
        if (fread(mtp.exps_v8_ram.data(), 1, exps_sz, fm) != exps_sz) { fclose(fm); return false; }
        fclose(fm);
        total_ram_bytes += exps_sz;

        mtp.d_k_cache       = alloc_gpu((size_t)max_ctx * k_tok_bytes);
        mtp.d_v_cache       = alloc_gpu((size_t)max_ctx * v_tok_bytes);
        mtp.d_eh_in         = alloc_gpu(4 * 4096 * sizeof(float));
        mtp.d_mtp_hc        = alloc_gpu(8192 * sizeof(float));
        mtp.d_last_trunk_hc = alloc_gpu(8192 * sizeof(float));
        mtp.d_argmax_val    = alloc_gpu(256 * sizeof(float));
        mtp.d_argmax_val2   = alloc_gpu(256 * sizeof(float));
        mtp.d_argmax_idx    = alloc_gpu(256 * sizeof(int32_t));
        mtp.d_argmax_out    = alloc_gpu(2 * sizeof(int32_t));
        mtp.loaded = true;
        fprintf(stderr, "[Hydra%s] MTP blk.40 (%s %.0f MiB) loaded! Total VRAM=%.2f GiB | Total RAM=%.2f GiB\n",
                is_v12 ? "12" : "8", is_v12 ? "VQ512+Res1b" : "VQ512", (double)exps_sz / (1024.0*1024.0),
                (double)total_vram_bytes / (1024.0*1024.0*1024.0), (double)total_ram_bytes / (1024.0*1024.0*1024.0));
        return true;
    }

    void reset_state() {
        tok_history.clear();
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

    ~Hydra8Engine() {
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
        cpu_pool.shutdown();
        if (h_ram_pool) _aligned_free(h_ram_pool);
        if (d_vram_pool) cl.ReleaseMemObject(d_vram_pool);
        if (q_comp) cl.ReleaseCommandQueue(q_comp);
        if (q_dma)  cl.ReleaseCommandQueue(q_dma);
        if (prog)   cl.ReleaseProgram(prog);
        if (ctx)    cl.ReleaseContext(ctx);
    }
};

// ============================================================================
// C ABI Exports (100% Drop-In Compatible with HYDRA v7.3 + HYDRA v8 Extensions)
// ============================================================================
EXPORT void* hydra7_load(
    const char* core_path, const char* experts_v8_path, const char* ple_path,
    int max_ctx, int vram_slots, int vram_unused, int ram_slots, int ram_unused, int threads)
{
    auto* eng = new Hydra8Engine();
    eng->max_ctx = max_ctx; eng->threads = std::max(1, threads);
    eng->vram_cap = std::max(0, vram_slots + vram_unused);
    eng->ram_cap  = std::max(64, ram_slots + ram_unused);
    for (int w = 0; w < NUM_IO_WORKERS; ++w) eng->h_exp_io[w] = INVALID_HANDLE_VALUE;
    for (int w = 0; w < 4; ++w) { eng->h_ple_io[w] = INVALID_HANDLE_VALUE; eng->ple_io_bufs[w] = nullptr; }
    memset(eng->exp_tier, 0, sizeof(eng->exp_tier));
    for (int i = 0; i < Hydra8Engine::N_EXPS_TOTAL; ++i) eng->exp_slot[i] = -1;
    memset(eng->exp_freq, 0, sizeof(eng->exp_freq));
    memset(eng->exp_ts, 0, sizeof(eng->exp_ts));
    memset(eng->exp_inflight, 0, sizeof(eng->exp_inflight));

    // Auto-detect HYDRA v12 (3.25 bpw, 1,277,952 B/exp) vs HYDRA v8 (2.19 bpw, 860,160 B/exp) from file size!
    {
        WIN32_FILE_ATTRIBUTE_DATA fad{};
        if (GetFileAttributesExA(experts_v8_path, GetFileExInfoStandard, &fad)) {
            uint64_t fsz = ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
            if (fsz == 10240ull * V12_EXP_STRIDE) {
                eng->is_v12     = true;
                eng->exp_stride = V12_EXP_STRIDE;
                eng->mat_bytes  = V12_MAT_BYTES;
                eng->row_bytes  = 832;
                eng->blk_bytes  = 104;
            }
        }
    }

    FILE* fc = fopen(core_path, "rb");
    if (!fc) { delete eng; return nullptr; }
    if (fread(&eng->hdr, sizeof(CoreHeader), 1, fc) != 1 || memcmp(eng->hdr.magic, "HYDRA7Q4", 8) != 0) { fclose(fc); delete eng; return nullptr; }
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
    fprintf(stderr, "[Hydra8] Selected Dedicated GPU: %s (%.2f GiB VRAM, Vega 8 = 0%%)\n", dname, (double)gmem / (1024.0*1024.0*1024.0));

    cl_int err = 0;
    eng->cl.hw_prof = (getenv("HYDRA_HW_PROF") != nullptr);
    cl_command_queue_properties qprop = eng->cl.hw_prof ? CL_QUEUE_PROFILING_ENABLE : 0;
    eng->ctx    = eng->cl.CreateContext(nullptr, 1, &chosen, nullptr, nullptr, &err);
    eng->q_comp = eng->cl.CreateCommandQueue(eng->ctx, chosen, qprop, &err);
    eng->q_dma  = eng->cl.CreateCommandQueue(eng->ctx, chosen, 0, &err);

    const char* srcs[11] = { QWEN4_HYDRA_CL_PART1, QWEN4_HYDRA_CL_PART2, QWEN4_HYDRA_CL_PART3, QWEN4_HYDRA_CL_PART4, QWEN4_HYDRA_CL_V8_PART5, QWEN4_HYDRA_CL_V8_PART5B, QWEN4_HYDRA_CL_V8_PART6, QWEN4_HYDRA_CL_V8_PART7, QWEN4_HYDRA_CL_V12_PART8, QWEN4_HYDRA_CL_V14_PART9, QWEN4_HYDRA_CL_V15_PART10 };
    size_t slens[11] = { strlen(srcs[0]), strlen(srcs[1]), strlen(srcs[2]), strlen(srcs[3]), strlen(srcs[4]), strlen(srcs[5]), strlen(srcs[6]), strlen(srcs[7]), strlen(srcs[8]), strlen(srcs[9]), strlen(srcs[10]) };
    eng->prog = eng->cl.CreateProgramWithSource(eng->ctx, 11, srcs, slens, &err);
    err = eng->cl.BuildProgram(eng->prog, 1, &chosen, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0; eng->cl.GetProgramBuildInfo(eng->prog, chosen, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string blog(log_sz, '\0'); eng->cl.GetProgramBuildInfo(eng->prog, chosen, CL_PROGRAM_BUILD_LOG, log_sz, blog.data(), nullptr);
        fprintf(stderr, "OpenCL build FAILED (%d):\n%s\n", err, blog.c_str());
        fclose(fc); delete eng; return nullptr;
    }

#define MK_K(var, name) eng->var = eng->cl.CreateKernel(eng->prog, name, &err); if (err != CL_SUCCESS) { fprintf(stderr, "Kernel %s failed %d\n", name, err); fclose(fc); delete eng; return nullptr; }
    MK_K(k_gemm_q8_b,     "gemm_q8_soa_batch");
    MK_K(k_gemm_q8_b_lds, "gemm_q8_soa_batch_lds");
    MK_K(k_gemm_q4_b,     "gemm_q4_soa_batch");
    MK_K(k_gemm_q4_b_lds, "gemm_q4_soa_batch_lds");
    MK_K(k_gemm_q4_1wg,   "gemm_q4_soa_1wg_row");
    MK_K(k_hc_up_fused,   "hc_up_gate_mean_q4_fused");
    MK_K(k_gemm_q4_p,     "gemm_q4_soa_prefill");
    MK_K(k_gemm_q8_p,     "gemm_q8_soa_prefill");
    MK_K(k_hc_up_fused_p, "hc_up_gate_mean_q4_fused_prefill");
    MK_K(k_ple_conv_p,    "ple_conv_inject_prefill");
    MK_K(k_gdn_conv_p,    "gdn_conv1d_silu_prefill");
    MK_K(k_gemv_f32_b,    "gemv_f32_batch");
    MK_K(k_lora_add_b,    "lora_f16_add_batch");
    MK_K(k_argm1,         "argmax_top2_stage1");
    MK_K(k_argm2,         "argmax_top2_stage2");
    MK_K(k_router_gemv,   "router_gemv_q8_32wg");
    MK_K(k_router_build,  "router_top8_build_t1_meta");
    MK_K(k_fwht_b,        "fwht_2048_sign_batch");
    MK_K(k_fwht_unrot_sum,"fwht_2048_unrotate_sum_batch");
    MK_K(k_v8_gu,         eng->is_v12 ? "moe_v12_gate_up_batch"    : "moe_v8_gate_up_batch");
    MK_K(k_v8_topk,       "moe_v8_topk_select");
    MK_K(k_v8_down,       eng->is_v12 ? "moe_v12_down_sparse_batch": "moe_v8_down_sparse_batch");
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
    eng->kv_q84 = (getenv("HYDRA_KV_F16") == nullptr);
    eng->use_flash_gqa = (getenv("HYDRA_GQA_SERIAL") == nullptr);
    eng->k_tok_bytes = eng->kv_q84 ? 544 : 1024;
    eng->v_tok_bytes = eng->kv_q84 ? 288 : 1024;

    MK_K(k_gqa_qk_b,      eng->kv_q84 ? "gqa_qknorm_imrope_kvwrite_batch_q84" : "gqa_qknorm_imrope_kvwrite_batch_f16");
    MK_K(k_gqa_attn_b,    eng->kv_q84 ? "gqa_attn_sigmoid_gate_batch_q84"     : "gqa_attn_sigmoid_gate_batch_f16");
    MK_K(k_gqa_split1,    "gqa_flash_splitk_stage1_q84");
    MK_K(k_gqa_split2,    "gqa_flash_splitk_stage2_q84");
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
    auto upload_q4  = [&](const std::string& nm) -> Q8SoA  { const DirEntry& de = read_entry(nm); return eng->upload_q4_soa(rbuf.data(), de.d0, de.d1); };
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

    eng->d_cb512  = eng->alloc_gpu(sizeof(HYDRA_V8_CB512), HYDRA_V8_CB512);
    eng->d_hsigns = eng->alloc_gpu(sizeof(HYDRA_V8_HSIGNS_2048), HYDRA_V8_HSIGNS_2048);

    { const DirEntry& de = read_entry("token_embd.weight"); eng->tok_embd_q8 = rbuf; eng->total_ram_bytes += de.nbytes; }
    const bool lm_q8   = (getenv("HYDRA_LM_Q8") != nullptr);
    const bool core_q8 = (getenv("HYDRA_CORE_Q8") != nullptr);
    auto upload_core = [&](const std::string& nm) -> Q8SoA { return core_q8 ? upload_q8(nm) : upload_q4(nm); };
    eng->d_output      = lm_q8 ? upload_q8("output.weight") : upload_q4("output.weight");
    eng->d_out_hc_norm = upload_raw("output_hc_norm.weight");
    eng->d_out_hc_down = upload_q4 ("output_hc_down.weight");
    eng->d_out_hc_up   = upload_q4 ("output_hc_up.weight");
    if (dir_map.count("output.weight.lora_a") && dir_map.count("output.weight.lora_b")) {
        eng->d_lora_a   = upload_f16_as_f32("output.weight.lora_a");
        eng->d_lora_b   = upload_raw("output.weight.lora_b");
        eng->lora_rank  = (int)dir_map["output.weight.lora_a"].d1;
        eng->lora_scale = (float)eng->hdr.lora_alpha / (float)eng->lora_rank;
    }

    for (int l = 0; l < eng->hdr.L; ++l) {
        LayerGPU& ly = eng->layers[l];
        ly.is_recr = eng->hdr.is_recr[l] != 0;
        std::string p = "blk." + std::to_string(l) + ".";
        if (l == 1) {
            ly.ple_key = upload_q8(p + "ple_key.weight"); ly.ple_value = upload_q8(p + "ple_value.weight");
            ly.ple_norm_key = upload_raw(p + "ple_norm_key.weight"); ly.ple_norm_query = upload_raw(p + "ple_norm_query.weight");
            ly.ple_norm_conv = upload_raw(p + "ple_norm_conv.weight"); ly.ple_conv1d = upload_bf16_as_f32(p + "ple_conv1d.weight");
        }
        ly.hc_attn_norm = upload_raw(p + "hc_attn_norm.weight");
        ly.hc_attn_down_inject = upload_q4(p + "hc_attn_down_inject.weight");
        ly.hc_attn_up = upload_q4(p + "hc_attn_up.weight");
        if (ly.is_recr) {
            ly.attn_qkv_gate = upload_core(p + "attn_qkv_gate.weight"); ly.ssm_beta_alpha = upload_q8(p + "ssm_beta_alpha.weight");
            ly.ssm_dt = upload_raw(p + "ssm_dt.bias"); ly.ssm_a = upload_raw(p + "ssm_a");
            ly.ssm_conv1d = upload_raw(p + "ssm_conv1d.weight"); ly.ssm_norm = upload_raw(p + "ssm_norm.weight");
            ly.ssm_out = upload_core(p + "ssm_out.weight");
            ly.d_conv_state   = eng->alloc_gpu(3 * 8192 * 4);
            ly.d_conv_snaps   = eng->alloc_gpu(MAX_B * 3 * 8192 * 4);
            ly.d_ssm_state    = eng->alloc_gpu(32 * 128 * 128 * 4);
            ly.d_ssm_bak      = eng->alloc_gpu(32 * 128 * 128 * 4);
            ly.d_conv_out_bak = eng->alloc_gpu(MAX_B * 8192 * 4);
            ly.d_ba_bak       = eng->alloc_gpu(MAX_B * 64 * 4);
        } else {
            ly.attn_q = upload_core(p + "attn_q.weight"); ly.attn_q_norm = upload_raw(p + "attn_q_norm.weight");
            ly.attn_k = upload_core(p + "attn_k.weight"); ly.attn_k_norm = upload_raw(p + "attn_k_norm.weight");
            ly.attn_v = upload_core(p + "attn_v.weight"); ly.attn_output = upload_core(p + "attn_output.weight");
            ly.d_k_cache = eng->alloc_gpu((size_t)max_ctx * eng->k_tok_bytes);
            ly.d_v_cache = eng->alloc_gpu((size_t)max_ctx * eng->v_tok_bytes);
        }
        ly.hc_ffn_norm = upload_raw(p + "hc_ffn_norm.weight");
        ly.hc_ffn_down_inject = upload_q4(p + "hc_ffn_down_inject.weight");
        ly.hc_ffn_up = upload_q4(p + "hc_ffn_up.weight");
        ly.shexp_gate = upload_core(p + "ffn_gate_shexp.weight"); ly.shexp_up = upload_core(p + "ffn_up_shexp.weight");
        ly.shexp_down = upload_core(p + "ffn_down_shexp.weight"); ly.shexp_gate_inp = upload_raw(p + "ffn_gate_inp_shexp.weight");
        const DirEntry& rde = read_entry(p + "ffn_gate_inp.weight");
        ly.router_q8 = eng->upload_f32_as_q8_soa((const float*)rbuf.data(), rde.d0, rde.d1);
        std::vector<int32_t> neg1_256(256, -1);
        ly.d_slot_table = eng->alloc_gpu(256 * sizeof(int32_t), neg1_256.data());
    }
    fclose(fc);

    eng->d_ple_conv_hist  = eng->alloc_gpu(9 * 8192 * 4);
    eng->d_ple_conv_snaps = eng->alloc_gpu(MAX_B * 9 * 8192 * 4);
    eng->d_emb         = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_res_hc      = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_xn          = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_lo_inj      = eng->alloc_gpu(MAX_PB * 260 * 4);
    eng->d_lo_pack     = eng->alloc_gpu(MAX_PB * 256 * 4);
    eng->d_hc_gate     = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_cur         = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_cur_rot     = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_qkvz        = eng->alloc_gpu(MAX_PB * 12288 * 4);
    eng->d_ba          = eng->alloc_gpu(MAX_PB * 64 * 4);
    eng->d_conv_out    = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_attn_mid    = eng->alloc_gpu(MAX_PB * 4096 * 4);
    eng->d_block_out   = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_q_full      = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_k_raw       = eng->alloc_gpu(MAX_PB * 512 * 4);
    eng->d_v_raw       = eng->alloc_gpu(MAX_PB * 512 * 4);
    eng->d_q_out       = eng->alloc_gpu(MAX_PB * 4096 * 4);
    eng->d_gqa_part_o  = eng->alloc_gpu(MAX_B * 16 * 32 * 256 * sizeof(float));
    eng->d_gqa_part_ml = eng->alloc_gpu(MAX_B * 16 * 32 * 2 * sizeof(float));
    eng->d_ple_emb     = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_ple_key     = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_ple_val     = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_ple_kn      = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_ple_qn      = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_ple_gated   = eng->alloc_gpu(MAX_PB * 8192 * 4);
    eng->d_moe_out     = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_moe_rot     = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_moe_rot_parts = eng->alloc_gpu(MAX_B * 8 * 2048 * 4);
    eng->d_cpu_moe     = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_h_mid_batch = eng->alloc_gpu(MAX_B * 8 * 512 * 4);
    eng->d_router_logits = eng->alloc_gpu(MAX_PB * 256 * sizeof(float));
    eng->d_router_out    = eng->alloc_gpu(96 * sizeof(int32_t));
    eng->d_t1_meta       = eng->alloc_gpu(420 * sizeof(int32_t));
    eng->d_t1_cur_rot    = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_t1_moe_tmp    = eng->alloc_gpu(MAX_B * 2048 * 4);
    eng->d_t1_rlog       = eng->alloc_gpu(MAX_B * 256 * 4);
    { std::vector<int32_t> neg1_256(256, -1); eng->d_mtp_slots_neg1 = eng->alloc_gpu(256 * sizeof(int32_t), neg1_256.data()); }
    eng->d_t1_act_idx  = eng->alloc_gpu(MAX_B * 8 * 512 * sizeof(int));
    eng->d_t1_act_val  = eng->alloc_gpu(MAX_B * 8 * 512 * sizeof(float));
    eng->d_t1_act_cnt  = eng->alloc_gpu(MAX_B * 8 * sizeof(int));
    eng->d_shexp_g     = eng->alloc_gpu(MAX_PB * 512 * 4);
    eng->d_shexp_u     = eng->alloc_gpu(MAX_PB * 512 * 4);
    eng->d_shexp_out   = eng->alloc_gpu(MAX_PB * 2048 * 4);
    eng->d_logits      = eng->alloc_gpu((size_t)MAX_B * (size_t)eng->hdr.V * 4);
    eng->d_lora_mid    = eng->alloc_gpu(MAX_PB * 64 * 4);
    if (const char* pbe = getenv("HYDRA_PREFILL_B")) {
        eng->prefill_b = std::max(4, std::min(MAX_PB, atoi(pbe)));
    }

    if (eng->vram_cap > 0) {
        eng->d_vram_pool = eng->alloc_gpu((size_t)eng->vram_cap * (size_t)eng->exp_stride);
        eng->vram_owner.assign(eng->vram_cap, -1);
    }
    eng->cpu_pool.start(eng->threads);
    size_t rb = (size_t)eng->ram_cap * (size_t)eng->exp_stride;
    eng->h_ram_pool = (uint8_t*)_aligned_malloc(rb, 4096);
    eng->ram_owner.assign(eng->ram_cap, -1);
    eng->total_ram_bytes += rb;

    for (int w = 0; w < 4; ++w) {
        eng->ple_io_bufs[w] = (uint8_t*)_aligned_malloc(8192, 4096);
        eng->h_ple_io[w] = CreateFileA(ple_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (eng->h_ple_io[w] == INVALID_HANDLE_VALUE) { delete eng; return nullptr; }
        eng->ple_workers[w] = std::thread(&Hydra8Engine::ple_worker_loop, eng, w);
    }
    for (int w = 0; w < NUM_IO_WORKERS; ++w) {
        eng->h_exp_io[w] = CreateFileA(experts_v8_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (eng->h_exp_io[w] == INVALID_HANDLE_VALUE) { delete eng; return nullptr; }
        eng->io_threads[w] = std::thread(&Hydra8Engine::io_worker_loop, eng, w);
    }

    eng->reset_state();
    eng->stats.vram_bytes = eng->total_vram_bytes; eng->stats.ram_bytes = eng->total_ram_bytes;
    fprintf(stderr, "[Hydra%s] Ready! Unified %s+Sparse50 | VRAM=%.2f GiB (T1=%d) | RAM=%.2f GiB (T2=%d) -> %.1f%% of 35B in memory!\n",
            eng->is_v12 ? "12" : "8", eng->is_v12 ? "VQ512+Res1b(3.25b)" : "VQ512(2.19b)",
            (double)eng->total_vram_bytes / (1024.0*1024.0*1024.0), eng->vram_cap,
            (double)eng->total_ram_bytes  / (1024.0*1024.0*1024.0), eng->ram_cap,
            100.0 * (double)(eng->vram_cap + eng->ram_cap) / 10240.0);
    return eng;
}

struct StateSnapshot {
    int n_pos = 0;
    bool kv_q84 = true;
    size_t k_tok_bytes = 544;
    size_t v_tok_bytes = 288;
    std::vector<int32_t> tok_history;
    std::vector<float> ple_conv_hist;
    std::vector<std::vector<float>> conv_states;
    std::vector<std::vector<float>> ssm_states;
    std::vector<std::vector<uint8_t>> k_caches;
    std::vector<std::vector<uint8_t>> v_caches;
    bool has_mtp = false;
    std::vector<float> mtp_last_trunk_hc;
    std::vector<uint8_t> mtp_k_cache;
    std::vector<uint8_t> mtp_v_cache;
};

EXPORT void* hydra7_save_state(void* h, int n_pos) {
    auto* eng = (Hydra8Engine*)h;
    if (!eng || n_pos < 0 || n_pos > eng->max_ctx) return nullptr;
    auto* s = new StateSnapshot();
    s->n_pos = n_pos;
    s->kv_q84 = eng->kv_q84;
    s->k_tok_bytes = eng->k_tok_bytes;
    s->v_tok_bytes = eng->v_tok_bytes;
    s->tok_history = eng->tok_history;
    if ((int)s->tok_history.size() > n_pos) s->tok_history.resize(n_pos);
    s->ple_conv_hist.resize(9 * 8192);
    eng->cl.EnqueueReadBuffer(eng->q_comp, eng->d_ple_conv_hist, 0, 0, s->ple_conv_hist.size() * 4, s->ple_conv_hist.data(), 0, nullptr, nullptr);
    s->conv_states.resize(eng->hdr.L);
    s->ssm_states.resize(eng->hdr.L);
    s->k_caches.resize(eng->hdr.L);
    s->v_caches.resize(eng->hdr.L);
    const size_t k_bytes = (size_t)n_pos * eng->k_tok_bytes;
    const size_t v_bytes = (size_t)n_pos * eng->v_tok_bytes;
    for (int l = 0; l < eng->hdr.L; ++l) {
        if (eng->layers[l].is_recr) {
            s->conv_states[l].resize(3 * 8192);
            s->ssm_states[l].resize(32 * 128 * 128);
            eng->cl.EnqueueReadBuffer(eng->q_comp, eng->layers[l].d_conv_state, 0, 0, s->conv_states[l].size() * 4, s->conv_states[l].data(), 0, nullptr, nullptr);
            eng->cl.EnqueueReadBuffer(eng->q_comp, eng->layers[l].d_ssm_state,  0, 0, s->ssm_states[l].size()  * 4, s->ssm_states[l].data(),  0, nullptr, nullptr);
        } else if (n_pos > 0) {
            s->k_caches[l].resize(k_bytes);
            s->v_caches[l].resize(v_bytes);
            eng->cl.EnqueueReadBuffer(eng->q_comp, eng->layers[l].d_k_cache, 0, 0, k_bytes, s->k_caches[l].data(), 0, nullptr, nullptr);
            eng->cl.EnqueueReadBuffer(eng->q_comp, eng->layers[l].d_v_cache, 0, 0, v_bytes, s->v_caches[l].data(), 0, nullptr, nullptr);
        }
    }
    if (eng->mtp.loaded) {
        s->has_mtp = true;
        s->mtp_last_trunk_hc.resize(8192);
        eng->cl.EnqueueReadBuffer(eng->q_comp, eng->mtp.d_last_trunk_hc, 0, 0, 8192 * 4, s->mtp_last_trunk_hc.data(), 0, nullptr, nullptr);
        if (n_pos > 0) {
            s->mtp_k_cache.resize(k_bytes);
            s->mtp_v_cache.resize(v_bytes);
            eng->cl.EnqueueReadBuffer(eng->q_comp, eng->mtp.d_k_cache, 0, 0, k_bytes, s->mtp_k_cache.data(), 0, nullptr, nullptr);
            eng->cl.EnqueueReadBuffer(eng->q_comp, eng->mtp.d_v_cache, 0, 0, v_bytes, s->mtp_v_cache.data(), 0, nullptr, nullptr);
        }
    }
    eng->cl.Finish(eng->q_comp);
    return s;
}

EXPORT void hydra7_restore_state(void* h, void* snap_ptr) {
    auto* eng = (Hydra8Engine*)h;
    auto* s = (StateSnapshot*)snap_ptr;
    if (!eng || !s || s->kv_q84 != eng->kv_q84) return;
    eng->tok_history = s->tok_history;
    eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->d_ple_conv_hist, 0, 0, s->ple_conv_hist.size() * 4, s->ple_conv_hist.data(), 0, nullptr, nullptr);
    const size_t k_bytes = (size_t)s->n_pos * s->k_tok_bytes;
    const size_t v_bytes = (size_t)s->n_pos * s->v_tok_bytes;
    for (int l = 0; l < eng->hdr.L; ++l) {
        if (eng->layers[l].is_recr) {
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->layers[l].d_conv_state, 0, 0, s->conv_states[l].size() * 4, s->conv_states[l].data(), 0, nullptr, nullptr);
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->layers[l].d_ssm_state,  0, 0, s->ssm_states[l].size()  * 4, s->ssm_states[l].data(),  0, nullptr, nullptr);
        } else if (s->n_pos > 0) {
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->layers[l].d_k_cache, 0, 0, k_bytes, s->k_caches[l].data(), 0, nullptr, nullptr);
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->layers[l].d_v_cache, 0, 0, v_bytes, s->v_caches[l].data(), 0, nullptr, nullptr);
        }
    }
    if (s->has_mtp && eng->mtp.loaded) {
        eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->mtp.d_last_trunk_hc, 0, 0, 8192 * 4, s->mtp_last_trunk_hc.data(), 0, nullptr, nullptr);
        if (s->n_pos > 0) {
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->mtp.d_k_cache, 0, 0, k_bytes, s->mtp_k_cache.data(), 0, nullptr, nullptr);
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->mtp.d_v_cache, 0, 0, v_bytes, s->mtp_v_cache.data(), 0, nullptr, nullptr);
        }
    }
    eng->cl.Finish(eng->q_comp);
}

EXPORT int hydra7_save_state_file(void* snap_ptr, const char* path) {
    auto* s = (StateSnapshot*)snap_ptr;
    if (!s || !path) return 0;
    FILE* f = fopen(path, "wb");
    if (!f) return 0;
    const char magic[8] = {'H','Y','D','S','N','A','P', s->kv_q84 ? '3' : '2'};
    int32_t L = (int32_t)s->conv_states.size();
    int32_t n_tok = (int32_t)s->tok_history.size();
    int32_t has_m = s->has_mtp ? 1 : 0;
    fwrite(magic, 1, 8, f);
    fwrite(&s->n_pos, 4, 1, f);
    fwrite(&L, 4, 1, f);
    fwrite(&n_tok, 4, 1, f);
    fwrite(&has_m, 4, 1, f);
    if (n_tok > 0) fwrite(s->tok_history.data(), 4, (size_t)n_tok, f);
    fwrite(s->ple_conv_hist.data(), 4, s->ple_conv_hist.size(), f);
    for (int l = 0; l < L; ++l) {
        int32_t is_r = s->conv_states[l].empty() ? 0 : 1;
        fwrite(&is_r, 4, 1, f);
        if (is_r) {
            fwrite(s->conv_states[l].data(), 4, s->conv_states[l].size(), f);
            fwrite(s->ssm_states[l].data(), 4, s->ssm_states[l].size(), f);
        } else if (!s->k_caches[l].empty()) {
            fwrite(s->k_caches[l].data(), 1, s->k_caches[l].size(), f);
            fwrite(s->v_caches[l].data(), 1, s->v_caches[l].size(), f);
        }
    }
    if (has_m) {
        fwrite(s->mtp_last_trunk_hc.data(), 4, 8192, f);
        if (!s->mtp_k_cache.empty()) {
            fwrite(s->mtp_k_cache.data(), 1, s->mtp_k_cache.size(), f);
            fwrite(s->mtp_v_cache.data(), 1, s->mtp_v_cache.size(), f);
        }
    }
    fclose(f);
    return 1;
}

EXPORT void* hydra7_load_state_file(void* h, const char* path) {
    auto* eng = (Hydra8Engine*)h;
    if (!eng || !path) return nullptr;
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    char magic[8] = {};
    int32_t n_pos = 0, L = 0, n_tok = 0, has_m = 0;
    const char exp_magic[8] = {'H','Y','D','S','N','A','P', eng->kv_q84 ? '3' : '2'};
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, exp_magic, 8) != 0 ||
        fread(&n_pos, 4, 1, f) != 1 || fread(&L, 4, 1, f) != 1 ||
        fread(&n_tok, 4, 1, f) != 1 || fread(&has_m, 4, 1, f) != 1 ||
        L != eng->hdr.L || n_pos < 0 || n_pos > eng->max_ctx) {
        fclose(f); return nullptr;
    }
    auto* s = new StateSnapshot();
    s->n_pos = n_pos;
    s->kv_q84 = eng->kv_q84;
    s->k_tok_bytes = eng->k_tok_bytes;
    s->v_tok_bytes = eng->v_tok_bytes;
    s->has_mtp = (has_m != 0);
    s->tok_history.resize((size_t)n_tok);
    if (n_tok > 0) fread(s->tok_history.data(), 4, (size_t)n_tok, f);
    s->ple_conv_hist.resize(9 * 8192);
    fread(s->ple_conv_hist.data(), 4, s->ple_conv_hist.size(), f);
    s->conv_states.resize(L); s->ssm_states.resize(L);
    s->k_caches.resize(L); s->v_caches.resize(L);
    const size_t k_bytes = (size_t)n_pos * s->k_tok_bytes;
    const size_t v_bytes = (size_t)n_pos * s->v_tok_bytes;
    for (int l = 0; l < L; ++l) {
        int32_t is_r = 0;
        fread(&is_r, 4, 1, f);
        if (is_r) {
            s->conv_states[l].resize(3 * 8192);
            s->ssm_states[l].resize(32 * 128 * 128);
            fread(s->conv_states[l].data(), 4, s->conv_states[l].size(), f);
            fread(s->ssm_states[l].data(), 4, s->ssm_states[l].size(), f);
        } else if (n_pos > 0) {
            s->k_caches[l].resize(k_bytes);
            s->v_caches[l].resize(v_bytes);
            fread(s->k_caches[l].data(), 1, k_bytes, f);
            fread(s->v_caches[l].data(), 1, v_bytes, f);
        }
    }
    if (s->has_mtp) {
        s->mtp_last_trunk_hc.resize(8192);
        fread(s->mtp_last_trunk_hc.data(), 4, 8192, f);
        if (n_pos > 0) {
            s->mtp_k_cache.resize(k_bytes);
            s->mtp_v_cache.resize(v_bytes);
            fread(s->mtp_k_cache.data(), 1, k_bytes, f);
            fread(s->mtp_v_cache.data(), 1, v_bytes, f);
        }
    }
    fclose(f);
    return s;
}

EXPORT void hydra7_free_state(void* snap_ptr) {
    if (snap_ptr) delete (StateSnapshot*)snap_ptr;
}

EXPORT int  hydra7_load_mtp(void* h, const char* mtp_path) { return ((Hydra8Engine*)h)->load_mtp(mtp_path) ? 1 : 0; }
EXPORT void hydra7_free(void* h) { if (h) delete (Hydra8Engine*)h; }
EXPORT void hydra7_reset_state(void* h) { if (h) ((Hydra8Engine*)h)->reset_state(); }
EXPORT void hydra8_set_sparse_k(void* h, int k) { if (h) ((Hydra8Engine*)h)->sparse_k = std::max(32, std::min(512, k)); }
EXPORT void hydra8_set_tail_thresh(void* h, float thresh) { if (h) ((Hydra8Engine*)h)->tail_thresh = std::max(0.0f, std::min(0.25f, thresh)); }
EXPORT void hydra8_set_zero_sync(void* h, int enabled) { if (h) ((Hydra8Engine*)h)->zero_sync = enabled ? 1 : 0; }

EXPORT void hydra7_forward_token(void* h, int32_t tid, int pos, int compute_logits, float* out_logits) {
    ((Hydra8Engine*)h)->forward_batch(&tid, 1, pos, compute_logits, out_logits, 0);
}

EXPORT void hydra7_prefill_tokens(void* h, const int32_t* tids, int n_toks, int start_pos, float* out_logits) {
    auto* eng = (Hydra8Engine*)h;
    uint64_t prefill_start_tick = eng->global_tick;
    if (start_pos > 0 && n_toks > 0 && eng->mtp.loaded) {
        eng->run_mtp_step_internal(tids[0], eng->mtp.d_last_trunk_hc, 0, start_pos - 1, false, nullptr);
    }
    int i = 0;
    const int use_pb = eng->prefill_b;
    while (i < n_toks) {
        int rem = n_toks - i;
        int B = (use_pb > MAX_B && rem >= 8) ? std::min(use_pb, rem) : std::min(MAX_B, rem);
        bool is_last = (i + B == n_toks);
        std::vector<float> tmp_logits;
        float* ptr = nullptr;
        if (is_last && out_logits) {
            if (B == 1 || B > MAX_B) ptr = out_logits;
            else { tmp_logits.resize((size_t)B * (size_t)eng->hdr.V); ptr = tmp_logits.data(); }
        }
        // Prefill ALWAYS runs exact T1+T2+T3 so prompt representations are 100% accurate AND warm up T1!
        if (B > MAX_B) eng->forward_prefill_batch(tids + i, B, start_pos + i, is_last ? 1 : 0, ptr);
        else           eng->forward_batch(tids + i, B, start_pos + i, is_last ? 1 : 0, ptr, 0, true);
        if (eng->mtp.loaded) {
            for (int u = 0; u < B; ++u) {
                int p = start_pos + i + u;
                if (i + u + 1 < n_toks) {
                    eng->run_mtp_step_internal(tids[i + u + 1], eng->d_res_hc, (size_t)u * 8192 * sizeof(float), p, false, nullptr);
                } else {
                    eng->cl.EnqueueCopyBuffer(eng->q_comp, eng->d_res_hc, eng->mtp.d_last_trunk_hc,
                        (size_t)u * 8192 * sizeof(float), 0, 8192 * sizeof(float), 0, nullptr, nullptr);
                }
            }
            eng->cl.Finish(eng->q_comp);
        }
        if (is_last && out_logits && B > 1 && B <= MAX_B) {
            memcpy(out_logits, tmp_logits.data() + (size_t)(B - 1) * (size_t)eng->hdr.V, (size_t)eng->hdr.V * sizeof(float));
        }
        i += B;
    }
    if (eng->zero_sync && n_toks >= 8) {
        eng->adapt_t1_after_prefill(prefill_start_tick, 96);
    }
}

EXPORT int  hydra7_mtp_draft(void* h, int32_t cur_tid, int mtp_start_pos, int n_draft, int32_t* out_drafts) {
    return ((Hydra8Engine*)h)->mtp_draft(cur_tid, mtp_start_pos, n_draft, out_drafts);
}
EXPORT int  hydra7_mtp_draft_adaptive(void* h, int32_t cur_tid, int mtp_start_pos, int max_draft, float margin_thresh, int32_t* out_drafts) {
    return ((Hydra8Engine*)h)->mtp_draft_adaptive(cur_tid, mtp_start_pos, max_draft, margin_thresh, out_drafts);
}
EXPORT void hydra7_verify_batch(void* h, const int32_t* tids, int B, int start_pos, float* out_logits_batch) {
    ((Hydra8Engine*)h)->forward_batch(tids, B, start_pos, 1, out_logits_batch, 1);
}
EXPORT void hydra7_commit_batch(void* h, int n_acc, int start_pos) {
    ((Hydra8Engine*)h)->commit_batch(n_acc, start_pos);
}
EXPORT void hydra7_get_stats(void* h, Hydra7Stats* out) {
    auto* eng = (Hydra8Engine*)h;
    eng->stats.vram_bytes = eng->total_vram_bytes; eng->stats.ram_bytes = eng->total_ram_bytes;
    *out = eng->stats;
}
EXPORT void hydra7_reset_stats(void* h) {
    auto* eng = (Hydra8Engine*)h;
    uint64_t vb = eng->stats.vram_bytes, rb = eng->stats.ram_bytes;
    memset(&eng->stats, 0, sizeof(Hydra7Stats));
    eng->stats.vram_bytes = vb; eng->stats.ram_bytes = rb;
}
EXPORT void hydra7_set_prefetch(void* h, int d1_k, int d2_k) {
    auto* eng = (Hydra8Engine*)h; eng->prefetch_d1 = d1_k; eng->prefetch_d2 = d2_k;
}
EXPORT int hydra7_save_hot_cache(void* h, const char* path) {
    auto* eng = (Hydra8Engine*)h;
    FILE* f = fopen(path, "wb"); if (!f) return 0;
    std::lock_guard<std::mutex> lk(eng->cache_mtx);
    fwrite(eng->exp_freq, sizeof(uint32_t), Hydra8Engine::N_EXPS_TOTAL, f);
    fclose(f); return Hydra8Engine::N_EXPS_TOTAL;
}

// Fast Streaming Prewarm: fills ALL vram_cap + ram_cap slots (7,360+ experts = 72% of 35B in ~4s!)
EXPORT int hydra7_prewarm_hot_cache(void* h, const char* path) {
    auto* eng = (Hydra8Engine*)h;
    uint32_t freqs[Hydra8Engine::N_EXPS_TOTAL];
    FILE* f = fopen(path, "rb");
    if (f && fread(freqs, sizeof(uint32_t), Hydra8Engine::N_EXPS_TOTAL, f) == Hydra8Engine::N_EXPS_TOTAL) {
        fclose(f);
    } else {
        if (f) fclose(f);
        for (int g = 0; g < Hydra8Engine::N_EXPS_TOTAL; ++g) freqs[g] = 1;
    }
    std::vector<int> gids(Hydra8Engine::N_EXPS_TOTAL);
    for (int g = 0; g < Hydra8Engine::N_EXPS_TOTAL; ++g) gids[g] = g;
    std::sort(gids.begin(), gids.end(), [&](int a, int b) {
        if (freqs[a] != freqs[b]) return freqs[a] > freqs[b];
        return a < b;
    });
    int n_v = std::min((int)gids.size(), eng->vram_cap);
    int n_r = std::min((int)gids.size() - n_v, eng->ram_cap);
    int tot = n_v + n_r;

    // Streaming 32-expert chunk VRAM prewarm (0% Windows Pagefile Trim!)
    std::atomic<int> loaded{0};
    const uint64_t estr = eng->exp_stride;
    DWORD sz = (DWORD)estr;

    if (n_v > 0) {
        const int CHUNK = 32;
        std::vector<uint8_t> chunk_buf((size_t)CHUNK * (size_t)estr);
        for (int base = 0; base < n_v; base += CHUNK) {
            int cnt = std::min(CHUNK, n_v - base);
            #pragma omp parallel num_threads(NUM_IO_WORKERS)
            {
                int wid = omp_get_thread_num();
                HANDLE hr = eng->h_exp_io[wid];
                uint8_t* tmp = (uint8_t*)_aligned_malloc((size_t)estr, 4096);
                #pragma omp for schedule(dynamic, 2)
                for (int c = 0; c < cnt; ++c) {
                    int i = base + c;
                    int gid = gids[i];
                    LARGE_INTEGER li; li.QuadPart = (LONGLONG)eng->exp_file_offset(gid);
                    SetFilePointerEx(hr, li, nullptr, FILE_BEGIN);
                    DWORD got = 0;
                    if (!ReadFile(hr, tmp, sz, &got, nullptr) || got != sz) continue;
                    memcpy(chunk_buf.data() + (size_t)c * estr, tmp, sz);
                    eng->exp_freq[gid] = std::max(1u, freqs[gid]);
                    eng->exp_ts[gid] = (uint64_t)(tot - i);
                    eng->vram_owner[i] = gid; eng->exp_tier[gid] = 1; eng->exp_slot[gid] = i;
                    loaded.fetch_add(1, std::memory_order_relaxed);
                }
                _aligned_free(tmp);
            }
            eng->cl.EnqueueWriteBuffer(eng->q_comp, eng->d_vram_pool, 1,
                (size_t)base * (size_t)estr, (size_t)cnt * (size_t)estr,
                chunk_buf.data(), 0, nullptr, nullptr);
        }
    }

    // Parallel 4-handle NVMe read directly into h_ram_pool (zero extra staging memory!)
    if (n_r > 0) {
        #pragma omp parallel num_threads(NUM_IO_WORKERS)
        {
            int wid = omp_get_thread_num();
            HANDLE hr = eng->h_exp_io[wid];
            uint8_t* tmp = (uint8_t*)_aligned_malloc((size_t)estr, 4096);
            #pragma omp for schedule(dynamic, 8)
            for (int rs = 0; rs < n_r; ++rs) {
                int i = n_v + rs;
                int gid = gids[i];
                LARGE_INTEGER li; li.QuadPart = (LONGLONG)eng->exp_file_offset(gid);
                SetFilePointerEx(hr, li, nullptr, FILE_BEGIN);
                DWORD got = 0;
                if (!ReadFile(hr, tmp, sz, &got, nullptr) || got != sz) continue;
                memcpy(eng->h_ram_pool + (size_t)rs * estr, tmp, sz);
                eng->exp_freq[gid] = std::max(1u, freqs[gid]);
                eng->exp_ts[gid] = (uint64_t)(tot - i);
                eng->ram_owner[rs] = gid; eng->exp_tier[gid] = 2; eng->exp_slot[gid] = rs;
                loaded.fetch_add(1, std::memory_order_relaxed);
            }
            _aligned_free(tmp);
        }
    }
    eng->global_tick = (uint64_t)tot + 1;
    eng->sync_all_slot_tables_gpu();
    return loaded.load();
}
