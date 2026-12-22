#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define EXPORT extern "C" __declspec(dllexport)

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_PROGRAM_BUILD_LOG 0x1183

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
typedef cl_int (__stdcall *pfn_clFinish)(cl_command_queue);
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
    pfn_clFinish Finish = nullptr;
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
        Finish = (pfn_clFinish)GetProcAddress(mod, "clFinish");
        ReleaseMemObject = (pfn_clReleaseMemObject)GetProcAddress(mod, "clReleaseMemObject");
        ReleaseKernel = (pfn_clReleaseKernel)GetProcAddress(mod, "clReleaseKernel");
        ReleaseProgram = (pfn_clReleaseProgram)GetProcAddress(mod, "clReleaseProgram");
        ReleaseCommandQueue = (pfn_clReleaseCommandQueue)GetProcAddress(mod, "clReleaseCommandQueue");
        ReleaseContext = (pfn_clReleaseContext)GetProcAddress(mod, "clReleaseContext");
        return GetPlatformIDs && CreateContext && BuildProgram && EnqueueNDRangeKernel;
    }
};

static const char* QWEN_OCL_SRC = R"CLC(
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

__kernel void embed_lookup_q8(
    __global const char* emb_q8,
    __global const float* emb_scales,
    __global float* out_x,
    int token_id,
    int D,
    int slot_offset
) {
    int i = get_global_id(0);
    if (i < D) {
        float sc = emb_scales[token_id];
        out_x[(size_t)slot_offset * D + i] = (float)emb_q8[(size_t)token_id * D + i] * sc;
    }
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

__kernel void q4_gemv_4row(
    __global const uint4* W_q,
    __global const float* W_s,
    __global const float4* X,
    __global const float* bias,
    __global float* Y,
    int M,
    int nb_k,
    int x_slot,
    int has_bias,
    int add_residual
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int sub = lid >> 4;
    int r0 = (get_group_id(0) * 8 + sub) * 4;

    int K4 = nb_k << 3;
    __global const float4* X_in = X + (size_t)x_slot * K4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (r0 < M) {
        int r1 = min(r0 + 1, M - 1);
        int r2 = min(r0 + 2, M - 1);
        int r3 = min(r0 + 3, M - 1);
        size_t b0 = (size_t)r0 * nb_k;
        size_t b1 = (size_t)r1 * nb_k;
        size_t b2 = (size_t)r2 * nb_k;
        size_t b3 = (size_t)r3 * nb_k;

        for (int b = lane; b < nb_k; b += 16) {
            __global const float4* xb = X_in + (b << 3);
            float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
            float4 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
            a0 += eval_q4_reg(W_q[b0 + b], x0, x1, x2, x3, x4, x5, x6, x7) * W_s[b0 + b];
            a1 += eval_q4_reg(W_q[b1 + b], x0, x1, x2, x3, x4, x5, x6, x7) * W_s[b1 + b];
            a2 += eval_q4_reg(W_q[b2 + b], x0, x1, x2, x3, x4, x5, x6, x7) * W_s[b2 + b];
            a3 += eval_q4_reg(W_q[b3 + b], x0, x1, x2, x3, x4, x5, x6, x7) * W_s[b3 + b];
        }
    }

    __local float s0[8][16];
    __local float s1[8][16];
    __local float s2[8][16];
    __local float s3[8][16];
    s0[sub][lane] = a0;
    s1[sub][lane] = a1;
    s2[sub][lane] = a2;
    s3[sub][lane] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 8; s > 0; s >>= 1) {
        if (lane < s) {
            s0[sub][lane] += s0[sub][lane + s];
            s1[sub][lane] += s1[sub][lane + s];
            s2[sub][lane] += s2[sub][lane + s];
            s3[sub][lane] += s3[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0 && r0 < M) {
        float v0 = s0[sub][0];
        float v1 = s1[sub][0];
        float v2 = s2[sub][0];
        float v3 = s3[sub][0];
        if (has_bias) {
            v0 += bias[r0];
            if (r0 + 1 < M) v1 += bias[r0 + 1];
            if (r0 + 2 < M) v2 += bias[r0 + 2];
            if (r0 + 3 < M) v3 += bias[r0 + 3];
        }
        if (add_residual) {
            Y[r0] += v0;
            if (r0 + 1 < M) Y[r0 + 1] += v1;
            if (r0 + 2 < M) Y[r0 + 2] += v2;
            if (r0 + 3 < M) Y[r0 + 3] += v3;
        } else {
            Y[r0] = v0;
            if (r0 + 1 < M) Y[r0 + 1] = v1;
            if (r0 + 2 < M) Y[r0 + 2] = v2;
            if (r0 + 3 < M) Y[r0 + 3] = v3;
        }
    }
}

__kernel void q4_gemv_batch4(
    __global const uint4* W_q,
    __global const float* W_s,
    __global const float4* X,
    __global const float* bias,
    __global float* Y,
    int M,
    int nb_k,
    int B_cnt,
    int has_bias,
    int add_residual
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int sub = lid >> 4;
    int row = get_group_id(0) * 8 + sub;
    int K4 = nb_k << 3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (row < M) {
        size_t base = (size_t)row * nb_k;
        for (int b = lane; b < nb_k; b += 16) {
            uint4 p = W_q[base + b];
            float sc = W_s[base + b];
            int boff = b << 3;
            __global const float4* x0 = X + boff;
            a0 += eval_q4_reg(p, x0[0], x0[1], x0[2], x0[3], x0[4], x0[5], x0[6], x0[7]) * sc;
            if (B_cnt >= 2) {
                __global const float4* x1 = X + K4 + boff;
                a1 += eval_q4_reg(p, x1[0], x1[1], x1[2], x1[3], x1[4], x1[5], x1[6], x1[7]) * sc;
            }
            if (B_cnt >= 3) {
                __global const float4* x2 = X + 2 * K4 + boff;
                a2 += eval_q4_reg(p, x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], x2[6], x2[7]) * sc;
            }
            if (B_cnt >= 4) {
                __global const float4* x3 = X + 3 * K4 + boff;
                a3 += eval_q4_reg(p, x3[0], x3[1], x3[2], x3[3], x3[4], x3[5], x3[6], x3[7]) * sc;
            }
        }
    }

    __local float r0[8][16];
    __local float r1[8][16];
    __local float r2[8][16];
    __local float r3[8][16];
    r0[sub][lane] = a0;
    r1[sub][lane] = a1;
    r2[sub][lane] = a2;
    r3[sub][lane] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 8; s > 0; s >>= 1) {
        if (lane < s) {
            r0[sub][lane] += r0[sub][lane + s];
            r1[sub][lane] += r1[sub][lane + s];
            r2[sub][lane] += r2[sub][lane + s];
            r3[sub][lane] += r3[sub][lane + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && row < M) {
        float bi = has_bias ? bias[row] : 0.0f;
        if (add_residual) {
            Y[row] += r0[sub][0] + bi;
            if (B_cnt >= 2) Y[M + row] += r1[sub][0] + bi;
            if (B_cnt >= 3) Y[2 * M + row] += r2[sub][0] + bi;
            if (B_cnt >= 4) Y[3 * M + row] += r3[sub][0] + bi;
        } else {
            Y[row] = r0[sub][0] + bi;
            if (B_cnt >= 2) Y[M + row] = r1[sub][0] + bi;
            if (B_cnt >= 3) Y[2 * M + row] = r2[sub][0] + bi;
            if (B_cnt >= 4) Y[3 * M + row] = r3[sub][0] + bi;
        }
    }
}

__kernel void q4_gate_up_silu_2row(
    __global const uint4* Wg_q,
    __global const float* Wg_s,
    __global const uint4* Wu_q,
    __global const float* Wu_s,
    __global const float4* X,
    __global float* act_out,
    int FFN,
    int nb_k,
    int B_cnt
) {
    int lid = get_local_id(0);
    int lane = lid & 15;
    int sub = lid >> 4;
    int r0 = (get_group_id(0) * 8 + sub) * 2;
    int K4 = nb_k << 3;

    __local float sg0[8][16];
    __local float su0[8][16];
    __local float sg1[8][16];
    __local float su1[8][16];

    for (int u = 0; u < B_cnt; ++u) {
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        if (r0 < FFN) {
            int r1 = min(r0 + 1, FFN - 1);
            size_t b0 = (size_t)r0 * nb_k;
            size_t b1 = (size_t)r1 * nb_k;
            __global const float4* xu = X + (size_t)u * K4;
            for (int b = lane; b < nb_k; b += 16) {
                __global const float4* xb = xu + (b << 3);
                float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                float4 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
                g0 += eval_q4_reg(Wg_q[b0 + b], x0, x1, x2, x3, x4, x5, x6, x7) * Wg_s[b0 + b];
                u0 += eval_q4_reg(Wu_q[b0 + b], x0, x1, x2, x3, x4, x5, x6, x7) * Wu_s[b0 + b];
                g1 += eval_q4_reg(Wg_q[b1 + b], x0, x1, x2, x3, x4, x5, x6, x7) * Wg_s[b1 + b];
                u1 += eval_q4_reg(Wu_q[b1 + b], x0, x1, x2, x3, x4, x5, x6, x7) * Wu_s[b1 + b];
            }
        }
        sg0[sub][lane] = g0;
        su0[sub][lane] = u0;
        sg1[sub][lane] = g1;
        su1[sub][lane] = u1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 8; s > 0; s >>= 1) {
            if (lane < s) {
                sg0[sub][lane] += sg0[sub][lane + s];
                su0[sub][lane] += su0[sub][lane + s];
                sg1[sub][lane] += sg1[sub][lane + s];
                su1[sub][lane] += su1[sub][lane + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && r0 < FFN) {
            float gv0 = sg0[sub][0];
            float uv0 = su0[sub][0];
            act_out[(size_t)u * FFN + r0] = (gv0 / (1.0f + exp(-gv0))) * uv0;
            if (r0 + 1 < FFN) {
                float gv1 = sg1[sub][0];
                float uv1 = su1[sub][0];
                act_out[(size_t)u * FFN + r0 + 1] = (gv1 / (1.0f + exp(-gv1))) * uv1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void rope_and_cache_kv(
    __global float* Q,
    __global float* K,
    __global const float* V,
    __global float* k_cache,
    __global float* v_cache,
    __global const float* rope_cos,
    __global const float* rope_sin,
    int H_q,
    int H_kv,
    int dh,
    int D,
    int kv_dim,
    int max_ctx,
    int layer_idx,
    int start_pos,
    int B_cnt
) {
    int idx = get_global_id(0);
    int half_dh = dh >> 1;
    int total_q = B_cnt * H_q * half_dh;
    int total_kv = B_cnt * H_kv * half_dh;

    if (idx < total_q) {
        int u = idx / (H_q * half_dh);
        int rem = idx % (H_q * half_dh);
        int h = rem / half_dh;
        int i = rem % half_dh;
        int pos = start_pos + u;
        float c = rope_cos[(size_t)pos * half_dh + i];
        float s = rope_sin[(size_t)pos * half_dh + i];
        size_t qoff = (size_t)u * D + h * dh;
        float x1 = Q[qoff + i];
        float x2 = Q[qoff + i + half_dh];
        Q[qoff + i] = x1 * c - x2 * s;
        Q[qoff + i + half_dh] = x2 * c + x1 * s;
    }

    if (idx < total_kv) {
        int u = idx / (H_kv * half_dh);
        int rem = idx % (H_kv * half_dh);
        int h = rem / half_dh;
        int i = rem % half_dh;
        int pos = start_pos + u;
        float c = rope_cos[(size_t)pos * half_dh + i];
        float s = rope_sin[(size_t)pos * half_dh + i];
        size_t koff = (size_t)u * kv_dim + h * dh;
        float x1 = K[koff + i];
        float x2 = K[koff + i + half_dh];
        float r1 = x1 * c - x2 * s;
        float r2 = x2 * c + x1 * s;
        size_t cache_off = ((size_t)layer_idx * max_ctx + pos) * kv_dim + h * dh;
        k_cache[cache_off + i] = r1;
        k_cache[cache_off + i + half_dh] = r2;
        v_cache[cache_off + i] = V[koff + i];
        v_cache[cache_off + i + half_dh] = V[koff + i + half_dh];
    }
}

__kernel void gqa_attention_online(
    __global const float* Q,
    __global const float* k_cache,
    __global const float* v_cache,
    __global float* attn_out,
    int H_q,
    int H_kv,
    int dh,
    int D,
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

    __global const float* qh = Q + (size_t)u * D + h * dh;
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

    if (lid < dh) {
        attn_out[(size_t)u * D + h * dh + lid] = out_acc / l_run;
    }
}

__kernel void argmax_reduce(
    __global const float* logits,
    __global float* block_max,
    __global int* block_idx,
    int V
) {
    int gid = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int stride = get_num_groups(0) * lsz;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = gid * lsz + lid; i < V; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __local float sv[256];
    __local int si[256];
    sv[lid] = best_v;
    si[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s && sv[lid + s] > sv[lid]) {
            sv[lid] = sv[lid + s];
            si[lid] = si[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        block_max[gid] = sv[0];
        block_idx[gid] = si[0];
    }
}
)CLC";

struct GpuQ4 {
    cl_mem q = nullptr;
    cl_mem s = nullptr;
};

struct GpuLayer {
    cl_mem norm1 = nullptr, norm2 = nullptr;
    cl_mem bq = nullptr, bk = nullptr, bv = nullptr;
    GpuQ4 q, k, v, o, gate, up, down;
};

struct QwenGpuEngine {
    CLApi cl;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;

    cl_kernel k_embed = nullptr;
    cl_kernel k_rms = nullptr;
    cl_kernel k_q4_4row = nullptr;
    cl_kernel k_q4_b4 = nullptr;
    cl_kernel k_gate_up = nullptr;
    cl_kernel k_rope_kv = nullptr;
    cl_kernel k_gqa = nullptr;
    cl_kernel k_argmax = nullptr;

    int mode = 0, L = 28, D = 1536, H_q = 12, H_kv = 2, dh = 128, FFN = 8960;
    int V_full = 151936, V_pruned = 0, max_ctx = 2048;
    float eps = 1e-6f;
    float rope_theta = 1000000.0f;

    cl_mem d_embed_q8 = nullptr;
    cl_mem d_embed_scales = nullptr;
    cl_mem d_final_norm = nullptr;
    GpuQ4 d_lm_head;
    std::vector<GpuLayer> layers;

    cl_mem d_rope_cos = nullptr;
    cl_mem d_rope_sin = nullptr;
    cl_mem d_k_cache = nullptr;
    cl_mem d_v_cache = nullptr;
    cl_mem d_dummy_bias = nullptr;

    cl_mem d_x = nullptr, d_xn = nullptr, d_q = nullptr, d_k = nullptr, d_v = nullptr;
    cl_mem d_attn_out = nullptr, d_act = nullptr, d_logits = nullptr;
    cl_mem d_amax_v = nullptr, d_amax_i = nullptr;

    size_t vram_bytes = 0;

    cl_mem upload(const void* data, size_t bytes, cl_mem_flags flags = CL_MEM_READ_ONLY) {
        cl_int err = 0;
        cl_mem m = cl.CreateBuffer(ctx, flags | CL_MEM_COPY_HOST_PTR, bytes, const_cast<void*>(data), &err);
        if (err == CL_SUCCESS) vram_bytes += bytes;
        return m;
    }

    cl_mem alloc(size_t bytes, cl_mem_flags flags = CL_MEM_READ_WRITE) {
        cl_int err = 0;
        cl_mem m = cl.CreateBuffer(ctx, flags, bytes, nullptr, &err);
        if (err == CL_SUCCESS) vram_bytes += bytes;
        return m;
    }

    void release_q4(GpuQ4& g) {
        if (g.q) cl.ReleaseMemObject(g.q);
        if (g.s) cl.ReleaseMemObject(g.s);
        g.q = g.s = nullptr;
    }

    ~QwenGpuEngine() {
        if (!cl.ReleaseMemObject) return;
        for (auto& lw : layers) {
            if (lw.norm1) cl.ReleaseMemObject(lw.norm1);
            if (lw.norm2) cl.ReleaseMemObject(lw.norm2);
            if (lw.bq) cl.ReleaseMemObject(lw.bq);
            if (lw.bk) cl.ReleaseMemObject(lw.bk);
            if (lw.bv) cl.ReleaseMemObject(lw.bv);
            release_q4(lw.q); release_q4(lw.k); release_q4(lw.v); release_q4(lw.o);
            release_q4(lw.gate); release_q4(lw.up); release_q4(lw.down);
        }
        release_q4(d_lm_head);
        cl_mem bufs[] = {
            d_embed_q8, d_embed_scales, d_final_norm, d_rope_cos, d_rope_sin,
            d_k_cache, d_v_cache, d_dummy_bias, d_x, d_xn, d_q, d_k, d_v,
            d_attn_out, d_act, d_logits, d_amax_v, d_amax_i
        };
        for (auto b : bufs) if (b) cl.ReleaseMemObject(b);
        cl_kernel ks[] = {k_embed, k_rms, k_q4_4row, k_q4_b4, k_gate_up, k_rope_kv, k_gqa, k_argmax};
        for (auto k : ks) if (k) cl.ReleaseKernel(k);
        if (prog) cl.ReleaseProgram(prog);
        if (queue) cl.ReleaseCommandQueue(queue);
        if (ctx) cl.ReleaseContext(ctx);
    }
};

static void read_exact(FILE* f, void* dst, size_t nbytes) {
    if (nbytes > 0 && std::fread(dst, 1, nbytes, f) != nbytes) {
        std::fprintf(stderr, "[QwenGPU] Binary read error\n");
    }
}

static GpuQ4 read_and_upload_q4(QwenGpuEngine* eng, FILE* f, int rows, int cols) {
    size_t q_bytes = (size_t)rows * (cols / 32) * 16;
    size_t s_bytes = (size_t)rows * (cols / 32) * sizeof(float);
    std::vector<uint8_t> q(q_bytes);
    std::vector<float> s(s_bytes / sizeof(float));
    read_exact(f, q.data(), q_bytes);
    read_exact(f, s.data(), s_bytes);
    GpuQ4 g;
    g.q = eng->upload(q.data(), q_bytes);
    g.s = eng->upload(s.data(), s_bytes);
    return g;
}

EXPORT void* qwen_gpu_load(const char* bin_path, int max_ctx) {
    FILE* f = std::fopen(bin_path, "rb");
    if (!f) return nullptr;

    auto* eng = new QwenGpuEngine();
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

    const char* srcs[1] = { QWEN_OCL_SRC };
    size_t slen = std::strlen(QWEN_OCL_SRC);
    eng->prog = eng->cl.CreateProgramWithSource(eng->ctx, 1, srcs, &slen, &err);
    err = eng->cl.BuildProgram(eng->prog, 1, &eng->dev, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t lsz = 0;
        eng->cl.GetProgramBuildInfo(eng->prog, eng->dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
        std::string log(lsz, '\0');
        eng->cl.GetProgramBuildInfo(eng->prog, eng->dev, CL_PROGRAM_BUILD_LOG, lsz, log.data(), nullptr);
        std::fprintf(stderr, "[QwenGPU] Build error (%d):\n%s\n", err, log.c_str());
        std::fclose(f);
        delete eng;
        return nullptr;
    }

    eng->k_embed = eng->cl.CreateKernel(eng->prog, "embed_lookup_q8", &err);
    eng->k_rms = eng->cl.CreateKernel(eng->prog, "rms_norm_batch", &err);
    eng->k_q4_4row = eng->cl.CreateKernel(eng->prog, "q4_gemv_4row", &err);
    eng->k_q4_b4 = eng->cl.CreateKernel(eng->prog, "q4_gemv_batch4", &err);
    eng->k_gate_up = eng->cl.CreateKernel(eng->prog, "q4_gate_up_silu_2row", &err);
    eng->k_rope_kv = eng->cl.CreateKernel(eng->prog, "rope_and_cache_kv", &err);
    eng->k_gqa = eng->cl.CreateKernel(eng->prog, "gqa_attention_online", &err);
    eng->k_argmax = eng->cl.CreateKernel(eng->prog, "argmax_reduce", &err);

    int32_t header[10];
    read_exact(f, header, sizeof(header));
    if (header[0] != 0x51574E33 || header[1] != 0) {
        std::fprintf(stderr, "[QwenGPU] Only Q4_0 QWN3 binary supported\n");
        std::fclose(f);
        delete eng;
        return nullptr;
    }
    eng->mode = header[1];
    eng->L = header[2];
    eng->D = header[3];
    eng->H_q = header[4];
    eng->H_kv = header[5];
    eng->dh = header[6];
    eng->FFN = header[7];
    eng->V_full = header[8];
    eng->V_pruned = header[9];
    eng->max_ctx = max_ctx;

    {
        std::vector<int8_t> emb((size_t)eng->V_full * eng->D);
        std::vector<float> esc(eng->V_full);
        read_exact(f, emb.data(), emb.size());
        read_exact(f, esc.data(), esc.size() * sizeof(float));
        eng->d_embed_q8 = eng->upload(emb.data(), emb.size());
        eng->d_embed_scales = eng->upload(esc.data(), esc.size() * sizeof(float));
    }
    {
        std::vector<float> fn(eng->D);
        read_exact(f, fn.data(), eng->D * sizeof(float));
        eng->d_final_norm = eng->upload(fn.data(), eng->D * sizeof(float));
        eng->d_lm_head = read_and_upload_q4(eng, f, eng->V_pruned, eng->D);
    }

    const int kv_dim = eng->H_kv * eng->dh;
    eng->layers.resize(eng->L);
    std::vector<float> tmp_d(eng->D), tmp_kv(kv_dim);
    for (int l = 0; l < eng->L; ++l) {
        auto& lw = eng->layers[l];
        read_exact(f, tmp_d.data(), eng->D * sizeof(float));
        lw.norm1 = eng->upload(tmp_d.data(), eng->D * sizeof(float));
        read_exact(f, tmp_d.data(), eng->D * sizeof(float));
        lw.norm2 = eng->upload(tmp_d.data(), eng->D * sizeof(float));
        read_exact(f, tmp_d.data(), eng->D * sizeof(float));
        lw.bq = eng->upload(tmp_d.data(), eng->D * sizeof(float));
        read_exact(f, tmp_kv.data(), kv_dim * sizeof(float));
        lw.bk = eng->upload(tmp_kv.data(), kv_dim * sizeof(float));
        read_exact(f, tmp_kv.data(), kv_dim * sizeof(float));
        lw.bv = eng->upload(tmp_kv.data(), kv_dim * sizeof(float));

        lw.q = read_and_upload_q4(eng, f, eng->D, eng->D);
        lw.k = read_and_upload_q4(eng, f, kv_dim, eng->D);
        lw.v = read_and_upload_q4(eng, f, kv_dim, eng->D);
        lw.o = read_and_upload_q4(eng, f, eng->D, eng->D);
        lw.gate = read_and_upload_q4(eng, f, eng->FFN, eng->D);
        lw.up = read_and_upload_q4(eng, f, eng->FFN, eng->D);
        lw.down = read_and_upload_q4(eng, f, eng->D, eng->FFN);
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
    float zero_f = 0.0f;
    eng->d_dummy_bias = eng->upload(&zero_f, sizeof(float));

    eng->d_x = eng->alloc(4 * eng->D * sizeof(float));
    eng->d_xn = eng->alloc(4 * eng->D * sizeof(float));
    eng->d_q = eng->alloc(4 * eng->D * sizeof(float));
    eng->d_k = eng->alloc(4 * kv_dim * sizeof(float));
    eng->d_v = eng->alloc(4 * kv_dim * sizeof(float));
    eng->d_attn_out = eng->alloc(4 * eng->D * sizeof(float));
    eng->d_act = eng->alloc(4 * eng->FFN * sizeof(float));
    eng->d_logits = eng->alloc(eng->V_pruned * sizeof(float));
    eng->d_amax_v = eng->alloc(64 * sizeof(float));
    eng->d_amax_i = eng->alloc(64 * sizeof(int32_t));
    eng->cl.Finish(eng->queue);

    return (void*)eng;
}

EXPORT uint64_t qwen_gpu_vram_bytes(void* handle) {
    return handle ? (uint64_t)static_cast<QwenGpuEngine*>(handle)->vram_bytes : 0;
}

EXPORT void qwen_gpu_free(void* handle) {
    delete static_cast<QwenGpuEngine*>(handle);
}

static void launch_q4(
    QwenGpuEngine* eng,
    const GpuQ4& W,
    cl_mem X,
    cl_mem bias,
    cl_mem Y,
    int M,
    int K,
    int B_cnt,
    int x_slot,
    int has_bias,
    int add_res
) {
    int nb_k = K / 32;
    size_t lsz = 128;
    cl_mem b_arg = has_bias ? bias : eng->d_dummy_bias;

    if (B_cnt == 1) {
        size_t n_groups = ((size_t)M + 31) / 32;
        size_t gsz = n_groups * lsz;
        eng->cl.SetKernelArg(eng->k_q4_4row, 0, sizeof(cl_mem), &W.q);
        eng->cl.SetKernelArg(eng->k_q4_4row, 1, sizeof(cl_mem), &W.s);
        eng->cl.SetKernelArg(eng->k_q4_4row, 2, sizeof(cl_mem), &X);
        eng->cl.SetKernelArg(eng->k_q4_4row, 3, sizeof(cl_mem), &b_arg);
        eng->cl.SetKernelArg(eng->k_q4_4row, 4, sizeof(cl_mem), &Y);
        eng->cl.SetKernelArg(eng->k_q4_4row, 5, sizeof(int), &M);
        eng->cl.SetKernelArg(eng->k_q4_4row, 6, sizeof(int), &nb_k);
        eng->cl.SetKernelArg(eng->k_q4_4row, 7, sizeof(int), &x_slot);
        eng->cl.SetKernelArg(eng->k_q4_4row, 8, sizeof(int), &has_bias);
        eng->cl.SetKernelArg(eng->k_q4_4row, 9, sizeof(int), &add_res);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_q4_4row, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    } else {
        size_t n_groups = ((size_t)M + 7) / 8;
        size_t gsz = n_groups * lsz;
        eng->cl.SetKernelArg(eng->k_q4_b4, 0, sizeof(cl_mem), &W.q);
        eng->cl.SetKernelArg(eng->k_q4_b4, 1, sizeof(cl_mem), &W.s);
        eng->cl.SetKernelArg(eng->k_q4_b4, 2, sizeof(cl_mem), &X);
        eng->cl.SetKernelArg(eng->k_q4_b4, 3, sizeof(cl_mem), &b_arg);
        eng->cl.SetKernelArg(eng->k_q4_b4, 4, sizeof(cl_mem), &Y);
        eng->cl.SetKernelArg(eng->k_q4_b4, 5, sizeof(int), &M);
        eng->cl.SetKernelArg(eng->k_q4_b4, 6, sizeof(int), &nb_k);
        eng->cl.SetKernelArg(eng->k_q4_b4, 7, sizeof(int), &B_cnt);
        eng->cl.SetKernelArg(eng->k_q4_b4, 8, sizeof(int), &has_bias);
        eng->cl.SetKernelArg(eng->k_q4_b4, 9, sizeof(int), &add_res);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_q4_b4, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
    }
}

static void gpu_forward_micro_batch(
    QwenGpuEngine* eng,
    const int32_t* token_ids,
    int B_cnt,
    int start_pos,
    int compute_logits
) {
    const int D = eng->D;
    const int FFN = eng->FFN;
    const int kv_dim = eng->H_kv * eng->dh;
    const int nb_d = D / 32;

    for (int u = 0; u < B_cnt; ++u) {
        int tid = token_ids[u];
        eng->cl.SetKernelArg(eng->k_embed, 0, sizeof(cl_mem), &eng->d_embed_q8);
        eng->cl.SetKernelArg(eng->k_embed, 1, sizeof(cl_mem), &eng->d_embed_scales);
        eng->cl.SetKernelArg(eng->k_embed, 2, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_embed, 3, sizeof(int), &tid);
        eng->cl.SetKernelArg(eng->k_embed, 4, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_embed, 5, sizeof(int), &u);
        size_t g = ((size_t)D + 255) / 256 * 256;
        size_t l = 256;
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_embed, 1, nullptr, &g, &l, 0, nullptr, nullptr);
    }

    size_t g_rms = (size_t)B_cnt * 256;
    size_t l_rms = 256;
    size_t g_gu = (((size_t)FFN + 15) / 16) * 128;
    size_t l_gu = 128;
    int half_dh = eng->dh / 2;
    size_t rope_n = (size_t)B_cnt * eng->H_q * half_dh;
    size_t g_rope = (rope_n + 255) / 256 * 256;
    size_t l_rope = 256;
    size_t g_gqa[2] = { (size_t)eng->H_q * 128, (size_t)B_cnt };
    size_t l_gqa[2] = { 128, 1 };

    for (int l = 0; l < eng->L; ++l) {
        const auto& lw = eng->layers[l];

        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm1);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4(eng, lw.q, eng->d_xn, lw.bq, eng->d_q, D, D, B_cnt, 0, 1, 0);
        launch_q4(eng, lw.k, eng->d_xn, lw.bk, eng->d_k, kv_dim, D, B_cnt, 0, 1, 0);
        launch_q4(eng, lw.v, eng->d_xn, lw.bv, eng->d_v, kv_dim, D, B_cnt, 0, 1, 0);

        eng->cl.SetKernelArg(eng->k_rope_kv, 0, sizeof(cl_mem), &eng->d_q);
        eng->cl.SetKernelArg(eng->k_rope_kv, 1, sizeof(cl_mem), &eng->d_k);
        eng->cl.SetKernelArg(eng->k_rope_kv, 2, sizeof(cl_mem), &eng->d_v);
        eng->cl.SetKernelArg(eng->k_rope_kv, 3, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_rope_kv, 4, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_rope_kv, 5, sizeof(cl_mem), &eng->d_rope_cos);
        eng->cl.SetKernelArg(eng->k_rope_kv, 6, sizeof(cl_mem), &eng->d_rope_sin);
        eng->cl.SetKernelArg(eng->k_rope_kv, 7, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_rope_kv, 8, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_rope_kv, 9, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_rope_kv, 10, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rope_kv, 11, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_rope_kv, 12, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_rope_kv, 13, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_rope_kv, 14, sizeof(int), &start_pos);
        eng->cl.SetKernelArg(eng->k_rope_kv, 15, sizeof(int), &B_cnt);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rope_kv, 1, nullptr, &g_rope, &l_rope, 0, nullptr, nullptr);

        eng->cl.SetKernelArg(eng->k_gqa, 0, sizeof(cl_mem), &eng->d_q);
        eng->cl.SetKernelArg(eng->k_gqa, 1, sizeof(cl_mem), &eng->d_k_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 2, sizeof(cl_mem), &eng->d_v_cache);
        eng->cl.SetKernelArg(eng->k_gqa, 3, sizeof(cl_mem), &eng->d_attn_out);
        eng->cl.SetKernelArg(eng->k_gqa, 4, sizeof(int), &eng->H_q);
        eng->cl.SetKernelArg(eng->k_gqa, 5, sizeof(int), &eng->H_kv);
        eng->cl.SetKernelArg(eng->k_gqa, 6, sizeof(int), &eng->dh);
        eng->cl.SetKernelArg(eng->k_gqa, 7, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_gqa, 8, sizeof(int), &kv_dim);
        eng->cl.SetKernelArg(eng->k_gqa, 9, sizeof(int), &eng->max_ctx);
        eng->cl.SetKernelArg(eng->k_gqa, 10, sizeof(int), &l);
        eng->cl.SetKernelArg(eng->k_gqa, 11, sizeof(int), &start_pos);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_gqa, 2, nullptr, g_gqa, l_gqa, 0, nullptr, nullptr);

        launch_q4(eng, lw.o, eng->d_attn_out, nullptr, eng->d_x, D, D, B_cnt, 0, 0, 1);

        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &lw.norm2);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        eng->cl.SetKernelArg(eng->k_gate_up, 0, sizeof(cl_mem), &lw.gate.q);
        eng->cl.SetKernelArg(eng->k_gate_up, 1, sizeof(cl_mem), &lw.gate.s);
        eng->cl.SetKernelArg(eng->k_gate_up, 2, sizeof(cl_mem), &lw.up.q);
        eng->cl.SetKernelArg(eng->k_gate_up, 3, sizeof(cl_mem), &lw.up.s);
        eng->cl.SetKernelArg(eng->k_gate_up, 4, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_gate_up, 5, sizeof(cl_mem), &eng->d_act);
        eng->cl.SetKernelArg(eng->k_gate_up, 6, sizeof(int), &FFN);
        eng->cl.SetKernelArg(eng->k_gate_up, 7, sizeof(int), &nb_d);
        eng->cl.SetKernelArg(eng->k_gate_up, 8, sizeof(int), &B_cnt);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_gate_up, 1, nullptr, &g_gu, &l_gu, 0, nullptr, nullptr);

        launch_q4(eng, lw.down, eng->d_act, nullptr, eng->d_x, D, FFN, B_cnt, 0, 0, 1);
    }

    if (compute_logits) {
        eng->cl.SetKernelArg(eng->k_rms, 0, sizeof(cl_mem), &eng->d_x);
        eng->cl.SetKernelArg(eng->k_rms, 1, sizeof(cl_mem), &eng->d_final_norm);
        eng->cl.SetKernelArg(eng->k_rms, 2, sizeof(cl_mem), &eng->d_xn);
        eng->cl.SetKernelArg(eng->k_rms, 3, sizeof(int), &D);
        eng->cl.SetKernelArg(eng->k_rms, 4, sizeof(float), &eng->eps);
        eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_rms, 1, nullptr, &g_rms, &l_rms, 0, nullptr, nullptr);

        launch_q4(eng, eng->d_lm_head, eng->d_xn, nullptr, eng->d_logits, eng->V_pruned, D, 1, B_cnt - 1, 0, 0);
    }
}

EXPORT void qwen_gpu_forward_token(
    void* handle,
    int token_id,
    int pos,
    int compute_logits,
    float* logits_out
) {
    auto* eng = static_cast<QwenGpuEngine*>(handle);
    int32_t tid = token_id;
    gpu_forward_micro_batch(eng, &tid, 1, pos, compute_logits);
    if (compute_logits && logits_out) {
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_logits, 1, 0, (size_t)eng->V_pruned * sizeof(float), logits_out, 0, nullptr, nullptr);
    } else {
        eng->cl.Finish(eng->queue);
    }
}

EXPORT int qwen_gpu_forward_greedy(void* handle, int token_id, int pos) {
    auto* eng = static_cast<QwenGpuEngine*>(handle);
    int32_t tid = token_id;
    gpu_forward_micro_batch(eng, &tid, 1, pos, 1);

    size_t g = 64 * 256;
    size_t l = 256;
    eng->cl.SetKernelArg(eng->k_argmax, 0, sizeof(cl_mem), &eng->d_logits);
    eng->cl.SetKernelArg(eng->k_argmax, 1, sizeof(cl_mem), &eng->d_amax_v);
    eng->cl.SetKernelArg(eng->k_argmax, 2, sizeof(cl_mem), &eng->d_amax_i);
    eng->cl.SetKernelArg(eng->k_argmax, 3, sizeof(int), &eng->V_pruned);
    eng->cl.EnqueueNDRangeKernel(eng->queue, eng->k_argmax, 1, nullptr, &g, &l, 0, nullptr, nullptr);

    float bmax[64];
    int32_t bidx[64];
    eng->cl.EnqueueReadBuffer(eng->queue, eng->d_amax_v, 0, 0, sizeof(bmax), bmax, 0, nullptr, nullptr);
    eng->cl.EnqueueReadBuffer(eng->queue, eng->d_amax_i, 1, 0, sizeof(bidx), bidx, 0, nullptr, nullptr);
    int best_i = bidx[0];
    float best_v = bmax[0];
    for (int i = 1; i < 64; ++i) {
        if (bmax[i] > best_v) {
            best_v = bmax[i];
            best_i = bidx[i];
        }
    }
    return best_i;
}

EXPORT void qwen_gpu_prefill_tokens(
    void* handle,
    const int32_t* token_ids,
    int n_tokens,
    int start_pos,
    float* logits_out
) {
    auto* eng = static_cast<QwenGpuEngine*>(handle);
    for (int off = 0; off < n_tokens; off += 4) {
        int cnt = std::min(4, n_tokens - off);
        int is_last = (off + cnt >= n_tokens) ? 1 : 0;
        gpu_forward_micro_batch(eng, token_ids + off, cnt, start_pos + off, is_last);
    }
    if (logits_out) {
        eng->cl.EnqueueReadBuffer(eng->queue, eng->d_logits, 1, 0, (size_t)eng->V_pruned * sizeof(float), logits_out, 0, nullptr, nullptr);
    } else {
        eng->cl.Finish(eng->queue);
    }
}
