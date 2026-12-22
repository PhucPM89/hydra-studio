#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_MAX_CLOCK_FREQUENCY 0x100C
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE 0x1010
#define CL_DEVICE_LOCAL_MEM_SIZE 0x1023
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_ALLOC_HOST_PTR (1 << 4)
#define CL_MAP_WRITE (1 << 1)
#define CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE (1 << 0)
#define CL_PROGRAM_BUILD_LOG 0x1183

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_bitfield cl_map_flags;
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
typedef void* (__stdcall *pfn_clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_map_flags, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*);
typedef cl_int (__stdcall *pfn_clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*);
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

static const char* KERNEL_SRC = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void vram_bw_copy(__global const float4* src, __global float4* dst, int n) {
    int idx = get_global_id(0);
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

__kernel void gemv_fp16(__global const half* W, __global const half* x, __global float* y, int M, int K) {
    int row = get_group_id(0);
    int lid = get_local_id(0);
    int lsize = get_local_size(0);
    if (row >= M) return;
    __global const half4* wrow = (__global const half4*)(W + (size_t)row * K);
    __global const half4* x4 = (__global const half4*)x;
    int K4 = K >> 2;
    float acc = 0.0f;
    for (int i = lid; i < K4; i += lsize) {
        float4 wv = convert_float4(wrow[i]);
        float4 xv = convert_float4(x4[i]);
        acc += dot(wv, xv);
    }
    __local float sbuf[256];
    sbuf[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsize >> 1; s > 0; s >>= 1) {
        if (lid < s) sbuf[lid] += sbuf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row] = sbuf[0];
}

__kernel void gemm_fp16_b16(__global const half* W, __global const half* X, __global float* Y, int M, int N, int K) {
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (row >= M || col >= N) return;
    __local half tileW[16][16];
    __local half tileX[16][16];
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    float acc = 0.0f;
    for (int t = 0; t < K; t += 16) {
        tileW[ly][lx] = W[(size_t)row * K + (t + lx)];
        tileX[ly][lx] = X[(size_t)(t + ly) * N + col];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < 16; ++k) {
            acc += (float)tileW[ly][k] * (float)tileX[k][lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    Y[(size_t)row * N + col] = acc;
}

__kernel void gemm_fp16_reg4x4(__global const half* W, __global const half* X, __global float* Y, int M, int N, int K) {
    int bx = get_group_id(0) * 64;
    int by = get_group_id(1) * 64;
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    __local float As[64][16];
    __local float Bs[16][64];
    float c[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            c[i][j] = 0.0f;

    int tid = ly * 16 + lx;
    int aRow = tid >> 2;
    int aCol = (tid & 3) << 2;
    int bRow = tid >> 4;
    int bCol = (tid & 15) << 2;

    for (int t = 0; t < K; t += 16) {
        float4 av = convert_float4(vload4(0, W + (size_t)(by + aRow) * K + t + aCol));
        As[aRow][aCol + 0] = av.x;
        As[aRow][aCol + 1] = av.y;
        As[aRow][aCol + 2] = av.z;
        As[aRow][aCol + 3] = av.w;

        float4 bv = convert_float4(vload4(0, X + (size_t)(t + bRow) * N + bx + bCol));
        Bs[bRow][bCol + 0] = bv.x;
        Bs[bRow][bCol + 1] = bv.y;
        Bs[bRow][bCol + 2] = bv.z;
        Bs[bRow][bCol + 3] = bv.w;

        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < 16; ++k) {
            float a0 = As[ly * 4 + 0][k];
            float a1 = As[ly * 4 + 1][k];
            float a2 = As[ly * 4 + 2][k];
            float a3 = As[ly * 4 + 3][k];
            float b0 = Bs[k][lx * 4 + 0];
            float b1 = Bs[k][lx * 4 + 1];
            float b2 = Bs[k][lx * 4 + 2];
            float b3 = Bs[k][lx * 4 + 3];
            c[0][0] = fma(a0, b0, c[0][0]); c[0][1] = fma(a0, b1, c[0][1]); c[0][2] = fma(a0, b2, c[0][2]); c[0][3] = fma(a0, b3, c[0][3]);
            c[1][0] = fma(a1, b0, c[1][0]); c[1][1] = fma(a1, b1, c[1][1]); c[1][2] = fma(a1, b2, c[1][2]); c[1][3] = fma(a1, b3, c[1][3]);
            c[2][0] = fma(a2, b0, c[2][0]); c[2][1] = fma(a2, b1, c[2][1]); c[2][2] = fma(a2, b2, c[2][2]); c[2][3] = fma(a2, b3, c[2][3]);
            c[3][0] = fma(a3, b0, c[3][0]); c[3][1] = fma(a3, b1, c[3][1]); c[3][2] = fma(a3, b2, c[3][2]); c[3][3] = fma(a3, b3, c[3][3]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 4; ++i) {
        int gr = by + ly * 4 + i;
        int gc = bx + lx * 4;
        Y[(size_t)gr * N + gc + 0] = c[i][0];
        Y[(size_t)gr * N + gc + 1] = c[i][1];
        Y[(size_t)gr * N + gc + 2] = c[i][2];
        Y[(size_t)gr * N + gc + 3] = c[i][3];
    }
}
)CLC";

int main() {
    HMODULE mod = LoadLibraryA("OpenCL.dll");
    if (!mod) {
        std::printf("ERROR: OpenCL.dll not found\n");
        return 1;
    }

    auto clGetPlatformIDs = (pfn_clGetPlatformIDs)GetProcAddress(mod, "clGetPlatformIDs");
    auto clGetDeviceIDs = (pfn_clGetDeviceIDs)GetProcAddress(mod, "clGetDeviceIDs");
    auto clGetDeviceInfo = (pfn_clGetDeviceInfo)GetProcAddress(mod, "clGetDeviceInfo");
    auto clCreateContext = (pfn_clCreateContext)GetProcAddress(mod, "clCreateContext");
    auto clCreateCommandQueue = (pfn_clCreateCommandQueue)GetProcAddress(mod, "clCreateCommandQueue");
    auto clCreateBuffer = (pfn_clCreateBuffer)GetProcAddress(mod, "clCreateBuffer");
    auto clEnqueueWriteBuffer = (pfn_clEnqueueWriteBuffer)GetProcAddress(mod, "clEnqueueWriteBuffer");
    auto clEnqueueReadBuffer = (pfn_clEnqueueReadBuffer)GetProcAddress(mod, "clEnqueueReadBuffer");
    auto clEnqueueMapBuffer = (pfn_clEnqueueMapBuffer)GetProcAddress(mod, "clEnqueueMapBuffer");
    auto clEnqueueUnmapMemObject = (pfn_clEnqueueUnmapMemObject)GetProcAddress(mod, "clEnqueueUnmapMemObject");
    auto clCreateProgramWithSource = (pfn_clCreateProgramWithSource)GetProcAddress(mod, "clCreateProgramWithSource");
    auto clBuildProgram = (pfn_clBuildProgram)GetProcAddress(mod, "clBuildProgram");
    auto clGetProgramBuildInfo = (pfn_clGetProgramBuildInfo)GetProcAddress(mod, "clGetProgramBuildInfo");
    auto clCreateKernel = (pfn_clCreateKernel)GetProcAddress(mod, "clCreateKernel");
    auto clSetKernelArg = (pfn_clSetKernelArg)GetProcAddress(mod, "clSetKernelArg");
    auto clEnqueueNDRangeKernel = (pfn_clEnqueueNDRangeKernel)GetProcAddress(mod, "clEnqueueNDRangeKernel");
    auto clFinish = (pfn_clFinish)GetProcAddress(mod, "clFinish");
    auto clReleaseMemObject = (pfn_clReleaseMemObject)GetProcAddress(mod, "clReleaseMemObject");
    auto clReleaseKernel = (pfn_clReleaseKernel)GetProcAddress(mod, "clReleaseKernel");
    auto clReleaseProgram = (pfn_clReleaseProgram)GetProcAddress(mod, "clReleaseProgram");
    auto clReleaseCommandQueue = (pfn_clReleaseCommandQueue)GetProcAddress(mod, "clReleaseCommandQueue");
    auto clReleaseContext = (pfn_clReleaseContext)GetProcAddress(mod, "clReleaseContext");

    cl_uint nplat = 0;
    clGetPlatformIDs(0, nullptr, &nplat);
    std::vector<cl_platform_id> plats(nplat);
    clGetPlatformIDs(nplat, plats.data(), nullptr);

    cl_device_id best_dev = nullptr;
    for (auto p : plats) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
        std::vector<cl_device_id> devs(ndev);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr);
        for (auto d : devs) {
            char name[256] = {0};
            cl_ulong mem = 0, max_alloc = 0;
            cl_uint cus = 0, clk = 0, unified = 1;
            clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(name), name, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clk), &clk, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
            std::printf("GPU FOUND: %s | Discrete=%u | CUs=%u | Clock=%u MHz | VRAM=%.2f GB | MaxAlloc=%.2f GB\n",
                        name, unified == 0 ? 1u : 0u, cus, clk, mem / 1e9, max_alloc / 1e9);
            if (unified == 0) {
                best_dev = d;
            }
        }
    }
    if (!best_dev) {
        std::printf("ERROR: No GPU device found\n");
        return 1;
    }

    cl_int err = 0;
    cl_context ctx = clCreateContext(nullptr, 1, &best_dev, nullptr, nullptr, &err);
    cl_command_queue q_comp = clCreateCommandQueue(ctx, best_dev, 0, &err);
    cl_command_queue q_dma = clCreateCommandQueue(ctx, best_dev, 0, &err);

    const char* srcs[1] = { KERNEL_SRC };
    size_t slen = std::strlen(KERNEL_SRC);
    cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, &slen, &err);
    err = clBuildProgram(prog, 1, &best_dev, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        clGetProgramBuildInfo(prog, best_dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        clGetProgramBuildInfo(prog, best_dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        std::printf("BUILD ERROR (%d):\n%s\n", err, log.c_str());
        return 1;
    }

    cl_kernel k_copy = clCreateKernel(prog, "vram_bw_copy", &err);
    cl_kernel k_gemv = clCreateKernel(prog, "gemv_fp16", &err);
    cl_kernel k_gemm16 = clCreateKernel(prog, "gemm_fp16_b16", &err);
    cl_kernel k_gemm64 = clCreateKernel(prog, "gemm_fp16_reg4x4", &err);

    {
        int n4 = 16 * 1024 * 1024;
        size_t bytes = (size_t)n4 * 16;
        cl_mem d_a = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        cl_mem d_b = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        clSetKernelArg(k_copy, 0, sizeof(cl_mem), &d_a);
        clSetKernelArg(k_copy, 1, sizeof(cl_mem), &d_b);
        clSetKernelArg(k_copy, 2, sizeof(int), &n4);
        size_t gsz = (size_t)n4;
        size_t lsz = 256;
        clEnqueueNDRangeKernel(q_comp, k_copy, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        clFinish(q_comp);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 20; ++r) {
            clEnqueueNDRangeKernel(q_comp, k_copy, 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
        }
        clFinish(q_comp);
        double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        double gbs = (2.0 * bytes * 20.0 / dt) / 1e9;
        std::printf("VRAM_BANDWIDTH_GBS: %.2f (256 MB copy x20 in %.3fs)\n", gbs, dt);
        clReleaseMemObject(d_a);
        clReleaseMemObject(d_b);
    }

    {
        size_t chunk_5mb = 5 * 1024 * 1024;
        size_t chunk_64mb = 64 * 1024 * 1024;
        std::vector<uint8_t> h_pageable(chunk_64mb, 1);
        cl_mem d_dst = clCreateBuffer(ctx, CL_MEM_READ_WRITE, chunk_64mb, nullptr, &err);
        cl_mem h_pinned_mem = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, chunk_64mb, nullptr, &err);
        void* pinned_ptr = clEnqueueMapBuffer(q_dma, h_pinned_mem, 1, CL_MAP_WRITE, 0, chunk_64mb, 0, nullptr, nullptr, &err);
        std::memset(pinned_ptr, 2, chunk_64mb);

        clEnqueueWriteBuffer(q_dma, d_dst, 1, 0, chunk_64mb, h_pageable.data(), 0, nullptr, nullptr);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 15; ++r)
            clEnqueueWriteBuffer(q_dma, d_dst, 0, 0, chunk_64mb, h_pageable.data(), 0, nullptr, nullptr);
        clFinish(q_dma);
        double dt_p = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        std::printf("PCIE_DMA_64MB_PAGEABLE_GBS: %.2f\n", (chunk_64mb * 15.0 / dt_p) / 1e9);

        clEnqueueWriteBuffer(q_dma, d_dst, 1, 0, chunk_64mb, pinned_ptr, 0, nullptr, nullptr);
        t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 15; ++r)
            clEnqueueWriteBuffer(q_dma, d_dst, 0, 0, chunk_64mb, pinned_ptr, 0, nullptr, nullptr);
        clFinish(q_dma);
        double dt_pin = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        std::printf("PCIE_DMA_64MB_PINNED_GBS: %.2f\n", (chunk_64mb * 15.0 / dt_pin) / 1e9);

        t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 80; ++r)
            clEnqueueWriteBuffer(q_dma, d_dst, 0, 0, chunk_5mb, pinned_ptr, 0, nullptr, nullptr);
        clFinish(q_dma);
        double dt_5 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        std::printf("PCIE_DMA_5MB_SUPERBLOCK_GBS: %.2f (%.3f ms per 5MB block)\n",
                    (chunk_5mb * 80.0 / dt_5) / 1e9, (dt_5 / 80.0) * 1000.0);

        clEnqueueUnmapMemObject(q_dma, h_pinned_mem, pinned_ptr, 0, nullptr, nullptr);
        clReleaseMemObject(h_pinned_mem);
        clReleaseMemObject(d_dst);
    }

    {
        int M = 4096, K = 4096;
        size_t w_bytes = (size_t)M * K * 2;
        cl_mem d_W = clCreateBuffer(ctx, CL_MEM_READ_ONLY, w_bytes, nullptr, &err);
        cl_mem d_X1 = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)K * 2, nullptr, &err);
        cl_mem d_Y1 = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)M * 4, nullptr, &err);
        std::vector<uint16_t> z(M * K, 0x3C00);
        clEnqueueWriteBuffer(q_comp, d_W, 1, 0, w_bytes, z.data(), 0, nullptr, nullptr);
        clEnqueueWriteBuffer(q_comp, d_X1, 1, 0, (size_t)K * 2, z.data(), 0, nullptr, nullptr);

        clSetKernelArg(k_gemv, 0, sizeof(cl_mem), &d_W);
        clSetKernelArg(k_gemv, 1, sizeof(cl_mem), &d_X1);
        clSetKernelArg(k_gemv, 2, sizeof(cl_mem), &d_Y1);
        clSetKernelArg(k_gemv, 3, sizeof(int), &M);
        clSetKernelArg(k_gemv, 4, sizeof(int), &K);
        size_t g1 = (size_t)M * 256, l1 = 256;
        clEnqueueNDRangeKernel(q_comp, k_gemv, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
        clFinish(q_comp);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 50; ++r)
            clEnqueueNDRangeKernel(q_comp, k_gemv, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
        clFinish(q_comp);
        double dt1 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() / 50.0;
        double bw1 = (w_bytes / dt1) / 1e9;
        double gflops1 = (2.0 * M * K / dt1) / 1e9;
        std::printf("GPU_GEMV_B1_4096x4096: %.3f ms | %.1f GB/s | %.1f GFLOPS\n", dt1 * 1000.0, bw1, gflops1);

        int N16 = 16;
        cl_mem d_X16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)K * N16 * 2, nullptr, &err);
        cl_mem d_Y16 = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)M * N16 * 4, nullptr, &err);
        clEnqueueWriteBuffer(q_comp, d_X16, 1, 0, (size_t)K * N16 * 2, z.data(), 0, nullptr, nullptr);
        clSetKernelArg(k_gemm16, 0, sizeof(cl_mem), &d_W);
        clSetKernelArg(k_gemm16, 1, sizeof(cl_mem), &d_X16);
        clSetKernelArg(k_gemm16, 2, sizeof(cl_mem), &d_Y16);
        clSetKernelArg(k_gemm16, 3, sizeof(int), &M);
        clSetKernelArg(k_gemm16, 4, sizeof(int), &N16);
        clSetKernelArg(k_gemm16, 5, sizeof(int), &K);
        size_t g16[2] = {(size_t)N16, (size_t)M};
        size_t l16[2] = {16, 16};
        clEnqueueNDRangeKernel(q_comp, k_gemm16, 2, nullptr, g16, l16, 0, nullptr, nullptr);
        clFinish(q_comp);
        t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 30; ++r)
            clEnqueueNDRangeKernel(q_comp, k_gemm16, 2, nullptr, g16, l16, 0, nullptr, nullptr);
        clFinish(q_comp);
        double dt16 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() / 30.0;
        double gflops16 = (2.0 * M * N16 * K / dt16) / 1e9;
        std::printf("GPU_GEMM_B16_4096x4096: %.3f ms (%.2fx vs 16x GEMV) | %.1f GFLOPS\n",
                    dt16 * 1000.0, (dt1 * 16.0) / dt16, gflops16);

        int N64 = 1024;
        cl_mem d_X64 = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)K * N64 * 2, nullptr, &err);
        cl_mem d_Y64 = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)M * N64 * 4, nullptr, &err);
        clSetKernelArg(k_gemm64, 0, sizeof(cl_mem), &d_W);
        clSetKernelArg(k_gemm64, 1, sizeof(cl_mem), &d_X64);
        clSetKernelArg(k_gemm64, 2, sizeof(cl_mem), &d_Y64);
        clSetKernelArg(k_gemm64, 3, sizeof(int), &M);
        clSetKernelArg(k_gemm64, 4, sizeof(int), &N64);
        clSetKernelArg(k_gemm64, 5, sizeof(int), &K);
        size_t g64[2] = {(size_t)(N64 / 4), (size_t)(M / 4)};
        size_t l64[2] = {16, 16};
        clEnqueueNDRangeKernel(q_comp, k_gemm64, 2, nullptr, g64, l64, 0, nullptr, nullptr);
        clFinish(q_comp);
        t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 10; ++r)
            clEnqueueNDRangeKernel(q_comp, k_gemm64, 2, nullptr, g64, l64, 0, nullptr, nullptr);
        clFinish(q_comp);
        double dt64 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() / 10.0;
        double tflops64 = (2.0 * M * N64 * K / dt64) / 1e12;
        std::printf("GPU_GEMM_B1024_4096x4096: %.3f ms | %.2f TFLOPS\n", dt64 * 1000.0, tflops64);

        clReleaseMemObject(d_W);
        clReleaseMemObject(d_X1);
        clReleaseMemObject(d_Y1);
        clReleaseMemObject(d_X16);
        clReleaseMemObject(d_Y16);
        clReleaseMemObject(d_X64);
        clReleaseMemObject(d_Y64);
    }

    clReleaseKernel(k_copy);
    clReleaseKernel(k_gemv);
    clReleaseKernel(k_gemm16);
    clReleaseKernel(k_gemm64);
    clReleaseProgram(prog);
    clReleaseCommandQueue(q_comp);
    clReleaseCommandQueue(q_dma);
    clReleaseContext(ctx);
    return 0;
}
