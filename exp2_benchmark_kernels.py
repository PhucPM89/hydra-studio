from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
KERNELS_DIR = ROOT / "kernels"
CPP_PATH = KERNELS_DIR / "plastic_avx2.cpp"
DLL_PATH = KERNELS_DIR / "plastic_avx2.dll"
VCVARS = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat")

def compile_avx2_dll() -> Path:

    if not VCVARS.exists():
        raise FileNotFoundError(f"Không tìm thấy Visual Studio vcvars64.bat tại {VCVARS}")
    cmd = (
        f'call "{VCVARS}" >nul && '
        f'cl /nologo /O2 /arch:AVX2 /fp:fast /LD "{CPP_PATH}" /Fe:"{DLL_PATH}" /Fo:"{KERNELS_DIR}\\plastic_avx2.obj"'
    )
    print(f"[Biên dịch] Đang build {CPP_PATH.name} với MSVC /O2 /arch:AVX2 /fp:fast ...")
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise RuntimeError("Biên dịch C++ thất bại!")
    print(f"[Biên dịch] Thành công -> {DLL_PATH} ({DLL_PATH.stat().st_size / 1024:.1f} KB)")
    return DLL_PATH

def load_lib(dll_path: Path):

    lib = ctypes.CDLL(str(dll_path))
    f32_p = ctypes.POINTER(ctypes.c_float)

    step_args = [f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.plastic_step_scalar.argtypes = step_args
    lib.plastic_step_avx2.argtypes = step_args

    scan_args = [f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.plastic_scan_avx2.argtypes = scan_args
    return lib

def ptr(t: torch.Tensor):

    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))

@torch.no_grad()
def pytorch_step_ref(q, k, v, alpha, eta, norm_w, W):

    qn = F.normalize(q, p=2, dim=-1, eps=1e-6)
    kn = F.normalize(k, p=2, dim=-1, eps=1e-6)
    W_dec = alpha.unsqueeze(-1).unsqueeze(-1) * W
    pred = torch.einsum("hij,hj->hi", W_dec, kn)
    u = (v - pred) * eta.unsqueeze(-1)
    W_new = W_dec + torch.einsum("hi,hj->hij", u, kn)
    out = torch.einsum("hij,hj->hi", W_new, qn)
    rms = torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    out = out * rms * norm_w
    return out, W_new

def run_exactness_and_benchmark(lib, H: int, dh: int, label: str):

    print(f"\n=========================================================================")
    print(f"  {label}  (H={H}, dh={dh}, W_fast/head = {dh*dh*4/1024:.1f} KB FP32)")
    print(f"=========================================================================")

    torch.manual_seed(123)
    q = torch.randn(H, dh, dtype=torch.float32).contiguous()
    k = torch.randn(H, dh, dtype=torch.float32).contiguous()
    v = torch.randn(H, dh, dtype=torch.float32).contiguous()
    alpha = torch.sigmoid(torch.randn(H, dtype=torch.float32) + 3.0).contiguous()
    eta = torch.sigmoid(torch.randn(H, dtype=torch.float32)).contiguous()
    norm_w = torch.ones(dh, dtype=torch.float32).contiguous()
    W_init = (torch.randn(H, dh, dh, dtype=torch.float32) * 0.05).contiguous()

    out_pt, W_pt = pytorch_step_ref(q, k, v, alpha, eta, norm_w, W_init.clone())

    W_sc = W_init.clone()
    out_sc = torch.empty_like(q)
    lib.plastic_step_scalar(ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(eta), ptr(norm_w), ptr(W_sc), ptr(out_sc), H, dh)

    W_av = W_init.clone()
    out_av = torch.empty_like(q)
    lib.plastic_step_avx2(ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(eta), ptr(norm_w), ptr(W_av), ptr(out_av), H, dh)

    diff_out = (out_pt - out_av).abs().max().item()
    diff_w = (W_pt - W_av).abs().max().item()
    print(f"  [Kiểm chứng] PyTorch vs AVX2: sai_số_out={diff_out:.2e}, sai_số_W={diff_w:.2e}")
    assert diff_out < 1e-4 and diff_w < 1e-4, "Sai lệch kết quả giữa AVX2 và PyTorch!"

    n_iters = 5000
    for _ in range(50):
        pytorch_step_ref(q, k, v, alpha, eta, norm_w, W_init)
        lib.plastic_step_scalar(ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(eta), ptr(norm_w), ptr(W_sc), ptr(out_sc), H, dh)
        lib.plastic_step_avx2(ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(eta), ptr(norm_w), ptr(W_av), ptr(out_av), H, dh)

    t0 = time.perf_counter()
    W_tmp = W_init.clone()
    for _ in range(1000):
        _, W_tmp = pytorch_step_ref(q, k, v, alpha, eta, norm_w, W_tmp)
    pt_us = (time.perf_counter() - t0) * 1e6 / 1000.0

    t0 = time.perf_counter()
    for _ in range(n_iters):
        lib.plastic_step_scalar(ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(eta), ptr(norm_w), ptr(W_sc), ptr(out_sc), H, dh)
    sc_us = (time.perf_counter() - t0) * 1e6 / n_iters

    t0 = time.perf_counter()
    for _ in range(n_iters):
        lib.plastic_step_avx2(ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(eta), ptr(norm_w), ptr(W_av), ptr(out_av), H, dh)
    av_us = (time.perf_counter() - t0) * 1e6 / n_iters

    T_scan = 1024
    q_seq = torch.randn(T_scan, H * dh, dtype=torch.float32).contiguous()
    k_seq = torch.randn(T_scan, H * dh, dtype=torch.float32).contiguous()
    v_seq = torch.randn(T_scan, H * dh, dtype=torch.float32).contiguous()
    a_seq = torch.sigmoid(torch.randn(T_scan, H, dtype=torch.float32) + 3.0).contiguous()
    e_seq = torch.sigmoid(torch.randn(T_scan, H, dtype=torch.float32)).contiguous()
    o_seq = torch.empty_like(q_seq)
    W_scan = W_init.clone()

    lib.plastic_scan_avx2(ptr(q_seq), ptr(k_seq), ptr(v_seq), ptr(a_seq), ptr(e_seq), ptr(norm_w), ptr(W_scan), ptr(o_seq), T_scan, H, dh)
    n_scans = 30
    t0 = time.perf_counter()
    for _ in range(n_scans):
        lib.plastic_scan_avx2(ptr(q_seq), ptr(k_seq), ptr(v_seq), ptr(a_seq), ptr(e_seq), ptr(norm_w), ptr(W_scan), ptr(o_seq), T_scan, H, dh)
    scan_us_per_tok = (time.perf_counter() - t0) * 1e6 / (n_scans * T_scan)

    bytes_rw = 2.0 * H * dh * dh * 4.0
    flops = 6.0 * H * dh * dh
    bw_gbs = (bytes_rw / (scan_us_per_tok * 1e-6)) / 1e9
    gflops = (flops / (scan_us_per_tok * 1e-6)) / 1e9

    print(f"  1. PyTorch Eager (gọi qua Python)   : {pt_us:8.2f} us/tok  (  1.0x gốc)")
    print(f"  2. C++ Scalar (quét W 3 lượt)       : {sc_us:8.2f} us/tok  ({pt_us/sc_us:5.1f}x nhanh hơn)")
    print(f"  3. C++ AVX2 Gộp 1 Lượt (ctypes)     : {av_us:8.2f} us/tok  ({pt_us/av_us:5.1f}x nhanh hơn)")
    print(f"  4. C++ AVX2 Gộp 1 Lượt (Zero-Py)    : {scan_us_per_tok:8.2f} us/tok  ({pt_us/scan_us_per_tok:5.1f}x nhanh hơn!)")
    print(f"  --> Đo vật lý (chỉ 1 nhân CPU!): Băng thông hiệu dụng = {bw_gbs:5.1f} GB/s | Compute = {gflops:4.1f} GFLOP/s")
    if bw_gbs > 42.0:
        print(f"  --> CHỨNG MINH CHẠY TRÊN L1/L2 CACHE! Vượt trần RAM DDR4 (~40 GB/s) dù chỉ dùng 1 nhân CPU!")

def main():

    torch.set_num_threads(1)
    dll = compile_avx2_dll()
    lib = load_lib(dll)

    run_exactness_and_benchmark(lib, H=4, dh=32, label="Cấu hình A: Micro Model (d=128, H=4, dh=32)")

    run_exactness_and_benchmark(lib, H=12, dh=64, label="Cấu hình B: Layer LLM 200M thật (d=768, H=12, dh=64)")

if __name__ == "__main__":
    main()
