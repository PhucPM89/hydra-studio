from __future__ import annotations

import ctypes
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CPP_PATH = ROOT / "kernels" / "qwen3_moe_hydra.cpp"
DLL_PATH = ROOT / "kernels" / "qwen3_moe_hydra.dll"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"


class HydraStats(ctypes.Structure):
    _fields_ = [
        ("tier1_vram_hits", ctypes.c_uint64),
        ("tier2_ram_hits", ctypes.c_uint64),
        ("tier3_nvme_misses", ctypes.c_uint64),
        ("promotions", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("ram_bytes", ctypes.c_uint64),
    ]


def compile_hydra_dll():
    cmd = f'call "{VCVARS}" >nul && cl /O2 /arch:AVX2 /openmp /EHsc /std:c++17 /LD "{CPP_PATH}" /Fe:"{DLL_PATH}"'
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{proc.stdout}\n{proc.stderr}")


def load_hydra_lib():
    lib = ctypes.CDLL(str(DLL_PATH))
    lib.quantize_matrix_q4_fp16s.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.quantize_matrix_q4_fp16s.restype = None
    lib.quantize_embed_q8.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.quantize_embed_q8.restype = None
    lib.hydra_load.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.hydra_load.restype = ctypes.c_void_p
    lib.hydra_free.argtypes = [ctypes.c_void_p]
    lib.hydra_free.restype = None
    lib.hydra_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(HydraStats)]
    lib.hydra_get_stats.restype = None
    lib.hydra_reset_stats.argtypes = [ctypes.c_void_p]
    lib.hydra_reset_stats.restype = None
    lib.hydra_forward_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hydra_forward_token.restype = None
    return lib


def q4_pack_np(lib, w_np: np.ndarray) -> tuple[bytes, bytes]:
    w = np.ascontiguousarray(w_np, dtype=np.float32)
    M, K = w.shape
    q = np.empty((M, K // 32 * 16), dtype=np.uint8)
    s = np.empty((M, K // 32), dtype=np.uint16)
    lib.quantize_matrix_q4_fp16s(
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        M,
        K,
    )
    return q.tobytes(), s.tobytes()


def rms_norm_t(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def apply_rope_t(x: torch.Tensor, pos: int, dh: int, theta: float) -> torch.Tensor:
    half = dh // 2
    idx = torch.arange(half, dtype=torch.float64)
    freqs = 1.0 / (theta ** (2.0 * idx / dh))
    ang = pos * freqs
    c = torch.cos(ang).float()
    s = torch.sin(ang).float()
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def main():
    print("=============================================================================")
    print("  EXP 8A — HYDRA 3-TIER MoE ENGINE PARITY TEST (Qwen3-MoE 2048D / 128E / top8)")
    print("=============================================================================", flush=True)

    compile_hydra_dll()
    lib = load_hydra_lib()

    torch.manual_seed(1234)
    L, D, H_q, H_kv, dh, E, topK, inter, V = 2, 2048, 32, 4, 128, 32, 8, 768, 2048
    q_dim, kv_dim = H_q * dh, H_kv * dh
    theta = 10000000.0
    eps = 1e-6

    embed = torch.randn(V, D) * 0.04
    final_norm = torch.ones(D) + torch.randn(D) * 0.05
    lm_head = torch.randn(V, D) * 0.02

    layers = []
    for _ in range(L):
        lw = {
            "norm1": torch.ones(D) + torch.randn(D) * 0.05,
            "norm2": torch.ones(D) + torch.randn(D) * 0.05,
            "q_norm": torch.ones(dh) + torch.randn(dh) * 0.05,
            "k_norm": torch.ones(dh) + torch.randn(dh) * 0.05,
            "router": torch.randn(E, D) * 0.05,
            "q": torch.randn(q_dim, D) * 0.02,
            "k": torch.randn(kv_dim, D) * 0.02,
            "v": torch.randn(kv_dim, D) * 0.02,
            "o": torch.randn(D, q_dim) * 0.02,
            "experts": [
                (
                    torch.randn(inter, D) * 0.02,
                    torch.randn(inter, D) * 0.02,
                    torch.randn(D, inter) * 0.02,
                )
                for _ in range(E)
            ],
        }
        layers.append(lw)

    seq = [11, 42, 7, 109, 55, 88, 3, 212, 42, 11, 7, 109]
    k_caches = [torch.zeros(len(seq), H_kv, dh) for _ in range(L)]
    v_caches = [torch.zeros(len(seq), H_kv, dh) for _ in range(L)]
    ref_logits = []

    with torch.no_grad():
        for pos, tid in enumerate(seq):
            x = embed[tid].clone()
            for li, lw in enumerate(layers):
                xn = rms_norm_t(x, lw["norm1"], eps)
                q = F.linear(xn, lw["q"]).view(H_q, dh)
                k = F.linear(xn, lw["k"]).view(H_kv, dh)
                v = F.linear(xn, lw["v"]).view(H_kv, dh)
                q = apply_rope_t(rms_norm_t(q, lw["q_norm"], eps), pos, dh, theta)
                k = apply_rope_t(rms_norm_t(k, lw["k_norm"], eps), pos, dh, theta)
                k_caches[li][pos] = k
                v_caches[li][pos] = v

                attn_heads = []
                kv_grp = H_q // H_kv
                for h in range(H_q):
                    kvh = h // kv_grp
                    ks = k_caches[li][: pos + 1, kvh, :]
                    vs = v_caches[li][: pos + 1, kvh, :]
                    sc = (ks @ q[h]) / (dh ** 0.5)
                    probs = torch.softmax(sc, dim=0)
                    attn_heads.append(probs @ vs)
                attn_out = torch.cat(attn_heads, dim=0)
                x = x + F.linear(attn_out, lw["o"])

                xn = rms_norm_t(x, lw["norm2"], eps)
                rlog = F.linear(xn, lw["router"])
                rprobs = torch.softmax(rlog, dim=-1)
                top_vals, top_idx = torch.topk(rprobs, topK)
                top_vals = top_vals / top_vals.sum()
                delta = torch.zeros_like(x)
                for k_i in range(topK):
                    e = int(top_idx[k_i].item())
                    w = float(top_vals[k_i].item())
                    wg, wu, wd = lw["experts"][e]
                    act = F.silu(F.linear(xn, wg)) * F.linear(xn, wu)
                    delta += w * F.linear(act, wd)
                x = x + delta
            if pos == len(seq) - 1:
                ref_logits = F.linear(rms_norm_t(x, final_norm, eps), lm_head).numpy()

    with tempfile.TemporaryDirectory() as td:
        core_p = Path(td) / "test_core.bin"
        exp_p = Path(td) / "test_experts.bin"

        emb_q8 = np.empty((V, D), dtype=np.int8)
        emb_sc = np.empty(V, dtype=np.float32)
        emb_np = np.ascontiguousarray(embed.numpy(), dtype=np.float32)
        lib.quantize_embed_q8(
            emb_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            emb_q8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            emb_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            V,
            D,
        )

        with open(core_p, "wb") as fc:
            hdr = [0x3142334D, L, D, H_q, H_kv, dh, E, topK, inter, V, 1, int(theta), 0, 0, 0, 0]
            fc.write(struct.pack("<16i", *hdr))
            fc.write(emb_q8.tobytes())
            fc.write(emb_sc.tobytes())
            fc.write(final_norm.numpy().astype(np.float32).tobytes())
            q_b, s_b = q4_pack_np(lib, lm_head.numpy())
            fc.write(q_b)
            fc.write(s_b)
            for lw in layers:
                fc.write(lw["norm1"].numpy().astype(np.float32).tobytes())
                fc.write(lw["norm2"].numpy().astype(np.float32).tobytes())
                fc.write(lw["q_norm"].numpy().astype(np.float32).tobytes())
                fc.write(lw["k_norm"].numpy().astype(np.float32).tobytes())
                fc.write(lw["router"].numpy().astype(np.float32).tobytes())
                for kname in ("q", "k", "v", "o"):
                    qb, sb = q4_pack_np(lib, lw[kname].numpy())
                    fc.write(qb)
                    fc.write(sb)

        with open(exp_p, "wb") as fe:
            for lw in layers:
                for wg, wu, wd in lw["experts"]:
                    gq, gs = q4_pack_np(lib, wg.numpy())
                    uq, us = q4_pack_np(lib, wu.numpy())
                    dq, ds = q4_pack_np(lib, wd.numpy())
                    rec = gq + gs + uq + us + dq + ds
                    pad = (4096 - (len(rec) % 4096)) % 4096
                    fe.write(rec + b"\x00" * pad)

        regimes = [
            ("Tier2+Tier3 (CPU+NVMe, 0 VRAM exp)", 0, 24),
            ("Tier1 Only  (100% RX 5500M VRAM)  ", 64, 64),
            ("3-Tier Hydra(VRAM+RAM+NVMe+Promo) ", 12, 32),
        ]

        out_buf = np.empty(V, dtype=np.float32)
        out_ptr = out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        for label, vs, rs in regimes:
            h = lib.hydra_load(str(core_p).encode(), str(exp_p).encode(), 128, vs, rs, 10)
            assert h, f"hydra_load failed for {label}"
            t0 = time.perf_counter()
            for pos, tid in enumerate(seq):
                lib.hydra_forward_token(h, tid, pos, 1 if pos == len(seq) - 1 else 0, out_ptr)
            dt = time.perf_counter() - t0
            st = HydraStats()
            lib.hydra_get_stats(h, ctypes.byref(st))
            cos = float(np.dot(out_buf, ref_logits) / (np.linalg.norm(out_buf) * np.linalg.norm(ref_logits) + 1e-12))
            mdiff = float(np.max(np.abs(out_buf - ref_logits)))
            top1_ok = int(np.argmax(out_buf)) == int(np.argmax(ref_logits))
            print(
                f"  {label} | cos={cos:.6f} | max_diff={mdiff:.4f} | top1={top1_ok} | "
                f"T1_VRAM={st.tier1_vram_hits} T2_RAM={st.tier2_ram_hits} T3_NVMe={st.tier3_nvme_misses} Promos={st.promotions} | {dt*1000:.1f}ms",
                flush=True,
            )
            lib.hydra_free(h)


if __name__ == "__main__":
    main()
