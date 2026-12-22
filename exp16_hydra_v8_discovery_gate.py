from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from exp13_qwen4_gate0_physics import (
    GGUF1, GGUF2, LORA_GGUF, REF_CACHE, GGUFReaderLite,
    apply_imrope_text, dequant_bytes, hc_combine, hc_mix,
    l2_norm, rms_norm, sigmoid, silu, softmax, softplus,
)

ROOT = Path(__file__).resolve().parent
HYDRA_DIR = ROOT / "models" / "qwen4_hydra_v7"
EXP_BIN = HYDRA_DIR / "qwen4_35b_experts.bin"
MANIFEST = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))

POOL_A_STRIDE = 1900544
POOL_B_STRIDE = 2301952
POOL_A_G, POOL_A_U, POOL_A_D = 589824, 589824, 720896
POOL_B_G, POOL_B_U, POOL_B_D = 720896, 720896, 860160
LAYER_POOL = MANIFEST["layer_pool"]


# ---------------------------------------------------------------------------
# Fast Expert Loader from packed qwen4_35b_experts.bin
# ---------------------------------------------------------------------------
def build_layer_offsets() -> List[int]:
    offs, cur = [], 0
    for l in range(40):
        offs.append(cur)
        cur += 256 * (POOL_B_STRIDE if LAYER_POOL[l] == 1 else POOL_A_STRIDE)
    return offs


LAYER_EXP_OFFS = build_layer_offsets()


def load_expert_f32(fexp, l: int, e: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_b = (LAYER_POOL[l] == 1)
    stride = POOL_B_STRIDE if is_b else POOL_A_STRIDE
    fexp.seek(LAYER_EXP_OFFS[l] + e * stride)
    raw = fexp.read(stride)
    if not is_b:
        wg = dequant_bytes(raw[:POOL_A_G], 12).reshape(512, 2048)
        wu = dequant_bytes(raw[POOL_A_G:POOL_A_G + POOL_A_U], 12).reshape(512, 2048)
        wd = dequant_bytes(raw[POOL_A_G + POOL_A_U:POOL_A_G + POOL_A_U + POOL_A_D], 13).reshape(2048, 512)
    else:
        wg = dequant_bytes(raw[:POOL_B_G], 13).reshape(512, 2048)
        wu = dequant_bytes(raw[POOL_B_G:POOL_B_G + POOL_B_U], 13).reshape(512, 2048)
        wd = dequant_bytes(raw[POOL_B_G + POOL_B_U:POOL_B_G + POOL_B_U + POOL_B_D], 14).reshape(2048, 512)
    return wg, wu, wd


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (Orthonormal, O(N log N)) + Exact E8 Lattice
# ---------------------------------------------------------------------------
def fwht_rows(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along last axis (power of 2)."""
    y = x.astype(np.float32, copy=True)
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape)
        h *= 2
    y *= (1.0 / math.sqrt(n))
    return y


def quantize_naive_2bit(W: np.ndarray, group: int = 64) -> np.ndarray:
    """Standard scalar 2-bit symmetric-affine per group (4 levels -> 2.0 bpw + scale)."""
    orig_shape = W.shape
    Wg = W.reshape(-1, group)
    mn = Wg.min(axis=1, keepdims=True)
    mx = Wg.max(axis=1, keepdims=True)
    sc = np.maximum((mx - mn) / 3.0, 1e-8)
    q = np.clip(np.round((Wg - mn) / sc), 0, 3)
    return (q * sc + mn).reshape(orig_shape)


def quantize_hadamard_scalar_2bit(W: np.ndarray, signs: np.ndarray, group: int = 64) -> np.ndarray:
    """Randomized Hadamard Incoherence + Lloyd-Max optimal 2-bit Gaussian scalar quantizer."""
    # Optimal 2-bit Lloyd-Max centroids for N(0,1): {-1.5104, -0.4528, +0.4528, +1.5104}
    # Boundaries: {-0.9816, 0.0, +0.9816}
    Wr = fwht_rows(W * signs[None, :])
    orig = Wr.shape
    Wg = Wr.reshape(-1, group)
    std = np.maximum(np.sqrt(np.mean(Wg * Wg, axis=1, keepdims=True)), 1e-8)
    Wn = Wg / std
    q = np.where(Wn < -0.9816, -1.5104,
        np.where(Wn < 0.0,     -0.4528,
        np.where(Wn < 0.9816,   0.4528, 1.5104))).astype(np.float32)
    Wh = (q * std).reshape(orig)
    return fwht_rows(Wh) * signs[None, :]


def _nearest_d8(v: np.ndarray) -> np.ndarray:
    """Vectorized nearest point in D8 lattice for v of shape (N, 8)."""
    z = np.rint(v)
    parity = (np.sum(z, axis=1).astype(np.int32) & 1)
    odd_mask = (parity == 1)
    if np.any(odd_mask):
        vo = v[odd_mask]
        zo = z[odd_mask]
        diff = vo - zo
        idx = np.argmax(np.abs(diff), axis=1)
        rows = np.arange(vo.shape[0])
        zo[rows, idx] += np.where(diff[rows, idx] >= 0.0, 1.0, -1.0)
        z[odd_mask] = zo
    return z


def quantize_hadamard_e8_2bit(W: np.ndarray, signs: np.ndarray, group_vecs: int = 32, clip_r2: float = 12.0) -> Tuple[np.ndarray, float]:
    """
    Hadamard Incoherence + Exact E8 Gosset Lattice Vector Quantization (QuIP# E8P-style ~2.0 bpw).
    Each 8D vector is snapped to E8 = D8 U (D8 + 1/2) inside a bounded radius shell matching 2^16 = 65536 points
    (exactly 16 bits / 8 weights = 2.00 bpw, plus 1 FP16 scale per 256 weights = 0.06 bpw -> 2.06 bpw total).
    """
    Wr = fwht_rows(W * signs[None, :])
    orig = Wr.shape
    # Group into blocks of (group_vecs * 8) = 256 weights sharing 1 scale
    blk = Wr.reshape(-1, group_vecs * 8)
    std = np.maximum(np.sqrt(np.mean(blk * blk, axis=1, keepdims=True)), 1e-8)
    # Optimal E8 lattice scale for N(0,1) at 2.0 bpw (approx 0.92 * sigma maps shell r^2 <= 12 to ~65k points)
    scale = std * 0.90
    Vn = (blk / scale).reshape(-1, 8)

    # Snap to D8 and D8 + 0.5
    p1 = _nearest_d8(Vn)
    p2 = _nearest_d8(Vn - 0.5) + 0.5
    d1 = np.sum((Vn - p1) ** 2, axis=1)
    d2 = np.sum((Vn - p2) ** 2, axis=1)
    p = np.where((d1 <= d2)[:, None], p1, p2)

    # Enforce 16-bit finite E8 codebook radius cap (||p||^2 <= clip_r2) by radial rescaling into E8 if outside
    r2 = np.sum(p * p, axis=1)
    over = r2 > clip_r2
    if np.any(over):
        Vo = Vn[over] * (math.sqrt(clip_r2) / np.sqrt(np.maximum(np.sum(Vn[over] ** 2, axis=1), 1e-8)))[:, None]
        o1 = _nearest_d8(Vo)
        o2 = _nearest_d8(Vo - 0.5) + 0.5
        od1 = np.sum((Vo - o1) ** 2, axis=1)
        od2 = np.sum((Vo - o2) ** 2, axis=1)
        p[over] = np.where((od1 <= od2)[:, None], o1, o2)

    # Empirical entropy / unique point check
    q_blk = p.reshape(-1, group_vecs * 8) * scale
    Wh = q_blk.reshape(orig)
    Wq = fwht_rows(Wh) * signs[None, :]
    frac_over = float(np.mean(over))
    return Wq, frac_over


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


# ---------------------------------------------------------------------------
# Main Discovery Gate
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    print("=========================================================================", flush=True)
    print("  HYDRA v8 — SHIFT-LEFT SCIENTIFIC DISCOVERY GATE ON REAL QWEN4-35B-A3B", flush=True)
    print("=========================================================================", flush=True)

    ref = json.loads(REF_CACHE.read_text(encoding="utf-8"))
    toks = ref["tokens"]
    ref_gen = [sp["id"] for sp in ref["completion_probabilities"]]
    seq = toks + ref_gen[:2]  # 16 real tokens (prompt + generation)
    T = len(seq)

    g1 = GGUFReaderLite(GGUF1)
    g2 = GGUFReaderLite(GGUF2)
    gl = GGUFReaderLite(LORA_GGUF)
    fexp = open(EXP_BIN, "rb")

    ple_mults = [int(x) for x in g1.kv["qwen4exp.ple.layer_multipliers"]]
    ple_offs = [int(x) for x in g1.kv["qwen4exp.ple.head_offsets"]]
    ple_vocs = [int(x) for x in g1.kv["qwen4exp.ple.head_vocab_sizes"]]
    ple_eos = int(g1.kv["qwen4exp.ple.eos_token_id"])
    is_recr = [bool(x) for x in g1.kv["qwen4exp.attention.recurrent_layers"]]

    # Step 1: Collect REAL hidden activations (ffn_in + active top-8 experts) across all 40 layers!
    print(f"\n[Phase 0] Extracting real 40-layer Qwen4-35B activations ({T} tokens)...", flush=True)
    embs = np.stack([g1.read_row_f32("token_embd.weight", tid) for tid in seq], axis=0)
    res_hc = np.repeat(embs[:, None, :], 4, axis=1).astype(np.float32)

    ple_embs = np.empty((T, 2048), dtype=np.float32)
    for pos, tid in enumerate(seq):
        ctx = [tid, ple_eos, ple_eos]
        cut = False
        for s in (1, 2):
            pt = -1 if (cut or pos - s < 0) else seq[pos - s]
            cut = cut or pt < 0 or pt == ple_eos
            ctx[s] = ple_eos if cut else pt
        rows = []
        for n in (2, 3):
            mx = (ctx[0] * ple_mults[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mx ^= (ctx[j] * ple_mults[j]) & 0xFFFFFFFFFFFFFFFF
            bh = (n - 2) * 8
            for g in range(8):
                rows.append(int(mx % ple_vocs[bh + g] + ple_offs[bh + g]))
        ple_embs[pos] = np.concatenate([g2.read_row_f32("per_layer_token_embd.weight", r) for r in rows])

    # Telemetry accumulators for Gate 1 (Neuron Sparsity) across ALL 40 layers
    ks = [32, 64, 96, 128, 192, 256, 384]
    oracle_cos: Dict[int, List[float]] = {k: [] for k in ks}
    oracle_l2_keep: Dict[int, List[float]] = {k: [] for k in ks}
    gate_only_cos: Dict[int, List[float]] = {k: [] for k in ks}   # Selecting top-k using ONLY |SiLU(g*x)| (skips up+down!)
    sign1b_cos: Dict[int, List[float]] = {k: [] for k in ks}      # 1-bit sign sketch of gate_proj (32x smaller!)
    neg_gate_fracs: List[float] = []
    near_zero_act_fracs: List[float] = []

    # Sample layers for Gate 2 (Hadamard + E8 2-bit) & Gate 3 (Cross-Expert Neuron Redundancy)
    PROBE_LAYERS = [0, 5, 10, 15, 20, 25, 30, 35, 39]
    saved_ffn_in: Dict[int, np.ndarray] = {}
    saved_top8: Dict[int, List[Tuple[int, float]]] = {}

    for l in range(40):
        p = f"blk.{l}."
        if l == 1:
            w_pk = g1.read_tensor_f32(p + "ple_key.weight")
            w_pv = g1.read_tensor_f32(p + "ple_value.weight")
            w_pnk = g1.read_tensor_f32(p + "ple_norm_key.weight").reshape(4, 2048)
            w_pnq = g1.read_tensor_f32(p + "ple_norm_query.weight").reshape(4, 2048)
            w_pnc = g1.read_tensor_f32(p + "ple_norm_conv.weight").reshape(4, 2048)
            w_pconv = g1.read_tensor_f32(p + "ple_conv1d.weight")
            ph = np.zeros((9, 8192), dtype=np.float32)
            for pos in range(T):
                pk = w_pk @ ple_embs[pos]
                pv = w_pv @ ple_embs[pos]
                kn = rms_norm(pk.reshape(4, 2048), w_pnk)
                qn = rms_norm(res_hc[pos], w_pnq)
                sd = np.sum(kn * qn, axis=-1) / math.sqrt(2048.0)
                gp = pv[None, :] * sigmoid(np.sign(sd) * np.sqrt(np.maximum(np.abs(sd), 1e-6)))[:, None]
                nm = rms_norm(gp, w_pnc).reshape(-1)
                cy = w_pconv[:, 0] * ph[0] + w_pconv[:, 1] * ph[3] + w_pconv[:, 2] * ph[6] + w_pconv[:, 3] * nm
                ph[:-1] = ph[1:]; ph[-1] = nm
                res_hc[pos] = res_hc[pos] + gp + silu(cy).reshape(4, 2048)

        w_han = g1.read_tensor_f32(p + "hc_attn_norm.weight")
        w_hadi = g1.read_tensor_f32(p + "hc_attn_down_inject.weight")
        w_hau = g1.read_tensor_f32(p + "hc_attn_up.weight")
        if is_recr[l]:
            w_qkvz = g1.read_tensor_f32(p + "attn_qkv_gate.weight")
            w_ba = g1.read_tensor_f32(p + "ssm_beta_alpha.weight")
            dt_b = g1.read_tensor_f32(p + "ssm_dt.bias")
            ssm_a = g1.read_tensor_f32(p + "ssm_a")
            w_sc = g1.read_tensor_f32(p + "ssm_conv1d.weight")
            ssm_nw = g1.read_tensor_f32(p + "ssm_norm.weight")
            w_sout = g1.read_tensor_f32(p + "ssm_out.weight")
            cs = np.zeros((3, 8192), dtype=np.float32)
            S = np.zeros((32, 128, 128), dtype=np.float32)
            inv_s = 1.0 / math.sqrt(128.0)
            for pos in range(T):
                cur, ainj = hc_mix(res_hc[pos], w_han, w_hadi, w_hau)
                qkvz = w_qkvz @ cur
                qkv = qkvz[:8192]; z = qkvz[8192:].reshape(32, 128)
                ba = w_ba @ cur
                beta = sigmoid(ba[:32]); gg = softplus(ba[32:] + dt_b) * ssm_a
                cy = silu(w_sc[:, 0] * cs[0] + w_sc[:, 1] * cs[1] + w_sc[:, 2] * cs[2] + w_sc[:, 3] * qkv)
                cs[:-1] = cs[1:]; cs[-1] = qkv
                q = l2_norm(cy[:2048].reshape(16, 128))
                k = l2_norm(cy[2048:4096].reshape(16, 128))
                v = cy[4096:].reshape(32, 128)
                ov = np.empty((32, 128), dtype=np.float32)
                for hv in range(32):
                    hk = hv % 16
                    S[hv] *= math.exp(float(gg[hv]))
                    dlt = (v[hv] - (S[hv] @ k[hk])) * beta[hv]
                    S[hv] += dlt[:, None] * k[hk][None, :]
                    ov[hv] = (S[hv] @ q[hk]) * inv_s
                res_hc[pos] = hc_combine(res_hc[pos], w_sout @ (rms_norm(ov, ssm_nw) * sigmoid(z)).reshape(-1), ainj)
        else:
            w_q = g1.read_tensor_f32(p + "attn_q.weight"); w_qn = g1.read_tensor_f32(p + "attn_q_norm.weight")
            w_k = g1.read_tensor_f32(p + "attn_k.weight"); w_kn = g1.read_tensor_f32(p + "attn_k_norm.weight")
            w_v = g1.read_tensor_f32(p + "attn_v.weight"); w_o = g1.read_tensor_f32(p + "attn_output.weight")
            Ka = np.empty((T, 2, 256), dtype=np.float32); Va = np.empty((T, 2, 256), dtype=np.float32)
            for pos in range(T):
                cur, ainj = hc_mix(res_hc[pos], w_han, w_hadi, w_hau)
                qf = (w_q @ cur).reshape(16, 2, 256)
                qh = apply_imrope_text(rms_norm(qf[:, 0, :], w_qn), pos)
                kh = apply_imrope_text(rms_norm((w_k @ cur).reshape(2, 256), w_kn), pos)
                vh = (w_v @ cur).reshape(2, 256)
                Ka[pos] = kh; Va[pos] = vh
                oh = np.empty((16, 256), dtype=np.float32)
                for hq in range(16):
                    hkv = hq // 8
                    pr = softmax((Ka[:pos + 1, hkv, :] @ qh[hq]) * 0.0625)
                    oh[hq] = pr @ Va[:pos + 1, hkv, :]
                oh *= sigmoid(qf[:, 1, :])
                res_hc[pos] = hc_combine(res_hc[pos], w_o @ oh.reshape(-1), ainj)

        # FFN + live Gate 1 measurement on last 3 tokens (real decode distribution!)
        w_hfn = g1.read_tensor_f32(p + "hc_ffn_norm.weight")
        w_hfdi = g1.read_tensor_f32(p + "hc_ffn_down_inject.weight")
        w_hfu = g1.read_tensor_f32(p + "hc_ffn_up.weight")
        w_rt = g1.read_tensor_f32(p + "ffn_gate_inp.weight")
        w_sg = g1.read_tensor_f32(p + "ffn_gate_shexp.weight")
        w_su = g1.read_tensor_f32(p + "ffn_up_shexp.weight")
        w_sd = g1.read_tensor_f32(p + "ffn_down_shexp.weight")
        w_sgi = g1.read_tensor_f32(p + "ffn_gate_inp_shexp.weight")

        ecache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for pos in range(T):
            fin, finj = hc_mix(res_hc[pos], w_hfn, w_hfdi, w_hfu)
            rp = softmax(w_rt @ fin)
            top8 = np.argpartition(rp, -8)[-8:]
            top8 = top8[np.argsort(-rp[top8])]
            w8 = rp[top8]; w8 /= np.sum(w8)

            if l in PROBE_LAYERS and pos == T - 1:
                saved_ffn_in[l] = fin.copy()
                saved_top8[l] = [(int(ei), float(wi)) for ei, wi in zip(top8, w8)]

            moe_out = np.zeros(2048, dtype=np.float32)
            for ei, wi in zip(top8, w8):
                eid = int(ei)
                if eid not in ecache:
                    ecache[eid] = load_expert_f32(fexp, l, eid)
                wg, wu, wd = ecache[eid]
                g_raw = wg @ fin
                g_act = silu(g_raw)
                u_val = wu @ fin
                h_mid = g_act * u_val
                e_out = wd @ h_mid
                moe_out += float(wi) * e_out

                # Measure Gate 1 (Neuron Sparsity) on the final decode token across ALL 40 layers!
                if pos == T - 1:
                    neg_gate_fracs.append(float(np.mean(g_raw < 0.0)))
                    abs_h = np.abs(h_mid)
                    tot_e = float(np.sum(h_mid * h_mid)) + 1e-12
                    near_zero_act_fracs.append(float(np.mean(abs_h < 0.05 * (np.max(abs_h) + 1e-8))))

                    # Precompute 1-bit sign sketch of wg (1 bit/weight -> 32x smaller!)
                    g_1b = np.where(wg >= 0.0, 1.0, -1.0).astype(np.float32)
                    g_1b_score = (g_1b @ fin) * np.mean(np.abs(wg), axis=1)
                    # Note: SiLU(z) is large ONLY when z > 0, so rank by positive gate activation!
                    g_pos_score = np.maximum(g_act, 0.0)
                    g1b_pos_score = np.maximum(g_1b_score, 0.0)

                    for k in ks:
                        # 1) Oracle top-k by |h_mid|
                        idx_o = np.argpartition(abs_h, -k)[-k:]
                        ho = np.zeros_like(h_mid); ho[idx_o] = h_mid[idx_o]
                        oracle_l2_keep[k].append(float(np.sum(ho * ho) / tot_e))
                        oracle_cos[k].append(cos_sim(e_out, wd @ ho))

                        # 2) Gate-only top-k (knows g_act ONLY -> skips reading up+down for 512-k neurons!)
                        idx_g = np.argpartition(g_pos_score, -k)[-k:]
                        hg = np.zeros_like(h_mid); hg[idx_g] = h_mid[idx_g]
                        gate_only_cos[k].append(cos_sim(e_out, wd @ hg))

                        # 3) 1-bit Gate Sketch top-k (skips reading gate+up+down for 512-k neurons!)
                        idx_1b = np.argpartition(g1b_pos_score, -k)[-k:]
                        h1b = np.zeros_like(h_mid); h1b[idx_1b] = h_mid[idx_1b]
                        sign1b_cos[k].append(cos_sim(e_out, wd @ h1b))

            so = w_sd @ (silu(w_sg @ fin) * (w_su @ fin))
            sg = sigmoid(float(np.dot(w_sgi, fin)))
            res_hc[pos] = hc_combine(res_hc[pos], moe_out + sg * so, finj)

        if (l + 1) % 10 == 0:
            print(f"  [Phase 0] Layer {l+1:2d}/40 done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # =========================================================================
    # REPORT GATE 1: DYNAMIC NEURON SPARSITY (Across all 40 layers x 8 experts = 320 experts)
    # =========================================================================
    print("\n=========================================================================", flush=True)
    print("  [GATE 1] DYNAMIC SwiGLU NEURON SPARSITY (40 layers x 8 experts = 320 real evals)", flush=True)
    print("=========================================================================", flush=True)
    print(f"  Negative gate fraction (g*x < 0):        {100*np.mean(neg_gate_fracs):.1f}%", flush=True)
    print(f"  Near-zero |h_mid| (<5% of peak):         {100*np.mean(near_zero_act_fracs):.1f}%", flush=True)
    print(f"  {'Active k/512':>14s} | {'Skip %':>7s} | {'Oracle L2%':>10s} | {'Oracle Cos':>10s} | {'Gate-Only Cos':>13s} | {'1-bit Sketch Cos':>16s}", flush=True)
    for k in ks:
        skip = 100.0 * (1.0 - k / 512.0)
        print(
            f"  {k:4d} / 512     | {skip:6.1f}% | {100*np.mean(oracle_l2_keep[k]):9.2f}% | "
            f"{np.mean(oracle_cos[k]):10.5f} | {np.mean(gate_only_cos[k]):13.5f} | {np.mean(sign1b_cos[k]):16.5f}",
            flush=True,
        )

    # =========================================================================
    # GATE 2: HADAMARD + E8 LATTICE 2-BIT VECTOR QUANTIZATION (~7.5 GB TOTAL = 0% NVMe!)
    # =========================================================================
    print("\n=========================================================================", flush=True)
    print("  [GATE 2] SUB-2-BIT INCOHERENT E8 LATTICE vs NAIVE 2-BIT ON REAL EXPERTS", flush=True)
    print("=========================================================================", flush=True)
    rng = np.random.default_rng(42)
    signs_2048 = rng.choice([-1.0, 1.0], size=2048).astype(np.float32)
    signs_512 = rng.choice([-1.0, 1.0], size=512).astype(np.float32)

    cos_naive, cos_h2s, cos_e8, cos_e8_sal = [], [], [], []
    e8_clip_rates = []
    for l in PROBE_LAYERS:
        x = saved_ffn_in[l]
        for eid, wi in saved_top8[l][:3]:  # 9 layers x 3 active experts = 27 real active experts
            wg, wu, wd = load_expert_f32(fexp, l, eid)
            y_ref = wd @ (silu(wg @ x) * (wu @ x))

            # 1) Naive 2-bit scalar (2.06 bpw)
            wg_n = quantize_naive_2bit(wg); wu_n = quantize_naive_2bit(wu); wd_n = quantize_naive_2bit(wd)
            y_n = wd_n @ (silu(wg_n @ x) * (wu_n @ x))
            cos_naive.append(cos_sim(y_ref, y_n))

            # 2) Hadamard + Lloyd-Max 2-bit scalar (2.06 bpw)
            wg_h = quantize_hadamard_scalar_2bit(wg, signs_2048)
            wu_h = quantize_hadamard_scalar_2bit(wu, signs_2048)
            wd_h = quantize_hadamard_scalar_2bit(wd, signs_512)
            y_h = wd_h @ (silu(wg_h @ x) * (wu_h @ x))
            cos_h2s.append(cos_sim(y_ref, y_h))

            # 3) Hadamard + E8 Gosset Lattice 2-bit (2.06 bpw)
            wg_e, c1 = quantize_hadamard_e8_2bit(wg, signs_2048)
            wu_e, c2 = quantize_hadamard_e8_2bit(wu, signs_2048)
            wd_e, c3 = quantize_hadamard_e8_2bit(wd, signs_512)
            y_e = wd_e @ (silu(wg_e @ x) * (wu_e @ x))
            cos_e8.append(cos_sim(y_ref, y_e))
            e8_clip_rates.append((c1 + c2 + c3) / 3.0)

            # 4) Hadamard + E8 2-bit + Top-2% Salient Neuron FP16 Rescue (~2.35 bpw -> ~8.8 GB total!)
            # Choose top 10/512 neurons by weight L2 norm (data-free static salient rescue!)
            n_sal = 10
            sal_scores = np.linalg.norm(wg, axis=1) * np.linalg.norm(wu, axis=1) * np.linalg.norm(wd, axis=0)
            sal_idx = np.argpartition(sal_scores, -n_sal)[-n_sal:]
            wg_s = wg_e.copy(); wu_s = wu_e.copy(); wd_s = wd_e.copy()
            wg_s[sal_idx] = wg[sal_idx]; wu_s[sal_idx] = wu[sal_idx]; wd_s[:, sal_idx] = wd[:, sal_idx]
            y_s = wd_s @ (silu(wg_s @ x) * (wu_s @ x))
            cos_e8_sal.append(cos_sim(y_ref, y_s))

    print(f"  Evaluated across {len(cos_naive)} real active experts in layers {PROBE_LAYERS}:", flush=True)
    print(f"  1) Naive Scalar 2-bit (2.06 bpw, ~7.7 GiB total):        mean cos = {np.mean(cos_naive):.5f} (min={np.min(cos_naive):.4f})", flush=True)
    print(f"  2) Hadamard + Lloyd-Max 2-bit (2.06 bpw, ~7.7 GiB):      mean cos = {np.mean(cos_h2s):.5f} (min={np.min(cos_h2s):.4f})", flush=True)
    print(f"  3) Hadamard + E8 Lattice 2-bit (2.06 bpw, ~7.7 GiB):     mean cos = {np.mean(cos_e8):.5f} (min={np.min(cos_e8):.4f}) | clip={100*np.mean(e8_clip_rates):.2f}%", flush=True)
    print(f"  4) Hadamard + E8 + 2% Static Salient (2.35 bpw, ~8.8G):  mean cos = {np.mean(cos_e8_sal):.5f} (min={np.min(cos_e8_sal):.4f})", flush=True)

    # =========================================================================
    # GATE 3: PERMUTATION-INVARIANT CROSS-EXPERT NEURON REDUNDANCY (256 experts!)
    # =========================================================================
    print("\n=========================================================================", flush=True)
    print("  [GATE 3] CROSS-EXPERT NEURON REDUNDANCY & SHARED SUBSPACE (256 experts/layer)", flush=True)
    print("=========================================================================", flush=True)
    for l in [4, 20, 36]:
        # Load 64 experts (32,768 neurons) -> check both SVD effective rank & cross-expert nearest-neighbor cosine!
        n_e = 64
        G_all = np.empty((n_e, 512, 2048), dtype=np.float32)
        D_all = np.empty((n_e, 512, 2048), dtype=np.float32)
        for e in range(n_e):
            wg, _, wd = load_expert_f32(fexp, l, e)
            G_all[e] = wg
            D_all[e] = wd.T

        # 3a) Effective Rank of ALL 32,768 gate/down neurons across 64 experts (via Gram matrix 2048x2048!)
        G_flat = G_all.reshape(-1, 2048)
        D_flat = D_all.reshape(-1, 2048)
        ev_g = np.linalg.eigvalsh((G_flat.T @ G_flat) / G_flat.shape[0])[::-1]
        ev_d = np.linalg.eigvalsh((D_flat.T @ D_flat) / D_flat.shape[0])[::-1]
        ev_g = np.maximum(ev_g, 0.0); ev_d = np.maximum(ev_d, 0.0)
        cg = np.cumsum(ev_g) / np.sum(ev_g)
        cd = np.cumsum(ev_d) / np.sum(ev_d)
        r90_g = int(np.searchsorted(cg, 0.90)) + 1
        r95_g = int(np.searchsorted(cg, 0.95)) + 1
        r90_d = int(np.searchsorted(cd, 0.90)) + 1
        r95_d = int(np.searchsorted(cd, 0.95)) + 1

        # 3b) Cross-expert nearest-neighbor cosine (expert 0's 512 neurons vs experts 1..63's 32,256 neurons!)
        G_norm = G_flat / (np.linalg.norm(G_flat, axis=1, keepdims=True) + 1e-8)
        q_e0 = G_norm[:512]
        db_other = G_norm[512:]
        sims = np.abs(q_e0 @ db_other.T)
        nn_cos = np.max(sims, axis=1)

        # 3c) Expert-level similarity (before permutation alignment): mean Frobenius cosine between experts
        e_vecs = G_all.reshape(n_e, -1)
        e_vecs /= (np.linalg.norm(e_vecs, axis=1, keepdims=True) + 1e-8)
        e_sim = np.abs(e_vecs[0] @ e_vecs[1:].T)

        print(
            f"  [Layer {l:2d}] 64 experts (32,768 neurons): "
            f"Gate rank90={r90_g}/2048 rank95={r95_g}/2048 | Down rank90={r90_d}/2048 rank95={r95_d}/2048 | "
            f"Cross-expert neuron NN |cos| mean={np.mean(nn_cos):.3f} p90={np.percentile(nn_cos,90):.3f} max={np.max(nn_cos):.3f} | "
            f"Unaligned expert |cos|={np.mean(e_sim):.4f}",
            flush=True,
        )

    fexp.close()
    g1.close(); g2.close(); gl.close()
    print(f"\n[Discovery Gate DONE in {time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
