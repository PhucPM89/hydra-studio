from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from exp16_hydra_v8_discovery_gate import EXP_BIN, cos_sim, fwht_rows, load_expert_f32

ROOT = Path(__file__).resolve().parent
CB_HEADER = ROOT / "kernels" / "hydra_v8_cb512.h"
OUT_JSON = ROOT / "benchmarks" / "exp24_vq2_math_gate.json"


def load_cb512_and_signs() -> Tuple[np.ndarray, np.ndarray]:
    txt = CB_HEADER.read_text(encoding="utf-8")
    # Parse CB512[512][8]
    m_cb = re.search(r"HYDRA_V8_CB512\[512\]\[8\]\s*=\s*\{(.*?)\};", txt, re.S)
    assert m_cb, "HYDRA_V8_CB512 not found"
    nums = [int(x) for x in re.findall(r"-?\d+", m_cb.group(1))]
    assert len(nums) == 512 * 8
    cb = (np.array(nums, dtype=np.float32).reshape(512, 8)) / 32.0

    m_sg = re.search(r"HYDRA_V8_HSIGNS_2048\[2048\]\s*=\s*\{(.*?)\};", txt, re.S)
    assert m_sg, "HYDRA_V8_HSIGNS_2048 not found"
    snums = [int(x) for x in re.findall(r"-?\d+", m_sg.group(1))]
    assert len(snums) == 2048
    signs = np.array(snums, dtype=np.float32)
    return cb, signs


def quant_vq512_exact(Wr: np.ndarray, cb: np.ndarray, block: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact match to qwen4_pack_v8.cpp Sign8+VQ512 (2.1875 bpw for block=256)."""
    orig = Wr.shape
    blk = Wr.reshape(-1, block)
    std = np.maximum(np.sqrt(np.mean(blk * blk, axis=1, keepdims=True)), 1e-8)
    bn = blk / std  # (N_blk, block)
    V = bn.reshape(-1, 8)
    sg = np.where(V < 0.0, -1.0, 1.0).astype(np.float32)
    av = np.abs(V)

    # Nearest centroid: argmin 0.5*||c||^2 - dot(av, c)
    cb_half_n2 = 0.5 * np.sum(cb * cb, axis=1)  # (512,)
    # Chunk to keep peak RAM small
    n_v = av.shape[0]
    idx = np.empty(n_v, dtype=np.int32)
    chunk = 8192
    for s in range(0, n_v, chunk):
        e = min(n_v, s + chunk)
        dist = cb_half_n2[None, :] - av[s:e] @ cb.T
        idx[s:e] = np.argmin(dist, axis=1)

    q_unit = (cb[idx] * sg).reshape(-1, block)
    # Optimal least-squares scale per block (exact match to qwen4_pack_v8.cpp)
    num = np.sum(blk * q_unit, axis=1, keepdims=True)
    den = np.maximum(np.sum(q_unit * q_unit, axis=1, keepdims=True), 1e-8)
    s_opt = (num / den).astype(np.float16).astype(np.float32)
    rec = (q_unit * s_opt).reshape(orig)
    return rec, idx.reshape(orig[0], -1), s_opt


def quant_vq512_radial4(Wr: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """
    Sign8 + VQ512 (angle/unit-norm direction) + 4-bit per-8D-vector radial scale!
    Cost: 8 sign + 9 idx + 4 radial = 21 bits / 8 weights = 2.625 bpw (+0.06 block scale = 2.6875 bpw).
    Zero sparse indices -> 100% regular coalesced GPU/AVX2 memory!
    """
    orig = Wr.shape
    blk = Wr.reshape(-1, 256)
    std = np.maximum(np.sqrt(np.mean(blk * blk, axis=1, keepdims=True)), 1e-8)
    bn = blk / std
    V = bn.reshape(-1, 8)
    sg = np.where(V < 0.0, -1.0, 1.0).astype(np.float32)
    av = np.abs(V)

    # Normalize both av and cb to unit sphere so CB512 specializes purely in 8D direction!
    cb_n = np.maximum(np.linalg.norm(cb, axis=1, keepdims=True), 1e-8)
    cb_u = cb / cb_n
    av_n = np.maximum(np.linalg.norm(av, axis=1, keepdims=True), 1e-8)
    av_u = av / av_n

    n_v = av.shape[0]
    idx = np.empty(n_v, dtype=np.int32)
    chunk = 8192
    for s in range(0, n_v, chunk):
        e = min(n_v, s + chunk)
        idx[s:e] = np.argmax(av_u[s:e] @ cb_u.T, axis=1)

    dir_u = cb_u[idx] * sg
    # Optimal radial gain for each 8D vector in std units: dot(V, dir_u) ~ chi(8), mean ~2.74, range [0.5, 5.5]
    rad = np.sum(V * dir_u, axis=1, keepdims=True)
    # 4-bit uniform quantization in [0.6, 5.1] (step 0.30)
    r_min, r_max = 0.6, 5.1
    q_rad = np.round(np.clip((rad - r_min) / ((r_max - r_min) / 15.0), 0.0, 15.0)) * ((r_max - r_min) / 15.0) + r_min
    rec_bn = (dir_u * q_rad).reshape(-1, 256)
    # Re-optimize FP16 block scale
    num = np.sum(blk * rec_bn, axis=1, keepdims=True)
    den = np.maximum(np.sum(rec_bn * rec_bn, axis=1, keepdims=True), 1e-8)
    s_opt = (num / den).astype(np.float16).astype(np.float32)
    return (rec_bn * s_opt).reshape(orig)


def add_sparse_outliers(W: np.ndarray, W_base: np.ndarray, frac: float) -> np.ndarray:
    """Add exact FP16 residuals for top `frac` largest |W - W_base| entries (cost: frac * 32 bpw)."""
    res = W - W_base
    k = max(1, int(round(res.size * frac)))
    flat_abs = np.abs(res).ravel()
    thresh = np.partition(flat_abs, res.size - k)[res.size - k]
    mask = np.abs(res) >= thresh
    out = W_base.copy()
    out[mask] += res[mask].astype(np.float16).astype(np.float32)
    return out


def add_1bit_residual(Wr: np.ndarray, Wr_base: np.ndarray, block: int = 256) -> np.ndarray:
    """
    2-Stage Residual VQ: Sign8+VQ512 + 1-bit sign residual per weight (cost: +1.0625 bpw -> 3.25 bpw).
    Zero sparsity, pure bit-parallel AVX2/OpenCL XOR + scale!
    """
    res = (Wr - Wr_base).reshape(-1, block)
    sg = np.where(res < 0.0, -1.0, 1.0).astype(np.float32)
    alpha = np.mean(np.abs(res), axis=1, keepdims=True).astype(np.float16).astype(np.float32)
    return Wr_base + (sg * alpha).reshape(Wr.shape)


def add_2bit_residual(Wr: np.ndarray, Wr_base: np.ndarray, block: int = 256) -> np.ndarray:
    """
    2-Stage Residual VQ: Sign8+VQ512 + 2-bit Lloyd-Max Gaussian residual (cost: +2.0625 bpw -> 4.25 bpw).
    """
    res = (Wr - Wr_base).reshape(-1, block)
    std = np.maximum(np.sqrt(np.mean(res * res, axis=1, keepdims=True)), 1e-8)
    rn = res / std
    q = np.where(rn < -0.9816, -1.5104,
        np.where(rn < 0.0,     -0.4528,
        np.where(rn < 0.9816,   0.4528, 1.5104))).astype(np.float32)
    num = np.sum(res * q, axis=1, keepdims=True)
    den = np.maximum(np.sum(q * q, axis=1, keepdims=True), 1e-8)
    sc = (num / den).astype(np.float16).astype(np.float32)
    return Wr_base + (q * sc).reshape(Wr.shape)


def eval_matrix(W: np.ndarray, cb: np.ndarray, signs: np.ndarray, rng: np.random.Generator) -> Dict[str, Dict[str, float]]:
    # Note: W_down is (2048, 512) -> transpose to (512, 2048) to match Output-Rotated FWHT(2048) in qwen4_pack_v8!
    transposed = (W.shape == (2048, 512))
    Wm = W.T if transposed else W
    assert Wm.shape == (512, 2048)

    # Probe activation vectors (realistic heavy-tailed + Gaussian mix)
    X = rng.standard_normal((16, 2048), dtype=np.float32)
    Y_ref = Wm @ X.T

    # Rotate rows
    Wr = fwht_rows(Wm * signs[None, :])

    def unrot(R: np.ndarray) -> np.ndarray:
        return fwht_rows(R) * signs[None, :]

    def score(W_hat: np.ndarray) -> Dict[str, float]:
        Y_hat = W_hat @ X.T
        w_c = cos_sim(Wm, W_hat)
        y_c = float(np.mean([cos_sim(Y_ref[:, i], Y_hat[:, i]) for i in range(X.shape[0])]))
        rel_err = float(np.linalg.norm(Wm - W_hat) / np.maximum(np.linalg.norm(Wm), 1e-12))
        snr_db = float(-20.0 * math.log10(max(rel_err, 1e-9)))
        return {"w_cos": w_c, "y_cos": y_c, "snr_db": snr_db}

    # 1. Baseline HYDRA v8 (Sign8+VQ512, 2.1875 bpw, block=256)
    Wr_vq, _, _ = quant_vq512_exact(Wr, cb, block=256)
    W_vq = unrot(Wr_vq)

    # 2. VQ512 block=64 (2.375 bpw)
    Wr_vq64, _, _ = quant_vq512_exact(Wr, cb, block=64)
    W_vq64 = unrot(Wr_vq64)

    # 3. VQ512 + Radial4 per 8D (2.6875 bpw, 0% sparse!)
    Wr_rad4 = quant_vq512_radial4(Wr, cb)
    W_rad4 = unrot(Wr_rad4)

    # 4. VQ512 + Sparse FP16 Outliers in rotated space (0.5%, 1.0%, 2.0%)
    W_sp05 = unrot(add_sparse_outliers(Wr, Wr_vq, 0.005))
    W_sp10 = unrot(add_sparse_outliers(Wr, Wr_vq, 0.010))
    W_sp20 = unrot(add_sparse_outliers(Wr, Wr_vq, 0.020))

    # 5. VQ512 + Sparse FP16 Outliers in ORIGINAL (unrotated) space (1.0%)
    W_orig_sp10 = add_sparse_outliers(Wm, W_vq, 0.010)

    # 6. 2-Stage Residual: VQ512 + 1-bit sign residual (3.25 bpw, dense!)
    W_res1 = unrot(add_1bit_residual(Wr, Wr_vq, block=256))

    # 7. 2-Stage Residual: VQ512 + 2-bit residual (4.25 bpw, dense!)
    W_res2 = unrot(add_2bit_residual(Wr, Wr_vq, block=256))

    return {
        "vq512_base_2.19bpw":       score(W_vq),
        "vq512_blk64_2.38bpw":      score(W_vq64),
        "vq512_radial4_2.69bpw":    score(W_rad4),
        "vq512_rot_sp0.5_2.35bpw":  score(W_sp05),
        "vq512_rot_sp1.0_2.51bpw":  score(W_sp10),
        "vq512_orig_sp1.0_2.51bpw": score(W_orig_sp10),
        "vq512_rot_sp2.0_2.83bpw":  score(W_sp20),
        "vq512_res1bit_3.25bpw":    score(W_res1),
        "vq512_res2bit_4.25bpw":    score(W_res2),
    }


def main() -> None:
    t0 = time.perf_counter()
    cb, signs = load_cb512_and_signs()
    rng = np.random.default_rng(42)

    # Sample 15 real expert matrices across layers 0, 10, 20, 30, 39 (gate, up, down)
    probes = [(0, 0), (10, 17), (20, 42), (30, 101), (39, 200)]
    agg: Dict[str, List[Dict[str, float]]] = {}

    print("===========================================================================", flush=True)
    print("  GATE B1: HYDRA-VQ2 MATHEMATICAL CEILING PROBE ON REAL QWEN4-35B EXPERTS", flush=True)
    print(f"  Probing {len(probes)} experts x 3 matrices = {len(probes)*3} real matrices", flush=True)
    print("===========================================================================", flush=True)

    with open(EXP_BIN, "rb") as fexp:
        for l, e in probes:
            wg, wu, wd = load_expert_f32(fexp, l, e)
            for tag, W in (("gate", wg), ("up", wu), ("down", wd)):
                res = eval_matrix(W, cb, signs, rng)
                for k, v in res.items():
                    agg.setdefault(k, []).append(v)

    summary = {}
    print(f"\n  {'Scheme':<28s} | {'bpw':>5s} | {'35B GiB':>7s} | {'w_cos':>8s} | {'y_cos':>8s} | {'SNR dB':>7s}", flush=True)
    print("  " + "-" * 78, flush=True)
    bpw_map = {
        "vq512_base_2.19bpw": 2.1875,
        "vq512_blk64_2.38bpw": 2.375,
        "vq512_radial4_2.69bpw": 2.6875,
        "vq512_rot_sp0.5_2.35bpw": 2.3475,
        "vq512_rot_sp1.0_2.51bpw": 2.5075,
        "vq512_orig_sp1.0_2.51bpw": 2.5075,
        "vq512_rot_sp2.0_2.83bpw": 2.8275,
        "vq512_res1bit_3.25bpw": 3.25,
        "vq512_res2bit_4.25bpw": 4.25,
    }
    # 10,240 experts * 3 * 512 * 2048 = 32,212,254,720 expert weights
    TOTAL_EXP_W = 10240 * 3 * 512 * 2048
    for k, rows in agg.items():
        wc = float(np.mean([r["w_cos"] for r in rows]))
        yc = float(np.mean([r["y_cos"] for r in rows]))
        sn = float(np.mean([r["snr_db"] for r in rows]))
        bpw = bpw_map[k]
        gib = TOTAL_EXP_W * bpw / 8.0 / (1024 ** 3)
        summary[k] = {"bpw": bpw, "experts_gib": round(gib, 2), "w_cos": round(wc, 5), "y_cos": round(yc, 5), "snr_db": round(sn, 2)}
        print(f"  {k:<28s} | {bpw:5.2f} | {gib:6.2f}G | {wc:8.5f} | {yc:8.5f} | {sn:6.2f}", flush=True)

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Done in {time.perf_counter()-t0:.1f}s -> saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
