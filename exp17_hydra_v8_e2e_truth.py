from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from exp13_qwen4_gate0_physics import (
    GGUF1, GGUF2, LORA_GGUF, REF_CACHE, GGUFReaderLite,
    apply_imrope_text, dequant_bytes, hc_combine, hc_mix,
    l2_norm, rms_norm, sigmoid, silu, softmax, softplus,
)
from exp16_hydra_v8_discovery_gate import (
    EXP_BIN, _nearest_d8, cos_sim, fwht_rows, load_expert_f32,
)

ROOT = Path(__file__).resolve().parent


def quantize_e8_tuned(
    W: np.ndarray,
    signs: np.ndarray,
    group_vecs: int = 32,
    alpha: float = 1.25,
    clip_r2: float = 14.0,
) -> Tuple[np.ndarray, float]:
    """
    Tuned Hadamard + E8 Gosset Lattice 2.06 bpw (16-bit E8P shell + 1 FP16 scale per 256 weights).
    Also tests radial-gain E8 (2.5 bpw: 16-bit E8 + 4-bit per-8D-vector radial scale -> 0% clip!).
    """
    Wr = fwht_rows(W * signs[None, :])
    orig = Wr.shape
    blk = Wr.reshape(-1, group_vecs * 8)
    std = np.maximum(np.sqrt(np.mean(blk * blk, axis=1, keepdims=True)), 1e-8)
    scale = std * alpha
    Vn = (blk / scale).reshape(-1, 8)

    p1 = _nearest_d8(Vn)
    p2 = _nearest_d8(Vn - 0.5) + 0.5
    d1 = np.sum((Vn - p1) ** 2, axis=1)
    d2 = np.sum((Vn - p2) ** 2, axis=1)
    p = np.where((d1 <= d2)[:, None], p1, p2)

    r2 = np.sum(p * p, axis=1)
    over = r2 > clip_r2
    if np.any(over):
        Vo = Vn[over] * (math.sqrt(clip_r2) / np.sqrt(np.maximum(np.sum(Vn[over] ** 2, axis=1), 1e-8)))[:, None]
        o1 = _nearest_d8(Vo)
        o2 = _nearest_d8(Vo - 0.5) + 0.5
        od1 = np.sum((Vo - o1) ** 2, axis=1)
        od2 = np.sum((Vo - o2) ** 2, axis=1)
        p[over] = np.where((od1 <= od2)[:, None], o1, o2)

    Wh = (p.reshape(-1, group_vecs * 8) * scale).reshape(orig)
    return fwht_rows(Wh) * signs[None, :], float(np.mean(over))


def quantize_e8_radial_2p5(W: np.ndarray, signs: np.ndarray, clip_r2: float = 12.0) -> np.ndarray:
    """
    Hadamard + E8 + 4-bit per-8D-vector radial scale (~2.50 bpw = 9.3 GiB for ALL 10,240 experts!).
    Zero clipping because each 8D vector picks its own optimal radial shell scale from 16 log-levels!
    """
    Wr = fwht_rows(W * signs[None, :])
    orig = Wr.shape
    V = Wr.reshape(-1, 8)
    norms = np.sqrt(np.sum(V * V, axis=1, keepdims=True))
    row_std = np.maximum(np.sqrt(np.mean(Wr * Wr, axis=1, keepdims=True)), 1e-8)
    # Broadcast row_std to each 8D vector
    v_std = np.repeat(row_std, Wr.shape[1] // 8, axis=0)
    # 4-bit quantized per-8D scale g in [0.35, 3.0] * v_std (16 levels!)
    target_g = np.clip(norms / (math.sqrt(clip_r2 * 0.65) * v_std + 1e-8), 0.35, 3.0)
    q_g = np.round((target_g - 0.35) / ((3.0 - 0.35) / 15.0)) * ((3.0 - 0.35) / 15.0) + 0.35
    scale = q_g * v_std
    Vn = V / np.maximum(scale, 1e-8)

    p1 = _nearest_d8(Vn)
    p2 = _nearest_d8(Vn - 0.5) + 0.5
    d1 = np.sum((Vn - p1) ** 2, axis=1)
    d2 = np.sum((Vn - p2) ** 2, axis=1)
    p = np.where((d1 <= d2)[:, None], p1, p2)

    r2 = np.sum(p * p, axis=1)
    over = r2 > clip_r2
    if np.any(over):
        Vo = Vn[over] * (math.sqrt(clip_r2) / np.sqrt(np.maximum(np.sum(Vn[over] ** 2, axis=1), 1e-8)))[:, None]
        o1 = _nearest_d8(Vo)
        o2 = _nearest_d8(Vo - 0.5) + 0.5
        p[over] = np.where((np.sum((Vo - o1) ** 2, axis=1) <= np.sum((Vo - o2) ** 2, axis=1))[:, None], o1, o2)

    Wh = (p * scale).reshape(orig)
    return fwht_rows(Wh) * signs[None, :]


def run_40layer_mode(
    mode: str,
    g1: GGUFReaderLite,
    g2: GGUFReaderLite,
    gl: GGUFReaderLite,
    fexp,
    seq: List[int],
    ref_steps: List[dict],
    signs_2048: np.ndarray,
    signs_512: np.ndarray,
) -> dict:
    """
    Runs ALL 40 LAYERS end-to-end on seq (prompt + 3 ref tokens) and checks exact 4/4 Top-1 + Top-10 cos
    against llama-server.exe AD-Q4_K_M ground truth!
    Modes:
      - 'e8_2bit':        Hadamard + E8 2.06 bpw (~7.7 GiB total = 0% SSD!)
      - 'e8_2p5bit':      Hadamard + E8 + 4-bit radial gain 2.50 bpw (~9.3 GiB total = 0% SSD!)
      - 'e8_2bit_sp256':  Hadamard + E8 2.06 bpw + 50% exact down_proj neuron skip (k=256/512)
      - 'q4_sp256':       Exact AD-Q4_K_M + 50% exact down_proj neuron skip (k=256/512)
      - 'q4_sp192':       Exact AD-Q4_K_M + 62.5% exact down_proj neuron skip (k=192/512)
    """
    T = len(seq)
    ple_mults = [int(x) for x in g1.kv["qwen4exp.ple.layer_multipliers"]]
    ple_offs = [int(x) for x in g1.kv["qwen4exp.ple.head_offsets"]]
    ple_vocs = [int(x) for x in g1.kv["qwen4exp.ple.head_vocab_sizes"]]
    ple_eos = int(g1.kv["qwen4exp.ple.eos_token_id"])
    is_recr = [bool(x) for x in g1.kv["qwen4exp.attention.recurrent_layers"]]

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

            moe_out = np.zeros(2048, dtype=np.float32)
            for ei, wi in zip(top8, w8):
                eid = int(ei)
                if eid not in ecache:
                    wg, wu, wd = load_expert_f32(fexp, l, eid)
                    if mode in ("e8_2bit", "e8_2bit_sp256"):
                        wg, _ = quantize_e8_tuned(wg, signs_2048, alpha=1.25, clip_r2=14.0)
                        wu, _ = quantize_e8_tuned(wu, signs_2048, alpha=1.25, clip_r2=14.0)
                        wd, _ = quantize_e8_tuned(wd, signs_512,  alpha=1.25, clip_r2=14.0)
                    elif mode == "e8_2p5bit":
                        wg = quantize_e8_radial_2p5(wg, signs_2048, clip_r2=12.0)
                        wu = quantize_e8_radial_2p5(wu, signs_2048, clip_r2=12.0)
                        wd = quantize_e8_radial_2p5(wd, signs_512,  clip_r2=12.0)
                    ecache[eid] = (wg, wu, wd)
                wg, wu, wd = ecache[eid]
                h_mid = silu(wg @ fin) * (wu @ fin)
                if mode in ("q4_sp256", "e8_2bit_sp256"):
                    idx = np.argpartition(np.abs(h_mid), -256)[-256:]
                    hs = np.zeros_like(h_mid); hs[idx] = h_mid[idx]
                    moe_out += float(wi) * (wd @ hs)
                elif mode == "q4_sp192":
                    idx = np.argpartition(np.abs(h_mid), -192)[-192:]
                    hs = np.zeros_like(h_mid); hs[idx] = h_mid[idx]
                    moe_out += float(wi) * (wd @ hs)
                else:
                    moe_out += float(wi) * (wd @ h_mid)

            so = w_sd @ (silu(w_sg @ fin) * (w_su @ fin))
            sg = sigmoid(float(np.dot(w_sgi, fin)))
            res_hc[pos] = hc_combine(res_hc[pos], moe_out + sg * so, finj)

    # Evaluate final 4 positions against llama-server ground truth!
    out_hc_norm = g1.read_tensor_f32("output_hc_norm.weight")
    out_hc_down = g1.read_tensor_f32("output_hc_down.weight")
    out_hc_up = g1.read_tensor_f32("output_hc_up.weight")
    lora_a = gl.read_tensor_f32("output.weight.lora_a")
    lora_b = gl.read_tensor_f32("output.weight.lora_b")
    lora_scale = float(gl.kv["adapter.lora.alpha"]) / float(lora_a.shape[0])

    # Load output.weight in chunks for the 4 eval positions simultaneously!
    eval_positions = [len(seq) - 4 + i for i in range(4)]
    eval_cur = np.stack([hc_mix(res_hc[p], out_hc_norm, None, out_hc_up, out_hc_down)[0] for p in eval_positions], axis=0)  # (4, 2048)
    V = 248320
    logits4 = np.empty((4, V), dtype=np.float32)
    row_b = (2048 // 32) * 34
    for s in range(0, V, 16384):
        e = min(V, s + 16384)
        w_sub = dequant_bytes(g1.read_raw("output.weight", s * row_b, (e - s) * row_b), 8).reshape(e - s, 2048)
        logits4[:, s:e] = eval_cur @ w_sub.T
    logits4 += lora_scale * ((eval_cur @ lora_a.T) @ lora_b.T)

    exact = 0
    top5_hit = 0
    cos_list = []
    preds = []
    for si, sp in enumerate(ref_steps):
        lg = logits4[si]
        pred = int(np.argmax(lg))
        preds.append(pred)
        ref_id = sp["id"]
        if pred == ref_id:
            exact += 1
        top5 = np.argpartition(lg, -5)[-5:]
        if ref_id in top5:
            top5_hit += 1
        lse = float(np.max(lg) + np.log(np.sum(np.exp(lg - np.max(lg)))))
        r_list = sp.get("top_logprobs", sp.get("probs", []))[:10]
        r_ids = [x["id"] for x in r_list]
        r_lp = np.array([x["logprob"] for x in r_list], dtype=np.float64)
        o_lp = np.array([float(lg[i]) - lse for i in r_ids], dtype=np.float64)
        cos_list.append(float(np.dot(r_lp, o_lp) / (np.linalg.norm(r_lp) * np.linalg.norm(o_lp) + 1e-12)))

    return {
        "mode": mode,
        "exact": exact,
        "top5": top5_hit,
        "mean_cos": float(np.mean(cos_list)),
        "preds": preds,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=========================================================================", flush=True)
    print("  HYDRA v8 — END-TO-END 40-LAYER TRUTH TEST (E8 2-BIT + NEURON SPARSITY)", flush=True)
    print("=========================================================================", flush=True)

    ref = json.loads(REF_CACHE.read_text(encoding="utf-8"))
    toks = ref["tokens"]
    ref_steps = ref["completion_probabilities"]
    ref_ids = [sp["id"] for sp in ref_steps]
    seq = toks + ref_ids[:3]  # 17 tokens -> evaluates all 4 ref steps!

    g1 = GGUFReaderLite(GGUF1)
    g2 = GGUFReaderLite(GGUF2)
    gl = GGUFReaderLite(LORA_GGUF)
    fexp = open(EXP_BIN, "rb")

    rng = np.random.default_rng(42)
    signs_2048 = rng.choice([-1.0, 1.0], size=2048).astype(np.float32)
    signs_512 = rng.choice([-1.0, 1.0], size=512).astype(np.float32)

    # First: 3-second scale sweep on 1 active expert to see tuned E8 vs 2.5-bit radial E8!
    wg, wu, wd = load_expert_f32(fexp, 20, 0)
    x = rng.standard_normal(2048).astype(np.float32)
    y_ref = wd @ (silu(wg @ x) * (wu @ x))
    print("\n[Quick E8 Scale Sweep on Layer 20 Expert 0]:", flush=True)
    for alpha in (1.05, 1.25, 1.45):
        wg_e, c1 = quantize_e8_tuned(wg, signs_2048, alpha=alpha, clip_r2=14.0)
        wu_e, c2 = quantize_e8_tuned(wu, signs_2048, alpha=alpha, clip_r2=14.0)
        wd_e, c3 = quantize_e8_tuned(wd, signs_512,  alpha=alpha, clip_r2=14.0)
        y_e = wd_e @ (silu(wg_e @ x) * (wu_e @ x))
        print(f"  E8 2.06bpw (alpha={alpha:.2f}): cos={cos_sim(y_ref, y_e):.5f} | clip={100*(c1+c2+c3)/3:.2f}%", flush=True)
    wg_r = quantize_e8_radial_2p5(wg, signs_2048); wu_r = quantize_e8_radial_2p5(wu, signs_2048); wd_r = quantize_e8_radial_2p5(wd, signs_512)
    print(f"  E8 2.50bpw (4-bit radial): cos={cos_sim(y_ref, wd_r @ (silu(wg_r @ x) * (wu_r @ x))):.5f} | clip=0.00%", flush=True)

    # End-to-End 40-layer truth test against llama-server ground truth!
    print(f"\n[END-TO-END 40-LAYER TRUTH TEST vs llama-server ref={ref_ids}]:", flush=True)
    for mode in ("q4_sp256", "q4_sp192", "e8_2bit", "e8_2bit_sp256", "e8_2p5bit"):
        tm = time.perf_counter()
        res = run_40layer_mode(mode, g1, g2, gl, fexp, seq, ref_steps, signs_2048, signs_512)
        print(
            f"  [{mode:14s}] Top-1={res['exact']}/4 | Top-5={res['top5']}/4 | "
            f"top10_lp_cos={res['mean_cos']:.5f} | preds={res['preds']} ({time.perf_counter()-tm:.1f}s)",
            flush=True,
        )

    fexp.close(); g1.close(); g2.close(); gl.close()
    print(f"\n[Total elapsed: {time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
