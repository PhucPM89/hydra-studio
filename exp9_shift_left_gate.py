from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from exp8_hydra_parity_test import HydraStats, compile_hydra_dll, load_hydra_lib

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def setup_ext_lib():
    compile_hydra_dll()
    lib = load_hydra_lib()
    lib.hydra_prefill_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hydra_prefill_tokens.restype = None
    lib.hydra_set_zero_lag_mode.argtypes = [ctypes.c_int]
    lib.hydra_set_zero_lag_mode.restype = None
    lib.hydra_prewarm_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra_prewarm_hot_cache.restype = ctypes.c_int
    lib.hydra_get_profile_ext.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.hydra_get_profile_ext.restype = None
    lib.hydra_set_capture_layers.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hydra_set_capture_layers.restype = None
    lib.hydra_get_layer_trace.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.hydra_get_layer_trace.restype = None
    lib.hydra_get_topk_trace.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.hydra_get_topk_trace.restype = None
    lib.hydra_get_router_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hydra_get_router_weights.restype = None
    lib.hydra_set_draft_mode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_draft_mode.restype = None
    return lib


def main():
    prefix = "qwen3_base_30b"
    core_path = MODELS_DIR / f"{prefix}_core.bin"
    exp_path = MODELS_DIR / f"{prefix}_experts.bin"
    tok_dir = MODELS_DIR / f"{prefix}_tokenizer"
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"
    assert core_path.exists() and exp_path.exists(), "Pack qwen3_base_30b first"

    lib = setup_ext_lib()
    lib.hydra_set_zero_lag_mode(1)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))

    L, D, E, K, V = 48, 2048, 128, 8, 151936
    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 2048, 800, 2300, 10)
    assert h, "hydra_load failed"
    prewarmed = lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode()) if hot_idx.exists() else 0

    logits_buf = np.empty(V, dtype=np.float32)
    p_logits = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    layer_trace = np.empty((L, D), dtype=np.float32)
    topk_trace = np.empty((L, K), dtype=np.int32)
    prof8 = (ctypes.c_double * 8)()
    st = HydraStats()

    router_w = np.empty((L, E, D), dtype=np.float32)
    for l in range(L):
        lib.hydra_get_router_weights(
            h, l, router_w[l].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )

    prompts = [
        (
            "code_py",
            "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n",
        ),
        (
            "vi_tech",
            "User: Giải thích cơ chế hoạt động của CPU Cache L1, L2, L3 và cách tối ưu cache locality.\nAssistant:",
        ),
    ]

    print("=========================================================================")
    print(f"  EXP 9 — SHIFT-LEFT 3-IN-1 PHYSICS GATE (qwen3_base_30b, prewarm={prewarmed})")
    print("=========================================================================", flush=True)

    N_DEC = 32
    all_prof = np.zeros(8, dtype=np.float64)
    total_wall_ms = 0.0
    total_dec_toks = 0
    total_hits = np.zeros(3, dtype=np.int64)
    total_promos = 0

    top8_recalls = []
    top12_recalls = []
    top16_recalls = []
    layer_recalls = np.zeros(L - 1, dtype=np.float64)
    layer_cnt = 0

    union_stats = {2: [], 4: [], 5: []}
    verify_times = {4: [], 5: []}
    saved_seqs = []

    lib.hydra_set_capture_layers(h, 1)
    lib.hydra_set_draft_mode(h, 0, 0)

    for pname, ptxt in prompts:
        ids = np.array(tok.encode(ptxt, add_special_tokens=False), dtype=np.int32)
        lib.hydra_prefill_tokens(
            h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p_logits
        )
        pos = len(ids)
        nxt = int(np.argmax(logits_buf))
        gen = [nxt]
        tok_topks = []
        tok_layers = []

        lib.hydra_reset_stats(h)
        t0 = time.perf_counter()
        for step in range(N_DEC):
            lib.hydra_forward_token(h, gen[-1], pos, 1, p_logits)
            pos += 1
            lib.hydra_get_layer_trace(h, layer_trace.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            lib.hydra_get_topk_trace(h, topk_trace.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
            tok_layers.append(layer_trace.copy())
            tok_topks.append(topk_trace.copy())
            nxt = int(np.argmax(logits_buf))
            gen.append(nxt)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        lib.hydra_get_profile_ext(h, prof8)
        lib.hydra_get_stats(h, ctypes.byref(st))

        for s_idx in range(N_DEC):
            lt_s = tok_layers[s_idx]
            tk_s = tok_topks[s_idx]
            for l in range(L - 1):
                pred_scores = router_w[l + 1] @ lt_s[l]
                pred16 = np.argpartition(pred_scores, -16)[-16:]
                pred16 = pred16[np.argsort(-pred_scores[pred16])]
                truth = set(int(x) for x in tk_s[l + 1])
                r8 = len(truth.intersection(pred16[:8].tolist())) / float(K)
                r12 = len(truth.intersection(pred16[:12].tolist())) / float(K)
                r16 = len(truth.intersection(pred16[:16].tolist())) / float(K)
                top8_recalls.append(r8)
                top12_recalls.append(r12)
                top16_recalls.append(r16)
                layer_recalls[l] += r8
            layer_cnt += 1

        all_prof += np.array([prof8[i] for i in range(8)], dtype=np.float64)
        total_wall_ms += wall_ms
        total_dec_toks += N_DEC
        total_hits[0] += st.tier1_vram_hits
        total_hits[1] += st.tier2_ram_hits
        total_hits[2] += st.tier3_nvme_misses
        total_promos += st.promotions

        tok_topks_arr = np.stack(tok_topks, axis=0)
        for B in (2, 4, 5):
            for s in range(0, N_DEC - B + 1, B):
                for l in range(L):
                    u_cnt = len(set(tok_topks_arr[s : s + B, l, :].reshape(-1).tolist()))
                    union_stats[B].append(u_cnt)

        saved_seqs.append((pname, ids, np.array(gen, dtype=np.int32)))

        for B in (4, 5):
            v_ids = np.array(gen[:B], dtype=np.int32)
            tv0 = time.perf_counter()
            lib.hydra_prefill_tokens(
                h, v_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, len(ids), p_logits
            )
            verify_times[B].append((time.perf_counter() - tv0) * 1000.0)

    lib.hydra_set_capture_layers(h, 0)

    t_single_ms = total_wall_ms / total_dec_toks
    p_ms = all_prof / total_dec_toks
    unmeasured_ms = t_single_ms - float(np.sum(p_ms))
    tot_h = max(1, int(np.sum(total_hits)))

    print("\n[GATE 1] REAL MICRO-PROFILER (per token, avg over 64 decode tokens)")
    print(f"  Total Wall Time : {t_single_ms:6.2f} ms/tok ({1000.0/t_single_ms:.2f} tok/s)")
    print(f"  1. Attn+SyncWait: {p_ms[0]:6.2f} ms ({100*p_ms[0]/t_single_ms:4.1f}%)")
    print(f"  2. CPU T2+T3 MLP: {p_ms[1]:6.2f} ms ({100*p_ms[1]/t_single_ms:4.1f}%)")
    print(f"  3. NVMe IO Wait : {p_ms[2]:6.2f} ms ({100*p_ms[2]/t_single_ms:4.1f}%)")
    print(f"  4. VRAM Promo   : {p_ms[3]:6.2f} ms ({100*p_ms[3]/t_single_ms:4.1f}%)")
    print(f"  5. LM-Head+Read : {p_ms[4]:6.2f} ms ({100*p_ms[4]/t_single_ms:4.1f}%)")
    print(f"  6. Router+Cache : {p_ms[5]:6.2f} ms ({100*p_ms[5]/t_single_ms:4.1f}%)")
    print(f"  7. GPU MoE Enq  : {p_ms[6]:6.2f} ms ({100*p_ms[6]/t_single_ms:4.1f}%)")
    print(f"  8. Add Enq      : {p_ms[7]:6.2f} ms ({100*p_ms[7]/t_single_ms:4.1f}%)")
    print(f"  9. Unmeasured   : {unmeasured_ms:6.2f} ms ({100*unmeasured_ms/t_single_ms:4.1f}%)")
    print(
        f"  Cache Hit Rates : T1={100*total_hits[0]/tot_h:.1f}% | "
        f"T2={100*total_hits[1]/tot_h:.1f}% | T3={100*total_hits[2]/tot_h:.1f}% | "
        f"Promos/tok={total_promos/total_dec_toks:.1f}"
    )

    r8_avg = float(np.mean(top8_recalls))
    r12_avg = float(np.mean(top12_recalls))
    r16_avg = float(np.mean(top16_recalls))
    layer_recalls /= max(1, layer_cnt)
    print("\n[GATE 2] CROSS-LAYER SPECULATIVE ROUTER PREFETCH (Router_{l+1}(x_l) vs true Top-8)")
    print(f"  Top-8  Recall   : {100*r8_avg:.2f}%")
    print(f"  Top-12 Recall   : {100*r12_avg:.2f}%")
    print(f"  Top-16 Recall   : {100*r16_avg:.2f}%")
    print(
        f"  By Depth (Top-8): L0-15={100*np.mean(layer_recalls[:15]):.1f}% | "
        f"L16-31={100*np.mean(layer_recalls[15:31]):.1f}% | "
        f"L32-46={100*np.mean(layer_recalls[31:]):.1f}%"
    )

    draft_configs = [(2, 1), (3, 1), (4, 1), (4, 0)]
    draft_results = []
    print("\n[GATE 3] SELF-SPECULATIVE MoE (Draft Top-k No-NVMe vs Full Top-8/8)")
    for B in (2, 4, 5):
        u_mean = float(np.mean(union_stats[B]))
        u_p90 = float(np.percentile(union_stats[B], 90))
        v_str = f" | BatchVerify={np.mean(verify_times[B]):.1f} ms ({np.mean(verify_times[B])/t_single_ms:.2f}x single)" if B in verify_times else ""
        print(f"  Expert Union B={B}: mean={u_mean:.2f}/{B*8} ({u_mean/8:.2f}x single) | p90={u_p90:.1f}{v_str}")

    for dk, no_nvme in draft_configs:
        matches = 0
        total_eval = 0
        dt_ms_total = 0.0
        lib.hydra_set_draft_mode(h, dk, no_nvme)
        for pname, p_ids, ref_gen in saved_seqs:
            lib.hydra_set_draft_mode(h, 0, 0)
            lib.hydra_prefill_tokens(
                h, p_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_ids), 0, p_logits
            )
            lib.hydra_set_draft_mode(h, dk, no_nvme)
            pos = len(p_ids)
            t_d0 = time.perf_counter()
            for s in range(N_DEC):
                lib.hydra_forward_token(h, int(ref_gen[s]), pos, 1, p_logits)
                pos += 1
                pred = int(np.argmax(logits_buf))
                if pred == int(ref_gen[s + 1]):
                    matches += 1
                total_eval += 1
            dt_ms_total += (time.perf_counter() - t_d0) * 1000.0

        alpha = matches / max(1, total_eval)
        t_draft = dt_ms_total / max(1, total_eval)
        gamma = 4
        t_ver5 = float(np.mean(verify_times[5]))
        exp_toks = (1.0 - alpha ** (gamma + 1)) / max(1e-6, 1.0 - alpha) if alpha < 0.999 else float(gamma + 1)
        spec_ms_per_tok = (gamma * t_draft + t_ver5) / exp_toks
        speedup = t_single_ms / spec_ms_per_tok
        rec = {
            "draft_k": dk,
            "no_nvme": no_nvme,
            "alpha_top1": round(alpha, 4),
            "t_draft_ms": round(t_draft, 2),
            "draft_tps": round(1000.0 / t_draft, 2),
            "exp_toks_g4": round(exp_toks, 2),
            "est_spec_ms_tok": round(spec_ms_per_tok, 2),
            "est_speedup": round(speedup, 2),
        }
        draft_results.append(rec)
        print(
            f"  Draft(k={dk}, no_nvme={no_nvme}): alpha={100*alpha:5.1f}% | "
            f"T_draft={t_draft:5.1f} ms ({1000.0/t_draft:5.1f} tok/s) | "
            f"E[tok@g=4]={exp_toks:.2f} | Est={1000.0/spec_ms_per_tok:5.2f} tok/s ({speedup:.2f}x)"
        )

    lib.hydra_free(h)

    summary = {
        "gate1_profiler": {
            "wall_ms_per_tok": round(t_single_ms, 2),
            "tps": round(1000.0 / t_single_ms, 2),
            "attn_sync_ms": round(float(p_ms[0]), 2),
            "cpu_mlp_ms": round(float(p_ms[1]), 2),
            "io_wait_ms": round(float(p_ms[2]), 2),
            "promo_ms": round(float(p_ms[3]), 2),
            "lm_head_ms": round(float(p_ms[4]), 2),
            "route_ms": round(float(p_ms[5]), 2),
            "gpu_moe_enq_ms": round(float(p_ms[6]), 2),
            "add_enq_ms": round(float(p_ms[7]), 2),
            "unmeasured_ms": round(unmeasured_ms, 2),
            "t1_pct": round(100.0 * total_hits[0] / tot_h, 2),
            "t2_pct": round(100.0 * total_hits[1] / tot_h, 2),
            "t3_pct": round(100.0 * total_hits[2] / tot_h, 2),
            "promos_per_tok": round(total_promos / total_dec_toks, 2),
        },
        "gate2_prefetch": {
            "top8_recall": round(r8_avg, 4),
            "top12_recall": round(r12_avg, 4),
            "top16_recall": round(r16_avg, 4),
            "early_l0_15": round(float(np.mean(layer_recalls[:15])), 4),
            "mid_l16_31": round(float(np.mean(layer_recalls[15:31])), 4),
            "late_l32_46": round(float(np.mean(layer_recalls[31:])), 4),
        },
        "gate3_self_spec": {
            "union_b2_mean": round(float(np.mean(union_stats[2])), 2),
            "union_b4_mean": round(float(np.mean(union_stats[4])), 2),
            "union_b5_mean": round(float(np.mean(union_stats[5])), 2),
            "verify_b4_ms": round(float(np.mean(verify_times[4])), 2),
            "verify_b5_ms": round(float(np.mean(verify_times[5])), 2),
            "drafts": draft_results,
        },
    }
    out_path = ROOT / "benchmarks" / "exp9_shift_left_gate.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
