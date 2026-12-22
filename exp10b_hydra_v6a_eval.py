from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import psutil
from transformers import AutoTokenizer

from exp8_hydra_parity_test import HydraStats, compile_hydra_dll, load_hydra_lib

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def setup_v6_lib():
    compile_hydra_dll()
    lib = load_hydra_lib()
    lib.hydra_prefill_tokens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    lib.hydra_prefill_tokens.restype = None
    lib.hydra_set_zero_lag_mode.argtypes = [ctypes.c_int]
    lib.hydra_set_zero_lag_mode.restype = None
    lib.hydra_prewarm_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra_prewarm_hot_cache.restype = ctypes.c_int
    lib.hydra_get_profile_ext.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.hydra_get_profile_ext.restype = None
    lib.hydra_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch.restype = None
    lib.hydra_set_prefetch_d2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch_d2.restype = None
    lib.hydra_get_prefetch_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.hydra_get_prefetch_stats.restype = None
    lib.hydra_profile_gpu_breakdown.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    lib.hydra_profile_gpu_breakdown.restype = None
    return lib


def main():
    prefix = "qwen3_base_30b"
    core_path = MODELS_DIR / f"{prefix}_core.bin"
    exp_path = MODELS_DIR / f"{prefix}_experts.bin"
    tok_dir = MODELS_DIR / f"{prefix}_tokenizer"
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"

    lib = setup_v6_lib()
    lib.hydra_set_zero_lag_mode(1)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))

    prompts = [
        ("code_py", "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n"),
        ("vi_tech", "User: Giải thích cơ chế hoạt động của CPU Cache L1, L2, L3 và cách tối ưu cache locality.\nAssistant:"),
    ]
    V = 151936
    logits_buf = np.empty(V, dtype=np.float32)
    p_logits = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    prof8 = (ctypes.c_double * 8)()
    gpu7 = (ctypes.c_double * 7)()
    pf2 = (ctypes.c_uint64 * 2)()
    st = HydraStats()
    proc = psutil.Process()

    print("=========================================================================")
    print("  EXP 10B — HYDRA v6a BENCHMARK + GPU KERNEL MICRO-BREAKDOWN")
    print("=========================================================================", flush=True)

    configs = [
        ("v6b_d2_v960", 960, 8, 8, 2, 4, 1),
        ("v6b_d2_v1050", 1050, 8, 8, 2, 4, 1),
    ]

    results = []
    gpu_bd_res = None
    ref_step_logits = None

    for tag, vs, nt, d1_m, d1_k, d2_m, d2_k in configs:
        t_ld = time.perf_counter()
        h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 2048, vs, 2300, nt)
        if not h:
            print(f"\n[{tag}] FAILED TO LOAD (VRAM={vs} slots)", flush=True)
            continue
        pw = lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode()) if hot_idx.exists() else 0
        ld_s = time.perf_counter() - t_ld
        lib.hydra_set_prefetch(h, d1_m, d1_k)
        lib.hydra_set_prefetch_d2(h, d2_m, d2_k)

        if gpu_bd_res is None:
            ids0 = np.array(tok.encode(prompts[0][1], add_special_tokens=False), dtype=np.int32)
            lib.hydra_prefill_tokens(h, ids0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids0), 0, p_logits)
            lib.hydra_profile_gpu_breakdown(h, int(ids0[-1]), len(ids0), gpu7)
            gpu_bd_res = {
                "rms1_qkv_ms": round(gpu7[0], 2),
                "qkn_rope_ms": round(gpu7[1], 2),
                "gqa_ms": round(gpu7[2], 2),
                "o_proj_ms": round(gpu7[3], 2),
                "rms2_router_ms": round(gpu7[4], 2),
                "readback_ms": round(gpu7[5], 2),
                "moe_vram_5exp_ms": round(gpu7[6], 2),
                "sum_ms": round(sum(gpu7[i] for i in range(7)), 2),
            }
            print(
                f"\n[GPU BREAKDOWN 48L, clFinish/stage] Total={gpu_bd_res['sum_ms']:.2f} ms\n"
                f"  rms1+QKV={gpu_bd_res['rms1_qkv_ms']:.2f} | qkn_rope={gpu_bd_res['qkn_rope_ms']:.2f} | "
                f"gqa={gpu_bd_res['gqa_ms']:.2f} | O={gpu_bd_res['o_proj_ms']:.2f} | "
                f"rms2+Rtr={gpu_bd_res['rms2_router_ms']:.2f} | Read={gpu_bd_res['readback_ms']:.2f} | "
                f"MoE(5exp)={gpu_bd_res['moe_vram_5exp_ms']:.2f}",
                flush=True,
            )

        n_dec = 32
        all_prof = np.zeros(8, dtype=np.float64)
        total_wall_ms = 0.0
        total_prefill_ms = 0.0
        total_hits = np.zeros(3, dtype=np.int64)
        total_pf = np.zeros(2, dtype=np.int64)
        first_step_logits = None

        for pi, (pname, ptxt) in enumerate(prompts):
            ids = np.array(tok.encode(ptxt, add_special_tokens=False), dtype=np.int32)
            tp0 = time.perf_counter()
            lib.hydra_prefill_tokens(h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p_logits)
            total_prefill_ms += (time.perf_counter() - tp0) * 1000.0
            pos = len(ids)
            nxt = int(np.argmax(logits_buf))
            gen = [nxt]

            lib.hydra_reset_stats(h)
            t0 = time.perf_counter()
            for s in range(n_dec):
                lib.hydra_forward_token(h, gen[-1], pos, 1, p_logits)
                pos += 1
                if pi == 0 and s == 0:
                    first_step_logits = logits_buf.copy()
                gen.append(int(np.argmax(logits_buf)))
            total_wall_ms += (time.perf_counter() - t0) * 1000.0
            lib.hydra_get_profile_ext(h, prof8)
            lib.hydra_get_stats(h, ctypes.byref(st))
            lib.hydra_get_prefetch_stats(h, pf2)

            all_prof += np.array([prof8[i] for i in range(8)], dtype=np.float64)
            total_hits[0] += st.tier1_vram_hits
            total_hits[1] += st.tier2_ram_hits
            total_hits[2] += st.tier3_nvme_misses
            total_pf[0] += pf2[0]
            total_pf[1] += pf2[1]

        rss_gb = proc.memory_info().rss / (1024 ** 3)
        vram_gb = st.vram_bytes / 1e9
        lib.hydra_free(h)

        n_tot = n_dec * len(prompts)
        wall = total_wall_ms / n_tot
        p = all_prof / n_tot
        tot_h = max(1, int(np.sum(total_hits)))
        if ref_step_logits is None:
            ref_step_logits = first_step_logits
            cos_ref = 1.0
            top1_ok = True
        else:
            cos_ref = float(
                np.dot(ref_step_logits, first_step_logits)
                / (np.linalg.norm(ref_step_logits) * np.linalg.norm(first_step_logits) + 1e-12)
            )
            top1_ok = int(np.argmax(ref_step_logits)) == int(np.argmax(first_step_logits))

        rec = {
            "tag": tag,
            "vram_slots": vs,
            "load_s": round(ld_s, 2),
            "wall_ms": round(wall, 2),
            "tps": round(1000.0 / wall, 2),
            "prefill_ms": round(total_prefill_ms, 1),
            "attn_sync_ms": round(float(p[0]), 2),
            "cpu_ms": round(float(p[1]), 2),
            "io_wait_ms": round(float(p[2]), 2),
            "promo_ms": round(float(p[3]), 2),
            "lm_ms": round(float(p[4]), 2),
            "route_ms": round(float(p[5]), 2),
            "t1_pct": round(100.0 * total_hits[0] / tot_h, 1),
            "t2_pct": round(100.0 * total_hits[1] / tot_h, 1),
            "t3_pct": round(100.0 * total_hits[2] / tot_h, 1),
            "pf_hits": int(total_pf[1]),
            "pf_issued": int(total_pf[0]),
            "vram_gb": round(vram_gb, 2),
            "rss_gb": round(rss_gb, 2),
            "cos_ref": round(cos_ref, 6),
            "top1_ok": top1_ok,
        }
        results.append(rec)
        print(
            f"\n[{tag}] {rec['wall_ms']:.2f} ms/tok ({rec['tps']:.2f} tok/s) | Load={rec['load_s']}s | Prefill={rec['prefill_ms']:.0f}ms\n"
            f"  Attn+Sync={rec['attn_sync_ms']:.2f} | CPU={rec['cpu_ms']:.2f} | NVMeWait={rec['io_wait_ms']:.2f} | "
            f"Promo={rec['promo_ms']:.2f} | LM={rec['lm_ms']:.2f} | Route={rec['route_ms']:.2f}\n"
            f"  T1={rec['t1_pct']}% T2={rec['t2_pct']}% T3={rec['t3_pct']}% | PF={rec['pf_hits']}/{rec['pf_issued']} | "
            f"VRAM={rec['vram_gb']}GB RAM={rec['rss_gb']}GB | cos={rec['cos_ref']} top1={rec['top1_ok']}",
            flush=True,
        )

    out_path = ROOT / "benchmarks" / "exp10b_hydra_v6a.json"
    out_path.write_text(json.dumps({"gpu_breakdown": gpu_bd_res, "runs": results}, indent=2), encoding="utf-8")
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
