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


def setup_v5_lib():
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
    lib.hydra_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch.restype = None
    lib.hydra_get_prefetch_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.hydra_get_prefetch_stats.restype = None
    return lib


def run_eval(
    lib, tok, core_path, exp_path, hot_idx, prompts,
    top_m: int, max_per_layer: int, ram_slots: int = 2300, n_dec: int = 32
):
    V = 151936
    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 2048, 800, ram_slots, 10)
    assert h, "hydra_load failed"
    if hot_idx.exists():
        lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode())
    lib.hydra_set_prefetch(h, top_m, max_per_layer)

    logits_buf = np.empty(V, dtype=np.float32)
    p_logits = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    prof8 = (ctypes.c_double * 8)()
    pf2 = (ctypes.c_uint64 * 2)()
    st = HydraStats()
    proc = psutil.Process()

    all_prof = np.zeros(8, dtype=np.float64)
    total_wall_ms = 0.0
    total_prefill_ms = 0.0
    total_hits = np.zeros(3, dtype=np.int64)
    total_promos = 0
    total_pf = np.zeros(2, dtype=np.int64)
    gen_map = {}
    last_logits_map = {}

    for pname, ptxt in prompts:
        ids = np.array(tok.encode(ptxt, add_special_tokens=False), dtype=np.int32)
        tp0 = time.perf_counter()
        lib.hydra_prefill_tokens(
            h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p_logits
        )
        total_prefill_ms += (time.perf_counter() - tp0) * 1000.0
        pos = len(ids)
        nxt = int(np.argmax(logits_buf))
        gen = [nxt]

        lib.hydra_reset_stats(h)
        t0 = time.perf_counter()
        for _ in range(n_dec):
            lib.hydra_forward_token(h, gen[-1], pos, 1, p_logits)
            pos += 1
            nxt = int(np.argmax(logits_buf))
            gen.append(nxt)
        total_wall_ms += (time.perf_counter() - t0) * 1000.0
        lib.hydra_get_profile_ext(h, prof8)
        lib.hydra_get_stats(h, ctypes.byref(st))
        lib.hydra_get_prefetch_stats(h, pf2)

        all_prof += np.array([prof8[i] for i in range(8)], dtype=np.float64)
        total_hits[0] += st.tier1_vram_hits
        total_hits[1] += st.tier2_ram_hits
        total_hits[2] += st.tier3_nvme_misses
        total_promos += st.promotions
        total_pf[0] += pf2[0]
        total_pf[1] += pf2[1]
        gen_map[pname] = gen
        last_logits_map[pname] = logits_buf.copy()

    rss_gb = proc.memory_info().rss / (1024 ** 3)
    lib.hydra_free(h)

    n_tot = n_dec * len(prompts)
    wall = total_wall_ms / n_tot
    p = all_prof / n_tot
    tot_h = max(1, int(np.sum(total_hits)))
    return {
        "top_m": top_m,
        "max_per_layer": max_per_layer,
        "wall_ms_tok": round(wall, 2),
        "tps": round(1000.0 / wall, 2),
        "prefill_total_ms": round(total_prefill_ms, 1),
        "attn_sync_ms": round(float(p[0]), 2),
        "cpu_mlp_ms": round(float(p[1]), 2),
        "io_wait_ms": round(float(p[2]), 2),
        "promo_ms": round(float(p[3]), 2),
        "lm_head_ms": round(float(p[4]), 2),
        "route_ms": round(float(p[5]), 2),
        "gpu_moe_enq_ms": round(float(p[6]), 2),
        "add_enq_ms": round(float(p[7]), 2),
        "t1_pct": round(100.0 * total_hits[0] / tot_h, 1),
        "t2_pct": round(100.0 * total_hits[1] / tot_h, 1),
        "t3_pct": round(100.0 * total_hits[2] / tot_h, 1),
        "promos_per_tok": round(total_promos / n_tot, 2),
        "prefetch_issued": int(total_pf[0]),
        "prefetch_hits": int(total_pf[1]),
        "rss_gb": round(rss_gb, 2),
        "gen_map": gen_map,
        "last_logits_map": last_logits_map,
    }


def main():
    prefix = "qwen3_base_30b"
    core_path = MODELS_DIR / f"{prefix}_core.bin"
    exp_path = MODELS_DIR / f"{prefix}_experts.bin"
    tok_dir = MODELS_DIR / f"{prefix}_tokenizer"
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"

    lib = setup_v5_lib()
    lib.hydra_set_zero_lag_mode(1)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))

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
    print("  EXP 9B — HYDRA v5 A/B VERIFICATION (FUSED QKV + F16C + DMA + PREFETCH)")
    print("=========================================================================", flush=True)

    configs = [
        ("v5_no_pf", 0, 0),
        ("v5_pf8_m2", 8, 2),
        ("v5_pf6_m2", 6, 2),
        ("v5_pf8_m1", 8, 1),
    ]
    runs = []
    for tag, top_m, max_l in configs:
        r = run_eval(lib, tok, core_path, exp_path, hot_idx, prompts, top_m, max_l, ram_slots=2300, n_dec=32)
        runs.append((tag, r))
        print(
            f"\n[{tag}] {r['wall_ms_tok']:.2f} ms/tok ({r['tps']:.2f} tok/s) | Prefill={r['prefill_total_ms']:.0f}ms | RAM={r['rss_gb']:.2f}GB\n"
            f"  Attn+Sync={r['attn_sync_ms']:.2f} | CPU={r['cpu_mlp_ms']:.2f} | NVMeWait={r['io_wait_ms']:.2f} | "
            f"Promo={r['promo_ms']:.2f} | LM={r['lm_head_ms']:.2f} | Route={r['route_ms']:.2f}\n"
            f"  T1={r['t1_pct']}% T2={r['t2_pct']}% T3={r['t3_pct']}% | Promos/tok={r['promos_per_tok']} | "
            f"Prefetch={r['prefetch_hits']}/{r['prefetch_issued']}",
            flush=True,
        )

    r_nopf = runs[0][1]
    for tag, r in runs[1:]:
        exact_all = True
        min_cos = 1.0
        for pname, _ in prompts:
            if r["gen_map"][pname] != r_nopf["gen_map"][pname]:
                exact_all = False
            a = r_nopf["last_logits_map"][pname]
            b = r["last_logits_map"][pname]
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            min_cos = min(min_cos, cos)
        print(f"  Parity [{tag} vs v5_no_pf]: exact_tokens={exact_all} | min_cos={min_cos:.6f}", flush=True)

    out_summary = []
    for tag, r in runs:
        clean = {k: v for k, v in r.items() if k not in ("gen_map", "last_logits_map")}
        clean["tag"] = tag
        out_summary.append(clean)
    out_path = ROOT / "benchmarks" / "exp9_hydra_v5_verify.json"
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
