from __future__ import annotations

import ctypes
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from transformers import AutoTokenizer

from exp8_hydra_parity_test import HydraStats, load_hydra_lib

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def probe_nvme_raw(exp_path: Path):
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 1
    OPEN_EXISTING = 3
    FILE_FLAG_RANDOM_ACCESS = 0x10000000
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_OVERLAPPED = 0x40000000

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", ctypes.c_uint32),
            ("OffsetHigh", ctypes.c_uint32),
            ("hEvent", ctypes.c_void_p),
        ]

    k32.CreateFileA.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.CreateFileA.restype = ctypes.c_void_p
    k32.ReadFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(OVERLAPPED),
    ]
    k32.ReadFile.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]

    stride = 2654208
    n_experts = exp_path.stat().st_size // stride
    rng = np.random.default_rng(12345)
    results = {}

    for mode_name, flags in [
        ("cached_random", FILE_FLAG_RANDOM_ACCESS),
        ("no_buffering", FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS),
    ]:
        hfile = k32.CreateFileA(
            str(exp_path).encode(), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, flags, None
        )
        mode_res = {}
        for qd in (1, 4, 6, 8, 12):
            n_reads = 96
            gids = rng.integers(0, n_experts, size=n_reads)
            bufs = [k32.VirtualAlloc(None, stride, 0x3000, 0x04) for _ in range(qd)]

            def worker(idx_slot):
                i, s = idx_slot
                off = int(gids[i]) * stride
                ov = OVERLAPPED()
                ov.Offset = off & 0xFFFFFFFF
                ov.OffsetHigh = (off >> 32) & 0xFFFFFFFF
                nread = ctypes.c_uint32(0)
                k32.ReadFile(hfile, bufs[s], stride, ctypes.byref(nread), ctypes.byref(ov))
                return nread.value

            t0 = time.perf_counter()
            if qd == 1:
                for i in range(n_reads):
                    worker((i, 0))
            else:
                with ThreadPoolExecutor(max_workers=qd) as ex:
                    list(ex.map(worker, [(i, i % qd) for i in range(n_reads)]))
            dt = time.perf_counter() - t0
            mb_s = (n_reads * stride / 1e6) / dt
            ms_per = (dt * 1000.0) / n_reads
            mode_res[f"qd{qd}"] = {"mb_s": round(mb_s, 1), "ms_per_expert": round(ms_per, 3)}
            for b in bufs:
                k32.VirtualFree(b, 0, 0x8000)
        k32.CloseHandle(hfile)
        results[mode_name] = mode_res
    return results


def setup_lib():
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
    lib.hydra_set_capture_layers.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hydra_set_capture_layers.restype = None
    lib.hydra_get_layer_trace.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.hydra_get_layer_trace.restype = None
    lib.hydra_get_topk_trace.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.hydra_get_topk_trace.restype = None
    lib.hydra_get_router_weights.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.hydra_get_router_weights.restype = None
    lib.hydra_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch.restype = None
    return lib


def main():
    prefix = "qwen3_base_30b"
    core_path = MODELS_DIR / f"{prefix}_core.bin"
    exp_path = MODELS_DIR / f"{prefix}_experts.bin"
    tok_dir = MODELS_DIR / f"{prefix}_tokenizer"
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"

    print("=========================================================================")
    print("  EXP 10 — PHYSICS CEILING PROBE (NVMe + LOOKAHEAD d=1..4 + THREADS + BV)")
    print("=========================================================================", flush=True)

    nvme_res = probe_nvme_raw(exp_path)
    print("\n[PROBE A] RAW NVMe RANDOM 2.65MB READ ON experts.bin")
    for m, d in nvme_res.items():
        row = " | ".join(f"{k}: {v['mb_s']} MB/s ({v['ms_per_expert']} ms)" for k, v in d.items())
        print(f"  {m:<14s}: {row}", flush=True)

    lib = setup_lib()
    lib.hydra_set_zero_lag_mode(1)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    L, D, E, K, V = 48, 2048, 128, 8, 151936
    prompt = "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n"
    p_ids = np.array(tok.encode(prompt, add_special_tokens=False), dtype=np.int32)
    logits_buf = np.empty(V, dtype=np.float32)
    p_logits = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    prof8 = (ctypes.c_double * 8)()

    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 1024, 800, 2300, 8)
    assert h
    if hot_idx.exists():
        lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode())
    lib.hydra_set_prefetch(h, 8, 2)

    router_w = np.empty((L, E, D), dtype=np.float32)
    for l in range(L):
        lib.hydra_get_router_weights(h, l, router_w[l].ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    lib.hydra_set_capture_layers(h, 1)
    lib.hydra_prefill_tokens(h, p_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_ids), 0, p_logits)
    pos = len(p_ids)
    gen = [int(np.argmax(logits_buf))]
    layer_trace = np.empty((L, D), dtype=np.float32)
    topk_trace = np.empty((L, K), dtype=np.int32)
    recalls_d = {1: [], 2: [], 3: [], 4: []}
    recalls_d_top4 = {1: [], 2: [], 3: [], 4: []}

    for _ in range(20):
        lib.hydra_forward_token(h, gen[-1], pos, 1, p_logits)
        pos += 1
        lib.hydra_get_layer_trace(h, layer_trace.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        lib.hydra_get_topk_trace(h, topk_trace.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        for d in (1, 2, 3, 4):
            for l in range(L - d):
                sc = router_w[l + d] @ layer_trace[l]
                p8 = np.argpartition(sc, -8)[-8:]
                p8 = p8[np.argsort(-sc[p8])]
                truth = set(int(x) for x in topk_trace[l + d])
                recalls_d[d].append(len(truth.intersection(p8.tolist())) / 8.0)
                recalls_d_top4[d].append(len(truth.intersection(p8[:4].tolist())) / 4.0)
        gen.append(int(np.argmax(logits_buf)))
    lib.hydra_set_capture_layers(h, 0)

    print("\n[PROBE B] MULTI-LAYER LOOKAHEAD RECALL/PRECISION Router_{l+d}(x_l)")
    lookahead_res = {}
    for d in (1, 2, 3, 4):
        r8 = float(np.mean(recalls_d[d]))
        p4 = float(np.mean(recalls_d_top4[d]))
        lookahead_res[f"d{d}"] = {"top8_recall": round(r8, 4), "top4_precision": round(p4, 4)}
        print(f"  d={d} (l -> l+{d}): Top-8 Recall/Prec={100*r8:.2f}% | Top-4 Precision={100*p4:.2f}%", flush=True)

    bv_res = {}
    print("\n[PROBE D] HYDRA v5 NON-BLOCKING BATCH VERIFY SPEED (B=2, 3, 4, 5)")
    lib.hydra_reset_stats(h)
    ts0 = time.perf_counter()
    for s in range(8):
        lib.hydra_forward_token(h, gen[s], len(p_ids) + s, 1, p_logits)
    t_single = (time.perf_counter() - ts0) * 1000.0 / 8.0
    bv_res["single_ms"] = round(t_single, 2)
    print(f"  Single decode (B=1): {t_single:.2f} ms/tok ({1000.0/t_single:.2f} tok/s)", flush=True)
    for B in (2, 3, 4, 5):
        v_ids = np.array(gen[:B], dtype=np.int32)
        tv0 = time.perf_counter()
        lib.hydra_prefill_tokens(h, v_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, len(p_ids), p_logits)
        dt_b = (time.perf_counter() - tv0) * 1000.0
        bv_res[f"B{B}_ms"] = round(dt_b, 2)
        bv_res[f"B{B}_ratio"] = round(dt_b / t_single, 2)
        print(f"  BatchVerify B={B}: {dt_b:.2f} ms ({dt_b/t_single:.2f}x single | {dt_b/B:.2f} ms/tok if all accepted)", flush=True)

    lib.hydra_free(h)

    print("\n[PROBE C] ZEN 3 8C/16T CPU THREAD SCALING + VRAM SLOT HEADROOM")
    thread_res = {}
    for nt, vs in [(6, 800), (8, 800), (12, 800), (16, 800), (8, 920)]:
        ht = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 1024, vs, 2300, nt)
        if not ht:
            print(f"  threads={nt} vram={vs}: FAILED TO LOAD", flush=True)
            continue
        if hot_idx.exists():
            lib.hydra_prewarm_hot_cache(ht, str(hot_idx).encode())
        lib.hydra_set_prefetch(ht, 8, 2)
        lib.hydra_prefill_tokens(ht, p_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_ids), 0, p_logits)
        lib.hydra_reset_stats(ht)
        t0 = time.perf_counter()
        cur = int(np.argmax(logits_buf))
        for s in range(24):
            lib.hydra_forward_token(ht, cur, len(p_ids) + s, 1, p_logits)
            cur = int(np.argmax(logits_buf))
        wall = (time.perf_counter() - t0) * 1000.0 / 24.0
        lib.hydra_get_profile_ext(ht, prof8)
        st = HydraStats()
        lib.hydra_get_stats(ht, ctypes.byref(st))
        tot_h = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        key = f"t{nt}_v{vs}"
        thread_res[key] = {
            "wall_ms": round(wall, 2),
            "tps": round(1000.0 / wall, 2),
            "attn_sync_ms": round(prof8[0] / 24.0, 2),
            "cpu_ms": round(prof8[1] / 24.0, 2),
            "io_wait_ms": round(prof8[2] / 24.0, 2),
            "vram_gb": round(st.vram_bytes / 1e9, 2),
            "t1_pct": round(100.0 * st.tier1_vram_hits / tot_h, 1),
            "t2_pct": round(100.0 * st.tier2_ram_hits / tot_h, 1),
            "t3_pct": round(100.0 * st.tier3_nvme_misses / tot_h, 1),
        }
        r = thread_res[key]
        print(
            f"  {key:<9s}: {r['wall_ms']:6.2f} ms ({r['tps']:5.2f} tok/s) | Attn={r['attn_sync_ms']:5.2f} "
            f"CPU={r['cpu_ms']:5.2f} IO={r['io_wait_ms']:5.2f} | VRAM={r['vram_gb']}GB T1={r['t1_pct']}% T2={r['t2_pct']}% T3={r['t3_pct']}%",
            flush=True,
        )
        lib.hydra_free(ht)

    out = {"nvme": nvme_res, "lookahead": lookahead_res, "batch_verify": bv_res, "threads_vram": thread_res}
    out_path = ROOT / "benchmarks" / "exp10_physics_ceiling.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
