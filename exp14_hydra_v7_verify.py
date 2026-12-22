from __future__ import annotations

import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DLL_PATH = ROOT / "kernels" / "qwen4_moe_hydra.dll"
HYDRA_DIR = ROOT / "models" / "qwen4_hydra_v7"
REF_CACHE = ROOT / "gate0_ref_logits.json"


class Hydra7Stats(ctypes.Structure):
    _fields_ = [
        ("tier1_vram_hits", ctypes.c_uint64),
        ("tier2_ram_hits", ctypes.c_uint64),
        ("tier3_nvme_misses", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("promotions", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("ram_bytes", ctypes.c_uint64),
        ("gpu_ms", ctypes.c_double),
        ("cpu_ms", ctypes.c_double),
        ("nvme_wait_ms", ctypes.c_double),
        ("ple_ms", ctypes.c_double),
    ]


def load_hydra7_lib():
    lib = ctypes.CDLL(str(DLL_PATH))
    lib.hydra7_load.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.hydra7_load.restype = ctypes.c_void_p
    lib.hydra7_free.argtypes = [ctypes.c_void_p]
    lib.hydra7_reset_state.argtypes = [ctypes.c_void_p]
    lib.hydra7_forward_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.hydra7_prefill_tokens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.hydra7_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Hydra7Stats)]
    lib.hydra7_reset_stats.argtypes = [ctypes.c_void_p]
    lib.hydra7_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra7_save_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_save_hot_cache.restype = ctypes.c_int
    lib.hydra7_prewarm_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_prewarm_hot_cache.restype = ctypes.c_int
    return lib


def main():
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref = json.loads(REF_CACHE.read_text(encoding="utf-8"))
    lib = load_hydra7_lib()
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))

    print("=========================================================================", flush=True)
    print("  HYDRA v7 — QWEN4-35B-A3B PARITY & SPEED BENCHMARK (RX 5500M + ZEN 3)", flush=True)
    print("=========================================================================", flush=True)

    t0 = time.perf_counter()
    # WDDM-safe RX 5500M VRAM ceiling (3.36 GiB real free -> target ~3.18 GiB, 0% PCIe spill!):
    # T1: 310 Pool A + 100 Pool B = 410 VRAM slots (~0.77 GiB, total VRAM ~3.18 GiB)
    # T2: 2600 Pool A + 860 Pool B = 3460 RAM slots (~6.44 GiB, total RAM ~7.0 GiB)
    h = lib.hydra7_load(
        manifest["core_bin"].encode("utf-8"),
        manifest["experts_bin"].encode("utf-8"),
        manifest["ple_gguf"].encode("utf-8"),
        2048,
        310, 100,
        2600, 860,
        8,
    )
    assert h, "hydra7_load failed!"
    load_s = time.perf_counter() - t0
    lib.hydra7_set_prefetch(h, 4, 0)

    V = 248320
    logits = np.empty(V, dtype=np.float32)
    p_logits = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    st = Hydra7Stats()
    proc = psutil.Process()

    # 1. Exact Logit Parity vs llama-server ground truth (ref)
    print(f"\n[1] PARITY CHECK vs llama-server.exe (loaded in {load_s:.2f}s)...", flush=True)
    prompt_toks = ref["tokens"]
    ref_steps = ref["completion_probabilities"]
    ids_arr = np.array(prompt_toks, dtype=np.int32)

    lib.hydra7_reset_stats(h)
    t_pre = time.perf_counter()
    lib.hydra7_prefill_tokens(h, ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids_arr), 0, p_logits)
    pre_s = time.perf_counter() - t_pre

    pos = len(prompt_toks)
    exact_matches = 0
    for si, sp in enumerate(ref_steps):
        mx = float(np.max(logits))
        lps = logits - (mx + math.log(float(np.sum(np.exp(logits - mx)))))
        top1 = int(np.argmax(logits))
        ref_top = sp.get("top_logprobs", sp.get("probs", []))
        ref_ids = [x["id"] for x in ref_top]
        ref_lps = np.array([x["logprob"] for x in ref_top], dtype=np.float64)
        my_lps = np.array([float(lps[i]) for i in ref_ids], dtype=np.float64)
        cos_lp = float(np.dot(my_lps, ref_lps) / (np.linalg.norm(my_lps) * np.linalg.norm(ref_lps) + 1e-12))
        ok = (top1 == ref_ids[0])
        if ok:
            exact_matches += 1
        print(f"  step {si}: top1={top1} vs ref={ref_ids[0]} ({'EXACT' if ok else 'DIFF'}) | top10_lp_cos={cos_lp:.6f}", flush=True)
        if si < len(ref_steps) - 1:
            lib.hydra7_forward_token(h, int(ref_ids[0]), pos, 1, p_logits)
            pos += 1

    print(f"  => PARITY: {exact_matches}/{len(ref_steps)} EXACT TOP-1 | Prefill ({len(prompt_toks)} tok) = {pre_s:.2f}s", flush=True)

    # 2. Realistic Generation Speed Test (Cold -> Warm -> Steady State!)
    print("\n[2] GENERATION BENCHMARK (48 tokens, Python linked list prompt)...", flush=True)
    lib.hydra7_reset_state(h)
    bench_prompt = "<|im_start|>user\nWrite a Python function to reverse a singly linked list iteratively.<|im_end|>\n<|im_start|>assistant\n"
    b_ids = np.array(tok.encode(bench_prompt, add_special_tokens=False).ids, dtype=np.int32)

    for run_idx in (1, 2):
        lib.hydra7_reset_state(h)
        lib.hydra7_reset_stats(h)
        t_p = time.perf_counter()
        lib.hydra7_prefill_tokens(h, b_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(b_ids), 0, p_logits)
        dt_pre = time.perf_counter() - t_p

        gen_ids = [int(np.argmax(logits))]
        cur_p = len(b_ids)
        t_d = time.perf_counter()
        for _ in range(47):
            lib.hydra7_forward_token(h, gen_ids[-1], cur_p, 1, p_logits)
            cur_p += 1
            nxt = int(np.argmax(logits))
            gen_ids.append(nxt)
            if nxt in (248044, 248046):
                break
        dt_dec = time.perf_counter() - t_d
        n_dec = max(1, len(gen_ids) - 1)
        tps = n_dec / max(dt_dec, 1e-6)
        lib.hydra7_get_stats(h, ctypes.byref(st))
        tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        rss = proc.memory_info().rss / (1024 ** 3)
        print(
            f"  [Run {run_idx}] TTFT={dt_pre:.2f}s | Decode={tps:.2f} tok/s ({len(gen_ids)} tok, {1000*dt_dec/n_dec:.1f} ms/tok) | "
            f"T1={100*st.tier1_vram_hits/tot:.1f}% T2={100*st.tier2_ram_hits/tot:.1f}% T3={100*st.tier3_nvme_misses/tot:.1f}% | "
            f"Promos={st.promotions} | GPU={st.gpu_ms/n_dec:.1f}ms CPU={st.cpu_ms/n_dec:.1f}ms NVMeW={st.nvme_wait_ms/n_dec:.1f}ms PLE={st.ple_ms/n_dec:.2f}ms | "
            f"VRAM={st.vram_bytes/1024**3:.2f} GiB RAM={rss:.2f} GiB",
            flush=True,
        )
        if run_idx == 2:
            print(f"  [Sample Output]: {tok.decode(gen_ids, skip_special_tokens=False)[:300]!r}", flush=True)

    hot_path = HYDRA_DIR / "qwen4_35b_hot.idx"
    lib.hydra7_save_hot_cache(h, str(hot_path).encode("utf-8"))
    print(f"  Saved hot cache -> {hot_path}", flush=True)
    lib.hydra7_free(h)


if __name__ == "__main__":
    main()
