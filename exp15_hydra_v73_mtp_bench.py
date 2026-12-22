from __future__ import annotations

import ctypes
import json
import math
import time
from pathlib import Path
from typing import List

import numpy as np
import psutil
from tokenizers import Tokenizer

from exp14_hydra_v7_verify import DLL_PATH, HYDRA_DIR, REF_CACHE, Hydra7Stats, load_hydra7_lib


def load_hydra73_lib():
    lib = load_hydra7_lib()
    lib.hydra7_load_mtp.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_load_mtp.restype = ctypes.c_int
    lib.hydra7_mtp_draft.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
    ]
    lib.hydra7_mtp_draft.restype = ctypes.c_int
    lib.hydra7_verify_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.hydra7_commit_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    return lib


def run_greedy_decode(lib, h, tok_ids: np.ndarray, n_gen: int, mtp_k: int, V: int):
    logits_batch = np.empty((4, V), dtype=np.float32)
    p_l0 = logits_batch[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    p_lb = logits_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    lib.hydra7_reset_state(h)
    lib.hydra7_reset_stats(h)

    t_p = time.perf_counter()
    lib.hydra7_prefill_tokens(h, tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(tok_ids), 0, p_l0)
    ttft = time.perf_counter() - t_p

    cur_tok = int(np.argmax(logits_batch[0]))
    gen: List[int] = [cur_tok]
    cur_pos = len(tok_ids)

    drafts_arr = np.empty(3, dtype=np.int32)
    verify_arr = np.empty(4, dtype=np.int32)
    drafted_tot = 0
    accepted_tot = 0
    steps = 0
    draft_ms = 0.0

    t_d = time.perf_counter()
    while len(gen) < n_gen:
        steps += 1
        if mtp_k == 0:
            lib.hydra7_forward_token(h, cur_tok, cur_pos, 1, p_l0)
            cur_pos += 1
            cur_tok = int(np.argmax(logits_batch[0]))
            gen.append(cur_tok)
            if cur_tok in (248044, 248046):
                break
        else:
            k_req = min(mtp_k, n_gen - len(gen))
            if k_req <= 0:
                break
            td0 = time.perf_counter()
            k_got = lib.hydra7_mtp_draft(
                h, cur_tok, cur_pos - 1, k_req, drafts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            )
            draft_ms += (time.perf_counter() - td0) * 1000.0

            B = 1 + k_got
            verify_arr[0] = cur_tok
            for j in range(k_got):
                verify_arr[1 + j] = drafts_arr[j]

            lib.hydra7_verify_batch(
                h, verify_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, cur_pos, p_lb
            )

            # Exact greedy speculative verification
            n_acc = 0
            emitted: List[int] = []
            for u in range(B):
                pred = int(np.argmax(logits_batch[u]))
                emitted.append(pred)
                n_acc += 1
                if u < k_got:
                    drafted_tot += 1
                    if pred == int(drafts_arr[u]):
                        accepted_tot += 1
                    else:
                        break
            lib.hydra7_commit_batch(h, n_acc, cur_pos)
            cur_pos += n_acc
            stopped = False
            for t in emitted:
                gen.append(t)
                cur_tok = t
                if t in (248044, 248046) or len(gen) >= n_gen:
                    stopped = True
                    break
            if stopped:
                break

    dt_dec = time.perf_counter() - t_d
    n_dec = max(1, len(gen) - 1)
    tps = n_dec / max(dt_dec, 1e-6)
    st = Hydra7Stats()
    lib.hydra7_get_stats(h, ctypes.byref(st))
    return gen, ttft, tps, dt_dec, steps, drafted_tot, accepted_tot, draft_ms, st


def main():
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref = json.loads(REF_CACHE.read_text(encoding="utf-8"))
    lib = load_hydra73_lib()
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    proc = psutil.Process()

    print("=========================================================================", flush=True)
    print("  HYDRA v7.3 — MTP blk.40 + BATCHED VERIFY (B<=4) BIT-EXACT BENCHMARK", flush=True)
    print("=========================================================================", flush=True)

    t0 = time.perf_counter()
    # WDDM-safe VRAM (~3.14 GiB) + Windows-trim-safe RAM (~6.35 GiB RSS including 0.8 GiB MTP!)
    # T1: 240 Pool A + 80 Pool B = 320 slots (~0.60 GiB), T2: 2100 + 660 = 2760 RAM slots
    h = lib.hydra7_load(
        manifest["core_bin"].encode("utf-8"),
        manifest["experts_bin"].encode("utf-8"),
        manifest["ple_gguf"].encode("utf-8"),
        2048,
        240, 80,
        2100, 660,
        8,
    )
    assert h, "hydra7_load failed!"
    ok_mtp = lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode("utf-8"))
    assert ok_mtp == 1, "hydra7_load_mtp failed!"
    hot_path = HYDRA_DIR / "qwen4_35b_hot.idx"
    prew = lib.hydra7_prewarm_hot_cache(h, str(hot_path).encode("utf-8")) if hot_path.exists() else 0
    lib.hydra7_set_prefetch(h, 4, 2)
    print(f"Loaded + MTP + prewarmed {prew} experts in {time.perf_counter()-t0:.2f}s | RAM={proc.memory_info().rss/1024**3:.2f} GiB", flush=True)

    V = 248320
    # 1. Batched Prefill Parity Check vs llama-server.exe
    print("\n[1] BATCHED PREFILL (B=4) PARITY CHECK vs llama-server.exe...", flush=True)
    p_toks = np.array(ref["tokens"], dtype=np.int32)
    ref_steps = ref["completion_probabilities"]
    logits = np.empty(V, dtype=np.float32)
    p_l = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    t_pre = time.perf_counter()
    lib.hydra7_prefill_tokens(h, p_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_toks), 0, p_l)
    pre_s = time.perf_counter() - t_pre
    pos = len(p_toks)
    exact_n = 0
    for si, sp in enumerate(ref_steps):
        top1 = int(np.argmax(logits))
        ref_id = sp["id"]
        if top1 == ref_id:
            exact_n += 1
        print(f"  step {si}: top1={top1} vs ref={ref_id} ({'EXACT' if top1==ref_id else 'DIFF'})", flush=True)
        if si < len(ref_steps) - 1:
            lib.hydra7_forward_token(h, int(ref_id), pos, 1, p_l)
            pos += 1
    print(f"  => PARITY: {exact_n}/{len(ref_steps)} EXACT | Batched Prefill ({len(p_toks)} tok) = {pre_s:.2f}s", flush=True)

    # 2. BIT-EXACT Speculative Benchmark: B=1 vs MTP-1 (B=2) vs MTP-2 (B=3) vs MTP-3 (B=4)
    bench_prompt = "<|im_start|>user\nWrite a Python function to reverse a singly linked list iteratively.<|im_end|>\n<|im_start|>assistant\n"
    b_ids = np.array(tok.encode(bench_prompt, add_special_tokens=False).ids, dtype=np.int32)
    N_GEN = 64

    print(f"\n[2] BIT-EXACT DECODE BENCHMARK ({N_GEN} tokens) — B=1 vs MTP-1 vs MTP-2 vs MTP-3...", flush=True)
    # Warmup cache once on MTP-1 so all modes compete on steady-state warm cache!
    run_greedy_decode(lib, h, b_ids, 32, 1, V)

    base_gen = None
    for mtp_k in (0, 1, 2, 3):
        gen, ttft, tps, dt_dec, steps, drafted, acc, draft_ms, st = run_greedy_decode(lib, h, b_ids, N_GEN, mtp_k, V)
        if mtp_k == 0:
            base_gen = gen
            match_str = "BASELINE"
        else:
            m = sum(1 for a, b in zip(base_gen, gen) if a == b)
            match_str = f"BIT-EXACT ({m}/{len(base_gen)})" if gen[:len(base_gen)] == base_gen else f"DIFF ({m}/{len(base_gen)})"
        tot_h = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        acc_pct = (100.0 * acc / max(1, drafted)) if drafted > 0 else 0.0
        tok_per_step = (len(gen) - 1) / max(1, steps)
        rss = proc.memory_info().rss / (1024 ** 3)
        print(
            f"  [MTP-{mtp_k} B={mtp_k+1}] TTFT={ttft:.2f}s | Decode={tps:6.2f} tok/s | {match_str:18s} | "
            f"acc={acc}/{drafted} ({acc_pct:5.1f}%) tok/step={tok_per_step:.2f} | "
            f"GPU={st.gpu_ms/steps:4.1f} CPU={st.cpu_ms/steps:5.1f} NVMe={st.nvme_wait_ms/steps:5.1f} Draft={draft_ms/steps:4.1f} | "
            f"T1={100*st.tier1_vram_hits/tot_h:.1f}% T2={100*st.tier2_ram_hits/tot_h:.1f}% T3={100*st.tier3_nvme_misses/tot_h:.1f}% | "
            f"VRAM={st.vram_bytes/1024**3:.2f}G RAM={rss:.2f}G",
            flush=True,
        )

    print(f"\n[Output preview]: {tok.decode(base_gen, skip_special_tokens=False)[:350]!r}", flush=True)
    lib.hydra7_save_hot_cache(h, str(hot_path).encode("utf-8"))
    lib.hydra7_free(h)


if __name__ == "__main__":
    main()
