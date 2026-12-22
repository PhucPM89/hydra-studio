from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import psutil
from tokenizers import Tokenizer

from exp14_hydra_v7_verify import HYDRA_DIR, REF_CACHE, Hydra7Stats
from exp18_hydra_v8_bench import load_hydra8_lib


def suffix_ngram_draft(history: List[int], max_k: int = 3, min_gram: int = 3) -> List[int]:
    n = len(history)
    if n < min_gram + 1:
        return []
    # Scan backwards for longest matching suffix (4-gram preferred, else 3-gram)
    for g in (4, 3):
        if g < min_gram or n < g + 1:
            continue
        pat = history[n - g : n]
        # Search most recent occurrence before n - g
        limit = max(0, n - 512)
        for i in range(n - g - 1, limit - 1, -1):
            if history[i : i + g] == pat:
                end = min(n - 1, i + g + max_k)
                out = history[i + g : end]
                if out:
                    return out
    return []


def run_hybrid_bench(
    lib, h, tok_ids: np.ndarray, n_gen: int, mtp_k: int, V: int, use_ngram: bool = False
):
    lb = np.empty((4, V), dtype=np.float32)
    p0 = lb[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    pb = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    lib.hydra7_reset_state(h)
    lib.hydra7_reset_stats(h)
    t_p = time.perf_counter()
    lib.hydra7_prefill_tokens(h, tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(tok_ids), 0, p0)
    ttft = time.perf_counter() - t_p

    cur_tok = int(np.argmax(lb[0]))
    gen: List[int] = [cur_tok]
    hist: List[int] = [int(x) for x in tok_ids] + [cur_tok]
    cur_pos = len(tok_ids)
    dr = np.empty(3, dtype=np.int32)
    vr = np.empty(4, dtype=np.int32)
    drafted = accepted = steps = ng_hits = 0
    draft_ms = 0.0

    t_d = time.perf_counter()
    while len(gen) < n_gen:
        steps += 1
        k_lim = min(3, n_gen - len(gen))
        if mtp_k == 0 and not use_ngram:
            lib.hydra7_forward_token(h, cur_tok, cur_pos, 1, p0)
            cur_pos += 1
            cur_tok = int(np.argmax(lb[0]))
            gen.append(cur_tok)
            hist.append(cur_tok)
            if cur_tok in (248044, 248046):
                break
        else:
            drafts: List[int] = []
            if use_ngram:
                drafts = suffix_ngram_draft(hist, max_k=k_lim, min_gram=3)
                if drafts:
                    ng_hits += 1
            if not drafts and mtp_k > 0:
                k_req = min(mtp_k, k_lim)
                td0 = time.perf_counter()
                k_got = lib.hydra7_mtp_draft(h, cur_tok, cur_pos - 1, k_req, dr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
                draft_ms += (time.perf_counter() - td0) * 1000.0
                drafts = [int(dr[j]) for j in range(k_got)]
                # Free N-gram extension after MTP draft!
                if use_ngram and len(drafts) < k_lim:
                    ext = suffix_ngram_draft(hist + drafts, max_k=k_lim - len(drafts), min_gram=3)
                    if ext:
                        drafts.extend(ext)
                        ng_hits += 1

            k_got = len(drafts)
            B = 1 + k_got
            vr[0] = cur_tok
            for j in range(k_got):
                vr[1 + j] = drafts[j]
            lib.hydra7_verify_batch(h, vr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, cur_pos, pb)
            n_acc = 0
            emitted: List[int] = []
            for u in range(B):
                pred = int(np.argmax(lb[u]))
                emitted.append(pred)
                n_acc += 1
                if u < k_got:
                    drafted += 1
                    if pred == drafts[u]:
                        accepted += 1
                    else:
                        break
            lib.hydra7_commit_batch(h, n_acc, cur_pos)
            cur_pos += n_acc
            stopped = False
            for t in emitted:
                gen.append(t)
                hist.append(t)
                cur_tok = t
                if t in (248044, 248046) or len(gen) >= n_gen:
                    stopped = True
                    break
            if stopped:
                break
    dt = time.perf_counter() - t_d
    tps = max(1, len(gen) - 1) / max(dt, 1e-6)
    st = Hydra7Stats()
    lib.hydra7_get_stats(h, ctypes.byref(st))
    return gen, ttft, tps, dt, steps, drafted, accepted, draft_ms, ng_hits, st


def main() -> None:
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref = json.loads(REF_CACHE.read_text(encoding="utf-8"))
    lib = load_hydra8_lib()
    lib.hydra8_set_tail_thresh.argtypes = [ctypes.c_void_p, ctypes.c_float]
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    proc = psutil.Process()
    V = 248320

    print("=============================================================================", flush=True)
    print("  HYDRA v9.5 — Q4 LM-Head (T1=1960) + Tier-Aware Tail Pruning + Hybrid Ngram", flush=True)
    print("=============================================================================", flush=True)

    t0 = time.perf_counter()
    # Zero-WDDM-spill VRAM (3.08G) + Zero-Trim RAM (4.3G): T1=1960 + T2=4500 = 6460 experts!
    h = lib.hydra7_load(
        manifest["core_bin"].encode("utf-8"),
        manifest["experts_v8_bin"].encode("utf-8"),
        manifest["ple_gguf"].encode("utf-8"),
        2048,
        1960, 0,
        4500, 0,
        8,
    )
    assert h, "hydra7_load failed!"
    assert lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode("utf-8")) == 1
    hot_path = HYDRA_DIR / "qwen4_35b_hot.idx"
    prew = lib.hydra7_prewarm_hot_cache(h, str(hot_path).encode("utf-8"))
    lib.hydra7_set_prefetch(h, 0, 0)
    lib.hydra8_set_sparse_k(h, 256)
    print(f"Loaded + prewarmed {prew}/10240 experts in {time.perf_counter()-t0:.2f}s | RAM={proc.memory_info().rss/1024**3:.2f} GiB", flush=True)

    # 1. Parity Gate across tail_thresh = 0.00, 0.09, 0.11, 0.13
    print("\n[1] 40-LAYER PARITY GATE (Q4 LM-Head + Tier-Aware Entropy-Gated Tail Pruning)...", flush=True)
    p_toks = np.array(ref["tokens"], dtype=np.int32)
    ref_steps = ref["completion_probabilities"]
    logits = np.empty(V, dtype=np.float32)
    pl = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    for th in (0.00, 0.09, 0.11, 0.13):
        lib.hydra8_set_tail_thresh(h, th)
        lib.hydra7_reset_state(h)
        lib.hydra7_prefill_tokens(h, p_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_toks), 0, pl)
        pos = len(p_toks)
        exact = 0
        preds = []
        cos_l = []
        for si, sp in enumerate(ref_steps):
            t1 = int(np.argmax(logits))
            preds.append(t1)
            if t1 == sp["id"]:
                exact += 1
            lse = float(np.max(logits) + np.log(np.sum(np.exp(logits - np.max(logits)))))
            r_list = sp.get("top_logprobs", sp.get("probs", []))[:10]
            r_lp = np.array([x["logprob"] for x in r_list], dtype=np.float64)
            o_lp = np.array([float(logits[x["id"]]) - lse for x in r_list], dtype=np.float64)
            cos_l.append(float(np.dot(r_lp, o_lp) / (np.linalg.norm(r_lp) * np.linalg.norm(o_lp) + 1e-12)))
            if si < len(ref_steps) - 1:
                lib.hydra7_forward_token(h, int(sp["id"]), pos, 1, pl)
                pos += 1
        print(f"  [tail_thresh={th:.2f}] Parity={exact}/4 EXACT | cos={np.mean(cos_l):.5f} | preds={preds}", flush=True)

    # 2. Code Benchmark (128 tokens) across tail_thresh & Hybrid Suffix-Ngram + MTP
    code_prompt = "<|im_start|>user\nWrite a Python function to reverse a singly linked list iteratively and recursively with type hints and unit tests.<|im_end|>\n<|im_start|>assistant\n"
    c_ids = np.array(tok.encode(code_prompt, add_special_tokens=False).ids, dtype=np.int32)
    print("\n[2] CODE BENCHMARK (128 tok) — Tail-Thresh x (MTP-0, MTP-1, MTP-2, Hybrid Ngram+MTP)...", flush=True)
    for th in (0.00, 0.11, 0.13):
        lib.hydra8_set_tail_thresh(h, th)
        for label, mk, ng in [("MTP-0", 0, False), ("MTP-1", 1, False), ("MTP-2", 2, False), ("NG+MTP1", 1, True), ("NG+MTP2", 2, True)]:
            gen, ttft, tps, dt, steps, dr, ac, dms, ngh, st = run_hybrid_bench(lib, h, c_ids, 128, mk, V, use_ngram=ng)
            tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
            print(
                f"  [th={th:.2f} {label:7s}] Decode={tps:6.2f} tok/s | acc={ac:3d}/{dr:3d} ({100*ac/max(1,dr):5.1f}%) {(len(gen)-1)/steps:.2f}t/s ng={ngh:2d} | "
                f"GPU={st.gpu_ms/steps:4.1f} CPU={st.cpu_ms/steps:4.1f} NVMe={st.nvme_wait_ms/steps:4.1f} Dr={dms/steps:4.1f} | "
                f"T1={100*st.tier1_vram_hits/tot:4.1f}% T2={100*st.tier2_ram_hits/tot:4.1f}% T3={100*st.tier3_nvme_misses/tot:3.1f}% | "
                f"VRAM={st.vram_bytes/1024**3:.2f}G RAM={proc.memory_info().rss/1024**3:.2f}G",
                flush=True,
            )

    # 3. 256-Token Bilingual Vietnamese + Python Benchmark
    vn_prompt = "<|im_start|>user\nGiải thích ngắn gọn thuật toán QuickSort bằng tiếng Việt và viết code Python mẫu.<|im_end|>\n<|im_start|>assistant\n"
    v_ids = np.array(tok.encode(vn_prompt, add_special_tokens=False).ids, dtype=np.int32)
    print("\n[3] 256-TOKEN VIETNAMESE + PYTHON BENCHMARK...", flush=True)
    for th in (0.00, 0.11, 0.13):
        lib.hydra8_set_tail_thresh(h, th)
        for label, mk, ng in [("MTP-1", 1, False), ("NG+MTP1", 1, True), ("NG+MTP2", 2, True)]:
            gen, ttft, tps, dt, steps, dr, ac, dms, ngh, st = run_hybrid_bench(lib, h, v_ids, 256, mk, V, use_ngram=ng)
            tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
            print(
                f"  [VN th={th:.2f} {label:7s}] TTFT={ttft:.2f}s | Decode={tps:6.2f} tok/s | acc={ac:3d}/{dr:3d} ({100*ac/max(1,dr):5.1f}%) {(len(gen)-1)/steps:.2f}t/s ng={ngh:2d} | "
                f"GPU={st.gpu_ms/steps:4.1f} CPU={st.cpu_ms/steps:4.1f} NVMe={st.nvme_wait_ms/steps:4.1f} Dr={dms/steps:4.1f} | "
                f"T1={100*st.tier1_vram_hits/tot:4.1f}% T2={100*st.tier2_ram_hits/tot:4.1f}% T3={100*st.tier3_nvme_misses/tot:3.1f}% | "
                f"RAM={proc.memory_info().rss/1024**3:.2f}G",
                flush=True,
            )
            if th == 0.11 and label == "NG+MTP1":
                print(f"\n[VN th=0.11 preview]:\n{tok.decode(gen, skip_special_tokens=False)[:480]}\n", flush=True)

    lib.hydra7_save_hot_cache(h, str(hot_path).encode("utf-8"))
    lib.hydra7_free(h)


if __name__ == "__main__":
    main()
