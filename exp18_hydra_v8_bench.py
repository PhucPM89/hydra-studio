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

ROOT = Path(__file__).resolve().parent
DLL_V8_PATH = ROOT / "kernels" / "qwen4_moe_hydra_v8.dll"


def load_hydra8_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(DLL_V8_PATH))
    lib.hydra7_load.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.hydra7_load.restype = ctypes.c_void_p
    lib.hydra7_load_mtp.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_load_mtp.restype = ctypes.c_int
    lib.hydra7_free.argtypes = [ctypes.c_void_p]
    lib.hydra7_reset_state.argtypes = [ctypes.c_void_p]
    lib.hydra8_set_sparse_k.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hydra7_forward_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.hydra7_prefill_tokens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.hydra7_mtp_draft.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
    ]
    lib.hydra7_mtp_draft.restype = ctypes.c_int
    lib.hydra7_verify_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.hydra7_commit_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra7_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Hydra7Stats)]
    lib.hydra7_reset_stats.argtypes = [ctypes.c_void_p]
    lib.hydra7_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra7_save_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_save_hot_cache.restype = ctypes.c_int
    lib.hydra7_prewarm_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_prewarm_hot_cache.restype = ctypes.c_int
    return lib


def run_bench(lib, h, tok_ids: np.ndarray, n_gen: int, mtp_k: int, V: int):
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
    cur_pos = len(tok_ids)
    dr = np.empty(3, dtype=np.int32)
    vr = np.empty(4, dtype=np.int32)
    drafted = accepted = steps = 0
    draft_ms = 0.0

    t_d = time.perf_counter()
    while len(gen) < n_gen:
        steps += 1
        if mtp_k == 0:
            lib.hydra7_forward_token(h, cur_tok, cur_pos, 1, p0)
            cur_pos += 1
            cur_tok = int(np.argmax(lb[0]))
            gen.append(cur_tok)
            if cur_tok in (248044, 248046):
                break
        else:
            k_req = min(mtp_k, n_gen - len(gen))
            if k_req <= 0:
                break
            td0 = time.perf_counter()
            k_got = lib.hydra7_mtp_draft(h, cur_tok, cur_pos - 1, k_req, dr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
            draft_ms += (time.perf_counter() - td0) * 1000.0
            B = 1 + k_got
            vr[0] = cur_tok
            for j in range(k_got):
                vr[1 + j] = dr[j]
            lib.hydra7_verify_batch(h, vr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, cur_pos, pb)
            n_acc = 0
            emitted: List[int] = []
            for u in range(B):
                pred = int(np.argmax(lb[u]))
                emitted.append(pred)
                n_acc += 1
                if u < k_got:
                    drafted += 1
                    if pred == int(dr[u]):
                        accepted += 1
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
    dt = time.perf_counter() - t_d
    tps = max(1, len(gen) - 1) / max(dt, 1e-6)
    st = Hydra7Stats()
    lib.hydra7_get_stats(h, ctypes.byref(st))
    return gen, ttft, tps, dt, steps, drafted, accepted, draft_ms, st


def main() -> None:
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref = json.loads(REF_CACHE.read_text(encoding="utf-8"))
    lib = load_hydra8_lib()
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    proc = psutil.Process()
    V = 248320

    print("=========================================================================", flush=True)
    print("  HYDRA v8 — Sign8+VQ512 (4KB LUT) + 50% SPARSE W_down + UNIFIED 72% IN-MEM", flush=True)
    print("=========================================================================", flush=True)

    t0 = time.perf_counter()
    # WDDM-safe VRAM (~3.16G): Q4_0 Core freed +840 MiB -> T1 jumps from 760 -> 1740 experts in 4GB VRAM!
    # T1(1740) + T2(6400) = 8140 / 10240 experts = 79.5% OF 35B IN MEMORY!
    h = lib.hydra7_load(
        manifest["core_bin"].encode("utf-8"),
        manifest["experts_v8_bin"].encode("utf-8"),
        manifest["ple_gguf"].encode("utf-8"),
        2048,
        1780, 0,
        6200, 0,
        8,
    )
    assert h, "hydra7_load failed!"
    assert lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode("utf-8")) == 1
    hot_path = HYDRA_DIR / "qwen4_35b_hot.idx"
    prew = lib.hydra7_prewarm_hot_cache(h, str(hot_path).encode("utf-8"))
    lib.hydra7_set_prefetch(h, 0, 0)
    lib.hydra8_set_sparse_k(h, 256)
    print(f"Loaded + MTP-V8 + prewarmed {prew}/10240 experts ({100*prew/10240:.1f}%) in {time.perf_counter()-t0:.2f}s | RAM={proc.memory_info().rss/1024**3:.2f} GiB", flush=True)

    # 1. Parity Check vs llama-server.exe AD-Q4_K_M!
    print("\n[1] 40-LAYER PARITY CHECK vs llama-server.exe AD-Q4_K_M...", flush=True)
    p_toks = np.array(ref["tokens"], dtype=np.int32)
    ref_steps = ref["completion_probabilities"]
    logits = np.empty(V, dtype=np.float32)
    pl = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    for sk in (512, 256, 192):
        lib.hydra8_set_sparse_k(h, sk)
        lib.hydra7_reset_state(h)
        t_pre = time.perf_counter()
        lib.hydra7_prefill_tokens(h, p_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_toks), 0, pl)
        pre_s = time.perf_counter() - t_pre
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
        print(f"  [sparse_k={sk:3d}/512] Parity={exact}/4 EXACT | cos={np.mean(cos_l):.5f} | preds={preds} | prefill={pre_s:.2f}s", flush=True)

    # 2. Speed Benchmark on Code Prompt (64 tokens, sparse_k=256)
    lib.hydra8_set_sparse_k(h, 256)
    code_prompt = "<|im_start|>user\nWrite a Python function to reverse a singly linked list iteratively.<|im_end|>\n<|im_start|>assistant\n"
    c_ids = np.array(tok.encode(code_prompt, add_special_tokens=False).ids, dtype=np.int32)
    print("\n[2] CODE BENCHMARK (64 tok, sparse_k=256) — MTP-0 vs MTP-1 vs MTP-2 vs MTP-3...", flush=True)
    for k in (0, 1, 2, 3):
        gen, ttft, tps, dt, steps, dr, ac, dms, st = run_bench(lib, h, c_ids, 64, k, V)
        tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        print(
            f"  [MTP-{k} B={k+1}] TTFT={ttft:.2f}s | Decode={tps:6.2f} tok/s | acc={ac:2d}/{dr:2d} ({100*ac/max(1,dr):5.1f}%) {(len(gen)-1)/steps:.2f}t/s | "
            f"GPU={st.gpu_ms/steps:4.1f} CPU={st.cpu_ms/steps:4.1f} NVMe={st.nvme_wait_ms/steps:4.1f} Dr={dms/steps:4.1f} | "
            f"T1={100*st.tier1_vram_hits/tot:4.1f}% T2={100*st.tier2_ram_hits/tot:4.1f}% T3={100*st.tier3_nvme_misses/tot:4.1f}% | "
            f"VRAM={st.vram_bytes/1024**3:.2f}G RAM={proc.memory_info().rss/1024**3:.2f}G",
            flush=True,
        )

    # 3. Real-World 256-Token Bilingual Vietnamese + Python Benchmark (was 6.26 tok/s in v7.3!)
    vn_prompt = "<|im_start|>user\nGiải thích ngắn gọn thuật toán QuickSort bằng tiếng Việt và viết code Python mẫu.<|im_end|>\n<|im_start|>assistant\n"
    v_ids = np.array(tok.encode(vn_prompt, add_special_tokens=False).ids, dtype=np.int32)
    print("\n[3] 256-TOKEN VIETNAMESE + PYTHON BENCHMARK (was 6.26 tok/s, T3=20.2% in v7.3!)...", flush=True)
    for k in (1, 2, 3):
        gen, ttft, tps, dt, steps, dr, ac, dms, st = run_bench(lib, h, v_ids, 256, k, V)
        tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        print(
            f"  [VN MTP-{k} B={k+1}] TTFT={ttft:.2f}s | Decode={tps:6.2f} tok/s | acc={ac:3d}/{dr:3d} ({100*ac/max(1,dr):5.1f}%) {(len(gen)-1)/steps:.2f}t/s | "
            f"GPU={st.gpu_ms/steps:4.1f} CPU={st.cpu_ms/steps:4.1f} NVMe={st.nvme_wait_ms/steps:4.1f} Dr={dms/steps:4.1f} | "
            f"T1={100*st.tier1_vram_hits/tot:4.1f}% T2={100*st.tier2_ram_hits/tot:4.1f}% T3={100*st.tier3_nvme_misses/tot:4.1f}% | "
            f"VRAM={st.vram_bytes/1024**3:.2f}G RAM={proc.memory_info().rss/1024**3:.2f}G",
            flush=True,
        )
        if k == 2:
            print(f"\n[VN Output preview]:\n{tok.decode(gen, skip_special_tokens=False)[:500]}\n", flush=True)

    lib.hydra7_save_hot_cache(h, str(hot_path).encode("utf-8"))
    lib.hydra7_free(h)


if __name__ == "__main__":
    main()
