from __future__ import annotations

import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
from tokenizers import Tokenizer

from chat_30b import EOS_IDS, HYDRA_DIR, VOCAB_SIZE, Hydra7Stats, load_hydra_dll, suffix_ngram_draft
from exp25_public_bench import CODING_TASKS, extract_python_code, generate_answer, measure_ppl, run_code_test

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "benchmarks" / "exp26_v12_bench.json"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    lib = load_hydra_dll("v8")
    exp_v12 = manifest["experts_v12_bin"]
    assert Path(exp_v12).exists(), f"Missing {exp_v12}"

    print("===========================================================================", flush=True)
    print("  HYDRA v12 (3.25 bpw = VQ512 + 1-Bit Residual Sign) PARITY & BENCHMARK", flush=True)
    print("===========================================================================", flush=True)

    # 1. Shift-Left GPU vs CPU Kernel Parity Check (vram=0 CPU-only vs vram=1250 GPU+CPU!)
    probe_txt = "<|im_start|>user\nWrite a Python function to reverse a linked list.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    probe_ids = np.array(tok.encode(probe_txt, add_special_tokens=False).ids, dtype=np.int32)
    l_cpu = np.empty(VOCAB_SIZE, dtype=np.float32)
    l_gpu = np.empty(VOCAB_SIZE, dtype=np.float32)

    h_cpu = lib.hydra7_load(manifest["core_bin"].encode(), exp_v12.encode(), manifest["ple_gguf"].encode(), 2048, 0, 0, 1200, 0, 8)
    assert h_cpu
    lib.hydra8_set_sparse_k(h_cpu, 512)
    lib.hydra8_set_tail_thresh(h_cpu, 0.0)
    lib.hydra7_prefill_tokens(h_cpu, probe_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(probe_ids), 0, l_cpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    lib.hydra7_free(h_cpu)

    # Now load full HYDRA v12 (8192 FP16-KV ctx, T1=1250 -> ~3.09 GiB VRAM exact!)
    proc = psutil.Process()
    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    ram_slots = int(max(1.2, min(4.2, avail_gb - 1.8)) * (1024 ** 3) / 1277952)
    t0 = time.perf_counter()
    h = lib.hydra7_load(manifest["core_bin"].encode(), exp_v12.encode(), manifest["ple_gguf"].encode(), 8192, 1250, 0, ram_slots, 0, 8)
    assert h and lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode()) == 1
    lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / "qwen4_35b_hot.idx").encode())
    lib.hydra8_set_sparse_k(h, 512)
    lib.hydra8_set_tail_thresh(h, 0.0)
    load_s = time.perf_counter() - t0

    lib.hydra7_prefill_tokens(h, probe_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(probe_ids), 0, l_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    parity_cos = cos_sim(l_cpu, l_gpu)
    top1_match = (int(np.argmax(l_cpu)) == int(np.argmax(l_gpu)))
    print(f"  [PARITY k=512] GPU OpenCL vs CPU AVX2 BlockV12: cos={parity_cos:.6f} | top1_match={top1_match} (cpu={int(np.argmax(l_cpu))}, gpu={int(np.argmax(l_gpu))})", flush=True)
    assert parity_cos > 0.960, f"GPU/CPU BlockV12 parity mismatch: cos={parity_cos}"
    lib.hydra8_set_sparse_k(h, 256)

    # 2. Exact Held-out Perplexity (identical 235 tokens as exp25!)
    ppl_sp50, ppl_dt, n_pred = measure_ppl(lib, h, tok)
    ram_gb = proc.memory_info().rss / (1024 ** 3)
    print(f"  [PPL k=256 Sparse50] {ppl_sp50:.4f} over {n_pred} tok ({ppl_dt:.1f}s) | RAM={ram_gb:.2f} GiB", flush=True)

    # Also measure dense k=512 PPL for exact ablation!
    lib.hydra8_set_sparse_k(h, 512)
    ppl_dense, ppl_dt_d, _ = measure_ppl(lib, h, tok)
    print(f"  [PPL k=512 Dense   ] {ppl_dense:.4f} over {n_pred} tok ({ppl_dt_d:.1f}s)", flush=True)
    lib.hydra8_set_sparse_k(h, 256)

    # 3. 6 Self-Verifying Python Coding Tasks (420 tok max_new, th=0.0)
    lib.hydra7_reset_stats(h)
    passed = 0
    tps_list = []
    task_rows = []
    for task in CODING_TASKS:
        ans, ttft, tps, ntok = generate_answer(lib, h, tok, task["prompt"], use_mtp=True, max_new=420)
        code = extract_python_code(ans)
        ok, err = run_code_test(code, task["test"])
        passed += int(ok)
        tps_list.append(tps)
        task_rows.append({"id": task["id"], "pass": ok, "tps": round(tps, 2), "ttft_s": round(ttft, 2), "tokens": ntok, "err": "" if ok else err})
        print(f"  [{task['id']}] {'PASS' if ok else 'FAIL'} | {tps:5.2f} tok/s | TTFT={ttft:.2f}s | {ntok} tok", flush=True)

    st = Hydra7Stats()
    lib.hydra7_get_stats(h, ctypes.byref(st))
    tot_h = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
    avg_tps = float(np.mean(tps_list))
    out = {
        "name": "HYDRA v12 (VQ512+Res1b 3.25 bpw + Sp50, th=0.0, 8K ctx)",
        "parity_gpu_vs_cpu_cos": round(parity_cos, 6),
        "parity_top1_match": top1_match,
        "load_s": round(load_s, 2),
        "vram_gib": round(st.vram_bytes / (1024 ** 3), 2),
        "ram_gib": round(ram_gb, 2),
        "t1_slots": 1250,
        "t2_slots": ram_slots,
        "ppl_sp50": round(ppl_sp50, 4),
        "ppl_dense": round(ppl_dense, 4),
        "coding_pass": f"{passed}/{len(CODING_TASKS)}",
        "avg_decode_tps": round(avg_tps, 2),
        "t1_pct": round(100.0 * st.tier1_vram_hits / tot_h, 1),
        "t2_pct": round(100.0 * st.tier2_ram_hits / tot_h, 1),
        "t3_pct": round(100.0 * st.tier3_nvme_misses / tot_h, 1),
        "tasks": task_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n===========================================================================", flush=True)
    print(f"  HYDRA v12 SUMMARY: PPL={ppl_sp50:.4f} (dense={ppl_dense:.4f}) | Code={passed}/{len(CODING_TASKS)} | {avg_tps:.2f} tok/s | VRAM={out['vram_gib']}G | RAM={ram_gb:.2f}G", flush=True)
    print(f"  Cache Hit: T1={out['t1_pct']}% | T2={out['t2_pct']}% | T3={out['t3_pct']}% | Saved -> {OUT_JSON}", flush=True)
    print("===========================================================================", flush=True)
    lib.hydra7_free(h)


if __name__ == "__main__":
    main()
