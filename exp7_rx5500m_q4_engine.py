from __future__ import annotations

import ctypes
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
from transformers import AutoTokenizer

from eval_corpus import EVAL_SAMPLES, GEN_PROMPTS
from exp4a_real_qwen_engine import (
    BIN_Q4,
    DLL_PATH as CPU_DLL_PATH,
    LOCAL_MODEL_DIR,
    MODEL_ID,
    PRUNED_IDS_PATH,
    load_engine_lib as load_cpu_lib,
)

ROOT = Path(__file__).resolve().parent
GPU_CPP_PATH = ROOT / "kernels" / "qwen_opencl_gpu.cpp"
GPU_DLL_PATH = ROOT / "kernels" / "qwen_opencl_gpu.dll"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"


def compile_gpu_dll():
    cmd = f'call "{VCVARS}" >nul && cl /O2 /EHsc /std:c++17 /LD "{GPU_CPP_PATH}" /Fe:"{GPU_DLL_PATH}"'
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{proc.stdout}\n{proc.stderr}")


def load_gpu_lib():
    lib = ctypes.CDLL(str(GPU_DLL_PATH))
    lib.qwen_gpu_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen_gpu_load.restype = ctypes.c_void_p
    lib.qwen_gpu_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.qwen_gpu_vram_bytes.restype = ctypes.c_uint64
    lib.qwen_gpu_free.argtypes = [ctypes.c_void_p]
    lib.qwen_gpu_free.restype = None
    lib.qwen_gpu_forward_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.qwen_gpu_forward_token.restype = None
    lib.qwen_gpu_forward_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.qwen_gpu_forward_greedy.restype = ctypes.c_int
    lib.qwen_gpu_prefill_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.qwen_gpu_prefill_tokens.restype = None
    return lib


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    z = x - m
    return z - math.log(float(np.sum(np.exp(z))))


def main():
    print("=============================================================================")
    print("  EXP 7 — REAL END-TO-END AMD RX 5500M OpenCL Q4_0 ENGINE vs CPU AVX2")
    print("=============================================================================", flush=True)

    compile_gpu_dll()
    gpu_lib = load_gpu_lib()
    cpu_lib = load_cpu_lib(CPU_DLL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
    keep_ids = np.load(PRUNED_IDS_PATH)
    V_pruned = len(keep_ids)
    id_to_pruned = {int(tid): idx for idx, tid in enumerate(keep_ids)}

    t0 = time.perf_counter()
    h_gpu = gpu_lib.qwen_gpu_load(str(BIN_Q4).encode("utf-8"), 2048)
    assert h_gpu, "Failed to load GPU engine"
    gpu_load_s = time.perf_counter() - t0
    vram_mb = gpu_lib.qwen_gpu_vram_bytes(h_gpu) / (1024 * 1024)
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    print(f"  [RX 5500M Loaded] {gpu_load_s:.2f}s | VRAM = {vram_mb:.1f} MB | Host RAM RSS = {rss_mb:.1f} MB", flush=True)

    logits_gpu = np.empty(V_pruned, dtype=np.float32)
    logits_cpu = np.empty(V_pruned, dtype=np.float32)
    p_gpu = logits_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    p_cpu = logits_cpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    h_cpu = cpu_lib.qwen_engine_load(str(BIN_Q4).encode("utf-8"), 2048)
    test_ids = np.array(tokenizer.encode(GEN_PROMPTS[0]["prompt"], add_special_tokens=False), dtype=np.int32)
    cpu_lib.qwen_engine_prefill_tokens(h_cpu, test_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(test_ids), 0, p_cpu)
    gpu_lib.qwen_gpu_prefill_tokens(h_gpu, test_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(test_ids), 0, p_gpu)
    max_diff = float(np.max(np.abs(logits_gpu - logits_cpu)))
    cos_sim = float(np.dot(logits_gpu, logits_cpu) / (np.linalg.norm(logits_gpu) * np.linalg.norm(logits_cpu) + 1e-12))
    top1_same = int(np.argmax(logits_gpu)) == int(np.argmax(logits_cpu))
    print(f"  [Parity vs CPU AVX2] max_diff = {max_diff:.4f} | cos_sim = {cos_sim:.6f} | top1_match = {top1_same}", flush=True)
    cpu_lib.qwen_engine_free(h_cpu)

    total_nll = 0.0
    total_toks = 0
    per_sample_ppl = {}
    for sample in EVAL_SAMPLES:
        ids = tokenizer.encode(sample["text"], add_special_tokens=False)
        s_nll = 0.0
        s_cnt = 0
        for pos in range(len(ids) - 1):
            gpu_lib.qwen_gpu_forward_token(h_gpu, int(ids[pos]), pos, 1, p_gpu)
            tgt = id_to_pruned.get(int(ids[pos + 1]), -1)
            if tgt >= 0:
                lsm = log_softmax_np(logits_gpu)
                s_nll -= float(lsm[tgt])
                s_cnt += 1
        per_sample_ppl[sample["id"]] = math.exp(s_nll / max(1, s_cnt))
        total_nll += s_nll
        total_toks += s_cnt
    overall_ppl = math.exp(total_nll / max(1, total_toks))
    print(f"  [Real PPL on eval_corpus.py] Overall = {overall_ppl:.3f} | {json.dumps({k: round(v, 2) for k, v in per_sample_ppl.items()})}", flush=True)

    p_short = np.array(tokenizer.encode(GEN_PROMPTS[0]["prompt"], add_special_tokens=False), dtype=np.int32)
    t_s = time.perf_counter()
    gpu_lib.qwen_gpu_prefill_tokens(h_gpu, p_short.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_short), 0, p_gpu)
    ttft_short = time.perf_counter() - t_s

    long_text = EVAL_SAMPLES[0]["text"]
    p_long = np.array(tokenizer.encode(long_text, add_special_tokens=False), dtype=np.int32)
    t_l = time.perf_counter()
    gpu_lib.qwen_gpu_prefill_tokens(h_gpu, p_long.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(p_long), 0, p_gpu)
    ttft_long = time.perf_counter() - t_l

    prompt_code = GEN_PROMPTS[1]["prompt"]
    ids_code = np.array(tokenizer.encode(prompt_code, add_special_tokens=False), dtype=np.int32)
    gpu_lib.qwen_gpu_prefill_tokens(h_gpu, ids_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids_code), 0, p_gpu)
    next_p = int(np.argmax(logits_gpu))
    gen_logits_ids = [int(keep_ids[next_p])]
    pos = len(ids_code)
    n_gen = 96

    psutil.cpu_percent(interval=None)
    t_dec1 = time.perf_counter()
    for _ in range(n_gen - 1):
        gpu_lib.qwen_gpu_forward_token(h_gpu, gen_logits_ids[-1], pos, 1, p_gpu)
        pos += 1
        gen_logits_ids.append(int(keep_ids[int(np.argmax(logits_gpu))]))
    dt_dec1 = time.perf_counter() - t_dec1
    cpu_pct_logits = psutil.cpu_percent(interval=None)
    tps_logits = (n_gen - 1) / dt_dec1

    gpu_lib.qwen_gpu_prefill_tokens(h_gpu, ids_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids_code), 0, p_gpu)
    gen_greedy_ids = [int(keep_ids[int(np.argmax(logits_gpu))])]
    pos = len(ids_code)
    psutil.cpu_percent(interval=None)
    t_dec2 = time.perf_counter()
    for _ in range(n_gen - 1):
        nxt_p = gpu_lib.qwen_gpu_forward_greedy(h_gpu, gen_greedy_ids[-1], pos)
        pos += 1
        gen_greedy_ids.append(int(keep_ids[nxt_p]))
    dt_dec2 = time.perf_counter() - t_dec2
    cpu_pct_greedy = psutil.cpu_percent(interval=None)
    tps_greedy = (n_gen - 1) / dt_dec2

    sample_out = tokenizer.decode(gen_greedy_ids[:48], skip_special_tokens=True)
    gpu_lib.qwen_gpu_free(h_gpu)

    print(f"  [Prefill TTFT] {len(p_short)} tok = {ttft_short:.3f}s ({len(p_short)/ttft_short:.1f} tok/s) | {len(p_long)} tok = {ttft_long:.3f}s ({len(p_long)/ttft_long:.1f} tok/s)")
    print(f"  [Decode Full-Logits] {tps_logits:.2f} tok/s ({n_gen-1} tok in {dt_dec1:.2f}s) | System CPU = {cpu_pct_logits:.1f}%")
    print(f"  [Decode GPU-Greedy ] {tps_greedy:.2f} tok/s ({n_gen-1} tok in {dt_dec2:.2f}s) | System CPU = {cpu_pct_greedy:.1f}%")
    print(f"  [Sample Generated Code]:\n{sample_out}\n", flush=True)

    out = {
        "device": "AMD Radeon RX 5500M (OpenCL 2.0, gfx1012)",
        "load_s": round(gpu_load_s, 3),
        "vram_mb": round(vram_mb, 1),
        "host_rss_mb": round(rss_mb, 1),
        "parity_max_diff": round(max_diff, 5),
        "parity_cos_sim": round(cos_sim, 6),
        "parity_top1_match": top1_same,
        "overall_ppl": round(overall_ppl, 3),
        "per_sample_ppl": {k: round(v, 3) for k, v in per_sample_ppl.items()},
        "ttft_short_tok": int(len(p_short)),
        "ttft_short_s": round(ttft_short, 4),
        "ttft_long_tok": int(len(p_long)),
        "ttft_long_s": round(ttft_long, 4),
        "decode_logits_tps": round(tps_logits, 2),
        "decode_greedy_tps": round(tps_greedy, 2),
        "cpu_pct_during_gpu_decode": round(cpu_pct_greedy, 1),
    }
    res_path = ROOT / "benchmarks" / "exp7_rx5500m_q4_results.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  Saved: {res_path}", flush=True)


if __name__ == "__main__":
    main()
