from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import psutil
from transformers import AutoTokenizer

from exp5_codeloop_benchmark import BENCH_TASKS
from exp8_hydra_parity_test import HydraStats, compile_hydra_dll, load_hydra_lib
from hydra_spec import AdaptiveSuffixMatcher, verify_and_accept_greedy

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def setup_v6c_lib():
    compile_hydra_dll()
    lib = load_hydra_lib()
    lib.hydra_prefill_tokens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    lib.hydra_prefill_tokens.restype = None
    lib.hydra_verify_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    lib.hydra_verify_batch.restype = None
    lib.hydra_set_zero_lag_mode.argtypes = [ctypes.c_int]
    lib.hydra_set_zero_lag_mode.restype = None
    lib.hydra_prewarm_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra_prewarm_hot_cache.restype = ctypes.c_int
    lib.hydra_save_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra_save_hot_cache.restype = ctypes.c_int
    lib.hydra_get_profile_ext.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.hydra_get_profile_ext.restype = None
    lib.hydra_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch.restype = None
    lib.hydra_set_prefetch_d2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch_d2.restype = None
    return lib


def calibrate_hot_idx(lib, tok, core_path: Path, exp_path: Path, hot_idx: Path, vram_slots: int = 1050):
    calib_texts = [
        "def quick_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quick_sort(left) + mid + quick_sort(right)\n\n"
        "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.data = {}\n",
        "using System;\nusing System.Collections.Generic;\npublic class Service {\n"
        "    public static int BinarySearch(int[] a, int target) {\n"
        "        int lo = 0, hi = a.Length - 1;\n        while (lo <= hi) {\n"
        "            int mid = lo + (hi - lo) / 2;\n            if (a[mid] == target) return mid;\n"
        "            if (a[mid] < target) lo = mid + 1; else hi = mid - 1;\n        }\n        return -1;\n    }\n}\n",
        "#include <vector>\n#include <cstdint>\nvoid gemv_q4(const uint8_t* w, const float* x, float* y, int m, int k) {\n"
        "    for (int i = 0; i < m; ++i) { float s = 0.0f; for (int j = 0; j < k; ++j) s += x[j]; y[i] = s; }\n}\n",
        "User: Giải thích chi tiết kiến trúc CPU cache L1, L2, L3, bộ nhớ RAM DDR4, băng thông PCIe và cách tối ưu thuật toán cho hệ thống AI chạy cục bộ.\n"
        "Assistant: Khi tối ưu hệ thống suy luận mô hình ngôn ngữ lớn trên máy tính cá nhân, nút cổ chai chính không nằm ở năng lực tính toán FLOPS mà nằm ở băng thông bộ nhớ (memory bandwidth). "
        "Tầng L1/L2 cache nằm ngay trong nhân CPU với độ trễ cực thấp, tiếp theo là VRAM GDDR6 của card đồ họa rời, rồi đến RAM DDR4 và cuối cùng là ổ cứng NVMe SSD.\n",
        "User: Làm sao giảm độ trễ đọc ổ cứng NVMe và tối ưu luồng đa nhân trên CPU Ryzen khi chạy mô hình MoE 30 tỷ tham số?\n"
        "Assistant: Để tối ưu hệ thống chạy mô hình Mixture of Experts trên laptop, ta cần tách hàng đợi đọc đĩa bất đồng bộ với cờ không dùng bộ đệm hệ điều hành, dự đoán sớm chuyên gia trước hai tầng bằng ma trận định tuyến, và giữ số luồng tính toán bằng đúng số nhân vật lý để tránh tranh chấp bộ đệm.\n",
        "User: So sánh lập trình bất đồng bộ, hàng đợi khóa nhẹ, tối ưu truy cập bộ nhớ liên tiếp và cấu trúc dữ liệu trong hệ thống hiệu năng cao.\n"
        "Assistant: Truy cập tuần tự tận dụng bộ nạp trước phần cứng, giảm thiếu hụt bộ nhớ đệm và hạn chế chuyển ngữ cảnh giữa các luồng giúp tăng thông lượng gấp nhiều lần so với truy cập ngẫu nhiên.\n",
        "User: Write a concise explanation of MoE (Mixture of Experts) routing, KV-cache quantization, and speculative decoding.\n"
        "Assistant: In a sparse Mixture of Experts transformer, a lightweight linear router selects the top-k experts per token at every layer, drastically reducing active FLOPs while preserving parameter capacity. "
        "Speculative decoding verifies multiple draft tokens in parallel to improve arithmetic intensity without altering the exact output distribution.\n",
    ]
    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 1024, vram_slots, 2300, 8)
    assert h, "calib hydra_load failed"
    V = 151936
    logits_buf = np.empty(V, dtype=np.float32)
    p_logits = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    t0 = time.perf_counter()
    tot_tok = 0
    for txt in calib_texts:
        ids = np.array(tok.encode(txt, add_special_tokens=False), dtype=np.int32)
        lib.hydra_prefill_tokens(h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p_logits)
        tot_tok += len(ids)
    saved = lib.hydra_save_hot_cache(h, str(hot_idx).encode())
    lib.hydra_free(h)
    print(f"  [Calibrated hot.idx] {tot_tok} multi-domain tokens in {time.perf_counter()-t0:.1f}s -> saved {saved} experts", flush=True)


def run_bench_case(lib, h, tok, prompt: str, max_new: int, use_spec: bool):
    V = 151936
    logits_bv = np.empty(6 * V, dtype=np.float32)
    p_logits = logits_bv[:V].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    ids = np.array(tok.encode(prompt, add_special_tokens=False), dtype=np.int32)

    tp0 = time.perf_counter()
    lib.hydra_prefill_tokens(h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p_logits)
    ttft_ms = (time.perf_counter() - tp0) * 1000.0

    eos_ids = {tok.eos_token_id, 151645, 151643}
    pos = len(ids)
    first_tok = int(np.argmax(logits_bv[:V]))
    gen = [first_tok]
    history = ids.tolist() + [first_tok]

    lib.hydra_reset_stats(h)
    prof8 = (ctypes.c_double * 8)()
    st = HydraStats()
    spec_calls = 0
    draft_proposed = 0
    draft_accepted = 0
    matcher = AdaptiveSuffixMatcher(min_gram=3, max_gram=8)

    t0 = time.perf_counter()
    while len(gen) < max_new:
        if gen[-1] in eos_ids:
            break
        if use_spec:
            draft, m_gram = matcher.draft(history)
            if draft:
                spec_calls += 1
                draft_proposed += len(draft)
                new_toks, pos, n_acc = verify_and_accept_greedy(
                    lib, h, gen[-1], draft, pos, logits_bv, V
                )
                matcher.observe(m_gram, n_acc)
                draft_accepted += n_acc
            else:
                new_toks, pos, _ = verify_and_accept_greedy(
                    lib, h, gen[-1], [], pos, logits_bv, V
                )
        else:
            new_toks, pos, _ = verify_and_accept_greedy(
                lib, h, gen[-1], [], pos, logits_bv, V
            )
        stopped = False
        for t in new_toks:
            if t in eos_ids:
                stopped = True
                break
            gen.append(t)
            history.append(t)
            if len(gen) >= max_new:
                stopped = True
                break
        if stopped:
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    n_dec = max(1, len(gen) - 1)
    lib.hydra_get_profile_ext(h, prof8)
    lib.hydra_get_stats(h, ctypes.byref(st))
    tot_h = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
    return {
        "tokens": gen,
        "n_dec": n_dec,
        "ttft_ms": round(ttft_ms, 1),
        "wall_ms_tok": round(dt_ms / n_dec, 2),
        "tps": round(n_dec * 1000.0 / max(1e-3, dt_ms), 2),
        "attn_ms": round(prof8[0] / n_dec, 2),
        "cpu_ms": round(prof8[1] / n_dec, 2),
        "io_ms": round(prof8[2] / n_dec, 2),
        "promo_ms": round(prof8[3] / n_dec, 2),
        "lm_ms": round(prof8[4] / n_dec, 2),
        "t1_pct": round(100.0 * st.tier1_vram_hits / tot_h, 1),
        "t2_pct": round(100.0 * st.tier2_ram_hits / tot_h, 1),
        "t3_pct": round(100.0 * st.tier3_nvme_misses / tot_h, 1),
        "promos_per_tok": round(st.promotions / n_dec, 2),
        "spec_calls": spec_calls,
        "draft_proposed": draft_proposed,
        "draft_accepted": draft_accepted,
    }


def main():
    prefix = "qwen3_base_30b"
    core_path = MODELS_DIR / f"{prefix}_core.bin"
    exp_path = MODELS_DIR / f"{prefix}_experts.bin"
    tok_dir = MODELS_DIR / f"{prefix}_tokenizer"
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"

    lib = setup_v6c_lib()
    lib.hydra_set_zero_lag_mode(1)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))

    print("=========================================================================")
    print("  EXP 11 — HYDRA v6c + CALIBRATED HOT CACHE + LOSSLESS SUFFIX SPECULATIVE")
    print("=========================================================================", flush=True)

    calibrate_hot_idx(lib, tok, core_path, exp_path, hot_idx, vram_slots=1050)

    t_ld = time.perf_counter()
    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 2048, 1050, 2300, 8)
    assert h, "hydra_load failed"
    pw = lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode())
    ld_s = time.perf_counter() - t_ld
    lib.hydra_set_prefetch(h, 8, 2)
    lib.hydra_set_prefetch_d2(h, 4, 1)
    st = HydraStats()
    lib.hydra_get_stats(h, ctypes.byref(st))
    rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)
    print(f"  [Loaded v6c in {ld_s:.2f}s] prewarmed={pw} | VRAM={st.vram_bytes/1e9:.2f}GB | RAM={rss_gb:.2f}GB", flush=True)

    t_bug = BENCH_TASKS[1]
    cases = [
        (
            "code_fix_edit",
            "### Buggy Python function:\n```python\n"
            + t_bug["buggy"].strip()
            + "\n```\n### Task: "
            + t_bug["desc"]
            + "\n### Fixed Python function:\n```python\n",
            80,
        ),
        (
            "code_gen_py",
            "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n",
            64,
        ),
        (
            "vi_tech_prose",
            "User: Giải thích cơ chế hoạt động của CPU Cache L1, L2, L3 và cách tối ưu cache locality.\nAssistant:",
            64,
        ),
    ]

    summary = []
    for name, prompt, max_new in cases:
        r_std = run_bench_case(lib, h, tok, prompt, max_new, use_spec=False)
        r_spc = run_bench_case(lib, h, tok, prompt, max_new, use_spec=True)
        exact = r_std["tokens"] == r_spc["tokens"]
        spdup = r_spc["tps"] / max(1e-6, r_std["tps"])
        print(
            f"\n[{name}] BIT-EXACT={exact} | Speedup={spdup:.2f}x\n"
            f"  v6c_single: {r_std['tps']:6.2f} tok/s ({r_std['wall_ms_tok']:6.2f} ms) | "
            f"Attn={r_std['attn_ms']:.1f} CPU={r_std['cpu_ms']:.1f} IO={r_std['io_ms']:.1f} "
            f"LM={r_std['lm_ms']:.1f} Promo={r_std['promo_ms']:.1f} ({r_std['promos_per_tok']}/tok) | "
            f"T1={r_std['t1_pct']}% T2={r_std['t2_pct']}% T3={r_std['t3_pct']}%\n"
            f"  v6c_spec  : {r_spc['tps']:6.2f} tok/s ({r_spc['wall_ms_tok']:6.2f} ms) | "
            f"spec_calls={r_spc['spec_calls']} accepted={r_spc['draft_accepted']}/{r_spc['draft_proposed']}",
            flush=True,
        )
        summary.append({
            "case": name,
            "bit_exact": exact,
            "speedup": round(spdup, 2),
            "single": {k: v for k, v in r_std.items() if k != "tokens"},
            "spec": {k: v for k, v in r_spc.items() if k != "tokens"},
        })

    lib.hydra_free(h)
    out_path = ROOT / "benchmarks" / "exp11_v6c_spec_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
