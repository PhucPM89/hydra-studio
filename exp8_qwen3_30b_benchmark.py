from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import psutil
from transformers import AutoTokenizer

from agent.code_loop import verify_candidate_with_telemetry
from agent.diff_engine import extract_patch_code
from chat_local import find_stop_pos
from exp5_codeloop_benchmark import BENCH_TASKS
from exp8_hydra_parity_test import HydraStats, load_hydra_lib
from hydra_spec import AdaptiveSuffixMatcher, verify_and_accept_greedy

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

BASE_FIX_SHOT = (
    "### Buggy Python function:\n"
    "```python\n"
    "def sum_positive(nums):\n"
    "    total = 0\n"
    "    for x in nums:\n"
    "        if x >= 0:\n"
    "            total += x\n"
    "    return total\n"
    "```\n"
    "### Task: Return sum of strictly positive numbers; return 0 for empty list.\n"
    "### Fixed Python function:\n"
    "```python\n"
    "def sum_positive(nums):\n"
    "    total = 0\n"
    "    for x in nums:\n"
    "        if x > 0:\n"
    "            total += x\n"
    "    return total\n"
    "```\n\n"
)


def generate_base_spec(
    lib, handle, tok, logits_bv, prompt: str, max_new: int = 320, use_spec: bool = True
) -> tuple[str, int, float, float, int]:
    V = 151936
    p_ptr = logits_bv[:V].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    ids = np.array(tok.encode(prompt, add_special_tokens=False), dtype=np.int32)

    t0 = time.perf_counter()
    lib.hydra_prefill_tokens(
        handle, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p_ptr
    )
    ttft = time.perf_counter() - t0

    eos_ids = {tok.eos_token_id, 151645, 151643}
    stop_seqs = ("\n### ", "<|endoftext|>", "<|im_end|>")
    nxt = int(np.argmax(logits_bv[:V]))
    gen = [nxt]
    history = ids.tolist() + [nxt]
    pos = len(ids)
    matcher = AdaptiveSuffixMatcher(min_gram=3, max_gram=8)
    spec_acc = 0

    t1 = time.perf_counter()
    while len(gen) < max_new:
        if gen[-1] in eos_ids:
            break
        draft, m_gram = matcher.draft(history) if use_spec else ([], 0)
        new_toks, pos, n_acc = verify_and_accept_greedy(
            lib, handle, gen[-1], draft, pos, logits_bv, V
        )
        if m_gram > 0:
            matcher.observe(m_gram, n_acc)
            spec_acc += n_acc

        stopped = False
        for t in new_toks:
            if t in eos_ids:
                stopped = True
                break
            gen.append(t)
            history.append(t)
            cur_txt = tok.decode(gen, skip_special_tokens=True)
            if cur_txt.count("```") >= 2 or find_stop_pos(cur_txt, stop_seqs) != -1 or len(gen) >= max_new:
                stopped = True
                break
        if stopped:
            break
    dt_dec = max(1e-6, time.perf_counter() - t1)

    text = tok.decode(gen, skip_special_tokens=True)
    s_pos = find_stop_pos(text, stop_seqs)
    if s_pos != -1:
        text = text[:s_pos]
    return text, len(gen), ttft, max(1, len(gen) - 1) / dt_dec, spec_acc


def main():
    prefix = "qwen3_base_30b"
    core_path = MODELS_DIR / f"{prefix}_core.bin"
    exp_path = MODELS_DIR / f"{prefix}_experts.bin"
    tok_dir = MODELS_DIR / f"{prefix}_tokenizer"
    assert core_path.exists() and exp_path.exists(), "Pack 30B Base model first"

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
    lib.hydra_set_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch.restype = None
    lib.hydra_set_prefetch_d2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.hydra_set_prefetch_d2.restype = None
    lib.hydra_prewarm_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra_prewarm_hot_cache.restype = ctypes.c_int
    lib.hydra_save_hot_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra_save_hot_cache.restype = ctypes.c_int
    lib.hydra_set_zero_lag_mode(1)

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    V = 151936
    logits_bv = np.empty(6 * V, dtype=np.float32)

    print("=============================================================================")
    print("  EXP 8B — REAL QWEN3-30B-A3B-BASE ON HYDRA v6 (PREFETCH + LOSSLESS SPEC)")
    print("=============================================================================", flush=True)

    t0 = time.perf_counter()
    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 2048, 1050, 2000, 8)
    assert h, "hydra_load failed"
    lib.hydra_set_prefetch(h, 8, 2)
    lib.hydra_set_prefetch_d2(h, 4, 1)
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"
    if hot_idx.exists():
        lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode())
    load_s = time.perf_counter() - t0

    st = HydraStats()
    lib.hydra_get_stats(h, ctypes.byref(st))
    proc = psutil.Process()
    rss_gb = proc.memory_info().rss / (1024 ** 3)
    print(
        f"  [Loaded in {load_s:.2f}s] RX 5500M VRAM = {st.vram_bytes/1e9:.2f} GB | "
        f"Host RAM Cap = {st.ram_bytes/1e9:.2f} GB | Process RSS = {rss_gb:.2f} GB",
        flush=True,
    )

    records = []
    solved = 0

    for ti, task in enumerate(BENCH_TASKS, 1):
        lib.hydra_reset_stats(h)
        prompt = (
            BASE_FIX_SHOT
            + "### Buggy Python function:\n"
            + f"```python\n{task['buggy'].strip()}\n```\n"
            + f"### Task: {task['desc']}\n"
            + "### Fixed Python function:\n"
        )
        psutil.cpu_percent(interval=None)
        raw, ntok, ttft, tps, spec_acc = generate_base_spec(
            lib, h, tok, logits_bv, prompt, max_new=320, use_spec=True
        )
        cpu_pct = psutil.cpu_percent(interval=None)
        lib.hydra_get_stats(h, ctypes.byref(st))
        tot_hits = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        t1_pct = 100.0 * st.tier1_vram_hits / tot_hits
        t2_pct = 100.0 * st.tier2_ram_hits / tot_hits
        t3_pct = 100.0 * st.tier3_nvme_misses / tot_hits

        cand, err = extract_patch_code(raw, task["buggy"])
        if cand is None:
            passed_str = f"0/{len(task['tests'])}"
            ok = False
            tel = err
        else:
            ev = verify_candidate_with_telemetry(cand, task["tests"])
            passed_str = f"{ev.passed}/{ev.total}"
            ok = ev.is_solved
            tel = ev.telemetry
        solved += int(ok)
        rss_now = proc.memory_info().rss / (1024 ** 3)

        rec = {
            "id": task["id"],
            "score": passed_str,
            "solved": ok,
            "ttft_s": round(ttft, 2),
            "decode_tps": round(tps, 2),
            "tokens": ntok,
            "spec_accepted": spec_acc,
            "t1_vram_pct": round(t1_pct, 1),
            "t2_ram_pct": round(t2_pct, 1),
            "t3_nvme_pct": round(t3_pct, 1),
            "promotions": int(st.promotions),
            "rss_gb": round(rss_now, 2),
            "cpu_pct": round(cpu_pct, 1),
            "telemetry": tel,
        }
        records.append(rec)
        print(
            f"  [{ti}/{len(BENCH_TASKS)}] {task['id']:<24s} | 1-Shot: {passed_str:>4s} ({'PASS' if ok else 'FAIL'}) | "
            f"{tps:5.2f} tok/s (spec+{spec_acc:2d}, TTFT {ttft:.1f}s) | T1={t1_pct:4.1f}% T2={t2_pct:4.1f}% T3={t3_pct:4.1f}% | "
            f"RSS={rss_now:.2f}GB CPU={cpu_pct:.0f}%",
            flush=True,
        )

    lib.hydra_free(h)
    print("=============================================================================")
    print(f"  QWEN3-30B-A3B-BASE ON HYDRA v6 (1-SHOT, LOSSLESS): {solved}/{len(BENCH_TASKS)} ({100*solved/len(BENCH_TASKS):.0f}%)")
    print("=============================================================================", flush=True)

    out_path = ROOT / "benchmarks" / "exp8_qwen3_30b_base_results.json"
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
