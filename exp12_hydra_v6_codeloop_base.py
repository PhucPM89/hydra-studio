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
from chat_local import find_stop_pos, sample_next_token
from exp5_codeloop_benchmark import BENCH_TASKS
from exp8_hydra_parity_test import HydraStats, load_hydra_lib
from hydra_spec import AdaptiveSuffixMatcher, verify_and_accept_sampled

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

BASE_REPAIR_PREFIX = (
    "### Buggy Python function:\n"
    "```python\n"
    "def first_even(nums):\n"
    "    for i in range(len(nums)):\n"
    "        if nums[i] % 2 == 0:\n"
    "            return nums[i]\n"
    "    return nums[0]\n"
    "```\n"
    "### Task: Return first even number in nums, or None if none exists (including empty list).\n"
    "### Failure: Test #1 CRASHED: first_even([]) -> IndexError: list index out of range\n"
    "### Fixed Python function:\n"
    "```python\n"
    "def first_even(nums):\n"
    "    for x in nums:\n"
    "        if x % 2 == 0:\n"
    "            return x\n"
    "    return None\n"
    "```\n\n"
)


def setup_lib():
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
    return lib


def generate_from_prefix(
    lib, handle, tok, logits_bv, prefix_ids: list[int], suffix_prompt: str, max_new: int = 320, temp: float = 0.0
) -> tuple[str, int, float, float, int]:
    V = 151936
    p_ptr = logits_bv[:V].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    suf_ids = np.array(tok.encode(suffix_prompt, add_special_tokens=False), dtype=np.int32)
    start_pos = len(prefix_ids)

    t0 = time.perf_counter()
    lib.hydra_prefill_tokens(
        handle, suf_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(suf_ids), start_pos, p_ptr
    )
    ttft = time.perf_counter() - t0

    eos_ids = {tok.eos_token_id, 151645, 151643}
    stop_seqs = ("\n### ", "<|endoftext|>", "<|im_end|>")
    recent: list[int] = []
    nxt = int(
        np.argmax(logits_bv[:V])
        if temp <= 1e-4
        else sample_next_token(logits_bv[:V], recent, temperature=temp, top_p=0.92, rep_penalty=1.05)
    )
    gen = [nxt]
    recent.append(nxt)
    history = prefix_ids + suf_ids.tolist() + [nxt]
    pos = start_pos + len(suf_ids)
    matcher = AdaptiveSuffixMatcher(min_gram=3, max_gram=8)
    spec_acc = 0

    t1 = time.perf_counter()
    while len(gen) < max_new and pos < 2040:
        if gen[-1] in eos_ids:
            break
        draft, m_gram = matcher.draft(history)
        if pos + len(draft) + 1 >= 2042:
            draft, m_gram = [], 0
        new_toks, pos, n_acc = verify_and_accept_sampled(
            lib, handle, gen[-1], draft, pos, logits_bv, V,
            recent, temp, 0.92, 1.05, sample_next_token,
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
            recent.append(t)
            if len(recent) > 64:
                recent.pop(0)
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
    hot_idx = MODELS_DIR / f"{prefix}_hot.idx"

    lib = setup_lib()
    lib.hydra_set_zero_lag_mode(1)
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    V = 151936
    logits_bv = np.empty(6 * V, dtype=np.float32)

    print("=============================================================================")
    print("  EXP 12 — HYDRA v6 + ZERO-RLHF PURE BASE CODE-LOOP (KV-PREFIX REUSE + SPEC)")
    print("=============================================================================", flush=True)

    t0 = time.perf_counter()
    h = lib.hydra_load(str(core_path).encode(), str(exp_path).encode(), 2048, 1050, 1800, 8)
    assert h, "hydra_load failed"
    lib.hydra_set_prefetch(h, 8, 2)
    lib.hydra_set_prefetch_d2(h, 4, 1)
    if hot_idx.exists():
        lib.hydra_prewarm_hot_cache(h, str(hot_idx).encode())
    load_s = time.perf_counter() - t0

    prefix_ids = tok.encode(BASE_REPAIR_PREFIX, add_special_tokens=False)
    p_arr = np.array(prefix_ids, dtype=np.int32)
    tp0 = time.perf_counter()
    lib.hydra_prefill_tokens(
        h,
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(p_arr),
        0,
        logits_bv[:V].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    pref_s = time.perf_counter() - tp0

    st = HydraStats()
    lib.hydra_get_stats(h, ctypes.byref(st))
    proc = psutil.Process()
    print(
        f"  [Loaded {load_s:.2f}s | Shared KV-Prefix ({len(prefix_ids)} tok) {pref_s:.2f}s] "
        f"VRAM={st.vram_bytes/1e9:.2f}GB | RAM={proc.memory_info().rss/1024**3:.2f}GB",
        flush=True,
    )

    records = []
    solved_1shot = 0
    solved_loop = 0
    total_tests = 0
    passed_1shot_tests = 0
    passed_loop_tests = 0
    t_all = time.perf_counter()

    for ti, task in enumerate(BENCH_TASKS, 1):
        n_tests = len(task["tests"])
        total_tests += n_tests
        cur_code = task["buggy"].strip()
        cur_ev = verify_candidate_with_telemetry(cur_code, task["tests"])
        best_code = cur_code
        best_passed = cur_ev.passed
        best_tel = cur_ev.telemetry
        shot1_passed = 0
        solved_round = 0
        round_logs = []

        seen_codes = {" ".join(best_code.split())}
        dup_streak = 0

        for rnd in range(1, 5):
            lib.hydra_reset_stats(h)
            temp_r = 0.0 if (rnd <= 2 and dup_streak == 0) else min(0.55, 0.35 + 0.15 * dup_streak)
            suf_prompt = (
                "### Buggy Python function:\n"
                f"```python\n{best_code}\n```\n"
                f"### Task: {task['desc']}\n"
                f"### Failure: {best_tel}\n"
                "### Fixed Python function:\n"
            )
            raw, ntok, ttft, tps, spec_acc = generate_from_prefix(
                lib, h, tok, logits_bv, prefix_ids, suf_prompt, max_new=320, temp=temp_r
            )
            lib.hydra_get_stats(h, ctypes.byref(st))
            tot_h = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
            cand, err = extract_patch_code(raw, best_code)
            if cand is None:
                r_passed = 0
                r_ok = False
                r_tel = err
                dup_streak += 1
            else:
                fp = " ".join(cand.split())
                if fp in seen_codes:
                    dup_streak += 1
                else:
                    seen_codes.add(fp)
                    dup_streak = 0
                ev = verify_candidate_with_telemetry(cand, task["tests"])
                r_passed = ev.passed
                r_ok = ev.is_solved
                r_tel = ev.telemetry
                if r_passed > best_passed:
                    best_code = cand
                    best_passed = r_passed
                    best_tel = r_tel

            if rnd == 1:
                shot1_passed = r_passed
                if r_ok:
                    solved_1shot += 1

            round_logs.append({
                "round": rnd,
                "score": f"{r_passed}/{n_tests}",
                "ttft_s": round(ttft, 2),
                "tps": round(tps, 2),
                "tokens": ntok,
                "spec_accepted": spec_acc,
                "t1_pct": round(100.0 * st.tier1_vram_hits / tot_h, 1),
                "t2_pct": round(100.0 * st.tier2_ram_hits / tot_h, 1),
                "t3_pct": round(100.0 * st.tier3_nvme_misses / tot_h, 1),
            })
            if r_ok:
                solved_round = rnd
                break

        ok_final = solved_round > 0
        if ok_final:
            solved_loop += 1
        passed_1shot_tests += shot1_passed
        passed_loop_tests += best_passed
        rss_now = proc.memory_info().rss / (1024 ** 3)
        last_r = round_logs[-1]

        print(
            f"  [{ti}/{len(BENCH_TASKS)}] {task['id']:<24s} | "
            f"1-Shot: {shot1_passed}/{n_tests} -> Loop(R{len(round_logs)}): {best_passed}/{n_tests} "
            f"({'PASS' if ok_final else 'FAIL'}) | {last_r['tps']:5.2f} tok/s (spec+{last_r['spec_accepted']:2d}, "
            f"TTFT {last_r['ttft_s']:.1f}s) | T1={last_r['t1_pct']}% T2={last_r['t2_pct']}% T3={last_r['t3_pct']}% | RAM={rss_now:.2f}GB",
            flush=True,
        )
        records.append({
            "id": task["id"],
            "shot1_score": f"{shot1_passed}/{n_tests}",
            "final_score": f"{best_passed}/{n_tests}",
            "solved": ok_final,
            "solved_round": solved_round,
            "rounds": round_logs,
            "final_telemetry": best_tel,
        })

    lib.hydra_save_hot_cache(h, str(hot_idx).encode())
    lib.hydra_free(h)
    total_s = time.perf_counter() - t_all
    print("=============================================================================")
    print(
        f"  PURE BASE 30B (0% RLHF) 1-SHOT   : {solved_1shot}/{len(BENCH_TASKS)} "
        f"({passed_1shot_tests}/{total_tests} tests)"
    )
    print(
        f"  PURE BASE 30B + HYDRA CODE-LOOP  : {solved_loop}/{len(BENCH_TASKS)} "
        f"({100*solved_loop/len(BENCH_TASKS):.0f}% | {passed_loop_tests}/{total_tests} tests) in {total_s:.1f}s"
    )
    print("=============================================================================", flush=True)

    out_path = ROOT / "benchmarks" / "exp12_hydra_v6_codeloop_base.json"
    out_path.write_text(json.dumps({
        "solved_1shot": solved_1shot,
        "solved_loop": solved_loop,
        "tests_1shot": f"{passed_1shot_tests}/{total_tests}",
        "tests_loop": f"{passed_loop_tests}/{total_tests}",
        "total_s": round(total_s, 1),
        "records": records,
    }, indent=2), encoding="utf-8")
    print(f"  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
