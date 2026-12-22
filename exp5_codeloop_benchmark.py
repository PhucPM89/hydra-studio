from __future__ import annotations

import json
from pathlib import Path

from agent.code_loop import EvolutionaryCodeLoop
from exp4a_real_qwen_engine import BIN_Q4

ROOT = Path(__file__).resolve().parent

BENCH_TASKS = [
    {
        "id": "binary_search_first",
        "desc": "Return the FIRST index of target in sorted list arr, or -1 if not found.",
        "buggy": (
            "def binary_search_first(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
        "tests": [
            {"call": "binary_search_first([], 5)", "expected": -1},
            {"call": "binary_search_first([5], 5)", "expected": 0},
            {"call": "binary_search_first([5], 3)", "expected": -1},
            {"call": "binary_search_first([1, 2, 2, 2, 3], 2)", "expected": 1},
            {"call": "binary_search_first([2, 2, 2, 2], 2)", "expected": 0},
            {"call": "binary_search_first([1, 3, 5, 7, 9], 9)", "expected": 4},
            {"call": "binary_search_first([1, 3, 5, 7, 9], 4)", "expected": -1},
        ],
    },
    {
        "id": "merge_intervals",
        "desc": "Merge all overlapping or touching intervals [start, end] and return sorted list of lists.",
        "buggy": (
            "def merge_intervals(intervals):\n"
            "    res = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s < res[-1][1]:\n"
            "            res[-1][1] = e\n"
            "        else:\n"
            "            res.append([s, e])\n"
            "    return res\n"
        ),
        "tests": [
            {"call": "merge_intervals([])", "expected": []},
            {"call": "merge_intervals([[1, 3]])", "expected": [[1, 3]]},
            {"call": "merge_intervals([[1, 4], [2, 3]])", "expected": [[1, 4]]},
            {"call": "merge_intervals([[1, 4], [4, 5]])", "expected": [[1, 5]]},
            {"call": "merge_intervals([[5, 7], [1, 3], [2, 6]])", "expected": [[1, 7]]},
            {"call": "merge_intervals([[8, 10], [1, 2], [3, 5]])", "expected": [[1, 2], [3, 5], [8, 10]]},
        ],
    },
    {
        "id": "rle_compress",
        "desc": "Run-length encode string s: e.g. 'aaabbc' -> 'a3b2c1', '' -> ''.",
        "buggy": (
            "def rle_compress(s):\n"
            "    out = []\n"
            "    cnt = 1\n"
            "    for i in range(1, len(s)):\n"
            "        if s[i] == s[i - 1]:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append(s[i] + str(cnt))\n"
            "            cnt = 1\n"
            "    return ''.join(out)\n"
        ),
        "tests": [
            {"call": "rle_compress('')", "expected": ""},
            {"call": "rle_compress('a')", "expected": "a1"},
            {"call": "rle_compress('aaa')", "expected": "a3"},
            {"call": "rle_compress('aaabbc')", "expected": "a3b2c1"},
            {"call": "rle_compress('abcd')", "expected": "a1b1c1d1"},
            {"call": "rle_compress('aabaa')", "expected": "a2b1a2"},
        ],
    },
    {
        "id": "longest_unique_substring",
        "desc": "Return length of longest substring without repeating characters.",
        "buggy": (
            "def longest_unique_substring(s):\n"
            "    seen = {}\n"
            "    left = 0\n"
            "    best = 0\n"
            "    for right, ch in enumerate(s):\n"
            "        if ch in seen:\n"
            "            left = seen[ch] + 1\n"
            "        seen[ch] = right\n"
            "        best = max(best, right - left)\n"
            "    return best\n"
        ),
        "tests": [
            {"call": "longest_unique_substring('')", "expected": 0},
            {"call": "longest_unique_substring('a')", "expected": 1},
            {"call": "longest_unique_substring('aaaa')", "expected": 1},
            {"call": "longest_unique_substring('abcabcbb')", "expected": 3},
            {"call": "longest_unique_substring('abba')", "expected": 2},
            {"call": "longest_unique_substring('pwwkew')", "expected": 3},
            {"call": "longest_unique_substring('dvdf')", "expected": 3},
        ],
    },
    {
        "id": "lru_cache_ops",
        "desc": "Simulate LRU cache with capacity cap and ops list of ('put', k, v) or ('get', k); return list of get results (-1 if missing).",
        "buggy": (
            "from collections import OrderedDict\n"
            "def lru_cache_ops(cap, ops):\n"
            "    cache = OrderedDict()\n"
            "    out = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            k = op[1]\n"
            "            out.append(cache.get(k, -1))\n"
            "        else:\n"
            "            k, v = op[1], op[2]\n"
            "            cache[k] = v\n"
            "            if len(cache) > cap:\n"
            "                cache.popitem(last=True)\n"
            "    return out\n"
        ),
        "tests": [
            {"call": "lru_cache_ops(2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('get',3)])", "expected": [1, -1, 3]},
            {"call": "lru_cache_ops(2, [('put',1,1),('put',2,2),('put',1,10),('put',3,3),('get',1),('get',2)])", "expected": [10, -1]},
            {"call": "lru_cache_ops(1, [('put',1,5),('put',2,6),('get',1),('get',2)])", "expected": [-1, 6]},
            {"call": "lru_cache_ops(2, [('get',99)])", "expected": [-1]},
            {"call": "lru_cache_ops(2, [('put',1,1),('put',2,2),('get',1),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),('get',3),('get',4)])", "expected": [1, 1, -1, -1, 3, 4]},
        ],
    },
]


def main():
    engine = EvolutionaryCodeLoop(BIN_Q4, max_ctx=4096)
    records = []
    solved_1shot = 0
    solved_evo = 0

    print("=========================================================================")
    print("  EXP 5 — REAL CODING BENCHMARK: 1-Shot vs Evolutionary CODE-LOOP (0% GPU)")
    print("=========================================================================", flush=True)

    try:
        for task in BENCH_TASKS:
            o1, t1 = engine.solve_one_shot(task["desc"], task["buggy"], task["tests"])
            oe, rollouts, te = engine.solve_evolutionary(task["desc"], task["buggy"], task["tests"], max_gens=3)

            solved_1shot += int(o1.is_solved)
            solved_evo += int(oe.is_solved)

            rec = {
                "id": task["id"],
                "one_shot": f"{o1.passed}/{o1.total}",
                "one_shot_ok": o1.is_solved,
                "one_shot_s": round(t1, 2),
                "evo": f"{oe.passed}/{oe.total}",
                "evo_ok": oe.is_solved,
                "evo_rollouts": rollouts,
                "evo_s": round(te, 2),
                "evo_telemetry": oe.telemetry,
            }
            records.append(rec)
            print(
                f"  {task['id']:<25s} | 1-Shot: {rec['one_shot']:>4s} ({t1:4.1f}s) | "
                f"CODE-LOOP: {rec['evo']:>4s} ({rollouts} rollouts, {te:4.1f}s) | {oe.telemetry[:45]}",
                flush=True,
            )
    finally:
        engine.close()

    n = len(BENCH_TASKS)
    print("=========================================================================")
    print(f"  TOTAL SOLVED (100% PASS): 1-Shot = {solved_1shot}/{n} ({100*solved_1shot/n:.0f}%)  -->  CODE-LOOP = {solved_evo}/{n} ({100*solved_evo/n:.0f}%)")
    print("=========================================================================", flush=True)

    out_path = ROOT / "benchmarks" / "exp5_codeloop_results.json"
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
