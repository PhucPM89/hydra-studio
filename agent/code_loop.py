from __future__ import annotations

import ast
import ctypes
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
from transformers import AutoTokenizer

from chat_local import sample_next_token
from exp4a_real_qwen_engine import (
    DLL_PATH,
    LOCAL_MODEL_DIR,
    MODEL_ID,
    PRUNED_IDS_PATH,
    load_engine_lib,
)

from .diff_engine import extract_patch_code


@dataclass
class EvalOutcome:
    passed: int
    total: int
    syntax_ok: bool
    telemetry: str
    code: str

    @property
    def is_solved(self) -> bool:
        return self.syntax_ok and self.total > 0 and self.passed == self.total

    @property
    def fitness(self) -> float:
        if not self.syntax_ok or self.total == 0:
            return -1.0
        return float(self.passed) / float(self.total)


TELEMETRY_HARNESS = """
import json, sys, traceback

code_path, tests_path = sys.argv[1], sys.argv[2]
ns = {}
try:
    with open(code_path, "r", encoding="utf-8") as f:
        exec(compile(f.read(), code_path, "exec"), ns)
except Exception as e:
    print(json.dumps({
        "passed": 0,
        "total": 1,
        "syntax_ok": False,
        "telemetry": f"LoadError: {type(e).__name__}: {e}",
    }))
    sys.exit(0)

with open(tests_path, "r", encoding="utf-8") as f:
    tests = json.load(f)

passed = 0
failures = []
for idx, t in enumerate(tests):
    expr = t["call"]
    expected = t["expected"]
    try:
        actual = eval(expr, ns)
        if actual == expected:
            passed += 1
        elif len(failures) < 2:
            failures.append(f"Test #{idx+1} FAILED: {expr} -> got {actual!r}, expected {expected!r}")
    except Exception as e:
        if len(failures) < 2:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            failures.append(f"Test #{idx+1} CRASHED: {expr} -> {type(e).__name__}: {e} (line {tb.lineno})")

print(json.dumps({
    "passed": passed,
    "total": len(tests),
    "syntax_ok": True,
    "telemetry": " ; ".join(failures) if failures else "ALL_PASSED",
}))
"""


def _code_fingerprint(code: str) -> str:
    try:
        tree = ast.parse(code)
        return ast.dump(tree, include_attributes=False)
    except SyntaxError:
        return " ".join(code.split())


def verify_candidate_with_telemetry(candidate_code: str, tests: List[dict]) -> EvalOutcome:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        c_file = td_p / "cand.py"
        t_file = td_p / "tests.json"
        h_file = td_p / "harness.py"
        c_file.write_text(candidate_code, encoding="utf-8")
        t_file.write_text(json.dumps(tests), encoding="utf-8")
        h_file.write_text(TELEMETRY_HARNESS, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, str(h_file), str(c_file), str(t_file)],
                capture_output=True,
                text=True,
                timeout=3,
            )
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return EvalOutcome(
                passed=int(data["passed"]),
                total=int(data["total"]),
                syntax_ok=bool(data["syntax_ok"]),
                telemetry=str(data["telemetry"]),
                code=candidate_code,
            )
        except subprocess.TimeoutExpired:
            return EvalOutcome(0, len(tests), True, "TimeoutError: infinite loop (>3s)", candidate_code)
        except Exception as e:
            return EvalOutcome(0, len(tests), False, f"HarnessError: {e}", candidate_code)


class EvolutionaryCodeLoop:
    def __init__(self, bin_path: Path, max_ctx: int = 4096):
        self.lib = load_engine_lib(DLL_PATH)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
        self.keep_ids = np.load(PRUNED_IDS_PATH)
        self.V_pruned = len(self.keep_ids)
        self.max_ctx = max_ctx

        self.handle = self.lib.qwen_engine_load(str(bin_path).encode("utf-8"), max_ctx)
        assert self.handle, f"Failed to load {bin_path}"
        self.logits_buf = np.empty(self.V_pruned, dtype=np.float32)
        self.logits_ptr = self.logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def close(self):
        self.lib.qwen_engine_free(self.handle)

    def _prefill(self, text: str, start_pos: int) -> int:
        ids = np.array(self.tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
        if len(ids) == 0:
            return start_pos
        self.lib.qwen_engine_prefill_tokens(
            self.handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids),
            start_pos,
            self.logits_ptr,
        )
        return start_pos + len(ids)

    def _generate_from(
        self,
        branch_pos: int,
        branch_hint: str,
        max_tokens: int = 160,
        temperature: float = 0.0,
    ) -> Tuple[str, int]:
        pos = self._prefill(branch_hint, branch_pos) if branch_hint else branch_pos
        gen_ids: List[int] = []
        recent: List[int] = []

        for _ in range(max_tokens):
            p_idx = sample_next_token(self.logits_buf, recent, temperature=temperature, top_p=0.92, rep_penalty=1.05)
            recent.append(p_idx)
            tid = int(self.keep_ids[p_idx])
            if tid == self.tokenizer.eos_token_id:
                break
            gen_ids.append(tid)
            self.lib.qwen_engine_forward_token(self.handle, tid, pos, 1, self.logits_ptr)
            pos += 1

            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "```" in txt:
                break
            if ">>>REPLACE" in txt:
                break
            if "\n\nprint(" in txt or "\nassert " in txt or "\nif __name__" in txt:
                break

        return self.tokenizer.decode(gen_ids, skip_special_tokens=True), pos

    def _build_base_prompt(self, task_desc: str, buggy_code: str, telemetry: str) -> str:
        return (
            "Fix the Python bug below so that ALL test cases pass.\n"
            f"Task: {task_desc}\n"
            f"Current failure: {telemetry}\n\n"
            "Buggy code:\n```python\n"
            f"{buggy_code.strip()}\n```\n\n"
        )

    def solve_one_shot(self, task_desc: str, buggy_code: str, tests: List[dict]) -> Tuple[EvalOutcome, float]:
        t0 = time.perf_counter()
        init_eval = verify_candidate_with_telemetry(buggy_code, tests)
        prompt = self._build_base_prompt(task_desc, buggy_code, init_eval.telemetry)
        branch_pos = self._prefill(prompt, 0)
        raw, _ = self._generate_from(branch_pos, "Fixed Python code:\n```python\n", max_tokens=160, temperature=0.0)
        cand, err = extract_patch_code("```python\n" + raw, buggy_code)
        if cand is None:
            return EvalOutcome(0, len(tests), False, err, buggy_code), time.perf_counter() - t0
        return verify_candidate_with_telemetry(cand, tests), time.perf_counter() - t0

    def solve_evolutionary(
        self,
        task_desc: str,
        buggy_code: str,
        tests: List[dict],
        max_gens: int = 3,
    ) -> Tuple[EvalOutcome, int, float]:
        t0 = time.perf_counter()
        init_eval = verify_candidate_with_telemetry(buggy_code, tests)
        if init_eval.is_solved:
            return init_eval, 0, time.perf_counter() - t0

        prompt = self._build_base_prompt(task_desc, buggy_code, init_eval.telemetry)
        root_pos = self._prefill(prompt, 0)

        seen_fps: Set[str] = {_code_fingerprint(buggy_code)}
        failed_memory: List[EvalOutcome] = []

        gen1_strategies = [
            ("Fixed Python code (minimal direct bug fix):\n```python\n", 0.0),
            ("Fixed Python code (check all edge cases, empty inputs, and loop bounds carefully):\n```python\n", 0.45),
            ("Fixed Python code (cleanly rewrite the function logic from scratch):\n```python\n", 0.72),
            ("Fixed Python code (double-check off-by-one indices and boundary conditions):\n```python\n", 0.85),
        ]

        best = init_eval
        rollouts = 0

        for hint, temp in gen1_strategies:
            rollouts += 1
            raw, _ = self._generate_from(root_pos, hint, max_tokens=160, temperature=temp)
            cand, err = extract_patch_code("```python\n" + raw, buggy_code)
            if cand is None:
                continue
            fp = _code_fingerprint(cand)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            outcome = verify_candidate_with_telemetry(cand, tests)
            if outcome.fitness > best.fitness:
                best = outcome
            else:
                failed_memory.append(outcome)
            if best.is_solved:
                return best, rollouts, time.perf_counter() - t0

        for gen in range(2, max_gens + 1):
            stagnant = best.code == init_eval.code
            if stagnant and failed_memory:
                last_fail = failed_memory[-1]
                feedback = (
                    f"Previous attempt STILL failed ({last_fail.passed}/{last_fail.total}):\n```python\n"
                    f"{last_fail.code.strip()}\n```\n"
                    f"Failures: {last_fail.telemetry}\n"
                    "Do NOT repeat the same mistake.\n"
                )
            else:
                feedback = (
                    f"Best attempt so far passed {best.passed}/{best.total} tests:\n```python\n"
                    f"{best.code.strip()}\n```\n"
                    f"Remaining failure: {best.telemetry}\n"
                )

            mut_pos = self._prefill(feedback, root_pos)
            mut_branches = [
                ("Corrected Python code fixing that exact remaining failure:\n```python\n", 0.25 + 0.15 * (gen - 2)),
                ("Alternative clean Python implementation passing every edge case:\n```python\n", 0.65),
            ]
            for hint, temp in mut_branches:
                rollouts += 1
                raw, _ = self._generate_from(mut_pos, hint, max_tokens=160, temperature=temp)
                cand, err = extract_patch_code("```python\n" + raw, best.code)
                if cand is None:
                    continue
                fp = _code_fingerprint(cand)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                outcome = verify_candidate_with_telemetry(cand, tests)
                if outcome.fitness > best.fitness:
                    best = outcome
                else:
                    failed_memory.append(outcome)
                if best.is_solved:
                    return best, rollouts, time.perf_counter() - t0

        return best, rollouts, time.perf_counter() - t0
