from __future__ import annotations

import ctypes
import json
from typing import Dict, List, Tuple

import numpy as np

class ToolCallConstrainedDecoder:

    def __init__(self, tokenizer, keep_ids: np.ndarray, valid_tool_names: List[str]):
        self.tokenizer = tokenizer
        self.keep_ids = keep_ids
        self.full_to_pruned = {int(tid): idx for idx, tid in enumerate(keep_ids)}
        self.valid_tool_names = list(valid_tool_names)

        self.tool_arg_prefixes: Dict[str, str] = {
            "run_python": '", "args": {"code": "',
            "list_dir": '", "args": {"path": "',
            "read_file": '", "args": {"path": "',
            "write_file": '", "args": {"path": "',
            "browser_open": '", "args": {"url": "',
            "browser_click": '", "args": {"id": ',
            "browser_type": '", "args": {"id": ',
        }

        self.tool_token_seqs: Dict[str, List[int]] = {
            name: tokenizer.encode(name, add_special_tokens=False) for name in self.valid_tool_names
        }

        self._banned_in_json_mask = np.zeros(len(keep_ids), dtype=bool)
        for idx, tid in enumerate(keep_ids):
            s = tokenizer.decode([int(tid)], skip_special_tokens=False)
            if "<|im_end|>" in s or "<|endoftext|>" in s:
                self._banned_in_json_mask[idx] = True

    def _prefill_literal(self, lib, handle, text: str, cur_pos: int, logits_buf: np.ndarray) -> int:

        ids = np.array(self.tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
        if len(ids) == 0:
            return cur_pos
        logits_ptr = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        lib.qwen_engine_prefill_tokens(
            handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids),
            cur_pos,
            logits_ptr,
        )
        return cur_pos + len(ids)

    def _choose_best_tool_name(
        self, lib, handle, cur_pos: int, logits_buf: np.ndarray
    ) -> Tuple[str, int]:

        best_name = self.valid_tool_names[0]
        best_score = -1e30

        for name, tids in self.tool_token_seqs.items():
            if not tids:
                continue
            p_idx = self.full_to_pruned.get(tids[0], -1)
            if p_idx != -1:
                sc = float(logits_buf[p_idx])
                if sc > best_score:
                    best_score = sc
                    best_name = name

        cur_pos = self._prefill_literal(lib, handle, best_name, cur_pos, logits_buf)
        return best_name, cur_pos

    def decode_constrained_tool_call(
        self,
        lib,
        handle,
        cur_pos: int,
        logits_buf: np.ndarray,
        max_arg_tokens: int = 96,
    ) -> Tuple[dict, str, int]:

        logits_ptr = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        cur_pos = self._prefill_literal(lib, handle, '{"tool": "', cur_pos, logits_buf)

        tool_name, cur_pos = self._choose_best_tool_name(lib, handle, cur_pos, logits_buf)

        arg_prefix = self.tool_arg_prefixes.get(tool_name, '", "args": {')
        cur_pos = self._prefill_literal(lib, handle, arg_prefix, cur_pos, logits_buf)

        arg_ids: List[int] = []
        prefix_json = f'{{"tool": "{tool_name}{arg_prefix}'

        for _ in range(max_arg_tokens):

            masked = logits_buf.copy()
            masked[self._banned_in_json_mask] = -1e9
            next_pruned = int(np.argmax(masked))
            next_tid = int(self.keep_ids[next_pruned])
            arg_ids.append(next_tid)

            lib.qwen_engine_forward_token(handle, next_tid, cur_pos, 1, logits_ptr)
            cur_pos += 1

            candidate_tail = self.tokenizer.decode(arg_ids, skip_special_tokens=True)
            full_str = prefix_json + candidate_tail

            parsed = self._try_extract_balanced_json(full_str)
            if parsed is not None:

                cur_pos = self._prefill_literal(lib, handle, "[[/CALL]]", cur_pos, logits_buf)
                return parsed, json.dumps(parsed, ensure_ascii=False), cur_pos

        tail = self.tokenizer.decode(arg_ids, skip_special_tokens=True).rstrip(", \n\t")
        for suffix in ("}}", '"}}', "}", '"}'):
            try:
                parsed = json.loads(prefix_json + tail + suffix)
                if isinstance(parsed, dict) and "tool" in parsed:
                    cur_pos = self._prefill_literal(lib, handle, "[[/CALL]]", cur_pos, logits_buf)
                    return parsed, json.dumps(parsed, ensure_ascii=False), cur_pos
            except Exception:
                continue

        fallback = {"tool": tool_name, "args": {}}
        cur_pos = self._prefill_literal(lib, handle, "[[/CALL]]", cur_pos, logits_buf)
        return fallback, json.dumps(fallback, ensure_ascii=False), cur_pos

    @staticmethod
    def _try_extract_balanced_json(s: str) -> dict | None:

        depth = 0
        in_str = False
        esc = False
        for i, ch in enumerate(s):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(s[: i + 1])
                            if isinstance(obj, dict) and "tool" in obj:
                                return obj
                        except Exception:
                            return None
        return None
