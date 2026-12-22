from __future__ import annotations

import ctypes
from typing import List, Tuple

import numpy as np


class AdaptiveSuffixMatcher:

    def __init__(self, min_gram: int = 3, max_gram: int = 8):
        self.base_min_gram = min_gram
        self.max_gram = max_gram
        self.g3_misses = 0

    def reset(self):
        self.g3_misses = 0

    def draft(self, history: List[int]) -> Tuple[List[int], int]:
        n = len(history)
        cur_min = 4 if self.g3_misses >= 2 else self.base_min_gram
        if n < cur_min + 1:
            return [], 0
        hi = min(self.max_gram, n - 1)
        for g in range(hi, cur_min - 1, -1):
            needle = history[n - g :]
            last_start = n - g - 1
            for i in range(last_start, -1, -1):
                if history[i : i + g] == needle:
                    max_d = 4 if g >= 4 else 2
                    avail = min(max_d, (n - g) - (i + g))
                    if avail <= 0:
                        avail = min(max_d, n - (i + g))
                    if avail > 0:
                        return history[i + g : i + g + avail], g
        return [], 0

    def observe(self, match_gram: int, n_accepted: int):
        if match_gram == 3:
            if n_accepted == 0:
                self.g3_misses += 1
            else:
                self.g3_misses = 0


def draft_from_suffix(
    history: List[int],
    max_draft: int = 4,
    min_gram: int = 3,
    max_gram: int = 8,
) -> List[int]:
    n = len(history)
    if n < min_gram + 1:
        return []
    hi = min(max_gram, n - 1)
    for g in range(hi, min_gram - 1, -1):
        needle = history[n - g :]
        last_start = n - g - 1
        for i in range(last_start, -1, -1):
            if history[i : i + g] == needle:
                cap = min(max_draft, 4 if g >= 4 else 2)
                avail = min(cap, (n - g) - (i + g))
                if avail <= 0:
                    avail = min(cap, n - (i + g))
                if avail > 0:
                    return history[i + g : i + g + avail]
    return []


def verify_and_accept_greedy(
    lib,
    handle,
    last_tok: int,
    draft: List[int],
    cur_pos: int,
    logits_bv: np.ndarray,
    V: int,
) -> Tuple[List[int], int, int]:
    k = len(draft)
    if k == 0:
        p = logits_bv[:V].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        lib.hydra_forward_token(handle, int(last_tok), int(cur_pos), 1, p)
        nxt = int(np.argmax(logits_bv[:V]))
        return [nxt], cur_pos + 1, 0

    B = k + 1
    batch = np.empty(B, dtype=np.int32)
    batch[0] = int(last_tok)
    for i in range(k):
        batch[i + 1] = int(draft[i])
    p_in = batch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    p_out = logits_bv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.hydra_verify_batch(handle, p_in, B, int(cur_pos), p_out)

    accepted: List[int] = []
    n_draft_acc = 0
    for i in range(k):
        row = logits_bv[i * V : (i + 1) * V]
        pred = int(np.argmax(row))
        accepted.append(pred)
        if pred != draft[i]:
            return accepted, cur_pos + len(accepted), n_draft_acc
        n_draft_acc += 1

    bonus_row = logits_bv[k * V : (k + 1) * V]
    accepted.append(int(np.argmax(bonus_row)))
    return accepted, cur_pos + len(accepted), n_draft_acc


def verify_and_accept_sampled(
    lib,
    handle,
    last_tok: int,
    draft: List[int],
    cur_pos: int,
    logits_bv: np.ndarray,
    V: int,
    recent: List[int],
    temperature: float,
    top_p: float,
    rep_penalty: float,
    sample_fn,
) -> Tuple[List[int], int, int]:
    if temperature <= 1e-4:
        return verify_and_accept_greedy(lib, handle, last_tok, draft, cur_pos, logits_bv, V)

    k = len(draft)
    if k == 0:
        p = logits_bv[:V].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        lib.hydra_forward_token(handle, int(last_tok), int(cur_pos), 1, p)
        nxt = int(sample_fn(logits_bv[:V], recent, temperature=temperature, top_p=top_p, rep_penalty=rep_penalty))
        return [nxt], cur_pos + 1, 0

    B = k + 1
    batch = np.empty(B, dtype=np.int32)
    batch[0] = int(last_tok)
    for i in range(k):
        batch[i + 1] = int(draft[i])
    p_in = batch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    p_out = logits_bv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.hydra_verify_batch(handle, p_in, B, int(cur_pos), p_out)

    accepted: List[int] = []
    n_draft_acc = 0
    loc_recent = list(recent)
    for i in range(k):
        row = logits_bv[i * V : (i + 1) * V]
        d = draft[i]
        x = row.astype(np.float64) / max(1e-5, temperature)
        x -= np.max(x)
        ex = np.exp(x)
        p_d = float(ex[d] / np.sum(ex)) if 0 <= d < V else 0.0
        if np.random.random() < p_d:
            accepted.append(d)
            loc_recent.append(d)
            if len(loc_recent) > 64:
                loc_recent.pop(0)
            n_draft_acc += 1
        else:
            nxt = int(sample_fn(row, loc_recent, temperature=temperature, top_p=top_p, rep_penalty=rep_penalty))
            accepted.append(nxt)
            return accepted, cur_pos + len(accepted), n_draft_acc

    bonus_row = logits_bv[k * V : (k + 1) * V]
    nxt = int(sample_fn(bonus_row, loc_recent, temperature=temperature, top_p=top_p, rep_penalty=rep_penalty))
    accepted.append(nxt)
    return accepted, cur_pos + len(accepted), n_draft_acc
