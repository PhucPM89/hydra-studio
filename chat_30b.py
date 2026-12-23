from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import psutil
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
HYDRA_DIR = ROOT / "models" / "qwen4_hydra_v7"
DLL_V7_PATH = ROOT / "kernels" / "qwen4_moe_hydra.dll"
DLL_V8_PATH = ROOT / "kernels" / "qwen4_moe_hydra_v8.dll"

VOCAB_SIZE = 248320
EOS_IDS = {248044, 248046}  # <|endoftext|>, <|im_end|>
THINK_START_ID = 248068     # <think>
THINK_END_ID = 248069       # </think>


class Hydra7Stats(ctypes.Structure):
    _fields_ = [
        ("tier1_vram_hits", ctypes.c_uint64),
        ("tier2_ram_hits", ctypes.c_uint64),
        ("tier3_nvme_misses", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("promotions", ctypes.c_uint64),
        ("vram_bytes", ctypes.c_uint64),
        ("ram_bytes", ctypes.c_uint64),
        ("gpu_ms", ctypes.c_double),
        ("cpu_ms", ctypes.c_double),
        ("nvme_wait_ms", ctypes.c_double),
        ("ple_ms", ctypes.c_double),
    ]


def load_hydra_dll(mode: str = "v8") -> ctypes.CDLL:
    dll_path = DLL_V8_PATH if mode == "v8" else DLL_V7_PATH
    if not dll_path.exists():
        raise FileNotFoundError(f"Missing HYDRA {mode} engine DLL: {dll_path}")
    lib = ctypes.CDLL(str(dll_path))
    lib.hydra7_load.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.hydra7_load.restype = ctypes.c_void_p
    lib.hydra7_load_mtp.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hydra7_load_mtp.restype = ctypes.c_int
    lib.hydra7_free.argtypes = [ctypes.c_void_p]
    lib.hydra7_reset_state.argtypes = [ctypes.c_void_p]
    if mode == "v8":
        lib.hydra8_set_sparse_k.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.hydra8_set_tail_thresh.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.hydra7_mtp_draft_adaptive.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_int32)
        ]
        lib.hydra7_mtp_draft_adaptive.restype = ctypes.c_int
        if hasattr(lib, "hydra7_save_state"):
            lib.hydra7_save_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hydra7_save_state.restype = ctypes.c_void_p
            lib.hydra7_restore_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.hydra7_free_state.argtypes = [ctypes.c_void_p]
        if hasattr(lib, "hydra7_save_state_file"):
            lib.hydra7_save_state_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.hydra7_save_state_file.restype = ctypes.c_int
            lib.hydra7_load_state_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.hydra7_load_state_file.restype = ctypes.c_void_p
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


def logits_to_probs(
    logits: np.ndarray,
    temp: float,
    top_k: int,
    top_p: float,
    recent_ids: List[int],
    repeat_penalty: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (candidate_ids, candidate_probs) after repeat_penalty + top_k + top_p."""
    work = logits.copy()
    if repeat_penalty > 1.0 and recent_ids:
        uniq = np.unique(np.asarray(recent_ids[-128:], dtype=np.int32))
        vals = work[uniq]
        work[uniq] = np.where(vals > 0.0, vals / repeat_penalty, vals * repeat_penalty)
    k = max(1, min(top_k, work.shape[0]))
    top_idx = np.argpartition(work, -k)[-k:]
    top_vals = work[top_idx]
    order = np.argsort(-top_vals)
    top_idx = top_idx[order]
    top_vals = top_vals[order] / max(temp, 1e-5)
    top_vals -= top_vals[0]
    probs = np.exp(top_vals)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs)
        cutoff = int(np.searchsorted(csum, top_p)) + 1
        cutoff = max(1, min(cutoff, len(probs)))
        top_idx = top_idx[:cutoff]
        probs = probs[:cutoff]
        probs /= np.sum(probs)
    return top_idx, probs


def sample_or_verify_token(
    logits: np.ndarray,
    draft_tok: Optional[int],
    temp: float,
    top_k: int,
    top_p: float,
    recent_ids: List[int],
    repeat_penalty: float,
    rng: np.random.Generator,
) -> Tuple[int, bool]:
    """Exact BIT-EXACT greedy or mathematically lossless speculative rejection sampling."""
    if temp <= 1e-4:
        if repeat_penalty > 1.0 and recent_ids:
            idx, _ = logits_to_probs(logits, 1.0, 1, 1.0, recent_ids, repeat_penalty)
            pred = int(idx[0])
        else:
            pred = int(np.argmax(logits))
        return pred, (draft_tok is not None and pred == draft_tok)

    cand_ids, cand_probs = logits_to_probs(logits, temp, top_k, top_p, recent_ids, repeat_penalty)
    if draft_tok is not None:
        pos = np.where(cand_ids == draft_tok)[0]
        if len(pos) > 0:
            p_d = float(cand_probs[pos[0]])
            if rng.random() < p_d:
                return draft_tok, True
            # Exact residual distribution: (p - p_d * e_d) / (1 - p_d)
            if len(cand_probs) > 1 and p_d < 1.0 - 1e-7:
                res = cand_probs.copy()
                res[pos[0]] = 0.0
                res /= np.sum(res)
                choice = int(rng.choice(cand_ids, p=res))
                return choice, False
    choice = int(rng.choice(cand_ids, p=cand_probs))
    return choice, (draft_tok is not None and choice == draft_tok)


class IncrementalStreamPrinter:
    """Streams UTF-8 text cleanly without splitting multi-byte Vietnamese codepoints."""

    def __init__(self, tok: Tokenizer, show_thinking: bool) -> None:
        self.tok = tok
        self.show_thinking = show_thinking
        self.think_ids: List[int] = []
        self.ans_ids: List[int] = []
        self.printed_think = 0
        self.printed_ans = 0
        self.in_think = False
        self.think_header_printed = False
        self.ans_header_printed = False

    def push(self, tid: int) -> None:
        if tid in EOS_IDS:
            return
        if tid == THINK_START_ID:
            self.in_think = True
            if self.show_thinking and not self.think_header_printed:
                print("\n[Think] ", end="", flush=True)
                self.think_header_printed = True
            elif not self.show_thinking and not self.think_header_printed:
                print("\n[Thinking...]", end="", flush=True)
                self.think_header_printed = True
            return
        if tid == THINK_END_ID:
            self.in_think = False
            if self.show_thinking and self.think_header_printed and not self.ans_header_printed:
                print("\n\n[Qwen4] > ", end="", flush=True)
                self.ans_header_printed = True
            return

        if self.in_think:
            self.think_ids.append(tid)
            if self.show_thinking:
                full = self.tok.decode(self.think_ids, skip_special_tokens=False)
                delta = full[self.printed_think:]
                if delta and not delta.endswith("\ufffd"):
                    print(delta, end="", flush=True)
                    self.printed_think = len(full)
        else:
            if not self.ans_header_printed:
                if not self.show_thinking:
                    print("\n[Qwen4] > ", end="", flush=True)
                else:
                    print("\n[Qwen4] > ", end="", flush=True)
                self.ans_header_printed = True
            self.ans_ids.append(tid)
            full = self.tok.decode(self.ans_ids, skip_special_tokens=False)
            delta = full[self.printed_ans:]
            if delta and not delta.endswith("\ufffd"):
                print(delta, end="", flush=True)
                self.printed_ans = len(full)

    def flush(self) -> str:
        full_ans = self.tok.decode(self.ans_ids, skip_special_tokens=False)
        if len(full_ans) > self.printed_ans:
            print(full_ans[self.printed_ans:], end="", flush=True)
            self.printed_ans = len(full_ans)
        return full_ans


def suffix_ngram_draft(history: List[int], max_k: int = 3, min_gram: int = 3) -> List[int]:
    """Zero-cost (<0.02 ms) suffix n-gram speculative draft, 100% BIT-EXACT after batch verify."""
    n = len(history)
    if n < min_gram + 1 or max_k <= 0:
        return []
    for g in (4, 3):
        if g < min_gram or n < g + 1:
            continue
        pat = history[n - g : n]
        limit = max(0, n - 512)
        for i in range(n - g - 1, limit - 1, -1):
            if history[i : i + g] == pat:
                end = min(n - 1, i + g + max_k)
                out = history[i + g : end]
                if out:
                    return out
    return []


class Hydra7ChatSession:
    def __init__(
        self,
        mode: str = "v8",
        max_ctx: int = 2048,
        threads: int = 8,
        mtp_k: int = 1,
        sparse_k: int = 256,
        tail_thresh: float = 0.11,
        margin_thresh: float = 2.2,
        use_ngram: bool = True,
        system_prompt: str = "",
    ) -> None:
        manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.mode = mode
        self.sparse_k = sparse_k
        self.tail_thresh = tail_thresh if mode == "v8" else 0.0
        self.margin_thresh = margin_thresh
        self.use_ngram = use_ngram
        self.hot_path = HYDRA_DIR / "qwen4_35b_hot.idx"
        self.lib = load_hydra_dll(mode)
        self.tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
        self.proc = psutil.Process()
        self.max_ctx = max_ctx
        self.mtp_k = max(0, min(3, mtp_k))
        self.system_prompt = system_prompt
        self.rng = np.random.default_rng()

        if mode in ("v8", "v12"):
            v12_p = manifest.get("experts_v12_bin", "")
            use_v12 = bool(mode == "v12" and v12_p and Path(v12_p).exists())
            exp_bin = v12_p if use_v12 else manifest["experts_v8_bin"]
            # WDDM-safe ~3.09 GiB VRAM (0% spill); auto-size T2 RAM to prevent Windows pagefile trim!
            avail_gb = psutil.virtual_memory().available / (1024 ** 3)
            budget_gb = max(1.6, min(4.2, avail_gb - 2.0))
            vram_a, vram_b = (1250 if use_v12 else 1960), 0
            ram_a, ram_b = int(budget_gb * (1024 ** 3) / (1277952 if use_v12 else 860160)), 0
        else:
            exp_bin = manifest["experts_bin"]
            vram_a, vram_b, ram_a, ram_b = 250, 82, 2050, 640

        t0 = time.perf_counter()
        self.h = self.lib.hydra7_load(
            manifest["core_bin"].encode("utf-8"),
            exp_bin.encode("utf-8"),
            manifest["ple_gguf"].encode("utf-8"),
            max_ctx,
            vram_a, vram_b,
            ram_a, ram_b,
            threads,
        )
        if not self.h:
            raise RuntimeError(f"hydra7_load ({mode}) failed!")

        if mode == "v8":
            self.lib.hydra8_set_sparse_k(self.h, sparse_k)
            self.lib.hydra8_set_tail_thresh(self.h, self.tail_thresh)

        self.has_mtp = False
        if self.mtp_k > 0 and manifest.get("mtp_bin") and Path(manifest["mtp_bin"]).exists():
            self.has_mtp = bool(self.lib.hydra7_load_mtp(self.h, manifest["mtp_bin"].encode("utf-8")))
        if not self.has_mtp:
            self.mtp_k = 0

        pf_d1 = 0 if mode == "v8" else (2 if self.mtp_k >= 2 else 0)
        self.lib.hydra7_set_prefetch(self.h, pf_d1, 0)

        prew = 0
        if self.hot_path.exists():
            prew = self.lib.hydra7_prewarm_hot_cache(self.h, str(self.hot_path).encode("utf-8"))

        self.load_s = time.perf_counter() - t0
        self.prewarmed = prew
        self.logits_batch = np.empty((4, VOCAB_SIZE), dtype=np.float32)
        self.p_l0 = self.logits_batch[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.p_lb = self.logits_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.drafts_arr = np.empty(3, dtype=np.int32)
        self.verify_arr = np.empty(4, dtype=np.int32)
        self.cur_pos = 0
        self.turn_count = 0
        self.hist_ids: List[int] = []

    def reset(self) -> None:
        self.lib.hydra7_reset_state(self.h)
        self.cur_pos = 0
        self.turn_count = 0
        self.hist_ids.clear()

    def close(self) -> None:
        if getattr(self, "h", None):
            try:
                self.lib.hydra7_save_hot_cache(self.h, str(self.hot_path).encode("utf-8"))
            except Exception:
                pass
            self.lib.hydra7_free(self.h)
            self.h = None

    def get_stats(self) -> Hydra7Stats:
        st = Hydra7Stats()
        self.lib.hydra7_get_stats(self.h, ctypes.byref(st))
        return st

    def generate_turn(
        self,
        user_msg: str,
        max_new: int = 512,
        temp: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.9,
        repeat_penalty: float = 1.0,
        show_thinking: bool = False,
    ) -> dict:
        if self.turn_count == 0:
            prefix = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n" if self.system_prompt else ""
            chunk_str = f"{prefix}<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        else:
            chunk_str = f"<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

        tok_ids = np.array(self.tok.encode(chunk_str, add_special_tokens=False).ids, dtype=np.int32)
        if self.cur_pos + len(tok_ids) + 16 >= self.max_ctx:
            print("\n  [Context full — auto-resetting KV cache]", flush=True)
            self.reset()
            prefix = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n" if self.system_prompt else ""
            chunk_str = f"{prefix}<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
            tok_ids = np.array(self.tok.encode(chunk_str, add_special_tokens=False).ids, dtype=np.int32)

        self.lib.hydra7_reset_stats(self.h)
        t_pre = time.perf_counter()
        self.lib.hydra7_prefill_tokens(
            self.h, tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(tok_ids), self.cur_pos, self.p_l0
        )
        ttft = time.perf_counter() - t_pre
        self.cur_pos += len(tok_ids)
        self.hist_ids.extend(int(x) for x in tok_ids)
        self.turn_count += 1

        printer = IncrementalStreamPrinter(self.tok, show_thinking=show_thinking)
        gen_ids: List[int] = []
        first_tok, _ = sample_or_verify_token(
            self.logits_batch[0], None, temp, top_k, top_p, gen_ids, repeat_penalty, self.rng
        )
        gen_ids.append(first_tok)
        self.hist_ids.append(first_tok)
        printer.push(first_tok)
        cur_tok = first_tok

        steps = 0
        drafted_tot = 0
        accepted_tot = 0
        t_dec = time.perf_counter()

        while len(gen_ids) < max_new and cur_tok not in EOS_IDS and self.cur_pos < self.max_ctx - 5:
            steps += 1
            if self.mtp_k == 0 and not self.use_ngram:
                self.lib.hydra7_forward_token(self.h, cur_tok, self.cur_pos, 1, self.p_l0)
                self.cur_pos += 1
                nxt, _ = sample_or_verify_token(
                    self.logits_batch[0], None, temp, top_k, top_p, gen_ids, repeat_penalty, self.rng
                )
                gen_ids.append(nxt)
                self.hist_ids.append(nxt)
                printer.push(nxt)
                cur_tok = nxt
            else:
                k_lim = min(3, max_new - len(gen_ids), self.max_ctx - self.cur_pos - 2)
                if k_lim <= 0:
                    break
                drafts: List[int] = []
                if self.use_ngram:
                    drafts = suffix_ngram_draft(self.hist_ids, max_k=k_lim, min_gram=3)
                if not drafts and self.mtp_k > 0:
                    k_req = min(self.mtp_k, k_lim)
                    if self.mode == "v8" and k_req > 1:
                        k_got = self.lib.hydra7_mtp_draft_adaptive(
                            self.h, cur_tok, self.cur_pos - 1, k_req, self.margin_thresh,
                            self.drafts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        )
                    else:
                        k_got = self.lib.hydra7_mtp_draft(
                            self.h, cur_tok, self.cur_pos - 1, k_req,
                            self.drafts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        )
                    drafts = [int(self.drafts_arr[j]) for j in range(k_got)]
                    if self.use_ngram and len(drafts) < k_lim:
                        ext = suffix_ngram_draft(self.hist_ids + drafts, max_k=k_lim - len(drafts), min_gram=3)
                        if ext:
                            drafts.extend(ext)

                k_got = len(drafts)
                B = 1 + k_got
                self.verify_arr[0] = cur_tok
                for j in range(k_got):
                    self.verify_arr[1 + j] = drafts[j]

                self.lib.hydra7_verify_batch(
                    self.h, self.verify_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, self.cur_pos, self.p_lb
                )

                n_acc = 0
                emitted: List[int] = []
                for u in range(B):
                    draft_u = drafts[u] if u < k_got else None
                    pred, ok = sample_or_verify_token(
                        self.logits_batch[u], draft_u, temp, top_k, top_p, gen_ids + emitted, repeat_penalty, self.rng
                    )
                    emitted.append(pred)
                    n_acc += 1
                    if u < k_got:
                        drafted_tot += 1
                        if ok:
                            accepted_tot += 1
                        else:
                            break

                self.lib.hydra7_commit_batch(self.h, n_acc, self.cur_pos)
                self.cur_pos += n_acc
                stopped = False
                for t in emitted:
                    gen_ids.append(t)
                    self.hist_ids.append(t)
                    printer.push(t)
                    cur_tok = t
                    if t in EOS_IDS or len(gen_ids) >= max_new:
                        stopped = True
                        break
                if stopped:
                    break

        dt_dec = time.perf_counter() - t_dec
        reply = printer.flush()
        n_dec = max(0, len(gen_ids) - 1)
        tps = n_dec / max(dt_dec, 1e-6) if n_dec > 0 else 0.0
        st = self.get_stats()
        tot_h = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        return {
            "reply": reply,
            "n_prompt": len(tok_ids),
            "n_gen": len(gen_ids),
            "ttft_s": ttft,
            "dec_s": dt_dec,
            "tps": tps,
            "steps": steps,
            "drafted": drafted_tot,
            "accepted": accepted_tot,
            "t1_pct": 100.0 * st.tier1_vram_hits / tot_h,
            "t2_pct": 100.0 * st.tier2_ram_hits / tot_h,
            "t3_pct": 100.0 * st.tier3_nvme_misses / tot_h,
            "vram_gb": st.vram_bytes / (1024 ** 3),
            "ram_gb": self.proc.memory_info().rss / (1024 ** 3),
        }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="HYDRA v11.3 / v7.3 — Direct Zero-SDK Chat for Qwen4-35B-A3B-Uncensored")
    ap.add_argument("--mode", choices=["v8", "v7"], default="v8", help="v8 = HYDRA v11.3 (VQ512+Q4Core+T1=1960+AdaptiveSpec), v7 = lossless AD-Q4_K_M")
    ap.add_argument("--sparse_k", type=int, default=256, help="HYDRA v8 active down_proj neurons out of 512 (192, 256, or 512)")
    ap.add_argument("--tail_thresh", type=float, default=0.11, help="Tier-Aware tail pruning threshold on T2/T3 k>=4 (0.0=exact Top-8, 0.11=4/4 EXACT fast)")
    ap.add_argument("--margin_thresh", type=float, default=2.2, help="Logit margin threshold for adaptive MTP-2/3 extension")
    ap.add_argument("--no_ngram", action="store_true", help="Disable zero-cost lossless suffix-ngram speculative drafting")
    ap.add_argument("--max_ctx", type=int, default=2048)
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0, help="0.0 = greedy, >0 = lossless speculative sampling")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--repeat_penalty", type=float, default=1.0)
    ap.add_argument("--mtp_k", type=int, default=1, choices=[0, 1, 2, 3], help="Max MTP blk.40 draft depth (default 1 = fastest NG+MTP1; 2 = adaptive margin-gated)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--system", type=str, default="")
    ap.add_argument("--show_thinking", action="store_true")
    ap.add_argument("--once", type=str, default="")
    args = ap.parse_args()

    session = Hydra7ChatSession(
        mode=args.mode,
        max_ctx=args.max_ctx,
        threads=args.threads,
        mtp_k=args.mtp_k,
        sparse_k=args.sparse_k,
        tail_thresh=args.tail_thresh,
        margin_thresh=args.margin_thresh,
        use_ngram=(not args.no_ngram),
        system_prompt=args.system,
    )
    st0 = session.get_stats()
    try:
        ng_tag = "+NG" if session.use_ngram else ""
        tag = f"HYDRA v11.3 (VQ512+Q4Core+th={session.tail_thresh:.2f}+MTP{session.mtp_k}{ng_tag})" if args.mode == "v8" else f"HYDRA v7.3 (AD-Q4_K_M+MTP{session.mtp_k}{ng_tag})"
        print("=========================================================================")
        print(f"  {tag} — QWEN4-35B-A3B-UNCENSORED")
        print(
            f"  Ready in {session.load_s:.1f}s | Prewarmed {session.prewarmed}/10240 experts | "
            f"VRAM={st0.vram_bytes/1024**3:.2f} GiB (Vega 8 = 0%) | RAM={session.proc.memory_info().rss/1024**3:.2f} GiB"
        )
        print("  Commands: '/reset' clear KV | '/think' toggle thinking | '/stats' cache info | 'exit' quit")
        print("=========================================================================", flush=True)

        show_think = args.show_thinking

        def run_turn(msg: str) -> None:
            info = session.generate_turn(
                msg,
                max_new=args.max_new,
                temp=args.temp,
                top_k=args.top_k,
                top_p=args.top_p,
                repeat_penalty=args.repeat_penalty,
                show_thinking=show_think,
            )
            acc_str = f" | MTP={info['accepted']}/{info['drafted']} ({100*info['accepted']/max(1,info['drafted']):.0f}%)" if info["drafted"] > 0 else ""
            ver = "HYDRA v8" if args.mode == "v8" else "HYDRA v7.3"
            print(
                f"\n\n  [{ver}] {info['n_gen']} tok | {info['tps']:.2f} tok/s | TTFT={info['ttft_s']:.2f}s{acc_str} | "
                f"T1={info['t1_pct']:.1f}% T2={info['t2_pct']:.1f}% T3={info['t3_pct']:.1f}% | "
                f"VRAM={info['vram_gb']:.2f}G RAM={info['ram_gb']:.2f}G | ctx={session.cur_pos}/{session.max_ctx}\n",
                flush=True,
            )

        if args.once:
            run_turn(args.once)
            return

        while True:
            try:
                user_msg = input("[Prompt] > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_msg:
                continue
            low = user_msg.lower()
            if low in ("exit", "quit", "/exit"):
                break
            if low == "/reset":
                session.reset()
                print("  [KV cache & DeltaNet state cleared]\n")
                continue
            if low == "/think":
                show_think = not show_think
                print(f"  [show_thinking = {show_think}]\n")
                continue
            if low == "/stats":
                st = session.get_stats()
                tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
                print(
                    f"  [Stats] ctx={session.cur_pos}/{session.max_ctx} | "
                    f"T1={100*st.tier1_vram_hits/tot:.1f}% T2={100*st.tier2_ram_hits/tot:.1f}% T3={100*st.tier3_nvme_misses/tot:.1f}% | "
                    f"promos={st.promotions} | VRAM={st.vram_bytes/1024**3:.2f}G RAM={session.proc.memory_info().rss/1024**3:.2f}G\n"
                )
                continue
            run_turn(user_msg)
    finally:
        session.close()


if __name__ == "__main__":
    main()
