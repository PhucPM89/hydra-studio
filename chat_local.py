from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from exp4a_real_qwen_engine import (
    BIN_Q4,
    BIN_T158,
    DLL_PATH,
    LOCAL_MODEL_DIR,
    MODEL_ID,
    PRUNED_IDS_PATH,
    load_engine_lib,
)

FEW_SHOT_CHAT_PREFIX = (
    "Dưới đây là cuộc trò chuyện trực tiếp, ngắn gọn và chính xác giữa Người dùng và Trợ lý kỹ thuật.\n\n"
    "Người dùng: Xin chào!\n"
    "Trợ lý: Chào bạn! Bạn cần mình hỗ trợ vấn đề gì về lập trình hay hệ thống?\n\n"
    "Người dùng: RAM và CPU khác nhau điểm gì chính?\n"
    "Trợ lý: CPU là bộ xử lý trung tâm thực hiện phép tính và điều khiển lệnh, còn RAM là bộ nhớ tạm lưu dữ liệu và chương trình đang chạy để CPU truy xuất nhanh.\n\n"
)

STOP_SEQUENCES = ("\nNgười dùng:", "\nUser:", "<|im_end|>", "<|endoftext|>")

def sample_next_token(
    logits: np.ndarray,
    recent_ids: list[int],
    temperature: float = 0.6,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
) -> int:

    scores = logits.astype(np.float64, copy=True)
    if rep_penalty > 1.0 and recent_ids:
        for idx in set(recent_ids[-64:]):
            if 0 <= idx < len(scores):
                scores[idx] = scores[idx] / rep_penalty if scores[idx] > 0 else scores[idx] * rep_penalty

    if temperature <= 1e-4:
        return int(np.argmax(scores))

    scores /= temperature
    scores -= scores.max()
    probs = np.exp(scores)
    probs /= probs.sum()

    order = np.argsort(probs)[::-1]
    cdf = np.cumsum(probs[order])
    cutoff = int(np.searchsorted(cdf, top_p)) + 1
    top_idx = order[:cutoff]
    top_probs = probs[top_idx]
    top_probs /= top_probs.sum()
    return int(np.random.choice(top_idx, p=top_probs))

def find_stop_pos(text: str, stop_seqs: tuple[str, ...]) -> int:

    best = -1
    for s in stop_seqs:
        idx = text.find(s)
        if idx != -1 and (best == -1 or idx < best):
            best = idx
    return best

def run_single_turn(
    lib,
    handle,
    tokenizer,
    keep_ids: np.ndarray,
    logits_buf: np.ndarray,
    prompt_chunk: str,
    cur_pos: int,
    max_new_tokens: int,
    temp: float,
    top_p: float,
    stop_seqs: tuple[str, ...],
    stream_out: bool = True,
) -> tuple[str, int, float, float, int]:

    logits_ptr = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    p_ids = np.array(tokenizer.encode(prompt_chunk, add_special_tokens=False), dtype=np.int32)
    p_len = len(p_ids)

    t0 = time.perf_counter()
    lib.qwen_engine_prefill_tokens(
        handle,
        p_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        p_len,
        cur_pos,
        logits_ptr,
    )
    cur_pos += p_len

    recent_pruned: list[int] = []
    next_pruned = sample_next_token(logits_buf, recent_pruned, temp, top_p)
    recent_pruned.append(next_pruned)
    next_tid = int(keep_ids[next_pruned])
    ttft_s = time.perf_counter() - t0

    gen_ids = [next_tid]
    printed_len = 0
    max_stop_len = max((len(s) for s in stop_seqs), default=0)

    def emit_safe(final: bool = False) -> bool:

        nonlocal printed_len
        full = tokenizer.decode(gen_ids, skip_special_tokens=False)
        if not final and full.endswith("\ufffd"):
            return False

        stop_at = find_stop_pos(full, stop_seqs)
        if stop_at != -1:
            safe = full[:stop_at]
            if stream_out and len(safe) > printed_len:
                sys.stdout.write(safe[printed_len:])
                sys.stdout.flush()
                printed_len = len(safe)
            return True

        safe_end = len(full) if final else max(printed_len, len(full) - max_stop_len)
        if stream_out and safe_end > printed_len:
            sys.stdout.write(full[printed_len:safe_end])
            sys.stdout.flush()
            printed_len = safe_end
        return False

    stopped = False
    if next_tid == tokenizer.eos_token_id or emit_safe(final=False):
        stopped = True

    t_dec = time.perf_counter()
    n_dec = 0
    if not stopped:
        for _ in range(max_new_tokens - 1):
            lib.qwen_engine_forward_token(handle, next_tid, cur_pos, 1, logits_ptr)
            cur_pos += 1
            n_dec += 1

            next_pruned = sample_next_token(logits_buf, recent_pruned, temp, top_p)
            recent_pruned.append(next_pruned)
            next_tid = int(keep_ids[next_pruned])
            if next_tid == tokenizer.eos_token_id:
                break
            gen_ids.append(next_tid)
            if emit_safe(final=False):
                stopped = True
                break

    dec_s = max(1e-6, time.perf_counter() - t_dec)
    if not stopped:
        emit_safe(final=True)

    full_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    stop_at = find_stop_pos(full_text, stop_seqs)
    clean_text = full_text[:stop_at] if stop_at != -1 else full_text
    tps = (n_dec / dec_s) if n_dec > 0 else 0.0
    return clean_text.strip(), cur_pos, ttft_s, tps, len(gen_ids)

def main():
    parser = argparse.ArgumentParser(description="Chạy trực tiếp Qwen2.5-1.5B trên Engine C++ AVX2 (0% GPU)")
    parser.add_argument("--mode", choices=["q4", "t158"], default="q4")
    parser.add_argument("--bin", type=str, default="", help="Đường dẫn file .bin tùy chọn")
    parser.add_argument("--chat", action="store_true", help="Bật chế độ Chat đa lượt (Few-Shot cho Base Model)")
    parser.add_argument("--sft", action="store_true", help="Bật chế độ Chat chuẩn ChatML (cho model ĐÃ SFT trên Kaggle)")
    parser.add_argument("--once", type=str, default="", help="Chạy 1 câu hỏi duy nhất rồi thoát (tiện để test tự động)")
    parser.add_argument("--max_tokens", type=int, default=160)
    parser.add_argument("--temp", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_ctx", type=int, default=2048)
    args = parser.parse_args()

    bin_path = Path(args.bin) if args.bin else (BIN_Q4 if args.mode == "q4" else BIN_T158)
    assert bin_path.exists(), f"Chưa có file {bin_path}! Hãy chạy `python exp4a_real_qwen_engine.py` trước."

    lib = load_engine_lib(DLL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
    keep_ids = np.load(PRUNED_IDS_PATH)
    V_pruned = len(keep_ids)

    t0 = time.perf_counter()
    handle = lib.qwen_engine_load(str(bin_path).encode("utf-8"), args.max_ctx)
    assert handle, "Lỗi nạp Engine C++!"
    load_s = time.perf_counter() - t0

    logits_buf = np.empty(V_pruned, dtype=np.float32)
    logits_ptr = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    cur_pos = 0

    mode_name = "CHAT SFT (ChatML)" if args.sft else ("CHAT FEW-SHOT (Base + KV-Cache)" if args.chat else "BASE COMPLETION")
    print("=========================================================================")
    print(f"  SRAM-PLASTIC LOCAL ENGINE (0% GPU!) — {bin_path.name}")
    print(f"  Chế độ: {mode_name} | Nạp: {load_s:.2f}s | Vocab: {V_pruned:,}")
    print("=========================================================================")

    if args.chat and not args.sft:
        t_p = time.perf_counter()
        prefix_ids = np.array(tokenizer.encode(FEW_SHOT_CHAT_PREFIX, add_special_tokens=False), dtype=np.int32)
        lib.qwen_engine_prefill_tokens(
            handle,
            prefix_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(prefix_ids),
            0,
            logits_ptr,
        )
        cur_pos = len(prefix_ids)
        print(f"  [KV-Cache] Đã nạp sẵn {cur_pos} token ngữ cảnh Chat trong {time.perf_counter()-t_p:.2f}s (gõ 'reset' để xóa nhớ, 'exit' để thoát).")

    try:
        while True:
            if args.once:
                user_in = args.once
            else:
                try:
                    user_in = input("\n[Bạn] > ")
                except EOFError:
                    break

            if not user_in.strip() or user_in.strip().lower() in ("exit", "quit"):
                break
            if user_in.strip().lower() == "reset":
                cur_pos = 0
                if args.chat and not args.sft:
                    prefix_ids = np.array(tokenizer.encode(FEW_SHOT_CHAT_PREFIX, add_special_tokens=False), dtype=np.int32)
                    lib.qwen_engine_prefill_tokens(handle, prefix_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(prefix_ids), 0, logits_ptr)
                    cur_pos = len(prefix_ids)
                print("  [Hệ thống] Đã reset bộ nhớ hội thoại.")
                continue

            if args.sft:
                chunk = f"<|im_start|>user\n{user_in.strip()}<|im_end|>\n<|im_start|>assistant\n"
                stops = ("<|im_end|>", "<|endoftext|>")
            elif args.chat:

                chunk = f"Người dùng: {user_in.strip()}\nTrợ lý:"
                stops = STOP_SEQUENCES
            else:

                cur_pos = 0
                chunk = user_in
                stops = ("<|endoftext|>",)

            if cur_pos + len(tokenizer.encode(chunk)) + args.max_tokens >= args.max_ctx:
                print("  [Cảnh báo] Sắp chạm ngưỡng max_ctx -> tự động reset KV-Cache.")
                cur_pos = 0

            print("\n[AI] > ", end="", flush=True)
            clean_reply, new_pos, ttft_s, tps, n_tok = run_single_turn(
                lib, handle, tokenizer, keep_ids, logits_buf,
                chunk, cur_pos, args.max_tokens, args.temp, args.top_p, stops, stream_out=True,
            )

            if args.chat and not args.sft:

                tail_ids = np.array(tokenizer.encode("\n\n", add_special_tokens=False), dtype=np.int32)
                lib.qwen_engine_prefill_tokens(handle, tail_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(tail_ids), new_pos, logits_ptr)
                cur_pos = new_pos + len(tail_ids)
            elif args.sft:
                tail_ids = np.array(tokenizer.encode("<|im_end|>\n", add_special_tokens=False), dtype=np.int32)
                lib.qwen_engine_prefill_tokens(handle, tail_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(tail_ids), new_pos, logits_ptr)
                cur_pos = new_pos + len(tail_ids)
            else:
                cur_pos = 0

            print(f"\n\n  [Thống kê thật] TTFT = {ttft_s:.2f}s | Decode = {tps:.1f} tok/s | Context đã dùng: {cur_pos}/{args.max_ctx}")
            if args.once:
                break
    finally:
        lib.qwen_engine_free(handle)

if __name__ == "__main__":
    main()
