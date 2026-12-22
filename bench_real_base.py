from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_corpus import EVAL_SAMPLES, GEN_PROMPTS

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-1.5B"
LOCAL_MODEL_DIR = ROOT / "models" / "Qwen2.5-1.5B"
BENCH_DIR = ROOT / "benchmarks"

def get_rss_mb() -> float:

    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def load_real_base_model():

    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Đang kiểm tra / nạp model BASE nguyên sơ: `{MODEL_ID}`")
    print(f"      Thư mục lưu trên ổ D: `{LOCAL_MODEL_DIR}`", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
    t0 = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        cache_dir=str(LOCAL_MODEL_DIR),
        dtype=torch.float32,
    )
    model.eval()
    load_s = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    cfg = model.config
    print(
        f"      Nạp xong trong {load_s:.1f}s | {n_params/1e9:.2f}B tham số | "
        f"L={cfg.num_hidden_layers}, D={cfg.hidden_size}, FFN={cfg.intermediate_size}, "
        f"Vocab={cfg.vocab_size:,} | RAM hiện tại: {get_rss_mb():.0f} MB",
        flush=True,
    )
    return tokenizer, model

@torch.no_grad()
def eval_real_perplexity(tokenizer, model) -> dict:

    print("\n[2/4] Đang đo chất lượng thật (Perplexity trên Tiếng Việt + Python + C++)...", flush=True)
    results = {}
    total_nll = 0.0
    total_tokens = 0

    for item in EVAL_SAMPLES:
        enc = tokenizer(item["text"], return_tensors="pt")
        input_ids = enc["input_ids"]
        n_tok = input_ids.shape[1]

        t0 = time.perf_counter()
        out = model(input_ids=input_ids)
        dt = time.perf_counter() - t0

        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        ).item()

        n_pred = shift_labels.numel()
        ppl = math.exp(loss / n_pred)
        total_nll += loss
        total_tokens += n_pred
        results[item["id"]] = {"tokens": n_tok, "ppl": round(ppl, 3), "prefill_s": round(dt, 3)}
        print(
            f"      - {item['lang']:<34s} | {n_tok:3d} tok | PPL = {ppl:6.2f} | prefill = {dt:.2f}s",
            flush=True,
        )

    avg_ppl = math.exp(total_nll / total_tokens)
    results["overall_ppl"] = round(avg_ppl, 3)
    print(f"      ==> Perplexity tổng hợp (Baseline gốc): {avg_ppl:.2f}", flush=True)
    return results

@torch.no_grad()
def bench_real_generation(tokenizer, model) -> list[dict]:

    print("\n[3/4] Đang đo tốc độ sinh chữ thật (End-to-End: Tokenizer + 28 tầng + LM-Head 151K)...", flush=True)
    gen_records = []

    for item in GEN_PROMPTS:
        input_ids = tokenizer(item["prompt"], return_tensors="pt")["input_ids"]
        prompt_len = input_ids.shape[1]
        max_new = item["max_new_tokens"]

        t_start = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        past_kv = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ttft_s = time.perf_counter() - t_start

        generated_ids = [next_token.item()]

        t_dec_start = time.perf_counter()
        for _ in range(max_new - 1):
            out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tok_id = next_token.item()
            generated_ids.append(tok_id)
            if tok_id == tokenizer.eos_token_id:
                break
        dec_elapsed = time.perf_counter() - t_dec_start
        n_dec = max(1, len(generated_ids) - 1)
        decode_tps = n_dec / dec_elapsed
        ms_per_tok = (dec_elapsed * 1000.0) / n_dec

        gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        rec = {
            "id": item["id"],
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated_ids),
            "ttft_s": round(ttft_s, 3),
            "decode_tok_per_s": round(decode_tps, 2),
            "ms_per_tok": round(ms_per_tok, 1),
            "peak_rss_mb": round(get_rss_mb(), 1),
            "output_preview": gen_text,
        }
        gen_records.append(rec)

        print(f"\n      --- Prompt: {item['label']} ({prompt_len} tok đầu vào) ---")
        print(f"      TTFT (chữ đầu) : {ttft_s:.2f} giây")
        print(f"      Decode thật    : {decode_tps:.2f} tokens/giây ({ms_per_tok:.1f} ms/token)")
        print(f"      RAM RSS thật   : {rec['peak_rss_mb']:.0f} MB")
        print(f"      Văn bản sinh ra:\n      >>> {gen_text.strip()!r}", flush=True)

    return gen_records

def main():

    torch.set_num_threads(8)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    print("=========================================================================")
    print("  MỐC CHUẨN THẬT 100% — Qwen2.5-1.5B BASE (Nguyên sơ, 0% RLHF, PyTorch CPU)")
    print("=========================================================================", flush=True)

    tokenizer, model = load_real_base_model()
    ppl_res = eval_real_perplexity(tokenizer, model)
    gen_res = bench_real_generation(tokenizer, model)

    report = {
        "model_id": MODEL_ID,
        "dtype": "float32",
        "device": "CPU (AMD Ryzen 7 5800H, 8 threads)",
        "peak_rss_mb": round(get_rss_mb(), 1),
        "perplexity": ppl_res,
        "generation": gen_res,
    }
    out_file = BENCH_DIR / "baseline_qwen25_1.5b.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[4/4] Đã lưu mốc chuẩn thật tại: `{out_file}`", flush=True)

if __name__ == "__main__":
    main()
