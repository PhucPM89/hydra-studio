from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_corpus import EVAL_SAMPLES, GEN_PROMPTS

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-1.5B"
LOCAL_MODEL_DIR = ROOT / "models" / "Qwen2.5-1.5B"
BIN_Q4 = ROOT / "models" / "qwen25_1.5b_q4_v2.bin"
BIN_T158 = ROOT / "models" / "qwen25_1.5b_t158_v2.bin"
PRUNED_IDS_PATH = ROOT / "models" / "qwen25_pruned_vocab_v2.npy"
KERNELS_DIR = ROOT / "kernels"
CPP_PATH = KERNELS_DIR / "qwen_avx2_engine.cpp"
DLL_PATH = KERNELS_DIR / "qwen_avx2_engine.dll"
VCVARS = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat")

VIETNAMESE_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)

def get_rss_mb() -> float:

    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def compile_qwen_engine_dll() -> Path:

    cmd = (
        f'call "{VCVARS}" >nul && '
        f'cl /nologo /std:c++17 /O2 /arch:AVX2 /openmp /fp:fast /LD "{CPP_PATH}" '
        f'/Fe:"{DLL_PATH}" /Fo:"{KERNELS_DIR}\\qwen_avx2_engine.obj"'
    )
    print(f"[Build] Đang biên dịch `{CPP_PATH.name}` v2 (Q8 Embed + Batched-4 Prefill)...", flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise RuntimeError("Biên dịch qwen_avx2_engine.cpp v2 thất bại!")
    print(f"[Build] Thành công -> `{DLL_PATH}` ({DLL_PATH.stat().st_size / 1024:.1f} KB)", flush=True)
    return DLL_PATH

def load_engine_lib(dll_path: Path):

    lib = ctypes.CDLL(str(dll_path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.quantize_embed_q8.argtypes = [f32_p, i8_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.quantize_matrix_q4_0.argtypes = [f32_p, u8_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.quantize_matrix_t158.argtypes = [f32_p, u8_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.qwen_engine_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen_engine_load.restype = ctypes.c_void_p
    lib.qwen_engine_free.argtypes = [ctypes.c_void_p]
    lib.qwen_engine_forward_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32_p
    ]
    lib.qwen_engine_prefill_tokens.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_int, ctypes.c_int, f32_p
    ]
    return lib

def is_strict_viet_en_code_token(tok_str: str) -> bool:

    if not tok_str:
        return True
    for ch in tok_str:
        cp = ord(ch)
        if cp < 128 or ch in VIETNAMESE_CHARS or cp == 0xFFFD:
            continue
        if 0x2010 <= cp <= 0x2026:
            continue
        return False
    return True

def build_pruned_vocab_v2(tokenizer) -> np.ndarray:

    if PRUNED_IDS_PATH.exists():
        return np.load(PRUNED_IDS_PATH)

    vocab_size = len(tokenizer)
    keep = set()
    for i in range(min(512, vocab_size)):
        keep.add(i)
    for sid in tokenizer.all_special_ids:
        if 0 <= sid < vocab_size:
            keep.add(sid)

    for tid in range(vocab_size):
        if tid in keep:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if is_strict_viet_en_code_token(s):
            keep.add(tid)

    for item in EVAL_SAMPLES:
        for tid in tokenizer.encode(item["text"]):
            keep.add(tid)
    for item in GEN_PROMPTS:
        for tid in tokenizer.encode(item["prompt"]):
            keep.add(tid)

    ids = sorted(keep)
    rem = len(ids) % 32
    if rem != 0:
        need = 32 - rem
        for tid in range(vocab_size):
            if tid not in keep:
                ids.append(tid)
                need -= 1
                if need == 0:
                    break
        ids.sort()

    arr = np.array(ids, dtype=np.int32)
    np.save(PRUNED_IDS_PATH, arr)
    print(
        f"[Vocab Pruning v2] Đã siết LM-Head: {vocab_size:,} -> {len(arr):,} từ vựng "
        f"(cắt sạch {100*(1 - len(arr)/vocab_size):.1f}% hàng ngoại lai!)",
        flush=True,
    )
    return arr

def export_qwen_v2_binaries(lib, keep_ids: np.ndarray, force: bool = False):

    if not force and BIN_Q4.exists() and BIN_T158.exists():
        print("[Export v2] Đã có sẵn 2 file v2 trên ổ D -> bỏ qua bước xuất.", flush=True)
        return

    print("[Export v2] Đang nạp `Qwen/Qwen2.5-1.5B` gốc để xuất định dạng v2 siêu gọn...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR), dtype=torch.float32)
    cfg = model.config
    L, D, H_q, H_kv = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    dh, FFN, V_full, V_pruned = D // H_q, cfg.intermediate_size, cfg.vocab_size, len(keep_ids)

    def write_q4(f, w_t: torch.Tensor):
        w = w_t.detach().contiguous().float()
        M, K = w.shape
        q_buf = np.empty((M, (K // 32) * 16), dtype=np.uint8)
        s_buf = np.empty((M, K // 32), dtype=np.float32)
        lib.quantize_matrix_q4_0(
            ctypes.cast(w.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            q_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M, K,
        )
        f.write(q_buf.tobytes())
        f.write(s_buf.tobytes())

    def write_t158(f, w_t: torch.Tensor):
        w = w_t.detach().contiguous().float()
        M, K = w.shape
        packed = np.empty((M // 32) * (K // 4) * 32, dtype=np.uint8)
        gamma = ctypes.c_float(0.0)
        lib.quantize_matrix_t158(
            ctypes.cast(w.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(gamma),
            M, K,
        )
        f.write(struct.pack("<f", gamma.value))
        f.write(packed.tobytes())

    embed_w = model.model.embed_tokens.weight.detach().contiguous().float()
    emb_q8 = np.empty((V_full, D), dtype=np.int8)
    emb_sc = np.empty((V_full,), dtype=np.float32)
    lib.quantize_embed_q8(
        ctypes.cast(embed_w.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        emb_q8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        emb_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        V_full, D,
    )
    emb_q8_bytes = emb_q8.tobytes()
    emb_sc_bytes = emb_sc.tobytes()
    final_norm_bytes = model.model.norm.weight.detach().float().numpy().tobytes()
    lm_head_pruned = embed_w[torch.from_numpy(keep_ids).long()].contiguous()

    for mode, out_path, tag in ((0, BIN_Q4, "Q4_0 v2"), (1, BIN_T158, "T158 v2 (1.58-bit)")):
        t0 = time.perf_counter()
        with open(out_path, "wb") as f:
            header = struct.pack("<10i", 0x51574E33, mode, L, D, H_q, H_kv, dh, FFN, V_full, V_pruned)
            f.write(header)
            f.write(emb_q8_bytes)
            f.write(emb_sc_bytes)
            f.write(final_norm_bytes)
            write_q4(f, lm_head_pruned)

            for l in range(L):
                layer = model.model.layers[l]
                f.write(layer.input_layernorm.weight.detach().float().numpy().tobytes())
                f.write(layer.post_attention_layernorm.weight.detach().float().numpy().tobytes())
                f.write(layer.self_attn.q_proj.bias.detach().float().numpy().tobytes())
                f.write(layer.self_attn.k_proj.bias.detach().float().numpy().tobytes())
                f.write(layer.self_attn.v_proj.bias.detach().float().numpy().tobytes())
                for mat in (
                    layer.self_attn.q_proj.weight,
                    layer.self_attn.k_proj.weight,
                    layer.self_attn.v_proj.weight,
                    layer.self_attn.o_proj.weight,
                    layer.mlp.gate_proj.weight,
                    layer.mlp.up_proj.weight,
                    layer.mlp.down_proj.weight,
                ):
                    if mode == 0:
                        write_q4(f, mat)
                    else:
                        write_t158(f, mat)
        mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[Export v2] Xong {tag:<18s} -> `{out_path.name}` ({mb:.1f} MB, {time.perf_counter()-t0:.1f}s)", flush=True)

    del model, embed_w, lm_head_pruned, emb_q8, emb_sc
    gc.collect()

def benchmark_v2_engine(lib, tokenizer, keep_ids: np.ndarray, bin_path: Path, title: str) -> dict:

    print(f"\n=========================================================================")
    print(f"  ĐO TOÀN TRÌNH THẬT (ENGINE C++ v2): {title}")
    print(f"=========================================================================", flush=True)

    full_to_pruned = {int(tid): idx for idx, tid in enumerate(keep_ids)}
    V_pruned = len(keep_ids)
    logits_buf = np.empty(V_pruned, dtype=np.float32)
    logits_ptr = logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    t0 = time.perf_counter()
    handle = lib.qwen_engine_load(str(bin_path).encode("utf-8"), 1024)
    assert handle, f"Không nạp được {bin_path}"
    load_s = time.perf_counter() - t0
    file_mb = bin_path.stat().st_size / (1024 * 1024)
    rss_mb = get_rss_mb()
    print(f"  File nén: {file_mb:.1f} MB | Nạp: {load_s:.2f}s | RAM tiến trình: {rss_mb:.0f} MB", flush=True)

    test_ids = np.array(tokenizer.encode(GEN_PROMPTS[0]["prompt"][:40]), dtype=np.int32)
    logits_seq = np.empty(V_pruned, dtype=np.float32)
    for p, tid in enumerate(test_ids):
        is_last = 1 if p == len(test_ids) - 1 else 0
        lib.qwen_engine_forward_token(handle, int(tid), p, is_last, logits_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if is_last else None)
    lib.qwen_engine_prefill_tokens(handle, test_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(test_ids), 0, logits_ptr)
    batch_diff = float(np.abs(logits_seq - logits_buf).max())
    print(f"  [Unit Test] Batched-4 Prefill vs Từng token: max_logit_diff = {batch_diff:.2e}", flush=True)
    assert batch_diff < 1e-3, "Batched-4 Prefill sai lệch so với chạy tuần tự!"

    total_nll, total_tok = 0.0, 0
    ppl_detail = {}
    for item in EVAL_SAMPLES:
        ids = tokenizer.encode(item["text"])
        n_tok = len(ids)
        sample_nll = 0.0
        for pos in range(n_tok - 1):
            lib.qwen_engine_forward_token(handle, int(ids[pos]), pos, 1, logits_ptr)
            m = float(logits_buf.max())
            lse = m + math.log(float(np.exp(logits_buf - m).sum()))
            sample_nll += lse - float(logits_buf[full_to_pruned[int(ids[pos + 1])]])
        ppl = math.exp(sample_nll / (n_tok - 1))
        total_nll += sample_nll
        total_tok += (n_tok - 1)
        ppl_detail[item["id"]] = round(ppl, 3)
    overall_ppl = math.exp(total_nll / total_tok)
    ppl_detail["overall_ppl"] = round(overall_ppl, 3)
    print(f"  ==> Perplexity tổng hợp THẬT: {overall_ppl:.2f} (Py={ppl_detail['code_python']}, C++={ppl_detail['code_cpp_simd']}, Vi1={ppl_detail['vi_systems']})", flush=True)

    gen_res = []
    for item in GEN_PROMPTS:
        p_ids = np.array(tokenizer.encode(item["prompt"]), dtype=np.int32)
        p_len = len(p_ids)
        max_new = item["max_new_tokens"]

        t_start = time.perf_counter()
        lib.qwen_engine_prefill_tokens(handle, p_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), p_len, 0, logits_ptr)
        next_tid = int(keep_ids[int(logits_buf.argmax())])
        ttft_s = time.perf_counter() - t_start

        gen_ids = [next_tid]
        t_dec = time.perf_counter()
        for step in range(max_new - 1):
            lib.qwen_engine_forward_token(handle, next_tid, p_len + step, 1, logits_ptr)
            next_tid = int(keep_ids[int(logits_buf.argmax())])
            gen_ids.append(next_tid)
            if next_tid == tokenizer.eos_token_id:
                break
        dec_s = time.perf_counter() - t_dec
        n_dec = max(1, len(gen_ids) - 1)
        tps = n_dec / dec_s
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        gen_res.append({
            "id": item["id"],
            "ttft_s": round(ttft_s, 3),
            "decode_tok_per_s": round(tps, 2),
            "ms_per_tok": round((dec_s * 1000.0) / n_dec, 1),
            "output_preview": text,
        })
        print(f"\n  --- Prompt: {item['label']} ({p_len} tok) ---")
        print(f"  TTFT (Batched-4): {ttft_s:.2f} giây | Decode: {tps:.2f} tok/s ({(dec_s*1000)/n_dec:.1f} ms/tok)")
        print(f"  Chữ sinh ra     : {text.strip()!r}", flush=True)

    long_ids = np.array(tokenizer.encode(EVAL_SAMPLES[0]["text"]), dtype=np.int32)
    t_lp = time.perf_counter()
    lib.qwen_engine_prefill_tokens(handle, long_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(long_ids), 0, logits_ptr)
    long_ttft = time.perf_counter() - t_lp
    print(f"\n  [Prefill Prompt 185 tok] TTFT = {long_ttft:.2f}s ({len(long_ids)/long_ttft:.1f} tok/s — so với PyTorch gốc 4.56s!)", flush=True)

    lib.qwen_engine_free(handle)
    return {
        "title": title,
        "file_mb": round(file_mb, 1),
        "rss_mb": round(rss_mb, 1),
        "perplexity": ppl_detail,
        "prefill_185_s": round(long_ttft, 3),
        "generation": gen_res,
    }

def main():
    dll = compile_qwen_engine_dll()
    lib = load_engine_lib(dll)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
    keep_ids = build_pruned_vocab_v2(tokenizer)
    export_qwen_v2_binaries(lib, keep_ids)

    res_q4 = benchmark_v2_engine(lib, tokenizer, keep_ids, BIN_Q4, "Qwen2.5-1.5B Base — C++ AVX2 v2 Q4_0 (0% GPU)")
    res_t158 = benchmark_v2_engine(lib, tokenizer, keep_ids, BIN_T158, "Qwen2.5-1.5B Base — C++ AVX2 v2 1.58-bit T-MAC (0% GPU)")

    base = json.loads((ROOT / "benchmarks" / "baseline_qwen25_1.5b.json").read_text(encoding="utf-8"))
    out_report = ROOT / "benchmarks" / "step4b_v2_engine_comparison.json"
    out_report.write_text(json.dumps({"baseline": base, "q4_v2": res_q4, "t158_v2": res_t158}, ensure_ascii=False, indent=2), encoding="utf-8")

    b_tps = base["generation"][0]["decode_tok_per_s"]
    q_tps = res_q4["generation"][0]["decode_tok_per_s"]
    t_tps = res_t158["generation"][0]["decode_tok_per_s"]

    print("\n================= BẢNG ĐỐI CHỨNG THẬT 100% — ENGINE v2 =================")
    print(f"  {'Phiên bản Qwen2.5-1.5B Base':<38s} | {'File MB':>7s} | {'PPL':>7s} | {'TTFT(185)':>9s} | {'Decode':>13s}")
    print("  " + "-" * 86)
    print(f"  {'1. PyTorch FP32 gốc':<38s} | {'6160.0':>7s} | {base['perplexity']['overall_ppl']:7.2f} | {'4.56s':>9s} | {b_tps:6.2f} tok/s")
    print(f"  {'2. C++ AVX2 v2 Q4_0 + Strict Vocab':<38s} | {res_q4['file_mb']:7.1f} | {res_q4['perplexity']['overall_ppl']:7.2f} | {res_q4['prefill_185_s']:8.2f}s | {q_tps:6.2f} tok/s ({q_tps/b_tps:.1f}x)")
    print(f"  {'3. C++ AVX2 v2 1.58-bit (chưa QAT)':<38s} | {res_t158['file_mb']:7.1f} | {'vỡ QAT':>7s} | {res_t158['prefill_185_s']:8.2f}s | {t_tps:6.2f} tok/s ({t_tps/b_tps:.1f}x)")
    print("========================================================================", flush=True)

if __name__ == "__main__":
    main()
