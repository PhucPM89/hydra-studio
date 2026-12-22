from __future__ import annotations

import argparse
import ctypes
import struct
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp4a_real_qwen_engine import (
    DLL_PATH,
    LOCAL_MODEL_DIR,
    MODEL_ID,
    PRUNED_IDS_PATH,
    benchmark_v2_engine,
    load_engine_lib,
)
from kaggle_distill_158 import convert_qwen_to_158_qat

ROOT = Path(__file__).resolve().parent

def export_distilled_checkpoint(ckpt_path: Path, out_bin: Path):

    lib = load_engine_lib(DLL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
    keep_ids = np.load(PRUNED_IDS_PATH)

    print(f"[1/3] Đang nạp khung kiến trúc `Qwen2.5-1.5B` + áp trọng số chưng cất từ `{ckpt_path}`...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR), dtype=torch.float32)
    convert_qwen_to_158_qat(model)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["student"] if "student" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"      Đã nạp checkpoint (step={ckpt.get('step', '?')}, missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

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

    print(f"[2/3] Đang đóng gói 28 tầng 1.58-bit T-MAC -> `{out_bin}`...", flush=True)
    t0 = time.perf_counter()
    embed_w = model.model.embed_tokens.weight.detach().contiguous().float()
    emb_q8 = np.empty((V_full, D), dtype=np.int8)
    emb_sc = np.empty((V_full,), dtype=np.float32)
    lib.quantize_embed_q8(
        ctypes.cast(embed_w.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        emb_q8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        emb_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        V_full, D,
    )
    lm_head_pruned = embed_w[torch.from_numpy(keep_ids).long()].contiguous()

    with open(out_bin, "wb") as f:
        header = struct.pack("<10i", 0x51574E33, 1, L, D, H_q, H_kv, dh, FFN, V_full, V_pruned)
        f.write(header)
        f.write(emb_q8.tobytes())
        f.write(emb_sc.tobytes())
        f.write(model.model.norm.weight.detach().float().numpy().tobytes())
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
                write_t158(f, mat)

    mb = out_bin.stat().st_size / (1024 * 1024)
    print(f"      Đóng gói xong: `{out_bin}` ({mb:.1f} MB, {time.perf_counter()-t0:.1f}s)", flush=True)

    del model, ckpt
    print("[3/3] Đang chạy bài ĐO TOÀN TRÌNH THẬT trên chính máy bạn để kiểm chứng PPL & tốc độ...", flush=True)
    benchmark_v2_engine(lib, tokenizer, keep_ids, out_bin, "Qwen2.5-1.5B Base — 1.58-bit SAU CHƯNG CẤT KAGGLE (0% GPU!)")

def main():
    parser = argparse.ArgumentParser(description="Chuyển checkpoint Kaggle 1.58-bit sang file .bin chạy C++ AVX2")
    parser.add_argument("--ckpt", type=str, required=True, help="Đường dẫn tới file latest_resume.pt tải từ Kaggle")
    parser.add_argument("--out", type=str, default=str(ROOT / "models" / "qwen25_1.5b_t158_distilled.bin"))
    args = parser.parse_args()
    export_distilled_checkpoint(Path(args.ckpt), Path(args.out))

if __name__ == "__main__":
    main()
