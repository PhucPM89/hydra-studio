from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

from huggingface_hub import hf_hub_download

from exp13_qwen4_gate0_physics import GGUF1, GGUF2, LORA_GGUF, GGUFReaderLite

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUT_DIR = MODELS_DIR / "qwen4_hydra_v7"

MAGIC = b"HYDRA7Q4"
ALIGN = 4096

# Pool A (30 layers): gate=Q4_K (589824), up=Q4_K (589824), down=Q5_K (720896) -> raw 1,900,544 -> aligned 1,904,640
# Pool B (10 layers): gate=Q5_K (720896), up=Q5_K (720896), down=Q6_K (860160) -> raw 2,301,952 -> aligned 2,306,048
POOL_A_GATE = 589824
POOL_A_UP = 589824
POOL_A_DOWN = 720896
POOL_A_STRIDE = ((POOL_A_GATE + POOL_A_UP + POOL_A_DOWN + ALIGN - 1) // ALIGN) * ALIGN

POOL_B_GATE = 720896
POOL_B_UP = 720896
POOL_B_DOWN = 860160
POOL_B_STRIDE = ((POOL_B_GATE + POOL_B_UP + POOL_B_DOWN + ALIGN - 1) // ALIGN) * ALIGN


def align_up(x: int, a: int = 64) -> int:
    return ((x + a - 1) // a) * a


def download_tokenizer(tok_dir: Path) -> None:
    tok_dir.mkdir(parents=True, exist_ok=True)
    if (tok_dir / "tokenizer.json").exists():
        return
    repo = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"):
        try:
            p = hf_hub_download(repo, f"nvfp4/tokenizer-compat/{fn}", local_dir=str(tok_dir / "_dl"))
            target = tok_dir / fn
            Path(p).replace(target)
        except Exception as e:
            print(f"  [Tok] skip {fn}: {e}", flush=True)
    # clean temp subfolder
    dl_sub = tok_dir / "_dl"
    if dl_sub.exists():
        import shutil
        shutil.rmtree(dl_sub, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Lossless GGUF-to-Hydra v7 packager for Qwen4-35B-A3B")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    ap.add_argument("--skip_experts", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=========================================================================", flush=True)
    print("  HYDRA v7 — LOSSLESS GGUF-TO-3-TIER PACKAGER (QWEN4-35B-A3B AD-Q4_K_M)", flush=True)
    print("=========================================================================", flush=True)

    download_tokenizer(args.out_dir / "tokenizer")

    g1 = GGUFReaderLite(GGUF1)
    g2 = GGUFReaderLite(GGUF2)
    gl = GGUFReaderLite(LORA_GGUF)

    n_layers = 40
    E = 256
    is_recr = [int(bool(x)) for x in g1.kv["qwen4exp.attention.recurrent_layers"][:n_layers]]
    ple_mults = [int(x) for x in g1.kv["qwen4exp.ple.layer_multipliers"]]
    ple_offs = [int(x) for x in g1.kv["qwen4exp.ple.head_offsets"]]
    ple_vocs = [int(x) for x in g1.kv["qwen4exp.ple.head_vocab_sizes"]]
    ple_eos = int(g1.kv["qwen4exp.ple.eos_token_id"])

    # Locate PLE tensor exact byte offset inside GGUF2 (zero copy!)
    _, ple_tt, ple_rel_off, ple_nbytes = g2.tensors["per_layer_token_embd.weight"]
    ple_file_offset = g2.data_offset + ple_rel_off
    assert ple_tt == 6, f"Expected Q5_0 (6) for PLE, got {ple_tt}"
    print(f"  [PLE] In-place GGUF2 offset={ple_file_offset} bytes ({ple_nbytes/1024**3:.3f} GiB, Q5_0)", flush=True)

    # Determine Pool A vs Pool B per layer
    layer_pool: List[int] = []
    for l in range(n_layers):
        _, g_tt, _, g_nb = g1.tensors[f"blk.{l}.ffn_gate_exps.weight"]
        _, u_tt, _, u_nb = g1.tensors[f"blk.{l}.ffn_up_exps.weight"]
        _, d_tt, _, d_nb = g1.tensors[f"blk.{l}.ffn_down_exps.weight"]
        if (g_tt, u_tt, d_tt) == (12, 12, 13):  # Q4_K, Q4_K, Q5_K
            assert g_nb // E == POOL_A_GATE and u_nb // E == POOL_A_UP and d_nb // E == POOL_A_DOWN
            layer_pool.append(0)
        elif (g_tt, u_tt, d_tt) == (13, 13, 14):  # Q5_K, Q5_K, Q6_K
            assert g_nb // E == POOL_B_GATE and u_nb // E == POOL_B_UP and d_nb // E == POOL_B_DOWN
            layer_pool.append(1)
        else:
            raise ValueError(f"Unexpected expert quant triple at layer {l}: {(g_tt, u_tt, d_tt)}")
    n_pool_a = sum(1 for x in layer_pool if x == 0)
    n_pool_b = sum(1 for x in layer_pool if x == 1)
    print(f"  [Experts] Pool A (Q4K/Q4K/Q5K, {POOL_A_STRIDE}B): {n_pool_a} layers | Pool B (Q5K/Q5K/Q6K, {POOL_B_STRIDE}B): {n_pool_b} layers", flush=True)

    # ------------------------------------------------------------------
    # 1. Pack qwen4_35b_core.bin (ALL non-expert tensors + Repair-LoRA)
    # ------------------------------------------------------------------
    core_tensors: List[Tuple[str, GGUFReaderLite, str]] = []
    # Global tensors
    for nm in ("token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"):
        core_tensors.append((nm, g1, nm))
    # Repair-LoRA tensors
    core_tensors.append(("output.weight.lora_a", gl, "output.weight.lora_a"))
    core_tensors.append(("output.weight.lora_b", gl, "output.weight.lora_b"))

    # Per-layer non-expert tensors (blk.0..39)
    for l in range(n_layers):
        p = f"blk.{l}."
        if l == 1:
            for suf in ("ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"):
                core_tensors.append((p + suf, g1, p + suf))
        for suf in ("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight"):
            core_tensors.append((p + suf, g1, p + suf))
        if is_recr[l]:
            for suf in ("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight", "ssm_norm.weight", "ssm_out.weight"):
                core_tensors.append((p + suf, g1, p + suf))
        else:
            for suf in ("attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight", "attn_v.weight", "attn_output.weight"):
                core_tensors.append((p + suf, g1, p + suf))
        for suf in (
            "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
            "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        ):
            core_tensors.append((p + suf, g1, p + suf))

    # Build directory entries & offsets
    # Binary layout of qwen4_35b_core.bin:
    #   [0..8191]: Header (8192 bytes)
    #   [8192..]:  Tensor Directory: n_entries * 96 bytes (name[64], offset u64, nbytes u64, ggml_type u32, ndims u32, dims[2] u32)
    #   [aligned 4096]: Tensor Data Payload
    DIR_OFF = 8192
    ENTRY_SZ = 96
    data_start = align_up(DIR_OFF + len(core_tensors) * ENTRY_SZ, ALIGN)

    dir_entries = []
    cur_off = data_start
    for out_name, rdr, src_name in core_tensors:
        dims, tt, _, nb = rdr.tensors[src_name]
        cur_off = align_up(cur_off, 64)
        d0 = int(dims[0])
        d1 = int(dims[1]) if len(dims) > 1 else 1
        dir_entries.append((out_name, cur_off, nb, tt, len(dims), d0, d1, rdr, src_name))
        cur_off += nb

    # Compute exact expert offsets in qwen4_35b_experts.bin (layer-major)
    layer_exp_base: List[int] = []
    exp_cur = 0
    for l in range(n_layers):
        layer_exp_base.append(exp_cur)
        stride = POOL_A_STRIDE if layer_pool[l] == 0 else POOL_B_STRIDE
        exp_cur += E * stride
    exp_total_bytes = exp_cur

    core_path = args.out_dir / "qwen4_35b_core.bin"
    t_core = time.perf_counter()
    print(f"  [Core] Writing {core_path.name} ({len(core_tensors)} tensors, {cur_off/1024**3:.3f} GiB)...", flush=True)

    # Pack 8192-byte header
    hdr = bytearray(DIR_OFF)
    off_h = 0
    def put(fmt, *vals):
        nonlocal off_h
        s = struct.pack(fmt, *vals)
        hdr[off_h:off_h + len(s)] = s
        off_h += len(s)

    put("<8s", MAGIC)
    put("<I", 1)  # version
    put("<12i", n_layers, 2048, 4, 256, 16, 2, 256, E, 8, 512, 512, 248320)
    put("<4i", 64, 10000000, ple_eos, len(core_tensors))
    put("<3Q", *ple_mults)
    put("<16Q", *ple_offs)
    put("<16Q", *ple_vocs)
    put("<Q", ple_file_offset)
    put("<4Q", POOL_A_STRIDE, POOL_B_STRIDE, exp_total_bytes, int(gl.kv["adapter.lora.alpha"]))
    put("<40B", *is_recr)
    put("<40B", *layer_pool)
    put("<40Q", *layer_exp_base)
    assert off_h <= DIR_OFF

    with open(core_path, "wb") as fc:
        fc.write(hdr)
        for out_name, toff, nb, tt, nd, d0, d1, _, _ in dir_entries:
            nb_enc = out_name.encode("utf-8")[:63]
            nb_pad = nb_enc + b"\x00" * (64 - len(nb_enc))
            fc.write(struct.pack("<64sQQIIII", nb_pad, toff, nb, tt, nd, d0, d1))
        for out_name, toff, nb, tt, nd, d0, d1, rdr, src_name in dir_entries:
            pad = toff - fc.tell()
            if pad > 0:
                fc.write(b"\x00" * pad)
            # Stream in 16 MB chunks to keep RAM tiny
            rem = nb
            src_pos = 0
            while rem > 0:
                ck = min(rem, 16 * 1024 * 1024)
                fc.write(rdr.read_raw(src_name, src_pos, ck))
                src_pos += ck
                rem -= ck
    print(f"  [Core] DONE in {time.perf_counter()-t_core:.1f}s ({core_path.stat().st_size/1024**3:.3f} GiB)", flush=True)

    # ------------------------------------------------------------------
    # 2. Pack qwen4_35b_experts.bin (interleaved [gate|up|down] 4096B aligned)
    # ------------------------------------------------------------------
    exp_path = args.out_dir / "qwen4_35b_experts.bin"
    if not args.skip_experts:
        t_exp = time.perf_counter()
        print(f"  [Experts] Writing {exp_path.name} ({exp_total_bytes/1024**3:.3f} GiB, 10,240 experts 4096B-aligned)...", flush=True)
        with open(exp_path, "wb") as fe:
            for l in range(n_layers):
                p = f"blk.{l}."
                is_b = layer_pool[l] == 1
                g_sz = POOL_B_GATE if is_b else POOL_A_GATE
                u_sz = POOL_B_UP if is_b else POOL_A_UP
                d_sz = POOL_B_DOWN if is_b else POOL_A_DOWN
                stride = POOL_B_STRIDE if is_b else POOL_A_STRIDE
                pad_bytes = b"\x00" * (stride - (g_sz + u_sz + d_sz))

                # Read layer's 3 expert tensors (~500 MB total -> fits easily in RAM for 1 layer -> sequential disk I/O!)
                raw_g = g1.read_raw(p + "ffn_gate_exps.weight")
                raw_u = g1.read_raw(p + "ffn_up_exps.weight")
                raw_d = g1.read_raw(p + "ffn_down_exps.weight")
                mv_g, mv_u, mv_d = memoryview(raw_g), memoryview(raw_u), memoryview(raw_d)

                for e in range(E):
                    fe.write(mv_g[e * g_sz:(e + 1) * g_sz])
                    fe.write(mv_u[e * u_sz:(e + 1) * u_sz])
                    fe.write(mv_d[e * d_sz:(e + 1) * d_sz])
                    if pad_bytes:
                        fe.write(pad_bytes)

                del mv_g, mv_u, mv_d, raw_g, raw_u, raw_d
                if (l + 1) % 8 == 0:
                    elapsed = time.perf_counter() - t_exp
                    written = fe.tell()
                    print(f"    [Layer {l+1:2d}/40] {written/1024**3:6.2f} / {exp_total_bytes/1024**3:.2f} GiB ({written/1e6/max(elapsed,1e-6):.0f} MB/s)", flush=True)

        assert exp_path.stat().st_size == exp_total_bytes
        print(f"  [Experts] DONE in {time.perf_counter()-t_exp:.1f}s ({exp_total_bytes/1024**3:.3f} GiB)", flush=True)

    # Save manifest JSON for convenience
    manifest = {
        "core_bin": str(core_path),
        "experts_bin": str(exp_path),
        "ple_gguf": str(GGUF2),
        "ple_file_offset": ple_file_offset,
        "tokenizer_dir": str(args.out_dir / "tokenizer"),
        "pool_a_stride": POOL_A_STRIDE,
        "pool_b_stride": POOL_B_STRIDE,
        "layer_pool": layer_pool,
        "is_recr": is_recr,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    g1.close()
    g2.close()
    gl.close()
    print(f"=========================================================================", flush=True)
    print(f"  HYDRA v7 PACK COMPLETE in {time.perf_counter()-t_all:.1f}s -> {args.out_dir}", flush=True)
    print(f"=========================================================================", flush=True)


if __name__ == "__main__":
    main()
