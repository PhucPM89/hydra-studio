from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from exp8_hydra_parity_test import compile_hydra_dll, load_hydra_lib, q4_pack_np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_REPO = "Qwen/Qwen3-Coder-30B-A3B-Instruct"


def compute_layout(cfg: dict) -> Tuple[Dict[str, int], dict]:
    L = int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    H_q = int(cfg["num_attention_heads"])
    H_kv = int(cfg["num_key_value_heads"])
    dh = int(cfg["head_dim"])
    E = int(cfg["num_experts"])
    topK = int(cfg["num_experts_per_tok"])
    inter = int(cfg["moe_intermediate_size"])
    V = int(cfg["vocab_size"])
    q_dim = H_q * dh
    kv_dim = H_kv * dh

    def q4_sz(M: int, K: int) -> int:
        return M * (K // 32) * 16 + M * (K // 32) * 2

    core_offsets: Dict[str, int] = {}
    off = 64
    core_offsets["model.embed_tokens.weight"] = off
    off += V * D + V * 4
    core_offsets["model.norm.weight"] = off
    off += D * 4
    core_offsets["lm_head.weight"] = off
    off += q4_sz(V, D)

    for l in range(L):
        p = f"model.layers.{l}."
        core_offsets[p + "input_layernorm.weight"] = off
        off += D * 4
        core_offsets[p + "post_attention_layernorm.weight"] = off
        off += D * 4
        core_offsets[p + "self_attn.q_norm.weight"] = off
        off += dh * 4
        core_offsets[p + "self_attn.k_norm.weight"] = off
        off += dh * 4
        core_offsets[p + "mlp.gate.weight"] = off
        off += E * D * 4
        core_offsets[p + "self_attn.q_proj.weight"] = off
        off += q4_sz(q_dim, D)
        core_offsets[p + "self_attn.k_proj.weight"] = off
        off += q4_sz(kv_dim, D)
        core_offsets[p + "self_attn.v_proj.weight"] = off
        off += q4_sz(kv_dim, D)
        core_offsets[p + "self_attn.o_proj.weight"] = off
        off += q4_sz(D, q_dim)

    gate_q = inter * (D // 32) * 16
    gate_s = inter * (D // 32) * 2
    down_q = D * (inter // 32) * 16
    down_s = D * (inter // 32) * 2
    raw_exp = 2 * (gate_q + gate_s) + (down_q + down_s)
    exp_stride = ((raw_exp + 4095) // 4096) * 4096

    meta = {
        "L": L,
        "D": D,
        "H_q": H_q,
        "H_kv": H_kv,
        "dh": dh,
        "E": E,
        "topK": topK,
        "inter": inter,
        "V": V,
        "norm_topk_prob": int(bool(cfg.get("norm_topk_prob", True))),
        "rope_theta": int(cfg.get("rope_theta", 10000000)),
        "core_total_bytes": off,
        "exp_stride": exp_stride,
        "exp_total_bytes": L * E * exp_stride,
        "gate_off": 0,
        "up_off": gate_q + gate_s,
        "down_off": 2 * (gate_q + gate_s),
    }
    return core_offsets, meta


def preallocate_file(path: Path, size_bytes: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != size_bytes:
        with open(path, "wb") as f:
            f.seek(size_bytes - 1)
            f.write(b"\x00")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out_prefix", default="qwen3_coder_30b")
    ap.add_argument("--max_shards", type=int, default=0)
    args = ap.parse_args()

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    compile_hydra_dll()
    lib = load_hydra_lib()

    tok_dir = MODELS_DIR / f"{args.out_prefix}_tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json", "model.safetensors.index.json"):
        try:
            hf_hub_download(args.repo, fname, local_dir=str(tok_dir))
        except Exception:
            pass

    cfg = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((tok_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx["weight_map"]
    shards = sorted(set(weight_map.values()))

    core_offsets, meta = compute_layout(cfg)
    core_path = MODELS_DIR / f"{args.out_prefix}_core.bin"
    exp_path = MODELS_DIR / f"{args.out_prefix}_experts.bin"
    prog_path = MODELS_DIR / f"{args.out_prefix}_pack_progress.json"
    tmp_dir = MODELS_DIR / "_tmp_shard"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    done_shards = set()
    if prog_path.exists():
        done_shards = set(json.loads(prog_path.read_text(encoding="utf-8")).get("done_shards", []))

    preallocate_file(core_path, meta["core_total_bytes"])
    preallocate_file(exp_path, meta["exp_total_bytes"])

    hdr = [
        0x3142334D,
        meta["L"],
        meta["D"],
        meta["H_q"],
        meta["H_kv"],
        meta["dh"],
        meta["E"],
        meta["topK"],
        meta["inter"],
        meta["V"],
        meta["norm_topk_prob"],
        meta["rope_theta"],
        0,
        0,
        0,
        0,
    ]
    with open(core_path, "r+b") as fc:
        fc.seek(0)
        fc.write(struct.pack("<16i", *hdr))

    exp_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    print(
        f"=============================================================================\n"
        f"  1-SHARD STREAMING PACKAGER: {args.repo}\n"
        f"  Core = {meta['core_total_bytes']/1e9:.2f} GB | Experts = {meta['exp_total_bytes']/1e9:.2f} GB | Shards = {len(shards)}\n"
        f"  Resuming with {len(done_shards)}/{len(shards)} shards already packed\n"
        f"=============================================================================",
        flush=True,
    )

    t_all = time.perf_counter()
    processed_now = 0

    with open(core_path, "r+b") as fc, open(exp_path, "r+b") as fe:
        for si, shard_name in enumerate(shards, 1):
            if shard_name in done_shards:
                continue
            if args.max_shards > 0 and processed_now >= args.max_shards:
                break

            t_dl = time.perf_counter()
            print(f"  [{si:02d}/{len(shards)}] Downloading {shard_name}...", flush=True)
            local_shard = Path(hf_hub_download(args.repo, shard_name, local_dir=str(tmp_dir)))
            dl_s = time.perf_counter() - t_dl

            t_pk = time.perf_counter()
            n_exp_t = 0
            n_core_t = 0
            with safe_open(str(local_shard), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    t_val = sf.get_tensor(key)
                    w_np = t_val.to(torch.float32).numpy()

                    m = exp_re.match(key)
                    if m:
                        l_idx = int(m.group(1))
                        e_idx = int(m.group(2))
                        kind = m.group(3)
                        gid = l_idx * meta["E"] + e_idx
                        sub_off = meta[f"{kind}_off"]
                        qb, sb = q4_pack_np(lib, w_np)
                        fe.seek(gid * meta["exp_stride"] + sub_off)
                        fe.write(qb)
                        fe.write(sb)
                        n_exp_t += 1
                    elif key in core_offsets:
                        fc.seek(core_offsets[key])
                        if key == "model.embed_tokens.weight":
                            V, D = w_np.shape
                            emb_q8 = np.empty((V, D), dtype=np.int8)
                            emb_sc = np.empty(V, dtype=np.float32)
                            w_c = np.ascontiguousarray(w_np, dtype=np.float32)
                            lib.quantize_embed_q8(
                                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                emb_q8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                emb_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                V,
                                D,
                            )
                            fc.write(emb_q8.tobytes())
                            fc.write(emb_sc.tobytes())
                        elif key.endswith("_layernorm.weight") or key.endswith("_norm.weight") or key == "model.norm.weight" or key.endswith(".mlp.gate.weight"):
                            fc.write(np.ascontiguousarray(w_np, dtype=np.float32).tobytes())
                        else:
                            qb, sb = q4_pack_np(lib, w_np)
                            fc.write(qb)
                            fc.write(sb)
                        n_core_t += 1
                    del t_val, w_np

            fc.flush()
            fe.flush()
            pk_s = time.perf_counter() - t_pk

            try:
                local_shard.unlink(missing_ok=True)
            except Exception:
                pass
            cache_sub = tmp_dir / ".cache"
            if cache_sub.exists():
                shutil.rmtree(cache_sub, ignore_errors=True)

            done_shards.add(shard_name)
            prog_path.write_text(json.dumps({"repo": args.repo, "done_shards": sorted(done_shards)}, indent=2), encoding="utf-8")
            processed_now += 1
            print(
                f"  [{si:02d}/{len(shards)}] DONE {shard_name} | dl={dl_s:.1f}s pack={pk_s:.1f}s | core={n_core_t} exp={n_exp_t} | deleted tmp shard",
                flush=True,
            )

    print(
        f"=============================================================================\n"
        f"  PACKING COMPLETE: {len(done_shards)}/{len(shards)} shards in {time.perf_counter()-t_all:.1f}s\n"
        f"  Core:    {core_path}\n"
        f"  Experts: {exp_path}\n"
        f"=============================================================================",
        flush=True,
    )


if __name__ == "__main__":
    main()
