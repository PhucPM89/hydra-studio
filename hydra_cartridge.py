from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chat_30b import EOS_IDS, HYDRA_DIR, VOCAB_SIZE, load_hydra_dll, suffix_ngram_draft
from hydra_studio.cartridge import (
    CARTRIDGES_DIR,
    bake_folder_to_hcart,
    ensure_cached_snap_slice,
    list_cartridges,
    read_hcart_header,
)


def _boot_engine(max_ctx: int = 32768):
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    lib = load_hydra_dll("v8")
    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    exp_p = manifest["experts_v8_bin"]
    vram_a = 1730 if max_ctx >= 16384 else 1860
    ram_a = int(max(1.0, min(4.2, avail_gb - 1.8)) * (1024 ** 3) / 860160)
    t0 = time.perf_counter()
    h = lib.hydra7_load(
        manifest["core_bin"].encode(),
        exp_p.encode(),
        manifest["ple_gguf"].encode(),
        max_ctx,
        vram_a,
        0,
        ram_a,
        0,
        8,
    )
    if not h:
        raise RuntimeError("hydra7_load failed")
    if manifest.get("mtp_bin") and Path(manifest["mtp_bin"]).exists():
        lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode())
    hot = HYDRA_DIR / "qwen4_35b_hot.idx"
    if hot.exists():
        lib.hydra7_prewarm_hot_cache(h, str(hot).encode())
    lib.hydra8_set_sparse_k(h, 256)
    lib.hydra8_set_tail_thresh(h, 0.0)
    print(f"[HYDRA v13] Ready in {time.perf_counter()-t0:.1f}s ({max_ctx} Q8K/Q4V ctx)", flush=True)
    return lib, h, tok


def cmd_info(path: Path) -> None:
    meta, off = read_hcart_header(path)
    sz_mb = path.stat().st_size / (1024 ** 2)
    print(f"Cartridge : {meta.get('name')} ({path.name})")
    print(f"Size      : {sz_mb:.2f} MiB (header={off} B, HYDSNAP2={(path.stat().st_size - off)/(1024**2):.2f} MiB)")
    print(f"Tokens    : {meta.get('n_tokens')} | Files: {len(meta.get('files', []))} | Bake: {meta.get('bake_s')}s")
    print(f"Source    : {meta.get('source_root')}")
    print(f"Model     : {meta.get('model_id')} ({meta.get('engine_mode')})")
    print("Files:")
    for f in meta.get("files", []):
        tr = " [truncated]" if f.get("truncated") else ""
        print(f"  - {f['path']} ({f['tokens']} tok, {f['bytes']} B){tr}")


def cmd_list() -> None:
    items = list_cartridges()
    if not items:
        print(f"No .hcart cartridges found in {CARTRIDGES_DIR}")
        return
    print(f"{'Name':<24s} | {'Tokens':>6s} | {'Files':>5s} | {'Size':>8s} | Path")
    print("-" * 88)
    for it in items:
        print(f"{it['name'][:24]:<24s} | {it['n_tokens']:>6d} | {it['n_files']:>5d} | {it['size_mb']:>6.1f}M | {it['path']}")


def cmd_bake(folder: Path, out: Path | None, name: str | None, max_tokens: int) -> None:
    lib, h, tok = _boot_engine()
    lb = np.empty(VOCAB_SIZE, dtype=np.float32)
    p0 = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out_path = out or (CARTRIDGES_DIR / f"{(name or folder.resolve().name).lower().replace(' ', '_')}.hcart")
    try:
        res = bake_folder_to_hcart(
            lib, h, tok, p0, folder, out_path, name=name, max_tokens=max_tokens,
            on_progress=lambda msg: print(f"[BAKE] {msg}", flush=True),
        )
        print(f"\n[DONE] Cartridge ready -> {res['path']} ({res['size_mb']} MiB, {res['n_tokens']} tokens, {res['n_files']} files)")
    finally:
        lib.hydra7_free(h)


def cmd_ask(hcart: Path, question: str, max_new: int = 240) -> None:
    meta, off = read_hcart_header(hcart)
    snap_slice = ensure_cached_snap_slice(hcart, meta, off)
    base_ids = meta["token_ids"]
    lib, h, tok = _boot_engine()
    try:
        t_ssd = time.perf_counter()
        snap = lib.hydra7_load_state_file(h, str(snap_slice).encode("utf-8"))
        ssd_ms = (time.perf_counter() - t_ssd) * 1000.0
        if not snap:
            raise RuntimeError("Failed to load HYDSNAP2 payload")
        t_m = time.perf_counter()
        lib.hydra7_restore_state(h, snap)
        mount_ms = (time.perf_counter() - t_m) * 1000.0
        print(f"[MOUNT] {meta['name']} ({meta['n_tokens']} tok, 0% RAG) | SSD={ssd_ms:.1f}ms | VRAM Mount={mount_ms:.1f}ms", flush=True)

        lb = np.empty((4, VOCAB_SIZE), dtype=np.float32)
        p0 = lb[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        pb = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        dr = np.empty(3, dtype=np.int32)
        vr = np.empty(4, dtype=np.int32)

        q_str = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        q_ids = np.array(tok.encode(q_str, add_special_tokens=False).ids, dtype=np.int32)
        t_p = time.perf_counter()
        lib.hydra7_prefill_tokens(h, q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(q_ids), len(base_ids), p0)
        ttft = time.perf_counter() - t_p

        cur_tok = int(np.argmax(lb[0]))
        gen = [cur_tok]
        hist = list(base_ids) + [int(x) for x in q_ids] + [cur_tok]
        cur_pos = len(base_ids) + len(q_ids)

        t_d = time.perf_counter()
        while len(gen) < max_new and cur_tok not in EOS_IDS and cur_pos < 32740:
            k_lim = min(3, max_new - len(gen))
            drafts = suffix_ngram_draft(hist, max_k=k_lim, min_gram=3)
            if not drafts:
                kg = lib.hydra7_mtp_draft(h, cur_tok, cur_pos - 1, 1, dr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
                drafts = [int(dr[j]) for j in range(kg)]
            B = 1 + len(drafts)
            vr[0] = cur_tok
            for j, d in enumerate(drafts):
                vr[1 + j] = d
            lib.hydra7_verify_batch(h, vr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, cur_pos, pb)
            n_acc = 0
            emitted = []
            for u in range(B):
                pr = int(np.argmax(lb[u]))
                emitted.append(pr)
                n_acc += 1
                if u < len(drafts) and pr != drafts[u]:
                    break
            lib.hydra7_commit_batch(h, n_acc, cur_pos)
            cur_pos += n_acc
            stopped = False
            for t in emitted:
                gen.append(t)
                hist.append(t)
                cur_tok = t
                if t in EOS_IDS or len(gen) >= max_new:
                    stopped = True
                    break
            if stopped:
                break
        dt = max(1e-6, time.perf_counter() - t_d)
        tps = max(1, len(gen) - 1) / dt
        ans = tok.decode([t for t in gen if t not in EOS_IDS], skip_special_tokens=True).strip()
        print(f"\n{ans}\n")
        print(f"[STATS] TTFT={ttft:.2f}s | Decode={tps:.2f} tok/s | Generated={len(gen)} tok")
        lib.hydra7_free_state(snap)
    finally:
        lib.hydra7_free(h)


def main() -> None:
    ap = argparse.ArgumentParser(description="HYDRA .hcart Neural State Cartridge CLI (Zero-RAG Codebase Memory)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bake = sub.add_parser("bake", help="Bake a project folder into a portable .hcart Neural State Cartridge")
    p_bake.add_argument("folder", type=Path)
    p_bake.add_argument("-o", "--out", type=Path, default=None)
    p_bake.add_argument("--name", type=str, default=None)
    p_bake.add_argument("--max-tokens", type=int, default=24000)

    p_info = sub.add_parser("info", help="Inspect an .hcart cartridge header (<1 ms)")
    p_info.add_argument("hcart", type=Path)

    sub.add_parser("list", help="List cartridges in ~/.hydra_studio/cartridges/")

    p_ask = sub.add_parser("ask", help="Mount an .hcart in ~50ms and ask a question with 0% RAG")
    p_ask.add_argument("hcart", type=Path)
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--max-new", type=int, default=240)

    args = ap.parse_args()
    if args.cmd == "info":
        cmd_info(args.hcart)
    elif args.cmd == "list":
        cmd_list()
    elif args.cmd == "bake":
        cmd_bake(args.folder, args.out, args.name, args.max_tokens)
    elif args.cmd == "ask":
        cmd_ask(args.hcart, args.question, args.max_new)


if __name__ == "__main__":
    main()
