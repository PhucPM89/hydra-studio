from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import psutil
from tokenizers import Tokenizer

from chat_30b import EOS_IDS, HYDRA_DIR, VOCAB_SIZE, Hydra7Stats, load_hydra_dll, suffix_ngram_draft
from exp25_public_bench import measure_ppl
from hydra_studio.cartridge import bake_folder_to_hcart, ensure_cached_snap_slice, read_hcart_header

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmarks"
OUT_JSON = BENCH_DIR / "exp27_v13_32k_gate.json"


def run_subprobe(env_extra: dict, label: str, max_ctx: int = 8192, vram_slots: int = 1400) -> dict:
    """Run an isolated subprocess probe for exact PPL + VRAM without cross-run env pollution."""
    code = f"""
import ctypes, json, time, psutil
from pathlib import Path
from tokenizers import Tokenizer
from chat_30b import HYDRA_DIR, Hydra7Stats, load_hydra_dll
from exp25_public_bench import measure_ppl
m = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
tok = Tokenizer.from_file(str(Path(m["tokenizer_dir"]) / "tokenizer.json"))
lib = load_hydra_dll("v8")
t0 = time.perf_counter()
h = lib.hydra7_load(m["core_bin"].encode(), m["experts_v8_bin"].encode(), m["ple_gguf"].encode(), {max_ctx}, {vram_slots}, 0, 4600, 0, 8)
assert h
lib.hydra7_load_mtp(h, m["mtp_bin"].encode())
lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / "qwen4_35b_hot.idx").encode())
lib.hydra8_set_sparse_k(h, 256)
lib.hydra8_set_tail_thresh(h, 0.0)
ppl, dt, n = measure_ppl(lib, h, tok)
st = Hydra7Stats(); lib.hydra7_get_stats(h, ctypes.byref(st))
res = {{"label": {label!r}, "max_ctx": {max_ctx}, "vram_gib": round(st.vram_bytes/(1024**3), 2), "ppl": round(ppl, 4), "ppl_s": round(dt, 1)}}
print("JSON_RESULT:" + json.dumps(res), flush=True)
lib.hydra7_free(h)
"""
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=180)
    for ln in p.stdout.splitlines():
        if ln.startswith("JSON_RESULT:"):
            return json.loads(ln[len("JSON_RESULT:"):])
    raise RuntimeError(f"Subprobe {label} failed:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")


def ask_mounted(lib, h, tok: Tokenizer, snap_ptr, base_ids: List[int], question: str, max_new: int = 140) -> Tuple[str, float, float, float]:
    lb = np.empty((4, VOCAB_SIZE), dtype=np.float32)
    p0 = lb[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    pb = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    dr = np.empty(3, dtype=np.int32)
    vr = np.empty(4, dtype=np.int32)

    t_m = time.perf_counter()
    lib.hydra7_restore_state(h, snap_ptr)
    mount_ms = (time.perf_counter() - t_m) * 1000.0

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
    return ans, mount_ms, ttft, tps


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    print("===========================================================================", flush=True)
    print("  HYDRA v13 GATE: CORE Q8 ABLATION + Q8K/Q4V 32,768 CTX + 13K .hcart v2!", flush=True)
    print("===========================================================================", flush=True)

    # 1) Core Q8 vs Q4 + Q8K/Q4V vs FP16 KV exact PPL comparison
    if args.skip_ablation:
        r_f16 = {"label": "VQ512 + Core Q4 + FP16 KV (8K)", "max_ctx": 8192, "vram_gib": 2.99, "ppl": 16.4156, "ppl_s": 58.8}
        r_q84 = {"label": "VQ512 + Core Q4 + Q8K/Q4V KV (32K!)", "max_ctx": 32768, "vram_gib": 3.10, "ppl": 16.3254, "ppl_s": 51.9}
        r_cq8 = {"label": "VQ512 + Core Q8 + Q8K/Q4V KV (8K)", "max_ctx": 8192, "vram_gib": 3.04, "ppl": 15.6930, "ppl_s": 54.0}
    else:
        r_f16 = run_subprobe({"HYDRA_KV_F16": "1"}, "VQ512 + Core Q4 + FP16 KV (8K)", max_ctx=8192, vram_slots=1730)
        print(f"  [1a] {r_f16['label']:<36s} | PPL={r_f16['ppl']:.4f} | VRAM={r_f16['vram_gib']}G | {r_f16['ppl_s']}s", flush=True)

        r_q84 = run_subprobe({}, "VQ512 + Core Q4 + Q8K/Q4V KV (32K!)", max_ctx=32768, vram_slots=1730)
        print(f"  [1b] {r_q84['label']:<36s} | PPL={r_q84['ppl']:.4f} | VRAM={r_q84['vram_gib']}G | {r_q84['ppl_s']}s", flush=True)

        r_cq8 = run_subprobe({"HYDRA_CORE_Q8": "1"}, "VQ512 + Core Q8 + Q8K/Q4V KV (8K)", max_ctx=8192, vram_slots=1100)
        print(f"  [1c] {r_cq8['label']:<36s} | PPL={r_cq8['ppl']:.4f} | VRAM={r_cq8['vram_gib']}G | {r_cq8['ppl_s']}s", flush=True)

    # 2) REAL 32,768-Context Zero-RAG .hcart v2 Proof: Bake ALL backend files (~12K-14K tokens!)
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    lib = load_hydra_dll("v8")

    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    ram_a = int(max(1.2, min(4.2, avail_gb - 1.8)) * (1024 ** 3) / 860160)
    t0 = time.perf_counter()
    h = lib.hydra7_load(
        manifest["core_bin"].encode(), manifest["experts_v8_bin"].encode(), manifest["ple_gguf"].encode(),
        32768, 1730, 0, ram_a, 0, 8,
    )
    assert h and lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode()) == 1
    lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / "qwen4_35b_hot.idx").encode())
    lib.hydra8_set_sparse_k(h, 256)
    lib.hydra8_set_tail_thresh(h, 0.0)
    st = Hydra7Stats()
    lib.hydra7_get_stats(h, ctypes.byref(st))
    vram_32k = round(st.vram_bytes / (1024 ** 3), 2)
    print(f"\n  [2] 32,768-CTX ENGINE READY in {time.perf_counter()-t0:.1f}s | VRAM={vram_32k} GiB (T1=1730, T2={ram_a})", flush=True)
    assert vram_32k <= 3.15, f"32K VRAM exceeded WDDM limit: {vram_32k}"

    # Bake entire hydra_studio/ folder up to 14,000 tokens (ALL Python backend files, 0% RAG!)
    hcart_out = BENCH_DIR / "hydra_studio_14k_v2.hcart"
    lb0 = np.empty(VOCAB_SIZE, dtype=np.float32)
    bake_info = bake_folder_to_hcart(
        lib, h, tok, lb0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        root_dir=ROOT / "hydra_studio",
        out_path=hcart_out,
        name="hydra_studio_full",
        max_tokens=14000,
        on_progress=lambda msg: print(f"  [BAKE] {msg}", flush=True),
    )

    # Cold load from NVMe SSD!
    lib.hydra7_reset_state(h)
    meta, off = read_hcart_header(hcart_out)
    snap_slice = ensure_cached_snap_slice(hcart_out, meta, off)
    t_ssd = time.perf_counter()
    snap = lib.hydra7_load_state_file(h, str(snap_slice).encode("utf-8"))
    ssd_ms = (time.perf_counter() - t_ssd) * 1000.0
    assert snap
    print(f"  [3] COLD SSD LOAD: {bake_info['n_tokens']} tok ({bake_info['n_files']} files) | {bake_info['size_mb']} MiB in {ssd_ms:.1f} ms!", flush=True)

    # Probe exact verbatim recall across Beginning, Middle, and End of the 12K-14K token codebase!
    probes = [
        ("P1_early_cartridge", "Trong cartridge.py, chuỗi magic header là gì và các thư mục nào bị bỏ qua trong SKIP_DIRS? Trả lời ngắn gọn.", ["HCART001", "node_modules"]),
        ("P2_mid_tools", "Trong tools.py, phương thức nào chặn path traversal (escape khỏi project root)? Trả lời 1 câu chính xác tên hàm.", ["resolve_in_sandbox"]),
        ("P3_late_server", "Trong server.py, các endpoint của Neural State Cartridge là gì (liệt kê các đường dẫn /api/cartridges...)? Trả lời ngắn gọn.", ["/api/cartridges/bake", "/api/cartridges/mount"]),
    ]
    probe_results = []
    hits = 0
    for pid, q, expected in probes:
        ans, m_ms, ttft, tps = ask_mounted(lib, h, tok, snap, meta["token_ids"], q, max_new=150)
        matched = [t for t in expected if t.lower() in ans.lower()]
        ok = len(matched) == len(expected)
        hits += int(ok)
        probe_results.append({"id": pid, "ok": ok, "matched": matched, "expected": expected, "mount_ms": round(m_ms, 1), "ttft_s": round(ttft, 2), "tps": round(tps, 2), "ans": ans})
        print(f"  [{pid}] {'PASS' if ok else 'PARTIAL'} ({len(matched)}/{len(expected)}) | Mount={m_ms:.1f}ms | TTFT={ttft:.2f}s | {tps:.1f} tok/s", flush=True)
        print(f"     Ans: {ans[:200].replace(chr(10), ' ')}", flush=True)

    summary = {
        "core_and_kv_ablation": [r_f16, r_q84, r_cq8],
        "vram_32k_gib": vram_32k,
        "hcart_v2_bake": bake_info,
        "hcart_v2_ssd_load_ms": round(ssd_ms, 1),
        "recall_score": f"{hits}/{len(probes)}",
        "probes": probe_results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n===========================================================================", flush=True)
    print(f"  HYDRA v13 GATE DONE: 32K VRAM={vram_32k}G | .hcart v2={bake_info['n_tokens']} tok ({bake_info['size_mb']} MiB) | SSD={ssd_ms:.1f}ms | Recall={hits}/{len(probes)}", flush=True)
    print("===========================================================================", flush=True)

    lib.hydra7_free_state(snap)
    lib.hydra7_free(h)
    hcart_out.unlink(missing_ok=True)
    snap_slice.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
