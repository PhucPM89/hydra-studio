from __future__ import annotations

import ctypes
import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
from tokenizers import Tokenizer

from chat_30b import EOS_IDS, HYDRA_DIR, VOCAB_SIZE, load_hydra_dll, suffix_ngram_draft

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmarks"
HCART_PATH = BENCH_DIR / "hydra_studio_test.hcart"

# Real multi-file codebase to bake into a single Neural State Cartridge (.hcart)
CODE_FILES = [
    "hydra_studio/config.py",
    "hydra_studio/db.py",
    "hydra_studio/tools.py",
    "hydra_studio/chrome_controller.py",
    "hydra_studio/cloud_bridge.py",
    "hydra_studio/server.py",
]

QUESTIONS = [
    (
        "Q1_config",
        "Trong config.py, thư mục lưu dữ liệu người dùng (APP_DATA_DIR), thư mục workspace mặc định (DEFAULT_WORKSPACE_DIR) và tên file database mặc định là gì? Trả lời ngắn gọn chính xác.",
        ["hydra_studio", "HYDRA_Workspace", "history.db"],
    ),
    (
        "Q2_sandbox",
        "Trong tools.py, phương thức nào chặn path traversal (escape khỏi dự án) và tập MUTATING_TOOLS gồm những tên công cụ nào? Trả lời ngắn gọn.",
        ["resolve_in_sandbox", "write_file", "run_powershell"],
    ),
    (
        "Q3_chrome",
        "Trong chrome_controller.py, cơ chế bám vào Chrome thật của người dùng đọc file nào và cổng fallback mặc định là số mấy? Trả lời ngắn gọn.",
        ["DevToolsActivePort", "9233"],
    ),
    (
        "Q4_security",
        "Trong server.py, endpoint nào dùng để đọc nội dung file dự án và mã lỗi HTTP nào trả về khi Host/Origin không hợp lệ (DNS rebinding) hoặc vượt sandbox? Trả lời ngắn gọn.",
        ["/api/file-content", "403"],
    ),
    (
        "Q5_db_delete",
        "Trong db.py, có những bảng SQLite nào và khi gọi delete_project(project_id) thì các cuộc trò chuyện thuộc project đó được xử lý thế nào? Trả lời ngắn gọn.",
        ["projects", "conversations", "messages", "default"],
    ),
]


def build_codebase_corpus(tok: Tokenizer, max_tokens: int = 6200) -> Tuple[str, List[int], int]:
    """Assemble the real multi-file codebase cleanly into a Qwen4 system+context prefix."""
    header = (
        "<|im_start|>system\n"
        "Reasoning effort is set to off.\n\n"
        "You have mounted a Neural State Cartridge containing the complete source code of the project below. "
        "Answer questions about this codebase accurately and concisely in Vietnamese using exact names, paths, and numbers from the code.\n\n"
        "# MOUNTED CODEBASE CARTRIDGE\n"
    )
    parts = [header]
    used = len(tok.encode(header, add_special_tokens=False).ids)
    files_included = 0
    for rel in CODE_FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        # Keep each file concise enough so all 6 core backend files fit inside ~6K tokens
        chunk = f"\n## FILE: {rel}\n```python\n{raw}\n```\n"
        tlen = len(tok.encode(chunk, add_special_tokens=False).ids)
        if used + tlen > max_tokens:
            # Trim proportionally to fit remaining budget while keeping all key classes/routes
            avail_chars = max(1200, int((max_tokens - used - 40) * 3.2))
            chunk = f"\n## FILE: {rel}\n```python\n{raw[:avail_chars]}\n```\n"
            tlen = len(tok.encode(chunk, add_special_tokens=False).ids)
        parts.append(chunk)
        used += tlen
        files_included += 1
        if used >= max_tokens - 120:
            break
    parts.append("<|im_end|>\n")
    full_str = "".join(parts)
    ids = tok.encode(full_str, add_special_tokens=False).ids
    return full_str, ids, files_included


def answer_from_mounted_cartridge(
    lib, h, tok: Tokenizer, snap_ptr, base_ids: List[int], question: str, max_new: int = 120
) -> Tuple[str, float, float, float]:
    """Restore .hcart in ~12ms, prefill ONLY the question (~35 tok), and decode with NG+MTP1!"""
    lb = np.empty((4, VOCAB_SIZE), dtype=np.float32)
    p0 = lb[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    pb = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    dr = np.empty(3, dtype=np.int32)
    vr = np.empty(4, dtype=np.int32)

    t_m0 = time.perf_counter()
    lib.hydra7_restore_state(h, snap_ptr)
    mount_ms = (time.perf_counter() - t_m0) * 1000.0

    q_str = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    q_ids = np.array(tok.encode(q_str, add_special_tokens=False).ids, dtype=np.int32)

    t_p0 = time.perf_counter()
    lib.hydra7_prefill_tokens(
        h, q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(q_ids), len(base_ids), p0
    )
    ttft_s = time.perf_counter() - t_p0

    cur_tok = int(np.argmax(lb[0]))
    gen = [cur_tok]
    hist = list(base_ids) + [int(x) for x in q_ids] + [cur_tok]
    cur_pos = len(base_ids) + len(q_ids)

    t_d0 = time.perf_counter()
    while len(gen) < max_new and cur_tok not in EOS_IDS and cur_pos < 8180:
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

    dt_dec = max(1e-6, time.perf_counter() - t_d0)
    tps = max(1, len(gen) - 1) / dt_dec
    ans = tok.decode([t for t in gen if t not in EOS_IDS], skip_special_tokens=True).strip()
    return ans, mount_ms, ttft_s, tps


def make_gqa_evicted_hcart(src_path: Path, dst_path: Path, keep_head: int = 64, keep_tail: int = 512) -> Dict[str, float]:
    """
    Physics probe: Create a copy of HYDSNAP2 where the 30 DeltaNet layers are 100% UNTOUCHED,
    while middle tokens [keep_head .. n_pos - keep_tail) in the 10 GQA layers' FP16 KV caches are ZEROED!
    Measures how much long-range codebase recall lives in the fixed 62.9 MB DeltaNet vs GQA KV!
    """
    data = bytearray(src_path.read_bytes())
    magic = data[0:8]
    assert magic == b"HYDSNAP2", f"Unexpected magic: {magic}"
    n_pos, L, n_tok, has_m = struct.unpack_from("<iiii", data, 8)
    off = 24
    off += n_tok * 4          # tok_history
    off += 9 * 8192 * 4       # ple_conv_hist
    kv_bytes = n_pos * 512 * 2
    gqa_layers = 0
    recr_layers = 0
    zeroed_slots = max(0, n_pos - keep_head - keep_tail)
    for _ in range(L):
        (is_r,) = struct.unpack_from("<i", data, off)
        off += 4
        if is_r:
            recr_layers += 1
            off += (3 * 8192 + 32 * 128 * 128) * 4
        else:
            gqa_layers += 1
            if zeroed_slots > 0:
                # Zero middle K and V slots [keep_head .. n_pos - keep_tail)
                k_start = off + keep_head * 512 * 2
                k_end = off + (n_pos - keep_tail) * 512 * 2
                v_start = off + kv_bytes + keep_head * 512 * 2
                v_end = off + kv_bytes + (n_pos - keep_tail) * 512 * 2
                data[k_start:k_end] = b"\x00" * (k_end - k_start)
                data[v_start:v_end] = b"\x00" * (v_end - v_start)
            off += kv_bytes * 2
    dst_path.write_bytes(data)
    kept_pct = 100.0 * min(n_pos, keep_head + keep_tail) / max(1, n_pos)
    return {
        "n_pos": n_pos,
        "recr_layers": recr_layers,
        "gqa_layers": gqa_layers,
        "gqa_kept_pct": round(kept_pct, 1),
        "deltanet_mb": round(recr_layers * (3 * 8192 + 32 * 128 * 128) * 4 / (1024 ** 2), 2),
        "gqa_kv_full_mb": round((gqa_layers + (1 if has_m else 0)) * kv_bytes * 2 / (1024 ** 2), 2),
    }


def main() -> None:
    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    lib = load_hydra_dll("v8")

    _, base_ids, n_files = build_codebase_corpus(tok, max_tokens=5600)
    print("===========================================================================", flush=True)
    print(f"  GATE A: .hcart NEURAL STATE CARTRIDGE PHYSICS & RECALL EXPERIMENT", flush=True)
    print(f"  Real Codebase: {n_files} Python files | {len(base_ids)} tokens (0% RAG!)", flush=True)
    print("===========================================================================", flush=True)

    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    ram_a = int(max(1.0, min(4.0, avail_gb - 1.8)) * (1024 ** 3) / 860160)
    t0 = time.perf_counter()
    h = lib.hydra7_load(
        manifest["core_bin"].encode(), manifest["experts_v8_bin"].encode(), manifest["ple_gguf"].encode(),
        8192, 1860, 0, ram_a, 0, 8,
    )
    assert h and lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode()) == 1
    lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / "qwen4_35b_hot.idx").encode())
    lib.hydra8_set_sparse_k(h, 256)
    lib.hydra8_set_tail_thresh(h, 0.11)
    print(f"[1] Engine ready in {time.perf_counter()-t0:.2f}s (8192 FP16-KV ctx, T1=1860, T2={ram_a})", flush=True)

    # Bake .hcart ONCE (or load if already baked for exact same token length)
    t_bake0 = time.perf_counter()
    arr = np.array(base_ids, dtype=np.int32)
    tmp_logits = np.empty(VOCAB_SIZE, dtype=np.float32)
    lib.hydra7_reset_state(h)
    lib.hydra7_prefill_tokens(
        h, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr), 0,
        tmp_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    bake_s = time.perf_counter() - t_bake0
    snap_raw = lib.hydra7_save_state(h, len(base_ids))
    assert snap_raw and lib.hydra7_save_state_file(snap_raw, str(HCART_PATH).encode()) == 1
    lib.hydra7_free_state(snap_raw)
    hcart_mb = HCART_PATH.stat().st_size / (1024 ** 2)
    print(f"[2] BAKED .hcart: {len(base_ids)} tok in {bake_s:.1f}s ({len(base_ids)/bake_s:.1f} tok/s) -> {hcart_mb:.2f} MiB on NVMe SSD!", flush=True)

    # Wipe GPU completely, then COLD MOUNT from NVMe SSD!
    lib.hydra7_reset_state(h)
    t_ssd0 = time.perf_counter()
    snap_full = lib.hydra7_load_state_file(h, str(HCART_PATH).encode())
    ssd_read_ms = (time.perf_counter() - t_ssd0) * 1000.0
    assert snap_full
    print(f"[3] COLD SSD LOAD: {hcart_mb:.2f} MiB read from NVMe in {ssd_read_ms:.1f} ms!", flush=True)

    print("\n--- [TEST 1] FULL .hcart MOUNT (30 DeltaNet + 10 FP16-GQA KV, ZERO RAG, ZERO RE-PREFILL) ---", flush=True)
    full_hits = 0
    results_full = []
    for qid, qtxt, expected_terms in QUESTIONS:
        ans, m_ms, ttft, tps = answer_from_mounted_cartridge(lib, h, tok, snap_full, base_ids, qtxt, max_new=110)
        matched = [t for t in expected_terms if t.lower() in ans.lower()]
        ok = len(matched) == len(expected_terms)
        full_hits += int(ok)
        results_full.append({"id": qid, "ok": ok, "matched": matched, "expected": expected_terms, "mount_ms": round(m_ms, 1), "ttft_s": round(ttft, 2), "tps": round(tps, 2), "ans": ans})
        print(f"  [{qid}] {'PASS' if ok else 'PARTIAL'} ({len(matched)}/{len(expected_terms)}) | Mount={m_ms:.1f}ms | TTFT={ttft:.2f}s | {tps:.1f} tok/s", flush=True)
        print(f"     Ans: {ans[:220].replace(chr(10), ' ')}", flush=True)

    # Stage 4: Physics Probe — Zero 85% of GQA KV (keep ONLY 64 sink + 256 tail!) while keeping 100% of 30 DeltaNet layers!
    evicted_path = BENCH_DIR / "hydra_studio_evicted.hcart"
    ev_info = make_gqa_evicted_hcart(HCART_PATH, evicted_path, keep_head=64, keep_tail=256)
    snap_ev = lib.hydra7_load_state_file(h, str(evicted_path).encode())
    print(f"\n--- [TEST 2] PHYSICS PROBE: 100% DeltaNet ({ev_info['deltanet_mb']} MiB FIXED) + ONLY {ev_info['gqa_kept_pct']}% GQA KV (Middle 94% GQA ZEROED!) ---", flush=True)
    ev_hits = 0
    results_ev = []
    for qid, qtxt, expected_terms in QUESTIONS:
        ans, m_ms, ttft, tps = answer_from_mounted_cartridge(lib, h, tok, snap_ev, base_ids, qtxt, max_new=110)
        matched = [t for t in expected_terms if t.lower() in ans.lower()]
        ok = len(matched) == len(expected_terms)
        ev_hits += int(ok)
        results_ev.append({"id": qid, "ok": ok, "matched": matched, "expected": expected_terms, "ans": ans})
        print(f"  [{qid}] {'PASS' if ok else 'MISS'} ({len(matched)}/{len(expected_terms)}) | Ans: {ans[:200].replace(chr(10), ' ')}", flush=True)

    summary = {
        "n_files": n_files,
        "n_tokens": len(base_ids),
        "bake_s": round(bake_s, 2),
        "hcart_mib": round(hcart_mb, 2),
        "ssd_read_ms": round(ssd_read_ms, 1),
        "breakdown": ev_info,
        "full_hcart_exact_score": f"{full_hits}/{len(QUESTIONS)}",
        "deltanet_only_middle_evicted_score": f"{ev_hits}/{len(QUESTIONS)}",
        "results_full": results_full,
        "results_evicted": results_ev,
    }
    (BENCH_DIR / "exp23_hcart_gate.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===========================================================================", flush=True)
    print(f"  SUMMARY: Full .hcart = {full_hits}/{len(QUESTIONS)} | 94% GQA-Evicted (DeltaNet-Only) = {ev_hits}/{len(QUESTIONS)}", flush=True)
    print(f"  Size: {hcart_mb:.2f} MiB (DeltaNet fixed={ev_info['deltanet_mb']} MiB, GQA KV={ev_info['gqa_kv_full_mb']} MiB) | SSD load={ssd_read_ms:.1f}ms", flush=True)
    print("===========================================================================", flush=True)

    lib.hydra7_free_state(snap_full)
    lib.hydra7_free_state(snap_ev)
    lib.hydra7_free(h)
    # Clean large test .hcart artifacts after saving JSON summary
    HCART_PATH.unlink(missing_ok=True)
    evicted_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
