from __future__ import annotations

import ctypes
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
from tokenizers import Tokenizer

from chat_30b import EOS_IDS, HYDRA_DIR, VOCAB_SIZE, load_hydra_dll, suffix_ngram_draft
from hydra_studio.cartridge import (
    _base_checkpoint_path,
    bake_folder_to_hcart,
    ensure_cached_snap_slice,
    read_hcart_header,
)

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "benchmarks" / "exp29_incremental_hcart.json"


def ask_once(lib, h, tok: Tokenizer, snap_ptr, base_ids, q: str, max_new: int = 80) -> tuple[str, float, float]:
    lb = np.empty((4, VOCAB_SIZE), dtype=np.float32)
    p0 = lb[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    pb = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    dr = np.empty(3, dtype=np.int32)
    vr = np.empty(4, dtype=np.int32)

    t_m = time.perf_counter()
    lib.hydra7_restore_state(h, snap_ptr)
    mount_ms = (time.perf_counter() - t_m) * 1000.0

    q_str = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    q_ids = np.array(tok.encode(q_str, add_special_tokens=False).ids, dtype=np.int32)
    lib.hydra7_prefill_tokens(h, q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(q_ids), len(base_ids), p0)

    cur_tok = int(np.argmax(lb[0]))
    gen = [cur_tok]
    hist = list(base_ids) + [int(x) for x in q_ids] + [cur_tok]
    cur_pos = len(base_ids) + len(q_ids)
    t_d = time.perf_counter()
    while len(gen) < max_new and cur_tok not in EOS_IDS:
        drafts = suffix_ngram_draft(hist, max_k=min(3, max_new - len(gen)), min_gram=3)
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
        for t in emitted:
            gen.append(t)
            hist.append(t)
            cur_tok = t
            if t in EOS_IDS or len(gen) >= max_new:
                break
        if cur_tok in EOS_IDS or len(gen) >= max_new:
            break
    tps = max(1, len(gen) - 1) / max(1e-6, time.perf_counter() - t_d)
    ans = tok.decode([t for t in gen if t not in EOS_IDS], skip_special_tokens=True).strip()
    return ans, mount_ms, tps


def main() -> None:
    print("===========================================================================", flush=True)
    print("  HYDRA v14 GATE 2: CHURN-SORTED INCREMENTAL DELTA-BAKE .hcart PROOF", flush=True)
    print("===========================================================================", flush=True)

    manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(Path(manifest["tokenizer_dir"]) / "tokenizer.json"))
    lib = load_hydra_dll("v8")

    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    ram_a = int(max(1.2, min(4.2, avail_gb - 1.8)) * (1024 ** 3) / 860160)
    h = lib.hydra7_load(
        manifest["core_bin"].encode(), manifest["experts_v8_bin"].encode(), manifest["ple_gguf"].encode(),
        32768, 1730, 0, ram_a, 0, 8,
    )
    assert h and lib.hydra7_load_mtp(h, manifest["mtp_bin"].encode()) == 1
    lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / "qwen4_35b_hot.idx").encode())
    lib.hydra8_set_sparse_k(h, 256)
    lib.hydra8_set_tail_thresh(h, 0.0)

    tmp_dir = Path(tempfile.mkdtemp(prefix="hydra_inc_repo_"))
    hcart_path = ROOT / "benchmarks" / "_tmp_inc_test.hcart"
    base_ckpt = _base_checkpoint_path(hcart_path)
    lb0 = np.empty(VOCAB_SIZE, dtype=np.float32)
    p0 = lb0.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    try:
        # Build a realistic 4-file repo with old stable files (cold) and 1 freshly edited hot file!
        old_ts = time.time() - 86400 * 30  # 30 days old (cold!)
        for fn in ("config.py", "db.py", "cloud_bridge.py"):
            dst = tmp_dir / fn
            shutil.copy2(ROOT / "hydra_studio" / fn, dst)
            import os
            os.utime(dst, (old_ts, old_ts))

        hot_file = tmp_dir / "z_feature.py"
        hot_file.write_text(
            '"""Active hot feature file."""\n'
            'RELEASE_CODENAME = "PHOENIX_ALPHA_77"\n'
            'MAX_BATCH_WORKERS = 12\n'
            'def compute_fee(amount: float) -> float:\n'
            '    return round(amount * 0.025, 2)\n',
            encoding="utf-8",
        )

        # 1) Full Bake (saves 75% cold base checkpoint automatically!)
        res_full = bake_folder_to_hcart(
            lib, h, tok, p0, tmp_dir, hcart_path, name="inc_demo", max_tokens=4500,
            on_progress=lambda m: print(f"  [1-FULL] {m}", flush=True),
        )
        assert not res_full["incremental"]
        assert res_full["base_n_tokens"] > 1000 and base_ckpt.exists()

        # 2) Simulate user editing the hot file!
        hot_file.write_text(
            '"""Active hot feature file (v2 updated!)."""\n'
            'RELEASE_CODENAME = "OMEGA_QUANTUM_99"\n'
            'MAX_BATCH_WORKERS = 64\n'
            'def compute_fee(amount: float) -> float:\n'
            '    return round(amount * 0.015, 2)\n',
            encoding="utf-8",
        )

        # 3) Incremental Delta-Refresh (restores 75% cold base in ~50ms, prefills ONLY hot tail!)
        res_inc = bake_folder_to_hcart(
            lib, h, tok, p0, tmp_dir, hcart_path, name="inc_demo", max_tokens=4500,
            on_progress=lambda m: print(f"  [2-DELTA] {m}", flush=True),
        )
        assert res_inc["incremental"] is True
        speedup = res_full["bake_s"] / max(0.01, res_inc["bake_s"])
        print(
            f"  [SPEEDUP] Full Bake = {res_full['bake_s']:.1f}s -> Incremental Delta-Refresh = {res_inc['bake_s']:.1f}s "
            f"({speedup:.2f}x FASTER! Reused {res_inc['reused_tokens']}/{res_inc['n_tokens']} tok!)",
            flush=True,
        )

        # 4) Mount updated .hcart and verify verbatim recall of BOTH old cold file AND newly edited hot file!
        meta, off = read_hcart_header(hcart_path)
        snap_slice = ensure_cached_snap_slice(hcart_path, meta, off)
        snap = lib.hydra7_load_state_file(h, str(snap_slice).encode("utf-8"))
        assert snap
        ans, m_ms, tps = ask_once(
            lib, h, tok, snap, meta["token_ids"],
            "Trong z_feature.py, giá trị mới của RELEASE_CODENAME và MAX_BATCH_WORKERS là gì? Và trong config.py, APP_DATA_DIR trỏ tới thư mục nào? Trả lời 2 dòng cực ngắn.",
            max_new=90,
        )
        print(f"  [3-RECALL] Mount={m_ms:.1f}ms | {tps:.1f} tok/s | Ans: {ans.replace(chr(10), ' ')}", flush=True)
        ok_hot = ("OMEGA_QUANTUM_99" in ans and "64" in ans)
        ok_cold = (".hydra_studio" in ans or "hydra_studio" in ans)
        print(f"  [VERIFY] Hot-edited recall={ok_hot} | Cold-reused recall={ok_cold}", flush=True)
        assert ok_hot and ok_cold, f"Incremental recall check failed: {ans}"

        summary = {
            "n_tokens": res_inc["n_tokens"],
            "reused_cold_tokens": res_inc["reused_tokens"],
            "recomputed_hot_tokens": res_inc["n_tokens"] - res_inc["reused_tokens"],
            "full_bake_s": res_full["bake_s"],
            "incremental_refresh_s": res_inc["bake_s"],
            "refresh_speedup_x": round(speedup, 2),
            "mount_ms": round(m_ms, 1),
            "decode_tps": round(tps, 2),
            "hot_edit_recalled": ok_hot,
            "cold_base_recalled": ok_cold,
            "sample_answer": ans,
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved -> {OUT_JSON}", flush=True)
        lib.hydra7_free_state(snap)
        snap_slice.unlink(missing_ok=True)
    finally:
        lib.hydra7_free(h)
        hcart_path.unlink(missing_ok=True)
        base_ckpt.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
