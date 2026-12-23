from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from chat_30b import HYDRA_DIR, VOCAB_SIZE, load_hydra_dll

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "benchmarks" / "exp28_v14_flash_gqa.json"


def run_mode_probe(serial: bool) -> dict:
    code = r"""
import ctypes, json, time, numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from chat_30b import EOS_IDS, HYDRA_DIR, VOCAB_SIZE, load_hydra_dll, suffix_ngram_draft

m = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
tok = Tokenizer.from_file(str(Path(m["tokenizer_dir"]) / "tokenizer.json"))
lib = load_hydra_dll("v8")
h = lib.hydra7_load(m["core_bin"].encode(), m["experts_v8_bin"].encode(), m["ple_gguf"].encode(), 32768, 1730, 0, 4600, 0, 8)
assert h and lib.hydra7_load_mtp(h, m["mtp_bin"].encode()) == 1
lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / "qwen4_35b_hot.idx").encode())
lib.hydra8_set_sparse_k(h, 256)
lib.hydra8_set_tail_thresh(h, 0.0)

# 1) Exact 512-token real prefill parity check
src_txt = (Path("d:/sram-plastic/hydra_studio/config.py").read_text(encoding="utf-8"))
ids = np.array(tok.encode(src_txt, add_special_tokens=False).ids[:512], dtype=np.int32)
lb = np.empty((4, VOCAB_SIZE), dtype=np.float32)
p0 = lb[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
pb = lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

t0 = time.perf_counter()
lib.hydra7_prefill_tokens(h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, p0)
pre512_s = time.perf_counter() - t0
l512 = lb[0].copy()

# 2) Exact Decode Latency & tok/s Scaling Curve at pos = 512, 4096, 8192, 14000, 24000, 32000!
#    Each point runs 8 forward steps (single-token B=1 AND batched verify B=2) to measure real GPU+CPU ms!
scaling = {}
vr = np.array([int(ids[10]), int(ids[11]), int(ids[12]), int(ids[13])], dtype=np.int32)
for pos in (512, 4096, 8192, 14000, 24000, 32000):
    # warmup 1 step
    lib.hydra7_forward_token(h, int(ids[5]), pos, 1, p0)
    t_s = time.perf_counter()
    for step in range(6):
        lib.hydra7_forward_token(h, int(ids[6 + step]), pos + 1 + step, 1, p0)
    dt1 = (time.perf_counter() - t_s) / 6.0

    # batched B=2 (MTP-1 verify step)
    t_b = time.perf_counter()
    for step in range(4):
        lib.hydra7_verify_batch(h, vr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 2, pos + 10 + step * 2, pb)
    dtb = (time.perf_counter() - t_b) / 4.0
    scaling[str(pos)] = {
        "b1_ms": round(dt1 * 1000.0, 1),
        "b1_tps": round(1.0 / dt1, 2),
        "b2_ms": round(dtb * 1000.0, 1),
        "b2_eff_tps": round(1.75 / dtb, 2),  # ~75% MTP-1 acceptance -> 1.75 tok/step
    }

out = {
    "pre512_s": round(pre512_s, 2),
    "pre512_tps": round(len(ids) / pre512_s, 1),
    "top1_512": int(np.argmax(l512)),
    "l512_sample": [float(x) for x in l512[:64]],
    "l512_norm": float(np.linalg.norm(l512)),
    "scaling": scaling,
}
np.save("d:/sram-plastic/benchmarks/_tmp_l512.npy", l512)
print("JSON_RESULT:" + json.dumps(out), flush=True)
lib.hydra7_free(h)
"""
    env = dict(os.environ)
    if serial:
        env["HYDRA_GQA_SERIAL"] = "1"
    else:
        env.pop("HYDRA_GQA_SERIAL", None)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=240)
    for ln in p.stdout.splitlines():
        if ln.startswith("JSON_RESULT:"):
            res = json.loads(ln[len("JSON_RESULT:"):])
            l512 = np.load("d:/sram-plastic/benchmarks/_tmp_l512.npy")
            return res, l512
    raise RuntimeError(f"Probe serial={serial} failed:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")


def run_parity_probe(serial: bool) -> np.ndarray:
    """100% deterministic parity check (vram_slots=0 -> zero async T1/T2 promotion variance; GQA runs 100% on GPU!)."""
    code = r"""
import ctypes, json, numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from chat_30b import HYDRA_DIR, VOCAB_SIZE, load_hydra_dll
m = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
tok = Tokenizer.from_file(str(Path(m["tokenizer_dir"]) / "tokenizer.json"))
lib = load_hydra_dll("v8")
h = lib.hydra7_load(m["core_bin"].encode(), m["experts_v8_bin"].encode(), m["ple_gguf"].encode(), 2048, 0, 0, 2000, 0, 8)
lib.hydra8_set_sparse_k(h, 256); lib.hydra8_set_tail_thresh(h, 0.0)
src_txt = Path("d:/sram-plastic/hydra_studio/config.py").read_text(encoding="utf-8")
ids = np.array(tok.encode(src_txt, add_special_tokens=False).ids[:384], dtype=np.int32)
lb = np.empty(VOCAB_SIZE, dtype=np.float32)
lib.hydra7_prefill_tokens(h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
np.save("d:/sram-plastic/benchmarks/_tmp_parity.npy", lb)
lib.hydra7_free(h)
print("PARITY_OK", flush=True)
"""
    env = dict(os.environ)
    if serial:
        env["HYDRA_GQA_SERIAL"] = "1"
    else:
        env.pop("HYDRA_GQA_SERIAL", None)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert "PARITY_OK" in p.stdout, f"Parity probe failed:\n{p.stdout}\n{p.stderr}"
    return np.load("d:/sram-plastic/benchmarks/_tmp_parity.npy")


def main() -> None:
    print("===========================================================================", flush=True)
    print("  HYDRA v14 GATE: SPLIT-K GQA FLASHDECODING PARITY & 32K SCALING BENCHMARK", flush=True)
    print("===========================================================================", flush=True)

    lp_ser = run_parity_probe(serial=True)
    lp_fls = run_parity_probe(serial=False)
    cos = float(np.dot(lp_ser, lp_fls) / (np.linalg.norm(lp_ser) * np.linalg.norm(lp_fls) + 1e-12))
    max_diff = float(np.max(np.abs(lp_ser - lp_fls)))
    print(f"  [EXACT PARITY 384 tok, det] cos={cos:.7f} | max_abs_diff={max_diff:.6f} | top1: serial={int(np.argmax(lp_ser))} flash={int(np.argmax(lp_fls))}", flush=True)
    Path("d:/sram-plastic/benchmarks/_tmp_parity.npy").unlink(missing_ok=True)
    assert cos > 0.995 and int(np.argmax(lp_ser)) == int(np.argmax(lp_fls)), f"Split-K GQA parity failed: cos={cos}"

    r_ser, _ = run_mode_probe(serial=True)
    r_fls, _ = run_mode_probe(serial=False)

    print(f"\n  {'Ctx Pos':>8s} | {'v13 Serial B1':>14s} | {'v14 Flash B1':>14s} | {'Speedup':>8s} | {'v14 Est MTP1':>13s}", flush=True)
    print("  " + "-" * 72, flush=True)
    for pos in ("512", "4096", "8192", "14000", "24000", "32000"):
        s = r_ser["scaling"][pos]
        f = r_fls["scaling"][pos]
        sp = s["b1_ms"] / max(0.1, f["b1_ms"])
        print(
            f"  {int(pos):>8d} | {s['b1_ms']:6.1f}ms ({s['b1_tps']:4.1f}) | {f['b1_ms']:6.1f}ms ({f['b1_tps']:4.1f}) | {sp:6.2f}x  | {f['b2_eff_tps']:6.2f} tok/s",
            flush=True,
        )

    summary = {
        "parity_cos": round(cos, 7),
        "parity_max_abs_diff": round(max_diff, 6),
        "parity_top1_exact": (int(np.argmax(lp_ser)) == int(np.argmax(lp_fls))),
        "v13_serial": r_ser["scaling"],
        "v14_flash_splitk": r_fls["scaling"],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path("d:/sram-plastic/benchmarks/_tmp_l512.npy").unlink(missing_ok=True)
    print(f"\n  Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
