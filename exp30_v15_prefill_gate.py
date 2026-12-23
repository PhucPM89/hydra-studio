from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from tokenizers import Tokenizer

from chat_30b import HYDRA_DIR, VOCAB_SIZE, Hydra7Stats, load_hydra_dll

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "benchmarks" / "exp30_v15_prefill_gate.json"


def run_child(pb: int, n_toks: int, out_npy: str) -> dict:
    env = os.environ.copy()
    env["HYDRA_PREFILL_B"] = str(pb)
    env.pop("HYDRA_PROF", None)
    code = f"""
import ctypes, json, time
import numpy as np, psutil
from pathlib import Path
from tokenizers import Tokenizer
from chat_30b import HYDRA_DIR, VOCAB_SIZE, Hydra7Stats, load_hydra_dll

m = json.loads((HYDRA_DIR / 'manifest.json').read_text(encoding='utf-8'))
tok = Tokenizer.from_file(str(Path(m['tokenizer_dir']) / 'tokenizer.json'))
lib = load_hydra_dll('v8')
avail_gb = psutil.virtual_memory().available / (1024**3)
ram_a = int(max(1.2, min(4.2, avail_gb - 1.8)) * (1024**3) / 860160)
h = lib.hydra7_load(m['core_bin'].encode(), m['experts_v8_bin'].encode(), m['ple_gguf'].encode(), 32768, 1730, 0, ram_a, 0, 8)
assert h and lib.hydra7_load_mtp(h, m['mtp_bin'].encode()) == 1
lib.hydra7_prewarm_hot_cache(h, str(HYDRA_DIR / 'qwen4_35b_hot.idx').encode())
lib.hydra8_set_sparse_k(h, 256)
lib.hydra8_set_tail_thresh(h, 0.0)
txt = ''
for fn in ('cartridge.py', 'engine.py', 'server.py', 'tools.py'):
    txt += (Path(r'd:\\sram-plastic\\hydra_studio') / fn).read_text(encoding='utf-8') + '\\n'
ids = np.array(tok.encode(txt, add_special_tokens=False).ids[:{n_toks}], dtype=np.int32)
lb = np.empty(VOCAB_SIZE, dtype=np.float32)
lib.hydra7_reset_stats(h)
t0 = time.perf_counter()
lib.hydra7_prefill_tokens(h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), 0, lb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
dt = time.perf_counter() - t0
st = Hydra7Stats()
lib.hydra7_get_stats(h, ctypes.byref(st))
np.save(r'{out_npy}', lb)
tot_e = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
res = {{
    'pb': {pb},
    'n_tokens': int(len(ids)),
    'wall_s': round(dt, 3),
    'tps': round(len(ids) / dt, 2),
    'ms_per_tok': round(dt * 1000.0 / len(ids), 2),
    'top1': int(np.argmax(lb)),
    't1_pct': round(100.0 * st.tier1_vram_hits / tot_e, 1),
    't2_pct': round(100.0 * st.tier2_ram_hits / tot_e, 1),
    't3_pct': round(100.0 * st.tier3_nvme_misses / tot_e, 1),
    'gpu_ms': round(st.gpu_ms, 1),
    'cpu_ms': round(st.cpu_ms, 1),
    'nvme_wait_ms': round(st.nvme_wait_ms, 1),
    'ple_ms': round(st.ple_ms, 1),
    'vram_gb': round(st.vram_bytes / (1024**3), 3),
}}
print('RESULT_JSON:' + json.dumps(res))
lib.hydra7_free(h)
"""
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    for ln in p.stderr.splitlines():
        if "[PROF" in ln or "[Hydra8]" in ln:
            print("  " + ln, flush=True)
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT_JSON:"):
            return json.loads(ln[len("RESULT_JSON:"):])
    raise RuntimeError(f"No RESULT_JSON from pb={pb}: {p.stdout}\n{p.stderr}")


def main() -> None:
    print("===========================================================================", flush=True)
    print("  HYDRA v15 GATE: MACRO-BATCHED PREFILL (PB=16 vs PB=4) PARITY & SPEEDUP", flush=True)
    print("===========================================================================", flush=True)
    tmp_dir = ROOT / "benchmarks"
    f4 = str(tmp_dir / "_tmp_pb4_512.npy")
    f16 = str(tmp_dir / "_tmp_pb16_512.npy")
    f4_2k = str(tmp_dir / "_tmp_pb4_2k.npy")
    f16_2k = str(tmp_dir / "_tmp_pb16_2k.npy")

    print("\n[1/4] Baseline PB=4 @ 512 tokens...", flush=True)
    r4_512 = run_child(4, 512, f4)
    print(" ", r4_512, flush=True)

    print("\n[2/4] HYDRA v15 PB=16 @ 512 tokens...", flush=True)
    r16_512 = run_child(16, 512, f16)
    print(" ", r16_512, flush=True)

    l4 = np.load(f4).astype(np.float64)
    l16 = np.load(f16).astype(np.float64)
    cos_512 = float(np.dot(l4, l16) / (np.linalg.norm(l4) * np.linalg.norm(l16) + 1e-12))
    max_diff_512 = float(np.max(np.abs(l4 - l16)))
    top1_exact_512 = bool(r4_512["top1"] == r16_512["top1"])
    sp_512 = round(r4_512["wall_s"] / r16_512["wall_s"], 2)
    print(f"\n  [PARITY 512] cos={cos_512:.7f} | max_abs_diff={max_diff_512:.5f} | top1_exact={top1_exact_512} | SPEEDUP={sp_512}x!", flush=True)

    print("\n[3/4] Baseline PB=4 @ 2,048 tokens...", flush=True)
    r4_2k = run_child(4, 2048, f4_2k)
    print(" ", r4_2k, flush=True)

    print("\n[4/4] HYDRA v15 PB=16 @ 2,048 tokens...", flush=True)
    r16_2k = run_child(16, 2048, f16_2k)
    print(" ", r16_2k, flush=True)

    l4k = np.load(f4_2k).astype(np.float64)
    l16k = np.load(f16_2k).astype(np.float64)
    cos_2k = float(np.dot(l4k, l16k) / (np.linalg.norm(l4k) * np.linalg.norm(l16k) + 1e-12))
    top1_exact_2k = bool(r4_2k["top1"] == r16_2k["top1"])
    sp_2k = round(r4_2k["wall_s"] / r16_2k["wall_s"], 2)
    print(f"\n  [PARITY 2048] cos={cos_2k:.7f} | top1_exact={top1_exact_2k} | SPEEDUP={sp_2k}x!", flush=True)

    for fp in (f4, f16, f4_2k, f16_2k):
        Path(fp).unlink(missing_ok=True)

    out = {
        "512": {
            "pb4": r4_512,
            "pb16": r16_512,
            "speedup_x": sp_512,
            "cos": round(cos_512, 7),
            "max_abs_diff": round(max_diff_512, 5),
            "top1_exact": top1_exact_512,
        },
        "2048": {
            "pb4": r4_2k,
            "pb16": r16_2k,
            "speedup_x": sp_2k,
            "cos": round(cos_2k, 7),
            "top1_exact": top1_exact_2k,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
