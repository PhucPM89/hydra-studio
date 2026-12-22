from __future__ import annotations

import json
import struct
import time
from pathlib import Path

from exp13_qwen4_gate0_physics import GGUF1, GGUFReaderLite

ROOT = Path(__file__).resolve().parent
HYDRA_DIR = ROOT / "models" / "qwen4_hydra_v7"
MTP_MAGIC = b"HYDRA7MT"


def align_up(x: int, a: int = 64) -> int:
    return ((x + a - 1) // a) * a


def main():
    t0 = time.perf_counter()
    g1 = GGUFReaderLite(GGUF1)
    pm = "blk.40."

    core_sufs = [
        "nextn.hnorm.weight", "nextn.enorm.weight", "nextn.eh_proj.weight",
        "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
        "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight",
        "attn_v.weight", "attn_output.weight",
        "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
        "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
    ]
    E = 256
    _, g_tt, _, g_nb = g1.tensors[pm + "ffn_gate_exps.weight"]
    _, u_tt, _, u_nb = g1.tensors[pm + "ffn_up_exps.weight"]
    _, d_tt, _, d_nb = g1.tensors[pm + "ffn_down_exps.weight"]
    assert (g_tt, u_tt, d_tt) == (8, 8, 8), f"Expected Q8_0 for blk.40 experts, got {(g_tt, u_tt, d_tt)}"
    g_sz, u_sz, d_sz = g_nb // E, u_nb // E, d_nb // E
    exp_stride = g_sz + u_sz + d_sz  # 3 * 1,114,112 = 3,342,336 B (exact multiple of 4096!)

    DIR_OFF = 4096
    ENTRY_SZ = 96
    data_start = align_up(DIR_OFF + len(core_sufs) * ENTRY_SZ, 4096)

    dir_entries = []
    cur = data_start
    for suf in core_sufs:
        nm = pm + suf
        dims, tt, _, nb = g1.tensors[nm]
        cur = align_up(cur, 64)
        d0 = int(dims[0])
        d1 = int(dims[1]) if len(dims) > 1 else 1
        dir_entries.append((suf, cur, nb, tt, len(dims), d0, d1, nm))
        cur += nb

    exps_off = align_up(cur, 4096)
    out_path = HYDRA_DIR / "qwen4_35b_mtp.bin"

    hdr = bytearray(DIR_OFF)
    struct.pack_into(
        "<8sIIQQQQQ", hdr, 0,
        MTP_MAGIC, 1, len(core_sufs), exps_off, g_sz, u_sz, d_sz, exp_stride,
    )

    with open(out_path, "wb") as f:
        f.write(hdr)
        for suf, toff, nb, tt, nd, d0, d1, _ in dir_entries:
            nb_enc = suf.encode("utf-8")[:63]
            f.write(struct.pack("<64sQQIIII", nb_enc + b"\x00" * (64 - len(nb_enc)), toff, nb, tt, nd, d0, d1))
        for suf, toff, nb, tt, nd, d0, d1, nm in dir_entries:
            pad = toff - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(g1.read_raw(nm))
        pad = exps_off - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)

        raw_g = memoryview(g1.read_raw(pm + "ffn_gate_exps.weight"))
        raw_u = memoryview(g1.read_raw(pm + "ffn_up_exps.weight"))
        raw_d = memoryview(g1.read_raw(pm + "ffn_down_exps.weight"))
        for e in range(E):
            f.write(raw_g[e * g_sz:(e + 1) * g_sz])
            f.write(raw_u[e * u_sz:(e + 1) * u_sz])
            f.write(raw_d[e * d_sz:(e + 1) * d_sz])

    g1.close()
    man_path = HYDRA_DIR / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["mtp_bin"] = str(out_path)
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[MTP] Packed {out_path.name} ({out_path.stat().st_size/1024**2:.1f} MiB, exp_stride={exp_stride}) in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
