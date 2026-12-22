from __future__ import annotations

import ctypes
import struct
import time
from pathlib import Path

import numpy as np

from exp8_hydra_parity_test import compile_hydra_dll, load_hydra_lib

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def main():
    compile_hydra_dll()
    lib = load_hydra_lib()
    lib.convert_matrix_q4_to_q3.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.convert_matrix_q4_to_q3.restype = None

    core_path = MODELS_DIR / "qwen3_coder_30b_core.bin"
    q4_path = MODELS_DIR / "qwen3_coder_30b_experts.bin"
    q3_path = MODELS_DIR / "qwen3_coder_30b_experts_q3.bin"
    assert core_path.exists() and q4_path.exists()

    with open(core_path, "rb") as fc:
        hdr = struct.unpack("<16i", fc.read(64))
    L, D, H_q, H_kv, dh, E, topK, inter, V = hdr[1:10]
    total_exp = L * E

    gq4 = inter * (D // 32) * 16
    gs4 = inter * (D // 32) * 2
    dq4 = D * (inter // 32) * 16
    ds4 = D * (inter // 32) * 2
    q4_stride = ((2 * (gq4 + gs4) + dq4 + ds4 + 4095) // 4096) * 4096

    gq3 = inter * (D // 32) * 12
    gs3 = inter * (D // 32) * 2
    dq3 = D * (inter // 32) * 12
    ds3 = D * (inter // 32) * 2
    q3_raw = 2 * (gq3 + gs3) + dq3 + ds3
    q3_stride = ((q3_raw + 4095) // 4096) * 4096
    pad_bytes = b"\x00" * (q3_stride - q3_raw)

    out_gq = np.empty(gq3, dtype=np.uint8)
    out_gs = np.empty(inter * (D // 32), dtype=np.uint16)
    out_uq = np.empty(gq3, dtype=np.uint8)
    out_us = np.empty(inter * (D // 32), dtype=np.uint16)
    out_dq = np.empty(dq3, dtype=np.uint8)
    out_ds = np.empty(D * (inter // 32), dtype=np.uint16)

    print(
        f"=============================================================================\n"
        f"  OFFLINE Q4 -> Q3_SYM_b32 CONVERTER ({total_exp} experts)\n"
        f"  {q4_path.name} ({total_exp*q4_stride/1e9:.2f} GB) --> {q3_path.name} ({total_exp*q3_stride/1e9:.2f} GB)\n"
        f"=============================================================================",
        flush=True,
    )

    t0 = time.perf_counter()
    with open(q4_path, "rb") as fin, open(q3_path, "wb") as fout:
        for gid in range(total_exp):
            raw = fin.read(q4_stride)
            off = 0
            b_gq = np.frombuffer(raw, dtype=np.uint8, count=gq4, offset=off); off += gq4
            b_gs = np.frombuffer(raw, dtype=np.uint16, count=gs4 // 2, offset=off); off += gs4
            b_uq = np.frombuffer(raw, dtype=np.uint8, count=gq4, offset=off); off += gq4
            b_us = np.frombuffer(raw, dtype=np.uint16, count=gs4 // 2, offset=off); off += gs4
            b_dq = np.frombuffer(raw, dtype=np.uint8, count=dq4, offset=off); off += dq4
            b_ds = np.frombuffer(raw, dtype=np.uint16, count=ds4 // 2, offset=off)

            lib.convert_matrix_q4_to_q3(
                b_gq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_gs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_gq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_gs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                inter,
                D,
            )
            lib.convert_matrix_q4_to_q3(
                b_uq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_us.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_uq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_us.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                inter,
                D,
            )
            lib.convert_matrix_q4_to_q3(
                b_dq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                b_ds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_dq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_ds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                D,
                inter,
            )
            fout.write(out_gq.tobytes())
            fout.write(out_gs.tobytes())
            fout.write(out_uq.tobytes())
            fout.write(out_us.tobytes())
            fout.write(out_dq.tobytes())
            fout.write(out_ds.tobytes())
            if pad_bytes:
                fout.write(pad_bytes)

            if (gid + 1) % 1024 == 0:
                print(f"  Converted {gid+1}/{total_exp} experts ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"  DONE in {time.perf_counter()-t0:.1f}s -> {q3_path} ({q3_path.stat().st_size/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
