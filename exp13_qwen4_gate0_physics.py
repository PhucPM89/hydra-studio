from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
MDIR = ROOT / "models" / "qwen4_35b_a3b_uncensored"
GGUF1 = MDIR / "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
GGUF2 = MDIR / "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf"
LORA_GGUF = MDIR / "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
LLAMA_SRV = ROOT / "bin" / "llama-cpp" / "llama-server.exe"
REF_CACHE = ROOT / "gate0_ref_logits.json"

# GGML type metadata: (name, block_bytes, block_elems)
GGML_TYPES = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    2: ("Q4_0", 18, 32),
    6: ("Q5_0", 22, 32),
    8: ("Q8_0", 34, 32),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    30: ("BF16", 2, 1),
}


# ---------------------------------------------------------------------------
# Fast exact GGUF parser + vectorized NumPy dequantizers (bit-exact to ggml)
# ---------------------------------------------------------------------------
def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, vt: int, skip_big: bool = True):
    if vt == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vt == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vt == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vt == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vt == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vt == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vt == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vt == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vt == 8:
        return _read_str(f)
    if vt == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vt == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vt == 12:
        return struct.unpack("<d", f.read(8))[0]
    if vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if skip_big and cnt > 64:
            for _ in range(cnt):
                _read_val(f, et, skip_big=True)
            return None
        return [_read_val(f, et, skip_big=True) for _ in range(cnt)]
    raise ValueError(f"Unknown GGUF value type {vt}")


class GGUFReaderLite:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        assert self.f.read(4) == b"GGUF"
        self.ver, nt, nkv = struct.unpack("<IQQ", self.f.read(20))
        self.kv: Dict[str, object] = {}
        for _ in range(nkv):
            k = _read_str(self.f)
            vt = struct.unpack("<I", self.f.read(4))[0]
            v = _read_val(self.f, vt, skip_big=True)
            if v is not None:
                self.kv[k] = v
        align = int(self.kv.get("general.alignment", 32))
        self.tensors: Dict[str, Tuple[Tuple[int, ...], int, int, int]] = {}
        for _ in range(nt):
            name = _read_str(self.f)
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", self.f.read(8 * nd))
            tt, rel_off = struct.unpack("<IQ", self.f.read(12))
            _, bsz, bels = GGML_TYPES[tt]
            ne = 1
            for d in dims:
                ne *= d
            nbytes = (ne // bels) * bsz
            self.tensors[name] = (dims, tt, rel_off, nbytes)
        pos = self.f.tell()
        self.data_offset = ((pos + align - 1) // align) * align

    def close(self):
        self.f.close()

    def read_raw(self, name: str, byte_off: int = 0, byte_len: int | None = None) -> bytes:
        _, _, rel_off, nbytes = self.tensors[name]
        if byte_len is None:
            byte_len = nbytes - byte_off
        self.f.seek(self.data_offset + rel_off + byte_off)
        return self.f.read(byte_len)

    def read_tensor_f32(self, name: str) -> np.ndarray:
        dims, tt, _, nbytes = self.tensors[name]
        raw = self.read_raw(name, 0, nbytes)
        arr = dequant_bytes(raw, tt)
        # GGUF dims are ne[0] (fastest/inner), ne[1], ... -> row-major shape is reversed(dims)
        return arr.reshape(tuple(reversed(dims)))

    def read_row_f32(self, name: str, row_idx: int) -> np.ndarray:
        dims, tt, _, _ = self.tensors[name]
        n_cols = dims[0]
        _, bsz, bels = GGML_TYPES[tt]
        row_bytes = (n_cols // bels) * bsz
        raw = self.read_raw(name, row_idx * row_bytes, row_bytes)
        return dequant_bytes(raw, tt)

    def read_expert_f32(self, name: str, exp_idx: int) -> np.ndarray:
        dims, tt, _, _ = self.tensors[name]
        # dims = (ne0, ne1, n_exp) -> 1 expert has shape (ne1, ne0) in row-major
        ne0, ne1, _ = dims
        _, bsz, bels = GGML_TYPES[tt]
        exp_bytes = ((ne0 * ne1) // bels) * bsz
        raw = self.read_raw(name, exp_idx * exp_bytes, exp_bytes)
        return dequant_bytes(raw, tt).reshape(ne1, ne0)


def dequant_bytes(raw: bytes, tt: int) -> np.ndarray:
    buf = np.frombuffer(raw, dtype=np.uint8)
    if tt == 0:  # F32
        return np.frombuffer(raw, dtype=np.float32).copy()
    if tt == 1:  # F16
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if tt == 30:  # BF16
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)
    if tt == 8:  # Q8_0: 2B f16 d + 32B int8 qs
        b = buf.reshape(-1, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        qs = b[:, 2:].view(np.int8).astype(np.float32)  # (nb, 32)
        return (qs * d).reshape(-1)
    if tt == 6:  # Q5_0: 2B f16 d + 4B qh + 16B qs (32 elems)
        b = buf.reshape(-1, 22)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        qh = b[:, 2:6].copy().view(np.uint32)  # (nb, 1)
        qs = b[:, 6:]  # (nb, 16)
        ql_lo = (qs & 0x0F).astype(np.int32)
        ql_hi = (qs >> 4).astype(np.int32)
        bits_lo = ((qh >> np.arange(16, dtype=np.uint32)) & 1).astype(np.int32) << 4
        bits_hi = ((qh >> (np.arange(16, dtype=np.uint32) + 16)) & 1).astype(np.int32) << 4
        v0 = (ql_lo | bits_lo) - 16
        v1 = (ql_hi | bits_hi) - 16
        out = np.concatenate([v0, v1], axis=1).astype(np.float32) * d
        return out.reshape(-1)
    if tt == 12:  # Q4_K: 2B d, 2B dmin, 12B scales, 128B qs (256 elems)
        b = buf.reshape(-1, 144)
        nb = b.shape[0]
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)      # (nb, 1)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)   # (nb, 1)
        sc = b[:, 4:16]  # (nb, 12)
        qs = b[:, 16:144]  # (nb, 128)
        scales = np.empty((nb, 8), dtype=np.float32)
        mins = np.empty((nb, 8), dtype=np.float32)
        for j in range(4):
            scales[:, j] = sc[:, j] & 63
            mins[:, j] = sc[:, j + 4] & 63
        for j in range(4, 8):
            scales[:, j] = (sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)
            mins[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
        scales *= d
        mins *= dmin
        out = np.empty((nb, 256), dtype=np.float32)
        for j in range(4):
            q = qs[:, j * 32:(j + 1) * 32]
            out[:, j * 64:j * 64 + 32] = (q & 0x0F) * scales[:, 2 * j:2 * j + 1] - mins[:, 2 * j:2 * j + 1]
            out[:, j * 64 + 32:j * 64 + 64] = (q >> 4) * scales[:, 2 * j + 1:2 * j + 2] - mins[:, 2 * j + 1:2 * j + 2]
        return out.reshape(-1)
    if tt == 13:  # Q5_K: 2B d, 2B dmin, 12B scales, 32B qh, 128B qs (256 elems)
        b = buf.reshape(-1, 176)
        nb = b.shape[0]
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc = b[:, 4:16]
        qh = b[:, 16:48]   # (nb, 32)
        qs = b[:, 48:176]  # (nb, 128)
        scales = np.empty((nb, 8), dtype=np.float32)
        mins = np.empty((nb, 8), dtype=np.float32)
        for j in range(4):
            scales[:, j] = sc[:, j] & 63
            mins[:, j] = sc[:, j + 4] & 63
        for j in range(4, 8):
            scales[:, j] = (sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)
            mins[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
        scales *= d
        mins *= dmin
        out = np.empty((nb, 256), dtype=np.float32)
        for j in range(4):
            q = qs[:, j * 32:(j + 1) * 32]
            u1 = 1 << (2 * j)
            u2 = 1 << (2 * j + 1)
            h1 = ((qh & u1) != 0).astype(np.float32) * 16.0
            h2 = ((qh & u2) != 0).astype(np.float32) * 16.0
            out[:, j * 64:j * 64 + 32] = ((q & 0x0F) + h1) * scales[:, 2 * j:2 * j + 1] - mins[:, 2 * j:2 * j + 1]
            out[:, j * 64 + 32:j * 64 + 64] = ((q >> 4) + h2) * scales[:, 2 * j + 1:2 * j + 2] - mins[:, 2 * j + 1:2 * j + 2]
        return out.reshape(-1)
    if tt == 14:  # Q6_K: 128B ql, 64B qh, 16B scales(int8), 2B f16 d (256 elems)
        b = buf.reshape(-1, 210)
        nb = b.shape[0]
        ql = b[:, 0:128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        out = np.empty((nb, 256), dtype=np.float32)
        for n in range(2):
            ql_n = ql[:, n * 64:(n + 1) * 64]
            qh_n = qh[:, n * 32:(n + 1) * 32]
            sc_n = sc[:, n * 8:(n + 1) * 8]
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql_n[:, l] & 0x0F).astype(np.int32) | (((qh_n[:, l] >> 0) & 3).astype(np.int32) << 4)) - 32
                q2 = ((ql_n[:, l + 32] & 0x0F).astype(np.int32) | (((qh_n[:, l] >> 2) & 3).astype(np.int32) << 4)) - 32
                q3 = ((ql_n[:, l] >> 4).astype(np.int32) | (((qh_n[:, l] >> 4) & 3).astype(np.int32) << 4)) - 32
                q4 = ((ql_n[:, l + 32] >> 4).astype(np.int32) | (((qh_n[:, l] >> 6) & 3).astype(np.int32) << 4)) - 32
                out[:, n * 128 + l + 0] = d[:, 0] * sc_n[:, is_idx + 0] * q1
                out[:, n * 128 + l + 32] = d[:, 0] * sc_n[:, is_idx + 2] * q2
                out[:, n * 128 + l + 64] = d[:, 0] * sc_n[:, is_idx + 4] * q3
                out[:, n * 128 + l + 96] = d[:, 0] * sc_n[:, is_idx + 6] * q4
        return out.reshape(-1)
    raise ValueError(f"Unsupported GGML type {tt}")


# ---------------------------------------------------------------------------
# Capture ground-truth reference from llama-server.exe
# ---------------------------------------------------------------------------
def get_reference_logits() -> dict:
    if REF_CACHE.exists():
        return json.loads(REF_CACHE.read_text(encoding="utf-8"))
    cmd = [
        str(LLAMA_SRV), "-m", str(GGUF1), "--lora", str(LORA_GGUF),
        "--host", "127.0.0.1", "--port", "8097",
        "--load-mode", "mmap", "--lazy-mode", "on",
        "-dev", "Vulkan1", "-ngl", "99", "--override-tensor", r"\.ffn_.*_exps\.=CPU",
        "-t", "8", "-tb", "8", "-c", "512", "-np", "1", "--no-warmup",
    ]
    logf = open(ROOT / "gate0_ref_srv.log", "wb")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if p.poll() is not None:
                raise RuntimeError(f"llama-server exited {p.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=2) as r:
                    if json.loads(r.read())["status"] == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)
        prompt = "<|im_start|>user\n2 + 2 = ?<|im_end|>\n<|im_start|>assistant\n"
        req_t = urllib.request.Request(
            "http://127.0.0.1:8097/tokenize",
            data=json.dumps({"content": prompt, "add_special": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        toks = json.loads(urllib.request.urlopen(req_t).read())["tokens"]
        req_c = urllib.request.Request(
            "http://127.0.0.1:8097/completion",
            data=json.dumps({
                "prompt": toks, "n_predict": 4, "temperature": 0.0,
                "n_probs": 10, "post_sampling_probs": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        res = json.loads(urllib.request.urlopen(req_c, timeout=240).read())
        out = {
            "prompt": prompt,
            "tokens": toks,
            "content": res.get("content", ""),
            "completion_probabilities": res.get("completion_probabilities", []),
        }
        REF_CACHE.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        logf.close()


# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B Math Primitives (matching qwen4exp_ref.cpp 1:1)
# ---------------------------------------------------------------------------
EPS = 1e-6


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = EPS) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def l2_norm(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    s2 = np.sum(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(s2 + eps)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0))))


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.sum(e)


def apply_imrope_text(x: np.ndarray, pos: int, n_rot: int = 64, theta: float = 10000000.0) -> np.ndarray:
    # x: (n_heads, head_dim=256). For text-only pos_t=pos_h=pos_w=pos, IMRoPE = half-split NeoX on first n_rot dims.
    out = x.copy()
    half = n_rot // 2
    freqs = pos * (theta ** (-2.0 * np.arange(half, dtype=np.float32) / float(n_rot)))
    c = np.cos(freqs)[None, :]
    s = np.sin(freqs)[None, :]
    x0 = x[:, :half]
    x1 = x[:, half:n_rot]
    out[:, :half] = x0 * c - x1 * s
    out[:, half:n_rot] = x0 * s + x1 * c
    return out


def hc_mix(
    res_hc: np.ndarray,
    w_norm: np.ndarray,
    w_down_inject: np.ndarray | None,
    w_up: np.ndarray,
    w_down: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray | None]:
    # res_hc: (4, 2048), w_norm: (8192,) -> reshape (4, 2048)
    hc = 4
    xn = rms_norm(res_hc, w_norm.reshape(hc, 2048)).reshape(-1)  # (8192,)
    if w_down_inject is not None:
        lo_inj = (w_down_inject @ xn) / float(hc)  # (260,)
        lo = lo_inj[:256]
        inj = lo_inj[256:]  # (4,)
    else:
        lo = (w_down @ xn) / float(hc)
        inj = None
    gate = w_up @ silu(lo)  # (8192,)
    gated = (xn * sigmoid(gate)).reshape(hc, 2048)
    mixed = np.mean(gated, axis=0)  # (2048,)
    return mixed, inj


def hc_combine(res_hc: np.ndarray, block_out: np.ndarray, inj: np.ndarray) -> np.ndarray:
    w = 2.0 * sigmoid(inj)  # (4,)
    return res_hc + w[:, None] * block_out[None, :]


def run_gate0():
    print("=========================================================================", flush=True)
    print("  HYDRA v7 — SHIFT-LEFT GATE 0: QWEN4-35B-A3B PARITY + ZIPF + RECALL + MTP", flush=True)
    print("=========================================================================", flush=True)

    t0 = time.perf_counter()
    ref = get_reference_logits()
    toks: List[int] = ref["tokens"]
    print(f"[Ref] Loaded ground truth in {time.perf_counter()-t0:.1f}s | prompt_toks={len(toks)} | ref_content={ref['content']!r}", flush=True)
    ref_steps = ref["completion_probabilities"]
    ref_gen_toks = [sp["id"] for sp in ref_steps]
    print(f"[Ref] Greedy next tokens: {ref_gen_toks}", flush=True)
    for si, sp in enumerate(ref_steps):
        top3 = [(x["id"], round(x["logprob"], 4)) for x in sp.get("top_logprobs", sp.get("probs", []))[:4]]
        print(f"      step {si}: top4={top3}", flush=True)

    g1 = GGUFReaderLite(GGUF1)
    g2 = GGUFReaderLite(GGUF2)
    gl = GGUFReaderLite(LORA_GGUF)

    # PLE metadata
    ple_mults = [int(x) for x in g1.kv["qwen4exp.ple.layer_multipliers"]]
    ple_offs = [int(x) for x in g1.kv["qwen4exp.ple.head_offsets"]]
    ple_vocs = [int(x) for x in g1.kv["qwen4exp.ple.head_vocab_sizes"]]
    ple_eos = int(g1.kv["qwen4exp.ple.eos_token_id"])

    # Repair LoRA (only output.weight!)
    lora_a = gl.read_tensor_f32("output.weight.lora_a")  # (8, 2048)
    lora_b = gl.read_tensor_f32("output.weight.lora_b")  # (248320, 8)
    lora_scale = float(gl.kv["adapter.lora.alpha"]) / float(lora_a.shape[0])
    print(f"[LoRA] output.weight lora_a={lora_a.shape} lora_b={lora_b.shape} scale={lora_scale}", flush=True)

    # Persistent states across tokens (30 linear + 10 full + 1 PLE conv + 1 MTP full)
    n_layers = 40
    is_recr = [bool(x) for x in g1.kv["qwen4exp.attention.recurrent_layers"]]
    conv_states = {l: np.zeros((3, 8192), dtype=np.float32) for l in range(n_layers) if is_recr[l]}
    ssm_states = {l: np.zeros((32, 128, 128), dtype=np.float32) for l in range(n_layers) if is_recr[l]}
    k_cache: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_layers) if not is_recr[l]}
    v_cache: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_layers) if not is_recr[l]}
    ple_conv_hist = np.zeros((9, 8192), dtype=np.float32)  # (kern-1)*dil = 3*3 = 9
    mtp_k_cache: List[np.ndarray] = []
    mtp_v_cache: List[np.ndarray] = []

    # Telemetry for Zipf + Router Lookahead Recall + MTP
    active_experts_per_tok: List[List[np.ndarray]] = []  # [tok][layer] -> array(8)
    d1_hits, d1_tot = 0, 0
    d2_hits, d2_tot = 0, 0
    all_routers = [g1.read_tensor_f32(f"blk.{l}.ffn_gate_inp.weight") for l in range(n_layers)]
    print(f"[Init] Preloaded 40 routers ({sum(r.nbytes for r in all_routers)/1e6:.1f} MB)", flush=True)

    # Sequence to run: prompt tokens + first 3 ref-generated tokens (layer-major = 15x faster, <300 MB RAM!)
    seq = toks + ref_gen_toks[:3]
    T = len(seq)
    out_hc_norm = g1.read_tensor_f32("output_hc_norm.weight")
    out_hc_down = g1.read_tensor_f32("output_hc_down.weight")
    out_hc_up = g1.read_tensor_f32("output_hc_up.weight")

    def lm_head_logits(cur_2048: np.ndarray) -> np.ndarray:
        V = 248320
        logits = np.empty(V, dtype=np.float32)
        chunk = 8192
        row_bytes = (2048 // 32) * 34
        for s in range(0, V, chunk):
            e = min(V, s + chunk)
            raw = g1.read_raw("output.weight", s * row_bytes, (e - s) * row_bytes)
            w_sub = dequant_bytes(raw, 8).reshape(e - s, 2048)
            logits[s:e] = w_sub @ cur_2048
        logits += lora_scale * (lora_b @ (lora_a @ cur_2048))
        return logits

    t_fwd = time.perf_counter()
    # 1) Token embeddings + PLE embeddings for all T positions
    embs = np.stack([g1.read_row_f32("token_embd.weight", tid) for tid in seq], axis=0)  # (T, 2048)
    res_hc_all = np.repeat(embs[:, None, :], 4, axis=1).astype(np.float32)  # (T, 4, 2048)

    ple_embs = np.empty((T, 2048), dtype=np.float32)
    for pos, tid in enumerate(seq):
        ctx = [tid, ple_eos, ple_eos]
        cut = False
        for s in (1, 2):
            prev_t = -1 if (cut or pos - s < 0) else seq[pos - s]
            cut = cut or prev_t < 0 or prev_t == ple_eos
            ctx[s] = ple_eos if cut else prev_t
        ple_rows = []
        for n in (2, 3):
            mixed = (ctx[0] * ple_mults[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * ple_mults[j]) & 0xFFFFFFFFFFFFFFFF
            base_h = (n - 2) * 8
            for g in range(8):
                hi = base_h + g
                ple_rows.append(int(mixed % ple_vocs[hi] + ple_offs[hi]))
        ple_embs[pos] = np.concatenate([g2.read_row_f32("per_layer_token_embd.weight", r) for r in ple_rows])

    active_experts_per_tok: List[List[np.ndarray]] = [[None] * n_layers for _ in range(T)]  # type: ignore
    ffn_inputs_all: List[List[np.ndarray]] = [[None] * n_layers for _ in range(T)]  # type: ignore

    # 2) Layer-major pass: load each layer ONCE for all T tokens
    for l in range(n_layers):
        p = f"blk.{l}."
        if l == 1:
            w_pk = g1.read_tensor_f32(p + "ple_key.weight")
            w_pv = g1.read_tensor_f32(p + "ple_value.weight")
            w_pnk = g1.read_tensor_f32(p + "ple_norm_key.weight").reshape(4, 2048)
            w_pnq = g1.read_tensor_f32(p + "ple_norm_query.weight").reshape(4, 2048)
            w_pnc = g1.read_tensor_f32(p + "ple_norm_conv.weight").reshape(4, 2048)
            w_pconv = g1.read_tensor_f32(p + "ple_conv1d.weight")  # (8192, 4)
            ple_conv_hist = np.zeros((9, 8192), dtype=np.float32)
            for pos in range(T):
                pk = w_pk @ ple_embs[pos]
                pv = w_pv @ ple_embs[pos]
                kn = rms_norm(pk.reshape(4, 2048), w_pnk)
                qn = rms_norm(res_hc_all[pos], w_pnq)
                s_dot = np.sum(kn * qn, axis=-1) / math.sqrt(2048.0)
                gate_ple = sigmoid(np.sign(s_dot) * np.sqrt(np.maximum(np.abs(s_dot), 1e-6)))
                gated_ple = pv[None, :] * gate_ple[:, None]
                normed = rms_norm(gated_ple, w_pnc).reshape(-1)
                conv_out = (
                    w_pconv[:, 0] * ple_conv_hist[0]
                    + w_pconv[:, 1] * ple_conv_hist[3]
                    + w_pconv[:, 2] * ple_conv_hist[6]
                    + w_pconv[:, 3] * normed
                )
                ple_conv_hist[:-1] = ple_conv_hist[1:]
                ple_conv_hist[-1] = normed
                res_hc_all[pos] = res_hc_all[pos] + gated_ple + silu(conv_out).reshape(4, 2048)

        w_han = g1.read_tensor_f32(p + "hc_attn_norm.weight")
        w_hadi = g1.read_tensor_f32(p + "hc_attn_down_inject.weight")
        w_hau = g1.read_tensor_f32(p + "hc_attn_up.weight")

        if is_recr[l]:
            w_qkvz = g1.read_tensor_f32(p + "attn_qkv_gate.weight")
            w_ba = g1.read_tensor_f32(p + "ssm_beta_alpha.weight")
            dt_b = g1.read_tensor_f32(p + "ssm_dt.bias")
            ssm_a = g1.read_tensor_f32(p + "ssm_a")
            w_sc = g1.read_tensor_f32(p + "ssm_conv1d.weight")
            ssm_nw = g1.read_tensor_f32(p + "ssm_norm.weight")
            w_sout = g1.read_tensor_f32(p + "ssm_out.weight")
            cs = np.zeros((3, 8192), dtype=np.float32)
            S = np.zeros((32, 128, 128), dtype=np.float32)
            inv_sqrt = 1.0 / math.sqrt(128.0)
            for pos in range(T):
                cur, attn_inj = hc_mix(res_hc_all[pos], w_han, w_hadi, w_hau)
                qkvz = w_qkvz @ cur
                qkv_raw = qkvz[:8192]
                z = qkvz[8192:].reshape(32, 128)
                ba = w_ba @ cur
                beta = sigmoid(ba[:32])
                gate_g = softplus(ba[32:] + dt_b) * ssm_a
                conv_y = w_sc[:, 0] * cs[0] + w_sc[:, 1] * cs[1] + w_sc[:, 2] * cs[2] + w_sc[:, 3] * qkv_raw
                cs[:-1] = cs[1:]
                cs[-1] = qkv_raw
                conv_y = silu(conv_y)
                q = l2_norm(conv_y[:2048].reshape(16, 128))
                k = l2_norm(conv_y[2048:4096].reshape(16, 128))
                v = conv_y[4096:].reshape(32, 128)
                out_v = np.empty((32, 128), dtype=np.float32)
                for hv in range(32):
                    hk = hv % 16
                    S[hv] *= math.exp(float(gate_g[hv]))
                    delta = (v[hv] - (S[hv] @ k[hk])) * beta[hv]
                    S[hv] += delta[:, None] * k[hk][None, :]
                    out_v[hv] = (S[hv] @ q[hk]) * inv_sqrt
                attn_out = w_sout @ (rms_norm(out_v, ssm_nw) * sigmoid(z)).reshape(-1)
                res_hc_all[pos] = hc_combine(res_hc_all[pos], attn_out, attn_inj)
        else:
            w_q = g1.read_tensor_f32(p + "attn_q.weight")
            w_qn = g1.read_tensor_f32(p + "attn_q_norm.weight")
            w_k = g1.read_tensor_f32(p + "attn_k.weight")
            w_kn = g1.read_tensor_f32(p + "attn_k_norm.weight")
            w_v = g1.read_tensor_f32(p + "attn_v.weight")
            w_o = g1.read_tensor_f32(p + "attn_output.weight")
            K_all = np.empty((T, 2, 256), dtype=np.float32)
            V_all = np.empty((T, 2, 256), dtype=np.float32)
            scale = 1.0 / math.sqrt(256.0)
            for pos in range(T):
                cur, attn_inj = hc_mix(res_hc_all[pos], w_han, w_hadi, w_hau)
                q_full = (w_q @ cur).reshape(16, 2, 256)
                q_h = apply_imrope_text(rms_norm(q_full[:, 0, :], w_qn), pos)
                gate_h = q_full[:, 1, :]
                k_h = apply_imrope_text(rms_norm((w_k @ cur).reshape(2, 256), w_kn), pos)
                v_h = (w_v @ cur).reshape(2, 256)
                K_all[pos] = k_h
                V_all[pos] = v_h
                out_h = np.empty((16, 256), dtype=np.float32)
                for hq in range(16):
                    hkv = hq // 8
                    probs = softmax((K_all[:pos + 1, hkv, :] @ q_h[hq]) * scale)
                    out_h[hq] = probs @ V_all[:pos + 1, hkv, :]
                out_h *= sigmoid(gate_h)
                res_hc_all[pos] = hc_combine(res_hc_all[pos], w_o @ out_h.reshape(-1), attn_inj)

        # FFN (MoE + Shared Expert) for all T tokens — cache unique active experts for this layer!
        w_hfn = g1.read_tensor_f32(p + "hc_ffn_norm.weight")
        w_hfdi = g1.read_tensor_f32(p + "hc_ffn_down_inject.weight")
        w_hfu = g1.read_tensor_f32(p + "hc_ffn_up.weight")
        w_sg = g1.read_tensor_f32(p + "ffn_gate_shexp.weight")
        w_su = g1.read_tensor_f32(p + "ffn_up_shexp.weight")
        w_sd = g1.read_tensor_f32(p + "ffn_down_shexp.weight")
        w_sgi = g1.read_tensor_f32(p + "ffn_gate_inp_shexp.weight")

        exp_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for pos in range(T):
            ffn_in, ffn_inj = hc_mix(res_hc_all[pos], w_hfn, w_hfdi, w_hfu)
            ffn_inputs_all[pos][l] = ffn_in
            r_probs = softmax(all_routers[l] @ ffn_in)
            top8 = np.argpartition(r_probs, -8)[-8:]
            top8 = top8[np.argsort(-r_probs[top8])]
            w8 = r_probs[top8]
            w8 = w8 / np.sum(w8)
            active_experts_per_tok[pos][l] = top8

            moe_out = np.zeros(2048, dtype=np.float32)
            for ei, wi in zip(top8, w8):
                e_id = int(ei)
                if e_id not in exp_cache:
                    exp_cache[e_id] = (
                        g1.read_expert_f32(p + "ffn_gate_exps.weight", e_id),
                        g1.read_expert_f32(p + "ffn_up_exps.weight", e_id),
                        g1.read_expert_f32(p + "ffn_down_exps.weight", e_id),
                    )
                wg, wu, wd = exp_cache[e_id]
                moe_out += float(wi) * (wd @ (silu(wg @ ffn_in) * (wu @ ffn_in)))

            s_out = w_sd @ (silu(w_sg @ ffn_in) * (w_su @ ffn_in))
            s_gate = sigmoid(np.dot(w_sgi, ffn_in))
            res_hc_all[pos] = hc_combine(res_hc_all[pos], moe_out + float(s_gate) * s_out, ffn_inj)

        if (l + 1) % 8 == 0:
            print(f"  [Layer {l+1:2d}/40] done ({time.perf_counter()-t_fwd:.1f}s, unique_exps_layer={len(exp_cache)})", flush=True)

    # 3) Cross-layer Router Lookahead Recall
    for pos in range(T):
        for l in range(n_layers - 1):
            pred1 = np.argpartition(all_routers[l + 1] @ ffn_inputs_all[pos][l], -8)[-8:]
            d1_hits += len(set(pred1.tolist()) & set(active_experts_per_tok[pos][l + 1].tolist()))
            d1_tot += 8
            if l < n_layers - 2:
                pred2 = np.argpartition(all_routers[l + 2] @ ffn_inputs_all[pos][l], -8)[-8:]
                d2_hits += len(set(pred2.tolist()) & set(active_experts_per_tok[pos][l + 2].tolist()))
                d2_tot += 8

    # 4) Check Logit Parity on all 4 generation steps!
    print("\n--- GATE 0.1: EXACT LOGIT PARITY vs llama-server.exe ---", flush=True)
    for step_idx in range(len(ref_steps)):
        pos = (len(toks) - 1) + step_idx
        if pos >= T:
            break
        head_cur, _ = hc_mix(res_hc_all[pos], out_hc_norm, None, out_hc_up, w_down=out_hc_down)
        logits = lm_head_logits(head_cur)
        log_probs = logits - (np.max(logits) + math.log(float(np.sum(np.exp(logits - np.max(logits))))))
        my_top5 = np.argsort(-logits)[:5]
        ref_top = ref_steps[step_idx].get("top_logprobs", ref_steps[step_idx].get("probs", []))
        ref_ids = [x["id"] for x in ref_top]
        ref_lps = np.array([x["logprob"] for x in ref_top], dtype=np.float64)
        my_lps = np.array([float(log_probs[i]) for i in ref_ids], dtype=np.float64)
        max_err = float(np.max(np.abs(my_lps - ref_lps)))
        cos_lp = float(np.dot(my_lps, ref_lps) / (np.linalg.norm(my_lps) * np.linalg.norm(ref_lps) + 1e-12))
        match = (int(my_top5[0]) == ref_ids[0])
        print(
            f"  [PARITY step={step_idx} pos={pos}] top1={int(my_top5[0])} vs ref={ref_ids[0]} ({'EXACT' if match else 'DIFF'}) | "
            f"top10_lp_cos={cos_lp:.6f} max_lp_err={max_err:.4f}",
            flush=True,
        )
        print(f"    my  top4: {[(int(i), round(float(log_probs[i]),4)) for i in my_top5[:4]]}", flush=True)
        print(f"    ref top4: {[(x['id'], round(x['logprob'],4)) for x in ref_top[:4]]}", flush=True)

    # 5) Check MTP blk.40 across positions 0..T-2 (predicting seq[pos+2] from (embs[pos+1], res_hc_all[pos]))!
    print("\n--- GATE 0.3: MTP blk.40 NEXT-TOKEN PREDICTION ---", flush=True)
    pm = "blk.40."
    w_m_hn = g1.read_tensor_f32(pm + "nextn.hnorm.weight")
    w_m_en = g1.read_tensor_f32(pm + "nextn.enorm.weight")
    w_m_eh = g1.read_tensor_f32(pm + "nextn.eh_proj.weight")
    w_m_han = g1.read_tensor_f32(pm + "hc_attn_norm.weight")
    w_m_hadi = g1.read_tensor_f32(pm + "hc_attn_down_inject.weight")
    w_m_hau = g1.read_tensor_f32(pm + "hc_attn_up.weight")
    w_m_q = g1.read_tensor_f32(pm + "attn_q.weight")
    w_m_qn = g1.read_tensor_f32(pm + "attn_q_norm.weight")
    w_m_k = g1.read_tensor_f32(pm + "attn_k.weight")
    w_m_kn = g1.read_tensor_f32(pm + "attn_k_norm.weight")
    w_m_v = g1.read_tensor_f32(pm + "attn_v.weight")
    w_m_o = g1.read_tensor_f32(pm + "attn_output.weight")
    w_m_hfn = g1.read_tensor_f32(pm + "hc_ffn_norm.weight")
    w_m_hfdi = g1.read_tensor_f32(pm + "hc_ffn_down_inject.weight")
    w_m_hfu = g1.read_tensor_f32(pm + "hc_ffn_up.weight")
    w_m_r = g1.read_tensor_f32(pm + "ffn_gate_inp.weight")
    w_m_sg = g1.read_tensor_f32(pm + "ffn_gate_shexp.weight")
    w_m_su = g1.read_tensor_f32(pm + "ffn_up_shexp.weight")
    w_m_sd = g1.read_tensor_f32(pm + "ffn_down_shexp.weight")
    w_m_sgi = g1.read_tensor_f32(pm + "ffn_gate_inp_shexp.weight")
    w_m_hhn = g1.read_tensor_f32(pm + "nextn.hc_head_norm.weight")
    w_m_hhd = g1.read_tensor_f32(pm + "nextn.hc_head_down.weight")
    w_m_hhu = g1.read_tensor_f32(pm + "nextn.hc_head_up.weight")

    mtp_matches, mtp_total = 0, 0
    MK_all = np.empty((T - 1, 2, 256), dtype=np.float32)
    MV_all = np.empty((T - 1, 2, 256), dtype=np.float32)
    m_exp_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pos in range(T - 1):
        h_n = rms_norm(res_hc_all[pos].reshape(-1), w_m_hn).reshape(4, 2048)
        e_n = rms_norm(embs[pos + 1], w_m_en)
        mtp_hc = np.stack([w_m_eh @ np.concatenate([e_n, h_n[s]]) for s in range(4)], axis=0)
        m_cur, m_ainj = hc_mix(mtp_hc, w_m_han, w_m_hadi, w_m_hau)
        mq_full = (w_m_q @ m_cur).reshape(16, 2, 256)
        mq = apply_imrope_text(rms_norm(mq_full[:, 0, :], w_m_qn), pos)
        mg = mq_full[:, 1, :]
        mk = apply_imrope_text(rms_norm((w_m_k @ m_cur).reshape(2, 256), w_m_kn), pos)
        mv = (w_m_v @ m_cur).reshape(2, 256)
        MK_all[pos] = mk
        MV_all[pos] = mv
        mo = np.empty((16, 256), dtype=np.float32)
        for hq in range(16):
            hkv = hq // 8
            mo[hq] = softmax((MK_all[:pos + 1, hkv, :] @ mq[hq]) / math.sqrt(256.0)) @ MV_all[:pos + 1, hkv, :]
        mo *= sigmoid(mg)
        mtp_hc = hc_combine(mtp_hc, w_m_o @ mo.reshape(-1), m_ainj)
        if pos >= len(toks) - 1 and pos + 2 < T:
            m_fin, m_finj = hc_mix(mtp_hc, w_m_hfn, w_m_hfdi, w_m_hfu)
            mr_p = softmax(w_m_r @ m_fin)
            mtop8 = np.argpartition(mr_p, -8)[-8:]
            mw8 = mr_p[mtop8] / np.sum(mr_p[mtop8])
            m_moe = np.zeros(2048, dtype=np.float32)
            for ei, wi in zip(mtop8, mw8):
                eid = int(ei)
                if eid not in m_exp_cache:
                    m_exp_cache[eid] = (
                        g1.read_expert_f32(pm + "ffn_gate_exps.weight", eid),
                        g1.read_expert_f32(pm + "ffn_up_exps.weight", eid),
                        g1.read_expert_f32(pm + "ffn_down_exps.weight", eid),
                    )
                wg, wu, wd = m_exp_cache[eid]
                m_moe += float(wi) * (wd @ (silu(wg @ m_fin) * (wu @ m_fin)))
            ms_out = w_m_sd @ (silu(w_m_sg @ m_fin) * (w_m_su @ m_fin))
            ms_g = sigmoid(np.dot(w_m_sgi, m_fin))
            mtp_hc = hc_combine(mtp_hc, m_moe + float(ms_g) * ms_out, m_finj)
            m_head, _ = hc_mix(mtp_hc, w_m_hhn, None, w_m_hhu, w_down=w_m_hhd)
            m_top1 = int(np.argmax(lm_head_logits(m_head)))
            actual_next = seq[pos + 2]
            mtp_total += 1
            if m_top1 == actual_next:
                mtp_matches += 1
            print(f"  [MTP blk.40 pos={pos}] pred={m_top1} vs actual={actual_next} ({'HIT' if m_top1==actual_next else 'MISS'})", flush=True)

    # Zipf / Unique Expert Locality Telemetry
    unique_exps = set()
    for t_exps in active_experts_per_tok:
        for l, arr in enumerate(t_exps):
            for e in arr:
                unique_exps.add((l, int(e)))
    total_accesses = len(active_experts_per_tok) * n_layers * 8
    print("\n=========================================================================", flush=True)
    print(f"  GATE 0 SUMMARY ({len(seq)} tokens):", flush=True)
    print(f"  - Cross-Layer Router Lookahead d=1 Top-8 Recall: {100.0*d1_hits/max(1,d1_tot):.2f}% ({d1_hits}/{d1_tot})", flush=True)
    print(f"  - Cross-Layer Router Lookahead d=2 Top-8 Recall: {100.0*d2_hits/max(1,d2_tot):.2f}% ({d2_hits}/{d2_tot})", flush=True)
    print(f"  - Unique Experts touched in {len(seq)} toks: {len(unique_exps)} / 10240 (total accesses={total_accesses}, reuse={total_accesses/max(1,len(unique_exps)):.2f}x)", flush=True)
    if mtp_total > 0:
        print(f"  - MTP blk.40 Next-Token Hit Rate: {mtp_matches}/{mtp_total} ({100.0*mtp_matches/mtp_total:.1f}%)", flush=True)
    print("=========================================================================", flush=True)

    g1.close()
    g2.close()
    gl.close()


if __name__ == "__main__":
    run_gate0()
