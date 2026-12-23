from __future__ import annotations

import ctypes
import hashlib
import json
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from tokenizers import Tokenizer

from .config import APP_DATA_DIR

HCART_MAGIC = b"HCART001"
CARTRIDGES_DIR = APP_DATA_DIR / "cartridges"
CARTRIDGE_CACHE_DIR = CARTRIDGES_DIR / ".cache"

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", "target", "bin", "obj", ".pytest_cache", ".mypy_cache",
    ".next", ".nuxt", "coverage", "models", "chrome_profile",
}

CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".cs", ".cpp", ".cc", ".c", ".h", ".hpp",
    ".rs", ".go", ".java", ".kt", ".swift", ".rb", ".php", ".sql", ".sh", ".ps1",
    ".yaml", ".yml", ".toml", ".json", ".md", ".txt", ".html", ".css", ".env.example",
}

MAX_SINGLE_FILE_BYTES = 128 * 1024  # 128 KB per file cap


def ensure_cartridge_dirs() -> None:
    CARTRIDGES_DIR.mkdir(parents=True, exist_ok=True)
    CARTRIDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def collect_project_files(
    root_dir: Path,
    include_exts: Optional[set[str]] = None,
    max_files: int = 80,
) -> List[Path]:
    """Deterministically collect source code files inside root_dir, skipping build/vendor dirs."""
    root = root_dir.resolve()
    exts = include_exts or CODE_EXTS
    found: List[Path] = []

    def walk(cur: Path) -> None:
        if len(found) >= max_files:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for entry in entries:
            if len(found) >= max_files:
                return
            name = entry.name
            if entry.is_dir():
                if name in SKIP_DIRS or name.startswith("."):
                    continue
                walk(entry)
            elif entry.is_file():
                if name.startswith(".") and name != ".env.example":
                    continue
                if entry.suffix.lower() not in exts:
                    continue
                try:
                    sz = entry.stat().st_size
                except OSError:
                    continue
                if sz == 0 or sz > MAX_SINGLE_FILE_BYTES:
                    continue
                found.append(entry)

    walk(root)
    return found


def get_git_file_churn(root_dir: Path) -> Dict[str, int]:
    """
    Count recent commit touches per file via git log (<50 ms).
    Cold/stable files (churn=0) are placed FIRST in the .hcart prefix; hot/edited files go LAST
    so incremental delta-refresh only re-prefills the hot tail (~10-25s instead of full bake!).
    """
    root = root_dir.resolve()
    counts: Dict[str, int] = {}
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "log", "-n", "120", "--name-only", "--pretty=format:"],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode == 0:
            for ln in r.stdout.splitlines():
                rel = ln.strip().replace("\\", "/")
                if rel:
                    counts[rel] = counts.get(rel, 0) + 1
    except Exception:
        pass
    return counts


def build_cartridge_prefix(
    root_dir: Path,
    tok: Tokenizer,
    max_tokens: int = 24000,
    tools_block: str = "",
    file_list: Optional[List[Path]] = None,
    churn_sort: bool = True,
) -> Tuple[str, List[int], List[Dict[str, Any]]]:
    """
    Assemble a deterministic, zero-RAG Qwen4 system prefix containing the project's source files.
    When `churn_sort=True`, orders stable/cold files first and recently-edited hot files last
    to maximize prefix reuse during incremental .hcart refresh!
    """
    root = root_dir.resolve()
    files = file_list if file_list is not None else collect_project_files(root)
    churn = get_git_file_churn(root) if churn_sort else {}

    def _file_prio(p: Path) -> Tuple[int, int, int, str]:
        ext = p.suffix.lower()
        prio = 2 if ext in {".html", ".css", ".json", ".txt", ".md"} else 0
        try:
            rel = p.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = p.name
        c = churn.get(rel, 0)
        try:
            mt_bucket = int(p.stat().st_mtime // 3600) if churn_sort else 0
        except OSError:
            mt_bucket = 0
        # Coldest (lowest churn, oldest mtime) FIRST -> Hottest LAST!
        return (prio, c, mt_bucket, rel.lower())

    files = sorted(files, key=_file_prio)
    per_file_cap = max(2400, max_tokens // 2) if len(files) > 2 else max_tokens

    sys_intro = (
        "<|im_start|>system\n"
        "Reasoning effort is set to low.\n\n"
        "Bạn là HYDRA, kỹ sư AI đang chạy cục bộ và đã nạp sẵn Neural State Cartridge (.hcart) "
        f"chứa toàn bộ mã nguồn dự án `{root.name}` ngay bên dưới. "
        "Trả lời chính xác, súc tích bằng Tiếng Việt, trích dẫn đúng tên file, tên hàm, lớp, hằng số từ mã nguồn đã nạp. "
        "KHÔNG tự tạo hay sửa file nếu người dùng chỉ đang hỏi về dự án.\n"
    )
    if tools_block:
        sys_intro += "\n" + tools_block + "\n"
    sys_intro += "\n# MOUNTED NEURAL STATE CARTRIDGE\n"

    parts: List[str] = [sys_intro]
    used = len(tok.encode(sys_intro, add_special_tokens=False).ids)
    included: List[Dict[str, Any]] = []

    for fp in files:
        if used >= max_tokens - 120:
            break
        try:
            rel = fp.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = fp.name
        try:
            raw = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not raw.strip():
            continue
        lang = fp.suffix.lstrip(".").lower() or "text"
        chunk = f"\n## FILE: {rel}\n```{lang}\n{raw}\n```\n"
        tlen = len(tok.encode(chunk, add_special_tokens=False).ids)
        truncated = False
        eff_limit = min(max_tokens - used - 24, per_file_cap)
        if tlen > eff_limit:
            avail_toks = min(max_tokens - used - 48, per_file_cap)
            if avail_toks < 120:
                continue
            avail_chars = max(320, int(avail_toks * 3.1))
            chunk = f"\n## FILE: {rel} (truncated)\n```{lang}\n{raw[:avail_chars]}\n```\n"
            tlen = len(tok.encode(chunk, add_special_tokens=False).ids)
            truncated = True
        start_tok = used
        parts.append(chunk)
        used += tlen
        included.append({
            "path": rel,
            "bytes": len(raw.encode("utf-8")),
            "tokens": tlen,
            "start_tok": start_tok,
            "end_tok": used,
            "churn": churn.get(rel, 0),
            "truncated": truncated,
            "sha256": hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:12],
        })

    parts.append("<|im_end|>\n")
    full_prefix = "".join(parts)
    ids = tok.encode(full_prefix, add_special_tokens=False).ids
    return full_prefix, ids, included


def write_hcart_file(out_path: Path, meta: Dict[str, Any], snap_payload: bytes) -> int:
    """Write a single portable HCART001 container file: [Magic 8B][MetaLen 4B][MetaJSON][HYDSNAP2/3]."""
    assert snap_payload[:8] in (b"HYDSNAP2", b"HYDSNAP3"), f"Invalid HYDSNAP payload: {snap_payload[:8]!r}"
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(HCART_MAGIC)
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(snap_payload)
    return out_path.stat().st_size


def read_hcart_header(hcart_path: Path) -> Tuple[Dict[str, Any], int]:
    """Read ONLY the JSON header of an .hcart file in <1 ms; returns (meta, payload_offset)."""
    with open(hcart_path, "rb") as f:
        magic = f.read(8)
        if magic != HCART_MAGIC:
            raise ValueError(f"Not a valid HYDRA .hcart file (magic={magic!r})")
        (meta_len,) = struct.unpack("<I", f.read(4))
        if meta_len <= 0 or meta_len > 32 * 1024 * 1024:
            raise ValueError(f"Invalid .hcart header length: {meta_len}")
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        payload_offset = 12 + meta_len
    return meta, payload_offset


def ensure_cached_snap_slice(hcart_path: Path, meta: Dict[str, Any], payload_offset: int) -> Path:
    """
    Materialize the HYDSNAP2 slice once into ~/.hydra_studio/cartridges/.cache/<hash>.snap
    so subsequent mounts load directly via C++ FILE_FLAG_SEQUENTIAL_SCAN in ~75 ms!
    """
    ensure_cartridge_dirs()
    st = hcart_path.stat()
    key = hashlib.sha256(f"{hcart_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{meta.get('corpus_sha256', '')}".encode()).hexdigest()[:16]
    cache_snap = CARTRIDGE_CACHE_DIR / f"{key}.snap"
    if cache_snap.exists() and cache_snap.stat().st_size == (st.st_size - payload_offset):
        return cache_snap
    with open(hcart_path, "rb") as src, open(cache_snap, "wb") as dst:
        src.seek(payload_offset)
        while True:
            buf = src.read(4 * 1024 * 1024)
            if not buf:
                break
            dst.write(buf)
    return cache_snap


def list_cartridges(directory: Path = CARTRIDGES_DIR) -> List[Dict[str, Any]]:
    """List all .hcart cartridges in directory with metadata (fast header-only scan)."""
    ensure_cartridge_dirs()
    out: List[Dict[str, Any]] = []
    for p in sorted(directory.glob("*.hcart"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            meta, _ = read_hcart_header(p)
            sz_mb = round(p.stat().st_size / (1024 ** 2), 2)
            out.append({
                "id": p.stem,
                "filename": p.name,
                "path": str(p.resolve()),
                "name": meta.get("name", p.stem),
                "source_root": meta.get("source_root", ""),
                "n_tokens": int(meta.get("n_tokens", 0)),
                "n_files": len(meta.get("files", [])),
                "files": meta.get("files", []),
                "size_mb": sz_mb,
                "bake_s": meta.get("bake_s", 0.0),
                "created_at": meta.get("created_at", ""),
                "model_id": meta.get("model_id", "Qwen4-35B-A3B"),
            })
        except Exception:
            continue
    return out


def _base_checkpoint_path(out_path: Path) -> Path:
    ensure_cartridge_dirs()
    return CARTRIDGE_CACHE_DIR / f"{out_path.stem}.base.snap"


def bake_folder_to_hcart(
    lib: Any,
    h: Any,
    tok: Tokenizer,
    p_l0: Any,
    root_dir: Path,
    out_path: Path,
    name: Optional[str] = None,
    max_tokens: int = 24000,
    tools_block: str = "",
    on_progress: Optional[Callable[[str], None]] = None,
    incremental: bool = True,
) -> Dict[str, Any]:
    """
    Bake (or incrementally refresh!) a project folder into a portable .hcart Neural State Cartridge!
    - Orders cold/stable files FIRST and hot/frequently-edited files LAST (git churn + mtime).
    - Saves a cold-prefix base checkpoint (~75% mark) so subsequent edits to hot files restore
      the cold base in ~65 ms and re-prefill ONLY the hot tail (~10-20s instead of full bake!).
    """
    root = root_dir.resolve()
    cart_name = (name or root.name or "project").strip()
    if on_progress:
        on_progress(f"Scanning & churn-sorting source files in {root.name}...")

    prefix_str, ids, files_meta = build_cartridge_prefix(
        root, tok, max_tokens=max_tokens, tools_block=tools_block, churn_sort=True
    )
    if not files_meta:
        raise ValueError(f"No readable source code files found in {root}")

    ensure_cartridge_dirs()
    base_snap_file = _base_checkpoint_path(out_path)
    # Choose cold/hot split point (~75% of tokens, aligned to file boundary when >= 2 files)
    base_tok_len = 0
    if len(files_meta) >= 2 and len(ids) >= 512:
        target = int(len(ids) * 0.75)
        for fm in files_meta[:-1]:
            if fm["end_tok"] <= target:
                base_tok_len = fm["end_tok"]
        if base_tok_len == 0:
            base_tok_len = files_meta[0]["end_tok"]

    # Check if we can take the INCREMENTAL FAST PATH!
    reused_tokens = 0
    used_incremental = False
    t0 = time.perf_counter()

    if incremental and out_path.exists() and base_snap_file.exists():
        try:
            old_meta, _ = read_hcart_header(out_path)
            old_base_len = int(old_meta.get("base_n_tokens", 0))
            old_base_ids = old_meta.get("token_ids", [])[:old_base_len]
            if old_base_len >= 256 and len(ids) >= old_base_len and ids[:old_base_len] == old_base_ids:
                base_snap = lib.hydra7_load_state_file(h, str(base_snap_file).encode("utf-8"))
                if base_snap:
                    if on_progress:
                        on_progress(
                            f"Incremental Delta-Bake: reusing {old_base_len} cold tokens (~65ms), "
                            f"prefilling only {len(ids) - old_base_len} hot tail tokens!"
                        )
                    lib.hydra7_restore_state(h, base_snap)
                    lib.hydra7_free_state(base_snap)
                    tail = np.array(ids[old_base_len:], dtype=np.int32)
                    if len(tail) > 0:
                        lib.hydra7_prefill_tokens(
                            h, tail.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(tail), old_base_len, p_l0
                        )
                    reused_tokens = old_base_len
                    base_tok_len = old_base_len
                    used_incremental = True
        except Exception:
            used_incremental = False

    if not used_incremental:
        if on_progress:
            on_progress(f"Full Bake: {len(files_meta)} files ({len(ids)} tokens, churn-sorted)...")
        lib.hydra7_reset_state(h)
        if base_tok_len > 0 and base_tok_len < len(ids):
            cold_arr = np.array(ids[:base_tok_len], dtype=np.int32)
            lib.hydra7_prefill_tokens(
                h, cold_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(cold_arr), 0, p_l0
            )
            # Persist cold-prefix base checkpoint for future ~10s incremental refreshes!
            b_ptr = lib.hydra7_save_state(h, base_tok_len)
            if b_ptr:
                lib.hydra7_save_state_file(b_ptr, str(base_snap_file).encode("utf-8"))
                lib.hydra7_free_state(b_ptr)
            hot_arr = np.array(ids[base_tok_len:], dtype=np.int32)
            lib.hydra7_prefill_tokens(
                h, hot_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(hot_arr), base_tok_len, p_l0
            )
        else:
            arr = np.array(ids, dtype=np.int32)
            lib.hydra7_prefill_tokens(
                h, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr), 0, p_l0
            )

    bake_s = time.perf_counter() - t0

    snap_ptr = lib.hydra7_save_state(h, len(ids))
    if not snap_ptr:
        raise RuntimeError("hydra7_save_state failed while baking .hcart")

    tmp_snap = CARTRIDGE_CACHE_DIR / f"_tmp_bake_{int(time.time() * 1000)}.snap"
    try:
        ok = lib.hydra7_save_state_file(snap_ptr, str(tmp_snap).encode("utf-8"))
        if ok != 1:
            raise RuntimeError("hydra7_save_state_file failed while baking .hcart")
        snap_payload = tmp_snap.read_bytes()
    finally:
        lib.hydra7_free_state(snap_ptr)
        tmp_snap.unlink(missing_ok=True)

    meta = {
        "version": 2,
        "name": cart_name,
        "source_root": str(root),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_id": "Qwen4-35B-A3B",
        "engine_mode": "hydra_v14_q84kv_splitk",
        "n_tokens": len(ids),
        "base_n_tokens": base_tok_len,
        "incremental": used_incremental,
        "reused_tokens": reused_tokens,
        "bake_s": round(bake_s, 2),
        "corpus_sha256": hashlib.sha256(prefix_str.encode("utf-8")).hexdigest()[:16],
        "files": files_meta,
        "system_prefix": prefix_str,
        "token_ids": [int(x) for x in ids],
    }
    total_bytes = write_hcart_file(out_path, meta, snap_payload)
    mode_tag = f"INCREMENTAL (reused {reused_tokens}/{len(ids)} tok)" if used_incremental else "FULL"
    if on_progress:
        on_progress(f"Saved {out_path.name} [{mode_tag}] ({total_bytes / (1024**2):.1f} MiB, {len(ids)} tok, {bake_s:.1f}s)")
    return {
        "id": out_path.stem,
        "filename": out_path.name,
        "path": str(out_path.resolve()),
        "name": cart_name,
        "source_root": str(root),
        "n_tokens": len(ids),
        "base_n_tokens": base_tok_len,
        "incremental": used_incremental,
        "reused_tokens": reused_tokens,
        "n_files": len(files_meta),
        "files": files_meta,
        "size_mb": round(total_bytes / (1024 ** 2), 2),
        "bake_s": round(bake_s, 2),
        "created_at": meta["created_at"],
    }
