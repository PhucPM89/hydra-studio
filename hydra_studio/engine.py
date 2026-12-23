from __future__ import annotations

import ctypes
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psutil
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chat_30b import (
    EOS_IDS,
    HYDRA_DIR,
    THINK_END_ID,
    THINK_START_ID,
    VOCAB_SIZE,
    Hydra7Stats,
    load_hydra_dll,
    sample_or_verify_token,
    suffix_ngram_draft,
)
from .cartridge import (
    CARTRIDGES_DIR,
    bake_folder_to_hcart,
    ensure_cached_snap_slice,
    read_hcart_header,
)
from .config import APP_DATA_DIR
from .tools import HydraToolRegistry

TOOL_CALL_START_ID = 248058
TOOL_CALL_END_ID = 248059

# 3 clean unified Codex-style modes (concise prompts -> minimal prefill tokens!)
MODE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "agent": {
        "label": "Agent",
        "default_effort": "low",
        "system": (
            "Bạn là HYDRA, trợ lý AI thông minh chạy cục bộ trên Windows. Trả lời tự nhiên, súc tích bằng Tiếng Việt.\n"
            "QUY TẮC DÙNG CÔNG CỤ (BẮT BUỘC):\n"
            "1. Với câu hỏi kiến thức, giải thích, hoặc yêu cầu viết code (vd: viết hàm/thuật toán): trả lời TRỰC TIẾP bằng văn bản và code block trên màn hình. TUYỆT ĐỐI KHÔNG gọi write_file, edit_file, run_python hay run_powershell.\n"
            "2. CHỈ gọi write_file/edit_file/run_powershell/run_python khi người dùng yêu cầu RÕ RÀNG tạo file, sửa file hoặc chạy lệnh trên máy.\n"
            "3. CHỈ gọi web_search/chrome_open/chrome_action khi cần tra cứu thông tin mới hoặc người dùng bảo mở/điều khiển Chrome."
        ),
    },
    "ask": {
        "label": "Ask",
        "default_effort": "off",
        "system": (
            "Bạn là HYDRA, trợ lý AI hỏi đáp nhanh bằng Tiếng Việt. Trả lời thẳng trọng tâm bằng văn bản/code block. "
            "Chỉ gọi web_search hoặc chrome_open khi cần thông tin thời sự hoặc người dùng yêu cầu mở web."
        ),
    },
    "plan": {
        "label": "Plan",
        "default_effort": "high",
        "system": (
            "Bạn là kiến trúc sư hệ thống. Phân tích sâu từ nguyên lý gốc, có thể đọc file/tìm kiếm để khảo sát, "
            "rồi lập kế hoạch rõ ràng từng bước bằng Tiếng Việt trước khi thay đổi bất cứ thứ gì."
        ),
    },
}


def render_tools_block(tools: List[Dict[str, Any]]) -> str:
    if not tools:
        return ""
    lines = ["# Tools\n<tools>"]
    for t in tools:
        lines.append(json.dumps(t, ensure_ascii=False, separators=(",", ":")))
    lines.append(
        "</tools>\nTo call a tool, output:\n"
        "<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>"
    )
    return "\n".join(lines)


def render_tool_calls_xml(tool_calls: List[Dict[str, Any]]) -> str:
    parts = []
    for tc in tool_calls:
        name = tc.get("name", "")
        args = tc.get("arguments") or {}
        buf = [f"<tool_call>\n<function={name}>"]
        if isinstance(args, dict):
            for k, v in args.items():
                vs = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                buf.append(f"<parameter={k}>\n{vs}\n</parameter>")
        buf.append("</function>\n</tool_call>")
        parts.append("\n".join(buf))
    return "".join(parts)


def parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    for m in pattern.finditer(text):
        body = m.group(1).strip()
        fm = re.search(r"<function=([^>\r\n]+)>", body)
        if fm:
            fname = fm.group(1).strip()
            args: Dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([^>\r\n]+)>\r?\n?(.*?)\r?\n?</parameter>", body, re.DOTALL):
                args[pm.group(1).strip()] = _coerce_param(pm.group(2))
            calls.append({"name": fname, "arguments": args})
            continue
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and ("name" in obj or "tool" in obj):
                fname = obj.get("name") or obj.get("tool", "")
                fargs = obj.get("arguments") or obj.get("args") or {}
                if isinstance(fargs, str):
                    try:
                        fargs = json.loads(fargs)
                    except Exception:
                        fargs = {}
                calls.append({"name": str(fname), "arguments": fargs if isinstance(fargs, dict) else {}})
        except Exception:
            pass
    clean = pattern.sub("", text)
    return (clean.strip() if calls else clean), calls


def _coerce_param(val: str) -> Any:
    s = val.strip()
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if re.fullmatch(r"-?\d+", s) and len(s) <= 12:
        try:
            return int(s)
        except Exception:
            pass
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            pass
    return val


class HydraAgentEngine:
    """Streaming HYDRA v11.3 engine with Warm Prefix Pre-Prefill + Strictly Append-Only KV Cache."""

    def __init__(self, tools: HydraToolRegistry, max_ctx: int = 32768, threads: int = 8) -> None:
        self.tools = tools
        self.max_ctx = max_ctx
        self.threads = threads
        self.manifest = json.loads((HYDRA_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.hot_path = HYDRA_DIR / "qwen4_35b_hot.idx"
        self.tok = Tokenizer.from_file(str(Path(self.manifest["tokenizer_dir"]) / "tokenizer.json"))
        self.proc = psutil.Process()
        self.rng = np.random.default_rng()

        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.loaded = False
        self.load_error = ""
        self.load_s = 0.0
        self.prewarmed = 0
        self.tail_thresh = 0.0
        self.mtp_k = 1
        self.use_ngram = True

        self.lib = None
        self.h = None
        self.has_mtp = False
        self.engine_profile = "v11"
        self.engine_version = "v15"
        self.logits_batch = np.empty((4, VOCAB_SIZE), dtype=np.float32)
        self.p_l0 = self.logits_batch[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.p_lb = self.logits_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.drafts_arr = np.empty(3, dtype=np.int32)
        self.verify_arr = np.empty(4, dtype=np.int32)

        self._kv_tokens: List[int] = []
        self._prefix_snaps: Dict[str, Tuple[List[int], Any]] = {}
        self._active_cartridge: Optional[Dict[str, Any]] = None
        self._last_tps = 0.0
        self._last_ttft = 0.0

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            t0 = time.perf_counter()
            self.lib = load_hydra_dll("v8")
            # Default: HYDRA v11.4 (2.19 bpw, 66.9% in-mem -> 16.6 tok/s on 16GB RAM).
            # Opt-in:  HYDRA v12   (3.25 bpw VQ512+Res1b, PPL 14.57, best on >=24GB RAM or max precision).
            v12_path = self.manifest.get("experts_v12_bin", "")
            use_v12 = bool(self.engine_profile == "v12" and v12_path and Path(v12_path).exists())
            exp_path = v12_path if use_v12 else self.manifest["experts_v8_bin"]
            exp_stride = 1277952 if use_v12 else 860160
            self.engine_version = "v12" if use_v12 else "v14"

            # Q8-Key / Q4-Val GQA KV Cache enables 32,768 context inside the EXACT SAME 3.10 GiB VRAM!
            if use_v12:
                vram_a = 1160 if self.max_ctx >= 16384 else 1250
            else:
                vram_a = 1730 if self.max_ctx >= 16384 else 1860
            avail_gb = psutil.virtual_memory().available / (1024 ** 3)
            budget_gb = max(0.6, min(4.2, avail_gb - 1.8))
            ram_a = int(budget_gb * (1024 ** 3) / exp_stride)

            self.h = self.lib.hydra7_load(
                self.manifest["core_bin"].encode("utf-8"),
                exp_path.encode("utf-8"),
                self.manifest["ple_gguf"].encode("utf-8"),
                self.max_ctx,
                vram_a, 0,
                ram_a, 0,
                self.threads,
            )
            if not self.h:
                self.load_error = "hydra7_load (v8) failed!"
                raise RuntimeError(self.load_error)

            self.lib.hydra8_set_sparse_k(self.h, 256)
            self.lib.hydra8_set_tail_thresh(self.h, float(self.tail_thresh))
            if self.manifest.get("mtp_bin") and Path(self.manifest["mtp_bin"]).exists():
                self.has_mtp = bool(self.lib.hydra7_load_mtp(self.h, self.manifest["mtp_bin"].encode("utf-8")))
            self.lib.hydra7_set_prefetch(self.h, 0, 0)
            if self.hot_path.exists():
                self.prewarmed = int(self.lib.hydra7_prewarm_hot_cache(self.h, str(self.hot_path).encode("utf-8")))

            # SHIFT-LEFT: Pre-prefill the default Agent system+tools prefix ONCE right at startup
            # AND snapshot its exact RX 5500M state (~85 MiB RAM) so EVERY New Thread restores in ~12 ms!
            self._ensure_prefix_snapshot("agent", "low", self.tools.get_tools_for_mode("agent"))

            self.load_s = time.perf_counter() - t0
            self.loaded = True

    def set_tail_thresh(self, thresh: float) -> None:
        self.tail_thresh = max(0.0, min(0.25, float(thresh)))
        if self.loaded and self.h:
            self.lib.hydra8_set_tail_thresh(self.h, self.tail_thresh)

    def cancel(self) -> None:
        self._cancel.set()

    def telemetry(self) -> Dict[str, Any]:
        vm = psutil.virtual_memory()
        if not self.loaded or not self.h:
            return {
                "loaded": False,
                "load_error": self.load_error,
                "vram_gb": 0.0,
                "ram_gb": round(self.proc.memory_info().rss / (1024 ** 3), 2),
                "sys_free_ram_gb": round(vm.available / (1024 ** 3), 2),
                "t1_pct": 0.0,
                "t2_pct": 0.0,
                "t3_pct": 0.0,
                "ctx_used": 0,
                "max_ctx": self.max_ctx,
                "tps": self._last_tps,
                "ttft_s": self._last_ttft,
                "tail_thresh": self.tail_thresh,
                "prewarmed": self.prewarmed,
            }
        st = Hydra7Stats()
        self.lib.hydra7_get_stats(self.h, ctypes.byref(st))
        tot = max(1, st.tier1_vram_hits + st.tier2_ram_hits + st.tier3_nvme_misses)
        return {
            "loaded": True,
            "engine_version": self.engine_version,
            "load_s": round(self.load_s, 1),
            "vram_gb": round(st.vram_bytes / (1024 ** 3), 2),
            "ram_gb": round(self.proc.memory_info().rss / (1024 ** 3), 2),
            "sys_free_ram_gb": round(vm.available / (1024 ** 3), 2),
            "t1_pct": round(100.0 * st.tier1_vram_hits / tot, 1),
            "t2_pct": round(100.0 * st.tier2_ram_hits / tot, 1),
            "t3_pct": round(100.0 * st.tier3_nvme_misses / tot, 1),
            "ctx_used": len(self._kv_tokens),
            "max_ctx": self.max_ctx,
            "tps": round(self._last_tps, 2),
            "ttft_s": round(self._last_ttft, 2),
            "tail_thresh": self.tail_thresh,
            "prewarmed": self.prewarmed,
            "cartridge": self.active_cartridge_info(),
        }

    def active_cartridge_info(self) -> Optional[Dict[str, Any]]:
        c = self._active_cartridge
        if not c:
            return None
        return {
            "id": c["id"],
            "name": c["name"],
            "path": c["path"],
            "n_tokens": c["n_tokens"],
            "n_files": c["n_files"],
            "size_mb": c["size_mb"],
            "mount_ms": c["mount_ms"],
        }

    def mount_cartridge(self, hcart_path: Path) -> Dict[str, Any]:
        p = hcart_path.resolve()
        if not p.exists():
            raise FileNotFoundError(f"Cartridge not found: {p}")
        meta, off = read_hcart_header(p)
        snap_slice = ensure_cached_snap_slice(p, meta, off)
        with self._lock:
            if not self.loaded or not self.h:
                raise RuntimeError("HYDRA engine is still loading")
            old = self._active_cartridge
            if old and old.get("snap_ptr"):
                self.lib.hydra7_free_state(old["snap_ptr"])
                self._active_cartridge = None
            t0 = time.perf_counter()
            snap_ptr = self.lib.hydra7_load_state_file(self.h, str(snap_slice).encode("utf-8"))
            if not snap_ptr:
                raise RuntimeError("Failed to load HYDSNAP2 payload from cartridge")
            self.lib.hydra7_restore_state(self.h, snap_ptr)
            mount_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            prefix_ids = [int(x) for x in meta["token_ids"]]
            self._kv_tokens = list(prefix_ids)
            self._active_cartridge = {
                "id": p.stem,
                "name": meta.get("name", p.stem),
                "path": str(p),
                "n_tokens": len(prefix_ids),
                "n_files": len(meta.get("files", [])),
                "size_mb": round(p.stat().st_size / (1024 ** 2), 2),
                "mount_ms": mount_ms,
                "system_prefix": meta["system_prefix"],
                "token_ids": prefix_ids,
                "snap_ptr": snap_ptr,
            }
            return self.active_cartridge_info() or {}

    def unmount_cartridge(self) -> None:
        with self._lock:
            old = self._active_cartridge
            if old and old.get("snap_ptr") and self.lib:
                self.lib.hydra7_free_state(old["snap_ptr"])
            self._active_cartridge = None
            self._kv_tokens = []

    def bake_project_cartridge(
        self,
        root_dir: Path,
        name: Optional[str] = None,
        max_tokens: int = 24000,
        auto_mount: bool = True,
    ) -> Dict[str, Any]:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or root_dir.resolve().name or "project").strip()).strip("_").lower() or "project"
        out_path = CARTRIDGES_DIR / f"{slug}.hcart"
        with self._lock:
            if not self.loaded or not self.h:
                raise RuntimeError("HYDRA engine is still loading")
            tools_blk = render_tools_block(self.tools.get_tools_for_mode("agent"))
            res = bake_folder_to_hcart(
                self.lib, self.h, self.tok, self.p_l0,
                root_dir=root_dir, out_path=out_path, name=name or root_dir.resolve().name,
                max_tokens=max_tokens, tools_block=tools_blk,
            )
        if auto_mount:
            info = self.mount_cartridge(out_path)
            res["mount_ms"] = info.get("mount_ms", 0.0)
            res["mounted"] = True
        return res

    def _sys_effort_key(self, effort: str) -> str:
        # Both Fast ("off") and Balanced ("low") share the SAME system prefix ("low") —
        # Fast skips thinking cleanly via the <think></think> anchor with ZERO KV invalidation!
        return "high" if effort == "high" else "low"

    def build_system_prefix(self, mode: str, effort: str, tools_schema: List[Dict[str, Any]]) -> str:
        if self._active_cartridge is not None:
            return str(self._active_cartridge["system_prefix"])
        cfg = MODE_CONFIGS.get(mode, MODE_CONFIGS["agent"])
        sys_eff = self._sys_effort_key(effort)
        sys_parts = [f"Reasoning effort is set to {sys_eff}.", cfg["system"]]
        t_blk = render_tools_block(tools_schema)
        if t_blk:
            sys_parts.append(t_blk)
        return "<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n"

    def _snap_disk_path(self, key: str, sys_str: str) -> Path:
        h = hashlib.sha256(f"{self.engine_version}|q84kv_v3|{self.max_ctx}|{self.tail_thresh:.2f}|{key}|{sys_str}".encode("utf-8")).hexdigest()[:12]
        d = APP_DATA_DIR / "snaps"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"prefix_{key.replace(':', '_')}_{h}.snap"

    def _ensure_prefix_snapshot(self, mode: str, effort: str, tools_schema: List[Dict[str, Any]]) -> Optional[Tuple[List[int], Any]]:
        key = f"{mode}:{self._sys_effort_key(effort)}"
        if key in self._prefix_snaps:
            return self._prefix_snaps[key]
        sys_str = self.build_system_prefix(mode, effort, tools_schema)
        sys_ids = self.tok.encode(sys_str, add_special_tokens=False).ids
        snap_file = self._snap_disk_path(key, sys_str)

        # FAST PATH: Load pre-computed prefix snapshot from NVMe SSD (~0.08s instead of 28s prefill!)
        if snap_file.exists() and hasattr(self.lib, "hydra7_load_state_file"):
            snap = self.lib.hydra7_load_state_file(self.h, str(snap_file).encode("utf-8"))
            if snap:
                self.lib.hydra7_restore_state(self.h, snap)
                self._kv_tokens = list(sys_ids)
                self._store_snap_in_ram(key, sys_ids, snap)
                return (list(sys_ids), snap)

        # COLD PATH (first run only): Prefill once and persist snapshot to NVMe SSD!
        self.lib.hydra7_reset_state(self.h)
        arr = np.array(sys_ids, dtype=np.int32)
        self.lib.hydra7_prefill_tokens(
            self.h, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr), 0, self.p_l0
        )
        self._kv_tokens = list(sys_ids)
        snap = None
        if hasattr(self.lib, "hydra7_save_state"):
            snap = self.lib.hydra7_save_state(self.h, len(sys_ids))
            if snap:
                if hasattr(self.lib, "hydra7_save_state_file"):
                    self.lib.hydra7_save_state_file(snap, str(snap_file).encode("utf-8"))
                self._store_snap_in_ram(key, sys_ids, snap)
        return (list(sys_ids), snap) if snap else None

    def _store_snap_in_ram(self, key: str, sys_ids: List[int], snap: Any) -> None:
        if len(self._prefix_snaps) >= 3:
            old_k = next(iter(self._prefix_snaps))
            _, old_s = self._prefix_snaps.pop(old_k)
            if old_s:
                self.lib.hydra7_free_state(old_s)
        self._prefix_snaps[key] = (list(sys_ids), snap)

    def build_prompt(
        self,
        history_msgs: List[Dict[str, Any]],
        mode: str,
        effort: str,
        tools_schema: List[Dict[str, Any]],
    ) -> str:
        """Strictly append-only prompt builder: preserves exact past tokens so KV cache hits 100% on Turn 2+!"""
        sys_str = self.build_system_prefix(mode, effort, tools_schema)
        anchor = "<|im_start|>assistant\n<think></think>" if effort == "off" else "<|im_start|>assistant\n<think>"

        def render_one(m: Dict[str, Any], keep_think: bool) -> str:
            role = m["role"]
            if role == "user":
                return f"<|im_start|>user\n{m.get('content', '')}<|im_end|>\n"
            if role == "assistant":
                # Keep raw generated text verbatim when available for 100% bit-exact KV prefix hit!
                think = (m.get("thinking", "") or "") if keep_think else ""
                content = m.get("content", "") or ""
                tcs = m.get("tool_calls") or []
                tc_xml = render_tool_calls_xml(tcs) if tcs else ""
                return f"<|im_start|>assistant\n<think>{think}</think>{content}{tc_xml}<|im_end|>\n"
            if role == "tool":
                return f"<|im_start|>tool\n{m.get('content', '')}\n<|im_end|>\n"
            return ""

        # First try strictly append-only (keep_think=True on all turns -> 100% KV reuse across turns!)
        full_turns = [render_one(m, keep_think=True) for m in history_msgs]
        candidate = sys_str + "".join(full_turns) + anchor
        budget = self.max_ctx - 768
        if len(self.tok.encode(candidate, add_special_tokens=False).ids) <= budget:
            return candidate

        # Only compact (strip old thinking + drop oldest turns) when actually nearing max_ctx!
        last_u = max((i for i, m in enumerate(history_msgs) if m["role"] == "user"), default=0)
        compact_turns = [render_one(m, keep_think=(i >= last_u)) for i, m in enumerate(history_msgs)]
        kept: List[str] = []
        cur_len = len(self.tok.encode(sys_str + anchor, add_special_tokens=False).ids)
        for ts in reversed(compact_turns):
            tl = len(self.tok.encode(ts, add_special_tokens=False).ids)
            if cur_len + tl > budget and kept:
                break
            kept.append(ts)
            cur_len += tl
        kept.reverse()
        return sys_str + "".join(kept) + anchor

    def _prefill_incremental(self, full_ids: List[int], mode: str, effort: str, tools_schema: List[Dict[str, Any]]) -> Tuple[float, int, bool]:
        """
        3-Tier Zero-Wait Prefix Cache:
          1) Active KV exact append (Turn 2, 3, tool loop): 0 ms restore!
          2) RAM StateSnapshot restore (EVERY New Thread / Fast<->Balanced / Thread switch): ~12 ms restore!
          3) Cold mode first time: prefill & save snapshot for all future threads!
        """
        lcp = 0
        lim = min(len(self._kv_tokens), len(full_ids))
        while lcp < lim and self._kv_tokens[lcp] == full_ids[lcp]:
            lcp += 1

        t0 = time.perf_counter()
        if lcp == len(self._kv_tokens) and lcp < len(full_ids) and len(full_ids) < self.max_ctx - 32:
            delta = np.array(full_ids[lcp:], dtype=np.int32)
            self.lib.hydra7_prefill_tokens(
                self.h, delta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(delta), lcp, self.p_l0
            )
            self._kv_tokens = list(full_ids)
            return time.perf_counter() - t0, len(delta), True

        # Tier 1.5: Mounted .hcart Neural State Cartridge (~50 ms VRAM restore -> 0% RAG, 0 re-prefill!)
        if self._active_cartridge is not None:
            c_ids = self._active_cartridge["token_ids"]
            c_ptr = self._active_cartridge["snap_ptr"]
            if len(full_ids) > len(c_ids) and full_ids[: len(c_ids)] == c_ids:
                self.lib.hydra7_restore_state(self.h, c_ptr)
                delta = np.array(full_ids[len(c_ids):], dtype=np.int32)
                self.lib.hydra7_prefill_tokens(
                    self.h, delta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(delta), len(c_ids), self.p_l0
                )
                self._kv_tokens = list(full_ids)
                return time.perf_counter() - t0, len(delta), True

        # Tier 2: Check RAM prefix snapshot (~12 ms restore -> instant New Thread!)
        key = f"{mode}:{self._sys_effort_key(effort)}"
        snap_entry = self._prefix_snaps.get(key)
        if snap_entry is None and hasattr(self.lib, "hydra7_save_state"):
            snap_entry = self._ensure_prefix_snapshot(mode, effort, tools_schema)
            # After creating snapshot, GPU already holds snap_ids!
            if snap_entry and full_ids[: len(snap_entry[0])] == snap_entry[0]:
                delta_ids = full_ids[len(snap_entry[0]):]
                if delta_ids:
                    arr = np.array(delta_ids, dtype=np.int32)
                    self.lib.hydra7_prefill_tokens(
                        self.h, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr), len(snap_entry[0]), self.p_l0
                    )
                self._kv_tokens = list(full_ids)
                return time.perf_counter() - t0, len(full_ids), False

        if snap_entry is not None:
            snap_ids, snap_ptr = snap_entry
            if len(full_ids) > len(snap_ids) and full_ids[: len(snap_ids)] == snap_ids:
                self.lib.hydra7_restore_state(self.h, snap_ptr)
                delta = np.array(full_ids[len(snap_ids):], dtype=np.int32)
                self.lib.hydra7_prefill_tokens(
                    self.h, delta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(delta), len(snap_ids), self.p_l0
                )
                self._kv_tokens = list(full_ids)
                return time.perf_counter() - t0, len(delta), True

        self.lib.hydra7_reset_state(self.h)
        arr = np.array(full_ids, dtype=np.int32)
        self.lib.hydra7_prefill_tokens(
            self.h, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr), 0, self.p_l0
        )
        self._kv_tokens = list(full_ids)
        return time.perf_counter() - t0, len(arr), False

    def _generate_one_step(
        self,
        prompt_ids: List[int],
        mode: str,
        effort: str,
        tools_schema: List[Dict[str, Any]],
        max_new: int,
        temp: float,
        emit: Callable[[Dict[str, Any]], None],
    ) -> Tuple[str, str, Dict[str, Any]]:
        self.lib.hydra7_reset_stats(self.h)
        ttft, n_pre, reused = self._prefill_incremental(prompt_ids, mode, effort, tools_schema)
        emit({"type": "prefill_done", "ttft_s": round(ttft, 2), "n_prefill": n_pre, "kv_reused": reused})
        cur_pos = len(self._kv_tokens)

        in_think = (effort != "off")
        think_ids: List[int] = []
        ans_ids: List[int] = []
        sent_think = 0
        sent_ans = 0
        in_tool_tag = False
        gen_ids: List[int] = []

        def emit_token(tid: int) -> None:
            nonlocal in_think, sent_think, sent_ans, in_tool_tag
            if tid in EOS_IDS:
                return
            if tid == THINK_START_ID:
                in_think = True
                return
            if tid == THINK_END_ID:
                in_think = False
                return
            if in_think:
                think_ids.append(tid)
                full = self.tok.decode(think_ids, skip_special_tokens=False)
                delta = full[sent_think:]
                if delta and not delta.endswith("\ufffd"):
                    emit({"type": "thinking_delta", "delta": delta})
                    sent_think = len(full)
            else:
                ans_ids.append(tid)
                if tid == TOOL_CALL_START_ID:
                    in_tool_tag = True
                    emit({"type": "status", "text": "Đang chuẩn bị lệnh công cụ..."})
                    return
                if tid == TOOL_CALL_END_ID:
                    in_tool_tag = False
                    return
                if not in_tool_tag:
                    full = self.tok.decode(ans_ids, skip_special_tokens=False)
                    cut = full.find("<tool_call>")
                    vis = full[:cut] if cut != -1 else full
                    delta = vis[sent_ans:]
                    if delta and not delta.endswith("\ufffd"):
                        emit({"type": "content_delta", "delta": delta})
                        sent_ans = len(vis)

        first_tok, _ = sample_or_verify_token(self.logits_batch[0], None, temp, 20, 0.9, gen_ids, 1.0, self.rng)
        gen_ids.append(first_tok)
        self._kv_tokens.append(first_tok)
        emit_token(first_tok)
        cur_tok = first_tok

        drafted_tot = 0
        accepted_tot = 0
        t_dec = time.perf_counter()

        while (
            not self._cancel.is_set()
            and len(gen_ids) < max_new
            and cur_tok not in EOS_IDS
            and cur_pos < self.max_ctx - 8
        ):
            k_lim = min(3, max_new - len(gen_ids), self.max_ctx - cur_pos - 4)
            if k_lim <= 0:
                break
            drafts: List[int] = []
            if self.use_ngram:
                drafts = suffix_ngram_draft(self._kv_tokens, max_k=k_lim, min_gram=3)
            if not drafts and self.has_mtp and self.mtp_k > 0:
                kg = self.lib.hydra7_mtp_draft(
                    self.h, cur_tok, cur_pos - 1, min(self.mtp_k, k_lim),
                    self.drafts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                drafts = [int(self.drafts_arr[j]) for j in range(kg)]
                if self.use_ngram and len(drafts) < k_lim:
                    ext = suffix_ngram_draft(self._kv_tokens + drafts, max_k=k_lim - len(drafts), min_gram=3)
                    if ext:
                        drafts.extend(ext)

            k_got = len(drafts)
            B = 1 + k_got
            self.verify_arr[0] = cur_tok
            for j in range(k_got):
                self.verify_arr[1 + j] = drafts[j]

            self.lib.hydra7_verify_batch(
                self.h, self.verify_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, cur_pos, self.p_lb
            )

            n_acc = 0
            emitted: List[int] = []
            for u in range(B):
                du = drafts[u] if u < k_got else None
                pred, ok = sample_or_verify_token(
                    self.logits_batch[u], du, temp, 20, 0.9, gen_ids + emitted, 1.0, self.rng
                )
                emitted.append(pred)
                n_acc += 1
                if u < k_got:
                    drafted_tot += 1
                    if ok:
                        accepted_tot += 1
                    else:
                        break

            self.lib.hydra7_commit_batch(self.h, n_acc, cur_pos)
            cur_pos += n_acc
            stopped = False
            for t in emitted:
                gen_ids.append(t)
                self._kv_tokens.append(t)
                emit_token(t)
                cur_tok = t
                if t in EOS_IDS or len(gen_ids) >= max_new:
                    stopped = True
                    break
            if stopped:
                break

        dt_dec = max(1e-6, time.perf_counter() - t_dec)
        n_dec = max(0, len(gen_ids) - 1)
        tps = n_dec / dt_dec if n_dec > 0 else 0.0
        self._last_tps = tps
        self._last_ttft = ttft

        # Keep exact decoded think/ans (no stripping that breaks KV prefix alignment!)
        full_think = self.tok.decode(think_ids, skip_special_tokens=False)
        full_ans = self.tok.decode(ans_ids, skip_special_tokens=False)
        cut = full_ans.find("<tool_call>")
        vis_final = full_ans[:cut] if cut != -1 else full_ans
        if len(vis_final) > sent_ans:
            emit({"type": "content_delta", "delta": vis_final[sent_ans:]})

        st_tel = self.telemetry()
        step_stats = {
            "tps": round(tps, 2),
            "ttft_s": round(ttft, 2),
            "n_gen": len(gen_ids),
            "n_prefill": n_pre,
            "kv_reused": reused,
            "mtp_acc": f"{accepted_tot}/{drafted_tot}" if drafted_tot else "",
            "t1_pct": st_tel["t1_pct"],
            "vram_gb": st_tel["vram_gb"],
            "ram_gb": st_tel["ram_gb"],
            "ctx_used": len(self._kv_tokens),
        }
        return full_think, full_ans, step_stats

    def run_agent_turn(
        self,
        history_msgs: List[Dict[str, Any]],
        mode: str,
        effort: str,
        temp: float,
        max_new: int,
        max_tool_steps: int,
        auto_approve: bool,
        emit: Callable[[Dict[str, Any]], None],
        request_approval: Callable[..., bool],
        save_message: Callable[..., Dict[str, Any]],
        project_root: Optional[Path] = None,
        project_name: str = "HYDRA Workspace",
        allow_mutating_tools: bool = True,
    ) -> None:
        with self._lock:
            self._cancel.clear()
            task_t0 = time.perf_counter()
            if not self.loaded:
                emit({"type": "status", "text": "Đang nạp HYDRA v11.4 lên RX 5500M..."})
                self.load()

            tools_schema = self.tools.get_tools_for_mode(mode)
            if not allow_mutating_tools:
                tools_schema = [t for t in tools_schema if not self.tools.is_dangerous(t["function"]["name"])]
            working_msgs = list(history_msgs)

            for step in range(1, max_tool_steps + 1):
                if self._cancel.is_set():
                    emit({"type": "status", "text": "Đã dừng theo yêu cầu."})
                    break

                prompt_str = self.build_prompt(working_msgs, mode, effort, tools_schema)
                prompt_ids = self.tok.encode(prompt_str, add_special_tokens=False).ids

                emit({"type": "assistant_start", "step": step})
                thinking, raw_ans, stats = self._generate_one_step(
                    prompt_ids, mode=mode, effort=effort, tools_schema=tools_schema, max_new=max_new, temp=temp, emit=emit
                )
                stats["elapsed_s"] = round(time.perf_counter() - task_t0, 2)

                clean_text, tool_calls = parse_tool_calls(raw_ans) if tools_schema else (raw_ans, [])

                asst_msg = save_message(
                    role="assistant",
                    content=clean_text,
                    thinking=thinking,
                    tool_calls=tool_calls,
                    stats=stats,
                )
                working_msgs.append(asst_msg)
                emit({"type": "assistant_end", "message": asst_msg, "stats": stats})

                if not tool_calls or self._cancel.is_set():
                    break

                for tc in tool_calls:
                    if self._cancel.is_set():
                        break
                    tname = tc["name"]
                    targs = tc.get("arguments") or {}
                    emit({"type": "tool_start", "name": tname, "arguments": targs})
                    t_tool0 = time.perf_counter()

                    if not allow_mutating_tools and self.tools.is_dangerous(tname):
                        res_text = "Công cụ hệ thống bị khóa khi truy cập từ xa (bật Allow Remote Tools trong Settings nếu cần)."
                        shot = ""
                        ok = False
                    else:
                        approved = True
                        if not auto_approve and self.tools.is_dangerous(tname):
                            diff = self.tools.compute_tool_diff(tname, targs, project_root)
                            warn = self.tools.inspect_command_risk(tname, targs, project_root)
                            try:
                                approved = request_approval(tname, targs, diff, warn)
                            except TypeError:
                                approved = request_approval(tname, targs)

                        if not approved:
                            res_text = "Người dùng đã từ chối thực thi lệnh này."
                            shot = ""
                            ok = False
                        else:
                            t_res = self.tools.execute(tname, targs, project_root=project_root)
                            res_text = t_res.text
                            shot = t_res.screenshot_b64
                            ok = t_res.ok

                    t_dt = round(time.perf_counter() - t_tool0, 2)
                    tool_msg = save_message(
                        role="tool",
                        content=res_text,
                        tool_name=tname,
                        screenshot_b64=shot,
                        stats={"elapsed_s": t_dt},
                    )
                    working_msgs.append(tool_msg)
                    emit(
                        {
                            "type": "tool_end",
                            "name": tname,
                            "ok": ok,
                            "output": res_text,
                            "screenshot_b64": shot,
                            "elapsed_s": t_dt,
                            "message": tool_msg,
                        }
                    )

            emit({"type": "done", "elapsed_s": round(time.perf_counter() - task_t0, 2), "telemetry": self.telemetry()})

    def complete_openai(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temp: float = 0.2,
        effort: str = "off",
        on_delta: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, str, Dict[str, Any]]:
        """Direct OpenAI-compatible chat completion for /v1/chat/completions (Cursor/OpenCode/mobile)."""
        with self._lock:
            self._cancel.clear()
            if not self.loaded:
                self.load()
            norm_msgs = []
            for m in messages:
                role = m.get("role", "user")
                if role in ("user", "assistant", "tool"):
                    norm_msgs.append({"role": role, "content": str(m.get("content", ""))})
            prompt_str = self.build_prompt(norm_msgs, "ask", effort, [])
            prompt_ids = self.tok.encode(prompt_str, add_special_tokens=False).ids

            def _emit(ev: Dict[str, Any]) -> None:
                if on_delta and ev.get("type") == "content_delta":
                    on_delta(ev["delta"])

            thinking, raw_ans, stats = self._generate_one_step(
                prompt_ids, mode="ask", effort=effort, tools_schema=[], max_new=max_tokens, temp=temp, emit=_emit
            )
            return thinking, raw_ans, stats

    def close(self) -> None:
        if self.lib and hasattr(self.lib, "hydra7_free_state"):
            for _, snap in self._prefix_snaps.values():
                if snap:
                    self.lib.hydra7_free_state(snap)
            self._prefix_snaps.clear()
        if self.h and self.lib:
            try:
                self.lib.hydra7_save_hot_cache(self.h, str(self.hot_path).encode("utf-8"))
            except Exception:
                pass
            self.lib.hydra7_free(self.h)
            self.h = None
            self.loaded = False
