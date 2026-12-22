from __future__ import annotations

import difflib
import html
import os
import re
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from .chrome_controller import ChromeController
from .config import DEFAULT_WORKSPACE_DIR


@dataclass
class ToolResult:
    text: str
    screenshot_b64: str = ""
    ok: bool = True


class SandboxViolationError(PermissionError):
    """Raised when a tool attempts to escape the active project's root directory."""


class HydraToolRegistry:
    """
    Production Multi-Project Toolset with STRICT per-project filesystem sandboxing:
      - All file & shell tools operate strictly inside `project_root` (no escaping to engine source or C:\\Windows!).
      - Read-only / web / Chrome tools run cleanly; mutating / exec tools trigger approval in Ask mode.
    """

    MUTATING_TOOLS = {"write_file", "edit_file", "run_powershell", "run_python", "chrome_eval_js"}

    def __init__(self, default_workdir: Path = DEFAULT_WORKSPACE_DIR, cdp_port: int = 9233) -> None:
        self.workdir = default_workdir.resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.chrome = ChromeController(port=cdp_port, headless=False)
        self._schemas: Dict[str, Dict[str, Any]] = {}
        self._handlers: Dict[str, Callable[..., ToolResult]] = {}
        self._register_all()

    def _reg(
        self,
        name: str,
        description: str,
        properties: Dict[str, Any],
        required: List[str],
        handler: Callable[..., ToolResult],
    ) -> None:
        self._schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            },
        }
        self._handlers[name] = handler

    def _register_all(self) -> None:
        self._reg(
            "web_search",
            "Search the web for up-to-date info.",
            {"query": {"type": "string"}},
            ["query"],
            self._web_search,
        )
        self._reg(
            "chrome_open",
            "Open a URL in user's real Chrome and return numbered elements [1],[2]... + page text.",
            {"url": {"type": "string"}},
            ["url"],
            lambda project_root, url="": self._wrap_chrome(self.chrome.open_url, url),
        )
        self._reg(
            "chrome_action",
            "Interact with open Chrome tab: click/type/scroll/read/back/snapshot.",
            {
                "action": {"type": "string", "enum": ["click", "type", "scroll_down", "scroll_up", "read", "back", "snapshot"]},
                "id": {"type": "integer", "description": "Element [id] for click/type"},
                "text": {"type": "string", "description": "Text for type"},
            },
            ["action"],
            self._chrome_action,
        )
        self._reg(
            "list_dir",
            "List files inside the active project folder.",
            {"path": {"type": "string", "description": "Relative path inside active project (default '.')"}},
            [],
            self._list_dir,
        )
        self._reg(
            "read_file",
            "Read lines from a text file inside the active project.",
            {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            ["path"],
            self._read_file,
        )
        self._reg(
            "grep_search",
            "Search for text or symbol across all files inside the active project.",
            {"query": {"type": "string"}, "path": {"type": "string"}},
            ["query"],
            self._grep_search,
        )
        self._reg(
            "write_file",
            "Create/save a file inside the active project ONLY when user explicitly asks to save a file.",
            {"path": {"type": "string"}, "content": {"type": "string"}},
            ["path", "content"],
            self._write_file,
        )
        self._reg(
            "edit_file",
            "Replace exact text in a file inside the active project ONLY when user asks to edit it.",
            {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
            ["path", "old_text", "new_text"],
            self._edit_file,
        )
        self._reg(
            "run_python",
            "Execute Python code inside the active project folder ONLY when user asks to run/compute code.",
            {"code": {"type": "string"}},
            ["code"],
            self._run_python,
        )
        self._reg(
            "run_powershell",
            "Run a Windows PowerShell command inside the active project ONLY when user explicitly asks.",
            {"command": {"type": "string"}},
            ["command"],
            self._run_powershell,
        )

    def get_tools_for_mode(self, mode: str) -> List[Dict[str, Any]]:
        if mode == "ask":
            names = ["web_search", "chrome_open", "chrome_action"]
        elif mode == "plan":
            names = ["web_search", "chrome_open", "chrome_action", "list_dir", "read_file", "grep_search"]
        else:
            names = [
                "web_search", "chrome_open", "chrome_action",
                "list_dir", "read_file", "grep_search", "write_file", "edit_file",
                "run_python", "run_powershell",
            ]
        return [self._schemas[n] for n in names if n in self._schemas]

    def is_dangerous(self, name: str) -> bool:
        return name in self.MUTATING_TOOLS

    def resolve_in_sandbox(self, project_root: Path, rel_or_abs: str) -> Path:
        """Strictly enforce that target path stays inside `project_root` (blocks ../ and external drives)."""
        root = project_root.resolve()
        raw = (rel_or_abs or ".").strip() or "."
        cand = Path(raw)
        target = (cand if cand.is_absolute() else (root / cand)).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise SandboxViolationError(
                f"Bị chặn bởi Sandbox: `{target}` nằm ngoài thư mục dự án đang chọn (`{root}`). "
                f"Hãy thêm thư mục đó làm Project mới ở Sidebar nếu muốn thao tác."
            )
        return target

    def execute(self, name: str, args: Dict[str, Any], project_root: Optional[Path] = None) -> ToolResult:
        fn = self._handlers.get(name)
        if not fn:
            return ToolResult(f"Lỗi: Không tồn tại công cụ `{name}`.", ok=False)
        root = (project_root or self.workdir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        try:
            res = fn(root, **(args or {}))
            if len(res.text) > 2400:
                res.text = res.text[:2340] + "\n...[đã cắt gọn]"
            return res
        except SandboxViolationError as e:
            return ToolResult(str(e), ok=False)
        except Exception as e:
            return ToolResult(f"Lỗi thực thi `{name}`: {type(e).__name__}: {e}", ok=False)

    def _wrap_chrome(self, fn: Callable[..., Tuple[str, str]], *args: Any) -> ToolResult:
        txt, shot = fn(*args)
        return ToolResult(text=txt, screenshot_b64=shot, ok=True)

    def _chrome_action(self, project_root: Path, action: str = "snapshot", id: int = 1, text: str = "") -> ToolResult:
        act = action.strip().lower()
        if act == "click":
            return self._wrap_chrome(self.chrome.click, int(id))
        if act == "type":
            return self._wrap_chrome(self.chrome.type_text, int(id), str(text), True)
        if act == "scroll_down":
            return self._wrap_chrome(self.chrome.scroll, "down", 650)
        if act == "scroll_up":
            return self._wrap_chrome(self.chrome.scroll, "up", 650)
        if act == "read":
            return self._wrap_chrome(self.chrome.read_page, 2200)
        if act == "back":
            return self._wrap_chrome(self.chrome.back)
        return self._wrap_chrome(self.chrome.snapshot)

    def _web_search(self, project_root: Path, query: str = "", max_results: int = 5) -> ToolResult:
        q = query.strip()
        if not q:
            return ToolResult("Lỗi: `query` rỗng.", ok=False)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"}
        results: List[str] = []
        try:
            r = requests.get(
                f"https://www.bing.com/search?q={urllib.parse.quote_plus(q)}&format=rss&setlang=vi",
                headers=headers,
                timeout=8,
            )
            items = re.findall(r"<item>(.*?)</item>", r.text, re.DOTALL | re.IGNORECASE)
            for idx, it in enumerate(items[: int(max_results)], 1):
                tm = re.search(r"<title>(.*?)</title>", it, re.DOTALL)
                lm = re.search(r"<link>(.*?)</link>", it, re.DOTALL)
                dm = re.search(r"<description>(.*?)</description>", it, re.DOTALL)
                title = html.unescape(re.sub(r"<[^>]+>", "", tm.group(1))).strip() if tm else ""
                href = html.unescape(lm.group(1)).strip() if lm else ""
                desc = html.unescape(re.sub(r"<[^>]+>", "", dm.group(1))).strip() if dm else ""
                if title and href:
                    results.append(f"[{idx}] {title}\n    URL: {href}\n    {desc}")
        except Exception:
            pass
        if not results:
            return ToolResult(f"Không có kết quả trực tiếp cho `{q}`.")
        return ToolResult("\n".join(results))

    def _list_dir(self, project_root: Path, path: str = ".") -> ToolResult:
        target = self.resolve_in_sandbox(project_root, path)
        if not target.exists():
            return ToolResult(f"Không tồn tại: {target}", ok=False)
        entries = []
        for item in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:80]:
            tag = "[DIR] " if item.is_dir() else f"({item.stat().st_size:,} B) "
            entries.append(f"{tag}{item.name}")
        return ToolResult(f"Thư mục: {target}\n" + ("\n".join(entries) if entries else "(trống)"))

    def inspect_command_risk(self, name: str, args: Dict[str, Any], project_root: Optional[Path] = None) -> str:
        """Detect suspicious out-of-sandbox paths or destructive shell/Python commands for approval warning."""
        if name not in ("run_powershell", "run_python"):
            return ""
        body = str(args.get("command") or args.get("code") or "")
        low = body.lower()
        flags = []
        if any(k in low for k in (".hydra_studio", "config.json", "c:\\windows", "system32", "sram-plastic")):
            flags.append("truy cập đường dẫn nhạy cảm ngoài dự án")
        if any(k in low for k in ("remove-item", "rm -rf", "rmdir /s", "del /f", "shutil.rmtree", "os.remove", "format ", "shutdown")):
            flags.append("lệnh xóa/phá hủy dữ liệu")
        if re.search(r"[a-zA-Z]:\\", body) and project_root is not None:
            root_low = str(project_root.resolve()).lower()
            for m in re.findall(r"[a-zA-Z]:\\[^\s'\"`]+", body):
                if not m.lower().startswith(root_low):
                    flags.append(f"trỏ tới `{m}` ngoài thư mục dự án")
                    break
        return ("⚠️ Cảnh báo bảo mật: " + "; ".join(flags)) if flags else ""

    def compute_tool_diff(self, name: str, args: Dict[str, Any], project_root: Optional[Path] = None) -> str:
        """Build a real red/green unified diff preview BEFORE user approves write_file/edit_file."""
        root = (project_root or self.workdir).resolve()
        try:
            if name == "edit_file":
                target = self.resolve_in_sandbox(root, str(args.get("path", "")))
                old_s = str(args.get("old_text", ""))
                new_s = str(args.get("new_text", ""))
                if target.exists():
                    cur = target.read_text(encoding="utf-8", errors="replace")
                    updated = cur.replace(old_s, new_s, 1) if old_s in cur else cur
                    diff = list(difflib.unified_diff(cur.splitlines(), updated.splitlines(), fromfile=f"a/{target.name}", tofile=f"b/{target.name}", lineterm="", n=2))
                    return "\n".join(diff[:80])
                diff = list(difflib.unified_diff(old_s.splitlines(), new_s.splitlines(), fromfile="old", tofile="new", lineterm=""))
                return "\n".join(diff[:80])
            if name == "write_file":
                target = self.resolve_in_sandbox(root, str(args.get("path", "")))
                new_s = str(args.get("content", ""))
                old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines() if target.exists() else []
                diff = list(difflib.unified_diff(old_lines, new_s.splitlines(), fromfile=f"a/{target.name}" if old_lines else "/dev/null", tofile=f"b/{target.name}", lineterm="", n=2))
                return "\n".join(diff[:80])
        except Exception:
            return ""
        return ""

    def _grep_search(self, project_root: Path, query: str = "", path: str = ".") -> ToolResult:
        q = query.strip()
        if not q:
            return ToolResult("Lỗi: `query` rỗng.", ok=False)
        target = self.resolve_in_sandbox(project_root, path)
        if not target.exists():
            return ToolResult(f"Không tồn tại: {target}", ok=False)
        skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".pytest_cache"}
        q_low = q.lower()
        hits: List[str] = []
        files_scanned = 0
        for root_d, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            for fn in files:
                fp = Path(root_d) / fn
                try:
                    if fp.stat().st_size > 512_000:
                        continue
                    raw = fp.read_bytes()
                    if b"\x00" in raw[:1024]:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except Exception:
                    continue
                files_scanned += 1
                rel = str(fp.relative_to(project_root.resolve()))
                for ln, line in enumerate(text.splitlines(), 1):
                    if q_low in line.lower():
                        hits.append(f"{rel}:{ln}: {line.strip()[:140]}")
                        if len(hits) >= 40:
                            return ToolResult(f"Tìm thấy >=40 kết quả cho `{q}`:\n" + "\n".join(hits))
        if not hits:
            return ToolResult(f"Không tìm thấy `{q}` trong {files_scanned} file thuộc dự án.")
        return ToolResult(f"Tìm thấy {len(hits)} kết quả cho `{q}` (quét {files_scanned} file):\n" + "\n".join(hits))

    def _read_file(self, project_root: Path, path: str = "", start_line: int = 1, end_line: int = 80) -> ToolResult:
        target = self.resolve_in_sandbox(project_root, path)
        if not target.exists() or not target.is_file():
            return ToolResult(f"File không tồn tại: {target}", ok=False)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), int(end_line))
        body = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
        return ToolResult(f"File: {target} (dòng {s}-{e}/{len(lines)})\n{body}")

    def _write_file(self, project_root: Path, path: str = "", content: str = "") -> ToolResult:
        target = self.resolve_in_sandbox(project_root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ToolResult(f"Đã ghi {len(content)} ký tự vào `{target}`.")

    def _edit_file(self, project_root: Path, path: str = "", old_text: str = "", new_text: str = "") -> ToolResult:
        target = self.resolve_in_sandbox(project_root, path)
        if not target.exists():
            return ToolResult(f"File không tồn tại: {target}", ok=False)
        raw = target.read_text(encoding="utf-8")
        if old_text not in raw:
            return ToolResult("Không tìm thấy `old_text` trong file.", ok=False)
        target.write_text(raw.replace(old_text, new_text, 1), encoding="utf-8")
        return ToolResult(f"Đã cập nhật `{target}` thành công.")

    def _run_python(self, project_root: Path, code: str = "") -> ToolResult:
        if not code.strip():
            return ToolResult("Lỗi: code rỗng.", ok=False)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            return ToolResult(f"Exit {proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}", ok=False)
        return ToolResult(out or "(Chạy thành công, không có output)")

    def _run_powershell(self, project_root: Path, command: str = "") -> ToolResult:
        if not command.strip():
            return ToolResult("Lỗi: command rỗng.", ok=False)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=25,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            return ToolResult(f"Exit {proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}", ok=False)
        return ToolResult(out or "(Chạy thành công, không có output)")

    def close(self) -> None:
        self.chrome.close()
