from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict

from .browser_cdp import CDPBrowser

class ToolRegistry:

    def __init__(self, workdir: str = r"d:\sram-plastic", headless_browser: bool = False):
        self.workdir = Path(workdir).resolve()
        self.browser = CDPBrowser(port=9233, headless=headless_browser)
        self._tools: Dict[str, Callable[..., str]] = {
            "run_python": self.run_python,
            "list_dir": self.list_dir,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "browser_open": self.browser_open,
            "browser_click": self.browser_click,
            "browser_type": self.browser_type,
        }

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def schema_prompt(self) -> str:

        return (
            'Công cụ có sẵn (gọi bằng thẻ [[CALL]]{"tool": "<tên>", "args": {...}}[[/CALL]]):\n'
            "- run_python(code): Chạy đoạn mã Python ngắn và trả về stdout.\n"
            "- list_dir(path): Liệt kê file trong thư mục.\n"
            "- read_file(path, start_line, end_line): Đọc dòng văn bản trong file.\n"
            "- write_file(path, content): Ghi nội dung ra file.\n"
            "- browser_open(url): Mở trang web và trả về danh sách phần tử đánh số [1], [2]...\n"
            "- browser_click(id): Nhấp chuột vào phần tử số `id` trên trình duyệt.\n"
            "- browser_type(id, text): Nhập chữ vào ô số `id` và nhấn Enter.\n"
        )

    def execute(self, tool_name: str, args: Dict[str, Any]) -> str:

        fn = self._tools.get(tool_name)
        if fn is None:
            return f"Lỗi: không có công cụ `{tool_name}`. Hợp lệ: {', '.join(self.tool_names)}"
        try:
            res = str(fn(**(args or {})))
        except Exception as e:
            res = f"Lỗi thực thi `{tool_name}`: {type(e).__name__}: {e}"
        if len(res) > 900:
            res = res[:860] + "\n...[đã cắt gọn]"
        return res

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (self.workdir / p)

    def run_python(self, code: str = "") -> str:

        if not code.strip():
            return "Lỗi: `code` rỗng."
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(self.workdir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            return f"Exit {proc.returncode}\nSTDERR: {err or out}"
        return out if out else "(Chạy thành công, không có output)"

    def list_dir(self, path: str = ".") -> str:

        target = self._resolve(path)
        if not target.exists():
            return f"Thư mục không tồn tại: {target}"
        entries = sorted(os.listdir(target))[:40]
        return "\n".join(entries) if entries else "(Thư mục rỗng)"

    def read_file(self, path: str = "", start_line: int = 1, end_line: int = 40) -> str:

        target = self._resolve(path)
        if not target.exists():
            return f"File không tồn tại: {target}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), int(end_line))
        return "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))

    def write_file(self, path: str = "", content: str = "") -> str:

        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Đã ghi {len(content)} ký tự vào `{target}`."

    def browser_open(self, url: str = "") -> str:

        return self.browser.open_url(url)

    def browser_click(self, id: int = 1) -> str:

        return self.browser.click(int(id))

    def browser_type(self, id: int = 1, text: str = "", press_enter: bool = True) -> str:

        return self.browser.type_text(int(id), text, press_enter=bool(press_enter))

    def close(self):

        self.browser.close()
