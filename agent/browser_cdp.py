from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import requests
import websocket

INDEXED_DOM_JS = r"""
(() => {
  const interactive = Array.from(document.querySelectorAll(
    'a[href], button, input:not([type="hidden"]), textarea, select, [role="button"], [role="link"]'
  ));
  const items = [];
  let idx = 1;
  for (const el of interactive) {
    const rect = el.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    if (rect.bottom < 0 || rect.top > window.innerHeight * 2.5) continue;

    el.setAttribute('data-agent-id', String(idx));
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const kind = tag === 'a' ? 'link' : (tag === 'input' || tag === 'textarea' ? 'input' : (role || tag));
    let label = (el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.getAttribute('title') || '').trim();
    label = label.replace(/\s+/g, ' ').slice(0, 60);
    if (!label && tag === 'a') label = (el.getAttribute('href') || '').slice(0, 40);
    if (!label) label = '(no-text)';
    items.push(`[${idx}] ${kind} "${label}"`);
    idx++;
    if (idx > 35) break;
  }
  const bodyText = (document.body ? document.body.innerText : '').replace(/\s+/g, ' ').trim().slice(0, 400);
  return JSON.stringify({
    title: document.title || '',
    url: window.location.href,
    elements: items,
    text_preview: bodyText
  });
})()
"""

def find_browser_exe() -> str:

    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Không tìm thấy Chrome hoặc Edge trên máy!")

class CDPBrowser:

    def __init__(self, port: int = 9233, headless: bool = False):
        self.port = port
        self.headless = headless
        self.proc: Optional[subprocess.Popen] = None
        self.ws: Optional[websocket.WebSocket] = None
        self._msg_id = 0
        self._profile_dir = Path(tempfile.gettempdir()) / f"sram_plastic_cdp_{port}"

    def _ensure_started(self):

        if self.ws is not None:
            return
        exe = find_browser_exe()
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        args = [
            exe,
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self._profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1200,820",
            "about:blank",
        ]
        if self.headless:
            args.insert(1, "--headless=new")

        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ws_url = None
        for _ in range(40):
            try:
                tabs = requests.get(f"http://127.0.0.1:{self.port}/json", timeout=0.5).json()
                for t in tabs:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.2)

        if not ws_url:
            raise RuntimeError(f"Không kết nối được tới cổng CDP {self.port}!")

        self.ws = websocket.create_connection(ws_url, timeout=15)
        self._send("Page.enable")
        self._send("Runtime.enable")

    def _send(self, method: str, params: Optional[dict] = None) -> dict:

        assert self.ws is not None
        self._msg_id += 1
        req_id = self._msg_id
        self.ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            raw = self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                return msg.get("result", {})

    def _eval_js(self, expr: str) -> str:

        res = self._send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return str(res.get("result", {}).get("value", ""))

    def snapshot(self) -> str:

        self._ensure_started()
        raw = self._eval_js(INDEXED_DOM_JS)
        try:
            data = json.loads(raw)
        except Exception:
            return f"Lỗi đọc DOM: {raw[:200]}"
        lines = [
            f"URL: {data.get('url', '')}",
            f"Title: {data.get('title', '')}",
            "Elements:",
            *data.get("elements", [])[:25],
            f"Text: {data.get('text_preview', '')[:300]}",
        ]
        return "\n".join(lines)

    def open_url(self, url: str) -> str:

        self._ensure_started()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        self._send("Page.navigate", {"url": url})
        time.sleep(2.2)
        return self.snapshot()

    def click(self, elem_id: int) -> str:

        self._ensure_started()
        js = f"""
        (() => {{
          const el = document.querySelector('[data-agent-id="{int(elem_id)}"]');
          if (!el) return 'NOT_FOUND';
          el.scrollIntoView({{block: 'center'}});
          el.click();
          return 'CLICKED';
        }})()
        """
        status = self._eval_js(js)
        if status != "CLICKED":
            return f"Không tìm thấy phần tử [{elem_id}] trên trang."
        time.sleep(1.5)
        return f"Đã bấm [{elem_id}].\n" + self.snapshot()

    def type_text(self, elem_id: int, text: str, press_enter: bool = True) -> str:

        self._ensure_started()
        safe_text = json.dumps(text)
        js = f"""
        (() => {{
          const el = document.querySelector('[data-agent-id="{int(elem_id)}"]');
          if (!el) return 'NOT_FOUND';
          el.focus();
          el.value = {safe_text};
          el.dispatchEvent(new Event('input', {{bubbles: true}}));
          el.dispatchEvent(new Event('change', {{bubbles: true}}));
          if ({'true' if press_enter else 'false'}) {{
            el.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true}}));
            if (el.form) el.form.submit();
          }}
          return 'TYPED';
        }})()
        """
        status = self._eval_js(js)
        if status != "TYPED":
            return f"Không tìm thấy ô nhập [{elem_id}]."
        time.sleep(1.8 if press_enter else 0.4)
        return f"Đã nhập vào [{elem_id}].\n" + self.snapshot()

    def close(self):

        try:
            if self.ws is not None:
                self.ws.close()
        except Exception:
            pass
        self.ws = None
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
