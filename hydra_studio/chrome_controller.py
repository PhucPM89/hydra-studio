from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import websocket

PROFILE_DIR = Path(__file__).resolve().parent / "chrome_profile"
REAL_USER_DATA = Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\User Data"))

INDEXED_DOM_JS = r"""
(() => {
  const interactive = Array.from(document.querySelectorAll(
    'a[href], button, input:not([type="hidden"]), textarea, select, [role="button"], [role="link"], [role="textbox"], [contenteditable="true"]'
  ));
  document.querySelectorAll('[data-hydra-id]').forEach(e => e.removeAttribute('data-hydra-id'));
  const items = [];
  let idx = 1;
  for (const el of interactive) {
    const rect = el.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none' || parseFloat(style.opacity || '1') < 0.05) continue;
    if (rect.bottom < -100 || rect.top > window.innerHeight * 2.2) continue;

    el.setAttribute('data-hydra-id', String(idx));
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const type = el.getAttribute('type') || '';
    const kind = tag === 'a' ? 'link' : (tag === 'input' ? `input(${type||'text'})` : (tag === 'textarea' ? 'textarea' : (role || tag)));
    let label = (el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('name') || '').trim();
    label = label.replace(/\s+/g, ' ').slice(0, 65);
    if (!label && tag === 'a') label = (el.getAttribute('href') || '').slice(0, 50);
    if (!label) label = '(no-text)';
    items.push(`[${idx}] ${kind} "${label}"`);
    idx++;
    if (idx > 40) break;
  }
  const bodyText = (document.body ? document.body.innerText : '').replace(/\s+/g, ' ').trim().slice(0, 900);
  return JSON.stringify({
    title: document.title || '',
    url: window.location.href,
    scroll_y: Math.round(window.scrollY || 0),
    scroll_h: Math.round(document.documentElement.scrollHeight || 0),
    elements: items,
    text_preview: bodyText
  });
})()
"""


def find_chrome_exe() -> str:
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
    raise FileNotFoundError("Không tìm thấy Google Chrome hoặc Microsoft Edge trên máy!")


def _read_devtools_active_port() -> Optional[Tuple[int, str]]:
    """Read Chrome 144+/159 DevToolsActivePort written by chrome://inspect/#remote-debugging."""
    for base in (REAL_USER_DATA, Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\User Data"))):
        p = base / "DevToolsActivePort"
        if p.exists():
            try:
                lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if len(lines) >= 2 and lines[0].isdigit():
                    return int(lines[0]), lines[1]
            except Exception:
                pass
    return None


def _sync_real_profile_basics() -> None:
    """Fallback only: copy non-locked bookmarks & preferences so helper Chrome isn't blank."""
    src_def = REAL_USER_DATA / "Default"
    dst_def = PROFILE_DIR / "Default"
    if not src_def.exists():
        return
    dst_def.mkdir(parents=True, exist_ok=True)
    for fname in ("Bookmarks", "Preferences", "Favicons"):
        s = src_def / fname
        d = dst_def / fname
        if s.exists() and not d.exists():
            try:
                shutil.copy2(s, d)
            except Exception:
                pass


class ChromeController:
    """
    Zero-SDK Chrome CDP controller that prioritizes attaching DIRECTLY to the user's
    REAL running Chrome (via DevToolsActivePort / port 9222) so all logins, cookies,
    bookmarks, and extensions work seamlessly — never hijacking the HYDRA UI tab!
    """

    def __init__(self, port: int = 9233, headless: bool = False) -> None:
        self.fallback_port = port
        self.headless = headless
        self.proc: Optional[subprocess.Popen] = None
        self.ws: Optional[websocket.WebSocket] = None
        self.attached_mode: str = "disconnected"  # "real_chrome" | "cdp_port" | "managed_profile"
        self._browser_mode: bool = False  # True when connected to /devtools/browser/... (flattened sessionId)
        self._session_id: Optional[str] = None
        self._target_id: Optional[str] = None
        self._msg_id = 0
        self._lock = threading.Lock()

    def is_running(self) -> bool:
        if self.ws is not None:
            return True
        if _read_devtools_active_port() is not None:
            return True
        for p in (9222, self.fallback_port):
            try:
                r = requests.get(f"http://127.0.0.1:{p}/json/version", timeout=0.35)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
        return False

    def _send_raw(self, method: str, params: Optional[dict] = None, session_id: Optional[str] = None) -> dict:
        assert self.ws is not None
        self._msg_id += 1
        req_id = self._msg_id
        payload: Dict[str, Any] = {"id": req_id, "method": method, "params": params or {}}
        if session_id:
            payload["sessionId"] = session_id
        self.ws.send(json.dumps(payload))
        deadline = time.time() + 15.0
        while time.time() < deadline:
            raw = self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})
        raise TimeoutError(f"CDP timeout on {method}")

    def _send_page(self, method: str, params: Optional[dict] = None) -> dict:
        sid = self._session_id if self._browser_mode else None
        return self._send_raw(method, params, session_id=sid)

    def _try_attach_browser_ws(self, ws_url: str, mode_label: str) -> bool:
        try:
            ws = websocket.create_connection(ws_url, timeout=6)
            self.ws = ws
            self._browser_mode = True
            self._session_id = None
            self._target_id = None
            self.attached_mode = mode_label
            return True
        except Exception:
            self.ws = None
            return False

    def _try_attach_http_port(self, port: int, mode_label: str) -> bool:
        try:
            ver = requests.get(f"http://127.0.0.1:{port}/json/version", timeout=0.6).json()
            bws = ver.get("webSocketDebuggerUrl")
            if bws and self._try_attach_browser_ws(bws, mode_label):
                return True
        except Exception:
            pass
        return False

    def _get_page_targets_unlocked(self) -> List[Dict[str, Any]]:
        res = self._send_raw("Target.getTargets")
        infos = res.get("targetInfos", [])
        return [t for t in infos if t.get("type") == "page"]

    def _is_hydra_ui_url(self, url: str) -> bool:
        return "127.0.0.1:8765" in url or "localhost:8765" in url

    def _ensure_page_session_unlocked(self, create_if_none: bool = True, initial_url: str = "about:blank") -> None:
        """Ensure we are attached to a real non-HYDRA tab inside the connected Chrome."""
        targets = self._get_page_targets_unlocked()
        target_ids = {t["targetId"] for t in targets}

        # Reuse our already-attached tab if it is still open and not the HYDRA UI tab
        if self._target_id and self._target_id in target_ids and self._session_id:
            t_cur = next((t for t in targets if t["targetId"] == self._target_id), None)
            if t_cur and not self._is_hydra_ui_url(t_cur.get("url", "")):
                return

        # Pick an existing non-HYDRA, non-devtools tab if available (only if not opening a brand new URL)
        if not create_if_none:
            for t in targets:
                u = t.get("url", "")
                if not self._is_hydra_ui_url(u) and not u.startswith(("chrome://", "devtools://")):
                    self._attach_target_unlocked(t["targetId"])
                    return

        # Otherwise open a fresh clean tab INSIDE the user's real Chrome window!
        res = self._send_raw("Target.createTarget", {"url": initial_url})
        self._attach_target_unlocked(res["targetId"])

    def _attach_target_unlocked(self, target_id: str) -> None:
        res = self._send_raw("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        self._target_id = target_id
        self._session_id = res["sessionId"]
        self._send_page("Page.enable")
        self._send_page("Runtime.enable")
        try:
            self._send_raw("Target.activateTarget", {"targetId": target_id})
        except Exception:
            pass

    def _ensure_connected_unlocked(self, need_page: bool = True, initial_url: str = "about:blank") -> None:
        if self.ws is not None:
            try:
                self._send_raw("Browser.getVersion")
                if need_page:
                    self._ensure_page_session_unlocked(create_if_none=True, initial_url=initial_url)
                return
            except Exception:
                try:
                    self.ws.close()
                except Exception:
                    pass
                self.ws = None
                self._session_id = None
                self._target_id = None

        # 1) PRIORITY 1: Attach directly to user's REAL running Chrome via DevToolsActivePort!
        active = _read_devtools_active_port()
        if active:
            port, path = active
            if self._try_attach_browser_ws(f"ws://127.0.0.1:{port}{path}", "real_chrome"):
                if need_page:
                    self._ensure_page_session_unlocked(create_if_none=True, initial_url=initial_url)
                return

        # 2) PRIORITY 2: Attach to an already-open Chrome CDP port (9222 or fallback 9233)
        if self._try_attach_http_port(9222, "real_chrome"):
            if need_page:
                self._ensure_page_session_unlocked(create_if_none=True, initial_url=initial_url)
            return
        if self._try_attach_http_port(self.fallback_port, "managed_profile"):
            if need_page:
                self._ensure_page_session_unlocked(create_if_none=True, initial_url=initial_url)
            return

        # 3) PRIORITY 3: Launch helper Chrome with synced bookmarks/preferences from user's real profile
        exe = find_chrome_exe()
        _sync_real_profile_basics()
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        args = [
            exe,
            f"--remote-debugging-port={self.fallback_port}",
            f"--user-data-dir={PROFILE_DIR}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-blink-features=AutomationControlled",
            "--window-size=1280,820",
            initial_url,
        ]
        if self.headless:
            args.insert(1, "--headless=new")
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(45):
            if self._try_attach_http_port(self.fallback_port, "managed_profile"):
                if need_page:
                    self._ensure_page_session_unlocked(create_if_none=False, initial_url=initial_url)
                return
            time.sleep(0.2)
        raise RuntimeError("Không kết nối được tới Google Chrome CDP!")

    def _eval_js_unlocked(self, expr: str) -> Any:
        res = self._send_page(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        return res.get("result", {}).get("value", "")

    def _capture_screenshot_unlocked(self, quality: int = 55) -> str:
        try:
            res = self._send_page("Page.captureScreenshot", {"format": "jpeg", "quality": quality})
            return res.get("data", "")
        except Exception:
            return ""

    def _snapshot_unlocked(self, with_screenshot: bool = True) -> Tuple[str, str]:
        raw = str(self._eval_js_unlocked(INDEXED_DOM_JS))
        shot = self._capture_screenshot_unlocked() if with_screenshot else ""
        try:
            data = json.loads(raw)
        except Exception:
            return f"Lỗi đọc DOM: {raw[:250]}", shot
        lines = [
            f"URL: {data.get('url', '')}",
            f"Title: {data.get('title', '')}",
            f"Scroll: {data.get('scroll_y', 0)} / {data.get('scroll_h', 0)} px",
            "Interactive Elements:",
            *(data.get("elements", [])[:35] or ["(không có phần tử tương tác hiển thị)"]),
            f"\nPage Text Preview:\n{data.get('text_preview', '')[:700]}",
        ]
        return "\n".join(lines), shot

    def status(self) -> Dict[str, Any]:
        with self._lock:
            try:
                self._ensure_connected_unlocked(need_page=False)
                targets = self._get_page_targets_unlocked()
                tabs = [
                    {
                        "index": i,
                        "id": t["targetId"],
                        "title": t.get("title", ""),
                        "url": t.get("url", ""),
                        "active": t["targetId"] == self._target_id,
                    }
                    for i, t in enumerate(targets)
                    if not self._is_hydra_ui_url(t.get("url", ""))
                ]
                url, title, shot = "", "", ""
                if self._session_id and self._target_id and any(t["id"] == self._target_id for t in tabs):
                    info_raw = str(
                        self._eval_js_unlocked("JSON.stringify({url: location.href, title: document.title || ''})")
                    )
                    info = json.loads(info_raw or "{}")
                    url = info.get("url", "")
                    title = info.get("title", "")
                    shot = self._capture_screenshot_unlocked(quality=50)
                return {
                    "running": True,
                    "attached_mode": self.attached_mode,
                    "url": url,
                    "title": title,
                    "tabs": tabs,
                    "screenshot_b64": shot,
                }
            except Exception as e:
                return {
                    "running": False,
                    "attached_mode": "disconnected",
                    "url": "",
                    "title": "",
                    "tabs": [],
                    "screenshot_b64": "",
                    "error": str(e),
                }

    def _wait_page_ready_unlocked(self, timeout_s: float = 5.0) -> None:
        """Dynamic load wait: exits in ~0.4s on fast pages, waits up to 5s on heavy SPAs!"""
        time.sleep(0.35)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                st = str(self._eval_js_unlocked("document.readyState"))
                if st == "complete":
                    time.sleep(0.35)
                    return
            except Exception:
                pass
            time.sleep(0.2)

    def open_url(self, url: str) -> Tuple[str, str]:
        with self._lock:
            url = url.strip()
            if not url.startswith(("http://", "https://", "about:", "file://")):
                url = "https://" + url
            self._ensure_connected_unlocked(need_page=True, initial_url=url)
            self._send_page("Page.navigate", {"url": url})
            try:
                if self._target_id:
                    self._send_raw("Target.activateTarget", {"targetId": self._target_id})
            except Exception:
                pass
            self._wait_page_ready_unlocked(5.0)
            return self._snapshot_unlocked(with_screenshot=True)

    def snapshot(self) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=True)
            return self._snapshot_unlocked(with_screenshot=True)

    def click(self, elem_id: int) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=True)
            js = f"""
            (() => {{
              const el = document.querySelector('[data-hydra-id="{int(elem_id)}"]');
              if (!el) return JSON.stringify({{ok: false}});
              el.scrollIntoView({{block: 'center', behavior: 'instant'}});
              const r = el.getBoundingClientRect();
              return JSON.stringify({{ok: true, x: r.left + r.width / 2, y: r.top + r.height / 2}});
            }})()
            """
            info = json.loads(str(self._eval_js_unlocked(js)) or '{"ok":false}')
            if not info.get("ok"):
                return f"Không tìm thấy phần tử [{elem_id}].", self._capture_screenshot_unlocked()
            x, y = float(info["x"]), float(info["y"])
            try:
                self._send_page("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
                self._send_page("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
                self._send_page("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            except Exception:
                self._eval_js_unlocked(f'document.querySelector(\'[data-hydra-id="{int(elem_id)}"]\')?.click()')
            time.sleep(1.6)
            snap, shot = self._snapshot_unlocked(with_screenshot=True)
            return f"Đã bấm [{elem_id}].\n{snap}", shot

    def type_text(self, elem_id: int, text: str, press_enter: bool = True) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=True)
            js_focus = f"""
            (() => {{
              const el = document.querySelector('[data-hydra-id="{int(elem_id)}"]');
              if (!el) return 'NOT_FOUND';
              el.scrollIntoView({{block: 'center', behavior: 'instant'}});
              el.focus();
              if ('value' in el) {{
                el.select && el.select();
                el.value = '';
                el.dispatchEvent(new Event('input', {{bubbles: true}}));
              }}
              return 'OK';
            }})()
            """
            if str(self._eval_js_unlocked(js_focus)) != "OK":
                return f"Không tìm thấy ô nhập [{elem_id}].", self._capture_screenshot_unlocked()
            self._send_page("Input.insertText", {"text": text})
            if press_enter:
                self._send_page("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13})
                self._send_page("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13})
                time.sleep(2.0)
            else:
                time.sleep(0.4)
            snap, shot = self._snapshot_unlocked(with_screenshot=True)
            return f"Đã nhập \"{text}\" vào [{elem_id}].\n{snap}", shot

    def scroll(self, direction: str = "down", amount: int = 650) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=True)
            dy = abs(int(amount)) if direction.lower() != "up" else -abs(int(amount))
            self._eval_js_unlocked(f"window.scrollBy(0, {dy})")
            time.sleep(0.5)
            snap, shot = self._snapshot_unlocked(with_screenshot=True)
            return f"Đã cuộn {direction} {abs(dy)}px.\n{snap}", shot

    def back(self) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=True)
            self._eval_js_unlocked("window.history.back()")
            time.sleep(1.5)
            snap, shot = self._snapshot_unlocked(with_screenshot=True)
            return f"Đã quay lại trang trước.\n{snap}", shot

    def read_page(self, max_chars: int = 2400) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=True)
            max_chars = max(300, min(6000, int(max_chars)))
            js = f"""
            (() => {{
              const main = document.querySelector('article, main, [role="main"]') || document.body;
              const txt = (main ? main.innerText : '').replace(/\\n{{3,}}/g, '\\n\\n').trim();
              return JSON.stringify({{url: location.href, title: document.title, text: txt.slice(0, {max_chars})}});
            }})()
            """
            data = json.loads(str(self._eval_js_unlocked(js)) or "{}")
            return f"URL: {data.get('url','')}\nTitle: {data.get('title','')}\n\n{data.get('text','')}", self._capture_screenshot_unlocked()

    def attach_tab(self, target_id: str) -> Tuple[str, str]:
        with self._lock:
            self._ensure_connected_unlocked(need_page=False)
            self._attach_target_unlocked(target_id)
            time.sleep(0.4)
            return self._snapshot_unlocked(with_screenshot=True)

    def close_agent_tab(self) -> str:
        with self._lock:
            if self.ws is not None and self._target_id:
                try:
                    self._send_raw("Target.closeTarget", {"targetId": self._target_id})
                except Exception:
                    pass
                self._target_id = None
                self._session_id = None
            return "Đã đóng tab điều khiển của Agent (giữ nguyên Chrome của bạn)."

    def close(self) -> str:
        with self._lock:
            try:
                if self.ws is not None:
                    self.ws.close()
            except Exception:
                pass
            self.ws = None
            self._session_id = None
            self._target_id = None
            # NEVER terminate the user's real Chrome! Only terminate helper process if we spawned it.
            if self.proc is not None and self.attached_mode == "managed_profile":
                try:
                    self.proc.terminate()
                except Exception:
                    pass
                self.proc = None
            self.attached_mode = "disconnected"
            return "Đã ngắt kết nối Chrome CDP."
