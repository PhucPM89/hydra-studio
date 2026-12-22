from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import requests


class CloudTunnelManager:
    """Manages 1-click HTTPS remote tunnel (ngrok or cloudflared) to expose local HYDRA Studio securely."""

    def __init__(self, port: int = 8765) -> None:
        self.port = port
        self._lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.provider: str = ""
        self.public_url: str = ""
        self.error: str = ""

    def available_providers(self) -> List[str]:
        out = []
        if shutil.which("cloudflared"):
            out.append("cloudflared")
        if shutil.which("ngrok"):
            out.append("ngrok")
        return out

    def status(self) -> Dict[str, Any]:
        with self._lock:
            alive = self.proc is not None and self.proc.poll() is None
            if not alive and self.proc is not None:
                self.proc = None
                self.public_url = ""
            return {
                "running": alive,
                "provider": self.provider if alive else "",
                "public_url": self.public_url if alive else "",
                "available": self.available_providers(),
                "error": self.error,
            }

    def start(self, preferred: str = "") -> Dict[str, Any]:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None and self.public_url:
                return self.status()
            self.error = ""
            avail = self.available_providers()
            if not avail:
                self.error = "Chưa cài `cloudflared` hoặc `ngrok`. Hãy cài 1 trong 2 để bật truy cập Cloud."
                return self.status()
            prov = preferred if preferred in avail else avail[0]
            self.provider = prov
            self.public_url = ""

            if prov == "ngrok":
                self.proc = subprocess.Popen(
                    ["ngrok", "http", str(self.port), "--log=stdout"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                for _ in range(30):
                    if self.proc.poll() is not None:
                        out = self.proc.stdout.read() if self.proc.stdout else ""
                        self.error = f"ngrok thoát sớm (cần chạy `ngrok config add-authtoken <token>` 1 lần): {out[:240]}"
                        self.proc = None
                        break
                    try:
                        r = requests.get("http://127.0.0.1:4040/api/tunnels", timeout=0.6).json()
                        for t in r.get("tunnels", []):
                            if str(t.get("public_url", "")).startswith("https://"):
                                self.public_url = t["public_url"]
                                break
                        if self.public_url:
                            break
                    except Exception:
                        pass
                    time.sleep(0.35)
                if not self.public_url and not self.error:
                    self.error = "Không lấy được URL từ ngrok (hãy kiểm tra authtoken của ngrok)."
            else:
                self.proc = subprocess.Popen(
                    ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{self.port}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                deadline = time.time() + 14.0
                while time.time() < deadline and self.proc.poll() is None:
                    line = self.proc.stdout.readline() if self.proc.stdout else ""
                    m = re.search(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com", line)
                    if m:
                        self.public_url = m.group(0)
                        break
                if not self.public_url:
                    self.error = "Không lấy được URL từ cloudflared."
        return self.status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self.proc is not None:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=3)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                self.proc = None
            self.public_url = ""
            self.provider = ""
            self.error = ""
        return self.status()


def run_cloud_agent_turn(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    history_msgs: List[Dict[str, Any]],
    tools_schema: List[Dict[str, Any]],
    temp: float,
    max_tokens: int,
    max_tool_steps: int,
    auto_approve: bool,
    allow_mutating_tools: bool,
    tool_registry: Any,
    project_root: Any,
    emit: Callable[[Dict[str, Any]], None],
    request_approval: Callable[[str, Dict[str, Any], str, str], bool],
    save_message: Callable[..., Dict[str, Any]],
    cancel_ev: threading.Event,
) -> None:
    """Full OpenAI-compatible ReAct Tool-Calling loop for Hybrid Cloud LLM providers."""
    if not api_key.strip():
        raise ValueError("Chưa cấu hình Cloud API Key trong Settings → Cloud & API.")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}

    oai_msgs: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in history_msgs:
        r = m.get("role")
        if r == "user":
            oai_msgs.append({"role": "user", "content": m.get("content", "")})
        elif r == "assistant" and m.get("content"):
            oai_msgs.append({"role": "assistant", "content": m.get("content", "")})

    task_t0 = time.perf_counter()
    for step in range(1, max_tool_steps + 1):
        if cancel_ev.is_set():
            break
        emit({"type": "assistant_start", "step": step})
        t_step = time.perf_counter()
        payload: Dict[str, Any] = {
            "model": model,
            "messages": oai_msgs,
            "temperature": temp,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools_schema:
            payload["tools"] = tools_schema

        text_parts: List[str] = []
        tc_acc: Dict[int, Dict[str, str]] = {}
        ttft = None

        with requests.post(url, headers=headers, json=payload, stream=True, timeout=60) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Cloud API HTTP {resp.status_code}: {resp.text[:260]}")
            for raw_line in resp.iter_lines(decode_unicode=True):
                if cancel_ev.is_set():
                    break
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                body = raw_line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                    delta = chunk["choices"][0].get("delta", {})
                except Exception:
                    continue
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t_step
                        emit({"type": "prefill_done", "ttft_s": round(ttft, 2), "n_prefill": 0, "kv_reused": False})
                    text_parts.append(delta["content"])
                    emit({"type": "content_delta", "delta": delta["content"]})
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = tc_acc.setdefault(idx, {"id": tc.get("id") or f"call_{step}_{idx}", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]

        full_text = "".join(text_parts)
        parsed_tcs: List[Dict[str, Any]] = []
        oai_tcs: List[Dict[str, Any]] = []
        for idx in sorted(tc_acc.keys()):
            slot = tc_acc[idx]
            try:
                args = json.loads(slot["arguments"] or "{}")
            except Exception:
                args = {}
            parsed_tcs.append({"name": slot["name"], "arguments": args})
            oai_tcs.append({"id": slot["id"], "type": "function", "function": {"name": slot["name"], "arguments": slot["arguments"] or "{}"}})

        elapsed = round(time.perf_counter() - task_t0, 2)
        st = {"tps": 0, "ttft_s": round(ttft or (time.perf_counter() - t_step), 2), "n_gen": len(full_text.split()), "elapsed_s": elapsed, "provider": model}
        asst = save_message(role="assistant", content=full_text, tool_calls=parsed_tcs, stats=st)
        emit({"type": "assistant_end", "message": asst, "stats": st})

        if not parsed_tcs or cancel_ev.is_set():
            break

        oai_msgs.append({"role": "assistant", "content": full_text or None, "tool_calls": oai_tcs})
        for slot_i, tc in enumerate(parsed_tcs):
            if cancel_ev.is_set():
                break
            tname, targs = tc["name"], tc["arguments"]
            emit({"type": "tool_start", "name": tname, "arguments": targs})
            t_tool0 = time.perf_counter()
            if not allow_mutating_tools and tool_registry.is_dangerous(tname):
                res_text, shot, ok = "Công cụ hệ thống bị khóa khi truy cập từ xa.", "", False
            else:
                approved = True
                if not auto_approve and tool_registry.is_dangerous(tname):
                    diff = tool_registry.compute_tool_diff(tname, targs, project_root)
                    warn = tool_registry.inspect_command_risk(tname, targs, project_root)
                    approved = request_approval(tname, targs, diff, warn)
                if not approved:
                    res_text, shot, ok = "Người dùng đã từ chối.", "", False
                else:
                    tr = tool_registry.execute(tname, targs, project_root=project_root)
                    res_text, shot, ok = tr.text, tr.screenshot_b64, tr.ok
            t_dt = round(time.perf_counter() - t_tool0, 2)
            tmsg = save_message(role="tool", content=res_text, tool_name=tname, screenshot_b64=shot, stats={"elapsed_s": t_dt})
            emit({"type": "tool_end", "name": tname, "ok": ok, "output": res_text, "screenshot_b64": shot, "elapsed_s": t_dt, "message": tmsg})
            oai_msgs.append({"role": "tool", "tool_call_id": oai_tcs[slot_i]["id"], "content": res_text})
