from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel

from .cartridge import CARTRIDGES_DIR, list_cartridges
from .cloud_bridge import CloudTunnelManager, run_cloud_agent_turn
from .config import APP_DATA_DIR, AppConfig
from .db import HistoryDB
from .engine import MODE_CONFIGS, HydraAgentEngine
from .tools import HydraToolRegistry, SandboxViolationError

STATIC_DIR = Path(__file__).resolve().parent / "static"

cfg = AppConfig()
db = HistoryDB()
tools = HydraToolRegistry()
engine = HydraAgentEngine(tools=tools, max_ctx=32768, threads=8)
tunnel = CloudTunnelManager(port=8765)


def _bg_load_engine() -> None:
    try:
        engine.engine_profile = str(cfg.get("engine_profile", "v11"))
        engine.set_tail_thresh(float(cfg.get("tail_thresh", 0.0)))
        engine.load()
        print(f"[HYDRA Prod] Engine ready + prefix snapshot saved in {engine.load_s:.1f}s!", flush=True)
    except Exception as e:
        engine.load_error = str(e)
        print(f"[HYDRA Prod] Engine load failed: {e}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_bg_load_engine, daemon=True).start()
    yield
    tunnel.stop()
    tools.close()
    engine.close()


app = FastAPI(title="HYDRA Studio — Production Local & Cloud Agent", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8765", "http://localhost:8765"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


def _allowed_hosts() -> set[str]:
    hosts = {"127.0.0.1:8765", "localhost:8765", "127.0.0.1", "localhost", "testserver"}
    st = tunnel.status()
    if st.get("public_url"):
        h = st["public_url"].replace("https://", "").replace("http://", "").split("/")[0]
        if h:
            hosts.add(h)
    return hosts


def _is_host_and_origin_safe(headers: Any) -> bool:
    """Blocks DNS Rebinding & cross-origin browser attacks against localhost daemon."""
    host_hdr = str(headers.get("host", "")).lower().strip()
    if host_hdr and host_hdr not in _allowed_hosts():
        return False
    origin = str(headers.get("origin", "")).lower().strip()
    if origin:
        origin_host = origin.replace("https://", "").replace("http://", "").split("/")[0]
        if origin_host not in _allowed_hosts():
            return False
    return True


def _is_local_request(host: Optional[str], headers: Any) -> bool:
    """Loopback requests without reverse-proxy forwarding headers are local Desktop calls."""
    if headers.get("x-forwarded-for") or headers.get("cf-connecting-ip") or headers.get("x-real-ip"):
        return False
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _extract_token(headers: Any, cookies: Any, query_params: Any) -> str:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if query_params.get("token"):
        return str(query_params.get("token")).strip()
    if cookies.get("hydra_auth"):
        return str(cookies.get("hydra_auth")).strip()
    return ""


def _is_authorized(host: Optional[str], headers: Any, cookies: Any, query_params: Any) -> bool:
    if _is_local_request(host, headers):
        return True
    tok = _extract_token(headers, cookies, query_params)
    expected = str(cfg.get("api_key", ""))
    return bool(tok) and bool(expected) and secrets.compare_digest(tok, expected)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if not _is_host_and_origin_safe(request.headers):
        return JSONResponse({"detail": "Forbidden — Invalid Host or Origin (DNS rebinding blocked)."}, status_code=403)
    # Public static shell + login endpoint so remote users can enter their API Key cleanly
    if path in ("/", "/favicon.ico", "/api/auth/login", "/api/auth/check"):
        return await call_next(request)
    host = request.client.host if request.client else ""
    if not _is_authorized(host, request.headers, request.cookies, request.query_params):
        return JSONResponse({"detail": "Unauthorized — cung cấp Bearer API Key để truy cập từ xa."}, status_code=401)
    return await call_next(request)


# ---------------- Pydantic Models ----------------
class LoginReq(BaseModel):
    token: str


class ProjectCreate(BaseModel):
    root_path: str
    name: Optional[str] = None
    create_if_missing: bool = True


class ConvCreate(BaseModel):
    title: str = "New thread"
    mode: str = "agent"
    effort: str = "low"
    project_id: str = "default"


class ConvUpdate(BaseModel):
    title: Optional[str] = None
    mode: Optional[str] = None
    effort: Optional[str] = None
    pinned: Optional[bool] = None
    project_id: Optional[str] = None


class ConfigUpdate(BaseModel):
    tail_thresh: Optional[float] = None
    default_provider: Optional[str] = None
    cloud_base_url: Optional[str] = None
    cloud_api_key: Optional[str] = None
    cloud_model: Optional[str] = None
    allow_remote_tools: Optional[bool] = None


class ChromeUrlReq(BaseModel):
    url: str


class ChromeTabReq(BaseModel):
    target_id: str


class FileSaveReq(BaseModel):
    project_id: str = "default"
    path: str
    content: str


class TunnelStartReq(BaseModel):
    provider: str = ""


class CartridgeBakeReq(BaseModel):
    project_id: Optional[str] = None
    name: Optional[str] = None
    max_tokens: int = 24000


class CartridgeMountReq(BaseModel):
    cartridge_id: str = ""
    path: str = ""


class OpenAIChatReq(BaseModel):
    model: str = "hydra-qwen4-35b"
    messages: List[Dict[str, Any]]
    temperature: float = 0.2
    max_tokens: int = 512
    stream: bool = False


# ---------------- Auth & Shell ----------------
@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def serve_favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="8" fill="#18181b"/>'
        '<path d="M16 7 8 11.5 16 16l8-4.5L16 7Zm-8 9 8 4.5 8-4.5M8 20.5 16 25l8-4.5" '
        'fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/auth/check")
def api_auth_check(request: Request):
    host = request.client.host if request.client else ""
    local = _is_local_request(host, request.headers)
    authed = _is_authorized(host, request.headers, request.cookies, request.query_params)
    return {"authorized": authed, "is_local": local}


@app.post("/api/auth/login")
def api_auth_login(req: LoginReq):
    expected = str(cfg.get("api_key", ""))
    if not secrets.compare_digest(req.token.strip(), expected):
        raise HTTPException(status_code=401, detail="API Key không đúng.")
    resp = JSONResponse({"ok": True})
    resp.set_cookie("hydra_auth", expected, httponly=True, samesite="lax", max_age=86400 * 14)
    return resp


# ---------------- Status & Config ----------------
@app.get("/api/status")
def api_status():
    return {
        "telemetry": engine.telemetry(),
        "modes": {k: {"label": v["label"], "default_effort": v["default_effort"]} for k, v in MODE_CONFIGS.items()},
        "chrome_running": tools.chrome.is_running(),
        "cloud_tunnel": tunnel.status(),
        "config": cfg.snapshot(mask_secrets=True),
    }


@app.get("/api/config")
def api_get_config():
    return {"config": cfg.snapshot(mask_secrets=True)}


@app.post("/api/config")
def api_update_config(req: ConfigUpdate):
    patch = req.model_dump(exclude_none=True)
    updated = cfg.update(patch)
    if req.tail_thresh is not None:
        engine.set_tail_thresh(req.tail_thresh)
    return {"ok": True, "config": updated, "telemetry": engine.telemetry()}


@app.post("/api/config/rotate-key")
def api_rotate_key():
    new_key = cfg.rotate_api_key()
    return {"ok": True, "api_key": new_key}


@app.post("/api/settings")
def api_settings_compat(req: ConfigUpdate):
    return api_update_config(req)


# ---------------- Projects (Multi-Project Workspace) ----------------
@app.get("/api/projects")
def api_list_projects():
    return {"projects": db.list_projects()}


@app.post("/api/projects")
def api_add_project(req: ProjectCreate):
    try:
        proj = db.add_project(req.root_path, name=req.name, create_if_missing=req.create_if_missing)
        return {"project": proj}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/projects/pick")
def api_pick_project_folder(request: Request):
    """Opens native Windows folder picker dialog (local Desktop only)."""
    host = request.client.host if request.client else ""
    if not _is_local_request(host, request.headers):
        raise HTTPException(status_code=400, detail="Folder picker chỉ dùng khi chạy trên máy cục bộ; hãy nhập đường dẫn trực tiếp.")
    selected = {"path": ""}

    def _pick() -> None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            p = filedialog.askdirectory(title="Chọn thư mục dự án cho HYDRA Agent")
            root.destroy()
            selected["path"] = p or ""
        except Exception:
            selected["path"] = ""

    t = threading.Thread(target=_pick)
    t.start()
    t.join(timeout=120)
    return {"path": selected["path"]}


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str):
    if project_id == "default":
        raise HTTPException(status_code=400, detail="Không thể xóa Workspace mặc định.")
    ok = db.delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"ok": True}


# ---------------- Neural State Cartridges (.hcart — Zero-RAG Codebase Memory) ----------------
@app.get("/api/cartridges")
def api_list_cartridges():
    return {
        "cartridges": list_cartridges(),
        "active": engine.active_cartridge_info(),
        "dir": str(CARTRIDGES_DIR),
    }


@app.post("/api/cartridges/bake")
def api_bake_cartridge(req: CartridgeBakeReq):
    root = _project_root(req.project_id)
    try:
        res = engine.bake_project_cartridge(
            root_dir=root,
            name=req.name or root.name,
            max_tokens=max(1024, min(28000, int(req.max_tokens))),
            auto_mount=True,
        )
        return {"ok": True, "cartridge": res, "active": engine.active_cartridge_info()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/cartridges/mount")
def api_mount_cartridge(req: CartridgeMountReq):
    try:
        if req.path:
            p = Path(req.path).resolve()
            if p.suffix.lower() != ".hcart":
                raise ValueError("Chỉ chấp nhận file .hcart hợp lệ.")
        elif req.cartridge_id:
            safe_id = Path(req.cartridge_id).name
            if not safe_id.endswith(".hcart"):
                safe_id += ".hcart"
            p = (CARTRIDGES_DIR / safe_id).resolve()
            p.relative_to(CARTRIDGES_DIR.resolve())
        else:
            raise ValueError("Thiếu cartridge_id hoặc path.")
        info = engine.mount_cartridge(p)
        return {"ok": True, "active": info}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/cartridges/unmount")
def api_unmount_cartridge():
    engine.unmount_cartridge()
    return {"ok": True, "active": None}


@app.delete("/api/cartridges/{cartridge_id}")
def api_delete_cartridge(cartridge_id: str):
    safe_id = Path(cartridge_id).name
    if not safe_id.endswith(".hcart"):
        safe_id += ".hcart"
    p = (CARTRIDGES_DIR / safe_id).resolve()
    try:
        p.relative_to(CARTRIDGES_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid cartridge path")
    if not p.exists():
        raise HTTPException(status_code=404, detail="Cartridge not found")
    act = engine.active_cartridge_info()
    if act and Path(act["path"]).resolve() == p:
        engine.unmount_cartridge()
    p.unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/files")
def api_list_files(project_id: str = "default", subpath: str = ""):
    proj = db.get_project(project_id) or db.default_project
    proj_root = Path(proj["root_path"]).resolve()
    try:
        cur = tools.resolve_in_sandbox(proj_root, subpath or ".")
    except SandboxViolationError as e:
        raise HTTPException(status_code=403, detail=str(e))
    items = []
    if cur.exists() and cur.is_dir():
        for p in sorted(cur.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:120]:
            try:
                st = p.stat()
                rel = str(p.relative_to(proj_root)).replace("\\", "/")
                items.append({
                    "name": p.name,
                    "rel_path": rel,
                    "is_dir": p.is_dir(),
                    "size": 0 if p.is_dir() else st.st_size,
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
    rel_cur = "" if cur == proj_root else str(cur.relative_to(proj_root)).replace("\\", "/")
    parent_rel = "" if not rel_cur else ("/".join(rel_cur.split("/")[:-1]))
    return {"project": proj, "root": str(proj_root), "subpath": rel_cur, "parent": parent_rel, "items": items}


@app.get("/api/file-content")
def api_file_content(project_id: str = "default", path: str = ""):
    proj = db.get_project(project_id) or db.default_project
    proj_root = Path(proj["root_path"]).resolve()
    if not path.strip():
        raise HTTPException(status_code=400, detail="Missing path")
    try:
        target = tools.resolve_in_sandbox(proj_root, path)
    except SandboxViolationError as e:
        raise HTTPException(status_code=403, detail=str(e))
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    st = target.stat()
    raw = target.read_bytes()
    if b"\x00" in raw[:2048]:
        return {
            "name": target.name, "rel_path": str(target.relative_to(proj_root)).replace("\\", "/"),
            "size": st.st_size, "mtime": st.st_mtime, "is_binary": True, "lines": 0, "content": "(Binary file — không hỗ trợ xem dạng văn bản)"
        }
    text = raw[:200_000].decode("utf-8", errors="replace")
    truncated = len(raw) > 200_000
    return {
        "name": target.name,
        "rel_path": str(target.relative_to(proj_root)).replace("\\", "/"),
        "size": st.st_size,
        "mtime": st.st_mtime,
        "is_binary": False,
        "truncated": truncated,
        "lines": text.count("\n") + (1 if text else 0),
        "content": text,
    }


@app.post("/api/file-save")
def api_file_save(req: FileSaveReq):
    proj = db.get_project(req.project_id) or db.default_project
    proj_root = Path(proj["root_path"]).resolve()
    try:
        target = tools.resolve_in_sandbox(proj_root, req.path)
    except SandboxViolationError as e:
        raise HTTPException(status_code=403, detail=str(e))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req.content, encoding="utf-8")
    st = target.stat()
    return {"ok": True, "size": st.st_size, "mtime": st.st_mtime, "lines": req.content.count("\n") + (1 if req.content else 0)}


@app.get("/api/search")
def api_search_project(project_id: str = "default", q: str = ""):
    proj = db.get_project(project_id) or db.default_project
    proj_root = Path(proj["root_path"]).resolve()
    if not q.strip():
        return {"matches": []}
    res = tools.execute("grep_search", {"query": q.strip()}, project_root=proj_root)
    matches = []
    for line in res.text.splitlines()[1:]:
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            matches.append({"path": parts[0].replace("\\", "/"), "line": int(parts[1]), "text": parts[2].strip()})
    return {"matches": matches}


# ---------------- Conversations ----------------
@app.get("/api/conversations")
def api_list_conversations(q: str = "", project_id: str = ""):
    return {"conversations": db.list_conversations(query=q, project_id=project_id)}


@app.post("/api/conversations")
def api_create_conversation(req: ConvCreate):
    conv = db.create_conversation(title=req.title, mode=req.mode, effort=req.effort, project_id=req.project_id)
    return {"conversation": conv}


@app.get("/api/conversations/{conv_id}")
def api_get_conversation(conv_id: str):
    conv = db.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    proj = db.get_project(conv["project_id"]) or db.default_project
    return {"conversation": conv, "project": proj, "messages": db.get_messages(conv_id)}


@app.patch("/api/conversations/{conv_id}")
def api_update_conversation(conv_id: str, req: ConvUpdate):
    conv = db.update_conversation(
        conv_id, title=req.title, mode=req.mode, effort=req.effort, pinned=req.pinned, project_id=req.project_id
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"conversation": conv}


@app.delete("/api/conversations/{conv_id}")
def api_delete_conversation(conv_id: str):
    if not db.delete_conversation(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"ok": True}


@app.get("/api/conversations/{conv_id}/export")
def api_export_conversation(conv_id: str, fmt: str = "md"):
    conv = db.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if fmt == "json":
        return JSONResponse({"conversation": conv, "messages": db.get_messages(conv_id)})
    return PlainTextResponse(db.export_markdown(conv_id), media_type="text/markdown; charset=utf-8")


# ---------------- Cloud Tunnel & OpenAI-Compatible API ----------------
@app.get("/api/cloud/status")
def api_cloud_status():
    return tunnel.status()


@app.post("/api/cloud/start")
def api_cloud_start(req: TunnelStartReq):
    return tunnel.start(preferred=req.provider)


@app.post("/api/cloud/stop")
def api_cloud_stop():
    return tunnel.stop()


@app.get("/v1/models")
def openai_models():
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": "hydra-qwen4-35b", "object": "model", "created": now, "owned_by": "hydra-local"},
        ],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(req: OpenAIChatReq):
    cid = "chatcmpl-" + uuid.uuid4().hex[:16]
    created = int(time.time())
    if not req.stream:
        _, text, stats = await asyncio.to_thread(
            engine.complete_openai, req.messages, req.max_tokens, req.temperature, "off", None
        )
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": stats.get("n_prefill", 0), "completion_tokens": stats.get("n_gen", 0), "total_tokens": stats.get("n_prefill", 0) + stats.get("n_gen", 0)},
        }

    q: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _worker() -> None:
        try:
            def _on_delta(d: str) -> None:
                chunk = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                    "choices": [{"index": 0, "delta": {"content": d}, "finish_reason": None}],
                }
                loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
            engine.complete_openai(req.messages, req.max_tokens, req.temperature, "off", _on_delta)
            end_chunk = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(end_chunk)}\n\n")
            loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _gen():
        while True:
            item = await q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(_gen(), media_type="text/event-stream")


# ---------------- Chrome CDP ----------------
@app.get("/api/chrome/status")
def api_chrome_status():
    return tools.chrome.status()


@app.post("/api/chrome/open")
def api_chrome_open(req: ChromeUrlReq):
    txt, shot = tools.chrome.open_url(req.url)
    st = tools.chrome.status()
    st["text"] = txt
    if shot:
        st["screenshot_b64"] = shot
    return st


@app.post("/api/chrome/attach")
def api_chrome_attach(req: ChromeTabReq):
    txt, shot = tools.chrome.attach_tab(req.target_id)
    st = tools.chrome.status()
    st["text"] = txt
    if shot:
        st["screenshot_b64"] = shot
    return st


@app.post("/api/chrome/back")
def api_chrome_back():
    txt, shot = tools.chrome.back()
    st = tools.chrome.status()
    st["text"] = txt
    if shot:
        st["screenshot_b64"] = shot
    return st


@app.post("/api/chrome/close")
def api_chrome_close():
    msg = tools.chrome.close_agent_tab()
    st = tools.chrome.status()
    st["message"] = msg
    return st


# ---------------- WebSocket Streaming Agent ----------------
@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    host = ws.client.host if ws.client else ""
    if not _is_host_and_origin_safe(ws.headers) or not _is_authorized(host, ws.headers, ws.cookies, ws.query_params):
        await ws.close(code=4401)
        return
    await ws.accept()
    is_local = _is_local_request(host, ws.headers)
    loop = asyncio.get_running_loop()
    approval_ev = threading.Event()
    approval_res = {"approved": False}
    cloud_cancel_ev = threading.Event()
    worker_thread: Optional[threading.Thread] = None

    def send_threadsafe(payload: Dict[str, Any]) -> None:
        asyncio.run_coroutine_threadsafe(ws.send_json(payload), loop)

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            action = data.get("action")

            if action == "stop":
                engine.cancel()
                cloud_cancel_ev.set()
                approval_res["approved"] = False
                approval_ev.set()
                continue

            if action == "tool_approval":
                approval_res["approved"] = bool(data.get("approved", False))
                approval_ev.set()
                continue

            if action == "send":
                if worker_thread is not None and worker_thread.is_alive():
                    await ws.send_json({"type": "error", "message": "Agent đang xử lý lượt trước, hãy bấm Dừng hoặc chờ xong."})
                    continue

                conv_id = data.get("conv_id")
                project_id = data.get("project_id") or "default"
                user_text = (data.get("text") or "").strip()
                mode = data.get("mode", "agent")
                if mode not in MODE_CONFIGS:
                    mode = "agent"
                effort = data.get("effort", MODE_CONFIGS[mode]["default_effort"])
                provider = data.get("provider", "local")
                temp = float(data.get("temp", 0.2))
                max_new = int(data.get("max_new", 1024))
                auto_approve = bool(data.get("auto_approve", False))
                max_tool_steps = int(data.get("max_tool_steps", 8))

                if not user_text:
                    continue

                conv = db.get_conversation(conv_id) if conv_id else None
                if not conv:
                    title = user_text.replace("\n", " ")[:48]
                    conv = db.create_conversation(title=title, mode=mode, effort=effort, project_id=project_id)
                    conv_id = conv["id"]
                    await ws.send_json({"type": "conversation_created", "conversation": conv})
                else:
                    project_id = conv["project_id"]
                    existing_msgs = db.get_messages(conv_id)
                    if not existing_msgs and conv["title"] in ("New thread", "Cuộc trò chuyện mới"):
                        conv = db.update_conversation(conv_id, title=user_text.replace("\n", " ")[:48], mode=mode, effort=effort)
                        await ws.send_json({"type": "conversation_updated", "conversation": conv})
                    else:
                        db.update_conversation(conv_id, mode=mode, effort=effort)

                proj = db.get_project(project_id) or db.default_project
                proj_root = Path(proj["root_path"])
                user_msg = db.add_message(conv_id, role="user", content=user_text)
                await ws.send_json({"type": "user_saved", "message": user_msg})
                history_msgs = db.get_messages(conv_id)

                def _request_approval(tname: str, targs: Dict[str, Any], diff: str = "", warning: str = "") -> bool:
                    approval_ev.clear()
                    approval_res["approved"] = False
                    send_threadsafe({
                        "type": "tool_approval_req",
                        "name": tname,
                        "arguments": targs,
                        "diff": diff,
                        "warning": warning,
                    })
                    approval_ev.wait(timeout=300)
                    return approval_res["approved"]

                def _save_msg(**kwargs: Any) -> Dict[str, Any]:
                    return db.add_message(conv_id, **kwargs)

                def _worker() -> None:
                    try:
                        allow_mut = is_local or bool(cfg.get("allow_remote_tools", False))
                        if provider == "cloud":
                            cloud_cancel_ev.clear()
                            t_schema = tools.get_tools_for_mode(mode)
                            if not allow_mut:
                                t_schema = [t for t in t_schema if not tools.is_dangerous(t["function"]["name"])]
                            t0_cloud = time.perf_counter()
                            run_cloud_agent_turn(
                                base_url=str(cfg.get("cloud_base_url")),
                                api_key=str(cfg.get("cloud_api_key")),
                                model=str(cfg.get("cloud_model")),
                                system_prompt=MODE_CONFIGS[mode]["system"],
                                history_msgs=history_msgs,
                                tools_schema=t_schema,
                                temp=temp,
                                max_tokens=max_new,
                                max_tool_steps=max_tool_steps,
                                auto_approve=auto_approve,
                                allow_mutating_tools=allow_mut,
                                tool_registry=tools,
                                project_root=proj_root,
                                emit=send_threadsafe,
                                request_approval=_request_approval,
                                save_message=_save_msg,
                                cancel_ev=cloud_cancel_ev,
                            )
                            send_threadsafe({"type": "done", "elapsed_s": round(time.perf_counter() - t0_cloud, 2), "telemetry": engine.telemetry()})
                        else:
                            engine.run_agent_turn(
                                history_msgs=history_msgs,
                                mode=mode,
                                effort=effort,
                                temp=temp,
                                max_new=max_new,
                                max_tool_steps=max_tool_steps,
                                auto_approve=auto_approve,
                                emit=send_threadsafe,
                                request_approval=_request_approval,
                                save_message=_save_msg,
                                project_root=proj_root,
                                project_name=proj["name"],
                                allow_mutating_tools=allow_mut,
                            )
                    except Exception as e:
                        send_threadsafe({"type": "error", "message": f"Lỗi: {type(e).__name__}: {e}"})
                        send_threadsafe({"type": "done", "telemetry": engine.telemetry()})

                worker_thread = threading.Thread(target=_worker, daemon=True)
                worker_thread.start()

    except WebSocketDisconnect:
        engine.cancel()
        cloud_cancel_ev.set()
        approval_ev.set()
