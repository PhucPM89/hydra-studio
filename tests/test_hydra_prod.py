from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hydra_desktop import ensure_desktop_icon
from hydra_studio.chrome_controller import ChromeController
from hydra_studio.config import AppConfig
from hydra_studio.db import HistoryDB
from hydra_studio.engine import HydraAgentEngine, parse_tool_calls
from hydra_studio.tools import HydraToolRegistry


def test_db_multi_project_and_legacy_migration(tmp_path: Path):
    # 1) Create a legacy DB WITHOUT `projects` table or `project_id` column
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'agent',
            effort TEXT NOT NULL DEFAULT 'low', pinned INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        INSERT INTO conversations VALUES ('old1', 'Old Chat', 'agent', 'low', 0, 1.0, 1.0);
        """
    )
    conn.commit()
    conn.close()

    # 2) Open with production HistoryDB -> must auto-migrate seamlessly!
    db = HistoryDB(legacy_db)
    old = db.get_conversation("old1")
    assert old is not None and old["project_id"] == "default"

    # 3) Multi-Project CRUD + thread isolation + safe delete
    proj_a_dir = tmp_path / "ProjectA"
    proj_b_dir = tmp_path / "ProjectB"
    pa = db.add_project(str(proj_a_dir), name="App Alpha")
    pb = db.add_project(str(proj_b_dir), name="App Beta")
    assert proj_a_dir.exists() and proj_b_dir.exists()
    assert len(db.list_projects()) >= 3

    ca = db.create_conversation("Build API", "agent", "low", project_id=pa["id"])
    cb = db.create_conversation("Fix CSS", "agent", "off", project_id=pb["id"])
    db.add_message(ca["id"], "user", "Create endpoint")
    db.add_message(ca["id"], "assistant", "Done!", thinking="plan", stats={"tps": 16.2})

    assert [c["id"] for c in db.list_conversations(project_id=pa["id"])] == [ca["id"]]
    assert [c["id"] for c in db.list_conversations(project_id=pb["id"])] == [cb["id"]]
    assert "App Alpha" in db.export_markdown(ca["id"])

    # Deleting project reassigns threads to default instead of losing chat history
    assert db.delete_project(pa["id"]) is True
    assert db.get_conversation(ca["id"])["project_id"] == "default"
    assert db.delete_project("default") is False
    db.close()


def test_strict_project_sandbox_blocks_traversal(tmp_path: Path):
    proj_a = tmp_path / "ProjA"
    proj_b = tmp_path / "ProjB"
    proj_a.mkdir()
    proj_b.mkdir()
    (proj_b / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    reg = HydraToolRegistry(default_workdir=proj_a)

    # 1) Legitimate write/read/edit/python inside ProjA works
    w = reg.execute("write_file", {"path": "sub/hello.py", "content": "print('SAFE_OK')\n"}, project_root=proj_a)
    assert w.ok and (proj_a / "sub" / "hello.py").exists()
    r = reg.execute("read_file", {"path": "sub/hello.py"}, project_root=proj_a)
    assert r.ok and "SAFE_OK" in r.text
    e = reg.execute("edit_file", {"path": "sub/hello.py", "old_text": "SAFE_OK", "new_text": "EDITED_OK"}, project_root=proj_a)
    assert e.ok and "EDITED_OK" in (proj_a / "sub" / "hello.py").read_text(encoding="utf-8")
    py = reg.execute("run_python", {"code": "import os; print(os.getcwd())"}, project_root=proj_a)
    assert py.ok and str(proj_a.resolve()).lower() in py.text.lower()

    # 2) Path traversal to sibling ProjB, engine source d:\sram-plastic, and C:\Windows MUST BE BLOCKED!
    for bad_path in [
        "../ProjB/secret.txt",
        str(proj_b / "secret.txt"),
        r"d:\sram-plastic\run_agent.py",
        r"C:\Windows\System32\drivers\etc\hosts",
    ]:
        res_r = reg.execute("read_file", {"path": bad_path}, project_root=proj_a)
        assert not res_r.ok and "Sandbox" in res_r.text, f"Failed to block read {bad_path}: {res_r.text}"
        res_w = reg.execute("write_file", {"path": bad_path, "content": "PWNED"}, project_root=proj_a)
        assert not res_w.ok and "Sandbox" in res_w.text, f"Failed to block write {bad_path}: {res_w.text}"

    # Verify secret untouched
    assert (proj_b / "secret.txt").read_text(encoding="utf-8") == "TOP_SECRET"

    # 3) grep_search inside ProjA + diff preview + command risk detector
    gs = reg.execute("grep_search", {"query": "EDITED_OK"}, project_root=proj_a)
    assert gs.ok and "hello.py:1:" in gs.text
    diff = reg.compute_tool_diff("edit_file", {"path": "sub/hello.py", "old_text": "EDITED_OK", "new_text": "FINAL_OK"}, project_root=proj_a)
    assert "-print('EDITED_OK')" in diff and "+print('FINAL_OK')" in diff
    risk = reg.inspect_command_risk("run_powershell", {"command": "cat C:\\Users\\minhp\\.hydra_studio\\config.json"}, project_root=proj_a)
    assert "Cảnh báo bảo mật" in risk
    assert reg.inspect_command_risk("run_powershell", {"command": "Get-ChildItem"}, project_root=proj_a) == ""
    reg.close()


def test_tool_call_parser_edge_cases():
    # Multiline C# code inside XML-inline parameter (would break naive JSON!)
    raw = (
        '<tool_call>\n<function=write_file>\n'
        '<parameter=path>\nProgram.cs\n</parameter>\n'
        '<parameter=content>\nusing System;\nConsole.WriteLine("Hi \\"HYDRA\\"");\n</parameter>\n'
        '</function>\n</tool_call>'
    )
    clean, calls = parse_tool_calls(raw)
    assert clean == "" and len(calls) == 1
    assert calls[0]["name"] == "write_file"
    assert calls[0]["arguments"]["path"] == "Program.cs"
    assert 'Console.WriteLine' in calls[0]["arguments"]["content"]

    # Normal text without tool calls must preserve exact whitespace (for 100% KV prefix alignment!)
    plain = "\n\nĐây là câu trả lời bình thường."
    c2, tc2 = parse_tool_calls(plain)
    assert c2 == plain and tc2 == []

    # JSON fallback + type coercion
    jraw = '<tool_call>{"name":"chrome_action","arguments":{"action":"click","id":5}}</tool_call>'
    _, tc3 = parse_tool_calls(jraw)
    assert len(tc3) == 1 and tc3[0]["arguments"]["id"] == 5


def test_auth_remote_protection_and_rest_apis(tmp_path: Path):
    import hydra_studio.server as srv

    orig_bg = srv._bg_load_engine
    orig_cfg = srv.cfg
    orig_db = srv.db
    srv._bg_load_engine = lambda: None
    srv.cfg = AppConfig(tmp_path / "cfg.json")
    srv.db = HistoryDB(tmp_path / "srv.db")
    api_key = srv.cfg.get("api_key")

    try:
        with TestClient(srv.app) as client:
            # 1) Local Desktop call (no X-Forwarded-For) -> 200 OK
            assert client.get("/").status_code == 200
            assert client.get("/favicon.ico").status_code == 200
            assert client.get("/api/projects").status_code == 200
            assert client.get("/v1/models").status_code == 200

            # 2) Remote Cloud request (with X-Forwarded-For) WITHOUT token -> 401!
            rem_hdr = {"X-Forwarded-For": "203.0.113.42"}
            assert client.get("/api/status", headers=rem_hdr).status_code == 401
            assert client.get("/api/projects", headers=rem_hdr).status_code == 401
            assert client.get("/v1/models", headers=rem_hdr).status_code == 401

            # 3) Remote request WITH wrong token -> 401!
            assert client.get("/api/status", headers={**rem_hdr, "Authorization": "Bearer wrong"}).status_code == 401

            # 4) Remote request WITH valid Bearer token -> 200 OK!
            assert client.get("/api/status", headers={**rem_hdr, "Authorization": f"Bearer {api_key}"}).status_code == 200

            # 5) Remote login sets cookie -> subsequent remote request passes!
            lr = client.post("/api/auth/login", json={"token": api_key}, headers=rem_hdr)
            assert lr.status_code == 200
            assert client.get("/api/projects", headers=rem_hdr).status_code == 200

            # 6) Add Project + List Subfolders + Safe File Viewer API + DNS Rebinding / Evil Origin Block
            pdir = tmp_path / "MyNewApp"
            pr = client.post("/api/projects", json={"root_path": str(pdir), "name": "MyNewApp"})
            assert pr.status_code == 200
            pid = pr.json()["project"]["id"]
            (pdir / "src").mkdir()
            (pdir / "src" / "index.ts").write_text("export const x = 42;\n", encoding="utf-8")
            fr = client.get(f"/api/files?project_id={pid}&subpath=src")
            assert fr.status_code == 200 and any(x["name"] == "index.ts" for x in fr.json()["items"])
            fc = client.get(f"/api/file-content?project_id={pid}&path=src/index.ts")
            assert fc.status_code == 200 and "export const x = 42;" in fc.json()["content"] and fc.json()["lines"] == 2
            # Escape via /api/file-content MUST return 403!
            assert client.get(f"/api/file-content?project_id={pid}&path=../../Windows/win.ini").status_code == 403
            # DNS Rebinding / Cross-origin attack MUST return 403!
            assert client.get("/api/config", headers={"Host": "evil.attacker.com"}).status_code == 403
            assert client.get("/api/config", headers={"Origin": "https://evil.attacker.com"}).status_code == 403

            # 7) Rotate key invalidates old Bearer token!
            nk = client.post("/api/config/rotate-key").json()["api_key"]
            assert nk != api_key
            c2 = TestClient(srv.app)
            assert c2.get("/api/status", headers={**rem_hdr, "Authorization": f"Bearer {api_key}"}).status_code == 401
            assert c2.get("/api/status", headers={**rem_hdr, "Authorization": f"Bearer {nk}"}).status_code == 200
    finally:
        srv.db.close()
        srv._bg_load_engine = orig_bg
        srv.cfg = orig_cfg
        srv.db = orig_db


def test_desktop_icon_and_real_chrome_cdp():
    ico = ensure_desktop_icon()
    assert ico.exists() and ico.stat().st_size > 500

    chrome = ChromeController()
    st = chrome.status()
    # Non-destructive check: if real Chrome is open with DevToolsActivePort, verify it attaches cleanly
    if st.get("running"):
        assert all("127.0.0.1:8765" not in t.get("url", "") for t in st.get("tabs", []))
    chrome.close()


def test_hcart_container_and_api_safety(tmp_path: Path):
    from hydra_studio.cartridge import (
        collect_project_files,
        ensure_cached_snap_slice,
        list_cartridges,
        read_hcart_header,
        write_hcart_file,
    )

    # 1) Smart source collector skips .git/node_modules/__pycache__ and keeps real code
    proj = tmp_path / "SampleRepo"
    (proj / ".git").mkdir(parents=True)
    (proj / ".git" / "config.py").write_text("SECRET = 1\n", encoding="utf-8")
    (proj / "node_modules").mkdir()
    (proj / "node_modules" / "dep.js").write_text("x=1\n", encoding="utf-8")
    (proj / "src").mkdir()
    old_f = proj / "src" / "z_stable.py"
    old_f.write_text("def stable(): return 'COLD'\n", encoding="utf-8")
    os.utime(old_f, (1700000000, 1700000000))
    hot_f = proj / "src" / "app.py"
    hot_f.write_text("def hello(): return 'HYDRA'\n", encoding="utf-8")
    found = collect_project_files(proj)
    assert sorted(p.name for p in found) == ["app.py", "z_stable.py"]

    # 1b) Churn/mtime sort puts older cold files BEFORE freshly edited hot files (even when reverse-alphabetical!)
    from types import SimpleNamespace
    from hydra_studio.cartridge import build_cartridge_prefix
    dummy_tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: SimpleNamespace(ids=list(range(max(1, len(s) // 4)))))
    _, _, manifest = build_cartridge_prefix(proj, dummy_tok, max_tokens=4096)
    assert [m["path"] for m in manifest] == ["src/z_stable.py", "src/app.py"]

    # 2) Portable HCART001 container roundtrip + cached HYDSNAP3 slice
    fake_snap = b"HYDSNAP3" + b"\x01\x02\x03\x04" * 256
    hcart_file = tmp_path / "sample.hcart"
    meta_in = {
        "version": 1,
        "name": "SampleRepo",
        "source_root": str(proj),
        "n_tokens": 128,
        "files": [{"path": "src/app.py", "bytes": 28, "tokens": 12}],
        "corpus_sha256": "abc123",
        "system_prefix": "<|im_start|>system\nhi<|im_end|>\n",
        "token_ids": [1, 2, 3],
    }
    sz = write_hcart_file(hcart_file, meta_in, fake_snap)
    assert sz > len(fake_snap) + 12
    meta_out, off = read_hcart_header(hcart_file)
    assert meta_out["name"] == "SampleRepo" and meta_out["n_tokens"] == 128
    sliced = ensure_cached_snap_slice(hcart_file, meta_out, off)
    assert sliced.read_bytes() == fake_snap
    sliced.unlink(missing_ok=True)
    listed = list_cartridges(tmp_path)
    assert len(listed) == 1 and listed[0]["name"] == "SampleRepo"

    # 3) REST API safety: /api/cartridges lists cleanly & rejects non-.hcart paths
    import hydra_studio.server as srv
    orig_bg = srv._bg_load_engine
    srv._bg_load_engine = lambda: None
    try:
        with TestClient(srv.app) as client:
            r = client.get("/api/cartridges")
            assert r.status_code == 200 and "cartridges" in r.json()
            bad = client.post("/api/cartridges/mount", json={"path": r"C:\Windows\win.ini"})
            assert bad.status_code == 400
    finally:
        srv._bg_load_engine = orig_bg


@pytest.mark.skipif(os.environ.get("HYDRA_E2E") != "1", reason="Set HYDRA_E2E=1 for live 35B GPU regression test")
def test_live_35b_multi_project_e2e(tmp_path: Path):
    proj_a = tmp_path / "ClientAlpha"
    proj_a.mkdir()
    reg = HydraToolRegistry(default_workdir=proj_a)
    eng = HydraAgentEngine(tools=reg, max_ctx=8192, threads=8)
    eng.load()
    try:
        tel = eng.telemetry()
        assert tel["max_ctx"] == 8192 and tel["vram_gb"] <= 3.15, f"Bad 8K VRAM: {tel}"

        # 1) Code-only request -> MUST NOT call write_file, emits task elapsed_s, and TTFT < 1.5s!
        tcs_1 = []
        ttft_1 = []
        done_elapsed = []
        eng.run_agent_turn(
            [{"role": "user", "content": "Viết hàm Bubble Sort ngắn gọn bằng C#."}],
            "agent", "off", 0.0, 140, 3, True,
            lambda ev: (
                ttft_1.append(ev["ttft_s"]) if ev.get("type") == "prefill_done" else
                tcs_1.append(ev["name"]) if ev.get("type") == "tool_start" else
                done_elapsed.append(ev.get("elapsed_s")) if ev.get("type") == "done" else None
            ),
            lambda n, a, *_: True,
            lambda **kw: kw,
            project_root=proj_a,
        )
        assert len(tcs_1) == 0, f"Should not write file on chat code question, got {tcs_1}"
        assert ttft_1 and ttft_1[0] < 1.5, f"TTFT too slow: {ttft_1}"
        assert done_elapsed and done_elapsed[0] > 0.0

        # 2) Explicit file-create request -> MUST write strictly inside proj_a (NOT d:\sram-plastic!)
        tcs_2 = []
        ttft_2 = []
        eng.run_agent_turn(
            [{"role": "user", "content": "Hãy dùng công cụ write_file tạo file hello_prod.py với nội dung print('HYDRA_PROD_OK') trong thư mục dự án hiện tại."}],
            "agent", "off", 0.0, 160, 3, True,
            lambda ev: (
                ttft_2.append(ev["ttft_s"]) if ev.get("type") == "prefill_done" else
                tcs_2.append(ev["name"]) if ev.get("type") == "tool_start" else None
            ),
            lambda n, a, *_: True,
            lambda **kw: kw,
            project_root=proj_a,
        )
        assert "write_file" in tcs_2, f"Expected write_file tool call, got {tcs_2}"
        assert (proj_a / "hello_prod.py").exists(), "File was not written inside active project!"
        assert not Path(r"d:\sram-plastic\hello_prod.py").exists(), "Polluted engine source dir!"
        assert ttft_2 and ttft_2[0] < 2.0, f"New thread TTFT too slow: {ttft_2}"
    finally:
        reg.close()
        eng.close()

    # 3) Verify SSD Prefix Snapshot cuts cold boot dramatically (< 25s vs old 45s!)
    reg2 = HydraToolRegistry(default_workdir=proj_a)
    eng2 = HydraAgentEngine(tools=reg2, max_ctx=8192, threads=8)
    eng2.load()
    print(f"[SSD SNAPSHOT COLD BOOT] load_s = {eng2.load_s:.2f}s (was 45.7s!) | VRAM = {eng2.telemetry()['vram_gb']}G | max_ctx = 8192", flush=True)
    assert eng2.load_s < 28.0, f"SSD snapshot did not speed up boot: {eng2.load_s:.2f}s"
    reg2.close()
    eng2.close()
