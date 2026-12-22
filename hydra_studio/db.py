from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DB_PATH, DEFAULT_WORKSPACE_DIR, migrate_legacy_db_if_needed


class HistoryDB:
    """Thread-safe SQLite store for Multi-Project Workspaces, Conversations, Messages, and Tool History."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        if db_path == DB_PATH:
            migrate_legacy_db_if_needed()
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.default_project = self._ensure_default_project()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    root_path TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL,
                    last_opened_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'agent',
                    effort TEXT NOT NULL DEFAULT 'low',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conv_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    thinking TEXT NOT NULL DEFAULT '',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    tool_name TEXT NOT NULL DEFAULT '',
                    screenshot_b64 TEXT NOT NULL DEFAULT '',
                    stats_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (conv_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conv_id, id);
                """
            )
            # Seamless schema migration for legacy DBs created before Multi-Project support
            cols = {r["name"] for r in cur.execute("PRAGMA table_info(conversations)").fetchall()}
            if "project_id" not in cols:
                cur.execute("ALTER TABLE conversations ADD COLUMN project_id TEXT NOT NULL DEFAULT 'default'")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_conv_project ON conversations(project_id, updated_at DESC)")
            self._conn.commit()

    def _ensure_default_project(self) -> Dict[str, Any]:
        DEFAULT_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        root_str = str(DEFAULT_WORKSPACE_DIR)
        now = time.time()
        with self._lock:
            row = self._conn.execute("SELECT * FROM projects WHERE id = 'default'").fetchone()
            if not row:
                row = self._conn.execute("SELECT * FROM projects WHERE root_path = ?", (root_str,)).fetchone()
            if not row:
                self._conn.execute(
                    "INSERT INTO projects (id, name, root_path, created_at, last_opened_at) VALUES ('default', ?, ?, ?, ?)",
                    ("HYDRA Workspace", root_str, now, now),
                )
                self._conn.commit()
                row = self._conn.execute("SELECT * FROM projects WHERE id = 'default'").fetchone()
        return dict(row)

    # ---------------- Projects CRUD ----------------
    def list_projects(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*, COUNT(c.id) AS thread_count
                FROM projects p
                LEFT JOIN conversations c ON c.project_id = p.id
                GROUP BY p.id
                ORDER BY (p.id = 'default') DESC, p.last_opened_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(r) if r else None

    def add_project(self, root_path: str, name: Optional[str] = None, create_if_missing: bool = True) -> Dict[str, Any]:
        p = Path(root_path.strip()).expanduser().resolve()
        if create_if_missing:
            p.mkdir(parents=True, exist_ok=True)
        if not p.exists() or not p.is_dir():
            raise ValueError(f"Thư mục không hợp lệ: {p}")
        proj_name = (name or "").strip() or p.name or str(p)
        now = time.time()
        with self._lock:
            existing = self._conn.execute("SELECT * FROM projects WHERE root_path = ?", (str(p),)).fetchone()
            if existing:
                self._conn.execute("UPDATE projects SET last_opened_at = ?, name = ? WHERE id = ?", (now, proj_name, existing["id"]))
                self._conn.commit()
                return dict(self._conn.execute("SELECT * FROM projects WHERE id = ?", (existing["id"],)).fetchone())
            pid = uuid.uuid4().hex[:10]
            self._conn.execute(
                "INSERT INTO projects (id, name, root_path, created_at, last_opened_at) VALUES (?, ?, ?, ?, ?)",
                (pid, proj_name[:80], str(p), now, now),
            )
            self._conn.commit()
        return {"id": pid, "name": proj_name[:80], "root_path": str(p), "created_at": now, "last_opened_at": now, "thread_count": 0}

    def delete_project(self, project_id: str) -> bool:
        if project_id == "default":
            return False
        with self._lock:
            # Reassign orphan conversations to default instead of destroying user chat history
            self._conn.execute("UPDATE conversations SET project_id = 'default' WHERE project_id = ?", (project_id,))
            cur = self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ---------------- Conversations CRUD ----------------
    def create_conversation(
        self,
        title: str = "New thread",
        mode: str = "agent",
        effort: str = "low",
        project_id: str = "default",
    ) -> Dict[str, Any]:
        if not self.get_project(project_id):
            project_id = "default"
        cid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversations (id, project_id, title, mode, effort, pinned, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
                (cid, project_id, title, mode, effort, now, now),
            )
            self._conn.execute("UPDATE projects SET last_opened_at = ? WHERE id = ?", (now, project_id))
            self._conn.commit()
        return {
            "id": cid,
            "project_id": project_id,
            "title": title,
            "mode": mode,
            "effort": effort,
            "pinned": False,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def list_conversations(self, query: str = "", project_id: str = "", limit: int = 120) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if project_id.strip():
            clauses.append("c.project_id = ?")
            params.append(project_id.strip())
        if query.strip():
            q = f"%{query.strip()}%"
            clauses.append("(c.title LIKE ? OR EXISTS (SELECT 1 FROM messages m2 WHERE m2.conv_id = c.id AND m2.content LIKE ?))")
            params.extend([q, q])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conv_id = c.id
                {where}
                GROUP BY c.id
                ORDER BY c.pinned DESC, c.updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "id": r["id"],
                "project_id": r["project_id"],
                "title": r["title"],
                "mode": r["mode"],
                "effort": r["effort"],
                "pinned": bool(r["pinned"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "message_count": r["message_count"],
            }
            for r in rows
        ]

    def get_conversation(self, conv_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if not r:
                return None
            return {
                "id": r["id"],
                "project_id": r["project_id"],
                "title": r["title"],
                "mode": r["mode"],
                "effort": r["effort"],
                "pinned": bool(r["pinned"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

    def update_conversation(
        self,
        conv_id: str,
        title: Optional[str] = None,
        mode: Optional[str] = None,
        effort: Optional[str] = None,
        pinned: Optional[bool] = None,
        project_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        fields, vals = [], []
        if title is not None:
            fields.append("title = ?")
            vals.append(title.strip()[:120] or "Thread")
        if mode is not None:
            fields.append("mode = ?")
            vals.append(mode)
        if effort is not None:
            fields.append("effort = ?")
            vals.append(effort)
        if pinned is not None:
            fields.append("pinned = ?")
            vals.append(1 if pinned else 0)
        if project_id is not None and self.get_project(project_id):
            fields.append("project_id = ?")
            vals.append(project_id)
        if not fields:
            return self.get_conversation(conv_id)
        fields.append("updated_at = ?")
        vals.append(time.time())
        vals.append(conv_id)
        with self._lock:
            self._conn.execute(f"UPDATE conversations SET {', '.join(fields)} WHERE id = ?", vals)
            self._conn.commit()
        return self.get_conversation(conv_id)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str = "",
        thinking: str = "",
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_name: str = "",
        screenshot_b64: str = "",
        stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        tc_json = json.dumps(tool_calls or [], ensure_ascii=False)
        st_json = json.dumps(stats or {}, ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (conv_id, role, content, thinking, tool_calls_json, tool_name, screenshot_b64, stats_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (conv_id, role, content, thinking, tc_json, tool_name, screenshot_b64, st_json, now),
            )
            self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
            self._conn.commit()
            mid = cur.lastrowid
        return {
            "id": mid,
            "conv_id": conv_id,
            "role": role,
            "content": content,
            "thinking": thinking,
            "tool_calls": tool_calls or [],
            "tool_name": tool_name,
            "screenshot_b64": screenshot_b64,
            "stats": stats or {},
            "created_at": now,
        }

    def get_messages(self, conv_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conv_id = ? ORDER BY id ASC", (conv_id,)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "conv_id": r["conv_id"],
                "role": r["role"],
                "content": r["content"],
                "thinking": r["thinking"],
                "tool_calls": json.loads(r["tool_calls_json"] or "[]"),
                "tool_name": r["tool_name"],
                "screenshot_b64": r["screenshot_b64"],
                "stats": json.loads(r["stats_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def export_markdown(self, conv_id: str) -> str:
        conv = self.get_conversation(conv_id)
        if not conv:
            return ""
        proj = self.get_project(conv["project_id"])
        msgs = self.get_messages(conv_id)
        lines = [
            f"# {conv['title']}\n",
            f"- Project: `{proj['name'] if proj else 'default'}` (`{proj['root_path'] if proj else ''}`)",
            f"- Mode: `{conv['mode']}` | Effort: `{conv['effort']}`\n",
        ]
        for m in msgs:
            role = m["role"].upper()
            lines.append(f"\n## {role}" + (f" (`{m['tool_name']}`)" if m["tool_name"] else ""))
            if m["thinking"]:
                lines.append(f"\n<details><summary>Thought</summary>\n\n{m['thinking']}\n</details>\n")
            if m["content"]:
                lines.append(f"\n{m['content']}\n")
            if m["tool_calls"]:
                for tc in m["tool_calls"]:
                    lines.append(f"\n```json\n{json.dumps(tc, ensure_ascii=False, indent=2)}\n```\n")
        return "\n".join(lines)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
