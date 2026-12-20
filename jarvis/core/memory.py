"""SQLite persistent conversation history, long-term user memory, and action audit log."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil


def _derive_session_title(raw_text: str, max_len: int = 56) -> str:
    """Turn a user's first prompt into a crisp, readable chat session title."""
    txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    # Strip lightweight spoken prefixes like "hey jarvis", "ok", "okay", "please"
    txt = re.sub(
        r"^(?:(?:hey|hi|hello|yo)\s+jarvis[,!\s]*|(?:ok|okay|alright|so|well|please)\s+)+",
        "",
        txt,
        flags=re.I,
    ).strip()
    if not txt:
        txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not txt:
        return "New Session"
    txt = txt[0].upper() + txt[1:]
    if len(txt) <= max_len:
        return txt
    cut = txt[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or txt[: max_len - 1]) + "…"


class MemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_used TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    output_preview TEXT NOT NULL,
                    model_used TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New Session',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated ON chat_sessions(updated_at DESC);

                CREATE TABLE IF NOT EXISTS visited_sites (
                    url TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    title TEXT DEFAULT '',
                    visit_count INTEGER NOT NULL DEFAULT 1,
                    last_visited REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_visited_sites_recent ON visited_sites(last_visited DESC);
                """
            )
        self._backfill_visited_sites()
        self._backfill_chat_sessions()

    def _backfill_chat_sessions(self) -> None:
        """Ensure every existing message session has a chat_sessions metadata row with a clean title."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.session_id,
                       MIN(m.created_at) AS first_ts,
                       MAX(m.created_at) AS last_ts,
                       (
                           SELECT content FROM messages m2
                           WHERE m2.session_id = m.session_id AND m2.role = 'user'
                           ORDER BY m2.id ASC LIMIT 1
                       ) AS first_user_msg
                FROM messages m
                LEFT JOIN chat_sessions s ON s.session_id = m.session_id
                WHERE s.session_id IS NULL
                GROUP BY m.session_id
                """
            ).fetchall()
            for r in rows:
                sid = str(r["session_id"])
                title = _derive_session_title(str(r["first_user_msg"] or "")) if r["first_user_msg"] else "Saved Session"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO chat_sessions (session_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sid, title, float(r["first_ts"] or time.time()), float(r["last_ts"] or time.time())),
                )

    def _backfill_visited_sites(self) -> None:
        """One-time backfill of previously opened browser sites from audit_log."""
        with self._connect() as conn:
            existing = conn.execute("SELECT COUNT(*) AS c FROM visited_sites").fetchone()["c"]
            if existing > 0:
                return
            rows = conn.execute(
                """
                SELECT output_preview, created_at FROM audit_log
                WHERE ok = 1 AND tool_name IN ('browser_open', 'browser_interact')
                ORDER BY id ASC
                """
            ).fetchall()
        for r in rows:
            preview = str(r["output_preview"] or "")
            url_m = re.search(r"^URL:\s*(https?://\S+)", preview, re.MULTILINE)
            title_m = re.search(r"^Title:\s*(.+)$", preview, re.MULTILINE)
            if url_m:
                self.record_site(
                    url=url_m.group(1).strip(),
                    title=(title_m.group(1).strip() if title_m else ""),
                    visited_at=float(r["created_at"]),
                )

    def record_site(self, url: str, title: str = "", visited_at: float | None = None) -> None:
        clean_url = (url or "").strip()
        if not clean_url.startswith(("http://", "https://")):
            return
        domain = (urlparse(clean_url).netloc or "").lower()
        if not domain:
            return
        ts = visited_at if visited_at is not None else time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO visited_sites (url, domain, title, visit_count, last_visited)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(url) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE visited_sites.title END,
                    visit_count = visited_sites.visit_count + 1,
                    last_visited = MAX(visited_sites.last_visited, excluded.last_visited)
                """,
                (clean_url, domain, (title or "")[:160], ts),
            )

    def recent_sites(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return most recently visited sites (deduplicated to latest URL per domain)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT url, domain, title, visit_count, last_visited
                FROM visited_sites
                ORDER BY last_visited DESC
                LIMIT 60
                """
            ).fetchall()
        seen_domains: set[str] = set()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = r["domain"]
            if d in seen_domains:
                continue
            seen_domains.add(d)
            out.append(dict(r))
            if len(out) >= limit:
                break
        return out

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        model_used: str = "",
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, model_used, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, model_used, now),
            )
            row = conn.execute(
                "SELECT title FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                title = _derive_session_title(content) if role == "user" else "New Session"
                conn.execute(
                    "INSERT INTO chat_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, title, now, now),
                )
            else:
                cur_title = str(row["title"] or "").strip()
                if role == "user" and cur_title in ("", "New Session", "Untitled Session"):
                    new_title = _derive_session_title(content)
                    conn.execute(
                        "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                        (new_title, now, session_id),
                    )
                else:
                    conn.execute(
                        "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                        (now, session_id),
                    )

    def create_session(self, session_id: str | None = None, title: str = "New Session") -> dict[str, Any]:
        sid = (session_id or f"chat-{uuid.uuid4().hex[:10]}").strip()
        clean_title = (title or "New Session").strip()[:80] or "New Session"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (sid, clean_title, now, now),
            )
        return {
            "session_id": sid,
            "title": clean_title,
            "message_count": 0,
            "created_at": now,
            "last_active": now,
            "preview": "",
            "last_model": "",
        }

    def rename_session(self, session_id: str, title: str) -> bool:
        clean_title = (title or "").strip()[:80]
        if not clean_title:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (clean_title, time.time(), session_id),
            )
            return cur.rowcount > 0

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.session_id, s.title, s.created_at, s.updated_at AS last_active,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS message_count,
                       (SELECT content FROM messages m WHERE m.session_id = s.session_id ORDER BY m.id DESC LIMIT 1) AS preview,
                       (SELECT model_used FROM messages m WHERE m.session_id = s.session_id AND m.role = 'assistant' ORDER BY m.id DESC LIMIT 1) AS last_model
                FROM chat_sessions s
                WHERE s.session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["preview"] = re.sub(r"\s+", " ", str(d.get("preview") or "")).strip()[:120]
        d["last_model"] = str(d.get("last_model") or "")
        return d

    def get_session_messages(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Return full chronological message history for a saved session (across reboots)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, model_used, created_at FROM (
                    SELECT id, role, content, model_used, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def prune_dangling_user_messages(self, session_id: str) -> int:
        """Remove trailing unanswered 'user' messages (from a crash, cancel, or OS reboot) so they NEVER replay."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 8",
                (session_id,),
            ).fetchall()
            to_delete: list[int] = []
            for r in rows:
                if r["role"] == "user":
                    to_delete.append(int(r["id"]))
                else:
                    break
            if to_delete:
                placeholders = ",".join("?" for _ in to_delete)
                conn.execute(f"DELETE FROM messages WHERE id IN ({placeholders})", to_delete)
            return len(to_delete)

    def get_recent_messages(
        self,
        session_id: str,
        limit: int = 24,
        current_boot_only: bool = True,
    ) -> list[dict[str, str]]:
        boot_ts = float(psutil.boot_time()) if current_boot_only else 0.0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content FROM messages
                    WHERE session_id = ? AND created_at >= ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, boot_ts, limit),
            ).fetchall()
        # Defensive guard: never feed two consecutive historical 'user' messages from a prior failed turn
        cleaned: list[dict[str, str]] = []
        for r in rows:
            item = {"role": r["role"], "content": r["content"]}
            if cleaned and cleaned[-1]["role"] == "user" and item["role"] == "user":
                cleaned[-1] = item
            else:
                cleaned.append(item)
        return cleaned

    def list_sessions(self, limit: int = 40, include_internal: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id,
                       s.title,
                       s.created_at,
                       MAX(COALESCE(m.created_at, s.updated_at)) AS last_active,
                       COUNT(m.id) AS message_count,
                       (
                           SELECT content FROM messages m2
                           WHERE m2.session_id = s.session_id
                           ORDER BY m2.id DESC LIMIT 1
                       ) AS preview,
                       (
                           SELECT model_used FROM messages m3
                           WHERE m3.session_id = s.session_id AND m3.role = 'assistant'
                           ORDER BY m3.id DESC LIMIT 1
                       ) AS last_model
                FROM chat_sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY last_active DESC
                LIMIT ?
                """,
                (limit * 2 if not include_internal else limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            sid = str(r["session_id"])
            if not include_internal and (sid.startswith("subagent-") or sid.startswith("schedule:")):
                continue
            d = dict(r)
            d["preview"] = re.sub(r"\s+", " ", str(d.get("preview") or "")).strip()[:120]
            d["last_model"] = str(d.get("last_model") or "")
            out.append(d)
            if len(out) >= limit:
                break
        return out

    def clear_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))

    def remember(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key.strip(), value.strip(), time.time()),
            )

    def forget(self, key: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE key = ?", (key.strip(),))
            return cur.rowcount > 0

    def all_memories(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM memories ORDER BY key ASC").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def log_audit(
        self,
        session_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        ok: bool,
        output: str,
        model_used: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_log
                (session_id, tool_name, arguments_json, ok, output_preview, model_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    tool_name,
                    json.dumps(arguments, default=str)[:2000],
                    1 if ok else 0,
                    output[:1000],
                    model_used,
                    time.time(),
                ),
            )

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
