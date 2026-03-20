"""
SQLite database for session and conversation history management.
"""

import sqlite3
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id   TEXT PRIMARY KEY,
            created_at   TEXT NOT NULL,
            updated_at   TEXT NOT NULL,
            metadata     TEXT DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS messages (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id   TEXT NOT NULL REFERENCES sessions(session_id),
            role         TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
            content      TEXT NOT NULL,
            mode         TEXT DEFAULT 'rag',
            sources      TEXT DEFAULT '[]',
            created_at   TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS query_cache (
            query_hash   TEXT PRIMARY KEY,
            query_text   TEXT NOT NULL,
            result       TEXT NOT NULL,
            created_at   TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
    """)
    conn.commit()
    conn.close()


class SessionManager:
    def __init__(self, db_path: str):
        self.db_path = db_path
        init_db(db_path)

    def _conn(self) -> sqlite3.Connection:
        return get_connection(self.db_path)

    def create_session(self, metadata: dict = None) -> str:
        session_id = str(uuid.uuid4())[:8]
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()
        conn.execute(
            "INSERT INTO sessions VALUES (?,?,?,?)",
            (session_id, now, now, json.dumps(metadata or {}))
        )
        conn.commit()
        conn.close()
        return session_id

    def session_exists(self, session_id: str) -> bool:
        conn = self._conn()
        row = conn.execute(
            "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        conn.close()
        return row is not None

    def list_sessions(self) -> list[dict]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT session_id, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 20"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        mode: str = "rag",
        sources: list = None,
    ) -> None:
        if not self.session_exists(session_id):
            self.create_session_with_id(session_id)
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()
        conn.execute(
            "INSERT INTO messages (session_id,role,content,mode,sources,created_at) VALUES (?,?,?,?,?,?)",
            (session_id, role, content, mode, json.dumps(sources or []), now)
        )
        conn.execute(
            "UPDATE sessions SET updated_at=? WHERE session_id=?",
            (now, session_id)
        )
        conn.commit()
        conn.close()

    def create_session_with_id(self, session_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()
        conn.execute(
            "INSERT OR IGNORE INTO sessions VALUES (?,?,?,?)",
            (session_id, now, now, "{}")
        )
        conn.commit()
        conn.close()

    def get_history(self, session_id: str, last_n: int = 6) -> list[dict]:
        """Return last N messages for multi-turn context."""
        conn = self._conn()
        rows = conn.execute(
            """SELECT role, content, mode, sources, created_at
               FROM messages
               WHERE session_id=?
               ORDER BY id DESC LIMIT ?""",
            (session_id, last_n)
        ).fetchall()
        conn.close()
        return [dict(r) for r in reversed(rows)]

    def get_llm_history(self, session_id: str, last_n: int = 6) -> list[dict]:
        """Return history formatted for LLM multi-turn (role/content pairs only)."""
        history = self.get_history(session_id, last_n)
        return [{"role": h["role"], "content": h["content"]} for h in history]

    # ── Query cache ──────────────────────────────────────────────────────────
    def cache_get(self, query_hash: str) -> Optional[str]:
        conn = self._conn()
        row = conn.execute(
            "SELECT result FROM query_cache WHERE query_hash=?", (query_hash,)
        ).fetchone()
        conn.close()
        return row["result"] if row else None

    def cache_set(self, query_hash: str, query_text: str, result: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()
        conn.execute(
            "INSERT OR REPLACE INTO query_cache VALUES (?,?,?,?)",
            (query_hash, query_text, result, now)
        )
        conn.commit()
        conn.close()
