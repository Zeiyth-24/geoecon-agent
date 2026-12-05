from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import AppSettings, get_settings

DEFAULT_CORE_MEMORY: dict[str, str] = {
    "focus_country": "Indonesia",
    "partner_country": "European Union",
    "analysis_language": "Indonesian",
    "preferred_depth": "Executive Policy Brief",
}


class AgentMemoryStore:
    """SQLite-backed Core Memory (user preferences) and Archival Memory (past briefs)."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self._settings = settings or get_settings()
        self._db_path: Path = self._settings.memory_db_path
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS core_memory (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS archival_briefs (
                    brief_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    focus_country TEXT NOT NULL,
                    partner_country TEXT,
                    policy_category TEXT,
                    executive_summary TEXT NOT NULL,
                    full_markdown TEXT NOT NULL,
                    faithfulness_score REAL
                )
                """
            )
            for key, default_value in DEFAULT_CORE_MEMORY.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO core_memory (key, value, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (key, default_value, now),
                )
            conn.commit()

    def get_core_memory(self) -> dict[str, str]:
        """Return all Core Memory key-value preferences."""
        with self._lock, sqlite3.connect(self._db_path) as conn:
            rows = conn.execute("SELECT key, value FROM core_memory ORDER BY key").fetchall()
        return {str(k): str(v) for k, v in rows}

    def set_core_memory(self, key: str, value: str) -> None:
        """Upsert a Core Memory preference entry."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO core_memory (key, value, updated_at)
                VALUES (?, ?, ?)
                """,
                (key.strip(), value.strip(), now),
            )
            conn.commit()

    def save_brief(
        self,
        query: str,
        focus_country: str,
        partner_country: str | None,
        policy_category: str | None,
        executive_summary: str,
        full_markdown: str,
        faithfulness_score: float | None,
    ) -> str:
        """Persist a completed Policy Brief into Archival Memory."""
        brief_id = str(uuid.uuid4())[:12]
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO archival_briefs (
                    brief_id, created_at, query, focus_country, partner_country,
                    policy_category, executive_summary, full_markdown, faithfulness_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    brief_id,
                    now,
                    query,
                    focus_country,
                    partner_country,
                    policy_category,
                    executive_summary,
                    full_markdown,
                    faithfulness_score,
                ),
            )
            conn.commit()
        return brief_id

    def list_recent_briefs(self, limit: int = 10) -> list[dict[str, Any]]:
        """List recent Policy Briefs stored in Archival Memory."""
        with self._lock, sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT brief_id, created_at, query, focus_country, partner_country,
                       policy_category, executive_summary, faithfulness_score
                FROM archival_briefs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "brief_id": row[0],
                "created_at": row[1],
                "query": row[2],
                "focus_country": row[3],
                "partner_country": row[4],
                "policy_category": row[5],
                "executive_summary": row[6],
                "faithfulness_score": row[7],
            }
            for row in rows
        ]

    def search_archival_briefs(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Find relevant prior Policy Briefs matching query keywords or countries."""
        tokens = [tok.strip().lower() for tok in query.split() if len(tok.strip()) >= 4][:6]
        with self._lock, sqlite3.connect(self._db_path) as conn:
            if not tokens:
                rows = conn.execute(
                    """
                    SELECT brief_id, created_at, query, focus_country, partner_country,
                           policy_category, executive_summary, faithfulness_score
                    FROM archival_briefs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                conditions = " OR ".join(
                    "(LOWER(query) LIKE ? OR LOWER(focus_country) LIKE ? OR LOWER(COALESCE(partner_country, '')) LIKE ?)"
                    for _ in tokens
                )
                params: list[Any] = []
                for tok in tokens:
                    like_tok = f"%{tok}%"
                    params.extend([like_tok, like_tok, like_tok])
                rows = conn.execute(
                    f"""
                    SELECT brief_id, created_at, query, focus_country, partner_country,
                           policy_category, executive_summary, faithfulness_score
                    FROM archival_briefs
                    WHERE {conditions}
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    [*params, limit],
                ).fetchall()

        return [
            {
                "brief_id": row[0],
                "created_at": row[1],
                "query": row[2],
                "focus_country": row[3],
                "partner_country": row[4],
                "policy_category": row[5],
                "executive_summary": row[6],
                "faithfulness_score": row[7],
            }
            for row in rows
        ]
