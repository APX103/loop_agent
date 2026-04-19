"""Episodic Memory (Layer 3) — SQLite-backed session history with FTS5 search."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EpisodicMemory:
    """Stores agent sessions in SQLite with full-text search via FTS5."""

    def __init__(self, db_path: str) -> None:
        db_file = Path(db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_file))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_description TEXT NOT NULL,
                tool_calls TEXT NOT NULL DEFAULT '[]',
                outcome TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                errors TEXT NOT NULL DEFAULT '[]',
                corrections TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts
            USING fts5(
                task_description,
                summary,
                errors,
                content=sessions,
                content_rowid=id
            )
            """
        )
        # Triggers to keep FTS index in sync with the content table.
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS sessions_ai
            AFTER INSERT ON sessions BEGIN
                INSERT INTO sessions_fts(rowid, task_description, summary, errors)
                VALUES (new.id, new.task_description, new.summary, new.errors);
            END
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS sessions_ad
            AFTER DELETE ON sessions BEGIN
                INSERT INTO sessions_fts(sessions_fts, rowid, task_description, summary, errors)
                VALUES ('delete', old.id, old.task_description, old.summary, old.errors);
            END
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS sessions_au
            AFTER UPDATE ON sessions BEGIN
                INSERT INTO sessions_fts(sessions_fts, rowid, task_description, summary, errors)
                VALUES ('delete', old.id, old.task_description, old.summary, old.errors);
                INSERT INTO sessions_fts(rowid, task_description, summary, errors)
                VALUES (new.id, new.task_description, new.summary, new.errors);
            END
            """
        )
        self._conn.commit()

    def _create_core_tables(self) -> None:
        """Create tables for the layered memory system (core_blocks, facts, memory_meta)."""
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS core_blocks (
                block_name TEXT PRIMARY KEY,
                content TEXT NOT NULL DEFAULT '',
                max_tokens INTEGER NOT NULL DEFAULT 2000,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                importance INTEGER NOT NULL DEFAULT 3 CHECK(importance BETWEEN 1 AND 5),
                layer TEXT NOT NULL DEFAULT 'working',
                source_session_id INTEGER,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (source_session_id) REFERENCES sessions(id)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_importance ON facts(importance DESC)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_layer ON facts(layer)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_category ON facts(category)"
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts
            USING fts5(content, category, content=facts, content_rowid=id)
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS facts_ai
            AFTER INSERT ON facts BEGIN
                INSERT INTO facts_fts(rowid, content, category)
                VALUES (new.id, new.content, new.category);
            END
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS facts_ad
            AFTER DELETE ON facts BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, content, category)
                VALUES ('delete', old.id, old.content, old.category);
            END
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS facts_au
            AFTER UPDATE ON facts BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, content, category)
                VALUES ('delete', old.id, old.content, old.category);
                INSERT INTO facts_fts(rowid, content, category)
                VALUES (new.id, new.content, new.category);
            END
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def store_session(
        self,
        task_description: str,
        tool_calls: list[str] | None = None,
        outcome: str = "",
        summary: str = "",
        errors: list[str] | None = None,
        corrections: list[str] | None = None,
    ) -> int:
        """Insert a session record and return its ``id``."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO sessions
                (task_description, tool_calls, outcome, summary, errors, corrections, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_description,
                json.dumps(tool_calls or []),
                outcome,
                summary,
                json.dumps(errors or []),
                json.dumps(corrections or []),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    async def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """FTS5 full-text search across task_description, summary, and errors."""
        cur = self._conn.cursor()
        cur.execute(
            """
            SELECT s.id, s.task_description, s.tool_calls, s.outcome,
                   s.summary, s.errors, s.corrections, s.created_at
            FROM sessions AS s
            JOIN sessions_fts AS fts ON s.id = fts.rowid
            WHERE sessions_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, limit),
        )
        rows = cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def get_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent sessions, ordered by ``created_at`` descending."""
        cur = self._conn.cursor()
        cur.execute(
            """
            SELECT id, task_description, tool_calls, outcome,
                   summary, errors, corrections, created_at
            FROM sessions
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d: dict[str, Any] = dict(row)
        # Deserialise JSON fields.
        for field in ("tool_calls", "errors", "corrections"):
            if field in d and isinstance(d[field], str):
                d[field] = json.loads(d[field])
        return d

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
