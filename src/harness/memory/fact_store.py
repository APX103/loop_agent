"""Fact Store — fragmented memories with importance scoring and FTS5 search."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_FACT_CATEGORIES = ("user", "project", "feedback", "reference", "general")
_FACT_LAYERS = ("working", "archival")


@dataclass(frozen=True)
class Fact:
    id: int
    content: str
    category: str
    importance: int
    layer: str
    source_session_id: int | None
    access_count: int
    last_accessed_at: str | None
    created_at: str
    updated_at: str


def _row_to_fact(row: sqlite3.Row) -> Fact:
    return Fact(**{k: row[k] for k in Fact.__dataclass_fields__})


class FactStore:
    """Stores and retrieves fragmented facts with importance scoring."""

    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn

    def _create_tables(self) -> None:
        cur = self.conn.cursor()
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
        self.conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def add(
        self,
        content: str,
        category: str = "general",
        importance: int = 3,
        layer: str = "working",
        source_session_id: int | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO facts (content, category, importance, layer,
                               source_session_id, access_count, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (content, category, importance, layer, source_session_id, now, now),
        )
        self.conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    async def update(
        self,
        fact_id: int,
        content: str | None = None,
        importance: int | None = None,
        layer: str | None = None,
    ) -> bool:
        sets: list[str] = []
        params: list[Any] = []
        if content is not None:
            sets.append("content = ?")
            params.append(content)
        if importance is not None:
            sets.append("importance = ?")
            params.append(importance)
        if layer is not None:
            sets.append("layer = ?")
            params.append(layer)
        if not sets:
            return False
        sets.append("updated_at = ?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(fact_id)
        cur = self.conn.cursor()
        cur.execute(
            f"UPDATE facts SET {', '.join(sets)} WHERE id = ?",
            params,
        )
        self.conn.commit()
        return cur.rowcount > 0

    async def delete(self, fact_id: int) -> bool:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self.conn.commit()
        return cur.rowcount > 0

    async def merge(self, fact_id: int, into_fact_id: int) -> bool:
        src = await self.get(fact_id)
        dst = await self.get(into_fact_id)
        if src is None or dst is None:
            return False
        merged_content = dst.content + "\n" + src.content if dst.content else src.content
        new_importance = max(dst.importance, src.importance)
        await self.update(into_fact_id, content=merged_content, importance=new_importance)
        await self.delete(fact_id)
        return True

    async def get(self, fact_id: int) -> Fact | None:
        row = self.conn.execute(
            "SELECT * FROM facts WHERE id = ?", (fact_id,)
        ).fetchone()
        return _row_to_fact(row) if row else None

    async def get_by_content(self, content: str) -> Fact | None:
        row = self.conn.execute(
            "SELECT * FROM facts WHERE content = ? LIMIT 1", (content,)
        ).fetchone()
        return _row_to_fact(row) if row else None

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    async def search(self, query: str, limit: int = 10, layer: str | None = None) -> list[Fact]:
        if layer:
            rows = self.conn.execute(
                """
                SELECT f.* FROM facts AS f
                JOIN facts_fts AS fts ON f.id = fts.rowid
                WHERE facts_fts MATCH ? AND f.layer = ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, layer, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT f.* FROM facts AS f
                JOIN facts_fts AS fts ON f.id = fts.rowid
                WHERE facts_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
        return [_row_to_fact(r) for r in rows]

    async def get_top_facts(self, limit: int = 30, category: str | None = None) -> list[Fact]:
        if category:
            rows = self.conn.execute(
                """
                SELECT * FROM facts
                WHERE layer = 'working' AND category = ?
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
                """,
                (category, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM facts
                WHERE layer = 'working'
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        await self.record_access([r["id"] for r in rows])
        return [_row_to_fact(r) for r in rows]

    async def get_all_working(self) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE layer = 'working' ORDER BY importance DESC"
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    async def get_all_archival(self, limit: int = 100) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE layer = 'archival' ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    async def count_working(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM facts WHERE layer = 'working'"
        ).fetchone()
        return row["cnt"]

    # ------------------------------------------------------------------
    # Access tracking
    # ------------------------------------------------------------------

    async def record_access(self, fact_ids: list[int]) -> None:
        if not fact_ids:
            return
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            f"""
            UPDATE facts SET access_count = access_count + 1,
                              last_accessed_at = ?
            WHERE id IN ({', '.join('?' * len(fact_ids))})
            """,
            [now, *fact_ids],
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def demote_to_archival(self, importance_threshold: int = 2) -> int:
        cur = self.conn.cursor()
        cur.execute(
            """
            UPDATE facts SET layer = 'archival', updated_at = ?
            WHERE layer = 'working' AND importance <= ?
            """,
            (datetime.now(timezone.utc).isoformat(), importance_threshold),
        )
        self.conn.commit()
        return cur.rowcount

    async def promote_to_working(self, fact_ids: list[int]) -> int:
        if not fact_ids:
            return 0
        cur = self.conn.cursor()
        cur.execute(
            f"""
            UPDATE facts SET layer = 'working', updated_at = ?
            WHERE id IN ({', '.join('?' * len(fact_ids))})
            """,
            [datetime.now(timezone.utc).isoformat(), *fact_ids],
        )
        self.conn.commit()
        return cur.rowcount

    async def get_stale_facts(self, days_unused: int = 30) -> list[Fact]:
        rows = self.conn.execute(
            """
            SELECT * FROM facts
            WHERE layer = 'working'
              AND (last_accessed_at IS NULL OR last_accessed_at < datetime('now', ?))
            ORDER BY importance ASC
            LIMIT 50
            """,
            (f"-{days_unused} days",),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    async def get_meta(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM memory_meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None

    async def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            """
            INSERT INTO memory_meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        self.conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
