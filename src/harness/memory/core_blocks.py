"""Core Memory Blocks (Layer 0) — SQLite-backed, agent-self-editable memory blocks."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from harness.model.tokens import estimate_tokens

DEFAULT_BLOCKS: dict[str, int] = {
    "identity": 2000,
    "user_model": 2000,
    "soul": 1500,
    "scratchpad": 1000,
}

_VALID_BLOCKS = set(DEFAULT_BLOCKS.keys())


class CoreBlocks:
    """Manages agent-self-editable core memory blocks stored in SQLite."""

    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _create_tables(self) -> None:
        conn = self._get_conn()
        try:
            conn.execute(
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
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def get(self, block_name: str) -> str | None:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT content FROM core_blocks WHERE block_name = ?",
                (block_name,),
            ).fetchone()
            return row["content"] if row else None
        finally:
            conn.close()

    async def get_all(self) -> dict[str, str]:
        conn = self._get_conn()
        try:
            rows = conn.execute("SELECT block_name, content FROM core_blocks").fetchall()
            return {r["block_name"]: r["content"] for r in rows}
        finally:
            conn.close()

    async def set(self, block_name: str, content: str, max_tokens: int | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        budget = max_tokens if max_tokens is not None else DEFAULT_BLOCKS.get(block_name, 2000)
        conn = self._get_conn()
        try:
            conn.execute(
                """
                INSERT INTO core_blocks (block_name, content, max_tokens, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(block_name) DO UPDATE SET
                    content = excluded.content,
                    max_tokens = excluded.max_tokens,
                    updated_at = excluded.updated_at
                """,
                (block_name, content, budget, now, now),
            )
            conn.commit()
        finally:
            conn.close()

    async def append(self, block_name: str, content: str) -> None:
        existing = await self.get(block_name)
        if existing is None:
            await self.set(block_name, content)
        else:
            new_content = existing.rstrip() + "\n" + content if existing else content
            await self.set(block_name, new_content)

    async def replace_section(
        self, block_name: str, old_text: str, new_text: str
    ) -> bool:
        existing = await self.get(block_name)
        if existing is None or old_text not in existing:
            return False
        await self.set(block_name, existing.replace(old_text, new_text, 1))
        return True

    async def delete(self, block_name: str) -> bool:
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                "DELETE FROM core_blocks WHERE block_name = ?",
                (block_name,),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    async def get_token_budget(self, block_name: str) -> int:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT max_tokens FROM core_blocks WHERE block_name = ?",
                (block_name,),
            ).fetchone()
            return row["max_tokens"] if row else DEFAULT_BLOCKS.get(block_name, 2000)
        finally:
            conn.close()

    async def estimate_tokens(self, block_name: str) -> int:
        content = await self.get(block_name)
        return estimate_tokens(content) if content else 0

    # ------------------------------------------------------------------
    # Bulk
    # ------------------------------------------------------------------

    async def initialize_defaults(self) -> None:
        existing = await self.get_all()
        for name, budget in DEFAULT_BLOCKS.items():
            if name not in existing:
                await self.set(name, "", max_tokens=budget)

    async def format_for_prompt(self) -> str:
        blocks = await self.get_all()
        if not blocks:
            return ""
        lines = []
        for name in DEFAULT_BLOCKS:
            content = blocks.get(name, "").strip()
            if content:
                lines.append(f"### {name}")
                lines.append(content)
                lines.append("")
        return "\n".join(lines)

    async def clear_scratchpad(self) -> None:
        await self.set("scratchpad", "")
