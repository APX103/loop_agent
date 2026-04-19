"""Migration — migrate existing flat-file memory to the new layered system."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from harness.memory.fact_store import FactStore
from harness.memory.core_blocks import CoreBlocks

logger = logging.getLogger(__name__)

_CATEGORY_MAP = {
    "USER": "user",
    "FEEDBACK": "feedback",
    "PROJECT": "project",
    "REFERENCE": "reference",
}


async def migrate_memory(
    memory_dir: str,
    db_path: str,
    force: bool = False,
) -> dict[str, int]:
    store = FactStore(db_path)
    store._create_tables()
    blocks = CoreBlocks(db_path)
    blocks._create_tables()

    if not force and await store.get_meta("migration_done") == "v1":
        store.close()
        return {"skipped": 1}

    stats: dict[str, int] = {}
    base = Path(memory_dir).expanduser()

    # 1. SOUL.md -> core_blocks 'soul'
    soul_path = base / "SOUL.md"
    if soul_path.exists():
        content = soul_path.read_text(encoding="utf-8").strip()
        if content:
            await blocks.set("soul", content)
            stats["soul"] = 1

    # 2. IDENTITY.md -> core_blocks 'identity'
    identity_path = base / "IDENTITY.md"
    if identity_path.exists():
        content = identity_path.read_text(encoding="utf-8").strip()
        if content:
            await blocks.set("identity", content)
            stats["identity"] = 1

    # 3. USER.md -> core_blocks 'user_model'
    user_path = base / "USER.md"
    if user_path.exists():
        content = user_path.read_text(encoding="utf-8").strip()
        if content:
            await blocks.set("user_model", content)
            stats["user_model"] = 1

    # 4. MEMORY.md -> facts
    memory_path = base / "MEMORY.md"
    if memory_path.exists():
        memory_content = memory_path.read_text(encoding="utf-8").strip()
        facts = _parse_memory_md_lines(memory_content)
        for fact in facts:
            await store.add(
                content=fact["content"],
                category=fact["category"],
                importance=fact["importance"],
            )
        stats["facts_migrated"] = len(facts)

    await store.set_meta("migration_done", "v1")
    store.close()
    return stats


def _parse_memory_md_lines(content: str) -> list[dict[str, str | int]]:
    pattern = re.compile(r"^- \[(\w+)\][ \t]*(.+)$", re.MULTILINE)
    facts = []
    for match in pattern.finditer(content):
        raw_category = match.group(1).upper()
        content_text = match.group(2).strip()
        if not content_text:
            continue
        category = _CATEGORY_MAP.get(raw_category, "general")
        importance = _infer_importance(category, content_text)
        facts.append({
            "content": content_text,
            "category": category,
            "importance": importance,
        })
    return facts


def _infer_importance(category: str, content: str) -> int:
    if category == "user":
        if any(kw in content.lower() for kw in ("name", "role", "expertise")):
            return 5
        return 4
    if category == "feedback":
        if any(kw in content.lower() for kw in ("never", "always", "must", "don't")):
            return 4
        return 3
    if category == "project":
        if any(kw in content.lower() for kw in ("deadline", "constraint", "must", "critical")):
            return 5
        return 3
    return 2


async def needs_migration(db_path: str) -> bool:
    store = FactStore(db_path)
    store._create_tables()
    done = await store.get_meta("migration_done")
    store.close()
    return done != "v1"
