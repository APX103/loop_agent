"""Memory Consolidator — periodic background agent that organizes memory."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from harness.memory.fact_store import FactStore

logger = logging.getLogger(__name__)


@dataclass
class ConsolidationReport:
    facts_merged: int
    facts_demoted: int
    facts_promoted: int
    facts_deleted: int
    scratchpad_cleared: bool
    timestamp: str


class MemoryConsolidator:
    """Periodically consolidates, deduplicates, and reorganizes facts."""

    def __init__(self, fact_store: FactStore, caller=None) -> None:
        self._fact_store = fact_store
        self._caller = caller

    async def consolidate(self) -> ConsolidationReport:
        merged = 0
        demoted = 0
        promoted = 0
        deleted = 0
        scratchpad_cleared = False

        # 1. Demote low-importance, stale facts
        demoted = await self._fact_store.demote_to_archival(importance_threshold=2)

        # 2. Simple duplicate detection (exact content match)
        deleted = await self._deduplicate_exact()

        # 3. LLM-assisted consolidation if caller available
        if self._caller:
            llm_merged, llm_deleted = await self._llm_consolidation()
            merged += llm_merged
            deleted += llm_deleted

        # 4. Clear scratchpad
        from harness.memory.core_blocks import CoreBlocks
        blocks = CoreBlocks(self._fact_store._db_path)
        blocks._create_tables()
        scratchpad = await blocks.get("scratchpad")
        if scratchpad:
            await blocks.clear_scratchpad()
            scratchpad_cleared = True

        # 5. Record consolidation time
        await self._fact_store.set_meta(
            "last_consolidation",
            datetime.now(timezone.utc).isoformat(),
        )

        return ConsolidationReport(
            facts_merged=merged,
            facts_demoted=demoted,
            facts_promoted=promoted,
            facts_deleted=deleted,
            scratchpad_cleared=scratchpad_cleared,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    async def _deduplicate_exact(self) -> int:
        all_facts = await self._fact_store.get_all_working()
        seen: set[str] = set()
        to_delete = []
        for f in all_facts:
            if f.content in seen:
                to_delete.append(f.id)
            else:
                seen.add(f.content)
        count = 0
        for fid in to_delete:
            if await self._fact_store.delete(fid):
                count += 1
        return count

    async def _llm_consolidation(self) -> tuple[int, int]:
        if self._caller is None:
            return 0, 0
        merged = 0
        deleted = 0
        try:
            stale = await self._fact_store.get_stale_facts(days_unused=14)
            if len(stale) < 3:
                return 0, 0

            candidates_text = "\n".join(
                f"#{f.id} [{f.importance}] ({f.category}) {f.content}" for f in stale[:20]
            )
            from harness.memory.extractor import FactExtractor
            from harness.model.schemas import Message, Role

            response = await self._caller.call(
                messages=[Message(
                    role=Role.USER,
                    content=(
                        "Review these stored facts. For each, decide:\n"
                        "- 'keep': still relevant\n"
                        "- 'delete': no longer useful or too minor\n\n"
                        f"{candidates_text}\n\n"
                        "Respond with a JSON object: {\"delete\": [id1, id2, ...]}"
                    ),
                )],
                system="You are a memory consolidation assistant. Be conservative — only delete truly irrelevant facts.",
            )

            import json
            text = response.text.strip()
            json_start = text.find("{")
            json_end = text.rfind("}")
            if json_start != -1 and json_end != -1:
                data = json.loads(text[json_start:json_end + 1])
                for fid in data.get("delete", []):
                    if await self._fact_store.delete(int(fid)):
                        deleted += 1
        except Exception:
            logger.warning("LLM consolidation failed", exc_info=True)
        return merged, deleted

    async def should_consolidate(self) -> bool:
        last = await self._fact_store.get_meta("last_consolidation")
        if not last:
            return True
        try:
            last_dt = datetime.fromisoformat(last)
            hours_since = (datetime.now(timezone.utc) - last_dt).total_seconds() / 3600
            return hours_since >= 24
        except (ValueError, TypeError):
            return True
