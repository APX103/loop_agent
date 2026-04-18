"""Memory Auditor — lifecycle management for skills in SkillMemory."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from harness.memory.skill_memory import SkillMemory, SkillStatus

if TYPE_CHECKING:
    pass


class MemoryAuditor:
    """Audit skills in a SkillMemory store and enforce lifecycle rules.

    Rules applied on each audit:
      - **Archive** skills that have been unused for more than
        *archive_unused_days* days.
      - **Degrade** skills with <50% success rate after 3 or more uses.
    """

    def __init__(
        self,
        skill_memory: SkillMemory,
        archive_unused_days: int = 30,
    ) -> None:
        self._memory = skill_memory
        self._archive_unused_days = archive_unused_days

    async def audit(self) -> dict:
        """Iterate all skills and apply lifecycle rules.

        Returns a report dict with keys:
          ``archived``, ``degraded``, ``flagged_stale``, ``total_skills``.
        """
        archived: list[str] = []
        degraded: list[str] = []
        flagged_stale: list[str] = []

        skill_names = await self._memory.list_skills()
        total_skills = len(skill_names)

        cutoff = datetime.now(timezone.utc) - timedelta(days=self._archive_unused_days)

        for name in skill_names:
            skill = await self._memory.load(name)
            if skill is None:
                continue

            meta_status = skill.get("status")
            use_count = skill.get("use_count", 0)
            success_count = skill.get("success_count", 0)
            failure_count = skill.get("failure_count", 0)
            last_used_at = skill.get("last_used_at")

            # Skip already-archived skills.
            if meta_status == SkillStatus.ARCHIVED:
                continue

            # --- Archive check ------------------------------------------------
            if last_used_at is not None:
                last_used_dt = datetime.fromisoformat(last_used_at)
                if last_used_dt < cutoff:
                    await self._memory.set_status(name, SkillStatus.ARCHIVED)
                    archived.append(name)
                    continue  # no further action once archived

            # If never used at all, flag as stale but do not archive
            # (they may be newly created).
            if use_count == 0 and last_used_at is None:
                flagged_stale.append(name)
                continue

            # --- Degrade check ------------------------------------------------
            if use_count >= 3:
                total_outcomes = success_count + failure_count
                if total_outcomes > 0 and (success_count / total_outcomes) < 0.5:
                    await self._memory.set_status(name, SkillStatus.DEGRADED)
                    degraded.append(name)
                    continue

        return {
            "archived": archived,
            "degraded": degraded,
            "flagged_stale": flagged_stale,
            "total_skills": total_skills,
        }
