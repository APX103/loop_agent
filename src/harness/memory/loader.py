"""Memory Loader — unified interface across all three memory layers."""

from __future__ import annotations

from typing import Any

from harness.memory.episodic_memory import EpisodicMemory
from harness.memory.prompt_memory import PromptMemory
from harness.memory.skill_memory import SkillMemory


class MemoryLoader:
    """Provides a single entry point to load and format content from all
    three memory layers (prompt, skill, episodic).
    """

    def __init__(
        self,
        memory_dir: str,
        skills_dir: str,
        episodic_db: str,
        user_model_dir: str = "",
    ) -> None:
        self._prompt_memory = PromptMemory(memory_dir)
        self._skill_memory = SkillMemory(skills_dir)
        self._episodic_memory = EpisodicMemory(episodic_db)
        self._user_model_dir = user_model_dir

    # ------------------------------------------------------------------
    # Layer 1 — Prompt Memory
    # ------------------------------------------------------------------

    async def load_prompt_content(self) -> str:
        """Load the full prompt memory content (Layer 1)."""
        return await self._prompt_memory.load_all()

    # ------------------------------------------------------------------
    # Layer 2 — Skill Memory
    # ------------------------------------------------------------------

    async def load_skill_index(self) -> dict[str, str]:
        """Load the progressive skill index (Layer 2).

        Returns ``{name: description}`` for all non-archived skills.
        """
        return await self._skill_memory.get_index()

    async def format_skill_index(self) -> str:
        """Format the skill index as a markdown bulleted list.

        Each line: ``- [name]: description``
        """
        index = await self.load_skill_index()
        if not index:
            return ""
        lines = [f"- [{name}]: {desc}" for name, desc in index.items()]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Layer 3 — Episodic Memory
    # ------------------------------------------------------------------

    async def load_episodic_context(self, query: str = "", limit: int = 3) -> str:
        """Load episodic context, optionally searching by *query*.

        Returns results formatted as markdown.  If *query* is empty, the most
        recent sessions are returned instead.
        """
        if query:
            sessions = await self._episodic_memory.search(query, limit=limit)
        else:
            sessions = await self._episodic_memory.get_recent(limit=limit)

        if not sessions:
            return ""

        lines: list[str] = []
        for s in sessions:
            lines.append(f"### Session {s['id']}: {s['task_description']}")
            if s.get("summary"):
                lines.append(f"- Summary: {s['summary']}")
            if s.get("outcome"):
                lines.append(f"- Outcome: {s['outcome']}")
            if s.get("errors"):
                for err in s["errors"]:
                    lines.append(f"- Error: {err}")
            lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the episodic database connection."""
        self._episodic_memory.close()
