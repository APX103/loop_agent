"""Skill mutation — proposes improvements based on failure analysis."""

from __future__ import annotations


class SkillMutator:
    """Proposes improvements to a skill based on trajectory failure analysis.

    In production, ``propose`` would call an LLM to generate a refined
    skill.  The current implementation is a placeholder that appends
    structured improvement notes.
    """

    def propose(
        self,
        skill_name: str,
        current_content: str,
        failure_analysis: str,
    ) -> str | None:
        """Return a mutated version of *current_content*, or ``None``.

        Returns ``None`` when *failure_analysis* is empty or indicates no
        failures.
        """
        if not failure_analysis or "No failures" in failure_analysis:
            return None

        improvement_notes = (
            f"\n\n--- Improvement Notes (auto-generated) ---\n"
            f"Based on failure analysis:\n{failure_analysis}\n"
            f"--- End Improvement Notes ---\n"
        )
        return current_content + improvement_notes
