"""Skill Creation Trigger — detects when a skill should be extracted."""

from __future__ import annotations


class SkillCreationTrigger:
    """Evaluates session signals to decide whether a skill should be created.

    Triggers:
      - ``complex_task``:  >= *min_tool_calls* tool calls in the session.
      - ``error_recovery``: the session involved at least one error recovery.
      - ``user_correction``: the user corrected the agent during the session.
    """

    def __init__(self, min_tool_calls: int = 5) -> None:
        self._min_tool_calls = min_tool_calls

    def evaluate(
        self,
        tool_call_count: int,
        had_error_recovery: bool,
        had_user_correction: bool,
    ) -> dict:
        """Return ``{"should_create": bool, "reasons": list[str]}``."""
        reasons: list[str] = []

        if tool_call_count >= self._min_tool_calls:
            reasons.append("complex_task")

        if had_error_recovery:
            reasons.append("error_recovery")

        if had_user_correction:
            reasons.append("user_correction")

        return {"should_create": len(reasons) > 0, "reasons": reasons}
