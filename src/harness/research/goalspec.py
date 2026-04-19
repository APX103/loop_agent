"""GoalSpec — structured goal representation with measurable success criteria."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GoalSpec(BaseModel):
    """Structured specification of a research goal.

    Attributes:
        objective: A concise description of what the agent should achieve.
        success_criteria: Ordered list of measurable conditions that define "done".
        verification_command: Shell command that exits 0 when the goal is met
            (e.g. "pytest tests/test_memory.py -q").
        max_iterations: Upper bound on research-implement-verify cycles.
    """

    objective: str
    success_criteria: list[str] = Field(default_factory=list)
    verification_command: str = ""
    max_iterations: int = 10

    def format_for_agent(self) -> str:
        """Render the GoalSpec into a markdown prompt section."""
        parts = [f"## Goal\n{self.objective}"]
        if self.success_criteria:
            criteria = "\n".join(f"  - {c}" for c in self.success_criteria)
            parts.append(f"## Success Criteria\n{criteria}")
        if self.verification_command:
            parts.append(
                f"## Verification\nRun `{self.verification_command}` to verify success."
            )
        parts.append(f"## Iteration Limit\nMax {self.max_iterations} iterations.")
        return "\n\n".join(parts)
