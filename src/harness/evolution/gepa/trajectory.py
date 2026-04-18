"""Trajectory tracking for GEPA evolution — records turn-level outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrajectoryPoint:
    """A single turn in a task execution trajectory."""

    turn: int
    action: str
    input_summary: str
    output_summary: str
    success: bool
    error: str | None = None


@dataclass
class Trajectory:
    """Full execution trajectory for a single task."""

    task_description: str
    outcome: str
    points: list[TrajectoryPoint] = field(default_factory=list)

    def find_failure_points(self) -> list[TrajectoryPoint]:
        """Return all points where ``success`` is ``False``."""
        return [p for p in self.points if not p.success]

    def failure_analysis(self) -> str:
        """Return a human-readable analysis of failure points.

        If there are no failures, returns a message saying so.
        """
        failures = self.find_failure_points()
        if not failures:
            return "No failures detected in trajectory."

        parts: list[str] = []
        for fp in failures:
            detail = f"Turn {fp.turn}: action='{fp.action}'"
            if fp.error:
                detail += f", error='{fp.error}'"
            detail += f", input='{fp.input_summary}', output='{fp.output_summary}'"
            parts.append(detail)

        return "Failures detected:\n" + "\n".join(parts)
