"""Agent turn tracker and query state for the Harness Agent."""

from __future__ import annotations

from dataclasses import dataclass, field

from harness.config.settings import Settings
from harness.model.schemas import Message, TokenUsage


@dataclass
class TurnTracker:
    """Tracks turn-level metrics across a query loop."""

    turn_count: int = 0
    total_tool_calls: int = 0
    errors_recovered: int = 0
    user_corrections: int = 0
    turns_since_memory: int = 0
    iters_since_skill: int = 0
    turns_since_extraction: int = 0

    def increment(self) -> None:
        """Advance the turn counter by one."""
        self.turn_count += 1
        self.turns_since_memory += 1
        self.iters_since_skill += 1
        self.turns_since_extraction += 1

    def add_tool_calls(self, n: int) -> None:
        """Record *n* tool invocations made in this turn."""
        self.total_tool_calls += n

    def reset_memory_counter(self) -> None:
        """Reset the memory nudge counter (called after agent uses save_memory)."""
        self.turns_since_memory = 0

    def reset_skill_counter(self) -> None:
        """Reset the skill nudge counter (called after agent uses skill_manage)."""
        self.iters_since_skill = 0

    def reset_extraction_counter(self) -> None:
        """Reset the extraction counter (called after fact extraction)."""
        self.turns_since_extraction = 0

    def record_error_recovery(self) -> None:
        """Note that an error was recovered during execution."""
        self.errors_recovered += 1

    def record_user_correction(self) -> None:
        """Note that a user correction was applied."""
        self.user_corrections += 1


@dataclass
class QueryState:
    """Mutable state carried through a single query execution."""

    settings: Settings
    messages: list[Message] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    tracker: TurnTracker = field(default_factory=TurnTracker)
    autocompact_failures: int = 0
    is_compacted: bool = False
