"""Tests for the nudge system in QueryLoop."""

from unittest.mock import AsyncMock

import pytest

from harness.agent.loop import QueryLoop
from harness.agent.state import TurnTracker
from harness.config.settings import Settings
from harness.model.schemas import TextBlock, TokenUsage, AssistantResponse


def _make_loop(tmp_path, settings=None):
    """Create a QueryLoop with mock caller."""
    settings = settings or Settings()
    loop = QueryLoop(
        settings=settings,
        caller=AsyncMock(),
        registry=AsyncMock(),
        working_dir=str(tmp_path),
        memory_dir=str(tmp_path / "memory"),
        episodic_db=str(tmp_path / "episodic.db"),
        skills_dir=str(tmp_path / "skills"),
    )
    return loop


class TestNudgeTriggers:
    def test_should_nudge_memory(self, tmp_path):
        loop = _make_loop(tmp_path)
        tracker = TurnTracker()
        # Default nudge_interval is 5
        tracker.turns_since_memory = 4
        assert loop._should_nudge_memory(tracker) is False
        tracker.turns_since_memory = 5
        assert loop._should_nudge_memory(tracker) is True

    def test_should_nudge_skill(self, tmp_path):
        loop = _make_loop(tmp_path)
        tracker = TurnTracker()
        # Skill nudge interval is nudge_interval * 3 = 15
        tracker.iters_since_skill = 14
        assert loop._should_nudge_skill(tracker) is False
        tracker.iters_since_skill = 15
        assert loop._should_nudge_skill(tracker) is True

    def test_should_nudge_memory_resets(self, tmp_path):
        loop = _make_loop(tmp_path)
        tracker = TurnTracker()
        tracker.turns_since_memory = 5
        assert loop._should_nudge_memory(tracker) is True
        tracker.reset_memory_counter()
        assert loop._should_nudge_memory(tracker) is False

    def test_should_nudge_skill_resets(self, tmp_path):
        loop = _make_loop(tmp_path)
        tracker = TurnTracker()
        tracker.iters_since_skill = 15
        assert loop._should_nudge_skill(tracker) is True
        tracker.reset_skill_counter()
        assert loop._should_nudge_skill(tracker) is False

    def test_nudge_not_on_zero(self, tmp_path):
        loop = _make_loop(tmp_path)
        tracker = TurnTracker()
        # Should not nudge on turn 0
        assert loop._should_nudge_memory(tracker) is False
        assert loop._should_nudge_skill(tracker) is False

    def test_emergency_flush_on_compacted(self, tmp_path):
        loop = _make_loop(tmp_path)
        from harness.agent.state import QueryState
        state = QueryState(settings=Settings())
        assert loop._should_emergency_flush(state) is False
        state.is_compacted = True
        assert loop._should_emergency_flush(state) is True


class TestTurnTrackerCounters:
    def test_increment_advances_both_counters(self):
        tracker = TurnTracker()
        tracker.increment()
        assert tracker.turns_since_memory == 1
        assert tracker.iters_since_skill == 1
        tracker.increment()
        assert tracker.turns_since_memory == 2
        assert tracker.iters_since_skill == 2

    def test_counters_independent_reset(self):
        tracker = TurnTracker()
        tracker.increment()
        tracker.increment()
        tracker.reset_memory_counter()
        assert tracker.turns_since_memory == 0
        assert tracker.iters_since_skill == 2
        tracker.reset_skill_counter()
        assert tracker.turns_since_memory == 0
        assert tracker.iters_since_skill == 0
