"""Tests for periodic nudge and skill creation triggers."""

from harness.evolution.nudge import build_nudge_prompt, should_nudge
from harness.evolution.skill_creator import SkillCreationTrigger


# -- should_nudge -----------------------------------------------------------

def test_should_nudge_at_interval() -> None:
    assert should_nudge(10, 10) is True
    assert should_nudge(20, 10) is True
    assert should_nudge(1, 1) is True


def test_should_nudge_off_interval() -> None:
    assert should_nudge(5, 10) is False
    assert should_nudge(7, 10) is False
    assert should_nudge(0, 10) is False
    assert should_nudge(-1, 10) is False


# -- build_nudge_prompt -----------------------------------------------------

def test_build_nudge_prompt() -> None:
    prompt = build_nudge_prompt()
    assert isinstance(prompt, str)
    assert len(prompt) > 0


# -- SkillCreationTrigger ---------------------------------------------------

def test_trigger_many_tool_calls() -> None:
    trigger = SkillCreationTrigger(min_tool_calls=5)
    result = trigger.evaluate(tool_call_count=6, had_error_recovery=False, had_user_correction=False)
    assert result["should_create"] is True
    assert "complex_task" in result["reasons"]


def test_trigger_error_recovery() -> None:
    trigger = SkillCreationTrigger(min_tool_calls=5)
    result = trigger.evaluate(tool_call_count=0, had_error_recovery=True, had_user_correction=False)
    assert result["should_create"] is True
    assert "error_recovery" in result["reasons"]


def test_no_trigger() -> None:
    trigger = SkillCreationTrigger(min_tool_calls=5)
    result = trigger.evaluate(tool_call_count=2, had_error_recovery=False, had_user_correction=False)
    assert result["should_create"] is False
    assert result["reasons"] == []
