"""Tests for the research loop: GoalSpec, verifier, clarification, and ResearchLoop."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from harness.research.goalspec import GoalSpec
from harness.research.verifier import VerifyResult, run_verification, _extract_test_summary
from harness.research.clarify import clarify_goal, _try_parse_goalspec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _mock_stream_simple(response):
    yield response


# ---------------------------------------------------------------------------
# GoalSpec
# ---------------------------------------------------------------------------


class TestGoalSpec:
    def test_creation(self):
        gs = GoalSpec(
            objective="Fix memory leak",
            success_criteria=["No memory leak in tests"],
            verification_command="pytest tests/test_memory.py",
            max_iterations=5,
        )
        assert gs.objective == "Fix memory leak"
        assert len(gs.success_criteria) == 1
        assert gs.verification_command == "pytest tests/test_memory.py"
        assert gs.max_iterations == 5

    def test_defaults(self):
        gs = GoalSpec(objective="Do something")
        assert gs.success_criteria == []
        assert gs.verification_command == ""
        assert gs.max_iterations == 10

    def test_format_for_agent(self):
        gs = GoalSpec(
            objective="Add tests",
            success_criteria=["All pass"],
            verification_command="pytest",
            max_iterations=3,
        )
        text = gs.format_for_agent()
        assert "Add tests" in text
        assert "All pass" in text
        assert "pytest" in text
        assert "3" in text

    def test_format_for_agent_empty(self):
        gs = GoalSpec(objective="Research topic")
        text = gs.format_for_agent()
        assert "Research topic" in text


# ---------------------------------------------------------------------------
# VerifyResult
# ---------------------------------------------------------------------------


class TestVerifyResult:
    def test_passed(self):
        vr = VerifyResult(passed=True, exit_code=0, stdout="all passed")
        assert vr.passed is True
        assert "PASSED" in vr.format_for_agent()

    def test_failed(self):
        vr = VerifyResult(
            passed=False, exit_code=1, stdout="1 failed",
            summary_lines=["1 failed, 2 passed"],
        )
        assert vr.passed is False
        text = vr.format_for_agent()
        assert "FAILED" in text
        assert "1 failed" in text

    def test_format_truncates_long_output(self):
        lines = [f"line {i}" for i in range(100)]
        vr = VerifyResult(passed=False, exit_code=1, stdout="\n".join(lines))
        assert "Last 50 lines" in vr.format_for_agent()


# ---------------------------------------------------------------------------
# _extract_test_summary
# ---------------------------------------------------------------------------


class TestExtractTestSummary:
    def test_pytest_passed(self):
        summaries = _extract_test_summary("2 passed, 1 skipped in 0.5s")
        assert any("2 passed" in s for s in summaries)

    def test_pytest_failed(self):
        summaries = _extract_test_summary("1 failed, 2 passed\nFAILED (failures=1)")
        assert any("FAILED" in s for s in summaries)

    def test_no_match(self):
        assert _extract_test_summary("random text") == []


# ---------------------------------------------------------------------------
# run_verification
# ---------------------------------------------------------------------------


class TestRunVerification:
    @pytest.mark.asyncio
    async def test_successful_command(self, tmp_path: Path):
        script = tmp_path / "ok.sh"
        script.write_text("#!/bin/bash\nexit 0\n")
        script.chmod(0o755)

        result = await run_verification(
            command=f"bash {script}", working_dir=str(tmp_path), timeout=10,
        )
        assert result.passed is True
        assert result.exit_code == 0

    @pytest.mark.asyncio
    async def test_failing_command(self, tmp_path: Path):
        script = tmp_path / "fail.sh"
        script.write_text("#!/bin/bash\necho 'error!' >&2\nexit 1\n")
        script.chmod(0o755)

        result = await run_verification(
            command=f"bash {script}", working_dir=str(tmp_path), timeout=10,
        )
        assert result.passed is False
        assert result.exit_code == 1

    @pytest.mark.asyncio
    async def test_timeout(self, tmp_path: Path):
        result = await run_verification(
            command="sleep 60", working_dir=str(tmp_path), timeout=1,
        )
        assert result.passed is False
        assert "timed out" in result.stderr.lower()

    @pytest.mark.asyncio
    async def test_captures_output(self, tmp_path: Path):
        script = tmp_path / "both.sh"
        script.write_text("#!/bin/bash\necho out\necho err >&2\nexit 0\n")
        script.chmod(0o755)

        result = await run_verification(
            command=f"bash {script}", working_dir=str(tmp_path), timeout=10,
        )
        assert "out" in result.stdout
        assert "err" in result.stderr


# ---------------------------------------------------------------------------
# _try_parse_goalspec
# ---------------------------------------------------------------------------


class TestTryParseGoalspec:
    def test_valid_json(self):
        data = json.dumps({
            "objective": "Fix tests",
            "success_criteria": ["pass"],
            "verification_command": "pytest",
            "max_iterations": 5,
        })
        gs = _try_parse_goalspec(data)
        assert gs is not None
        assert gs.objective == "Fix tests"

    def test_json_in_text(self):
        text = 'Here is the GoalSpec:\n```json\n{"objective": "X", "success_criteria": [], "verification_command": "pytest", "max_iterations": 10}\n```'
        gs = _try_parse_goalspec(text)
        assert gs is not None
        assert gs.objective == "X"

    def test_no_json(self):
        assert _try_parse_goalspec("I need more information.") is None

    def test_invalid_json(self):
        assert _try_parse_goalspec("{not valid}") is None


# ---------------------------------------------------------------------------
# ResearchConfig
# ---------------------------------------------------------------------------


class TestResearchConfig:
    def test_settings_has_research(self):
        from harness.config.settings import Settings, ResearchConfig
        s = Settings()
        assert hasattr(s, "research")
        assert isinstance(s.research, ResearchConfig)

    def test_defaults(self):
        from harness.config.settings import Settings
        s = Settings()
        assert s.research.max_iterations == 10
        assert s.research.verify_timeout == 120

    def test_load_from_toml(self, tmp_path: Path):
        from harness.config.settings import load_settings
        config_file = tmp_path / "config.toml"
        config_file.write_text("[research]\nmax_iterations = 20\nverify_timeout = 60\n")
        s = load_settings(config_file)
        assert s.research.max_iterations == 20
        assert s.research.verify_timeout == 60


# ---------------------------------------------------------------------------
# /research slash command
# ---------------------------------------------------------------------------


class TestResearchCommand:
    def test_with_goal(self):
        from harness.cli.commands import handle_slash_command
        result = handle_slash_command("/research fix memory leak")
        assert result.is_command is True
        assert result.research_goal == "fix memory leak"

    def test_without_goal(self):
        from harness.cli.commands import handle_slash_command
        result = handle_slash_command("/research")
        assert result.is_command is True
        assert "Usage" in result.output


# ---------------------------------------------------------------------------
# ResearchLoop
# ---------------------------------------------------------------------------


class TestResearchLoop:
    @pytest.mark.asyncio
    async def test_single_iteration_success(self):
        """Loop succeeds on first iteration when verification passes."""
        from harness.research.loop import ResearchLoop
        from harness.config.settings import Settings
        from harness.model.schemas import AssistantResponse, TextBlock, TokenUsage
        from harness.tools.registry import ToolRegistry

        settings = Settings()
        caller = MagicMock()
        caller.stream = MagicMock(return_value=_mock_stream_simple(
            AssistantResponse(content=[TextBlock(text="Strategy: do X")], usage=TokenUsage())
        ))
        registry = ToolRegistry()

        gs = GoalSpec(
            objective="Fix bug",
            verification_command="exit 0",
            max_iterations=3,
        )

        loop = ResearchLoop(
            goalspec=gs, settings=settings, caller=caller,
            registry=registry, working_dir="/tmp",
        )

        events = []
        async for event in loop.run():
            events.append(event)

        done_events = [e for e in events if isinstance(e, tuple) and e[0] == "done"]
        assert len(done_events) == 1
        assert "success" in done_events[0][1].lower() or "met" in done_events[0][1].lower()

    @pytest.mark.asyncio
    async def test_max_iterations_exceeded(self):
        """Loop stops after max iterations when tests keep failing."""
        from harness.research.loop import ResearchLoop
        from harness.config.settings import Settings
        from harness.model.schemas import AssistantResponse, TextBlock, TokenUsage
        from harness.tools.registry import ToolRegistry

        settings = Settings()
        caller = MagicMock()
        caller.stream = MagicMock(return_value=_mock_stream_simple(
            AssistantResponse(content=[TextBlock(text="...")], usage=TokenUsage())
        ))
        registry = ToolRegistry()

        gs = GoalSpec(
            objective="Impossible goal",
            verification_command="exit 1",
            max_iterations=2,
        )

        loop = ResearchLoop(
            goalspec=gs, settings=settings, caller=caller,
            registry=registry, working_dir="/tmp",
        )

        events = []
        async for event in loop.run():
            events.append(event)

        done_events = [e for e in events if isinstance(e, tuple) and e[0] == "done"]
        assert len(done_events) == 1
        assert "max" in done_events[0][1].lower() or "reached" in done_events[0][1].lower()

    @pytest.mark.asyncio
    async def test_trajectory_records_iterations(self):
        """Each iteration should add implement + verify trajectory points."""
        from harness.research.loop import ResearchLoop
        from harness.config.settings import Settings
        from harness.model.schemas import AssistantResponse, TextBlock, TokenUsage
        from harness.tools.registry import ToolRegistry

        settings = Settings()
        caller = MagicMock()
        caller.stream = MagicMock(return_value=_mock_stream_simple(
            AssistantResponse(content=[TextBlock(text="...")], usage=TokenUsage())
        ))
        registry = ToolRegistry()

        gs = GoalSpec(
            objective="X", verification_command="exit 1", max_iterations=1,
        )

        loop = ResearchLoop(
            goalspec=gs, settings=settings, caller=caller,
            registry=registry, working_dir="/tmp",
        )

        async for _ in loop.run():
            pass

        actions = [p.action for p in loop.trajectory.points]
        assert "implement" in actions
        assert "verify" in actions
