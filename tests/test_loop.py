"""Tests for the agent state, context builder, and query loop."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from harness.agent.context import build_system_prompt
from harness.agent.loop import QueryLoop
from harness.agent.state import QueryState, TurnTracker
from harness.config.settings import Settings
from harness.model.schemas import (
    AssistantResponse,
    Message,
    Role,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)
from harness.tools.base import ToolContext, ToolResult
from harness.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# TurnTracker
# ---------------------------------------------------------------------------


class TestTurnTracker:
    def test_increment(self) -> None:
        tracker = TurnTracker()
        assert tracker.turn_count == 0
        tracker.increment()
        assert tracker.turn_count == 1
        tracker.increment()
        assert tracker.turn_count == 2

    def test_add_tool_calls(self) -> None:
        tracker = TurnTracker()
        tracker.add_tool_calls(3)
        assert tracker.total_tool_calls == 3
        tracker.add_tool_calls(2)
        assert tracker.total_tool_calls == 5

    def test_record_error_recovery(self) -> None:
        tracker = TurnTracker()
        tracker.record_error_recovery()
        assert tracker.errors_recovered == 1

    def test_record_user_correction(self) -> None:
        tracker = TurnTracker()
        tracker.record_user_correction()
        assert tracker.user_corrections == 1


# ---------------------------------------------------------------------------
# QueryState
# ---------------------------------------------------------------------------


class TestQueryState:
    def test_query_state_initial(self) -> None:
        settings = Settings()
        state = QueryState(settings=settings)
        assert state.messages == []
        assert state.total_usage.input_tokens == 0
        assert state.total_usage.output_tokens == 0
        assert state.total_usage.total == 0
        assert state.tracker.turn_count == 0
        assert state.autocompact_failures == 0
        assert state.is_compacted is False


# ---------------------------------------------------------------------------
# build_system_prompt
# ---------------------------------------------------------------------------


class TestBuildSystemPrompt:
    def test_basic_prompt(self) -> None:
        prompt = build_system_prompt("/tmp", "", "", "")
        assert "Harness Agent" in prompt
        assert "Working directory: /tmp" in prompt

    def test_prompt_with_sections(self) -> None:
        prompt = build_system_prompt(
            working_dir="/home/user",
            memory_content="User likes Python",
            skill_index="review, deploy",
            tool_prompts="- **bash**: run commands",
        )
        assert "User likes Python" in prompt
        assert "review, deploy" in prompt
        assert "bash" in prompt
        assert "/home/user" in prompt


# ---------------------------------------------------------------------------
# QueryLoop — single turn
# ---------------------------------------------------------------------------


class TestQueryLoopSingleTurn:
    @pytest.mark.asyncio
    async def test_query_loop_single_turn(self) -> None:
        """Model returns text only; loop should complete in 1 call."""
        settings = Settings()
        caller = MagicMock(spec=AsyncMock)  # type: ignore[arg-type]
        response = AssistantResponse(
            content=[TextBlock(text="Hello!")],
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )
        caller.call = AsyncMock(return_value=response)
        registry = ToolRegistry()

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        results = [r async for r in loop.run("hi")]
        assert len(results) == 1
        assert results[0].text == "Hello!"
        assert caller.call.call_count == 1


# ---------------------------------------------------------------------------
# QueryLoop — tool call
# ---------------------------------------------------------------------------


class TestQueryLoopToolCall:
    @pytest.mark.asyncio
    async def test_query_loop_tool_call(self) -> None:
        """Model requests a tool, then responds with text."""
        settings = Settings()
        caller = MagicMock(spec=AsyncMock)  # type: ignore[arg-type]
        registry = ToolRegistry()

        # Register a mock tool
        mock_tool = MagicMock()
        mock_tool.name = "echo"
        mock_tool.description = "echo tool"
        mock_tool.input_schema = {"type": "object", "properties": {}}
        mock_tool.is_concurrency_safe = False
        mock_tool.execute = AsyncMock(
            return_value=ToolResult(content="echoed", is_error=False)
        )
        registry.register(mock_tool)

        tool_response = AssistantResponse(
            content=[
                ToolUseBlock(id="call_1", name="echo", input={"msg": "hi"}),
            ],
            usage=TokenUsage(input_tokens=10, output_tokens=20),
        )
        final_response = AssistantResponse(
            content=[TextBlock(text="Done.")],
            usage=TokenUsage(input_tokens=30, output_tokens=5),
        )

        caller.call = AsyncMock(side_effect=[tool_response, final_response])

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        results = [r async for r in loop.run("use echo")]
        assert len(results) == 1
        assert results[0].text == "Done."
        assert caller.call.call_count == 2
        mock_tool.execute.assert_called_once()


# ---------------------------------------------------------------------------
# QueryLoop — error handling
# ---------------------------------------------------------------------------


class TestQueryLoopErrorHandling:
    @pytest.mark.asyncio
    async def test_query_loop_error_handling(self) -> None:
        """caller.call raises an exception; loop should yield and not crash."""
        settings = Settings()
        caller = MagicMock(spec=AsyncMock)  # type: ignore[arg-type]
        caller.call = AsyncMock(side_effect=RuntimeError("API down"))
        registry = ToolRegistry()

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        results = [r async for r in loop.run("hi")]
        assert len(results) == 1
        assert "Error" in results[0].text
        assert "API down" in results[0].text
