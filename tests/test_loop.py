"""Tests for the agent state, context builder, and query loop."""

from __future__ import annotations

from collections.abc import AsyncGenerator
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


async def _mock_stream(response: AssistantResponse) -> AsyncGenerator:
    """Create a mock streaming generator that yields a final AssistantResponse."""
    yield response


async def _mock_stream_with_text(
    response: AssistantResponse, text_chunks: list[str] | None = None,
) -> AsyncGenerator:
    """Create a mock streaming generator that yields text chunks + final response."""
    if text_chunks:
        for chunk in text_chunks:
            yield ("text", chunk)
    yield response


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
        caller = MagicMock()
        response = AssistantResponse(
            content=[TextBlock(text="Hello!")],
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )
        caller.stream = MagicMock(return_value=_mock_stream(response))
        registry = ToolRegistry()

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        events = [e async for e in loop.run("hi")]
        final = [e for e in events if isinstance(e, AssistantResponse)]
        assert len(final) == 1
        assert final[0].text == "Hello!"
        assert caller.stream.call_count == 1

    @pytest.mark.asyncio
    async def test_query_loop_streaming_events(self) -> None:
        """Loop should yield streaming text chunks before final response."""
        settings = Settings()
        caller = MagicMock(spec=AsyncMock)  # type: ignore[arg-type]
        response = AssistantResponse(
            content=[TextBlock(text="Hello!")],
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )
        caller.stream = lambda *a, **kw: _mock_stream_with_text(
            response, ["Hel", "lo!"]
        )
        registry = ToolRegistry()

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        events = [e async for e in loop.run("hi")]
        # Should have 2 streaming events + 1 final response
        assert len(events) == 3
        assert events[0] == ("text", "Hel")
        assert events[1] == ("text", "lo!")
        assert isinstance(events[2], AssistantResponse)
        assert events[2].text == "Hello!"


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

        caller.stream = MagicMock(side_effect=[
            _mock_stream(tool_response),
            _mock_stream(final_response),
        ])

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        events = [e async for e in loop.run("use echo")]
        # Should have tool_start, tool_end, and final response
        final = [e for e in events if isinstance(e, AssistantResponse)]
        tool_starts = [e for e in events if isinstance(e, tuple) and e[0] == "tool_start"]
        tool_ends = [e for e in events if isinstance(e, tuple) and e[0] == "tool_end"]
        assert len(final) == 1
        assert final[0].text == "Done."
        assert len(tool_starts) == 1
        assert tool_starts[0] == ("tool_start", "echo")
        assert len(tool_ends) == 1
        assert tool_ends[0] == ("tool_end", "echo")
        assert caller.stream.call_count == 2
        mock_tool.execute.assert_called_once()


# ---------------------------------------------------------------------------
# QueryLoop — error handling
# ---------------------------------------------------------------------------


class TestQueryLoopErrorHandling:
    @pytest.mark.asyncio
    async def test_query_loop_error_handling(self) -> None:
        """caller.stream raises an exception; loop should yield and not crash."""
        settings = Settings()
        caller = MagicMock(spec=AsyncMock)  # type: ignore[arg-type]

        async def _raise_stream(*a, **kw):
            raise RuntimeError("API down")
            yield  # noqa: unreachable — makes this an async generator

        caller.stream = _raise_stream
        registry = ToolRegistry()

        loop = QueryLoop(
            settings=settings,
            caller=caller,
            registry=registry,
            working_dir="/tmp",
        )

        results = [e async for e in loop.run("hi")]
        final = [e for e in results if isinstance(e, AssistantResponse)]
        assert len(final) == 1
        assert "Error" in final[0].text
        assert "API down" in final[0].text
