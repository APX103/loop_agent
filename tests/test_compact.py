"""Tests for microcompact, needs_autocompact, snip_single_messages, and autocompact."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from harness.agent.compact import (
    CLEAR_MARKER,
    autocompact,
    microcompact,
    needs_autocompact,
    snip_single_messages,
)
from harness.config.settings import Settings
from harness.model.schemas import (
    AssistantResponse,
    Message,
    Role,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)


# ---------------------------------------------------------------------------
# Helpers — use dicts for tool_result blocks (consistent with Message schema)
# ---------------------------------------------------------------------------


def _make_msg_with_result(tool_use_id: str, content: str) -> Message:
    return Message.model_construct(
        role=Role.USER,
        content=[
            {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content,
            },
        ],
    )


def _make_tool_use_msg(tool_use_id: str, name: str) -> Message:
    return Message(
        role=Role.ASSISTANT,
        content=[
            ToolUseBlock(id=tool_use_id, name=name, input={}),
        ],
    )


# ---------------------------------------------------------------------------
# microcompact
# ---------------------------------------------------------------------------


class TestMicrocompact:
    def test_microcompact_clears_old(self) -> None:
        messages = [
            _make_tool_use_msg("id_1", "tool_a"),
            _make_msg_with_result("id_1", "result of tool_a"),
            _make_tool_use_msg("id_2", "tool_b"),
            _make_msg_with_result("id_2", "result of tool_b"),
            _make_tool_use_msg("id_3", "tool_c"),
            _make_msg_with_result("id_3", "result of tool_c"),
        ]

        result = microcompact(messages, max_tool_results=2)

        first_result_msg = result[1]
        assert isinstance(first_result_msg.content, list)
        assert isinstance(first_result_msg.content[0], dict)
        assert first_result_msg.content[0]["content"] == CLEAR_MARKER

        for idx in [3, 5]:
            msg = result[idx]
            assert isinstance(msg.content, list)
            assert isinstance(msg.content[0], dict)
            assert msg.content[0]["content"] != CLEAR_MARKER

    def test_microcompact_under_limit(self) -> None:
        messages = [
            _make_tool_use_msg("id_1", "tool_a"),
            _make_msg_with_result("id_1", "result of tool_a"),
        ]

        result = microcompact(messages, max_tool_results=5)
        assert len(result) == len(messages)
        result_msg = result[1]
        assert isinstance(result_msg.content, list)
        assert isinstance(result_msg.content[0], dict)
        assert result_msg.content[0]["content"] == "result of tool_a"

    def test_microcompact_preserves_non_tool_messages(self) -> None:
        messages = [
            Message(role=Role.USER, content="hello"),
            _make_tool_use_msg("id_1", "tool_a"),
            _make_msg_with_result("id_1", "result"),
        ]

        result = microcompact(messages, max_tool_results=10)
        assert result[0].content == "hello"


# ---------------------------------------------------------------------------
# needs_autocompact
# ---------------------------------------------------------------------------


class TestNeedsAutocompact:
    def test_needs_autocompact_below(self) -> None:
        settings = Settings()
        # Default: context_window=128000, threshold = 128000 * 0.8 = 102400
        assert needs_autocompact(100000, settings) is False

    def test_needs_autocompact_above(self) -> None:
        settings = Settings()
        # threshold = 128000 * 0.8 = 102400
        assert needs_autocompact(102400, settings) is True

    def test_needs_autocompact_exactly_at_threshold(self) -> None:
        settings = Settings()
        # threshold = 102400, 102400 >= 102400 is True
        assert needs_autocompact(102400, settings) is True


# ---------------------------------------------------------------------------
# snip_single_messages
# ---------------------------------------------------------------------------


class TestSnipSingleMessages:
    def test_snip_short_message_unchanged(self) -> None:
        messages = [
            Message(role=Role.USER, content="short message"),
            Message(role=Role.ASSISTANT, content="reply"),
        ]
        result = snip_single_messages(messages, token_limit=4000)
        assert result[0].content == "short message"

    def test_snip_long_message_truncated(self) -> None:
        long_text = "x" * (10000 * 3)  # ~10000 tokens, well over limit
        messages = [Message(role=Role.ASSISTANT, content=long_text)]
        result = snip_single_messages(messages, token_limit=4000)
        assert len(result[0].content) < len(long_text)
        assert "truncated" in result[0].content

    def test_snip_preserves_list_content(self) -> None:
        messages = [
            Message(
                role=Role.ASSISTANT,
                content=[ToolUseBlock(id="t1", name="bash", input={})],
            ),
        ]
        result = snip_single_messages(messages)
        assert isinstance(result[0].content, list)


# ---------------------------------------------------------------------------
# autocompact
# ---------------------------------------------------------------------------


class TestAutocompact:
    @pytest.mark.asyncio
    async def test_autocompact_too_few_messages(self) -> None:
        """Messages below the minimum threshold should not be compacted."""
        messages = [
            Message(role=Role.USER, content="hello"),
            Message(role=Role.ASSISTANT, content="hi"),
        ]
        caller = MagicMock()
        settings = Settings()
        result = await autocompact(messages, caller, settings)
        assert result is messages

    @pytest.mark.asyncio
    async def test_autocompact_generates_summary(self) -> None:
        """Should summarize old messages and keep recent ones."""
        messages = [
            Message(role=Role.USER, content="turn 1"),
            Message(role=Role.ASSISTANT, content="reply 1"),
            Message(role=Role.USER, content="turn 2"),
            Message(role=Role.ASSISTANT, content="reply 2"),
            Message(role=Role.USER, content="turn 3"),
            Message(role=Role.ASSISTANT, content="reply 3"),
            Message(role=Role.USER, content="turn 4"),
            Message(role=Role.ASSISTANT, content="reply 4"),
            Message(role=Role.USER, content="recent"),
            Message(role=Role.ASSISTANT, content="recent reply"),
        ]

        caller = MagicMock()
        summary_response = AssistantResponse(
            content=[TextBlock(text="Summary of earlier conversation.")],
            usage=TokenUsage(),
        )

        async def _fake_stream(*a, **kw):
            yield summary_response

        caller.stream = _fake_stream
        settings = Settings()
        result = await autocompact(messages, caller, settings, keep_recent_turns=2)

        # Should have 1 summary msg + 4 recent messages
        assert len(result) == 5
        assert result[0].role == Role.SYSTEM
        assert "Summary of earlier conversation" in result[0].content
        # Recent messages preserved
        assert result[-1].content == "recent reply"

    @pytest.mark.asyncio
    async def test_autocompact_empty_summary_returns_original(self) -> None:
        """If model returns empty summary, return original messages."""
        messages = [
            Message(role=Role.USER, content="turn 1"),
            Message(role=Role.ASSISTANT, content="reply 1"),
            Message(role=Role.USER, content="turn 2"),
            Message(role=Role.ASSISTANT, content="reply 2"),
            Message(role=Role.USER, content="turn 3"),
            Message(role=Role.ASSISTANT, content="reply 3"),
            Message(role=Role.USER, content="turn 4"),
            Message(role=Role.ASSISTANT, content="reply 4"),
            Message(role=Role.USER, content="recent"),
            Message(role=Role.ASSISTANT, content="recent reply"),
        ]

        caller = MagicMock()
        empty_response = AssistantResponse(content=[], usage=TokenUsage())

        async def _fake_stream(*a, **kw):
            yield empty_response

        caller.stream = _fake_stream
        settings = Settings()
        result = await autocompact(messages, caller, settings)
        assert result is messages
