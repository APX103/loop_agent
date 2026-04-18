"""Tests for microcompact and needs_autocompact."""

from __future__ import annotations

from harness.agent.compact import CLEAR_MARKER, microcompact, needs_autocompact
from harness.config.settings import Settings
from harness.model.schemas import Message, Role, ToolUseBlock


# ---------------------------------------------------------------------------
# Helpers — use dicts for tool_result blocks (consistent with Message schema)
# ---------------------------------------------------------------------------


def _make_msg_with_result(tool_use_id: str, content: str) -> Message:
    """Helper: create a user message containing a tool result dict."""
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
    """Helper: create an assistant message with a ToolUseBlock."""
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
        """When there are more results than max, oldest ones are cleared."""
        messages = [
            _make_tool_use_msg("id_1", "tool_a"),
            _make_msg_with_result("id_1", "result of tool_a"),
            _make_tool_use_msg("id_2", "tool_b"),
            _make_msg_with_result("id_2", "result of tool_b"),
            _make_tool_use_msg("id_3", "tool_c"),
            _make_msg_with_result("id_3", "result of tool_c"),
        ]

        # max_tool_results=2, so oldest 1 should be cleared
        result = microcompact(messages, max_tool_results=2)

        # The first result should be cleared
        first_result_msg = result[1]
        assert isinstance(first_result_msg.content, list)
        assert isinstance(first_result_msg.content[0], dict)
        assert first_result_msg.content[0]["content"] == CLEAR_MARKER

        # The second and third should be untouched
        for idx in [3, 5]:
            msg = result[idx]
            assert isinstance(msg.content, list)
            assert isinstance(msg.content[0], dict)
            assert msg.content[0]["content"] != CLEAR_MARKER

    def test_microcompact_under_limit(self) -> None:
        """When under the limit, nothing is cleared."""
        messages = [
            _make_tool_use_msg("id_1", "tool_a"),
            _make_msg_with_result("id_1", "result of tool_a"),
        ]

        result = microcompact(messages, max_tool_results=5)
        # Same messages — nothing changed
        assert len(result) == len(messages)
        result_msg = result[1]
        assert isinstance(result_msg.content, list)
        assert isinstance(result_msg.content[0], dict)
        assert result_msg.content[0]["content"] == "result of tool_a"

    def test_microcompact_preserves_non_tool_messages(self) -> None:
        """Plain text messages should pass through unchanged."""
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
        # Default: context_window=128000, autocompact_buffer=13000
        # threshold = 115000
        assert needs_autocompact(100000, settings) is False

    def test_needs_autocompact_above(self) -> None:
        settings = Settings()
        # threshold = 128000 - 13000 = 115000
        assert needs_autocompact(115000, settings) is True

    def test_needs_autocompact_exactly_at_threshold(self) -> None:
        settings = Settings()
        # threshold = 115000, 115000 >= 115000 is True
        assert needs_autocompact(115000, settings) is True
