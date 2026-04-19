"""End-to-end tests for HarnessApp — full wiring from user input to response."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from harness.app import HarnessApp
from harness.config.settings import Settings
from harness.model.schemas import (
    AssistantResponse,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)


async def _mock_stream(response: AssistantResponse) -> AsyncGenerator:
    """Create a mock streaming generator that yields a final AssistantResponse."""
    yield response


# ---------------------------------------------------------------------------
# Simple conversation — model returns text only
# ---------------------------------------------------------------------------


class TestE2ESimpleConversation:
    @pytest.mark.asyncio
    async def test_e2e_simple_conversation(self, tmp_path) -> None:
        """Full round-trip: user sends a message, model replies with text."""
        app = HarnessApp(
            working_dir=str(tmp_path),
            memory_dir=str(tmp_path / "memory"),
            skills_dir=str(tmp_path / "skills"),
            episodic_db=str(tmp_path / "episodic.db"),
            api_key="test",
            settings=Settings(),
        )

        response = AssistantResponse(
            content=[TextBlock(type="text", text="Hello! I'm Harness Agent.")],
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

        app.caller.stream = lambda *a, **kw: _mock_stream(response)

        loop = await app.create_query_loop()
        events = []
        async for event in loop.run("Hello"):
            events.append(event)

        final = [e for e in events if isinstance(e, AssistantResponse)]
        assert len(final) == 1
        assert final[0].text == "Hello! I'm Harness Agent."

        await app.close()


# ---------------------------------------------------------------------------
# Tool call loop — model calls a tool then responds with text
# ---------------------------------------------------------------------------


class TestE2EToolCallLoop:
    @pytest.mark.asyncio
    async def test_e2e_tool_call_loop(self, tmp_path) -> None:
        """Model requests read_file, loop executes it, model replies with text."""
        app = HarnessApp(
            working_dir=str(tmp_path),
            memory_dir=str(tmp_path / "memory"),
            skills_dir=str(tmp_path / "skills"),
            episodic_db=str(tmp_path / "episodic.db"),
            api_key="test",
            settings=Settings(),
        )

        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world", encoding="utf-8")

        tool_response = AssistantResponse(
            content=[
                ToolUseBlock(
                    type="tool_use",
                    id="tu_1",
                    name="read_file",
                    input={"path": "test.txt"},
                ),
            ],
            usage=TokenUsage(input_tokens=10, output_tokens=20),
        )
        final_response = AssistantResponse(
            content=[TextBlock(type="text", text="Here is the file content.")],
            usage=TokenUsage(input_tokens=30, output_tokens=5),
        )

        app.caller.stream = MagicMock(side_effect=[
            _mock_stream(tool_response),
            _mock_stream(final_response),
        ])

        loop = await app.create_query_loop()
        events = []
        async for event in loop.run("Read the file"):
            events.append(event)

        final = [e for e in events if isinstance(e, AssistantResponse)]
        assert len(final) == 1
        assert final[0].text == "Here is the file content."
        assert app.caller.stream.call_count == 2

        await app.close()


# ---------------------------------------------------------------------------
# Full app tools — verify all 8 built-in tools are registered
# ---------------------------------------------------------------------------


class TestE2EFullAppTools:
    def test_e2e_full_app_tools(self, tmp_path) -> None:
        """HarnessApp should register exactly all 11 built-in tools by name."""
        app = HarnessApp(
            working_dir=str(tmp_path),
            memory_dir=str(tmp_path / "memory"),
            skills_dir=str(tmp_path / "skills"),
            episodic_db=str(tmp_path / "episodic.db"),
            api_key="test",
            settings=Settings(),
        )

        tool_names = {t.name for t in app.registry.list_tools()}
        expected = {
            "read_file",
            "write_file",
            "edit_file",
            "bash",
            "glob",
            "grep",
            "web_fetch",
            "save_memory",
            "search_memory",
            "skill_manage",
            "skill_view",
            "core_memory",
            "fact_manage",
        }
        assert tool_names == expected
