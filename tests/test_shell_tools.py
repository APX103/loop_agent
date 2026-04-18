"""Tests for the shell tools (bash, glob, grep)."""

import pytest

from harness.tools.base import ToolContext
from harness.tools.shell import BashTool, GlobTool, GrepTool


@pytest.fixture
def ctx(tmp_path):
    """Provide a ToolContext with a temporary working directory."""
    return ToolContext(working_dir=str(tmp_path))


# --- BashTool ---


class TestBashTool:
    @pytest.mark.asyncio
    async def test_echo_command_succeeds(self, ctx):
        tool = BashTool()
        result = await tool.execute({"command": "echo hello world"}, ctx)
        assert result.is_error is False
        assert "hello world" in result.content

    @pytest.mark.asyncio
    async def test_exit_1_returns_error(self, ctx):
        tool = BashTool()
        result = await tool.execute({"command": "exit 1"}, ctx)
        assert result.is_error is True
        assert "1" in result.content

    @pytest.mark.asyncio
    async def test_timeout_handling(self, ctx):
        tool = BashTool()
        result = await tool.execute(
            {"command": "sleep 10", "timeout": 1},
            ctx,
        )
        assert result.is_error is True
        assert "timed out" in result.content.lower()


# --- GlobTool ---


class TestGlobTool:
    @pytest.mark.asyncio
    async def test_finds_matching_files(self, ctx, tmp_path):
        tool = GlobTool()
        # Create some files
        (tmp_path / "a.py").write_text("a", encoding="utf-8")
        (tmp_path / "b.py").write_text("b", encoding="utf-8")
        (tmp_path / "c.txt").write_text("c", encoding="utf-8")

        result = await tool.execute({"pattern": "*.py"}, ctx)
        assert result.is_error is False
        assert "a.py" in result.content
        assert "b.py" in result.content
        assert "c.txt" not in result.content

    @pytest.mark.asyncio
    async def test_no_matches_returns_message(self, ctx):
        tool = GlobTool()
        result = await tool.execute({"pattern": "*.nonexistent"}, ctx)
        assert result.is_error is False
        assert "No matches found" in result.content


# --- GrepTool ---


class TestGrepTool:
    @pytest.mark.asyncio
    async def test_finds_pattern_in_file(self, ctx, tmp_path):
        tool = GrepTool()
        (tmp_path / "test.txt").write_text(
            "hello world\nfoo bar\nhello again\n", encoding="utf-8"
        )

        result = await tool.execute({"pattern": "hello"}, ctx)
        assert result.is_error is False
        assert "test.txt:1:" in result.content
        assert "test.txt:3:" in result.content

    @pytest.mark.asyncio
    async def test_no_matches_returns_message(self, ctx, tmp_path):
        tool = GrepTool()
        (tmp_path / "test.txt").write_text("nothing to see here\n", encoding="utf-8")

        result = await tool.execute({"pattern": "xyz"}, ctx)
        assert result.is_error is False
        assert "No matches found" in result.content

    @pytest.mark.asyncio
    async def test_invalid_regex_returns_error(self, ctx):
        tool = GrepTool()
        result = await tool.execute({"pattern": "["}, ctx)
        assert result.is_error is True
        assert "Invalid regex" in result.content
