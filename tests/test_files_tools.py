"""Tests for the file tools (read, write, edit)."""

import os

import pytest

from harness.tools.base import ToolContext
from harness.tools.files import EditFileTool, ReadFileTool, WriteFileTool


@pytest.fixture
def ctx(tmp_path):
    """Provide a ToolContext with a temporary working directory."""
    return ToolContext(working_dir=str(tmp_path))


# --- ReadFileTool ---


class TestReadFileTool:
    @pytest.mark.asyncio
    async def test_read_success(self, ctx, tmp_path):
        tool = ReadFileTool()
        f = tmp_path / "hello.txt"
        f.write_text("line1\nline2\nline3", encoding="utf-8")
        result = await tool.execute({"path": "hello.txt"}, ctx)
        assert result.is_error is False
        assert result.content == "line1\nline2\nline3"

    @pytest.mark.asyncio
    async def test_read_not_found(self, ctx):
        tool = ReadFileTool()
        result = await tool.execute({"path": "nonexistent.txt"}, ctx)
        assert result.is_error is True
        assert "not found" in result.content.lower()

    @pytest.mark.asyncio
    async def test_read_with_offset_and_limit(self, ctx, tmp_path):
        tool = ReadFileTool()
        f = tmp_path / "multi.txt"
        f.write_text("a\nb\nc\nd\ne\nf", encoding="utf-8")
        # offset=3 (1-based) => start at index 2 => "c", limit=2 => ["c", "d"]
        result = await tool.execute({"path": "multi.txt", "offset": 3, "limit": 2}, ctx)
        assert result.content == "c\nd"


# --- WriteFileTool ---


class TestWriteFileTool:
    @pytest.mark.asyncio
    async def test_write_creates_file(self, ctx, tmp_path):
        tool = WriteFileTool()
        result = await tool.execute(
            {"path": "subdir/new.txt", "content": "hello world"},
            ctx,
        )
        assert result.is_error is False
        f = tmp_path / "subdir" / "new.txt"
        assert f.exists()
        assert f.read_text(encoding="utf-8") == "hello world"

    @pytest.mark.asyncio
    async def test_write_overwrites(self, ctx, tmp_path):
        tool = WriteFileTool()
        f = tmp_path / "existing.txt"
        f.write_text("old content", encoding="utf-8")
        result = await tool.execute(
            {"path": "existing.txt", "content": "new content"},
            ctx,
        )
        assert result.is_error is False
        assert f.read_text(encoding="utf-8") == "new content"


# --- EditFileTool ---


class TestEditFileTool:
    @pytest.mark.asyncio
    async def test_edit_replaces_string(self, ctx, tmp_path):
        tool = EditFileTool()
        f = tmp_path / "edit.txt"
        f.write_text("hello world\nfoo bar\n", encoding="utf-8")
        result = await tool.execute(
            {"path": "edit.txt", "old_string": "hello world", "new_string": "goodbye world"},
            ctx,
        )
        assert result.is_error is False
        assert f.read_text(encoding="utf-8") == "goodbye world\nfoo bar\n"

    @pytest.mark.asyncio
    async def test_edit_not_unique_error(self, ctx, tmp_path):
        tool = EditFileTool()
        f = tmp_path / "dup.txt"
        f.write_text("aaa\naaa\n", encoding="utf-8")
        result = await tool.execute(
            {"path": "dup.txt", "old_string": "aaa", "new_string": "bbb"},
            ctx,
        )
        assert result.is_error is True
        assert "2 times" in result.content
        # File should be unchanged
        assert f.read_text(encoding="utf-8") == "aaa\naaa\n"

    @pytest.mark.asyncio
    async def test_edit_replace_all(self, ctx, tmp_path):
        tool = EditFileTool()
        f = tmp_path / "dup2.txt"
        f.write_text("aaa\naaa\n", encoding="utf-8")
        result = await tool.execute(
            {"path": "dup2.txt", "old_string": "aaa", "new_string": "bbb", "replace_all": True},
            ctx,
        )
        assert result.is_error is False
        assert f.read_text(encoding="utf-8") == "bbb\nbbb\n"

    @pytest.mark.asyncio
    async def test_edit_not_found(self, ctx, tmp_path):
        tool = EditFileTool()
        f = tmp_path / "miss.txt"
        f.write_text("nothing here", encoding="utf-8")
        result = await tool.execute(
            {"path": "miss.txt", "old_string": "xyz", "new_string": "abc"},
            ctx,
        )
        assert result.is_error is True
        assert "not found" in result.content.lower()
