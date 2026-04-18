"""Tests for memory tools (save_memory, search_memory)."""

import os

import pytest

from harness.tools.memory import SaveMemoryTool, SearchMemoryTool
from harness.tools.base import ToolContext


@pytest.fixture
def ctx(tmp_path):
    mem_dir = str(tmp_path / "memory")
    os.makedirs(mem_dir, exist_ok=True)
    return ToolContext(
        working_dir=str(tmp_path),
        env={"memory_dir": mem_dir, "episodic_db": str(tmp_path / "episodic.db")},
    )


@pytest.mark.asyncio
async def test_save_memory(ctx):
    tool = SaveMemoryTool()
    result = await tool.execute(
        {"category": "user", "content": "User's name is Alice"},
        ctx,
    )
    assert result.is_error is False
    assert "Saved" in result.content


@pytest.mark.asyncio
async def test_save_memory_empty_content(ctx):
    tool = SaveMemoryTool()
    result = await tool.execute(
        {"category": "user", "content": "  "},
        ctx,
    )
    assert result.is_error is True


@pytest.mark.asyncio
async def test_save_and_verify_persists(ctx):
    tool = SaveMemoryTool()
    await tool.execute(
        {"category": "project", "content": "This is a React project"},
        ctx,
    )
    from harness.memory.prompt_memory import PromptMemory
    mem = PromptMemory(memory_dir=ctx.env["memory_dir"])
    content = await mem.load_all()
    assert "This is a React project" in content
    assert "[project]" in content


@pytest.mark.asyncio
async def test_search_memory_no_results(ctx):
    tool = SearchMemoryTool()
    result = await tool.execute({"query": "nonexistent_xyz"}, ctx)
    assert "No matching" in result.content
    assert result.is_error is False


@pytest.mark.asyncio
async def test_search_memory_empty_query(ctx):
    tool = SearchMemoryTool()
    result = await tool.execute({"query": ""}, ctx)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_save_memory_replace(ctx):
    tool = SaveMemoryTool()
    await tool.execute(
        {"action": "add", "category": "user", "content": "Name is Bob"},
        ctx,
    )
    result = await tool.execute(
        {"action": "replace", "category": "user", "old_content": "Name is Bob", "content": "Name is Alice"},
        ctx,
    )
    assert result.is_error is False
    assert "Replaced" in result.content

    from harness.memory.prompt_memory import PromptMemory
    mem = PromptMemory(memory_dir=ctx.env["memory_dir"])
    content = await mem.load_all()
    assert "Name is Alice" in content
    assert "Name is Bob" not in content


@pytest.mark.asyncio
async def test_save_memory_remove(ctx):
    tool = SaveMemoryTool()
    await tool.execute(
        {"action": "add", "category": "project", "content": "Temp note"},
        ctx,
    )
    result = await tool.execute(
        {"action": "remove", "category": "project", "content": "Temp note"},
        ctx,
    )
    assert result.is_error is False
    assert "Removed" in result.content

    from harness.memory.prompt_memory import PromptMemory
    mem = PromptMemory(memory_dir=ctx.env["memory_dir"])
    content = await mem.load_all()
    assert "Temp note" not in content


@pytest.mark.asyncio
async def test_save_memory_replace_no_old_content(ctx):
    tool = SaveMemoryTool()
    result = await tool.execute(
        {"action": "replace", "category": "user", "content": "New content"},
        ctx,
    )
    assert result.is_error is True
    assert "old_content" in result.content
