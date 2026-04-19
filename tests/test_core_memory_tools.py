"""Tests for CoreMemoryTool and FactManageTool."""

import asyncio

import pytest

from harness.tools.base import ToolContext, ToolResult
from harness.tools.core_memory import CoreMemoryTool, FactManageTool


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.fixture
def ctx(tmp_path):
    db_path = str(tmp_path / "test.db")
    ctx = ToolContext(
        working_dir=str(tmp_path),
        env={"episodic_db": db_path},
    )
    _run(_init_db(db_path))
    return ctx


async def _init_db(db_path):
    from harness.memory.core_blocks import CoreBlocks
    from harness.memory.fact_store import FactStore
    b = CoreBlocks(db_path)
    b._create_tables()
    s = FactStore(db_path)
    s._create_tables()
    s.close()


@pytest.fixture
def populated_ctx(ctx):
    db_path = ctx.env["episodic_db"]
    _run(_populate(db_path))
    return ctx


async def _populate(db_path):
    from harness.memory.core_blocks import CoreBlocks
    from harness.memory.fact_store import FactStore
    blocks = CoreBlocks(db_path)
    await blocks.set("soul", "Use formal tone. Be polite.")
    await blocks.set("identity", "You are a researcher.")
    store = FactStore(db_path)
    await store.add("User prefers Python for scripting", "user", 4)
    await store.add("Project uses Rust for performance", "project", 3)
    store.close()


# --- CoreMemoryTool ---


class TestCoreMemoryToolRead:
    @pytest.mark.asyncio
    async def test_read_empty_block(self, ctx):
        tool = CoreMemoryTool()
        result = await tool.execute({"action": "read", "block": "soul"}, ctx)
        assert not result.is_error

    @pytest.mark.asyncio
    async def test_read_existing_block(self, populated_ctx):
        tool = CoreMemoryTool()
        result = await tool.execute({"action": "read", "block": "soul"}, populated_ctx)
        assert "formal" in result.content


class TestCoreMemoryToolWrite:
    @pytest.mark.asyncio
    async def test_write_block(self, ctx):
        tool = CoreMemoryTool()
        result = await tool.execute(
            {"action": "write", "block": "identity", "content": "You are a researcher."},
            ctx,
        )
        assert not result.is_error
        assert "updated" in result.content

    @pytest.mark.asyncio
    async def test_write_empty_content(self, ctx):
        tool = CoreMemoryTool()
        result = await tool.execute(
            {"action": "write", "block": "identity", "content": ""},
            ctx,
        )
        assert result.is_error


class TestCoreMemoryToolAppend:
    @pytest.mark.asyncio
    async def test_append(self, populated_ctx):
        tool = CoreMemoryTool()
        result = await tool.execute(
            {"action": "append", "block": "soul", "content": "Also be concise."},
            populated_ctx,
        )
        assert not result.is_error
        from harness.memory.core_blocks import CoreBlocks
        blocks = CoreBlocks(populated_ctx.env["episodic_db"])
        content = await blocks.get("soul")
        assert "Also be concise" in content


class TestCoreMemoryToolReplace:
    @pytest.mark.asyncio
    async def test_replace(self, populated_ctx):
        tool = CoreMemoryTool()
        result = await tool.execute(
            {"action": "replace", "block": "soul", "old_text": "formal", "new_text": "casual"},
            populated_ctx,
        )
        assert not result.is_error
        from harness.memory.core_blocks import CoreBlocks
        blocks = CoreBlocks(populated_ctx.env["episodic_db"])
        content = await blocks.get("soul")
        assert "casual" in content

    @pytest.mark.asyncio
    async def test_replace_not_found(self, ctx):
        tool = CoreMemoryTool()
        result = await tool.execute(
            {"action": "replace", "block": "soul", "old_text": "missing", "new_text": "new"},
            ctx,
        )
        assert result.is_error


class TestCoreMemoryToolValidation:
    @pytest.mark.asyncio
    async def test_missing_block(self, ctx):
        tool = CoreMemoryTool()
        result = await tool.execute({"action": "read", "block": ""}, ctx)
        assert result.is_error

    @pytest.mark.asyncio
    async def test_unknown_action(self, ctx):
        tool = CoreMemoryTool()
        result = await tool.execute({"action": "explode", "block": "soul"}, ctx)
        assert result.is_error


# --- FactManageTool ---


class TestFactManageToolAdd:
    @pytest.mark.asyncio
    async def test_add_fact(self, ctx):
        tool = FactManageTool()
        result = await tool.execute(
            {"action": "add", "content": "User prefers Python.", "category": "user", "importance": 4},
            ctx,
        )
        assert not result.is_error
        assert "added" in result.content

    @pytest.mark.asyncio
    async def test_add_empty_content(self, ctx):
        tool = FactManageTool()
        result = await tool.execute(
            {"action": "add", "content": "", "category": "user", "importance": 3},
            ctx,
        )
        assert result.is_error


class TestFactManageToolSearch:
    @pytest.mark.asyncio
    async def test_search_facts(self, populated_ctx):
        tool = FactManageTool()
        result = await tool.execute({"action": "search", "query": "Python"}, populated_ctx)
        assert not result.is_error
        assert "Python" in result.content

    @pytest.mark.asyncio
    async def test_search_empty_query(self, ctx):
        tool = FactManageTool()
        result = await tool.execute({"action": "search", "query": ""}, ctx)
        assert result.is_error


class TestFactManageToolUpdate:
    @pytest.mark.asyncio
    async def test_update_fact(self, populated_ctx):
        tool = FactManageTool()
        result = await tool.execute(
            {"action": "update", "fact_id": 1, "content": "Updated content", "importance": 5},
            populated_ctx,
        )
        assert not result.is_error

    @pytest.mark.asyncio
    async def test_update_missing_id(self, ctx):
        tool = FactManageTool()
        result = await tool.execute(
            {"action": "update", "content": "new"},
            ctx,
        )
        assert result.is_error


class TestFactManageToolDelete:
    @pytest.mark.asyncio
    async def test_delete_fact(self, populated_ctx):
        tool = FactManageTool()
        result = await tool.execute({"action": "delete", "fact_id": 1}, populated_ctx)
        assert not result.is_error
        assert "deleted" in result.content


class TestFactManageToolList:
    @pytest.mark.asyncio
    async def test_list_facts(self, populated_ctx):
        tool = FactManageTool()
        result = await tool.execute({"action": "list"}, populated_ctx)
        assert not result.is_error
        assert "Python" in result.content

    @pytest.mark.asyncio
    async def test_list_empty(self, ctx):
        tool = FactManageTool()
        result = await tool.execute({"action": "list"}, ctx)
        assert "No facts" in result.content
