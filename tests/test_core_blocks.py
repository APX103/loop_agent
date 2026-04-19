"""Tests for CoreBlocks (Layer 0 memory blocks)."""

import os
import tempfile

import pytest

from harness.memory.core_blocks import CoreBlocks, DEFAULT_BLOCKS


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def blocks(db_path):
    b = CoreBlocks(db_path)
    b._create_tables()
    return b


class TestCoreBlocksCRUD:
    @pytest.mark.asyncio
    async def test_set_and_get(self, blocks):
        await blocks.set("identity", "You are a helpful assistant.")
        result = await blocks.get("identity")
        assert result == "You are a helpful assistant."

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, blocks):
        assert await blocks.get("nonexistent") is None

    @pytest.mark.asyncio
    async def test_set_updates_existing(self, blocks):
        await blocks.set("soul", "Be concise.")
        await blocks.set("soul", "Be verbose.")
        assert await blocks.get("soul") == "Be verbose."

    @pytest.mark.asyncio
    async def test_set_custom_max_tokens(self, blocks):
        await blocks.set("identity", "content", max_tokens=5000)
        budget = await blocks.get_token_budget("identity")
        assert budget == 5000

    @pytest.mark.asyncio
    async def test_default_max_tokens(self, blocks):
        await blocks.set("identity", "content")
        budget = await blocks.get_token_budget("identity")
        assert budget == DEFAULT_BLOCKS["identity"]


class TestCoreBlocksAppend:
    @pytest.mark.asyncio
    async def test_append_to_existing(self, blocks):
        await blocks.set("soul", "Line 1")
        await blocks.append("soul", "Line 2")
        result = await blocks.get("soul")
        assert "Line 1" in result
        assert "Line 2" in result

    @pytest.mark.asyncio
    async def test_append_creates_if_missing(self, blocks):
        await blocks.append("soul", "New content")
        assert await blocks.get("soul") == "New content"


class TestCoreBlocksReplace:
    @pytest.mark.asyncio
    async def test_replace_section(self, blocks):
        await blocks.set("soul", "Use formal tone. Be concise.")
        result = await blocks.replace_section("soul", "formal", "casual")
        assert result is True
        content = await blocks.get("soul")
        assert "casual" in content
        assert "formal" not in content

    @pytest.mark.asyncio
    async def test_replace_not_found(self, blocks):
        await blocks.set("soul", "Hello world")
        result = await blocks.replace_section("soul", "missing", "replacement")
        assert result is False

    @pytest.mark.asyncio
    async def test_replace_in_nonexistent_block(self, blocks):
        result = await blocks.replace_section("nonexistent", "old", "new")
        assert result is False


class TestCoreBlocksDelete:
    @pytest.mark.asyncio
    async def test_delete_existing(self, blocks):
        await blocks.set("scratchpad", "temp notes")
        assert await blocks.delete("scratchpad") is True
        assert await blocks.get("scratchpad") is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, blocks):
        assert await blocks.delete("nonexistent") is False


class TestCoreBlocksGetAll:
    @pytest.mark.asyncio
    async def test_get_all(self, blocks):
        await blocks.set("identity", "id content")
        await blocks.set("soul", "soul content")
        all_blocks = await blocks.get_all()
        assert all_blocks["identity"] == "id content"
        assert all_blocks["soul"] == "soul content"

    @pytest.mark.asyncio
    async def test_get_all_empty(self, blocks):
        assert await blocks.get_all() == {}


class TestCoreBlocksFormat:
    @pytest.mark.asyncio
    async def test_format_for_prompt(self, blocks):
        await blocks.set("identity", "You are a researcher.")
        await blocks.set("soul", "Be concise and precise.")
        result = await blocks.format_for_prompt()
        assert "### identity" in result
        assert "You are a researcher." in result
        assert "### soul" in result
        assert "Be concise and precise." in result

    @pytest.mark.asyncio
    async def test_format_skips_empty_blocks(self, blocks):
        await blocks.set("identity", "content")
        result = await blocks.format_for_prompt()
        assert "### soul" not in result

    @pytest.mark.asyncio
    async def test_format_empty_db(self, blocks):
        assert await blocks.format_for_prompt() == ""


class TestCoreBlocksInitialize:
    @pytest.mark.asyncio
    async def test_initialize_defaults(self, blocks):
        await blocks.initialize_defaults()
        for name in DEFAULT_BLOCKS:
            assert await blocks.get(name) == ""

    @pytest.mark.asyncio
    async def test_initialize_skips_existing(self, blocks):
        await blocks.set("soul", "existing content")
        await blocks.initialize_defaults()
        assert await blocks.get("soul") == "existing content"


class TestCoreBlocksEstimateTokens:
    @pytest.mark.asyncio
    async def test_estimate_tokens(self, blocks):
        content = "a" * 3000  # ~1000 tokens at 3 chars/token
        await blocks.set("soul", content)
        tokens = await blocks.estimate_tokens("soul")
        assert 900 <= tokens <= 1100

    @pytest.mark.asyncio
    async def test_estimate_tokens_empty(self, blocks):
        assert await blocks.estimate_tokens("soul") == 0


class TestCoreBlocksClearScratchpad:
    @pytest.mark.asyncio
    async def test_clear_scratchpad(self, blocks):
        await blocks.set("scratchpad", "temporary notes here")
        await blocks.clear_scratchpad()
        assert await blocks.get("scratchpad") == ""
