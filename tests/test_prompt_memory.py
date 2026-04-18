"""Tests for Prompt Memory (Layer 1)."""

from __future__ import annotations

import os
import shutil

import pytest

from harness.memory.prompt_memory import MemoryType, PromptMemory


@pytest.fixture()
def memory_dir(tmp_path: str) -> str:
    d = os.path.join(tmp_path, "prompt_memory")
    os.makedirs(d, exist_ok=True)
    return d


class TestPromptMemoryCreate:
    @pytest.mark.asyncio
    async def test_create_memory(self, memory_dir: str) -> None:
        pm = PromptMemory(memory_dir)
        await pm.save(MemoryType.USER, "User prefers dark mode")
        content = await pm.load_all()
        assert "- [user] User prefers dark mode" in content


class TestPromptMemoryMaxLines:
    @pytest.mark.asyncio
    async def test_max_lines(self, memory_dir: str) -> None:
        pm = PromptMemory(memory_dir)
        # Save 250 entries
        for i in range(250):
            await pm.save(MemoryType.PROJECT, f"Entry number {i}")
        content = await pm.load_all()
        lines = content.strip().split("\n")
        assert len(lines) <= 200
        # The last entry should be present
        assert "- [project] Entry number 249" in content
        # The earliest entries should have been evicted
        assert "- [project] Entry number 0" not in content


class TestPromptMemoryTypes:
    @pytest.mark.asyncio
    async def test_memory_types(self, memory_dir: str) -> None:
        pm = PromptMemory(memory_dir)
        await pm.save(MemoryType.USER, "user info")
        await pm.save(MemoryType.FEEDBACK, "feedback info")
        await pm.save(MemoryType.PROJECT, "project info")
        await pm.save(MemoryType.REFERENCE, "reference info")
        content = await pm.load_all()
        assert "- [user] user info" in content
        assert "- [feedback] feedback info" in content
        assert "- [project] project info" in content
        assert "- [reference] reference info" in content
