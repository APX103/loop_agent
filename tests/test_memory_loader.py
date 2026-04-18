"""Tests for the unified Memory Loader."""

from __future__ import annotations

import os

import pytest

from harness.memory.loader import MemoryLoader
from harness.memory.prompt_memory import MemoryType
from harness.memory.skill_memory import SkillMemory, SkillStatus


@pytest.fixture()
def dirs(tmp_path: str) -> tuple[str, str, str]:
    base = tmp_path
    memory_dir = os.path.join(base, "memory")
    skills_dir = os.path.join(base, "skills")
    episodic_db = os.path.join(base, "episodic", "episodic.db")
    return memory_dir, skills_dir, episodic_db


@pytest.fixture()
def loader(dirs: tuple[str, str, str]) -> MemoryLoader:
    ml = MemoryLoader(*dirs)
    yield ml
    ml.close()


class TestLoadPromptContent:
    @pytest.mark.asyncio
    async def test_load_prompt_content(
        self, dirs: tuple[str, str, str], loader: MemoryLoader
    ) -> None:
        from harness.memory.prompt_memory import PromptMemory

        pm = PromptMemory(dirs[0])
        await pm.save(MemoryType.USER, "User prefers Python")
        await pm.save(MemoryType.PROJECT, "Project uses FastAPI")

        content = await loader.load_prompt_content()
        assert "User prefers Python" in content
        assert "Project uses FastAPI" in content


class TestLoadSkillIndex:
    @pytest.mark.asyncio
    async def test_load_skill_index(
        self, dirs: tuple[str, str, str], loader: MemoryLoader
    ) -> None:
        sm = SkillMemory(dirs[1])
        await sm.create(
            name="deploy",
            description="Deploy the application",
            content="# Deploy",
        )
        await sm.create(
            name="test",
            description="Run all tests",
            content="# Test",
        )

        index = await loader.load_skill_index()
        assert "deploy" in index
        assert "test" in index
        assert index["deploy"] == "Deploy the application"
        assert index["test"] == "Run all tests"


class TestFormatSkillIndex:
    @pytest.mark.asyncio
    async def test_format_skill_index(
        self, dirs: tuple[str, str, str], loader: MemoryLoader
    ) -> None:
        sm = SkillMemory(dirs[1])
        await sm.create(
            name="deploy",
            description="Deploy the application",
            content="# Deploy",
        )
        await sm.create(
            name="lint",
            description="Run linter checks",
            content="# Lint",
        )

        formatted = await loader.format_skill_index()
        assert "- [deploy]: Deploy the application" in formatted
        assert "- [lint]: Run linter checks" in formatted
