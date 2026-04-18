"""Tests for Skill Memory (Layer 2)."""

from __future__ import annotations

import os
import shutil

import pytest

from harness.memory.skill_memory import SkillMemory, SkillStatus


@pytest.fixture()
def skills_dir(tmp_path: str) -> str:
    d = os.path.join(tmp_path, "skills")
    os.makedirs(d, exist_ok=True)
    return d


class TestCreateAndLoadSkill:
    @pytest.mark.asyncio
    async def test_create_and_load_skill(self, skills_dir: str) -> None:
        sm = SkillMemory(skills_dir)
        await sm.create(
            name="deploy",
            description="Deploy the application",
            content="# Deploy\n\nSteps to deploy...",
        )
        skill = await sm.load("deploy")
        assert skill is not None
        assert skill["name"] == "deploy"
        assert skill["description"] == "Deploy the application"
        assert skill["content"] == "# Deploy\n\nSteps to deploy..."
        assert skill["status"] == SkillStatus.PROVISIONAL
        assert skill["use_count"] == 0


class TestSkillIndex:
    @pytest.mark.asyncio
    async def test_skill_index(self, skills_dir: str) -> None:
        sm = SkillMemory(skills_dir)
        await sm.create(
            name="deploy",
            description="Deploy the application",
            content="# Deploy\n\nLong content here...",
        )
        await sm.create(
            name="test",
            description="Run tests",
            content="# Test\n\nDetailed test instructions...",
        )
        index = await sm.get_index()
        assert "deploy" in index
        assert "test" in index
        assert index["deploy"] == "Deploy the application"
        assert index["test"] == "Run tests"
        # Full content should NOT appear in the index dict.
        assert all("Long content" not in v for v in index.values())
        assert all("Detailed test" not in v for v in index.values())


class TestPatchSkill:
    @pytest.mark.asyncio
    async def test_patch_skill(self, skills_dir: str) -> None:
        sm = SkillMemory(skills_dir)
        await sm.create(
            name="deploy",
            description="Deploy the application",
            content="# Deploy\n\nSteps...",
        )
        await sm.patch("deploy", new_description="Deploy to production")
        skill = await sm.load("deploy")
        assert skill is not None
        assert skill["description"] == "Deploy to production"
        # Content unchanged
        assert skill["content"] == "# Deploy\n\nSteps..."


class TestSkillLifecycle:
    @pytest.mark.asyncio
    async def test_skill_lifecycle(self, skills_dir: str) -> None:
        sm = SkillMemory(skills_dir)
        await sm.create(
            name="deploy",
            description="Deploy the application",
            content="# Deploy",
        )
        # Initially PROVISIONAL
        skill = await sm.load("deploy")
        assert skill["status"] == SkillStatus.PROVISIONAL

        # Transition to VERIFIED
        await sm.set_status("deploy", SkillStatus.VERIFIED)
        skill = await sm.load("deploy")
        assert skill["status"] == SkillStatus.VERIFIED

        # Should still appear in index
        index = await sm.get_index()
        assert "deploy" in index

        # Archive it
        await sm.set_status("deploy", SkillStatus.ARCHIVED)
        index = await sm.get_index()
        assert "deploy" not in index
