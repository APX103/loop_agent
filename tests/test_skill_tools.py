"""Tests for skill management tools (skill_manage, skill_view)."""

import os
import pytest

from harness.tools.skill_manage import SkillManageTool, SkillViewTool
from harness.tools.base import ToolContext


@pytest.fixture
def ctx(tmp_path):
    skills_dir = str(tmp_path / "skills")
    os.makedirs(skills_dir, exist_ok=True)
    return ToolContext(
        working_dir=str(tmp_path),
        env={"memory_dir": str(tmp_path / "memory"), "skills_dir": skills_dir},
    )


@pytest.mark.asyncio
async def test_skill_manage_create(ctx):
    tool = SkillManageTool()
    result = await tool.execute(
        {"action": "create", "name": "test-skill", "description": "A test skill", "content": "Do X, then Y."},
        ctx,
    )
    assert result.is_error is False
    assert "Created" in result.content


@pytest.mark.asyncio
async def test_skill_manage_create_no_name(ctx):
    tool = SkillManageTool()
    result = await tool.execute(
        {"action": "create", "content": "Some content"},
        ctx,
    )
    assert result.is_error is True


@pytest.mark.asyncio
async def test_skill_manage_create_no_content(ctx):
    tool = SkillManageTool()
    result = await tool.execute(
        {"action": "create", "name": "test-skill"},
        ctx,
    )
    assert result.is_error is True


@pytest.mark.asyncio
async def test_skill_manage_list_empty(ctx):
    tool = SkillManageTool()
    result = await tool.execute({"action": "list"}, ctx)
    assert "No skills" in result.content


@pytest.mark.asyncio
async def test_skill_manage_create_then_list(ctx):
    tool = SkillManageTool()
    await tool.execute(
        {"action": "create", "name": "my-skill", "description": "My skill", "content": "Instructions here."},
        ctx,
    )
    result = await tool.execute({"action": "list"}, ctx)
    assert "my-skill" in result.content


@pytest.mark.asyncio
async def test_skill_manage_patch(ctx):
    tool = SkillManageTool()
    await tool.execute(
        {"action": "create", "name": "patch-skill", "description": "Old desc", "content": "Old content."},
        ctx,
    )
    result = await tool.execute(
        {"action": "patch", "name": "patch-skill", "description": "New desc"},
        ctx,
    )
    assert result.is_error is False
    assert "Updated" in result.content


@pytest.mark.asyncio
async def test_skill_manage_delete(ctx):
    tool = SkillManageTool()
    await tool.execute(
        {"action": "create", "name": "del-skill", "description": "To delete", "content": "Gone."},
        ctx,
    )
    result = await tool.execute({"action": "delete", "name": "del-skill"}, ctx)
    assert result.is_error is False
    assert "Deleted" in result.content


@pytest.mark.asyncio
async def test_skill_view(ctx):
    tool = SkillManageTool()
    await tool.execute(
        {"action": "create", "name": "view-skill", "description": "To view", "content": "Step 1, Step 2."},
        ctx,
    )
    view_tool = SkillViewTool()
    result = await view_tool.execute({"name": "view-skill"}, ctx)
    assert result.is_error is False
    assert "Step 1" in result.content
    assert "view-skill" in result.content


@pytest.mark.asyncio
async def test_skill_view_not_found(ctx):
    tool = SkillViewTool()
    result = await tool.execute({"name": "nonexistent"}, ctx)
    assert result.is_error is True
    assert "not found" in result.content


@pytest.mark.asyncio
async def test_skill_view_no_name(ctx):
    tool = SkillViewTool()
    result = await tool.execute({"name": ""}, ctx)
    assert result.is_error is True
