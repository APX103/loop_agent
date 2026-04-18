"""Tests for Memory Auditor — skill lifecycle management."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import pytest_asyncio

from harness.evolution.auditor import MemoryAuditor
from harness.memory.skill_memory import SkillMemory, SkillStatus


@pytest.fixture()
def skills_dir(tmp_path: str) -> str:
    d = os.path.join(tmp_path, "skills")
    os.makedirs(d, exist_ok=True)
    return d


@pytest_asyncio.fixture()
async def memory(skills_dir: str) -> SkillMemory:
    return SkillMemory(skills_dir)


def _set_last_used_at(memory: SkillMemory, name: str, dt: datetime) -> None:
    """Manually set last_used_at in the meta JSON for testing."""
    meta_path = Path(memory._skills_dir) / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["last_used_at"] = dt.isoformat()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _set_use_counts(
    memory: SkillMemory,
    name: str,
    use_count: int,
    success_count: int,
    failure_count: int,
) -> None:
    """Manually set use counts in the meta JSON for testing."""
    meta_path = Path(memory._skills_dir) / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["use_count"] = use_count
    meta["success_count"] = success_count
    meta["failure_count"] = failure_count
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


class TestAuditArchivesUnusedSkills:
    @pytest.mark.asyncio
    async def test_audit_archives_unused_skills(self, memory: SkillMemory) -> None:
        await memory.create(
            name="old_skill",
            description="An old skill",
            content="# Old\n\nOld content",
        )
        # Set last_used_at to 40 days ago.
        forty_days_ago = datetime.now(timezone.utc) - timedelta(days=40)
        _set_last_used_at(memory, "old_skill", forty_days_ago)

        auditor = MemoryAuditor(memory, archive_unused_days=30)
        report = await auditor.audit()

        assert "old_skill" in report["archived"]

        # Verify the skill is actually archived in storage.
        skill = await memory.load("old_skill")
        assert skill is not None
        assert skill["status"] == SkillStatus.ARCHIVED


class TestAuditNoActionForActiveSkills:
    @pytest.mark.asyncio
    async def test_audit_no_action_for_active_skills(self, memory: SkillMemory) -> None:
        await memory.create(
            name="active_skill",
            description="An active skill",
            content="# Active\n\nActive content",
        )
        # No last_used_at — newly created, should not be archived.

        auditor = MemoryAuditor(memory, archive_unused_days=30)
        report = await auditor.audit()

        assert "active_skill" not in report["archived"]
        assert "active_skill" in report["flagged_stale"]

        skill = await memory.load("active_skill")
        assert skill is not None
        assert skill["status"] == SkillStatus.PROVISIONAL
