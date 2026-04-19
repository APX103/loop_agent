"""Tests for memory migration."""

import asyncio

import pytest

from harness.memory.migration import (
    _parse_memory_md_lines,
    _infer_importance,
    migrate_memory,
    needs_migration,
)


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class TestParseMemoryMdLines:
    def test_basic_parsing(self):
        content = "- [user] User prefers Python\n- [project] Deadline is Friday"
        facts = _parse_memory_md_lines(content)
        assert len(facts) == 2
        assert facts[0]["category"] == "user"
        assert facts[0]["content"] == "User prefers Python"
        assert facts[1]["category"] == "project"

    def test_empty_lines_skipped(self):
        content = "- [user] Valid fact\n\nSome random text\n- [feedback] Correction"
        facts = _parse_memory_md_lines(content)
        assert len(facts) == 2

    def test_empty_content_skipped(self):
        content = "- [user] \n- [project] Real fact\n- [user]   "
        facts = _parse_memory_md_lines(content)
        assert len(facts) == 1
        assert facts[0]["content"] == "Real fact"

    def test_unknown_category_defaults_to_general(self):
        content = "- [unknown] Some info"
        facts = _parse_memory_md_lines(content)
        assert facts[0]["category"] == "general"

    def test_case_insensitive_category(self):
        content = "- [USER] Name is Jay\n- [Feedback] Don't use tabs"
        facts = _parse_memory_md_lines(content)
        assert facts[0]["category"] == "user"
        assert facts[1]["category"] == "feedback"

    def test_empty_content(self):
        assert _parse_memory_md_lines("") == []


class TestInferImportance:
    def test_user_with_name(self):
        assert _infer_importance("user", "User's name is Jay") == 5

    def test_user_with_role(self):
        assert _infer_importance("user", "User's role is a senior engineer") == 5

    def test_user_general(self):
        assert _infer_importance("user", "Prefers dark mode") == 4

    def test_feedback_strong(self):
        assert _infer_importance("feedback", "Never use mutable default arguments") == 4

    def test_feedback_normal(self):
        assert _infer_importance("feedback", "User corrected typo") == 3

    def test_project_critical(self):
        assert _infer_importance("project", "Must finish by Friday deadline") == 5

    def test_project_normal(self):
        assert _infer_importance("project", "Using React for frontend") == 3

    def test_general_default(self):
        assert _infer_importance("general", "Something random") == 2


class TestMigration:
    @pytest.mark.asyncio
    async def test_migrate_from_files(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        db_path = str(tmp_path / "test.db")

        (memory_dir / "SOUL.md").write_text("Be concise.", encoding="utf-8")
        (memory_dir / "IDENTITY.md").write_text("You are a researcher.", encoding="utf-8")
        (memory_dir / "USER.md").write_text("Name: Jay\nRole: Engineer", encoding="utf-8")
        (memory_dir / "MEMORY.md").write_text(
            "- [user] Prefers Python\n- [project] Deadline Friday\n",
            encoding="utf-8",
        )

        stats = await migrate_memory(str(memory_dir), db_path)
        assert stats.get("soul") == 1
        assert stats.get("identity") == 1
        assert stats.get("user_model") == 1
        assert stats.get("facts_migrated") == 2

    @pytest.mark.asyncio
    async def test_migration_idempotent(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        db_path = str(tmp_path / "test.db")

        (memory_dir / "SOUL.md").write_text("Be concise.", encoding="utf-8")

        stats1 = await migrate_memory(str(memory_dir), db_path)
        stats2 = await migrate_memory(str(memory_dir), db_path)
        assert stats1.get("soul") == 1
        assert "skipped" in stats2

    @pytest.mark.asyncio
    async def test_needs_migration(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        assert await needs_migration(db_path) is True
        await migrate_memory(str(tmp_path / "empty"), db_path)
        assert await needs_migration(db_path) is False

    @pytest.mark.asyncio
    async def test_force_migration(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        db_path = str(tmp_path / "test.db")

        (memory_dir / "SOUL.md").write_text("v1", encoding="utf-8")

        await migrate_memory(str(memory_dir), db_path)
        (memory_dir / "SOUL.md").write_text("v2", encoding="utf-8")
        stats = await migrate_memory(str(memory_dir), db_path, force=True)
        assert stats.get("soul") == 1

    @pytest.mark.asyncio
    async def test_missing_files_ok(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        db_path = str(tmp_path / "test.db")

        stats = await migrate_memory(str(memory_dir), db_path)
        assert "skipped" not in stats
