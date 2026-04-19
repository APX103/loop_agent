"""Integration tests for HarnessApp — wiring all components together."""

from __future__ import annotations

import pytest

from harness.app import HarnessApp
from harness.config.settings import Settings


class TestHarnessAppInit:
    def test_app_initializes(self, tmp_path):
        """HarnessApp should initialise with temporary directories."""
        app = HarnessApp(
            working_dir=str(tmp_path),
            memory_dir=str(tmp_path / "memory"),
            skills_dir=str(tmp_path / "skills"),
            episodic_db=str(tmp_path / "episodic.db"),
            api_key="test-key",
            settings=Settings(),
        )
        assert app.working_dir == str(tmp_path.resolve())
        assert app.registry is not None
        assert app.caller is not None
        assert app.memory_loader is not None

    def test_app_has_all_tools(self, tmp_path):
        """HarnessApp should register all 11 built-in tools."""
        app = HarnessApp(
            working_dir=str(tmp_path),
            memory_dir=str(tmp_path / "memory"),
            skills_dir=str(tmp_path / "skills"),
            episodic_db=str(tmp_path / "episodic.db"),
            settings=Settings(),
        )
        tool_names = {t.name for t in app.registry.list_tools()}
        expected = {
            "read_file",
            "write_file",
            "edit_file",
            "bash",
            "glob",
            "grep",
            "web_fetch",
            "save_memory",
            "search_memory",
            "skill_manage",
            "skill_view",
            "core_memory",
            "fact_manage",
        }
        assert tool_names == expected


class TestHarnessAppQueryLoop:
    @pytest.mark.asyncio
    async def test_app_creates_query_loop(self, tmp_path):
        """create_query_loop should return a non-None QueryLoop instance."""
        app = HarnessApp(
            working_dir=str(tmp_path),
            memory_dir=str(tmp_path / "memory"),
            skills_dir=str(tmp_path / "skills"),
            episodic_db=str(tmp_path / "episodic.db"),
            settings=Settings(),
        )
        loop = await app.create_query_loop()
        assert loop is not None
        # Cleanup
        await app.close()
