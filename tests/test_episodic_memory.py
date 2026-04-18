"""Tests for Episodic Memory (Layer 3)."""

from __future__ import annotations

import os

import pytest

from harness.memory.episodic_memory import EpisodicMemory


@pytest.fixture()
def db_path(tmp_path: str) -> str:
    d = os.path.join(tmp_path, "episodic")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "episodic.db")


@pytest.fixture()
def episodic(db_path: str) -> EpisodicMemory:
    em = EpisodicMemory(db_path)
    yield em
    em.close()


class TestStoreAndRetrieve:
    @pytest.mark.asyncio
    async def test_store_and_retrieve(self, episodic: EpisodicMemory) -> None:
        sid = await episodic.store_session(
            task_description="Fix login bug in auth module",
            tool_calls=["read_file", "edit_file"],
            outcome="success",
            summary="Fixed null pointer in auth handler",
        )
        assert sid > 0

        results = await episodic.search("auth handler")
        assert len(results) >= 1
        assert "auth handler" in results[0]["summary"]


class TestStoreWithErrors:
    @pytest.mark.asyncio
    async def test_store_with_errors(self, episodic: EpisodicMemory) -> None:
        sid = await episodic.store_session(
            task_description="Deploy to staging",
            errors=["timeout on database migration", "port conflict on 8080"],
            outcome="failure",
            summary="Deployment failed due to db migration timeout",
        )
        assert sid > 0

        results = await episodic.search("timeout")
        assert len(results) >= 1
        errors = results[0]["errors"]
        assert isinstance(errors, list)
        assert any("timeout" in e for e in errors)


class TestSearchNoResults:
    @pytest.mark.asyncio
    async def test_search_no_results(self, episodic: EpisodicMemory) -> None:
        await episodic.store_session(
            task_description="Fix login bug",
            outcome="success",
            summary="Fixed null pointer",
        )
        results = await episodic.search("nonexistent_xyz")
        assert results == []


class TestGetRecent:
    @pytest.mark.asyncio
    async def test_get_recent(self, episodic: EpisodicMemory) -> None:
        await episodic.store_session(
            task_description="First task",
            outcome="success",
            summary="Did first thing",
        )
        await episodic.store_session(
            task_description="Second task",
            outcome="success",
            summary="Did second thing",
        )
        await episodic.store_session(
            task_description="Third task",
            outcome="success",
            summary="Did third thing",
        )

        recent = await episodic.get_recent(limit=2)
        assert len(recent) == 2
        # Most recent first
        assert recent[0]["task_description"] == "Third task"
        assert recent[1]["task_description"] == "Second task"
