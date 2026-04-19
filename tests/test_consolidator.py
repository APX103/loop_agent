"""Tests for MemoryConsolidator."""

import pytest

from harness.memory.consolidator import MemoryConsolidator
from harness.memory.fact_store import FactStore


def _run(coro):
    import asyncio
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.fixture
def store(tmp_path):
    db_path = str(tmp_path / "test.db")
    s = FactStore(db_path)
    s._create_tables()
    yield s
    s.close()


class TestConsolidate:
    @pytest.mark.asyncio
    async def test_demote_low_importance(self, store, tmp_path):
        await store.add("Trivial fact", "general", 1)
        await store.add("Low fact", "general", 2)
        await store.add("Important fact", "user", 5)
        consolidator = MemoryConsolidator(store)
        report = await consolidator.consolidate()
        assert report.facts_demoted >= 2
        working = await store.get_all_working()
        assert all(f.importance > 2 for f in working)

    @pytest.mark.asyncio
    async def test_deduplicate(self, store, tmp_path):
        await store.add("Same fact", "user", 4)
        await store.add("Same fact", "user", 3)
        await store.add("Different fact", "project", 4)
        consolidator = MemoryConsolidator(store)
        report = await consolidator.consolidate()
        assert report.facts_deleted >= 1
        working = await store.get_all_working()
        assert len(working) == 2

    @pytest.mark.asyncio
    async def test_records_consolidation_time(self, store, tmp_path):
        consolidator = MemoryConsolidator(store)
        await consolidator.consolidate()
        last = await store.get_meta("last_consolidation")
        assert last is not None


class TestShouldConsolidate:
    @pytest.mark.asyncio
    async def test_first_time(self, store, tmp_path):
        consolidator = MemoryConsolidator(store)
        assert await consolidator.should_consolidate() is True

    @pytest.mark.asyncio
    async def test_after_consolidation(self, store, tmp_path):
        consolidator = MemoryConsolidator(store)
        await consolidator.consolidate()
        assert await consolidator.should_consolidate() is False
