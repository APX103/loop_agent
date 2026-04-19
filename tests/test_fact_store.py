"""Tests for FactStore (Layer 1+4 fragmented memories)."""

import pytest

from harness.memory.fact_store import FactStore, Fact


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def store(db_path):
    s = FactStore(db_path)
    s._create_tables()
    yield s
    s.close()


class TestFactStoreCRUD:
    @pytest.mark.asyncio
    async def test_add_and_get(self, store):
        fid = await store.add("User prefers Python", "user", 4)
        fact = await store.get(fid)
        assert fact is not None
        assert fact.content == "User prefers Python"
        assert fact.category == "user"
        assert fact.importance == 4
        assert fact.layer == "working"
        assert fact.access_count == 0

    @pytest.mark.asyncio
    async def test_add_defaults(self, store):
        fid = await store.add("Some fact")
        fact = await store.get(fid)
        assert fact.category == "general"
        assert fact.importance == 3
        assert fact.layer == "working"

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, store):
        assert await store.get(9999) is None

    @pytest.mark.asyncio
    async def test_update_content(self, store):
        fid = await store.add("Old content", "project", 3)
        await store.update(fid, content="New content")
        fact = await store.get(fid)
        assert fact.content == "New content"

    @pytest.mark.asyncio
    async def test_update_importance(self, store):
        fid = await store.add("Some fact", "general", 2)
        await store.update(fid, importance=5)
        fact = await store.get(fid)
        assert fact.importance == 5

    @pytest.mark.asyncio
    async def test_update_layer(self, store):
        fid = await store.add("Old fact", "general", 1)
        await store.update(fid, layer="archival")
        fact = await store.get(fid)
        assert fact.layer == "archival"

    @pytest.mark.asyncio
    async def test_update_no_changes(self, store):
        fid = await store.add("content")
        result = await store.update(fid)
        assert result is False

    @pytest.mark.asyncio
    async def test_delete(self, store):
        fid = await store.add("To be deleted")
        assert await store.delete(fid) is True
        assert await store.get(fid) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, store):
        assert await store.delete(9999) is False

    @pytest.mark.asyncio
    async def test_get_by_content(self, store):
        fid = await store.add("Exact match content", "user", 4)
        fact = await store.get_by_content("Exact match content")
        assert fact is not None
        assert fact.id == fid

    @pytest.mark.asyncio
    async def test_get_by_content_not_found(self, store):
        assert await store.get_by_content("nonexistent") is None


class TestFactStoreMerge:
    @pytest.mark.asyncio
    async def test_merge(self, store):
        fid1 = await store.add("Fact A", "project", 3)
        fid2 = await store.add("Fact B", "project", 4)
        result = await store.merge(fid1, fid2)
        assert result is True
        merged = await store.get(fid2)
        assert "Fact A" in merged.content
        assert "Fact B" in merged.content
        assert merged.importance == 4
        assert await store.get(fid1) is None

    @pytest.mark.asyncio
    async def test_merge_nonexistent(self, store):
        fid = await store.add("exists", "general", 3)
        result = await store.merge(fid, 9999)
        assert result is False

    @pytest.mark.asyncio
    async def test_merge_missing_source(self, store):
        result = await store.merge(9999, 9998)
        assert result is False


class TestFactStoreSearch:
    @pytest.mark.asyncio
    async def test_fts_search(self, store):
        await store.add("User prefers Python for scripting", "user", 4)
        await store.add("Project uses Rust for performance", "project", 3)
        await store.add("User dislikes Java", "user", 2)
        results = await store.search("Python")
        assert len(results) >= 1
        assert any("Python" in f.content for f in results)

    @pytest.mark.asyncio
    async def test_search_with_layer_filter(self, store):
        fid = await store.add("Working fact", "general", 3, layer="working")
        await store.add("Archived fact", "general", 3, layer="archival")
        results = await store.search("fact", layer="working")
        assert all(f.layer == "working" for f in results)

    @pytest.mark.asyncio
    async def test_search_no_results(self, store):
        await store.add("Unrelated content", "general", 3)
        results = await store.search("xyznonexistent")
        assert results == []


class TestFactStoreTopFacts:
    @pytest.mark.asyncio
    async def test_get_top_facts_ordered_by_importance(self, store):
        await store.add("Low priority", "general", 1)
        await store.add("Medium priority", "general", 3)
        await store.add("High priority", "user", 5)
        await store.add("Another high", "project", 4)
        top = await store.get_top_facts(limit=10)
        assert top[0].importance == 5
        assert top[1].importance == 4
        assert top[2].importance == 3

    @pytest.mark.asyncio
    async def test_get_top_facts_with_limit(self, store):
        for i in range(10):
            await store.add(f"Fact {i}", "general", i % 5 + 1)
        top = await store.get_top_facts(limit=3)
        assert len(top) == 3

    @pytest.mark.asyncio
    async def test_get_top_facts_by_category(self, store):
        await store.add("User fact", "user", 5)
        await store.add("Project fact", "project", 4)
        top = await store.get_top_facts(limit=10, category="user")
        assert all(f.category == "user" for f in top)
        assert len(top) == 1

    @pytest.mark.asyncio
    async def test_top_facts_updates_access_count(self, store):
        fid = await store.add("Important fact", "user", 5)
        await store.get_top_facts(limit=10)
        fact = await store.get(fid)
        assert fact.access_count == 1

    @pytest.mark.asyncio
    async def test_archival_facts_excluded(self, store):
        await store.add("Working", "general", 3, layer="working")
        await store.add("Archived", "general", 5, layer="archival")
        top = await store.get_top_facts(limit=10)
        assert all(f.layer == "working" for f in top)
        assert len(top) == 1


class TestFactStoreDemotePromote:
    @pytest.mark.asyncio
    async def test_demote_to_archival(self, store):
        await store.add("Trivial", "general", 1)
        await store.add("Low", "general", 2)
        await store.add("Medium", "general", 3)
        count = await store.demote_to_archival(importance_threshold=2)
        assert count == 2
        working = await store.get_all_working()
        assert all(f.importance > 2 for f in working)

    @pytest.mark.asyncio
    async def test_promote_to_working(self, store):
        fid1 = await store.add("Old fact", "general", 3, layer="archival")
        fid2 = await store.add("Another old", "general", 2, layer="archival")
        count = await store.promote_to_working([fid1, fid2])
        assert count == 2
        f1 = await store.get(fid1)
        assert f1.layer == "working"


class TestFactStoreAccessTracking:
    @pytest.mark.asyncio
    async def test_record_access(self, store):
        fid = await store.add("Accessed fact", "user", 4)
        await store.record_access([fid])
        fact = await store.get(fid)
        assert fact.access_count == 1
        assert fact.last_accessed_at is not None

    @pytest.mark.asyncio
    async def test_record_access_empty(self, store):
        await store.record_access([])  # should not raise


class TestFactStoreMeta:
    @pytest.mark.asyncio
    async def test_set_and_get_meta(self, store):
        await store.set_meta("migration_done", "true")
        assert await store.get_meta("migration_done") == "true"

    @pytest.mark.asyncio
    async def test_get_meta_nonexistent(self, store):
        assert await store.get_meta("nonexistent") is None


class TestFactStoreCount:
    @pytest.mark.asyncio
    async def test_count_working(self, store):
        await store.add("Working 1", "general", 3, layer="working")
        await store.add("Working 2", "general", 3, layer="working")
        await store.add("Archived", "general", 3, layer="archival")
        assert await store.count_working() == 2


class TestFactStoreGetAll:
    @pytest.mark.asyncio
    async def test_get_all_working(self, store):
        await store.add("W1", "general", 3)
        await store.add("W2", "user", 4)
        await store.add("A1", "general", 2, layer="archival")
        working = await store.get_all_working()
        assert len(working) == 2
        assert all(f.layer == "working" for f in working)

    @pytest.mark.asyncio
    async def test_get_all_archival(self, store):
        await store.add("A1", "general", 2, layer="archival")
        await store.add("A2", "general", 1, layer="archival")
        await store.add("W1", "general", 3, layer="working")
        archival = await store.get_all_archival()
        assert len(archival) == 2
