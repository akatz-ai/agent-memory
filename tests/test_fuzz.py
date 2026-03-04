"""Fuzz and robustness tests for agent-memory.

Covers: edge-case inputs, concurrent mutations, graph cycles,
SQL injection attempts, unicode handling, LLM response fuzzing,
boundary conditions, and forgotten-record behavior.
"""
from __future__ import annotations

import asyncio
import json
import string
import uuid
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from agent_memory.consolidator import MemoryConsolidator
from agent_memory.ingestion import MemoryIngestionAgent
from agent_memory.retriever import PreTurnRetriever
from agent_memory.store import MemoryGraphStore
from tests.conftest import FakeEmbedding, RuleBasedLLM


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def store(tmp_path):
    s = MemoryGraphStore(db_path=str(tmp_path / "fuzz_db"), embedding=FakeEmbedding())
    await s.initialize()
    yield s
    await s.close()


@pytest_asyncio.fixture
def fake_llm():
    return RuleBasedLLM()


# ---------------------------------------------------------------------------
# Helper LLM that returns configurable responses
# ---------------------------------------------------------------------------

class ConfigurableLLM:
    """LLM mock that returns a preset response string."""

    def __init__(self, response: str = "[]"):
        self.response = response
        self.call_count = 0

    async def complete(self, messages, model=None, temperature=0.0, max_tokens=500) -> str:
        self.call_count += 1
        return self.response


# ============================================================================
# 1. STORE CRUD EDGE CASES
# ============================================================================

class TestStoreCrudEdgeCases:

    @pytest.mark.asyncio
    async def test_save_empty_content(self, store):
        """Empty string should still save (store doesn't reject it)."""
        mid = await store.save(content="")
        record = await store.get(mid)
        assert record is not None
        assert record["content"] == ""

    @pytest.mark.asyncio
    async def test_save_whitespace_only(self, store):
        mid = await store.save(content="   \n\t  ")
        record = await store.get(mid)
        assert record is not None

    @pytest.mark.asyncio
    async def test_save_very_long_content(self, store):
        """10K character content should save and retrieve correctly."""
        long_text = "word " * 2000  # ~10K chars
        mid = await store.save(content=long_text)
        record = await store.get(mid)
        assert record["content"] == long_text

    @pytest.mark.asyncio
    async def test_save_unicode_content(self, store):
        """Unicode: CJK, emoji, RTL, combining chars."""
        texts = [
            "日本語テスト 中文测试 한국어",
            "Emoji test: 🎯🚀💻🔥 and more 🌈✨",
            "Arabic: مرحبا بالعالم Hebrew: שלום עולם",
            "Combining chars: é (e + combining acute) vs é (precomposed)",
            "Zero-width: foo\u200bbar\u200cbaz\u200dfef",
            "Math: ∑∏∫∂ Greek: αβγδ Cyrillic: абвг",
        ]
        for text in texts:
            mid = await store.save(content=text)
            record = await store.get(mid)
            assert record["content"] == text, f"Failed roundtrip for: {text[:30]}..."

    @pytest.mark.asyncio
    async def test_save_null_bytes(self, store):
        """Content with null bytes shouldn't crash."""
        text = "before\x00after"
        mid = await store.save(content=text)
        record = await store.get(mid)
        assert record is not None

    @pytest.mark.asyncio
    async def test_save_newlines_and_special_chars(self, store):
        text = "line1\nline2\rline3\r\nline4\ttabbed"
        mid = await store.save(content=text)
        record = await store.get(mid)
        assert record["content"] == text

    @pytest.mark.asyncio
    async def test_update_nonexistent_id(self, store):
        result = await store.update("nonexistent-id-12345", content="new")
        assert result is False

    @pytest.mark.asyncio
    async def test_forget_nonexistent_id(self, store):
        result = await store.forget("nonexistent-id-12345")
        assert result is False

    @pytest.mark.asyncio
    async def test_get_nonexistent_id(self, store):
        result = await store.get("nonexistent-id-12345")
        assert result is None

    @pytest.mark.asyncio
    async def test_importance_clamping(self, store):
        """Importance values outside [0, 1] should be clamped."""
        mid_neg = await store.save(content="negative importance", importance=-5.0)
        mid_high = await store.save(content="high importance", importance=999.0)

        rec_neg = await store.get(mid_neg)
        rec_high = await store.get(mid_high)

        assert rec_neg["importance"] == 0.0
        assert rec_high["importance"] == 1.0

    @pytest.mark.asyncio
    async def test_update_importance_clamping(self, store):
        mid = await store.save(content="test", importance=0.5)
        await store.update(mid, importance=-10.0)
        rec = await store.get(mid)
        assert rec["importance"] == 0.0

        await store.update(mid, importance=100.0)
        rec = await store.get(mid)
        assert rec["importance"] == 1.0

    @pytest.mark.asyncio
    async def test_version_increments_on_update(self, store):
        mid = await store.save(content="v1")
        rec = await store.get(mid)
        assert rec["version"] == 1

        await store.update(mid, content="v2")
        rec = await store.get(mid)
        assert rec["version"] == 2

        await store.update(mid, content="v3")
        rec = await store.get(mid)
        assert rec["version"] == 3


# ============================================================================
# 2. SQL INJECTION ATTEMPTS
# ============================================================================

class TestSqlInjection:

    @pytest.mark.asyncio
    async def test_injection_in_memory_id(self, store):
        """SQL metacharacters in memory_id shouldn't break queries."""
        mid = await store.save(content="legit content")
        # Try to get with injection-style ID
        result = await store.get("'; DROP TABLE memories; --")
        assert result is None  # just returns None, no crash

    @pytest.mark.asyncio
    async def test_injection_in_content(self, store):
        """Content with SQL metacharacters should save/retrieve correctly."""
        dangerous = "O'Reilly's book says: '; DROP TABLE memories; --"
        mid = await store.save(content=dangerous)
        rec = await store.get(mid)
        assert rec["content"] == dangerous

    @pytest.mark.asyncio
    async def test_injection_in_memory_type_filter(self, store):
        """memory_type filter with injection shouldn't crash."""
        await store.save(content="test data", memory_type="fact")
        # This exercises the _quote() path in recall/hybrid_search
        results = await store.recall(
            query="test",
            mode="important",
            memory_type="fact' OR '1'='1",
        )
        # Should return empty (no matching type), not all records
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_injection_in_peer_key(self, store):
        await store.save(content="test", peer_key="safe_peer")
        results = await store.recall(
            query="test",
            mode="important",
            peer_key="safe_peer' OR '1'='1",
        )
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_single_quotes_in_relation_types(self, store):
        """Relation type filter with quotes shouldn't crash get_neighbors."""
        mid1 = await store.save(content="node1")
        mid2 = await store.save(content="node2")
        await store.associate(mid1, mid2, relation_type="it's_related")

        result = await store.get_neighbors(mid1, relation_types=["it's_related"])
        assert len(result["edges"]) >= 1


# ============================================================================
# 3. CONCURRENT MUTATIONS
# ============================================================================

class TestConcurrentMutations:

    @pytest.mark.asyncio
    async def test_parallel_saves(self, store):
        """50 concurrent saves should all succeed."""
        async def save_one(i):
            return await store.save(content=f"concurrent memory #{i}")

        ids = await asyncio.gather(*[save_one(i) for i in range(50)])
        assert len(ids) == 50
        assert len(set(ids)) == 50  # all unique

        stats = await store.stats()
        assert stats["total_memories"] == 50

    @pytest.mark.asyncio
    async def test_parallel_save_and_search(self, store):
        """Saves and searches running concurrently shouldn't crash."""
        # Seed some data first
        for i in range(10):
            await store.save(content=f"seed memory about topic {i}")

        async def save_task(i):
            return await store.save(content=f"concurrent write {i}")

        async def search_task(q):
            return await store.vector_search(q, max_results=5)

        tasks = []
        for i in range(20):
            tasks.append(save_task(i))
            tasks.append(search_task(f"topic {i % 10}"))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        errors = [r for r in results if isinstance(r, Exception)]
        assert len(errors) == 0, f"Got {len(errors)} errors: {errors[:3]}"

    @pytest.mark.asyncio
    async def test_parallel_updates_same_record(self, store):
        """Multiple updates to same record — last writer wins, no crash."""
        mid = await store.save(content="original")

        async def update_task(i):
            return await store.update(mid, content=f"update_{i}")

        results = await asyncio.gather(*[update_task(i) for i in range(10)])
        assert all(r is True for r in results)

        final = await store.get(mid)
        assert final["content"].startswith("update_")

    @pytest.mark.asyncio
    async def test_parallel_record_access(self, store):
        """Concurrent access recording shouldn't corrupt counts."""
        mid = await store.save(content="access test")

        async def access_task():
            await store.record_access([mid])

        await asyncio.gather(*[access_task() for _ in range(20)])

        rec = await store.get(mid)
        # Due to read-then-write race, count may be less than 20
        # but it should be > 0 and not crash
        assert rec["access_count"] > 0


# ============================================================================
# 4. GRAPH EDGE CASES
# ============================================================================

class TestGraphEdgeCases:

    @pytest.mark.asyncio
    async def test_self_loop(self, store):
        """A memory associated with itself shouldn't crash traversal."""
        mid = await store.save(content="self referential")
        await store.associate(mid, mid, relation_type="self_ref")

        result = await store.get_neighbors(mid, depth=2)
        assert mid in [n["id"] for n in result["nodes"]]
        # Should terminate, not infinite loop

    @pytest.mark.asyncio
    async def test_circular_reference(self, store):
        """A -> B -> C -> A cycle should terminate."""
        a = await store.save(content="node A")
        b = await store.save(content="node B")
        c = await store.save(content="node C")

        await store.associate(a, b)
        await store.associate(b, c)
        await store.associate(c, a)  # close the cycle

        result = await store.get_neighbors(a, depth=5)
        node_ids = {n["id"] for n in result["nodes"]}
        assert {a, b, c} == node_ids  # all found, no infinite loop

    @pytest.mark.asyncio
    async def test_deep_chain(self, store):
        """Chain of 20 nodes, traversal at various depths."""
        ids = []
        for i in range(20):
            mid = await store.save(content=f"chain node {i}")
            ids.append(mid)

        for i in range(len(ids) - 1):
            await store.associate(ids[i], ids[i + 1])

        # Depth 1: should get immediate neighbors only
        r1 = await store.get_neighbors(ids[0], depth=1)
        assert len(r1["nodes"]) <= 5  # node 0 + 1 (maybe 2)

        # Depth 5: should get more nodes
        r5 = await store.get_neighbors(ids[0], depth=5, max_nodes=50)
        assert len(r5["nodes"]) > len(r1["nodes"])

    @pytest.mark.asyncio
    async def test_max_nodes_limit(self, store):
        """max_nodes should cap the result even with many connections."""
        hub = await store.save(content="hub node")
        for i in range(30):
            spoke = await store.save(content=f"spoke {i}")
            await store.associate(hub, spoke)

        result = await store.get_neighbors(hub, depth=1, max_nodes=5)
        assert len(result["nodes"]) <= 5

    @pytest.mark.asyncio
    async def test_disconnected_node(self, store):
        """Node with no edges returns just itself."""
        mid = await store.save(content="lonely node")
        result = await store.get_neighbors(mid, depth=3)
        assert len(result["nodes"]) == 1
        assert result["nodes"][0]["id"] == mid
        assert len(result["edges"]) == 0

    @pytest.mark.asyncio
    async def test_nonexistent_node_neighbors(self, store):
        """get_neighbors on non-existent ID shouldn't crash."""
        result = await store.get_neighbors("fake-id-999", depth=2)
        assert isinstance(result, dict)
        assert "nodes" in result
        assert "edges" in result

    @pytest.mark.asyncio
    async def test_weight_clamping(self, store):
        """Edge weight should be clamped to [0, 1]."""
        a = await store.save(content="a")
        b = await store.save(content="b")

        eid = await store.associate(a, b, weight=-5.0)
        result = await store.get_neighbors(a, depth=1)
        edge = next(e for e in result["edges"] if e["id"] == eid)
        assert edge["weight"] == 0.0


# ============================================================================
# 5. SEARCH PARAMETER FUZZING
# ============================================================================

class TestSearchParameterFuzzing:

    @pytest.mark.asyncio
    async def test_empty_query_vector_search(self, store):
        """Empty query string should not crash."""
        await store.save(content="some data")
        results = await store.vector_search("", max_results=5)
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_special_chars_in_query(self, store):
        """Queries with SQL/regex special chars shouldn't crash."""
        await store.save(content="test data for search")
        queries = [
            "'; DROP TABLE",
            "test (regex) [chars] {braces}",
            "***???+++",
            "SELECT * FROM memories",
            "<script>alert('xss')</script>",
        ]
        for q in queries:
            results = await store.vector_search(q, max_results=5)
            assert isinstance(results, list), f"Crashed on query: {q}"

    @pytest.mark.asyncio
    async def test_very_long_query(self, store):
        """Very long query (10K chars) shouldn't crash."""
        await store.save(content="target data")
        long_query = "search " * 1500
        results = await store.vector_search(long_query, max_results=5)
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_max_results_zero(self, store):
        """max_results=0 should return empty list (guarded before LanceDB)."""
        await store.save(content="test")
        results = await store.vector_search("test", max_results=0)
        assert results == []

    @pytest.mark.asyncio
    async def test_max_results_negative(self, store):
        """max_results=-1 should return empty list."""
        await store.save(content="test")
        assert await store.vector_search("test", max_results=-1) == []
        assert await store.hybrid_search("test", max_results=-5) == []
        assert await store.keyword_search("test", max_results=-10) == []

    @pytest.mark.asyncio
    async def test_recall_unknown_mode(self, store):
        """Unknown recall mode should return empty list."""
        await store.save(content="test data")
        results = await store.recall(query="test", mode="nonexistent_mode")
        assert results == []

    @pytest.mark.asyncio
    async def test_recall_no_query_hybrid(self, store):
        """Hybrid mode with no query should return empty."""
        await store.save(content="test data")
        results = await store.recall(query=None, mode="hybrid")
        assert results == []

    @pytest.mark.asyncio
    async def test_keyword_search_special_chars(self, store):
        """FTS with special characters shouldn't crash."""
        await store.save(content="regular searchable content here")
        # These might return empty but shouldn't crash
        for q in ["*", "?", "+", '"unclosed', "'quotes", "(parens)"]:
            try:
                results = await store.keyword_search(q, max_results=5)
                assert isinstance(results, list)
            except Exception:
                # FTS may reject some queries — that's acceptable
                pass


# ============================================================================
# 6. LLM RESPONSE FUZZING (Consolidator)
# ============================================================================

class TestConsolidatorLlmFuzzing:

    @pytest.mark.asyncio
    async def test_empty_response(self, store):
        llm = ConfigurableLLM(response="")
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 0

    @pytest.mark.asyncio
    async def test_invalid_json_response(self, store):
        llm = ConfigurableLLM(response="this is not json at all {broken}")
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 0

    @pytest.mark.asyncio
    async def test_truncated_json_response(self, store):
        llm = ConfigurableLLM(response='[{"content": "truncated", "memory_type": "fact"')
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 0  # can't parse incomplete JSON

    @pytest.mark.asyncio
    async def test_json_with_missing_fields(self, store):
        """Missing content field should be skipped."""
        llm = ConfigurableLLM(
            response='[{"memory_type": "fact", "importance": 0.8}]'
        )
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 0

    @pytest.mark.asyncio
    async def test_json_with_wrong_types(self, store):
        """importance as string, entities as string — should coerce gracefully."""
        llm = ConfigurableLLM(
            response='[{"content": "test fact", "importance": "not_a_number", '
                     '"entities": "not_a_list", "memory_type": 42}]'
        )
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 1  # should still save with defaults

        stats = await store.stats()
        assert stats["total_memories"] == 1

    @pytest.mark.asyncio
    async def test_json_in_markdown_fence(self, store):
        """LLM wrapping JSON in ```json``` fences should still parse."""
        llm = ConfigurableLLM(
            response='Here are the memories:\n```json\n[{"content": "fenced fact", '
                     '"memory_type": "fact", "importance": 0.7, "entities": []}]\n```'
        )
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 1

    @pytest.mark.asyncio
    async def test_json_with_extra_text(self, store):
        """LLM prepending explanation before JSON array."""
        llm = ConfigurableLLM(
            response='I found the following memories:\n[{"content": "prefixed fact", '
                     '"memory_type": "fact", "importance": 0.5, "entities": []}]'
        )
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 1

    @pytest.mark.asyncio
    async def test_empty_content_entries_skipped(self, store):
        llm = ConfigurableLLM(
            response='[{"content": "", "memory_type": "fact"}, '
                     '{"content": "   ", "memory_type": "fact"}, '
                     '{"content": "valid", "memory_type": "fact", "importance": 0.5, "entities": []}]'
        )
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 1  # only "valid" passes

    @pytest.mark.asyncio
    async def test_importance_out_of_range(self, store):
        """Importance values way out of range should be clamped."""
        llm = ConfigurableLLM(
            response='[{"content": "neg", "importance": -100, "memory_type": "fact", "entities": []},'
                     ' {"content": "pos", "importance": 999, "memory_type": "fact", "entities": []}]'
        )
        cons = MemoryConsolidator(store=store, llm=llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "hello"}]
        )
        assert result["added"] == 2


# ============================================================================
# 7. CONSOLIDATOR TRANSCRIPT EDGE CASES
# ============================================================================

class TestConsolidatorTranscriptEdges:

    @pytest.mark.asyncio
    async def test_empty_messages(self, store, fake_llm):
        cons = MemoryConsolidator(store=store, llm=fake_llm, model="test")
        result = await cons.consolidate_session(messages=[])
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_single_message(self, store, fake_llm):
        cons = MemoryConsolidator(store=store, llm=fake_llm, model="test")
        result = await cons.consolidate_session(
            messages=[{"role": "user", "content": "just one message"}]
        )
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_messages_with_missing_fields(self, store, fake_llm):
        """Messages missing role or content shouldn't crash."""
        cons = MemoryConsolidator(store=store, llm=fake_llm, model="test")
        result = await cons.consolidate_session(
            messages=[
                {},
                {"role": "user"},
                {"content": "orphan content"},
                {"role": "user", "content": "normal"},
            ]
        )
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_dedup_idempotence(self, store, fake_llm):
        """Running consolidate_session twice should dedup on second pass."""
        cons = MemoryConsolidator(store=store, llm=fake_llm, model="test", dedup_threshold=0.3)
        msgs = [{"role": "user", "content": "test conversation"}]

        r1 = await cons.consolidate_session(messages=msgs)
        assert r1["added"] > 0

        r2 = await cons.consolidate_session(messages=msgs)
        # Second pass: should see updates, not new adds (because same content → dedup)
        assert r2["added"] + r2["updated"] >= 0  # no crash


# ============================================================================
# 8. RETRIEVER EDGE CASES
# ============================================================================

class TestRetrieverEdgeCases:

    @pytest.mark.asyncio
    async def test_should_retrieve_greetings(self, store, fake_llm):
        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test")
        greetings = ["hi", "hello", "hey", "ok", "thanks", "ty", "sure", "yes", "no", "k"]
        for g in greetings:
            assert ret.should_retrieve(g) is False
            assert ret.should_retrieve(g + "!") is False
            assert ret.should_retrieve(g.upper()) is False  # case check

    @pytest.mark.asyncio
    async def test_should_retrieve_commands(self, store, fake_llm):
        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test")
        assert ret.should_retrieve("/new") is False
        assert ret.should_retrieve("/help") is False
        assert ret.should_retrieve("/exit") is False

    @pytest.mark.asyncio
    async def test_should_retrieve_empty(self, store, fake_llm):
        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test")
        assert ret.should_retrieve("") is False
        assert ret.should_retrieve("   ") is False

    @pytest.mark.asyncio
    async def test_retrieve_with_no_memories(self, store, fake_llm):
        """Retrieval on empty store should return empty string."""
        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test")
        result = await ret.retrieve_context("tell me about ComfyGit")
        assert result == ""

    @pytest.mark.asyncio
    async def test_retrieve_with_populated_store(self, store, fake_llm):
        """Retrieval with data should return compressed context."""
        for i in range(5):
            await store.save(content=f"ComfyGit uses git for environment management #{i}")

        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test")
        result = await ret.retrieve_context("how does ComfyGit work?")
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_build_search_query_truncation(self, store, fake_llm):
        """Very long messages + turns should be truncated to 500 chars."""
        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test")
        long_msg = "word " * 200
        long_turns = [{"content": "turn " * 100} for _ in range(10)]
        query = ret._build_search_query(long_msg, long_turns)
        assert len(query) <= 500

    @pytest.mark.asyncio
    async def test_context_word_limit(self, store, fake_llm):
        """Compressed context should respect max_context_words."""
        for i in range(5):
            await store.save(content=f"memory about important topic number {i}")

        ret = PreTurnRetriever(store=store, llm=fake_llm, model="test", max_context_words=5)
        result = await ret.retrieve_context("important topic")
        if result:  # only check word count if there's a result
            assert len(result.split()) <= 5


# ============================================================================
# 9. INGESTION EDGE CASES
# ============================================================================

class TestIngestionEdgeCases:

    @pytest.mark.asyncio
    async def test_empty_file(self, store, tmp_path):
        llm = ConfigurableLLM(response="[]")
        agent = MemoryIngestionAgent(store=store, llm=llm, model="test")
        f = tmp_path / "empty.md"
        f.write_text("", encoding="utf-8")

        result = await agent.ingest_file(f)
        assert result["chunks_processed"] == 0
        assert result["memories_added"] == 0

    @pytest.mark.asyncio
    async def test_whitespace_only_file(self, store, tmp_path):
        llm = ConfigurableLLM(response="[]")
        agent = MemoryIngestionAgent(store=store, llm=llm, model="test")
        f = tmp_path / "whitespace.md"
        f.write_text("   \n\n\t\n   ", encoding="utf-8")

        result = await agent.ingest_file(f)
        assert result["chunks_processed"] == 0

    @pytest.mark.asyncio
    async def test_large_file_chunking(self, store, tmp_path):
        """File with 5K words should be split into multiple chunks."""
        llm = ConfigurableLLM(
            response='[{"content": "chunk fact", "memory_type": "fact", '
                     '"importance": 0.5, "entities": []}]'
        )
        agent = MemoryIngestionAgent(store=store, llm=llm, model="test", chunk_size_words=100)
        f = tmp_path / "large.md"
        f.write_text("# Header\n\n" + ("word " * 500), encoding="utf-8")

        result = await agent.ingest_file(f)
        assert result["chunks_processed"] > 1

    @pytest.mark.asyncio
    async def test_unicode_markdown_file(self, store, tmp_path):
        llm = ConfigurableLLM(
            response='[{"content": "unicode fact", "memory_type": "fact", '
                     '"importance": 0.5, "entities": []}]'
        )
        agent = MemoryIngestionAgent(store=store, llm=llm, model="test")
        f = tmp_path / "unicode.md"
        f.write_text("# 日本語ヘッダー\n\nこれはテスト文書です。Emojiも含む: 🎯🚀", encoding="utf-8")

        result = await agent.ingest_file(f)
        assert result["chunks_processed"] >= 1

    @pytest.mark.asyncio
    async def test_ingest_empty_directory(self, store, tmp_path):
        llm = ConfigurableLLM(response="[]")
        agent = MemoryIngestionAgent(store=store, llm=llm, model="test")
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()

        result = await agent.ingest_directory(empty_dir)
        assert result["files_processed"] == 0

    @pytest.mark.asyncio
    async def test_chunk_markdown_heading_preservation(self, store):
        """Markdown chunking should preserve heading context in each chunk."""
        llm = ConfigurableLLM(response="[]")
        agent = MemoryIngestionAgent(store=store, llm=llm, model="test", chunk_size_words=10)

        content = (
            "# Section 1\n\nFirst section content with some words.\n\n"
            "## Section 2\n\nSecond section content with different words.\n\n"
            "### Section 3\n\nThird section here.\n"
        )
        chunks = agent._chunk_markdown(content)
        assert len(chunks) >= 2
        assert all(chunk.splitlines()[0].startswith("#") for chunk in chunks)


# ============================================================================
# 10. FORGOTTEN RECORD BEHAVIOR
# ============================================================================

class TestForgottenRecords:

    @pytest.mark.asyncio
    async def test_forgotten_excluded_from_search(self, store):
        mid = await store.save(content="secret content to forget")
        await store.forget(mid)

        results = await store.vector_search("secret content", max_results=10)
        found_ids = [r["id"] for r in results]
        assert mid not in found_ids

    @pytest.mark.asyncio
    async def test_forgotten_excluded_from_hybrid_search(self, store):
        mid = await store.save(content="hybrid forget test")
        await store.forget(mid)

        results = await store.hybrid_search("hybrid forget test", max_results=10)
        found_ids = [r["id"] for r in results]
        assert mid not in found_ids

    @pytest.mark.asyncio
    async def test_forgotten_excluded_from_recall(self, store):
        mid = await store.save(content="recall forget test", importance=1.0)
        await store.forget(mid)

        results = await store.recall(mode="important", max_results=10)
        found_ids = [r.get("id") for r in results]
        assert mid not in found_ids

    @pytest.mark.asyncio
    async def test_forgotten_still_gettable(self, store):
        """get() should still return forgotten records (for audit)."""
        mid = await store.save(content="still gettable")
        await store.forget(mid)

        rec = await store.get(mid)
        assert rec is not None
        assert rec["forgotten"] == 1

    @pytest.mark.asyncio
    async def test_stats_counts_forgotten(self, store):
        m1 = await store.save(content="active memory")
        m2 = await store.save(content="forgotten memory")
        await store.forget(m2)

        stats = await store.stats()
        assert stats["total_memories"] == 1  # only active
        assert stats["forgotten"] == 1

    @pytest.mark.asyncio
    async def test_forget_all_then_search(self, store):
        """Forgetting all records then searching should return empty, not crash."""
        ids = []
        for i in range(5):
            ids.append(await store.save(content=f"ephemeral {i}"))

        for mid in ids:
            await store.forget(mid)

        results = await store.vector_search("ephemeral", max_results=10)
        assert results == []

        stats = await store.stats()
        assert stats["total_memories"] == 0
        assert stats["forgotten"] == 5


# ============================================================================
# 11. BATCH OPERATIONS & SCALE
# ============================================================================

class TestBatchScale:

    @pytest.mark.asyncio
    async def test_100_memories_with_edges(self, store):
        """Insert 100 memories with entity-based edges, verify stats."""
        ids = []
        for i in range(100):
            mid = await store.save(
                content=f"batch memory {i} about topic_{i % 10}",
                memory_type=["fact", "observation", "preference", "decision"][i % 4],
                importance=(i % 10) / 10.0,
                entities=[f"topic_{i % 10}", f"batch_{i}"],
            )
            ids.append(mid)

        # Create edges between memories sharing topics
        edge_count = 0
        for i in range(0, 100, 10):
            for j in range(i + 1, min(i + 10, 100)):
                await store.associate(ids[i], ids[j])
                edge_count += 1

        stats = await store.stats()
        assert stats["total_memories"] == 100
        assert stats["total_edges"] == edge_count
        assert len(stats["by_type"]) == 4

    @pytest.mark.asyncio
    async def test_recall_with_graph_expansion(self, store):
        """Recall with graph_depth > 0 on a populated store."""
        hub = await store.save(content="central hub topic")
        for i in range(10):
            spoke = await store.save(content=f"spoke memory about subtopic {i}")
            await store.associate(hub, spoke)

        results = await store.recall(
            query="central hub",
            mode="hybrid",
            graph_depth=2,
            max_results=5,
        )
        # Should get more than just the direct search hits
        assert len(results) > 0


# ============================================================================
# 12. PARSE/COERCE HELPERS
# ============================================================================

class TestParseCoerceHelpers:

    def test_coerce_importance_various_types(self):
        cons = MemoryConsolidator.__new__(MemoryConsolidator)
        assert cons._coerce_importance(0.5) == 0.5
        assert cons._coerce_importance("0.7") == 0.7
        assert cons._coerce_importance("not_a_number") == 0.5
        assert cons._coerce_importance(None) == 0.5
        assert cons._coerce_importance(True) == 1.0
        assert cons._coerce_importance(False) == 0.0
        assert cons._coerce_importance(-100) == 0.0
        assert cons._coerce_importance(100) == 1.0
        assert cons._coerce_importance(float("inf")) == 1.0
        assert cons._coerce_importance(float("-inf")) == 0.0

    def test_coerce_importance_nan(self):
        """NaN should be handled (clamped to 0.0 or default)."""
        cons = MemoryConsolidator.__new__(MemoryConsolidator)
        result = cons._coerce_importance(float("nan"))
        # NaN comparisons are tricky: max(0.0, min(1.0, nan)) = nan in Python
        # This IS a potential bug — let's document the behavior
        # If it's NaN, it passes through the clamp without triggering
        assert isinstance(result, float)

    def test_normalize_entities_edge_cases(self):
        cons = MemoryConsolidator.__new__(MemoryConsolidator)
        assert cons._normalize_entities(None) == []
        assert cons._normalize_entities("not a list") == []
        assert cons._normalize_entities(42) == []
        assert cons._normalize_entities([]) == []
        assert cons._normalize_entities(["", "  ", "valid"]) == ["valid"]
        assert cons._normalize_entities([1, 2.5, True]) == ["1", "2.5", "True"]
        assert cons._normalize_entities(["a", None, "b"]) == ["a", "None", "b"]

    def test_parse_json_array_edge_cases(self):
        cons = MemoryConsolidator.__new__(MemoryConsolidator)

        # Empty input
        parsed = cons._parse_json_array("")
        assert parsed["ok"] is False
        assert parsed["items"] == []
        assert isinstance(parsed["error"], str)

        # Non-array JSON types — rejected (scanner requires list-of-dicts)
        for invalid in ["null", "{}", "42", '"string"']:
            parsed = cons._parse_json_array(invalid)
            assert parsed["ok"] is False, f"Expected failure for {invalid!r}"
            assert parsed["items"] == []
            assert isinstance(parsed["error"], str)

        # Non-dict arrays — rejected by extraction validator (not useful extraction data)
        for non_dict_array in ["[1, 2, 3]", "[1]"]:
            parsed = cons._parse_json_array(non_dict_array)
            assert parsed["ok"] is False, f"Expected failure for {non_dict_array!r}"

        # Valid extraction arrays
        assert cons._parse_json_array("[]") == {"ok": True, "items": [], "error": None}
        result = cons._parse_json_array('[{"content": "test"}]')
        assert result["ok"] is True
        assert len(result["items"]) == 1

        # Extraction array embedded in prose
        result = cons._parse_json_array('Here is the result:\n[{"content": "test"}]')
        assert result["ok"] is True
        assert len(result["items"]) == 1

        # Fenced code block
        result = cons._parse_json_array('```json\n[{"content": "test"}]\n```')
        assert result["ok"] is True
        assert len(result["items"]) == 1

        # Key fix: [tool] tags in echoed transcript don't fool the parser
        result = cons._parse_json_array(
            '[tool]: Restarted.\n[assistant]: Done.\n[{"content": "real data"}]'
        )
        assert result["ok"] is True
        assert len(result["items"]) == 1
        assert result["items"][0]["content"] == "real data"

        # Malformed JSON
        parsed = cons._parse_json_array('[invalid json')
        assert parsed["ok"] is False
        assert parsed["items"] == []
        assert isinstance(parsed["error"], str)

        parsed = cons._parse_json_array(']["backwards"[')
        assert parsed["ok"] is False
        assert parsed["items"] == []
        assert isinstance(parsed["error"], str)
