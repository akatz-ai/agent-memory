from __future__ import annotations

import lancedb
import pytest
from lancedb.pydantic import LanceModel, Vector
from pydantic import Field


def test_store_init_rejects_embedding_dimension_mismatch(tmp_path):
    from conftest import FakeEmbedding
    from agent_memory.store import MemoryGraphStore

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        MemoryGraphStore(db_path=str(tmp_path / "db"), embedding=FakeEmbedding(dimensions=384))


@pytest.mark.asyncio
async def test_store_crud_soft_delete_and_stats(store):
    memory_id = await store.save(
        content="Alex prefers running ComfyGit release checks on Fridays.",
        memory_type="preference",
        importance=0.82,
        source="conversation",
        peer_key="slack:123",
        entities=["Alex", "ComfyGit"],
    )

    record = await store.get(memory_id)
    assert record is not None
    assert record["memory_type"] == "preference"
    assert record["forgotten"] == 0

    updated = await store.update(
        memory_id,
        content="Alex prefers running ComfyGit release checks on Thursday afternoons.",
        importance=0.9,
        memory_type="decision",
    )
    assert updated is True

    updated_record = await store.get(memory_id)
    assert updated_record is not None
    assert "Thursday" in updated_record["content"]
    assert updated_record["importance"] == pytest.approx(0.9)
    assert updated_record["memory_type"] == "decision"
    assert updated_record["version"] >= 2

    forgot = await store.forget(memory_id, reason="stale")
    assert forgot is True

    final_record = await store.get(memory_id)
    assert final_record is not None
    assert final_record["forgotten"] == 1

    stats = await store.stats()
    assert stats["total_memories"] == 0
    assert stats["forgotten"] == 1


@pytest.mark.asyncio
async def test_store_search_and_graph_traversal(store):
    release_id = await store.save(
        content="ComfyGit release process requires changelog review and semantic tagging.",
        memory_type="fact",
        importance=0.9,
        entities=["ComfyGit", "release"],
    )
    workflow_id = await store.save(
        content="Codex tmux workflow keeps one pane for tests and one for implementation.",
        memory_type="observation",
        importance=0.7,
        entities=["Codex", "tmux"],
    )
    timezone_id = await store.save(
        content="Alex timezone is PST and meetings start after 10 AM Pacific.",
        memory_type="identity",
        importance=0.95,
        entities=["Alex", "PST"],
    )

    await store.associate(release_id, workflow_id, relation_type="related_to", weight=0.6)
    await store.associate(workflow_id, timezone_id, relation_type="related_to", weight=0.5)

    hybrid = await store.hybrid_search("ComfyGit release process", max_results=5)
    assert hybrid
    assert any("ComfyGit" in row["content"] for row in hybrid)

    keyword = await store.keyword_search("timezone PST", max_results=5)
    assert keyword
    assert any("PST" in row["content"] for row in keyword)

    vector = await store.vector_search("tmux workflow", max_results=5)
    assert vector
    assert any("tmux" in row["content"].lower() for row in vector)

    graph = await store.get_neighbors(release_id, depth=2)
    node_ids = {node["id"] for node in graph["nodes"]}
    assert release_id in node_ids
    assert workflow_id in node_ids
    assert timezone_id in node_ids
    assert len(graph["edges"]) >= 2


@pytest.mark.asyncio
async def test_hybrid_search_scores_and_min_score_filter(store):
    await store.save(
        content="Knowledge base organization uses a vault folder with topic subfolders.",
        memory_type="fact",
        importance=0.9,
    )
    await store.save(
        content="Memory prepend architecture adds prior context before user messages.",
        memory_type="fact",
        importance=0.8,
    )

    scored = await store.hybrid_search("How is the KB organized?", max_results=5, min_score=0.0)
    assert scored
    assert all("similarity_score" in row for row in scored)
    assert all(0.0 <= float(row["similarity_score"]) <= 1.0 for row in scored)

    filtered = await store.hybrid_search("How is the KB organized?", max_results=5, min_score=1.01)
    assert filtered == []


@pytest.mark.asyncio
async def test_store_recall_modes_and_access_tracking(store):
    low_id = await store.save(
        content="Minor detail about a scratch branch.",
        memory_type="observation",
        importance=0.2,
    )
    high_id = await store.save(
        content="Critical decision: use Groq llama-3.3-70b-versatile for consolidation.",
        memory_type="decision",
        importance=0.98,
    )
    mid_id = await store.save(
        content="Alex uses PST and prefers afternoon planning sessions.",
        memory_type="identity",
        importance=0.7,
    )

    important = await store.recall(mode="important", max_results=3, graph_depth=0)
    assert important
    assert important[0]["id"] == high_id

    recent = await store.recall(mode="recent", max_results=2, graph_depth=0)
    assert len(recent) == 2
    assert recent[0]["id"] in {mid_id, high_id, low_id}

    recalled = await store.recall(query="Alex timezone", mode="hybrid", max_results=3)
    assert recalled
    for row in recalled:
        rec = await store.get(row["id"])
        assert rec is not None
        assert rec["access_count"] >= 1
        assert rec["last_accessed_at_ms"] is not None

    stats = await store.stats()
    assert stats["total_memories"] == 3
    assert stats["by_type"]["decision"] == 1


@pytest.mark.asyncio
async def test_store_queries_respect_peer_key_scope(store):
    alpha_id = await store.save(
        content="Alpha peer memory about ComfyGit release checklist.",
        peer_key="peer:alpha",
    )
    beta_id = await store.save(
        content="Beta peer memory about ComfyGit release checklist.",
        peer_key="peer:beta",
    )
    await store.associate(alpha_id, beta_id, relation_type="related_to", weight=0.8)

    alpha_vector = await store.vector_search(
        "ComfyGit release checklist",
        max_results=10,
        peer_key="peer:alpha",
    )
    assert {row["id"] for row in alpha_vector} == {alpha_id}

    beta_keyword = await store.keyword_search(
        "release checklist",
        max_results=10,
        peer_key="peer:beta",
    )
    assert {row["id"] for row in beta_keyword} == {beta_id}

    alpha_recall = await store.recall(
        query="ComfyGit release checklist",
        mode="vector",
        peer_key="peer:alpha",
        graph_depth=2,
        max_results=10,
    )
    assert {row["id"] for row in alpha_recall} == {alpha_id}

class LegacyMemoryRecord(LanceModel):
    id: str
    content: str
    vector: Vector(512)
    memory_type: str = "fact"
    importance: float = 0.5
    source: str = "conversation"
    peer_key: str | None = None
    entities: list[str] = Field(default_factory=list)
    created_at_ms: int = 0
    updated_at_ms: int = 0
    last_accessed_at_ms: int | None = None
    access_count: int = 0
    forgotten: int = 0
    version: int = 1


class LegacyAssociationEdge(LanceModel):
    id: str
    source_id: str
    target_id: str
    relation_type: str = "related_to"
    weight: float = 1.0
    provenance: str | None = None
    created_at_ms: int = 0


@pytest.mark.asyncio
async def test_schema_migration_adds_context_and_source_session_columns(tmp_path):
    db_path = tmp_path / "legacy_db"
    db = await lancedb.connect_async(str(db_path))
    try:
        await db.create_table("memories", schema=LegacyMemoryRecord)
        await db.create_table("associations", schema=LegacyAssociationEdge)
    finally:
        db.close()

    from conftest import FakeEmbedding
    from agent_memory.store import MemoryGraphStore

    migrated = MemoryGraphStore(db_path=str(db_path), embedding=FakeEmbedding())
    await migrated.initialize()
    schema = await migrated._memories.schema()  # type: ignore[union-attr]
    assert "source_session" in schema.names
    assert "context_tag" in schema.names
    assert "source_message_ids" in schema.names
    assert "source_turn_ids" in schema.names
    assert "extraction_run_id" in schema.names
    assert "agent_id" in schema.names
    assert "visibility" in schema.names

    assoc_schema = await migrated._associations.schema()  # type: ignore[union-attr]
    assert "agent_id" in assoc_schema.names
    assert "visibility" in assoc_schema.names

    memory_id = await migrated.save(
        content="Hybrid mode keeps files as source of truth.",
        source_session="telegram:123",
        context_tag="hybrid memory",
        source_message_ids=["msg-1", "msg-2"],
        source_turn_ids=["turn-1"],
        extraction_run_id="run-abc",
    )
    row = await migrated.get(memory_id)
    assert row is not None
    assert row.get("source_session") == "telegram:123"
    assert row.get("context_tag") == "hybrid memory"
    assert row.get("source_message_ids") == ["msg-1", "msg-2"]
    assert row.get("source_turn_ids") == ["turn-1"]
    assert row.get("extraction_run_id") == "run-abc"
    await migrated.close()


@pytest.mark.asyncio
async def test_store_recall_supports_cross_session_agent_tenancy(store):
    memory_id = await store.save(
        content="Cross-session memory for agent test-agent.",
        peer_key="session:a",
        agent_id="test-agent",
    )

    same_agent = await store.recall(
        query="Cross-session memory",
        mode="vector",
        peer_key="session:b",
        agent_id="test-agent",
        graph_depth=0,
        max_results=10,
    )
    assert memory_id in {row["id"] for row in same_agent}

    different_agent = await store.recall(
        query="Cross-session memory",
        mode="vector",
        peer_key="session:b",
        agent_id="other-agent",
        graph_depth=0,
        max_results=10,
    )
    assert memory_id not in {row["id"] for row in different_agent}
