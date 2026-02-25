from __future__ import annotations

import json

import pytest

from agent_memory.ingestion import MemoryIngestionAgent


class IngestionLLM:
    async def complete(self, messages, model=None, temperature=0.0, max_tokens=500):
        chunk = messages[-1]["content"] if messages else ""
        rows = []
        if "ComfyGit" in chunk:
            rows.append(
                {
                    "content": "ComfyGit release process requires changelog review.",
                    "memory_type": "fact",
                    "importance": 0.9,
                    "entities": ["ComfyGit", "release"],
                }
            )
            rows.append(
                {
                    "content": "ComfyGit release process uses semantic tags.",
                    "memory_type": "decision",
                    "importance": 0.8,
                    "entities": ["ComfyGit", "release"],
                }
            )
        if "timezone" in chunk.lower() or "PST" in chunk:
            rows.append(
                {
                    "content": "Alex timezone is PST.",
                    "memory_type": "identity",
                    "importance": 0.85,
                    "entities": ["Alex", "PST"],
                }
            )
        return json.dumps(rows)


@pytest.mark.asyncio
async def test_chunk_markdown(store):
    agent = MemoryIngestionAgent(
        store=store,
        llm=IngestionLLM(),
        model="groq/llama-3.1-8b-instant",
        chunk_size_words=20,
    )

    content = "\n".join(
        [
            "# Header",
            "ComfyGit release process includes a changelog review before tags.",
            "",
            "## Routine",
            "Alex timezone is PST and planning starts in the afternoon.",
            "",
            "### Long",
            " ".join(["word"] * 80),
        ]
    )

    chunks = agent._chunk_markdown(content)
    assert len(chunks) >= 3
    assert any("ComfyGit" in chunk for chunk in chunks)


@pytest.mark.asyncio
async def test_ingest_file_and_directory(store, tmp_path):
    agent = MemoryIngestionAgent(
        store=store,
        llm=IngestionLLM(),
        model="groq/llama-3.1-8b-instant",
        chunk_size_words=80,
    )

    f1 = tmp_path / "one.md"
    f2 = tmp_path / "two.md"
    f1.write_text(
        "# Release\nComfyGit release process includes changelog review and semantic tags.",
        encoding="utf-8",
    )
    f2.write_text("# Identity\nAlex timezone is PST.", encoding="utf-8")

    result_one = await agent.ingest_file(f1)
    assert result_one["chunks_processed"] >= 1
    assert result_one["memories_added"] >= 1
    assert result_one["edges_created"] >= 1

    result_dir = await agent.ingest_directory(tmp_path)
    assert result_dir["files_processed"] == 2
    assert result_dir["memories_added"] >= 1

    search = await store.hybrid_search("ComfyGit release", max_results=5)
    assert search
    assert any("ComfyGit" in row["content"] for row in search)
    assert any(row.get("source_message_ids") for row in search)
    assert any(row.get("source_turn_ids") for row in search)
    assert any(row.get("extraction_run_id") for row in search)


@pytest.mark.asyncio
async def test_ingestion_dedup_is_peer_scoped(store, tmp_path):
    agent = MemoryIngestionAgent(
        store=store,
        llm=IngestionLLM(),
        model="groq/llama-3.1-8b-instant",
        chunk_size_words=80,
    )
    file_path = tmp_path / "peer.md"
    file_path.write_text(
        "# Release\nComfyGit release process includes changelog review and semantic tags.",
        encoding="utf-8",
    )

    first = await agent.ingest_file(file_path, peer_key="peer:alpha")
    assert first["memories_added"] >= 1

    second = await agent.ingest_file(file_path, peer_key="peer:beta")
    assert second["memories_added"] >= 1
