from __future__ import annotations

import pytest

from agent_memory.consolidator import MemoryConsolidator


class ConsolidationLLM:
    async def complete(self, messages, model=None, temperature=0.0, max_tokens=500):
        return (
            "[{\"content\": \"ComfyGit release process requires changelog approval.\","
            " \"memory_type\": \"decision\", \"entry_type\": \"decision\","
            " \"context_tag\": \"release process\", \"importance\": 0.9,"
            " \"entities\": [\"ComfyGit\", \"release\"]},"
            " {\"content\": \"ComfyGit release process uses semantic tags for each publish.\","
            " \"memory_type\": \"fact\", \"entry_type\": \"fact\","
            " \"context_tag\": \"release process\", \"importance\": 0.8,"
            " \"entities\": [\"ComfyGit\", \"release\"]}]"
        )


@pytest.mark.asyncio
async def test_extract_parsing_and_deduplication(store):
    consolidator = MemoryConsolidator(
        store=store,
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    messages = [
        {"role": "user", "content": "How should we publish the next ComfyGit release?"},
        {"role": "assistant", "content": "Changelog approval is required before semantic tagging."},
    ]

    first = await consolidator.consolidate_session(
        messages,
        peer_key="discord:alpha",
        source_session="discord:alpha",
    )
    assert first["added"] >= 1
    assert first["edges_created"] >= 1

    stats_after_first = await store.stats()
    total_after_first = stats_after_first["total_memories"]
    assert total_after_first >= 1

    second = await consolidator.consolidate_session(messages, peer_key="discord:alpha")
    assert second["updated"] >= 1

    stats_after_second = await store.stats()
    assert stats_after_second["total_memories"] == total_after_first

    third = await consolidator.consolidate_session(messages, peer_key="discord:beta")
    assert third["added"] >= 1

    stats_after_third = await store.stats()
    assert stats_after_third["total_memories"] > total_after_first

    recalled = await store.recall(mode="recent", max_results=5, graph_depth=0)
    assert recalled
    assert any(row.get("source_session") == "discord:alpha" for row in recalled)
    assert any(row.get("context_tag") == "release process" for row in recalled)
    assert any(row.get("source_message_ids") for row in recalled)
    assert any(row.get("source_turn_ids") for row in recalled)
    assert any(row.get("extraction_run_id") for row in recalled)


@pytest.mark.asyncio
async def test_transcript_format_and_json_failure_handling(store):
    consolidator = MemoryConsolidator(
        store=store,
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    transcript = consolidator._format_transcript(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
    )
    assert "[user]: hello" in transcript
    assert "[assistant]: hi there" in transcript

    parsed = consolidator._parse_extraction_response("not valid json")
    assert parsed["ok"] is False
    assert parsed["items"] == []
