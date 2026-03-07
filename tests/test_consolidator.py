from __future__ import annotations

import json

import pytest

from agent_memory.consolidator import MemoryConsolidator
from agent_memory.protocols import CompletionResult


class _NoopStore:
    pass


class ConsolidationLLM:
    async def complete(self, messages, model=None, temperature=0.0, max_tokens=500):
        return json.dumps(
            [
                {
                    "action": "add",
                    "content": "ComfyGit release process requires changelog approval.",
                    "type": "decision",
                    "importance": 0.9,
                    "entities": ["ComfyGit", "release"],
                    "scope": "shared",
                    "decay": "sticky",
                },
                {
                    "action": "add",
                    "content": "ComfyGit release process uses semantic tags for each publish.",
                    "type": "fact",
                    "importance": 0.8,
                    "entities": ["ComfyGit", "release"],
                    "scope": "shared",
                    "decay": "normal",
                },
            ]
        )


class UsageConsolidationLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    async def complete_with_usage(self, messages, model=None, temperature=0.0, max_tokens=500):
        response = self.responses.pop(0)
        return CompletionResult(
            content=response["content"],
            usage=response.get("usage"),
            finish_reason=response.get("finish_reason", "stop"),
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
        agent_id="agent-x",
    )
    assert first["added"] >= 1
    assert first["edges_created"] >= 1

    stats_after_first = await store.stats()
    total_after_first = stats_after_first["total_memories"]
    assert total_after_first >= 1

    second = await consolidator.consolidate_session(
        messages,
        peer_key="discord:alpha",
        agent_id="agent-x",
    )
    assert second["updated"] >= 1

    stats_after_second = await store.stats()
    assert stats_after_second["total_memories"] == total_after_first

    recalled = await store.recall(mode="recent", max_results=5, graph_depth=0, agent_id="agent-x")
    assert recalled
    assert any(row.get("source_session") == "discord:alpha" for row in recalled)
    assert any(row.get("source_message_ids") for row in recalled)
    assert any(row.get("source_turn_ids") for row in recalled)
    assert any(row.get("extraction_run_id") for row in recalled)
    assert any(row.get("visibility") == "global" for row in recalled)


def test_transcript_format_skips_tool_noise():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    transcript = consolidator.format_transcript(
        [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": "I'll inspect that.",
                "tool_calls": [{"id": "call-1"}],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call-2"}],
            },
            {"role": "tool", "content": "cat /tmp/secrets.txt"},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done."}, {"type": "text", "text": "Next step."}],
            },
        ]
    )

    assert "[user]: hello" in transcript
    assert "[assistant]: I'll inspect that." in transcript
    assert "[assistant]: Done. Next step." in transcript
    assert "cat /tmp/secrets.txt" not in transcript
    assert "call-2" not in transcript


def test_build_extraction_messages_uses_xml_sections():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    messages = consolidator.build_extraction_messages(
        messages=[{"role": "user", "content": "Extract this."}],
        context_messages=[{"role": "assistant", "content": "Background only."}],
        existing_memories=[
            {
                "content": "The default branch is main.",
                "memory_type": "fact",
                "importance": 0.7,
            }
        ],
    )

    assert messages[0]["content"].startswith("<role>MEMORY_EXTRACTION_SYSTEM</role>")
    user_prompt = messages[1]["content"]
    assert "<transcript>" in user_prompt
    assert "<context_section>" in user_prompt
    assert "<extraction_section>" in user_prompt
    assert "<existing_memories>" in user_prompt
    assert "Extract memories from <extraction_section> only. Output JSON array:" in user_prompt
    assert "[fact, importance=0.7] The default branch is main." in user_prompt


def test_parse_v3_response_and_guardrails():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    response = """```json
[
  {
    "action": "supersede",
    "supersedes_content": "Old memory",
    "content": "Updated workflow uses canary deploys first.",
    "type": "procedure",
    "importance": 1.2,
    "entities": ["deploy"],
    "scope": "shared",
    "decay": "sticky"
  },
  {
    "action": "bogus",
    "content": "For this agent, review tests before formatting fixes.",
    "type": "preference",
    "importance": -3,
    "entities": ["tests"],
    "scope": "bogus",
    "decay": "bogus"
  }
]
```"""

    parsed = consolidator._parse_extraction_response(
        response,
        source_message_ids=["m1"],
        source_turn_ids=["t1"],
        extraction_run_id="run-1",
    )

    assert parsed["ok"] is True
    assert len(parsed["items"]) == 2

    first, second = parsed["items"]
    assert first["action"] == "supersede"
    assert first["supersedes_content"] == "Old memory"
    assert first["memory_type"] == "procedure"
    assert first["entry_type"] == "procedure"
    assert first["scope"] == "shared"
    assert first["decay"] == "sticky"
    assert first["importance"] == 1.0
    assert first["source_message_ids"] == ["m1"]
    assert first["source_turn_ids"] == ["t1"]
    assert first["extraction_run_id"] == "run-1"

    assert second["action"] == "add"
    assert second["memory_type"] == "preference"
    assert second["scope"] == "shared"
    assert second["decay"] == "normal"
    assert second["importance"] == 0.0


def test_parse_truncates_to_max_items():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    response = json.dumps(
        [
            {
                "action": "add",
                "content": f"memory {idx}",
                "type": "fact",
                "importance": 0.5,
                "entities": [],
                "scope": "shared",
                "decay": "normal",
            }
            for idx in range(30)
        ]
    )

    parsed = consolidator._parse_extraction_response(response)
    assert parsed["ok"] is True
    assert len(parsed["items"]) == 25
    assert parsed["items"][-1]["content"] == "memory 24"
    assert parsed["_items_before_cap"] == 30


@pytest.mark.asyncio
async def test_extract_from_messages_captures_usage_telemetry():
    response = json.dumps(
        [
            {
                "action": "add",
                "content": "The deploys need changelog approval.",
                "type": "decision",
                "importance": 0.8,
            }
        ]
    )
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=UsageConsolidationLLM(
            [
                {
                    "content": response,
                    "usage": {"prompt_tokens": 123, "completion_tokens": 45},
                    "finish_reason": "end_turn",
                }
            ]
        ),
        model="claude-haiku-4-5",
    )

    result = await consolidator.extract_from_messages(
        messages=[{"role": "user", "content": "Tell me about deploy approvals."}],
        peer_key="discord:alpha",
    )

    assert result["ok"] is True
    assert result["_raw_response"] == response
    assert result["_llm_usage"] == {"prompt_tokens": 123, "completion_tokens": 45}
    assert result["_llm_duration_ms"] >= 0
    assert result["_retry_needed"] is False
    assert result["_retry_llm_usage"] is None
    assert result["_finish_reason"] == "end_turn"
    assert result["_transcript_chars"] > 0
    assert result["_items_before_cap"] == 1


@pytest.mark.asyncio
async def test_extract_from_messages_records_retry_usage():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=UsageConsolidationLLM(
            [
                {
                    "content": "not valid json",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                    "finish_reason": "length",
                },
                {
                    "content": json.dumps(
                        [
                            {
                                "action": "add",
                                "content": "Retry returned valid JSON.",
                                "type": "fact",
                                "importance": 0.6,
                            }
                        ]
                    ),
                    "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                    "finish_reason": "stop",
                },
            ]
        ),
        model="claude-haiku-4-5",
    )

    result = await consolidator.extract_from_messages(
        messages=[{"role": "user", "content": "Extract a memory."}],
        peer_key="discord:alpha",
    )

    assert result["ok"] is True
    assert result["_retry_needed"] is True
    assert result["_llm_usage"] == {"prompt_tokens": 100, "completion_tokens": 10}
    assert result["_retry_llm_usage"] == {"prompt_tokens": 110, "completion_tokens": 20}
    assert result["_finish_reason"] == "stop"
    assert result["_raw_response"] == json.dumps(
        [
            {
                "action": "add",
                "content": "Retry returned valid JSON.",
                "type": "fact",
                "importance": 0.6,
            }
        ]
    )


@pytest.mark.asyncio
async def test_extract_from_messages_falls_back_to_complete_without_usage():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    result = await consolidator.extract_from_messages(
        messages=[{"role": "user", "content": "Extract release notes."}],
        peer_key="discord:alpha",
    )

    assert result["ok"] is True
    assert result["_llm_usage"] is None
    assert result["_finish_reason"] == "unknown"
    assert result["_retry_needed"] is False


@pytest.mark.asyncio
async def test_index_extracted_handles_supersede_and_scope(store):
    consolidator = MemoryConsolidator(
        store=store,
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    old_id = await store.save(
        content="The analytics database is PostgreSQL.",
        memory_type="fact",
        importance=0.8,
        peer_key="discord:alpha",
        agent_id="agent-x",
        visibility="global",
        source_session="discord:alpha",
    )

    stats = await consolidator.index_extracted(
        extracted=[
            {
                "action": "supersede",
                "supersedes_content": "The analytics database is PostgreSQL.",
                "content": "The analytics database is ClickHouse.",
                "memory_type": "fact",
                "importance": 0.9,
                "entities": ["ClickHouse"],
                "scope": "shared",
                "decay": "sticky",
            },
            {
                "action": "add",
                "content": "For this agent, review tests before changing docs.",
                "memory_type": "preference",
                "importance": 0.7,
                "entities": ["tests", "docs"],
                "scope": "agent",
                "decay": "sticky",
            },
        ],
        peer_key="discord:alpha",
        source_session="discord:alpha",
        agent_id="agent-x",
    )

    assert stats["added"] == 2
    assert stats["updated"] == 0
    assert stats["superseded"] == 1
    assert stats["edges_created"] >= 1
    assert stats["skipped"] == 0
    assert len(stats["indexed_items"]) == 2
    supersede_item, add_item = stats["indexed_items"]
    assert supersede_item["content"] == "The analytics database is ClickHouse."
    assert supersede_item["action"] == "supersede"
    assert supersede_item["type"] == "fact"
    assert supersede_item["importance"] == 0.9
    assert supersede_item["superseded_memory_id"] == old_id
    assert supersede_item["memory_id"]
    assert supersede_item["edge_id"]
    assert add_item["memory_id"]
    assert add_item["content"] == "For this agent, review tests before changing docs."
    assert add_item["action"] == "add"
    assert add_item["type"] == "preference"
    assert add_item["importance"] == 0.7

    old_memory = await store.get(old_id)
    assert old_memory is not None
    assert int(old_memory.get("forgotten", 0)) == 1

    recalled = await store.recall(mode="recent", max_results=10, graph_depth=0, agent_id="agent-x")
    by_content = {row["content"]: row for row in recalled}
    assert by_content["The analytics database is ClickHouse."]["visibility"] == "global"
    assert by_content["For this agent, review tests before changing docs."]["visibility"] == "private"

    new_memory = by_content["The analytics database is ClickHouse."]
    neighbors = await store.get_neighbors(new_memory["id"], depth=1, agent_id="agent-x")
    assert any(edge.get("relation_type") == "supersedes" for edge in neighbors["edges"])
    assert any(node.get("id") == old_id for node in neighbors["nodes"])


def test_transcript_parse_failure_returns_error():
    consolidator = MemoryConsolidator(
        store=_NoopStore(),
        llm=ConsolidationLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    parsed = consolidator._parse_extraction_response("not valid json")
    assert parsed["ok"] is False
    assert parsed["items"] == []
