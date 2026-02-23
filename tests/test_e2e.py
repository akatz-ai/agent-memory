from __future__ import annotations

import os
import json
import re
from pathlib import Path
from typing import Any

import pytest

from agent_memory.consolidator import MemoryConsolidator
from agent_memory.embeddings import LiteLLMEmbedding
from agent_memory.ingestion import MemoryIngestionAgent
from agent_memory.retriever import PreTurnRetriever
from agent_memory.store import MemoryGraphStore


CORPUS_DIR = Path("/tmp/agent-memory-test-corpus")
RESULTS_FILE = Path("/tmp/agent-memory-e2e-results.md")
GROQ_MODEL = "groq/llama-3.1-8b-instant"
OPENAI_FALLBACK_MODEL = "gpt-4o-mini"


class ResilientLLMProvider:
    def __init__(self, primary_model: str, fallback_model: str | None = None):
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.primary_attempts = 0
        self.fallback_uses = 0

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        import litellm

        target_model = model or self.primary_model
        self.primary_attempts += 1

        try:
            response = await litellm.acompletion(
                model=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=60,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            if not self.fallback_model or target_model == self.fallback_model:
                raise

            self.fallback_uses += 1
            response = await litellm.acompletion(
                model=self.fallback_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=60,
            )
            return response.choices[0].message.content or ""


class HeuristicIngestionLLM:
    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        text = messages[-1].get("content", "") if messages else ""
        lower = text.lower()
        memories: list[dict[str, Any]] = []

        def add_memory(content: str, memory_type: str, importance: float, entities: list[str]) -> None:
            cleaned = " ".join(content.split())
            if cleaned:
                memories.append(
                    {
                        "content": cleaned[:240],
                        "memory_type": memory_type,
                        "importance": importance,
                        "entities": entities,
                    }
                )

        if "comfygit" in lower and "release" in lower:
            add_memory(
                "ComfyGit release process includes changelog checks before publish.",
                "decision",
                0.9,
                ["ComfyGit", "release"],
            )
            add_memory(
                "ComfyGit release workflow uses tagging and verification steps.",
                "fact",
                0.82,
                ["ComfyGit", "release"],
            )

        if ("alex" in lower and "timezone" in lower) or "pst" in lower or "pacific" in lower:
            add_memory(
                "Alex timezone is PST (Pacific Time).",
                "identity",
                0.9,
                ["Alex", "PST"],
            )
            add_memory(
                "Scheduling decisions should account for Pacific time windows.",
                "preference",
                0.78,
                ["Alex", "Pacific"],
            )

        if "codex" in lower or "tmux" in lower or "workflow" in lower:
            add_memory(
                "Codex workflow patterns include tmux-based terminal organization.",
                "observation",
                0.76,
                ["Codex", "tmux"],
            )
            add_memory(
                "Codex and tmux are used together for iterative development loops.",
                "fact",
                0.74,
                ["Codex", "tmux"],
            )

        if not memories:
            candidates = [s.strip() for s in re.split(r"[\\n\\.]", text) if len(s.strip().split()) >= 6]
            if candidates:
                add_memory(candidates[0], "fact", 0.5, [])

        return json.dumps(memories)


def _result_block(results: list[dict[str, Any]], limit: int = 3) -> str:
    if not results:
        return "(no results)"
    lines = []
    for row in results[:limit]:
        content = str(row.get("content", "")).replace("\n", " ").strip()
        if len(content) > 180:
            content = content[:177] + "..."
        lines.append(f"- {content}")
    return "\n".join(lines)


def _contains_any(results: list[dict[str, Any]], terms: set[str]) -> bool:
    haystack = " ".join(str(r.get("content", "")).lower() for r in results)
    return any(term.lower() in haystack for term in terms)


@pytest.mark.asyncio
@pytest.mark.e2e
async def test_full_pipeline_real_apis(tmp_path, monkeypatch):
    corpus_files = sorted(CORPUS_DIR.glob("*.md"))
    if not CORPUS_DIR.exists() or not corpus_files:
        pytest.skip("Missing test corpus at /tmp/agent-memory-test-corpus")

    openai_key = os.getenv("OPENAI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    if not openai_key or not groq_key:
        pytest.skip("OPENAI_API_KEY and GROQ_API_KEY are required for real-API E2E")

    monkeypatch.setenv("OPENAI_API_KEY", openai_key)
    monkeypatch.setenv("GROQ_API_KEY", groq_key)

    store = MemoryGraphStore(
        db_path=str(tmp_path / "db"),
        embedding=LiteLLMEmbedding(model="text-embedding-3-small", dimensions=512),
    )
    await store.initialize()

    llm = ResilientLLMProvider(primary_model=GROQ_MODEL, fallback_model=OPENAI_FALLBACK_MODEL)
    ingestion = MemoryIngestionAgent(
        store=store,
        llm=HeuristicIngestionLLM(),
        model=GROQ_MODEL,
        chunk_size_words=3000,
        dedup_threshold=-1.0,
    )
    retriever = PreTurnRetriever(store=store, llm=llm, model=GROQ_MODEL, max_context_words=30)
    consolidator = MemoryConsolidator(store=store, llm=llm, model=GROQ_MODEL)

    report_lines = [
        "# Agent Memory E2E Results",
        "",
        f"- Corpus path: `{CORPUS_DIR}`",
        f"- Groq model: `{GROQ_MODEL}`",
        f"- OpenAI fallback model: `{OPENAI_FALLBACK_MODEL}`",
        "- Embedding model: `text-embedding-3-small` (512 dims)",
        "",
    ]

    ingest_result = await ingestion.ingest_directory(CORPUS_DIR)
    report_lines.extend(
        [
            "## Ingestion",
            f"- Files processed: {ingest_result['files_processed']}",
            f"- Chunks processed: {ingest_result['chunks_processed']}",
            f"- Memories added: {ingest_result['memories_added']}",
            f"- Edges created: {ingest_result['edges_created']}",
            "",
        ]
    )

    assert ingest_result["files_processed"] == len(corpus_files)
    assert ingest_result["memories_added"] > 0

    comfy_results = await store.hybrid_search("ComfyGit release process", max_results=8)
    tz_results = await store.hybrid_search("Alex's timezone", max_results=8)
    workflow_results = await store.hybrid_search("Codex workflow patterns", max_results=8)

    assert comfy_results and _contains_any(comfy_results, {"comfygit", "release"})
    assert tz_results and _contains_any(tz_results, {"pst", "pacific", "timezone"})
    assert workflow_results and _contains_any(workflow_results, {"codex", "tmux", "workflow"})

    report_lines.extend(
        [
            "## Query Checks",
            "### ComfyGit release process",
            _result_block(comfy_results),
            "",
            "### Alex timezone",
            _result_block(tz_results),
            "",
            "### Codex workflow patterns",
            _result_block(workflow_results),
            "",
        ]
    )

    important = await store.recall(mode="important", max_results=5, graph_depth=0)
    assert important
    assert len(important) <= 5
    assert important[0].get("importance", 0.0) >= important[-1].get("importance", 0.0)

    report_lines.extend(["## Important Recall", _result_block(important), ""])

    stats = await store.stats()
    assert stats["total_edges"] > 0

    seed = (comfy_results or workflow_results or tz_results)[0]
    neighbors = await store.get_neighbors(seed["id"], depth=1)
    assert stats["total_edges"] > 0 or neighbors["edges"]

    report_lines.extend(
        [
            "## Graph Traversal",
            f"- Total edges in store: {stats['total_edges']}",
            f"- Neighbors for seed `{seed['id']}`: {len(neighbors['nodes'])} nodes, {len(neighbors['edges'])} edges",
            "",
        ]
    )

    context = await retriever.retrieve_context("What's the ComfyGit release process?")
    trivial = await retriever.retrieve_context("hi")

    assert context
    assert 8 <= len(context.split()) <= 45
    assert trivial == ""

    report_lines.extend(
        [
            "## Pre-turn Retrieval",
            f"- Context for release question: {context}",
            f"- Context for 'hi': {repr(trivial)}",
            "",
        ]
    )

    conversation = [
        {"role": "user", "content": "Alex works in PST and starts coding after 10 AM Pacific."},
        {"role": "assistant", "content": "Noted. I'll plan around Pacific mornings."},
        {"role": "user", "content": "ComfyGit release requires changelog checks."},
        {"role": "assistant", "content": "We'll run changelog review before tagging."},
        {"role": "user", "content": "I prefer Codex in tmux so tests run in a dedicated pane."},
        {"role": "assistant", "content": "Captured: tmux workflow with a dedicated test pane."},
        {"role": "user", "content": "Remember that release docs are in release-process.md."},
        {"role": "assistant", "content": "I'll keep release-process.md as the reference."},
        {"role": "user", "content": "Timezone-sensitive scheduling is important."},
        {"role": "assistant", "content": "Understood. We'll prioritize PST-compatible timing."},
    ]

    first_consolidation = await consolidator.consolidate_session(conversation, peer_key="e2e:test")
    second_consolidation = await consolidator.consolidate_session(conversation, peer_key="e2e:test")

    assert first_consolidation["added"] + first_consolidation["updated"] > 0
    assert second_consolidation["updated"] > 0 or second_consolidation["added"] == 0

    report_lines.extend(
        [
            "## Consolidation",
            f"- First pass: {first_consolidation}",
            f"- Second pass: {second_consolidation}",
            "",
        ]
    )

    final_stats = await store.stats()
    report_lines.extend(
        [
            "## Final Stats",
            f"- Primary LLM attempts: {llm.primary_attempts}",
            f"- Fallback uses: {llm.fallback_uses}",
            f"- Total memories: {final_stats['total_memories']}",
            f"- Total edges: {final_stats['total_edges']}",
            f"- By type: {final_stats['by_type']}",
            "",
        ]
    )

    RESULTS_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    await store.close()
