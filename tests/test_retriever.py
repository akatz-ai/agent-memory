from __future__ import annotations

import pytest

from agent_memory.retriever import PreTurnRetriever


class CompressionLLM:
    async def complete(self, messages, model=None, temperature=0.0, max_tokens=500):
        return (
            "ComfyGit release process requires changelog review, semantic version tags, and publish verification. "
            "Alex operates in PST and follows a tmux-based Codex workflow with a dedicated test pane."
        )


@pytest.mark.asyncio
async def test_should_retrieve_heuristics(store):
    retriever = PreTurnRetriever(
        store=store,
        llm=CompressionLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    assert retriever.should_retrieve("hi") is False
    assert retriever.should_retrieve("/new") is False
    assert retriever.should_retrieve("What's the ComfyGit release process?") is True


@pytest.mark.asyncio
async def test_should_retrieve_respects_min_message_words(store):
    retriever = PreTurnRetriever(
        store=store,
        llm=CompressionLLM(),
        model="groq/llama-3.1-8b-instant",
        min_message_words=5,
    )

    assert retriever.should_retrieve("release process?") is False
    assert retriever.should_retrieve("what is the release process now?") is True


@pytest.mark.asyncio
async def test_query_building_and_context_compression(store):
    await store.save(
        content="ComfyGit release process includes changelog review, semantic tagging, and final publish checks.",
        memory_type="fact",
        importance=0.95,
        entities=["ComfyGit", "release"],
    )
    await store.save(
        content="Alex timezone is PST.",
        memory_type="identity",
        importance=0.8,
        entities=["Alex", "PST"],
    )

    retriever = PreTurnRetriever(
        store=store,
        llm=CompressionLLM(),
        model="groq/llama-3.1-8b-instant",
        max_context_words=30,
    )

    query = retriever._build_search_query(
        "What is the release process?",
        recent_turns=[
            {"role": "user", "content": "We talked about ComfyGit earlier."},
            {"role": "assistant", "content": "Yes, especially semantic version tags."},
        ],
    )
    assert "release process" in query

    context = await retriever.retrieve_context("What's the ComfyGit release process?")
    assert context
    assert "ComfyGit" in context
    assert len(context.split()) <= 30

    trivial = await retriever.retrieve_context("hi")
    assert trivial == ""


@pytest.mark.asyncio
async def test_retrieval_budget_adapts_to_prompt_headroom(store):
    retriever = PreTurnRetriever(
        store=store,
        llm=CompressionLLM(),
        model="groq/llama-3.1-8b-instant",
        max_context_words=320,
    )

    tight = retriever._resolve_context_budget(120)
    roomy = retriever._resolve_context_budget(2000)

    assert tight >= 120
    assert roomy > tight
    assert roomy <= 900


@pytest.mark.asyncio
async def test_query_expands_abbreviations_and_scores_primary(store):
    retriever = PreTurnRetriever(
        store=store,
        llm=CompressionLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    query = retriever._build_search_query("how's the current KB organized?", recent_turns=None)
    assert "knowledge base" in query.lower()

    ranked = await retriever._compress_results(
        [
            {
                "memory_type": "fact",
                "content": "Memory prepend architecture stores a preamble before prompts.",
                "similarity_score": 0.95,
                "importance": 0.4,
                "created_at_ms": 1,
            },
            {
                "memory_type": "fact",
                "content": "Knowledge base organization uses /vault with topic subfolders.",
                "similarity_score": 0.75,
                "importance": 0.9,
                "created_at_ms": 2,
            },
        ],
        "how's the current KB organized?",
    )
    assert "Memory prepend architecture" in ranked.split(" | ")[0]


@pytest.mark.asyncio
async def test_kb_abbreviation_improves_overlap_matching(store):
    retriever = PreTurnRetriever(
        store=store,
        llm=CompressionLLM(),
        model="groq/llama-3.1-8b-instant",
    )

    ranked = await retriever._compress_results(
        [
            {
                "memory_type": "fact",
                "content": "Knowledge base organization uses /vault and team folder conventions.",
                "similarity_score": 0.8,
                "importance": 0.5,
                "created_at_ms": 1,
            },
            {
                "memory_type": "fact",
                "content": "General architecture note with no repository details.",
                "similarity_score": 0.8,
                "importance": 0.5,
                "created_at_ms": 2,
            },
        ],
        "how's the current KB organized?",
    )
    assert "Knowledge base organization" in ranked.split(" | ")[0]
