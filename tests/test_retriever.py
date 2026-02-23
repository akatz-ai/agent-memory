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
    assert "ComfyGit" in query

    context = await retriever.retrieve_context("What's the ComfyGit release process?")
    assert context
    assert "ComfyGit" in context
    assert len(context.split()) <= 30

    trivial = await retriever.retrieve_context("hi")
    assert trivial == ""
