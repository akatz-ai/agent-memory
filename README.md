# agent-memory

Standalone, graph-aware memory core library with LanceDB storage, async retrieval, post-session consolidation, and markdown ingestion.

## Features

- Async LanceDB-backed memory graph store with memory + association tables
- Hybrid retrieval (vector + BM25 + RRF) and graph expansion
- Post-session memory extraction and deduplication
- Pre-turn context retrieval and compression
- Bulk markdown ingestion pipeline
- Provider protocols for embeddings and LLM calls

## Install

```bash
uv sync --group dev
```

## Quick start

```python
import asyncio

from agent_memory.embeddings import LiteLLMEmbedding, LiteLLMProvider
from agent_memory.store import MemoryGraphStore
from agent_memory.retriever import PreTurnRetriever


async def main() -> None:
    store = MemoryGraphStore(
        db_path="/tmp/agent-memory-demo",
        embedding=LiteLLMEmbedding(model="text-embedding-3-small", dimensions=512),
    )
    await store.initialize()

    memory_id = await store.save(
        content="Alex timezone is PST.",
        memory_type="identity",
        importance=0.9,
        entities=["Alex", "PST"],
    )
    print("saved", memory_id)

    llm = LiteLLMProvider(default_model="groq/llama-3.1-8b-instant")
    retriever = PreTurnRetriever(store=store, llm=llm, model="groq/llama-3.1-8b-instant")
    context = await retriever.retrieve_context("What timezone is Alex in?")
    print(context)


asyncio.run(main())
```

## Tests

Unit tests:

```bash
uv run pytest tests/test_store.py tests/test_embeddings.py tests/test_consolidator.py tests/test_retriever.py tests/test_ingestion.py
```

E2E test (real APIs + corpus):

```bash
export OPENAI_API_KEY="..."
export GROQ_API_KEY="..."
uv run pytest tests/test_e2e.py -m e2e
```

E2E outputs are written to `/tmp/agent-memory-e2e-results.md`.
