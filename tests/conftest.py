from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import pytest_asyncio

from agent_memory.store import MemoryGraphStore


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class FakeEmbedding:
    def __init__(self, dimensions: int = 512):
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(text) for text in texts]

    async def embed_one(self, text: str) -> list[float]:
        return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = [text.lower()]

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "big") % self._dimensions
            vec[idx] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm:
            vec = [v / norm for v in vec]
        return vec


class RuleBasedLLM:
    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        system = messages[0].get("content", "") if messages else ""

        if "memory extraction agent" in system.lower():
            return (
                "[{\"content\": \"Alex is in PST timezone.\", \"memory_type\": \"identity\","
                " \"importance\": 0.9, \"entities\": [\"Alex\", \"PST\"]},"
                " {\"content\": \"ComfyGit release process requires tagging before publishing.\"," 
                "\"memory_type\": \"decision\", \"importance\": 0.85,"
                " \"entities\": [\"ComfyGit\", \"release\"]}]"
            )

        if "memory ingestion agent" in system.lower():
            return (
                "[{\"content\": \"ComfyGit release process includes changelog review.\","
                " \"memory_type\": \"fact\", \"importance\": 0.8,"
                " \"entities\": [\"ComfyGit\", \"release\"]},"
                " {\"content\": \"Codex tmux workflow keeps one pane for tests.\","
                " \"memory_type\": \"observation\", \"importance\": 0.7,"
                " \"entities\": [\"Codex\", \"tmux\"]}]"
            )

        if messages:
            prompt = messages[-1].get("content", "")
            if "Context summary" in prompt:
                return "ComfyGit release steps include changelog review and tagging; Alex uses PST, and Codex tmux workflow favors dedicated test panes for reliable execution."

        return "[]"


@pytest_asyncio.fixture
async def store(tmp_path):
    memory_store = MemoryGraphStore(db_path=str(tmp_path / "db"), embedding=FakeEmbedding())
    await memory_store.initialize()
    yield memory_store
    await memory_store.close()


@pytest_asyncio.fixture
def fake_llm() -> RuleBasedLLM:
    return RuleBasedLLM()
