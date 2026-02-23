from __future__ import annotations

import re
from typing import Any

from agent_memory.protocols import LLMProvider
from agent_memory.store import MemoryGraphStore


class PreTurnRetriever:
    def __init__(
        self,
        store: MemoryGraphStore,
        llm: LLMProvider,
        model: str,
        max_context_words: int = 30,
    ):
        self.store = store
        self.llm = llm
        self.model = model
        self.max_context_words = max_context_words

    async def retrieve_context(
        self,
        current_message: str,
        recent_turns: list[dict[str, Any]] | None = None,
        peer_key: str | None = None,
    ) -> str:
        if not self.should_retrieve(current_message):
            return ""

        search_query = self._build_search_query(current_message, recent_turns)
        results = await self.store.recall(
            query=search_query,
            mode="hybrid",
            peer_key=peer_key,
            max_results=8,
            graph_depth=1,
        )
        if not results:
            return ""

        return await self._compress_results(results, current_message)

    def should_retrieve(self, message: str) -> bool:
        stripped = message.strip()
        if not stripped:
            return False

        if stripped.startswith("/"):
            return False

        words = stripped.split()
        if len(words) < 3:
            greeting = stripped.lower().rstrip("!.?")
            if greeting in {"hi", "hello", "hey", "ok", "thanks", "ty", "sure", "yes", "no", "k"}:
                return False

        return True

    def _build_search_query(
        self,
        message: str,
        recent_turns: list[dict[str, Any]] | None,
    ) -> str:
        stripped = message.strip()
        words = stripped.split()
        # For sufficiently specific queries, avoid polluting retrieval with prior turns.
        if len(words) >= 4:
            return stripped[:500]

        parts = [stripped]
        if recent_turns:
            for turn in recent_turns[-4:]:
                if turn.get("role") != "user":
                    continue
                content = str(turn.get("content", "")).strip()
                if content and len(content) < 200:
                    parts.append(content)

        return " ".join(parts)[:500]

    async def _compress_results(self, results: list[dict[str, Any]], message: str) -> str:
        # Deterministic compression: avoid a second LLM hop for retrieval context.
        query_terms = {
            token
            for token in re.findall(r"[a-zA-Z0-9_]+", message.lower())
            if len(token) >= 3
        }

        def _score(row: dict[str, Any]) -> tuple[int, float, int]:
            content = str(row.get("content", "")).lower()
            overlap = sum(1 for term in query_terms if term in content)
            importance = float(row.get("importance", 0.0) or 0.0)
            created = int(row.get("created_at_ms", 0) or 0)
            return (overlap, importance, created)

        ranked = sorted(results, key=_score, reverse=True)

        lines: list[str] = []
        for row in ranked[:8]:
            memory_type = row.get("memory_type", "fact")
            content = " ".join(str(row.get("content", "")).split())
            if not content:
                continue
            if len(content) > 180:
                content = content[:179] + "…"
            lines.append(f"[{memory_type}] {content}")

        trimmed = " | ".join(lines)
        words = trimmed.split()
        budget = max(self.max_context_words, 80)
        if len(words) <= budget:
            return trimmed
        return " ".join(words[:budget])
