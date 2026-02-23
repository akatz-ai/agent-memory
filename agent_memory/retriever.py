from __future__ import annotations

import re
from typing import Any

from agent_memory.protocols import LLMProvider
from agent_memory.store import MemoryGraphStore


class PreTurnRetriever:
    _ABBREVIATION_EXPANSIONS: dict[str, tuple[str, ...]] = {
        "kb": ("knowledge base", "knowledge-base"),
        "kbs": ("knowledge bases",),
        "tz": ("timezone", "time zone"),
        "xml": ("extensible markup language",),
    }

    def __init__(
        self,
        store: MemoryGraphStore,
        llm: LLMProvider,
        model: str,
        max_context_words: int = 180,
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
            return self._expand_abbreviations(stripped)[:500]

        parts = [stripped]
        if recent_turns:
            for turn in recent_turns[-4:]:
                if turn.get("role") != "user":
                    continue
                content = str(turn.get("content", "")).strip()
                if content and len(content) < 200:
                    parts.append(content)

        return self._expand_abbreviations(" ".join(parts))[:500]

    def _expand_abbreviations(self, text: str) -> str:
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        expansions: list[str] = []
        for token in tokens:
            expansions.extend(self._ABBREVIATION_EXPANSIONS.get(token, ()))
        if not expansions:
            return text
        unique = " ".join(dict.fromkeys(expansions))
        return f"{text} {unique}"

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        safe_distance = max(0.0, distance)
        if safe_distance <= 1.0:
            return 1.0 - safe_distance
        return 1.0 / (1.0 + safe_distance)

    def _query_terms(self, message: str) -> set[str]:
        base_tokens = re.findall(r"[a-zA-Z0-9_]+", message.lower())
        terms: set[str] = set()
        for token in base_tokens:
            if len(token) >= 3 or token in self._ABBREVIATION_EXPANSIONS:
                terms.add(token)
            for phrase in self._ABBREVIATION_EXPANSIONS.get(token, ()):
                terms.add(phrase.lower())
                terms.update(re.findall(r"[a-zA-Z0-9_]+", phrase.lower()))
        return terms

    async def _compress_results(self, results: list[dict[str, Any]], message: str) -> str:
        # Deterministic compression: avoid a second LLM hop for retrieval context.
        query_terms = self._query_terms(message)

        def _similarity(row: dict[str, Any]) -> float:
            if row.get("similarity_score") is not None:
                return float(row.get("similarity_score") or 0.0)
            if row.get("_distance") is not None:
                return self._distance_to_similarity(float(row.get("_distance") or 0.0))
            if row.get("_relevance_score") is not None:
                return max(float(row.get("_relevance_score") or 0.0), 0.0)
            return 0.0

        def _score(row: dict[str, Any]) -> tuple[float, int, float, int]:
            content = str(row.get("content", "")).lower()
            content_tokens = re.findall(r"[a-zA-Z0-9_]+", content)
            matched_terms = {
                term
                for term in query_terms
                if term in content or (" " not in term and any(term in token for token in content_tokens))
            }
            overlap = len(matched_terms)
            importance = float(row.get("importance", 0.0) or 0.0)
            created = int(row.get("created_at_ms", 0) or 0)
            return (_similarity(row), overlap, importance, created)

        ranked = sorted(results, key=_score, reverse=True)

        lines: list[str] = []
        for row in ranked[:8]:
            memory_type = row.get("memory_type", "fact")
            content = " ".join(str(row.get("content", "")).split())
            if not content:
                continue
            if len(content) > 300:
                content = content[:299] + "…"
            lines.append(f"[{memory_type}] {content}")

        trimmed = " | ".join(lines)
        words = trimmed.split()
        budget = max(int(self.max_context_words), 1)
        if len(words) <= budget:
            return trimmed
        return " ".join(words[:budget])
