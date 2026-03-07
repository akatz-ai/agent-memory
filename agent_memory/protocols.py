from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


Message = dict[str, Any]


@dataclass
class CompletionResult:
    """Extended completion result with usage telemetry."""

    content: str
    usage: dict[str, int] | None = None
    finish_reason: str = "stop"


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Produces vector embeddings from text."""

    @property
    def dimensions(self) -> int:
        """Vector dimensionality."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text."""


@runtime_checkable
class LLMProvider(Protocol):
    """Makes LLM completion calls."""

    async def complete(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """Send messages to an LLM and return response text."""


@runtime_checkable
class LLMProviderWithUsage(Protocol):
    """Optional LLM protocol extension that exposes usage telemetry."""

    async def complete_with_usage(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> CompletionResult:
        """Send messages to an LLM and return response text plus usage."""


@runtime_checkable
class TokenCountingLLM(Protocol):
    """Optional protocol for LLMs that support token counting."""

    async def count_tokens(
        self,
        messages: list[Message],
        model: str | None = None,
        system: str | None = None,
    ) -> int | None:
        """Count input tokens for a set of messages. Returns None on failure."""
