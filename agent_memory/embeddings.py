from __future__ import annotations

from collections.abc import Awaitable, Callable
import os
from typing import Any

from agent_memory.protocols import LLMProvider


class LiteLLMEmbedding:
    """Embedding provider backed by `litellm.aembedding()`."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: int = 512,
        api_key: str | None = None,
        api_base: str | None = None,
    ):
        self.model = model
        self._dimensions = dimensions
        self.api_key = api_key
        self.api_base = api_base

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
            "dimensions": self._dimensions,
        }

        api_key = self.api_key
        if not api_key and self.model.startswith("openai/"):
            api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            kwargs["api_key"] = api_key

        # Guard against global litellm.api_base overrides from chat provider setup.
        if self.api_base:
            kwargs["api_base"] = self.api_base
        elif self.model.startswith("openai/"):
            kwargs["api_base"] = "https://api.openai.com/v1"

        response = await litellm.aembedding(
            **kwargs,
        )
        return [item["embedding"] for item in response.data]

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]


class HTTPEmbedding:
    """Embedding provider making direct HTTP requests to an embeddings endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 512,
        base_url: str = "https://api.openai.com/v1",
    ):
        self.api_key = api_key
        self.model = model
        self._dimensions = dimensions
        self.base_url = base_url.rstrip("/")

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "input": texts,
                    "dimensions": self._dimensions,
                },
            )
            response.raise_for_status()
            payload = response.json()
            return [item["embedding"] for item in payload["data"]]

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]


class CallableEmbedding:
    """Wrap any async callable as an embedding provider."""

    def __init__(self, fn: Callable[[list[str]], Awaitable[list[list[float]]]], dimensions: int):
        self._fn = fn
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._fn(texts)

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]


class LiteLLMProvider(LLMProvider):
    """LLM provider backed by `litellm.acompletion()`."""

    def __init__(self, default_model: str | None = None):
        self.default_model = default_model

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        import litellm

        response = await litellm.acompletion(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        message = getattr(choice, "message", None)
        if message is None:
            return ""
        content = getattr(message, "content", "")
        return content or ""
