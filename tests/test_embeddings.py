from __future__ import annotations

import types

import pytest

from agent_memory.embeddings import CallableEmbedding, HTTPEmbedding, LiteLLMEmbedding, LiteLLMProvider


@pytest.mark.asyncio
async def test_callable_embedding_wiring():
    async def fake_fn(texts: list[str]) -> list[list[float]]:
        return [[float(len(text))] * 4 for text in texts]

    provider = CallableEmbedding(fn=fake_fn, dimensions=4)
    vectors = await provider.embed(["a", "abcd"])
    assert vectors[0] == [1.0, 1.0, 1.0, 1.0]
    assert vectors[1] == [4.0, 4.0, 4.0, 4.0]

    single = await provider.embed_one("xy")
    assert single == [2.0, 2.0, 2.0, 2.0]


@pytest.mark.asyncio
async def test_litellm_embedding(monkeypatch):
    async def fake_aembedding(model, input, dimensions, encoding_format, **kwargs):
        assert model == "text-embedding-3-small"
        assert dimensions == 512
        assert encoding_format == "float"
        return types.SimpleNamespace(
            data=[{"embedding": [0.1] * 512} for _ in input],
        )

    monkeypatch.setattr("litellm.aembedding", fake_aembedding)

    provider = LiteLLMEmbedding(model="text-embedding-3-small", dimensions=512)
    vectors = await provider.embed(["first", "second"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 512


@pytest.mark.asyncio
async def test_http_embedding(monkeypatch):
    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"embedding": [0.2, 0.3]}, {"embedding": [0.4, 0.5]}]}

    class DummyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers, json):
            assert url.endswith("/embeddings")
            assert "Authorization" in headers
            assert json["model"] == "text-embedding-3-small"
            return DummyResponse()

    monkeypatch.setattr("httpx.AsyncClient", lambda timeout=60.0: DummyClient())

    provider = HTTPEmbedding(api_key="test", dimensions=2)
    vectors = await provider.embed(["a", "b"])
    assert vectors == [[0.2, 0.3], [0.4, 0.5]]


@pytest.mark.asyncio
async def test_litellm_completion_provider(monkeypatch):
    async def fake_completion(model, messages, temperature, max_tokens):
        assert model == "groq/llama-3.1-8b-instant"
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="summary text"))]
        )

    monkeypatch.setattr("litellm.acompletion", fake_completion)

    provider = LiteLLMProvider(default_model="groq/llama-3.1-8b-instant")
    text = await provider.complete(messages=[{"role": "user", "content": "hello"}])
    assert text == "summary text"
