"""Tests for app.embeddings using a stubbed client (no network / no API key)."""
from __future__ import annotations

import pytest

import app.embeddings as embeddings
from app.config import settings


class _FakeItem:
    def __init__(self, index: int, embedding: list[float]) -> None:
        self.index = index
        self.embedding = embedding


class _FakeResponse:
    def __init__(self, data: list[_FakeItem]) -> None:
        self.data = data


class _FakeEmbeddingsAPI:
    def __init__(self, batch_sizes: list[int]) -> None:
        self.batch_sizes = batch_sizes

    def create(self, model: str, input: list[str]) -> _FakeResponse:
        self.batch_sizes.append(len(input))
        data = [_FakeItem(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)]
        return _FakeResponse(list(reversed(data)))


class _FakeClient:
    def __init__(self, batch_sizes: list[int]) -> None:
        self.embeddings = _FakeEmbeddingsAPI(batch_sizes)


@pytest.fixture
def stub_client(monkeypatch):
    """Replace the real OpenAI client with a fake; return the recorded batch sizes."""
    batch_sizes: list[int] = []
    monkeypatch.setattr(embeddings, "_get_client", lambda: _FakeClient(batch_sizes))
    return batch_sizes


def test_empty_input_returns_empty_without_calling_api(stub_client):
    assert embeddings.embed_texts([]) == []
    assert stub_client == []  


def test_batches_by_hundred(stub_client):
    texts = [f"t{i}" for i in range(250)]
    vectors = embeddings.embed_texts(texts)
    assert len(vectors) == 250
    assert stub_client == [100, 100, 50]


def test_output_order_matches_input_order(stub_client):
    texts = ["a", "abc", "ab", "abcd"]  
    vectors = embeddings.embed_texts(texts)
    assert vectors == [[1.0], [3.0], [2.0], [4.0]]


def test_embed_query_returns_single_vector(stub_client):
    assert embeddings.embed_query("hello") == [5.0]


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setattr(embeddings, "_client", None)
    monkeypatch.setattr(settings, "openai_api_key", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embeddings._get_client()