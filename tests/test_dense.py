"""Tests for the Chroma-backed dense store, using fake embeddings (no API key)."""
from __future__ import annotations

import pytest

import app.stores.dense as dense_module
from app.chunking import Chunk
from app.config import settings
from app.stores.dense import DenseStore

_VOCAB = ["alpha", "beta", "gamma"]


def _fake_embed_one(text: str) -> list[float]:
    """Encode presence of vocab words; avoid the zero vector (cosine undefined)."""
    text = text.lower()
    vector = [1.0 if word in text else 0.0 for word in _VOCAB]
    return vector if any(vector) else [1.0, 1.0, 1.0]


def _chunk(chunk_id: str, text: str, source: str = "doc.md", section=None) -> Chunk:
    return Chunk(
        text=text,
        chunk_id=chunk_id,
        source=source,
        chunk_index=0,
        chunk_strategy="recursive",
        char_count=len(text),
        section=section,
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A DenseStore backed by a throwaway Chroma dir and fake embeddings."""
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "chroma_collection", "test_docs")
    monkeypatch.setattr(
        dense_module, "embed_texts", lambda texts: [_fake_embed_one(t) for t in texts]
    )
    monkeypatch.setattr(
        dense_module, "embed_query", lambda text: _fake_embed_one(text)
    )
    return DenseStore()


def test_add_then_query_ranks_relevant_first(store):
    store.add(
        [
            _chunk("a", "alpha content about alpha", section="A"),
            _chunk("b", "beta content"),
            _chunk("g", "gamma notes"),
        ]
    )
    results = store.query("alpha", k=3)
    assert results[0].chunk_id == "a"
    assert results[0].retriever == "dense"
    assert results[0].section == "A"
    assert results[0].score >= results[-1].score


def test_upsert_is_idempotent(store):
    chunks = [_chunk("a", "alpha"), _chunk("b", "beta")]
    store.add(chunks)
    store.add(chunks)  # same ids again -> overwrite, not duplicate
    assert store.count() == 2


def test_query_on_empty_store_returns_empty(store):
    assert store.query("anything", k=5) == []


def test_reset_clears_the_collection(store):
    store.add([_chunk("a", "alpha")])
    assert store.count() == 1
    store.reset()
    assert store.count() == 0


def test_k_limits_number_of_results(store):
    store.add([_chunk(str(i), f"alpha {i}") for i in range(5)])
    assert len(store.query("alpha", k=2)) == 2