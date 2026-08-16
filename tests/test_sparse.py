"""Tests for the BM25 sparse store."""
from __future__ import annotations

import pytest

from app.chunking import Chunk
from app.config import settings
from app.stores.sparse import SparseStore, _tokenize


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
def sparse(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "bm25_persist_dir", str(tmp_path))
    return SparseStore()


def test_tokenizer_keeps_technical_identifiers():
    assert _tokenize("ATLAS-429 ATLAS_TIMEOUT_MS X-Atlas-Key v2") == [
        "atlas-429",
        "atlas_timeout_ms",
        "x-atlas-key",
        "v2",
    ]


def test_exact_term_query_finds_the_right_chunk(sparse):
    sparse.add(
        [
            _chunk("rate", "Exceeding the limit returns ATLAS-429 with a Retry-After header."),
            _chunk("auth", "A missing key returns ATLAS-401."),
            _chunk("misc", "General notes about services and configuration."),
        ]
    )
    results = sparse.query("ATLAS-429", k=3)
    assert results[0].chunk_id == "rate"
    assert results[0].retriever == "sparse"


def test_query_with_no_matching_terms_returns_empty(sparse):
    sparse.add([_chunk("a", "alpha content")])
    assert sparse.query("nonexistentterm", k=5) == []


def test_upsert_is_idempotent(sparse):
    chunks = [_chunk("a", "alpha"), _chunk("b", "beta")]
    sparse.add(chunks)
    sparse.add(chunks)
    assert sparse.count() == 2


def test_index_persists_across_instances(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "bm25_persist_dir", str(tmp_path))
    first = SparseStore()
    first.add([_chunk("a", "the error code is ATLAS-429 for rate limiting")])

    second = SparseStore()  # fresh instance, same directory
    assert second.count() == 1
    assert second.query("ATLAS-429", k=3)[0].chunk_id == "a"


def test_reset_clears_records_and_file(sparse):
    sparse.add([_chunk("a", "alpha")])
    assert sparse.count() == 1
    sparse.reset()
    assert sparse.count() == 0
    assert sparse.query("alpha", k=3) == []


def test_query_on_empty_store_returns_empty(sparse):
    assert sparse.query("anything", k=3) == []


def test_k_limits_number_of_results(sparse):
    sparse.add([_chunk(str(i), f"shared token doc {i}") for i in range(5)])
    assert len(sparse.query("shared", k=2)) == 2