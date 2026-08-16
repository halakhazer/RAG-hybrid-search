"""Tests for the LLM-as-judge reranker with a stubbed LLM."""
from __future__ import annotations

import pytest

import app.rerank as rerank_module
from app.config import settings
from app.rerank import _parse_scores, rerank
from app.stores.base import RetrievedChunk


def _c(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, text=f"passage {chunk_id}", score=0.0, retriever="hybrid"
    )


@pytest.fixture(autouse=True)
def stub_prompt(monkeypatch):
    """Avoid depending on the real prompt file in unit tests."""
    monkeypatch.setattr(rerank_module, "load_prompt", lambda name: "SYSTEM")


def _stub_llm(monkeypatch, response):
    """Make complete() return a fixed string (or raise if response is an Exception)."""
    def fake_complete(user, system=None, max_tokens=512):
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(rerank_module, "complete", fake_complete)


# --- _parse_scores ---

def test_parse_plain_json():
    assert _parse_scores('[{"index": 1, "score": 8}, {"index": 2, "score": 3}]', 2) == {1: 8.0, 2: 3.0}


def test_parse_ignores_surrounding_text_and_fences():
    raw = 'Here you go:\n```json\n[{"index": 1, "score": 5}]\n```'
    assert _parse_scores(raw, 1) == {1: 5.0}


def test_parse_drops_out_of_range_indices():
    assert _parse_scores('[{"index": 1, "score": 9}, {"index": 5, "score": 9}]', 2) == {1: 9.0}


def test_parse_malformed_returns_none():
    assert _parse_scores("not json at all", 3) is None


# --- rerank ---

def test_rerank_orders_by_score_and_limits_top_k(monkeypatch):
    _stub_llm(monkeypatch, '[{"index": 1, "score": 2}, {"index": 2, "score": 9}, {"index": 3, "score": 5}]')
    out = rerank("q", [_c("A"), _c("B"), _c("C")], top_k=2)
    assert [r.chunk_id for r in out] == ["B", "C"]
    assert all(r.retriever == "reranked" for r in out)
    assert out[0].score == 9.0


def test_rerank_falls_back_to_fusion_order_on_bad_output(monkeypatch):
    _stub_llm(monkeypatch, "garbage")
    out = rerank("q", [_c("A"), _c("B"), _c("C")], top_k=2)
    assert [r.chunk_id for r in out] == ["A", "B"]  # original order preserved


def test_rerank_falls_back_when_llm_raises(monkeypatch):
    _stub_llm(monkeypatch, RuntimeError("api down"))
    out = rerank("q", [_c("A"), _c("B")], top_k=5)
    assert [r.chunk_id for r in out] == ["A", "B"]


def test_rerank_empty_candidates(monkeypatch):
    _stub_llm(monkeypatch, "[]")
    assert rerank("q", [], top_k=5) == []


def test_rerank_defaults_top_k_to_config(monkeypatch):
    monkeypatch.setattr(settings, "final_top_k", 1)
    _stub_llm(monkeypatch, '[{"index": 1, "score": 1}, {"index": 2, "score": 9}]')
    out = rerank("q", [_c("A"), _c("B")])  # no top_k -> uses config (1)
    assert [r.chunk_id for r in out] == ["B"]