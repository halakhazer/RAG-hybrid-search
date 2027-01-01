"""Tests for the answer pipeline (retrieval/generation/verification stubbed)."""
from __future__ import annotations

import pytest

import app.pipeline as pipeline
from app.citations import Citation
from app.config import settings
from app.generation import GeneratedAnswer, Source
from app.pipeline import (
    _citation_coverage,
    _retrieval_confidence,
    answer_question,
)
from app.stores.base import RetrievedChunk


def _chunk(score: float, chunk_id="a") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="text", score=score, retriever="reranked")


class _FakeRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    def retrieve(self, query):
        return self._chunks


# --- confidence helpers ---

def test_retrieval_confidence_normalizes_and_clamps():
    assert _retrieval_confidence([]) == 0.0
    assert _retrieval_confidence([_chunk(8.0)]) == pytest.approx(0.8)
    assert _retrieval_confidence([_chunk(12.0)]) == 1.0  # clamped


def test_citation_coverage():
    cites = [
        Citation(number=1, valid=True, supported=True),
        Citation(number=2, valid=True, supported=False),
        Citation(number=3, valid=False, supported=None),  # invalid -> excluded
    ]
    assert _citation_coverage(cites) == 0.5
    assert _citation_coverage([]) == 0.0


# --- pipeline gating ---

def test_not_found_when_nothing_retrieved(monkeypatch):
    called = {"gen": 0}
    monkeypatch.setattr(pipeline, "generate_answer", lambda *a, **k: called.__setitem__("gen", 1))
    result = answer_question("q", retriever=_FakeRetriever([]))
    assert result.low_confidence is True
    assert "couldn't find enough" in result.answer
    assert called["gen"] == 0  # generation skipped


def test_not_found_when_retrieval_too_weak(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_confidence_threshold", 0.35)
    called = {"gen": 0}
    monkeypatch.setattr(pipeline, "generate_answer", lambda *a, **k: called.__setitem__("gen", 1))
    weak = [_chunk(1.0)]  # 0.1 normalized, below 0.35
    result = answer_question("q", retriever=_FakeRetriever(weak))
    assert result.low_confidence is True
    assert called["gen"] == 0


def test_normal_path_generates_verifies_and_scores(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_confidence_threshold", 0.35)
    src = Source(number=1, chunk_id="a", text="text")
    monkeypatch.setattr(
        pipeline, "generate_answer",
        lambda q, chunks: GeneratedAnswer(answer="Answer [1].", sources=[src]),
    )
    monkeypatch.setattr(
        pipeline, "verify_citations",
        lambda answer, sources: [Citation(number=1, valid=True, supported=True)],
    )
    result = answer_question("q", retriever=_FakeRetriever([_chunk(9.0)]))
    assert result.answer == "Answer [1]."
    assert result.confidence.retrieval == pytest.approx(0.9)
    assert result.confidence.coverage == 1.0
    assert result.confidence.composite == pytest.approx(0.95)
    assert result.low_confidence is False


def test_unsupported_citations_lower_confidence(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_confidence_threshold", 0.5)
    src = Source(number=1, chunk_id="a", text="text")
    monkeypatch.setattr(
        pipeline, "generate_answer",
        lambda q, chunks: GeneratedAnswer(answer="Answer [1].", sources=[src]),
    )
    monkeypatch.setattr(
        pipeline, "verify_citations",
        lambda answer, sources: [Citation(number=1, valid=True, supported=False)],
    )
    result = answer_question("q", retriever=_FakeRetriever([_chunk(8.0)]))
    # retrieval 0.8, coverage 0.0 -> composite 0.4 < 0.5 threshold
    assert result.confidence.coverage == 0.0
    assert result.low_confidence is True


def test_reranker_fallback_does_not_refuse_everything(monkeypatch):
    # Fusion (RRF) scores are ~0.016, not on the reranker's 0..10 scale.
    src = Source(number=1, chunk_id="a", text="text")
    monkeypatch.setattr(
        pipeline, "generate_answer",
        lambda q, chunks: GeneratedAnswer(answer="Answer [1].", sources=[src]),
    )
    monkeypatch.setattr(
        pipeline, "verify_citations",
        lambda answer, sources: [Citation(number=1, valid=True, supported=True)],
    )
    fused = RetrievedChunk(chunk_id="a", text="text", score=0.0164, retriever="hybrid")
    result = answer_question("q", retriever=_FakeRetriever([fused]))
    assert result.answer == "Answer [1]."
    assert result.confidence.retrieval is None
    assert result.confidence.composite == 1.0
    assert result.low_confidence is False


@pytest.mark.parametrize("answer,citations", [
    ("The provided documents do not contain enough information to answer this.", []),
    ("The provided documents do not contain enough information to answer this. [1]",
     [Citation(number=1, valid=True, supported=True)]),
    ("An answer that cites nothing.", []),
])
def test_declined_or_uncited_answer_is_low_confidence(monkeypatch, answer, citations):
    src = Source(number=1, chunk_id="a", text="text")
    monkeypatch.setattr(
        pipeline, "generate_answer",
        lambda q, chunks: GeneratedAnswer(answer=answer, sources=[src]),
    )
    monkeypatch.setattr(pipeline, "verify_citations", lambda a, s: citations)
    result = answer_question("q", retriever=_FakeRetriever([_chunk(9.0)]))
    assert result.low_confidence is True
