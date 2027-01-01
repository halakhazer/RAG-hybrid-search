"""Tests for the eval runner's aggregation."""
from __future__ import annotations

import pytest

import app.rerank as rerank_module
import eval.runner as runner
from app.citations import Citation
from app.generation import Source
from app.pipeline import AnswerResult, Confidence
from app.retrieval import HybridRetriever
from app.stores.base import RetrievedChunk
from eval.dataset import EvalCase
from eval.runner import evaluate_pipeline, evaluate_retrieval, format_retrieval_table


def _case(cid, ctype, answerable, sources, ref=""):
    return EvalCase(id=cid, type=ctype, question=f"q_{cid}", answerable=answerable,
                    expected_sources=sources, reference_answer=ref)


def _result(low_conf, citations=None):
    return AnswerResult(answer="ans", sources=[Source(1, "c", "t")], citations=citations or [],
                        confidence=Confidence(1.0, 1.0, 1.0), low_confidence=low_conf)


def test_evaluate_retrieval_scores_each_mode():
    cases = [
        _case("a", "lookup", True, ["doc1.md"]),
        _case("b", "lookup", True, ["doc2.md"]),
        _case("no", "no_answer", False, []),  # excluded (no expected_sources)
    ]

    def retrieve_fn(mode, query, k):
        if mode == "dense":
            return ["wrong.md"]
        return ["doc1.md", "doc2.md"]

    scores = evaluate_retrieval(cases, retrieve_fn, ("dense", "hybrid"), k=5)
    assert scores["dense"].n == 2
    assert scores["dense"].hit_rate == 0.0
    assert scores["hybrid"].hit_rate == 1.0
    assert scores["hybrid"].recall_at_k == 1.0


def test_evaluate_retrieval_partial_recall_multi_hop():
    cases = [_case("m", "multi_hop", True, ["a.md", "b.md"])]

    def retrieve_fn(mode, query, k):
        return ["a.md"]

    scores = evaluate_retrieval(cases, retrieve_fn, ("hybrid",), k=5)
    assert scores["hybrid"].recall_at_k == 0.5
    assert scores["hybrid"].hit_rate == 0.0


def test_evaluate_pipeline_aggregates(monkeypatch):
    monkeypatch.setattr(runner, "answer_correct", lambda q, ref, ans: True)
    cases = [
        _case("a", "lookup", True, ["doc1.md"], ref="r"),
        _case("no", "no_answer", False, [], ref="r"),
        _case("amb", "ambiguous", True, [], ref="r"),
    ]

    def answer_fn(query):
        if query == "q_no":
            return _result(low_conf=True)
        if query == "q_a":
            return _result(low_conf=False, citations=[Citation(1, valid=True, supported=True)])
        return _result(low_conf=False)

    score = evaluate_pipeline(cases, answer_fn)
    assert score.n == 3
    assert score.abstain_accuracy == 1.0
    assert score.answer_correct == 1.0
    assert score.citation_accuracy == 1.0


def test_format_table_contains_modes():
    scores = evaluate_retrieval(
        [_case("a", "lookup", True, ["d.md"])],
        lambda mode, q, k: ["d.md"],
        ("dense", "hybrid_rerank"),
        k=5,
    )
    table = format_retrieval_table(scores, 5)
    assert "dense" in table and "hybrid_rerank" in table and "recall@5" in table


@pytest.mark.parametrize("k", [1, 8])
def test_hybrid_rerank_honours_k(monkeypatch, k):
    chunks = [RetrievedChunk(str(i), "t", 0.0, "hybrid", source=f"{i}.md") for i in range(10)]
    hybrid = HybridRetriever(dense=object(), sparse=object())
    monkeypatch.setattr(hybrid, "search", lambda query: chunks)
    monkeypatch.setattr(rerank_module, "complete", lambda *a, **kw: "unparseable")
    retrieve = runner._make_retrieve_fn(None, None, hybrid)
    assert len(retrieve("hybrid_rerank", "q", k)) == k
