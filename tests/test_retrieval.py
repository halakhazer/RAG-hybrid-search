"""Tests for RRF fusion and the hybrid retriever."""
from __future__ import annotations

from app.config import settings
from app.retrieval import HybridRetriever, reciprocal_rank_fusion
from app.stores.base import RetrievedChunk


def _r(chunk_id: str, retriever: str = "dense") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, text=f"text-{chunk_id}", score=0.0, retriever=retriever
    )


def _lists(dense_ids, sparse_ids):
    dense = [_r(i, "dense") for i in dense_ids]
    sparse = [_r(i, "sparse") for i in sparse_ids]
    return dense, sparse


def test_chunk_in_both_lists_beats_single_list_top():
    dense, sparse = _lists(["A", "B", "C"], ["B", "D"])
    fused = reciprocal_rank_fusion(
        [(dense, 0.7), (sparse, 0.3)], rrf_k=60, top_n=10
    )
    # B is dense-rank-2 AND sparse-rank-1, so it outranks dense-rank-1 A.
    assert fused[0].chunk_id == "B"
    assert fused[0].retriever == "hybrid"


def test_weights_shift_the_ranking():
    dense, sparse = _lists(["X"], ["Y"])  # each appears in exactly one list, both rank 1
    sparse_heavy = reciprocal_rank_fusion([(dense, 0.1), (sparse, 0.9)], rrf_k=60, top_n=10)
    dense_heavy = reciprocal_rank_fusion([(dense, 0.9), (sparse, 0.1)], rrf_k=60, top_n=10)
    assert sparse_heavy[0].chunk_id == "Y"
    assert dense_heavy[0].chunk_id == "X"


def test_top_n_limits_results():
    dense, sparse = _lists(["A", "B", "C", "D"], ["E", "F"])
    fused = reciprocal_rank_fusion([(dense, 0.5), (sparse, 0.5)], rrf_k=60, top_n=3)
    assert len(fused) == 3


def test_empty_lists_return_empty():
    assert reciprocal_rank_fusion([([], 0.7), ([], 0.3)], rrf_k=60, top_n=5) == []


def test_score_is_sum_of_contributions():
    dense, sparse = _lists(["B"], ["B"])  # B is rank 1 in both
    fused = reciprocal_rank_fusion([(dense, 0.7), (sparse, 0.3)], rrf_k=60, top_n=1)
    expected = 0.7 / 61 + 0.3 / 61
    assert abs(fused[0].score - expected) < 1e-9


class _FakeStore:
    def __init__(self, results):
        self._results = results

    def query(self, query, k):
        return self._results[:k]


def test_hybrid_retriever_fuses_both_stores(monkeypatch):
    monkeypatch.setattr(settings, "rerank_top_n", 10)
    dense = _FakeStore([_r("A", "dense"), _r("B", "dense")])
    sparse = _FakeStore([_r("B", "sparse"), _r("C", "sparse")])
    retriever = HybridRetriever(dense=dense, sparse=sparse)
    fused = retriever.search("anything")
    ids = {r.chunk_id for r in fused}
    assert ids == {"A", "B", "C"}
    assert all(r.retriever == "hybrid" for r in fused)
    assert fused[0].chunk_id == "B"  # only chunk in both -> top