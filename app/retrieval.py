"""Hybrid retrieval: query the dense and sparse stores and fuse the results.
The reranker consumes the top candidates this module returns.
"""
from __future__ import annotations

import logging

from app.config import settings
from app.stores.base import RetrievedChunk
from app.stores.dense import DenseStore
from app.stores.sparse import SparseStore
from app.rerank import rerank

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[RetrievedChunk], float]],
    rrf_k: int,
    top_n: int,
) -> list[RetrievedChunk]:
    """Fuse weighted ranked lists into one ranking via RRF."""
    scores: dict[str, float] = {}
    payloads: dict[str, RetrievedChunk] = {}
    fused: list[RetrievedChunk] = []

    for results, weight in ranked_lists:
        for rank, item in enumerate(results, start=1):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + weight / (rrf_k + rank)
            payloads.setdefault(item.chunk_id, item)  

    ranked_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)

    for chunk_id in ranked_ids[:top_n]:
        base = payloads[chunk_id]
        fused.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=base.text,
                score=scores[chunk_id],
                retriever="hybrid",
                source=base.source,
                section=base.section,
                page=base.page,
                chunk_strategy=base.chunk_strategy,
            )
        )
    return fused


class HybridRetriever:
    """Runs dense + sparse retrieval and fuses them with RRF."""

    def __init__(
        self, dense: DenseStore | None = None, sparse: SparseStore | None = None
    ) -> None:
        self._dense = dense or DenseStore()
        self._sparse = sparse or SparseStore()

    def search(self, query: str, top_n: int | None = None) -> list[RetrievedChunk]:
        """Return the top n ``top_n`` fused candidates for ``query``.

        ``top_n`` defaults to ``rerank_top_n``, the size of the 
        candidate pool handed to the reranker.
        """
        top_n = top_n or settings.rerank_top_n
        dense_results = self._dense.query(query, settings.k_dense)
        sparse_results = self._sparse.query(query, settings.k_sparse)

        fused = reciprocal_rank_fusion(
            [
                (dense_results, settings.dense_weight),
                (sparse_results, settings.sparse_weight),
            ],
            rrf_k=settings.rrf_k,
            top_n=top_n,
        )
        logger.info(
            "Hybrid search: dense=%d sparse=%d -> fused=%d for %r",
            len(dense_results),
            len(sparse_results),
            len(fused),
            query,
        )
        return fused

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Full retrieval: hybrid search -> rerank -> top ``top_k`` chunks.

        ``top_k`` defaults to ``final_top_k``.
        """
        candidates = self.search(query)
        return rerank(query, candidates, top_k)