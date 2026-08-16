"""Shared types for retrieval stores."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    """A chunk returned by a retriever, with its score and provenance.

    ``score`` is retriever-specific (cosine similarity for dense, BM25 score for
    sparse) and is only comparable *within* one retriever. The fusion layer 
    combines results by rank, not by raw score.
    """

    chunk_id: str
    text: str
    score: float
    retriever: str                  # "dense" | "sparse"
    source: str | None = None
    section: str | None = None
    page: int | None = None
    chunk_strategy: str | None = None