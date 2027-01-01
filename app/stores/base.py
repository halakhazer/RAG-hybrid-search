"""Shared types for retrieval stores."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def is_stale(chunk_id: str, metadata: dict | None, root: Path, keep_ids: set[str]) -> bool:
    """True if a stored chunk came from under ``root`` but is no longer produced."""
    path = (metadata or {}).get("path")
    return bool(path) and chunk_id not in keep_ids and Path(path).is_relative_to(root)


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