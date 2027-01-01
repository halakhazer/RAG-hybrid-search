"""Sparse keyword store using BM25 (rank_bm25).

Catches exact keyword matches that dense semantic search can miss. 
rank_bm25 keeps its index in memory only, so we persist the chunk 
corpus as JSON and rebuild the index on load and after every change. 
Stays in sync with the dense store by indexing the same chunks.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.chunking import Chunk
from app.config import settings
from app.stores.base import RetrievedChunk, is_stale

logger = logging.getLogger(__name__)

# A token starts with a letter/digit and may contain '_' and '-', so identifiers
# like ATLAS-429 and ATLAS_TIMEOUT_MS survive as single searchable tokens.
_TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9_\-]*")


def _tokenize(text: str) -> list[str]:
    """Lowercase and split into tokens, preserving technical identifiers."""
    return _TOKEN_PATTERN.findall(text.lower())


class SparseStore:
    """BM25 index over the chunk corpus, persisted as JSON."""

    def __init__(self) -> None:
        self._path = Path(settings.bm25_persist_dir) / "corpus.json"
        self._records: list[dict] = []
        self._corpus_tokens: list[set[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            self._records = json.loads(self._path.read_text(encoding="utf-8"))
            self._rebuild()

    def _rebuild(self) -> None:
        """Rebuild the in-memory BM25 index and token sets from the records."""
        if self._records:
            corpus = [_tokenize(record["text"]) for record in self._records]
            self._corpus_tokens = [set(tokens) for tokens in corpus]
            self._bm25 = BM25Okapi(corpus)
        else:
            self._corpus_tokens = []
            self._bm25 = None

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._records, ensure_ascii=False), encoding="utf-8"
        )

    def add(self, chunks: list[Chunk]) -> None:
        """Upsert chunks by ``chunk_id``, then rebuild and persist the index."""
        if not chunks:
            return
        index_by_id = {rec["chunk_id"]: i for i, rec in enumerate(self._records)}
        for chunk in chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.as_metadata(),
            }
            existing = index_by_id.get(chunk.chunk_id)
            if existing is None:
                index_by_id[chunk.chunk_id] = len(self._records)
                self._records.append(record)
            else:
                self._records[existing] = record
        self._rebuild()
        self._persist()
        logger.info("Sparse store now holds %d chunk(s)", len(self._records))

    def prune(self, root: Path, keep_ids: set[str]) -> None:
        """Delete chunks under ``root`` whose ids are not in ``keep_ids``."""
        kept = [
            record
            for record in self._records
            if not is_stale(record["chunk_id"], record.get("metadata"), root, keep_ids)
        ]
        removed = len(self._records) - len(kept)
        if removed:
            self._records = kept
            self._rebuild()
            self._persist()
            logger.info("Sparse store pruned %d stale chunk(s)", removed)

    def query(self, text: str, k: int) -> list[RetrievedChunk]:
        """Return up to ``k`` chunks that share a term with the query, ranked by BM25.

        Candidates are filtered by *token presence* (the chunk actually contains a
        query term) rather than by score sign, BM25's IDF can be negative for
        common terms, so a positive score isn't a reliable "is this a match" test.
        """
        if self._bm25 is None:
            return []
        query_tokens = _tokenize(text)
        if not query_tokens:
            return []

        query_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)
        candidates = [
            i for i in range(len(self._records)) if query_set & self._corpus_tokens[i]
        ]
        candidates.sort(key=lambda i: scores[i], reverse=True)
        return [
            self._to_retrieved(self._records[i], float(scores[i]))
            for i in candidates[:k]
        ]

    def count(self) -> int:
        """Number of chunks currently indexed."""
        return len(self._records)

    def reset(self) -> None:
        """Clear all records and remove the persisted file."""
        self._records = []
        self._corpus_tokens = []
        self._bm25 = None
        if self._path.exists():
            self._path.unlink()
        logger.info("Sparse store reset")

    @staticmethod
    def _to_retrieved(record: dict, score: float) -> RetrievedChunk:
        metadata = record.get("metadata") or {}
        return RetrievedChunk(
            chunk_id=record["chunk_id"],
            text=record["text"],
            score=score,
            retriever="sparse",
            source=metadata.get("source"),
            section=metadata.get("section"),
            page=metadata.get("page"),
            chunk_strategy=metadata.get("chunk_strategy"),
        )