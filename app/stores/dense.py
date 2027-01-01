"""Dense vector store backed by ChromaDB (embedded, persistent).

Chunks are embedded with the OpenAI wrapper and upserted by ``chunk_id`` so
re-indexing the same content overwrites rather than duplicates. Queries embed
the question and return the nearest chunks by cosine similarity.
"""
from __future__ import annotations

import logging
from pathlib import Path

import chromadb

from app.chunking import Chunk
from app.config import settings
from app.embeddings import embed_query, embed_texts
from app.stores.base import RetrievedChunk, is_stale

logger = logging.getLogger(__name__)

_COLLECTION_METADATA = {"hnsw:space": "cosine"}


class DenseStore:
    """Thin wrapper over a persistent Chroma collection."""

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection, metadata=_COLLECTION_METADATA
        )

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and upsert chunks. Upsert-by-id keeps re-indexing idempotent."""
        if not chunks:
            return
        embeddings = embed_texts([chunk.text for chunk in chunks])
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.as_metadata() for chunk in chunks],
        )
        logger.info("Dense store upserted %d chunk(s)", len(chunks))

    def prune(self, root: Path, keep_ids: set[str]) -> None:
        """Delete chunks under ``root`` whose ids are not in ``keep_ids``."""
        stored = self._collection.get(include=["metadatas"])
        stale = [
            chunk_id
            for chunk_id, metadata in zip(stored["ids"], stored["metadatas"])
            if is_stale(chunk_id, metadata, root, keep_ids)
        ]
        if stale:
            self._collection.delete(ids=stale)
            logger.info("Dense store pruned %d stale chunk(s)", len(stale))

    def query(self, text: str, k: int) -> list[RetrievedChunk]:
        """Return the ``k`` nearest chunks to ``text`` by cosine similarity."""
        if self._collection.count() == 0:
            return []
        vector = embed_query(text)
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return self._to_retrieved(result)

    def count(self) -> int:
        """Number of chunks currently indexed."""
        return self._collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection (used by ``--reset`` on ingest)."""
        self._client.delete_collection(settings.chroma_collection)
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection, metadata=_COLLECTION_METADATA
        )
        logger.info("Dense store reset")

    @staticmethod
    def _to_retrieved(result: dict) -> list[RetrievedChunk]:
        """Convert a single-query Chroma result into RetrievedChunks.

        Chroma returns one list per query; we issue one query, so we read row 0.
        With cosine space, similarity = 1 - distance.
        """
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            metadata = metadata or {}
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    score=1.0 - distance,
                    retriever="dense",
                    source=metadata.get("source"),
                    section=metadata.get("section"),
                    page=metadata.get("page"),
                    chunk_strategy=metadata.get("chunk_strategy"),
                )
            )
        return retrieved