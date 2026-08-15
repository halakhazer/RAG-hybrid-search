"""OpenAI embeddings wrapper.

Single responsibility: turn text into embedding vectors with the configured
model. Both the indexer and the query path call through here, so the embedding
model and batching live in exactly one place.
"""
from __future__ import annotations

import logging

from openai import OpenAI

from app.config import settings

logger = logging.getLogger(__name__)

_BATCH_SIZE = 100

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Lazily create a reusable module-level OpenAI client."""
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set; add it to your .env to embed text."
            )
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts in batches. Output order matches input order."""
    if not texts:
        return []

    client = _get_client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _BATCH_SIZE):
        batch = texts[start : start + _BATCH_SIZE]
        response = client.embeddings.create(
            model=settings.embedding_model, input=batch
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)

    logger.info("Embedded %d text(s) with %s", len(texts), settings.embedding_model)
    return vectors


def embed_query(text: str) -> list[float]:
    """Embed a single query string into one vector."""
    return embed_texts([text])[0]