"""Answer pipeline: retrieve -> generate -> verify -> score, into one result.

Composes the whole system for a single question and computes a confidence score
from the retrieval confidence and citation coverage If retrieval is too weak, 
it returns a not-found response instead of generating a confident answer.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from app.citations import Citation, verify_citations
from app.config import settings
from app.generation import (
    NO_CONTEXT_MESSAGE,
    Source,
    generate_answer,
    number_sources,
)
from app.retrieval import HybridRetriever
from app.stores.base import RetrievedChunk

logger = logging.getLogger(__name__)

# Reranker relevance scores are on a 0..10 scale; used to normalize to [0, 1].
_RERANK_MAX_SCORE = 10.0

_NOT_FOUND_MESSAGE = (
    "I couldn't find enough relevant information in the indexed documents to answer "
    "this confidently. You may want to check the sources listed below or rephrase "
    "the question."
)


@dataclass
class Confidence:
    """The confidence breakdown for an answer, each component in [0, 1]."""

    retrieval: float | None  # relevance of the chunks; None if not reranked
    coverage: float      # share of citations that are supported
    composite: float     # combined score


@dataclass
class AnswerResult:
    """Everything the caller (e.g. the API) needs about one answered question."""

    answer: str
    sources: list[Source]
    citations: list[Citation]
    confidence: Confidence
    low_confidence: bool


def _retrieval_confidence(chunks: list[RetrievedChunk]) -> float | None:
    """Relevance of the *best* reranked chunk, normalized to [0, 1].

    Returns None when the reranker fell back to fusion order: RRF scores are on a
    different scale and say nothing about absolute relevance.
    """
    if not chunks:
        return 0.0
    if not any(chunk.retriever == "reranked" for chunk in chunks):
        return None
    top_score = max(chunk.score for chunk in chunks)
    return max(0.0, min(top_score / _RERANK_MAX_SCORE, 1.0))


def _citation_coverage(citations: list[Citation]) -> float:
    """Share of structurally valid citations that the judge marked supported."""
    valid = [c for c in citations if c.valid]
    if not valid:
        return 0.0
    supported = sum(1 for c in valid if c.supported)
    return supported / len(valid)


def _composite(retrieval: float | None, coverage: float) -> float:
    """Combine the two confidence signals with equal weight.

    With no retrieval signal, citation coverage is all there is to go on.
    """
    if retrieval is None:
        return coverage
    return 0.5 * retrieval + 0.5 * coverage


def answer_question(query: str, retriever: HybridRetriever | None = None) -> AnswerResult:
    """Run the full pipeline for one question and return a scored, cited answer."""
    retriever = retriever or HybridRetriever()
    chunks = retriever.retrieve(query)
    retrieval = _retrieval_confidence(chunks)

    # Not-found gate: nothing retrieved, or the best matches are too weak. Return a
    # structured refusal (with the sources we did check) instead of hallucinating.
    # The gate is skipped without a relevance score; generation can still decline.
    if not chunks or (
        retrieval is not None and retrieval < settings.retrieval_confidence_threshold
    ):
        logger.info("Low retrieval confidence (%.2f) for %r; returning not-found", retrieval, query)
        return AnswerResult(
            answer=_NOT_FOUND_MESSAGE,
            sources=number_sources(chunks),
            citations=[],
            confidence=Confidence(retrieval=retrieval, coverage=0.0, composite=_composite(retrieval, 0.0)),
            low_confidence=True,
        )

    generated = generate_answer(query, chunks)
    citations = verify_citations(generated.answer, generated.sources)
    coverage = _citation_coverage(citations)
    composite = _composite(retrieval, coverage)
    # A declined or uncited answer is never confident, however good retrieval was.
    declined = NO_CONTEXT_MESSAGE in generated.answer
    uncited = not any(c.valid for c in citations)

    return AnswerResult(
        answer=generated.answer,
        sources=generated.sources,
        citations=citations,
        confidence=Confidence(retrieval=retrieval, coverage=coverage, composite=composite),
        low_confidence=(
            declined
            or uncited
            or composite < settings.retrieval_confidence_threshold
        ),
    )