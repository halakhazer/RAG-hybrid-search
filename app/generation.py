"""Grounded answer generation.

Numbers the retrieved chunks as sources, hands them to the LLM with a grounding
system prompt, and returns the answer together with the numbered sources it was
allowed to cite. 
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from app.llm import complete
from app.prompts import load_prompt
from app.stores.base import RetrievedChunk

logger = logging.getLogger(__name__)

_MAX_TOKENS = 1024
_NO_CONTEXT_MESSAGE = (
    "The provided documents do not contain enough information to answer this."
)


@dataclass
class Source:
    """A numbered passage offered to the model as citable context."""

    number: int             # 1-based citation number, e.g. [1]
    chunk_id: str
    text: str
    source: str | None = None
    section: str | None = None
    page: int | None = None


@dataclass
class GeneratedAnswer:
    """The model's answer plus the sources it was given to cite."""

    answer: str
    sources: list[Source]


def number_sources(chunks: list[RetrievedChunk]) -> list[Source]:
    """Number retrieved chunks 1..N as citable sources."""
    return [
        Source(
            number=number,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            source=chunk.source,
            section=chunk.section,
            page=chunk.page,
        )
        for number, chunk in enumerate(chunks, start=1)
    ]


def _source_label(source: Source) -> str:
    label = source.source or "unknown"
    if source.section:
        label += f" > {source.section}"
    if source.page:
        label += f" (p.{source.page})"
    return label


def _build_user_message(query: str, sources: list[Source]) -> str:
    blocks = [
        f"[{source.number}] ({_source_label(source)})\n{source.text}"
        for source in sources
    ]
    context = "\n\n".join(blocks)
    return f"Question: {query}\n\nContext passages:\n{context}"


def generate_answer(query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
    """Generate a grounded answer that cites the numbered chunks by [n].

    With no chunks there is nothing to ground on, so we return the standard
    not-enough-information message without calling the model.
    """
    sources = number_sources(chunks)
    if not sources:
        return GeneratedAnswer(answer=_NO_CONTEXT_MESSAGE, sources=[])

    answer = complete(
        _build_user_message(query, sources),
        system=load_prompt("answer"),
        max_tokens=_MAX_TOKENS,
    )
    logger.info("Generated answer for %r over %d source(s)", query, len(sources))
    return GeneratedAnswer(answer=answer.strip(), sources=sources)