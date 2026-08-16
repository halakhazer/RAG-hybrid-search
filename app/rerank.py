"""LLM-as-judge reranker: a precision second pass over the fused candidates.

The fused candidates are sent to the model in a single call; it scores each on
relevance to the query, and we keep the top ``final_top_k``.
"""
from __future__ import annotations

import json
import logging

from app.config import settings
from app.llm import complete
from app.prompts import load_prompt
from app.stores.base import RetrievedChunk

logger = logging.getLogger(__name__)

_MAX_TOKENS = 512


def _build_user_message(query: str, candidates: list[RetrievedChunk]) -> str:
    lines = [f"Question: {query}", "", "Candidate passages:"]
    for number, candidate in enumerate(candidates, start=1):
        lines.append(f"[{number}] {candidate.text}")
    return "\n".join(lines)


def _parse_scores(raw: str, count: int) -> dict[int, float] | None:
    """Parse the model's JSON array into {1-based index: score}, or None on failure."""
    text = raw.strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None

    scores: dict[int, float] = {}
    for item in data:
        try:
            index = int(item["index"])
            score = float(item["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= index <= count:
            scores[index] = score
    return scores or None


def rerank(
    query: str, candidates: list[RetrievedChunk], top_k: int | None = None
) -> list[RetrievedChunk]:
    """Rerank fused candidates by LLM-judged relevance; keep the top ``top_k``.

    Falls back to the incoming (fusion) order if the LLM call fails or returns
    output we can't parse.
    """
    top_k = top_k or settings.final_top_k
    reranked: list[RetrievedChunk] = []

    if not candidates:
        return []

    try:
        raw = complete(
            _build_user_message(query, candidates),
            system=load_prompt("rerank"),
            max_tokens=_MAX_TOKENS,
        )
    except Exception:  # noqa: BLE001 - never fail retrieval because the judge errored
        logger.exception("Reranker LLM call failed; falling back to fusion order")
        return candidates[:top_k]

    scores = _parse_scores(raw, len(candidates))
    if scores is None:
        logger.warning("Reranker output unparseable; falling back to fusion order")
        return candidates[:top_k]

    # Sort by judged score (missing -> last); stable, so fusion order breaks ties.
    ordered = sorted(
        enumerate(candidates),
        key=lambda pair: scores.get(pair[0] + 1, float("-inf")),
        reverse=True,
    )
    
    for position, candidate in ordered[:top_k]:
        reranked.append(
            RetrievedChunk(
                chunk_id=candidate.chunk_id,
                text=candidate.text,
                score=scores.get(position + 1, candidate.score),
                retriever="reranked",
                source=candidate.source,
                section=candidate.section,
                page=candidate.page,
                chunk_strategy=candidate.chunk_strategy,
            )
        )
    return reranked