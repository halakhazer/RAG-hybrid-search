"""Per-case evaluation metrics.

Pure scoring functions used by the eval runner:

* retrieval_hit / retrieval_recall - did retrieval surface the expected sources?
* citation_accuracy                - share of citations that hold up.
* abstain_correct                  - did the system answer / refuse as it should?
* answer_correct                   - LLM-judged correctness vs the reference answer.

Retrieval and abstain metrics are deterministic; answer correctness uses an LLM
judge, so it is best-effort and returns None if the call or parsing fails.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable

from app.citations import Citation
from app.llm import complete
from app.prompts import load_prompt

logger = logging.getLogger(__name__)

_MAX_TOKENS = 64


def retrieval_hit(retrieved_sources: Iterable[str], expected_sources: list[str]) -> bool:
    """True if every expected source appears among the retrieved sources."""
    if not expected_sources:
        return False  # not applicable; the caller should skip these cases
    retrieved = set(retrieved_sources)
    return all(source in retrieved for source in expected_sources)


def retrieval_recall(retrieved_sources: Iterable[str], expected_sources: list[str]) -> float:
    """Fraction of expected sources that were retrieved."""
    if not expected_sources:
        return 0.0
    retrieved = set(retrieved_sources)
    found = sum(1 for source in expected_sources if source in retrieved)
    return found / len(expected_sources)


def citation_accuracy(citations: list[Citation]) -> float | None:
    """Share of assessed citations that are valid and supported.

    Assessed = every citation we can judge: invalid ones (which count against
    accuracy, since a hallucinated [n] is a real error) plus valid ones the judge
    ruled on. Valid-but-unjudged citations (verification failed) are excluded.
    Returns None if nothing is assessable.
    """
    assessed = [c for c in citations if (not c.valid) or (c.supported is not None)]
    if not assessed:
        return None
    good = sum(1 for c in assessed if c.valid and c.supported)
    return good / len(assessed)


def abstain_correct(low_confidence: bool, answerable: bool) -> bool:
    """Did the system abstain exactly when it should?

    Answerable questions should be answered (not low-confidence); unanswerable ones
    should be refused (low-confidence).
    """
    return low_confidence == (not answerable)


def _parse_correct(raw: str) -> bool | None:
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    value = data.get("correct")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return None


def answer_correct(question: str, reference_answer: str, answer: str) -> bool | None:
    """LLM-judged: does the answer convey the same key facts as the reference?

    Returns None if the judge call fails or its output can't be parsed.
    """
    user = (
        f"Question: {question}\n\n"
        f"Reference answer: {reference_answer}\n\n"
        f"Candidate answer: {answer}"
    )
    try:
        raw = complete(
            user, system=load_prompt("judge_correctness"), max_tokens=_MAX_TOKENS
        )
    except Exception:  # noqa: BLE001 - judging is best-effort, never fatal
        logger.exception("Correctness judge call failed")
        return None
    return _parse_correct(raw)