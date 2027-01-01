"""Citation verification.

Parses the [n] markers the model emitted, checks each points at a real source
(structural verification), then asks an LLM judge whether the cited passage
actually supports the sentence it is attached to (support verification). Produces
a list of Citation records used for display and for the confidence score.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from app.generation import Source
from app.llm import complete
from app.prompts import load_prompt

logger = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITATIONS = re.compile(rf"^(?:{_CITATION_PATTERN.pattern}\s*)+")
_SNIPPET_CHARS = 240
_MAX_TOKENS = 512


@dataclass
class Citation:
    """One [n] marker from the answer, with its provenance and verification status."""

    number: int
    valid: bool                  # structural: maps to a real source
    supported: bool | None       # LLM-judged; None if invalid or not judged
    chunk_id: str | None = None
    source: str | None = None
    section: str | None = None
    page: int | None = None
    snippet: str = ""


def extract_citation_numbers(text: str) -> list[int]:
    """Return the distinct [n] numbers in the text, in first-appearance order."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_PATTERN.finditer(text):
        for number in map(int, match.group(1).split(",")):
            if number not in seen:
                seen.add(number)
                ordered.append(number)
    return ordered


def _sentences(answer: str) -> list[str]:
    """Split into sentences, keeping markers written after the period with theirs."""
    sentences: list[str] = []
    for piece in _SENTENCE_SPLIT.split(answer.strip()):
        leading = _LEADING_CITATIONS.match(piece)
        if leading and sentences:
            sentences[-1] += " " + leading.group().strip()
            piece = piece[leading.end():]
        if piece:
            sentences.append(piece)
    return sentences


def _claim_pairs(answer: str, valid_numbers: set[int]) -> list[tuple[str, int]]:
    """Pair each sentence's claim text with each valid citation number it carries."""
    pairs: list[tuple[str, int]] = []
    for sentence in _sentences(answer):
        claim = _CITATION_PATTERN.sub("", sentence).strip()
        if not claim:
            continue
        for number in extract_citation_numbers(sentence):
            if number in valid_numbers:
                pairs.append((claim, number))
    return pairs


def _parse_support(raw: str, count: int) -> dict[int, bool] | None:
    """Parse the judge's JSON into {1-based item index: supported}, or None."""
    result: dict[int, bool] = {}
    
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

    for item in data:
        try:
            index = int(item["index"])
            raw_value = item["supported"]
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(raw_value, bool):
            supported = raw_value
        elif isinstance(raw_value, str):
            supported = raw_value.strip().lower() == "true"
        else:
            continue
        if 1 <= index <= count:
            result[index] = supported
    return result or None


def _judge_support(
    pairs: list[tuple[str, int]], source_by_number: dict[int, Source]
) -> dict[int, bool]:
    """Ask the LLM which (claim, source) pairs hold. Returns {1-based pair index: bool}."""
    if not pairs:
        return {}
    blocks = []
    for position, (claim, number) in enumerate(pairs, start=1):
        source = source_by_number[number]
        blocks.append(f"[{position}]\nClaim: {claim}\nSource: {source.text}")
    try:
        raw = complete(
            "\n\n".join(blocks), system=load_prompt("verify"), max_tokens=_MAX_TOKENS
        )
    except Exception:  # noqa: BLE001 - verification is best-effort, never fatal
        logger.exception("Citation verification call failed; leaving citations unjudged")
        return {}
    return _parse_support(raw, len(pairs)) or {}


def verify_citations(answer: str, sources: list[Source]) -> list[Citation]:
    """Verify every [n] in the answer structurally and by LLM-judged support."""
    source_by_number = {source.number: source for source in sources}
    used_numbers = extract_citation_numbers(answer)

    pairs = _claim_pairs(answer, set(source_by_number))
    support = _judge_support(pairs, source_by_number)
    citations: list[Citation] = []

    judged_by_number: dict[int, list[bool]] = {}
    for position, (_claim, number) in enumerate(pairs, start=1):
        if position in support:
            judged_by_number.setdefault(number, []).append(support[position])

    for number in used_numbers:
        source = source_by_number.get(number)
        if source is None:
            citations.append(Citation(number=number, valid=False, supported=None))
            continue
        judged = judged_by_number.get(number)
        supported = all(judged) if judged else None
        citations.append(
            Citation(
                number=number,
                valid=True,
                supported=supported,
                chunk_id=source.chunk_id,
                source=source.source,
                section=source.section,
                page=source.page,
                snippet=source.text[:_SNIPPET_CHARS].strip(),
            )
        )
    return citations