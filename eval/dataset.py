"""Load and validate the golden evaluation set.

Each case has a type (lookup, multi_hop, no_answer, ambiguous), whether it 
is answerable, the source files the answer should come from, and a reference 
answer for judging.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_GOLDEN_PATH = Path(__file__).resolve().parent / "golden.json"
_VALID_TYPES = {"lookup", "multi_hop", "no_answer", "ambiguous"}
_SOURCED_TYPES = {"lookup", "multi_hop"}


@dataclass
class EvalCase:
    """One golden question and everything needed to score the system's answer."""

    id: str
    type: str
    question: str
    answerable: bool
    expected_sources: list[str]
    reference_answer: str


def _parse_case(item: dict) -> EvalCase:
    try:
        case = EvalCase(
            id=item["id"],
            type=item["type"],
            question=item["question"],
            answerable=bool(item["answerable"]),
            expected_sources=list(item.get("expected_sources", [])),
            reference_answer=item.get("reference_answer", ""),
        )
    except KeyError as exc:
        raise ValueError(f"Eval case missing required field: {exc}") from exc

    if case.type not in _VALID_TYPES:
        raise ValueError(f"Unknown case type {case.type!r} for id {case.id!r}")
    if case.type in _SOURCED_TYPES and not case.expected_sources:
        raise ValueError(f"Case {case.id!r} ({case.type}) needs expected_sources")
    return case


def load_cases(path: str | Path | None = None) -> list[EvalCase]:
    """Load and validate all golden cases, raising ValueError on any problem."""
    path = Path(path) if path else _GOLDEN_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Golden set must be a JSON array of cases.")

    cases = [_parse_case(item) for item in raw]

    ids = [case.id for case in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate case ids in golden set: {duplicates}")
    return cases