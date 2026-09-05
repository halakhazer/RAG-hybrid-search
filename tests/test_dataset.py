"""Tests for the golden-set loader and validation."""
from __future__ import annotations

import json

import pytest

from eval.dataset import EvalCase, _parse_case, load_cases


def test_real_golden_set_loads_and_is_well_formed():
    cases = load_cases()
    assert len(cases) >= 20
    assert len({c.id for c in cases}) == len(cases)  # ids unique
    types = {c.type for c in cases}
    assert {"lookup", "multi_hop", "no_answer", "ambiguous"} <= types


def test_no_answer_cases_are_unanswerable_with_no_sources():
    for case in load_cases():
        if case.type == "no_answer":
            assert case.answerable is False
            assert case.expected_sources == []


def test_parse_rejects_missing_field():
    with pytest.raises(ValueError, match="missing required field"):
        _parse_case({"id": "x", "type": "lookup", "question": "q?"})  # no 'answerable'


def test_parse_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown case type"):
        _parse_case({"id": "x", "type": "trivia", "question": "q?", "answerable": True})


def test_parse_requires_sources_for_lookup():
    with pytest.raises(ValueError, match="expected_sources"):
        _parse_case({"id": "x", "type": "lookup", "question": "q?", "answerable": True})


def test_load_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text(json.dumps([
        {"id": "a", "type": "no_answer", "question": "q1", "answerable": False},
        {"id": "a", "type": "no_answer", "question": "q2", "answerable": False},
    ]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case ids"):
        load_cases(path)