"""Tests for eval metrics with a stubbed judge."""
from __future__ import annotations

import pytest

import eval.metrics as metrics
from app.citations import Citation
from eval.metrics import (
    abstain_correct,
    answer_correct,
    citation_accuracy,
    retrieval_hit,
    retrieval_recall,
)


def _cite(valid=True, supported=True):
    return Citation(number=1, valid=valid, supported=supported)


# --- retrieval ---

def test_retrieval_hit_all_present():
    assert retrieval_hit({"a.md", "b.md"}, ["a.md"]) is True
    assert retrieval_hit({"a.md", "b.md"}, ["a.md", "b.md"]) is True


def test_retrieval_hit_missing_one():
    assert retrieval_hit({"a.md"}, ["a.md", "b.md"]) is False


def test_retrieval_hit_no_expected_is_false():
    assert retrieval_hit({"a.md"}, []) is False


def test_retrieval_recall_fraction():
    assert retrieval_recall({"a.md"}, ["a.md", "b.md"]) == 0.5
    assert retrieval_recall({"a.md", "b.md"}, ["a.md", "b.md"]) == 1.0
    assert retrieval_recall(set(), []) == 0.0


# --- citation accuracy ---

def test_citation_accuracy_mix():
    cites = [_cite(valid=True, supported=True), _cite(valid=True, supported=False)]
    assert citation_accuracy(cites) == 0.5


def test_citation_accuracy_invalid_counts_against():
    cites = [_cite(valid=True, supported=True), Citation(number=2, valid=False, supported=None)]
    assert citation_accuracy(cites) == 0.5


def test_citation_accuracy_none_when_unassessable():
    assert citation_accuracy([]) is None
    assert citation_accuracy([Citation(number=1, valid=True, supported=None)]) is None


# --- abstain ---

@pytest.mark.parametrize("low_conf,answerable,expected", [
    (False, True, True),    # answerable, answered -> correct
    (True, True, False),    # answerable, wrongly refused -> wrong
    (True, False, True),    # unanswerable, refused -> correct
    (False, False, False),  # unanswerable, wrongly answered -> wrong
])
def test_abstain_correct(low_conf, answerable, expected):
    assert abstain_correct(low_conf, answerable) is expected


# --- answer correctness (stubbed judge) ---

def _stub(monkeypatch, response):
    monkeypatch.setattr(metrics, "load_prompt", lambda name: "SYSTEM")
    def fake(user, system=None, max_tokens=64):
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(metrics, "complete", fake)


def test_answer_correct_true(monkeypatch):
    _stub(monkeypatch, '{"correct": true}')
    assert answer_correct("q", "ref", "ans") is True


def test_answer_correct_false(monkeypatch):
    _stub(monkeypatch, 'Verdict: {"correct": false}')
    assert answer_correct("q", "ref", "ans") is False


def test_answer_correct_string_bool(monkeypatch):
    _stub(monkeypatch, '{"correct": "false"}')
    assert answer_correct("q", "ref", "ans") is False


def test_answer_correct_unparseable_returns_none(monkeypatch):
    _stub(monkeypatch, "no json here")
    assert answer_correct("q", "ref", "ans") is None


def test_answer_correct_llm_failure_returns_none(monkeypatch):
    _stub(monkeypatch, RuntimeError("down"))
    assert answer_correct("q", "ref", "ans") is None