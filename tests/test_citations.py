"""Tests for citation verification with a stubbed judge."""
from __future__ import annotations

import pytest

import app.citations as citations
from app.citations import Citation, extract_citation_numbers, verify_citations
from app.generation import Source


def _src(number: int, text: str, source="doc.md", section=None, page=None) -> Source:
    return Source(
        number=number, chunk_id=f"c{number}", text=text,
        source=source, section=section, page=page,
    )


@pytest.fixture(autouse=True)
def stub_prompt(monkeypatch):
    monkeypatch.setattr(citations, "load_prompt", lambda name: "SYSTEM")


def _stub_judge(monkeypatch, response):
    def fake_complete(user, system=None, max_tokens=512):
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(citations, "complete", fake_complete)


def test_extract_citation_numbers_distinct_in_order():
    assert extract_citation_numbers("a [2] b [1] c [2] d [3]") == [2, 1, 3]


def test_supported_and_unsupported_are_judged(monkeypatch):
    _stub_judge(monkeypatch, '[{"index": 1, "supported": true}, {"index": 2, "supported": false}]')
    answer = "PTO is 22 days [1]. VPN expires after 8 hours [2]."
    sources = [_src(1, "Employees accrue 22 days of vacation."), _src(2, "The profile expires after 8 hours.")]
    result = verify_citations(answer, sources)
    by_num = {c.number: c for c in result}
    assert by_num[1].valid and by_num[1].supported is True
    assert by_num[2].valid and by_num[2].supported is False


def test_invalid_citation_is_flagged(monkeypatch):
    _stub_judge(monkeypatch, "[]")
    answer = "Something citing a missing source [5]."
    result = verify_citations(answer, [_src(1, "only one source")])
    assert result == [Citation(number=5, valid=False, supported=None)]


def test_snippet_is_truncated(monkeypatch):
    _stub_judge(monkeypatch, '[{"index": 1, "supported": true}]')
    long_text = "x" * 500
    result = verify_citations("Claim [1].", [_src(1, long_text)])
    assert len(result[0].snippet) <= 240


def test_no_citations_returns_empty(monkeypatch):
    _stub_judge(monkeypatch, "[]")
    assert verify_citations("An answer with no citations at all.", [_src(1, "text")]) == []


def test_judge_failure_leaves_supported_none(monkeypatch):
    _stub_judge(monkeypatch, RuntimeError("api down"))
    result = verify_citations("Claim [1].", [_src(1, "text")])
    assert result[0].valid is True
    assert result[0].supported is None  # structurally valid, but unjudged


def test_string_boolean_is_parsed(monkeypatch):
    _stub_judge(monkeypatch, '[{"index": 1, "supported": "false"}]')
    result = verify_citations("Claim [1].", [_src(1, "text")])
    assert result[0].supported is False  # not truthy-string bug


def test_marker_after_period_belongs_to_the_preceding_sentence():
    pairs = citations._claim_pairs("You get 22 days. [1] Five carry over. [2]", {1, 2})
    assert pairs == [("You get 22 days.", 1), ("Five carry over.", 2)]


def test_grouped_markers_are_parsed():
    assert extract_citation_numbers("Both apply [1, 2]. Also [3,1].") == [1, 2, 3]
    assert citations._claim_pairs("Both apply. [1, 2]", {1, 2}) == [
        ("Both apply.", 1), ("Both apply.", 2),
    ]
