"""Tests for the HTTP API, with the pipeline stubbed."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.api as api
from app.citations import Citation
from app.generation import Source
from app.pipeline import AnswerResult, Confidence

client = TestClient(api.app)


def _result() -> AnswerResult:
    return AnswerResult(
        answer="22 days [1].",
        sources=[Source(number=1, chunk_id="/srv/corpus/h.md::0::0", text="22 days",
                        source="h.md", section="PTO")],
        citations=[Citation(number=1, valid=True, supported=True,
                            chunk_id="/srv/corpus/h.md::0::0", source="h.md",
                            section="PTO", snippet="22 days")],
        confidence=Confidence(retrieval=None, coverage=1.0, composite=1.0),
        low_confidence=False,
    )


def test_ask_returns_answer_citations_and_confidence(monkeypatch):
    asked = []
    monkeypatch.setattr(api, "answer_question", lambda q: asked.append(q) or _result())
    response = client.post("/ask", json={"question": "  How much vacation?  "})
    assert response.status_code == 200
    assert asked == ["How much vacation?"]
    body = response.json()
    assert body["answer"] == "22 days [1]."
    assert body["low_confidence"] is False
    assert body["confidence"] == {"retrieval": None, "coverage": 1.0, "composite": 1.0}
    assert body["citations"][0]["source"] == "h.md"
    assert body["citations"][0]["supported"] is True
    assert body["sources"][0]["section"] == "PTO"
    assert "/srv/corpus" not in response.text  # no server file paths


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "},
                                     {"question": "x" * 2001}])
def test_ask_rejects_bad_questions_without_calling_the_pipeline(monkeypatch, payload):
    monkeypatch.setattr(api, "answer_question", lambda q: pytest.fail("pipeline called"))
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_hides_upstream_error_details(monkeypatch):
    def boom(question):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(api, "answer_question", boom)
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 502
    assert "secret detail" not in response.text
