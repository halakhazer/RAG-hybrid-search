"""Tests for grounded answer generation with a stubbed LLM."""
from __future__ import annotations

import pytest

import app.generation as generation
from app.generation import GeneratedAnswer, generate_answer
from app.stores.base import RetrievedChunk


def _c(chunk_id: str, text: str, source="doc.md", section=None, page=None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, text=text, score=0.0, retriever="reranked",
        source=source, section=section, page=page,
    )


@pytest.fixture(autouse=True)
def stub_prompt(monkeypatch):
    monkeypatch.setattr(generation, "load_prompt", lambda name: "SYSTEM")


def _capture_llm(monkeypatch, reply="Answer with citation [1]."):
    sink = {}

    def fake_complete(user, system=None, max_tokens=1024):
        sink["user"] = user
        sink["system"] = system
        return reply

    monkeypatch.setattr(generation, "complete", fake_complete)
    return sink


def test_returns_answer_and_numbered_sources(monkeypatch):
    _capture_llm(monkeypatch)
    chunks = [_c("a", "alpha text"), _c("b", "beta text")]
    result = generate_answer("q?", chunks)
    assert isinstance(result, GeneratedAnswer)
    assert result.answer == "Answer with citation [1]."
    assert [s.number for s in result.sources] == [1, 2]
    assert [s.chunk_id for s in result.sources] == ["a", "b"]


def test_user_message_contains_numbered_labeled_blocks(monkeypatch):
    sink = _capture_llm(monkeypatch)
    chunks = [_c("a", "alpha text", source="handbook.md", section="PTO", page=2)]
    generate_answer("How much PTO?", chunks)
    assert "Question: How much PTO?" in sink["user"]
    assert "[1] (handbook.md > PTO (p.2))" in sink["user"]
    assert "alpha text" in sink["user"]


def test_empty_chunks_skips_llm_and_returns_no_context(monkeypatch):
    called = {"n": 0}

    def fake_complete(*args, **kwargs):
        called["n"] += 1
        return "should not happen"

    monkeypatch.setattr(generation, "complete", fake_complete)
    result = generate_answer("q?", [])
    assert result.sources == []
    assert "not contain enough information" in result.answer
    assert called["n"] == 0  # LLM never called


def test_answer_is_stripped(monkeypatch):
    _capture_llm(monkeypatch, reply="  spaced answer [1]  \n")
    result = generate_answer("q?", [_c("a", "text")])
    assert result.answer == "spaced answer [1]"