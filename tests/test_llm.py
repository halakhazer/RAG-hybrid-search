"""Tests for the LLM wrapper using stubbed clients."""
from __future__ import annotations

import pytest

import app.llm as llm
from app.config import settings


class _Block:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _AnthropicResponse:
    def __init__(self, text: str) -> None:
        self.content = [_Block(text)]


class _FakeAnthropic:
    def __init__(self, sink: dict) -> None:
        self._sink = sink
        self.messages = self

    def create(self, **kwargs):
        self._sink.update(kwargs)
        return _AnthropicResponse("judged: ok")


class _OpenAIChoice:
    def __init__(self, content: str) -> None:
        self.message = type("M", (), {"content": content})()


class _OpenAIResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_OpenAIChoice(content)]


class _FakeOpenAI:
    def __init__(self, sink: dict) -> None:
        self._sink = sink
        self.chat = type("C", (), {"completions": self})()

    def create(self, **kwargs):
        self._sink.update(kwargs)
        return _OpenAIResponse("openai reply")


def test_anthropic_completion_returns_text(monkeypatch):
    sink: dict = {}
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(llm, "_get_anthropic", lambda: _FakeAnthropic(sink))
    out = llm.complete("hello", system="be terse")
    assert out == "judged: ok"
    assert sink["system"] == "be terse"
    assert sink["messages"] == [{"role": "user", "content": "hello"}]


def test_anthropic_omits_system_when_absent(monkeypatch):
    sink: dict = {}
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(llm, "_get_anthropic", lambda: _FakeAnthropic(sink))
    llm.complete("hi")
    assert "system" not in sink


def test_openai_completion_returns_text(monkeypatch):
    sink: dict = {}
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(llm, "_get_openai", lambda: _FakeOpenAI(sink))
    out = llm.complete("hello", system="sys")
    assert out == "openai reply"
    assert sink["messages"][0] == {"role": "system", "content": "sys"}


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    with pytest.raises(ValueError, match="Unknown llm_provider"):
        llm.complete("hi")


def test_missing_anthropic_key_raises(monkeypatch):
    monkeypatch.setattr(llm, "_anthropic_client", None)
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm._get_anthropic()