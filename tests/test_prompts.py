"""Tests for the prompt loader."""
from __future__ import annotations

import pytest

import app.prompts as prompts


@pytest.fixture(autouse=True)
def isolated_prompts_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(prompts, "_PROMPTS_DIR", tmp_path)
    prompts.load_prompt.cache_clear()
    yield tmp_path
    prompts.load_prompt.cache_clear()


def test_loads_existing_prompt(isolated_prompts_dir):
    (isolated_prompts_dir / "greeting.txt").write_text("  Hello, judge.  \n", encoding="utf-8")
    assert prompts.load_prompt("greeting") == "Hello, judge."


def test_missing_prompt_raises(isolated_prompts_dir):
    with pytest.raises(FileNotFoundError, match="Prompt file not found"):
        prompts.load_prompt("does_not_exist")