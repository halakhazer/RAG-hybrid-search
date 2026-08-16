"""Load model prompts from files under the ``prompts/`` directory.

``load_prompt("name")`` reads ``prompts/name.txt`` and caches the result.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache
def load_prompt(name: str) -> str:
    """Return the text of ``prompts/<name>.txt`` (cached across calls)."""
    path = _PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()