"""LLM client wrapper: provider-agnostic text completion.

Both the reranker and the answer generator call through here, so the model,
provider, and API plumbing live in one place. The provider is chosen by
``settings.llm_provider`` ("anthropic" | "openai"); clients are created lazily so
importing this module never requires a key.
"""
from __future__ import annotations

import logging

from anthropic import Anthropic
from openai import OpenAI

from app.config import settings

logger = logging.getLogger(__name__)

_DEFAULT_MAX_TOKENS = 1024

_anthropic_client: Anthropic | None = None
_openai_client: OpenAI | None = None


def _get_anthropic() -> Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set; add it to your .env.")
        _anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
    return _anthropic_client


def _get_openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; add it to your .env.")
        _openai_client = OpenAI(api_key=settings.openai_api_key)
    return _openai_client


def _complete_anthropic(user: str, system: str | None, max_tokens: int) -> str:
    client = _get_anthropic()
    kwargs = {
        "model": settings.llm_model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
    }
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return "".join(block.text for block in response.content if block.type == "text")


def _complete_openai(user: str, system: str | None, max_tokens: int) -> str:
    client = _get_openai()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    response = client.chat.completions.create(
        model=settings.llm_model, max_tokens=max_tokens, messages=messages
    )
    return response.choices[0].message.content or ""


def complete(
    user: str, system: str | None = None, max_tokens: int = _DEFAULT_MAX_TOKENS
) -> str:
    """Return the model's text completion for a user message (+ optional system)."""
    provider = settings.llm_provider
    if provider == "anthropic":
        return _complete_anthropic(user, system, max_tokens)
    if provider == "openai":
        return _complete_openai(user, system, max_tokens)
    raise ValueError(
        f"Unknown llm_provider {provider!r} (expected 'anthropic' or 'openai')."
    )