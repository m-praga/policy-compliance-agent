"""Provider selection. The one place that decides which brain is in charge."""

from __future__ import annotations

import os
from typing import Any

from ..logging_setup import get_logger
from .anthropic_client import AnthropicClient
from .base import LLMClient, LLMError
from .mock import MockLLM
from .openai_client import OpenAIClient

log = get_logger("pca.llm")


def _prices(config: Any, provider: str) -> tuple[float, float]:
    table = (config.section("llm.price_per_mtok") if config else {}) or {}
    pair = table.get(provider) or (0.0, 0.0)
    return float(pair[0]), float(pair[1])


def make_llm(config: Any = None, *, provider: str | None = None) -> LLMClient:
    """Build a client from ``llm.*`` config. Degrades to the offline mock, loudly.

    Falling back rather than crashing is a deliberate lab affordance: a missing key should not
    stop you exploring. In production you want the opposite — raise — so that is controlled by
    ``llm.strict_provider``.
    """
    chosen = (provider or (config.get("llm.provider", "mock") if config else "mock") or "mock").lower()
    model = str(config.get("llm.model", "") if config else "")
    common = {
        "default_max_tokens": int(config.get("llm.max_tokens", 2000) if config else 2000),
        "default_temperature": float(config.get("llm.temperature", 0.0) if config else 0.0),
        "timeout": int(config.get("llm.timeout_seconds", 90) if config else 90),
        "max_retries": int(config.get("llm.max_retries", 3) if config else 3),
        "backoff": float(config.get("llm.retry_backoff_seconds", 0.5) if config else 0.5),
    }
    strict = bool(config.get("llm.strict_provider", False) if config else False)

    if chosen == "mock":
        return MockLLM(
            latency_ms=float(config.get("llm.mock.latency_ms", 0.0) if config else 0.0),
            overclaim=bool(config.get("llm.mock.overclaim", False) if config else False),
            invent_citations=bool(config.get("llm.mock.invent_citations", False) if config else False),
        )
    if chosen == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            return _fallback(config, strict, "ANTHROPIC_API_KEY is not set")
        return AnthropicClient(
            api_key=api_key,
            model=model or os.getenv("PCA_ANTHROPIC_MODEL", "claude-sonnet-4-5"),
            price_per_mtok=_prices(config, "anthropic"),
            prompt_cache=bool(config.get("llm.prompt_cache", True) if config else True),
            **common,
        )
    if chosen == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return _fallback(config, strict, "OPENAI_API_KEY is not set")
        return OpenAIClient(
            api_key=api_key,
            model=model or os.getenv("PCA_OPENAI_MODEL", "gpt-4o-mini"),
            price_per_mtok=_prices(config, "openai"),
            **common,
        )
    raise LLMError(f"unknown llm.provider '{chosen}' (mock|anthropic|openai)")


def _fallback(config: Any, strict: bool, reason: str) -> LLMClient:
    message = f"cannot use configured provider ({reason})"
    if strict:
        raise LLMError(message)
    log.warning("%s — falling back to the offline mock reasoner", message)
    return MockLLM()


__all__ = ["make_llm", "MockLLM", "AnthropicClient", "OpenAIClient", "LLMError"]
