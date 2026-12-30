"""Anthropic Messages API client over plain HTTPS (no SDK).

Kept dependency-free on purpose: the lab must run anywhere Python runs, and an SDK hides the
request body you are supposed to be learning to reason about. Everything that matters is here:
system prompt with prompt caching, tool definitions, stop reasons, usage accounting, and
retry/backoff on transport and rate-limit errors only.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from ..logging_setup import get_logger
from .base import LLMError, LLMRequest, LLMResponse, ToolCallRequest, Usage, extract_json

log = get_logger("pca.llm.anthropic")

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class AnthropicClient:
    provider = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-sonnet-4-5",
        default_max_tokens: int = 4000,
        default_temperature: float = 0.0,
        timeout: int = 90,
        max_retries: int = 3,
        backoff: float = 0.5,
        price_per_mtok: tuple[float, float] = (3.0, 15.0),
        base_url: str = API_URL,
        prompt_cache: bool = True,
    ) -> None:
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.api_key = api_key
        self.model = model
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.price_per_mtok = price_per_mtok
        self.base_url = base_url
        self.prompt_cache = prompt_cache

    # -- request building --------------------------------------------------
    def _body(self, request: LLMRequest) -> dict[str, Any]:
        system: Any = request.system or "You are a compliance assessment engine."
        if self.prompt_cache and len(system) > 800:
            # Cache the long static policy-instruction prefix; it is re-sent on every call in a
            # multi-step pipeline, which is exactly the case prompt caching exists for.
            system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "temperature": request.temperature if request.temperature is not None else self.default_temperature,
            "system": system,
            "messages": [m.as_dict() for m in request.messages],
        }
        if request.tools:
            body["tools"] = [
                {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
                for tool in request.tools
            ]
        return body

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
        }
        delay = self.backoff
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                request = urllib.request.Request(self.base_url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "ignore")[:400]
                last_error = exc
                if exc.code not in RETRY_STATUS or attempt == self.max_retries:
                    raise LLMError(f"anthropic HTTP {exc.code}: {detail}") from exc
                log.warning("anthropic retry tag=%s attempt=%s status=%s %s", "http", attempt, exc.code, detail[:160])
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                log.warning("anthropic transport error attempt=%s: %s", attempt, exc)
            time.sleep(delay)
            delay *= 2.5
        raise LLMError(f"anthropic request failed after {self.max_retries} attempts: {last_error}")

    # -- public ------------------------------------------------------------
    def complete(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        body = self._body(request)
        raw = self._post(body)
        blocks = raw.get("content") or []
        text = "\n".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        tool_calls = [
            ToolCallRequest(id=str(block.get("id") or f"toolu_{index}"), name=str(block.get("name")),
                            arguments=dict(block.get("input") or {}))
            for index, block in enumerate(blocks)
            if block.get("type") == "tool_use"
        ]
        usage_raw = raw.get("usage") or {}
        usage = Usage(
            input_tokens=int(usage_raw.get("input_tokens") or 0)
            + int(usage_raw.get("cache_creation_input_tokens") or 0)
            + int(usage_raw.get("cache_read_input_tokens") or 0),
            output_tokens=int(usage_raw.get("output_tokens") or 0),
        )
        response = LLMResponse(
            text=text,
            data=extract_json(text) if request.json_mode else None,
            tool_calls=tool_calls,
            stop_reason=str(raw.get("stop_reason") or "end_turn"),
            usage=usage,
            model=str(raw.get("model") or self.model),
            provider=self.provider,
            latency_ms=(time.perf_counter() - started) * 1000,
            raw={k: raw.get(k) for k in ("id", "stop_reason", "usage")},
        )
        log.debug(
            "anthropic call tag=%s in=%d out=%d stop=%s ms=%.0f",
            request.tag, usage.input_tokens, usage.output_tokens, response.stop_reason, response.latency_ms,
        )
        return response


def client_from_env(**overrides: Any) -> AnthropicClient:
    kwargs: dict[str, Any] = {
        "api_key": os.getenv("ANTHROPIC_API_KEY", ""),
        "model": os.getenv("PCA_ANTHROPIC_MODEL", "claude-sonnet-4-5"),
        "max_retries": int(os.getenv("PCA_LLM_MAX_RETRIES", "3")),
    }
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return AnthropicClient(**kwargs)
