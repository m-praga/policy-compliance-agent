"""OpenAI Chat Completions client over plain HTTPS.

Included so the provider layer is demonstrably swappable — and because the same key is what
buys you embeddings, which Anthropic does not offer.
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

log = get_logger("pca.llm.openai")

API_URL = "https://api.openai.com/v1/chat/completions"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAIClient:
    provider = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        default_max_tokens: int = 2000,
        default_temperature: float = 0.0,
        timeout: int = 90,
        max_retries: int = 3,
        backoff: float = 0.5,
        price_per_mtok: tuple[float, float] = (2.5, 10.0),
        base_url: str = API_URL,
    ) -> None:
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        self.api_key = api_key
        self.model = model
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.price_per_mtok = price_per_mtok
        self.base_url = base_url

    def complete(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.extend(m.as_dict() for m in request.messages)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "temperature": request.temperature if request.temperature is not None else self.default_temperature,
        }
        if request.json_mode and not request.tools:
            body["response_format"] = {"type": "json_object"}
        if request.tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}}
                for t in request.tools
            ]
        payload = json.dumps(body).encode("utf-8")
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.api_key}"}
        delay = self.backoff
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                req = urllib.request.Request(self.base_url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as http_response:
                    raw = json.loads(http_response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "ignore")[:300]
                last_error = exc
                if exc.code not in RETRY_STATUS or attempt == self.max_retries:
                    raise LLMError(f"openai HTTP {exc.code}: {detail}") from exc
                time.sleep(delay)
                delay *= 2.5
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise LLMError(f"openai request failed: {exc}") from exc
                time.sleep(delay)
                delay *= 2.5
        else:  # pragma: no cover - defensive
            raise LLMError(f"openai request failed: {last_error}")

        choice = (raw.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        tool_calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(
                ToolCallRequest(id=str(call.get("id") or f"call_{len(tool_calls)}"),
                                name=str(function.get("name") or ""), arguments=arguments)
            )
        usage_raw = raw.get("usage") or {}
        response = LLMResponse(
            text=text,
            data=extract_json(text) if request.json_mode else None,
            tool_calls=tool_calls,
            stop_reason=str(choice.get("finish_reason") or "stop"),
            usage=Usage(
                input_tokens=int(usage_raw.get("prompt_tokens") or 0),
                output_tokens=int(usage_raw.get("output_tokens") or 0),
            ),
            model=str(raw.get("model") or self.model),
            provider=self.provider,
            latency_ms=(time.perf_counter() - started) * 1000,
            raw={"id": raw.get("id"), "stop_reason": choice.get("finish_reason")},
        )
        if response.tool_calls:
            response.stop_reason = "tool_use"
        return response


def client_from_env(**overrides: Any) -> OpenAIClient:
    kwargs: dict[str, Any] = {
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "model": os.getenv("PCA_OPENAI_MODEL", "gpt-4o-mini"),
    }
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return OpenAIClient(**kwargs)
