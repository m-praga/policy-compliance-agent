"""LLM abstraction.

One request object, one response object, two providers plus a deterministic mock. The mock is
not a toy: it is the reason the whole pipeline (workflow, agent loop, guardrails, eval) can run
and be *asserted against* in tests and CI without an API key, and it is the baseline that tells
you whether the real model is adding value on this task or just adding cost.

Provider rules enforced everywhere:
* temperature 0 for assessment work — you are auditing, not creative writing;
* structured output requested as JSON, parsed defensively, never ``eval``/``ast.literal_eval``;
* every call records token usage and estimated cost, because "the agent works" is not a budget;
* retries only on transport errors, never on a refusal (retrying a refusal teaches nothing).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, Sequence

from ..logging_setup import get_logger

log = get_logger("pca.llm")

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def cost_usd(self, provider: str, price_per_mtok: dict[str, Sequence[float]] | None = None) -> float:
        price = (price_per_mtok or {}).get(provider) or (0.0, 0.0)
        return round(
            self.input_tokens / 1_000_000 * float(price[0]) + self.output_tokens / 1_000_000 * float(price[1]),
            6,
        )

    def as_dict(self) -> dict[str, Any]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens}


@dataclass
class LLMRequest:
    system: str = ""
    messages: list[Message] = field(default_factory=list)
    max_tokens: int = 2000
    temperature: float = 0.0
    json_mode: bool = False
    tools: list[ToolSpec] = field(default_factory=list)
    tag: str = "call"          # which step asked — this is how you attribute cost
    cache: bool = True

    def prompt_chars(self) -> int:
        return len(self.system) + sum(len(m.content) for m in self.messages)


@dataclass
class LLMResponse:
    text: str = ""
    data: Any = None                       # parsed JSON, if json_mode
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    def json_or_default(self, default: Any = None) -> Any:
        if self.data is not None:
            return self.data
        parsed = extract_json(self.text)
        return parsed if parsed is not None else (default if default is not None else {})

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


class LLMError(RuntimeError):
    pass


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Tolerant JSON extraction. Models wrap JSON in prose or fences more often than docs admit.

    Order: whole string -> fenced block -> first balanced ``{...}``/``[...]`` -> None.
    Never raises: the caller decides what an unparseable answer means (usually: retry or reject).
    """
    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    for match in JSON_BLOCK_RE.finditer(stripped):
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            continue
    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        if start < 0:
            continue
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(stripped)):
            char = stripped[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    candidate = stripped[start: index + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    return None


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.6))


class LLMClient(Protocol):
    """Implement this to add a provider. Nothing else in the codebase needs to change."""

    provider: str
    model: str
    price_per_mtok: tuple[float, float]

    def complete(self, request: LLMRequest) -> LLMResponse: ...
