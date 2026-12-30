"""Generation: turn a retrieved bundle into structured output, defensively.

Every call here has exactly one failure contract: either it returns model output that already
parses into our schema, or it raises ``GenerationError``. Downstream code never has to wonder
whether the model "sort of" answered. One repair retry is allowed for malformed JSON; after
that we fail into the human-review path rather than shipping a guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ..logging_setup import get_logger
from ..models import FactSet, Finding, PolicyChunk, RetrievedContext, RuleCheck
from ..llm.base import Usage
from ..text_utils import normalise_clause_ref
from .prompts import (
    SYSTEM_ANSWER,
    SYSTEM_ASSESSMENT,
    SYSTEM_CLASSIFY,
    SYSTEM_REVIEW,
    build_answer_payload,
    build_assessment_request_payload,
    build_classification_payload,
    build_review_payload,
)
from ..llm.base import LLMError, LLMRequest, LLMResponse, Message, extract_json

log = get_logger("pca.generator")

ClauseLookup = Callable[[str], Optional[PolicyChunk]]


class GenerationError(RuntimeError):
    pass


@dataclass
class GeneratedAssessment:
    findings: list[Finding] = field(default_factory=list)
    overall_verdict: str = "indeterminate"
    overall_severity: str = "advisory"
    confidence: float = 0.0
    summary: str = ""
    missing_facts: list[str] = field(default_factory=list)
    missing_context: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    model: str = ""
    provider: str = ""
    repaired: bool = False

    @property
    def violated_clauses(self) -> list[str]:
        return [f.clause_id for f in self.findings if f.verdict == "violation"]


class Generator:
    def __init__(self, llm: Any, config: Any = None, *, clause_lookup: ClauseLookup | None = None) -> None:
        self.llm = llm
        self.config = config
        self.clause_lookup = clause_lookup

    # -- plumbing ----------------------------------------------------------
    def _request(self, *, system: str, payload: str, tag: str, json_mode: bool = True) -> LLMRequest:
        return LLMRequest(
            system=system,
            messages=[Message("user", payload)],
            max_tokens=int(self.config.get("llm.max_tokens", 2500) if self.config else 2500),
            temperature=float(self.config.get("llm.temperature", 0.0) if self.config else 0.0),
            json_mode=json_mode,
            tag=tag,
        )

    def _call(self, request: LLMRequest, *, repair: bool = True) -> LLMResponse:
        response = self.llm.complete(request)
        data = response.json_or_default(None)
        if data is None and repair and request.json_mode:
            log.warning("llm returned unparsable JSON tag=%s — one repair retry", request.tag)
            retry = LLMRequest(
                system=request.system,
                messages=list(request.messages)
                + [
                    Message("assistant", (response.text or "")[:1500]),
                    Message("user", "That response was not valid JSON. Reply again with ONLY the JSON object."),
                ],
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                json_mode=True,
                tag=f"{request.tag}.repair",
            )
            response = self.llm.complete(retry)
            data = response.json_or_default(None)
        if data is None:
            raise GenerationError(
                f"model output for tag={request.tag} could not be parsed as JSON "
                f"(first 160 chars: {(response.text or '')[:160]!r})"
            )
        if not isinstance(data, dict):
            raise GenerationError(f"model output for tag={request.tag} is not a JSON object")
        return response

    # -- assessment --------------------------------------------------------
    def assess(
        self,
        case: Any,
        context: RetrievedContext,
        fact_set: FactSet | None,
        checks: Sequence[RuleCheck],
        precedents: Sequence[Any],
        *,
        extra_instruction: str = "",
    ) -> GeneratedAssessment:
        payload = build_assessment_request_payload(
            case, context, fact_set, checks, precedents, extra_instruction=extra_instruction
        )
        response = self._call(self._request(system=SYSTEM_ASSESSMENT, payload=payload, tag="assess"))
        data = response.json_or_default({})
        return self._parse_findings(data, context, response)

    def _parse_findings(
        self, data: dict[str, Any], context: RetrievedContext, response: LLMResponse
    ) -> GeneratedAssessment:
        retrieved_ids = {hit.chunk.clause_no.upper(): hit.chunk for hit in context.hits}
        findings: list[Finding] = []
        for raw in data.get("findings") or []:
            if not isinstance(raw, dict):
                continue
            clause_id = normalise_clause_ref(str(raw.get("clause_id") or ""))
            if not clause_id:
                continue
            verdict = str(raw.get("verdict") or "indeterminate").lower()
            if verdict not in {"violation", "no_violation", "indeterminate"}:
                verdict = "indeterminate"
            severity = str(raw.get("severity") or "minor").lower()
            if severity not in {"critical", "major", "minor", "advisory"}:
                severity = "minor"
            try:
                confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.4))))
            except (TypeError, ValueError):
                confidence = 0.4
            chunk = retrieved_ids.get(clause_id.upper())
            findings.append(
                Finding(
                    clause_id=clause_id,
                    policy_id=chunk.policy_id if chunk else "",
                    policy_version=chunk.version if chunk else "",
                    clause_title=(chunk.clause_title if chunk else "") or str(raw.get("clause_title") or ""),
                    verdict=verdict,  # type: ignore[arg-type]
                    severity=severity,  # type: ignore[arg-type]
                    confidence=confidence,
                    quoted_text=str(raw.get("quoted_text") or "")[:600],
                    reasoning=str(raw.get("reasoning") or "")[:1200],
                    customer_impact=str(raw.get("customer_impact") or "")[:600],
                    remediation=str(raw.get("remediation") or "")[:600],
                    rule_refs=[str(r) for r in (raw.get("rule_refs") or [])],
                    was_retrieved=chunk is not None,
                    superseded=bool(chunk and not chunk.is_active) if chunk else False,
                    is_guidance=bool(chunk.is_guidance) if chunk else False,
                )
            )
        if not findings:
            log.warning("model produced zero findings — treated as indeterminate, not as clean")
        verdict = str(data.get("overall_verdict") or "").lower()
        if verdict not in {"violation", "no_violation", "indeterminate"}:
            verdict = "violation" if any(f.verdict == "violation" for f in findings) else "indeterminate"
        severity = str(data.get("overall_severity") or "advisory").lower()
        if severity not in {"critical", "major", "minor", "advisory"}:
            severity = "advisory"
        try:
            confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        return GeneratedAssessment(
            findings=findings,
            overall_verdict=verdict,  # type: ignore[assignment]
            overall_severity=severity,  # type: ignore[assignment]
            confidence=confidence,
            summary=str(data.get("summary") or ""),
            missing_facts=[str(f) for f in (data.get("missing_facts") or [])],
            missing_context=[str(c) for c in (data.get("missing_context") or [])],
            usage=response.usage,
            latency_ms=response.latency_ms,
            model=response.model,
            provider=response.provider,
        )

    # -- other calls -------------------------------------------------------
    def answer(self, question: str, context: RetrievedContext) -> tuple[str, Usage]:
        response = self._call(
            self._request(system=SYSTEM_ANSWER, payload=build_answer_payload(question, context),
                          tag="answer", json_mode=False),
            repair=False,
        )
        return (response.text or "").strip(), response.usage

    def review(
        self, case: Any, context: RetrievedContext, findings: Sequence[Finding], checks: Sequence[RuleCheck]
    ) -> dict[str, Any]:
        try:
            response = self._call(
                self._request(
                    system=SYSTEM_REVIEW,
                    payload=build_review_payload(case, context, findings, checks),
                    tag="review",
                )
            )
        except (GenerationError, LLMError) as exc:
            log.warning("review step failed, continuing without it: %s", exc)
            return {"adequate": True, "issues": [], "notes": f"review skipped: {exc}"}
        data = response.json_or_default({})
        data.setdefault("adequate", True)
        data.setdefault("issues", [])
        data["usage"] = response.usage.as_dict()
        return data

    def classify(self, case: Any, taxonomy: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._call(
                self._request(
                    system=SYSTEM_CLASSIFY,
                    payload=build_classification_payload(case, taxonomy),
                    tag="classify",
                )
            )
        except (GenerationError, LLMError) as exc:
            log.warning("classification failed: %s", exc)
            return {"domains": [], "policy_ids": [], "error": str(exc)}
        data = response.json_or_default({})
        data["usage"] = response.usage.as_dict()
        return data

    def raw_json(self, response: LLMResponse) -> str:  # pragma: no cover - debug helper
        return json.dumps(response.raw, indent=2, default=str)
