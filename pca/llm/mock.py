"""Deterministic offline stand-in for a frontier model.

Why this exists (and why it is not a toy):

1. It makes the entire pipeline runnable and *assertable* without an API key — tests, CI, and
   your laptop on a plane.
2. It isolates the value of retrieval + deterministic checks from the value of the model. The
   eval delta between ``mock`` and ``anthropic`` is the honest answer to "what is the model
   buying us?", which is the first financial question in any architecture review.
3. It gives you a schema-valid, reproducible artefact to diff real model output against.

It does not pretend to be semantic. It reads the structured payload the prompt embeds and
applies the same rule-engine conclusions the code already computed. Anything requiring
judgement (novel fact patterns, ambiguity, mitigation) is left as ``indeterminate`` — a mock
that guesses would corrupt your eval.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable

from ..logging_setup import get_logger
from ..models import SEVERITY_ORDER, normalise_space
from ..scoring import aggregate_verdict
from ..text_utils import sentences, snippet, tokenize
from .base import LLMRequest, LLMResponse, Message, ToolCallRequest, Usage, estimate_tokens, extract_json

log = get_logger("pca.llm.mock")

FINDING_SCHEMA_HINT = (
    '{"findings":[{"clause_id":"CLM-3.1","verdict":"violation|no_violation|indeterminate",'
    '"severity":"critical|major|minor|advisory","confidence":0.0,"quoted_text":"verbatim substring",'
    '"reasoning":"why the facts breach this clause","rule_refs":["R-CLM-001"]}],'
    '"overall_verdict":"violation|no_violation","overall_severity":"major","confidence":0.0,'
    '"summary":"two sentences"}'
)

#: The offline planner's fixed investigation order. It is the "shape" of a competent assessor,
#: written down — which is exactly what you must do before you let a model choose for itself.
#: Note the order: the checks run *before* the search, so the one search this plan makes is asked in
#: control language (what the engine could not prove), not just in the customer's words. A second
#: search slot was measured here and removed: on a 69-clause corpus it pushed R@5 from 0.57 to 0.53
#: and review-flag accuracy from 0.88 to 0.62, because the extra clauses widened the evidence set
#: without sharpening it. Same result the multi-query ablation found in the workflow — more queries
#: is a fix for a corpus you cannot cover, not for one you can.
PLAN_ORDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("extract_case_facts", ("case_id",)),
    ("check_facts_against_rules", ()),
    ("search_policy_clauses", ("query",)),
    ("search_similar_cases", ()),
    ("get_clause", ("clause_id",)),
    ("draft_findings", ()),
    ("validate_citations", ()),
    ("compute_penalty_band", ()),
    ("flag_for_human_review", ()),
)


class MockLLM:
    """Deterministic reasoner + tool planner."""

    provider = "mock"
    model = "mock-reasoner-1"
    price_per_mtok = (0.0, 0.0)

    def __init__(
        self,
        *,
        latency_ms: float = 0.0,
        handler: Callable[[LLMRequest], LLMResponse] | None = None,
        overclaim: bool = False,
        invent_citations: bool = False,
    ) -> None:
        """``handler`` lets a test script the model's output exactly.

        ``overclaim`` and ``invent_citations`` make the stand-in behave like a model that has been
        paid to sound confident. A mock that always obeys the prompt proves nothing about the
        verification layer, so the two classic failures are switches you can flip from config:
        calling a breach when the control check did not fire, and citing a clause nobody retrieved.
        """
        self.latency_ms = latency_ms
        self._handler = handler
        self.overclaim = overclaim
        self.invent_citations = invent_citations

    # -- entry point -------------------------------------------------------
    def complete(self, request: LLMRequest) -> LLMResponse:
        if self._handler is not None:
            response = self._handler(request)
        elif request.tools:
            response = self._plan(request)
        elif request.tag == "answer":
            response = self._answer(request)
        elif request.json_mode:
            response = self._assess(request)
        else:
            response = self._answer(request)
        prompt_text = request.system + " " + " ".join(m.content for m in request.messages)
        response.usage = Usage(
            input_tokens=estimate_tokens(prompt_text), output_tokens=estimate_tokens(response.text or "")
        )
        response.model = self.model
        response.provider = self.provider
        response.latency_ms = self.latency_ms
        log.debug("mock llm handled tag=%s tools=%s", request.tag, bool(request.tools))
        return response

    # -- tool planning -----------------------------------------------------
    def _plan(self, request: LLMRequest) -> LLMResponse:
        payload = extract_json(request.messages[-1].content if request.messages else "") or {}
        state = payload.get("state") or {}
        used = Counter(state.get("tools_used") or [])
        available = {tool.name for tool in request.tools}
        iterations = int(state.get("iterations", 0))

        # Walk the plan and skip as many slots as the log already shows as run. A set-based "have I
        # used this tool?" check silently forbids doing the same thing twice, which is the wrong rule
        # for a plan that deliberately searches more than once — with different words each time.
        seen: Counter[str] = Counter()
        for name, _ in PLAN_ORDER:
            if name not in available:
                continue
            if name == "flag_for_human_review" and not self._should_review(state):
                continue
            if name == "get_clause" and not state.get("unknown_clauses"):
                continue
            if seen[name] < used[name]:
                seen[name] += 1
                continue
            return LLMResponse(
                text=f"offline plan: {name}",
                tool_calls=[ToolCallRequest(id=f"call_{name}_{iterations}", name=name,
                                            arguments=self._arguments(name, state))],
                stop_reason="tool_use",
            )
        return LLMResponse(text=self._final_payload(state), stop_reason="end_turn")

    @staticmethod
    def _arguments(name: str, state: dict[str, Any]) -> dict[str, Any]:
        if name == "search_policy_clauses":
            index = int(state.get("search_count", 0))
            queries = state.get("queries") or [state.get("allegation_text", "") or state.get("case_id", "")]
            return {
                "query": queries[min(index, len(queries) - 1)] or "claims timeliness",
                "jurisdiction": state.get("jurisdiction", ""),
                "product": state.get("product", ""),
                "top_k": int(state.get("k_final", 6)),
            }
        if name == "search_similar_cases":
            return {"text": state.get("narrative_excerpt", "")[:600], "k": 3}
        if name in {"extract_case_facts", "check_facts_against_rules"}:
            return {"case_id": state.get("case_id", "")}
        if name == "get_clause":
            unknown = state.get("unknown_clauses") or []
            return {"clause_id": unknown[0] if unknown else "CLM-3.1"}
        if name == "flag_for_human_review":
            return {"reason": "; ".join(state.get("review_reasons") or ["guardrail threshold"])}
        return {}

    @staticmethod
    def _should_review(state: dict[str, Any]) -> bool:
        return bool(state.get("review_reasons"))

    @staticmethod
    def _final_payload(state: dict[str, Any]) -> str:
        return json.dumps(
            {
                "assessment": {
                    "overall_verdict": state.get("overall_verdict", "indeterminate"),
                    "overall_severity": state.get("overall_severity", "advisory"),
                    "summary": state.get("summary", ""),
                    "confidence": state.get("confidence", 0.0),
                },
                "cited_clauses": state.get("cited_clauses", []),
                "requires_human_review": bool(state.get("review_reasons")),
                "review_reasons": state.get("review_reasons", []),
            },
            indent=2,
        )

    # -- clause assessment -------------------------------------------------
    def _assess(self, request: LLMRequest) -> LLMResponse:
        payload = extract_json(request.messages[-1].content if request.messages else "") or {}
        clauses = payload.get("clauses") or []
        rule_hits = payload.get("rule_hits") or []
        case = payload.get("case") or {}
        precedents = payload.get("precedents") or []

        all_hits: dict[str, list[dict[str, Any]]] = {}
        for hit in rule_hits:
            all_hits.setdefault(str(hit.get("clause", "")), []).append(hit)
        # `fired` is the whole difference between "this clause has a control check" and "the check
        # breached". A model that reads clause ids and severity but skims the boolean is the most
        # common way a grounded pipeline starts inventing breaches, so it is a switch here.
        if self.overclaim:
            fired_by_clause = all_hits
            cleared_by_clause: dict[str, list[dict[str, Any]]] = {}
        else:
            fired_by_clause = {
                clause: [hit for hit in hits if hit.get("fired")]
                for clause, hits in all_hits.items()
            }
            # A check that had its facts and did not fire is not "no information" — it is evidence
            # the threshold was respected, and saying so is what lets the report answer the question
            # reviewers actually ask ("why is this one not a breach?"). Checks that could not be
            # tested are excluded: an unavailable fact proves nothing either way.
            cleared_by_clause = {
                clause: [
                    hit for hit in hits
                    if not hit.get("fired") and "fact_unavailable" not in str(hit.get("detail", ""))
                ]
                for clause, hits in all_hits.items()
            }

        allegations = " ".join(case.get("allegations") or []).lower()
        narrative = (case.get("narrative") or "").lower()
        findings: list[dict[str, Any]] = []

        for clause in clauses:
            clause_id = str(clause.get("clause_id") or clause.get("clause_no") or "")
            text = str(clause.get("text") or "")
            hits = fired_by_clause.get(clause_id, [])
            if not clause.get("binding", True) or clause.get("status", "active") != "active":
                findings.append(
                    {
                        "clause_id": clause_id,
                        "verdict": "no_violation",
                        "severity": "advisory",
                        "confidence": 0.35,
                        "quoted_text": snippet(text, clause_id, window=160),
                        "reasoning": (
                            "Document is guidance or a superseded version, so it cannot carry a finding. "
                            "Recorded for completeness only."
                        ),
                        "rule_refs": [],
                    }
                )
                continue
            if hits:
                severity = max(
                    (str(hit.get("severity", "minor")) for hit in hits),
                    key=lambda s: SEVERITY_ORDER.get(s, 0),
                )
                rationale = " ".join(str(hit.get("rationale", "")) for hit in hits).strip()
                findings.append(
                    {
                        "clause_id": clause_id,
                        "verdict": "violation",
                        "severity": severity,
                        "confidence": 0.9,
                        "quoted_text": _best_quote(text, rationale or allegations or clause_id),
                        "reasoning": (
                            f"Deterministic control check fired: {rationale} "
                            "The threshold in the clause is objective, so no interpretive latitude applies."
                        ).strip(),
                        "customer_impact": _impact(case),
                        "remediation": _remediation(clause_id, severity, precedents),
                        "rule_refs": [str(hit.get("rule_id", "")) for hit in hits],
                    }
                )
                continue

            cleared = cleared_by_clause.get(clause_id, [])
            if cleared:
                evidence = "; ".join(
                    f"{hit.get('rule_id')} tested and passed ({hit.get('detail') or 'within threshold'})"
                    for hit in cleared
                )
                findings.append(
                    {
                        "clause_id": clause_id,
                        "verdict": "no_violation",
                        "severity": "advisory",
                        "confidence": 0.85,
                        "quoted_text": _best_quote(text, clause_id),
                        "reasoning": (
                            f"Not breached on the verified facts: {evidence}. The control check had the "
                            "facts it needed and the measured value sits inside the clause limit."
                        ),
                        "rule_refs": [str(hit.get("rule_id", "")) for hit in cleared],
                    }
                )
                continue

            topical = _topical_overlap(clause_id, text, allegations + " " + narrative)
            if topical < 0.12:
                findings.append(
                    {
                        "clause_id": clause_id,
                        "verdict": "no_violation",
                        "severity": "advisory",
                        "confidence": 0.45,
                        "quoted_text": "",
                        "reasoning": (
                            "Retrieved for context; no control check fired and the allegation set does not "
                            "engage this clause. Not carried as a finding."
                        ),
                        "rule_refs": [],
                    }
                )
            else:
                findings.append(
                    {
                        "clause_id": clause_id,
                        "verdict": "indeterminate",
                        "severity": "advisory",
                        "confidence": 0.3,
                        "quoted_text": _best_quote(text, allegations or clause_id),
                        "reasoning": (
                            "The clause is topically engaged by the allegations but no deterministic check "
                            "covers it and the extract contains no objective threshold. The offline reasoner "
                            "refuses to guess; this needs either the missing fact or a human/model judgement."
                        ),
                        "rule_refs": [],
                    }
                )

        if self.invent_citations:
            # Confidently citing something that was never retrieved. The clause id is real, which is
            # what makes this dangerous: only the bundle check catches it, and only because the
            # bundle is a closed set. This is the behaviour the hallucinated-citation guardrail
            # exists for, switchable so the guardrail can be demonstrated rather than asserted.
            cited = {str(f["clause_id"]) for f in findings}
            for fabricated in ("OPS-3.1", "PRV-4.3"):
                if fabricated in cited:
                    continue
                findings.append(
                    {
                        "clause_id": fabricated,
                        "verdict": "violation",
                        "severity": "major",
                        "confidence": 0.8,
                        "quoted_text": "Records must be retained for the period required by the applicable rule.",
                        "reasoning": (
                            f"{fabricated} was breached on the same facts: the file handling described in the "
                            "narration is inconsistent with the retention and disclosure obligations that "
                            "govern this line of business."
                        ),
                        "rule_refs": ["R-OPS-009"],
                    }
                )

        violations = [f for f in findings if f["verdict"] == "violation"]
        # Verdict and confidence come from the shared aggregator (pca.scoring.aggregate_verdict), the
        # same one the agent's memory uses. Confidence is about the *verdict*, not the average of every
        # row in the report: the first version averaged all findings, so a case with three objective
        # breaches plus five correctly cleared clauses reported 0.55 and got routed to review as
        # "uncertain" — the opposite of what the evidence said.
        aggregate = aggregate_verdict(findings)
        overall = str(aggregate["overall_verdict"])
        severity = str(aggregate["overall_severity"])
        confidence = float(aggregate["confidence"])
        summary = _summary(case, violations, overall, severity)
        data = {
            "findings": findings,
            "overall_verdict": overall,
            "overall_severity": severity,
            "confidence": confidence,
            "summary": summary,
            "cited_clauses": sorted({f["clause_id"] for f in violations}),
        }
        text = json.dumps(data, indent=2)
        return LLMResponse(text=text, data=data, stop_reason="end_turn")

    # -- extractive RAG answer ---------------------------------------------
    def _answer(self, request: LLMRequest) -> LLMResponse:
        payload = extract_json(request.messages[-1].content if request.messages else "") or {}
        question = str(payload.get("question") or "")
        clauses = payload.get("clauses") or []
        if not clauses:
            return LLMResponse(text="No policy text was retrieved, so I will not answer.")
        question_tokens = set(tokenize(question))
        best: tuple[float, str, str] | None = None
        for clause in clauses:
            for sentence in sentences(str(clause.get("text") or "")):
                tokens = set(tokenize(sentence))
                if len(tokens) < 6:
                    continue
                overlap = len(question_tokens & tokens) / (len(question_tokens) or 1)
                if best is None or overlap > best[0]:
                    best = (overlap, str(clause.get("citation") or clause.get("clause_id")), sentence)
        if best is None:
            return LLMResponse(text="Retrieved clauses contain no sentence addressing the question.")
        text = f"{best[2].strip()}\n\nSource: {best[1]}"
        return LLMResponse(text=text, stop_reason="end_turn")


def _best_quote(clause_text: str, needle: str) -> str:
    """Pick a verbatim substring of the clause — quotes must survive the grounding check."""
    for sentence in sentences(clause_text):
        if len(sentence) > 60 and needle and any(tok in sentence.lower() for tok in tokenize(needle)[:6]):
            return normalise_space(sentence)[:420]
    return snippet(clause_text, needle, window=280)


def _topical_overlap(clause_id: str, clause_text: str, query: str) -> float:
    clause_tokens = set(tokenize(clause_text))
    query_tokens = set(tokenize(query))
    if not clause_tokens or not query_tokens:
        return 0.0
    return len(clause_tokens & query_tokens) / len(query_tokens | clause_tokens)


def _impact(case: dict[str, Any]) -> str:
    facts = case.get("system_facts") or {}
    claimed = case.get("claimed_amount") or {}
    bits = []
    if claimed.get("amount"):
        bits.append(f"claimed amount {claimed.get('ccy', '')} {claimed['amount']:,}".strip())
    delays = [f"{key.replace('_', ' ')}={value}" for key, value in facts.items()
              if isinstance(value, (int, float)) and "days" in key and value]
    if delays:
        bits.append("timeliness: " + ", ".join(delays[:4]))
    if (case.get("customer_context") or {}).get("vulnerability_indicators"):
        bits.append("vulnerability indicators present")
    return "; ".join(bits) or "no quantified customer detriment recorded"


def _remediation(clause_id: str, severity: str, precedents: list[dict[str, Any]]) -> str:
    matched = [p for p in precedents if clause_id in (p.get("cited_clauses") or [])]
    if matched:
        outcome = str(matched[0].get("outcome") or "")
        return f"Precedent {matched[0].get('case_id')} remediation: {outcome[:200]}"
    return {
        "critical": "Escalate to Conduct Committee; identify affected population; customer make-whole.",
        "major": "Correct the file, notify the customer, and add the control gap to the thematic register.",
        "minor": "Handler coaching plus QA re-sample of the same team.",
        "advisory": "Monitor; no customer remedy required.",
    }.get(severity, "Review and remediate per standard conduct process.")


def _summary(case: dict[str, Any], violations: list[dict[str, Any]], overall: str, severity: str) -> str:
    case_id = case.get("case_id", "this case")
    if not violations:
        return (
            f"No policy breach established for {case_id}. The allegations were tested against the "
            "applicable clauses and no objective threshold was exceeded."
        )
    clauses = ", ".join(sorted({v["clause_id"] for v in violations}))
    return (
        f"{len(violations)} breach(es) established for {case_id} against {clauses}. "
        "Overall severity assessed as "
        f"'{severity}' on the basis of the deterministic control checks recorded in the audit trail."
    )
