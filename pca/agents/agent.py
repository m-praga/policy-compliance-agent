"""The agent loop.

An agent is a loop, a tool set, and a stopping rule. Nothing mystical:

    while budget remains:
        ask the model what to do next, given the case and what it has learned
        if it asks for tools -> run them (validated, allow-listed, timed) and feed back results
        else                 -> treat the answer as final, then run guardrails over it

What makes this *engineering* rather than a demo:

* **Budgets on three axes** — iterations, tool calls, and tokens/cost. The first prevents loops,
  the second prevents expensive dithering, the third is what your finance team asks about.
* **State in memory, not in the transcript.** ``AgentMemory`` holds clauses seen, facts, fired
  rules. The transcript stays bounded and the citation check has something to check against.
* **Guardrails run after the agent, not inside it.** The model cannot waive a grounding check by
  declaring itself confident. The same ``verify_findings`` used by the workflow is applied here.
* **Explicit failure modes.** Out of budget is an outcome recorded on the artefact
  (``incomplete_reason``) and routed to a human; it is never presented as a completed assessment.

The offline planner (``pca.llm.mock``) walks a fixed investigation order, so the loop, the traces
and the eval can be studied without a key. Set ``PCA_LLM_PROVIDER=anthropic`` and the *same loop*
is driven by model tool-calls instead — which is the whole point of the abstraction.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from ..llm.base import LLMRequest, Message, ToolSpec, Usage
from ..logging_setup import get_logger
from ..models import (
    AgentStep,
    Assessment,
    CaseRecord,
    Finding,
    GuardrailFlag,
    RetrievedContext,
    SearchHit,
    ToolCall,
    ToolResult,
)
from ..rag import prompts
from ..scoring import compute_penalty, derive_flags
from ..text_utils import normalise_clause_ref
from ..workflow.guardrails import apply_deterministic_floor, verify_findings
from ..workflow.steps import route_to_human_review
from .tools import ToolRegistry

log = get_logger("pca.agent")

SYSTEM_AGENT = f"""You are a compliance investigator assessing one insurance case at a time.

Your job: establish which policy clauses, if any, were breached on the verified facts; state the
customer impact; recommend remediation; and escalate when the evidence does not support a call.

Method (not optional):
1. Extract the case facts, then run the deterministic rule checks. Those checks are computed from
   the case record and are stronger evidence than your own reading of the narrative.
2. Search the policy corpus for the clauses the allegations and the fired checks point to, then
   fetch any clause you intend to cite with get_clause so your quote is verbatim.
3. Look at precedent. It is persuasive, not binding: a comparable case tells you how the agency
   characterised similar conduct and what it cost, and it never supplies the legal basis.
4. Draft findings, then call validate_citations before you finalise. Fix what it rejects.
5. Compute the penalty band with the tool. Never invent a number.
6. Call flag_for_human_review whenever the facts needed for a threshold are unavailable, the
   evidence is genuinely contested, or the recommended penalty exceeds the auto-approve ceiling.

Discipline:
- Cite clause ids you actually retrieved. If the clause you need is missing from the corpus, say
  so in the summary instead of naming a plausible-looking id.
- Never cite guidance (binding=false) or a superseded version as the basis of a breach. If the
  file shows the handler relied on a retired threshold, that reliance is itself the finding.
- Absence of breach is a valid answer. Do not invent a violation to justify the run.
- Do not restate policy you were not shown. This corpus, not general insurance practice.
- One tool call per turn. Stop as soon as you can defend a verdict; do not browse for sport.

{prompts.SEVERITY_LADDER}

When you are done, answer with JSON only:
{{"overall_verdict":"violation|no_violation|indeterminate",
  "overall_severity":"critical|major|minor|advisory",
  "summary":"what happened and what must be done, 2-4 sentences",
  "findings":[{{"clause_id":"...","verdict":"violation|no_violation|indeterminate",
    "severity":"...","confidence":0.0,"quoted_text":"verbatim from get_clause",
    "reasoning":"...","customer_impact":"...","remediation":"...",
    "rule_refs":["R-..."]}}],
  "missing_facts":["..."],
  "requires_human_review":true|false,
  "review_reasons":["..."]}}"""


class ComplianceAgent:
    def __init__(self, runtime: Any, *, allowed_tools: list[str] | None = None) -> None:
        self.rt = runtime
        self.config = runtime.config
        self.allowed_tools = allowed_tools or list(self.config.get("agent.tools", []) or [])
        self.max_iterations = int(self.config.get("agent.max_iterations", 8))
        self.max_tool_calls = int(self.config.get("agent.max_tool_calls", 14))
        self.token_budget = int(self.config.get("agent.token_budget", 80_000))
        self.cost_budget = float(self.config.get("agent.cost_budget_usd", 0.60))
        self.prices = self.config.section("llm.price_per_mtok")

    # ------------------------------------------------------------------ run
    def run(self, case: CaseRecord, *, show_trace: bool = False) -> Assessment:
        started = time.perf_counter()
        registry = ToolRegistry(self.rt, case, allowed=self.allowed_tools)
        run_id = f"agent-{case.case_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        messages = [Message("user", self._opening_payload(case))]
        steps: list[AgentStep] = []
        usage_total = Usage()
        cost = 0.0
        final: dict[str, Any] = {}
        incomplete_reason = ""

        log.info("agent start %s tools=%s max_iterations=%d", case.case_id,
                 ",".join(sorted(registry.available)), self.max_iterations)

        for iteration in range(1, self.max_iterations + 1):
            request = LLMRequest(
                system=SYSTEM_AGENT,
                messages=list(messages),
                max_tokens=int(self.config.get("llm.max_tokens", 2500)),
                temperature=float(self.config.get("llm.temperature", 0.0)),
                json_mode=False,
                tools=registry.specs(),
                tag=f"agent.iteration.{iteration}",
            )
            response = self.rt.llm.complete(request)
            usage_total.input_tokens += response.usage.input_tokens
            usage_total.output_tokens += response.usage.output_tokens
            cost += response.usage.cost_usd(self.rt.llm.provider, self.prices)
            step = AgentStep(index=iteration, thought=(response.text or "")[:400],
                             tokens_in=response.usage.input_tokens,
                             tokens_out=response.usage.output_tokens,
                             latency_ms=response.latency_ms)

            if response.tool_calls:
                for call in response.tool_calls[:1]:  # one tool per turn keeps the trace readable
                    call_id = call.id or f"call_{iteration}"
                    step.tool_calls.append(ToolCall(id=call_id, name=call.name, arguments=call.arguments))
                    result = registry.execute(call.name, call.arguments)
                    step.results.append(ToolResult(call_id=call_id, name=call.name,
                                                   ok=bool(result.get("ok")),
                                                   content=result.get("content", result.get("error")),
                                                   error=str(result.get("error", ""))))
                messages.append(Message("assistant", json.dumps(
                    {"plan": step.thought, "tool_calls": [
                        {"id": c.id, "name": c.name, "arguments": c.arguments} for c in step.tool_calls]},
                    ensure_ascii=False)))
                messages.append(Message("user", json.dumps(
                    {"observations": [
                        {"tool": r.name, "ok": r.ok, "result": r.content if r.ok else r.error,
                         "truncated": _shrink(r.content if r.ok else r.error)}
                        for r in step.results],
                     "state": registry.memory.state_for_planner(),
                     "budget": {"iterations_left": self.max_iterations - iteration,
                                "tool_calls_used": registry.memory.calls,
                                "tokens_used": usage_total.total_tokens,
                                "cost_usd": round(cost, 4),
                                "cost_budget_usd": self.cost_budget}},
                    ensure_ascii=False, default=str)))
            else:
                final = _parse_final(response.text)
                step.note = "final answer"
                steps.append(step)
                log.info("agent finished case=%s iterations=%d tool_calls=%d", case.case_id, iteration,
                         registry.memory.calls)
                break

            steps.append(step)
            exhausted = _budget_stop(registry.memory.calls, usage_total, cost, self.max_tool_calls,
                                     self.token_budget, self.cost_budget)
            if exhausted:
                incomplete_reason = exhausted
                log.warning("agent stopped early case=%s reason=%s", case.case_id, exhausted)
                break
            messages[:] = _compact(messages)
        else:
            incomplete_reason = f"reached max_iterations={self.max_iterations} without a final answer"
            log.warning("agent did not converge case=%s (%s)", case.case_id, incomplete_reason)

        if show_trace:
            print(self._render_trace(steps, registry))
            print()

        return self._assemble(case, registry, steps, usage_total, cost, final,
                              incomplete_reason, (time.perf_counter() - started) * 1000, run_id)

    # ------------------------------------------------------------ internals
    def _opening_payload(self, case: CaseRecord) -> str:
        from ..rag.prompts import case_payload

        payload = {
            "task": "assess_case_with_tools",
            "prompt_version": prompts.PROMPT_VERSION,
            "case": case_payload(case),
            "state": {"case_id": case.case_id, "tools_used": [], "iterations": 0,
                      "allegation_text": case.allegation_text[:400],
                      "narrative_excerpt": case.narrative[:900],
                      "jurisdiction": case.jurisdiction, "product": case.product,
                      "queries": [case.allegation_text[:220]],
                      "k_final": int(self.config.get("retrieval.k_final", 6))},
            "instruction": "Begin. One tool call per turn.",
        }
        return json.dumps(payload, indent=2, ensure_ascii=False, default=str)

    def _assemble(
        self,
        case: CaseRecord,
        registry: ToolRegistry,
        steps: list[AgentStep],
        usage: Usage,
        cost: float,
        final: dict[str, Any],
        incomplete_reason: str,
        latency_ms: float,
        run_id: str,
    ) -> Assessment:
        memory = registry.memory
        if memory.facts is None:
            memory.facts = self.rt.fact_extractor.extract(case)
        if not memory.rule_checks:
            memory.rule_checks = self.rt.rule_engine.evaluate(memory.facts)

        findings = _resolve_findings(final, memory)
        context = _context_from_memory(memory, query=case.allegation_text or case.narrative[:200])
        verified, flags = verify_findings(findings, context, checks=memory.rule_checks, config=self.config)

        aggravating, mitigating = derive_flags(case, verified, memory.rule_checks, memory.facts)
        penalty = memory.penalty or compute_penalty(
            verified,
            penalty_model=self.config.rules.penalty_model,
            facts=memory.facts,
            precedents=memory.precedents,
            aggravating=aggravating,
            mitigating=mitigating,
            case=case,
        )

        violations = [f for f in verified if f.verdict == "violation"]
        verdict = str(final.get("overall_verdict") or "").lower()
        if verdict not in {"violation", "no_violation", "indeterminate"}:
            verdict = "violation" if violations else (
                "indeterminate" if any(f.verdict == "indeterminate" for f in verified) else "no_violation"
            )
        if violations:
            verdict = "violation"

        assessment = Assessment(
            case_id=case.case_id,
            run_id=run_id,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            mode="agent",
            provider=self.rt.llm.provider,
            model=self.rt.llm.model,
            prompt_version=prompts.PROMPT_VERSION,
            pipeline_version=str(self.config.get("agent.version", "0")),
            summary=str(final.get("summary") or _auto_summary(violations, case.case_id)),
            overall_verdict=verdict,  # type: ignore[arg-type]
            overall_severity=_worst(violations) if violations else "advisory",
            confidence=float(final.get("confidence") or _mean([f.confidence for f in violations]) or 0.0),
            findings=verified,
            penalty=penalty,
            facts=memory.facts.as_dict(),
            fact_observations=list(memory.facts.observations.values()),
            rule_checks=memory.rule_checks,
            cited_clauses=sorted({f.clause_id for f in violations}),
            # Insertion order, NOT sorted. `clauses_seen` is keyed as clauses are retrieved, so this is
            # "the order the agent met them in" — which is exactly what recall@k and MRR need. Sorting
            # it alphabetically (as this line used to) made the agent's retrieval look 10 points worse
            # than the workflow's while changing nothing the agent actually decided: a ranked-list
            # metric fed an unranked list measures the report, not the system.
            retrieved_clauses=[chunk.clause_no for chunk in memory.clauses_seen.values()],
            similar_cases=memory.precedents,
            guardrail_flags=flags,
            usage={
                "provider": self.rt.llm.provider,
                "model": self.rt.llm.model,
                **usage.as_dict(),
                "cost_usd": round(cost, 6),
                "tool_calls": memory.calls,
                "tools_used": sorted(memory.used()),
                "iterations": len(steps),
            },
            latency_ms=latency_ms,
        )
        assessment.guardrail_flags.extend(apply_deterministic_floor(assessment, memory.rule_checks, memory.facts))
        for reason in memory.review_reasons:
            assessment.guardrail_flags.append(
                GuardrailFlag(code="agent_escalation", severity="warning", message=reason)
            )
        if incomplete_reason:
            assessment.guardrail_flags.append(
                GuardrailFlag(code="agent_incomplete", severity="blocking",
                              message=f"agent stopped before concluding: {incomplete_reason}",
                              refs=[incomplete_reason])
            )
            assessment.warnings.append(incomplete_reason)
        min_clauses = int((self.config.section("agent.stop_conditions") or {}).get("min_clauses_considered", 3))
        if len(memory.clauses_seen) < min_clauses:
            assessment.guardrail_flags.append(
                GuardrailFlag(code="thin_investigation", severity="warning",
                              message=(f"agent examined {len(memory.clauses_seen)} clause(s); policy floor is "
                                       f"{min_clauses}. Retrieval was probably too narrow."),
                              refs=[str(len(memory.clauses_seen))])
            )
        if bool((self.config.section("agent.stop_conditions") or {}).get("require_validated_citations", True)) \
                and violations and not memory.citations:
            assessment.guardrail_flags.append(
                GuardrailFlag(code="citations_unvalidated", severity="blocking",
                              message="agent asserted violations without calling validate_citations.")
            )
        reasons = route_to_human_review(assessment, self.config) + memory.review_reasons
        assessment.review_reasons = sorted(set(reasons))
        assessment.requires_human_review = bool(assessment.review_reasons)
        assessment.steps = [step.model_dump(mode="json") for step in steps]

        from .trace import save_trace

        trace_path = save_trace(self.config, run_id, steps, memory)
        assessment.usage["trace"] = str(trace_path)
        # One renderer for both execution modes, on purpose. The artefact is a function of the
        # Assessment, not of how it was produced: two renderers drift, and then the same findings
        # look different depending on whether a workflow or an agent wrote them — which is exactly
        # the inconsistency a reviewer would notice first.
        from ..workflow.report import render_markdown, write_artifacts

        markdown = render_markdown(assessment, context, memory.facts)
        assessment.usage["artifacts"] = write_artifacts(self.config, assessment, markdown)
        self.rt.store.save_assessment(assessment.to_payload())
        log.info(
            "agent result case=%s verdict=%s severity=%s band=%s citations=%.0f%% tool_calls=%d usd=%.4f",
            case.case_id, assessment.overall_verdict, assessment.overall_severity, penalty.band,
            assessment.citation_validity() * 100, memory.calls, cost,
        )
        return assessment

    def _render_trace(self, steps: list[AgentStep], registry: ToolRegistry) -> str:
        lines = [f"agent trace {registry.memory.case_id} ({self.rt.llm.provider}/{self.rt.llm.model})",
                 "=" * 72]
        for step in steps:
            lines.append(f"[{step.index}] {step.note or 'plan'}  ({step.latency_ms:.0f} ms, "
                         f"in={step.tokens_in} out={step.tokens_out})")
            if step.thought:
                lines.append(f"    thought: {step.thought[:220]}")
            for call, result in zip(step.tool_calls, step.results):
                arguments = json.dumps(call.arguments, default=str)
                summary = json.dumps(result.content, default=str) if result.ok else result.error
                lines.append(f"    -> {call.name}({arguments[:160]})")
                lines.append(f"       {'ok' if result.ok else 'ERR'} {summary[:220]}")
        lines.append("-" * 72)
        lines.append(f"tools used: {', '.join(sorted(registry.memory.used())) or 'none'}")
        lines.append(f"clauses seen: {', '.join(sorted(registry.memory.clauses_seen)) or 'none'}")
        lines.append(f"fired rules: {', '.join(c.rule_id for c in registry.memory.rule_checks if c.fired) or 'none'}")
        return "\n".join(lines)


# ---------------------------------------------------------------- helpers
def _parse_final(text: str) -> dict[str, Any]:
    from ..llm.base import extract_json

    data = extract_json(text or "")
    if isinstance(data, dict) and "assessment" in data and isinstance(data["assessment"], dict):
        merged = dict(data["assessment"])
        merged.update({k: v for k, v in data.items() if k != "assessment"})
        return merged
    return data if isinstance(data, dict) else {}


def _resolve_findings(final: dict[str, Any], memory: Any) -> list[Finding]:
    """Model output wins where it spoke; the deterministic draft covers the rest.

    This merge rule is deliberate: an offline or terse model must not lose an objective breach
    simply because it did not restate it, and a verbose model must not delete one.
    """
    rows = list(final.get("findings") or [])
    if not rows:
        rows = list(memory.draft_findings)
    merged: dict[str, Finding] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        clause = normalise_clause_ref(str(raw.get("clause_id", "")))
        if not clause:
            continue
        verdict = str(raw.get("verdict", "indeterminate"))
        severity = str(raw.get("severity", "minor"))
        chunk = memory.clauses_seen.get(clause.upper())
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.4))))
        except (TypeError, ValueError):
            confidence = 0.4
        merged[clause.upper()] = Finding(
            clause_id=clause,
            policy_id=str(raw.get("policy_id") or (chunk.policy_id if chunk else "")),
            clause_title=str(raw.get("clause_title") or (chunk.clause_title if chunk else "")),
            verdict=verdict if verdict in {"violation", "no_violation", "indeterminate"} else "indeterminate",
            severity=severity if severity in {"critical", "major", "minor", "advisory"} else "minor",
            confidence=confidence,
            quoted_text=str(raw.get("quoted_text") or "")[:600],
            reasoning=str(raw.get("reasoning") or "")[:1200],
            customer_impact=str(raw.get("customer_impact") or "")[:600],
            remediation=str(raw.get("remediation") or "")[:600],
            rule_refs=[str(r) for r in (raw.get("rule_refs") or [])],
        )
    for raw in memory.draft_findings:  # never lose an objective breach
        clause = normalise_clause_ref(str(raw.get("clause_id", ""))).upper()
        if raw.get("verdict") == "violation" and clause not in merged:
            merged[clause] = Finding(
                clause_id=clause,
                verdict="violation",
                severity=str(raw.get("severity", "major")),  # type: ignore[arg-type]
                confidence=float(raw.get("confidence", 0.8)),
                quoted_text=str(raw.get("quoted_text") or "")[:600],
                reasoning=(str(raw.get("reasoning") or "") +
                           " [carried from the deterministic draft; the agent omitted it]").strip(),
                rule_refs=[str(r) for r in (raw.get("rule_refs") or [])],
            )
    return list(merged.values())


def _context_from_memory(memory: Any, *, query: str) -> RetrievedContext:
    hits = [
        SearchHit(chunk=chunk, score=1.0, sources=["agent-memory"],
                  reasons=["fetched by the agent during investigation"])
        for chunk in sorted(memory.clauses_seen.values(), key=lambda c: c.clause_no)
    ]
    return RetrievedContext(query=query, hits=hits)


def _shrink(value: Any, limit: int = 1400) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text[:limit] + ("…" if len(text) > limit else "")


def _compact(messages: list[Message], *, keep: int = 12) -> list[Message]:
    """Keep the transcript bounded: oldest observations are dropped, never the opening payload."""
    if len(messages) <= keep:
        return messages
    return [messages[0]] + messages[-(keep - 1):]


def _budget_stop(calls: int, usage: Usage, cost: float, max_calls: int, max_tokens: int,
                 max_cost: float) -> str:
    if calls >= max_calls:
        return f"tool-call budget exhausted ({calls}/{max_calls})"
    if usage.total_tokens >= max_tokens:
        return f"token budget exhausted ({usage.total_tokens}/{max_tokens})"
    if cost >= max_cost > 0:
        return f"cost budget exhausted (USD {cost:.4f}/{max_cost:.4f})"
    return ""


def _worst(findings: list[Finding]) -> str:
    order = {"advisory": 0, "minor": 1, "major": 2, "critical": 3}
    return max((f.severity for f in findings), key=lambda s: order.get(s, 0), default="advisory")


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def _auto_summary(violations: list[Finding], case_id: str) -> str:
    if not violations:
        return (f"No breach established for {case_id} on the facts verified during the investigation. "
                "Thresholds tested are recorded in the audit trail.")
    clauses = ", ".join(sorted({f.clause_id for f in violations}))
    return (f"{len(violations)} breach(es) established for {case_id} against {clauses}, on the basis of the "
            "deterministic control checks and clause text recorded in the trace.")


__all__ = ["ComplianceAgent", "SYSTEM_AGENT", "ToolRegistry", "ToolSpec"]
