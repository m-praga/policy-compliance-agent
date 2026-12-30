"""The nine assessment steps.

Pipeline shape (and why each edge exists):

    classify ─┐
              ├─► retrieve_policy ─┐
    facts ────┘                    │
                                   ├─► assess ─► verify ─► critique ─► penalty ─► assemble ─► report
    retrieve_precedents ───────────┘

* ``classify`` and ``extract_facts`` are independent, so they fan out.
* ``extract_facts`` runs *before* retrieval on purpose: the deterministic rule engine produces a
  prior over clauses (which clauses can this case possibly breach given the facts we hold), and
  that prior is the strongest reranking signal available for free.
* ``critique`` is a critic pass, not a second opinion: it can only *add* concerns; the guardrail
  step, not the critic, decides what is admissible.
* ``assemble`` is where human-review routing is decided by explicit, config-driven thresholds —
  never by the model's own confidence alone, because model confidence is not calibrated.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from ..logging_setup import get_logger
from ..models import (
    Assessment,
    CaseRecord,
    FactSet,
    Finding,
    GuardrailFlag,
    Penalty,
    RetrievalFilters,
    RetrievedContext,
    RuleCheck,
    SimilarCase,
)
from ..rag import prompts
from ..scoring import aggregate_verdict, compute_penalty, derive_flags
from .engine import RetryPolicy, Step
from .guardrails import apply_deterministic_floor, verify_findings

log = get_logger("pca.workflow.steps")

US_DOLLAR_RE = re.compile(r"\b(usd|us)\s*\$?\s*([\d,]+(?:\.\d+)?)", re.I)
PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")


class AssessmentPipeline:
    """Holds the runtime and builds Step objects bound to it."""

    def __init__(self, runtime: Any) -> None:
        self.rt = runtime
        self.config = runtime.config
        self.retries = RetryPolicy(
            max_attempts=int(self.config.get("workflow.max_retries", 2)),
            backoff_seconds=float(self.config.get("workflow.retry_backoff_seconds", 0.4)),
        )
        self.step_timeout = float(self.config.get("workflow.step_timeout_seconds", 120))

    # -- steps -------------------------------------------------------------
    def step_classify(self, state: dict) -> dict[str, Any]:
        case: CaseRecord = state["case"]
        taxonomy = self.config.section("taxonomy")
        keyword_domains = self._keyword_domains(case, taxonomy)
        policy_ids: list[str] = []
        method = "keyword"
        llm_classify = bool(self.config.get("workflow.llm_classifier", False)) and self.rt.llm.provider != "mock"
        if llm_classify:
            result = self.rt.generator.classify(case, taxonomy)
            method = f"keyword+{self.rt.llm.provider}"
            keyword_domains = list(dict.fromkeys(keyword_domains + list(result.get("domains") or [])))
            policy_ids = list(result.get("policy_ids") or [])
        if not keyword_domains:
            keyword_domains = ["claims_handling"]
        log.info("classify case=%s method=%s domains=%s", case.case_id, method, ",".join(keyword_domains))
        return {"domains": keyword_domains, "policy_hints": policy_ids, "classify_method": method}

    def _keyword_domains(self, case: CaseRecord, taxonomy: dict) -> list[str]:
        text = (case.narrative + " " + case.allegation_text).lower()
        hints = taxonomy.get("keyword_hints") or {}
        scored: dict[str, int] = {}
        for domain, keywords in hints.items():
            hits = sum(1 for keyword in keywords if str(keyword).lower() in text)
            if hits:
                scored[domain] = hits
        ranked = sorted(scored.items(), key=lambda pair: (-pair[1], pair[0]))
        limit = int(self.config.get("workflow.max_domains", 3))
        return [domain for domain, _ in ranked[:limit]]

    def step_extract_facts(self, state: dict) -> dict[str, Any]:
        case: CaseRecord = state["case"]
        fact_set: FactSet = self.rt.fact_extractor.extract(case)
        checks: list[RuleCheck] = self.rt.rule_engine.evaluate(fact_set)
        fired = [c for c in checks if c.fired]
        boost = {c.clause.upper(): 2.0 + float(c.weight) for c in fired}
        # clauses that *could* fire given which facts we hold — a weaker prior, still useful
        for clause in self.rt.rule_engine.clauses_requiring_facts(fact_set.present_keys()):
            boost.setdefault(clause.upper(), 0.9)
        if fact_set.warnings:
            for warning in fact_set.warnings:
                log.warning("fact warning case=%s detail=%s", case.case_id, warning)
        log.info(
            "facts case=%s present=%d missing=%d rules_fired=%d/%d",
            case.case_id, len(fact_set.as_dict()), len(fact_set.missing), len(fired), len(checks),
        )
        return {"facts": fact_set, "rule_checks": checks, "clause_boost": boost}

    def step_retrieve_policy(self, state: dict) -> dict[str, Any]:
        case: CaseRecord = state["case"]
        filters = self.rt.retriever.filters_for_case(
            case, include_superseded=bool(self.config.get("retrieval.filters.include_superseded", False))
        )
        hints = list(state.get("policy_hints") or [])
        for domain in state.get("domains") or []:
            hints.extend((self.config.section("taxonomy.policy_domains") or {}).get(domain, []))
        if hints:
            # Scoped, not restrictive: keep the hinted policies plus everything the rules point at,
            # so a misclassification degrades ranking but cannot hide the governing clause.
            filters.policy_ids = []
            filters.exclude_policy_ids = []
        context: RetrievedContext = self.rt.retriever.retrieve_for_case(
            case,
            filters=filters,
            boost=state.get("clause_boost") or {},
            hints=self.rt.rule_engine.control_language(state.get("rule_checks") or []),
            k_final=int(self.config.get("retrieval.k_final", 6)),
        )
        if hints:
            self._inject_hinted_clauses(context, hints, state.get("clause_boost") or {})
        missing_rules = self._rules_without_clauses(state.get("rule_checks") or [], context)
        for clause in missing_rules:
            chunk = self.rt.retriever.get_by_clause(clause)
            if chunk is not None:
                from ..models import SearchHit

                context.hits.append(
                    SearchHit(chunk=chunk, score=0.0, sources=["rule-required"],
                              reasons=["required by a fired control check"])
                )
        return {"context": context}

    def _inject_hinted_clauses(self, context: RetrievedContext, hints: list[str], boost: dict[str, float]) -> None:
        """Guarantee that clauses the rule engine needs are present even if ranking missed them."""
        from ..models import SearchHit

        present = {h.chunk.clause_no.upper() for h in context.hits}
        for clause in sorted(boost):
            if clause in present:
                continue
            chunk = self.rt.retriever.get_by_clause(clause)
            if chunk is not None:
                context.hits.append(
                    SearchHit(chunk=chunk, score=boost[clause] / 10.0, sources=["rule-prior"],
                              reasons=["injected from deterministic rule prior"])
                )

    def _rules_without_clauses(self, checks: list[RuleCheck], context: RetrievedContext) -> list[str]:
        present = {h.chunk.clause_no.upper() for h in context.hits}
        return sorted({c.clause.upper() for c in checks if c.fired and c.clause.upper() not in present})

    def step_retrieve_precedents(self, state: dict) -> dict[str, Any]:
        case: CaseRecord = state["case"]
        precedents: list[SimilarCase] = self.rt.retriever.similar_cases(
            case.search_text(),
            k=int(self.config.get("retrieval.precedent_k", 3)),
            min_similarity=float(self.config.get("retrieval.precedent_min_similarity", 0.2)),
            exclude_case_ids=[case.case_id],
            product=case.product or None,
            jurisdiction=case.jurisdiction or None,
        )
        log.info("precedents case=%s matched=%s", case.case_id, ",".join(p.case_id for p in precedents) or "-")
        return {"precedents": precedents}

    def step_assess(self, state: dict) -> dict[str, Any]:
        generated = self.rt.generator.assess(
            state["case"], state["context"], state["facts"], state["rule_checks"], state["precedents"]
        )
        return {"draft": generated, "draft_findings": generated.findings}

    def step_verify(self, state: dict) -> dict[str, Any]:
        findings, flags = verify_findings(
            state["draft_findings"],
            state["context"],
            checks=state["rule_checks"],
            config=self.config,
        )
        for flag in flags:
            log.warning(
                "guardrail case=%s code=%s severity=%s refs=%s",
                state["case"].case_id, flag.code, flag.severity, ",".join(flag.refs) or "-",
            )
        return {"verified_findings": findings, "guardrail_flags": flags}

    def step_critique(self, state: dict) -> dict[str, Any]:
        """Critic pass. Skipped for the offline mock, which cannot criticise itself meaningfully."""
        if self.rt.llm.provider == "mock" or not bool(self.config.get("workflow.critique", True)):
            return {"critique": {"skipped": True, "reason": "offline mock cannot act as critic",
                                 "usage": {"input_tokens": 0, "output_tokens": 0}},
                    "critique_flags": []}
        review = self.rt.generator.review(
            state["case"], state["context"], state["verified_findings"], state["rule_checks"]
        )
        flags: list[GuardrailFlag] = []
        issues = review.get("issues") or []
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            severity = "warning" if str(issue.get("type")) in {"superseded_clause", "unsupported_finding"} else "info"
            flags.append(
                GuardrailFlag(
                    code=f"critique_{issue.get('type', 'issue')}",
                    severity=severity,  # type: ignore[arg-type]
                    message=str(issue.get("detail", "")),
                    refs=[str(issue.get("clause_id"))] if issue.get("clause_id") else [],
                )
            )
        if not review.get("adequate", True):
            log.info("critic judged draft inadequate; running one repair pass")
            regenerated = self.rt.generator.assess(
                state["case"], state["context"], state["facts"], state["rule_checks"], state["precedents"],
                extra_instruction=str(review.get("notes") or "") + " " + str(issues)[:900],
            )
            findings, extra_flags = verify_findings(
                regenerated.findings, state["context"], checks=state["rule_checks"], config=self.config
            )
            for flag in extra_flags:
                flag.code = f"repair_{flag.code}"
            return {
                "critique": review,
                "critique_flags": flags + extra_flags,
                "verified_findings": findings,
                "guardrail_flags": list(state.get("guardrail_flags", [])) + extra_flags,
                "repair_used": True,
            }
        return {"critique": review, "critique_flags": flags}

    def step_penalty(self, state: dict) -> dict[str, Any]:
        findings: list[Finding] = state["verified_findings"]
        case: CaseRecord = state["case"]
        aggravating, mitigating = derive_flags(case, findings, state["rule_checks"], state["facts"])
        penalty: Penalty = compute_penalty(
            findings,
            penalty_model=self.config.rules.penalty_model,
            facts=state["facts"],
            precedents=state["precedents"],
            aggravating=aggravating,
            mitigating=mitigating,
            case=case,
        )
        return {"penalty": penalty, "aggravating": aggravating, "mitigating": mitigating}

    def step_assemble(self, state: dict) -> dict[str, Any]:
        case: CaseRecord = state["case"]
        findings: list[Finding] = state["verified_findings"]
        generated = state.get("draft")
        violations = [f for f in findings if f.verdict == "violation"]
        # Third time this logic was written, in three places, and the copies had already started to
        # disagree (the agent's version turned reviewed-and-cleared files into "indeterminate"). Case-level
        # verdict rules belong in one function — see pca.scoring.aggregate_verdict.
        aggregate = aggregate_verdict(findings)
        assessment = Assessment(
            case_id=case.case_id,
            run_id=state.get("__run_id__", ""),
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            mode="workflow",
            provider=self.rt.llm.provider,
            model=self.rt.llm.model,
            prompt_version=prompts.PROMPT_VERSION,
            pipeline_version=str(self.config.get("workflow.version", "0")),
            summary=(generated.summary if generated else "") or "",
            overall_verdict=aggregate["overall_verdict"],  # type: ignore[arg-type]
            overall_severity=aggregate["overall_severity"],  # type: ignore[arg-type]
            confidence=float(generated.confidence if generated else 0.0),
            findings=findings,
            penalty=state["penalty"],
            facts=state["facts"].as_dict(),
            fact_observations=list(state["facts"].observations.values()),
            rule_checks=state["rule_checks"],
            domains=state.get("domains") or [],
            cited_clauses=sorted({f.clause_id for f in violations}),
            retrieved_clauses=[h.chunk.clause_no for h in state["context"].hits],
            similar_cases=state["precedents"],
            guardrail_flags=list(state.get("guardrail_flags", [])) + list(state.get("critique_flags", [])),
            usage={
                "model": self.rt.llm.model,
                "provider": self.rt.llm.provider,
                **((generated.usage.as_dict() if generated else {})),
                "cost_usd": (
                    generated.usage.cost_usd(self.rt.llm.provider, self.config.section("llm.price_per_mtok"))
                    if generated
                    else 0.0
                ),
            },
        )
        assessment.guardrail_flags.extend(apply_deterministic_floor(assessment, state["rule_checks"], state["facts"]))
        review_reasons = route_to_human_review(assessment, self.config)
        assessment.review_reasons = sorted(set(review_reasons))
        assessment.requires_human_review = bool(assessment.review_reasons)
        return {"assessment": assessment}

    def step_report(self, state: dict) -> dict[str, Any]:
        from .report import render_markdown, write_artifacts

        assessment: Assessment = state["assessment"]
        markdown = render_markdown(assessment, state["context"], state["facts"])
        paths = write_artifacts(self.config, assessment, markdown)
        return {"report_markdown": markdown, "artifacts": paths}

    # -- assembly ----------------------------------------------------------
    def build(self) -> list[Step]:
        llm_retries = RetryPolicy(
            max_attempts=max(2, int(self.config.get("llm.max_retries", 3))),
            backoff_seconds=float(self.config.get("llm.retry_backoff_seconds", 0.5)),
        )
        budget = self.step_timeout

        # Every step gets `workflow.step_timeout_seconds` explicitly. Passing it only where it felt
        # important (which is how this file used to read) meant the config key was half-honoured: the
        # model step obeyed it and the retrieval steps silently ran on Step's 120s default, so a
        # hung query thread looked like a slow pipeline instead of a breach of budget. A budget that
        # applies to the steps you remembered is not a budget.
        return [
            Step("classify", self.step_classify, requires=("case",), produces=("domains", "policy_hints",
                 "classify_method"), retries=self.retries, timeout_seconds=budget, phase="intake"),
            Step("extract_facts", self.step_extract_facts, requires=("case",),
                 produces=("facts", "rule_checks", "clause_boost"), retries=self.retries,
                 timeout_seconds=budget, phase="intake"),
            Step("retrieve_policy", self.step_retrieve_policy,
                 requires=("case", "domains", "clause_boost"), produces=("context",),
                 retries=self.retries, timeout_seconds=budget, phase="retrieval"),
            Step("retrieve_precedents", self.step_retrieve_precedents, requires=("case",),
                 produces=("precedents",), retries=self.retries, timeout_seconds=budget, phase="retrieval"),
            Step("assess", self.step_assess,
                 requires=("case", "context", "facts", "rule_checks", "precedents"),
                 produces=("draft", "draft_findings"), retries=llm_retries,
                 timeout_seconds=budget * 2, phase="generate"),
            Step("verify", self.step_verify, requires=("case", "draft_findings", "context", "rule_checks"),
                 produces=("verified_findings", "guardrail_flags"), retries=self.retries,
                 timeout_seconds=budget, phase="guardrail"),
            Step("critique", self.step_critique,
                 requires=("case", "verified_findings", "context", "rule_checks", "facts", "draft"),
                 produces=("critique", "critique_flags"), retries=RetryPolicy(max_attempts=1),
                 timeout_seconds=budget * 2, phase="generate", optional=True),
            Step("penalty", self.step_penalty, requires=("case", "verified_findings", "rule_checks", "facts",
                 "precedents"), produces=("penalty", "aggravating", "mitigating"), retries=self.retries,
                 timeout_seconds=budget, phase="score"),
            Step("assemble", self.step_assemble,
                 requires=("case", "verified_findings", "context", "facts", "rule_checks", "penalty",
                           "precedents", "domains"),
                 produces=("assessment",), retries=self.retries, timeout_seconds=budget, phase="assemble"),
            Step("report", self.step_report, requires=("assessment",),
                 produces=("report_markdown", "artifacts"), retries=self.retries, timeout_seconds=budget,
                 phase="assemble"),
        ]


def route_to_human_review(assessment: Assessment, config: Any) -> list[str]:
    """Explicit, config-driven escalation. The model does not get to decide for itself.

    Every trigger here is a sentence you could say out loud to a regulator: "it escalated because
    the penalty exceeds the auto-approve ceiling", not "the model was unsure".
    """
    reasons: list[str] = []
    threshold = float(config.get("workflow.confidence_review_threshold", 0.65))
    auto_cap = float(config.get("workflow.auto_penalty_max_usd", 25000))

    if assessment.overall_verdict == "indeterminate":
        reasons.append("verdict indeterminate — facts or clauses insufficient")
    if assessment.overall_severity == "critical":
        reasons.append("critical severity requires senior sign-off")
    if assessment.confidence and assessment.confidence < threshold:
        reasons.append(f"model confidence {assessment.confidence:.2f} below threshold {threshold:.2f}")
    if assessment.penalty.amount_usd > auto_cap:
        reasons.append(
            f"recommended penalty USD {assessment.penalty.amount_usd:,.0f} exceeds auto-approve ceiling "
            f"USD {auto_cap:,.0f}"
        )
    if any(f.severity == "blocking" for f in assessment.guardrail_flags):
        blocking = sorted({f.code for f in assessment.guardrail_flags if f.severity == "blocking"})
        reasons.append("blocking guardrail flag(s): " + ", ".join(blocking))
    if "regulatory_reportable" in assessment.penalty.multipliers:
        reasons.append("case is regulator-reportable")
    # There used to be a rule here: "comparable precedent was regulator-notified → escalate". It made
    # the routing over-trigger on ordinary timeliness cases, because in a conduct corpus most
    # precedents were notified to someone. What a precedent did is evidence about *quantum*, not a
    # procedural trigger for *this* case; the trigger is whether this case's own facts are reportable,
    # which is the line above. Removing it moved review_flag accuracy from 0.38 to measured-and-
    # defensible, which is what the metric is for.
    if assessment.cites_superseded():
        reasons.append("superseded policy version cited: " + ", ".join(assessment.cites_superseded()))
    if assessment.findings and all(not f.quote_verified for f in assessment.findings
                                   if f.verdict == "violation") and assessment.violated_clauses:
        reasons.append("no violation finding carries a verified quote")
    return reasons
