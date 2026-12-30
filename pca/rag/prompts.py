"""Prompt assembly.

Versioned on purpose (``PROMPT_VERSION`` is stamped into every artefact and every eval row),
because prompt text is code: if you cannot say which prompt produced a shipped decision, you
cannot reproduce or defend it.

Habits encoded here, all of which are examinable:

* Instructions in ``system``; data in ``user``. Never concatenate them into one blob.
* The model receives *only* the clauses that retrieval selected, as JSON, with ids. It is told
  it may not cite anything else — so "did retrieval fail, or did the model invent it?" is
  always answerable.
* Verbatim quotes are required. A quote you can string-match against the source is a grounded
  claim; a paraphrase is a hope.
* No arithmetic. Penalty maths, day counts and threshold comparisons come from the rule engine,
  injected as ``rule_hits``. The model interprets and explains.
* An explicit abstain path (``indeterminate``) with a reason. Models that are never allowed to
  abstain do not abstain; they confabulate.
* We ask for structured reasons, not a private chain of thought. Auditable rationale beats
  un-auditable monologue, and it is what a regulator would actually accept.
* Precedents are shown *with their outcomes* as few-shot exemplars — retrieval-selected few-shot
  beats a fixed example list because the analogue is chosen per case.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

from ..models import FactSet, Finding, HistoricalCase, RuleCheck, RetrievedContext
from ..text_utils import snippet

PROMPT_VERSION = "2026-01-v3"

SEVERITY_LADDER = """Severity ladder (use these definitions, do not invent your own):
- critical: regulatory reportable, or customer suffered financial/health detriment, or a control
  designed to prevent harm was bypassed (unnotified exclusion, no STR, unauthorised data use).
- major: mandated standard missed with real customer or control consequence (timeliness beyond
  one band, missing sign-off, complaint unanswered).
- minor: documentation or process defect with no customer detriment.
- advisory: observation, no breach, or a guidance (non-binding) expectation only."""

SYSTEM_ASSESSMENT = f"""You are the assessment engine of an insurance agency's Compliance Assessment function.
You assess one case at a time against the policy clauses provided to you.

Non-negotiable rules:
1. Cite only clause ids that appear in `clauses`. If the right clause was not provided, say so
   in `missing_context` — do not name a clause you were not given, and do not paraphrase policy
   from memory. Agency policy is not general insurance knowledge.
2. Every `violation` finding must carry `quoted_text`: a contiguous verbatim substring of that
   clause's `text`. If you cannot quote it, the finding is not grounded.
3. `rule_hits` are computed by deterministic control checks over verified facts. They are
   evidence, and they are already true — do not recompute, re-round or second-guess their
   arithmetic. Your job is the part a lookup cannot do: interpret the facts against the clause,
   weigh precedent, decide severity where the clause has penumbra, and state remediation.
4. Where a rule check reports `fact_unavailable`, do not assume the fact. Use verdict
   `indeterminate` and name the fact you need in `missing_facts`.
5. A document marked `binding=false` or `status!=active` is guidance or a superseded version. It
   can never support a violation finding. If the file note relies on a superseded threshold, say
   so explicitly — misapplying a retired standard is itself the issue.
6. Absence of a breach is a legitimate answer. If the facts sit inside every applicable
   threshold, return `overall_verdict: "no_violation"` and do not manufacture a finding to look
   thorough. Do not average away a real breach either: one clear breach is a breach.
7. Never invent facts, dates, amounts or clause numbers not present in the input.

{SEVERITY_LADDER}

Severity is per clause, then overall severity is the highest per-clause severity. Confidence is
your calibrated certainty for that finding (0.2 uncertain, 0.5 mixed evidence, 0.9 objective
threshold demonstrably exceeded) — not a self-graded score you can inflate by being verbose.

Respond with JSON only, exactly this shape:
{{"findings":[{{"clause_id":"...","verdict":"violation|no_violation|indeterminate",
"severity":"critical|major|minor|advisory","confidence":0.0,"quoted_text":"...",
"reasoning":"the facts and why they do or do not breach this clause",
"customer_impact":"...","remediation":"...","rule_refs":["R-..."]}}],
"overall_verdict":"violation|no_violation|indeterminate","overall_severity":"critical|major|minor|advisory",
"confidence":0.0,"summary":"two or three sentences a claims manager could act on",
"missing_facts":["fact_name"],"missing_context":["what clause should have been retrieved but was not"]}}"""

SYSTEM_ANSWER = """You answer questions about the agency's own policy library, using only the supplied clauses.
Start with the direct answer, then the operative thresholds, then cite the clause id and version
for each statement. If the supplied clauses do not answer the question, say exactly:
"Not established from the provided policy extracts" and name what you would need. Never answer
from general insurance practice."""

SYSTEM_REVIEW = """You are the quality reviewer of a drafted compliance assessment. You are not trying to be
agreeable. For each allegation in the case, decide whether the draft addressed it and whether
the clause reasoning is sound. Flag: (a) allegations never addressed, (b) findings whose quoted
text does not support the reasoning, (c) contradictions between a deterministic rule hit and the
draft's verdict, (d) severity that does not match the ladder, (e) a violation finding resting on
guidance or a superseded clause. Respond with JSON only:
{"adequate":true|false,"issues":[{"type":"...","clause_id":"...","detail":"..."}],
"missed_clauses":["..."],"severity_challenge":"agree|raise|lower","notes":"..."}"""

SYSTEM_CLASSIFY = """You triage a policy-conduct case into policy domains so retrieval can scope itself.
Respond with JSON only: {"domains":["claims_handling",...],"policy_ids":["POL-..."],
"reason":"one sentence"}. Use only domains and policy ids listed in the taxonomy you are given."""


# --------------------------------------------------------------------------
# payload builders
# --------------------------------------------------------------------------
def clause_payload(context: RetrievedContext, *, quote_chars: int = 520) -> list[dict[str, Any]]:
    payload = []
    for hit in context.hits:
        chunk = hit.chunk
        payload.append(
            {
                "clause_id": chunk.clause_no,
                "policy_id": chunk.policy_id,
                "policy_title": chunk.policy_title,
                "version": chunk.version,
                "status": chunk.status,
                "binding": bool(chunk.binding),
                "clause_title": chunk.clause_title,
                "severity_class": chunk.severity_class,
                "effective_date": str(chunk.effective_date or ""),
                "applies_to": chunk.applies_to,
                "text": chunk.plain_text()[: quote_chars * 3],
                "retrieval_reasons": hit.reasons[:3],
            }
        )
    return payload


def case_payload(case: Any, fact_set: FactSet | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "case_id": case.case_id,
        "received_date": str(case.received_date or ""),
        "jurisdiction": case.jurisdiction,
        "product": case.product,
        "channel": case.channel,
        "policy_inception": str(case.policy_inception or ""),
        "referral_source": getattr(case, "referral_source", ""),
        "allegations": list(case.allegations),
        "narrative": case.narrative,
        "documents_on_file": list(case.documents_on_file),
        "customer_context": case.customer_context or {},
    }
    if case.claimed_amount:
        payload["claimed_amount"] = case.claimed_amount.model_dump()
    if case.paid_amount:
        payload["paid_amount"] = case.paid_amount.model_dump()
    if fact_set is not None:
        payload["verified_facts"] = [
            {"fact": obs.fact, "value": obs.value, "unit": obs.unit, "source": obs.source,
             "confidence": round(obs.confidence, 2)}
            for obs in fact_set.observations.values()
            if obs.value is not None
        ]
        missing = fact_set.missing
        if missing:
            payload["facts_not_available"] = missing[:20]
    return payload


def rule_payload(checks: Sequence[RuleCheck]) -> list[dict[str, Any]]:
    output = []
    for check in checks:
        row: dict[str, Any] = {
            "rule_id": check.rule_id,
            "clause": check.clause,
            "fired": bool(check.fired),
            "severity": check.severity,
            "rationale": check.rationale,
            "detail": check.detail,
        }
        if check.fact and check.observed is None:
            row["fact_unavailable"] = check.fact
        if check.fired and check.observed is not None:
            row["observed"] = check.observed
            row["threshold"] = check.threshold
        output.append(row)
    return output


def precedent_payload(precedents: Sequence[Any]) -> list[dict[str, Any]]:
    rows = []
    for item in precedents:
        rows.append(
            {
                "case_id": item.case_id,
                "similarity": item.score,
                "cited_clauses": list(item.cited_clauses),
                "severity": item.severity,
                "penalty_band": item.penalty_band,
                "regulator_notified": item.regulator_notified,
                "outcome": item.outcome,
            }
        )
    return rows


def build_assessment_request_payload(
    case: Any,
    context: RetrievedContext,
    fact_set: FactSet | None,
    checks: Sequence[RuleCheck],
    precedents: Sequence[Any],
    *,
    extra_instruction: str = "",
) -> str:
    payload = {
        "task": "assess_case",
        "prompt_version": PROMPT_VERSION,
        "case": case_payload(case, fact_set),
        "clauses": clause_payload(context),
        "rule_hits": rule_payload(checks),
        "precedents": precedent_payload(precedents),
    }
    if extra_instruction:
        payload["reviewer_feedback"] = extra_instruction
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_answer_payload(question: str, context: RetrievedContext) -> str:
    payload = {
        "question": question,
        "clauses": [
            {
                "clause_id": hit.chunk.clause_no,
                "citation": hit.chunk.citation,
                "binding": bool(hit.chunk.binding),
                "status": hit.chunk.status,
                "text": hit.chunk.plain_text(),
            }
            for hit in context.hits
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_review_payload(
    case: Any, context: RetrievedContext, findings: Sequence[Finding], checks: Sequence[RuleCheck]
) -> str:
    payload = {
        "task": "review_draft",
        "case": case_payload(case),
        "available_clause_ids": [h.chunk.clause_no for h in context.hits],
        "rule_hits": rule_payload(checks),
        "draft_findings": [
            {
                "clause_id": f.clause_id,
                "verdict": f.verdict,
                "severity": f.severity,
                "quoted_text": f.quoted_text,
                "reasoning": f.reasoning,
            }
            for f in findings
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_classification_payload(case: Any, taxonomy: dict[str, Any], *, top_n: int = 3) -> str:
    payload = {
        "task": "classify_domains",
        "case": {
            "product": case.product,
            "jurisdiction": case.jurisdiction,
            "channel": case.channel,
            "allegations": list(case.allegations),
            "narrative_excerpt": snippet(case.narrative, "", window=900),
        },
        "taxonomy": {"domains": list(taxonomy.get("policy_domains", {}).keys()),
                     "policy_ids": sorted({p for ps in taxonomy.get("policy_domains", {}).values() for p in ps})},
        "max_domains": top_n,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def exemplar_block(cases: Iterable[HistoricalCase]) -> str:
    """Few-shot precedents rendered for the prompt. Outcome-first, because the outcome is the label."""
    blocks = []
    for case in cases:
        adjudication = case.adjudication
        blocks.append(
            "\n".join(
                [
                    f"- {case.case_id} ({case.product}, {case.jurisdiction}) — "
                    f"{'upheld' if adjudication.substantiated else 'not upheld'}"
                    + (", partly" if adjudication.partly_substantiated else ""),
                    f"  allegations: {'; '.join(case.allegations)[:220]}",
                    f"  clauses cited: {', '.join(adjudication.cited_clauses) or 'none'}"
                    f" | severity {adjudication.severity} | band {adjudication.penalty_band}",
                    f"  reasoning applied: {adjudication.outcome[:260]}",
                ]
            )
        )
    return "\n".join(blocks)
