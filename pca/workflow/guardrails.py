"""Grounding guardrails: the step that makes the output trustworthy enough to act on.

Four independent checks, all deterministic, applied to model output:

1. **Citation exists** — every violation finding must name a clause id that retrieval actually
   returned or that the agent legitimately fetched. Otherwise it is a hallucinated citation.
2. **Citation is current and binding** — a finding cannot rest on a superseded version or on
   guidance. This is the single most likely real-world failure in a versioned policy corpus.
3. **The quote is real** — ``quoted_text`` must be a contiguous substring of the cited clause
   after whitespace folding. A paraphrased "quote" is an ungrounded claim wearing a costume.
4. **Deterministic checks were not contradicted** — if a control check fired for a clause and the
   draft says no violation (or omits the clause), that is a contradiction, and the rule wins.

On failure the guardrail *repairs* what is mechanically repairable (swap a fabricated quote for a
real excerpt, drop a finding that cites a clause nobody retrieved) and *escalates* what is not.
It never silently keeps a bad finding, and it never silently drops a real one.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..logging_setup import get_logger
from ..models import (
    Assessment,
    Finding,
    GuardrailFlag,
    PolicyChunk,
    RetrievedContext,
    RuleCheck,
    FactSet,
)
from ..scoring import align_severity
from ..text_utils import normalise_space, snippet

log = get_logger("pca.guardrails")

_WS = re.compile(r"\s+")


def _fold(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip().lower().strip('.…,;"')


def quote_is_grounded(quote: str, chunk: PolicyChunk, *, min_tokens: int = 6) -> bool:
    """Contiguous-substring test after whitespace/case folding.

    ``min_tokens`` stops a finding being "grounded" by quoting a 3-word fragment of boilerplate.
    """
    folded_quote = _fold(quote)
    if not folded_quote:
        return False
    if len(folded_quote.split()) < min_tokens:
        return False
    return folded_quote in _fold(chunk.plain_text())


def best_quote(chunk: PolicyChunk, needles: Sequence[str]) -> str:
    """Repair material: the most on-point verbatim excerpt of the clause."""
    text = chunk.plain_text()
    for needle in needles:
        if needle and needle.lower() in text.lower():
            return snippet(text, needle, window=340)
    for line in text.split("\n"):
        if len(line) > 80:
            return normalise_space(line)[:340]
    return snippet(text, chunk.clause_no, window=300)


def verify_findings(
    findings: Sequence[Finding],
    context: RetrievedContext,
    *,
    checks: Sequence[RuleCheck] | None = None,
    config: Any = None,
) -> tuple[list[Finding], list[GuardrailFlag]]:
    """Return (repaired findings, flags). Findings are mutated copies, never the originals."""
    require_quote = bool(config.get("guardrails.require_quote_in_clause", True) if config else True)
    action = str(config.get("guardrails.unsupported_clause_action", "repair") if config else "repair")
    max_conf_no_quote = float(
        config.get("guardrails.max_finding_confidence_when_no_quote", 0.3) if config else 0.3
    )

    by_clause: dict[str, PolicyChunk] = {}
    for hit in context.hits:
        by_clause.setdefault(hit.chunk.clause_no.upper(), hit.chunk)
    for chunk in context.chunks:
        by_clause.setdefault(chunk.clause_no.upper(), chunk)

    fired_by_clause = {c.clause.upper(): c for c in checks or [] if c.fired}
    flags: list[GuardrailFlag] = []
    repaired: list[Finding] = []

    for finding in findings:
        key = finding.clause_id.upper()
        chunk = by_clause.get(key)
        copy = finding.model_copy(deep=True)

        if copy.verdict != "violation":
            copy.citation_verified = chunk is not None
            copy.quote_verified = bool(copy.quoted_text) and chunk is not None and quote_is_grounded(
                copy.quoted_text, chunk
            )
            repaired.append(copy)
            continue

        if chunk is None:
            if action == "reject":
                copy.verdict = "indeterminate"
                copy.reasoning = (
                    f"[GUARDRAIL] Finding dropped: clause {copy.clause_id} was not in the retrieved bundle, "
                    f"so it cannot be verified. Original reasoning: {copy.reasoning[:200]}"
                )
                copy.confidence = min(copy.confidence, 0.2)
                flags.append(
                    GuardrailFlag(
                        code="hallucinated_citation",
                        severity="blocking",
                        message=(
                            f"Model cited {copy.clause_id} as a violation but that clause was not retrieved. "
                            "Either retrieval missed it (fix retrieval) or the model invented it (fix prompt). "
                            "Both are actionable; silently keeping it is not."
                        ),
                        refs=[copy.clause_id],
                    )
                )
            else:
                flags.append(
                    GuardrailFlag(
                        code="hallucinated_citation",
                        severity="warning",
                        message=f"Clause {copy.clause_id} not in retrieved bundle; confidence capped.",
                        refs=[copy.clause_id],
                    )
                )
                copy.confidence = min(copy.confidence, max_conf_no_quote)
            copy.citation_verified = False
            repaired.append(copy)
            continue

        copy.citation_verified = True
        copy.policy_id = copy.policy_id or chunk.policy_id
        copy.policy_version = chunk.version
        copy.was_retrieved = True
        copy.is_guidance = chunk.is_guidance
        copy.superseded = not chunk.is_active

        if chunk.is_guidance:
            copy.verdict = "no_violation"
            copy.severity = "advisory"
            copy.confidence = min(copy.confidence, 0.3)
            flags.append(
                GuardrailFlag(
                    code="guidance_as_finding",
                    severity="blocking",
                    message=(
                        f"Finding on {copy.clause_id} rejected: {chunk.citation} is guidance, not a binding "
                        "policy standard. A service-level target that is tighter than policy cannot be the "
                        "basis of a conduct breach."
                    ),
                    refs=[copy.clause_id],
                )
            )
            repaired.append(copy)
            continue

        if not chunk.is_active:
            copy.verdict = "indeterminate"
            copy.confidence = min(copy.confidence, 0.25)
            flags.append(
                GuardrailFlag(
                    code="superseded_version_cited",
                    severity="blocking",
                    message=(
                        f"Finding relies on {chunk.citation}, which is not the version in force. Re-assess "
                        "against the active version and state which version applied to the conduct date."
                    ),
                    refs=[copy.clause_id, chunk.version],
                )
            )
            repaired.append(copy)
            continue

        if require_quote:
            if quote_is_grounded(copy.quoted_text, chunk):
                copy.quote_verified = True
            else:
                replacement = best_quote(chunk, [copy.clause_id, copy.reasoning.split(".")[0]])
                if quote_is_grounded(replacement, chunk):
                    copy.quoted_text = replacement
                    copy.quote_verified = True
                    flags.append(
                        GuardrailFlag(
                            code="quote_repaired",
                            severity="info",
                            message=(
                                f"Quote for {copy.clause_id} was not verbatim; replaced with an actual excerpt "
                                "of the cited clause. Reasoning was preserved."
                            ),
                            refs=[copy.clause_id],
                        )
                    )
                else:
                    copy.quote_verified = False
                    copy.confidence = min(copy.confidence, max_conf_no_quote)
                    flags.append(
                        GuardrailFlag(
                            code="ungrounded_quote",
                            severity="warning",
                            message=(
                                f"Quote for {copy.clause_id} could not be grounded in the clause text; "
                                f"confidence capped at {max_conf_no_quote:.2f}."
                            ),
                            refs=[copy.clause_id],
                        )
                    )
        else:
            copy.quote_verified = bool(copy.quoted_text)

        rule = fired_by_clause.get(key)
        if rule is not None:
            copy.rule_refs = sorted(set(copy.rule_refs) | {rule.rule_id})
        repaired.append(copy)

    # determinstic checks the draft contradicted or ignored
    for clause, check in fired_by_clause.items():
        existing = next((f for f in repaired if f.clause_id.upper() == clause), None)
        chunk = by_clause.get(clause)
        if existing is None:
            if chunk is None:
                flags.append(
                    GuardrailFlag(
                        code="unassessed_clause_with_fired_rule",
                        severity="warning",
                        message=(
                            f"Rule {check.rule_id} fired for {check.clause} but that clause was not in the "
                            "retrieved bundle, so no finding could be attached to it."
                        ),
                        refs=[check.clause],
                    )
                )
                continue
            repaired.append(
                Finding(
                    clause_id=chunk.clause_no,
                    policy_id=chunk.policy_id,
                    policy_version=chunk.version,
                    clause_title=chunk.clause_title,
                    verdict="violation",
                    severity=check.severity,
                    confidence=0.85,
                    quoted_text=best_quote(chunk, [check.fact.replace("_", " "), check.clause]),
                    reasoning=(
                        f"[GUARDRAIL-ADDED] Deterministic control check {check.rule_id} fired "
                        f"({check.detail}) and the draft did not address this clause. The check is objective, "
                        "so the breach stands whether or not the drafter noticed it."
                    ),
                    rule_refs=[check.rule_id],
                    citation_verified=True,
                    quote_verified=True,
                    was_retrieved=True,
                    is_guidance=chunk.is_guidance,
                    superseded=not chunk.is_active,
                )
            )
            flags.append(
                GuardrailFlag(
                    code="contradicted_rule_check",
                    severity="blocking",
                    message=(
                        f"Draft omitted a finding for {check.clause} although rule {check.rule_id} fired. "
                        "A finding was added; investigate why the model skipped an objective breach."
                    ),
                    refs=[check.clause, check.rule_id],
                )
            )
        elif existing.verdict == "no_violation" and chunk is not None:
            existing.verdict = "violation"
            existing.severity = check.severity
            existing.rule_refs = sorted(set(existing.rule_refs) | {check.rule_id})
            existing.reasoning = (
                f"[GUARDRAIL-OVERRIDDEN] Draft concluded no violation, but rule {check.rule_id} fired "
                f"({check.detail}). Objective thresholds do not have penumbra. Original reasoning retained: "
                f"{existing.reasoning[:180]}"
            )
            existing.confidence = max(existing.confidence, 0.8)
            if not quote_is_grounded(existing.quoted_text, chunk):
                existing.quoted_text = best_quote(chunk, [check.clause])
                existing.quote_verified = True
            flags.append(
                GuardrailFlag(
                    code="contradicted_rule_check",
                    severity="blocking",
                    message=f"Draft contradicted rule {check.rule_id} on {check.clause}; finding reinstated.",
                    refs=[check.clause, check.rule_id],
                )
            )

    # --- deterministic veto -------------------------------------------------
    # The mirror image of the floor below. A check that HAD its facts and did not fire is objective
    # evidence that the threshold was not crossed, and a finding that cites a rule which never fired
    # is not "a different reading of the same facts" — it is invented authority. This is the single
    # most convincing failure a grounded pipeline produces: the wording sounds authoritative, the
    # clause id is real, and the rule id it quotes is one the engine tested and rejected.
    # Downgrade to indeterminate rather than delete: the reviewer still sees the claim, now labelled.
    by_rule = {check.rule_id: check for check in (checks or [])}
    tested_and_cleared = {
        check.clause.upper()
        for check in (checks or [])
        if not check.fired and check.fact and "fact_unavailable" not in check.detail
    }
    for finding in repaired:
        if finding.verdict != "violation":
            continue
        invented = [ref for ref in finding.rule_refs if ref in by_rule and not by_rule[ref].fired]
        supported = any(by_rule[ref].fired for ref in finding.rule_refs if ref in by_rule)
        contradicted = finding.clause_id.upper() in tested_and_cleared and not supported
        if not invented and not contradicted:
            continue
        reasons = []
        if invented:
            reasons.append(
                "cites " + ", ".join(invented) + ", which the rule engine evaluated and did NOT fire"
            )
        if contradicted:
            reasons.append(
                f"{finding.clause_id} has a control check that was testable on the verified facts "
                "and passed"
            )
            finding.rule_refs = [ref for ref in finding.rule_refs if ref not in invented]
        original = finding.reasoning[:200]
        finding.verdict = "indeterminate"
        finding.severity = "advisory"
        finding.confidence = min(finding.confidence, 0.3)
        finding.reasoning = (
            "[GUARDRAIL-DOWNGRADED] " + "; ".join(reasons) + ". Downgraded to indeterminate. "
            f"Original claim: {original}"
        )
        flags.append(
            GuardrailFlag(
                code="invented_authority" if invented else "contradicted_threshold",
                severity="blocking" if invented else "warning",
                message=(
                    f"Draft asserted a violation of {finding.clause_id} but {';'.join(reasons)}. "
                    "Downgraded; a human decides whether the model saw something the rules do not encode."
                ),
                refs=[finding.clause_id, *invented],
            )
        )

    violations = [f for f in repaired if f.verdict == "violation"]
    if not violations and any(f.verdict == "indeterminate" for f in repaired):
        flags.append(
            GuardrailFlag(
                code="all_indeterminate",
                severity="warning",
                message="No violation could be established from the available facts; human review required.",
            )
        )
    return repaired, flags


def apply_deterministic_floor(
    assessment: Assessment, checks: Sequence[RuleCheck], facts: FactSet
) -> list[GuardrailFlag]:
    """Second-pass floor: no objective breach may vanish from the final artefact."""
    flags: list[GuardrailFlag] = []
    fired = {c.clause.upper() for c in checks if c.fired}
    cited = {f.clause_id.upper() for f in assessment.findings if f.verdict == "violation"}
    missing = sorted(fired - cited)
    if missing:
        assessment.requires_human_review = True
        assessment.review_reasons.append(
            "deterministic breaches not reflected in findings: " + ", ".join(missing)
        )
        flags.append(
            GuardrailFlag(
                code="dropped_objective_breach",
                severity="blocking",
                message=f"Clauses with fired rules missing from findings: {missing}",
                refs=missing,
            )
        )
    verdict = assessment.overall_verdict
    if fired and verdict == "no_violation":
        assessment.overall_verdict = "violation"
        assessment.summary = (
            "[GUARDRAIL-CORRECTED] Overall verdict forced to violation by deterministic control checks. "
            + assessment.summary
        )
        flags.append(
            GuardrailFlag(
                code="verdict_corrected",
                severity="blocking",
                message="Overall verdict was 'no_violation' despite fired control checks; corrected.",
            )
        )
    aligned = align_severity(assessment.overall_verdict, assessment.findings, assessment.overall_severity)
    if aligned != assessment.overall_severity:
        flags.append(
            GuardrailFlag(
                code="severity_aligned",
                severity="info",
                message=f"Overall severity aligned to findings: {assessment.overall_severity} -> {aligned}",
            )
        )
        assessment.overall_severity = aligned
    return flags
