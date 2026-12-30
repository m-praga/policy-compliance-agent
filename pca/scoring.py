"""Penalty scoring and penalty-band recommendation.

Split deliberately in two:
* ``derive_flags`` — deterministic extraction of aggravating/mitigating factors from the case
  record and the rule checks. Nothing here needs a model.
* ``compute_penalty`` — arithmetic on a published model (config/rules.yaml ``penalty_model``).

A model must not pick a number. It may *argue* for a factor; the factor list and the arithmetic
are code, and the rationale string records every input so the number is reproducible. That is
the difference between an auditable penalty and a vibes-based penalty.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Iterable, Sequence

from .models import BAND_ORDER, CaseRecord, FactSet, Finding, Penalty, RuleCheck, SimilarCase
from .models import Severity

SEVERITY_RANK = {"advisory": 0, "minor": 1, "major": 2, "critical": 3}

AGGRAVATING_KEYS = (
    "customer_financial_harm", "regulatory_reportable", "repeat_pattern",
    "vulnerable_customer", "concealment", "systemic_control_failure",
)
MITIGATING_KEYS = ("self_reported", "prompt_remediation", "no_customer_loss", "already_compensated", "cooperation")

_NARRATIVE_CUES: dict[str, tuple[str, ...]] = {
    "self_reported": ("self-report", "self report", "self-reported", "internal qa sample",
                      "whistleblowing", "internal referral", "identified by qa"),
    "prompt_remediation": ("remediat", "re-issued", "reissued", "control added", "template amended",
                           "gate tightened", "retraining", "rota created"),
    "no_customer_loss": ("no customer harm", "no customer loss", "without loss", "no financial loss",
                         "no quantified loss", "trip proceeded without incident"),
    "already_compensated": ("goodwill", "already paid", "compensat", "make-whole", "refund of premium"),
    "cooperation": ("cooperated", "cooperation", "provided documents promptly", "engaged with"),
}


def _field(finding: Any, key: str, default: Any = None) -> Any:
    """Findings arrive as drafted dicts (from the model, from the agent's tool) or as Finding models."""
    value = finding.get(key, default) if isinstance(finding, dict) else getattr(finding, key, default)
    return default if value is None else value


def aggregate_verdict(findings: Sequence[Any]) -> dict[str, Any]:
    """Case-level verdict, severity and confidence, derived from per-clause findings.

    One implementation on purpose. The workflow's generator and the agent's working memory both have
    to answer "so what does the case say?", and two copies drift — the agent's copy called a bundle of
    reviewed-and-cleared clauses "indeterminate" and routed every clean file to a human. The rules, in
    the order they should worry you:

    * any violation: the case is a violation, and its confidence is the **weakest** breach it rests
      on. Averaging lets five solidly-cleared clauses dilute one shaky breach into 0.55;
    * nothing violated but something indeterminate: the case is indeterminate. "We could not test it"
      is real doubt and must reach the routing step instead of being smoothed away;
    * nothing violated, everything cleared: ``no_violation`` at the confidence of the evidence that
      cleared it. A negative claim is still a claim — if the checks that cleared the alleged clauses
      were themselves well-evidenced, the clean verdict is well-evidenced. Pinning clean verdicts to
      0.4 would route every ordinary file to review as "uncertain", which is how a review queue dies;
    * no findings at all: indeterminate, confidence 0. An empty bundle is not a clean case. This is
      the one place where "we found nothing" and "nothing is wrong" are told apart.
    """
    verdicts = [str(_field(finding, "verdict", "indeterminate")) for finding in findings]
    violations = [f for f, v in zip(findings, verdicts) if v == "violation"]
    cleared = [f for f, v in zip(findings, verdicts) if v == "no_violation"]
    undetermined = [f for f, v in zip(findings, verdicts) if v == "indeterminate"]

    def conf(finding: Any) -> float:
        return float(_field(finding, "confidence", 0.0) or 0.0)

    def mean(rows: Sequence[Any]) -> float:
        return round(sum(conf(f) for f in rows) / len(rows), 3)

    if violations:
        overall, confidence = "violation", round(min(conf(f) for f in violations), 3)
    elif undetermined:
        overall = "indeterminate"
        confidence = min(0.5, mean(cleared)) if cleared else 0.0
    elif cleared:
        overall = "no_violation"
        # Only rows that a control check actually tested carry evidence that the file is clean. A
        # clause that was merely retrieved and had no threshold to test is bookkeeping, and letting it
        # vote dilutes a well-tested clearance into "uncertain" — the same dilution the averaging rule
        # above exists to prevent, coming at the clean verdict from the other side.
        voters = [f for f in cleared if _field(f, "rule_refs") or _field(f, "rule_id")] or cleared
        confidence = mean(voters)
        if any(conf(f) >= 0.8 for f in voters) and confidence < 0.6:
            confidence = 0.6
    else:
        overall, confidence = "indeterminate", 0.0

    severity = (
        max((str(_field(f, "severity", "advisory")) for f in violations),
            key=lambda s: SEVERITY_RANK.get(s, 0), default="advisory")
        if violations
        else "advisory"
    )
    return {"overall_verdict": overall, "overall_severity": severity, "confidence": confidence}


def derive_flags(
    case: CaseRecord,
    findings: Sequence[Finding],
    checks: Sequence[RuleCheck],
    facts: FactSet | None = None,
) -> tuple[list[str], list[str]]:
    """Deterministic aggravating/mitigating factor extraction."""
    narrative = (case.narrative or "").lower()
    fired_tags = {tag for check in checks if check.fired for tag in check.tags}
    fired_severities = {check.severity for check in checks if check.fired}
    violations = [f for f in findings if f.verdict == "violation"]

    aggravating: list[str] = []
    claimed = facts.value("claimed_amount_usd") if facts else None
    paid = facts.value("paid_amount_usd") if facts else None
    if violations and ((claimed or 0) > 0 or (paid or 0) > 0) and any(
        SEVERITY_RANK.get(f.severity, 0) >= SEVERITY_RANK["minor"] for f in violations
    ):
        aggravating.append("customer_financial_harm")
    # Reportability comes from what the conduct *is*, not from how severe the label happens to be.
    # This used to include `"critical" in fired_severities`, which quietly made every critical finding
    # regulator-reportable: +30% on the penalty, an automatic human-review route, and four of eight
    # golden cases escalated that the review board does not review. A late acknowledgement is critical
    # in some rulebooks and is still not an incident you notify.
    if {"regulatory", "financial_crime", "data_breach"} & fired_tags:
        aggravating.append("regulatory_reportable")
    if "repeat_pattern" in fired_tags or int((case.customer_context or {}).get("prior_complaints") or 0) >= 2:
        aggravating.append("repeat_pattern")
    if case.has_vulnerability_indicators or "vulnerable_customer" in fired_tags:
        aggravating.append("vulnerable_customer")
    if "concealment" in fired_tags:
        aggravating.append("concealment")
    if "systemic_control_failure" in fired_tags or len({c.clause for c in checks if c.fired}) >= 4:
        aggravating.append("systemic_control_failure")

    mitigating: list[str] = []
    for key, cues in _NARRATIVE_CUES.items():
        if any(cue in narrative for cue in cues):
            mitigating.append(key)
    referral = (getattr(case, "referral_source", "") or "").lower()
    if "internal" in referral or "qa" in referral or "whistle" in referral:
        if "self_reported" not in mitigating:
            mitigating.append("self_reported")
    if violations and "no_customer_loss" in mitigating and (claimed or 0) > 25_000:
        mitigating.remove("no_customer_loss")  # cannot claim no-loss on a large claim

    return sorted(set(aggravating)), sorted(set(mitigating))


def band_for(amount_usd: float, bands: Sequence[dict[str, Any]]) -> str:
    for band in bands:
        if amount_usd <= float(band.get("max_usd", 0)):
            return str(band.get("name", "none"))
    return "referral"


def compute_penalty(
    findings: Sequence[Finding],
    *,
    penalty_model: dict[str, Any],
    facts: FactSet | None = None,
    precedents: Sequence[SimilarCase] = (),
    aggravating: Iterable[str] = (),
    mitigating: Iterable[str] = (),
    case: CaseRecord | None = None,
) -> Penalty:
    """Deterministic penalty model. Same inputs -> same number, forever."""
    base_table = penalty_model.get("base_usd") or {}
    extra_table = penalty_model.get("per_extra_finding") or {}
    aggravating_table = penalty_model.get("aggravating") or {}
    mitigating_table = penalty_model.get("mitigating") or {}
    bands = penalty_model.get("bands") or []

    violations = [f for f in findings if f.verdict == "violation"]
    if not violations:
        return Penalty(
            band="none",
            amount_usd=0.0,
            base_usd=0.0,
            rationale=(
                "No violation findings, so no penalty. If the case was referred by a regulator, "
                "close it with the reasoning recorded — a nil outcome is an outcome."
            ),
        )

    ordered = sorted(violations, key=lambda f: SEVERITY_RANK.get(f.severity, 0), reverse=True)
    base = 0.0
    for index, finding in enumerate(ordered):
        base += float(extra_table.get(finding.severity, 0)) if index else float(base_table.get(finding.severity, 0))

    by_severity: dict[str, int] = {}
    for finding in violations:
        by_severity[finding.severity] = by_severity.get(finding.severity, 0) + 1

    aggravating = sorted({a for a in aggravating if a in aggravating_table})
    mitigating = sorted({m for m in mitigating if m in mitigating_table})
    multipliers: dict[str, float] = {}
    factor = 1.0
    for key in aggravating:
        bump = float(aggravating_table[key])
        multipliers[key] = bump
        factor += bump
    for key in mitigating:
        bump = float(mitigating_table[key])
        multipliers[key] = bump
        factor += bump
    factor = max(0.2, factor)

    amount = round(max(0.0, base * factor), 2)
    band = band_for(amount, bands)  # type: ignore[assignment]

    precedent_bands = [p.penalty_band for p in precedents]
    precedent_amounts = [float(p.penalty_usd) for p in precedents if getattr(p, "penalty_usd", 0)]
    notes = []
    if precedent_amounts:
        mid = median(precedent_amounts)
        notes.append(
            f"precedent penalty median USD {mid:,.0f} from {len(precedent_amounts)} comparable "
            f"case(s) ({', '.join(p.case_id for p in precedents[:3])})"
        )
        if band_rank(band) - max((band_rank(b) for b in precedent_bands), default=0) >= 2:
            notes.append("computed band is materially below precedent — verify no distinguishing factor was missed")
        if band_rank(band) - min((band_rank(b) for b in precedent_bands), default=0) <= -2:
            notes.append("computed band is materially above precedent — verify aggravating factors are evidenced")

    rationale = (
        f"{len(violations)} violation finding(s) by severity {by_severity}. "
        f"Base USD {base:,.0f} from the published penalty model, "
        f"multiplier {factor:.2f} from factors {multipliers or 'none'}. "
        + " ".join(notes)
    ).strip()

    return Penalty(
        band=band,  # type: ignore[arg-type]
        amount_usd=amount,
        base_usd=round(base, 2),
        multipliers=multipliers,
        findings_by_severity=by_severity,
        rationale=rationale,
        precedent_bands=precedent_bands,
    )


def band_rank(band: str) -> int:
    return BAND_ORDER.get(band, 0)


def worst_severity(severities: Iterable[Severity | str]) -> Severity:
    ranked = sorted(severities, key=lambda s: SEVERITY_RANK.get(str(s), 0), reverse=True)
    return str(ranked[0]) if ranked else "advisory"  # type: ignore[return-value]


def align_severity(verdict: str, findings: Sequence[Finding], claimed: Severity) -> Severity:
    """Overall severity must be consistent with the findings; models drift, code does not."""
    violations = [f for f in findings if f.verdict == "violation"]
    if verdict == "no_violation" or not violations:
        return "advisory"  # type: ignore[return-value]
    actual = worst_severity([f.severity for f in violations])
    if SEVERITY_RANK.get(str(claimed), 0) != SEVERITY_RANK[str(actual)]:
        return actual  # type: ignore[return-value]
    return actual  # type: ignore[return-value]
