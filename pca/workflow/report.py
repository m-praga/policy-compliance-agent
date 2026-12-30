"""Report rendering and artefact writing.

The report is the product. Everything else is plumbing. It is written so that a claims manager
can act on it and an auditor can re-derive it: verdict first, then the breached clauses with
verbatim quotes, then the arithmetic behind the penalty, then exactly what the machine is unsure
about and why it escalated.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from ..models import Assessment, FactSet, RetrievedContext

log = get_logger("pca.workflow.report")

SEVERITY_ICON = {"critical": "[CRITICAL]", "major": "[MAJOR]", "minor": "[minor]", "advisory": "[advisory]"}


def render_markdown(assessment: Assessment, context: RetrievedContext | None = None,
                    facts: FactSet | None = None) -> str:
    lines: list[str] = []
    lines.append(f"# Compliance assessment — {assessment.case_id}")
    lines.append("")
    lines.append(
        f"**Verdict:** {assessment.overall_verdict.upper()} | "
        f"**Severity:** {assessment.overall_severity} | "
        f"**Penalty band:** {assessment.penalty.band} "
        f"(USD {assessment.penalty.amount_usd:,.0f}) | "
        f"**Confidence:** {assessment.confidence:.2f}"
    )
    lines.append(
        f"**Run:** `{assessment.run_id}` | **Mode:** {assessment.mode} | "
        f"**Model:** {assessment.provider}/{assessment.model} | "
        f"**Prompt:** {assessment.prompt_version} | **Pipeline:** {assessment.pipeline_version} | "
        f"**Generated:** {assessment.generated_at}"
    )
    lines.append("")
    if assessment.summary:
        lines.append("## Summary")
        lines.append("")
        lines.append(assessment.summary)
        lines.append("")

    lines.append("## Findings")
    lines.append("")
    violations = [f for f in assessment.findings if f.verdict == "violation"]
    others = [f for f in assessment.findings if f.verdict != "violation"]
    if not violations:
        lines.append("No policy breach established on the evidence assessed.")
        lines.append("")
    for finding in violations:
        verified = "verified quote" if finding.quote_verified else "QUOTE NOT VERIFIED"
        lines.append(
            f"### {SEVERITY_ICON.get(finding.severity, '')} {finding.clause_id} — "
            f"{finding.clause_title or '(untitled)'}"
        )
        lines.append("")
        lines.append(
            f"*{finding.policy_id} v{finding.policy_version} | confidence {finding.confidence:.2f} | {verified}*"
        )
        if finding.quoted_text:
            lines.append("")
            lines.append(f"> {finding.quoted_text}")
        if finding.reasoning:
            lines.append("")
            lines.append(finding.reasoning)
        if finding.customer_impact:
            lines.append("")
            lines.append(f"**Customer impact:** {finding.customer_impact}")
        if finding.remediation:
            lines.append("")
            lines.append(f"**Remediation:** {finding.remediation}")
        if finding.rule_refs:
            lines.append("")
            lines.append(f"**Deterministic checks:** {', '.join(finding.rule_refs)}")
        lines.append("")

    if others:
        lines.append("### Considered and not carried")
        lines.append("")
        lines.append("| clause | verdict | why |")
        lines.append("|---|---|---|")
        for finding in others:
            reason = re.sub(r"\s+", " ", finding.reasoning)[:150].replace("|", "/")
            lines.append(f"| {finding.clause_id} | {finding.verdict} | {reason} |")
        lines.append("")

    lines.append("## Penalty reasoning")
    lines.append("")
    lines.append(f"- band: **{assessment.penalty.band}**, amount **USD {assessment.penalty.amount_usd:,.0f}**")
    lines.append(f"- base from penalty model: USD {assessment.penalty.base_usd:,.0f}")
    if assessment.penalty.findings_by_severity:
        lines.append(f"- findings by severity: {assessment.penalty.findings_by_severity}")
    if assessment.penalty.multipliers:
        factors = ", ".join(f"{k} ({v:+.0%})" for k, v in assessment.penalty.multipliers.items())
        lines.append(f"- factors: {factors}")
    if assessment.penalty.precedent_bands:
        lines.append(f"- precedent bands seen in comparable cases: {assessment.penalty.precedent_bands}")
    if assessment.penalty.rationale:
        lines.append(f"- rationale: {assessment.penalty.rationale}")
    lines.append("")

    if facts is not None and facts.observations:
        lines.append("## Facts used (with provenance)")
        lines.append("")
        lines.append(facts.markdown_table())
        lines.append("")
        if facts.warnings:
            lines.append("**Data-quality warnings:** " + "; ".join(facts.warnings))
            lines.append("")

    fired = [c for c in assessment.rule_checks if c.fired]
    if fired:
        lines.append("## Deterministic control checks that fired")
        lines.append("")
        lines.append("| rule | clause | observed | threshold | severity |")
        lines.append("|---|---|---|---|---|")
        for check in fired:
            lines.append(
                f"| {check.rule_id} | {check.clause} | {check.observed} | {check.threshold} | {check.severity} |"
            )
        lines.append("")

    unavailable = sorted({
        check.fact for check in assessment.rule_checks if "fact_unavailable" in check.detail and check.fact
    })
    if unavailable:
        lines.append("## Facts we could not establish")
        lines.append("")
        lines.append(
            "These thresholds could not be tested from the case record. They are recorded rather than "
            "assumed: " + ", ".join(unavailable)
        )
        lines.append("")

    if context is not None:
        lines.append("## Policy basis retrieved")
        lines.append("")
        lines.append(
            "| # | clause | score | dense | sparse | binding | status |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for index, hit in enumerate(context.hits, start=1):
            lines.append(
                f"| {index} | {hit.chunk.clause_no} {hit.chunk.clause_title} | {hit.score:.3f} "
                f"| {hit.dense_rank or '-'} | {hit.sparse_rank or '-'} | {hit.chunk.binding} "
                f"| {hit.chunk.status} |"
            )
        lines.append("")

    if assessment.similar_cases:
        lines.append("## Precedent consulted")
        lines.append("")
        for case in assessment.similar_cases:
            lines.append(
                f"- **{case.case_id}** (similarity {case.score:.2f}, {case.severity}/{case.penalty_band}, "
                f"USD {case.penalty_usd:,.0f}): {case.outcome[:220]}"
            )
        lines.append("")

    if assessment.guardrail_flags:
        lines.append("## Guardrails and reviewer notes")
        lines.append("")
        for flag in assessment.guardrail_flags:
            lines.append(f"- **{flag.severity} `{flag.code}`** — {flag.message}")
        lines.append("")

    lines.append("## Human review")
    lines.append("")
    if assessment.requires_human_review:
        lines.append(f"**Routed to human review** (policy: {assessment.mode} v{assessment.pipeline_version}):")
        for reason in assessment.review_reasons:
            lines.append(f"- {reason}")
    else:
        lines.append("Not routed to review: no escalation trigger met. Review reasons are logged when met.")
    lines.append("")

    lines.append("## Execution")
    lines.append("")
    for step in assessment.steps:
        lines.append(
            f"- `{step.get('name')}` {step.get('status')} ({step.get('duration_ms', 0):.0f} ms, "
            f"{step.get('attempts', 1)} attempt(s))"
        )
    lines.append(f"- latency {assessment.latency_ms:.0f} ms; usage {assessment.usage}")
    lines.append("")
    lines.append(
        "<!-- generated by policy-compliance-agent; every number above is reproducible from "
        "the stored artefacts -->"
    )
    return "\n".join(lines)


def write_artifacts(config: Any, assessment: Assessment, markdown: str) -> dict[str, str]:
    """JSON (machine/audit) + markdown (human). Both, always — one is not enough."""
    out_dir: Path = config.assessment_dir / assessment.case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"assessment_{stamp}.json"
    md_path = out_dir / f"assessment_{stamp}.md"
    json_path.write_text(
        json.dumps(assessment.to_payload(), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    md_path.write_text(markdown, encoding="utf-8")
    latest = out_dir / "latest.json"
    latest.write_text(
        json.dumps(assessment.to_payload(), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return {"json": str(json_path), "markdown": str(md_path), "latest": str(latest)}
