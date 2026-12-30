"""Public workflow entry point.

The workflow is the *default* execution mode. Use an agent only when you cannot enumerate the
steps; here you can, so a pipeline gives you determinism, cheaper execution, and a trace a
regulator can follow. ``mode="agent"`` exists in this repo so you can measure the difference —
not because it is the right answer.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ..logging_setup import get_logger, kv
from ..models import Assessment, CaseRecord, FactSet, RetrievedContext
from .engine import StepRecord, Workflow, format_trace
from .report import write_artifacts
from .steps import AssessmentPipeline

log = get_logger("pca.workflow")

#: state keys whose consumers are typed, and the model each one must hold after a checkpoint load
_TYPED_KEYS: dict[str, Any] = {"assessment": Assessment, "context": RetrievedContext, "facts": FactSet}


def _typed(state: dict[str, Any]) -> dict[str, Any]:
    """Put the domain types back into a state that came from JSON.

    A checkpoint is JSON, so a resumed run's state holds dicts where the steps wrote pydantic models.
    Two ways to handle that: make every step defensive (`state["facts"].value(...) or state["facts"]["value"]`
    — ugly, and it hides the real invariant) or coerce once at the boundary, in the one place that knows
    which keys are typed. This is that place. The engine stays domain-agnostic on purpose: if it knew
    about `Assessment` you could not reuse it for anything else, which is the only reason to have
    written a workflow engine in the first place.
    """
    out = dict(state)
    for key, model in _TYPED_KEYS.items():
        value = out.get(key)
        if isinstance(value, dict):
            out[key] = model.model_validate(value)
    return out


def build_workflow(runtime: Any) -> Workflow:
    pipeline = AssessmentPipeline(runtime)
    return Workflow(
        "case-assessment",
        pipeline.build(),
        max_workers=2 if bool(runtime.config.get("workflow.parallel", True)) else 1,
        checkpoint_dir=runtime.config.checkpoint_dir,
        version=str(runtime.config.get("workflow.version", "0")),
        inputs=["case"],
    )


def run_assessment(
    runtime: Any,
    case: CaseRecord,
    *,
    show_trace: bool = False,
    resume: bool = False,
    run_id: str | None = None,
) -> Assessment:
    """Run the full pipeline for one case and return the assessment artefact."""
    workflow = build_workflow(runtime)
    run_id = run_id or (
        f"{case.case_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:6]}"
    )
    started = time.perf_counter()
    log.info("assessment start %s", kv(case_id=case.case_id, run_id=run_id,
                                       provider=runtime.llm.provider, mode="workflow"))
    state, records = workflow.run({"case": case}, run_id=run_id, resume=resume)
    state = _typed(state)
    assessment: Assessment = state["assessment"]
    assessment.latency_ms = (time.perf_counter() - started) * 1000
    assessment.steps = [record.as_dict() for record in records]
    assessment.usage.setdefault("retrieval_ms", state["context"].timings_ms)
    assessment.usage.setdefault("chunks_retrieved", len(state["context"].hits))
    assessment.usage.setdefault("domains", state.get("domains", []))
    assessment.usage.setdefault("classify_method", state.get("classify_method", "keyword"))

    # the report is rendered inside the pipeline; re-render once now that timing/steps exist
    from .report import render_markdown

    markdown = render_markdown(assessment, state["context"], state["facts"])
    state["report_markdown"] = markdown
    assessment.usage["artifacts"] = write_artifacts(runtime.config, assessment, markdown)
    runtime.store.save_assessment(assessment.to_payload())

    log.info(
        "assessment done %s",
        kv(case_id=case.case_id, run_id=run_id, verdict=assessment.overall_verdict,
           severity=assessment.overall_severity, band=assessment.penalty.band,
           usd=assessment.penalty.amount_usd, citations=assessment.citation_validity(),
           human_review=assessment.requires_human_review, duration_ms=assessment.latency_ms),
    )
    if show_trace:
        print(format_trace(records))
        print()
    return assessment


def assess_many(
    runtime: Any,
    cases: list[CaseRecord],
    *,
    show_trace: bool = False,
) -> list[Assessment]:
    """Sequential by design: shared SQLite handle + rate limits. Parallelise per-case, not per-step,
    and only with a store that can take it."""
    return [run_assessment(runtime, case, show_trace=show_trace) for case in cases]


def summarise(assessment: Assessment) -> str:
    lines = [
        f"case {assessment.case_id}: {assessment.overall_verdict.upper()} "
        f"({assessment.overall_severity}) band={assessment.penalty.band} "
        f"USD {assessment.penalty.amount_usd:,.0f} confidence={assessment.confidence:.2f}",
        f"  breached: {', '.join(assessment.violated_clauses) or 'none'}",
        f"  citation validity: {assessment.citation_validity():.0%} | "
        f"guardrail flags: {len(assessment.guardrail_flags)}",
        f"  human review: {'YES — ' + '; '.join(assessment.review_reasons) if assessment.requires_human_review else 'no'}",
    ]
    return "\n".join(lines)
