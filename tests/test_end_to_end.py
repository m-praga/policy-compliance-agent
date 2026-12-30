"""Whole-pipeline behaviour: the two execution modes, the artefacts, and the corpus hygiene rules.

These are the slow tests. They are also the only ones that would notice if a refactor left every
unit correct and the assembled system wrong — which is most refactors.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pca.eval.runner import check_no_leakage
from pca.models import Assessment
from pca.workflow.assessment import build_workflow, run_assessment


def test_the_pipeline_is_a_dag_with_the_documented_shape(runtime):
    """The README describes the pipeline's shape. Steps get added and removed; the description should
    not drift into folklore."""
    workflow = build_workflow(runtime)
    names = {step.name for step in workflow.steps}
    assert {"classify", "extract_facts", "retrieve_policy", "retrieve_precedents", "assess",
            "verify", "critique", "penalty", "assemble", "report"} <= names

    waves = [set(wave) for wave in workflow.order()]
    where = {name: index for index, wave in enumerate(waves) for name in wave}
    # Precedent retrieval needs nothing but the case, so it must not queue behind policy retrieval.
    # A pipeline that serialises independent work is 2x slow for no reason, and nothing reports it.
    assert where["retrieve_precedents"] <= where["retrieve_policy"]
    # ...and nothing may be assessed before both bundles exist.
    assert where["assess"] > where["retrieve_policy"]
    assert where["assess"] > where["retrieve_precedents"]
    # Verification sits between the draft and the report — it is not a decoration at the end.
    assert where["retrieve_policy"] < where["verify"] < where["report"]
    # penalty and critique are independent, so they may share a wave
    assert where["penalty"] >= where["verify"]


def test_a_hard_case_produces_a_citable_referral(config, runtime, intake_case):
    assessment = run_assessment(runtime, intake_case, run_id="pytest-0142")
    assert isinstance(assessment, Assessment)
    assert assessment.overall_verdict == "violation"
    assert assessment.violated_clauses, "a known-bad file must produce findings"
    assert assessment.citation_validity() == 1.0
    assert assessment.penalty.amount_usd > 0
    assert assessment.requires_human_review, "a referral-band case may not auto-close"
    assert [f for f in assessment.findings if f.verdict == "violation" and not f.rule_refs] == [] , \
        "every violation must name the control check it rests on"


def test_every_violation_quotes_text_that_is_actually_in_the_clause(runtime, intake_case, golden):
    from pca.workflow.guardrails import quote_is_grounded

    assessment = run_assessment(runtime, intake_case)
    by_clause = {chunk.clause_no.upper(): chunk for chunk in runtime.retriever.chunks}
    for finding in assessment.findings:
        if finding.verdict == "violation" and finding.quoted_text:
            chunk = by_clause[finding.clause_id.upper()]
            assert quote_is_grounded(finding.quoted_text, chunk), finding.clause_id


def test_the_near_miss_file_stays_clean(runtime, clean_intake_case):
    """The negative control. A pipeline tuned only on bad files flags everything, and a system that
    flags everything is reviewed as noise within a month."""
    assessment = run_assessment(runtime, clean_intake_case)
    assert assessment.overall_verdict == "no_violation"
    assert assessment.violated_clauses == []
    assert assessment.penalty.amount_usd == 0
    assert not [f for f in assessment.guardrail_flags if f.severity == "blocking"]


def test_the_two_execution_modes_agree_on_the_verdict(runtime, intake_case):
    """Workflow and agent are different ways of spending compute on the same question. If they
    disagree on the answer, one of them is not doing what it claims."""
    from pca.agents.agent import ComplianceAgent

    workflow_answer = run_assessment(runtime, intake_case)
    agent_answer = ComplianceAgent(runtime).run(intake_case)
    assert workflow_answer.overall_verdict == agent_answer.overall_verdict
    assert set(workflow_answer.violated_clauses) == set(agent_answer.violated_clauses)
    assert agent_answer.citation_validity() == 1.0


def test_artefacts_are_written_and_self_containing(config, runtime, intake_case):
    """A finding nobody can read is a finding nobody can defend. The markdown is the deliverable."""
    assessment = run_assessment(runtime, intake_case, run_id="pytest-artefacts")
    paths = assessment.usage.get("artifacts") or {}
    assert Path(paths["json"]).exists()
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "## Findings" in markdown or "Findings" in markdown
    for clause in assessment.violated_clauses:
        assert clause in markdown, f"{clause} missing from the report a human would read"


def test_a_resumed_run_rebuilds_the_typed_artefact_and_agrees(config, runtime, intake_case):
    """Checkpoints are JSON. A resumed run therefore starts with *dicts* where the steps had written
    pydantic models, and the first consumer to say `state["assessment"].latency_ms = ...` dies.

    The engine stays domain-agnostic (that is the point of it), so the fix lives at the boundary — see
    `pca.workflow.assessment._typed`. This test is the regression: it failed with AttributeError before
    that coercion existed, and it is the only way to catch it, because a unit test of the engine with
    plain dicts cannot see a typing problem that only appears with real models.
    """
    from pca.workflow.assessment import run_assessment

    run_id = "pytest-resume-0142"
    first = run_assessment(runtime, intake_case, run_id=run_id)
    second = run_assessment(runtime, intake_case, run_id=run_id, resume=True)
    assert second.overall_verdict == first.overall_verdict
    assert second.violated_clauses == first.violated_clauses
    assert second.penalty.amount_usd == first.penalty.amount_usd
    assert second.citation_validity() == 1.0
    # resumed = the checkpoint's 10 records, not 10 new ones: a resume that re-ran the pipeline would
    # show up here as 20 steps, and would double the cost of every paid step
    assert [s["name"] for s in second.steps] == [s["name"] for s in first.steps]


def test_config_overrides_accept_dotted_keys(config):
    """`--set` and PCA_SET use dotted keys; `load_config(overrides=...)` must mean the same thing.

    It used to deep-merge a dotted key as a *literal* top-level key, so the experiment ran with the
    file's values while the caller believed otherwise. Every override path in this project has to
    behave identically or measured comparisons stop meaning what their command line says.
    """
    from pca.config import load_config

    probe = load_config(overrides={"retrieval.k_final": 3, "workflow.step_timeout_seconds": 0.5})
    assert probe.get("retrieval.k_final") == 3
    assert probe.get("workflow.step_timeout_seconds") == 0.5
    assert config.get("retrieval.k_final") != 3, "the override must not leak into another Config"


def test_every_step_honours_the_configured_step_budget():
    """`workflow.step_timeout_seconds` is documented as *the* per-step budget, with the model step at 2x.

    Only two of ten steps used to receive it; the rest silently inherited the Step default of 120s, so
    tightening the budget to stop a hung retrieval thread did nothing to retrieval.
    """
    from pca.config import load_config
    from pca.rag.pipeline import build_runtime
    from pca.workflow.assessment import build_workflow

    probe_config = load_config(overrides={"workflow.step_timeout_seconds": 0.25})
    with build_runtime(probe_config) as probe_runtime:
        budgets = {step.name: step.timeout_seconds for step in build_workflow(probe_runtime).steps}

    assert set(budgets) == {"classify", "extract_facts", "retrieve_policy", "retrieve_precedents",
                            "assess", "verify", "critique", "penalty", "assemble", "report"}
    for name, budget in budgets.items():
        expected = 0.5 if name in {"assess", "critique"} else 0.25
        assert budget == pytest.approx(expected), f"{name} ignored the configured step budget"


def test_eval_cases_never_enter_the_precedent_index(runtime, golden):
    """The quietest way to fail an audit: 'historical similarity' that is actually the answer key."""
    leaked = check_no_leakage(runtime, golden)
    assert leaked == []


def test_a_stale_index_fails_loudly_instead_of_returning_plausible_nonsense(runtime):
    """Silent staleness is worse than an outage: the numbers still arrive, they are just wrong. The
    fingerprint is what turns 'the corpus changed' from a guess into a check."""
    store = runtime.store
    assert store.meta_get("fingerprint"), "index must record the corpus it was built from"
    store.require_corpus()  # current build, no expectation: must not raise
    try:
        store.require_corpus(expected="not-the-real-fingerprint")
        raise AssertionError("a mismatched fingerprint must raise")
    except Exception as exc:  # noqa: BLE001 - the raise *is* the behaviour under test
        if isinstance(exc, AssertionError):
            raise
        assert "stale" in str(exc).lower() or "fingerprint" in str(exc).lower()
