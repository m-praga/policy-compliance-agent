"""The agent: a loop with tools, a budget, and the same guardrails as the workflow.

The point of these tests is the *sandbox*, not the cleverness. An agent you cannot bound, list or
trace is an agent you cannot run against customer data.
"""

from __future__ import annotations

import pytest

from pca.agents.tools import ToolRegistry
from pca.config import load_config
from pca.models import Assessment


def test_the_allow_list_is_the_only_way_a_tool_exists(runtime, intake_case):
    """A deny-list would still let a new tool appear by accident. This cannot."""
    from pca.agents.tools import ToolError

    with pytest.raises(ToolError, match="unknown tools"):
        ToolRegistry(runtime, intake_case, allowed=["delete_everything"])


def test_a_tool_that_exists_but_is_not_allowed_cannot_be_called(runtime, intake_case):
    registry = ToolRegistry(runtime, intake_case, allowed=["list_policies"])
    assert set(registry.available) == {"list_policies"}
    result = registry.execute("search_policy_clauses", {"query": "claim"})
    assert result["ok"] is False
    assert "not available" in result["error"]
    assert result["available"] == ["list_policies"], "the model needs to know what it may do instead"


def test_a_real_optional_argument_is_honoured_and_a_stray_one_is_reported(runtime, intake_case):
    """Models add plausible-sounding parameters. Failing the whole call is worse than ignoring the
    stray one — but ignoring it silently is worse still, and so is accepting a real one and quietly
    dropping it on the floor."""
    registry = ToolRegistry(runtime, intake_case, allowed=["search_policy_clauses"])
    result = registry.execute(
        "search_policy_clauses", {"query": "claim acknowledgement", "jurisdiction": "ZZ", "max_harm": 5}
    )
    assert result["ok"] is True
    assert result["ignored_arguments"] == ["max_harm"]
    assert result["content"]["filters"]["jurisdiction"] == ["ZZ"]
    assert result["content"]["returned"] == 0, "the filter was echoed but not applied"

    home = registry.execute("search_policy_clauses", {"query": "claim acknowledgement"})
    assert home["content"]["returned"] > 0


def test_missing_required_arguments_are_a_tool_error_not_a_crash(runtime, intake_case):
    registry = ToolRegistry(runtime, intake_case, allowed=["search_policy_clauses"])
    result = registry.execute("search_policy_clauses", {})
    assert result["ok"] is False
    assert "query" in result["error"]


def test_a_hallucinated_clause_id_becomes_evidence_not_a_finding(runtime, intake_case):
    """`get_clause` on a clause that does not exist is how invented citations get caught early: the
    tool records the attempt, and the citation check later refuses to rely on it."""
    registry = ToolRegistry(runtime, intake_case, allowed=["get_clause"])
    result = registry.execute("get_clause", {"clause_id": "CLM-99.99"})
    assert result["ok"] is True
    assert result["content"]["found"] is False
    assert "CLM-99.99" in registry.memory.citations["unknown"]


def test_the_plan_revises_its_searches_after_the_checks_run(runtime, intake_case):
    """An agent that cannot change its mind is a workflow wearing a costume. The rule engine's
    untestable facts become the next search."""
    registry = ToolRegistry(runtime, intake_case, allowed=["extract_case_facts", "check_facts_against_rules"])
    before = list(registry.memory.query_plan)
    registry.execute("extract_case_facts", {})
    registry.execute("check_facts_against_rules", {})
    assert registry.memory.query_plan, "the agent must have a plan of what to search next"
    assert registry.memory.query_plan != before, "the plan should have absorbed what the checks found"


def test_budget_exhaustion_still_produces_an_assessment(intake_case):
    """The most common agent failure in production is not a wrong answer, it is running out of
    budget halfway. The artefact must still be produced, and still be reviewable."""
    from pca.agents.agent import ComplianceAgent
    from pca.rag.pipeline import build_runtime

    config = load_config()
    config.set("agent.max_iterations", 2)
    config.set("agent.max_tool_calls", 2)
    with build_runtime(config) as rt:
        assessment = ComplianceAgent(rt).run(intake_case)
    assert isinstance(assessment, Assessment)
    assert assessment.requires_human_review or assessment.overall_verdict == "indeterminate"


def test_the_agent_does_not_make_a_clean_file_look_uncertain(runtime, clean_intake_case):
    """Regression: the agent's own copy of the case-level verdict rule called a fully-reviewed, fully
    cleared file "indeterminate", which routed every clean case to a human. A negative verdict needs a
    negative evidence trail, not a shrug — and the routing step cannot tell the two apart."""
    from pca.agents.agent import ComplianceAgent

    assessment = ComplianceAgent(runtime).run(clean_intake_case)
    threshold = float(runtime.config.get("workflow.confidence_review_threshold", 0.65))
    assert assessment.overall_verdict == "no_violation"
    assert not assessment.requires_human_review, assessment.review_reasons
    assert assessment.confidence >= threshold
    cleared = [f for f in assessment.findings if f.verdict == "no_violation"]
    assert cleared, "a reviewed file must record what it cleared, not just what it found"
    assert any(f.rule_refs for f in cleared), "at least one clearance must cite the check that tested it"


def test_the_search_tool_is_not_a_worse_retriever_than_the_workflow(runtime, golden):
    """The tool and the workflow must apply the same retrieval *policy*.

    When they differed — workflow fused three case views, the tool searched the one string the agent
    happened to pass — agent mode measured 10 points of must-find recall lower and it read as "the
    agent reasons worse than the pipeline". It was an argument default. If this test ever fails, the
    agent-vs-workflow comparison in the eval is comparing two different retrievers, not two designs.
    """
    from pca.agents.tools import ToolRegistry

    for example in golden:
        case = example.case
        checks = runtime.rule_engine.evaluate(runtime.fact_extractor.extract(case))
        # The same rule prior the workflow's extract_facts step hands to its retrieve step, rebuilt here
        # so the comparison isolates the one thing under test: does the tool apply the same policy?
        boost = {c.clause.upper(): 2.0 + float(c.weight) for c in checks if c.fired}
        workflow_bundle = runtime.retriever.retrieve_for_case(
            case,
            filters=runtime.retriever.filters_for_case(case),
            boost=boost,
            hints=runtime.rule_engine.control_language(checks),
            k_final=8,
        )
        registry = ToolRegistry(runtime, case, allowed=[
            "extract_case_facts", "check_facts_against_rules", "search_policy_clauses",
        ])
        registry.execute("extract_case_facts", {})
        registry.execute("check_facts_against_rules", {})
        result = registry.execute("search_policy_clauses", {"query": registry.memory.query_plan[0]})
        tool_clauses = [row["clause_id"] for row in result["content"]["clauses"]]
        assert tool_clauses == workflow_bundle.clause_ids, (
            f"{case.case_id}: tool={tool_clauses} workflow={workflow_bundle.clause_ids}")


def test_the_agent_grounds_every_violation_it_asserts(runtime, intake_case):
    """Same standard as the workflow: no violation without a retrieved clause and a grounded quote."""
    from pca.agents.agent import ComplianceAgent

    assessment = ComplianceAgent(runtime).run(intake_case)
    assert assessment.citation_validity() == 1.0
    for finding in assessment.findings:
        if finding.verdict == "violation":
            assert finding.was_retrieved, finding.clause_id
            assert finding.citation_verified, finding.clause_id
