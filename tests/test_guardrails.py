"""Guardrails: the difference between a system that is usually right and one that is checkable.

Each test here describes a failure a real model produces — invented clause ids, quotes that are not in
the clause, a breach asserted against a control check that was tested and passed — and asserts the
pipeline cannot let it through unchanged.

They run against the shipped ``config/settings.yaml``, not a stub config: a guardrail test that
supplies its own thresholds proves the test works, not that the product does.
"""

from __future__ import annotations

from pca.workflow.guardrails import apply_deterministic_floor, quote_is_grounded, verify_findings

from .conftest import check as make_check
from .conftest import finding, make_chunk, make_context

CLAUSE_TEXT = (
    "Every coverage decision must be issued within 15 calendar days of complete proof of loss and "
    "communicated in writing with the reason and the clause relied on."
)


def test_a_quote_that_is_not_in_the_clause_is_not_a_quote():
    chunk = make_chunk("CLM-3.4", text=CLAUSE_TEXT)
    assert quote_is_grounded("within 15 calendar days of complete proof of loss", chunk)
    assert not quote_is_grounded("within 15 calendar days of the moon landing", chunk)


def test_a_violation_citing_an_unretrieved_clause_is_downgraded(config):
    """The model is free to be wrong; it is not free to be uncheckable."""
    bundle = make_context([make_chunk("CLM-3.4", text=CLAUSE_TEXT)])
    repaired, flags = verify_findings([finding("CLM-9.9", quoted_text="whatever")], bundle, config=config)
    assert [f.verdict for f in repaired] == ["indeterminate"]
    codes = {flag.code for flag in flags}
    assert "hallucinated_citation" in codes
    # ...and the run itself is flagged as having produced nothing provable, so the report cannot read
    # as a clean "no findings" when it is really "every finding failed verification".
    assert "all_indeterminate" in codes
    assert not repaired[0].citation_verified


def test_a_misquoted_finding_is_repaired_and_marked(config):
    chunk = make_chunk("CLM-3.4", text=CLAUSE_TEXT)
    bundle = make_context([chunk])
    repaired, flags = verify_findings(
        [finding("CLM-3.4", quoted_text="decision within nine fortnights of proof of loss")],
        bundle,
        config=config,
    )
    assert repaired[0].quote_verified
    assert quote_is_grounded(repaired[0].quoted_text, chunk)
    assert "quote_repaired" in {flag.code for flag in flags}


def test_guidance_cannot_carry_a_breach(config):
    """A service-level target tighter than policy is not a conduct standard."""
    bundle = make_context([
        make_chunk("OPS-2.7", text="We aim to reply within five days.", is_guidance=True, binding=False)
    ])
    repaired, flags = verify_findings(
        [finding("OPS-2.7", quoted_text="reply within five days")], bundle, config=config
    )
    assert repaired[0].verdict == "no_violation"
    assert "guidance_as_finding" in {flag.code for flag in flags}


def test_a_fired_objective_check_is_never_silently_dropped(config):
    """If the arithmetic says breached, a draft that forgot the clause gets it back."""
    bundle = make_context([make_chunk("CLM-3.1", text=CLAUSE_TEXT)])
    checks = [make_check("R-CLM-001", "CLM-3.1", fired=True, fact="ack_days")]
    repaired, flags = verify_findings([], bundle, checks=checks, config=config)
    assert [f.clause_id for f in repaired] == ["CLM-3.1"]
    assert repaired[0].verdict == "violation"
    assert "contradicted_rule_check" in {flag.code for flag in flags}


def test_a_violation_citing_a_rule_that_did_not_fire_is_invented_authority(config):
    """The most convincing bad output a grounded pipeline can produce: real clause, real rule id, and
    the engine tested that rule on verified facts and rejected it."""
    bundle = make_context([make_chunk("CLM-3.1", text=CLAUSE_TEXT)])
    checks = [make_check("R-CLM-001", "CLM-3.1", fired=False, fact="ack_days",
                         detail="ack_days=1 within limit 2")]
    repaired, flags = verify_findings(
        [finding("CLM-3.1", rule_refs=["R-CLM-001"], quoted_text="within 15 calendar days")],
        bundle,
        checks=checks,
        config=config,
    )
    assert repaired[0].verdict == "indeterminate"
    assert "invented_authority" in {flag.code for flag in flags}
    assert any(flag.severity == "blocking" for flag in flags)


def test_a_cleared_control_check_does_not_erase_a_qualitative_breach(config):
    """The veto must not become a blanket 'no rules fired, so nothing happened'. A clause whose rule
    could not be tested leaves the model's judgement standing."""
    bundle = make_context([
        make_chunk("ADV-2.3", text="Advice must be suitable and documented.", policy_id="POL-ADV-005")
    ])
    checks = [
        make_check(
            "R-ADV-002", "ADV-2.3", fired=False, fact="risk_profile_mismatch",
            detail="risk_profile_mismatch | fact_unavailable=risk_profile_mismatch",
        )
    ]
    repaired, flags = verify_findings(
        [finding("ADV-2.3", rule_refs=[], quoted_text="must be suitable and documented")],
        bundle,
        checks=checks,
        config=config,
    )
    assert repaired[0].verdict == "violation"
    assert "invented_authority" not in {flag.code for flag in flags}


def test_deterministic_floor_refuses_to_lose_an_objective_breach(config, intake_case, runtime):
    """Ends the chain: even a hand-edited Assessment cannot drop a fired check in silence."""
    from pca.workflow.assessment import run_assessment

    assessment = run_assessment(runtime, intake_case)
    facts = runtime.fact_extractor.extract(intake_case)
    checks = runtime.rule_engine.evaluate(facts)
    assessment.findings = [f for f in assessment.findings if f.verdict != "violation"]
    assessment.rule_checks = checks
    flags = apply_deterministic_floor(assessment, checks, facts)
    assert flags, "deleting every violation must be caught"
    assert assessment.requires_human_review
    assert {flag.code for flag in flags} & {"dropped_objective_breach", "verdict_corrected"}
