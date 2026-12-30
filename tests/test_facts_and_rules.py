"""Facts and deterministic rules: the part of the system that is not allowed to be wrong.

These tests exist because a threshold check that silently passes is worse than no threshold check:
the report says "checked" and nobody looks again. Every test here asserts on a specific number that a
human can re-read in config/rules.yaml and confirm.
"""

from __future__ import annotations

from pca.ingest.facts import BOOL_PATTERNS, NUMERIC_PATTERNS

from .conftest import check as make_check
from .conftest import finding


def test_system_facts_beat_the_narrative(intake_case, runtime):
    """Structured system fields are authoritative; the narrative is a fallback with lower confidence."""
    facts = runtime.fact_extractor.extract(intake_case)
    assert facts.value("ack_days") == 7
    assert facts.value("decision_days") == 38
    provenance = {name: obs.source for name, obs in facts.observations.items()}
    assert provenance["ack_days"] == "system"
    # the moratorium point is only asserted by the prose, so it must arrive labelled as an inference
    assert facts.observations["preexisting_excluded_without_notice"].source == "narrative"
    assert facts.observations["preexisting_excluded_without_notice"].confidence < 1.0


def test_objective_breaches_fire_on_the_known_case(intake_case, runtime):
    facts = runtime.fact_extractor.extract(intake_case)
    fired = {c.rule_id: c for c in runtime.rule_engine.evaluate(facts) if c.fired}
    assert "R-CLM-001" in fired, "acknowledgement at 7 business days breaches the 2-day limit"
    assert "R-CLM-002" in fired, "decision at 38 calendar days breaches the 15-day limit"
    assert fired["R-CLM-001"].observed == 7
    assert fired["R-CLM-001"].threshold == 2


def test_missing_facts_are_reported_not_assumed_passable(intake_case, runtime):
    """A rule whose fact is unavailable must say so. 'We could not test it' is not 'we tested it'."""
    facts = runtime.fact_extractor.extract(intake_case)
    checks = runtime.rule_engine.evaluate(facts)
    untestable = [c for c in checks if "fact_unavailable" in c.detail]
    assert untestable, "most intake files are missing some thresholds; the engine must admit it"
    assert not any(c.fired for c in untestable)


def test_rationale_placeholders_are_always_resolved(intake_case, runtime):
    """A report line reading 'paid {payment_days} days' is a broken artefact, not a draft."""
    facts = runtime.fact_extractor.extract(intake_case)
    for check in runtime.rule_engine.evaluate(facts):
        assert "{" not in check.rationale, check.rationale
        assert "}" not in check.rationale, check.rationale


def test_no_rule_fires_on_an_ordinary_payment():
    """Regression: rules.yaml once carried `paid_amount_usd > 0` as a DSH-4.2 breach test.

    That is not a breach test — it is "a payment happened" — and the deterministic floor then
    manufactured a finding on every file where a claim had been paid. Adequacy of remediation is a
    judgement, so the clause has no rule and the file says why.
    """
    from pca.config import load_config

    rules = load_config().rules.rules
    assert "R-DSH-003" not in {rule["rule_id"] for rule in rules}
    for rule in rules:
        when = rule.get("when") or {}
        if when.get("fact") == "paid_amount_usd":
            raise AssertionError(f"payment amount alone cannot be a breach: {rule['rule_id']}")


def test_reportability_comes_from_conduct_not_from_severity(intake_case, runtime):
    """Severity is how bad it was; reportability is what kind of thing it was. They are not linked."""
    from pca.scoring import derive_flags

    facts = runtime.fact_extractor.extract(intake_case)
    checks = runtime.rule_engine.evaluate(facts)
    fired = [c for c in checks if c.fired]
    findings = [finding(c.clause, severity=c.severity, rule_refs=[c.rule_id]) for c in fired]

    critical_but_merely_late = [
        make_check("R-LATE-001", "CLM-3.1", fired=True, severity="critical", tags=["timeliness"])
    ]
    aggravating, _ = derive_flags(
        intake_case, [finding("CLM-3.1", severity="critical")], critical_but_merely_late, facts
    )
    assert "regulatory_reportable" not in aggravating

    # and the real case still reports itself as reportable — because its rules carry the tag
    aggravating, _ = derive_flags(intake_case, findings, checks, facts)
    assert "regulatory_reportable" in aggravating


def test_every_rule_targets_a_clause_that_exists_in_the_corpus(runtime):
    """rules.yaml is hand-written; a typo in a clause id makes a rule permanently unfindable."""
    known = {chunk.clause_no.upper() for chunk in runtime.retriever.chunks}
    for rule in runtime.rule_engine.rules.rules:
        assert str(rule["clause"]).upper() in known, f"rule {rule['rule_id']} cites {rule['clause']}"


def test_the_case_verdict_is_not_an_average_of_the_report():
    """pca.scoring.aggregate_verdict is the only place a case-level verdict is derived, and the rules
    are the ones a reviewer would sign: a breach is only as good as the weakest thing it rests on, a
    cleared clause does not dilute it, and an untested clause caps the whole case."""
    from pca.scoring import aggregate_verdict

    solid_breach = {"clause_id": "CLM-3.4", "verdict": "violation", "severity": "major",
                    "confidence": 0.9, "rule_refs": ["R-CLM-002"]}
    shaky_breach = {"clause_id": "CLM-4.2", "verdict": "violation", "severity": "critical",
                   "confidence": 0.45, "rule_refs": ["R-CLM-004"]}
    cleared = {"clause_id": "AML-2.4", "verdict": "no_violation", "severity": "advisory",
               "confidence": 0.85, "rule_refs": ["R-AML-001"]}
    untested = {"clause_id": "DSH-4.2", "verdict": "indeterminate", "severity": "advisory",
                "confidence": 0.3, "rule_refs": []}

    case = aggregate_verdict([solid_breach, shaky_breach, cleared, cleared, cleared, cleared])
    assert case["overall_verdict"] == "violation"
    assert case["overall_severity"] == "critical"
    # the weakest breach, not the mean of six rows — the mean would read 0.72 and hide the shaky one
    assert case["confidence"] == 0.45

    clean = aggregate_verdict([cleared, cleared])
    assert clean["overall_verdict"] == "no_violation"
    assert clean["confidence"] >= 0.65, "a tested-and-cleared file must not route to review as uncertain"

    half_tested = aggregate_verdict([cleared, untested])
    assert half_tested["overall_verdict"] == "indeterminate"
    assert half_tested["confidence"] <= 0.5

    # nothing looked at at all: "we found no breach" and "we found nothing" are different sentences
    assert aggregate_verdict([]) == {"overall_verdict": "indeterminate",
                                     "overall_severity": "advisory", "confidence": 0.0}


def test_pattern_tables_are_all_tuples():
    """A one-element tuple written without its trailing comma is a string, and `re.compile` then
    iterates characters. This bit twice during development; the check costs nothing."""
    for name, patterns in NUMERIC_PATTERNS.items():
        assert isinstance(patterns, tuple), name
        assert all(isinstance(p, str) for p in patterns), name
    for name, sides in BOOL_PATTERNS.items():
        assert set(sides) <= {"true", "false"}, name
        for side, patterns in sides.items():
            assert isinstance(patterns, tuple), f"{name}.{side} is {type(patterns)}"
