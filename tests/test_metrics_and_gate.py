"""Metrics and the acceptance gate.

The gate is the only place in this repo that says "good enough to ship", so its arithmetic is tested
more carefully than its maths: a wrong threshold direction reads as a pass, and nobody ever catches
that by eye.
"""

from __future__ import annotations

import pytest

from pca.eval.metrics import (
    hit_rate,
    mean,
    median,
    mrr,
    ndcg_at_k,
    pctl,
    precision_at_k,
    prf,
    recall_at_k,
    within_band,
    within_severity,
)
from pca.eval.runner import LOWER_IS_BETTER, gate

GOLD = ["CLM-3.1", "CLM-3.4", "CLM-3.5"]


def close(value: float):
    """Metrics round to 4 decimals; assertions should not care about the last binary bit."""
    return pytest.approx(value, abs=1e-4)


def test_recall_and_precision_move_in_opposite_directions():
    ranked = ["CLM-3.1", "XYZ-1.1", "XYZ-1.2", "XYZ-1.3", "XYZ-1.4"]
    assert recall_at_k(GOLD, ranked, 5) == close(1 / 3)
    assert precision_at_k(GOLD, ranked, 5) == close(0.2)


def test_metrics_are_position_aware():
    good = ["CLM-3.4", "CLM-3.1", "CLM-3.5"]
    buried = ["A-1", "A-2", "A-3", "A-4", "CLM-3.1"]
    assert mrr(GOLD, good) == 1.0
    assert mrr(GOLD, buried) == 0.2
    assert ndcg_at_k(GOLD, good, 5) > ndcg_at_k(GOLD, buried, 5)
    assert hit_rate(GOLD, buried, 3) == 0.0
    assert hit_rate(GOLD, buried, 5) == 1.0
    # an empty gold set is a negative control, not a divide-by-zero
    assert mrr([], buried) == 1.0
    assert recall_at_k([], buried, 1) == 1.0


def test_a_negative_control_scores_perfectly_when_nothing_is_cited():
    """The honest case: nothing was breached, nothing was cited. That is 1.0, not 0/0."""
    assert prf([], []) == (1.0, 1.0, 1.0)
    assert recall_at_k([], ["CLM-3.1"], 5) == 1.0
    # ...and citing things on a clean file is a false positive, not a free win
    assert prf(["CLM-3.1"], []) == (0.0, 0.0, 0.0)


def test_citing_extra_clauses_costs_precision_without_helping_recall():
    precision, recall, f1 = prf(GOLD + ["DSH-2.1"], GOLD)
    assert recall == 1.0
    assert precision == close(0.75)
    assert f1 < 1.0


def test_ordinal_tolerances_use_the_published_order():
    assert within_severity("major", "critical") is True
    assert within_severity("minor", "critical") is False
    assert within_band("high", "severe") is True
    assert within_band("low", "referral") is False
    # unknown labels must not silently compare as zero against a real band
    assert within_severity("catastrophic", "critical") is False


def test_distribution_helpers_ignore_nothing_not_wrong_things():
    assert mean([]) == 0.0
    assert median([1, 2, 3, 4]) == 2.5
    assert pctl([1, 2, 3], 0.95) == 3


def test_gate_fails_only_on_measured_metrics(config):
    """A retrieval-only run has no verdict. Reporting that as a failed verdict would be a lie."""
    result = gate(
        {"recall_at_5": 0.9, "core_recall_at_5": 0.95},
        {"core_recall_at_5": 0.75, "recall_at_5": 0.80, "citation_validity": 1.0},
        only={"core_recall_at_5", "recall_at_5"},
    )
    assert result["pass"] is True
    assert result["checks"]["citation_validity"]["skipped"] is True


def test_gate_direction_is_derived_not_guessed():
    """'0.51 > 0.65' printed for a failed minimum made a failure look like a success. The symbol now
    comes from the metric's direction, so a read of the summary cannot invert the meaning."""
    below = gate({"clause_f1": 0.51}, {"clause_f1": 0.65})
    assert below["pass"] is False
    assert below["summary"] == "FAIL — clause_f1 0.51<0.65"

    above = gate({"superseded_citations": 2.0}, {"superseded_citations": 0.0})
    assert above["pass"] is False
    assert above["summary"] == "FAIL — superseded_citations 2.00>0.00"
    assert "superseded_citations" in LOWER_IS_BETTER


def test_gate_accepts_the_at_notation_used_in_reports():
    result = gate({"recall_at_8": 0.9}, {"recall@8": 0.8})
    assert result["pass"] is True
    assert "recall_at_8" in result["checks"]


def test_shipped_acceptance_criteria_are_met_by_the_current_build(config, runtime, golden):
    """The README prints a gate; this makes the README a claim someone has to keep true."""
    from pca.eval.runner import run_eval

    report = run_eval(runtime, mode="workflow", label="pytest-gate", limit=len(golden))
    assert report.gate["pass"] is True, report.gate["summary"]
    assert report.metrics["citation_validity"] == 1.0
    assert report.metrics["superseded_citations"] == 0


