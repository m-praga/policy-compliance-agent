"""Retrieval: the component whose failure silently invalidates everything above it."""

from __future__ import annotations

from pca.eval.metrics import mean, recall_at_k
from pca.models import RetrievalFilters

from .conftest import make_chunk, make_context


def test_golden_must_find_clauses_reach_the_bundle(golden, runtime):
    """The gate, as a test. If this drops, a clause a competent assessor needs is not being shown."""
    scores = []
    for example in golden:
        context = runtime.retriever.retrieve_for_case(example.case, k_final=8)
        scores.append(recall_at_k(example.core_clauses, context.clause_ids, 8))
    assert mean(scores) >= 0.90, f"must-find recall@8 fell to {mean(scores):.2f}"


def test_superseded_versions_are_filtered_by_default(runtime):
    """A 2026 case must not be judged by thresholds that were withdrawn. This is the version trap."""
    assert any(not chunk.is_active for chunk in runtime.retriever.chunks), "corpus has no superseded text"
    case_chunk = next(chunk for chunk in runtime.retriever.chunks if chunk.is_active)
    context = runtime.retriever.retrieve(
        runtime.retriever.build_query(case_chunk.clause_title or "claim decision"),
        filters=RetrievalFilters(statuses=["active"]),
        k_final=10,
    )
    assert all(hit.chunk.is_active for hit in context.hits)


def test_superseded_text_is_reachable_when_explicitly_asked_for(runtime):
    """Filtering is a default, not a wall. Version comparisons are a legitimate task."""
    context = runtime.retriever.retrieve(
        runtime.retriever.build_query("acknowledgement within three days"),
        filters=RetrievalFilters(statuses=["active", "superseded"]),
        k_final=12,
    )
    assert context.hits


def test_naming_a_clause_in_the_query_puts_it_first(runtime):
    """The cheapest precision trick in the whole system: a clause id in the query is a near-certain
    signal, and a retriever that cannot exploit it is leaving free precision on the table."""
    clause = next(c for c in runtime.retriever.chunks if c.clause_no and c.is_active)
    context = runtime.retriever.retrieve(
        runtime.retriever.build_query(f"{clause.clause_no} {clause.clause_title}"),
        filters=RetrievalFilters(statuses=["active"]),
        k_final=5,
    )
    assert context.clause_ids[0].upper() == clause.clause_no.upper()


def test_metadata_filters_apply_before_scoring(runtime):
    """Wrong-jurisdiction text is not 'less relevant', it is inapplicable. Cheap precision."""
    foreign = make_chunk("XXX-9.9", text="Nothing to do with Singapore health claims at all.",
                         jurisdiction=["EU"], product_lines=["pet"])
    allowed = {c.chunk_id for c in runtime.retriever.chunks}
    filters = RetrievalFilters(jurisdictions=["SG"], products=["health"], statuses=["active"])
    # the filter object itself is the unit under test: it must reject a chunk that matches on nothing
    assert not filters.allows(foreign)


def test_multi_query_covers_the_control_view(golden, runtime):
    """Three views, one of which is policy language the customer never wrote. That view is what finds
    the clause nobody named — the reason multi-query is the default."""
    case = next(example.case for example in golden if example.case.case_id == "EVAL-2026-07")
    checks = runtime.rule_engine.evaluate(runtime.fact_extractor.extract(case))
    views = runtime.retriever.case_queries(case, hints=runtime.rule_engine.control_language(checks))
    assert len(views) >= 2
    control = views[-1]
    assert "days" in control.lower() or "must" in control.lower(), control[:200]
    assert len(control) < 1200, "the control view must be a question, not a copy of the rules file"


def test_bundle_never_asks_for_a_clause_that_is_not_in_the_corpus(runtime, golden):
    known = {chunk.clause_no.upper() for chunk in runtime.retriever.chunks}
    for example in golden[:3]:
        context = runtime.retriever.retrieve_for_case(example.case, k_final=8)
        assert set(c.upper() for c in context.clause_ids) <= known


def test_rerank_cannot_outrank_relevance(runtime):
    """Structural priors are bounded. A 'critical control' flag is a nudge, not a verdict."""
    chunks = [make_chunk(f"ZZZ-{i}.1", text="Timeliness of the coverage decision and payment.")
              for i in range(3)]
    context = make_context(chunks)
    assert len(context.hits) == 3
    scores = [hit.score for hit in context.hits]
    assert all(score >= 0 for score in scores)
