"""Evaluation harness: retrieval metrics, end-to-end verdict metrics, ablations, acceptance gate.

This is the load-bearing part of any LLM architecture and the part most projects skip. Three
things it enforces that a "let's eyeball ten examples" review never catches:

1. **Retrieval is measured separately from judgement.** If recall@5 is 0.6 no prompt can save the
   system; if recall@5 is 1.0 and verdict accuracy is 0.7 the problem is the model or the context
   budget. Different diagnosis, completely different fix, and you cannot tell them apart without
   measuring them apart.
2. **Ablations, not vibes.** bm25_only / dense_only / hybrid / hybrid_no_rerank /
   hybrid_no_filters run the same eval set with one knob changed. That is how you justify keeping
   the ugly parts and delete the ones that are not paying rent.
3. **A written acceptance gate.** Numbers do not ship systems; thresholds do. Below it goes back
   to engineering, and the decision is recorded.

Leakage warning: eval cases must never be indexed as precedent. The runner checks and refuses.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median as _median
from typing import Any, Callable, Sequence

from ..ingest.loaders import load_eval_examples
from ..logging_setup import get_logger
from ..models import CaseRecord, EvalCaseResult, EvalReport, RetrievalFilters
from . import metrics as M

log = get_logger("pca.eval")

#: ablation label -> (description, mutator applied to a fresh runtime)
ABLATIONS: dict[str, str] = {
    "bm25_only": "sparse only (no dense vectors)",
    "dense_only": "dense only (no lexical scoring)",
    "hybrid": "current production configuration",
    "hybrid_no_rerank": "hybrid without structural reranking",
    "hybrid_no_filters": "hybrid with metadata filtering disabled",
    "hybrid_no_rule_prior": "hybrid without the deterministic rule-engine prior",
    # The informative direction is *removing* multi-query now that it is the default. This row is the
    # number that used to justify leaving the feature off, kept so the claim stays falsifiable.
    "single_query": "hybrid with one blended query instead of the three case views",
}


def check_no_leakage(runtime: Any, examples: Sequence[Any]) -> list[str]:
    indexed = {case.case_id for case in runtime.store.iter_cases()}
    leaked = sorted({example.case.case_id for example in examples} & indexed)
    if leaked:
        raise RuntimeError(
            f"eval case(s) present in the precedent index: {leaked}. "
            "Removing leakage is not optional: retrieved precedent that contains the answer is "
            "self-scoring. Rebuild the index with only data/raw/cases."
        )
    return leaked


def _retrieval_for(runtime: Any, case: CaseRecord, *, boost: bool = True,
                   filters_on: bool = True, depth: int = 10, multi: bool = True) -> Any:
    facts = runtime.fact_extractor.extract(case)
    checks = runtime.rule_engine.evaluate(facts)
    clause_boost = {c.clause.upper(): 2.0 + float(c.weight) for c in checks if c.fired} if boost else {}
    if boost:
        for clause in runtime.rule_engine.clauses_requiring_facts(facts.present_keys()):
            clause_boost.setdefault(clause.upper(), 0.9)
    filters = (
        runtime.retriever.filters_for_case(case)
        if filters_on
        else RetrievalFilters(statuses=["active", "superseded"])
    )
    query = runtime.retriever.build_query(case.narrative + " " + case.allegation_text, case=case)
    # depth: never let the harness truncate the list it is about to score. Measuring recall@10 on a
    # 6-item bundle reports "missed" for clauses that were never allowed to be found.
    k_final = max(int(depth), int(runtime.config.get("retrieval.k_final", 6)))
    hints = runtime.rule_engine.control_language(checks)
    retriever = runtime.retriever
    if multi:
        context = retriever.retrieve_multi(retriever.case_queries(case, hints=hints),
                                           filters=filters, boost=clause_boost, k_final=k_final)
    else:
        context = retriever.retrieve(query, filters=filters, boost=clause_boost, k_final=k_final)
    return context, facts, checks


def evaluate_retrieval(
    runtime: Any,
    examples: Sequence[Any],
    *,
    k_list: Sequence[int] = (1, 3, 5, 10),
    rerank: bool = True,
    filters_on: bool = True,
    rule_prior: bool = True,
    multi_query: bool = True,
) -> list[EvalCaseResult]:
    """Retrieve-only pass: measures the retriever, with no model in the loop."""
    results: list[EvalCaseResult] = []
    original_rerank = runtime.config.get("retrieval.rerank", "heuristic")
    runtime.config.set("retrieval.rerank", "heuristic" if rerank else "none")
    try:
        for example in examples:
            case = example.case
            started = time.perf_counter()
            bundle_size = int(runtime.config.get("retrieval.k_final", 6))
            # Two bundles, deliberately. `ranked` is the bundle the pipeline really assembles — k_final
            # clauses, chosen by MMR at that depth, which is what the model reads and therefore what the
            # acceptance gate has to mean. `deep` exists only to answer recall@k for k beyond the bundle
            # without the harness truncating the list it is about to score.
            #
            # They are not the same list, and neither is one a prefix of the other: MMR picks a diverse
            # set *for its own depth*, so the first 8 of a 10-item selection differ from an 8-item
            # selection. Scoring recall@8 on the 10-item list reported must-find@8 of 1.00 for a pipeline
            # that gets 0.81 with its own bundle — a gate that passes because the measuring stick was
            # longer than the thing being measured. Retrieved list, P@5, nDCG@5 and MRR all use the real
            # bundle; only the k > k_final numbers use the deep one.
            ranked, _facts, _checks = _retrieval_for(
                runtime, case, boost=rule_prior, filters_on=filters_on,
                depth=bundle_size, multi=multi_query,
            )
            if any(k > bundle_size for k in k_list):
                deep, _f, _c = _retrieval_for(
                    runtime, case, boost=rule_prior, filters_on=filters_on,
                    depth=max(k_list), multi=multi_query,
                )
            else:
                deep = ranked

            def list_for(k: int) -> list[str]:
                return ranked.clause_ids if k <= bundle_size else deep.clause_ids

            gold, core = example.gold_clauses, example.core_clauses
            results.append(
                EvalCaseResult(
                    eval_id=example.eval_id,
                    case_id=case.case_id,
                    gold_clauses=gold,
                    core_clauses=core,
                    retrieved_clauses=ranked.clause_ids,
                    recall_at_k={f"recall_at_{k}": M.recall_at_k(gold, list_for(k), k) for k in k_list},
                    core_recall_at_k={f"recall_at_{k}": M.recall_at_k(core, list_for(k), k) for k in k_list},
                    precision_at_k={f"precision_at_{k}": M.precision_at_k(gold, list_for(k), k)
                                    for k in k_list},
                    mrr=M.mrr(core or gold, ranked.clause_ids),
                    ndcg_at_k={f"ndcg_at_{k}": M.ndcg_at_k(gold, list_for(k), k) for k in k_list},
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            )
    finally:
        runtime.config.set("retrieval.rerank", original_rerank)
    return results


def score_assessments(
    runtime: Any,
    examples: Sequence[Any],
    assessments: Sequence[Any],
    *,
    k_list: Sequence[int] = (1, 3, 5, 10),
) -> list[EvalCaseResult]:
    """End-to-end pass: verdicts, severity, band, citation grounding, escalation behaviour.

    Note on the recall numbers here: they are computed against the bundle the pipeline actually
    assembled, which is deliberately capped at ``retrieval.k_final``. So ``recall_at_10`` on an
    end-to-end run is capped by design, not by the retriever's ability — read ``recall_at_5`` and
    ``recall_at_k_final`` as the live numbers, and use mode=retrieval for the ranking curve.
    """
    results: list[EvalCaseResult] = []
    for example, assessment in zip(examples, assessments):
        case = example.case
        expected = example.expected
        gold = example.gold_clauses or expected.get("gold_clauses") or []
        core = example.core_clauses
        predicted = list(assessment.violated_clauses)
        expected_verdict = str(expected.get("verdict", ""))
        predicted_verdict = assessment.overall_verdict
        # Citation P/R/F1 is about *breach* citations. On a negative control the correct answer is to
        # cite nothing as breached, so scoring "no violations asserted" against a gold list of
        # reviewed-and-cleared clauses would report 0.0 for a perfect answer. Empty target on
        # non-violation cases makes the metric mean what it is supposed to mean.
        target = gold if expected_verdict == "violation" else []
        precision, recall, f1 = M.prf(predicted, target)
        results.append(
            EvalCaseResult(
                eval_id=example.eval_id,
                case_id=case.case_id,
                expected_verdict=expected_verdict,
                predicted_verdict=predicted_verdict,
                verdict_correct=(
                    (predicted_verdict == "violation") == (expected_verdict == "violation")
                ),
                gold_clauses=gold,
                core_clauses=core,
                retrieved_clauses=list(assessment.retrieved_clauses),
                cited_clauses=predicted,
                recall_at_k={f"recall_at_{k}": M.recall_at_k(gold, assessment.retrieved_clauses, k)
                             for k in k_list},
                core_recall_at_k={f"recall_at_{k}": M.recall_at_k(core, assessment.retrieved_clauses, k)
                                  for k in k_list},
                precision_at_k={f"precision_at_{k}": M.precision_at_k(gold, assessment.retrieved_clauses, k)
                                for k in k_list},
                mrr=M.mrr(core or gold, assessment.retrieved_clauses),
                ndcg_at_k={f"ndcg_at_{k}": M.ndcg_at_k(gold, assessment.retrieved_clauses, k) for k in k_list},
                clause_precision=precision,
                clause_recall=recall,
                clause_f1=f1,
                expected_severity=str(expected.get("severity", "")),
                predicted_severity=assessment.overall_severity,
                severity_within_1=M.within_severity(assessment.overall_severity,
                                                    str(expected.get("severity", ""))),
                expected_band=str(expected.get("penalty_band", "")),
                predicted_band=assessment.penalty.band,
                band_within_1=M.within_band(assessment.penalty.band, str(expected.get("penalty_band", ""))),
                citation_validity=assessment.citation_validity(),
                superseded_citations=assessment.cites_superseded(),
                review_flag_expected=bool(expected.get("must_flag_for_review", False)),
                review_flag_predicted=bool(assessment.requires_human_review),
                latency_ms=assessment.latency_ms,
                cost_usd=float(assessment.usage.get("cost_usd", 0.0) or 0.0),
                notes=str(expected.get("notes", "")),
            )
        )
    return results


def aggregate(rows: Sequence[EvalCaseResult], *, k_list: Sequence[int] = (1, 3, 5, 10)) -> dict[str, Any]:
    if not rows:
        return {}
    metrics: dict[str, Any] = {
        "cases": len(rows),
        "mrr": M.mean([r.mrr for r in rows]),
        "clause_precision": M.mean([r.clause_precision for r in rows]),
        "clause_recall": M.mean([r.clause_recall for r in rows]),
        "clause_f1": M.mean([r.clause_f1 for r in rows]),
        "citation_validity": M.mean([r.citation_validity for r in rows if r.cited_clauses or r.expected_verdict]),
        "verdict_accuracy": M.mean([1.0 if r.verdict_correct else 0.0 for r in rows]),
        "severity_within_1": M.mean([1.0 if r.severity_within_1 else 0.0 for r in rows]),
        "band_within_1": M.mean([1.0 if r.band_within_1 else 0.0 for r in rows]),
        "review_flag_accuracy": M.mean([
            1.0 if r.review_flag_expected == r.review_flag_predicted else 0.0 for r in rows
        ]),
        "superseded_citations": int(sum(len(r.superseded_citations) for r in rows)),
        "false_positive_cases": sum(
            1 for r in rows if r.expected_verdict != "violation" and r.predicted_verdict == "violation"
        ),
        "missed_cases": sum(
            1 for r in rows if r.expected_verdict == "violation" and r.predicted_verdict != "violation"
        ),
        "latency_ms_p50": M.pctl([r.latency_ms for r in rows], 0.5),
        "latency_ms_p95": M.pctl([r.latency_ms for r in rows], 0.95),
        "cost_usd_total": round(sum(r.cost_usd for r in rows), 6),
    }
    for k in k_list:
        metrics[f"recall_at_{k}"] = M.mean([r.recall_at_k.get(f"recall_at_{k}", 0.0) for r in rows])
        metrics[f"core_recall_at_{k}"] = M.mean([r.core_recall_at_k.get(f"recall_at_{k}", 0.0) for r in rows])
        metrics[f"precision_at_{k}"] = M.mean([r.precision_at_k.get(f"precision_at_{k}", 0.0) for r in rows])
        metrics[f"ndcg_at_{k}"] = M.mean([r.ndcg_at_k.get(f"ndcg_at_{k}", 0.0) for r in rows])
    return metrics


#: metrics where a smaller number is better, so the gate must use "<=" not ">="
LOWER_IS_BETTER = {"superseded_citations", "false_positive_cases", "missed_cases", "ungrounded_citations"}

#: metrics a retrieval-only pass can honestly produce. End-to-end metrics are excluded on purpose:
#: gating a retrieval run on "verdict_accuracy" (which it never computes) would report a
#: measurement as a failure, and people who see fake failures stop trusting real ones.
RETRIEVAL_METRICS = {
    "cases", "mrr", "latency_ms_p50", "latency_ms_p95", "cost_usd_total", "superseded_citations",
}


def measured_names(mode: str, k_list: Sequence[int]) -> set[str]:
    names = set(RETRIEVAL_METRICS)
    for k in k_list:
        names |= {f"recall_at_{k}", f"core_recall_at_{k}", f"precision_at_{k}", f"ndcg_at_{k}"}
    if mode != "retrieval":
        names |= {
            "clause_precision", "clause_recall", "clause_f1", "citation_validity", "verdict_accuracy",
            "severity_within_1", "band_within_1", "review_flag_accuracy", "false_positive_cases",
            "missed_cases",
        }
    return names


def _canonical(name: str) -> str:
    """Accept ``recall@5`` in config, compare on ``recall_at_5`` — one metric namespace."""
    return name.replace("@", "_at_").strip()


def gate(
    metrics: dict[str, Any],
    acceptance: dict[str, float],
    *,
    only: set[str] | None = None,
) -> dict[str, Any]:
    """Compare measured numbers against the thresholds written down in config. No judgement calls.

    Anything not measured by this mode is reported as ``skipped`` rather than as a zero: a
    retrieval-only run has no verdict, and "no verdict" is not a failed verdict.
    """
    checks: dict[str, Any] = {}
    passed = True
    for raw_name, threshold in (acceptance or {}).items():
        name = _canonical(raw_name)
        required = float(threshold)
        if only is not None and name not in only:
            checks[name] = {"actual": None, "required": required, "pass": True, "skipped": True}
            continue
        actual = float(metrics.get(name, 0.0) or 0.0)
        ok = actual <= required if name in LOWER_IS_BETTER else actual >= required
        checks[name] = {"actual": actual, "required": required, "pass": ok,
                        "direction": "max" if name in LOWER_IS_BETTER else "min"}
        passed = passed and ok
    failed = [
        # A min-threshold failure means the actual landed *below* it; a max-ceiling failure means it
        # landed above. Printing the wrong arrow here once made a passing-looking line read like a
        # disaster ("clause_f1 0.51>0.65"), so the symbol is derived from the direction, not typed.
        f"{name} {check['actual']:.2f}{'<' if check['direction'] == 'min' else '>'}"
        f"{check['required']:.2f}"
        for name, check in checks.items()
        if not check["pass"]
    ]
    return {"pass": passed, "checks": checks,
            "summary": "PASS" if passed else "FAIL — " + ", ".join(failed)}


def summarise_report(report: EvalReport) -> str:
    """Human-readable run summary. Retrieval-only runs do not print judgement metrics they never
    measured — a blank column invites the reader to score it as a failure."""
    metrics = report.metrics
    if not metrics:
        return "no cases evaluated"
    cfg = report.config
    end_to_end = str(cfg.get("mode", "workflow")) != "retrieval"
    rows = [
        f"label={report.label} mode={cfg.get('mode')} cases={metrics['cases']} "
        f"embed={cfg.get('embed_model')} k_final={cfg.get('k_final')} fusion={cfg.get('fusion')} "
        f"rerank={cfg.get('rerank')} filters={cfg.get('filters')} rule_prior={cfg.get('rule_prior')}",
        f"  recall@1/3/5/8  = {metrics.get('recall_at_1', 0):.2f}/{metrics.get('recall_at_3', 0):.2f}/"
        f"{metrics.get('recall_at_5', 0):.2f}/{metrics.get('recall_at_8', 0):.2f}   "
        f"must-find@5/8 = {metrics.get('core_recall_at_5', 0):.2f}/"
        f"{metrics.get('core_recall_at_8', 0):.2f}",
        f"  mrr={metrics['mrr']:.3f}  nDCG@5={metrics.get('ndcg_at_5', 0):.3f}  "
        f"p@5={metrics.get('precision_at_5', 0):.2f}  "
        f"latency p50={metrics['latency_ms_p50']:.0f}ms p95={metrics['latency_ms_p95']:.0f}ms "
        f"cost=${metrics['cost_usd_total']:.4f}",
    ]
    if end_to_end:
        rows += [
            f"  clause P/R/F1 = {metrics['clause_precision']:.2f}/{metrics['clause_recall']:.2f}/"
            f"{metrics['clause_f1']:.2f}  citation_validity={metrics['citation_validity']:.2f}",
            f"  verdict_acc={metrics['verdict_accuracy']:.2f}  "
            f"severity_within_1={metrics['severity_within_1']:.2f}  "
            f"band_within_1={metrics['band_within_1']:.2f}  "
            f"review_flag_acc={metrics['review_flag_accuracy']:.2f}",
            f"  false_positives={metrics['false_positive_cases']} missed={metrics['missed_cases']} "
            f"superseded_citations={metrics['superseded_citations']}",
        ]
    if report.gate:
        rows.append(f"  gate: {report.gate.get('summary')}")
    return "\n".join(rows)


def render_table(rows: Sequence[EvalCaseResult]) -> str:
    """One row per eval case: what was measured, and specifically what was missed.

    Retrieval-only runs get a retrieval table. Showing blank "sev/band/rev" columns for a run that
    never judged anything invites the reader to conclude the system failed, when the honest
    statement is that the number was not measured.
    """
    if not any(row.predicted_verdict for row in rows):
        header = (f"{'eval':<14}{'gold':<34}{'R@1':>6}{'R@3':>6}{'R@5':>6}{'R@10':>6}{'coreR@5':>9}"
                  f"{'MRR':>7}{'nDCG@5':>8}  retrieved-but-not-gold")
        lines = [header, "-" * len(header)]
        for row in rows:
            extras = ", ".join(sorted(set(row.retrieved_clauses[:5]) - set(row.gold_clauses)))[:38]
            lines.append(
                f"{row.eval_id:<14}{', '.join(row.gold_clauses)[:33]:<34}"
                f"{row.recall_at_k.get('recall_at_1', 0):>6.2f}{row.recall_at_k.get('recall_at_3', 0):>6.2f}"
                f"{row.recall_at_k.get('recall_at_5', 0):>6.2f}{row.recall_at_k.get('recall_at_10', 0):>6.2f}"
                f"{row.core_recall_at_k.get('recall_at_5', 0):>9.2f}"
                f"{row.mrr:>7.3f}{row.ndcg_at_k.get('ndcg_at_5', 0):>8.3f}  {extras}"
            )
        return "\n".join(lines)

    header = (f"{'eval':<14}{'verdict(exp/got)':<26}{'R@5':>6}{'F1':>6}{'cit':>6}"
              f"{'sev':>6}{'band':>7}{'rev':>6}  gold-missing")
    lines = [header, "-" * len(header)]
    for row in rows:
        verdict = f"{row.expected_verdict}/{row.predicted_verdict}"
        missing = ", ".join(sorted(set(row.gold_clauses) - set(row.cited_clauses)))[:34]
        lines.append(
            f"{row.eval_id:<14}{verdict:<26}"
            f"{row.recall_at_k.get('recall_at_5', 0):>6.2f}{row.clause_f1:>6.2f}"
            f"{row.citation_validity:>6.2f}"
            f"{('ok' if row.severity_within_1 else 'X'):>6}"
            f"{('ok' if row.band_within_1 else 'X'):>7}"
            f"{('ok' if row.review_flag_expected == row.review_flag_predicted else 'X'):>6}"
            f"  {missing}"
        )
    return "\n".join(lines)


def run_eval(
    runtime: Any,
    *,
    mode: str = "retrieval",
    limit: int | None = None,
    label: str | None = None,
    rerank: bool = True,
    filters_on: bool = True,
    rule_prior: bool = True,
    multi_query: bool | None = None,
) -> EvalReport:
    from ..agents.agent import ComplianceAgent
    from ..workflow.assessment import run_assessment

    config = runtime.config
    examples = load_eval_examples(config.eval_set_path)
    if limit:
        examples = examples[:limit]
    check_no_leakage(runtime, examples)
    k_list = tuple(int(k) for k in config.get("eval.k_list", [1, 3, 5, 10]))
    multi = bool(config.get("retrieval.multi_query", True)) if multi_query is None else multi_query
    started = datetime.now(timezone.utc)

    if mode == "retrieval":
        rows = evaluate_retrieval(runtime, examples, k_list=k_list, rerank=rerank,
                                  filters_on=filters_on, rule_prior=rule_prior, multi_query=multi)
    else:
        assessments = []
        for example in examples:
            if mode == "agent":
                assessments.append(ComplianceAgent(runtime).run(example.case))
            else:
                assessments.append(run_assessment(runtime, example.case))
        rows = score_assessments(runtime, examples, assessments, k_list=k_list)

    report = EvalReport(
        label=label or f"{mode}-{started.strftime('%Y%m%dT%H%M%SZ')}",
        created=started.isoformat(timespec="seconds"),
        config={
            "mode": mode,
            "provider": runtime.llm.provider,
            "model": runtime.llm.model,
            "embed_model": getattr(runtime.embedder, "name", "?"),
            "chunking": config.get("chunking.strategy"),
            "k_final": config.get("retrieval.k_final"),
            "fusion": config.get("retrieval.fusion"),
            "rerank": "heuristic" if rerank else "off",
            "filters": "on" if filters_on else "off",
            "rule_prior": rule_prior,
            "fingerprint": runtime.store.meta_get("fingerprint"),
        },
        cases=rows,
        metrics=aggregate(rows, k_list=k_list),
    )
    report.gate = gate(report.metrics, config.section("eval.acceptance"),
                       only=measured_names(mode, k_list))
    log.info("eval complete label=%s gate=%s", report.label, report.gate.get("summary"))
    return report


def run_ablations(runtime: Any, *, names: Sequence[str] | None = None, limit: int | None = None) -> list[EvalReport]:
    """One knob at a time, same eval set, same index."""
    wanted = list(names or ABLATIONS)
    unknown = [name for name in wanted if name not in ABLATIONS]
    if unknown:
        raise ValueError(f"unknown ablation(s) {unknown}; available: {sorted(ABLATIONS)}")
    reports: list[EvalReport] = []
    for name in wanted:
        log.info("ablation start label=%s (%s)", name, ABLATIONS[name])
        kwargs: dict[str, Any] = {"label": name, "mode": "retrieval", "limit": limit}
        if name == "bm25_only":
            reports.append(_run_with_dense_disabled(runtime, label=name, limit=limit))
            continue
        if name == "dense_only":
            reports.append(_run_with_sparse_disabled(runtime, label=name, limit=limit))
            continue
        if name == "hybrid_no_rerank":
            kwargs["rerank"] = False
        elif name == "hybrid_no_filters":
            kwargs["filters_on"] = False
        elif name == "hybrid_no_rule_prior":
            kwargs["rule_prior"] = False
        elif name == "single_query":
            kwargs["multi_query"] = False
        reports.append(run_eval(runtime, **kwargs))
    return reports


def _run_with_dense_disabled(runtime: Any, *, label: str, limit: int | None) -> EvalReport:
    original = runtime.retriever._dense
    runtime.retriever._dense = _NullDense()
    try:
        return run_eval(runtime, label=label, mode="retrieval", limit=limit)
    finally:
        runtime.retriever._dense = original


def _run_with_sparse_disabled(runtime: Any, *, label: str, limit: int | None) -> EvalReport:
    original = runtime.retriever._sparse
    runtime.retriever._sparse = _NullSparse()
    try:
        return run_eval(runtime, label=label, mode="retrieval", limit=limit)
    finally:
        runtime.retriever._sparse = original


class _NullDense:
    matrix = None

    def search(self, *a: Any, **k: Any) -> list[tuple[int, float]]:
        return []


class _NullSparse:
    def search_tokens(self, *a: Any, **k: Any) -> list[tuple[int, float]]:
        return []


def write_report(config: Any, report: EvalReport) -> dict[str, str]:
    import json

    out_dir: Path = config.report_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_label = report.label.replace("/", "_").replace(" ", "_")
    json_path = out_dir / f"eval_{safe_label}_{stamp}.json"
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2, default=str), encoding="utf-8")
    markdown = out_dir / f"eval_{safe_label}_{stamp}.md"
    markdown.write_text(
        "\n".join(
            [
                f"# Eval report — {report.label}",
                "",
                f"generated {report.created} | mode `{report.config.get('mode')}` | "
                f"provider `{report.config.get('provider')}` | embed `{report.config.get('embed_model')}` | "
                f"chunking `{report.config.get('chunking')}`",
                "",
                "```",
                summarise_report(report),
                "```",
                "",
                "## Per case",
                "",
                "```",
                render_table(report.cases),
                "```",
                "",
                "## Expected reasoning for the cases that matter",
                "",
            ]
            + [f"- **{row.eval_id}** — {row.notes}" for row in report.cases if row.notes]
            + ["", "## Gate", "", "```json", json.dumps(report.gate, indent=2), "```"]
        ),
        encoding="utf-8",
    )
    return {"json": str(json_path), "markdown": str(markdown)}


def compare_reports(reports: Sequence[EvalReport]) -> str:
    """Side-by-side ablation table — the single most persuasive artefact in this repo."""
    header = (f"{'label':<22}{'R@1':>7}{'R@5':>7}{'R@8':>7}{'coreR@5':>9}{'coreR@8':>9}"
              f"{'MRR':>7}{'nDCG@5':>8}{'P@5':>7}{'ms':>7}")
    lines = [header, "-" * len(header)]
    for report in reports:
        m = report.metrics
        lines.append(
            f"{report.label[:21]:<22}"
            f"{m.get('recall_at_1', 0):>7.3f}{m.get('recall_at_5', 0):>7.3f}{m.get('recall_at_8', 0):>7.3f}"
            f"{m.get('core_recall_at_5', 0):>9.3f}{m.get('core_recall_at_8', 0):>9.3f}"
            f"{m.get('mrr', 0):>7.3f}{m.get('ndcg_at_5', 0):>8.3f}{m.get('precision_at_5', 0):>7.3f}"
            f"{m.get('latency_ms_p50', 0):>7.0f}"
        )
    return "\n".join(lines)
