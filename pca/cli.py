"""``python -m pca`` — the command-line surface of the lab.

Every command exists to answer a question you will be asked in a design review:

    index      "what is in the corpus and how was it chunked?"
    inspect    "is the index fresh, and with what model?"
    clauses    "what does the policy actually say?"
    search     "why did retrieval pick these clauses?" (explainable, per-hit reasons)
    retrieve   "what bundle does the model actually see for this case?"
    facts      "which facts were available, and which thresholds could not be tested?"
    assess     "assess this case end to end" (workflow or agent)
    eval       "measure it, ablate it, and apply the acceptance gate"
    history    "what did we decide last week, and with which prompt version?"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import PROJECT_ROOT, RUNTIME_OVERRIDES, Config, load_config, parse_assignments
from .ingest.chunkers import CHUNK_STRATEGIES
from .ingest.loaders import load_case_file, load_intake_cases
from .logging_setup import get_logger, setup_logging
from .rag.pipeline import build_runtime, index_corpus, open_store
from .text_utils import normalise_clause_ref

log = get_logger("pca.cli")


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - older/odd streams
            pass


def _opt(args: argparse.Namespace, name: str, default: Any = None) -> Any:
    """Read an optional flag without requiring it to exist.

    The `cmd_*` functions are called by `cmd_demo` with hand-built Namespaces; `args.new_flag` there
    is an AttributeError in a code path nobody exercises until a learner runs the demo.
    """
    return getattr(args, name, default)


# --------------------------------------------------------------------- commands
def cmd_index(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    stats = index_corpus(
        config,
        strategy=args.strategy,
        rebuild=args.rebuild,
        include_cases=not args.no_cases,
    )
    print(json.dumps(stats, indent=2, default=str))
    print(f"\nindex: {open_store(config).path}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with open_store(config) as store:
        store.require_corpus()
        stats = store.stats()
        print("== corpus ==")
        for row in store.policy_summary():
            print(
                f"  {row['policy_id']:<14} v{row['version']:<6} {row['status']:<11} "
                f"{row['clauses']:>3} clauses  ~{int(row['tokens'] or 0):>5} tokens"
            )
        print()
        print("== index ==")
        print(f"  chunks          {stats['chunks']}")
        print(f"  est. tokens     {stats['estimated_tokens']:,}")
        print(f"  avg chunk chars {stats['avg_chunk_chars']}")
        print(f"  precedent cases {stats['cases']}")
        print(f"  strategy        {stats['last_build'].get('strategy')}")
        print(f"  embed model     {stats['last_build'].get('embed_model')}")
        print(f"  built           {stats['last_build'].get('at')} "
              f"({stats['last_build'].get('build_seconds')}s)")
        print(f"  fingerprint     {stats['fingerprint']}")
        print(f"  db              {stats['db_path']}")
        print(f"  embed cache     {stats['embed_cache'] or 'n/a (local embedder)'}")
        counts = store.conn.execute(
            "SELECT status, binding, COUNT(*) n FROM chunks GROUP BY status, binding"
        ).fetchall()
        print("\n== chunk classes ==")
        for row in counts:
            print(f"  status={row['status']:<11} binding={bool(row['binding'])!s:<6} chunks={row['n']}")
    return 0


def cmd_clauses(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with build_runtime(config) as rt:
        chunks = rt.retriever.all_clauses(args.policy)
        if args.clause:
            chunk = rt.retriever.get_by_clause(args.clause)
            if chunk is None:
                print(f"clause {args.clause} not found")
                return 2
            print(chunk.citation)
            print("-" * len(chunk.citation))
            print(chunk.plain_text())
            return 0
        current = ""
        for chunk in chunks:
            if chunk.policy_id != current:
                current = chunk.policy_id
                print(f"\n{chunk.policy_title} ({chunk.policy_id} v{chunk.version}, {chunk.status})")
            flag = "" if (chunk.is_active and not chunk.is_guidance) else "  <- not binding/current"
            print(f"  {chunk.clause_no:<10} {chunk.severity_class or '-':<9} "
                  f"{chunk.clause_title[:66]}{flag}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with build_runtime(config) as rt:
        filters = rt.retriever.filters_for_case(
            type("S", (), {"jurisdiction": args.jurisdiction or "", "product": args.product or ""})()
        )
        if args.include_superseded:
            filters.statuses = ["active", "superseded"]
        context = rt.retriever.retrieve(
            rt.retriever.build_query(args.query),
            filters=filters,
            k_final=args.k,
            rerank=not args.no_rerank,
        )
        print(rt.retriever.explain(context))
        if args.verbose:
            for hit in context.hits:
                print("\n" + "=" * 100)
                print(hit.chunk.citation)
                print(hit.chunk.plain_text())
        print(f"\ntimings: {context.timings_ms} | filtered out: {len(context.dropped_superseded)}")
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    case = load_case_file(Path(args.case))
    with build_runtime(config) as rt:
        facts = rt.fact_extractor.extract(case)
        checks = rt.rule_engine.evaluate(facts)
        boost = {c.clause.upper(): 2.0 + float(c.weight) for c in checks if c.fired}
        for clause in rt.rule_engine.clauses_requiring_facts(facts.present_keys()):
            boost.setdefault(clause.upper(), 0.9)
        context = rt.retriever.retrieve_for_case(case, boost=boost, k_final=args.k)
        print(rt.retriever.explain(context))
        print("\n== rule prior used for ranking ==")
        for clause, weight in sorted(boost.items(), key=lambda kv: -kv[1]):
            print(f"  {clause:<10} +{weight:.1f}")
        print("\n== fired rules ==")
        for check in [c for c in checks if c.fired]:
            print(f"  {check.rule_id:<10} {check.clause:<10} {check.severity:<9} {check.rationale}")
        print("\n== bundle the model would see ==")
        print(context.as_markdown(max_chars=args.bundle_chars))
    return 0


def cmd_facts(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    case = load_case_file(Path(args.case))
    with build_runtime(config) as rt:
        facts = rt.fact_extractor.extract(case)
        checks = rt.rule_engine.evaluate(facts)
        print(facts.markdown_table())
        print()
        if facts.warnings:
            print("warnings:")
            for warning in facts.warnings:
                print(f"  ! {warning}")
        print(f"\nuntestable thresholds (facts unavailable): "
              f"{sorted({c.fact for c in checks if 'fact_unavailable' in c.detail and c.fact})}")
        print("\nfired control checks:")
        for check in [c for c in checks if c.fired]:
            print(f"  {check.rule_id:<10} {check.clause:<10} {check.severity:<9} {check.detail}")
        print("\nnot fired:")
        for check in [c for c in checks if not c.fired and "fact_unavailable" not in c.detail][:12]:
            print(f"  {check.rule_id:<10} {check.clause:<10} {check.detail}")
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    """Print both orchestration surfaces: the workflow DAG and the agent's tool allow-list.

    Exists because these two structures are the thing a reader is choosing between, and because a
    `python -c` one-liner with nested quotes is a bad way to ask a question in a teaching repo.
    """
    config = load_config(args.config)
    with build_runtime(config) as rt:
        from .workflow.assessment import build_workflow

        workflow = build_workflow(rt)
        print(f"workflow '{workflow.name}' — max_workers={workflow.max_workers}, "
              f"inputs={list(workflow.inputs)}")
        for index, wave in enumerate(workflow.order()):
            print(f"  wave {index}: {', '.join(wave)}")
        print()
        print(f"{'step':<21}{'phase':<11}{'budget_s':>10}  {'attempts':>8}  {'opt':<4}requires")
        print("-" * 100)
        for step in workflow.steps:
            print(f"{step.name:<21}{step.phase:<11}{step.timeout_seconds:>10.2f}  "
                  f"{step.retries.max_attempts:>8}  {'yes' if step.optional else '':<4}"
                  f"{','.join(step.requires)}")
            print(f"{'':<21}{'':<11}{'':>10}  {'':>8}  {'':<4}produces {','.join(step.produces)}")

        from .agents.tools import ToolRegistry

        case = load_intake_cases(config.intake_dir)[0]
        registry = ToolRegistry(rt, case)
        specs = registry.specs()
        allow_listed = [str(name) for name in config.section("agent").get("tools", [])]
        missing = sorted({spec.name for spec in specs} - set(allow_listed))
        ghost = sorted(set(allow_listed) - {spec.name for spec in specs})
        print(f"\nagent tools — {len(specs)} registered, {len(allow_listed)} allow-listed in config: agent.tools")
        for spec in sorted(specs, key=lambda s: s.name):
            print(f"  {spec.name:<26}{(spec.description or '')[:92]}")
        if missing or ghost:
            print(f"  drift: registered but not allow-listed={missing or '-'}; "
                  f"allow-listed but not registered={ghost or '-'}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with build_runtime(config) as rt:
        context = rt.retriever.retrieve(
            rt.retriever.build_query(args.question), k_final=args.k,
            filters=rt.retriever.filters_for_case(
                type("S", (), {"jurisdiction": args.jurisdiction or "", "product": args.product or ""})()
            ),
        )
        print(rt.retriever.explain(context))
        answer, usage = rt.generator.answer(args.question, context)
        print("\n" + "=" * 100)
        print(answer)
        print(f"\n[{rt.llm.provider}/{rt.llm.model}] {usage.as_dict()}")
    return 0


def cmd_assess(args: argparse.Namespace) -> int:
    # Optional flags are read through `_opt` because this function is also called programmatically by
    # `cmd_demo`, which builds a partial Namespace. Requiring every flag to exist turned the demo into
    # an AttributeError as soon as a flag was added to the parser — a bug that only appears at runtime.
    if _opt(args, "resume") and not _opt(args, "run_id"):
        print("error: --resume needs the --run-id of the run you are continuing", file=sys.stderr)
        return 2
    if _opt(args, "resume") and _opt(args, "mode", "workflow") == "agent":
        print("error: --resume applies to --mode workflow; an agent run is bounded by budgets and "
              "re-run in full, not resumed", file=sys.stderr)
        return 2
    config = load_config(args.config)
    case = load_case_file(Path(args.case))
    with build_runtime(config, llm_provider=_opt(args, "provider")) as rt:
        if _opt(args, "mode", "workflow") == "agent":
            from .agents.agent import ComplianceAgent

            assessment = ComplianceAgent(rt).run(case, show_trace=bool(_opt(args, "trace")))
        else:
            from .workflow.assessment import run_assessment

            assessment = run_assessment(rt, case, show_trace=bool(_opt(args, "trace")),
                                        run_id=_opt(args, "run_id"), resume=bool(_opt(args, "resume")))

        if _opt(args, "json"):
            print(json.dumps(assessment.to_payload(), indent=2, default=str))
            return 0
        from .workflow.assessment import summarise

        print(summarise(assessment))
        print(f"\nartifacts: {json.dumps(assessment.usage.get('artifacts', {}), indent=2)}")
        if _opt(args, "report"):
            markdown = Path(assessment.usage["artifacts"]["markdown"]).read_text(encoding="utf-8")
            print("\n" + markdown)
    return 0


def cmd_batch_assess(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cases = load_intake_cases(Path(args.directory) if args.directory else config.intake_dir)
    if not cases:
        print("no intake cases found")
        return 2
    print(f"{len(cases)} case(s) queued")
    with build_runtime(config, llm_provider=args.provider) as rt:
        from .agents.agent import ComplianceAgent
        from .workflow.assessment import run_assessment, summarise

        runner = ComplianceAgent(rt).run if args.mode == "agent" else (
            lambda case: run_assessment(rt, case)
        )
        for case in cases:
            print()
            try:
                print(summarise(runner(case)))
            except Exception as exc:  # noqa: BLE001 - one bad case must not stop the batch
                log.exception("case %s failed", case.case_id)
                print(f"case {case.case_id}: FAILED {type(exc).__name__}: {exc}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .eval.runner import compare_reports, run_ablations, run_eval, summarise_report, write_report

    config = load_config(args.config)
    with build_runtime(config, llm_provider=args.provider) as rt:
        if args.ablations:
            reports = run_ablations(rt, names=args.ablations.split(",") if args.ablations != "all" else None,
                                    limit=args.limit)
            print()
            print(compare_reports(reports))
            for report in reports:
                write_report(config, report)
            print("\nread this as: which components are load-bearing, and which are decoration.")
            return 0
        report = run_eval(rt, mode=args.mode, limit=args.limit, label=args.label)
        from .eval.runner import render_table

        print(summarise_report(report))
        print()
        print(render_table(report.cases))
        paths = write_report(config, report)
        print(f"\nreport: {paths['markdown']}")
        return 0 if report.gate.get("pass") else 1


def cmd_history(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with open_store(config) as store:
        rows = store.recent_assessments(args.limit)
        if not rows:
            print("no assessments recorded yet — run `python -m pca assess ...`")
            return 0
        print(f"{'created':<21}{'case':<18}{'mode':<10}{'verdict':<14}{'sev':<10}{'band':<10}{'rev':>5}  "
              f"{'ms':>7} {'usd':>7}")
        for row in rows:
            print(f"{str(row['created'])[:19]:<21}{str(row['case_id']):<18}{str(row['mode']):<10}"
                  f"{str(row['verdict']):<14}{str(row['severity']):<10}{str(row['band']):<10}"
                  f"{str(bool(row['human_review'])):>5}  {(row['latency_ms'] or 0):>7.0f} "
                  f"{(row['cost_usd'] or 0):>7.4f}")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(config.describe())
    if args.verbose:
        print(config.to_json())
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Everything at once, in the order a reviewer would ask for it."""
    config = load_config(args.config)
    section("1. build the index")
    stats = index_corpus(config, rebuild=True)
    print(f"   {stats['documents']} docs -> {stats['chunks']} chunks ({stats['strategy']}), "
          f"{stats['cases']} precedent cases, {stats['build_seconds']}s")

    section("2. corpus")
    rc = cmd_inspect(argparse.Namespace(config=args.config))
    if rc:
        return rc

    section("3. retrieval, explained")
    rc = cmd_search(argparse.Namespace(
        config=args.config,
        query="claim acknowledged nine business days after receipt and paid 47 days after approval",
        k=5, no_rerank=False, include_superseded=False, jurisdiction="SG", product="travel", verbose=False,
    ))
    if rc:
        return rc

    section("4. facts and deterministic checks for an open case")
    intake = sorted(config.intake_dir.glob("*.json"))
    if intake:
        rc = cmd_facts(argparse.Namespace(config=args.config, case=str(intake[0])))
        if rc:
            return rc

    section("5. full assessment (workflow)")
    if intake:
        rc = cmd_assess(argparse.Namespace(config=args.config, case=str(intake[0]), mode="workflow",
                                           provider=None, trace=True, json=False, report=False))
        if rc:
            return rc

    section("6. same case through the agent loop")
    if intake:
        rc = cmd_assess(argparse.Namespace(config=args.config, case=str(intake[0]), mode="agent",
                                           provider=None, trace=True, json=False, report=False))
        if rc:
            return rc

    section("7. retrieval ablations")
    rc = cmd_eval(argparse.Namespace(config=args.config, ablations="all", mode="retrieval",
                                     limit=None, label=None, provider=None))
    if rc not in (0, 1):
        return rc

    section("8. end-to-end eval against the golden set")
    rc = cmd_eval(argparse.Namespace(config=args.config, ablations=None, mode=args.mode,
                                     limit=None, label="demo", provider=None))
    section("done")
    print("next: docs/02-lab-rag.md — break one of these numbers on purpose and fix it properly.")
    return 0 if rc in (0, 1) else rc


def section(title: str) -> None:
    print()
    print("=" * 100)
    print(title.upper())
    print("=" * 100)


# --------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pca",
        description="Policy Compliance Agent — hands-on lab for RAG, workflows and agents (CCAR-P).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=None, help="path to settings.yaml")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY=VALUE",
        help="override one config key for this run, e.g. --set llm.mock.overclaim=true "
             "(repeatable). Types are inferred the way YAML would read them.",
    )
    parser.add_argument("--version", action="version", version=f"pca {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="chunk + embed + persist the corpus")
    p.add_argument("--rebuild", action="store_true", help="drop existing chunks first")
    p.add_argument("--strategy", choices=CHUNK_STRATEGIES, default=None)
    p.add_argument("--no-cases", action="store_true", help="skip indexing precedent cases")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("inspect", help="index and corpus statistics")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("clauses", help="list or print policy clauses")
    p.add_argument("--policy", default=None)
    p.add_argument("--clause", default=None)
    p.set_defaults(func=cmd_clauses)

    p = sub.add_parser("search", help="hybrid retrieval with per-hit explanation")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--jurisdiction", default=None)
    p.add_argument("--product", default=None)
    p.add_argument("--include-superseded", action="store_true")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true", help="print full clause text")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("retrieve", help="show the retrieval bundle for a case file")
    p.add_argument("case")
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--bundle-chars", type=int, default=6000)
    p.set_defaults(func=cmd_retrieve)

    p = sub.add_parser("facts", help="fact normalisation + deterministic control checks")
    p.add_argument("case")
    p.set_defaults(func=cmd_facts)

    p = sub.add_parser("graph", help="print the workflow DAG and the agent tool allow-list")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("ask", help="grounded question answering over the policy corpus")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--jurisdiction", default=None)
    p.add_argument("--product", default=None)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("assess", help="assess one case end to end")
    p.add_argument("case")
    p.add_argument("--mode", choices=["workflow", "agent"], default="workflow")
    p.add_argument("--provider", default=None, help="override llm.provider (mock|anthropic|openai)")
    p.add_argument("--trace", action="store_true", help="print step/agent trace")
    # Resume is a workflow-only capability (an agent's equivalent is its trace plus the budgets), and it
    # is meaningless without the id it is resuming: expose both and refuse the combination that cannot
    # work, rather than silently starting a fresh run and calling it a resume.
    p.add_argument("--run-id", default=None, help="fix the run id (checkpoint is written under it)")
    p.add_argument("--resume", action="store_true",
                   help="workflow mode: skip steps already completed under --run-id")
    p.add_argument("--json", action="store_true", help="emit the full artefact as JSON")
    p.add_argument("--report", action="store_true", help="print the rendered markdown report")
    p.set_defaults(func=cmd_assess)

    p = sub.add_parser("batch-assess", help="assess every case in the intake directory")
    p.add_argument("directory", nargs="?", default=None)
    p.add_argument("--mode", choices=["workflow", "agent"], default="workflow")
    p.add_argument("--provider", default=None)
    p.set_defaults(func=cmd_batch_assess)

    p = sub.add_parser("eval", help="measure retrieval/judgement, run ablations, apply the gate")
    p.add_argument("--mode", choices=["retrieval", "workflow", "agent"], default="retrieval")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--label", default=None)
    # nargs+"const" so a bare `--ablations` means "all of them": the flag exists to be typed in a
    # hurry, and a usage error from the flag that tells you why your design is wrong is a bad tax.
    p.add_argument("--ablations", nargs="?", const="all", default=None,
                   help="ablation names, comma separated, or 'all' (default: all). "
                        "Names live in eval.ablations in config/settings.yaml")
    p.add_argument("--provider", default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("history", help="recent assessments from the audit trail")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("config", help="effective configuration")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("demo", help="index -> search -> facts -> assess -> agent -> ablations -> eval")
    p.add_argument("--mode", choices=["workflow", "agent"], default="workflow")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    # Set before any subcommand calls load_config(): every command builds its own Config, and this
    # is the single place that knows what the user asked for on the command line.
    RUNTIME_OVERRIDES.update(parse_assignments(args.overrides or []))
    config = load_config(getattr(args, "config", None))
    if args.overrides:
        print("config overrides: " + ", ".join(f"{k}={v!r}" for k, v in RUNTIME_OVERRIDES.items()))
    setup_logging(config.get("logging.level", "INFO"))
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - one clean message beats a stack dump for users
        if config.get("logging.level", "INFO") == "DEBUG":
            raise
        print(f"\nerror: {type(exc).__name__}: {exc}", file=sys.stderr)
        hint = _hint_for(exc)
        if hint:
            print(f"hint: {hint}", file=sys.stderr)
        log.debug("traceback", exc_info=True)
        return 1


def _hint_for(exc: Exception) -> str:
    message = str(exc).lower()
    if "index is empty" in message or "stale" in message:
        return "run `python -m pca index --rebuild`"
    if "no config file" in message or "settings.yaml" in message:
        return f"expected config at {PROJECT_ROOT / 'config' / 'settings.yaml'}"
    if "anthropic_api_key" in message or "openai_api_key" in message:
        return "set the key in .env, or use --provider mock to run offline"
    if "eval case" in message and "index" in message:
        return "eval cases must not be indexed; rebuild with only data/raw/cases"
    return ""


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
