"""The agent's toolbox, and the sandbox it runs inside.

Design rules that make an agent safe enough to run unattended:

* **Allow-list, not deny-list.** ``agent.tools`` in config names what exists. A tool that is not
  listed has no handler and cannot be called even if the model invents its name.
* **Read-mostly.** Nine of the ten tools are pure reads over the corpus and the case file. The one
  side effect is raising a review flag, which cannot harm a customer. The moment you add a tool
  that *acts* (pay, cancel, notify), it needs approval semantics — that is a design change, not a
  config change.
* **Validated arguments.** Schema check before dispatch, so a malformed call is a tool error the
  model can see and recover from, not a Python traceback in your logs.
* **Everything the agent learns is recorded.** ``clauses_seen``, ``queries``, ``evidence_log``
  survive across calls, which is what makes the final citation check meaningful: "was this clause
  actually retrieved?" becomes an answerable question with a stored answer.
* **Deterministic tools for deterministic work.** Fact normalisation, threshold checks, citation
  grounding and penalty maths are tools the agent *calls*; they are not things it improvises.
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

from ..llm.base import ToolSpec
from ..logging_setup import get_logger
from ..models import CaseRecord, PolicyChunk, RetrievalFilters, RuleCheck, SimilarCase
from ..scoring import aggregate_verdict, compute_penalty, derive_flags
from ..text_utils import normalise_clause_ref, normalise_space, snippet
from ..workflow.guardrails import best_quote, quote_is_grounded

log = get_logger("pca.agent.tools")


class ToolError(RuntimeError):
    pass


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    read_only: bool = True


@dataclass
class AgentMemory:
    """Working memory across tool calls. Explicit state beats an ever-growing transcript."""

    case_id: str
    case: CaseRecord
    facts: Any = None
    rule_checks: list[RuleCheck] = field(default_factory=list)
    clauses_seen: dict[str, PolicyChunk] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)
    precedents: list[SimilarCase] = field(default_factory=list)
    draft_findings: list[dict[str, Any]] = field(default_factory=list)
    citations: dict[str, Any] = field(default_factory=dict)
    penalty: Any = None
    review_reasons: list[str] = field(default_factory=list)
    evidence_log: list[str] = field(default_factory=list)
    #: queries still to run, in order. Populated by the agent from the case's query views, which is
    #: why it is a plan and not the search history: the planner needs to know what it has *not* tried
    #: yet, and `queries` below is what it has already spent. One search per view beats one search
    #: with the whole case pasted in — measured on the golden set, a single blended query is what made
    #: agent-mode retrieval 10 points worse than the workflow's.
    query_plan: list[str] = field(default_factory=list)
    calls: int = 0
    #: set from ``retrieval.k_final`` when the registry is built. A planner hint, so it travels with
    #: the memory rather than being read from config at plan time — and it must not be a literal 6,
    #: or the agent searches with a different bundle size than the workflow does.
    k_final: int = 6

    def used(self) -> set[str]:
        return set(self.evidence_log)

    def state_for_planner(self) -> dict[str, Any]:
        violations = [f for f in self.draft_findings if f.get("verdict") == "violation"]
        # Case-level verdict/severity/confidence come from the same aggregator the workflow's generator
        # uses. When the agent had its own copy, a file whose clauses were all retrieved and cleared
        # read as "indeterminate" and every clean case became a human-review case.
        aggregate = aggregate_verdict(self.draft_findings)
        return {
            "case_id": self.case_id,
            # The raw log, repeats included: the planner consumes a *sequence* of steps, so it has to
            # be able to tell "I searched once" from "I searched twice". A set here would make the
            # second search look like a repeat of the first and get skipped.
            "tools_used": list(self.evidence_log),
            "iterations": self.calls,
            "clauses_considered": sorted(self.clauses_seen),
            "unknown_clauses": sorted(self.citations.get("unknown", [])),
            "facts_extracted": self.facts is not None,
            "rules_run": bool(self.rule_checks),
            "fired_rules": [c.rule_id for c in self.rule_checks if c.fired],
            "citation_validated": bool(self.citations),
            "penalty_computed": self.penalty is not None,
            "allegation_text": self.case.allegation_text[:400],
            "narrative_excerpt": self.case.narrative[:900],
            "jurisdiction": self.case.jurisdiction,
            "product": self.case.product,
            "k_final": self.k_final,
            "search_count": len(self.queries),
            # The planner indexes this by how many searches it has already run, so this is the plan of
            # views to try — not the history of what was searched.
            "queries": list(self.query_plan) or list(self.queries) or [self.case.allegation_text[:220]],
            "draft_findings": self.draft_findings,
            "cited_clauses": sorted({f.get("clause_id", "") for f in violations}),
            **aggregate,
            "summary": "; ".join(sorted({f.get("clause_id", "") for f in violations})) or "no violations drafted",
            "review_reasons": self.review_reasons,
        }


class ToolRegistry:
    """Builds the tools for one case against one runtime, and executes calls defensively."""

    def __init__(self, runtime: Any, case: CaseRecord, *, allowed: list[str] | None = None) -> None:
        self.rt = runtime
        self.config = runtime.config
        self.memory = AgentMemory(
            case_id=case.case_id,
            case=case,
            k_final=int(runtime.config.get("retrieval.k_final", 6)),
        )
        self.allowed = list(allowed or runtime.config.get("agent.tools", []) or [])
        self._tools: dict[str, Tool] = {}
        self._register_all()
        self.available = {name: tool for name, tool in self._tools.items() if name in self.allowed}
        unknown = sorted(set(self.allowed) - set(self._tools))
        if unknown:
            raise ToolError(f"config allows unknown tools: {unknown}")
        self._plan_queries()

    def _plan_queries(self, hints: Sequence[str] = ()) -> list[str]:
        """(Re)build the search plan: one query per view of the case, plus any hints worth searching.

        Rebuilt after the control checks run, which is the point — the first plan can only ask about
        what the customer alleged, while the second can also ask about the controls the engine could
        not test. A plan that cannot change when the evidence changes is a workflow wearing a costume.
        """
        self.memory.query_plan = self.rt.retriever.case_queries(self.memory.case, hints=hints)
        return self.memory.query_plan

    # ------------------------------------------------------------------ spec
    def _register_all(self) -> None:
        """Build every tool the registry knows about.

        The allow-list in ``agent.tools`` decides what the agent may *see*; this table decides what
        *exists*. Keeping them separate is the point: a typo in config raises immediately
        (``config allows unknown tools``) instead of silently shrinking the agent's world, and a new
        capability is one entry here plus one line of config — not a code hunt.

        Parameter schemas are written by hand rather than derived from the handler signatures
        because the signature is not the contract. ``case_id`` appears on several handlers so the
        model can name the case it means, but the registry always answers for the case it was built
        with, so the schema marks it optional and the description says what it is really for.
        """
        definitions: list[Tool] = [
            Tool(
                name="list_policies",
                description="List every policy document in the corpus with id, title, version and status. "
                            "Use once at the start to know what exists before searching it.",
                parameters={"type": "object", "properties": {}, "required": []},
                handler=self.t_list_policies,
            ),
            Tool(
                name="search_policy_clauses",
                description="Hybrid (BM25 + dense) search over clause chunks, filtered to the case's "
                            "jurisdiction and product. Returns clause id, citation, status, severity "
                            "class and the clause text. This is how you find governing clauses.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What conduct or obligation to look for. "
                             "Name the action, not the case: 'late final response letter'."},
                        "jurisdiction": {"type": "string", "description": "Optional override; defaults to "
                             "the case jurisdiction."},
                        "product": {"type": "string", "description": "Optional override."},
                        "policy_ids": {"type": "array", "items": {"type": "string"},
                                       "description": "Restrict to these policy ids."},
                        "top_k": {"type": "integer", "description": "Clauses to return (default 6)."},
                        "include_superseded": {"type": "boolean",
                                               "description": "Set true only to compare versions; a "
                                               "superseded clause cannot support a finding."},
                    },
                    "required": ["query"],
                },
                handler=self.t_search_clauses,
            ),
            Tool(
                name="get_clause",
                description="Fetch one clause by exact clause id (e.g. 'CLM-3.4') with full text, version, "
                            "effective date, binding flag and status. Use it to confirm a clause before "
                            "citing it; a not-found answer is information, not a failure.",
                parameters={
                    "type": "object",
                    "properties": {"clause_id": {"type": "string"}},
                    "required": ["clause_id"],
                },
                handler=self.t_get_clause,
            ),
            Tool(
                name="extract_case_facts",
                description="Extract structured facts (dates, counts, amounts, boolean controls) from the "
                            "case. Every fact carries its source and confidence, and missing facts are "
                            "listed rather than guessed. Run this before judging anything.",
                parameters={
                    "type": "object",
                    "properties": {"case_id": {"type": "string", "description": "The case under "
                             "assessment; defaults to the case this agent was given."}},
                    "required": [],
                },
                handler=self.t_extract_facts,
            ),
            Tool(
                name="check_facts_against_rules",
                description="Run the deterministic control checks over the extracted facts. Returns every "
                            "check with fired / not fired / fact_unavailable and the observed value versus "
                            "the threshold. A fired check is objective evidence; treat it as binding.",
                parameters={
                    "type": "object",
                    "properties": {"case_id": {"type": "string"}},
                    "required": [],
                },
                handler=self.t_check_rules,
            ),
            Tool(
                name="search_similar_cases",
                description="Find historical cases similar to this one, with their findings, severity and "
                            "how the firm actually penalised them. Use for calibration, never as authority "
                            "— precedent does not create obligation.",
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "What to match on; defaults to the "
                                 "allegation plus narrative."},
                        "k": {"type": "integer", "description": "How many precedents (default 3)."},
                    },
                    "required": [],
                },
                handler=self.t_similar_cases,
            ),
            Tool(
                name="draft_findings",
                description="Draft per-clause findings from everything gathered so far: the clauses you "
                            "have seen, the facts, and the fired checks. This is a draft for verification, "
                            "not the answer — call validate_citations after it.",
                parameters={"type": "object", "properties": {}, "required": []},
                handler=self.t_draft_findings,
            ),
            Tool(
                name="validate_citations",
                description="Verify each drafted finding against the corpus: does the clause exist, was it "
                            "retrieved, is the quoted text actually in it, is it guidance or superseded? "
                            "Returns which findings must be dropped or repaired. Never skip this.",
                parameters={
                    "type": "object",
                    "properties": {"findings": {"type": "array", "items": {"type": "object"},
                                                "description": "Optional explicit list; defaults to the "
                                                "drafted findings."}},
                    "required": [],
                },
                handler=self.t_validate_citations,
            ),
            Tool(
                name="compute_penalty_band",
                description="Compute the penalty band from verified violations plus aggravating and "
                            "mitigating factors, using the firm's published penalty model. Deterministic "
                            "arithmetic, not a model opinion.",
                parameters={
                    "type": "object",
                    "properties": {"findings": {"type": "array", "items": {"type": "object"}}},
                    "required": [],
                },
                handler=self.t_penalty,
            ),
            Tool(
                name="flag_for_human_review",
                description="Route the case to a human with reasons. Call it when a blocking guardrail "
                            "fired, a required fact is unavailable, the penalty exceeds the auto-approve "
                            "ceiling, or you are disagreeing with a deterministic check.",
                parameters={
                    "type": "object",
                    "properties": {"reason": {"type": "string"}},
                    "required": ["reason"],
                },
                handler=self.t_flag_review,
                read_only=False,
            ),
        ]
        self._tools = {tool.name: tool for tool in definitions}

    # ------------------------------------------------------------------ spec
    def specs(self) -> list[ToolSpec]:
        return [ToolSpec(t.name, t.description, t.parameters) for t in self.available.values()]

    def execute(self, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
        """Validate, run, time, record. Tool failures are returned as data, never raised."""
        self.memory.calls += 1
        if name not in self.available:
            return {"ok": False, "error": f"tool '{name}' is not available to this agent",
                    "available": sorted(self.available)}
        tool = self.available[name]
        args: dict[str, Any]
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                return {"ok": False, "error": "arguments were not valid JSON", "tool": name}
        elif isinstance(arguments, dict):
            args = dict(arguments)
        else:
            args = {}
        accepted = set(inspect.signature(tool.handler).parameters) - {"self"}
        dropped = sorted(set(args) - accepted)
        args = {key: value for key, value in args.items() if key in accepted}
        missing = sorted(set(_required(tool)) - set(args))
        if missing:
            return {"ok": False, "error": f"missing required argument(s): {missing}", "tool": name}
        started = time.perf_counter()
        try:
            content = tool.handler(**args)
        except Exception as exc:  # noqa: BLE001 - an agent must observe, not crash
            log.warning("tool failed case=%s tool=%s error=%s", self.memory.case_id, name, exc)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tool": name}
        latency_ms = (time.perf_counter() - started) * 1000
        self.memory.evidence_log.append(name)
        log.info("tool case=%s call=%d tool=%s ok=1 ms=%.0f", self.memory.case_id, self.memory.calls,
                 name, latency_ms)
        result: dict[str, Any] = {"ok": True, "tool": name, "content": content,
                                  "latency_ms": round(latency_ms, 1)}
        if dropped:
            result["ignored_arguments"] = dropped
        return result

    # ------------------------------------------------------------- handlers
    def t_list_policies(self) -> list[dict[str, Any]]:
        return self.rt.store.policy_summary()

    def t_search_clauses(
        self,
        query: str,
        jurisdiction: str = "",
        product: str = "",
        policy_ids: list[str] | None = None,
        top_k: int | None = None,
        include_superseded: bool = False,
    ) -> dict[str, Any]:
        # Defaults come from config, not the signature, so the agent and the workflow retrieve the
        # same size of bundle. When they differed (agent 6, workflow 8) the agent measured 14 points
        # of recall lower and it looked like a reasoning difference when it was an argument default.
        top_k = int(top_k or self.config.get("retrieval.k_final", 8))
        case = self.memory.case
        filters = RetrievalFilters(
            jurisdictions=[jurisdiction or case.jurisdiction] if (jurisdiction or case.jurisdiction) else [],
            products=[product or case.product] if (product or case.product) else [],
            statuses=["active", "superseded"] if include_superseded else ["active"],
            policy_ids=[p.upper() for p in (policy_ids or [])],
        )
        boost = {c.clause.upper(): 2.0 + float(c.weight) for c in self.memory.rule_checks if c.fired}
        asked = normalise_space(query)
        planned = {normalise_space(view) for view in self.memory.query_plan}
        # A planned view is already an expanded query, so it is used verbatim — expanding it a second
        # time buries the case's own words under a pile of synonyms (measured: it dropped a clause that
        # the workflow ranks 5th out of the agent's bundle entirely). A query the model invented on the
        # fly gets the same one-pass expansion the workflow's own retrieval applies.
        views = [query if asked in planned else self.rt.retriever.build_query(query, case=case)]
        if bool(self.config.get("retrieval.multi_query", False)):
            # Retrieval *policy* belongs to the config, not to the tool. The workflow's retrieve step
            # fuses the case's query views (allegation / narrative / control language); a tool that
            # quietly retrieves one view instead of three is a worse pipeline wearing an agent costume,
            # and the eval then blames the agent's reasoning for what is really a smaller bundle.
            views += [v for v in self.memory.query_plan if normalise_space(v) != asked][:2]
        context = self.rt.retriever.retrieve_multi(
            views, filters=filters, k_final=int(top_k), boost=boost
        )
        self.memory.queries.append(query)
        for hit in context.hits:
            self.memory.clauses_seen.setdefault(hit.chunk.clause_no.upper(), hit.chunk)
        return {
            "returned": len(context.hits),
            # how many views the configured policy fused behind this one call — the trace has to show
            # it, or "the agent searched once" and "the agent searched once and got three views"
            # look identical to whoever is reading the log later
            "views_fused": len(views),
            "filters": {"jurisdiction": filters.jurisdictions, "product": filters.products,
                        "status": filters.statuses},
            "clauses": [
                {
                    "clause_id": hit.chunk.clause_no,
                    "citation": hit.chunk.citation,
                    "status": hit.chunk.status,
                    "binding": bool(hit.chunk.binding),
                    "severity_class": hit.chunk.severity_class,
                    "applies_to": hit.chunk.applies_to,
                    "score": round(hit.score, 4),
                    "why": hit.reasons[:3],
                    "text": hit.chunk.plain_text()[:900],
                }
                for hit in context.hits
            ],
        }

    def t_get_clause(self, clause_id: str) -> dict[str, Any]:
        ref = normalise_clause_ref(clause_id)
        chunk = self.rt.retriever.get_by_clause(ref)
        if chunk is None:
            self.memory.citations.setdefault("unknown", []).append(ref)
            return {"found": False, "clause_id": ref,
                    "note": "No such clause in the corpus. Do not cite it; say what you needed instead."}
        self.memory.clauses_seen.setdefault(chunk.clause_no.upper(), chunk)
        return {
            "found": True,
            "clause_id": chunk.clause_no,
            "citation": chunk.citation,
            "policy_id": chunk.policy_id,
            "version": chunk.version,
            "status": chunk.status,
            "binding": bool(chunk.binding),
            "is_guidance": chunk.is_guidance,
            "severity_class": chunk.severity_class,
            "effective_date": str(chunk.effective_date or ""),
            "applies_to": chunk.applies_to,
            "text": chunk.plain_text(),
        }

    def t_extract_facts(self, case_id: str = "") -> dict[str, Any]:
        if self.memory.facts is None:
            self.memory.facts = self.rt.fact_extractor.extract(self.memory.case)
        facts = self.memory.facts
        return {
            "case_id": self.memory.case_id,
            "facts": facts.as_dict(),
            "missing": facts.missing,
            "inferred_from_narrative": facts.inferred,
            "warnings": facts.warnings,
            "vulnerability_indicators": (self.memory.case.customer_context or {}).get(
                "vulnerability_indicators", []
            ),
        }

    def t_check_rules(self, case_id: str = "") -> dict[str, Any]:
        if self.memory.facts is None:
            self.memory.facts = self.rt.fact_extractor.extract(self.memory.case)
        checks = self.rt.rule_engine.evaluate(self.memory.facts)
        self.memory.rule_checks = checks
        # The plan is revised here, not at the start: the untestable facts are a research question, and
        # this is the first moment the agent knows what it still cannot prove. The next search gets
        # those clauses thrown at the corpus with the rule prior attached, which is how a competent
        # assessor would behave — run the checks, then go read about what failed or could not be run.
        self._plan_queries(hints=self.rt.rule_engine.control_language(checks))
        fired = [c for c in checks if c.fired]
        untested = sorted({c.fact for c in checks if "fact_unavailable" in c.detail and c.fact})
        needed = sorted(self.rt.rule_engine.needed_facts(
            {str(rule.get("clause", "")) for rule in self.rt.rule_engine.rules.rules}
        ) - set(self.memory.facts.present_keys()))
        return {
            "rules_run": len(checks),
            "fired": [
                {"rule_id": c.rule_id, "clause": c.clause, "severity": c.severity,
                 "observed": c.observed, "threshold": c.threshold, "rationale": c.rationale}
                for c in fired
            ],
            "not_fired": [
                {"rule_id": c.rule_id, "clause": c.clause, "detail": c.detail}
                for c in checks if not c.fired and "fact_unavailable" not in c.detail
            ][:20],
            "untestable_facts": untested,
            "facts_still_needed_for_full_coverage": needed[:20],
            # Visible in the trace: the plan the checks just produced. Without this, "the agent changed
            # its mind between steps 3 and 4" looks like nondeterminism rather than a response to
            # evidence, and the trace stops being an audit record of the reasoning.
            "next_searches_planned": [q[:110] for q in self.memory.query_plan[:3]],
            "interpretation_note": (
                "fired = objective breach, not opinion. untestable_facts = thresholds you cannot "
                "clear; they must be resolved from the file or escalated, never assumed."
            ),
        }

    def t_similar_cases(self, text: str = "", k: int = 3) -> list[dict[str, Any]]:
        query = text or self.memory.case.search_text()
        precedents = self.rt.retriever.similar_cases(
            query, k=int(k),
            min_similarity=float(self.config.get("retrieval.precedent_min_similarity", 0.2)),
            exclude_case_ids=[self.memory.case_id] + [p.case_id for p in self.memory.precedents],
            product=self.memory.case.product or None,
            jurisdiction=self.memory.case.jurisdiction or None,
        )
        self.memory.precedents.extend(precedents)
        return [
            {"case_id": p.case_id, "similarity": p.score, "severity": p.severity,
             "penalty_band": p.penalty_band, "penalty_usd": p.penalty_usd,
             "cited_clauses": p.cited_clauses, "regulator_notified": p.regulator_notified,
             "outcome": p.outcome, "summary": p.summary}
            for p in precedents
        ]

    def t_draft_findings(self) -> dict[str, Any]:
        """Deterministic first draft: one row per clause the checks or the search touched."""
        if self.memory.facts is None:
            self.memory.facts = self.rt.fact_extractor.extract(self.memory.case)
        if not self.memory.rule_checks:
            self.memory.rule_checks = self.rt.rule_engine.evaluate(self.memory.facts)
        fired = {c.clause.upper(): c for c in self.memory.rule_checks if c.fired}
        findings: list[dict[str, Any]] = []
        for clause, check in sorted(fired.items()):
            chunk = self.memory.clauses_seen.get(clause) or self.rt.retriever.get_by_clause(check.clause)
            if chunk is None:
                findings.append({"clause_id": check.clause, "verdict": "indeterminate",
                                 "severity": check.severity, "confidence": 0.3,
                                 "reasoning": f"Rule {check.rule_id} fired but the clause text is not in "
                                              "hand — fetch it with get_clause before asserting a breach.",
                                 "rule_refs": [check.rule_id], "quoted_text": ""})
                continue
            self.memory.clauses_seen.setdefault(clause, chunk)
            quote = best_quote(chunk, [check.fact.replace("_", " ") if check.fact else check.clause,
                                       check.clause])
            findings.append({
                "clause_id": chunk.clause_no,
                "policy_id": chunk.policy_id,
                "clause_title": chunk.clause_title,
                "verdict": "violation",
                "severity": check.severity,
                "confidence": 0.85,
                "quoted_text": quote,
                "reasoning": f"Deterministic check {check.rule_id}: {check.rationale} ({check.detail}).",
                "rule_refs": [check.rule_id],
            })
        # "Tested and passed" is evidence; "retrieved and nothing to test" is not. They get different
        # rows because the case-level confidence depends on which of the two the clean verdict rests on
        # (see pca.scoring.aggregate_verdict). Same predicate the guardrail veto uses, deliberately:
        # the two must agree about what "we actually checked" means, or one of them is lying.
        cleared = {
            c.clause.upper(): c for c in self.memory.rule_checks
            if not c.fired and c.fact and "fact_unavailable" not in c.detail
        }
        for clause, chunk in sorted(self.memory.clauses_seen.items()):
            if clause in fired or not chunk.is_active:
                continue
            check = cleared.get(clause)
            if check is not None:
                findings.append({
                    "clause_id": chunk.clause_no,
                    "policy_id": chunk.policy_id,
                    "clause_title": chunk.clause_title,
                    "verdict": "no_violation",
                    "severity": "advisory",
                    "confidence": 0.85,
                    "quoted_text": "",
                    "reasoning": f"Control check {check.rule_id} was evaluated against the verified "
                                 f"facts and did not fire ({check.detail}).",
                    "rule_refs": [check.rule_id],
                })
                continue
            findings.append({
                "clause_id": chunk.clause_no,
                "policy_id": chunk.policy_id,
                "clause_title": chunk.clause_title,
                "verdict": "no_violation",
                "severity": "advisory",
                "confidence": 0.4,
                "quoted_text": "",
                "reasoning": "Retrieved and reviewed; no objective threshold was breached on the verified facts.",
                "rule_refs": [],
            })
        self.memory.draft_findings = findings
        return {
            "drafted": len(findings),
            "violations": sum(1 for f in findings if f["verdict"] == "violation"),
            "findings": findings,
            "next": "Correct this draft with your own reading of the facts, then call validate_citations.",
        }

    def t_validate_citations(self, findings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        unknown: list[str] = []
        blocking = 0
        for raw in findings or self.memory.draft_findings:
            clause_ref = normalise_clause_ref(str(raw.get("clause_id", "")))
            chunk = self.memory.clauses_seen.get(clause_ref.upper())
            was_seen = chunk is not None
            if chunk is None:
                chunk = self.rt.retriever.get_by_clause(clause_ref)
            if chunk is None:
                unknown.append(clause_ref)
                blocking += 1
                rows.append({"clause_id": clause_ref, "exists": False, "grounded": False,
                             "problem": "clause id does not exist in the corpus"})
                continue
            grounded = quote_is_grounded(str(raw.get("quoted_text") or ""), chunk)
            problem = ""
            if raw.get("verdict") == "violation":
                if not was_seen:
                    problem = "clause was fetched only now; it was not in the evidence you gathered"
                if chunk.is_guidance:
                    problem = "guidance cannot support a violation finding"
                    blocking += 1
                elif not chunk.is_active:
                    problem = f"clause is {chunk.status}, not the version in force"
                    blocking += 1
                elif not grounded:
                    problem = "quoted_text is not a verbatim substring of the clause"
            rows.append({
                "clause_id": chunk.clause_no,
                "exists": True,
                "was_retrieved": was_seen,
                "current_and_binding": bool(chunk.is_active and not chunk.is_guidance),
                "grounded": grounded,
                "problem": problem,
                "suggested_quote": "" if grounded else best_quote(chunk, [chunk.clause_no]),
            })
        self.memory.citations = {"rows": rows, "unknown": sorted(set(unknown))}
        return {
            "checked": len(rows),
            "all_grounded": all(r["grounded"] or r.get("verdict") != "violation" for r in rows),
            "blocking": blocking,
            "unknown_clause_ids": sorted(set(unknown)),
            "rows": rows,
        }

    def t_penalty(self, findings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        from ..models import Finding

        source = findings or self.memory.draft_findings
        models = []
        for raw in source:
            verdict = str(raw.get("verdict", "no_violation"))
            models.append(Finding(
                clause_id=normalise_clause_ref(str(raw.get("clause_id", ""))),
                verdict=verdict if verdict in {"violation", "no_violation", "indeterminate"} else "indeterminate",
                severity=str(raw.get("severity", "minor"))
                if str(raw.get("severity", "minor")) in {"critical", "major", "minor", "advisory"} else "minor",
            ))
        aggravating, mitigating = derive_flags(
            self.memory.case, models, self.memory.rule_checks, self.memory.facts
        )
        penalty = compute_penalty(
            models,
            penalty_model=self.config.rules.penalty_model,
            facts=self.memory.facts,
            precedents=self.memory.precedents,
            aggravating=aggravating,
            mitigating=mitigating,
            case=self.memory.case,
        )
        self.memory.penalty = penalty
        return {
            "band": penalty.band,
            "amount_usd": penalty.amount_usd,
            "base_usd": penalty.base_usd,
            "multipliers": penalty.multipliers,
            "aggravating": aggravating,
            "mitigating": mitigating,
            "precedent_bands": penalty.precedent_bands,
            "rationale": penalty.rationale,
            "auto_approve_ceiling_usd": float(self.config.get("workflow.auto_penalty_max_usd", 25000)),
        }

    def t_flag_review(self, reason: str) -> dict[str, Any]:
        self.memory.review_reasons.append(reason)
        log.warning("agent escalated case=%s reason=%s", self.memory.case_id, reason[:200])
        return {"escalated": True, "reason": reason,
                "reasons_so_far": len(self.memory.review_reasons)}


def _required(tool: Tool) -> list[str]:
    return list((tool.parameters or {}).get("required") or [])
