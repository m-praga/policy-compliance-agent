# Architecture decisions (ADR-style), with the measurements that justify them

Every decision below has the same shape: **context → decision → what we rejected → evidence →
what it costs us**. The evidence column is the one that matters in a design review; "it is the
usual pattern" is not evidence.

Numbering is by topic, not chronology. `config/settings.yaml` carries the knob-level detail;
this document carries the argument.

---

## ADR-1 — Code does the arithmetic, the model does the judgement

**Context.** 30 obligations in this corpus are numeric thresholds on facts the agency already
stores (acknowledgement days, decision days, free-look days, penalty ceilings). The rest are
qualitative ("advice must be suitable", "remediation must be adequate").

**Decision.** Normalise facts into a typed `FactSet` with provenance, evaluate every threshold in
Python (`config/rules.yaml` → `RuleEngine`), and pass *both* the clause text and the check results
to the model, whose job is limited to interpreting them, weighing mitigation, and drafting
reasoning. A fired objective check cannot be dropped by the model: the deterministic floor restores
it and raises `dropped_objective_breach`.

**Rejected.** Asking the model to compute `decision_days` from dated prose (it will do it wrongly
and fluently, and the error is invisible in the output); or a rules-only system with no model,
which cannot handle the qualitative half of the corpus or write anything a human can read.

**Evidence.** `python -m pca facts data/intake/CASE-2026-0142.json` shows 5 facts and 3 fired
checks *before* any model runs; the end-to-end gate runs at `verdict_accuracy 1.00`,
`false_positives 0` on the offline provider, i.e. with a reasoner that does no reasoning at all.

**Cost.** Every threshold change is now a config change with a test, not a prompt change. That is
the point, but it is work. And a rule that *should* be qualitative but gets encoded becomes a
machine-made wrong answer at scale — see ADR-12.

## ADR-2 — SQLite + brute-force numpy vectors, not a vector database

**Context.** 69 chunks, 33 precedent cases. Single user. Offline.

**Decision.** One SQLite file (`.index/`) holding chunks, JSON-serialised vectors, an embedding
cache, and an assessment audit trail. Dense similarity is a numpy dot product over the whole corpus
(~40 ms for the full retrieval pass, three query views included).

**Rejected.** `chromadb`/`faiss`/a managed vector store. At this size an ANN index is a
correctness risk (approximate results you must reason about) and an install risk, for zero latency
benefit.

**Evidence.** Retrieval p50 ~80 ms end to end, of which SQLite reads are a rounding error. The
learning objective — why hybrid fusion beats each channel — is fully visible in
`pca/rag/retriever.py` instead of hidden inside a library's defaults.

**Cost.** Brute force stops being right somewhere around 10⁵-10⁶ chunks; the seam is
`pca/store/vector_store.py` and the swap is a `VectorStore` interface, not a rewrite. Corollary:
a corpus fingerprint is stored with the index and a mismatch **fails loudly**
(`test_a_stale_index_fails_loudly...`) — silent staleness is worse than an outage because the
numbers keep arriving.

## ADR-3 — One chunk per clause

**Context.** Chunking is the decision that determines whether a citation can be verified at all.

**Decision.** `chunking.strategy: clause`. A chunk carries `policy_id`, `version`, `status`,
`clause_no`, `clause_title`, severity class, jurisdiction, product lines, effective/review dates.

**Rejected.** Fixed-size (900/150) and clause-with-context.

**Evidence.** Measured, same corpus, same retriever:
`clause` R@5 **0.713** / must-find@5 **0.90** · `fixed` R@5 0.381 / must-find@5 0.54 (23 of 58
chunks straddle clauses, so only 32 of 65 clause ids are ever citable) · `clause_with_context`
R@5 0.656 / must-find@5 0.71 (shared preamble cannot discriminate between sibling clauses; it
helps depth, R@8 0.835, and hurts the top).

**Cost.** A clause longer than `max_chunk_chars` (1600) is split on paragraph boundaries, and a
split clause is a citation-verification problem — those chunks are counted in `inspect` output so
you see the drift.

## ADR-4 — Hybrid retrieval with three query views, and a *bounded* structural prior

**Decision.** BM25 + dense, fused with weighted RRF (`rrf_k: 60`, `weighted: {dense: 0.5,
sparse: 1.0}`), then a heuristic structural rerank scaled by `rerank_weight: 0.35`, MMR
(`mmr_lambda: 0.72`), top 8. Three query views per case — allegation, narrative, and **control
language generated from the deterministic checks** — fused by RAG-fusion
(`multi_query: true`).

**Rejected.** (a) lexical-only: ties on coverage (R@5 0.723 vs 0.713) but loses 12 points of MRR
and needs the dense channel to be re-measured when a real embedder lands; (b) dense-only: R@5 0.604,
must-find@8 0.750, clearly insufficient alone; (c) an unbounded prior: at `rerank_weight: 1.0` the
structural bonuses outvote term matching, because "critical control" is a *direction*, not a
verdict.

**Evidence.** Ablation table in `docs/05-lab-evals.md` §5 — every component is load-bearing on at
least one gated metric, and the honest weakness (dense earns position, not coverage) is stated
there rather than hidden.

**Cost.** Two index paths to keep in sync, and every weight is a knob someone can fiddle with
without measuring. Mitigation: the numbers live in config comments **with their measurements**, so
a change looks like the argument it is.

## ADR-5 — Offline-first, with a mock that can be told to lie

**Context.** A lab that needs an API key is a lab that does not get run. A mock that always obeys
its prompt proves nothing about the verification layer.

**Decision.** `LocalHashEmbedder` (hashing bag-of-words, 512 dims, cached) and `MockLLM`, which
reads the structured payload and applies the rule engine's conclusions — and refuses to guess,
leaving genuinely-judgemental clauses `indeterminate`. Two switches, `llm.mock.overclaim` and
`llm.mock.invent_citations`, reproduce the two failure modes real models actually produce.

**Evidence.** With both switches on, the shipped guardrail settings hold the run at
`citation_validity 1.00`, `false_positives 0`, gate PASS, at the cost of `review_flag_accuracy`
dropping to 0.50. Under `unsupported_clause_action: repair` the same model produces a fabricated
breach and fails the gate (0.55 validity, F1 0.51).

**Cost.** The mock's pass rate is **not** an upper bound on a real model's — it is a lower bound on
the guardrails' effectiveness. Swapping providers is one env var (`PCA_LLM_PROVIDER`); the clients
use `urllib`, no SDK dependency.

## ADR-6 — Hand-rolled DAG engine instead of a workflow framework

**Decision.** ~400 lines (`pca/workflow/engine.py`): steps declare `requires`/`produces` state
keys; the engine validates the graph at construction (duplicate producer, orphan input, self
dependency, cycle), derives concurrency waves from producers, adds retries with jittered backoff,
a cooperative timeout used as a **budget guard, not a hard cancel**, per-step fallback, optional
steps, JSON checkpoints with resume, and a per-step trace. It knows nothing about insurance.

**Rejected.** LangGraph/Airflow/Step Functions. At this scale they buy durability features we do
not have a use for and cost us the ability to read the whole scheduler.

**Evidence.** `test_workflow_engine.py` (12 tests, corpus-free). Every structural mistake in
§3 of the workflow lab is a `ValueError` at build time rather than a `KeyError` in a worker thread.

**Cost.** No distributed execution, no hard cancellation (Python threads cannot be killed — the
docstring says so), no scheduler UI. Resuming taught us the boundary lesson: checkpoints are JSON,
so typed state must be coerced back at the boundary (`_typed`), not defended in every step.

## ADR-7 — Verification happens after generation, and unverifiable violations are refused

**Decision.** `verify_findings` checks every finding: clause in bundle? quote in clause? guidance?
rule actually fired? Then a deterministic veto (`invented_authority`) and a deterministic floor.
An unverifiable violation is **rejected** (downgraded to `indeterminate` + blocking flag), not
repaired-with-lower-confidence.

**Rejected.** Confidence capping as the default; "trust but review"; a pre-generation guardrail
only (you cannot constrain what the model will assert by asking nicely in the prompt).

**Evidence.** With citation-inventing behaviour enabled: `reject` → validity 1.00, F1 0.74, 0 false
positives, gate PASS. `repair` → validity 0.55, F1 0.51, 1 false positive, gate FAIL.

**Cost.** Recall of *true* violations that the retriever missed becomes `indeterminate` and lands in
the human queue. That is the intended trade: over-escalation is recoverable, a fabricated breach in
a customer letter is not.

## ADR-8 — One function for case-level verdict and confidence

**Context.** Three copies existed (workflow assemble, mock generator, agent memory) and they had
already diverged: the agent's version read a fully-reviewed, fully-cleared file as `indeterminate`
and routed every clean case to a human.

**Decision.** `pca.scoring.aggregate_verdict`: violations → verdict `violation` at the **weakest**
breach's confidence; else any indeterminate → `indeterminate` (capped at 0.5); else cleared rows
that a control check actually tested → `no_violation` at their mean; else `indeterminate` at 0.0 —
because "we found nothing" and "nothing is wrong" are different sentences.

**Evidence.** `review_flag_accuracy` 0.88 → 1.00 in agent mode; `test_the_case_verdict_is_not_an_
average_of_the_report`. The earlier averaging rule had scored a case with three objective breaches
plus five correctly-cleared clauses as 0.55 "uncertain" — the opposite of what the evidence said.

## ADR-9 — Escalation is config-driven, and reportability comes from conduct type

**Decision.** `route_to_human_review` returns sentences (indeterminate verdict / critical severity /
confidence < 0.62 / penalty > USD 25,000 / blocking flag / regulator-reportable / superseded
citation cited / no verified quote). Reportability is derived from rule **tags**
(`regulatory`, `financial_crime`, `data_breach`), never from `severity == critical`.

**Rejected.** A ninth trigger we had: "a comparable precedent was notified to the regulator". It
made escalation fire on ordinary timeliness cases — in a conduct corpus, most precedents were
notified to someone. Precedent tells you about **quantum**, not about this case's procedure.

**Evidence.** `review_flag_accuracy` 0.38 → 1.00 after removal. The removal is documented in the
function body, because the reason a rule is *absent* is as important as the reason one is present.

**Cost.** Every escalation trigger now needs a config key and a test, and "the model was unsure" is
deliberately excluded as a reason — model confidence is not calibrated, and it is only ever one of
eight triggers.

## ADR-10 — Two execution modes, measured against each other, sharing every component

**Decision.** Ship both the workflow and the agent, sharing the retriever, rule engine, guardrails,
penalty model and report renderer, and publish the comparison.

**Evidence.** Identical measured quality (R@1/3/5/8 0.21/0.54/0.71/0.80, must-find 0.90/0.94,
clause F1 0.74, citation validity 1.00, verdict accuracy 1.00, review-flag accuracy 1.00) at
~10x the input tokens and ~4-5x the model bill (≈$0.06 vs ≈$0.26 per case at $3/M input, $15/M
output).

**Consequence.** The workflow is the default. The agent is here so the *question* "would an agent
do better?" has an answer instead of a belief — and so the failure modes unique to agents (budget
exhaustion, tool hallucination, a tool quietly worse than the pipeline it wraps) are ones you have
already met. A single artefact renderer exists precisely so that two modes cannot produce reports
that look different for non-substantive reasons.

## ADR-11 — Superseded text stays indexed, is filtered by default, and is gated on citation

**Decision.** Old versions remain in the index (version comparison is a legitimate task) but
`statuses: ["active"]` is the default filter; citing a superseded clause is a **gate metric with a
maximum of zero** and an escalation trigger.

**Rejected.** Deleting superseded documents — then nobody can answer "what rule applied in 2024?",
and the gap is invisible.

**Evidence.** `EVAL-2026-08` is the version trap; `superseded_citations = 0` in both end-to-end
modes; `test_superseded_versions_are_filtered_by_default` plus the reachability test proving an
explicit request can still get the old text.

## ADR-12 — What we deliberately do not encode

**Decision.** Some clauses have no rule, and the file says why. `DSH-4.2` ("remediation must be
adequate") is a judgement; encoding it as a threshold would be inventing a fact.

**Evidence of the trap.** An earlier `rules.yaml` carried `paid_amount_usd > 0` as the DSH-4.2 test.
That is not a breach test — it is "a payment happened" — and the deterministic floor, which refuses
to lose a fired check, then manufactured a violation on **every file where a claim had been paid**.
The landmine rule is gone, and `test_no_rule_fires_on_an_ordinary_payment` keeps it gone.

**Consequence.** The eval set tests things the code does not check. That is the only way an eval
set can tell you where the code should end.

## ADR-13 — The gate is mode-aware, gated on must-find, and direction-safe

See `docs/05-lab-evals.md` §2-§4. Three rules worth repeating because each one came from a bug:
report unmeasured metrics as `skipped`, never as `0.00`; derive the comparison direction from the
metric (a failed minimum used to print as `0.51>0.65`); and measure recall on the bundle the
pipeline actually assembles — the harness once reported must-find@8 1.00 for a pipeline measuring
0.81, on a knob sweep that nearly changed a shipped parameter.

## ADR-14 — Everything tunable is config, and every config value carries its measurement

`config/settings.yaml` + env vars + a repeatable `--set key.path=value` (and `PCA_SET` for JSON
blobs), so an ablation is one command and no experiment requires editing code. A knob whose comment
is a hunch is a knob that will be changed by a hunch; the comments are tables.

## ADR-15 — Guidance is retrievable and not citable

`OPS-2.7` is an active, quotable, **non-binding** service-level aspiration. It stays retrievable
(hiding it would break legitimate questions about it) and the guardrail converts any violation
finding built on it into `no_violation` with `guidance_as_finding`. Retrieval relevance and
normative force are different properties, and conflating them is how a system invents obligations.

## ADR-16 — Not built (so the boundary is explicit)

- **Cross-encoder / LLM reranking.** `retrieval.rerank` supports `heuristic` and `none`; the
  documented third option is not implemented. Given `hybrid_no_rerank` costs 12 points of MRR, a
  learned reranker is the most likely source of further recall here — and also a new latency and
  cost centre, so it should arrive with an ablation row, not a config value.
- **Streaming/parallel case ingest, real embedding cache invalidation, concurrent writers.** SQLite
  handles per-thread connections (a real bug we hit when two retrieval steps ran in parallel), but
  this is a lab, not a service.
- **Prompt-injection defence.** The corpus is trusted here. In production, policy text and customer
  narratives are both untrusted input to a system that can raise a review flag.
- **PII handling.** `guardrails.pii_redact` used to sit in `settings.yaml` set to `true` with **no
  code behind it**; it has been removed. Artefacts still contain the full case narrative, names
  included, and now the config does not pretend otherwise. A switch that looks like a control and
  does nothing is worse than the absence of the control, because it stops someone asking for the
  real one.
- **Real-provider evaluation.** Every number in this repo is offline. The honest reading is
  "guardrails and retrieval are measured; model quality is not".

---

## Mapping to the exam domains

| domain | where it lives in this repo |
|---|---|
| RAG architecture and chunking | ADR-3, ADR-4; `docs/02-lab-rag.md` with the three-strategy table |
| Retrieval evaluation | ADR-13; `pca/eval/metrics.py`, `docs/05` §2 |
| Workflow / orchestration | ADR-6; `pca/workflow/engine.py`, `docs/03` |
| Agent design and control | ADR-10; `pca/agents/tools.py` allow-list + budgets, `docs/04` |
| Grounding and hallucination control | ADR-7; `pca/workflow/guardrails.py`, `tests/test_guardrails.py` |
| Deterministic vs model judgement | ADR-1, ADR-12; `config/rules.yaml`, `pca/ingest/facts.py` |
| Cost and latency analysis | ADR-10; `docs/04` §5, `llm.price_per_mtok`, `agent.cost_budget_usd` |
| Risk, escalation, auditability | ADR-9, ADR-11; routing triggers, `superseded_citations`, artefacts + traces |
| Evals as a control | ADR-13; the acceptance gate in `config/settings.yaml` and the test that keeps the README honest |

## What I would defend hardest, and what I would fix first

**Hardest:** ADR-1 and ADR-7 together. "Code computes, model judges, nothing assertable survives
verification failure" is what makes the output defensible to a regulator *and* measurable — and the
`reject`-vs-`repair` measurement shows the difference is not stylistic (0.55 vs 1.00 citation
validity on the same lying model).

**First:** the golden set is 8 examples and every knob was tuned against all 8. The margins in this
repo are real but optimistic. Before shipping: hold out a set that tuning never touched, add 50+
labelled cases with a second labeller, and only then re-tune `rerank_weight` / `k_final` /
`multi_query`. Second: measure a real provider end to end, because every number here says more about
guardrails than about reasoning. Third: ADR-16's reranker, *if* the holdout still shows the ranking
bottleneck.
