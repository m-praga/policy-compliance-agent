# Policy Compliance Agent — hands-on RAG / Workflow / Agent lab

A deliberately **production-shaped** Python project for practising the three skills that
CCAR-P actually examines:

1. **RAG** — chunking, hybrid retrieval, metadata filtering, reranking, grounded generation.
2. **Workflows** — deterministic multi-step pipelines with retries, checkpoints, guardrails,
   parallel fan-out and human-review routing.
3. **Agents** — an LLM driving a tool loop with an allow-list, budgets, traces and self-validation.

## The scenario

> A general insurance agency receives **policy documents** (the rules the agency wrote for
> itself and the rules its regulator imposed) and **historical policy violation cases**
> (how similar situations were actually adjudicated). Build an AI agent that **assesses new
> cases against the applicable policies**, cites the clauses it relied on, recommends a
> severity + penalty band, and knows when to stop and call a human.

The domain is insurance conduct/compliance because it has everything an architect has to
deal with: long documents with hierarchical clause numbering, versioned/effective-dated
rules, jurisdiction and product-line scoping, hard numeric thresholds (e.g. *acknowledge a
claim within 2 business days*), precedent that is persuasive but not binding, and a
regulator that will ask **"why did you decide this?"** — so citations must be verifiable.

Everything runs **offline** by default (local hashed embeddings + a deterministic mock
reasoner), so you can study the architecture before spending a cent. Point it at Claude by
setting one env var.

---

## Quickstart

```powershell
cd C:\Project\AI\policy-compliance-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"        # or: pip install -r requirements.txt

python -m pca demo             # index -> search -> assess -> eval, one shot
```

Day-to-day commands:

```powershell
python -m pca inspect                                   # what is in the corpus
python -m pca index --rebuild                           # chunk + embed + persist
python -m pca index --rebuild --strategy fixed          # chunking is a lab variable, not a constant
python -m pca search "claim paid 47 days after approval" -k 6
python -m pca clauses --clause CLM-3.4                  # read one clause, with its metadata
python -m pca facts    data/intake/CASE-2026-0142.json  # what code knows before any model runs
python -m pca retrieve data/intake/CASE-2026-0142.json  # what the model is allowed to see
python -m pca graph                                     # the workflow DAG + the agent's tool allow-list
python -m pca assess   data/intake/CASE-2026-0142.json --mode workflow --trace
python -m pca assess   data/intake/CASE-2026-0142.json --mode agent --trace
python -m pca batch-assess data/intake
python -m pca eval --mode workflow --label mine
python -m pca eval --ablations all                      # which components are load-bearing
python -m pca ask "What is the free-look period for investment-linked products?"
python -m pca history                                   # audit trail of past assessments
```

Two things make this repo easy to experiment on:

```powershell
# any config value, from the command line, repeatable — no editing files to run an experiment
python -m pca --set retrieval.k_final=6 --set retrieval.multi_query=false eval --mode workflow
python -m pca config          # shows the effective values, overrides included
```

Use the real model (optional):

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
$env:PCA_LLM_PROVIDER = "anthropic"
python -m pca assess data/intake/CASE-2026-0142.json --mode agent --trace
python -m pca eval --mode workflow
```

Tests (offline, ~20 s, no network):

```powershell
pytest -q
```

---

## What the current build measures

All numbers are from the offline provider on the 8-example golden set — the same on your machine.
`python -m pca eval --mode <mode>` prints them; reports go to `.index/reports/`.

| | retrieval | workflow | agent |
|---|---|---|---|
| recall@1 / 3 / 5 / 8 | 0.21 / 0.54 / 0.71 / 0.80 | 0.21 / 0.54 / 0.71 / 0.80 | 0.21 / 0.54 / 0.71 / 0.80 |
| must-find recall@5 / @8 | 0.90 / 0.94 | 0.90 / 0.94 | 0.90 / 0.94 |
| clause P / R / F1 | — | 0.94 / 0.65 / 0.74 | 0.94 / 0.65 / 0.74 |
| citation validity | — | **1.00** | **1.00** |
| verdict accuracy | — | 1.00 | 1.00 |
| severity / band within 1 | — | 1.00 / 0.88 | 1.00 / 0.88 |
| review-flag accuracy | — | 1.00 | 1.00 |
| false positives / missed / superseded citations | — | 0 / 0 / 0 | 0 / 0 / 0 |
| model calls, input tokens per case | 0 | 1, ~8.8k | 7-8, 80-94k |
| **gate** | **PASS** | **PASS** | **PASS** |

Read that table as the central lesson of the repo: **the agent and the workflow are equally
accurate because they share every component — and the agent costs ~10x the input tokens (~4-5x the
bill) to get there.** Workflow is the default for that reason. `docs/04-lab-agents.md` §5 does the
arithmetic.

The gate is `eval.acceptance` in `config/settings.yaml` and it is a claim the tests enforce
(`tests/test_metrics_and_gate.py`), not a number in a README.

### The demo that earns its keep: make the model lie

```powershell
python -m pca --set llm.mock.overclaim=true --set llm.mock.invent_citations=true assess data/intake/CASE-2026-0142.json --trace
python -m pca --set llm.mock.overclaim=true --set llm.mock.invent_citations=true eval --mode workflow --label lying
```

The mock can be told to assert a breach for every retrieved clause (ignoring `fired: false`) and to
cite clause ids that were never retrieved — the two failures real models actually produce. With the
shipped guardrails the run still ends at `citation_validity 1.00` and `false_positives 0`, and the
cost shows up where it should: `review_flag_accuracy` drops to 0.50 because every clean case
escalates. One config word away, the same lying model gets a fabricated breach into a customer-facing
artefact:

| `guardrails.unsupported_clause_action` | citation validity | clause F1 | false positives | gate |
|---|---|---|---|---|
| `reject` (shipped) | 1.00 | 0.74 | 0 | PASS |
| `repair` | 0.55 | 0.51 | 1 | FAIL |

---

## Project layout

```
policy-compliance-agent/
├─ pca/                       # the package (importable from repo root, no install needed)
│  ├─ cli.py                  # argparse CLI — the entry point for every lab
│  ├─ config.py               # YAML config + env + --set overrides (12-factor-ish)
│  ├─ models.py               # pydantic domain model: the contract between every layer
│  ├─ scoring.py              # verdict aggregation, aggravating/mitigating flags, penalty bands
│  ├─ logging_setup.py        # structured, grep-able logs
│  ├─ ingest/                 # loaders.py  chunkers.py  embeddings.py  facts.py
│  ├─ store/                  # vector_store.py (SQLite: chunks, vectors, embed cache, runs)
│  ├─ rag/                    # retriever.py  prompts.py  generator.py  pipeline.py
│  ├─ llm/                    # base.py  mock.py  anthropic_client.py  openai_client.py  factory.py
│  ├─ workflow/               # engine.py  steps.py  guardrails.py  assessment.py  report.py
│  ├─ agents/                 # tools.py  agent.py  trace.py
│  └─ eval/                   # metrics.py  runner.py
├─ config/                    # settings.yaml (every knob + its measurement)  rules.yaml (30 checks)
├─ data/
│  ├─ raw/policies/           # 9 realistic policy documents (versioned, clause-numbered markdown)
│  ├─ raw/cases/              # 33 adjudicated historical cases (JSONL) — precedent + few-shot
│  ├─ intake/                 # 3 open cases with no verdict — what the system must assess
│  └─ eval/                   # golden set: gold clause ids, must-find subset, expected verdict/band
├─ docs/                      # 6 lab guides + architecture decisions (start at docs/01)
├─ tests/                     # 85 tests, incl. hallucinated-citation and invented-authority
│                             # regressions, plus tests/test_docs.py — the docs' commands and corpus
│                             # counts are asserted, not assumed, so a stale lab fails a build
│                             # instead of a learner's afternoon
└─ .index/                    # generated: sqlite index, checkpoints, traces, reports, artefacts
```

## The learning path (≈ 4 sittings)

| Lab | Doc | You will… |
|---|---|---|
| 0 | [`docs/01-orientation.md`](docs/01-orientation.md) | read the corpus, make design decisions on paper |
| 1 | [`docs/02-lab-rag.md`](docs/02-lab-rag.md) | compare 3 chunking strategies + 3 retrievers on measured `recall@k` |
| 2 | [`docs/03-lab-workflow.md`](docs/03-lab-workflow.md) | extend the 10-step pipeline, break it six ways, make it resumable |
| 3 | [`docs/04-lab-agents.md`](docs/04-lab-agents.md) | add a tool, add a budget, watch the trace go wrong, price it |
| 4 | [`docs/05-lab-evals.md`](docs/05-lab-evals.md) | run ablations, define an acceptance gate you would ship |
| — | [`docs/06-architecture-decisions.md`](docs/06-architecture-decisions.md) | the "why" — 16 ADRs with evidence, mapped to exam domains |

Start with `python -m pca demo`, then Lab 1. Do not read the code before guessing what it
does — that is most of the value.

## Ground rules of this codebase

- **Code does the arithmetic, the model does the judgment.** Penalty bands, date maths and
  threshold checks are deterministic (`config/rules.yaml`); the model only interprets.
- **No citation, no finding.** The guardrail step rejects any finding whose clause id was not
  retrieved or whose quoted text is not in the clause. Tests enforce this.
- **Every layer is swappable.** `Embedder`, `LLMClient`, `Retriever`, `VectorStore` are small
  interfaces with a deterministic implementation for tests and offline work.
- **Nothing silently defaults to expensive.** Provider, model, k, budgets and prices are config,
  with env and command-line overrides.
- **Every knob carries its measurement.** `config/settings.yaml` comments are tables, not adjectives
  — including the measurements that contradict earlier choices in this repo.
- **Failures are recorded, never smoothed.** An optional step that gave up is `skipped`; an agent
  that ran out of budget still produces an artefact, flagged and escalated; a stale index refuses
  to answer.

## Known limitations (say them before someone finds them)

- The golden set is **8 examples and every knob was tuned against all of it** — the margins above
  are real but optimistic. A held-out set is the first thing worth adding (Lab 4, exercise 5).
- Every number here is **offline**: it measures retrieval and the guardrail layer well, and model
  reasoning not at all.
- A cross-encoder/LLM reranker is **not implemented** (ADR-16) and is the likeliest source of
  further recall, since removing the heuristic rerank costs 12 points of MRR.
- `assess` usage accounting attributes the workflow's `assess` call only; the critique call and its
  repair pass are not attributed, so workflow cost figures are a floor (Lab 3, exercise).
