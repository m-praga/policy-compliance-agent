# Lab 3 — Agents: a loop, an allow-list, budgets, and the same guardrails

Time: 2-3 hours. Goal: build and break an agent the way you would have to run one — bounded,
traceable, and **measurable against the pipeline it is supposed to replace**.

The honest summary, which you will verify yourself in step 5: on this problem the agent and the
workflow produce **identical measured judgement quality**, and the agent costs roughly ten times
the input tokens. That is not an argument against agents. It is the argument for why "should this
be a workflow or an agent?" is a *measurement question* and not a vibe question.

```powershell
python -m pca assess data/intake/CASE-2026-0157.json --mode agent --trace
```

```
agent trace CASE-2026-0157 (mock/mock-reasoner-1)
[1] plan  (0 ms, in=2251 out=8)
    thought: offline plan: extract_case_facts
    -> extract_case_facts({"case_id": "CASE-2026-0157"})
       ok {"case_id": "CASE-2026-0157", "facts": {"claimed_amount_usd": 78000.0, ...
[2] plan  (0 ms, in=4682 out=10)
    -> check_facts_against_rules({"case_id": "CASE-2026-0157"})
       ok {"rules_run": 30, "fired": [{"rule_id": "R-SUW-002", "clause": "SUW-3.3", ...
[3] plan  (0 ms, in=7874 out=9)
    -> search_policy_clauses({"query": "premium structuring by third-party remitters ..."})
       ok {"returned": 8, "views_fused": 3, "filters": {"jurisdiction": ["SG"], ...
...
```

Seven tool calls, eight planner turns, and a 94k-input-token bill for one case.

---

## 1. The ten tools, and why nine of them are boring

```powershell
python -m pca graph          # the tool list at the bottom, with the config allow-list cross-checked
```

`list_policies`, `search_policy_clauses`, `get_clause`, `extract_case_facts`,
`check_facts_against_rules`, `search_similar_cases`, `draft_findings`, `validate_citations`,
`compute_penalty_band`, `flag_for_human_review`.

Design rules that make this safe enough to run unattended, all enforced in
`pca/agents/tools.py`:

- **Allow-list, not deny-list.** Anything not in `agent.tools` has no handler, so a model that
  invents `delete_everything` gets `tool 'delete_everything' is not available to this agent` plus
  the list of what it *may* do. A deny-list lets a new tool appear by accident; this cannot.
- **Read-mostly.** Nine of ten tools are pure reads over the corpus and the case file. The one side
  effect is raising a review flag, which cannot harm a customer. The moment you add a tool that
  *acts* (refund, cancel, notify), it needs approval semantics — that is a design change, not a
  config change.
- **Validated arguments, returned as data.** Unknown parameters are dropped and *reported*
  (`ignored_arguments: ["max_harm"]`); missing required ones come back as a tool error the model
  can see and recover from, never a Python traceback.
- **Everything it learns is recorded.** `clauses_seen`, `queries`, `evidence_log`, `citations`
  survive across calls, which is what makes "was this clause actually retrieved?" an answerable
  question with a stored answer at the end.
- **Deterministic work stays deterministic.** Facts, rule checks, citation verification and the
  penalty band are *tools that call code*, not things the model is asked to recompute.

## 2. The loop, and the budget that ends it

`pca/agents/agent.py` is a plain loop: build a state snapshot, ask the planner for one tool call,
execute it, append the observation, repeat until it asks to finish or a budget stops it. Budgets
(`config/settings.yaml → agent`): `max_iterations: 12`, `max_tool_calls: 16`,
`token_budget: 80000`, `cost_budget_usd: 0.60`.

```powershell
python -m pca --set agent.max_iterations=2 --set agent.max_tool_calls=2 assess data/intake/CASE-2026-0142.json --mode agent
```

Read the output. The correct behaviour is **not** a crash and not a confident answer: it is an
artefact carrying an `agent_incomplete` blocking flag, forced human review, and a trace showing
exactly where it stopped. What I measured:

```
case CASE-2026-0142: VIOLATION (advisory) band=none USD 0 confidence=0.00
  citation validity: 100% | guardrail flags: 9
  human review: YES — blocking guardrail flag(s): agent_incomplete, dropped_objective_breach, verdict_corrected
```

Read that as a system that knows what it does not know: it found real breaches (so `verdict_corrected`
restored them and refused to pick a penalty it had not verified — hence USD 0 and confidence 0.00),
it refuses to be confident, and it hands the file to a person. Running out of budget is the most
common production agent failure, and it must degrade into "a person looks at this", never into a
silent guess.

Budget sizing is a real decision, written down in the config comment: the offline plan has nine
slots and a run costs seven calls, so 12 iterations leaves room for one retry without letting the
loop wander. Budget below the plan and you get an answer from partial evidence, which reads as
confidence rather than truncation.

## 3. Exercise: add a tool (the whole path, not just the function)

Add `get_clause_history(clause_id)` returning the superseded versions of a clause. The steps that
matter are the ones after the function body:

1. register it in `_register_all` with a JSON-schema `parameters` block and a description that says
   when to use it — the description **is** the API documentation the model reads;
2. add the name to `agent.tools` in config. Register-but-unlisted means it does not exist; the
   constructor raises on a config that allows an unknown tool, so both halves are checked;
3. return a bounded payload. Compare `get_clause` (full text) with `search_policy_clauses`
   (900 chars per clause): a tool that dumps 40 KB of text per call will be the reason your next
   case costs $1.20;
4. record what the agent learned in `memory` so the citation check can use it later;
5. write the two tests that make it safe: *not allowed → not callable*, and *unknown argument →
   reported*. See `tests/test_agent.py`.

## 4. What I got wrong here first (five bugs, five lessons)

Every one of these was found by **running** something, not by reading the code. All five are now
tests.

1. **The agent could not start.** `ToolRegistry` called `self._register_all()` and the method did
   not exist. Every eval in agent mode crashed on the first line. Lesson: run the mode before you
   describe the mode.
2. **`retrieved_clauses` was sorted alphabetically.** Recall@k and MRR were being computed on an
   *unranked* list, so agent mode measured 10 points of retrieval recall lower than the workflow
   while the agent's actual decisions were identical. A ranked-list metric fed an unranked list
   measures your report, not your system.
3. **The search tool was a worse retriever than the workflow.** The pipeline's retrieve step fused
   three views of the case and applied the rule prior; the tool searched whatever single string the
   model passed, then expanded it a *second* time (the planned query was already expanded, and
   re-expanding buried the case's own words under synonyms — a clause the workflow ranked 5th
   vanished from the agent's bundle entirely). Fixed by making the tool apply the **configured
   retrieval policy** and report `views_fused` in its output so the trace stays honest. There is a
   test now that the tool's bundle is item-for-item identical to the workflow's
   (`test_the_search_tool_is_not_a_worse_retriever_than_the_workflow`): when the two diverge, an
   agent-vs-workflow comparison is measuring two retrievers, not two designs.
4. **A second search slot made it measurably worse.** Adding "search again with what the checks
   taught you" to the plan took must-find@5 from 0.57 to 0.53 and review-flag accuracy from 0.88 to
   0.62 on this 69-clause corpus: more clauses, wider evidence, same information. Removed, with the
   numbers in the code comment. Same conclusion the `single_query` ablation reached in the workflow.
   **More retrieval is the fix for a corpus you cannot cover, not for one you can.**
5. **The agent's copy of the verdict rule called clean files "indeterminate".** A draft of eight
   reviewed-and-cleared clauses is evidence of a *clean case*; the agent's local rule read "findings
   exist but nothing violated" as insufficient evidence and routed every clean file to a human
   (review-flag accuracy 0.88). This is why `pca.scoring.aggregate_verdict` now exists and both the
   mock and the agent call it.

## 5. Exercise: measure the agent against the pipeline

```powershell
python -m pca eval --mode workflow --label wf
python -m pca eval --mode agent    --label ag
```

What I measured (8 golden cases, offline mock):

| mode | R@1/3/5/8 | must-find@5/8 | clause F1 | citation validity | verdict acc | severity ±1 | band ±1 | review flag |
|---|---|---|---|---|---|---|---|---|
| workflow | 0.21/0.54/0.71/0.80 | 0.90/0.94 | 0.74 | 1.00 | 1.00 | 1.00 | 0.88 | 1.00 |
| agent | 0.21/0.54/0.71/0.80 | 0.90/0.94 | 0.74 | 1.00 | 1.00 | 1.00 | 0.88 | 1.00 |

Identical, and that is the result to explain, not to celebrate. Of course they agree — **they share
every component**. The agent is not a smarter system; it is the same retrieval, the same rule
engine, the same guardrails and the same penalty model, with the *sequence* chosen at runtime
instead of at build time. Where they differ is the cost column:

| mode | model calls | input tokens / case | output tokens | offline wall clock |
|---|---|---|---|---|
| workflow | 1 | 8.7-8.9k | 2.0-2.4k | 240-460 ms |
| agent | 7-8 | 80-94k | 0.06-0.13k | 33-190 ms |

At the prices in `llm.price_per_mtok` (Anthropic-ish: $3/M input, $15/M output) the input-token
ladder is roughly 10x and the **bill is 4-5x**: about **$0.24-0.28 per case for the agent versus
$0.056-0.063 for the workflow**. The gap is smaller than the token ratio because the agent's output
is tiny (a tool-call argument, 8-10 tokens) and output costs 5x input — which is a good reminder to
do the arithmetic on both sides instead of quoting a token count. The `in=2251 → 4682 → 7874 →
13251 → 16505` ladder in the trace is the mechanism: every planning turn re-sends the growing
transcript. (Two caveats worth stating out loud: offline the agent looks *faster* because the mock
costs nothing and the workflow runs more steps — the wall-clock column is not the one that matters
in production; and with a real provider the workflow also pays for the critique call, which the
artefact does not currently attribute, so treat its figure as a floor. Exercise: attribute it.)

So when is the agent the right answer?

- when you **cannot enumerate the steps** — e.g. cases arrive with free-text attachments and the
  set of lookups depends on what the first lookup found;
- when the tool set grows past what a fixed pipeline can order sensibly;
- when you need a *defensible investigation record* of an open-ended question.

When it is the wrong answer: here. The steps are known, so a pipeline gives you the same accuracy,
10x cheaper, with a graph you can test.

## 6. Exercise: make it misbehave, then check what the guardrails cost

```powershell
python -m pca --set llm.mock.overclaim=true --set llm.mock.invent_citations=true assess data/intake/CASE-2026-0142.json --mode agent --trace
```

The agent still finishes, still calls `validate_citations`, and its final artefact has
`citation_validity: 100%` — because the violations that could not be traced to a retrieved clause
were downgraded and flagged (`hallucinated_citation`, `invented_authority`), and the objective
breaches were restored by the deterministic floor. Read the `draft_findings` step in the trace next
to the final report: that diff *is* the guardrail working.

## 7. Write down (your checkpoint)

- which of the ten tools you would give **approval semantics** first if you added one that acts,
  and what the approval record has to contain
- the budget you would set if the corpus were 500x bigger, and which budget (iterations, calls,
  tokens, cost) should stop it first — and why that order is not arbitrary
- what evidence you would need to *stop* using an agent here and go back to a pipeline
- how you would keep the tool payloads from becoming the reason a case costs $1.20
