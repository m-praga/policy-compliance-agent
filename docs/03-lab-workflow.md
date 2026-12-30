# Lab 2 — Workflows: a DAG with retries, a budget, guardrails, and a resumable log

Time: 2-3 hours. Goal: understand why a **pipeline you can enumerate** beats an agent for this
problem, and learn exactly where a pipeline is brittle — by breaking this one, in six ways that
each produce a different error message.

The workflow is the default mode. `pca/workflow/engine.py` is a ~400-line DAG runner that knows
nothing about insurance; `pca/workflow/steps.py` knows nothing about scheduling. That separation
is the thing worth stealing for your next project.

```powershell
python -m pca assess data/intake/CASE-2026-0142.json --trace
```

```
step                      status     attempts        ms  keys
classify                  ok                1         7  classify_method,domains,policy_hints
extract_facts             ok                1        16  clause_boost,facts,rule_checks
retrieve_precedents       ok                1        13  precedents
retrieve_policy           ok                1        50  context
assess                    ok                1         4  draft,draft_findings
verify                    ok                1         2  guardrail_flags,verified_findings
critique                  ok                1         2  critique,critique_flags
penalty                   ok                1         1  aggravating,mitigating,penalty
assemble                  ok                1         1  assessment
report                    ok                1        12  artifacts,report_markdown
```

Ten steps, five phases, one artefact. End to end on the offline stack: 240-460 ms per case.

---

## 1. Read the graph before you read the steps

```powershell
python -m pca graph
```

```
workflow 'case-assessment' — max_workers=2, inputs=['case']
  wave 0: classify, extract_facts, retrieve_precedents
  wave 1: retrieve_policy
  wave 2: assess
  wave 3: verify
  wave 4: critique, penalty
  wave 5: assemble
  wave 6: report
```

Each step declares `requires` / `produces` **state keys**, and the engine schedules by
*producer step name*. Three properties fall out of that, and all three are enforced at
construction time rather than at 2am in production:

- dependencies are declared as data, so waves — the concurrency plan — are derived, not
  hand-written. `retrieve_precedents` needs only `case`, so it runs in wave 0 alongside
  classification; it does not queue behind policy retrieval for no reason.
- a key produced twice is an error (`produced by both X and Y`); a key consumed and never
  produced is an error (`nothing produces ...`); a cycle is an error with the cycle printed.
- caller-supplied inputs are **declared** (`Workflow(inputs=["case"])`), so "the caller will
  obviously provide `case`" is written down instead of being folklore.

This is the cheapest reliability win in the whole project: no orchestrator library, and the graph
cannot be malformed at runtime.

## 2. What each step is for (and what it is not allowed to do)

| step | phase | why it exists | what it must not do |
|---|---|---|---|
| `classify` | intake | keyword → domains → policy hints, so retrieval can scope | it may narrow ranking, never filter *hard*: `filters.policy_ids` stays empty so a misclassification cannot hide the governing clause |
| `extract_facts` | intake | normalise facts, run the 30 control checks, build the rule prior | it may not guess a missing fact; untestable rules say `fact_unavailable` |
| `retrieve_policy` | retrieval | the 8-clause bundle + injection of clauses a fired control check needs | it may not drop a clause because its own classifier disagreed |
| `retrieve_precedents` | retrieval | 3 comparable adjudicated cases, for quantum | they are not authority for a breach |
| `assess` | generate | the model's per-clause judgement, one row per clause | it may not do arithmetic, and it may not invent a clause id |
| `verify` | guardrail | citation + quote verification, deterministic veto, floor | it may not delete a fired objective check |
| `critique` | generate | second pass looking for missed clauses and over-reach | **optional**: its failure must not sink the run |
| `penalty` | score | published penalty model arithmetic, aggravating/mitigating from facts | the model does not pick the number |
| `assemble` | assemble | build the `Assessment`, route to human review | routing is config-driven, not the model's confidence alone |
| `report` | assemble | markdown + JSON artefacts | a finding nobody can read is a finding nobody can defend |

## 3. Exercise: break it six ways

Do these in order and record the error text. Each is a real mistake someone makes while
extending a pipeline, and the point of the exercise is that **none of them produces a wrong
answer** — they all produce a loud, early, specific failure.

1. **Two producers.** Duplicate `Step("classify", ...)` under another name producing `domains`.
   → `ValueError: 'domains' produced by both ...`
2. **Orphan input.** Add `Step("x", ..., requires=("policy_ids",))` — nothing produces it.
   → `ValueError: nothing produces ...` (not a `KeyError` inside a worker thread)
3. **Self-dependency.** Make a step require a key it produces. → rejected as its own output.
4. **A mandatory step that always fails.** Make `step_retrieve_policy` raise. Expect 2 attempts
   with backoff, then `StepFailure`, and **no artefact**. Then do the same to `step_critique`
   (`optional=True`) and watch the run finish with the step recorded as `skipped` — recorded, not
   silently omitted: "we tried and gave up" has to be distinguishable from "we never looked".
5. **A lying step.** Make `step_assess` return `{"draft": None}` without `draft_findings`.
   → the engine rejects a step that did not deliver its declared keys, instead of poisoning
   state with `None` and failing three steps later.
6. **A slow step.** Set `--set workflow.step_timeout_seconds=0.001` and the cooperative timeout fires
   on the first step that cannot beat it — retrieval, in practice — and the run aborts naming the
   culprit:

   ```
   StepFailure: step 'retrieve_policy' failed after 2 attempt(s): retrieve_policy exceeded 0.0005s
   ```

   Then run `python -m pca graph` and read the `budget_s` column: `assess` and `critique` get 2x, because
   they are the steps that talk to a model, and everything else gets the configured value.

   That column is a fix, not a feature. `workflow.step_timeout_seconds` used to be passed to only two
   of the ten steps; the other eight silently kept `Step`'s 120-second default, so tightening the
   budget to contain a hung retrieval thread did exactly nothing. **A budget applied to the steps you
   remembered is not a budget** — and the config comment that described it ("per-step wall-clock
   budget") was the lie that made the bug invisible. Now every step gets it explicitly, and
   `test_every_step_honours_the_configured_step_budget` asserts the whole table.

```powershell
python -m pca --set workflow.step_timeout_seconds=0.0005 assess data/intake/CASE-2026-0142.json
python -m pca graph
```

## 4. Exercise: add a step, end to end

Add a `check_repeat_pattern` step that looks up whether this agent/branch appears in the
historical archive more than once, and feeds an aggravating factor. Requirements, in the order
that matters:

1. write the function so it returns **only** its declared keys (`repeat_pattern`, and nothing else
   implicitly);
2. declare `requires=("case", "facts")` and `produces=("repeat_pattern",)`;
3. decide honestly whether it is `optional` (a lookup service being down should not stop an
   assessment) and say why in the commit message;
4. put it in a wave that does not serialise the pipeline — check `order()` before and after;
5. make `step_penalty` consume it and add a line to the penalty rationale;
6. add a test that a *missing* lookup degrades to `repeat_pattern=False`, not to an exception.

Then run `pytest -q` and `python -m pca eval --mode workflow`. If the verdict metrics moved,
you changed behaviour — which is fine, but now you know, which is the entire point of having the
gate.

## 5. Exercise: checkpoints, resume, and the bug that was waiting there

```powershell
python -m pca assess data/intake/CASE-2026-0163.json --run-id lab3-demo
python -m pca assess data/intake/CASE-2026-0163.json --run-id lab3-demo --resume --trace
# log: resuming run lab3-demo from checkpoint (10 steps already done)
```

Resuming must not re-run finished work — that is the reason checkpoints exist when a step costs
money or latency. Two traps, and I hit both:

- **Live input beats the snapshot.** A checkpoint is JSON, so `case` comes back as a dict; the
  engine overwrites the snapshot's `case` with the caller's live object, because 10 steps would
  otherwise need to defend against their own input type depending on how the run started.
- **Everything a step *produced* still comes from the snapshot** — including `assessment`,
  `context` and `facts`, which are pydantic models. So a resumed run started with dicts in those
  keys and died at `assessment.latency_ms = ...`:
  `AttributeError: 'dict' object has no attribute 'latency_ms'`.
  The fix is one coercion at the boundary (`pca/workflow/assessment.py::_typed`), *not* defensive
  code in every step, and *not* teaching the engine about domain types — if the engine knows what
  an `Assessment` is, you can never reuse it for anything else.

Note what caught this: adding `--resume` to the CLI and running it once. The engine's own unit
tests never saw it, because they use plain dicts and cannot exhibit a typing bug that only
appears with real models. **A feature you have only ever run inside a test is a feature you have
not run.**

## 6. Guardrails: the vocabulary of "this is not allowed"

`verify` and the deterministic floor raise flags; the report prints them and the eval counts them.
Run the two mock switches that make the model misbehave in the two ways real models do:

```powershell
# 1. overclaim: breach for every retrieved clause, ignoring fired=false
#    invent_citations: cite clause ids that were never retrieved
python -m pca --set llm.mock.overclaim=true --set llm.mock.invent_citations=true assess data/intake/CASE-2026-0142.json
python -m pca --set llm.mock.overclaim=true --set llm.mock.invent_citations=true eval --mode workflow --label misbehave
```

Measured, with the same lying model:

| config | citation_validity | clause_f1 | false_positives | review_flag_accuracy | gate |
|---|---|---|---|---|---|
| `unsupported_clause_action: reject` (shipped) | **1.00** | **0.74** | **0** | 0.50 | **PASS** |
| `unsupported_clause_action: repair` | 0.55 | 0.51 | 1 | 0.75 | FAIL |

Read the shipped row carefully, because it is the whole philosophy of this layer: the lying model
is converted into a **noisy but checkable** run. Every unverifiable violation was downgraded, so
`citation_validity` stayed at 1.00 and no false positive reached the report; the cost was
`review_flag_accuracy 0.50` — every clean case became a human-review case. Over-escalation is the
failure direction you want. Under `repair`, confidence was capped instead of the assertion being
refused, one fabricated breach survived into a customer-facing artefact, and the gate failed.

Flags you should be able to name from memory:

| flag | trigger | action |
|---|---|---|
| `hallucinated_citation` | violation cites a clause not in the bundle | → `indeterminate` + blocking flag (shipped) or confidence cap |
| `quote_repaired` | quoted text is not in the clause | replaced with the best real sentence from the clause |
| `guidance_as_finding` | breach cites a non-binding clause | → `no_violation` |
| `contradicted_rule_check` | a fired objective check the draft ignored | finding re-added, with a flag |
| `invented_authority` | violation cites a rule the engine tested and did **not** fire | → `indeterminate` + blocking |
| `all_indeterminate` | every finding failed verification | run-level flag: "nothing provable", not "clean" |
| `dropped_objective_breach` | hand-edited artefact lost a fired check | floor restores it + forces review |

`invented_authority` is the one worth remembering: real clause id, real rule id, plausible prose —
and the engine had already evaluated that rule on verified facts and rejected it. It is the most
convincing bad output a grounded pipeline can produce, so it gets a veto rather than a lower
confidence.

## 7. Escalation triggers, as sentences you would say out loud

`route_to_human_review` (`pca/workflow/steps.py`) is config-driven and the model does not vote:

- verdict is `indeterminate` — the facts or clauses were insufficient
- severity is `critical` — senior sign-off
- confidence below `workflow.confidence_review_threshold` (0.62)
- penalty above `workflow.auto_penalty_max_usd` (USD 25,000)
- any blocking guardrail flag (lists the codes)
- the case's own conduct is regulator-reportable — **derived from rule tags, never from
  severity=critical**
- a superseded clause was cited
- a violation carries no verified quote

There used to be a ninth: "a comparable precedent was notified to the regulator". It fired on
ordinary timeliness cases because in a conduct corpus most precedents were notified to someone —
`review_flag_accuracy` was 0.38. What a precedent did is evidence about **quantum**, not a
procedural trigger for *this* case. Removing it is in the code as a comment, because the reason a
rule is *absent* is as important as the reason one is present.

## 8. Write down (your checkpoint)

- which step you would make `optional` in a production version, and what silently degrades if it
  is down for a day
- where the retry/backoff policy is wrong for a real LLM (hint: `max_attempts=2` on a 429 vs a
  400 — one is retryable, one is a bug in your prompt)
- what your team would do differently if the review queue rejected 40% of escalations as noise,
  and which metric you would look at first
