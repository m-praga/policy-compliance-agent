# Lab 4 — Evals: an acceptance gate you would actually ship

Time: 2-3 hours. Goal: turn "it looks good" into a number, then turn that number into a **stop
switch**, then spend an hour trying to fool yourself with it.

```powershell
python -m pca eval --mode retrieval --label mine
python -m pca eval --ablations all
type .index\reports\eval_<label>_*.md        # per-case detail, including what was retrieved-but-not-gold
```

Reports land in `.index/reports/`; the machine-readable JSON sits next to each markdown file.

---

## 1. Three modes, one gate, and why the gate has to know which mode it is in

| mode | what runs | what it can honestly measure |
|---|---|---|
| `retrieval` | facts → rules → retrieve, **no model** | recall/precision/nDCG/MRR on the bundle |
| `workflow` | the 10-step pipeline | + verdict, severity, band, citation grounding, escalation |
| `agent` | the tool loop | same as workflow, at ~4-5x the token cost |

The gate is **mode-aware** (`measured_names` in `pca/eval/runner.py`): a retrieval-only run reports
`verdict_accuracy: skipped`, not `0.00`. A missing measurement reported as a failure is a lie in the
other direction from a fabricated pass, and it is worse in practice, because people start ignoring
the report.

## 2. The metrics, and the specific failure each one exists to catch

| metric | definition | the failure it catches |
|---|---|---|
| `recall@k` | fraction of gold clauses inside the top k | a clause the assessor needs was never shown → nothing downstream can cite it |
| `core_recall@k` | same, restricted to **must-find** clauses | full-gold recall is polluted by clauses no competent system would find at k=3 (see §4) |
| `precision@k` | fraction of the top k that is gold | a retriever that dumps everything: recall goes up, context budget dies |
| `nDCG@5` | position-weighted coverage | getting everything in eventually, in an order nobody can use |
| `MRR` | reciprocal rank of the first gold hit | burying the governing clause at rank 11. **Reported, not gated** — the model reads all 8, so first-hit position is not a system requirement here |
| `clause_f1` | P/R/F1 of *breached* clauses vs gold | over-citing and under-citing at once. On a `no_violation` case the target is **empty**: a clean file with nothing asserted scores 1.0, not 0/0 |
| `citation_validity` | share of asserted violations whose clause was retrieved **and** whose quote is in it | fabricated citations. Threshold is exactly 1.00: a fabricated citation is not a near miss |
| `verdict_accuracy` | violation / not-violation agreement | the binary the business actually runs on |
| `severity_within_1`, `band_within_1` | ordinal distance ≤ 1 in the published order | demanding exact band equality would measure label noise; demanding nothing would let `advisory` vs `referral` pass |
| `review_flag_accuracy` | expected vs actual escalation | both directions matter: under-flagging is a compliance failure, over-flagging kills the review queue |
| `superseded_citations` | **count**, maximum 0 | judging a 2026 case by a withdrawn threshold |
| `false_positive_cases`, `missed_cases` | counts, maxima 0 | case-level versions of the two errors that get you fined |

`LOWER_IS_BETTER` in `runner.py` marks the count metrics so the gate uses `<=`. This sounds trivial
and was not: the failure summary used to print `clause_f1 0.51>0.65` for a **failed** minimum
threshold, because the arrow came from the comparison instead of the metric's direction. A reader
of that line would have shipped it. Now the direction is derived and tested
(`test_gate_direction_is_derived_not_guessed`).

## 3. The shipped gate

```powershell
python -m pca config          # eval.acceptance
```

| metric | threshold | mode |
|---|---|---|
| `core_recall_at_5` | ≥ 0.75 | all |
| `core_recall_at_8` | ≥ 0.90 | all |
| `recall_at_8` | ≥ 0.80 | all |
| `clause_f1` | ≥ 0.65 | end-to-end |
| `verdict_accuracy` | ≥ 0.80 | end-to-end |
| `citation_validity` | = 1.00 | end-to-end |
| `severity_within_1` | ≥ 0.85 | end-to-end |
| `band_within_1` | ≥ 0.75 | end-to-end |
| `superseded_citations` | = 0 | all |

Measured on the current build, `workflow` and `agent` both pass with:

```
recall@1/3/5/8 = 0.21/0.54/0.71/0.80   must-find@5/8 = 0.90/0.94
clause P/R/F1 = 0.94/0.65/0.74   citation_validity = 1.00   verdict_acc = 1.00
severity_within_1 = 1.00   band_within_1 = 0.88   review_flag_acc = 1.00
false_positives = 0   missed = 0   superseded_citations = 0
```

Note the deliberate headroom. A gate set exactly at yesterday's measurement cannot tell you about
regression; it can only tell you about coincidence. And note what is *not* in the gate:
`recall@1`, `MRR`, `nDCG@5` — all reported, none required, because the pipeline consumes the whole
bundle.

## 4. The two things in this gate that are unusual, and why

**(a) The gate is on must-find, not full gold.** Full-gold `recall@5` is 0.71. Some gold clauses
appear nowhere in the case text: "root cause and thematic reporting" is raised by an experienced
assessor from the *pattern*, not from a customer's words, and QA-sampling clauses likewise. Gating
on them would measure the label set rather than the retriever, and would eventually be "fixed" by
stuffing the corpus with anything that shares words with a label. So both numbers are printed
side by side and the gate uses the subset a competent system must find. If the gap between them
grows, your labels are drifting from your corpus.

**(b) `recall@k` is measured on the real bundle.** The harness used to deepen its own retrieval to
`max(k_list)` so recall@10 would not be truncated, and then scored recall@8 on that longer list.
Because MMR selects a diverse set for its own depth, an 8-item list is **not** the first 8 items of
a 10-item list, and mode=retrieval reported must-find@8 = 1.00 for a pipeline that measured 0.81.
See `pca/eval/runner.py::_retrieval_for`. That single harness bug nearly changed a shipped
retrieval parameter — see the `rrf_k` comment in `config/settings.yaml`, which records the sweep
that was wrong and why.

## 5. Exercise: read an ablation table like an auditor

```powershell
python -m pca eval --ablations all
```

| label | R@1 | R@5 | R@8 | coreR@5 | coreR@8 | MRR | nDCG@5 | P@5 |
|---|---|---|---|---|---|---|---|---|
| `bm25_only` | 0.210 | **0.723** | **0.835** | 0.896 | 0.938 | 0.719 | 0.817 | 0.700 |
| `dense_only` | 0.179 | 0.604 | 0.706 | 0.750 | 0.750 | 0.635 | 0.686 | 0.600 |
| **`hybrid`** | 0.210 | 0.713 | 0.804 | **0.896** | **0.938** | **0.838** | 0.809 | 0.700 |
| `hybrid_no_rerank` | 0.179 | 0.700 | 0.773 | 0.875 | 0.875 | 0.594 | 0.758 | 0.700 |
| `hybrid_no_filters` | 0.210 | 0.688 | 0.804 | 0.896 | 0.938 | 0.775 | 0.790 | **0.744** |
| `hybrid_no_rule_prior` | 0.179 | 0.713 | 0.804 | 0.896 | 0.938 | 0.744 | 0.784 | 0.700 |
| `single_query` | 0.210 | 0.679 | 0.829 | 0.750 | 0.938 | 0.830 | 0.773 | 0.675 |

Questions to answer in writing, then check yourself against the claims below:

1. Which component would you *remove* if you had to ship tomorrow with half the code? (Look for
   rows that tie or beat the shipped config on the gated metrics — `bm25_only` ties must-find
   coverage and beats R@5 by 1 point, while losing 12 points of MRR. So the dense channel is
   currently earning *position*, not coverage, and you should say exactly that rather than
   "hybrid is better".)
2. Which row makes you suspicious of your own metric? (`hybrid_no_filters`: precision **up**,
   recall down. Metadata filtering is defensible on applicability grounds, not on P@5.)
3. Which row shows a component that is load-bearing only for *depth*? (`hybrid_no_rerank` and
   `hybrid_no_rule_prior`: coverage at 8 falls, R@5 barely moves.)
4. Which ablation is the one you would re-run after every change to `rules.yaml`?
   (`single_query` — the third view is built out of rule language, so a rule edit changes what the
   ablation is measuring. The name matters too: the row used to be called `multi_query` when the
   feature was off. An ablation must be the *removal* of what you ship, or it stops being an
   ablation.)

Adding one is ten lines: a name, a one-line description in `ABLATIONS`, and a mutator that changes
a fresh runtime. The table and the `--ablations` CLI pick it up automatically.

## 6. Exercise: prove the guardrails are load-bearing, not decorative

```powershell
python -m pca --set llm.mock.overclaim=true --set llm.mock.invent_citations=true eval --mode workflow --label lying
python -m pca --set llm.mock.invent_citations=true --set guardrails.unsupported_clause_action=repair eval --mode workflow --label lying_repair
```

| config | citation_validity | clause_f1 | false_positives | review_flag_acc | gate |
|---|---|---|---|---|---|
| shipped (`reject`) | 1.00 | 0.74 | 0 | 0.50 | **PASS** |
| `repair` | 0.55 | 0.51 | 1 | 0.75 | FAIL |

Two conclusions you can only get from running it:

- with the shipped setting, a *lying* model still produces a passing, checkable run — its invented
  violations are downgraded to `indeterminate` and flagged, its real breaches are restored by the
  deterministic floor, and the cost shows up as over-escalation (`review_flag_acc` 0.50). That is
  the correct direction to fail in.
- one config word (`reject` → `repair`) turns the same model into a system with a fabricated breach
  in a customer-facing artefact. **A guardrail whose action is configurable is two designs**, and
  you should have measured both.

## 7. Golden-set hygiene (the part that decides whether any number above means anything)

`data/eval/golden_eval_set.jsonl`, 8 examples. Every example carries: `case` (with `case_id`),
`gold_clauses`, `core_clauses`, `expected` (verdict/severity/band/must_flag_for_review), and a
`notes` field explaining the label like you would to a new hire.

The rules, all of them broken at least once during this project:

1. **No leakage.** `check_no_leakage()` raises if an eval case id exists in the precedent index —
   "historical similarity" to the answer key is the quietest possible way to fail an audit. Run
   `index --rebuild` and it checks. There is a test.
2. **A negative control.** `EVAL-2026-06` looks bad and is clean. Without it you cannot tell a
   working system from one that flags everything, and a system that flags everything is treated as
   noise inside a month.
3. **A version trap.** `EVAL-2026-08` is the case the superseded v3.9 clause would misjudge. Its
   `expected.must_flag_for_review` was written `false` at first — because I reasoned from the
   wrong version, the same error the case is designed to catch. The fix is in the label file with a
   note, because a labelling mistake you do not record will be re-made.
4. **Labels must be reachable.** Two clauses in the corpus initially had **no control rule at all**
   (`EVAL-2026-07`'s gold set), so the control-language query view could never name them and an
   ablation concluded that multi-query retrieval was bad. If a metric is failing, check whether the
   system could have succeeded before you "fix" the system.
5. **Some things are deliberately not encoded.** `DSH-4.2` (remediation must be adequate) has no
   rule in `rules.yaml`, and the file says why: adequacy is a judgement, and a rule that pretends
   otherwise (an earlier version tested `paid_amount_usd > 0`, i.e. "a payment happened") manufactures
   a violation on every file where a claim was paid. **An eval set that only tests what code already
   checks will never tell you where the code should end.**

## 8. Exercises, in increasing value

1. **Add a golden case** from the historical archive: pick one where two domains interact, write the
   gold clauses and the note, and watch which of the five retrieval components starts failing.
2. **Add a gate metric** you would defend to a review board — e.g. `false_positive_cases: 0` (it
   already exists as a count metric; put it in `eval.acceptance` and see whether the build passes).
3. **Make the gate lie**, deliberately: flip a `>=` to `<=`, or remove `superseded_citations` from
   `LOWER_IS_BETTER`, and confirm the test suite catches it. If it doesn't, add the test — the gate
   is the one component where a *silent* wrong answer is worse than a crash.
4. **Change the gate's k** from 8 to 5 and re-run all three modes. Explain in one paragraph why the
   bundle size and the gate must move together.
5. **Split the golden set** into "seen while tuning" and "never looked at", re-tune on the first,
   and report the second. This is the exercise I did not do, and the honest limitation of every
   number in this repo: the knobs were tuned against all 8 cases, so treat the measured margins as
   optimistic, not as a generalisation claim.

## 9. Write down (your checkpoint)

- the acceptance threshold you would put on `review_flag_accuracy`, and which direction you would
  allow it to fail in
- the first thing you would do when must-find@8 passes but humans disagree with 20% of verdicts
  (hint: the answer is not "add data")
- which number in this lab you trust least, and the cheapest experiment that would tell you whether
  you are right to distrust it
