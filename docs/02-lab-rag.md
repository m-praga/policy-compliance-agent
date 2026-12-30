# Lab 1 — RAG: chunking, hybrid retrieval, and measuring both

Time: 2-3 hours. Goal: stop guessing that retrieval is "good enough" and start **measuring the
bundle the model actually reads**. Everything below is reproducible with the offline stack —
no API key, no network, same numbers on your machine.

```powershell
python -m pca index --rebuild        # default: strategy=clause, 69 chunks
python -m pca eval --mode retrieval --label baseline
```

Baseline you should reproduce (mode=retrieval, 8 golden cases):

```
recall@1/3/5/8  = 0.21/0.54/0.71/0.80    must-find@5/8 = 0.90/0.94
MRR=0.838  nDCG@5=0.809  P@5=0.700  gate: PASS
```

---

## 1. What "retrieval" means here, and why the definitions matter

Three lists, and the pipeline only ever reads one of them:

| name | built by | size | used for |
|---|---|---|---|
| candidate pool | BM25 and dense, each top-24 | 24 + 24 | inputs to fusion |
| fused ranking | RRF over the two lists | up to 24 | inputs to rerank |
| **the bundle** | `k_final=8` after structural rerank + MMR | **8** | **the model's entire world** |

Every recall number in this repo is computed against the bundle, because a clause that is not
in the bundle cannot be cited — `recall@k` beyond the bundle size measures the retriever's
athleticism, not the system's behaviour. Two consequences that bit me:

- **The harness must not use a longer list than the pipeline.** The eval harness used to deepen
  its own bundle to 10 so that `recall@10` would not be truncated, and then scored `recall@8`
  on that 10-item list. MMR selects a diverse set *for its own depth*, so the first 8 items of
  a 10-item selection are **not** the 8-item selection. Result: `must-find@8 = 1.00` reported
  for a pipeline that measured `0.81` with its own bundle — a gate passing because the measuring
  stick was longer than the thing measured. Fixed in `pca/eval/runner.py::_retrieval_for`; the
  numbers above are the honest ones.
- **`recall@1` of 0.21 is not a failure.** The pipeline hands the model 8 clauses; asking which
  single clause came first is a ranking-research question, not a system requirement. Report it,
  do not gate on it.

## 2. Exercise: chunking is a retrieval decision, not a formatting decision

Re-index with each strategy and score it. Do not read the chunker code first — predict the
table, then run it.

```powershell
python -m pca index --rebuild --strategy clause
python -m pca eval --mode retrieval --label chunk_clause
python -m pca index --rebuild --strategy fixed
python -m pca eval --mode retrieval --label chunk_fixed
python -m pca index --rebuild --strategy clause_with_context
python -m pca eval --mode retrieval --label chunk_ctx
python -m pca index --rebuild --strategy clause      # put it back
```

What I measured, so you can compare against your run:

| strategy | chunks | avg chars | distinct clauses | multi-clause chunks | R@1 | R@5 | R@8 | must-find@5 | must-find@8 | MRR | nDCG@5 | P@5 | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `clause` | 69 | 580 | 65 | 0 | 0.210 | **0.713** | 0.804 | **0.896** | **0.938** | **0.838** | **0.809** | **0.700** | **PASS** |
| `fixed` (900/150) | 58 | 852 | 32 | 23 | 0.154 | 0.381 | 0.406 | 0.542 | 0.542 | 0.688 | 0.466 | 0.415 | FAIL |
| `clause_with_context` | 69 | 696 | 65 | 0 | 0.210 | 0.656 | **0.835** | 0.708 | 0.938 | 0.833 | 0.774 | 0.650 | FAIL |

Three findings, in decreasing order of surprise:

1. **`fixed` is not "slightly worse", it is a different failure class.** 33 points off R@5. 23 of
   its 58 chunks straddle clause boundaries, so only 32 of 65 clause ids can ever be *the*
   retrieved chunk. In this domain a chunk that cannot be cited is not a chunk, it is noise:
   the citation check needs one clause per chunk to verify a quote at all. Fixed-size chunking is
   right for undifferentiated prose, not for a numbered rulebook.
2. **Adding context made depth better and the top worse.** `clause_with_context` prepends the
   section/policy preamble: R@8 up (0.804 → 0.835), R@5 down 6 points, must-find@5 down 19.
   The preamble tokens are shared by every clause in a section, so they are exactly the tokens
   that cannot discriminate between siblings — and they dilute the terms that can. On a gate set
   at 5, adding context *fails*. Same bundle size, same clauses, opposite conclusion.
3. **Chunk count was not the variable.** `clause` and `clause_with_context` produce the same 69
   chunks; the only difference is 116 characters of preamble each. If your mental model of
   chunking is "how many pieces", this table is the correction.

## 3. Exercise: which channel is doing the work?

```powershell
python -m pca eval --ablations all
```

| label | R@1 | R@5 | R@8 | coreR@5 | coreR@8 | MRR | nDCG@5 | P@5 |
|---|---|---|---|---|---|---|---|---|
| `bm25_only` | 0.210 | **0.723** | **0.835** | 0.896 | 0.938 | 0.719 | 0.817 | 0.700 |
| `dense_only` | 0.179 | 0.604 | 0.706 | 0.750 | 0.750 | 0.635 | 0.686 | 0.600 |
| **`hybrid`** (shipped) | 0.210 | 0.713 | 0.804 | **0.896** | **0.938** | **0.838** | 0.809 | 0.700 |
| `hybrid_no_rerank` | 0.179 | 0.700 | 0.773 | 0.875 | 0.875 | 0.594 | 0.758 | 0.700 |
| `hybrid_no_filters` | 0.210 | 0.688 | 0.804 | 0.896 | 0.938 | 0.775 | 0.790 | **0.744** |
| `hybrid_no_rule_prior` | 0.179 | 0.713 | 0.804 | 0.896 | 0.938 | 0.744 | 0.784 | 0.700 |
| `single_query` | 0.210 | 0.679 | 0.829 | 0.750 | 0.938 | 0.830 | 0.773 | 0.675 |

Read it as *which component earns its complexity*:

- **BM25 alone is close to hybrid on coverage** (its R@5 is 1 point *higher*), and 12 points worse
  on MRR. So the dense channel — a hashing bag-of-words, not a trained model — is earning
  *position*, not coverage. Write the sentence before you defend the component.
- **Reranking earns depth**: without it, MRR 0.838 → 0.594 and must-find@8 0.938 → 0.875.
- **Filters cost precision and buy relevance.** `hybrid_no_filters` has the *best* P@5 (0.744)
  and worse R@5. Why? The superseded/draft clauses it lets back in are lexically excellent and
  happen to be listed in one gold set. Precision going up while correctness goes down is the
  signature of a metric that is not the thing you care about. This is the row to talk about in a
  review, not to hide.
- **Multi-query is load-bearing**: one blended query instead of three views costs must-find@5
  0.896 → 0.750. See below for how I got that measurement wrong first.

## 4. The knobs, and what each one is actually connected to

```powershell
python -m pca --set retrieval.k_final=6 eval --mode workflow
python -m pca --set retrieval.rerank_weight=1.0 search "claim paid late" -k 8
python -m pca --set retrieval.multi_query=false eval --mode retrieval
python -m pca config                      # effective values, after overrides
```

- `k_final` (8): must-find@5 0.77 at 6, 0.90 at 7 and 8, 0.90 at 10 while R@5 falls to 0.69.
  The 7th/8th slots carry 13 points of must-find coverage.
- `rerank_weight` (0.35): the structural prior's share of a 0..1 relevance scale. At 1.0 the
  bonuses outvote term matching; the prior is a *direction*, not a verdict.
- `rrf_k` (60): the temperature of rank fusion. Raising the weak channel's weight makes things
  **worse** (must-find 0.83/0.94 at `dense=0.75`), and between 0.2 and 0.5 the dense weight does
  *nothing at all* at `rrf_k=60` — byte-identical rankings. RRF is deliberately insensitive to
  channel weights; know which knob reaches the ordering before you turn one.
- `multi_query` (true): three views — allegation, narrative, and **control language** written by
  the rule engine. The third view is the one that finds clauses nobody named. It was off by
  default for most of this project's life because the first ablation said it lost 9 points; that
  ablation was measuring a control view built from rule *rationale* text (the same sentence
  repeated 30 times) on a corpus where two clauses had no rule at all. **An ablation is only as
  trustworthy as the component it ablates, and a number that flatters your design deserves the
  same suspicion as one that contradicts it.**

## 5. Break it properly (pick two)

1. **Kill the vocabulary bridge.** `--set retrieval.fusion=weighted --set retrieval.weighted.sparse=0.0`
   and watch which cases fall off. Then explain why pure-dense loses the numeric thresholds.
2. **Poison the metadata.** Edit a policy's `jurisdiction` to a code that no case uses and
   re-index. Which cases lose their governing clause, and does the failure look like an outage
   or like a clean no-violation? (It should be loud; if it is silent, that is a real bug to fix.)
3. **Make the superseded version the only active one** in `02-claims-handling-standard.md`,
   re-index, and run `python -m pca eval --mode workflow`. The gate must still report
   `superseded_citations=0` — the guardrail is on *citations*, not on your data being correct.
4. **Over-retrieve.** Set `k_final=20` and re-run `--mode workflow`. Verdict metrics will not
   improve and `citation_validity` may drop: a bigger bundle is more room for the model to cite
   something it should not have. Cost goes up on every case with a paid model.
5. **Break the harness, not the system**, and see whether you notice: change
   `_retrieval_for`'s depth back to `max(k_list)` and compare `must-find@8` in mode=retrieval
   against mode=workflow. Reproducing that discrepancy is the most useful 20 minutes in this lab.

## 6. Write down (your checkpoint)

- the chunk boundary you would choose for a corpus of **unstructured** complaint letters, and
  what breaks in the citation check when you are wrong
- the one retrieval metric you would put on a dashboard, and the one you would *not* trust
- what you would re-measure first when you swap `LocalHashEmbedder` for a real model
  (answer: the fusion weights, then `rrf_k`, then the whole rerank)
