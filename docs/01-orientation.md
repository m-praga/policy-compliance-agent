# Lab 0 — Orientation: read the corpus before you read the code

Time: 60-90 minutes. Goal: make the design decisions **on paper**, then discover that the corpus
already made most of them for you.

Do not read `pca/` yet. The skill being practised here is not Python, it is *architectural
judgement under incomplete information* — the thing the exam actually probes. Guess first,
then check. Where you were wrong, that gap is the lesson.

---

## 1. What is in the box

```powershell
python -m pca inspect
python -m pca config            # effective config, after env overrides
```

| | count | where |
|---|---|---|
| policy documents | 9 | `data/raw/policies/*.md` |
| clause records / chunks | 69 | one chunk per clause (default chunker) |
| historical adjudicated cases | 33 | `data/raw/cases/*.jsonl` |
| open intake cases (no verdict) | 3 | `data/intake/*.json` |
| golden eval examples | 8 | `data/eval/golden_eval_set.jsonl` |
| deterministic control checks | 30 | `config/rules.yaml` |

Read two policies and one historical case in full before going further:

```powershell
type data\raw\policies\02-claims-handling-standard.md
type data\intake\CASE-2026-0142.json
```

Then open one adjudicated case and read `adjudication`. Notice what the humans recorded:
substantiated yes/no, severity, cited clauses, penalty band, whether the regulator was told,
and a `reasoning` paragraph. That structure is the target output of your system — you are
being asked to reproduce a document that already exists in 33 copies.

## 2. The eight properties of this corpus that dictate the architecture

Write down, for each, what it forces you to build. Then compare with the list below.

1. Clauses have **stable identifiers** (`CLM-3.4`) and a regulator will ask you to quote them.
2. Policies are **versioned and effective-dated**; one clause exists in two versions with
   different numeric thresholds, and the older one is marked `superseded`.
3. Rules are **scoped** by jurisdiction and product line.
4. Some thresholds are **hard numbers** (2 business days, 15 calendar days, USD 25,000).
5. Some obligations are **qualitative** ("advice must be suitable", "remediation must be
   adequate") and cannot be reduced to a threshold without inventing facts.
6. Precedent is **persuasive, not binding** — similar past outcomes inform quantum, not guilt.
7. Some documents are **guidance, not obligation** (service-level targets, internal playbooks).
8. The customer's words and the policy's words **do not share a vocabulary**.

My answers, for comparison:

| # | Property | Consequence |
|---|---|---|
| 1 | Citations are auditable | chunk per clause, carry `clause_no`/`policy_id`/`version` in metadata, verify every quote against the retrieved text |
| 2 | Versioning | `status`/`effective_date` filters; superseded text stays **indexed** but is filtered by default so a stale threshold cannot be cited; `superseded_citations` is a gate metric that must be 0 |
| 3 | Scoping | metadata filter **before** scoring: wrong-jurisdiction text is not "less relevant", it is inapplicable |
| 4 | Numeric thresholds | extract facts into typed values and evaluate in code (`config/rules.yaml`). A model that is asked to do date arithmetic will be confidently wrong |
| 5 | Qualitative obligations | retrieval + model judgement, but the clause is *deliberately not encoded as a rule* — see `rules.yaml`, DSH-4.2, and Lab 4's "what not to encode" |
| 6 | Precedent | retrieve 3 similar cases for quantum/calibration, never as authority for a breach; `regulator_notified` on a precedent is **not** a routing trigger (measured: it made review flagging fire on 62% of ordinary cases) |
| 7 | Guidance vs obligation | `binding`/`is_guidance` metadata; the guardrail refuses a violation finding whose clause is guidance, while retrieval still returns it (OPS-2.7 is a live trap for you, not a bug) |
| 8 | Vocabulary gap | hybrid retrieval (BM25 + dense) + query expansion, and a third query view written *in policy language* by the rule engine |

If your paper design differs on 4, 5 or 7, that is worth an hour of thought — those three are
where a plausible-looking RAG demo fails an audit.

## 3. Where the traps are planted

These are deliberate. Finding them by yourself is the exercise; the answers are at the end.

- **T1** — `OPS-2.7` is `active`, well-written, and quotable, but `binding: false`. A system
  that cites it as a breach has invented an obligation the agency never made.
- **T2** — a claims clause exists in v3.9 (`acknowledge within 3 business days`) and v4.2
  (2 days). A 2026 case must be judged by 4.2. `EVAL-2026-08` is built for exactly this.
- **T3** — `EVAL-2026-06` looks like a bad case and is not. It is the negative control: the
  only correct answer is a clean `no_violation` with **no** penalty and **no** human review.
- **T4** — the corpus contains a case narrative where a control check *passes* (payment made
  within the deadline) and another check on the same clause fires. If your prompt or your tool
  hands the model clause ids without the `fired: false` boolean, it will breach both.
- **T5** — some gold clauses in the golden set are named nowhere in the case text (root-cause
  reporting, QA sampling). A metric that demands them at rank 3 measures your label set, not
  your retriever. This is why the gate is on `core_recall` (must-find) and full-gold recall is
  reported alongside it rather than gated.

<details><summary>Answers / what the shipped system does about each</summary>

- T1: `guardrails.verify_findings` turns a violation citing `is_guidance` into `no_violation`
  with a `guidance_as_finding` flag (`tests/test_guardrails.py`).
- T2: `RetrievalFilters(statuses=["active"])` by default; `Assessment.cites_superseded()` is
  checked in routing and in the gate. `python -m pca eval --mode workflow` reports
  `superseded_citations=0`.
- T3: `tests/test_end_to_end.py::test_the_near_miss_file_stays_clean` asserts verdict,
  zero penalty, and no blocking flags.
- T4: `MockLLM(overclaim=True)` is exactly this failure, on a switch. Run it and read the flags.
- T5: `eval.acceptance` gates `core_recall_at_5/at_8`, and `docs/05-lab-evals.md` shows the
  two numbers side by side and explains the gap.

</details>

## 4. Decide these on paper (one line each), then check the code

1. What is a chunk, and what does it carry?
2. What are the *inputs* to the model, exactly — and what is deliberately excluded?
3. Which decisions are made in Python and which by the model? (Wrong answer here is the most
   common architectural failure in this domain.)
4. What makes a finding admissible? What happens to one that is not?
5. When does the system refuse to answer and hand it to a person? Name the triggers as
   sentences you would say out loud to a regulator.
6. What does "good" mean, quantitatively, and what is the cheapest measurement that would
   tell you it got worse?
7. Where does cost land, and which knob moves it most?

## 5. Check your guesses

```powershell
python -m pca demo                              # the whole system, one shot
python -m pca facts data/intake/CASE-2026-0142.json    # what code knows before any model runs
python -m pca retrieve data/intake/CASE-2026-0142.json # what the model is allowed to see
python -m pca assess data/intake/CASE-2026-0142.json --mode workflow --trace
```

`facts` before `retrieve` is the order of the system: 30 control checks are evaluated on
normalised facts, 5 fire, and only then does anything reach a model. If your instinct was
"put the case and the policy in a prompt and ask", run those two commands and sit with the
difference.

## 6. Write this down (your CCAR-P checkpoint)

Half a page, in your own words:

- the boundary between deterministic work and model work, and **why the line is where it is**
- the three failure modes you expect in production and the mechanism that catches each
- one thing you would change if the corpus were 100x bigger, and what breaks first
- one thing you would change if the regulator demanded 100% recall, and what it costs

Keep it. Lab 4 asks you to defend it against measured numbers, and `docs/06` is a worked
example of the same argument.
