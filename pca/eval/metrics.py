"""Retrieval and judgement metrics. Pure functions, no I/O, unit-tested.

Metric selection is a design decision, so each one is annotated with what it catches and what it
hides. The trap is reporting a single number: accuracy on a corpus where 80% of cases have
"timeliness" somewhere in them tells you nothing.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..models import BAND_ORDER, SEVERITY_ORDER


def _norm(refs: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for ref in refs or []:
        text = str(ref).strip().upper()
        if text and text not in seen:
            seen.append(text)
    return seen


def recall_at_k(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """Fraction of gold clauses inside the top k. Catches retrieval misses — the failure that makes
    every downstream number meaningless, because a model cannot cite a clause it was never shown."""
    gold_set = set(_norm(gold))
    if not gold_set:
        return 1.0
    hits = len(gold_set & set(_norm(ranked[:k])))
    return round(hits / len(gold_set), 4)


def precision_at_k(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """Useful only in pairs with recall: it catches a retriever that dumps everything (high recall,
    useless precision, blown context budget)."""
    window = _norm(ranked[:k])
    if not window:
        return 0.0
    gold_set = set(_norm(gold))
    if not gold_set:
        return 1.0 if not window else 0.0
    return round(len(gold_set & set(window)) / len(window), 4)


def hit_rate(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    gold_set = set(_norm(gold))
    if not gold_set:
        return 1.0
    return 1.0 if gold_set & set(_norm(ranked[:k])) else 0.0


def mrr(gold: Sequence[str], ranked: Sequence[str]) -> float:
    """Reciprocal rank of the first gold hit. Punishes burying the governing clause at rank 11."""
    gold_set = set(_norm(gold))
    if not gold_set:
        return 1.0
    for index, ref in enumerate(_norm(ranked), start=1):
        if ref in gold_set:
            return round(1.0 / index, 4)
    return 0.0


def ndcg_at_k(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """Binary-relevance nDCG. Rewards putting *all* the needed clauses near the top, not just one."""
    gold_set = set(_norm(gold))
    if not gold_set:
        return 1.0
    dcg = 0.0
    for index, ref in enumerate(_norm(ranked[:k]), start=1):
        if ref in gold_set:
            dcg += 1.0 / math.log2(index + 1)
    ideal_n = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return round(dcg / idcg, 4) if idcg else 0.0


def prf(predicted: Sequence[str], gold: Sequence[str]) -> tuple[float, float, float]:
    """Precision / recall / F1 of the model's citations against the panel's gold set.

    Gold here is 'clauses a competent assessor would have cited', so a model citing an extra
    clause that is genuinely applicable scores as a false positive. Read it with the gold notes,
    never as gospel.
    """
    predicted_set, gold_set = set(_norm(predicted)), set(_norm(gold))
    if not predicted_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not predicted_set or not gold_set:
        return 0.0, 0.0, 0.0
    true_positives = len(predicted_set & gold_set)
    precision = true_positives / len(predicted_set)
    recall = true_positives / len(gold_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def within_band(predicted: str, expected: str, tolerance: int = 1) -> bool:
    return abs(BAND_ORDER.get(str(predicted), 0) - BAND_ORDER.get(str(expected), 0)) <= tolerance


def within_severity(predicted: str, expected: str, tolerance: int = 1) -> bool:
    return abs(SEVERITY_ORDER.get(str(predicted), 0) - SEVERITY_ORDER.get(str(expected), 0)) <= tolerance


def mean(values: Sequence[float]) -> float:
    values = [float(v) for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else 0.0


def median(values: Sequence[float]) -> float:
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return 0.0
    middle = len(values) // 2
    if len(values) % 2:
        return round(values[middle], 4)
    return round((values[middle - 1] + values[middle]) / 2, 4)


def pctl(values: Sequence[float], percentile: float) -> float:
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(round(percentile * (len(values) - 1)))))
    return round(values[index], 4)
