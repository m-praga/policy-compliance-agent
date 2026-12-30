"""Text utilities shared by the embedder and the BM25 index.

Keeping tokenisation in one place is not cosmetic: if the indexer and the sparse scorer
tokenise differently, the sparse scores become noise and nobody can tell why recall dropped.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

WORD_RE = re.compile(r"[a-z0-9][a-z0-9'’\-]*", re.I)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"'])")
WS_RE = re.compile(r"\s+")


def normalise_space(text: str) -> str:
    """Collapse every whitespace run to a single space.

    One canonical normaliser on purpose: quote grounding compares model output against source
    text, and if the two sides normalise whitespace differently you get false 'hallucinated
    quote' alarms, which is the worst kind of alert because people stop reading them.
    """
    return WS_RE.sub(" ", (text or "")).strip()

STOPWORDS = frozenset(
    """a an the and or but if then than that this these those of to in on at by for with without from as is are was were
    be been being do does did done have has had having it its such may might can could shall should will would must
    not no nor any all each other per where when which who whom whose than too very s t re ve ll d m o
    we you they he she i them our your their his her there here also about above after before between during into
    over under again further once both same more most some only just own so because while until against within
   """.split()
)

#: domain-aware query expansion. Small, explicit, and reviewable — unlike an embedding model.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "ack": ("acknowledge", "acknowledgement", "acknowledgment", "reply", "response"),
    "acknowledge": ("acknowledgement", "acknowledgment", "notify"),
    "claim": ("claims", "claimant", "loss", "notification"),
    "decline": ("declined", "declinature", "reject", "repudiate", "repudiation", "deny"),
    "delay": ("late", "lateness", "overdue", "timeliness", "backlog", "slow"),
    "paid": ("payment", "settlement", "reimburse", "reimbursement"),
    "exclusion": ("excluded", "moratorium", "exception", "carve-out"),
    "sub-limit": ("sublimit", "sub_limit", "limit", "capping"),
    "sublimit": ("sub-limit", "sub_limit", "limit"),
    "suitability": ("suitable", "fact-find", "factfind", "risk-profile", "appropriateness"),
    "advice": ("adviser", "advisor", "recommendation", "recommend"),
    "complaint": ("complaints", "grievance", "escalation", "ombudsman"),
    "laundering": ("launder", "aml", "money-laundering", "str", "sar", "suspicious"),
    "kyc": ("cdd", "due-diligence", "onboarding", "identification"),
    "sanction": ("sanctions", "pep", "screening", "watchlist"),
    "privacy": ("pdpa", "personal-data", "data-protection", "breach", "disclosure", "consent"),
    "breach": ("breaches", "incident", "leak", "unauthorised", "unauthorized"),
    "refund": ("return-premium", "reimbursement", "repayment"),
    "cancellation": ("cancel", "cancelled", "non-renewal", "nonrenewal", "rescind"),
    "notice": ("notification", "notify", "inform", "disclose", "disclosure"),
    "free-look": ("freelook", "free_look", "cooling-off", "cooling", "cancellation-period"),
    "vulnerable": ("vulnerability", "elderly", "coercion", "dependent", "assisted"),
    "penalty": ("fine", "sanction", "remediation", "compensation"),
    "third-party": ("thirdparty", "third_party", "remitter", "beneficiary", "unrelated-party"),
    "record": ("record-keeping", "documentation", "file-note", "documentation"),
    "source": ("funds", "wealth", "origin"),
}

_SUFFIXES = (
    "isation", "ization", "iness", "ation", "ition", "ments", "ment", "ness", "ance", "ence",
    "ally", "ies", "ing", "edly", "ers", "ent", "ant", "ial", "ous", "ise", "ize", "ed", "es", "ly", "s",
)


def stem(word: str) -> str:
    """Deliberately crude suffix stripper. Enough for legal prose; cheap and debuggable.

    It is *not* a Porter stemmer. It only has to collapse the variants that actually occur in
    this corpus (acknowledge/acknowledging, claim/claims, notify/notified). Anything more
    ambitious costs you reproducibility for no measurable gain here.
    """
    w = word.lower()
    if len(w) <= 4:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    base = w
    for suffix in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            base = w[: -len(suffix)]
            break
    base = re.sub(r"([bcdfghjklmnpqrstvwxz])\1$", r"\1", base)  # settl-ement -> settl
    if len(base) > 4 and base.endswith("e"):
        base = base[:-1]
    return base


def tokenize(
    text: str,
    *,
    drop_stopwords: bool = True,
    apply_stem: bool = True,
    keep_order: bool = True,
) -> list[str]:
    tokens = [t.lower().strip("'’-") for t in WORD_RE.findall(text or "")]
    tokens = [t for t in tokens if len(t) > 1]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if apply_stem:
        tokens = [stem(t) for t in tokens]
    if not keep_order:
        tokens = sorted(set(tokens))
    return tokens


def term_frequencies(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)


def expand_query(text: str, *, max_expansions: int = 24) -> list[str]:
    """Add synonyms for recognised domain terms.

    This is the cheapest retrieval win in a controlled domain and it is explainable, which is
    more than you can say for most embedding-model upgrades.
    """
    tokens = tokenize(text, apply_stem=False)
    expansions: list[str] = []
    seen = set(tokens) | {stem(t) for t in tokens}
    for token in tokens:
        for key, synonyms in SYNONYMS.items():
            if stem(token) == stem(key):
                for synonym in synonyms:
                    for piece in re.split(r"[,;]\s*", synonym):
                        piece = piece.strip().lower()
                        if piece and piece not in seen:
                            seen.add(piece)
                            expansions.append(piece)
    return expansions[:max_expansions]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(re.sub(r"\s+", " ", text or "")) if s.strip()]


def find_sentence(text: str, pattern: re.Pattern[str]) -> str:
    """Return the first sentence matching ``pattern`` — provenance for extracted facts."""
    for sentence in sentences(text):
        if pattern.search(sentence):
            return sentence
    match = pattern.search(text)
    if not match:
        return ""
    start = max(0, match.start() - 120)
    return text[start:min(len(text), match.end() + 120)]


def phrase_overlap(query: str, text: str, *, min_words: int = 3) -> float:
    """Fraction of query n-grams that appear verbatim in ``text`` — a grounding signal."""
    q_tokens = tokenize(query, apply_stem=False)
    t_tokens = tokenize(text, apply_stem=False)
    if len(q_tokens) < min_words or not t_tokens:
        return 0.0
    q_sets = {tuple(q_tokens[i: i + min_words]) for i in range(len(q_tokens) - min_words + 1)}
    t_sets = {tuple(t_tokens[i: i + min_words]) for i in range(len(t_tokens) - min_words + 1)}
    if not q_sets:
        return 0.0
    return len(q_sets & t_sets) / len(q_sets)


def snippet(text: str, needle: str, *, window: int = 160) -> str:
    """Quote around ``needle`` — used to build verifiable evidence quotes."""
    text = re.sub(r"\s+", " ", text or "")
    if not needle:
        return text[:window]
    lowered = text.lower()
    index = lowered.find(needle.lower())
    if index < 0:
        for token in tokenize(needle)[:3]:
            index = lowered.find(token)
            if index >= 0:
                break
    if index < 0:
        return text[:window]
    start = max(0, index - window // 3)
    end = min(len(text), index + len(needle) + 2 * window // 3)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def normalise_clause_ref(ref: str) -> str:
    """'clm-3.1', 'CLM 3.1', 'clause CLM-3.1', 'POL-CLM-002#CLM-3.1' -> 'CLM-3.1'."""
    if not ref:
        return ""
    text = ref.strip().strip(".:;,")
    if "#" in text:
        text = text.split("#", 1)[1]
    text = re.sub(r"^clause\s+", "", text, flags=re.I)
    text = text.split("@", 1)[0]
    match = re.match(r"^([A-Za-z]{2,5})[\s\-_]?([0-9][0-9A-Za-z.\-]*)$", text.strip())
    if match:
        return f"{match.group(1).upper()}-{match.group(2).upper()}"
    return text.upper()
