"""Hybrid retrieval: BM25 + dense vectors, RRF fusion, structural rerank, MMR selection.

Why hybrid, concretely, on this corpus:

* "clause 4.2" / "CLM-3.1" / "sub-limit" are *symbols*. A dense model blurs symbols; BM25 nails
  them. Most of the misses in a clause-numbered corpus are symbol misses, not semantic misses.
* "customer left out of pocket for accommodation" has zero lexical overlap with "settlement
  monies must leave the agency within 10 calendar days". Dense search finds that; BM25 cannot.
* The two failure modes are almost disjoint, so fusing them is not a hack — it is covering two
  different distributions. Fusion by Reciprocal Rank Fusion because it is scale-free: it never
  asks you to calibrate cosine similarity against BM25 units, which is uncalibratable anyway.

Then two cheap structural layers do more than any model swap:
* rerank on document structure (clause-id in query, active version, binding vs guidance,
  rule-engine prior, metadata match);
* MMR so the top-k is not five near-identical timeliness clauses from one policy.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from ..ingest.embeddings import LocalHashEmbedder
from ..logging_setup import get_logger, kv, timer
from ..models import (
    PolicyChunk,
    RetrievalFilters,
    RetrievedContext,
    SearchHit,
    SimilarCase,
    HistoricalCase,
    normalise_space,
)
from ..text_utils import expand_query, normalise_clause_ref, term_frequencies, tokenize

log = get_logger("pca.retriever")

CLAUSE_TOKEN_RE = re.compile(r"\b([a-z]{3}-[a-z0-9.]+)\b", re.I)


def _min_rank(first: int | None, second: int | None) -> int | None:
    """Best (lowest) rank across queries, with 'not seen' as None rather than a large number."""
    present = [value for value in (first, second) if value is not None]
    return min(present) if present else None


def _bigrams(tokens: Sequence[str]) -> set[str]:
    """Adjacent token pairs, as a set. Cheap adjacency in a system that otherwise scores bags."""
    return {f"{first} {second}" for first, second in zip(tokens, tokens[1:])}


class BM25Index:
    """Okapi BM25 over the clause corpus. ~60 lines, fully inspectable, no dependencies."""

    def __init__(self, chunks: Sequence[PolicyChunk], *, k1: float = 1.4, b: float = 0.72) -> None:
        self.k1 = k1
        self.b = b
        self.chunks = list(chunks)
        self.doc_tokens = [tokenize(c.text) for c in self.chunks]
        self.doc_tf = [term_frequencies(toks) for toks in self.doc_tokens]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(1, len(self.doc_len))
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.n_docs = len(self.chunks)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }
        postings: dict[str, list[int]] = defaultdict(list)
        for doc_id, toks in enumerate(self.doc_tokens):
            for term in set(toks):
                postings[term].append(doc_id)
        self.postings = dict(postings)

    def search_tokens(self, tokens: Sequence[str], k: int, *, allow: set[str] | None = None) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for term in tokens:
            doc_ids = self.postings.get(term)
            if not doc_ids:
                continue
            idf = self.idf.get(term, 0.0)
            for doc_id in doc_ids:
                if allow is not None and self.chunks[doc_id].chunk_id not in allow:
                    continue
                tf = self.doc_tf[doc_id][term]
                denominator = tf + self.k1 * (1.0 - self.b + self.b * self.doc_len[doc_id] / (self.avg_len or 1.0))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (self.k1 + 1.0)) / (denominator or 1.0)
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return ranked[:k]


class DenseIndex:
    """Brute-force cosine over stored vectors. Fine at this scale; say so in the design doc."""

    def __init__(self, chunks: Sequence[PolicyChunk], matrix: np.ndarray) -> None:
        self.chunks = list(chunks)
        self.matrix = matrix
        if matrix.size:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self.matrix = matrix / norms
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)

    def search(self, query_vector: Sequence[float], k: int, *, allow: set[str] | None = None) -> list[tuple[int, float]]:
        if self.matrix.size == 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(query)) or 1.0
        sims = (self.matrix @ (query / norm)).tolist()
        pairs = [
            (index, float(score))
            for index, score in enumerate(sims)
            if allow is None or self.chunks[index].chunk_id in allow
        ]
        pairs.sort(key=lambda pair: pair[1], reverse=True)
        return pairs[:k]


class HybridRetriever:
    """Retrieval entry point used by the RAG lab, the workflow and the agent tools."""

    def __init__(self, store: Any, embedder: Any | None = None, config: Any = None) -> None:
        self.store = store
        self.embedder = embedder or LocalHashEmbedder()
        self.config = config
        self._chunks: list[PolicyChunk] = []
        self._dense: DenseIndex | None = None
        self._sparse: BM25Index | None = None
        self._vector_by_id: dict[str, np.ndarray] = {}
        self._chunk_bigrams: dict[str, set[str]] = {}
        self._title_tokens: dict[str, set[str]] = {}
        self.load()

    # -- construction ------------------------------------------------------
    def load(self) -> None:
        chunks, matrix = self.store.chunk_matrix()
        self._chunks = chunks
        self._dense = DenseIndex(chunks, matrix)
        self._sparse = BM25Index(chunks)
        self._vector_by_id = {chunk.chunk_id: vector for chunk, vector in zip(chunks, self._dense.matrix)}
        # Precomputed at index time, not per query: the rerank runs once per candidate per view, and
        # re-tokenising 69 clause bodies each time is the kind of waste that quietly doubles latency.
        self._chunk_bigrams = {chunk.chunk_id: _bigrams(tokenize(chunk.text)) for chunk in chunks}
        self._title_tokens = {chunk.chunk_id: set(tokenize(chunk.clause_title)) for chunk in chunks}
        log.info("retriever loaded %d chunks (embed_model=%s)", len(chunks), getattr(self.embedder, "name", "?"))

    @property
    def chunks(self) -> list[PolicyChunk]:
        return list(self._chunks)

    # -- query construction ------------------------------------------------
    def build_query(self, text: str, *, case: HistoricalCase | None = None, expand: bool = True) -> str:
        parts = [normalise_space(text)]
        if case is not None:
            parts.append(case.allegation_text)
            if case.system_facts:
                parts.append(
                    " ".join(
                        f"{key.replace('_', ' ')} {value}"
                        for key, value in case.system_facts.items()
                        if value is not None
                    )
                )
        query = normalise_space(" ".join(p for p in parts if p))
        if expand:
            extras = " ".join(expand_query(query))
            if extras:
                query = f"{query} {extras}"
        return query

    @staticmethod
    def explicit_clause_refs(text: str) -> list[str]:
        """Clause ids the query itself names. These should never be outranked by prose."""
        found = []
        for match in CLAUSE_TOKEN_RE.finditer(text or ""):
            ref = normalise_clause_ref(match.group(1))
            if ref and ref not in found:
                found.append(ref)
        return found

    # -- core retrieve -----------------------------------------------------
    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
        k_final: int | None = None,
        k_dense: int | None = None,
        k_sparse: int | None = None,
        boost: dict[str, float] | None = None,
        rerank: bool | None = None,
        explain: bool = True,
        record_timings: dict[str, float] | None = None,
    ) -> RetrievedContext:
        if not self._chunks:
            raise RuntimeError("retriever has no chunks — run `python -m pca index --rebuild`")
        cfg = self.config
        filters = filters or RetrievalFilters()
        k_final = int(k_final if k_final is not None else (cfg.get("retrieval.k_final", 6) if cfg else 6))
        k_dense = int(k_dense if k_dense is not None else (cfg.get("retrieval.k_dense", 24) if cfg else 24))
        k_sparse = int(k_sparse if k_sparse is not None else (cfg.get("retrieval.k_sparse", 24) if cfg else 24))
        rerank = bool(cfg.get("retrieval.rerank", "heuristic") != "none") if rerank is None else rerank
        rrf_k = int(cfg.get("retrieval.rrf_k", 60) if cfg else 60)
        mode = str(cfg.get("retrieval.fusion", "rrf") if cfg else "rrf")
        weights = (cfg.section("retrieval.weighted") if cfg else {}) or {}
        timings = record_timings if record_timings is not None else {}

        allowed_ids = {c.chunk_id for c in self._chunks if filters.allows(c)}
        dropped = [c.chunk_id for c in self._chunks if c.chunk_id not in allowed_ids]
        dense_hits, sparse_hits_model = self._rank_pool(
            query, filters, allowed_ids, k_dense=k_dense, k_sparse=k_sparse, timings=timings
        )

        fused = self._fuse(dense_hits, sparse_hits_model, rrf_k=rrf_k, mode=mode, weights=weights)
        selected = self._finalise(
            fused,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits_model,
            query=query,
            filters=filters,
            boost=boost,
            rerank=rerank,
            explain=explain,
            k_final=k_final,
        )
        return RetrievedContext(
            query=query,
            queries=[query],
            filters=filters,
            hits=selected,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits_model,
            dropped_superseded=[d for d in dropped if "superseded" in d or "@v" in d][:20],
            timings_ms={k: round(v, 2) for k, v in timings.items()},
        )

    def retrieve_multi(
        self,
        queries: Sequence[str],
        *,
        filters: RetrievalFilters | None = None,
        k_final: int | None = None,
        boost: dict[str, float] | None = None,
        rerank: bool | None = None,
        explain: bool = True,
    ) -> RetrievedContext:
        """RAG-fusion: several views of the same case, fused, then reranked once.

        Why this exists: a case file contains three different kinds of text and they pull in
        different directions. The allegation is short and angry ("claim underpaid"), the narrative
        is long and factual, and the deterministic checks state thresholds in policy language.
        Blending them into one query averages away all three signals — a clause that ranks #3 for
        the allegation alone ends up #10 in the blend. Retrieving each view separately and fusing
        the *rankings* keeps every signal's best evidence, which is what a human assessor does when
        they read the complaint, then the file, then the control checklist.

        Cost: one embed + one BM25 pass per query (single-digit milliseconds at this corpus size).
        """
        wanted = [normalise_space(q) for q in queries if normalise_space(q)]
        if not wanted:
            raise ValueError("retrieve_multi needs at least one non-empty query")
        if len(wanted) == 1:
            return self.retrieve(wanted[0], filters=filters, k_final=k_final, boost=boost,
                                 rerank=rerank, explain=explain)

        cfg = self.config
        filters = filters or RetrievalFilters()
        k_final = int(k_final if k_final is not None else (cfg.get("retrieval.k_final", 6) if cfg else 6))
        k_dense = int(cfg.get("retrieval.k_dense", 24) if cfg else 24)
        k_sparse = int(cfg.get("retrieval.k_sparse", 24) if cfg else 24)
        rrf_k = int(cfg.get("retrieval.rrf_k", 60) if cfg else 60)
        # resolved exactly like retrieve(): an explicit None means "ask the config". Defaulting this
        # to falsy silently disabled structural reranking on the multi-query path only, which made
        # the hybrid_no_rerank and hybrid_no_rule_prior ablations measure the same thing twice.
        rerank = bool(cfg.get("retrieval.rerank", "heuristic") != "none") if rerank is None else rerank
        depth = max(k_final * 3, 12)
        timings: dict[str, float] = {}

        allowed_ids = {c.chunk_id for c in self._chunks if filters.allows(c)}
        dropped: list[str] = [c.chunk_id for c in self._chunks if c.chunk_id not in allowed_ids]
        positions: dict[str, list[tuple[float, int]]] = defaultdict(list)
        seen_by: dict[str, set[str]] = defaultdict(set)
        merged: dict[str, SearchHit] = {}
        bump_for: dict[str, tuple[float, list[str]]] = {}
        dense_pool: dict[str, SearchHit] = {}
        sparse_pool: dict[str, SearchHit] = {}

        for index, text in enumerate(wanted):
            # Views are not equally trustworthy. The allegation view is short and points straight at
            # the conduct; the narrative is long and diluted; the control view is precise but only as
            # good as the facts we managed to extract. Ranks are comparable across views, raw scores
            # are not, which is why the base is rank-based and the trust lives in the weight.
            weight = max(0.6, 1.0 - 0.2 * index)
            dense_hits, sparse_hits = self._rank_pool(
                text, filters, allowed_ids, k_dense=k_dense, k_sparse=k_sparse, timings=timings
            )
            fused = self._fuse(
                dense_hits, sparse_hits, rrf_k=rrf_k,
                mode=str(cfg.get("retrieval.fusion", "rrf")),
                weights=(cfg.section("retrieval.weighted") if cfg else {}) or {},
            )
            clause_refs = self.explicit_clause_refs(text)
            for rank, hit in enumerate(fused[:depth], start=1):
                key = hit.chunk.chunk_id
                positions[key].append((weight, rank))
                seen_by[key].add(str(index))
                kept = merged.setdefault(key, hit.model_copy(update={"sources": ["fusion"]}))
                kept.dense_rank = _min_rank(kept.dense_rank, hit.dense_rank)
                kept.sparse_rank = _min_rank(kept.sparse_rank, hit.sparse_rank)
                kept.sources = sorted(set(kept.sources) | set(hit.sources))
                if rerank:
                    # scored against ITS OWN view. A concatenated query overlaps enough of every
                    # chunk to flatten the term-overlap signal — the first version of this method
                    # did exactly that and measured worse than a single query.
                    bump, reasons = self._rerank_score(
                        hit, query=text, clause_refs=clause_refs, boost=boost or {}, filters=filters
                    )
                    previous = bump_for.get(key)
                    if previous is None or bump > previous[0]:
                        bump_for[key] = (bump, reasons)
            for bucket, hits in ((dense_pool, dense_hits), (sparse_pool, sparse_hits)):
                for hit in hits:
                    current = bucket.get(hit.chunk.chunk_id)
                    if current is None or (hit.score or 0) > (current.score or 0):
                        bucket[hit.chunk.chunk_id] = hit

        # Best position dominates; being seen by several views is worth something, but only 30% of
        # its own vote. Pure RRF (sum every view) was measured first and lost: with three views, a
        # mediocre clause ranked 8th by all three outranked the governing clause ranked 1st by one.
        # On a 69-clause corpus that difference is the whole ranking.
        base: dict[str, float] = {}
        for key, pairs in positions.items():
            weighted = sorted((weight / (rrf_k + rank) for weight, rank in pairs), reverse=True)
            base[key] = round(weighted[0] + 0.3 * sum(weighted[1:]), 6)

        values = list(base.values()) or [0.0]
        low, high = min(values), max(values)
        span = (high - low) or 1.0
        rerank_weight = float(cfg.get("retrieval.rerank_weight", 0.35) if cfg else 0.35)
        scored: list[SearchHit] = []
        for key, raw in base.items():
            hit = merged[key]
            normalised = (raw - low) / span
            bump, reasons = bump_for.get(key, (0.0, []))
            bump *= rerank_weight
            corroborated = len(seen_by[key])
            if corroborated > 1:
                reasons = reasons + [f"found by {corroborated}/{len(wanted)} query views"]
            scored.append(
                hit.model_copy(update={
                    "score": round(normalised + bump, 5),
                    "reasons": reasons if explain else [],
                })
            )
        scored.sort(key=lambda h: (-h.score, h.chunk.clause_no))
        combined = normalise_space(" ".join(wanted))
        selected = self._mmr(
            scored, k_final, lam=float(cfg.get("retrieval.mmr_lambda", 0.75) if cfg else 0.75)
        )
        return RetrievedContext(
            query=combined,
            queries=wanted,
            filters=filters,
            hits=selected,
            dense_hits=sorted(dense_pool.values(), key=lambda h: h.dense_rank or 999),
            sparse_hits=sorted(sparse_pool.values(), key=lambda h: h.sparse_rank or 999),
            dropped_superseded=[d for d in dropped if "superseded" in d or "@v" in d][:20],
            timings_ms={k: round(v, 2) for k, v in timings.items()},
        )

    def _rank_pool(
        self,
        query: str,
        filters: RetrievalFilters,
        allowed_ids: set[str],
        *,
        k_dense: int,
        k_sparse: int,
        timings: dict[str, float] | None = None,
    ) -> tuple[list[SearchHit], list[SearchHit]]:
        """One query → the two candidate lists, before any fusion or reranking."""
        timings = timings if timings is not None else {}
        started = time.perf_counter()
        sparse_hits = self._sparse.search_tokens(tokenize(query), k_sparse, allow=allowed_ids) if self._sparse else []
        timings["bm25_ms"] = timings.get("bm25_ms", 0.0) + (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        query_vector = self.embedder.embed([query])[0]
        dense_pairs = self._dense.search(query_vector, k_dense, allow=allowed_ids) if self._dense else []
        timings["dense_ms"] = timings.get("dense_ms", 0.0) + (time.perf_counter() - started) * 1000

        dense_hits = [
            SearchHit(chunk=self._chunks[index], score=round(score, 5), dense_rank=rank + 1, sources=["dense"])
            for rank, (index, score) in enumerate(dense_pairs)
        ]
        sparse_model = [
            SearchHit(chunk=self._chunks[index], score=round(score, 5), sparse_rank=rank + 1, sources=["sparse"])
            for rank, (index, score) in enumerate(sparse_hits)
        ]
        return dense_hits, sparse_model

    def _finalise(
        self,
        fused: list[SearchHit],
        *,
        dense_hits: Sequence[SearchHit],
        sparse_hits: Sequence[SearchHit],
        query: str,
        filters: RetrievalFilters,
        boost: dict[str, float] | None,
        rerank: bool,
        explain: bool,
        k_final: int,
        mmr: bool = True,
    ) -> list[SearchHit]:
        """Normalise → structural rerank → MMR. Shared by the single- and multi-query paths.

        Score scales matter more than most people expect. RRF scores live on a ~0.016 scale; the
        structural bonuses live on a ~1.0 scale. Add them without normalising and the priors
        silently *replace* relevance — which is exactly the failure that produced our first bad
        ranking here (a "critical control" bonus of 0.55 outranking a top-1 BM25 hit worth 0.033).
        Normalise first, then nudge.
        """
        cfg = self.config
        if fused:
            scores = [hit.score for hit in fused]
            low, high = min(scores), max(scores)
            span = (high - low) or 1.0
            for hit in fused:
                hit.score = round((hit.score - low) / span, 5)
        by_id = {hit.chunk.chunk_id: hit for hit in fused}
        for hit in list(dense_hits) + list(sparse_hits):
            target = by_id.get(hit.chunk.chunk_id)
            if target is None:
                continue
            # best position seen across queries: the ranks are per-query, so "best" is the honest
            # summary for display ("this clause was BM25 #3 for the allegation view")
            target.dense_rank = _min_rank(target.dense_rank, hit.dense_rank)
            target.sparse_rank = _min_rank(target.sparse_rank, hit.sparse_rank)
            target.sources = sorted(set(target.sources) | set(hit.sources))

        clause_refs = self.explicit_clause_refs(query)
        # How much voice the structural prior gets against the retrieval signal. At 1.0 the priors
        # were measured to be *worse* than no priors at all (R@5 0.69 against 0.74 without them):
        # normalised relevance lives on a 0..1 scale and the bonuses summed to more than that, so
        # "critical control" and a term-overlap count were overruling BM25 rather than nudging it.
        rerank_weight = float(cfg.get("retrieval.rerank_weight", 0.35) if cfg else 0.35)
        scored: list[SearchHit] = []
        for hit in fused:
            reasons: list[str] = []
            score = hit.score
            if rerank:
                bump, reasons = self._rerank_score(
                    hit, query=query, clause_refs=clause_refs, boost=boost or {}, filters=filters
                )
                score += bump * rerank_weight
            scored.append(
                SearchHit(
                    chunk=hit.chunk,
                    score=round(score, 5),
                    dense_rank=hit.dense_rank,
                    sparse_rank=hit.sparse_rank,
                    sources=hit.sources,
                    reasons=reasons if explain else [],
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)

        mmr_lambda = float(cfg.get("retrieval.mmr_lambda", 0.75) if cfg else 0.75)
        if not mmr:
            # multi-query path: diversity is applied once, over the union of views
            return scored[:k_final]
        return self._mmr(scored, k_final, lam=mmr_lambda)

    def _fuse(
        self,
        dense: Sequence[SearchHit],
        sparse: Sequence[SearchHit],
        *,
        rrf_k: int,
        mode: str,
        weights: dict[str, float],
    ) -> list[SearchHit]:
        """Combine two ranked lists.

        ``weighted`` mixes normalised scores (needs the two channels on comparable scales — they are
        not, which is why it is opt-in). ``rrf`` mixes *ranks*, which are directly comparable and
        need no calibration; the weights then scale each channel's rank contribution. With the
        stand-in hash-bag embedder in this repo, dense deserves a smaller weight than sparse — the
        ablation table in the README is what told us so, not a hunch.
        """
        scores: dict[str, float] = defaultdict(float)
        payload: dict[str, SearchHit] = {}
        w_dense = float(weights.get("dense", 1.0))
        w_sparse = float(weights.get("sparse", 1.0))
        if mode == "weighted":
            max_dense = max((h.score for h in dense), default=1.0) or 1.0
            max_sparse = max((h.score for h in sparse), default=1.0) or 1.0
            for hit in dense:
                key = hit.chunk.chunk_id
                scores[key] += w_dense * (hit.score / max_dense)
                payload.setdefault(key, hit.model_copy(update={"sources": ["dense"]}))
            for hit in sparse:
                key = hit.chunk.chunk_id
                scores[key] += w_sparse * (hit.score / max_sparse)
                payload.setdefault(key, hit.model_copy(update={"sources": ["sparse"]}))
        else:
            for hit in dense:
                if hit.dense_rank:
                    key = hit.chunk.chunk_id
                    scores[key] += w_dense / (rrf_k + hit.dense_rank)
                    payload.setdefault(key, hit.model_copy(update={"sources": ["dense"]}))
            for hit in sparse:
                if hit.sparse_rank:
                    key = hit.chunk.chunk_id
                    scores[key] += w_sparse / (rrf_k + hit.sparse_rank)
                    payload.setdefault(key, hit.model_copy(update={"sources": ["sparse"]}))
        fused = [
            payload[key].model_copy(update={"score": round(score, 6)})
            for key, score in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        ]
        return fused

    def _rerank_score(
        self,
        hit: SearchHit,
        *,
        query: str,
        clause_refs: Sequence[str],
        boost: dict[str, float],
        filters: RetrievalFilters,
    ) -> tuple[float, list[str]]:
        """Structural priors, sized for a 0..1 relevance scale (see the normalisation note above).

        Everything here is reviewable arithmetic on document structure: no weights to tune, no
        model to serve. Boring on purpose — and it moves the metrics more than a model swap.
        """
        chunk = hit.chunk
        score = 0.0
        reasons: list[str] = []
        query_folded = query.casefold()

        if chunk.clause_no and chunk.clause_no.casefold() in query_folded:
            score += 0.55
            reasons.append("clause-id named in query")
        if chunk.clause_no.upper() in {c.upper() for c in clause_refs}:
            score += 0.25
            reasons.append("explicit clause reference")
        if chunk.clause_no.upper() in {k.upper() for k in boost}:
            bump = min(0.5, float(boost[chunk.clause_no.upper()]) * 0.14)
            score += bump
            reasons.append(f"rule-engine prior (+{bump:.2f})")

        # Two-term phrases carry the domain signal that single terms lose. "final response",
        # "check-in call" and "list version" each identify a clause; the individual words identify
        # half the corpus. BM25 as implemented here scores bags, so adjacency has to be added back.
        query_tokens = tokenize(query)
        unique_query, unique_chunk = set(query_tokens), set(tokenize(chunk.text))
        overlap = unique_query & unique_chunk
        if unique_query and unique_chunk:
            # overlap coefficient, not jaccard: chunks are 5-10x longer than queries, so jaccard
            # squashes every useful distinction into the 0.0-0.1 band
            coverage = len(overlap) / min(len(unique_query), len(unique_chunk))
            score += 0.40 * min(1.0, coverage)
            if len(overlap) >= 3:
                reasons.append(f"term coverage ({len(overlap)} terms, {coverage:.2f})")
        shared_bigrams = _bigrams(query_tokens) & self._chunk_bigrams.get(chunk.chunk_id, set())
        if shared_bigrams:
            score += min(0.24, 0.08 * len(shared_bigrams))
            reasons.append(f"phrase match ({len(shared_bigrams)})")

        # A clause title is the corpus's own summary of the clause. Matching the customer's words to
        # the title is the closest thing here to matching them to the clause's *topic*.
        title_tokens = self._title_tokens.get(chunk.chunk_id) or set()
        title_hits = set(query_tokens) & title_tokens
        if title_tokens and title_hits:
            score += 0.20 * min(1.0, len(title_hits) / max(2, len(title_tokens)))
            reasons.append(f"title match ({len(title_hits)}/{len(title_tokens)})")

        if chunk.severity_class == "critical":
            score += 0.06
            reasons.append("critical control")
        elif chunk.severity_class == "major":
            score += 0.03

        if chunk.is_guidance:
            score -= 0.20
            reasons.append("guidance, not binding")
        if not chunk.is_active:
            score -= 0.60
            reasons.append(f"status={chunk.status}")

        if filters.jurisdictions and chunk.jurisdiction:
            if {j.upper() for j in filters.jurisdictions} & {j.upper() for j in chunk.jurisdiction}:
                score += 0.05
                reasons.append("jurisdiction match")
        if filters.products and chunk.product_lines:
            if {p.lower() for p in filters.products} & {p.lower() for p in chunk.product_lines}:
                score += 0.04
                reasons.append("product match")
        return score, reasons

    def _mmr(self, hits: Sequence[SearchHit], k: int, *, lam: float) -> list[SearchHit]:
        """Maximal marginal relevance: relevance minus redundancy against what is already picked.

        Relevance (0..1 after normalisation) and cosine redundancy (0..1) share a scale, so
        ``mmr_lambda`` means what it says: 0.75 keeps three quarters of the signal on relevance.
        """
        if k >= len(hits) or lam >= 0.999:
            return list(hits[:k])
        selected: list[SearchHit] = []
        candidates = list(hits)
        vectors = {h.chunk.chunk_id: self._vector_by_id.get(h.chunk.chunk_id) for h in hits}
        while candidates and len(selected) < k:
            best_index, best_value = 0, -1e9
            for index, candidate in enumerate(candidates):
                vector = vectors.get(candidate.chunk.chunk_id)
                redundancy = 0.0
                if vector is not None and selected:
                    for chosen in selected:
                        other = vectors.get(chosen.chunk.chunk_id)
                        if other is None:
                            continue
                        redundancy = max(redundancy, float(np.dot(vector, other)))
                value = lam * candidate.score - (1.0 - lam) * redundancy
                if value > best_value:
                    best_value, best_index = value, index
            selected.append(candidates.pop(best_index))
        return selected

    # -- convenience wrappers ---------------------------------------------
    def case_queries(self, case: HistoricalCase | Any, *, hints: Sequence[str] = ()) -> list[str]:
        """Three views of the same case, because one blended query averages away every sharp signal.

        * the allegation view — short, blunt, written by a customer ("claim underpaid"), plus the
          structured facts, which are the only text in the file already written in threshold terms;
        * the file view — the long narrative, which contains the dates and the numbers;
        * the control view — the deterministic checks' own wording, i.e. the case translated into
          policy language. This is the view a human compliance officer writes last, after reading
          the file, and it is the one that finds the clause nobody named.
        """
        front = self.build_query(
            normalise_space(
                f"{getattr(case, 'allegation_text', '') or ''} "
                f"{' '.join(getattr(case, 'allegations', []) or [])} "
                f"{getattr(case, 'product', '') or ''} {getattr(case, 'jurisdiction', '') or ''} "
                f"{getattr(case, 'channel', '') or ''}"
            ),
            case=case,
        )
        views = [front, self.build_query(getattr(case, "narrative", "") or "")]
        control = normalise_space(" ".join(hints))
        if control:
            # already policy language: no synonym expansion, or you dilute the exact terms you have
            views.append(self.build_query(control, expand=False))
        return [v for v in dict.fromkeys(views) if v.strip()]

    def retrieve_for_case(
        self,
        case: HistoricalCase,
        *,
        filters: RetrievalFilters | None = None,
        boost: dict[str, float] | None = None,
        hints: Sequence[str] = (),
        k_final: int | None = None,
        include_superseded: bool = False,
        explain: bool = True,
        multi: bool | None = None,
    ) -> RetrievedContext:
        filters = filters or self.filters_for_case(case, include_superseded=include_superseded)
        use_multi = bool(self.config.get("retrieval.multi_query", False)) if multi is None else multi
        with timer(log, "retrieve", case_id=case.case_id, k=k_final or "cfg"):
            if not use_multi:
                return self.retrieve(
                    self.build_query(f"{case.narrative} {case.allegation_text}", case=case),
                    filters=filters, k_final=k_final, boost=boost, explain=explain,
                )
            return self.retrieve_multi(
                self.case_queries(case, hints=hints),
                filters=filters, k_final=k_final, boost=boost, explain=explain,
            )

    def filters_for_case(self, case: HistoricalCase | Any, *, include_superseded: bool = False) -> RetrievalFilters:
        statuses = ["active", "superseded"] if include_superseded else ["active"]
        return RetrievalFilters(
            jurisdictions=[case.jurisdiction] if getattr(case, "jurisdiction", "") else [],
            products=[case.product] if getattr(case, "product", "") else [],
            statuses=statuses,
        )

    def get_by_clause(self, clause_no: str) -> PolicyChunk | None:
        return self.store.get_clause(normalise_clause_ref(clause_no))

    def all_clauses(self, policy_id: str | None = None) -> list[PolicyChunk]:
        chunks = self._chunks
        if policy_id:
            chunks = [c for c in chunks if c.policy_id.upper() == policy_id.upper()]
        seen: set[str] = set()
        out: list[PolicyChunk] = []
        for chunk in sorted(chunks, key=lambda c: (c.policy_id, c.clause_no)):
            if chunk.clause_no and chunk.clause_no not in seen:
                seen.add(chunk.clause_no)
                out.append(chunk)
        return out

    # -- precedent ---------------------------------------------------------
    def similar_cases(
        self,
        text: str,
        *,
        k: int = 3,
        min_similarity: float = 0.2,
        exclude_case_ids: Iterable[str] = (),
        product: str | None = None,
        jurisdiction: str | None = None,
    ) -> list[SimilarCase]:
        cases, matrix = self.store.case_matrix()
        if not cases or matrix.size == 0:
            return []
        query = np.asarray(self.embedder.embed([text])[0], dtype=np.float32)
        query = query / (float(np.linalg.norm(query)) or 1.0)
        sims = matrix @ query
        excluded = set(exclude_case_ids)
        rows = []
        for case, score in zip(cases, sims):
            if case.case_id in excluded:
                continue
            if product and case.product and case.product.lower() != product.lower():
                score = score * 0.92
            if jurisdiction and case.jurisdiction and case.jurisdiction.upper() != jurisdiction.upper():
                score = score * 0.92
            rows.append((case, float(score)))
        rows.sort(key=lambda pair: pair[1], reverse=True)
        out: list[SimilarCase] = []
        for case, score in rows[: max(k, 1) * 3]:
            if score < min_similarity and out:
                continue
            out.append(
                SimilarCase(
                    case_id=case.case_id,
                    score=round(score, 4),
                    severity=case.adjudication.severity,
                    penalty_band=case.adjudication.penalty_band,
                    penalty_usd=float(case.adjudication.penalty_usd or 0.0),
                    cited_clauses=list(case.adjudication.cited_clauses),
                    outcome=case.adjudication.outcome,
                    summary=case.summary(240),
                    regulator_notified=case.adjudication.regulator_notified,
                )
            )
            if len(out) >= k:
                break
        return out

    def explain(self, context: RetrievedContext) -> str:
        lines = [f"query: {context.query[:160]}…", ""]
        for position, hit in enumerate(context.hits, start=1):
            chunk = hit.chunk
            lines.append(
                f"{position:>2}. {chunk.citation:<58} score={hit.score:<8.4f} "
                f"dense={hit.dense_rank or '-'} sparse={hit.sparse_rank or '-'}"
            )
            if hit.reasons:
                lines.append(f"    {'; '.join(hit.reasons)}")
        return "\n".join(lines)
