"""Chunking strategies.

Three implementations on purpose, because "how did you chunk it?" is the first question any
reviewer asks and the only honest answer is a measured one:

``clause``              structure-aware; one clause = one chunk. Usually the winner on a
                        clause-numbered legal corpus, because the clause *is* the unit of
                        reasoning and the unit of citation.
``clause_with_context`` as above, plus a parent header (policy title + section) prepended so a
                        standalone chunk still carries enough context to be understood. Costs
                        ~15% more tokens; usually improves precision.
``fixed``               blind sliding window. The control condition: watch the metrics fall,
                        especially the fraction of chunks that mix two clauses (which makes a
                        citation ambiguous).

Rules of thumb this lab is designed to teach:
* Chunk boundaries must respect citation boundaries.
* A chunk with no metadata (jurisdiction, product line, version, status) cannot be filtered,
  and an unfilterable corpus means version-confusion errors.
* Overlap does not fix wrong boundaries; it only duplicates the ambiguity.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from ..logging_setup import get_logger
from ..models import PolicyChunk, PolicyDoc, normalise_space

log = get_logger("pca.chunkers")

CLAUSE_HEAD_RE = re.compile(r"^###\s+Clause\s+([A-Za-z0-9.\-]+)")
_SEVERITY_WORDS = {"critical": "critical", "major": "major", "minor": "minor", "advisory": "advisory"}

CHUNK_STRATEGIES = ("clause", "clause_with_context", "fixed")

#: characters -> tokens, deliberately pessimistic (legal prose tokenises badly)
CHARS_PER_TOKEN = 3.6


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def _severity_from(attrs: dict[str, str]) -> str | None:
    raw = (attrs.get("severity class") or "").strip().lower()
    for needle, canonical in _SEVERITY_WORDS.items():
        if needle in raw:
            return canonical
    return None


def _clause_body(clause: dict[str, Any]) -> str:
    """Render one clause as self-contained text (heading + control metadata + body)."""
    attrs = clause.get("attrs") or {}
    lines: list[str] = []
    title = clause.get("clause_title") or ""
    heading = f"Clause {clause['clause_no']}" + (f" — {title}" if title else "")
    lines.append(heading)
    meta_bits = []
    for key, label in (
        ("severity class", "Severity class"),
        ("control type", "Control type"),
        ("applies to", "Applies to"),
        ("owner", "Owner"),
    ):
        if attrs.get(key):
            meta_bits.append(f"{label}: {attrs[key]}")
    if meta_bits:
        lines.append(" | ".join(meta_bits))
    body = normalise_space(clause.get("body") or "")
    if body:
        lines.append(body)
    if attrs.get("evidence"):
        lines.append(f"Evidence: {attrs['evidence']}")
    return "\n".join(lines)


def split_long_paragraphs(text: str, max_chars: int) -> list[str]:
    """Split an oversized clause on paragraph then sentence boundaries, never mid-number."""
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\n+|\n(?=[a-z(])", text) if p.strip()]
    pieces: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
            current = ""
        while len(para) > max_chars:
            window = para[:max_chars]
            cut = max(window.rfind(". "), window.rfind("; "), window.rfind(", "))
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        current = para
    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def _make_chunk(
    doc: PolicyDoc,
    *,
    clause_no: str,
    clause_title: str,
    section: str,
    text: str,
    attrs: dict[str, str],
    kind: str,
    part: int = 0,
) -> PolicyChunk:
    chunk_id = f"{doc.policy_id}@v{doc.version}#{clause_no or kind}"
    if part:
        chunk_id += f"~{part + 1}"
    return PolicyChunk(
        chunk_id=chunk_id,
        policy_id=doc.policy_id,
        policy_title=doc.title,
        version=doc.version,
        status=doc.status,
        binding=doc.binding,
        doc_type=doc.doc_type,
        clause_no=clause_no,
        clause_title=clause_title,
        section=section,
        text=text,
        severity_class=_severity_from(attrs),  # type: ignore[arg-type]
        control_type=(attrs.get("control type") or "").lower(),
        owner=attrs.get("owner", ""),
        applies_to=attrs.get("applies to", ""),
        evidence=attrs.get("evidence", ""),
        jurisdiction=list(doc.jurisdiction),
        product_lines=list(doc.product_lines),
        effective_date=doc.effective_date,
        review_date=doc.review_date,
        char_count=len(text),
        token_estimate=estimate_tokens(text),
        chunk_kind=kind,
        is_guidance=(not doc.binding) or doc.doc_type in {"guidance", "procedure"},
    )


def chunk_clauses(
    doc: PolicyDoc,
    clauses: Iterable[dict[str, Any]],
    *,
    with_context: bool = False,
    max_chunk_chars: int = 1600,
) -> list[PolicyChunk]:
    """One chunk per clause (splitting only pathological outliers)."""
    chunks: list[PolicyChunk] = []
    for clause in clauses:
        attrs = {k.lower(): v for k, v in (clause.get("attrs") or {}).items()}
        body = _clause_body(clause)
        if with_context:
            header = f"{doc.title} (v{doc.version}, {doc.status}); section: {clause.get('section') or '-'}."
            body = f"{header}\n{body}"
        parts = split_long_paragraphs(body, max_chunk_chars)
        for index, part in enumerate(parts):
            chunks.append(
                _make_chunk(
                    doc,
                    clause_no=clause["clause_no"],
                    clause_title=clause.get("clause_title", ""),
                    section=clause.get("section", ""),
                    text=part,
                    attrs=attrs,
                    kind="clause_with_context" if with_context else "clause",
                    part=index,
                )
            )
    return chunks


def chunk_fixed(
    doc: PolicyDoc,
    clauses: Iterable[dict[str, Any]],
    *,
    size: int = 900,
    overlap: int = 150,
) -> list[PolicyChunk]:
    """Blind sliding window over the flattened document — the lab's control condition."""
    clauses = list(clauses)
    flat_parts: list[str] = []
    for clause in clauses:
        flat_parts.append(normalise_space(f"{clause.get('section', '')} {_clause_body(clause)}"))
    text = "\n".join(flat_parts)
    step = max(1, size - overlap)
    windows = [text[start:start + size] for start in range(0, max(1, len(text) - overlap), step)]
    chunks: list[PolicyChunk] = []
    for index, window in enumerate(windows):
        window = window.strip()
        if len(window) < 60:
            continue
        mentioned = [c["clause_no"] for c in clauses if f"Clause {c['clause_no']}" in window]
        anchor = mentioned[0] if len(mentioned) == 1 else ("MULTI" if mentioned else "NONE")
        attrs: dict[str, str] = {}
        title = ""
        section = ""
        for clause in clauses:
            if clause["clause_no"] == anchor:
                attrs = {k.lower(): v for k, v in (clause.get("attrs") or {}).items()}
                title = clause.get("clause_title", "")
                section = clause.get("section", "")
                break
        chunks.append(
            _make_chunk(
                doc,
                clause_no=anchor,
                clause_title=title,
                section=section,
                text=window,
                attrs=attrs,
                kind="fixed",
                part=index,
            )
        )
    return chunks


def build_chunks(
    docs: list[PolicyDoc],
    clause_records: list[dict[str, Any]],
    *,
    strategy: str = "clause",
    fixed_size: int = 900,
    fixed_overlap: int = 150,
    max_chunk_chars: int = 1600,
    include_context_header: bool = True,
) -> list[PolicyChunk]:
    """Dispatch on strategy. Unknown strategy is a hard error, not a silent fallback."""
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"unknown chunking strategy '{strategy}'; expected one of {CHUNK_STRATEGIES}")

    by_path: dict[str, list[dict[str, Any]]] = {}
    for record in clause_records:
        key = str(record["doc"].path)
        by_path.setdefault(key, []).append(record)

    chunks: list[PolicyChunk] = []
    for doc in docs:
        clauses = by_path.get(str(doc.path), [])
        if strategy == "fixed":
            chunks.extend(chunk_fixed(doc, clauses, size=fixed_size, overlap=fixed_overlap))
        elif strategy == "clause_with_context":
            chunks.extend(
                chunk_clauses(doc, clauses, with_context=True, max_chunk_chars=max_chunk_chars)
            )
        else:
            chunks.extend(chunk_clauses(doc, clauses, max_chunk_chars=max_chunk_chars))

    if include_context_header and strategy == "clause":
        pass  # metadata already travels in the chunk columns, not in the text

    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate chunk ids: {dupes[:5]}")
    log.info(
        "chunked %d docs -> %d chunks (strategy=%s, avg_chars=%d, max_chars=%d)",
        len(docs),
        len(chunks),
        strategy,
        int(sum(c.char_count for c in chunks) / max(1, len(chunks))),
        max((c.char_count for c in chunks), default=0),
    )
    return chunks


def chunk_stats(chunks: list[PolicyChunk]) -> dict[str, Any]:
    """Diagnostics you will actually quote in a design review."""
    total_chars = sum(c.char_count for c in chunks)
    multi = [c for c in chunks if c.chunk_kind == "fixed" and c.clause_no == "MULTI"]
    return {
        "chunks": len(chunks),
        "total_chars": total_chars,
        "avg_chars": round(total_chars / max(1, len(chunks)), 1),
        "p95_chars": sorted(c.char_count for c in chunks)[int(0.95 * max(0, len(chunks) - 1))] if chunks else 0,
        "estimated_tokens": sum(c.token_estimate for c in chunks),
        "distinct_clauses": len({c.clause_no for c in chunks if c.clause_no not in {"MULTI", "NONE", ""}}),
        "ambiguous_fixed_chunks": len(multi),
        "with_severity_class": sum(1 for c in chunks if c.severity_class),
        "guidance_chunks": sum(1 for c in chunks if c.is_guidance),
        "inactive_chunks": sum(1 for c in chunks if not c.is_active),
    }
