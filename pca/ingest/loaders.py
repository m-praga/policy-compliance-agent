"""Document loading: markdown policies and JSONL case archives -> typed objects.

The loader is deliberately strict: a policy file with a clause whose severity class is missing
is a data-quality bug you want to hear about at index time, not at assessment time.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml
from pydantic import ValidationError

from ..logging_setup import get_logger
from ..models import Adjudication, CaseRecord, EvalExample, HistoricalCase, PolicyDoc

log = get_logger("pca.loaders")

FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)
CLAUSE_RE = re.compile(r"^###\s+Clause\s+(?P<clause>[A-Za-z0-9.\-]+)\s*(?:[—–-]{1,2})?\s*(?P<title>.*)$")
SECTION_RE = re.compile(r"^##\s+(?P<title>.+?)\s*$")
ATTR_RE = re.compile(r"^\*\*(?P<key>[^*]+):\*\*\s*(?P<value>.*)$")


def _coerce_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [part.strip() for part in re.split(r"[,;]", str(value)) if part.strip()]


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    meta = yaml.safe_load(match.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError("front matter must be a mapping")
    return meta, text[match.end():]


def parse_policy_document(path: Path) -> tuple[PolicyDoc, list[dict[str, Any]]]:
    """Return the document plus a list of raw clause dicts (chunking turns them into chunks)."""
    raw = path.read_text(encoding="utf-8")
    meta, body = split_front_matter(raw)
    missing = {"policy_id", "title", "version"} - set(meta)
    if missing:
        raise ValueError(f"{path.name}: front matter missing {sorted(missing)}")

    doc = PolicyDoc(
        policy_id=str(meta["policy_id"]),
        title=str(meta["title"]),
        version=str(meta["version"]),
        status=str(meta.get("status", "active")),
        binding=bool(meta.get("binding", True)),
        doc_type=str(meta.get("doc_type", "policy")),
        owner=str(meta.get("owner", "")),
        approver=str(meta.get("approver", "")),
        effective_date=meta.get("effective_date"),
        review_date=meta.get("review_date"),
        supersedes=str(meta.get("supersedes", "")),
        superseded_by=str(meta.get("superseded_by", "")),
        jurisdiction=_coerce_list(meta.get("jurisdiction")),
        product_lines=_coerce_list(meta.get("product_lines")),
        classification=str(meta.get("classification", "internal")),
        regulatory_anchors=_coerce_list(meta.get("regulatory_anchors")),
        path=str(path),
        front_matter=meta,
    )

    clauses: list[dict[str, Any]] = []
    section = ""
    buffer: list[str] = []
    current: dict[str, Any] | None = None

    def flush() -> None:
        non_local_buffer = " ".join(line.strip() for line in buffer if line.strip())
        if current is not None and non_local_buffer:
            current["body"] = (current.get("body", "") + " " + non_local_buffer).strip()
        buffer.clear()

    for line in body.splitlines():
        clause_match = CLAUSE_RE.match(line.strip())
        if clause_match:
            flush()
            if current:
                clauses.append(current)
            current = {
                "clause_no": clause_match.group("clause").strip(),
                "clause_title": clause_match.group("title").strip(" —-"),
                "section": section,
                "attrs": {},
                "body": "",
                "heading": line.strip(),
            }
            buffer = []
            continue
        section_match = SECTION_RE.match(line.strip())
        if section_match:
            flush()
            if current:
                clauses.append(current)
                current = None
            section = section_match.group("title").strip()
            continue
        if current is None:
            continue
        attr = ATTR_RE.match(line.strip())
        if attr:
            current["attrs"][attr.group("key").strip().lower()] = attr.group("value").strip()
            continue
        buffer.append(line)

    flush()
    if current:
        clauses.append(current)

    if not clauses:
        log.warning("no clauses parsed from %s", path.name)
    return doc, clauses


def iter_policy_documents(policies_dir: Path, *, patterns: Iterable[str] = ("**/*.md",)) -> Iterator[Path]:
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(policies_dir.glob(pattern)):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            yield path


def load_policy_corpus(policies_dir: Path) -> tuple[list[PolicyDoc], list[dict[str, Any]], list[str]]:
    """Load every policy document. Returns (docs, clause_records, problems)."""
    docs: list[PolicyDoc] = []
    clause_records: list[dict[str, Any]] = []
    problems: list[str] = []
    for path in iter_policy_documents(policies_dir):
        try:
            doc, clauses = parse_policy_document(path)
        except Exception as exc:  # noqa: BLE001 - report, do not crash the index
            problems.append(f"{path.name}: {exc}")
            continue
        docs.append(doc)
        for clause in clauses:
            clause["doc"] = doc
            clause_records.append(clause)
        log.debug("loaded %s (%d clauses)", doc.version_tag, len(clauses))
    return docs, clause_records, problems


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
def iter_case_records(paths: Iterable[Path]) -> Iterator[HistoricalCase]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name}:{line_no} invalid JSON: {exc}") from exc
                adjudication = payload.pop("adjudication", None)
                data = CaseRecord.model_validate(payload).model_dump()
                data.update(
                    closed_date=payload.get("closed_date"),
                    audit=payload.get("audit") or {},
                    adjudication=Adjudication.model_validate(adjudication or {}),
                )
                yield HistoricalCase(**data)


def load_historical_cases(paths: Iterable[Path]) -> list[HistoricalCase]:
    files = list(paths)
    cases = list(iter_case_records(files))
    counts = Counter(c.case_id for c in cases)
    duplicates = sorted(cid for cid, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate case_id(s) in historical archive: {duplicates}")
    log.info("loaded %d historical cases from %d file(s)", len(cases), len(files))
    return cases


def load_case_file(path: Path) -> CaseRecord:
    """Read one case, or the first record of a JSONL file, with errors you can act on.

    Strictness is the point (see the module docstring), but a raw pydantic traceback is not strictness
    — it is noise. The most common mistake by a mile is pointing a case command at
    ``data/eval/golden_eval_set.jsonl``, whose lines are *eval examples*: a case wrapped in gold labels
    for the grader. That file is input to ``python -m pca eval``, and this says so.
    """
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"{path.name} is empty")
    payload = json.loads(raw.splitlines()[0] if path.suffix.lower() in {".jsonl", ".ndjson"} else raw)
    if isinstance(payload, dict) and "case" in payload and "expected" in payload:
        raise ValueError(
            f"{path.name} holds eval examples (a case wrapped in its gold labels), not cases. "
            "Score those with `python -m pca eval`; to inspect a case, point this at "
            "data/intake/<CASE-ID>.json"
        )
    try:
        return CaseRecord.model_validate(payload)
    except ValidationError as exc:
        missing = sorted({str(err["loc"][0]) for err in exc.errors() if err.get("type") == "missing"})
        detail = f" (missing: {', '.join(missing)})" if missing else ""
        raise ValueError(
            f"{path.name} is not a CaseRecord{detail}. A case file looks like "
            f"data/intake/CASE-2026-0142.json; {exc.error_count()} field(s) failed validation."
        ) from exc


def load_intake_cases(intake_dir: Path) -> list[CaseRecord]:
    cases = []
    for path in sorted(list(intake_dir.glob("*.json")) + list(intake_dir.glob("*.jsonl"))):
        try:
            cases.append(load_case_file(path))
        except Exception as exc:  # noqa: BLE001
            log.error("could not load intake case %s: %s", path.name, exc)
    return cases


def load_eval_examples(path: Path) -> list[EvalExample]:
    if not path.exists():
        raise FileNotFoundError(f"eval set not found: {path}")
    examples: list[EvalExample] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            payload = json.loads(line)
            try:
                examples.append(
                    EvalExample(
                        eval_id=payload.get("eval_id") or payload["case"]["case_id"],
                        case=CaseRecord.model_validate(payload.get("case") or payload),
                        expected=payload.get("expected") or {},
                    )
                )
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"{path.name}:{line_no} bad eval row: {exc}") from exc
    log.info("loaded %d eval examples from %s", len(examples), path.name)
    return examples
