"""Shared fixtures.

The expensive object here is the runtime: loading the corpus, embedding 69 chunks and building BM25
takes about a second. Session scope means the suite runs in about that same second plus the test
bodies. The alternative — a fake runtime per test — would test the tests instead of the system, and
this project's whole claim is that the *real* pipeline produces grounded findings.

Nothing in these tests reaches the network or an API key: ``llm.provider`` is ``mock`` in
config/settings.yaml and tests assert that explicitly, because a suite that quietly needs a paid
provider is a suite that stops running six months from now.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pca.config import load_config
from pca.ingest.loaders import load_case_file, load_eval_examples
from pca.models import Finding, PolicyChunk, RetrievalFilters, RetrievedContext, RuleCheck, SearchHit
from pca.rag.pipeline import build_runtime, index_corpus


@pytest.fixture(scope="session")
def config():
    cfg = load_config()
    # Cheap insurance: if a future default makes tests call a real provider, fail here instead of
    # spending money or, worse, passing because a real model happened to paper over a bug.
    assert str(cfg.get("llm.provider")) == "mock", "tests must run on the offline mock provider"
    return cfg


@pytest.fixture(scope="session")
def runtime(config):
    """One assembled stack for the whole suite.

    `build_runtime` refuses to start against a missing, empty or stale index — which is the
    behaviour we test elsewhere, and here it is the trigger to build once.
    """
    try:
        rt = build_runtime(config)
    except Exception:  # noqa: BLE001 - any refusal means "index the corpus first"
        index_corpus(config, rebuild=True)
        rt = build_runtime(config)
    assert rt.store.stats()["chunks"] > 0
    try:
        yield rt
    finally:
        rt.close()


@pytest.fixture(scope="session")
def golden(config):
    return load_eval_examples(config.eval_set_path)


@pytest.fixture(scope="session")
def intake_case(config):
    return load_case_file(config.intake_dir / "CASE-2026-0142.json")


@pytest.fixture(scope="session")
def clean_intake_case(config):
    """The near-miss file: everything looks wrong, nothing actually is."""
    return load_case_file(config.intake_dir / "CASE-2026-0163.json")


def make_chunk(
    clause_no: str = "CLM-3.1",
    *,
    text: str = "",
    status: str = "active",
    binding: bool = True,
    is_guidance: bool = False,
    policy_id: str = "POL-CLM-002",
    version: str = "4.2",
    jurisdiction: list[str] | None = None,
    product_lines: list[str] | None = None,
) -> PolicyChunk:
    body = text or (
        f"Clause {clause_no}: every coverage decision must be issued within 15 calendar days of "
        "complete proof of loss, and the customer must be told the outcome in writing with the "
        "reason and the clause relied on."
    )
    return PolicyChunk(
        chunk_id=f"{policy_id}-{clause_no}",
        policy_id=policy_id,
        policy_title="Claims Handling Standard",
        version=version,
        status=status,
        binding=binding,
        clause_no=clause_no,
        clause_title="Coverage decision within fifteen days",
        text=body,
        is_guidance=is_guidance,
        jurisdiction=jurisdiction or ["SG"],
        product_lines=product_lines or ["health"],
        char_count=len(body),
    )


def make_context(chunks: list[PolicyChunk]) -> RetrievedContext:
    """A bundle that looks like retrieval output, for guardrail tests that must not need the index."""
    hits = [
        SearchHit(chunk=chunk, score=1.0 - 0.01 * index, sources=["fusion"], dense_rank=index + 1)
        for index, chunk in enumerate(chunks)
    ]
    return RetrievedContext(query="test query", filters=RetrievalFilters(), hits=hits)


def finding(clause_id: str, **kwargs) -> Finding:
    kwargs.setdefault("verdict", "violation")
    kwargs.setdefault("severity", "major")
    kwargs.setdefault("confidence", 0.8)
    kwargs.setdefault("reasoning", "drafted by the test, not by the corpus")
    return Finding(clause_id=clause_id, **kwargs)


def check(rule_id: str, clause: str, *, fired: bool, detail: str = "", fact: str = "",
          severity: str = "major", tags: list[str] | None = None) -> RuleCheck:
    return RuleCheck(
        rule_id=rule_id, clause=clause, fired=fired, severity=severity,
        detail=detail or (f"{rule_id} observed breach" if fired else f"{rule_id} within limit"),
        fact=fact, tags=tags or [],
    )


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent
