"""Pipeline: build the index, and the runtime container everything else borrows.

Keeping object construction in one place (``build_runtime``) is what lets the CLI, the workflow,
the agent and the test-suite run the identical stack. Divergence between "how tests build the
system" and "how prod builds the system" is where architecture reviews go to die.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Config, load_config
from ..ingest.chunkers import build_chunks, chunk_stats
from ..ingest.embeddings import make_embedder
from ..ingest.facts import FactExtractor, RuleEngine
from ..ingest.loaders import load_historical_cases
from ..llm.base import LLMClient
from ..llm.factory import make_llm
from ..logging_setup import get_logger, kv
from ..store.vector_store import SqliteVectorStore
from .generator import Generator
from .retriever import HybridRetriever

log = get_logger("pca.pipeline")


@dataclass
class Runtime:
    config: Config
    store: SqliteVectorStore
    embedder: Any
    retriever: HybridRetriever
    llm: LLMClient
    generator: Generator
    fact_extractor: FactExtractor
    rule_engine: RuleEngine

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Runtime":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def describe(self) -> str:
        stats = self.store.stats()
        return "\n".join(
            [
                f"chunks={stats['chunks']} cases={stats['cases']} tokens≈{stats['estimated_tokens']:,} "
                f"strategy={stats['last_build'].get('strategy', '?')}",
                f"embedder={getattr(self.embedder, 'name', '?')} llm={self.llm.provider}/{self.llm.model}",
                f"rules={len(self.rule_engine.rules.rules)} index={stats['db_path']}",
            ]
        )


def open_store(config: Config, *, embedder_model: str = "unknown") -> SqliteVectorStore:
    config.ensure_dirs()
    return SqliteVectorStore(config.db_path, embed_model=embedder_model)


def index_corpus(
    config: Config,
    *,
    strategy: str | None = None,
    rebuild: bool = False,
    include_cases: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Chunk + embed + persist policies and the historical case archive. Returns build stats."""
    from ..ingest.loaders import load_policy_corpus

    chunking_strategy = strategy or config.get("chunking.strategy", "clause")
    started = datetime.now(timezone.utc)

    docs, clause_records, problems = load_policy_corpus(config.policies_dir)
    if problems:
        for problem in problems:
            log.error("policy load problem: %s", problem)
    chunks = build_chunks(
        docs,
        clause_records,
        strategy=chunking_strategy,
        fixed_size=int(config.get("chunking.fixed_size", 900)),
        fixed_overlap=int(config.get("chunking.fixed_overlap", 150)),
        max_chunk_chars=int(config.get("chunking.max_chunk_chars", 1600)),
        include_context_header=bool(config.get("chunking.include_context_header", True)),
    )

    store = open_store(config)
    try:
        embedder = make_embedder(config, cache=store)
        store.embed_model = getattr(embedder, "name", "unknown")
        if rebuild:
            store.reset_corpus()
        vectors = embedder.embed([chunk.text for chunk in chunks])
        written = store.upsert_chunks(chunks, vectors)

        case_summary: dict[str, Any] = {"cases": 0}
        if include_cases:
            cases = load_historical_cases(config.historical_case_files)
            case_vectors = embedder.embed([case.search_text() for case in cases])
            store.upsert_cases(cases, case_vectors)
            case_summary = {
                "cases": len(cases),
                "upheld": sum(1 for c in cases if c.adjudication.substantiated),
                "critical": sum(1 for c in cases if c.adjudication.severity == "critical"),
                "regulator_notified": sum(1 for c in cases if c.adjudication.regulator_notified),
            }

        stats = {
            "documents": len(docs),
            "clause_records": len(clause_records),
            "problems": problems,
            **chunk_stats(chunks),
            **case_summary,
            "chunks_written": written,
            "strategy": chunking_strategy,
            "embed_model": getattr(embedder, "name", "unknown"),
            "build_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
        }
        store.record_build(stats=stats, strategy=chunking_strategy,
                           embed_model=getattr(embedder, "name", "unknown"))
        if verbose:
            log.info("index built %s", kv(chunks=written, cases=case_summary["cases"],
                                          strategy=chunking_strategy, seconds=stats["build_seconds"]))
        return stats
    finally:
        store.close()


def build_runtime(config: Config | None = None, *, llm_provider: str | None = None,
                  strategy: str | None = None) -> Runtime:
    """Assemble the whole stack. Fails fast if the index is missing or stale."""
    config = config or load_config()
    if strategy:
        config.set("chunking.strategy", strategy)
    store = open_store(config)
    store.require_corpus()
    embedder = make_embedder(config, cache=store)
    store.embed_model = getattr(embedder, "name", "unknown")
    stored_embed = store.meta_get("embed_model")
    if stored_embed and stored_embed != getattr(embedder, "name", stored_embed):
        log.warning(
            "index was built with embed_model=%s but config now says %s — rebuild before trusting recall",
            stored_embed, getattr(embedder, "name", "?"),
        )
    retriever = HybridRetriever(store, embedder=embedder, config=config)
    llm = make_llm(config, provider=llm_provider)
    generator = Generator(llm, config, clause_lookup=retriever.get_by_clause)
    rules = config.rules
    fact_extractor = FactExtractor(rules.facts_catalog, config.section("fx_to_usd"))
    return Runtime(
        config=config,
        store=store,
        embedder=embedder,
        retriever=retriever,
        llm=llm,
        generator=generator,
        fact_extractor=fact_extractor,
        rule_engine=RuleEngine(rules),
    )


def save_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path
