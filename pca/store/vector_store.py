"""SQLite-backed corpus store: chunks, vectors, cases, embedding cache, assessment audit trail.

Design points worth arguing about in a review:

* One file, no service. The index is ~90 clauses; brute-force cosine over ~100x512 floats is a
  microsecond-scale in-process scan, which beats a network hop to a vector service. Choose a
  vector DB when the corpus or the query rate demands it, and say what that threshold is.
* Vectors are float32 blobs next to the chunk JSON, so a query needs one pass and no joins.
* The embedding cache is keyed by (model, sha256(text)) — never by chunk id, or you will serve
  stale vectors after an edit.
* A corpus fingerprint is stored so a query against a stale index fails loudly instead of
  returning plausible-looking nonsense.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..logging_setup import get_logger
from ..models import CaseRecord, HistoricalCase, PolicyChunk

log = get_logger("pca.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    policy_id    TEXT NOT NULL,
    version      TEXT NOT NULL,
    status       TEXT NOT NULL,
    binding      INTEGER NOT NULL DEFAULT 1,
    doc_type     TEXT NOT NULL DEFAULT 'policy',
    clause_no    TEXT NOT NULL,
    clause_title TEXT,
    severity_class TEXT,
    jurisdiction TEXT,
    product_lines TEXT,
    effective_date TEXT,
    is_guidance  INTEGER NOT NULL DEFAULT 0,
    char_count   INTEGER,
    token_estimate INTEGER,
    text         TEXT NOT NULL,
    payload      TEXT NOT NULL,
    vector       BLOB,
    embed_model  TEXT,
    text_hash    TEXT
);
CREATE INDEX IF NOT EXISTS chunks_policy ON chunks(policy_id);
CREATE INDEX IF NOT EXISTS chunks_clause ON chunks(clause_no);
CREATE INDEX IF NOT EXISTS chunks_status ON chunks(status);

CREATE TABLE IF NOT EXISTS cases (
    case_id    TEXT PRIMARY KEY,
    received   TEXT,
    jurisdiction TEXT,
    product    TEXT,
    severity   TEXT,
    penalty_band TEXT,
    cited      TEXT,
    regulator  INTEGER DEFAULT 0,
    text       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    vector     BLOB,
    embed_model TEXT,
    text_hash  TEXT
);

CREATE TABLE IF NOT EXISTS embed_cache (
    model  TEXT NOT NULL,
    key    TEXT NOT NULL,
    vector BLOB NOT NULL,
    dim    INTEGER NOT NULL,
    PRIMARY KEY (model, key)
);

CREATE TABLE IF NOT EXISTS assessments (
    run_id   TEXT PRIMARY KEY,
    case_id  TEXT,
    created  TEXT,
    mode     TEXT,
    provider TEXT,
    model    TEXT,
    verdict  TEXT,
    severity TEXT,
    band     TEXT,
    confidence REAL,
    human_review INTEGER,
    latency_ms REAL,
    cost_usd REAL,
    payload  TEXT
);
CREATE INDEX IF NOT EXISTS assessments_case ON assessments(case_id);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT,
    run_id  TEXT,
    kind    TEXT,
    payload TEXT
);
"""


def vector_to_blob(vector: Sequence[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes(order="C")


def blob_to_vector(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class StoreError(RuntimeError):
    pass


class SqliteVectorStore:
    """Chunks + vectors + precedent cases + caches + audit trail.

    One connection per thread, on purpose. The workflow runner puts independent steps (policy
    retrieval, precedent retrieval) in a thread pool, and a single sqlite3 connection raises
    ProgrammingError the moment a second thread touches it — a failure that looks like a database
    bug and is really a concurrency lesson. Per-thread connections let SQLite do what it is good at
    (many readers, serialised writers) without a lock in front of every query.
    """

    def __init__(self, path: Path | str, *, embed_model: str = "unknown") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_model = embed_model
        self._local = threading.local()
        self._open_connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._init_schema()

    # -- lifecycle ---------------------------------------------------------
    @property
    def conn(self) -> sqlite3.Connection:
        """This thread's connection, created on first use."""
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(str(self.path))
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout=5000")
            self._local.connection = connection
            with self._lock:
                self._open_connections.append(connection)
        return connection

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            for connection in self._open_connections:
                try:
                    connection.commit()
                    connection.close()
                except sqlite3.Error:  # pragma: no cover - a thread that died mid-write
                    pass
            self._open_connections.clear()
        self._local = threading.local()

    def __enter__(self) -> "SqliteVectorStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def meta_get(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def meta_set(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value, default=str)),
        )
        self.conn.commit()

    # -- embedding cache ---------------------------------------------------
    def get_embedding(self, model: str, key: str) -> list[float] | None:
        row = self.conn.execute(
            "SELECT vector FROM embed_cache WHERE model=? AND key=?", (model, key)
        ).fetchone()
        vector = blob_to_vector(row["vector"]) if row else None
        return vector.tolist() if vector is not None else None

    def put_embedding(self, model: str, key: str, vector: Sequence[float]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO embed_cache(model,key,vector,dim) VALUES(?,?,?,?)",
            (model, key, vector_to_blob(vector), len(vector)),
        )

    def cache_stats(self) -> dict[str, Any]:
        row = self.conn.execute("SELECT model, COUNT(*) n FROM embed_cache GROUP BY model").fetchall()
        return {r["model"]: r["n"] for r in row}

    # -- writing -----------------------------------------------------------
    def reset_corpus(self) -> None:
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()

    def upsert_chunks(self, chunks: Iterable[PolicyChunk], vectors: Sequence[Sequence[float]]) -> int:
        rows = []
        for chunk, vector in zip(chunks, vectors):
            rows.append(
                (
                    chunk.chunk_id,
                    chunk.policy_id,
                    chunk.version,
                    chunk.status,
                    int(chunk.binding),
                    chunk.doc_type,
                    chunk.clause_no,
                    chunk.clause_title,
                    chunk.severity_class or "",
                    ",".join(chunk.jurisdiction),
                    ",".join(chunk.product_lines),
                    chunk.effective_date.isoformat() if chunk.effective_date else "",
                    int(chunk.is_guidance),
                    chunk.char_count,
                    chunk.token_estimate,
                    chunk.text,
                    chunk.model_dump_json(),
                    vector_to_blob(vector),
                    self.embed_model,
                    text_hash(chunk.text),
                )
            )
        self.conn.executemany(
            """INSERT INTO chunks(chunk_id,policy_id,version,status,binding,doc_type,clause_no,clause_title,
               severity_class,jurisdiction,product_lines,effective_date,is_guidance,char_count,token_estimate,
               text,payload,vector,embed_model,text_hash)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(chunk_id) DO UPDATE SET
                 policy_id=excluded.policy_id, version=excluded.version, status=excluded.status,
                 binding=excluded.binding, doc_type=excluded.doc_type, clause_no=excluded.clause_no,
                 clause_title=excluded.clause_title, severity_class=excluded.severity_class,
                 jurisdiction=excluded.jurisdiction, product_lines=excluded.product_lines,
                 effective_date=excluded.effective_date, is_guidance=excluded.is_guidance,
                 char_count=excluded.char_count, token_estimate=excluded.token_estimate,
                 text=excluded.text, payload=excluded.payload, vector=excluded.vector,
                 embed_model=excluded.embed_model, text_hash=excluded.text_hash""",
            rows,
        )
        self.conn.commit()
        return len(rows)

    def upsert_cases(self, cases: Iterable[HistoricalCase], vectors: Sequence[Sequence[float]]) -> int:
        rows = []
        for case, vector in zip(cases, vectors):
            rows.append(
                (
                    case.case_id,
                    case.received_date.isoformat() if case.received_date else "",
                    case.jurisdiction,
                    case.product,
                    case.adjudication.severity,
                    case.adjudication.penalty_band,
                    ",".join(case.adjudication.cited_clauses),
                    int(case.adjudication.regulator_notified),
                    case.narrative,
                    case.model_dump_json(),
                    vector_to_blob(vector),
                    self.embed_model,
                    text_hash(case.search_text()),
                )
            )
        self.conn.executemany(
            """INSERT INTO cases(case_id,received,jurisdiction,product,severity,penalty_band,cited,regulator,
               text,payload,vector,embed_model,text_hash)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(case_id) DO UPDATE SET
                 received=excluded.received, jurisdiction=excluded.jurisdiction, product=excluded.product,
                 severity=excluded.severity, penalty_band=excluded.penalty_band, cited=excluded.cited,
                 regulator=excluded.regulator, text=excluded.text, payload=excluded.payload,
                 vector=excluded.vector, embed_model=excluded.embed_model, text_hash=excluded.text_hash""",
            rows,
        )
        self.conn.commit()
        return len(rows)

    # -- reading -----------------------------------------------------------
    def count_chunks(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"])

    def count_cases(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) c FROM cases").fetchone()["c"])

    def iter_chunks(self, *, statuses: Sequence[str] | None = None) -> list[PolicyChunk]:
        query = "SELECT payload FROM chunks"
        params: tuple[Any, ...] = ()
        if statuses:
            query += " WHERE status IN (%s)" % ",".join("?" * len(statuses))
            params = tuple(statuses)
        query += " ORDER BY policy_id, clause_no"
        return [PolicyChunk.model_validate(json.loads(row["payload"])) for row in self.conn.execute(query, params)]

    def iter_clause_index(self, *, statuses: Sequence[str] | None = None) -> list[tuple[PolicyChunk, np.ndarray]]:
        query = "SELECT payload, vector FROM chunks"
        params: tuple[Any, ...] = ()
        if statuses:
            query += " WHERE status IN (%s)" % ",".join("?" * len(statuses))
            params = tuple(statuses)
        out: list[tuple[PolicyChunk, np.ndarray]] = []
        for row in self.conn.execute(query, params):
            vector = blob_to_vector(row["vector"])
            if vector is None:
                continue
            out.append((PolicyChunk.model_validate(json.loads(row["payload"])), vector))
        return out

    def chunk_matrix(self, statuses: Sequence[str] | None = None) -> tuple[list[PolicyChunk], np.ndarray]:
        pairs = self.iter_clause_index(statuses=statuses)
        if not pairs:
            return [], np.zeros((0, 0), dtype=np.float32)
        chunks = [p[0] for p in pairs]
        matrix = np.vstack([p[1] for p in pairs])
        return chunks, matrix

    def get_chunk(self, chunk_id: str) -> PolicyChunk | None:
        row = self.conn.execute("SELECT payload FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return PolicyChunk.model_validate(json.loads(row["payload"])) if row else None

    def chunks_for_clause(self, clause_no: str) -> list[PolicyChunk]:
        rows = self.conn.execute(
            "SELECT payload FROM chunks WHERE clause_no=? ORDER BY effective_date DESC", (clause_no,)
        ).fetchall()
        return [PolicyChunk.model_validate(json.loads(r["payload"])) for r in rows]

    def get_clause(self, clause_no: str, *, prefer_status: str = "active") -> PolicyChunk | None:
        """Resolve a clause reference. Prefers a binding/active chunk, then anything else.

        The version-confusion failure mode (quoting the 2024 threshold in a 2026 assessment)
        starts right here, so resolution order is explicit and logged, never accidental.
        """
        candidates = self.chunks_for_clause(clause_no)
        if not candidates:
            return None
        for candidate in candidates:
            if candidate.status == prefer_status and candidate.binding:
                return candidate
        for candidate in candidates:
            if candidate.status == prefer_status:
                return candidate
        log.warning("clause %s resolved to a non-active version (%s)", clause_no, candidates[0].citation)
        return candidates[0]

    def policy_ids(self) -> list[str]:
        rows = self.conn.execute("SELECT DISTINCT policy_id FROM chunks ORDER BY policy_id").fetchall()
        return [r["policy_id"] for r in rows]

    def policy_summary(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT policy_id, version, status, COUNT(*) clauses, SUM(token_estimate) tokens,
                      MIN(effective_date) effective, MAX(is_guidance) guidance
               FROM chunks GROUP BY policy_id, version, status ORDER BY policy_id"""
        ).fetchall()
        return [dict(r) for r in rows]

    def iter_cases(self) -> list[HistoricalCase]:
        rows = self.conn.execute("SELECT payload FROM cases ORDER BY received").fetchall()
        return [HistoricalCase.model_validate(json.loads(r["payload"])) for r in rows]

    def get_case(self, case_id: str) -> HistoricalCase | None:
        row = self.conn.execute("SELECT payload FROM cases WHERE case_id=?", (case_id,)).fetchone()
        return HistoricalCase.model_validate(json.loads(row["payload"])) if row else None

    def case_matrix(self) -> tuple[list[HistoricalCase], np.ndarray]:
        rows = self.conn.execute("SELECT payload, vector FROM cases").fetchall()
        cases: list[HistoricalCase] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            vector = blob_to_vector(row["vector"])
            if vector is None:
                continue
            cases.append(HistoricalCase.model_validate(json.loads(row["payload"])))
            vectors.append(vector)
        if not cases:
            return [], np.zeros((0, 0), dtype=np.float32)
        return cases, np.vstack(vectors)

    # -- corpus fingerprint ------------------------------------------------
    def fingerprint(self) -> str:
        rows = self.conn.execute("SELECT chunk_id, text_hash FROM chunks ORDER BY chunk_id").fetchall()
        digest = hashlib.sha256()
        for row in rows:
            digest.update(row["chunk_id"].encode())
            digest.update((row["text_hash"] or "").encode())
        return digest.hexdigest()[:16]

    def require_corpus(self, *, expected: str | None = None) -> None:
        if self.count_chunks() == 0:
            raise StoreError("index is empty — run `python -m pca index --rebuild` first")
        if expected is not None:
            stored = self.meta_get("fingerprint")
            if stored and stored != expected:
                raise StoreError(
                    f"index is stale (fingerprint {stored} != {expected}); run `python -m pca index --rebuild`"
                )

    def record_build(self, *, stats: dict[str, Any], strategy: str, embed_model: str) -> None:
        self.meta_set("last_build", {"at": datetime.now(timezone.utc).isoformat(), "stats": stats,
                                     "strategy": strategy, "embed_model": embed_model})
        self.meta_set("fingerprint", self.fingerprint())
        self.meta_set("strategy", strategy)
        self.meta_set("embed_model", embed_model)

    def last_build(self) -> dict[str, Any]:
        return self.meta_get("last_build", {})

    def stats(self) -> dict[str, Any]:
        chunk_row = self.conn.execute(
            "SELECT COUNT(*) n, SUM(token_estimate) tokens, AVG(char_count) avg_chars FROM chunks"
        ).fetchone()
        case_row = self.conn.execute("SELECT COUNT(*) n FROM cases").fetchone()
        return {
            "db_path": str(self.path),
            "chunks": chunk_row["n"] or 0,
            "estimated_tokens": int(chunk_row["tokens"] or 0),
            "avg_chunk_chars": round(chunk_row["avg_chars"] or 0, 1),
            "cases": case_row["n"] or 0,
            "policies": len(self.policy_ids()),
            "fingerprint": self.meta_get("fingerprint"),
            "last_build": self.last_build(),
            "embed_cache": self.cache_stats(),
        }

    # -- audit trail -------------------------------------------------------
    def save_assessment(self, payload: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO assessments(run_id,case_id,created,mode,provider,model,verdict,severity,
               band,confidence,human_review,latency_ms,cost_usd,payload) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                payload.get("run_id"),
                payload.get("case_id"),
                payload.get("generated_at"),
                payload.get("mode"),
                payload.get("provider"),
                payload.get("model"),
                payload.get("overall_verdict"),
                payload.get("overall_severity"),
                (payload.get("penalty") or {}).get("band"),
                payload.get("confidence"),
                int(bool(payload.get("requires_human_review"))),
                payload.get("latency_ms"),
                float((payload.get("usage") or {}).get("cost_usd") or 0.0),
                json.dumps(payload, default=str),
            ),
        )
        self.conn.commit()

    def recent_assessments(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT run_id,case_id,created,mode,verdict,severity,band,confidence,human_review,latency_ms,cost_usd "
            "FROM assessments ORDER BY created DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def log_event(self, *, run_id: str, kind: str, payload: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO events(created,run_id,kind,payload) VALUES(?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), run_id, kind, json.dumps(payload, default=str)),
        )
        self.conn.commit()
