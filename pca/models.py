"""Domain model. This module is the contract between every layer.

If a field is not modelled here, it does not cross a layer boundary — that single habit is
what keeps a multi-step LLM system debuggable.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from typing import Any, Iterable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .text_utils import normalise_space

Severity = Literal["critical", "major", "minor", "advisory"]
Verdict = Literal["violation", "no_violation", "indeterminate"]
FindingVerdict = Literal["violation", "no_violation", "indeterminate"]
PenaltyBand = Literal["none", "low", "moderate", "high", "severe", "referral"]

SEVERITY_ORDER: dict[str, int] = {"advisory": 0, "minor": 1, "major": 2, "critical": 3}
BAND_ORDER: dict[str, int] = {"none": 0, "low": 1, "moderate": 2, "high": 3, "severe": 4, "referral": 5}


def short_hash(text: str, length: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:length]


def parse_date(value: Any) -> Optional[date]:
    if isinstance(value, date):
        return value
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


class Money(BaseModel):
    ccy: str = "USD"
    amount: float = 0.0

    def to_usd(self, fx: dict[str, float]) -> float:
        rate = float(fx.get(self.ccy.upper(), 1.0))
        return round(self.amount * rate, 2)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.ccy} {self.amount:,.0f}"


class CaseRecord(BaseModel):
    """A case as it arrives from the case-management system (or a complaint intake form)."""

    model_config = ConfigDict(extra="allow")

    case_id: str
    received_date: Optional[date] = None
    status: str = ""
    jurisdiction: str = ""
    product: str = ""
    channel: str = ""
    complainant_type: str = ""
    policy_number: str = ""
    policy_inception: Optional[date] = None
    referral_source: str = ""
    assigned_to: str = ""
    claimed_amount: Optional[Money] = None
    paid_amount: Optional[Money] = None
    narrative: str = ""
    allegations: list[str] = Field(default_factory=list)
    system_facts: dict[str, Any] = Field(default_factory=dict)
    documents_on_file: list[str] = Field(default_factory=list)
    customer_context: dict[str, Any] = Field(default_factory=dict)
    assessor_notes: str = ""

    @field_validator("allegations", "documents_on_file", mode="before")
    @classmethod
    def _list_of_str(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return [str(v) for v in value]

    # -- convenience -------------------------------------------------------
    @property
    def allegation_text(self) -> str:
        return " ".join(self.allegations)

    @property
    def has_vulnerability_indicators(self) -> bool:
        return bool((self.customer_context or {}).get("vulnerability_indicators"))

    @property
    def age(self) -> Optional[int]:
        value = (self.customer_context or {}).get("age")
        return int(value) if isinstance(value, (int, float)) else None

    def claimed_usd(self, fx: dict[str, float]) -> Optional[float]:
        return self.claimed_amount.to_usd(fx) if self.claimed_amount else None

    def paid_usd(self, fx: dict[str, float]) -> Optional[float]:
        return self.paid_amount.to_usd(fx) if self.paid_amount else None

    def search_text(self) -> str:
        parts = [
            self.product,
            self.channel.replace("_", " "),
            self.jurisdiction,
            self.allegation_text,
            self.narrative,
            " ".join(str(k).replace("_", " ") for k in self.system_facts if self.system_facts.get(k) is not None),
        ]
        return normalise_space(" ".join(p for p in parts if p))

    def fact(self, name: str) -> Any:
        return self.system_facts.get(name)


class Adjudication(BaseModel):
    """How a human panel actually decided a historical case."""

    model_config = ConfigDict(extra="allow")

    substantiated: bool = False
    partly_substantiated: bool = False
    cited_clauses: list[str] = Field(default_factory=list)
    gold_clauses: list[str] = Field(default_factory=list)
    severity: Severity = "advisory"
    penalty_band: PenaltyBand = "none"
    penalty_usd: float = 0.0
    outcome: str = ""
    regulator_notified: bool = False
    root_cause_code: str = ""
    days_to_resolve: Optional[int] = None
    aggravating: list[str] = Field(default_factory=list)
    mitigating: list[str] = Field(default_factory=list)

    @property
    def overall_verdict(self) -> Verdict:
        if self.substantiated:
            return "violation"
        return "no_violation"


class HistoricalCase(CaseRecord):
    closed_date: Optional[date] = None
    adjudication: Adjudication = Field(default_factory=Adjudication)
    audit: dict[str, Any] = Field(default_factory=dict)

    def summary(self, max_chars: int = 340) -> str:
        head = normalise_space(self.narrative)
        if len(head) > max_chars:
            head = head[: max_chars - 1].rstrip() + "…"
        cites = ", ".join(self.adjudication.cited_clauses) or "no breach found"
        return (
            f"{self.case_id} [{self.product}/{self.jurisdiction}] "
            f"{self.adjudication.severity}/{self.adjudication.penalty_band}: {head} "
            f"(cited: {cites}; outcome: {self.adjudication.outcome[:120]})"
        )


class EvalExample(BaseModel):
    eval_id: str
    case: CaseRecord
    expected: dict[str, Any] = Field(default_factory=dict)

    @property
    def gold_clauses(self) -> list[str]:
        return list(self.expected.get("gold_clauses") or [])

    @property
    def core_clauses(self) -> list[str]:
        return list(self.expected.get("core_clauses") or self.gold_clauses)


class PolicyDoc(BaseModel):
    model_config = ConfigDict(extra="allow")

    policy_id: str
    title: str
    version: str = "0"
    status: str = "active"
    binding: bool = True
    doc_type: str = "policy"
    owner: str = ""
    approver: str = ""
    effective_date: Optional[date] = None
    review_date: Optional[date] = None
    supersedes: str = ""
    superseded_by: str = ""
    jurisdiction: list[str] = Field(default_factory=list)
    product_lines: list[str] = Field(default_factory=list)
    classification: str = "internal"
    regulatory_anchors: list[str] = Field(default_factory=list)
    path: Optional[str] = None
    front_matter: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_current(self) -> bool:
        return self.status == "active" and self.binding

    @property
    def version_tag(self) -> str:
        return f"{self.policy_id}@v{self.version}"


class PolicyChunk(BaseModel):
    """One retrievable unit of policy text — normally one clause."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str
    policy_id: str
    policy_title: str = ""
    version: str = "0"
    status: str = "active"
    binding: bool = True
    doc_type: str = "policy"
    clause_no: str = ""
    clause_title: str = ""
    section: str = ""
    text: str = ""
    severity_class: Optional[Severity] = None
    control_type: str = ""
    owner: str = ""
    applies_to: str = ""
    evidence: str = ""
    jurisdiction: list[str] = Field(default_factory=list)
    product_lines: list[str] = Field(default_factory=list)
    effective_date: Optional[date] = None
    review_date: Optional[date] = None
    char_count: int = 0
    token_estimate: int = 0
    chunk_kind: str = "clause"  # clause | section | fixed | context
    is_guidance: bool = False

    @property
    def clause_ref(self) -> str:
        return self.clause_no or self.chunk_id

    @property
    def citation(self) -> str:
        title = f" — {self.clause_title}" if self.clause_title else ""
        flag = "" if (self.status == "active" and self.binding) else f" [{self.status}]"
        return f"{self.policy_id} v{self.version} {self.clause_no}{title}{flag}"

    @property
    def is_active(self) -> bool:
        return self.status == "active" and self.binding

    def plain_text(self) -> str:
        return normalise_space(re.sub(r"^#+\s*", "", self.text, flags=re.M))


class RetrievalFilters(BaseModel):
    """Metadata filters applied before scoring (cheap precision).

    Defaults encode the two filters that actually matter in this domain:
    * status — never let a superseded version answer a 2026 case;
    * guidance stays retrievable (handlers quote it in file notes), but a *finding* may not rest
      on it — that is enforced by the guardrail, not by hiding it, so the model can reason about
      "the handler followed the guidance, and the guidance is not the standard".
    """

    policy_ids: list[str] = Field(default_factory=list)
    exclude_policy_ids: list[str] = Field(default_factory=list)
    jurisdictions: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    statuses: list[str] = Field(default_factory=lambda: ["active"])
    require_binding: bool = False

    def allows(self, chunk: PolicyChunk) -> bool:
        if self.policy_ids and chunk.policy_id not in self.policy_ids:
            return False
        if chunk.policy_id in self.exclude_policy_ids:
            return False
        if self.statuses and chunk.status not in self.statuses:
            return False
        if self.require_binding and not chunk.binding:
            return False
        if self.jurisdictions and chunk.jurisdiction:
            if not set(j.upper() for j in self.jurisdictions) & set(j.upper() for j in chunk.jurisdiction):
                return False
        if self.products and chunk.product_lines and "all" not in [p.lower() for p in chunk.product_lines]:
            if not set(p.lower() for p in self.products) & set(p.lower() for p in chunk.product_lines):
                return False
        return True


class SearchHit(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunk: PolicyChunk
    score: float = 0.0
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    sources: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)

    @property
    def clause_no(self) -> str:
        return self.chunk.clause_no


class RetrievedContext(BaseModel):
    """The bundle that gets handed to the generator — keep it explicit so it is auditable."""

    query: str
    #: every query that contributed to this bundle. Multi-query retrieval that only records the
    #: first one cannot be debugged, because "why is this clause here?" has more than one answer.
    queries: list[str] = Field(default_factory=list)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    hits: list[SearchHit] = Field(default_factory=list)
    dense_hits: list[SearchHit] = Field(default_factory=list)
    sparse_hits: list[SearchHit] = Field(default_factory=list)
    dropped_superseded: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)

    @property
    def clause_ids(self) -> list[str]:
        return [h.chunk.clause_no for h in self.hits]

    @property
    def chunks(self) -> list[PolicyChunk]:
        return [h.chunk for h in self.hits]

    def as_markdown(self, max_chars: int | None = None) -> str:
        blocks = []
        for hit in self.hits:
            c = hit.chunk
            meta = [
                f"**{c.citation}**",
                f"severity_class: {c.severity_class or '-'} | control: {c.control_type or '-'} "
                f"| effective: {c.effective_date or '-'} | status: {c.status}"
                + (" | GUIDANCE-NOT-BINDING" if c.is_guidance else ""),
            ]
            blocks.append("\n".join(meta) + "\n" + c.plain_text())
        text = "\n\n---\n\n".join(blocks)
        if max_chars and len(text) > max_chars:
            text = text[: max_chars - 1].rstrip() + "…"
        return text


class FactObservation(BaseModel):
    """One normalised fact, with where it came from — provenance matters for disputes."""

    fact: str
    value: Any = None
    unit: str = ""
    source: str = "system"  # system | narrative | derived | missing
    confidence: float = 1.0
    evidence: str = ""


class FactSet(BaseModel):
    """Normalised facts for one case, with provenance.

    Kept as a first-class model (rather than a plain dict) because three different layers need to
    answer "how do we know this?" about the same value, and because 'missing' must be
    representable — an absent fact is not False and is not 0.
    """

    case_id: str
    observations: dict[str, FactObservation] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    def value(self, name: str, default: Any = None) -> Any:
        observation = self.observations.get(name)
        if observation is None or observation.value is None:
            return default
        return observation.value

    def as_dict(self) -> dict[str, Any]:
        return {name: obs.value for name, obs in sorted(self.observations.items()) if obs.value is not None}

    @property
    def missing(self) -> list[str]:
        return sorted(n for n, o in self.observations.items() if o.value is None and o.source == "missing")

    @property
    def inferred(self) -> list[str]:
        return sorted(n for n, o in self.observations.items() if o.source in {"narrative", "derived"})

    def present_keys(self) -> list[str]:
        return sorted(n for n, o in self.observations.items() if o.value is not None)

    def rule_relevant_missing(self, facts_needed: Iterable[str]) -> list[str]:
        needed = set(facts_needed)
        return sorted(
            name
            for name, obs in self.observations.items()
            if name in needed and (obs.value is None or obs.source == "missing")
        )

    def markdown_table(self) -> str:
        rows = ["| fact | value | unit | source | conf | evidence |", "|---|---|---|---|---|---|"]
        for name, obs in sorted(self.observations.items()):
            if obs.value is None:
                continue
            evidence = (obs.evidence or "").replace("|", "/")
            rows.append(
                f"| {name} | {obs.value} | {obs.unit or '-'} | {obs.source} | {obs.confidence:.2f} "
                f"| {evidence[:110]} |"
            )
        return "\n".join(rows)


class RuleCheck(BaseModel):
    rule_id: str
    clause: str
    policy_id: str = ""
    fired: bool = False
    severity: Severity = "minor"
    weight: float = 1.0
    rationale: str = ""
    detail: str = ""
    tags: list[str] = Field(default_factory=list)
    fact: str = ""
    observed: Any = None
    threshold: Any = None


class SimilarCase(BaseModel):
    case_id: str
    score: float = 0.0
    severity: Severity = "advisory"
    penalty_band: PenaltyBand = "none"
    penalty_usd: float = 0.0
    cited_clauses: list[str] = Field(default_factory=list)
    outcome: str = ""
    summary: str = ""
    regulator_notified: bool = False


class Finding(BaseModel):
    """The model's judgement about ONE clause. Never a bundle of clauses."""

    clause_id: str
    policy_id: str = ""
    policy_version: str = ""
    clause_title: str = ""
    verdict: FindingVerdict = "indeterminate"
    severity: Severity = "minor"
    confidence: float = 0.5
    quoted_text: str = ""
    reasoning: str = ""
    customer_impact: str = ""
    remediation: str = ""
    rule_refs: list[str] = Field(default_factory=list)
    # filled in by the guardrail step, never trusted from the model:
    quote_verified: bool = False
    citation_verified: bool = False
    was_retrieved: bool = False
    superseded: bool = False
    is_guidance: bool = False


class Penalty(BaseModel):
    band: PenaltyBand = "none"
    amount_usd: float = 0.0
    base_usd: float = 0.0
    multipliers: dict[str, float] = Field(default_factory=dict)
    findings_by_severity: dict[str, int] = Field(default_factory=dict)
    rationale: str = ""
    precedent_bands: list[str] = Field(default_factory=list)


class GuardrailFlag(BaseModel):
    code: str
    severity: Literal["info", "warning", "blocking"] = "warning"
    message: str = ""
    refs: list[str] = Field(default_factory=list)


class Assessment(BaseModel):
    """The final artefact. Serialise this; never re-derive it from the model's prose."""

    case_id: str
    run_id: str = ""
    generated_at: str = ""
    mode: str = "workflow"  # workflow | agent
    provider: str = ""
    model: str = ""
    prompt_version: str = ""
    pipeline_version: str = ""

    summary: str = ""
    overall_verdict: Verdict = "indeterminate"
    overall_severity: Severity = "advisory"
    confidence: float = 0.0
    findings: list[Finding] = Field(default_factory=list)
    penalty: Penalty = Field(default_factory=Penalty)

    facts: dict[str, Any] = Field(default_factory=dict)
    fact_observations: list[FactObservation] = Field(default_factory=list)
    rule_checks: list[RuleCheck] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)

    cited_clauses: list[str] = Field(default_factory=list)
    retrieved_clauses: list[str] = Field(default_factory=list)
    similar_cases: list[SimilarCase] = Field(default_factory=list)

    guardrail_flags: list[GuardrailFlag] = Field(default_factory=list)
    requires_human_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    steps: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)

    @property
    def violated_clauses(self) -> list[str]:
        return [f.clause_id for f in self.findings if f.verdict == "violation"]

    @property
    def blocking_flags(self) -> list[GuardrailFlag]:
        return [g for g in self.guardrail_flags if g.severity == "blocking"]

    def citation_validity(self) -> float:
        """Fraction of violation findings with a verified citation (1.0 when no findings)."""
        viol = [f for f in self.findings if f.verdict == "violation"]
        if not viol:
            return 1.0
        return round(sum(1 for f in viol if f.citation_verified and f.quote_verified) / len(viol), 4)

    def cites_superseded(self) -> list[str]:
        return sorted({f.clause_id for f in self.findings if f.verdict == "violation" and f.superseded})

    def to_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------
# Agent plumbing
# --------------------------------------------------------------------------
class ToolCall(BaseModel):
    id: str = ""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    call_id: str = ""
    name: str
    ok: bool = True
    content: Any = None
    error: str = ""
    latency_ms: float = 0.0


class AgentStep(BaseModel):
    index: int
    thought: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    results: list[ToolResult] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    note: str = ""


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
class EvalCaseResult(BaseModel):
    eval_id: str
    case_id: str
    expected_verdict: str = ""
    predicted_verdict: str = ""
    verdict_correct: bool = False
    gold_clauses: list[str] = Field(default_factory=list)
    #: the subset of gold the assessment cannot be right without. Retrieval is gated on these; full
    #: gold recall is reported alongside because gold also contains clauses a senior assessor raises
    #: from experience (root-cause reporting, QA sampling) that the case text never names.
    core_clauses: list[str] = Field(default_factory=list)
    core_recall_at_k: dict[str, float] = Field(default_factory=dict)
    retrieved_clauses: list[str] = Field(default_factory=list)
    cited_clauses: list[str] = Field(default_factory=list)
    recall_at_k: dict[str, float] = Field(default_factory=dict)
    precision_at_k: dict[str, float] = Field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[str, float] = Field(default_factory=dict)
    clause_precision: float = 0.0
    clause_recall: float = 0.0
    clause_f1: float = 0.0
    expected_severity: str = ""
    predicted_severity: str = ""
    severity_within_1: bool = False
    expected_band: str = ""
    predicted_band: str = ""
    band_within_1: bool = False
    citation_validity: float = 0.0
    superseded_citations: list[str] = Field(default_factory=list)
    review_flag_expected: bool = False
    review_flag_predicted: bool = False
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    notes: str = ""


class EvalReport(BaseModel):
    label: str = "run"
    created: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    cases: list[EvalCaseResult] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    gate: dict[str, Any] = Field(default_factory=dict)
