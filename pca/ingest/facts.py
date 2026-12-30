"""Fact normalisation and deterministic rule evaluation.

This module is the architectural spine of the project, so read it carefully.

An assessment must not depend on a language model being able to notice that "acknowledged 9
business days after receipt" exceeds a two-business-day limit. It will notice most of the time,
and "most of the time" is not a compliance standard. So:

1. Facts are *normalised* here (system fields first, narrative patterns as fallback, derived
   amounts last), each with provenance and confidence.
2. Threshold breaches are decided by ``RuleEngine`` against ``config/rules.yaml``.
3. The model is then asked to do what only it can do: interpret ambiguity, weigh precedent,
   explain reasoning, and decide what "reasonable" means where the rule has penumbra.

When a fact is unavailable the rule does NOT silently pass — it reports ``fact_unavailable`` so
the assessment either extracts the fact or routes to a human. Missing evidence is a finding, not
a zero.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from ..logging_setup import get_logger
from ..models import CaseRecord, FactObservation, FactSet, RuleCheck, normalise_space
from ..text_utils import find_sentence, sentences

log = get_logger("pca.facts")

# --------------------------------------------------------------------------
# Narrative extraction patterns
# --------------------------------------------------------------------------
#: fact -> regexes with one capture group (the number). Tried in order.
NUMERIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "ack_days": (
        r"acknowledg\w*[^.]{0,90}?on\s+business\s+day\s+(\d+)",
        r"acknowledg\w*[^.]{0,90}?(\d+)\s*(?:th|st|nd|rd)?\s*business\s+days?",
        r"(\d+)\s*business\s+days?\s+(?:after|from)\s+(?:the\s+)?(?:date\s+of\s+)?receipt",
    ),
    "decision_days": (
        r"decision[^.]{0,90}?(\d+)\s*calendar\s+days?\s+(?:after|later)",
        r"(\d+)\s*calendar\s+days?\s+(?:after|later)[^.]{0,60}?decision",
        r"decided\s+(\d+)\s*calendar\s+days?\s+later",
    ),
    "payment_days": (
        r"pay\w*[^.]{0,80}?(\d+)\s*(?:calendar\s+)?days?\s+after\s+approval",
        r"payment[^.]{0,80}?(\d+)\s*(?:calendar\s+)?days?\s+after\s+approval",
        r"paid\s+(\d+)\s*(?:calendar\s+)?days?\s+later",
    ),
    "complaint_ack_days": (
        r"complaint[^.]{0,120}?acknowledg\w*[^.]{0,60}?(\d+)\s*business\s+days?",
        r"acknowledged\s+on\s+business\s+day\s+(\d+)",
    ),
    "complaint_response_days": (
        r"(?:substantive|final)\s+response[^.]{0,80}?(\d+)\s*business\s+days?",
        r"(?:answered|replied|response)[^.]{0,80}?(\d+)\s*business\s+days?\s+(?:after|from)\s+receipt",
        r"(\d+)\s*business\s+days?[^.]{0,40}?(?:complaint|response)",
        r"answered\s+substantively\s+on\s+business\s+day\s+(\d+)",
    ),
    "free_look_days_offered": (
        r"free[-\s]?look[^.]{0,90}?(\d+)\s*(?:calendar\s+)?days?",
        r"stated\s+as\s+(\d+)\s*(?:calendar\s+)?days?[^.]{0,40}?free",
    ),
    "cancellation_notice_days": (
        r"(\d+)\s*calendar\s+days?\s+before\s+(?:the\s+)?(?:cancellation|effective|expiry|non-?renewal)",
        r"notice\s+(?:was\s+)?(\d+)\s*calendar\s+days?",
    ),
    "premium_refund_days": (
        r"refund\w*[^.]{0,90}?(\d+)\s*calendar\s+days?\s+after",
        r"paid\s+(\d+)\s*calendar\s+days?\s+after\s+(?:the\s+)?cancellation",
    ),
    "str_filed_within_days": (
        r"STR\s+was?\s+filed\s+(\d+)\s*days?",
        r"(\d+)\s*days?\s+after\s+(?:the\s+)?referral",
    ),
    "retention_days_over_limit": (
        r"(\d+)\s*days?\s+(?:beyond|past|over|beyond\s+the)\s+[^.]{0,40}?(?:schedule|retention)",
        r"retained\s+(\d+)\s*days?\s+past",
    ),
    "commission_clawback_pct": (
        r"(\d+(?:\.\d+)?)\s*%\s+of\s+[^.]{0,30}?commission",
        r"withheld\s+(\d+(?:\.\d+)?)\s*%",
    ),
    "breach_notification_days": (
        r"(?:reported|notified|escalat\w+|informed)[^.]{0,90}?(\d+)\s*calendar\s+days?\s+after\s+discovery",
        r"(\d+)\s*calendar\s+days?\s+after\s+discovery",
    ),
    # ADV-4.3 lives in the check-in call log, which is not a system field on an intake record, so the
    # only route to it is the narration. The phrasing is deliberately narrow ("check-in call … on day
    # 34"): a loose `on day (\d+)` would happily grab the 21-day limit in the same sentence and turn a
    # 34-day breach into a compliant file.
    "checkin_call_days": (
        r"check[-\s]?in\s+call[^.]{0,140}?on\s+day\s+(\d+)",
        r"check[-\s]?in[^.]{0,90}?(\d+)\s*calendar\s+days?\s+(?:after|from)\s+inception",
        r"on\s+day\s+(\d+)[^.]{0,60}?check[-\s]?in",
    ),
}

#: fact -> (patterns proving the condition holds, patterns proving it failed)
BOOL_PATTERNS: dict[str, dict[str, tuple[str, ...]]] = {
    "disclosure_signed_before_inception": {
        "false": (
            r"without a signed",
            r"no signed and dated proposal",
            r"incept\w*[^.]{0,60}before[^.]{0,60}(?:declaration|signature|proposal|acceptance)",
            r"signed\s+(\d+)\s*(?:calendar\s+)?days?\s+after\s+(?:the\s+)?(?:inception|contract)",
            r"proposal[^.]{0,60}accepted at \d{2}:\d{2}",
        ),
        "true": (r"signed and dated proposal", r"proposal[^.]{0,40}signed before inception"),
    },
    "preexisting_excluded_without_notice": {
        "true": (
            r"no (?:evidence|record)[^.]{0,90}(?:notified|notice|acknowledg|acceptance)",
            r"exclusion[^.]{0,80}never notified",
            r"applied (?:the |an )?exclusion[^.]{0,60}(?:never|not) notified",
            r"no written notice of the exclusion",
            r"applying a moratorium retrospectively",
        ),
        "false": (
            r"exclusion notice was (?:properly )?delivered",
            r"properly notified and electronically accepted",
            r"electronically accepted (?:at|before) inception",
            r"in plain language[^.]{0,40}(?:naming|with a review)",
        ),
    },
    "exclusion_cited_in_denial": {
        "false": (
            r"no clause (?:number|title)",
            r"did not (?:cite|identify)",
            r"referred only to ['“]?general exclusions",
            r"not identified by number",
            r"quotes only a heading",
            r"cited ['“]?general exclusions",
        ),
        "true": (r"cited ['“]?clause\s*\d", r"cites\s+['“]?clause", r"clause\s+\d+\.\d+\s*[—–-]"),
    },
    "consent_on_file": {
        "false": (r"no consent record", r"no record of consent", r"consent[^.]{0,40}does not exist"),
        "true": (r"consent record on file", r"consent was recorded"),
    },
    "kyc_documents_complete": {
        "false": (
            r"no cdd",
            r"cdd[^.]{0,50}incomplete",
            r"documents (?:were|was) never obtained",
            r"beneficial owner[^.]{0,60}(?:never|not) obtained",
            r"no kyc",
        ),
        "true": (r"cdd (?:was )?complete", r"kyc documents complete"),
    },
    "source_of_funds_evidenced": {
        "false": (
            r"no source[-\s]of[-\s]funds",
            r"source of funds[^.]{0,60}(?:not|never)",
            r"without documented source",
            r"source-of-funds documentation was not",
        ),
        "true": (r"source[-\s]of[-\s]funds evidence", r"documented source of funds"),
    },
    "sanction_screen_done": {
        "false": (
            r"no sanctions screening record",
            r"screening (?:record|evidence)[^.]{0,60}(?:absent|missing|not recorded)",
            r"no screening record",
            r"screening evidence[^.]{0,60}(?:no list version|shows no list version)",
            r"no list version",
            r"screening was run on the policyholder only",
        ),
        "true": (r"screening[^.]{0,80}(?:with list version|record retained with)",),
    },
    "str_filed": {
        "false": (
            r"no str (?:was )?filed",
            r"str was never filed",
            r"no suspicious transaction report",
            r"no internal referral was raised",
        ),
        "true": (r"str (?:was )?filed", r"filed with the financial intelligence unit", r"late str filed"),
    },
    "suitability_form_on_file": {
        "false": (r"no fact-find", r"fact-find (?:record )?(?:is )?absent", r"no suitability assessment"),
        "true": (r"fact-find (?:record )?exists", r"completed fact-find", r"fact-find is dated"),
    },
    "risk_profile_mismatch": {
        "true": (
            r"risk profile[^.]{0,90}(?:while|however|but|inconsist|contradic|mismatch)",
            r"conservative[^.]{0,140}(?:risk rating (?:of )?5|equity-linked|surrender charge)",
            r"profile mismatch",
            r"risk rating (?:of )?[45] of 5",
        ),
        "false": (r"risk profile (?:is |was )?consistent", r"no risk profile mismatch"),
    },
    "sales_target_disclosed": {
        "false": (
            r"no written disclosure of the target",
            r"target[^.]{0,60}not disclosed",
            r"incentive not disclosed",
            r"no written disclosure",
        ),
        "true": (r"target was disclosed", r"disclosed the target in writing"),
    },
    "advice_documented": {
        "false": (r"no advice record", r"advice record[^.]{0,50}(?:absent|does not exist)", r"does not record the"),
        "true": (r"advice record[^.]{0,50}(?:exists|records)",),
    },
    "third_party_payer_declared": {
        "false": (
            r"no written rationale",
            r"no manager approval",
            r"third[-\s]party (?:payout|payment|premium)[^.]{0,60}(?:without|no) ",
            r"paid to a third party[^.]{0,40}no rationale",
        ),
        "true": (r"third[-\s]party (?:payment|payout)[^.]{0,60}approved", r"rationale approved by"),
    },
    "data_shared_with_unauthorised_recipient": {
        "true": (
            r"unauthorised recipient",
            r"to an unrelated recipient",
            r"forwarded[^.]{0,80}marketing",
            r"used[^.]{0,60}for marketing",
            r"personal spreadsheet",
            r"shared with[^.]{0,60}(?:marketing|distributor)",
            r"sent[^.]{0,60}to an unrelated",
            r"exported[^.]{0,60}(?:personal|shared laptop)",
        ),
        "false": (r"recipient under a written data processing agreement", r"lawful basis recorded"),
    },
    "sublimit_ignored": {
        "true": (
            r"exceeded (?:the |an )?sub-?limit",
            r"paid above (?:the |a )?sub-?limit",
            r"against a [a-z ]{0,20}sub-?limit of",
            r"payment exceeded the sub-?limit",
        ),
        "false": (r"sub-?limits? (?:were |was )?respected", r"respected the [a-z ]{0,20}sub-?limit"),
    },
    "subrogation_assessment_done": {
        "false": (r"no subrogation assessment", r"recovery desk was never engaged", r"no recovery assessment"),
        "true": (r"subrogation (?:was )?assessed", r"subrogation assessment (?:recorded|note)", r"recovery assessment recorded"),
    },
    # SUW-6.1 is an assurance control, so "missing from the register" is the whole test: there is no
    # threshold, only whether the record exists. The true-side patterns are deliberately narrow. This
    # one was written against a sentence that says the record "is missing from the QA register although
    # the branch's monthly sample was otherwise completed" — a looser true-pattern ending in
    # "completed" would have matched that clause and cleared the breach it describes.
    "qa_sample_record_on_file": {
        "false": (
            r"QA sample record[^.]{0,80}?missing",
            r"no QA sample record",
            r"QA register[^.]{0,60}?(?:no|absent) (?:record|entry)",
            r"file[^.]{0,40}?not (?:in|on) the QA (?:register|sample)",
        ),
        "true": (
            r"QA sample record (?:is |was )?(?:present|on file|logged|completed)",
            r"QA register (?:contains|shows) (?:a |the )?(?:record|entry|sample)",
            r"sampled in the [^.]{0,30}?QA (?:register|sample)",
        ),
    },
}

_PREFER_CONTEXT = {
    "complaint_ack_days": ("complaint", "complaints"),
    "complaint_response_days": ("complaint", "response", "reply"),
    "checkin_call_days": ("check-in", "check in", "inception"),
}


def _compile(patterns: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.I) for p in patterns]


def _first_number(text: str, patterns: list[re.Pattern[str]], *, prefer: tuple[str, ...] = ()) -> tuple[Any, str]:
    """Extract one number, preferring sentences that mention the context keywords."""
    passes: list[Iterable[str]] = ()
    if prefer:
        passes = (
            [s for s in sentences(text) if any(word in s.lower() for word in prefer)],
            sentences(text),
            [text],
        )
    else:
        passes = (sentences(text), [text])
    for window in passes:
        for sentence in window:
            for pattern in patterns:
                match = pattern.search(sentence)
                if match:
                    raw = match.group(1)
                    try:
                        value: Any = float(raw) if "." in raw else int(raw)
                    except ValueError:
                        continue
                    return value, normalise_space(sentence)[:300]
    return None, ""


def _first_bool(text: str, spec: Mapping[str, tuple[str, ...]]) -> tuple[Any, str]:
    for pattern in _compile(spec.get("false", ())):
        sentence = find_sentence(text, pattern)
        if sentence:
            return False, normalise_space(sentence)[:300]
    for pattern in _compile(spec.get("true", ())):
        sentence = find_sentence(text, pattern)
        if sentence:
            return True, normalise_space(sentence)[:300]
    return None, ""


class FactExtractor:
    """Merge system facts, narrative patterns and derived amounts into one FactSet."""

    def __init__(self, catalog: Mapping[str, Any] | None = None, fx: Mapping[str, float] | None = None) -> None:
        self.catalog = dict(catalog or {})
        self.fx = dict(fx or {})

    def extract(self, case: CaseRecord, *, include_missing: bool = True) -> FactSet:
        fact_set = FactSet(case_id=case.case_id)
        names = set(self.catalog) | set(case.system_facts)
        names |= set(NUMERIC_PATTERNS) | set(BOOL_PATTERNS)
        narrative = case.narrative or ""

        for name in sorted(names):
            unit = str((self.catalog.get(name) or {}).get("unit", ""))
            fact_type = str((self.catalog.get(name) or {}).get("type", ""))
            system_value = case.system_facts.get(name)
            if system_value is not None:
                fact_set.observations[name] = FactObservation(
                    fact=name, value=system_value, unit=unit, source="system", confidence=1.0,
                    evidence="case-management extract",
                )
                continue

            value: Any = None
            source = "missing"
            evidence = ""
            confidence = 0.0

            if name == "claimed_amount_usd":
                derived = case.claimed_usd(self.fx)
                if derived is not None:
                    value, source, confidence = derived, "derived", 0.95
                    evidence = f"{case.claimed_amount} converted at configured FX rate"
            elif name == "paid_amount_usd":
                derived = case.paid_usd(self.fx)
                if derived is not None:
                    value, source, confidence = derived, "derived", 0.95
                    evidence = f"{case.paid_amount} converted at configured FX rate"
            elif fact_type == "bool" or name in BOOL_PATTERNS:
                value, evidence = _first_bool(narrative, BOOL_PATTERNS.get(name, {"true": (), "false": ()}))
                source, confidence = ("narrative", 0.7) if value is not None else ("missing", 0.0)
            elif name in NUMERIC_PATTERNS:
                value, evidence = _first_number(narrative, _compile(NUMERIC_PATTERNS[name]),
                                                prefer=_PREFER_CONTEXT.get(name, ()))
                source, confidence = ("narrative", 0.7) if value is not None else ("missing", 0.0)

            if value is None:
                if name == "claimed_amount_usd" and case.claimed_amount is None:
                    fact_set.warnings.append("no claimed amount on file; amount-scaled rules cannot run")
                if include_missing:
                    fact_set.observations[name] = FactObservation(
                        fact=name, value=None, unit=unit, source="missing", confidence=0.0
                    )
                continue

            if fact_type == "int" and isinstance(value, float):
                value = int(round(value))
            fact_set.observations[name] = FactObservation(
                fact=name, value=value, unit=unit, source=source, confidence=confidence, evidence=evidence
            )

        # cross-check: system value vs narrative value disagreeing is a data-quality flag
        for name, observation in fact_set.observations.items():
            if observation.source != "system" or name not in NUMERIC_PATTERNS:
                continue
            narrative_value, evidence = _first_number(
                narrative, _compile(NUMERIC_PATTERNS[name]), prefer=_PREFER_CONTEXT.get(name, ())
            )
            if narrative_value is None:
                continue
            try:
                if abs(float(narrative_value) - float(observation.value)) > 0.5:
                    fact_set.warnings.append(
                        f"{name}: system says {observation.value} but narrative says {narrative_value}"
                    )
            except (TypeError, ValueError):
                continue
        return fact_set


def compare(op: str, observed: Any, expected: Any) -> bool:
    """The only place comparison operators live. Keep it boring and total."""
    if op in {"exists", "present"}:
        return observed is not None
    if op == "missing":
        return observed is None
    if op == "is_true":
        return observed is True
    if op == "is_false":
        return observed is False
    if observed is None:
        return False
    if op == "in":
        return observed in (expected or [])
    if op == "between":
        low, high = expected
        return _num(observed) is not None and float(low) <= _num(observed) <= float(high)
    left, right = _num(observed), _num(expected)
    if op == "==":
        return _normalise_text(observed) == _normalise_text(expected)
    if op == "!=":
        return _normalise_text(observed) != _normalise_text(expected)
    if left is None or right is None:
        return False
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    raise ValueError(f"unsupported operator '{op}'")


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _normalise_text(value: Any) -> str:
    return str(value).strip().lower()


class _FactPlaceholders(dict):
    """Format mapping that survives missing keys.

    ``rules.yaml`` rationales are templates ("paid {paid_amount_usd} of {claimed_amount_usd}") and
    a missing fact is a normal state, not an exception. ``str.format`` would raise KeyError, which
    would take the whole assessment down because of a display string. Naming the hole instead is
    both safer and more useful to a reviewer.
    """

    def __missing__(self, key: str) -> str:
        return f"<{key} unavailable>"


def _safe_format(template: str, values: Mapping[str, Any]) -> str:
    if "{" not in template:
        return template
    try:
        return template.format_map(_FactPlaceholders(values))
    except (ValueError, IndexError):  # malformed template in config: surface it, do not crash
        return template


class RuleEngine:
    """Evaluate config/rules.yaml against a FactSet."""

    def __init__(self, rules: Any) -> None:  # rules: pca.config.Rules
        self.rules = rules

    def needed_facts(self, clauses: Iterable[str] | None = None) -> set[str]:
        clause_set = {c.upper() for c in clauses or []}
        needed: set[str] = set()
        for rule in self.rules.rules:
            if clause_set and rule.get("clause", "").upper() not in clause_set:
                continue
            needed |= self._rule_facts(rule)
        return needed

    @staticmethod
    def _rule_facts(rule: Mapping[str, Any]) -> set[str]:
        facts: set[str] = set()
        when = rule.get("when") or {}
        if when.get("fact"):
            facts.add(str(when["fact"]))
        for extra in when.get("and") or []:
            if extra.get("fact"):
                facts.add(str(extra["fact"]))
        return facts

    def evaluate(self, facts: FactSet, *, only_clauses: Iterable[str] | None = None) -> list[RuleCheck]:
        checks: list[RuleCheck] = []
        only = {c.upper() for c in only_clauses} if only_clauses else None
        for rule in self.rules.rules:
            clause = str(rule.get("clause", ""))
            if only and clause.upper() not in only:
                continue
            when = rule.get("when") or {}
            main_fact = str(when.get("fact", ""))
            observed = facts.value(main_fact) if main_fact else None
            detail_parts: list[str] = []
            fired = False
            unavailable: list[str] = []

            if main_fact:
                if observed is None:
                    unavailable.append(main_fact)
                else:
                    fired = compare(str(when.get("op", ">=")), observed, when.get("value"))
                    detail_parts.append(
                        f"{main_fact}={observed} {when.get('op', '>=')} {when.get('value')}"
                    )
            for extra in when.get("and") or []:
                extra_fact = str(extra.get("fact", ""))
                extra_value = facts.value(extra_fact)
                if extra_value is None:
                    unavailable.append(extra_fact)
                    continue
                extra_hit = compare(str(extra.get("op", ">=")), extra_value, extra.get("value"))
                detail_parts.append(f"{extra_fact}={extra_value} {extra.get('op')} {extra.get('value')}")
                fired = fired and extra_hit

            rationale = _safe_format(str(rule.get("rationale", "")), facts.as_dict())

            checks.append(
                RuleCheck(
                    rule_id=str(rule["rule_id"]),
                    clause=clause,
                    policy_id=str(rule.get("policy_id", "")),
                    fired=bool(fired),
                    severity=str(rule.get("severity", "minor")),  # type: ignore[arg-type]
                    weight=float(rule.get("weight", 1.0)),
                    rationale=rationale,
                    detail="; ".join(detail_parts)
                    + (f" | fact_unavailable={','.join(sorted(set(unavailable)))}" if unavailable else ""),
                    tags=list(rule.get("tags") or []),
                    fact=main_fact,
                    observed=observed,
                    threshold=(when.get("value") if main_fact else None),
                )
            )
        fired = [c for c in checks if c.fired]
        log.debug("rule engine: %d/%d rules fired for %s", len(fired), len(checks), facts.case_id)
        return checks

    def clauses_with_fired_rules(self, checks: Iterable[RuleCheck]) -> dict[str, list[RuleCheck]]:
        out: dict[str, list[RuleCheck]] = {}
        for check in checks:
            if check.fired:
                out.setdefault(check.clause, []).append(check)
        return out

    def control_language(self, checks: Iterable[RuleCheck], *, limit: int = 8) -> list[str]:
        """The rule engine's own words, as retrieval text.

        The deterministic checks have already translated the case into policy language
        ("payment_days=22 > 10", "sanction_screen_done is false"). Handing that back to the
        retriever is how you stop a keyword search over a customer narrative from missing the clause
        that only a threshold breach points at — the customer never writes "screening list version".

        Kept deliberately short. The first version listed every rule, including the ones with no
        facts to test, so on a privacy case this "control view" was mostly claim-timeliness
        boilerplate and it dragged the ranking towards the wrong policy. Breaches carry the view;
        gaps are a garnish; passing rules are noise and mostly left out.
        """
        fired: list[str] = []
        gaps: list[str] = []
        passed: list[str] = []
        for check in checks:
            head = f"{check.clause} {check.policy_id}".strip()
            if check.fired:
                fired.append(f"{head} {check.rationale}")
            elif "fact_unavailable" in check.detail:
                gaps.append(f"{head} evidence needed: {check.fact or check.rationale}")
            else:
                passed.append(f"{head} {check.rationale}")
        return (fired + gaps[:2] + passed[:1])[:limit]

    def clauses_requiring_facts(self, facts_present: Iterable[str]) -> list[str]:
        """Clauses the rule engine can speak to given the facts we actually have."""
        present = set(facts_present)
        clauses: set[str] = set()
        for rule in self.rules.rules:
            needed = self._rule_facts(rule)
            if needed and needed <= present:
                clauses.add(str(rule["clause"]))
        return sorted(clauses)
