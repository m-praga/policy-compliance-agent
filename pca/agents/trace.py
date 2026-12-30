"""Trace persistence for agent runs.

If you cannot replay a run you cannot debug it, defend it, or turn it into an eval case. Store
the whole thing: every thought, tool call, argument set, result and token count, in order.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from ..models import AgentStep

log = get_logger("pca.agent.trace")


def save_trace(config: Any, run_id: str, steps: list[AgentStep], memory: Any) -> Path:
    trace_dir: Path = config.trace_dir
    path = trace_dir / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "case_id": memory.case_id,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iterations": len(steps),
        "tool_calls": memory.calls,
        "tools_used": sorted(memory.used()),
        "queries": memory.queries,
        "clauses_considered": sorted(memory.clauses_seen),
        "clause_citations": sorted({c.clause_no for c in memory.clauses_seen.values()}),
        "fired_rules": [c.rule_id for c in memory.rule_checks if c.fired],
        "facts": memory.facts.as_dict() if memory.facts is not None else {},
        "missing_facts": memory.facts.missing if memory.facts is not None else [],
        "precedents": [
            {"case_id": p.case_id, "similarity": p.score, "band": p.penalty_band,
             "cited_clauses": p.cited_clauses}
            for p in memory.precedents
        ],
        "citations": memory.citations,
        "penalty": memory.penalty.model_dump() if memory.penalty is not None else None,
        "review_reasons": memory.review_reasons,
        "steps": [step.model_dump(mode="json") for step in steps],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("trace saved run=%s path=%s steps=%d", run_id, path.name, len(steps))
    return path


def render_trace_markdown(payload: dict[str, Any]) -> str:
    lines = [f"# Agent trace — {payload.get('case_id')}", ""]
    lines.append(f"run `{payload.get('run_id')}` | iterations {payload.get('iterations')} | "
                 f"tool calls {payload.get('tool_calls')}")
    lines.append("")
    for step in payload.get("steps", []):
        lines.append(f"## iteration {step.get('index')} — {step.get('note') or 'plan'}")
        if step.get("thought"):
            lines.append(f"> {step['thought']}")
        for call, result in zip(step.get("tool_calls", []), step.get("results", [])):
            lines.append(f"- `{call.get('name')}({json.dumps(call.get('arguments'), default=str)[:180]})` "
                         f"-> {'ok' if result.get('ok') else 'FAILED'}")
            content = json.dumps(result.get("content"), default=str)[:400] if result.get("ok") else result.get("error")
            lines.append(f"  - {content}")
        lines.append("")
    return "\n".join(lines)
