"""A deliberately small workflow engine.

Why hand-rolled instead of a framework: the engine's contract is 200 lines and fully
inspectable, which means every behaviour you have to reason about at 3am is visible —
retries, timeouts, checkpoints, fan-out, failure semantics. When you outgrow it (durable timers,
human-in-the-loop pauses across days, thousands of concurrent cases) you move to Temporal or an
equivalent and you will know exactly which of its features you are paying for.

The model of execution:

* steps declare ``produces`` / ``requires`` keys; the DAG is derived from data dependencies,
  not from hand-written edges. Typos fail at build time, not half-way through a run.
* steps whose dependencies are satisfied run concurrently in a bounded thread pool. In this
  pipeline that overlaps retrieval for policy text with retrieval for precedent — two independent
  I/O-shaped calls, which is the only safe kind of parallelism (no step may mutate shared state;
  steps return a dict of keys instead).
* every step gets per-step retries with exponential backoff and jitter, a timeout, and an
  optional ``fallback`` used when it exhausts its retries.
* state is checkpointed after each completed step. ``--resume`` restarts the failed step rather
  than the whole run, which matters when a step cost real money.

Deliberate design decisions to argue about in a review:
* steps are idempotent by contract (same state in -> same keys out); required for safe retries;
* the engine never swallows an exception silently: exhausted retries either fall back or fail
  the run with the step name and attempt count attached;
* ordering is deterministic for same-named ready steps, so a re-run is reproducible.
"""

from __future__ import annotations

import json
import random
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..logging_setup import get_logger

log = get_logger("pca.workflow.engine")

State = dict[str, Any]
StepFn = Callable[[State], dict[str, Any]]


class StepFailure(RuntimeError):
    def __init__(self, step: str, message: str, attempts: int) -> None:
        super().__init__(f"step '{step}' failed after {attempts} attempt(s): {message}")
        self.step = step
        self.attempts = attempts


@dataclass
class RetryPolicy:
    max_attempts: int = 2
    backoff_seconds: float = 0.4
    max_backoff_seconds: float = 8.0
    jitter: float = 0.25

    def delay(self, attempt: int) -> float:
        base = min(self.max_backoff_seconds, self.backoff_seconds * (2 ** (attempt - 1)))
        return base * (1.0 + random.uniform(-self.jitter, self.jitter))


@dataclass
class Step:
    name: str
    fn: StepFn
    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    retries: RetryPolicy = field(default_factory=RetryPolicy)
    timeout_seconds: float = 120.0
    #: used only after retries are exhausted; must return the step's produces keys
    fallback: StepFn | None = None
    #: mark steps whose failure is survivable (run continues, warning recorded)
    optional: bool = False
    #: cosmetic grouping for the trace/report
    phase: str = "core"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("step name is required")
        if callable(self.fn) is False:
            raise ValueError(f"step {self.name}: fn must be callable")


@dataclass
class StepRecord:
    name: str
    status: str  # ok | fallback | failed | skipped | timeout
    attempts: int = 1
    duration_ms: float = 0.0
    error: str = ""
    phase: str = "core"
    produced_keys: list[str] = field(default_factory=list)
    started_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "attempts": self.attempts,
            "duration_ms": round(self.duration_ms, 1),
            "error": self.error[:400],
            "phase": self.phase,
            "produced_keys": self.produced_keys,
            "started_at": self.started_at,
        }


class Workflow:
    """Dependency-driven step runner with retries, timeouts, checkpoints and fan-out."""

    def __init__(
        self,
        name: str,
        steps: Sequence[Step],
        *,
        max_workers: int = 2,
        checkpoint_dir: Path | None = None,
        version: str = "0",
        inputs: Sequence[str] = (),
    ) -> None:
        self.name = name
        self.version = version
        self.steps = list(steps)
        self.max_workers = max(1, int(max_workers))
        self.checkpoint_dir = checkpoint_dir
        #: keys the caller puts in the initial state. Declaring them is the difference between a
        #: graph that is checkable ("every input has exactly one owner") and a pile of steps that
        #: only works because someone remembered to seed a dict.
        self.inputs = set(inputs)
        self._validate(steps)

    # -- graph -------------------------------------------------------------
    def _validate(self, steps: Sequence[Step]) -> None:
        names = [s.name for s in steps]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate step names: {[n for n in set(names) if names.count(n) > 1]}")
        produced: dict[str, str] = {}
        for step in steps:
            for key in step.produces:
                if key in produced:
                    raise ValueError(f"key '{key}' produced by both '{produced[key]}' and '{step.name}'")
                produced[key] = step.name
        for step in steps:
            for key in step.requires:
                provider = produced.get(key)
                if provider is None:
                    if key in self.inputs:
                        continue
                    raise ValueError(
                        f"step '{step.name}' requires '{key}' which nothing produces "
                        f"(declare it in Workflow(inputs=[...]) if the caller supplies it)"
                    )
                if provider == step.name:
                    raise ValueError(f"step '{step.name}' requires its own output '{key}'")
        self._detect_cycles(steps, produced)
        self._producers = produced

    def _detect_cycles(self, steps: Sequence[Step], produced: dict[str, str]) -> None:
        edges = {
            step.name: {produced[key] for key in step.requires if key in produced}
            for step in steps
        }
        state: dict[str, int] = {}

        def visit(node: str, stack: list[str]) -> None:
            state[node] = 1
            for parent in edges.get(node, ()):
                if state.get(parent) == 1:
                    raise ValueError(f"cycle detected: {' -> '.join(stack + [node, parent])}")
                if state.get(parent) is None:
                    visit(parent, stack + [node])
            state[node] = 2

        for step in steps:
            if state.get(step.name) is None:
                visit(step.name, [])

    def order(self) -> list[list[str]]:
        """Waves of step names that may run concurrently.

        Dependencies are declared as state keys but scheduled as step names, so the mapping has to
        happen here: two steps that both need ``facts`` go in the same wave only if some *other*
        step produces it. Keys the caller supplies (``case``) have no producer and are ignored.
        """
        producers = self._producers
        remaining = {
            step.name: {producers[key] for key in step.requires if key in producers}
            for step in self.steps
        }
        waves: list[list[str]] = []
        done: set[str] = set()
        while remaining:
            ready = sorted(name for name, deps in remaining.items() if deps <= done)
            if not ready:
                unmet = {name: sorted(deps - done) for name, deps in remaining.items()}
                raise ValueError(f"unsatisfiable dependencies: {unmet}")
            waves.append(ready)
            for name in ready:
                remaining.pop(name)
            done.update(ready)
        return waves

    # -- execution ---------------------------------------------------------
    def run(
        self,
        state: State | None = None,
        *,
        run_id: str | None = None,
        resume: bool = False,
    ) -> tuple[State, list[StepRecord]]:
        state = dict(state or {})
        run_id = run_id or f"{self.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        checkpoint = self.checkpoint_dir / f"{run_id}.json" if self.checkpoint_dir else None
        records: list[StepRecord] = []

        completed: set[str] = set()
        if resume and checkpoint and checkpoint.exists():
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            restored = dict(payload.get("state", {}))
            # Live inputs beat the snapshot. A checkpoint stores JSON, so ``case`` comes back as a
            # dict; the steps are typed against CaseRecord and should not have to defend against
            # their own input depending on whether this run resumed. Everything a step *produced*
            # still comes from the checkpoint — that is the point of resuming.
            restored.update(state)
            state = restored
            completed = set(payload.get("completed", []))
            records = [StepRecord(**r) for r in payload.get("records", [])]
            log.info("resuming run %s from checkpoint (%d steps already done)", run_id, len(completed))

        for wave in self.order():
            runnable = [name for name in wave if name not in completed]
            if not runnable:
                continue
            if len(runnable) == 1 or self.max_workers == 1:
                results = [(name, self._execute(name, state, run_id)) for name in runnable]
            else:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(runnable))) as pool:
                    results = list(pool.map(lambda name: (name, self._execute(name, state, run_id)), runnable))
            for name, (record, updates) in results:
                records.append(record)
                if updates:
                    state.update(updates)
                if record.status in {"ok", "fallback", "skipped"}:
                    completed.add(name)
                if checkpoint:
                    self._write_checkpoint(checkpoint, run_id, state, records, completed)
        state["__run_id__"] = run_id
        state["__steps__"] = [r.as_dict() for r in records]
        return state, records

    def _execute(self, name: str, state: State, run_id: str) -> tuple[StepRecord, dict[str, Any]]:
        step = next(s for s in self.steps if s.name == name)
        record = StepRecord(
            name=name, status="ok", phase=step.phase,
            started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        missing = [key for key in step.requires if key not in state]
        if missing:
            record.status, record.error = "failed", f"missing required state keys: {missing}"
            raise StepFailure(name, record.error, 0)

        started = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            record.attempts = attempt
            try:
                updates = self._call_with_timeout(step, state)
                # `produces` is a contract, not a comment. Checked here, in the step that broke it,
                # rather than three steps later as "missing required state keys" inside a worker thread
                # — a failure attributed to the step that caused it is worth more than a failure that is
                # merely eventual.
                undelivered = [key for key in step.produces if key not in updates]
                if undelivered:
                    raise KeyError(f"step declared {list(step.produces)} but did not return {undelivered}")
                record.status = "ok"
                record.duration_ms = (time.perf_counter() - started) * 1000
                record.produced_keys = sorted(updates)
                log.info(
                    "step run_id=%s step=%s status=ok attempts=%d duration_ms=%.0f keys=%s",
                    run_id, name, attempt, record.duration_ms, ",".join(record.produced_keys) or "-",
                )
                return record, updates
            except TimeoutError as exc:
                record.status = "timeout"
                record.error = str(exc)
                failure: Exception = exc
            except Exception as exc:  # noqa: BLE001 - the engine must classify, not crash
                record.status = "failed"
                record.error = f"{type(exc).__name__}: {exc}"
                failure = exc
            log.warning(
                "step run_id=%s step=%s status=%s attempt=%d/%d error=%s",
                run_id, name, record.status, attempt, step.retries.max_attempts, record.error[:200],
            )
            if attempt >= step.retries.max_attempts:
                break
            delay = step.retries.delay(attempt)
            log.info("retry step=%s in=%.2fs", name, delay)
            time.sleep(delay)

        if step.fallback is not None:
            try:
                updates = step.fallback(state)
                record.status = "fallback"
                record.duration_ms = (time.perf_counter() - started) * 1000
                record.produced_keys = sorted(updates)
                log.warning("step=%s used fallback after %d attempts", name, attempt)
                return record, updates
            except Exception as exc:  # noqa: BLE001
                record.error += f" | fallback also failed: {type(exc).__name__}: {exc}"
        if step.optional:
            record.status = "skipped"
            log.warning("optional step=%s skipped after %d attempts: %s", name, attempt, record.error[:200])
            return record, {}
        raise StepFailure(name, record.error, attempt)

    def _call_with_timeout(self, step: Step, state: State) -> dict[str, Any]:
        """Cooperative timeout.

        A worker thread cannot be killed in Python, so the honest implementation measures the
        step and, if it overruns, treats the step as timed out and lets the value be discarded.
        The docstring is the promise: this is a *budget guard*, not a hard cancel. Hard cancel
        requires a process boundary, which is what a real durable-execution engine buys you.
        """
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"step-{step.name}") as pool:
            future = pool.submit(step.fn, dict(state))
            try:
                updates = future.result(timeout=step.timeout_seconds)
            except TimeoutError as exc:  # pragma: no cover - timing dependent
                future.cancel()
                raise TimeoutError(f"{step.name} exceeded {step.timeout_seconds}s") from exc
        if not isinstance(updates, dict):
            raise TypeError(f"step '{step.name}' must return a dict of state updates, got {type(updates)}")
        overrun = (time.perf_counter() - started) - step.timeout_seconds
        if overrun > 0:
            log.warning("step=%s finished but overran its budget by %.1fs", step.name, overrun)
        return updates

    def _write_checkpoint(
        self, path: Path, run_id: str, state: State, records: Iterable[StepRecord], completed: set[str]
    ) -> None:
        payload = {
            "run_id": run_id,
            "workflow": self.name,
            "version": self.version,
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "completed": sorted(completed),
            "records": [r.as_dict() for r in records],
            "state": _jsonable(state),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:  # noqa: BLE001
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def format_trace(records: Sequence[StepRecord]) -> str:
    lines = [f"{'step':<26}{'status':<10}{'attempts':>9}{'ms':>10}  keys"]
    for record in records:
        lines.append(
            f"{record.name:<26}{record.status:<10}{record.attempts:>9}{record.duration_ms:>10.0f}  "
            f"{','.join(record.produced_keys)[:60]}"
        )
    return "\n".join(lines)


def error_trace(exc: Exception) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
