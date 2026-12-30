"""The workflow engine: a DAG with retries, a budget guard, and a resumable log.

Nothing here touches the corpus. The engine is the piece you are most tempted to reuse verbatim on
the next project, so its contract is tested in isolation.
"""

from __future__ import annotations

import pytest

from pca.workflow.engine import RetryPolicy, Step, Workflow


def fast_retry(attempts: int = 3) -> RetryPolicy:
    return RetryPolicy(max_attempts=attempts, backoff_seconds=0.001, jitter=0.0)


def test_a_key_needs_exactly_one_producer():
    with pytest.raises(ValueError, match="produced by both"):
        Workflow(
            "duplicate",
            [
                Step("a", lambda s: {"x": 1}, produces=("x",)),
                Step("b", lambda s: {"x": 2}, produces=("x",)),
            ],
        )


def test_a_step_cannot_consume_what_it_makes():
    with pytest.raises(ValueError, match="its own output"):
        Workflow("loop", [Step("a", lambda s: {"x": 1}, requires=("x",), produces=("x",))])


def test_undeclared_input_is_a_graph_error_not_a_keyerror_at_runtime():
    """The failure you would otherwise discover on the production box at 2am."""
    with pytest.raises(ValueError, match="nothing produces"):
        Workflow("orphan", [Step("a", lambda s: {"y": s["case"]}, requires=("case",), produces=("y",))])


def test_caller_supplied_inputs_are_declared_not_assumed():
    workflow = Workflow(
        "declared",
        [Step("a", lambda s: {"y": s["case"].upper()}, requires=("case",), produces=("y",))],
        inputs=["case"],
    )
    state, records = workflow.run({"case": "hi"})
    assert state["y"] == "HI"
    assert records[0].status == "ok"


def test_independent_steps_run_in_the_same_wave():
    """Waves are the concurrency plan. If they come out serial, your pipeline is slow by accident."""
    workflow = Workflow(
        "waves",
        [
            Step("seed", lambda s: {"a": 1}, produces=("a",)),
            Step("left", lambda s: {"b": s["a"] + 1}, requires=("a",), produces=("b",)),
            Step("right", lambda s: {"c": s["a"] + 2}, requires=("a",), produces=("c",)),
            Step("join", lambda s: {"d": s["b"] + s["c"]}, requires=("b", "c"), produces=("d",)),
        ],
    )
    waves = workflow.order()
    assert waves[0] == ["seed"]
    assert waves[1] == ["left", "right"]
    assert waves[-1] == ["join"]
    state, _ = workflow.run()
    assert state["d"] == 5


def test_a_step_that_fails_then_works_is_retried_not_fatal():
    attempts = {"n": 0}

    def flaky(state):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient upstream hiccup")
        return {"ok": True}

    workflow = Workflow("retry", [Step("flaky", flaky, produces=("ok",), retries=fast_retry(3))])
    state, records = workflow.run()
    assert state["ok"] is True
    assert records[0].status == "ok"
    assert records[0].attempts == 3


def test_a_step_that_never_works_falls_back_rather_than_stopping_the_run():
    """Retries exhausted is not the end of the run when a degraded answer is still useful."""

    def broken(state):
        raise RuntimeError("provider is down")

    workflow = Workflow(
        "fallback",
        [
            Step("broken", broken, produces=("value",), retries=fast_retry(2),
                 fallback=lambda s: {"value": "degraded"}),
            Step("next", lambda s: {"used": s["value"]}, requires=("value",), produces=("used",)),
        ],
        max_workers=1,
    )
    state, records = workflow.run()
    assert state["value"] == "degraded"
    assert state["used"] == "degraded"
    assert records[0].status == "fallback"


def test_an_optional_step_can_fail_without_sinking_the_pipeline():
    """Critique is allowed to be unavailable. Retrieval is not. That distinction is a design choice
    you have to write down somewhere, and the step definition is where."""

    def critic_down(state):
        raise RuntimeError("critic down")

    workflow = Workflow(
        "optional",
        [
            Step("core", lambda s: {"a": 1}, produces=("a",)),
            Step("nice", critic_down, requires=("a",), produces=("b",), optional=True,
                 retries=fast_retry(1)),
        ],
        max_workers=1,
    )
    state, records = workflow.run()
    assert state["a"] == 1
    # Recorded as *skipped*, not silently as ok: "we tried and gave up" has to be distinguishable
    # from "we never looked", because the report prints both.
    assert {r.name: r.status for r in records}["nice"] == "skipped"


def test_a_step_returning_the_wrong_shape_is_rejected():
    """A step that forgets to return a dict would otherwise poison the state with None."""
    workflow = Workflow("shape", [Step("a", lambda s: None, produces=("x",))], max_workers=1)
    with pytest.raises(Exception, match="must return"):
        workflow.run()


def test_a_step_that_undershoots_its_contract_fails_where_it_happened():
    """`produces` is a contract. Without this check the run dies two steps later with "missing
    required state keys: ['y']" — an error naming the innocent step instead of the guilty one."""
    workflow = Workflow(
        "contract",
        [
            Step("greedy", lambda s: {"x": 1}, produces=("x", "y"), retries=fast_retry(1)),
            Step("victim", lambda s: {"z": s["y"]}, requires=("y",), produces=("z",)),
        ],
        max_workers=1,
    )
    with pytest.raises(Exception, match="did not return") as caught:
        workflow.run()
    assert "greedy" in str(caught.value), "the failure must name the step that broke its contract"


def test_a_resumed_run_does_not_repeat_finished_work(tmp_path):
    """Retries re-run a step; resume must not. The distinction matters when a step costs money."""
    calls = {"expensive": 0}

    def expensive(state):
        calls["expensive"] += 1
        return {"bill": 1.0}

    def build():
        return Workflow(
            "resumable",
            [
                Step("cheap", lambda s: {"a": 1}, produces=("a",)),
                Step("expensive", expensive, requires=("a",), produces=("bill",)),
            ],
            checkpoint_dir=tmp_path,
            max_workers=1,
        )

    build().run({"case": "x"}, run_id="run-1")
    assert calls["expensive"] == 1
    build().run({"case": "x"}, run_id="run-1", resume=True)
    assert calls["expensive"] == 1, "resume re-executed a completed step"


def test_resume_replaces_the_checkpointed_input_with_the_live_object(tmp_path):
    """Checkpoints are JSON, so a pydantic case comes back as a dict. The live input must win, or
    every step downstream has to defend against its own input type depending on how it started."""
    marker = {}

    def needs_object(state):
        marker["type"] = type(state["case"]).__name__
        return {"seen": state["case"]["case_id"] if isinstance(state["case"], dict) else state["case"].case_id}

    def build():
        return Workflow("typed", [Step("s", needs_object, requires=("case",), produces=("seen",))],
                        checkpoint_dir=tmp_path, inputs=["case"], max_workers=1)

    build().run({"case": {"case_id": "C1"}}, run_id="run-2")
    state, _ = build().run({"case": {"case_id": "C1"}}, run_id="run-2", resume=True)
    assert state["seen"] == "C1"
    assert marker["type"] == "dict"
