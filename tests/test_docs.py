"""The docs are part of the deliverable, so they are tested like code.

Why this file exists: a lab guide whose commands do not run is worse than no guide, and this repo
has six of them. Every test here compares a claim in markdown against what the code actually does,
so a doc cannot drift away from the system without a red test.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from pca.cli import build_parser
from pca.config import load_config
from pca.ingest.loaders import load_eval_examples, load_historical_cases, load_intake_cases, load_policy_corpus

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
README = (ROOT / "README.md").read_text(encoding="utf-8")

LAB_DOCS = [
    "01-orientation.md",
    "02-lab-rag.md",
    "03-lab-workflow.md",
    "04-lab-agents.md",
    "05-lab-evals.md",
    "06-architecture-decisions.md",
]

#: global flags that consume the following token, so `--set a.b=c eval` yields `eval`, not `a.b=c`
_VALUE_TAKING = ("--set", "--config")


def _doc_text(name: str) -> str:
    return README if name == "README.md" else (DOCS / name).read_text(encoding="utf-8")


def _cli_commands() -> set[str]:
    for action in build_parser()._actions:  # noqa: SLF001 - argparse has no public accessor for this
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    raise AssertionError("CLI exposes no subcommands")


def _documented_commands(text: str) -> list[str]:
    """The subcommand in every `python -m pca ...` in the doc, skipping global overrides and flags."""
    found: list[str] = []
    for line in text.splitlines():
        for match in re.finditer(r"python -m pca(.*)", line):
            tokens = match.group(1).split()
            index = 0
            while index < len(tokens):
                token = tokens[index].strip("`|*").rstrip("\\").rstrip(".,;:").strip("`*")
                if token in _VALUE_TAKING:
                    index += 1 if "=" in token else 2
                    continue
                if token.startswith("-") or not token:
                    index += 1
                    continue
                found.append(token)
                break
    return found


def test_every_lab_doc_the_readme_promises_exists() -> None:
    missing = [name for name in LAB_DOCS if not (DOCS / name).exists()]
    assert not missing, f"docs promised by the README do not exist: {missing}"


@pytest.mark.parametrize("name", LAB_DOCS)
def test_each_lab_doc_is_a_lab_and_not_a_stub(name: str) -> None:
    text = _doc_text(name)
    assert len(text) > 3000, f"{name} is too short to be a lab"
    assert "python -m pca" in text, f"{name} contains no runnable command"
    assert len(re.findall(r"^## ", text, re.M)) >= 4, f"{name} is not sectioned like a lab"


def test_readme_links_to_every_lab() -> None:
    for name in LAB_DOCS:
        assert f"docs/{name}" in README, f"README does not link {name}"


@pytest.mark.parametrize("name", LAB_DOCS + ["README.md"])
def test_commands_in_the_docs_are_real_cli_subcommands(name: str) -> None:
    """Every `python -m pca <sub>` in the docs must exist.

    Flags are deliberately not checked — a flag may legitimately appear only in prose — but a
    *command* the reader types that argparse rejects costs them the rest of the session.
    """
    commands = _cli_commands()
    invocations = _documented_commands(_doc_text(name))
    assert invocations, f"{name} documents no pca commands"
    unknown = sorted({cmd for cmd in invocations if cmd not in commands})
    assert not unknown, f"{name} tells the reader to run commands that do not exist: {unknown}"


def test_readme_corpus_counts_match_the_actual_data() -> None:
    """Corpus counts are stated in the README and the orientation lab; both must be true."""
    config = load_config()
    docs, clause_records, _ = load_policy_corpus(config.policies_dir)
    archive = load_historical_cases(config.historical_case_files)
    intake = load_intake_cases(config.intake_dir)
    golden = load_eval_examples(config.eval_set_path)

    assert re.search(rf"{len(docs)} realistic policy documents", README), "README's policy count is stale"
    assert re.search(rf"{len(archive)} adjudicated historical cases", README), "README's case count is stale"
    assert re.search(rf"{len(intake)} open cases", README), "README's intake count is stale"
    assert re.search(rf"{len(golden)}-example golden set", README), "README's golden-set size is stale"
    orientation = _doc_text("01-orientation.md")
    assert re.search(rf"\| policy documents \| {len(docs)} \|", orientation), "docs/01 policy count is stale"
    assert re.search(
        rf"\| clause records / chunks \| {len(clause_records)} \|", orientation
    ), "docs/01 clause-record count is stale"


def test_docs_do_not_advertise_config_knobs_that_do_not_exist() -> None:
    """A documented knob that was renamed is a doc bug the reader discovers by being confused."""
    config = load_config()
    sections = {"retrieval", "chunking", "agent", "workflow", "guardrails", "penalty", "eval"}
    names = set(re.findall(r"`([a-z_]+\.[a-z_0-9]+)`", README))
    for dotted in sorted(names):
        head, _, tail = dotted.partition(".")
        if head not in sections:
            continue
        assert tail in config.section(head), f"README references {dotted}, which is not in config/settings.yaml"
