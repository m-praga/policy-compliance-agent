"""Configuration loading.

Design notes worth internalising:

* One YAML file holds every tunable. Code reads config; it does not embed numbers.
* Environment variables override YAML (12-factor). That is what lets the same image run
  dev/staging/prod, and what lets a lab run `PCA_LLM_PROVIDER=anthropic` without a diff.
* Unknown keys are kept, not dropped, so experiments do not silently vanish.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_RULES_FILE = PROJECT_ROOT / "config" / "rules.yaml"

#: env var -> dotted config path (and optional caster)
ENV_OVERRIDES: dict[str, tuple[str, str | None]] = {
    "PCA_ENV": ("app.env", None),
    "PCA_DATA_DIR": ("paths.data_dir", None),
    "PCA_INDEX_DIR": ("paths.index_dir", None),
    "PCA_LLM_PROVIDER": ("llm.provider", None),
    "PCA_LLM_MODEL": ("llm.model", None),
    "PCA_ANTHROPIC_MODEL": ("llm.model", None),
    "PCA_ANTHROPIC_MAX_TOKENS": ("llm.max_tokens", "int"),
    "PCA_ANTHROPIC_TEMPERATURE": ("llm.temperature", "float"),
    "PCA_ANTHROPIC_TIMEOUT": ("llm.timeout_seconds", "int"),
    "PCA_OPENAI_MODEL": ("llm.model", None),
    "PCA_EMBED_PROVIDER": ("embedding.provider", None),
    "PCA_OPENAI_EMBED_MODEL": ("embedding.model", None),
    "PCA_CHUNK_STRATEGY": ("chunking.strategy", None),
    "PCA_K_FINAL": ("retrieval.k_final", "int"),
    "PCA_LOG_LEVEL": ("logging.level", None),
}


class ConfigError(RuntimeError):
    """Raised when configuration is missing or self-contradictory."""


def load_dotenv(path: Path | str | None = None, *, override: bool = False) -> dict[str, str]:
    """Tiny .env reader (KEY=value, ``#`` comments, optional quotes).

    Kept in-tree so the project has no hidden dependency on python-dotenv.
    """
    path = Path(path) if path else PROJECT_ROOT / ".env"
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not key:
            continue
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def _cast(value: str, kind: str | None, previous: Any = None) -> Any:
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() in {"1", "true", "yes", "on"}
    if kind is None and previous is not None:
        if isinstance(previous, bool):
            return value.lower() in {"1", "true", "yes", "on"}
        if isinstance(previous, int):
            try:
                return int(value)
            except ValueError:
                return value
        if isinstance(previous, float):
            try:
                return float(value)
            except ValueError:
                return value
    if kind is None and previous is None:
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if value.startswith(("{", "[")):
            return json.loads(value)
    return value


def _deep_merge(base: dict, incoming: Mapping) -> dict:
    for key, value in incoming.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = dict(value) if isinstance(value, Mapping) else value
    return base


def _set_dotted(store: dict, dotted: str, value: Any) -> None:
    node = store
    parts = dotted.split(".")
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def _get_dotted(store: Mapping, dotted: str, default: Any = None) -> Any:
    node: Any = store
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


@dataclass
class Rules:
    """Deterministic control checks + penalty model (config/rules.yaml)."""

    rules: list[dict] = field(default_factory=list)
    penalty_model: dict = field(default_factory=dict)
    facts_catalog: dict = field(default_factory=dict)
    path: Path | None = None

    def by_clause(self, clause_no: str) -> list[dict]:
        return [r for r in self.rules if r.get("clause") == clause_no]

    def clause_for_fact(self, fact: str) -> list[str]:
        return sorted({r["clause"] for r in self.rules if _fact_keys(r) and fact in _fact_keys(r)})


def _fact_keys(rule: Mapping) -> set[str]:
    keys = set()
    when = rule.get("when") or {}
    if isinstance(when, Mapping):
        if when.get("fact"):
            keys.add(str(when["fact"]))
        for extra in when.get("and") or []:
            if isinstance(extra, Mapping) and extra.get("fact"):
                keys.add(str(extra["fact"]))
    return keys


class Config:
    """Read-only-ish view over settings.yaml with dotted access and path helpers."""

    def __init__(self, raw: dict[str, Any], root: Path = PROJECT_ROOT, source: str = "defaults"):
        self.raw = raw
        self.root = Path(root)
        self.source = source
        self._rules: Rules | None = None

    # -- access ------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        value = _get_dotted(self.raw, dotted, default)
        return default if value is None else value

    def section(self, dotted: str) -> dict[str, Any]:
        value = self.get(dotted, {})
        if not isinstance(value, dict):
            raise ConfigError(f"config section '{dotted}' is not a mapping")
        return value

    def set(self, dotted: str, value: Any) -> None:
        _set_dotted(self.raw, dotted, value)

    def merged(self, overrides: Mapping | None) -> "Config":
        """Apply an override mapping in place, accepting **dotted keys** like every other layer.

        Nested mappings still work (they are deep-merged), because a caller building a dict
        programmatically will naturally write ``{"retrieval": {"k_final": 6}}``. What used to happen
        with a dotted key was worse than an error: ``{"retrieval.k_final": 6}`` was deep-merged as a
        *literal* top-level key named ``retrieval.k_final``, so ``config.get("retrieval.k_final")``
        kept returning the file value and the caller believed their experiment was running.
        """
        for key, value in dict(overrides or {}).items():
            dotted = str(key)
            if "." in dotted:
                _set_dotted(self.raw, dotted, value)
            elif isinstance(value, Mapping):
                _deep_merge(self.raw, {dotted: dict(value)})
            else:
                _set_dotted(self.raw, dotted, value)
        return self

    # -- paths -------------------------------------------------------------
    def _abs(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.root / path)

    @property
    def data_dir(self) -> Path:
        return self._abs(self.get("paths.data_dir", "data"))

    @property
    def index_dir(self) -> Path:
        return self._abs(self.get("paths.index_dir", ".index"))

    @property
    def policies_dir(self) -> Path:
        return self._abs(self.get("paths.policies_dir", "data/raw/policies"))

    @property
    def cases_dir(self) -> Path:
        return self._abs(self.get("paths.cases_dir", "data/raw/cases"))

    @property
    def historical_case_files(self) -> list[Path]:
        single = self.get("paths.historical_cases")
        if single:
            return [self._abs(single)]
        files = sorted(self.cases_dir.glob("*.jsonl"))
        if not files:
            raise ConfigError(f"no historical case files found under {self.cases_dir}")
        return files

    @property
    def intake_dir(self) -> Path:
        return self._abs(self.get("paths.intake_dir", "data/intake"))

    @property
    def eval_set_path(self) -> Path:
        return self._abs(self.get("paths.eval_set", "data/eval/golden_eval_set.jsonl"))

    @property
    def db_path(self) -> Path:
        return self.index_dir / self.get("storage.db_file", "corpus.sqlite3")

    @property
    def checkpoint_dir(self) -> Path:
        path = self.index_dir / "checkpoints"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def report_dir(self) -> Path:
        path = self.index_dir / "reports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def trace_dir(self) -> Path:
        path = self.index_dir / "traces"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def assessment_dir(self) -> Path:
        path = self.index_dir / "assessments"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_dirs(self) -> None:
        for path in (self.index_dir, self.checkpoint_dir, self.report_dir, self.trace_dir,
                     self.assessment_dir):
            path.mkdir(parents=True, exist_ok=True)

    # -- rules -------------------------------------------------------------
    @property
    def rules(self) -> Rules:
        if self._rules is None:
            self._rules = load_rules(self.get("paths.rules_file", str(DEFAULT_RULES_FILE)), self.root)
        return self._rules

    # -- diagnostics -------------------------------------------------------
    def describe(self) -> str:
        lines = [
            f"config source : {self.source}",
            f"project root  : {self.root}",
            f"environment   : {self.get('app.env')}",
            f"llm           : {self.get('llm.provider')} / {self.get('llm.model')} "
            f"(t={self.get('llm.temperature')}, max_tokens={self.get('llm.max_tokens')})",
            f"embeddings    : {self.get('embedding.provider')} / {self.get('embedding.model')} "
            f"(dim={self.get('embedding.dim')})",
            f"chunking      : {self.get('chunking.strategy')} "
            f"(size={self.get('chunking.fixed_size')}, overlap={self.get('chunking.fixed_overlap')})",
            f"retrieval     : k_dense={self.get('retrieval.k_dense')} "
            f"k_sparse={self.get('retrieval.k_sparse')} k_final={self.get('retrieval.k_final')} "
            f"fusion={self.get('retrieval.fusion')} rerank={self.get('retrieval.rerank')} "
            f"mmr={self.get('retrieval.mmr_lambda')}",
            f"corpus        : {self.policies_dir} | {len(self.historical_case_files)} case file(s)",
            f"index         : {self.db_path}",
            f"api keys      : "
            f"anthropic={'set' if os.getenv('ANTHROPIC_API_KEY') else 'unset'}, "
            f"openai={'set' if os.getenv('OPENAI_API_KEY') else 'unset'}",
        ]
        return "\n".join(lines)

    def to_json(self, *, redact: Iterable[str] = ()) -> str:
        red = set(redact)
        return json.dumps(
            {k: v for k, v in self.raw.items() if k not in red}, indent=2, default=str
        )


#: Process-wide last-mile overrides, applied by every ``load_config`` call after env vars.
#: A module global is deliberate: the CLI parses ``--set`` once in ``main()`` while a dozen
#: subcommands each call ``load_config`` themselves, and threading a dict through every signature is
#: more ceremony than value for a knob that exists to run one-off experiments. Anything that must
#: persist belongs in settings.yaml; anything that must be auditable belongs in a run's artefacts.
RUNTIME_OVERRIDES: dict[str, Any] = {}


def parse_assignments(assignments: Iterable[str]) -> dict[str, Any]:
    """Turn ``['retrieval.k_final=8', 'llm.mock.overclaim=true']`` into typed dotted values."""
    parsed: dict[str, Any] = {}
    for item in assignments:
        if "=" not in item:
            raise ConfigError(f"override '{item}' is not KEY=VALUE")
        dotted, _, value = item.partition("=")
        dotted = dotted.strip()
        if not dotted:
            raise ConfigError(f"override '{item}' has an empty key")
        parsed[dotted] = _typed(value.strip())
    return parsed


def _typed(value: str) -> Any:
    """Infer a scalar type the way a YAML scalar would have been read.

    ``_cast`` with no declared kind leaves digits as strings, which would make ``--set
    retrieval.k_final=8`` store "8". Config consumers mostly coerce, but a type that changes shape
    depending on how it arrived is exactly the kind of surprise worth removing.
    """
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", ""}:
        return None
    if value.startswith(("{", "[")):
        return json.loads(value)
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            continue
    return value


def load_config(
    config_file: Path | str | None = None,
    *,
    root: Path = PROJECT_ROOT,
    dotenv: bool = True,
    env: Mapping[str, str] | None = None,
    overrides: Mapping | None = None,
) -> Config:
    """Load settings.yaml, apply .env + env-var overrides, then explicit overrides.

    Layering, lowest precedence first: settings.yaml → ``PCA_*`` env vars → ``PCA_SET`` (a JSON
    mapping of dotted keys) → :data:`RUNTIME_OVERRIDES` (``--set`` on the CLI) → the ``overrides``
    argument. Each layer exists for a different caller: file for the team, env for the deployment,
    runtime for the person experimenting right now.
    """
    if dotenv:
        load_dotenv(Path(root) / ".env")
    environ = os.environ if env is None else env

    path = Path(config_file) if config_file else Path(root) / "config" / "settings.yaml"
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")

    applied: list[str] = []
    for var, (dotted, kind) in ENV_OVERRIDES.items():
        if var in environ and environ[var] not in (None, ""):
            previous = _get_dotted(raw, dotted)
            _set_dotted(raw, dotted, _cast(str(environ[var]), kind, previous))
            applied.append(f"{var} -> {dotted}")

    blob = environ.get("PCA_SET")
    if blob:
        try:
            payload = json.loads(blob)
        except json.JSONDecodeError as exc:
            raise ConfigError("PCA_SET must be a JSON object of dotted keys, e.g. "
                              'PCA_SET=\'{"retrieval.k_final": 8}\'') from exc
        if not isinstance(payload, dict):
            raise ConfigError("PCA_SET must be a JSON object of dotted keys")
        for dotted, value in payload.items():
            _set_dotted(raw, str(dotted), value)
            applied.append(f"PCA_SET -> {dotted}")

    for dotted, value in RUNTIME_OVERRIDES.items():
        _set_dotted(raw, dotted, value)
        applied.append(f"--set -> {dotted}")

    cfg = Config(raw, root=root, source=f"{path.name}" + (f" (+{len(applied)} overrides)" if applied else ""))
    # returned rather than called-and-dropped: `merged` mutates in place *and* returns self, and the
    # old form worked only by that accident. Returning it makes the intent legible and survives
    # `merged` ever becoming copy-on-write.
    return cfg.merged(overrides)


def load_rules(path: Path | str, root: Path = PROJECT_ROOT) -> Rules:
    rule_path = Path(path)
    if not rule_path.is_absolute():
        rule_path = Path(root) / rule_path
    if not rule_path.exists():
        raise ConfigError(f"rules file not found: {rule_path}")
    data = yaml.safe_load(rule_path.read_text(encoding="utf-8")) or {}
    rules = data.get("rules") or []
    seen: set[str] = set()
    for rule in rules:
        for key in ("rule_id", "clause", "when", "severity"):
            if key not in rule:
                raise ConfigError(f"rule missing '{key}': {rule}")
        if rule["rule_id"] in seen:
            raise ConfigError(f"duplicate rule_id {rule['rule_id']}")
        seen.add(rule["rule_id"])
    return Rules(
        rules=rules,
        penalty_model=data.get("penalty_model") or {},
        facts_catalog=data.get("facts_catalog") or {},
        path=rule_path,
    )
