"""Configuration loading.

Three sources, in increasing priority:
  1. config/settings.yaml   - checked-in defaults
  2. .env                   - local secrets (API key, GCP project)
  3. AGENT_* env variables  - per-run overrides

Persona and user scopes are *not* cached here: they are read fresh on every
turn (see `load_persona` / `load_users`) so they can be edited live.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _env(name: str, default: Any) -> Any:
    """Read AGENT_<NAME> from the environment, cast to the default's type."""
    raw = os.getenv(f"AGENT_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.lower() in {"1", "true", "yes"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass(frozen=True)
class LLMSettings:
    primary_model: str
    fallback_model: str
    reasoning_model: str
    batch_model: str
    embedding_model: str
    rate_limits: dict[str, dict[str, int]]
    temperature: float
    request_timeout_s: int
    max_retries: int
    max_tokens_per_turn: int
    max_wait_s: float = 20.0
    breaker_failures: int = 3
    breaker_cooldown_s: float = 60.0
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    def cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price = self.pricing.get(model) or {}
        return (input_tokens * price.get("input", 0.0) + output_tokens * price.get("output", 0.0)) / 1e6


@dataclass(frozen=True)
class BigQuerySettings:
    dataset: str
    allowed_tables: tuple[str, ...]
    max_bytes_billed: int
    max_result_rows: int
    query_timeout_s: int


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    gcp_project_id: str | None
    log_level: str
    llm: LLMSettings
    bigquery: BigQuerySettings
    max_sql_attempts: int
    pii_columns: frozenset[str]
    aggregate_only_columns: frozenset[str]
    min_group_size: int
    max_cost_usd_per_question: float
    bigquery_usd_per_tib: float
    state_dir: Path
    persona_file: Path
    users_file: Path
    golden_trios_dir: Path
    glossary_file: Path | None = None
    golden_top_k: int = 2
    golden_min_embedding_score: float = 0.68
    golden_min_lexical_score: float = 0.30
    memory_max_notes: int = 10
    memory_max_note_chars: int = 200
    memory_offer_after: int = 3
    record_prompts: bool = False
    raw: dict[str, Any] = field(repr=False, default_factory=dict)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    cfg = _read_yaml(PROJECT_ROOT / "config" / "settings.yaml")

    llm = cfg["llm"]
    bq = cfg["bigquery"]
    paths = cfg["paths"]

    def p(key: str) -> Path:
        return (PROJECT_ROOT / paths[key]).resolve()

    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
        gcp_project_id=os.getenv("GCP_PROJECT_ID") or None,
        log_level=_env("log_level", "INFO"),
        llm=LLMSettings(
            primary_model=_env("primary_model", llm["primary_model"]),
            fallback_model=_env("fallback_model", llm["fallback_model"]),
            reasoning_model=_env("reasoning_model", llm["reasoning_model"]),
            batch_model=_env("batch_model", llm["batch_model"]),
            embedding_model=_env("embedding_model", llm["embedding_model"]),
            rate_limits={m: {k: int(v) for k, v in lim.items()} for m, lim in (llm.get("rate_limits") or {}).items()},
            temperature=float(llm["temperature"]),
            request_timeout_s=int(llm["request_timeout_s"]),
            max_retries=int(llm["max_retries"]),
            max_tokens_per_turn=_env("max_tokens_per_turn", int(llm["max_tokens_per_turn"])),
            max_wait_s=float(llm.get("max_wait_s", 20)),
            breaker_failures=int(llm.get("breaker_failures", 3)),
            breaker_cooldown_s=float(llm.get("breaker_cooldown_s", 60)),
            pricing={m: {k: float(v) for k, v in pr.items()} for m, pr in (llm.get("pricing") or {}).items()},
        ),
        bigquery=BigQuerySettings(
            dataset=bq["dataset"],
            allowed_tables=tuple(t.lower() for t in bq["allowed_tables"]),
            max_bytes_billed=_env("max_bytes_billed", int(bq["max_bytes_billed"])),
            max_result_rows=int(bq["max_result_rows"]),
            query_timeout_s=int(bq["query_timeout_s"]),
        ),
        max_sql_attempts=int(cfg["agent"]["max_sql_attempts"]),
        pii_columns=frozenset(c.lower() for c in cfg["safety"]["pii_columns"]),
        aggregate_only_columns=frozenset(c.lower() for c in cfg["safety"]["aggregate_only_columns"]),
        min_group_size=_env("min_group_size", int(cfg["safety"]["min_group_size"])),
        max_cost_usd_per_question=_env(
            "max_cost_usd_per_question", float(cfg["budget"]["max_cost_usd_per_question"])
        ),
        bigquery_usd_per_tib=float(cfg["budget"].get("bigquery_usd_per_tib", 6.25)),
        state_dir=p("state_dir"),
        persona_file=p("persona_file"),
        users_file=p("users_file"),
        golden_trios_dir=p("golden_trios_dir"),
        glossary_file=p("glossary_file") if "glossary_file" in paths else None,
        golden_top_k=int((cfg.get("golden") or {}).get("top_k", 2)),
        golden_min_embedding_score=float((cfg.get("golden") or {}).get("min_embedding_score", 0.68)),
        golden_min_lexical_score=float((cfg.get("golden") or {}).get("min_lexical_score", 0.30)),
        memory_max_notes=int((cfg.get("memory") or {}).get("max_notes", 10)),
        memory_max_note_chars=int((cfg.get("memory") or {}).get("max_note_chars", 200)),
        memory_offer_after=int((cfg.get("memory") or {}).get("offer_after", 3)),
        record_prompts=bool(_env("record_prompts", bool((cfg.get("observability") or {}).get("record_prompts", False)))),
        raw=cfg,
    )


# ---------------------------------------------------------------------------
# Live-editable configuration (read on every turn, never cached)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Persona:
    version: int
    tone: str
    report_style: str
    extra_instructions: str

    def as_prompt(self) -> str:
        return (
            f"Tone: {self.tone.strip()}\n"
            f"Report style: {self.report_style.strip()}\n"
            f"Additional guidance: {self.extra_instructions.strip()}"
        )


DEFAULT_PERSONA = Persona(
    version=0,
    tone="Clear, neutral and concise.",
    report_style="Summary first, then findings, then action items.",
    extra_instructions="",
)


def load_persona(settings: Settings | None = None) -> Persona:
    """Read the persona file. Falls back to a safe default if it is broken,
    so a bad edit by a non-developer can never take the agent down."""
    settings = settings or get_settings()
    try:
        data = _read_yaml(settings.persona_file)
        from retail_agent.persona_gate import lint  # local import: avoids an import cycle

        verdict = lint(data)
        if not verdict.passed:
            # Belt and braces: a file edited around the gate still can't take effect.
            import logging

            logging.getLogger(__name__).error("persona.rejected_at_load issues=%s", verdict.issues)
            return DEFAULT_PERSONA
        return Persona(
            version=int(data.get("version", 0)),
            tone=str(data.get("tone", DEFAULT_PERSONA.tone)),
            report_style=str(data.get("report_style", DEFAULT_PERSONA.report_style)),
            extra_instructions=str(data.get("extra_instructions", "")),
        )
    except Exception:  # noqa: BLE001 - any parse problem -> default persona
        return DEFAULT_PERSONA


@dataclass(frozen=True)
class User:
    """A user and the brands they may analyse. Brand is the only access
    dimension; ("*",) means unrestricted."""

    user_id: str
    display_name: str
    role: str
    brands: tuple[str, ...]
    portfolio: str = ""   # name of the brand portfolio this user manages, e.g. "Denim"

    @property
    def unrestricted(self) -> bool:
        return "*" in self.brands


def visible_portfolios(user: User, users: dict[str, User]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Brand portfolios (name, manager, brands) this user may see: only those
    whose brands are all inside the user's own access, so naming a portfolio
    never reveals brands the user cannot analyse."""
    out = []
    for u in users.values():
        if not u.portfolio or not u.brands or u.unrestricted:
            continue
        if user.unrestricted or set(u.brands) <= set(user.brands):
            out.append((u.portfolio, u.display_name, u.brands))
    return sorted(out)


def load_users(settings: Settings | None = None) -> dict[str, User]:
    """Read the access table. A user with no brands listed gets *no* access
    (fail closed), never full access."""
    settings = settings or get_settings()
    data = _read_yaml(settings.users_file).get("users", {})
    return {
        uid: User(
            user_id=uid,
            display_name=u.get("display_name", uid),
            role=u.get("role", "user"),
            brands=tuple(str(b) for b in (u.get("brands") or [])),
            portfolio=str(u.get("portfolio") or ""),
        )
        for uid, u in data.items()
    }
