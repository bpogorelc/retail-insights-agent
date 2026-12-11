"""Structured outputs the model must return, and the agent's state."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field

Intent = Literal["analysis", "schema", "smalltalk", "report_action", "preference", "out_of_scope"]


class PlannedQuery(BaseModel):
    purpose: str = Field(description="What this query answers, in one short business sentence.")
    sql: str = Field(description="A single BigQuery Standard SQL SELECT statement.")


class ReportRequest(BaseModel):
    """What the user wants done with saved reports (intent 'report_action')."""

    action: Literal["save", "list", "show", "delete"] = Field(
        description="save = store the previous answer; list = show saved reports; "
        "show = open one report; delete = remove reports (the user confirms the exact list afterwards)."
    )
    scope: Literal["last", "conversation", "matching", "all", "ids"] = Field(
        default="all",
        description="Which reports: last = the most recent one in this conversation; conversation = all "
        "made in this conversation; matching = those mentioning `search`; all = all of the user's "
        "reports; ids = the report numbers in `ids`.",
    )
    search: str = Field(default="", description="Text the reports must mention (scope 'matching').")
    ids: list[int] = Field(default_factory=list, description="Report numbers (scope 'ids' or action 'show').")
    title: str = Field(default="", description="Title for action 'save', if the user gave one.")


class Plan(BaseModel):
    intent: Intent
    standalone_question: str = Field(
        description="The user's request rewritten to be understandable without the chat history."
    )
    response_format: Literal["answer", "report"] = Field(
        default="answer", description="'report' only when the user asks for a report/summary document."
    )
    reply: str = Field(
        default="",
        description="Direct reply for intents other than 'analysis'. Empty for 'analysis'.",
    )
    queries: list[PlannedQuery] = Field(
        default_factory=list, description="1-3 queries for 'analysis', otherwise empty."
    )
    report: ReportRequest | None = Field(default=None, description="Only for intent 'report_action'.")
    preference: str = Field(default="", description="Only for intent 'preference': the preference as one sentence.")


class QueryFix(BaseModel):
    index: int = Field(description="Index of the query being fixed, as given in the prompt.")
    sql: str = Field(description="Corrected SQL. Repeat the original SQL if accept_empty is true.")
    accept_empty: bool = Field(
        default=False,
        description="True if an empty result is a legitimate answer (nothing matches) and no fix is needed.",
    )


class Repair(BaseModel):
    fixes: list[QueryFix]


# Status of one query within a turn.
#   pending   - not executed yet (new or just repaired)
#   ok        - returned rows
#   empty     - returned zero rows (may be repaired)
#   empty_ok  - zero rows, confirmed as a legitimate answer
#   error     - failed; `error_kind` says whether the model can fix it
QueryStatus = Literal["pending", "ok", "empty", "empty_ok", "error"]


class QueryRecord(TypedDict, total=False):
    purpose: str
    sql: str              # as written by the model
    executed_sql: str     # after firewall rewrite (brand scope, PII-free users)
    scoped: bool
    privacy_notes: list[str]
    derived: list[str]    # totals and shares computed in code after the result guard
    status: QueryStatus
    error: str
    error_kind: str
    columns: list[str]
    rows: list[list]
    row_count: int
    truncated: bool
    bytes_processed: int
    attempts: int
    dry_run_ms: int       # warehouse timings of the last attempt
    execute_ms: int
    suspect: str          # why an ok result looks impossible (rate 0 or 100 in every row); "" when checked


class LLMCall(TypedDict):
    node: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float      # estimated from llm.pricing
    retries: int         # transient errors retried
    fallbacks: int       # models skipped/failed before this one answered
    rate_wait_s: float   # time waited for a rate-limit slot
    error: NotRequired[str]  # set when no model could answer this call (outage, quota)


def _timings(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer for node timings: nodes append, and `None` resets (new turn)."""
    if new is None:
        return []
    return [*(old or []), *new]


class AgentState(TypedDict, total=False):
    # Conversation-level (persisted across turns by the checkpointer)
    user_id: str
    history: Annotated[list[dict], operator.add]
    # Last data answer in this conversation, so "save that" has something to save.
    last_answer: dict
    # A preference the agent offered to remember after repeated requests
    # ({kind, note, count, label}); taken up by "remember that" on the next turn.
    pending_preference: dict

    # Turn-level (reset by the caller at the start of each turn)
    question: str
    plan: dict
    queries: list[QueryRecord]
    repair_rounds: int
    answer: str
    llm_calls: list[LLMCall]
    security_events: list[str]
    saved_report_id: int | None
    # Reports awaiting the user's delete confirmation: [{id, title, created_at}]
    pending_delete: list[dict]
    # Tokens and estimated cost of the turn: {tokens, llm_usd, bq_usd, cost_usd, bytes_scanned}
    usage: dict
    # Golden trios retrieved for this turn: [{id, score, method}]
    golden: list[dict]
    # [{node, ms}] in execution order, for traces
    node_timings: Annotated[list[dict], _timings]
