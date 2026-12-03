"""Structured outputs the model must return, and the agent's state."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

Intent = Literal["analysis", "schema", "smalltalk", "report_action", "out_of_scope"]


class PlannedQuery(BaseModel):
    purpose: str = Field(description="What this query answers, in one short business sentence.")
    sql: str = Field(description="A single BigQuery Standard SQL SELECT statement.")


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
    status: QueryStatus
    error: str
    error_kind: str
    columns: list[str]
    rows: list[list]
    row_count: int
    truncated: bool
    bytes_processed: int
    attempts: int


class LLMCall(TypedDict):
    node: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class AgentState(TypedDict, total=False):
    # Conversation-level (persisted across turns by the checkpointer)
    user_id: str
    history: Annotated[list[dict], operator.add]

    # Turn-level (reset by the caller at the start of each turn)
    question: str
    plan: dict
    queries: list[QueryRecord]
    repair_rounds: int
    answer: str
    llm_calls: list[LLMCall]
    security_events: list[str]
