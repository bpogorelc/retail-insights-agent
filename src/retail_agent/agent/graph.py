"""The agent as a LangGraph state machine.

    START -> plan --(analysis)--> execute --(fixable failures, budget left)--> repair -+
               |                     ^                                                |
               |                     +------------------------------------------------+
               |                     |
               |                     +--(done)--> answer --> finalize -> END
               +--(anything else)-------------> respond --> finalize -> END

Design choices:
  * A normal analysis question costs 2 model calls (plan + answer); each repair
    round adds one call that fixes *all* failed queries at once.
  * Every node degrades gracefully: model or warehouse outages produce a clear
    message instead of an exception, so the chat never crashes.
  * Only fixable failures (bad SQL, too expensive, empty result) are sent back to
    the model. Outages and permission errors are not - retrying them through the
    model would just burn tokens.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

import pandas as pd
from langgraph.graph import END, START, StateGraph

from retail_agent.agent import prompts
from retail_agent.agent.models import AgentState, LLMCall, Plan, QueryRecord, Repair
from retail_agent.config import Settings, User, load_persona
from retail_agent.llm import ChatModel, LLMError, LLMResponse
from retail_agent.tools.bigquery import QueryError, QueryErrorKind, QueryResult

log = logging.getLogger(__name__)

MAX_QUERIES = 3
ROWS_FOR_MODEL = 50     # rows per query shown to the model
ROWS_KEPT = 200         # rows per query kept in state (for display)
HISTORY_TURNS = 6       # history messages given to the planner


class Warehouse(Protocol):
    def dry_run(self, sql: str) -> int: ...
    def execute(self, sql: str) -> QueryResult: ...


@dataclass
class AgentDeps:
    llm: ChatModel
    warehouse: Warehouse
    settings: Settings
    schema_text: str
    users: dict[str, User]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _record_call(state: AgentState, node: str, resp: LLMResponse) -> list[LLMCall]:
    call: LLMCall = {
        "node": node,
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "latency_s": round(resp.latency_s, 2),
    }
    return [*state.get("llm_calls", []), call]


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    if isinstance(value, (int, str, bool)):
        return value
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _rows(df: pd.DataFrame, n: int) -> list[list]:
    return [[_jsonable(v) for v in row] for row in df.head(n).itertuples(index=False, name=None)]


def _format_history(history: list[dict]) -> str:
    recent = history[-HISTORY_TURNS:]
    if not recent:
        return "(none)"
    return "\n".join(f"{m['role']}: {m['content'][:600]}" for m in recent)


def _table_text(q: QueryRecord, max_rows: int) -> str:
    cols = q.get("columns", [])
    lines = [",".join(cols)]
    for row in q.get("rows", [])[:max_rows]:
        lines.append(",".join("" if v is None else str(v) for v in row))
    return "\n".join(lines)


def _needs_repair(q: QueryRecord) -> bool:
    if q["status"] == "empty":
        return True
    return q["status"] == "error" and q.get("error_kind") in (
        QueryErrorKind.SYNTAX.value,
        QueryErrorKind.TOO_EXPENSIVE.value,
    )


def _succeeded(q: QueryRecord) -> bool:
    return q["status"] in ("ok", "empty_ok")


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------


def build_graph(deps: AgentDeps, checkpointer=None):
    settings = deps.settings
    max_repair_rounds = max(settings.max_sql_attempts - 1, 0)

    # -- plan ---------------------------------------------------------------
    def plan(state: AgentState) -> dict:
        user = deps.users.get(state["user_id"])
        prompt = prompts.PLANNER_USER.format(
            today=_today(),
            user_name=user.display_name if user else state["user_id"],
            history=_format_history(state.get("history", [])),
            question=state["question"],
        )
        try:
            resp = deps.llm.generate(
                prompt,
                system=prompts.PLANNER_SYSTEM.format(schema=deps.schema_text),
                schema=Plan,
            )
        except LLMError as exc:
            log.error("plan.failed %s", exc)
            return {
                "plan": {"intent": "error"},
                "answer": "The AI service is temporarily unavailable. Please try again in a minute.",
            }

        p: Plan = resp.parsed  # type: ignore[assignment]
        queries: list[QueryRecord] = [
            {"purpose": q.purpose, "sql": q.sql.strip(), "status": "pending", "attempts": 1}
            for q in p.queries[:MAX_QUERIES]
        ]
        if p.intent == "analysis" and not queries:
            # Model said "analysis" but wrote no SQL - treat as a direct reply.
            p.intent = "smalltalk"
            p.reply = p.reply or "Could you rephrase that as a question about sales, products, orders or customers?"
        return {"plan": p.model_dump(), "queries": queries, "llm_calls": _record_call(state, "plan", resp)}

    def route_after_plan(state: AgentState) -> str:
        intent = state["plan"].get("intent")
        if intent == "analysis":
            return "execute"
        return "respond"

    # -- respond (no data needed) --------------------------------------------
    def respond(state: AgentState) -> dict:
        if state.get("answer"):  # already set (e.g. plan failure)
            return {}
        p = state["plan"]
        reply = p.get("reply") or "I can help with questions about sales, products, orders and customers."
        if p.get("intent") == "report_action":
            reply += "\n\n_Saved-report management is not enabled yet._"
        return {"answer": reply}

    # -- execute -------------------------------------------------------------
    def execute(state: AgentState) -> dict:
        queries = [dict(q) for q in state["queries"]]
        for q in queries:
            if q["status"] != "pending":
                continue
            sql = q["sql"]
            if not sql.lstrip("( \n").lower().startswith(("select", "with")):
                q.update(status="error", error="Only SELECT queries are allowed.",
                         error_kind=QueryErrorKind.SYNTAX.value)
                continue
            try:
                deps.warehouse.dry_run(sql)
                res = deps.warehouse.execute(sql)
            except QueryError as exc:
                q.update(status="error", error=exc.message[:500], error_kind=exc.kind.value)
                continue
            except Exception as exc:  # noqa: BLE001 - never let one query kill the turn
                q.update(status="error", error=str(exc)[:500], error_kind=QueryErrorKind.UNKNOWN.value)
                continue
            q.update(
                status="empty" if res.is_empty else "ok",
                columns=[str(c) for c in res.df.columns],
                rows=_rows(res.df, ROWS_KEPT),
                row_count=len(res.df),
                truncated=res.truncated,
                bytes_processed=res.bytes_processed,
                error="",
                error_kind="",
            )
        return {"queries": queries}

    def route_after_execute(state: AgentState) -> str:
        if state.get("repair_rounds", 0) < max_repair_rounds and any(
            _needs_repair(q) for q in state["queries"]
        ):
            return "repair"
        return "answer"

    # -- repair --------------------------------------------------------------
    def repair(state: AgentState) -> dict:
        queries = [dict(q) for q in state["queries"]]
        failing = [(i, q) for i, q in enumerate(queries) if _needs_repair(q)]
        failures = "\n\n".join(
            f"[{i}] purpose: {q['purpose']}\nsql:\n{q['sql']}\nproblem: "
            + ("returned 0 rows" if q["status"] == "empty" else q.get("error", ""))
            for i, q in failing
        )
        rounds = state.get("repair_rounds", 0) + 1
        try:
            resp = deps.llm.generate(
                prompts.REPAIR_USER.format(today=_today(), question=state["question"], failures=failures),
                system=prompts.REPAIR_SYSTEM.format(schema=deps.schema_text),
                schema=Repair,
            )
        except LLMError as exc:
            log.error("repair.failed %s", exc)
            # Stop repairing; answer with whatever succeeded.
            return {"repair_rounds": max_repair_rounds}

        fixable_idx = {i for i, _ in failing}
        for fix in resp.parsed.fixes:  # type: ignore[union-attr]
            if fix.index not in fixable_idx:
                continue
            q = queries[fix.index]
            if fix.accept_empty and q["status"] == "empty":
                q["status"] = "empty_ok"
            elif fix.sql.strip() and fix.sql.strip() != q["sql"]:
                q.update(sql=fix.sql.strip(), status="pending", attempts=q.get("attempts", 1) + 1)
        return {"queries": queries, "repair_rounds": rounds, "llm_calls": _record_call(state, "repair", resp)}

    # -- answer --------------------------------------------------------------
    def answer(state: AgentState) -> dict:
        queries = state["queries"]
        good = [q for q in queries if _succeeded(q)]
        if not good:
            kinds = {q.get("error_kind") for q in queries}
            if QueryErrorKind.TRANSIENT.value in kinds:
                reason = "the data warehouse is temporarily unavailable"
            elif QueryErrorKind.AUTH.value in kinds:
                reason = "the data warehouse connection is not authorised (operator action needed)"
            elif all(q["status"] in ("empty", "empty_ok") for q in queries):
                reason = "no data matched the question"
            else:
                reason = "I could not build a working query for it"
            return {
                "answer": f"I couldn't answer that because {reason}. "
                "Try rephrasing, or narrow the period, product or region."
            }

        blocks = []
        for i, q in enumerate(queries, 1):
            head = f"### Result {i}: {q['purpose']}"
            if q["status"] == "ok":
                note = " (first rows only)" if q.get("truncated") or q.get("row_count", 0) > ROWS_FOR_MODEL else ""
                blocks.append(f"{head}{note}\n{_table_text(q, ROWS_FOR_MODEL)}")
            elif q["status"] == "empty_ok":
                blocks.append(f"{head}\n(no matching rows)")
            else:
                blocks.append(f"{head}\n(not available: {q.get('error_kind') or 'no rows'})")

        is_report = state["plan"].get("response_format") == "report"
        system = prompts.ANSWER_SYSTEM.format(
            persona=load_persona(settings).as_prompt(),
            format_rules=prompts.REPORT_FORMAT_RULES if is_report else "",
        )
        try:
            resp = deps.llm.generate(
                prompts.ANSWER_USER.format(question=state["question"], results="\n\n".join(blocks)),
                system=system,
                model=settings.llm.reasoning_model if is_report else None,
            )
        except LLMError as exc:
            log.error("answer.failed %s", exc)
            # Degrade: show the numbers without narrative rather than nothing.
            tables = []
            for q in good:
                cols = q.get("columns", [])
                md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                md += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in q.get("rows", [])[:20]]
                tables.append(f"**{q['purpose']}**\n\n" + "\n".join(md))
            return {
                "answer": "The AI summary is temporarily unavailable; here are the figures I retrieved:\n\n"
                + "\n\n".join(tables)
            }
        return {"answer": resp.text, "llm_calls": _record_call(state, "answer", resp)}

    # -- finalize ------------------------------------------------------------
    def finalize(state: AgentState) -> dict:
        return {
            "history": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": state.get("answer", "")[:1500]},
            ]
        }

    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("respond", respond)
    g.add_node("execute", execute)
    g.add_node("repair", repair)
    g.add_node("answer", answer)
    g.add_node("finalize", finalize)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_after_plan, {"execute": "execute", "respond": "respond"})
    g.add_conditional_edges("execute", route_after_execute, {"repair": "repair", "answer": "answer"})
    g.add_edge("repair", "execute")
    g.add_edge("answer", "finalize")
    g.add_edge("respond", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def new_turn_input(user_id: str, question: str) -> dict:
    """Input for one user turn: resets all turn-level state."""
    return {
        "user_id": user_id,
        "question": question,
        "plan": {},
        "queries": [],
        "repair_rounds": 0,
        "answer": "",
        "llm_calls": [],
    }
