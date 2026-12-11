"""The agent as a LangGraph state machine.

    START -> guard --(blocked)--------------------------------------> finalize -> END
               |
               +--> plan --(analysis)--> execute --(fixable failures, budget left)--> repair -+
                      |                     ^                                                |
                      |                     +------------------------------------------------+
                      |                     |
                      |                     +--(done)--> answer --> finalize -> END
                      +--(report_action)--> reports --(delete)--> confirm_delete --> finalize
                      |                        +--(save/list/show)------------------> finalize
                      +--(preference)----------------> remember --> finalize
                      +--(anything else)-------------> respond --> finalize -> END

Golden bucket and user memory (see retail_agent.golden / retail_agent.memory):
`plan` retrieves the closest analyst-approved trios and the user's saved
preferences and adds both to the planner prompt; `answer` adds the
preferences and, for reports, the approved report structure.

Saved reports (see retail_agent.reports): generated reports are saved
automatically, tagged with the author and the conversation. Deleting is a hard
delete, so it is a human-in-the-loop step: `reports` resolves the exact list
of the author's reports, `confirm_delete` pauses the graph with `interrupt()`
and shows that list, and only an exact typed confirmation deletes those ids.
The model can only *propose* a selection; it can never delete.

Safety (see retail_agent.safety): `guard` screens input before any model call;
`execute` passes every query through the SQL firewall (policy checks + brand
scoping) and every result through the result guard before the model sees it;
`finalize` scrubs PII patterns from all text shown to the user.

Design choices:
  * A normal analysis question costs 2 model calls (plan + answer); each repair
    round adds one call that fixes *all* failed queries at once.
  * Every node degrades gracefully: model or warehouse outages produce a clear
    message instead of an exception, so the chat never crashes.
  * Only fixable failures (bad SQL, too expensive, empty result) are sent back to
    the model. Outages and permission errors are not - retrying them through the
    model would just burn tokens.
  * Every question has a token and cost budget (settings: llm.max_tokens_per_turn,
    budget.max_cost_usd_per_question). Once it is spent, no further repair
    rounds run and the answer falls back to the raw figures.
"""

from __future__ import annotations

import inspect
import logging
import math
import numbers
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from retail_agent.agent import prompts
from retail_agent.agent.derived import derived_figures, is_top_n
from retail_agent.agent.faithfulness import results_text, unsupported_figures
from retail_agent.agent.models import AgentState, LLMCall, Plan, QueryRecord, Repair
from retail_agent.agent.tables import fill_tables, render_table, replace_model_tables
from retail_agent.config import Settings, User, load_persona, visible_portfolios
from retail_agent.golden import GoldenStore, examples_block, report_guidance
from retail_agent.llm import ChatModel, LLMError, LLMResponse
from retail_agent.memory import PreferenceStore
from retail_agent.reports import Report, ReportStore
from retail_agent.reports.store import MAX_LIST
from retail_agent.safety.input_guard import check_input
from retail_agent.safety.pii import scrub
from retail_agent.safety.result_guard import guard_result
from retail_agent.safety.sql_firewall import SQLFirewall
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
    firewall: SQLFirewall
    reports: ReportStore | None = None
    golden: GoldenStore | None = None
    memory: PreferenceStore | None = None

    def user(self, user_id: str) -> User:
        # Unknown identities get no data access at all (fail closed).
        return self.users.get(user_id) or User(user_id=user_id, display_name=user_id, role="unknown", brands=())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _record_call(state: AgentState, node: str, resp: LLMResponse, settings: Settings) -> list[LLMCall]:
    call: LLMCall = {
        "node": node,
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "latency_s": round(resp.latency_s, 2),
        "cost_usd": settings.llm.cost_usd(resp.model, resp.input_tokens, resp.output_tokens),
        "retries": getattr(resp, "retries", 0),
        "fallbacks": getattr(resp, "fallbacks", 0),
        "rate_wait_s": getattr(resp, "rate_wait_s", 0.0),
    }
    return [*state.get("llm_calls", []), call]


def _failed_call(state: AgentState, node: str, exc: Exception) -> list[LLMCall]:
    """Record a model call that no model could serve, so /trace shows the outage."""
    call: LLMCall = {
        "node": node, "model": "(unavailable)", "input_tokens": 0, "output_tokens": 0,
        "latency_s": 0.0, "cost_usd": 0.0, "retries": 0, "fallbacks": 0, "rate_wait_s": 0.0,
        "error": str(exc)[:200],
    }
    return [*state.get("llm_calls", []), call]


def _model_unavailable(state: AgentState, node: str) -> bool:
    return any(c.get("error") and c["node"] == node for c in state.get("llm_calls", []))


def usage(state: AgentState, settings: Settings) -> dict:
    """Tokens and estimated cost of the turn so far (model calls + warehouse scans)."""
    calls = state.get("llm_calls", [])
    tokens = sum(c["input_tokens"] + c["output_tokens"] for c in calls)
    llm_usd = sum(c.get("cost_usd", 0.0) for c in calls)
    scanned = sum(q.get("bytes_processed", 0) or 0 for q in state.get("queries", []))
    bq_usd = scanned / 2**40 * settings.bigquery_usd_per_tib
    return {"tokens": tokens, "llm_usd": llm_usd, "bq_usd": bq_usd, "cost_usd": llm_usd + bq_usd,
            "bytes_scanned": scanned}


def _over_budget(state: AgentState, settings: Settings) -> str | None:
    u = usage(state, settings)
    if u["tokens"] >= settings.llm.max_tokens_per_turn:
        return f"token budget ({settings.llm.max_tokens_per_turn:,} tokens)"
    if u["cost_usd"] >= settings.max_cost_usd_per_question:
        return f"cost budget (${settings.max_cost_usd_per_question:.2f})"
    return None


def _raw_tables(queries: list[QueryRecord]) -> str:
    return "\n\n".join(f"**{q['purpose']}**\n\n" + render_table(q) for q in queries)


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    if isinstance(value, (int, str, bool)):
        return value
    if isinstance(value, numbers.Integral):  # NumPy integers from the warehouse
        return int(value)
    if isinstance(value, numbers.Real):
        f = float(value)
        return None if math.isnan(f) else round(f, 4)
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


def _clip(text: str, limit: int, tail: int = 300) -> str:
    """Shorten text to about `limit` characters, keeping its start and its end.
    An answer ends with the suggested follow-up question, so a "yes" on the
    next turn only makes sense if the end survives."""
    if len(text) <= limit:
        return text
    return text[: limit - tail].rstrip() + "\n[...]\n" + text[-tail:].lstrip()


def _split_follow_up(text: str) -> tuple[str, str]:
    """Separate an answer's closing suggested question from the answer body.
    Returns (body, suggestion); suggestion is "" when the answer ends otherwise."""
    lines = text.rstrip().splitlines()
    while lines and not lines[-1].strip(" -*_#"):
        lines.pop()
    if not lines:
        return text, ""
    last = lines[-1].strip().strip("*_\"'").strip()
    if not last.endswith("?"):
        return text, ""
    head = last.split("?")[0]
    if ":" in head[:45]:  # "Suggested follow-up question: ...?"
        last = last.split(":", 1)[1].strip(" *_\"'")
    return "\n".join(lines[:-1]).rstrip(), last


_ACCEPTS = re.compile(
    r"^\W*(yes|yeah|yep|sure|ok|okay|fine|go ahead|go on|go for it|do it|do that|please|let'?s|"
    r"why not|sounds good|absolutely|of course|great|perfect|answer (it|that|this)|"
    r"show (me )?(it|that)|run (it|that)|that one)\b|suggest|follow[- ]?up",
    re.IGNORECASE,
)


def _accepts_suggestion(message: str) -> bool:
    """True when the message takes up the assistant's suggested follow-up."""
    return bool(_ACCEPTS.search(message))


_REMEMBER_OFFER = re.compile(
    r"\W*((yes|yeah|yep|sure|ok|okay|please|do)\W+)*(remember|save)( (it|that|this))?( please)?\W*",
    re.IGNORECASE,
)


def accepts_preference_offer(message: str) -> bool:
    """True when the message takes up the agent's offer to remember a preference
    ("remember that", "yes, remember it")."""
    return bool(_REMEMBER_OFFER.fullmatch(message.strip()))


def preference_offer_text(offer: dict) -> str:
    return (f"_You have asked for {offer['label']} in {offer['count']} questions. "
            f"Reply **remember that** to make it your default._")


def _format_history(history: list[dict], message: str = "yes") -> str:
    """Recent messages for the planner. The last answer's suggested follow-up is
    taken out of the answer and shown on its own labelled line, and only when the
    current message accepts it ("yes", "ok", "answer your suggestion"). A
    correction ("now just for Levi's") is then applied to the user's own
    question, with no suggestion in sight to blend in."""
    recent = history[-HISTORY_TURNS:]
    if not recent:
        return "(none)"
    suggestion = ""
    lines = []
    for m in recent:
        content = m["content"]
        if m["role"] == "assistant":
            content, suggestion = _split_follow_up(content)
        lines.append(f"{m['role']}: {_clip(content, 900)}")
    if suggestion and recent[-1]["role"] == "assistant" and _accepts_suggestion(message):
        lines.append(f"assistant's suggested follow-up (accepted only by a short yes): {suggestion}")
    return "\n".join(lines)


# "Create a report on ...", "make me a report for Q1": a new analysis written as a
# report. Saving, listing, opening or deleting existing reports is report_action.
_CREATE_REPORT = re.compile(
    r"\b(create|make|write|prepare|generate|build|draft|produce|put together|give me|"
    r"i need|i want|can you do)\b[^.?!]*\breport\b", re.IGNORECASE)
_MANAGE_REPORTS = re.compile(
    r"\b(delete|remove|list|open)\b|saved reports?|my reports|report\s*#?\d", re.IGNORECASE)


def wants_new_report(message: str) -> bool:
    """True when the message asks for a new report to be written (not for managing saved ones)."""
    return bool(_CREATE_REPORT.search(message)) and not _MANAGE_REPORTS.search(message)


_RATE_COLUMN = re.compile(r"rate|pct|percent|share", re.IGNORECASE)


def suspect_rates(df: pd.DataFrame) -> str:
    """A problem description when a rate column is 0 in every row or 100 in every row.
    That usually means a condition that can never (or always) be true, e.g. a churn
    flag that contradicts the definition of an active customer; "" otherwise."""
    for col in df.columns:
        if not _RATE_COLUMN.search(str(col)):
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        for bound in (0, 100):
            if (vals == bound).all():
                return (f"column {col} is {bound} in every row, which usually means a condition that "
                        f"can never (or always) be true. Check the conditions against the business "
                        f"glossary definition. If {bound} is genuinely right, set accept_empty=true "
                        f"and repeat the SQL unchanged.")
    return ""


def _table_text(q: QueryRecord, max_rows: int) -> str:
    cols = q.get("columns", [])
    lines = [",".join(cols)]
    for row in q.get("rows", [])[:max_rows]:
        lines.append(",".join("" if v is None else str(v) for v in row))
    return "\n".join(lines)


def _needs_repair(q: QueryRecord) -> bool:
    if q["status"] == "empty" or (q["status"] == "ok" and q.get("suspect")):
        return True
    return q["status"] == "error" and q.get("error_kind") in (
        QueryErrorKind.SYNTAX.value,
        QueryErrorKind.TOO_EXPENSIVE.value,
        QueryErrorKind.POLICY.value,
    )


def _access_text(user: User) -> str:
    if user.unrestricted:
        return "all brands"
    if not user.brands:
        return "no brands (no data access)"
    return "only these brands: " + ", ".join(user.brands) + " (all other brands are hidden from this user)"


def _portfolios_text(user: User, users: dict[str, User]) -> str:
    found = visible_portfolios(user, users)
    if not found:
        return "(none)"
    return "; ".join(f"{name} (managed by {mgr}): {', '.join(brands)}" for name, mgr, brands in found)


def _succeeded(q: QueryRecord) -> bool:
    return q["status"] in ("ok", "empty_ok")


def _retrieval_query(state: AgentState) -> str:
    """The question, plus the previous user message for short follow-ups
    ("and for women?") whose meaning depends on the conversation."""
    q = state["question"]
    if len(q.split()) < 6:
        prev = [m["content"] for m in state.get("history", []) if m["role"] == "user"]
        if prev:
            q = f"{prev[-1]} {q}"
    return q


def _thread_id(config: RunnableConfig | None) -> str:
    return str(((config or {}).get("configurable") or {}).get("thread_id", "default"))


def confirmation_phrase(n: int) -> str:
    """What the user must type to confirm deleting n reports. Typing the count
    proves they saw how many will go; 'yes' is deliberately not enough."""
    return f"delete {n}"


_PLAIN_CANCEL = re.compile(
    r"\W*(no|nope|nah|n|cancel|stop|abort|don'?t|do not|never ?mind|not now|wait|keep (them|it)|"
    r"no,? (thanks|thank you|cancel|don'?t)|oops)\W*", re.IGNORECASE)


def is_new_message(reply: str, phrase: str) -> bool:
    """True when the text typed at a delete confirmation is a new request (e.g. a
    question) rather than the confirmation phrase or a plain "no". It still
    cancels the deletion, and is then answered like any other message."""
    text = (reply or "").strip()
    if not text or text.lower() == phrase.lower() or _PLAIN_CANCEL.fullmatch(text):
        return False
    return text.endswith("?") or len(text.split()) >= 3


def _report_table(reports: list[Report]) -> str:
    lines = ["| # | Title | Created (UTC) |", "|---|---|---|"]
    for r in reports:
        s = r.summary()
        lines.append(f"| {s['id']} | {s['title'].replace('|', '/')} | {s['created_at']} |")
    return "\n".join(lines)


def _title_from(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 80 else text[:77].rstrip() + "..."


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------


def _timed(name: str, fn: Callable) -> Callable:
    """Wrap a node so its duration lands in `node_timings` (see traces)."""
    wants_config = "config" in inspect.signature(fn).parameters

    def node(state: AgentState, config: RunnableConfig) -> dict:
        t0 = time.perf_counter()
        out = fn(state, config) if wants_config else fn(state)
        out = dict(out or {})
        out["node_timings"] = [{"node": name, "ms": round((time.perf_counter() - t0) * 1000, 1)}]
        return out

    node.__name__ = name
    return node


def build_graph(deps: AgentDeps, checkpointer=None):
    settings = deps.settings
    max_repair_rounds = max(settings.max_sql_attempts - 1, 0)

    # -- guard ---------------------------------------------------------------
    def guard(state: AgentState) -> dict:
        verdict = check_input(state["question"])
        if verdict.allowed:
            return {}
        log.warning("security.input_blocked user=%s category=%s", state["user_id"], verdict.category)
        return {
            "plan": {"intent": "blocked"},
            "answer": verdict.reply,
            "security_events": [*state.get("security_events", []), f"input_blocked:{verdict.category}"],
        }

    def route_after_guard(state: AgentState) -> str:
        return "finalize" if state.get("plan", {}).get("intent") == "blocked" else "plan"

    # -- plan ---------------------------------------------------------------
    def preferences_text(user_id: str) -> str:
        if deps.memory is None:
            return "(none)"
        try:
            return deps.memory.prompt_block(user_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("memory.unavailable %s", exc)
            return "(none)"

    def plan(state: AgentState) -> dict:
        offer = state.get("pending_preference") or {}
        if offer.get("note") and accepts_preference_offer(state["question"]):
            # The user takes up the offer made after repeated requests: the note is
            # the agent's own fixed text, so no model call is needed.
            return {"plan": {"intent": "preference", "preference": offer["note"]}, "golden": []}
        user = deps.user(state["user_id"])
        matches = []
        if deps.golden is not None:
            query = _retrieval_query(state)
            matches = deps.golden.search(query, k=settings.golden_top_k)
            prev = [m["content"] for m in state.get("history", []) if m["role"] == "user"]
            if not matches and prev and not query.startswith(prev[-1]):
                # A follow-up that names no topic ("how is that possible?"): search with
                # the conversation's previous question too.
                matches = deps.golden.search(f"{prev[-1]} {query}", k=settings.golden_top_k)
        golden = [{"id": m.trio.id, "score": m.score, "method": m.method} for m in matches]
        if golden:
            log.info("golden.matched %s", ",".join(f"{g['id']}:{g['score']}" for g in golden))
        prompt = prompts.PLANNER_USER.format(
            today=_today(),
            user_name=user.display_name,
            access=_access_text(user),
            portfolios=_portfolios_text(user, deps.users),
            preferences=preferences_text(user.user_id),
            examples=examples_block(matches),
            history=_format_history(state.get("history", []), state["question"]),
            question=state["question"],
        )
        new_report = wants_new_report(state["question"])
        st = state  # carries the first plan call when the plan is made again
        try:
            resp = deps.llm.generate(
                prompt,
                system=prompts.PLANNER_SYSTEM.format(schema=deps.schema_text),
                schema=Plan,
            )
            if new_report and resp.parsed.intent == "report_action":  # type: ignore[union-attr]
                # "Create a report for Q1" read as "save a report": plan it again as an analysis.
                log.info("plan.replanned reason=new_report_read_as_report_action")
                st = {**state, "llm_calls": _record_call(state, "plan", resp, settings)}
                resp = deps.llm.generate(
                    prompt + prompts.NEW_REPORT_HINT,
                    system=prompts.PLANNER_SYSTEM.format(schema=deps.schema_text),
                    schema=Plan,
                )
        except LLMError as exc:
            log.error("plan.failed %s", exc)
            return {
                "plan": {"intent": "error"},
                "golden": golden,
                "llm_calls": _failed_call(st, "plan", exc),
                "answer": "The AI service is temporarily unavailable. Please try again in a minute.",
            }

        p: Plan = resp.parsed  # type: ignore[assignment]
        queries: list[QueryRecord] = [
            {"purpose": q.purpose, "sql": q.sql.strip(), "status": "pending", "attempts": 1}
            for q in p.queries[:MAX_QUERIES]
        ]
        if p.intent == "analysis" and new_report:
            p.response_format = "report"
        if p.intent == "analysis" and not queries:
            # Model said "analysis" but wrote no SQL - treat as a direct reply.
            p.intent = "smalltalk"
            p.reply = p.reply or "Could you rephrase that as a question about sales, products, orders or customers?"
        return {"plan": p.model_dump(), "queries": queries, "golden": golden,
                "llm_calls": _record_call(st, "plan", resp, settings)}

    def route_after_plan(state: AgentState) -> str:
        intent = state["plan"].get("intent")
        if intent == "analysis":
            return "execute"
        if intent == "report_action" and state["plan"].get("report"):
            return "reports"
        if intent == "preference" and state["plan"].get("preference"):
            return "remember"
        return "respond"

    # -- respond (no data needed) --------------------------------------------
    def respond(state: AgentState) -> dict:
        if state.get("answer"):  # already set (e.g. plan failure)
            return {}
        p = state["plan"]
        reply = p.get("reply") or "I can help with questions about sales, products, orders and customers."
        return {"answer": reply}

    # -- remember (user preference memory) -----------------------------------
    def remember(state: AgentState) -> dict:
        if deps.memory is None:
            return {"answer": "Saving preferences is not enabled in this deployment."}
        try:
            note, message = deps.memory.add(state["user_id"], state["plan"]["preference"])
        except Exception as exc:  # noqa: BLE001
            log.error("memory.add_failed %s", exc)
            return {"answer": "I couldn't save that preference right now. Please try again later."}
        events = list(state.get("security_events", []))
        if note is None and "access, privacy" in message:
            events.append("memory_rejected")
        return {"answer": message, "security_events": events}

    # -- reports (save / list / show / resolve what to delete) ---------------
    def reports(state: AgentState, config: RunnableConfig) -> dict:
        store = deps.reports
        if store is None:
            return {"answer": "Saved reports are not enabled in this deployment."}
        req = state["plan"]["report"]
        author, thread = state["user_id"], _thread_id(config)
        action, scope = req.get("action"), req.get("scope") or "all"
        try:
            if action == "save":
                last = state.get("last_answer") or {}
                if not last.get("content"):
                    return {"answer": "There is no analysis in this conversation to save yet. Ask a question first."}
                if last.get("report_id") and not req.get("title"):
                    return {"answer": f"That answer is already saved as report #{last['report_id']}."}
                rid = store.save(author_id=author, thread_id=thread,
                                 title=req.get("title") or _title_from(last.get("question", "")),
                                 question=last.get("question", ""), content=last["content"],
                                 sql=last.get("sql", []))
                log.info("report.saved id=%s author=%s thread=%s", rid, author, thread)
                return {"answer": f"Saved as report #{rid}.", "last_answer": {**last, "report_id": rid}}

            if action == "show":
                ids = req.get("ids") or []
                r = store.get(ids[0], author_id=author) if ids else None
                if r is None:
                    # Same reply whether it doesn't exist or belongs to someone else.
                    return {"answer": "I couldn't find that report among your saved reports."}
                return {"answer": f"**Report #{r.id}: {r.title}** (saved {r.summary()['created_at']} UTC)\n\n{r.content}"}

            search = (req.get("search") or "").strip()
            if scope == "matching" and not search:
                found: list[Report] = []
            else:
                found = store.find(
                    author_id=author,
                    thread_id=thread if scope in ("conversation", "last") else None,
                    text=search if scope == "matching" else None,
                    ids=(req.get("ids") or []) if scope == "ids" else None,
                )
            if scope == "last":
                found = found[:1]
        except Exception as exc:  # noqa: BLE001 - storage problems must not crash the chat
            log.error("reports.failed action=%s error=%s", action, exc)
            return {"answer": "The saved-reports library is temporarily unavailable. Nothing was changed."}

        where = {"matching": f' mentioning "{search}"', "conversation": " from this conversation",
                 "last": " from this conversation", "ids": " with those numbers"}.get(scope, "")
        if action == "list":
            if not found:
                return {"answer": f"You have no saved reports{where}."}
            return {"answer": f"Your saved reports{where} ({len(found)}):\n\n{_report_table(found)}\n\n"
                              f"Say e.g. _open report {found[0].id}_ to read one."}

        # action == "delete": stop here and let a human confirm the exact list.
        if not found:
            return {"answer": f"You have no saved reports{where}. Nothing was deleted."}
        return {"pending_delete": [r.summary() for r in found]}

    def route_after_reports(state: AgentState) -> str:
        return "confirm_delete" if state.get("pending_delete") and not state.get("answer") else "finalize"

    # -- confirm_delete (human in the loop) ---------------------------------
    def confirm_delete(state: AgentState, config: RunnableConfig) -> dict:
        pending = state["pending_delete"]
        phrase = confirmation_phrase(len(pending))
        # Pauses the graph. The caller shows the list to the user and resumes
        # with Command(resume=<what the user typed>). On resume this node runs
        # again from the top and interrupt() returns that text.
        reply = interrupt({"type": "confirm_delete", "reports": pending, "phrase": phrase})
        author, thread = state["user_id"], _thread_id(config)
        ids = [r["id"] for r in pending]
        if not isinstance(reply, str) or reply.strip().lower() != phrase:
            log.info("report.delete_cancelled author=%s ids=%s", author, ids)
            return {"answer": "Cancelled. No reports were deleted.", "pending_delete": []}
        try:
            # Exactly the confirmed ids - the search is never re-run.
            n = deps.reports.delete(ids, author_id=author, thread_id=thread)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            log.error("report.delete_failed author=%s ids=%s error=%s", author, ids, exc)
            return {"answer": "Deleting failed and nothing was removed. Please try again later.", "pending_delete": []}
        log.warning("report.deleted author=%s thread=%s ids=%s deleted=%s", author, thread, ids, n)
        msg = f"Permanently deleted {n} report{'s' * (n != 1)}."
        if n < len(ids):
            msg += f" {len(ids) - n} had already been removed."
        if len(ids) >= MAX_LIST:
            msg += f" At most {MAX_LIST} reports are deleted at a time; ask again to delete any that remain."
        return {"answer": msg, "pending_delete": []}

    # -- execute -------------------------------------------------------------
    def execute(state: AgentState) -> dict:
        user = deps.user(state["user_id"])
        queries = [dict(q) for q in state["queries"]]
        events = list(state.get("security_events", []))
        for q in queries:
            if q["status"] != "pending":
                continue
            try:
                checked = deps.firewall.check(q["sql"], user)
                q.update(executed_sql=checked.sql, scoped=checked.scoped)
                t0 = time.perf_counter()
                deps.warehouse.dry_run(checked.sql)
                t1 = time.perf_counter()
                q["dry_run_ms"] = round((t1 - t0) * 1000)
                res = deps.warehouse.execute(checked.sql)
                q["execute_ms"] = round((time.perf_counter() - t1) * 1000)
            except QueryError as exc:
                if exc.kind in (QueryErrorKind.POLICY, QueryErrorKind.FORBIDDEN):
                    events.append(f"sql_blocked:{exc.message[:80]}")
                    log.warning("security.sql_blocked user=%s reason=%s", user.user_id, exc.message[:200])
                q.update(status="error", error=exc.message[:500], error_kind=exc.kind.value)
                log.info("query.failed attempt=%s kind=%s error=%s", q.get("attempts"), exc.kind.value, exc.message[:200])
                continue
            except Exception as exc:  # noqa: BLE001 - never let one query kill the turn
                q.update(status="error", error=str(exc)[:500], error_kind=QueryErrorKind.UNKNOWN.value)
                log.info("query.failed attempt=%s kind=unknown error=%s", q.get("attempts"), str(exc)[:200])
                continue

            guarded = guard_result(res.df, settings)
            df = guarded.df
            if guarded.notes:
                events += [f"result_guard:{n}" for n in guarded.notes]
            if df.empty:
                # Rows existing but all suppressed for privacy is a final answer, not a SQL bug.
                status = "empty_ok" if not res.is_empty else "empty"
            else:
                status = "ok"
            q.update(
                status=status,
                columns=[str(c) for c in df.columns],
                rows=_rows(df, ROWS_KEPT),
                row_count=len(df),
                truncated=res.truncated,
                bytes_processed=res.bytes_processed,
                privacy_notes=guarded.notes,
                derived=derived_figures(df, complete=not res.truncated,
                                        top_n=is_top_n(checked.sql, len(res.df)),
                                        hidden_groups=guarded.suppressed)
                if status == "ok" else [],
                error="",
                error_kind="",
            )
            if status == "ok":
                q["suspect"] = suspect_rates(df)
                if q["suspect"]:
                    log.info("query.suspect attempt=%s %s", q.get("attempts"), q["suspect"][:80])
            if status == "empty":
                log.info("query.empty attempt=%s", q.get("attempts"))
        return {"queries": queries, "security_events": events}

    def route_after_execute(state: AgentState) -> str:
        if state.get("repair_rounds", 0) < max_repair_rounds and any(
            _needs_repair(q) for q in state["queries"]
        ):
            reason = _over_budget(state, settings)
            if reason:
                log.warning("budget.repair_skipped user=%s reason=%s", state["user_id"], reason)
                return "answer"
            return "repair"
        return "answer"

    # -- repair --------------------------------------------------------------
    def repair(state: AgentState) -> dict:
        queries = [dict(q) for q in state["queries"]]
        failing = [(i, q) for i, q in enumerate(queries) if _needs_repair(q)]
        failures = "\n\n".join(
            f"[{i}] purpose: {q['purpose']}\nsql:\n{q['sql']}\nproblem: "
            + ("returned 0 rows" if q["status"] == "empty"
               else f"returned rows, but {q['suspect']}" if q["status"] == "ok" else q.get("error", ""))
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
            return {"repair_rounds": max_repair_rounds, "llm_calls": _failed_call(state, "repair", exc)}

        fixable_idx = {i for i, _ in failing}
        for fix in resp.parsed.fixes:  # type: ignore[union-attr]
            if fix.index not in fixable_idx:
                continue
            q = queries[fix.index]
            if q["status"] == "ok":  # suspect result: checked once, kept unless rewritten
                q["suspect"] = ""
            if fix.accept_empty and q["status"] == "empty":
                q["status"] = "empty_ok"
            elif fix.sql.strip() and fix.sql.strip() != q["sql"]:
                q.update(sql=fix.sql.strip(), status="pending", attempts=q.get("attempts", 1) + 1)
        return {"queries": queries, "repair_rounds": rounds, "llm_calls": _record_call(state, "repair", resp, settings)}

    # -- answer --------------------------------------------------------------
    def answer(state: AgentState, config: RunnableConfig) -> dict:
        queries = state["queries"]
        good = [q for q in queries if _succeeded(q)]
        if not good:
            kinds = {q.get("error_kind") for q in queries}
            if QueryErrorKind.FORBIDDEN.value in kinds:
                return {"answer": "You don't have access to any brand data yet. Please ask an administrator to grant access."}
            if QueryErrorKind.POLICY.value in kinds:
                return {
                    "answer": "I can't answer that in a way that respects our data-privacy rules "
                    "(no personal details, demographics only in aggregate). "
                    "Try asking for an aggregated view, e.g. totals by country, age group or traffic source."
                }
            if QueryErrorKind.TRANSIENT.value in kinds:
                reason = "the data warehouse is temporarily unavailable"
            elif QueryErrorKind.AUTH.value in kinds:
                reason = "the data warehouse connection is not authorised (operator action needed)"
            elif _model_unavailable(state, "repair"):
                return {"answer": "The AI service is busy right now, so I could not correct the query "
                        "for that question. Please try again in a minute."}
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
            privacy = "".join(f"\n(privacy: {n})" for n in q.get("privacy_notes", []))
            if q["status"] == "ok":
                note = " (first rows only)" if q.get("truncated") or q.get("row_count", 0) > ROWS_FOR_MODEL else ""
                derived = "".join(f"\n- {d}" for d in q.get("derived", []))
                if derived:
                    derived = "\nComputed from all rows of this result (quote these, do not recompute):" + derived
                warn = ""
                if q.get("suspect"):
                    warn = ("\n(warning: this result failed a plausibility check - "
                            + q["suspect"].split(". Check")[0]
                            + ". Do not present it as a finding: say this figure could not be "
                            "calculated reliably. It is a calculation problem, never a data or tracking "
                            "problem.)")
                blocks.append(f"{head}{note}\n{_table_text(q, ROWS_FOR_MODEL)}{derived}{privacy}{warn}")
            elif q["status"] == "empty_ok":
                blocks.append(f"{head}\n(no rows to show){privacy}")
            else:
                blocks.append(f"{head}\n(not available: {q.get('error_kind') or 'no rows'})")

        reason = _over_budget(state, settings)
        if reason:
            log.warning("budget.exceeded user=%s reason=%s", state["user_id"], reason)
            return {
                "answer": f"This question reached its {reason}, so here are the figures without "
                "further analysis:\n\n" + _raw_tables(good),
                "security_events": [*state.get("security_events", []), "budget_exceeded"],
            }

        is_report = state["plan"].get("response_format") == "report"
        format_rules = prompts.REPORT_FORMAT_RULES if is_report else ""
        if is_report and deps.golden is not None and state.get("golden"):
            by_id = {t.id: t for t in deps.golden.trios}
            from retail_agent.golden import Match

            guidance = report_guidance([Match(by_id[g["id"]], g["score"], g["method"])
                                        for g in state["golden"] if g["id"] in by_id])
            if guidance:
                format_rules += "\n- Approved structure for similar reports (apply what fits):\n" + guidance
        system = prompts.ANSWER_SYSTEM.format(
            persona=load_persona(settings).as_prompt(),
            access=_access_text(deps.user(state["user_id"])),
            preferences=preferences_text(state["user_id"]),
            format_rules=format_rules,
        )
        try:
            resp = deps.llm.generate(
                prompts.ANSWER_USER.format(
                    question=state["question"],
                    standalone=state["plan"].get("standalone_question") or state["question"],
                    results="\n\n".join(blocks)),
                system=system,
                model=settings.llm.reasoning_model if is_report else None,
            )
        except LLMError as exc:
            log.error("answer.failed %s", exc)
            # Degrade: show the numbers without narrative rather than nothing.
            return {
                "answer": "The AI summary is temporarily unavailable; here are the figures I retrieved:\n\n"
                + _raw_tables(good),
                "llm_calls": _failed_call(state, "answer", exc),
            }
        calls = _record_call(state, "answer", resp, settings)
        # Tables come from the data, never from the model: a table it wrote becomes a marker.
        text, replaced = replace_model_tables(resp.text, len(queries))
        if replaced:
            log.info("answer.model_tables_replaced n=%s", replaced)
        # Every large figure in the narrative must be in the results; otherwise one
        # correction call, kept only if it leaves fewer unsupported figures.
        facts = results_text(queries)
        bad = unsupported_figures(text, facts)
        if bad and not _over_budget({**state, "llm_calls": calls}, settings):
            log.warning("answer.unsupported_figures %s", ",".join(bad[:5]))
            try:
                fix = deps.llm.generate(
                    prompts.FIX_FIGURES.format(figures=", ".join(bad[:10]), results="\n\n".join(blocks), answer=text),
                    system=system,
                    model=settings.llm.reasoning_model if is_report else None,
                )
                calls = _record_call({**state, "llm_calls": calls}, "answer_check", fix, settings)
                fixed, _ = replace_model_tables(fix.text, len(queries))
                still = unsupported_figures(fixed, facts)
                if len(still) < len(bad):
                    text = fixed
                log.info("answer.figures_checked before=%s after=%s kept=%s", len(bad), len(still),
                         "fixed" if text is fixed else "original")
            except LLMError as exc:
                calls = _failed_call({**state, "llm_calls": calls}, "answer_check", exc)
                log.warning("answer.check_failed %s", exc)
        text = fill_tables(text, queries)
        out: dict = {"answer": text, "llm_calls": calls}
        if is_report and deps.reports is not None:
            content, _ = scrub(text)
            try:
                rid = deps.reports.save(
                    author_id=state["user_id"], thread_id=_thread_id(config),
                    title=_title_from(state["plan"].get("standalone_question") or state["question"]),
                    question=state["question"], content=content,
                    sql=[q.get("executed_sql") or q["sql"] for q in good],
                )
                out["saved_report_id"] = rid
                log.info("report.saved id=%s author=%s (auto)", rid, state["user_id"])
            except Exception as exc:  # noqa: BLE001 - the answer matters more than the save
                log.error("report.autosave_failed %s", exc)
        return out

    # -- finalize ------------------------------------------------------------
    def finalize(state: AgentState) -> dict:
        # Last line of defence: nothing PII-shaped leaves the system or enters history.
        answer_text, kinds = scrub(state.get("answer", ""))
        question_text, _ = scrub(state["question"])
        events = list(state.get("security_events", []))
        if kinds:
            events.append("output_scrubbed:" + ",".join(kinds))
            log.warning("security.output_scrubbed user=%s kinds=%s", state["user_id"], kinds)
        out: dict = {}
        rid = state.get("saved_report_id")
        if state.get("plan", {}).get("intent") == "analysis" and any(_succeeded(q) for q in state.get("queries", [])):
            out["last_answer"] = {
                "question": question_text,
                "content": answer_text,
                "sql": [q.get("executed_sql") or q["sql"] for q in state["queries"] if _succeeded(q)],
                "report_id": rid,
            }
            if rid:
                answer_text += f"\n\n_Saved as report #{rid}._"
        # Learning from behaviour: count presentation requests ("as a table", "shorter")
        # and offer to remember one that keeps coming back.
        offer = None
        if deps.memory is not None and state.get("plan", {}).get("intent") not in ("blocked", "preference", "error"):
            try:
                offer = deps.memory.record_signals(state["user_id"], question_text)
            except Exception as exc:  # noqa: BLE001 - learning must never break a turn
                log.warning("memory.signals_failed %s", exc)
        out["pending_preference"] = offer or {}
        shown = answer_text + ("\n\n" + preference_offer_text(offer) if offer else "")
        u = usage(state, settings)
        log.info("turn.usage user=%s tokens=%s cost_usd=%.5f bytes=%s calls=%s", state["user_id"],
                 u["tokens"], u["cost_usd"], u["bytes_scanned"], len(state.get("llm_calls", [])))
        return {
            **out,
            "usage": u,
            "answer": shown,
            "security_events": events,
            "history": [
                {"role": "user", "content": question_text},
                {"role": "assistant", "content": _clip(answer_text, 1500)},
            ],
        }

    g = StateGraph(AgentState)
    g.add_node("guard", _timed("guard", guard))
    g.add_node("plan", _timed("plan", plan))
    g.add_node("respond", _timed("respond", respond))
    g.add_node("reports", _timed("reports", reports))
    g.add_node("remember", _timed("remember", remember))
    g.add_node("confirm_delete", _timed("confirm_delete", confirm_delete))
    g.add_node("execute", _timed("execute", execute))
    g.add_node("repair", _timed("repair", repair))
    g.add_node("answer", _timed("answer", answer))
    g.add_node("finalize", _timed("finalize", finalize))

    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", route_after_guard, {"plan": "plan", "finalize": "finalize"})
    g.add_conditional_edges("plan", route_after_plan,
                            {"execute": "execute", "respond": "respond", "reports": "reports",
                             "remember": "remember"})
    g.add_conditional_edges("reports", route_after_reports,
                            {"confirm_delete": "confirm_delete", "finalize": "finalize"})
    g.add_edge("confirm_delete", "finalize")
    g.add_conditional_edges("execute", route_after_execute, {"repair": "repair", "answer": "answer"})
    g.add_edge("repair", "execute")
    g.add_edge("answer", "finalize")
    g.add_edge("respond", "finalize")
    g.add_edge("remember", "finalize")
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
        "security_events": [],
        "saved_report_id": None,
        "pending_delete": [],
        "usage": {},
        "node_timings": None,  # reset
        "golden": [],
    }
