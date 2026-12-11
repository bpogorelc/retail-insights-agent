"""Observability: one structured trace per user turn, plus aggregate metrics.

Each turn produces a JSON record (appended to `var/traces/YYYY-MM-DD.jsonl`)
with everything needed to debug or evaluate it without re-running it:
  * who / which conversation / which persona version
  * routing: intent, response format, outcome
  * timeline: every graph node with its duration
  * every model call: model, tokens, latency, cost, retries, fallbacks, waits
  * every query: purpose, SQL as written and as executed, status, attempts,
    error kind, rows returned, bytes scanned, privacy notes
  * safety events, token/cost usage, end-to-end latency
  * the message correspondence: the recent conversation, the model's plan
    (intent, standalone question, reply, report or preference request) and the
    full answer; with `observability.record_prompts` also every prompt sent to
    the model and its raw output, in call order

Privacy: traces never contain result rows, and every text in them is
PII-scrubbed. Recorded prompts contain query results only after the result
guard, so no customer personal data either. User feedback (/rate) is appended to the same files as
`feedback` records that reference the trace id - the raw material for the
evaluation set and the learning loop.

A `trace_id` is also attached to every log line of the turn, so log entries
and the trace can be joined.

Production mapping: the same records would be emitted as OpenTelemetry spans
(one span per node, attributes as here) to CloudWatch / X-Ray or an LLM
observability tool, and the metrics below would be CloudWatch metrics with
alarms (error rate, p95 latency, cost per question, safety events).
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import statistics
import uuid
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from retail_agent.safety.pii import scrub

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# trace id in log lines
# ---------------------------------------------------------------------------

current_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")


class TraceIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = current_trace_id.get()
        return True


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# prompt recording (opt-in): every model exchange of the current turn
# ---------------------------------------------------------------------------

_exchanges: contextvars.ContextVar[list | None] = contextvars.ContextVar("exchanges", default=None)
MAX_EXCHANGE_CHARS = 30_000


@contextmanager
def record_exchanges(enabled: bool = True):
    """Collect the prompts and raw outputs of every model call made inside the
    block. Off by default (prompts are large); switched on by
    `observability.record_prompts` for debugging."""
    token = _exchanges.set([] if enabled else None)
    try:
        yield
    finally:
        _exchanges.reset(token)


def record_exchange(*, model: str, system: str | None, prompt: str, output: str) -> None:
    """Called by the model client after each successful call; a no-op unless recording."""
    buf = _exchanges.get()
    if buf is None:
        return
    buf.append({
        "model": model,
        "system": scrub(system or "")[0][:MAX_EXCHANGE_CHARS],
        "prompt": scrub(prompt)[0][:MAX_EXCHANGE_CHARS],
        "output": scrub(output or "")[0][:MAX_EXCHANGE_CHARS],
    })


def recorded_exchanges() -> list[dict]:
    return list(_exchanges.get() or [])


def _scrub_all(value):
    """PII-scrub every string inside a JSON-like value."""
    if isinstance(value, str):
        return scrub(value)[0]
    if isinstance(value, dict):
        return {k: _scrub_all(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_all(v) for v in value]
    return value


CONVERSATION_MESSAGES = 8  # recent messages kept in a trace, this turn included
_SAVED_REPORT = re.compile(r"_Saved as report #(\d+)\._")


def _report_placeholder(report_id) -> str:
    return f"(saved as report #{report_id}; its text is kept only in the saved-reports library)"


def _without_report_text(messages: list[dict]) -> list[dict]:
    """Report deletion is a hard delete, so no trace may keep a report's text:
    an assistant message that produced a saved report is replaced by its id."""
    out = []
    for m in messages:
        hit = _SAVED_REPORT.search(m.get("content") or "") if m.get("role") == "assistant" else None
        out.append({**m, "content": _report_placeholder(hit.group(1))} if hit else m)
    return out


# ---------------------------------------------------------------------------
# trace records
# ---------------------------------------------------------------------------


def _outcome(result: dict) -> str:
    events = result.get("security_events", [])
    if any(e.startswith("input_blocked") for e in events):
        return "blocked"
    if result.get("error"):
        return "error"
    if "budget_exceeded" in events:
        return "degraded"
    intent = (result.get("plan") or {}).get("intent")
    if intent == "error":
        return "error"
    queries = result.get("queries", [])
    if intent == "analysis" and queries:
        if not any(q.get("status") in ("ok", "empty_ok") for q in queries):
            return "no_data"
        if "figures I retrieved" in (result.get("answer") or ""):
            return "degraded"
    return "answered"


def build_trace(result: dict, *, trace_id: str, user_id: str, thread_id: str, question: str,
                latency_s: float, persona_version: int | None = None, error: str | None = None) -> dict:
    """Turn a graph result into a compact, PII-free trace record."""
    plan = result.get("plan") or {}
    q_text, _ = scrub(question)
    answer, _ = scrub(result.get("answer") or "")
    queries = [
        {
            "purpose": q.get("purpose"),
            "sql": q.get("sql"),
            "executed_sql": q.get("executed_sql"),
            "scoped": q.get("scoped", False),
            "status": q.get("status"),
            "attempts": q.get("attempts", 1),
            "error_kind": q.get("error_kind") or None,
            "error": (q.get("error") or "")[:300] or None,
            "columns": q.get("columns", []),
            "row_count": q.get("row_count", 0),
            "bytes_processed": q.get("bytes_processed", 0),
            "dry_run_ms": q.get("dry_run_ms"),
            "execute_ms": q.get("execute_ms"),
            "privacy_notes": q.get("privacy_notes", []),
        }
        for q in result.get("queries", [])
    ]
    record = {
        "type": "turn",
        "trace_id": trace_id,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "user_id": user_id,
        "thread_id": thread_id,
        "persona_version": persona_version,
        "question": q_text,
        "standalone_question": plan.get("standalone_question"),
        "intent": plan.get("intent"),
        "response_format": plan.get("response_format"),
        "outcome": "error" if error else _outcome(result),
        "error": error,
        "latency_s": round(latency_s, 2),
        "nodes": result.get("node_timings", []),
        "llm_calls": result.get("llm_calls", []),
        "queries": queries,
        "repair_rounds": result.get("repair_rounds", 0),
        "golden": result.get("golden", []),
        "security_events": result.get("security_events", []),
        "usage": result.get("usage", {}),
        "saved_report_id": result.get("saved_report_id"),
        "answer_chars": len(answer),
        "answer_preview": answer[:300],
        # The message correspondence, for deep dives: what was said, how the model read it, what it answered.
        "answer": answer,
        "plan": _scrub_all({k: v for k, v in plan.items() if k != "queries"}),
        "conversation": _without_report_text(_scrub_all(list(result.get("history") or [])[-CONVERSATION_MESSAGES:])),
        "exchanges": recorded_exchanges(),
    }
    rid = result.get("saved_report_id")
    if rid:
        # The report's text lives only in the library, where deletion is final.
        record["answer"] = record["answer_preview"] = _report_placeholder(rid)
        record["exchanges"] = [{**x, "output": _report_placeholder(rid)} for x in record["exchanges"]]
    return record


class TraceStore:
    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def _file(self, ts: datetime) -> Path:
        return self.dir / f"{ts.date().isoformat()}.jsonl"

    def _append(self, record: dict) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self._file(datetime.now(timezone.utc)).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:  # tracing must never break the chat
            log.warning("trace.write_failed %s", exc)

    def write(self, record: dict) -> None:
        self._append(record)

    def feedback(self, *, trace_id: str, user_id: str, rating: str, comment: str = "") -> None:
        text, _ = scrub(comment)
        self._append({"type": "feedback", "trace_id": trace_id, "user_id": user_id, "rating": rating,
                      "comment": text[:500], "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    def read(self, days: int = 7) -> list[dict]:
        """Records from the last `days` days (today included), oldest first."""
        today = datetime.now(timezone.utc).date()
        out: list[dict] = []
        for i in range(days - 1, -1, -1):
            f = self.dir / f"{(today - timedelta(days=i)).isoformat()}.jsonl"
            if not f.exists():
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def get(self, trace_id: str, days: int = 30) -> dict | None:
        for r in reversed(self.read(days)):
            if r.get("type") == "turn" and r.get("trace_id") == trace_id:
                return r
        return None


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


def compute_stats(records: Iterable[dict]) -> dict:
    """Aggregate metrics over trace records (turns + feedback)."""
    records = list(records)
    turns = [r for r in records if r.get("type") == "turn"]
    feedback = [r for r in records if r.get("type") == "feedback"]
    analysis = [t for t in turns if t.get("intent") == "analysis"]
    queries = [q for t in turns for q in t.get("queries", [])]
    calls = [c for t in turns for c in t.get("llm_calls", [])]
    latencies = sorted(t.get("latency_s", 0.0) for t in analysis)
    costs = [t.get("usage", {}).get("cost_usd", 0.0) for t in turns]
    n = len(turns)

    def share(k: int, total: int) -> float:
        return round(k / total, 3) if total else 0.0

    return {
        "turns": n,
        "users": len({t.get("user_id") for t in turns}),
        "outcomes": dict(Counter(t.get("outcome") for t in turns)),
        "intents": dict(Counter(t.get("intent") for t in turns)),
        "analysis_success_rate": share(sum(1 for t in analysis if t.get("outcome") == "answered"), len(analysis)),
        "latency_p50_s": round(_pct(latencies, 50), 2),
        "latency_p95_s": round(_pct(latencies, 95), 2),
        "model_calls_per_turn": round(len(calls) / n, 2) if n else 0.0,
        "tokens_total": sum(t.get("usage", {}).get("tokens", 0) for t in turns),
        "cost_usd_total": round(sum(costs), 4),
        "cost_usd_avg": round(sum(costs) / n, 5) if n else 0.0,
        "cost_usd_max": round(max(costs), 5) if costs else 0.0,
        "queries": len(queries),
        "query_first_try_success": share(
            sum(1 for q in queries if q.get("status") in ("ok", "empty_ok") and q.get("attempts", 1) == 1),
            len(queries)),
        "self_corrected_queries": sum(1 for q in queries if q.get("attempts", 1) > 1
                                      and q.get("status") in ("ok", "empty_ok")),
        "query_errors": dict(Counter(q.get("error_kind") for q in queries if q.get("status") == "error")),
        "models": dict(Counter(c.get("model") for c in calls)),
        "retries": sum(c.get("retries", 0) for c in calls),
        "fallbacks": sum(c.get("fallbacks", 0) for c in calls),
        "safety_events": dict(Counter(e.split(":", 1)[0] for t in turns for e in t.get("security_events", []))),
        "feedback": dict(Counter(f.get("rating") for f in feedback)),
        "golden_hit_rate": share(sum(1 for t in analysis if t.get("golden")), len(analysis)),
        "golden_used": dict(Counter(g["id"] for t in turns for g in t.get("golden", []))),
    }
