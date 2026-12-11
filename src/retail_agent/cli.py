"""Command-line chat interface.

Usage:
    python -m retail_agent --user ceo

Slash commands are handled locally (never sent to the LLM). Everything else
is a chat message for the agent. Any unexpected exception in a turn is caught
and shown as a friendly message - the session never crashes.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from collections.abc import Callable

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from retail_agent import __version__
from retail_agent.config import User, get_settings, load_persona, load_users
from retail_agent.llm import LLMError
from retail_agent.memory import PreferenceStore
from retail_agent.observability import (
    TraceIdFilter,
    TraceStore,
    build_trace,
    compute_stats,
    current_trace_id,
    new_trace_id,
    record_exchanges,
)
from retail_agent.reports import ReportStore
from retail_agent.tools.bigquery import BigQueryClient, QueryError

console = Console()

STATUS_STYLE = {"ok": "green", "empty_ok": "yellow", "empty": "yellow", "error": "red", "pending": "dim"}

# /help, grouped for business users: everyday commands first, then the ones
# that show how an answer was produced.
# Typed without the slash, these leave the chat instead of being sent to the agent.
EXIT_WORDS = {"exit", "quit", "bye", "goodbye"}

HELP_SECTIONS: list[tuple[str, list[str]]] = [
    ("Everyday", ["/examples", "/reports", "/memory", "/forget", "/new", "/whoami", "/exit"]),
    ("Behind the answer", ["/sql", "/trace", "/rate", "/schema", "/persona", "/stats", "/user", "/help"]),
]


def example_questions(user: User) -> list[str]:
    """Starter questions shown at sign-in, worded for the user's own data scope."""
    if user.unrestricted:
        brand_question = "Which brands grew fastest this year compared with the same period last year?"
    elif len(user.brands) >= 2:
        a, b = user.brands[0], user.brands[1]
        brand_question = f"Compare {a} and {b}: revenue, orders and return rate over the last 12 months."
    else:
        brand_question = "How did my brand's revenue and orders develop over the last 12 months?"
    return [
        "How did revenue develop month by month over the last 12 months?",
        brand_question,
        "Which countries bring the most revenue per customer?",
        "Create a report on last quarter's performance with action items for next quarter.",
    ]


class ChatSession:
    def __init__(self, user: User) -> None:
        self.settings = get_settings()
        self.user = user
        self.bq = BigQueryClient(self.settings)
        self.reports = ReportStore(self.settings.state_dir / "reports.db")
        self.traces = TraceStore(self.settings.state_dir / "traces")
        self.memory = PreferenceStore(self.settings.state_dir / "memory", self.settings.memory_max_notes,
                                      self.settings.memory_max_note_chars, self.settings.memory_offer_after)
        self.last_trace: dict | None = None
        self._graph = None
        self.thread_id = self._new_thread()
        self.last_turn: dict | None = None
        self.commands: dict[str, tuple[Callable[[list[str]], None], str]] = {
            "/examples": (self.cmd_examples, "Example questions; type a number to ask one"),
            "/reports": (self.cmd_reports, "Your saved reports (ask in chat to open, save or delete one)"),
            "/memory": (self.cmd_memory, "What I remember about how you like your answers"),
            "/forget": (self.cmd_forget, "Forget one of those: /forget <number>"),
            "/new": (self.cmd_new, "Start a new conversation"),
            "/whoami": (self.cmd_whoami, "Who you are signed in as, and which brands you can see"),
            "/exit": (self.cmd_exit, "Leave the chat"),
            "/sql": (self.cmd_sql, "The database queries behind the last answer"),
            "/trace": (self.cmd_trace, "How the last answer was produced: steps, time, cost (/trace full: the messages too)"),
            "/rate": (self.cmd_rate, "Tell us if the last answer helped: /rate up|down [comment]"),
            "/schema": (self.cmd_schema, "What data is available: /schema [table]"),
            "/persona": (self.cmd_persona, "The house style used for answers and reports"),
            "/stats": (self.cmd_stats, "Usage, quality and cost over recent days: /stats [days]"),
            "/user": (self.cmd_user, "Switch user (starts a new conversation): /user <id>"),
            "/help": (self.cmd_help, "Show this help"),
        }
        self.examples = example_questions(user)

    def _new_thread(self) -> str:
        return f"{self.user.user_id}-{uuid.uuid4().hex[:8]}"

    @property
    def graph(self):
        """Built on first use so slash commands work even without API keys."""
        if self._graph is None:
            from retail_agent.agent.factory import build_live_graph

            self._graph, _ = build_live_graph(self.settings, self.bq, reports=self.reports, memory=self.memory)
        return self._graph

    # -- commands ---------------------------------------------------------
    def cmd_help(self, _: list[str]) -> None:
        console.print("Ask any question about sales, products, orders or customers in plain English, "
                      "or ask for a report. Commands:")
        for title, names in HELP_SECTIONS:
            t = Table(show_header=False, box=None, title=f"[bold]{title}[/]", title_justify="left")
            for name in names:
                t.add_row(f"[bold cyan]{name}[/]", escape(self.commands[name][1]))  # keeps "[days]" visible
            console.print(t)

    def cmd_examples(self, _: list[str]) -> None:
        console.print("[bold]Try one of these[/] (type its number, or ask in your own words):")
        for i, q in enumerate(self.examples, 1):
            console.print(f"  [bold cyan]{i}[/]  {q}")

    def cmd_whoami(self, _: list[str]) -> None:
        brands = "all brands" if self.user.unrestricted else ", ".join(self.user.brands) or "none"
        console.print(
            f"[bold]{self.user.display_name}[/] ({self.user.user_id}, {self.user.role})\n"
            f"  data access: {brands}"
        )

    def cmd_user(self, args: list[str]) -> None:
        users = load_users(self.settings)
        uid = args[0].lower() if args else ""
        if uid not in users:
            console.print(f"Known users: {', '.join(users)}")
            return
        self.user = users[uid]
        self.examples = example_questions(self.user)
        # Never carry one user's conversation into another user's session.
        self.thread_id = self._new_thread()
        self.last_turn = None
        self.welcome()
        console.print("[dim]New conversation started.[/]")

    def welcome(self) -> None:
        """The sign-in panel and example questions, at start-up and after /user."""
        console.print(
            Panel.fit(
                f"Retail Insights Agent v{__version__}\n"
                f"Signed in as [bold]{self.user.display_name}[/]. Ask anything about sales, products, "
                "orders or customers.\nType /help for commands.",
                border_style="cyan",
            )
        )
        self.cmd_examples([])

    def cmd_new(self, _: list[str]) -> None:
        self.thread_id = self._new_thread()
        self.last_turn = None
        console.print("New conversation started.")

    def cmd_sql(self, _: list[str]) -> None:
        queries = (self.last_turn or {}).get("queries") or []
        if not queries:
            console.print("No queries were run for the last answer.")
            return
        for i, q in enumerate(queries, 1):
            style = STATUS_STYLE.get(q["status"], "white")
            meta = f"[{style}]{q['status']}[/] · attempts {q.get('attempts', 1)}"
            if q["status"] == "ok":
                meta += f" · {q.get('row_count', 0)} rows · {q.get('bytes_processed', 0) / 1e6:.1f} MB scanned"
            if q.get("scoped"):
                meta += " · [cyan]brand filter applied[/]"
            for note in q.get("privacy_notes", []):
                meta += f"\n[yellow]privacy: {note}[/]"
            if q.get("error"):
                meta += f"\n[red]{q['error'][:300]}[/]"
            console.print(f"[bold]{i}. {q['purpose']}[/]\n{meta}")
            console.print(Syntax(q["sql"], "sql", word_wrap=True, background_color="default"))

    def cmd_schema(self, args: list[str]) -> None:
        tables = self.settings.bigquery.allowed_tables
        if not args:
            console.print("Available tables: " + ", ".join(tables))
            return
        cols = self.bq.table_schema(args[0])
        t = Table(title=args[0])
        t.add_column("column")
        t.add_column("type")
        for c in cols:
            hidden = f"{args[0].lower()}.{c['name'].lower()}" in self.settings.pii_columns
            t.add_row(c["name"] + (" [dim](PII - hidden)[/]" if hidden else ""), c["type"])
        console.print(t)

    def cmd_persona(self, _: list[str]) -> None:
        p = load_persona(self.settings)
        console.print(Panel(p.as_prompt(), title=f"persona v{p.version}"))

    def cmd_reports(self, _: list[str]) -> None:
        found = self.reports.find(author_id=self.user.user_id)
        if not found:
            console.print("You have no saved reports. Ask for a report, or say \"save that\" after an answer.")
            return
        t = Table(title=f"Saved reports of {self.user.display_name}")
        for col in ("#", "title", "created (UTC)", "this conversation"):
            t.add_column(col)
        for r in found:
            t.add_row(str(r.id), r.title, r.summary()["created_at"], "yes" if r.thread_id == self.thread_id else "")
        console.print(t)

    def cmd_trace(self, args: list[str]) -> None:
        full = "full" in args
        args = [a for a in args if a != "full"]
        tr = self.traces.get(args[0]) if args else self.last_trace
        if not tr:
            console.print("No trace found." if args else "Nothing to trace yet - ask a question first.")
            return
        u = tr.get("usage") or {}
        console.print(
            f"[bold]trace {tr['trace_id']}[/] · {tr['ts']} · user {tr['user_id']} · persona v{tr.get('persona_version')}\n"
            f"intent [cyan]{tr.get('intent')}[/] ({tr.get('response_format') or '-'}) · outcome [bold]{tr['outcome']}[/] · "
            f"{tr['latency_s']:.1f}s end-to-end · {u.get('tokens', 0):,} tokens · ~${u.get('cost_usd', 0):.4f}"
        )
        nodes = tr.get("nodes", [])
        if nodes:
            longest = max(n["ms"] for n in nodes) or 1
            t = Table(title="timeline", title_justify="left")
            t.add_column("node")
            t.add_column("ms", justify="right")
            t.add_column("")
            for n in nodes:
                t.add_row(n["node"], f"{n['ms']:,.0f}", "[cyan]" + "█" * max(1, int(30 * n["ms"] / longest)) + "[/]")
            console.print(t)
        if tr.get("llm_calls"):
            t = Table(title="model calls", title_justify="left")
            for col in ("node", "model", "in", "out", "s", "$", "retries", "fallbacks", "wait s"):
                t.add_column(col, justify="left" if col in ("node", "model") else "right")
            for c in tr["llm_calls"]:
                t.add_row(c["node"], c["model"], f"{c['input_tokens']:,}", f"{c['output_tokens']:,}",
                          f"{c['latency_s']:.1f}", f"{c.get('cost_usd', 0):.5f}", str(c.get("retries", 0)),
                          str(c.get("fallbacks", 0)), f"{c.get('rate_wait_s', 0):.0f}")
            console.print(t)
        if tr.get("queries"):
            t = Table(title="queries", title_justify="left")
            for col in ("purpose", "status", "attempts", "rows", "MB", "dry run ms", "run ms", "error"):
                t.add_column(col)
            for q in tr["queries"]:
                style = STATUS_STYLE.get(q["status"], "white")
                t.add_row(q["purpose"] or "", f"[{style}]{q['status']}[/]", str(q["attempts"]), str(q["row_count"]),
                          f"{(q.get('bytes_processed') or 0) / 1e6:.1f}", str(q.get("dry_run_ms") or ""),
                          str(q.get("execute_ms") or ""), q.get("error_kind") or "")
            console.print(t)
        for g in tr.get("golden", []):
            console.print(f"[green]golden example used: {g['id']} (similarity {g['score']}, {g['method']})[/]")
        for e in tr.get("security_events", []):
            console.print(f"[yellow]safety: {e}[/]")
        plan = tr.get("plan") or {}
        if tr.get("standalone_question"):
            console.print(f"[dim]understood as:[/] {tr['standalone_question']}")
        if not full:
            console.print("[dim]/trace full shows the conversation, the model's plan, the full answer"
                          " and any recorded prompts.[/]")
            return
        # The message correspondence, for deep dives.
        console.rule("conversation (latest messages)")
        for m in tr.get("conversation", []):
            console.print(f"[bold]{m['role']}:[/]")
            console.print(m["content"], markup=False)
        if plan:
            console.rule("model's plan")
            console.print(json.dumps(plan, ensure_ascii=False, indent=1), markup=False)
        for i, x in enumerate(tr.get("exchanges", []), 1):
            console.rule(f"model exchange {i} · {x['model']}")
            console.print(f"[bold]system[/] ({len(x['system']):,} chars, first 1,500):")
            console.print(x["system"][:1500], markup=False)
            console.print("[bold]prompt:[/]")
            console.print(x["prompt"], markup=False)
            console.print("[bold]output:[/]")
            console.print(x["output"], markup=False)
        if not tr.get("exchanges"):
            console.print("[dim]Prompts were not recorded (set observability.record_prompts or AGENT_RECORD_PROMPTS=1).[/]")

    def cmd_stats(self, args: list[str]) -> None:
        days = int(args[0]) if args and args[0].isdigit() else 7
        st = compute_stats(self.traces.read(days))
        if not st["turns"]:
            console.print(f"No traced turns in the last {days} day(s).")
            return

        def fmt(d: dict) -> str:
            return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "-"

        t = Table(title=f"Last {days} day(s)", show_header=False, title_justify="left")
        t.add_column(style="bold")
        t.add_column()
        rows = [
            ("turns / users", f"{st['turns']} / {st['users']}"),
            ("outcomes", fmt(st["outcomes"])),
            ("intents", fmt(st["intents"])),
            ("analysis answered", f"{st['analysis_success_rate']:.0%}"),
            ("latency p50 / p95 (analysis)", f"{st['latency_p50_s']:.1f}s / {st['latency_p95_s']:.1f}s"),
            ("model calls per turn", str(st["model_calls_per_turn"])),
            ("tokens", f"{st['tokens_total']:,}"),
            ("cost total / avg / max", f"${st['cost_usd_total']:.4f} / ${st['cost_usd_avg']:.5f} / ${st['cost_usd_max']:.5f}"),
            ("queries", f"{st['queries']} ({st['query_first_try_success']:.0%} right first time, "
                        f"{st['self_corrected_queries']} self-corrected)"),
            ("query errors", fmt(st["query_errors"])),
            ("models used", fmt(st["models"])),
            ("retries / fallbacks", f"{st['retries']} / {st['fallbacks']}"),
            ("safety events", fmt(st["safety_events"])),
            ("feedback", fmt(st["feedback"])),
            ("golden example hit rate", f"{st['golden_hit_rate']:.0%} of analysis questions"),
            ("golden examples used", fmt(st["golden_used"])),
        ]
        for k, v in rows:
            t.add_row(k, v)
        console.print(t)

        from retail_agent.resilience import RateLimiter

        limits = self.settings.llm.rate_limits
        rl = RateLimiter(limits, self.settings.state_dir / "llm_quota.json")
        used = [f"{m} {rl.used_today(m)}/{lim.get('rpd', '-')}" for m, lim in limits.items() if rl.used_today(m)]
        console.print("[dim]model requests today (UTC): " + (", ".join(used) or "none") + "[/]")

    def cmd_rate(self, args: list[str]) -> None:
        if not args or args[0].lower() not in ("up", "down"):
            console.print("Usage: /rate up|down [comment]")
            return
        if not self.last_trace:
            console.print("Nothing to rate yet.")
            return
        self.traces.feedback(trace_id=self.last_trace["trace_id"], user_id=self.user.user_id,
                             rating=args[0].lower(), comment=" ".join(args[1:]))
        console.print("Thanks - feedback recorded.")

    def cmd_memory(self, _: list[str]) -> None:
        notes = self.memory.notes(self.user.user_id)
        if not notes:
            console.print('No saved preferences. Say e.g. "remember that I prefer short answers with a table".')
            return
        for n in notes:
            console.print(f"  [bold]{n.id}.[/] {n.text} [dim]({n.created_at[:10]})[/]")
        console.print("[dim]/forget <number> removes one.[/]")

    def cmd_forget(self, args: list[str]) -> None:
        if not args or not args[0].isdigit():
            console.print("Usage: /forget <number> (see /memory)")
            return
        ok = self.memory.forget(self.user.user_id, int(args[0]))
        console.print("Forgotten." if ok else "No preference with that number.")

    def cmd_exit(self, _: list[str]) -> None:
        raise EOFError

    # -- turn handling ----------------------------------------------------
    def handle(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if text.startswith("/"):
            name, *args = text.split()
            entry = self.commands.get(name.lower())
            if entry is None:
                console.print(f"Unknown command {name}. Type /help.")
                return
            entry[0](args)
            return
        if text.lower().rstrip(".!") in EXIT_WORDS:
            self.cmd_exit([])
        if text.isdigit() and 1 <= int(text) <= len(self.examples):
            text = self.examples[int(text) - 1]
            console.print(f"[dim]you asked: {text}[/]")
        self.chat(text)

    def chat(self, text: str) -> None:
        with record_exchanges(self.settings.record_prompts):
            new_message = self._chat(text)
        if new_message:
            # A question typed at the delete confirmation: the deletion was
            # cancelled above, and the question is answered as usual.
            console.print(f"[dim]Now answering: {new_message}[/]")
            self.chat(new_message)

    def _chat(self, text: str) -> str:
        """One turn. Returns a message typed at a delete confirmation that is a new
        request rather than a confirmation or a plain "no", so the caller can answer it."""
        from retail_agent.agent.graph import is_new_message, new_turn_input

        config = {"configurable": {"thread_id": self.thread_id}}
        trace_id = new_trace_id()
        token = current_trace_id.set(trace_id)
        t0, human_wait = time.perf_counter(), 0.0
        result: dict = {}
        error: str | None = None
        new_message = ""
        try:
            with console.status("[cyan]Analysing...[/]", spinner="dots"):
                result = self.graph.invoke(new_turn_input(self.user.user_id, text), config)
            # The graph pauses (interrupt) before any destructive action.
            while result.get("__interrupt__"):
                from langgraph.types import Command

                w0 = time.perf_counter()
                request = result["__interrupt__"][0].value
                reply = self._ask_confirmation(request)
                if is_new_message(reply, request.get("phrase", "")):
                    new_message = reply
                human_wait += time.perf_counter() - w0
                with console.status("[cyan]Working...[/]", spinner="dots"):
                    result = self.graph.invoke(Command(resume=reply), config)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            # Every turn is traced, including ones that crashed.
            self.last_trace = build_trace(
                result, trace_id=trace_id, user_id=self.user.user_id, thread_id=self.thread_id, question=text,
                latency_s=time.perf_counter() - t0 - human_wait,
                persona_version=load_persona(self.settings).version, error=error,
            )
            self.traces.write(self.last_trace)
            current_trace_id.reset(token)
        self.last_turn = result
        console.print()
        console.print(Markdown(result.get("answer") or "_(no answer)_"))
        console.print(self._footer(result, trace_id))
        return new_message

    @staticmethod
    def _ask_confirmation(request: dict) -> str:
        """Show the exact reports that would be deleted and require the user to
        type the confirmation phrase. Anything else - including Ctrl+C - cancels."""
        if request.get("type") != "confirm_delete":
            return ""
        reports, phrase = request["reports"], request["phrase"]
        t = Table(title=f"[bold red]{len(reports)} report{'s' * (len(reports) != 1)} will be permanently deleted[/]")
        for col in ("#", "title", "created (UTC)"):
            t.add_column(col)
        for r in reports:
            t.add_row(str(r["id"]), r["title"], r["created_at"])
        console.print(t)
        console.print("[red]This cannot be undone.[/] "
                      f"Type [bold]{phrase}[/] to confirm; anything else cancels.")
        try:
            return _read_line("confirm > ")
        except (EOFError, KeyboardInterrupt):
            return ""

    @staticmethod
    def _footer(result: dict, trace_id: str = "") -> str:
        calls = result.get("llm_calls", [])
        queries = result.get("queries", [])
        tokens = sum(c["input_tokens"] + c["output_tokens"] for c in calls)
        secs = sum(c["latency_s"] for c in calls)
        parts = [f"{len(calls)} model call{'s' * (len(calls) != 1)}", f"{tokens:,} tokens", f"{secs:.1f}s model time"]
        cost = (result.get("usage") or {}).get("cost_usd")
        if cost is not None:
            parts.append(f"~${cost:.4f}")
        retries = sum(c.get("retries", 0) for c in calls)
        fallbacks = sum(c.get("fallbacks", 0) for c in calls)
        waited = sum(c.get("rate_wait_s", 0.0) for c in calls)
        if retries or fallbacks or waited:
            parts.append(f"[yellow]{retries} retr{'ies' if retries != 1 else 'y'}, {fallbacks} fallback"
                         f"{'s' * (fallbacks != 1)}, {waited:.0f}s rate-limit wait[/]")
        failed = sum(1 for c in calls if c.get("error"))
        if failed:
            parts.append(f"[red]{failed} model call{'s' * (failed != 1)} failed (service unavailable)[/]")
        if queries:
            repaired = sum(1 for q in queries if q.get("attempts", 1) > 1)
            parts.append(f"{len(queries)} quer{'ies' if len(queries) != 1 else 'y'}"
                         + (f" ({repaired} self-corrected)" if repaired else ""))
            parts.append("/sql to inspect")
        events = result.get("security_events", [])
        if events:
            parts.append(f"[yellow]{len(events)} safety event{'s' * (len(events) != 1)}[/]")
        if trace_id:
            parts.append(f"trace {trace_id}")
        return "[dim]" + " · ".join(parts) + "[/]\n"


def _setup_logging(settings) -> None:
    """Logs go to var/logs/agent.log, never to the chat window."""
    log_dir = settings.state_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_dir / "agent.log", encoding="utf-8")
    handler.addFilter(TraceIdFilter())  # every line carries the turn's trace id
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s trace=%(trace_id)s %(name)s: %(message)s",
        handlers=[handler],
        force=True,
    )
    for noisy in ("google", "google_genai", "urllib3", "httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _read_line(prompt: str) -> str:
    """prompt_toolkit gives history + line editing when attached to a real
    terminal; fall back to input() when piped (tests, CI)."""
    if sys.stdin.isatty():
        from prompt_toolkit import prompt as pt_prompt

        return pt_prompt(prompt)
    return input(prompt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retail-agent", description="Retail Insights chat agent")
    parser.add_argument("--user", default="ceo", help="user id from config/users.yaml")
    args = parser.parse_args(argv)

    settings = get_settings()
    _setup_logging(settings)
    # Windows consoles default to a legacy code page; force UTF-8 so bullets,
    # dashes and currency symbols in answers render correctly.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass

    users = load_users(settings)
    args.user = args.user.lower()
    if args.user not in users:
        console.print(f"[red]Unknown user '{args.user}'.[/] Known: {', '.join(users)}")
        return 2

    session = ChatSession(users[args.user])
    session.welcome()

    while True:
        try:
            line = _read_line("you > ")
        except (EOFError, KeyboardInterrupt):
            break
        try:
            session.handle(line)
        except EOFError:
            break
        except QueryError as exc:
            console.print(f"[yellow]Data warehouse problem ({exc.kind.value}):[/] {exc.message}")
        except LLMError as exc:
            console.print(f"[yellow]AI service problem:[/] {exc}")
        except Exception as exc:  # noqa: BLE001 - the UI must never crash
            logging.getLogger(__name__).exception("unhandled error in turn")
            console.print(f"[red]Something went wrong:[/] {exc}. You can keep chatting.")
    console.print("Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
