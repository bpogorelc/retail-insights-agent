"""Command-line chat interface.

Usage:
    python -m retail_agent --user ceo

Slash commands are handled locally (never sent to the LLM). Everything else
is a chat message for the agent. Any unexpected exception in a turn is caught
and shown as a friendly message - the session never crashes.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from retail_agent import __version__
from retail_agent.config import User, get_settings, load_persona, load_users
from retail_agent.tools.bigquery import BigQueryClient, QueryError

console = Console()


class ChatSession:
    def __init__(self, user: User) -> None:
        self.settings = get_settings()
        self.user = user
        self.bq = BigQueryClient(self.settings)
        self.commands: dict[str, tuple[Callable[[list[str]], None], str]] = {
            "/help": (self.cmd_help, "Show this help"),
            "/whoami": (self.cmd_whoami, "Show the current user and data scope"),
            "/user": (self.cmd_user, "Switch user: /user <id>"),
            "/schema": (self.cmd_schema, "Show available tables or one table: /schema [table]"),
            "/persona": (self.cmd_persona, "Show the active report persona"),
            "/exit": (self.cmd_exit, "Leave the chat"),
        }

    # -- commands ---------------------------------------------------------
    def cmd_help(self, _: list[str]) -> None:
        t = Table(show_header=False, box=None)
        for name, (_, desc) in self.commands.items():
            t.add_row(f"[bold cyan]{name}[/]", desc)
        console.print(t)

    def cmd_whoami(self, _: list[str]) -> None:
        brands = "all brands" if self.user.unrestricted else ", ".join(self.user.brands) or "none"
        console.print(
            f"[bold]{self.user.display_name}[/] ({self.user.user_id}, {self.user.role})\n"
            f"  data access: {brands}"
        )

    def cmd_user(self, args: list[str]) -> None:
        users = load_users(self.settings)
        if not args or args[0] not in users:
            console.print(f"Known users: {', '.join(users)}")
            return
        self.user = users[args[0]]
        console.print(f"Switched to [bold]{self.user.display_name}[/].")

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
        self.chat(text)

    def chat(self, text: str) -> None:
        # Placeholder until the LangGraph agent is wired in.
        console.print(Markdown(f"_(agent not wired yet)_ You asked: **{text}**"))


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
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Keep the chat clean - library chatter goes to the trace files later.
    for noisy in ("google", "urllib3", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    users = load_users(settings)
    if args.user not in users:
        console.print(f"[red]Unknown user '{args.user}'.[/] Known: {', '.join(users)}")
        return 2

    session = ChatSession(users[args.user])
    console.print(
        Panel.fit(
            f"Retail Insights Agent v{__version__}\n"
            f"Signed in as [bold]{session.user.display_name}[/]. Type /help for commands.",
            border_style="cyan",
        )
    )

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
        except Exception as exc:  # noqa: BLE001 - the UI must never crash
            logging.getLogger(__name__).exception("unhandled error in turn")
            console.print(f"[red]Something went wrong:[/] {exc}. You can keep chatting.")
    console.print("Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
