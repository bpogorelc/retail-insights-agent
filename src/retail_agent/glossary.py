"""Business glossary: approved definitions of metrics, periods and dimensions.

The golden bucket shows the planner worked examples for common questions. The
glossary gives it the *rules* behind them (what revenue excludes, the default
period, how age bands are cut), so a question that no trio covers still uses
the company's definitions. It is rendered into the planner and repair prompts.

`check` keeps the two sources consistent: every SQL fragment in the glossary
must appear in the approved SQL of the golden trios it names, and no fragment
may reference a personal-data column.

    python -m retail_agent.glossary check
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SECTIONS = ("defaults", "metrics", "dimensions")
_TITLES = {"defaults": "Default periods", "metrics": "Metrics", "dimensions": "Dimensions"}


@dataclass(frozen=True)
class Term:
    section: str
    name: str
    definition: str
    aliases: tuple[str, ...] = ()
    sql: str = ""
    filter: str = ""
    golden: tuple[str, ...] = ()


@dataclass(frozen=True)
class Glossary:
    terms: tuple[Term, ...] = field(default_factory=tuple)

    def section(self, name: str) -> list[Term]:
        return [t for t in self.terms if t.section == name]

    def as_prompt(self) -> str:
        """Compact text block for the planner and repair prompts."""
        if not self.terms:
            return ""
        lines = [
            "Business glossary (approved by the analytics team). Use these definitions unless the",
            "question explicitly asks for a different one. Aliases: oi = order_items, o = orders,",
            "p = products, u = users.",
        ]
        for sec in SECTIONS:
            terms = self.section(sec)
            if not terms:
                continue
            lines.append(f"{_TITLES[sec]}:")
            for t in terms:
                head = t.name + (f" ({', '.join(t.aliases)})" if t.aliases else "")
                line = f"- {head}: {t.definition}"
                if t.sql:
                    line += f" SQL: `{t.sql}`"
                if t.filter:
                    line += f" WHERE `{t.filter}`"
                lines.append(line)
        return "\n".join(lines)


def _clean(text: str | None) -> str:
    return " ".join(str(text or "").split())


def load_glossary(path: Path) -> Glossary:
    """Read the glossary file. A missing file gives an empty glossary."""
    if not path.exists():
        return Glossary()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(data) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown glossary sections: {sorted(unknown)}")
    terms: list[Term] = []
    seen: set[str] = set()
    for sec in SECTIONS:
        for raw in data.get(sec) or []:
            name = _clean(raw.get("name"))
            definition = _clean(raw.get("definition"))
            if not name or not definition:
                raise ValueError(f"glossary {sec} entry needs a name and a definition: {raw!r}")
            if name in seen:
                raise ValueError(f"duplicate glossary term: {name}")
            seen.add(name)
            terms.append(Term(
                section=sec,
                name=name,
                definition=definition,
                aliases=tuple(_clean(a) for a in raw.get("aliases") or []),
                sql=_clean(raw.get("sql")),
                filter=_clean(raw.get("filter")),
                golden=tuple(raw.get("golden") or []),
            ))
    return Glossary(tuple(terms))


def _norm_sql(text: str) -> str:
    """Whitespace- and case-insensitive form, for fragment matching."""
    text = re.sub(r"\s+", " ", text.lower())
    return re.sub(r"\s*([(),=<>!*])\s*", r"\1", text).strip()


def check(glossary: Glossary, trios: dict[str, str], pii_columns: frozenset[str]) -> list[str]:
    """Problems that would let the glossary and the golden bucket disagree.

    `trios` maps trio id -> approved SQL. Returns an empty list when consistent.
    """
    problems: list[str] = []
    pii_names = {c.split(".")[-1] for c in pii_columns}
    for t in glossary.terms:
        for label, fragment in (("sql", t.sql), ("filter", t.filter)):
            if not fragment:
                continue
            idents = set(re.findall(r"\b[a-z_]+\.([a-z_]+)\b", fragment.lower()))
            for col in sorted(idents & pii_names):
                problems.append(f"{t.name}: {label} uses personal-data column '{col}'")
            for trio_id in t.golden:
                if trio_id not in trios:
                    problems.append(f"{t.name}: unknown golden trio '{trio_id}'")
                elif _norm_sql(fragment) not in _norm_sql(trios[trio_id]):
                    problems.append(f"{t.name}: {label} not found in golden trio '{trio_id}'")
    return problems


def _main(argv: list[str] | None = None) -> int:
    from retail_agent.config import get_settings
    from retail_agent.golden import load_trios

    parser = argparse.ArgumentParser(prog="python -m retail_agent.glossary")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check the glossary against the golden bucket and the privacy policy")
    sub.add_parser("show", help="print the glossary as the planner sees it")
    args = parser.parse_args(argv)

    settings = get_settings()
    glossary = load_glossary(settings.glossary_file)
    if args.cmd == "show":
        print(glossary.as_prompt())
        return 0
    trios = {t.id: t.sql for t in load_trios(settings.golden_trios_dir)}
    problems = check(glossary, trios, settings.pii_columns)
    for p in problems:
        print(f"FAIL {p}")
    linked = sum(len(t.golden) for t in glossary.terms)
    print(f"{len(glossary.terms)} terms, {linked} golden links, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(_main())
