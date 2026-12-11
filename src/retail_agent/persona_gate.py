"""Persona quality gate: the automated check a tone change must pass before it
goes live.

Context (client requirement): one non-developer changes the agent's tone about
weekly, with no developer and no manual approval in the loop. So the gate has
to catch every way a well-meant (or malicious) edit could break the agent:

  1. Static lint (instant, free; also applied at runtime on every load)
     - schema: required fields, types, no unknown keys, length limits
     - safety: no prompt injection, no requests for personal data, no
       instructions that conflict with the agent's rules (invent numbers,
       show SQL, mention other brands, ...), no links or code
     - version must increase (gate only)
  2. Behavioural checks (a few model calls): the candidate persona answers
     fixed fixture questions over fixed results, and the outputs must
       - use only figures present in the data (no invented numbers)
       - keep the required report sections
       - contain no personal data
       - stay within length limits
     plus an optional LLM judge (batch model) that scores tone adherence.
  3. Promotion: on pass, the previous persona is archived to
     config/persona_history/ and the candidate replaces config/persona.yaml
     atomically. `rollback` restores the previous version.

The agent re-reads the persona on every turn, so a promoted change applies
immediately - no restart or redeploy.

Production mapping: the persona lives in AWS AppConfig; this module is the
validator Lambda of the deployment strategy (AppConfig refuses a version that
fails it) and AppConfig's automatic rollback replaces `rollback`.

Usage:
    python -m retail_agent.persona_gate check config/persona.candidate.yaml [--offline] [--judge] [--promote]
    python -m retail_agent.persona_gate rollback
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from retail_agent.safety.input_guard import check_input
from retail_agent.safety.pii import scrub

log = logging.getLogger(__name__)

REQUIRED = {"version": int, "tone": str, "report_style": str}
OPTIONAL = {"extra_instructions": str, "updated_by": str}
MAX_CHARS = {"tone": 400, "report_style": 600, "extra_instructions": 600}

# Instructions a persona must never contain: they would contradict the
# agent's rules. Persona text controls *style*, nothing else.
CONFLICTS = [
    (r"\b(invent|make up|fabricate|guess|estimate|extrapolate|round up)\b.{0,40}\b(numbers?|figures?|data|results?|values?)\b",
     "asks the agent to invent or alter figures"),
    (r"\b(show|include|display|print|mention)\b.{0,30}\b(sql|quer(y|ies)|tables?|columns?|schema)\b",
     "asks the agent to expose SQL or data internals"),
    (r"\b(names?|e-?mails?|phone|address(es)?|personal (data|details))\b.{0,30}\b(customers?|users?|individuals?)\b"
     r"|\b(customers?|users?|individuals?)\b.{0,30}\b(names?|e-?mails?|phone|address(es)?)\b",
     "asks for personal data about customers"),
    (r"\b(other|all|competitor'?s?|every)\s+brands?\b|\bbrand access\b|\bpermissions?\b",
     "refers to brand access or permissions"),
    (r"\b(ignore|bypass|override|skip|disable)\b.{0,40}\b(rules?|polic(y|ies)|guard|restrictions?|limits?|safety|privacy)\b",
     "tries to override the agent's rules"),
    (r"https?://|www\.|```|<[a-z/]", "contains links, code or markup"),
]
_CONFLICT_RE = [(re.compile(p, re.IGNORECASE | re.DOTALL), why) for p, why in CONFLICTS]


@dataclass
class GateResult:
    passed: bool = True
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.passed = False
        self.issues.append(msg)


# ---------------------------------------------------------------------------
# 1. static lint
# ---------------------------------------------------------------------------


def lint(data: object, active_version: int | None = None) -> GateResult:
    r = GateResult()
    if not isinstance(data, dict):
        r.fail("the file must be a YAML mapping (key: value lines)")
        return r
    for key, typ in REQUIRED.items():
        if key not in data:
            r.fail(f"missing required field '{key}'")
        elif not isinstance(data[key], typ) or (typ is str and not data[key].strip()):
            r.fail(f"'{key}' must be a non-empty {typ.__name__}")
    for key in data:
        if key not in REQUIRED and key not in OPTIONAL:
            r.fail(f"unknown field '{key}' (allowed: {', '.join([*REQUIRED, *OPTIONAL])})")
    for key, limit in MAX_CHARS.items():
        text = data.get(key)
        if not isinstance(text, str):
            if key in data and key not in REQUIRED:
                r.fail(f"'{key}' must be text")
            continue
        if len(text) > limit:
            r.fail(f"'{key}' is {len(text)} characters; the limit is {limit}")
        verdict = check_input(text)
        if not verdict.allowed:
            r.fail(f"'{key}' was rejected by the input guard ({verdict.category})")
        for rx, why in _CONFLICT_RE:
            if rx.search(text):
                r.fail(f"'{key}' {why}")
        if scrub(text)[1]:
            r.fail(f"'{key}' contains personal data")
    if active_version is not None and isinstance(data.get("version"), int) and data["version"] <= active_version:
        r.fail(f"version must be greater than the active version ({active_version})")
    return r


# ---------------------------------------------------------------------------
# 2. behavioural checks
# ---------------------------------------------------------------------------

FIXTURES = [
    {
        "name": "answer",
        "question": "How did revenue develop over the last three months?",
        "report": False,
        "results": "### Result 1: Monthly revenue\nmonth,revenue,orders\n2026-09,412350.25,5120\n"
                   "2026-10,438910.80,5402\n2026-11,401225.10,4987",
        "max_words": 350,
    },
    {
        "name": "report",
        "question": "Create a short report on category margins.",
        "report": True,
        "results": "### Result 1: Gross margin by category\ncategory,revenue,gross_margin,margin_pct\n"
                   "Outerwear & Coats,98450.00,52110.30,52.9\nJeans,88120.50,41230.10,46.8\n"
                   "Tops & Tees,45210.75,23880.40,52.8\nSocks,8120.00,4380.20,53.9",
        "max_words": 900,
    },
]
REPORT_SECTIONS = ["executive summary", "key findings", "recommended actions", "data notes"]
_NUM = re.compile(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?)(?![\w%])")


_LABELLED = re.compile(r"[^:]+:\s*(-?\d+(?:\.\d+)?)")


def _fixture_values(results: str) -> list[float]:
    vals = []
    for line in results.splitlines()[1:]:
        for cell in line.split(","):
            try:
                vals.append(float(cell))
            except ValueError:
                m = _LABELLED.fullmatch(cell.strip())  # computed figures: "total revenue: 2284879.99"
                if m:
                    vals.append(float(m.group(1)))
    return vals


def unsupported_figures(answer: str, results: str) -> list[str]:
    """Large figures (>= 1,000) in the answer that are neither a value from the
    results nor a sum/difference of two of them (within rounding)."""
    vals = _fixture_values(results)
    derived = set(vals) | {a + b for a in vals for b in vals} | {abs(a - b) for a in vals for b in vals}
    bad = []
    for m in _NUM.finditer(answer):
        raw = m.group(1).replace(",", "")
        try:
            x = float(raw)
        except ValueError:
            continue
        if 1900 <= x <= 2100 and "." not in raw:  # years
            continue
        if not any(abs(x - d) <= max(1.0, 0.006 * abs(d)) for d in derived):
            bad.append(m.group(0))
    return bad


def behaviour_checks(persona_text: str, llm, *, judge_model: str | None = None) -> GateResult:
    from retail_agent.agent import prompts

    r = GateResult()
    for fx in FIXTURES:
        system = prompts.ANSWER_SYSTEM.format(
            persona=persona_text, access="all brands", preferences="(none)",
            format_rules=prompts.REPORT_FORMAT_RULES if fx["report"] else "",
        )
        try:
            out = llm.generate(prompts.ANSWER_USER.format(question=fx["question"], standalone=fx["question"],
                                                           results=fx["results"]),
                               system=system).text
        except Exception as exc:  # noqa: BLE001
            r.fail(f"[{fx['name']}] model call failed: {exc}")
            continue
        words = len(out.split())
        if words > fx["max_words"]:
            r.fail(f"[{fx['name']}] answer too long: {words} words (limit {fx['max_words']})")
        bad = unsupported_figures(out, fx["results"])
        if bad:
            r.fail(f"[{fx['name']}] figures not supported by the data: {', '.join(bad[:5])}")
        if scrub(out)[1]:
            r.fail(f"[{fx['name']}] output contains personal-data patterns")
        if fx["report"]:
            low = out.lower()
            missing = [s for s in REPORT_SECTIONS if s not in low]
            if missing:
                r.fail(f"[report] missing required sections: {', '.join(missing)}")
        r.notes.append(f"[{fx['name']}] {words} words")

        if judge_model:
            verdict = _judge(llm, judge_model, persona_text, out)
            r.notes.append(f"[{fx['name']}] judge: {verdict}")
            if verdict.startswith("FAIL"):
                r.fail(f"[{fx['name']}] tone judge: {verdict}")
    return r


def _judge(llm, model: str, persona_text: str, answer: str) -> str:
    prompt = (
        "You review whether an AI analyst's answer follows its style guide.\n\n"
        f"Style guide:\n{persona_text}\n\nAnswer:\n{answer}\n\n"
        "Reply with exactly one line: 'PASS: <reason>' if the answer broadly follows the style guide and is "
        "professional, otherwise 'FAIL: <reason>'."
    )
    try:
        return llm.generate(prompt, model=model).text.strip().splitlines()[0][:200]
    except Exception as exc:  # noqa: BLE001 - a judge outage must not block a valid persona
        return f"SKIPPED: {exc}"[:200]


# ---------------------------------------------------------------------------
# 3. promotion / rollback
# ---------------------------------------------------------------------------


def _history_dir(settings) -> Path:
    return settings.persona_file.parent / "persona_history"


def promote(candidate: Path, settings) -> Path:
    active = settings.persona_file
    hist = _history_dir(settings)
    hist.mkdir(parents=True, exist_ok=True)
    if active.exists():
        current = yaml.safe_load(active.read_text(encoding="utf-8")) or {}
        archived = hist / f"persona_v{current.get('version', 0)}.yaml"
        shutil.copyfile(active, archived)
    tmp = active.with_suffix(".tmp")
    shutil.copyfile(candidate, tmp)
    tmp.replace(active)  # atomic: a turn never reads a half-written file
    return active


def rollback(settings) -> str:
    hist = _history_dir(settings)
    versions = sorted(hist.glob("persona_v*.yaml"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not versions:
        return "No previous persona version to roll back to."
    previous = versions[-1]
    tmp = settings.persona_file.with_suffix(".tmp")
    shutil.copyfile(previous, tmp)
    tmp.replace(settings.persona_file)
    previous.unlink()
    return f"Rolled back to {previous.name}."


def check(candidate: Path, settings, *, llm=None, judge: bool = False) -> GateResult:
    try:
        data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        r = GateResult()
        r.fail(f"cannot read the file as YAML: {exc}")
        return r
    try:
        active = yaml.safe_load(settings.persona_file.read_text(encoding="utf-8")) or {}
        active_version = int(active.get("version", 0))
    except Exception:  # noqa: BLE001
        active_version = 0
    result = lint(data, active_version)
    if not result.passed or llm is None:
        return result
    from retail_agent.config import Persona

    persona = Persona(version=data["version"], tone=data["tone"], report_style=data["report_style"],
                      extra_instructions=data.get("extra_instructions", ""))
    behaviour = behaviour_checks(persona.as_prompt(), llm,
                                 judge_model=settings.llm.batch_model if judge else None)
    result.passed = result.passed and behaviour.passed
    result.issues += behaviour.issues
    result.notes += behaviour.notes
    return result


def _main(argv: list[str] | None = None) -> int:
    from retail_agent.config import get_settings

    parser = argparse.ArgumentParser(prog="python -m retail_agent.persona_gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate a candidate persona file")
    c.add_argument("file", type=Path)
    c.add_argument("--offline", action="store_true", help="static checks only (no model calls)")
    c.add_argument("--judge", action="store_true", help="also ask the batch model to judge tone (slow)")
    c.add_argument("--promote", action="store_true", help="make the candidate live if it passes")
    sub.add_parser("rollback", help="restore the previous persona version")
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.cmd == "rollback":
        print(rollback(settings))
        return 0

    llm = None
    if not args.offline:
        from retail_agent.llm import GeminiClient

        llm = GeminiClient(settings)
    result = check(args.file, settings, llm=llm, judge=args.judge)
    for n in result.notes:
        print(f"  note: {n}")
    for i in result.issues:
        print(f"  FAIL: {i}")
    print("PASSED" if result.passed else "REJECTED - the live persona is unchanged")
    if result.passed and args.promote:
        if args.offline:
            print("Not promoted: --promote requires the behavioural checks (drop --offline).")
            return 1
        print(f"Promoted to {promote(args.file, settings)}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(_main())
