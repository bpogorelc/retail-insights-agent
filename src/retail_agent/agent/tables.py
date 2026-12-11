"""Result tables rendered in code, so no figure in a table is written by the model.

The answer model writes the narrative and places a marker such as
`[[TABLE 1]]` where the table for "Result 1" belongs. `fill_tables` replaces
each marker with a Markdown table built from the rows that passed the result
guard, plus, when the code computed them (`agent/derived.py`), a share column
and a total row. A table the model wrote itself is replaced the same way, so
a miscopied figure in a table cannot reach the user.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Sequence

MAX_TABLE_ROWS = 25

MARKER = re.compile(r"\[\[\s*TABLE\s+(\d+)\s*\]\]", re.IGNORECASE)
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")

_MONEY = re.compile(r"revenue|sales|spend|amount|gmv|cost|margin|profit|price|value|aov|ltv|clv", re.IGNORECASE)
_PERCENT = re.compile(r"pct|percent", re.IGNORECASE)
_RATIO = re.compile(r"rate|share", re.IGNORECASE)
_PLAIN = re.compile(r"(^|_)(year|month|quarter|week|day|date|period|age|id)(_|$)", re.IGNORECASE)
_TOTAL = re.compile(r"^total (\w+): (-?\d+(?:\.\d+)?)$")
_SHARES = re.compile(r"^share of total (\w+) by (\w+): (.+)$")
_ACRONYMS = {"aov": "AOV", "ltv": "LTV", "clv": "CLV", "gmv": "GMV", "yoy": "YoY", "qoq": "QoQ", "id": "ID",
             "pct": "%"}


def header(col: str) -> str:
    """revenue_per_customer -> Revenue per customer; margin_pct -> Margin %."""
    words = [_ACRONYMS.get(w.lower(), w.lower()) for w in re.split(r"[_\s]+", col) if w]
    if not words:
        return col
    first = words[0]
    words[0] = first if first.isupper() or first == "%" else first.capitalize()
    return " ".join(words)


def _is_number(value) -> bool:
    """Python and NumPy numbers (the warehouse returns NumPy types), not booleans."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _number_kind(col: str, values: Sequence) -> str:
    """money / percent / fraction / plain / number for a numeric column."""
    if _PERCENT.search(col):
        return "percent"
    if _RATIO.search(col):
        nums = [abs(float(v)) for v in values if _is_number(v)]
        if nums and max(nums) <= 1:
            return "fraction"
        if nums and max(nums) <= 100:
            return "percent"
        return "number"
    if _PLAIN.search(col):
        return "plain"
    if _MONEY.search(col):
        return "money"
    return "number"


def format_value(value, kind: str) -> str:
    if value is None:
        return "–"
    if not _is_number(value):
        return str(value).replace("|", "/")
    x = float(value)
    if kind == "plain":
        return str(int(x)) if x == int(x) else str(value)
    if kind == "money":
        return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"
    if kind == "percent":
        return f"{x:,.2f}%"
    if kind == "fraction":
        return f"{100 * x:,.2f}%"
    return f"{int(x):,}" if x == int(x) and abs(x) < 1e15 else f"{x:,.2f}"


def render_table(q: dict, max_rows: int = MAX_TABLE_ROWS) -> str:
    """A Markdown table of a guarded result, with the code-computed share column
    and total row when `derived` has them."""
    cols: list[str] = list(q.get("columns", []))
    rows: list[list] = list(q.get("rows", []))
    if not cols or not rows:
        return ""
    kinds = [_number_kind(c, [r[i] for r in rows]) for i, c in enumerate(cols)]
    totals: dict[str, float] = {}
    shares: dict[str, str] = {}
    share_of = label_col = ""
    for line in q.get("derived", []):
        if m := _TOTAL.match(line):
            totals[m.group(1)] = float(m.group(2))
        elif m := _SHARES.match(line):
            share_of, label_col = m.group(1), m.group(2)
            for part in m.group(3).split(", "):
                name, _, pct = part.rpartition(" ")
                shares[name] = pct
    show_share = bool(shares) and label_col in cols
    # "Return rate %" -> "Return rate": the values already carry the % sign.
    head = [header(c).removesuffix(" %") if k in ("percent", "fraction") else header(c)
            for c, k in zip(cols, kinds)] + ([f"Share of {header(share_of).lower()}"] if show_share else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    li = cols.index(label_col) if show_share else -1
    for r in rows[:max_rows]:
        cells = [format_value(v, k) for v, k in zip(r, kinds)]
        if show_share:
            cells.append(shares.get(str(r[li]), ""))
        lines.append("| " + " | ".join(cells) + " |")
    if totals and len(rows) <= max_rows:
        cells = ["**Total**" if i == 0 else (format_value(totals[c], kinds[i]) if c in totals else "")
                 for i, c in enumerate(cols)]
        if show_share:
            cells.append("100.0%")
        lines.append("| " + " | ".join(cells) + " |")
    shown = min(len(rows), max_rows)
    total_rows = max(int(q.get("row_count") or 0), len(rows))
    if shown < total_rows or q.get("truncated"):
        lines.append(f"\n_First {shown} of {total_rows}{'+' if q.get('truncated') else ''} rows._")
    return "\n".join(lines)


def replace_model_tables(text: str, n_results: int) -> tuple[str, int]:
    """Turn every Markdown table the model wrote into a `[[TABLE n]]` marker, for
    the next result not already referenced (or drop it when every result has a
    table). Returns the new text and how many tables were replaced."""
    used = {int(m.group(1)) for m in MARKER.finditer(text)}
    out: list[str] = []
    lines = text.splitlines()
    i = replaced = 0
    while i < len(lines):
        if _TABLE_ROW.match(lines[i]):
            j = i
            while j < len(lines) and _TABLE_ROW.match(lines[j]):
                j += 1
            block = lines[i:j]
            if len(block) >= 2 and any(_TABLE_RULE.match(b) for b in block):
                nxt = next((k for k in range(1, n_results + 1) if k not in used), None)
                if nxt is not None:
                    used.add(nxt)
                    out.append(f"[[TABLE {nxt}]]")
                replaced += 1
                i = j
                continue
            out.extend(block)
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), replaced


def fill_tables(text: str, queries: list[dict]) -> str:
    """Replace each `[[TABLE n]]` marker with the table of result n (1-based, in
    the order the results were given to the model). A marker for a result with
    no rows, or a repeated marker, is removed."""
    shown: set[int] = set()

    def table(m: re.Match) -> str:
        n = int(m.group(1))
        if n in shown or not 1 <= n <= len(queries):
            return ""
        q = queries[n - 1]
        if q.get("status") != "ok":
            return ""
        shown.add(n)
        return render_table(q)

    filled = MARKER.sub(table, text)
    return re.sub(r"\n{3,}", "\n\n", filled).strip()
