"""Is every large figure in an answer backed by the query results?

Used in three places:
  * the answer step, before the answer is shown: a flagged figure gets one
    correction call (`agent/graph.py`);
  * the evaluation harness, as the faithfulness score;
  * the persona quality gate, on its fixture answers.

A figure counts as supported when it is a value in the results (including a
number inside a text value, such as a product code in a name), a computed
total or share line ("total revenue: 2284879.99"), or the sum or difference
of two of them, within rounding. Percentages, years and numbers below 1,000
are not checked.
"""

from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?)(?![\w%])")
_LABELLED = re.compile(r"[^:]+:\s*(-?\d+(?:\.\d+)?)")
_IN_TEXT = re.compile(r"\d+(?:\.\d+)?")


def results_text(queries: list[dict]) -> str:
    """The values the answer may use: every row of every successful result plus
    the totals computed in code, one CSV line each."""
    lines = ["results"]
    for q in queries:
        if q.get("status") in ("ok", "empty_ok"):
            lines.append(",".join(q.get("columns", [])))
            lines += [",".join("" if v is None else str(v) for v in r) for r in q.get("rows", [])]
            lines += q.get("derived", [])
    return "\n".join(lines)


def _values(results: str) -> list[float]:
    vals = []
    for line in results.splitlines()[1:]:
        for cell in line.split(","):
            try:
                vals.append(float(cell))
            except ValueError:
                m = _LABELLED.fullmatch(cell.strip())  # computed figures: "total revenue: 2284879.99"
                if m:
                    vals.append(float(m.group(1)))
                else:  # numbers inside text values, e.g. a product name "... SHORTS 465071-100"
                    vals += [float(x) for x in _IN_TEXT.findall(cell)]
    return vals


def unsupported_figures(answer: str, results: str) -> list[str]:
    """Large figures (>= 1,000) in the answer that are neither a value from the
    results nor a sum/difference of two of them (within rounding)."""
    vals = _values(results)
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
