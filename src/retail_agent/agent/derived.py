"""Totals and shares computed in code, so the answer model only quotes them.

They are computed from the rows that passed the result guard, never in SQL:
a total over all groups, next to the visible groups, would reveal the
suppressed small groups by subtraction.

Only amounts that really add up across groups are totalled: money and item
quantities. Distinct counts (customers, orders) are left out, because one
customer or order can appear in several groups (e.g. buys in two categories),
so their sum would overstate the total.

Two kinds of result are only part of the whole: a top-N list (ORDER BY ...
LIMIT N that came back with N rows), and a result whose small groups were
hidden for privacy. Neither gets shares, and their totals are labelled as
covering the rows shown only, so the answer never calls them overall totals or
shares of the business.
"""

from __future__ import annotations

import datetime as dt
import re

import pandas as pd
import sqlglot
from sqlglot import exp

MAX_SHARES = 50  # same as the rows shown to the answer model

_ADDITIVE = re.compile(r"revenue|sales|margin|profit|cost|spend|amount|gmv|units|items|quantity", re.IGNORECASE)
_PERIOD = re.compile(r"year|quarter|month|week|day|date|period|time", re.IGNORECASE)
_NOT_ADDITIVE = re.compile(r"avg|average|mean|median|per_|_per|pct|percent|rate|ratio|share|price", re.IGNORECASE)


def _fmt(x: float) -> str:
    return f"{x:.2f}" if abs(x - round(x)) > 1e-9 else str(int(round(x)))


def _is_period(df: pd.DataFrame, col: str) -> bool:
    if _PERIOD.search(col) or pd.api.types.is_datetime64_any_dtype(df[col]):
        return True
    first = df[col].dropna().head(1).tolist()
    return bool(first) and isinstance(first[0], dt.date)


def additive_columns(df: pd.DataFrame) -> list[str]:
    return [
        str(c) for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        and _ADDITIVE.search(str(c)) and not _NOT_ADDITIVE.search(str(c))
    ]


def row_limit(sql: str) -> int | None:
    """The LIMIT of the outermost SELECT, or None when there is none (or it
    cannot be read)."""
    try:
        tree = sqlglot.parse_one(sql, read="bigquery")
    except Exception:  # noqa: BLE001 - unreadable SQL: assume no limit
        return None
    limit = tree.args.get("limit") if isinstance(tree, exp.Query) else None
    if limit is None:
        return None
    value = limit.expression
    return int(value.this) if isinstance(value, exp.Literal) and value.is_int else None


def is_top_n(sql: str, rows_returned: int) -> bool:
    """True when the query keeps only the first N rows and N came back, i.e.
    the result is very likely cut off."""
    limit = row_limit(sql)
    return limit is not None and rows_returned >= limit


def derived_figures(df: pd.DataFrame, *, complete: bool = True, top_n: bool = False,
                    hidden_groups: int = 0) -> list[str]:
    """Lines such as 'total revenue: 2284879.99' and 'share of total revenue
    by country: China 47.3%, ...'. Empty when nothing adds up, or when the
    rows are not the complete result (`complete=False`). For a top-N list
    (`top_n`) or after small groups were hidden (`hidden_groups`), only totals
    of the rows shown, labelled as such."""
    if not complete or len(df) < 2:
        return []
    cols = additive_columns(df)
    if not cols:
        return []
    if top_n or hidden_groups:
        why = []
        if top_n:
            why.append(f"a top-{len(df)} list")
        if hidden_groups:
            why.append(f"{hidden_groups} small group(s) hidden for privacy")
        label = (f"of all {len(df)} rows of this result ({' and '.join(why)}, so not the overall total; "
                 "do not present any value as a share of the overall total)")
        return [f"total {c} {label}: {_fmt(float(df[c].sum()))}" for c in cols]
    lines = [f"total {c}: {_fmt(float(df[c].sum()))}" for c in cols]

    # Shares only make sense for one dimension that splits a whole into parts (country,
    # category), never for periods or for rows that combine two dimensions, and only as a
    # complete list: a partial list invites the model to fill in the rest.
    labels = [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    share_col = cols[0]
    total = float(df[share_col].sum())
    if (len(labels) == 1 and not _is_period(df, labels[0]) and len(df) <= MAX_SHARES
            and total > 0 and (df[share_col] >= 0).all()):
        label = labels[0]
        parts = [f"{row[label]} {100 * float(row[share_col]) / total:.1f}%" for _, row in df.iterrows()]
        lines.append(f"share of total {share_col} by {label}: " + ", ".join(parts))
    return lines
