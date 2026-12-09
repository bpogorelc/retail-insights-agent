"""Totals and shares computed in code, so the answer model only quotes them.

They are computed from the rows that passed the result guard, never in SQL:
a total over all groups, next to the visible groups, would reveal the
suppressed small groups by subtraction.

Only amounts that really add up across groups are totalled: money and item
quantities. Distinct counts (customers, orders) are left out, because one
customer or order can appear in several groups (e.g. buys in two categories),
so their sum would overstate the total.
"""

from __future__ import annotations

import re

import pandas as pd

MAX_SHARES = 20

_ADDITIVE = re.compile(r"revenue|sales|margin|profit|cost|spend|amount|gmv|units|items|quantity", re.IGNORECASE)
_NOT_ADDITIVE = re.compile(r"avg|average|mean|median|per_|_per|pct|percent|rate|ratio|share|price", re.IGNORECASE)


def _fmt(x: float) -> str:
    return f"{x:.2f}" if abs(x - round(x)) > 1e-9 else str(int(round(x)))


def additive_columns(df: pd.DataFrame) -> list[str]:
    return [
        str(c) for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        and _ADDITIVE.search(str(c)) and not _NOT_ADDITIVE.search(str(c))
    ]


def derived_figures(df: pd.DataFrame, *, complete: bool = True) -> list[str]:
    """Lines such as 'total revenue: 2284879.99' and 'share of total revenue
    by country: China 47.3%, ...'. Empty when nothing adds up, or when the
    rows are not the complete result (`complete=False`)."""
    if not complete or len(df) < 2:
        return []
    cols = additive_columns(df)
    if not cols:
        return []
    lines = [f"total {c}: {_fmt(float(df[c].sum()))}" for c in cols]

    labels = [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    share_col = cols[0]
    total = float(df[share_col].sum())
    if labels and total > 0 and (df[share_col] >= 0).all():
        label = labels[0]
        parts = [f"{row[label]} {100 * float(row[share_col]) / total:.1f}%"
                 for _, row in df.head(MAX_SHARES).iterrows()]
        more = " (first rows only)" if len(df) > MAX_SHARES else ""
        lines.append(f"share of total {share_col} by {label}{more}: " + ", ".join(parts))
    return lines
