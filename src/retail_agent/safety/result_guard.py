"""Result guard: runs on every query result *before* it reaches the model.

The requirement is that PII never reaches the LLM, so masking at the output
is not enough. This guard:
  * drops any column whose name is a PII field (belt and braces - the firewall
    already prevents selecting them),
  * suppresses groups with fewer than `min_group_size` customers
    (via the `customer_count` column the firewall requires for demographic
    breakdowns), so no small group can single out a person,
  * masks PII-looking values inside text cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from retail_agent.config import Settings, get_settings
from retail_agent.safety.pii import scrub
from retail_agent.safety.sql_firewall import CUSTOMER_COUNT_ALIAS


@dataclass
class GuardedResult:
    df: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    suppressed: int = 0   # groups hidden for having too few customers


def guard_result(df: pd.DataFrame, settings: Settings | None = None) -> GuardedResult:
    settings = settings or get_settings()
    notes: list[str] = []
    suppressed = 0
    pii_names = {c.split(".", 1)[1] for c in settings.pii_columns}

    dropped = [c for c in df.columns if str(c).lower() in pii_names]
    if dropped:
        df = df.drop(columns=dropped)
        notes.append(f"removed personal-data columns: {', '.join(map(str, dropped))}")

    # BigQuery keeps the alias's case (`Customer_Count`), and the firewall accepts any case.
    count_col = next((c for c in df.columns if str(c).lower() == CUSTOMER_COUNT_ALIAS), None)
    if count_col is not None:
        k = settings.min_group_size
        counts = pd.to_numeric(df[count_col], errors="coerce").fillna(0)
        small = counts < k
        if small.any():
            df = df[~small].reset_index(drop=True)
            suppressed = int(small.sum())
            notes.append(f"{int(small.sum())} group(s) with fewer than {k} customers suppressed for privacy")

    masked_kinds: set[str] = set()
    # pandas >= 3 uses a dedicated string dtype; older versions use object.
    text_cols = [
        c for c in df.columns
        if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])
    ]
    if text_cols:
        df = df.copy()
        for c in text_cols:
            def _mask(v):
                if isinstance(v, str):
                    out, kinds = scrub(v)
                    masked_kinds.update(kinds)
                    return out
                return v
            df[c] = df[c].map(_mask)
    if masked_kinds:
        notes.append("masked values that looked like personal data: " + ", ".join(sorted(masked_kinds)))

    return GuardedResult(df=df, notes=notes, suppressed=suppressed)
