"""Totals and shares computed in code after the privacy check (not by the model, not in SQL)."""

from __future__ import annotations

import pandas as pd

from retail_agent.agent.derived import additive_columns, derived_figures
from retail_agent.evaluation import results_text
from retail_agent.persona_gate import unsupported_figures

COUNTRIES = pd.DataFrame({
    "country": ["China", "United States", "Brasil"],
    "customer_count": [470, 337, 191],
    "revenue": [1081654.88, 728186.44, 475038.67],
    "revenue_per_customer": [61.44, 61.13, 60.49],
})


def test_only_amounts_that_add_up_are_totalled():
    # Distinct counts and per-customer averages do not add up across groups.
    assert additive_columns(COUNTRIES) == ["revenue"]


def test_totals_and_shares_over_the_visible_rows():
    lines = derived_figures(COUNTRIES)
    assert lines[0] == "total revenue: 2284879.99"
    assert lines[1].startswith("share of total revenue by country: China 47.3%, United States 31.9%")


def test_nothing_derived_from_incomplete_or_single_row_results():
    assert derived_figures(COUNTRIES, complete=False) == []
    assert derived_figures(COUNTRIES.head(1)) == []


def test_quoted_total_counts_as_supported_in_the_evaluation():
    # Regression: a correct total written by the model was flagged as unfaithful.
    q = {"status": "ok", "columns": list(COUNTRIES.columns), "rows": COUNTRIES.values.tolist()}
    answer = "The three markets bring in $2,284,879.99."
    assert unsupported_figures(answer, results_text([q])) == ["$2,284,879.99"]
    q["derived"] = derived_figures(COUNTRIES)
    assert unsupported_figures(answer, results_text([q])) == []
