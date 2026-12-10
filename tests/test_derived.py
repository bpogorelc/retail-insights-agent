"""Totals and shares computed in code after the privacy check (not by the model, not in SQL)."""

from __future__ import annotations

import pandas as pd

from retail_agent.agent.derived import additive_columns, derived_figures, is_top_n, row_limit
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


def test_no_shares_over_periods_or_two_dimensions():
    # Regression: shares by month, or across month x category rows, gave the model
    # meaningless percentages ("2.0% in December 2025").
    months = pd.DataFrame({"month": ["2026-10", "2026-11"], "revenue": [100.0, 300.0]})
    assert derived_figures(months) == ["total revenue: 400"]
    dates = pd.DataFrame({"m": pd.to_datetime(["2026-10-01", "2026-11-01"]).date, "revenue": [1.0, 3.0]})
    assert derived_figures(dates) == ["total revenue: 4"]
    two_dims = pd.DataFrame({"brand": ["A", "A", "B"], "category": ["Jeans", "Coats", "Jeans"],
                             "revenue": [1.0, 2.0, 3.0]})
    assert derived_figures(two_dims) == ["total revenue: 6"]


def test_shares_are_complete_or_absent():
    # Regression: shares for the first 20 of 24 rows made the model print "(not listed)".
    many = pd.DataFrame({"category": [f"c{i}" for i in range(60)], "revenue": [1.0] * 60})
    assert derived_figures(many) == ["total revenue: 60"]
    some = many.head(24)
    assert derived_figures(some)[1].count("%") == 24


def test_top_n_lists_are_detected_from_the_outer_limit():
    t = "`bigquery-public-data.thelook_ecommerce.order_items`"
    top = f"SELECT brand, SUM(sale_price) AS revenue FROM {t} GROUP BY 1 ORDER BY 2 DESC LIMIT 20"
    assert row_limit(top) == 20
    assert is_top_n(top, 20)
    assert not is_top_n(top, 12)                      # fewer rows than the limit: the full list
    cte = f"WITH x AS (SELECT brand FROM {t} LIMIT 5) SELECT brand FROM x"
    assert row_limit(cte) is None                     # only the outermost LIMIT counts
    assert row_limit("not sql at all (") is None


def test_top_n_list_gets_labelled_totals_and_no_shares():
    df = pd.DataFrame({"brand": ["Nike", "ASICS", "Marmot"], "revenue": [12859.26, 5608.01, 6155.0]})
    lines = derived_figures(df, top_n=True)
    assert len(lines) == 1
    assert lines[0].startswith("total revenue of all 3 rows of this result (a top-3 list")
    assert "not the overall total" in lines[0] and lines[0].endswith(": 24622.27")
    assert not any("share" in line and line.startswith("share") for line in lines)
    # the faithfulness check still accepts the quoted total
    assert unsupported_figures("Together they made $24,622.27.", results_text(
        [{"status": "ok", "columns": ["brand", "revenue"], "rows": df.values.tolist(), "derived": lines}])) == []


def test_totals_after_hidden_groups_are_labelled_and_get_no_shares():
    df = pd.DataFrame({"country": ["Spain", "Japan"], "customer_count": [15, 5], "revenue": [1412.68, 287.40]})
    lines = derived_figures(df, hidden_groups=17)
    assert lines == ["total revenue of all 2 rows of this result (17 small group(s) hidden for privacy, so not "
                     "the overall total; do not present any value as a share of the overall total): 1700.08"]
