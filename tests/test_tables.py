"""Result tables built in code, and the figure check in the answer step."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retail_agent.agent.tables import fill_tables, format_value, header, render_table, replace_model_tables
from retail_agent.llm import LLMError
from tests.test_graph import REVENUE, analysis_plan, make, run

DEPT = {
    "status": "ok", "purpose": "returns by department", "row_count": 2,
    "columns": ["department", "items_sold", "return_rate_pct", "revenue", "repeat_rate"],
    "rows": [["Men", 30585, 11.64, 1234567.5, 0.32], ["Women", 30213, 11.58, 1000000.0, 0.3]],
    "derived": ["total items_sold: 60798", "total revenue: 2234567.5",
                "share of total items_sold by department: Men 50.3%, Women 49.7%"],
}


def test_headers_and_values():
    assert header("revenue_per_customer") == "Revenue per customer"
    assert header("aov") == "AOV" and header("margin_pct") == "Margin %"
    assert format_value(1234.5, "money") == "$1,234.50" and format_value(-3, "money") == "-$3.00"
    assert format_value(30585, "number") == "30,585" and format_value(2026, "plain") == "2026"
    assert format_value(0.325, "fraction") == "32.50%" and format_value(None, "number") == "–"
    assert format_value(np.int64(30587), "number") == "30,587"          # warehouse rows carry NumPy types
    assert format_value(True, "number") == "True"


def test_table_has_formatted_values_share_column_and_code_total():
    t = render_table(DEPT)
    assert t.splitlines()[0] == ("| Department | Items sold | Return rate | Revenue | Repeat rate "
                                 "| Share of items sold |")
    assert "| Men | 30,585 | 11.64% | $1,234,567.50 | 32.00% | 50.3% |" in t
    assert "| **Total** | 60,798 |  | $2,234,567.50 |  | 100.0% |" in t   # the total row comes from code


def test_long_result_shows_first_rows_and_says_so():
    q = {"status": "ok", "columns": ["brand", "revenue"], "rows": [[f"b{i}", i] for i in range(40)],
         "row_count": 40, "derived": ["total revenue: 780"]}
    t = render_table(q)
    assert "| b24 |" in t and "| b25 |" not in t
    assert "_First 25 of 40 rows._" in t and "**Total**" not in t   # no total under a partial table


def test_model_written_tables_become_markers():
    text = ("Revenue grew.\n\n| Month | Revenue |\n|---|---|\n| Oct | 70,598 |\n\nNext.\n\n"
            "| A | B |\n|---|---|\n| 1 | 2 |\n\nPipes | in | prose stay.")
    out, n = replace_model_tables(text, 1)
    assert n == 2 and "70,598" not in out
    assert out.count("[[TABLE 1]]") == 1 and "| A | B |" not in out    # no second result: dropped
    assert "Pipes | in | prose stay." in out


def test_markers_are_filled_once_and_only_for_results_with_rows():
    failed = {"status": "error", "columns": [], "rows": []}
    text = "Intro\n\n[[TABLE 1]]\n\n[[table 1]]\n\n[[TABLE 2]]\n\n[[TABLE 9]]\n\nEnd"
    out = fill_tables(text, [DEPT, failed])
    assert out.count("| Department |") == 1 and "[[" not in out
    assert out.startswith("Intro") and out.endswith("End")


# ------------------------------------------------------------ in the answer step
def test_answer_table_comes_from_the_data():
    g, llm, _ = make([analysis_plan("SELECT revenue"), "Revenue grew.\n\n[[TABLE 1]]"], {"revenue": REVENUE})
    out = run(g, "monthly revenue?")
    assert "| 2026-11 | $1,200.00 |" in out["answer"] and "| **Total** | $2,200.00 |" in out["answer"]
    assert "Never write a table yourself" in llm.calls[1]["system"]


def test_model_table_with_a_wrong_figure_is_replaced():
    answer = "Revenue grew.\n\n| Month | Revenue |\n|---|---|\n| 2026-11 | $1,700.00 |"
    g, llm, _ = make([analysis_plan("SELECT revenue"), answer], {"revenue": REVENUE})
    out = run(g, "monthly revenue?")
    assert "$1,700.00" not in out["answer"] and "| 2026-11 | $1,200.00 |" in out["answer"]
    assert len(llm.calls) == 2                                   # the table was the only problem: no fix call


def test_unsupported_figure_gets_one_correction_call():
    df = pd.DataFrame({"department": ["Men", "Women"], "items_sold": [30585, 30213]})
    g, llm, _ = make([analysis_plan("SELECT items"), "In total 70,598 items were sold.",
                      "In total 60,798 items were sold."], {"items": df})
    out = run(g, "items sold by department?")
    assert out["answer"] == "In total 60,798 items were sold."
    assert [c["node"] for c in out["llm_calls"]] == ["plan", "answer", "answer_check"]
    assert "70,598" in llm.calls[2]["prompt"] and "60798" in llm.calls[2]["prompt"]


def test_correction_that_does_not_help_is_discarded():
    g, _, _ = make([analysis_plan("SELECT revenue"), "Revenue was $98,765.", "Revenue was $12,345."],
                   {"revenue": REVENUE})
    assert run(g, "q")["answer"] == "Revenue was $98,765."


def test_correction_outage_keeps_the_answer():
    g, _, _ = make([analysis_plan("SELECT revenue"), "Revenue was $98,765.", LLMError("down")],
                   {"revenue": REVENUE})
    out = run(g, "q")
    assert out["answer"] == "Revenue was $98,765."
    assert out["llm_calls"][-1]["node"] == "answer_check" and out["llm_calls"][-1]["model"] == "(unavailable)"


def test_supported_figures_need_no_correction():
    g, llm, _ = make([analysis_plan("SELECT revenue"), "Revenue rose from $1,000 to $1,200, $2,200 in total."],
                     {"revenue": REVENUE})
    run(g, "q")
    assert len(llm.calls) == 2


def test_warehouse_integers_are_numbers_in_rows_and_tables():
    df = pd.DataFrame({"traffic_source": ["Search", "Email"], "customer_count": [2990, 204]})
    g, _, _ = make([analysis_plan("SELECT customers"), "[[TABLE 1]]"], {"customers": df})
    out = run(g, "customers by source?")
    assert out["queries"][0]["rows"][0] == ["Search", 2990]
    assert "| Search | 2,990 |" in out["answer"]


def test_numbers_inside_text_values_are_supported():
    from retail_agent.agent.faithfulness import results_text, unsupported_figures
    q = {"status": "ok", "columns": ["name", "revenue"], "rows": [["AIR JORDAN SHORTS 465071-100", 4515.0]]}
    assert unsupported_figures("AIR JORDAN SHORTS 465071-100 made $4,515.00.", results_text([q])) == []
    assert unsupported_figures("It made $9,999.", results_text([q])) == ["$9,999"]
