"""Business glossary: loading, prompt rendering and consistency with the golden bucket."""

from __future__ import annotations

import dataclasses

import pytest

from retail_agent.config import get_settings
from retail_agent.glossary import Glossary, Term, _main, check, load_glossary
from retail_agent.golden import load_trios
from retail_agent.schema_context import schema_prompt
from tests.conftest import SCHEMA

S = get_settings()
GLOSSARY = load_glossary(S.glossary_file)
TRIOS = {t.id: t.sql for t in load_trios(S.golden_trios_dir)}


def test_glossary_loads_the_definitions_that_caused_drift():
    names = {t.name for t in GLOSSARY.terms}
    # Each of these was defined differently by the planner when its golden trio was hidden.
    assert {"default_period", "year_to_date", "revenue", "return_rate", "repeat_rate",
            "country", "age_band"} <= names
    assert len(names) == len(GLOSSARY.terms)
    assert all(t.definition for t in GLOSSARY.terms)


def test_glossary_agrees_with_every_golden_trio_it_references():
    assert check(GLOSSARY, TRIOS, S.pii_columns) == []
    assert sum(len(t.golden) for t in GLOSSARY.terms) >= 20


def test_check_detects_drift_between_glossary_and_bucket():
    drifted = dict(TRIOS)
    drifted["return_rate_by_category"] = drifted["return_rate_by_category"].replace(
        "oi.status != 'Cancelled'", "TRUE")
    problems = check(GLOSSARY, drifted, S.pii_columns)
    assert problems == ["return_rate: filter not found in golden trio 'return_rate_by_category'"]


def test_check_flags_unknown_trios_and_personal_data():
    g = Glossary((Term("dimensions", "contact", "Customer email.", sql="u.email", golden=("nope",)),))
    problems = check(g, TRIOS, S.pii_columns)
    assert "contact: sql uses personal-data column 'email'" in problems
    assert "contact: unknown golden trio 'nope'" in problems


def test_fragment_matching_ignores_whitespace_and_case():
    g = Glossary((Term("metrics", "revenue", "x", sql="sum( oi.SALE_PRICE )",
                       golden=("monthly_revenue_trend",)),))
    assert check(g, TRIOS, S.pii_columns) == []


def test_prompt_lists_sections_definitions_and_sql():
    text = GLOSSARY.as_prompt()
    assert text.index("Default periods:") < text.index("Metrics:") < text.index("Dimensions:")
    assert "never default to all time" in text.lower()
    assert "WHERE `oi.status != 'Cancelled'`" in text
    assert "age_band (age group" in text
    assert Glossary().as_prompt() == ""


def test_schema_prompt_carries_the_glossary_and_can_run_without_it():
    with_glossary = schema_prompt(SCHEMA, S)
    assert "Business glossary" in with_glossary and "default_period" in with_glossary
    without = schema_prompt(SCHEMA, dataclasses.replace(S, glossary_file=None))
    assert "Business glossary" not in without and "Data notes" in without


@pytest.mark.parametrize("content, error", [
    ("metrics:\n  - name: revenue\n", "needs a name and a definition"),
    ("metrics:\n  - {name: a, definition: x}\n  - {name: a, definition: y}\n", "duplicate"),
    ("kpis:\n  - {name: a, definition: x}\n", "unknown glossary sections"),
])
def test_invalid_glossaries_are_rejected(tmp_path, content, error):
    path = tmp_path / "metrics.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_glossary(path)


def test_missing_glossary_file_is_empty(tmp_path):
    assert load_glossary(tmp_path / "absent.yaml").terms == ()


def test_cli_check_passes(capsys):
    assert _main(["check"]) == 0
    assert "0 problem(s)" in capsys.readouterr().out


def test_planner_rules_cover_corrections_medians_and_value_lists():
    from retail_agent.agent import prompts
    text = prompts.PLANNER_SYSTEM
    assert '"no, the median"' in text                       # a correction, not smalltalk
    assert "APPROX_QUANTILES" in text                       # medians are computable
    assert "Never say a metric cannot be calculated" in text
    assert "Listing actual values in the data" in text      # "which brands do we have" runs a query
    assert "never one row per period" in text
