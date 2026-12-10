"""CLI helpers for business users: example questions, help layout."""

from __future__ import annotations

import dataclasses

import pytest
import yaml

from retail_agent import cli
from retail_agent.cli import HELP_SECTIONS, ChatSession, example_questions
from retail_agent.config import get_settings
from tests.conftest import CEO, DENIM


def test_examples_are_worded_for_the_users_brands():
    denim = example_questions(DENIM)
    assert any("Levi's" in q and "Calvin Klein" in q for q in denim)
    ceo = example_questions(CEO)
    assert not any("Levi's" in q for q in ceo)
    assert any("report" in q.lower() for q in ceo)  # shows that reports exist


def test_examples_are_not_evaluation_questions():
    # Same discipline as the golden bucket: a demo question must not be a scored case.
    cases = yaml.safe_load(open("data/eval/cases.yaml", encoding="utf-8"))
    cases = cases["cases"] if isinstance(cases, dict) else cases
    scored = {c["question"].strip().lower() for c in cases}
    for user in (CEO, DENIM):
        assert not scored & {q.lower() for q in example_questions(user)}


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A CLI session whose local state lives in tmp_path (nothing written to var/)."""
    settings = dataclasses.replace(get_settings(), state_dir=tmp_path)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    return ChatSession(DENIM)


def test_help_lists_every_command_exactly_once(session):
    listed = [name for _, names in HELP_SECTIONS for name in names]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(session.commands)


def test_typing_an_example_number_asks_that_question(session, monkeypatch):
    asked = []
    monkeypatch.setattr(session, "chat", asked.append)
    session.handle("2")
    session.handle("42")  # not an example number: sent as typed
    assert asked == [session.examples[1], "42"]



def test_plain_exit_words_leave_the_chat(session, monkeypatch):
    asked = []
    monkeypatch.setattr(session, "chat", asked.append)
    for word in ("exit", "Quit", "bye!"):
        with pytest.raises(EOFError):
            session.handle(word)
    session.handle("exit rate by country")  # a real question that starts with the word
    assert asked == ["exit rate by country"]


def test_switching_user_shows_the_welcome_and_their_examples(session, capsys):
    session.cmd_user(["outdoor_mgr"])
    out = capsys.readouterr().out
    assert "Signed in as" in out and "Outdoor Brand Manager" in out
    assert "Compare Columbia and Carhartt" in out and "Levi's" not in out
