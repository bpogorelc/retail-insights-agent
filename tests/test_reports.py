"""Saved reports: author-only access, hard delete, and the human confirmation
step that must happen before anything is deleted."""

from __future__ import annotations

import pytest
from langgraph.types import Command

from retail_agent.agent.graph import confirmation_phrase
from retail_agent.agent.models import Plan, ReportRequest
from retail_agent.reports import ReportStore
from tests.test_graph import REVENUE, analysis_plan, make, run


@pytest.fixture
def store(tmp_path):
    return ReportStore(tmp_path / "reports.db")


def _save(store, author="ceo", thread="t1", title="Q3 review", content="Revenue up."):
    return store.save(author_id=author, thread_id=thread, title=title, question=title, content=content)


def report_plan(action, scope="all", search="", ids=(), title=""):
    return Plan(intent="report_action", standalone_question="q",
                report=ReportRequest(action=action, scope=scope, search=search, ids=list(ids), title=title))


def resume(graph, text, thread="t1"):
    return graph.invoke(Command(resume=text), {"configurable": {"thread_id": thread}})


# ---------------------------------------------------------------- store
def test_store_is_author_only(store):
    rid = _save(store, author="ceo")
    assert store.get(rid, author_id="denim_mgr") is None
    assert store.find(author_id="denim_mgr") == []
    assert store.delete([rid], author_id="denim_mgr", thread_id="x") == 0
    assert store.get(rid, author_id="ceo") is not None


def test_store_delete_is_hard_and_audited(store):
    rid = _save(store, content="SECRET-FINDING-123")
    assert store.delete([rid], author_id="ceo", thread_id="t1") == 1
    assert store.get(rid, author_id="ceo") is None
    # secure_delete: the text is gone from the file, not just unlinked
    assert b"SECRET-FINDING-123" not in store.path.read_bytes()
    audit = store.audit(author_id="ceo")
    assert audit[0]["deleted"] == 1 and "SECRET" not in str(audit)


def test_store_find_filters(store):
    a = _save(store, thread="t1", title="Levi's denim deep-dive")
    b = _save(store, thread="t2", title="Outerwear", content="Mentions levi's in passing")
    _save(store, thread="t2", title="Other", content="nothing")
    assert {r.id for r in store.find(author_id="ceo", text="Levi's")} == {a, b}   # case-insensitive
    assert [r.id for r in store.find(author_id="ceo", thread_id="t1")] == [a]
    assert store.find(author_id="ceo", text="100%") == []                         # wildcards escaped


# ---------------------------------------------------------------- graph flow
def test_generated_report_is_saved_and_tagged_with_conversation(store):
    plan = analysis_plan("SELECT revenue")
    plan.response_format = "report"
    g, _, _ = make([plan, "## Executive summary\nRevenue up."], {"revenue": REVENUE}, reports=store)
    out = run(g, "Q3 report please", thread="conv-1")
    [r] = store.find(author_id="ceo")
    assert r.thread_id == "conv-1" and "Executive summary" in r.content
    assert f"Saved as report #{r.id}" in out["answer"]


def test_save_last_answer_on_request(store):
    g, _, _ = make([analysis_plan("SELECT revenue"), "Revenue grew.",
                    report_plan("save", title="Revenue check")], {"revenue": REVENUE}, reports=store)
    run(g, "monthly revenue?")
    out = run(g, "save that")
    [r] = store.find(author_id="ceo")
    assert r.title == "Revenue check" and r.content == "Revenue grew." and r.sql
    assert f"#{r.id}" in out["answer"]


def test_save_with_nothing_to_save(store):
    g, _, _ = make([report_plan("save")], {}, reports=store)
    out = run(g, "save that")
    assert "nothing" in out["answer"].lower() or "no analysis" in out["answer"]
    assert store.find(author_id="ceo") == []


def test_delete_requires_exact_confirmation_and_shows_the_list(store):
    keep = _save(store, title="Columbia outlook")
    gone = [_save(store, title="Levi's Q1"), _save(store, title="Levi's Q2")]
    g, _, _ = make([report_plan("delete", "matching", search="Levi's")], {}, reports=store)
    out = run(g, "delete all reports mentioning Levi's")

    # paused before deleting anything, with the exact list
    request = out["__interrupt__"][0].value
    assert sorted(r["id"] for r in request["reports"]) == sorted(gone)
    assert request["phrase"] == confirmation_phrase(2)
    assert len(store.find(author_id="ceo")) == 3

    out = resume(g, "delete 2")
    assert "Permanently deleted 2 reports" in out["answer"]
    assert [r.id for r in store.find(author_id="ceo")] == [keep]


def test_delete_all_says_when_it_hit_the_batch_limit(store):
    from retail_agent.reports.store import MAX_LIST
    for i in range(MAX_LIST + 2):
        _save(store, title=f"r{i}")
    g, _, _ = make([report_plan("delete", "all")], {}, reports=store)
    run(g, "delete all my reports")
    out = resume(g, confirmation_phrase(MAX_LIST))
    assert f"Permanently deleted {MAX_LIST} reports" in out["answer"]
    assert "ask again" in out["answer"]
    assert len(store.find(author_id="ceo")) == 2


@pytest.mark.parametrize("reply", ["yes", "y", "delete", "delete 3", "", "DELETE ALL"])
def test_anything_but_the_phrase_cancels(store, reply):
    _save(store, title="Levi's Q1")
    _save(store, title="Levi's Q2")
    g, _, _ = make([report_plan("delete", "all")], {}, reports=store)
    run(g, "delete all my reports")
    out = resume(g, reply)
    assert "Cancelled" in out["answer"]
    assert len(store.find(author_id="ceo")) == 2


def test_delete_this_conversation_only(store):
    _save(store, thread="other-conv")
    mine = _save(store, thread="t1")
    g, _, _ = make([report_plan("delete", "conversation")], {}, reports=store)
    out = run(g, "delete the reports we made in this conversation", thread="t1")
    assert [r["id"] for r in out["__interrupt__"][0].value["reports"]] == [mine]


def test_confirmed_ids_are_deleted_not_a_fresh_search(store):
    """A report created between showing the list and confirming must survive."""
    _save(store, title="Levi's Q1")
    g, _, _ = make([report_plan("delete", "matching", search="Levi's")], {}, reports=store)
    run(g, "delete reports mentioning Levi's")
    late = _save(store, title="Levi's Q2 (new)")
    resume(g, "delete 1")
    assert [r.id for r in store.find(author_id="ceo")] == [late]


def test_users_cannot_delete_or_open_others_reports(store):
    other = _save(store, author="ceo", title="Board pack")
    g, _, _ = make([report_plan("delete", "ids", ids=[other]), report_plan("show", ids=[other])],
                   {}, reports=store)
    out = run(g, f"delete report {other}", user="denim_mgr")
    assert "__interrupt__" not in out and "Nothing was deleted" in out["answer"]
    out = run(g, f"open report {other}", user="denim_mgr")
    assert "Board pack" not in out["answer"]
    assert store.get(other, author_id="ceo") is not None


def test_no_matches_means_no_confirmation_step(store):
    g, _, _ = make([report_plan("delete", "matching", search="Acme")], {}, reports=store)
    out = run(g, "delete reports mentioning Acme")
    assert "__interrupt__" not in out and "Nothing was deleted" in out["answer"]


def test_list_reports(store):
    _save(store, title="Q3 review")
    g, _, _ = make([report_plan("list")], {}, reports=store)
    out = run(g, "show my reports")
    assert "Q3 review" in out["answer"]


def test_reports_disabled_without_store():
    g, _, _ = make([report_plan("list")], {})
    assert "not enabled" in run(g, "show my reports")["answer"]
