"""Streamlit UI smoke tests (no Groq key, no browser).

Most tests use the scripted chat model from fake_llm.py with planner=llm; the
scripted-planner tests use planner.ScriptedPlanner, the app's no-LLM mode.
"""

import pytest
from streamlit.testing.v1 import AppTest

import agent
import cases
from fake_llm import ScriptedLLM, ai, call

PROPOSAL = {"subject_type": "provider", "subject_id": "P012", "risk_level": "High",
            "summary": "Provider P012 shows risk indicators.", "evidence": ["X00007 R04"],
            "rules_triggered": ["R04"], "action": "review_queue"}


@pytest.fixture
def app(app_env, monkeypatch):
    def start(script=None, tab="inv", planner="llm"):
        if script is not None:
            monkeypatch.setattr(agent, "get_llm", lambda: ScriptedLLM(script=script, calls=[]))
        at = AppTest.from_file("../app.py", default_timeout=60)
        at.query_params["thread"] = "ui-test"
        at.query_params["tab"] = tab
        at.query_params["planner"] = planner
        at.run()
        assert not at.exception, at.exception
        return at
    yield start
    # build_graph is cached per process; clear it so each test gets its own model
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()


def html(at) -> str:
    return " ".join(m.value for m in at.markdown)


def click(at, label):
    at.button[[b.label for b in at.button].index(label)].click().run()
    assert not at.exception, at.exception


def test_dashboard_shows_kpis_bars_and_providers(app):
    at = app(tab="dash")
    page = html(at)
    assert "flagged (Medium and above)" in page and "3,030" in page
    assert "Pending claims by age" in page and "0-30" in page
    assert "Rule hits" in page and "R01" in page
    assert "Providers by flagged claims" in page and "P034" in page


def test_investigate_button_opens_provider(app):
    at = app(tab="dash")
    at.button(key="inv_P024").click().run()
    assert not at.exception, at.exception
    assert at.query_params["tab"] == ["inv"] or at.query_params["tab"] == "inv"
    assert at.selectbox[0].value == "P024"
    assert any(b.label == "Start investigation" for b in at.button)


def test_scripted_planner_investigation_reaches_gate_and_saves(app):
    at = app(tab="inv", planner="scripted")
    at.selectbox[0].select("P034").run()
    click(at, "Start investigation")
    page = html(at)
    assert "Approval gate" in page and "P034" in page
    for t in ("get_claims_inventory", "run_fraud_rules", "explain_claim_risk", "search_knowledge"):
        assert t in page
    assert cases.list_cases() == []
    click(at, "Approve")
    saved = cases.list_cases()
    assert len(saved) == 1 and saved[0]["package"]["subject_id"] == "P034"
    assert saved[0]["case_id"] in html(at)
    click(at, "Cases (1)")
    assert saved[0]["case_id"] in html(at)


def test_scripted_planner_answers_question(app):
    at = app(tab="inv", planner="scripted")
    at.button(key="chip2").click().run()  # How long do payers take to adjudicate claims?
    page = html(at)
    assert "turnaround" in page and "tool calls this question: 1 of 10" in page


def test_llm_planner_without_key_explains(app):
    import streamlit as st
    st.cache_resource.clear()
    at = app(tab="inv", planner="llm")
    assert "GROQ_API_KEY" in html(at)
    assert [b for b in at.button if b.label == "Start investigation"][0].disabled


def test_aging_question_shows_answer_and_trace(app):
    at = app([ai(call("get_aging_analysis", {"basis": "open"})),
              ai(content="Most pending claims are under 60 days old.")])
    at.text_input[0].input("How old are pending claims?")
    at.button(key="FormSubmitter:ask-Send").click().run()
    assert not at.exception, at.exception
    page = html(at)
    assert "Most pending claims are under 60 days old." in page
    assert "get_aging_analysis" in page and "0-30:" in page
    assert "tool calls this question: 1 of 10" in page


def test_gate_then_approve_saves_case(app):
    at = app([ai(call("get_risk_summary", {}, id="a")),
              ai(call("propose_case_action", PROPOSAL, id="p")),
              ai(content="Case saved.")])
    at.button(key="chip5").click().run()
    assert "Approval gate" in html(at)
    assert cases.list_cases() == []
    click(at, "Approve")
    saved = cases.list_cases()
    assert len(saved) == 1 and saved[0]["package"]["subject_id"] == "P012"
    assert "Case saved." in html(at) and saved[0]["case_id"] in html(at)


def test_reject_needs_reason(app):
    at = app([ai(call("propose_case_action", PROPOSAL, id="p")), ai(content="Rejected.")])
    at.button(key="chip5").click().run()
    click(at, "Reject")
    assert any("reason" in e.value for e in at.error)
    at.text_input[[t.label for t in at.text_input].index("Reason (required to reject)")].input("dup resubmission")
    click(at, "Reject")
    assert cases.list_cases() == []
    assert "dup resubmission" in html(at)
