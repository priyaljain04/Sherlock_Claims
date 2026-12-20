"""Agent graph with a scripted LLM: tool routing, step limit, approval gate."""

import json

import pytest
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import agent
import cases
import config
from fake_llm import ScriptedLLM, ai, call

PROPOSAL = {"subject_type": "claim", "subject_id": "D00000", "risk_level": "High",
            "summary": "Claim D00000 is a copy of an earlier claim.",
            "evidence": ["D00000 R01 duplicate"], "rules_triggered": ["R01"],
            "action": "review_queue"}


def make(script):
    llm = ScriptedLLM(script=script, calls=[])
    return agent.build_graph(llm=llm, checkpointer=InMemorySaver()), llm


def tool_results(graph, thread):
    msgs = graph.get_state({"configurable": {"thread_id": thread}}).values["messages"]
    return [m for m in msgs if isinstance(m, ToolMessage)]


def test_aging_question_calls_get_aging_analysis(app_env):
    g, llm = make([ai(call("get_aging_analysis", {"basis": "open", "group_by": "payer"})),
                   ai(content="Most open claims are 0-30 days old.")])
    out = agent.ask(g, "t1", "How old are our pending claims by payer?")
    assert out["answer"] == "Most open claims are 0-30 days old."
    assert out["pending_approval"] is None and out["tool_calls_used"] == 1
    res = json.loads(tool_results(g, "t1")[0].content)
    assert [b["bucket"] for b in res["buckets"]] == ["0-30", "31-60", "61-90", "90+"]
    assert res["group_by"] == "payer"


def test_tool_error_is_returned_not_raised(app_env):
    g, _ = make([ai(call("get_aging_analysis", {"group_by": "color"})), ai(content="ok")])
    agent.ask(g, "t2", "aging by color")
    assert "error" in json.loads(tool_results(g, "t2")[0].content)


def test_step_limit_stops_tool_calls(app_env):
    many = ai(call("profile_dataset", id="c"))
    g, llm = make([many] * 15 + [ai(content="done")])
    out = agent.ask(g, "t3", "loop forever")
    assert out["tool_calls_used"] == config.MAX_TOOL_CALLS
    assert out["pending_approval"] is None  # run finished instead of looping
    assert len(tool_results(g, "t3")) == config.MAX_TOOL_CALLS


def investigation():
    return [ai(call("get_risk_summary", {"top_n": 3}, id="a")),
            ai(call("explain_claim_risk", {"claim_id": "D00000"}, id="b")),
            ai(call("propose_case_action", PROPOSAL, id="p")),
            ai(content="Case handled.")]


def test_propose_pauses_then_approve_saves_case(app_env):
    g, _ = make(investigation())
    out = agent.ask(g, "t4", "Investigate claim D00000")
    assert out["pending_approval"]["package"]["subject_id"] == "D00000"
    assert cases.list_cases() == []  # nothing saved before the analyst decides

    out = agent.resume(g, "t4", {"decision": "approve", "analyst": "bala"})
    assert out["case_result"]["saved"] is True
    saved = cases.list_cases()
    assert len(saved) == 1
    assert saved[0]["package"]["action"] == "review_queue"
    assert [t["tool"] for t in saved[0]["tool_log"]][:2] == ["get_risk_summary", "explain_claim_risk"]
    assert out["answer"] == "Case handled."


def test_edit_then_approve_saves_edited_version(app_env):
    g, _ = make(investigation())
    agent.ask(g, "t5", "Investigate claim D00000")
    out = agent.resume(g, "t5", {"decision": "edit",
                                 "edits": {"summary": "Edited.", "action": "case_note"}})
    case = cases.list_cases()[0]
    assert case["package"]["summary"] == "Edited." and case["action"] == "case_note"
    assert case["proposed_package"]["summary"] == PROPOSAL["summary"]
    assert out["case_result"]["decision"] == "edit"


def test_reject_saves_nothing_and_records_reason(app_env):
    g, _ = make(investigation())
    agent.ask(g, "t6", "Investigate claim D00000")
    out = agent.resume(g, "t6", {"decision": "reject", "reason": "resubmission"})
    assert out["case_result"] == {"saved": False, "decision": "reject", "reason": "resubmission"}
    assert cases.list_cases() == []
    log = (config.cases_dir() / "decisions.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["reason"] == "resubmission"


def test_reject_needs_reason(app_env):
    g, _ = make(investigation())
    agent.ask(g, "t7", "Investigate claim D00000")
    with pytest.raises(ValueError):
        agent.resume(g, "t7", {"decision": "reject"})
    # still pending, so the analyst can decide properly
    assert agent._outcome(g, "t7")["pending_approval"] is not None


def test_pending_approval_survives_restart_with_sqlite(app_env):
    script = investigation()
    g1 = agent.build_graph(llm=ScriptedLLM(script=script, calls=[]))  # SQLite checkpointer
    agent.ask(g1, "t8", "Investigate claim D00000")
    # a new graph object = app restart; state comes back from SQLite
    g2 = agent.build_graph(llm=ScriptedLLM(script=script[3:], calls=[]))
    assert agent._outcome(g2, "t8")["pending_approval"] is not None
    out = agent.resume(g2, "t8", {"decision": "approve"})
    assert out["case_result"]["saved"] is True


def test_no_groq_key_gives_clear_error(app_env):
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        agent.get_llm()
