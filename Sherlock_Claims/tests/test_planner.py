"""The scripted planner drives the real agent graph without an LLM."""

from langgraph.checkpoint.memory import InMemorySaver

import agent
import dashboard
from planner import ScriptedPlanner, pick_tool


def graph():
    return agent.build_graph(llm=ScriptedPlanner(), checkpointer=InMemorySaver())


def test_investigation_pauses_with_grounded_package(app_env):
    g = graph()
    out = agent.ask(g, "t1", "Investigate the provider with the most flagged claims")
    pkg = out["pending_approval"]["package"]
    top = dashboard.overview()["providers"][0]
    assert pkg["subject_id"] == top["provider_id"]
    assert pkg["risk_level"] == top["level"]
    assert "not a fraud determination" in pkg["summary"]
    out = agent.resume(g, "t1", {"decision": "reject", "reason": "known resubmission"})
    assert "nothing was written" in out["answer"]


def test_clean_provider_gets_no_case(app_env):
    clean = [p for p in dashboard.overview()["providers"] if not p["flagged"]][0]["provider_id"]
    out = agent.ask(graph(), "t2", f"Investigate provider {clean}")
    assert out["pending_approval"] is None and "No case is proposed" in out["answer"]


def test_unknown_provider(app_env):
    out = agent.ask(graph(), "t3", "Investigate provider NOPE1")
    assert "no claims" in out["answer"]


def test_keyword_routing():
    assert pick_tool("How old are pending claims by payer?")[:2] == (
        "get_aging_analysis", {"basis": "open", "group_by": "payer"})
    assert pick_tool("How long do payers take?")[1]["basis"] == "turnaround"
    assert pick_tool("What do the fraud rules mean?")[0] == "search_knowledge"
