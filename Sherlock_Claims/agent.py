"""LangGraph agent for Sherlock-Claims.

Graph:

    START -> agent --(tool calls)--> tools --(propose_case_action?)--> approval -> agent
               |                       \\------------------------------------------> agent
               \\--(no tool calls)--> END

- agent    : the LLM (Groq by default) with the tools bound.
- tools    : runs read-only tools, counts calls, enforces MAX_TOOL_CALLS.
- approval : the single human gate. Builds the case package, calls
             langgraph interrupt(), and after the analyst's decision saves the
             case or records the rejection (cases.py).

State is checkpointed (SQLite by default), so a pending approval survives a
restart. Resume with Command(resume={"decision": "approve" | "edit" | "reject", ...}).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

import cases
import config
from prompts import LIMIT_REACHED, SYSTEM_PROMPT
from tools import ALL_TOOLS, PROPOSE_TOOL, READ_ONLY_TOOLS


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls_used: int
    case_result: dict | None


def get_llm() -> BaseChatModel:
    """Groq chat model from .env (GROQ_API_KEY, GROQ_MODEL)."""
    import os

    from langchain_groq import ChatGroq

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGroq(model=config.groq_model(), temperature=0)


def _last_ai(state: AgentState) -> AIMessage | None:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage):
            return m
    return None


def _answered_ids(state: AgentState) -> set[str]:
    return {m.tool_call_id for m in state.get("messages", []) if isinstance(m, ToolMessage)}


def tool_log(state: AgentState) -> list[dict]:
    """Audit trail: every tool call with its arguments and (truncated) result."""
    results = {m.tool_call_id: m.content for m in state.get("messages", [])
               if isinstance(m, ToolMessage)}
    log = []
    for m in state.get("messages", []):
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                log.append({"tool": tc["name"], "args": tc["args"],
                            "result": str(results.get(tc["id"], ""))[:4000]})
    return log


def build_graph(llm: BaseChatModel | None = None, checkpointer: Any = None):
    """Compile the agent graph. Pass a fake llm and an InMemorySaver in tests."""
    llm = llm or get_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState) -> dict:
        msgs = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        if state.get("tool_calls_used", 0) >= config.MAX_TOOL_CALLS:
            reply = llm.invoke(msgs + [SystemMessage(LIMIT_REACHED)])
            if isinstance(reply, AIMessage) and reply.tool_calls:  # model ignored the limit
                reply = AIMessage(content=reply.content or LIMIT_REACHED)
        else:
            reply = llm_with_tools.invoke(msgs)
        return {"messages": [reply]}

    def tools_node(state: AgentState) -> dict:
        ai = _last_ai(state)
        used = state.get("tool_calls_used", 0)
        out = []
        for tc in ai.tool_calls:
            if tc["name"] == PROPOSE_TOOL:
                continue  # handled by the approval node
            if used >= config.MAX_TOOL_CALLS:
                content = json.dumps({"error": LIMIT_REACHED})
            elif tc["name"] not in READ_ONLY_TOOLS:
                content = json.dumps({"error": f"Unknown tool {tc['name']}"})
            else:
                used += 1
                try:
                    content = READ_ONLY_TOOLS[tc["name"]].invoke(tc["args"])
                except Exception as e:  # e.g. argument validation; let the model retry
                    content = json.dumps({"error": f"{type(e).__name__}: {e}"})
            out.append(ToolMessage(content=content, tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": out, "tool_calls_used": used}

    def approval_node(state: AgentState) -> dict:
        ai = _last_ai(state)
        done = _answered_ids(state)
        calls = [tc for tc in ai.tool_calls if tc["name"] == PROPOSE_TOOL and tc["id"] not in done]
        out, result = [], state.get("case_result")
        for i, tc in enumerate(calls):
            if i > 0 or state.get("case_result"):
                out.append(ToolMessage(json.dumps({"error": "Only one case can be proposed per run."}),
                                       tool_call_id=tc["id"], name=PROPOSE_TOOL))
                continue
            package = {**tc["args"], "tool_calls_used": state.get("tool_calls_used", 0)}
            # The run stops here and waits for the analyst. On resume, interrupt()
            # returns the decision. Code above this line runs again on resume, so
            # it must stay side-effect free.
            decision = interrupt({"type": "case_approval", "package": package})
            try:
                result = cases.apply_decision(package, decision, tool_log(state))
            except ValueError as e:
                result = {"saved": False, "error": str(e)}
            out.append(ToolMessage(json.dumps(result), tool_call_id=tc["id"], name=PROPOSE_TOOL))
        return {"messages": out, "case_result": result,
                "tool_calls_used": state.get("tool_calls_used", 0) + len(calls)}

    def after_agent(state: AgentState) -> str:
        ai = _last_ai(state)
        return "tools" if ai is not None and ai.tool_calls else END

    def after_tools(state: AgentState) -> str:
        ai = _last_ai(state)
        return "approval" if any(tc["name"] == PROPOSE_TOOL for tc in ai.tool_calls) else "agent"

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("approval", approval_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", END: END})
    g.add_conditional_edges("tools", after_tools, {"approval": "approval", "agent": "agent"})
    g.add_edge("approval", "agent")
    return g.compile(checkpointer=checkpointer if checkpointer is not None else sqlite_checkpointer())


def sqlite_checkpointer():
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = config.checkpoint_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


# ---------------------------------------------------------------------------
# Small driver API, shared by chat.py and (later) the Streamlit app.
# ---------------------------------------------------------------------------
def _outcome(graph, thread_id: str) -> dict:
    cfg = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(cfg)
    pending = [i.value for i in snap.interrupts] if snap.interrupts else []
    msgs = snap.values.get("messages", [])
    answer = ""
    if not pending and msgs and isinstance(msgs[-1], AIMessage):
        answer = msgs[-1].content if isinstance(msgs[-1].content, str) else str(msgs[-1].content)
    return {"thread_id": thread_id, "answer": answer,
            "pending_approval": pending[0] if pending else None,
            "case_result": snap.values.get("case_result"),
            "tool_calls_used": snap.values.get("tool_calls_used", 0)}


def ask(graph, thread_id: str, text: str) -> dict:
    """Send one user message. A new request in a thread gets a fresh tool budget."""
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    graph.invoke({"messages": [("user", text)], "tool_calls_used": 0, "case_result": None}, cfg)
    return _outcome(graph, thread_id)


def resume(graph, thread_id: str, decision: dict) -> dict:
    """Resume a run paused at the approval gate with the analyst's decision.

    decision examples:
        {"decision": "approve"}
        {"decision": "edit", "edits": {"summary": "...", "action": "review_queue"}}
        {"decision": "reject", "reason": "Known resubmission after denial"}
    """
    from langgraph.types import Command

    cases.validate_decision(decision)
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    graph.invoke(Command(resume=decision), cfg)
    return _outcome(graph, thread_id)
