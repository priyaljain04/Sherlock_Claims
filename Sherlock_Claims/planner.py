"""Scripted planner: a stand-in for the LLM so the app can be tested without a Groq key.

It plugs into the same LangGraph agent (agent.build_graph(llm=ScriptedPlanner())), so the
tools, the 10-call limit, the trace and the approval gate are all the real ones. Only the
"which tool next" decision is rule-based, which makes every run repeatable, like the
working prototype page.

Investigation ("Investigate provider P012", or "...the provider with the most flagged
claims"):

    [get_risk_summary to pick the provider, if none named]
    get_claims_inventory(provider, by status) -> run_fraud_rules(provider)
      no flags -> answer, no case
      flags    -> explain_claim_risk(provider) -> search_knowledge(rules)
                  -> propose_case_action (approval gate) -> answer with the outcome

Other questions: one tool picked by keywords, then a plain answer built from its result.
Every figure in the answers and the case summary comes from a tool result.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

PROVIDER_RE = re.compile(r"\bprovider\s+(?:id\s+)?([A-Za-z0-9][\w-]*)", re.I)
LEVEL_ORDER = ["Low", "Medium", "High", "Critical"]


def _call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": f"sc_{uuid.uuid4().hex[:10]}", "type": "tool_call"}


def _plain(tool: str, content: str) -> str:
    """The trace's one-line summary of a tool result, as plain text."""
    import ui  # local import: ui imports langchain messages only, no cycle with agent

    text = re.sub(r"<br\s*/?>", "\n", ui.summarize_result(tool, content))
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def _usd(x) -> str:
    try:
        return f"${float(x):,.0f}"
    except (TypeError, ValueError):
        return "$0"


def pick_tool(question: str) -> tuple[str, dict, str]:
    """Keyword routing for non-investigation questions: (tool, args, why)."""
    q = question.lower()
    by_payer = "payer" in q
    if re.search(r"adjudicat|turnaround|how long", q):
        return ("get_aging_analysis", {"basis": "turnaround", "group_by": "payer" if by_payer else None},
                "turnaround question, so age paid and denied claims from submit to adjudication")
    if re.search(r"aging|how old|age\b|backlog|pending", q):
        return ("get_aging_analysis", {"basis": "open", "group_by": "payer" if by_payer else None},
                "aging question, so bucket the pending claims by days open")
    if re.search(r"rules? mean|definition|what is|what are|explain", q):
        return ("search_knowledge", {"query": question}, "a definition question, so search the knowledge files")
    if re.search(r"flag|risk|fraud|suspicious", q):
        return ("get_risk_summary", {"top_n": 5}, "a risk question, so get the risk level summary")
    if re.search(r"trend|month|quarter|over time", q):
        return ("get_trends", {"metric": "claims", "period": "month"}, "a trend question, so get claims per month")
    if re.search(r"how many|count|inventory|status|denied|paid|billed", q):
        return ("get_claims_inventory", {"group_by": "status"}, "a volume question, so count claims by status")
    return ("profile_dataset", {}, "no specific match, so describe the loaded data")


class ScriptedPlanner(BaseChatModel):
    """Deterministic chat model that plans tool calls from the conversation so far."""

    @property
    def _llm_type(self) -> str:
        return "scripted-planner"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.plan(messages))])

    # ------------------------------------------------------------------
    def plan(self, messages: list) -> AIMessage:
        idx = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
        if idx < 0:
            return AIMessage(content="Ask a question or start an investigation.")
        question = str(messages[idx].content)
        results = [(m.name, m.content) for m in messages[idx + 1:] if isinstance(m, ToolMessage)]
        if "investigat" in question.lower():
            return self._investigate(question, results)
        return self._answer(question, results)

    def _answer(self, question: str, results: list) -> AIMessage:
        if not results:
            tool, args, why = pick_tool(question)
            return AIMessage(content=why, tool_calls=[_call(tool, {k: v for k, v in args.items() if v})])
        tool, content = results[-1]
        return AIMessage(content=f"{_plain(tool, content)}\n\n(Scripted planner, no LLM: this is the "
                                 f"{tool} result as text.)")

    def _investigate(self, question: str, results: list) -> AIMessage:
        got = {name: json.loads(c) for name, c in results if c and c.startswith("{")}
        m = PROVIDER_RE.search(question)
        pid = m.group(1) if m and m.group(1).lower() not in ("with", "that", "who", "which") else None

        if pid is None:
            if "get_risk_summary" not in got:
                return AIMessage(content="no provider named, so find the provider with the most flagged claims",
                                 tool_calls=[_call("get_risk_summary", {"top_n": 5})])
            top = got["get_risk_summary"].get("top_providers") or []
            if not top:
                return AIMessage(content="No claims are flagged by the rules, so there is no provider "
                                         "to investigate and no case to propose.")
            pid = str(top[0]["provider_id"])

        if "get_claims_inventory" not in got:
            return AIMessage(content="start with the provider profile",
                             tool_calls=[_call("get_claims_inventory",
                                               {"provider_id": pid, "group_by": "status"})])
        inv = got["get_claims_inventory"]
        if inv.get("error") or not (inv.get("totals") or {}).get("claims"):
            return AIMessage(content=f"Provider {pid} has no claims in the loaded data, so there is "
                                     f"nothing to investigate.")

        if "run_fraud_rules" not in got:
            return AIMessage(content="scan all built rules for this provider",
                             tool_calls=[_call("run_fraud_rules", {"provider_id": pid, "top_n": 8})])
        fr = got["run_fraud_rules"]
        hits = sorted([p for p in fr.get("per_rule", []) if p["flagged_claims"]],
                      key=lambda p: -p["flagged_claims"] * p["weight"])
        totals = inv["totals"]
        if not hits:
            return AIMessage(content=f"Provider {pid} has {totals['claims']} claims "
                                     f"({_usd(totals.get('billed_amount'))} billed) and no rule flagged any "
                                     f"of them. No case is proposed, so nothing is saved.")

        if "explain_claim_risk" not in got:
            h = hits[0]
            return AIMessage(content=f"{h['rule_id']} has the largest weighted impact "
                                     f"({h['flagged_claims']} claims x weight {h['weight']}), so get the reasons",
                             tool_calls=[_call("explain_claim_risk", {"provider_id": pid})])

        if "search_knowledge" not in got:
            q = " ".join(f"{h['rule_id']} {h['rule_name'].replace('_', ' ').lower()}" for h in hits[:3])
            return AIMessage(content="confirm the rule definitions before writing findings",
                             tool_calls=[_call("search_knowledge", {"query": q, "top_k": 3})])

        if "propose_case_action" not in got:
            return AIMessage(content="the only action that writes a record, so it needs the analyst",
                             tool_calls=[_call("propose_case_action", self._package(pid, inv, fr, hits))])

        res = got["propose_case_action"]
        if res.get("saved"):
            return AIMessage(content=f"The analyst approved the case. Saved as {res.get('case_id')}.")
        if res.get("decision") == "reject":
            return AIMessage(content=f"The analyst rejected the case, so nothing was written. "
                                     f"Reason recorded: {res.get('reason')}")
        return AIMessage(content=f"The case was not saved: {res.get('error', 'unknown reason')}.")

    @staticmethod
    def _package(pid: str, inv: dict, fr: dict, hits: list) -> dict:
        levels = fr.get("levels", {})
        top = next((lv for lv in reversed(LEVEL_ORDER) if levels.get(lv)), "Low")
        flagged = fr.get("flagged_claims", 0)
        top_claims = fr.get("top_claims", [])
        t = inv["totals"]
        rules = ", ".join(f"{h['rule_id']} ({h['flagged_claims']})" for h in hits)
        summary = (f"Provider {pid} shows risk indicators on {flagged} of {t['claims']} claims. "
                   f"Triggered rules: {rules}. Highest level: {top}. "
                   f"These are indicators for review, not a fraud determination.")
        evidence = [f"{c['claim_id']} score {c['risk_score']} ({c['rules']}) {_usd(c.get('billed_amount'))}"
                    for c in top_claims[:5]]
        return {"subject_type": "provider", "subject_id": pid, "risk_level": top, "summary": summary,
                "evidence": evidence, "rules_triggered": [h["rule_id"] for h in hits],
                "action": "review_queue" if top in ("High", "Critical") else "case_note",
                "open_questions": []}
