"""Streamlit UI, laid out like the "Claims Fraud Agent: working prototype" page.

    streamlit run app.py

Three tabs (kept in the URL as ?tab=dash|inv|cases, so a reload stays put):

- Dashboard: KPIs, pending claims by age, rule hits, providers by flagged claims, each
  with an Investigate button that opens the Investigate tab on that provider.
- Investigate: pick a provider and start an investigation. The agent's tool calls show
  live in the trace, the run stops at the one approval gate, and the analyst approves,
  edits or rejects. A chat box beside it takes free questions.
- Cases: every saved case and every rejection, newest first.

Planner: "Groq LLM" uses the real model (needs GROQ_API_KEY); "Scripted (no LLM)" uses
planner.ScriptedPlanner, so every run is repeatable and needs no key. Both drive the same
LangGraph agent, tools, 10-call limit and approval gate. The conversation id is kept in
the URL (?thread=...), so a pending approval survives a reload or restart.
"""

from __future__ import annotations

import html
import json
import os
import uuid

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

import agent
import cases
import config
import dashboard
import database
import fraud_scoring
import planner
import ui

st.set_page_config(page_title="Sherlock-Claims: claims fraud agent", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

TABS = {"dash": "Dashboard", "inv": "Investigate", "cases": "Cases"}
PLANNERS = {"scripted": "Scripted (no LLM)", "llm": "Groq LLM"}
qp = st.query_params


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------
@st.cache_resource
def get_graph(mode: str):
    return agent.build_graph(llm=planner.ScriptedPlanner() if mode == "scripted" else None)


@st.cache_data(ttl=30, show_spinner="Scoring claims...")
def get_overview(db: str, mtime: float) -> dict:  # mtime: recompute after a new load
    return dashboard.overview(db)


def cfg(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}, "recursion_limit": 50}


def go(tab: str, **params) -> None:
    qp["tab"] = tab
    for k, v in params.items():
        qp[k] = v
    st.rerun()


if "thread" not in qp:
    qp["thread"] = uuid.uuid4().hex[:8]
if "planner" not in qp:
    qp["planner"] = "llm" if os.getenv("GROQ_API_KEY") else "scripted"
tab = qp.get("tab", "dash") if qp.get("tab") in TABS else "dash"
mode = qp.get("planner") if qp.get("planner") in PLANNERS else "scripted"
tid = qp["thread"]

st.markdown('<h1 class="sc-h1">Sherlock-Claims: claims fraud agent</h1>'
            '<p class="sc-sub">Claims analytics, rule-based risk scoring, and one human approval gate '
            'at the end of each investigation.</p>'
            '<div class="sc-ban">Data is synthetic or public (SynPUF, Synthea), and some fields are synthesized. '
            'Scores are risk indicators for review, never fraud determinations.</div>',
            unsafe_allow_html=True)

db = config.db_path()
problem = database.claims_problem(db)
ov = None
if not problem:
    try:
        ov = get_overview(str(db), db.stat().st_mtime)
    except Exception as e:  # show the real cause, not a generic "no data" message
        problem = f"Loading the dashboard failed: {type(e).__name__}: {e}"
if problem:
    st.markdown(f'<div class="sc-err"><b>Can\'t show claims.</b> {html.escape(problem)}<br><br>'
                'To fix it, either:<br>'
                '&bull; use your own star-schema DuckDB (fact_claim + fact_claim_line): '
                '<code>python use_own_db.py path/to/claims.duckdb</code>, or<br>'
                '&bull; load the demo data: <code>python demo_data.py</code> then '
                '<code>python data_loader.py data/synthetic/demo_claims.csv</code>.<br>'
                'Then reload this page.</div>', unsafe_allow_html=True)
    st.stop()

# Graph for this planner. If the LLM can't start (no key), read state with the scripted
# graph (same checkpoint store) and block new runs until the analyst switches planner.
graph_error = None
try:
    graph = get_graph(mode)
except RuntimeError as e:
    graph_error, graph = str(e), get_graph("scripted")

snap = graph.get_state(cfg(tid))
messages = snap.values.get("messages", []) if snap.values else []
pending = snap.interrupts[0].value if snap.interrupts else None
calls_used = snap.values.get("tool_calls_used", 0) if snap.values else 0


def case_entries() -> list[dict]:
    saved = cases.list_cases()
    log = config.cases_dir() / "decisions.jsonl"
    rejected = []
    if log.exists():
        rejected = [r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())
                    if r.get("decision") == "reject"]
    return sorted(saved + rejected,
                  key=lambda c: (c.get("decision", {}) if "package" in c else c).get("decided_at", ""),
                  reverse=True)


entries = case_entries()

# nav
labels = {**TABS, "inv": "Investigate" + (" (gate open)" if pending else ""),
          "cases": f"Cases ({len(entries)})"}
nav = st.columns([1, 1.5 if pending else 1, 1, 4])
for i, (k, label) in enumerate(labels.items()):
    if nav[i].button(label, key=f"nav_{k}", type="primary" if k == tab else "secondary",
                     use_container_width=True):
        go(k)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def show_dashboard() -> None:
    st.markdown(ui.kpis([(f"{ov['claims']:,}", "claims"), (ui.usd(ov["billed"]), "billed"),
                         (f"{ov['pending']:,}", f"pending (as of {ov['as_of']})"),
                         (f"{ov['flagged']:,}", "flagged (Medium and above)")]),
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown('<h2 class="sc-h2">Pending claims by age (days)</h2>'
                    + ui.bars(ov["pending_buckets"])
                    + '<div class="sc-mu">Days from submission to the data\'s as-of date.</div>',
                    unsafe_allow_html=True)
    with c2, st.container(border=True):
        legend = " · ".join(f"{r['rule_id']} {r['name']}" for r in ov["rule_hits"])
        st.markdown('<h2 class="sc-h2">Rule hits</h2>'
                    + ui.bars([(r["rule_id"], r["claims"]) for r in ov["rule_hits"]])
                    + f'<div class="sc-mu">{ui.esc(legend)}. Not built yet: '
                      f'{ui.esc(", ".join(ov["rules_not_built"]))}.</div>',
                    unsafe_allow_html=True)

    with st.container(border=True):
        provs = ov["providers"]
        n_flagged = sum(1 for p in provs if p["flagged"])
        st.markdown(f'<h2 class="sc-h2">Providers by flagged claims</h2>'
                    f'<div class="sc-mu">{n_flagged} of {len(provs)} providers have flagged claims.</div>',
                    unsafe_allow_html=True)
        show_all = st.toggle("Show all providers", value=False)
        rows = provs if show_all else provs[:15]
        widths = [1.4, 1, 1.2, 1, 1.2, 1.2]
        head = st.columns(widths)
        for col, h in zip(head, ["Provider", "Claims", "Billed", "Flagged", "Highest level", ""]):
            col.markdown(f'<div class="sc-th">{h}</div>', unsafe_allow_html=True)
        for p in rows:
            c = st.columns(widths, vertical_alignment="center")
            c[0].markdown(f'<div class="sc-td"><b>{ui.esc(p["provider_id"])}</b></div>', unsafe_allow_html=True)
            c[1].markdown(f'<div class="sc-td">{p["claims"]:,}</div>', unsafe_allow_html=True)
            c[2].markdown(f'<div class="sc-td">{ui.usd(p["billed"])}</div>', unsafe_allow_html=True)
            c[3].markdown(f'<div class="sc-td">{p["flagged"]}</div>', unsafe_allow_html=True)
            c[4].markdown(f'<div class="sc-td">{ui.level_pill(p["level"])}</div>', unsafe_allow_html=True)
            if c[5].button("Investigate", key=f"inv_{p['provider_id']}"):
                go("inv", provider=p["provider_id"])


# ---------------------------------------------------------------------------
# Investigate
# ---------------------------------------------------------------------------
def gate_table(pkg: dict) -> str:
    try:
        if pkg.get("subject_type") == "provider":
            rows = fraud_scoring.run_fraud_rules(provider_id=pkg["subject_id"], top_n=8)["top_claims"]
        else:
            e = fraud_scoring.explain_claim_risk(claim_id=pkg["subject_id"])
            rows = [e] if e.get("risk_score") else []
    except Exception:
        rows = []
    return ui.claims_table(rows)


def show_investigate() -> None:
    busy = bool(pending) or bool(graph_error)
    provs = [p["provider_id"] for p in ov["providers"]]
    flagged = {p["provider_id"]: p for p in ov["providers"]}
    want = qp.get("provider")
    sel_index = provs.index(want) if want in provs else 0

    with st.container(border=True):
        st.markdown('<h2 class="sc-h2">Investigation</h2><div class="sc-mu">The agent chooses its next '
                    'check from what each step returns, then stops at one approval gate. Steps before the '
                    'gate are read-only.</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([2, 1.2, 1.6], vertical_alignment="bottom")
        pid = c1.selectbox(
            "Provider", provs, index=sel_index, key=f"prov_{want}",
            format_func=lambda x: f"{x} · {flagged[x]['flagged']} flagged · {flagged[x]['level']}")
        start = c2.button("Start investigation", type="primary", disabled=busy, use_container_width=True)
        new_mode = c3.radio("Planner", list(PLANNERS), index=list(PLANNERS).index(mode), horizontal=True,
                            format_func=PLANNERS.get, disabled=bool(pending),
                            key=f"planner_{mode}")
        if new_mode != mode:
            go("inv", planner=new_mode)
        if graph_error:
            st.markdown(f'<div class="sc-err">{ui.esc(graph_error)} Switch the planner to '
                        f'"Scripted (no LLM)" to test without a key.</div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 1], gap="medium")
    with left, st.container(border=True):
        st.markdown('<h2 class="sc-h2">Agent trace: tool calls</h2>', unsafe_allow_html=True)
        count_ph = st.empty()
        trace_ph = st.container(height=430, border=False).empty()

    def render_trace(msgs, pend, used):
        count_ph.markdown(f'<div class="sc-mu">tool calls this question: {used} of {config.MAX_TOOL_CALLS}'
                          f' · planner: {PLANNERS[mode]}</div>', unsafe_allow_html=True)
        trace_ph.markdown("".join(ui.trace_steps(msgs, pend)) or
                          '<div class="sc-empty">Start an investigation or ask a question. Each tool call '
                          'shows here with the part of the app that handled it.</div>',
                          unsafe_allow_html=True)

    render_trace(messages, pending, calls_used)

    def run(payload, thread=None) -> None:
        """Run the graph, refreshing the trace after every step."""
        for state in graph.stream(payload, cfg(thread or tid), stream_mode="values"):
            render_trace(state.get("messages", []), None, state.get("tool_calls_used", 0))
        st.rerun()

    def ask(text: str, thread=None) -> None:
        run({"messages": [HumanMessage(text)], "tool_calls_used": 0, "case_result": None}, thread)

    if start and not busy:
        new_tid = uuid.uuid4().hex[:8]  # each investigation starts a fresh conversation
        qp["thread"], qp["provider"] = new_tid, pid
        ask(f"Investigate provider {pid} and propose a case only if the risk indicators justify one.",
            new_tid)

    with right, st.container(border=True):
        st.markdown('<h2 class="sc-h2">Chat with the agent</h2>', unsafe_allow_html=True)
        with st.container(height=300, border=False):
            hist = ui.chat_history(messages)
            if not hist:
                st.markdown('<div class="sc-m a">Ask about pending and aging claims, trends, risk by '
                            'provider or the fraud rules. I stop at one approval gate before anything '
                            'is saved.</div>', unsafe_allow_html=True)
            for role, text in hist:
                st.markdown(f'<div class="sc-m {role}">{ui.esc(text)}</div>', unsafe_allow_html=True)

        chip_cols = st.columns(2)
        chosen = None
        for i, sug in enumerate(ui.SUGGESTIONS):
            if chip_cols[i % 2].button(sug, key=f"chip{i}", disabled=busy, use_container_width=True):
                chosen = sug
        with st.form("ask", clear_on_submit=True, border=False):
            f1, f2 = st.columns([4, 1.3])
            q = f1.text_input("Question", label_visibility="collapsed", disabled=busy,
                              placeholder="Ask a question, for example: How old are our pending claims by payer?")
            sent = f2.form_submit_button("Send", type="primary", disabled=busy)
        question = chosen or (q.strip() if sent and q else None)
        if question and not busy:
            ask(question)
        if st.button("New conversation", disabled=bool(pending)):
            go("inv", thread=uuid.uuid4().hex[:8])

    if pending:
        pkg = pending["package"]
        with st.container(border=True):
            st.markdown(
                f'<div class="sc-gate"><h2 class="sc-h2">Approval gate: the only human step</h2>'
                f'<div class="sc-mu">Review the final package. Nothing has been saved yet.</div>'
                f'<div style="margin:8px 0">{ui.level_pill(pkg.get("risk_level"))} '
                f'<span class="sc-mu">{ui.esc(pkg.get("subject_type"))} {ui.esc(pkg.get("subject_id"))} · '
                f'{pkg.get("tool_calls_used", 0)} tool calls · rules '
                f'{ui.esc(", ".join(pkg.get("rules_triggered", [])) or "none")}</span></div>'
                f'{gate_table(pkg)}'
                f'<div class="sc-mu" style="margin-top:6px">Evidence: '
                f'{ui.esc(" · ".join(pkg.get("evidence", [])))}</div></div>',
                unsafe_allow_html=True)
            actions = ["case_note", "review_queue"]
            act = st.selectbox("Proposed action", actions,
                               index=actions.index(pkg.get("action", "case_note")),
                               format_func=lambda a: "Case note" if a == "case_note" else "Review queue entry")
            summary = st.text_area("Case summary (editable)", value=pkg.get("summary", ""), height=110)
            reason = st.text_input("Reason (required to reject)", placeholder="Why is this being rejected?")
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Approve", type="primary", use_container_width=True):
                edits = {k: v for k, v in (("summary", summary), ("action", act)) if v != pkg.get(k)}
                run(Command(resume={"decision": "edit", "edits": edits} if edits else {"decision": "approve"}))
            if b2.button("Reject", use_container_width=True):
                if not reason.strip():
                    st.error("Enter a reason to reject.")
                else:
                    run(Command(resume={"decision": "reject", "reason": reason.strip()}))
    elif snap.values.get("case_result") if snap.values else None:
        res = snap.values["case_result"]
        msg = (f"<b>Approved.</b> Saved as {ui.esc(res.get('case_id'))}." if res.get("saved") else
               f"<b>Rejected.</b> Nothing saved to the case file; the reason is recorded: "
               f"{ui.esc(res.get('reason'))}")
        st.markdown(f'<div class="sc-gate">{msg} See the Cases tab.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def show_cases() -> None:
    with st.container(border=True):
        st.markdown('<h2 class="sc-h2">Cases</h2><div class="sc-mu">Every case is written to output/cases/ '
                    'only after the analyst decides at the gate. Rejections are recorded in '
                    'decisions.jsonl and nothing else is written.</div>', unsafe_allow_html=True)
    if not entries:
        st.markdown('<div class="sc-card sc-mu">No cases yet. Run an investigation and decide at the '
                    'gate.</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<div class="sc-card">{ui.case_line(c)}</div>' for c in entries[:50]),
                unsafe_allow_html=True)


{"dash": show_dashboard, "inv": show_investigate, "cases": show_cases}[tab]()
