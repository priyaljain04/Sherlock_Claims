"""Rendering helpers for the Streamlit app (app.py). Pure functions, so they are testable.

Look follows the "Claims Fraud Agent: working prototype" page: teal tool colour, KPI tiles,
bar charts, amber approval gate, level pills, a trace of tool calls grouped by server.
"""

from __future__ import annotations

import html
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# The demo groups tools under four servers. Here they are modules, not MCP servers,
# but the grouping is kept as a label.
SERVER = {
    "profile_dataset": "analytics", "get_claims_inventory": "analytics",
    "get_pending_claims": "analytics", "get_aging_analysis": "analytics", "get_trends": "analytics",
    "run_fraud_rules": "fraud", "get_risk_summary": "fraud", "explain_claim_risk": "fraud",
    "search_knowledge": "knowledge", "propose_case_action": "cases", "generate_report": "cases",
}

SUGGESTIONS = [
    "How many claims are pending, and how old are they?",
    "Show pending claim aging by payer",
    "How long do payers take to adjudicate claims?",
    "Which providers have the most risk flags?",
    "What do the fraud rules mean?",
    "Investigate the provider with the most flagged claims",
]

CSS = """
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{--bg:#f3f6f6;--sf:#fff;--ink:#14211f;--mu:#5b6b69;--ln:#c5d0ce;--tool:#0f7c74;--tb:#e3f3f1;
--am:#b26a00;--ab:#fcefd8;--rd:#b3261e;--rb:#fbe6e4;--gn:#1e7a3c;--gb:#e2f3e7;
--d:"Bricolage Grotesque",system-ui,sans-serif;--b:"IBM Plex Sans",Arial,sans-serif;--m:"IBM Plex Mono",Menlo,monospace}
.stApp{background:var(--bg)}
.stApp, .stApp p, .stApp li, .stApp label{font-family:var(--b);color:var(--ink)}
.block-container{max-width:1100px;padding-top:1.2rem}
h1.sc-h1{font:700 24px/1.2 var(--d);margin:0;color:var(--ink)}
h2.sc-h2{font:600 18px var(--d);margin:0 0 6px;color:var(--ink)}
.sc-sub{color:var(--mu);margin:2px 0 10px}
.sc-ban{background:var(--ab);border:1px solid var(--am);border-radius:10px;padding:8px 12px;font-size:13px;margin-bottom:12px;color:var(--ink)}
.sc-err{background:var(--rb);border:1px solid var(--rd);border-radius:10px;padding:8px 12px;font-size:13px;margin-bottom:12px}
.sc-m{border-radius:12px;padding:8px 12px;margin:6px 0;max-width:94%;font-size:14px;line-height:1.5}
.sc-m.u{background:var(--tool);color:#fff;margin-left:auto}
.sc-m.a{background:var(--tb)}
.sc-st{border-left:4px solid var(--tool);background:var(--tb);border-radius:8px;padding:8px 12px;margin:8px 0;font-size:13px}
.sc-st.hold{border-left-color:var(--am);background:var(--ab)}
.sc-st .t{font:600 13px var(--m);word-break:break-word}
.sc-st .w2{color:var(--mu);font-size:12px}
.sc-sv{font:600 11px var(--m);padding:2px 8px;border-radius:99px;background:#cfeae6;color:var(--tool);margin-right:6px}
.sc-sv.cases{background:var(--ab);color:var(--am)}
.sc-lv{font:600 12px var(--m);padding:2px 8px;border-radius:99px;background:var(--gb);color:var(--gn)}
.sc-lv.Medium{background:var(--ab);color:var(--am)}
.sc-lv.High,.sc-lv.Critical{background:var(--rb);color:var(--rd)}
.sc-gate{background:var(--ab);border:2px dashed var(--am);border-radius:12px;padding:10px 12px;margin:6px 0}
.sc-mu{color:var(--mu);font-size:13px}
.sc-empty{color:var(--mu);font-size:13px;padding:8px}
.sc-cs{border-top:1px solid var(--ln);padding:8px 0;font-size:13px}
.sc-tbl{border-collapse:collapse;width:100%;font-size:12px;background:var(--sf)}
.sc-tbl th,.sc-tbl td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--ln);white-space:nowrap}
.sc-tbl th{color:var(--mu)}
div[data-testid="stVerticalBlockBorderWrapper"]{background:var(--sf);border-radius:14px}
.sc-kp{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:4px 0 12px}
.sc-kp div{background:var(--sf);border:1px solid var(--ln);border-radius:12px;padding:10px 12px}
.sc-kp b{display:block;font:700 24px var(--d);color:var(--ink)}.sc-kp span{color:var(--mu);font-size:13px}
.sc-bar{display:flex;align-items:center;gap:8px;margin:5px 0;font-size:13px}
.sc-bar i{display:block;height:14px;border-radius:4px;background:var(--tool);min-width:2px}
.sc-bar span:first-child{width:60px;color:var(--mu)}
.sc-th{color:var(--mu);font-weight:600;font-size:13px;border-bottom:1px solid var(--ln);padding-bottom:4px}
.sc-td{font-size:14px}
.sc-card{background:var(--sf);border:1px solid var(--ln);border-radius:14px;padding:4px 14px;margin-bottom:10px}
.sc-card .sc-cs{border-top:none}
.stButton>button{border-radius:9px;font-weight:600}
.stButton>button p{white-space:normal;font-size:13px}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primaryFormSubmit"]{background:var(--tool);border-color:var(--tool);color:#fff}
.stApp button[kind="primary"] p,.stApp button[kind="primaryFormSubmit"] p{color:#fff}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x))


def level_pill(level: str | None) -> str:
    level = level or "Low"
    return f'<span class="sc-lv {esc(level)}">{esc(level)}</span>'


def usd(x) -> str:
    try:
        return f"${float(x):,.0f}"
    except (TypeError, ValueError):
        return "$0"


def kpis(items: list[tuple[str, str]]) -> str:
    """KPI tiles: (value, label) pairs."""
    return '<div class="sc-kp">' + "".join(f"<div><b>{esc(v)}</b><span>{esc(l)}</span></div>"
                                           for v, l in items) + "</div>"


def bars(items: list[tuple[str, int]]) -> str:
    """Horizontal bars scaled to the largest value: (label, value) pairs."""
    top = max([v for _, v in items] + [1])
    return "".join(f'<div class="sc-bar"><span>{esc(l)}</span><i style="width:{v / top * 60:.1f}%"></i>'
                   f"<span>{v:,}</span></div>" for l, v in items)


def current_turn(messages: list) -> list:
    """Messages since the latest user message (the 'this question' trace)."""
    idx = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return messages[idx + 1:]


def chat_history(messages: list) -> list[tuple[str, str]]:
    """(role, text) pairs for the chat pane: user messages and agent text replies."""
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append(("u", str(m.content)))
        elif isinstance(m, AIMessage) and not m.tool_calls and m.content:
            out.append(("a", m.content if isinstance(m.content, str) else str(m.content)))
    return out


def _args(args: dict) -> str:
    parts = [f"{k}={v}" for k, v in args.items() if v not in (None, "", [], {})]
    s = ", ".join(parts)
    return s if len(s) <= 120 else s[:117] + "..."


def summarize_result(tool: str, content: str) -> str:
    """One readable line per tool result, like the demo's trace."""
    try:
        d = json.loads(content)
    except (TypeError, ValueError):
        return esc(str(content)[:300])
    if not isinstance(d, dict):
        return esc(str(d)[:300])
    if "error" in d:
        return f"Error: {esc(d['error'])}"
    if tool == "get_aging_analysis":
        b = " · ".join(f"{x['bucket']}: {x['claims']}" for x in d.get("buckets", []))
        when = f"as of {d['as_of']}" if d.get("as_of") else "submit to adjudication"
        return esc(f"{d.get('total_claims', 0)} claims ({d.get('basis')}, {when}). {b} · "
                   f"{usd(d.get('total_billed_amount'))} billed · avg {d.get('avg_age_days')} days")
    if tool == "get_claims_inventory":
        t = d.get("totals", {})
        s = f"{t.get('claims', 0)} claims, {usd(t.get('billed_amount'))} billed."
        if d.get("groups"):
            s += " " + " · ".join(f"{g['group']}: {g['claims']}" for g in d["groups"][:6])
        return esc(s)
    if tool == "get_pending_claims":
        return esc(f"{d.get('pending_claims', 0)} pending claims ({usd(d.get('pending_billed_amount'))}), "
                   f"showing the {d.get('shown', 0)} oldest, as of {d.get('as_of')}.")
    if tool == "get_trends":
        ser = d.get("series", [])[-4:]
        return esc(f"{d.get('metric')} per {d.get('period')}: " +
                   " · ".join(f"{p['period']}: {p['value']:,.0f}" for p in ser))
    if tool == "run_fraud_rules":
        r = " · ".join(f"{p['rule_id']}: {p['flagged_claims']}" for p in d.get("per_rule", []))
        lv = ", ".join(f"{k} {v}" for k, v in d.get("levels", {}).items() if v)
        return esc(f"{d.get('flagged_claims', 0)} flagged claims. {r}. Levels: {lv or 'none'}.")
    if tool == "get_risk_summary":
        p = " · ".join(f"{x['provider_id']} {x['flagged_claims']} flagged" for x in d.get("top_providers", [])[:5])
        return esc(f"{d.get('flagged_claims', 0)} flagged claims. Top providers: {p or 'none'}.")
    if tool == "explain_claim_risk":
        if d.get("explanation"):
            return esc(d["explanation"][:400])
        return esc(f"{d.get('provider_id')}: {d.get('flagged_claims', 0)} flagged claims. " +
                   " · ".join(f"{r['rule_id']}: {r['claims']}" for r in d.get("by_rule", [])))
    if tool == "search_knowledge":
        hits = d.get("results", [])
        return "<br>".join(f"<b>{esc(h['source'])}</b>: {esc(h['text'][:160])}..." for h in hits[:3]) \
            or "No matching definition."
    if tool == "profile_dataset":
        s = d.get("summary", {})
        return esc(f"{s.get('claims')} claims, {s.get('members')} members, {s.get('providers')} providers, "
                   f"{s.get('first_service_date')} to {s.get('last_service_date')}. Data as of {d.get('data_as_of')}.")
    if tool == "propose_case_action":
        if d.get("saved"):
            return esc(f"Saved {d.get('case_id')} ({d.get('decision')}).")
        if d.get("decision") == "reject":
            return esc(f"Rejected. Nothing was written. Reason: {d.get('reason')}")
    return esc(json.dumps(d)[:300])


def trace_steps(messages: list, pending: dict | None = None) -> list[str]:
    """HTML cards for each tool call this question, in order."""
    turn = current_turn(messages)
    results = {m.tool_call_id: m.content for m in turn if isinstance(m, ToolMessage)}
    cards = []
    for m in turn:
        if not isinstance(m, AIMessage):
            continue
        why = m.content.strip() if isinstance(m.content, str) else ""
        for tc in m.tool_calls:
            srv = SERVER.get(tc["name"], "tools")
            head = (f'<span class="sc-sv {srv}">{srv}</span>'
                    f'<span class="t">{esc(tc["name"])}({esc(_args(tc["args"]) if tc["name"] != "propose_case_action" else tc["args"].get("subject_type", "") + "=" + str(tc["args"].get("subject_id", "")))})</span>')
            if tc["id"] in results:
                body = f"<div>{summarize_result(tc['name'], results[tc['id']])}</div>"
                cls = "hold" if tc["name"] == "propose_case_action" else ""
            elif tc["name"] == "propose_case_action" and pending:
                body = "<div><b>Paused at the approval gate.</b> Nothing is saved until you decide.</div>"
                cls = "hold"
            else:
                body, cls = '<div class="sc-mu">running...</div>', ""
            why_html = f'<div class="w2">Why: {esc(why[:200])}</div>' if why else ""
            cards.append(f'<div class="sc-st {cls}">{head}{body}{why_html}</div>')
    return cards


def claims_table(rows: list[dict]) -> str:
    if not rows:
        return ""
    head = "<tr><th>Claim</th><th>Member</th><th>Service</th><th>Billed</th><th>Score</th><th>Rules</th></tr>"
    body = "".join(
        f"<tr><td>{esc(r.get('claim_id'))}</td><td>{esc(r.get('member_id'))}</td>"
        f"<td>{esc(r.get('service_date'))}</td><td>{usd(r.get('billed_amount'))}</td>"
        f"<td>{esc(r.get('risk_score'))}</td><td>{esc(r.get('rules'))}</td></tr>" for r in rows)
    return f'<table class="sc-tbl">{head}{body}</table>'


def case_line(c: dict) -> str:
    """One entry of the output/cases list (saved case or rejection record)."""
    if "package" in c:  # saved case file
        p, dec = c["package"], c["decision"]
        label = "Approved (edited)" if dec["decision"] == "edit" else "Approved"
        meta = (f"{p.get('action')} · {p.get('subject_type')} {p.get('subject_id')} · "
                f"{len(c.get('tool_log', []))} tool calls · {dec.get('decided_at')}")
        return (f'<div class="sc-cs"><b>{esc(c["case_id"])}</b> {level_pill(p.get("risk_level"))} '
                f'{label} <span class="sc-mu">{esc(meta)}</span><div>{esc(p.get("summary"))}</div></div>')
    meta = f"{c.get('subject_type')} {c.get('subject_id')} · {c.get('decided_at')} · not written"
    return (f'<div class="sc-cs"><b>Rejected</b> <span class="sc-mu">{esc(meta)}</span>'
            f'<div class="sc-mu">Reason: {esc(c.get("reason"))}</div></div>')
