"""LangChain tool wrappers the agent can call.

Each wrapper returns a JSON string: aggregates or top-N rows only. Errors are
returned as {"error": ...} so the model can correct its arguments instead of
crashing the run. Database path and folders come from config (.env).

propose_case_action is defined here for its schema only. The agent graph routes
it to the approval node (agent.py), which pauses for the analyst; its body is
never run by the normal tool node.
"""

from __future__ import annotations

import json
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

import analytics
import fraud_scoring
import retrieval

GroupBy = Optional[Literal["status", "payer", "provider", "member", "month", "quarter"]]


def _run(fn, **kwargs) -> str:
    try:
        return json.dumps(fn(**kwargs), default=str)
    except Exception as e:  # surfaced to the model, which can retry
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@tool
def profile_dataset() -> str:
    """Describe the loaded claims data: claim, member, provider and payer counts,
    service date range, status mix, the data's as-of date and the last load."""
    return _run(analytics.profile_dataset)


@tool
def get_claims_inventory(group_by: GroupBy = None, payer_id: Optional[str] = None,
                         provider_id: Optional[str] = None,
                         status: Optional[Literal["paid", "denied", "pending"]] = None,
                         date_from: Optional[str] = None, date_to: Optional[str] = None,
                         top_n: int = 20) -> str:
    """Claim counts, lines, members and billed/allowed/paid amounts, optionally split by
    group_by (status, payer, provider, member, month, quarter) and filtered.
    Dates are service dates as YYYY-MM-DD."""
    return _run(analytics.get_claims_inventory, group_by=group_by, payer_id=payer_id,
                provider_id=provider_id, status=status, date_from=date_from,
                date_to=date_to, top_n=top_n)


@tool
def get_pending_claims(payer_id: Optional[str] = None, provider_id: Optional[str] = None,
                       min_age_days: int = 0, as_of: Optional[str] = None,
                       top_n: int = 20) -> str:
    """Pending (open) claims, oldest first, with their age in days since submission.
    as_of defaults to the latest date in the data."""
    return _run(analytics.get_pending_claims, payer_id=payer_id, provider_id=provider_id,
                min_age_days=min_age_days, as_of=as_of, top_n=top_n)


@tool
def get_aging_analysis(basis: Literal["open", "turnaround"] = "open",
                       as_of: Optional[str] = None, group_by: GroupBy = None,
                       payer_id: Optional[str] = None, provider_id: Optional[str] = None,
                       top_n: int = 5) -> str:
    """Claims aging in buckets 0-30, 31-60, 61-90 and 90+ days (90+ = over 90 days).
    basis="open": pending claims aged from submit_date to as_of (default: latest date
    in the data). basis="turnaround": paid/denied claims, days from submit to
    adjudication. Optional group_by (payer, provider, status, month, quarter, member)
    returns the top_n groups with a count per bucket. Also returns totals, average,
    median and max age, and the oldest claims."""
    return _run(analytics.get_aging_analysis, basis=basis, as_of=as_of, group_by=group_by,
                payer_id=payer_id, provider_id=provider_id, top_n=top_n)


@tool
def get_trends(metric: Literal["claims", "billed_amount", "paid_amount", "denied_claims"] = "claims",
               period: Literal["month", "quarter"] = "month", payer_id: Optional[str] = None,
               provider_id: Optional[str] = None, last_n: int = 12) -> str:
    """A metric per month or quarter of service date, with change and % change versus
    the previous period."""
    return _run(analytics.get_trends, metric=metric, period=period, payer_id=payer_id,
                provider_id=provider_id, last_n=last_n)


@tool
def run_fraud_rules(rule_ids: Optional[list[str]] = None, provider_id: Optional[str] = None,
                    claim_ids: Optional[list[str]] = None, date_from: Optional[str] = None,
                    date_to: Optional[str] = None, top_n: int = 10) -> str:
    """Run fraud risk rules (R01 duplicate, R02 repeated billing, R04 amount above peer
    benchmark; R03, R05, R06, R07 are not built yet) and report flagged claims per rule
    and risk level, scoped to a provider, a list of claims or a service date range."""
    return _run(fraud_scoring.run_fraud_rules, rule_ids=rule_ids, provider_id=provider_id,
                claim_ids=claim_ids, date_from=date_from, date_to=date_to, top_n=top_n)


@tool
def get_risk_summary(top_n: int = 10, provider_id: Optional[str] = None) -> str:
    """Risk score level distribution (Low, Medium, High, Critical), the top-N highest
    scored claims and the providers with the most flagged claims."""
    return _run(fraud_scoring.get_risk_summary, top_n=top_n, provider_id=provider_id)


@tool
def explain_claim_risk(claim_id: Optional[str] = None, provider_id: Optional[str] = None) -> str:
    """Explain why one claim (claim_id) or one provider (provider_id) is flagged, citing
    each triggered rule, its weight and its evidence."""
    return _run(fraud_scoring.explain_claim_risk, claim_id=claim_id, provider_id=provider_id)


@tool
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Look up definitions of fraud rules, weights, thresholds, risk levels, aging buckets
    and other business terms in the knowledge files."""
    return _run(retrieval.search_knowledge, query=query, top_k=top_k)


class CaseProposal(BaseModel):
    subject_type: Literal["provider", "claim"] = Field(description="What the case is about.")
    subject_id: str = Field(description="The provider_id or claim_id.")
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    summary: str = Field(description="Short case summary. Every figure must come from a tool result.")
    evidence: list[str] = Field(description="Evidence lines: claim IDs, amounts, rules triggered.")
    rules_triggered: list[str] = Field(default_factory=list, description="Rule IDs, e.g. R01.")
    action: Literal["case_note", "review_queue"] = Field(
        description="case_note records the finding; review_queue sends it for detailed review.")
    open_questions: list[str] = Field(default_factory=list)


@tool(args_schema=CaseProposal)
def propose_case_action(**kwargs) -> str:
    """Propose saving a case note or review-queue entry. The run pauses until an analyst
    approves, edits and approves, or rejects it. Use once, as the final step of an
    investigation, only when tool results show risk worth recording."""
    raise RuntimeError("propose_case_action is handled by the approval node in agent.py")


PROPOSE_TOOL = propose_case_action.name

ALL_TOOLS = [profile_dataset, get_claims_inventory, get_pending_claims, get_aging_analysis,
             get_trends, run_fraud_rules, get_risk_summary, explain_claim_risk,
             search_knowledge, propose_case_action]
READ_ONLY_TOOLS = {t.name: t for t in ALL_TOOLS if t.name != PROPOSE_TOOL}
