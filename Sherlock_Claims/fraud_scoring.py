"""Risk score = min(100, sum of rule weights); Low <25, Medium 25-49, High 50-74, Critical 75+.

Scores are RISK INDICATORS for human review, never a fraud determination.
Functions here back the run_fraud_rules, get_risk_summary and
explain_claim_risk tools and return small JSON-serializable dicts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
from analytics import CLAIMS_CTE, _records
from database import query
from fraud_rules import RULES, run_all_rules

LEVELS = [("Critical", 75), ("High", 50), ("Medium", 25), ("Low", 0)]
DISCLAIMER = "Risk indicators for analyst review, not a fraud determination."


def risk_level(score: float) -> str:
    for name, floor in LEVELS:
        if score >= floor:
            return name
    return "Low"


def _db(db_path) -> Path:
    return Path(db_path) if db_path else config.db_path()


def score_claims(db_path=None, rule_ids: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (scored claims, reason rows). Only claims with at least one reason appear."""
    db = _db(db_path)
    reasons = run_all_rules(db, rule_ids)
    if reasons.empty:
        cols = ["claim_id", "member_id", "provider_id", "payer_id", "service_date",
                "billed_amount", "risk_score", "risk_level", "rules"]
        return pd.DataFrame(columns=cols), reasons
    agg = reasons.groupby("claim_id").agg(
        risk_score=("weight", "sum"),
        rules=("rule_id", lambda s: ",".join(sorted(set(s))))).reset_index()
    agg["risk_score"] = agg["risk_score"].clip(upper=100).astype(int)
    agg["risk_level"] = agg["risk_score"].map(risk_level)
    claims = query(f"""{CLAIMS_CTE}
        SELECT claim_id, member_id, provider_id, payer_id, service_date, billed_amount
        FROM c WHERE claim_id IN (SELECT unnest(?))""", [list(agg["claim_id"])], db_path=db)
    scored = claims.merge(agg, on="claim_id").sort_values(
        ["risk_score", "billed_amount", "claim_id"], ascending=[False, False, True])
    return scored.reset_index(drop=True), reasons


def _scope(scored: pd.DataFrame, provider_id=None, claim_ids=None,
           date_from=None, date_to=None) -> pd.DataFrame:
    s = scored
    if provider_id:
        s = s[s["provider_id"] == str(provider_id)]
    if claim_ids:
        s = s[s["claim_id"].isin([str(c) for c in claim_ids])]
    if date_from:
        s = s[pd.to_datetime(s["service_date"]) >= pd.Timestamp(date_from)]
    if date_to:
        s = s[pd.to_datetime(s["service_date"]) <= pd.Timestamp(date_to)]
    return s


def _level_counts(s: pd.DataFrame) -> dict:
    counts = s["risk_level"].value_counts()
    return {name: int(counts.get(name, 0)) for name, _ in LEVELS}


def run_fraud_rules(rule_ids: list[str] | None = None, provider_id=None, claim_ids=None,
                    date_from=None, date_to=None, top_n: int = 10, db_path=None) -> dict:
    """Run rules and report flags per rule, scoped to a provider, claim set or date range."""
    rule_ids = rule_ids or list(RULES)
    skipped = [r for r in rule_ids if r in RULES and not RULES[r].implemented]
    scored, reasons = score_claims(db_path, rule_ids)
    s = _scope(scored, provider_id, claim_ids, date_from, date_to)
    r = reasons[reasons["claim_id"].isin(s["claim_id"])]
    per_rule = [{"rule_id": rid, "rule_name": RULES[rid].name, "weight": RULES[rid].weight,
                 "flagged_claims": int((r["rule_id"] == rid).sum())}
                for rid in rule_ids if rid in RULES and RULES[rid].implemented]
    top = s.head(max(1, min(int(top_n), 50)))
    return {"scope": {"provider_id": provider_id, "claim_ids": claim_ids,
                      "date_from": date_from, "date_to": date_to},
            "rules_run": [p["rule_id"] for p in per_rule],
            "rules_not_built_yet": skipped,
            "flagged_claims": int(len(s)),
            "per_rule": per_rule,
            "levels": _level_counts(s),
            "top_claims": _records(top),
            "note": DISCLAIMER}


def get_risk_summary(top_n: int = 10, provider_id=None, db_path=None) -> dict:
    """Risk level distribution, top-N claims and top providers by flagged claims."""
    scored, _ = score_claims(db_path)
    s = _scope(scored, provider_id)
    top_n = max(1, min(int(top_n), 50))
    providers = (s.groupby("provider_id")
                 .agg(flagged_claims=("claim_id", "count"), max_score=("risk_score", "max"),
                      flagged_billed=("billed_amount", "sum"))
                 .reset_index()
                 .sort_values(["flagged_claims", "max_score", "provider_id"],
                              ascending=[False, False, True])
                 .head(top_n))
    return {"provider_id": provider_id, "flagged_claims": int(len(s)),
            "levels": _level_counts(s), "top_claims": _records(s.head(top_n)),
            "top_providers": _records(providers), "note": DISCLAIMER}


def explain_claim_risk(claim_id: str | None = None, provider_id: str | None = None,
                       db_path=None) -> dict:
    """Plain-language reasons for one claim, or the flagged claims of one provider.
    Cites only the stored reason records (rules file, section 1)."""
    if not claim_id and not provider_id:
        raise ValueError("Give claim_id or provider_id.")
    scored, reasons = score_claims(db_path)
    if claim_id:
        row = scored[scored["claim_id"] == str(claim_id)]
        if row.empty:
            return {"claim_id": claim_id, "risk_score": 0, "risk_level": "Low",
                    "explanation": "No rule flagged this claim.", "reasons": [],
                    "note": DISCLAIMER}
        rec = _records(row)[0]
        rs = _records(reasons[reasons["claim_id"] == str(claim_id)])
        lines = [f"{r['rule_id']} {r['rule_name']} (+{r['weight']}): {r['evidence']}" for r in rs]
        return {**rec, "reasons": rs,
                "explanation": f"Score {rec['risk_score']} ({rec['risk_level']}) from "
                               f"{len(rs)} rule(s): " + " | ".join(lines),
                "note": DISCLAIMER}
    s = scored[scored["provider_id"] == str(provider_id)]
    r = reasons[reasons["claim_id"].isin(s["claim_id"])]
    by_rule = r.groupby(["rule_id", "rule_name"]).size().reset_index(name="claims")
    return {"provider_id": provider_id, "flagged_claims": int(len(s)),
            "levels": _level_counts(s), "by_rule": _records(by_rule),
            "top_claims": _records(s.head(10)),
            "sample_reasons": _records(r.head(10)), "note": DISCLAIMER}
