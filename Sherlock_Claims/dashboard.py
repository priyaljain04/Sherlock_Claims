"""Numbers for the Dashboard tab of the Streamlit app, computed in one pass.

KPIs (claims, billed, pending, flagged), pending claims by age bucket, rule hits and the
providers ranked by flagged claims, each with an Investigate button in the app.
"Flagged" means risk score 25 or more (Medium and above), as on the prototype page.
"""

from __future__ import annotations

import fraud_scoring
from analytics import CLAIMS_CTE, _db, _records, get_aging_analysis
from database import query
from fraud_rules import RULES

FLAG_FLOOR = 25  # Medium and above
LEVEL_ORDER = ["Low", "Medium", "High", "Critical"]


def overview(db_path=None) -> dict:
    db = _db(db_path)
    tot = query(f"""{CLAIMS_CTE}
        SELECT count(*) AS claims, coalesce(sum(billed_amount), 0) AS billed,
               count(*) FILTER (WHERE status = 'pending') AS pending
        FROM c""", db_path=db)
    t = _records(tot)[0]

    scored, reasons = fraud_scoring.score_claims(db)
    flagged = scored[scored["risk_score"] >= FLAG_FLOOR]

    aging = get_aging_analysis(basis="open", db_path=db)
    buckets = [(b["bucket"], int(b["claims"])) for b in aging.get("buckets", [])]

    rule_hits = [{"rule_id": rid, "name": r.name.replace("_", " ").lower(), "weight": r.weight,
                  "claims": int((reasons["rule_id"] == rid).sum()) if len(reasons) else 0}
                 for rid, r in RULES.items() if r.implemented]
    not_built = [rid for rid, r in RULES.items() if not r.implemented]

    prov = query(f"""{CLAIMS_CTE}
        SELECT provider_id, count(*) AS claims, coalesce(sum(billed_amount), 0) AS billed
        FROM c GROUP BY 1""", db_path=db)
    if len(flagged):
        f = flagged.groupby("provider_id").agg(flagged=("claim_id", "count"),
                                               flagged_billed=("billed_amount", "sum"),
                                               max_score=("risk_score", "max")).reset_index()
        prov = prov.merge(f, on="provider_id", how="left")
    else:
        prov = prov.assign(flagged=0, flagged_billed=0.0, max_score=0)
    prov = prov.fillna({"flagged": 0, "flagged_billed": 0.0, "max_score": 0})
    prov["flagged"] = prov["flagged"].astype(int)
    prov["max_score"] = prov["max_score"].astype(int)
    prov["level"] = prov["max_score"].map(fraud_scoring.risk_level)
    prov = prov.sort_values(["flagged", "max_score", "billed", "provider_id"],
                            ascending=[False, False, False, True]).reset_index(drop=True)

    return {"claims": int(t["claims"]), "billed": float(t["billed"] or 0), "pending": int(t["pending"]),
            "flagged": int(len(flagged)), "as_of": aging.get("as_of"),
            "pending_buckets": buckets, "rule_hits": rule_hits, "rules_not_built": not_built,
            "providers": _records(prov)}
