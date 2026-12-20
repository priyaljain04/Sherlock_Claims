"""Inventory, pending, aging and trend queries over the DuckDB `claims` table.

All functions are read-only, work at CLAIM level (claim lines rolled up, see
CLAIMS_CTE) and return small JSON-serializable dicts: aggregates or top-N rows
only, never the whole table (use case section 5).
"""

from __future__ import annotations

import datetime as dt
import math
from decimal import Decimal
from pathlib import Path

import pandas as pd

import config
from database import query

# One row per claim. A claim's status is pending if any line is pending,
# denied if every line is denied, otherwise paid. Provider/payer come from the
# lowest line number (SynPUF lines can name different performing providers).
CLAIMS_CTE = """
WITH c AS (
    SELECT claim_id,
           arg_min(member_id, line_number)   AS member_id,
           arg_min(provider_id, line_number) AS provider_id,
           arg_min(payer_id, line_number)    AS payer_id,
           min(service_date)                 AS service_date,
           min(submit_date)                  AS submit_date,
           max(adjudication_date)            AS adjudication_date,
           CASE WHEN bool_or(status = 'pending') THEN 'pending'
                WHEN bool_and(status = 'denied') THEN 'denied'
                ELSE 'paid' END              AS status,
           count(*)::BIGINT                  AS lines,
           sum(billed_amount)::DOUBLE        AS billed_amount,
           sum(allowed_amount)::DOUBLE       AS allowed_amount,
           sum(paid_amount)::DOUBLE          AS paid_amount
    FROM claims
    GROUP BY claim_id
)
"""

# Aging buckets from the use case doc (section 5): 0-30, 31-60, 61-90, 90+.
# "90+" means more than 90 days, so a 90-day-old claim is in 61-90.
AGING_BUCKETS = ["0-30", "31-60", "61-90", "90+"]
BUCKET_SQL = """CASE WHEN age_days <= 30 THEN '0-30'
                     WHEN age_days <= 60 THEN '31-60'
                     WHEN age_days <= 90 THEN '61-90'
                     ELSE '90+' END"""

AGING_BASES = {
    "open": "Pending claims, age = as_of date - submit_date.",
    "turnaround": "Adjudicated (paid or denied) claims, age = adjudication_date - submit_date.",
}

GROUP_COLUMNS = {
    "status": "status",
    "payer": "payer_id",
    "provider": "provider_id",
    "member": "member_id",
    "month": "strftime(service_date, '%Y-%m')",
    "quarter": "strftime(service_date, '%Y') || '-Q' || quarter(service_date)",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _db(db_path) -> Path:
    return Path(db_path) if db_path else config.db_path()


def _clean(v):
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (pd.Timestamp, dt.date, dt.datetime)):
        return v.date().isoformat() if isinstance(v, (pd.Timestamp, dt.datetime)) else v.isoformat()
    if hasattr(v, "item"):  # numpy scalar
        return _clean(v.item())
    if isinstance(v, float):
        return round(v, 4)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def _where(payer_id=None, provider_id=None, member_id=None, status=None,
           date_from=None, date_to=None) -> tuple[str, list]:
    """Build a WHERE clause over the claim-level CTE. Values are bound, never inlined."""
    parts, params = [], []
    for col, val in (("payer_id", payer_id), ("provider_id", provider_id),
                     ("member_id", member_id), ("status", status)):
        if val:
            parts.append(f"{col} = ?")
            params.append(str(val).lower() if col == "status" else str(val))
    if date_from:
        parts.append("service_date >= CAST(? AS DATE)")
        params.append(str(date_from))
    if date_to:
        parts.append("service_date <= CAST(? AS DATE)")
        params.append(str(date_to))
    return ("WHERE " + " AND ".join(parts)) if parts else "", params


def _group_expr(group_by: str | None) -> str | None:
    if group_by is None:
        return None
    if group_by not in GROUP_COLUMNS:
        raise ValueError(f"group_by must be one of {sorted(GROUP_COLUMNS)}, got {group_by!r}")
    return GROUP_COLUMNS[group_by]


def data_as_of(db_path=None) -> dt.date:
    """Latest date in the data. Used as the default 'today' for aging, because
    synthetic data ends years ago and aging against the real today would put
    every open claim in 90+."""
    df = query("SELECT greatest(max(submit_date), max(adjudication_date)) AS d FROM claims",
               db_path=_db(db_path))
    return pd.Timestamp(df["d"].iloc[0]).date()


# ---------------------------------------------------------------------------
# get_aging_analysis
# ---------------------------------------------------------------------------
def get_aging_analysis(basis: str = "open", as_of: str | None = None,
                       group_by: str | None = None, payer_id: str | None = None,
                       provider_id: str | None = None, top_n: int = 5,
                       db_path=None) -> dict:
    """Claims aging in buckets 0-30, 31-60, 61-90, 90+ days.

    basis="open"       : pending claims, aged from submit_date to `as_of`
                         (default: the latest date in the data).
    basis="turnaround" : paid/denied claims, days from submit to adjudication.
    group_by           : optional split (payer, provider, status, month, quarter, member);
                         only the top_n groups by claim count are returned.
    """
    if basis not in AGING_BASES:
        raise ValueError(f"basis must be one of {sorted(AGING_BASES)}, got {basis!r}")
    db = _db(db_path)
    top_n = max(1, min(int(top_n), 50))
    gexpr = _group_expr(group_by)
    where, params = _where(payer_id=payer_id, provider_id=provider_id)

    if basis == "open":
        as_of_date = pd.Timestamp(as_of).date() if as_of else data_as_of(db)
        age_expr = "date_diff('day', submit_date, CAST(? AS DATE))"
        age_params = [as_of_date.isoformat()]
        scope = "status = 'pending'"
    else:
        as_of_date = None
        age_expr = "date_diff('day', submit_date, adjudication_date)"
        age_params = []
        scope = "status IN ('paid', 'denied') AND adjudication_date IS NOT NULL"

    scope_where = f"{where} AND {scope}" if where else f"WHERE {scope}"
    group_col = f", {gexpr} AS grp" if gexpr else ""
    base = f"""{CLAIMS_CTE},
        aged AS (
            SELECT claim_id, provider_id, payer_id, member_id, status,
                   submit_date, adjudication_date, billed_amount, paid_amount,
                   {age_expr} AS age_days {group_col}
            FROM c {scope_where}
        )"""
    p = age_params + params

    # Claims dated after as_of cannot be aged; count them and leave them out.
    future = 0
    if basis == "open":
        future = int(query(f"{base} SELECT count(*) n FROM aged WHERE age_days < 0",
                           p, db_path=db)["n"].iloc[0])
    valid = "WHERE age_days >= 0"

    b = query(f"""{base}
        SELECT {BUCKET_SQL} AS bucket, count(*) AS claims,
               sum(billed_amount) AS billed_amount
        FROM aged {valid} GROUP BY 1""", p, db_path=db)
    b = b.set_index("bucket").reindex(AGING_BUCKETS).fillna(0).reset_index()
    total_claims = int(b["claims"].sum())
    total_billed = float(b["billed_amount"].sum())
    b["claims"] = b["claims"].astype(int)
    b["share_of_claims"] = (b["claims"] / total_claims).round(4) if total_claims else 0.0
    b["share_of_billed"] = (b["billed_amount"] / total_billed).round(4) if total_billed else 0.0

    stats = query(f"""{base}
        SELECT avg(age_days) AS avg_age_days, median(age_days) AS median_age_days,
               max(age_days) AS max_age_days
        FROM aged {valid}""", p, db_path=db).iloc[0]

    result = {
        "basis": basis,
        "definition": AGING_BASES[basis],
        "as_of": as_of_date.isoformat() if as_of_date else None,
        "filters": {"payer_id": payer_id, "provider_id": provider_id},
        "total_claims": total_claims,
        "total_billed_amount": round(total_billed, 2),
        "avg_age_days": _clean(round(stats["avg_age_days"], 1)) if total_claims else None,
        "median_age_days": _clean(stats["median_age_days"]) if total_claims else None,
        "max_age_days": _clean(stats["max_age_days"]) if total_claims else None,
        "buckets": _records(b),
    }

    if gexpr:
        g = query(f"""{base},
            top AS (SELECT grp FROM aged {valid} GROUP BY grp
                    ORDER BY count(*) DESC, grp LIMIT {top_n})
            SELECT a.grp AS "group",
                   count(*) FILTER (WHERE age_days <= 30)                      AS "0-30",
                   count(*) FILTER (WHERE age_days BETWEEN 31 AND 60)          AS "31-60",
                   count(*) FILTER (WHERE age_days BETWEEN 61 AND 90)          AS "61-90",
                   count(*) FILTER (WHERE age_days > 90)                       AS "90+",
                   count(*) AS claims, sum(billed_amount) AS billed_amount,
                   round(avg(age_days), 1) AS avg_age_days
            FROM aged a JOIN top USING (grp) {valid.replace('WHERE', 'WHERE a.')}
            GROUP BY a.grp ORDER BY claims DESC, a.grp""", p, db_path=db)
        result["group_by"] = group_by
        result["groups"] = _records(g)

    oldest = query(f"""{base}
        SELECT claim_id, provider_id, payer_id, status, submit_date, adjudication_date,
               age_days, billed_amount
        FROM aged {valid} ORDER BY age_days DESC, claim_id LIMIT {top_n}""", p, db_path=db)
    result["oldest_claims"] = _records(oldest)

    notes = []
    if future:
        notes.append(f"{future} claims were submitted after as_of and are not aged.")
    if basis == "open" and total_claims == 0:
        notes.append("No pending claims match these filters.")
    result["notes"] = notes
    return result


# ---------------------------------------------------------------------------
# other analytics tools
# ---------------------------------------------------------------------------
def get_claims_inventory(group_by: str | None = None, payer_id=None, provider_id=None,
                         status=None, date_from=None, date_to=None, top_n: int = 20,
                         db_path=None) -> dict:
    """Claim counts and amounts, optionally split by status/payer/provider/month/quarter."""
    db = _db(db_path)
    top_n = max(1, min(int(top_n), 100))
    gexpr = _group_expr(group_by)
    where, params = _where(payer_id=payer_id, provider_id=provider_id, status=status,
                           date_from=date_from, date_to=date_to)
    metrics = """count(*) AS claims, sum(lines)::BIGINT AS lines,
                 count(DISTINCT member_id) AS members,
                 sum(billed_amount) AS billed_amount, sum(allowed_amount) AS allowed_amount,
                 sum(paid_amount) AS paid_amount"""
    total = query(f"{CLAIMS_CTE} SELECT {metrics} FROM c {where}", params, db_path=db)
    out = {"filters": {"payer_id": payer_id, "provider_id": provider_id, "status": status,
                       "date_from": date_from, "date_to": date_to},
           "totals": _records(total)[0]}
    if gexpr:
        order = "1" if group_by in ("month", "quarter") else "claims DESC, 1"
        g = query(f"""{CLAIMS_CTE} SELECT {gexpr} AS "group", {metrics}
                      FROM c {where} GROUP BY 1 ORDER BY {order} LIMIT {top_n}""",
                  params, db_path=db)
        out["group_by"] = group_by
        out["groups"] = _records(g)
        n_groups = query(f"{CLAIMS_CTE} SELECT count(DISTINCT {gexpr}) n FROM c {where}",
                         params, db_path=db)["n"].iloc[0]
        out["groups_total"] = int(n_groups)
    return out


def get_pending_claims(payer_id=None, provider_id=None, min_age_days: int = 0,
                       as_of: str | None = None, top_n: int = 20, db_path=None) -> dict:
    """Pending claims, oldest first, with age in days from submit_date to as_of."""
    db = _db(db_path)
    top_n = max(1, min(int(top_n), 100))
    as_of_date = pd.Timestamp(as_of).date() if as_of else data_as_of(db)
    where, params = _where(payer_id=payer_id, provider_id=provider_id, status="pending")
    sql = f"""{CLAIMS_CTE},
        p AS (SELECT *, date_diff('day', submit_date, CAST(? AS DATE)) AS age_days FROM c {where})
        SELECT * FROM p WHERE age_days >= ?"""
    prm = [as_of_date.isoformat()] + params + [int(min_age_days)]
    n = query(f"SELECT count(*) n, sum(billed_amount) b FROM ({sql})", prm, db_path=db).iloc[0]
    rows = query(f"""SELECT claim_id, member_id, provider_id, payer_id, service_date,
                            submit_date, age_days, billed_amount
                     FROM ({sql}) ORDER BY age_days DESC, claim_id LIMIT {top_n}""",
                 prm, db_path=db)
    return {"as_of": as_of_date.isoformat(), "min_age_days": int(min_age_days),
            "pending_claims": int(n["n"]), "pending_billed_amount": _clean(n["b"]) or 0.0,
            "claims": _records(rows), "shown": len(rows)}


TREND_METRICS = {"claims": "count(*)", "billed_amount": "sum(billed_amount)",
                 "paid_amount": "sum(paid_amount)", "denied_claims": "count(*) FILTER (WHERE status='denied')"}


def get_trends(metric: str = "claims", period: str = "month", payer_id=None,
               provider_id=None, last_n: int = 12, db_path=None) -> dict:
    """Metric per month or quarter (by service_date), with change vs the previous period."""
    if metric not in TREND_METRICS:
        raise ValueError(f"metric must be one of {sorted(TREND_METRICS)}")
    if period not in ("month", "quarter"):
        raise ValueError("period must be 'month' or 'quarter'")
    db = _db(db_path)
    where, params = _where(payer_id=payer_id, provider_id=provider_id)
    df = query(f"""{CLAIMS_CTE}
        SELECT {GROUP_COLUMNS[period]} AS period, {TREND_METRICS[metric]}::DOUBLE AS value
        FROM c {where} GROUP BY 1 ORDER BY 1""", params, db_path=db)
    df["change"] = df["value"].diff()
    df["pct_change"] = (df["value"].pct_change() * 100).round(1)
    df = df.tail(max(1, min(int(last_n), 60)))
    return {"metric": metric, "period": period,
            "filters": {"payer_id": payer_id, "provider_id": provider_id},
            "series": _records(df)}


def profile_dataset(db_path=None) -> dict:
    """Row counts, date range, status mix and the latest load_log entry."""
    db = _db(db_path)
    s = query(f"""{CLAIMS_CTE}
        SELECT count(*) AS claims, sum(lines)::BIGINT AS lines, count(DISTINCT member_id) AS members,
               count(DISTINCT provider_id) AS providers, count(DISTINCT payer_id) AS payers,
               min(service_date) AS first_service_date, max(service_date) AS last_service_date
        FROM c""", db_path=db)
    status = query(f"{CLAIMS_CTE} SELECT status, count(*) AS claims FROM c GROUP BY 1 ORDER BY 1",
                   db_path=db)
    out = {"summary": _records(s)[0], "status_mix": _records(status),
           "data_as_of": data_as_of(db).isoformat()}
    try:
        log = query("SELECT * FROM load_log ORDER BY loaded_at DESC LIMIT 1", db_path=db)
        if len(log):
            out["last_load"] = _records(log[["loaded_at", "source", "input_rows", "loaded_rows",
                                             "synthesized_fields"]].astype(str))[0]
    except Exception:  # load_log is optional (tests build the table directly)
        pass
    return out
