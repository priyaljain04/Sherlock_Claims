"""Rule-based fraud RISK INDICATORS (never fraud determinations).

Definitions, weights and thresholds come from knowledge/fraud_detection_rules.txt
(draft v0.1, all weights are GUESSes to tune in Phase 5).

Built so far: R01 duplicate claim, R02 repeated billing, R04 amount above peer
benchmark. R03, R05, R06, R07 and the provider score P01 are listed in RULES
with implemented=False and are skipped.

Every rule returns one reason row per flagged claim:
    claim_id, rule_id, rule_name, weight, evidence (plain-text, cites the figures)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from database import query


@dataclass(frozen=True)
class Rule:
    rule_id: str
    name: str
    weight: int
    implemented: bool
    summary: str


RULES: dict[str, Rule] = {r.rule_id: r for r in [
    Rule("R01", "DUPLICATE_CLAIM", 50, True,
         "Same member, provider, procedure and service date, billed within 1%."),
    Rule("R02", "REPEATED_BILLING", 25, True,
         "Same member, provider and procedure 1-7 days apart, or same day with a different amount."),
    Rule("R03", "UNUSUAL_SERVICE_FREQUENCY", 20, False,
         "Member gets a procedure more often than the 99th percentile in 90 days."),
    Rule("R04", "AMOUNT_ABOVE_PEER_BENCHMARK", 25, True,
         "Billed above the procedure's 99th percentile and above 3x its median."),
    Rule("R05", "UNUSUAL_PROCEDURE_DIAGNOSIS_COMBINATION", 15, False,
         "Procedure billed with a diagnosis that rarely accompanies it."),
    Rule("R06", "UPCODING", 30, False,
         "Provider bills top E/M levels far more than peers."),
    Rule("R07", "UNBUNDLING", 35, False,
         "Panel components billed separately on the same day."),
]}

# Thresholds [GUESS], from the rules file.
DUP_AMOUNT_TOLERANCE = 0.01
REPEAT_WINDOW_DAYS = 7
PEER_MIN_LINES = 30
PEER_PERCENTILE = 0.99
PEER_MEDIAN_MULTIPLE = 3.0

REASON_COLUMNS = ["claim_id", "rule_id", "rule_name", "weight", "evidence"]


def _reasons(df: pd.DataFrame, rule_id: str) -> pd.DataFrame:
    rule = RULES[rule_id]
    if df.empty:
        return pd.DataFrame(columns=REASON_COLUMNS)
    df = df.copy()
    df["rule_id"], df["rule_name"], df["weight"] = rule.rule_id, rule.name, rule.weight
    # one reason per claim and rule, even if several lines of the claim tripped it
    df = df.groupby("claim_id", as_index=False).agg(
        rule_id=("rule_id", "first"), rule_name=("rule_name", "first"),
        weight=("weight", "first"), evidence=("evidence", "; ".join))
    return df[REASON_COLUMNS]


def rule_r01_duplicates(db_path) -> pd.DataFrame:
    df = query(f"""
        WITH l AS (
            SELECT claim_id, line_number, member_id, provider_id, procedure_code,
                   service_date, billed_amount::DOUBLE AS billed,
                   first_value(claim_id) OVER w      AS orig_claim,
                   first_value(billed_amount::DOUBLE) OVER w AS orig_billed
            FROM claims
            WINDOW w AS (PARTITION BY member_id, provider_id, procedure_code, service_date
                         ORDER BY submit_date, claim_id, line_number)
        )
        SELECT claim_id,
               'copy of ' || orig_claim || ' (' || procedure_code || ' on ' ||
               strftime(service_date, '%Y-%m-%d') || ', billed ' || round(billed, 2) ||
               ' vs ' || round(orig_billed, 2) || ')' AS evidence
        FROM l
        WHERE claim_id <> orig_claim
          AND abs(billed - orig_billed) <= {DUP_AMOUNT_TOLERANCE} * greatest(orig_billed, 0.01)
    """, db_path=db_path)
    return _reasons(df, "R01")


def rule_r02_repeated(db_path, exclude: set[str]) -> pd.DataFrame:
    df = query(f"""
        WITH l AS (
            SELECT claim_id, procedure_code, service_date, billed_amount::DOUBLE AS billed,
                   lag(claim_id) OVER w      AS prev_claim,
                   lag(service_date) OVER w  AS prev_date,
                   lag(billed_amount::DOUBLE) OVER w AS prev_billed
            FROM claims
            WINDOW w AS (PARTITION BY member_id, provider_id, procedure_code
                         ORDER BY service_date, submit_date, claim_id, line_number)
        )
        SELECT claim_id,
               'repeat of ' || prev_claim || ' (' || procedure_code || ', ' ||
               date_diff('day', prev_date, service_date) || ' days later, billed ' ||
               round(billed, 2) || ' vs ' || round(prev_billed, 2) || ')' AS evidence
        FROM l
        WHERE prev_claim IS NOT NULL AND prev_claim <> claim_id
          AND (date_diff('day', prev_date, service_date) BETWEEN 1 AND {REPEAT_WINDOW_DAYS}
               OR (date_diff('day', prev_date, service_date) = 0
                   AND abs(billed - prev_billed) > {DUP_AMOUNT_TOLERANCE} * greatest(prev_billed, 0.01)))
    """, db_path=db_path)
    # Repetition family is exclusive: R01 wins over R02. TODO: repeatable-procedures list.
    df = df[~df["claim_id"].isin(exclude)]
    return _reasons(df, "R02")


def rule_r04_peer_amount(db_path) -> pd.DataFrame:
    df = query(f"""
        WITH peers AS (
            SELECT procedure_code, count(*) AS n,
                   median(billed_amount::DOUBLE) AS med,
                   quantile_cont(billed_amount::DOUBLE, {PEER_PERCENTILE}) AS p99
            FROM claims GROUP BY procedure_code HAVING count(*) >= {PEER_MIN_LINES}
        )
        SELECT l.claim_id,
               l.procedure_code || ' billed ' || round(l.billed_amount::DOUBLE, 2) ||
               ', peer median ' || round(p.med, 2) || ', peer p99 ' || round(p.p99, 2) ||
               ', ' || round(l.billed_amount::DOUBLE / p.med, 1) || 'x median (' ||
               p.n || ' peer lines)' AS evidence
        FROM claims l JOIN peers p USING (procedure_code)
        WHERE l.billed_amount > p.p99 AND l.billed_amount > {PEER_MEDIAN_MULTIPLE} * p.med
    """, db_path=db_path)
    return _reasons(df, "R04")


def run_all_rules(db_path, rule_ids: list[str] | None = None) -> pd.DataFrame:
    """Run the implemented rules (optionally a subset) on the whole table.

    Rules always run on the whole table, because peer benchmarks and duplicate
    originals need the full data; callers filter the result afterwards.
    """
    wanted = set(rule_ids or RULES)
    unknown = wanted - set(RULES)
    if unknown:
        raise ValueError(f"Unknown rule ids: {sorted(unknown)}")
    out = []
    r01 = rule_r01_duplicates(db_path)  # always needed for R01 > R02 exclusivity
    if "R01" in wanted:
        out.append(r01)
    if "R02" in wanted:
        out.append(rule_r02_repeated(db_path, exclude=set(r01["claim_id"])))
    if "R04" in wanted:
        out.append(rule_r04_peer_amount(db_path))
    out = [d for d in out if not d.empty]
    if not out:
        return pd.DataFrame(columns=REASON_COLUMNS)
    return pd.concat(out, ignore_index=True)
