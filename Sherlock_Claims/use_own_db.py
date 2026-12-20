"""Build the app's canonical `claims` table inside your own star-schema DuckDB.

Usage (from the sherlock-claims folder):
    python use_own_db.py data/database/claims.duckdb
    python use_own_db.py data/database/claims.duckdb --dry-run      # report only, write nothing
    python use_own_db.py data/database/claims.duckdb --sample 5000  # small test set (~5k claims)

What it reads (never changes): fact_claim, fact_claim_line, fraud_injection_log,
and stg_syn_claims (for the diagnosis code, if present).
What it writes: replaces the `claims` view/table with a canonical `claims` TABLE
(one row per claim line, the schema in database.CLAIMS_DDL) and adds a row to `load_log`.
Rerunning it gives the same result (seeded), so it is safe to run after every rebuild
of your fact tables.

Mapping (GUESS marks a choice to confirm):
  claim_id, member_id, provider_id, service_date : from fact_claim
  payer_id         : fact_claim.payer_id; NULL -> 'UNKNOWN'                       GUESS
  line_number      : row_number per claim, ordered by from_date, procedure_code,
                     line_amount (fact_claim_line has no line number)             GUESS
  procedure_code   : fact_claim_line.procedure_code (Synthea SNOMED/LOINC/RxNorm,
                     not CPT/HCPCS)
  diagnosis_code   : stg_syn_claims.DIAGNOSIS1 (claim id without the 'SYN-' prefix)
  billed_amount    : fact_claim_line.line_amount (lines sum to fact_claim.billed_amount)
  allowed_amount   : = billed (Synthea payments equal charges)                    GUESS
  paid_amount      : = allowed for paid claims, 0 for pending                      GUESS
  status           : status_raw CLOSED -> paid, BILLED -> pending. Synthea has no
                     denials, so nothing is 'denied'.                              GUESS
  submit_date, adjudication_date, extra pending : synthesized exactly like the SynPUF
                     loader (data_loader._synthesize_dates_and_pending: submit =
                     service + 1-30 days, adjudication = submit + 7-45 days, 30% of
                     claims submitted in the last 60 days turned pending), seed 42. GUESS
  Injected claims (fraud_injection_log) have no lines of their own: they get copies
  of their source claim's lines, scaled so the lines sum to the injected billed amount.

--sample N keeps about N claims, chosen the same way every run (seeded):
  1. every injected claim, its source claim, and the other claims of the same member
     and provider within 30 days of it (so duplicate/repeat rules still have context);
  2. then whole member+provider histories (pairs with at most 200 claims), in random
     order, until N claims. Whole histories keep repeat/duplicate patterns intact.
  Only the `claims` table is sampled; rerun without --sample to get everything back.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from data_loader import LoadResult, _synthesize_dates_and_pending, validate_claims
from database import load_into_duckdb

REQUIRED_TABLES = ["fact_claim", "fact_claim_line"]
STATUS_MAP = {"CLOSED": "paid", "BILLED": "pending"}  # GUESS; anything else -> paid
SOURCE = "own_db_star_schema"


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}


def read_lines(db_path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per claim line (before date synthesis) and notes."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = _tables(con)
        missing = [t for t in REQUIRED_TABLES if t not in tables]
        if missing:
            raise SystemExit(f"{db_path} has no table(s) {missing}. Found: {sorted(tables)}")
        has_inj = "fraud_injection_log" in tables
        has_dx = "stg_syn_claims" in tables
        inj_cte = ("SELECT claim_id, source_claim_id FROM fraud_injection_log" if has_inj
                   else "SELECT NULL::VARCHAR AS claim_id, NULL::VARCHAR AS source_claim_id WHERE false")
        dx_cte = ("SELECT 'SYN-' || Id AS claim_id, NULLIF(DIAGNOSIS1, '') AS diagnosis_code FROM stg_syn_claims"
                  if has_dx else
                  "SELECT NULL::VARCHAR AS claim_id, NULL::VARCHAR AS diagnosis_code WHERE false")
        df = con.execute(f"""
            WITH inj AS ({inj_cte}),
            dx AS ({dx_cte}),
            own AS (                       -- claims with their own lines
                SELECT f.claim_id, l.procedure_code, l.line_amount::DOUBLE AS line_amount,
                       l.from_date, f.claim_id AS dx_claim
                FROM fact_claim f JOIN fact_claim_line l USING (claim_id)
            ),
            copied AS (                    -- injected claims: source claim's lines, rescaled
                SELECT f.claim_id, l.procedure_code,
                       round(l.line_amount * CASE WHEN s.billed_amount > 0
                                                  THEN f.billed_amount / s.billed_amount ELSE 1 END, 2)
                           AS line_amount,
                       f.service_date AS from_date, s.claim_id AS dx_claim
                FROM fact_claim f
                JOIN inj ON inj.claim_id = f.claim_id
                JOIN fact_claim s ON s.claim_id = inj.source_claim_id
                JOIN fact_claim_line l ON l.claim_id = s.claim_id
                WHERE NOT EXISTS (SELECT 1 FROM fact_claim_line x WHERE x.claim_id = f.claim_id)
            ),
            lines AS (SELECT * FROM own UNION ALL SELECT * FROM copied)
            SELECT f.claim_id,
                   row_number() OVER (PARTITION BY f.claim_id
                                      ORDER BY l.from_date, l.procedure_code, l.line_amount)::INTEGER
                       AS line_number,
                   f.member_id, f.provider_id, coalesce(f.payer_id, 'UNKNOWN') AS payer_id,
                   f.service_date, upper(coalesce(f.status_raw, '')) AS status_raw,
                   l.procedure_code, dx.diagnosis_code, l.line_amount AS billed_amount
            FROM fact_claim f
            JOIN lines l USING (claim_id)
            LEFT JOIN dx ON dx.claim_id = l.dx_claim
            ORDER BY f.claim_id, line_number
        """).df()
        n_claims = con.execute("SELECT count(*) FROM fact_claim").fetchone()[0]
        n_null_payer = con.execute("SELECT count(*) FROM fact_claim WHERE payer_id IS NULL").fetchone()[0]
    finally:
        con.close()

    notes = [f"fact_claim: {n_claims} claims; {df['claim_id'].nunique()} have lines and are loaded"]
    if n_claims - df["claim_id"].nunique():
        notes.append(f"{n_claims - df['claim_id'].nunique()} claims have no lines (and no source claim) "
                     "and are skipped")
    if n_null_payer:
        notes.append(f"{n_null_payer} claims have no payer_id; set to 'UNKNOWN'")
    if not has_dx:
        notes.append("stg_syn_claims not found: diagnosis_code left empty")
    return df, notes


SAMPLE_CONTEXT_DAYS = 30
SAMPLE_MAX_PAIR_CLAIMS = 200


def sample_claims(df: pd.DataFrame, n: int, injected: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Keep about n claims: injected claims with context, then whole member+provider pairs."""
    claims = df.groupby("claim_id", as_index=False).agg(
        member_id=("member_id", "first"), provider_id=("provider_id", "first"),
        service_date=("service_date", "first"))
    claims["service_date"] = pd.to_datetime(claims["service_date"])
    keep = set(injected["claim_id"]) | set(injected["source_claim_id"])
    inj = claims[claims["claim_id"].isin(injected["claim_id"])]
    if len(inj):
        ctx = claims.merge(inj[["member_id", "provider_id", "service_date"]],
                           on=["member_id", "provider_id"], suffixes=("", "_inj"))
        near = (ctx["service_date"] - ctx["service_date_inj"]).abs() <= pd.Timedelta(days=SAMPLE_CONTEXT_DAYS)
        keep |= set(ctx.loc[near, "claim_id"])
    keep &= set(claims["claim_id"])
    pairs = claims.groupby(["member_id", "provider_id"]).size().reset_index(name="n")
    pairs = pairs[pairs["n"] <= SAMPLE_MAX_PAIR_CLAIMS].sort_values(["member_id", "provider_id"])
    pairs = pairs.sample(frac=1.0, random_state=seed)
    by_pair = claims.groupby(["member_id", "provider_id"])["claim_id"]
    for m, p_, _n in pairs.itertuples(index=False):
        if len(keep) >= n:
            break
        keep |= set(by_pair.get_group((m, p_)))
    return df[df["claim_id"].isin(keep)].reset_index(drop=True)


def read_injected(db_path) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        if "fraud_injection_log" not in _tables(con):
            return pd.DataFrame(columns=["claim_id", "source_claim_id"])
        return con.execute("SELECT claim_id, source_claim_id FROM fraud_injection_log").df()
    finally:
        con.close()


def to_canonical(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    df["service_date"] = pd.to_datetime(df["service_date"])
    df["status"] = df["status_raw"].map(STATUS_MAP).fillna("paid")
    df["billed_amount"] = df["billed_amount"].astype(float).round(2)
    df["allowed_amount"] = df["billed_amount"]
    df["paid_amount"] = np.where(df["status"] == "paid", df["allowed_amount"], 0.0)
    df["source"] = SOURCE
    raw_pending = df["status"] == "pending"
    df = _synthesize_dates_and_pending(df, seed)
    # Claims that are BILLED in the source stay open: no adjudication date.
    df.loc[raw_pending.values, "adjudication_date"] = pd.NaT
    return df.drop(columns=[c for c in df.columns if c.startswith("_")] + ["status_raw"])


def build(db_path: str | Path, seed: int = 42, dry_run: bool = False, sample: int | None = None) -> int:
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"Database not found: {db_path.resolve()}")
        return 1
    raw, notes = read_lines(db_path)
    if sample:
        before = raw["claim_id"].nunique()
        raw = sample_claims(raw, sample, read_injected(db_path), seed)
        notes.append(f"--sample {sample}: kept {raw['claim_id'].nunique()} of {before} claims "
                     "(all injected claims + context, then whole member+provider histories)")
    df = to_canonical(raw, seed)
    result = LoadResult(
        claims=df, source=SOURCE, input_rows=len(raw),
        synthesized_fields=["line_number", "submit_date", "adjudication_date",
                            "allowed_amount (= billed)", "paid_amount", "status (pending share)",
                            "payer_id (UNKNOWN when missing)", "lines of injected claims"],
        notes=[f"seed={seed}", *notes])
    report = validate_claims(df)
    for n in result.notes:
        print(f"note: {n}")
    print(report.summary())
    if not report.ok:
        print("Not written: fix the errors above.")
        return 1
    if dry_run:
        print("Dry run: nothing written.")
        return 0
    n = load_into_duckdb(result, report, db_path=db_path)
    print(f"Wrote {n} claim lines to the `claims` table in {db_path}. "
          "Your other tables were not changed.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("db", nargs="?", default="data/database/claims.duckdb",
                    help="your DuckDB file (default data/database/claims.duckdb)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="check and report, write nothing")
    ap.add_argument("--sample", type=int, default=None, metavar="N",
                    help="keep about N claims for quick testing (rerun without it for all claims)")
    a = ap.parse_args(argv)
    return build(a.db, a.seed, a.dry_run, a.sample)


if __name__ == "__main__":
    sys.exit(main())
