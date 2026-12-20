"""DuckDB access: one local file, one canonical `claims` table, one `load_log`.

Everything after loading is read-only for the agent (doc section 3), so
`get_connection(read_only=True)` is the default for tools.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

DEFAULT_DB = Path("data/database/claims.duckdb")

CLAIMS_DDL = """
CREATE TABLE claims (
    claim_id          VARCHAR NOT NULL,
    line_number       INTEGER NOT NULL,
    member_id         VARCHAR NOT NULL,
    provider_id       VARCHAR NOT NULL,
    payer_id          VARCHAR NOT NULL,
    service_date      DATE    NOT NULL,
    submit_date       DATE    NOT NULL,
    adjudication_date DATE,
    status            VARCHAR NOT NULL CHECK (status IN ('paid', 'denied', 'pending')),
    procedure_code    VARCHAR NOT NULL,
    diagnosis_code    VARCHAR,
    billed_amount     DECIMAL(12, 2) NOT NULL,
    allowed_amount    DECIMAL(12, 2) NOT NULL,
    paid_amount       DECIMAL(12, 2) NOT NULL,
    source            VARCHAR NOT NULL
)
"""

LOAD_LOG_DDL = """
CREATE TABLE IF NOT EXISTS load_log (
    loaded_at          TIMESTAMP,
    source             VARCHAR,
    input_rows         BIGINT,
    loaded_rows        BIGINT,
    synthesized_fields VARCHAR,
    warnings           VARCHAR,
    stats              VARCHAR
)
"""


def get_connection(db_path: str | Path = DEFAULT_DB, read_only: bool = True):
    db_path = Path(db_path)
    if not read_only:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path), read_only=read_only)


def load_into_duckdb(result, report, db_path: str | Path = DEFAULT_DB) -> int:
    """Replace the `claims` table with a validated LoadResult and log the load.

    `result` is a data_loader.LoadResult, `report` its ValidationReport.
    Replacing (not appending) keeps reloads idempotent. GUESS: append mode
    may be wanted later for monthly files.
    """
    df = result.claims
    con = get_connection(db_path, read_only=False)
    try:
        con.execute("BEGIN")
        # Your own DB may hold `claims` as a VIEW (e.g. SELECT * FROM fact_claim).
        kind = con.execute("SELECT table_type FROM information_schema.tables "
                           "WHERE table_schema = 'main' AND table_name = 'claims'").fetchone()
        if kind and kind[0] == "VIEW":
            con.execute("DROP VIEW claims")
        con.execute("DROP TABLE IF EXISTS claims")
        con.execute(CLAIMS_DDL)
        con.register("incoming", df)
        con.execute("""
            INSERT INTO claims
            SELECT claim_id, line_number, member_id, provider_id, payer_id,
                   CAST(service_date AS DATE), CAST(submit_date AS DATE),
                   CAST(adjudication_date AS DATE), status, procedure_code,
                   diagnosis_code, billed_amount, allowed_amount, paid_amount, source
            FROM incoming
        """)
        con.unregister("incoming")
        con.execute(LOAD_LOG_DDL)
        n = con.execute("SELECT count(*) FROM claims").fetchone()[0]
        con.execute(
            "INSERT INTO load_log VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                datetime.now(timezone.utc).replace(tzinfo=None),
                result.source,
                result.input_rows,
                n,
                ", ".join(result.synthesized_fields),
                json.dumps(report.warnings),
                json.dumps(report.stats, default=str),
            ],
        )
        con.execute("COMMIT")
        return n
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def query(sql: str, params=None, db_path: str | Path = DEFAULT_DB):
    """Run a read-only query and return a pandas DataFrame."""
    con = get_connection(db_path, read_only=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()


CANONICAL_COLUMNS = ["claim_id", "line_number", "member_id", "provider_id", "payer_id",
                     "service_date", "submit_date", "adjudication_date", "status",
                     "procedure_code", "diagnosis_code", "billed_amount", "allowed_amount",
                     "paid_amount", "source"]


def claims_problem(db_path: str | Path = DEFAULT_DB) -> str | None:
    """Say in plain words why the app can't use this database, or None if it can."""
    db_path = Path(db_path)
    if not db_path.exists():
        return (f"No database file at {db_path}. Set CLAIMS_DB_PATH in .env, or load data "
                "into that path.")
    try:
        con = duckdb.connect(str(db_path), read_only=True)
    except Exception as e:  # locked by another process, not a DuckDB file, version mismatch...
        return f"Could not open {db_path}: {type(e).__name__}: {e}"
    try:
        row = con.execute("SELECT table_type FROM information_schema.tables "
                          "WHERE table_schema = 'main' AND table_name = 'claims'").fetchone()
        if not row:
            return f"{db_path} has no `claims` table."
        cols = {r[0] for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = 'claims'").fetchall()}
        missing = [c for c in CANONICAL_COLUMNS if c not in cols]
        if missing:
            return (f"`claims` in {db_path} is a {row[0].lower()} without the app's columns "
                    f"(missing: {', '.join(missing)}).")
        if con.execute("SELECT count(*) FROM claims").fetchone()[0] == 0:
            return f"`claims` in {db_path} is empty."
        return None
    finally:
        con.close()
