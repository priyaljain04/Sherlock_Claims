"""use_own_db.py: build the canonical `claims` table inside a star-schema DuckDB."""

import duckdb
import pytest
from streamlit.testing.v1 import AppTest

import analytics
import dashboard
import database
import use_own_db


def _star_db(path):
    """A tiny copy of Bala's layout: fact_claim + fact_claim_line, injected claim
    without lines, a NULL payer, a BILLED claim, and `claims` as a plain VIEW."""
    con = duckdb.connect(str(path))
    con.execute("""CREATE TABLE fact_claim (claim_id VARCHAR, member_id VARCHAR, provider_id VARCHAR,
                   payer_id VARCHAR, service_date DATE, status_raw VARCHAR, billed_amount DOUBLE,
                   is_injected BOOLEAN)""")
    con.execute("""CREATE TABLE fact_claim_line (claim_id VARCHAR, procedure_code VARCHAR, units INTEGER,
                   line_amount DOUBLE, from_date DATE, place_of_service VARCHAR)""")
    con.execute("CREATE TABLE fraud_injection_log (claim_id VARCHAR, rule_id VARCHAR, pattern VARCHAR, "
                "source_claim_id VARCHAR)")
    con.execute("CREATE TABLE stg_syn_claims (Id VARCHAR, DIAGNOSIS1 VARCHAR)")
    rows = []
    for i in range(40):
        rows.append((f"SYN-c{i:03d}", f"M{i % 7}", f"P{i % 3}", None if i == 5 else "PAY1",
                     f"2026-{1 + i % 12:02d}-{1 + i % 27:02d}", "BILLED" if i == 3 else "CLOSED",
                     150.0, False))
    rows.append(("INJ-R2-001", "M0", "P0", "PAY1", "2026-01-01", "CLOSED", 450.0, True))
    con.executemany("INSERT INTO fact_claim VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    for cid, *_ , date, _s, _b, _inj in rows[:-1]:
        con.execute("INSERT INTO fact_claim_line VALUES (?, '185349003', 1, 100.0, ?, 'x')", [cid, date])
        con.execute("INSERT INTO fact_claim_line VALUES (?, '430193006', 1, 50.0, ?, 'x')", [cid, date])
        con.execute("INSERT INTO stg_syn_claims VALUES (?, '314529007')", [cid[4:]])
    con.execute("INSERT INTO fraud_injection_log VALUES ('INJ-R2-001', 'R2', 'billed amount x3', 'SYN-c000')")
    con.execute("CREATE VIEW claims AS SELECT * FROM fact_claim")
    con.close()
    return path


@pytest.fixture
def star_db(tmp_path):
    return _star_db(tmp_path / "own.duckdb")


def test_raw_view_is_reported_with_the_real_cause(star_db):
    msg = database.claims_problem(star_db)
    assert "view" in msg and "line_number" in msg and "submit_date" in msg


def test_missing_file_is_reported(tmp_path):
    assert "No database file" in database.claims_problem(tmp_path / "nope.duckdb")


def test_build_replaces_view_and_keeps_own_tables(star_db):
    assert use_own_db.build(star_db) == 0
    assert database.claims_problem(star_db) is None
    con = duckdb.connect(str(star_db), read_only=True)
    kind = con.execute("SELECT table_type FROM information_schema.tables WHERE table_name='claims'").fetchone()
    assert kind[0] == "BASE TABLE"
    assert con.execute("SELECT count(*) FROM fact_claim").fetchone()[0] == 41
    assert con.execute("SELECT count(*) FROM fact_claim_line").fetchone()[0] == 80
    # every claim loaded, two lines each, line numbers 1..2
    assert con.execute("SELECT count(DISTINCT claim_id), max(line_number) FROM claims").fetchone() == (41, 2)
    # injected claim got its source's lines, scaled to its own billed amount
    inj = con.execute("SELECT sum(billed_amount), any_value(diagnosis_code) FROM claims "
                      "WHERE claim_id='INJ-R2-001'").fetchone()
    assert float(inj[0]) == 450.0 and inj[1] == "314529007"
    assert con.execute("SELECT payer_id FROM claims WHERE claim_id='SYN-c005'").fetchone()[0] == "UNKNOWN"
    st, adj = con.execute("SELECT any_value(status), max(adjudication_date) FROM claims "
                          "WHERE claim_id='SYN-c003'").fetchone()
    assert st == "pending" and adj is None
    assert con.execute("SELECT count(*) FROM claims WHERE status='denied'").fetchone()[0] == 0
    con.close()


def test_build_is_repeatable(star_db):
    q = "SELECT claim_id, line_number, submit_date, status FROM claims ORDER BY 1, 2"
    use_own_db.build(star_db)
    first = database.query(q, db_path=star_db)
    use_own_db.build(star_db)
    assert first.equals(database.query(q, db_path=star_db))


def test_dry_run_writes_nothing(star_db):
    assert use_own_db.build(star_db, dry_run=True) == 0
    assert database.claims_problem(star_db) is not None


def test_dashboard_and_aging_work_on_built_db(star_db):
    use_own_db.build(star_db)
    ov = dashboard.overview(star_db)
    assert ov["claims"] == 41 and ov["pending"] >= 1
    assert ov["providers"]
    assert analytics.get_aging_analysis(basis="open", db_path=star_db)["buckets"]


def test_app_shows_real_cause_for_raw_view(star_db, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIMS_DB_PATH", str(star_db))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "ckpt.sqlite"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.query_params["tab"] = "dash"
    at.run()
    page = " ".join(m.value for m in at.markdown)
    assert "missing: line_number" in page and "use_own_db.py" in page


def test_sample_keeps_injected_and_whole_pairs(star_db):
    assert use_own_db.build(star_db, sample=10) == 0
    df = database.query("SELECT DISTINCT claim_id, member_id, provider_id FROM claims", db_path=star_db)
    ids = set(df["claim_id"])
    assert {"INJ-R2-001", "SYN-c000"} <= ids          # injected claim and its source
    assert 10 <= len(ids) < 41
    # whole member+provider histories: every claim of a kept pair is kept
    full = database.query("SELECT claim_id, member_id, provider_id FROM fact_claim", db_path=star_db)
    kept_pairs = set(zip(df["member_id"], df["provider_id"]))
    pair_claims = full[[p in kept_pairs for p in zip(full["member_id"], full["provider_id"])]]
    assert len(set(pair_claims["claim_id"]) - ids) <= 3   # only the injected pair's context may be partial
    use_own_db.build(star_db)                           # rerun without --sample restores all
    assert database.query("SELECT count(DISTINCT claim_id) n FROM claims", db_path=star_db)["n"][0] == 41
