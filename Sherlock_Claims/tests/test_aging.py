"""get_aging_analysis: bucket boundaries, claim-level roll-up, both bases, grouping."""

import json

import pytest

import analytics
import tools


def buckets(res):
    return {b["bucket"]: b["claims"] for b in res["buckets"]}


def test_open_aging_bucket_boundaries(aging_db):
    res = analytics.get_aging_analysis(db_path=aging_db)
    assert res["as_of"] == "2024-06-30"  # latest submit/adjudication date in the data
    # 30 -> 0-30, 31 -> 31-60, 60 -> 31-60, 61 -> 61-90, 90 -> 61-90, 91 -> 90+
    assert buckets(res) == {"0-30": 2, "31-60": 3, "61-90": 2, "90+": 2}
    assert res["total_claims"] == 9
    assert res["max_age_days"] == 120
    assert [b["bucket"] for b in res["buckets"]] == ["0-30", "31-60", "61-90", "90+"]


def test_multi_line_claim_counts_once_and_sums_billed(aging_db):
    res = analytics.get_aging_analysis(db_path=aging_db)
    b = {x["bucket"]: x for x in res["buckets"]}
    # A31 + A60 (100 each) + B45 (two lines, 50 + 25)
    assert b["31-60"]["billed_amount"] == pytest.approx(275.0)
    assert sum(x["share_of_claims"] for x in res["buckets"]) == pytest.approx(1.0, abs=1e-3)


def test_turnaround_basis(aging_db):
    res = analytics.get_aging_analysis(basis="turnaround", db_path=aging_db)
    assert res["as_of"] is None
    assert buckets(res) == {"0-30": 1, "31-60": 1, "61-90": 0, "90+": 0}
    assert res["total_claims"] == 2  # B45 is pending (one pending line), so excluded


def test_explicit_as_of_and_future_claims(aging_db):
    res = analytics.get_aging_analysis(as_of="2024-06-15", db_path=aging_db)
    # A00 was submitted on 06-30, after as_of: left out and noted
    assert any("after as_of" in n for n in res["notes"])
    assert res["total_claims"] == 8


def test_filters_and_group_by(aging_db):
    res = analytics.get_aging_analysis(payer_id="PAY2", db_path=aging_db)
    assert buckets(res) == {"0-30": 0, "31-60": 1, "61-90": 2, "90+": 1}
    g = analytics.get_aging_analysis(group_by="payer", top_n=2, db_path=aging_db)
    # PAY1 and PAY2 both have 4 pending claims; ties sort by name
    assert [x["group"] for x in g["groups"]] == ["PAY1", "PAY2"]
    pay2 = g["groups"][1]
    assert (pay2["0-30"], pay2["31-60"], pay2["61-90"], pay2["90+"]) == (0, 1, 2, 1)


def test_oldest_claims_are_sorted(aging_db):
    res = analytics.get_aging_analysis(top_n=3, db_path=aging_db)
    assert [c["claim_id"] for c in res["oldest_claims"]] == ["A120", "A91", "A90"]


def test_no_pending_claims(aging_db):
    res = analytics.get_aging_analysis(provider_id="NOPE", db_path=aging_db)
    assert res["total_claims"] == 0 and res["avg_age_days"] is None
    assert res["notes"]


def test_bad_arguments(aging_db):
    with pytest.raises(ValueError):
        analytics.get_aging_analysis(basis="weird", db_path=aging_db)
    with pytest.raises(ValueError):
        analytics.get_aging_analysis(group_by="color", db_path=aging_db)


def test_tool_wrapper_returns_json_and_errors(aging_db, monkeypatch):
    monkeypatch.setenv("CLAIMS_DB_PATH", str(aging_db))
    out = json.loads(tools.get_aging_analysis.invoke({"basis": "open"}))
    assert out["total_claims"] == 9
    bad = json.loads(tools.get_aging_analysis.invoke({"as_of": "not-a-date"}))
    assert "error" in bad


def test_pending_claims_agree_with_aging(aging_db):
    p = analytics.get_pending_claims(min_age_days=61, db_path=aging_db)
    assert p["pending_claims"] == 4  # A61, A90, A91, A120
    assert p["claims"][0]["claim_id"] == "A120"
