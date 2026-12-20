"""First fraud rules and scoring on the demo data (planted D*, R*, X* claims)."""

import fraud_scoring
from fraud_rules import RULES, run_all_rules


def test_r01_flags_every_planted_duplicate_and_not_the_original(demo_db):
    r = run_all_rules(demo_db, ["R01"])
    flagged = set(r["claim_id"])
    assert {f"D{i:05d}" for i in range(10)} <= flagged
    assert all(e.startswith("copy of C") for e in r[r.claim_id.str.startswith("D")]["evidence"])


def test_r02_finds_repeats_and_skips_r01_claims(demo_db):
    r = run_all_rules(demo_db, ["R01", "R02"])
    r02 = set(r[r.rule_id == "R02"]["claim_id"])
    assert {f"R{i:05d}" for i in range(10)} <= r02
    assert not (r02 & set(r[r.rule_id == "R01"]["claim_id"]))  # repetition family is exclusive


def test_r04_flags_overpriced(demo_db):
    r = run_all_rules(demo_db, ["R04"])
    assert {f"X{i:05d}" for i in range(10)} <= set(r["claim_id"])


def test_scoring_levels_and_cap():
    assert [fraud_scoring.risk_level(s) for s in (0, 24, 25, 49, 50, 74, 75, 100)] == \
        ["Low", "Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]


def test_score_is_capped_sum_of_weights(demo_db):
    scored, reasons = fraud_scoring.score_claims(demo_db)
    for _, row in scored.head(20).iterrows():
        w = reasons[reasons.claim_id == row.claim_id]["weight"].sum()
        assert row.risk_score == min(100, w)


def test_run_fraud_rules_reports_unbuilt_rules_and_scope(demo_db):
    out = fraud_scoring.run_fraud_rules(db_path=demo_db)
    assert set(out["rules_not_built_yet"]) == {r for r, x in RULES.items() if not x.implemented}
    pid = out["top_claims"][0]["provider_id"]
    scoped = fraud_scoring.run_fraud_rules(provider_id=pid, db_path=demo_db)
    assert all(c["provider_id"] == pid for c in scoped["top_claims"])


def test_explain_claim_cites_reasons(demo_db):
    e = fraud_scoring.explain_claim_risk("D00000", db_path=demo_db)
    assert e["risk_level"] == "High" and "R01" in e["explanation"]
    assert "not a fraud determination" in e["note"]
    clean = fraud_scoring.explain_claim_risk("NOT_A_CLAIM", db_path=demo_db)
    assert clean["risk_score"] == 0
