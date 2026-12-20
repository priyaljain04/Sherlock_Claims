from pathlib import Path

import pandas as pd
import pytest

from data_loader import CANONICAL_COLUMNS, detect_source, load_claims, validate_claims
from database import load_into_duckdb, query

FIX = Path(__file__).parent / "fixtures"


def test_synpuf_maps_to_canonical_lines():
    res = load_claims(FIX / "synpuf_carrier_sample.csv")
    df = res.claims
    assert res.source == "synpuf_carrier"
    assert list(df.columns) == list(CANONICAL_COLUMNS)
    assert len(df) == 8  # 2 + 2 + 1 + 3 non-empty lines
    assert set(df["status"]) <= {"paid", "denied", "pending"}
    # N = medically unnecessary -> denied
    row = df[(df.claim_id == "887393065463227") & (df.line_number == 2)].iloc[0]
    assert row.status == "denied"
    # missing NPI falls back to tax number
    row = df[(df.claim_id == "887493065463245") & (df.line_number == 1)].iloc[0]
    assert row.provider_id == "333333333"


def test_synpuf_is_reproducible():
    a = load_claims(FIX / "synpuf_carrier_sample.csv").claims
    b = load_claims(FIX / "synpuf_carrier_sample.csv").claims
    pd.testing.assert_frame_equal(a, b)


def test_synpuf_validates_without_errors():
    rep = validate_claims(load_claims(FIX / "synpuf_carrier_sample.csv").claims)
    assert rep.ok, rep.summary()


def test_canonical_lowercases_status_and_validates():
    res = load_claims(FIX / "canonical_sample.csv")
    assert res.source == "canonical"
    assert set(res.claims["status"]) == {"paid", "pending", "denied"}
    assert validate_claims(res.claims).ok


def test_validation_catches_bad_rows():
    df = load_claims(FIX / "canonical_sample.csv").claims
    df.loc[0, "status"] = "weird"
    df.loc[1, "member_id"] = pd.NA
    df.loc[2, "paid_amount"] = 999.0
    rep = validate_claims(df)
    assert not rep.ok
    assert any("status" in e for e in rep.errors)
    assert any("member_id" in e for e in rep.errors)
    assert any("paid > allowed" in w for w in rep.warnings)


def test_detect_source_rejects_unknown():
    with pytest.raises(ValueError):
        detect_source(pd.DataFrame({"foo": [1]}))


def test_load_into_duckdb(tmp_path):
    res = load_claims(FIX / "synpuf_carrier_sample.csv")
    rep = validate_claims(res.claims)
    db = tmp_path / "claims.duckdb"
    assert load_into_duckdb(res, rep, db_path=db) == 8
    # reload replaces rather than appends
    assert load_into_duckdb(res, rep, db_path=db) == 8
    out = query("SELECT status, count(*) n FROM claims GROUP BY 1", db_path=db)
    assert out["n"].sum() == 8
    log = query("SELECT * FROM load_log", db_path=db)
    assert len(log) == 2 and (log["source"] == "synpuf_carrier").all()


def test_synpuf_inpatient_maps_one_row_per_claim():
    res = load_claims(FIX / "synpuf_inpatient_sample.csv")
    df = res.claims
    assert res.source == "synpuf_inpatient"
    assert list(df.columns) == list(CANONICAL_COLUMNS)
    assert len(df) == 20 and df["claim_id"].is_unique
    row = df[df.claim_id == "196081176991772"].iloc[0]
    assert row.procedure_code == "DRG-301"
    assert row.provider_id == "1900AJ"
    assert row.diagnosis_code == "42823"
    if row.status != "pending":
        assert row.paid_amount == 5000.0
    # allowed = paid 5000 + inpatient deductible 1068
    assert row.allowed_amount == 6068.0 and row.billed_amount == row.allowed_amount
    rep = validate_claims(df)
    assert rep.ok, rep.summary()


def test_synpuf_outpatient_uses_first_hcpcs():
    res = load_claims(FIX / "synpuf_outpatient_sample.csv")
    df = res.claims
    assert res.source == "synpuf_outpatient"
    row = df[df.claim_id == "542222281490549"].iloc[0]
    assert row.procedure_code == "36415" and row.provider_id == "1000KS"
    assert validate_claims(df).ok
    assert any("HCPCS_CD_1" in n for n in res.notes)


def test_mixed_synpuf_files_load_together(tmp_path):
    res = load_claims([FIX / "synpuf_carrier_sample.csv", FIX / "synpuf_inpatient_sample.csv",
                       FIX / "synpuf_outpatient_sample.csv"])
    assert set(res.claims["source"]) == {"synpuf_carrier", "synpuf_inpatient", "synpuf_outpatient"}
    assert res.input_rows == 4 + 20 + 20
    rep = validate_claims(res.claims)
    assert rep.ok, rep.summary()
    assert load_into_duckdb(res, rep, db_path=tmp_path / "c.duckdb") == len(res.claims)
