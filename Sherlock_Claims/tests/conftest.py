import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import load_claims, validate_claims  # noqa: E402
from database import load_into_duckdb  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def _build_db(df_or_path, db):
    if isinstance(df_or_path, (str, Path)):
        res = load_claims(df_or_path)
    else:
        from data_loader import map_canonical
        res = map_canonical(df_or_path.astype(str))
    rep = validate_claims(res.claims)
    assert rep.ok, rep.summary()
    load_into_duckdb(res, rep, db_path=db)
    return db


@pytest.fixture
def aging_db(tmp_path):
    return _build_db(FIX / "aging_sample.csv", tmp_path / "aging.duckdb")


@pytest.fixture
def demo_db(tmp_path):
    from demo_data import make_demo_claims
    df = make_demo_claims(n_claims=3000, seed=3)
    for c in ("service_date", "submit_date", "adjudication_date"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    return _build_db(df, tmp_path / "demo.duckdb")


@pytest.fixture
def app_env(demo_db, tmp_path, monkeypatch):
    """Point config at temp files so tools, cases and checkpoints never touch real data."""
    monkeypatch.setenv("CLAIMS_DB_PATH", str(demo_db))
    monkeypatch.setenv("CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "ckpt.sqlite"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return tmp_path
