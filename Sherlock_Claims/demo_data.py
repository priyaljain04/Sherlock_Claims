"""Generate a small synthetic claims file in the CANONICAL layout, for trying
the agent before the real dataset (SynPUF) is loaded. Not the Phase 4
injected-fraud dataset; it only plants a few duplicates, repeats and
overpriced lines so the first rules have something to find.

    python demo_data.py                      # writes data/synthetic/demo_claims.csv
    python data_loader.py data/synthetic/demo_claims.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROCEDURES = {  # code: typical billed amount
    "99212": 75, "99213": 110, "99214": 165, "99215": 230,
    "93000": 60, "80053": 45, "85025": 30, "71046": 120, "97110": 95,
}
DIAGNOSES = ["I10", "E11.9", "J06.9", "M54.5", "R07.9", "Z00.00"]
PAYERS = ["PAY_A", "PAY_B", "PAY_C", "PAY_D"]


def make_demo_claims(n_claims: int = 3000, seed: int = 7, end: str = "2024-12-31") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp(end)
    codes = list(PROCEDURES)
    svc = end_ts - pd.to_timedelta(rng.integers(0, 365, n_claims), unit="D")
    submit = svc + pd.to_timedelta(rng.integers(1, 21, n_claims), unit="D")
    adj = submit + pd.to_timedelta(rng.integers(5, 60, n_claims), unit="D")
    proc = rng.choice(codes, n_claims)
    billed = np.array([PROCEDURES[c] for c in proc]) * rng.uniform(0.85, 1.2, n_claims)
    df = pd.DataFrame({
        "claim_id": [f"C{i:06d}" for i in range(n_claims)],
        "line_number": 1,
        "member_id": [f"M{m:04d}" for m in rng.integers(0, 600, n_claims)],
        "provider_id": [f"P{p:03d}" for p in rng.integers(0, 40, n_claims)],
        "payer_id": rng.choice(PAYERS, n_claims, p=[0.4, 0.3, 0.2, 0.1]),
        "service_date": svc, "submit_date": submit, "adjudication_date": adj,
        "procedure_code": proc, "diagnosis_code": rng.choice(DIAGNOSES, n_claims),
        "billed_amount": billed.round(2),
    })
    df["allowed_amount"] = (df["billed_amount"] * 0.8).round(2)
    df["status"] = np.where(rng.random(n_claims) < 0.1, "denied", "paid")
    # Open claims: any claim adjudicated after the data end is still pending,
    # plus ~3% older stragglers, so every aging bucket has something in it.
    pending = (df["adjudication_date"] > end_ts) | (rng.random(n_claims) < 0.03)
    df.loc[pending, "status"] = "pending"
    df.loc[pending, "adjudication_date"] = pd.NaT
    df["paid_amount"] = np.where(df["status"] == "paid", (df["allowed_amount"] * 0.9).round(2), 0.0)

    planted = []
    base = df[df["status"] == "paid"].sample(30, random_state=seed)
    # 10 exact duplicates (R01)
    dup = base.iloc[:10].copy()
    dup["claim_id"] = [f"D{i:05d}" for i in range(len(dup))]
    dup["submit_date"] = dup["submit_date"] + pd.Timedelta(days=3)
    dup["adjudication_date"] = dup["submit_date"] + pd.Timedelta(days=14)
    planted.append(dup)
    # 10 repeats 3 days later (R02)
    rep = base.iloc[10:20].copy()
    rep["claim_id"] = [f"R{i:05d}" for i in range(len(rep))]
    for col in ("service_date", "submit_date", "adjudication_date"):
        rep[col] = rep[col] + pd.Timedelta(days=3)
    planted.append(rep)
    # 10 overpriced lines, 6x typical (R04)
    over = base.iloc[20:30].copy()
    over["claim_id"] = [f"X{i:05d}" for i in range(len(over))]
    over["billed_amount"] = (over["billed_amount"] * 6).round(2)
    over["allowed_amount"] = (over["billed_amount"] * 0.8).round(2)
    over["paid_amount"] = (over["allowed_amount"] * 0.9).round(2)
    planted.append(over)
    return pd.concat([df, *planted], ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/synthetic/demo_claims.csv")
    ap.add_argument("--claims", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    df = make_demo_claims(a.claims, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for c in ("service_date", "submit_date", "adjudication_date"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} claim lines to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
