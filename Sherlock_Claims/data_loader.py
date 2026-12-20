"""Load source claims files and map them to the canonical claims schema.

Every tool in the app works on one canonical schema (use case doc, section 4.3).
Each source dataset gets its own mapper here, so SynPUF can be swapped for
Synthea without touching the tools.

Supported sources
-----------------
- ``canonical``      : a CSV/Parquet already in the canonical layout.
- ``synpuf_carrier`` : CMS DE-SynPUF Carrier Claims (sample files 1A/1B).
- ``synpuf_inpatient`` / ``synpuf_outpatient`` : DE-SynPUF institutional claims
  (one canonical row per claim; they carry no line amounts).
- ``synthea``        : not mapped yet (waiting on the dataset decision).

Anything marked ``GUESS`` below is an assumption that still needs a decision.
SynPUF carrier files have no claim status, submission date, adjudication
date, billed amount or payer variety, so those fields are synthesized with
documented, seeded rules (doc section 4.2).
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Canonical schema (doc section 4.3) plus three bookkeeping columns.
# ---------------------------------------------------------------------------
CANONICAL_COLUMNS: dict[str, str] = {
    "claim_id": "string",
    "line_number": "Int64",          # added: SynPUF/Synthea claims have lines
    "member_id": "string",
    "provider_id": "string",
    "payer_id": "string",
    "service_date": "datetime64[ns]",
    "submit_date": "datetime64[ns]",
    "adjudication_date": "datetime64[ns]",
    "status": "string",
    "procedure_code": "string",
    "diagnosis_code": "string",
    "billed_amount": "float64",
    "allowed_amount": "float64",
    "paid_amount": "float64",
    "source": "string",              # added: which mapper produced the row
}

# Fields that must never be null after mapping.
REQUIRED_NOT_NULL = [
    "claim_id", "line_number", "member_id", "provider_id", "payer_id",
    "service_date", "submit_date", "status", "procedure_code",
    "billed_amount", "allowed_amount", "paid_amount",
]

VALID_STATUSES = {"paid", "denied", "pending"}  # GUESS: is this set enough?


@dataclass
class LoadResult:
    claims: pd.DataFrame
    source: str
    input_rows: int
    synthesized_fields: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=str, keep_default_na=True)


def _read_many(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([_read_any(p) for p in paths], ignore_index=True)


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the canonical columns, in order, with canonical dtypes."""
    out = pd.DataFrame(index=df.index)
    for col, dtype in CANONICAL_COLUMNS.items():
        s = df[col] if col in df.columns else pd.Series(pd.NA, index=df.index)
        if dtype.startswith("datetime"):
            out[col] = pd.to_datetime(s, errors="coerce")
        elif dtype == "float64":
            out[col] = pd.to_numeric(s, errors="coerce").astype("float64")
        elif dtype == "Int64":
            out[col] = pd.to_numeric(s, errors="coerce").astype("Int64")
        else:
            out[col] = s.astype("string").str.strip().replace("", pd.NA)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Mapper: canonical
# ---------------------------------------------------------------------------
def map_canonical(raw: pd.DataFrame) -> LoadResult:
    df = raw.copy()
    if "line_number" not in df.columns:
        df["line_number"] = 1
    df["source"] = "canonical"
    if "status" in df.columns:
        df["status"] = df["status"].str.lower()
    return LoadResult(claims=_coerce(df), source="canonical", input_rows=len(raw))


# ---------------------------------------------------------------------------
# Mapper: DE-SynPUF carrier claims
# ---------------------------------------------------------------------------
# LINE_PRCSG_IND_CD values (CMS data dictionary): A = allowed, R = reprocessed,
# everything else (B, C, D, I, L, M, N, O, P, Q, S, T..Z) is a denial or
# non-payment reason.
SYNPUF_PAID_CODES = {"A", "R"}  # GUESS: treating R (reprocessed) as paid

SYNPUF_PAYER_ID = "MEDICARE"    # GUESS: SynPUF is Medicare only, one payer

# Synthesized date rules. GUESS: all these numbers are placeholders.
SUBMIT_LAG_DAYS = (1, 30)        # submit_date = service_date + U[1, 30]
ADJUDICATION_LAG_DAYS = (7, 45)  # adjudication_date = submit_date + U[7, 45]
PENDING_WINDOW_DAYS = 60         # claims submitted in the last 60 days ...
PENDING_SHARE = 0.30             # ... are pending with this probability

SYNPUF_SYNTHESIZED = [
    "payer_id", "submit_date", "adjudication_date", "billed_amount",
    "status (pending only)",
]


def _synpuf_line_numbers(columns) -> list[int]:
    nums = {int(m.group(1)) for c in columns
            if (m := re.fullmatch(r"HCPCS_CD_(\d+)", c))}
    return sorted(nums)


def _synthesize_dates_and_pending(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Add submit/adjudication dates per claim and turn some recent claims pending.
    All lines of a claim share the same dates. Rules are GUESSes (see constants)."""
    rng = np.random.default_rng(seed)
    claim_ids = df["claim_id"].unique()
    per_claim = pd.DataFrame({
        "claim_id": claim_ids,
        "_submit_lag": rng.integers(SUBMIT_LAG_DAYS[0], SUBMIT_LAG_DAYS[1] + 1, len(claim_ids)),
        "_adj_lag": rng.integers(ADJUDICATION_LAG_DAYS[0], ADJUDICATION_LAG_DAYS[1] + 1, len(claim_ids)),
        "_pending_draw": rng.random(len(claim_ids)),
    })
    df = df.merge(per_claim, on="claim_id", how="left")
    df["submit_date"] = df["service_date"] + pd.to_timedelta(df["_submit_lag"], unit="D")
    df["adjudication_date"] = df["submit_date"] + pd.to_timedelta(df["_adj_lag"], unit="D")

    # pending: GUESS. Recent claims are sometimes still open.
    cutoff = df["submit_date"].max() - pd.Timedelta(days=PENDING_WINDOW_DAYS)
    pending = (df["submit_date"] > cutoff) & (df["_pending_draw"] < PENDING_SHARE)
    df.loc[pending, "status"] = "pending"
    df.loc[pending, "adjudication_date"] = pd.NaT
    df.loc[pending, "paid_amount"] = 0.0
    return df


def map_synpuf_carrier(raw: pd.DataFrame, seed: int = 42) -> LoadResult:
    """Explode SynPUF carrier claims (up to 13 lines per claim) to one row per line."""
    lines = _synpuf_line_numbers(raw.columns)
    if not lines:
        raise ValueError("No HCPCS_CD_<n> columns found: is this a SynPUF carrier file?")

    def col(name: str) -> pd.Series:
        return raw[name] if name in raw.columns else pd.Series(pd.NA, index=raw.index)

    frames = []
    for i in lines:
        provider = col(f"PRF_PHYSN_NPI_{i}").fillna(col(f"TAX_NUM_{i}"))
        diagnosis = col(f"LINE_ICD9_DGNS_CD_{i}").fillna(col("ICD9_DGNS_CD_1"))
        frames.append(pd.DataFrame({
            "claim_id": col("CLM_ID"),
            "line_number": i,
            "member_id": col("DESYNPUF_ID"),
            "provider_id": provider,
            "service_date": pd.to_datetime(col("CLM_FROM_DT"), format="%Y%m%d", errors="coerce"),
            "procedure_code": col(f"HCPCS_CD_{i}"),
            "diagnosis_code": diagnosis,
            "allowed_amount": pd.to_numeric(col(f"LINE_ALOWD_CHRG_AMT_{i}"), errors="coerce"),
            "paid_amount": pd.to_numeric(col(f"LINE_NCH_PMT_AMT_{i}"), errors="coerce"),
            "_prcsg": col(f"LINE_PRCSG_IND_CD_{i}"),
        }))
    df = pd.concat(frames, ignore_index=True)

    # Drop empty line slots (claims rarely use all 13).
    df = df[df["procedure_code"].notna() & (df["procedure_code"].str.strip() != "")]
    df = df.sort_values(["claim_id", "line_number"]).reset_index(drop=True)

    # GUESS: a line with no NPI or tax number inherits the claim's first
    # known provider (same visit, usually the same billing provider).
    df["provider_id"] = df["provider_id"].fillna(
        df.groupby("claim_id")["provider_id"].transform("first"))

    n = len(df)

    # payer: GUESS, single payer.
    df["payer_id"] = SYNPUF_PAYER_ID

    # billed: GUESS. SynPUF carrier has no submitted charge, so billed = allowed.
    df["billed_amount"] = df["allowed_amount"]

    # status from the processing indicator.
    paid = df["_prcsg"].fillna("A").str.upper().isin(SYNPUF_PAID_CODES)
    df["status"] = np.where(paid, "paid", "denied")
    df = _synthesize_dates_and_pending(df, seed)

    df["source"] = "synpuf_carrier"
    return LoadResult(
        claims=_coerce(df),
        source="synpuf_carrier",
        input_rows=len(raw),
        synthesized_fields=SYNPUF_SYNTHESIZED,
        notes=[f"seed={seed}", f"{n} non-empty claim lines from {len(raw)} claims"],
    )


# ---------------------------------------------------------------------------
# Mapper: DE-SynPUF inpatient and outpatient (institutional) claims
# ---------------------------------------------------------------------------
# These files have ONE payment per claim (CLM_PMT_AMT) and no line amounts, so
# each claim becomes one canonical row (line_number = SEGMENT, usually 1).
#   procedure_code: outpatient -> HCPCS_CD_1; inpatient -> "DRG-<CLM_DRG_CD>";
#                   fallback "ICD9P-<ICD9_PRCDR_CD_1>", else "UNSPECIFIED".
#   provider_id   : PRVDR_NUM (the facility), else AT_PHYSN_NPI.
#   paid_amount   : CLM_PMT_AMT.
#   allowed_amount: paid + other primary payer paid + beneficiary deductible,
#                   coinsurance and blood deductible. GUESS.
#   billed_amount : = allowed (no submitted charge in the file). GUESS.
#   status        : CLM_PMT_AMT > 0 -> paid, else denied. GUESS (no processing
#                   indicator in these files); then recent claims made pending
#                   with the same rule as carrier.
INSTITUTIONAL_COST_SHARE = {
    "synpuf_inpatient": ["NCH_PRMRY_PYR_CLM_PD_AMT", "NCH_BENE_IP_DDCTBL_AMT",
                         "NCH_BENE_PTA_COINSRNC_LBLTY_AM", "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM"],
    "synpuf_outpatient": ["NCH_PRMRY_PYR_CLM_PD_AMT", "NCH_BENE_PTB_DDCTBL_AMT",
                          "NCH_BENE_PTB_COINSRNC_AMT", "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM"],
}
SYNPUF_INSTITUTIONAL_SYNTHESIZED = SYNPUF_SYNTHESIZED + [
    "allowed_amount (paid + cost share)", "status (paid/denied from CLM_PMT_AMT)"]


def _map_synpuf_institutional(raw: pd.DataFrame, kind: str, seed: int) -> LoadResult:
    def col(name: str) -> pd.Series:
        return raw[name] if name in raw.columns else pd.Series(pd.NA, index=raw.index)

    def num(name: str) -> pd.Series:
        return pd.to_numeric(col(name), errors="coerce").fillna(0.0)

    if kind == "synpuf_inpatient":
        primary = ("DRG-" + col("CLM_DRG_CD").astype("string")).where(col("CLM_DRG_CD").notna())
    else:
        primary = col("HCPCS_CD_1")
    proc = primary.fillna(("ICD9P-" + col("ICD9_PRCDR_CD_1").astype("string"))
                          .where(col("ICD9_PRCDR_CD_1").notna())).fillna("UNSPECIFIED")
    paid = num("CLM_PMT_AMT")
    allowed = paid + sum(num(c) for c in INSTITUTIONAL_COST_SHARE[kind])
    df = pd.DataFrame({
        "claim_id": col("CLM_ID"),
        "line_number": pd.to_numeric(col("SEGMENT"), errors="coerce").fillna(1).astype(int),
        "member_id": col("DESYNPUF_ID"),
        "provider_id": col("PRVDR_NUM").fillna(col("AT_PHYSN_NPI")),
        "payer_id": SYNPUF_PAYER_ID,
        "service_date": pd.to_datetime(col("CLM_FROM_DT"), format="%Y%m%d", errors="coerce"),
        "procedure_code": proc,
        "diagnosis_code": col("ICD9_DGNS_CD_1").fillna(col("ADMTNG_ICD9_DGNS_CD")),
        "allowed_amount": allowed,
        "billed_amount": allowed,
        "paid_amount": paid,
        "status": np.where(paid > 0, "paid", "denied"),
    })
    df = df[df["claim_id"].notna()].sort_values(["claim_id", "line_number"]).reset_index(drop=True)
    df = _synthesize_dates_and_pending(df, seed)
    df["source"] = kind
    notes = [f"seed={seed}", f"{len(df)} claims, one row per claim (no line amounts in source)"]
    if kind == "synpuf_outpatient":
        n_more = int(col("HCPCS_CD_2").notna().sum())
        notes.append(f"{n_more} claims have more HCPCS codes than the first; only HCPCS_CD_1 is kept")
    return LoadResult(claims=_coerce(df), source=kind, input_rows=len(raw),
                      synthesized_fields=SYNPUF_INSTITUTIONAL_SYNTHESIZED, notes=notes)


def map_synpuf_inpatient(raw: pd.DataFrame, seed: int = 42) -> LoadResult:
    return _map_synpuf_institutional(raw, "synpuf_inpatient", seed)


def map_synpuf_outpatient(raw: pd.DataFrame, seed: int = 42) -> LoadResult:
    return _map_synpuf_institutional(raw, "synpuf_outpatient", seed)


# ---------------------------------------------------------------------------
# Mapper: Synthea (not built yet)
# ---------------------------------------------------------------------------
def map_synthea(raw: pd.DataFrame) -> LoadResult:
    raise NotImplementedError(
        "Synthea mapping is not built yet. It would join claims.csv with "
        "claims_transactions.csv (CHARGE rows = lines). Waiting on the dataset decision."
    )


MAPPERS = {
    "canonical": map_canonical,
    "synpuf_carrier": map_synpuf_carrier,
    "synpuf_inpatient": map_synpuf_inpatient,
    "synpuf_outpatient": map_synpuf_outpatient,
    "synthea": map_synthea,
}


def detect_source(raw: pd.DataFrame) -> str:
    cols = set(raw.columns)
    # Institutional first: outpatient files also have HCPCS_CD_1.
    if {"DESYNPUF_ID", "CLM_ID", "PRVDR_NUM", "CLM_PMT_AMT"} <= cols:
        return "synpuf_inpatient" if "CLM_DRG_CD" in cols else "synpuf_outpatient"
    if {"DESYNPUF_ID", "CLM_ID", "HCPCS_CD_1"} <= cols:
        return "synpuf_carrier"
    if {"claim_id", "member_id", "procedure_code"} <= cols:
        return "canonical"
    if {"PATIENTID", "PROVIDERID"} <= cols:
        return "synthea"
    raise ValueError(f"Cannot detect source format from columns: {sorted(cols)[:10]}...")


def load_claims(paths: str | Path | list, source: str = "auto", **kwargs) -> LoadResult:
    """Read one or more files and map them to the canonical schema.

    With source="auto" each file is detected on its own, so SynPUF carrier,
    inpatient and outpatient files can be loaded together in one call.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(p) for p in paths]
    if source != "auto" and source not in MAPPERS:
        raise ValueError(f"Unknown source {source!r}. Use one of {list(MAPPERS)}")
    groups: dict[str, list[pd.DataFrame]] = {}
    for p in paths:
        raw = _read_any(p)
        src = detect_source(raw) if source == "auto" else source
        groups.setdefault(src, []).append(raw)
    results = [MAPPERS[src](pd.concat(raws, ignore_index=True), **kwargs)
               for src, raws in groups.items()]
    if len(results) == 1:
        return results[0]
    synth = []
    for r in results:
        synth += [f for f in r.synthesized_fields if f not in synth]
    return LoadResult(
        claims=pd.concat([r.claims for r in results], ignore_index=True),
        source="+".join(r.source for r in results),
        input_rows=sum(r.input_rows for r in results),
        synthesized_fields=synth,
        notes=[f"{r.source}: {n}" for r in results for n in r.notes],
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class ValidationReport:
    row_count: int
    errors: list[str] = field(default_factory=list)    # block loading
    warnings: list[str] = field(default_factory=list)  # load, but report
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        lines = [f"rows: {self.row_count}  ok: {self.ok}"]
        lines += [f"ERROR   {e}" for e in self.errors]
        lines += [f"WARNING {w}" for w in self.warnings]
        for k, v in self.stats.items():
            lines.append(f"stat    {k}: {v}")
        return "\n".join(lines)


def validate_claims(df: pd.DataFrame) -> ValidationReport:
    rep = ValidationReport(row_count=len(df))

    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing:
        rep.errors.append(f"missing columns: {missing}")
        return rep
    if df.empty:
        rep.errors.append("no rows")
        return rep

    # Required fields.
    for c in REQUIRED_NOT_NULL:
        n = int(df[c].isna().sum())
        if n:
            rep.errors.append(f"{c}: {n} null values")

    # Primary key.
    dup = int(df.duplicated(["claim_id", "line_number"]).sum())
    if dup:
        # Not an error: duplicate billing is exactly what fraud rules look for,
        # but an exact key repeat usually means the same file was loaded twice.
        rep.warnings.append(f"{dup} repeated (claim_id, line_number) keys")

    # Status values and status/date consistency.
    bad_status = df.loc[~df["status"].isin(VALID_STATUSES) & df["status"].notna(), "status"]
    if len(bad_status):
        rep.errors.append(f"unknown status values: {sorted(bad_status.unique())[:10]}")
    pend = df["status"] == "pending"
    n = int((pend & df["adjudication_date"].notna()).sum())
    if n:
        rep.warnings.append(f"{n} pending rows have an adjudication_date")
    n = int((~pend & df["adjudication_date"].isna()).sum())
    if n:
        rep.warnings.append(f"{n} paid/denied rows have no adjudication_date")

    # Date order.
    n = int((df["submit_date"] < df["service_date"]).sum())
    if n:
        rep.warnings.append(f"{n} rows submitted before the service date")
    n = int((df["adjudication_date"] < df["submit_date"]).sum())
    if n:
        rep.warnings.append(f"{n} rows adjudicated before submission")

    # Amounts.
    for c in ["billed_amount", "allowed_amount", "paid_amount"]:
        n = int((df[c] < 0).sum())
        if n:
            rep.warnings.append(f"{c}: {n} negative values")
    n = int((df["allowed_amount"] > df["billed_amount"] + 0.005).sum())
    if n:
        rep.warnings.append(f"{n} rows with allowed > billed")
    n = int((df["paid_amount"] > df["allowed_amount"] + 0.005).sum())
    if n:
        rep.warnings.append(f"{n} rows with paid > allowed")
    n = int(((df["status"] == "denied") & (df["paid_amount"] > 0)).sum())
    if n:
        rep.warnings.append(f"{n} denied rows with paid_amount > 0")

    # Code format. GUESS: HCPCS/CPT = 5 alphanumerics.
    n = int((~df["procedure_code"].fillna("").str.fullmatch(r"[A-Z0-9]{5}")).sum())
    if n:
        rep.warnings.append(f"{n} procedure codes not in 5-character HCPCS/CPT form")

    rep.stats = {
        "claims": int(df["claim_id"].nunique()),
        "members": int(df["member_id"].nunique()),
        "providers": int(df["provider_id"].nunique()),
        "payers": int(df["payer_id"].nunique()),
        "service_date_range": f"{df['service_date'].min():%Y-%m-%d} to {df['service_date'].max():%Y-%m-%d}",
        "status_counts": df["status"].value_counts().to_dict(),
        "total_billed": round(float(df["billed_amount"].sum()), 2),
        "total_paid": round(float(df["paid_amount"].sum()), 2),
    }
    return rep


# ---------------------------------------------------------------------------
# CLI: python data_loader.py data/raw/<file>.csv --source synpuf_carrier
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    from database import load_into_duckdb  # local import keeps modules decoupled

    ap = argparse.ArgumentParser(description="Load claims into DuckDB")
    ap.add_argument("paths", nargs="+", help="CSV or Parquet files")
    ap.add_argument("--source", default="auto", choices=["auto", *MAPPERS])
    ap.add_argument("--db", default="data/database/claims.duckdb")
    ap.add_argument("--parquet", default="data/processed/claims.parquet",
                    help="also write the canonical table here ('' to skip)")
    ap.add_argument("--force", action="store_true", help="load even if validation has errors")
    args = ap.parse_args(argv)

    result = load_claims(args.paths, source=args.source)
    report = validate_claims(result.claims)
    print(f"source: {result.source}  input rows: {result.input_rows}")
    if result.synthesized_fields:
        print(f"synthesized fields: {', '.join(result.synthesized_fields)}")
    for note in result.notes:
        print(f"note: {note}")
    print(report.summary())

    if not report.ok and not args.force:
        print("Not loaded: fix the errors above or pass --force.")
        return 1
    if args.parquet:
        Path(args.parquet).parent.mkdir(parents=True, exist_ok=True)
        result.claims.to_parquet(args.parquet, index=False)
    n = load_into_duckdb(result, report, db_path=args.db)
    print(f"loaded {n} rows into {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
